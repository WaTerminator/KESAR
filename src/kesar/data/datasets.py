"""Epoch datasets for segmentation patches and cached recognition crops."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from torch.utils.data import Dataset

from kesar.data.augmentation import (
    CharacterAugmentation,
    SegmentationAugmentation,
    augment_character,
    augment_segmentation,
    character_transform,
)
from kesar.data.images import read_rgb
from kesar.data.quadrilateral_records import QuadrilateralSegmentationRecord, quadrilateral_record
from kesar.data.quadrilateral_targets import render_quadrilateral_targets
from kesar.data.submitted_augmentation import augment_submitted_segmentation
from kesar.data.supervision import WeightedPolygon, weighted_line_regions
from kesar.data.targets import render_reference_targets, source_groups
from kesar.reasoning.recombination import OSRScope
from kesar.types import Box, PageRecord, Polygon, PseudoPage


@dataclass(frozen=True)
class SampleKey:
    index: int
    seed: int


@dataclass(frozen=True)
class SegmentationRecord:
    page: PageRecord
    groups: tuple[tuple[Box, ...], ...]
    ignored: tuple[Polygon, ...]
    augmentation: SegmentationAugmentation
    line_weights: tuple[WeightedPolygon, ...] = ()


SegmentationSample = SegmentationRecord | QuadrilateralSegmentationRecord


def source_records(
    pages: tuple[PageRecord, ...], policy: SegmentationAugmentation
) -> tuple[SegmentationRecord, ...]:
    if policy not in (
        SegmentationAugmentation.SOURCE_PRETRAINING,
        SegmentationAugmentation.SOURCE_ADAPTATION,
    ):
        raise ValueError("Source pages require a source augmentation policy")
    return tuple(
        SegmentationRecord(
            page,
            source_groups(page),
            tuple(line.polygon for line in page.lines if line.ignore_reason is not None),
            policy,
        )
        for page in pages
    )


def target_records(
    pages: tuple[PageRecord, ...],
    pseudo: tuple[PseudoPage, ...],
    *,
    osr_scope: OSRScope = OSRScope.ALL_LINES,
) -> tuple[SegmentationSample, ...]:
    by_id = {page.page_id: page for page in pseudo}
    if len(by_id) != len(pseudo) or set(by_id) != {page.page_id for page in pages}:
        raise ValueError("Pseudo-label pages must cover the target training set exactly once")
    if any(item.geometry_schema is not None for item in pseudo):
        if any(item.geometry_schema != "rectified_quadrilaterals_v1" for item in pseudo):
            raise ValueError("Rectified quadrilateral snapshots require consistent geometry schema")
        quad_records = tuple(
            quadrilateral_record(page, by_id[page.page_id], osr_scope=osr_scope) for page in pages
        )
        if not any(group.quadrilaterals for record in quad_records for group in record.groups):
            raise ValueError("Rectified SKE snapshot contains no character geometry")
        return quad_records
    records = tuple(
        SegmentationRecord(
            page,
            by_id[page.page_id].groups,
            by_id[page.page_id].ignored,
            SegmentationAugmentation.TARGET_ADAPTATION,
            weighted_line_regions(page, by_id[page.page_id]),
        )
        for page in pages
    )
    # Keep rejected pages in the epoch. Their unknown text is masked; their
    # known background can still supervise the model without inventing boxes.
    if not any(record.groups for record in records):
        raise ValueError("Target segmentation has no accepted character groups")
    return records


class SegmentationDataset(Dataset[tuple[Tensor, ...]]):
    def __init__(self, records: tuple[SegmentationSample, ...], patch_size: int) -> None:
        rectangular_records = tuple(r for r in records if isinstance(r, SegmentationRecord))
        if any(
            record.line_weights
            and record.augmentation != SegmentationAugmentation.TARGET_ADAPTATION
            for record in rectangular_records
        ):
            raise ValueError("Weighted lines require target adaptation augmentation")
        self.records = records
        self.patch_size = patch_size

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, key: SampleKey) -> tuple[Tensor, ...]:
        record = self.records[key.index]
        image = read_rgb(record.page.image_path)
        if isinstance(record, QuadrilateralSegmentationRecord):
            try:
                maps, valid = render_quadrilateral_targets(
                    image.shape[1], image.shape[0], record.groups, record.confidence
                )
            except ValueError as error:
                raise ValueError(
                    f"Invalid quadrilateral supervision: page={record.page.page_id}, "
                    f"sample_seed={key.seed}: {error}"
                ) from error
            return augment_submitted_segmentation(
                image,
                maps,
                valid,
                self.patch_size,
                record.augmentation,
                key.seed,
            )
        maps, valid = render_reference_targets(
            image.shape[1],
            image.shape[0],
            record.groups,
            record.ignored,
            weights=record.line_weights,
        )
        # Preserve historical rewrite preprocessing for rectangular records.
        # The submitted loader defined but did not call this pre-enlargement.
        scale = max(1.0, self.patch_size / min(image.shape[:2]))
        if scale > 1:
            size = (round(image.shape[1] * scale), round(image.shape[0] * scale))
            image = np.asarray(
                cv2.resize(image, size, interpolation=cv2.INTER_LINEAR), dtype=np.uint8
            )
            maps = np.stack(
                [cv2.resize(channel, size, interpolation=cv2.INTER_LINEAR) for channel in maps]
            )
            valid = np.asarray(
                cv2.resize(valid, size, interpolation=cv2.INTER_NEAREST), dtype=np.float32
            )
        return augment_segmentation(
            image, maps, valid, self.patch_size, record.augmentation, key.seed
        )


@dataclass(frozen=True)
class CharacterCache:
    path: Path
    count: int
    policy: CharacterAugmentation
    digest: str


class CharacterDataset(Dataset[tuple[Tensor, ...]]):
    def __init__(self, caches: tuple[CharacterCache, ...]) -> None:
        if not caches or any(cache.count < 1 for cache in caches):
            raise ValueError("Character training requires nonempty caches")
        self.caches = caches
        # Reopen memory maps inside each CPU worker rather than pickling pixels.
        self.crops: list[NDArray[np.uint8]] = []
        self.labels: list[NDArray[np.int64]] = []
        self.transforms = tuple(character_transform(cache.policy) for cache in caches)

    def __len__(self) -> int:
        return sum(cache.count for cache in self.caches)

    @property
    def digest(self) -> str:
        return sha256(
            json.dumps(
                [(cache.count, cache.policy.value, cache.digest) for cache in self.caches]
            ).encode()
        ).hexdigest()

    def __getitem__(self, key: SampleKey) -> tuple[Tensor, ...]:
        if not self.crops:
            self.crops = [
                np.load(cache.path / "crops.npy", mmap_mode="r", allow_pickle=False)
                for cache in self.caches
            ]
            self.labels = [
                np.load(cache.path / "labels.npy", mmap_mode="r", allow_pickle=False)
                for cache in self.caches
            ]
        index = key.index
        for pool, cache in enumerate(self.caches):
            if index < cache.count:
                image = torch.from_numpy(self.crops[pool][index].copy())
                label = int(self.labels[pool][index])
                if label < 0:
                    raise ValueError(f"Unknown training token in {cache.path}, index={index}")
                return augment_character(image, self.transforms[pool], key.seed), torch.tensor(
                    label, dtype=torch.long
                )
            index -= cache.count
        raise IndexError(f"Character sample {key.index} exceeds {len(self)} samples")
