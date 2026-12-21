"""Reuse only the image-dependent inputs of a single frozen T5 during T6."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from kesar.data.images import read_hashed_rgb
from kesar.data.vocabulary import Vocabulary
from kesar.inference.config import DecodeConfig
from kesar.inference.segmentation import segment_image
from kesar.models.recognition import Recognizer
from kesar.models.segmentation import Segmenter
from kesar.runtime.distributed import DistributedContext, gather_objects, shard_indices
from kesar.training.candidate_batches import Pixels, candidate_pixels, predicted_indices
from kesar.training.line_assignment import recognition_line_groups
from kesar.training.pseudo import match_predictions
from kesar.training.recipes import MatchingTeacher
from kesar.types import Box, PageRecord, PseudoPage


@dataclass(frozen=True)
class RefreshInputs:
    """Groups stay local to the rank. Only the crops need to be shared with rank zero."""

    pages: tuple[PageRecord, ...]
    segmenter_digest: str
    teacher: MatchingTeacher
    decode: DecodeConfig
    groups: dict[str, tuple[tuple[Box, ...] | None, ...]]
    paths: dict[str, Path]

    def check_restored(self, records: tuple[PseudoPage, ...]) -> None:
        """A resumed epoch may already have labels but still need to build its crop cache."""
        for page in records:
            if page.page_id in self.groups:
                boxes = tuple(group or () for group in self.groups[page.page_id])
                if boxes != tuple(line.boxes for line in page.lines):
                    raise ValueError(f"Restored T6 candidate order changed: {page.page_id}")

    def predict(
        self, page: PageRecord, recognizer: Recognizer, vocabulary: Vocabulary, device: torch.device
    ) -> PseudoPage:
        groups = self.groups[page.page_id]
        pixels = np.load(self.paths[page.page_id], mmap_mode="c", allow_pickle=False)
        indices = predicted_indices(pixels, recognizer, device, self.decode.recognition_batch)
        return match_predictions(page, self.teacher, vocabulary, groups, indices)

    def accepted_pixels(self, page: PseudoPage) -> Pixels:
        """Select this epoch's newly aligned characters in their original training order."""
        pixels = np.load(self.paths[page.page_id], mmap_mode="r", allow_pickle=False)
        boxes = [box for line in page.lines for box in line.boxes]
        if len(boxes) != len(pixels):
            raise ValueError(f"Frozen candidate count changed: {page.page_id}")
        # Identical boxes select identical pixels, including overlapping lines.
        position = {box: i for i, box in enumerate(boxes)}
        indices = [position[char.box] for char in page.characters]
        return np.asarray(pixels[indices], dtype=np.uint8)


def prepare_refresh_inputs(
    directory: Path,
    pages: tuple[PageRecord, ...],
    teacher: MatchingTeacher,
    segmenter: Segmenter,
    segmenter_digest: str,
    decode: DecodeConfig,
    context: DistributedContext,
) -> RefreshInputs:
    """Each owner decodes and crops its own shard once. Rebuild on process restart."""
    if segmenter.training or any(p.requires_grad for p in segmenter.parameters()):
        raise ValueError("T6 requires a frozen evaluation segmenter")
    local_paths: dict[str, Path] = {}
    groups: dict[str, tuple[tuple[Box, ...] | None, ...]] = {}
    for index in shard_indices(len(pages), context):
        page = pages[index]
        if page.split != "train" or not page.annotated or page.characters:
            raise ValueError(f"T6 requires line-only training pages: {page.page_id}")
        image, digest = read_hashed_rgb(Path(page.image_path))
        if digest != page.image_sha256:
            raise ValueError(f"Training image changed: {page.image_path}")
        scores = segment_image(image, segmenter, context.device, decode.short_side)
        assigned = recognition_line_groups(page, scores, decode, teacher.line_assignment)
        lines = tuple(
            boxes if annotation.ignore_reason is None else None
            for annotation, boxes in zip(page.lines, assigned, strict=True)
        )
        groups[page.page_id] = lines
        candidates = tuple(box for boxes in lines if boxes for box in boxes)
        pixels = candidate_pixels(image, candidates, decode.character_size, None)
        path = directory / f"{index}.npy"
        with path.open("xb") as stream:
            np.save(stream, pixels, allow_pickle=False)
        local_paths[page.page_id] = path
    # Publish only closed files. A resumed snapshot may need the cache immediately.
    paths = {
        page_id: path
        for shard in gather_objects(local_paths, context)
        for page_id, path in shard.items()
    }
    return RefreshInputs(pages, segmenter_digest, teacher, decode, groups, paths)
