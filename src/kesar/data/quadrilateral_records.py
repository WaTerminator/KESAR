"""Adapt persisted SKE geometry to explicit quadrilateral training records."""

from dataclasses import dataclass

import cv2
import numpy as np

from kesar.character_geometry import CharacterGeometry, Quadrilateral, TextDirection
from kesar.data.augmentation import SegmentationAugmentation
from kesar.data.quadrilateral_targets import ConfidenceRegion
from kesar.data.targets import source_groups
from kesar.reasoning.recombination import OSRScope
from kesar.types import PageRecord, Polygon, PseudoPage


@dataclass(frozen=True)
class QuadrilateralSegmentationRecord:
    page: PageRecord
    groups: tuple[CharacterGeometry, ...]
    confidence: tuple[ConfidenceRegion, ...]
    augmentation: SegmentationAugmentation = SegmentationAugmentation.TARGET_ADAPTATION

    def __post_init__(self) -> None:
        if self.augmentation not in (
            SegmentationAugmentation.SOURCE_ADAPTATION,
            SegmentationAugmentation.TARGET_ADAPTATION,
        ):
            raise ValueError("Submitted quadrilateral records require adaptation augmentation")


def submitted_source_records(
    pages: tuple[PageRecord, ...],
) -> tuple[QuadrilateralSegmentationRecord, ...]:
    """Use submitted projection and transforms with all valid source characters.

    TKH provides rectangular character annotations. The rewrite's explicit
    grouping keeps ambiguous membership as singletons, rather than silently
    dropping unconsumed characters with the old sequential-pointer algorithm.
    """
    records: list[QuadrilateralSegmentationRecord] = []
    for page in pages:
        if page.split != "train" or not page.annotated or not page.characters:
            raise ValueError(
                f"Source quadrilateral records require character-annotated training data: {page.page_id}"
            )
        groups = tuple(
            CharacterGeometry(
                tuple(
                    Quadrilateral(
                        ((box.x0, box.y0), (box.x1, box.y0), (box.x1, box.y1), (box.x0, box.y1))
                    )
                    for box in group
                ),
                TextDirection.VERTICAL,
            )
            for group in source_groups(page)
        )
        confidence = tuple(
            ConfidenceRegion(line.polygon, 0.0)
            for line in page.lines
            if line.ignore_reason is not None
        )
        records.append(
            QuadrilateralSegmentationRecord(
                page, groups, confidence, SegmentationAugmentation.SOURCE_ADAPTATION
            )
        )
    return tuple(records)


def submitted_confidence_polygon(polygon: Polygon) -> Polygon:
    """Match the submitted loader: four points as given, other polygons bounded."""
    if len(polygon) == 4:
        return polygon
    x, y, width, height = cv2.boundingRect(np.asarray(polygon, dtype=np.float32))
    return ((x, y), (x + width, y), (x + width, y + height), (x, y + height))


def quadrilateral_record(
    page: PageRecord, pseudo: PseudoPage, *, osr_scope: OSRScope = OSRScope.ALL_LINES
) -> QuadrilateralSegmentationRecord:
    if page.split != "train" or not page.annotated or page.characters:
        raise ValueError(f"Quad supervision requires line-only training data: {page.page_id}")
    if (
        pseudo.page_id != page.page_id
        or pseudo.stage not in ("ske", "ske_refresh", "osr")
        or pseudo.geometry_schema != "rectified_quadrilaterals_v1"
        or len(pseudo.lines) != len(page.lines)
    ):
        raise ValueError(f"Quadrilateral supervision identity mismatch: {page.page_id}")
    groups: list[CharacterGeometry] = []
    confidence: list[ConfidenceRegion] = []
    for reference, line in zip(page.lines, pseudo.lines):
        if (reference.line_id, reference.polygon) != (line.line_id, line.polygon):
            raise ValueError(f"Quad line identity/order differs: {page.page_id}/{line.line_id}")
        ignored = reference.ignore_reason is not None
        if ignored != (line.status == "ignored_annotation"):
            raise ValueError(f"Quad ignore status differs: {page.page_id}/{line.line_id}")
        rejected = pseudo.stage in ("ske_refresh", "osr") and line.status in (
            "no_foreground",
            "no_feasible_partition",
        )
        if rejected and (line.boxes or line.geometry is not None):
            raise ValueError(f"Rejected T5 line retains geometry: {page.page_id}/{line.line_id}")
        if not ignored and not rejected:
            if line.geometry is None or not reference.text:
                raise ValueError(
                    f"Missing quad geometry/transcription: {page.page_id}/{line.line_id}"
                )
            if line.status != "accepted" and not (
                pseudo.stage == "ske" and line.status == "empty_after_ink_filter"
            ):
                raise ValueError(f"Unexpected rectified SKE outcome: {line.status}")
            # Local OSR covers its selected windows and preserves unresolved SKE spans.
            if (
                pseudo.stage == "osr"
                and osr_scope != OSRScope.LCS_LOCAL
                and len(line.boxes) != len(reference.text)
            ):
                raise ValueError(f"OSR must cover every character: {page.page_id}/{line.line_id}")
            if (line.status == "accepted") != bool(line.geometry.quadrilaterals):
                raise ValueError(
                    f"Quad status and geometry disagree: {page.page_id}/{line.line_id}"
                )
            groups.append(line.geometry)
        confidence.append(
            ConfidenceRegion(
                submitted_confidence_polygon(reference.polygon),
                0.0 if ignored or rejected else line.supervision_weight,
            )
        )
    return QuadrilateralSegmentationRecord(page, tuple(groups), tuple(confidence))
