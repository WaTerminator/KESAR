"""SKE geometric heuristics with foreground checks and explicit edit traces."""

from collections.abc import Callable
from dataclasses import dataclass
from math import ceil, floor
from statistics import mean

import numpy as np

from kesar.geometry import BoolImage, FloatImage, integer_bounds, union_boxes
from kesar.types import Box, Rejected, RejectReason


@dataclass(frozen=True)
class StructureConfig:
    min_aspect: float
    max_aspect: float
    horizontal_overlap: float
    max_horizontal_gap: float
    tall_ratio: float
    short_ratio: float
    max_vertical_gap: float
    valley_ratio: float
    foreground_threshold: float
    min_foreground_fraction: float
    min_mask_fraction: float
    max_count_error: float


INITIAL_STRUCTURE = StructureConfig(
    0.55, 1.8, 0.65, 0.35, 1.7, 0.55, 0.25, 0.7, 0.2, 0.015, 0.7, 0.5
)


@dataclass(frozen=True)
class StructureEdit:
    rule: str
    before: tuple[Box, ...]
    after: tuple[Box, ...]


@dataclass(frozen=True)
class StructureResult:
    boxes: tuple[Box, ...]
    edits: tuple[StructureEdit, ...]
    reference_height: float
    count_error: float


def _supported(box: Box, foreground: FloatImage, mask: BoolImage, config: StructureConfig) -> bool:
    x0, y0, x1, y1 = integer_bounds(box, foreground.shape[1], foreground.shape[0])
    local_mask = mask[y0:y1, x0:x1]
    return bool(
        np.mean(local_mask) >= config.min_mask_fraction
        and np.mean((foreground[y0:y1, x0:x1] >= config.foreground_threshold) & local_mask)
        >= config.min_foreground_fraction
    )


def revise_structure(
    boxes: tuple[Box, ...],
    foreground: FloatImage,
    mask: BoolImage,
    expected_characters: int,
    config: StructureConfig,
) -> StructureResult | Rejected:
    """Revise vertical single-line candidates; never force a requested count.

    Foreground is the model's region map, not character truth. Masks isolate a
    training line from adjacent lines. Thresholds describe a heuristic rather
    than a global consistency optimizer.
    """

    def revise_split(box: Box, parts: tuple[Box, ...]) -> StructureEdit | Rejected:
        if not all(_supported(part, foreground, mask, config) for part in parts):
            return Rejected(
                RejectReason.NO_FOREGROUND, "A proposed split has insufficient foreground"
            )
        return StructureEdit("split_tall", (box,), parts)

    return _revise_structure(boxes, foreground, mask, expected_characters, config, revise_split)


def _revise_structure(
    boxes: tuple[Box, ...],
    foreground: FloatImage,
    mask: BoolImage,
    expected_characters: int,
    config: StructureConfig,
    revise_split: Callable[[Box, tuple[Box, ...]], StructureEdit | Rejected],
) -> StructureResult | Rejected:
    if foreground.ndim != 2 or mask.shape != foreground.shape or not np.isfinite(foreground).all():
        raise ValueError("SKE requires finite region scores and an equally sized line mask")
    if expected_characters < 1:
        return Rejected(
            RejectReason.MISSING_TRANSCRIPTION, "SKE requires a nonempty line transcription"
        )
    if not 0 < config.min_aspect < config.max_aspect or config.tall_ratio <= 1:
        raise ValueError("Invalid SKE shape thresholds")
    for box in boxes:
        integer_bounds(box, foreground.shape[1], foreground.shape[0])
    if not boxes or not np.any((foreground >= config.foreground_threshold) & mask):
        return Rejected(RejectReason.NO_FOREGROUND, "No supported character candidates")
    current = list(sorted(boxes, key=lambda b: (b.center[1], b.center[0])))
    edits: list[StructureEdit] = []
    merged = True
    while merged:
        merged = False
        for index, first in enumerate(current):
            for other in range(index + 1, len(current)):
                second = current[other]
                vertical_overlap = max(0.0, min(first.y1, second.y1) - max(first.y0, second.y0))
                gap = max(0.0, max(first.x0, second.x0) - min(first.x1, second.x1))
                union = union_boxes((first, second))
                if (
                    vertical_overlap / min(first.height, second.height) >= config.horizontal_overlap
                    and gap <= config.max_horizontal_gap * max(first.height, second.height)
                    and union.width / union.height <= config.max_aspect
                    and _supported(union, foreground, mask, config)
                ):
                    current = [box for k, box in enumerate(current) if k not in (index, other)] + [
                        union
                    ]
                    current.sort(key=lambda b: (b.center[1], b.center[0]))
                    edits.append(StructureEdit("merge_horizontal", (first, second), (union,)))
                    merged = True
                    break
            if merged:
                break
    regular = [b for b in current if config.min_aspect <= b.width / b.height <= config.max_aspect]
    for index, first in enumerate(current):
        for second in current[index + 1 :]:
            overlap = max(0.0, min(first.y1, second.y1) - max(first.y0, second.y0))
            if overlap / min(first.height, second.height) >= config.horizontal_overlap:
                return Rejected(
                    RejectReason.UNSUPPORTED_LAYOUT,
                    "Unresolved horizontal adjacency within a vertical line",
                )
    if not regular:
        return Rejected(
            RejectReason.NO_RELIABLE_SCALE, "No approximately square candidate establishes a scale"
        )
    reference = mean(b.height for b in regular)
    split: list[Box] = []
    supported_children: set[Box] = set()
    for box in current:
        if box.height <= config.tall_ratio * reference:
            split.append(box)
            continue
        pieces = max(2, round(box.height / reference))
        x0, y0, x1, y1 = integer_bounds(box, foreground.shape[1], foreground.shape[0])
        profile = np.mean(foreground[y0:y1, x0:x1] * mask[y0:y1, x0:x1], axis=1)
        cuts: list[float] = [box.y0]
        for step in range(1, pieces):
            center = box.y0 + box.height * step / pieces
            low = max(y0 + 1, floor(center - reference * 0.22))
            high = min(y1 - 1, ceil(center + reference * 0.22))
            if high <= low:
                break
            cut = low + int(np.argmin(profile[low - y0 : high - y0]))
            if profile[cut - y0] > config.valley_ratio * float(np.max(profile)) or cut <= cuts[-1]:
                break
            cuts.append(float(cut))
        if len(cuts) != pieces:
            return Rejected(
                RejectReason.NO_RELIABLE_SCALE, "Tall candidate lacks supported separation valleys"
            )
        cuts.append(box.y1)
        revised = tuple(Box(box.x0, a, box.x1, b) for a, b in zip(cuts, cuts[1:]))
        edit = revise_split(box, revised)
        if isinstance(edit, Rejected):
            return edit
        split.extend(edit.after)
        supported_children.update(edit.after)
        edits.append(edit)
    current = sorted(split, key=lambda b: (b.center[1], b.center[0]))
    revised_boxes: list[Box] = []
    index = 0
    while index < len(current):
        box = current[index]
        if box.height < config.short_ratio * reference and index + 1 < len(current):
            next_box = current[index + 1]
            combined = union_boxes((box, next_box))
            if (
                next_box.y0 - box.y1 <= config.max_vertical_gap * reference
                and combined.height <= config.tall_ratio * reference
                and _supported(combined, foreground, mask, config)
            ):
                edits.append(
                    StructureEdit("merge_vertical_fragments", (box, next_box), (combined,))
                )
                box, index = combined, index + 1
        if box.height < config.short_ratio * reference:
            left = max(0.0, box.center[1] - reference / 2)
            right = min(float(mask.shape[0]), box.center[1] + reference / 2)
            if revised_boxes:
                left = max(left, (revised_boxes[-1].y1 + box.y0) / 2)
            if index + 1 < len(current):
                right = min(right, (box.y1 + current[index + 1].y0) / 2)
            expanded = Box(box.x0, left, box.x1, right)
            if _supported(expanded, foreground, mask, config):
                edits.append(StructureEdit("expand_short", (box,), (expanded,)))
                box = expanded
        # An unchanged child retains the evidence that accepted its split. A
        # subsequently merged or expanded box must pass the ordinary support test.
        if box not in supported_children and not _supported(box, foreground, mask, config):
            return Rejected(
                RejectReason.NO_FOREGROUND, "Revised candidate is outside supported line foreground"
            )
        revised_boxes.append(box)
        index += 1
    count_error = abs(len(revised_boxes) - expected_characters) / expected_characters
    if count_error > config.max_count_error:
        return Rejected(
            RejectReason.UNSUPPORTED_LAYOUT, f"Character count discrepancy: {count_error:.3f}"
        )
    return StructureResult(tuple(revised_boxes), tuple(edits), reference, count_error)
