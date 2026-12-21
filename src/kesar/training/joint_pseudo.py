"""Matched T5 proposals. Score a page in batches and solve each line independently."""

import json
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import NDArray

from kesar.character_geometry import TextDirection, pixel_envelope
from kesar.data.vocabulary import Vocabulary
from kesar.geometry import BoolImage, RGBImage, box_polygon, union_boxes
from kesar.inference.config import DecodeConfig
from kesar.inference.scores import PageScores
from kesar.inference.structure_regions import StructureProcedure
from kesar.inference.submitted_structure import (
    RectifiedLine,
    project_line_geometry,
    rectify_annotated_line,
    submitted_page_region,
)
from kesar.models.recognition import Recognizer
from kesar.reasoning.local_osr import Window, local_windows
from kesar.reasoning.recombination import candidate_intervals, solve_target_columns, split_boxes
from kesar.reasoning.submitted_structure import count_confidence, ordered_quads, shape_proposals
from kesar.training.candidate_batches import (
    Pixels,
    candidate_pixels,
    predicted_indices,
    target_probabilities,
)
from kesar.training.config import OSRScope
from kesar.training.recipes import JointTeacher
from kesar.types import (
    Box,
    LineAnnotation,
    PageRecord,
    PseudoLine,
    PseudoPage,
    Rejected,
    RejectReason,
)


@dataclass(frozen=True)
class RecombinationInput:
    fragments: tuple[Box, ...]
    intervals: tuple[tuple[int, int], ...]
    targets: tuple[int, ...]
    pixels: Pixels


@dataclass(frozen=True)
class AnchorInput:
    """Original crops for top-1 prediction, and the line view for local recropping."""

    targets: tuple[int, ...]
    pixels: Pixels
    image: RGBImage
    mask: BoolImage | None


@dataclass(frozen=True)
class ProposedLine:
    annotation: LineAnnotation
    frame: RectifiedLine | tuple[int, int]
    boxes: tuple[Box, ...]
    recombination: RecombinationInput | AnchorInput | None


@dataclass(frozen=True)
class JointPage:
    page: PageRecord
    lines: tuple[ProposedLine | PseudoLine, ...]


def validate_joint_inputs(
    page: PageRecord,
    image: RGBImage,
    scores: PageScores,
    teacher: JointTeacher,
    procedure: StructureProcedure,
) -> None:
    if page.split != "train" or not page.annotated or page.characters:
        raise ValueError(f"T5 requires line-only training data: {page.page_id}")
    if image.shape != (page.height, page.width, 3) or (scores.page_width, scores.page_height) != (
        page.width,
        page.height,
    ):
        raise ValueError(f"T5 requires aligned training pixels and scores: {page.page_id}")
    if teacher.procedure != procedure:
        raise ValueError(f"Incompatible T5 procedure: {page.page_id}")


def rejected_line(line: LineAnnotation, rejection: Rejected) -> PseudoLine:
    return PseudoLine(
        line.line_id, line.polygon, (), (), str(rejection.reason), rejection.detail, "", 0, 0
    )


def prepare_line(
    line: LineAnnotation,
    frame: RectifiedLine | tuple[int, int],
    boxes: tuple[Box, ...],
    targets: tuple[int, ...],
    image: RGBImage,
    mask: BoolImage | None,
    teacher: JointTeacher,
    size: int,
) -> ProposedLine | PseudoLine:
    """Keep the pre-split count, eligibility and confidence identical in both arms."""
    count = len(boxes) * 2
    if not boxes:
        return rejected_line(
            line, Rejected(RejectReason.NO_FOREGROUND, "No SKE proposals before recombination")
        )
    if not len(targets) <= count <= teacher.max_fragments * len(targets):
        return rejected_line(
            line,
            Rejected(
                RejectReason.NO_FEASIBLE_PARTITION, f"fragments={count}, targets={len(targets)}"
            ),
        )
    # Keeping each original pair of halves covers the entire line without scoring crops.
    if teacher.stage == "ske_refresh" or (
        teacher.osr_scope == OSRScope.COUNT_MISMATCH and len(boxes) == len(targets)
    ):
        return ProposedLine(line, frame, boxes, None)

    if teacher.osr_scope == OSRScope.LCS_LOCAL:
        pixels = _pixels(frame, boxes, image, mask, size)
        return ProposedLine(line, frame, boxes, AnchorInput(targets, pixels, image, mask))
    request = _request(frame, boxes, targets, image, mask, teacher.max_fragments, size)
    return ProposedLine(line, frame, boxes, request)


def _pixels(
    frame: RectifiedLine | tuple[int, int],
    crops: tuple[Box, ...],
    image: RGBImage,
    mask: BoolImage | None,
    size: int,
) -> Pixels:
    if isinstance(frame, RectifiedLine):
        # Convert inclusive endpoints only for classification, never for projection.
        h, w = image.shape[:2]
        crops = tuple(Box(b.x0, b.y0, min(w, b.x1 + 1), min(h, b.y1 + 1)) for b in crops)
    return candidate_pixels(image, crops, size, mask)


def _request(
    frame: RectifiedLine | tuple[int, int],
    boxes: tuple[Box, ...],
    targets: tuple[int, ...],
    image: RGBImage,
    mask: BoolImage | None,
    max_fragments: int,
    size: int,
) -> RecombinationInput:
    horizontal = isinstance(frame, RectifiedLine) and frame.horizontal
    fragments = split_boxes(
        boxes, TextDirection.HORIZONTAL if horizontal else TextDirection.VERTICAL
    )
    intervals = candidate_intervals(len(fragments), max_fragments)
    crops = tuple(union_boxes(fragments[start:stop]) for start, stop in intervals)
    pixels = _pixels(frame, crops, image, mask, size)
    return RecombinationInput(fragments, intervals, targets, pixels)


def _score_page(
    requests: tuple[RecombinationInput, ...],
    recognizer: Recognizer,
    device: torch.device,
    batch_size: int,
) -> tuple[NDArray[np.float32], ...]:
    if not requests:
        return ()
    pixels = np.concatenate([request.pixels for request in requests])
    # Duplicate characters occupy separate transcript positions. Padding is discarded
    # before the DP. No crop, target, or score can straddle two line assignments.
    width = max(len(request.targets) for request in requests)
    columns = np.zeros((len(pixels), width), dtype=np.int64)
    spans: list[tuple[int, int, int]] = []
    start = 0
    for request in requests:
        stop = start + len(request.intervals)
        length = len(request.targets)
        columns[start:stop, :length] = request.targets
        spans.append((start, stop, length))
        start = stop
    recognizer.eval()
    scores = target_probabilities(pixels, columns, recognizer, device, batch_size)
    return tuple(scores[start:stop, :length] for start, stop, length in spans)


def _local_repairs(
    proposals: tuple[tuple[ProposedLine, AnchorInput], ...],
    recognizer: Recognizer,
    device: torch.device,
    decode: DecodeConfig,
    max_fragments: int,
) -> Iterator[tuple[tuple[Box, ...], str]]:
    """Recognize original boxes once, then batch just the selected windows on the page."""
    if not proposals:
        return
    recognizer.eval()
    pixels = np.concatenate([source.pixels for _, source in proposals])
    winners = predicted_indices(pixels, recognizer, device, decode.recognition_batch)
    offset = 0
    plans: list[tuple[tuple[int, ...], tuple[Window, ...]]] = []
    requests: list[RecombinationInput] = []
    for line, source in proposals:
        stop = offset + len(line.boxes)
        predicted = tuple(winners[offset:stop])
        offset = stop
        windows = local_windows(predicted, source.targets, max_fragments)
        plans.append((predicted, windows))
        for window in windows:
            requests.append(
                _request(
                    line.frame,
                    line.boxes[window.box_start : window.box_stop],
                    source.targets[window.text_start : window.text_stop],
                    source.image,
                    source.mask,
                    max_fragments,
                    decode.character_size,
                )
            )

    scores = _score_page(tuple(requests), recognizer, device, decode.recognition_batch)
    jobs = zip(requests, scores, strict=True)
    for (line, _), (predicted, windows) in zip(proposals, plans, strict=True):
        repaired: list[Box] = []
        start = 0
        for window in windows:
            repaired.extend(line.boxes[start : window.box_start])
            request, columns = next(jobs)
            result = solve_target_columns(
                len(request.fragments), request.intervals, columns, max_fragments
            )
            if isinstance(result, Rejected):
                raise RuntimeError(f"Feasible local OSR window failed: {window}, {result.detail}")
            repaired.extend(
                union_boxes(request.fragments[s.start : s.stop]) for s in result.segments
            )
            start = window.box_stop
        repaired.extend(line.boxes[start:])
        # Keep enough evidence to reconstruct the anchors and check untouched boundaries.
        detail = json.dumps({"predicted": predicted, "windows": windows}, separators=(",", ":"))
        yield tuple(repaired), f"OSR local {detail}"


def _project(
    page: PageRecord, line: ProposedLine, boxes: tuple[Box, ...], detail: str
) -> PseudoLine:
    annotation = line.annotation
    if isinstance(line.frame, RectifiedLine):
        geometry = project_line_geometry(
            line.frame,
            np.asarray([box_polygon(box) for box in boxes], dtype=np.float32),
            page.width,
            page.height,
        )
        projected = tuple(
            pixel_envelope(q, page.width, page.height) for q in geometry.quadrilaterals
        )
        weight = max(0.5, count_confidence(len(line.boxes), len(annotation.text)))
    else:
        x, y = line.frame
        projected = tuple(Box(b.x0 + x, b.y0 + y, b.x1 + x, b.y1 + y) for b in boxes)
        weight = 1.0
        geometry = None
    return PseudoLine(
        annotation.line_id,
        annotation.polygon,
        projected,
        (),
        "accepted",
        detail,
        "",
        0,
        0,
        weight,
        geometry,
    )


def finish_joint_page(
    prepared: JointPage,
    teacher: JointTeacher,
    recognizer: Recognizer | None,
    device: torch.device,
    decode: DecodeConfig,
) -> PseudoPage:
    page = prepared.page
    if (teacher.stage == "osr") != (recognizer is not None):
        raise ValueError(f"Incompatible T5 teacher models: {page.page_id}")
    requests = tuple(
        item.recombination
        for item in prepared.lines
        if isinstance(item, ProposedLine) and isinstance(item.recombination, RecombinationInput)
    )
    anchors = tuple(
        (item, item.recombination)
        for item in prepared.lines
        if isinstance(item, ProposedLine) and isinstance(item.recombination, AnchorInput)
    )
    local = (
        _local_repairs(anchors, recognizer, device, decode, teacher.max_fragments)
        if recognizer is not None
        else iter(())
    )
    scores = iter(
        _score_page(requests, recognizer, device, decode.recognition_batch)
        if recognizer is not None
        else ()
    )
    lines: list[PseudoLine] = []
    for item in prepared.lines:
        if isinstance(item, PseudoLine):
            lines.append(item)
            continue
        request = item.recombination
        if request is None:
            boxes = item.boxes
            detail = (
                f"SKE refresh candidates={len(boxes)}"
                if teacher.stage == "ske_refresh"
                else f"OSR kept equal count={len(boxes)}"
            )
        elif isinstance(request, AnchorInput):
            boxes, detail = next(local)
        else:
            result = solve_target_columns(
                len(request.fragments), request.intervals, next(scores), teacher.max_fragments
            )
            if isinstance(result, Rejected):
                lines.append(rejected_line(item.annotation, result))
                continue
            lengths = tuple(s.stop - s.start for s in result.segments)
            detail = f"OSR score={result.score}; fragments={lengths}"
            boxes = tuple(union_boxes(request.fragments[s.start : s.stop]) for s in result.segments)
        try:
            lines.append(_project(page, item, boxes, detail))
        except ValueError as error:
            raise ValueError(
                f"Invalid T5 supervision: page={page.page_id}, line={item.annotation.line_id}: {error}"
            ) from error
    return PseudoPage(
        page.page_id,
        teacher.stage,
        tuple(lines),
        "rectified_quadrilaterals_v1"
        if teacher.procedure == StructureProcedure.RECTIFIED_QUADS
        else None,
    )


def prepare_rectified(
    page: PageRecord,
    image: RGBImage,
    scores: PageScores,
    teacher: JointTeacher,
    vocabulary: Vocabulary,
    decode: DecodeConfig,
) -> JointPage:
    validate_joint_inputs(page, image, scores, teacher, StructureProcedure.RECTIFIED_QUADS)
    region = submitted_page_region(scores)
    lines: list[ProposedLine | PseudoLine] = []
    for line in page.lines:
        if line.ignore_reason is not None:
            lines.append(
                PseudoLine(
                    line.line_id,
                    line.polygon,
                    (),
                    (),
                    "ignored_annotation",
                    line.ignore_reason,
                    "",
                    0,
                    0,
                )
            )
            continue
        targets = vocabulary.encode(line.text)
        try:
            view = rectify_annotated_line(image, region, line.polygon)
            shapes = shape_proposals(view.region, view.image, view.mask, line.text, view.width)
            quads = ordered_quads(shapes, view.horizontal)
            boxes = tuple(
                Box(float(q[0, 0]), float(q[0, 1]), float(q[2, 0]), float(q[2, 1])) for q in quads
            )
            lines.append(
                prepare_line(
                    line,
                    view,
                    boxes,
                    targets,
                    view.image,
                    view.mask != 0 if view.mask is not None else None,
                    teacher,
                    decode.character_size,
                )
            )
        except ValueError as error:
            raise ValueError(
                f"Invalid T5 supervision: page={page.page_id}, line={line.line_id}: {error}"
            ) from error
    return JointPage(page, tuple(lines))


def rectified_joint_pseudo(
    page: PageRecord,
    image: RGBImage,
    scores: PageScores,
    teacher: JointTeacher,
    recognizer: Recognizer | None,
    vocabulary: Vocabulary,
    device: torch.device,
    decode: DecodeConfig,
) -> PseudoPage:
    prepared = prepare_rectified(page, image, scores, teacher, vocabulary, decode)
    return finish_joint_page(prepared, teacher, recognizer, device, decode)
