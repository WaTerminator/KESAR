"""Apply structure, matching and recombination knowledge to training lines."""

from dataclasses import dataclass

import cv2
import numpy as np
import torch

from kesar.data.vocabulary import Vocabulary
from kesar.geometry import (
    BoolImage,
    FloatImage,
    RGBImage,
    integer_bounds,
    polygon_bounds,
    polygon_mask,
)
from kesar.inference.characters import character_candidates, score_characters
from kesar.inference.config import DecodeConfig
from kesar.inference.scores import PageScores
from kesar.inference.segmentation import segment_image
from kesar.inference.structure_regions import (
    StructureProcedure,
    validate_structure_procedure,
)
from kesar.models.recognition import Recognizer
from kesar.models.segmentation import Segmenter
from kesar.reasoning.matching import MatchingObjective, abductive_match, anchor_preserving_match
from kesar.reasoning.structure import INITIAL_STRUCTURE, StructureConfig, revise_structure
from kesar.training.joint_pseudo import (
    JointPage,
    ProposedLine,
    finish_joint_page,
    prepare_line,
    rectified_joint_pseudo,
    rejected_line,
    validate_joint_inputs,
)
from kesar.training.line_assignment import (
    ABMLineAssignment,
    recognition_line_groups,
)
from kesar.training.recipes import JointTeacher, MatchingTeacher, StructureTeacher, Teacher
from kesar.training.rectified_pseudo import rectified_structure_pseudo
from kesar.types import (
    Box,
    CharacterAnnotation,
    PageRecord,
    PseudoLine,
    PseudoPage,
    Rejected,
    RejectReason,
    StructureStage,
)


@dataclass(frozen=True)
class LocalStructure:
    boxes: tuple[Box, ...]
    detail: str


def _region_map(scores: PageScores) -> FloatImage:
    """Expand only the region channel; structural labels never use affinity."""
    return np.asarray(
        cv2.resize(
            scores.native[0],
            (scores.page_width, scores.page_height),
            interpolation=cv2.INTER_LINEAR,
        ).clip(0, 1),
        dtype=np.float32,
    )


def _structure_proposal(
    region: FloatImage,
    mask: BoolImage,
    text: str,
    stage: StructureStage,
    decode: DecodeConfig,
    structure: StructureConfig,
) -> LocalStructure | Rejected:
    candidates = character_candidates(region, mask, decode)
    if stage == "raw":
        return LocalStructure(
            candidates, "Unmodified character candidates inside the training line mask"
        )
    revised = revise_structure(candidates, region, mask, len(text), structure)
    if isinstance(revised, Rejected):
        return revised
    return LocalStructure(
        revised.boxes, f"SKE edits={revised.edits!r}; count_error={revised.count_error}"
    )


def generate_structure_pseudo(
    page: PageRecord,
    scores: PageScores,
    stage: StructureStage,
    vocabulary: Vocabulary,
    decode: DecodeConfig,
    structure: StructureConfig,
    *,
    procedure: StructureProcedure = StructureProcedure.RESPONSE_SUPPORTED,
    image: RGBImage | None = None,
) -> PseudoPage:
    """CPU-only postprocessing of immutable teacher maps, safe to run in threads."""
    validate_structure_procedure(stage, procedure)
    if page.split != "train" or not page.annotated or page.characters:
        raise ValueError(
            "Target pseudo labels require annotated training pages without character truth"
        )
    if procedure == StructureProcedure.RECTIFIED_QUADS:
        if image is None or image.shape != (page.height, page.width, 3):
            raise ValueError(
                "Submitted SKE requires the original page pixels aligned with its record"
            )
        if (scores.page_width, scores.page_height) != (page.width, page.height):
            raise ValueError("Submitted SKE teacher scores and page dimensions differ")
        return rectified_structure_pseudo(page, image, scores, vocabulary)
    region_map = _region_map(scores)
    results: list[PseudoLine] = []
    for line in page.lines:
        if line.ignore_reason is not None:
            results.append(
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
        vocabulary.encode(line.text)
        x0, y0, x1, y1 = integer_bounds(polygon_bounds(line.polygon), page.width, page.height)
        mask = polygon_mask(tuple((x - x0, y - y0) for x, y in line.polygon), x1 - x0, y1 - y0)
        proposal = _structure_proposal(
            region_map[y0:y1, x0:x1], mask, line.text, stage, decode, structure
        )
        if isinstance(proposal, Rejected):
            results.append(
                PseudoLine(
                    line.line_id,
                    line.polygon,
                    (),
                    (),
                    str(proposal.reason),
                    proposal.detail,
                    "",
                    0,
                    0,
                )
            )
            continue
        boxes = tuple(
            Box(box.x0 + x0, box.y0 + y0, box.x1 + x0, box.y1 + y0) for box in proposal.boxes
        )
        results.append(
            PseudoLine(
                line.line_id,
                line.polygon,
                boxes,
                (),
                "accepted" if boxes else "no_foreground",
                proposal.detail,
                "",
                0,
                0,
            )
        )
    return PseudoPage(page.page_id, stage, tuple(results))


def validate_teacher_models(teacher: Teacher, recognizer: Recognizer | None) -> None:
    if teacher.stage in ("raw", "ske", "ske_refresh"):
        if recognizer is not None:
            raise ValueError(f"The {teacher.stage} teacher uses only the segmentation model")
    elif recognizer is None:
        raise ValueError(f"The {teacher.stage} teacher requires a recognition model")


def generate_pseudo(
    page: PageRecord,
    image: RGBImage,
    teacher: Teacher,
    segmenter: Segmenter,
    recognizer: Recognizer | None,
    vocabulary: Vocabulary,
    device: torch.device,
    decode: DecodeConfig,
) -> PseudoPage:
    if page.split != "train" or not page.annotated or page.characters:
        raise ValueError(
            "Target pseudo labels require annotated training pages without character truth"
        )
    stage = teacher.stage
    validate_teacher_models(teacher, recognizer)
    # The submitted weak-segmentation teacher used short side 960 in
    # make_charbox.inference_word_box; recognition/inference used 768.
    short_side = (
        decode.short_side if stage in ("direct", "abm") else decode.segmentation_teacher_short_side
    )
    scores = segment_image(image, segmenter, device, short_side)
    if isinstance(teacher, StructureTeacher):
        return generate_structure_pseudo(
            page,
            scores,
            teacher.stage,
            vocabulary,
            decode,
            INITIAL_STRUCTURE,
            procedure=teacher.procedure,
            image=image,
        )
    if isinstance(teacher, JointTeacher):
        if teacher.procedure == StructureProcedure.RECTIFIED_QUADS:
            return rectified_joint_pseudo(
                page, image, scores, teacher, recognizer, vocabulary, device, decode
            )
        return rectangular_joint_pseudo(
            page, image, scores, teacher, recognizer, vocabulary, device, decode
        )
    assert recognizer is not None
    groups = recognition_line_groups(page, scores, decode, teacher.line_assignment)
    winners: list[int] = []
    for annotation, candidates in zip(page.lines, groups, strict=True):
        if annotation.ignore_reason is not None or not candidates:
            continue
        probabilities = score_characters(
            image,
            candidates,
            None,
            recognizer,
            device,
            decode.character_size,
            decode.recognition_batch,
        )
        winners.extend(probabilities.argmax(axis=1).tolist())
    return match_predictions(page, teacher, vocabulary, groups, winners)


def match_predictions(
    page: PageRecord,
    teacher: MatchingTeacher,
    vocabulary: Vocabulary,
    groups: tuple[tuple[Box, ...] | None, ...],
    indices: list[int],
) -> PseudoPage:
    """Split the ordered predictions by training line before any alignment or propagation."""
    offset = 0
    results: list[PseudoLine] = []
    for line_index, line in enumerate(page.lines):
        if line.ignore_reason is not None:
            results.append(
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
        vocabulary.encode(line.text)
        boxes = groups[line_index]
        if boxes is None:
            results.append(
                PseudoLine(
                    line.line_id,
                    line.polygon,
                    (),
                    (),
                    "unmatched_line",
                    "No predicted line with sufficient geometric overlap",
                    "",
                    0,
                    0,
                )
            )
            continue
        stop = offset + len(boxes)
        predicted = tuple(vocabulary.tokens[index] for index in indices[offset:stop])
        offset = stop
        # K=1 is the same deterministic LCS objective, without propagation.
        matcher = (
            anchor_preserving_match
            if teacher.objective == MatchingObjective.ANCHORS
            else abductive_match
        )
        alignment = matcher(predicted, tuple(line.text), teacher.anchor_distance)
        characters = tuple(
            CharacterAnnotation(boxes[pair.prediction], line.text[pair.target])
            for pair in alignment.matches
        )
        status = "accepted" if characters else "no_anchors"
        detail = f"objective={teacher.objective.value}; propagations={alignment.propagations!r}"
        if teacher.line_assignment == ABMLineAssignment.ANNOTATED:
            status = status if boxes else "no_candidates"
            detail += f"; line_assignment={teacher.line_assignment.value}"
        results.append(
            PseudoLine(
                line.line_id,
                line.polygon,
                boxes,
                characters,
                status,
                detail,
                "".join(predicted),
                sum(pair.direct for pair in alignment.matches),
                sum(not pair.direct for pair in alignment.matches),
                propagated_indices=tuple(
                    index for index, pair in enumerate(alignment.matches) if not pair.direct
                ),
            )
        )
    if offset != len(indices):
        raise ValueError(f"Predictions do not cover training candidates: {page.page_id}")
    return PseudoPage(page.page_id, teacher.stage, tuple(results))


def prepare_rectangular(
    page: PageRecord,
    image: RGBImage,
    scores: PageScores,
    teacher: JointTeacher,
    vocabulary: Vocabulary,
    decode: DecodeConfig,
) -> JointPage:
    validate_joint_inputs(page, image, scores, teacher, StructureProcedure.RESPONSE_SUPPORTED)
    region_map = _region_map(scores)
    results: list[ProposedLine | PseudoLine] = []
    for line in page.lines:
        if line.ignore_reason is not None:
            results.append(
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
        bounds = polygon_bounds(line.polygon)
        # The legacy response-supported SKE orders proposals only top to bottom.
        # Do not impose a vertical order on an explicitly wide multi-character line.
        if len(targets) > 1 and bounds.height / bounds.width <= 0.5:
            results.append(
                rejected_line(
                    line,
                    Rejected(
                        RejectReason.UNSUPPORTED_LAYOUT,
                        "Horizontal line with vertical rectangular SKE",
                    ),
                )
            )
            continue
        x0, y0, x1, y1 = integer_bounds(bounds, page.width, page.height)
        mask = polygon_mask(tuple((x - x0, y - y0) for x, y in line.polygon), x1 - x0, y1 - y0)
        proposal = _structure_proposal(
            region_map[y0:y1, x0:x1], mask, line.text, "ske", decode, INITIAL_STRUCTURE
        )
        if isinstance(proposal, Rejected):
            results.append(rejected_line(line, proposal))
            continue
        results.append(
            prepare_line(
                line,
                (x0, y0),
                proposal.boxes,
                targets,
                image[y0:y1, x0:x1],
                mask,
                teacher,
                decode.character_size,
            )
        )
    return JointPage(page, tuple(results))


def rectangular_joint_pseudo(
    page: PageRecord,
    image: RGBImage,
    scores: PageScores,
    teacher: JointTeacher,
    recognizer: Recognizer | None,
    vocabulary: Vocabulary,
    device: torch.device,
    decode: DecodeConfig,
) -> PseudoPage:
    prepared = prepare_rectangular(page, image, scores, teacher, vocabulary, decode)
    return finish_joint_page(prepared, teacher, recognizer, device, decode)
