"""Assign unchanged character candidates to line-supervised training targets."""

from enum import StrEnum

from kesar.evaluation import associate_lines
from kesar.geometry import assign_boxes_to_polygons
from kesar.inference.character_regions import decode_character_boxes
from kesar.inference.config import DecodeConfig
from kesar.inference.lines import decode_lines
from kesar.inference.scores import PageScores, project_boxes
from kesar.types import Box, PageRecord, PseudoStage


class ABMLineAssignment(StrEnum):
    PREDICTED = "predicted_lines"
    ANNOTATED = "annotated_lines_v1"


def validate_line_assignment(stage: PseudoStage, assignment: ABMLineAssignment) -> None:
    if assignment == ABMLineAssignment.ANNOTATED and stage != "abm":
        raise ValueError("Annotated training-line assignment requires the ABM recognition stage")


def recognition_line_groups(
    page: PageRecord,
    scores: PageScores,
    decode: DecodeConfig,
    assignment: ABMLineAssignment,
) -> tuple[tuple[Box, ...] | None, ...]:
    """Return candidates per training line; None denotes an unmatched predicted line.

    The opt-in annotated policy uses only training-line geometry. It preserves
    raw candidate boxes and their native order, including ambiguous candidates
    covered by an ignored polygon in the rejection decision. Labels still come
    exclusively from the subsequent ABM alignment.
    """
    if page.split != "train" or not page.annotated or page.characters:
        raise ValueError(
            "Line assignment requires annotated training pages without character truth"
        )
    if assignment == ABMLineAssignment.ANNOTATED:
        boxes = project_boxes(
            decode_character_boxes(scores.native[0], decode),
            scores.pixels_per_score,
            page.width,
            page.height,
        )
        return assign_boxes_to_polygons(tuple(line.polygon for line in page.lines), boxes)
    if assignment != ABMLineAssignment.PREDICTED:
        raise ValueError(f"Unsupported ABM line assignment: {assignment}")
    predicted = decode_lines(scores, decode)
    eligible = tuple(index for index, line in enumerate(page.lines) if line.ignore_reason is None)
    pairs = associate_lines(
        tuple(line.polygon for line in predicted),
        tuple(page.lines[index].polygon for index in eligible),
        0.5,
    )
    by_target = {eligible[target]: predicted[index].boxes for index, target in pairs}
    return tuple(by_target.get(index) for index in range(len(page.lines)))
