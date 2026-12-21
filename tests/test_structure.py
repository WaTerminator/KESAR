import numpy as np

from kesar.reasoning.structure import INITIAL_STRUCTURE, StructureResult, revise_structure
from kesar.types import Box, Rejected, RejectReason


def test_horizontal_merge_and_immutable_inputs() -> None:
    foreground = np.zeros((40, 30), dtype=np.float32)
    foreground[5:15, 5:15] = 1
    before = foreground.copy()
    boxes = (Box(5, 5, 10, 15), Box(11, 5, 15, 15))
    result = revise_structure(
        boxes, foreground, np.ones_like(foreground, dtype=bool), 1, INITIAL_STRUCTURE
    )
    assert isinstance(result, StructureResult)
    assert result.boxes == (Box(5, 5, 15, 15),)
    assert result.edits[0].rule == "merge_horizontal"
    np.testing.assert_array_equal(before, foreground)
    assert boxes == (Box(5, 5, 10, 15), Box(11, 5, 15, 15))


def test_tall_candidate_requires_foreground_valley() -> None:
    foreground = np.zeros((50, 30), dtype=np.float32)
    foreground[5:15, 5:15] = 1
    foreground[17:27, 5:15] = 1
    foreground[32:42, 5:15] = 1
    mask = np.ones_like(foreground, dtype=bool)
    boxes = (Box(5, 5, 15, 27), Box(5, 32, 15, 42))
    result = revise_structure(boxes, foreground, mask, 3, INITIAL_STRUCTURE)
    assert isinstance(result, StructureResult) and len(result.boxes) == 3
    assert any(edit.rule == "split_tall" for edit in result.edits)
    foreground[5:27, 5:15] = 1
    rejected = revise_structure(boxes, foreground, mask, 3, INITIAL_STRUCTURE)
    assert isinstance(rejected, Rejected)
    assert rejected.reason == RejectReason.NO_RELIABLE_SCALE


def test_vertical_fragments_and_empty_foreground() -> None:
    foreground = np.zeros((50, 30), dtype=np.float32)
    foreground[5:15, 5:15] = 1
    foreground[30:40, 5:15] = 1
    mask = np.ones_like(foreground, dtype=bool)
    boxes = (Box(5, 5, 15, 9), Box(5, 10, 15, 15), Box(5, 30, 15, 40))
    result = revise_structure(boxes, foreground, mask, 2, INITIAL_STRUCTURE)
    assert isinstance(result, StructureResult) and len(result.boxes) == 2
    assert any(edit.rule == "merge_vertical_fragments" for edit in result.edits)
    assert isinstance(revise_structure(boxes, foreground * 0, mask, 2, INITIAL_STRUCTURE), Rejected)
    assert isinstance(revise_structure(boxes, foreground, mask, 0, INITIAL_STRUCTURE), Rejected)


def test_parallel_columns_are_not_silently_treated_as_one_vertical_line() -> None:
    foreground = np.ones((60, 100), dtype=np.float32)
    boxes = (Box(5, 5, 25, 25), Box(55, 5, 75, 25))
    result = revise_structure(
        boxes, foreground, np.ones_like(foreground, dtype=bool), 2, INITIAL_STRUCTURE
    )
    assert isinstance(result, Rejected)
    assert result.reason == RejectReason.UNSUPPORTED_LAYOUT
