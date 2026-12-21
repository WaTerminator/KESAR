"""Training-line assignment preserves crops and the line-only supervision boundary."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from kesar.data.vocabulary import Vocabulary
from kesar.geometry import box_polygon
from kesar.inference.character_regions import decode_character_boxes
from kesar.inference.config import INITIAL_DECODE
from kesar.inference.scores import PageScores, project_boxes
from kesar.reasoning.matching import MatchingObjective
from kesar.training.config import read_reference_config
from kesar.training.line_assignment import (
    ABMLineAssignment,
    recognition_line_groups,
    validate_line_assignment,
)
from kesar.training.stages import stage_identity
from kesar.types import Box, CharacterAnnotation, LineAnnotation, PageRecord, PseudoStage


def sparse_training_page() -> tuple[PageRecord, PageScores]:
    maps = np.zeros((2, 128, 96), dtype=np.float32)
    maps[0, 10:18, 16:24] = 0.9
    maps[0, 80:88, 16:24] = 0.9
    maps.flags.writeable = False
    page = PageRecord(
        "page",
        "fixture",
        "unused.png",
        "image",
        "pixels",
        192,
        256,
        "train",
        True,
        (LineAnnotation("long", box_polygon(Box(0, 0, 80, 220)), "甲乙", None),),
        (),
        (),
    )
    return page, PageScores(maps, 192, 256, 2.0)


def test_training_lines_recover_unmatched_candidates_without_resizing_or_forcing_labels() -> None:
    page, scores = sparse_training_page()
    assert recognition_line_groups(page, scores, INITIAL_DECODE, ABMLineAssignment.PREDICTED) == (
        None,
    )
    original = scores.native.copy()
    expected = project_boxes(
        decode_character_boxes(scores.native[0], INITIAL_DECODE), 2.0, page.width, page.height
    )
    assert len(expected) == 2
    groups = recognition_line_groups(page, scores, INITIAL_DECODE, ABMLineAssignment.ANNOTATED)
    assert groups == (expected,)
    # This layer must not force the candidate count to match the transcription.
    different_text = replace(page, lines=(replace(page.lines[0], text="甲乙丙丁"),))
    assert (
        recognition_line_groups(different_text, scores, INITIAL_DECODE, ABMLineAssignment.ANNOTATED)
        == groups
    )
    np.testing.assert_array_equal(scores.native, original)


def test_ignored_overlap_is_rejected_and_boundary_centers_are_kept() -> None:
    page, scores = sparse_training_page()
    main = replace(page.lines[0], polygon=box_polygon(Box(41, 0, 100, 220)))
    ignored = LineAnnotation("ignored", box_polygon(Box(20, 140, 60, 200)), "", "invalid_text")
    empty = LineAnnotation("empty", box_polygon(Box(120, 0, 180, 220)), "丙", None)
    page = replace(page, lines=(main, ignored, empty))
    boxes = project_boxes(
        decode_character_boxes(scores.native[0], INITIAL_DECODE), 2.0, page.width, page.height
    )
    assert boxes[0].center[0] == 41
    assert recognition_line_groups(page, scores, INITIAL_DECODE, ABMLineAssignment.ANNOTATED) == (
        (boxes[0],),
        (),
        (),
    )


def test_assignment_rejects_validation_test_and_target_character_truth() -> None:
    page, scores = sparse_training_page()
    invalid = (
        replace(page, split="val"),
        replace(page, split="test"),
        replace(page, annotated=False),
        replace(page, characters=(CharacterAnnotation(Box(1, 1, 2, 2), "甲"),)),
    )
    for candidate in invalid:
        with pytest.raises(ValueError, match="training pages without character truth"):
            recognition_line_groups(candidate, scores, INITIAL_DECODE, ABMLineAssignment.ANNOTATED)


@pytest.mark.parametrize("stage", ("raw", "ske", "direct", "osr"))
def test_annotated_line_policy_is_explicitly_abm_only(stage: PseudoStage) -> None:
    validate_line_assignment(stage, ABMLineAssignment.PREDICTED)
    validate_line_assignment("abm", ABMLineAssignment.ANNOTATED)
    with pytest.raises(ValueError, match="ABM recognition stage"):
        validate_line_assignment(stage, ABMLineAssignment.ANNOTATED)


def test_reference_config_keeps_default_and_binds_independent_optional_policies(
    tmp_path: Path,
) -> None:
    baseline = Path("configs/mth.json")
    document = json.loads(baseline.read_text())
    assert read_reference_config(baseline).abm_line_assignment == ABMLineAssignment.PREDICTED
    omitted = {
        key: value
        for key, value in document.items()
        if key not in ("abm_line_assignment", "abm_objective")
    }
    default_candidate = tmp_path / "default_candidate.json"
    default_candidate.write_text(json.dumps(omitted))
    parsed_default = read_reference_config(default_candidate)
    assert parsed_default.abm_line_assignment == ABMLineAssignment.ANNOTATED
    assert parsed_default.abm_objective == MatchingObjective.ANCHORS
    candidate = tmp_path / "candidate.json"
    document["abm_line_assignment"] = ABMLineAssignment.ANNOTATED.value
    candidate.write_text(json.dumps(document))
    parsed = read_reference_config(candidate)
    assert parsed.abm_line_assignment == ABMLineAssignment.ANNOTATED
    assert parsed.abm_objective == MatchingObjective.COVERAGE
    document["abm_objective"] = MatchingObjective.ANCHORS.value
    candidate.write_text(json.dumps(document))
    assert read_reference_config(candidate).abm_objective == MatchingObjective.ANCHORS
    document["abm_line_assignment"] = "unsupported"
    candidate.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="ABMLineAssignment"):
        read_reference_config(candidate)
    document["abm_line_assignment"] = ABMLineAssignment.ANNOTATED.value
    document["unrecognized_field"] = 1
    candidate.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="fields differ"):
        read_reference_config(candidate)


def test_abm_checkpoint_identity_binds_assignment_and_objective() -> None:
    base = read_reference_config(Path("configs/mth.json"))
    variants = (
        base,
        replace(base, abm_line_assignment=ABMLineAssignment.ANNOTATED),
        replace(base, abm_objective=MatchingObjective.ANCHORS),
    )
    identities = tuple(
        stage_identity(
            "resnet34",
            config.abductive_recognition,
            config,
            Vocabulary(("甲",)),
            "data",
            "implementation",
            ("teacher",),
            "abm",
        )
        for config in variants
    )
    assert len({identity.config_sha256 for identity in identities}) == 3
