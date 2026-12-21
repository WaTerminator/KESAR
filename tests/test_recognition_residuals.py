"""Keep seen/unseen text diagnostics faithful to full evaluation denominators."""

from dataclasses import replace

import pytest

from kesar.diagnostics.recognition_metrics import TextPair
from kesar.diagnostics.recognition_residuals import (
    EditOperation,
    align_text,
    audit_residuals,
    summarize_residuals,
)
from kesar.geometry import box_polygon
from kesar.types import (
    Box,
    CharacterAnnotation,
    CharacterPrediction,
    LineAnnotation,
    LinePrediction,
    PageCharacterPrediction,
    PagePrediction,
    PageRecord,
)


@pytest.mark.parametrize(
    ("reference", "prediction", "expected"),
    (
        ("", "𠀀甲", (EditOperation("insertion", "", "𠀀"), EditOperation("insertion", "", "甲"))),
        ("甲乙", "甲", (EditOperation("match", "甲", "甲"), EditOperation("deletion", "乙", ""))),
        (
            "甲乙",
            "乙甲",
            (EditOperation("substitution", "甲", "乙"), EditOperation("substitution", "乙", "甲")),
        ),
        (
            "Ａ a",
            "A a",
            (
                EditOperation("substitution", "Ａ", "A"),
                EditOperation("match", " ", " "),
                EditOperation("match", "a", "a"),
            ),
        ),
    ),
)
def test_alignment_preserves_unicode_empty_text_and_historical_tie_rule(
    reference: str, prediction: str, expected: tuple[EditOperation, ...]
) -> None:
    assert align_text(reference, prediction) == expected


def test_reference_denominators_keep_misses_and_exclude_insertions() -> None:
    pairs = (
        TextPair("p", "1", "甲𠀀", "甲错"),
        TextPair("p", "2", "乙", ""),
        TextPair("p", "3", "", "甲外"),
    )
    result = summarize_residuals(pairs, frozenset({"甲"}))
    assert result.text_metrics.reference_characters == 3
    assert result.text_metrics.edits == 4
    assert result.text_metrics.empty_predictions == 1
    assert result.source_seen.reference_characters == 1 and result.source_seen.matches == 1
    assert result.source_seen.match_fraction == 1
    assert result.source_unseen.reference_characters == 2
    assert result.source_unseen.substitutions == 1 and result.source_unseen.deletions == 1
    assert result.source_unseen.match_fraction == 0
    assert result.inserted_tokens.source_seen == 1 and result.inserted_tokens.source_unseen == 1
    assert summarize_residuals((), frozenset()).source_seen.match_fraction is None
    with pytest.raises(ValueError, match="single Unicode"):
        summarize_residuals(pairs, frozenset({"甲乙"}))


def _fixture() -> tuple[PageRecord, PagePrediction, PageCharacterPrediction]:
    boxes = tuple(Box(x, 5, x + 20, 45) for x in (5, 35, 65, 95))
    page = PageRecord(
        "p",
        "GBACHD",
        "unused.png",
        "0" * 64,
        "0" * 64,
        120,
        50,
        "val",
        True,
        (
            LineAnnotation("1", box_polygon(boxes[0]), "甲", None),
            LineAnnotation("2", box_polygon(boxes[1]), "𠀀", None),
            LineAnnotation("3", box_polygon(boxes[2]), "", "illegible"),
        ),
        (),
        (),
    )
    prediction = PagePrediction(
        "p",
        tuple(
            LinePrediction(box_polygon(boxes[index]), (boxes[index],), token, (1.0,))
            for index, token in ((0, "甲"), (2, "忽"), (3, "外"))
        ),
    )
    raw = PageCharacterPrediction(
        "p", (CharacterPrediction(boxes[0], "甲", 1.0), CharacterPrediction(boxes[1], "𠀀", 1.0))
    )
    return page, prediction, raw


def test_raw_candidates_and_deployment_misses_extras_and_ignored_lines_stay_distinct() -> None:
    page, prediction, raw = _fixture()
    result = audit_residuals((page,), (prediction,), (raw,), frozenset({"甲"}))
    deployed = result.deployment_reference_lines_with_misses
    assert deployed.text_metrics.lines == 2 and deployed.text_metrics.empty_predictions == 1
    assert deployed.source_seen.matches == 1 and deployed.source_unseen.deletions == 1
    assert deployed.text_metrics.edits == 1 and result.deployment_extra_prediction_edits == 1
    assert result.conditional_all_raw_candidates.source_unseen.matches == 1
    assert result.conditional_all_raw_candidates.text_metrics.edits == 0


def test_raw_page_scope_and_target_character_isolation_are_enforced() -> None:
    page, prediction, raw = _fixture()
    for incomplete in ((), (raw, raw)):
        with pytest.raises(ValueError, match="same target pages exactly once"):
            audit_residuals((page,), (prediction,), incomplete, frozenset({"甲"}))
    annotated = replace(page, characters=(CharacterAnnotation(Box(5, 5, 25, 45), "甲"),))
    with pytest.raises(ValueError, match="line-only target"):
        audit_residuals((annotated,), (prediction,), (raw,), frozenset({"甲"}))
