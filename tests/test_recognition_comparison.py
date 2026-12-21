"""Check weighted paired comparisons without changing the reference population."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from kesar.artifacts.joint import JointRound
from kesar.artifacts.predictions import write_predictions
from kesar.geometry import box_polygon
from kesar.types import Box, LineAnnotation, LinePrediction, PagePrediction, PageRecord
from tools.analysis.compare_abm import PageStatistics, compare_counts, compare_pages, compare_rates
from tools.analysis.compare_joint import paired_deltas, shared_line_counts
from tools.analysis.joint_evidence import StageHistory, require_equal_updates


def test_shared_lines_count_length_errors_before_pooling_and_keep_geometry(tmp_path: Path) -> None:
    boxes = tuple(Box(x, 0, x + 10, 40) for x in (0, 15, 30, 45))
    targets = tuple(
        LineAnnotation(str(i), box_polygon(box), text, "ignored" if i == 3 else None)
        for i, (box, text) in enumerate(zip(boxes, ("甲乙", "丙", "丁", "戊"), strict=True))
    )
    page = PageRecord("p", "MTH", "p.jpg", "a" * 64, "b" * 64, 60, 40, "val", True, targets, (), ())
    first = LinePrediction(targets[0].polygon, (boxes[0],), "甲", (1.0,))
    second = LinePrediction(
        targets[1].polygon, (Box(15, 0, 25, 20), Box(15, 20, 25, 40)), "錯外", (1.0, 1.0)
    )
    extra = LinePrediction(targets[2].polygon, (boxes[2],), "丁", (1.0,))
    ignored = LinePrediction(targets[3].polygon, (boxes[3],), "戊", (1.0,))
    runs = {name: tmp_path / name for name in ("b2", "b3", "restricted")}
    for name, path in runs.items():
        path.mkdir()
        # The two shared predictions appear in reverse reference order.
        tail = (first, ignored) if name == "restricted" else (first, ignored, extra)
        before = PagePrediction("p", (second, *tail))
        after = PagePrediction("p", (replace(second, text="丙外"), *tail))
        write_predictions(path / "t5_t4_predictions.jsonl", (before,))
        write_predictions(path / "validation_predictions.jsonl", (after,))
    rows = shared_line_counts((page,), runs, JointRound(1, 1))
    assert rows["restricted_final"] == {
        "lines": 2,
        "reference_characters": 3,
        "boxes": 3,
        "length_error": 2,
        "edits": 2,
        "substitutions": 0,
        "deletions": 1,
        "insertions": 1,
    }
    assert rows["b3_t5"] == {**rows["restricted_final"], "edits": 3, "substitutions": 1}
    assert rows["b2_final"] == rows["restricted_final"]
    changed = replace(first, boxes=(Box(0, 0, 10, 35),))
    write_predictions(
        runs["restricted"] / "validation_predictions.jsonl",
        (PagePrediction("p", (second, changed, ignored)),),
    )
    with pytest.raises(ValueError, match="T6 changed T5 geometry"):
        shared_line_counts((page,), runs, JointRound(1, 1))


def test_prediction_dependent_denominators_are_pooled_per_arm() -> None:
    control = np.array(((2, 2), (0, 3), (0, 0)), dtype=np.float64)
    candidate = np.array(((3, 6), (1, 3), (1, 1)), dtype=np.float64)
    samples = np.array(((0, 1, 2), (0, 0, 2), (1, 1, 2)), dtype=np.int64)
    result = compare_rates(control, candidate, samples)
    assert result.candidate_minus_control == pytest.approx(0.1)
    assert result.pages_candidate_lower == result.pages_candidate_higher == 1
    assert result.eligible_pages == 2
    expected = np.quantile((0.1, 7 / 13 - 1, 3 / 7), (0.025, 0.975))
    assert result.paired_page_percentile_95_interval == pytest.approx(expected)
    with pytest.raises(ValueError, match="identical denominators"):
        paired_deltas({"cer": control}, {"cer": candidate}, samples)
    unavailable = paired_deltas(
        {"nonempty_one_minus_ned": candidate},
        {"nonempty_one_minus_ned": control},
        np.array(((2, 2, 2),), dtype=np.int64),
    )
    limited = unavailable["nonempty_one_minus_ned"]
    assert limited["paired_page_percentile_95_interval"] is None
    assert limited["candidate_minus_control"] == pytest.approx(-0.1)
    with pytest.raises(ValueError, match="denominator is empty"):
        paired_deltas({"cer": control}, {"cer": control}, np.array(((2, 2, 2),)))


def test_joint_comparison_rejects_budget_drift_despite_equal_epochs() -> None:
    row = {"epoch": 1, "steps": 5, "source_draws": 6, "target_draws": 14, "learning_rate": 0.001}
    left = StageHistory(1, (row,))
    require_equal_updates(left, StageHistory(1, ({**row, "loss": 0.5},)))
    with pytest.raises(ValueError, match="budgets differ"):
        require_equal_updates(left, StageHistory(1, ({**row, "target_draws": 12},)))


def test_aggregate_counts_are_not_an_average_of_page_percentages() -> None:
    control = np.array(((1, 1), (0, 9)), dtype=np.float64)
    candidate = np.array(((0, 1), (2, 9)), dtype=np.float64)
    samples = np.array(((0, 1), (0, 0), (1, 1)), dtype=np.int64)
    result = compare_counts(control, candidate, samples)
    assert result.control == 0.1 and result.candidate == 0.2
    assert result.candidate_minus_control == pytest.approx(0.1)
    assert result.pages_candidate_higher == result.pages_candidate_lower == 1
    assert result.pages_equal == 0 and result.eligible_pages == 2
    low, high = result.paired_page_percentile_95_interval
    assert low < 0 < high


def test_same_population_gives_zero_difference_and_reversal_negates_interval() -> None:
    control = np.array(((2, 7), (4, 5), (0, 0)), dtype=np.float64)
    candidate = np.array(((1, 7), (5, 5), (0, 0)), dtype=np.float64)
    samples = np.array(((0, 1, 2), (0, 0, 2), (1, 1, 2)), dtype=np.int64)
    same = compare_counts(control, control, samples)
    assert same.candidate_minus_control == 0
    assert same.paired_page_percentile_95_interval == (0, 0)
    assert same.pages_equal == same.eligible_pages == 2
    forward = compare_counts(control, candidate, samples)
    reverse = compare_counts(candidate, control, samples)
    assert forward.candidate_minus_control == -reverse.candidate_minus_control
    assert reverse.paired_page_percentile_95_interval == pytest.approx(
        tuple(-value for value in reversed(forward.paired_page_percentile_95_interval))
    )


def test_count_validation_rejects_changed_denominators_and_invalid_samples() -> None:
    control = np.array(((2, 7), (4, 5)), dtype=np.float64)
    samples = np.array(((0, 1),), dtype=np.int64)
    with pytest.raises(ValueError, match="identical denominators"):
        compare_counts(control, np.array(((2, 7), (4, 6)), dtype=np.float64), samples)
    with pytest.raises(ValueError, match="valid page samples"):
        compare_counts(control, control, np.array(((0, 2),), dtype=np.int64))
    with pytest.raises(ValueError, match="denominator is empty"):
        compare_counts(np.zeros((2, 2)), np.zeros((2, 2)), samples)


def test_page_comparison_keeps_one_order_and_all_four_metric_denominators() -> None:
    pages = (
        PageStatistics("a", 1, 10, 0.8, 2, 7, 8, 1, 2),
        PageStatistics("b", 2, 20, 2.0, 3, 11, 12, 5, 8),
    )
    result = compare_pages(pages, pages)
    assert result["complete_cer"].control == 3 / 30
    assert result["conditional_one_minus_ned"].control == pytest.approx(2.8 / 5)
    assert result["conditional_seen_match_fraction"].control == 18 / 20
    assert result["conditional_unseen_match_fraction"].control == 6 / 10
    assert all(row.paired_page_percentile_95_interval == (0, 0) for row in result.values())
    with pytest.raises(ValueError, match="identical nonempty page order"):
        compare_pages(pages, tuple(reversed(pages)))
