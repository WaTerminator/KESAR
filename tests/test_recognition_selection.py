"""Keep validation checkpoint choice aligned with all-line recognition quality."""

from dataclasses import replace

import pytest

from kesar.artifacts.recognition_selection import (
    RecognitionCandidate,
    choose_recognition_candidate,
)


def test_selection_prefers_macro_ned_over_cer_after_strict_detection_floor() -> None:
    lower_cer = RecognitionCandidate(1, "a", 0.94, 0.10, 0.89)
    higher_ned = RecognitionCandidate(2, "b", 0.94, 0.12, 0.92)
    ineligible = RecognitionCandidate(3, "c", 0.935, 0.01, 0.99)
    assert choose_recognition_candidate((lower_cer, higher_ned, ineligible), 0.935) == higher_ned
    with pytest.raises(ValueError, match="strictly exceeds"):
        choose_recognition_candidate((ineligible,), 0.935)


def test_selection_ties_use_cer_then_earlier_epoch_independently_of_order() -> None:
    first = RecognitionCandidate(1, "a", 0.94, 0.11, 0.92)
    second = RecognitionCandidate(2, "b", 0.94, 0.10, 0.92)
    third = RecognitionCandidate(3, "c", 0.94, 0.10, 0.92)
    assert choose_recognition_candidate((third, second, first), 0.935) == second
    with pytest.raises(ValueError, match="unique"):
        choose_recognition_candidate((first, first), 0.935)


@pytest.mark.parametrize(
    "field,value",
    (
        ("line_f1", float("nan")),
        ("cer", float("inf")),
        ("conditional_one_minus_ned", float("nan")),
        ("cer", -0.1),
        ("epoch", 0),
    ),
)
def test_selection_rejects_invalid_candidates(field: str, value: float | int) -> None:
    candidate = RecognitionCandidate(1, "a", 0.94, 0.10, 0.92)
    with pytest.raises(ValueError, match="Invalid recognition candidate"):
        choose_recognition_candidate((replace(candidate, **{field: value}),), 0.935)
