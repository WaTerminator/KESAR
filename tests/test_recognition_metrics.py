"""Keep line-normalized metrics distinct from CER and detection coverage."""

from pathlib import Path

import pytest
from PIL import Image

from kesar.artifacts.predictions import read_raw_predictions, write_raw_predictions
from kesar.data.adapters import read_gbachd_page
from kesar.diagnostics.recognition_metrics import (
    TextPair,
    audit_predictions,
    normalized_edit_similarity,
    regroup_raw_characters,
    summarize_text_pairs,
)
from kesar.geometry import box_polygon
from kesar.types import (
    Box,
    CharacterPrediction,
    LinePrediction,
    PageCharacterPrediction,
    PagePrediction,
)


def test_line_macro_normalization_preserves_lengths_empty_strings_and_unicode() -> None:
    result = summarize_text_pairs(
        (TextPair("p", "1", "甲", "错"), TextPair("p", "2", "乙" * 9, "乙" * 9))
    )
    assert result.cer == 0.1 and result.one_minus_ned == 0.5
    assert normalized_edit_similarity("", "") == 1.0
    assert normalized_edit_similarity("", "甲") == 0.0
    assert normalized_edit_similarity("𠀀|#", "𠀀#") == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="exactly once"):
        summarize_text_pairs((TextPair("p", "1", "甲", "甲"), TextPair("p", "1", "甲", "甲")))


def test_empty_reference_lines_and_extra_predictions_are_not_hidden(tmp_path: Path) -> None:
    image = tmp_path / "p.png"
    Image.new("RGB", (100, 100), "white").save(image)
    first, second, extra = (Box(5, 5, 25, 45), Box(35, 5, 55, 45), Box(65, 5, 85, 45))
    page = read_gbachd_page(
        image,
        [
            {"points": [v for point in box_polygon(box) for v in point], "transcription": text}
            for box, text in ((first, "甲"), (second, "乙"))
        ],
        "val",
    )
    prediction = PagePrediction(
        page.page_id,
        (
            LinePrediction(box_polygon(first), (first,), "甲", (1.0,)),
            LinePrediction(box_polygon(extra), (extra,), "外", (1.0,)),
        ),
    )
    result = audit_predictions((page,), (prediction,))
    assert result["detected_matched_lines_only"]["one_minus_ned"] == 1.0
    assert result["all_reference_lines_with_misses"]["one_minus_ned"] == 0.5
    assert result["union_line_one_minus_ned"] == pytest.approx(1 / 3)
    assert result["complete_page"]["cer"] == 1.0
    assert result["conditioned_on_reference_lines_retained_crops"]["empty_predictions"] == 1
    assert result["conditioned_nonempty_lines_only"]["one_minus_ned"] == 1.0


def test_raw_crops_recover_discarded_candidates_without_hiding_empty_lines(tmp_path: Path) -> None:
    image = tmp_path / "p.png"
    Image.new("RGB", (100, 100), "white").save(image)
    boxes = (Box(5, 5, 25, 45), Box(35, 5, 55, 45), Box(65, 5, 85, 45))
    page = read_gbachd_page(
        image,
        [
            {"points": [v for point in box_polygon(box) for v in point], "transcription": text}
            for box, text in zip(boxes, ("甲", "𠀀", "乙"))
        ],
        "val",
    )
    raw = PageCharacterPrediction(
        page.page_id,
        (CharacterPrediction(boxes[0], "甲", 0.9), CharacterPrediction(boxes[1], "𠀀", 0.8)),
    )
    path = tmp_path / "raw.jsonl"
    write_raw_predictions(path, (raw,))
    assert read_raw_predictions(path) == (raw,)
    pairs = regroup_raw_characters(page, raw)
    assert tuple(pair.prediction for pair in pairs) == ("甲", "𠀀", "")
    metrics = summarize_text_pairs(pairs)
    assert metrics.lines == 3 and metrics.empty_predictions == 1
    assert metrics.one_minus_ned == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="Duplicate character"):
        regroup_raw_characters(page, PageCharacterPrediction(page.page_id, raw.characters * 2))
    with pytest.raises(ValueError, match="Unicode code point"):
        CharacterPrediction(boxes[0], "甲乙", 0.9)
    with pytest.raises(ValueError, match="finite"):
        CharacterPrediction(boxes[0], "甲", float("nan"))
