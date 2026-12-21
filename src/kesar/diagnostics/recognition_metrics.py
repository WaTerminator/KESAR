"""Report normalized edit scores with explicit line and detection denominators."""

import argparse
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from shapely.geometry import Point
from shapely.geometry import Polygon as Shape

from kesar.artifacts.predictions import read_predictions
from kesar.artifacts.serialization import file_hash, number, write_json
from kesar.data.manifests import read_pages
from kesar.evaluation import associate_lines, edit_distance, evaluate_pages
from kesar.types import Box, PageCharacterPrediction, PagePrediction, PageRecord


@dataclass(frozen=True)
class TextPair:
    page_id: str
    line_id: str
    reference: str
    prediction: str


@dataclass(frozen=True)
class TextMetrics:
    lines: int
    empty_predictions: int
    edits: int
    reference_characters: int
    cer: float | None
    one_minus_ned: float | None


def normalized_edit_similarity(prediction: str, reference: str) -> float:
    """Retain raw Unicode; each line is normalized by the longer string."""
    length = max(len(prediction), len(reference))
    return 1.0 - edit_distance(prediction, reference) / length if length else 1.0


def summarize_text_pairs(pairs: tuple[TextPair, ...]) -> TextMetrics:
    if len({(pair.page_id, pair.line_id) for pair in pairs}) != len(pairs):
        raise ValueError("Recognition reference lines must appear exactly once")
    edits = sum(edit_distance(pair.prediction, pair.reference) for pair in pairs)
    characters = sum(len(pair.reference) for pair in pairs)
    return TextMetrics(
        len(pairs),
        sum(not pair.prediction for pair in pairs),
        edits,
        characters,
        edits / characters if characters else None,
        sum(normalized_edit_similarity(pair.prediction, pair.reference) for pair in pairs)
        / len(pairs)
        if pairs
        else None,
    )


def regroup_retained_characters(
    reference: PageRecord, prediction: PagePrediction
) -> tuple[TextPair, ...]:
    """Condition on reference lines, using only previously retained predicted crops.

    This diagnostic does not recover candidates discarded by line detection.
    It reproduces the submitted center-in-buffered-line grouping while keeping
    empty lines and raw labels. It is not an end-to-end deployment score.
    """
    if reference.page_id != prediction.page_id or not reference.annotated:
        raise ValueError("Conditional recognition requires corresponding annotated pages")
    candidates: list[tuple[Box, str]] = []
    for predicted_line in prediction.lines:
        if len(predicted_line.boxes) != len(predicted_line.text):
            raise ValueError(f"Prediction text/crop count differs: {prediction.page_id}")
        for box, token in zip(predicted_line.boxes, predicted_line.text):
            candidates.append((box, token))
    return _regroup_characters(reference, tuple(candidates))


def regroup_raw_characters(
    reference: PageRecord, prediction: PageCharacterPrediction
) -> tuple[TextPair, ...]:
    """Condition every raw candidate on reference lines, retaining empty lines."""
    if reference.page_id != prediction.page_id or not reference.annotated:
        raise ValueError("Conditional recognition requires corresponding annotated pages")
    return _regroup_characters(
        reference, tuple((character.box, character.token) for character in prediction.characters)
    )


def _regroup_characters(
    reference: PageRecord, candidates: tuple[tuple[Box, str], ...]
) -> tuple[TextPair, ...]:
    if len({box for box, _ in candidates}) != len(candidates):
        raise ValueError(f"Duplicate character crop: {reference.page_id}")
    # The old matcher first sorts by x, then stably orders each line by top y.
    ordered = sorted(candidates, key=lambda item: item[0].x0)
    pairs: list[TextPair] = []
    for line in reference.lines:
        if line.ignore_reason is not None:
            continue
        shape = Shape(line.polygon).buffer(0.01)
        left, top, right, bottom = Shape(line.polygon).bounds
        selected = [
            (box, token)
            for box, token in ordered
            if left <= box.center[0] <= right
            and top <= box.center[1] <= bottom
            and box.x0 < right
            and box.x1 > left
            and box.y0 < bottom
            and box.y1 > top
            and shape.contains(Point(box.center))
        ]
        text = "".join(token for box, token in sorted(selected, key=lambda item: item[0].y0))
        pairs.append(TextPair(reference.page_id, line.line_id, line.text, text))
    return tuple(pairs)


def audit_predictions(
    references: tuple[PageRecord, ...], predictions: tuple[PagePrediction, ...]
) -> dict[str, object]:
    complete = evaluate_pages(references, predictions, 0.5)
    by_id = {page.page_id: page for page in predictions}
    matched: list[TextPair] = []
    all_reference: list[TextPair] = []
    conditioned: list[TextPair] = []
    for page in references:
        prediction = by_id[page.page_id]
        targets = tuple(line for line in page.lines if line.ignore_reason is None)
        pairs = associate_lines(
            tuple(line.polygon for line in prediction.lines),
            tuple(line.polygon for line in targets),
            0.5,
        )
        matched_by_target = {j: prediction.lines[i].text for i, j in pairs}
        for j, line in enumerate(targets):
            pair = TextPair(page.page_id, line.line_id, line.text, matched_by_target.get(j, ""))
            all_reference.append(pair)
            if j in matched_by_target:
                matched.append(pair)
        conditioned.extend(regroup_retained_characters(page, prediction))
    score_sum = sum(normalized_edit_similarity(p.prediction, p.reference) for p in matched)
    extra = int(number(complete["predicted_lines"], "predicted lines")) - len(matched)
    denominator = len(all_reference) + extra
    return {
        "complete_page": complete,
        "detected_matched_lines_only": asdict(summarize_text_pairs(tuple(matched))),
        "all_reference_lines_with_misses": asdict(summarize_text_pairs(tuple(all_reference))),
        "union_line_one_minus_ned": score_sum / denominator if denominator else None,
        "union_line_denominator": denominator,
        "extra_detected_lines": extra,
        "conditioned_on_reference_lines_retained_crops": asdict(
            summarize_text_pairs(tuple(conditioned))
        ),
        "conditioned_nonempty_lines_only": asdict(
            summarize_text_pairs(tuple(p for p in conditioned if p.prediction))
        ),
        "scope": "Raw Unicode; no character truth. Conditional diagnostics regroup retained predicted crops inside reference line polygons; empty lines stay in the main denominator. Full conditional evaluation must also recover raw candidates discarded by predicted-line grouping. Paper test equivalence is not established.",
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = audit_predictions(read_pages(args.manifest), read_predictions(args.predictions))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        args.output,
        {
            "schema": "recognition-metric-audit-v1",
            "manifest_sha256": file_hash(args.manifest),
            "predictions_sha256": file_hash(args.predictions),
            **report,
        },
    )


if __name__ == "__main__":
    main()
