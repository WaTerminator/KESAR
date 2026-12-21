"""Evaluation."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon as ShapelyPolygon

from kesar.geometry import pairwise_polygon_iou
from kesar.types import PagePrediction, PageRecord, Polygon


def associate_lines(
    predicted: tuple[Polygon, ...], target: tuple[Polygon, ...], threshold: float
) -> tuple[tuple[int, int], ...]:
    """Maximize valid match count first, then total IoU; text never participates."""
    if not 0 < threshold <= 1:
        raise ValueError("IoU threshold must be in (0, 1]")
    if not predicted or not target:
        return ()
    overlaps = pairwise_polygon_iou(predicted, target)
    scores = np.where(overlaps >= threshold, 1 + overlaps / (min(overlaps.shape) + 1), 0)
    rows, columns = linear_sum_assignment(scores, maximize=True)
    return tuple((int(i), int(j)) for i, j in zip(rows, columns) if overlaps[i, j] >= threshold)


def edit_distance(predicted: str, target: str) -> int:
    previous = list(range(len(target) + 1))
    for i, p in enumerate(predicted, start=1):
        current = [i]
        for j, g in enumerate(target, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (p != g)))
        previous = current
    return previous[-1]


@dataclass(frozen=True)
class PageCounts:
    matched: int
    predicted: int
    target: int
    edits: int
    reference_characters: int
    ignored_predictions: int


def evaluate_page(
    reference: PageRecord, prediction: PagePrediction, threshold: float
) -> PageCounts:
    if reference.page_id != prediction.page_id or not reference.annotated:
        raise ValueError("Evaluation requires corresponding, annotated pages")
    targets = tuple(line for line in reference.lines if line.ignore_reason is None)
    ignored = tuple(
        ShapelyPolygon(line.polygon) for line in reference.lines if line.ignore_reason is not None
    )
    pairs = associate_lines(
        tuple(line.polygon for line in prediction.lines),
        tuple(line.polygon for line in targets),
        threshold,
    )
    matched_prediction = {i for i, _ in pairs}
    matched_target = {j for _, j in pairs}
    edits = sum(edit_distance(prediction.lines[i].text, targets[j].text) for i, j in pairs)
    edits += sum(len(line.text) for j, line in enumerate(targets) if j not in matched_target)
    ignored_predictions = 0
    for i, line in enumerate(prediction.lines):
        if i in matched_prediction:
            continue
        shape = ShapelyPolygon(line.polygon)
        if any(shape.intersection(area).area / shape.area >= threshold for area in ignored):
            ignored_predictions += 1
        else:
            edits += len(line.text)
    return PageCounts(
        len(pairs),
        len(prediction.lines) - ignored_predictions,
        len(targets),
        edits,
        sum(len(line.text) for line in targets),
        ignored_predictions,
    )


def evaluate_pages(
    references: tuple[PageRecord, ...], predictions: tuple[PagePrediction, ...], threshold: float
) -> dict[str, object]:
    by_id = {prediction.page_id: prediction for prediction in predictions}
    if len(by_id) != len(predictions) or len({page.page_id for page in references}) != len(
        references
    ):
        raise ValueError("Evaluation page IDs must be unique")
    if set(by_id) != {page.page_id for page in references}:
        raise ValueError("Predictions must include every requested page exactly once")
    counts = [evaluate_page(page, by_id[page.page_id], threshold) for page in references]
    matched, predicted, target = (
        sum(getattr(count, name) for count in counts) for name in ("matched", "predicted", "target")
    )
    edits, characters = (
        sum(getattr(count, name) for count in counts) for name in ("edits", "reference_characters")
    )
    return {
        "pages": len(references),
        "matched_lines": matched,
        "predicted_lines": predicted,
        "target_lines": target,
        "precision": matched / predicted if predicted else None,
        "recall": matched / target if target else None,
        "f1": 2 * matched / (predicted + target) if predicted + target else None,
        "edits": edits,
        "reference_characters": characters,
        "cer": edits / characters if characters else None,
        "ignored_predictions": sum(count.ignored_predictions for count in counts),
    }


def detection_metrics(
    pages: tuple[PageRecord, ...], predictions: tuple[PagePrediction, ...]
) -> dict[str, object]:
    values = evaluate_pages(pages, predictions, 0.5)
    return {
        key: values[key]
        for key in (
            "pages",
            "matched_lines",
            "predicted_lines",
            "target_lines",
            "precision",
            "recall",
            "f1",
            "ignored_predictions",
        )
    }
