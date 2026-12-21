"""Attribute segmentation failures using frozen predictions and annotated geometry."""

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry import Polygon as Shape

from kesar.artifacts.provenance import source_digest
from kesar.artifacts.serialization import file_hash, write_json
from kesar.data.manifests import read_pages
from kesar.evaluation import associate_lines
from kesar.geometry import polygon_mask
from kesar.inference.config import DecodeConfig, decode_record, read_profile
from kesar.inference.lines import decode_lines
from kesar.inference.scores import PageScores, read_scores
from kesar.runtime.determinism import configure_runtime
from kesar.types import LinePrediction, PagePrediction, PageRecord


@dataclass(frozen=True)
class LineEvidence:
    line_id: str
    text: str
    characters: int
    matched: bool
    short_edge_score_pixels: float
    max_iou: float
    closest_prediction: int | None
    target_coverage: float
    prediction_coverage: float
    prediction_covers_target_count: int
    region_peak: float
    high_region_pixels: int
    intersecting_components: int
    retained_components: int
    category: str


@dataclass(frozen=True)
class ExtraPrediction:
    index: int
    max_iou: float
    target_coverage: float
    prediction_coverage: float
    covers_target_count: int


@dataclass(frozen=True)
class PageEvidence:
    page_id: str
    image_path: str
    maps_sha256: str
    matched: int
    predicted: int
    target: int
    lines: tuple[LineEvidence, ...]
    extra_predictions: tuple[ExtraPrediction, ...]


def audit_page(
    page: PageRecord, scores: PageScores, config: DecodeConfig, maps_hash: str
) -> tuple[PageEvidence, PagePrediction]:
    if any(line.ignore_reason is not None for line in page.lines):
        raise ValueError(f"This residual audit requires no ignored annotations: {page.page_id}")
    lines = decode_lines(scores, config)
    prediction = PagePrediction(
        page.page_id, tuple(LinePrediction(line.polygon, line.boxes, "", ()) for line in lines)
    )
    pairs = associate_lines(
        tuple(line.polygon for line in lines), tuple(line.polygon for line in page.lines), 0.5
    )
    matched_pred, matched_gt = {p for p, _ in pairs}, {g for _, g in pairs}
    predicted = np.asarray([Shape(line.polygon) for line in lines], dtype=object)
    targets = np.asarray([Shape(line.polygon) for line in page.lines], dtype=object)
    pred_area = np.asarray(shapely.area(predicted), dtype=np.float64)
    gt_area = np.asarray(shapely.area(targets), dtype=np.float64)
    intersections = np.asarray(
        shapely.area(shapely.intersection(predicted[:, None], targets[None, :])), dtype=np.float64
    )
    overlaps = intersections / (pred_area[:, None] + gt_area[None, :] - intersections)
    gt_cover = intersections / gt_area[None, :]
    pred_cover = intersections / pred_area[:, None]
    region, affinity = scores.native
    support = np.asarray(
        (region > config.region_low) | (affinity > config.affinity) | (region + affinity > 0.57),
        dtype=np.uint8,
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(support, connectivity=4)
    peaks = np.asarray(ndimage.maximum(region, labels, np.arange(count)), dtype=np.float64)
    retained = (stats[:, cv2.CC_STAT_AREA] >= config.minimum_component_area) & (
        peaks >= config.region_high
    )
    retained[0] = False
    evidence: list[LineEvidence] = []
    for index, line in enumerate(page.lines):
        points = np.asarray(line.polygon) / scores.pixels_per_score
        left = max(0, int(np.floor(points[:, 0].min())))
        top = max(0, int(np.floor(points[:, 1].min())))
        right = min(region.shape[1], int(np.ceil(points[:, 0].max())) + 1)
        bottom = min(region.shape[0], int(np.ceil(points[:, 1].max())) + 1)
        local_polygon = tuple((float(x - left), float(y - top)) for x, y in points)
        mask = polygon_mask(local_polygon, right - left, bottom - top)
        values = region[top:bottom, left:right][mask]
        components = np.unique(labels[top:bottom, left:right][mask])
        components = components[components > 0]
        peak = float(values.max()) if len(values) else 0.0
        kept = int(retained[components].sum())
        rectangle = np.asarray(Shape(points).minimum_rotated_rectangle.exterior.coords)
        short_edge = float(np.linalg.norm(np.diff(rectangle, axis=0), axis=1).min())
        closest = int(overlaps[:, index].argmax()) if len(predicted) else None
        iou = float(overlaps[closest, index]) if closest is not None else 0.0
        coverage = float(gt_cover[closest, index]) if closest is not None else 0.0
        precision = float(pred_cover[closest, index]) if closest is not None else 0.0
        target_count = int(np.count_nonzero(gt_cover[closest] >= 0.5)) if closest is not None else 0
        category = (
            "matched"
            if index in matched_gt
            else "assignment_conflict"
            if iou >= 0.5
            else "below_region_peak"
            if peak < config.region_high
            else "no_retained_component"
            if kept == 0
            else "covered_by_large_prediction"
            if coverage >= 0.8 and precision < 0.5
            else "partial_coverage"
            if coverage < 0.8
            else "boundary_shape"
        )
        evidence.append(
            LineEvidence(
                line.line_id,
                line.text,
                len(line.text),
                index in matched_gt,
                short_edge,
                iou,
                closest,
                coverage,
                precision,
                target_count,
                peak,
                int(np.count_nonzero(values >= config.region_high)),
                len(components),
                kept,
                category,
            )
        )
    extras: list[ExtraPrediction] = []
    for index in range(len(predicted)):
        if index not in matched_pred:
            closest_gt = int(overlaps[index].argmax()) if len(targets) else None
            extras.append(
                ExtraPrediction(
                    index,
                    float(overlaps[index, closest_gt]) if closest_gt is not None else 0.0,
                    float(gt_cover[index, closest_gt]) if closest_gt is not None else 0.0,
                    float(pred_cover[index, closest_gt]) if closest_gt is not None else 0.0,
                    int(np.count_nonzero(gt_cover[index] >= 0.5)),
                )
            )
    return PageEvidence(
        page.page_id,
        page.image_path,
        maps_hash,
        len(pairs),
        len(predicted),
        len(targets),
        tuple(evidence),
        tuple(extras),
    ), prediction


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnosis", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    report = json.loads((args.diagnosis / "report.json").read_text())
    verified = json.loads((Path(report["run"]) / "verification.json").read_text())
    task = Path(verified["run_identity"]["task"])
    config = read_profile(args.profile, task.name).decode
    if (
        source_digest() != report["source_sha256"]
        or not report["baseline_predictions_exact"]
        or not report["model_unchanged"]
    ):
        raise ValueError(
            "Residual audit requires a verified frozen-model diagnostic from this source"
        )
    manifest = task / "target_val.jsonl"
    if file_hash(manifest) != verified["run_identity"]["data_files"][manifest.name]:
        raise ValueError("Validation manifest changed")
    if {**report["decode_config"], "short_side": config.short_side} != decode_record(config):
        raise ValueError("Profile thresholds differ from the cached inference diagnosis")
    pages = read_pages(manifest)
    if [page.page_id for page in pages] != report["pages"]:
        raise ValueError("Diagnostic page order differs from the validation manifest")
    folder = args.diagnosis / f"short-{config.short_side:04d}"
    expected = [
        json.loads(line) for line in (folder / "predictions.jsonl").read_text().splitlines()
    ]
    if len(expected) != len(pages):
        raise ValueError("Cached predictions do not cover every page")
    configure_runtime()
    args.output.mkdir(parents=True, exist_ok=False)

    def process(index: int) -> PageEvidence:
        path = folder / "maps" / f"page-{index:04d}.npz"
        evidence, prediction = audit_page(pages[index], read_scores(path), config, file_hash(path))
        if json.loads(json.dumps(asdict(prediction))) != expected[index]:
            raise ValueError(f"Frozen-map replay differs: {pages[index].page_id}")
        return evidence

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = tuple(pool.map(process, range(len(pages))))
    all_lines = tuple(line for page in results for line in page.lines)
    groups = {}
    for name, low, high in (("1", 1, 1), ("2-5", 2, 5), ("6-20", 6, 20), (">20", 21, 100000)):
        group = tuple(line for line in all_lines if low <= line.characters <= high)
        groups[name] = {"total": len(group), "unmatched": sum(not line.matched for line in group)}
    summary = {
        "scope": "Validation error descriptors; categories are diagnostic measurements, not exclusive algorithmic root causes",
        "source_sha256": source_digest(),
        "script_sha256": file_hash(Path(__file__)),
        "profile_sha256": file_hash(args.profile),
        "diagnosis_report_sha256": file_hash(args.diagnosis / "report.json"),
        "validation_manifest_sha256": file_hash(manifest),
        "decode_config": decode_record(config),
        "predictions_exact": True,
        "matched": sum(page.matched for page in results),
        "predicted": sum(page.predicted for page in results),
        "target": len(all_lines),
        "unmatched_categories": dict(
            Counter(line.category for line in all_lines if not line.matched)
        ),
        "by_text_length": groups,
        "pages": [asdict(page) for page in results],
    }
    write_json(args.output / "report.json", summary)
    print(json.dumps({key: value for key, value in summary.items() if key != "pages"}), flush=True)


if __name__ == "__main__":
    main()
