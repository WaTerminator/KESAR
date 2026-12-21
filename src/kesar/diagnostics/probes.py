"""Evaluate explicitly named decoder hypotheses without modifying trained weights."""

import argparse
import json
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path

import cv2
import numpy as np
import shapely
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon as Shape

from kesar.artifacts.provenance import source_digest
from kesar.artifacts.serialization import file_hash, write_json
from kesar.data.manifests import read_pages
from kesar.inference.config import DecodeConfig, decode_record, read_profile
from kesar.inference.polygons import _curve_polygon, _dilated_component
from kesar.inference.scores import PageScores, read_scores
from kesar.runtime.determinism import configure_runtime
from kesar.types import Polygon


class Probe(StrEnum):
    BASELINE = "baseline"
    MINIMUM_AREA_ONE = "minimum_area_one"
    WITHOUT_SUM_BRIDGE = "without_sum_bridge"
    RECTANGLES_ONLY = "rectangles_only"


@dataclass(frozen=True)
class Counts:
    matched: int
    predicted: int
    target: int


def probe_polygons(scores: PageScores, config: DecodeConfig, probe: Probe) -> tuple[Polygon, ...]:
    """Mirror the component/rectangle path, sharing production geometry helpers.

    Exact baseline polygons are checked on every page before accepting probes.
    The three interventions isolate area filtering, the custom sum bridge,
    and curved versus enclosing-rectangle output respectively.
    """
    region, affinity = scores.native
    text, connections = region.T.copy(), affinity.T.copy()
    active_text, active_link = text > config.region_low, connections > config.affinity
    active = active_text | active_link
    if probe != Probe.WITHOUT_SUM_BRIDGE:
        active |= text + connections > 0.57
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        np.asarray(active, dtype=np.uint8), connectivity=4
    )
    minimum_area = 1 if probe == Probe.MINIMUM_AREA_ONE else config.minimum_component_area
    polygons: list[Polygon] = []
    for component in range(1, count):
        area = int(stats[component, cv2.CC_STAT_AREA])
        if area < minimum_area or float(text[labels == component].max()) < config.region_high:
            continue
        mask = np.asarray(labels == component, dtype=np.uint8) * 255
        mask[active_link & ~active_text] = 0
        x, y, width, height = (int(value) for value in stats[component, :4])
        dilated = _dilated_component(mask, area, (x, y, width, height))
        rows, columns = np.nonzero(dilated)
        if len(columns) < 3:
            continue
        rectangle = np.asarray(
            cv2.boxPoints(cv2.minAreaRect(np.column_stack((columns, rows)).astype(np.int32))),
            dtype=np.float32,
        )
        side_a, side_b = (
            float(np.linalg.norm(rectangle[0] - rectangle[1])),
            float(np.linalg.norm(rectangle[1] - rectangle[2])),
        )
        if min(side_a, side_b) <= 0:
            continue
        if abs(1 - max(side_a, side_b) / (min(side_a, side_b) + 1e-5)) <= 0.1:
            left, right, top, bottom = (
                int(columns.min()),
                int(columns.max()),
                int(rows.min()),
                int(rows.max()),
            )
            rectangle = np.asarray(
                ((left, top), (right, top), (right, bottom), (left, bottom)), dtype=np.float32
            )
        rectangle = np.roll(rectangle, -int(rectangle.sum(axis=1).argmin()), axis=0)
        curve = (
            None
            if probe == Probe.RECTANGLES_ONLY
            else _curve_polygon(rectangle, np.asarray(labels, dtype=np.int32), component)
        )
        vertices = (rectangle if curve is None else curve)[:, ::-1]
        vertices = np.clip(vertices, (0, 0), (region.shape[1] - 1, region.shape[0] - 1))
        shape = Shape(vertices)
        if not shape.is_valid:
            vertices = np.clip(
                rectangle[:, ::-1], (0, 0), (region.shape[1] - 1, region.shape[0] - 1)
            )
            shape = Shape(vertices)
        if shape.is_valid and shape.area > 0:
            polygons.append(
                tuple(
                    (
                        min(float(scores.page_width), float(x) * scores.pixels_per_score),
                        min(float(scores.page_height), float(y) * scores.pixels_per_score),
                    )
                    for x, y in vertices
                )
            )
    return tuple(
        sorted(
            polygons,
            key=lambda polygon: (
                -max(point[0] for point in polygon),
                min(point[1] for point in polygon),
            ),
        )
    )


def geometry_counts(predicted: tuple[Polygon, ...], target: tuple[Polygon, ...]) -> Counts:
    """Vectorized IoUs with the production maximum-cardinality matching rule."""
    if not predicted or not target:
        return Counts(0, len(predicted), len(target))
    p = np.asarray([Shape(polygon) for polygon in predicted], dtype=object)
    g = np.asarray([Shape(polygon) for polygon in target], dtype=object)
    intersections = np.asarray(
        shapely.area(shapely.intersection(p[:, None], g[None, :])), dtype=np.float64
    )
    overlaps = intersections / (shapely.area(p)[:, None] + shapely.area(g)[None, :] - intersections)
    scores = np.where(overlaps >= 0.5, 1 + overlaps / (min(overlaps.shape) + 1), 0)
    rows, columns = linear_sum_assignment(scores, maximize=True)
    return Counts(
        int(np.count_nonzero(overlaps[rows, columns] >= 0.5)), len(predicted), len(target)
    )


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
    manifest = task / "target_val.jsonl"
    if (
        source_digest() != report["source_sha256"]
        or file_hash(manifest) != verified["run_identity"]["data_files"][manifest.name]
    ):
        raise ValueError("Decoder probe source/validation identity changed")
    if {**report["decode_config"], "short_side": config.short_side} != decode_record(config):
        raise ValueError("Probe baseline differs from the cached inference profile")
    pages = read_pages(manifest)
    folder = args.diagnosis / f"short-{config.short_side:04d}"
    expected = [
        json.loads(line) for line in (folder / "predictions.jsonl").read_text().splitlines()
    ]
    expected_counts = json.loads((folder / "pages.json").read_text())
    if (
        len(pages) != len(expected)
        or len(pages) != len(expected_counts)
        or [page.page_id for page in pages] != report["pages"]
    ):
        raise ValueError("Probe page coverage/order differs")
    configure_runtime()
    args.output.mkdir(parents=True, exist_ok=False)

    def process(index: int) -> dict[str, object]:
        page = pages[index]
        if any(line.ignore_reason is not None for line in page.lines):
            raise ValueError("Decoder probe requires no ignored annotations")
        maps_path = folder / "maps" / f"page-{index:04d}.npz"
        scores = read_scores(maps_path)
        target = tuple(line.polygon for line in page.lines)
        results: dict[str, object] = {}
        for probe in Probe:
            polygons = probe_polygons(scores, config, probe)
            counts = geometry_counts(polygons, target)
            if probe == Probe.BASELINE:
                if json.loads(json.dumps(polygons)) != [
                    line["polygon"] for line in expected[index]["lines"]
                ] or any(
                    getattr(counts, name) != expected_counts[index][name]
                    for name in ("matched", "predicted", "target")
                ):
                    raise ValueError(f"Probe baseline geometry/counts differ: {page.page_id}")
            results[probe.value] = asdict(counts)
            write_json(
                args.output / f"page-{index:04d}-{probe.value}.json",
                {"page_id": page.page_id, "polygons": polygons, "counts": asdict(counts)},
            )
        return {"page_id": page.page_id, "maps_sha256": file_hash(maps_path), "results": results}

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = tuple(pool.map(process, range(len(pages))))
    # Saved per-page JSON is the serialization boundary for aggregate reporting.
    totals = {}
    for probe in Probe:
        records = [
            json.loads((args.output / f"page-{index:04d}-{probe.value}.json").read_text())["counts"]
            for index in range(len(pages))
        ]
        counts = {
            name: sum(record[name] for record in records)
            for name in ("matched", "predicted", "target")
        }
        totals[probe.value] = {
            **counts,
            "f1": 2 * counts["matched"] / (counts["predicted"] + counts["target"]),
        }
    output = {
        "scope": "Single-mechanism counterfactual decoder probes on frozen validation maps; production profile unchanged",
        "source_sha256": source_digest(),
        "script_sha256": file_hash(Path(__file__)),
        "profile_sha256": file_hash(args.profile),
        "diagnosis_sha256": file_hash(args.diagnosis / "report.json"),
        "baseline_geometry_and_counts_exact": True,
        "totals": totals,
        "pages": results,
    }
    write_json(args.output / "report.json", output)
    print(json.dumps(totals), flush=True)


if __name__ == "__main__":
    main()
