"""Compare a decoder with immutable score maps and line-level regressions."""

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from kesar.artifacts.provenance import source_digest
from kesar.artifacts.serialization import file_hash, write_json
from kesar.artifacts.weights import load_stage
from kesar.data.images import read_rgb
from kesar.data.manifests import read_pages
from kesar.diagnostics.probes import Probe, probe_polygons
from kesar.evaluation import associate_lines, detection_metrics
from kesar.geometry import polygon_iou
from kesar.inference.config import decode_record, read_profile
from kesar.inference.distributed import ordered_predictions
from kesar.inference.lines import decode_lines
from kesar.inference.polygons import LINE_CONNECTION_RULE
from kesar.inference.scores import read_scores
from kesar.inference.segmentation import segment_image
from kesar.models.initialization import Initialization
from kesar.models.segmentation import Segmenter
from kesar.runtime.determinism import configure_runtime
from kesar.runtime.distributed import (
    distributed_session,
    gather_objects,
    model_digest,
    shard_indices,
    synchronize,
)
from kesar.types import LinePrediction, PagePrediction, PageRecord, Polygon


@dataclass(frozen=True)
class LineComparison:
    line_id: str
    text: str
    baseline_iou: float
    without_sum_iou: float
    corrected_iou: float
    baseline_matched: bool
    without_sum_matched: bool
    corrected_matched: bool


@dataclass(frozen=True)
class PageComparison:
    page_id: str
    maps_sha256: str
    baseline_matched: int
    corrected_matched: int
    gained: tuple[str, ...]
    lost: tuple[str, ...]
    sum_removal_regressions: tuple[str, ...]
    lines: tuple[LineComparison, ...]


def compare_lines(
    page: PageRecord,
    baseline: tuple[Polygon, ...],
    without_sum: tuple[Polygon, ...],
    corrected: tuple[Polygon, ...],
    maps_hash: str,
) -> PageComparison:
    targets = tuple(line for line in page.lines if line.ignore_reason is None)
    variants = (baseline, without_sum, corrected)
    matched = tuple(
        {j for _, j in associate_lines(polygons, tuple(line.polygon for line in targets), 0.5)}
        for polygons in variants
    )
    gained, lost = matched[2] - matched[0], matched[0] - matched[2]
    regressions = matched[0] - matched[1]
    comparisons: list[LineComparison] = []
    for index in sorted(gained | lost | regressions):
        line = targets[index]
        overlaps = tuple(
            max((polygon_iou(polygon, line.polygon) for polygon in polygons), default=0.0)
            for polygons in variants
        )
        comparisons.append(
            LineComparison(
                line.line_id,
                line.text,
                overlaps[0],
                overlaps[1],
                overlaps[2],
                index in matched[0],
                index in matched[1],
                index in matched[2],
            )
        )
    return PageComparison(
        page.page_id,
        maps_hash,
        len(matched[0]),
        len(matched[2]),
        tuple(targets[index].line_id for index in sorted(gained)),
        tuple(targets[index].line_id for index in sorted(lost)),
        tuple(targets[index].line_id for index in sorted(regressions)),
        tuple(comparisons),
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--baseline",
        type=Path,
        required=True,
        help="Completed frozen-inference diagnosis, including native maps",
    )
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    baseline, output = args.baseline.resolve(), args.output.resolve()
    report = json.loads((baseline / "report.json").read_text())
    run = Path(report["run"])
    verified = json.loads((run / "verification.json").read_text())
    identity = verified["run_identity"]
    if (
        verified["passed"] is not True
        or report["baseline_predictions_exact"] is not True
        or report["model_unchanged"] is not True
    ):
        raise ValueError(
            "Decoder evaluation requires a verified training run and exact frozen-inference baseline"
        )
    if report["source_sha256"] != identity["source_sha256"]:
        raise ValueError("Frozen baseline did not use the original training source")
    task = Path(identity["task"])
    config = read_profile(args.profile, task.name).decode
    selected = [row for row in report["results"] if row["decode_config"] == decode_record(config)]
    if len(selected) != 1:
        raise ValueError("Decoder comparison requires exactly the baseline scale and thresholds")
    for name, digest in identity["data_files"].items():
        if file_hash(task / name) != digest:
            raise ValueError(f"Original data manifest changed: {task / name}")
    pages = read_pages(task / "target_val.jsonl")
    if [page.page_id for page in pages] != report["pages"]:
        raise ValueError("Frozen baseline page coverage/order differs from the manifest")
    folder = baseline / f"short-{config.short_side:04d}"
    expected = [
        json.loads(line) for line in (folder / "predictions.jsonl").read_text().splitlines()
    ]
    if [row["page_id"] for row in expected] != report["pages"]:
        raise ValueError("Frozen predictions do not cover every validation page in order")
    stage = load_stage(run, "T3_structure", identity, verified)
    checkpoint = Path(stage.frozen.checkpoint)
    if (
        checkpoint.resolve() != Path(report["checkpoint"]).resolve()
        or stage.frozen.checkpoint_sha256 != report["checkpoint_sha256"]
    ):
        raise ValueError("Checkpoint differs from the frozen baseline")
    inputs = (
        args.profile.resolve(),
        baseline / "report.json",
        run / "verification.json",
        run / "T3_structure/artifact.json",
        folder / "predictions.jsonl",
        checkpoint,
        *(task / name for name in identity["data_files"]),
        Path(__file__),
        Path(__file__).with_name("probes.py"),
        Path(__file__).with_name("scale.py"),
    )
    input_hashes = {str(path): file_hash(path) for path in inputs}
    decoder_source = source_digest()
    configure_runtime()
    with distributed_session(torch.device("cuda:0")) as context:
        if context.primary:
            output.mkdir(parents=True, exist_ok=False)
        synchronize(context)
        model = Segmenter(Initialization.RANDOM).to(context.device)
        stage.weights.load_into(model)
        if model_digest(model, context) != report["model_sha256"]:
            raise ValueError("Loaded model state differs from the frozen baseline")
        started = perf_counter()
        local: list[PagePrediction] = []
        comparisons: list[PageComparison] = []
        for index in shard_indices(len(pages), context):
            page = pages[index]
            if file_hash(Path(page.image_path)) != page.image_sha256:
                raise ValueError(f"Validation image changed: {page.image_path}")
            scores = segment_image(
                read_rgb(page.image_path), model, context.device, config.short_side
            )
            maps_path = folder / "maps" / f"page-{index:04d}.npz"
            cached = read_scores(maps_path)
            if (scores.page_width, scores.page_height, scores.pixels_per_score) != (
                cached.page_width,
                cached.page_height,
                cached.pixels_per_score,
            ) or not np.array_equal(scores.native, cached.native):
                raise ValueError(
                    f"Fresh inference differs from the frozen native scores: {page.page_id}"
                )
            legacy = probe_polygons(scores, config, Probe.BASELINE)
            if json.loads(json.dumps(legacy)) != [
                line["polygon"] for line in expected[index]["lines"]
            ]:
                raise ValueError(f"Legacy geometry is not an exact baseline replay: {page.page_id}")
            strict = probe_polygons(scores, config, Probe.WITHOUT_SUM_BRIDGE)
            lines = decode_lines(scores, config)
            local.append(
                PagePrediction(
                    page.page_id,
                    tuple(LinePrediction(line.polygon, line.boxes, "", ()) for line in lines),
                )
            )
            comparisons.append(
                compare_lines(
                    page,
                    legacy,
                    strict,
                    tuple(line.polygon for line in lines),
                    file_hash(maps_path),
                )
            )
        predictions = ordered_predictions(pages, tuple(local), context)
        reviews = tuple(
            item for shard in gather_objects(tuple(comparisons), context) for item in shard
        )
        times = gather_objects(perf_counter() - started, context)
        if model_digest(model, context) != report["model_sha256"]:
            raise ValueError("Decoder evaluation changed model state")
        if source_digest() != decoder_source or any(
            file_hash(Path(path)) != digest for path, digest in input_hashes.items()
        ):
            raise ValueError("Evaluation source or inputs changed during the comparison")
        if context.primary:
            by_id = {review.page_id: review for review in reviews}
            if len(by_id) != len(reviews) or set(by_id) != {page.page_id for page in pages}:
                raise ValueError("Decoder review must cover each page exactly once")
            ordered = tuple(by_id[page.page_id] for page in pages)
            metrics = detection_metrics(pages, predictions)
            baseline_metrics = selected[0]["metrics"]
            if (
                sum(row.baseline_matched for row in ordered) != baseline_metrics["matched_lines"]
                or sum(row.corrected_matched for row in ordered) != metrics["matched_lines"]
            ):
                raise ValueError("Line-level review disagrees with the production evaluator")
            with (output / "predictions.jsonl").open("w") as stream:
                for prediction in predictions:
                    stream.write(json.dumps(asdict(prediction), ensure_ascii=False) + "\n")
            write_json(output / "pages.json", [asdict(row) for row in ordered])
            regressions = [
                {"page_id": row.page_id, **asdict(line)}
                for row in ordered
                for line in row.lines
                if line.line_id in row.sum_removal_regressions
            ]
            result = {
                "schema": "segmentation-decoder-evaluation-v1",
                "run": str(run),
                "baseline": str(baseline),
                "training_source_sha256": identity["source_sha256"],
                "decoder_source_sha256": decoder_source,
                "connection_rule": LINE_CONNECTION_RULE,
                "input_sha256": input_hashes,
                "decode_config": decode_record(config),
                "model_sha256": report["model_sha256"],
                "checkpoint_sha256": report["checkpoint_sha256"],
                "fresh_native_maps_exact": True,
                "legacy_polygons_exact": True,
                "model_unchanged": True,
                "production_evaluator_counts_exact": True,
                "world_size": context.world_size,
                "inference_and_comparison_seconds": max(times),
                "baseline_metrics": baseline_metrics,
                "metrics": metrics,
                "gained_lines": sum(len(row.gained) for row in ordered),
                "lost_lines": sum(len(row.lost) for row in ordered),
                "sum_removal_regressions": regressions,
                "recovered_sum_removal_regressions": sum(
                    line["corrected_matched"] for line in regressions
                ),
                "output_sha256": {
                    name: file_hash(output / name) for name in ("predictions.jsonl", "pages.json")
                },
                "scope": "Derived validation evaluation only; no training, label changes, or test-set use",
            }
            write_json(output / "report.json", result)
            print(
                json.dumps(
                    {
                        "metrics": metrics,
                        "gained": result["gained_lines"],
                        "lost": result["lost_lines"],
                        "sum_removal_regressions": len(regressions),
                        "recovered": result["recovered_sum_removal_regressions"],
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
