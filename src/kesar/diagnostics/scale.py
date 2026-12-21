"""Compare inference scales and profiles against a verified training run."""

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
from typing import cast

import numpy as np
import torch

from kesar.artifacts.provenance import repository_root, source_digest
from kesar.artifacts.serialization import file_hash, write_json
from kesar.artifacts.weights import load_stage
from kesar.data.images import read_rgb
from kesar.data.manifests import read_pages
from kesar.evaluation import detection_metrics, evaluate_page
from kesar.inference.config import DecodeConfig, decode_from_record, decode_record, read_profile
from kesar.inference.distributed import ordered_predictions
from kesar.inference.lines import decode_lines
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
from kesar.training.segmentation import entrypoint_digest
from kesar.types import LinePrediction, PagePrediction


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--short-sides",
        type=int,
        nargs="+",
        help="Explicit diagnostic sweep, starting with the original scale",
    )
    mode.add_argument("--profile", type=Path, help="Defaults to configs/inference/<run task>.json")
    args = parser.parse_args(argv)
    run, output = args.run.resolve(), args.output.resolve()
    verified = json.loads((run / "verification.json").read_text())
    identity = verified["run_identity"]
    if verified["passed"] is not True or source_digest() != identity["source_sha256"]:
        raise ValueError("Diagnosis requires the completed run's unchanged source")
    if entrypoint_digest() != identity["entrypoint_sha256"]:
        raise ValueError("Original segmentation entrypoint changed")
    task = Path(identity["task"])
    original_decode = decode_from_record(identity["decode"], "training decode")
    profile_path: Path | None = None
    profile_hash: str | None = None
    selected: DecodeConfig | None = None
    if args.short_sides is not None:
        scales = tuple(cast(list[int], args.short_sides))
        if (
            not scales
            or scales[0] != original_decode.short_side
            or min(scales) < 32
            or len(scales) != len(set(scales))
        ):
            raise ValueError("Start with the original inference scale; use unique scales >= 32")
        configs = tuple(replace(original_decode, short_side=scale) for scale in scales)
    else:
        profile_path = (
            args.profile or repository_root() / "configs/inference" / f"{task.name}.json"
        ).resolve()
        selected = read_profile(profile_path, task.name).decode
        profile_hash = file_hash(profile_path)
        configs = (original_decode,) if selected == original_decode else (original_decode, selected)
    if any(file_hash(task / name) != digest for name, digest in identity["data_files"].items()):
        raise ValueError("Run data manifests changed")
    pages = read_pages(task / "target_val.jsonl")
    stage = load_stage(run, "T3_structure", identity, verified)
    checkpoint = Path(stage.frozen.checkpoint)
    configure_runtime()
    with distributed_session(torch.device("cuda:0")) as context:
        if context.primary:
            output.mkdir(parents=True, exist_ok=False)
        synchronize(context)
        model = Segmenter(Initialization.RANDOM).to(context.device)
        stage.weights.load_into(model)
        original_digest = model_digest(model, context)
        rows: list[dict[str, object]] = []
        for index_config, config in enumerate(configs):
            short_side = config.short_side
            folder = output / (
                f"short-{short_side:04d}"
                if index_config == 0 or short_side != original_decode.short_side
                else "profile"
            )
            if context.primary:
                folder.mkdir()
                (folder / "maps").mkdir()
            synchronize(context)
            started = perf_counter()
            local: list[PagePrediction] = []
            for index in shard_indices(len(pages), context):
                page = pages[index]
                if file_hash(Path(page.image_path)) != page.image_sha256:
                    raise ValueError(f"Image differs from its manifest: {page.image_path}")
                scores = segment_image(read_rgb(page.image_path), model, context.device, short_side)
                np.savez_compressed(
                    folder / "maps" / f"page-{index:04d}.npz",
                    scores=scores.native,
                    pixels_per_score=scores.pixels_per_score,
                    page_width=scores.page_width,
                    page_height=scores.page_height,
                )
                lines = decode_lines(scores, config)
                local.append(
                    PagePrediction(
                        page.page_id,
                        tuple(LinePrediction(line.polygon, line.boxes, "", ()) for line in lines),
                    )
                )
            predictions = ordered_predictions(pages, tuple(local), context)
            times = gather_objects(perf_counter() - started, context)
            if context.primary:
                metrics = detection_metrics(pages, predictions)
                serialized = [
                    json.loads(json.dumps(asdict(prediction))) for prediction in predictions
                ]
                if index_config == 0:
                    expected = [
                        json.loads(line)
                        for line in (run / "validation_predictions.jsonl").read_text().splitlines()
                    ]
                    if serialized != expected or metrics != verified["validation"]:
                        raise ValueError("Frozen diagnostic baseline differs from the verified run")
                with (folder / "predictions.jsonl").open("w") as stream:
                    for value in serialized:
                        stream.write(json.dumps(value) + "\n")
                per_page = []
                for page, prediction in zip(pages, predictions, strict=True):
                    counts = evaluate_page(page, prediction, 0.5)
                    per_page.append({"page_id": page.page_id, **asdict(counts)})
                write_json(folder / "pages.json", per_page)
                row = {
                    "short_side": short_side,
                    "decode_config": decode_record(config),
                    "metrics": metrics,
                    "inference_and_cache_seconds": max(times),
                }
                rows.append(row)
                write_json(output / "progress.json", {"results": rows})
                print(json.dumps(row), flush=True)
            synchronize(context)
        if model_digest(model, context) != original_digest:
            raise ValueError("Diagnostic inference changed model state")
        if profile_path is not None and file_hash(profile_path) != profile_hash:
            raise ValueError("Inference profile changed during evaluation")
        if context.primary:
            write_json(
                output / "report.json",
                {
                    "scope": "Frozen-model inference-scale diagnosis on the existing validation split; no training or test-set use",
                    "run": str(run),
                    "source_sha256": source_digest(),
                    "script_sha256": file_hash(Path(__file__)),
                    "checkpoint": str(checkpoint),
                    "checkpoint_sha256": file_hash(checkpoint),
                    "model_sha256": original_digest,
                    "baseline_predictions_exact": True,
                    "model_unchanged": True,
                    "world_size": context.world_size,
                    "decode_config": decode_record(original_decode),
                    "pages": [page.page_id for page in pages],
                    "results": rows,
                    "profile": None
                    if profile_path is None
                    else {"path": str(profile_path), "sha256": profile_hash},
                    "selected_decode_config": None if selected is None else decode_record(selected),
                },
            )


if __name__ == "__main__":
    main()
