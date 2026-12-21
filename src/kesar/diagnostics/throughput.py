"""Measure teacher inference, structure reasoning and pseudo-label throughput."""

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import cast

import numpy as np
import torch

from kesar.artifacts.checkpoints import CheckpointIdentity
from kesar.artifacts.provenance import source_digest
from kesar.artifacts.serialization import file_hash
from kesar.data.images import read_rgb
from kesar.data.manifests import read_pages
from kesar.data.vocabulary import read_vocabulary
from kesar.inference.config import INITIAL_DECODE
from kesar.inference.segmentation import segment_image
from kesar.inference.structure_regions import StructureProcedure
from kesar.models.initialization import Initialization
from kesar.models.segmentation import Segmenter
from kesar.runtime.determinism import configure_runtime
from kesar.runtime.distributed import (
    distributed_session,
    gather_objects,
    load_distributed_weights,
    model_digest,
    shard_indices,
    synchronize,
)
from kesar.training.pseudo import generate_pseudo
from kesar.training.recipes import StructureTeacher
from kesar.training.teacher import structure_predictions


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pages", type=int, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args(argv)
    if args.pages < 4 or args.workers < 1:
        raise ValueError("Benchmark requires at least four pages and a positive worker count")
    configure_runtime()
    with distributed_session(torch.device("cuda:0")) as context:
        all_pages = sorted(
            read_pages(args.task / "target_train.jsonl"),
            key=lambda page: (page.width * page.height, page.page_id),
        )
        selected = np.linspace(
            0, len(all_pages) - 1, min(args.pages, len(all_pages)), dtype=np.int64
        )
        pages = tuple(all_pages[int(index)] for index in selected)
        vocabulary = read_vocabulary(args.task / "vocabulary.json")
        payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model = Segmenter(Initialization.RANDOM).to(context.device)
        load_distributed_weights(args.checkpoint, model, CheckpointIdentity(**payload["identity"]))
        model.eval()
        digest = model_digest(model, context)
        indices = shard_indices(len(pages), context)
        segment_image(
            read_rgb(pages[indices[0]].image_path),
            model,
            context.device,
            INITIAL_DECODE.segmentation_teacher_short_side,
        )
        teacher = StructureTeacher("ske", StructureProcedure.RECTIFIED_QUADS)
        baseline: tuple[str, ...] | None = None
        results: list[dict[str, object]] = []
        for workers in (0, args.workers):
            synchronize(context)
            started = perf_counter()
            generated = (
                structure_predictions(
                    pages,
                    indices,
                    teacher,
                    model,
                    vocabulary,
                    context,
                    workers,
                    INITIAL_DECODE,
                )
                if workers
                else (
                    generate_pseudo(
                        pages[index],
                        read_rgb(pages[index].image_path),
                        teacher,
                        model,
                        None,
                        vocabulary,
                        context.device,
                        INITIAL_DECODE,
                    )
                    for index in indices
                )
            )
            records = tuple(
                json.dumps(asdict(record), sort_keys=True, ensure_ascii=False)
                for record in generated
            )
            elapsed = perf_counter() - started
            if baseline is None:
                baseline = records
            elif records != baseline:
                raise RuntimeError(
                    f"Concurrent SKE changed a frozen teacher result on rank {context.rank}"
                )
            times = gather_objects(elapsed, context)
            exact = gather_objects(records == baseline, context)
            row = {
                "workers_per_rank": workers,
                "wall_seconds": max(times),
                "rank_seconds": times,
                "pages_per_second": len(pages) / max(times),
                "all_outputs_exact": all(exact),
            }
            results.append(row)
            if context.primary:
                print(json.dumps(row), flush=True)
        if model_digest(model, context) != digest:
            raise RuntimeError("Frozen teacher changed during benchmarking")
        if context.primary:
            args.output.mkdir(parents=True, exist_ok=False)
            report = {
                "source_sha256": source_digest(),
                "script_sha256": file_hash(Path(__file__)),
                "checkpoint": str(args.checkpoint.resolve()),
                "checkpoint_sha256": file_hash(args.checkpoint),
                "model_sha256": digest,
                "world_size": context.world_size,
                "pages": [
                    {
                        "page_id": page.page_id,
                        "width": page.width,
                        "height": page.height,
                        "lines": len(page.lines),
                    }
                    for page in pages
                ],
                "sampling": "Evenly spaced pixel-area quantiles of the target training manifest, not training or validation enlargement.",
                "results": results,
                "pipeline_speedup": cast(float, results[0]["wall_seconds"])
                / cast(float, results[1]["wall_seconds"]),
                "scope": "Whole teacher pipeline including image read, FP32 GPU inference and CPU postprocessing; excludes optimizer updates and validation.",
            }
            (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
