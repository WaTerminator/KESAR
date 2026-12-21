"""Measure peak CUDA memory for the benchmark batch sizes."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from kesar.artifacts.provenance import source_digest
from kesar.artifacts.serialization import file_hash
from kesar.models.initialization import Initialization
from kesar.models.recognition import Recognizer
from kesar.models.segmentation import Segmenter
from kesar.runtime.distributed import (
    Precision,
    autocast,
    distributed_model,
    distributed_session,
    gather_objects,
    gradient_scaler,
    mean_across_ranks,
    optimizer_step,
)
from kesar.training.config import Schedule, StageConfig
from kesar.training.engine import recognition_training_loss, segmentation_training_loss


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    with distributed_session(torch.device("cuda:0")) as context:
        records = []
        for name, global_batch, source_batch in (
            ("source_segmentation", 32, 32),
            ("mixed_segmentation", 24, 4),
            ("recognition", 1024, 0),
        ):
            torch.manual_seed(72)
            config = StageConfig(
                25,
                global_batch,
                source_batch,
                1e-3,
                3e-4,
                Schedule.RECOGNITION if name == "recognition" else Schedule.SEGMENTATION,
            )
            if global_batch % context.world_size or (
                source_batch and source_batch % context.world_size
            ):
                raise ValueError(
                    "Capacity verification requires equally divisible reference batches"
                )
            local_batch = global_batch // context.world_size
            model = distributed_model(
                Recognizer(10021, Initialization.RANDOM)
                if name == "recognition"
                else Segmenter(Initialization.RANDOM),
                context,
            )
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
            )
            scaler = gradient_scaler(Precision.BF16)
            size = 96 if name == "recognition" else 768
            images = torch.rand(
                local_batch, 1 if name == "recognition" else 3, size, size, device=context.device
            )
            labels = torch.arange(local_batch, device=context.device) % 10021
            target = torch.zeros(local_batch, 2, size // 2, size // 2, device=context.device)
            target[:, :, 4:-4:8, 4:-4:8] = 0.9
            valid = torch.ones_like(target)
            torch.cuda.reset_peak_memory_stats(context.device)
            started = perf_counter()
            losses = []
            for step in range(2):
                with autocast(context, Precision.BF16):
                    if name == "recognition":
                        loss = recognition_training_loss(
                            model, images, labels, config, context, step, 78 + step, 0.67
                        )
                    else:
                        loss = segmentation_training_loss(
                            model, (images, target, valid), config, context
                        )
                optimizer_step(loss, model, optimizer, scaler, float("inf"))
                losses.append(mean_across_ranks(float(loss.detach()), context))
            torch.cuda.synchronize(context.device)
            local = {
                "rank": context.rank,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(context.device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(context.device),
                "seconds": perf_counter() - started,
            }
            records.append(
                {
                    "stage": name,
                    "global_batch": global_batch,
                    "patch_size": size,
                    "updates": 2,
                    "losses": losses,
                    "ranks": gather_objects(local, context),
                }
            )
            del model, optimizer, scaler, images, labels, target, valid, loss
            torch.cuda.empty_cache()
        if context.primary:
            report = {
                "passed": True,
                "source_sha256": source_digest(),
                "verification_script_sha256": file_hash(Path(__file__)),
                "world_size": context.world_size,
                "precision": "bf16",
                "stages": records,
                "scope": "Synthetic inputs at formal batch/patch/vocabulary sizes; allocator memory and finite updates, not end-to-end throughput or quality.",
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x") as stream:
                stream.write(json.dumps(report, indent=2) + "\n")
            print(json.dumps(report))


if __name__ == "__main__":
    main()
