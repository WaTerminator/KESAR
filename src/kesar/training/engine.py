"""Recoverable epoch training with immutable checkpoints and atomic progress."""

import json
import random
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from math import isfinite, sqrt
from pathlib import Path
from time import perf_counter
from typing import cast

import cv2
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from kesar.artifacts.checkpoints import (
    LAST_EPOCH,
    STAGE_SCHEMA,
    CheckpointIdentity,
    checkpoint_digests,
    checkpoint_name,
    positive_integer,
)
from kesar.artifacts.serialization import file_hash, number, object_mapping, write_json
from kesar.data.datasets import SampleKey
from kesar.runtime.averaging import ParameterAveraging, ParameterEMA
from kesar.runtime.distributed import (
    DistributedContext,
    Precision,
    autocast,
    batch_indices,
    distributed_model,
    gather_batch_with_gradients,
    gather_objects,
    gradient_scaler,
    mean_across_ranks,
    optimizer_step,
    prime_distributed_reducer,
    restore_distributed_checkpoint,
    save_distributed_checkpoint,
    synchronize,
    unwrap_model,
)
from kesar.training.config import Schedule, StageBudget, StageConfig, epoch_learning_rate
from kesar.training.losses import (
    SegmentationObjective,
    adaptation_segmentation_loss,
    supervised_segmentation_loss,
)
from kesar.training.optimizers import build_optimizer, set_learning_rate
from kesar.training.sampling import EpochBatches
from kesar.training.submitted_loss import submitted_adaptation_segmentation_loss

EPOCH_SEED_STRIDE = 1_000_000_000


@dataclass(frozen=True)
class EpochInput:
    dataset: Dataset[tuple[Tensor, ...]]
    batches: EpochBatches
    provenance: str
    logit_adjustment: Tensor | None = None


@dataclass(frozen=True)
class EpochMetric:
    epoch: int
    steps: int
    loss: float
    validation_score: float | None
    learning_rate: float
    source_draws: int
    target_draws: int
    padded_samples: int
    dataset_sha256: str
    seconds: float


def best_validation_score(history: tuple[EpochMetric, ...]) -> float:
    scores = tuple(
        record.validation_score for record in history if record.validation_score is not None
    )
    if not scores:
        raise ValueError("Stage history contains no measured validation score")
    return max(scores)


def initialize_worker(worker_id: int) -> None:
    torch.set_num_threads(1)
    cv2.setNumThreads(1)


def epoch_loader(
    data: EpochInput, config: StageConfig, context: DistributedContext, workers: int, seed: int
) -> DataLoader[tuple[Tensor, ...]]:
    local = batch_indices(config.global_batch, context)
    batches = [
        [SampleKey(batch[index], seed + step * config.global_batch + index) for index in local]
        for step, batch in enumerate(data.batches.indices)
    ]
    return DataLoader(
        data.dataset,
        batch_sampler=batches,
        num_workers=workers,
        pin_memory=context.device.type == "cuda",
        worker_init_fn=initialize_worker,
        multiprocessing_context="spawn" if workers else None,
        generator=torch.Generator().manual_seed(seed),
    )


def _global_order(tensor: Tensor, context: DistributedContext) -> Tensor:
    gathered = gather_batch_with_gradients(tensor, context)
    return (
        gathered.reshape(context.world_size, tensor.shape[0], *tensor.shape[1:])
        .transpose(0, 1)
        .reshape(-1, *tensor.shape[1:])
    )


def _adjust_recognition_logits(logits: Tensor, logit_adjustment: Tensor | None) -> Tensor:
    if logit_adjustment is None:
        return logits
    if logit_adjustment.ndim != 1 or logit_adjustment.shape[0] != logits.shape[1]:
        raise ValueError("Recognition logit adjustment must match the vocabulary dimension")
    return logits + logit_adjustment


def recognition_training_loss(
    model: nn.Module,
    images: Tensor,
    labels: Tensor,
    config: StageConfig,
    context: DistributedContext,
    epoch: int,
    seed: int,
    mixing_fraction: float,
    *,
    logit_adjustment: Tensor | None = None,
) -> Tensor:
    active = epoch + 1 < config.epochs * mixing_fraction
    if not active:
        logits = _adjust_recognition_logits(model(images).float(), logit_adjustment)
        return F.cross_entropy(logits, labels, label_smoothing=0.1)
    rng = np.random.default_rng(seed)
    full_images, full_labels = _global_order(images, context), _global_order(labels, context)
    indices = torch.tensor(batch_indices(config.global_batch, context), device=images.device)
    other_indices = (indices - 1) % config.global_batch
    other_images, other_labels = full_images[other_indices], full_labels[other_indices]
    mixup = (epoch + 1) % 2 == 1
    alpha = 0.2 if mixup else 1.0
    coefficient = float(rng.beta(alpha, alpha))
    if mixup:
        mixed = images * coefficient + other_images * (1 - coefficient)
    else:
        height, width = images.shape[-2:]
        center_x, center_y = int(rng.integers(width)), int(rng.integers(height))
        ratio = sqrt(1 - coefficient)
        half_width, half_height = int(width * ratio / 2), int(height * ratio / 2)
        left, right = max(0, center_x - half_width), min(width, center_x + half_width)
        top, bottom = max(0, center_y - half_height), min(height, center_y + half_height)
        mixed = images.clone()
        mixed[:, :, top:bottom, left:right] = other_images[:, :, top:bottom, left:right]
        coefficient = 1 - (right - left) * (bottom - top) / (height * width)
    logits = _adjust_recognition_logits(model(mixed).float(), logit_adjustment)
    return coefficient * F.cross_entropy(logits, labels, label_smoothing=0.1) + (
        1 - coefficient
    ) * F.cross_entropy(logits, other_labels, label_smoothing=0.1)


def segmentation_training_loss(
    model: nn.Module,
    batch: tuple[Tensor, ...],
    config: StageConfig,
    context: DistributedContext,
) -> Tensor:
    if len(batch) != 3:
        raise ValueError("Segmentation batches require image, target and validity mask tensors")
    images, target, valid = batch
    prediction = model(images).float()
    if config.segmentation_objective == SegmentationObjective.SUBMITTED:
        return submitted_adaptation_segmentation_loss(
            prediction,
            target,
            valid,
            config.source_batch // context.world_size,
            target_region_minimum_negatives=config.target_region_minimum_negatives,
        )
    if config.source_batch == config.global_batch:
        prediction, target, valid = (
            gather_batch_with_gradients(value, context) for value in (prediction, target, valid)
        )
        return supervised_segmentation_loss(prediction, target, valid)
    return adaptation_segmentation_loss(
        prediction,
        target,
        valid,
        config.source_batch // context.world_size,
    )


def _stage_batch_loss(
    model: nn.Module,
    batch: tuple[Tensor, ...],
    config: StageConfig,
    context: DistributedContext,
    precision: Precision,
    epoch: int,
    seed: int,
    recognition_mixing_fraction: float,
    logit_adjustment: Tensor | None = None,
) -> Tensor:
    with autocast(context, precision):
        if config.schedule in (Schedule.SEGMENTATION, Schedule.SUBMITTED_SKE):
            if logit_adjustment is not None:
                raise ValueError("Recognition logit adjustment does not apply to segmentation")
            return segmentation_training_loss(model, batch, config, context)
        if len(batch) != 2:
            raise ValueError("Recognition batches need images and labels")
        return recognition_training_loss(
            model,
            batch[0],
            batch[1],
            config,
            context,
            epoch,
            seed,
            recognition_mixing_fraction,
            logit_adjustment=logit_adjustment,
        )


def _shared_checkpoint_digest(path: Path, context: DistributedContext) -> str:
    """Hash the shared file once and give all ranks the same evidence."""
    digest = file_hash(path) if context.primary else ""
    return gather_objects(digest, context)[0]


def read_stage_progress(output: Path, budget: StageBudget | None) -> dict[str, object] | None:
    """Reject incompatible continuations before replaying earlier stages."""
    path = output / "progress.json"
    if not path.exists():
        return None
    progress = object_mapping(json.loads(path.read_text()), str(path))
    if budget is None:
        if "execution" in progress:
            raise ValueError(f"An explicit budget is required to continue this stage: {output}")
    else:
        previous = object_mapping(progress.get("execution"), "saved execution budget")
        ceiling = previous.get("stop_after_epoch")
        if type(ceiling) is not int or not 1 <= ceiling <= budget.stop_after_epoch:
            raise ValueError(f"Execution ceiling must not decrease during continuation: {output}")
        if previous != {**asdict(budget), "stop_after_epoch": ceiling}:
            raise ValueError(f"Validation cadence changed during continuation: {output}")
    return progress


def train_distributed_stage(
    model: nn.Module,
    config: StageConfig,
    context: DistributedContext,
    precision: Precision,
    identity: CheckpointIdentity,
    output: Path,
    workers: int,
    seed: int,
    prepare_epoch: Callable[[int], EpochInput],
    selection: Callable[[], float],
    selection_name: str,
    recognition_mixing_fraction: float,
    budget: StageBudget | None = None,
) -> tuple[EpochMetric, ...]:
    """Refresh epoch inputs before each update epoch; evaluate without DDP calls.

    Epoch checkpoints are immutable. The validation maximum is diagnostic.
    Only the prescribed endpoint is handed to the next stage or exported.
    An optional execution ceiling leaves the schedule horizon unchanged. Skipped
    evaluations have a null score; each block's final epoch is always validated.
    Extending a block resumes the latest optimizer/RNG state, not selected weights.
    """
    if recognition_mixing_fraction not in (0.0, 0.33, 0.67):
        raise ValueError("Unsupported reference Mixup/CutMix fraction")
    stop = config.epochs if budget is None else budget.stop_after_epoch
    cadence = 1 if budget is None else budget.validate_every
    if stop > config.epochs:
        raise ValueError("Execution ceiling cannot exceed the immutable schedule horizon")
    execution = {} if budget is None else {"execution": asdict(budget)}
    if context.primary:
        output.mkdir(parents=True, exist_ok=True)
    synchronize(context)
    wrapped = distributed_model(model, context)
    optimizer = build_optimizer(wrapped, config)
    scaler = gradient_scaler(precision, context.device.type)
    averaging = (
        ParameterEMA(unwrap_model(wrapped), 0.999)
        if config.parameter_averaging == ParameterAveraging.SUBMITTED
        else None
    )
    history: list[EpochMetric] = []
    steps, start, best_epoch = 0, 0, 0
    progress_path = output / "progress.json"
    checkpoints: dict[str, str] = {}
    progress = read_stage_progress(output, budget)
    if progress is not None:
        if progress["identity"] != asdict(identity) or progress["config"] != asdict(config):
            raise ValueError(f"Stage identity differs: {output}")
        checkpoints = checkpoint_digests(progress, output)
        history = [
            EpochMetric(**record)  # type: ignore[arg-type]
            for record in cast(list[dict[str, object]], progress["history"])
        ]
        start = len(history)
        scored = [
            (number(row.validation_score, "validation score"), row.epoch)
            for row in history
            if row.validation_score is not None
        ]
        best_epoch = max(scored)[1] if scored else 0
        if (
            not start
            or progress.get("best_epoch") != best_epoch
            or progress.get("selection_metric") != selection_name
            or any(positive_integer(row.epoch, "epoch") != i for i, row in enumerate(history, 1))
            or any(not isfinite(value) for value, _ in scored)
            or any(type(row.steps) is not int or row.steps < 1 for row in history)
            or any(a.steps >= b.steps for a, b in zip(history, history[1:]))
        ):
            raise ValueError(f"Invalid epoch history or best selection: {output}")
        if start > stop:
            raise ValueError(f"Execution ceiling precedes completed epochs: {output}")
        latest = output / checkpoint_name(start)
        if _shared_checkpoint_digest(latest, context) != checkpoints[latest.name]:
            raise ValueError(f"Checkpoint content changed: {latest}")
        completed, steps = restore_distributed_checkpoint(
            latest,
            wrapped,
            optimizer,
            scaler,
            identity,
            context,
            precision,
            averaging=averaging,
        )
        if completed != start or history[-1].steps != steps:
            raise ValueError(f"Checkpoint and progress disagree: {output}")
    if (output / checkpoint_name(start + 1)).exists():
        raise ValueError(f"Uncommitted checkpoint beyond the progress record: {output}")
    best = max(
        (record.validation_score for record in history if record.validation_score is not None),
        default=float("-inf"),
    )
    for epoch in range(start, stop):
        started = perf_counter()
        # The supplied teacher is the current model at this epoch boundary.
        data = prepare_epoch(epoch)
        epoch_logit_adjustment = (
            None
            if data.logit_adjustment is None
            else data.logit_adjustment.to(device=context.device, dtype=torch.float32)
        )
        if epoch == start and start > 0 and context.world_size > 1:
            probe_seed = seed + epoch * EPOCH_SEED_STRIDE
            # Use an actual batch, without creating extra worker processes or
            # consuming the subsequent training loader. Sample seeds are fixed.
            probe_values = next(iter(epoch_loader(data, config, context, 0, probe_seed)))
            probe_batch = tuple(value.to(context.device) for value in probe_values)

            def probe_loss() -> Tensor:
                return _stage_batch_loss(
                    wrapped,
                    probe_batch,
                    config,
                    context,
                    precision,
                    epoch,
                    probe_seed,
                    recognition_mixing_fraction,
                    epoch_logit_adjustment,
                )

            python_rng = random.getstate()
            with torch.random.fork_rng(devices=[context.device]):
                try:
                    prime_distributed_reducer(wrapped, probe_loss)
                finally:
                    restored = restore_distributed_checkpoint(
                        output / checkpoint_name(start),
                        wrapped,
                        optimizer,
                        scaler,
                        identity,
                        context,
                        precision,
                        averaging=averaging,
                    )
                    optimizer.zero_grad(set_to_none=True)
                    random.setstate(python_rng)
            if restored != (start, steps):
                raise ValueError(f"Reducer preparation restored inconsistent progress: {output}")
            del probe_batch, probe_values, probe_loss
            if context.primary:
                print(
                    json.dumps(
                        {
                            "event": "resume_reducer_prepared",
                            "epoch": epoch + 1,
                            "discarded_backward_passes": 2,
                            "optimizer_updates": 0,
                        }
                    ),
                    flush=True,
                )
        prepared_at = perf_counter()
        loader = epoch_loader(data, config, context, workers, seed + epoch * EPOCH_SEED_STRIDE)
        learning_rate = epoch_learning_rate(config, epoch)
        set_learning_rate(optimizer, learning_rate)
        wrapped.train()
        losses: list[float] = []
        input_wait, updates = 0.0, 0.0
        waiting_at = perf_counter()
        for step, values in enumerate(loader):
            update_started = perf_counter()
            input_wait += update_started - waiting_at
            batch = tuple(value.to(context.device, non_blocking=True) for value in values)
            loss = _stage_batch_loss(
                wrapped,
                batch,
                config,
                context,
                precision,
                epoch,
                seed + epoch * EPOCH_SEED_STRIDE + step,
                recognition_mixing_fraction,
                epoch_logit_adjustment,
            )
            # The reference did not clip gradients. Infinity checks without
            # changing the update magnitude; nonfinite gradients fail loudly.
            optimizer_step(loss, wrapped, optimizer, scaler, float("inf"))
            if averaging is not None:
                averaging.update(unwrap_model(wrapped))
            losses.append(float(loss.detach()))
            steps += 1
            waiting_at = perf_counter()
            updates += waiting_at - update_started
        if len(losses) != len(data.batches.indices) or not losses:
            raise RuntimeError(
                f"Training loader did not execute its epoch plan: {output}, epoch={epoch + 1}"
            )
        unwrap_model(wrapped).eval()
        trained_at = perf_counter()
        score = None
        if (epoch + 1) % cadence == 0 or epoch + 1 == stop:
            evaluation_parameters = (
                nullcontext()
                if averaging is None
                else averaging.average_parameters(unwrap_model(wrapped))
            )
            with evaluation_parameters:
                score = selection()
        validated_at = perf_counter()
        if score is not None and not isfinite(score):
            raise FloatingPointError(f"Nonfinite validation score: {output}, epoch={epoch + 1}")
        mean_loss = mean_across_ranks(sum(losses) / len(losses), context)
        elapsed = mean_across_ranks(perf_counter() - started, context)
        record = EpochMetric(
            epoch + 1,
            steps,
            mean_loss,
            score,
            learning_rate,
            data.batches.source_draws,
            data.batches.target_draws,
            data.batches.padded_samples,
            data.provenance,
            elapsed,
        )
        history.append(record)
        if score is not None and score >= best:
            best, best_epoch = score, epoch + 1
        checkpoint = output / checkpoint_name(epoch + 1)
        if checkpoint.exists():
            raise ValueError(f"Uncommitted checkpoint beyond the progress record: {checkpoint}")
        save_distributed_checkpoint(
            checkpoint,
            wrapped,
            optimizer,
            scaler,
            identity,
            epoch + 1,
            steps,
            context,
            precision,
            averaging=averaging,
        )
        checkpoints[checkpoint.name] = _shared_checkpoint_digest(checkpoint, context)
        timings = gather_timings(
            (
                prepared_at - started,
                input_wait,
                updates,
                trained_at - prepared_at,
                validated_at - trained_at,
                perf_counter() - validated_at,
            ),
            context,
        )
        if context.primary:
            write_json(
                progress_path,
                {
                    "stage_schema": STAGE_SCHEMA,
                    "checkpoints": checkpoints,
                    "identity": asdict(identity),
                    "config": asdict(config),
                    **execution,
                    "best_epoch": best_epoch,
                    "selection_metric": selection_name,
                    "history": [asdict(item) for item in history],
                },
            )
            print(json.dumps({"stage": output.name, **asdict(record)}), flush=True)
            timing_record = {
                "stage": output.name,
                "epoch": epoch + 1,
                "seconds_mean_across_ranks": timings,
            }
            with (output / "timings.jsonl").open("a") as stream:
                stream.write(json.dumps(timing_record) + "\n")
            print(json.dumps({"event": "epoch_timing", **timing_record}), flush=True)
        synchronize(context)
    if best_epoch < 1 or history[-1].validation_score is None:
        raise ValueError(
            f"No validated checkpoint exists at the requested execution ceiling: {output}"
        )
    selected = output / checkpoint_name(stop)
    if _shared_checkpoint_digest(selected, context) != checkpoints[selected.name]:
        raise ValueError(f"Checkpoint content changed: {selected}")
    restored = restore_distributed_checkpoint(
        selected,
        wrapped,
        optimizer,
        scaler,
        identity,
        context,
        precision,
        averaging=averaging,
    )
    if restored != (stop, history[-1].steps):
        raise ValueError(f"Selected checkpoint and progress disagree: {selected}")
    if averaging is not None:
        averaging.copy_to(unwrap_model(wrapped))
    if context.primary:
        write_json(
            output / "artifact.json",
            {
                "stage_schema": STAGE_SCHEMA,
                "progress_sha256": file_hash(progress_path),
                "checkpoint_policy": LAST_EPOCH,
                "selected_epoch": stop,
                "selected_checkpoint_sha256": checkpoints[selected.name],
                "best_checkpoint_sha256": checkpoints[checkpoint_name(best_epoch)],
                "identity": asdict(identity),
                "config": asdict(config),
                **execution,
                **(
                    {"schedule_complete": len(history) == config.epochs}
                    if budget is not None
                    else {}
                ),
                "completed_epochs": len(history),
                "best_epoch": best_epoch,
                "best_checkpoint": checkpoint_name(best_epoch),
                "selection_metric": selection_name,
                "best_validation_score": best,
            },
        )
    synchronize(context)
    return tuple(history)


def gather_timings(values: tuple[float, ...], context: DistributedContext) -> dict[str, float]:
    names = (
        "prepare_epoch",
        "input_wait",
        "updates",
        "training_total",
        "validation",
        "checkpoint_and_metrics",
    )
    return {name: mean_across_ranks(value, context) for name, value in zip(names, values)}
