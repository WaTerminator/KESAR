"""DDP sessions, collectives, precision and recoverable distributed checkpoints."""

import os
import random
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import timedelta
from enum import StrEnum
from hashlib import sha256
from pathlib import Path
from typing import Any, TypeVar, cast

import torch
from torch import Tensor, nn
from torch import distributed as dist
from torch.amp.grad_scaler import GradScaler
from torch.distributed.nn.functional import all_gather
from torch.nn.parallel import DistributedDataParallel

from kesar.artifacts.checkpoints import (
    EMA_PARAMETERS,
    CheckpointIdentity,
    inference_weights,
    read_checkpoint,
)
from kesar.runtime.averaging import ParameterEMA

T = TypeVar("T")


class Precision(StrEnum):
    FP32 = "fp32"
    FP16 = "fp16"
    BF16 = "bf16"


@dataclass(frozen=True)
class DistributedContext:
    rank: int
    world_size: int
    device: torch.device

    @property
    def primary(self) -> bool:
        return self.rank == 0


@contextmanager
def distributed_session(device: torch.device) -> Iterator[DistributedContext]:
    """Use torchrun's ranks; partial launch environments are errors."""
    names = ("RANK", "WORLD_SIZE", "LOCAL_RANK")
    present = tuple(name in os.environ for name in names)
    if any(present) and not all(present):
        raise ValueError(
            "Incomplete torchrun environment: RANK, WORLD_SIZE and LOCAL_RANK are required together"
        )
    if all(present):
        if device.type != "cuda":
            raise ValueError("Distributed KESAR training requires CUDA/NCCL")
        rank, world, local = (int(os.environ[name]) for name in names)
        if not 0 <= rank < world or not 0 <= local < torch.cuda.device_count():
            raise ValueError(
                f"Invalid torchrun rank configuration: rank={rank}, world_size={world}, local_rank={local}"
            )
        device = torch.device("cuda", local)
    else:
        rank, world = 0, 1
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if dist.is_initialized():
        raise RuntimeError(
            "A process group already exists; nested training sessions are not supported"
        )
    if world > 1:
        dist.init_process_group(
            backend="nccl", rank=rank, world_size=world, timeout=timedelta(minutes=5)
        )
    context = DistributedContext(rank, world, device)
    try:
        yield context
    finally:
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()


def synchronize(context: DistributedContext) -> None:
    if context.world_size > 1:
        dist.barrier(device_ids=[context.device.index])


def shard_indices(count: int, context: DistributedContext) -> tuple[int, ...]:
    """Shard inference/validation exactly once, without padded duplicates."""
    if count < 0:
        raise ValueError("Item count cannot be negative")
    return tuple(range(context.rank, count, context.world_size))


def batch_indices(global_batch: int, context: DistributedContext) -> tuple[int, ...]:
    if global_batch < context.world_size or global_batch % context.world_size:
        raise ValueError(
            f"Global batch {global_batch} must be divisible by world size {context.world_size}"
        )
    return shard_indices(global_batch, context)


def gather_objects(value: T, context: DistributedContext) -> tuple[T, ...]:
    if context.world_size == 1:
        return (value,)
    gathered: list[T | None] = [None] * context.world_size
    dist.all_gather_object(gathered, value)
    if any(item is None for item in gathered):
        raise RuntimeError("Distributed gather returned an incomplete result")
    return tuple(cast(T, item) for item in gathered)


def distributed_model(model: nn.Module, context: DistributedContext) -> nn.Module:
    model = model.to(context.device)
    if context.world_size == 1:
        return model
    model = cast(nn.Module, nn.SyncBatchNorm.convert_sync_batchnorm(model))  # type: ignore[no-untyped-call]
    return DistributedDataParallel(
        model,
        device_ids=[context.device.index],
        output_device=context.device.index,
        find_unused_parameters=False,
        gradient_as_bucket_view=True,
    )


def unwrap_model(model: nn.Module) -> nn.Module:
    return cast(nn.Module, model.module) if isinstance(model, DistributedDataParallel) else model


def prime_distributed_reducer(model: nn.Module, training_loss: Callable[[], Tensor]) -> None:
    """Rebuild a resumed DDP reducer using the same fixed parameter-use graph.

    PyTorch 2.6 uses one reduction bucket on its first backward pass, then
    rebuilds buckets in observed gradient-ready order. Repeating that startup
    after a checkpoint can change floating-point reductions. Two discarded
    passes initialize the steady-state buckets through public forward/backward
    calls. No optimizer step is performed. The caller MUST restore the complete
    checkpoint, including buffers, and preserve its pre-prime RNG state.
    """
    if not isinstance(model, DistributedDataParallel):
        raise TypeError("Reducer preparation requires a distributed model")
    cast(nn.Module, model).train()
    for _ in range(2):
        model.zero_grad(set_to_none=True)
        loss = training_loss()
        if loss.numel() != 1 or not torch.isfinite(loss).item():
            raise FloatingPointError("Reducer preparation requires one finite training loss")
        loss.backward()  # type: ignore[no-untyped-call]
    model.zero_grad(set_to_none=True)


@contextmanager
def autocast(context: DistributedContext, precision: Precision) -> Iterator[None]:
    if precision != Precision.FP32 and context.device.type != "cuda":
        raise ValueError("Mixed precision requires a CUDA device")
    if precision == Precision.BF16 and not torch.cuda.is_bf16_supported():
        raise ValueError("BF16 is not supported by the selected CUDA device")
    dtype = torch.bfloat16 if precision == Precision.BF16 else torch.float16
    with torch.autocast(context.device.type, dtype=dtype, enabled=precision != Precision.FP32):
        yield


def gradient_scaler(precision: Precision, device_type: str = "cuda") -> GradScaler:
    return GradScaler(device_type, enabled=precision == Precision.FP16)


def optimizer_step(
    loss: Tensor,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    maximum_gradient_norm: float,
) -> float:
    """Update once for a global batch; nonfinite gradients are explicit errors."""
    if maximum_gradient_norm <= 0:
        raise ValueError("Maximum gradient norm must be positive")
    if loss.numel() != 1 or not torch.isfinite(loss).item():
        raise FloatingPointError("Training requires one finite scalar loss")
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()  # type: ignore[no-untyped-call]
    scaler.unscale_(optimizer)
    norm = nn.utils.clip_grad_norm_(
        model.parameters(), maximum_gradient_norm, error_if_nonfinite=True
    )
    scaler.step(optimizer)
    scaler.update()
    return float(norm)


def mean_across_ranks(value: float, context: DistributedContext) -> float:
    total = torch.tensor(value, device=context.device, dtype=torch.float64)
    if context.world_size > 1:
        dist.all_reduce(total, op=dist.ReduceOp.SUM)
    return float(total.item()) / context.world_size


def gather_batch_with_gradients(value: Tensor, context: DistributedContext) -> Tensor:
    """Gather equal local batches; backward sums replica losses before DDP."""
    if context.world_size == 1:
        return value
    return torch.cat(all_gather(value.contiguous()), dim=0)  # type: ignore[no-untyped-call]


def save_distributed_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    identity: CheckpointIdentity,
    completed_epochs: int,
    steps: int,
    context: DistributedContext,
    precision: Precision,
    *,
    averaging: ParameterEMA | None = None,
) -> None:
    rng = {
        "torch": torch.get_rng_state(),
        "python": random.getstate(),
        "cuda": torch.cuda.get_rng_state(context.device) if context.device.type == "cuda" else None,
    }
    states = gather_objects(rng, context)
    if context.primary:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".writing")
        torch.save(
            {
                "schema": 2 if averaging is None else 3,
                "identity": asdict(identity),
                "world_size": context.world_size,
                "precision": precision.value,
                "model_state": unwrap_model(model).state_dict()
                if averaging is None
                else averaging.inference_state(unwrap_model(model)),
                **(
                    {
                        "student_state": unwrap_model(model).state_dict(),
                        "parameter_average": averaging.state_dict(),
                        "inference_parameters": EMA_PARAMETERS,
                        "teacher_parameters": "student",
                    }
                    if averaging is not None
                    else {}
                ),
                "optimizer_state": optimizer.state_dict(),
                "scaler_state": scaler.state_dict(),
                "completed_epochs": completed_epochs,
                "steps": steps,
                "rng_by_rank": states,
            },
            temporary,
        )
        temporary.replace(path)
    synchronize(context)


def restore_distributed_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    identity: CheckpointIdentity,
    context: DistributedContext,
    precision: Precision,
    *,
    averaging: ParameterEMA | None = None,
) -> tuple[int, int]:
    # Any is restricted to PyTorch's state-dictionary serialization boundary.
    payload = read_checkpoint(path, identity, None)
    if payload["schema"] != (2 if averaging is None else 3):
        raise ValueError(f"Checkpoint parameter averaging differs: {path}")
    if (
        payload.get("world_size") != context.world_size
        or payload.get("precision") != precision.value
    ):
        raise ValueError(f"Resume requires unchanged world size and precision: {path}")
    states = cast(tuple[dict[str, Any], ...], payload["rng_by_rank"])
    if len(states) != context.world_size:
        raise ValueError(f"Incomplete per-rank RNG state: {path}")
    if any((state["cuda"] is not None) != (context.device.type == "cuda") for state in states):
        raise ValueError(f"Resume requires the original device type and per-rank RNG: {path}")
    if averaging is not None:
        averaging.load_state_dict(payload["parameter_average"])
    state_key = "model_state" if averaging is None else "student_state"
    unwrap_model(model).load_state_dict(cast(dict[str, Any], payload[state_key]), strict=True)
    optimizer.load_state_dict(cast(dict[str, Any], payload["optimizer_state"]))
    scaler.load_state_dict(cast(dict[str, Any], payload["scaler_state"]))
    state = states[context.rank]
    torch.set_rng_state(state["torch"])
    random.setstate(state["python"])
    if context.device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], context.device)
    return int(cast(int, payload["completed_epochs"])), int(cast(int, payload["steps"]))


def load_distributed_weights(
    path: Path, model: nn.Module, identity: CheckpointIdentity, *, epoch: int | None = None
) -> None:
    """Load inference weights on any device, without resuming distributed RNG."""
    payload = read_checkpoint(path, identity, epoch)
    inference_weights(payload).load_into(unwrap_model(model))


def model_digest(model: nn.Module, context: DistributedContext) -> str:
    digest = sha256()
    if context.primary:
        for name, value in model.state_dict().items():
            digest.update(name.encode())
            digest.update(str((value.dtype, tuple(value.shape))).encode())
            digest.update(value.detach().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
    return gather_objects(digest.hexdigest() if context.primary else "", context)[0]
