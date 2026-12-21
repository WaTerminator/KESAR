"""Compare distributed updates and resumed training with reference computations."""

import argparse
import json
import random
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor, nn

from kesar.artifacts.checkpoints import checkpoint_identity
from kesar.artifacts.provenance import source_digest
from kesar.artifacts.serialization import file_hash
from kesar.data.augmentation import SegmentationAugmentation
from kesar.data.datasets import SampleKey, SegmentationDataset, source_records
from kesar.data.manifests import read_pages
from kesar.data.vocabulary import Vocabulary
from kesar.models.initialization import Initialization
from kesar.models.segmentation import Segmenter
from kesar.runtime.distributed import (
    DistributedContext,
    Precision,
    autocast,
    batch_indices,
    distributed_model,
    distributed_session,
    gather_objects,
    gradient_scaler,
    mean_across_ranks,
    optimizer_step,
    restore_distributed_checkpoint,
    save_distributed_checkpoint,
    synchronize,
    unwrap_model,
)
from kesar.training.config import Schedule, StageConfig
from kesar.training.engine import segmentation_training_loss


def small_model() -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1),
        nn.BatchNorm2d(8),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(8, 5),
    )


def copy_state(model: nn.Module) -> dict[str, Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in unwrap_model(model).state_dict().items()
    }


def verify_update_and_resume(
    context: DistributedContext, precision: Precision, output: Path
) -> dict[str, object]:
    torch.manual_seed(19)
    model = small_model()
    initial = copy_state(model)
    model = distributed_model(model, context)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    scaler = gradient_scaler(precision)
    generator = torch.Generator().manual_seed(62)
    images = torch.rand(8, 3, 24, 24, generator=generator)
    targets = torch.rand(8, 5, generator=generator)
    indices = batch_indices(8, context)
    local_images, local_targets = (
        images[list(indices)].to(context.device),
        targets[list(indices)].to(context.device),
    )
    with autocast(context, precision):
        loss = (model(local_images).float() - local_targets).square().mean()
    optimizer_step(loss, model, optimizer, scaler, 5.0)
    distributed_state = copy_state(model)
    states = gather_objects(distributed_state, context)
    for state in states:
        for name, value in state.items():
            torch.testing.assert_close(value, distributed_state[name], rtol=0, atol=0)
    maximum_error = 0.0
    if context.primary:
        reference = small_model().to(context.device)
        reference.load_state_dict(initial)
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.01, momentum=0.9)
        reference_scaler = gradient_scaler(precision)
        with autocast(context, precision):
            reference_loss = (
                (reference(images.to(context.device)).float() - targets.to(context.device))
                .square()
                .mean()
            )
        optimizer_step(reference_loss, reference, reference_optimizer, reference_scaler, 5.0)
        tolerance = 2e-5 if precision == Precision.FP32 else 2e-3
        for name, value in copy_state(reference).items():
            maximum_error = max(
                maximum_error, float((value.float() - distributed_state[name].float()).abs().max())
            )
            torch.testing.assert_close(
                value, distributed_state[name], rtol=tolerance, atol=tolerance
            )
    synchronize(context)
    # Reset each rank independently so replay checks actually exercise rank RNG.
    torch.manual_seed(31 + context.rank)
    random.seed(91 + context.rank)
    identity = checkpoint_identity(
        "distributed-verification", Vocabulary(("x",)), "fixed-fixture", source_digest()
    )
    checkpoint = output / "resume.pt"
    save_distributed_checkpoint(
        checkpoint, model, optimizer, scaler, identity, 1, 1, context, precision
    )
    next_images = torch.randn_like(local_images)
    next_python_value = random.random()
    with autocast(context, precision):
        next_loss = (model(next_images).float() - local_targets).square().mean()
    optimizer_step(next_loss, model, optimizer, scaler, 5.0)
    expected = copy_state(model)
    restored = distributed_model(small_model(), context)
    restored_optimizer = torch.optim.SGD(restored.parameters(), lr=0.01, momentum=0.9)
    restored_scaler = gradient_scaler(precision)
    progress = restore_distributed_checkpoint(
        checkpoint, restored, restored_optimizer, restored_scaler, identity, context, precision
    )
    assert progress == (1, 1)
    replay_images = torch.randn_like(local_images)
    torch.testing.assert_close(replay_images, next_images, rtol=0, atol=0)
    assert random.random() == next_python_value
    with autocast(context, precision):
        replay_loss = (restored(replay_images).float() - local_targets).square().mean()
    optimizer_step(replay_loss, restored, restored_optimizer, restored_scaler, 5.0)
    for name, value in copy_state(restored).items():
        torch.testing.assert_close(value, expected[name], rtol=0, atol=0)
    return {
        "global_batch": 8,
        "all_ranks_equal": True,
        "single_gpu_update_maximum_error": maximum_error if context.primary else None,
        "resume_exact": True,
    }


def verify_reference_cnn(
    context: DistributedContext, precision: Precision, task: Path
) -> dict[str, object]:
    pages = read_pages(task / "source_train.jsonl")[:4]
    if len(pages) != 4:
        raise ValueError("CNN verification requires four real source training pages")
    indices = batch_indices(4, context)
    dataset = SegmentationDataset(
        source_records(pages, SegmentationAugmentation.SOURCE_PRETRAINING), 128
    )
    patches = [dataset[SampleKey(index, 51 + index)] for index in indices]
    batch = tuple(
        torch.stack([patch[index] for patch in patches]).to(context.device) for index in range(3)
    )
    config = StageConfig(2, 4, 4, 1e-3, 5e-4, Schedule.SEGMENTATION)
    torch.manual_seed(20241020)
    model = distributed_model(Segmenter(Initialization.RANDOM), context)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scaler = gradient_scaler(precision)
    torch.cuda.reset_peak_memory_stats(context.device)
    started = perf_counter()
    losses: list[float] = []
    for _ in range(2):
        with autocast(context, precision):
            loss = segmentation_training_loss(model, batch, config, context)
        optimizer_step(loss, model, optimizer, scaler, 5.0)
        losses.append(mean_across_ranks(float(loss.detach()), context))
    torch.cuda.synchronize(context.device)
    return {
        "source": "four TKH training pages",
        "patch_size": 128,
        "global_batch": 4,
        "updates": 2,
        "losses": losses,
        "elapsed_seconds": perf_counter() - started,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(context.device),
        "scope": "Current source dataset, augmentation, global-batch loss and DDP updates; convergence and full T1-T6 are separate gates.",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", type=Path, required=True)
    parser.add_argument("--precision", choices=list(Precision), required=True)
    args = parser.parse_args()
    precision = Precision(args.precision)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    with distributed_session(torch.device("cuda")) as context:
        if context.primary:
            args.output.mkdir(parents=True, exist_ok=False)
        synchronize(context)
        consistency = verify_update_and_resume(context, precision, args.output)
        torch.cuda.empty_cache()
        network = verify_reference_cnn(context, precision, args.task)
        ranks = gather_objects(network, context)
        if context.primary:
            report = {
                "passed": True,
                "torch": torch.__version__,
                "world_size": context.world_size,
                "precision": precision.value,
                "source_sha256": source_digest(),
                "verification_script_sha256": file_hash(Path(__file__)),
                "consistency": consistency,
                "cnn_per_rank": ranks,
            }
            (args.output / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
