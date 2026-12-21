"""Compare distributed losses and parameter updates with single-process results."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from kesar.artifacts.provenance import source_digest
from kesar.artifacts.serialization import file_hash
from kesar.runtime.distributed import (
    DistributedContext,
    Precision,
    batch_indices,
    distributed_model,
    distributed_session,
    gather_objects,
    gradient_scaler,
    optimizer_step,
    synchronize,
    unwrap_model,
)
from kesar.training.config import Schedule, StageConfig
from kesar.training.engine import recognition_training_loss, segmentation_training_loss


def verify(context: DistributedContext, operation: str) -> float:
    torch.manual_seed(51)
    network = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU())
    if operation in ("mixup", "cutmix"):
        network.add_module("pool", nn.AdaptiveAvgPool2d(1))
        network.add_module("flatten", nn.Flatten())
        network.add_module("head", nn.Linear(8, 5))
        config = StageConfig(4, 8, 0, 0.01, 0.0, Schedule.RECOGNITION)
    else:
        network.add_module("head", nn.Conv2d(8, 2, 1))
        config = StageConfig(
            4, 24, 24 if operation == "global_ohem" else 4, 0.01, 0.0, Schedule.SEGMENTATION
        )
    initial = {name: value.clone() for name, value in network.state_dict().items()}
    model = distributed_model(network, context)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    generator = torch.Generator().manual_seed(49)
    images = torch.rand(config.global_batch, 3, 16, 16, generator=generator).to(context.device)
    labels = torch.arange(config.global_batch, device=context.device) % 5
    target = torch.rand(config.global_batch, 2, 16, 16, generator=generator).to(context.device)
    valid = torch.ones_like(target)
    valid[:, :, -3:] = 0
    indices = list(batch_indices(config.global_batch, context))
    if config.schedule == Schedule.SEGMENTATION:
        loss = segmentation_training_loss(
            model, (images[indices], target[indices], valid[indices]), config, context
        )
    else:
        loss = recognition_training_loss(
            model,
            images[indices],
            labels[indices],
            config,
            context,
            0 if operation == "mixup" else 1,
            89,
            0.67,
        )
    optimizer_step(loss, model, optimizer, gradient_scaler(Precision.FP32), float("inf"))
    state = {
        name: value.detach().cpu().clone()
        for name, value in unwrap_model(model).state_dict().items()
    }
    for other in gather_objects(state, context):
        for name, value in state.items():
            torch.testing.assert_close(value, other[name], rtol=0, atol=0)
    maximum = 0.0
    if context.primary:
        # SyncBatchNorm needs a process group even for a full local batch;
        # instantiate ordinary BatchNorm for the independent reference.
        reference = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU())
        if config.schedule == Schedule.SEGMENTATION:
            reference.add_module("head", nn.Conv2d(8, 2, 1))
        else:
            reference.add_module("pool", nn.AdaptiveAvgPool2d(1))
            reference.add_module("flatten", nn.Flatten())
            reference.add_module("head", nn.Linear(8, 5))
        reference = reference.to(context.device)
        reference.load_state_dict(initial)
        single = DistributedContext(0, 1, context.device)
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.01)
        if config.schedule == Schedule.SEGMENTATION:
            reference_loss = segmentation_training_loss(
                reference, (images, target, valid), config, single
            )
        else:
            reference_loss = recognition_training_loss(
                reference,
                images,
                labels,
                config,
                single,
                0 if operation == "mixup" else 1,
                89,
                0.67,
            )
        optimizer_step(
            reference_loss,
            reference,
            reference_optimizer,
            gradient_scaler(Precision.FP32),
            float("inf"),
        )
        for name, value in reference.state_dict().items():
            maximum = max(maximum, float((value.cpu().float() - state[name].float()).abs().max()))
            torch.testing.assert_close(value.cpu(), state[name], rtol=2e-5, atol=2e-5)
    synchronize(context)
    return maximum


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    with distributed_session(torch.device("cuda")) as context:
        errors = {
            operation: verify(context, operation)
            for operation in ("global_ohem", "mixed_ohem", "mixup", "cutmix")
        }
        if context.primary:
            report = {
                "passed": True,
                "source_sha256": source_digest(),
                "verification_script_sha256": file_hash(Path(__file__)),
                "world_size": context.world_size,
                "maximum_parameter_errors": errors,
            }
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x") as stream:
                stream.write(json.dumps(report, indent=2) + "\n")
            print(json.dumps(report))


if __name__ == "__main__":
    main()
