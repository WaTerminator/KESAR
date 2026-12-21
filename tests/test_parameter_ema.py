"""Evaluation/teacher separation and complete epoch recovery with parameter EMA."""

import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from torch import Tensor, nn
from torch.utils.data import Dataset

from kesar.artifacts.checkpoints import checkpoint_identity
from kesar.artifacts.serialization import file_hash, write_json
from kesar.data.datasets import SampleKey
from kesar.data.vocabulary import Vocabulary
from kesar.runtime.averaging import ParameterAveraging, ParameterEMA
from kesar.runtime.distributed import DistributedContext, Precision, load_distributed_weights
from kesar.training.config import Schedule, StageBudget, StageConfig, epoch_learning_rate
from kesar.training.engine import EpochInput, train_distributed_stage
from kesar.training.losses import SegmentationObjective
from kesar.training.sampling import adaptation_batches


def test_failed_evaluation_restores_student_and_keeps_buffers() -> None:
    model = nn.BatchNorm1d(3)
    average = ParameterEMA(model, 0.999)
    with torch.no_grad():
        model.weight.add_(2)
        model.running_mean.add_(3)
    student = deepcopy(model.state_dict())
    with pytest.raises(RuntimeError, match="evaluation failed"):
        with average.average_parameters(model):
            assert torch.equal(model.weight, torch.ones(3))
            assert torch.equal(model.running_mean, student["running_mean"])
            with pytest.raises(RuntimeError, match="averaged evaluation"):
                average.update(model)
            raise RuntimeError("evaluation failed")
    assert all(torch.equal(value, student[key]) for key, value in model.state_dict().items())


class SegmentationExamples(Dataset[tuple[Tensor, ...]]):
    def __len__(self) -> int:
        return 4

    def __getitem__(self, key: SampleKey) -> tuple[Tensor, ...]:
        image = torch.rand((3, 16, 16), generator=torch.Generator().manual_seed(key.seed))
        targets = torch.zeros(2, 8, 8)
        targets[:, 2:5, 2:5] = 0.8
        weights = torch.ones_like(targets)
        weights[:, :1] = 0
        return image, targets, weights


def test_engine_ema_recovery_keeps_student_teacher_and_inference_roles(tmp_path: Path) -> None:
    config = StageConfig(
        4,
        2,
        1,
        0.001,
        0.0003,
        Schedule.SUBMITTED_SKE,
        SegmentationObjective.SUBMITTED,
        ParameterAveraging.SUBMITTED,
    )
    identity = checkpoint_identity("tiny", Vocabulary(("甲",)), "data", "ema-config")
    context = DistributedContext(0, 1, torch.device("cpu"))
    dataset = SegmentationExamples()

    def execute(output: Path, stop: int, cadence: int) -> nn.Module:
        torch.manual_seed(73)
        model = nn.Sequential(
            nn.Conv2d(3, 2, 3, stride=2, padding=1), nn.BatchNorm2d(2), nn.Dropout(0.1)
        )

        def prepare(epoch: int) -> EpochInput:
            if epoch:
                previous = torch.load(output / f"epoch-{epoch:04d}.pt", weights_only=True)
                assert all(
                    torch.equal(value, previous["student_state"][key])
                    for key, value in model.state_dict().items()
                )
            return EpochInput(dataset, adaptation_batches(2, 2, 1, 1, 9 + epoch), "fixed")

        # Make epoch two score higher than the fixed endpoint at epoch three.
        def score() -> float:
            return 0.5 if (output / "epoch-0002.pt").exists() else 1.0

        train_distributed_stage(
            model,
            config,
            context,
            Precision.FP32,
            identity,
            output,
            0,
            9,
            prepare,
            score,
            "synthetic",
            0.0,
            StageBudget(stop, cadence),
        )
        selected = torch.load(output / f"epoch-{stop:04d}.pt", weights_only=True)
        assert selected["inference_parameters"] == "ema_with_student_buffers"
        assert selected["teacher_parameters"] == "student"
        assert all(
            torch.equal(value, selected["model_state"][key])
            for key, value in model.state_dict().items()
        )
        assert any(
            not torch.equal(value, selected["student_state"][key])
            for key, value in model.named_parameters()
        )
        for key, value in model.named_buffers():
            assert torch.equal(value, selected["student_state"][key])
        return model

    direct, resumed = tmp_path / "direct", tmp_path / "resumed"
    execute(direct, 3, 2)
    execute(resumed, 2, 2)
    with pytest.raises(ValueError, match="cadence"):
        execute(resumed, 3, 1)
    with pytest.raises(ValueError, match="decrease"):
        execute(resumed, 1, 2)
    model = execute(resumed, 3, 2)
    history = json.loads((resumed / "progress.json").read_text())["history"]
    assert [row["validation_score"] for row in history] == [None, 1.0, 0.5]
    assert [row["learning_rate"] for row in history] == [
        epoch_learning_rate(config, i) for i in range(3)
    ]
    metadata = json.loads((resumed / "artifact.json").read_text())
    assert metadata["best_epoch"] == 2 and not metadata["schedule_complete"]
    assert metadata["selected_epoch"] == 3
    assert metadata["selected_checkpoint_sha256"] == file_hash(resumed / "epoch-0003.pt")
    assert metadata["best_checkpoint_sha256"] == file_hash(resumed / "epoch-0002.pt")
    assert metadata["progress_sha256"] == file_hash(resumed / "progress.json")
    (resumed / "epoch-0004.pt").write_bytes(b"orphan")
    with pytest.raises(ValueError, match="Uncommitted checkpoint"):
        execute(resumed, 4, 2)
    first = torch.load(direct / "epoch-0003.pt", weights_only=True)
    second = torch.load(resumed / "epoch-0003.pt", weights_only=True)
    for field in ("model_state", "student_state"):
        assert all(torch.equal(value, second[field][key]) for key, value in first[field].items())
    assert first["parameter_average"]["updates"] == second["parameter_average"]["updates"] == 6
    assert all(
        torch.equal(a, b)
        for a, b in zip(first["parameter_average"]["shadow"], second["parameter_average"]["shadow"])
    )
    for key, state in first["optimizer_state"]["state"].items():
        assert all(
            torch.equal(value, second["optimizer_state"]["state"][key][name])
            for name, value in state.items()
        )
    assert torch.equal(first["rng_by_rank"][0]["torch"], second["rng_by_rank"][0]["torch"])
    load_distributed_weights(direct / "epoch-0003.pt", model, identity)
    assert all(
        torch.equal(value, first["model_state"][key]) for key, value in model.state_dict().items()
    )

    average = first["parameter_average"]
    missing = average["names"].pop()
    average["shadow"].pop()
    first["model_state"][missing] = first["student_state"][missing]
    torch.save(first, tmp_path / "partial.pt")
    with pytest.raises(ValueError, match="complete parameter list"):
        load_distributed_weights(tmp_path / "partial.pt", model, identity)
    progress_path = direct / "progress.json"
    progress = json.loads(progress_path.read_text())
    for change in ({"steps": 0}, {"validation_score": float("nan")}):
        invalid = deepcopy(progress)
        invalid["history"][0].update(change)
        write_json(progress_path, invalid)
        with pytest.raises(ValueError, match="Invalid epoch history"):
            execute(direct, 4, 2)
    write_json(progress_path, {k: v for k, v in progress.items() if k != "checkpoints"})
    with pytest.raises(ValueError, match="checkpoint index"):
        execute(direct, 4, 2)
    write_json(progress_path, progress)
    with (direct / "epoch-0003.pt").open("ab") as stream:
        stream.write(b"modified")
    with pytest.raises(ValueError, match="content changed"):
        execute(direct, 4, 2)


def test_submitted_schedule_matches_original_step_order_and_fixed_horizon() -> None:
    model = nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        [
            torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.3, total_iters=3),
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=60, eta_min=3e-6),
        ],
        milestones=[3],
    )
    config = StageConfig(64, 2, 1, 0.001, 0.0003, Schedule.SUBMITTED_SKE)
    for epoch in range(64):
        assert epoch_learning_rate(config, epoch) == pytest.approx(
            optimizer.param_groups[0]["lr"], rel=1e-14, abs=1e-18
        )
        optimizer.step()
        scheduler.step()
