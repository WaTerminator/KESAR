"""Regression checks for Menon et al. recognition logit adjustment and T4 EMA selection."""

from dataclasses import asdict, replace
from math import log
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from kesar.artifacts.checkpoints import checkpoint_identity
from kesar.artifacts.recognition_selection import inspect_retained_recognition_stage
from kesar.artifacts.serialization import file_hash, write_json
from kesar.artifacts.weights import inspect_completed_recognition_stage
from kesar.data.augmentation import CharacterAugmentation
from kesar.data.datasets import CharacterCache
from kesar.data.manifests import write_pages
from kesar.data.vocabulary import Vocabulary
from kesar.runtime.averaging import ParameterAveraging
from kesar.runtime.distributed import DistributedContext
from kesar.training.config import ReferenceConfig, Schedule, StageConfig, read_reference_config
from kesar.training.engine import recognition_training_loss
from kesar.training.recipes import active_stages
from kesar.training.recognition_logit_adjustment import (
    class_logit_adjustment,
    validate_recognition_logit_adjustment,
)
from kesar.training.stages import (
    adaptation_recognition_epoch_input,
    configuration_digest,
    recognition_epoch_input,
    stage_identity,
)
from kesar.training.validation import require_matching_smoke
from kesar.types import PageRecord


def _caches(tmp_path: Path) -> tuple[CharacterCache, CharacterCache]:
    source_dir = tmp_path / "source"
    target_dir = tmp_path / "target"
    source_dir.mkdir()
    target_dir.mkdir()
    source_labels = np.array([0, 0, 0, 1], dtype=np.int64)
    target_labels = np.array([0, 2], dtype=np.int64)
    for folder, labels in ((source_dir, source_labels), (target_dir, target_labels)):
        np.save(
            folder / "crops.npy",
            np.zeros((len(labels), 1, 96, 96), dtype=np.uint8),
        )
        np.save(folder / "labels.npy", labels)
    return (
        CharacterCache(source_dir, len(source_labels), CharacterAugmentation.SOURCE, "src"),
        CharacterCache(target_dir, len(target_labels), CharacterAugmentation.PSEUDO, "tgt"),
    )


def test_class_logit_adjustment_matches_menon_prior_and_keeps_absent_classes_zero(
    tmp_path: Path,
) -> None:
    caches = _caches(tmp_path)
    assert class_logit_adjustment(caches, 5, 0.0) is None
    tau = 0.25
    adjustment = class_logit_adjustment(caches, 5, tau)
    assert adjustment is not None and adjustment.dtype == torch.float32
    expected = torch.tensor(
        [0.0, tau * log(1 / 4), tau * log(1 / 4), 0.0, 0.0], dtype=torch.float32
    )
    torch.testing.assert_close(adjustment, expected)
    for invalid in (-0.01, 1.01, float("nan"), float("inf"), True, False):
        with pytest.raises(ValueError, match="logit adjustment"):
            validate_recognition_logit_adjustment(invalid)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Vocabulary size"):
        class_logit_adjustment(caches, 0, tau)
    with pytest.raises(ValueError, match="outside vocabulary"):
        class_logit_adjustment(caches, 2, tau)


def test_adaptation_epoch_input_keeps_zero_tau_exact_and_binds_positive_tau(
    tmp_path: Path,
) -> None:
    caches = _caches(tmp_path)
    stage = replace(
        read_reference_config(Path("configs/gbachd.json")).abductive_recognition,
        global_batch=2,
    )
    ordinary = recognition_epoch_input(caches, stage, 13)
    default = adaptation_recognition_epoch_input(caches, stage, 13)
    adjusted = adaptation_recognition_epoch_input(
        caches,
        stage,
        13,
        logit_adjustment_tau=0.25,
        vocabulary_size=5,
    )
    assert default.logit_adjustment is None
    assert default.provenance == ordinary.provenance != adjusted.provenance
    assert default.batches == adjusted.batches == ordinary.batches
    assert adjusted.logit_adjustment is not None
    with pytest.raises(ValueError, match="vocabulary size"):
        adaptation_recognition_epoch_input(
            caches,
            stage,
            13,
            logit_adjustment_tau=0.25,
        )


@pytest.mark.parametrize("epoch", (0, 11))
def test_recognition_training_loss_applies_logit_adjustment_in_mixed_and_unmixed_epochs(
    epoch: int,
) -> None:
    torch.manual_seed(23)
    images = torch.randn(4, 1, 4, 4)
    labels = torch.tensor([0, 1, 2, 0])
    delta = torch.tensor([0.0, -0.3, -0.6, 0.0, 0.0], dtype=torch.float32)
    model = nn.Sequential(nn.Flatten(), nn.Linear(16, 5))
    config = StageConfig(12, 4, 0, 0.002, 0.01, Schedule.RECOGNITION)
    context = DistributedContext(0, 1, torch.device("cpu"))

    baseline_a = recognition_training_loss(model, images, labels, config, context, epoch, 91, 0.33)
    baseline_b = recognition_training_loss(
        model, images, labels, config, context, epoch, 91, 0.33, logit_adjustment=None
    )
    assert torch.equal(baseline_a, baseline_b)

    result = recognition_training_loss(
        model, images, labels, config, context, epoch, 91, 0.33, logit_adjustment=delta
    )
    if epoch == 0:
        coefficient = float(np.random.default_rng(91).beta(0.2, 0.2))
        logits = model(coefficient * images + (1 - coefficient) * images.roll(1, 0)).float() + delta
        expected = coefficient * F.cross_entropy(logits, labels, label_smoothing=0.1) + (
            1 - coefficient
        ) * F.cross_entropy(logits, labels.roll(1), label_smoothing=0.1)
    else:
        logits = model(images).float() + delta
        expected = F.cross_entropy(logits, labels, label_smoothing=0.1)
    torch.testing.assert_close(result, expected)
    actual_grad = torch.autograd.grad(result, tuple(model.parameters()), retain_graph=True)
    expected_grad = torch.autograd.grad(expected, tuple(model.parameters()))
    for a, b in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(a, b)
    with pytest.raises(ValueError, match="vocabulary dimension"):
        recognition_training_loss(
            model,
            images,
            labels,
            config,
            context,
            epoch,
            91,
            0.33,
            logit_adjustment=delta[:3],
        )


def test_logit_adjustment_and_recognition_ema_bind_config_identity_and_smoke_gates() -> None:
    control = read_reference_config(Path("configs/gbachd.json"))
    smoke_control = read_reference_config(Path("configs/gbachd-smoke.json"))
    formal45 = read_reference_config(Path("configs/gbachd-longtail.json"))
    smoke45 = read_reference_config(Path("configs/gbachd-longtail-smoke.json"))
    assert control.recognition_logit_adjustment == 0.0
    assert formal45.recognition_logit_adjustment == 0.18
    assert formal45.abductive_recognition.epochs == 45
    assert control.abductive_recognition.parameter_averaging == ParameterAveraging.SUBMITTED
    assert formal45.abductive_recognition.parameter_averaging == ParameterAveraging.SUBMITTED
    assert formal45.recognition.parameter_averaging == ParameterAveraging.NONE

    def identity(config: ReferenceConfig) -> dict[str, object]:
        return {
            "config": asdict(config),
            "active_stages": active_stages(config, 1, {"abductive_recognition": "abm"}),
        }

    require_matching_smoke(identity(smoke_control), identity(control))
    require_matching_smoke(identity(smoke45), identity(formal45))
    with pytest.raises(ValueError, match="active_stages"):
        require_matching_smoke(identity(smoke_control), identity(formal45))
    no_ema_smoke = replace(
        smoke45,
        abductive_recognition=replace(
            smoke45.abductive_recognition, parameter_averaging=ParameterAveraging.NONE
        ),
    )
    with pytest.raises(ValueError, match="parameter_averaging"):
        require_matching_smoke(identity(no_ema_smoke), identity(formal45))
    with pytest.raises(ValueError, match="Source recognition pretraining"):
        replace(
            formal45,
            recognition=replace(
                formal45.recognition, parameter_averaging=ParameterAveraging.SUBMITTED
            ),
        )
    vocabulary = Vocabulary(tuple(sorted("甲乙丙")))
    no_ema_control = replace(
        control,
        abductive_recognition=replace(
            control.abductive_recognition, parameter_averaging=ParameterAveraging.NONE
        ),
    )
    id_no_ema = stage_identity(
        "resnet34",
        no_ema_control.abductive_recognition,
        no_ema_control,
        vocabulary,
        "d",
        "c",
        (),
        "abm",
    )
    id_control = stage_identity(
        "resnet34", control.abductive_recognition, control, vocabulary, "d", "c", (), "abm"
    )
    only_logit = replace(control, recognition_logit_adjustment=0.18)
    id_logit = stage_identity(
        "resnet34", only_logit.abductive_recognition, only_logit, vocabulary, "d", "c", (), "abm"
    )
    assert len({id_no_ema, id_control, id_logit}) == 3
    for untouched in ("source", "ske"):
        assert stage_identity(
            "resnet34", control.recognition, control, vocabulary, "d", "c", (), untouched
        ) == stage_identity(
            "resnet34", only_logit.recognition, only_logit, vocabulary, "d", "c", (), untouched
        )


def test_retained_recognition_selection_accepts_ema_schema3_and_verifies_roles(
    tmp_path: Path,
) -> None:
    task = tmp_path / "data/gbachd"
    run = tmp_path / "run"
    task.mkdir(parents=True)
    (run / "delivery").mkdir(parents=True)
    (run / "T4_recognition").mkdir(parents=True)
    vocabulary = Vocabulary(tuple(sorted("甲乙")))
    write_json(task / "vocabulary.json", {"tokens": vocabulary.tokens, "sha256": vocabulary.digest})
    (task / "source_train.jsonl").write_text("fixture\n")
    for split in ("train", "val"):
        page = PageRecord(f"t/{split}", "GBACHD", "p.png", "i", "p", 8, 8, split, True, (), (), ())
        write_pages(task / f"target_{split}.jsonl", (page,))
    (run / "vocabulary.json").write_bytes((task / "vocabulary.json").read_bytes())
    files = {p.name: file_hash(p) for p in sorted(task.glob("*.json*"))}
    config = read_reference_config(Path("configs/gbachd-longtail.json"))
    abductive = replace(config.abductive_recognition, epochs=2, global_batch=2)
    config = replace(config, abductive_recognition=abductive)
    identity_payload = {
        "schema": "reference-recognition-v2",
        "recipe": "B2",
        "task": str(task.resolve()),
        "source_sha256": "src-hash",
        "data_files": files,
        "config": asdict(config),
        "world_size": 1,
    }
    write_json(run / "run.json", {"identity": identity_payload, "git_revision": "rev"})
    report = {
        "passed": True,
        "run_identity": identity_payload,
        "source_sha256": "src-hash",
        "validation": {"cer": 0.12},
    }
    write_json(run / "verification.json", report)
    write_json(
        run / "delivery/verification.json",
        {
            "passed": True,
            "source_sha256": "src-hash",
            "run_verification_sha256": file_hash(run / "verification.json"),
            "predictions_exact": True,
            "metrics_exact": True,
            "validation": report["validation"],
        },
    )
    data_hash = configuration_digest({"files": files, "page_limits": asdict(config.page_limits)})
    ckpt_id = checkpoint_identity("resnet34", vocabulary, data_hash, "cfg-hash")
    history = [
        {"epoch": 1, "steps": 2, "validation_score": -0.14},
        {"epoch": 2, "steps": 4, "validation_score": -0.12},
    ]
    write_json(
        run / "T4_recognition/progress.json",
        {
            "identity": asdict(ckpt_id),
            "config": asdict(abductive),
            "best_epoch": 2,
            "history": history,
        },
    )
    write_json(
        run / "T4_recognition/artifact.json",
        {
            "identity": asdict(ckpt_id),
            "config": asdict(abductive),
            "completed_epochs": 2,
            "best_epoch": 2,
            "best_checkpoint": "epoch-0002.pt",
            "best_validation_score": -0.12,
        },
    )
    for ep, steps in ((1, 2), (2, 4)):
        torch.save(
            {
                "schema": 3,
                "identity": asdict(ckpt_id),
                "completed_epochs": ep,
                "steps": steps,
                "world_size": 1,
                "precision": "bf16",
                "model_state": {"w": torch.ones(1)},
                "student_state": {"w": torch.zeros(1)},
                "parameter_average": {
                    "schema": 1,
                    "decay": 0.999,
                    "updates": steps,
                    "names": ["w"],
                    "shadow": [torch.ones(1)],
                },
                "inference_parameters": "ema_with_student_buffers",
                "teacher_parameters": "student",
            },
            run / f"T4_recognition/epoch-{ep:04d}.pt",
        )
    parent = inspect_completed_recognition_stage(run, task)
    retained = inspect_retained_recognition_stage(run, parent, 1)
    assert retained.best_epoch == 1
    bad_ckpt = run / "T4_recognition/epoch-0001.pt"
    bad_payload = torch.load(bad_ckpt, weights_only=True)
    for change, message in (
        ({"schema": 2}, "Unexpected EMA fields"),
        ({"teacher_parameters": "ema"}, "parameter roles"),
        ({"model_state": bad_payload["student_state"]}, "incorrect inference parameters"),
        ({"parameter_average": None}, "EMA state"),
    ):
        torch.save({**bad_payload, **change}, bad_ckpt)
        with pytest.raises(ValueError, match=message):
            inspect_retained_recognition_stage(run, parent, 1)
