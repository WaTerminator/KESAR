"""Verify immutable checkpoint reuse and the gates separating it from resume."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from kesar.artifacts.checkpoints import checkpoint_identity
from kesar.artifacts.recognition_selection import inspect_retained_recognition_stage
from kesar.artifacts.selection import (
    SELECTION_POLICY,
    SegmentationCandidate,
    inspect_selected_segmentation_source,
    select_candidate,
)
from kesar.artifacts.serialization import file_hash, write_json
from kesar.artifacts.staged import (
    EMA_PARAMETERS,
    STAGED_SELECTION_POLICY,
    STAGED_SELECTION_SCHEMA,
    inspect_staged_segmentation_run,
    inspect_staged_segmentation_source,
)
from kesar.artifacts.weights import (
    SOURCE_RECOGNITION_SCHEMA,
    copy_frozen_weights,
    copy_stage_weights,
    inspect_completed_recognition_stage,
    inspect_recognition_source,
    inspect_segmentation_source,
    inspect_source_recognition_stage,
)
from kesar.data.manifests import write_pages
from kesar.data.vocabulary import Vocabulary, read_vocabulary
from kesar.inference.config import INITIAL_DECODE
from kesar.runtime.distributed import load_distributed_weights
from kesar.training.config import ReferenceConfig, read_reference_config
from kesar.training.line_assignment import ABMLineAssignment
from kesar.training.recipes import Recipe
from kesar.training.recognition import run_identity
from kesar.training.stages import configuration_digest
from kesar.types import PageRecord


def completed_segmentation(tmp_path: Path, task_name: str) -> tuple[Path, Path]:
    task = tmp_path / "data" / task_name
    run = tmp_path / "parent"
    task.mkdir(parents=True)
    (run / "delivery").mkdir(parents=True)
    vocabulary = Vocabulary(tuple(sorted("甲乙")))
    write_json(task / "vocabulary.json", {"tokens": vocabulary.tokens, "sha256": vocabulary.digest})
    (task / "source_train.jsonl").write_text("fixture source manifest\n")
    for split in ("train", "val"):
        page = PageRecord(
            f"target/{split}",
            "fixture",
            "page.png",
            "image",
            "pixels",
            32,
            32,
            split,
            True,
            (),
            (),
            (),
        )
        write_pages(task / f"target_{split}.jsonl", (page,))
    (run / "vocabulary.json").write_bytes((task / "vocabulary.json").read_bytes())
    files = {path.name: file_hash(path) for path in task.glob("*.json*")}
    limits = {"source": None, "target": None, "validation": None}
    config = {
        "task": task.name,
        "page_limits": limits,
        "precision": "bf16",
        "segmentation": {"epochs": 2},
        "structure": {"epochs": 2},
    }
    identity = {
        "schema": "reference-segmentation-v1",
        "recipe": "B1",
        "task": str(task),
        "source_sha256": "historical-source",
        "data_files": files,
        "config": config,
        "world_size": 4,
    }
    write_json(run / "run.json", {"identity": identity, "git_revision": "historical-revision"})
    write_json(
        run / "verification.json",
        {"passed": True, "run_identity": identity, "source_sha256": "historical-source"},
    )
    write_json(
        run / "delivery/verification.json",
        {
            "passed": True,
            "source_sha256": "historical-source",
            "run_verification_sha256": file_hash(run / "verification.json"),
        },
    )
    data_hash = configuration_digest({"files": files, "page_limits": limits})
    for name in ("T1_segmentation", "T3_structure"):
        stage = run / name
        stage.mkdir()
        model_identity = checkpoint_identity(
            "resnet50_unetpp", vocabulary, data_hash, "original-config"
        )
        history = [
            {"epoch": 1, "steps": 1, "validation_score": 1.0},
            {"epoch": 2, "steps": 2, "validation_score": 0.9},
        ]
        write_json(
            stage / "progress.json",
            {
                "identity": asdict(model_identity),
                "config": {"epochs": 2},
                "best_epoch": 1,
                "history": history,
            },
        )
        write_json(
            stage / "artifact.json",
            {
                "identity": asdict(model_identity),
                "config": {"epochs": 2},
                "completed_epochs": 2,
                "best_epoch": 1,
                "best_checkpoint": "epoch-0001.pt",
                "best_validation_score": 1.0,
            },
        )
        torch.save(
            {
                "schema": 2,
                "identity": asdict(model_identity),
                "completed_epochs": 1,
                "steps": 1,
                "world_size": 4,
                "precision": "bf16",
                "model_state": {"weight": torch.ones(2, 2)},
            },
            stage / "epoch-0001.pt",
        )
    return run, task


def test_frozen_copies_preserve_original_identity_and_reject_changes(tmp_path: Path) -> None:
    parent, task = completed_segmentation(tmp_path, "mth")
    source = inspect_segmentation_source(parent, task)
    destination = tmp_path / "child/pretrained"
    copy_frozen_weights(source, destination)
    copy_frozen_weights(source, destination)
    for stage in (source.t1, source.t3):
        copy = destination / (stage.stage + ".pt")
        assert file_hash(copy) == file_hash(Path(stage.checkpoint)) == stage.checkpoint_sha256
        payload = torch.load(copy, map_location="cpu", weights_only=True)
        assert payload["identity"] == asdict(stage.identity)
        torch.testing.assert_close(payload["model_state"]["weight"], torch.ones(2, 2))
    (destination / "T3_structure.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="copy changed"):
        copy_frozen_weights(source, destination)
    assert file_hash(Path(source.t3.checkpoint)) == source.t3.checkpoint_sha256


def staged_segmentation(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    parent, task = completed_segmentation(tmp_path, "gbachd")
    base = tmp_path / "staged"
    run = base / "restored"
    stage = run / "T3_structure"
    stage.mkdir(parents=True)
    config = replace(
        read_reference_config(Path("configs/gbachd.json")),
        task=task.name,
    )
    config_path = base / "config.json"
    write_json(config_path, asdict(config))
    inputs = {str(path): file_hash(path) for path in task.glob("*.json*")}
    inputs[str(config_path)] = file_hash(config_path)
    plan = {
        "schema": "restored-ske-short-budget-v1",
        "output": str(base),
        "task": str(task),
        "source_sha256": "staged-source",
        "configurations": {"restored": str(config_path)},
        "input_sha256": inputs,
        "execution_stops": [2],
        "validate_every": 1,
        "training_target_pages": ["target/train"],
        "t1_stage": str(parent / "T1_segmentation"),
    }
    plan_path = base / "plan.json"
    write_json(plan_path, plan)
    run_identity = {
        "schema": "staged-ske-comparison-v1",
        "plan_sha256": file_hash(plan_path),
        "source_sha256": "staged-source",
        "config": asdict(config),
        "world_size": 4,
        "arm": "restored",
    }
    write_json(run / "run.json", {"identity": run_identity, "git_revision": "stage-revision"})
    identity = checkpoint_identity(
        "resnet50_unetpp",
        read_vocabulary(task / "vocabulary.json"),
        configuration_digest({"data": inputs, "limits": asdict(config.page_limits)}),
        "staged-config",
    )
    history = [
        {"epoch": 1, "steps": 45, "validation_score": 0.8},
        {"epoch": 2, "steps": 90, "validation_score": 0.9},
    ]
    write_json(
        stage / "progress.json",
        {
            "identity": asdict(identity),
            "config": asdict(config.structure),
            "history": history,
            "best_epoch": 2,
        },
    )
    write_json(
        stage / "artifact.json",
        {
            "identity": asdict(identity),
            "config": asdict(config.structure),
            "execution": {"stop_after_epoch": 2, "validate_every": 1},
            "schedule_complete": False,
            "completed_epochs": 2,
            "best_epoch": 2,
            "best_checkpoint": "epoch-0002.pt",
        },
    )
    for epoch in (1, 2):
        torch.save(
            {
                "schema": 3,
                "identity": asdict(identity),
                "completed_epochs": epoch,
                "steps": history[epoch - 1]["steps"],
                "world_size": 4,
                "precision": "bf16",
                "inference_parameters": EMA_PARAMETERS,
                "teacher_parameters": "student",
                "model_state": {"weight": torch.full((2, 2), 2.0)},
                "student_state": {"weight": torch.full((2, 2), 7.0)},
                "parameter_average": {
                    "schema": 1,
                    "decay": 0.999,
                    "updates": history[epoch - 1]["steps"],
                    "names": ["weight"],
                    "shadow": [torch.full((2, 2), 2.0)],
                },
            },
            stage / f"epoch-{epoch:04d}.pt",
        )
    quality = base / "quality.json"
    write_json(quality, {"scope": "Synthetic artifact fixture, not an actual quality review"})
    evidence = base / "selection.json"
    write_json(
        evidence,
        {
            "schema": STAGED_SELECTION_SCHEMA,
            "policy": STAGED_SELECTION_POLICY,
            "decision": "accept_for_abm_comparison",
            "inference_parameters": EMA_PARAMETERS,
            "character_truth_used_for_selection": False,
            "rationale": "Fixture selection",
            "plan": str(plan_path),
            "run_sha256": file_hash(run / "run.json"),
            "plan_sha256": file_hash(plan_path),
            "progress_sha256": file_hash(stage / "progress.json"),
            "selected_epoch": 1,
            "completed_epochs": 2,
            "checkpoint_sha256": file_hash(stage / "epoch-0001.pt"),
            "data_files": {path.name: file_hash(path) for path in task.glob("*.json*")},
            "quality_evidence": {str(quality): file_hash(quality)},
        },
    )
    return run, task, plan_path, evidence


def test_staged_selection_preserves_budget_identity_and_loads_ema(tmp_path: Path) -> None:
    run, task, plan, evidence = staged_segmentation(tmp_path)
    artifact = run / "T3_structure/artifact.json"
    before = file_hash(artifact)
    candidate = inspect_staged_segmentation_run(run, task, plan, 1)
    selected = inspect_staged_segmentation_source(run, task, evidence)
    assert candidate.t3 == selected.t3
    assert selected.execution.completed_epochs == selected.t3.completed_epochs == 2
    assert selected.execution.schedule_epochs == 63
    assert selected.t3.best_epoch == 1
    assert selected.selection.inference_parameters == EMA_PARAMETERS
    copy_frozen_weights(selected, tmp_path / "pretrained")
    checkpoint = tmp_path / "pretrained/T3_structure.pt"
    assert file_hash(checkpoint) == selected.t3.checkpoint_sha256
    model = torch.nn.Linear(2, 2, bias=False)
    load_distributed_weights(checkpoint, model, selected.t3.identity)
    torch.testing.assert_close(model.weight, torch.full((2, 2), 2.0))
    assert file_hash(artifact) == before
    assert json.loads(artifact.read_text())["best_epoch"] == 2


@pytest.mark.parametrize("failure", ("role", "budget", "active_history"))
def test_staged_candidate_rejects_role_or_execution_mismatch(tmp_path: Path, failure: str) -> None:
    run, task, plan, _ = staged_segmentation(tmp_path)
    stage = run / "T3_structure"
    if failure == "role":
        path = stage / "epoch-0001.pt"
        payload = torch.load(path, weights_only=True)
        torch.save({**payload, "inference_parameters": "student"}, path)
    elif failure == "budget":
        path = stage / "artifact.json"
        artifact = json.loads(path.read_text())
        write_json(path, {**artifact, "schedule_complete": True})
    else:
        path = stage / "progress.json"
        progress = json.loads(path.read_text())
        progress["history"].append({"epoch": 3, "steps": 135, "validation_score": 0.91})
        write_json(path, progress)
    with pytest.raises(ValueError, match="incomplete|EMA checkpoint parameter roles"):
        inspect_staged_segmentation_run(run, task, plan, 1)


@pytest.mark.parametrize("failure", ("decision", "evidence", "checkpoint"))
def test_staged_selection_requires_bound_quality_decision(tmp_path: Path, failure: str) -> None:
    run, task, _, evidence = staged_segmentation(tmp_path)
    decision = json.loads(evidence.read_text())
    if failure == "decision":
        decision["decision"] = "continue_unchanged_observation"
        write_json(evidence, decision)
    elif failure == "evidence":
        Path(next(iter(decision["quality_evidence"]))).write_text("changed review")
    else:
        checkpoint = run / "T3_structure/epoch-0001.pt"
        payload = torch.load(checkpoint, weights_only=True)
        payload["student_state"]["weight"].fill_(9)
        torch.save(payload, checkpoint)
    with pytest.raises(
        ValueError, match="quality selection|quality evidence|changed training inputs"
    ):
        inspect_staged_segmentation_source(run, task, evidence)


@pytest.mark.parametrize(
    "failure", ("data", "incomplete", "checkpoint", "delivery", "mixed_schema")
)
def test_pretrained_source_rejects_unverified_or_inconsistent_inputs(
    tmp_path: Path, failure: str
) -> None:
    parent, task = completed_segmentation(tmp_path, "mth")
    if failure == "data":
        (task / "source_train.jsonl").write_text("changed")
    elif failure == "mixed_schema":
        path = parent / "T3_structure/artifact.json"
        record = json.loads(path.read_text())
        write_json(path, {**record, "progress_sha256": file_hash(path.parent / "progress.json")})
    elif failure == "incomplete":
        path = parent / "T3_structure/artifact.json"
        record = json.loads(path.read_text())
        write_json(path, {**record, "completed_epochs": 1})
    elif failure == "checkpoint":
        path = parent / "T3_structure/epoch-0001.pt"
        record = torch.load(path, map_location="cpu", weights_only=True)
        torch.save({**record, "completed_epochs": 2}, path)
    else:
        write_json(parent / "delivery/verification.json", {"passed": False})
    with pytest.raises(ValueError):
        inspect_segmentation_source(parent, task)


def completed_recognition(
    tmp_path: Path, task_name: str = "mth"
) -> tuple[Path, Path, Path, ReferenceConfig]:
    segmentation, task = completed_segmentation(tmp_path, task_name)
    run = tmp_path / "recognition"
    (run / "T2_recognition").mkdir(parents=True)
    (run / "delivery").mkdir()
    base = read_reference_config(Path("configs/mth.json"))
    config = replace(base, task=task_name, recognition=replace(base.recognition, epochs=2))
    stage_config = asdict(config.recognition)
    record = json.loads((segmentation / "run.json").read_text())
    identity = {
        **record["identity"],
        "schema": "reference-recognition-v1",
        "config": asdict(config),
    }
    write_json(run / "run.json", {"identity": identity, "git_revision": "source-recognizer"})
    write_json(
        run / "verification.json",
        {"passed": True, "run_identity": identity, "source_sha256": "historical-source"},
    )
    write_json(
        run / "delivery/verification.json",
        {
            "passed": True,
            "source_sha256": "historical-source",
            "run_verification_sha256": file_hash(run / "verification.json"),
        },
    )
    (run / "vocabulary.json").write_bytes((task / "vocabulary.json").read_bytes())
    for name in ("artifact.json", "progress.json"):
        metadata = json.loads((segmentation / "T1_segmentation" / name).read_text())
        metadata["identity"]["model"] = "resnet34"
        metadata["config"] = stage_config
        write_json(run / "T2_recognition" / name, metadata)
    payload = torch.load(segmentation / "T1_segmentation/epoch-0001.pt", weights_only=True)
    payload["identity"]["model"] = "resnet34"
    torch.save(payload, run / "T2_recognition/epoch-0001.pt")
    return run, segmentation, task, config


def test_b2_imports_original_t2_and_binds_recipe_and_pretrained_identity(tmp_path: Path) -> None:
    parent, segmentation, task, config = completed_recognition(tmp_path)
    source = inspect_recognition_source(parent, task)
    frozen = inspect_segmentation_source(segmentation, task)
    destination = tmp_path / "b2/pretrained"
    copy_stage_weights(source.t2, destination)
    assert file_hash(destination / "T2_recognition.pt") == source.t2.checkpoint_sha256
    identity = run_identity(task, config, frozen, INITIAL_DECODE, 4, Recipe.B2, source)
    assert identity["recipe"] == "B2"
    assert identity["recognition_source"] == asdict(source)
    assert source.t2.stage == "T2_recognition" and source.t2.best_epoch == 1
    annotated = replace(config, abm_line_assignment=ABMLineAssignment.ANNOTATED)
    annotated_identity = run_identity(task, annotated, frozen, INITIAL_DECODE, 4, Recipe.B2, source)
    assert annotated_identity["config"] == asdict(annotated)
    assert annotated_identity != identity
    direct = run_identity(task, annotated, frozen, INITIAL_DECODE, 4, Recipe.B1, None)
    assert direct["config"] == asdict(annotated)
    assert (
        direct["active_stages"]["abductive_recognition"]["teacher"]["line_assignment"]
        == "predicted_lines"
    )
    for recipe, pretrained in ((Recipe.B2, None), (Recipe.B1, source)):
        with pytest.raises(ValueError, match="verified T2"):
            run_identity(task, config, frozen, INITIAL_DECODE, 4, recipe, pretrained)
    altered = replace(config, recognition=replace(config.recognition, learning_rate=0.004))
    with pytest.raises(ValueError, match="source T2 training recipe"):
        run_identity(task, altered, frozen, INITIAL_DECODE, 4, Recipe.B2, source)
    mismatched_source = replace(
        source,
        t2=replace(source.t2, identity=replace(source.t2.identity, model="regnet_y_1_6gf")),
    )
    with pytest.raises(ValueError, match="architecture"):
        run_identity(task, config, frozen, INITIAL_DECODE, 4, Recipe.B2, mismatched_source)


def test_b2_accepts_historical_t2_defaults_without_rewriting_weights(tmp_path: Path) -> None:
    parent, segmentation, task, config = completed_recognition(tmp_path)
    historical = asdict(config.recognition)
    for key in ("segmentation_objective", "parameter_averaging", "target_region_minimum_negatives"):
        del historical[key]
    run = json.loads((parent / "run.json").read_text())
    run["identity"]["config"]["recognition"] = historical
    write_json(parent / "run.json", run)
    verification = json.loads((parent / "verification.json").read_text())
    write_json(parent / "verification.json", {**verification, "run_identity": run["identity"]})
    delivery = json.loads((parent / "delivery/verification.json").read_text())
    write_json(
        parent / "delivery/verification.json",
        {**delivery, "run_verification_sha256": file_hash(parent / "verification.json")},
    )
    for name in ("artifact.json", "progress.json"):
        path = parent / "T2_recognition" / name
        record = json.loads(path.read_text())
        write_json(path, {**record, "config": historical})
    before = file_hash(parent / "T2_recognition/epoch-0001.pt")
    source = inspect_recognition_source(parent, task)
    frozen = inspect_segmentation_source(segmentation, task)
    identity = run_identity(task, config, frozen, INITIAL_DECODE, 4, Recipe.B2, source)
    assert identity["recognition_source"] == asdict(source)
    assert file_hash(Path(source.t2.checkpoint)) == before
    assert json.loads((parent / "T2_recognition/artifact.json").read_text())["config"] == historical
    changed = replace(config, recognition=replace(config.recognition, learning_rate=0.004))
    with pytest.raises(ValueError, match="source T2 training recipe"):
        run_identity(task, changed, frozen, INITIAL_DECODE, 4, Recipe.B2, source)


def source_only_recognition(tmp_path: Path) -> tuple[Path, Path]:
    run, _, task, _ = completed_recognition(tmp_path)
    record = json.loads((run / "run.json").read_text())
    identity = record["identity"]
    del identity["recipe"]
    identity.update(
        schema=SOURCE_RECOGNITION_SCHEMA,
        supervision="source_characters_only",
        stages=["T2_recognition"],
    )
    write_json(run / "run.json", record)
    write_json(
        run / "source_predictions.json", [{"index": 0, "class_index": 0, "probability": 0.8}]
    )
    report = {
        "passed": True,
        "run_identity": identity,
        "source_sha256": "historical-source",
        "validation": {"accuracy": 1.0},
        "source_predictions_sha256": file_hash(run / "source_predictions.json"),
    }
    write_json(run / "verification.json", report)
    write_json(
        run / "delivery/verification.json",
        {
            "schema": SOURCE_RECOGNITION_SCHEMA,
            "passed": True,
            "source_sha256": "historical-source",
            "world_size": 4,
            "run_verification_sha256": file_hash(run / "verification.json"),
            "source_predictions_sha256": report["source_predictions_sha256"],
            "predictions_exact": True,
            "metrics_exact": True,
            "validation": report["validation"],
        },
    )
    return run, task


def test_source_only_t2_requires_distinct_scope_and_independent_delivery(tmp_path: Path) -> None:
    run, task = source_only_recognition(tmp_path)
    stage = inspect_source_recognition_stage(run, task)
    assert stage.stage == "T2_recognition" and stage.completed_epochs == 2
    source = inspect_recognition_source(run, task)
    assert source.t2 == stage
    path = run / "delivery/verification.json"
    original = json.loads(path.read_text())
    write_json(path, {**original, "predictions_exact": False})
    with pytest.raises(ValueError, match="source-only T2"):
        inspect_recognition_source(run, task)
    write_json(path, original)
    (run / "T4_recognition").mkdir()
    with pytest.raises(ValueError, match="source-only recognition|Source-only recognition"):
        inspect_recognition_source(run, task)


@pytest.mark.parametrize("failure", ("scope", "partial", "architecture", "predictions"))
def test_source_only_parent_rejects_changed_or_partial_evidence(
    tmp_path: Path, failure: str
) -> None:
    run, task = source_only_recognition(tmp_path)
    record = json.loads((run / "run.json").read_text())
    if failure == "scope":
        record["identity"]["supervision"] = "adapted_target_characters"
    elif failure == "partial":
        record["identity"]["config"]["page_limits"]["source"] = 16
    elif failure == "architecture":
        record["identity"]["config"]["recognition_architecture"] = "regnet_y_1_6gf"
    else:
        (run / "source_predictions.json").write_text("[]\n")
    write_json(run / "run.json", record)
    report = json.loads((run / "verification.json").read_text())
    write_json(run / "verification.json", {**report, "run_identity": record["identity"]})
    delivery = json.loads((run / "delivery/verification.json").read_text())
    write_json(
        run / "delivery/verification.json",
        {**delivery, "run_verification_sha256": file_hash(run / "verification.json")},
    )
    with pytest.raises(ValueError):
        inspect_recognition_source(run, task)


def test_line_supervised_selection_keeps_parent_artifacts_and_verifies_epoch(
    tmp_path: Path,
) -> None:
    recognizer, parent, task, _ = completed_recognition(tmp_path)
    source = inspect_segmentation_source(parent, task)
    original = file_hash(parent / "T3_structure/artifact.json")
    checkpoint = parent / "T3_structure/epoch-0002.pt"
    payload = torch.load(source.t3.checkpoint, weights_only=True)
    payload.update(completed_epochs=2, steps=2)
    torch.save(payload, checkpoint)
    candidates = (
        SegmentationCandidate(1, source.t3.checkpoint_sha256, 0.98, 70),
        SegmentationCandidate(2, file_hash(checkpoint), 0.94, 90),
    )
    assert select_candidate(candidates, 0.93).epoch == 2
    assert select_candidate(candidates, 0.95).epoch == 1
    with pytest.raises(ValueError, match="No checkpoint"):
        select_candidate(candidates, 0.99)
    evidence = tmp_path / "selection.json"
    record = {
        "schema": "ske-checkpoint-selection-v1",
        "policy": SELECTION_POLICY,
        "parent_run_sha256": source.run_sha256,
        "data_files": source.data_files,
        "validation_split": "target_val",
        "character_truth_used_for_selection": False,
        "recognition_source": asdict(inspect_recognition_source(recognizer, task)),
        "known_reference_characters": 100,
        "candidates": [asdict(candidate) for candidate in candidates],
        "minimum_line_f1": 0.93,
        "selected_epoch": 2,
    }
    write_json(evidence, record)
    selected = inspect_selected_segmentation_source(parent, task, evidence)
    assert selected.t3.best_epoch == 2 and source.t3.best_epoch == 1
    assert selected.selection is not None and selected.selection.evidence_sha256 == file_hash(
        evidence
    )
    assert file_hash(parent / "T3_structure/artifact.json") == original
    write_json(evidence, {**record, "selected_epoch": 1})
    with pytest.raises(ValueError, match="selection objective"):
        inspect_selected_segmentation_source(parent, task, evidence)
    write_json(evidence, record)
    payload["steps"] = 1
    torch.save(payload, checkpoint)
    with pytest.raises(ValueError, match="checkpoint changed"):
        inspect_selected_segmentation_source(parent, task, evidence)


@pytest.mark.parametrize("failure", ("wrong_model", "incomplete", "delivery", "data"))
def test_t2_import_rejects_incompatible_or_unverified_sources(tmp_path: Path, failure: str) -> None:
    parent, _, task, _ = completed_recognition(tmp_path)
    if failure in ("wrong_model", "incomplete"):
        path = parent / "T2_recognition/artifact.json"
        metadata = json.loads(path.read_text())
        if failure == "wrong_model":
            metadata["identity"]["model"] = "resnet50_unetpp"
        else:
            metadata["completed_epochs"] = 1
        write_json(path, metadata)
    elif failure == "delivery":
        write_json(parent / "delivery/verification.json", {"passed": False})
    else:
        (task / "source_train.jsonl").write_text("changed\n")
    with pytest.raises(ValueError):
        inspect_recognition_source(parent, task)


def test_adapted_recognition_evaluation_requires_completed_stage_and_exact_delivery(
    tmp_path: Path,
) -> None:
    run, _, task, config = completed_recognition(tmp_path)
    (run / "T2_recognition").rename(run / "T4_recognition")
    record = json.loads((run / "run.json").read_text())
    identity = record["identity"]
    identity.update(schema="reference-recognition-v2", recipe="B2")
    identity["config"]["abductive_recognition"] = asdict(config.recognition)
    write_json(run / "run.json", record)
    report = {
        "passed": True,
        "run_identity": identity,
        "source_sha256": "historical-source",
        "validation": {"cer": 0.1},
    }
    write_json(run / "verification.json", report)
    delivery = {
        "passed": True,
        "source_sha256": "historical-source",
        "run_verification_sha256": file_hash(run / "verification.json"),
        "validation": report["validation"],
        "predictions_exact": True,
        "metrics_exact": True,
    }
    write_json(run / "delivery/verification.json", delivery)
    stage = inspect_completed_recognition_stage(run, task)
    assert stage.stage == "T4_recognition" and stage.completed_epochs == 2
    original_metadata = file_hash(run / "T4_recognition/artifact.json")
    retained = run / "T4_recognition/epoch-0002.pt"
    payload = torch.load(Path(stage.checkpoint), weights_only=True)
    torch.save({**payload, "completed_epochs": 2, "steps": 2}, retained)
    selected = inspect_retained_recognition_stage(run, stage, 2)
    assert selected.best_epoch == 2 and stage.best_epoch == 1
    assert file_hash(run / "T4_recognition/artifact.json") == original_metadata
    torch.save({**payload, "completed_epochs": 2, "steps": 999}, retained)
    with pytest.raises(ValueError, match="disagrees"):
        inspect_retained_recognition_stage(run, stage, 2)
    with pytest.raises(ValueError, match="outside"):
        inspect_retained_recognition_stage(run, stage, 3)
    write_json(run / "delivery/verification.json", {**delivery, "predictions_exact": False})
    with pytest.raises(ValueError, match="consistent completed delivery"):
        inspect_completed_recognition_stage(run, task)
    write_json(run / "delivery/verification.json", delivery)
    progress = json.loads((run / "T4_recognition/progress.json").read_text())
    progress["history"].pop()
    write_json(run / "T4_recognition/progress.json", progress)
    with pytest.raises(ValueError, match="Incomplete or inconsistent"):
        inspect_completed_recognition_stage(run, task)
