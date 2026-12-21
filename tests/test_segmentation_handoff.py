"""Verify stage ceilings and independent T3 selection using real page inference."""

from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch
from torch import nn

from kesar.artifacts.serialization import file_hash, write_json
from kesar.artifacts.weights import (
    SEGMENTATION_SCHEMA,
    inspect_segmentation_source,
    inspect_segmentation_stages,
    read_object,
)
from kesar.data.manifests import write_pages
from kesar.diagnostics import reuse
from kesar.inference.config import INITIAL_DECODE, CharacterDecoder, decode_record
from kesar.runtime.distributed import DistributedContext
from kesar.training.config import read_reference_config
from kesar.training.segmentation import evaluate_saved, structure_budget
from tests.test_frozen_weights import completed_segmentation
from tests.test_teacher_plans import target_page


def test_only_explicit_budget_allows_a_partial_schedule(tmp_path: Path) -> None:
    run, task = completed_segmentation(tmp_path, "mth")
    context = DistributedContext(0, 1, torch.device("cpu"))
    with pytest.raises(FileExistsError, match="delivery"):
        evaluate_saved(run, run / "delivery", context)
    with pytest.raises(ValueError, match="original workflow"):
        evaluate_saved(run, tmp_path / "other", context)
    stage = run / "T3_structure"
    execution = {"stop_after_epoch": 2, "validate_every": 2}
    config = read_reference_config(Path("configs/mth.json"))
    assert asdict(structure_budget(config, 2, 2)) == execution
    with pytest.raises(ValueError, match="exceeds"):
        structure_budget(config, config.structure.epochs + 1, 1)
    record = read_object(run / "run.json")
    identity = record["identity"]
    identity["config"]["structure"]["epochs"] = 8
    report = read_object(run / "verification.json")
    with pytest.raises(ValueError, match="Incomplete"):
        inspect_segmentation_stages(run, identity, report)

    identity.update(
        schema=SEGMENTATION_SCHEMA, validate_every=2, decode=decode_record(INITIAL_DECODE)
    )
    write_json(run / "run.json", record)
    progress = read_object(stage / "progress.json")
    progress.update(config={"epochs": 8}, execution=execution)
    write_json(stage / "progress.json", progress)
    artifact = read_object(stage / "artifact.json")
    artifact.update(config={"epochs": 8}, execution=execution, schedule_complete=False)
    write_json(stage / "artifact.json", artifact)
    (run / "validation_predictions.jsonl").write_text("{}\n")
    report.update(
        run_identity=identity,
        execution=execution,
        best_epoch=1,
        validation_epochs=[1, 2],
        validation={"f1": 1.0},
        artifact_sha256=file_hash(stage / "artifact.json"),
        progress_sha256=file_hash(stage / "progress.json"),
        predictions_sha256=file_hash(run / "validation_predictions.jsonl"),
    )
    write_json(run / "verification.json", report)
    t1, t3 = inspect_segmentation_stages(run, identity, report)
    delivery = read_object(run / "delivery/verification.json")
    delivery.update(
        schema=SEGMENTATION_SCHEMA,
        decode=identity["decode"],
        execution=execution,
        t1=asdict(t1),
        t3=asdict(t3),
        predictions_exact=True,
        metrics_exact=True,
        validation=report["validation"],
        run_verification_sha256=file_hash(run / "verification.json"),
    )
    write_json(run / "delivery/verification.json", delivery)
    assert inspect_segmentation_source(run, task).t3.completed_epochs == 2
    with pytest.raises(ValueError, match="budget"):
        inspect_segmentation_stages(
            run, identity, {**report, "execution": {**execution, "stop_after_epoch": 1}}
        )
    with pytest.raises(ValueError, match="budget"):
        inspect_segmentation_stages(
            run, identity, {**report, "execution": {**execution, "unrecognized": True}}
        )
    for changes in ({"best_epoch": 2}, {"validation_epochs": [2]}, {"validation": {}}):
        with pytest.raises(ValueError, match="validation summary"):
            inspect_segmentation_stages(run, identity, {**report, **changes})
    (stage / "progress.json").write_text("{}")
    with pytest.raises(ValueError, match="evidence changed"):
        inspect_segmentation_source(run, task)


def test_baseline_reloads_real_maps_and_binds_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Only the heavy backbone is replaced. Weights, sharding, decoding and files are real.
    def small_model(_initialization: object) -> nn.Module:
        return nn.Conv2d(3, 2, kernel_size=2, stride=2, bias=False)

    monkeypatch.setattr(reuse, "Segmenter", small_model)
    parent, task = completed_segmentation(tmp_path, "mth")
    source = inspect_segmentation_source(parent, task)
    model = small_model(None)
    with torch.no_grad():
        model.weight.fill_(0.06)
    weights = tmp_path / "small.pt"
    torch.save(
        {
            "schema": 2,
            "identity": asdict(source.t3.identity),
            "model_state": model.state_dict(),
            "completed_epochs": 1,
            "steps": 1,
            "world_size": 1,
            "precision": "fp32",
        },
        weights,
    )
    page = replace(target_page(tmp_path), split="val")
    (task / "target_val.jsonl").unlink()
    write_pages(task / "target_val.jsonl", (page, replace(page, page_id="second")))
    write_pages(task / "source_val.jsonl", (page,))
    files = {p.name: file_hash(p) for p in task.glob("*.json*")}
    stage = replace(source.t3, checkpoint=str(weights), checkpoint_sha256=file_hash(weights))
    source = replace(source, t1=replace(stage, stage="T1_segmentation"), t3=stage, data_files=files)
    context = DistributedContext(0, 1, torch.device("cpu"))
    decode = replace(INITIAL_DECODE, short_side=96)
    baseline, verified = tmp_path / "baseline", tmp_path / "verified"
    with pytest.raises(ValueError, match="outside"):
        reuse.export_baseline(task, source, decode, parent / "baseline", context)
    reuse.export_baseline(task, source, decode, baseline, context)
    report = read_object(baseline / "report.json")
    assert report["training_source_sha256"] != report["baseline_source_sha256"]
    assert len(report["page_map_sha256"]) == 2
    reuse.verify_reuse(task, source, baseline, decode, verified, context)
    path = verified / "verification.json"
    reuse.require_reuse(path, task, source, decode, 1, device_type="cpu")
    for profile, world, device in (
        (replace(decode, short_side=64), 1, "cpu"),
        (decode, 2, "cpu"),
        (decode, 1, "cuda"),
        (replace(decode, character_decoder=CharacterDecoder.SEEDED), 1, "cpu"),
    ):
        with pytest.raises(ValueError, match="exact pretrained weights"):
            reuse.require_reuse(path, task, source, profile, world, device_type=device)
    record = read_object(path)
    for key in ("t3_model_sha256", "source_sha256", "baseline_report_sha256"):
        write_json(path, {**record, key: "changed"})
        with pytest.raises(ValueError):
            reuse.require_reuse(path, task, source, decode, 1, device_type="cpu")
    write_json(path, record)
    with pytest.raises(FileExistsError):
        reuse.export_baseline(task, source, decode, baseline, context)
    for changed, profile in (
        (replace(source, t3=replace(stage, best_epoch=2)), decode),
        (source, replace(decode, short_side=64)),
    ):
        with pytest.raises(ValueError, match="Baseline does not verify"):
            reuse.verify_reuse(task, changed, baseline, profile, tmp_path / "rejected", context)
    write_json(baseline / "report.json", {**report, "page_map_sha256": {}})
    with pytest.raises(ValueError, match="inference differs"):
        reuse.verify_reuse(task, source, baseline, decode, tmp_path / "missing", context)
    write_json(baseline / "report.json", report)
    (baseline / "predictions.jsonl").write_text("")
    with pytest.raises(ValueError, match="Baseline does not verify"):
        reuse.require_reuse(path, task, source, decode, 1, device_type="cpu")
    with pytest.raises(ValueError, match="Baseline does not verify"):
        reuse.verify_reuse(task, source, baseline, decode, tmp_path / "missing", context)
