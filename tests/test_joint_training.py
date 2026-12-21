"""Guard the original T3 settings, B2 eligibility and joint delivery boundary."""

import json
import os
import shutil
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from kesar.artifacts.joint import recorded_rounds
from kesar.artifacts.serialization import file_hash, write_json
from kesar.artifacts.weights import read_object
from kesar.diagnostics.joint import evaluate_joint
from kesar.experiments.reporting import summarize
from kesar.inference.bundles import load_inference_bundle
from kesar.inference.portable import export_bundle, load_portable_bundle
from kesar.runtime.distributed import DistributedContext
from kesar.training.config import OSRScope, read_reference_config
from kesar.training.joint_parent import _training_settings, inspect_joint_parent
from kesar.training.recipes import Recipe
from tools.analysis.compare_joint import compare_joint
from tools.analysis.compare_rounds import compare_local_osr, compare_rounds
from tools.analysis.joint_evidence import (
    TrainingEvidence,
    common_task,
    initial_supervision,
    inspect_arm,
    require_scope_variant,
    stage_history,
)


def test_joint_uses_bound_t3_settings_and_rejects_recipe_drift(tmp_path: Path) -> None:
    config = read_reference_config(Path("configs/gbachd-longtail.json"))
    t3 = {
        "schema": "staged-ske-comparison-v1",
        "source_sha256": "original",
        "plan_sha256": "plan",
        "config": asdict(config),
    }
    manifest = tmp_path / "run.json"
    write_json(manifest, {"identity": t3})
    recorded = {
        "directory": str(tmp_path),
        "training_source_sha256": "original",
        "plan_sha256": "plan",
        "run_sha256": file_hash(manifest),
    }
    # The archived T4 template has a placeholder structure stage.
    t4 = {**asdict(config), "structure": {"epochs": 1}}
    parent = {"segmentation_source": recorded, "config": t4}
    assert _training_settings(parent, config) == file_hash(manifest)
    drift = replace(config.joint_segmentation, target_region_minimum_negatives=50000)
    with pytest.raises(ValueError, match="T5 must retain"):
        _training_settings(parent, replace(config, joint_segmentation=drift))
    with pytest.raises(ValueError, match="T6 must retain"):
        _training_settings(parent, replace(config, recognition_logit_adjustment=0.0))
    del t4["abm_objective"]
    with pytest.raises(ValueError, match="T6 must retain"):
        _training_settings(parent, config)
    write_json(manifest, {"identity": {}})
    with pytest.raises(ValueError, match="manifest changed"):
        _training_settings(parent, config)


def test_reject_non_abm_parent_before_loading_weights(tmp_path: Path) -> None:
    config = read_reference_config(Path("configs/default.json"))
    write_json(tmp_path / "run.json", {"identity": {"recipe": "B1"}})
    with pytest.raises(ValueError, match="delivered B2"):
        inspect_joint_parent(tmp_path, tmp_path / config.task, config)


@pytest.fixture
def tutorial() -> Path:
    fixture = os.environ.get("KESAR_JOINT_MINI")
    if not fixture:
        pytest.skip("Set KESAR_JOINT_MINI to the completed CPU tutorial joint run")
    return Path(fixture).resolve()


@pytest.mark.data
def test_rounds_measure_fixed_endpoints_and_reject_a_teacher_reset(
    tutorial: Path, tmp_path: Path
) -> None:
    candidate = tmp_path / "joint"
    shutil.copytree(
        tutorial, candidate, ignore=shutil.ignore_patterns("*.pt", "pretrained", "cache")
    )
    arm = inspect_arm(candidate)
    first, second = arm.rounds[:2]
    final = arm.rounds[-1]
    result = compare_rounds(candidate)
    key = f"{final.recognition}_minus_{first.recognition}"
    assert result["primary"] == f"{key}.cer"
    assert len(result["metrics"]) == 1 + 2 * len(arm.rounds)
    delta = result["contrasts"][key]["cer"]
    assert delta["control"] == arm.replay[first.recognition]["validation"]["cer"]
    assert delta["candidate"] == arm.replay[final.recognition]["validation"]["cer"]
    summary = summarize(tutorial)
    assert summary["stage_completed_updates"] == {
        name: block["epochs"][-1]["steps"] for name, block in result["history"].items()
    }
    assert len(summary["pseudo"]) == 2 * len(arm.rounds)
    assert summary["validation"] == arm.replay[final.recognition]["validation"]
    snapshot = candidate / second.directory / "pseudo/T6/epoch-0001/artifact.json"
    reset = read_object(snapshot)
    reset["identity"]["teacher_recognizer"] = arm.recorded["t3_t4"]["recognizer_sha256"]
    write_json(snapshot, reset)
    with pytest.raises(ValueError, match="Incorrect model handoff"):
        compare_rounds(candidate)


@pytest.mark.data
def test_paired_walkthrough_rejects_changed_evidence(tutorial: Path, tmp_path: Path) -> None:
    if tutorial.name != "joint-B3":
        pytest.skip("Use the paired tutorial directories joint-B2 and joint-B3")
    control = tutorial.with_name("joint-B2")
    with pytest.raises(ValueError, match="Smoke runs"):
        inspect_arm(tutorial.with_name("joint-B3-smoke"), Recipe.B3)
    result = compare_joint(control, tutorial)
    assert result["schema"] == "paired-joint-validation-v2"
    assert "shared_lines" not in result
    assert len(result["metrics"]) == 5 and len(result["contrasts"]) == 8
    with pytest.raises(ValueError, match="all_lines_v1 and count_mismatch_v1"):
        compare_joint(control, tutorial, count_mismatch=tutorial)
    b2 = inspect_arm(control, Recipe.B2)
    candidate = tmp_path / "candidate"
    shutil.copytree(
        tutorial, candidate, ignore=shutil.ignore_patterns("*.pt", "pretrained", "cache")
    )
    b3 = inspect_arm(candidate, Recipe.B3)
    assert result["osr_scope"] == b3.osr_scope
    training = TrainingEvidence.read(common_task(b2, b3))
    assert result["joint_rounds"] == len(b3.rounds) >= 2
    first = b3.rounds[0]
    snapshot = candidate / first.directory / "pseudo/T6/epoch-0002/artifact.json"
    original = read_object(snapshot)
    for changes in (
        {"identity": {**original["identity"], "teacher_segmenter": "0" * 64}},
        {"statuses": {"no_anchors": training.lines}},
    ):
        write_json(snapshot, {**original, **changes})
        with pytest.raises(ValueError, match="Pseudo epoch mismatch"):
            stage_history(b3, "T6_recognition", training, first)
    write_json(snapshot, original)
    for changed in (
        replace(b3, identity={**b3.identity, "parent": {}}),
        replace(b3, recorded={**b3.recorded, "t3_t4": {}}),
    ):
        with pytest.raises(ValueError, match="baseline predictions"):
            common_task(b2, changed)
    epoch = candidate / first.directory / "pseudo/T5/epoch-0001"
    path = epoch / "records.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    artifact = epoch / "artifact.json"
    if b3.osr_scope == OSRScope.COUNT_MISMATCH:
        kept = next(
            line for row in rows for line in row["lines"] if line["detail"].startswith("OSR kept")
        )
        kept["boxes"][0]["x1"] += 1
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        write_json(artifact, {**read_object(artifact), "records_sha256": file_hash(path)})
        with pytest.raises(ValueError, match="Equal-count T5 line changed"):
            initial_supervision(b2, b3, training.pages)
        kept["boxes"][0]["x1"] -= 1
    rows[0]["lines"][0]["supervision_weight"] = 0.2
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    write_json(artifact, {**read_object(artifact), "records_sha256": file_hash(path)})
    with pytest.raises(ValueError, match="Unpaired T5"):
        initial_supervision(b2, b3, training.pages)
    delivery = candidate / "delivery/verification.json"
    write_json(delivery, {**read_object(delivery), "metrics_exact": False})
    with pytest.raises(ValueError, match="verified full B3"):
        inspect_arm(candidate, Recipe.B3)


@pytest.mark.data
def test_osr_scope_comparison_reuses_one_control(tutorial: Path) -> None:
    third = tutorial.with_name("joint-B3-count")
    if not third.is_dir():
        pytest.skip("Run the optional joint-B3-count scope ablation")
    control = tutorial.with_name("joint-B2")
    result = compare_joint(control, tutorial, count_mismatch=third)
    assert result["schema"] == "paired-joint-scope-validation-v2"
    assert result["primary"] == "restricted_final_minus_b3_final.cer"
    assert set(result["shared_lines"]) == set(result["metrics"]) - {"parent"}
    assert len(result["metrics"]) == 7 and len(result["contrasts"]) == 15
    delta = result["contrasts"]["restricted_final_minus_b3_final"]["cer"]
    expected = result["metrics"]["restricted_final"]["validation"]["cer"]
    assert delta["candidate"] == expected
    assert delta["control"] == result["metrics"]["b3_final"]["validation"]["cer"]
    first = result["initial_supervision"]["restricted"]
    assert first["changed_lines"] == first["fewer_boxes"] + first["more_boxes"]

    full = inspect_arm(tutorial, Recipe.B3)
    restricted = inspect_arm(third, Recipe.B3)
    with pytest.raises(ValueError, match="baseline predictions"):
        common_task(inspect_arm(control, Recipe.B2), restricted)
    for changed in (
        replace(restricted, identity={**restricted.identity, "source_sha256": "0" * 64}),
        replace(restricted, replay={**restricted.replay, "t3_t4": {}}),
    ):
        with pytest.raises(ValueError, match="same source"):
            require_scope_variant(full, changed)


@pytest.mark.data
def test_compare_local_osr_at_every_fixed_endpoint(tutorial: Path) -> None:
    count, local = (tutorial.with_name(f"joint-B3-{scope}") for scope in ("count", "local"))
    if not count.is_dir() or not local.is_dir():
        pytest.skip("Run the paired local and count-mismatch tutorials")
    report = compare_local_osr(count, local)
    rounds = inspect_arm(local).rounds
    final = rounds[-1].recognition
    assert report["primary"] == f"{final}.cer"
    assert len(report["contrasts"]) == 2 * len(rounds)
    for current in rounds:
        for pair in (current.segmentation, current.recognition):
            delta = report["contrasts"][pair]["cer"]
            for arm, key in (("local", "candidate"), ("count", "control")):
                assert delta[key] == report["metrics"][arm][pair]["validation"]["cer"]
    with pytest.raises(ValueError, match="count_mismatch_v1 and lcs_local_v1"):
        compare_local_osr(local, count)


@pytest.mark.data
def test_real_joint_replay_rejects_partial_results_and_exports(
    tutorial: Path, tmp_path: Path
) -> None:
    """Use a completed CPU walkthrough. Never modify the supplied evidence."""
    original = tutorial
    run = tmp_path / "copy"
    run.mkdir()
    rounds = recorded_rounds(read_object(original / "run.json")["identity"])
    for name in (
        "run.json",
        "verification.json",
        "vocabulary.json",
        *(p.name for p in original.glob("*predictions.jsonl")),
        "rounds",
    ):
        (run / name).symlink_to(original / name)
    frozen = run / "pretrained"
    frozen.mkdir()
    for name in ("T3_structure.pt", "T4_recognition.pt"):
        (frozen / name).symlink_to(original / "pretrained" / name)
    output = tmp_path / "delivery"
    context = DistributedContext(0, 1, torch.device("cpu"))
    for path, reason in (
        (run / "t3_t4_predictions.jsonl", "prediction file changed"),
        (frozen / "T3_structure.pt", "Frozen joint parent changed"),
    ):
        source = path.readlink()
        path.unlink()
        path.write_bytes(b"changed")
        with pytest.raises(ValueError, match=reason):
            evaluate_joint(run, output, context)
        assert not output.exists()
        path.unlink()
        path.symlink_to(source)
    report = evaluate_joint(run, output, context)
    assert report["predictions_exact"] and report["metrics_exact"]
    assert set(report["comparisons"]) == {
        "t3_t4",
        *(r.segmentation for r in rounds),
        *(r.recognition for r in rounds),
    }
    frozen.rename(run / "offline")
    pair, decode = load_inference_bundle(run, context.device)
    assert pair.origin.parent_checkpoint_indexed is True
    export_bundle(run, tmp_path / "portable", None)
    portable, effective = load_portable_bundle(tmp_path / "portable", context.device)
    assert (portable.origin, effective) == (pair.origin, decode)
    metadata = read_object(tmp_path / "portable/manifest.json")["metadata"]
    assert metadata["joint_rounds"] == len(rounds)
    assert metadata["checkpoint_policy"] == "last_epoch"
    for stage, origin in (
        ("T5_osr", pair.origin.segmenter),
        ("T6_recognition", pair.origin.recognizer),
    ):
        artifact = read_object(run / rounds[-1].directory / stage / "artifact.json")
        assert origin.epoch == artifact["completed_epochs"]
        assert origin.checkpoint_sha256 == artifact["selected_checkpoint_sha256"]
    assert read_object(output / "verification.json") == report
