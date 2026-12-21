"""Require current correctness and smoke evidence before formal training."""

import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import cast

from kesar.artifacts.provenance import repository_revision, repository_root, source_digest
from kesar.artifacts.serialization import object_mapping, text_value
from kesar.artifacts.weights import read_object
from kesar.training.config import parse_reference_config
from kesar.training.recipes import Recipe, adaptation_settings
from kesar.types import PseudoStage


def run_quality_checks() -> dict[str, object]:
    """Run the checkout's correctness checks before an expensive smoke run."""
    repository = repository_root()
    revision = repository_revision()
    checks = (
        ("ruff", ("check", ".")),
        ("pytest", ("-q",)),
        ("mypy", ("src/kesar", "scripts", "tools")),
    )
    results: dict[str, object] = {}
    for module, options in checks:
        command = [sys.executable, "-m", module, *options]
        result = subprocess.run(
            command,
            cwd=repository,
            env={**os.environ, "PYTHONPATH": str(repository / "src")},
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode:
            raise RuntimeError(
                f"Quality check failed: command={command!r}, status={result.returncode}, "
                f"stdout={result.stdout!r}, stderr={result.stderr!r}"
            )
        results[module] = result.stdout
    return {**results, "passed": True, "source_sha256": source_digest(), "git_revision": revision}


def require_current_checks(gate: dict[str, object]) -> None:
    correctness = object_mapping(gate.get("correctness_checks", {}), "smoke checks")
    digest = source_digest()
    if (
        gate.get("passed") is not True
        or gate.get("source_sha256") != digest
        or correctness.get("passed") is not True
        or correctness.get("source_sha256") != digest
    ):
        raise ValueError("Formal training requires passing smoke checks for the current source")


def require_smoke(path: Path, task: Path, recipe: Recipe) -> dict[str, object]:
    gate = read_object(path)
    require_current_checks(gate)
    identity = object_mapping(gate.get("run_identity"), "smoke identity")
    if gate.get("recipe") != recipe.value or identity.get("task") != str(task.resolve()):
        raise ValueError("Formal training requires a passing smoke report for this recipe and task")
    return identity


def require_training_smoke(path: Path, expected: dict[str, object]) -> None:
    task = Path(text_value(expected["task"], "training task"))
    recipe = Recipe(text_value(expected["recipe"], "training recipe"))
    smoke = require_smoke(path, task, recipe)
    if read_object(path.parent / "run.json").get("identity") != smoke:
        raise ValueError(f"Smoke report and run identity differ: {path}")
    require_matching_smoke(smoke, expected)


def require_matching_smoke(smoke: dict[str, object], expected: dict[str, object]) -> None:
    """Allow shorter runs and smaller batches while preserving the trained mechanism."""
    for key, value in expected.items():
        if key == "validate_every":
            if type(smoke.get(key)) is not int or cast(int, smoke[key]) < 1:
                raise ValueError("Smoke report requires a positive validation cadence")
            continue
        if key != "config" and (key not in smoke or smoke[key] != value):
            raise ValueError(f"Formal training differs from smoke at {key}")
    recorded = object_mapping(smoke.get("config"), "smoke config")
    candidate = parse_reference_config(recorded)
    if recorded != asdict(candidate):
        raise ValueError("The smoke report must include the complete resolved configuration")
    config = parse_reference_config(object_mapping(expected["config"], "formal config"))
    if any(value is not None for value in asdict(config.page_limits).values()):
        raise ValueError("Formal training must use all prepared training and validation pages")
    active = object_mapping(expected["active_stages"], "active stages")
    settings = ["task", "seed", "precision", "initialization"]
    if active.keys() & {"segmentation", "structure", "joint_segmentation"}:
        settings.append("patch_size")
    if "joint_segmentation" in active:
        settings.append("joint_rounds")
    formal = asdict(config)
    for name in settings:
        if recorded[name] != formal[name]:
            raise ValueError(f"Formal training differs from smoke at {name}")
    source_only = set(active) == {"recognition"}
    for name, resolved in active.items():
        settings_record = object_mapping(resolved, name)
        if "teacher" in settings_record:
            teacher = object_mapping(settings_record["teacher"], "expected teacher")
            mechanism = cast(PseudoStage, text_value(teacher["stage"], "teacher stage"))
            if adaptation_settings(mechanism, candidate) != settings_record:
                raise ValueError(
                    f"Smoke configuration and effective teacher or loss differ at {name}"
                )
        stage = candidate.stages[name]
        values = asdict(stage)
        target = config.stages[name]
        if stage.source_batch * target.global_batch != target.source_batch * stage.global_batch:
            raise ValueError(f"Formal training differs from smoke at {name}.source_batch ratio")
        for key, value in asdict(target).items():
            if key == "epochs" or (not source_only and key in ("global_batch", "source_batch")):
                if values[key] <= value:
                    continue
            if values[key] != value:
                raise ValueError(f"Formal training differs from smoke at {name}.{key}")


def announce_plan(identity: dict[str, object]) -> None:
    """Show the effective stages before loading any model."""
    active = object_mapping(identity["active_stages"], "active stages")
    config = object_mapping(identity["config"], "training config")
    stages = {
        name: {"training": config[name], **object_mapping(settings, name)}
        for name, settings in active.items()
    }
    teachers = [
        object_mapping(stage["teacher"], "teacher")
        for stage in stages.values()
        if "teacher" in stage
    ]
    mechanisms = {teacher["stage"] for teacher in teachers}
    inactive: list[str] = []
    if "abm" not in mechanisms:
        inactive.extend(("abm_objective", "abm_line_assignment"))
    if not mechanisms.intersection({"ske", "ske_refresh", "osr"}):
        inactive.append("ske_procedure")
    if "osr" not in mechanisms:
        inactive.append("osr_scope")
    if not mechanisms.intersection({"direct", "abm"}):
        inactive.append("recognition_logit_adjustment")
    print(
        json.dumps(
            {
                "event": "training_plan",
                "stages": stages,
                "checkpoint_policy": identity.get("checkpoint_policy"),
                **(
                    {"joint_rounds": config["joint_rounds"]}
                    if "joint_segmentation" in active
                    else {}
                ),
                "page_limits": config["page_limits"],
                "device_type": identity["device_type"],
                "unused": inactive,
            }
        ),
        flush=True,
    )
