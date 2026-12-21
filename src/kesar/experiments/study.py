"""Execute B0-B3 studies with verified reuse of common training stages."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import cast

from kesar.artifacts.joint import joint_stage_paths, recorded_rounds
from kesar.artifacts.provenance import repository_revision, repository_root, source_digest
from kesar.artifacts.serialization import file_hash, object_mapping, text_value
from kesar.training.config import read_reference_config
from kesar.training.pipeline import reference_identity
from kesar.training.recipes import Recipe, recipe_plan
from kesar.training.validation import require_smoke


@dataclass(frozen=True)
class TaskStudy:
    task: Path
    smoke_config: Path
    formal_config: Path
    baseline_smoke: Path


@dataclass(frozen=True)
class Study:
    repository: Path
    output: Path
    devices: tuple[int, ...]
    tasks: tuple[TaskStudy, ...]
    source_sha256: str


def event(study: Study, value: dict[str, object]) -> None:
    record = {"at": datetime.now(timezone.utc).isoformat(), **value}
    with (study.output / "events.jsonl").open("a") as stream:
        stream.write(json.dumps(record) + "\n")
    print(json.dumps(record), flush=True)


def study_identity(study: Study) -> dict[str, object]:
    return {
        "source_sha256": source_digest(),
        "script_sha256": file_hash(Path(__file__)),
        "delivery_script_sha256": file_hash(
            study.repository / "tools/validation/verify_reference_delivery.py"
        ),
        "devices": list(study.devices),
        "tasks": [
            {
                "task": str(task.task),
                "smoke_config_sha256": file_hash(task.smoke_config),
                "formal_config_sha256": file_hash(task.formal_config),
                "baseline_smoke": str(task.baseline_smoke),
            }
            for task in study.tasks
        ],
    }


def expected_identity(
    task: Path, config: Path, recipe: Recipe, world_size: int
) -> dict[str, object]:
    return reference_identity(task, read_reference_config(config), recipe, world_size)


def require_completed(run: Path, expected: dict[str, object]) -> dict[str, object]:
    report = object_mapping(json.loads((run / "verification.json").read_text()), str(run))
    recorded = json.loads((run / "run.json").read_text())["identity"]
    if (
        report.get("passed") is not True
        or report.get("run_identity") != expected
        or recorded != expected
    ):
        raise ValueError(f"Completed run does not match the requested reference study: {run}")
    return report


PREFIX_STAGES = (
    ("T1_segmentation", "segmentation"),
    ("T2_recognition", "recognition"),
    ("T3_structure", "structure"),
    ("T4_abm", "abductive_recognition"),
)


def shared_prefix_length(parent: Recipe, child: Recipe) -> int:
    """Share only stages before the first differing mechanism."""
    left, right = recipe_plan(parent), recipe_plan(child)
    if left.structure_stage != right.structure_stage:
        return 2
    if left.recognition_stage != right.recognition_stage:
        return 3
    return 4


def import_prefix(
    parent: Path, destination: Path, expected: dict[str, object], stage_count: int
) -> None:
    """Import actual completed stages and their supervision, without a report."""
    if not 2 <= stage_count <= len(PREFIX_STAGES):
        raise ValueError("A shared reference prefix must end at T2, T3 or T4")
    parent_run = object_mapping(json.loads((parent / "run.json").read_text()), str(parent))
    parent_identity = object_mapping(parent_run["identity"], "parent identity")
    require_completed(parent, parent_identity)
    parent_recipe = Recipe(text_value(parent_identity["recipe"], "parent recipe"))
    child_recipe = Recipe(text_value(expected["recipe"], "child recipe"))
    if stage_count > shared_prefix_length(parent_recipe, child_recipe):
        raise ValueError(
            f"Prefix includes a different ablation mechanism: {parent_recipe} -> {child_recipe}"
        )
    for key in (
        "schema",
        "stage_schema",
        "checkpoint_policy",
        "decode",
        "task",
        "source_sha256",
        "data_files",
        "preparation_sha256",
        "world_size",
        "device_type",
    ):
        if key not in parent_identity or parent_identity[key] != expected[key]:
            raise ValueError(f"Pretraining prefix differs in {key}: {parent}")
    parent_config = object_mapping(parent_identity["config"], "parent config")
    child_config = object_mapping(expected["config"], "child config")
    stages = PREFIX_STAGES[:stage_count]
    parent_stages = object_mapping(parent_identity["active_stages"], "parent stages")
    child_stages = object_mapping(expected["active_stages"], "child stages")
    for _, name in stages:
        if parent_stages[name] != child_stages[name]:
            raise ValueError(f"Pretraining prefix teacher or loss differs in {name}: {parent}")
    for key in (
        "task",
        "seed",
        "page_limits",
        "patch_size",
        "precision",
        "initialization",
        *(key for _, key in stages),
    ):
        if parent_config[key] != child_config[key]:
            raise ValueError(f"Pretraining prefix configuration differs in {key}: {parent}")
    if destination.exists():
        if json.loads((destination / "run.json").read_text())["identity"] != expected:
            raise ValueError(f"Existing destination belongs to a different run: {destination}")
        imported = object_mapping(
            json.loads((destination / "pretrained.json").read_text()), "imported prefix"
        )
        if (
            imported["directory"] != str(parent.resolve())
            or imported["verification_sha256"] != file_hash(parent / "verification.json")
            or imported["stages"] != [name for name, _ in stages]
        ):
            raise ValueError(f"Imported prefix parent or verification changed: {destination}")
        files_recorded = object_mapping(imported["files"], "imported files")
        for name, digest in files_recorded.items():
            relative = Path(name)
            if (
                relative.is_absolute()
                or ".." in relative.parts
                or file_hash(destination / relative) != digest
            ):
                raise ValueError(f"Imported prefix file differs: {destination / relative}")
        return
    files: set[Path] = set()
    for stage, config_key in stages:
        progress = json.loads((parent / stage / "progress.json").read_text())
        metadata = json.loads((parent / stage / "artifact.json").read_text())
        completed = len(progress["history"])
        if (
            completed != metadata["completed_epochs"]
            or completed != progress["config"]["epochs"]
            or progress["config"] != child_config[config_key]
            or metadata["identity"] != progress["identity"]
        ):
            raise ValueError(f"Prefix stage is incomplete: {parent / stage}")
        best = text_value(metadata["best_checkpoint"], "best checkpoint")
        if Path(best).name != best:
            raise ValueError("Prefix checkpoint must be inside its stage directory")
        files.update(
            Path(stage) / name
            for name in ("progress.json", "artifact.json", f"epoch-{completed:04d}.pt", best)
        )
        if stage in ("T3_structure", "T4_abm"):
            for epoch in range(1, completed + 1):
                relative = Path("pseudo") / stage[:2] / f"epoch-{epoch:04d}"
                snapshot = json.loads((parent / relative / "artifact.json").read_text())
                if snapshot["records_sha256"] != file_hash(parent / relative / "records.jsonl"):
                    raise ValueError(
                        f"Prefix supervision differs from its committed snapshot: {parent / relative}"
                    )
                files.update(relative / name for name in ("artifact.json", "records.jsonl"))
                if stage == "T4_abm":
                    files.update(
                        Path("cache/T4") / f"epoch-{epoch:04d}" / name
                        for name in ("artifact.json", "crops.npy", "labels.npy")
                    )
    for cache in ("source_train", "source_val"):
        files.update(
            Path("cache") / cache / name for name in ("artifact.json", "crops.npy", "labels.npy")
        )
    manifest = {str(path): file_hash(parent / path) for path in sorted(files)}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=destination.name + ".importing-", dir=destination.parent
    ) as directory:
        temporary = Path(directory)
        for relative in sorted(files):
            source, target = parent / relative, temporary / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.suffix in (".pt", ".npy"):
                os.link(source, target)
            else:
                shutil.copy2(source, target)
        shutil.copy2(parent / "vocabulary.json", temporary / "vocabulary.json")
        provenance = {
            "directory": str(parent.resolve()),
            "run_sha256": file_hash(parent / "run.json"),
            "verification_sha256": file_hash(parent / "verification.json"),
            "stages": [name for name, _ in stages],
            "files": manifest,
        }
        (temporary / "pretrained.json").write_text(json.dumps(provenance, indent=2) + "\n")
        revision = repository_revision()
        (temporary / "run.json").write_text(
            json.dumps(
                {
                    "identity": expected,
                    "git_revision": revision,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "pretrained": provenance,
                },
                indent=2,
            )
            + "\n"
        )
        temporary.rename(destination)


def execute(study: Study, task: TaskStudy, phase: str, recipe: Recipe, parent: Path | None) -> Path:
    if json.loads((study.output / "study.json").read_text()) != study_identity(study):
        raise RuntimeError(
            "Reference source, script or configuration changed while the study was running"
        )
    config = task.smoke_config if phase == "smoke" else task.formal_config
    destination = study.output / phase / task.task.name / recipe.value
    expected = expected_identity(task.task, config, recipe, len(study.devices))
    if (destination / "verification.json").exists():
        require_completed(destination, expected)
        event(
            study,
            {
                "event": "already_complete",
                "phase": phase,
                "task": task.task.name,
                "recipe": recipe.value,
            },
        )
        return destination
    if parent is not None:
        # Smoke controls still execute every weak stage independently.
        count = shared_prefix_length(Recipe.B3, recipe) if phase == "train" else 2
        import_prefix(parent, destination, expected, count)
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc_per_node={len(study.devices)}",
        "--module",
        "--",
        "kesar",
        "ocr",
        f"{'smoke' if phase == 'smoke' else 'train'}",
        "--task",
        str(task.task),
        "--config",
        str(config),
        "--recipe",
        recipe.value,
        "--output",
        str(destination),
    ]
    if phase == "train":
        smoke = study.output / "smoke" / task.task.name / recipe.value
        command.extend(("--verified-smoke", str(smoke / "verification.json")))
    launch(
        study,
        command,
        study.output / f"{phase}-{task.task.name}-{recipe.value}.log",
        {"phase": phase, "task": task.task.name, "recipe": recipe.value},
    )
    require_completed(destination, expected)
    return destination


def launch(study: Study, command: list[str], log: Path, details: dict[str, object]) -> None:
    if json.loads((study.output / "study.json").read_text()) != study_identity(study):
        raise RuntimeError("Reference study inputs changed before launching a subprocess")
    environment = {
        **os.environ,
        "PYTHONPATH": str(study.repository / "src"),
        "CUDA_VISIBLE_DEVICES": ",".join(str(device) for device in study.devices),
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "1",
    }
    with log.open("a") as stream:
        process = subprocess.Popen(
            command, cwd=study.repository, env=environment, stdout=stream, stderr=subprocess.STDOUT
        )
        event(
            study,
            {
                "event": "started",
                **details,
                "pid": process.pid,
                "command": command,
                "log": str(log),
            },
        )
        status = process.wait()
    event(study, {"event": "finished", **details, "returncode": status})
    if status:
        raise RuntimeError(
            f"Reference subprocess exited {status}; inspect {log}; command={command!r}"
        )


def complete_baselines(study: Study) -> None:
    for task in study.tasks:
        expected = expected_identity(task.task, task.smoke_config, Recipe.B3, len(study.devices))
        if not (task.baseline_smoke / "verification.json").exists():
            command = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                f"--nproc_per_node={len(study.devices)}",
                "--module",
                "--",
                "kesar",
                "ocr",
                "smoke",
                "--task",
                str(task.task),
                "--config",
                str(task.smoke_config),
                "--recipe",
                "B3",
                "--output",
                str(task.baseline_smoke),
            ]
            launch(
                study,
                command,
                study.output / f"baseline-{task.task.name}.log",
                {"phase": "baseline", "task": task.task.name, "recipe": "B3"},
            )
        require_completed(task.baseline_smoke, expected)
        require_smoke(task.baseline_smoke / "verification.json", task.task, Recipe.B3)


def stage_statistics(run: Path) -> dict[str, object]:
    stages: dict[str, object] = {}
    identity = object_mapping(json.loads((run / "run.json").read_text())["identity"], "run")
    inherited_stages = (
        json.loads((run / "pretrained.json").read_text())["stages"]
        if (run / "pretrained.json").exists()
        else []
    )
    for stage in (
        "T1_segmentation",
        "T2_recognition",
        "T3_structure",
        "T4_abm",
        *joint_stage_paths(recorded_rounds(identity)),
    ):
        progress = object_mapping(json.loads((run / stage / "progress.json").read_text()), stage)
        history = [object_mapping(item, stage) for item in cast(list[object], progress["history"])]
        inherited = stage in inherited_stages
        stages[stage] = {
            "epochs": len(history),
            "updates": history[-1]["steps"],
            "inherited": inherited,
            "source_draws": sum(cast(int, row["source_draws"]) for row in history),
            "target_draws": sum(cast(int, row["target_draws"]) for row in history),
            "padded_samples": sum(cast(int, row["padded_samples"]) for row in history),
        }
    return stages


def verify_delivery(study: Study, run: Path) -> None:
    report_path = run / "delivery/verification.json"
    if not report_path.exists():
        environment = {
            **os.environ,
            "PYTHONPATH": str(study.repository / "src"),
            "CUDA_VISIBLE_DEVICES": ",".join(str(device) for device in study.devices),
        }
        command = [
            sys.executable,
            str(study.repository / "tools/validation/verify_reference_delivery.py"),
            "--run",
            str(run),
            "--output",
            str(run / "delivery"),
            "--device",
            "cuda:0",
        ]
        with (run / "delivery.log").open("a") as log:
            subprocess.run(
                command,
                cwd=study.repository,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    report = object_mapping(json.loads(report_path.read_text()), "delivery verification")
    if (
        report.get("passed") is not True
        or report.get("source_sha256") != study.source_sha256
        or report.get("run_verification_sha256") != file_hash(run / "verification.json")
    ):
        raise ValueError(
            f"Independent inference/evaluation has not passed for this exact run: {run}"
        )
    event(study, {"event": "independent_inference_exact", "run": str(run)})


def validate(study: Study) -> None:
    for task in study.tasks:
        require_smoke(task.baseline_smoke / "verification.json", task.task, Recipe.B3)
        require_completed(
            task.baseline_smoke,
            expected_identity(task.task, task.smoke_config, Recipe.B3, len(study.devices)),
        )
        verify_delivery(study, task.baseline_smoke)
        replay = execute(study, task, "smoke", Recipe.B3, task.baseline_smoke)
        if (replay / "validation_predictions.jsonl").read_bytes() != (
            task.baseline_smoke / "validation_predictions.jsonl"
        ).read_bytes():
            raise RuntimeError(f"B3 prefix replay changed predictions: {replay}")
        event(study, {"event": "prefix_replay_exact", "task": task.task.name})
        verify_delivery(study, replay)
        for recipe in (Recipe.B2, Recipe.B1, Recipe.B0):
            result = execute(study, task, "smoke", recipe, task.baseline_smoke)
            verify_delivery(study, result)
    (study.output / "validation.json").write_text(
        json.dumps(
            {
                "passed": True,
                "source_sha256": study.source_sha256,
                "recipes": [recipe.value for recipe in Recipe],
                "tasks": [str(task.task) for task in study.tasks],
                "world_size": len(study.devices),
            },
            indent=2,
        )
        + "\n"
    )


def train(study: Study) -> None:
    verified = json.loads((study.output / "validation.json").read_text())
    if (
        verified.get("passed") is not True
        or verified.get("source_sha256") != study.source_sha256
        or verified.get("world_size") != len(study.devices)
    ):
        raise ValueError("The reference study must pass validation before formal training")
    completed: list[dict[str, object]] = []
    for recipe in (Recipe.B3, Recipe.B2, Recipe.B1, Recipe.B0):
        for task in study.tasks:
            smoke = study.output / "smoke" / task.task.name / recipe.value
            require_smoke(smoke / "verification.json", task.task, recipe)
            require_completed(
                smoke, expected_identity(task.task, task.smoke_config, recipe, len(study.devices))
            )
            verify_delivery(study, smoke)
            parent = study.output / "train" / task.task.name / "B3" if recipe != Recipe.B3 else None
            result = execute(study, task, "train", recipe, parent)
            report = require_completed(
                result, expected_identity(task.task, task.formal_config, recipe, len(study.devices))
            )
            completed.append(
                {
                    "task": task.task.name,
                    "recipe": recipe.value,
                    "run": str(result),
                    "verification_sha256": file_hash(result / "verification.json"),
                    "validation": report["validation"],
                    "stages": stage_statistics(result),
                    "active_stages": object_mapping(report["run_identity"], "identity")[
                        "active_stages"
                    ],
                }
            )
            temporary = study.output / "comparison.json.writing"
            temporary.write_text(
                json.dumps(
                    {
                        "source_sha256": study.source_sha256,
                        "seed": read_reference_config(task.formal_config).seed,
                        "results": completed,
                        "scope": "Single-seed validation systems. Check teacher, grouping and loss settings before comparing mechanisms.",
                    },
                    indent=2,
                )
                + "\n"
            )
            temporary.replace(study.output / "comparison.json")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("check", "validate", "train", "complete"))
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--mth-smoke", type=Path, required=True)
    parser.add_argument("--gbachd-smoke", type=Path, required=True)
    parser.add_argument("--mth-smoke-config", type=Path)
    parser.add_argument("--gbachd-smoke-config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--devices", type=int, nargs="+", required=True)
    args = parser.parse_args(argv)
    devices = tuple(cast(list[int], args.devices))
    if not devices or len(set(devices)) != len(devices) or min(devices) < 0:
        raise ValueError("GPU device indices must be nonnegative and unique")
    repository = repository_root()
    selections = (
        ("mth", args.mth_smoke, args.mth_smoke_config),
        ("gbachd", args.gbachd_smoke, args.gbachd_smoke_config),
    )
    tasks = tuple(
        TaskStudy(
            (args.data_root / name).resolve(),
            (
                smoke_config
                if smoke_config is not None
                else repository / f"configs/{name}-smoke.json"
            ).resolve(),
            repository / f"configs/{name}.json",
            baseline.resolve(),
        )
        for name, baseline, smoke_config in selections
    )
    study = Study(repository, args.output.resolve(), devices, tasks, source_digest())
    study.output.mkdir(parents=True, exist_ok=True)
    identity = study_identity(study)
    identity_path = study.output / "study.json"
    if identity_path.exists():
        if json.loads(identity_path.read_text()) != identity:
            raise ValueError("Study script, source, task, devices or configuration changed")
    else:
        identity_path.write_text(json.dumps(identity, indent=2) + "\n")
    if args.phase in ("check", "complete"):
        complete_baselines(study)
        validate(study)
        if args.phase == "complete":
            train(study)
    elif args.phase == "validate":
        validate(study)
    else:
        train(study)


if __name__ == "__main__":
    main()
