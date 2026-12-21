"""Verify reuse, smoke-test both tasks, then train MTH and GBACHD recognition."""

import argparse
import fcntl
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from kesar.artifacts.provenance import repository_root, source_digest
from kesar.artifacts.serialization import file_hash, write_json
from kesar.artifacts.weights import (
    inspect_recognition_source,
    inspect_segmentation_source,
    read_object,
)
from kesar.diagnostics.reuse import require_reuse
from kesar.experiments.execution import (
    Execution,
    GPUAccess,
    benchmark_config,
    record_event,
    run_distributed,
)
from kesar.inference.config import read_profile
from kesar.training.config import read_reference_config
from kesar.training.recipes import Recipe, adaptation_settings, recipe_plan
from kesar.training.recognition import run_identity
from kesar.training.validation import require_smoke


@dataclass(frozen=True)
class Study:
    execution: Execution
    data: Path
    segmentation: Path
    baselines: tuple[Path, Path]
    recipe: Recipe
    recognition: Path | None


def study_identity(study: Study) -> dict[str, object]:
    paths: list[Path] = []
    for task, baseline in zip(("mth", "gbachd"), study.baselines):
        parent = study.segmentation / "train" / task / "B1"
        paths.extend(
            parent / name
            for name in (
                "run.json",
                "verification.json",
                "delivery/verification.json",
                "T1_segmentation/artifact.json",
                "T3_structure/artifact.json",
            )
        )
        paths.extend((baseline / "report.json", baseline / "predictions.jsonl"))
        paths.extend(
            benchmark_config(study.execution.repository, task, phase)
            for phase in ("smoke", "train")
        )
        paths.append(study.execution.repository / "configs/inference" / f"{task}.json")
        if study.recognition is not None:
            recognition = study.recognition / "train" / task / "B1"
            paths.extend(
                recognition / name
                for name in (
                    "run.json",
                    "verification.json",
                    "delivery/verification.json",
                    "T2_recognition/artifact.json",
                    "T2_recognition/progress.json",
                )
            )
    return {
        "workflow": "recognition",
        "recipe": study.recipe.value,
        "adaptation": {
            task: adaptation_settings(
                recipe_plan(study.recipe).recognition_stage,
                read_reference_config(benchmark_config(study.execution.repository, task, "train")),
            )
            for task in ("mth", "gbachd")
        },
        "scope": (
            "B2 T4 ABM with immutable T1/T2/T3 source weights"
            if study.recipe == Recipe.B2
            else "B1 T2/T4 with immutable T1/T3 weights"
        ),
        "source_sha256": source_digest(),
        "devices": list(study.execution.devices),
        "gpu_access": study.execution.gpu_access.value,
        "data": str(study.data),
        "segmentation": str(study.segmentation),
        "recognition": str(study.recognition) if study.recognition is not None else None,
        "baselines": [str(path) for path in study.baselines],
        "files": {str(path): file_hash(path) for path in paths},
    }


def launch(study: Study, arguments: list[str], log: Path) -> None:
    if read_object(study.execution.output / "study.json") != study_identity(study):
        raise ValueError("Recognition study source, configuration or parent evidence changed")
    run_distributed(study.execution, "kesar.cli.recognition", arguments, log)


def verify_parent(study: Study, task: str, baseline: Path) -> None:
    parent = study.segmentation / "train" / task / "B1"
    profile = study.execution.repository / "configs/inference" / f"{task}.json"
    output = study.execution.output / "reuse" / task
    if not (output / "verification.json").exists():
        launch(
            study,
            [
                "verify",
                "--task",
                str(study.data / task),
                "--segmentation-run",
                str(parent),
                "--profile",
                str(profile),
                "--baseline",
                str(baseline),
                "--output",
                str(output),
            ],
            study.execution.output / f"reuse-{task}.log",
        )
    source = inspect_segmentation_source(parent, study.data / task)
    require_reuse(
        output / "verification.json",
        study.data / task,
        source,
        read_profile(profile, task).decode,
        len(study.execution.devices),
    )
    record_event(study.execution.output, {"event": "reuse_verified", "task": task})


def execute(study: Study, task: str, phase: str) -> dict[str, object]:
    root = study.execution.output
    output = root / phase / task / study.recipe.value
    parent = study.segmentation / "train" / task / "B1"
    profile = study.execution.repository / "configs/inference" / f"{task}.json"
    config_path = benchmark_config(study.execution.repository, task, phase)
    source = inspect_segmentation_source(parent, study.data / task)
    pretrained = (
        inspect_recognition_source(study.recognition / "train" / task / "B1", study.data / task)
        if study.recognition is not None
        else None
    )
    expected = run_identity(
        study.data / task,
        read_reference_config(config_path),
        source,
        read_profile(profile, task).decode,
        len(study.execution.devices),
        study.recipe,
        pretrained,
    )
    if not (output / "verification.json").exists():
        arguments = [
            phase,
            "--task",
            str(study.data / task),
            "--segmentation-run",
            str(parent),
            "--profile",
            str(profile),
            "--config",
            str(config_path),
            "--output",
            str(output),
            "--verified-reuse",
            str(root / "reuse" / task / "verification.json"),
            "--recipe",
            study.recipe.value,
        ]
        if pretrained is not None:
            arguments += ["--recognition-run", pretrained.directory]
        if phase == "train":
            arguments += [
                "--verified-smoke",
                str(root / "smoke" / task / study.recipe.value / "verification.json"),
            ]
        launch(study, arguments, root / f"{phase}-{task}-{study.recipe.value}.log")
    report = read_object(output / "verification.json")
    if (
        report.get("passed") is not True
        or report.get("run_identity") != expected
        or read_object(output / "run.json")["identity"] != expected
    ):
        raise ValueError(f"Recognition run did not pass with this exact identity: {output}")
    if phase == "smoke":
        require_smoke(output / "verification.json", study.data / task, study.recipe)
    delivery = output / "delivery/verification.json"
    if not delivery.exists():
        launch(
            study,
            [
                "evaluate",
                "--run",
                str(output),
                "--profile",
                str(profile),
                "--output",
                str(delivery.parent),
            ],
            root / f"{phase}-{task}-{study.recipe.value}-delivery.log",
        )
    verified = read_object(delivery)
    if (
        verified.get("passed") is not True
        or verified.get("source_sha256") != source_digest()
        or verified.get("run_verification_sha256") != file_hash(output / "verification.json")
    ):
        raise ValueError(f"Recognition delivery is stale or failed: {delivery}")
    record_event(
        root,
        {"event": "verified", "task": task, "phase": phase, "validation": report["validation"]},
    )
    return {
        "task": task,
        "phase": phase,
        "run": str(output),
        "active_stages": expected["active_stages"],
        "validation": report["validation"],
        "verification_sha256": file_hash(output / "verification.json"),
        "delivery_sha256": file_hash(delivery),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--segmentation-study", type=Path, required=True)
    parser.add_argument("--mth-baseline", type=Path, required=True)
    parser.add_argument("--gbachd-baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--recipe", type=Recipe, choices=(Recipe.B1, Recipe.B2), default=Recipe.B1)
    parser.add_argument("--recognition-study", type=Path, help="Completed B1 study providing T2")
    parser.add_argument("--devices", type=int, nargs="+", required=True)
    parser.add_argument(
        "--gpu-access", type=GPUAccess, choices=tuple(GPUAccess), default=GPUAccess.EXCLUSIVE
    )
    parser.add_argument("--phase", choices=("validate", "train", "complete"), default="complete")
    args = parser.parse_args(argv)
    devices = tuple(args.devices)
    if not devices or len(devices) != len(set(devices)) or min(devices) < 0:
        raise ValueError("Study devices must be unique nonnegative indices")
    if (args.recipe == Recipe.B2) != (args.recognition_study is not None):
        raise ValueError("B2 requires --recognition-study; B1 trains its own T2")
    study = Study(
        Execution(repository_root(), args.output.resolve(), devices, args.gpu_access),
        args.data_root.resolve(),
        args.segmentation_study.resolve(),
        (args.mth_baseline.resolve(), args.gbachd_baseline.resolve()),
        args.recipe,
        args.recognition_study.resolve() if args.recognition_study is not None else None,
    )
    root = study.execution.output
    root.mkdir(parents=True, exist_ok=True)
    with (root / "study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = root / "study.json"
        identity = study_identity(study)
        if path.exists():
            if read_object(path) != identity:
                raise ValueError(f"Existing recognition study has different inputs: {root}")
        else:
            write_json(path, identity)
        if args.phase != "train":
            for task, baseline in zip(("mth", "gbachd"), study.baselines):
                verify_parent(study, task, baseline)
            checks = [execute(study, task, "smoke") for task in ("mth", "gbachd")]
            write_json(
                root / "validation.json",
                {"passed": True, "source_sha256": source_digest(), "results": checks},
            )
            record_event(root, {"event": "recognition_validated"})
        else:
            gate = read_object(root / "validation.json")
            if gate.get("passed") is not True or gate.get("source_sha256") != source_digest():
                raise ValueError(
                    "Both recognition tasks must pass validation before formal training"
                )
        if args.phase == "validate":
            return
        results = []
        for task in ("mth", "gbachd"):
            results.append(execute(study, task, "train"))
            write_json(
                root / "comparison.json",
                {
                    "scope": (
                        f"{study.recipe.value} recognition, single-seed validation. "
                        "Different line assignments imply a system comparison."
                    ),
                    "results": results,
                },
            )
        record_event(
            root,
            {
                "event": "recognition_complete",
                "next_step": f"Review {study.recipe.value} recognition quality before joint optimization.",
            },
        )


if __name__ == "__main__":
    main()
