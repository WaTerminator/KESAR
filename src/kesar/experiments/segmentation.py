"""Run the two-task B1 segmentation study with validation gates."""

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from kesar.artifacts.provenance import repository_root, source_digest
from kesar.artifacts.serialization import file_hash, write_json
from kesar.experiments.execution import Execution, benchmark_config, record_event, run_distributed
from kesar.inference.config import read_profile
from kesar.training.config import read_reference_config
from kesar.training.segmentation import run_identity


@dataclass(frozen=True)
class Study:
    repository: Path
    data: Path
    output: Path
    devices: tuple[int, ...]


def identity(study: Study) -> dict[str, object]:
    paths = [
        Path(__file__),
        study.repository / "src/kesar/training/segmentation.py",
        study.repository / "src/kesar/cli/segmentation.py",
    ]
    paths += [
        benchmark_config(study.repository, task, phase)
        for phase in ("smoke", "train")
        for task in ("mth", "gbachd")
    ]
    paths += [study.repository / "configs/inference" / f"{task}.json" for task in ("mth", "gbachd")]
    return {
        "scope": "B1 segmentation T1/T3 only",
        "source_sha256": source_digest(),
        "devices": study.devices,
        "data": str(study.data),
        "files": {str(path): file_hash(path) for path in paths},
    }


def event(study: Study, value: dict[str, object]) -> None:
    record_event(study.output, value)


def launch(study: Study, arguments: list[str], log: Path) -> None:
    if json.loads((study.output / "study.json").read_text()) != json.loads(
        json.dumps(identity(study))
    ):
        raise RuntimeError("Segmentation study source, entrypoint or configuration changed")
    run_distributed(
        Execution(study.repository, study.output, study.devices),
        "kesar.cli.segmentation",
        arguments,
        log,
    )


def execute(study: Study, task: str, phase: str) -> dict[str, object]:
    output = study.output / phase / task / "B1"
    config_path = benchmark_config(study.repository, task, phase)
    profile = study.repository / "configs/inference" / f"{task}.json"
    config = read_reference_config(config_path)
    expected = run_identity(
        study.data / task, config, len(study.devices), decode=read_profile(profile, task).decode
    )
    if not (output / "verification.json").exists():
        arguments = [
            phase,
            "--task",
            str(study.data / task),
            "--config",
            str(config_path),
            "--profile",
            str(profile),
            "--output",
            str(output),
        ]
        if phase == "train":
            arguments += [
                "--verified-smoke",
                str(study.output / "smoke" / task / "B1/verification.json"),
            ]
        launch(study, arguments, study.output / f"{phase}-{task}-B1.log")
    report = json.loads((output / "verification.json").read_text())
    if (
        report["passed"] is not True
        or report["run_identity"] != expected
        or report["execution"]["stop_after_epoch"] != config.structure.epochs
        or json.loads((output / "run.json").read_text())["identity"] != expected
    ):
        raise ValueError(f"Segmentation run did not pass with this exact identity: {output}")
    delivery = output / "delivery/verification.json"
    if not delivery.exists():
        launch(
            study,
            ["evaluate", "--run", str(output), "--output", str(delivery.parent)],
            study.output / f"{phase}-{task}-B1-delivery.log",
        )
    verified = json.loads(delivery.read_text())
    if (
        verified["passed"] is not True
        or verified["run_verification_sha256"] != file_hash(output / "verification.json")
        or verified["source_sha256"] != source_digest()
        or verified["entrypoint_sha256"] != expected["entrypoint_sha256"]
    ):
        raise ValueError(f"Independent segmentation delivery is stale or failed: {output}")
    event(
        study,
        {"event": "verified", "task": task, "phase": phase, "validation": report["validation"]},
    )
    return {
        "task": task,
        "phase": phase,
        "run": str(output),
        "verification_sha256": file_hash(output / "verification.json"),
        "validation": report["validation"],
        "paper_reference_f1": report["paper_reference_f1"],
        "comparison_scope": report["comparison_scope"],
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--devices", type=int, nargs="+", required=True)
    args = parser.parse_args(argv)
    devices = tuple(args.devices)
    if not devices or len(devices) != len(set(devices)) or min(devices) < 0:
        raise ValueError("Devices must be unique nonnegative GPU indices")
    study = Study(repository_root(), args.data_root.resolve(), args.output.resolve(), devices)
    study.output.mkdir(parents=True, exist_ok=True)
    identity_path = study.output / "study.json"
    if identity_path.exists():
        if json.loads(identity_path.read_text()) != json.loads(json.dumps(identity(study))):
            raise ValueError("Existing segmentation study has different inputs")
    else:
        write_json(identity_path, identity(study))
    checks = [execute(study, task, "smoke") for task in ("mth", "gbachd")]
    write_json(
        study.output / "validation.json",
        {
            "passed": True,
            "scope": "B1 segmentation only",
            "source_sha256": source_digest(),
            "results": checks,
        },
    )
    results: list[dict[str, object]] = []
    for task in ("mth", "gbachd"):
        results.append(execute(study, task, "train"))
        write_json(
            study.output / "comparison.json",
            {
                "scope": "B1 segmentation only, validation set, single seed",
                "results": results,
                "recognition_and_joint_training_started": False,
            },
        )
    event(
        study,
        {
            "event": "segmentation_complete",
            "next_step": "Review segmentation quality before any recognition or joint optimization.",
        },
    )


if __name__ == "__main__":
    main()
