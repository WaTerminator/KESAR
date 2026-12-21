"""Regression checks for queue ownership, milestones and failure detection."""

import json
from pathlib import Path
from typing import Literal

import pytest

from kesar.experiments.watch import (
    Process,
    Target,
    decide_health,
    inspect,
    main,
    queue_processes,
    read_events,
    read_target,
)


def test_queue_health_classifies_failures_and_completion() -> None:
    assert decide_health((10,), (11,), False, "", 60, 1200, "started").state == "running"
    assert decide_health((), (), False, "", 60, 1200, "started").state == "failed"
    assert decide_health((), (11,), False, "", 60, 1200, "started").state == "failed"
    assert decide_health((10, 20), (11,), False, "", 60, 1200, "started").state == "failed"
    assert decide_health((10,), (11,), False, "", 1201, 1200, "started").state == "stalled"
    assert (
        decide_health((10,), (), False, "Validation failed", 0, 1200, "finished").state == "failed"
    )
    assert decide_health((), (), True, "", 5000, 1200, "segmentation_complete").state == "complete"
    assert (
        decide_health((), (), True, "Validation failed", 0, 1200, "segmentation_complete").state
        == "failed"
    )


def test_resource_wait_requires_a_live_supervisor_and_never_hides_a_failure() -> None:
    assert (
        decide_health((10,), (), False, "", 5000, 1200, "waiting_for_gpus", True).state == "waiting"
    )
    assert decide_health((), (), False, "", 5000, 1200, "waiting_for_gpus", True).state == "failed"
    assert (
        decide_health((10,), (), False, "Validation failed", 5000, 1200, "finished", True).state
        == "failed"
    )
    assert decide_health((10,), (11,), False, "", 5000, 1200, "started", True).state == "stalled"


def test_process_ownership_uses_exact_module_and_resolved_output(tmp_path: Path) -> None:
    target = Target(tmp_path / "runs/study")
    entries = (
        Process(
            1,
            ("python", "-m", "scripts.run_segmentation_study", "--output", "runs/study"),
            tmp_path,
        ),
        Process(
            2,
            (
                "python",
                "-m",
                "scripts.train_reference_segmentation",
                "train",
                "--output",
                str(target.study / "train/mth/B1"),
            ),
            tmp_path,
        ),
        Process(
            3,
            (
                "python",
                "-m",
                "scripts.train_reference_segmentation",
                "evaluate",
                "--run",
                "runs/study/train/gbachd/B1",
            ),
            tmp_path,
        ),
        Process(
            4,
            ("python", "-m", "scripts.run_segmentation_study", "--output", "runs/study-old"),
            tmp_path,
        ),
        Process(
            5,
            ("grep", "-F", "scripts.run_segmentation_study --output runs/study"),
            tmp_path,
        ),
    )
    assert queue_processes(target, entries) == ((1,), (2, 3))


def test_canonical_package_and_console_processes_are_owned(tmp_path: Path) -> None:
    target = Target(tmp_path / "runs/study")
    commands = (
        ("python", "-m", "kesar.experiments.segmentation"),
        ("python", "-m", "kesar", "study-segmentation"),
        ("/venv/bin/kesar", "study-segmentation"),
        ("python", "-m", "kesar.cli.segmentation", "train"),
        ("python", "-m", "kesar.cli", "segment", "train"),
        ("torchrun", "--module", "--", "kesar", "segment", "train"),
        ("/venv/bin/kesar", "segment", "train"),
    )
    entries = tuple(
        Process(index, (*command, "--output", "runs/study/train/mth/B1"), tmp_path)
        for index, command in enumerate(commands)
    )
    assert queue_processes(target, entries) == ((0, 1, 2), (3, 4, 5, 6))


def test_incomplete_log_append_is_not_a_false_failure(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    first = {"event": "started", "pid": 10}
    second = {"event": "finished", "returncode": 1}
    path.write_text(json.dumps(first) + "\n" + json.dumps(second)[:-4])
    assert read_events(path) == (first,)
    path.write_text(json.dumps(first) + "\n" + json.dumps(second) + "\n")
    assert read_events(path) == (first, second)


def test_completion_requires_both_tasks_and_delivery(tmp_path: Path) -> None:
    target = Target(tmp_path / "study")
    target.study.mkdir()
    (target.study / "events.jsonl").write_text('{"event": "segmentation_complete"}\n')
    assert inspect(target, 1200).state == "failed"
    for task in ("mth", "gbachd"):
        for suffix in ("verification.json", "delivery/verification.json"):
            path = target.study / "train" / task / "B1" / suffix
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('{"passed": true}')
    assert inspect(target, 1200).state == "complete"
    (target.study / "train/gbachd/B1/delivery/verification.json").write_text('{"passed": false}')
    assert inspect(target, 1200).state == "failed"


@pytest.mark.parametrize("recipe", ("B1", "B2"))
def test_recognition_monitor_owns_only_recognition_and_requires_both_deliveries(
    tmp_path: Path,
    recipe: Literal["B1", "B2"],
) -> None:
    target = Target(tmp_path / "study", "recognition", recipe)
    target.study.mkdir()
    commands = (
        ("python", "-m", "kesar.experiments.recognition"),
        ("python", "-m", "kesar.cli.recognition", "train"),
        ("python", "-m", "kesar", "recognize", "evaluate"),
        ("python", "-m", "kesar.cli.segmentation", "train"),
    )
    entries = tuple(
        Process(index, (*command, "--output", str(target.study / "train/mth" / recipe)), tmp_path)
        for index, command in enumerate(commands)
    )
    assert queue_processes(target, entries) == ((0,), (1, 2))
    (target.study / "events.jsonl").write_text('{"event": "recognition_complete"}\n')
    assert inspect(target, 1200).state == "failed"
    for task in ("mth", "gbachd"):
        for suffix in ("verification.json", "delivery/verification.json"):
            path = target.study / "train" / task / recipe / suffix
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('{"passed": true}')
    health = inspect(target, 1200)
    assert health.state == "complete"
    (target.study / "train/gbachd" / recipe / "delivery/verification.json").write_text(
        '{"passed": false}'
    )
    assert inspect(target, 1200).state == "failed"


def test_monitor_rejects_a_different_recipe_from_the_active_study(tmp_path: Path) -> None:
    study = tmp_path / "study"
    study.mkdir()
    (study / "study.json").write_text('{"recipe": "B2"}')
    target = tmp_path / "target.json"
    fields = {"repository": str(tmp_path), "study": str(study), "workflow": "recognition"}
    target.write_text(json.dumps(fields))
    with pytest.raises(ValueError, match="recipe differs"):
        read_target(target)
    target.write_text(json.dumps({**fields, "recipe": "B2"}))
    assert read_target(target).recipe == "B2"


def test_monitor_reports_failures_without_writes_or_subprocesses(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "target.json"
    target.write_text('{"study": null}')
    with pytest.raises(ValueError, match="study path"):
        read_target(target)
    target.write_text(json.dumps({"study": str(tmp_path / "absent")}))
    args = ["--directory", str(tmp_path)]
    before = target.read_bytes()
    main([*args, "--check"])
    assert json.loads(capsys.readouterr().out)["state"] == "failed"
    with pytest.raises(SystemExit) as stopped:
        main([*args, "--poll-seconds", "1"])
    assert stopped.value.code == 1
    assert json.loads(capsys.readouterr().out)["state"] == "failed"
    assert set(tmp_path.iterdir()) == {target} and before == target.read_bytes()
    with pytest.raises(SystemExit) as rejected:
        main([*args, "--restart", "unused"])
    assert rejected.value.code == 2
    (tmp_path / "STOP").touch()
    main(args)
    assert not capsys.readouterr().out
