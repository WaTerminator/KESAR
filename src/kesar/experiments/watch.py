"""Report the health of an existing Linux study without changing it."""

import argparse
import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, cast

from kesar.artifacts.serialization import object_mapping


@dataclass(frozen=True)
class Target:
    study: Path
    workflow: Literal["segmentation", "recognition"] = "segmentation"
    recipe: Literal["B1", "B2"] = "B1"


@dataclass(frozen=True)
class Process:
    pid: int
    arguments: tuple[str, ...]
    directory: Path


@dataclass(frozen=True)
class Health:
    state: Literal["running", "waiting", "failed", "stalled", "complete"]
    reason: str
    supervisors: tuple[int, ...]
    workers: tuple[int, ...]
    milestone_age_seconds: float
    last_event: str


def read_object(path: Path) -> dict[str, object]:
    return object_mapping(json.loads(path.read_text()), str(path))


def read_target(path: Path) -> Target:
    value = read_object(path)
    workflow = value.get("workflow", "segmentation")
    if workflow not in ("segmentation", "recognition"):
        raise ValueError(f"Unsupported monitored workflow: {workflow!r}: {path}")
    recipe = value.get("recipe", "B1")
    if recipe not in ("B1", "B2") or (workflow == "segmentation" and recipe != "B1"):
        raise ValueError(f"Unsupported monitored recipe: {workflow}/{recipe}: {path}")
    location = value.get("study")
    if not isinstance(location, str) or not location.strip():
        raise ValueError(f"Monitor target requires a study path: {path}")
    study = Path(location).resolve()
    if (study / "study.json").exists():
        recorded_recipe = read_object(study / "study.json").get("recipe", "B1")
        if recorded_recipe != recipe:
            raise ValueError(f"Monitor recipe differs from its study: {path}: {recipe}")
    return Target(
        study,
        cast(Literal["segmentation", "recognition"], workflow),
        cast(Literal["B1", "B2"], recipe),
    )


def processes() -> tuple[Process, ...]:
    result: list[Process] = []
    proc = Path("/proc")
    if not (proc / "self" / "cmdline").is_file():
        raise OSError("Study monitoring requires Linux with /proc mounted")
    for entry in proc.iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            arguments = tuple(
                part.decode(errors="replace")
                for part in (entry / "cmdline").read_bytes().split(b"\0")
                if part
            )
            directory = (entry / "cwd").resolve(strict=True)
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        result.append(Process(int(entry.name), arguments, directory))
    return tuple(result)


def queue_processes(
    target: Target, entries: tuple[Process, ...]
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    supervisors: list[int] = []
    workers: list[int] = []
    for entry in entries:
        args = entry.arguments
        groups = {
            args[index + 1]
            for index, argument in enumerate(args[:-1])
            if argument in {"kesar", "kesar.cli"}
        }
        if args and Path(args[0]).name == "kesar" and len(args) > 1:
            groups.add(args[1])
        supervisor_modules = {f"kesar.experiments.{target.workflow}"}
        worker_modules = {f"kesar.cli.{target.workflow}"}
        if target.workflow == "segmentation":
            supervisor_modules.add("scripts.run_segmentation_study")
            worker_modules.add("scripts.train_reference_segmentation")
        if supervisor_modules.intersection(args) or f"study-{target.workflow}" in groups:
            destination = supervisors
        elif (
            worker_modules.intersection(args)
            or ("segment" if target.workflow == "segmentation" else "recognize") in groups
        ):
            destination = workers
        else:
            continue
        for flag in ("--output", "--run"):
            if flag not in args:
                continue
            index = args.index(flag)
            if index + 1 == len(args):
                continue
            path = (entry.directory / args[index + 1]).resolve()
            if path == target.study or target.study in path.parents:
                destination.append(entry.pid)
                break
    return tuple(supervisors), tuple(workers)


def read_events(path: Path) -> tuple[dict[str, object], ...]:
    if not path.exists():
        return ()
    # The final append may still be in flight; only consume complete lines.
    text = path.read_text()
    lines = text.splitlines() if text.endswith("\n") else text.splitlines()[:-1]
    records: list[dict[str, object]] = []
    for line in lines:
        records.append(object_mapping(json.loads(line), f"event in {path}"))
    return tuple(records)


def decide_health(
    supervisors: tuple[int, ...],
    workers: tuple[int, ...],
    completed: bool,
    failure: str,
    age: float,
    stale_seconds: float,
    last_event: str,
    waiting: bool = False,
) -> Health:
    if failure:
        state, reason = "failed", failure
    elif completed:
        state, reason = "complete", "Both task runs and independent delivery passed"
    elif len(supervisors) != 1:
        state, reason = "failed", f"Expected one queue supervisor, found {len(supervisors)}"
    elif waiting and not workers:
        state, reason = "waiting", "Waiting for all requested GPUs to become available"
    elif age > stale_seconds:
        state, reason = "stalled", f"No epoch or queue milestone for {age:.0f} seconds"
    else:
        state, reason = "running", "Queue is active"
    return Health(
        cast(Literal["running", "waiting", "failed", "stalled", "complete"], state),
        reason,
        supervisors,
        workers,
        age,
        last_event,
    )


def inspect(target: Target, stale_seconds: float) -> Health:
    supervisors, workers = queue_processes(target, processes())
    events_path = target.study / "events.jsonl"
    events = read_events(events_path)
    latest = events[-1] if events else {}
    event_name = str(latest.get("event", "none"))
    failure = ""
    if event_name == "finished" and latest.get("returncode") != 0:
        failure = f"Queue child exited {latest.get('returncode')}: {latest.get('log')}"
    reports: list[bool] = []
    for task in ("mth", "gbachd"):
        for suffix in ("verification.json", "delivery/verification.json"):
            path = target.study / "train" / task / target.recipe / suffix
            passed = path.exists() and read_object(path).get("passed") is True
            reports.append(passed)
            if path.exists() and not passed:
                failure = f"{target.workflow.title()} verification did not pass: {path}"
    completed = event_name == f"{target.workflow}_complete" and all(reports)
    milestones = [
        path.stat().st_mtime for path in target.study.glob(f"*/*/{target.recipe}/*/progress.json")
    ]
    if events_path.exists():
        milestones.append(events_path.stat().st_mtime)
    age = time.time() - max(milestones) if milestones else float(stale_seconds + 1)
    marker = target.study / "gpu-wait.json"
    waiting = False
    try:
        reservation = read_object(marker)
        waiting = (
            reservation.get("state") == "waiting"
            and reservation.get("supervisor_pid") in supervisors
            and time.time() - marker.stat().st_mtime < 90
        )
    except FileNotFoundError:
        pass  # The launcher removes the marker once every device is available.
    return decide_health(
        supervisors, workers, completed, failure, age, stale_seconds, event_name, waiting
    )


def observe(target: Target, stale_seconds: float) -> Health:
    try:
        return inspect(target, stale_seconds)
    except (OSError, ValueError, KeyError) as error:
        return Health(
            "failed",
            f"Cannot read queue state: {type(error).__name__}: {error}",
            (),
            (),
            0.0,
            "unreadable",
        )


def watch(directory: Path, poll_seconds: int, stale_seconds: int) -> None:
    """Print one JSON object per observation. Recheck failures during queue handoff."""
    stop = directory / "STOP"
    while not stop.exists():
        target = read_target(directory / "target.json")
        health = observe(target, stale_seconds)
        if health.state in ("failed", "stalled"):
            time.sleep(min(10, poll_seconds))
            if stop.exists():
                return
            health = observe(target, stale_seconds)
        print(json.dumps(asdict(health), ensure_ascii=False), flush=True)
        if health.state == "complete":
            return
        if health.state in ("failed", "stalled"):
            raise SystemExit(1)
        time.sleep(poll_seconds)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory", type=Path, required=True, help="Directory containing target.json"
    )
    parser.add_argument("--poll-seconds", type=int, default=300)
    parser.add_argument("--stale-seconds", type=int, default=1200)
    parser.add_argument("--check", action="store_true", help="Print one health report and exit")
    args = parser.parse_args(argv)
    directory = args.directory.resolve()
    if min(args.poll_seconds, args.stale_seconds) <= 0:
        raise ValueError("Monitor timing values must be positive")
    if args.check:
        target = read_target(directory / "target.json")
        print(json.dumps(asdict(observe(target, args.stale_seconds)), ensure_ascii=False))
        return
    watch(directory, args.poll_seconds, args.stale_seconds)


if __name__ == "__main__":
    main()
