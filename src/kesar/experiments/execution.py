"""Launch one distributed task under physical-GPU locks and explicit logging."""

import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path

from kesar.artifacts.serialization import write_json
from kesar.runtime.devices import gpu_processes


def benchmark_config(repository: Path, task: str, phase: str) -> Path:
    if task not in ("mth", "gbachd") or phase not in ("smoke", "train"):
        raise ValueError(f"Unknown benchmark task or phase: {task}/{phase}")
    suffix = "-smoke" if phase == "smoke" else ""
    return repository / "configs" / f"{task}{suffix}.json"


class GPUAccess(StrEnum):
    EXCLUSIVE = "exclusive"
    SHARED = "shared"


@dataclass(frozen=True)
class Execution:
    repository: Path
    output: Path
    devices: tuple[int, ...]
    gpu_access: GPUAccess = GPUAccess.EXCLUSIVE


def record_event(output: Path, details: dict[str, object]) -> None:
    record = {"at": datetime.now(timezone.utc).isoformat(), **details}
    with (output / "events.jsonl").open("a") as stream:
        stream.write(json.dumps(record) + "\n")
    print(json.dumps(record), flush=True)


@contextmanager
def reserve_devices(execution: Execution) -> Iterator[None]:
    """Serialize KESAR tasks and optionally wait for other projects to release GPUs."""
    lock_directory = Path(tempfile.gettempdir()) / f"kesar-gpus-{os.getuid()}"
    lock_directory.mkdir(exist_ok=True)
    marker = execution.output / "gpu-wait.json"
    previous: dict[str, object] | None = None
    while True:
        with ExitStack() as stack:
            locked: list[int] = []
            for device in sorted(execution.devices):
                lock = stack.enter_context((lock_directory / f"gpu-{device}.lock").open("a"))
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    locked.append(device)
                    break
            running = gpu_processes(execution.devices) if not locked else ()
            if not locked and (not running or execution.gpu_access == GPUAccess.SHARED):
                marker.unlink(missing_ok=True)
                if previous is not None:
                    record_event(execution.output, {"event": "gpus_available"})
                record_event(
                    execution.output,
                    {
                        "event": "gpu_reservation",
                        "gpu_access": execution.gpu_access.value,
                        "devices": list(execution.devices),
                        "existing_processes": [asdict(process) for process in running],
                    },
                )
                yield
                return
            details: dict[str, object] = {
                "devices": list(execution.devices),
                "gpu_access": execution.gpu_access.value,
                "locked_devices": locked,
                "processes": [asdict(process) for process in running],
            }
            write_json(
                marker,
                {"state": "waiting", "supervisor_pid": os.getpid(), **details},
            )
            if details != previous:
                record_event(execution.output, {"event": "waiting_for_gpus", **details})
                previous = details
        time.sleep(30)


def run_distributed(execution: Execution, module: str, arguments: list[str], log: Path) -> None:
    with reserve_devices(execution):
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={len(execution.devices)}",
            "--module",
            "--",
            module,
            *arguments,
        ]
        environment = {
            **os.environ,
            "PYTHONPATH": str(execution.repository / "src"),
            "CUDA_VISIBLE_DEVICES": ",".join(map(str, execution.devices)),
            "OMP_NUM_THREADS": "4",
            "OPENBLAS_NUM_THREADS": "1",
        }
        with log.open("a") as stream:
            process = subprocess.Popen(
                command,
                cwd=execution.repository,
                env=environment,
                stdout=stream,
                stderr=subprocess.STDOUT,
            )
            record_event(
                execution.output,
                {"event": "started", "pid": process.pid, "command": command, "log": str(log)},
            )
            status = process.wait()
        record_event(execution.output, {"event": "finished", "returncode": status, "log": str(log)})
        if status:
            raise RuntimeError(f"Distributed subprocess exited {status}: {log}")
