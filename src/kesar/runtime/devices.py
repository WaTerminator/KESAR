"""Inspect physical GPU occupancy before launching an exclusive study."""

import csv
import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class GPUProcess:
    device: int
    pid: int


def gpu_rows(query: str) -> list[list[str]]:
    command = ["nvidia-smi", query, "--format=csv,noheader,nounits"]
    result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=20)
    if result.returncode:
        raise RuntimeError(
            f"GPU inspection failed: command={command!r}, status={result.returncode}, stdout={result.stdout!r}, stderr={result.stderr!r}"
        )
    return [
        [value.strip() for value in row] for row in csv.reader(result.stdout.splitlines()) if row
    ]


def gpu_processes(devices: tuple[int, ...]) -> tuple[GPUProcess, ...]:
    by_uuid = {uuid: int(index) for index, uuid in gpu_rows("--query-gpu=index,uuid")}
    if not set(devices).issubset(by_uuid.values()):
        raise ValueError(f"Requested GPU indices {devices} are not all present: {by_uuid}")
    return tuple(
        sorted(
            (
                GPUProcess(by_uuid[uuid], int(pid))
                for uuid, pid in gpu_rows("--query-compute-apps=gpu_uuid,pid")
                if by_uuid[uuid] in devices
            ),
            key=lambda process: (process.device, process.pid),
        )
    )
