"""Exercise real reservation locks with controlled external GPU occupancy."""

import fcntl
import os
import tempfile
from pathlib import Path

import pytest

from kesar.experiments.execution import Execution, GPUAccess, reserve_devices
from kesar.experiments.watch import read_events
from kesar.runtime.devices import GPUProcess


@pytest.mark.parametrize("access", tuple(GPUAccess))
def test_reservation_obeys_access_policy_and_releases_partial_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, access: GPUAccess
) -> None:
    device = 987654
    execution = Execution(tmp_path, tmp_path, (device,), access)
    slept = False

    def occupancy(devices: tuple[int, ...]) -> tuple[GPUProcess, ...]:
        assert devices == (device,)
        return () if slept else (GPUProcess(device, 123),)

    def wait(seconds: float) -> None:
        nonlocal slept
        assert access == GPUAccess.EXCLUSIVE and seconds == 30
        assert (tmp_path / "gpu-wait.json").exists()
        path = Path(tempfile.gettempdir()) / f"kesar-gpus-{os.getuid()}" / f"gpu-{device}.lock"
        with path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        slept = True

    monkeypatch.setattr("kesar.experiments.execution.gpu_processes", occupancy)
    monkeypatch.setattr("kesar.experiments.execution.time.sleep", wait)
    with reserve_devices(execution):
        assert not (tmp_path / "gpu-wait.json").exists()
        path = Path(tempfile.gettempdir()) / f"kesar-gpus-{os.getuid()}" / f"gpu-{device}.lock"
        with path.open("a") as lock, pytest.raises(BlockingIOError):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert slept == (access == GPUAccess.EXCLUSIVE)
    event = read_events(tmp_path / "events.jsonl")[-1]
    assert event["event"] == "gpu_reservation" and event["gpu_access"] == access.value
    assert bool(event["existing_processes"]) == (access == GPUAccess.SHARED)
