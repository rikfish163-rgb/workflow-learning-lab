"""CPU fixtures verify queued lease bounds and the independent hard timeout."""

import json
import os
import socket
import sys
from types import SimpleNamespace

import pytest

from scripts import gpu_idle_watch as watch


class MonitorStopped(BaseException):
    pass


@pytest.mark.parametrize("runtime,admitted", [
    (7200, True), (14400, True), (0, False), (14401, False),
    (True, False), (14400.0, False),
])
def test_monitor_enforces_queue_cap_and_passes_lease_to_hard_timeout(
    tmp_path, monkeypatch, runtime, admitted,
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(watch, "ROOT", tmp_path)
    policy = {
        "hostname": socket.gethostname(), "allowed_gpus": {"0": "GPU-fixture"},
        "idle_seconds": 180, "poll_seconds": 15, "max_poll_gap_seconds": 30,
    }
    (tmp_path / "config").mkdir()
    (tmp_path / "config/gpu-policy.json").write_text(json.dumps(policy))
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "gpu-idle-queue.json").write_text(json.dumps({
        "id": "fixture-lease", "max_runtime_seconds": runtime,
        "argv": [sys.executable, "-B", "-c", "pass"],
    }))
    (artifacts / "gpu-idle-heartbeat-fixture-lease").touch()
    result_path = artifacts / "gpu-idle-job-fixture-lease.json"
    status_path = artifacts / "gpu-idle-watch-status.json"
    clock = [0]
    commands = []
    monkeypatch.setattr(watch.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(watch, "read_snapshot", lambda policy: {
        0: {"uuid": "GPU-fixture", "idle": True},
    })

    def finish_child(command, **kwargs):
        commands.append(command)
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-fixture"
        return SimpleNamespace(pid=os.getpid(), poll=lambda: 0, returncode=0)

    def advance(seconds):
        state = json.loads(status_path.read_text())
        if result_path.exists() or state["phase"] == "observation_error":
            raise MonitorStopped
        clock[0] += seconds
        assert clock[0] <= 240, "monitor did not reach admission or refusal"

    monkeypatch.setattr(watch.subprocess, "Popen", finish_child)
    monkeypatch.setattr(watch.time, "sleep", advance)
    monkeypatch.setattr(sys, "argv", ["gpu_idle_watch"])
    with pytest.raises(MonitorStopped):
        watch.main()

    if admitted:
        assert commands == [[
            "timeout", "--signal=TERM", "--kill-after=15s", f"{runtime}s",
            sys.executable, "-B", "-c", "pass",
        ]]
        assert json.loads(result_path.read_text())["exit_code"] == 0
    else:
        assert not commands
        assert not result_path.exists()
        assert not (artifacts / "gpu-idle-ticket-fixture-lease.json").exists()
        assert "invalid queued command" in json.loads(status_path.read_text())["error"]
