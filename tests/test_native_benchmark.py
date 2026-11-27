"""Regressions for the native CLI metadata and environment bindings."""

import json

import pytest

from scripts import native_appworld_worker_client as client
from wll import native_benchmark
from wll.protocol import Task

METADATA = {
    "instruction": "Synthetic task",
    "supervisor": {"first_name": "Synthetic"},
    "app_descriptions": {"notes": "Synthetic notes"},
}


def test_native_task_projection_accepts_only_public_actor_metadata():
    task = native_benchmark.task_from_metadata("22cc237_1", METADATA)
    assert task.task_id == "22cc237_1"
    assert task.scenario_id == "22cc237" and task.split == "train"
    assert task.instruction == "Synthetic task"
    assert json.loads(task.supervisor)["app_descriptions"] == METADATA["app_descriptions"]
    with pytest.raises(ValueError):
        native_benchmark.task_from_metadata("22cc237_1", {**METADATA, "assertions": "private"})


def test_native_metadata_setup_is_closed_and_costs_stay_outside_task(tmp_path, monkeypatch):
    monkeypatch.setattr(client, "PRIVATE_STATE_ROOT", tmp_path)
    monkeypatch.setattr(client, "ASSET_ROOT", tmp_path / "assets")
    datasets = client.ASSET_ROOT / "data/datasets"
    datasets.mkdir(parents=True)
    (datasets / "train.txt").write_text("22cc237_1\n")
    closed = []

    class World:
        public_metadata = METADATA
        execution_receipt_binding = {"receipt_path": "/private/receipt-sentinel"}
        cost_summary = {"execution_close_seconds": 1}

        def __init__(self, task_id, experiment, run_dir, **configuration):
            assert configuration["is_policy_episode"] is False
            self.run_dir = run_dir

        def close(self):
            closed.append(self.run_dir)

    root = tmp_path / "fresh"
    tasks = native_benchmark.prepare_tasks(
        ["22cc237_1"], root, {}, environment_factory=World)
    assert len(closed) == 1 and tasks[0].instruction == "Synthetic task"
    manifest = json.loads((root / "context-cost.json").read_text())
    assert manifest["status"] == "finished" and manifest["model_calls"] == 0
    assert manifest["costs"][0]["cost"]["execution_close_seconds"] == 1
    assert "receipt-sentinel" not in str(tasks)
    with pytest.raises(FileExistsError):
        native_benchmark.prepare_tasks(["22cc237_1"], root, {}, environment_factory=World)
    with pytest.raises(ValueError, match="official training"):
        native_benchmark.prepare_tasks(["deadbee_1"], tmp_path / "invalid", {},
                                       environment_factory=World)
    assert not (tmp_path / "invalid").exists()


def test_native_factory_uses_fresh_worlds_and_checks_observation_metadata(tmp_path, monkeypatch):
    worlds = []

    class World:
        public_metadata = METADATA
        closed = False

        def __init__(self, task_id, experiment, run_dir, **configuration):
            self.run_dir = run_dir
            worlds.append(self)

        def close(self):
            self.closed = True

    monkeypatch.setattr(native_benchmark, "NativeAppWorldEnvironment", World)
    factory = native_benchmark.world_factory(tmp_path, {})
    task = native_benchmark.task_from_metadata("22cc237_1", METADATA)
    assert factory(task).run_dir != factory(task).run_dir
    with pytest.raises(ValueError, match="metadata changed"):
        factory(Task(task.task_id, task.scenario_id, task.split, "changed", task.supervisor))
    assert worlds[-1].closed
