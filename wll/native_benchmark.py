"""Frozen native environment identity and private public-metadata preparation."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

from .native_environment import NativeAppWorldEnvironment
from .protocol import Task
from .storage import atomic_json

SOURCE_FILES = (
    "wll/native_environment.py", "wll/native_benchmark.py",
    "scripts/native_appworld_actor.py", "scripts/native_appworld_controller.py",
    "scripts/native_appworld_worker.py", "scripts/native_appworld_worker_client.py",
    "scripts/native_appworld_worker_client_006.py", "scripts/native_appworld_scorer.py",
    "scripts/native_appworld_tools.py", "scripts/native_source_registration.py",
)


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def environment_identity(configuration):
    """Bind trusted source, assets, worker interpreter and execution budgets."""
    from scripts import native_appworld_worker_client as client

    if (type(configuration) is not dict or set(configuration) != {
            "max_actions", "max_api_requests", "rpc_timeout", "wall_seconds",
            "setup_seconds", "cleanup_seconds", "scoring_seconds"}
            or any(type(configuration[name]) is not int or configuration[name] <= 0
                   for name in ("max_actions", "max_api_requests", "wall_seconds"))
            or any(type(configuration[name]) not in (int, float)
                   or not math.isfinite(configuration[name]) or configuration[name] <= 0
                   for name in ("rpc_timeout", "setup_seconds", "cleanup_seconds", "scoring_seconds"))
            or configuration["wall_seconds"] <= (
                configuration["setup_seconds"] + configuration["cleanup_seconds"])):
        raise ValueError("invalid native execution budgets")
    root = Path(__file__).resolve().parents[1]
    sources = {name: _sha(root / name) for name in SOURCE_FILES}
    # The inherited worker starts from the source-bound shared workspace.
    for name in ("scripts/native_appworld_worker.py", "scripts/native_appworld_tools.py"):
        if _sha(client.WORKSPACE / name) != sources[name]:
            raise ValueError("native execution workspace differs from the registered sources")
    return {
        "route": "native-json-v1",
        "source_sha256": sources,
        "asset_manifest_sha256": _sha(client.ASSET_ROOT / "manifests/remote-after.json"),
        "worker_python_sha256": _sha(client.PYTHON),
        "configuration": configuration,
    }


def task_from_metadata(task_id, metadata):
    """Project only the public metadata accepted by the native actor."""
    from scripts.native_appworld_actor import _metadata_text

    metadata = json.loads(_metadata_text(metadata))
    return Task(
        task_id, task_id.rsplit("_", 1)[0], "train", metadata["instruction"],
        json.dumps({"supervisor": metadata["supervisor"],
                    "app_descriptions": metadata["app_descriptions"]},
                   ensure_ascii=False, sort_keys=True),
    )


def prepare_tasks(task_ids, execution_root, configuration, *, environment_factory=None):
    """Read metadata after IDs are frozen and retain setup costs outside policy."""
    from scripts import native_appworld_worker_client as client

    factory = environment_factory or NativeAppWorldEnvironment
    execution_root = Path(execution_root)
    if (not execution_root.is_absolute() or ".." in execution_root.parts
            or client.PRIVATE_STATE_ROOT not in execution_root.parents):
        raise ValueError("native execution root must be beneath registered private storage")
    train_ids = set((client.ASSET_ROOT / "data/datasets/train.txt").read_text().splitlines())
    if not task_ids or len(task_ids) != len(set(task_ids)) or not set(task_ids) <= train_ids:
        raise ValueError("native calibration requires unique official training task IDs")
    execution_root.mkdir(mode=0o700, parents=False, exist_ok=False)
    os.chmod(execution_root, 0o700)
    tasks, costs, started = [], [], time.monotonic()
    manifest = {"scope": "public_metadata_preparation", "task_ids": task_ids,
                "status": "running", "model_calls": 0}
    atomic_json(execution_root / "context-cost.json", manifest)
    try:
        for index, task_id in enumerate(task_ids):
            world = factory(
                task_id, f"career-context-{execution_root.name}-{index}",
                execution_root / f"context-{index}", is_policy_episode=False, **configuration)
            try:
                tasks.append(task_from_metadata(task_id, world.public_metadata))
            finally:
                world.close()
                costs.append({"cost": world.cost_summary,
                              "receipt": world.execution_receipt_binding})
        manifest["status"] = "finished"
    except BaseException:
        manifest["status"] = "interrupted"
        raise
    finally:
        manifest.update(costs=costs, elapsed_seconds=time.monotonic() - started)
        atomic_json(execution_root / "context-cost.json", manifest)
    return tasks


def world_factory(execution_root, configuration):
    """Create a fresh native parent for each planned task/seed attempt."""
    execution_root = Path(execution_root)
    sequence = 0

    def create(task):
        nonlocal sequence
        index = sequence
        sequence += 1
        world = NativeAppWorldEnvironment(
            task.task_id, f"career-benchmark-{execution_root.name}-{index}",
            execution_root / f"attempt-{index}", **configuration)
        try:
            if task_from_metadata(task.task_id, world.public_metadata) != task:
                raise ValueError("native public metadata changed after preparation")
            return world
        except BaseException:
            world.close()
            raise

    return create
