"""Focused CPU tests for the business training collection entry point.

Every case here is CPU-only. The fixtures build a synthetic registry from the
frozen family plan, so the exact 120-task train roster is exercised without
touching protected data or a model. No score from this file is a model result.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from scripts import run_business_training_collection as entry
from scripts.collect_public_business_data import normalize_public_issues
from scripts.prepare_business_training import training_collection_plan
from wll import benchmark, business_study
from wll.business_scenarios import (
    DATA_KIND,
    SOURCE_RULES,
    SOURCE_VERSION,
    business_family_plan,
    freeze_business_registry,
    load_business_registry,
)
from wll.protocol import fingerprint
from wll.ticket_workflow import business_environment_registration

ROOT = Path(__file__).resolve().parents[1]
GPU_UUID = "GPU-611b5774-4c3d-bd17-62a7-c33f576a4d3d"
GENERATION = {
    "max_steps": 96, "max_tokens": 1024, "temperature": 0,
    "request_timeout": 180, "prompt_version": "ticket-json-v2", "json_output": False,
}
BUSINESS = {
    "max_actions": 128, "max_requests": 256, "request_timeout": 10,
    "wall_seconds": 900, "setup_seconds": 5, "cleanup_seconds": 2, "validation_seconds": 2,
}


def _sources():
    items = [
        {
            "number": 90000 + index,
            "html_url": f"https://github.com/vllm-project/vllm/issues/{90000 + index}",
            "title": f"Public CUDA problem {index}",
            "created_at": f"2026-11-01T01:{index:02}:00Z",
            "updated_at": "2026-11-03T00:00:00Z",
            "state": "open",
            "labels": [{"name": "bug"}, {"name": "runtime"}],
        }
        for index in range(12)
    ]
    return {
        "schema_version": SOURCE_VERSION,
        "data_kind": DATA_KIND,
        "plan_sha256": fingerprint(business_family_plan()),
        "source_rules": dict(SOURCE_RULES),
        "records": normalize_public_issues({"items": items, "incomplete_results": False}),
        "collection": {
            "source_count": 12,
            "source_limit": 12,
            "source_shortfall": False,
            "answers_collected": False,
            "individual_identities_collected": False,
            "response_sha256": "a" * 64,
            "collector_sha256": "b" * 64,
        },
    }


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    return fingerprint(value)


def _backend(path, model_id, **overrides):
    value = {
        "model_id": model_id, "model_repo": "Qwen/Qwen3.5-9B", "kind": "real_model",
        "adapter": {"checkpoint_sha256": business_study.CHECKPOINT_SHA256},
        "gpu_uuid": GPU_UUID, "plan_sha256": "a" * 64, "gpu_policy_sha256": "b" * 64,
    }
    value.update(overrides)
    return _write_json(path, value), value


def _contract(registry, collection, **overrides):
    value = {
        "role": "protocol",
        "active_registry_sha256": registry.registry_sha256,
        "active_data_plan_sha256": collection["data_plan_sha256"],
        "fixed_budgets": {
            "generation": dict(GENERATION), "business": dict(BUSINESS), "context_tokens": 16384,
        },
        "execution": {"gpu_uuid": GPU_UUID},
    }
    value.update(overrides)
    return value


@dataclass
class Inputs:
    request: entry.CollectionRequest
    registry: object
    collection: dict
    contract: dict
    backend: dict


def _inputs(tmp_path, *, collection_mutator=None, contract_mutator=None,
            backend_mutator=None, freeze_only=True, output=True, public_sources=None):
    registry_path = tmp_path / "registry.json"
    registry_sha = freeze_business_registry(
        registry_path, plan=business_family_plan(), sources=_sources() if public_sources is None else public_sources,
    )
    registry = load_business_registry(registry_path, registry_sha)
    collection = training_collection_plan(registry, experimental_batch_updates=False)
    if collection_mutator is not None:
        collection = collection_mutator(dict(collection))
    collection_path = tmp_path / "collection.json"
    collection_sha = _write_json(collection_path, collection)
    contract = _contract(registry, collection)
    if contract_mutator is not None:
        contract = contract_mutator(dict(contract))
    contract_path = tmp_path / "contract.json"
    contract_sha = _write_json(contract_path, contract)
    backend_path = tmp_path / "backend.json"
    backend_sha, backend = _backend(
        backend_path, "registered-model", **(backend_mutator or {}),
    )
    request = entry.CollectionRequest(
        collection_path=str(collection_path), collection_sha256=collection_sha,
        registry_path=str(registry_path), registry_sha256=registry_sha,
        contract_path=str(contract_path), contract_sha256=contract_sha,
        backend_path=str(backend_path), backend_sha256=backend_sha,
        model_id="registered-model", plan_path=str(tmp_path / "plan.json"),
        endpoint="http://127.0.0.1:19301/v1" if not freeze_only else None,
        output_dir=str(tmp_path / "run") if output else None,
        freeze_only=freeze_only,
    )
    return Inputs(request, registry, collection, contract, backend)


def _argv(request, *, freeze_only):
    argv = [
        "--collection", request.collection_path,
        "--collection-sha256", request.collection_sha256,
        "--business-registry", request.registry_path,
        "--business-registry-sha256", request.registry_sha256,
        "--protocol-contract", request.contract_path,
        "--protocol-contract-sha256", request.contract_sha256,
        "--backend-file", request.backend_path,
        "--backend-sha256", request.backend_sha256,
        "--model", request.model_id,
        "--plan", request.plan_path,
    ]
    if freeze_only:
        argv.append("--freeze-only")
    else:
        argv += ["--endpoint", request.endpoint, "--output", request.output_dir]
    return argv


def test_freeze_writes_the_exact_120_task_train_plan(tmp_path):
    inputs = _inputs(tmp_path)
    result = entry.run_collection(inputs.request)

    assert result["status"] == "frozen"
    assert result["dispatch"] is False
    assert result["backend_verified_live"] is False
    assert result["harness_only"] is False
    assert result["task_count"] == 120
    assert result["scenario_count"] == 30
    assert result["planned_attempts"] == 120
    plan = json.loads(Path(inputs.request.plan_path).read_text())
    assert plan["task_ids"] == inputs.collection["task_ids"]
    assert plan["seeds"] == [41]
    assert plan["split"] == "train"
    assert plan["purpose"] == "baseline_calibration"
    assert plan["evidence_scope"] == "real_model"
    assert plan["budget"] == GENERATION
    assert plan["budget"]["json_output"] is False
    assert set(plan["excluded_scenarios"]) == set(
        inputs.collection["excluded_dev_scenarios"]
        + inputs.collection["excluded_test_scenarios"]
    )
    registration = business_environment_registration(
        inputs.registry, registry_sha256=inputs.registry.registry_sha256,
        experimental_batch_updates=False, **BUSINESS,
    )
    assert plan["environment_id"] == registration["environment_id"]
    assert plan["expected_backend"] == inputs.backend
    assert result["plan_sha256"] == fingerprint(plan)


def test_public_tasks_only_reach_the_runner_roster(tmp_path):
    inputs = _inputs(tmp_path)
    plan, registry, enabled, _, _ = entry.preflight(inputs.request)
    tasks = entry._load_tasks(registry, plan, enabled)
    assert [task.task_id for task in tasks] == plan["task_ids"]
    for task in tasks:
        public = json.loads(task.supervisor)
        assert set(public) == {
            "environment_id", "data_kind", "tenant_id", "permissions", "tools",
        }
        assert task.split == "train"


def test_changed_collection_sha_refuses_before_writing_a_plan(tmp_path):
    inputs = _inputs(tmp_path)
    request = replace(inputs.request, collection_sha256="0" * 64)
    with pytest.raises(entry.CollectionRefused) as error:
        entry.run_collection(request)
    assert error.value.code == "changed_frozen_input"
    assert not Path(request.plan_path).exists()


def test_tampered_collection_membership_refuses(tmp_path):
    def drop_last(value):
        value["task_ids"] = value["task_ids"][:-1]
        return value

    inputs = _inputs(tmp_path, collection_mutator=drop_last)
    with pytest.raises(entry.CollectionRefused) as error:
        entry.run_collection(inputs.request)
    assert error.value.code == "collection_not_frozen"
    assert not Path(inputs.request.plan_path).exists()


def test_contract_registry_binding_refuses(tmp_path):
    inputs = _inputs(
        tmp_path,
        contract_mutator=lambda value: {**value, "active_registry_sha256": "0" * 64},
    )
    with pytest.raises(entry.CollectionRefused) as error:
        entry.run_collection(inputs.request)
    assert error.value.code == "protocol_contract_mismatch"


@pytest.mark.parametrize("mutation", [
    {"kind": "synthetic_cpu"}, {"model_repo": "other/model"}, {"gpu_uuid": "GPU-other"},
])
def test_unregistered_backend_refuses(tmp_path, mutation):
    inputs = _inputs(tmp_path, backend_mutator=mutation)
    with pytest.raises(entry.CollectionRefused) as error:
        entry.run_collection(inputs.request)
    assert error.value.code == "backend_not_registered"


def test_existing_output_refuses_before_the_health_probe(tmp_path, monkeypatch):
    inputs = _inputs(tmp_path, freeze_only=False)
    Path(inputs.request.output_dir).mkdir()

    def fail(*args, **kwargs):
        raise AssertionError("the probe must not run before the output refusal")

    monkeypatch.setattr(entry, "_probe_backend", fail)
    with pytest.raises(entry.CollectionRefused) as error:
        entry.run_collection(inputs.request)
    assert error.value.code == "output_exists"


def test_existing_identical_plan_is_reused_and_a_different_one_refused(tmp_path):
    inputs = _inputs(tmp_path)
    first = entry.run_collection(inputs.request)
    second = entry.run_collection(inputs.request)
    assert first["plan_sha256"] == second["plan_sha256"]
    Path(inputs.request.plan_path).write_text(json.dumps({"tampered": True}) + "\n")
    with pytest.raises(entry.CollectionRefused) as error:
        entry.run_collection(inputs.request)
    assert error.value.code == "changed_frozen_input"


@pytest.mark.parametrize("mutation", [None, "wrong_model", "wrong_backend", "not_ready"])
def test_registered_gateway_probe_uses_health_and_exact_frozen_backend(monkeypatch, mutation):
    backend = {"model_id": "registered-model", "gpu_uuid": GPU_UUID, "plan_sha256": "b" * 64}
    body = {
        "schema_version": entry.HEALTH_SCHEMA, "model": "registered-model",
        "ready": True, "backend": dict(backend),
    }
    if mutation == "wrong_model":
        body["model"] = "other-model"
    elif mutation == "wrong_backend":
        body["backend"]["gpu_uuid"] = "GPU-other"
    elif mutation == "not_ready":
        body["ready"] = False
    urls = []

    class Gateway:
        def open(self, url, *, timeout):
            urls.append(url)
            assert timeout == entry.ENDPOINT_PROBE_TIMEOUT_SECONDS
            assert url == "http://127.0.0.1:19301/health"
            return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr(entry.urllib.request, "build_opener", lambda *args: Gateway())
    if mutation is None:
        assert entry._probe_backend(
            "http://127.0.0.1:19301/v1", "registered-model", backend,
        ) == ["registered-model"]
    else:
        with pytest.raises(entry.CollectionRefused) as error:
            entry._probe_backend("http://127.0.0.1:19301/v1", "registered-model", backend)
        assert error.value.code == "model_backend_mismatch"
    assert urls == ["http://127.0.0.1:19301/health"]


def test_dispatch_reaches_the_original_runner_with_the_frozen_plan(tmp_path, monkeypatch):
    inputs = _inputs(tmp_path, freeze_only=False)
    captured = {}
    report = {
        "run_status": "finished", "scheduled": 120, "attempted": 120, "completed": 120,
        "successes": 7, "known_failures": 113, "infrastructure_errors": 0,
        "interrupted_attempts": 0, "unstarted": 0, "unknown_outcomes": 0,
        "success_bounds_all_scheduled": [7 / 120, 7 / 120],
        "calibration_gate": {"status": "failed"},
    }

    def fake_run(plan, plan_sha, tasks, model, world_factory, *, output):
        captured.update(
            plan=plan, plan_sha=plan_sha, tasks=tasks, model=model,
            factory=world_factory, output=output,
        )
        return report

    monkeypatch.setattr(entry, "_probe_backend", lambda endpoint, model_id, backend: [model_id])
    monkeypatch.setattr(benchmark, "run_benchmark", fake_run)
    result = entry.run_collection(inputs.request)

    assert result["status"] == "completed"
    assert result["dispatch"] is True
    assert result["backend_verified_live"] is True
    assert result["served_models"] == ["registered-model"]
    assert result["scheduled"] == 120
    assert result["successes"] == 7
    assert result["successful_first_attempts"] == 7
    assert result["replay_required_before_training"] is True
    assert result["report_path"] == str(Path(inputs.request.output_dir) / "report.json")
    plan = captured["plan"]
    assert captured["plan_sha"] == fingerprint(plan)
    assert captured["plan_sha"] == result["plan_sha256"]
    assert [task.task_id for task in captured["tasks"]] == plan["task_ids"]
    assert len(captured["tasks"]) == 120
    model = captured["model"]
    assert (model.model_id, model.max_tokens, model.temperature, model.timeout,
            model.json_output) == ("registered-model", 1024, 0, 180, False)
    assert Path(captured["output"]) == Path(inputs.request.output_dir)
    assert callable(captured["factory"])


def test_main_prints_a_frozen_receipt_and_exits_zero(tmp_path, capsys):
    inputs = _inputs(tmp_path)
    assert entry.main(_argv(inputs.request, freeze_only=True)) == 0
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["status"] == "frozen"
    assert receipt["task_count"] == 120


def test_main_prints_a_blocked_refusal_and_exits_three(tmp_path, capsys):
    inputs = _inputs(tmp_path)
    argv = _argv(inputs.request, freeze_only=True)
    argv[argv.index("--collection-sha256") + 1] = "0" * 64
    assert entry.main(argv) == entry.BLOCKED_EXIT
    blocked = json.loads(capsys.readouterr().out)
    assert blocked["status"] == "blocked"
    assert blocked["code"] == "changed_frozen_input"
    assert not Path(inputs.request.plan_path).exists()


def test_dispatch_requires_an_endpoint_and_output(tmp_path):
    inputs = _inputs(tmp_path, freeze_only=False)
    argv = _argv(inputs.request, freeze_only=True)
    argv.remove("--freeze-only")
    with pytest.raises(SystemExit) as error:
        entry.main(argv)
    assert error.value.code == 2


def test_public_source_snapshot_freezes_the_120_task_roster(tmp_path):
    """CPU wiring only. A checked-in source snapshot is not a model result."""
    public_sources = json.loads((ROOT / "data/business-public-sources-20261126-001.json").read_text())
    inputs = _inputs(tmp_path, public_sources=public_sources)
    result = entry.run_collection(inputs.request)
    assert result["task_count"] == result["planned_attempts"] == 120
    plan = json.loads(Path(inputs.request.plan_path).read_text())
    assert plan["task_ids"] == inputs.collection["task_ids"]
    assert plan["budget"] == inputs.contract["fixed_budgets"]["generation"]
    assert plan["budget"]["json_output"] is False
