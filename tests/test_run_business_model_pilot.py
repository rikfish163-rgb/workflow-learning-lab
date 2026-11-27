"""Focused wiring tests for the business pilot entry point.

Every case here is CPU-only. The integration case substitutes a deterministic
fake model and a temporary SQLite registry; it verifies harness wiring and is
labeled ``synthetic_cpu`` / ``harness_only``. No score from this file is a model
result.
"""

from __future__ import annotations

import io
import json
import socket
import urllib.error
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from scripts import run_business_model_pilot as pilot
from scripts.collect_public_business_data import normalize_public_issues
from wll import benchmark, business_study
from wll.business_scenarios import (
    DATA_KIND,
    SOURCE_RULES,
    SOURCE_VERSION,
    business_family_plan,
    freeze_business_registry,
    load_business_registry,
)
from wll.prompts import initial_messages
from wll.protocol import fingerprint
from wll.ticket_workflow import (
    DOCUMENT_INDEX_SHA256,
    business_environment_registration,
    workflow_tool_schemas,
)

ROOT = Path(__file__).resolve().parents[1]
FRAME = ROOT / "config/business-study-20261126-001.json"
GPU_UUID = "GPU-611b5774-4c3d-bd17-62a7-c33f576a4d3d"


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


def _backend(tmp_path, model_id):
    value = {
        "model_id": model_id,
        "adapter": {"checkpoint_sha256": business_study.CHECKPOINT_SHA256},
        "gpu_uuid": GPU_UUID,
        "gpu_policy_sha256": "a" * 64,
    }
    path = tmp_path / "backend.json"
    path.write_text(json.dumps(value))
    return path, fingerprint(value)


def _equivalence(tmp_path):
    value = {
        "verified": True,
        "evidence_sha256": "b" * 64,
        "baseline_manifest_sha256": business_study.BASELINE_MANIFEST_SHA256,
        "source_sha256": {name: "c" * 64 for name in business_study.CONTROL_EQUIVALENCE_SOURCES},
    }
    path = tmp_path / "control-equivalence.json"
    path.write_text(json.dumps(value))
    return path, fingerprint(value)


def _inputs(tmp_path, *, phase="pilot", evidence_scope="real_model", model_id="pilot-model"):
    plan = business_family_plan()
    protocol = business_study.build_protocol(json.loads(FRAME.read_text()), plan)
    protocol_path = tmp_path / "protocol.json"
    protocol_sha = business_study.freeze_protocol(protocol_path, protocol)
    registry_path = tmp_path / "registry.json"
    registry_sha = freeze_business_registry(registry_path, plan=plan, sources=_sources())
    registry = load_business_registry(registry_path, registry_sha)
    backend_path, backend_sha = _backend(tmp_path, model_id)
    equivalence_path, equivalence_sha = _equivalence(tmp_path)
    request = pilot.PilotRequest(
        protocol_path=str(protocol_path),
        protocol_sha256=protocol_sha,
        registry_path=str(registry_path),
        registry_sha256=registry_sha,
        reference_audit=str(tmp_path / "reference-audit"),
        backend_path=str(backend_path),
        backend_sha256=backend_sha,
        control_equivalence_path=str(equivalence_path),
        control_equivalence_sha256=equivalence_sha,
        model_id=model_id,
        endpoint="http://127.0.0.1:19301/v1",
        comparison_path=str(tmp_path / "comparison.json"),
        output_dir=str(tmp_path / "output"),
        phase=phase,
        evidence_scope=evidence_scope,
    )
    return request, protocol, registry


def _argv(request):
    argv = [
        "--protocol", request.protocol_path,
        "--protocol-sha256", request.protocol_sha256,
        "--business-registry", request.registry_path,
        "--business-registry-sha256", request.registry_sha256,
        "--reference-audit", request.reference_audit,
        "--backend-file", request.backend_path,
        "--backend-sha256", request.backend_sha256,
        "--control-equivalence", request.control_equivalence_path,
        "--control-equivalence-sha256", request.control_equivalence_sha256,
        "--model", request.model_id,
        "--endpoint", request.endpoint,
        "--comparison", request.comparison_path,
        "--output", request.output_dir,
        "--phase", request.phase,
        "--evidence-scope", request.evidence_scope,
    ]
    if request.work_dir is not None:
        argv += ["--work-dir", request.work_dir]
    if request.resource_costs_file is not None:
        argv += ["--resource-costs-file", request.resource_costs_file]
    return argv


@pytest.mark.parametrize("mutation", [None, "wrong_model", "wrong_backend", "not_ready"])
def test_registered_gateway_probe_uses_health_and_exact_frozen_backend(monkeypatch, mutation):
    backend = {"model_id": "registered-model", "gpu_uuid": GPU_UUID, "plan_sha256": "b" * 64}
    body = {
        "schema_version": "wll-vllm-gateway-health-experimental-v1",
        "model": "registered-model", "ready": True, "backend": dict(backend),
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
            assert timeout == pilot.ENDPOINT_PROBE_TIMEOUT_SECONDS
            if url.endswith("/models"):
                raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
            assert url == "http://127.0.0.1:19301/health"
            return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setattr(pilot.urllib.request, "build_opener", lambda *args: Gateway())
    if mutation is None:
        assert pilot._probe_backend("http://127.0.0.1:19301/v1", "registered-model", backend) == ["registered-model"]
    else:
        with pytest.raises(pilot.PilotRefused) as error:
            pilot._probe_backend("http://127.0.0.1:19301/v1", "registered-model", backend)
        assert error.value.code == "model_backend_mismatch"
    assert urls == ["http://127.0.0.1:19301/health"]


def _execution_source():
    package = Path(business_study.__file__).resolve().parent
    return fingerprint({path.name: path.read_text() for path in sorted(package.glob("*.py"))})


def _fake_comparison(protocol, registry, tasks, *, model_id, evidence_scope):
    identity = business_study.registry_contract(registry)
    registrations = {
        arm: business_environment_registration(
            registry, registry_sha256=registry.registry_sha256,
            experimental_batch_updates=arm == "treatment", **protocol["budget"]["business"],
        )
        for arm in business_study.ARMS
    }
    schemas = {
        arm: workflow_tool_schemas(experimental_batch_updates=arm == "treatment")
        for arm in business_study.ARMS
    }
    partition = protocol["partitions"]["dev"]
    return {
        "task_ids": list(partition["task_ids"]),
        "scenario_ids": list(partition["scenario_ids"]),
        "seeds": list(partition["seeds"]),
        "partition": "dev",
        "phase": "pilot",
        "budget": protocol["budget"],
        "context_limit_tokens": protocol["budget"]["context_tokens"],
        "model_id": model_id,
        "expected_backend": (
            {"kind": "synthetic_cpu"} if evidence_scope != "real_model"
            else {
                "adapter": {"checkpoint_sha256": business_study.CHECKPOINT_SHA256},
                "gpu_uuid": GPU_UUID,
                "gpu_policy_sha256": "a" * 64,
            }
        ),
        "evidence_scope": evidence_scope,
        "arms": {
            arm: {
                "environment_id": registrations[arm]["environment_id"],
                "tool_schemas_sha256": fingerprint(schemas[arm]),
                "task_metadata_sha256": {
                    task.task_id: fingerprint(asdict(task)) for task in tasks[arm]
                },
            }
            for arm in business_study.ARMS
        },
        "code_sha256": _execution_source(),
        "control_source_sha256": _execution_source(),
        "public_reference_sha256": DOCUMENT_INDEX_SHA256,
        "initial_business_data_sha256": {
            task: identity["initial_business_data_sha256"][task] for task in partition["task_ids"]
        },
        "reference_audit": {
            "task_count": 690,
            "checks_sha256": "d" * 64,
            "elapsed_seconds": 1.0,
            "nonempty_witness_counts": {"family": 1},
            "empty_tasks": 0,
            "tokenizer_sha256": "e" * 64,
            "source_sha256": {},
        },
    }


def _fake_build(protocol, protocol_sha, registry, tasks, schemas, **kwargs):
    return _fake_comparison(
        protocol, registry, tasks,
        model_id=kwargs["model_id"], evidence_scope=kwargs["evidence_scope"],
    )


def _fake_freeze(path, comparison):
    Path(path).write_text(json.dumps(comparison))
    return fingerprint(comparison)


def test_missing_reference_audit_refuses_before_creating_outputs(tmp_path, capsys):
    request, _, _ = _inputs(tmp_path)
    assert pilot.main(_argv(request)) == pilot.BLOCKED_EXIT
    blocked = json.loads(capsys.readouterr().out)
    assert blocked["status"] == "blocked"
    assert blocked["code"] == "reference_audit_not_model_ready"
    assert not Path(request.comparison_path).exists()
    assert not Path(request.output_dir).exists()


def test_changed_protocol_sha_refuses(tmp_path, capsys):
    request, _, _ = _inputs(tmp_path)
    argv = _argv(request)
    argv[argv.index("--protocol-sha256") + 1] = "0" * 64
    assert pilot.main(argv) == pilot.BLOCKED_EXIT
    blocked = json.loads(capsys.readouterr().out)
    assert blocked["code"] == "protocol_not_frozen"
    assert not Path(request.comparison_path).exists()


def test_main_prints_a_completed_receipt(tmp_path, monkeypatch, capsys):
    request, _, _ = _inputs(tmp_path)
    monkeypatch.setattr(
        pilot, "run_pilot", lambda value: {"status": "completed", "planned_pairs": 30},
    )
    assert pilot.main(_argv(request)) == 0
    assert json.loads(capsys.readouterr().out) == {"status": "completed", "planned_pairs": 30}


def test_full_dev_roster_and_fair_budget_reach_the_original_runner(tmp_path, monkeypatch):
    request, protocol, registry = _inputs(tmp_path)
    captured = {}
    references_calls = []

    def fake_references(directory, registry_value, protocol_value):
        references_calls.append((directory, registry_value, protocol_value))
        return ()

    def fake_build(protocol_value, protocol_sha, registry_value, tasks, schemas, **kwargs):
        captured["build"] = {
            "protocol_sha": protocol_sha, "registry": registry_value, "schemas": schemas,
            **kwargs,
        }
        return _fake_build(protocol_value, protocol_sha, registry_value, tasks, schemas, **kwargs)

    def fake_run(path, expected_sha, protocol_value, protocol_sha, registry_value, tasks,
                 model, world_factory, *, output, attest, audit, resource_costs=None):
        captured.update(
            model=model, tasks=tasks, factory=world_factory, output=output,
            comparison=json.loads(Path(path).read_text()), expected_sha=expected_sha,
            resource_costs=resource_costs,
        )
        return {"status": "PILOT_ONLY"}

    monkeypatch.setattr(business_study, "load_reference_checks", fake_references)
    monkeypatch.setattr(business_study, "build_comparison", fake_build)
    monkeypatch.setattr(business_study, "freeze_comparison", _fake_freeze)
    monkeypatch.setattr(business_study, "run_comparison", fake_run)
    monkeypatch.setattr(pilot, "_probe_backend", lambda endpoint, model_id, backend: [model_id])

    result = pilot.run_pilot(request)

    assert len(references_calls) == 1
    directory, registry_value, protocol_value = references_calls[0]
    assert directory == request.reference_audit
    assert registry_value.registry_sha256 == registry.registry_sha256
    assert fingerprint(protocol_value) == fingerprint(protocol)
    build = captured["build"]
    assert build["phase"] == "pilot"
    assert build["context_limit_tokens"] == 16384
    assert build["public_reference_sha256"] == DOCUMENT_INDEX_SHA256
    assert build["control_equivalence"] == json.loads(
        Path(request.control_equivalence_path).read_text()
    )
    assert build["expected_backend"] == json.loads(Path(request.backend_path).read_text())
    expected = protocol["partitions"]["dev"]["task_ids"]
    assert [task.task_id for task in captured["tasks"]["control"]] == expected
    assert [task.task_id for task in captured["tasks"]["treatment"]] == expected
    assert len(expected) == 30
    control_schemas = workflow_tool_schemas(experimental_batch_updates=False)
    treatment_schemas = workflow_tool_schemas(experimental_batch_updates=True)
    assert captured["tasks"]["control"][0].supervisor != captured["tasks"]["treatment"][0].supervisor
    for left, right in zip(captured["tasks"]["control"], captured["tasks"]["treatment"], strict=True):
        assert left.instruction == right.instruction
        left_public = json.loads(left.supervisor)
        right_public = json.loads(right.supervisor)
        assert {name: value for name, value in left_public.items() if name != "tools"} == {
            name: value for name, value in right_public.items() if name != "tools"
        }
        left_names = [tool["name"] for tool in left_public["tools"]]
        right_names = [tool["name"] for tool in right_public["tools"]]
        assert set(right_names) == set(left_names) | business_study.BATCH_TOOL_NAMES
        assert [
            tool for tool in right_public["tools"] if tool["name"] not in business_study.BATCH_TOOL_NAMES
        ] == left_public["tools"]
    assert {schema["name"] for schema in treatment_schemas} == {
        schema["name"] for schema in control_schemas
    } | business_study.BATCH_TOOL_NAMES
    assert [
        schema for schema in treatment_schemas if schema["name"] not in business_study.BATCH_TOOL_NAMES
    ] == control_schemas
    model = captured["model"]
    assert (model.model_id, model.max_tokens, model.temperature, model.timeout, model.json_output) == (
        "pilot-model", 1024, 0, 180, False,
    )
    comparison = captured["comparison"]
    assert comparison["seeds"] == [43]
    assert comparison["budget"]["business"]["request_timeout"] == 10
    assert comparison["context_limit_tokens"] == 16384
    assert comparison["evidence_scope"] == "real_model"
    assert comparison["arms"]["control"]["environment_id"] != (
        comparison["arms"]["treatment"]["environment_id"]
    )
    assert result["planned_pairs"] == 30
    assert result["planned_attempts"] == 60
    assert result["harness_only"] is False


def test_unavailable_backend_blocks_without_writing_outputs(tmp_path, monkeypatch, capsys):
    request, _, _ = _inputs(tmp_path)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    request = replace(request, endpoint=f"http://127.0.0.1:{port}/v1")
    monkeypatch.setattr(business_study, "load_reference_checks", lambda *args, **kwargs: ())
    monkeypatch.setattr(business_study, "build_comparison", _fake_build)
    monkeypatch.setattr(business_study, "freeze_comparison", _fake_freeze)
    assert pilot.main(_argv(request)) == pilot.BLOCKED_EXIT
    blocked = json.loads(capsys.readouterr().out)
    assert blocked["code"] == "model_backend_unavailable"
    assert not Path(request.comparison_path).exists()
    assert not Path(request.output_dir).exists()


def test_public_requests_exclude_private_controller_state_and_unknown_actions(tmp_path):
    request, _, registry = _inputs(tmp_path)
    tools = workflow_tool_schemas(experimental_batch_updates=False)
    task = next(
        task for task in registry.tasks("dev", tools=tools)
        if registry.case_for_task(task.task_id).changes
    )
    case = registry.case_for_task(task.task_id)
    text = json.dumps(initial_messages(task, "ticket-json-v2"))
    assert task.task_id not in text
    assert task.scenario_id not in text
    assert json.dumps([ticket_id for ticket_id, _ in case.changes]) not in text
    for name in (
        "business_audit", "pairing_receipt", "required_writes", "verified_readbacks",
        "incorrect_writes", "omitted_writes", "false_completion", "selected_count",
        "distinct_patches",
    ):
        assert name not in text
    with pytest.raises(SystemExit):
        pilot.main([*_argv(request), "--task-id", "business-customer-exact-open-ratio_001"])


class _FinishModel:
    """Deterministic CPU fixture: finish immediately with a declared failure."""

    def __init__(self, plan):
        self.model_id = plan["model_id"]
        self.max_tokens = plan["budget"]["max_tokens"]
        self.temperature = plan["budget"]["temperature"]
        self.timeout = plan["budget"]["request_timeout"]
        self.json_output = plan["budget"].get("json_output", False)

    def generate(self, messages, seed):
        text = json.dumps({"name": "finish", "arguments": {"status": "fail"}})
        return {
            "text": text,
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "backend": {"kind": "synthetic_cpu"},
        }


def test_original_runner_and_real_environment_clean_up_under_cpu_fixture(tmp_path, monkeypatch):
    request, _, _ = _inputs(tmp_path, evidence_scope="synthetic_cpu", model_id="fake-model")
    pair = tmp_path / "pair"

    def fake_run(path, expected_sha, protocol_value, protocol_sha, registry_value, tasks,
                 model, world_factory, *, output, attest, audit, resource_costs=None):
        comparison = json.loads(Path(path).read_text())
        plan = business_study.attempt_plan(comparison, 0, "control")
        task = tasks["control"][0]
        assert task.task_id == comparison["task_ids"][0]
        assert (model.model_id, model.max_tokens, model.temperature, model.timeout,
                model.json_output) == (
            plan["model_id"], plan["budget"]["max_tokens"], plan["budget"]["temperature"],
            plan["budget"]["request_timeout"], plan["budget"].get("json_output", False),
        )
        seen = set()

        def fresh(item):
            return business_study._MeasuredWorld(
                world_factory(item, "control"), attest, audit, seen,
                comparison["initial_business_data_sha256"][item.task_id],
                comparison["control_source_sha256"], comparison["budget"]["business"],
                comparison["public_reference_sha256"], comparison["arms"]["control"], "control",
            )

        report = benchmark.run_benchmark(
            plan, fingerprint(plan), [task], _FinishModel(plan), fresh, output=pair,
        )
        return {**report, "status": "HARNESS_ONLY"}

    monkeypatch.setattr(business_study, "load_reference_checks", lambda *args, **kwargs: ())
    monkeypatch.setattr(business_study, "build_comparison", _fake_build)
    monkeypatch.setattr(business_study, "freeze_comparison", _fake_freeze)
    monkeypatch.setattr(business_study, "run_comparison", fake_run)
    monkeypatch.setattr(pilot, "_probe_backend", lambda endpoint, model_id, backend: [model_id])

    result = pilot.run_pilot(request)

    events = [
        json.loads(line) for line in (pair / "events.jsonl").read_text().splitlines()
    ]
    closures = [event for event in events if event["event"] == "environment_finished"]
    assert len(closures) == 1
    assert closures[0]["cleanup_verified"] is True
    assert closures[0]["cost"]["cleanup_verified"] is True
    assert closures[0]["cost"]["pairing_receipt"]["fresh"] is True
    assert closures[0]["cost"]["business_audit"]["business_success"] is False
    report = json.loads((pair / "report.json").read_text())
    assert report["evidence_scope"] == "synthetic_cpu"
    assert report["calibration_gate"]["status"] == "not_applicable"
    assert "Synthetic CPU fixtures verify harness behavior only." in report["interpretation"]
    assert report["completed"] == report["known_failures"] == 1
    assert report["cost"]["generation_calls"] == 1
    assert result["harness_only"] is True
    assert result["report_status"] == "HARNESS_ONLY"
    assert result["planned_pairs"] == 30
