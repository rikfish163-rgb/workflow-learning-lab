"""CPU-only checks of the adapter evaluation with local gateway and ticket fixtures."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pytest

from scripts import run_business_adapter_evaluation as evaluation
from scripts.collect_public_business_data import normalize_public_issues
from wll import business_study
from wll.business_scenarios import (
    DATA_KIND,
    SOURCE_RULES,
    SOURCE_VERSION,
    business_family_plan,
    freeze_business_registry,
)
from wll.prompt_context import CONTEXT_POLICY, CONTEXT_SCHEMA
from wll.protocol import fingerprint

FRAME = Path(__file__).resolve().parents[1] / "config/business-study-20261126-001.json"


@pytest.fixture
def study(tmp_path, monkeypatch):
    plan = business_family_plan()
    records = normalize_public_issues({"incomplete_results": False, "items": [
        {
            "number": 90000 + index,
            "html_url": f"https://github.com/vllm-project/vllm/issues/{90000 + index}",
            "title": f"Public CUDA problem {index}", "state": "open",
            "created_at": f"2026-11-01T01:{index:02}:00Z",
            "updated_at": "2026-11-03T00:00:00Z", "labels": [{"name": "bug"}],
        }
        for index in range(12)
    ]})
    sources = {
        "schema_version": SOURCE_VERSION, "data_kind": DATA_KIND,
        "plan_sha256": fingerprint(plan), "source_rules": dict(SOURCE_RULES), "records": records,
        "collection": {
            "source_count": 12, "source_limit": 12, "source_shortfall": False,
            "answers_collected": False, "individual_identities_collected": False,
            "response_sha256": "a" * 64, "collector_sha256": "b" * 64,
        },
    }
    protocol = business_study.build_protocol(json.loads(FRAME.read_text()), plan)
    protocol_path = tmp_path / "protocol.json"
    protocol_sha = business_study.freeze_protocol(protocol_path, protocol)
    registry_path = tmp_path / "registry.json"
    registry_sha = freeze_business_registry(registry_path, plan=plan, sources=sources)
    monkeypatch.setattr(business_study, "ORIGINAL_DATA_PLAN_SHA256", fingerprint(plan))
    monkeypatch.setattr(business_study, "SOURCE_MANIFEST_SHA256", fingerprint(sources))
    monkeypatch.setattr(evaluation, "EVIDENCE_SCOPE", "synthetic_cpu")
    return {
        "protocol_path": protocol_path, "protocol_sha256": protocol_sha,
        "registry_path": registry_path, "registry_sha256": registry_sha,
    }, protocol


@pytest.fixture
def gateway():
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def respond(self, status, value):
            raw = json.dumps(value).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self.server.gets.append(self.path)
            if self.server.redirect and self.path == "/health":
                self.send_response(302)
                self.send_header("Location", self.server.endpoint.removesuffix("/v1") + "/redirected")
                self.end_headers()
                return
            backend = self.server.backend
            self.respond(200, {
                "schema_version": "wll-vllm-gateway-health-experimental-v1",
                "ready": True, "model": backend["model_id"], "backend": backend,
                "plan_sha256": backend["plan_sha256"],
                "worker_receipt_sha256": backend["worker_receipt_sha256"],
                "source_sha256": backend["source_fingerprint_sha256"],
                "max_context": 16384, "max_output_tokens": 1024,
                "request_timeout_seconds": 90,
                **self.server.health_overrides,
            })

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            index = len(self.server.posts)
            self.server.posts.append((self.path, data))
            if self.server.fail_next:
                self.server.fail_next = False
                self.respond(503, {"error": "fixture unavailable"})
                return
            if index in self.server.context_rejections:
                self.respond(400, {"error": "context_budget_exceeded"})
                return
            status = "success" if data["model"] == "test-adapter" else "fail"
            self.respond(200, {
                "choices": [{"message": {"content": json.dumps({
                    "name": "finish", "arguments": {"status": status},
                })}}],
                "usage": {"prompt_tokens": self.server.prompt_tokens.get(index, 40),
                          "completion_tokens": 10},
                "backend": self.server.backend,
            })

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server.endpoint = f"http://127.0.0.1:{server.server_port}/v1"
        server.backend = None
        server.gets, server.posts = [], []
        server.health_overrides = {}
        server.context_rejections = set()
        server.prompt_tokens = {}
        server.redirect = server.fail_next = False
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join()


def _write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return fingerprint(value)


def _requests(tmp_path, study, endpoint):
    requests = []
    for arm, checkpoint, plan_sha in (
        ("original", business_study.CHECKPOINT_SHA256, "c" * 64),
        ("adapter", "ac685b2eb48d443f1a93027f218c5d99fa3fb002163cb1d8a03af9945d2ef8b6", "d" * 64),
    ):
        path = tmp_path / f"{arm}-registration.json"
        model_id = f"test-{arm}"
        sha = _write(path, {
            "kind": "verified_registration_only", "model_repo": "Qwen/Qwen3.5-9B",
            "model_id": model_id, "plan_sha256": plan_sha, "gpu_uuid": "GPU-loopback-fixture",
            "adapter": {"checkpoint_sha256": checkpoint},
        })
        requests.append(evaluation.EvalRequest(
            **study[0], phase="dev", arm=arm, backend_path=path, backend_sha256=sha,
            model_id=model_id, endpoint=endpoint, output_dir=tmp_path / arm, work_dir=tmp_path,
        ))
    return requests


def _freeze(tmp_path, original, adapter):
    path = tmp_path / "comparison.json"
    sha = evaluation.freeze_comparison(original, adapter, path)
    return [replace(request, comparison_path=path, comparison_sha256=sha)
            for request in (original, adapter)]


def _with_context(tmp_path, requests):
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    files = {}
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        path = tokenizer / name
        path.write_text(f"CPU fixture for {name}")
        files[name] = evaluation._file_sha(path)
    policy = {
        "schema_version": CONTEXT_SCHEMA,
        "policy": CONTEXT_POLICY,
        "context_tokens": 16384,
        "reserved_generation_tokens": 1024,
        "tokenizer": {
            "model_repo": evaluation.MODEL_REPO, "revision": "fixture-base-revision",
            "files_sha256": files,
        },
        "template": business_study.SERVING_TEMPLATE,
    }
    path = tmp_path / "context-policy.json"
    sha = _write(path, policy)
    return [replace(
        request, context_policy_path=path, context_policy_sha256=sha, tokenizer_path=tokenizer,
    ) for request in requests], policy


def test_context_policy_and_local_assets_are_bound_before_dispatch(tmp_path, study):
    requests, policy = _with_context(
        tmp_path, _requests(tmp_path, study, "http://127.0.0.1:12345/v1"),
    )
    preflight = evaluation.preflight(requests[0])
    assert preflight["context_management"] == policy
    assert preflight["dispatch"] is False
    (Path(requests[0].tokenizer_path) / "chat_template.jinja").write_text("changed")
    with pytest.raises(evaluation.EvalRefused, match="tokenizer assets"):
        evaluation.preflight(requests[0])
    assert not Path(requests[0].output_dir).exists()


@pytest.mark.parametrize("value", [1023, 1024.0, True])
def test_context_reserve_must_match_the_full_frozen_generation_budget(tmp_path, study, value):
    requests, policy = _with_context(
        tmp_path, _requests(tmp_path, study, "http://127.0.0.1:12345/v1"),
    )
    policy["reserved_generation_tokens"] = value
    request = replace(requests[0], context_policy_sha256=_write(requests[0].context_policy_path, policy))
    with pytest.raises(evaluation.EvalRefused, match="generation envelope"):
        evaluation.preflight(request)


def test_context_policy_cannot_be_added_to_one_arm_only(tmp_path, study):
    original, adapter = _requests(tmp_path, study, "http://127.0.0.1:12345/v1")
    requests, _ = _with_context(tmp_path, [adapter])
    with pytest.raises(evaluation.EvalRefused, match="different frozen evaluation inputs"):
        _freeze(tmp_path, original, requests[0])


def test_missing_tokenizer_runtime_refuses_before_arm_output(tmp_path, study, gateway, monkeypatch):
    requests, _ = _with_context(tmp_path, _requests(tmp_path, study, gateway.endpoint))
    requests = _freeze(tmp_path, *requests)
    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(evaluation.EvalRefused, match="local tokenizer"):
        evaluation.run_arm(_ready(requests[0], gateway))
    assert not Path(requests[0].output_dir).exists()


def test_context_run_and_cpu_comparison_retain_the_policy_and_preparation_cost(
    tmp_path, study, gateway, monkeypatch,
):
    requests, policy = _with_context(tmp_path, _requests(tmp_path, study, gateway.endpoint))
    requests = _freeze(tmp_path, *requests)
    monkeypatch.setattr(evaluation, "_context_model_options", lambda request, common: {
        "context_policy": CONTEXT_POLICY, "context_tokens": 16384,
        "token_counter": lambda messages: 40,
    })
    for request in requests:
        evaluation.run_arm(_ready(request, gateway))
        plan = json.loads((request.output_dir / "benchmark" / "plan.json").read_text())
        assert plan["context_management"] == policy
    report = evaluation.compare_arms(
        requests[0].comparison_path, requests[0].comparison_sha256,
        requests[0].output_dir, requests[1].output_dir,
    )
    assert report["context_management"] == policy
    assert report["analysis_source"]["amended"] is False
    assert report["analysis_source"]["executed_code_sha256"] == report["code_sha256"]
    assert report["analysis_source"]["analysis_entrypoint_sha256"] == report["entrypoint_sha256"]
    for preparation in report["context_preparation"].values():
        assert preparation["prepared_requests"] == 30
        assert preparation["raw_prompt_tokens"] == preparation["prepared_prompt_tokens"] == 1200
        assert preparation["max_prepared_prompt_tokens"] == 40
        assert preparation["requests_rejected_before_transport"] == 0
    assert all("observation_ref" in data["messages"][0]["content"] for _, data in gateway.posts)


def test_historical_missing_preparation_and_pending_calls_remain_visible():
    common = {"task_ids": ["synthetic_1"], "seeds": [43], "budget": {
        "context_tokens": 4096, "generation": {"max_tokens": 32},
    }}
    events = [
        {"event": "generation_started", "attempt_index": 0, "generation_index": 0},
        {"event": "generation_failed", "attempt_index": 0, "generation_index": 0},
        {"event": "generation_started", "attempt_index": 0, "generation_index": 1},
    ]
    attempts = evaluation._attempts(common, events)
    summary = evaluation._summarize_context_preparation({"original": attempts})["original"]
    assert summary["generation_calls"] == summary["requests_without_preparation"] == 2
    assert summary["prepared_requests"] == summary["raw_prompt_tokens"] == 0
    assert summary["missing_preparation_by_outcome"] == {"generation_failed": 1, "pending": 1}
    assert summary["preparation_accounting_complete"] is False


def test_tokenizer_mismatch_preserves_known_generation_cost_and_stops_actions(
    tmp_path, study, gateway, monkeypatch,
):
    requests, _ = _with_context(tmp_path, _requests(tmp_path, study, gateway.endpoint))
    original, _ = _freeze(tmp_path, *requests)
    monkeypatch.setattr(evaluation, "_context_model_options", lambda request, common: {
        "context_policy": CONTEXT_POLICY, "context_tokens": 16384,
        "token_counter": lambda messages: 39,
    })
    report = evaluation.run_arm(_ready(original, gateway))
    assert report["infrastructure_errors"] == report["unknown_outcomes"] == 30
    assert report["cost"]["generation_returns"] == 30
    assert report["cost"]["known_prompt_tokens"] == 1200
    assert report["cost"]["execution_requests"] == 0


def _ready(request, gateway, *, plan_sha=None, runtime=None):
    backend = json.loads(request.backend_path.read_text())
    del backend["kind"]
    if plan_sha is not None:
        backend["plan_sha256"] = plan_sha
    worker = {
        "plan_sha256": backend["plan_sha256"], "model_loaded": True, "kv_cache_initialized": True,
        "warmup_completed": True, "adapter_loaded": True, "shutdown_completed": False,
    }
    sources = {"scripts/career_vllm_service.py": "e" * 64}
    backend.update(
        revision="fixture-base-revision", assets_sha256="f" * 64,
        worker=worker, worker_receipt_sha256=fingerprint(worker),
        source_sha256=sources, source_fingerprint_sha256=fingerprint(sources),
        recipe={"gateway": {"max_context": 16384, "max_output_tokens": 1024,
                            "request_timeout_seconds": 90}},
        releases={"vllm": {"version": "fixture"}},
        runtime_receipt_sha256="9" * 64, runtime_environment=None,
    )
    backend.update(runtime or {})
    path = request.backend_path.with_name(f"{request.arm}-ready.json")
    sha = _write(path, backend)
    gateway.backend = backend
    return replace(request, backend_path=path, backend_sha256=sha)


@pytest.mark.parametrize(("phase", "tasks", "scenarios", "seeds"), [
    ("dev", 30, 10, [43]), ("test", 60, 20, [47]),
])
def test_preflight_uses_entire_frozen_partition(tmp_path, study, gateway, phase, tasks, scenarios, seeds):
    for request in _requests(tmp_path, study, gateway.endpoint):
        result = evaluation.preflight(replace(request, phase=phase))
        assert result["backend_binding"]["registration_only"] is True
        assert result["dispatch"] is result["backend_verified_live"] is False
        assert result["task_ids"] == study[1]["partitions"][phase]["task_ids"]
        assert (result["planned_attempts"], len(result["scenario_ids"]), result["seeds"]) == (
            tasks, scenarios, seeds,
        )
        assert result["budget"] == study[1]["budget"]
        assert result["experimental_batch_updates"] is False
        assert not request.output_dir.exists()
    assert gateway.gets == gateway.posts == []


@pytest.mark.parametrize("phase", ["test", "heldout"])
def test_heldout_freeze_requires_dev_evidence_and_legacy_freeze_cannot_dispatch(tmp_path, study, gateway, phase):
    original, adapter = _requests(tmp_path, study, gateway.endpoint)
    dev, _ = _freeze(tmp_path, original, adapter)
    original, adapter = (replace(request, phase=phase) for request in (original, adapter))
    path = tmp_path / "heldout.json"
    with pytest.raises(evaluation.EvalRefused, match="requires the frozen development comparison"):
        evaluation.freeze_comparison(original, adapter, path)
    assert not path.exists()

    legacy = json.loads(dev.comparison_path.read_text())
    legacy["common"] = evaluation._study(original).common
    sha = _write(path, legacy)
    ready = _ready(replace(original, comparison_path=path, comparison_sha256=sha), gateway)
    with pytest.raises(evaluation.EvalRefused, match="freeze with passing development evidence"):
        evaluation.run_arm(ready)
    assert gateway.gets == gateway.posts == []
    assert not ready.output_dir.exists()


def test_heldout_admission_uses_sealed_dev_arms_and_checks_live_runtime(tmp_path, study, gateway, monkeypatch):
    original, adapter = _requests(tmp_path, study, gateway.endpoint)
    dev = _freeze(tmp_path, original, adapter)
    for request in dev:
        evaluation.run_arm(_ready(request, gateway))
    gateway.posts.clear()
    gateway.gets.clear()
    evidence = {
        "development_comparison": dev[0].comparison_path,
        "development_comparison_sha256": dev[0].comparison_sha256,
        "development_original": dev[0].output_dir, "development_adapter": dev[1].output_dir,
    }
    heldout = [replace(request, phase="heldout", output_dir=tmp_path / f"test-{request.arm}")
               for request in (original, adapter)]
    path = tmp_path / "heldout.json"
    with pytest.raises(evaluation.EvalRefused, match="passing real-model development decision"):
        evaluation.freeze_comparison(*heldout, path, **evidence)
    # Exercise a failed or passing decision while keeping every fixture journal labeled synthetic_cpu.
    monkeypatch.setattr(evaluation, "summarize_development_decision", lambda report: {"advance_to_heldout": False})
    with pytest.raises(evaluation.EvalRefused, match="passing real-model development decision"):
        evaluation.freeze_comparison(*heldout, path, **evidence)
    monkeypatch.setattr(evaluation, "summarize_development_decision", lambda report: {"advance_to_heldout": True})
    with pytest.raises(evaluation.EvalRefused, match="sealed evidence differs"):
        evaluation.freeze_comparison(*heldout, path, **{**evidence, "development_original": dev[1].output_dir})
    managed, _ = _with_context(tmp_path, heldout)
    with pytest.raises(evaluation.EvalRefused, match="development roster or frozen evaluation controls"):
        evaluation.freeze_comparison(*managed, path, **evidence)
    changed = json.loads(heldout[1].backend_path.read_text())
    changed["model_id"] = "other-candidate"
    updated = tmp_path / "other-candidate.json"
    different = replace(heldout[1], model_id=changed["model_id"], backend_path=updated,
                        backend_sha256=_write(updated, changed))
    with pytest.raises(evaluation.EvalRefused, match="model differs from development"):
        evaluation.freeze_comparison(heldout[0], different, path, **evidence)
    assert not path.exists()

    sha = evaluation.freeze_comparison(*heldout, path, **evidence)
    admission = json.loads(path.read_text())["development_admission"]
    assert admission["comparison_sha256"] == dev[0].comparison_sha256
    assert admission["decision"]["advance_to_heldout"] is True
    heldout = [replace(request, comparison_path=path, comparison_sha256=sha) for request in heldout]
    with pytest.raises(evaluation.EvalRefused, match="runtime differs from development"):
        evaluation.run_arm(_ready(heldout[0], gateway, runtime={"runtime_receipt_sha256": "8" * 64}))
    assert gateway.gets == gateway.posts == []
    assert not heldout[0].output_dir.exists()
    for request in heldout:
        evaluation.run_arm(_ready(request, gateway))
    report = evaluation.compare_arms(path, sha, heldout[0].output_dir, heldout[1].output_dir)
    assert report["development_admission"] == admission
    assert report["evidence_scope"] == "synthetic_cpu" and report["paired"]["scheduled_pairs"] == 60

    # Recreate the original on-disk format of a completed held-out comparison.
    legacy = json.loads(path.read_text())
    del legacy["development_admission"]
    legacy_path = tmp_path / "legacy.json"
    legacy_sha = _write(legacy_path, legacy)
    for request in heldout:
        binding_path = request.output_dir / "binding.json"
        _write(binding_path, {**json.loads(binding_path.read_text()), "comparison_sha256": legacy_sha})
        seal_path = request.output_dir / "seal.json"
        _write(seal_path, {**json.loads(seal_path.read_text()), "comparison_sha256": legacy_sha,
                           "files_sha256": evaluation._arm_file_shas(request.output_dir)})
    historical = evaluation.compare_arms(legacy_path, legacy_sha, heldout[0].output_dir, heldout[1].output_dir)
    assert "development_admission" not in historical and historical["paired"] == report["paired"]


def test_frozen_backend_selection_blocks_stub_and_different_plan(tmp_path, study, gateway):
    original, adapter = _freeze(tmp_path, *_requests(tmp_path, study, gateway.endpoint))
    frozen = json.loads(original.comparison_path.read_text())
    assert frozen["arms"]["original"]["backend_sha256"] == original.backend_sha256
    assert frozen["arms"]["adapter"]["backend_sha256"] == adapter.backend_sha256
    with pytest.raises(evaluation.EvalRefused, match="cannot dispatch"):
        evaluation.run_arm(original)
    with pytest.raises(evaluation.EvalRefused, match="selected serving registration"):
        evaluation.run_arm(_ready(adapter, gateway, plan_sha="5" * 64))
    assert gateway.gets == gateway.posts == []
    assert not original.output_dir.exists() and not adapter.output_dir.exists()


def test_preflight_rejects_changed_inputs_and_wrong_arm_checkpoint(tmp_path, study, gateway):
    original, adapter = _requests(tmp_path, study, gateway.endpoint)
    with pytest.raises(ValueError, match="frozen business protocol changed"):
        evaluation.preflight(replace(original, protocol_sha256="5" * 64))
    with pytest.raises(evaluation.EvalRefused, match="frozen SHA256"):
        evaluation.preflight(replace(original, backend_sha256="5" * 64))
    with pytest.raises(evaluation.EvalRefused, match="checkpoint"):
        evaluation.preflight(replace(adapter, backend_path=original.backend_path,
                                     backend_sha256=original.backend_sha256, model_id=original.model_id))
    with pytest.raises(ValueError, match="loopback"):
        evaluation.preflight(replace(adapter, endpoint="http://192.0.2.1:8765/v1"))
    assert gateway.gets == gateway.posts == []


@pytest.mark.parametrize("health_error", ["not_ready", "wrong_backend", "wrong_context", "redirect"])
def test_real_loopback_health_is_required_before_dispatch(tmp_path, study, gateway, health_error):
    original, _ = _freeze(tmp_path, *_requests(tmp_path, study, gateway.endpoint))
    request = _ready(original, gateway)
    if health_error == "redirect":
        gateway.redirect = True
    else:
        gateway.health_overrides.update({
            "not_ready": {"ready": False}, "wrong_context": {"max_context": 4096},
            "wrong_backend": {"backend": {**gateway.backend, "gpu_uuid": "GPU-other"}},
        }[health_error])
    with pytest.raises(evaluation.EvalRefused, match="gateway health"):
        evaluation.run_arm(request)
    assert gateway.gets == ["/health"]
    assert gateway.posts == []
    assert not request.output_dir.exists()


@pytest.mark.parametrize("runtime", [
    {"runtime_receipt_sha256": "8" * 64},
    {"runtime_environment": {"path": "fixture-launch-environment", "sha256": "8" * 64}},
])
def test_freeze_rejects_ready_backends_with_different_serving_runtimes(
    tmp_path, study, gateway, runtime,
):
    original, adapter = _requests(tmp_path, study, gateway.endpoint)
    original = _ready(original, gateway)
    adapter = _ready(adapter, gateway, runtime=runtime)
    path = tmp_path / "comparison.json"
    with pytest.raises(evaluation.EvalRefused, match="serving runtime"):
        evaluation.freeze_comparison(original, adapter, path)
    assert not path.exists()
    assert gateway.gets == gateway.posts == []


def test_comparison_rejects_runtime_difference_after_registration_only_freeze(tmp_path, study, gateway):
    original, adapter = _freeze(tmp_path, *_requests(tmp_path, study, gateway.endpoint))
    evaluation.run_arm(_ready(original, gateway))
    evaluation.run_arm(_ready(adapter, gateway, runtime={"runtime_receipt_sha256": "8" * 64}))
    report = tmp_path / "paired.json"
    with pytest.raises(evaluation.EvalRefused, match="serving runtime"):
        evaluation.compare_arms(
            original.comparison_path, original.comparison_sha256, original.output_dir,
            adapter.output_dir, output=report,
        )
    assert not report.exists()


def test_interrupted_arm_seals_scored_prefix_and_unknowns(tmp_path, study, gateway, monkeypatch):
    original, adapter = _freeze(tmp_path, *_requests(tmp_path, study, gateway.endpoint))
    evaluation.run_arm(_ready(original, gateway))
    stop_task = study[1]["partitions"]["dev"]["task_ids"][1]
    real_environment = evaluation.TicketEnvironment

    def create_world(task, **configuration):
        if task.task_id == stop_task:
            raise KeyboardInterrupt
        return real_environment(task, **configuration)

    monkeypatch.setattr(evaluation, "TicketEnvironment", create_world)
    with pytest.raises(KeyboardInterrupt):
        evaluation.run_arm(_ready(adapter, gateway))
    report = evaluation.compare_arms(
        adapter.comparison_path, adapter.comparison_sha256, original.output_dir, adapter.output_dir,
    )
    candidate = report["arms"]["adapter"]
    assert candidate["run_status"] == "interrupted"
    assert (candidate["scheduled"], candidate["completed"], candidate["interrupted_attempts"],
            candidate["unstarted"], candidate["unknown_outcomes"]) == (30, 1, 1, 28, 29)
    assert candidate["cost"]["generation_calls"] == candidate["cost"]["evaluation_calls"] == 1
    assert report["paired"]["n_pairs"] == 1 and report["paired"]["unknown_pairs"] == 29


def _decision_report(helped, harmed, unknown_pairs, bounds, false_completions):
    return {
        "phase": "dev", "evidence_scope": "real_model",
        "paired": {
            "helped": helped, "harmed": harmed, "scheduled_pairs": 30,
            "n_pairs": 30 - unknown_pairs, "unknown_pairs": unknown_pairs,
            "delta_bounds_all_scheduled": list(bounds),
        },
        "arms": {
            "original": {"false_completion_count": false_completions[0],
                         "completed": 30, "unknown_outcomes": 0},
            "adapter": {"false_completion_count": false_completions[1],
                        "completed": 30 - unknown_pairs, "unknown_outcomes": unknown_pairs},
        },
    }


@pytest.mark.parametrize(("helped", "harmed", "unknown_pairs", "bounds", "false_completions", "failed"), [
    pytest.param(2, 1, 0, (1 / 30, 1 / 30), (1, 1), [], id="advance"),
    pytest.param(1, 2, 0, (-1 / 30, -1 / 30), (1, 0), [
        "more_matched_verified_first_successes", "positive_all_scheduled_delta_lower_bound",
    ], id="regression"),
    pytest.param(1, 1, 0, (0, 0), (0, 0), [
        "more_matched_verified_first_successes", "positive_all_scheduled_delta_lower_bound",
    ], id="tie"),
    pytest.param(2, 1, 1, (0, 1 / 30), (0, 0), [
        "positive_all_scheduled_delta_lower_bound",
    ], id="unknown_erases_gain"),
    pytest.param(3, 1, 1, (1 / 30, 2 / 30), (1, 1), [], id="gain_survives_unknown"),
    pytest.param(2, 1, 0, (1 / 30, 1 / 30), (0, 1), [
        "no_increase_in_observed_false_completions",
    ], id="false_completion_increase"),
])
def test_development_decision_uses_frozen_rule(helped, harmed, unknown_pairs, bounds, false_completions, failed):
    report = _decision_report(helped, harmed, unknown_pairs, bounds, false_completions)
    assert evaluation.summarize_development_decision(report) == {
        **report["paired"], "observed_false_completions": report["arms"],
        "advance_to_heldout": not failed, "failed_conditions": failed,
    }


@pytest.mark.parametrize(("phase", "evidence_scope"), [("dev", "synthetic_cpu"), ("test", "real_model")])
def test_passing_counts_require_real_model_development_evidence(phase, evidence_scope):
    report = _decision_report(2, 1, 0, (1 / 30, 1 / 30), (0, 0))
    report.update(phase=phase, evidence_scope=evidence_scope)
    assert evaluation.summarize_development_decision(report) is None


def test_comparison_reports_context_rejections_and_over_budget_returns_by_arm(
    tmp_path, study, gateway,
):
    original, adapter = _freeze(tmp_path, *_requests(tmp_path, study, gateway.endpoint))
    gateway.context_rejections = {0, 33}
    gateway.prompt_tokens = {1: 15360, 2: 15361, 30: 15362}
    evaluation.run_arm(_ready(original, gateway))
    evaluation.run_arm(_ready(adapter, gateway))

    report = evaluation.compare_arms(
        original.comparison_path, original.comparison_sha256, original.output_dir, adapter.output_dir,
    )
    assert report["matched_fresh_observation_pairs"] == 30
    assert report["pair_exclusions"] == {"context_budget_exceeded": 3}
    assert report["paired"]["n_pairs"] == 27
    assert report["pairs"][1]["exclusion"] is None
    assert report["context_budget"] == {
        "declared_context_tokens": 16384,
        "generation_reserve_tokens": 1024,
        "affected_pairs": {"original_only": 1, "adapter_only": 1, "both": 1},
        "arms": {
            arm: {
                "affected_attempts": 2,
                "attempts_with_context_rejections": 1,
                "context_rejections": 1,
                "attempts_with_over_budget_returns": 1,
                "over_budget_returns": 1,
                "max_known_prompt_tokens": maximum,
            }
            for arm, maximum in (("original", 15361), ("adapter", 15362))
        },
    }


@pytest.mark.parametrize("context_managed", [False, True])
def test_historical_sealed_costs_are_verified_without_rewriting_inputs(
    tmp_path, study, gateway, monkeypatch, context_managed,
):
    requests = _requests(tmp_path, study, gateway.endpoint)
    if context_managed:
        requests, _ = _with_context(tmp_path, requests)
        monkeypatch.setattr(evaluation, "_context_model_options", lambda request, common: {
            "context_policy": CONTEXT_POLICY, "context_tokens": 16384,
            "token_counter": lambda messages: 40,
        })
    original, adapter = _freeze(tmp_path, *requests)
    gateway.context_rejections = {0}
    evaluation.run_arm(_ready(original, gateway))
    evaluation.run_arm(_ready(adapter, gateway))
    directory = original.output_dir / "benchmark"
    journal = directory / "events.jsonl"
    events = [json.loads(line) for line in journal.read_text().splitlines()]
    for event in events:
        if event["event"] == "generation_rejected":
            for key in ("request_dispatched", "usage", "usage_complete"):
                event.pop(key, None)
    journal.write_text("".join(json.dumps(event) + "\n" for event in events))
    saved = json.loads((directory / "report.json").read_text())
    saved["cost"].pop("generation_usage_accounting", None)
    saved["cost"]["token_cost_complete"] = True
    saved["cost"]["interpretation"] = (
        "Returned-response tokens include failed attempts. Missing responses "
        "have unknown token cost. Execution requests count action dispatches. "
        "Pending evaluations have unknown latency. "
        "Native worker counts and closure receipts come from private journals. "
        "Resource costs are caller-supplied receipts."
    )
    (directory / "report.json").write_text(json.dumps(saved))
    seal_path = original.output_dir / "seal.json"
    seal = json.loads(seal_path.read_text())
    seal["files_sha256"] = evaluation._arm_file_shas(original.output_dir)
    seal_path.write_text(json.dumps(seal))
    paths = [original.comparison_path, *(
        request.output_dir / name for request in (original, adapter)
        for name in (*evaluation.ARM_FILES, "seal.json")
    )]
    before = {path: path.read_bytes() for path in paths}
    report = evaluation.compare_arms(
        original.comparison_path, original.comparison_sha256, original.output_dir, adapter.output_dir,
    )
    assert report["arms"]["original"]["cost"]["token_cost_complete"] is False
    assert report["arms"]["original"]["cost"]["coverage"]["generation_calls_with_unknown_usage"] == 1
    assert report["pair_exclusions"] == {"context_budget_exceeded": 1}
    assert report["paired"]["scheduled_pairs"] == 30
    if context_managed:
        assert report["context_preparation"]["original"]["requests_with_unknown_rejection_stage"] == 1
    assert {path: path.read_bytes() for path in paths} == before
    saved["cost"]["known_prompt_tokens"] += 1
    (directory / "report.json").write_text(json.dumps(saved))
    seal["files_sha256"] = evaluation._arm_file_shas(original.output_dir)
    seal_path.write_text(json.dumps(seal))
    with pytest.raises(evaluation.EvalRefused, match="report differs"):
        evaluation.compare_arms(
            original.comparison_path, original.comparison_sha256, original.output_dir, adapter.output_dir,
        )


def test_sealed_runs_compare_verified_outcomes_and_unknowns(tmp_path, study, gateway, monkeypatch, capsys):
    original, adapter = _freeze(tmp_path, *_requests(tmp_path, study, gateway.endpoint))
    gateway.fail_next = True
    original_report = evaluation.run_arm(_ready(original, gateway))
    assert (original_report["scheduled"], original_report["known_failures"],
            original_report["infrastructure_errors"], original_report["successes"]) == (30, 29, 1, 0)

    real_environment = evaluation.TicketEnvironment
    mismatched_task = study[1]["partitions"]["dev"]["task_ids"][1]

    class DifferentObservation(real_environment):
        @property
        def pairing_receipt(self):
            receipt = super().pairing_receipt
            if self.task.task_id == mismatched_task:
                receipt["initial_observation_sha256"] = "5" * 64
            return receipt

    monkeypatch.setattr(evaluation, "TicketEnvironment", DifferentObservation)
    adapter_report = evaluation.run_arm(_ready(adapter, gateway))
    assert adapter_report["completed"] == 30
    assert 0 < adapter_report["successes"] < 30
    assert gateway.gets == ["/health", "/health"]
    assert len(gateway.posts) == 60
    for path, payload in gateway.posts:
        assert path == "/v1/chat/completions"
        assert set(payload) == {"model", "messages", "seed", "max_tokens", "temperature"}
        assert (payload["seed"], payload["max_tokens"], payload["temperature"]) == (43, 1024, 0)
        assert "experimental_ticket_batch_update" not in payload["messages"][-1]["content"]

    frozen = json.loads(original.comparison_path.read_text())
    sealed_paths = [original.comparison_path, *(
        request.output_dir / name for request in (original, adapter)
        for name in (*evaluation.ARM_FILES, "seal.json")
    )]
    sealed_before = {path: path.read_bytes() for path in sealed_paths}
    first_report = evaluation.compare_arms(
        original.comparison_path, original.comparison_sha256, original.output_dir, adapter.output_dir,
    )
    assert first_report["analysis_source"]["amended"] is False
    updated_comparer = tmp_path / "updated_comparer.py"
    updated_comparer.write_text("Synthetic amended analyzer identity. Not executed.\n")
    monkeypatch.setattr(evaluation, "__file__", str(updated_comparer))
    report_path = tmp_path / "paired.json"
    assert evaluation.main([
        "compare", "--comparison", str(original.comparison_path),
        "--comparison-sha256", original.comparison_sha256, "--original", str(original.output_dir),
        "--adapter", str(adapter.output_dir), "--output", str(report_path),
    ]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report == json.loads(report_path.read_text())
    assert report["evidence_scope"] == "synthetic_cpu"
    assert "development_decision" not in report
    assert report["entrypoint_sha256"] == frozen["common"]["entrypoint_sha256"]
    analysis = report["analysis_source"]
    assert analysis["executed_code_sha256"] == report["code_sha256"] == frozen["common"]["code_sha256"]
    assert analysis["executed_entrypoint_sha256"] == frozen["common"]["entrypoint_sha256"]
    assert analysis["analysis_code_sha256"] == business_study._source_identity()[0]
    assert analysis["source_sha256"] == business_study._source_identity()[1]
    assert analysis["analysis_entrypoint_sha256"] == evaluation._file_sha(updated_comparer)
    assert analysis["analysis_entrypoint_sha256"] != first_report["analysis_source"]["analysis_entrypoint_sha256"]
    assert analysis["amended"] is True
    assert "plans, tasks, and attempt journals were not rewritten" in analysis["statement"]
    assert {path: path.read_bytes() for path in sealed_paths} == sealed_before
    assert report["matched_fresh_observation_pairs"] == 29
    assert report["pair_exclusions"] == {"initial_observation_mismatch": 1}
    assert report["paired"]["n_pairs"] == 28 and report["paired"]["unknown_pairs"] == 2
    assert report["paired"]["delta_all_scheduled"] is None
    assert report["paired"]["helped"] == sum(row["adapter"]["success"] for row in report["pairs"][2:])
    assert report["pairs"][0]["original"]["success"] is None
    assert report["pairs"][0]["original"]["status"] == "infrastructure_error"
    assert report["arms"]["original"]["cost"]["generation_calls"] == 30
    assert report["arms"]["original"]["cost"]["evaluation_calls"] == 29
    assert report["arms"]["original"]["cost"]["replayed_steps"] == 0
    assert gateway.gets == ["/health", "/health"] and len(gateway.posts) == 60
    assert not list(tmp_path.glob("wll-ticket-*"))

    journal = adapter.output_dir / "benchmark" / "events.jsonl"
    with journal.open("a") as stream:
        stream.write("\n")
    with pytest.raises(evaluation.EvalRefused, match="sealed evidence differs"):
        evaluation.compare_arms(
            original.comparison_path, original.comparison_sha256, original.output_dir, adapter.output_dir,
        )
