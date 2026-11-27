"""Check aggregate-only API content and immutable snapshots at HTTP entry points."""

import json
import math
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest

from wll import cli, report_api
from wll.benchmark import synthetic_demo
from wll.report_api import create_app

pytest.importorskip("httpx")
TestClient = pytest.importorskip("fastapi.testclient").TestClient


def metric_samples(text):
    samples = {}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        name, value = line.split()
        assert name not in samples
        assert "{" not in name
        assert f"# TYPE {name} gauge\n" in text
        samples[name] = float(value)
    return samples


def test_api_serves_health_report_and_prometheus_without_private_journals(tmp_path):
    output = tmp_path / "demo"
    expected = synthetic_demo(output)
    with TestClient(create_app(output)) as client:
        health = client.get("/healthz")
        assert health.status_code == 200
        assert health.json()["evidence_scope"] == "synthetic_cpu"
        response = client.get("/v1/report")
        assert response.status_code == 200 and response.json() == expected
        metrics = client.get("/metrics")
        assert metrics.status_code == 200
        assert "wll_benchmark_synthetic_cpu 1\n" in metrics.text
        assert "wll_benchmark_token_cost_complete 0\n" in metrics.text
        assert "wll_benchmark_unknown_outcomes 1\n" in metrics.text
        samples = metric_samples(metrics.text)
        assert samples["wll_benchmark_generation_failures"] == 1
        assert samples["wll_benchmark_evaluation_call_accounting_complete"] == 1
        assert samples["wll_benchmark_environment_closure_records"] == expected["attempted"]
        assert samples["wll_benchmark_known_business_tool_calls"] == 0
        assert samples["wll_benchmark_known_native_api_invocations"] == 0
        assert math.isnan(samples["wll_benchmark_business_worker_cost_complete"])
        assert math.isnan(samples["wll_benchmark_native_worker_cost_complete"])
        for path in ("/episodes.jsonl", "/tasks.json", "/plan.json", "/events.jsonl"):
            assert client.get(path).status_code == 404
        assert client.post("/v1/report", json={"successes": 99}).status_code == 405


def test_api_snapshot_remains_bound_after_startup_and_rejects_tampered_runs(tmp_path):
    output = tmp_path / "demo"
    expected = synthetic_demo(output)
    app = create_app(output)
    with TestClient(app) as client:
        metrics = client.get("/metrics").content
        (output / "episodes.jsonl").write_text("tampered\n")
        assert client.get("/v1/report").json() == expected
        assert client.get("/metrics").content == metrics
    with pytest.raises(ValueError):
        create_app(output)


def test_ticket_report_path_exposes_business_closure_and_validation_costs(tmp_path):
    from wll.ticket_workflow import run_ticket_demo

    output = tmp_path / "ticket-demo"
    expected = run_ticket_demo(output)
    cost = expected["cost"]
    with TestClient(create_app(output)) as client:
        report = client.get("/v1/report")
        assert report.json() == expected
        response = client.get("/metrics")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/plain; version=0.0.4")
        samples = metric_samples(response.text)
        assert samples["wll_benchmark_synthetic_cpu"] == 1
        assert samples["wll_benchmark_token_cost_complete"] == 1
        assert samples["wll_benchmark_business_worker_cost_complete"] == 1
        assert samples["wll_benchmark_evaluation_call_accounting_complete"] == 1
        assert samples["wll_benchmark_attempted"] == expected["attempted"]
        assert samples["wll_benchmark_environment_closure_records"] == expected["attempted"]
        assert samples["wll_benchmark_environment_cost_records"] == expected["attempted"]
        for name in (
            "known_business_tool_calls", "execution_requests", "execution_transport_failures",
            "pending_execution_requests", "evaluation_calls", "evaluation_failures",
            "pending_evaluation_calls", "observed_generation_seconds", "observed_execution_seconds",
            "observed_evaluation_seconds", "observed_study_seconds",
            "observed_environment_closure_seconds", "observed_environment_validation_seconds",
        ):
            assert samples["wll_benchmark_" + name] == cost[name]
        for name in (
            "document_searches", "business_queries", "write_attempts", "committed_writes",
            "idempotent_retries", "tool_errors",
        ):
            assert samples["wll_benchmark_business_tools_" + name] == cost["business_tools"][name]
        assert cost["business_tools"]["document_searches"] > 0
        assert cost["business_tools"]["business_queries"] > 0
        assert cost["business_tools"]["write_attempts"] > cost["business_tools"]["committed_writes"] > 0
        assert cost["business_tools"]["tool_errors"] > 0
        assert cost["observed_environment_closure_seconds"] > 0
        assert cost["observed_environment_validation_seconds"] > 0
        rendered = report.text + response.text + client.get("/healthz").text
        for private in (
            "ticketdesk-routing_1", "Synthetic Cedar Works", "specialist.webhooks",
            "T-101", str(tmp_path),
        ):
            assert private not in rendered


@pytest.mark.parametrize("complete", [True, False, None])
def test_native_counts_and_nullable_cost_completeness_metrics(tmp_path, monkeypatch, complete):
    aggregate = synthetic_demo(tmp_path / "demo")
    aggregate["cost"].update({
        "known_native_api_invocations": 7,
        "known_native_upstream_requests": 11,
        "native_worker_cost_complete": complete,
        "business_worker_cost_complete": complete,
        "evaluation_call_accounting_complete": complete,
        "observed_environment_closure_seconds": 0.5,
        "observed_environment_validation_seconds": 0.25,
    })
    monkeypatch.setattr(report_api, "report_benchmark", lambda directory: aggregate)
    with TestClient(create_app(tmp_path / "demo")) as client:
        assert client.get("/v1/report").json() == aggregate
        samples = metric_samples(client.get("/metrics").text)
        assert samples["wll_benchmark_known_native_api_invocations"] == 7
        assert samples["wll_benchmark_known_native_upstream_requests"] == 11
        assert samples["wll_benchmark_observed_environment_closure_seconds"] == 0.5
        assert samples["wll_benchmark_observed_environment_validation_seconds"] == 0.25
        for name in (
            "native_worker_cost_complete", "business_worker_cost_complete",
            "evaluation_call_accounting_complete",
        ):
            sample = samples["wll_benchmark_" + name]
            if complete is None:
                assert math.isnan(sample)
            else:
                assert sample == int(complete)


def test_older_aggregate_without_worker_cost_fields_preserves_existing_metrics(tmp_path, monkeypatch):
    aggregate = {
        "schema_version": "wll-benchmark-report-v1", "evidence_scope": "synthetic_cpu",
        "plan_sha256": "a" * 64, "scheduled": 5, "completed": 4, "successes": 1,
        "unknown_outcomes": 1, "infrastructure_errors": 1,
        "uncommitted_episodes": 0, "false_completion_count": 1,
        "cost": {
            "generation_calls": 7, "evaluation_calls": 4, "pending_evaluation_calls": 0,
            "known_prompt_tokens": 60, "known_completion_tokens": 30, "token_cost_complete": False,
        },
    }
    monkeypatch.setattr(report_api, "report_benchmark", lambda directory: aggregate)
    with TestClient(create_app(tmp_path / "legacy")) as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/v1/report").json() == aggregate
        samples = metric_samples(client.get("/metrics").text)
        assert samples["wll_benchmark_scheduled"] == 5
        assert samples["wll_benchmark_successes"] == 1
        assert samples["wll_benchmark_generation_calls"] == 7
        assert samples["wll_benchmark_evaluation_calls"] == 4
        assert samples["wll_benchmark_known_prompt_tokens"] == 60
        assert samples["wll_benchmark_known_completion_tokens"] == 30
        assert samples["wll_benchmark_token_cost_complete"] == 0
        for name in (
            "attempted", "known_business_tool_calls", "known_native_api_invocations",
            "known_native_upstream_requests", "environment_closure_records", "environment_cost_records",
            "observed_environment_closure_seconds", "observed_environment_validation_seconds",
            "evaluation_call_accounting_complete", "native_worker_cost_complete",
            "business_worker_cost_complete", "business_tools_document_searches",
            "business_tools_write_attempts", "business_tools_committed_writes",
        ):
            assert math.isnan(samples["wll_benchmark_" + name])


@pytest.mark.parametrize("finished", [True, False])
def test_legacy_journal_validation_accounting_and_unknown_study_cost(tmp_path, finished):
    output = tmp_path / "legacy"
    expected = synthetic_demo(output)
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.pop("journal_version")
    manifest_path.write_text(json.dumps(manifest))
    events_path = output / "events.jsonl"
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    events[0].pop("journal_version")
    events = [event for event in events if event["event"] not in {
        "evaluation_started", "execution_started", "execution_finished", "environment_finished",
    }]
    if not finished:
        events.pop()
    events_path.write_text("".join(json.dumps(event) + "\n" for event in events))
    with TestClient(create_app(output)) as client:
        report = client.get("/v1/report").json()
        assert report["successes"] == expected["successes"]
        samples = metric_samples(client.get("/metrics").text)
        assert samples["wll_benchmark_evaluation_calls"] == expected["cost"]["evaluation_calls"]
        assert samples["wll_benchmark_evaluation_call_accounting_complete"] == int(finished)
        assert samples["wll_benchmark_environment_closure_records"] == 0
        assert samples["wll_benchmark_environment_cost_records"] == 0
        if finished:
            assert samples["wll_benchmark_observed_study_seconds"] == report["cost"]["observed_study_seconds"]
        else:
            assert math.isnan(samples["wll_benchmark_observed_study_seconds"])


def test_report_api_import_keeps_api_and_metrics_dependencies_optional():
    program = dedent("""
        import importlib.abc
        import sys

        optional_packages = {"fastapi", "uvicorn", "httpx", "prometheus_client"}

        class BlockOptionalPackages(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in optional_packages:
                    raise ModuleNotFoundError("optional API dependency blocked")

        sys.meta_path.insert(0, BlockOptionalPackages())
        from wll import report_api
        assert callable(report_api.create_app)
        assert not any(name.split(".")[0] in optional_packages for name in sys.modules)
    """)
    subprocess.run(
        [sys.executable, "-S", "-c", program], cwd=Path(__file__).resolve().parents[1],
        capture_output=True, text=True, check=True, timeout=10,
    )


def test_cli_reports_missing_fastapi_when_uvicorn_is_already_installed(monkeypatch, capsys):
    pytest.importorskip("uvicorn")
    monkeypatch.setitem(sys.modules, "fastapi", None)
    monkeypatch.setattr(sys, "argv", ["wll", "serve-report", "--run", "unused"])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
    assert "install the optional API dependencies" in capsys.readouterr().err
