"""Serve one recomputed aggregate report as an immutable local API snapshot."""

import json

from .benchmark import report_benchmark


def create_app(run_directory):
    from fastapi import FastAPI
    from fastapi.responses import Response

    report = report_benchmark(run_directory)
    snapshot = json.dumps(report, ensure_ascii=False, allow_nan=False).encode("utf-8")
    cost = report["cost"]
    metrics = {
        "scheduled": report["scheduled"],
        "completed": report["completed"],
        "successes": report["successes"],
        "unknown_outcomes": report["unknown_outcomes"],
        "infrastructure_errors": report["infrastructure_errors"],
        "uncommitted_episodes": report["uncommitted_episodes"],
        "false_completion_count": report["false_completion_count"],
        "generation_calls": cost["generation_calls"],
        "evaluation_calls": cost["evaluation_calls"],
        "pending_evaluation_calls": cost["pending_evaluation_calls"],
        "known_prompt_tokens": cost["known_prompt_tokens"],
        "known_completion_tokens": cost["known_completion_tokens"],
        "token_cost_complete": int(cost["token_cost_complete"]),
        "synthetic_cpu": int(report["evidence_scope"] == "synthetic_cpu"),
    }
    metrics["attempted"] = report.get("attempted")
    metrics.update({
        name: cost.get(name)
        for name in (
            "generation_failures", "generation_rejections", "pending_generation_calls",
            "evaluation_failures", "execution_requests", "execution_transport_failures",
            "pending_execution_requests", "environment_closure_records", "environment_cost_records",
            "known_native_api_invocations", "known_native_upstream_requests",
            "known_business_tool_calls", "observed_generation_seconds", "observed_execution_seconds",
            "observed_evaluation_seconds", "observed_study_seconds",
            "observed_environment_closure_seconds", "observed_environment_validation_seconds",
        )
    })
    business_tools = cost.get("business_tools", {})
    metrics.update({
        "business_tools_" + name: business_tools.get(name)
        for name in (
            "document_searches", "business_queries", "write_attempts", "committed_writes",
            "idempotent_retries", "tool_errors",
        )
    })
    for name in (
        "evaluation_call_accounting_complete", "native_worker_cost_complete",
        "business_worker_cost_complete",
    ):
        value = cost.get(name)
        metrics[name] = int(value) if value is not None else None
    lines = []
    for name, value in metrics.items():
        metric = "wll_benchmark_" + name
        sample = "NaN" if value is None else str(value)
        lines.extend([f"# TYPE {metric} gauge", f"{metric} {sample}"])
    exposition = ("\n".join(lines) + "\n").encode("ascii")
    app = FastAPI(title="Workflow Learning Lab evaluation report", version="1")

    @app.get("/healthz")
    def health():
        return {
            "status": "ok", "report_loaded": True, "evidence_scope": report["evidence_scope"],
            "plan_sha256": report["plan_sha256"],
        }

    @app.get("/v1/report", response_class=Response)
    def report_snapshot():
        return Response(snapshot, media_type="application/json")

    @app.get("/metrics", response_class=Response)
    def prometheus_metrics():
        return Response(exposition, media_type="text/plain; version=0.0.4")

    return app
