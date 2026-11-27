"""Run the frozen business pilot against the registered loopback model endpoint.

A thin entry point over ``wll.business_study``. It reads only explicit frozen
inputs, refuses before any model call when the evidence is missing, changed, or
not model-ready, then dispatches the existing paired benchmark runner with
private controller callbacks. It never selects a task subset and never starts
an inference service.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from wll import benchmark, business_study
from wll.business_scenarios import load_business_registry
from wll.model import LocalModel
from wll.protocol import fingerprint
from wll.ticket_workflow import DOCUMENT_INDEX_SHA256, TicketEnvironment, workflow_tool_schemas

BLOCKED_EXIT = 3
ENDPOINT_PROBE_TIMEOUT_SECONDS = 5.0


class PilotRefused(Exception):
    """The pilot did not start because a frozen input or the backend is not ready."""

    def __init__(self, code: str, reason: str):
        super().__init__(reason)
        self.code = code
        self.reason = reason


@dataclass(frozen=True)
class PilotRequest:
    protocol_path: str
    protocol_sha256: str
    registry_path: str
    registry_sha256: str
    reference_audit: str
    backend_path: str
    backend_sha256: str
    control_equivalence_path: str
    control_equivalence_sha256: str
    model_id: str
    endpoint: str
    comparison_path: str
    output_dir: str
    phase: str = "pilot"
    evidence_scope: str = "real_model"
    work_dir: str | None = None
    resource_costs_file: str | None = None


def _frozen_json(path, expected_sha, *, label):
    try:
        value = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise PilotRefused("missing_frozen_input", f"{label}: {error}") from None
    if type(value) is not dict:
        raise PilotRefused("invalid_frozen_input", f"{label} is not a JSON object")
    if fingerprint(value) != expected_sha:
        raise PilotRefused("changed_frozen_input", f"{label} does not match its SHA256")
    return value


def _assert_full_partition(protocol, comparison):
    expected = protocol["partitions"][comparison["partition"]]
    for name in ("task_ids", "scenario_ids", "seeds"):
        if comparison[name] != expected[name]:
            raise PilotRefused(
                "incomplete_roster",
                f"comparison {name} differs from the frozen {comparison['partition']} partition",
            )


def preflight(request):
    """Validate every frozen input and build the candidate without reading outcomes."""
    try:
        protocol = business_study.load_protocol(request.protocol_path, request.protocol_sha256)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise PilotRefused("protocol_not_frozen", str(error)) from None
    backend = _frozen_json(request.backend_path, request.backend_sha256, label="backend")
    declared = backend.get("model_id")
    if declared is not None and declared != request.model_id:
        raise PilotRefused("model_backend_mismatch", "backend model_id differs from --model")
    equivalence = _frozen_json(
        request.control_equivalence_path, request.control_equivalence_sha256,
        label="control equivalence",
    )
    try:
        registry = load_business_registry(request.registry_path, request.registry_sha256)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise PilotRefused("registry_not_verified", str(error)) from None
    try:
        references = business_study.load_reference_checks(
            request.reference_audit, registry, protocol,
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise PilotRefused("reference_audit_not_model_ready", str(error)) from None
    schemas = {
        arm: workflow_tool_schemas(experimental_batch_updates=arm == "treatment")
        for arm in business_study.ARMS
    }
    try:
        tasks = {
            arm: registry.tasks(business_study.PHASES[request.phase], tools=schemas[arm])
            for arm in business_study.ARMS
        }
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise PilotRefused("registry_not_verified", str(error)) from None
    try:
        comparison = business_study.build_comparison(
            protocol, request.protocol_sha256, registry, tasks, schemas,
            phase=request.phase, model_id=request.model_id, expected_backend=backend,
            context_limit_tokens=protocol["budget"]["context_tokens"],
            reference_checks=references, control_equivalence=equivalence,
            public_reference_sha256=DOCUMENT_INDEX_SHA256,
            evidence_scope=request.evidence_scope,
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise PilotRefused("comparison_preflight_failed", str(error)) from None
    _assert_full_partition(protocol, comparison)
    return protocol, registry, tasks, comparison


def _probe_backend(endpoint, model_id, expected_backend):
    """Bind the existing registered gateway health response to the frozen backend."""
    try:
        model = LocalModel(endpoint, model_id)
    except ValueError as error:
        raise PilotRefused("invalid_endpoint", str(error)) from None
    url = urllib.parse.urlsplit(model.endpoint)._replace(path="/health").geturl()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=ENDPOINT_PROBE_TIMEOUT_SECONDS) as response:
            body = json.loads(response.read(1_000_001))
    except (urllib.error.URLError, OSError, ValueError) as error:
        raise PilotRefused("model_backend_unavailable", f"{url}: {error}") from None
    if (type(body) is not dict
            or body.get("schema_version") != "wll-vllm-gateway-health-experimental-v1"
            or body.get("ready") is not True or body.get("model") != model_id
            or type(body.get("backend")) is not dict
            or fingerprint(body["backend"]) != fingerprint(expected_backend)):
        raise PilotRefused("model_backend_mismatch", f"registered gateway differs at {url}")
    return [model_id]


def _make_model(comparison, endpoint):
    generation = comparison["budget"]["generation"]
    return LocalModel(
        endpoint, comparison["model_id"], max_tokens=generation["max_tokens"],
        temperature=generation["temperature"], timeout=generation["request_timeout"],
        json_output=generation["json_output"],
    )


def _make_world_factory(registry, budget, work_dir):
    def factory(task, arm):
        return TicketEnvironment(
            task, registry=registry, registry_sha256=registry.registry_sha256,
            experimental_batch_updates=arm == "treatment", work_dir=work_dir, **budget,
        )

    return factory


def _resource_costs(path, comparison):
    if path is None:
        return None
    try:
        rows = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise PilotRefused("invalid_resource_costs", str(error)) from None
    if type(rows) is not list:
        raise PilotRefused("invalid_resource_costs", "resource costs must be a JSON list")
    scheduled = set(business_study.schedule(comparison))
    costs = {}
    for row in rows:
        if type(row) is not dict or set(row) != {"pair_index", "arm", "gpu_seconds", "source"}:
            raise PilotRefused("invalid_resource_costs", "invalid resource cost row")
        key = (row["pair_index"], row["arm"])
        if key not in scheduled or key in costs:
            raise PilotRefused("invalid_resource_costs", "duplicated or unplanned resource receipt")
        costs[key] = {name: row[name] for name in ("gpu_seconds", "source")}
    return costs


def run_pilot(request):
    """Freeze the candidate after preflight, then run the existing paired runner."""
    for path in (request.comparison_path, request.output_dir):
        if Path(path).exists():
            raise PilotRefused("output_exists", f"{path} already exists")
        if not Path(path).parent.is_dir():
            raise PilotRefused("invalid_output_path", f"{Path(path).parent} is not a directory")
    if request.work_dir is not None and not Path(request.work_dir).is_dir():
        raise PilotRefused("invalid_work_dir", f"{request.work_dir} is not a directory")
    protocol, registry, tasks, comparison = preflight(request)
    served = _probe_backend(request.endpoint, request.model_id, comparison["expected_backend"])
    comparison_sha = business_study.freeze_comparison(request.comparison_path, comparison)
    model = _make_model(comparison, request.endpoint)
    report = business_study.run_comparison(
        request.comparison_path, comparison_sha, protocol, request.protocol_sha256,
        registry, tasks, model,
        _make_world_factory(registry, comparison["budget"]["business"], request.work_dir),
        output=request.output_dir,
        attest=lambda world: world.pairing_receipt,
        audit=lambda world: world.business_audit,
        resource_costs=_resource_costs(request.resource_costs_file, comparison),
    )
    audit = comparison["reference_audit"]
    return {
        "status": "completed",
        "phase": request.phase,
        "partition": comparison["partition"],
        "evidence_scope": request.evidence_scope,
        "harness_only": request.evidence_scope != "real_model",
        "protocol_sha256": request.protocol_sha256,
        "registry_sha256": request.registry_sha256,
        "reference_audit_checks_sha256": audit["checks_sha256"],
        "reference_tasks": audit["task_count"],
        "nonempty_families": len(audit["nonempty_witness_counts"]),
        "empty_tasks": audit["empty_tasks"],
        "code_sha256": comparison["code_sha256"],
        "control_tool_schemas_sha256": comparison["arms"]["control"]["tool_schemas_sha256"],
        "treatment_tool_schemas_sha256": comparison["arms"]["treatment"]["tool_schemas_sha256"],
        "model_id": request.model_id,
        "backend_file_sha256": request.backend_sha256,
        "endpoint": request.endpoint,
        "served_models": served,
        "planned_pairs": len(comparison["task_ids"]),
        "planned_attempts": 2 * len(comparison["task_ids"]),
        "planned_scenarios": len(comparison["scenario_ids"]),
        "comparison_path": str(request.comparison_path),
        "comparison_sha256": comparison_sha,
        "output": str(request.output_dir),
        "report_path": str(Path(request.output_dir) / "report.json"),
        "report_status": report["status"],
    }


def _request_from_args(args):
    return PilotRequest(
        protocol_path=args.protocol,
        protocol_sha256=args.protocol_sha256,
        registry_path=args.business_registry,
        registry_sha256=args.business_registry_sha256,
        reference_audit=args.reference_audit,
        backend_path=args.backend_file,
        backend_sha256=args.backend_sha256,
        control_equivalence_path=args.control_equivalence,
        control_equivalence_sha256=args.control_equivalence_sha256,
        model_id=args.model,
        endpoint=args.endpoint,
        comparison_path=args.comparison,
        output_dir=args.output,
        phase=args.phase,
        evidence_scope=args.evidence_scope,
        work_dir=args.work_dir,
        resource_costs_file=args.resource_costs_file,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Freeze and run the preregistered business comparison on a loopback endpoint.",
    )
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--business-registry", required=True)
    parser.add_argument("--business-registry-sha256", required=True)
    parser.add_argument("--reference-audit", required=True)
    parser.add_argument("--backend-file", required=True)
    parser.add_argument("--backend-sha256", required=True)
    parser.add_argument("--control-equivalence", required=True)
    parser.add_argument("--control-equivalence-sha256", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--comparison", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--phase", choices=sorted(business_study.PHASES), default="pilot")
    parser.add_argument("--evidence-scope", choices=sorted(benchmark.SCOPES), default="real_model")
    parser.add_argument("--work-dir")
    parser.add_argument("--resource-costs-file")
    request = _request_from_args(parser.parse_args(argv))
    try:
        result = run_pilot(request)
    except PilotRefused as refusal:
        print(json.dumps({
            "status": "blocked", "code": refusal.code, "reason": refusal.reason,
            "phase": request.phase, "endpoint": request.endpoint,
            "model_id": request.model_id, "comparison_path": request.comparison_path,
            "output": request.output_dir,
        }, ensure_ascii=False, allow_nan=False, sort_keys=True))
        return BLOCKED_EXIT
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
