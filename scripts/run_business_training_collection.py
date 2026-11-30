"""Freeze and collect the frozen 120-task business training roster.

A thin entry point over ``wll.benchmark``. It verifies the frozen registry,
training collection, and protocol contract before any output or dispatch, binds
the plan to an explicit registered backend identity, and runs the existing
benchmark runner in fresh ticket environments. It never selects a task subset,
starts an inference service, or fabricates GPU cost.

Run with ``python3 -I scripts/run_business_training_collection.py`` from the
repository root. ``--freeze-only`` is CPU-only and stops after the plan freeze.

``--context-policy``, ``--context-policy-sha256`` and ``--tokenizer`` opt in to
observation-reference prompt preparation. The policy, local tokenizer asset
hashes and the collector source identity join the frozen plan. Without them the
plan and requests stay byte-identical to the legacy raw-history collection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.prepare_business_training import COLLECTION_VERSION, training_collection_plan
from wll import benchmark, business_study
from wll.business_scenarios import load_business_registry
from wll.model import LocalModel
from wll.prompt_context import context_model_options, load_context_policy
from wll.protocol import fingerprint
from wll.ticket_workflow import (
    DOCUMENT_INDEX_SHA256,
    TicketEnvironment,
    business_environment_registration,
    workflow_tool_schemas,
)

BLOCKED_EXIT = 3
ENDPOINT_PROBE_TIMEOUT_SECONDS = 5.0
HEALTH_SCHEMA = "wll-vllm-gateway-health-experimental-v1"
MODEL_REPO = "Qwen/Qwen3.5-9B"
GENERATION_FIELDS = {
    "max_steps", "max_tokens", "temperature", "request_timeout", "prompt_version", "json_output",
}
BUSINESS_FIELDS = {
    "max_actions", "max_requests", "request_timeout", "wall_seconds", "setup_seconds",
    "cleanup_seconds", "validation_seconds",
}


class CollectionRefused(Exception):
    """The collection did not start because a frozen input or the backend is not ready."""

    def __init__(self, code: str, reason: str):
        super().__init__(reason)
        self.code = code
        self.reason = reason


@dataclass(frozen=True)
class CollectionRequest:
    collection_path: str
    collection_sha256: str
    registry_path: str
    registry_sha256: str
    contract_path: str
    contract_sha256: str
    backend_path: str
    backend_sha256: str
    model_id: str
    plan_path: str
    endpoint: str | None = None
    output_dir: str | None = None
    work_dir: str | None = None
    freeze_only: bool = False
    context_policy_path: str | None = None
    context_policy_sha256: str | None = None
    tokenizer_path: str | None = None


def _frozen_json(path, expected_sha, *, label):
    try:
        value = json.loads(Path(path).read_text())
    except (OSError, ValueError) as error:
        raise CollectionRefused("missing_frozen_input", f"{label}: {error}") from None
    if type(value) is not dict:
        raise CollectionRefused("invalid_frozen_input", f"{label} is not a JSON object")
    if fingerprint(value) != expected_sha:
        raise CollectionRefused("changed_frozen_input", f"{label} does not match its SHA256")
    return value


def _sha256(value, *, label):
    if (type(value) is not str or len(value) != 64
            or any(char not in "0123456789abcdef" for char in value)):
        raise CollectionRefused("invalid_frozen_input", f"{label} is not a lowercase SHA256")


def _validate_contract(contract, registry, collection):
    """Bind the frozen contract to the active registry and collection identities."""
    if contract.get("role") != "protocol":
        raise CollectionRefused("protocol_contract_mismatch", "contract role is not protocol")
    if contract.get("active_registry_sha256") != registry.registry_sha256:
        raise CollectionRefused("protocol_contract_mismatch", "contract registry differs")
    if contract.get("active_data_plan_sha256") != collection["data_plan_sha256"]:
        raise CollectionRefused("protocol_contract_mismatch", "contract data plan differs")
    budgets = contract.get("fixed_budgets")
    required = {"generation", "business", "context_tokens"}
    if (type(budgets) is not dict or not required <= set(budgets)
            or set(budgets) - required - {"units"}):
        raise CollectionRefused("protocol_contract_mismatch", "contract budgets are missing")
    generation, business = budgets["generation"], budgets["business"]
    if type(generation) is not dict or set(generation) != GENERATION_FIELDS:
        raise CollectionRefused("protocol_contract_mismatch", "generation budget fields differ")
    if generation["json_output"] is not False:
        raise CollectionRefused("protocol_contract_mismatch", "collection requires JSON output off")
    if type(business) is not dict or set(business) != BUSINESS_FIELDS:
        raise CollectionRefused("protocol_contract_mismatch", "business budget fields differ")
    if type(budgets["context_tokens"]) is not int:
        raise CollectionRefused("protocol_contract_mismatch", "context budget is not an integer")
    execution = contract.get("execution")
    if type(execution) is not dict or type(execution.get("gpu_uuid")) is not str:
        raise CollectionRefused("protocol_contract_mismatch", "contract GPU identity is missing")
    return generation, business


def _validate_backend(backend, model_id, contract):
    """Require the explicit registered real-model health identity, not a CPU fixture."""
    if backend.get("model_repo") != MODEL_REPO or backend.get("kind") == "synthetic_cpu":
        raise CollectionRefused("backend_not_registered", "backend is not the declared real model")
    declared = backend.get("model_id")
    if declared is not None and declared != model_id:
        raise CollectionRefused("model_backend_mismatch", "backend model_id differs from --model")
    adapter = backend.get("adapter")
    if (type(adapter) is not dict
            or adapter.get("checkpoint_sha256") != business_study.CHECKPOINT_SHA256):
        raise CollectionRefused("backend_not_registered", "backend checkpoint differs")
    _sha256(backend.get("plan_sha256"), label="backend plan_sha256")
    if backend.get("gpu_uuid") != contract["execution"]["gpu_uuid"]:
        raise CollectionRefused("backend_not_registered", "backend GPU differs from the contract")
    return backend


def _context_policy(request, contract, generation, backend):
    """Return the opt-in frozen policy bound to this contract and backend, or None."""
    try:
        policy = load_context_policy(
            request.context_policy_path, request.context_policy_sha256, request.tokenizer_path,
            context_tokens=contract["fixed_budgets"]["context_tokens"],
            max_tokens=generation["max_tokens"], template=business_study.SERVING_TEMPLATE,
            model_repo=MODEL_REPO,
        )
    except ValueError as error:
        raise CollectionRefused("context_policy_not_verified", str(error)) from None
    if policy is not None and policy["tokenizer"]["revision"] != backend.get("revision"):
        raise CollectionRefused(
            "context_policy_not_verified", "context tokenizer revision differs from the backend",
        )
    return policy


def _source_identity():
    """Identify the executed wll package and this entry point for a new context plan."""
    return {
        "code_sha256": business_study._source_identity()[0],
        "entrypoint_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }


def preflight(request):
    """Validate every frozen input and build the exact 120-task plan without outcomes."""
    collection = _frozen_json(
        request.collection_path, request.collection_sha256, label="collection",
    )
    if collection.get("schema_version") != COLLECTION_VERSION:
        raise CollectionRefused("collection_not_frozen", "collection schema differs")
    try:
        registry = load_business_registry(request.registry_path, request.registry_sha256)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise CollectionRefused("registry_not_verified", str(error)) from None
    enabled = collection.get("experimental_batch_updates")
    if type(enabled) is not bool:
        raise CollectionRefused("collection_not_frozen", "batch capability choice is not explicit")
    try:
        expected = training_collection_plan(registry, experimental_batch_updates=enabled)
    except (ValueError, KeyError, TypeError) as error:
        raise CollectionRefused("collection_not_frozen", str(error)) from None
    if collection != expected:
        raise CollectionRefused(
            "collection_not_frozen", "collection membership or capability changed after freeze",
        )
    contract = _frozen_json(request.contract_path, request.contract_sha256, label="contract")
    generation, business = _validate_contract(contract, registry, collection)
    backend = _frozen_json(request.backend_path, request.backend_sha256, label="backend")
    _validate_backend(backend, request.model_id, contract)
    policy = _context_policy(request, contract, generation, backend)
    # Legacy calls pass neither key, so their plan and identity stay unchanged.
    context = {} if policy is None else {
        "context_management": policy, "source_identity": _source_identity(),
    }
    schemas = workflow_tool_schemas(experimental_batch_updates=enabled)
    try:
        registration = business_environment_registration(
            registry, registry_sha256=registry.registry_sha256,
            experimental_batch_updates=enabled, **business,
        )
    except (ValueError, TypeError) as error:
        raise CollectionRefused("collection_not_frozen", str(error)) from None
    if (registration["tool_schemas_sha256"] != fingerprint(schemas)
            or registration["document_index"]["index_sha256"] != DOCUMENT_INDEX_SHA256):
        raise CollectionRefused("collection_not_frozen", "environment tools or RAG differ")
    try:
        plan = benchmark.build_plan(
            collection["task_ids"], model_id=request.model_id,
            environment_id=registration["environment_id"], expected_backend=backend,
            seeds=collection["seeds"], split=collection["split"],
            excluded_scenarios=[
                *collection["excluded_dev_scenarios"], *collection["excluded_test_scenarios"],
            ],
            purpose="baseline_calibration", evidence_scope="real_model",
            max_steps=generation["max_steps"], max_tokens=generation["max_tokens"],
            temperature=generation["temperature"],
            request_timeout=generation["request_timeout"],
            prompt_version=generation["prompt_version"], json_output=generation["json_output"],
            **context,
        )
        # ``build_plan`` omits json_output when false. The frozen contract records
        # it explicitly, so keep the frozen plan byte-identical to that budget.
        plan["budget"]["json_output"] = generation["json_output"]
        benchmark.validate_plan(plan)
    except (ValueError, KeyError, TypeError) as error:
        raise CollectionRefused("plan_build_failed", str(error)) from None
    if plan["budget"] != generation:
        raise CollectionRefused("plan_build_failed", "frozen generation budget differs")
    scenarios = Counter(task_id.rsplit("_", 1)[0] for task_id in plan["task_ids"])
    excluded = set(collection["excluded_dev_scenarios"]) | set(collection["excluded_test_scenarios"])
    if (len(plan["task_ids"]) != collection["pilot_training_tasks"]
            or set(scenarios) != set(collection["allowed_train_scenarios"])
            or set(scenarios.values()) != {4}
            or plan["seeds"] != collection["seeds"]
            or set(scenarios) & excluded):
        raise CollectionRefused("collection_not_frozen", "plan roster differs from the frozen train set")
    _load_tasks(registry, plan, enabled)
    return plan, registry, enabled, backend, business


def _probe_backend(endpoint, model_id, expected_backend):
    """Bind the registered gateway health response to the frozen backend identity."""
    try:
        model = LocalModel(endpoint, model_id)
    except ValueError as error:
        raise CollectionRefused("invalid_endpoint", str(error)) from None
    url = urllib.parse.urlsplit(model.endpoint)._replace(path="/health").geturl()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=ENDPOINT_PROBE_TIMEOUT_SECONDS) as response:
            body = json.loads(response.read(1_000_001))
    except (urllib.error.URLError, OSError, ValueError) as error:
        raise CollectionRefused("model_backend_unavailable", f"{url}: {error}") from None
    if (type(body) is not dict
            or body.get("schema_version") != HEALTH_SCHEMA
            or body.get("ready") is not True or body.get("model") != model_id
            or type(body.get("backend")) is not dict
            or fingerprint(body["backend"]) != fingerprint(expected_backend)):
        raise CollectionRefused("model_backend_mismatch", f"registered gateway differs at {url}")
    return [model_id]


def _load_tasks(registry, plan, enabled):
    """Load public tasks with public schemas only, in the frozen collection order."""
    schemas = workflow_tool_schemas(experimental_batch_updates=enabled)
    try:
        available = {task.task_id: task for task in registry.tasks(plan["split"], tools=schemas)}
    except (ValueError, KeyError, TypeError) as error:
        raise CollectionRefused("registry_not_verified", str(error)) from None
    missing = [task_id for task_id in plan["task_ids"] if task_id not in available]
    if missing:
        raise CollectionRefused("collection_not_frozen", f"planned tasks are unavailable: {missing}")
    return [available[task_id] for task_id in plan["task_ids"]]


def _make_world_factory(registry, enabled, business, work_dir):
    def factory(task):
        return TicketEnvironment(
            task, registry=registry, registry_sha256=registry.registry_sha256,
            experimental_batch_updates=enabled, work_dir=work_dir, **business,
        )

    return factory


def _ensure_plan(plan_path, plan):
    """Reuse an existing identical freeze or write a new one; refuse any other plan."""
    path = Path(plan_path)
    if not path.parent.is_dir():
        raise CollectionRefused("invalid_output_path", f"{path.parent} is not a directory")
    if path.exists():
        saved = _frozen_json(path, fingerprint(plan), label="plan")
        if saved != plan:
            raise CollectionRefused("changed_frozen_input", "existing plan differs from the freeze")
        return fingerprint(plan)
    try:
        return benchmark.write_plan(path, plan)
    except FileExistsError:
        raise CollectionRefused("changed_frozen_input", "plan appeared during the freeze") from None
    except OSError as error:
        raise CollectionRefused("invalid_output_path", str(error)) from None
    except ValueError as error:
        raise CollectionRefused("plan_build_failed", str(error)) from None


def _summary(plan, request, registry, enabled, backend, plan_sha):
    scenarios = {task_id.rsplit("_", 1)[0] for task_id in plan["task_ids"]}
    return {
        "status": "frozen", "dispatch": False, "backend_verified_live": False,
        "collection_sha256": request.collection_sha256,
        "registry_sha256": registry.registry_sha256,
        "protocol_contract_sha256": request.contract_sha256,
        "model_id": request.model_id, "backend_file_sha256": request.backend_sha256,
        "environment_id": plan["environment_id"],
        "plan_path": str(request.plan_path), "plan_sha256": plan_sha,
        "split": plan["split"], "seeds": plan["seeds"],
        "task_count": len(plan["task_ids"]), "scenario_count": len(scenarios),
        "planned_attempts": len(plan["task_ids"]) * len(plan["seeds"]),
        "evidence_scope": plan["evidence_scope"], "harness_only": False,
        "json_output": plan["budget"]["json_output"],
        "experimental_batch_updates": enabled,
        "reference_plans_are_training_inputs": False,
        "model_repo": backend["model_repo"],
        **({} if "context_management" not in plan else {
            "context_policy_sha256": fingerprint(plan["context_management"]),
            "source_identity": plan["source_identity"],
        }),
    }


def run_collection(request):
    """Freeze the exact roster, then optionally dispatch the existing runner."""
    plan, registry, enabled, backend, business = preflight(request)
    if request.freeze_only:
        plan_sha = _ensure_plan(request.plan_path, plan)
        return _summary(plan, request, registry, enabled, backend, plan_sha)
    if not request.endpoint or not request.output_dir:
        raise CollectionRefused("invalid_output_path", "--endpoint and --output are required")
    output = Path(request.output_dir)
    if output.exists():
        raise CollectionRefused("output_exists", f"{output} already exists")
    if not output.parent.is_dir():
        raise CollectionRefused("invalid_output_path", f"{output.parent} is not a directory")
    if request.work_dir is not None and not Path(request.work_dir).is_dir():
        raise CollectionRefused("invalid_work_dir", f"{request.work_dir} is not a directory")
    if not Path(request.plan_path).parent.is_dir():
        raise CollectionRefused(
            "invalid_output_path", f"{Path(request.plan_path).parent} is not a directory",
        )
    context_options = {}
    if "context_management" in plan:
        try:
            context_options = context_model_options(
                plan["context_management"], request.tokenizer_path,
            )
        except ValueError as error:
            raise CollectionRefused("context_policy_not_verified", str(error)) from None
    served = _probe_backend(request.endpoint, request.model_id, plan["expected_backend"])
    plan_sha = _ensure_plan(request.plan_path, plan)
    tasks = _load_tasks(registry, plan, enabled)
    generation = plan["budget"]
    model = LocalModel(
        request.endpoint, plan["model_id"], max_tokens=generation["max_tokens"],
        temperature=generation["temperature"], timeout=generation["request_timeout"],
        json_output=generation["json_output"], **context_options,
    )
    report = benchmark.run_benchmark(
        plan, plan_sha, tasks, model,
        _make_world_factory(registry, enabled, business, request.work_dir),
        output=output,
    )
    result = _summary(plan, request, registry, enabled, backend, plan_sha)
    result.update({
        "status": "completed", "dispatch": True, "backend_verified_live": True,
        "endpoint": request.endpoint,
        "served_models": served, "output": str(output),
        "report_path": str(output / "report.json"),
        "report_status": report["run_status"],
        "scheduled": report["scheduled"], "attempted": report["attempted"],
        "completed": report["completed"], "successes": report["successes"],
        "known_failures": report["known_failures"],
        "infrastructure_errors": report["infrastructure_errors"],
        "interrupted_attempts": report["interrupted_attempts"],
        "unstarted": report["unstarted"], "unknown_outcomes": report["unknown_outcomes"],
        "success_bounds_all_scheduled": report["success_bounds_all_scheduled"],
        "calibration_gate_status": report["calibration_gate"]["status"],
        "calibration_gate_is_not_a_collection_criterion": True,
        "successful_first_attempts": report["successes"],
        "replay_required_before_training": True,
    })
    return result


def _request_from_args(args):
    return CollectionRequest(
        collection_path=args.collection,
        collection_sha256=args.collection_sha256,
        registry_path=args.business_registry,
        registry_sha256=args.business_registry_sha256,
        contract_path=args.protocol_contract,
        contract_sha256=args.protocol_contract_sha256,
        backend_path=args.backend_file,
        backend_sha256=args.backend_sha256,
        model_id=args.model,
        plan_path=args.plan,
        endpoint=args.endpoint,
        output_dir=args.output,
        work_dir=args.work_dir,
        freeze_only=args.freeze_only,
        context_policy_path=args.context_policy,
        context_policy_sha256=args.context_policy_sha256,
        tokenizer_path=args.tokenizer,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Freeze and collect the frozen 120-task business training roster.",
        allow_abbrev=False,
    )
    parser.add_argument("--collection", required=True)
    parser.add_argument("--collection-sha256", required=True)
    parser.add_argument("--business-registry", required=True)
    parser.add_argument("--business-registry-sha256", required=True)
    parser.add_argument("--protocol-contract", required=True)
    parser.add_argument("--protocol-contract-sha256", required=True)
    parser.add_argument("--backend-file", required=True)
    parser.add_argument("--backend-sha256", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--endpoint")
    parser.add_argument("--output")
    parser.add_argument("--work-dir")
    parser.add_argument("--context-policy", help="opt-in frozen context policy JSON")
    parser.add_argument("--context-policy-sha256", help="canonical fingerprint of the policy")
    parser.add_argument("--tokenizer", help="local tokenizer directory named by the policy")
    args = parser.parse_args(argv)
    if not args.freeze_only and (args.endpoint is None or args.output is None):
        parser.error("--endpoint and --output are required unless --freeze-only is set")
    request = _request_from_args(args)
    try:
        result = run_collection(request)
    except CollectionRefused as refusal:
        print(json.dumps({
            "status": "blocked", "code": refusal.code, "reason": refusal.reason,
            "collection_path": request.collection_path, "model_id": request.model_id,
            "plan_path": request.plan_path,
        }, ensure_ascii=False, allow_nan=False, sort_keys=True))
        return BLOCKED_EXIT
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
