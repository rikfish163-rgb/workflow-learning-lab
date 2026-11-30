"""Freeze, run, and compare whole-partition first attempts with batch tools off.

Use "python3 -m scripts.run_business_adapter_evaluation --help" from the repo.
Freeze both serving registrations before running either arm. A registration with
kind "verified_registration_only" can be rebound to the matching live backend.
Pass canonical JSON fingerprints from wll.protocol.fingerprint for the input
SHA256 flags. The comparison command reads the sealed run directories on CPU.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from urllib.parse import urlsplit

from wll import benchmark, business_study, study_analysis
from wll.business_scenarios import BusinessRegistry, load_business_registry
from wll.model import LocalModel
from wll.prompt_context import context_model_options, load_context_policy
from wll.protocol import Task, fingerprint
from wll.ticket_workflow import (
    DOCUMENT_INDEX_SHA256,
    TicketEnvironment,
    business_environment_registration,
    workflow_tool_schemas,
)

ARMS = ("original", "adapter")
PHASES = ("dev", "test", *business_study.PHASES)
MODEL_REPO = "Qwen/Qwen3.5-9B"
REGISTRATION_ONLY = "verified_registration_only"
EVIDENCE_SCOPE = "real_model"
HEALTH_SCHEMA = "wll-vllm-gateway-health-experimental-v1"
COMPARISON_SCHEMA = "wll-business-adapter-comparison-v1"
ARM_SCHEMA = "wll-business-adapter-arm-v1"
SEAL_SCHEMA = "wll-business-adapter-arm-seal-v1"
REPORT_SCHEMA = "wll-business-adapter-report-v1"
# Raw checkpoint registration digest recorded by repair-20261127-state.json.
ADAPTER_CHECKPOINT_SHA256 = "ac685b2eb48d443f1a93027f218c5d99fa3fb002163cb1d8a03af9945d2ef8b6"
CHECKPOINTS = {"original": business_study.CHECKPOINT_SHA256, "adapter": ADAPTER_CHECKPOINT_SHA256}
ARM_FILES = ("binding.json", *(
    f"benchmark/{name}" for name in (
        "manifest.json", "plan.json", "tasks.json", "report.json",
        "events.jsonl", "steps.jsonl", "episodes.jsonl",
    )
))
SERVING_FIELDS = ("model_repo", "revision", "assets_sha256", "recipe", "releases", "source_sha256")


class EvalRefused(ValueError):
    """An input or receipt could not support the evaluation."""


@dataclass(frozen=True)
class EvalRequest:
    protocol_path: Path | str
    protocol_sha256: str
    registry_path: Path | str
    registry_sha256: str
    phase: str
    arm: str
    backend_path: Path | str
    backend_sha256: str
    model_id: str
    endpoint: str
    output_dir: Path | str | None = None
    work_dir: Path | str | None = None
    comparison_path: Path | str | None = None
    comparison_sha256: str | None = None
    context_policy_path: Path | str | None = None
    context_policy_sha256: str | None = None
    tokenizer_path: Path | str | None = None


@dataclass(frozen=True)
class _Study:
    common: dict
    registry: BusinessRegistry
    tasks: tuple[Task, ...]
    registration: dict


def _require(condition, message):
    if not condition:
        raise EvalRefused(message)


def _is_sha(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _file_sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read_object(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    _require(type(value) is dict, f"{path} must contain a JSON object")
    return value


def _frozen_object(path, sha, label):
    value = _read_object(path)
    _require(fingerprint(value) == sha, f"{label} differs from its frozen SHA256")
    return value


def _context_policy(request, budget):
    try:
        return load_context_policy(
            request.context_policy_path, request.context_policy_sha256, request.tokenizer_path,
            context_tokens=budget["context_tokens"], max_tokens=budget["generation"]["max_tokens"],
            template=business_study.SERVING_TEMPLATE, model_repo=MODEL_REPO,
        )
    except ValueError as error:
        raise EvalRefused(str(error)) from None


def _context_model_options(request, common):
    policy = common.get("context_management")
    if policy is None:
        return {}
    try:
        return context_model_options(policy, request.tokenizer_path)
    except ValueError as error:
        raise EvalRefused(str(error)) from None


def _study(request):
    phase = business_study.PHASES.get(request.phase, request.phase)
    _require(phase in ("dev", "test"), "phase must select the full dev or test partition")
    protocol = business_study.load_protocol(request.protocol_path, request.protocol_sha256)
    registry = load_business_registry(request.registry_path, request.registry_sha256)
    frozen = registry.registration
    _, membership = business_study._family_membership(frozen["plan"])
    _require(
        frozen["plan_sha256"] == protocol["family_freeze_sha256"]
        and frozen["plan"]["source_rules"] == protocol["source_rules"]
        and membership == protocol["partitions"],
        "registry partition membership differs from the protocol",
    )
    _require(
        protocol["original_family_freeze_sha256"] == business_study.ORIGINAL_DATA_PLAN_SHA256
        and frozen["sources_sha256"] == business_study.SOURCE_MANIFEST_SHA256,
        "evaluation requires the original business family and source freezes",
    )
    amendment = protocol["amendment"]
    if amendment is not None:
        active = amendment.get("reference_record", amendment["record"])
        _require(active["registry_sha256"] == registry.registry_sha256,
                 "registry differs from the active protocol amendment")

    partition = protocol["partitions"][phase]
    schemas = workflow_tool_schemas(experimental_batch_updates=False)
    tasks = registry.tasks(phase, tools=schemas)
    registration = business_environment_registration(
        registry, registry_sha256=registry.registry_sha256,
        experimental_batch_updates=False, **protocol["budget"]["business"],
    )
    _require(
        [task.task_id for task in tasks] == partition["task_ids"]
        and list(dict.fromkeys(task.scenario_id for task in tasks)) == partition["scenario_ids"]
        and all(task.split == phase for task in tasks),
        "loaded task roster differs from the protocol",
    )
    _require(
        fingerprint(schemas) == registration["tool_schemas_sha256"]
        == protocol["baseline"]["control_tool_schemas_sha256"]
        and registration["document_index"]["index_sha256"] == DOCUMENT_INDEX_SHA256,
        "single-operation tools or public references differ from their registration",
    )
    excluded = set(protocol["known_exposed_scenarios"])
    for name, roster in membership.items():
        if name != phase:
            excluded.update(roster["scenario_ids"])
    common = {
        "protocol_sha256": request.protocol_sha256, "registry_sha256": request.registry_sha256,
        "study_id": protocol["study_id"], "phase": phase, "evidence_scope": EVIDENCE_SCOPE,
        **partition,
        "excluded_scenarios": sorted(excluded), "budget": protocol["budget"],
        "experimental_batch_updates": False,
        "environment_id": registration["environment_id"],
        "tool_schemas_sha256": registration["tool_schemas_sha256"],
        "public_reference_sha256": DOCUMENT_INDEX_SHA256,
        "initial_business_data_sha256": {
            task.task_id: fingerprint(registry.case_for_task(task.task_id).initial_data)
            for task in tasks
        },
        "task_metadata_sha256": fingerprint([asdict(task) for task in tasks]),
        "code_sha256": business_study._source_identity()[0],
        "entrypoint_sha256": _file_sha(__file__),
    }
    context = _context_policy(request, common["budget"])
    if context is not None:
        common["context_management"] = context
    return _Study(common, registry, tasks, registration)


def _selection(backend, arm, model_id, endpoint):
    _require(arm in ARMS, "arm must be original or adapter")
    endpoint = LocalModel(endpoint, model_id).endpoint
    parsed = urlsplit(endpoint)
    _require(parsed.path == "/v1" and parsed.port is not None,
             "endpoint must be an explicit loopback HTTP port ending in /v1")
    adapter = backend.get("adapter")
    _require(
        bool(model_id) and backend.get("model_id") == model_id
        and backend.get("model_repo") == MODEL_REPO
        and backend.get("kind") != "synthetic_cpu"
        and _is_sha(backend.get("plan_sha256"))
        and type(backend.get("gpu_uuid")) is str and bool(backend["gpu_uuid"])
        and type(adapter) is dict and adapter.get("checkpoint_sha256") == CHECKPOINTS[arm],
        f"{arm} backend does not bind the selected model, serving plan, GPU, and checkpoint",
    )
    return {
        "model_id": model_id, "endpoint": endpoint, "model_repo": MODEL_REPO,
        "plan_sha256": backend["plan_sha256"], "gpu_uuid": backend["gpu_uuid"],
        "checkpoint_sha256": adapter["checkpoint_sha256"],
    }


def _serving_configuration(backend, budget):
    worker = backend.get("worker")
    sources = backend.get("source_sha256")
    _require(
        type(worker) is dict and worker.get("plan_sha256") == backend["plan_sha256"]
        and all(worker.get(name) is True for name in (
            "model_loaded", "kv_cache_initialized", "adapter_loaded", "warmup_completed",
        ))
        and worker.get("shutdown_completed") is False
        and fingerprint(worker) == backend.get("worker_receipt_sha256")
        and type(sources) is dict and bool(sources) and all(_is_sha(sha) for sha in sources.values())
        and fingerprint(sources) == backend.get("source_fingerprint_sha256"),
        "backend lacks matching ready worker and serving source receipts",
    )
    recipe = backend.get("recipe")
    gateway = recipe.get("gateway") if type(recipe) is dict else None
    _require(
        type(gateway) is dict and gateway.get("max_context") == budget["context_tokens"]
        and gateway.get("max_output_tokens") == budget["generation"]["max_tokens"]
        and _is_sha(backend.get("assets_sha256"))
        and type(backend.get("revision")) is str and bool(backend["revision"])
        and type(backend.get("releases")) is dict and bool(backend["releases"]),
        "backend base snapshot, serving configuration, or context and output budgets differ",
    )
    _runtime_identity(backend)
    return {name: backend[name] for name in SERVING_FIELDS}


def _runtime_identity(backend):
    receipt = backend.get("runtime_receipt_sha256")
    environment = backend.get("runtime_environment")
    _require(_is_sha(receipt) and "runtime_environment" in backend
             and (environment is None or type(environment) is dict),
             "backend serving runtime identity is incomplete")
    return receipt, environment


def _prepare_backend(request, common):
    backend = _frozen_object(request.backend_path, request.backend_sha256, "backend")
    selected = _selection(backend, request.arm, request.model_id, request.endpoint)
    registration_only = backend.get("kind") == REGISTRATION_ONLY
    configuration = None if registration_only else _serving_configuration(backend, common["budget"])
    context = common.get("context_management")
    if context is not None and not registration_only:
        _require(context["tokenizer"]["revision"] == backend["revision"],
                 "context tokenizer revision differs from the serving snapshot")
    return backend, {
        "selection": selected, "backend_sha256": request.backend_sha256,
        "registration_only": registration_only, "serving_configuration": configuration,
    }


def preflight(request: EvalRequest) -> dict:
    """Read frozen inputs and describe the arm without probing or writing."""
    study = _study(request)
    _, binding = _prepare_backend(request, study.common)
    return {
        "status": "preflight_passed", "dispatch": False, "backend_verified_live": False,
        "arm": request.arm, **study.common, "backend_binding": binding,
        "planned_attempts": len(study.tasks) * len(study.common["seeds"]),
    }


def _development_admission(original, bindings, comparison_path, comparison_sha256, original_dir, adapter_dir):
    _require(all((comparison_path, comparison_sha256, original_dir, adapter_dir)),
             "held-out freeze requires the frozen development comparison, SHA256, and both sealed arms")
    development = _load_comparison(comparison_path, comparison_sha256)
    expected = _study(replace(original, phase="dev")).common
    _require(development["common"] == expected, "development roster or frozen evaluation controls differ")
    for arm in ARMS:
        previous = development["arms"][arm]["selection"]
        selected = bindings[arm]["selection"]
        _require(all(previous[key] == selected[key] for key in ("model_repo", "model_id", "checkpoint_sha256")),
                 f"{arm} model differs from development")
    report = compare_arms(comparison_path, comparison_sha256, original_dir, adapter_dir)
    decision = report.get("development_decision")
    _require(decision is not None and decision["advance_to_heldout"] is True,
             "held-out freeze requires a passing real-model development decision")
    return {
        "comparison_sha256": comparison_sha256, "report_sha256": fingerprint(report),
        "decision": decision, "serving_configuration_sha256": report["serving_configuration_sha256"],
    }


def _check_admitted_backend(admission, backend, binding):
    _require(type(admission) is dict and _is_sha(admission.get("comparison_sha256"))
             and _is_sha(admission.get("report_sha256")) and type(admission.get("decision")) is dict
             and admission["decision"].get("advance_to_heldout") is True,
             "held-out dispatch requires a freeze with passing development evidence")
    identity = fingerprint([binding["serving_configuration"], _runtime_identity(backend)])
    _require(admission.get("serving_configuration_sha256") == identity,
             "held-out serving configuration or runtime differs from development")


def freeze_comparison(original: EvalRequest, adapter: EvalRequest, path: Path | str, *,
                      development_comparison=None, development_comparison_sha256=None,
                      development_original=None, development_adapter=None) -> str:
    """Seal both selections and require computed development admission for held-out work."""
    _require((original.arm, adapter.arm) == ARMS, "freeze requires original and adapter requests")
    first, second = _study(original), _study(adapter)
    _require(first.common == second.common, "arms have different frozen evaluation inputs")
    prepared = {request.arm: _prepare_backend(request, first.common)
                for request in (original, adapter)}
    bindings = {arm: binding for arm, (_, binding) in prepared.items()}
    _validate_selections(bindings)
    ready_runtimes = [_runtime_identity(backend) for backend, binding in prepared.values()
                      if not binding["registration_only"]]
    _require(len(ready_runtimes) < 2 or ready_runtimes[0] == ready_runtimes[1],
             "arms differ in serving runtime")
    comparison = {"schema_version": COMPARISON_SCHEMA, "common": first.common, "arms": bindings}
    evidence = (development_comparison, development_comparison_sha256, development_original, development_adapter)
    if first.common["phase"] == "test":
        admission = _development_admission(original, bindings, *evidence)
        for backend, binding in prepared.values():
            if not binding["registration_only"]:
                _check_admitted_backend(admission, backend, binding)
        comparison["development_admission"] = admission
    else:
        _require(all(value is None for value in evidence), "development evidence applies only to held-out freezes")
    benchmark._write_new_json(path, comparison)
    return fingerprint(comparison)


def _validate_selections(bindings):
    _require(type(bindings) is dict and set(bindings) == set(ARMS),
             "comparison requires both backend bindings")
    for arm, binding in bindings.items():
        selected = binding["selection"]
        _require(selected["checkpoint_sha256"] == CHECKPOINTS[arm]
                 and selected["model_repo"] == MODEL_REPO and _is_sha(selected["plan_sha256"])
                 and _is_sha(binding["backend_sha256"])
                 and type(binding["registration_only"]) is bool
                 and (binding["serving_configuration"] is None) == binding["registration_only"],
                 f"invalid frozen {arm} backend binding")
    left, right = (bindings[arm]["selection"] for arm in ARMS)
    _require(left["plan_sha256"] != right["plan_sha256"] and left["model_id"] != right["model_id"],
             "both arms must select distinct serving plans and model IDs")
    known_configurations = [binding["serving_configuration"] for binding in bindings.values()
                            if binding["serving_configuration"] is not None]
    _require(len(known_configurations) < 2 or known_configurations[0] == known_configurations[1],
             "arms differ in base snapshot, serving code, or serving configuration")


def _load_comparison(path, sha):
    _require(path is not None and _is_sha(sha), "supply the frozen comparison path and SHA256")
    comparison = _frozen_object(path, sha, "comparison")
    _require(comparison.get("schema_version") == COMPARISON_SCHEMA, "invalid adapter comparison")
    _validate_selections(comparison["arms"])
    return comparison


def _bound_backend(comparison, arm, binding):
    frozen = comparison["arms"][arm]
    _require(not binding["registration_only"], "registration-only backend cannot dispatch")
    _require(frozen["selection"] == binding["selection"],
             f"{arm} backend does not match the selected serving registration")
    _require(frozen["registration_only"] or frozen["backend_sha256"] == binding["backend_sha256"],
             f"{arm} ready backend differs from the frozen backend")
    for candidate in comparison["arms"].values():
        configuration = candidate["serving_configuration"]
        _require(configuration is None or configuration == binding["serving_configuration"],
                 "backend differs from the frozen base snapshot, serving code, or configuration")


class _RejectRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _expected_health(selection, backend, budget):
    return {
        "schema_version": HEALTH_SCHEMA, "ready": True, "model": selection["model_id"],
        "plan_sha256": selection["plan_sha256"], "source_sha256": backend["source_fingerprint_sha256"],
        "worker_receipt_sha256": backend["worker_receipt_sha256"], "backend": backend,
        "max_context": budget["context_tokens"], "max_output_tokens": budget["generation"]["max_tokens"],
        "request_timeout_seconds": backend["recipe"]["gateway"]["request_timeout_seconds"],
    }


def _model_and_health(selection, backend, budget, *, context_options=None):
    generation = budget["generation"]
    model = LocalModel(
        selection["endpoint"], selection["model_id"], max_tokens=generation["max_tokens"],
        temperature=generation["temperature"], timeout=generation["request_timeout"],
        json_output=generation["json_output"],
        **(context_options or {}),
    )
    model.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _RejectRedirect())
    url = urlsplit(model.endpoint)._replace(path="/health").geturl()
    try:
        with model.opener.open(url, timeout=5) as response:
            raw = response.read(1_000_001)
        _require(len(raw) <= 1_000_000, "gateway health receipt exceeds the size limit")
        health = json.loads(raw)
    except (OSError, ValueError) as error:
        raise EvalRefused(f"gateway health unavailable at {url} ({error})") from None
    expected = _expected_health(selection, backend, budget)
    _require(type(health) is dict and fingerprint({name: health.get(name) for name in expected})
             == fingerprint(expected), f"live gateway health differs from the frozen backend at {url}")
    return model, expected


def _plan(common, selection, backend):
    plan = benchmark.build_plan(
        common["task_ids"], model_id=selection["model_id"], environment_id=common["environment_id"],
        expected_backend=backend, seeds=common["seeds"], split=common["phase"],
        excluded_scenarios=common["excluded_scenarios"], purpose="first_attempt_comparison",
        evidence_scope=common["evidence_scope"], **common["budget"]["generation"],
        context_management=common.get("context_management"),
    )
    plan["budget"] = common["budget"]["generation"]
    return plan


def _world_factory(study, work_dir):
    common, registry = study.common, study.registry
    seen_instances = set()

    def fresh(task):
        world = TicketEnvironment(
            task, registry=registry, registry_sha256=registry.registry_sha256,
            experimental_batch_updates=False, work_dir=work_dir, **common["budget"]["business"],
        )
        # The existing measurement wrapper uses "control" for single-operation tools.
        return business_study._MeasuredWorld(
            world, lambda env: env.pairing_receipt, lambda env: env.business_audit, seen_instances,
            common["initial_business_data_sha256"][task.task_id], common["code_sha256"],
            common["budget"]["business"], common["public_reference_sha256"],
            study.registration, "control",
        )

    return fresh


def _arm_file_shas(directory):
    return {name: _file_sha(directory / name) for name in ARM_FILES}


def _seal_arm(output, request):
    benchmark._write_new_json(output / "seal.json", {
        "schema_version": SEAL_SCHEMA, "arm": request.arm,
        "comparison_sha256": request.comparison_sha256,
        "files_sha256": _arm_file_shas(output),
    })


def run_arm(request: EvalRequest) -> dict:
    """Run every frozen task and seed once through a confirmed live gateway."""
    study = _study(request)
    backend, binding = _prepare_backend(request, study.common)
    _require(not binding["registration_only"], "registration-only backend cannot dispatch")
    comparison = _load_comparison(request.comparison_path, request.comparison_sha256)
    _require(comparison["common"] == study.common, "evaluation inputs changed after freeze")
    _bound_backend(comparison, request.arm, binding)
    if study.common["phase"] == "test":
        _check_admitted_backend(comparison.get("development_admission"), backend, binding)
    _require(request.output_dir is not None, "arm output directory is required")
    output = Path(request.output_dir)
    _require(not output.exists() and output.parent.is_dir(),
             "arm output must be new with an existing parent directory")
    _require(request.work_dir is None or Path(request.work_dir).is_dir(),
             "world work directory must already exist")
    plan = _plan(study.common, binding["selection"], backend)
    plan_sha = fingerprint(plan)
    model, health = _model_and_health(
        binding["selection"], backend, study.common["budget"],
        context_options=_context_model_options(request, study.common),
    )
    output.mkdir(mode=0o700)
    benchmark._write_new_json(output / "binding.json", {
        "schema_version": ARM_SCHEMA, "arm": request.arm,
        "comparison_sha256": request.comparison_sha256, "plan_sha256": plan_sha,
        "binding": binding, "health": health, "health_verified_epoch": time.time(),
    })
    run_dir = output / "benchmark"
    try:
        report = benchmark.run_benchmark(
            plan, plan_sha, study.tasks, model, _world_factory(study, request.work_dir),
            output=run_dir,
        )
    except (KeyboardInterrupt, SystemExit) as interrupted:
        try:
            report = benchmark.report_benchmark(run_dir)
            report_path = run_dir / "report.json"
            if report_path.exists():
                _require(fingerprint(_read_object(report_path)) == fingerprint(report),
                         "saved report differs from the interrupted journal")
            else:
                benchmark._write_new_json(report_path, report)
            _seal_arm(output, request)
        except (OSError, ValueError) as error:
            interrupted.add_note(f"Interrupted arm could not be sealed: {error}")
        raise
    _seal_arm(output, request)
    return report


def _read_arm(comparison, comparison_sha, arm, directory):
    directory = Path(directory)
    seal = _read_object(directory / "seal.json")
    _require(seal == {
        "schema_version": SEAL_SCHEMA, "arm": arm, "comparison_sha256": comparison_sha,
        "files_sha256": _arm_file_shas(directory),
    }, f"{arm} sealed evidence differs")
    common = comparison["common"]
    run_dir = directory / "benchmark"
    record = _read_object(directory / "binding.json")
    plan = _read_object(run_dir / "plan.json")
    backend = plan["expected_backend"]
    selected = _selection(backend, arm, plan["model_id"], record["binding"]["selection"]["endpoint"])
    binding = {
        "selection": selected, "backend_sha256": fingerprint(backend),
        "registration_only": backend.get("kind") == REGISTRATION_ONLY,
        "serving_configuration": _serving_configuration(backend, common["budget"]),
    }
    _bound_backend(comparison, arm, binding)
    _require(record.get("schema_version") == ARM_SCHEMA and record.get("arm") == arm
             and record.get("comparison_sha256") == comparison_sha and record.get("binding") == binding
             and fingerprint(record.get("health")) == fingerprint(_expected_health(selected, backend, common["budget"]))
             and record.get("plan_sha256") == fingerprint(plan)
             and plan == _plan(common, selected, backend), f"{arm} run binding or plan differs")
    manifest = _read_object(run_dir / "manifest.json")
    _require(manifest["code_sha256"] == common["code_sha256"]
             and manifest["task_metadata_sha256"] == common["task_metadata_sha256"]
             and manifest["journal_version"] == benchmark.JOURNAL_VERSION,
             f"{arm} code, public tasks, or journal format differs")
    report = benchmark.report_benchmark(run_dir)
    saved = _read_object(run_dir / "report.json")
    events = study_analysis._journal(run_dir / "events.jsonl")
    snapshot = {**report, "cost": benchmark._snapshot_cost(report["cost"], saved["cost"], events)}
    _require(fingerprint(snapshot) == fingerprint(saved)
             and manifest["status"] == report["run_status"]
             and report["recovered_suffixes"] == report["cost"]["replayed_steps"] == 0,
             f"{arm} report differs from its first-attempt journals")
    return binding, _runtime_identity(backend), report, manifest, events


def _attempts(common, events):
    records = [
        {"task_id": task_id, "scenario_id": task_id.rsplit("_", 1)[0], "seed": seed,
         "status": "unstarted", "success": None, "error_type": None, "receipt": None}
        for task_id in common["task_ids"] for seed in common["seeds"]
    ]
    audits, generation = {}, [{} for _ in records]
    for event in events:
        if event["event"] in {"study_started", "study_finished"}:
            continue
        index = event["attempt_index"]
        record = records[index]
        if event["event"] == "attempt_started":
            record["status"] = "interrupted"
        elif event["event"] == "attempt_finished":
            record.update((key, event[key]) for key in ("status", "success", "error_type"))
        elif event["event"] == "environment_finished" and event["cost"] is not None:
            receipt = event["cost"].get("pairing_receipt")
            if receipt is not None:
                record["receipt"] = business_study._validate_attestation(receipt)
            audit = event["cost"].get("business_audit")
            if audit is not None:
                audits[index] = business_study._validate_audit(audit)
        elif event["event"] == "generation_started":
            generation[index][event["generation_index"]] = {**event, "event": "pending"}
        elif event["event"] in {"generation_returned", "generation_rejected", "generation_failed"}:
            generation[index][event["generation_index"]] = event
    context = {"context_limit_tokens": common["budget"]["context_tokens"]}
    plan = {"budget": common["budget"]["generation"]}
    for index, record in enumerate(records):
        calls = list(generation[index].values())
        record["context"] = business_study._context_usage(context, plan, calls)
        record["generation_calls"] = len(calls)
        record["missing_preparation_by_outcome"] = dict(Counter(
            event["event"] for event in calls if "context_preparation" not in event
        ))
        record["context_preparation"] = [
            {**event["context_preparation"], "outcome": event["event"],
             "request_dispatched": event.get("request_dispatched"),
             "server_prompt_tokens": (event.get("prompt_tokens") if event["event"] == "generation_returned"
                                      else (event.get("usage") or {}).get("prompt_tokens"))}
            for event in calls if "context_preparation" in event
        ]
        if record["status"] == "complete":
            _require(index in audits and audits[index]["business_success"] is record["success"],
                     "first-attempt outcome differs from its independent business audit")
    return records


def _summarize_context_budget(attempts, budget):
    arms = {}
    for arm, records in attempts.items():
        usage = [record["context"] for record in records]
        arms[arm] = {
            "affected_attempts": sum(row["over_budget"] for row in usage),
            "attempts_with_context_rejections": sum(row["context_rejections"] > 0 for row in usage),
            "context_rejections": sum(row["context_rejections"] for row in usage),
            "attempts_with_over_budget_returns": sum(bool(row["over_budget_generations"]) for row in usage),
            "over_budget_returns": sum(len(row["over_budget_generations"]) for row in usage),
            "max_known_prompt_tokens": max(
                (row["max_prompt_tokens"] for row in usage if row["max_prompt_tokens"] is not None),
                default=None,
            ),
        }
    affected = Counter(
        (left["context"]["over_budget"], right["context"]["over_budget"])
        for left, right in zip(attempts["original"], attempts["adapter"], strict=True)
    )
    return {
        "declared_context_tokens": budget["context_tokens"],
        "generation_reserve_tokens": budget["generation"]["max_tokens"],
        "affected_pairs": {
            "original_only": affected[True, False], "adapter_only": affected[False, True],
            "both": affected[True, True],
        },
        "arms": arms,
    }


def _summarize_context_preparation(attempts):
    arms = {}
    for arm, records in attempts.items():
        preparations = [row for record in records for row in record["context_preparation"]]
        rejected = [row for row in preparations if row["outcome"] == "generation_rejected"]
        rejected_before_transport = sum(row["request_dispatched"] is False for row in rejected)
        rejected_by_gateway = sum(row["request_dispatched"] is True for row in rejected)
        missing = sum((Counter(record["missing_preparation_by_outcome"]) for record in records), Counter())
        arms[arm] = {
            "generation_calls": sum(record["generation_calls"] for record in records),
            "prepared_requests": len(preparations),
            "failed_prepared_requests": sum(row["outcome"] == "generation_failed" for row in preparations),
            "requests_without_preparation": sum(missing.values()),
            "missing_preparation_by_outcome": dict(missing),
            "preparation_accounting_complete": not missing,
            "raw_prompt_tokens": sum(row["raw_prompt_tokens"] for row in preparations),
            "prepared_prompt_tokens": sum(row["prepared_prompt_tokens"] for row in preparations),
            "observation_references": sum(row["observation_references"] for row in preparations),
            "requests_with_omitted_reads": sum(
                bool(row.get("omitted_read_observations")) for row in preparations
            ),
            "omitted_read_observations": sum(
                len(row.get("omitted_read_observations", ())) for row in preparations
            ),
            "max_prepared_prompt_tokens": max(
                (row["prepared_prompt_tokens"] for row in preparations), default=None,
            ),
            "requests_rejected_before_transport": rejected_before_transport,
            "requests_rejected_by_gateway": rejected_by_gateway,
            "requests_with_unknown_rejection_stage": len(rejected) - rejected_before_transport - rejected_by_gateway,
            "returned_prompt_count_mismatches": sum(
                row["outcome"] == "generation_returned" and row["server_prompt_tokens"] is not None
                and row["server_prompt_tokens"] != row["prepared_prompt_tokens"] for row in preparations
            ),
        }
    return arms


def _pairing_issue(common, left, right, instances):
    expected = {
        "fresh": True, "environment_id": common["environment_id"],
        "experimental_batch_updates": False, "execution_source_sha256": common["code_sha256"],
        "business_budget": common["budget"]["business"],
        "tool_schemas_sha256": common["tool_schemas_sha256"],
        "public_reference_sha256": common["public_reference_sha256"],
        "initial_business_data_sha256": common["initial_business_data_sha256"][left["task_id"]],
    }
    receipts = (left["receipt"], right["receipt"])
    if any(receipt is None for receipt in receipts):
        return "missing_fresh_receipt"
    if any(any(receipt[key] != value for key, value in expected.items()) for receipt in receipts):
        return "fresh_receipt_binding_mismatch"
    if any(instances[receipt["environment_instance_id"]] != 1 for receipt in receipts):
        return "reused_environment_instance"
    if receipts[0]["initial_observation_sha256"] != receipts[1]["initial_observation_sha256"]:
        return "initial_observation_mismatch"
    return None


def summarize_development_decision(report: dict) -> dict | None:
    """Apply the frozen advance rule to a real-model development comparison report."""
    if report["phase"] != "dev" or report["evidence_scope"] != "real_model":
        return None

    paired, arms = report["paired"], report["arms"]
    bounds = paired["delta_bounds_all_scheduled"]
    false_completions = {
        arm: {key: arms[arm][key] for key in ("false_completion_count", "completed", "unknown_outcomes")}
        for arm in ARMS
    }
    conditions = {
        "more_matched_verified_first_successes": paired["helped"] > paired["harmed"],
        "positive_all_scheduled_delta_lower_bound": bounds is not None and bounds[0] > 0,
        "no_increase_in_observed_false_completions": (
            false_completions["adapter"]["false_completion_count"]
            <= false_completions["original"]["false_completion_count"]
        ),
    }
    failed = [condition for condition, passed in conditions.items() if not passed]
    return {
        "advance_to_heldout": not failed,
        "failed_conditions": failed,
        **{key: paired[key] for key in ("helped", "harmed", "scheduled_pairs", "n_pairs", "unknown_pairs")},
        "delta_bounds_all_scheduled": list(bounds) if bounds is not None else None,
        "observed_false_completions": false_completions,
    }


def compare_arms(comparison_path, comparison_sha256, original_dir, adapter_dir, *, output=None):
    """Recompute sealed first-attempt pairs and the development decision on CPU."""
    comparison = _load_comparison(comparison_path, comparison_sha256)
    common = comparison["common"]
    arms, attempts, configurations = {}, {}, []
    for arm, directory in zip(ARMS, (original_dir, adapter_dir), strict=True):
        binding, runtime, report, manifest, events = _read_arm(
            comparison, comparison_sha256, arm, directory,
        )
        attempts[arm] = _attempts(common, events)
        configurations.append((binding["serving_configuration"], runtime))
        arms[arm] = {
            **{key: value for key, value in report.items() if key not in {
                "schema_version", "evidence_scope", "calibration_gate", "interpretation", "cost",
            }},
            "cost": study_analysis._cost(report["cost"], events, manifest["journal_version"], report),
            "model_id": binding["selection"]["model_id"],
            "gpu_uuid": binding["selection"]["gpu_uuid"],
            "checkpoint_sha256": binding["selection"]["checkpoint_sha256"],
            "backend_sha256": binding["backend_sha256"],
        }
    _require(configurations[0] == configurations[1],
             "arms differ in base snapshot, serving code, serving configuration, or serving runtime")
    instances = Counter(
        record["receipt"]["environment_instance_id"] for records in attempts.values()
        for record in records if record["receipt"] is not None
    )
    eligible = {arm: [] for arm in ARMS}
    pairs = []
    for left, right in zip(attempts["original"], attempts["adapter"], strict=True):
        issue = _pairing_issue(common, left, right, instances)
        context_exceeded = left["context"]["over_budget"] or right["context"]["over_budget"]
        pair = {
            **{key: left[key] for key in ("task_id", "scenario_id", "seed")},
            "fresh_observations_match": issue is None,
            "exclusion": issue or ("context_budget_exceeded" if context_exceeded else None),
        }
        for arm, observed in zip(ARMS, (left, right), strict=True):
            eligible[arm].append({"scenario_id": observed["scenario_id"],
                                  "success": observed["success"] if not issue and not context_exceeded else None})
            pair[arm] = {
                **{key: observed[key] for key in ("status", "success", "error_type")},
                "context_budget_exceeded": observed["context"]["over_budget"],
            }
        pairs.append(pair)
    paired = study_analysis._paired(eligible["original"], eligible["adapter"])
    analysis_code, analysis_sources = business_study._source_identity()
    analysis_entrypoint = _file_sha(__file__)
    analysis_source = {
        "executed_code_sha256": common["code_sha256"],
        "executed_entrypoint_sha256": common["entrypoint_sha256"],
        "analysis_code_sha256": analysis_code,
        "analysis_entrypoint_sha256": analysis_entrypoint,
        "source_sha256": analysis_sources,
        "amended": (analysis_code != common["code_sha256"]
                    or analysis_entrypoint != common["entrypoint_sha256"]),
        "statement": "The frozen comparison, plans, tasks, and attempt journals were not rewritten. "
                     "This report was recomputed by the analyzer identified here; executed-source "
                     "identity remains the frozen comparison's.",
    }
    report = {
        "schema_version": REPORT_SCHEMA, "evidence_scope": common["evidence_scope"],
        "comparison_sha256": comparison_sha256, "phase": common["phase"],
        "protocol_sha256": common["protocol_sha256"], "registry_sha256": common["registry_sha256"],
        "code_sha256": common["code_sha256"], "entrypoint_sha256": common["entrypoint_sha256"],
        "analysis_source": analysis_source,
        "budget": common["budget"], "experimental_batch_updates": False,
        "scenario_count": len(common["scenario_ids"]), "seeds": common["seeds"],
        "same_gpu_uuid": arms["original"]["gpu_uuid"] == arms["adapter"]["gpu_uuid"],
        "serving_configuration_sha256": fingerprint(configurations[0]),
        "arms": arms, "matched_fresh_observation_pairs": sum(row["fresh_observations_match"] for row in pairs),
        "pair_exclusions": dict(Counter(row["exclusion"] for row in pairs if row["exclusion"])),
        "context_budget": _summarize_context_budget(attempts, common["budget"]),
        "paired": {key.replace("control_", "original_").replace("treatment_", "adapter_"): value
                   for key, value in paired.items()},
        "pairs": pairs,
    }
    if "development_admission" in comparison:
        report["development_admission"] = comparison["development_admission"]
    decision = summarize_development_decision(report)
    if "context_management" in common:
        report["context_management"] = common["context_management"]
        report["context_preparation"] = _summarize_context_preparation(attempts)
    if decision is not None:
        report["development_decision"] = decision
    if output is not None:
        benchmark._write_new_json(output, report)
    return report


def _study_args(parser):
    for flag in ("protocol", "protocol-sha256", "registry", "registry-sha256"):
        parser.add_argument(f"--{flag}", required=True)
    parser.add_argument("--context-policy")
    parser.add_argument("--context-policy-sha256")
    parser.add_argument("--tokenizer")
    parser.add_argument("--phase", choices=PHASES, default="dev")


def _backend_args(parser, prefix=""):
    for flag in ("backend", "backend-sha256", "model", "endpoint"):
        parser.add_argument(f"--{prefix}{flag}", required=True)


def _comparison_args(parser):
    parser.add_argument("--comparison", required=True)
    parser.add_argument("--comparison-sha256", required=True)


def _request(args, arm, prefix=""):
    return EvalRequest(
        protocol_path=args.protocol, protocol_sha256=args.protocol_sha256,
        registry_path=args.registry, registry_sha256=args.registry_sha256,
        phase=args.phase, arm=arm, backend_path=getattr(args, f"{prefix}backend"),
        backend_sha256=getattr(args, f"{prefix}backend_sha256"),
        model_id=getattr(args, f"{prefix}model"), endpoint=getattr(args, f"{prefix}endpoint"),
        output_dir=getattr(args, "output", None), work_dir=getattr(args, "work_dir", None),
        comparison_path=getattr(args, "comparison", None),
        comparison_sha256=getattr(args, "comparison_sha256", None),
        context_policy_path=getattr(args, "context_policy", None),
        context_policy_sha256=getattr(args, "context_policy_sha256", None),
        tokenizer_path=getattr(args, "tokenizer", None),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (
        ("preflight", "validate an arm without probing or writing"),
        ("run", "run a frozen arm through its ready loopback gateway"),
    ):
        command = commands.add_parser(name, help=help_text)
        _study_args(command)
        _backend_args(command)
        command.add_argument("--arm", choices=ARMS, required=True)
        command.add_argument("--output", required=name == "run")
        command.add_argument("--work-dir")
        if name == "run":
            _comparison_args(command)
    freeze = commands.add_parser("freeze", help="seal both selections before either arm runs")
    _study_args(freeze)
    for arm in ARMS:
        _backend_args(freeze, f"{arm}-")
    freeze.add_argument("--development-comparison", help="frozen development comparison for held-out admission")
    freeze.add_argument("--development-comparison-sha256", help="development comparison fingerprint")
    freeze.add_argument("--development-original", help="sealed original development arm directory")
    freeze.add_argument("--development-adapter", help="sealed adapter development arm directory")
    freeze.add_argument("--output", required=True)
    compare = commands.add_parser("compare", help="compare sealed arm journals on CPU")
    _comparison_args(compare)
    compare.add_argument("--original", required=True)
    compare.add_argument("--adapter", required=True)
    compare.add_argument("--output", required=True)

    args = parser.parse_args(argv)
    try:
        if args.command == "freeze":
            original, adapter = (_request(args, arm, f"{arm}_") for arm in ARMS)
            sha = freeze_comparison(
                original, adapter, args.output, development_comparison=args.development_comparison,
                development_comparison_sha256=args.development_comparison_sha256,
                development_original=args.development_original, development_adapter=args.development_adapter,
            )
            result = {"comparison_path": args.output, "comparison_sha256": sha}
        elif args.command == "compare":
            result = compare_arms(
                args.comparison, args.comparison_sha256, args.original, args.adapter, output=args.output,
            )
        else:
            operation = preflight if args.command == "preflight" else run_arm
            result = operation(_request(args, args.arm))
    except (OSError, ValueError, TypeError, KeyError) as error:
        print(json.dumps({"status": "refused", "reason": str(error)}), file=sys.stderr)
        return 3
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
