#!/usr/bin/env python3
"""Register train-only collection and export only fresh-replayed model successes."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import date
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wll.business_scenarios import (
    DATA_KIND,
    SEEDS,
    BusinessRegistry,
    freeze_business_registry,
    load_business_plan,
    load_business_registry,
    validate_business_sources,
    validate_reference_plan,
)
from wll.protocol import Episode, fingerprint

COLLECTION_VERSION = "wll-business-training-collection-v1"


def _file_sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")


def training_collection_plan(registry: BusinessRegistry, *, experimental_batch_updates: bool = False) -> dict:
    if type(experimental_batch_updates) is not bool:
        raise ValueError("The batch capability choice must be explicit.")
    plan = registry.registration["plan"]
    roles = {split: [family["scenario_id"] for family in plan["families"] if family["split"] == split]
             for split in SEEDS}
    return {
        "schema_version": COLLECTION_VERSION, "data_kind": DATA_KIND,
        "registry_sha256": registry.registry_sha256, "data_plan_sha256": fingerprint(plan),
        "sources_sha256": registry.registration["sources_sha256"],
        "split": "train", "seeds": list(SEEDS["train"]),
        "task_ids": list(plan["train_collection_pilot_task_ids"]),
        "allowed_train_scenarios": roles["train"], "excluded_dev_scenarios": roles["dev"],
        "excluded_test_scenarios": roles["test"], "experimental_batch_updates": experimental_batch_updates,
        "membership_frozen_before_generation": True,
        "source_issues": len(registry.registration["sources"]["records"]),
        "candidate_training_tasks": len(registry.tasks("train", tools=[])),
        "pilot_training_tasks": len(plan["train_collection_pilot_task_ids"]),
        "verified_model_rows": 0, "target_verified_rows": [500, 1000],
        "admission": "real_model_successful_first_attempt_then_complete_fresh_observation_equal_replay",
        "reference_plans_are_training_inputs": False,
    }


def freeze_training_collection(path: str | Path, registry: BusinessRegistry, *, experimental_batch_updates=False) -> str:
    plan = training_collection_plan(registry, experimental_batch_updates=experimental_batch_updates)
    _write_json(Path(path), plan)
    return fingerprint(plan)


def load_public_retrieval_requests(path: str | Path, expected_sha256: str) -> tuple[tuple[str, dict], ...]:
    """Strip evaluation identity before each public query/context/date/filter call."""
    path = Path(path)
    if _file_sha(path) != expected_sha256:
        raise ValueError("Frozen public retrieval requests changed.")
    value = json.loads(path.read_text(encoding="utf-8"))
    required = {"schema_version", "request_set_id", "corpus_path", "corpus_file_sha256", "source",
                "execution_fields", "gold_included", "requests"}
    if (type(value) is not dict or set(value) != required or value["schema_version"] != 1
            or value["gold_included"] is not False
            or value["corpus_path"] != "data/ticket-retrieval-documents.json"
            or value["execution_fields"] != ["query", "context", "as_of", "sources", "versions"]):
        raise ValueError("Public retrieval request contract contains missing or forbidden fields.")
    corpus = Path(__file__).resolve().parents[1] / value["corpus_path"]
    if _file_sha(corpus) != value["corpus_file_sha256"]:
        raise ValueError("The public schema corpus changed after the request freeze.")
    requests = value["requests"]
    if type(requests) is not list or not requests:
        raise ValueError("Public retrieval requests must be nonempty.")
    seen, output = set(), []
    for row in requests:
        if type(row) is not dict or set(row) != {"request_id", "query", "context", "as_of", "sources", "versions"}:
            raise ValueError("A retrieval request contains private labels or an invalid shape.")
        identifier = row["request_id"]
        if type(identifier) is not str or not re.fullmatch(r"business-rag_\d{3}", identifier) or identifier in seen:
            raise ValueError("Public retrieval request identity is invalid or duplicated.")
        seen.add(identifier)
        if type(row["query"]) is not str or not row["query"].strip() or type(row["context"]) is not dict:
            raise ValueError("Public retrieval query and context are invalid.")
        for key in ("sources", "versions"):
            if row[key] is not None and (type(row[key]) is not list or any(type(item) is not str for item in row[key])):
                raise ValueError("Public retrieval filters must be string lists.")
        output.append((identifier, {"query": row["query"], "context": dict(row["context"]),
                                    "as_of": date.fromisoformat(row["as_of"]),
                                    "sources": row["sources"], "versions": row["versions"]}))
    return tuple(output)


def _action_shape(action: str) -> dict:
    value = json.loads(action)
    arguments = value["arguments"]
    shape = {}
    for key, item in arguments.items():
        if key in {"ticket_id", "request_id"}:
            shape[key] = "observed_identifier"
        elif key == "ticket_ids":
            shape[key] = ["observed_identifier"] * len(item)
        elif key == "tickets":
            shape[key] = [{"ticket_id": "observed_identifier", "expected_version": "observed_version"}
                          for _ in item]
        elif key == "expected_version":
            shape[key] = "observed_version"
        elif key == "sql":
            shape[key] = re.sub(r"\b[CT]-\d+\b", "observed_identifier", item)
        else:
            shape[key] = item
    return {"name": value["name"], "arguments": shape}


def _validate_source_episode(episode: Episode, *, tasks: dict, backend: dict) -> set[int]:
    if (episode.task.task_id not in tasks or episode.task != tasks[episode.task.task_id]
            or episode.task.split != "train" or episode.seed not in SEEDS["train"]):
        raise ValueError("A source episode is outside the frozen train roster.")
    if (episode.branch != "first" or episode.replayed_steps != 0 or episode.experience_id is not None
            or episode.success is not True or episode.termination != "completed" or not episode.steps):
        raise ValueError("Only complete successful model first attempts may enter fresh replay.")
    if (episode.metadata.get("backend") != backend or backend.get("kind") == "synthetic_cpu"
            or backend.get("model_repo") != "Qwen/Qwen3.5-9B"
            or "cpu" in episode.model_id.lower() or "reference" in episode.model_id.lower()):
        raise ValueError("CPU references and incompatible model provenance cannot become training targets.")
    successful_steps = set()
    for index, step in enumerate(episode.steps):
        reply = json.loads(step.observation)
        if type(reply) is not dict or type(reply.get("ok")) is not bool:
            raise ValueError("Training source steps must contain public JSON actions and observations.")
        try:
            action = json.loads(step.action)
        except json.JSONDecodeError:
            action = None
        if (type(action) is not dict or set(action) != {"name", "arguments"}
                or type(action["name"]) is not str or type(action["arguments"]) is not dict):
            error = reply.get("error")
            if reply["ok"] or type(error) is not dict or error.get("code") != "invalid_arguments":
                raise ValueError("Training source steps must contain public JSON actions and observations.")
        if reply["ok"]:
            successful_steps.add(index)
    return successful_steps


def _verify_actor_requests(episode, returns, source_plan, budgets):
    """Admit the actor's actual generation prefixes before replaying a success."""
    from wll.training import verify_captured_requests

    context = source_plan.get("context_management")
    if context is None:
        if (episode.metadata.get("context_policy") is not None
                or episode.metadata.get("omitted_read_observations")
                or any(event.get("context_preparation") is not None for event in returns.values())):
            raise ValueError("Source context preparation lacks a frozen policy.")
        return
    if (episode.metadata.get("context_policy") != context["policy"]
            or context["context_tokens"] != budgets.get("context_tokens")):
        raise ValueError("Source context preparation differs from the frozen policy or budget.")
    verify_captured_requests(episode, returns, context_tokens=context["context_tokens"],
                             max_tokens=source_plan["budget"]["max_tokens"])


def export_business_training(
    *, run: str | Path, registry: BusinessRegistry, collection: dict,
    collection_sha256: str, protocol_contract: dict, gpu_receipt: str | Path,
    output: str | Path,
) -> dict:
    """Reuse the existing replay and SFT row contracts without generated labels."""
    from scripts.career_9b_sft import CONTENT_POLICY, DATA_SCHEMA, _numeric_cost, validate_dataset
    from scripts.export_career_sft import (
        REPLAY_COST_FIELDS,
        RUN_FILES,
        _check_frozen,
        _replay_first_attempt,
        _validate_ticket_cost,
    )
    from wll.benchmark import _snapshot_cost, report_benchmark
    from wll.storage import atomic_json
    from wll.ticket_workflow import workflow_tool_schemas
    from wll.training import export_first_attempt_examples

    if type(protocol_contract) is not dict:
        raise ValueError("Training collection or protocol contract must be a JSON object.")
    budgets = protocol_contract.get("fixed_budgets", protocol_contract.get("proposed_fixed_budgets"))
    active_plan = protocol_contract.get("active_data_plan_sha256", protocol_contract.get("data_plan_sha256"))
    enabled = collection.get("experimental_batch_updates")
    if (fingerprint(collection) != collection_sha256 or collection != training_collection_plan(
            registry, experimental_batch_updates=enabled)
            or protocol_contract.get("role") != "protocol"
            or active_plan != collection["data_plan_sha256"]
            or protocol_contract.get("active_registry_sha256", registry.registry_sha256) != registry.registry_sha256
            or type(budgets) is not dict or not {"business", "generation"} <= budgets.keys()
            or any(type(budgets[name]) is not dict for name in ("business", "generation"))):
        raise ValueError("Training collection or protocol membership changed after its freeze.")
    run, output, gpu_receipt = Path(run), Path(output), Path(gpu_receipt)
    frozen = {run / name: _file_sha(run / name) for name in RUN_FILES}
    frozen[gpu_receipt] = _file_sha(gpu_receipt)
    report = report_benchmark(run)
    saved_report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    source_plan = json.loads((run / "plan.json").read_text(encoding="utf-8"))
    events = [json.loads(line) for line in (run / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    snapshot = {**report, "cost": _snapshot_cost(report["cost"], saved_report["cost"], events)}
    if (snapshot != saved_report or report["evidence_scope"] != "real_model"
            or report["run_status"] != "finished" or source_plan["split"] != "train"
            or source_plan["task_ids"] != collection["task_ids"]
            or source_plan["seeds"] != collection["seeds"]
            or set(source_plan["excluded_scenarios"]) != set(
                collection["excluded_dev_scenarios"] + collection["excluded_test_scenarios"])):
        raise ValueError("Complete frozen real-model train collection is required.")
    backend = source_plan["expected_backend"]
    if backend.get("model_repo") != "Qwen/Qwen3.5-9B" or backend.get("kind") == "synthetic_cpu":
        raise ValueError("The collection does not have the declared real model identity.")
    gpu = json.loads(gpu_receipt.read_text(encoding="utf-8"))
    if (gpu.get("plan_sha256") != backend.get("plan_sha256")
            or gpu.get("gpu", {}).get("gpu_uuid") != backend.get("gpu_uuid")
            or gpu.get("status") not in {"service_closed", "interrupted"}
            or type(gpu.get("observed_process_seconds")) not in {int, float}
            or gpu["observed_process_seconds"] < 0):
        raise ValueError("Closed GPU generation accounting differs from the frozen backend.")
    schemas = workflow_tool_schemas(experimental_batch_updates=enabled)
    tasks = {task.task_id: task for task in registry.tasks("train", tools=schemas)}
    outcomes = {event["attempt_index"]: event for event in events if event["event"] == "attempt_finished"}
    environments = {event["attempt_index"]: event for event in events if event["event"] == "environment_finished"}
    generation_returns = {}
    for event in events:
        if event["event"] == "generation_returned":
            generation_returns.setdefault(event["attempt_index"], {})[event["generation_index"]] = event
    sources = [json.loads(line) for line in (run / "episodes.jsonl").read_text(encoding="utf-8").splitlines()]
    successful = [row for row in sources if row["episode"]["success"] is True]
    if not successful:
        raise ValueError("There are no verified model successes. Export zero targets, not reference labels.")
    for index, outcome in outcomes.items():
        cost = environments.get(index, {}).get("cost")
        if cost is not None or outcome["status"] == "complete":
            _validate_ticket_cost(cost, source_plan["environment_id"], complete=outcome["status"] == "complete")
    configuration = {**budgets["business"],
                     "registry": registry, "registry_sha256": registry.registry_sha256,
                     "experimental_batch_updates": enabled}
    source_budget, expected_budget = dict(source_plan["budget"]), dict(budgets["generation"])
    source_budget.setdefault("json_output", False)
    expected_budget.setdefault("json_output", False)
    if source_budget != expected_budget:
        raise ValueError("Training generation budget differs from the frozen protocol.")
    source_cost = {key: value for key, value in report["cost"].items()
                   if key not in {"interpretation", "external_resource_cost"}}
    _numeric_cost(source_cost)
    _check_frozen(frozen)
    output.mkdir(mode=0o700, parents=False)
    evidence_path = output / "replay-evidence.json"
    evidence = {"schema_version": 1, "status": "running", "registry_sha256": registry.registry_sha256,
                "collection_sha256": collection_sha256, "attempts": [], "source_cost": source_cost,
                "model_calls": 0, "validated_success": False}
    started = time.monotonic()

    def persist():
        atomic_json(evidence_path, evidence)

    rows, provenance, replay_costs = [], [], []
    try:
        persist()
        for source in successful:
            index = source["attempt_index"]
            episode = Episode.from_dict(source["episode"])
            outcome = outcomes[index]
            if outcome["status"] != "complete" or outcome["cleanup_verified"] is not True:
                raise ValueError("A source success lacks complete cleanup evidence.")
            successful_steps = _validate_source_episode(episode, tasks=tasks, backend=backend)
            _verify_actor_requests(episode, generation_returns.get(index, {}), source_plan, budgets)
            attempt = _replay_first_attempt(episode, index, configuration, source_plan["budget"],
                                            source_plan["environment_id"], evidence, persist)
            replay_costs.append(attempt["cost"])
            exported = export_first_attempt_examples([episode])
            rows.extend(row for row in exported if row["step_index"] in successful_steps)
            provenance.append({"source_episode_hash": fingerprint(episode.to_dict()),
                               "task_id": episode.task.task_id, "scenario_id": episode.task.scenario_id,
                               "source_model": episode.model_id, "split": "train", "seed": episode.seed,
                               "branch": "first", "replayed_steps": 0, "success": True, "verified": True,
                               "status": "complete", "cleanup_verified": True, "transport_failures": 0,
                               "benchmark_plan_sha256": report["plan_sha256"],
                               "benchmark_report_sha256": frozen[run / "report.json"],
                               "backend_sha256": fingerprint(backend)})
        dataset = output / "rows.jsonl"
        with dataset.open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        aggregate_cost = {
            "benchmark": source_cost, "source_scheduled": report["scheduled"],
            "source_known_failures": report["known_failures"],
            "source_infrastructure_errors": report["infrastructure_errors"],
            "source_unknown_outcomes": report["unknown_outcomes"],
            "source_gpu_service_seconds": gpu["observed_process_seconds"],
            "replay_scheduled": len(successful), "replay_completed": len(provenance),
            "replay_generations": 0, "export_and_replay_seconds": time.monotonic() - started,
            **{name: sum(cost[key] for cost in replay_costs) for name, key in REPLAY_COST_FIELDS.items()},
        }
        manifest = {
            "schema_version": DATA_SCHEMA, "exporter": "wll.training.export_first_attempt_examples",
            "evidence_scope": "real_model", "environment_kind": "ticket_benchmark", "data_kind": DATA_KIND,
            "dataset_sha256": _file_sha(dataset), "rows_sha256": fingerprint(rows), "row_count": len(rows),
            "allowed_train_scenarios": collection["allowed_train_scenarios"],
            "excluded_dev_scenarios": collection["excluded_dev_scenarios"],
            "excluded_test_scenarios": collection["excluded_test_scenarios"],
            "split_manifest_sha256": collection_sha256, "splits_frozen_before_collection": True,
            "content_policy": CONTENT_POLICY, "episodes": provenance, "source_cost": aggregate_cost,
            "registry_sha256": registry.registry_sha256, "source_files_sha256": {str(path): sha for path, sha in frozen.items()},
        }
        _check_frozen(frozen)
        validate_dataset(rows, manifest, manifest["dataset_sha256"])
        _check_frozen(frozen)
        evidence.update(status="complete", validated_success=True, elapsed_seconds=time.monotonic() - started)
        persist()
        _write_json(output / "data-manifest.json", manifest)
        summary = {"verified_first_attempts": len(provenance), "verified_rows": len(rows),
                   "distinct_assistant_targets": len({row["messages"][-1]["content"] for row in rows}),
                   "distinct_action_shapes": len({fingerprint(_action_shape(row["messages"][-1]["content"])) for row in rows}),
                   "source_families": len({row["scenario_id"] for row in rows}),
                   "dataset": str(dataset), "manifest": str(output / "data-manifest.json")}
        _write_json(output / "export-summary.json", summary)
        return summary
    except BaseException as error:
        evidence.update(status="interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed",
                        error_type=type(error).__name__, elapsed_seconds=time.monotonic() - started)
        persist()
        raise


def _record_treatment_history(
    path: Path, task, *, token_counter, tokenizer_provenance, prompt_version,
    context_tokens: int, max_new_tokens: int,
) -> dict:
    """Bind treatment token counts to the already executed control reference."""
    from wll.prompts import initial_messages
    from wll.storage import atomic_json

    artifact = json.loads(path.read_text())
    if "treatment_steps" in artifact:
        raise FileExistsError("Treatment reference history is already recorded.")
    summary = artifact["summary"]
    if summary["task_id"] != task.task_id or artifact["role"] != "evaluation_only_not_training":
        raise ValueError("Treatment tokenization requires the matching evaluation reference.")
    started = time.monotonic()
    history = initial_messages(task, prompt_version)
    template = {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False,
                "add_special_tokens": False}
    steps, counts = [], []
    for step in artifact["reference_steps"]:
        count = token_counter(history) if token_counter is not None else None
        if count is not None and (type(count) is not int or count < 0):
            raise ValueError("The exact reference token counter returned an invalid count.")
        receipt = ({"messages_sha256": fingerprint(history), "input_tokens": count,
                    "template": template, "tokenizer_provenance_sha256": fingerprint(tokenizer_provenance)}
                   if count is not None and tokenizer_provenance is not None else None)
        steps.append({"action": step["action"], "observation": step["observation"],
                      "prompt_tokens": count, "tokenizer_receipt": receipt})
        if count is not None:
            counts.append(count)
        history.extend([{"role": "assistant", "content": step["action"]},
                        {"role": "user", "content": step["observation"]}])
    maximum = max(counts) if counts else None
    fits = maximum + max_new_tokens <= context_tokens if maximum is not None else None
    measured_seconds = time.monotonic() - started
    summary.update(maximum_treatment_full_prompt_tokens=maximum, treatment_context_fits=fits,
                   treatment_tokenization_seconds=measured_seconds,
                   elapsed_seconds=summary["elapsed_seconds"] + measured_seconds,
                   model_feasibility_verified=(summary["model_feasibility_verified"] and fits is True))
    artifact["treatment_steps"] = steps
    atomic_json(path, artifact)
    return summary


def check_business_references(
    registry: BusinessRegistry, *, output: Path, tokenizer_directory: Path | None = None,
    prompt_version: str = "ticket-json-v2", environment_configuration: dict | None = None,
    context_tokens: int = 16384, max_new_tokens: int = 1024,
) -> dict:
    """Record CPU reference and exact local-tokenizer evidence outside training files."""
    output.mkdir(mode=0o700, parents=False)
    root = Path(__file__).resolve().parents[1]
    source_files = [root / "wll" / name for name in (
        "business_scenarios.py", "ticket_workflow.py", "ticket_tools.py",
        "document_retrieval.py", "protocol.py", "prompts.py",
    )] + [Path(__file__).resolve()]
    source_sha256 = {str(path.relative_to(root)): _file_sha(path) for path in source_files}
    counter = None
    tokenizer_provenance = None
    if tokenizer_directory is not None:
        from transformers import Qwen2TokenizerFast

        tokenizer_provenance = {path.name: _file_sha(path) for path in tokenizer_directory.iterdir()
                                if path.is_file() and path.name in {
                                    "tokenizer.json", "tokenizer_config.json", "config.json", "chat_template.jinja",
                                    "special_tokens_map.json", "added_tokens.json",
                                }}
        if not {"tokenizer.json", "tokenizer_config.json"} <= tokenizer_provenance.keys():
            raise ValueError("A complete verified local tokenizer is required for context evidence.")
        tokenizer = Qwen2TokenizerFast.from_pretrained(tokenizer_directory, local_files_only=True, trust_remote_code=False)

        def counter(messages):
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    from wll.ticket_workflow import workflow_tool_schemas

    results = []
    for split in SEEDS:
        for task in registry.tasks(split, tools=[]):
            trace_path = output / f"{task.task_id}.json"
            validate_reference_plan(registry, task.task_id, work_dir=output,
                                    token_counter=counter, tokenizer_provenance=tokenizer_provenance,
                                    prompt_version=prompt_version,
                                    environment_configuration=environment_configuration,
                                    context_tokens=context_tokens, max_new_tokens=max_new_tokens,
                                    private_trace_path=trace_path)
            treatment_task = registry.task_for_case(
                task.task_id, tools=workflow_tool_schemas(experimental_batch_updates=True))
            results.append(_record_treatment_history(
                trace_path, treatment_task, token_counter=counter, tokenizer_provenance=tokenizer_provenance,
                prompt_version=prompt_version, context_tokens=context_tokens, max_new_tokens=max_new_tokens))
    summary = {"schema_version": "wll-business-reference-summary-v1", "role": "evaluation_only_not_training",
               "registry_sha256": registry.registry_sha256,
               "reference_script_sha256": _file_sha(__file__), "source_sha256": source_sha256,
               "actual_steps_path": "<task_id>.json/reference_steps",
               "elapsed_seconds": sum(row["elapsed_seconds"] for row in results),
               "action_attempts": sum(row["worker_cost"]["actions_received"] for row in results),
               "dispatch_requests": sum(row["worker_cost"]["dispatch_requests"] for row in results),
               "minimum_full_prompt_tokens": min((row["minimum_full_prompt_tokens"] for row in results
                                                   if row["minimum_full_prompt_tokens"] is not None), default=None),
               "by_split": {split: {
                   "planned_tasks": len(registry.tasks(split, tools=[])),
                   "reference_completed": sum(row["success"] for row in results if row["split"] == split),
                   "nonempty_tasks": sum(row["selected_count"] > 0 for row in results if row["split"] == split),
                   "empty_tasks": sum(row["selected_count"] == 0 for row in results if row["split"] == split),
                   "context_overflow_tasks": sum(row["context_fits"] is False for row in results if row["split"] == split),
                   "minimum_full_prompt_tokens": min((row["minimum_full_prompt_tokens"] for row in results
                                                       if row["split"] == split and row["minimum_full_prompt_tokens"] is not None), default=None),
                   "maximum_full_prompt_tokens": max((row["maximum_full_prompt_tokens"] for row in results
                                                       if row["split"] == split and row["maximum_full_prompt_tokens"] is not None), default=None),
                   "maximum_treatment_full_prompt_tokens": max((row["maximum_treatment_full_prompt_tokens"] for row in results
                                                                 if row["split"] == split and row["maximum_treatment_full_prompt_tokens"] is not None), default=None),
                   "treatment_context_overflow_tasks": sum(row["treatment_context_fits"] is False for row in results if row["split"] == split),
                   "maximum_actions": max(row["actions_with_finish"] for row in results if row["split"] == split),
               } for split in SEEDS},
               "module_sha256": _file_sha(Path(__file__).resolve().parents[1] / "wll/business_scenarios.py"),
               "tokenizer_provenance": tokenizer_provenance, "reference_tasks": len(results),
               "prompt_version": prompt_version,
               "serving_template": {"tokenize": False, "add_generation_prompt": True,
                                    "enable_thinking": False, "add_special_tokens": False},
               "reference_completed": sum(row["success"] for row in results),
               "model_rows": 0, "coverage": registry.coverage(),
               "maximum_reference_actions": max(row["actions_with_finish"] for row in results),
               "maximum_full_prompt_tokens": max((row["maximum_full_prompt_tokens"] for row in results
                                                   if row["maximum_full_prompt_tokens"] is not None), default=None),
               "maximum_treatment_full_prompt_tokens": max((row["maximum_treatment_full_prompt_tokens"] for row in results
                                                             if row["maximum_treatment_full_prompt_tokens"] is not None), default=None),
               "treatment_context_verified_tasks": sum(row["treatment_context_fits"] is True for row in results),
               "treatment_context_overflow_tasks": sum(row["treatment_context_fits"] is False for row in results),
               "context_verified_tasks": sum(row["context_fits"] is True for row in results),
               "context_overflow_tasks": sum(row["context_fits"] is False for row in results),
               "context_unverified_tasks": sum(row["context_fits"] is None for row in results),
               "all_model_feasibility_verified": all(row["model_feasibility_verified"] for row in results)}
    if any(_file_sha(root / path) != digest for path, digest in source_sha256.items()):
        _write_json(output / "source-conflict.json", {"source_sha256": source_sha256, "reference_tasks": len(results),
                                                     "error": "Execution source changed during CPU validation."})
        raise ValueError("Execution source changed during CPU reference validation; retain costs but reject readiness.")
    _write_json(output / "summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    register = commands.add_parser("register")
    register.add_argument("--plan", type=Path, required=True)
    register.add_argument("--plan-sha256", required=True)
    register.add_argument("--sources", type=Path, required=True)
    register.add_argument("--output", type=Path, required=True)
    for name in ("collection", "reference", "export"):
        command = commands.add_parser(name)
        command.add_argument("--registry", type=Path, required=True)
        command.add_argument("--registry-sha256", required=True)
        command.add_argument("--output", type=Path, required=True)
        if name == "collection":
            command.add_argument("--experimental-batch-updates", action="store_true")
        elif name == "reference":
            command.add_argument("--tokenizer-directory", type=Path)
            command.add_argument("--prompt-version", default="ticket-json-v2")
            command.add_argument("--business-request-timeout", type=float, default=10)
            command.add_argument("--context-tokens", type=int, default=16384)
            command.add_argument("--max-new-tokens", type=int, default=1024)
        else:
            command.add_argument("--run", type=Path, required=True)
            command.add_argument("--collection", type=Path, required=True)
            command.add_argument("--collection-sha256", required=True)
            command.add_argument("--protocol-contract", type=Path, required=True)
            command.add_argument("--gpu-receipt", type=Path, required=True)
    args = parser.parse_args(argv)
    if not sys.flags.isolated:
        parser.error("Run with python3 -I from the trusted project directory.")
    try:
        if args.command == "register":
            plan = load_business_plan(args.plan, args.plan_sha256)
            sources = json.loads(args.sources.read_text(encoding="utf-8"))
            validate_business_sources(sources)
            result = {"registry_sha256": freeze_business_registry(args.output, plan=plan, sources=sources)}
        else:
            registry = load_business_registry(args.registry, args.registry_sha256)
            if args.command == "collection":
                result = {"collection_sha256": freeze_training_collection(args.output, registry,
                                                                          experimental_batch_updates=args.experimental_batch_updates)}
            elif args.command == "reference":
                result = check_business_references(registry, output=args.output, tokenizer_directory=args.tokenizer_directory,
                                                    prompt_version=args.prompt_version,
                                                    environment_configuration={"request_timeout": args.business_request_timeout},
                                                    context_tokens=args.context_tokens, max_new_tokens=args.max_new_tokens)
            else:
                collection = json.loads(args.collection.read_text(encoding="utf-8"))
                contract = json.loads(args.protocol_contract.read_text(encoding="utf-8"))
                result = export_business_training(run=args.run, registry=registry, collection=collection,
                                                  collection_sha256=args.collection_sha256, protocol_contract=contract,
                                                  gpu_receipt=args.gpu_receipt, output=args.output)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
