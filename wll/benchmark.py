"""Portable first-attempt evaluation with frozen inputs and durable cost records.

Task descriptions and rollout journals are private. Reports contain aggregate
metrics only. The synthetic demo checks this harness without making model claims.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .appworld import APPWORLD_REV
from .diagnostics import diagnose, explicit_failure
from .model import ContextBudgetExceeded
from .prompts import DEFAULT_VERSION, SYSTEMS
from .protocol import Episode, Task, fingerprint
from .runner import run_episode
from .storage import atomic_json

PLAN_VERSION = "wll-benchmark-plan-v1"
REPORT_VERSION = "wll-benchmark-report-v1"
JOURNAL_VERSION = 4
SCOPES = {"real_model", "synthetic_cpu"}
PURPOSES = {"baseline_calibration", "first_attempt_comparison"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def build_plan(task_ids, *, model_id, environment_id, expected_backend, seeds=(17,),
               split="train", max_steps=30, max_tokens=512, temperature=0.7,
               request_timeout=180, prompt_version=DEFAULT_VERSION,
               excluded_scenarios=(), min_scenarios=4, min_success_rate=0.1,
               max_success_rate=0.9, evidence_scope="real_model",
               purpose="baseline_calibration", workflow_memory=None, json_output=False,
               context_management=None, source_identity=None):
    """Freeze identifiers before loading descriptions or executing any task."""
    plan = {
        "schema_version": PLAN_VERSION,
        "evidence_scope": evidence_scope,
        "purpose": purpose,
        "task_ids": list(task_ids),
        "split": split,
        "seeds": list(seeds),
        "model_id": model_id,
        "environment_id": environment_id,
        "appworld_revision": APPWORLD_REV,
        "expected_backend": expected_backend,
        "excluded_scenarios": sorted(set(excluded_scenarios)),
        "budget": {
            "max_steps": max_steps,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "request_timeout": request_timeout,
            "prompt_version": prompt_version,
        },
        "calibration_gate": {
            "min_scenarios": min_scenarios,
            "min_success_rate": min_success_rate,
            "max_success_rate": max_success_rate,
        },
    }
    if workflow_memory is not None:
        plan["workflow_memory"] = workflow_memory
    if context_management is not None:
        plan["context_management"] = context_management
    if source_identity is not None:
        plan["source_identity"] = source_identity
    _require(type(json_output) is bool, "json_output must be a boolean")
    if json_output:
        plan["budget"]["json_output"] = True
    validate_plan(plan)
    return plan


def validate_plan(plan):
    fields = {
        "schema_version", "evidence_scope", "purpose", "task_ids", "split", "seeds",
        "model_id", "environment_id", "appworld_revision", "expected_backend",
        "excluded_scenarios", "budget", "calibration_gate",
    }
    _require(type(plan) is dict and fields <= set(plan)
             and set(plan) <= fields | {"workflow_memory", "context_management", "source_identity"},
             "invalid benchmark plan fields")
    _require(plan["schema_version"] == PLAN_VERSION and plan["evidence_scope"] in SCOPES
             and plan["purpose"] in PURPOSES, "invalid benchmark protocol")
    if plan["purpose"] == "baseline_calibration":
        _require(plan["split"] == "train", "baseline calibration requires train scenarios")
    else:
        _require(plan["split"] in {"train", "dev", "test"},
                 "first-attempt comparison requires a frozen scenario partition")
    if "source_identity" in plan:
        source = plan["source_identity"]
        _require(type(source) is dict and set(source) == {"code_sha256", "entrypoint_sha256"}
                 and all(type(value) is str and len(value) == 64
                         and all(char in "0123456789abcdef" for char in value)
                         for value in source.values()), "invalid frozen source identity")
    memory = plan.get("workflow_memory")
    if memory is not None:
        _require(type(memory) is dict and set(memory) == {"bank_sha256", "registration"}
                 and type(memory["bank_sha256"]) is str and len(memory["bank_sha256"]) == 64
                 and all(char in "0123456789abcdef" for char in memory["bank_sha256"])
                 and type(memory["registration"]) is dict and bool(memory["registration"]),
                 "invalid frozen workflow memory identity")
    for name in ("model_id", "environment_id"):
        _require(type(plan[name]) is str and bool(plan[name].strip()), f"invalid {name}")
    _require(plan["appworld_revision"] == APPWORLD_REV, "AppWorld revision differs")
    ids = plan["task_ids"]
    _require(type(ids) is list and bool(ids) and all(
        type(value) is str and value.strip() == value and "_" in value
        and bool(value.rsplit("_", 1)[0]) and value.rsplit("_", 1)[1].isdigit()
        for value in ids) and len(ids) == len(set(ids)), "invalid or duplicate task identifiers")
    seeds = plan["seeds"]
    _require(type(seeds) is list and bool(seeds)
             and all(type(seed) is int and 0 <= seed <= 2**31 - 1 for seed in seeds)
             and len(seeds) == len(set(seeds)), "invalid or duplicate seeds")
    excluded = plan["excluded_scenarios"]
    _require(type(excluded) is list and all(type(value) is str and value for value in excluded)
             and len(excluded) == len(set(excluded)), "invalid excluded scenarios")
    _require({value.rsplit("_", 1)[0] for value in ids}.isdisjoint(excluded),
             "benchmark overlaps an excluded scenario")
    _require(type(plan["expected_backend"]) is dict and bool(plan["expected_backend"]),
             "explicit inference backend identity required")
    budget = plan["budget"]
    budget_fields = {
        "max_steps", "max_tokens", "temperature", "request_timeout", "prompt_version",
    }
    _require(type(budget) is dict and set(budget) in (
        budget_fields, budget_fields | {"json_output"},
    ), "invalid budget fields")
    _require(type(budget.get("json_output", False)) is bool, "invalid JSON output configuration")
    if budget.get("json_output", False):
        _require(type(budget["prompt_version"]) is str
                 and budget["prompt_version"].startswith("ticket-json-"),
                 "JSON output requires the ticket tool protocol")
    for name in ("max_steps", "max_tokens"):
        _require(type(budget[name]) is int and budget[name] > 0, f"invalid {name}")
    _require(_finite(budget["temperature"]) and budget["temperature"] <= 2
             and _finite(budget["request_timeout"]) and budget["request_timeout"] > 0
             and budget["prompt_version"] in SYSTEMS, "invalid generation configuration")
    context = plan.get("context_management")
    if context is not None:
        from .prompt_context import CONTEXT_POLICY

        _require(type(context) is dict and context.get("policy") == CONTEXT_POLICY
                 and type(context.get("context_tokens")) is int
                 and context["context_tokens"] > budget["max_tokens"]
                 and context.get("reserved_generation_tokens") == budget["max_tokens"],
                 "invalid frozen context configuration")
    gate = plan["calibration_gate"]
    _require(type(gate) is dict and set(gate) == {
        "min_scenarios", "min_success_rate", "max_success_rate",
    }, "invalid calibration gate fields")
    _require(type(gate["min_scenarios"]) is int and gate["min_scenarios"] > 0
             and _finite(gate["min_success_rate"]) and _finite(gate["max_success_rate"])
             and 0 <= gate["min_success_rate"] < gate["max_success_rate"] <= 1,
             "invalid calibration thresholds")
    # Reject non-JSON or non-finite backend metadata before freezing.
    json.dumps(plan, allow_nan=False)


def write_plan(path, plan):
    validate_plan(plan)
    _write_new_json(path, plan)
    return fingerprint(plan)


def _private_stream(path):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    return os.fdopen(descriptor, "w", encoding="utf-8")


def _write_new_json(path, value):
    with _private_stream(path) as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _append(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


class _ObservedModel:
    def __init__(self, model, plan, record, memory=None):
        self.model = model
        self.model_id = model.model_id
        self.max_tokens = plan["budget"]["max_tokens"]
        self.temperature = plan["budget"]["temperature"]
        self.backend = plan["expected_backend"]
        self.record = record
        self.calls = 0
        self.memory = memory
        self.context_policy = getattr(model, "context_policy", None)

    def _failure_metadata(self, error):
        context = getattr(error, "context_preparation", None)
        return {
            "request_dispatched": getattr(error, "request_dispatched", None),
            "usage": getattr(error, "usage", None),
            "usage_complete": getattr(error, "usage_complete", False),
            **({"context_preparation": context} if context is not None else {}),
        }

    def generate(self, messages, seed):
        index = self.calls
        self.calls += 1
        if self.memory is not None:
            self.record({"event": "memory_lookup_started", "generation_index": index})
            before_lookup = time.monotonic()
            try:
                lookup = self.memory.retrieve(messages[-1]["content"] if index else "")
                _require(type(lookup) is dict and all(
                    type(lookup.get(name)) is int and lookup[name] >= 0
                    for name in ("query_tokens", "returned_tokens")), "invalid memory token cost")
                text = lookup.get("text")
                _require(text is None or type(text) is str, "invalid memory response")
                _require(type(lookup.get("candidate_ids")) is list
                         and all(type(value) is str for value in lookup["candidate_ids"]),
                         "invalid memory candidate identifiers")
                self.record({
                    "event": "memory_lookup_returned", "generation_index": index,
                    "query_tokens": lookup["query_tokens"],
                    "returned_tokens": lookup["returned_tokens"],
                    "candidate_ids": lookup["candidate_ids"],
                    "text_sha256": fingerprint(text) if text else None,
                    "elapsed_seconds": time.monotonic() - before_lookup,
                })
            except BaseException as error:
                self.record({
                    "event": "memory_lookup_failed", "generation_index": index,
                    "error_type": type(error).__name__,
                    "elapsed_seconds": time.monotonic() - before_lookup,
                })
                raise
            if text:
                messages = [*messages, {"role": "user", "content":
                            "Previous verified training observations suggest this candidate. "
                            "Apply it only when its conditions match the current tool error.\n" + text}]
        self.record({"event": "generation_started", "generation_index": index, "seed": seed})
        started = time.monotonic()
        try:
            result = self.model.generate(messages, seed=seed)
        except ContextBudgetExceeded as error:
            self.record({
                "event": "generation_rejected", "generation_index": index,
                "reason": "context_budget", "elapsed_seconds": time.monotonic() - started,
                **self._failure_metadata(error),
            })
            raise
        except BaseException as error:
            self.record({
                "event": "generation_failed", "generation_index": index,
                "error_type": type(error).__name__, "elapsed_seconds": time.monotonic() - started,
                **self._failure_metadata(error),
            })
            raise
        valid_usage = type(result) is dict and all(
            type(result.get(key)) is int and result[key] >= 0
            for key in ("prompt_tokens", "completion_tokens"))
        backend_matches = type(result) is dict and fingerprint(
            result.get("backend")) == fingerprint(self.backend)
        self.record({
            "event": "generation_returned", "generation_index": index,
            "prompt_tokens": result["prompt_tokens"] if valid_usage else None,
            "completion_tokens": result["completion_tokens"] if valid_usage else None,
            "usage_valid": valid_usage, "backend_matches": backend_matches,
            "elapsed_seconds": time.monotonic() - started,
            **({"context_preparation": result["context_preparation"]}
               if type(result) is dict and "context_preparation" in result else {}),
        })
        _require(valid_usage, "model response usage is unavailable")
        _require(backend_matches, "inference backend differs from the frozen plan")
        _require(result["completion_tokens"] <= self.max_tokens, "response exceeds token budget")
        if self.context_policy is not None:
            context = result.get("context_preparation")
            _require(type(context) is dict
                     and context.get("policy") == self.context_policy
                     and context.get("prepared_prompt_tokens") == result["prompt_tokens"],
                     "prepared token count differs from the serving tokenizer")
        _require(type(result.get("text")) is str
                 and (result.get("format_error") is None or type(result["format_error"]) is str),
                 "invalid model response format")
        return result


def execution_source_sha256():
    """Fingerprint the package sources used by the runner and its environments."""
    return fingerprint({path.name: path.read_text() for path in Path(__file__).parent.glob("*.py")})


def run_benchmark(plan, plan_sha256, tasks, model, world_factory, *, output,
                  resource_cost=None, memory=None):
    """Use the normal runner, with fresh environments and no recovery retries."""
    validate_plan(plan)
    _require(fingerprint(plan) == plan_sha256, "frozen benchmark plan hash differs")
    code_sha256 = execution_source_sha256()
    if "source_identity" in plan:
        _require(plan["source_identity"]["code_sha256"] == code_sha256,
                 "executed package differs from the frozen source identity")
    tasks = list(tasks)
    _require([task.task_id for task in tasks] == plan["task_ids"]
             and all(task.split == plan["split"] and task.scenario_id == task.task_id.rsplit(
                 "_", 1)[0] for task in tasks), "loaded task metadata differs from the plan")
    _require(model.model_id == plan["model_id"]
             and model.max_tokens == plan["budget"]["max_tokens"]
             and model.temperature == plan["budget"]["temperature"]
             and model.timeout == plan["budget"]["request_timeout"]
             and getattr(model, "json_output", False) == plan["budget"].get("json_output", False),
             "model configuration differs")
    context = plan.get("context_management")
    _require(
        (context is None and getattr(model, "context_policy", None) is None)
        or (context is not None and getattr(model, "context_policy", None) == context["policy"]
            and getattr(model, "context_tokens", None) == context["context_tokens"]),
        "model context configuration differs from the frozen plan",
    )
    memory_identity = plan.get("workflow_memory")
    _require((memory is None and memory_identity is None) or (
        memory is not None and memory_identity == {
            "bank_sha256": memory.bank_sha256, "registration": memory.registration(),
        }), "workflow memory differs from the frozen plan")
    _require(resource_cost is None or (
        type(resource_cost) is dict and set(resource_cost) == {"gpu_seconds", "source"}
        and _finite(resource_cost["gpu_seconds"]) and type(resource_cost["source"]) is str
        and bool(resource_cost["source"])), "invalid external resource cost")
    output = Path(output)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    _write_new_json(output / "plan.json", plan)
    _write_new_json(output / "tasks.json", [asdict(task) for task in tasks])
    manifest = {
        "status": "running", "plan_sha256": plan_sha256, "journal_version": JOURNAL_VERSION,
        "task_metadata_sha256": fingerprint([asdict(task) for task in tasks]),
        "code_sha256": code_sha256,
        "resource_cost": resource_cost,
    }
    atomic_json(output / "manifest.json", manifest)
    started = time.monotonic()
    finished = 0
    try:
        with _private_stream(output / "events.jsonl") as events, \
                _private_stream(output / "steps.jsonl") as steps, \
                _private_stream(output / "episodes.jsonl") as episodes:
            _append(events, {
                "event": "study_started", "plan_sha256": plan_sha256,
                "journal_version": JOURNAL_VERSION,
            })
            for task in tasks:
                for seed in plan["seeds"]:
                    index = finished
                    _append(events, {
                        "event": "attempt_started", "attempt_index": index,
                        "task_id": task.task_id, "scenario_id": task.scenario_id, "seed": seed,
                    })
                    attempt_started = time.monotonic()
                    cleanup = {"verified": None}

                    def record(event, attempt_index=index):
                        _append(events, {**event, "attempt_index": attempt_index})

                    def observe(step_index, step, replayed, attempt_index=index):
                        _require(replayed is False, "benchmark received a recovery suffix")
                        _append(steps, {
                            "attempt_index": attempt_index, "index": step_index,
                            "step": asdict(step),
                        })

                    def fresh_world(task=task, cleanup=cleanup):
                        world = world_factory(task)
                        return _ObservedWorld(world, cleanup, record)

                    observed_model = _ObservedModel(model, plan, record, memory)
                    attempt = {
                        "event": "attempt_finished", "attempt_index": index,
                        "status": "infrastructure_error", "success": None,
                        "episode_sha256": None, "error_type": None,
                    }
                    try:
                        episode = run_episode(
                            task, fresh_world, observed_model, max_steps=plan["budget"]["max_steps"],
                            seed=seed, prompt_version=plan["budget"]["prompt_version"],
                            experience_id=memory.bank_sha256 if memory is not None else None,
                            on_step=observe)
                        episode.metadata["environment_id"] = plan["environment_id"]
                        _require(type(episode.success) is bool, "task score must be boolean")
                        _append(episodes, {"attempt_index": index, "episode": episode.to_dict()})
                        attempt.update(status="complete", success=episode.success,
                                       episode_sha256=fingerprint(episode.to_dict()))
                    except Exception as error:
                        attempt["error_type"] = type(error).__name__
                    except BaseException as error:
                        attempt.update(status="interrupted", error_type=type(error).__name__)
                        raise
                    finally:
                        attempt.update(cleanup_verified=cleanup["verified"],
                                       elapsed_seconds=time.monotonic() - attempt_started)
                        _append(events, attempt)
                        finished += 1
            _append(events, {
                "event": "study_finished", "attempts_finished": finished,
                "elapsed_seconds": time.monotonic() - started,
            })
        manifest["status"] = "finished"
    except BaseException:
        manifest["status"] = "interrupted"
        raise
    finally:
        manifest["attempts_finished"] = finished
        atomic_json(output / "manifest.json", manifest)
    report = report_benchmark(output)
    _write_new_json(output / "report.json", report)
    return report


class _ObservedWorld:
    def __init__(self, world, cleanup, record):
        self.world = world
        self.cleanup = cleanup
        self.record = record
        self.executions = 0

    def execute(self, action):
        index = self.executions
        self.executions += 1
        self.record({"event": "execution_started", "execution_index": index})
        started = time.monotonic()
        succeeded = False
        try:
            result = self.world.execute(action)
            succeeded = True
            return result
        finally:
            self.record({
                "event": "execution_finished", "execution_index": index,
                "response_available": succeeded, "elapsed_seconds": time.monotonic() - started,
            })

    def completed(self):
        return self.world.completed()

    @property
    def termination_reason(self):
        return getattr(self.world, "termination_reason", None)

    def evaluate(self):
        self.record({"event": "evaluation_started"})
        started = time.monotonic()
        succeeded = False
        try:
            result = self.world.evaluate()
            succeeded = type(result) is bool
            return result
        finally:
            self.record({
                "event": "evaluation_finished", "score_available": succeeded,
                "elapsed_seconds": time.monotonic() - started,
            })

    def close(self):
        self.cleanup["verified"] = False
        try:
            self.world.close()
            self.cleanup["verified"] = True
        finally:
            self.record({
                "event": "environment_finished",
                "cleanup_verified": self.cleanup["verified"],
                "cost": getattr(self.world, "cost_summary", None),
                "execution_receipt": getattr(self.world, "execution_receipt_binding", None),
            })


def _read_lines(path):
    raw = Path(path).read_text()
    _require(not raw or raw.endswith("\n"), "truncated benchmark journal")
    return [json.loads(line) for line in raw.splitlines()]


def _percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(len(ordered) * fraction) - 1)]


def _generation_token_cost_complete(event):
    kind = event.get("event")
    if kind == "generation_returned":
        return event["usage_valid"]
    if kind == "generation_rejected" and event.get("request_dispatched") is False:
        return True
    return kind in {"generation_failed", "generation_rejected"} and event.get("usage_complete") is True


def _snapshot_cost(cost, saved_cost, events):
    """Derive the old cost view only to validate an unchanged historical snapshot."""
    if "generation_usage_accounting" in saved_cost:
        return cost
    returns = [event for event in events if event["event"] == "generation_returned"]
    legacy = {key: value for key, value in cost.items() if key != "generation_usage_accounting"}
    legacy.update({
        "known_prompt_tokens": sum(event["prompt_tokens"] for event in returns if event["usage_valid"]),
        "known_completion_tokens": sum(event["completion_tokens"] for event in returns if event["usage_valid"]),
        "token_cost_complete": (cost["pending_generation_calls"] == cost["generation_failures"] == 0
                                and all(event["usage_valid"] for event in returns)),
        "interpretation": "Returned-response tokens include failed attempts. Missing responses "
                          "have unknown token cost. Execution requests count action dispatches. "
                          "Pending evaluations have unknown latency. "
                          "Native worker counts and closure receipts come from private journals. "
                          "Resource costs are caller-supplied receipts.",
    })
    return legacy


def report_benchmark(directory):
    """Recompute from the frozen plan and journals, including unfinished calls."""
    directory = Path(directory)
    plan = json.loads((directory / "plan.json").read_text())
    validate_plan(plan)
    plan_sha = fingerprint(plan)
    manifest = json.loads((directory / "manifest.json").read_text())
    _require(manifest["plan_sha256"] == plan_sha, "saved plan hash differs")
    if "source_identity" in plan:
        _require(manifest["code_sha256"] == plan["source_identity"]["code_sha256"],
                 "saved package differs from the frozen source identity")
    tasks = [Task(**row) for row in json.loads((directory / "tasks.json").read_text())]
    _require(fingerprint([asdict(task) for task in tasks]) == manifest["task_metadata_sha256"]
             and [task.task_id for task in tasks] == plan["task_ids"],
             "saved task metadata differs")
    events = _read_lines(directory / "events.jsonl")
    steps = _read_lines(directory / "steps.jsonl")
    episode_rows = _read_lines(directory / "episodes.jsonl")
    journal_version = manifest.get("journal_version", 1)
    _require(type(journal_version) is int and journal_version in {1, 2, 3, JOURNAL_VERSION},
             "unsupported benchmark journal version")
    expected_start = {"event": "study_started", "plan_sha256": plan_sha}
    if journal_version >= 2:
        expected_start["journal_version"] = journal_version
    _require(events and events[0] == expected_start,
             "missing benchmark start binding")
    scheduled = [(task, seed) for task in tasks for seed in plan["seeds"]]
    attempts, calls, finished, returned, latencies = {}, {}, {}, [], []
    evaluations, executions, environments = {}, {}, {}
    memory_lookups = {}
    study_finished = False
    study_wall = None
    for event in events[1:]:
        _require(not study_finished, "events appear after study completion")
        kind = event["event"]
        if kind == "study_finished":
            _require(event["attempts_finished"] == len(finished) == len(scheduled)
                     and _finite(event["elapsed_seconds"]), "study completion differs")
            study_finished, study_wall = True, event["elapsed_seconds"]
            continue
        index = event["attempt_index"]
        _require(type(index) is int and 0 <= index < len(scheduled), "invalid attempt index")
        if kind == "attempt_started":
            task, seed = scheduled[index]
            _require(index == len(attempts) and len(finished) == index
                     and event["task_id"] == task.task_id
                     and event["scenario_id"] == task.scenario_id and event["seed"] == seed,
                     "attempt order or identity differs")
            attempts[index] = event
            continue
        _require(index in attempts and index not in finished, "event outside an active attempt")
        if kind == "environment_finished":
            _require(index not in environments and type(event["cleanup_verified"]) is bool
                     and (event["cost"] is None or type(event["cost"]) is dict)
                     and (event["execution_receipt"] is None
                          or type(event["execution_receipt"]) is dict),
                     "invalid environment closure record")
            environments[index] = event
            continue
        _require(index not in environments or kind == "attempt_finished",
                 "event appears after environment closure")
        if kind in {"memory_lookup_started", "memory_lookup_returned", "memory_lookup_failed"}:
            generation = event["generation_index"]
            key = (index, generation)
            _require(plan.get("workflow_memory") is not None and index not in evaluations,
                     "unregistered workflow memory lookup")
            if kind == "memory_lookup_started":
                expected_index = sum(attempt_index == index for attempt_index, _ in memory_lookups)
                _require(type(generation) is int and generation == expected_index
                         and generation < plan["budget"]["max_steps"] and key not in calls
                         and (generation == 0 or calls.get((index, generation - 1), {}).get(
                             "status") == "generation_returned"), "memory lookup order differs")
                memory_lookups[key] = {"status": "pending", "elapsed_seconds": None}
            else:
                _require(key in memory_lookups and memory_lookups[key]["status"] == "pending"
                         and _finite(event["elapsed_seconds"]), "memory lookup completion differs")
                if kind == "memory_lookup_returned":
                    _require(all(type(event.get(name)) is int and event[name] >= 0
                                 for name in ("query_tokens", "returned_tokens"))
                             and type(event.get("candidate_ids")) is list
                             and all(type(value) is str for value in event["candidate_ids"]),
                             "invalid memory result cost")
                memory_lookups[key] = {**event, "status": kind}
            continue
        if kind in {"execution_started", "execution_finished"}:
            execution_index = event["execution_index"]
            key = (index, execution_index)
            if kind == "execution_started":
                expected_index = sum(attempt_index == index for attempt_index, _ in executions)
                response = calls.get(key)
                _require(type(execution_index) is int and execution_index == expected_index
                         and response and response["status"] == "generation_returned"
                         and response["usage_valid"] and response["backend_matches"]
                         and index not in evaluations, "invalid execution start")
                executions[key] = {"response_available": None, "elapsed_seconds": None}
            else:
                _require(key in executions and executions[key]["response_available"] is None
                         and type(event["response_available"]) is bool
                         and _finite(event["elapsed_seconds"]), "invalid execution result")
                executions[key] = event
            continue
        if kind == "evaluation_started":
            _require(index not in evaluations, "duplicate evaluation start")
            evaluations[index] = {"score_available": None, "elapsed_seconds": None}
            continue
        if kind == "evaluation_finished":
            _require((index in evaluations and evaluations[index]["score_available"] is None)
                     or (journal_version == 1 and index not in evaluations),
                     "evaluation lacks a start or is duplicated")
            _require(_finite(event["elapsed_seconds"])
                     and type(event["score_available"]) is bool, "invalid evaluation record")
            evaluations[index] = event
            continue
        if kind == "attempt_finished":
            _require(event["status"] in {"complete", "infrastructure_error", "interrupted"}
                     and _finite(event["elapsed_seconds"])
                     and event["cleanup_verified"] in (True, False, None),
                     "invalid attempt outcome")
            if event["status"] == "complete":
                _require(type(event["success"]) is bool and event["cleanup_verified"] is True,
                         "completed attempt lacks score or cleanup")
                _require(index in evaluations and evaluations[index]["score_available"],
                         "completed attempt lacks verifier accounting")
                _require(journal_version < 3 or (
                    index in environments and environments[index]["cleanup_verified"] is True),
                    "completed attempt lacks environment closure accounting")
            else:
                _require(event["success"] is None and event["episode_sha256"] is None,
                         "unknown attempt has a claimed score")
            finished[index] = event
            continue
        _require(kind in {
            "generation_started", "generation_returned", "generation_failed", "generation_rejected",
        }, "unknown benchmark event")
        generation = event["generation_index"]
        key = (index, generation)
        if kind == "generation_started":
            expected_index = sum(attempt_index == index for attempt_index, _ in calls)
            _require(type(generation) is int and generation == expected_index
                     and generation < plan["budget"]["max_steps"]
                     and event["seed"] == scheduled[index][1] + generation
                     and (generation == 0 or calls[(index, generation - 1)]["status"]
                          == "generation_returned")
                     and index not in evaluations,
                     "generation order, seed or budget differs")
            _require(plan.get("workflow_memory") is None or memory_lookups.get(key, {}).get(
                "status") == "memory_lookup_returned", "generation lacks its frozen memory lookup")
            calls[key] = {"status": "pending"}
        else:
            _require(key in calls and calls[key]["status"] == "pending"
                     and _finite(event["elapsed_seconds"]), "generation completion differs")
            calls[key] = event
            calls[key]["status"] = kind
            latencies.append(event["elapsed_seconds"])
            if kind == "generation_returned":
                _require(type(event["usage_valid"]) is bool
                         and type(event["backend_matches"]) is bool, "invalid response flags")
                for name in ("prompt_tokens", "completion_tokens"):
                    _require((event["usage_valid"] and type(event[name]) is int and event[name] >= 0)
                             or (not event["usage_valid"] and event[name] is None),
                             "invalid returned usage")
                returned.append(event)
            elif "usage" in event or "usage_complete" in event or "request_dispatched" in event:
                dispatched = event.get("request_dispatched")
                usage = event.get("usage")
                complete = event.get("usage_complete", False)
                _require(dispatched is None or type(dispatched) is bool,
                         "invalid failed request dispatch state")
                _require(type(complete) is bool, "invalid failure usage completeness")
                _require(usage is None or (type(usage) is dict and set(usage) == {
                    "prompt_tokens", "completion_tokens", "total_tokens",
                } and all(value is None or (type(value) is int and value >= 0)
                          for value in usage.values())), "invalid failure usage")
                _require(not complete or (usage is not None
                         and all(value is not None for value in usage.values())
                         and usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]),
                         "invalid complete failure usage")
    step_groups = {index: [] for index in attempts}
    for row in steps:
        index = row["attempt_index"]
        _require(index in step_groups and row["index"] == len(step_groups[index]),
                 "step order differs")
        response = calls.get((index, row["index"]))
        _require(response and response["status"] == "generation_returned"
                 and response["usage_valid"] and response["backend_matches"]
                 and all(row["step"][name] == response[name] for name in (
                     "prompt_tokens", "completion_tokens")), "step and response costs differ")
        step_groups[index].append(row["step"])
    completed, episode_indices = {}, set()
    for row in episode_rows:
        index = row["attempt_index"]
        _require(index in attempts and index not in episode_indices,
                 "episode lacks an attempt or is duplicated")
        episode_indices.add(index)
        episode = Episode.from_dict(row["episode"])
        task, seed = scheduled[index]
        _require(episode.task == task and episode.seed == seed
                 and episode.model_id == plan["model_id"] and episode.branch == "first"
                 and episode.replayed_steps == 0 and episode.experience_id == (
                     plan["workflow_memory"]["bank_sha256"] if plan.get("workflow_memory") else None)
                 and type(episode.success) is bool
                 and row["episode"]["steps"] == step_groups[index], "episode provenance differs")
        for name in ("max_steps", "max_tokens", "temperature", "prompt_version"):
            _require(episode.metadata.get(name) == plan["budget"][name], "episode budget differs")
        context = plan.get("context_management")
        _require(episode.metadata.get("context_policy") == (
            context["policy"] if context is not None else None
        ), "episode context policy differs")
        _require(episode.metadata.get("environment_id") == plan["environment_id"],
                 "episode environment differs")
        _require(not episode.steps or episode.metadata.get("backend") == plan["expected_backend"],
                 "episode inference backend differs")
        if index in finished and finished[index]["status"] == "complete":
            _require(episode.success == finished[index]["success"]
                     and fingerprint(row["episode"]) == finished[index]["episode_sha256"],
                     "episode provenance differs")
            completed[index] = episode
    _require(len(completed) == sum(row["status"] == "complete" for row in finished.values()),
             "completed attempt lacks an episode")
    successes = sum(episode.success for episode in completed.values())
    unknown = len(scheduled) - len(completed)
    counts = Counter(row["status"] for row in finished.values())
    generation_counts = Counter(row["status"] for row in calls.values())
    false_completion = sum(
        episode.termination == "completed" and not episode.success
        and not (episode.steps and explicit_failure(episode.steps[-1].action))
        for episode in completed.values())
    rate = successes / len(completed) if completed else None
    scenarios = {episode.task.scenario_id for episode in completed.values()}
    gate = plan["calibration_gate"]
    gate_status = "passed"
    reasons = []
    if not study_finished:
        reasons.append("study_incomplete")
    if unknown:
        reasons.append("unknown_outcomes")
    if len(scenarios) < gate["min_scenarios"]:
        reasons.append("insufficient_scenarios")
    if rate is None or not gate["min_success_rate"] <= rate <= gate["max_success_rate"]:
        reasons.append("success_rate_outside_frozen_range")
    if reasons:
        gate_status = "not_evaluable" if unknown or not study_finished else "failed"
    if plan["purpose"] == "first_attempt_comparison":
        gate_status, reasons = "not_applicable", []
    elif plan["evidence_scope"] == "synthetic_cpu":
        gate_status = "harness_only"
    unknown_cost = any(not _generation_token_cost_complete(row) for row in calls.values())
    known_usage = [
        {name: row[name] for name in ("prompt_tokens", "completion_tokens")}
        if row["status"] == "generation_returned" and row["usage_valid"] else row.get("usage") or {}
        for row in calls.values()
    ]
    environment_costs = [row["cost"] for row in environments.values()
                         if row["cost"] is not None]
    worker_costs = [cost["worker_cost"] for cost in environment_costs
                    if type(cost.get("worker_cost")) is dict]
    business_costs = [cost for cost in environment_costs
                      if type(cost.get("tool_counts")) is dict]
    for cost in environment_costs:
        for name in ("execution_close_seconds", "validation_seconds"):
            _require(name not in cost or _finite(cost[name]), "invalid environment cost")
    for cost in worker_costs:
        _require(all(type(cost.get(name)) is int and cost[name] >= 0
                     for name in ("action_attempts", "api_invocations", "upstream_requests")),
                 "invalid worker cost")
    for cost in business_costs:
        _require(type(cost.get("tool_calls")) is int and cost["tool_calls"] >= 0
                 and all(type(value) is int and value >= 0
                         for value in cost["tool_counts"].values()),
                 "invalid business tool cost")
    report = {
        "schema_version": REPORT_VERSION, "evidence_scope": plan["evidence_scope"],
        "plan_sha256": plan_sha, "run_status": "finished" if study_finished else "interrupted",
        "scheduled": len(scheduled), "attempted": len(attempts), "completed": len(completed),
        "successes": successes, "known_failures": len(completed) - successes,
        "infrastructure_errors": counts["infrastructure_error"],
        "interrupted_attempts": counts["interrupted"] + len(attempts) - len(finished),
        "uncommitted_episodes": len(episode_indices) - len(completed),
        "unstarted": len(scheduled) - len(attempts), "unknown_outcomes": unknown,
        "success_rate_completed_only": rate,
        "success_rate_all_scheduled": successes / len(scheduled) if not unknown else None,
        "success_bounds_all_scheduled": [
            successes / len(scheduled), (successes + unknown) / len(scheduled)],
        "first_attempts": len(completed), "recovered_suffixes": 0,
        "model_reported_complete": sum(
            episode.termination == "completed" for episode in completed.values()),
        "false_completion_count": false_completion,
        "latency_seconds": {
            "generation_p50": _percentile(latencies, 0.5),
            "generation_p95": _percentile(latencies, 0.95),
            "execution_p50": _percentile([
                row["elapsed_seconds"] for row in executions.values()
                if row["elapsed_seconds"] is not None], 0.5),
            "execution_p95": _percentile([
                row["elapsed_seconds"] for row in executions.values()
                if row["elapsed_seconds"] is not None], 0.95),
            "attempt_p50": _percentile([row["elapsed_seconds"] for row in finished.values()], 0.5),
            "attempt_p95": _percentile([row["elapsed_seconds"] for row in finished.values()], 0.95),
        },
        "cost": {
            "generation_usage_accounting": 2,
            "generation_calls": len(calls), "generation_returns": len(returned),
            "generation_failures": generation_counts["generation_failed"],
            "generation_rejections": generation_counts["generation_rejected"],
            "pending_generation_calls": generation_counts["pending"],
            "known_prompt_tokens": sum(row.get("prompt_tokens") or 0 for row in known_usage),
            "known_completion_tokens": sum(row.get("completion_tokens") or 0 for row in known_usage),
            "token_cost_complete": not unknown_cost,
            "generated_steps": len(steps), "replayed_steps": 0,
            "observed_generation_seconds": sum(latencies), "observed_study_seconds": study_wall,
            "evaluation_calls": len(evaluations),
            "evaluation_failures": sum(
                row["score_available"] is False for row in evaluations.values()),
            "pending_evaluation_calls": sum(
                row["score_available"] is None for row in evaluations.values()),
            "evaluation_call_accounting_complete": journal_version >= 2
                                                   or study_finished,
            "observed_evaluation_seconds": sum(
                row["elapsed_seconds"] for row in evaluations.values()
                if row["elapsed_seconds"] is not None),
            "execution_requests": len(executions),
            "execution_transport_failures": sum(
                row["response_available"] is False for row in executions.values()),
            "pending_execution_requests": sum(
                row["response_available"] is None for row in executions.values()),
            "observed_execution_seconds": sum(row["elapsed_seconds"] for row in executions.values()
                                              if row["elapsed_seconds"] is not None),
            "environment_closure_records": len(environments),
            "environment_cost_records": len(environment_costs),
            "known_native_api_invocations": sum(cost["api_invocations"] for cost in worker_costs),
            "known_native_upstream_requests": sum(
                cost["upstream_requests"] for cost in worker_costs),
            "native_worker_cost_complete": (
                all(cost.get("worker_cost_complete") is True for cost in environment_costs
                    if type(cost.get("worker_cost")) is dict) if worker_costs else None),
            "known_business_tool_calls": sum(cost["tool_calls"] for cost in business_costs),
            "business_worker_cost_complete": (
                all(cost.get("worker_cost_complete") is True for cost in business_costs)
                if business_costs else None),
            "business_tools": {
                name: sum(cost["tool_counts"].get(name, 0) for cost in business_costs)
                for name in ("document_searches", "business_queries", "write_attempts",
                             "committed_writes", "idempotent_retries", "tool_errors")
            },
            "observed_environment_closure_seconds": sum(
                cost.get("execution_close_seconds", 0) for cost in environment_costs),
            "observed_environment_validation_seconds": sum(
                cost.get("validation_seconds", 0) for cost in environment_costs),
            "external_resource_cost": manifest.get("resource_cost"),
            "interpretation": "Known tokens include returned responses and observed failure usage. "
                              "Only explicit pre-dispatch rejections have known zero server cost. "
                              "Missing failure usage or historical dispatch state leaves cost unknown. "
                              "Execution requests count action dispatches. "
                              "Pending evaluations have unknown latency. "
                              "Native worker counts and closure receipts come from private journals. "
                              "Resource costs are caller-supplied receipts.",
        },
        "calibration_gate": {"status": gate_status, "reasons": reasons, "thresholds": gate},
        "diagnostics": diagnose(list(completed.values())),
        "interpretation": (
            "Synthetic CPU fixtures verify harness behavior only."
            if plan["evidence_scope"] == "synthetic_cpu" else
            "Frozen first-attempt comparison. Interpret parameter and memory effects "
            "with the preregistered scenario-grouped comparison."
            if plan["purpose"] == "first_attempt_comparison" else
            "Baseline calibration on frozen training scenarios. Held-out transfer requires "
            "a separate preregistered study."),
    }
    if plan.get("workflow_memory") is not None:
        results = [row for row in memory_lookups.values()
                   if row["status"] == "memory_lookup_returned"]
        report["cost"]["workflow_memory"] = {
            "lookup_calls": len(memory_lookups), "returned_calls": len(results),
            "failed_calls": sum(row["status"] == "memory_lookup_failed"
                                for row in memory_lookups.values()),
            "pending_calls": sum(row["status"] == "pending" for row in memory_lookups.values()),
            "triggered_calls": sum(bool(row["candidate_ids"]) for row in results),
            "known_query_tokens": sum(row["query_tokens"] for row in results),
            "known_returned_tokens": sum(row["returned_tokens"] for row in results),
            "observed_seconds": sum(row["elapsed_seconds"] for row in memory_lookups.values()
                                    if row["elapsed_seconds"] is not None),
            "cost_complete": len(results) == len(memory_lookups),
            "token_unit": plan["workflow_memory"]["registration"].get("token_unit"),
        }
    return report


def synthetic_demo(output):
    """Exercise success, budget stop, premature completion and transport failure."""
    modes = ("success", "budget", "premature", "transport", "format")
    tasks = [Task(f"synthetic-{mode}_1", f"synthetic-{mode}", "train", mode) for mode in modes]
    backend = {"kind": "synthetic_cpu", "version": 1}
    plan = build_plan(
        [task.task_id for task in tasks], model_id="synthetic-cpu-fixture",
        environment_id="synthetic-state-machine-v1", expected_backend=backend,
        max_steps=2, evidence_scope="synthetic_cpu")

    class SyntheticModel:
        model_id = plan["model_id"]
        max_tokens = plan["budget"]["max_tokens"]
        temperature = plan["budget"]["temperature"]
        timeout = plan["budget"]["request_timeout"]

        def generate(self, messages, seed):
            instruction = next(message["content"] for message in messages
                               if message["role"] == "user" and "Task: " in message["content"])
            mode = instruction.rsplit("Task: ", 1)[1]
            if mode == "transport":
                raise ConnectionError("synthetic transport failure")
            return {
                "text": "finish" if mode == "premature" else "increment",
                "prompt_tokens": 10, "completion_tokens": 1, "backend": backend,
                "format_error": "synthetic invalid response" if mode == "format" else None,
            }

    class SyntheticWorld:
        def __init__(self, task):
            self.mode, self.value, self.done = task.instruction, 0, False

        def execute(self, action):
            if action == "increment":
                self.value += 1
                self.done = self.mode == "success" and self.value == 2
            elif action == "finish":
                self.done = True
            return str(self.value)

        def completed(self):
            return self.done

        def evaluate(self):
            return self.mode == "success" and self.value == 2

        def close(self):
            pass

    return run_benchmark(plan, fingerprint(plan), tasks, SyntheticModel(), SyntheticWorld, output=output)
