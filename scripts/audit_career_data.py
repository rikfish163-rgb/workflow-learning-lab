"""Read-only, aggregate audit of private train-only career SFT exports."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

from scripts.career_9b_sft import (
    PLAN_SCHEMA,
    ROW_FIELDS,
    encode_rows,
    require,
    validate_dataset,
    validate_encoded,
)
from scripts.export_career_sft import REPLAY_COST_FIELDS, RUN_FILES, _validate_ticket_cost
from scripts.inspect_training_assets import file_sha256
from wll.benchmark import _snapshot_cost, report_benchmark, validate_plan
from wll.prompt_context import CONTEXT_INSTRUCTION, OMITTED_READ_INSTRUCTION
from wll.prompts import SYSTEMS
from wll.protocol import Episode, fingerprint
from wll.ticket_tools import _json_action
from wll.ticket_workflow import workflow_tool_schemas
from wll.training import export_first_attempt_examples

AUDIT_SCHEMA = "wll-career-data-audit-v1"
PUBLIC_TOOLS = {tool["name"]: tool["inputSchema"] for tool in workflow_tool_schemas()}
SUPERVISOR_FIELDS = {
    "environment_id", "product_context", "tenant_id", "permissions", "document_date",
    "document_index_sha256", "tools", "responseSchema",
}
VERIFIER_FIELDS = {
    "goal", "goals", "eval_goal", "eval_goals", "evaluation_goal", "evaluation_goals",
    "evaluator_goal", "evaluator_goals", "assertion", "assertions", "hidden_assertion",
    "hidden_assertions", "evaluation_assertions", "eval_assertions", "test_assertions",
    "evaluator_feedback", "test_feedback", "task_solution", "task_solutions",
    "ground_truth", "verifier_internals", "controller_goals", "controller_changes",
}
SOURCE_COST_FIELDS = (
    "all_scheduled", "all_unknown_outcomes", "source_known_failures",
    "source_infrastructure_errors", "source_interrupted_attempts", "source_gpu_service_seconds",
    "replay_generations", "replay_scheduled", "replay_episodes", "replay_completed_episodes",
    "replay_failed_episodes", "replay_interrupted_episodes", "replay_infrastructure_errors",
    "replay_unknown_outcomes", "replay_execution_attempts", "replay_execution_failures",
    "replay_pending_executions", "replay_execution_seconds", "replay_evaluation_calls",
    "replay_evaluation_failures", "replay_pending_evaluations", "replay_evaluation_seconds",
    "replay_missing_cost_records", "replay_cost_complete", *REPLAY_COST_FIELDS,
    "dataset_validation_calls", "dataset_validation_seconds", "export_and_replay_seconds",
)
BENCHMARK_COST_FIELDS = (
    "generation_usage_accounting", "generation_calls", "generation_returns", "generation_failures", "generation_rejections",
    "pending_generation_calls", "known_prompt_tokens", "known_completion_tokens",
    "token_cost_complete", "generated_steps", "replayed_steps", "observed_generation_seconds",
    "observed_study_seconds", "evaluation_calls", "evaluation_failures", "pending_evaluation_calls",
    "evaluation_call_accounting_complete", "observed_evaluation_seconds", "execution_requests",
    "execution_transport_failures", "pending_execution_requests", "observed_execution_seconds",
    "environment_closure_records", "environment_cost_records", "known_business_tool_calls",
    "business_worker_cost_complete", "execution_close_seconds", "validation_seconds",
    "external_resource_gpu_seconds",
)


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError("nonfinite JSON constant")


def _parse(text):
    return json.loads(text, object_pairs_hook=_unique_pairs, parse_constant=_invalid_constant)


def _read_json(path):
    return _parse(Path(path).read_text(encoding="utf-8"))


def _read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [_parse(line) for line in stream if line.strip()]


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _count(value):
    return type(value) is int and value >= 0


def _sha(value):
    return type(value) is str and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


def _distribution(values):
    values = sorted(values)
    if not values:
        return dict(count=0, total=0, minimum=None, maximum=None, mean=None,
                    p50=None, p90=None, p95=None, p99=None)
    return {
        "count": len(values), "total": sum(values), "minimum": values[0], "maximum": values[-1],
        "mean": sum(values) / len(values),
        **{name: values[max(0, math.ceil(quantile * len(values)) - 1)]
           for name, quantile in (("p50", .5), ("p90", .9), ("p95", .95), ("p99", .99))},
    }


def _duplicates(values):
    counts = Counter(values)
    repeated = [count for count in counts.values() if count > 1]
    return {
        "rows": sum(counts.values()), "distinct": len(counts),
        "duplicate_groups": len(repeated), "rows_in_duplicate_groups": sum(repeated),
        "excess_rows": sum(count - 1 for count in repeated),
    }


def _has_verifier_content(value):
    """Inspect structured payloads without treating ordinary prose as verifier data."""
    if type(value) is dict:
        return any(
            key.lower() in VERIFIER_FIELDS or _has_verifier_content(item)
            for key, item in value.items()
        )
    if type(value) is list:
        return any(_has_verifier_content(item) for item in value)
    if type(value) is str and value.lstrip().startswith(("{", "[")):
        try:
            parsed = _parse(value)
        except ValueError:
            return False
        return _has_verifier_content(parsed)
    return False


def _validate_boundary(rows, manifest):
    # Feedback exclusion flags belong to the receipt, outside actor messages.
    require(not _has_verifier_content({
        key: value for key, value in manifest.items() if key != "content_policy"
    }), "verifier payload in export metadata")
    for row in rows:
        messages = row["messages"]
        require(messages[0]["content"] in {
            SYSTEMS[version] + suffix
            for version in ("ticket-json-v1", "ticket-json-v2")
            for suffix in ("", CONTEXT_INSTRUCTION, CONTEXT_INSTRUCTION + OMITTED_READ_INSTRUCTION)
        }, "unbound system prompt")
        supervisor, separator, instruction = messages[1]["content"].partition("\nTask: ")
        require(separator and supervisor.startswith("Supervisor: "), "public task envelope differs")
        public = _parse(supervisor.removeprefix("Supervisor: "))
        require(type(public) is dict and set(public) == SUPERVISOR_FIELDS,
                "public supervisor fields differ")
        require(not _has_verifier_content(public) and not _has_verifier_content(instruction)
                and not any(_has_verifier_content(message["content"]) for message in messages[2:]),
                "verifier payload in actor history")
        action = _json_action(messages[-1]["content"])
        require(type(action["name"]) is str and action["name"] in PUBLIC_TOOLS
                and type(action["arguments"]) is dict, "unsupported target tool envelope")
        schema = PUBLIC_TOOLS[action["name"]]
        require(set(action["arguments"]) <= set(schema["properties"])
                and set(schema.get("required", ())) <= set(action["arguments"]),
                "target argument fields differ")


def _admitted_rows(rows, manifest):
    train = manifest.get("allowed_train_scenarios", [])
    dev, test = manifest.get("excluded_dev_scenarios", []), manifest.get("excluded_test_scenarios", [])
    if any(type(scope) is not list for scope in (train, dev, test)):
        return []
    excluded = dev + test
    if (type(train) is not list
            or not all(type(value) is str for value in train + excluded)
            or not set(train).isdisjoint(excluded)):
        return []
    result = []
    for row in rows:
        if (type(row) is not dict or set(row) != ROW_FIELDS or row["split"] != "train"
                or row["scenario_id"] not in train or row["scenario_id"] in excluded):
            continue
        messages = row["messages"]
        if (type(messages) is list and len(messages) >= 3 and all(
                type(message) is dict and set(message) == {"role", "content"}
                and type(message["role"]) is str and type(message["content"]) is str
                for message in messages)
                and all(type(row[key]) is str for key in (
                    "task_id", "scenario_id", "source_model", "source_episode_hash"))):
            result.append(row)
    return result


def _length_counts(total, skipped):
    return {"kept_rows": total - skipped, "skipped_overlength_rows": skipped}


def _diversity(rows, episodes, accounting):
    scenarios = Counter(row["scenario_id"] for row in rows)
    models = Counter(row["source_model"] for row in rows)
    episode_rows = Counter(row["source_episode_hash"] for row in rows)
    by_episode = {episode["source_episode_hash"]: episode for episode in episodes}
    represented = [by_episode[digest] for digest in episode_rows if digest in by_episode]
    scenario_episodes = Counter(episode["scenario_id"] for episode in represented)
    full = _duplicates(tuple((message["role"], message["content"]) for message in row["messages"])
                       for row in rows)
    targets = _duplicates(row["messages"][-1]["content"] for row in rows)
    tools, canonical, document_sources = Counter(), set(), set()
    skipped_tools, skipped_scenarios = Counter(), Counter()
    tool_input_lengths = {}
    invalid_actions = 0
    for index, row in enumerate(rows):
        skipped = accounting is not None and accounting[index]["skipped"]
        if skipped:
            skipped_scenarios[row["scenario_id"]] += 1
        try:
            action = _json_action(row["messages"][-1]["content"])
        except (ValueError, TypeError):
            invalid_actions += 1
        else:
            name = action["name"]
            if type(name) is str and name in PUBLIC_TOOLS and type(action["arguments"]) is dict:
                tools[name] += 1
                if accounting is not None:
                    tool_input_lengths.setdefault(name, []).append(accounting[index]["input_tokens"])
                if skipped:
                    skipped_tools[name] += 1
                canonical.add(json.dumps(action, sort_keys=True, ensure_ascii=False))
            else:
                invalid_actions += 1
        # Count citation identities internally. Citation text and paths never leave the audit.
        for message in row["messages"][3:-1:2]:
            try:
                reply = _parse(message["content"])
            except ValueError:
                continue
            if (type(reply) is dict and set(reply) == {"observation_id", "value"}
                    and type(reply["observation_id"]) is int and reply["observation_id"] > 0):
                reply = reply["value"]
            if type(reply) is not dict or type(reply.get("result")) is not dict:
                continue
            hits = reply["result"].get("hits", [])
            if type(hits) is list:
                for hit in hits:
                    if type(hit) is dict and all(type(hit.get(key)) is str
                                                for key in ("source", "doc_id", "version")):
                        document_sources.add((hit["source"], hit["doc_id"], hit["version"]))
    tool_selection = scenario_selection = None
    if accounting is not None:
        tool_selection = {
            name: {
                **_length_counts(count, skipped_tools[name]),
                "min_context_tokens_for_one_row": min(tool_input_lengths[name]),
                "min_context_tokens_for_all_rows": max(tool_input_lengths[name]),
            }
            for name, count in sorted(tools.items())
        }
        scenario_selection = sorted(
            (_length_counts(count, skipped_scenarios[name]) for name, count in scenarios.items()),
            key=lambda counts: (counts["kept_rows"], counts["skipped_overlength_rows"]),
        )
    return {
        "rows_analyzed": len(rows),
        "scenarios": {
            "distinct": len(scenarios), "rows_per_scenario": _distribution(scenarios.values()),
            "episodes_per_scenario": _distribution(scenario_episodes.values()),
            "length_selection": scenario_selection,
        },
        "sources": {
            "distinct_models": len(models), "rows_per_model": _distribution(models.values()),
            "distinct_backends": len({episode["backend_sha256"] for episode in represented}),
            "distinct_collection_plans": len({
                episode["benchmark_plan_sha256"] for episode in represented
            }),
            "distinct_document_sources": len(document_sources),
        },
        "episodes": {
            "manifest_episodes": len(episodes), "represented_episodes": len(episode_rows),
            "distinct_tasks": len({row["task_id"] for row in rows}),
            "distinct_task_seed_pairs": len({
                (episode["task_id"], episode["seed"]) for episode in represented
            }),
            "rows_per_episode": _distribution(episode_rows.values()),
        },
        "actions": {
            "public_tool_counts": dict(sorted(tools.items())), "distinct_tools": len(tools),
            "distinct_canonical_actions": len(canonical), "invalid_targets": invalid_actions,
            "public_tool_length_selection": tool_selection,
        },
        "duplicates": {
            "full_history_and_target": full, "repeated_target_text": targets,
            "repeated_target_distinct_context_excess_rows": full["distinct"] - targets["distinct"],
        },
    }


def _validate_proof(manifest, proof, evidence):
    episodes = manifest["episodes"]
    hashes = [episode["source_episode_hash"] for episode in episodes]
    require(type(proof) is dict and proof.get("source_episode_hashes") == hashes,
            "replay episode coverage differs")
    require(proof.get("observation_equality") is True
            and type(proof.get("model_calls")) is int and proof["model_calls"] == 0
            and proof.get("independent_public_holdout_evaluated") is False,
            "replay equality and zero-generation attestations required")
    require(all(episode["benchmark_plan_sha256"] == proof.get("source_plan_sha256")
                for episode in episodes), "replay source plan differs")
    require(not _has_verifier_content(proof), "verifier payload in replay proof")
    costs = proof.get("replay_costs")
    require(type(costs) is list and len(costs) == len(episodes), "replay cost coverage differs")
    for cost in costs:
        _validate_ticket_cost(cost, cost["environment_id"], complete=True)
    identity = manifest.get("source_identity")
    if identity is not None:
        require(proof.get("source_identity") == identity
                and identity["benchmark_plan_sha256"] == proof["source_plan_sha256"]
                and identity["split_manifest_sha256"] == manifest["split_manifest_sha256"],
                "replay source identity differs")
        require(all(
            episode["benchmark_report_sha256"] == identity["benchmark_files_sha256"]["report.json"]
            and episode["backend_sha256"] == identity["backend_sha256"] for episode in episodes
        ), "episode receipt identity differs")
    source_cost = manifest["source_cost"]
    for field in SOURCE_COST_FIELDS:
        if field not in source_cost:
            continue
        value = source_cost[field]
        if field == "replay_cost_complete":
            require(value is True, "replay costs are incomplete")
        else:
            require(_finite(value) if field.endswith("_seconds") else _count(value),
                    "source cost scalar type differs")
    for name, field in REPLAY_COST_FIELDS.items():
        if name in source_cost:
            require((_finite(source_cost[name]) if field.endswith("_seconds")
                     else _count(source_cost[name]))
                    and source_cost[name] == sum(cost[field] for cost in costs),
                    "replay cost total differs")
    if "replay_episodes" in source_cost:
        require(type(source_cost["replay_episodes"]) is int
                and source_cost["replay_episodes"] == len(costs), "replay episode total differs")
    if "replay_generations" in source_cost:
        require(type(source_cost["replay_generations"]) is int
                and source_cost["replay_generations"] == 0, "replay generated an action")
    for field in ("replay_scheduled", "replay_completed_episodes"):
        if field in source_cost:
            require(source_cost[field] == len(costs), "replay completion coverage differs")
    for field in (
        "replay_failed_episodes", "replay_interrupted_episodes", "replay_infrastructure_errors",
        "replay_unknown_outcomes", "replay_missing_cost_records", "replay_transport_errors",
        "replay_pending_executions", "replay_pending_evaluations",
        "replay_execution_failures", "replay_evaluation_failures",
    ):
        if field in source_cost:
            require(source_cost[field] == 0, "successful export has incomplete replay work")
    if evidence is None:
        require("replay_evidence_sha256" not in manifest
                and "replay_evidence_sha256" not in proof, "declared replay evidence is missing")
        return costs
    require(evidence.get("source_identity") == identity == proof.get("source_identity")
            and evidence.get("source_cost") == source_cost, "replay evidence binding differs")
    require(evidence.get("status") == evidence.get("phase") == "complete"
            and evidence.get("validated_success") is True
            and evidence.get("dataset_validation_status") == "complete",
            "replay evidence is incomplete")
    attempts = evidence["attempts"]
    require([attempt["source_episode_hash"] for attempt in attempts] == hashes
            and [attempt["cost"] for attempt in attempts] == costs, "replay attempt coverage differs")
    require(all(_count(attempt["source_attempt_index"]) for attempt in attempts)
            and len({attempt["source_attempt_index"] for attempt in attempts}) == len(attempts),
            "replay source attempt identities differ")
    for attempt, episode in zip(attempts, episodes, strict=True):
        require(attempt["status"] == "complete" and attempt["independent_success"] is True
                and attempt["observation_equality"] is True
                and attempt["cost_accounting_complete"] is True
                and type(attempt["model_calls"]) is int and attempt["model_calls"] == 0
                and type(attempt["observations_checked"]) is int
                and attempt["observations_checked"] == attempt["cost"]["actions_received"]
                and _finite(attempt["elapsed_seconds"])
                and all(attempt[key] == episode[key] for key in ("task_id", "scenario_id", "seed")),
                "replay attempt lacks independent verification")
        events = attempt["events"]
        action_count = attempt["cost"]["actions_received"]
        require([event["event"] for event in events] == [
            *[kind for _ in range(action_count)
              for kind in ("execution_started", "execution_finished")],
            "evaluation_started", "evaluation_finished", "environment_finished",
        ], "replay event order differs")
        require(all(type(event["execution_index"]) is int and event["execution_index"] == index
                    for index in range(action_count)
                    for event in events[2 * index:2 * index + 2]),
                "replay execution identity differs")
        require(events[-1]["cleanup_verified"] is True
                and events[-1]["cost"] == attempt["cost"], "replay closure receipt differs")
    require(not _has_verifier_content(evidence), "verifier payload in replay evidence")
    expected = {
        "replay_scheduled": len(attempts), "replay_episodes": len(attempts),
        "replay_completed_episodes": len(attempts), "replay_failed_episodes": 0,
        "replay_interrupted_episodes": 0, "replay_infrastructure_errors": 0,
        "replay_unknown_outcomes": 0, "replay_missing_cost_records": 0,
        "replay_generations": 0,
    }
    for name, value in expected.items():
        require(type(source_cost.get(name)) is int and source_cost[name] == value,
                "replay completion totals differ")
    require(source_cost.get("replay_cost_complete") is True, "replay costs are incomplete")
    events = [event for attempt in attempts for event in attempt["events"]]
    for prefix, started, finished, available in (
        ("execution", "execution_started", "execution_finished", "response_available"),
        ("evaluation", "evaluation_started", "evaluation_finished", "score_available"),
    ):
        starts = [event for event in events if event["event"] == started]
        results = [event for event in events if event["event"] == finished]
        count_name = "attempts" if prefix == "execution" else "calls"
        require(type(source_cost[f"replay_{prefix}_{count_name}"]) is int
                and source_cost[f"replay_{prefix}_{count_name}"] == len(starts)
                and len(starts) == len(results), "replay event accounting differs")
        require(all(event[available] is True and _finite(event["elapsed_seconds"])
                    for event in results), "replay event lacks a result")
        require(type(source_cost[f"replay_{prefix}_failures"]) is int
                and source_cost[f"replay_{prefix}_failures"] == 0
                and type(source_cost[f"replay_pending_{prefix}s"]) is int
                and source_cost[f"replay_pending_{prefix}s"] == 0
                and _finite(source_cost[f"replay_{prefix}_seconds"])
                and source_cost[f"replay_{prefix}_seconds"]
                == sum(event["elapsed_seconds"] for event in results),
                "replay event totals differ")
    require(type(evidence["dataset_validation_calls"]) is int
            and evidence["dataset_validation_calls"] == source_cost["dataset_validation_calls"] == 1
            and _finite(evidence["dataset_validation_seconds"])
            and evidence["dataset_validation_seconds"] == source_cost["dataset_validation_seconds"],
            "dataset validation cost differs")
    return costs


def _validate_split(manifest, plan, split, registration):
    require(type(split["task_ids"]) is list and bool(split["task_ids"])
            and all(type(task) is str for task in split["task_ids"])
            and len(set(split["task_ids"])) == len(split["task_ids"])
            and type(split["seeds"]) is list and bool(split["seeds"])
            and all(type(seed) is int and 0 <= seed < 2**31 for seed in split["seeds"])
            and len(set(split["seeds"])) == len(split["seeds"]),
            "frozen task and seed selection differs")
    require(set(split["allowed_train_scenarios"]) == set(manifest["allowed_train_scenarios"])
            and set(split["excluded_dev_scenarios"]) == set(manifest["excluded_dev_scenarios"])
            and set(split["excluded_test_scenarios"]) == set(manifest["excluded_test_scenarios"]),
            "frozen scenario scopes differ")
    require(all(episode["task_id"] in split["task_ids"] and episode["seed"] in split["seeds"]
                for episode in manifest["episodes"]), "episode leaves the frozen task selection")
    if plan is not None:
        require(plan["task_ids"] == split["task_ids"] and plan["seeds"] == split["seeds"],
                "collection task and seed selection differs")
    if "suite_sha256" not in split:
        return
    require(registration is not None and fingerprint(registration) == split["suite_sha256"]
            and registration["schema_version"] == "wll-ticket-suite-v1",
            "frozen suite receipt differs")
    partitions = registration["partitions"]
    require(set(split["task_ids"]) <= set(partitions["train"]["task_ids"])
            and set(split["seeds"]) <= set(partitions["train"]["seeds"]),
            "selection leaves the frozen training partition")
    for partition, field in (
        ("train", "allowed_train_scenarios"), ("dev", "excluded_dev_scenarios"),
        ("test", "excluded_test_scenarios"),
    ):
        require(set(split[field]) == set(partitions[partition]["scenario_ids"])
                and set(split[field]) == {
                    role["scenario_id"] for role in registration["scenario_roles"]
                    if role["partition"] == partition
                }, "suite scenario roles differ")
    require(set(registration["known_exposed_train_scenarios"])
            <= set(partitions["train"]["scenario_ids"]), "exposed scenarios left training")


def _validate_source_run(directory, manifest, proof, evidence, rows):
    directory = Path(directory)
    plan = _read_json(directory / "plan.json")
    validate_plan(plan)
    require(plan["split"] == "train" and plan["evidence_scope"] == "real_model"
            and plan["budget"]["prompt_version"] in {"ticket-json-v1", "ticket-json-v2"}
            and {task.rsplit("_", 1)[0] for task in plan["task_ids"]}
            <= set(manifest["allowed_train_scenarios"])
            and set(plan["excluded_scenarios"]) == set(
                manifest["excluded_dev_scenarios"] + manifest["excluded_test_scenarios"]),
            "source plan leaves training scope")
    require(fingerprint(plan) == proof["source_plan_sha256"], "source plan fingerprint differs")
    identity = manifest.get("source_identity")
    if identity is not None:
        require(set(identity["benchmark_files_sha256"]) == set(RUN_FILES)
                and all(file_sha256(directory / name) == identity["benchmark_files_sha256"][name]
                        for name in RUN_FILES), "frozen source file differs")
        require(fingerprint(plan["expected_backend"]) == identity["backend_sha256"],
                "source backend differs")
    episodes = manifest["episodes"]
    require(all(episode["task_id"] in plan["task_ids"] and episode["seed"] in plan["seeds"]
                and episode["source_model"] == plan["model_id"] for episode in episodes),
            "episode leaves the selected plan")
    require(all(cost["environment_id"] == plan["environment_id"] for cost in proof["replay_costs"]),
            "replay environment differs from collection")
    report = _read_json(directory / "report.json")
    require(all(_count(report[field]) for field in (
        "scheduled", "successes", "known_failures", "unknown_outcomes",
        "infrastructure_errors", "interrupted_attempts",
    )) and report["plan_sha256"] == fingerprint(plan) and report["run_status"] == "finished"
            and report["evidence_scope"] == "real_model"
            and report["scheduled"] == len(plan["task_ids"]) * len(plan["seeds"])
            and report["scheduled"]
            == report["successes"] + report["known_failures"] + report["unknown_outcomes"],
            "source report denominator differs")
    source_cost = manifest["source_cost"]
    for cost_field, report_field in (
        ("all_scheduled", "scheduled"), ("all_unknown_outcomes", "unknown_outcomes"),
        ("source_known_failures", "known_failures"),
        ("source_infrastructure_errors", "infrastructure_errors"),
        ("source_interrupted_attempts", "interrupted_attempts"),
    ):
        if cost_field in source_cost:
            require(type(source_cost[cost_field]) is int
                    and source_cost[cost_field] == report[report_field], "source failure cost differs")
    if "benchmark" in source_cost:
        if "generation_usage_accounting" in source_cost["benchmark"]:
            current_report = report_benchmark(directory)
            snapshot = {**current_report, "cost": _snapshot_cost(
                current_report["cost"], report["cost"], _read_rows(directory / "events.jsonl"),
            )}
            require(snapshot == report, "source report differs from journals")
            report = current_report
        benchmark = {key: value for key, value in report["cost"].items()
                     if key not in {"interpretation", "external_resource_cost"}}
        resource = report["cost"].get("external_resource_cost")
        benchmark["external_resource_gpu_seconds"] = resource["gpu_seconds"] if resource else None
        require(benchmark == source_cost["benchmark"], "source generation and validation cost differs")
        require(all(_count(benchmark[field]) for field in (
            "generation_calls", "generation_returns", "generation_failures",
            "generation_rejections", "pending_generation_calls",
        )) and benchmark["generation_calls"] == sum(benchmark[field] for field in (
            "generation_returns", "generation_failures", "generation_rejections",
            "pending_generation_calls",
        )), "source generation denominator differs")
    source_rows = _read_rows(directory / "episodes.jsonl")
    source = {fingerprint(row["episode"]): row for row in source_rows}
    selected = []
    scheduled = [(task_id, seed) for task_id in plan["task_ids"] for seed in plan["seeds"]]
    for episode in episodes:
        record = source[episode["source_episode_hash"]]
        original = Episode.from_dict(record["episode"])
        require(original.task.split == "train" and original.branch == "first"
                and original.replayed_steps == 0 and original.experience_id is None
                and original.success is True and original.termination == "completed"
                and original.metadata["environment_id"] == plan["environment_id"]
                and original.metadata["backend"] == plan["expected_backend"]
                and original.metadata["prompt_version"] == plan["budget"]["prompt_version"]
                and original.model_id == plan["model_id"]
                and original.task.task_id == episode["task_id"]
                and original.task.scenario_id == episode["scenario_id"]
                and original.seed == episode["seed"], "source episode provenance differs")
        require(_count(record["attempt_index"]) and record["attempt_index"] < len(scheduled)
                and scheduled[record["attempt_index"]] == (original.task.task_id, original.seed),
                "source attempt identity differs")
        selected.append(original)
        if evidence is not None:
            attempt = next(attempt for attempt in evidence["attempts"]
                           if attempt["source_episode_hash"] == episode["source_episode_hash"])
            require(attempt["source_attempt_index"] == record["attempt_index"]
                    and attempt["observations_checked"] == len(original.steps),
                    "source replay prefix differs")
    expected_rows = {
        (row["source_episode_hash"], row["step_index"]): row
        for row in export_first_attempt_examples(selected)
    }
    require(all(row == expected_rows.get((row["source_episode_hash"], row["step_index"]))
                for row in rows), "actor-visible history or target differs from the frozen source")
    return plan, selected


def _validate_gpu(manifest, receipt):
    identity = manifest["source_identity"]
    require(receipt["plan_sha256"] == identity["gpu_plan_sha256"]
            and receipt["gpu"]["gpu_uuid"] == identity["gpu_uuid"]
            and receipt["status"] == identity["gpu_status"]
            and receipt["status"] in {"service_closed", "interrupted"}
            and _finite(receipt["observed_process_seconds"])
            and receipt["observed_process_seconds"] == manifest["source_cost"]["source_gpu_service_seconds"],
            "source GPU receipt differs")


def _validate_accounting(rows, audit, encoded):
    require(type(audit["max_length"]) is int and audit["max_length"] >= 2
            and audit["nonthinking_serving_prefix_equal"] is True, "encoding recipe differs")
    accounting = audit["rows"]
    require(type(accounting) is list and len(accounting) == len(rows),
            "encoding audit row coverage differs")
    first_prompts = {}
    for index, (source, record) in enumerate(zip(rows, accounting, strict=True)):
        require(type(record["source_row_index"]) is int and record["source_row_index"] == index
                and record["source_row_sha256"] == fingerprint(source),
                "encoding source row binding differs")
        require(all(_count(record[field]) for field in (
            "input_tokens", "supervised_tokens", "prompt_tokens", "first_prompt_tokens",
        )) and record["input_tokens"] >= 2 and record["supervised_tokens"] > 0
                and record["prompt_tokens"] > 0
                and record["input_tokens"] == record["prompt_tokens"] + record["supervised_tokens"],
                "encoding causal token accounting differs")
        skipped = record["input_tokens"] > audit["max_length"]
        require(type(record["skipped"]) is bool and record["skipped"] == skipped
                and record["reason"] == ("overlength" if skipped else None),
                "encoding length selection differs")
        digest = source["source_episode_hash"]
        first = first_prompts.setdefault(digest, record["first_prompt_tokens"])
        require(first > 0 and record["first_prompt_tokens"] == first,
                "first-prompt accounting differs")
    kept = [record for record in accounting if not record["skipped"]]
    skipped = [record for record in accounting if record["skipped"]]
    expected = {
        "raw_rows": len(rows), "encoded_rows": len(kept), "skipped_overlength_rows": len(skipped),
        "minimum_first_prompt_tokens": min(first_prompts.values()),
        "maximum_first_prompt_tokens": max(first_prompts.values()),
        "first_prompt_at_or_over_limit_episodes": sum(
            tokens >= audit["max_length"] for tokens in first_prompts.values()
        ),
    }
    for prefix, records in (("audited", accounting), ("kept", kept), ("skipped", skipped)):
        for field in ("input_tokens", "supervised_tokens"):
            expected[f"{prefix}_{field}"] = sum(record[field] for record in records)
    require(all(type(audit.get(key)) is int and audit[key] == value
                for key, value in expected.items()), "encoding aggregate accounting differs")
    if encoded is not None:
        require(len(encoded) == len(kept), "encoded row coverage differs")
        for row, record in zip(encoded, kept, strict=True):
            supervised = validate_encoded(row, audit["max_length"])
            require(len(row["input_ids"]) == record["input_tokens"]
                    and supervised == record["supervised_tokens"], "encoded row counts differ")
    return accounting


def _token_distributions(accounting):
    result = {}
    for name, records in (
        ("all_rows", accounting),
        ("kept_rows", [record for record in accounting if not record["skipped"]]),
        ("skipped_rows", [record for record in accounting if record["skipped"]]),
    ):
        result[name] = {
            field: _distribution(record[field] for record in records)
            for field in ("input_tokens", "prompt_tokens", "supervised_tokens")
        }
    return result


def _plan_artifacts(plan_path, plan_sha, dataset_sha, manifest_sha, manifest):
    plan_path = Path(plan_path)
    plan = _read_json(plan_path)
    require(plan_sha is None or (_sha(plan_sha) and file_sha256(plan_path) == plan_sha),
            "training plan pin differs")
    require(plan["schema_version"] == PLAN_SCHEMA
            and plan["dataset_sha256"] == dataset_sha
            and plan["data_manifest_sha256"] == manifest_sha
            and plan["rows_sha256"] == manifest["rows_sha256"]
            and plan["source_cost"] == manifest["source_cost"]
            and plan["recipe"]["enable_thinking"] is False
            and type(plan["recipe"]["max_length"]) is int
            and plan["recipe"]["max_length"] >= 2,
            "training plan export binding differs")
    paths = {}
    for field in ("encoded", "audit", "encoding_spec"):
        path = Path(plan[f"{field}_path"])
        if not path.is_absolute():
            path = plan_path.parent / path
        require(file_sha256(path) == plan[f"{field}_sha256"], "training artifact pin differs")
        paths[field] = path
    spec = _read_json(paths["encoding_spec"])
    require(all(plan.get(key) == value for key, value in spec.items()),
            "training encoding specification differs")
    return plan, paths


def audit_export(
    rows_path, manifest_path=None, *,
    manifest_sha256=None, replay_proof_path=None, replay_evidence_path=None, source_run=None,
    split_manifest_path=None, environment_registration_path=None, gpu_receipt_path=None,
    training_plan_path=None, training_plan_sha256=None, encoded_path=None,
    encoding_audit_path=None, tokenizer_path=None, tokenizer=None, max_length=None,
):
    """Return content-free aggregates and boolean/unknown checks without writing files.

    Input JSON/file errors raise ValueError or OSError. Semantic failures appear
    in ``failed_checks``. Omitted evidence has a null check and is listed in
    ``unverified_checks``. A tokenizer verifies all raw rows before length filtering.
    """
    require(tokenizer is None or tokenizer_path is None, "choose one tokenizer input")
    require(max_length is None or (type(max_length) is int and max_length >= 2),
            "positive causal context length required")
    require(training_plan_sha256 is None or training_plan_path is not None,
            "training plan required with its pin")
    rows_path = Path(rows_path)
    if rows_path.is_dir():
        rows_path = rows_path / "rows.jsonl"
    directory = rows_path.parent
    manifest_path = Path(manifest_path) if manifest_path else directory / "data-manifest.json"
    rows, manifest = _read_rows(rows_path), _read_json(manifest_path)
    require(type(manifest) is dict and bool(rows), "nonempty export and object manifest required")
    dataset_sha, manifest_sha = file_sha256(rows_path), file_sha256(manifest_path)
    checks = {}

    def check(name, function, *arguments):
        try:
            value = function(*arguments)
        except (ValueError, TypeError, KeyError, IndexError, StopIteration, OSError, OverflowError):
            checks[name] = False
            return None
        checks[name] = True
        return value

    checks["manifest_external_pin"] = None if manifest_sha256 is None else (
        _sha(manifest_sha256) and manifest_sha == manifest_sha256
    )
    check("dataset_contract", validate_dataset, rows, manifest, dataset_sha)
    if checks["dataset_contract"]:
        check("actor_content_boundary", _validate_boundary, rows, manifest)
    else:
        checks["actor_content_boundary"] = None
    admitted = rows if checks["dataset_contract"] else _admitted_rows(rows, manifest)
    episodes = manifest.get("episodes", [])
    if (type(episodes) is not list or not all(type(episode) is dict and all(
            type(episode.get(key)) is str for key in (
                "source_episode_hash", "task_id", "scenario_id", "source_model",
                "backend_sha256", "benchmark_plan_sha256",
            )) and type(episode.get("seed")) is int for episode in episodes)):
        episodes = []
    proof_path = Path(replay_proof_path) if replay_proof_path else directory / "replay-proof.json"
    evidence_path = (
        Path(replay_evidence_path) if replay_evidence_path else directory / "replay-evidence.json"
    )
    proof = check("replay_proof_readable", _read_json, proof_path)
    evidence = None
    if evidence_path.exists() or replay_evidence_path is not None:
        evidence = check("replay_evidence_readable", _read_json, evidence_path)
    else:
        checks["replay_evidence_readable"] = None
    declared_sha = manifest.get("replay_evidence_sha256")
    checks["replay_evidence_pin"] = None
    if declared_sha is not None or evidence is not None:
        checks["replay_evidence_pin"] = (
            evidence is not None and _sha(declared_sha)
            and file_sha256(evidence_path) == declared_sha
            and type(proof) is dict and proof.get("replay_evidence_sha256") == declared_sha
        )
    if proof is not None:
        check("replay_receipts", _validate_proof, manifest, proof, evidence)
    identity = manifest.get("source_identity")
    if type(identity) is not dict:
        identity = {}
    source_result = None
    run_path = Path(source_run) if source_run else (
        Path(identity["run_directory"]) if identity.get("run_directory") else None
    )
    checks["frozen_source"] = None
    if (run_path is not None and (run_path.exists() or source_run is not None)
            and checks["dataset_contract"] and proof is not None):
        source_result = check(
            "frozen_source", _validate_source_run, run_path, manifest, proof, evidence, rows,
        )
    plan = source_result[0] if source_result is not None else None
    coverage = {
        "allowed_train_scenarios": len(manifest["allowed_train_scenarios"])
        if type(manifest.get("allowed_train_scenarios")) is list else None,
        "selected_plan_scenarios": len({task.rsplit("_", 1)[0] for task in plan["task_ids"]})
        if plan is not None else None,
        "selected_plan_tasks": len(plan["task_ids"]) if plan is not None else None,
        "selected_plan_task_seed_pairs": len(plan["task_ids"]) * len(plan["seeds"])
        if plan is not None else None,
        "manifest_episodes_without_rows": len(episodes) - len({
            row["source_episode_hash"] for row in admitted
        } & {episode["source_episode_hash"] for episode in episodes}),
        "exported_first_attempt_episodes": len(episodes),
        "exported_recovery_suffix_episodes": 0 if checks["dataset_contract"] else None,
    }
    registration = None
    checks["environment_registration"] = None
    if environment_registration_path is not None:
        registration = check("environment_registration_readable",
                             _read_json, environment_registration_path)
        checks["environment_registration"] = (
            registration is not None
            and file_sha256(environment_registration_path)
            == identity.get("environment_registration_sha256")
            and (plan is None or registration.get("environment_id") == plan["environment_id"])
        )
    checks["frozen_split"] = None
    if split_manifest_path is not None:
        split = check("frozen_split_readable", _read_json, split_manifest_path)
        checks["frozen_split_pin"] = (
            split is not None
            and file_sha256(split_manifest_path) == manifest.get("split_manifest_sha256")
        )
        if split is not None:
            check("frozen_split", _validate_split, manifest, plan, split, registration)
    receipt_path = Path(gpu_receipt_path) if gpu_receipt_path else (
        Path(identity["gpu_receipt_path"]) if identity.get("gpu_receipt_path") else None
    )
    checks["source_gpu_receipt"] = None
    if receipt_path is not None and (receipt_path.exists() or gpu_receipt_path is not None):
        receipt = check("source_gpu_receipt_readable", _read_json, receipt_path)
        checks["source_gpu_receipt_pin"] = (
            receipt is not None and file_sha256(receipt_path) == identity.get("gpu_receipt_sha256")
        )
        if receipt is not None:
            check("source_gpu_receipt", _validate_gpu, manifest, receipt)

    training_plan, training_paths = None, {}
    checks["training_plan"] = None
    checks["training_plan_external_pin"] = None
    if training_plan_path is not None:
        value = check("training_plan", _plan_artifacts, training_plan_path, training_plan_sha256,
                      dataset_sha, manifest_sha, manifest)
        checks["training_plan_external_pin"] = checks["training_plan"] if training_plan_sha256 else None
        if value is not None:
            training_plan, training_paths = value
            require(max_length is None or max_length == training_plan["recipe"]["max_length"],
                    "audit context length differs from the training plan")
            max_length = training_plan["recipe"]["max_length"]
    encoded_path = Path(encoded_path) if encoded_path else training_paths.get("encoded")
    encoding_audit_path = (
        Path(encoding_audit_path) if encoding_audit_path else training_paths.get("audit")
    )
    encoded = check("encoded_rows_readable", _read_rows, encoded_path) if encoded_path else None
    audit = check("encoding_audit_readable", _read_json, encoding_audit_path) if encoding_audit_path else None
    if (type(audit) is dict and type(audit.get("max_length")) is int
            and audit["max_length"] >= 2):
        require(max_length is None or max_length == audit["max_length"],
                "audit context length differs from the encoding receipt")
        max_length = audit["max_length"]
    checks.update(token_masks=None, all_raw_causal_targets=None, nonthinking_prefix=None,
                  encoded_source_alignment=None, encoding_accounting=None)
    valid_encoded, invalid_masks = [], 0
    if encoded is not None:
        for row in encoded:
            try:
                supervised = validate_encoded(row, max_length or sys.maxsize)
            except (ValueError, TypeError, KeyError, IndexError):
                invalid_masks += 1
            else:
                valid_encoded.append({
                    "input_tokens": len(row["input_ids"]), "supervised_tokens": supervised,
                    "prompt_tokens": len(row["input_ids"]) - supervised, "skipped": False,
                })
        checks["token_masks"] = invalid_masks == 0
    accounting = None
    if audit is not None and checks["dataset_contract"]:
        accounting = check("encoding_accounting", _validate_accounting, rows, audit, encoded)
        if accounting is not None:
            require(max_length is None or max_length == audit["max_length"],
                    "audit context length differs from the encoding receipt")
            max_length = audit["max_length"]
            if encoded is not None:
                checks["encoded_source_alignment"] = True
                if audit["skipped_overlength_rows"] == 0:
                    checks["all_raw_causal_targets"] = checks["token_masks"]
    if training_plan is not None and encoded is not None:
        check("training_encoded_lengths", require, training_plan["encoded_lengths"] == [
            {"input_tokens": row["input_tokens"], "supervised_tokens": row["supervised_tokens"]}
            for row in valid_encoded
        ], "training encoded lengths differ")
        checks["training_encoded_pin"] = (
            file_sha256(encoded_path) == training_plan["encoded_sha256"]
        )
        if encoding_audit_path is not None:
            checks["training_encoding_audit_pin"] = (
                file_sha256(encoding_audit_path) == training_plan["audit_sha256"]
            )
    token_source = "saved_encoded" if encoded is not None else "unavailable"
    if accounting is not None:
        token_source = "encoding_receipt"
    if ((tokenizer is not None or tokenizer_path is not None)
            and checks.get("actor_content_boundary")
            and checks.get("frozen_source") is not False
            and checks.get("replay_receipts") is not False
            and checks["manifest_external_pin"] is not False):
        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                Path(tokenizer_path), local_files_only=True, trust_remote_code=False,
            )
        generated = check("tokenizer_reencoding", encode_rows, rows, tokenizer,
                          max_length or sys.maxsize)
        if generated is not None:
            generated_rows, generated_audit = generated
            accounting = generated_audit["rows"]
            token_source = "tokenizer_reencoding"
            checks.update(token_masks=checks["token_masks"] is not False,
                          all_raw_causal_targets=True, nonthinking_prefix=True)
            if encoded is not None:
                checks["encoded_exact_reencoding"] = encoded == generated_rows
            if audit is not None:
                checks["encoding_receipt_exact_reencoding"] = all(
                    audit.get(key) == value for key, value in generated_audit.items()
                )
    token_metrics = _token_distributions(accounting) if accounting is not None else {
        "all_rows": None, "kept_rows": _token_distributions(valid_encoded)["kept_rows"]
        if encoded is not None else None, "skipped_rows": None,
    }
    diversity = _diversity(admitted, episodes, accounting)
    diversity["rows_excluded_from_metrics"] = len(rows) - len(admitted)
    diversity["coverage"] = coverage
    cost = manifest.get("source_cost", {})
    if type(cost) is not dict:
        cost = {}
    benchmark = cost.get("benchmark", {})
    if type(benchmark) is not dict:
        benchmark = {}
    # Allowlist keys as well as values. Receipt labels can contain arbitrary private prose.
    safe_cost = {
        key: cost.get(key) if _finite(cost.get(key)) or type(cost.get(key)) is bool else None
        for key in SOURCE_COST_FIELDS
    }
    safe_cost["benchmark"] = {
        key: benchmark.get(key) if _finite(benchmark.get(key))
        or type(benchmark.get(key)) is bool else None for key in BENCHMARK_COST_FIELDS
    }
    failed = sorted(name for name, passed in checks.items() if passed is False)
    raw_history_mismatches = None
    if source_result is not None:
        raw_history_mismatches = sum(
            bool(step.raw_response) and step.raw_response != step.action
            for episode in source_result[1] for step in episode.steps[:-1]
        )
    return {
        "schema_version": AUDIT_SCHEMA, "evidence_scope": "training_export_audit",
        "status": "failed" if failed else "passed", "checks": checks, "failed_checks": failed,
        "unverified_checks": sorted(name for name, passed in checks.items() if passed is None),
        "diversity": diversity,
        "tokens": {
            "measurement_source": token_source, "max_length": max_length,
            "encoded_rows": len(encoded) if encoded is not None else None,
            "invalid_encoded_masks": invalid_masks,
            "nonthinking_prefix_receipt_attested": checks["encoding_accounting"] is True,
            **token_metrics,
        },
        "source_cost": safe_cost,
        "collection_history_raw_response_action_mismatches": raw_history_mismatches,
        "replay_detail_available": evidence is not None,
        "splits_frozen_before_collection_attested": manifest.get("splits_frozen_before_collection") is True,
        "workflow_improvement_evaluated": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    for name in (
        "replay-proof", "replay-evidence", "split-manifest", "environment-registration",
        "gpu-receipt", "training-plan", "encoded", "encoding-audit",
    ):
        parser.add_argument(f"--{name}", type=Path, dest=name.replace("-", "_") + "_path")
    parser.add_argument("--source-run", type=Path)
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--training-plan-sha256")
    parser.add_argument("--tokenizer-path", type=Path)
    parser.add_argument("--max-length", type=int)
    arguments = vars(parser.parse_args(argv))
    rows_path, manifest_path = arguments.pop("rows"), arguments.pop("manifest")
    try:
        result = audit_export(rows_path, manifest_path, **arguments)
    except (OSError, ValueError, TypeError, ImportError):
        print(json.dumps({"schema_version": AUDIT_SCHEMA, "status": "input_error",
                          "failed_checks": ["audit_input"]}))
        return 2
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return int(result["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
