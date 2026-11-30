"""Frozen four-arm first-attempt comparisons over verified benchmark journals.

The master contains private identifiers. Analysis returns aggregate outcomes,
cost coverage and summaries indexed by the master's frozen scenario order.
"""

from __future__ import annotations

import json
import math
import os
import random
from collections import Counter
from pathlib import Path
from statistics import NormalDist, mean

from . import benchmark
from .diagnostics import error_kind
from .prompts import SYSTEMS
from .protocol import fingerprint

COMPARISON_VERSION = "wll-study-comparison-v1"
REPORT_VERSION = "wll-study-analysis-v1"
BOOTSTRAP_SAMPLES = 2000
BOOTSTRAP_SEED = 0
ARMS = {
    "A": ("base", "off"),
    "B": ("base", "on"),
    "C": ("adapter", "off"),
    "D": ("adapter", "on"),
}
CONTRASTS = {
    "B_minus_A": ("A", "B"),
    "D_minus_C": ("C", "D"),
    "C_minus_A": ("A", "C"),
    "D_minus_B": ("B", "D"),
    "D_minus_A": ("A", "D"),
}
_EFFECTS = {
    "model": {"A": -0.5, "B": -0.5, "C": 0.5, "D": 0.5},
    "memory": {"A": -0.5, "B": 0.5, "C": -0.5, "D": 0.5},
    "interaction": {"A": 1, "B": -1, "C": -1, "D": 1},
}
_OUTCOME_FIELDS = (
    "scheduled", "attempted", "completed", "successes", "known_failures",
    "infrastructure_errors", "interrupted_attempts", "uncommitted_episodes",
    "unstarted", "unknown_outcomes", "first_attempts", "recovered_suffixes",
    "success_rate_completed_only", "success_rate_all_scheduled", "success_bounds_all_scheduled",
    "false_completion_count", "model_reported_complete",
)
_COST_NUMBERS = (
    "generation_calls", "generation_returns", "generation_failures", "generation_rejections",
    "pending_generation_calls", "known_prompt_tokens", "known_completion_tokens",
    "generated_steps", "replayed_steps", "observed_generation_seconds", "observed_study_seconds",
    "evaluation_calls", "evaluation_failures", "pending_evaluation_calls",
    "observed_evaluation_seconds", "execution_requests", "execution_transport_failures",
    "pending_execution_requests", "observed_execution_seconds", "environment_closure_records",
    "environment_cost_records", "known_native_api_invocations", "known_native_upstream_requests",
    "known_business_tool_calls", "observed_environment_closure_seconds",
    "observed_environment_validation_seconds",
)
_COST_FLAGS = (
    "token_cost_complete", "evaluation_call_accounting_complete",
    "native_worker_cost_complete", "business_worker_cost_complete",
)
_BUSINESS_COUNTS = (
    "document_searches", "business_queries", "write_attempts", "committed_writes",
    "idempotent_retries", "tool_errors",
)
_MEMORY_NUMBERS = (
    "lookup_calls", "returned_calls", "failed_calls", "pending_calls", "triggered_calls",
    "known_query_tokens", "known_returned_tokens", "observed_seconds",
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(value, label):
    _require(type(value) is str and len(value) == 64
             and all(character in "0123456789abcdef" for character in value),
             f"invalid {label}")


def _strings(values, label):
    _require(type(values) is list and bool(values)
             and all(type(value) is str and value and value.strip() == value for value in values)
             and len(values) == len(set(values)), f"invalid or duplicate {label}")


def _object(value, label):
    if isinstance(value, (str, Path)):
        value = json.loads(Path(value).read_text())
    _require(type(value) is dict, f"invalid {label}")
    return value


def validate_comparison(comparison):
    """Validate the master independently of outcomes or model dependencies."""
    _require(type(comparison) is dict and set(comparison) == {
        "schema_version", "suite_sha256", "partition", "task_ids", "scenario_ids",
        "seeds", "budget", "environment_id", "arms",
    }, "invalid comparison fields")
    _require(comparison["schema_version"] == COMPARISON_VERSION,
             "unsupported comparison version")
    _sha(comparison["suite_sha256"], "suite_sha256")
    _require(type(comparison["partition"]) is str
             and comparison["partition"] in {"train", "dev", "test"}, "invalid partition")
    _strings(comparison["task_ids"], "task identifiers")
    _strings(comparison["scenario_ids"], "scenario identifiers")
    ids = comparison["task_ids"]
    _require(all("_" in value and value.rsplit("_", 1)[0]
                 and value.rsplit("_", 1)[1].isdigit() for value in ids),
             "invalid task identifiers")
    _require({value.rsplit("_", 1)[0] for value in ids} == set(comparison["scenario_ids"]),
             "task and scenario membership differs")
    seeds = comparison["seeds"]
    _require(type(seeds) is list and bool(seeds)
             and all(type(seed) is int and 0 <= seed <= 2**31 - 1 for seed in seeds)
             and len(seeds) == len(set(seeds)), "invalid or duplicate seeds")
    _require(type(comparison["environment_id"]) is str
             and bool(comparison["environment_id"].strip()), "invalid environment_id")
    budget = comparison["budget"]
    _require(type(budget) is dict and set(budget) == {
        "max_steps", "max_tokens", "temperature", "request_timeout", "prompt_version",
    }, "invalid comparison budget fields")
    for name in ("max_steps", "max_tokens"):
        _require(type(budget[name]) is int and budget[name] > 0, f"invalid {name}")
    _require(type(budget["temperature"]) in (int, float)
             and math.isfinite(budget["temperature"]) and 0 <= budget["temperature"] <= 2
             and type(budget["request_timeout"]) in (int, float)
             and math.isfinite(budget["request_timeout"]) and budget["request_timeout"] > 0
             and type(budget["prompt_version"]) is str
             and budget["prompt_version"] in SYSTEMS, "invalid generation configuration")
    arms = comparison["arms"]
    _require(type(arms) is dict and set(arms) == set(ARMS), "four arms A/B/C/D required")
    for name, factors in ARMS.items():
        arm = arms[name]
        _require(type(arm) is dict and set(arm) == {
            "model_id", "model_factor", "memory_factor", "benchmark_plan_sha256",
            "expected_backend",
        }, f"invalid arm {name} fields")
        _require((arm["model_factor"], arm["memory_factor"]) == factors,
                 f"arm {name} factors differ")
        _require(type(arm["model_id"]) is str and bool(arm["model_id"].strip()),
                 f"invalid arm {name} model_id")
        _sha(arm["benchmark_plan_sha256"], f"arm {name} benchmark_plan_sha256")
        _require(type(arm["expected_backend"]) is dict and bool(arm["expected_backend"]),
                 f"invalid arm {name} expected_backend")
    try:
        json.dumps(comparison, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError("comparison must contain finite JSON values") from error
    for control, treatment in (("A", "B"), ("C", "D")):
        _require(arms[control]["model_id"] == arms[treatment]["model_id"]
                 and fingerprint(arms[control]["expected_backend"])
                 == fingerprint(arms[treatment]["expected_backend"]),
                 f"memory pair {control}/{treatment} model backend differs")


def _match_suite(comparison, suite):
    suite = _object(suite, "suite")
    _require(fingerprint(suite) == comparison["suite_sha256"], "frozen suite hash differs")
    partitions = suite.get("partitions")
    _require(type(partitions) is dict and set(partitions) == {"train", "dev", "test"},
             "invalid suite partitions")
    seen = set()
    for partition in partitions.values():
        _require(type(partition) is dict, "invalid suite partition")
        _strings(partition.get("task_ids"), "suite task identifiers")
        _strings(partition.get("scenario_ids"), "suite scenario identifiers")
        scenarios = set(partition["scenario_ids"])
        _require({task.rsplit("_", 1)[0] for task in partition["task_ids"]} == scenarios,
                 "suite task and scenario membership differs")
        _require(seen.isdisjoint(scenarios), "suite scenario partitions overlap")
        seen.update(scenarios)
    selected = partitions[comparison["partition"]]
    for name in ("task_ids", "scenario_ids", "seeds"):
        _require(fingerprint(selected.get(name)) == fingerprint(comparison[name]),
                 f"comparison suite {name} differs")
    _require(suite.get("environment_id") == comparison["environment_id"],
             "comparison suite environment differs")
    return selected


def _match_plan(comparison, name, plan):
    benchmark.validate_plan(plan)
    arm = comparison["arms"][name]
    _require(fingerprint(plan) == arm["benchmark_plan_sha256"],
             f"arm {name} frozen benchmark plan hash differs")
    _require(plan["split"] == comparison["partition"], f"arm {name} partition differs")
    for field in ("task_ids", "seeds", "budget", "environment_id"):
        _require(fingerprint(plan[field]) == fingerprint(comparison[field]),
                 f"arm {name} {field} differs")
    for field in ("model_id", "expected_backend"):
        _require(fingerprint(plan[field]) == fingerprint(arm[field]),
                 f"arm {name} {field} differs")
    if comparison["partition"] != "train":
        _require(plan["purpose"] == "first_attempt_comparison",
                 "held-out comparison requires first_attempt_comparison source plans")
    memory = plan.get("workflow_memory")
    if arm["memory_factor"] == "off":
        _require(memory is None, f"arm {name} memory-off plan has workflow memory")
        return None
    _require(type(memory) is dict, f"arm {name} memory-on plan lacks workflow memory")
    _sha(memory.get("bank_sha256"), f"arm {name} memory bank SHA")
    return memory["bank_sha256"]


def _shared_bank(banks):
    if "B" in banks and "D" in banks:
        _require(banks["B"] == banks["D"], "memory-on arms refer to different banks")


def freeze_comparison(path, comparison, *, plans=None, suite=None):
    """Exclusively persist the master before outcomes and return its JSON SHA.

    ``plans`` maps all four arms to plan objects or JSON paths. ``suite`` accepts
    its registration object or JSON path. These optional inputs validate frozen
    source identities without reading reports, tasks, traces or outcomes.
    """
    validate_comparison(comparison)
    if suite is not None:
        _match_suite(comparison, suite)
    if plans is not None:
        _require(type(plans) is dict and set(plans) == set(ARMS),
                 "freeze requires all four source plans")
        banks = {name: _match_plan(comparison, name, _object(plans[name], "benchmark plan"))
                 for name in ARMS}
        _shared_bank(banks)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(comparison, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    return fingerprint(comparison)


def wilson_interval(successes, trials, *, confidence=0.95):
    """Return a Wilson score interval, or None when there are no observations."""
    _require(type(successes) is int and type(trials) is int
             and 0 <= successes <= trials, "invalid binomial counts")
    _require(type(confidence) in (int, float) and math.isfinite(confidence)
             and 0 < confidence < 1, "invalid confidence level")
    if trials == 0:
        return None
    z = -NormalDist().inv_cdf((1 - confidence) / 2)
    rate = successes / trials
    denominator = 1 + z * z / trials
    center = (rate + z * z / (2 * trials)) / denominator
    radius = z * math.sqrt(rate * (1 - rate) / trials + z * z / (4 * trials * trials))
    radius /= denominator
    return [0.0 if successes == 0 else max(0.0, center - radius),
            1.0 if successes == trials else min(1.0, center + radius)]


def discordant_binomial_test(helped, harmed):
    """Exact two-sided McNemar/binomial p-value on discordant verified pairs."""
    _require(type(helped) is int and type(harmed) is int and helped >= 0 and harmed >= 0,
             "invalid discordant counts")
    trials = helped + harmed
    if trials == 0:
        return 1.0
    term, tail = 1, 1
    for count in range(1, min(helped, harmed) + 1):
        term = term * (trials - count + 1) // count
        tail += term
    return min(1.0, (2 * tail) / (1 << trials))


def _journal(path):
    raw = Path(path).read_text()
    _require(not raw or raw.endswith("\n"), "truncated benchmark journal")
    return [json.loads(line) for line in raw.splitlines()]


def _verify_snapshot(path, report, purpose, events):
    if not path.exists():
        return False
    saved = _object(path, "saved benchmark report")
    for name in ("schema_version", "plan_sha256"):
        _require(saved.get(name) == report[name], f"saved benchmark report {name} differs")
    for name in ("evidence_scope", "run_status", *_OUTCOME_FIELDS):
        if name in saved:
            _require(fingerprint(saved[name]) == fingerprint(report[name]),
                     f"saved benchmark report {name} differs")
    if "purpose" in saved:
        _require(saved["purpose"] == purpose, "saved benchmark report purpose differs")
    if "calibration_gate" in saved:
        _require(type(saved["calibration_gate"]) is dict, "invalid saved calibration gate")
        if "status" in saved["calibration_gate"]:
            _require(saved["calibration_gate"]["status"] == report["calibration_gate"]["status"],
                     "saved benchmark report calibration gate differs")
    if "cost" in saved:
        _require(type(saved["cost"]) is dict, "invalid saved benchmark cost")
        snapshot_cost = benchmark._snapshot_cost(report["cost"], saved["cost"], events)
        for name in (*_COST_NUMBERS, *_COST_FLAGS, "business_tools", "external_resource_cost", "generation_usage_accounting"):
            if name in saved["cost"]:
                _require(fingerprint(saved["cost"][name]) == fingerprint(snapshot_cost.get(name)),
                         f"saved benchmark report cost {name} differs")
        if "workflow_memory" in saved["cost"]:
            memory = saved["cost"]["workflow_memory"]
            _require(type(memory) is dict, "invalid saved workflow memory cost")
            current = report["cost"].get("workflow_memory", {})
            for name in (*_MEMORY_NUMBERS, "cost_complete", "token_unit"):
                if name in memory:
                    _require(fingerprint(memory[name]) == fingerprint(current.get(name)),
                             f"saved benchmark report memory cost {name} differs")
    return True


def _scheduled(comparison):
    records = [
        {"task_id": task, "scenario_id": task.rsplit("_", 1)[0], "seed": seed,
         "status": "unobserved", "success": None, "uncommitted": False, "finished": False,
         "steps": [], "first_trigger_generation_index": None,
         "memory_lookup_started": 0, "memory_lookup_returned": 0}
        for task in comparison["task_ids"] for seed in comparison["seeds"]
    ]
    for index, record in enumerate(records):
        record["pair_index"] = index
    return records


def _load_source(comparison, name, directory, task_metadata_sha=None):
    directory = Path(directory)
    plan = _object(directory / "plan.json", "benchmark plan")
    bank = _match_plan(comparison, name, plan)
    # The benchmark verifier owns journal ordering, score/episode bindings,
    # returned usage, attested backends, budgets and reliable environment closure.
    report = benchmark.report_benchmark(directory)
    _require(report["plan_sha256"] == comparison["arms"][name]["benchmark_plan_sha256"],
             f"arm {name} source report plan hash differs")
    _require(report.get("purpose", plan["purpose"]) == plan["purpose"],
             f"arm {name} source report purpose differs")
    if plan["purpose"] == "first_attempt_comparison":
        _require(report["calibration_gate"]["status"] == "not_applicable",
                 "first-attempt source has an applicable calibration gate")
    _require(report["recovered_suffixes"] == 0 and report["cost"]["replayed_steps"] == 0,
             "comparison source includes recovery work")
    events = _journal(directory / "events.jsonl")
    snapshot = _verify_snapshot(directory / "report.json", report, plan["purpose"], events)
    tasks = json.loads((directory / "tasks.json").read_text())
    _require([(task["task_id"], task["scenario_id"], task["split"]) for task in tasks]
             == [(task, task.rsplit("_", 1)[0], comparison["partition"])
                 for task in comparison["task_ids"]], f"arm {name} task metadata membership differs")
    episodes = _journal(directory / "episodes.jsonl")
    records = _scheduled(comparison)
    for record in records:
        record["status"] = "unstarted"
    for event in events:
        if event["event"] == "attempt_started":
            records[event["attempt_index"]]["status"] = "interrupted"
        elif event["event"] == "attempt_finished":
            record = records[event["attempt_index"]]
            record["status"], record["success"] = event["status"], event["success"]
            record["finished"] = True
        elif event["event"] in {"memory_lookup_started", "memory_lookup_returned"}:
            record = records[event["attempt_index"]]
            record[event["event"]] += 1
            if event["event"] == "memory_lookup_returned" and event["candidate_ids"]:
                if record["first_trigger_generation_index"] is None:
                    record["first_trigger_generation_index"] = event["generation_index"]
    for row in _journal(directory / "steps.jsonl"):
        records[row["attempt_index"]]["steps"].append(
            (row["step"]["action"], row["step"]["observation"]))
    for row in episodes:
        episode = row["episode"]
        _require(episode["branch"] == "first" and episode["replayed_steps"] == 0
                 and episode["experience_id"] == bank, f"arm {name} episode factors differ")
        record = records[row["attempt_index"]]
        record["uncommitted"] = record["status"] != "complete"
    summary = _outcomes(records)
    for field in _OUTCOME_FIELDS[:12]:
        _require(summary[field] == report[field], f"arm {name} attempt records {field} differ")
    manifest = _object(directory / "manifest.json", "benchmark manifest")
    if task_metadata_sha is not None:
        _require(manifest["task_metadata_sha256"] == task_metadata_sha,
                 f"arm {name} frozen suite task metadata hash differs")
    return {
        "plan": plan, "report": report, "records": records, "bank": bank,
        "saved_report_present": snapshot,
        "cost": _cost(report["cost"], events, manifest.get("journal_version", 1), summary,
                      memory_on=bank is not None),
    }


def _cluster_interval(groups):
    """Resample whole scenarios, preserving the observed cases within each."""
    values = [(sum(group), len(group)) for group in groups.values() if group]
    if not values:
        return {"ci95": None, "scenario_count": 0, "degenerate": None}
    group_rates = [total / count for total, count in values]
    if len(set(group_rates)) == 1:
        estimate = values[0][0] / values[0][1]
        return {"ci95": [estimate, estimate], "scenario_count": len(values), "degenerate": True}
    rng = random.Random(BOOTSTRAP_SEED)
    samples = []
    for _ in range(BOOTSTRAP_SAMPLES):
        selected = rng.choices(values, k=len(values))
        samples.append(sum(total for total, _ in selected) / sum(count for _, count in selected))
    samples.sort()
    return {
        "ci95": [samples[int(0.025 * len(samples))], samples[int(0.975 * len(samples))]],
        "scenario_count": len(values), "degenerate": samples[0] == samples[-1],
    }


def _outcomes(records):
    scheduled = len(records)
    known = [record["success"] for record in records if record["success"] is not None]
    successes, completed = sum(known), len(known)
    unknown = scheduled - completed
    counts = Counter(record["status"] for record in records)
    unobserved = counts["unobserved"]
    attempted = scheduled - counts["unstarted"] - unobserved
    groups = {}
    for record in records:
        if record["success"] is not None:
            groups.setdefault(record["scenario_id"], []).append(int(record["success"]))
    interval = _cluster_interval(groups)
    return {
        "scheduled": scheduled, "attempted": attempted if not unobserved else None,
        "observed_attempted": attempted, "completed": completed, "successes": successes,
        "known_failures": completed - successes,
        "infrastructure_errors": counts["infrastructure_error"] if not unobserved else None,
        "interrupted_attempts": counts["interrupted"] if not unobserved else None,
        "uncommitted_episodes": sum(record["uncommitted"] for record in records),
        "unstarted": counts["unstarted"] if not unobserved else None,
        "unobserved_attempts": unobserved, "unknown_outcomes": unknown,
        "first_attempts": completed, "recovered_suffixes": 0,
        "success_rate_completed_only": successes / completed if completed else None,
        "success_rate_completed_only_wilson_ci95": wilson_interval(successes, completed),
        "success_rate_completed_only_cluster_bootstrap_ci95": interval["ci95"],
        "observed_scenario_count": interval["scenario_count"],
        "cluster_bootstrap_degenerate": interval["degenerate"],
        "success_rate_all_scheduled": successes / scheduled if not unknown else None,
        "success_rate_all_scheduled_wilson_ci95": (
            wilson_interval(successes, scheduled) if not unknown else None),
        "success_rate_all_scheduled_cluster_bootstrap_ci95": interval["ci95"] if not unknown else None,
        "success_bounds_all_scheduled": [
            successes / scheduled, (successes + unknown) / scheduled],
        "success_bounds_all_scheduled_wilson_envelope_ci95": [
            wilson_interval(successes, scheduled)[0],
            wilson_interval(successes + unknown, scheduled)[1],
        ],
    }


def _paired(control, treatment):
    scheduled = len(control)
    complete = [(left["success"], right["success"])
                for left, right in zip(control, treatment, strict=True)
                if left["success"] is not None and right["success"] is not None]
    counts = Counter(complete)
    pairs = len(complete)
    helped, harmed = counts[(False, True)], counts[(True, False)]
    control_successes = sum(left for left, _ in complete)
    treatment_successes = sum(right for _, right in complete)
    left_successes = sum(row["success"] is True for row in control)
    right_successes = sum(row["success"] is True for row in treatment)
    left_unknown = sum(row["success"] is None for row in control)
    right_unknown = sum(row["success"] is None for row in treatment)
    groups = {}
    for left, right in zip(control, treatment, strict=True):
        if left["success"] is not None and right["success"] is not None:
            difference = int(right["success"]) - int(left["success"])
            groups.setdefault(left["scenario_id"], []).append(difference)
    interval = _cluster_interval(groups)
    return {
        "scheduled_pairs": scheduled, "n_pairs": pairs, "unknown_pairs": scheduled - pairs,
        "both_success": counts[(True, True)], "both_failure": counts[(False, False)],
        "helped": helped, "harmed": harmed,
        "control_success_rate_complete_cases": control_successes / pairs if pairs else None,
        "treatment_success_rate_complete_cases": treatment_successes / pairs if pairs else None,
        "delta_complete_cases": (helped - harmed) / pairs if pairs else None,
        "cluster_bootstrap_ci95": interval["ci95"],
        "scenario_count": interval["scenario_count"],
        "bootstrap_degenerate": interval["degenerate"],
        "delta_all_scheduled": (
            (helped - harmed) / scheduled if scheduled and pairs == scheduled else None),
        "delta_bounds_all_scheduled": [
            (right_successes - left_successes - left_unknown) / scheduled,
            (right_successes + right_unknown - left_successes) / scheduled,
        ] if scheduled else None,
        "discordant_pairs": helped + harmed,
        "exact_discordant_binomial_pvalue": (
            discordant_binomial_test(helped, harmed) if pairs else None),
        "helped_fraction_discordant_wilson_ci95": wilson_interval(helped, helped + harmed),
        "both_unknown": sum(left["success"] is None and right["success"] is None
                            for left, right in zip(control, treatment, strict=True)),
        "control_unknown_only": sum(left["success"] is None and right["success"] is not None
                                    for left, right in zip(control, treatment, strict=True)),
        "treatment_unknown_only": sum(left["success"] is not None and right["success"] is None
                                      for left, right in zip(control, treatment, strict=True)),
    }


def _prefix_check(control, treatment):
    generation = treatment["first_trigger_generation_index"]
    result = {
        "pair_index": control["pair_index"], "first_trigger_generation_index": generation,
        "checked_prefix_steps": 0, "status": "unavailable", "first_mismatch_step": None,
    }
    if generation is None:
        if (treatment["finished"] and treatment["memory_lookup_started"]
                == treatment["memory_lookup_returned"]):
            result["status"] = "not_triggered"
        return result
    if generation == 0 or len(treatment["steps"]) < generation:
        result["status"] = "invalid_trigger"
        return result
    action, observation = treatment["steps"][generation - 1]
    if error_kind(action, observation) is None:
        result["status"] = "invalid_trigger"
        return result
    length = min(generation, len(control["steps"]), len(treatment["steps"]))
    mismatches = [index for index in range(length)
                  if control["steps"][index] != treatment["steps"][index]]
    result["checked_prefix_steps"] = length
    if mismatches:
        result["status"] = "mismatch"
        result["first_mismatch_step"] = mismatches[0]
    elif length == generation:
        result["status"] = "matched"
    return result


def _valid_memory_estimate(control, treatment, checks, eligible_statuses):
    selected = [(left, right) for left, right, check in zip(control, treatment, checks, strict=True)
                if check["status"] in eligible_statuses
                and left["success"] is not None and right["success"] is not None]
    estimate = _paired([left for left, _ in selected], [right for _, right in selected])
    fields = (
        "n_pairs", "both_success", "both_failure", "helped", "harmed",
        "control_success_rate_complete_cases", "treatment_success_rate_complete_cases",
        "delta_complete_cases", "cluster_bootstrap_ci95", "scenario_count", "bootstrap_degenerate",
        "discordant_pairs", "exact_discordant_binomial_pvalue",
        "helped_fraction_discordant_wilson_ci95",
    )
    complete = sum(left["success"] is not None and right["success"] is not None
                   for left, right in zip(control, treatment, strict=True))
    return {
        "scheduled_pairs": len(control), "outcome_complete_pairs": complete,
        "prefix_eligible_pairs": sum(check["status"] in eligible_statuses for check in checks),
        "excluded_complete_pairs": complete - len(selected),
        "unknown_outcome_pairs": len(control) - complete,
        **{field: estimate[field] for field in fields},
    }


def _memory_comparisons(records):
    result = {}
    for name, (left, right) in (
        ("B_minus_A", ("A", "B")), ("D_minus_C", ("C", "D")),
    ):
        checks = [_prefix_check(control, treatment)
                  for control, treatment in zip(records[left], records[right], strict=True)]
        counts = Counter(check["status"] for check in checks)
        result[name] = {
            "scheduled_pairs": len(checks),
            "matched_pairs": counts["matched"], "mismatched_pairs": counts["mismatch"],
            "not_triggered_pairs": counts["not_triggered"], "unavailable_pairs": counts["unavailable"],
            "invalid_trigger_pairs": counts["invalid_trigger"],
            "checked_prefix_steps": sum(check["checked_prefix_steps"] for check in checks),
            "pair_checks": checks,
            "valid_arm_comparison": _valid_memory_estimate(
                records[left], records[right], checks, {"matched", "not_triggered"}),
            "triggered_matched_comparison": _valid_memory_estimate(
                records[left], records[right], checks, {"matched"}),
        }
    return result


def _valid_factorial(records, memory):
    eligible = [index for index in range(len(records["A"]))
                if all(memory[name]["pair_checks"][index]["status"] in {"matched", "not_triggered"}
                       for name in memory)
                and all(records[name][index]["success"] is not None for name in ARMS)]
    selected = {name: [rows[index] for index in eligible] for name, rows in records.items()}
    estimate = _factorial(selected)
    fields = ("n_complete_cases", "effects_complete_cases", "effect_cluster_bootstrap_ci95",
              "bootstrap_degenerate", "scenario_count")
    complete = sum(all(records[name][index]["success"] is not None for name in ARMS)
                   for index in range(len(records["A"])))
    return {
        "scheduled_pairs": len(records["A"]), "outcome_complete_pairs": complete,
        "unknown_outcome_pairs": len(records["A"]) - complete,
        "excluded_complete_pairs": complete - len(eligible),
        **{field: estimate[field] for field in fields},
    }


def _factorial(records):
    scheduled = len(records["A"])
    complete = [index for index in range(scheduled)
                if all(records[name][index]["success"] is not None for name in ARMS)]
    estimates, bounds, intervals = {}, {}, {}
    for effect, coefficients in _EFFECTS.items():
        groups, differences = {}, []
        for index in complete:
            difference = sum(coefficients[name] * records[name][index]["success"] for name in ARMS)
            differences.append(difference)
            groups.setdefault(records["A"][index]["scenario_id"], []).append(difference)
        estimates[effect] = mean(differences) if differences else None
        intervals[effect] = _cluster_interval(groups)
        lower, upper = 0.0, 0.0
        for name, coefficient in coefficients.items():
            for record in records[name]:
                if record["success"] is None:
                    lower += min(0, coefficient)
                    upper += max(0, coefficient)
                else:
                    lower += coefficient * record["success"]
                    upper += coefficient * record["success"]
        bounds[effect] = [lower / scheduled, upper / scheduled] if scheduled else None
    return {
        "scheduled_pairs": scheduled, "n_complete_cases": len(complete),
        "unknown_pairs": scheduled - len(complete), "effects_complete_cases": estimates,
        "effect_cluster_bootstrap_ci95": {
            effect: interval["ci95"] for effect, interval in intervals.items()},
        "bootstrap_degenerate": {
            effect: interval["degenerate"] for effect, interval in intervals.items()},
        "scenario_count": intervals["model"]["scenario_count"],
        "effects_all_scheduled": estimates if len(complete) == scheduled else dict.fromkeys(_EFFECTS),
        "effect_bounds_all_scheduled": bounds,
    }


def _cost(raw, events, journal_version, outcomes, *, memory_on=False):
    available = raw is not None
    raw = raw or {}
    cost = {"available": available, **{name: raw.get(name) for name in _COST_NUMBERS},
            **{name: raw.get(name) for name in _COST_FLAGS}}
    tools = raw.get("business_tools", {})
    cost["business_tools"] = {name: tools.get(name) for name in _BUSINESS_COUNTS}
    resource = raw.get("external_resource_cost")
    cost["external_resource_cost"] = (
        {"gpu_seconds": resource["gpu_seconds"]} if resource is not None else None)
    memory = raw.get("workflow_memory", {})
    token_unit = memory.get("token_unit")
    cost["workflow_memory"] = {
        "enabled": memory_on,
        **{name: memory.get(name) if memory_on else 0 if available else None
           for name in _MEMORY_NUMBERS},
        "cost_complete": memory.get("cost_complete") if memory_on else True if available else None,
        "token_unit": token_unit if memory_on and type(token_unit) is str and token_unit.strip()
        else None,
    }
    counts = Counter(event["event"] for event in events)
    environments = [event["cost"] for event in events
                    if event["event"] == "environment_finished" and event["cost"] is not None]
    native = [row for row in environments if type(row.get("worker_cost")) is dict]
    business = [row for row in environments if type(row.get("tool_counts")) is dict]
    for field, entries in (
        ("known_native_api_invocations", native), ("known_native_upstream_requests", native),
        ("known_business_tool_calls", business),
    ):
        if not entries:
            cost[field] = None
    closure_times = sum("execution_close_seconds" in row for row in environments)
    validation_times = sum("validation_seconds" in row for row in environments)
    if not closure_times:
        cost["observed_environment_closure_seconds"] = None
    if not validation_times:
        cost["observed_environment_validation_seconds"] = None
    started, finished = counts["attempt_started"], counts["attempt_finished"]
    schedule_finished = available and started == finished == outcomes["scheduled"]
    execution_accounting = available and journal_version >= 3
    generations = [event for event in events if event["event"] in {
        "generation_returned", "generation_failed", "generation_rejected",
    }]
    local_rejections = sum(
        event["event"] == "generation_rejected" and event.get("request_dispatched") is False
        for event in generations
    )
    costed_calls = sum(benchmark._generation_token_cost_complete(event) for event in generations)
    usage_records = costed_calls - local_rejections
    generation_results = len(generations)
    cost["coverage"] = {
        "scheduled_attempts": outcomes["scheduled"], "observed_attempts": started,
        "finished_attempts": finished, "all_scheduled_attempts_finished": schedule_finished,
        "token_usage_records": usage_records,
        "generation_calls_with_unknown_usage": (
            counts["generation_started"] - costed_calls),
        "generation_latency_records": generation_results,
        "generation_latency_complete_observed_calls": (
            available and generation_results == counts["generation_started"]),
        "token_cost_complete_all_scheduled": (
            schedule_finished and raw.get("token_cost_complete") is True),
        "execution_call_accounting_complete": execution_accounting,
        "execution_latency_complete_observed_calls": (
            execution_accounting and raw.get("pending_execution_requests") == 0),
        "evaluation_latency_complete_observed_calls": (
            available and raw.get("evaluation_call_accounting_complete") is True
            and raw.get("pending_evaluation_calls") == 0),
        "memory_cost_complete_all_scheduled": (
            schedule_finished and cost["workflow_memory"]["cost_complete"] is True),
        "environment_cost_records": len(environments), "native_worker_cost_records": len(native),
        "business_worker_cost_records": len(business),
        "environment_closure_time_records": closure_times,
        "environment_validation_time_records": validation_times,
        "environment_cost_record_coverage_complete_all_started_attempts": (
            available and started > 0 and len(environments) == finished == started),
        "native_worker_cost_complete_all_started_attempts": (
            raw.get("native_worker_cost_complete") is True and len(native) == started
            if native else None),
        "business_worker_cost_complete_all_started_attempts": (
            raw.get("business_worker_cost_complete") is True and len(business) == started
            if business else None),
        "external_resource_cost_available": resource is not None,
    }
    return cost


def _total_cost(arms):
    values, coverage = {}, {}
    for field in _COST_NUMBERS:
        known = [arm["cost"][field] for arm in arms.values()
                 if arm["cost"][field] is not None]
        values[field] = sum(known) if known else None
        coverage[field] = len(known)
    memory_totals, memory_coverage = {}, {}
    units = {arm["cost"]["workflow_memory"]["token_unit"] for arm in arms.values()
             if arm["cost"]["workflow_memory"]["enabled"]
             and arm["cost"]["workflow_memory"]["token_unit"] is not None}
    units_known = all(arm["cost"]["workflow_memory"]["token_unit"] is not None
                      for arm in arms.values()
                      if arm["cost"]["available"] and arm["cost"]["workflow_memory"]["enabled"])
    for field in _MEMORY_NUMBERS:
        known = [arm["cost"]["workflow_memory"][field] for arm in arms.values()
                 if arm["cost"]["workflow_memory"][field] is not None]
        comparable = field not in {"known_query_tokens", "known_returned_tokens"} or (
            units_known and len(units) <= 1)
        memory_totals[field] = sum(known) if known and comparable else None
        memory_coverage[field] = len(known)
    return {
        "known_totals": values, "arms_with_metric": coverage,
        "arm_sources_available": sum(arm["cost"]["available"] for arm in arms.values()),
        "token_cost_complete_all_scheduled": all(
            arm["cost"]["coverage"]["token_cost_complete_all_scheduled"] for arm in arms.values()),
        "workflow_memory": {
            "known_totals": memory_totals, "arms_with_metric": memory_coverage,
            "token_units_match": units_known and len(units) <= 1,
            "token_unit": next(iter(units)) if len(units) == 1 else None,
            "cost_complete_all_scheduled": all(
                arm["cost"]["coverage"]["memory_cost_complete_all_scheduled"]
                for arm in arms.values()),
        },
    }


def _scenario_macro(scenarios):
    arm_summary, pair_summary = {}, {}
    for name in ARMS:
        summaries = [scenario["arms"][name] for scenario in scenarios]
        observed = [row["success_rate_completed_only"] for row in summaries
                    if row["success_rate_completed_only"] is not None]
        complete = all(row["unknown_outcomes"] == 0 for row in summaries)
        arm_summary[name] = {
            "n_scenarios": len(summaries), "n_scenarios_with_known_outcomes": len(observed),
            "success_rate_completed_only": mean(observed) if observed else None,
            "success_rate_all_scheduled": (
                mean(row["success_rate_all_scheduled"] for row in summaries) if complete else None),
            "success_bounds_all_scheduled": [
                mean(row["success_bounds_all_scheduled"][0] for row in summaries),
                mean(row["success_bounds_all_scheduled"][1] for row in summaries),
            ],
            "cluster_bootstrap": _cluster_interval({
                index: [row["success_rate_completed_only"]] for index, row in enumerate(summaries)
                if row["success_rate_completed_only"] is not None}),
        }
    for name in CONTRASTS:
        summaries = [scenario["paired"][name] for scenario in scenarios]
        observed = [row["delta_complete_cases"] for row in summaries
                    if row["delta_complete_cases"] is not None]
        pair_summary[name] = {
            "n_scenarios": len(summaries), "n_scenarios_with_complete_cases": len(observed),
            "delta_complete_cases": mean(observed) if observed else None,
            "delta_bounds_all_scheduled": [
                mean(row["delta_bounds_all_scheduled"][0] for row in summaries),
                mean(row["delta_bounds_all_scheduled"][1] for row in summaries),
            ],
            "cluster_bootstrap": _cluster_interval({
                index: [row["delta_complete_cases"]] for index, row in enumerate(summaries)
                if row["delta_complete_cases"] is not None}),
        }
    return {"arms": arm_summary, "paired": pair_summary}


def analyze_comparison(path, expected_sha, runs, *, suite=None):
    """Reverify supplied run directories and analyze every frozen scheduled pair.

    ``runs`` maps arm names to independent benchmark directories. Omitted arms
    and explicit None values retain unknown outcomes and unavailable cost.
    Existing supplied paths must be valid benchmark directories.
    """
    comparison = _object(path, "comparison")
    validate_comparison(comparison)
    _sha(expected_sha, "comparison SHA")
    _require(fingerprint(comparison) == expected_sha, "frozen comparison hash differs")
    selected_suite = _match_suite(comparison, suite) if suite is not None else {}
    _require(type(runs) is dict and set(runs) <= set(ARMS), "invalid comparison run arms")
    supplied = [Path(directory).resolve() for directory in runs.values() if directory is not None]
    _require(len(supplied) == len(set(supplied)), "arms require independent run directories")
    sources = {name: _load_source(comparison, name, runs[name],
                                  selected_suite.get("public_task_metadata_sha256"))
               for name in ARMS if runs.get(name) is not None}
    banks = {name: source["bank"] for name, source in sources.items()}
    _shared_bank(banks)
    records = {name: sources[name]["records"] if name in sources else _scheduled(comparison)
               for name in ARMS}
    arms = {}
    for name, (model_factor, memory_factor) in ARMS.items():
        source = sources.get(name)
        summary = _outcomes(records[name])
        arms[name] = {
            "model_id": comparison["arms"][name]["model_id"],
            "model_factor": model_factor, "memory_factor": memory_factor,
            "benchmark_plan_sha256": comparison["arms"][name]["benchmark_plan_sha256"],
            "source_verified": source is not None,
            "saved_report_present": source["saved_report_present"] if source else False,
            "source_purpose": source["plan"]["purpose"] if source else None,
            "run_status": source["report"]["run_status"] if source else None,
            "evidence_scope": source["report"]["evidence_scope"] if source else None,
            **summary,
            "false_completion_count": source["report"]["false_completion_count"] if source else None,
            "model_reported_complete": source["report"]["model_reported_complete"] if source else None,
            "cost": source["cost"] if source else _cost(None, [], 1, summary,
                                                       memory_on=memory_factor == "on"),
        }
    scenarios = []
    for index, scenario in enumerate(comparison["scenario_ids"], 1):
        selected = {name: [row for row in rows if row["scenario_id"] == scenario]
                    for name, rows in records.items()}
        memory = _memory_comparisons(selected)
        scenarios.append({
            "scenario_index": index, "scheduled_per_arm": len(selected["A"]),
            "arms": {name: _outcomes(rows) for name, rows in selected.items()},
            "paired": {name: _paired(selected[left], selected[right])
                       for name, (left, right) in CONTRASTS.items()},
            "factorial": _factorial(selected),
            "memory_prefix_checks": memory,
            "memory_valid_factorial": _valid_factorial(selected, memory),
        })
    scopes = {source["report"]["evidence_scope"] for source in sources.values()}
    evidence_scope = next(iter(scopes)) if len(scopes) == 1 else "mixed" if scopes else "unobserved"
    complete = all(arm["unknown_outcomes"] == 0 for arm in arms.values())
    terminal = len(sources) == len(ARMS) and all(
        source["report"]["run_status"] == "finished" for source in sources.values())
    scope = {"train": "training_first_attempt", "dev": "development_first_attempt",
             "test": "held_out_first_attempt"}[comparison["partition"]]
    if evidence_scope == "synthetic_cpu":
        scope = "harness_only"
    elif evidence_scope == "mixed":
        scope = "mixed_evidence"
    elif comparison["partition"] == "test" and suite is None:
        scope = "test_first_attempt_suite_unverified"
    limitations = [
        "Task variants and repeated seeds share scenarios. Task/seed Wilson intervals and the "
        "discordant binomial test assume independent pairs. Scenario summaries expose this "
        "clustering. Bootstrap intervals resample complete scenarios. Few independent scenarios "
        "and degenerate bootstrap intervals give limited evidence for population transfer.",
        "Complete-case estimates condition on available verified outcomes. Scheduled-denominator "
        "bounds retain unknown outcomes. P-values are unadjusted across the reported contrasts.",
        "The master and source hashes bind recorded identities. Freeze chronology and the "
        "independence of environment creation require the execution protocol and its audit.",
    ]
    if suite is None:
        limitations.append("Suite contents and cross-partition scenario membership were not supplied.")
    if not complete:
        limitations.append("Some scheduled outcomes remain unknown. Full-schedule effects are bounded.")
    if not terminal:
        limitations.append("A terminal study record is unavailable for some arms. Study cost is partial.")
    if evidence_scope in {"synthetic_cpu", "mixed", "unobserved"}:
        limitations.append("Harness or unavailable evidence cannot establish observed LLM transfer.")
    scheduled = len(records["A"])
    memory = _memory_comparisons(records)
    limitations.extend([
        "Attempt-level proportion intervals describe scheduled coverage. Repeated seeds, especially "
        "at temperature zero, may produce duplicate trajectories within a scenario.",
        "Valid memory-arm estimates require matched pre-trigger prefixes or completed observations "
        "of no candidate trigger. Triggered matched estimates condition on observed exposure. "
        "Prefix mismatches and unavailable checks are excluded with explicit denominators.",
    ])
    return {
        "schema_version": REPORT_VERSION, "comparison_sha256": expected_sha,
        "suite_sha256": comparison["suite_sha256"], "partition": comparison["partition"],
        "evidence_scope": evidence_scope, "analysis_scope": scope,
        "comparison_status": "complete" if complete and terminal else "incomplete",
        "outcomes_complete": complete,
        "scheduled_per_arm": scheduled, "scheduled_all_arms": scheduled * len(ARMS),
        "scenario_count": len(scenarios), "suite_binding_verified": suite is not None,
        "memory_bank_binding_verified": "B" in banks and "D" in banks,
        "arms": arms, "cost_all_arms": _total_cost(arms),
        "paired": {name: _paired(records[left], records[right])
                   for name, (left, right) in CONTRASTS.items()},
        "factorial": _factorial(records), "scenarios": scenarios,
        "memory_prefix_checks": memory, "memory_valid_factorial": _valid_factorial(records, memory),
        "scenario_macro": _scenario_macro(scenarios),
        "calibration_gate": {"status": "not_applicable"},
        "statistical_methods": {
            "confidence_level": 0.95, "rate_interval": "Wilson score",
            "paired_test": "exact two-sided discordant binomial",
            "pairing_unit": "frozen task/seed", "paired_estimates": "pairwise complete cases",
            "factorial_estimates": "four-arm complete cases",
            "scenario_macro_weighting": "equal scenario weight",
            "cluster_bootstrap_samples": BOOTSTRAP_SAMPLES,
            "cluster_bootstrap_seed": BOOTSTRAP_SEED,
            "cluster_bootstrap_unit": "scenario",
            "proportion_interval_interpretation": "descriptive attempt coverage",
            "generation_temperature": comparison["budget"]["temperature"],
        },
        "limitations": limitations,
    }
