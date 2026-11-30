"""Four-arm analysis regressions using CPU fixtures and verified benchmark logs."""

import copy
import json
import subprocess
import sys
from dataclasses import asdict

import pytest

from wll.benchmark import build_plan, report_benchmark, run_benchmark
from wll.model import ContextBudgetExceeded
from wll.protocol import Task, fingerprint
from wll.study_analysis import (
    ARMS,
    BOOTSTRAP_SAMPLES,
    BOOTSTRAP_SEED,
    COMPARISON_VERSION,
    analyze_comparison,
    discordant_binomial_test,
    freeze_comparison,
    validate_comparison,
    wilson_interval,
)

BANK_SHA = "b" * 64
PRIVATE_TASK = "private-task-sentinel"
PRIVATE_OBSERVATION = "private-observation-sentinel"
ACTION = json.dumps({"name": "fixture_step", "arguments": {}})
OTHER_ACTION = json.dumps({"name": "fixture_other_step", "arguments": {}})
PUBLIC_ERROR = json.dumps({
    "ok": False,
    "error": {"code": "temporary_failure", "message": PRIVATE_OBSERVATION,
              "retryable": True, "details": {}},
})
PUBLIC_SUCCESS = json.dumps({"ok": True, "result": {"message": "private-success-sentinel"}})
MEMORY_REGISTRATION = {"schema_version": "fixture-memory-v1", "token_unit": "whitespace_tokens"}


class FixtureMemory:
    def __init__(self, bank_sha=BANK_SHA, fail_calls=(), force_trigger=False, registration=None):
        self.bank_sha256 = bank_sha
        self.fail_calls = set(fail_calls)
        self.queries = []
        self.force_trigger = force_trigger
        self.identity = registration or MEMORY_REGISTRATION

    def registration(self):
        return dict(self.identity)

    def retrieve(self, observation):
        index = len(self.queries)
        self.queries.append(observation)
        if index in self.fail_calls:
            raise ConnectionError("private-retrieval-transport-sentinel")
        if not observation or (not self.force_trigger and json.loads(observation)["ok"]):
            return {"text": None, "candidate_ids": [], "query_tokens": 0, "returned_tokens": 0}
        return {
            "text": "private-memory-sentinel", "candidate_ids": ["private-candidate-sentinel"],
            "query_tokens": 1, "returned_tokens": 1,
        }


class FixtureModel:
    def __init__(self, plan, fail_calls=(), reject_calls=(), actions=None):
        self.model_id = plan["model_id"]
        self.max_tokens = plan["budget"]["max_tokens"]
        self.temperature = plan["budget"]["temperature"]
        self.timeout = plan["budget"]["request_timeout"]
        self.backend = plan["expected_backend"]
        self.fail_calls, self.reject_calls = set(fail_calls), set(reject_calls)
        self.calls = []
        self.actions = actions or {}

    def generate(self, messages, seed):
        index = len(self.calls)
        self.calls.append((messages, seed))
        if index in self.fail_calls:
            raise ConnectionError("private-model-transport-sentinel")
        if index in self.reject_calls:
            raise ContextBudgetExceeded(request_dispatched=False)
        return {
            "text": self.actions.get(index, ACTION), "prompt_tokens": 10, "completion_tokens": 2,
            "backend": self.backend,
        }


class FixtureWorld:
    def __init__(self, task, score, cost=None, observations=None, max_steps=2):
        self.task, self.score = task, score
        self.cost_summary = cost
        self.value, self.closed = 0, False
        self.observations = observations or [PUBLIC_ERROR] * max_steps
        self.max_steps = max_steps
        self.execution_receipt_binding = {
            "path": "/private/environment-receipt-sentinel", "sha256": "c" * 64,
        }

    def execute(self, action):
        assert json.loads(action)["name"] in {"fixture_step", "fixture_other_step"}
        observation = self.observations[self.value]
        self.value += 1
        return observation

    def completed(self):
        return self.value == self.max_steps

    def evaluate(self):
        return self.score

    def close(self):
        self.closed = True


def inputs(*, partition="test", purpose="first_attempt_comparison", max_steps=2):
    tasks_by_partition = {}
    for role, families in (("train", 8), ("dev", 4), ("test", 4)):
        variants = 3 if role == "test" else 1
        tasks_by_partition[role] = [
            Task(f"fixture-{role}-{family}_{variant}", f"fixture-{role}-{family}", role, PRIVATE_TASK)
            for family in range(families) for variant in range(1, variants + 1)
        ]
    suite = {
        "schema_version": "fixture-suite-v1", "environment_id": "fixture-independent-environment",
        "partitions": {
            role: {
                "task_ids": [task.task_id for task in tasks],
                "scenario_ids": sorted({task.scenario_id for task in tasks}),
                "seeds": [17, 29] if role == "test" else [17],
                "public_task_metadata_sha256": fingerprint([asdict(task) for task in tasks]),
            }
            for role, tasks in tasks_by_partition.items()
        },
    }
    selected = suite["partitions"][partition]
    plans = {}
    for name, (model_factor, memory_factor) in ARMS.items():
        backend = {"kind": "synthetic_cpu", "service": f"fixture-{model_factor}-service"}
        if model_factor == "adapter":
            backend["adapter_registration"] = {"adapter_sha256": "d" * 64, "rank": 8}
        plans[name] = build_plan(
            selected["task_ids"], model_id=f"fixture-{model_factor}",
            environment_id=suite["environment_id"], expected_backend=backend,
            split=partition, seeds=selected["seeds"], max_steps=max_steps, max_tokens=32, temperature=0,
            purpose=purpose, evidence_scope="synthetic_cpu",
            workflow_memory={"bank_sha256": BANK_SHA, "registration": MEMORY_REGISTRATION}
            if memory_factor == "on" else None,
        )
    comparison = {
        "schema_version": COMPARISON_VERSION, "suite_sha256": fingerprint(suite),
        "partition": partition, "task_ids": selected["task_ids"],
        "scenario_ids": selected["scenario_ids"], "seeds": selected["seeds"],
        "budget": plans["A"]["budget"], "environment_id": suite["environment_id"],
        "arms": {
            name: {
                "model_id": plan["model_id"], "model_factor": ARMS[name][0],
                "memory_factor": ARMS[name][1], "benchmark_plan_sha256": fingerprint(plan),
                "expected_backend": plan["expected_backend"],
            }
            for name, plan in plans.items()
        },
    }
    return {"comparison": comparison, "plans": plans, "suite": suite,
            "tasks": tasks_by_partition[partition]}


def frozen_study(tmp_path, **kwargs):
    study = inputs(**kwargs)
    study["path"] = tmp_path / "comparison.json"
    study["sha"] = freeze_comparison(
        study["path"], study["comparison"], plans=study["plans"], suite=study["suite"])
    return study


def execute_arm(study, name, *, scores=None, fail_calls=(), reject_calls=(),
                memory_fail_calls=(), costs=None, resource_cost=None, actions=None,
                observations=None, memory_force_trigger=False):
    plan = study["plans"][name]
    output = study["path"].parent / name
    worlds = []
    scheduled = len(plan["task_ids"]) * len(plan["seeds"])
    scores = scores if scores is not None else [False] * scheduled
    model = FixtureModel(plan, fail_calls=fail_calls, reject_calls=reject_calls, actions=actions)
    memory = (FixtureMemory(plan["workflow_memory"]["bank_sha256"], memory_fail_calls,
                            force_trigger=memory_force_trigger,
                            registration=plan["workflow_memory"]["registration"])
              if plan.get("workflow_memory") is not None else None)

    def factory(task):
        index = len(worlds)
        cost = costs[index] if costs is not None else None
        observed = observations[index] if observations is not None else None
        world = FixtureWorld(task, scores[index], cost, observed, plan["budget"]["max_steps"])
        worlds.append(world)
        return world

    report = run_benchmark(
        plan, fingerprint(plan), study["tasks"], model, factory, output=output,
        memory=memory, resource_cost=resource_cost,
    )
    return {"directory": output, "report": report, "model": model,
            "memory": memory, "worlds": worlds}


def execute_all(study, scores=None):
    return {
        name: execute_arm(study, name, scores=scores.get(name) if scores else None)
        for name in ARMS
    }


def analyze(study, results):
    return analyze_comparison(
        study["path"], study["sha"],
        {name: result["directory"] for name, result in results.items()}, suite=study["suite"],
    )


def write_journal(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def interrupt_after(directory, index, *, pending_generation=False, uncommitted=False):
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
    kept = []
    for event in events:
        kept.append(event)
        if event.get("attempt_index") != index:
            continue
        stop = "environment_finished" if uncommitted else (
            "generation_started" if pending_generation else "attempt_started")
        if event["event"] == stop:
            break
    write_journal(directory / "events.jsonl", kept)
    for filename in ("steps.jsonl", "episodes.jsonl"):
        path = directory / filename
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        write_journal(path, [row for row in rows
                            if row["attempt_index"] < index
                            or (uncommitted and row["attempt_index"] == index)])
    (directory / "report.json").unlink()


def test_freeze_is_exclusive_private_and_binds_the_normal_source_plans(tmp_path):
    study = frozen_study(tmp_path)
    assert study["sha"] == fingerprint(json.loads(study["path"].read_text()))
    assert study["path"].stat().st_mode & 0o777 == 0o600
    assert not any((tmp_path / name).exists() for name in ARMS)
    with pytest.raises(FileExistsError):
        freeze_comparison(study["path"], study["comparison"])
    assert study["plans"]["A"]["expected_backend"] == study["plans"]["B"]["expected_backend"]
    assert study["plans"]["C"]["expected_backend"] == study["plans"]["D"]["expected_backend"]
    assert study["plans"]["A"]["expected_backend"] != study["plans"]["C"]["expected_backend"]


@pytest.mark.parametrize("field,value", [
    ("schema_version", "unsupported"),
    ("suite_sha256", "unfrozen"),
    ("partition", []),
    ("task_ids", ["fixture-test-0_1", "fixture-test-0_1"]),
    ("scenario_ids", ["different-family"]),
    ("seeds", [17, 17]),
    ("seeds", [True]),
])
def test_invalid_master_fails_before_writing(tmp_path, field, value):
    comparison = inputs()["comparison"]
    comparison[field] = value
    path = tmp_path / "master.json"
    with pytest.raises(ValueError):
        freeze_comparison(path, comparison)
    assert not path.exists()


@pytest.mark.parametrize("change", ["missing_arm", "factor", "backend", "model", "nonfinite"])
def test_memory_pairs_require_exact_model_identity(tmp_path, change):
    comparison = inputs()["comparison"]
    if change == "missing_arm":
        comparison["arms"].pop("D")
    elif change == "factor":
        comparison["arms"]["B"]["memory_factor"] = "off"
    elif change == "backend":
        comparison["arms"]["B"]["expected_backend"] = {"service": "different-service"}
    elif change == "model":
        comparison["arms"]["B"]["model_id"] = "different-model"
    else:
        comparison["arms"]["C"]["expected_backend"] = {"value": float("nan")}
    with pytest.raises(ValueError):
        freeze_comparison(tmp_path / "master.json", comparison)


@pytest.mark.parametrize("field,value", [
    ("seeds", [29, 17]), ("environment_id", "different-environment"),
    ("task_ids", ["different-family_1"]), ("split", "dev"),
    ("budget", {"max_steps": 3, "max_tokens": 32, "temperature": 0.7,
                "request_timeout": 180, "prompt_version": "codeact-v1"}),
])
def test_source_identity_differences_are_rejected_even_with_a_matching_plan_sha(
    tmp_path, field, value,
):
    study = inputs()
    plan = study["plans"]["A"]
    if field == "budget":
        plan["budget"]["max_steps"] = value["max_steps"]
    else:
        plan[field] = value
    study["comparison"]["arms"]["A"]["benchmark_plan_sha256"] = fingerprint(plan)
    with pytest.raises(ValueError, match="differs"):
        freeze_comparison(tmp_path / "master.json", study["comparison"], plans=study["plans"])


def test_both_memory_on_arms_must_bind_the_same_bank_before_outcomes(tmp_path):
    study = inputs()
    study["plans"]["D"]["workflow_memory"]["bank_sha256"] = "e" * 64
    study["comparison"]["arms"]["D"]["benchmark_plan_sha256"] = fingerprint(study["plans"]["D"])
    with pytest.raises(ValueError, match="different banks"):
        freeze_comparison(tmp_path / "master.json", study["comparison"], plans=study["plans"])
    assert not (tmp_path / "master.json").exists()


def test_analyze_checks_the_shared_bank_when_only_hashes_were_supplied_at_freeze(tmp_path):
    study = inputs()
    study["plans"]["D"]["workflow_memory"]["bank_sha256"] = "e" * 64
    study["comparison"]["arms"]["D"]["benchmark_plan_sha256"] = fingerprint(study["plans"]["D"])
    study["path"] = tmp_path / "master.json"
    study["sha"] = freeze_comparison(study["path"], study["comparison"])
    results = {name: execute_arm(study, name) for name in ("B", "D")}
    with pytest.raises(ValueError, match="different banks"):
        analyze(study, results)


def test_suite_identity_membership_and_cross_partition_leakage_fail_before_freeze(tmp_path):
    study = inputs()
    changed = copy.deepcopy(study["suite"])
    changed["partitions"]["train"]["scenario_ids"][0] = "fixture-test-0"
    changed["partitions"]["train"]["task_ids"][0] = "fixture-test-0_1"
    study["comparison"]["suite_sha256"] = fingerprint(changed)
    with pytest.raises(ValueError, match="overlap"):
        freeze_comparison(tmp_path / "master.json", study["comparison"], suite=changed)
    study["comparison"]["suite_sha256"] = fingerprint(study["suite"])
    changed = copy.deepcopy(study["suite"])
    changed["environment_id"] = "changed"
    with pytest.raises(ValueError, match="suite hash"):
        freeze_comparison(tmp_path / "master.json", study["comparison"], suite=changed)


def test_four_arm_entry_point_keeps_24_attempts_per_arm_and_96_total(tmp_path):
    study = frozen_study(tmp_path)
    scores = {
        "A": [False] * 24,
        "B": [True] * 6 + [False] * 18,
        "C": [False] * 6 + [True] * 6 + [False] * 12,
        "D": [True] * 12 + [False] * 12,
    }
    results = execute_all(study, scores)
    report = analyze(study, results)
    assert report["scheduled_per_arm"] == 24 and report["scheduled_all_arms"] == 96
    assert report["comparison_status"] == "complete" and report["outcomes_complete"]
    assert report["evidence_scope"] == "synthetic_cpu" and report["analysis_scope"] == "harness_only"
    assert report["calibration_gate"] == {"status": "not_applicable"}
    assert report["suite_binding_verified"] and report["memory_bank_binding_verified"]
    assert [arm["successes"] for arm in report["arms"].values()] == [0, 6, 6, 12]
    assert [arm["false_completion_count"] for arm in report["arms"].values()] == [24, 18, 18, 12]
    assert all(arm["model_reported_complete"] == 24 for arm in report["arms"].values())
    assert all(arm["scheduled"] == arm["attempted"] == arm["completed"] == 24
               and arm["unknown_outcomes"] == 0 for arm in report["arms"].values())
    assert all(len(result["worlds"]) == 24 and all(world.closed for world in result["worlds"])
               for result in results.values())
    paired = report["paired"]["B_minus_A"]
    assert paired["scheduled_pairs"] == paired["n_pairs"] == 24
    assert paired["helped"] == 6 and paired["harmed"] == 0
    assert paired["delta_complete_cases"] == paired["delta_all_scheduled"] == 0.25
    assert paired["delta_bounds_all_scheduled"] == [0.25, 0.25]
    assert paired["exact_discordant_binomial_pvalue"] == 0.03125
    assert paired["scenario_count"] == 4 and paired["cluster_bootstrap_ci95"] == [0.0, 0.75]
    assert not paired["bootstrap_degenerate"]
    assert report["factorial"]["effects_complete_cases"] == {
        "model": 0.25, "memory": 0.25, "interaction": 0,
    }
    assert report["factorial"]["effect_cluster_bootstrap_ci95"]["interaction"] == [0.0, 0.0]
    assert report["factorial"]["bootstrap_degenerate"]["interaction"]
    assert report["scenario_count"] == 4
    assert [row["scenario_index"] for row in report["scenarios"]] == [1, 2, 3, 4]
    assert all(row["scheduled_per_arm"] == 6 for row in report["scenarios"])
    assert report["scenario_macro"]["paired"]["B_minus_A"]["delta_complete_cases"] == 0.25
    assert report["statistical_methods"]["cluster_bootstrap_samples"] == BOOTSTRAP_SAMPLES
    assert report["statistical_methods"]["cluster_bootstrap_seed"] == BOOTSTRAP_SEED
    memory = report["memory_prefix_checks"]["B_minus_A"]
    assert memory["matched_pairs"] == memory["checked_prefix_steps"] == 24
    assert memory["mismatched_pairs"] == memory["not_triggered_pairs"] == 0
    assert memory["valid_arm_comparison"]["scheduled_pairs"] == 24
    assert memory["valid_arm_comparison"]["n_pairs"] == 24
    assert memory["triggered_matched_comparison"]["scenario_count"] == 4
    assert report["memory_valid_factorial"]["n_complete_cases"] == 24
    assert report["statistical_methods"]["proportion_interval_interpretation"] == (
        "descriptive attempt coverage")
    assert report["statistical_methods"]["generation_temperature"] == 0
    assert report == analyze(study, results)


def test_normal_cli_freezes_before_outcomes_and_reports_verified_memory_prefixes(tmp_path):
    study = inputs()
    spec_path, suite_path = tmp_path / "spec.json", tmp_path / "suite.json"
    spec_path.write_text(json.dumps(study["comparison"]))
    suite_path.write_text(json.dumps(study["suite"]))
    plan_paths = {}
    for name, plan in study["plans"].items():
        path = tmp_path / f"plan-{name}.json"
        path.write_text(json.dumps(plan))
        plan_paths[name] = str(path)
    plans_path = tmp_path / "plans.json"
    plans_path.write_text(json.dumps(plan_paths))
    study["path"] = tmp_path / "comparison.json"
    frozen = subprocess.run(
        [sys.executable, "-m", "wll.cli", "comparison-freeze", "--spec", str(spec_path),
         "--plans-file", str(plans_path), "--suite", str(suite_path),
         "--output", str(study["path"])],
        check=True, capture_output=True, text=True,
    )
    study["sha"] = json.loads(frozen.stdout)["comparison_sha256"]
    assert study["sha"] == fingerprint(study["comparison"])
    assert not any((tmp_path / name).exists() for name in ARMS)
    results = execute_all(study)
    runs_path = tmp_path / "runs.json"
    runs_path.write_text(json.dumps(
        {name: str(result["directory"]) for name, result in results.items()}))
    report_path = tmp_path / "comparison-report.json"
    completed = subprocess.run(
        [sys.executable, "-m", "wll.cli", "comparison-report",
         "--comparison", str(study["path"]), "--comparison-sha256", study["sha"],
         "--runs-file", str(runs_path), "--suite", str(suite_path), "--output", str(report_path)],
        check=True, capture_output=True, text=True,
    )
    report = json.loads(completed.stdout)
    assert report == json.loads(report_path.read_text()) == analyze(study, results)
    assert report["scheduled_all_arms"] == 96
    assert report["memory_prefix_checks"]["B_minus_A"]["matched_pairs"] == 24
    assert report["memory_prefix_checks"]["D_minus_C"]["checked_prefix_steps"] == 24
    assert report["evidence_scope"] == "synthetic_cpu"
    assert report["arms"]["A"]["false_completion_count"] == 24
    assert all(arm["model_reported_complete"] == 24 for arm in report["arms"].values())


def test_completion_counts_use_verified_source_reports_and_keep_missing_arms_unknown(tmp_path):
    study = frozen_study(tmp_path)
    result = execute_arm(study, "A", reject_calls=[0])
    report = analyze(study, {"A": result})
    arm = report["arms"]["A"]
    assert arm["completed"] == arm["known_failures"] == 24
    assert arm["false_completion_count"] == result["report"]["false_completion_count"] == 23
    assert arm["model_reported_complete"] == result["report"]["model_reported_complete"] == 23
    for name in ("B", "C", "D"):
        assert report["arms"][name]["false_completion_count"] is None
        assert report["arms"][name]["model_reported_complete"] is None
        assert report["arms"][name]["unknown_outcomes"] == 24


def test_model_transport_failure_preserves_known_cost_and_full_schedule_bounds(tmp_path):
    study = frozen_study(tmp_path)
    results = {
        "A": execute_arm(study, "A", fail_calls=[1]),
        "B": execute_arm(study, "B", scores=[True] * 24),
    }
    report = analyze(study, results)
    arm = report["arms"]["A"]
    assert arm["scheduled"] == arm["attempted"] == 24 and arm["completed"] == 23
    assert arm["known_failures"] == 23 and arm["infrastructure_errors"] == 1
    assert arm["unknown_outcomes"] == 1 and arm["success_rate_all_scheduled"] is None
    assert arm["success_bounds_all_scheduled"] == [0, 1 / 24]
    assert arm["success_rate_completed_only"] == 0
    assert arm["success_rate_all_scheduled_wilson_ci95"] is None
    assert arm["cost"]["generation_calls"] == 48
    assert arm["cost"]["known_prompt_tokens"] == 470
    assert not arm["cost"]["token_cost_complete"]
    assert arm["cost"]["coverage"]["generation_calls_with_unknown_usage"] == 1
    paired = report["paired"]["B_minus_A"]
    assert paired["n_pairs"] == 23 and paired["unknown_pairs"] == 1
    assert paired["delta_complete_cases"] == 1 and paired["delta_all_scheduled"] is None
    assert paired["delta_bounds_all_scheduled"] == [23 / 24, 1]
    assert paired["control_unknown_only"] == 1 and paired["both_unknown"] == 0
    assert report["factorial"]["n_complete_cases"] == 0
    assert report["factorial"]["effects_complete_cases"]["memory"] is None


def test_memory_transport_failure_keeps_retrieval_cost_separate_from_model_token_coverage(tmp_path):
    study = frozen_study(tmp_path)
    result = execute_arm(study, "B", memory_fail_calls=[1])
    report = analyze(study, {"B": result})
    arm = report["arms"]["B"]
    assert arm["infrastructure_errors"] == arm["unknown_outcomes"] == 1
    assert arm["cost"]["token_cost_complete"]
    assert arm["cost"]["coverage"]["token_cost_complete_all_scheduled"]
    memory = arm["cost"]["workflow_memory"]
    assert memory["lookup_calls"] == 48 and memory["failed_calls"] == 1
    assert memory["returned_calls"] == 47 and not memory["cost_complete"]
    assert not arm["cost"]["coverage"]["memory_cost_complete_all_scheduled"]
    assert set(result["memory"].queries) == {"", PUBLIC_ERROR}
    assert PRIVATE_TASK not in result["memory"].queries


def test_context_rejection_is_a_verified_failure_with_known_zero_response_tokens(tmp_path):
    study = frozen_study(tmp_path)
    result = execute_arm(study, "A", reject_calls=[0])
    arm = analyze(study, {"A": result})["arms"]["A"]
    assert arm["known_failures"] == arm["completed"] == 24
    assert arm["infrastructure_errors"] == arm["unknown_outcomes"] == 0
    assert arm["cost"]["generation_rejections"] == 1
    assert arm["cost"]["token_cost_complete"]
    assert arm["cost"]["coverage"]["generation_calls_with_unknown_usage"] == 0


def test_historical_context_rejection_does_not_claim_known_zero_cost(tmp_path):
    study = frozen_study(tmp_path)
    result = execute_arm(study, "A", reject_calls=[0])
    directory = result["directory"]
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
    for event in events:
        if event["event"] == "generation_rejected":
            for key in ("request_dispatched", "usage", "usage_complete"):
                event.pop(key, None)
    write_journal(directory / "events.jsonl", events)
    report = json.loads((directory / "report.json").read_text())
    report["cost"].pop("generation_usage_accounting", None)
    report["cost"]["token_cost_complete"] = True
    (directory / "report.json").write_text(json.dumps(report))
    arm = analyze(study, {"A": result})["arms"]["A"]
    assert arm["known_failures"] == arm["completed"] == 24
    assert arm["cost"]["token_cost_complete"] is False
    assert arm["cost"]["coverage"]["generation_calls_with_unknown_usage"] == 1


def test_pending_generation_unstarted_pairs_and_missing_arms_keep_unknown_coverage(tmp_path):
    study = frozen_study(tmp_path)
    result = execute_arm(study, "A")
    interrupt_after(result["directory"], 10, pending_generation=True)
    report = analyze(study, {"A": result})
    arm = report["arms"]["A"]
    assert arm["scheduled"] == 24 and arm["attempted"] == 11 and arm["completed"] == 10
    assert arm["interrupted_attempts"] == 1 and arm["unstarted"] == 13
    assert arm["unknown_outcomes"] == 14
    assert arm["success_bounds_all_scheduled"] == [0, 14 / 24]
    assert arm["cost"]["pending_generation_calls"] == 1
    assert arm["cost"]["known_prompt_tokens"] == 200
    assert not arm["cost"]["coverage"]["generation_latency_complete_observed_calls"]
    missing = report["arms"]["B"]
    assert missing["scheduled"] == missing["unknown_outcomes"] == 24
    assert missing["attempted"] is None and missing["unstarted"] is None
    assert missing["unobserved_attempts"] == 24 and missing["success_bounds_all_scheduled"] == [0, 1]
    assert missing["false_completion_count"] is None and missing["model_reported_complete"] is None
    assert missing["cost"]["generation_calls"] is None and not missing["cost"]["available"]
    assert report["cost_all_arms"]["arms_with_metric"]["generation_calls"] == 1
    assert report["paired"]["B_minus_A"]["n_pairs"] == 0
    assert report["paired"]["B_minus_A"]["exact_discordant_binomial_pvalue"] is None
    assert report["scheduled_all_arms"] == 96


def test_uncommitted_verified_episode_retains_unknown_outcome(tmp_path):
    study = frozen_study(tmp_path)
    result = execute_arm(study, "A", scores=[True] * 24)
    interrupt_after(result["directory"], 3, uncommitted=True)
    arm = analyze(study, {"A": result})["arms"]["A"]
    assert arm["completed"] == arm["successes"] == 3
    assert arm["uncommitted_episodes"] == 1 and arm["unknown_outcomes"] == 21
    assert arm["false_completion_count"] == 0 and arm["model_reported_complete"] == 3
    assert arm["success_bounds_all_scheduled"] == [3 / 24, 1]


def test_missing_terminal_record_keeps_known_outcomes_and_partial_study_cost(tmp_path):
    study = frozen_study(tmp_path)
    results = execute_all(study)
    path = results["A"]["directory"] / "events.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[-1]["event"] == "study_finished"
    write_journal(path, rows[:-1])
    (results["A"]["directory"] / "report.json").unlink()
    report = analyze(study, results)
    assert report["outcomes_complete"] and report["comparison_status"] == "incomplete"
    assert report["arms"]["A"]["unknown_outcomes"] == 0
    assert report["arms"]["A"]["cost"]["observed_study_seconds"] is None
    assert report["cost_all_arms"]["arms_with_metric"]["observed_study_seconds"] == 3


def test_partial_native_cost_receipts_do_not_claim_complete_attempt_coverage(tmp_path):
    study = frozen_study(tmp_path)
    native = {
        "worker_cost": {"action_attempts": 2, "api_invocations": 2, "upstream_requests": 3},
        "worker_cost_complete": True, "execution_close_seconds": 0.5,
    }
    result = execute_arm(
        study, "A", costs=[None] + [native] * 23,
        resource_cost={"gpu_seconds": 12, "source": "private-resource-receipt-sentinel"},
    )
    cost = analyze(study, {"A": result})["arms"]["A"]["cost"]
    assert cost["known_native_api_invocations"] == 46
    assert cost["native_worker_cost_complete"]
    assert cost["coverage"]["native_worker_cost_records"] == 23
    assert not cost["coverage"]["native_worker_cost_complete_all_started_attempts"]
    assert not cost["coverage"]["environment_cost_record_coverage_complete_all_started_attempts"]
    assert cost["observed_environment_validation_seconds"] is None
    assert cost["external_resource_cost"] == {"gpu_seconds": 12}


@pytest.mark.parametrize("version", [1, 2, 3])
def test_legacy_calibration_journals_remain_training_evidence(tmp_path, version):
    study = frozen_study(tmp_path, partition="train", purpose="baseline_calibration")
    result = execute_arm(study, "A")
    directory = result["directory"]
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text())
    if version == 1:
        manifest.pop("journal_version")
    else:
        manifest["journal_version"] = version
    path.write_text(json.dumps(manifest))
    path = directory / "events.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    if version == 1:
        events[0].pop("journal_version")
        events = [row for row in events if row["event"] != "evaluation_started"]
    else:
        events[0]["journal_version"] = version
    write_journal(path, events)
    legacy = report_benchmark(directory)
    legacy.pop("false_completion_count")
    legacy.pop("model_reported_complete")
    legacy["cost"].pop("environment_cost_records")
    legacy["cost"].pop("pending_execution_requests")
    (directory / "report.json").write_text(json.dumps(legacy))
    report = analyze(study, {"A": result})
    arm = report["arms"]["A"]
    assert arm["source_verified"] and arm["source_purpose"] == "baseline_calibration"
    assert report["partition"] == "train" and report["analysis_scope"] == "harness_only"
    assert arm["completed"] == arm["scheduled"] == 8
    assert arm["false_completion_count"] == arm["model_reported_complete"] == 8
    assert arm["cost"]["coverage"]["execution_call_accounting_complete"] == (version >= 3)
    assert report["calibration_gate"]["status"] == "not_applicable"


def test_training_scores_cannot_be_relabeled_as_held_out(tmp_path):
    study = inputs(partition="train", purpose="baseline_calibration")
    study["comparison"]["partition"] = "test"
    with pytest.raises(ValueError, match="partition"):
        freeze_comparison(tmp_path / "master.json", study["comparison"], plans=study["plans"])


def test_changed_master_or_source_hash_fails_before_analysis(tmp_path):
    study = frozen_study(tmp_path)
    comparison = json.loads(study["path"].read_text())
    comparison["environment_id"] = "changed"
    study["path"].write_text(json.dumps(comparison))
    with pytest.raises(ValueError, match="comparison hash"):
        analyze_comparison(study["path"], study["sha"], {})
    study["path"].write_text(json.dumps(study["comparison"]))
    result = execute_arm(study, "A")
    path = result["directory"] / "plan.json"
    plan = json.loads(path.read_text())
    plan["budget"]["max_steps"] = 3
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="benchmark plan hash"):
        analyze(study, {"A": result})


def test_changed_saved_report_is_rejected_and_incomplete_report_can_be_recomputed(tmp_path):
    study = frozen_study(tmp_path)
    result = execute_arm(study, "A")
    path = result["directory"] / "report.json"
    report = json.loads(path.read_text())
    report["successes"] += 1
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="saved benchmark report successes"):
        analyze(study, {"A": result})
    path.unlink()
    assert analyze(study, {"A": result})["arms"]["A"]["source_verified"]


@pytest.mark.parametrize("field,value", [
    ("branch", "recovery"), ("replayed_steps", 1), ("experience_id", "different-bank"),
])
def test_recovery_or_memory_factor_drift_in_episodes_is_rejected(tmp_path, field, value):
    study = frozen_study(tmp_path)
    result = execute_arm(study, "B")
    path = result["directory"] / "episodes.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["episode"][field] = value
    write_journal(path, rows)
    with pytest.raises(ValueError, match="provenance|factors"):
        analyze(study, {"B": result})


def test_run_directories_must_be_distinct_and_supplied_paths_must_exist(tmp_path):
    study = frozen_study(tmp_path)
    result = execute_arm(study, "A")
    with pytest.raises(ValueError, match="independent run"):
        analyze_comparison(
            study["path"], study["sha"], {"A": result["directory"], "B": result["directory"]})
    with pytest.raises(FileNotFoundError):
        analyze_comparison(study["path"], study["sha"], {"A": tmp_path / "missing"})


def test_suite_task_content_identity_is_bound_beyond_identifiers(tmp_path):
    study = frozen_study(tmp_path)
    result = execute_arm(study, "A")
    directory = result["directory"]
    path = directory / "tasks.json"
    tasks = json.loads(path.read_text())
    tasks[0]["instruction"] = "different frozen request"
    path.write_text(json.dumps(tasks))
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["task_metadata_sha256"] = fingerprint(tasks)
    path.write_text(json.dumps(manifest))
    path = directory / "episodes.jsonl"
    episodes = [json.loads(line) for line in path.read_text().splitlines()]
    changed = {}
    for row in episodes:
        if row["episode"]["task"]["task_id"] == tasks[0]["task_id"]:
            row["episode"]["task"] = tasks[0]
            changed[row["attempt_index"]] = fingerprint(row["episode"])
    write_journal(path, episodes)
    path = directory / "events.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    for event in events:
        if event["event"] == "attempt_finished" and event["attempt_index"] in changed:
            event["episode_sha256"] = changed[event["attempt_index"]]
    write_journal(path, events)
    with pytest.raises(ValueError, match="suite task metadata"):
        analyze(study, {"A": result})


def test_report_contains_aggregate_scenarios_and_excludes_private_source_content(tmp_path):
    study = frozen_study(tmp_path)
    results = execute_all(study)
    report = analyze(study, results)
    rendered = json.dumps(report, allow_nan=False)
    for private in (
        PRIVATE_TASK, PRIVATE_OBSERVATION, "private-memory-sentinel", "private-candidate-sentinel",
        "environment-receipt-sentinel", *study["comparison"]["task_ids"],
        *study["comparison"]["scenario_ids"],
    ):
        assert private not in rendered
    memory = report["cost_all_arms"]["workflow_memory"]
    assert memory["known_totals"]["lookup_calls"] == 96
    assert memory["known_totals"]["triggered_calls"] == 48
    assert memory["cost_complete_all_scheduled"]


def test_prefix_action_mismatch_keeps_raw_outcomes_and_costs_and_excludes_valid_memory_pair(tmp_path):
    study = frozen_study(tmp_path)
    results = {
        "A": execute_arm(study, "A"),
        "B": execute_arm(study, "B", scores=[True] * 24, actions={0: OTHER_ACTION}),
        "C": execute_arm(study, "C"),
        "D": execute_arm(study, "D"),
    }
    report = analyze(study, results)
    assert report["arms"]["A"]["known_failures"] == report["arms"]["B"]["successes"] == 24
    assert report["paired"]["B_minus_A"]["n_pairs"] == 24
    assert report["paired"]["B_minus_A"]["helped"] == 24
    assert report["cost_all_arms"]["known_totals"]["generation_calls"] == 192
    memory = report["memory_prefix_checks"]["B_minus_A"]
    assert memory["matched_pairs"] == 23 and memory["mismatched_pairs"] == 1
    assert memory["checked_prefix_steps"] == 24
    check = memory["pair_checks"][0]
    assert check == {
        "pair_index": 0, "first_trigger_generation_index": 1, "checked_prefix_steps": 1,
        "status": "mismatch", "first_mismatch_step": 0,
    }
    valid = memory["valid_arm_comparison"]
    assert valid["scheduled_pairs"] == valid["outcome_complete_pairs"] == 24
    assert valid["n_pairs"] == valid["helped"] == 23
    assert valid["excluded_complete_pairs"] == 1 and valid["scenario_count"] == 4
    assert report["factorial"]["n_complete_cases"] == 24
    assert report["memory_valid_factorial"]["n_complete_cases"] == 23
    assert report["memory_valid_factorial"]["excluded_complete_pairs"] == 1
    assert report["scenarios"][0]["memory_prefix_checks"]["B_minus_A"]["mismatched_pairs"] == 1


def test_prefix_observations_must_match_and_post_trigger_actions_can_differ(tmp_path):
    study = frozen_study(tmp_path)
    changed = json.dumps({"ok": False, "error": {
        "code": "temporary_failure", "message": "different public observation",
    }})
    observations = [[changed, PUBLIC_ERROR]] + [[PUBLIC_ERROR, PUBLIC_ERROR]] * 23
    results = {
        "A": execute_arm(study, "A"),
        "B": execute_arm(study, "B", observations=observations, actions={3: OTHER_ACTION}),
    }
    memory = analyze(study, results)["memory_prefix_checks"]["B_minus_A"]
    assert memory["pair_checks"][0]["status"] == "mismatch"
    assert memory["pair_checks"][1]["status"] == "matched"
    assert memory["mismatched_pairs"] == 1 and memory["matched_pairs"] == 23
    assert memory["valid_arm_comparison"]["n_pairs"] == 23


def test_excluding_an_entire_mismatched_family_reduces_effective_scenario_count(tmp_path):
    study = frozen_study(tmp_path)
    results = {
        "A": execute_arm(study, "A"),
        "B": execute_arm(study, "B", actions={index: OTHER_ACTION for index in range(0, 12, 2)}),
    }
    report = analyze(study, results)
    memory = report["memory_prefix_checks"]["B_minus_A"]
    assert memory["mismatched_pairs"] == 6
    valid = memory["valid_arm_comparison"]
    assert valid["scheduled_pairs"] == valid["outcome_complete_pairs"] == 24
    assert valid["n_pairs"] == 18 and valid["scenario_count"] == 3
    assert report["paired"]["B_minus_A"]["scenario_count"] == 4
    assert report["scenarios"][0]["memory_prefix_checks"]["B_minus_A"][
        "valid_arm_comparison"]["scenario_count"] == 0


@pytest.mark.parametrize("unit", [None, "different_tokenizer_revision"])
def test_memory_costs_with_unknown_or_different_units_keep_per_arm_counts(tmp_path, unit):
    study = inputs()
    registration = {"schema_version": "fixture-memory-v1"}
    if unit is not None:
        registration["token_unit"] = unit
    study["plans"]["D"]["workflow_memory"]["registration"] = registration
    study["comparison"]["arms"]["D"]["benchmark_plan_sha256"] = fingerprint(study["plans"]["D"])
    study["path"] = tmp_path / "master.json"
    study["sha"] = freeze_comparison(
        study["path"], study["comparison"], plans=study["plans"], suite=study["suite"])
    results = {name: execute_arm(study, name) for name in ("B", "D")}
    report = analyze(study, results)
    assert report["arms"]["B"]["cost"]["workflow_memory"]["known_query_tokens"] == 24
    assert report["arms"]["D"]["cost"]["workflow_memory"]["known_query_tokens"] == 24
    cost = report["cost_all_arms"]["workflow_memory"]
    assert not cost["token_units_match"]
    assert cost["known_totals"]["known_query_tokens"] is None
    assert cost["known_totals"]["known_returned_tokens"] is None
    assert cost["known_totals"]["lookup_calls"] == 96


def test_prefix_check_covers_every_step_before_the_first_candidate_trigger(tmp_path):
    study = frozen_study(tmp_path, max_steps=3)
    observations = [[PUBLIC_SUCCESS, PUBLIC_ERROR, PUBLIC_SUCCESS]] * 24
    results = {
        "A": execute_arm(study, "A", observations=observations),
        "B": execute_arm(study, "B", observations=observations, actions={1: OTHER_ACTION}),
    }
    memory = analyze(study, results)["memory_prefix_checks"]["B_minus_A"]
    assert memory["checked_prefix_steps"] == 48
    assert memory["pair_checks"][0]["first_trigger_generation_index"] == 2
    assert memory["pair_checks"][0]["checked_prefix_steps"] == 2
    assert memory["pair_checks"][0]["first_mismatch_step"] == 1
    assert memory["mismatched_pairs"] == 1 and memory["matched_pairs"] == 23


def test_completed_no_trigger_pairs_have_a_denominator_and_no_exposure_estimate(tmp_path):
    study = frozen_study(tmp_path)
    observations = [[PUBLIC_SUCCESS, PUBLIC_SUCCESS]] * 24
    results = {
        "A": execute_arm(study, "A", observations=observations),
        "B": execute_arm(study, "B", observations=observations),
    }
    report = analyze(study, results)
    memory = report["memory_prefix_checks"]["B_minus_A"]
    assert memory["not_triggered_pairs"] == 24
    assert memory["matched_pairs"] == memory["checked_prefix_steps"] == 0
    assert memory["valid_arm_comparison"]["n_pairs"] == 24
    assert memory["valid_arm_comparison"]["delta_complete_cases"] == 0
    exposed = memory["triggered_matched_comparison"]
    assert exposed["scheduled_pairs"] == exposed["excluded_complete_pairs"] == 24
    assert exposed["n_pairs"] == exposed["scenario_count"] == 0
    assert exposed["delta_complete_cases"] is None and exposed["cluster_bootstrap_ci95"] is None
    assert exposed["exact_discordant_binomial_pvalue"] is None
    assert all(check["status"] == "not_triggered" for check in memory["pair_checks"])


def test_missing_control_prefix_is_unavailable_and_retains_unknown_outcome_denominator(tmp_path):
    study = frozen_study(tmp_path)
    results = {"A": execute_arm(study, "A", fail_calls=[0]), "B": execute_arm(study, "B")}
    report = analyze(study, results)
    memory = report["memory_prefix_checks"]["B_minus_A"]
    assert memory["unavailable_pairs"] == 1 and memory["matched_pairs"] == 23
    assert memory["mismatched_pairs"] == 0
    assert memory["pair_checks"][0]["checked_prefix_steps"] == 0
    valid = memory["valid_arm_comparison"]
    assert valid["scheduled_pairs"] == 24 and valid["n_pairs"] == 23
    assert valid["unknown_outcome_pairs"] == 1 and valid["excluded_complete_pairs"] == 0
    assert report["arms"]["A"]["unknown_outcomes"] == 1
    assert report["arms"]["A"]["cost"]["generation_failures"] == 1


def test_a_candidate_trigger_after_a_success_observation_is_flagged_without_dropping_scores(tmp_path):
    study = frozen_study(tmp_path)
    observations = [[PUBLIC_SUCCESS, PUBLIC_SUCCESS]] * 24
    results = {
        "A": execute_arm(study, "A", observations=observations),
        "B": execute_arm(study, "B", observations=observations, memory_force_trigger=True),
    }
    report = analyze(study, results)
    memory = report["memory_prefix_checks"]["B_minus_A"]
    assert memory["invalid_trigger_pairs"] == 24
    assert memory["valid_arm_comparison"]["n_pairs"] == 0
    assert report["paired"]["B_minus_A"]["n_pairs"] == 24
    assert report["arms"]["B"]["completed"] == 24
    assert report["arms"]["B"]["cost"]["workflow_memory"]["triggered_calls"] == 24


def test_equal_scenario_macro_retains_its_own_denominator(tmp_path):
    study = inputs()
    selected = study["suite"]["partitions"]["test"]
    removed = set(selected["task_ids"][2:3] + selected["task_ids"][4:6])
    study["tasks"] = [task for task in study["tasks"] if task.task_id not in removed]
    selected["task_ids"] = [task.task_id for task in study["tasks"]]
    selected["public_task_metadata_sha256"] = fingerprint([asdict(task) for task in study["tasks"]])
    study["comparison"]["task_ids"] = selected["task_ids"]
    study["comparison"]["suite_sha256"] = fingerprint(study["suite"])
    for name, plan in study["plans"].items():
        plan["task_ids"] = selected["task_ids"]
        study["comparison"]["arms"][name]["benchmark_plan_sha256"] = fingerprint(plan)
    study["path"] = tmp_path / "master.json"
    study["sha"] = freeze_comparison(
        study["path"], study["comparison"], suite=study["suite"], plans=study["plans"])
    scores = [task.scenario_id == "fixture-test-0" for task in study["tasks"] for _ in (17, 29)]
    result = execute_arm(study, "A", scores=scores)
    report = analyze(study, {"A": result})
    assert report["arms"]["A"]["success_rate_completed_only"] == 4 / 18
    macro = report["scenario_macro"]["arms"]["A"]
    assert macro["n_scenarios"] == macro["n_scenarios_with_known_outcomes"] == 4
    assert macro["success_rate_completed_only"] == 0.25


@pytest.mark.parametrize("successes,trials,expected", [
    (0, 10, [0.0, 0.2775327998628892]),
    (5, 10, [0.236593090512564, 0.763406909487436]),
    (10, 10, [0.7224672001371108, 1.0]),
])
def test_wilson_intervals_match_reference_values(successes, trials, expected):
    assert wilson_interval(successes, trials) == pytest.approx(expected)
    assert wilson_interval(0, 0) is None


@pytest.mark.parametrize("helped,harmed,expected", [
    (0, 0, 1.0), (1, 0, 1.0), (4, 2, 0.6875), (8, 0, 0.0078125),
    (12, 12, 1.0), (0, 24, 2**-23),
])
def test_discordant_test_is_exact_two_sided_and_symmetric(helped, harmed, expected):
    assert discordant_binomial_test(helped, harmed) == expected
    assert discordant_binomial_test(harmed, helped) == expected


@pytest.mark.parametrize("counts", [(-1, 1), (1, -1), (True, 1), (1.0, 1)])
def test_statistical_count_boundaries_reject_invalid_inputs(counts):
    with pytest.raises(ValueError):
        discordant_binomial_test(*counts)
    with pytest.raises(ValueError):
        wilson_interval(*counts)


def test_statistics_remain_finite_without_optional_dependencies():
    assert discordant_binomial_test(5000, 5000) == 1
    assert wilson_interval(1, 24, confidence=0.99)[0] >= 0
    with pytest.raises(ValueError):
        wilson_interval(2, 1)
    with pytest.raises(ValueError):
        wilson_interval(1, 2, confidence=1)
    validate_comparison(inputs()["comparison"])
