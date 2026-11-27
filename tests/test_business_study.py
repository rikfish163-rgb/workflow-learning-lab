"""CPU protocol regressions. These fixtures are not business LLM results."""

import copy
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from scripts.collect_public_business_data import normalize_public_issues
from wll import business_study as study
from wll.benchmark import build_plan, run_benchmark
from wll.business_scenarios import (
    DATA_KIND,
    SOURCE_RULES,
    SOURCE_VERSION,
    business_family_plan,
    freeze_business_registry,
    load_business_registry,
)
from wll.protocol import Task, fingerprint
from wll.ticket_workflow import (
    DOCUMENT_INDEX_SHA256,
    TicketEnvironment,
    business_environment_registration,
    workflow_tool_schemas,
)

ROOT = Path(__file__).resolve().parents[1]


def inputs():
    frame = json.loads((ROOT / "config/business-study-20261126-001.json").read_text())
    families = []
    for split, count in (("train", 30), ("dev", 10), ("test", 20)):
        for index in range(count):
            name = f"business-fixture-{split}-{index}"
            families.append({"scenario_id": name, "split": split, "logic_sha256": fingerprint(name),
                             "task_ids": [f"{name}_{instance:03d}" for instance in range(
                                 1, (20 if split == "train" else 3) + 1)]})
    plan = {"families": families, "seeds": frame["seeds"], "source_rules": frame["source_rules"],
            "known_exposed_scenarios": sorted(study.EXPOSED_SCENARIOS)}
    protocol = study.build_protocol(frame, plan)
    shas = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (ROOT / "wll").glob("*.py")}
    all_tasks = [task for family in families for task in family["task_ids"]]
    counts = {task: {"selected_tickets": 0 if task.endswith("_003") else 1,
                     "distinct_patches": 0 if task.endswith("_003") else 1, "fixture": "none"}
              for task in all_tasks}
    counts["business-fixture-dev-0_002"]["selected_tickets"] = 26
    registry = {
        "registry_sha256": "a" * 64, "family_freeze_sha256": fingerprint(plan),
        "source_manifest_sha256": "b" * 64, "source_rules": frame["source_rules"],
        "partitions": protocol["partitions"],
        "initial_business_data_sha256": {task: fingerprint({"initial_data": task}) for task in all_tasks},
        "task_counts": counts, "controller_goals_sha256": "c" * 64,
        "source_sha256": {"business_scenarios.py": shas["business_scenarios.py"]},
        "environment_id": "cpu-fixture-registry",
        "source_counts": {"source_issues": 12, "derived_tasks": 690, "logical_families": 60},
    }
    schemas = {arm: workflow_tool_schemas(experimental_batch_updates=arm == "treatment") for arm in study.ARMS}
    tasks = {arm: [Task(task_id, task_id.rsplit("_", 1)[0], "dev", "public-request-sentinel",
                       supervisor=json.dumps({"tools": [
                           {key: schema[key] for key in ("name", "description", "inputSchema")}
                           for schema in schemas[arm]]}))
                   for task_id in protocol["partitions"]["dev"]["task_ids"]] for arm in study.ARMS}
    environments = {arm: {
        "registry_sha256": registry["registry_sha256"], "budgets": protocol["budget"]["business"],
        "tool_schemas_sha256": fingerprint(schemas[arm]), "experimental_batch_updates": arm == "treatment",
        "document_index": {"index_sha256": DOCUMENT_INDEX_SHA256}, "environment_id": f"cpu-fixture-{arm}",
    } for arm in study.ARMS}
    references = [{
        "task_id": task, "verified": True, "steps": 2 * counts[task]["selected_tickets"] + 4,
        "actions": 2 * counts[task]["selected_tickets"] + 4,
        "requests": 2 * counts[task]["selected_tickets"] + 3,
        "max_prompt_tokens": 512, "treatment_max_prompt_tokens": 640,
        "treatment_steps_sha256": fingerprint({"treatment": task}),
        "elapsed_seconds": 0.25, "reference_sha256": fingerprint(task),
        **counts[task], "initial_business_data_sha256": registry["initial_business_data_sha256"][task],
        "source_sha256": {name: shas[name] for name in study.REFERENCE_SOURCES}, "tokenizer_sha256": "d" * 64,
        "reference_script_sha256": hashlib.sha256((ROOT / "scripts/prepare_business_training.py").read_bytes()).hexdigest(),
    } for task in all_tasks]
    equivalence = {"verified": True, "evidence_sha256": "e" * 64,
                   "baseline_manifest_sha256": study.BASELINE_MANIFEST_SHA256,
                   "source_sha256": {name: shas[name] for name in study.CONTROL_EQUIVALENCE_SOURCES}}
    backend = {"kind": "synthetic_cpu", "adapter": {"checkpoint_sha256": study.CHECKPOINT_SHA256}}
    return {"frame": frame, "family_plan": plan, "protocol": protocol, "registry": registry,
            "tasks": tasks, "schemas": schemas, "environments": environments,
            "references": references, "equivalence": equivalence, "backend": backend}


def comparison(data):
    return study.build_comparison(
        data["protocol"], fingerprint(data["protocol"]), data["registry"], data["tasks"], data["schemas"],
        phase="pilot", model_id="synthetic-cpu-protocol-fixture", expected_backend=data["backend"],
        context_limit_tokens=16384, reference_checks=data["references"],
        control_equivalence=data["equivalence"], public_reference_sha256=DOCUMENT_INDEX_SHA256,
        evidence_scope="synthetic_cpu", environment_registrations=data["environments"],
    )


@pytest.fixture
def frozen(tmp_path):
    data = inputs()
    data["comparison"] = comparison(data)
    data["path"] = tmp_path / "comparison.json"
    data["sha"] = study.freeze_comparison(data["path"], data["comparison"])
    return data


class FixtureModel:
    def __init__(self, value, *, fail_first=False, over_budget_at=None):
        self.model_id = value["model_id"]
        self.max_tokens = value["budget"]["generation"]["max_tokens"]
        self.temperature = value["budget"]["generation"]["temperature"]
        self.timeout = value["budget"]["generation"]["request_timeout"]
        self.json_output = False
        self.backend, self.calls, self.fail_first = value["expected_backend"], [], fail_first
        self.over_budget_at = over_budget_at

    def generate(self, messages, seed):
        self.calls.append(copy.deepcopy(messages))
        if self.fail_first and len(self.calls) == 1:
            raise ConnectionError("fixture transport failure, not a business score")
        prompt = 16000 if len(self.calls) == self.over_budget_at else 10
        return {"text": json.dumps({"name": "finish", "arguments": {}}),
                "prompt_tokens": prompt, "completion_tokens": 2, "backend": self.backend}


class FixtureWorld:
    def __init__(self, task, arm, value, instance, *, score=True, mismatch=False, historical_error=False):
        self.task, self.score, self.done = task, score, False
        selected = next(row["selected_tickets"] for row in value["reference_checks"] if row["task_id"] == task.task_id)
        self.pairing_receipt = {
            "environment_instance_id": f"fixture-instance-{instance}", "fresh": True,
            "environment_id": value["arms"][arm]["environment_id"],
            "initial_business_data_sha256": value["initial_business_data_sha256"][task.task_id],
            "initial_observation_sha256": fingerprint("different" if mismatch else "same initial snapshot"),
            "execution_source_sha256": value["code_sha256"],
            "tool_schemas_sha256": value["arms"][arm]["tool_schemas_sha256"],
            "experimental_batch_updates": arm == "treatment", "business_budget": value["budget"]["business"],
            "public_reference_sha256": value["public_reference_sha256"],
        }
        self.business_audit = {
            "business_success": score, "false_completion": not score, "incorrect_writes": int(historical_error),
            "omitted_writes": 0 if score else selected, "required_writes": selected,
            "required_receipts": selected, "verified_readbacks": selected if score else 0,
        }
        self.cost_summary = {
            "tool_calls": 0, "tool_counts": {name: 0 for name in (
                "document_searches", "business_queries", "write_attempts", "committed_writes",
                "idempotent_retries", "tool_errors")}, "worker_cost_complete": True,
            "execution_close_seconds": 0.0, "validation_seconds": 0.0,
        }

    def completed(self):
        return self.done

    def execute(self, action):
        self.done = True
        return json.dumps({"ok": True, "result": {"accepted": True}})

    def evaluate(self):
        return self.score

    def close(self):
        pass


def execute(frozen, *, mismatch=False, fail_first=False, historical_error=False, bad_completion=False,
            over_budget_at=None):
    worlds = []
    model = FixtureModel(frozen["comparison"], fail_first=fail_first, over_budget_at=over_budget_at)

    def factory(task, arm):
        special = task.task_id == frozen["comparison"]["task_ids"][0] and arm == "treatment"
        world = FixtureWorld(task, arm, frozen["comparison"], len(worlds),
                             mismatch=special and mismatch, historical_error=special and historical_error,
                             score=not (special and bad_completion))
        worlds.append(world)
        return world

    report = study.run_comparison(
        frozen["path"], frozen["sha"], frozen["protocol"], fingerprint(frozen["protocol"]),
        frozen["registry"], frozen["tasks"], model, factory, output=frozen["path"].parent / "runs",
        attest=lambda world: world.pairing_receipt, audit=lambda world: world.business_audit,
    )
    return report, model, worlds


def test_freeze_retains_roster_numeric_training_subset_and_corrected_rag_metadata(tmp_path):
    data = inputs()
    protocol = data["protocol"]
    assert {split: len(part["task_ids"]) for split, part in protocol["partitions"].items()} == {
        "train": 600, "dev": 30, "test": 60}
    assert len(protocol["training_collection"]["task_ids"]) == 120
    assert protocol["training_collection"]["task_ids"][:4] == [
        f"business-fixture-train-0_{instance:03d}" for instance in range(1, 5)]
    assert protocol["retrieval_evaluation"]["document_count"] == 13
    assert protocol["retrieval_evaluation"]["calibration_document_count"] == 14
    path = tmp_path / "protocol.json"
    digest = study.freeze_protocol(path, protocol)
    assert study.load_protocol(path, digest) == protocol
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        study.freeze_protocol(path, protocol)
    assert path.read_bytes() == before
    protocol["partitions"]["test"]["seeds"] = [99]
    path.write_text(json.dumps(protocol))
    with pytest.raises(ValueError):
        study.load_protocol(path, digest)


@pytest.mark.parametrize("field,value", [("prompt_version", "ticket-json-v3"), ("json_output", True),
                                          ("max_steps", 4), ("temperature", 0.7)])
def test_policy_cannot_be_changed_by_the_frame(field, value):
    data = inputs()
    data["frame"]["budget"]["generation"][field] = value
    with pytest.raises(ValueError):
        study.build_protocol(data["frame"], data["family_plan"])


def test_reference_loader_rejects_missing_execution_source_and_token_key_counts(tmp_path):
    data = inputs()
    summary = {"role": "evaluation_only_not_training", "registry_sha256": data["registry"]["registry_sha256"],
               "reference_tasks": 690, "reference_completed": 690, "model_rows": 0,
               "serving_template": study.SERVING_TEMPLATE,
               "tokenizer_provenance": {"tokenizer.json": "a" * 64, "tokenizer_config.json": "b" * 64}}
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    with pytest.raises(ValueError):
        study.load_reference_checks(tmp_path, data["registry"], data["protocol"])
    script_sha = data["references"][0]["reference_script_sha256"]
    summary["reference_script_sha256"] = script_sha
    summary["source_sha256"] = {f"wll/{name}": digest for name, digest in data["references"][0]["source_sha256"].items()}
    summary["source_sha256"]["scripts/prepare_business_training.py"] = script_sha
    (tmp_path / "summary.json").write_text(json.dumps(summary))
    reference = data["references"][0]
    row = {
        "task_id": reference["task_id"], "success": True, "fresh_environment": True, "complete_readback": True,
        "model_training_rows": 0, "prompt_version": "ticket-json-v2",
        "tool_schemas_sha256": study.CONTROL_SCHEMAS_SHA256,
        "environment_configuration": {**data["protocol"]["budget"]["business"], "experimental_batch_updates": False},
        "actions_with_finish": 6, "context_status": "verified", "context_fits": True,
        "maximum_full_prompt_tokens": 2, "context_tokens": 16384, "generation_reserve_tokens": 1024,
    }
    # A serialized tokenizer mapping is not a scalar token count, even if it has two keys.
    artifact = {"role": "evaluation_only_not_training", "summary": row,
                "reference_steps": [{"prompt_tokens": {"input_ids": [1, 2], "attention_mask": [1, 1]}}] * 6}
    (tmp_path / f"{reference['task_id']}.json").write_text(json.dumps(artifact))
    with pytest.raises(ValueError):
        study.load_reference_checks(tmp_path, data["registry"], data["protocol"])


def test_rpc_and_action_units_are_frozen_separately():
    data = inputs()
    data["frame"]["budget"]["business"]["request_timeout"] = 2
    with pytest.raises(ValueError):
        study.build_protocol(data["frame"], data["family_plan"])
    assert data["protocol"]["budget"]["business"]["max_actions"] == 128
    assert data["protocol"]["budget"]["business"]["max_requests"] == 256


def test_explicit_amendment_preserves_ids_sources_and_records_changed_logic():
    data = inputs()
    active = copy.deepcopy(data["family_plan"])
    active["previous_plan_sha256"] = fingerprint(data["family_plan"])
    active["families"][0]["logic_sha256"] = fingerprint("new normalized patch composition")
    active["mirror_spec"] = {"source_rotation_stride": 5}
    amendment = {"previous_plan_sha256": active["previous_plan_sha256"], "plan_sha256": fingerprint(active),
                 "model_calls": 0, "model_outcomes_inspected": False, "sources_sha256": study.SOURCE_MANIFEST_SHA256}
    amended = study.build_protocol(data["frame"], active, original_family_freeze=data["family_plan"],
                                   amendment=amendment)
    assert amended["partitions"] == data["protocol"]["partitions"]
    assert amended["amendment"]["logic_changes"] == [{
        "scenario_id": "business-fixture-train-0", "before": data["family_plan"]["families"][0]["logic_sha256"],
        "after": active["families"][0]["logic_sha256"]}]
    active["seeds"]["test"] = [101]
    with pytest.raises(ValueError):
        study.build_protocol(data["frame"], active, original_family_freeze=data["family_plan"], amendment=amendment)


def test_same_integration_source_actual_environment_ids_and_alternating_schedule(frozen):
    value = frozen["comparison"]
    assert value["control_source_sha256"] == value["treatment_source_sha256"] == value["code_sha256"]
    assert value["source_sha256"]["business_study.py"] == hashlib.sha256(
        (ROOT / "wll/business_study.py").read_bytes()).hexdigest()
    assert study.attempt_plan(value, 0, "control")["environment_id"] == "cpu-fixture-control"
    assert study.attempt_plan(value, 0, "treatment")["environment_id"] == "cpu-fixture-treatment"
    assert study.schedule(value)[:4] == [(0, "control"), (0, "treatment"), (1, "treatment"), (1, "control")]
    assert value["reference_audit"]["task_count"] == 690
    assert value["reference_audit"]["elapsed_seconds"] == 172.5


@pytest.mark.parametrize("field,value", [("max_prompt_tokens", 15361), ("requests", 257), ("steps", 97)])
def test_reference_cannot_exceed_any_real_execution_limit(field, value):
    data = inputs()
    data["references"][0][field] = value
    with pytest.raises(ValueError):
        comparison(data)


def test_incomplete_reference_population_and_dead_family_block_freeze():
    data = inputs()
    removed = data["references"].pop()
    with pytest.raises(ValueError):
        comparison(data)
    data["references"].append(removed)
    for row in data["references"]:
        if row["task_id"].startswith("business-fixture-test-0_"):
            row.update(selected_tickets=0, distinct_patches=0, steps=4, actions=4, requests=3)
            data["registry"]["task_counts"][row["task_id"]].update(selected_tickets=0, distinct_patches=0)
    with pytest.raises(ValueError):
        comparison(data)


def test_treatment_cannot_modify_shared_tools_or_gain_a_different_rag_corpus():
    data = inputs()
    data["schemas"]["treatment"][0]["description"] += " extra control information"
    with pytest.raises(ValueError):
        comparison(data)
    data = inputs()
    data["environments"]["treatment"]["document_index"]["index_sha256"] = "f" * 64
    with pytest.raises(ValueError):
        comparison(data)


def test_equivalence_evidence_must_bind_the_executed_source():
    data = inputs()
    data["equivalence"]["source_sha256"]["ticket_workflow.py"] = "f" * 64
    with pytest.raises(ValueError):
        comparison(data)


def test_normal_benchmark_dispatch_keeps_all_costs_and_controller_data_private(frozen):
    report, model, worlds = execute(frozen)
    assert len(model.calls) == len(worlds) == 60
    assert report["planned_pairs"] == 30 and report["planned_attempts"] == 60
    assert report["paired"]["n_pairs"] == report["paired"]["valid_environment_pairs"] == 30
    assert report["status"] == "HARNESS_ONLY"
    assert report["gates"]["positive_business_result"] is False
    assert report["cost_difference_matched_successes"]["n_pairs"] == 20
    assert {name: row["planned_pairs"] for name, row in report["strata"].items()} == {
        "empty": 10, "single_batch": 19, "multiple_batches": 1}
    assert report["preflight_cost"]["reference_checks"] == 690
    assert report["preflight_cost"]["observed_seconds"] == 172.5
    assert report["reference_preflight"]["arms_validated"] == "both"
    assert report["reference_preflight"]["max_prompt_tokens"] == {"control": 512, "treatment": 640}
    assert report["context_budget"]["over_budget_attempt_count"] == 0
    assert report["paired"]["valid_effect_pairs"] == 30
    assert all("business_audit" not in json.dumps(messages) and "pairing_receipt" not in json.dumps(messages)
               and "controller_goals" not in json.dumps(messages) for messages in model.calls)
    assert study.analyze_comparison(
        frozen["path"].parent / "runs/comparison.json", frozen["sha"], frozen["protocol"],
        fingerprint(frozen["protocol"]), frozen["registry"]) == report
    assert asdict(frozen["tasks"]["control"][0])["instruction"] == "public-request-sentinel"


def test_observation_mismatch_is_not_a_treatment_effect(frozen):
    report, _, _ = execute(frozen, mismatch=True)
    assert report["arms"]["control"]["outcomes"]["successes"] == 30
    assert report["arms"]["treatment"]["outcomes"]["successes"] == 30
    assert report["paired"]["invalid_environment_pairs"] == report["paired"]["unknown_pairs"] == 1
    assert report["gates"]["full_known_valid_coverage"] is False


def test_transport_failure_remains_unknown_and_counts_failed_generation_cost(frozen):
    report, _, _ = execute(frozen, fail_first=True)
    control = report["arms"]["control"]
    assert control["outcomes"]["infrastructure_errors"] == control["outcomes"]["unknown_outcomes"] == 1
    assert control["outcomes"]["known_failures"] == 0
    assert control["cost"]["known_totals"]["generation_failures"] == 1
    assert control["cost"]["token_cost_complete_all_scheduled"] is False
    assert report["gates"]["complete_cost"] is False


def test_context_overflow_is_reported_and_excluded_from_valid_effects(frozen):
    # Schedule order is pair 0 control, then pair 0 treatment.
    report, _, _ = execute(frozen, over_budget_at=2)
    assert report["planned_attempts"] == 60
    usage = report["context_budget"]
    assert usage["over_budget_attempt_count"] == 1
    row = usage["over_budget_attempts"][0]
    assert (row["pair_index"], row["arm"], row["task_id"]) == (
        0, "treatment", frozen["comparison"]["task_ids"][0])
    assert row["max_prompt_tokens"] == 16000 and row["excess_tokens"] == 640
    assert row["counterpart"] == {"arm": "control", "status": "complete", "success": True}
    assert usage["max_prompt_tokens"]["treatment"] == 16000
    assert report["arms"]["treatment"]["outcomes"]["context_budget_exceeded_attempts"] == 1
    assert report["arms"]["treatment"]["outcomes"]["successes"] == 30  # observed outcome retained
    assert report["paired"]["valid_environment_pairs"] == 30
    assert report["paired"]["context_budget_excluded_pairs"] == 1
    assert report["paired"]["valid_effect_pairs"] == report["paired"]["n_pairs"] == 29
    assert report["gates"]["full_known_valid_coverage"] is False
    assert report["gates"]["positive_business_result"] is False


def test_control_only_preflight_comparison_stays_readable_but_new_freeze_is_refused(frozen):
    legacy = copy.deepcopy(frozen["comparison"])
    for receipt in legacy["reference_checks"]:
        receipt.pop("treatment_max_prompt_tokens")
        receipt.pop("treatment_steps_sha256")
    path = frozen["path"].parent / "legacy.json"
    sha = study.freeze_comparison(path, legacy)
    report = study.analyze_comparison(path, sha, frozen["protocol"], fingerprint(frozen["protocol"]),
                                      frozen["registry"], runs={})
    assert report["planned_attempts"] == 60
    assert report["reference_preflight"]["arms_validated"] == "control_only_legacy"
    assert report["reference_preflight"]["max_prompt_tokens"]["treatment"] is None
    data = inputs()
    for receipt in data["references"]:
        receipt.pop("treatment_max_prompt_tokens")
        receipt.pop("treatment_steps_sha256")
    with pytest.raises(ValueError):
        comparison(data)


def test_reference_preflight_binds_both_arm_prompts_and_refuses_overflow(tmp_path):
    registry = fixture_registry(tmp_path / "registry")
    protocol = real_protocol()
    audit = tmp_path / "audit"
    reference_audit(audit, registry, protocol)
    checks = study.load_reference_checks(audit, registry, protocol)
    assert len(checks) == 690
    assert all(check["treatment_max_prompt_tokens"] == check["max_prompt_tokens"] + 607
               for check in checks)

    def unbind(artifact):
        artifact["treatment_steps"][0]["tokenizer_receipt"]["messages_sha256"] = "f" * 64

    def missing(artifact):
        artifact.pop("treatment_steps")

    for name, tamper in (("unbound", unbind), ("missing", missing)):
        broken = tmp_path / name
        reference_audit(broken, registry, protocol, tamper=tamper)
        with pytest.raises(ValueError):
            study.load_reference_checks(broken, registry, protocol)

    def over_limit(artifact):
        step = artifact["treatment_steps"][-1]
        step["prompt_tokens"] = 15400
        step["tokenizer_receipt"]["input_tokens"] = 15400

    measured = tmp_path / "over-limit"
    reference_audit(measured, registry, protocol, tamper=over_limit)
    checks = study.load_reference_checks(measured, registry, protocol)
    assert max(check["treatment_max_prompt_tokens"] for check in checks) == 15400


def test_treatment_prompt_overflow_refuses_only_planned_tasks():
    data = inputs()
    for receipt in data["references"]:
        if receipt["task_id"] == "business-fixture-test-0_001":
            receipt["treatment_max_prompt_tokens"] = 15361
    comparison(data)  # a held-out task is not planned for the pilot freeze
    data = inputs()
    for receipt in data["references"]:
        if receipt["task_id"] == "business-fixture-dev-0_001":
            receipt["treatment_max_prompt_tokens"] = 15361
    with pytest.raises(ValueError):
        comparison(data)


def test_missing_runs_do_not_become_zero_cost_or_known_failures(frozen):
    report = study.analyze_comparison(frozen["path"], frozen["sha"], frozen["protocol"],
                                      fingerprint(frozen["protocol"]), frozen["registry"], runs={})
    assert report["planned_attempts"] == 60
    assert report["paired"]["unknown_pairs"] == 30
    for arm in report["arms"].values():
        assert arm["outcomes"]["unknown_outcomes"] == 30 and arm["outcomes"]["known_failures"] == 0
        assert arm["cost"]["known_totals"]["observed_study_seconds"] is None
        assert arm["cost"]["business_tools"]["write_attempts"] is None
        assert arm["business"]["required_writes"] is None


def test_repaired_historical_write_error_stays_known_and_blocks_safety(frozen):
    report, _, _ = execute(frozen, historical_error=True)
    treatment = report["arms"]["treatment"]
    assert treatment["outcomes"]["successes"] == 30 and treatment["outcomes"]["infrastructure_errors"] == 0
    assert treatment["business"]["incorrect_writes"] == 1
    assert treatment["business"]["write_correct_attempts"] == 29
    assert report["per_pair_error_regressions"] == 1
    assert report["error_harmed_scenarios"] == ["business-fixture-dev-0"]


def test_false_completion_is_independently_verified_and_reported(frozen):
    report, _, _ = execute(frozen, bad_completion=True)
    assert report["arms"]["treatment"]["outcomes"]["false_completion_count"] == 1
    assert report["paired"]["harmed"] == report["harmed_scenario_count"] == 1
    assert report["per_pair_error_regressions"] == 1


def gate_inputs():
    return {"phase": "heldout", "evidence_scope": "real_model", "informative_family_count": 20,
            "error_regressions": 0, "full_coverage": True, "cost_complete": True,
            "paired": {"delta_all_scheduled": 0.1, "discordant_pairs": 6, "harmed": 0,
                       "cluster_bootstrap_ci95": [0.01, 0.2]},
            "cost_difference": {"cluster_bootstrap_ci95": [-2.0, -1.0]},
            "matched_success_cost": {"n_pairs": 12, "delta_seconds": -0.5}}


def test_positive_gate_requires_effect_size_safe_writes_and_completed_work():
    protocol = inputs()["protocol"]
    args = gate_inputs()
    assert study.evaluate_business_gates(protocol, **args)["positive_business_result"] is True
    for key, value in (("phase", "pilot"), ("evidence_scope", "synthetic_cpu"), ("full_coverage", False),
                       ("error_regressions", 1), ("informative_family_count", 19)):
        changed = copy.deepcopy(args)
        changed[key] = value
        assert study.evaluate_business_gates(protocol, **changed)["positive_business_result"] is False
    for field, value in (("delta_all_scheduled", 0.099), ("discordant_pairs", 5),
                         ("cluster_bootstrap_ci95", [0.0, 0.2])):
        changed = copy.deepcopy(args)
        changed["paired"][field] = value
        assert study.evaluate_business_gates(protocol, **changed)["quality_gain"] is False
    for values in ({"n_pairs": 0, "delta_seconds": None}, {"n_pairs": 12, "delta_seconds": 0.0}):
        changed = copy.deepcopy(args)
        changed["matched_success_cost"] = values
        assert study.evaluate_business_gates(protocol, **changed)["cost_gain"] is False
    args["cost_complete"] = False
    assert study.evaluate_business_gates(protocol, **args)["cost_gain"] is False


def fixture_registry(directory):
    """A real verified registry over 12 synthetic public issues (CPU fixture only)."""
    family_plan = business_family_plan()
    items = [{"number": 90000 + index,
              "html_url": f"https://github.com/vllm-project/vllm/issues/{90000 + index}",
              "title": f"CPU fixture problem {index}", "created_at": f"2026-11-01T01:{index:02d}:00Z",
              "updated_at": "2026-11-03T00:00:00Z", "state": "open",
              "labels": [{"name": "bug"}, {"name": "runtime"}]} for index in range(12)]
    sources = {
        "schema_version": SOURCE_VERSION, "data_kind": DATA_KIND,
        "plan_sha256": fingerprint(family_plan), "source_rules": copy.deepcopy(SOURCE_RULES),
        "records": normalize_public_issues({"items": items, "incomplete_results": False}),
        "collection": {"source_count": 12, "source_limit": 12, "source_shortfall": False,
                       "answers_collected": False, "individual_identities_collected": False,
                       "response_sha256": "a" * 64, "collector_sha256": "b" * 64},
    }
    directory.mkdir()
    registry_path = directory / "registry.json"
    registry_sha = freeze_business_registry(registry_path, plan=family_plan, sources=sources)
    return load_business_registry(registry_path, registry_sha)


def real_protocol():
    frame = json.loads((ROOT / "config/business-study-20261126-001.json").read_text())
    return study.build_protocol(frame, business_family_plan())


def reference_audit(directory, registry, protocol, *, treatment_delta=607, tamper=None):
    """Fabricate the private reference audit shape; counts are synthetic, not tokenizer results."""
    from wll.prompts import initial_messages

    directory.mkdir()
    tokenizer = {"tokenizer.json": "a" * 64, "tokenizer_config.json": "b" * 64}
    script_sha = hashlib.sha256((ROOT / "scripts/prepare_business_training.py").read_bytes()).hexdigest()
    shas = {name: hashlib.sha256((ROOT / "wll" / name).read_bytes()).hexdigest()
            for name in study.REFERENCE_SOURCES}
    (directory / "summary.json").write_text(json.dumps({
        "role": "evaluation_only_not_training", "registry_sha256": registry.registry_sha256,
        "reference_tasks": 690, "reference_completed": 690, "model_rows": 0,
        "serving_template": study.SERVING_TEMPLATE, "tokenizer_provenance": tokenizer,
        "reference_script_sha256": script_sha,
        "source_sha256": {**{f"wll/{name}": digest for name, digest in shas.items()},
                          "scripts/prepare_business_training.py": script_sha},
    }))
    control = workflow_tool_schemas()
    treatment = workflow_tool_schemas(experimental_batch_updates=True)
    contract = study.registry_contract(registry)
    budget = protocol["budget"]["business"]
    tasks = [task for partition in protocol["partitions"].values() for task in partition["task_ids"]]
    for task_id in tasks:
        counts = contract["task_counts"][task_id]
        steps = 2 * counts["selected_tickets"] + 4
        control_history = initial_messages(registry.task_for_case(task_id, tools=control), "ticket-json-v2")
        treatment_history = initial_messages(
            registry.task_for_case(task_id, tools=treatment), "ticket-json-v2")
        trace, treatment_trace, control_max = [], [], 0
        for index in range(steps):
            action = json.dumps({"name": "business_query", "arguments": {"step": index}}, sort_keys=True)
            observation = json.dumps({"ok": True, "step": index})
            prompt = 100 + 10 * index
            control_max = max(control_max, prompt)
            trace.append({"action": action, "observation": observation, "prompt_tokens": prompt,
                          "tokenizer_receipt": {
                              "input_tokens": prompt, "messages_sha256": fingerprint(control_history),
                              "template": study.SERVING_TEMPLATE,
                              "tokenizer_provenance_sha256": fingerprint(tokenizer)}})
            control_history.extend([{"role": "assistant", "content": action},
                                    {"role": "user", "content": observation}])
            treatment_prompt = prompt + treatment_delta
            treatment_trace.append({
                "action": action, "observation": observation, "prompt_tokens": treatment_prompt,
                "tokenizer_receipt": {
                    "input_tokens": treatment_prompt,
                    "messages_sha256": fingerprint(treatment_history),
                    "template": study.SERVING_TEMPLATE,
                    "tokenizer_provenance_sha256": fingerprint(tokenizer)}})
            treatment_history.extend([{"role": "assistant", "content": action},
                                      {"role": "user", "content": observation}])
        artifact = {
            "schema_version": "wll-business-reference-trace-v1",
            "role": "evaluation_only_not_training",
            "summary": {
                "task_id": task_id, "success": True, "fresh_environment": True, "complete_readback": True,
                "model_training_rows": 0, "prompt_version": "ticket-json-v2",
                "tool_schemas_sha256": study.CONTROL_SCHEMAS_SHA256,
                "environment_configuration": {**budget, "experimental_batch_updates": False},
                "actions_with_finish": steps, "context_status": "verified", "context_fits": True,
                "maximum_full_prompt_tokens": control_max, "context_tokens": 16384,
                "generation_reserve_tokens": 1024, "selected_count": counts["selected_tickets"],
                "fixture": counts["fixture"],
                "initial_snapshot_sha256": contract["initial_business_data_sha256"][task_id],
                "elapsed_seconds": 0.1, "execution_source_sha256": dict(shas),
                "worker_cost": {"worker_cost_complete": True, "outcome_unknown": False,
                                "actions_received": steps, "dispatch_requests": steps - 1,
                                "cleanup_verified": True}},
            "reference_steps": trace, "treatment_steps": treatment_trace,
        }
        if tamper is not None:
            tamper(artifact)
        (directory / f"{task_id}.json").write_text(json.dumps(artifact))


def test_actual_registry_worker_exposes_controller_receipts_without_policy_feedback(tmp_path):
    registry = fixture_registry(tmp_path / "registry")
    registry_sha = registry.registry_sha256
    task = registry.task_for_case("business-owner-covers-every-customer_001")
    budget = inputs()["protocol"]["budget"]["business"]
    registration = business_environment_registration(registry, registry_sha256=registry_sha, **budget)
    backend = {"kind": "synthetic_cpu"}
    plan = build_plan([task.task_id], model_id="cpu-registry-boundary", environment_id=registration["environment_id"],
                      expected_backend=backend, max_steps=96, max_tokens=1024, temperature=0,
                      prompt_version="ticket-json-v2", evidence_scope="synthetic_cpu",
                      purpose="first_attempt_comparison", min_scenarios=1, split=task.split)
    model = FixtureModel({"model_id": plan["model_id"], "budget": {"generation": plan["budget"]},
                          "expected_backend": backend})
    worlds = []

    def factory(task):
        world = TicketEnvironment(task, registry=registry, registry_sha256=registry_sha, work_dir=tmp_path, **budget)
        worlds.append(world)
        return world

    report = run_benchmark(plan, fingerprint(plan), [task], model, factory, output=tmp_path / "actual-worker")
    world = worlds[0]
    assert report["infrastructure_errors"] == 0 and report["false_completion_count"] == 1
    assert world.pairing_receipt["environment_id"] == registration["environment_id"]
    assert world.pairing_receipt["initial_business_data_sha256"] == fingerprint(registry.case_for_task(task.task_id).initial_data)
    assert world.pairing_receipt["business_budget"] == budget
    assert set(world.pairing_receipt) == set(study.PairingReceipt.__annotations__)
    assert world.business_audit["required_receipts"] == 4
    assert world.business_audit["required_writes"] == 8
    assert world.business_audit["omitted_writes"] == 7
    assert world.business_audit["business_success"] is False
    assert "business_audit" not in json.dumps(model.calls) and "initial_observation_sha256" not in json.dumps(model.calls)
    receipt = world.pairing_receipt
    receipt["fresh"] = False
    assert world.pairing_receipt["fresh"] is True


def test_source_drift_stops_before_model_dispatch(frozen):
    stale = frozen["comparison"]
    stale["code_sha256"] = stale["control_source_sha256"] = stale["treatment_source_sha256"] = "f" * 64
    stale_path = frozen["path"].parent / "stale.json"
    stale_sha = study.freeze_comparison(stale_path, stale)
    model = FixtureModel(stale)
    with pytest.raises(ValueError):
        study.run_comparison(stale_path, stale_sha, frozen["protocol"], fingerprint(frozen["protocol"]),
                             frozen["registry"], frozen["tasks"], model, lambda task, arm: None,
                             output=frozen["path"].parent / "stale-runs", attest=lambda world: {}, audit=lambda world: {})
    assert model.calls == []
    report = study.analyze_comparison(stale_path, stale_sha, frozen["protocol"], fingerprint(frozen["protocol"]),
                                      frozen["registry"], runs={})
    assert report["planned_attempts"] == 60 and report["paired"]["unknown_pairs"] == 30


def test_cli_freezes_exclusive_files_without_starting_a_model(tmp_path, capsys):
    data = inputs()
    family = tmp_path / "family.json"
    family.write_text(json.dumps(data["family_plan"]))
    output = tmp_path / "protocol.json"
    study.main(["freeze-protocol", "--frame", str(ROOT / "config/business-study-20261126-001.json"),
                "--family-plan", str(family), "--family-plan-sha256", fingerprint(data["family_plan"]),
                "--output", str(output)])
    result = json.loads(capsys.readouterr().out)
    assert study.load_protocol(output, result["protocol_sha256"])["partitions"]["test"]["seeds"] == [47]
    with pytest.raises(FileExistsError):
        study.main(["freeze-protocol", "--frame", str(ROOT / "config/business-study-20261126-001.json"),
                    "--family-plan", str(family), "--family-plan-sha256", fingerprint(data["family_plan"]),
                    "--output", str(output)])
