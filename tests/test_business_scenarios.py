from __future__ import annotations

import copy
import json
from collections import Counter

import pytest

from scripts.collect_public_business_data import normalize_public_issues
from wll.business_scenarios import (
    DATA_KIND,
    SEEDS,
    SOURCE_RULES,
    SOURCE_VERSION,
    business_family_plan,
    freeze_business_plan,
    freeze_business_registry,
    load_business_plan,
    load_business_registry,
    validate_business_sources,
    validate_reference_plan,
)
from wll.protocol import fingerprint


def sources(*, open_only=False):
    items = [{"number": 90000 + index, "html_url": f"https://github.com/vllm-project/vllm/issues/{90000 + index}",
              "title": f"Public CUDA problem {index}", "created_at": f"2026-11-01T01:{index:02}:00Z",
              "updated_at": "2026-11-03T00:00:00Z", "state": "open" if open_only or index % 2 == 0 else "closed",
              "labels": [{"name": "bug"}, {"name": "runtime"}] if open_only or index % 2 else [{"name": "bug"}]}
             for index in range(12)]
    return {"schema_version": SOURCE_VERSION, "data_kind": DATA_KIND,
            "plan_sha256": fingerprint(business_family_plan()), "source_rules": copy.deepcopy(SOURCE_RULES),
            "records": normalize_public_issues({"items": items, "incomplete_results": False}),
            "collection": {"source_count": 12, "source_limit": 12, "source_shortfall": False,
                           "answers_collected": False, "individual_identities_collected": False,
                           "response_sha256": "a" * 64, "collector_sha256": "b" * 64}}


def registry_at(tmp_path, *, open_only=False):
    path = tmp_path / "registry.json"
    digest = freeze_business_registry(path, plan=business_family_plan(), sources=sources(open_only=open_only))
    return load_business_registry(path, digest)


def test_exact_roles_ids_seeds_and_pilot_are_frozen_before_collection(tmp_path):
    path = tmp_path / "family-plan.json"
    digest = freeze_business_plan(path)
    plan = load_business_plan(path, digest)
    assert Counter(family["split"] for family in plan["families"]) == {"train": 30, "dev": 10, "test": 20}
    assert len({family["logic_sha256"] for family in plan["families"]}) == 60
    assert len({task_id for family in plan["families"] for task_id in family["task_ids"]}) == 690
    assert len(plan["train_collection_pilot_task_ids"]) == 120
    assert plan["seeds"] == {"train": [41], "dev": [43], "test": [47]}
    assert len(plan["known_exposed_scenarios"]) == 16
    assert not {family["scenario_id"] for family in plan["families"]} & set(plan["known_exposed_scenarios"])
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        freeze_business_plan(path)
    assert path.read_bytes() == before
    plan["seeds"]["test"] = [99]
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError):
        load_business_plan(path, digest)


def test_public_task_omits_goal_selection_sql_and_evaluation_identity(tmp_path):
    registry = registry_at(tmp_path)
    task = registry.tasks("test", tools=[])[0]
    case = registry.case_for_task(task.task_id)
    supervisor = json.loads(task.supervisor)
    assert supervisor["data_kind"] == "public_source_replay"
    assert supervisor["tools"] == []
    for forbidden in ("changes", "goals", "controller", "private", "scenario_id", "split", "reference_plan"):
        assert forbidden not in supervisor
    assert task.task_id not in task.supervisor + task.instruction
    assert case.split == task.split == "test"
    assert set(case.initial_data) == {"data_kind", "customers", "tickets"}
    assert "SELECT t.ticket_id" not in task.instruction
    case.initial_data["tickets"][0]["priority"] = "low"
    assert registry.case_for_task(task.task_id).initial_data["tickets"][0]["priority"] == "urgent"


def test_registry_rejects_role_source_revision_and_manifest_changes(tmp_path):
    registry_at(tmp_path)
    path = tmp_path / "registry.json"
    data = json.loads(path.read_text())
    original_sha = fingerprint(data)
    data["plan"]["families"][0]["split"] = "test"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_business_registry(path, original_sha)
    manifest = sources()
    manifest["records"][0]["source_url"] = "https://github.com/other/repository/issues/1"
    with pytest.raises(ValueError):
        validate_business_sources(manifest)


def test_actual_upstream_state_controls_selection_without_renaming_titles(tmp_path):
    registry = registry_at(tmp_path, open_only=True)
    case = registry.case_for_task("business-union-queues_001")
    assert case.changes
    changed = sources(open_only=True)
    for row in changed["records"]:
        row["state"] = "closed"
        revision = {key: row[key] for key in ("source_id", "updated_at", "original_title_sha256", "state", "labels")}
        row["revision_sha256"] = fingerprint(revision)
    second_path = tmp_path / "closed-registry.json"
    second_sha = freeze_business_registry(second_path, plan=business_family_plan(), sources=changed)
    closed = load_business_registry(second_path, second_sha).case_for_task("business-union-queues_001")
    assert closed.changes == ()
    assert [row["title"] for row in registry.registration["sources"]["records"]] == [row["title"] for row in changed["records"]]


def test_relational_division_selects_every_open_ticket_for_qualifying_owner(tmp_path):
    registry = registry_at(tmp_path, open_only=True)
    case = registry.case_for_task("business-owner-covers-every-customer_001")
    # support.high has one active ticket for each customer. The other owners
    # lack at least one customer in the declared V2 matrix.
    assert {ticket_id for ticket_id, _ in case.changes} == {"T-001", "T-013", "T-025", "T-037"}
    assert all(dict(patch) == {"assignee": "support.replay", "priority": "high"} for _, patch in case.changes)


def test_reference_uses_original_tools_retries_and_preserves_all_other_rows(tmp_path):
    registry = registry_at(tmp_path, open_only=True)
    results = [validate_reference_plan(registry, f"business-owner-covers-every-customer_{index:03}", work_dir=tmp_path)
               for index in range(1, 4)]
    assert all(row["success"] and row["complete_readback"] for row in results)
    assert all(row["actions_with_finish"] <= 96 for row in results)
    assert all(row["model_training_rows"] == 0 and row["context_fits"] is None for row in results)
    assert [row["fixture_events"] for row in results] == [0, 1, 1]
    assert all(row["model_feasibility_verified"] is False for row in results)


def test_reference_checks_full_history_and_reserves_generation_tokens(tmp_path):
    registry = registry_at(tmp_path, open_only=True)
    lengths = []

    def count(messages):
        lengths.append(len(messages))
        return len(messages) * 100

    result = validate_reference_plan(registry, "business-owner-covers-every-customer_001", work_dir=tmp_path,
                                     token_counter=count, context_tokens=3000, max_new_tokens=1024,
                                     private_trace_path=tmp_path / "private-reference.json")
    assert lengths == list(range(2, 2 + 2 * result["actions_with_finish"], 2))
    assert result["maximum_full_prompt_tokens"] == lengths[-1] * 100
    assert result["context_fits"] is False
    assert result["model_feasibility_verified"] is False
    private = json.loads((tmp_path / "private-reference.json").read_text())
    assert private["role"] == "evaluation_only_not_training"
    assert json.loads(private["reference_steps"][-1]["action"]) == {"arguments": {}, "name": "finish"}


def test_reference_binds_both_tool_catalogs_to_the_same_executed_history(tmp_path):
    from scripts.prepare_business_training import _record_treatment_history
    from wll.prompts import initial_messages
    from wll.ticket_workflow import workflow_tool_schemas

    registry = registry_at(tmp_path, open_only=True)
    task_id = "business-owner-covers-every-customer_001"
    provenance = {"tokenizer.json": "a" * 64, "tokenizer_config.json": "b" * 64}

    def count(messages):
        extra = 607 if any("experimental_ticket_batch_update" in row["content"] for row in messages[:2]) else 0
        return len(messages) * 100 + extra

    trace_path = tmp_path / "both-arm-reference.json"
    result = validate_reference_plan(
        registry, task_id, work_dir=tmp_path, token_counter=count,
        tokenizer_provenance=provenance, context_tokens=3500, max_new_tokens=1024,
        private_trace_path=trace_path,
    )
    result = _record_treatment_history(
        trace_path, registry.task_for_case(task_id, tools=workflow_tool_schemas(experimental_batch_updates=True)),
        token_counter=count, tokenizer_provenance=provenance, prompt_version="ticket-json-v2",
        context_tokens=3500, max_new_tokens=1024,
    )
    artifact = json.loads(trace_path.read_text())
    control, treatment = artifact["reference_steps"], artifact["treatment_steps"]
    assert len(control) == len(treatment) == result["actions_with_finish"]
    histories = [initial_messages(registry.task_for_case(
        task_id, tools=workflow_tool_schemas(experimental_batch_updates=enabled)), "ticket-json-v2")
        for enabled in (False, True)]
    for left, right in zip(control, treatment, strict=True):
        assert (left["action"], left["observation"]) == (right["action"], right["observation"])
        for history, step in zip(histories, (left, right), strict=True):
            assert step["prompt_tokens"] == count(history)
            assert step["tokenizer_receipt"]["messages_sha256"] == fingerprint(history)
            assert step["tokenizer_receipt"]["tokenizer_provenance_sha256"] == fingerprint(provenance)
            history.extend([{"role": "assistant", "content": step["action"]},
                            {"role": "user", "content": step["observation"]}])
    assert result["context_fits"] is True
    assert result["treatment_context_fits"] is False
    assert result["maximum_treatment_full_prompt_tokens"] == result["maximum_full_prompt_tokens"] + 607
    assert result["model_feasibility_verified"] is False
    assert result["model_training_rows"] == 0
    assert result["worker_cost"]["actions_received"] == len(control)


def test_every_frozen_family_query_executes_through_the_constrained_public_query(tmp_path):
    registry = registry_at(tmp_path)
    for split in SEEDS:
        for task in registry.tasks(split, tools=[]):
            if not task.task_id.endswith("_001"):
                continue
            result = validate_reference_plan(registry, task.task_id, work_dir=tmp_path)
            assert result["evidence_kind"] == "trusted_cpu_reference_only"
            assert result["success"] is True


def test_source_catalog_preserves_raw_fields_and_binding_without_goal_content(tmp_path):
    registry = registry_at(tmp_path)
    before = copy.deepcopy(registry.registration["sources"])
    task = registry.tasks("test", tools=[])[0]
    case = registry.case_for_task(task.task_id)
    anchors = [row for row in case.initial_data["tickets"] if "source_catalog=" in row["description"]]
    assert len(anchors) == 1
    assert anchors[0]["status"] == "resolved"
    catalog = json.loads(anchors[0]["description"].split("source_catalog=", 1)[1])
    assert catalog == [{"source_key": index, **{key: row[key] for key in SOURCE_RULES["fields"]}}
                       for index, row in enumerate(before["records"])]
    assert registry.registration["sources"] == before
    bindings = registry.source_bindings(task.task_id)
    assert len(bindings) == 28
    assert all(set(binding) == {"source_id", "revision_sha256", "source_title_sha256", "actor_title_sha256"}
               for binding in bindings.values())
    assert "changes" not in task.supervisor


def test_v2_fixed_condition_strata_cover_every_family_and_multi_request_use(tmp_path):
    manifest = sources()
    for index, row in enumerate(manifest["records"]):
        row["labels"] = ["bug", "runtime"] if index in {6, 7, 11} else ["bug"]
        row["state"] = "closed" if index in {3, 4, 8} else "open"
        row["revision_sha256"] = fingerprint({key: row[key] for key in
                                             ("source_id", "updated_at", "original_title_sha256", "state", "labels")})
    path = tmp_path / "v2-witnesses.json"
    sha = freeze_business_registry(path, plan=business_family_plan(), sources=manifest)
    registry = load_business_registry(path, sha)
    assert all(not part["families_without_nonempty_instance"] for part in registry.coverage().values())
    train = registry.case_for_task("business-owner-shared-customers_001")
    dev = registry.case_for_task("business-subject-mixed-active-statuses_003")
    assert len(train.changes) == len(dev.changes) == 26
    assert len({patch for _, patch in train.changes}) == 1
    assert len({patch for _, patch in dev.changes}) == 2
    assert len({binding["source_id"] for binding in registry.source_bindings(dev.task_id).values()}) == 1


def test_unknown_tasks_and_splits_are_rejected_at_the_registry_boundary(tmp_path):
    registry = registry_at(tmp_path)
    with pytest.raises(ValueError):
        registry.case_for_task("ticketdesk-routing_1")
    with pytest.raises(ValueError):
        registry.tasks("validation")
