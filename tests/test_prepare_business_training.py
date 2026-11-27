from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from scripts.collect_public_business_data import normalize_public_issues
from scripts.prepare_business_training import (
    _action_shape,
    _validate_source_episode,
    export_business_training,
    freeze_training_collection,
    load_public_retrieval_requests,
    training_collection_plan,
)
from wll.business_scenarios import (
    DATA_KIND,
    SOURCE_RULES,
    SOURCE_VERSION,
    business_family_plan,
    freeze_business_registry,
    load_business_registry,
)
from wll.protocol import Episode, Step, fingerprint
from wll.ticket_workflow import TicketEnvironment
from wll.training import export_first_attempt_examples


@pytest.fixture
def registry(tmp_path):
    records = normalize_public_issues({"incomplete_results": False, "items": [
        {"number": 95000 + index, "html_url": f"https://github.com/vllm-project/vllm/issues/{95000 + index}",
         "title": f"Public issue fixture {index}", "created_at": f"2026-11-01T02:0{index}:00Z",
         "updated_at": "2026-11-03T00:00:00Z", "state": "open", "labels": [{"name": "bug"}]}
        for index in range(2)]})
    sources = {"schema_version": SOURCE_VERSION, "data_kind": DATA_KIND,
               "plan_sha256": fingerprint(business_family_plan()), "source_rules": copy.deepcopy(SOURCE_RULES),
               "records": records, "collection": {"source_count": 2, "source_limit": 12, "source_shortfall": True,
                                                   "answers_collected": False, "individual_identities_collected": False,
                                                   "response_sha256": "a" * 64, "collector_sha256": "b" * 64}}
    path = tmp_path / "registry.json"
    digest = freeze_business_registry(path, plan=business_family_plan(), sources=sources)
    return load_business_registry(path, digest)


def source_episode(task, *, backend=None):
    backend = backend or {"kind": "public-contract-test-fixture", "model_repo": "Qwen/Qwen3.5-9B"}
    return Episode(task=task, model_id="Qwen/Qwen3.5-9B", seed=41,
                   steps=[Step(action='{"name":"finish","arguments":{}}',
                               observation='{"ok":true,"result":{"accepted":true,"status":"success"}}')],
                   success=True, termination="completed", metadata={"backend": backend, "prompt_version": "ticket-json-v3"})


def test_collection_freezes_first_four_instances_and_reports_zero_verified_rows(registry, tmp_path):
    plan = training_collection_plan(registry)
    assert plan["pilot_training_tasks"] == len(plan["task_ids"]) == 120
    assert plan["candidate_training_tasks"] == 600
    assert plan["source_issues"] == 2
    assert plan["verified_model_rows"] == 0
    assert all(task_id.endswith(("_001", "_002", "_003", "_004")) for task_id in plan["task_ids"])
    assert len(plan["allowed_train_scenarios"]) == 30
    assert len(plan["excluded_dev_scenarios"]) == 10
    assert len(plan["excluded_test_scenarios"]) == 20
    assert plan["reference_plans_are_training_inputs"] is False
    path = tmp_path / "collection.json"
    digest = freeze_training_collection(path, registry)
    assert digest == fingerprint(json.loads(path.read_text()))
    with pytest.raises(FileExistsError):
        freeze_training_collection(path, registry)


@pytest.mark.parametrize("mutation", [
    lambda episode: setattr(episode, "branch", "recovery"),
    lambda episode: setattr(episode, "replayed_steps", 1),
    lambda episode: setattr(episode, "experience_id", "recovered-suffix"),
    lambda episode: setattr(episode, "success", False),
    lambda episode: setattr(episode, "seed", 47),
    lambda episode: episode.metadata.update(backend={"kind": "synthetic_cpu", "model_repo": "Qwen/Qwen3.5-9B"}),
])
def test_recovery_cpu_and_wrong_seed_cannot_become_positive_targets(registry, mutation):
    tasks = {task.task_id: task for task in registry.tasks("train", tools=[])}
    episode = source_episode(next(iter(tasks.values())))
    backend = episode.metadata["backend"]
    mutation(episode)
    with pytest.raises(ValueError):
        _validate_source_episode(episode, tasks=tasks, backend=backend)


def test_heldout_source_is_rejected_even_if_its_success_flag_is_true(registry):
    task = registry.tasks("test", tools=[])[0]
    episode = source_episode(task)
    with pytest.raises(ValueError):
        _validate_source_episode(episode, tasks={task.task_id: task}, backend=episode.metadata["backend"])


def test_json_action_boundary_rejects_python_without_executing_it(registry):
    tasks = {task.task_id: task for task in registry.tasks("train", tools=[])}
    episode = source_episode(next(iter(tasks.values())))
    episode.steps[0].action = "print('must not execute')"
    with pytest.raises(ValueError):
        _validate_source_episode(episode, tasks=tasks, backend=episode.metadata["backend"])


INVALID_ACTIONS = [
    '{"name":"business_query","arguments":{"sql":"SELECT 1",parameters:[]}}',
    '"business_query"',
    "[]",
    '{"name":"business_query"}',
    '{"name":"business_query","arguments":[]}',
]


@pytest.mark.parametrize("action", INVALID_ACTIONS)
def test_rejected_invalid_json_action_is_replay_history_and_never_a_target(registry, action):
    task_id = registry.tasks("train", tools=[])[0].task_id
    world = TicketEnvironment(task_id, registry=registry, registry_sha256=registry.registry_sha256)
    try:
        rejected = Step(action=action, observation=world.execute(action))
        episode = source_episode(world.task)
        episode.steps.insert(0, rejected)
    finally:
        world.close()
    assert json.loads(rejected.observation)["error"]["code"] == "invalid_arguments"
    approved = _validate_source_episode(
        episode, tasks={task_id: episode.task}, backend=episode.metadata["backend"],
    )
    rows = [row for row in export_first_attempt_examples([episode]) if row["step_index"] in approved]
    assert [row["step_index"] for row in rows] == [1]
    assert rows[0]["messages"][2:4] == [
        {"role": "assistant", "content": rejected.action},
        {"role": "user", "content": rejected.observation},
    ]


@pytest.mark.parametrize("action", INVALID_ACTIONS)
@pytest.mark.parametrize("observation", [
    '{"ok":true,"result":{"accepted":true,"status":"success"}}',
    '{"ok":false,"error":{"code":"not_found","message":"Missing.",'
    '"retryable":false,"details":{}}}',
    "{not json",
])
def test_invalid_json_action_without_its_worker_rejection_is_refused(registry, observation, action):
    task = registry.tasks("train", tools=[])[0]
    episode = source_episode(task)
    episode.steps[0] = Step(
        action=action,
        observation=observation,
    )
    with pytest.raises(ValueError):
        _validate_source_episode(episode, tasks={task.task_id: task}, backend=episode.metadata["backend"])


def test_export_rejects_posthoc_membership_before_opening_a_run(registry, tmp_path):
    collection = training_collection_plan(registry)
    collection["task_ids"] = collection["task_ids"][:1]
    with pytest.raises(ValueError):
        export_business_training(run=tmp_path / "no-run", registry=registry, collection=collection,
                                 collection_sha256=fingerprint(collection),
                                 protocol_contract={"role": "protocol", "data_plan_sha256": collection["data_plan_sha256"]},
                                 gpu_receipt=tmp_path / "no-gpu-receipt", output=tmp_path / "no-export")
    assert not (tmp_path / "no-export").exists()


def test_export_accepts_active_v2_contract_before_reading_run_files(registry, tmp_path):
    collection = training_collection_plan(registry)
    contract = {
        "role": "protocol", "data_plan_sha256": "a" * 64,
        "active_data_plan_sha256": collection["data_plan_sha256"],
        "active_registry_sha256": registry.registry_sha256,
        "fixed_budgets": {"generation": {"json_output": False}, "business": {}},
    }
    with pytest.raises(FileNotFoundError):
        export_business_training(
            run=tmp_path / "not-yet-collected", registry=registry, collection=collection,
            collection_sha256=fingerprint(collection), protocol_contract=contract,
            gpu_receipt=tmp_path / "not-yet-closed.json", output=tmp_path / "not-exported",
        )
    assert not (tmp_path / "not-exported").exists()


@pytest.mark.parametrize("field", ["active_data_plan_sha256", "active_registry_sha256"])
def test_export_rejects_changed_active_contract_before_reading_run_files(registry, tmp_path, field):
    collection = training_collection_plan(registry)
    contract = {
        "role": "protocol", "data_plan_sha256": collection["data_plan_sha256"],
        "active_data_plan_sha256": collection["data_plan_sha256"],
        "active_registry_sha256": registry.registry_sha256,
        "fixed_budgets": {"generation": {}, "business": {}},
    }
    contract[field] = "f" * 64
    with pytest.raises(ValueError, match="collection or protocol"):
        export_business_training(
            run=tmp_path / "missing", registry=registry, collection=collection,
            collection_sha256=fingerprint(collection), protocol_contract=contract,
            gpu_receipt=tmp_path / "missing-gpu.json", output=tmp_path / "not-exported",
        )


def test_action_diversity_does_not_count_renamed_ticket_or_request_identifiers():
    first = json.dumps({"name": "ticket_update", "arguments": {"ticket_id": "T-001", "request_id": "one",
                                                              "expected_version": 1, "patch": {"priority": "high"}}})
    second = json.dumps({"name": "ticket_update", "arguments": {"ticket_id": "T-999", "request_id": "two",
                                                               "expected_version": 9, "patch": {"priority": "high"}}})
    assert _action_shape(first) == _action_shape(second)
    changed = json.loads(second)
    changed["arguments"]["patch"] = {"status": "in_progress"}
    assert _action_shape(first) != _action_shape(json.dumps(changed))


def test_independent_public_retrieval_requests_strip_gold_and_identity():
    path = Path(__file__).resolve().parents[1] / "data/business-retrieval-requests-20261126-001.json"
    requests = load_public_retrieval_requests(path, hashlib.sha256(path.read_bytes()).hexdigest())
    assert len(requests) == 32
    assert len({identifier for identifier, _ in requests}) == 32
    for identifier, request in requests:
        assert identifier.startswith("business-rag_")
        assert set(request) == {"query", "context", "as_of", "sources", "versions"}
        assert "answerable" not in request and "relevant_documents" not in request
    assert requests[3][1]["as_of"].isoformat() == "2026-08-31"
    assert requests[3][1]["versions"] == ["1.0"]
    assert requests[4][1]["versions"] == ["1.1"]


def test_retrieval_pack_with_private_labels_is_rejected_before_execution(tmp_path):
    original = Path(__file__).resolve().parents[1] / "data/business-retrieval-requests-20261126-001.json"
    data = json.loads(original.read_text())
    data["requests"][0]["answerable"] = True
    path = tmp_path / "labelled-public.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        load_public_retrieval_requests(path, hashlib.sha256(path.read_bytes()).hexdigest())
