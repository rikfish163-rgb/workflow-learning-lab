"""Synthetic public evidence exercises the harness and its input boundary."""

import copy
import json
import math
from dataclasses import FrozenInstanceError, asdict
from datetime import date

import pytest

from wll.document_retrieval import BM25Index, Document
from wll.protocol import Episode, Step, Task, fingerprint
from wll.recovery_memory import RecoveryMemory, freeze_bank, load_bank, select_candidate
from wll.ticket_tools import TicketTools, initialize_database


def action(name="ticket_update", **arguments):
    if name == "ticket_update":
        arguments = {
            "ticket_id": "T-synthetic", "request_id": "request-source",
            "expected_version": 1, "patch": {"priority": "high"}, **arguments,
        }
    return {"name": name, "arguments": arguments}


def success(version, *, request_id=None, ticket_id="T-synthetic"):
    result = {"ticket": {
        "ticket_id": ticket_id, "version": version, "priority": "high",
        "description": "SYNTHETIC_PRIVATE_BUSINESS_TEXT",
    }}
    if request_id is not None:
        result["request_id"] = request_id
    return {"ok": True, "result": result}


def failure(code):
    return {"ok": False, "error": {
        "code": code, "message": "SYNTHETIC_PUBLIC_ERROR_TEXT",
        "retryable": code == "temporary_failure",
        "details": {"current_version": 2} if code == "version_conflict" else {},
    }}


def pair(call, observation):
    return {"action": call, "observation": observation}


def document_search_pair():
    document = Document(
        doc_id="synthetic-recovery-doc", source="synthetic://recovery/reference", version="1",
        text="SYNTHETIC_PUBLIC_DOCUMENT_TEXT ticket",
        content_kind="synthetic_product_documentation", applies_when={},
        valid_from=date(2026, 1, 1), expires_at=None,
    )
    result = BM25Index((document,)).search("ticket", context={}, as_of=date(2026, 1, 1))
    return pair(
        action("document_search", query="ticket"),
        {"ok": True, "result": json.loads(json.dumps(asdict(result)))},
    )


def projection(trigger="version_conflict", *, scenario="train-a", receipt="replay-a"):
    pairs = [pair(action(), failure(trigger))]
    if trigger == "version_conflict":
        pairs.extend([
            pair(action("ticket_get", ticket_id="T-synthetic"), success(2)),
            pair(action(expected_version=2, request_id="request-new"),
                 success(3, request_id="request-new")),
        ])
    else:
        pairs.append(pair(action(), success(2, request_id="request-source")))
    return {
        "scenario_id": scenario, "source_role": "train_actor", "pairs": pairs,
        "replay": {
            "receipt_id": receipt, "fresh_environment": True, "observations_equal": True,
            "success": True, "replayed_steps": 1,
        },
    }


def bank(*projections):
    return freeze_bank(projections, train_scenario_ids=["train-a", "train-b"])


def query(trigger):
    return json.dumps(failure(trigger))


def test_version_conflict_candidate_retains_exact_qualified_train_evidence():
    source = projection()
    frozen = bank(source)
    candidate, = frozen.candidates
    record = candidate.to_dict()
    evidence, = record["evidence"]
    assert record["status"] == "candidate"
    assert record["source_role"] == evidence["source_role"] == "train_actor"
    assert evidence["scenario_id"] == "train-a"
    assert evidence["projection_sha256"] == fingerprint(source)
    assert evidence["replay_receipt_id"] == "replay-a"
    assert evidence["fresh_environment"] is True
    assert evidence["observations_equal"] is True
    assert evidence["success"] is True
    assert evidence["replayed_steps"] == 1
    assert evidence["pair_indices"] == [0, 1, 2]
    assert evidence["pair_sha256s"] == [fingerprint(item) for item in source["pairs"]]
    result = select_candidate(frozen, query("version_conflict"))
    assert result["candidate_ids"] == [candidate.candidate_id]
    assert "ticket_get" in result["text"] and "expected_version" in result["text"]
    assert "new request_id" in result["text"]
    assert "candidate" in result["text"] and "train_actor" in result["text"]


def test_temporary_failure_requires_identical_operation_and_complete_request():
    source = projection("temporary_failure")
    frozen = bank(source)
    candidate, = frozen.candidates
    assert candidate.trigger == "temporary_failure"
    assert candidate.evidence[0].pair_indices == (0, 1)
    result = select_candidate(frozen, query("temporary_failure"))
    assert result["candidate_ids"] == [candidate.candidate_id]
    assert "identical public operation once" in result["text"]
    assert "same request_id" in result["text"]


@pytest.mark.parametrize("trigger", ["version_conflict", "temporary_failure"])
@pytest.mark.parametrize("json_text", [False, True])
def test_public_document_search_scores_preserve_exact_pairs_and_normal_interfaces(
    trigger, json_text, tmp_path,
):
    source = projection(trigger)
    document_pair = document_search_pair()
    document_observation = json.dumps(document_pair["observation"])
    source["pairs"].insert(1, document_pair)
    expected_projection_hash = fingerprint(source)
    if json_text:
        for item in source["pairs"]:
            item["action"] = json.dumps(item["action"])
            item["observation"] = json.dumps(item["observation"])
    before = copy.deepcopy(source)
    frozen = bank(source)
    candidate, = frozen.candidates
    assert candidate.evidence[0].projection_sha256 == expected_projection_hash
    assert candidate.evidence[0].pair_indices == (
        (0, 2, 3) if trigger == "version_conflict" else (0, 2)
    )
    assert source == before
    assert '"score"' not in json.dumps(frozen.to_dict())
    assert "SYNTHETIC_PUBLIC_DOCUMENT_TEXT" not in json.dumps(frozen.to_dict())
    path = tmp_path / "synthetic-document-bank.json"
    path.write_text(json.dumps(frozen.to_dict()), encoding="utf-8")
    assert load_bank(path.read_text()).to_dict() == frozen.to_dict()
    memory = RecoveryMemory.from_file(path, frozen.bank_sha256)
    assert memory.registration()["bank"] == frozen.to_dict()
    assert memory.retrieve(document_observation)["text"] is None
    assert memory.retrieve(query(trigger))["candidate_ids"] == [candidate.candidate_id]


@pytest.mark.parametrize("score", [0, 1, 1.25])
def test_document_search_hit_score_accepts_finite_json_numbers(score):
    source = projection()
    document_pair = document_search_pair()
    document_pair["observation"]["result"]["hits"][0]["score"] = score
    source["pairs"].append(document_pair)
    assert len(bank(source).candidates) == 1


@pytest.mark.parametrize("score", [True, "1.25", None, {}, [], math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("json_text", [False, True])
def test_document_search_hit_score_rejects_nonnumeric_and_nonfinite_values(score, json_text):
    source = projection()
    document_pair = document_search_pair()
    document_pair["observation"]["result"]["hits"][0]["score"] = score
    if json_text:
        document_pair["observation"] = json.dumps(document_pair["observation"])
    source["pairs"].append(document_pair)
    with pytest.raises(ValueError):
        bank(source)


@pytest.mark.parametrize(("location", "key", "value"), [
    ("result", "hits", {"score": 1.25}),
    ("result", "context", []),
    ("result", "token_count", True),
    ("result", "character_count", -1),
    ("result", "token_counter_id", ""),
    ("result", "index_sha256", "unbound"),
    ("result", "confidence", 1.25),
    ("hit", "doc_id", None),
    ("hit", "source", {}),
    ("hit", "version", 1),
    ("hit", "quote", {"score": 1.25}),
    ("hit", "confidence", 1.25),
])
def test_document_search_score_requires_the_closed_public_result_shape(location, key, value):
    source = projection()
    document_pair = document_search_pair()
    result = document_pair["observation"]["result"]
    target = result if location == "result" else result["hits"][0]
    target[key] = value
    source["pairs"].append(document_pair)
    with pytest.raises(ValueError):
        bank(source)


@pytest.mark.parametrize(("location", "key"), [("result", "context"), ("hit", "version")])
def test_document_search_score_requires_all_public_result_fields(location, key):
    source = projection()
    document_pair = document_search_pair()
    result = document_pair["observation"]["result"]
    target = result if location == "result" else result["hits"][0]
    del target[key]
    source["pairs"].append(document_pair)
    with pytest.raises(ValueError):
        bank(source)


def test_public_document_search_without_scores_uses_the_shared_observation_contract():
    source = projection()
    source["pairs"].append(pair(action("document_search", query="ticket"), {
        "ok": True, "result": {"context": "SYNTHETIC_PUBLIC_DOCUMENT_TEXT"},
    }))
    assert len(bank(source).candidates) == 1


def test_allowed_document_search_cannot_skip_a_later_invalid_json_action():
    source = projection()
    source["pairs"].append(document_search_pair())
    source["pairs"].append(pair(json.dumps(action()) + "\n" + json.dumps(action()), success(3)))
    with pytest.raises(json.JSONDecodeError):
        bank(source)


@pytest.mark.parametrize("location", ["arguments", "other_tool", "result", "envelope", "error"])
def test_document_search_score_is_rejected_outside_the_successful_hit_field(location):
    source = projection()
    document_pair = document_search_pair()
    if location == "arguments":
        document_pair["action"]["arguments"]["score"] = 1.25
    elif location == "other_tool":
        document_pair["action"] = action("ticket_get", ticket_id="T-synthetic")
    elif location == "result":
        document_pair["observation"]["result"]["score"] = 1.25
    elif location == "envelope":
        document_pair["observation"]["score"] = 1.25
    else:
        document_pair["observation"] = {
            "ok": False, "error": {
                "code": "temporary_failure", "details": document_pair["observation"]["result"],
            },
        }
    source["pairs"].append(document_pair)
    with pytest.raises(ValueError):
        bank(source)


@pytest.mark.parametrize("key", ["verifier", "evaluation", "assertions", "goal"])
@pytest.mark.parametrize("location", ["arguments", "envelope", "result", "hit"])
def test_allowed_document_relevance_cannot_admit_private_fields(key, location):
    source = projection()
    document_pair = document_search_pair()
    targets = {
        "arguments": document_pair["action"]["arguments"],
        "envelope": document_pair["observation"],
        "result": document_pair["observation"]["result"],
        "hit": document_pair["observation"]["result"]["hits"][0],
    }
    targets[location][key] = "PRIVATE_SENTINEL"
    source["pairs"].append(document_pair)
    with pytest.raises(ValueError):
        bank(source)


def test_instance_contract_first_empty_success_and_ephemeral_last_observation():
    memory = RecoveryMemory(bank(projection(), projection("temporary_failure", receipt="replay-b")))
    assert memory.registration()["token_unit"] == "utf8_bytes"
    assert memory.registration()["token_counter_id"] == "utf8_bytes_v1"
    for observation in ("", json.dumps(success(1)), "Execution failed: temporary_failure",
                        json.dumps({"message": "version_conflict"})):
        result = memory.retrieve(observation)
        assert result["text"] is None and result["trigger"] is None
        assert result["candidate_ids"] == [] and result["returned_tokens"] == 0
        assert result["query_tokens"] == len(observation.encode("utf-8"))
        assert type(result["elapsed_seconds"]) is float
        assert math.isfinite(result["elapsed_seconds"]) and result["elapsed_seconds"] >= 0
    first = memory.retrieve(query("version_conflict"))
    assert first["text"] is not None
    after_success = memory.retrieve(json.dumps(success(3)))
    assert after_success["text"] is None and after_success["candidate_ids"] == []
    repeated = memory.retrieve(query("version_conflict"))
    assert {key: value for key, value in first.items() if key != "elapsed_seconds"} == {
        key: value for key, value in repeated.items() if key != "elapsed_seconds"
    }
    assert set(first) == {
        "text", "query_tokens", "returned_tokens", "elapsed_seconds", "candidate_ids", "trigger",
    }


def test_normal_episode_and_ordinary_step_projections_are_rejected():
    episode = Episode(
        Task("synthetic_1", "train-a", "train", "PRIVATE_INSTRUCTION"), "test-double", 1,
        [Step(json.dumps(action()), query("version_conflict"), raw_response="PRIVATE_RESPONSE")],
        False, "step_budget",
    )
    ordinary = {"scenario_id": "train-a", "source_role": "train_actor",
                "pairs": [{"action": json.dumps(action()), "observation": query("version_conflict")}],
                "success": True}
    for value in (episode, episode.to_dict(), ordinary, {"failure": [], "recovery": []}):
        with pytest.raises(ValueError, match="projection"):
            bank(value)
    source = projection()
    source["pairs"][0]["raw_response"] = "PRIVATE_RESPONSE"
    with pytest.raises(ValueError, match="pair"):
        bank(source)


@pytest.mark.parametrize("key", [
    "instruction", "goal", "evaluation", "verifier", "assertions", "task_solution",
    "test_feedback", "gold_answer", "raw_episode", "success", "evaluationInfo", "taskInstruction",
    "assertion_results", "assertions_state", "assertionResults",
    "_verifier_state", "score",
])
@pytest.mark.parametrize("location", ["arguments", "result", "details", "nested_list"])
def test_nested_leakage_is_rejected(key, location):
    source = projection()
    leaked = {key: "PRIVATE_SENTINEL"}
    if location == "arguments":
        source["pairs"][0]["action"]["arguments"]["patch"].update(leaked)
    elif location == "result":
        source["pairs"][1]["observation"]["result"].update(leaked)
    elif location == "details":
        source["pairs"][0]["observation"]["error"]["details"].update(leaked)
    else:
        source["pairs"][1]["observation"]["result"]["records"] = [leaked]
    with pytest.raises(ValueError, match="reserved"):
        bank(source)


@pytest.mark.parametrize("location", ["projection", "replay", "pair"])
def test_unknown_projection_fields_are_rejected(location):
    source = projection()
    target = {"projection": source, "replay": source["replay"], "pair": source["pairs"][0]}[location]
    target["goal"] = "PRIVATE_SENTINEL"
    with pytest.raises(ValueError, match="fields"):
        bank(source)


@pytest.mark.parametrize("role", ["train", "actor", "test_actor", "dev_actor", None])
def test_only_explicit_train_actor_role_is_admitted(role):
    source = projection()
    source["source_role"] = role
    with pytest.raises(ValueError, match="train_actor"):
        bank(source)


def test_train_membership_is_explicit_and_validated_before_reading_projections():
    source = projection(scenario="test-a")
    with pytest.raises(ValueError, match="train_actor"):
        bank(source)

    def never_read():
        raise AssertionError("invalid membership reached mining")
        yield

    with pytest.raises(ValueError, match="duplicate"):
        freeze_bank(never_read(), train_scenario_ids=["train-a", "train-a"])
    with pytest.raises(ValueError, match="scenario"):
        freeze_bank(never_read(), train_scenario_ids=["train-a", {}])
    with pytest.raises(ValueError, match="collection"):
        freeze_bank([], train_scenario_ids="train-a")


@pytest.mark.parametrize("value", [None, 1, True])
def test_freeze_rejects_noncollection_inputs(value):
    with pytest.raises(ValueError, match="collection"):
        freeze_bank(value, train_scenario_ids=["train-a"])
    with pytest.raises(ValueError, match="collection"):
        freeze_bank([], train_scenario_ids=value)


@pytest.mark.parametrize("field_name", ["fresh_environment", "observations_equal", "success"])
@pytest.mark.parametrize("value", [False, 0, 1, "true", None])
def test_replay_requires_literal_true_qualification_booleans(field_name, value):
    source = projection()
    source["replay"][field_name] = value
    with pytest.raises(ValueError, match="fresh replay"):
        bank(source)


@pytest.mark.parametrize("length", [0, True, 3, 4, "1"])
def test_replay_prefix_must_leave_a_recovery_suffix(length):
    source = projection()
    source["replay"]["replayed_steps"] = length
    with pytest.raises(ValueError, match="prefix"):
        bank(source)


def test_earlier_prefix_steps_are_retained_in_exact_evidence_positions():
    source = projection()
    source["pairs"].insert(0, pair(action("ticket_get", ticket_id="T-synthetic"), success(1)))
    source["replay"]["replayed_steps"] = 2
    candidate, = bank(source).candidates
    assert candidate.evidence[0].pair_indices == (1, 2, 3)
    assert candidate.evidence[0].replayed_steps == 2


@pytest.mark.parametrize("trigger", ["version_conflict", "temporary_failure"])
def test_public_actor_completion_in_the_suffix_is_allowed(trigger):
    source = projection(trigger)
    source["pairs"].append(pair(
        action("supervisor__complete_task"), {"ok": True, "result": {"status": "complete"}},
    ))
    assert len(bank(source).candidates) == 1


def test_receipt_identity_cannot_be_reused_for_a_different_projection():
    with pytest.raises(ValueError, match="receipt"):
        bank(projection(), projection("temporary_failure"))
    duplicate = projection()
    assert bank(duplicate, copy.deepcopy(duplicate)).to_dict() == bank(duplicate).to_dict()


def test_freeze_and_selection_are_deterministic_across_order_and_json_spelling():
    a = projection()
    b = projection("temporary_failure", scenario="train-b", receipt="replay-b")
    first = freeze_bank([a, b], train_scenario_ids=["train-b", "train-a"])
    second = freeze_bank([b, a], train_scenario_ids=["train-a", "train-b"])
    encoded = copy.deepcopy(a)
    for item in encoded["pairs"]:
        item["action"] = json.dumps(item["action"], sort_keys=True, indent=2)
        item["observation"] = json.dumps(item["observation"], sort_keys=True, indent=2)
    assert first.to_dict() == second.to_dict()
    assert bank(encoded).to_dict() == bank(a).to_dict()
    for trigger in ("version_conflict", "temporary_failure"):
        assert select_candidate(first, query(trigger)) == select_candidate(second, query(trigger))
    assert select_candidate(first, query("permission_denied"))["text"] is None


def test_public_values_never_enter_bank_registration_or_retrieved_text():
    frozen = bank(projection())
    registration = RecoveryMemory(frozen).registration()
    rendered = select_candidate(frozen, query("version_conflict"))["text"]
    combined = json.dumps(registration) + rendered
    for text in ("SYNTHETIC_PRIVATE_BUSINESS_TEXT", "SYNTHETIC_PUBLIC_ERROR_TEXT",
                 "T-synthetic", "request-source", "request-new", '"priority": "high"'):
        assert text not in combined
    assert "pair_sha256s" in rendered
    assert registration["bank_sha256"] == frozen.bank_sha256


def test_bank_and_registration_are_immutable_and_detached():
    source = projection()
    frozen = bank(source)
    before = frozen.to_dict()
    source["pairs"][0]["action"]["arguments"]["patch"]["priority"] = "urgent"
    assert frozen.to_dict() == before
    with pytest.raises(FrozenInstanceError):
        frozen.bank_sha256 = "changed"
    with pytest.raises(FrozenInstanceError):
        frozen.candidates[0].evidence[0].success = False
    memory = RecoveryMemory(frozen)
    registration = memory.registration()
    registration["bank"]["candidates"][0]["rule"] = "PRIVATE_SOLUTION"
    registration["retrieval"]["max_tokens"] = 0
    assert memory.registration()["bank"] == before
    assert memory.registration()["retrieval"]["max_tokens"] == 2048
    episode = Episode(Task("synthetic_1", "held-out", "test", "PRIVATE_INSTRUCTION"),
                      "test-double", 1, [], False, "step_budget",
                      experience_id=memory.bank_sha256)
    assert episode.to_dict()["experience_id"] == frozen.bank_sha256


def test_load_round_trip_and_pinned_file_loader(tmp_path):
    frozen = bank(projection())
    encoded = json.dumps(frozen.to_dict())
    assert load_bank(encoded).to_dict() == frozen.to_dict()
    assert load_bank(frozen.to_dict()).bank_sha256 == frozen.bank_sha256
    path = tmp_path / "synthetic-bank.json"
    path.write_text(encoded, encoding="utf-8")
    memory = RecoveryMemory.from_file(path, frozen.bank_sha256)
    assert memory.bank_sha256 == frozen.bank_sha256
    assert memory.retrieve(query("version_conflict"))["text"] is not None
    with pytest.raises(ValueError, match="expected_sha256"):
        RecoveryMemory.from_file(path, "0" * 64)
    with pytest.raises(ValueError, match="SHA-256"):
        RecoveryMemory.from_file(path, "unregistered")


@pytest.mark.parametrize("change", ["hash", "rule", "role", "qualification", "membership", "extra"])
def test_load_rejects_identity_procedure_and_provenance_tampering(change):
    value = bank(projection()).to_dict()
    if change == "hash":
        value["bank_sha256"] = "0" * 64
    elif change == "rule":
        value["candidates"][0]["rule"] = "PRIVATE_SOLUTION"
    elif change == "role":
        value["candidates"][0]["source_role"] = "test_actor"
    elif change == "qualification":
        value["candidates"][0]["evidence"][0]["observations_equal"] = False
    elif change == "membership":
        value["train_scenario_ids"] = ["test-a"]
    else:
        value["evaluation"] = {"gold": "PRIVATE_SENTINEL"}
    with pytest.raises(ValueError):
        load_bank(value)


def test_load_rejects_a_rehashed_free_form_candidate():
    value = bank(projection()).to_dict()
    value["candidates"][0]["rule"] = "PRIVATE_SOLUTION"
    body = {key: item for key, item in value.items() if key != "bank_sha256"}
    value["bank_sha256"] = fingerprint(body)
    with pytest.raises(ValueError, match="procedure"):
        load_bank(value)


@pytest.mark.parametrize("change", [
    "missing_read", "wrong_ticket_read", "wrong_version", "invalid_request",
    "long_request", "changed_patch", "failed_read", "failed_write", "wrong_write_receipt",
    "wrong_result_version", "boolean_version", "nonobject_ticket",
])
def test_version_candidate_requires_the_observed_reread_and_valid_conditional_write(change):
    source = projection()
    read, write = source["pairs"][1:]
    if change == "missing_read":
        source["pairs"].pop(1)
    elif change == "wrong_ticket_read":
        read["action"]["arguments"]["ticket_id"] = "different"
    elif change == "wrong_version":
        write["action"]["arguments"]["expected_version"] = 1
    elif change == "invalid_request":
        write["action"]["arguments"]["request_id"] = "../new"
    elif change == "long_request":
        write["action"]["arguments"]["request_id"] = "r" * 65
    elif change == "changed_patch":
        write["action"]["arguments"]["patch"]["priority"] = "urgent"
    elif change == "failed_read":
        read["observation"] = failure("temporary_failure")
    elif change == "failed_write":
        write["observation"] = failure("version_conflict")
    elif change == "wrong_write_receipt":
        write["observation"]["result"]["request_id"] = "different"
    elif change == "wrong_result_version":
        write["observation"]["result"]["ticket"]["version"] = 8
    elif change == "boolean_version":
        write["action"]["arguments"]["expected_version"] = True
    else:
        read["observation"]["result"]["ticket"] = []
    assert bank(source).candidates == ()


def test_version_conflict_accepts_full_length_id_and_a_newer_successful_reread():
    source = projection()
    new_id = "r" * 64
    source["pairs"][1]["observation"]["result"]["ticket"]["version"] = 4
    source["pairs"][2]["action"]["arguments"].update(expected_version=4, request_id=new_id)
    source["pairs"][2]["observation"] = success(5, request_id=new_id)
    assert len(bank(source).candidates) == 1


@pytest.mark.parametrize("operation", ["ticket_update", "ticket_readback"])
def test_version_conflict_rejects_an_id_bound_by_an_earlier_success(operation):
    source = projection()
    source["pairs"].insert(0, pair(
        action(operation, ticket_id="T-synthetic", request_id="request-new"),
        success(2, request_id="request-new"),
    ))
    source["replay"]["replayed_steps"] = 2
    assert bank(source).candidates == ()


@pytest.mark.parametrize("operation", ["ticket_update", "ticket_readback"])
def test_version_conflict_accepts_an_id_from_an_earlier_failed_operation(operation):
    source = projection()
    source["pairs"].insert(0, pair(
        action(operation, ticket_id="T-synthetic", request_id="request-new"),
        failure("version_conflict" if operation == "ticket_update" else "not_found"),
    ))
    source["replay"]["replayed_steps"] = 2
    assert len(bank(source).candidates) == 1


@pytest.fixture
def recovery_ticket_tools(tmp_path):
    database = tmp_path / "synthetic-recovery.sqlite"
    initialize_database(database, synthetic_data={
        "data_kind": "synthetic",
        "customers": [{"tenant_id": "demo", "customer_id": "C-synthetic", "name": "Synthetic"}],
        "tickets": [{
            "tenant_id": "demo", "ticket_id": "T-synthetic", "customer_id": "C-synthetic",
            "subject": "Synthetic", "description": "Synthetic",
            "status": "open", "priority": "normal",
        }],
    })
    return TicketTools(database, tenant_id="demo", permissions={"ticket:read", "ticket:write"})


@pytest.mark.parametrize("request_id", ["request-source", "request-new"])
def test_ticket_tools_version_conflict_recovery_accepts_the_uncommitted_id_or_a_new_id(
    recovery_ticket_tools, request_id,
):
    advance = action(request_id="advance", patch={"status": "in_progress"})
    failed = action()
    read = action("ticket_get", ticket_id="T-synthetic")
    advance_result = recovery_ticket_tools.dispatch(advance)
    failure_result = recovery_ticket_tools.dispatch(failed)
    readback = action("ticket_readback", ticket_id="T-synthetic", request_id="request-source")
    uncommitted = recovery_ticket_tools.dispatch(readback)
    assert advance_result["ok"] is True
    assert failure_result["error"]["code"] == "version_conflict"
    assert uncommitted["error"]["code"] == "not_found"
    read_result = recovery_ticket_tools.dispatch(read)
    retry = action(expected_version=read_result["result"]["ticket"]["version"],
                   request_id=request_id)
    retry_result = recovery_ticket_tools.dispatch(retry)
    assert retry_result["ok"] is True
    source = projection()
    source["pairs"] = [
        pair(advance, advance_result), pair(failed, failure_result),
        pair(readback, uncommitted),
        pair(read, read_result), pair(retry, retry_result),
    ]
    source["replay"]["replayed_steps"] = 2
    candidate, = bank(source).candidates
    assert candidate.evidence[0].pair_indices == (1, 3, 4)
    assert candidate.evidence[0].projection_sha256 == fingerprint(source)
    assert "uncommitted version_conflict" in candidate.to_dict()["rule"]


def test_ticket_tools_committed_request_id_conflict_cannot_supply_version_recovery(
    recovery_ticket_tools,
):
    advance = action(request_id="request-new", patch={"status": "in_progress"})
    failed = action()
    read = action("ticket_get", ticket_id="T-synthetic")
    advance_result = recovery_ticket_tools.dispatch(advance)
    failure_result = recovery_ticket_tools.dispatch(failed)
    read_result = recovery_ticket_tools.dispatch(read)
    retry = action(expected_version=read_result["result"]["ticket"]["version"])
    readback = action("ticket_readback", ticket_id="T-synthetic", request_id="request-new")
    committed_readback = recovery_ticket_tools.dispatch(readback)
    retry["arguments"]["request_id"] = committed_readback["result"]["request_id"]
    retry_result = recovery_ticket_tools.dispatch(retry)
    assert committed_readback["ok"] is True
    assert retry_result["error"]["code"] == "idempotency_conflict"
    source = projection()
    source["pairs"] = [
        pair(advance, advance_result), pair(failed, failure_result),
        pair(read, read_result), pair(readback, committed_readback), pair(retry, retry_result),
    ]
    source["replay"]["replayed_steps"] = 2
    assert bank(source).candidates == ()


@pytest.mark.parametrize("change", [
    "operation", "request_id", "expected_version", "patch", "ticket_id", "extra_argument",
    "failed_retry", "not_retryable",
])
def test_temporary_candidate_rejects_changed_or_unsuccessful_retries(change):
    source = projection("temporary_failure")
    retry = source["pairs"][1]
    if change == "operation":
        retry["action"] = action("ticket_get", ticket_id="T-synthetic")
    elif change == "request_id":
        retry["action"]["arguments"]["request_id"] = "request-new"
    elif change == "expected_version":
        retry["action"]["arguments"]["expected_version"] = 2
    elif change == "patch":
        retry["action"]["arguments"]["patch"]["priority"] = "urgent"
    elif change == "ticket_id":
        retry["action"]["arguments"]["ticket_id"] = "different"
    elif change == "extra_argument":
        retry["action"]["arguments"]["extra"] = True
    elif change == "failed_retry":
        retry["observation"] = failure("temporary_failure")
    else:
        source["pairs"][0]["observation"]["error"]["retryable"] = False
    assert bank(source).candidates == ()


@pytest.mark.parametrize("change", ["request", "ticket", "version", "invalid_patch"])
def test_temporary_write_success_requires_the_matching_public_receipt(change):
    source = projection("temporary_failure")
    result = source["pairs"][1]["observation"]["result"]
    if change == "request":
        result["request_id"] = "different"
    elif change == "ticket":
        result["ticket"]["ticket_id"] = "different"
    elif change == "version":
        result["ticket"]["version"] = 5
    else:
        for item in source["pairs"]:
            item["action"]["arguments"]["patch"] = {"priority": "unknown"}
    assert bank(source).candidates == ()


def test_explicit_nonretryable_temporary_query_abstains():
    frozen = bank(projection("temporary_failure"))
    error = failure("temporary_failure")
    error["error"]["retryable"] = False
    result = select_candidate(frozen, json.dumps(error))
    assert result["text"] is None and result["trigger"] is None


def test_temporary_candidate_accepts_intervening_read_and_json_key_order():
    source = projection("temporary_failure")
    source["pairs"].insert(1, pair(action("ticket_get", ticket_id="T-synthetic"), success(1)))
    source["pairs"][2]["action"] = json.dumps(source["pairs"][2]["action"], sort_keys=True)
    candidate, = bank(source).candidates
    assert candidate.evidence[0].pair_indices == (0, 2)


@pytest.mark.parametrize("intervening", ["ticket_update", "unknown_operation"])
def test_temporary_readback_cannot_credit_an_intervening_write_or_unknown_operation(intervening):
    source = projection("temporary_failure")
    readback = action("ticket_readback", ticket_id="T-synthetic", request_id="request-source")
    source["pairs"] = [
        pair(readback, failure("temporary_failure")),
        pair(action(intervening), success(2, request_id="request-source")),
        pair(copy.deepcopy(readback), {
            "ok": True, "result": {
                "request_id": "request-source",
                "ticket": {"ticket_id": "T-synthetic", "version": 2},
                "committed_ticket": {"ticket_id": "T-synthetic", "version": 2},
                "matches_committed_version": True,
            },
        }),
    ]
    assert bank(source).candidates == ()


def test_temporary_write_cannot_credit_a_previously_committed_cached_receipt():
    source = projection("temporary_failure")
    source["pairs"] = [
        pair(action(), success(2, request_id="request-source")),
        pair(action(request_id="overwrite", expected_version=2, patch={"priority": "low"}),
             success(3, request_id="overwrite")),
        pair(action(), failure("temporary_failure")),
        pair(action(), success(2, request_id="request-source")),
        pair(action(request_id="repair", expected_version=3), success(4, request_id="repair")),
    ]
    source["pairs"][1]["observation"]["result"]["ticket"]["priority"] = "low"
    source["replay"]["replayed_steps"] = 3
    assert bank(source).candidates == ()


def test_temporary_payload_equality_preserves_json_types_and_array_order():
    for changed_parameters in ([1.0, 2], [True, 2], [2, 1]):
        source = projection("temporary_failure")
        source["pairs"][0]["action"] = action("business_query", sql="SELECT ?", parameters=[1, 2])
        source["pairs"][1]["action"] = action(
            "business_query", sql="SELECT ?", parameters=changed_parameters,
        )
        assert bank(source).candidates == ()


@pytest.mark.parametrize("observation", [
    '{"ok":false,"error":{"code":"temporary_failure","code":"version_conflict"}}',
    '{"ok":false,"error":{"code":"version_conflict"},"verifier":{"gold":"PRIVATE"}}',
    '{"ok":true,"result":{"code":"version_conflict"}}',
    '{"ok":false,"error":{"code":"permission_denied"}}',
    '{"ok":false,"error":{"message":"version_conflict"}}',
    '{"ok":false,"error":{"code":"version_conflict","details":{"score":1}}}',
    '{"ok":false,"error":{"code":"version_conflict","details":{"x":NaN}}}',
])
def test_only_the_current_valid_public_error_can_trigger(observation):
    result = select_candidate(bank(projection()), observation)
    assert result["text"] is None and result["trigger"] is None
    assert result["candidate_ids"] == []


def test_complete_candidate_budget_uses_utf8_bytes_and_never_truncates_evidence():
    frozen = bank(projection())
    observation = query("version_conflict")
    full = select_candidate(frozen, observation)
    size = len(full["text"].encode("utf-8"))
    assert full["returned_tokens"] == size
    exact = select_candidate(frozen, observation, max_tokens=size, max_chars=len(full["text"]))
    assert exact == full
    for limits in ({"max_tokens": size - 1}, {"max_chars": len(full["text"]) - 1},
                   {"max_tokens": 0}):
        result = select_candidate(frozen, observation, **limits)
        assert result["text"] is None and result["returned_tokens"] == 0
        assert result["candidate_ids"] == [] and result["trigger"] == "version_conflict"
        assert result["query_tokens"] == full["query_tokens"]


def test_custom_tokenizer_counter_counts_query_and_complete_returned_text():
    frozen = bank(projection())

    def counter(text):
        return len(text.split())

    memory = RecoveryMemory(frozen, count_tokens=counter, token_counter_id="synthetic_words_v1")
    result = memory.retrieve(query("version_conflict"))
    assert result["query_tokens"] == counter(query("version_conflict"))
    assert result["returned_tokens"] == counter(result["text"])
    assert memory.registration()["token_unit"] == "tokens"
    assert memory.registration()["token_counter_id"] == "synthetic_words_v1"
    assert memory.registration()["retrieval"]["token_counter_id"] == "synthetic_words_v1"
    limited = RecoveryMemory(frozen, max_tokens=result["returned_tokens"] - 1,
                             count_tokens=counter, token_counter_id="synthetic_words_v1")
    assert limited.retrieve(query("version_conflict"))["text"] is None


@pytest.mark.parametrize("counter", [lambda text: True, lambda text: -1, lambda text: 1.0,
                                    lambda text: 1])
def test_invalid_token_counters_are_rejected(counter):
    with pytest.raises(ValueError, match="counter"):
        RecoveryMemory(bank(projection()), count_tokens=counter, token_counter_id="invalid_v1")


def test_custom_tokenizer_requires_distinct_identity_and_valid_output_counts():
    frozen = bank(projection())
    with pytest.raises(ValueError, match="revision"):
        RecoveryMemory(frozen, count_tokens=len)
    with pytest.raises(ValueError, match="own identity"):
        RecoveryMemory(frozen, count_tokens=len, token_counter_id="utf8_bytes_v1")
    with pytest.raises(ValueError, match="utf8"):
        RecoveryMemory(frozen, token_counter_id="pretend_tokenizer")

    def invalid_nonempty(text):
        return False if text else 0

    with pytest.raises(ValueError, match="counter"):
        select_candidate(frozen, query("version_conflict"), count_tokens=invalid_nonempty,
                         token_counter_id="invalid_v1")


@pytest.mark.parametrize("budgets", [{"max_tokens": -1}, {"max_tokens": True},
                                   {"max_chars": -1}, {"max_chars": 1.5}])
def test_invalid_retrieval_budgets_are_rejected(budgets):
    with pytest.raises(ValueError, match="budget"):
        RecoveryMemory(bank(projection()), **budgets)


@pytest.mark.parametrize("payload", [
    '{"name":"ticket_update","arguments":{"request_id":"a","request_id":"b"}}',
    '{"name":"ticket_update","arguments":{"expected_version":NaN}}',
    'print("host Python")',
])
def test_projection_requires_strict_json_actions(payload):
    source = projection()
    source["pairs"][0]["action"] = payload
    with pytest.raises(ValueError):
        bank(source)


def test_projection_limits_and_empty_bank():
    source = projection()
    source["pairs"][1]["observation"]["result"]["description"] = "x" * 65536
    with pytest.raises(ValueError, match="byte limit"):
        bank(source)
    with pytest.raises(ValueError, match="projection limit"):
        bank(*[projection()] * 129)
    empty = freeze_bank([], train_scenario_ids=[])
    assert load_bank(empty.to_dict()).bank_sha256 == empty.bank_sha256
    result = RecoveryMemory(empty).retrieve(query("version_conflict"))
    assert result["text"] is None and result["trigger"] == "version_conflict"
