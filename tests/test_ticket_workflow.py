"""CPU regressions for synthetic workflow lifecycle, boundaries and accounting."""

import copy
import hashlib
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from dataclasses import FrozenInstanceError, asdict, replace
from pathlib import Path

import pytest

from scripts.export_career_sft import _validate_ticket_cost
from wll import ticket_workflow
from wll.benchmark import build_plan, report_benchmark, run_benchmark
from wll.prompts import initial_messages
from wll.protocol import Task, fingerprint
from wll.runner import ReplayMismatch, run_episode
from wll.ticket_tools import MAX_ACTION_BYTES, initialize_database, tool_schemas
from wll.ticket_workflow import (
    CALIBRATION_SEEDS,
    CALIBRATION_TASK_IDS,
    DOCUMENT_DATE,
    DOCUMENT_INDEX_SHA256,
    ENVIRONMENT_ID,
    PERMISSIONS,
    PRODUCT_CONTEXT,
    TENANT_ID,
    TicketDemoModel,
    TicketEnvironment,
    TicketEnvironmentError,
    TicketEnvironmentScoringError,
    TicketEnvironmentTransportError,
    calibration_registration,
    calibration_tasks,
    environment_id,
    run_ticket_demo,
    synthetic_data,
    workflow_tool_schemas,
)

WORKSPACE = Path(__file__).resolve().parents[1]


@pytest.fixture
def worlds(tmp_path):
    created = []

    def fresh(task=CALIBRATION_TASK_IDS[0], **configuration):
        world = TicketEnvironment(task, work_dir=tmp_path, **configuration)
        created.append(world)
        return world

    yield fresh
    for world in created:
        world.close()


def call(world, name, **arguments):
    return json.loads(world.execute({"name": name, "arguments": arguments}))


def update(world, **overrides):
    arguments = {
        "ticket_id": "T-101", "request_id": "write-1", "expected_version": 1,
        "patch": {"assignee": "specialist.webhooks", "status": "in_progress"},
    }
    arguments.update(overrides)
    return call(world, "ticket_update", **arguments)


def verified_update(world):
    committed = update(world)
    assert committed["ok"]
    readback = call(world, "ticket_readback", ticket_id="T-101", request_id="write-1")
    assert readback["result"]["matches_committed_version"] is True
    return committed


def ledger_rows(world):
    with sqlite3.connect(world._database) as connection:
        return connection.execute(
            "SELECT request_id FROM write_requests ORDER BY request_id"
        ).fetchall()


def test_frozen_roster_has_four_business_scenarios_with_two_train_variations():
    tasks = calibration_tasks()
    assert tuple(task.task_id for task in tasks) == CALIBRATION_TASK_IDS == (
        "ticketdesk-routing_1", "ticketdesk-routing_2",
        "ticketdesk-priority_1", "ticketdesk-priority_2",
        "ticketdesk-resolution_1", "ticketdesk-resolution_2",
        "ticketdesk-correction_1", "ticketdesk-correction_2",
    )
    assert Counter(task.scenario_id for task in tasks) == {
        "ticketdesk-routing": 2, "ticketdesk-priority": 2,
        "ticketdesk-resolution": 2, "ticketdesk-correction": 2,
    }
    assert all(type(task) is Task and task.split == "train" for task in tasks)
    assert all(task.scenario_id == task.task_id.rsplit("_", 1)[0] for task in tasks)
    assert tasks == calibration_tasks() and tasks is not calibration_tasks()
    with pytest.raises(FrozenInstanceError):
        tasks[0].instruction = "changed"
    assert CALIBRATION_SEEDS == (17,)


def test_time_budget_identity_matches_python_and_cli_numeric_inputs():
    integer_budgets = calibration_registration(
        request_timeout=2, wall_seconds=60, setup_seconds=5,
        cleanup_seconds=2, validation_seconds=2,
    )
    float_budgets = calibration_registration(
        request_timeout=2.0, wall_seconds=60.0, setup_seconds=5.0,
        cleanup_seconds=2.0, validation_seconds=2.0,
    )
    assert integer_budgets == float_budgets
    assert type(integer_budgets["budgets"]["max_actions"]) is int
    assert type(integer_budgets["budgets"]["wall_seconds"]) is float


def test_task_supervisor_supplies_public_schemas_to_the_normal_prompt():
    task = calibration_tasks()[0]
    public = json.loads(task.supervisor)
    expected = [
        {name: definition[name] for name in ("name", "description", "inputSchema")}
        for definition in workflow_tool_schemas()
    ]
    assert public["tools"] == expected
    assert public["responseSchema"] == tool_schemas()[0]["outputSchema"]
    assert public["tenant_id"] == TENANT_ID
    assert public["permissions"] == sorted(PERMISSIONS)
    assert public["document_date"] == DOCUMENT_DATE.isoformat()
    assert public["document_index_sha256"] == DOCUMENT_INDEX_SHA256
    assert [schema["name"] for schema in public["tools"]] == [
        "ticket_get", "business_query", "ticket_update", "ticket_readback", "document_search", "finish",
    ]
    assert set(public["tools"][-2]["inputSchema"]["properties"]) == {"query"}
    messages = initial_messages(task, "ticket-json-v1")
    assert len(messages) == 2 and task.supervisor in messages[1]["content"]
    assert task.instruction in messages[1]["content"]
    assert "T-101" not in task.supervisor and "specialist.webhooks" not in task.supervisor
    assert set(asdict(task)) == {"task_id", "scenario_id", "split", "instruction", "supervisor"}


def test_schema_metadata_and_synthetic_records_are_detached(worlds):
    world = worlds()
    metadata = world.public_metadata
    assert metadata["tools"] == workflow_tool_schemas()
    metadata["tools"][0]["inputSchema"]["properties"].clear()
    metadata["permissions"].clear()
    assert world.public_metadata["tools"] == workflow_tool_schemas()
    assert world.public_metadata["permissions"] == sorted(PERMISSIONS)
    data = synthetic_data()
    assert set(data) == {"data_kind", "customers", "tickets"}
    assert data["data_kind"] == "synthetic"
    assert all(set(row) == {"tenant_id", "customer_id", "name"} for row in data["customers"])
    assert all(set(row) == {
        "tenant_id", "ticket_id", "customer_id", "subject", "description", "status", "priority", "assignee",
    } for row in data["tickets"])
    data["tickets"][0]["description"] = "changed"
    assert synthetic_data()["tickets"][0]["description"] == "Synthetic support intake record."


def test_registration_binds_source_corpus_roster_scope_fixtures_and_budgets(worlds):
    registration = calibration_registration()
    assert registration["environment_id"] == environment_id()
    binding = {key: value for key, value in registration.items() if key != "environment_id"}
    assert registration["environment_id"] == f"{ENVIRONMENT_ID}-{fingerprint(binding)}"
    assert registration["split"] == "train"
    assert registration["task_ids"] == list(CALIBRATION_TASK_IDS)
    assert registration["seeds"] == list(CALIBRATION_SEEDS)
    assert len(registration["scenario_ids"]) == 4
    assert registration["document_index"] == ticket_workflow._DOCUMENT_INDEX.registration()
    assert registration["synthetic_data_sha256"] == fingerprint(synthetic_data())
    assert set(registration["source_sha256"]) == {
        "ticket_workflow.py", "ticket_tools.py", "document_retrieval.py", "protocol.py",
    }
    assert registration["source_sha256"] == {
        name: hashlib.sha256((WORKSPACE / "wll" / name).read_bytes()).hexdigest()
        for name in registration["source_sha256"]
    }
    assert registration["fixtures"]["ticketdesk-routing_2"] == "version_conflict_once"
    assert registration["fixtures"]["ticketdesk-resolution_2"] == "temporary_update_once"
    assert environment_id(max_actions=23) != environment_id()
    assert environment_id(validation_seconds=1) != environment_id()
    assert environment_id(fixture="none") != environment_id()
    registration["budgets"]["max_actions"] = 99
    registration["document_index"]["documents"].clear()
    assert calibration_registration()["budgets"]["max_actions"] == 24
    assert len(calibration_registration()["document_index"]["documents"]) == 3
    world = worlds(max_actions=23)
    assert world.environment_id == environment_id(max_actions=23)
    assert world.public_metadata["environment_id"] == world.cost_summary["environment_id"]


@pytest.mark.parametrize("changes", [
    {"split": "test_normal"}, {"scenario_id": "other-scenario"},
    {"instruction": "private changed instruction"}, {"supervisor": "private changed metadata"},
])
def test_changed_task_metadata_fails_before_creating_a_world(tmp_path, changes):
    task = replace(calibration_tasks()[0], **changes)
    with pytest.raises(ValueError, match="frozen train"):
        TicketEnvironment(task, work_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("changes", [
    {"max_actions": 0}, {"max_actions": True}, {"max_actions": 1001},
    {"max_requests": 0}, {"max_requests": False}, {"max_requests": 1.5},
    {"request_timeout": 0}, {"request_timeout": float("nan")},
    {"wall_seconds": float("inf")}, {"setup_seconds": -1},
    {"cleanup_seconds": True}, {"validation_seconds": 31},
    {"fixture": "private evaluator fixture"}, {"fixture": []},
])
def test_invalid_trusted_configuration_fails_before_setup(tmp_path, changes):
    with pytest.raises(ValueError, match="budgets or fixture"):
        TicketEnvironment(CALIBRATION_TASK_IDS[0], work_dir=tmp_path, **changes)
    with pytest.raises(ValueError, match="budgets or fixture"):
        calibration_registration(**changes)
    assert list(tmp_path.iterdir()) == []


def test_unknown_or_held_out_task_ids_are_rejected(tmp_path):
    for task in ("unseen_1", Task("unseen_1", "unseen", "test_normal", "unseen instruction")):
        with pytest.raises(ValueError, match="Unknown train"):
            TicketEnvironment(task, work_dir=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_subprocess_has_fixed_scope_and_receives_no_instruction_or_scoring_target(
    worlds, monkeypatch,
):
    envelopes = []
    request = ticket_workflow._TicketProcess.request

    def record(self, envelope, **kwargs):
        envelopes.append(copy.deepcopy(envelope))
        return request(self, envelope, **kwargs)

    monkeypatch.setattr(ticket_workflow._TicketProcess, "request", record)
    world = worlds()
    assert world._worker.process.pid != os.getpid()
    assert world._worker.process.args[1:5] == ["-I", "-S", "-B", "-u"]
    assert world._directory.stat().st_mode & 0o777 == 0o700
    assert world._database.stat().st_mode & 0o777 == 0o600
    assert envelopes == [{
        "op": "initialize", "configuration": {
            "fixture": "none", "max_requests": 24, "wall_seconds": 60, "cleanup_seconds": 2,
        },
    }]
    assert world.task.task_id not in json.dumps(envelopes)
    assert world.task.instruction not in json.dumps(envelopes)
    result = call(world, "ticket_get", ticket_id="T-other-only")
    assert result["error"]["code"] == "not_found"
    query = call(world, "business_query", sql="SELECT subject FROM tickets ORDER BY ticket_id", parameters=[])
    assert query["result"]["row_count"] == 18
    assert "Synthetic other-tenant" not in json.dumps(query)
    for table in ("metadata", "write_requests", "sqlite_master"):
        assert call(world, "business_query", sql=f"SELECT * FROM {table}", parameters=[])["ok"] is False
    assert world._worker_cost["tool_errors"] == 4


def test_document_search_uses_exact_frozen_bm25_contract(worlds):
    world = worlds()
    result = call(world, "document_search", query="分页查询")["result"]
    expected = ticket_workflow._DOCUMENT_INDEX.search(
        "分页查询", context=PRODUCT_CONTEXT, as_of=DOCUMENT_DATE,
    )
    assert result["context"] == expected.context
    assert result["index_sha256"] == DOCUMENT_INDEX_SHA256
    assert result["hits"][0]["doc_id"] == "ticketdesk-pagination"
    assert result["token_count"] <= 2048 and result["character_count"] <= 4096
    assert all(hit["source"].startswith("synthetic://ticketdesk/product-reference/") for hit in result["hits"])
    assert not any(task.task_id in result["context"] for task in calibration_tasks())
    assert call(world, "document_search", query="unmentionedterm")["result"]["hits"] == []
    assert world.cost_summary["tool_counts"]["document_searches"] == 2


@pytest.mark.parametrize("arguments", [
    {}, {"query": ""}, {"query": " "}, {"query": 1}, {"query": "\ud800"},
    {"query": "x" * 4097}, {"query": "pagination", "tenant_id": "synthetic-other"},
    {"query": "pagination", "context": {"product": "other"}},
    {"query": "pagination", "as_of": "2020-01-01"},
    {"query": "pagination", "top_k": 100}, {"query": "pagination", "goal": "private goal"},
])
def test_document_search_rejects_invalid_queries_and_scope_overrides(worlds, arguments):
    world = worlds()
    result = json.loads(world.execute({"name": "document_search", "arguments": arguments}))
    assert result["ok"] is False and result["error"]["code"] == "invalid_arguments"
    assert result["error"]["retryable"] is False


@pytest.mark.parametrize("action", [
    "print('model Python')", "import os", "```python\nprint(1)\n```", "",
    '{"name":"finish","name":"ticket_get","arguments":{}}',
    '{"name":"ticket_get","arguments":{"ticket_id":NaN}}',
    {"name": "ticket_get", "arguments": {"ticket_id": "T-101", "tenant_id": "synthetic-other"}},
    {"name": "ticket_get", "arguments": {"ticket_id": "T-101", "permissions": ["admin"]}},
    {"name": "evaluate", "arguments": {}}, {"name": "metadata", "arguments": {}},
    {"name": [], "arguments": {}}, {"name": "finish", "arguments": {"score": True}},
    {"name": "finish", "arguments": {"status": "unexpected"}},
    {"name": "ticket_get", "arguments": {}, "goal": "private goal"},
    "x" * (MAX_ACTION_BYTES + 1),
])
def test_only_strict_json_public_actions_reach_the_subprocess(worlds, action):
    world = worlds()
    result = json.loads(world.execute(action))
    assert result["ok"] is False
    assert result["error"]["code"] == "invalid_arguments"
    assert world.cost_summary["dispatch_requests"] == 0
    assert world.cost_summary["actions_received"] == world.cost_summary["actions_rejected_locally"] == 1


def test_model_python_is_never_executed_and_text_fields_are_literal_data(worlds, tmp_path):
    world = worlds()
    marker = tmp_path / "model-created-file"
    program = f"__import__('pathlib').Path({str(marker)!r}).write_text('model output')"
    assert json.loads(world.execute(program))["ok"] is False
    assert update(world, patch={"description": program})["result"]["ticket"]["description"] == program
    assert call(world, "ticket_get", ticket_id="T-101")["result"]["ticket"]["description"] == program
    assert not marker.exists()
    world.close()
    assert not marker.exists()


def test_finish_closes_and_reaps_execution_before_independent_scoring(worlds, monkeypatch):
    world = worlds()
    verified_update(world)
    validator = ticket_workflow._validate_database
    validations = []

    def validate(database, case, readbacks, **configuration):
        assert world.closed
        assert world._worker.process.poll() == 0
        assert world._worker.process.stdin.closed and world._worker.process.stdout.closed
        validations.append(database)
        return validator(database, case, readbacks, **configuration)

    monkeypatch.setattr(ticket_workflow, "_validate_database", validate)
    result = call(world, "finish")
    assert result == {"ok": True, "result": {"accepted": True, "status": "success"}}
    assert world.completed() and world.closed and not validations
    assert world.cost_summary["validation_calls"] == 0
    with pytest.raises(TicketEnvironmentError, match="closed"):
        call(world, "ticket_get", ticket_id="T-101")
    assert world.evaluate() is True and world.evaluate() is True
    assert len(validations) == world.cost_summary["validation_calls"] == 1
    assert world.cost_summary["execution_close_calls"] == 1
    assert world.cost_summary["validation_status"] == "scored"


def test_evaluate_closes_an_incomplete_episode_and_validates_only_once(worlds):
    world = worlds()
    verified_update(world)
    assert world.evaluate() is False
    assert world.closed and not world.completed()
    requests = world.cost_summary["rpc_requests"]
    assert world.evaluate() is False
    assert world.cost_summary["validation_calls"] == 1
    assert world.cost_summary["rpc_requests"] == requests
    assert world.cost_summary["terminal_reason"] == "incomplete"


@pytest.mark.parametrize("mode", ["premature", "missing_readback", "explicit_fail"])
def test_completion_acceptance_cannot_replace_the_requested_workflow(worlds, mode):
    world = worlds()
    if mode == "missing_readback":
        assert update(world)["ok"]
    if mode == "explicit_fail":
        verified_update(world)
    result = call(world, "finish", **({"status": "fail"} if mode == "explicit_fail" else {}))
    assert result["ok"] is True and world.completed() and world.closed
    assert world.evaluate() is False
    assert world.cost_summary["outcome_unknown"] is False
    assert world.cost_summary["validation_calls"] == 1


def test_scoring_reads_the_database_independently_of_successful_tool_observations(worlds):
    world = worlds()
    verified_update(world)
    call(world, "finish")
    with sqlite3.connect(world._database) as connection:
        connection.execute(
            "UPDATE tickets SET assignee = ? WHERE tenant_id = ? AND ticket_id = ?",
            ("different.specialist", TENANT_ID, "T-101"),
        )
    assert world.evaluate() is False
    assert world.cost_summary["validation_status"] == "scored"


def test_scoring_detects_unrequested_mutations_and_requires_current_readback(worlds):
    changed = worlds()
    verified_update(changed)
    assert update(changed, ticket_id="T-103", request_id="other-write")["ok"]
    call(changed, "finish")
    assert changed.evaluate() is False
    stale = worlds()
    verified_update(stale)
    assert update(stale, request_id="later-write", expected_version=2)["ok"]
    call(stale, "finish")
    assert stale.evaluate() is False


def test_close_removes_only_owned_temporary_files_and_is_idempotent(worlds, tmp_path):
    unrelated = tmp_path / "unrelated"
    unrelated.write_text("keep", encoding="utf-8")
    world = worlds()
    directory = world._directory
    world.close()
    world.close()
    assert world.closed and world._worker.process.poll() == 0
    assert not directory.exists() and unrelated.read_text(encoding="utf-8") == "keep"
    assert world.cost_summary["cleanup_verified"] is True
    assert world.cost_summary["execution_close_calls"] == world.cost_summary["cleanup_calls"] == 1
    with pytest.raises(TicketEnvironmentScoringError):
        world.evaluate()
    assert world.cost_summary["validation_calls"] == 0


def test_transport_death_is_unknown_infrastructure_and_cannot_be_scored(worlds):
    world = worlds()
    os.kill(world._worker.process.pid, signal.SIGKILL)
    world._worker.process.wait(timeout=2)
    with pytest.raises(TicketEnvironmentTransportError, match="transport failed"):
        call(world, "ticket_get", ticket_id="T-101")
    assert world.closed and world.cost_summary["worker_exit_code"] == -signal.SIGKILL
    assert world.cost_summary["outcome_unknown"] is True
    assert world.cost_summary["worker_cost_complete"] is False
    assert world.cost_summary["dispatch_requests"] == 1
    assert world.cost_summary["tool_calls"] == 1
    assert world.cost_summary["tool_counts"]["dispatch_requests"] == 0
    assert world.cost_summary["dispatch_responses"] == 0
    assert world.cost_summary["transport_errors"] == 1
    with pytest.raises(TicketEnvironmentScoringError):
        world.evaluate()
    assert world.cost_summary["validation_calls"] == 0


def test_request_timeout_aborts_a_stopped_worker_and_counts_the_failed_dispatch(worlds):
    world = worlds(request_timeout=0.05, cleanup_seconds=0.1)
    os.kill(world._worker.process.pid, signal.SIGSTOP)
    started = time.monotonic()
    with pytest.raises(TicketEnvironmentTransportError):
        call(world, "ticket_get", ticket_id="T-101")
    assert time.monotonic() - started < 2
    assert world.closed and world._worker.process.poll() is not None
    assert world.cost_summary["dispatch_requests"] == 1
    assert world.cost_summary["dispatch_responses"] == 0
    assert world.cost_summary["worker_cost_complete"] is False


def test_failed_graceful_completion_never_scores_and_still_removes_temporary_data(tmp_path):
    world = TicketEnvironment(CALIBRATION_TASK_IDS[0], work_dir=tmp_path, cleanup_seconds=0.1)
    directory = world._directory
    os.kill(world._worker.process.pid, signal.SIGSTOP)
    with pytest.raises(TicketEnvironmentTransportError, match="cleanup failed"):
        call(world, "finish")
    assert world.closed and world._worker.process.poll() is not None
    with pytest.raises(TicketEnvironmentScoringError):
        world.evaluate()
    assert world.cost_summary["validation_calls"] == 0 and world.cost_summary["outcome_unknown"]
    with pytest.raises(TicketEnvironmentTransportError):
        world.close()
    assert not directory.exists() and world.cost_summary["cleanup_verified"]
    with pytest.raises(TicketEnvironmentTransportError):
        world.close()
    assert world.cost_summary["execution_close_calls"] == world.cost_summary["cleanup_calls"] == 1


def test_validation_failure_is_private_cached_and_accounted_after_execution_closes(worlds, monkeypatch):
    world = worlds()
    verified_update(world)
    call(world, "finish")

    def failed(*args, **kwargs):
        assert world.closed and world._worker.process.poll() == 0
        raise TimeoutError("private-scorer-path evaluator-goal-sentinel")

    monkeypatch.setattr(ticket_workflow, "_validate_database", failed)
    for _ in range(2):
        with pytest.raises(TicketEnvironmentScoringError) as error:
            world.evaluate()
        assert str(error.value) == "Independent ticket validation failed."
    assert world.cost_summary["validation_calls"] == 1
    assert world.cost_summary["validation_status"] == "unknown"
    assert world.cost_summary["outcome_unknown"] is True
    assert "evaluator-goal-sentinel" not in json.dumps(world.cost_summary)


# This fixed CPU program exercises malformed transport frames. Its source is
# authored test code and its responses carry no experimental model evidence.
_BAD_WORKER = """
import json
import sys

mode = sys.argv[1]
cost = dict.fromkeys((
    "dispatch_requests", "tool_errors", "document_searches", "business_queries",
    "write_attempts", "committed_writes", "idempotent_retries", "fixture_events",
), 0)
for line in sys.stdin:
    request = json.loads(line)
    reply = {"ok": True, "result": {}}
    if request["op"] == "initialize":
        if mode == "setup_error":
            reply = {"ok": False, "error": {
                "code": "storage_error", "message": "private-worker-sentinel",
                "retryable": False, "details": {},
            }}
        print(json.dumps({"id": request["id"], "reply": reply, "cost": cost}), flush=True)
        continue
    if request["op"] == "close":
        print(json.dumps({"id": request["id"], "reply": reply, "cost": cost}), flush=True)
        break
    cost["dispatch_requests"] += 1
    frame = {"id": request["id"], "reply": reply, "cost": cost}
    if mode == "wrong_id":
        frame["id"] += 1
    elif mode == "bad_cost":
        cost["dispatch_requests"] = True
    elif mode == "bad_error":
        frame["reply"] = {"ok": False, "error": {
            "code": "storage_error", "message": "private-worker-sentinel",
            "retryable": "yes", "details": {},
        }}
    elif mode == "nonfinite":
        frame["reply"]["result"] = {"number": float("inf")}
    elif mode == "oversized":
        print("x" * 262145, flush=True)
        continue
    elif mode == "truncated":
        sys.stdout.write('{"private-worker-sentinel":')
        sys.stdout.flush()
        break
    text = json.dumps(frame)
    if mode == "duplicate":
        text = text.replace('"id":', '"id": 2, "id":', 1)
    print(text, flush=True)
"""


@pytest.mark.parametrize("mode", [
    "wrong_id", "bad_cost", "bad_error", "nonfinite", "oversized", "truncated", "duplicate",
])
def test_malformed_worker_responses_fail_closed_and_preserve_unknown_cost(
    worlds, monkeypatch, mode,
):
    popen = subprocess.Popen

    def launch(arguments, **configuration):
        return popen([sys.executable, "-I", "-S", "-u", "-c", _BAD_WORKER, mode], **configuration)

    monkeypatch.setattr(ticket_workflow.subprocess, "Popen", launch)
    world = worlds()
    with pytest.raises(TicketEnvironmentTransportError) as error:
        call(world, "ticket_get", ticket_id="T-101")
    assert "private-worker-sentinel" not in str(error.value)
    assert world.closed and world.cost_summary["outcome_unknown"]
    assert world.cost_summary["worker_cost_complete"] is False
    assert world.cost_summary["dispatch_requests"] == 1
    assert world.cost_summary["dispatch_responses"] == 0
    with pytest.raises(TicketEnvironmentScoringError):
        world.evaluate()
    assert world.cost_summary["validation_calls"] == 0


def test_setup_error_cleans_up_before_the_constructor_raises(tmp_path, monkeypatch):
    popen = subprocess.Popen
    processes = []

    def launch(arguments, **configuration):
        process = popen(
            [sys.executable, "-I", "-S", "-u", "-c", _BAD_WORKER, "setup_error"], **configuration,
        )
        processes.append(process)
        return process

    monkeypatch.setattr(ticket_workflow.subprocess, "Popen", launch)
    with pytest.raises(TicketEnvironmentTransportError, match="setup failed"):
        TicketEnvironment(CALIBRATION_TASK_IDS[0], work_dir=tmp_path)
    assert len(processes) == 1 and processes[0].poll() is not None
    assert list(tmp_path.iterdir()) == []


def test_pipe_configuration_failure_reaps_the_partially_constructed_worker(tmp_path, monkeypatch):
    popen = subprocess.Popen
    processes = []

    def launch(arguments, **configuration):
        process = popen(arguments, **configuration)
        processes.append(process)
        return process

    def failed(*args, **kwargs):
        raise OSError("private-pipe-failure")

    monkeypatch.setattr(ticket_workflow.subprocess, "Popen", launch)
    monkeypatch.setattr(ticket_workflow.os, "set_blocking", failed)
    with pytest.raises(TicketEnvironmentTransportError, match="setup failed"):
        TicketEnvironment(CALIBRATION_TASK_IDS[0], work_dir=tmp_path)
    assert len(processes) == 1 and processes[0].poll() is not None
    assert processes[0].stdin.closed and processes[0].stdout.closed
    assert list(tmp_path.iterdir()) == []


def test_temporary_cleanup_failure_is_counted_and_can_be_retried(worlds, monkeypatch):
    world = worlds()
    cleanup = world._temporary.cleanup
    calls = []

    def fail_once():
        calls.append(True)
        if len(calls) == 1:
            raise PermissionError("private-cleanup-path")
        cleanup()

    monkeypatch.setattr(world._temporary, "cleanup", fail_once)
    with pytest.raises(TicketEnvironmentTransportError, match="temporary data cleanup failed"):
        world.close()
    assert world.closed and not world.cost_summary["cleanup_verified"]
    assert world.cost_summary["cleanup_calls"] == 1
    assert world.cost_summary["errors_by_code"] == {"cleanup_failure": 1}
    assert world.cost_summary["cleanup_seconds"] >= 0
    assert "private-cleanup-path" not in json.dumps(world.cost_summary)
    world.close()
    assert world.cost_summary["cleanup_verified"] and world.cost_summary["cleanup_calls"] == 2
    assert not world._directory.exists()


def test_invalid_actions_consume_the_action_budget_and_close_execution(worlds):
    world = worlds(max_actions=1)
    assert json.loads(world.execute("model Python"))["error"]["code"] == "invalid_arguments"
    assert call(world, "ticket_get", ticket_id="T-101")["error"]["code"] == "action_budget_exceeded"
    assert world.closed and not world.completed()
    assert world.cost_summary["actions_received"] == 2
    assert world.cost_summary["actions_rejected_locally"] == 2
    assert world.cost_summary["dispatch_requests"] == 0
    assert world.evaluate() is False and not world.cost_summary["outcome_unknown"]


def test_request_budget_counts_retrieval_and_errors_and_allows_completion_at_the_limit(worlds):
    stopped = worlds(max_requests=1)
    assert call(stopped, "document_search", query="pagination")["ok"]
    assert call(stopped, "ticket_get", ticket_id="T-101")["error"]["code"] == "request_budget_exceeded"
    assert stopped.closed and stopped.cost_summary["dispatch_requests"] == 1
    assert stopped.evaluate() is False
    complete = worlds(max_requests=2, max_actions=3)
    verified_update(complete)
    assert call(complete, "finish")["ok"] and complete.evaluate() is True
    assert complete.cost_summary["dispatch_requests"] == 2
    assert complete.cost_summary["rpc_requests"] == 4


def test_wall_budget_closes_execution_without_disguising_it_as_a_completion(worlds):
    world = worlds()
    world._deadline = time.monotonic() - 1
    assert not world.completed() and world.closed
    assert call(world, "ticket_get", ticket_id="T-101")["error"]["code"] == "time_budget_exceeded"
    assert world.cost_summary["dispatch_requests"] == 0
    assert world.evaluate() is False and not world.cost_summary["outcome_unknown"]


@pytest.mark.parametrize("configuration,reason,expected_calls", [
    ({"max_actions": 1}, "action_budget_exceeded", 2),
    ({"max_requests": 1}, "request_budget_exceeded", 2),
    ({"wall_seconds": 0.8}, "time_budget_exceeded", 1),
])
def test_rollout_stops_after_ticket_execution_budget_exhaustion(
    worlds, configuration, reason, expected_calls,
):
    world = worlds(**configuration)

    class Counting(TicketDemoModel):
        calls = 0
        calls_after_closure = 0

        def generate(self, messages, seed):
            self.calls += 1
            self.calls_after_closure += world.closed
            if reason == "time_budget_exceeded" and self.calls == 1:
                time.sleep(max(0, world._deadline - time.monotonic()) + 0.05)
            return {
                "text": json.dumps({"name": "ticket_get", "arguments": {"ticket_id": "T-101"}}),
                "prompt_tokens": 10, "completion_tokens": 1, "backend": self.backend,
            }

    model = Counting()
    episode = run_episode(
        world.task, lambda: world, model, max_steps=5, seed=17, prompt_version="ticket-json-v1",
    )
    assert model.calls == len(episode.steps) == expected_calls
    assert model.calls_after_closure == 0
    assert episode.success is False and episode.termination == reason
    assert world.termination_reason == reason
    assert world.closed and world.cost_summary["cleanup_verified"]
    assert world.cost_summary["outcome_unknown"] is False
    assert world.cost_summary["transport_errors"] == 0


@pytest.mark.parametrize("model_return,expected_exit", [
    (0.5 + 0.1 + 1.0, -signal.SIGALRM), (0.5 + 0.05, 0),
])
def test_wall_expiring_during_a_model_call_stays_a_known_time_budget_failure(
    worlds, model_return, expected_exit,
):
    world = worlds(wall_seconds=0.5, cleanup_seconds=0.1)

    class Spanning(TicketDemoModel):
        def generate(self, messages, seed):
            # One slow generation crosses the wall. Nothing is dispatched, so the
            # worker only ends by its own alarm, after wall + cleanup seconds.
            time.sleep(model_return)
            return {
                "text": json.dumps({"name": "ticket_get", "arguments": {"ticket_id": "T-101"}}),
                "prompt_tokens": 10, "completion_tokens": 1, "backend": self.backend,
            }

    episode = run_episode(
        world.task, lambda: world, Spanning(), max_steps=3, seed=17, prompt_version="ticket-json-v1",
    )
    assert episode.success is False and episode.termination == "time_budget_exceeded"
    cost = world.cost_summary
    assert cost["dispatch_requests"] == cost["transport_errors"] == 0
    assert cost["outcome_unknown"] is False and cost["worker_cost_complete"] is True
    assert world.closed and cost["cleanup_verified"]
    assert cost["worker_exit_code"] == expected_exit
    _validate_ticket_cost(cost, world.environment_id, complete=True)


def test_benchmark_stops_ticket_generation_but_keeps_known_failure_and_cleanup(tmp_path):
    task = calibration_tasks()[0]
    worlds = []

    class Reads(TicketDemoModel):
        calls = 0

        def generate(self, messages, seed):
            self.calls += 1
            return {
                "text": json.dumps({"name": "ticket_get", "arguments": {"ticket_id": "T-101"}}),
                "prompt_tokens": 10, "completion_tokens": 1, "backend": self.backend,
            }

    def fresh(task):
        world = TicketEnvironment(task, work_dir=tmp_path, max_requests=1)
        worlds.append(world)
        return world

    model = Reads()
    plan = build_plan(
        [task.task_id], model_id=model.model_id,
        environment_id=calibration_registration(max_requests=1)["environment_id"],
        expected_backend=model.backend, max_steps=5, max_tokens=model.max_tokens,
        temperature=model.temperature, request_timeout=model.timeout,
        prompt_version="ticket-json-v1", evidence_scope="synthetic_cpu",
    )
    output = tmp_path / "budget-run"
    report = run_benchmark(plan, fingerprint(plan), [task], model, fresh, output=output)
    assert report == report_benchmark(output)
    assert model.calls == report["cost"]["generation_calls"] == 2
    assert report["scheduled"] == report["completed"] == report["known_failures"] == 1
    assert report["successes"] == report["unknown_outcomes"] == report["infrastructure_errors"] == 0
    assert report["diagnostics"]["terminations"] == {"request_budget_exceeded": 1}
    assert all(world.closed and world.cost_summary["cleanup_verified"] for world in worlds)


def test_temporary_fixture_retry_is_idempotent_and_readback_survives_the_fault(worlds):
    world = worlds("ticketdesk-resolution_2")
    arguments = {
        "ticket_id": "T-302", "request_id": "resolution", "expected_version": 1,
        "patch": {"status": "resolved"},
    }
    failed = call(world, "ticket_update", **arguments)
    assert failed["error"]["code"] == "temporary_failure" and failed["error"]["retryable"] is True
    assert ledger_rows(world) == []
    assert call(world, "ticket_get", ticket_id="T-302")["result"]["ticket"]["version"] == 1
    committed = call(world, "ticket_update", **arguments)
    assert committed["result"]["ticket"]["version"] == 2
    assert call(world, "ticket_update", **arguments) == committed
    readback = call(world, "ticket_readback", ticket_id="T-302", request_id="resolution")
    assert readback["result"]["ticket"] == readback["result"]["committed_ticket"]
    assert ledger_rows(world) == [("resolution",)]
    call(world, "finish")
    assert world.evaluate() is True
    counts = world.cost_summary["tool_counts"]
    assert counts["write_attempts"] == 3 and counts["committed_writes"] == counts["idempotent_retries"] == 1
    assert counts["fixture_events"] == counts["tool_errors"] == 1


def test_version_conflict_does_not_bind_a_request_id_and_changed_retries_are_rejected(worlds):
    world = worlds("ticketdesk-routing_2")
    arguments = {
        "ticket_id": "T-102", "request_id": "route", "expected_version": 1,
        "patch": {"assignee": "specialist.identity", "status": "in_progress"},
    }
    failed = call(world, "ticket_update", **arguments)
    assert failed["error"]["code"] == "version_conflict"
    assert failed["error"]["details"] == {"current_version": 2}
    assert ledger_rows(world) == []
    current = call(world, "ticket_get", ticket_id="T-102")["result"]["ticket"]
    assert current["status"] == "open" and current["assignee"] is None
    arguments["expected_version"] = current["version"]
    committed = call(world, "ticket_update", **arguments)
    assert committed["result"]["ticket"]["version"] == 3
    assert call(world, "ticket_update", **arguments) == committed
    changed = {**arguments, "patch": {"status": "resolved"}}
    assert call(world, "ticket_update", **changed)["error"]["code"] == "idempotency_conflict"
    assert call(world, "ticket_readback", ticket_id="T-102", request_id="route")["result"]["matches_committed_version"]
    call(world, "finish")
    assert world.evaluate() is True and ledger_rows(world) == [("route",)]
    assert world.cost_summary["errors_by_code"] == {"version_conflict": 1, "idempotency_conflict": 1}


def test_invalid_write_arguments_do_not_consume_the_declared_fixture(worlds):
    world = worlds(fixture="temporary_update_once")
    assert update(world, expected_version=True)["error"]["code"] == "invalid_arguments"
    assert world.cost_summary["tool_counts"]["fixture_events"] == 0
    assert update(world)["error"]["code"] == "temporary_failure"
    assert world.cost_summary["tool_counts"]["fixture_events"] == 1
    assert update(world)["ok"] is True


def test_error_cost_summary_is_content_free_and_detached(worlds):
    world = worlds()
    call(world, "ticket_get", ticket_id="private-input-sentinel")
    json.loads(world.execute("private-model-code-sentinel"))
    verified_update(world)
    call(world, "finish")
    assert world.evaluate() is True
    world.close()
    summary = world.cost_summary
    assert "worker_cost" not in summary
    assert summary["tool_calls"] == summary["dispatch_requests"] == 3
    assert summary["errors_by_code"] == {"not_found": 1, "invalid_arguments": 1}
    assert summary["setup_requests"] == summary["execution_close_calls"] == summary["validation_calls"] == 1
    assert summary["cleanup_verified"] and summary["worker_cost_complete"]
    assert summary["request_bytes"] > 0 and summary["response_bytes"] > 0
    assert summary["execution_close_seconds"] >= 0 and summary["validation_seconds"] >= 0
    text = json.dumps(summary)
    for content in (
        "private-input-sentinel", "private-model-code-sentinel", "Synthetic Cedar Works",
        "Webhook delivery failures", "specialist.webhooks", world.task.task_id,
        str(world._directory), "quote", "success",
    ):
        assert content not in text
    summary["tool_counts"]["committed_writes"] = 99
    summary["errors_by_code"].clear()
    assert world.cost_summary["tool_counts"]["committed_writes"] == 1
    assert world.cost_summary["errors_by_code"]


@pytest.mark.parametrize("task", calibration_tasks(), ids=CALIBRATION_TASK_IDS)
def test_deterministic_demo_runs_each_task_through_the_normal_rollout(worlds, task):
    world = worlds(task)
    model = TicketDemoModel()
    episode = run_episode(
        task, lambda: world, model, max_steps=24, seed=17, prompt_version="ticket-json-v1",
    )
    assert episode.success and episode.termination == "completed"
    assert episode.branch == "first" and episode.replayed_steps == 0
    assert world.closed and world.cost_summary["cleanup_verified"]
    assert world.cost_summary["validation_calls"] == world.cost_summary["execution_close_calls"] == 1
    assert model.evidence_scope == episode.metadata["backend"]["kind"] == "synthetic_cpu"
    assert episode.metadata["backend"]["purpose"] == "harness_only"
    assert all(set(json.loads(step.action)) == {"name", "arguments"} for step in episode.steps)
    assert all(step.completion_tokens == len(step.raw_response.encode("utf-8")) for step in episode.steps)


def test_recovery_replays_a_fresh_process_including_the_same_conflict_observation(worlds):
    task = calibration_tasks()[1]
    model = TicketDemoModel()
    first_world = worlds(task)
    first = run_episode(
        task, lambda: first_world, model, max_steps=24, seed=17, prompt_version="ticket-json-v1",
    )
    prefix = first.steps[:5]
    assert json.loads(prefix[3].observation)["error"]["code"] == "version_conflict"
    recovery_world = worlds(task)
    recovery = run_episode(
        task, lambda: recovery_world, model, max_steps=24, seed=17,
        prefix=prefix, branch="recovery", prompt_version="ticket-json-v1",
    )
    assert first.success and recovery.success
    assert first_world._worker.process.pid != recovery_world._worker.process.pid
    assert first_world._directory != recovery_world._directory
    assert all(
        (new.action, new.observation) == (old.action, old.observation)
        for new, old in zip(recovery.steps, first.steps, strict=True)
    )
    assert recovery.branch == "recovery" and recovery.replayed_steps == 5
    assert recovery.generated_tokens == sum(step.completion_tokens for step in recovery.steps[5:])
    assert recovery_world.cost_summary["dispatch_requests"] == first_world.cost_summary["dispatch_requests"]
    assert recovery_world.cost_summary["tool_counts"]["fixture_events"] == 1


def test_prefix_observation_mismatch_closes_the_fresh_process_without_scoring(worlds):
    task = calibration_tasks()[0]
    model = TicketDemoModel()
    first = run_episode(
        task, lambda: worlds(task), model, max_steps=24, seed=17, prompt_version="ticket-json-v1",
    )
    prefix = copy.deepcopy(first.steps[:1])
    prefix[0].observation = "different observation"
    world = worlds(task)
    with pytest.raises(ReplayMismatch):
        run_episode(
            task, lambda: world, model, max_steps=24, seed=17,
            prefix=prefix, branch="recovery", prompt_version="ticket-json-v1",
        )
    assert world.closed and world.cost_summary["cleanup_verified"]
    assert world.cost_summary["validation_calls"] == 0
    assert world.cost_summary["dispatch_requests"] == 1


def test_generation_failure_closes_the_world_without_claiming_an_outcome(worlds):
    class Broken(TicketDemoModel):
        def generate(self, messages, seed):
            raise ConnectionError("private-generation-detail")

    world = worlds()
    with pytest.raises(ConnectionError):
        run_episode(
            world.task, lambda: world, Broken(), max_steps=24, seed=17, prompt_version="ticket-json-v1",
        )
    assert world.closed and world.cost_summary["cleanup_verified"]
    assert world.cost_summary["dispatch_requests"] == world.cost_summary["validation_calls"] == 0


def test_ticket_demo_uses_the_benchmark_factory_and_keeps_all_evidence_harness_only(tmp_path):
    output = tmp_path / "demo"
    report = run_ticket_demo(output)
    assert report == report_benchmark(output)
    assert report["evidence_scope"] == "synthetic_cpu"
    assert report["calibration_gate"]["status"] == "harness_only"
    assert report["scheduled"] == report["completed"] == report["first_attempts"] == report["successes"] == 8
    assert report["recovered_suffixes"] == report["unknown_outcomes"] == report["infrastructure_errors"] == 0
    assert report["cost"]["generation_calls"] == report["cost"]["generated_steps"] == 57
    assert report["cost"]["evaluation_calls"] == 8 and report["cost"]["token_cost_complete"]
    assert report["diagnostics"]["scenarios"] == 4
    assert report["diagnostics"]["error_steps"] == {"version_conflict": 1, "temporary_failure": 1}
    tasks = [Task(**row) for row in json.loads((output / "tasks.json").read_text(encoding="utf-8"))]
    assert tuple(tasks) == calibration_tasks()
    plan = json.loads((output / "plan.json").read_text(encoding="utf-8"))
    assert plan["environment_id"] == environment_id()
    assert plan["budget"]["prompt_version"] == "ticket-json-v1"
    assert plan["seeds"] == list(CALIBRATION_SEEDS)
    assert "Synthetic Cedar Works" not in json.dumps(report)
    assert "specialist.webhooks" not in json.dumps(report)


def test_benchmark_reports_worker_transport_failure_as_an_unknown_infrastructure_attempt(tmp_path):
    task = calibration_tasks()[0]
    model = TicketDemoModel()
    plan = build_plan(
        [task.task_id], model_id=model.model_id, environment_id=environment_id(),
        expected_backend=model.backend, max_steps=24, max_tokens=model.max_tokens,
        temperature=model.temperature, request_timeout=model.timeout,
        prompt_version="ticket-json-v1", evidence_scope=model.evidence_scope,
    )
    worlds = []

    def fresh(task):
        world = TicketEnvironment(task, work_dir=tmp_path)
        worlds.append(world)
        os.kill(world._worker.process.pid, signal.SIGKILL)
        world._worker.process.wait(timeout=2)
        return world

    report = run_benchmark(
        plan, fingerprint(plan), [task], model, fresh, output=tmp_path / "run",
    )
    assert report["infrastructure_errors"] == report["unknown_outcomes"] == 1
    assert report["completed"] == report["successes"] == report["known_failures"] == 0
    assert report["cost"]["generation_returns"] == 1
    assert report["cost"]["execution_transport_failures"] == 1
    assert report["cost"]["evaluation_calls"] == 0
    assert worlds[0].closed and worlds[0].cost_summary["cleanup_verified"]


def test_core_and_real_worker_run_with_optional_packages_unavailable():
    program = """
import importlib.abc
import sys
sys.path.insert(0, sys.argv[1])

class BlockOptional(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in {"torch", "transformers", "mcp", "appworld", "numpy", "httpx"}:
            raise ModuleNotFoundError("optional dependency blocked")

sys.meta_path.insert(0, BlockOptional())
from wll.ticket_workflow import TicketEnvironment, calibration_tasks
world = TicketEnvironment(calibration_tasks()[0])
try:
    import json
    response = json.loads(world.execute({"name": "document_search", "arguments": {"query": "audit"}}))
    assert response["ok"]
finally:
    world.close()
assert world.cost_summary["cleanup_verified"]
"""
    subprocess.run(
        [sys.executable, "-I", "-S", "-c", program, str(WORKSPACE)],
        check=True, capture_output=True, timeout=10,
    )


def test_experimental_worker_stdio_counts_every_row_and_complete_readback(tmp_path):
    database = tmp_path / "public-worker.sqlite"
    initialize_database(database, synthetic_data={
        "data_kind": "synthetic",
        "customers": [{"tenant_id": TENANT_ID, "customer_id": "c", "name": "Synthetic operations"}],
        "tickets": [
            {"tenant_id": TENANT_ID, "ticket_id": ticket_id, "customer_id": "c",
             "subject": "Public selection", "description": "Authored CPU business entry fixture",
             "status": "open", "priority": "normal"}
            for ticket_id in ("selected-a", "selected-b", "unselected")
        ],
    })
    update = {
        "name": "experimental_ticket_batch_update",
        "arguments": {"tickets": [{"ticket_id": ticket_id, "expected_version": 1}
                                  for ticket_id in ("selected-a", "selected-b")],
                      "patch": {"priority": "urgent"}, "request_id": "selected-set"},
    }
    requests = [
        {"id": 1, "op": "initialize", "configuration": {
            "fixture": "none", "max_requests": 4, "wall_seconds": 10, "cleanup_seconds": 1,
            "experimental_batch_updates": True,
        }},
        {"id": 2, "op": "dispatch", "action": update},
        {"id": 3, "op": "dispatch", "action": update},
        {"id": 4, "op": "dispatch", "action": {
            "name": "experimental_ticket_batch_readback",
            "arguments": {"ticket_ids": ["selected-b", "selected-a"], "request_id": "selected-set"},
        }},
        {"id": 5, "op": "close"},
    ]
    run = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-u", ticket_workflow.__file__, str(database)],
        input="".join(json.dumps(request) + "\n" for request in requests),
        capture_output=True, text=True, timeout=10,
    )
    assert run.returncode == 0, run.stderr
    frames = [json.loads(line) for line in run.stdout.splitlines()]
    assert len(frames) == 5
    assert frames[1]["reply"]["ok"]
    assert frames[2]["reply"] == frames[1]["reply"]
    readback = frames[3]["reply"]["result"]
    assert [(row["ticket_id"], row["priority"], row["version"]) for row in readback["tickets"]] == [
        ("selected-a", "urgent", 2), ("selected-b", "urgent", 2),
    ]
    assert readback["row_count"] == 2 and readback["matches_committed_version"] is True
    assert frames[-1]["cost"] == {
        "dispatch_requests": 3, "tool_errors": 0, "document_searches": 0, "business_queries": 0,
        "write_attempts": 4, "committed_writes": 2, "idempotent_retries": 2, "fixture_events": 0,
    }


def test_pairing_receipt_captures_actual_fresh_state_and_stays_controller_only(worlds):
    control = worlds(fixture="none")
    treatment = worlds(fixture="none", experimental_batch_updates=True)
    left, right = control.pairing_receipt, treatment.pairing_receipt
    assert set(left) == {
        "environment_instance_id", "fresh", "environment_id", "initial_business_data_sha256",
        "initial_observation_sha256", "execution_source_sha256", "tool_schemas_sha256",
        "experimental_batch_updates", "business_budget", "public_reference_sha256",
    }
    assert left["environment_instance_id"] != right["environment_instance_id"]
    assert left["fresh"] is right["fresh"] is True
    assert left["initial_business_data_sha256"] == right["initial_business_data_sha256"] == fingerprint(synthetic_data())
    assert left["initial_observation_sha256"] == right["initial_observation_sha256"]
    assert left["execution_source_sha256"] == fingerprint({
        path.name: path.read_text() for path in sorted((WORKSPACE / "wll").glob("*.py"))
    })
    assert left["environment_id"] == control.environment_id
    assert right["environment_id"] == treatment.environment_id
    assert left["tool_schemas_sha256"] != right["tool_schemas_sha256"]
    assert left["experimental_batch_updates"] is False
    assert right["experimental_batch_updates"] is True
    assert left["business_budget"] == right["business_budget"] == {
        "max_actions": 24, "max_requests": 24, "request_timeout": 2, "wall_seconds": 60,
        "setup_seconds": 5, "cleanup_seconds": 2, "validation_seconds": 2,
    }
    assert left["public_reference_sha256"] == right["public_reference_sha256"] == DOCUMENT_INDEX_SHA256
    assert control.cost_summary["dispatch_requests"] == treatment.cost_summary["dispatch_requests"] == 0
    assert "pairing_receipt" not in control.public_metadata
    assert "business_audit" not in control.public_metadata
    left["business_budget"]["max_requests"] = 1
    assert control.pairing_receipt["business_budget"]["max_requests"] == 24


def test_pairing_receipt_reads_actual_initial_database_not_only_proposed_data(worlds, monkeypatch):
    initialize = ticket_workflow.initialize_database

    def initialize_with_observed_change(database, **configuration):
        initialize(database, **configuration)
        with sqlite3.connect(database) as connection:
            connection.execute(
                "UPDATE tickets SET description = ? WHERE tenant_id = ? AND ticket_id = ?",
                ("Actual initial public value", TENANT_ID, "T-103"),
            )

    monkeypatch.setattr(ticket_workflow, "initialize_database", initialize_with_observed_change)
    world = worlds(fixture="none")
    actual = synthetic_data()
    next(row for row in actual["tickets"] if row["tenant_id"] == TENANT_ID and row["ticket_id"] == "T-103")["description"] = "Actual initial public value"
    assert world.pairing_receipt["initial_business_data_sha256"] == fingerprint(actual)
    assert world.pairing_receipt["initial_business_data_sha256"] != fingerprint(synthetic_data())


def test_business_audit_retains_wrong_requested_field_writes_after_repair(worlds):
    world = worlds(fixture="none")
    with pytest.raises(TicketEnvironmentScoringError):
        _ = world.business_audit
    assert update(world, request_id="z-wrong", patch={"assignee": "different.specialist", "status": "in_progress"})["ok"]
    assert update(world, request_id="a-repair", expected_version=2)["ok"]
    assert call(world, "ticket_readback", ticket_id="T-101", request_id="a-repair")["result"]["matches_committed_version"] is True
    assert call(world, "finish")["ok"]
    assert world.evaluate() is True
    assert world.business_audit == {
        "business_success": True, "incorrect_writes": 1, "omitted_writes": 0,
        "false_completion": False, "required_writes": 2, "required_receipts": 1, "verified_readbacks": 1,
    }
    world.close()
    assert world.business_audit["incorrect_writes"] == 1
    detached = world.business_audit
    detached["incorrect_writes"] = 0
    assert world.business_audit["incorrect_writes"] == 1


@pytest.mark.parametrize("declared_status", ["success", "fail"])
def test_business_audit_counts_omitted_fields_and_only_false_success_declarations(worlds, declared_status):
    world = worlds(fixture="none")
    assert update(world, patch={"assignee": "specialist.webhooks"})["ok"]
    assert call(world, "ticket_readback", ticket_id="T-101", request_id="write-1")["ok"]
    assert call(world, "finish", status=declared_status)["ok"]
    assert world.evaluate() is False
    assert world.business_audit == {
        "business_success": False, "incorrect_writes": 0, "omitted_writes": 1,
        "false_completion": declared_status == "success", "required_writes": 2,
        "required_receipts": 1, "verified_readbacks": 1,
    }


def test_business_audit_counts_unselected_same_value_writes_and_retries_only_once(worlds):
    world = worlds(fixture="none")
    verified_update(world)
    arguments = {"ticket_id": "T-103", "request_id": "unselected-noop", "expected_version": 1,
                 "patch": {"priority": "normal"}}
    first = call(world, "ticket_update", **arguments)
    assert first["ok"] and call(world, "ticket_update", **arguments) == first
    call(world, "finish")
    assert world.evaluate() is False
    assert world.business_audit["incorrect_writes"] == 1
    assert world.business_audit["omitted_writes"] == 0
    assert world.business_audit["false_completion"] is True
    assert world.business_audit["verified_readbacks"] == world.business_audit["required_receipts"] == 1


def test_pairing_rejects_nonfresh_initial_versions_as_infrastructure(worlds, monkeypatch):
    initialize = ticket_workflow.initialize_database

    def initialize_nonfresh(database, **configuration):
        initialize(database, **configuration)
        with sqlite3.connect(database) as connection:
            connection.execute("UPDATE tickets SET version = 2 WHERE tenant_id = ?", (TENANT_ID,))

    monkeypatch.setattr(ticket_workflow, "initialize_database", initialize_nonfresh)
    with pytest.raises(TicketEnvironmentTransportError):
        worlds(fixture="none")


def test_business_audit_is_unavailable_after_unknown_transport_and_scoring(worlds):
    world = worlds(fixture="none")
    os.kill(world._worker.process.pid, signal.SIGKILL)
    world._worker.process.wait(timeout=2)
    with pytest.raises(TicketEnvironmentTransportError):
        call(world, "ticket_get", ticket_id="T-101")
    with pytest.raises(TicketEnvironmentScoringError):
        world.evaluate()
    with pytest.raises(TicketEnvironmentScoringError):
        _ = world.business_audit
    assert world.cost_summary["outcome_unknown"] is True
    assert "business_audit" not in world.public_metadata


@pytest.fixture
def public_worker_database(tmp_path):
    database = tmp_path / "public-worker-fault.sqlite"
    initialize_database(database, synthetic_data={
        "data_kind": "synthetic",
        "customers": [{"tenant_id": TENANT_ID, "customer_id": "c", "name": "Synthetic operations"}],
        "tickets": [
            {"tenant_id": TENANT_ID, "ticket_id": ticket_id, "customer_id": "c",
             "subject": "Public selection", "description": "Authored CPU business entry fixture",
             "status": "open", "priority": "normal"}
            for ticket_id in ("selected-a", "selected-b", "unselected")
        ],
    })
    return database


def run_public_worker(database, actions, *, fixture="none"):
    requests = [{"id": 1, "op": "initialize", "configuration": {
        "fixture": fixture, "max_requests": 10, "wall_seconds": 10, "cleanup_seconds": 1,
        "experimental_batch_updates": True,
    }}]
    requests.extend({"id": index, "op": "dispatch", "action": action}
                    for index, action in enumerate(actions, start=2))
    requests.append({"id": len(requests) + 1, "op": "close"})
    run = subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-u", ticket_workflow.__file__, str(database)],
        input="".join(json.dumps(request) + "\n" for request in requests),
        capture_output=True, text=True, timeout=10,
    )
    assert run.returncode == 0, run.stderr
    return [json.loads(line) for line in run.stdout.splitlines()]


@pytest.mark.parametrize("fixture", ["temporary_update_once", "version_conflict_once"])
def test_real_batch_worker_faults_preserve_full_set_and_retry_cost(public_worker_database, fixture):
    arguments = {"tickets": [{"ticket_id": ticket_id, "expected_version": 1}
                             for ticket_id in ("selected-a", "selected-b")],
                 "patch": {"priority": "urgent"}, "request_id": "worker-retry"}
    update = {"name": "experimental_ticket_batch_update", "arguments": arguments}
    corrected = copy.deepcopy(update)
    if fixture == "version_conflict_once":
        corrected["arguments"]["tickets"][0]["expected_version"] = 2
    readback = {"name": "experimental_ticket_batch_readback",
                "arguments": {"ticket_ids": ["selected-a", "selected-b"], "request_id": "worker-retry"}}
    query = {"name": "business_query", "arguments": {
        "sql": "SELECT ticket_id, priority, version FROM tickets ORDER BY ticket_id", "parameters": [],
    }}
    frames = run_public_worker(public_worker_database, [update, query, corrected, corrected, readback], fixture=fixture)
    failure = frames[1]["reply"]
    assert failure["ok"] is False
    assert failure["error"]["code"] == ("temporary_failure" if fixture == "temporary_update_once" else "version_conflict")
    assert frames[2]["reply"]["result"]["rows"] == [
        ["selected-a", "normal", 1 if fixture == "temporary_update_once" else 2],
        ["selected-b", "normal", 1], ["unselected", "normal", 1],
    ]
    assert frames[3]["reply"]["ok"]
    assert frames[4]["reply"] == frames[3]["reply"]
    assert frames[5]["reply"]["result"]["row_count"] == 2
    assert frames[5]["reply"]["result"]["matches_committed_version"] is True
    assert frames[-1]["cost"] == {
        "dispatch_requests": 5, "tool_errors": 1, "document_searches": 0, "business_queries": 1,
        "write_attempts": 6, "committed_writes": 2, "idempotent_retries": 2, "fixture_events": 1,
    }


@pytest.mark.parametrize(("selected_ids", "expected_completion"), [
    (["selected-a"], False), (["selected-a", "selected-b"], True),
])
def test_registry_environment_keeps_private_changes_outside_the_real_worker(tmp_path, selected_ids, expected_completion):
    data = {
        "data_kind": "synthetic",
        "customers": [{"tenant_id": TENANT_ID, "customer_id": "c", "name": "Synthetic operations"}],
        "tickets": [
            {"tenant_id": TENANT_ID, "ticket_id": ticket_id, "customer_id": "c",
             "subject": "Authored public selection", "description": "CPU registry entry fixture",
             "status": "open", "priority": "normal", "assignee": None}
            for ticket_id in ("selected-a", "selected-b", "unselected")
        ],
    }
    case = ticket_workflow._Case(
        "operations-fixture_1", "Set selected-a and selected-b to urgent and verify every update.",
        (("selected-a", (("priority", "urgent"),)), ("selected-b", (("priority", "urgent"),))),
        initial_data=data,
    )

    class PublicRegistryFixture:
        """Authored CPU producer implementing the public registry entry contract."""

        registry_sha256 = fingerprint({"kind": "authored-operations-registry-fixture"})
        registration = {"data_kind": "synthetic", "plan": {"seeds": {"train": [41]}}}

        def case_for_task(self, task_id):
            if task_id != case.task_id:
                raise ValueError("Unknown fixture task.")
            return case

        def task_for_case(self, task_id, *, tools=None):
            self.case_for_task(task_id)
            public = {"data_kind": "synthetic", "tools": tools}
            return Task(task_id, "operations-fixture", "train", case.instruction,
                        supervisor=json.dumps(public, sort_keys=True))

    registry = PublicRegistryFixture()
    definitions = workflow_tool_schemas(experimental_batch_updates=True)
    task = registry.task_for_case(case.task_id, tools=definitions)
    with pytest.raises(ValueError):
        TicketEnvironment(task, registry=registry, registry_sha256="0" * 64,
                          experimental_batch_updates=True, work_dir=tmp_path)
    world = TicketEnvironment(
        task, registry=registry, registry_sha256=registry.registry_sha256,
        experimental_batch_updates=True, work_dir=tmp_path,
    )
    try:
        assert world.public_metadata["tools"] == definitions
        assert world.cost_summary["base_environment_id"] == "public-source-ticket-replay-v1"
        assert world.task == task
        assert set(json.loads(world.task.supervisor)) == {"data_kind", "tools"}
        assert "changes" not in world.public_metadata
        assert len(world.public_metadata["tools"]) == 8
        committed = call(world, "experimental_ticket_batch_update", tickets=[
            {"ticket_id": ticket_id, "expected_version": 1} for ticket_id in selected_ids
        ], patch={"priority": "urgent"}, request_id="registry-selection")
        assert committed["result"]["row_count"] == len(selected_ids)
        assert call(world, "experimental_ticket_batch_readback", ticket_ids=selected_ids,
                    request_id="registry-selection")["result"]["matches_committed_version"] is True
        assert call(world, "finish")["ok"]
        assert world.evaluate() is expected_completion
        assert world.business_audit == {
            "business_success": expected_completion, "incorrect_writes": 0,
            "omitted_writes": 2 - len(selected_ids), "false_completion": not expected_completion,
            "required_writes": 2, "required_receipts": 2, "verified_readbacks": len(selected_ids),
        }
        assert world.cost_summary["tool_counts"]["committed_writes"] == len(selected_ids)
        assert world.closed
    finally:
        world.close()
