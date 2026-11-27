"""CPU contract regressions. Synthetic outcomes establish harness behavior."""

import copy
import hashlib
import io
import json
import os
import sys
from pathlib import Path

import pytest

from scripts import native_appworld_worker_client as client
from scripts.native_appworld_tools import ToolDispatcher, ToolDispatchError
from scripts.native_appworld_worker import ObservedAPIError
from wll import native_environment as native
from wll.benchmark import build_plan, run_benchmark
from wll.protocol import Task, fingerprint
from wll.runner import run_episode

TASK = Task("abcdef0_1", "abcdef0", "train", "public task instruction", "Public Supervisor")
METADATA = {
    "instruction": TASK.instruction,
    "supervisor": {"first_name": "Public", "last_name": "Supervisor"},
    "app_descriptions": {"phone": "Public phone app", "supervisor": "Public task declarations"},
}
BACKEND = {"model": "synthetic-native", "revision": "cpu-contract"}
COMPLETION = json.dumps({"name": native.COMPLETION_TOOL, "arguments": {}})
DOC_ACTION = json.dumps(native.BOOTSTRAP_ACTIONS[0])


def write_private(path, value):
    raw = client._encode(value) + b"\n"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return raw


class FakeWorker:
    """Same public dispatch boundary, plus the execution bridge's receipt API."""

    def __init__(self, path, *, create=True):
        self.path = path
        if create:
            path.mkdir(mode=0o700)
        self.operations = []
        self.closed = self.declared_complete = False
        self.requests = 0
        self.transport_error = None
        self.api_error = None
        self.finish_error = None
        self.receipt_change = None
        self.evidence_change = None
        self.metadata = copy.deepcopy(METADATA)
        self.abort_result = {"parent_stopped": True, "worker_stopped": True}
        schemas, apis = [], {}
        for name, parameters, function in (
            ("phone__show_profile", ("metadata", "optional"), self.profile),
            ("api_docs__show_app_descriptions", (), self.app_descriptions),
            ("api_docs__show_api_descriptions", ("app_name",), self.api_descriptions),
            ("api_docs__show_api_doc", ("app_name", "api_name"), self.api_doc),
            (native.COMPLETION_TOOL, ("status",), self.complete),
        ):
            app, api = name.split("__")
            schemas.append({
                "type": "function", "function": {
                    "name": name, "parameters": {
                        "type": "object", "properties": {parameter: {} for parameter in parameters}},
                },
            })
            apis.setdefault(app, {})[api] = function
        self.dispatcher = ToolDispatcher(schemas, apis)
        digest = hashlib.sha256(
            (TASK.task_id + "native-test" + str(path / "worker")).encode()).hexdigest()[:16]
        self.unit_name = "wll-native-worker-" + digest + "-" + "a" * 32 + ".service"

    def profile(self, **arguments):
        self.requests += 1
        if self.api_error is not None:
            raise self.api_error
        return arguments

    def app_descriptions(self):
        self.requests += 1
        return METADATA["app_descriptions"].copy()

    def api_descriptions(self, app_name):
        self.requests += 1
        return {"app_name": app_name, "show_profile": "Public profile parameters"}

    def api_doc(self, app_name, api_name):
        self.requests += 1
        return {"app_name": app_name, "api_name": api_name, "parameters": {"metadata": "Public JSON"}}

    def complete(self, status="success"):
        self.requests += 1
        self.declared_complete = True
        return {"status": status}

    @property
    def cost(self):
        return {
            "action_attempts": self.dispatcher.action_attempts,
            "api_invocations": self.dispatcher.api_invocations,
            "upstream_requests": self.requests,
        }

    def request(self, envelope):
        self.operations.append(envelope["op"])
        if self.transport_error is not None:
            raise self.transport_error
        if envelope == {"op": "metadata"}:
            result = {"ok": True, "result": self.metadata}
        else:
            try:
                result = {"ok": True, "result": self.dispatcher.dispatch(envelope["action"])}
            except ToolDispatchError as error:
                result = {"ok": False, "error_type": "ToolDispatchError", "message": str(error)}
            except ObservedAPIError as error:
                result = {"ok": False, "error_type": "ObservedAPIError",
                          "message": str(error), "status_code": error.status_code}
        return {
            **result, "cost": self.cost, "freshness": {
                "last_successful_save_through_attempt": None, "current_state_saved": False,
                "score_eligible": False, "outcome_unknown": False, "unknown_cost": False,
            },
        }

    def finish(self):
        self.operations.extend(["save", "close", "wait", "snapshot", "release", "parent_wait"])
        self.closed = True
        if self.finish_error is not None:
            raise self.finish_error
        snapshot = {
            "unit_name": self.unit_name, "db_path": str(
                client.ASSET_ROOT / "experiments" / "outputs" / "native-test" / "tasks"
                / TASK.task_id / "dbs"),
            "files": [{"path": "synthetic.db", "size": 1, "sha256": "f" * 64}],
            "cost": self.cost,
        }
        snapshot["manifest_sha256"] = hashlib.sha256(client._encode(snapshot)).hexdigest()
        receipt = {
            "status": "saved_and_closed", "task_id": TASK.task_id, "experiment_name": "native-test",
            "is_policy_episode": False, "worker_exit_code": 0, "snapshot": snapshot,
            "worker_profile": {"unit_name": self.unit_name},
            "actor_outcome": {
                "status": "model_reported_complete" if self.declared_complete else "incomplete",
                "stop_reason": "synthetic_stop", "outcome_unknown": False, "unknown_cost": False,
                "cost": {**self.cost, "generations": 0, "prompt_tokens": 0, "completion_tokens": 0},
            },
        }
        if self.receipt_change is not None:
            self.receipt_change(receipt)
        raw = write_private(self.path / "execution-receipt.json", receipt)
        evidence = {
            "receipt_path": str(self.path / "execution-receipt.json"),
            "receipt_sha256": hashlib.sha256(raw).hexdigest(),
            "parent_unit_name": "wll-native-execution-" + "b" * 32 + ".service",
            "parent_exit_code": 0, "parent_stopped": True, "worker_stopped": True,
        }
        if self.evidence_change is not None:
            self.evidence_change(evidence)
        return evidence

    def abort(self):
        self.operations.append("abort")
        self.closed = True
        return self.abort_result


class FakeScorer:
    def __init__(self, worker, success=True):
        self.worker, self.success = worker, success
        self.calls = []
        self.error = None
        self.change = None

    def __call__(self, receipt_path, receipt_sha256, out_dir, *, parent_unit_name):
        assert self.worker.closed
        assert self.worker.operations[-1] == "parent_wait"
        assert out_dir == self.worker.path / "score"
        self.calls.append((receipt_path, receipt_sha256, out_dir, parent_unit_name))
        self.worker.operations.append("score")
        if self.error is not None:
            raise self.error
        raw = (self.worker.path / "execution-receipt.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == receipt_sha256
        receipt = json.loads(raw)
        result = {
            "status": "scored", "success": self.success, "receipt_sha256": receipt_sha256,
            "manifest_sha256": receipt["snapshot"]["manifest_sha256"], "is_policy_episode": False,
        }
        if self.change is not None:
            self.change(result)
        return result


def environment(tmp_path):
    worker = FakeWorker(tmp_path / "native")
    scorer = FakeScorer(worker)
    world = native.NativeAppWorldEnvironment(
        TASK.task_id, "native-test", worker.path, max_actions=40, max_api_requests=128,
        is_policy_episode=False, worker=worker, scorer=scorer)
    return world, worker, scorer


class Model:
    model_id = "synthetic-native-model"
    max_tokens = 512
    temperature = 0.7
    timeout = 180

    def __init__(self):
        self.calls = []

    def generate(self, messages, seed):
        self.calls.append(copy.deepcopy(messages))
        return {
            "text": DOC_ACTION if len(self.calls) == 1 else COMPLETION,
            "prompt_tokens": 10, "completion_tokens": 2, "backend": BACKEND,
        }


@pytest.mark.parametrize("action", [
    "print('model Python must never run')",
    "apis.supervisor.complete_task()",
    '{"op":"close"}',
    '{"name":"phone__show_profile","arguments":{},"op":"save"}',
    '[{"name":"phone__show_profile","arguments":{}}]',
    '{"name":"phone__show_profile","arguments":[]}',
    '{"name":"phone__show_profile","arguments":{},"name":"admin__debit"}',
    '{"name":"phone__show_profile","arguments":{"metadata":{"key":1,"key":2}}}',
    '{"name":"phone__show_profile","arguments":{"optional":NaN}}',
    '{"name":"phone__show_profile","arguments":{"optional":1e999}}',
    '{"name":"phone__show_profile","arguments":{"optional":"\\ud800"}}',
    '{"name":"admin__debit","arguments":{}}',
    '{"name":"phone__requester.close","arguments":{}}',
    '{"name":"phone___requester","arguments":{}}',
    '{"name":"phone__show_profile","arguments":{"raise_on_failure":false}}',
    '{"name":"phone__show_profile","arguments":{"_system_datetime":"2026"}}',
    '{"name":"phone__show_profile","arguments":{"bad.key":0}}',
    '{"name":"api_docs__show_api_doc","arguments":{"app_name":"admin","api_name":"debit"}}',
    '{"name":"api_docs__show_api_doc","arguments":{"app_name":"phone","api_name":"_requester"}}',
    "```json\n" + DOC_ACTION + "\n```",
    DOC_ACTION + DOC_ACTION,
    DOC_ACTION + " explanation",
    None,
    {"name": "phone__show_profile", "arguments": {}},
])
def test_only_exact_public_json_can_reach_dispatch(tmp_path, action):
    world, worker, scorer = environment(tmp_path)
    observation = json.loads(world.execute(action))
    assert observation["ok"] is False and observation["error_type"] == "ToolDispatchError"
    assert worker.operations == ["metadata"]
    assert world.cost_summary["actions_received"] == 1
    assert world.cost_summary["actions_rejected_locally"] == 1
    assert world.cost_summary["dispatch_requests"] == 0
    assert not world.completed() and not scorer.calls
    world.close()


def test_byte_depth_limits_preserve_free_json_values(tmp_path):
    world, worker, _ = environment(tmp_path)
    values = {"metadata": {"free.key": [None, True, 3, "文字"]}, "optional": None}
    observation = json.loads(world.execute(json.dumps(
        {"name": "phone__show_profile", "arguments": values})))
    assert observation == {"ok": True, "result": values}
    for value in ("字" * 22000, "[" * 33 + "0" + "]" * 33):
        action = '{"name":"phone__show_profile","arguments":{"metadata":' + (
            json.dumps(value, ensure_ascii=False) if value.startswith("字") else value) + "}}"
        assert json.loads(world.execute(action))["ok"] is False
    assert worker.cost == {"action_attempts": 1, "api_invocations": 1, "upstream_requests": 1}
    world.close()


@pytest.mark.parametrize("status", [None, "success", "fail"])
def test_completion_is_an_accepted_public_api_declaration(tmp_path, status):
    world, worker, scorer = environment(tmp_path)
    arguments = {} if status is None else {"status": status}
    action = json.dumps({"name": native.COMPLETION_TOOL, "arguments": arguments})
    assert json.loads(world.execute(action))["ok"] is True
    assert world.completed()
    assert not scorer.calls
    assert json.loads(world.execute(DOC_ACTION))["error_type"] == "ToolDispatchError"
    assert worker.cost["api_invocations"] == 1
    assert world.evaluate() is True


def test_rejected_completion_does_not_stop_the_episode(tmp_path):
    world, _, _ = environment(tmp_path)
    result = world.execute(json.dumps({
        "name": native.COMPLETION_TOOL, "arguments": {"unknown_parameter": "fail"}}))
    assert json.loads(result)["error_type"] == "ToolDispatchError"
    assert not world.completed()
    world.close()


def test_close_receipt_and_parent_exit_precede_one_independent_score(tmp_path):
    world, worker, scorer = environment(tmp_path)
    assert json.loads(world.execute(DOC_ACTION))["ok"]
    assert world.evaluate() is True
    assert worker.operations == [
        "metadata", "dispatch", "save", "close", "wait", "snapshot", "release", "parent_wait", "score",
    ]
    assert world.evaluate() is True
    world.close()
    world.close()
    assert len(scorer.calls) == 1
    summary = world.cost_summary
    assert summary["execution_closed"] and summary["execution_parent_exit_code"] == 0
    assert summary["execution_close_calls"] == summary["validation_calls"] == 1
    assert summary["execution_close_seconds"] >= 0 and summary["validation_seconds"] >= 0
    assert summary["worker_cost"]["upstream_requests"] == 1
    assert summary["worker_cost_complete"] and not summary["outcome_unknown"]
    assert summary["environment_random_seed"] == 100
    summary["worker_cost"]["upstream_requests"] = 999
    assert world.cost_summary["worker_cost"]["upstream_requests"] == 1
    binding = world.execution_receipt_binding
    binding["receipt_sha256"] = "a" * 64
    assert world.execution_receipt_binding["receipt_sha256"] != binding["receipt_sha256"]
    with pytest.raises(native.NativeEnvironmentError):
        world.execute(DOC_ACTION)


def test_explicit_close_can_be_scored_and_repeated_close_does_no_work(tmp_path):
    world, worker, scorer = environment(tmp_path)
    world.close()
    operations = worker.operations.copy()
    world.close()
    assert worker.operations == operations and not scorer.calls
    scorer.success = False
    assert world.evaluate() is False
    assert world.evaluate() is False and len(scorer.calls) == 1


@pytest.mark.parametrize("failure", [
    TimeoutError("private transport detail"), RuntimeError("private API infrastructure detail"),
    BrokenPipeError("private transport detail"),
])
def test_transport_failure_stays_unknown_and_never_calls_scorer(tmp_path, failure):
    world, worker, scorer = environment(tmp_path)
    worker.transport_error = failure
    with pytest.raises(native.NativeEnvironmentTransportError) as error:
        world.execute(DOC_ACTION)
    assert "private" not in str(error.value)
    world.close()
    world.close()
    with pytest.raises(native.NativeEnvironmentScoringError):
        world.evaluate()
    assert not scorer.calls
    assert world.cost_summary["outcome_unknown"] and not world.cost_summary["worker_cost_complete"]
    assert world.cost_summary["dispatch_requests"] == 1
    assert world.cost_summary["worker_cost"]["api_invocations"] == 0
    assert world.cost_summary["execution_closed"]
    assert worker.operations.count("abort") == 1


def test_unconfirmed_abort_does_not_claim_verified_cleanup(tmp_path):
    world, worker, _ = environment(tmp_path)
    worker.transport_error = TimeoutError()
    worker.abort_result = {"parent_stopped": True, "worker_stopped": False}
    with pytest.raises(native.NativeEnvironmentTransportError):
        world.execute(DOC_ACTION)
    for _ in range(2):
        with pytest.raises(native.NativeEnvironmentTransportError):
            world.close()
    assert not world.cost_summary["execution_closed"]
    assert world.cost_summary["execution_close_calls"] == 1


def test_observed_http_4xx_is_public_and_costed_without_transport_reclassification(tmp_path):
    world, worker, _ = environment(tmp_path)
    worker.api_error = ObservedAPIError(403, "Public permission error")
    observation = json.loads(world.execute(json.dumps({
        "name": "phone__show_profile", "arguments": {}})))
    assert observation == {
        "ok": False, "error_type": "ObservedAPIError", "message": "Public permission error",
        "status_code": 403,
    }
    assert world.cost_summary["worker_cost"] == {
        "action_attempts": 1, "api_invocations": 1, "upstream_requests": 1,
    }
    assert world.cost_summary["worker_cost_complete"] and not world.cost_summary["outcome_unknown"]
    world.close()


def test_failed_api_effect_keeps_known_lower_bound_and_unknown_cost(tmp_path):
    world, worker, scorer = environment(tmp_path)
    worker.api_error = RuntimeError("private API failure after effect")
    with pytest.raises(native.NativeEnvironmentTransportError):
        world.execute(json.dumps({"name": "phone__show_profile", "arguments": {}}))
    world.close()
    assert worker.cost["api_invocations"] == 1
    assert world.cost_summary["worker_cost"]["api_invocations"] == 0
    assert not world.cost_summary["worker_cost_complete"]
    assert world.cost_summary["outcome_unknown"] and not scorer.calls


@pytest.mark.parametrize(("section", "change"), [
    ("receipt", lambda value: value.update(status="closed_dirty")),
    ("receipt", lambda value: value.update(worker_exit_code=1)),
    ("receipt", lambda value: value.update(worker_exit_code=False)),
    ("receipt", lambda value: value.update(task_id="abcdef0_2")),
    ("receipt", lambda value: value["actor_outcome"].update(outcome_unknown=True)),
    ("receipt", lambda value: value["actor_outcome"].update(unknown_cost=True)),
    ("receipt", lambda value: value["snapshot"]["cost"].update(upstream_requests=9)),
    ("receipt", lambda value: value["snapshot"].update(manifest_sha256="c" * 64)),
    ("evidence", lambda value: value.update(receipt_sha256="c" * 64)),
    ("evidence", lambda value: value.update(worker_stopped=False)),
    ("evidence", lambda value: value.update(parent_stopped=False)),
    ("evidence", lambda value: value.update(parent_exit_code=False)),
])
def test_unknown_or_changed_saved_state_never_reaches_scoring(tmp_path, section, change):
    world, worker, scorer = environment(tmp_path)
    if section == "receipt":
        worker.receipt_change = change
    else:
        worker.evidence_change = change
    for _ in range(2):
        with pytest.raises(native.NativeEnvironmentScoringError):
            world.evaluate()
    assert not scorer.calls
    assert world.cost_summary["validation_calls"] == 0
    assert world.cost_summary["outcome_unknown"]
    assert worker.operations.count("save") == 1


@pytest.mark.parametrize("result_change", [
    lambda result: result.update(status="unknown", success=None),
    lambda result: result.update(success=1),
    lambda result: result.update(receipt_sha256="c" * 64),
    lambda result: result.update(manifest_sha256="c" * 64),
    lambda result: result.update(is_policy_episode=True),
    lambda result: result.update(hidden_assertion="hidden assertion sentinel"),
])
def test_invalid_score_is_unknown_and_cannot_enter_observations(tmp_path, result_change):
    world, _, scorer = environment(tmp_path)
    scorer.change = result_change
    for _ in range(2):
        with pytest.raises(native.NativeEnvironmentScoringError) as error:
            world.evaluate()
        assert "hidden assertion" not in str(error.value)
    assert len(scorer.calls) == world.cost_summary["validation_calls"] == 1
    assert world.cost_summary["validation_status"] == "unknown"
    assert world.cost_summary["outcome_unknown"]
    assert "hidden_assertion" not in world.public_metadata
    world.close()


def test_scorer_error_preserves_cost_isolation_and_terminal_execution(tmp_path):
    world, worker, scorer = environment(tmp_path)
    scorer.error = RuntimeError("hidden verifier assertion sentinel")
    public = world.public_metadata
    observation = world.execute(json.dumps({
        "name": "api_docs__show_api_doc",
        "arguments": {"app_name": "phone", "api_name": "show_profile"}}))
    assert "Public JSON" in observation
    assert "cost" not in json.loads(observation)
    assert not scorer.calls
    with pytest.raises(native.NativeEnvironmentScoringError) as error:
        world.evaluate()
    assert "hidden verifier" not in str(error.value)
    assert world.public_metadata == public
    public["instruction"] = "corrupted"
    assert world.public_metadata["instruction"] == TASK.instruction
    with pytest.raises(native.NativeEnvironmentError):
        world.execute(DOC_ACTION)
    world.close()
    assert worker.operations.count("score") == 1
    assert world.cost_summary["validation_calls"] == 1


def test_metadata_with_verifier_fields_is_rejected_before_policy_access(tmp_path):
    worker = FakeWorker(tmp_path / "native")
    worker.metadata["hidden_assertion"] = "hidden assertion sentinel"
    scorer = FakeScorer(worker)
    with pytest.raises(native.NativeEnvironmentTransportError) as error:
        native.NativeAppWorldEnvironment(
            TASK.task_id, "native-test", worker.path, max_actions=40, max_api_requests=128,
            is_policy_episode=False, worker=worker, scorer=scorer)
    assert "hidden assertion" not in str(error.value)
    assert worker.closed and not scorer.calls


def test_scorer_and_lifecycle_names_have_no_public_target(tmp_path):
    world, worker, scorer = environment(tmp_path)
    for name in ("scorer__score_saved_task", "world__close", "phone__request"):
        assert json.loads(world.execute(json.dumps({"name": name, "arguments": {}})))["ok"] is False
    assert worker.cost["api_invocations"] == 0 and not scorer.calls
    world.close()


def test_normal_runner_uses_json_and_never_receives_scoring_details(tmp_path):
    world, worker, scorer = environment(tmp_path)
    model = Model()
    episode = run_episode(TASK, lambda: world, model, max_steps=2, seed=17)
    assert episode.success and episode.termination == "completed"
    assert len(episode.steps) == 2 and episode.generated_tokens == 4
    assert worker.operations.index("parent_wait") < worker.operations.index("score")
    assert len(scorer.calls) == 1 and world.cost_summary["execution_close_calls"] == 1
    messages = json.dumps(model.calls)
    assert "manifest_sha256" not in messages and "validation_status" not in messages


@pytest.mark.parametrize("transport_failure", [False, True])
def test_benchmark_receives_boolean_or_infrastructure_unknown(tmp_path, transport_failure):
    world, worker, scorer = environment(tmp_path)
    if transport_failure:
        worker.transport_error = TimeoutError("private transport detail")
    model = Model()
    plan = build_plan(
        [TASK.task_id], model_id=model.model_id, environment_id="synthetic-native-environment",
        expected_backend=BACKEND, max_steps=2, evidence_scope="synthetic_cpu")
    report = run_benchmark(
        plan, fingerprint(plan), [TASK], model, lambda task: world, output=tmp_path / "benchmark")
    assert report["infrastructure_errors"] == report["unknown_outcomes"] == int(transport_failure)
    assert report["successes"] == int(not transport_failure)
    assert report["known_failures"] == 0
    assert len(scorer.calls) == int(not transport_failure)
    assert report["cost"]["known_completion_tokens"] == (2 if transport_failure else 4)


def test_execution_or_score_interruption_remains_terminal(tmp_path):
    world, worker, scorer = environment(tmp_path)
    worker.finish_error = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        world.evaluate()
    with pytest.raises(native.NativeEnvironmentScoringError):
        world.evaluate()
    with pytest.raises(native.NativeEnvironmentTransportError):
        world.close()
    assert not scorer.calls and world.cost_summary["outcome_unknown"]


def test_score_interruption_preserves_started_validation_and_prevents_retry(tmp_path):
    world, _, scorer = environment(tmp_path)
    scorer.error = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        world.evaluate()
    with pytest.raises(native.NativeEnvironmentScoringError):
        world.evaluate()
    world.close()
    assert len(scorer.calls) == world.cost_summary["validation_calls"] == 1
    assert world.cost_summary["validation_status"] == "unknown"
    assert world.cost_summary["execution_closed"] and world.cost_summary["outcome_unknown"]


def test_dispatch_interruption_marks_unknown_before_cleanup(tmp_path):
    world, worker, scorer = environment(tmp_path)
    worker.transport_error = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        world.execute(DOC_ACTION)
    assert world.cost_summary["outcome_unknown"] and not world.cost_summary["worker_cost_complete"]
    world.close()
    assert worker.operations.count("abort") == 1 and not scorer.calls


def test_in_progress_close_and_score_cannot_be_mistaken_for_completed_calls(tmp_path):
    world, worker, scorer = environment(tmp_path)
    finish = worker.finish

    def reentrant_finish():
        with pytest.raises(native.NativeEnvironmentTransportError, match="in progress"):
            world.close()
        return finish()

    worker.finish = reentrant_finish

    def reentrant_score(*args, **kwargs):
        with pytest.raises(native.NativeEnvironmentScoringError, match="in progress"):
            world.evaluate()
        return scorer(*args, **kwargs)

    world._scorer = reentrant_score
    assert world.evaluate() is True
    assert len(scorer.calls) == 1
    assert world.cost_summary["execution_close_calls"] == 1


def test_frozen_controller_receipt_and_real_scorer_accept_the_pipe_actor_contract(
        tmp_path, monkeypatch):
    """Exercise real receipt/log/hash validation with CPU worker and PID doubles."""
    from scripts import native_appworld_controller as controller
    from scripts import native_appworld_scorer as scorer
    from scripts import native_appworld_worker_client_006 as diagnostic_client

    private = tmp_path / "private"
    private.mkdir(mode=0o700)
    run_dir = private / "native"
    run_dir.mkdir(mode=0o700)
    monkeypatch.setattr(client, "PRIVATE_STATE_ROOT", private)
    monkeypatch.setattr(client, "ASSET_ROOT", private / "assets")
    monkeypatch.setattr(controller, "PRIVATE_STATE_ROOT", private)
    monkeypatch.setattr(controller.socket, "gethostname", lambda: "amax")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    class DirectWorker(FakeWorker):
        def __init__(self, task_id, experiment_name, path, *, max_actions, max_api_requests,
                     rpc_timeout, wall_seconds):
            super().__init__(path, create=False)
            self.max_actions, self.max_api_requests = max_actions, max_api_requests
            digest = hashlib.sha256((task_id + experiment_name + str(path)).encode()).hexdigest()[:16]
            self.unit_name = "wll-native-worker-" + digest + "-" + "a" * 32 + ".service"
            self.saved = False
            self.actions = []
            self.transport = [
                {"event": "launch_intent", "unit": self.unit_name, "argv": ["synthetic-CPU-worker"]},
                {"event": "launch_result", "pid": os.getpid()},
            ]
            self.db_path = (client.ASSET_ROOT / "experiments" / "outputs" / experiment_name
                            / "tasks" / task_id / "dbs")

        def request(self, envelope, *, timeout=None):
            self.transport.append({"event": "request_intent", "request": copy.deepcopy(envelope)})
            if envelope["op"] == "save":
                self.saved = True
                self.db_path.mkdir(mode=0o700, parents=True)
                (self.db_path / "synthetic.db").write_bytes(b"synthetic CPU state")
                reply = {"ok": True, "result": {"db_path": str(self.db_path)}, "cost": self.cost}
                self.actions.extend([
                    {"event": "save_attempt"},
                    {"event": "save_result", "success": True,
                     "saved_through_attempt": self.cost["action_attempts"]},
                ])
            elif envelope["op"] == "close":
                self.closed = True
                reply = {"ok": True, "result": None, "cost": self.cost}
            else:
                reply = super().request(envelope)
                if envelope["op"] == "dispatch":
                    self.saved = False
            reply["freshness"] = {
                "last_successful_save_through_attempt": self.cost["action_attempts"] if self.saved else None,
                "current_state_saved": self.saved, "score_eligible": self.closed and self.saved,
                "outcome_unknown": False, "unknown_cost": False,
            }
            self.transport.append({"event": "request_result", "reply": copy.deepcopy(reply)})
            if envelope["op"] == "dispatch":
                self.actions.extend([
                    {"event": "attempt", "attempt": self.cost["action_attempts"],
                     "action": envelope["action"]},
                    {"event": "result", "attempt": self.cost["action_attempts"],
                     "reply": copy.deepcopy(reply)},
                ])
            return reply

        def wait(self, *, timeout=None):
            assert self.closed
            self.transport.append({"event": "exit_result", "returncode": 0})
            return 0

        def snapshot(self, *, timeout=None):
            state = b"synthetic CPU state"
            manifest = {
                "unit_name": self.unit_name, "db_path": str(self.db_path), "cost": self.cost,
                "files": [{"path": "synthetic.db", "size": len(state),
                           "sha256": hashlib.sha256(state).hexdigest()}],
            }
            manifest["manifest_sha256"] = hashlib.sha256(client._encode(manifest)).hexdigest()
            self.transport.append({"event": "snapshot_result", "manifest": manifest})
            status = {
                "state": "closed", "task_id": TASK.task_id, "experiment_name": "native-test",
                "max_actions": self.max_actions, "max_api_requests": self.max_api_requests,
                "cost": self.cost, "last_successful_save_through_attempt": self.cost["action_attempts"],
                "current_state_saved": True, "score_eligible": True,
                "outcome_unknown": False, "unknown_cost": False,
            }
            write_private(self.path / "status.json", status)
            for name, rows in (("transport.jsonl", self.transport), ("actions.jsonl", self.actions)):
                fd = os.open(self.path / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "wb") as stream:
                    stream.writelines(client._encode(row) + b"\n" for row in rows)
            return manifest

        def release(self):
            assert self.closed

    original_run = controller.run_task

    def cpu_run(*args, **kwargs):
        return original_run(*args, **kwargs, _inspect=lambda unit_name, **limits: {"unit_name": unit_name})

    monkeypatch.setattr(controller, "run_task", cpu_run)
    monkeypatch.setattr(diagnostic_client, "NativeWorkerClient", DirectWorker)
    read_fd, write_fd = os.pipe()
    pending = iter([
        {"op": "dispatch", "action": DOC_ACTION},
        {"op": "dispatch", "action": COMPLETION},
        {"op": "close"},
    ])
    packets = []

    class ParentOutput(io.StringIO):
        def write(self, text):
            packet = json.loads(text)
            packets.append(packet)
            if packet["event"] in ("metadata", "reply"):
                os.write(write_fd, client._encode(next(pending)) + b"\n")
            return super().write(text)

    try:
        with os.fdopen(read_fd, "rb") as incoming:
            monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(incoming))
            monkeypatch.setattr(sys, "stdout", ParentOutput())
            configuration = {
                "task_id": TASK.task_id, "experiment_name": "native-test", "run_dir": str(run_dir),
                "max_actions": 40, "max_api_requests": 128, "rpc_timeout": 120,
                "wall_seconds": 900, "setup_seconds": 30, "cleanup_seconds": 60,
                "seed": 17, "is_policy_episode": False,
            }
            assert native._execution_main(configuration) == 0
    finally:
        os.close(write_fd)
    assert packets[-1] == {"event": "execution_closed"}
    receipt_path = run_dir / "execution-receipt.json"
    receipt_sha256 = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
    stopped_calls = []

    def stopped(parent, worker):
        assert packets[-1] == {"event": "execution_closed"}
        stopped_calls.append((parent, worker))

    monkeypatch.setattr(scorer, "_require_stopped", stopped)
    score_dir = run_dir / "score"
    score_dir.mkdir(mode=0o700)

    class Tracker:
        total_count = num_tests = 1
        success = True

    def trusted_evaluation(**arguments):
        assert stopped_calls and arguments["task_id"] == TASK.task_id
        print("hidden CPU verifier detail")
        return Tracker()

    result = scorer.score_saved_task(
        receipt_path, receipt_sha256, score_dir,
        parent_unit_name="wll-native-execution-" + "b" * 32 + ".service",
        _evaluate=trusted_evaluation)
    assert result["status"] == "scored" and result["success"] is True
    assert "hidden CPU verifier detail" not in json.dumps(result)
    assert "hidden CPU verifier detail" not in json.dumps(packets)
    assert "hidden CPU verifier detail" in (score_dir / "scoring-runtime.log").read_text()


def test_unit_commands_have_cpu_isolation_and_a_distinct_scorer_module():
    execution = native._unit_command(
        "wll.native_environment", "wll-native-execution-" + "a" * 32 + ".service",
        ["--execution-config", "{}"], seconds=900)
    scorer = native._unit_command(
        "scripts.native_appworld_scorer", "wll-native-validation-" + "b" * 32 + ".service",
        ["--receipt", "/private/execution-receipt.json"], seconds=120)
    for command in (execution, scorer):
        assert "CUDA_VISIBLE_DEVICES=" in command and "PYTHONHASHSEED=17" in command
        assert "--property=RestrictAddressFamilies=AF_UNIX" in command
        assert "--property=NoNewPrivileges=yes" in command
        assert "--property=MemoryMax=3G" in command
        assert "--property=KillMode=control-group" in command
        assert not any(value.startswith("PYTHONPATH=") for value in command)
        assert "-s" in command and "-P" in command and "-B" in command
    assert "scripts.native_appworld_scorer" not in " ".join(execution)
    assert "scripts.native_appworld_scorer" in " ".join(scorer)


def test_import_starts_no_process_or_scorer():
    import subprocess

    code = """
import subprocess, sys
def forbidden(*args, **kwargs):
    raise AssertionError("Import started an external process")
subprocess.Popen = forbidden
import wll.native_environment
assert not any(name == "appworld" or name.startswith("appworld.") for name in sys.modules)
assert "scripts.native_appworld_scorer" not in sys.modules
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_real_constructor_is_lazy_until_requested_and_forwards_configuration(tmp_path, monkeypatch):
    worker = FakeWorker(tmp_path / "native")
    scorer = FakeScorer(worker)
    calls = []

    def construct(task_id, experiment_name, path, **configuration):
        calls.append((task_id, experiment_name, path, configuration))
        return worker

    monkeypatch.setattr(native, "_NativeExecution", construct)
    world = native.NativeAppWorldEnvironment(
        TASK.task_id, "native-test", worker.path, max_actions=40, max_api_requests=128,
        is_policy_episode=False, scorer=scorer)
    assert calls[0][0:3] == (TASK.task_id, "native-test", worker.path)
    assert calls[0][3]["max_actions"] == 40 and calls[0][3]["max_api_requests"] == 128
    assert calls[0][3]["seed"] == 17
    assert world.public_metadata == METADATA
    world.close()


@pytest.mark.parametrize("configuration", [
    {"task_id": "invalid"}, {"experiment_name": "bad/name"}, {"max_actions": True},
    {"max_api_requests": 0}, {"wall_seconds": 90}, {"rpc_timeout": float("nan")},
    {"seed": -1}, {"is_policy_episode": 1}, {"run_dir": Path("relative")},
])
def test_invalid_configuration_fails_before_launch(tmp_path, configuration, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Invalid configuration launched a worker")

    monkeypatch.setattr(native, "_NativeExecution", forbidden)
    arguments = {
        "task_id": TASK.task_id, "experiment_name": "native-test", "run_dir": tmp_path / "native",
        "max_actions": 40, "max_api_requests": 128, **configuration,
    }
    with pytest.raises(ValueError):
        native.NativeAppWorldEnvironment(**arguments)
