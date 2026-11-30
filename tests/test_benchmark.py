"""Regression checks for frozen plans and complete failure/cost accounting."""

import json
import selectors
import signal
import subprocess
import sys
from dataclasses import replace

import pytest

from wll import benchmark
from wll.benchmark import build_plan, report_benchmark, run_benchmark, synthetic_demo, write_plan
from wll.model import ContextBudgetExceeded
from wll.protocol import Task, fingerprint

BACKEND = {"server_revision": "synthetic-v1"}
TASKS = [Task(f"scenario-{index}_1", f"scenario-{index}", "train", "private-task-sentinel")
         for index in range(4)]


class Model:
    model_id = "synthetic-test-model"
    max_tokens = 512
    temperature = 0.7
    timeout = 180

    def __init__(self):
        self.calls = []

    def generate(self, messages, seed):
        self.calls.append((messages, seed))
        return {"text": "increment", "prompt_tokens": 10, "completion_tokens": 2,
                "backend": BACKEND}


class World:
    def __init__(self, task, *, score=True):
        self.task, self.score = task, score
        self.value, self.closed = 0, False

    def execute(self, action):
        self.value += 1
        return "private-observation-sentinel"

    def completed(self):
        return self.value == 2

    def evaluate(self):
        return self.score

    def close(self):
        self.closed = True


def plan_for(tasks=TASKS, **kwargs):
    return build_plan([task.task_id for task in tasks], model_id=Model.model_id,
                      environment_id="synthetic-environment", expected_backend=BACKEND,
                      max_steps=2, evidence_scope="synthetic_cpu", **kwargs)


def test_json_output_is_frozen_and_matches_the_model_configuration(tmp_path):
    assert "json_output" not in plan_for()["budget"]
    plan = plan_for(prompt_version="ticket-json-v2", json_output=True)
    model = Model()
    with pytest.raises(ValueError, match="model configuration differs"):
        run_benchmark(plan, fingerprint(plan), TASKS, model, World, output=tmp_path / "mismatch")
    assert model.calls == []
    model.json_output = True
    output = tmp_path / "json-output"
    report = run_benchmark(plan, fingerprint(plan), TASKS, model, World, output=output)
    assert report == report_benchmark(output)
    assert json.loads((output / "plan.json").read_text())["budget"]["json_output"] is True


def test_context_preparation_requires_a_matching_frozen_model_configuration(tmp_path):
    from wll.prompt_context import CONTEXT_POLICY

    model = Model()
    model.context_policy = CONTEXT_POLICY
    model.context_tokens = 16384
    output = tmp_path / "unregistered-context"
    with pytest.raises(ValueError, match="model context configuration differs"):
        run_benchmark(plan_for(), fingerprint(plan_for()), TASKS, model, World, output=output)
    assert model.calls == []
    assert not output.exists()
    context = {"policy": CONTEXT_POLICY, "context_tokens": 16384,
               "reserved_generation_tokens": 512}
    plan = plan_for(context_management=context)
    model.context_tokens = 8192
    with pytest.raises(ValueError, match="model context configuration differs"):
        run_benchmark(plan, fingerprint(plan), TASKS, model, World, output=output)
    assert model.calls == []
    assert not output.exists()


@pytest.mark.parametrize("value", [None, 0, 1, "true"])
def test_json_output_rejects_non_boolean_settings(value):
    with pytest.raises(ValueError, match="must be a boolean"):
        plan_for(prompt_version="ticket-json-v2", json_output=value)


def test_json_output_requires_the_ticket_json_protocol():
    with pytest.raises(ValueError, match="ticket tool protocol"):
        plan_for(json_output=True)


def test_comparison_requires_an_explicit_partition_and_has_no_calibration_gate(tmp_path):
    tasks = [replace(task, split="test") for task in TASKS]
    with pytest.raises(ValueError, match="requires train"):
        plan_for(tasks, split="test")
    plan = plan_for(tasks, split="test", purpose="first_attempt_comparison")
    output = tmp_path / "comparison"
    report = run_benchmark(plan, fingerprint(plan), tasks, Model(), World, output=output)
    assert report["calibration_gate"]["status"] == "not_applicable"
    assert report["calibration_gate"]["reasons"] == []
    assert report["evidence_scope"] == "synthetic_cpu"
    assert report == report_benchmark(output)


def test_workflow_memory_is_frozen_triggered_from_observations_and_costed(tmp_path):
    class Memory:
        bank_sha256 = "a" * 64

        def __init__(self):
            self.observations = []

        def registration(self):
            return {"schema_version": 1, "token_unit": "utf8_bytes"}

        def retrieve(self, observation):
            self.observations.append(observation)
            text = "memory-private-sentinel" if observation else None
            return {
                "text": text, "query_tokens": len(observation), "returned_tokens": len(text or ""),
                "candidate_ids": ["candidate-1"] if text else [],
            }

    memory, model = Memory(), Model()
    identity = {"bank_sha256": memory.bank_sha256, "registration": memory.registration()}
    plan = plan_for(workflow_memory=identity)
    output = tmp_path / "memory"
    report = run_benchmark(
        plan, fingerprint(plan), TASKS, model, World, output=output, memory=memory,
    )
    assert memory.observations == ["", "private-observation-sentinel"] * 4
    assert model.calls[1][0][-1]["content"].endswith("memory-private-sentinel")
    assert model.calls[0][0][-1]["content"].endswith("private-observation-sentinel")
    cost = report["cost"]["workflow_memory"]
    assert cost["lookup_calls"] == cost["returned_calls"] == 8
    assert cost["triggered_calls"] == 4 and cost["cost_complete"] is True
    assert cost["known_returned_tokens"] == 4 * len("memory-private-sentinel")
    assert "memory-private-sentinel" not in json.dumps(report)
    assert report == report_benchmark(output)
    with pytest.raises(ValueError, match="workflow memory"):
        run_benchmark(plan, fingerprint(plan), TASKS, Model(), World, output=tmp_path / "absent")


def test_failed_workflow_memory_keeps_pending_and_known_costs_visible(tmp_path):
    class Memory:
        bank_sha256 = "b" * 64

        def registration(self):
            return {"token_unit": "utf8_bytes"}

        def retrieve(self, observation):
            raise RuntimeError("memory transport failed")

    memory = Memory()
    plan = plan_for(workflow_memory={
        "bank_sha256": memory.bank_sha256, "registration": memory.registration(),
    })
    report = run_benchmark(
        plan, fingerprint(plan), TASKS, Model(), World,
        output=tmp_path / "failed-memory", memory=memory,
    )
    assert report["infrastructure_errors"] == report["unknown_outcomes"] == 4
    assert report["cost"]["generation_calls"] == 0
    assert report["cost"]["workflow_memory"]["failed_calls"] == 4
    assert report["cost"]["workflow_memory"]["cost_complete"] is False


def test_demo_uses_the_cli_and_marks_all_outcomes_as_harness_evidence(tmp_path):
    output = tmp_path / "demo"
    command = [sys.executable, "-m", "wll.cli", "benchmark-demo", "--output", str(output)]
    completed = subprocess.run(command, check=True, text=True, capture_output=True)
    report = json.loads(completed.stdout)
    assert report == report_benchmark(output)
    assert report["evidence_scope"] == "synthetic_cpu"
    assert report["calibration_gate"]["status"] == "harness_only"
    assert report["scheduled"] == 5 and report["completed"] == 4
    assert report["successes"] == 1 and report["known_failures"] == 3
    assert report["infrastructure_errors"] == report["unknown_outcomes"] == 1
    assert report["false_completion_count"] == 1
    assert report["success_rate_all_scheduled"] is None
    assert report["cost"]["generation_calls"] == 7
    assert report["cost"]["known_prompt_tokens"] == 60
    assert not report["cost"]["token_cost_complete"]
    assert report["cost"]["evaluation_calls"] == 4
    assert output.stat().st_mode & 0o777 == 0o700
    assert (output / "episodes.jsonl").stat().st_mode & 0o777 == 0o600


def test_environment_costs_and_receipts_are_durable_without_exposing_private_content(tmp_path):
    class NativeCostWorld(World):
        @property
        def cost_summary(self):
            return {
                "worker_cost": {"action_attempts": 2, "api_invocations": 2,
                                "upstream_requests": 3},
                "worker_cost_complete": True,
                "execution_close_seconds": 0.5, "validation_seconds": 0.25,
            }

        @property
        def execution_receipt_binding(self):
            return {"path": "/private/native-receipt-sentinel", "sha256": "a" * 64}

    plan = plan_for()
    output = tmp_path / "native-cost"
    report = run_benchmark(plan, fingerprint(plan), TASKS, Model(), NativeCostWorld, output=output)
    assert report["cost"]["known_native_api_invocations"] == 8
    assert report["cost"]["known_native_upstream_requests"] == 12
    assert report["cost"]["native_worker_cost_complete"] is True
    assert report["cost"]["observed_environment_closure_seconds"] == 2
    assert report["cost"]["observed_environment_validation_seconds"] == 1
    assert "native-receipt-sentinel" in (output / "events.jsonl").read_text()
    assert "native-receipt-sentinel" not in json.dumps(report)
    assert report == report_benchmark(output)


@pytest.mark.parametrize("changes", [
    {"task_ids": ["scenario-0_1", "scenario-0_1"]},
    {"excluded_scenarios": ["scenario-0"]},
    {"seeds": [17, 17]},
    {"split": "test_normal"},
    {"expected_backend": {}},
    {"max_steps": 0},
    {"min_success_rate": 0.9, "max_success_rate": 0.1},
])
def test_plan_rejects_leakage_and_unfrozen_or_invalid_configuration(changes):
    kwargs = {"task_ids": [task.task_id for task in TASKS], "model_id": Model.model_id,
              "environment_id": "environment", "expected_backend": BACKEND, **changes}
    with pytest.raises(ValueError):
        build_plan(**kwargs)


def test_plan_write_is_exclusive_and_changed_hash_fails_before_creating_run(tmp_path):
    plan = plan_for()
    path = tmp_path / "plan.json"
    digest = write_plan(path, plan)
    with pytest.raises(FileExistsError):
        write_plan(path, plan)
    plan["budget"]["max_steps"] += 1
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="hash"):
        run_benchmark(plan, digest, TASKS, Model(), World, output=output)
    assert not output.exists()


def test_optional_source_identity_is_bound_before_dispatch_and_in_saved_reports(tmp_path):
    source = {
        "code_sha256": benchmark.execution_source_sha256(),
        "entrypoint_sha256": "a" * 64,
    }
    assert "source_identity" not in plan_for()
    plan = plan_for(source_identity=source)
    output = tmp_path / "source-bound"
    report = run_benchmark(plan, fingerprint(plan), TASKS, Model(), World, output=output)
    assert report == report_benchmark(output)
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["code_sha256"] == plan["source_identity"]["code_sha256"]
    manifest["code_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="frozen source"):
        report_benchmark(output)


def test_changed_source_refuses_before_output_or_model_call(tmp_path):
    plan = plan_for(source_identity={"code_sha256": "0" * 64, "entrypoint_sha256": "a" * 64})
    model = Model()
    output = tmp_path / "stale-source"
    with pytest.raises(ValueError, match="frozen source"):
        run_benchmark(plan, fingerprint(plan), TASKS, model, World, output=output)
    assert model.calls == [] and not output.exists()


@pytest.mark.parametrize("source", [
    {}, {"code_sha256": "a" * 64},
    {"code_sha256": "a" * 64, "entrypoint_sha256": "bad"},
    {"code_sha256": "A" * 64, "entrypoint_sha256": "b" * 64},
    {"code_sha256": "a" * 64, "entrypoint_sha256": "b" * 64, "extra": True},
])
def test_source_identity_requires_exact_frozen_digests(source):
    with pytest.raises(ValueError, match="source identity"):
        plan_for(source_identity=source)


def test_every_seed_gets_a_fresh_world_and_report_omits_private_content(tmp_path):
    plan, worlds = plan_for(seeds=[17, 29]), []

    def factory(task):
        world = World(task)
        worlds.append(world)
        return world

    output = tmp_path / "run"
    report = run_benchmark(plan, fingerprint(plan), TASKS, Model(), factory, output=output)
    assert report["first_attempts"] == report["successes"] == 8
    assert report["recovered_suffixes"] == report["cost"]["replayed_steps"] == 0
    assert len(worlds) == 8 and all(world.closed and world.value == 2 for world in worlds)
    assert report == report_benchmark(output)
    rendered = json.dumps(report)
    for private in ("private-task-sentinel", "private-observation-sentinel", "scenario-0_1"):
        assert private not in rendered


def test_failed_generation_keeps_returned_cost_and_does_not_retry_the_attempt(tmp_path):
    class Broken(Model):
        def generate(self, messages, seed):
            if len(self.calls) == 1:
                self.calls.append((messages, seed))
                raise ConnectionError("private-transport-detail")
            return super().generate(messages, seed)

    tasks, worlds = TASKS[:2], []
    plan = plan_for(tasks)

    def factory(task):
        world = World(task)
        worlds.append(world)
        return world

    report = run_benchmark(plan, fingerprint(plan), tasks, Broken(), factory,
                           output=tmp_path / "run")
    assert report["attempted"] == 2 and report["completed"] == 1
    assert report["infrastructure_errors"] == report["unknown_outcomes"] == 1
    assert report["cost"]["known_prompt_tokens"] == 30
    assert report["cost"]["generation_calls"] == 4
    assert report["cost"]["generation_failures"] == 1
    assert not report["cost"]["token_cost_complete"]
    assert report["success_rate_all_scheduled"] is None
    assert all(world.closed for world in worlds)
    assert "private-transport-detail" not in json.dumps(report)


def test_backend_drift_is_costed_and_aborts_before_executing_the_response(tmp_path):
    class Drift(Model):
        def generate(self, messages, seed):
            result = super().generate(messages, seed)
            if len(self.calls) == 2:
                result["backend"] = {"server_revision": "changed"}
            return result

    tasks = TASKS[:1]
    plan, world = plan_for(tasks), World(tasks[0])
    report = run_benchmark(plan, fingerprint(plan), tasks, Drift(), lambda _: world,
                           output=tmp_path / "run")
    assert world.value == 1 and world.closed
    assert report["unknown_outcomes"] == 1
    assert report["cost"]["generation_returns"] == 2
    assert report["cost"]["known_prompt_tokens"] == 20
    assert report["cost"]["generated_steps"] == 1
    assert report["cost"]["token_cost_complete"]


@pytest.mark.parametrize("dispatched", [False, True, None])
def test_context_admission_stop_retains_score_and_distinguishes_dispatch_cost(tmp_path, dispatched):
    class Rejected(Model):
        def generate(self, messages, seed):
            raise ContextBudgetExceeded(request_dispatched=dispatched)

    tasks = TASKS[:1]
    plan = plan_for(tasks)
    report = run_benchmark(plan, fingerprint(plan), tasks, Rejected(),
                           lambda task: World(task, score=False), output=tmp_path / "run")
    assert report["completed"] == report["known_failures"] == 1
    assert report["unknown_outcomes"] == report["infrastructure_errors"] == 0
    assert report["cost"]["generation_rejections"] == 1
    assert report["cost"]["token_cost_complete"] is (dispatched is False)
    assert report["diagnostics"]["terminations"] == {"context_budget": 1}
    directory = tmp_path / "run"
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
    for event in events:
        if event["event"] == "generation_rejected":
            for key in ("request_dispatched", "usage", "usage_complete"):
                event.pop(key, None)
    (directory / "events.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
    historical = report_benchmark(directory)
    assert historical["cost"]["token_cost_complete"] is False
    assert historical["completed"] == historical["known_failures"] == 1


def test_explicit_failure_declaration_is_counted_without_a_false_completion(tmp_path):
    class Failure(Model):
        def generate(self, messages, seed):
            result = super().generate(messages, seed)
            result["text"] = 'apis.supervisor.complete_task(status="fail")'
            return result

    tasks = TASKS[:1]
    plan = plan_for(tasks)
    report = run_benchmark(
        plan, fingerprint(plan), tasks, Failure(),
        lambda task: World(task, score=False), output=tmp_path / "run")
    assert report["known_failures"] == 1
    assert report["model_reported_complete"] == 1
    assert report["false_completion_count"] == 0
    assert report["diagnostics"]["explicit_failure_declarations"] == 1


def test_process_interruption_preserves_unknowns_and_unstarted_tasks(tmp_path):
    class Interrupted(Model):
        def generate(self, messages, seed):
            raise KeyboardInterrupt()

    output = tmp_path / "run"
    plan = plan_for()
    with pytest.raises(KeyboardInterrupt):
        run_benchmark(plan, fingerprint(plan), TASKS, Interrupted(), World, output=output)
    report = report_benchmark(output)
    assert report["run_status"] == "interrupted"
    assert report["unknown_outcomes"] == 4 and report["unstarted"] == 3
    assert report["interrupted_attempts"] == 1
    assert report["cost"]["generation_failures"] == 1
    assert report["success_rate_all_scheduled"] is None
    assert not report["cost"]["token_cost_complete"]


def test_interrupt_after_episode_write_preserves_an_uncommitted_unknown(tmp_path, monkeypatch):
    append = benchmark._append

    def append_then_interrupt(stream, value):
        append(stream, value)
        if "episode" in value:
            raise KeyboardInterrupt()

    monkeypatch.setattr(benchmark, "_append", append_then_interrupt)
    output = tmp_path / "run"
    tasks = TASKS[:1]
    plan = plan_for(tasks)
    with pytest.raises(KeyboardInterrupt):
        run_benchmark(plan, fingerprint(plan), tasks, Model(), World, output=output)
    report = report_benchmark(output)
    assert report["run_status"] == "interrupted"
    assert report["uncommitted_episodes"] == report["unknown_outcomes"] == 1
    assert report["completed"] == report["successes"] == 0
    assert report["success_rate_all_scheduled"] is None
    assert report["cost"]["known_prompt_tokens"] == 20
    assert report["cost"]["evaluation_calls"] == 1
    episodes = output / "episodes.jsonl"
    episodes.write_text(episodes.read_text() * 2)
    with pytest.raises(ValueError, match="duplicated"):
        report_benchmark(output)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX process termination semantics")
def test_sigterm_during_evaluation_preserves_the_started_call(tmp_path):
    output = tmp_path / "run"
    source = """
import signal
import sys

from wll.benchmark import build_plan, run_benchmark
from wll.protocol import Task, fingerprint

backend = {"kind": "synthetic_cpu"}
task = Task("synthetic-blocked_1", "synthetic-blocked", "train", "synthetic task")
plan = build_plan(
    [task.task_id], model_id="synthetic-model", environment_id="synthetic-world",
    expected_backend=backend, max_steps=1, evidence_scope="synthetic_cpu")

class Model:
    model_id = plan["model_id"]
    max_tokens = plan["budget"]["max_tokens"]
    temperature = plan["budget"]["temperature"]
    timeout = plan["budget"]["request_timeout"]

    def generate(self, messages, seed):
        return {"text": "increment", "prompt_tokens": 10, "completion_tokens": 2,
                "backend": backend}

class World:
    def __init__(self, task):
        pass

    def execute(self, action):
        return "synthetic observation"

    def completed(self):
        return False

    def evaluate(self):
        print("evaluation-entered", flush=True)
        signal.pause()

    def close(self):
        pass

run_benchmark(plan, fingerprint(plan), [task], Model(), World, output=sys.argv[1])
"""
    with subprocess.Popen(
        [sys.executable, "-c", source, str(output)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    ) as process:
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                assert selector.select(timeout=10), "evaluation did not start"
                assert process.stdout.readline().strip() == "evaluation-entered"
            process.send_signal(signal.SIGTERM)
            _, errors = process.communicate(timeout=5)
            assert process.returncode == -signal.SIGTERM, errors
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
    report = report_benchmark(output)
    assert report["run_status"] == "interrupted"
    assert report["unknown_outcomes"] == 1
    assert report["cost"]["evaluation_calls"] == 1
    assert report["cost"]["pending_evaluation_calls"] == 1
    assert report["cost"]["evaluation_failures"] == 0
    assert report["cost"]["evaluation_call_accounting_complete"]
    assert report["cost"]["observed_evaluation_seconds"] == 0


def test_legacy_journals_keep_scores_and_mark_unfinished_evaluation_accounting(tmp_path):
    output = tmp_path / "run"
    expected = synthetic_demo(output)
    manifest_path = output / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest.pop("journal_version")
    manifest_path.write_text(json.dumps(manifest))
    events_path = output / "events.jsonl"
    events = [json.loads(line) for line in events_path.read_text().splitlines()]
    events[0].pop("journal_version")
    events = [event for event in events if event["event"] != "evaluation_started"]
    events_path.write_text("".join(json.dumps(event) + "\n" for event in events))
    report = report_benchmark(output)
    assert report["successes"] == expected["successes"]
    assert report["cost"]["evaluation_calls"] == expected["cost"]["evaluation_calls"]
    assert report["cost"]["evaluation_call_accounting_complete"]
    events_path.write_text("".join(json.dumps(event) + "\n" for event in events[:-1]))
    assert not report_benchmark(output)["cost"]["evaluation_call_accounting_complete"]


def test_calibration_gate_requires_a_terminal_study_record(tmp_path):
    plan = plan_for()
    plan["evidence_scope"] = "real_model"
    output = tmp_path / "run"
    report = run_benchmark(
        plan, fingerprint(plan), TASKS, Model(),
        lambda task: World(task, score=task in TASKS[:2]), output=output)
    assert report["calibration_gate"]["status"] == "passed"
    path = output / "events.jsonl"
    rows = path.read_text().splitlines()
    assert json.loads(rows[-1])["event"] == "study_finished"
    path.write_text("\n".join(rows[:-1]) + "\n")
    report = report_benchmark(output)
    assert report["unknown_outcomes"] == 0
    assert report["success_rate_all_scheduled"] == 0.5
    assert report["calibration_gate"]["status"] == "not_evaluable"
    assert "study_incomplete" in report["calibration_gate"]["reasons"]


def test_changed_episode_and_truncated_journal_fail_closed(tmp_path):
    output = tmp_path / "run"
    synthetic_demo(output)
    path = output / "episodes.jsonl"
    raw = path.read_text()
    rows = [json.loads(line) for line in raw.splitlines()]
    rows[0]["episode"]["success"] = False
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="provenance"):
        report_benchmark(output)
    path.write_text(raw)
    events = output / "events.jsonl"
    events.write_text(events.read_text()[:-1])
    with pytest.raises(ValueError, match="truncated"):
        report_benchmark(output)
