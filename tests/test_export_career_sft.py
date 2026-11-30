"""CPU fixtures validate replay and provenance handling without model measurements."""

import json
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from scripts import export_career_sft as exporter
from scripts.inspect_training_assets import file_sha256
from wll import ticket_workflow
from wll.benchmark import build_plan, report_benchmark, run_benchmark
from wll.prompts import SYSTEMS
from wll.protocol import Task, fingerprint
from wll.runner import ReplayMismatch
from wll.storage import atomic_json
from wll.ticket_workflow import (
    TicketDemoModel,
    TicketEnvironment,
    calibration_registration,
    calibration_tasks,
)


@pytest.fixture
def collection(tmp_path, request):
    class FixtureModel(TicketDemoModel):
        # This CPU fixture exercises the collector's schema checks.
        backend = {"model_repo": "Qwen/Qwen3.5-9B", "plan_sha256": "a" * 64,
                   "gpu_uuid": "CPU-fixture", "purpose": "synthetic_cpu_harness"}

    model = FixtureModel()
    registration = calibration_registration()
    tasks = list(calibration_tasks())
    plan = build_plan(
        [task.task_id for task in tasks], model_id=model.model_id,
        environment_id=registration["environment_id"], expected_backend=model.backend,
        max_steps=24, temperature=model.temperature, request_timeout=model.timeout,
        prompt_version=getattr(request, "param", "ticket-json-v1"),
        excluded_scenarios=("dev-fixture", "test-fixture"))
    run = tmp_path / "run"
    run_benchmark(
        plan, fingerprint(plan), tasks, model,
        lambda task: TicketEnvironment(task, **registration["budgets"]), output=run)
    split = {
        "task_ids": plan["task_ids"], "seeds": plan["seeds"],
        "allowed_train_scenarios": sorted({task.scenario_id for task in tasks}),
        "excluded_dev_scenarios": ["dev-fixture"], "excluded_test_scenarios": ["test-fixture"],
    }
    environment = tmp_path / "environment.json"
    split_path = tmp_path / "split.json"
    gpu = tmp_path / "gpu.json"
    atomic_json(environment, registration)
    atomic_json(split_path, split)
    atomic_json(gpu, {"observed_process_seconds": 1, "plan_sha256": "a" * 64,
                     "gpu": {"gpu_uuid": "CPU-fixture"}, "status": "service_closed"})
    return run, environment, split_path, gpu


def export_collection(collection, output):
    run, environment, split, gpu = collection
    return exporter.export(
        run, environment, split, file_sha256(split), output, gpu_receipt=gpu)


def read_evidence(output):
    path = output / "replay-evidence.json"
    assert path.stat().st_mode & 0o777 == 0o600
    assert output.stat().st_mode & 0o777 == 0o700
    return json.loads(path.read_text())


def test_frozen_suite_subset_exports_with_its_predeclared_scenario_roles(tmp_path):
    from wll.ticket_suite import suite_registration, suite_tasks

    class FixtureModel(TicketDemoModel):
        backend = {
            "model_repo": "Qwen/Qwen3.5-9B", "plan_sha256": "a" * 64,
            "gpu_uuid": "CPU-fixture", "purpose": "synthetic_cpu_harness",
        }

    registration = suite_registration(wall_seconds=60)
    tasks = [suite_tasks("train")[0]]
    model = FixtureModel()
    split = {
        "suite_sha256": fingerprint(registration),
        "task_ids": [task.task_id for task in tasks], "seeds": [17],
        "allowed_train_scenarios": registration["partitions"]["train"]["scenario_ids"],
        "excluded_dev_scenarios": registration["partitions"]["dev"]["scenario_ids"],
        "excluded_test_scenarios": registration["partitions"]["test"]["scenario_ids"],
    }
    environment, split_path, gpu = (
        tmp_path / "environment.json", tmp_path / "split.json", tmp_path / "gpu.json",
    )
    atomic_json(environment, registration)
    atomic_json(split_path, split)
    atomic_json(gpu, {
        "observed_process_seconds": 1, "plan_sha256": "a" * 64,
        "gpu": {"gpu_uuid": "CPU-fixture"}, "status": "service_closed",
    })
    plan = build_plan(
        split["task_ids"], model_id=model.model_id, environment_id=registration["environment_id"],
        expected_backend=model.backend, max_steps=24, temperature=model.temperature,
        request_timeout=model.timeout, prompt_version="ticket-json-v1",
        excluded_scenarios=split["excluded_dev_scenarios"] + split["excluded_test_scenarios"],
    )
    run = tmp_path / "run"
    report = run_benchmark(
        plan, fingerprint(plan), tasks, model,
        lambda task: TicketEnvironment(task, **registration["budgets"]), output=run,
    )
    assert report["successes"] == 1
    output = tmp_path / "export"
    receipt = exporter.export(
        run, environment, split_path, file_sha256(split_path), output, gpu_receipt=gpu,
    )
    assert receipt["verified_first_attempts"] == 1
    evidence = read_evidence(output)
    assert evidence["source_cost"]["replay_generations"] == 0
    assert evidence["attempts"][0]["observation_equality"] is True
    manifest = json.loads((output / "data-manifest.json").read_text())
    assert manifest["allowed_train_scenarios"] == split["allowed_train_scenarios"]
    assert manifest["excluded_test_scenarios"] == split["excluded_test_scenarios"]
    changed = {**split, "suite_sha256": "b" * 64}
    atomic_json(split_path, changed)
    with pytest.raises(ValueError, match="frozen ticket suite"):
        exporter.export(
            run, environment, split_path, file_sha256(split_path), tmp_path / "changed",
            gpu_receipt=gpu,
        )


def test_historical_collection_report_remains_unchanged_during_export_and_audit(collection, tmp_path):
    from scripts.audit_career_data import audit_export

    run = collection[0]
    report_path = run / "report.json"
    historical = json.loads(report_path.read_text())
    historical["cost"].pop("generation_usage_accounting")
    historical["cost"]["interpretation"] = (
        "Returned-response tokens include failed attempts. Missing responses "
        "have unknown token cost. Execution requests count action dispatches. "
        "Pending evaluations have unknown latency. "
        "Native worker counts and closure receipts come from private journals. "
        "Resource costs are caller-supplied receipts."
    )
    report_path.write_text(json.dumps(historical))
    before = {path: path.read_bytes() for path in run.iterdir() if path.is_file()}
    output = tmp_path / "legacy-export"
    receipt = export_collection(collection, output)
    assert receipt["verified_first_attempts"] == 8
    evidence = read_evidence(output)
    assert evidence["source_cost"]["benchmark"]["generation_usage_accounting"] == 2
    audited = audit_export(output, source_run=run)
    assert audited["status"] == "passed" and audited["checks"]["frozen_source"] is True
    assert {path: path.read_bytes() for path in before} == before


@pytest.mark.parametrize("collection", ["ticket-json-v1", "ticket-json-v2"], indirect=True)
def test_export_replays_complete_workflows_and_keeps_validation_outside_messages(
    tmp_path, collection,
):
    run, environment, split, gpu = collection
    output = tmp_path / "export"
    receipt = export_collection(collection, output)
    rows = [json.loads(line) for line in (output / "rows.jsonl").read_text().splitlines()]
    manifest = json.loads((output / "data-manifest.json").read_text())
    proof = json.loads((output / "replay-proof.json").read_text())
    evidence = read_evidence(output)
    plan = json.loads((run / "plan.json").read_text())
    assert all(row["messages"][0]["content"] == SYSTEMS[plan["budget"]["prompt_version"]]
               for row in rows)
    assert receipt["verified_first_attempts"] == 8
    assert receipt["rows"] == len(rows) > 40
    assert proof["observation_equality"] and proof["model_calls"] == 0
    assert manifest["source_cost"]["replay_episodes"] == 8
    assert manifest["source_cost"]["replay_completed_episodes"] == 8
    assert manifest["source_cost"]["replay_failed_episodes"] == 0
    assert manifest["source_cost"]["replay_interrupted_episodes"] == 0
    assert manifest["source_cost"]["replay_cost_complete"] is True
    assert manifest["source_cost"]["replay_tool_calls"] > 40
    assert manifest["source_cost"]["replay_validation_calls"] == 8
    assert manifest["source_cost"]["dataset_validation_calls"] == 1
    assert manifest["source_cost"]["dataset_validation_seconds"] > 0
    assert manifest["source_cost"]["replay_setup_seconds"] > 0
    assert manifest["source_cost"]["replay_cleanup_seconds"] > 0
    assert manifest["source_cost"] == evidence["source_cost"]
    assert evidence["status"] == "complete" and evidence["validated_success"] is True
    assert manifest["source_identity"] == proof["source_identity"] == evidence["source_identity"]
    assert manifest["source_identity"]["gpu_receipt_sha256"] == file_sha256(gpu)
    assert manifest["source_identity"]["benchmark_files_sha256"]["report.json"] == file_sha256(
        run / "report.json")
    assert manifest["source_identity"]["benchmark_files_sha256"]["plan.json"] == file_sha256(
        run / "plan.json")
    assert manifest["replay_evidence_sha256"] == file_sha256(output / "replay-evidence.json")
    assert proof["replay_evidence_sha256"] == manifest["replay_evidence_sha256"]
    assert len(evidence["attempts"]) == 8
    assert all(attempt["observation_equality"] is True and attempt["independent_success"] is True
               for attempt in evidence["attempts"])
    assert "benchmark_report_sha256" not in json.dumps([row["messages"] for row in rows])
    assert "source_identity" not in json.dumps([row["messages"] for row in rows])
    assert all(row["source_experience_id"] is None for row in rows)
    assert all(row["target_selection"] == "exclude_observed_errors_v2" for row in rows)
    with pytest.raises(FileExistsError):
        export_collection(collection, output)


def test_export_rejects_changed_split_and_unclosed_source_before_creating_output(
    tmp_path, collection,
):
    run, environment, split, gpu = collection
    output = tmp_path / "invalid-export"
    with pytest.raises(ValueError, match="scenario split changed"):
        exporter.export(run, environment, split, "b" * 64, output, gpu_receipt=gpu)
    atomic_json(gpu, {"observed_process_seconds": 1, "plan_sha256": "a" * 64,
                     "gpu": {"gpu_uuid": "CPU-fixture"}, "status": "ready"})
    with pytest.raises(ValueError, match="closed source GPU"):
        export_collection(collection, output)
    assert not output.exists()


def test_replay_mismatch_preserves_failed_costs_and_source_across_fresh_output_rerun(
    tmp_path, collection, monkeypatch,
):
    worlds = []

    class MismatchEnvironment(TicketEnvironment):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            worlds.append(self)

        def execute(self, action):
            observation = super().execute(action)
            if len(worlds) == 2 and self.cost_summary["actions_received"] == 3:
                return observation + "private-mismatched-observation"
            return observation

    output = tmp_path / "failed-export"
    with monkeypatch.context() as patch:
        patch.setattr(exporter, "TicketEnvironment", MismatchEnvironment)
        with pytest.raises(ReplayMismatch):
            export_collection(collection, output)
    evidence = read_evidence(output)
    assert evidence["status"] == "failed" and evidence["validated_success"] is False
    assert evidence["phase"] == "replay"
    first, failed = evidence["attempts"]
    assert first["status"] == "complete" and failed["status"] == "failed"
    assert failed["failure_kind"] == "observation_mismatch"
    assert failed["observation_equality"] is False
    assert failed["observations_checked"] == failed["cost"]["actions_received"] == 3
    assert failed["cost"]["cleanup_verified"] is True
    assert failed["cost"]["validation_calls"] == 0
    assert failed["elapsed_seconds"] > 0
    assert evidence["source_cost"]["replay_episodes"] == 2
    assert evidence["source_cost"]["replay_completed_episodes"] == 1
    assert evidence["source_cost"]["replay_failed_episodes"] == 1
    assert evidence["source_cost"]["replay_tool_calls"] == sum(
        world.cost_summary["tool_calls"] for world in worlds)
    assert evidence["source_cost"]["replay_actions"] == sum(
        world.cost_summary["actions_received"] for world in worlds)
    assert evidence["source_cost"]["replay_execution_attempts"] == (
        evidence["source_cost"]["replay_actions"])
    assert evidence["source_cost"]["replay_validation_calls"] == 1
    assert evidence["source_cost"]["replay_infrastructure_errors"] == 0
    assert evidence["source_cost"]["replay_generations"] == 0
    assert "private-mismatched-observation" not in json.dumps(evidence)
    assert not (output / "data-manifest.json").exists()
    assert not (output / "replay-proof.json").exists()
    assert not (output / "rows.jsonl").exists()
    before_rerun = (output / "replay-evidence.json").read_bytes()
    with pytest.raises(FileExistsError):
        export_collection(collection, output)
    fresh = tmp_path / "fresh-export"
    export_collection(collection, fresh)
    assert (output / "replay-evidence.json").read_bytes() == before_rerun
    fresh_evidence = read_evidence(fresh)
    assert fresh_evidence["status"] == "complete"
    assert fresh_evidence["source_identity"] == evidence["source_identity"]
    assert failed["source_episode_hash"] == fresh_evidence["attempts"][1]["source_episode_hash"]


@pytest.mark.parametrize("failure_type", [TimeoutError, KeyboardInterrupt, SystemExit])
def test_replay_validation_failure_or_interruption_keeps_attempted_costs(
    tmp_path, collection, monkeypatch, failure_type,
):
    original_validate = ticket_workflow._validate_database
    validations = 0

    def failing_validate(*args, **kwargs):
        nonlocal validations
        validations += 1
        if validations == 2:
            raise failure_type("private-verifier-detail")
        return original_validate(*args, **kwargs)

    monkeypatch.setattr(ticket_workflow, "_validate_database", failing_validate)
    output = tmp_path / "validation-failure"
    expected_error = (
        ticket_workflow.TicketEnvironmentScoringError if failure_type is TimeoutError
        else failure_type)
    with pytest.raises(expected_error):
        export_collection(collection, output)
    evidence = read_evidence(output)
    interrupted = failure_type in (KeyboardInterrupt, SystemExit)
    expected_status = "interrupted" if interrupted else "failed"
    assert evidence["status"] == expected_status and evidence["validated_success"] is False
    first, failed = evidence["attempts"]
    assert first["status"] == "complete" and failed["status"] == expected_status
    assert failed["observation_equality"] is True
    assert failed["independent_success"] is None
    assert failed["cost"]["validation_calls"] == 1
    assert failed["cost"]["validation_seconds"] > 0
    assert failed["cost"]["validation_status"] == "unknown"
    assert failed["cost"]["outcome_unknown"] is True
    assert failed["cost"]["cleanup_verified"] is True
    assert evidence["source_cost"]["replay_episodes"] == 2
    assert evidence["source_cost"]["replay_completed_episodes"] == 1
    assert evidence["source_cost"]["replay_interrupted_episodes"] == int(interrupted)
    assert evidence["source_cost"]["replay_failed_episodes"] == int(not interrupted)
    assert evidence["source_cost"]["replay_infrastructure_errors"] == int(not interrupted)
    assert evidence["source_cost"]["replay_validation_calls"] == 2
    assert evidence["source_cost"]["replay_evaluation_failures"] == 1
    assert evidence["source_cost"]["replay_pending_evaluations"] == 0
    assert evidence["source_cost"]["replay_validation_seconds"] == sum(
        attempt["cost"]["validation_seconds"] for attempt in evidence["attempts"])
    assert evidence["source_identity"]["gpu_receipt_sha256"] == file_sha256(collection[3])
    assert "private-verifier-detail" not in json.dumps(evidence)
    assert not (output / "data-manifest.json").exists()
    assert not (output / "replay-proof.json").exists()


def test_equal_replay_observations_require_independent_final_success(
    tmp_path, collection, monkeypatch,
):
    original_validate = ticket_workflow._validate_database
    validations = 0

    def unsuccessful_validate(*args, **kwargs):
        nonlocal validations
        validations += 1
        return False if validations == 2 else original_validate(*args, **kwargs)

    monkeypatch.setattr(ticket_workflow, "_validate_database", unsuccessful_validate)
    output = tmp_path / "independent-failure"
    with pytest.raises(ValueError, match="independently validate"):
        export_collection(collection, output)
    evidence = read_evidence(output)
    failed = evidence["attempts"][1]
    assert failed["observation_equality"] is True
    assert failed["independent_success"] is False
    assert failed["failure_kind"] == "independent_validation"
    assert failed["cost"]["validation_status"] == "scored"
    assert evidence["source_cost"]["replay_failed_episodes"] == 1
    assert evidence["source_cost"]["replay_infrastructure_errors"] == 0
    assert not (output / "data-manifest.json").exists()


@pytest.mark.parametrize("failure_type", [ValueError, KeyboardInterrupt])
def test_dataset_validation_failure_keeps_all_replay_evidence_without_success_manifest(
    tmp_path, collection, monkeypatch, failure_type,
):
    def failing_validate(*args, **kwargs):
        raise failure_type("private-dataset-validation-detail")

    monkeypatch.setattr(exporter, "validate_dataset", failing_validate)
    output = tmp_path / "dataset-validation-failure"
    with pytest.raises(failure_type):
        export_collection(collection, output)
    evidence = read_evidence(output)
    expected_status = "interrupted" if failure_type is KeyboardInterrupt else "failed"
    assert evidence["status"] == expected_status and evidence["validated_success"] is False
    assert evidence["dataset_validation_status"] == expected_status
    assert evidence["source_cost"]["replay_episodes"] == 8
    assert evidence["source_cost"]["replay_completed_episodes"] == 8
    assert evidence["source_cost"]["replay_validation_calls"] == 8
    assert evidence["source_cost"]["replay_tool_calls"] > 40
    assert evidence["source_cost"]["dataset_validation_calls"] == 1
    assert evidence["source_cost"]["dataset_validation_seconds"] > 0
    assert evidence["source_identity"]["gpu_receipt_sha256"] == file_sha256(collection[3])
    assert not (output / "data-manifest.json").exists()
    assert not (output / "replay-proof.json").exists()
    assert "private-dataset-validation-detail" not in json.dumps(evidence)
    assert "private-dataset-validation-detail" not in (output / "rows.jsonl").read_text()


@pytest.mark.parametrize("seconds", [-1, True, "1", None, float("nan"), float("inf")])
def test_source_gpu_cost_requires_finite_nonnegative_number_before_replay(
    tmp_path, collection, seconds,
):
    gpu = collection[3]
    receipt = json.loads(gpu.read_text())
    receipt["observed_process_seconds"] = seconds
    atomic_json(gpu, receipt)
    output = tmp_path / "invalid-gpu-cost"
    with pytest.raises(ValueError, match="closed source GPU"):
        export_collection(collection, output)
    assert not output.exists()


@pytest.mark.parametrize(("field", "value"), [
    ("setup_seconds", float("nan")), ("cleanup_calls", True),
])
def test_recomputed_source_report_requires_trustworthy_ticket_costs(
    tmp_path, collection, field, value,
):
    run = collection[0]
    path = run / "events.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    closure = next(event for event in events if event["event"] == "environment_finished")
    closure["cost"][field] = value
    path.write_text("".join(json.dumps(event) + "\n" for event in events))
    atomic_json(run / "report.json", report_benchmark(run))
    output = tmp_path / "invalid-source-cost"
    with pytest.raises(ValueError, match="cost accounting"):
        export_collection(collection, output)
    assert not output.exists()


@pytest.mark.parametrize(("field", "value"), [
    ("validation_seconds", float("inf")), ("tool_calls", True),
    ("worker_cost_complete", False),
])
def test_invalid_replay_cost_preserves_known_accounting_and_blocks_manifest(
    tmp_path, collection, monkeypatch, field, value,
):
    worlds = []

    class InvalidCostEnvironment(TicketEnvironment):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            worlds.append(self)

        @property
        def cost_summary(self):
            cost = super().cost_summary
            if len(worlds) == 2 and cost["cleanup_verified"]:
                cost[field] = value
            return cost

    monkeypatch.setattr(exporter, "TicketEnvironment", InvalidCostEnvironment)
    output = tmp_path / "invalid-replay-cost"
    with pytest.raises(ValueError, match="cost|accounting"):
        export_collection(collection, output)
    evidence = read_evidence(output)
    assert evidence["status"] == "failed" and evidence["validated_success"] is False
    assert len(evidence["attempts"]) == 2
    assert evidence["attempts"][0]["status"] == "complete"
    assert evidence["attempts"][1]["status"] == "failed"
    assert evidence["attempts"][1]["cost_accounting_complete"] is False
    assert evidence["source_cost"]["replay_cost_complete"] is False
    assert evidence["source_cost"]["replay_actions"] > 0
    assert evidence["source_cost"]["replay_validation_calls"] == 2
    assert evidence["source_cost"]["replay_tool_calls"] > 0
    assert evidence["source_identity"]["gpu_receipt_sha256"] == file_sha256(collection[3])
    json.dumps(evidence, allow_nan=False)
    assert not (output / "data-manifest.json").exists()


@pytest.mark.parametrize("filename", ["replay-proof.json", "data-manifest.json"])
def test_publication_failure_preserves_costs_and_removes_success_manifest(
    tmp_path, collection, monkeypatch, filename,
):
    original_write = exporter.atomic_json

    def failing_write(path, value):
        original_write(path, value)
        if path.name == filename:
            raise OSError("private-publication-detail")

    monkeypatch.setattr(exporter, "atomic_json", failing_write)
    output = tmp_path / "publication-failure"
    with pytest.raises(OSError):
        export_collection(collection, output)
    evidence = read_evidence(output)
    assert evidence["status"] == "failed" and evidence["validated_success"] is False
    assert evidence["dataset_validation_status"] == "complete"
    assert evidence["source_cost"]["replay_completed_episodes"] == 8
    assert evidence["source_cost"]["replay_validation_calls"] == 8
    assert evidence["source_cost"]["dataset_validation_calls"] == 1
    assert "private-publication-detail" not in json.dumps(evidence)
    assert not (output / "data-manifest.json").exists()
    assert not (output / "replay-proof.json").exists()


def test_changed_source_receipt_during_validation_keeps_original_source_identity(
    tmp_path, collection, monkeypatch,
):
    gpu = collection[3]
    original_sha = file_sha256(gpu)
    original_validate = exporter.validate_dataset

    def changing_validate(*args, **kwargs):
        result = original_validate(*args, **kwargs)
        receipt = json.loads(gpu.read_text())
        receipt["observed_process_seconds"] += 1
        atomic_json(gpu, receipt)
        return result

    monkeypatch.setattr(exporter, "validate_dataset", changing_validate)
    output = tmp_path / "changed-source"
    with pytest.raises(ValueError, match="source changed"):
        export_collection(collection, output)
    evidence = read_evidence(output)
    assert evidence["status"] == "failed" and evidence["validated_success"] is False
    assert evidence["source_identity"]["gpu_receipt_sha256"] == original_sha
    assert file_sha256(gpu) != original_sha
    assert evidence["source_cost"]["source_gpu_service_seconds"] == 1
    assert evidence["source_cost"]["replay_completed_episodes"] == 8
    assert not (output / "data-manifest.json").exists()


def test_failed_source_attempts_and_external_resource_cost_stay_in_export_accounting(
    tmp_path, collection,
):
    original_run, environment, split, gpu = collection
    plan = json.loads((original_run / "plan.json").read_text())
    tasks = [Task(**row) for row in json.loads((original_run / "tasks.json").read_text())]
    registration = json.loads(environment.read_text())

    class FailedGenerationModel(TicketDemoModel):
        backend = plan["expected_backend"]
        calls = 0

        def generate(self, messages, seed):
            self.calls += 1
            if self.calls == 2:
                raise ConnectionError("private-generation-failure")
            return super().generate(messages, seed)

    run = tmp_path / "failed-source-run"
    report = run_benchmark(
        plan, fingerprint(plan), tasks, FailedGenerationModel(),
        lambda task: TicketEnvironment(task, **registration["budgets"]), output=run,
        resource_cost={"gpu_seconds": 2, "source": "CPU-fixture-resource-receipt"})
    output = tmp_path / "failed-source-export"
    receipt = export_collection((run, environment, split, gpu), output)
    evidence = read_evidence(output)
    cost = evidence["source_cost"]
    assert receipt["verified_first_attempts"] == 7
    assert cost["all_scheduled"] == 8 and cost["all_unknown_outcomes"] == 1
    assert cost["source_infrastructure_errors"] == 1
    assert cost["benchmark"]["generation_failures"] == 1
    assert cost["benchmark"]["generation_calls"] == report["cost"]["generation_calls"]
    assert cost["benchmark"]["known_prompt_tokens"] == report["cost"]["known_prompt_tokens"]
    assert cost["benchmark"]["token_cost_complete"] is False
    assert cost["benchmark"]["external_resource_gpu_seconds"] == 2
    assert cost["source_gpu_service_seconds"] == 1
    assert evidence["source_identity"]["external_resource_cost_source"] == (
        "CPU-fixture-resource-receipt")
    assert cost["replay_completed_episodes"] == cost["replay_episodes"] == 7
    assert cost["replay_generations"] == 0
    assert "private-generation-failure" not in (output / "rows.jsonl").read_text()


def test_cli_sigterm_during_validation_preserves_interrupted_replay_evidence(
    tmp_path, collection,
):
    run, environment, split, gpu = collection
    output = tmp_path / "terminated-export"
    marker = tmp_path / "validation-started"
    # Authored CPU fixture code pauses controller validation outside actor messages.
    program = """
import runpy
import sys
import time
from pathlib import Path
from wll import ticket_workflow

marker = Path(sys.argv[1])
sys.argv = ["export_career_sft", *sys.argv[2:]]
original_validate = ticket_workflow._validate_database
validations = 0

def blocking_validate(*args, **kwargs):
    global validations
    validations += 1
    if validations == 2:
        marker.write_text("started")
        time.sleep(30)
    return original_validate(*args, **kwargs)

ticket_workflow._validate_database = blocking_validate
runpy.run_module("scripts.export_career_sft", run_name="__main__")
"""
    process = subprocess.Popen(
        [sys.executable, "-B", "-c", program, str(marker),
         "--run", str(run), "--environment-registration", str(environment),
         "--split-manifest", str(split), "--split-manifest-sha256", file_sha256(split),
         "--gpu-receipt", str(gpu), "--output", str(output)],
        cwd=Path(__file__).resolve().parents[1], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True)
    try:
        deadline = time.monotonic() + 20
        while not marker.exists() and process.poll() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert marker.exists()
        pending = read_evidence(output)
        assert pending["status"] == "running"
        assert pending["source_cost"]["replay_pending_evaluations"] == 1
        assert pending["source_cost"]["replay_cost_complete"] is False
        process.send_signal(signal.SIGTERM)
        stdout, stderr = process.communicate(timeout=10)
        assert process.returncode == 128 + signal.SIGTERM, (stdout, stderr)
    finally:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=10)
    evidence = read_evidence(output)
    assert evidence["status"] == "interrupted" and evidence["validated_success"] is False
    first, interrupted = evidence["attempts"]
    assert first["status"] == "complete"
    assert interrupted["status"] == "interrupted"
    assert interrupted["error_type"] == "SystemExit"
    assert interrupted["cost"]["validation_calls"] == 1
    assert interrupted["cost"]["validation_status"] == "unknown"
    assert interrupted["cost"]["cleanup_verified"] is True
    assert evidence["source_cost"]["replay_episodes"] == 2
    assert evidence["source_cost"]["replay_interrupted_episodes"] == 1
    assert evidence["source_cost"]["replay_validation_calls"] == 2
    assert evidence["source_identity"]["gpu_receipt_sha256"] == file_sha256(gpu)
    assert not (output / "data-manifest.json").exists()
    assert not (output / "replay-proof.json").exists()


def test_replay_setup_failure_records_unknown_cost_and_preserves_prior_replay(
    tmp_path, collection, monkeypatch,
):
    creations = 0

    def failing_environment(*args, **kwargs):
        nonlocal creations
        creations += 1
        if creations == 2:
            raise ticket_workflow.TicketEnvironmentTransportError("private-setup-detail")
        return TicketEnvironment(*args, **kwargs)

    monkeypatch.setattr(exporter, "TicketEnvironment", failing_environment)
    output = tmp_path / "setup-failure"
    with pytest.raises(ticket_workflow.TicketEnvironmentTransportError):
        export_collection(collection, output)
    evidence = read_evidence(output)
    first, failed = evidence["attempts"]
    assert evidence["status"] == "failed" and evidence["validated_success"] is False
    assert first["status"] == "complete"
    assert failed["status"] == "failed" and failed["failure_kind"] == "infrastructure_error"
    assert failed["cost"] is None and failed["cost_accounting_complete"] is False
    assert failed["elapsed_seconds"] > 0
    assert evidence["source_cost"]["replay_episodes"] == 2
    assert evidence["source_cost"]["replay_missing_cost_records"] == 1
    assert evidence["source_cost"]["replay_cost_complete"] is False
    assert evidence["source_cost"]["replay_tool_calls"] == first["cost"]["tool_calls"]
    assert evidence["source_cost"]["replay_infrastructure_errors"] == 1
    assert evidence["source_identity"]["gpu_receipt_sha256"] == file_sha256(collection[3])
    assert "private-setup-detail" not in json.dumps(evidence)
    assert not (output / "data-manifest.json").exists()


def test_replay_transport_failure_preserves_failed_dispatch_as_infrastructure_cost(
    tmp_path, collection, monkeypatch,
):
    original_request = ticket_workflow._TicketProcess.request
    initializations = 0

    def failing_request(self, envelope, **kwargs):
        nonlocal initializations
        if envelope["op"] == "initialize":
            initializations += 1
        if initializations == 2 and envelope["op"] == "dispatch":
            raise TimeoutError("private-transport-detail")
        return original_request(self, envelope, **kwargs)

    monkeypatch.setattr(ticket_workflow._TicketProcess, "request", failing_request)
    output = tmp_path / "transport-failure"
    with pytest.raises(ticket_workflow.TicketEnvironmentTransportError):
        export_collection(collection, output)
    evidence = read_evidence(output)
    first, failed = evidence["attempts"]
    assert evidence["status"] == "failed" and evidence["validated_success"] is False
    assert first["status"] == "complete"
    assert failed["failure_kind"] == "infrastructure_error"
    assert failed["observation_equality"] is None
    assert failed["cost"]["dispatch_requests"] == 1
    assert failed["cost"]["dispatch_responses"] == 0
    assert failed["cost"]["transport_errors"] == 1
    assert failed["cost"]["worker_cost_complete"] is False
    assert failed["cost"]["outcome_unknown"] is True
    assert failed["cost"]["cleanup_verified"] is True
    assert evidence["source_cost"]["replay_tool_calls"] == first["cost"]["tool_calls"] + 1
    assert evidence["source_cost"]["replay_execution_failures"] == 1
    assert evidence["source_cost"]["replay_transport_errors"] == 1
    assert evidence["source_cost"]["replay_infrastructure_errors"] == 1
    assert evidence["source_cost"]["replay_cost_complete"] is False
    assert evidence["source_cost"]["source_known_failures"] == 0
    assert "private-transport-detail" not in json.dumps(evidence)
    assert not (output / "data-manifest.json").exists()
