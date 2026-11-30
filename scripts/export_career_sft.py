"""Replay verified real-model ticket first attempts before a private SFT export."""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import time
from pathlib import Path
from types import SimpleNamespace

from scripts.career_9b_sft import (
    CONTENT_POLICY,
    DATA_SCHEMA,
    MODEL_REPO,
    _numeric_cost,
    validate_dataset,
)
from scripts.inspect_training_assets import file_sha256
from wll.benchmark import _ObservedWorld, _snapshot_cost, report_benchmark
from wll.protocol import Episode, fingerprint
from wll.runner import ReplayMismatch, run_episode
from wll.storage import atomic_json
from wll.ticket_workflow import TicketEnvironment, calibration_registration
from wll.training import export_first_attempt_examples

RUN_FILES = (
    "plan.json", "manifest.json", "tasks.json", "events.jsonl",
    "steps.jsonl", "episodes.jsonl", "report.json",
)
REPLAY_COST_FIELDS = {
    "replay_actions": "actions_received",
    "replay_tool_calls": "tool_calls",
    "replay_setup_seconds": "setup_seconds",
    "replay_dispatch_seconds": "dispatch_seconds",
    "replay_execution_close_seconds": "execution_close_seconds",
    "replay_cleanup_seconds": "cleanup_seconds",
    "replay_validation_calls": "validation_calls",
    "replay_validation_seconds": "validation_seconds",
    "replay_transport_errors": "transport_errors",
}


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _validate_ticket_cost(cost, environment_id, *, complete=False):
    if type(cost) is not dict or cost.get("environment_id") != environment_id:
        raise ValueError("ticket environment cost identity is unavailable")
    counts = (
        "actions_received", "actions_rejected_locally", "dispatch_requests", "dispatch_responses",
        "setup_requests", "execution_close_calls", "cleanup_calls", "validation_calls",
        "transport_errors", "tool_calls", "rpc_requests", "request_bytes", "response_bytes",
    )
    seconds = (
        "setup_seconds", "dispatch_seconds", "execution_close_seconds",
        "cleanup_seconds", "validation_seconds",
    )
    flags = ("execution_closed", "cleanup_verified", "outcome_unknown", "worker_cost_complete")
    if (any(type(cost.get(key)) is not int or cost[key] < 0 for key in counts)
            or any(not _finite(cost.get(key)) for key in seconds)
            or any(type(cost.get(key)) is not bool for key in flags)
            or cost.get("validation_status") not in ("unstarted", "scored", "unknown")
            or (cost.get("worker_exit_code") is not None
                and type(cost["worker_exit_code"]) is not int)):
        raise ValueError("ticket environment cost accounting is invalid")
    for key in ("tool_counts", "errors_by_code"):
        values = cost.get(key)
        if (type(values) is not dict or any(
                type(name) is not str or not name or type(value) is not int or value < 0
                for name, value in values.items())):
            raise ValueError("ticket environment tool cost accounting is invalid")
    worker_requests = cost["tool_counts"].get("dispatch_requests")
    if (type(worker_requests) is not int
            or cost["tool_calls"] != cost["dispatch_requests"]
            or cost["dispatch_responses"] > cost["dispatch_requests"]
            or worker_requests > cost["dispatch_requests"]
            or cost["actions_rejected_locally"] > cost["actions_received"]):
        raise ValueError("ticket environment request costs differ")
    if complete and (
        any(cost[key] != 1 for key in (
            "setup_requests", "execution_close_calls", "cleanup_calls", "validation_calls"))
        or cost["validation_status"] != "scored"
        or cost["execution_closed"] is not True or cost["cleanup_verified"] is not True
        # A generation that crossed the wall leaves the worker ended by its alarm.
        or (cost["worker_exit_code"] != 0
            and cost.get("terminal_reason") != "time_budget_exceeded")
        or cost["worker_cost_complete"] is not True
        or cost["outcome_unknown"] is not False or cost["transport_errors"] != 0
        or cost["dispatch_requests"] != cost["dispatch_responses"]
        or worker_requests != cost["dispatch_requests"]
    ):
        raise ValueError("complete ticket attempt lacks trustworthy cost and cleanup accounting")


def _safe_evidence(value):
    """Keep known costs durable even when another reported cost is invalid."""
    if type(value) is float and not math.isfinite(value):
        return None
    if type(value) is dict:
        return {key: _safe_evidence(item) for key, item in value.items()}
    if type(value) is list:
        return [_safe_evidence(item) for item in value]
    return value


def _sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _check_frozen(files):
    if any(file_sha256(path) != digest for path, digest in files.items()):
        raise ValueError("frozen export source changed during verification")


def _replay_first_attempt(episode, index, configuration, budget, environment_id, evidence, persist):
    attempt = {
        "source_attempt_index": index, "source_episode_hash": fingerprint(episode.to_dict()),
        "task_id": episode.task.task_id, "scenario_id": episode.task.scenario_id,
        "seed": episode.seed, "status": "running", "phase": "setup", "events": [],
        "observation_equality": None, "observations_checked": 0,
        "independent_success": None, "model_calls": 0, "cost": None,
        "cost_accounting_complete": False, "elapsed_seconds": 0.0,
    }
    evidence["attempts"].append(attempt)
    attempt_started = time.monotonic()
    worlds = []

    def snapshot():
        if worlds:
            cost = worlds[0].cost_summary
            attempt["cost"] = _safe_evidence(cost)
            try:
                _validate_ticket_cost(cost, environment_id)
            except ValueError:
                attempt["cost_accounting_complete"] = False
            else:
                attempt["cost_accounting_complete"] = cost["worker_cost_complete"]
        attempt["elapsed_seconds"] = time.monotonic() - attempt_started

    def record(event):
        attempt["events"].append(_safe_evidence(event))
        attempt["phase"] = event["event"]
        snapshot()
        persist()

    def create():
        world = TicketEnvironment(episode.task, **configuration)
        worlds.append(world)
        snapshot()
        persist()
        return _ObservedWorld(world, {}, record)

    def observe(step_index, step, replayed):
        if replayed is not True:
            raise ValueError("verification received a generated action")
        equal = step.observation == episode.steps[step_index].observation
        attempt["observations_checked"] += 1
        if not equal:
            attempt["observation_equality"] = False
        elif attempt["observations_checked"] == len(episode.steps):
            attempt["observation_equality"] = attempt["observation_equality"] is not False
        snapshot()
        persist()

    def reject_generation(*args, **kwargs):
        attempt["model_calls"] += 1
        persist()
        raise ValueError("verification requested model generation")

    replay_model = SimpleNamespace(
        model_id=episode.model_id, max_tokens=budget["max_tokens"],
        temperature=budget["temperature"], generate=reject_generation)
    try:
        try:
            persist()
            replay = run_episode(
                episode.task, create, replay_model, max_steps=len(episode.steps),
                seed=episode.seed, prefix=episode.steps, branch="verification",
                prompt_version=budget["prompt_version"], on_step=observe)
            attempt["independent_success"] = replay.success
            if (replay.success is not True or replay.termination != "completed"
                    or replay.branch != "verification"
                    or replay.replayed_steps != len(episode.steps)
                    or attempt["observations_checked"] != len(episode.steps)
                    or attempt["observation_equality"] is not True or attempt["model_calls"]):
                raise ValueError("fresh replay does not independently validate the source")
            _validate_ticket_cost(worlds[0].cost_summary, environment_id, complete=True)
            if worlds[0].cost_summary["actions_received"] != len(episode.steps):
                raise ValueError("replay action cost differs from the source prefix")
        finally:
            # The runner creates its world before entering its cleanup guard.
            # Preserve cleanup when interruption follows successful construction.
            if worlds and worlds[0].cost_summary.get("cleanup_verified") is not True:
                worlds[0].close()
        attempt["status"] = "complete"
    except BaseException as error:
        attempt["status"] = (
            "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed")
        attempt["error_type"] = type(error).__name__
        if isinstance(error, ReplayMismatch):
            attempt["failure_kind"] = "observation_mismatch"
        elif isinstance(error, (KeyboardInterrupt, SystemExit)):
            attempt["failure_kind"] = "interrupted"
        elif attempt["independent_success"] is False:
            attempt["failure_kind"] = "independent_validation"
        else:
            attempt["failure_kind"] = "infrastructure_error"
        raise
    finally:
        snapshot()
        persist()
    return attempt


def export(run, environment_registration, split_manifest, split_sha, output, *, gpu_receipt):
    started = time.monotonic()
    run, output = Path(run), Path(output)
    environment_registration, split_manifest = Path(environment_registration), Path(split_manifest)
    gpu_receipt = Path(gpu_receipt)
    frozen_files = {
        path: file_sha256(path) for path in (
            *(run / name for name in RUN_FILES),
            environment_registration, split_manifest, gpu_receipt,
        )
    }
    if frozen_files[split_manifest] != split_sha:
        raise ValueError("frozen scenario split changed")
    split = json.loads(split_manifest.read_text())
    registration = json.loads(environment_registration.read_text())
    configuration = registration["budgets"]
    if registration.get("schema_version") == "wll-ticket-suite-v1":
        from wll.ticket_suite import load_suite

        load_suite(environment_registration, fingerprint(registration))
        if (split.get("suite_sha256") != fingerprint(registration)
                or split["allowed_train_scenarios"]
                != registration["partitions"]["train"]["scenario_ids"]
                or split["excluded_dev_scenarios"]
                != registration["partitions"]["dev"]["scenario_ids"]
                or split["excluded_test_scenarios"]
                != registration["partitions"]["test"]["scenario_ids"]):
            raise ValueError("collection split differs from the frozen ticket suite")
        configuration = {**configuration, "fixture": registration["fixture_override"]}
    elif calibration_registration(**configuration) != registration:
        raise ValueError("ticket registration changed after collection")
    report = report_benchmark(run)
    saved_report = json.loads((run / "report.json").read_text())
    plan = json.loads((run / "plan.json").read_text())
    events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
    snapshot = {**report, "cost": _snapshot_cost(report["cost"], saved_report["cost"], events)}
    if (snapshot != saved_report or report["evidence_scope"] != "real_model"
            or report["run_status"] != "finished"
            or plan["split"] != "train"
            or plan["environment_id"] != registration["environment_id"]
            or plan["expected_backend"].get("model_repo") != MODEL_REPO
            or plan["budget"]["prompt_version"] not in {"ticket-json-v1", "ticket-json-v2"}
            or plan["task_ids"] != split["task_ids"] or plan["seeds"] != split["seeds"]
            or set(plan["excluded_scenarios"]) != set(
                split["excluded_dev_scenarios"] + split["excluded_test_scenarios"])
            or not {task.rsplit("_", 1)[0] for task in plan["task_ids"]} <= set(
                split["allowed_train_scenarios"])):
        raise ValueError("complete real-model collection and its frozen scenario scopes are required")
    outcomes = {event["attempt_index"]: event for event in events
                if event["event"] == "attempt_finished"}
    episodes = [row for row in (
        json.loads(line) for line in (run / "episodes.jsonl").read_text().splitlines())
        if row["episode"]["success"] is True]
    if not episodes:
        raise ValueError("collection has no verified successful first attempts")
    gpu = json.loads(gpu_receipt.read_text())
    backend = plan["expected_backend"]
    gpu_seconds = gpu.get("observed_process_seconds") if type(gpu) is dict else None
    gpu_plan = backend.get("plan_sha256")
    gpu_uuid = backend.get("gpu_uuid")
    if (not _finite(gpu_seconds)
            or type(gpu_plan) is not str or len(gpu_plan) != 64
            or any(character not in "0123456789abcdef" for character in gpu_plan)
            or type(gpu_uuid) is not str or not gpu_uuid.strip()
            or gpu.get("plan_sha256") != gpu_plan or type(gpu.get("gpu")) is not dict
            or gpu["gpu"].get("gpu_uuid") != gpu_uuid
            or gpu.get("status") not in ("service_closed", "interrupted")):
        raise ValueError("closed source GPU service receipt differs from collection")
    environments = {event["attempt_index"]: event for event in events
                    if event["event"] == "environment_finished"}
    for index, outcome in outcomes.items():
        cost = environments.get(index, {}).get("cost")
        if cost is not None or outcome["status"] == "complete":
            _validate_ticket_cost(cost, registration["environment_id"],
                                  complete=outcome["status"] == "complete")
    benchmark_cost = {key: value for key, value in report["cost"].items()
                      if key not in {"interpretation", "external_resource_cost"}}
    external = report["cost"].get("external_resource_cost")
    if external is not None and (
        type(external) is not dict or set(external) != {"gpu_seconds", "source"}
        or not _finite(external["gpu_seconds"])
        or type(external["source"]) is not str or not external["source"].strip()
    ):
        raise ValueError("source external resource cost accounting is invalid")
    benchmark_cost["external_resource_gpu_seconds"] = external["gpu_seconds"] if external else None
    _numeric_cost(benchmark_cost)
    source_identity = {
        "run_directory": str(run.resolve()), "benchmark_plan_sha256": report["plan_sha256"],
        "benchmark_files_sha256": {name: frozen_files[run / name] for name in RUN_FILES},
        "environment_registration_sha256": frozen_files[environment_registration],
        "split_manifest_sha256": split_sha, "backend_sha256": fingerprint(backend),
        "gpu_receipt_path": str(gpu_receipt.resolve()),
        "gpu_receipt_sha256": frozen_files[gpu_receipt],
        "gpu_plan_sha256": gpu_plan, "gpu_uuid": gpu_uuid, "gpu_status": gpu["status"],
        "external_resource_cost_source": external["source"] if external else None,
    }
    _check_frozen(frozen_files)
    output.mkdir(mode=0o700, parents=False, exist_ok=False)
    _sync_directory(output.parent)
    evidence_path = output / "replay-evidence.json"
    manifest_path = output / "data-manifest.json"
    proof_path = output / "replay-proof.json"
    evidence = {
        "schema_version": 1, "status": "running", "phase": "replay",
        "source_identity": source_identity, "attempts": [],
        "dataset_validation_status": "unstarted", "dataset_validation_calls": 0,
        "dataset_validation_seconds": 0.0, "validated_success": False,
    }

    def persist():
        attempts = evidence["attempts"]
        replay_events = [event for attempt in attempts for event in attempt["events"]]
        execution_starts = sum(event["event"] == "execution_started" for event in replay_events)
        execution_results = [event for event in replay_events
                             if event["event"] == "execution_finished"]
        evaluation_starts = sum(event["event"] == "evaluation_started" for event in replay_events)
        evaluation_results = [event for event in replay_events
                              if event["event"] == "evaluation_finished"]
        evidence["source_cost"] = {
            "benchmark": benchmark_cost, "all_scheduled": report["scheduled"],
            "all_unknown_outcomes": report["unknown_outcomes"],
            "source_known_failures": report["known_failures"],
            "source_infrastructure_errors": report["infrastructure_errors"],
            "source_interrupted_attempts": report["interrupted_attempts"],
            "source_gpu_service_seconds": gpu_seconds,
            "replay_generations": sum(attempt["model_calls"] for attempt in attempts),
            "replay_scheduled": len(episodes), "replay_episodes": len(attempts),
            "replay_completed_episodes": sum(attempt["status"] == "complete" for attempt in attempts),
            "replay_failed_episodes": sum(attempt["status"] == "failed" for attempt in attempts),
            "replay_interrupted_episodes": sum(
                attempt["status"] == "interrupted" for attempt in attempts),
            "replay_infrastructure_errors": sum(
                attempt.get("failure_kind") == "infrastructure_error" for attempt in attempts),
            "replay_unknown_outcomes": sum(
                attempt["status"] != "complete" and attempt["independent_success"] is None
                for attempt in attempts),
            "replay_execution_attempts": execution_starts,
            "replay_execution_failures": sum(
                event["response_available"] is False for event in execution_results),
            "replay_pending_executions": execution_starts - len(execution_results),
            "replay_execution_seconds": sum(event["elapsed_seconds"] for event in execution_results
                                            if _finite(event["elapsed_seconds"])),
            "replay_evaluation_calls": evaluation_starts,
            "replay_evaluation_failures": sum(
                event["score_available"] is False for event in evaluation_results),
            "replay_pending_evaluations": evaluation_starts - len(evaluation_results),
            "replay_evaluation_seconds": sum(
                event["elapsed_seconds"] for event in evaluation_results
                if _finite(event["elapsed_seconds"])),
            "replay_missing_cost_records": sum(attempt["cost"] is None for attempt in attempts),
            "replay_cost_complete": all(
                attempt["status"] != "running" and attempt["cost_accounting_complete"]
                for attempt in attempts),
            **{name: sum(
                attempt["cost"][key] for attempt in attempts
                if attempt["cost"] is not None and _finite(attempt["cost"].get(key)))
                for name, key in REPLAY_COST_FIELDS.items()},
            "dataset_validation_calls": evidence["dataset_validation_calls"],
            "dataset_validation_seconds": evidence["dataset_validation_seconds"],
            "export_and_replay_seconds": time.monotonic() - started,
        }
        _numeric_cost(evidence["source_cost"])
        atomic_json(evidence_path, evidence)
        _sync_directory(output)

    rows, provenance, replay_costs = [], [], []
    try:
        persist()
        for source in episodes:
            index, episode = source["attempt_index"], Episode.from_dict(source["episode"])
            outcome = outcomes[index]
            if (outcome["status"] != "complete" or outcome["cleanup_verified"] is not True
                    or episode.branch != "first" or episode.replayed_steps
                    or episode.experience_id is not None or episode.termination != "completed"
                    or not episode.steps):
                raise ValueError("source episode lacks complete first-attempt provenance")
            attempt = _replay_first_attempt(
                episode, index, configuration, plan["budget"], registration["environment_id"],
                evidence, persist)
            replay_costs.append(attempt["cost"])
            rows.extend(export_first_attempt_examples([episode]))
            provenance.append({
                "source_episode_hash": attempt["source_episode_hash"],
                "task_id": episode.task.task_id, "scenario_id": episode.task.scenario_id,
                "source_model": episode.model_id, "split": episode.task.split,
                "seed": episode.seed, "branch": episode.branch, "replayed_steps": 0,
                "success": True, "verified": True, "status": "complete",
                "cleanup_verified": True, "transport_failures": 0,
                "benchmark_plan_sha256": report["plan_sha256"],
                "benchmark_report_sha256": frozen_files[run / "report.json"],
                "backend_sha256": fingerprint(episode.metadata["backend"]),
            })
        evidence["phase"] = "dataset_write"
        persist()
        dataset = output / "rows.jsonl"
        fd = os.open(dataset, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        manifest = {
            "schema_version": DATA_SCHEMA, "exporter": "wll.training.export_first_attempt_examples",
            "evidence_scope": "real_model", "environment_kind": "ticket_benchmark",
            "dataset_sha256": file_sha256(dataset), "rows_sha256": fingerprint(rows),
            "row_count": len(rows), "allowed_train_scenarios": split["allowed_train_scenarios"],
            "excluded_dev_scenarios": split["excluded_dev_scenarios"],
            "excluded_test_scenarios": split["excluded_test_scenarios"],
            "split_manifest_sha256": split_sha, "splits_frozen_before_collection": True,
            "content_policy": CONTENT_POLICY, "episodes": provenance,
            "source_identity": source_identity, "source_cost": evidence["source_cost"],
        }
        evidence["phase"] = "dataset_validation"
        evidence["dataset_validation_status"] = "running"
        evidence["dataset_validation_calls"] += 1
        persist()
        validation_started = time.monotonic()
        try:
            _check_frozen(frozen_files)
            validate_dataset(rows, manifest, manifest["dataset_sha256"])
            _check_frozen(frozen_files)
            evidence["dataset_validation_status"] = "complete"
        except BaseException as error:
            evidence["dataset_validation_status"] = (
                "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed")
            raise
        finally:
            evidence["dataset_validation_seconds"] += time.monotonic() - validation_started
            persist()
        evidence.update(status="complete", phase="complete", validated_success=True)
        persist()
        manifest["source_cost"] = evidence["source_cost"]
        manifest["replay_evidence_sha256"] = file_sha256(evidence_path)
        atomic_json(proof_path, {
            "source_plan_sha256": report["plan_sha256"], "source_identity": source_identity,
            "replay_evidence_sha256": manifest["replay_evidence_sha256"],
            "observation_equality": True,
            "source_episode_hashes": [row["source_episode_hash"] for row in provenance],
            "replay_costs": replay_costs, "model_calls": 0,
            "independent_public_holdout_evaluated": False,
        })
        _check_frozen(frozen_files)
        atomic_json(manifest_path, manifest)
        _sync_directory(output)
        return {
            "dataset": str(dataset), "manifest": str(manifest_path),
            "manifest_sha256": file_sha256(manifest_path), "evidence": str(evidence_path),
            "rows": len(rows), "verified_first_attempts": len(provenance),
        }
    except BaseException as error:
        manifest_path.unlink(missing_ok=True)
        proof_path.unlink(missing_ok=True)
        evidence.update(
            status="interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed",
            error_type=type(error).__name__, validated_success=False)
        persist()
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--environment-registration", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--split-manifest-sha256", required=True)
    parser.add_argument("--gpu-receipt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(export(
        args.run, args.environment_registration, args.split_manifest, args.split_manifest_sha256,
        args.output, gpu_receipt=args.gpu_receipt), ensure_ascii=False))


if __name__ == "__main__":
    def interrupted(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    main()
