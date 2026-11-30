"""Experimental durable jobs for a preconfigured trusted benchmark subprocess.

The SQLite journal and subprocess output stay in a private local directory.
Only typed, allowlisted aggregate snapshots cross the HTTP boundary. A single
local owner dispatches jobs and retains each child until its process group has
received TERM/KILL and the child has been reaped.
"""

import argparse
import json
import math
import os
import re
import signal
import sqlite3
import subprocess
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_INPUT_NAME = re.compile(r"[a-z][a-z0-9_]{0,63}")
_PLACEHOLDER = re.compile(r"\{([a-z][a-z0-9_]*)\}")
_JOB_ID = re.compile(r"[a-f0-9]{32}")
_RESERVED_INPUTS = {
    "argv", "command", "shell", "cwd", "environment", "env", "tenant",
    "out", "run_id", "request_id",
}
_EVENT_STATUS = {
    "admitted": "queued",
    "dispatch_started": "starting",
    "process_started": "running",
    "cancel_requested": "cancelling",
    "shutdown_requested": "interrupting",
    "process_exited": "validating",
    "validation_started": "validating",
    "validation_finished": "validating",
    "completed": "completed",
    "failed": "failed",
    "launch_failed": "failed",
    "cancelled": "cancelled",
    "interrupted": "interrupted_unknown",
}
_TERMINAL = {"completed", "failed", "cancelled", "interrupted_unknown"}
_REPORT_COUNTS = (
    "scheduled", "attempted", "completed", "successes", "known_failures",
    "infrastructure_errors", "interrupted_attempts", "uncommitted_episodes",
    "unstarted", "unknown_outcomes", "first_attempts", "recovered_suffixes",
    "model_reported_complete", "false_completion_count",
)
_REPORT_COST_COUNTS = (
    "generation_calls", "generation_returns", "generation_failures",
    "generation_rejections", "pending_generation_calls", "known_prompt_tokens",
    "known_completion_tokens", "generated_steps", "replayed_steps",
    "evaluation_calls", "evaluation_failures", "pending_evaluation_calls",
    "execution_requests", "execution_transport_failures", "pending_execution_requests",
    "environment_closure_records", "environment_cost_records",
    "known_native_api_invocations", "known_native_upstream_requests",
    "known_business_tool_calls",
)
_REPORT_COST_SECONDS = (
    "observed_generation_seconds", "observed_study_seconds",
    "observed_evaluation_seconds", "observed_execution_seconds",
    "observed_environment_closure_seconds", "observed_environment_validation_seconds",
)
_REPORT_COST_FLAGS = (
    "token_cost_complete", "evaluation_call_accounting_complete",
    "native_worker_cost_complete", "business_worker_cost_complete",
)
_BUSINESS_COUNTS = (
    "document_searches", "business_queries", "write_attempts", "committed_writes",
    "idempotent_retries", "tool_errors",
)
_LATENCIES = (
    "generation_p50", "generation_p95", "execution_p50", "execution_p95",
    "attempt_p50", "attempt_p95",
)


class InvalidRequest(ValueError):
    """A request outside the declared workflow input contract."""


class AdmissionConflict(ValueError):
    """A request ID already binds a different normalized payload."""


class UnknownJob(KeyError):
    """The store has no job with this opaque ID."""


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def _positive_number(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _aggregate_number(value, *, integer=False, maximum=None):
    if value is None:
        return None
    valid = type(value) is int if integer else type(value) in (int, float)
    if (
        not valid or value < 0 or not math.isfinite(value)
        or (maximum is not None and value > maximum)
    ):
        raise ValueError("invalid aggregate report")
    return value


def sanitize_report(report: Mapping) -> dict:
    """Project a trusted recomputed report onto a closed aggregate schema."""
    if not isinstance(report, Mapping):
        raise ValueError("invalid aggregate report")
    scope = report.get("evidence_scope")
    run_status = report.get("run_status")
    digest = report.get("plan_sha256")
    if (
        type(scope) is not str or scope not in {"synthetic_cpu", "real_model"}
        or type(run_status) is not str or run_status not in {"finished", "interrupted"}
        or type(digest) is not str or not re.fullmatch(r"[a-f0-9]{64}", digest)
    ):
        raise ValueError("invalid aggregate report")
    result = {
        "schema_version": "wll-workflow-report-experimental-v1",
        "evidence_scope": scope, "run_status": run_status, "plan_sha256": digest,
    }
    result.update({
        name: _aggregate_number(report.get(name), integer=True) for name in _REPORT_COUNTS
    })
    for name in ("scheduled", "completed", "successes", "unknown_outcomes"):
        if result[name] is None:
            raise ValueError("invalid aggregate report")
    if (
        not result["successes"] <= result["completed"] <= result["scheduled"]
        or result["unknown_outcomes"] != result["scheduled"] - result["completed"]
        or (result["attempted"] is not None
            and not result["completed"] <= result["attempted"] <= result["scheduled"])
    ):
        raise ValueError("invalid aggregate report")
    for name in ("success_rate_completed_only", "success_rate_all_scheduled"):
        result[name] = _aggregate_number(report.get(name), maximum=1)
    bounds = report.get("success_bounds_all_scheduled")
    if bounds is not None:
        if type(bounds) is not list or len(bounds) != 2 or any(v is None for v in bounds):
            raise ValueError("invalid aggregate report")
        bounds = [_aggregate_number(v, maximum=1) for v in bounds]
        if bounds[0] > bounds[1]:
            raise ValueError("invalid aggregate report")
    result["success_bounds_all_scheduled"] = bounds
    cost = report.get("cost", {})
    latency = report.get("latency_seconds", {})
    if not isinstance(cost, Mapping) or not isinstance(latency, Mapping):
        raise ValueError("invalid aggregate report")
    result["cost"] = {
        name: _aggregate_number(cost.get(name), integer=True) for name in _REPORT_COST_COUNTS
    }
    result["cost"].update({
        name: _aggregate_number(cost.get(name)) for name in _REPORT_COST_SECONDS
    })
    for name in _REPORT_COST_FLAGS:
        value = cost.get(name)
        if value is not None and type(value) is not bool:
            raise ValueError("invalid aggregate report")
        result["cost"][name] = value
    business = cost.get("business_tools", {})
    if not isinstance(business, Mapping):
        raise ValueError("invalid aggregate report")
    result["cost"]["business_tools"] = {
        name: _aggregate_number(business.get(name), integer=True) for name in _BUSINESS_COUNTS
    }
    result["latency_seconds"] = {
        name: _aggregate_number(latency.get(name)) for name in _LATENCIES
    }
    gate = report.get("calibration_gate", {})
    if not isinstance(gate, Mapping):
        raise ValueError("invalid aggregate report")
    gate_status = gate.get("status")
    if gate_status is not None and (
        type(gate_status) is not str
        or gate_status not in {
            "passed", "failed", "not_evaluable", "harness_only", "not_applicable",
        }
    ):
        raise ValueError("invalid aggregate report")
    result["calibration_gate"] = {"status": gate_status}
    result["interpretation"] = (
        "Synthetic CPU fixtures verify harness behavior only."
        if scope == "synthetic_cpu" else
        "Frozen benchmark measurements. Transfer claims require the evaluation protocol."
    )
    return result


@dataclass(frozen=True)
class TrustedRunner:
    """Server-owned argv with whole-token placeholders and finite input choices.

    ``inputs`` maps a public selector to its trusted argument value. Reserved
    placeholders ``{out}``, ``{run_id}`` and ``{request_id}`` are server supplied.
    """

    argv: tuple[str, ...]
    cwd: Path
    environment: Mapping[str, str]
    inputs: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    timeout_seconds: float = 3600
    terminate_seconds: float = 0.5

    def __post_init__(self):
        if (
            not isinstance(self.argv, (list, tuple)) or not self.argv
            or any(type(v) is not str or not v or "\0" in v for v in self.argv)
            or _PLACEHOLDER.fullmatch(self.argv[0])
        ):
            raise ValueError("runner argv must contain a fixed executable")
        cwd = Path(self.cwd).expanduser().resolve()
        if not cwd.is_dir():
            raise ValueError("runner cwd must be an existing directory")
        if not isinstance(self.environment, Mapping) or any(
            type(k) is not str or not k or "=" in k or "\0" in k
            or type(v) is not str or "\0" in v for k, v in self.environment.items()
        ):
            raise ValueError("runner environment must contain string names and values")
        if (
            not _positive_number(self.timeout_seconds)
            or not _positive_number(self.terminate_seconds)
        ):
            raise ValueError("runner deadlines must be finite positive numbers")
        if not isinstance(self.inputs, Mapping):
            raise ValueError("runner inputs must contain declared choices")
        choices = {}
        for name, values in self.inputs.items():
            if (
                type(name) is not str or not _INPUT_NAME.fullmatch(name)
                or name in _RESERVED_INPUTS or not isinstance(values, Mapping) or not values
                or any(
                    type(k) is not str or not _IDENTIFIER.fullmatch(k)
                    or type(v) is not str or not v or "\0" in v
                    for k, v in values.items()
                )
            ):
                raise ValueError("runner inputs must contain finite named string choices")
            choices[name] = MappingProxyType(dict(values))
        placeholders = {
            match[1] for token in self.argv if (match := _PLACEHOLDER.fullmatch(token))
        }
        if (
            placeholders - choices.keys() - {"out", "run_id", "request_id"}
            or choices.keys() - placeholders or "out" not in placeholders
        ):
            raise ValueError("runner placeholders must bind declared inputs and an output directory")
        object.__setattr__(self, "argv", tuple(self.argv))
        object.__setattr__(self, "cwd", cwd)
        object.__setattr__(self, "environment", MappingProxyType(dict(self.environment)))
        object.__setattr__(self, "inputs", MappingProxyType(choices))

    def invocation(self, request_id: str, inputs: dict, *, job_id: str, output: Path) -> dict:
        if set(inputs) != set(self.inputs) or any(
            value not in self.inputs[name] for name, value in inputs.items()
        ):
            raise InvalidRequest("invalid workflow request")
        values = {name: self.inputs[name][value] for name, value in inputs.items()}
        values.update(out=str(output), run_id=job_id, request_id=request_id)
        argv = [
            values[match[1]] if (match := _PLACEHOLDER.fullmatch(token)) else token
            for token in self.argv
        ]
        return {
            "argv": argv, "cwd": str(self.cwd), "environment": dict(self.environment),
            "timeout_seconds": self.timeout_seconds, "terminate_seconds": self.terminate_seconds,
        }


@dataclass
class _ActiveJob:
    stop: threading.Event = field(default_factory=threading.Event)
    reason: str | None = None


def _process_cost(events: list[dict]) -> dict:
    counts = Counter(event["event"] for event in events)
    exits = [event["data"] for event in events if event["event"] == "process_exited"]
    validations = [
        event["data"] for event in events if event["event"] == "validation_finished"
    ]
    skipped = sum(event["data"].get("launch_skipped", False) for event in events)
    pending_launches = (
        counts["dispatch_started"] - counts["process_started"] - counts["launch_failed"] - skipped
    )
    unreaped = counts["process_started"] - counts["process_exited"]
    pending_validations = counts["validation_started"] - counts["validation_finished"]
    return {
        "launch_attempts": counts["dispatch_started"],
        "started_processes": counts["process_started"],
        "reaped_processes": counts["process_exited"],
        "launch_failures": counts["launch_failed"], "skipped_launches": skipped,
        "pending_launch_outcomes": pending_launches, "unreaped_processes": unreaped,
        "nonzero_exits": sum(row["exit_code"] != 0 for row in exits),
        "observed_process_seconds": sum(row["elapsed_seconds"] for row in exits),
        "known_user_cpu_seconds": sum(row["user_cpu_seconds"] for row in exits),
        "known_system_cpu_seconds": sum(row["system_cpu_seconds"] for row in exits),
        "known_stdout_bytes": sum(row["stdout_bytes"] for row in exits),
        "known_stderr_bytes": sum(row["stderr_bytes"] for row in exits),
        "validation_calls": counts["validation_started"],
        "validation_failures": sum(not row["valid"] for row in validations),
        "pending_validations": pending_validations,
        "observed_validation_seconds": sum(row["elapsed_seconds"] for row in validations),
        "accounting_complete": pending_launches == unreaped == pending_validations == 0,
    }


def _benchmark_report(directory: Path):
    from .benchmark import report_benchmark

    return report_benchmark(directory)


class WorkflowService:
    """One local durable store and its bounded process dispatcher.

    Call ``start`` before admission and ``close`` to stop dispatch and reap owned
    children. Queued admissions survive close. Previously dispatched jobs are
    reconciled as interrupted_unknown on the next start.
    """

    def __init__(
        self, state_directory, runner: TrustedRunner, *, max_concurrency=2,
        report_loader: Callable[[Path], Mapping] = _benchmark_report,
    ):
        if not isinstance(runner, TrustedRunner):
            raise ValueError("runner must be a TrustedRunner")
        if type(max_concurrency) is not int or max_concurrency < 1:
            raise ValueError("max_concurrency must be a positive integer")
        if not callable(report_loader):
            raise ValueError("report_loader must be a trusted callable")
        self.directory = Path(state_directory).expanduser().resolve()
        self.runner = runner
        self.max_concurrency = max_concurrency
        self.report_loader = report_loader
        self._condition = threading.Condition(threading.RLock())
        self._database = None
        self._owner_fd = None
        self._executor = None
        self._scheduler = None
        self._stopping = False
        self._active: dict[str, _ActiveJob] = {}

    def start(self):
        import fcntl

        if not all(hasattr(os, name) for name in ("waitid", "wait4", "WNOWAIT", "killpg")):
            raise RuntimeError("workflow execution requires POSIX wait and process-group support")
        with self._condition:
            if self._database is not None:
                raise RuntimeError("workflow service already started")
            self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
            self.directory.chmod(0o700)
            owner_fd = os.open(self.directory / "owner.lock", os.O_CREAT | os.O_RDWR, 0o600)
            try:
                fcntl.flock(owner_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                os.close(owner_fd)
                raise RuntimeError("workflow store already has a local owner") from None
            self._owner_fd = owner_fd
            try:
                self._database = sqlite3.connect(
                    self.directory / "jobs.sqlite3", check_same_thread=False,
                )
                self._database.row_factory = sqlite3.Row
                self._database.execute("PRAGMA foreign_keys = ON")
                self._database.execute("PRAGMA journal_mode = WAL")
                self._database.execute("PRAGMA synchronous = FULL")
                version = self._database.execute("PRAGMA user_version").fetchone()[0]
                if version not in {0, 1}:
                    raise ValueError("unsupported workflow store version")
                self._database.executescript("""
                    CREATE TABLE IF NOT EXISTS jobs (
                        job_id TEXT PRIMARY KEY,
                        request_id TEXT NOT NULL UNIQUE,
                        payload TEXT NOT NULL,
                        invocation TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS events (
                        sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                        job_id TEXT NOT NULL REFERENCES jobs(job_id),
                        event TEXT NOT NULL,
                        time REAL NOT NULL,
                        data TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS events_by_job ON events(job_id, sequence);
                    PRAGMA user_version = 1;
                """)
                (self.directory / "jobs.sqlite3").chmod(0o600)
                (self.directory / "jobs").mkdir(exist_ok=True, mode=0o700)
                for row in self._database.execute("SELECT job_id FROM jobs").fetchall():
                    events = self._events(row["job_id"])
                    if _EVENT_STATUS[events[-1]["event"]] not in _TERMINAL | {"queued"}:
                        self._append(row["job_id"], "interrupted", {"error_code": "owner_lost"})
                self._stopping = False
                self._executor = ThreadPoolExecutor(
                    max_workers=self.max_concurrency, thread_name_prefix="wll-workflow",
                )
                self._scheduler = threading.Thread(
                    target=self._dispatch, name="wll-workflow-dispatch", daemon=True,
                )
                self._scheduler.start()
            except BaseException:
                if self._database is not None:
                    self._database.close()
                    self._database = None
                os.close(self._owner_fd)
                self._owner_fd = None
                raise

    def close(self):
        with self._condition:
            if self._database is None:
                return
            self._stopping = True
            for job_id, active in self._active.items():
                terminal = _EVENT_STATUS[self._events(job_id)[-1]["event"]] in _TERMINAL
                if active.reason is None and not terminal:
                    self._append(job_id, "shutdown_requested")
                    active.reason = "shutdown"
                    active.stop.set()
            self._condition.notify_all()
        self._scheduler.join()
        self._executor.shutdown(wait=True)
        with self._condition:
            self._database.close()
            self._database = None
            os.close(self._owner_fd)
            self._owner_fd = None

    def _require_open(self):
        if self._database is None or self._stopping:
            raise RuntimeError("workflow service unavailable")

    def _append(self, job_id, event, data=None):
        with self._database:
            self._database.execute(
                "INSERT INTO events(job_id, event, time, data) VALUES (?, ?, ?, ?)",
                (job_id, event, time.time(), _json(data or {})),
            )

    def _events(self, job_id):
        rows = self._database.execute(
            "SELECT sequence, event, time, data FROM events WHERE job_id = ? ORDER BY sequence",
            (job_id,),
        ).fetchall()
        return [{**dict(row), "data": json.loads(row["data"])} for row in rows]

    def _job(self, job_id):
        if type(job_id) is not str or not _JOB_ID.fullmatch(job_id):
            raise UnknownJob(job_id)
        row = self._database.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        if row is None:
            raise UnknownJob(job_id)
        return row

    def _view(self, row):
        events = self._events(row["job_id"])
        last = events[-1]
        status = _EVENT_STATUS[last["event"]]
        if status == "validating" and any(
            event["event"] == "cancel_requested" for event in events
        ):
            status = "cancelling"
        return {
            "schema_version": "wll-workflow-status-experimental-v1",
            "job_id": row["job_id"], "request_id": row["request_id"],
            "status": status,
            "error_code": last["data"].get("error_code"),
            "result": last["data"].get("result"),
            "process_cost": _process_cost(events),
            "history": [
                {name: event[name] for name in ("sequence", "event", "time")} for event in events
            ],
        }

    def admit(self, request_id, inputs=None):
        inputs = {} if inputs is None else inputs
        if (
            type(request_id) is not str or not _IDENTIFIER.fullmatch(request_id)
            or type(inputs) is not dict or any(
                type(k) is not str or not _INPUT_NAME.fullmatch(k)
                or type(v) is not str or not _IDENTIFIER.fullmatch(v) for k, v in inputs.items()
            )
        ):
            raise InvalidRequest("invalid workflow request")
        payload = _json({"request_id": request_id, "inputs": inputs})
        with self._condition:
            self._require_open()
            existing = self._database.execute(
                "SELECT * FROM jobs WHERE request_id = ?", (request_id,),
            ).fetchone()
            if existing is not None:
                if existing["payload"] != payload:
                    raise AdmissionConflict("request ID already admitted")
                return self._view(existing), False
            job_id = uuid.uuid4().hex
            output = self.directory / "jobs" / job_id / "run"
            invocation = self.runner.invocation(request_id, inputs, job_id=job_id, output=output)
            # Commit both the original binding and admission before waking dispatch.
            with self._database:
                self._database.execute(
                    "INSERT INTO jobs VALUES (?, ?, ?, ?)",
                    (job_id, request_id, payload, _json(invocation)),
                )
                self._database.execute(
                    "INSERT INTO events(job_id, event, time, data) VALUES (?, 'admitted', ?, '{}')",
                    (job_id, time.time()),
                )
            view = self._view(self._job(job_id))
            self._condition.notify_all()
            return view, True

    def status(self, job_id):
        with self._condition:
            self._require_open()
            return self._view(self._job(job_id))

    def summary(self):
        with self._condition:
            self._require_open()
            views = [
                self._view(row) for row in self._database.execute("SELECT * FROM jobs").fetchall()
            ]
            counts = Counter(view["status"] for view in views)
            empty_cost = _process_cost([])
            cost = {
                name: sum(view["process_cost"][name] for view in views)
                for name in empty_cost if name != "accounting_complete"
            }
            cost["accounting_complete"] = all(
                view["process_cost"]["accounting_complete"] for view in views
            )
            return {
                "schema_version": "wll-workflow-summary-experimental-v1",
                "jobs": len(views),
                "counts": {state: counts[state] for state in sorted(set(_EVENT_STATUS.values()))},
                "process_cost": cost,
            }

    def cancel(self, job_id):
        with self._condition:
            self._require_open()
            row = self._job(job_id)
            state = self._view(row)["status"]
            if state in _TERMINAL:
                return self._view(row)
            if state == "queued":
                self._append(job_id, "cancelled")
                self._condition.notify_all()
                return self._view(row)
            active = self._active[job_id]
            if active.reason is None:
                self._append(job_id, "cancel_requested")
                active.reason = "cancel"
                active.stop.set()
                self._condition.notify_all()
            return self._view(row)

    def _dispatch(self):
        with self._condition:
            while not self._stopping:
                slots = self.max_concurrency - len(self._active)
                rows = self._database.execute("""
                    SELECT jobs.* FROM jobs
                    JOIN events ON events.job_id = jobs.job_id
                    WHERE events.sequence = (
                        SELECT MAX(sequence) FROM events WHERE job_id = jobs.job_id
                    ) AND events.event = 'admitted'
                    ORDER BY events.sequence LIMIT ?
                """, (slots,)).fetchall()
                for row in rows:
                    self._append(row["job_id"], "dispatch_started")
                    active = _ActiveJob()
                    self._active[row["job_id"]] = active
                    self._executor.submit(self._run, dict(row), active)
                self._condition.wait()

    @staticmethod
    def _signal_group(process, sig):
        # The child remains unreaped, including after leader exit. Its PID pins
        # the group identity until the last signal, so cleanup cannot use a stale PID.
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            pass

    def _reap(self, process, active, invocation, started):
        deadline = started + invocation["timeout_seconds"]
        terminate_at = None
        killed = False
        timed_out = False
        while True:
            now = time.monotonic()
            if terminate_at is None and (active.stop.is_set() or now >= deadline):
                timed_out = not active.stop.is_set()
                self._signal_group(process, signal.SIGTERM)
                terminate_at = now + invocation["terminate_seconds"]
            if terminate_at is not None and now >= terminate_at and not killed:
                self._signal_group(process, signal.SIGKILL)
                killed = True
            exited = os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
            if exited is not None:
                break
            with self._condition:
                self._condition.wait(timeout=0.02)
        if terminate_at is None:
            self._signal_group(process, signal.SIGTERM)
            terminate_at = time.monotonic() + invocation["terminate_seconds"]
        if not killed:
            time.sleep(max(0, terminate_at - time.monotonic()))
            self._signal_group(process, signal.SIGKILL)
        _, status, usage = os.wait4(process.pid, 0)
        process.returncode = os.waitstatus_to_exitcode(status)
        return {
            "exit_code": process.returncode,
            "elapsed_seconds": time.monotonic() - started,
            "user_cpu_seconds": usage.ru_utime, "system_cpu_seconds": usage.ru_stime,
            "timed_out": timed_out,
        }

    def _run(self, row, active):
        job_id = row["job_id"]
        directory = self.directory / "jobs" / job_id
        invocation = json.loads(row["invocation"])
        process = None
        started = None
        try:
            directory.mkdir(mode=0o700, exist_ok=True)
            with (directory / "stdout.log").open("ab") as stdout:
                with (directory / "stderr.log").open("ab") as stderr:
                    with self._condition:
                        if active.stop.is_set():
                            event = "cancelled" if active.reason == "cancel" else "interrupted"
                            self._append(job_id, event, {"launch_skipped": True})
                            return
                        started = time.monotonic()
                        try:
                            process = subprocess.Popen(
                                invocation["argv"], cwd=invocation["cwd"],
                                env=invocation["environment"], stdin=subprocess.DEVNULL,
                                stdout=stdout, stderr=stderr, shell=False, close_fds=True,
                                start_new_session=True,
                            )
                        except OSError:
                            self._append(job_id, "launch_failed", {"error_code": "runner_launch"})
                            return
                        self._append(job_id, "process_started", {"pid": process.pid})
                    exit_data = self._reap(process, active, invocation, started)
                    exit_data.update(
                        stdout_bytes=os.fstat(stdout.fileno()).st_size,
                        stderr_bytes=os.fstat(stderr.fileno()).st_size,
                    )
                    with self._condition:
                        self._append(job_id, "process_exited", exit_data)
            with self._condition:
                self._append(job_id, "validation_started")
            validation_started = time.monotonic()
            result = None
            try:
                result = sanitize_report(self.report_loader(directory / "run"))
            except Exception:
                # Report loading is an infrastructure boundary. Exception text
                # can contain task/solution material and must stay off the API.
                pass
            with self._condition:
                self._append(job_id, "validation_finished", {
                    "valid": result is not None,
                    "elapsed_seconds": time.monotonic() - validation_started,
                })
                event, error = "completed", None
                if active.reason is not None:
                    event = "cancelled" if active.reason == "cancel" else "interrupted"
                elif exit_data["timed_out"]:
                    event, error = "failed", "runner_timeout"
                elif exit_data["exit_code"] != 0:
                    event, error = "failed", "runner_exit"
                elif result is None:
                    event, error = "failed", "aggregate_unavailable"
                elif result["run_status"] != "finished":
                    event, error = "failed", "aggregate_incomplete"
                self._append(job_id, event, {"error_code": error, "result": result})
        except Exception:
            if process is not None and process.returncode is None:
                active.stop.set()
                exit_data = self._reap(process, active, invocation, started)
                exit_data.update(
                    stdout_bytes=(directory / "stdout.log").stat().st_size,
                    stderr_bytes=(directory / "stderr.log").stat().st_size,
                )
                with self._condition:
                    self._append(job_id, "process_exited", exit_data)
            with self._condition:
                event = "launch_failed" if process is None else "failed"
                self._append(job_id, event, {"error_code": "workflow_infrastructure"})
        finally:
            with self._condition:
                self._active.pop(job_id)
                self._condition.notify_all()


def create_app(
    state_directory, runner: TrustedRunner, *, max_concurrency=2,
    report_loader: Callable[[Path], Mapping] = _benchmark_report,
):
    """Create the experimental single-owner HTTP app without starting resources."""
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    from starlette.concurrency import run_in_threadpool

    service = WorkflowService(
        state_directory, runner, max_concurrency=max_concurrency, report_loader=report_loader,
    )

    @asynccontextmanager
    async def lifespan(app):
        await run_in_threadpool(service.start)
        try:
            yield
        finally:
            await run_in_threadpool(service.close)

    app = FastAPI(
        title="Workflow Learning Lab experimental workflow jobs",
        version="1-experimental", lifespan=lifespan,
    )
    app.state.workflow_service = service

    @app.exception_handler(InvalidRequest)
    async def invalid_request(request, error):
        return JSONResponse({"error": {"code": "invalid_request"}}, status_code=422)

    @app.exception_handler(AdmissionConflict)
    async def admission_conflict(request, error):
        return JSONResponse({"error": {"code": "request_id_conflict"}}, status_code=409)

    @app.exception_handler(UnknownJob)
    async def unknown_job(request, error):
        return JSONResponse({"error": {"code": "unknown_job"}}, status_code=404)

    input_schema = {
        "type": "object", "additionalProperties": False,
        "properties": {
            name: {"type": "string", "enum": list(choices)} for name, choices in runner.inputs.items()
        },
        "required": list(runner.inputs),
    }
    submission_schema = {
        "type": "object", "additionalProperties": False, "required": ["request_id"],
        "properties": {
            "request_id": {"type": "string", "pattern": _IDENTIFIER.pattern},
            "inputs": input_schema,
        },
    }
    if runner.inputs:
        submission_schema["required"].append("inputs")

    @app.post(
        "/v1/workflows", operation_id="experimental_workflow_admit",
        openapi_extra={"requestBody": {
            "required": True,
            "content": {"application/json": {"schema": submission_schema}},
        }},
        responses={202: {"description": "Durably admitted"}, 409: {"description": "ID conflict"}},
    )
    async def admit(request: Request):
        try:
            payload = await request.json()
        except (ValueError, UnicodeError):
            raise InvalidRequest("invalid workflow request") from None
        if (
            type(payload) is not dict or "request_id" not in payload
            or set(payload) - {"request_id", "inputs"} or payload.get("inputs", {}) is None
        ):
            raise InvalidRequest("invalid workflow request")
        view, created = await run_in_threadpool(
            service.admit, payload["request_id"], payload.get("inputs", {}),
        )
        return JSONResponse(
            view, status_code=202 if created else 200,
            headers={"Location": "/v1/workflows/" + view["job_id"]},
        )

    @app.get("/v1/workflows", operation_id="experimental_workflow_summary")
    def summary():
        return service.summary()

    @app.get("/v1/workflows/{job_id}", operation_id="experimental_workflow_status")
    def status(job_id: str):
        return service.status(job_id)

    @app.post("/v1/workflows/{job_id}/cancel", operation_id="experimental_workflow_cancel")
    async def cancel(job_id: str, request: Request):
        body = await request.body()
        if body:
            try:
                payload = json.loads(body)
            except (ValueError, UnicodeError):
                raise InvalidRequest("invalid workflow request") from None
            if type(payload) is not dict or payload:
                raise InvalidRequest("invalid workflow request")
        return await run_in_threadpool(service.cancel, job_id)

    return app


def serve_workflows(
    *, state_directory, runner: TrustedRunner, max_concurrency=2, port=8766,
):
    """Serve on loopback for a main CLI integration using trusted configuration."""
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    import uvicorn

    app = create_app(state_directory, runner, max_concurrency=max_concurrency)
    uvicorn.run(app, host="127.0.0.1", port=port, workers=1)


def main(argv=None):
    """Standalone wrapper, also callable by a delegating main CLI."""
    parser = argparse.ArgumentParser(description="Serve experimental trusted workflow jobs")
    parser.add_argument("--runner-config", required=True, help="Private trusted runner JSON")
    parser.add_argument("--state", required=True, help="Dedicated private durable state directory")
    parser.add_argument("--max-concurrency", type=int, default=2)
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args(argv)
    try:
        configuration = json.loads(Path(args.runner_config).read_text())
        if type(configuration) is not dict:
            raise ValueError("runner configuration must be an object")
        runner = TrustedRunner(**configuration)
        serve_workflows(
            state_directory=args.state, runner=runner,
            max_concurrency=args.max_concurrency, port=args.port,
        )
    except ImportError:
        parser.error("install the optional API dependencies with pip install -e '.[api]'")
    except (OSError, TypeError, ValueError, RuntimeError):
        parser.error("invalid runner configuration or unavailable workflow store")


if __name__ == "__main__":
    main()
