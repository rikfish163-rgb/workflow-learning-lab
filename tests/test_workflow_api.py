"""Verify the job harness through HTTP and real author-defined CPU subprocesses."""

import importlib.util
import json
import os
import signal
import socket
import sqlite3
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from textwrap import dedent
from threading import Event

import pytest

from wll.workflow_api import TrustedRunner, create_app, main, sanitize_report

httpx = pytest.importorskip("httpx")
TestClient = pytest.importorskip("fastapi.testclient").TestClient
pytestmark = pytest.mark.skipif(not hasattr(os, "WNOWAIT"), reason="requires POSIX child ownership")
ROOT = Path(__file__).resolve().parents[1]
PRIVATE = "PRIVATE_SOLUTION_TRACE_ENVIRONMENT"
TERMINAL = {"completed", "failed", "cancelled", "interrupted_unknown"}

# This fixed source belongs to the test harness. Requests select a declared
# mode and supply identifiers. They cannot supply Python or shell commands.
CPU_PROGRAM = dedent("""
    import json
    import os
    import signal
    import subprocess
    import sys
    import time
    from pathlib import Path

    output, run_id, request_id, mode, marker_directory = sys.argv[1:]
    output = Path(output)
    output.mkdir()
    markers = Path(marker_directory)
    private = "PRIVATE_SOLUTION_TRACE_ENVIRONMENT"
    partial = mode in {"hold", "fail"}
    report = {
        "evidence_scope": "synthetic_cpu",
        "run_status": "interrupted" if partial else "finished",
        "plan_sha256": "a" * 64,
        "scheduled": 2, "attempted": 2, "completed": 1 if partial else 2,
        "successes": 0 if partial else 1, "known_failures": 1,
        "unknown_outcomes": 1 if partial else 0,
        "first_attempts": 1 if partial else 2, "recovered_suffixes": 0,
        "success_rate_completed_only": 0 if partial else 0.5,
        "success_rate_all_scheduled": None if partial else 0.5,
        "success_bounds_all_scheduled": [0, 0.5] if partial else [0.5, 0.5],
        "cost": {
            "generation_calls": 3, "generation_failures": 1,
            "known_prompt_tokens": 12, "known_completion_tokens": 5,
            "token_cost_complete": False, "replayed_steps": 0,
            "evaluation_calls": 1 if partial else 2,
            "execution_transport_failures": 1,
            "observed_generation_seconds": 0.01,
            "observed_evaluation_seconds": 0.02,
            "external_resource_cost": {"private": private},
            "business_tools": {"tool_errors": 1, "private": private},
        },
        "calibration_gate": {"status": "harness_only", "reasons": [private]},
        "diagnostics": {"solution": private}, "interpretation": private,
        "tasks": [private], "trace": private,
    }
    if mode == "invalid":
        report["cost"]["known_prompt_tokens"] = private
    if mode != "missing":
        (output / "aggregate.json").write_text(json.dumps(report))
    (output / "private-trace.txt").write_text(private)
    print(private, flush=True)
    print(private, file=sys.stderr, flush=True)
    cpu_start = time.process_time()
    while time.process_time() - cpu_start < 0.03:
        sum(range(10000))
    child = None
    if mode in {"hold", "descendant"}:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        child = subprocess.Popen([
            sys.executable, "-I", "-S", "-B", "-c",
            "import signal\\nimport time\\n"
            "signal.signal(signal.SIGTERM, signal.SIG_IGN)\\ntime.sleep(30)\\n"
        ], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    marker = {
        "pid": os.getpid(), "child_pid": None if child is None else child.pid,
        "request_id": request_id, "run_id": run_id, "mode": mode, "output": str(output),
        "environment": os.environ.get("WLL_TEST_PRIVATE"),
        "cwd": str(Path.cwd()),
    }
    marker_path = markers / (request_id + ".json")
    temporary = marker_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(marker))
    temporary.replace(marker_path)
    with (markers / "launches.txt").open("a") as stream:
        stream.write(request_id + "\\n")
    if mode == "hold":
        time.sleep(30)
    if mode == "fail":
        sys.exit(7)
""")

OWNER_PROGRAM = dedent("""
    import json
    import sys
    from pathlib import Path
    import uvicorn
    from wll.workflow_api import TrustedRunner, create_app

    def load_report(directory):
        return json.loads((directory / "aggregate.json").read_text())

    configuration, state, port = sys.argv[1:]
    runner = TrustedRunner(**json.loads(Path(configuration).read_text()))
    app = create_app(state, runner, max_concurrency=1, report_loader=load_report)
    uvicorn.run(app, host="127.0.0.1", port=int(port), log_level="critical")
""")

TICKET_COMPARISON_PROGRAM = dedent("""
    import sys
    from pathlib import Path
    from wll.benchmark import build_plan, run_benchmark
    from wll.protocol import fingerprint
    from wll.ticket_workflow import (
        CALIBRATION_SEEDS, TicketDemoModel, TicketEnvironment,
        calibration_registration, calibration_tasks,
    )

    model = TicketDemoModel()
    tasks = list(calibration_tasks())
    configuration = {
        "max_actions": 30, "max_requests": 24, "request_timeout": 2.0,
        "wall_seconds": 900.0, "setup_seconds": 5, "cleanup_seconds": 2,
        "validation_seconds": 2,
    }
    registration = calibration_registration(**configuration)
    plan = build_plan(
        [task.task_id for task in tasks], model_id=model.model_id,
        environment_id=registration["environment_id"], expected_backend=model.backend,
        seeds=CALIBRATION_SEEDS, max_steps=configuration["max_actions"],
        max_tokens=model.max_tokens, temperature=model.temperature,
        request_timeout=model.timeout, prompt_version="ticket-json-v1",
        evidence_scope="synthetic_cpu", purpose="first_attempt_comparison",
    )
    private = "PRIVATE_SOLUTION_TRACE_ENVIRONMENT"
    run_benchmark(
        plan, fingerprint(plan), tasks, model,
        lambda task: TicketEnvironment(task, **configuration),
        output=sys.argv[1], resource_cost={"gpu_seconds": 0, "source": private},
    )
    (Path(sys.argv[1]) / "private-trace.txt").write_text(private)
    print(private, flush=True)
""")


def read_report(directory):
    return json.loads((directory / "aggregate.json").read_text())


def cpu_configuration(tmp_path, *, timeout=10, choices=None, environment=PRIVATE):
    markers = tmp_path / "markers"
    markers.mkdir(exist_ok=True)
    return {
        "argv": [
            sys.executable, "-I", "-S", "-B", "-u", "-c", CPU_PROGRAM,
            "{out}", "{run_id}", "{request_id}", "{mode}", str(markers),
        ],
        "cwd": str(ROOT), "environment": {"LANG": "C.UTF-8", "WLL_TEST_PRIVATE": environment},
        "inputs": {"mode": choices or {
            mode: mode for mode in ("success", "hold", "fail", "invalid", "missing", "descendant")
        }},
        "timeout_seconds": timeout, "terminate_seconds": 0.05,
    }


def cpu_app(tmp_path, *, concurrency=1, timeout=10):
    return create_app(
        tmp_path / "state", TrustedRunner(**cpu_configuration(tmp_path, timeout=timeout)),
        max_concurrency=concurrency, report_loader=read_report,
    )


def submit(client, request_id, mode="success"):
    response = client.post(
        "/v1/workflows", json={"request_id": request_id, "inputs": {"mode": mode}},
    )
    assert response.status_code == 202, response.text
    job = response.json()
    assert response.headers["location"] == "/v1/workflows/" + job["job_id"]
    assert job["status"] == "queued"
    return job


def wait_status(client, job_id, states=TERMINAL, *, timeout=8):
    deadline = time.monotonic() + timeout
    latest = None
    while time.monotonic() < deadline:
        response = client.get("/v1/workflows/" + job_id)
        assert response.status_code == 200, response.text
        latest = response.json()
        if latest["status"] in states:
            return latest
        time.sleep(0.02)
    pytest.fail(f"workflow did not reach {states}: {latest}")


def marker(tmp_path, request_id):
    path = tmp_path / "markers" / (request_id + ".json")
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if path.exists():
            return json.loads(path.read_text())
        time.sleep(0.02)
    pytest.fail("trusted CPU subprocess did not publish its test marker")


def process_running(pid):
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        return False
    return state not in {"Z", "X"}


def assert_group_stopped(record):
    deadline = time.monotonic() + 3
    pids = [pid for pid in (record["pid"], record["child_pid"]) if pid is not None]
    while time.monotonic() < deadline:
        if not any(process_running(pid) for pid in pids):
            return
        time.sleep(0.02)
    pytest.fail("an owned trusted subprocess remained running after group cleanup")


def assert_private(text, tmp_path):
    for private in (
        PRIVATE, str(tmp_path), '"argv"', '"cwd"', '"environment"', '"pid"',
        '"external_resource_cost"', '"diagnostics"', '"trace"', '"tasks"',
    ):
        assert private not in text


def test_http_completion_preserves_aggregate_failures_and_counts_real_process_cost(tmp_path):
    with TestClient(cpu_app(tmp_path)) as client:
        job = submit(client, "cpu-completion")
        completed = wait_status(client, job["job_id"])
        assert completed["status"] == "completed"
        assert completed["error_code"] is None
        result = completed["result"]
        assert result["evidence_scope"] == "synthetic_cpu"
        assert result["calibration_gate"]["status"] == "harness_only"
        assert result["scheduled"] == result["completed"] == result["first_attempts"] == 2
        assert result["successes"] == result["known_failures"] == 1
        assert result["recovered_suffixes"] == result["cost"]["replayed_steps"] == 0
        assert result["cost"]["generation_failures"] == 1
        assert result["cost"]["execution_transport_failures"] == 1
        assert result["cost"]["token_cost_complete"] is False
        cost = completed["process_cost"]
        assert cost["launch_attempts"] == cost["started_processes"] == cost["reaped_processes"] == 1
        assert cost["known_user_cpu_seconds"] + cost["known_system_cpu_seconds"] > 0
        assert cost["observed_process_seconds"] > 0
        assert cost["known_stdout_bytes"] > 0 and cost["known_stderr_bytes"] > 0
        assert cost["validation_calls"] == 1 and cost["validation_failures"] == 0
        assert cost["observed_validation_seconds"] > 0 and cost["accounting_complete"] is True
        history = completed["history"]
        assert [row["event"] for row in history] == [
            "admitted", "dispatch_started", "process_started", "process_exited",
            "validation_started", "validation_finished", "completed",
        ]
        assert [row["sequence"] for row in history] == sorted(row["sequence"] for row in history)
        assert len({row["sequence"] for row in history}) == len(history)
        summary = client.get("/v1/workflows")
        assert summary.json()["counts"]["completed"] == summary.json()["jobs"] == 1
        assert summary.json()["process_cost"] == cost
        assert_private(json.dumps(completed) + summary.text, tmp_path)
        recorded = marker(tmp_path, "cpu-completion")
        assert recorded["run_id"] == job["job_id"]
        assert recorded["environment"] == PRIVATE and recorded["cwd"] == str(ROOT)
        assert Path(recorded["output"]).is_dir()
        for suffix in ("stdout.log", "stderr.log", "run/private-trace.txt"):
            assert PRIVATE in (Path(recorded["output"]).parent / suffix).read_text()
        assert (tmp_path / "state").stat().st_mode & 0o777 == 0o700
        assert (tmp_path / "state" / "jobs.sqlite3").stat().st_mode & 0o777 == 0o600
        for path in (
            "/events.jsonl", "/tasks.json", "/plan.json",
            "/v1/workflows/" + job["job_id"] + "/stdout.log",
        ):
            assert client.get(path).status_code == 404


def test_concurrent_http_retries_commit_one_binding_and_conflicts_do_not_dispatch(tmp_path):
    with TestClient(cpu_app(tmp_path)) as client:
        payload = {"inputs": {"mode": "hold"}, "request_id": "same-admission"}
        with ThreadPoolExecutor(max_workers=8) as pool:
            responses = list(pool.map(
                lambda _: client.post("/v1/workflows", json=payload), range(12),
            ))
        assert Counter(response.status_code for response in responses) == {202: 1, 200: 11}
        assert len({response.json()["job_id"] for response in responses}) == 1
        job_id = responses[0].json()["job_id"]
        wait_status(client, job_id, {"running"})
        marker(tmp_path, "same-admission")
        with ThreadPoolExecutor(max_workers=4) as pool:
            conflicts = list(pool.map(
                lambda _: client.post("/v1/workflows", json={
                    "request_id": "same-admission", "inputs": {"mode": "different"},
                }), range(8),
            ))
        assert all(response.status_code == 409 for response in conflicts)
        assert all(response.json() == {"error": {"code": "request_id_conflict"}}
                   for response in conflicts)
        assert client.get("/v1/workflows").json()["jobs"] == 1
        assert (tmp_path / "markers" / "launches.txt").read_text().splitlines() == [
            "same-admission",
        ]
        client.post("/v1/workflows/" + job_id + "/cancel")
        cancelled = wait_status(client, job_id)
        assert cancelled["status"] == "cancelled"
        assert cancelled["process_cost"]["started_processes"] == 1


@pytest.mark.parametrize("payload", [
    {}, [], {"request_id": "../escape"}, {"request_id": True},
    {"request_id": "x", "inputs": None}, {"request_id": "x", "inputs": []},
    {"request_id": "x", "inputs": {"mode": "unknown"}},
    {"request_id": "x", "inputs": {"mode": True}},
    {"request_id": "x", "inputs": {"mode": "success", "tenant": "other"}},
    {"request_id": "x", "inputs": {"mode": "success"}, "command": PRIVATE},
    {"request_id": "x", "inputs": {"mode": "success"}, "environment": {"SECRET": PRIVATE}},
])
def test_http_boundary_rejects_undeclared_or_invalid_inputs_without_echo(tmp_path, payload):
    with TestClient(cpu_app(tmp_path)) as client:
        response = client.post("/v1/workflows", json=payload)
        assert response.status_code == 422
        assert response.json() == {"error": {"code": "invalid_request"}}
        malformed = client.post("/v1/workflows", content='{"request_id":')
        assert malformed.status_code == 422
        assert client.get("/v1/workflows").json()["jobs"] == 0
        assert_private(response.text + malformed.text, tmp_path)


def test_bounded_dispatch_and_cancel_only_admitted_owned_jobs(tmp_path):
    with TestClient(cpu_app(tmp_path, concurrency=2)) as client:
        jobs = [submit(client, f"bounded-{index}", "hold") for index in range(3)]
        records = []
        for index, job in enumerate(jobs[:2]):
            wait_status(client, job["job_id"], {"running"})
            records.append(marker(tmp_path, f"bounded-{index}"))
        assert client.get("/v1/workflows/" + jobs[2]["job_id"]).json()["status"] == "queued"
        summary = client.get("/v1/workflows").json()
        assert summary["counts"]["running"] == 2 and summary["counts"]["queued"] == 1
        unknown = "b" * 32
        assert client.get("/v1/workflows/" + unknown).status_code == 404
        assert client.post("/v1/workflows/" + unknown + "/cancel").status_code == 404
        arbitrary = client.post(
            "/v1/workflows/" + jobs[0]["job_id"] + "/cancel", json={"pid": os.getpid()},
        )
        assert arbitrary.status_code == 422
        queued = client.post("/v1/workflows/" + jobs[2]["job_id"] + "/cancel")
        assert queued.json()["status"] == "cancelled"
        assert queued.json()["process_cost"]["launch_attempts"] == 0
        for job, record in zip(jobs[:2], records, strict=True):
            response = client.post("/v1/workflows/" + job["job_id"] + "/cancel")
            assert response.status_code == 200 and response.json()["status"] == "cancelling"
            cancelled = wait_status(client, job["job_id"])
            assert cancelled["status"] == "cancelled"
            assert cancelled["process_cost"]["nonzero_exits"] == 1
            assert cancelled["process_cost"]["accounting_complete"] is True
            assert cancelled["result"]["unknown_outcomes"] == 1
            assert_group_stopped(record)
            idle = client.post("/v1/workflows/" + job["job_id"] + "/cancel").json()
            assert idle == cancelled
        next_job = submit(client, "after-cancel")
        assert wait_status(client, next_job["job_id"])["status"] == "completed"
        assert not (tmp_path / "markers" / "bounded-2.json").exists()


def test_cancelling_status_survives_report_validation_and_matching_retries(tmp_path):
    validation_started = Event()
    finish_validation = Event()

    def load_report(directory):
        validation_started.set()
        assert finish_validation.wait(timeout=8)
        return read_report(directory)

    state = tmp_path / "state"
    runner = TrustedRunner(**cpu_configuration(tmp_path))
    app = create_app(state, runner, max_concurrency=1, report_loader=load_report)
    with TestClient(app) as client:
        job = submit(client, "cancel-validating", "hold")
        location = "/v1/workflows/" + job["job_id"]
        cancel = location + "/cancel"
        try:
            marker(tmp_path, "cancel-validating")
            response = client.post(cancel)
            assert response.status_code == 200 and response.json()["status"] == "cancelling"
            assert validation_started.wait(timeout=8)

            pending = client.get(location).json()
            assert pending["process_cost"]["pending_validations"] == 1
            assert pending["status"] == "cancelling"
            cancel_retry = client.post(cancel, json={})
            assert cancel_retry.status_code == 200 and cancel_retry.json() == pending
            admit_retry = client.post("/v1/workflows", json={
                "request_id": "cancel-validating", "inputs": {"mode": "hold"},
            })
            assert admit_retry.status_code == 200 and admit_retry.json() == pending
            counts = client.get("/v1/workflows").json()["counts"]
            assert counts["cancelling"] == 1 and counts["validating"] == 0
        finally:
            finish_validation.set()

        cancelled = wait_status(client, job["job_id"])
        assert cancelled["status"] == "cancelled"
        cost = cancelled["process_cost"]
        assert cost["reaped_processes"] == cost["validation_calls"] == 1
        assert cost["validation_failures"] == 0 and cost["accounting_complete"] is True
    with TestClient(cpu_app(tmp_path)) as restarted:
        assert restarted.get(location).json() == cancelled
        assert restarted.post(cancel).json() == cancelled


@pytest.mark.parametrize(
    ("mode", "error", "has_result", "nonzero", "validation_failures"),
    [
        ("fail", "runner_exit", True, 1, 0),
        ("invalid", "aggregate_unavailable", False, 0, 1),
        ("missing", "aggregate_unavailable", False, 0, 1),
    ],
)
def test_process_and_report_failures_are_accounted_without_private_errors(
    tmp_path, mode, error, has_result, nonzero, validation_failures,
):
    with TestClient(cpu_app(tmp_path)) as client:
        job = submit(client, "failed-job", mode)
        result = wait_status(client, job["job_id"])
        assert result["status"] == "failed" and result["error_code"] == error
        assert (result["result"] is not None) == has_result
        assert result["process_cost"]["nonzero_exits"] == nonzero
        assert result["process_cost"]["validation_failures"] == validation_failures
        assert result["process_cost"]["reaped_processes"] == 1
        assert result["process_cost"]["accounting_complete"] is True
        if has_result:
            assert result["result"]["completed"] == 1
            assert result["result"]["known_failures"] == result["result"]["unknown_outcomes"] == 1
        assert_private(json.dumps(result), tmp_path)


def test_launch_failure_does_not_claim_a_started_process_or_success(tmp_path):
    configuration = cpu_configuration(tmp_path)
    configuration["argv"][0] = str(tmp_path / "missing-executable")
    app = create_app(
        tmp_path / "state", TrustedRunner(**configuration), report_loader=read_report,
    )
    with TestClient(app) as client:
        job = submit(client, "launch-failure")
        failed = wait_status(client, job["job_id"])
        assert failed["status"] == "failed" and failed["error_code"] == "runner_launch"
        cost = failed["process_cost"]
        assert cost["launch_attempts"] == cost["launch_failures"] == 1
        assert cost["started_processes"] == cost["reaped_processes"] == 0
        assert cost["validation_calls"] == 0 and cost["accounting_complete"] is True
        assert failed["result"] is None
        assert_private(json.dumps(failed), tmp_path)


def test_deadline_kills_owned_group_and_dispatch_continues(tmp_path):
    with TestClient(cpu_app(tmp_path, timeout=0.5)) as client:
        hanging = submit(client, "deadline", "hold")
        recorded = marker(tmp_path, "deadline")
        queued = submit(client, "after-deadline")
        failed = wait_status(client, hanging["job_id"])
        assert failed["status"] == "failed" and failed["error_code"] == "runner_timeout"
        assert failed["process_cost"]["nonzero_exits"] == 1
        assert failed["process_cost"]["accounting_complete"] is True
        assert_group_stopped(recorded)
        assert wait_status(client, queued["job_id"])["status"] == "completed"


def test_leader_exit_still_cleans_up_its_remaining_process_group(tmp_path):
    with TestClient(cpu_app(tmp_path)) as client:
        job = submit(client, "leader-exits", "descendant")
        recorded = marker(tmp_path, "leader-exits")
        completed = wait_status(client, job["job_id"])
        assert completed["status"] == "completed"
        assert completed["process_cost"]["nonzero_exits"] == 0
        assert_group_stopped(recorded)


def test_clean_shutdown_interrupts_active_job_and_preserves_queued_admission(tmp_path):
    app = cpu_app(tmp_path)
    with TestClient(app) as client:
        active = submit(client, "shutdown-active", "hold")
        wait_status(client, active["job_id"], {"running"})
        recorded = marker(tmp_path, "shutdown-active")
        queued = submit(client, "shutdown-queued")
        assert client.get("/v1/workflows/" + queued["job_id"]).json()["status"] == "queued"
    assert_group_stopped(recorded)
    with TestClient(cpu_app(tmp_path)) as client:
        interrupted = client.get("/v1/workflows/" + active["job_id"]).json()
        assert interrupted["status"] == "interrupted_unknown"
        assert interrupted["process_cost"]["reaped_processes"] == 1
        assert interrupted["process_cost"]["accounting_complete"] is True
        assert wait_status(client, queued["job_id"])["status"] == "completed"
        retry = client.post("/v1/workflows", json={
            "request_id": "shutdown-active", "inputs": {"mode": "hold"},
        })
        assert retry.status_code == 200 and retry.json()["job_id"] == active["job_id"]
        assert retry.json()["status"] == "interrupted_unknown"
    assert Counter((tmp_path / "markers" / "launches.txt").read_text().splitlines()) == {
        "shutdown-active": 1, "shutdown-queued": 1,
    }


def test_second_local_owner_is_rejected_without_reconciling_live_jobs(tmp_path):
    with TestClient(cpu_app(tmp_path)) as first:
        job = submit(first, "live-owner", "hold")
        wait_status(first, job["job_id"], {"running"})
        with pytest.raises(RuntimeError, match="already has a local owner"):
            with TestClient(cpu_app(tmp_path)):
                pass
        assert first.get("/v1/workflows/" + job["job_id"]).json()["status"] == "running"
        first.post("/v1/workflows/" + job["job_id"] + "/cancel")
        assert wait_status(first, job["job_id"])["status"] == "cancelled"


def free_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def wait_server(process, client):
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        assert process.poll() is None, "workflow HTTP server exited during startup"
        try:
            response = client.get("/v1/workflows")
            if response.status_code == 200:
                return
        except httpx.TransportError:
            pass
        time.sleep(0.02)
    pytest.fail("workflow HTTP server did not start")


def stop_server(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def test_real_http_owner_crash_preserves_original_admission_and_reports_unknown_cost(tmp_path):
    pytest.importorskip("uvicorn")
    configuration = tmp_path / "runner.json"
    configuration.write_text(json.dumps(cpu_configuration(tmp_path)))
    state = tmp_path / "state"
    port = free_port()
    argv = [sys.executable, "-B", "-c", OWNER_PROGRAM, str(configuration), str(state), str(port)]
    first = subprocess.Popen(argv, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    second = None
    recorded = None
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=2, trust_env=False) as client:
        try:
            wait_server(first, client)
            active = submit(client, "crashed-active", "hold")
            wait_status(client, active["job_id"], {"running"})
            recorded = marker(tmp_path, "crashed-active")
            queued = submit(client, "crashed-queued")
            assert client.get("/v1/workflows/" + queued["job_id"]).json()["status"] == "queued"
            first.kill()
            first.wait(timeout=5)
            assert process_running(recorded["pid"])
            # The next owner has a changed configuration. Original admission
            # snapshots and matching retries must retain the old binding.
            configuration.write_text(json.dumps(cpu_configuration(
                tmp_path, choices={"other": "fail"}, environment="new-private-environment",
            )))
            second = subprocess.Popen(
                argv, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            wait_server(second, client)
            lost = client.get("/v1/workflows/" + active["job_id"]).json()
            assert lost["status"] == "interrupted_unknown" and lost["error_code"] == "owner_lost"
            assert lost["result"] is None
            assert lost["process_cost"]["started_processes"] == 1
            assert lost["process_cost"]["reaped_processes"] == 0
            assert lost["process_cost"]["unreaped_processes"] == 1
            assert lost["process_cost"]["accounting_complete"] is False
            assert lost["history"][-1]["event"] == "interrupted"
            assert process_running(recorded["pid"])
            recovered_queue = wait_status(client, queued["job_id"])
            assert recovered_queue["status"] == "completed"
            original = marker(tmp_path, "crashed-queued")
            assert original["mode"] == "success" and original["environment"] == PRIVATE
            retry = client.post("/v1/workflows", json={
                "inputs": {"mode": "success"}, "request_id": "crashed-queued",
            })
            assert retry.status_code == 200 and retry.json() == recovered_queue
            conflict = client.post("/v1/workflows", json={
                "inputs": {"mode": "other"}, "request_id": "crashed-queued",
            })
            assert conflict.status_code == 409
            assert client.post("/v1/workflows", json={
                "inputs": {"mode": "success"}, "request_id": "new-admission",
            }).status_code == 422
            idle_cancel = client.post("/v1/workflows/" + active["job_id"] + "/cancel")
            assert idle_cancel.json() == lost and process_running(recorded["pid"])
            summary = client.get("/v1/workflows").json()
            assert summary["counts"]["completed"] == summary["counts"]["interrupted_unknown"] == 1
            assert summary["process_cost"]["started_processes"] == 2
            assert summary["process_cost"]["reaped_processes"] == 1
            assert summary["process_cost"]["accounting_complete"] is False
            assert_private(json.dumps(lost) + json.dumps(recovered_queue), tmp_path)
        finally:
            stop_server(first)
            if second is not None:
                stop_server(second)
            if recorded is not None:
                try:
                    os.killpg(recorded["pid"], signal.SIGKILL)
                except ProcessLookupError:
                    pass
                assert_group_stopped(recorded)
    assert Counter((tmp_path / "markers" / "launches.txt").read_text().splitlines()) == {
        "crashed-active": 1, "crashed-queued": 1,
    }
    with sqlite3.connect(state / "jobs.sqlite3") as database:
        events = database.execute("SELECT sequence FROM events ORDER BY sequence").fetchall()
        assert len(events) == len({sequence for (sequence,) in events})


def test_real_cli_server_runs_normal_ticket_demo_and_only_serves_recomputed_aggregates(tmp_path):
    pytest.importorskip("uvicorn")
    configuration = tmp_path / "runner.json"
    configuration.write_text(json.dumps({
        "argv": [
            sys.executable, "-B", "-m", "wll.cli", "benchmark-ticket-demo", "--output", "{out}",
        ],
        "cwd": str(ROOT), "environment": {"LANG": "C.UTF-8"},
        "timeout_seconds": 30, "terminate_seconds": 0.05,
    }))
    port = free_port()
    process = subprocess.Popen([
        sys.executable, "-B", "-m", "wll.workflow_api", "--runner-config", str(configuration),
        "--state", str(tmp_path / "state"), "--max-concurrency", "1", "--port", str(port),
    ], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=2, trust_env=False) as client:
        try:
            wait_server(process, client)
            admitted = client.post("/v1/workflows", json={"request_id": "normal-ticket-cli"})
            assert admitted.status_code == 202
            completed = wait_status(client, admitted.json()["job_id"], timeout=25)
            assert completed["status"] == "completed"
            report = completed["result"]
            assert report["evidence_scope"] == "synthetic_cpu"
            assert report["calibration_gate"]["status"] == "harness_only"
            assert report["scheduled"] == report["completed"] == report["first_attempts"] == 8
            assert report["successes"] == 8 and report["recovered_suffixes"] == 0
            assert report["cost"]["business_worker_cost_complete"] is True
            assert report["cost"]["known_business_tool_calls"] > 40
            assert report["cost"]["observed_environment_validation_seconds"] > 0
            assert completed["process_cost"]["started_processes"] == 1
            assert completed["process_cost"]["accounting_complete"] is True
            snapshot = client.get("/v1/workflows/" + completed["job_id"]).content
            run = tmp_path / "state" / "jobs" / completed["job_id"] / "run"
            assert (run / "episodes.jsonl").is_file() and (run / "tasks.json").is_file()
            (run / "episodes.jsonl").write_text("private journals changed after snapshot\n")
            assert client.get("/v1/workflows/" + completed["job_id"]).content == snapshot
            assert_private(snapshot.decode(), tmp_path)
            assert "ticketdesk-" not in snapshot.decode()
            retry = client.post("/v1/workflows", json={
                "request_id": "normal-ticket-cli", "inputs": {},
            })
            assert retry.status_code == 200 and retry.content == snapshot
        finally:
            stop_server(process)
    # Uvicorn 0.54 restores and re-raises SIGTERM after lifespan cleanup.
    assert process.returncode in {0, -signal.SIGTERM}
    runner = TrustedRunner(**json.loads(configuration.read_text()))
    with TestClient(create_app(tmp_path / "state", runner)) as restarted:
        assert restarted.get("/v1/workflows/" + completed["job_id"]).json() == completed


def test_real_cli_server_completes_first_attempt_comparison_and_sanitizes_report(tmp_path):
    """Exercise actual comparison reports with an author-defined CPU model."""
    pytest.importorskip("uvicorn")
    from wll.benchmark import report_benchmark

    configuration = tmp_path / "runner.json"
    configuration.write_text(json.dumps({
        "argv": [sys.executable, "-B", "-c", TICKET_COMPARISON_PROGRAM, "{out}"],
        "cwd": str(ROOT), "environment": {"LANG": "C.UTF-8"},
        "inputs": {}, "timeout_seconds": 30, "terminate_seconds": 0.05,
    }))
    state = tmp_path / "state"
    port = free_port()
    process = subprocess.Popen([
        sys.executable, "-B", "-m", "wll.cli", "serve-workflows",
        "--runner-config", str(configuration), "--state", str(state),
        "--max-concurrency", "1", "--port", str(port),
    ], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=2, trust_env=False) as client:
        try:
            wait_server(process, client)
            admitted = client.post("/v1/workflows", json={"request_id": "cpu-comparison"})
            assert admitted.status_code == 202
            completed = wait_status(client, admitted.json()["job_id"], timeout=25)
            assert completed["status"] == "completed", completed
            assert completed["error_code"] is None
            report = completed["result"]
            assert report["evidence_scope"] == "synthetic_cpu"
            assert report["calibration_gate"] == {"status": "not_applicable"}
            assert report["scheduled"] == report["completed"] == report["first_attempts"] == 8
            assert report["recovered_suffixes"] == 0
            cost = completed["process_cost"]
            assert cost["started_processes"] == cost["reaped_processes"] == 1
            assert cost["nonzero_exits"] == cost["validation_failures"] == 0
            assert cost["accounting_complete"] is True

            run = state / "jobs" / completed["job_id"] / "run"
            assert json.loads((run / "plan.json").read_text())["purpose"] == (
                "first_attempt_comparison"
            )
            raw_report = report_benchmark(run)
            assert raw_report["calibration_gate"]["status"] == "not_applicable"
            assert set(raw_report["calibration_gate"]) == {"status", "reasons", "thresholds"}
            assert raw_report["cost"]["external_resource_cost"]["source"] == PRIVATE
            assert (run / "private-trace.txt").read_text() == PRIVATE
            assert PRIVATE in (run.parent / "stdout.log").read_text()
            assert_private(json.dumps(completed), tmp_path)
            assert "ticketdesk-" not in json.dumps(completed)

            retry = client.post("/v1/workflows", json={"request_id": "cpu-comparison"})
            assert retry.status_code == 200 and retry.json() == completed
            summary = client.get("/v1/workflows").json()
            assert summary["jobs"] == summary["counts"]["completed"] == 1
            assert summary["counts"]["failed"] == 0
            assert summary["process_cost"] == cost
            assert client.get(
                "/v1/workflows/" + completed["job_id"] + "/private-trace.txt"
            ).status_code == 404
        finally:
            stop_server(process)
    assert process.returncode in {0, -signal.SIGTERM}
    runner = TrustedRunner(**json.loads(configuration.read_text()))
    with TestClient(create_app(state, runner)) as restarted:
        assert restarted.get("/v1/workflows/" + completed["job_id"]).json() == completed


def test_experimental_openapi_documents_selectors_and_cli_wrapper_delegates(tmp_path, monkeypatch):
    app = cpu_app(tmp_path)
    schema = app.openapi()
    paths = schema["paths"]
    assert paths["/v1/workflows"]["post"]["operationId"] == "experimental_workflow_admit"
    assert paths["/v1/workflows/{job_id}"]["get"]["operationId"] == "experimental_workflow_status"
    assert paths["/v1/workflows/{job_id}/cancel"]["post"]["operationId"] == (
        "experimental_workflow_cancel"
    )
    body = paths["/v1/workflows"]["post"]["requestBody"]["content"]["application/json"]["schema"]
    assert body["additionalProperties"] is False
    assert set(body["required"]) == {"request_id", "inputs"}
    assert body["properties"]["inputs"]["properties"]["mode"]["enum"] == [
        "success", "hold", "fail", "invalid", "missing", "descendant",
    ]
    assert_private(json.dumps(schema), tmp_path)
    configuration = tmp_path / "runner.json"
    configuration.write_text(json.dumps(cpu_configuration(tmp_path)))
    calls = []
    monkeypatch.setattr("wll.workflow_api.serve_workflows", lambda **kwargs: calls.append(kwargs))
    main([
        "--runner-config", str(configuration), "--state", str(tmp_path / "state"),
        "--max-concurrency", "3", "--port", "8766",
    ])
    assert calls[0]["max_concurrency"] == 3 and calls[0]["port"] == 8766
    assert calls[0]["state_directory"] == str(tmp_path / "state")
    assert isinstance(calls[0]["runner"], TrustedRunner)


@pytest.mark.parametrize("changes", [
    {"argv": ["{mode}", "{out}"]},
    {"argv": ["python3", "{undeclared}", "{out}"]},
    {"timeout_seconds": True},
    {"terminate_seconds": float("inf")},
    {"environment": {"INVALID=NAME": "value"}},
    {"inputs": {"tenant": {"other": "other"}}},
])
def test_trusted_configuration_rejects_unsupported_contracts_at_factory_boundary(tmp_path, changes):
    configuration = cpu_configuration(tmp_path)
    configuration.update(changes)
    with pytest.raises(ValueError):
        TrustedRunner(**configuration)


@pytest.mark.parametrize("gate_status", [
    None, "passed", "failed", "not_evaluable", "harness_only", "not_applicable",
])
def test_sanitizer_rejects_typed_field_leakage_and_keeps_unknown_cost_nullable(gate_status):
    report = {
        "evidence_scope": "real_model", "run_status": "finished", "plan_sha256": "b" * 64,
        "scheduled": 2, "completed": 2, "successes": 1, "unknown_outcomes": 0,
        "cost": {"external_resource_cost": {"private": PRIVATE}}, "diagnostics": PRIVATE,
        "calibration_gate": {"status": gate_status, "reasons": [PRIVATE], "thresholds": PRIVATE},
    }
    sanitized = sanitize_report(report)
    assert sanitized["successes"] == 1 and sanitized["known_failures"] is None
    assert sanitized["calibration_gate"] == {"status": gate_status}
    assert sanitized["cost"]["token_cost_complete"] is None
    assert sanitized["recovered_suffixes"] is None
    assert PRIVATE not in json.dumps(sanitized)
    report["successes"] = PRIVATE
    with pytest.raises(ValueError):
        sanitize_report(report)
    report["successes"] = True
    with pytest.raises(ValueError):
        sanitize_report(report)
    report["successes"] = 1
    report["calibration_gate"]["status"] = PRIVATE
    with pytest.raises(ValueError):
        sanitize_report(report)


def test_workflow_module_and_cli_help_keep_optional_dependencies_unloaded():
    program = dedent("""
        import importlib.abc
        import sys

        blocked = {"fastapi", "uvicorn", "httpx", "torch", "transformers", "peft"}
        class BlockOptional(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in blocked:
                    raise ModuleNotFoundError("optional dependency blocked")

        sys.meta_path.insert(0, BlockOptional())
        import wll.workflow_api as api
        assert callable(api.create_app) and callable(api.serve_workflows)
        assert callable(api.WorkflowService)
        assert not any(name.split(".")[0] in blocked for name in sys.modules)
        try:
            api.main(["--help"])
        except SystemExit as error:
            assert error.code == 0
        assert not any(name.split(".")[0] in blocked for name in sys.modules)
    """)
    subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c",
         "import sys\nsys.path.insert(0, sys.argv[1])\n" + program, str(ROOT)],
        check=True, capture_output=True, text=True, timeout=10, cwd=ROOT,
    )


def test_cli_missing_optional_api_dependencies_is_actionable(tmp_path, monkeypatch, capsys):
    if importlib.util.find_spec("uvicorn") is None:
        pytest.skip("uvicorn required to exercise missing FastAPI independently")
    configuration = tmp_path / "runner.json"
    configuration.write_text(json.dumps(cpu_configuration(tmp_path)))
    monkeypatch.setitem(sys.modules, "fastapi", None)
    with pytest.raises(SystemExit) as error:
        main(["--runner-config", str(configuration), "--state", str(tmp_path / "state")])
    assert error.value.code == 2
    assert "install the optional API dependencies" in capsys.readouterr().err
