"""Native JSON episodes with a stopped execution parent and a separate scorer.

The default worker is a pipe bridge to the frozen native controller and worker.
It runs in its own bounded, CPU-only systemd user unit. Scoring runs in a second
unit after the first unit and its worker have stopped. Imports start no worker
and load no AppWorld tasks, evaluator, model, or accelerator.

Injected workers implement ``request(envelope)``, ``finish()`` and ``abort()``.
``finish`` returns the private receipt binding and independently observed exit
information used below. Injected scorers use ``score_saved_task``'s signature
and its content-free result contract. These injection points support CPU tests.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import re
import socket
import stat
import subprocess
import sys
import time
import uuid
from functools import partial
from pathlib import Path

COMPLETION_TOOL = "supervisor__complete_task"
PUBLIC_TOOL_NAMES = (
    "api_docs__show_app_descriptions",
    "api_docs__show_api_descriptions",
    "api_docs__show_api_doc",
    COMPLETION_TOOL,
)
BOOTSTRAP_ACTIONS = (
    {"name": PUBLIC_TOOL_NAMES[0], "arguments": {}},
    {"name": PUBLIC_TOOL_NAMES[1], "arguments": {"app_name": "APP"}},
    {"name": PUBLIC_TOOL_NAMES[2], "arguments": {"app_name": "APP", "api_name": "API"}},
)
ENVIRONMENT_RANDOM_SEED = 100
_IDENTIFIER = re.compile(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", re.ASCII)
_TASK_ID = re.compile(r"[0-9a-f]{7}_[1-9][0-9]*", re.ASCII)
_EXPERIMENT = re.compile(r"[A-Za-z0-9_-]{1,128}", re.ASCII)
_HASH = re.compile(r"[0-9a-f]{64}", re.ASCII)
_WORKER_UNIT = re.compile(r"wll-native-worker-([0-9a-f]{16})-[0-9a-f]{32}\.service")
_COST_KEYS = ("action_attempts", "api_invocations", "upstream_requests")
_MAX_ACTION_BYTES = 65536
_MAX_FRAME_BYTES = 6 * 65536 + 4096


class NativeEnvironmentError(RuntimeError):
    """Content-free terminal lifecycle error with an unknown task outcome."""

    outcome_unknown = True


class NativeEnvironmentTransportError(NativeEnvironmentError):
    """Transport, cleanup or saved-state evidence is unavailable."""


class NativeEnvironmentScoringError(NativeEnvironmentError):
    """Independent validation failed or returned an unknown outcome."""


def _json(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, allow_nan=False,
                      separators=(",", ":"))


def _parse_action(action):
    from scripts.native_appworld_tools import (
        _RESERVED_ARGUMENTS,
        ToolDispatchError,
        _check_depth,
        _check_json_values,
        _reject_constant,
        _unique_object,
    )

    if type(action) is not str:
        raise ToolDispatchError("The action must be UTF-8 JSON text.")
    try:
        if len(action.encode("utf-8")) > _MAX_ACTION_BYTES:
            raise ToolDispatchError("The action exceeds the byte limit.")
        _check_depth(action, 32)
        payload = json.loads(action, object_pairs_hook=_unique_object,
                             parse_constant=_reject_constant)
        _check_json_values(payload)
    except (ValueError, UnicodeError, RecursionError):
        raise ToolDispatchError("Invalid JSON action.") from None
    if type(payload) is not dict or set(payload) != {"name", "arguments"}:
        raise ToolDispatchError("Expected only name and arguments fields.")
    name, arguments = payload["name"], payload["arguments"]
    if type(name) is not str or name.count("__") != 1 or type(arguments) is not dict:
        raise ToolDispatchError("Expected a public tool name and an arguments object.")
    app, api = name.split("__")
    if app == "admin" or not _IDENTIFIER.fullmatch(app) or not _IDENTIFIER.fullmatch(api):
        raise ToolDispatchError("Invalid public tool name.")
    if _RESERVED_ARGUMENTS.intersection(arguments) or any(
            not _IDENTIFIER.fullmatch(key) for key in arguments):
        raise ToolDispatchError("Unexpected or reserved arguments.")
    if app == "api_docs":
        for key in ("app_name", "api_name"):
            value = arguments.get(key)
            if value is not None and (type(value) is not str
                                      or not _IDENTIFIER.fullmatch(value)
                                      or (key == "app_name" and value == "admin")):
                raise ToolDispatchError("Invalid public documentation name.")
    return payload


def _private_read(path, limit=_MAX_FRAME_BYTES):
    """Read an unchanged, owned, exclusive regular file without following links."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        before = os.fstat(fd)
        if (not stat.S_ISREG(before.st_mode) or before.st_uid != os.geteuid()
                or stat.S_IMODE(before.st_mode) != 0o600 or before.st_nlink != 1
                or before.st_size > limit):
            raise NativeEnvironmentTransportError("Native private evidence is unavailable.")
        chunks, remaining = [], limit + 1
        while remaining:
            chunk = os.read(fd, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
        after, named = os.fstat(fd), os.stat(path, follow_symlinks=False)
        identity = ("st_dev", "st_ino", "st_mode", "st_uid", "st_nlink", "st_size",
                    "st_mtime_ns", "st_ctime_ns")
        if (len(data) > limit or len(data) != before.st_size or not data.endswith(b"\n")
                or any(getattr(before, key) != getattr(after, key)
                       or getattr(after, key) != getattr(named, key) for key in identity)):
            raise NativeEnvironmentTransportError("Native private evidence is unavailable.")
        return data
    finally:
        os.close(fd)


class NativeAppWorldEnvironment:
    """Injectable ``execute/completed/evaluate/close`` adapter for the normal runner.

    ``run_dir`` is fresh and private in the real entry point. ``seed`` records the
    external controller seed, while the frozen AppWorld worker uses seed 100.
    Policy generation and token costs belong to the caller's benchmark journal.
    Only public metadata and API observations may enter policy messages.
    ``cost_summary`` and ``execution_receipt_binding`` are trusted reporting data.
    """

    def __init__(self, task_id, experiment_name, run_dir, *, max_actions, max_api_requests,
                 rpc_timeout=120, wall_seconds=900, setup_seconds=30, cleanup_seconds=60,
                 scoring_seconds=120, seed=17, is_policy_episode=True, worker=None, scorer=None):
        values = (rpc_timeout, setup_seconds, cleanup_seconds, scoring_seconds)
        if (type(task_id) is not str or not _TASK_ID.fullmatch(task_id)
                or type(experiment_name) is not str or not _EXPERIMENT.fullmatch(experiment_name)
                or any(type(value) is not int or value < 1
                       for value in (max_actions, max_api_requests, wall_seconds))
                or any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                       for value in values)
                or wall_seconds <= setup_seconds + cleanup_seconds
                or type(seed) is not int or not 0 <= seed < 2**31
                or type(is_policy_episode) is not bool):
            raise ValueError("Invalid native environment configuration.")
        path = Path(run_dir)
        if not path.is_absolute() or os.fspath(run_dir) != str(path) or ".." in path.parts:
            raise ValueError("Native run directory must be absolute and canonical.")
        from scripts.native_appworld_worker_client import NativeWorkerClient

        self.task_id, self.experiment_name, self.run_dir = task_id, experiment_name, path
        self.max_actions, self.max_api_requests = max_actions, max_api_requests
        self.is_policy_episode = is_policy_episode
        self._verifier = object.__new__(NativeWorkerClient)
        self._verifier._task_id, self._verifier._experiment_name = task_id, experiment_name
        self._verifier._max_actions, self._verifier._max_api_requests = max_actions, max_api_requests
        self._verifier._cost = dict.fromkeys(_COST_KEYS, 0)
        self._verifier._freshness = {
            "last_successful_save_through_attempt": None, "current_state_saved": False,
            "score_eligible": False, "outcome_unknown": False, "unknown_cost": False,
        }
        self._terminal = self._declared_complete = self._close_attempted = False
        self._evaluated = False
        self._close_error = self._score_error = self._score = self._binding = self._receipt = None
        self._cost = {
            "actions_received": 0, "actions_rejected_locally": 0, "dispatch_requests": 0,
            "execution_close_calls": 0, "execution_close_seconds": 0.0,
            "execution_closed": False, "execution_parent_exit_code": None,
            "validation_calls": 0, "validation_seconds": 0.0, "validation_status": "unstarted",
            "outcome_unknown": False, "worker_cost_complete": True,
        }
        self._worker = worker
        self._scorer = scorer or partial(_score_in_process, scoring_seconds=scoring_seconds)
        try:
            if self._worker is None:
                self._worker = _NativeExecution(
                    task_id, experiment_name, path, max_actions=max_actions,
                    max_api_requests=max_api_requests, rpc_timeout=rpc_timeout,
                    wall_seconds=wall_seconds, setup_seconds=setup_seconds,
                    cleanup_seconds=cleanup_seconds, seed=seed,
                    is_policy_episode=is_policy_episode)
            reply = self._request({"op": "metadata"})
            from scripts.native_appworld_actor import _metadata_text

            self._metadata = json.loads(_metadata_text(reply["result"]))
        except BaseException as error:
            self._cost.update(outcome_unknown=True, worker_cost_complete=False)
            self._terminal = True
            try:
                self.close()
            except Exception:
                pass
            if not isinstance(error, Exception):
                raise
            raise NativeEnvironmentTransportError("Native task setup failed.") from None

    @property
    def public_metadata(self):
        return copy.deepcopy(self._metadata)

    @property
    def cost_summary(self):
        return {**self._cost, "worker_cost": self._verifier._cost.copy(),
                "environment_random_seed": ENVIRONMENT_RANDOM_SEED}

    @property
    def execution_receipt_binding(self):
        return copy.deepcopy(self._binding)

    def _request(self, request):
        try:
            reply = self._worker.request(request)
            self._verifier._validate_reply(reply, request["op"])
            self._verifier._cost = reply["cost"].copy()
            self._verifier._freshness = reply["freshness"].copy()
            return reply
        except BaseException as error:
            self._cost.update(outcome_unknown=True, worker_cost_complete=False)
            self._terminal = True
            if not isinstance(error, Exception):
                raise
            raise NativeEnvironmentTransportError("Native worker transport failed.") from None

    def execute(self, action):
        from scripts.native_appworld_tools import ToolDispatchError

        if self._terminal:
            raise NativeEnvironmentError("Native execution is terminal.")
        self._cost["actions_received"] += 1
        try:
            if self._declared_complete:
                raise ToolDispatchError("The task has already declared completion.")
            if self._cost["actions_received"] > self.max_actions:
                raise ToolDispatchError("The action attempt budget has been reached.")
            payload = _parse_action(action)
            if max(self._verifier._cost["upstream_requests"],
                   self._verifier._cost["api_invocations"]) >= self.max_api_requests:
                raise ToolDispatchError("The API request budget has been reached.")
        except ToolDispatchError as error:
            self._cost["actions_rejected_locally"] += 1
            return _json({"ok": False, "error_type": "ToolDispatchError", "message": str(error)})
        self._cost["dispatch_requests"] += 1
        reply = self._request({"op": "dispatch", "action": action})
        if reply["ok"] and payload["name"] == COMPLETION_TOOL:
            self._declared_complete = True
        return _json({key: value for key, value in reply.items()
                      if key not in {"cost", "freshness"}})

    def completed(self):
        return self._declared_complete

    def _bind_receipt(self, evidence):
        required = {"receipt_path", "receipt_sha256", "parent_unit_name", "parent_exit_code",
                    "parent_stopped", "worker_stopped"}
        if (type(evidence) is not dict or set(evidence) != required
                or evidence["receipt_path"] != str(self.run_dir / "execution-receipt.json")
                or type(evidence["receipt_sha256"]) is not str
                or not _HASH.fullmatch(evidence["receipt_sha256"])
                or type(evidence["parent_exit_code"]) is not int
                or evidence["parent_exit_code"] != 0
                or evidence["parent_stopped"] is not True or evidence["worker_stopped"] is not True
                or type(evidence["parent_unit_name"]) is not str
                or not re.fullmatch(r"wll-native-execution-[0-9a-f]{32}\.service",
                                    evidence["parent_unit_name"])):
            raise NativeEnvironmentTransportError("Native execution closure is unknown.")
        raw = _private_read(evidence["receipt_path"])
        from scripts.native_appworld_worker_client import ASSET_ROOT, _decode, _encode, _same

        if hashlib.sha256(raw).hexdigest() != evidence["receipt_sha256"]:
            raise NativeEnvironmentTransportError("Native execution receipt differs.")
        receipt = _decode(raw)
        if type(receipt) is not dict:
            raise NativeEnvironmentTransportError("Native execution receipt differs.")
        snapshot, outcome = receipt.get("snapshot"), receipt.get("actor_outcome")
        if (receipt.get("status") != "saved_and_closed" or receipt.get("task_id") != self.task_id
                or receipt.get("experiment_name") != self.experiment_name
                or receipt.get("is_policy_episode") is not self.is_policy_episode
                or type(receipt.get("worker_exit_code")) is not int
                or receipt["worker_exit_code"] != 0 or type(snapshot) is not dict
                or type(outcome) is not dict or outcome.get("outcome_unknown") is not False
                or outcome.get("unknown_cost") is not False
                or outcome.get("status") != (
                    "model_reported_complete" if self._declared_complete else "incomplete")
                or not _same(snapshot.get("cost"), self._verifier._cost)
                or type(snapshot.get("manifest_sha256")) is not str
                or not _HASH.fullmatch(snapshot["manifest_sha256"])
                or type(outcome.get("cost")) is not dict
                or not _same({key: outcome["cost"].get(key) for key in _COST_KEYS},
                             self._verifier._cost)):
            raise NativeEnvironmentTransportError("Native saved state is unknown.")
        expected_digest = hashlib.sha256(
            (self.task_id + self.experiment_name + str(self.run_dir / "worker")).encode()
        ).hexdigest()[:16]
        unit_match = (_WORKER_UNIT.fullmatch(snapshot["unit_name"])
                      if type(snapshot.get("unit_name")) is str else None)
        profile = receipt.get("worker_profile")
        if (set(snapshot) != {"unit_name", "db_path", "files", "cost", "manifest_sha256"}
                or type(snapshot["unit_name"]) is not str
                or unit_match is None or unit_match.group(1) != expected_digest
                or type(profile) is not dict or profile.get("unit_name") != snapshot["unit_name"]
                or snapshot["db_path"] != str(
                    ASSET_ROOT / "experiments" / "outputs" / self.experiment_name / "tasks"
                    / self.task_id / "dbs")
                or type(snapshot["files"]) is not list or not snapshot["files"]
                or hashlib.sha256(_encode({key: snapshot[key] for key in (
                    "unit_name", "db_path", "files", "cost")})).hexdigest()
                != snapshot["manifest_sha256"]):
            raise NativeEnvironmentTransportError("Native saved-state manifest differs.")
        self._receipt = receipt
        self._binding = {key: evidence[key] for key in (
            "receipt_path", "receipt_sha256", "parent_unit_name")}
        self._cost.update(execution_closed=True, execution_parent_exit_code=0)

    def close(self):
        """Run execution cleanup once. Failed cleanup stays a terminal error."""
        if self._close_attempted:
            if self._close_error is not None:
                raise self._close_error from None
            if not self._cost["execution_closed"]:
                raise NativeEnvironmentTransportError("Native execution closure is in progress.")
            return
        self._close_attempted = self._terminal = True
        self._cost["execution_close_calls"] += 1
        started = time.monotonic()
        try:
            if self._worker is None:
                raise NativeEnvironmentTransportError("Native execution closure is unknown.")
            if self._cost["outcome_unknown"]:
                result = self._worker.abort()
                if (type(result) is not dict or result.get("parent_stopped") is not True
                        or result.get("worker_stopped") is not True):
                    raise NativeEnvironmentTransportError("Native execution closure is unknown.")
                self._cost["execution_closed"] = True
            else:
                self._bind_receipt(self._worker.finish())
        except BaseException as error:
            self._cost.update(outcome_unknown=True, worker_cost_complete=False)
            try:
                result = self._worker.abort()
                self._cost["execution_closed"] = (
                    type(result) is dict and result.get("parent_stopped") is True
                    and result.get("worker_stopped") is True)
            except Exception:
                self._cost["execution_closed"] = False
            self._close_error = NativeEnvironmentTransportError("Native execution closure is unknown.")
            if not isinstance(error, Exception):
                raise
            raise self._close_error from None
        finally:
            self._cost["execution_close_seconds"] += time.monotonic() - started

    def evaluate(self):
        """Stop execution, bind its durable receipt, then consume a private score."""
        if self._evaluated:
            if self._score_error is not None:
                raise self._score_error from None
            if type(self._score) is not bool:
                raise NativeEnvironmentScoringError("Native independent scoring is in progress.")
            return self._score
        self._evaluated = self._terminal = True
        try:
            self.close()
            if self._binding is None or self._cost["outcome_unknown"]:
                raise NativeEnvironmentScoringError("Native task outcome is unknown.")
            self._cost["validation_calls"] += 1
            started = time.monotonic()
            try:
                binding = self._binding
                result = self._scorer(
                    binding["receipt_path"], binding["receipt_sha256"], self.run_dir / "score",
                    parent_unit_name=binding["parent_unit_name"])
            finally:
                self._cost["validation_seconds"] += time.monotonic() - started
            required = {"status", "success", "receipt_sha256", "manifest_sha256", "is_policy_episode"}
            if (type(result) is not dict or set(result) != required or result["status"] != "scored"
                    or type(result["success"]) is not bool
                    or result["receipt_sha256"] != binding["receipt_sha256"]
                    or result["manifest_sha256"] != self._receipt["snapshot"]["manifest_sha256"]
                    or result["is_policy_episode"] is not self.is_policy_episode):
                raise NativeEnvironmentScoringError("Native task outcome is unknown.")
            self._score = result["success"]
            self._cost["validation_status"] = "scored"
            return self._score
        except BaseException as error:
            self._cost.update(outcome_unknown=True, validation_status="unknown")
            self._score_error = NativeEnvironmentScoringError("Native independent scoring failed.")
            if not isinstance(error, Exception):
                raise
            raise self._score_error from None


def _unit_command(module, unit, arguments, *, seconds):
    from scripts import native_appworld_worker_client as client

    root = Path(__file__).resolve().parents[1]
    environment = {key: os.environ[key] for key in (
        "PATH", "HOME", "USER", "LOGNAME", "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS",
    ) if key in os.environ}
    environment.update(CUDA_VISIBLE_DEVICES="", TMPDIR=str(client.RUNTIME_TMP),
                       PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED="17", LANG="C.UTF-8")
    bootstrap = (
        "import os,runpy,sys;assert sys.flags.no_user_site and sys.flags.safe_path;"
        "assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';"
        "sys.path.insert(0," + repr(str(root)) + ");"
        "runpy.run_module(" + repr(module) + ",run_name='__main__')")
    return [
        client.SYSTEMD_RUN, "--user", "--pipe", "--wait", "--quiet",
        "--unit=" + unit, "--description=" + unit, "--working-directory=" + str(root),
        *["--property=" + value for value in (
            "MemoryMax=3G", "CPUQuota=200%", "TasksMax=128", "NoNewPrivileges=yes",
            "RestrictAddressFamilies=AF_UNIX", "KillMode=control-group", "UMask=0077",
            f"RuntimeMaxSec={seconds}",
        )],
        "--", "/usr/bin/env", "-i",
        *[f"{key}={value}" for key, value in sorted(environment.items())],
        client.PYTHON, "-s", "-P", "-B", "-c", bootstrap, *arguments,
    ]


def _unit_stopped(unit, *, description, stop=False):
    from scripts.native_appworld_worker_client import SYSTEMCTL

    def inspect():
        result = subprocess.run(
            [SYSTEMCTL, "--user", "show", unit, "--property=MainPID", "--property=Description",
             "--property=ControlGroup"], stdin=subprocess.DEVNULL, capture_output=True,
            timeout=5, check=False)
        if result.returncode or len(result.stdout) > 8192:
            raise NativeEnvironmentTransportError("Native unit state is unknown.")
        values = dict(line.split("=", 1) for line in result.stdout.decode("ascii").splitlines())
        if (values.get("Description") not in (description, unit)
                or not re.fullmatch(r"[0-9]+", values.get("MainPID", ""))):
            raise NativeEnvironmentTransportError("Native unit identity is unknown.")
        return values

    state = inspect()
    if state["MainPID"] != "0" and stop:
        if state["Description"] != description:
            raise NativeEnvironmentTransportError("Native unit identity is unknown.")
        subprocess.run([SYSTEMCTL, "--user", "stop", unit], stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10, check=True)
        state = inspect()
    if state["MainPID"] != "0":
        raise NativeEnvironmentTransportError("Native execution is still running.")
    group = state.get("ControlGroup", "")
    if group:
        if not group.startswith("/") or ".." in Path(group).parts:
            raise NativeEnvironmentTransportError("Native cgroup state is unknown.")
        directory = Path("/sys/fs/cgroup") / group.lstrip("/")
        if directory.exists() and (directory / "cgroup.procs").read_text().strip():
            raise NativeEnvironmentTransportError("Native execution is still running.")
    return True


class _NativeExecution:
    """Private pipe bridge to one frozen controller, never a policy interpreter."""

    def __init__(self, task_id, experiment_name, run_dir, **configuration):
        from scripts import native_appworld_worker_client as client

        self._process = self._stderr = None
        self._finished = self._aborted = False
        self._binding = None
        self._worker_unit = None
        self.task_id, self.experiment_name, self.run_dir = task_id, experiment_name, run_dir
        self.unit_name = "wll-native-execution-" + uuid.uuid4().hex + ".service"
        self._configuration = configuration
        if socket.gethostname() != "amax":
            raise NativeEnvironmentTransportError("Native execution requires the registered host.")
        if run_dir.parent == client.PRIVATE_STATE_ROOT:
            fd = client._open_directory(run_dir.parent)
            try:
                client._private(fd, directory=True)
            except BaseException:
                os.close(fd)
                raise
        else:
            fd = client._private_tree(run_dir.parent)
        try:
            os.mkdir(run_dir.name, mode=0o700, dir_fd=fd)
            os.fsync(fd)
        finally:
            os.close(fd)
        fd = client._private_tree(run_dir)
        try:
            self._stderr = client._exclusive(fd, "execution-bridge.stderr.log")
            config = {"task_id": task_id, "experiment_name": experiment_name,
                      "run_dir": str(run_dir), **configuration}
            command = _unit_command(
                "wll.native_environment", self.unit_name, ["--execution-config", _json(config)],
                seconds=configuration["wall_seconds"] + 10)
            self._deadline = time.monotonic() + configuration["wall_seconds"]
            self._process = subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._stderr,
                bufsize=0, close_fds=True)
            os.set_blocking(self._process.stdin.fileno(), False)
            os.set_blocking(self._process.stdout.fileno(), False)
        except BaseException:
            try:
                self.abort()
            except Exception:
                pass
            raise
        finally:
            os.close(fd)

    def _receive(self, seconds):
        from scripts.native_appworld_worker_client import _decode, _read_line

        deadline = min(self._deadline, time.monotonic() + seconds)
        return _decode(_read_line(self._process.stdout.fileno(), deadline))

    def _send(self, request, seconds):
        from scripts.native_appworld_worker_client import _write_all

        deadline = min(self._deadline, time.monotonic() + seconds)
        _write_all(self._process.stdin.fileno(), (_json(request) + "\n").encode("ascii"), deadline)

    def request(self, request):
        if self._finished or self._aborted:
            raise NativeEnvironmentTransportError("Native execution is terminal.")
        if request == {"op": "metadata"}:
            packet = self._receive(self._configuration["setup_seconds"])
            if type(packet) is not dict or set(packet) != {"event", "reply", "worker_unit"}:
                raise NativeEnvironmentTransportError("Native metadata transport failed.")
            self._worker_unit = packet["worker_unit"]
            expected = hashlib.sha256(
                (self.task_id + self.experiment_name + str(self.run_dir / "worker")).encode()
            ).hexdigest()[:16]
            match = _WORKER_UNIT.fullmatch(self._worker_unit)
            if packet["event"] != "metadata" or match is None or match.group(1) != expected:
                raise NativeEnvironmentTransportError("Native worker identity is unknown.")
            return packet["reply"]
        if (type(request) is not dict or set(request) != {"op", "action"}
                or request["op"] != "dispatch" or type(request["action"]) is not str):
            raise NativeEnvironmentTransportError("Invalid native controller operation.")
        self._send(request, self._configuration["rpc_timeout"])
        packet = self._receive(self._configuration["rpc_timeout"])
        if type(packet) is not dict or set(packet) != {"event", "reply"} or packet["event"] != "reply":
            raise NativeEnvironmentTransportError("Native dispatch transport failed.")
        return packet["reply"]

    def finish(self):
        if self._finished:
            return self._binding.copy()
        if self._aborted:
            raise NativeEnvironmentTransportError("Native execution was aborted.")
        self._send({"op": "close"}, self._configuration["cleanup_seconds"])
        self._process.stdin.close()
        packet = self._receive(self._configuration["cleanup_seconds"])
        code = self._process.wait(timeout=self._configuration["cleanup_seconds"])
        if (type(packet) is not dict or packet != {"event": "execution_closed"}
                or type(code) is not int or code != 0):
            raise NativeEnvironmentTransportError("Native execution closure is unknown.")
        _unit_stopped(self.unit_name, description=self.unit_name)
        token = self._worker_unit.rsplit("-", 1)[1].removesuffix(".service")
        _unit_stopped(self._worker_unit, description="wll-native-worker:" + token)
        raw = _private_read(self.run_dir / "execution-receipt.json")
        self._binding = {
            "receipt_path": str(self.run_dir / "execution-receipt.json"),
            "receipt_sha256": hashlib.sha256(raw).hexdigest(), "parent_unit_name": self.unit_name,
            "parent_exit_code": code, "parent_stopped": True, "worker_stopped": True,
        }
        self._finished = True
        self._release()
        return self._binding.copy()

    def _release(self):
        if self._process is not None:
            for pipe in (self._process.stdin, self._process.stdout):
                if pipe is not None:
                    pipe.close()
        if self._stderr is not None:
            self._stderr.close()
            self._stderr = None

    def abort(self):
        if self._finished or self._aborted:
            return {"parent_stopped": True, "worker_stopped": True}
        try:
            _unit_stopped(self.unit_name, description=self.unit_name, stop=True)
            if self._process is not None:
                if self._process.poll() is None:
                    self._process.kill()
                self._process.wait(timeout=10)
            path = self.run_dir / "worker" / "transport.jsonl"
            if self._worker_unit is None and path.exists():
                from scripts.native_appworld_worker_client import _decode

                first = _decode(_private_read(path, limit=64 * 1024 * 1024).splitlines()[0])
                self._worker_unit = first.get("unit") if first.get("event") == "launch_intent" else None
                if self._worker_unit is None:
                    raise NativeEnvironmentTransportError("Native worker identity is unknown.")
            if self._worker_unit is not None:
                digest = hashlib.sha256(
                    (self.task_id + self.experiment_name + str(self.run_dir / "worker")).encode()
                ).hexdigest()[:16]
                match = _WORKER_UNIT.fullmatch(self._worker_unit)
                if match is None or match.group(1) != digest:
                    raise NativeEnvironmentTransportError("Native worker identity is unknown.")
                token = self._worker_unit.rsplit("-", 1)[1].removesuffix(".service")
                _unit_stopped(self._worker_unit, description="wll-native-worker:" + token, stop=True)
            self._aborted = True
            return {"parent_stopped": True, "worker_stopped": True}
        finally:
            self._release()


def _bridge_actor(worker, model, token_counter, *, metadata, limits, seed, record, clock,
                  **unused):
    """Dispatch only parent-owned JSON envelopes, leaving lifecycle to run_task."""
    from scripts.native_appworld_actor import _is_completion
    from scripts.native_appworld_worker_client import _decode, _read_line

    reply = worker.request({"op": "metadata"})
    sys.stdout.write(_json({"event": "metadata", "reply": reply, "worker_unit": worker.unit_name}) + "\n")
    sys.stdout.flush()
    cost, completed = reply["cost"].copy(), False
    deadline = clock() + limits.wall_seconds
    while True:
        request = _decode(_read_line(sys.stdin.buffer.fileno(), deadline))
        if request == {"op": "close"}:
            return {
                "status": "model_reported_complete" if completed else "incomplete",
                "stop_reason": "supervisor_complete" if completed else "external_runner_stop",
                "outcome_unknown": False, "unknown_cost": False,
                "cost": {**cost, "generations": 0, "prompt_tokens": 0, "completion_tokens": 0},
                "generation_cost_scope": "External benchmark journal owns generation and token costs.",
            }
        if (type(request) is not dict or set(request) != {"op", "action"}
                or request["op"] != "dispatch" or type(request["action"]) is not str or completed):
            raise NativeEnvironmentTransportError("Invalid native controller operation.")
        _parse_action(request["action"])
        record({"event": "external_dispatch_intent"})
        reply = worker.request(request, timeout=min(limits.wall_seconds, deadline - clock()))
        cost = reply["cost"].copy()
        record({"event": "external_dispatch_result", "cost": cost})
        sys.stdout.write(_json({"event": "reply", "reply": reply}) + "\n")
        sys.stdout.flush()
        completed = reply["ok"] and _is_completion(request["action"])


def _execution_main(configuration):
    from scripts.native_appworld_actor import ActorLimits
    from scripts.native_appworld_controller import run_task
    from scripts.native_appworld_worker_client_006 import NativeWorkerClient

    class ExternalPolicy:
        deadline = None

        def check_health(self):
            return {"generation_owner": "external_benchmark", "local_model_calls": 0}

    actor_seconds = (configuration["wall_seconds"] - configuration["setup_seconds"]
                     - configuration["cleanup_seconds"])
    limits = ActorLimits(
        max_generations=configuration["max_actions"], max_actions=configuration["max_actions"],
        max_api_requests=configuration["max_api_requests"], max_input_tokens=1,
        max_prompt_tokens_total=1, max_completion_tokens_total=1, max_new_tokens=1,
        wall_seconds=actor_seconds)
    receipt = run_task(
        configuration["task_id"], configuration["experiment_name"], configuration["run_dir"],
        limits=limits, seed=configuration["seed"], model=ExternalPolicy(), token_counter=None,
        rpc_timeout=configuration["rpc_timeout"], worker_wall_seconds=configuration["wall_seconds"],
        setup_seconds=configuration["setup_seconds"], cleanup_seconds=configuration["cleanup_seconds"],
        is_policy_episode=configuration["is_policy_episode"], _worker_factory=NativeWorkerClient,
        _actor=_bridge_actor)
    if receipt["status"] != "saved_and_closed":
        return 1
    sys.stdout.write(_json({"event": "execution_closed"}) + "\n")
    sys.stdout.flush()
    return 0


def _score_in_process(receipt_path, expected_receipt_sha256, out_dir, *, parent_unit_name,
                      scoring_seconds):
    from scripts import native_appworld_worker_client as client

    path = Path(out_dir)
    fd = client._private_tree(path.parent)
    try:
        os.mkdir(path.name, mode=0o700, dir_fd=fd)
        log = client._exclusive(fd, "independent-scorer.stderr.log")
        os.fsync(fd)
    finally:
        os.close(fd)
    unit = "wll-native-validation-" + uuid.uuid4().hex + ".service"
    command = _unit_command(
        "scripts.native_appworld_scorer", unit,
        ["--receipt", str(receipt_path), "--receipt-sha256", expected_receipt_sha256,
         "--out-dir", str(path), "--parent-unit-name", parent_unit_name],
        seconds=scoring_seconds)
    process = None
    released = False
    try:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                   close_fds=True)
        code = process.wait(timeout=scoring_seconds + 10)
        _unit_stopped(unit, description=unit)
        released = True
        result = client._decode(_private_read(path / "scoring-result.json"))
        if code != 0 and result.get("status") == "scored":
            raise NativeEnvironmentScoringError("Native scorer exit is unknown.")
        return result
    finally:
        try:
            if process is not None and not released:
                _unit_stopped(unit, description=unit, stop=True)
                if process.poll() is None:
                    process.kill()
                process.wait(timeout=10)
        finally:
            log.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-config", required=True)
    args = parser.parse_args(argv)
    try:
        return _execution_main(json.loads(args.execution_config))
    except Exception:
        sys.stderr.write("Native execution bridge failed; inspect private state.\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
