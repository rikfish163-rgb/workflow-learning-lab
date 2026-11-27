"""Optional, bounded official MCP 2.3 client for the public ticket stdio tools.

The controller fixes the database, tenant, permissions, documentation date and
server retrieval configuration. Model actions use only the public name/arguments
envelope. Importing this module needs the stdlib; connecting loads optional MCP
dependencies.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
from contextlib import ExitStack, asynccontextmanager
from datetime import date
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

SDK_VERSION = "2.3.0"
PROTOCOL_VERSION = "2025-11-25"
MAX_ACTION_BYTES = 65536
MAX_RESPONSE_BYTES = 262144
_MAX_REQUEST_BYTES = MAX_ACTION_BYTES + 4096
_WORKSPACE = Path(__file__).resolve().parents[1]
_IDENTIFIER = r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}"
_PERMISSIONS = frozenset({"ticket:read", "ticket:write", "business:read"})
_DEPENDENCY_ERROR = "The ticket MCP client requires the optional mcp==2.3.0 dependency."
_HANDSHAKE = {
    "protocolVersion": PROTOCOL_VERSION,
    "serverInfo": {"name": "workflow-ticket-agent", "version": "0.1.0"},
    "capabilities": {"tools": {"listChanged": False}},
}


def tool_schemas(*, experimental_batch_updates: bool = False) -> list[dict]:
    """Return detached, pinned public contracts, independently of server code."""
    if type(experimental_batch_updates) is not bool:
        raise ValueError("experimental_batch_updates must be a trusted boolean.")
    identifier = {
        "type": "string", "minLength": 1, "maxLength": 64, "pattern": f"^{_IDENTIFIER}$",
    }
    patch = {
        "type": "object", "additionalProperties": False, "minProperties": 1,
        "properties": {
            "subject": {"type": "string", "minLength": 1, "maxLength": 200},
            "description": {"type": "string", "maxLength": 4000},
            "status": {"type": "string", "enum": ["open", "in_progress", "resolved"]},
            "priority": {"type": "string", "enum": ["low", "normal", "high", "urgent"]},
            "assignee": {"anyOf": [identifier, {"type": "null"}]},
        },
    }
    inputs = {
        "ticket_get": ({"ticket_id": identifier}, ["ticket_id"]),
        "business_query": ({
            "sql": {
                "type": "string", "minLength": 1, "maxLength": 16384,
                "description": (
                    "One SELECT or WITH query. Bind values with ? placeholders. "
                    "Public tables are customers(customer_id, name), "
                    "tickets(ticket_id, customer_id, subject, description, "
                    "status, priority, assignee, version)."
                ),
            },
            "parameters": {
                "type": "array", "maxItems": 32,
                "items": {"anyOf": [
                    {"type": "string", "maxLength": 4000},
                    {"type": "integer", "minimum": -(2**63), "maximum": 2**63 - 1},
                    {"type": "number"}, {"type": "boolean"}, {"type": "null"},
                ]},
            },
            "max_rows": {"type": "integer", "minimum": 1, "maximum": 100, "default": 50},
        }, ["sql", "parameters"]),
        "ticket_update": ({
            "ticket_id": identifier, "request_id": identifier,
            "expected_version": {"type": "integer", "minimum": 1, "maximum": 2**63 - 2},
            "patch": patch,
        }, ["ticket_id", "request_id", "expected_version", "patch"]),
        "ticket_readback": ({
            "ticket_id": identifier, "request_id": identifier,
        }, ["ticket_id", "request_id"]),
        "document_search": ({
            "query": {"type": "string", "minLength": 1, "maxLength": 4096, "pattern": r"\S"},
        }, ["query"]),
    }
    if experimental_batch_updates:
        document_search = inputs.pop("document_search")
        inputs.update({
            "experimental_ticket_batch_update": ({
                "tickets": {
                    "type": "array", "minItems": 1, "maxItems": 25,
                    "items": {
                        "type": "object", "additionalProperties": False,
                        "required": ["ticket_id", "expected_version"],
                        "properties": {
                            "ticket_id": identifier,
                            "expected_version": {"type": "integer", "minimum": 1, "maximum": 2**63 - 2},
                        },
                    },
                },
                "request_id": identifier, "patch": patch,
            }, ["tickets", "request_id", "patch"]),
            "experimental_ticket_batch_readback": ({
                "ticket_ids": {"type": "array", "minItems": 1, "maxItems": 25,
                               "uniqueItems": True, "items": identifier},
                "request_id": identifier,
            }, ["ticket_ids", "request_id"]),
        })
        inputs["document_search"] = document_search
    descriptions = {
        "ticket_get": "Read a ticket in the bound tenant. Requires ticket:read.",
        "business_query": (
            "Query only the bound tenant's public customers and tickets tables. "
            "Requires business:read. Excess rows or work cause query_limit_exceeded."
        ),
        "ticket_update": (
            "Update editable ticket fields with a version check. Requires ticket:write. "
            "Request IDs are tenant-scoped. Identical retries return the committed response."
        ),
        "ticket_readback": (
            "Read the committed request receipt and current ticket. Requires ticket:read. "
            "matches_committed_version indicates whether subsequent writes occurred."
        ),
        "experimental_ticket_batch_update": (
            "Atomically update the complete supplied ticket set after checking every expected version. "
            "Requires ticket:write. One patch applies to every member. Tenant-scoped request IDs bind "
            "the operation and canonical membership. Identical retries return the original committed "
            "receipt. No member commits on rejection."
        ),
        "experimental_ticket_batch_readback": (
            "Read the original batch receipt and every current member in one snapshot. Requires "
            "ticket:read. ticket_ids must equal the entire committed set. Returns committed_tickets, "
            "tickets, row_count, changed_ticket_ids, and matches_committed_version for all members. "
            "Never returns a partial set."
        ),
        "document_search": (
            "Search frozen product documentation in the server's bound context and date. "
            "Returns source/version citations, retrieval scores and context usage."
        ),
    }
    error_schema = {
        "type": "object", "additionalProperties": False,
        "required": ["code", "message", "retryable", "details"],
        "properties": {
            "code": {"type": "string", "enum": [
                "invalid_arguments", "permission_denied", "not_found", "version_conflict",
                "idempotency_conflict", "query_limit_exceeded", "temporary_failure", "storage_error",
            ]},
            "message": {"type": "string"}, "retryable": {"type": "boolean"},
            "details": {"type": "object"},
        },
    }
    output_schema = {
        "type": "object",
        "oneOf": [
            {"required": ["ok", "result"], "additionalProperties": False,
             "properties": {"ok": {"const": True}, "result": {"type": "object"}}},
            {"required": ["ok", "error"], "additionalProperties": False,
             "properties": {"ok": {"const": False}, "error": error_schema}},
        ],
    }
    return [
        {
            "name": name, "description": descriptions[name],
            "inputSchema": {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object", "additionalProperties": False,
                "properties": properties, "required": required,
            },
            "outputSchema": copy.deepcopy(output_schema),
            "annotations": {
                "readOnlyHint": name not in {"ticket_update", "experimental_ticket_batch_update"},
                "idempotentHint": True,
            },
        }
        for name, (properties, required) in inputs.items()
    ]


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


def _check_json(value, *, depth: int = 0, maximum_depth: int = 32) -> None:
    if depth > maximum_depth:
        raise ValueError("JSON nesting exceeds the limit.")
    kind = type(value)
    if kind is dict:
        for key, child in value.items():
            if type(key) is not str:
                raise ValueError("JSON object keys must be strings.")
            key.encode("utf-8")
            _check_json(child, depth=depth + 1, maximum_depth=maximum_depth)
    elif kind is list:
        for child in value:
            _check_json(child, depth=depth + 1, maximum_depth=maximum_depth)
    elif kind is str:
        value.encode("utf-8")
    elif kind is float:
        if not math.isfinite(value):
            raise ValueError("JSON numbers must be finite.")
    elif value is not None and kind not in (int, bool):
        raise ValueError("Only JSON values are accepted.")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON object key.")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError("JSON numbers must be finite.")


def _decode_json(text: str | bytes):
    if type(text) is bytes:
        text = text.decode("utf-8")
    value = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    _check_json(value)
    return value


def _action(action: str | bytes | dict) -> dict:
    if type(action) is dict:
        _check_json(action, maximum_depth=8)
        text = _json(action)
    elif type(action) in (str, bytes):
        if len(action) > MAX_ACTION_BYTES:
            raise ValueError("JSON action exceeds the byte limit.")
        text = action.decode("utf-8") if type(action) is bytes else action
    else:
        raise ValueError("Expected JSON object, text or UTF-8 bytes.")
    if len(text.encode("utf-8")) > MAX_ACTION_BYTES:
        raise ValueError("JSON action exceeds the byte limit.")
    payload = _decode_json(text)
    _check_json(payload, maximum_depth=8)
    if type(payload) is not dict or set(payload) != {"name", "arguments"}:
        raise ValueError("Expected only name and arguments.")
    if type(payload["name"]) is not str or type(payload["arguments"]) is not dict:
        raise ValueError("Invalid tool name or arguments.")
    return payload


def _batch_response_rows(rows, ticket_ids: list[str]) -> dict[str, dict]:
    fields = {"ticket_id", "customer_id", "subject", "description",
              "status", "priority", "assignee", "version"}
    if type(rows) is not list or len(rows) != len(ticket_ids) or any(
        type(row) is not dict or set(row) != fields
        or type(row["version"]) is not int or row["version"] < 1
        for row in rows
    ):
        raise ValueError("Batch response does not contain complete public ticket rows.")
    actual_ids = [row["ticket_id"] for row in rows]
    if actual_ids != sorted(ticket_ids) or len(set(actual_ids)) != len(actual_ids):
        raise ValueError("Batch response membership differs from the complete requested set.")
    return {row["ticket_id"]: row for row in rows}


def _check_batch_result(payload: dict, result: dict) -> None:
    arguments = payload["arguments"]
    update = payload["name"] == "experimental_ticket_batch_update"
    ticket_ids = [row["ticket_id"] for row in arguments["tickets"]] if update else arguments["ticket_ids"]
    if (
        result.get("operation") != "experimental_ticket_batch_update"
        or type(result.get("row_count")) is not int or result["row_count"] != len(ticket_ids)
    ):
        raise ValueError("Batch response operation or row count differs.")
    rows = _batch_response_rows(result.get("tickets"), ticket_ids)
    if update:
        for member in arguments["tickets"]:
            ticket = rows[member["ticket_id"]]
            if ticket["version"] != member["expected_version"] + 1 or any(
                ticket[field] != value for field, value in arguments["patch"].items()
            ):
                raise ValueError("Batch receipt does not match the requested versions and patch.")
        return
    committed = _batch_response_rows(result.get("committed_tickets"), ticket_ids)
    changed = sorted(ticket_id for ticket_id in ticket_ids
                     if rows[ticket_id]["version"] != committed[ticket_id]["version"])
    if (
        result.get("changed_ticket_ids") != changed
        or result.get("matches_committed_version") is not (not changed)
    ):
        raise ValueError("Batch readback evidence contradicts its reported version match.")


class MCPClientError(RuntimeError):
    """A local lifecycle or budget failure, with a JSON controller envelope."""

    def __init__(self, code: str, message: str, *, details: dict | None = None):
        super().__init__(message)
        self.code = code
        self.details = details or {}

    def to_dict(self) -> dict:
        return {"ok": False, "error": {
            "code": self.code, "message": str(self), "retryable": False,
            "details": copy.deepcopy(self.details),
        }}


class MCPTransportError(MCPClientError):
    """Infrastructure failure. A dispatched write may already have committed."""

    def __init__(
        self, *, phase: str, reason: str, request_id: str | None,
        outcome_unknown: bool, cost_summary: dict,
    ):
        super().__init__("transport_error", "The ticket MCP transport failed.", details={
            "kind": "infrastructure", "phase": phase, "reason": reason,
            "request_id": request_id, "outcome_unknown": outcome_unknown,
        })
        self.phase = phase
        self.request_id = request_id
        self.outcome_unknown = outcome_unknown
        self.cost_summary = copy.deepcopy(cost_summary)


def _require_mcp_version() -> None:
    try:
        installed = version("mcp")
    except PackageNotFoundError:
        installed = None
    if installed != SDK_VERSION:
        raise RuntimeError(_DEPENDENCY_ERROR)


def _server_argv(
    database: Path, tenant_id: str, permissions: tuple[str, ...], as_of: date, *,
    documents: Path | None = None, retrieval_method: str = "bm25",
    vector_cache: Path | None = None, min_query_score: float | None = None,
    minimum_dense_score: float | None = None, experimental_batch_updates: bool = False,
):
    # Preserve the executable's venv path. Resolving its symlink loses optional dependencies.
    arguments = [
        sys.executable, "-E", "-s", "-B", "-u", "-m", "wll.cli", "ticket-mcp",
        "--database", str(database), "--tenant", tenant_id,
        "--permissions", *permissions, "--as-of", as_of.isoformat(),
    ]
    if experimental_batch_updates:
        arguments.append("--experimental-batch-updates")
    if retrieval_method != "bm25":
        arguments.extend(["--retrieval-method", retrieval_method])
    for flag, value in (
        ("--documents", documents), ("--vector-cache", vector_cache),
        ("--min-query-score", min_query_score), ("--minimum-dense-score", minimum_dense_score),
    ):
        if value is not None:
            arguments.extend([flag, str(value)])
    return tuple(arguments)


def _server_environment(retrieval_method):
    environment = {"LANG": "C.UTF-8"}
    if retrieval_method != "bm25":
        environment["CUDA_VISIBLE_DEVICES"] = ""
        for name in (
            "HF_HOME", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "OMP_NUM_THREADS",
            "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TOKENIZERS_PARALLELISM",
        ):
            if name in os.environ:
                environment[name] = os.environ[name]
        if "HF_HOME" in environment:
            environment["HF_HOME"] = str(Path(environment["HF_HOME"]).absolute())
    return environment


class _StdioTransport:
    """Bound raw pipe frames before the official session parses MCP messages."""

    def __init__(self, argv, *, environment, deadline, setup_seconds, cleanup_seconds):
        self.argv = argv
        self.environment = dict(environment)
        self.deadline = deadline
        self.setup_seconds = setup_seconds
        self.cleanup_seconds = cleanup_seconds
        self.process = None
        self.pending_id = None
        self.last_result = None
        self.failure = self.cleanup_failure = None
        self.closing = self.stopped = False
        self.requests = self.request_bytes = self.response_bytes = 0

    @asynccontextmanager
    async def streams(self):
        import anyio

        streams = []
        self._stop_lock = anyio.Lock()
        try:
            with anyio.fail_after(min(self.setup_seconds, self.deadline - time.monotonic())):
                self.process = await anyio.open_process(
                    self.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL, cwd=_WORKSPACE, env=self.environment,
                    start_new_session=True,
                )
            read_send, read_receive = anyio.create_memory_object_stream(0)
            write_send, write_receive = anyio.create_memory_object_stream(0)
            streams = [read_send, read_receive, write_send, write_receive]
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(self._read, read_send)
                tasks.start_soon(self._write, write_receive, read_send)
                try:
                    yield read_receive, write_send
                finally:
                    self.closing = True
                    tasks.cancel_scope.cancel()
        finally:
            self.closing = True
            for stream in streams:
                stream.close()
            if self.process is not None:
                with anyio.CancelScope(shield=True):
                    await self.stop()

    async def _fail(self, read_send, reason):
        import anyio

        if self.closing:
            return
        self.failure = self.failure or reason
        read_send.close()
        with anyio.CancelScope(shield=True):
            try:
                await self.stop()
            except (OSError, RuntimeError):
                self.cleanup_failure = "cleanup_failed"

    async def _read(self, read_send):
        import anyio
        from mcp.shared.message import SessionMessage
        from mcp.types import jsonrpc_message_adapter

        received = bytearray()
        try:
            with anyio.fail_after(max(0, self.deadline - time.monotonic())):
                async with read_send:
                    while True:
                        chunk = await self.process.stdout.receive(
                            min(65536, MAX_RESPONSE_BYTES + 1 - len(received)),
                        )
                        self.response_bytes += len(chunk)
                        received.extend(chunk)
                        if len(received) > MAX_RESPONSE_BYTES:
                            raise ValueError("Response exceeds the byte limit.")
                        if b"\n" not in received:
                            continue
                        if not received.endswith(b"\n") or received.count(b"\n") != 1:
                            raise ValueError("Unexpected stdio frame.")
                        raw = _decode_json(bytes(received))
                        if (
                            type(raw) is not dict or raw.get("jsonrpc") != "2.0"
                            or set(raw) not in (
                                {"jsonrpc", "id", "result"}, {"jsonrpc", "id", "error"},
                            )
                            or self.pending_id is None
                            or type(raw["id"]) is not type(self.pending_id)
                            or raw["id"] != self.pending_id
                        ):
                            raise ValueError("Unexpected stdio response ID or envelope.")
                        message = jsonrpc_message_adapter.validate_python(raw, by_name=False)
                        self.last_result = raw.get("result")
                        self.pending_id = None
                        received.clear()
                        await read_send.send(SessionMessage(message))
        except TimeoutError:
            await self._fail(read_send, "time_budget_exceeded")
        except anyio.EndOfStream:
            await self._fail(read_send, "unexpected_eof")
        except (ValueError, UnicodeError, RecursionError):
            await self._fail(read_send, "malformed_response")
        except (OSError, anyio.BrokenResourceError, anyio.ClosedResourceError):
            await self._fail(read_send, "pipe_error")

    async def _write(self, write_receive, read_send):
        import anyio

        try:
            async with write_receive:
                async for message in write_receive:
                    raw = message.message.model_dump(by_alias=True, mode="json", exclude_unset=True)
                    frame = (_json(raw) + "\n").encode("utf-8")
                    if len(frame) > _MAX_REQUEST_BYTES:
                        raise ValueError("Request exceeds the byte limit.")
                    if "id" in raw:
                        if self.pending_id is not None:
                            raise ValueError("Overlapping MCP requests.")
                        self.pending_id = raw["id"]
                        self.requests += 1
                    with anyio.fail_after(max(0, self.deadline - time.monotonic())):
                        await self.process.stdin.send(frame)
                    self.request_bytes += len(frame)
        except TimeoutError:
            await self._fail(read_send, "time_budget_exceeded")
        except (ValueError, UnicodeError):
            await self._fail(read_send, "invalid_request_frame")
        except (OSError, anyio.BrokenResourceError, anyio.ClosedResourceError):
            await self._fail(read_send, "pipe_error")

    def _group_alive(self):
        try:
            os.killpg(self.process.pid, 0)
        except ProcessLookupError:
            return False
        return True

    async def _wait_group(self):
        import anyio

        while self._group_alive() or self.process.returncode is None:
            await anyio.sleep(0.01)

    def _signal_group(self, signum):
        try:
            os.killpg(self.process.pid, signum)
        except ProcessLookupError:
            pass

    async def stop(self):
        import anyio

        async with self._stop_lock:
            if self.stopped:
                if self.cleanup_failure:
                    raise RuntimeError("MCP process cleanup failed.")
                return
            self.closing = True
            deadline = time.monotonic() + self.cleanup_seconds
            grace = self.cleanup_seconds / 3
            try:
                with anyio.move_on_after(grace):
                    await self.process.stdin.aclose()
                    await self._wait_group()
                if self._group_alive():
                    self._signal_group(signal.SIGTERM)
                    with anyio.move_on_after(grace):
                        await self._wait_group()
                if self._group_alive():
                    self._signal_group(signal.SIGKILL)
                with anyio.move_on_after(max(0, deadline - time.monotonic())) as cleanup:
                    await self.process.stdin.aclose()
                    await self.process.stdout.aclose()
                    await self.process.wait()
                    await self._wait_group()
                if cleanup.cancelled_caught or self._group_alive():
                    raise RuntimeError("MCP process cleanup deadline expired.")
            except (OSError, RuntimeError):
                self.cleanup_failure = "cleanup_failed"
                raise
            finally:
                self.stopped = True


class TicketMCPClient:
    """Synchronous execute/dispatch bridge with one official MCP session.

    Construction connects and checks the handshake and all five tool contracts.
    Each dispatch attempt consumes max_calls, including locally invalid actions.
    Calls are serialized. close() releases the session, process group and portal
    thread. Transport failures raise MCPTransportError and close the client.
    """

    def __init__(
        self, database: str | Path, *, tenant_id: str,
        permissions: set[str] | frozenset[str], as_of: date,
        documents: str | Path | None = None, retrieval_method: str = "bm25",
        vector_cache: str | Path | None = None, min_query_score: float | None = None,
        minimum_dense_score: float | None = None, experimental_batch_updates: bool = False,
        max_calls: int = 24, request_timeout: float = 2, wall_seconds: float = 60,
        setup_seconds: float = 5, cleanup_seconds: float = 2,
    ):
        if type(experimental_batch_updates) is not bool:
            raise ValueError("experimental_batch_updates must be a trusted boolean.")
        self._experimental_batch_updates = experimental_batch_updates
        if os.name != "posix":
            raise ValueError("The ticket MCP client requires POSIX process groups.")
        if type(tenant_id) is not str or not re.fullmatch(_IDENTIFIER, tenant_id, flags=re.ASCII):
            raise ValueError("Invalid trusted tenant identifier.")
        if (
            type(permissions) not in (set, frozenset) or not permissions
            or not permissions <= _PERMISSIONS
        ):
            raise ValueError("Expected a nonempty trusted set of ticket permissions.")
        if type(as_of) is not date:
            raise ValueError("as_of must be a trusted date.")
        database = Path(database).absolute()
        if not database.is_file():
            raise ValueError("database must be an existing synthetic database file.")
        if type(retrieval_method) is not str or retrieval_method not in ("bm25", "dense", "hybrid"):
            raise ValueError("retrieval_method must be bm25, dense, or hybrid.")
        for name, value in (
            ("min_query_score", min_query_score), ("minimum_dense_score", minimum_dense_score),
        ):
            if value is None:
                continue
            if retrieval_method != "hybrid":
                raise ValueError(f"{name} is supported only for hybrid retrieval.")
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")
        if minimum_dense_score is not None and not -1 <= minimum_dense_score <= 1:
            raise ValueError("minimum_dense_score must be between -1 and 1.")
        if retrieval_method in ("dense", "hybrid") and vector_cache is None:
            raise ValueError("dense and hybrid retrieval require vector_cache.")
        if documents is not None:
            documents = Path(documents).absolute()
            if not documents.is_file():
                raise ValueError("documents must be an existing product-reference JSON file.")
        if vector_cache is not None:
            vector_cache = Path(vector_cache).absolute()
            if vector_cache.exists() and not vector_cache.is_file():
                raise ValueError("vector_cache must name a file, not a directory.")
        if type(max_calls) is not int or not 1 <= max_calls <= 1000:
            raise ValueError("max_calls must be an integer between 1 and 1000.")
        limits = {
            "request_timeout": (request_timeout, 60), "wall_seconds": (wall_seconds, 900),
            "setup_seconds": (setup_seconds, 30), "cleanup_seconds": (cleanup_seconds, 30),
        }
        for name, (value, maximum) in limits.items():
            if (
                type(value) not in (int, float) or not math.isfinite(value)
                or not 0 < value <= maximum
            ):
                raise ValueError(f"Invalid trusted {name}.")
        _require_mcp_version()
        try:
            from anyio.from_thread import start_blocking_portal
        except ImportError:
            raise RuntimeError(_DEPENDENCY_ERROR) from None

        self._lock = threading.RLock()
        self._stack = ExitStack()
        self._closed = False
        self._close_error = None
        self._max_calls = max_calls
        self._request_timeout = request_timeout
        self._started = time.monotonic()
        self._deadline = self._started + wall_seconds
        self._metadata = {
            "tenant_id": tenant_id, "permissions": sorted(permissions),
            "product_context": {"product": "ticketdesk", "api_version": "v1"},
            "document_date": as_of.isoformat(), "tools": tool_schemas(
                experimental_batch_updates=experimental_batch_updates,
            ),
            "budgets": {
                "max_calls": max_calls, "request_timeout": request_timeout,
                "wall_seconds": wall_seconds, "setup_seconds": setup_seconds,
                "cleanup_seconds": cleanup_seconds,
                "max_action_bytes": MAX_ACTION_BYTES, "max_response_bytes": MAX_RESPONSE_BYTES,
            },
        }
        self._cost = {
            "actions_received": 0, "actions_rejected_locally": 0,
            "dispatch_requests": 0, "dispatch_responses": 0, "tool_errors": 0,
            "write_attempts": 0, "readback_rows": 0,
            "transport_errors": 0, "outcome_unknown": False,
            "setup_seconds": 0.0, "dispatch_seconds": 0.0, "cleanup_seconds": 0.0,
            "cleanup_verified": False,
        }
        self._transport = _StdioTransport(
            _server_argv(
                database, tenant_id, tuple(sorted(permissions)), as_of,
                documents=documents, retrieval_method=retrieval_method, vector_cache=vector_cache,
                min_query_score=min_query_score, minimum_dense_score=minimum_dense_score,
                experimental_batch_updates=experimental_batch_updates,
            ),
            environment=_server_environment(retrieval_method),
            deadline=self._deadline, setup_seconds=setup_seconds, cleanup_seconds=cleanup_seconds,
        )
        try:
            self._portal = self._stack.enter_context(
                start_blocking_portal(backend="asyncio", name="wll-ticket-mcp"),
            )
            self._stack.enter_context(self._portal.wrap_async_context_manager(self._connect()))
        except BaseException as error:
            self._cost["setup_seconds"] = time.monotonic() - self._started
            try:
                self.close()
            except MCPTransportError:
                pass
            if not isinstance(error, Exception):
                raise
            raise self._transport_error("initialize", error) from None
        self._cost["setup_seconds"] = time.monotonic() - self._started

    @asynccontextmanager
    async def _connect(self):
        import anyio
        from jsonschema import Draft202012Validator
        from mcp import ClientSession
        from mcp.types import Implementation

        async with self._transport.streams() as (read, write):
            async with ClientSession(
                read, write, read_timeout_seconds=self._request_timeout,
                client_info=Implementation(name="workflow-ticket-client", version="0.1.0"),
            ) as session:
                remaining_setup = min(
                    self._transport.setup_seconds - (time.monotonic() - self._started),
                    self._deadline - time.monotonic(),
                )
                with anyio.fail_after(max(0, remaining_setup)):
                    await session.initialize()
                    if _json(self._transport.last_result) != _json(_HANDSHAKE):
                        raise ValueError("Unsupported ticket MCP handshake.")
                    listed = await session.list_tools()
                    definitions = self.list_tools()
                    if (
                        listed.next_cursor is not None
                        or _json(self._transport.last_result) != _json({"tools": definitions})
                    ):
                        raise ValueError("Unsupported ticket MCP tool contracts.")
                    self._inputs = {
                        tool["name"]: Draft202012Validator(tool["inputSchema"])
                        for tool in definitions
                    }
                    self._output = Draft202012Validator(definitions[0]["outputSchema"])
                    self._session = session
                yield

    @property
    def public_metadata(self) -> dict:
        return copy.deepcopy(self._metadata)

    def list_tools(self) -> list[dict]:
        """Return the detached contracts verified during initialization."""
        return tool_schemas(experimental_batch_updates=self._experimental_batch_updates)

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def process_id(self) -> int | None:
        process = self._transport.process
        return process.pid if process is not None else None

    @property
    def cost_summary(self) -> dict:
        process = self._transport.process
        return {
            **self._cost, "closed": self.closed,
            "rpc_requests": self._transport.requests,
            "request_bytes": self._transport.request_bytes,
            "response_bytes": self._transport.response_bytes,
            "worker_exit_code": process.returncode if process is not None else None,
        }

    def _transport_error(self, phase, error, *, request_id=None, outcome_unknown=False):
        self._cost["transport_errors"] += 1
        self._cost["outcome_unknown"] |= outcome_unknown
        reason = self._transport.failure or (
            "timeout" if isinstance(error, TimeoutError) else "protocol_or_transport_error"
        )
        if phase == "close":
            reason = "cleanup_failed"
        return MCPTransportError(
            phase=phase, reason=reason, request_id=request_id,
            outcome_unknown=outcome_unknown, cost_summary=self.cost_summary,
        )

    async def _call(self, payload):
        import anyio

        timeout = min(self._request_timeout, self._deadline - time.monotonic())
        started = time.monotonic()
        with anyio.fail_after(max(0, timeout)):
            response = await self._session.call_tool(
                payload["name"], payload["arguments"], read_timeout_seconds=timeout,
            )
            parsed = response.model_dump(by_alias=True, mode="json", exclude_unset=True)
            if _json(parsed) != _json(self._transport.last_result):
                raise ValueError("MCP response fields changed during parsing.")
            body = response.structured_content
            if (
                type(body) is not dict or not self._output.is_valid(body)
                or type(body.get("ok")) is not bool
                or response.is_error is not (not body["ok"])
                or len(response.content) != 1 or response.content[0].type != "text"
            ):
                raise ValueError("Invalid structured tool response.")
            _check_json(body)
            text_body = _decode_json(response.content[0].text)
            if _json(text_body) != _json(body):
                raise ValueError("Tool text and structured response differ.")
            if body["ok"] and payload["name"] in {
                "ticket_update", "ticket_readback",
                "experimental_ticket_batch_update", "experimental_ticket_batch_readback",
            }:
                if body["result"].get("request_id") != payload["arguments"]["request_id"]:
                    raise ValueError("Tool response request ID differs.")
            if body["ok"] and payload["name"] in {
                "experimental_ticket_batch_update", "experimental_ticket_batch_readback",
            }:
                _check_batch_result(payload, body["result"])
            if self._transport.failure or time.monotonic() - started >= timeout:
                raise TimeoutError("Tool response deadline expired.")
            return copy.deepcopy(body)

    def dispatch(self, action: str | bytes | dict) -> dict:
        """Return tool envelopes. Raise infrastructure failures for controller accounting."""
        with self._lock:
            self._cost["actions_received"] += 1
            if self.closed:
                self._cost["actions_rejected_locally"] += 1
                raise MCPClientError("execution_closed", "Ticket MCP execution is closed.")
            if self._cost["actions_received"] > self._max_calls:
                self._cost["actions_rejected_locally"] += 1
                self.close()
                raise MCPClientError("request_budget_exceeded", "The ticket MCP call budget is exhausted.")
            if time.monotonic() >= self._deadline:
                self._cost["actions_rejected_locally"] += 1
                self.close()
                raise MCPClientError("time_budget_exceeded", "The ticket MCP wall budget is exhausted.")
            try:
                payload = _action(action)
                if payload["name"] == "ticket_update":
                    self._cost["write_attempts"] += 1
                elif payload["name"] == "experimental_ticket_batch_update":
                    members = payload["arguments"].get("tickets")
                    self._cost["write_attempts"] += len(members) if type(members) is list else 0
                if payload["name"] not in self._inputs or not self._inputs[payload["name"]].is_valid(
                    payload["arguments"],
                ):
                    raise ValueError("Arguments do not match the pinned tool schema.")
            except (ValueError, UnicodeError, RecursionError):
                self._cost["actions_rejected_locally"] += 1
                return MCPClientError("invalid_arguments", "Invalid ticket MCP action.").to_dict()

            started = time.monotonic()
            requests_before = self._transport.requests
            self._cost["dispatch_requests"] += 1
            try:
                if self._transport.failure:
                    raise OSError("The MCP pipe has failed.")
                reply = self._portal.call(self._call, payload)
            except BaseException as error:
                self._cost["dispatch_seconds"] += time.monotonic() - started
                unknown = self._transport.requests > requests_before
                try:
                    self.close()
                except MCPTransportError:
                    pass
                if not isinstance(error, Exception):
                    raise
                raise self._transport_error(
                    "tools/call", error, request_id=payload["arguments"].get("request_id"),
                    outcome_unknown=unknown,
                ) from None
            self._cost["dispatch_seconds"] += time.monotonic() - started
            self._cost["dispatch_responses"] += 1
            self._cost["tool_errors"] += int(not reply["ok"])
            if reply["ok"] and payload["name"] in {"ticket_readback", "experimental_ticket_batch_readback"}:
                self._cost["readback_rows"] += (
                    1 if payload["name"] == "ticket_readback" else reply["result"]["row_count"]
                )
            return reply

    def call_tool(self, name: str, arguments: dict) -> dict:
        return self.dispatch({"name": name, "arguments": arguments})

    def execute(self, action: str | bytes | dict) -> str:
        """Use the TicketEnvironment action/JSON-observation calling convention."""
        return _json(self.dispatch(action))

    def close(self) -> None:
        with self._lock:
            if self.closed:
                if self._close_error:
                    raise self._close_error
                return
            self._closed = True
            started = time.monotonic()
            try:
                self._stack.close()
                self._cost["cleanup_verified"] = (
                    self._transport.process is None
                    or self._transport.stopped and self._transport.cleanup_failure is None
                )
            except Exception as error:
                self._cost["cleanup_seconds"] = time.monotonic() - started
                self._close_error = self._transport_error("close", error)
                raise self._close_error from None
            finally:
                self._cost["cleanup_seconds"] = time.monotonic() - started

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def add_client_configuration_arguments(parser: argparse.ArgumentParser) -> None:
    """Expose server retrieval settings and existing client time budgets on both CLIs."""
    parser.add_argument(
        "--experimental-batch-updates", action="store_true",
        help="Opt into bounded atomic same-patch ticket updates and complete-set readback",
    )
    parser.add_argument("--documents", help="Product-reference JSON corpus for document_search")
    parser.add_argument("--retrieval-method", choices=("bm25", "dense", "hybrid"), default="bm25")
    parser.add_argument("--vector-cache", help="Immutable CPU embedding cache for dense or hybrid")
    parser.add_argument("--min-query-score", type=float, help="Inclusive hybrid RRF query floor")
    parser.add_argument(
        "--minimum-dense-score", type=float, help="Inclusive hybrid maximum-cosine query floor",
    )
    parser.add_argument("--request-timeout", type=float, default=2, help="Client call budget in seconds (default: 2)")
    parser.add_argument("--setup-seconds", type=float, default=5, help="Client setup budget in seconds (default: 5)")


def main(argv: list[str] | None = None) -> int:
    """Callable module CLI for a trusted scope and one action or tool listing."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True)
    parser.add_argument("--tenant", required=True)
    parser.add_argument("--permissions", nargs="+", required=True)
    parser.add_argument("--as-of", required=True, type=date.fromisoformat)
    add_client_configuration_arguments(parser)
    operation = parser.add_mutually_exclusive_group(required=True)
    operation.add_argument("--action", help="One JSON name/arguments action")
    operation.add_argument("--list-tools", action="store_true")
    args = parser.parse_args(argv)
    try:
        with TicketMCPClient(
            args.database, tenant_id=args.tenant,
            permissions=set(args.permissions), as_of=args.as_of,
            documents=args.documents, retrieval_method=args.retrieval_method,
            vector_cache=args.vector_cache, min_query_score=args.min_query_score,
            minimum_dense_score=args.minimum_dense_score,
            request_timeout=args.request_timeout, setup_seconds=args.setup_seconds,
            **({"experimental_batch_updates": True} if args.experimental_batch_updates else {}),
        ) as client:
            reply = {"ok": True, "result": {"tools": client.list_tools()}} if args.list_tools else (
                client.dispatch(args.action)
            )
        print(_json(reply))
        return 0 if reply["ok"] else 2
    except MCPTransportError as error:
        print(_json(error.to_dict()))
        return 1
    except MCPClientError as error:
        print(_json(error.to_dict()))
        return 2
    except (ValueError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
