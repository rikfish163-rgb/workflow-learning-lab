"""Synthetic, train-only ticket workflows executed by a trusted JSON subprocess.

The subprocess loads business tools and frozen product references. Its input is
JSON data routed through a fixed dispatch table. Task requests, private scoring
criteria and the independent validator stay in the controller. A completion
declaration stops and reaps execution before validation opens the database.

Generation and replay costs belong to the caller's rollout journal. Environment
cost summaries account for setup, every dispatch, errors, closure and validation.
The deterministic CPU model exercises the harness and uses UTF-8 byte usage.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import selectors
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time
from collections import Counter
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import date
from itertools import pairwise
from pathlib import Path
from types import MappingProxyType
from uuid import uuid4

# Isolated script execution explicitly adds this trusted package's root. The
# worker exits below before controller task definitions and scoring are loaded.
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wll.document_retrieval import SYNTHETIC_PRODUCT_DOCUMENTS, BM25Index
from wll.protocol import Task, fingerprint
from wll.ticket_tools import (
    MAX_ACTION_BYTES,
    TicketToolError,
    TicketTools,
    _batch_tickets,
    _check_json,
    _identifier,
    _integer,
    _json_action,
    _object,
    _patch,
    _reject_constant,
    _text,
    _unique_object,
    initialize_database,
)
from wll.ticket_tools import tool_schemas as business_tool_schemas

ENVIRONMENT_ID = "synthetic-ticket-workflow-v1"
DOCUMENT_DATE = date(2026, 11, 21)
PRODUCT_CONTEXT = MappingProxyType({"product": "ticketdesk", "api_version": "v1"})
TENANT_ID = "synthetic-support"
PERMISSIONS = frozenset({"ticket:read", "ticket:write", "business:read"})
CALIBRATION_SEEDS = (17,)
MAX_DOCUMENT_QUERY_CHARS = 4096
_MAX_FRAME_BYTES = 262144
_MAX_REQUEST_BYTES = MAX_ACTION_BYTES + 4096
_FIXTURES = frozenset({"none", "temporary_update_once", "version_conflict_once"})
_WORKER_COST_KEYS = (
    "dispatch_requests", "tool_errors", "document_searches", "business_queries",
    "write_attempts", "committed_writes", "idempotent_retries", "fixture_events",
)
_DOCUMENT_INDEX = BM25Index(
    SYNTHETIC_PRODUCT_DOCUMENTS, top_k=3, max_tokens=2048, max_chars=4096,
)
DOCUMENT_INDEX_SHA256 = _DOCUMENT_INDEX.index_sha256


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


def _decode(text: str | bytes):
    result = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    _check_json(result)
    return result


def workflow_tool_schemas(*, experimental_batch_updates: bool = False) -> list[dict]:
    """Return detached business, document_search and finish JSON tool schemas."""
    definitions = business_tool_schemas(experimental_batch_updates=experimental_batch_updates)
    definitions.append({
        "name": "document_search",
        "description": (
            "Search frozen synthetic product documentation with the bound product context "
            "and reference date. Returns complete source/version citations and context usage."
        ),
        "inputSchema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object", "additionalProperties": False, "required": ["query"],
            "properties": {
                "query": {
                    "type": "string", "minLength": 1,
                    "maxLength": MAX_DOCUMENT_QUERY_CHARS, "pattern": r"\S",
                },
            },
        },
        "outputSchema": copy.deepcopy(definitions[0]["outputSchema"]),
        "annotations": {"readOnlyHint": True, "idempotentHint": True},
    })
    definitions.append({
        "name": "finish",
        "description": (
            "Declare completion after verifying the requested business changes. "
            "Use status fail when unable to complete. Acceptance closes tool execution."
        ),
        "inputSchema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object", "additionalProperties": False, "required": [],
            "properties": {
                "status": {"type": "string", "enum": ["success", "fail"], "default": "success"},
            },
        },
        "outputSchema": copy.deepcopy(definitions[0]["outputSchema"]),
        "annotations": {"readOnlyHint": False, "idempotentHint": True},
    })
    return definitions


def _positive_number(value, *, maximum: float) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and 0 < value <= maximum


class _FixtureTools(TicketTools):
    """Inject one declared business fault before the first valid matching write."""

    def __init__(self, database, *, fixture, experimental_batch_updates=False):
        super().__init__(
            database, tenant_id=TENANT_ID, permissions=PERMISSIONS,
            experimental_batch_updates=experimental_batch_updates,
        )
        self._fixture = fixture
        self.fixture_events = 0

    def ticket_update(self, *, ticket_id, request_id, expected_version, patch):
        if self._fixture != "none":
            self._require("ticket_update")
            _identifier(ticket_id)
            _identifier(request_id)
            _integer(expected_version, maximum=2**63 - 2)
            _patch(patch)
            with self._transaction() as connection:
                current = self._ticket(connection, ticket_id)
            if current["version"] == expected_version:
                self._inject_fixture(ticket_id, expected_version)
        return super().ticket_update(
            ticket_id=ticket_id, request_id=request_id,
            expected_version=expected_version, patch=patch,
        )


    def _inject_fixture(self, ticket_id, expected_version):
        fixture, self._fixture = self._fixture, "none"
        self.fixture_events += 1
        if fixture == "temporary_update_once":
            raise TicketToolError(
                "temporary_failure",
                "The synthetic service is temporarily busy. Retry the same request.",
                retryable=True,
            )
        # This declared concurrent revision has no model write receipt.
        with self._transaction(write=True) as connection:
            connection.execute(
                "UPDATE tickets SET version = version + 1 "
                "WHERE tenant_id = ? AND ticket_id = ? AND version = ?",
                (TENANT_ID, ticket_id, expected_version),
            )

    def experimental_ticket_batch_update(self, *, tickets, request_id, patch):
        if self._fixture != "none":
            self._require("experimental_ticket_batch_update")
            tickets = _batch_tickets(tickets)
            _identifier(request_id)
            _patch(patch)
            with self._transaction() as connection:
                existing = connection.execute(
                    "SELECT request_id FROM write_requests WHERE tenant_id = ? AND request_id = ?",
                    (TENANT_ID, request_id),
                ).fetchone()
                current = [self._ticket(connection, member["ticket_id"]) for member in tickets]
            if existing is None and all(
                ticket["version"] == member["expected_version"]
                for member, ticket in zip(tickets, current, strict=True)
            ):
                first = tickets[0]
                self._inject_fixture(first["ticket_id"], first["expected_version"])
        return super().experimental_ticket_batch_update(tickets=tickets, request_id=request_id, patch=patch)


def _document_search(arguments) -> dict:
    _object(arguments, {"query"})
    query = _text(arguments["query"], maximum=MAX_DOCUMENT_QUERY_CHARS)
    if not query.strip():
        raise TicketToolError("invalid_arguments", "The document query must contain text.")
    result = _DOCUMENT_INDEX.search(query, context=PRODUCT_CONTEXT, as_of=DOCUMENT_DATE)
    return {
        "hits": [asdict(hit) for hit in result.hits], "context": result.context,
        "token_count": result.token_count, "character_count": result.character_count,
        "token_counter_id": result.token_counter_id, "index_sha256": result.index_sha256,
    }


def _worker_limits(wall_seconds: float, cleanup_seconds: float) -> None:
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
    resource.setrlimit(resource.RLIMIT_FSIZE, (8 * 1024 * 1024, 8 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
    cpu_seconds = math.ceil(wall_seconds) + 1
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
    signal.setitimer(signal.ITIMER_REAL, wall_seconds + cleanup_seconds)


def _worker_reply(request_id: int, reply: dict, cost: dict) -> None:
    frame = (_json({"id": request_id, "reply": reply, "cost": cost}) + "\n").encode("utf-8")
    if len(frame) > _MAX_FRAME_BYTES:
        raise ValueError("Worker response exceeds the transport limit.")
    sys.stdout.buffer.write(frame)
    sys.stdout.buffer.flush()


def _worker_main(database: str) -> int:
    """Serve bounded JSON RPC without loading controller cases or the validator."""
    first = sys.stdin.buffer.readline(_MAX_REQUEST_BYTES + 1)
    if not first.endswith(b"\n") or len(first) > _MAX_REQUEST_BYTES:
        return 2
    request = _object(_decode(first), {"id", "op", "configuration"})
    if type(request["id"]) is not int or request["id"] != 1 or request["op"] != "initialize":
        return 2
    configuration = _object(
        request["configuration"], {"fixture", "max_requests", "wall_seconds", "cleanup_seconds"},
        {"experimental_batch_updates"},
    )
    if (
        type(configuration.get("experimental_batch_updates", False)) is not bool
        or type(configuration["fixture"]) is not str or configuration["fixture"] not in _FIXTURES
        or type(configuration["max_requests"]) is not int
        or not 1 <= configuration["max_requests"] <= 1000
        or not _positive_number(configuration["wall_seconds"], maximum=900)
        or not _positive_number(configuration["cleanup_seconds"], maximum=30)
    ):
        return 2
    _worker_limits(configuration["wall_seconds"], configuration["cleanup_seconds"])
    store = _FixtureTools(
        database, fixture=configuration["fixture"],
        experimental_batch_updates=configuration.get("experimental_batch_updates", False),
    )
    cost = dict.fromkeys(_WORKER_COST_KEYS, 0)
    with store._transaction() as connection:
        committed_requests = {row["request_id"] for row in connection.execute(
            "SELECT request_id FROM write_requests WHERE tenant_id = ?", (TENANT_ID,),
        )}
    deadline = time.monotonic() + configuration["wall_seconds"]
    _worker_reply(1, {"ok": True, "result": {}}, cost)
    expected_id = 2
    while True:
        frame = sys.stdin.buffer.readline(_MAX_REQUEST_BYTES + 1)
        if not frame:
            return 0
        if not frame.endswith(b"\n") or len(frame) > _MAX_REQUEST_BYTES:
            return 2
        request = _decode(frame)
        if (
            type(request) is not dict or type(request.get("id")) is not int
            or request["id"] != expected_id
        ):
            return 2
        expected_id += 1
        if request.get("op") == "close" and set(request) == {"id", "op"}:
            _worker_reply(request["id"], {"ok": True, "result": {}}, cost)
            return 0
        _object(request, {"id", "op", "action"})
        if request["op"] != "dispatch":
            return 2
        cost["dispatch_requests"] += 1
        try:
            if cost["dispatch_requests"] > configuration["max_requests"]:
                raise TicketToolError("request_budget_exceeded", "The tool request budget is exhausted.")
            if time.monotonic() >= deadline:
                raise TicketToolError("time_budget_exceeded", "The execution time budget is exhausted.")
            action = _json_action(request["action"])
            name = action["name"]
            if name == "document_search":
                cost["document_searches"] += 1
                reply = {"ok": True, "result": _document_search(action["arguments"])}
            else:
                if name == "business_query":
                    cost["business_queries"] += 1
                if name == "ticket_update":
                    cost["write_attempts"] += 1
                elif name == "experimental_ticket_batch_update":
                    members = action["arguments"].get("tickets") if type(action["arguments"]) is dict else None
                    cost["write_attempts"] += len(members) if type(members) is list else 0
                reply = store.dispatch(action)
                if name in ("ticket_update", "experimental_ticket_batch_update") and reply["ok"]:
                    request_id = action["arguments"]["request_id"]
                    rows = 1 if name == "ticket_update" else reply["result"]["row_count"]
                    if request_id in committed_requests:
                        cost["idempotent_retries"] += rows
                    else:
                        committed_requests.add(request_id)
                        cost["committed_writes"] += rows
            _check_json(reply)
        except TicketToolError as error:
            reply = {"ok": False, "error": error.to_dict()}
        if not reply["ok"]:
            cost["tool_errors"] += 1
        cost["fixture_events"] = store.fixture_events
        _worker_reply(request["id"], reply, cost)


# The isolated subprocess terminates here. It never constructs Task objects,
# reads private criteria or imports the rollout/model/benchmark implementation.
if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(2)
    try:
        raise SystemExit(_worker_main(sys.argv[1]))
    except Exception:
        raise SystemExit(2) from None


@dataclass(frozen=True)
class _Case:
    task_id: str
    instruction: str
    changes: tuple[tuple[str, tuple[tuple[str, str], ...]], ...]
    fixture: str = "none"
    split: str = "train"
    initial_data: dict | None = None


_CASES = (
    _Case(
        "ticketdesk-routing_1",
        "For customer 'Synthetic Cedar Works', assign the ticket with subject "
        "'Webhook delivery failures' to 'specialist.webhooks' and set its status to 'in_progress'.",
        (("T-101", (("assignee", "specialist.webhooks"), ("status", "in_progress"))),),
    ),
    _Case(
        "ticketdesk-routing_2",
        "For customer 'Synthetic Birch Studio', assign the ticket with subject "
        "'SSO invitation request' to 'specialist.identity' and set its status to 'in_progress'.",
        (("T-102", (("assignee", "specialist.identity"), ("status", "in_progress"))),),
        fixture="version_conflict_once",
    ),
    _Case(
        "ticketdesk-priority_1",
        "For customer 'Synthetic Harbor Merchants', set the priority of all open tickets to 'urgent'.",
        (("T-201", (("priority", "urgent"),)), ("T-202", (("priority", "urgent"),))),
    ),
    _Case(
        "ticketdesk-priority_2",
        "For customer 'Synthetic Delta Goods', set the priority of all open tickets to 'high'.",
        (("T-204", (("priority", "high"),)), ("T-205", (("priority", "high"),))),
    ),
    _Case(
        "ticketdesk-resolution_1",
        "For customer 'Synthetic River Analytics', set the status of the ticket with subject "
        "'Duplicate invoice export' to 'resolved'.",
        (("T-301", (("status", "resolved"),)),),
    ),
    _Case(
        "ticketdesk-resolution_2",
        "For customer 'Synthetic Maple Workshop', set the status of the ticket with subject "
        "'Restored dashboard access' to 'resolved'.",
        (("T-302", (("status", "resolved"),)),),
        fixture="temporary_update_once",
    ),
    _Case(
        "ticketdesk-correction_1",
        "For customer 'Synthetic Aster Labs', replace the description of the ticket with subject "
        "'Keyboard shortcut question' with 'Support request concerns exporting shortcut preferences.'.",
        (("T-401", (("description", "Support request concerns exporting shortcut preferences."),)),),
    ),
    _Case(
        "ticketdesk-correction_2",
        "For customer 'Synthetic Elm Services', replace the description of the ticket with subject "
        "'CSV formatting question' with 'Support request concerns preserving leading zeros in CSV exports.'.",
        (("T-402", (("description", "Support request concerns preserving leading zeros in CSV exports."),)),),
    ),
)
CALIBRATION_TASK_IDS = tuple(case.task_id for case in _CASES)


def synthetic_data() -> dict:
    """Return fresh business-only synthetic records shared by all eight cases."""
    customers = [
        {"tenant_id": TENANT_ID, "customer_id": customer_id, "name": name}
        for customer_id, name in (
            ("C-101", "Synthetic Cedar Works"), ("C-102", "Synthetic Birch Studio"),
            ("C-201", "Synthetic Harbor Merchants"), ("C-202", "Synthetic Delta Goods"),
            ("C-301", "Synthetic River Analytics"), ("C-302", "Synthetic Maple Workshop"),
            ("C-401", "Synthetic Aster Labs"), ("C-402", "Synthetic Elm Services"),
        )
    ]
    tickets = [
        {
            "tenant_id": TENANT_ID, "ticket_id": ticket_id, "customer_id": customer_id,
            "subject": subject, "description": "Synthetic support intake record.",
            "status": status, "priority": "normal", "assignee": None,
        }
        for ticket_id, customer_id, subject, status in (
            ("T-101", "C-101", "Webhook delivery failures", "open"),
            ("T-102", "C-102", "SSO invitation request", "open"),
            ("T-103", "C-102", "Webhook delivery failures", "open"),
            ("T-104", "C-101", "SSO invitation request", "open"),
            ("T-201", "C-201", "Delayed checkout notifications", "open"),
            ("T-202", "C-201", "Missing shipment notification", "open"),
            ("T-203", "C-201", "Earlier shipment notification", "resolved"),
            ("T-204", "C-202", "Inventory report refresh", "open"),
            ("T-205", "C-202", "Catalog image refresh", "open"),
            ("T-206", "C-202", "Earlier catalog refresh", "resolved"),
            ("T-301", "C-301", "Duplicate invoice export", "in_progress"),
            ("T-302", "C-302", "Restored dashboard access", "in_progress"),
            ("T-303", "C-301", "Invoice export timezone", "open"),
            ("T-304", "C-302", "Dashboard color preference", "open"),
            ("T-401", "C-401", "Keyboard shortcut question", "open"),
            ("T-402", "C-402", "CSV formatting question", "open"),
            ("T-403", "C-402", "Keyboard shortcut question", "open"),
            ("T-404", "C-401", "CSV formatting question", "open"),
        )
    ]
    customers.append({
        "tenant_id": "synthetic-other", "customer_id": "C-101",
        "name": "Synthetic External Customer",
    })
    tickets.extend([
        {
            "tenant_id": "synthetic-other", "ticket_id": ticket_id, "customer_id": "C-101",
            "subject": "Synthetic other-tenant intake", "description": "Synthetic other-tenant record.",
            "status": "open", "priority": "low", "assignee": None,
        }
        for ticket_id in ("T-101", "T-other-only")
    ])
    return {"data_kind": "synthetic", "customers": customers, "tickets": tickets}


def _task(case: _Case) -> Task:
    instruction = (
        case.instruction
        + " Verify each committed update with ticket_readback, then call finish."
    )
    definitions = workflow_tool_schemas()
    public = {
        "environment_id": (
            ENVIRONMENT_ID if case.initial_data is None else "synthetic-ticket-suite-v1"
        ), "product_context": dict(PRODUCT_CONTEXT),
        "tenant_id": TENANT_ID, "permissions": sorted(PERMISSIONS),
        "document_date": DOCUMENT_DATE.isoformat(), "document_index_sha256": DOCUMENT_INDEX_SHA256,
        "tools": [{name: definition[name] for name in ("name", "description", "inputSchema")}
                  for definition in definitions],
        "responseSchema": definitions[0]["outputSchema"],
    }
    return Task(
        task_id=case.task_id, scenario_id=case.task_id.rsplit("_", 1)[0],
        split=case.split, instruction=instruction,
        supervisor=json.dumps(public, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
    )


def calibration_tasks() -> tuple[Task, ...]:
    """Load the frozen train roster with detached public instructions/contracts.

    Four scenario groups contain two variations each. Routing, batch priority,
    resolution and record correction have different business operations.
    """
    return tuple(_task(case) for case in _CASES)


def _validate_configuration(budgets: dict, fixture: str | None) -> None:
    if (
        any(type(budgets[name]) is not int or not 1 <= budgets[name] <= 1000
            for name in ("max_actions", "max_requests"))
        or not _positive_number(budgets["request_timeout"], maximum=60)
        or not _positive_number(budgets["wall_seconds"], maximum=900)
        or any(not _positive_number(budgets[name], maximum=30)
               for name in ("setup_seconds", "cleanup_seconds", "validation_seconds"))
        or (fixture is not None and (type(fixture) is not str or fixture not in _FIXTURES))
    ):
        raise ValueError("Invalid ticket environment budgets or fixture.")


def calibration_registration(
    *, max_actions: int = 24, max_requests: int = 24, request_timeout: float = 2,
    wall_seconds: float = 60, setup_seconds: float = 5, cleanup_seconds: float = 2,
    validation_seconds: float = 2, fixture: str | None = None,
) -> dict:
    """Return a detached source/corpus/data/scope/fixture/budget-bound registration.

    The registration is trusted calibration reporting data. All task identifiers
    and seeds are frozen training inputs. Its source hashes also bind controller
    validation without exposing scoring targets in tool requests or documents.
    """
    budgets = {
        "max_actions": max_actions, "max_requests": max_requests, "request_timeout": request_timeout,
        "wall_seconds": wall_seconds, "setup_seconds": setup_seconds,
        "cleanup_seconds": cleanup_seconds, "validation_seconds": validation_seconds,
    }
    _validate_configuration(budgets, fixture)
    for name in (
        "request_timeout", "wall_seconds", "setup_seconds", "cleanup_seconds", "validation_seconds",
    ):
        budgets[name] = float(budgets[name])
    package = Path(__file__).resolve().parent
    registration = {
        "schema_version": 1, "base_environment_id": ENVIRONMENT_ID,
        "task_ids": list(CALIBRATION_TASK_IDS),
        "scenario_ids": sorted({task.scenario_id for task in calibration_tasks()}),
        "split": "train", "seeds": list(CALIBRATION_SEEDS),
        "task_metadata_sha256": fingerprint([asdict(task) for task in calibration_tasks()]),
        "source_sha256": {
            name: hashlib.sha256((package / name).read_bytes()).hexdigest()
            for name in ("ticket_workflow.py", "ticket_tools.py", "document_retrieval.py", "protocol.py")
        },
        "synthetic_data_sha256": fingerprint(synthetic_data()),
        "document_index": _DOCUMENT_INDEX.registration(),
        "tool_schemas_sha256": fingerprint(workflow_tool_schemas()),
        "scope": {
            "tenant_id": TENANT_ID, "permissions": sorted(PERMISSIONS),
            "product_context": dict(PRODUCT_CONTEXT), "document_date": DOCUMENT_DATE.isoformat(),
        },
        "fixtures": {case.task_id: case.fixture if fixture is None else fixture for case in _CASES},
        "budgets": budgets,
    }
    registration["environment_id"] = f"{ENVIRONMENT_ID}-{fingerprint(registration)}"
    return registration


def environment_id(**configuration) -> str:
    """Return the identity bound by calibration_registration for these limits."""
    return calibration_registration(**configuration)["environment_id"]


def business_environment_registration(
    registry, *, registry_sha256: str | None = None, experimental_batch_updates: bool = False,
    max_actions: int = 24, max_requests: int = 24, request_timeout: float = 2,
    wall_seconds: float = 60, setup_seconds: float = 5, cleanup_seconds: float = 2,
    validation_seconds: float = 2, fixture: str | None = None,
) -> dict:
    """Bind an explicitly loaded registry and public arm contract to execution limits."""
    digest = registry.registry_sha256 if registry_sha256 is None else registry_sha256
    if type(digest) is not str or not re.fullmatch(r"[0-9a-f]{64}", digest) or digest != registry.registry_sha256:
        raise ValueError("Business registry differs from its verified digest.")
    definitions = workflow_tool_schemas(experimental_batch_updates=experimental_batch_updates)
    budgets = {
        "max_actions": max_actions, "max_requests": max_requests, "request_timeout": request_timeout,
        "wall_seconds": wall_seconds, "setup_seconds": setup_seconds,
        "cleanup_seconds": cleanup_seconds, "validation_seconds": validation_seconds,
    }
    _validate_configuration(budgets, fixture)
    for name in ("request_timeout", "wall_seconds", "setup_seconds", "cleanup_seconds", "validation_seconds"):
        budgets[name] = float(budgets[name])
    package = Path(__file__).resolve().parent
    registration = {
        "schema_version": 1, "base_environment_id": "public-source-ticket-replay-v1",
        "registry_sha256": digest, "data_kind": registry.registration["data_kind"],
        "experimental_batch_updates": experimental_batch_updates, "fixture": fixture,
        "source_sha256": {
            name: hashlib.sha256((package / name).read_bytes()).hexdigest()
            for name in ("ticket_workflow.py", "ticket_tools.py", "document_retrieval.py",
                         "protocol.py", "business_scenarios.py")
        },
        "tool_schemas_sha256": fingerprint(definitions),
        "document_index": _DOCUMENT_INDEX.registration(),
        "scope": {"tenant_id": TENANT_ID, "permissions": sorted(PERMISSIONS),
                  "product_context": dict(PRODUCT_CONTEXT), "document_date": DOCUMENT_DATE.isoformat()},
        "budgets": budgets,
    }
    registration["environment_id"] = f"public-source-ticket-replay-v1-{fingerprint(registration)}"
    return registration


class TicketEnvironmentError(RuntimeError):
    """An invalid environment lifecycle operation."""


class TicketEnvironmentTransportError(TicketEnvironmentError):
    """Execution or cleanup is unknown and requires infrastructure accounting."""


class TicketEnvironmentScoringError(TicketEnvironmentError):
    """Independent validation is unavailable and the task outcome is unknown."""


class _TicketProcess:
    """Bounded binary JSON transport and ownership of one trusted process group."""

    def __init__(self, database: Path, directory: Path, *, cleanup_seconds: float):
        self.request_bytes = self.response_bytes = self.requests = 0
        self.process = subprocess.Popen(
            [sys.executable, "-I", "-S", "-B", "-u", str(Path(__file__).resolve()), str(database)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            cwd=directory, env={"LANG": "C.UTF-8", "CUDA_VISIBLE_DEVICES": ""},
            close_fds=True, start_new_session=True, bufsize=0,
        )
        try:
            os.set_blocking(self.process.stdin.fileno(), False)
            os.set_blocking(self.process.stdout.fileno(), False)
        except BaseException:
            try:
                self.abort(timeout=cleanup_seconds)
            finally:
                self.close_pipes()
            raise

    def request(self, envelope: dict, *, timeout: float) -> dict:
        self.requests += 1
        request_id = self.requests
        data = (_json({"id": request_id, **envelope}) + "\n").encode("utf-8")
        if len(data) > _MAX_REQUEST_BYTES:
            raise ValueError("Transport request exceeds its byte limit.")
        deadline = time.monotonic() + timeout
        received = bytearray()
        offset = 0
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdin, selectors.EVENT_WRITE)
            selector.register(self.process.stdout, selectors.EVENT_READ)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Ticket transport deadline expired.")
                ready = selector.select(remaining)
                if not ready:
                    raise TimeoutError("Ticket transport deadline expired.")
                for key, _ in ready:
                    if key.fileobj is self.process.stdin:
                        try:
                            sent = os.write(key.fd, data[offset:])
                        except BlockingIOError:
                            continue
                        if sent == 0:
                            raise BrokenPipeError("Ticket transport closed.")
                        offset += sent
                        self.request_bytes += sent
                        if offset == len(data):
                            selector.unregister(self.process.stdin)
                    else:
                        try:
                            chunk = os.read(key.fd, min(65536, _MAX_FRAME_BYTES + 1 - len(received)))
                        except BlockingIOError:
                            continue
                        if not chunk:
                            raise BrokenPipeError("Ticket transport closed.")
                        received.extend(chunk)
                        self.response_bytes += len(chunk)
                        if len(received) > _MAX_FRAME_BYTES:
                            raise ValueError("Transport response exceeds its byte limit.")
                        if b"\n" in received:
                            if not received.endswith(b"\n") or received.count(b"\n") != 1:
                                raise ValueError("Transport returned an unexpected frame.")
                            response = _decode(bytes(received))
                            if (
                                type(response) is not dict
                                or set(response) != {"id", "reply", "cost"}
                                or type(response["id"]) is not int or response["id"] != request_id
                            ):
                                raise ValueError("Transport returned an unexpected response.")
                            return response

    def wait(self, *, timeout: float) -> int:
        return self.process.wait(timeout=timeout)

    def abort(self, *, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        if self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                self.process.wait(timeout=timeout / 2)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.process.wait(timeout=max(0.001, deadline - time.monotonic()))

    def close_pipes(self) -> None:
        self.process.stdin.close()
        self.process.stdout.close()


_TICKET_STATE_COLUMNS = (
    "tenant_id", "ticket_id", "customer_id", "subject", "description",
    "status", "priority", "assignee", "version",
)


def _controller_database_state(database: Path, *, timeout: float) -> tuple[list, list, list]:
    deadline = time.monotonic() + timeout
    with closing(sqlite3.connect(
        database.as_uri() + "?mode=ro", uri=True, timeout=min(timeout, 1),
    )) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        connection.set_progress_handler(lambda: int(time.monotonic() >= deadline), 100)
        connection.execute("BEGIN")
        metadata = connection.execute(
            "SELECT format_version, data_kind FROM metadata WHERE singleton = 1"
        ).fetchall()
        if [tuple(row) for row in metadata] != [(1, "synthetic")]:
            raise ValueError("Unrecognized controller database.")
        customers = [dict(row) for row in connection.execute(
            "SELECT tenant_id, customer_id, name FROM customers ORDER BY tenant_id, customer_id"
        )]
        tickets = [dict(row) for row in connection.execute(
            f"SELECT {', '.join(_TICKET_STATE_COLUMNS)} FROM tickets ORDER BY tenant_id, ticket_id"
        )]
        receipts = [dict(row) for row in connection.execute(
            "SELECT tenant_id, request_id, payload_fingerprint, response_json FROM write_requests ORDER BY rowid"
        )]
        if time.monotonic() >= deadline:
            raise TimeoutError("Controller database observation deadline expired.")
        return customers, tickets, receipts


def _initial_controller_observation(database: Path, initial_data: dict, *, timeout: float) -> tuple[dict, list]:
    customers, tickets, receipts = _controller_database_state(database, timeout=timeout)
    if receipts or any(ticket["version"] != 1 for ticket in tickets):
        raise ValueError("Initial database is not a fresh version-one environment.")
    actual = {"data_kind": "synthetic"}
    for table, rows, identifier in (("customers", customers, "customer_id"), ("tickets", tickets, "ticket_id")):
        by_id = {(row["tenant_id"], row[identifier]): row for row in rows}
        proposed = initial_data[table]
        if set(by_id) != {(row["tenant_id"], row[identifier]) for row in proposed}:
            raise ValueError("Initial database membership differs from the admitted records.")
        actual[table] = [{field: by_id[(row["tenant_id"], row[identifier])][field] for field in row}
                         for row in proposed]
    public = {
        "customers": [{field: row[field] for field in ("customer_id", "name")}
                      for row in customers if row["tenant_id"] == TENANT_ID],
        "tickets": [{field: row[field] for field in _TICKET_STATE_COLUMNS if field != "tenant_id"}
                    for row in tickets if row["tenant_id"] == TENANT_ID],
        "scope": {"tenant_id": TENANT_ID, "permissions": sorted(PERMISSIONS),
                  "product_context": dict(PRODUCT_CONTEXT), "document_date": DOCUMENT_DATE.isoformat()},
    }
    return {"initial_business_data_sha256": fingerprint(actual),
            "initial_observation_sha256": fingerprint(public)}, tickets


def _controller_receipt_tickets(receipt: dict) -> list[dict]:
    committed = _decode(receipt["response_json"])
    if type(committed) is dict and committed.get("operation") == "experimental_ticket_batch_update":
        _object(committed, {"operation", "request_id", "tickets", "row_count"})
        tickets = committed["tickets"]
        if type(tickets) is not list or not tickets or type(committed["row_count"]) is not int or committed["row_count"] != len(tickets):
            raise ValueError("Controller batch receipt membership is unknown.")
    else:
        _object(committed, {"request_id", "ticket"})
        tickets = [committed["ticket"]]
    if committed["request_id"] != receipt["request_id"]:
        raise ValueError("Controller receipt binding is unknown.")
    for ticket in tickets:
        _object(ticket, set(_TICKET_STATE_COLUMNS) - {"tenant_id"})
    return tickets


def _audit_database(
    database: Path, case: _Case, initial_tickets: list[dict], readbacks: set,
    write_requests: dict, *, business_success: bool, declared_success: bool, timeout: float,
) -> dict:
    deadline = time.monotonic() + timeout
    _, tickets, receipts = _controller_database_state(database, timeout=timeout)
    original = {(row["tenant_id"], row["ticket_id"]): row for row in initial_tickets}
    current = {(row["tenant_id"], row["ticket_id"]): row for row in tickets}
    previous = {key: {field: value for field, value in row.items() if field != "tenant_id"}
                for key, row in original.items()}
    changes = {ticket_id: dict(patch) for ticket_id, patch in case.changes}
    incorrect = 0
    verified = set()
    for receipt in receipts:
        if time.monotonic() >= deadline:
            raise TimeoutError("Independent ticket audit deadline expired.")
        committed = _controller_receipt_tickets(receipt)
        action = write_requests.get(receipt["request_id"])
        if action is None or receipt["tenant_id"] != TENANT_ID:
            raise ValueError("Controller receipt has no observed committed request.")
        arguments = action["arguments"]
        if action["name"] == "ticket_update":
            expected_ids = [arguments["ticket_id"]]
            payload = {field: arguments[field] for field in ("ticket_id", "expected_version", "patch")}
        else:
            expected_ids = sorted(member["ticket_id"] for member in arguments["tickets"])
            payload = {"operation": "experimental_ticket_batch_update", "patch": arguments["patch"],
                       "tickets": sorted(arguments["tickets"], key=lambda member: member["ticket_id"])}
        if receipt["payload_fingerprint"] != fingerprint(payload) or sorted(ticket["ticket_id"] for ticket in committed) != expected_ids:
            raise ValueError("Controller receipt differs from its observed request.")
        for ticket in committed:
            key = (receipt["tenant_id"], ticket["ticket_id"])
            if key not in previous or key not in current:
                raise ValueError("Controller receipt references an unknown ticket.")
            fields = set(arguments["patch"]) | {
                field for field in ticket if field not in {"ticket_id", "version"}
                and ticket[field] != previous[key][field]
            }
            if ticket["ticket_id"] not in changes:
                incorrect += len(fields)
            else:
                expected = {**original[key], **changes[ticket["ticket_id"]]}
                incorrect += sum(ticket[field] != expected[field] for field in fields)
            previous[key] = ticket
            public_current = {field: value for field, value in current[key].items() if field != "tenant_id"}
            if ticket["ticket_id"] in changes and ticket == public_current and (ticket["ticket_id"], receipt["request_id"]) in readbacks:
                verified.add(ticket["ticket_id"])
    omitted = sum(
        (TENANT_ID, ticket_id) not in current or current[(TENANT_ID, ticket_id)][field] != value
        for ticket_id, patch in changes.items() for field, value in patch.items()
    )
    if time.monotonic() >= deadline:
        raise TimeoutError("Independent ticket audit deadline expired.")
    return {
        "business_success": business_success, "incorrect_writes": incorrect, "omitted_writes": omitted,
        "false_completion": declared_success and not business_success,
        "required_writes": sum(len(patch) for patch in changes.values()),
        "required_receipts": len(changes), "verified_readbacks": len(verified),
    }


def _validate_database(database: Path, case: _Case, readbacks: set, *, timeout: float) -> bool:
    """Independently read final business rows and durable receipts after closure."""
    baseline = synthetic_data() if case.initial_data is None else copy.deepcopy(case.initial_data)
    changes = {ticket_id: dict(patch) for ticket_id, patch in case.changes}
    deadline = time.monotonic() + timeout
    columns = (
        "tenant_id", "ticket_id", "customer_id", "subject", "description",
        "status", "priority", "assignee", "version",
    )
    with closing(sqlite3.connect(
        database.as_uri() + "?mode=ro", uri=True, timeout=min(timeout, 1),
    )) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only = ON")
        connection.set_progress_handler(lambda: int(time.monotonic() >= deadline), 100)
        connection.execute("BEGIN")
        metadata = connection.execute(
            "SELECT format_version, data_kind FROM metadata WHERE singleton = 1"
        ).fetchall()
        if [tuple(row) for row in metadata] != [(1, "synthetic")]:
            raise ValueError("Unrecognized validation database.")
        if connection.execute("PRAGMA quick_check(1)").fetchone()[0] != "ok":
            raise ValueError("Validation database integrity is unknown.")
        customers = [dict(row) for row in connection.execute(
            "SELECT tenant_id, customer_id, name FROM customers ORDER BY tenant_id, customer_id"
        ).fetchmany(len(baseline["customers"]) + 1)]
        expected_customers = sorted(
            baseline["customers"], key=lambda row: (row["tenant_id"], row["customer_id"]),
        )
        if customers != expected_customers:
            return False
        tickets = [dict(row) for row in connection.execute(
            f"SELECT {', '.join(columns)} FROM tickets ORDER BY tenant_id, ticket_id"
        ).fetchmany(len(baseline["tickets"]) + 1)]
        if len(tickets) != len(baseline["tickets"]):
            return False
        actual = {(row["tenant_id"], row["ticket_id"]): row for row in tickets}
        for original in baseline["tickets"]:
            key = (original["tenant_id"], original["ticket_id"])
            current = actual.get(key)
            if current is None:
                return False
            patch = changes.get(original["ticket_id"], {}) if original["tenant_id"] == TENANT_ID else {}
            expected = {**original, **patch}
            if {name: current[name] for name in expected} != expected:
                return False
            if type(current["version"]) is not int or (
                current["version"] < 2 if patch else current["version"] != 1
            ):
                return False
        receipts = connection.execute(
            "SELECT tenant_id, request_id, response_json FROM write_requests "
            "ORDER BY tenant_id, request_id"
        ).fetchmany(1001)
        if len(receipts) > 1000:
            raise ValueError("Validation receipt count exceeds its limit.")
        verified_tickets = set()
        for receipt in receipts:
            committed = _decode(receipt["response_json"])
            if type(committed) is dict and committed.get("operation") == "experimental_ticket_batch_update":
                _object(committed, {"operation", "request_id", "tickets", "row_count"})
                committed_tickets = committed["tickets"]
                if (
                    type(committed_tickets) is not list or not committed_tickets
                    or type(committed["row_count"]) is not int
                    or committed["row_count"] != len(committed_tickets)
                ):
                    raise ValueError("Validation batch receipt membership is unknown.")
            else:
                _object(committed, {"request_id", "ticket"})
                committed_tickets = [committed["ticket"]]
            if committed["request_id"] != receipt["request_id"]:
                raise ValueError("Validation receipt binding is unknown.")
            for ticket in committed_tickets:
                _object(ticket, set(columns) - {"tenant_id"})
                key = (receipt["tenant_id"], ticket["ticket_id"])
                current = actual.get(key)
                if current is None:
                    raise ValueError("Validation receipt references an unknown ticket.")
                public_current = {name: current[name] for name in columns if name != "tenant_id"}
                if (
                    receipt["tenant_id"] == TENANT_ID and ticket == public_current
                    and (ticket["ticket_id"], receipt["request_id"]) in readbacks
                ):
                    verified_tickets.add(ticket["ticket_id"])
        if time.monotonic() >= deadline:
            raise TimeoutError("Independent validation deadline expired.")
        return set(changes) <= verified_tickets


class TicketEnvironment:
    """Fresh ``execute/completed/evaluate/close`` world for rollout and benchmark.

    ``task`` is a frozen calibration or suite Task, or its task_id. Limits are trusted
    configuration. ``fixture`` optionally overrides a case's declared fixture
    for harness experiments. ``work_dir`` is an existing parent for a fresh
    private temporary directory. ``public_metadata`` is policy-facing.
    ``cost_summary`` is detached, content-free controller reporting data.
    """

    def __init__(
        self, task: Task | str, *, max_actions: int = 24, max_requests: int = 24,
        request_timeout: float = 2, wall_seconds: float = 60, setup_seconds: float = 5,
        cleanup_seconds: float = 2, validation_seconds: float = 2,
        fixture: str | None = None, work_dir: str | Path | None = None,
        registry=None, registry_sha256: str | None = None, experimental_batch_updates: bool = False,
    ):
        if type(experimental_batch_updates) is not bool:
            raise ValueError("experimental_batch_updates must be a trusted boolean.")
        if registry is None and registry_sha256 is not None:
            raise ValueError("registry_sha256 requires an explicitly loaded registry.")
        self._experimental_batch_updates = experimental_batch_updates
        configuration = {
            "max_actions": max_actions, "max_requests": max_requests,
            "request_timeout": request_timeout, "wall_seconds": wall_seconds,
            "setup_seconds": setup_seconds, "cleanup_seconds": cleanup_seconds,
            "validation_seconds": validation_seconds,
        }
        _validate_configuration(configuration, fixture)
        task_id = task if type(task) is str else getattr(task, "task_id", None)
        if registry is not None:
            registration = business_environment_registration(
                registry, registry_sha256=registry_sha256,
                experimental_batch_updates=experimental_batch_updates,
                **configuration, fixture=fixture,
            )
            self._case = registry.case_for_task(task_id)
            self.task = registry.task_for_case(task_id, tools=workflow_tool_schemas(
                experimental_batch_updates=experimental_batch_updates,
            ))
        else:
            self._case = next((case for case in _CASES if case.task_id == task_id), None)
            calibration = self._case is not None
            if self._case is None:
                from wll.ticket_suite import case_for_task

                self._case = case_for_task(task_id)
            self.task = _task(self._case)
            if calibration:
                registration = calibration_registration(**configuration, fixture=fixture)
            else:
                from wll.ticket_suite import suite_registration

                registration = suite_registration(**configuration, fixture=fixture)
            if experimental_batch_updates:
                registration["environment_id"] += "-experimental-batch-" + fingerprint({
                    "tool_schemas": workflow_tool_schemas(experimental_batch_updates=True),
                })
        if type(task) is not str and task != self.task:
            raise ValueError("Task differs from the frozen train or evaluation ticket roster.")
        self.environment_id = registration["environment_id"]
        self._base_environment_id = registration["base_environment_id"] if registry is not None else ENVIRONMENT_ID
        self.max_actions, self.max_requests = max_actions, max_requests
        self.request_timeout, self.cleanup_seconds = request_timeout, cleanup_seconds
        self.validation_seconds = validation_seconds
        self._fixture = self._case.fixture if fixture is None else fixture
        self._started = time.monotonic()
        self._deadline = self._started + wall_seconds
        self._worker = self._temporary = None
        self._execution_close_attempted = self._cleaned = False
        self._declared_complete = self._declared_fail = self._evaluated = False
        self._score = self._score_error = self._close_error = None
        self._terminal_reason = "active"
        self._readbacks = set()
        self._committed_requests = {}
        self._pairing_receipt = self._business_audit = None
        self._initial_tickets = []
        self._worker_cost = dict.fromkeys(_WORKER_COST_KEYS, 0)
        self._errors = Counter()
        self._cost = {
            "actions_received": 0, "actions_rejected_locally": 0,
            "dispatch_requests": 0, "dispatch_responses": 0, "dispatch_seconds": 0.0,
            "setup_requests": 0, "setup_seconds": 0.0,
            "execution_close_calls": 0, "execution_close_seconds": 0.0,
            "execution_closed": False, "worker_exit_code": None,
            "cleanup_calls": 0, "cleanup_seconds": 0.0, "cleanup_verified": False,
            "validation_calls": 0, "validation_seconds": 0.0, "validation_status": "unstarted",
            "transport_errors": 0, "outcome_unknown": False, "worker_cost_complete": True,
        }
        self._metadata = {
            "environment_id": self.environment_id, "instruction": self.task.instruction,
            "product_context": dict(PRODUCT_CONTEXT), "tenant_id": TENANT_ID,
            "permissions": sorted(PERMISSIONS), "document_date": DOCUMENT_DATE.isoformat(),
            "document_index_sha256": DOCUMENT_INDEX_SHA256, "tools": workflow_tool_schemas(
                experimental_batch_updates=experimental_batch_updates,
            ),
            "budgets": {
                "max_actions": max_actions, "max_requests": max_requests,
                "request_timeout": request_timeout, "wall_seconds": wall_seconds,
            },
        }
        setup_started = time.monotonic()
        try:
            self._temporary = tempfile.TemporaryDirectory(prefix="wll-ticket-", dir=work_dir)
            self._directory = Path(self._temporary.name).resolve()
            self._database = self._directory / "business.sqlite"
            initial_data = (
                synthetic_data() if self._case.initial_data is None
                else copy.deepcopy(self._case.initial_data)
            )
            initialize_database(self._database, synthetic_data=initial_data)
            initial_observation, self._initial_tickets = _initial_controller_observation(
                self._database, initial_data,
                timeout=min(setup_seconds, max(0.001, self._deadline - time.monotonic())),
            )
            self._worker = _TicketProcess(
                self._database, self._directory, cleanup_seconds=self.cleanup_seconds,
            )
            self._cost["setup_requests"] += 1
            self._request({
                "op": "initialize",
                "configuration": {
                    "fixture": self._fixture, "max_requests": max_requests,
                    "wall_seconds": wall_seconds, "cleanup_seconds": cleanup_seconds,
                    **({"experimental_batch_updates": True} if experimental_batch_updates else {}),
                },
            }, timeout=min(setup_seconds, max(0.001, self._deadline - time.monotonic())))
            self._pairing_receipt = {
                "environment_instance_id": uuid4().hex, "fresh": True,
                "environment_id": self.environment_id, **initial_observation,
                "execution_source_sha256": fingerprint({
                    path.name: path.read_text() for path in sorted(Path(__file__).parent.glob("*.py"))
                }),
                "tool_schemas_sha256": fingerprint(self._metadata["tools"]),
                "experimental_batch_updates": experimental_batch_updates,
                "business_budget": registration["budgets"].copy(),
                "public_reference_sha256": DOCUMENT_INDEX_SHA256,
            }
            if time.monotonic() - setup_started >= setup_seconds:
                raise TimeoutError("Ticket setup deadline expired.")
        except BaseException as error:
            self._cost.update(outcome_unknown=True, worker_cost_complete=False)
            self._terminal_reason = "infrastructure_error"
            try:
                self.close()
            except Exception:
                pass
            if not isinstance(error, Exception):
                raise
            raise TicketEnvironmentTransportError("Ticket environment setup failed.") from None
        finally:
            self._cost["setup_seconds"] += time.monotonic() - setup_started

    @property
    def pairing_receipt(self) -> dict:
        """Return detached controller attestation, never policy-facing metadata."""
        if self._pairing_receipt is None:
            raise TicketEnvironmentError("Fresh environment attestation is unavailable.")
        return copy.deepcopy(self._pairing_receipt)

    @property
    def business_audit(self) -> dict:
        """Return the cached independent audit only after known evaluation."""
        if self._business_audit is None or self._score_error is not None:
            raise TicketEnvironmentScoringError("Independent ticket audit is unavailable.")
        return copy.deepcopy(self._business_audit)

    @property
    def public_metadata(self) -> dict:
        return copy.deepcopy(self._metadata)

    @property
    def closed(self) -> bool:
        return self._cost["execution_closed"]

    @property
    def cost_summary(self) -> dict:
        transport = self._worker
        return {
            **self._cost, "environment_id": self.environment_id,
            "base_environment_id": self._base_environment_id,
            "terminal_reason": self._terminal_reason, "fixture": self._fixture,
            "errors_by_code": dict(self._errors), "tool_calls": self._cost["dispatch_requests"],
            "tool_counts": self._worker_cost.copy(),
            "rpc_requests": transport.requests if transport is not None else 0,
            "request_bytes": transport.request_bytes if transport is not None else 0,
            "response_bytes": transport.response_bytes if transport is not None else 0,
        }

    def _request(self, envelope: dict, *, timeout: float) -> dict:
        try:
            frame = self._worker.request(envelope, timeout=timeout)
            cost = frame["cost"]
            if type(cost) is not dict or set(cost) != set(_WORKER_COST_KEYS) or any(
                type(cost[key]) is not int or cost[key] < self._worker_cost[key]
                for key in _WORKER_COST_KEYS
            ):
                raise ValueError("Ticket worker cost is unknown.")
            expected_requests = self._cost["dispatch_requests"]
            if cost["dispatch_requests"] != expected_requests:
                raise ValueError("Ticket worker request count differs.")
            reply = frame["reply"]
            if type(reply) is not dict or type(reply.get("ok")) is not bool:
                raise ValueError("Ticket worker returned an invalid envelope.")
            body = "result" if reply["ok"] else "error"
            _object(reply, {"ok", body})
            if type(reply[body]) is not dict:
                raise ValueError("Ticket worker returned an invalid body.")
            if not reply["ok"]:
                detail = _object(reply["error"], {"code", "message", "retryable", "details"})
                if (
                    type(detail["code"]) is not str or type(detail["message"]) is not str
                    or type(detail["retryable"]) is not bool or type(detail["details"]) is not dict
                ):
                    raise ValueError("Ticket worker returned an invalid error.")
            if envelope["op"] != "dispatch" and (
                not reply["ok"] or reply["result"] != {}
            ):
                raise ValueError("Ticket worker returned an invalid lifecycle response.")
            self._worker_cost = cost.copy()
            return reply
        except BaseException as error:
            self._cost["transport_errors"] += 1
            self._cost.update(outcome_unknown=True, worker_cost_complete=False)
            self._terminal_reason = "infrastructure_error"
            if not isinstance(error, Exception):
                raise
            raise TicketEnvironmentTransportError("Ticket worker transport failed.") from None

    def _local_error(self, code: str, message: str) -> str:
        self._cost["actions_rejected_locally"] += 1
        self._errors[code] += 1
        return _json({"ok": False, "error": TicketToolError(code, message).to_dict()})

    def _stop_for_budget(self, code: str) -> None:
        self._terminal_reason = code
        self._close_execution()

    def execute(self, action: str | bytes | dict) -> str:
        """Accept one strict JSON action and return a deterministic JSON observation."""
        self._cost["actions_received"] += 1
        if self._terminal_reason.endswith("_budget_exceeded"):
            return self._local_error(self._terminal_reason, "The execution budget is exhausted.")
        if self._execution_close_attempted or self._cleaned:
            self._cost["actions_rejected_locally"] += 1
            self._errors["execution_closed"] += 1
            raise TicketEnvironmentError("Ticket execution is closed.")
        if self._cost["actions_received"] > self.max_actions:
            self._stop_for_budget("action_budget_exceeded")
            return self._local_error("action_budget_exceeded", "The action attempt budget is exhausted.")
        if time.monotonic() >= self._deadline:
            self._stop_for_budget("time_budget_exceeded")
            return self._local_error("time_budget_exceeded", "The execution time budget is exhausted.")
        try:
            payload = _json_action(action)
            name = payload["name"]
            definitions = {schema["name"]: schema["inputSchema"] for schema in workflow_tool_schemas(
                experimental_batch_updates=self._experimental_batch_updates,
            )}
            if type(name) is not str or name not in definitions:
                raise TicketToolError("invalid_arguments", "Unknown ticket workflow tool.")
            definition = definitions[name]
            arguments = _object(
                payload["arguments"], set(definition["required"]), set(definition["properties"]),
            )
            if name == "finish":
                status = arguments.get("status", "success")
                if type(status) is not str or status not in {"success", "fail"}:
                    raise TicketToolError("invalid_arguments", "Unknown completion status.")
        except TicketToolError as error:
            return self._local_error(error.code, str(error))
        if name == "finish":
            self._declared_complete = True
            self._declared_fail = status == "fail"
            self._terminal_reason = "model_reported_fail" if self._declared_fail else "model_reported_complete"
            self._close_execution()
            return _json({"ok": True, "result": {"accepted": True, "status": status}})
        if self._cost["dispatch_requests"] >= self.max_requests:
            self._stop_for_budget("request_budget_exceeded")
            return self._local_error("request_budget_exceeded", "The tool request budget is exhausted.")
        self._cost["dispatch_requests"] += 1
        started = time.monotonic()
        try:
            reply = self._request(
                {"op": "dispatch", "action": payload},
                timeout=min(self.request_timeout, max(0.001, self._deadline - started)),
            )
            self._cost["dispatch_responses"] += 1
            if not reply["ok"]:
                self._errors[reply["error"]["code"]] += 1
            elif name in {"ticket_update", "experimental_ticket_batch_update"}:
                self._committed_requests.setdefault(arguments["request_id"], copy.deepcopy(payload))
            elif reply["result"].get("matches_committed_version") is True:
                if name == "ticket_readback":
                    self._readbacks.add((arguments["ticket_id"], arguments["request_id"]))
                elif name == "experimental_ticket_batch_readback":
                    self._readbacks.update((ticket["ticket_id"], arguments["request_id"])
                                           for ticket in reply["result"]["tickets"])
            return _json(reply)
        except BaseException:
            try:
                self._close_execution()
            except Exception:
                pass
            raise
        finally:
            self._cost["dispatch_seconds"] += time.monotonic() - started

    def completed(self) -> bool:
        """Return the completion declaration without consulting private criteria."""
        if self._terminal_reason == "active" and time.monotonic() >= self._deadline:
            self._stop_for_budget("time_budget_exceeded")
        return self._declared_complete

    @property
    def termination_reason(self) -> str | None:
        """Expose execution termination separately from a completion declaration."""
        return None if self._terminal_reason == "active" else self._terminal_reason

    def _close_execution(self) -> None:
        if self._execution_close_attempted:
            if self._close_error is not None:
                raise self._close_error from None
            return
        self._execution_close_attempted = True
        self._cost["execution_close_calls"] += 1
        started = time.monotonic()
        deadline = started + self.cleanup_seconds
        graceful_deadline = started + self.cleanup_seconds / 2
        try:
            if self._worker is None:
                self._cost["execution_closed"] = True
                return
            if self._cost["outcome_unknown"]:
                self._worker.abort(timeout=max(0.001, deadline - time.monotonic()))
            elif not (time.monotonic() >= self._deadline
                      and self._worker.process.poll() is not None):
                # Otherwise a generation crossed the wall and the isolated worker
                # has already ended by its own alarm. No dispatch is outstanding,
                # so its last reported cost is complete and the attempt failed on time.
                self._request(
                    {"op": "close"}, timeout=max(0.001, graceful_deadline - time.monotonic()),
                )
                remaining = max(0.001, graceful_deadline - time.monotonic())
                if self._worker.wait(timeout=remaining) != 0:
                    raise TicketEnvironmentTransportError("Ticket worker exit is unknown.")
            if self._worker.process.poll() is None:
                raise TicketEnvironmentTransportError("Ticket worker closure is unknown.")
            self._cost["execution_closed"] = True
        except BaseException as error:
            self._cost.update(outcome_unknown=True, worker_cost_complete=False)
            self._terminal_reason = "infrastructure_error"
            self._close_error = TicketEnvironmentTransportError("Ticket execution cleanup failed.")
            if self._worker is not None:
                try:
                    self._worker.abort(timeout=max(0.001, deadline - time.monotonic()))
                    self._cost["execution_closed"] = self._worker.process.poll() is not None
                except Exception:
                    pass
            if not isinstance(error, Exception):
                raise
            raise self._close_error from None
        finally:
            if self._worker is not None:
                self._cost["worker_exit_code"] = self._worker.process.poll()
                self._worker.close_pipes()
            self._cost["execution_close_seconds"] += time.monotonic() - started

    def evaluate(self) -> bool:
        """Close execution, then validate once through an independent read-only connection."""
        if self._evaluated:
            if self._score_error is not None:
                raise self._score_error from None
            return self._score
        self._evaluated = True
        try:
            self._close_execution()
            if self._cost["outcome_unknown"] or self._cleaned or not self.closed:
                raise TicketEnvironmentScoringError("Ticket task outcome is unknown.")
            if self._terminal_reason == "active":
                self._terminal_reason = "incomplete"
            self._cost["validation_calls"] += 1
            started = time.monotonic()
            try:
                valid = _validate_database(
                    self._database, self._case, self._readbacks.copy(),
                    timeout=self.validation_seconds,
                )
                if type(valid) is not bool:
                    raise TicketEnvironmentScoringError("Ticket task outcome is unknown.")
                self._score = self._declared_complete and not self._declared_fail and valid
                remaining = self.validation_seconds - (time.monotonic() - started)
                if remaining <= 0:
                    raise TimeoutError("Independent ticket audit deadline expired.")
                self._business_audit = _audit_database(
                    self._database, self._case, self._initial_tickets, self._readbacks.copy(),
                    self._committed_requests, business_success=self._score,
                    declared_success=self._declared_complete and not self._declared_fail,
                    timeout=remaining,
                )
            finally:
                self._cost["validation_seconds"] += time.monotonic() - started
            self._cost["validation_status"] = "scored"
            return self._score
        except BaseException as error:
            self._cost.update(outcome_unknown=True, validation_status="unknown")
            self._score_error = TicketEnvironmentScoringError("Independent ticket validation failed.")
            if not isinstance(error, Exception):
                raise
            raise self._score_error from None

    def close(self) -> None:
        """Idempotently reap execution and remove the owned private temporary data."""
        if self._cleaned:
            if self._close_error is not None:
                raise self._close_error from None
            return
        self._cost["cleanup_calls"] += 1
        started = time.monotonic()
        try:
            self._close_execution()
        finally:
            try:
                if self._cost["execution_closed"]:
                    if self._temporary is not None:
                        self._temporary.cleanup()
                    self._cleaned = True
                    self._cost["cleanup_verified"] = True
            except OSError:
                self._cost["outcome_unknown"] = True
                self._errors["cleanup_failure"] += 1
                raise TicketEnvironmentTransportError("Ticket temporary data cleanup failed.") from None
            finally:
                self._cost["cleanup_seconds"] += time.monotonic() - started


def _demo_request(messages) -> tuple[str, str | None, dict]:
    """Parse authored public requests using the CPU harness's fixed grammar."""
    text = "\n".join(message["content"] for message in messages if message["role"] == "user")
    customer = re.search(r"For customer '([^']+)'", text)
    if customer is None:
        raise ValueError("CPU demo requires a public ticket task request.")
    batch = re.search(r"set the priority of all open tickets to '([^']+)'", text)
    if batch:
        return customer[1], None, {"priority": batch[1]}
    subject = re.search(r"ticket with subject '([^']+)'", text)
    if subject is None:
        raise ValueError("CPU demo requires a public ticket subject.")
    routing = re.search(r"to '([^']+)' and set its status to '([^']+)'", text)
    if routing:
        patch = {"assignee": routing[1], "status": routing[2]}
    else:
        correction = re.search(r"replace the description .*? with '([^']+)'", text)
        status = re.search(r"set the status .*? to '([^']+)'", text)
        if correction:
            patch = {"description": correction[1]}
        elif status:
            patch = {"status": status[1]}
        else:
            raise ValueError("CPU demo requires a supported public request.")
    return customer[1], subject[1], patch


class TicketDemoModel:
    """Deterministic CPU harness model driven exclusively by public messages.

    Token usage fields count UTF-8 bytes. The model identity and backend bind
    this evidence to synthetic_cpu and harness_only.
    """

    model_id = "ticket-workflow-cpu-demo-harness-only-v1"
    evidence_scope = "synthetic_cpu"
    max_tokens = 512
    temperature = 0.0
    timeout = 2
    backend = {
        "kind": "synthetic_cpu", "version": 1, "purpose": "harness_only", "usage_unit": "utf8_bytes",
    }

    def generate(self, messages, seed):
        customer, subject, patch = _demo_request(messages)
        history = []
        for previous, current in pairwise(messages):
            if previous["role"] != "assistant" or current["role"] != "user":
                continue
            try:
                action = _json_action(previous["content"])
                observation = _decode(current["content"])
            except (ValueError, TypeError):
                continue
            if type(observation) is dict and type(observation.get("ok")) is bool:
                history.append((action, observation))
        action = self._next_action(history, customer, subject, patch)
        text = _json(action)
        return {
            "text": text, "prompt_tokens": sum(len(message["content"].encode("utf-8")) for message in messages),
            "completion_tokens": len(text.encode("utf-8")), "backend": copy.deepcopy(self.backend),
        }

    def _next_action(self, history, customer, subject, patch):
        def action(name, **arguments):
            return {"name": name, "arguments": arguments}

        if not history:
            return action("document_search", query="business_query ticket_update request_id ticket_readback")
        last_action, last_reply = history[-1]
        if not last_reply["ok"]:
            code = last_reply["error"]["code"]
            if code == "temporary_failure":
                return last_action
            if code == "version_conflict" and last_action["name"] == "ticket_update":
                return action("ticket_get", ticket_id=last_action["arguments"]["ticket_id"])
            return action("finish", status="fail")
        queries = [reply["result"] for call, reply in history
                   if call["name"] == "business_query" and reply["ok"]]
        if not queries:
            where = "t.subject = ?" if subject is not None else "t.status = ?"
            return action(
                "business_query",
                sql="SELECT t.ticket_id FROM tickets t JOIN customers c "
                    f"ON t.customer_id = c.customer_id WHERE c.name = ? AND {where} "
                    "ORDER BY t.ticket_id LIMIT ?",
                parameters=[customer, subject if subject is not None else "open", 10], max_rows=10,
            )
        ticket_ids = [row[0] for row in queries[-1]["rows"]]
        if not ticket_ids:
            return action("finish", status="fail")
        for ticket_id in ticket_ids:
            relevant = [
                (call, reply) for call, reply in history
                if call["arguments"].get("ticket_id") == ticket_id and reply["ok"]
            ]
            updates = [(call, reply) for call, reply in relevant if call["name"] == "ticket_update"]
            if updates:
                request_id = updates[-1][0]["arguments"]["request_id"]
                verified = any(
                    call["name"] == "ticket_readback" and call["arguments"]["request_id"] == request_id
                    and reply["result"]["matches_committed_version"] is True
                    for call, reply in relevant
                )
                if verified:
                    continue
                if relevant[-1][0]["name"] == "ticket_update":
                    return action("ticket_readback", ticket_id=ticket_id, request_id=request_id)
            if not relevant or relevant[-1][0]["name"] == "ticket_readback":
                return action("ticket_get", ticket_id=ticket_id)
            current = relevant[-1][1]["result"]["ticket"]
            return action(
                "ticket_update", ticket_id=ticket_id,
                request_id=f"demo-{ticket_id}-v{current['version']}",
                expected_version=current["version"], patch=patch,
            )
        return action("finish")


def run_ticket_demo(output: str | Path) -> dict:
    """Run all frozen train tasks through the existing benchmark as CPU harness evidence."""
    from .benchmark import build_plan, run_benchmark
    model = TicketDemoModel()
    tasks = calibration_tasks()
    plan = build_plan(
        CALIBRATION_TASK_IDS, model_id=model.model_id, environment_id=environment_id(),
        expected_backend=model.backend, seeds=CALIBRATION_SEEDS, max_steps=24,
        max_tokens=model.max_tokens, temperature=model.temperature, request_timeout=model.timeout,
        prompt_version="ticket-json-v1", evidence_scope=model.evidence_scope,
    )
    return run_benchmark(plan, fingerprint(plan), tasks, model, TicketEnvironment, output=output)
