"""JSON tools over explicitly synthetic, tenant-scoped business records.

Trusted callers initialize the database and bind a tenant and permissions.
Actions use the existing ``{"name": ..., "arguments": {...}}`` envelope.
Direct methods raise TicketToolError. Dispatch returns a JSON success/error
envelope through fixed tools within the trusted scope.

Business queries run on a consistent, tenant-only in-memory copy of customers
and tickets. Its schema contains only public business columns. An authorizer,
query-only mode, result limits and a VM budget constrain SQL execution.
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import tempfile
import time
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

from wll.protocol import fingerprint

MAX_QUERY_ROWS = 100
MAX_ACTION_BYTES = 65536
MAX_BATCH_TICKETS = 25
MAX_BATCH_RESPONSE_BYTES = MAX_ACTION_BYTES
MAX_SQL_BYTES = 16384
MAX_PARAMETERS = 32
MAX_JSON_DEPTH = 8
MAX_SYNTHETIC_RECORDS = 10000

_ID_PATTERN = r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}"
_STATUSES = ("open", "in_progress", "resolved")
_PRIORITIES = ("low", "normal", "high", "urgent")
_PERMISSIONS = {
    "ticket_get": "ticket:read",
    "business_query": "business:read",
    "ticket_update": "ticket:write",
    "ticket_readback": "ticket:read",
    "experimental_ticket_batch_update": "ticket:write",
    "experimental_ticket_batch_readback": "ticket:read",
}
_PUBLIC_COLUMNS = {
    "customers": {"customer_id": "TEXT", "name": "TEXT"},
    "tickets": {
        "ticket_id": "TEXT", "customer_id": "TEXT", "subject": "TEXT", "description": "TEXT",
        "status": "TEXT", "priority": "TEXT", "assignee": "TEXT", "version": "INTEGER",
    },
}
_SAFE_FUNCTIONS = frozenset({
    "abs", "avg", "coalesce", "count", "glob", "ifnull", "instr", "length",
    "like", "lower", "ltrim", "max", "min", "nullif", "round", "rtrim",
    "substr", "substring", "sum", "total", "trim", "upper",
})
_ERROR_CODES = (
    "invalid_arguments", "permission_denied", "not_found",
    "version_conflict", "idempotency_conflict", "query_limit_exceeded",
    "temporary_failure", "storage_error",
)
_SCHEMA = (
    """CREATE TABLE metadata (
        singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
        format_version INTEGER NOT NULL,
        data_kind TEXT NOT NULL CHECK (data_kind = 'synthetic')
    )""",
    """CREATE TABLE customers (
        tenant_id TEXT NOT NULL,
        customer_id TEXT NOT NULL,
        name TEXT NOT NULL,
        PRIMARY KEY (tenant_id, customer_id)
    )""",
    """CREATE TABLE tickets (
        tenant_id TEXT NOT NULL,
        ticket_id TEXT NOT NULL,
        customer_id TEXT NOT NULL,
        subject TEXT NOT NULL,
        description TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('open', 'in_progress', 'resolved')),
        priority TEXT NOT NULL CHECK (priority IN ('low', 'normal', 'high', 'urgent')),
        assignee TEXT,
        version INTEGER NOT NULL CHECK (version >= 1),
        PRIMARY KEY (tenant_id, ticket_id),
        FOREIGN KEY (tenant_id, customer_id) REFERENCES customers (tenant_id, customer_id)
    )""",
    """CREATE TABLE write_requests (
        tenant_id TEXT NOT NULL,
        request_id TEXT NOT NULL,
        payload_fingerprint TEXT NOT NULL,
        response_json TEXT NOT NULL,
        PRIMARY KEY (tenant_id, request_id)
    )""",
)


class TicketToolError(ValueError):
    """A stable tool failure with explicit retry guidance and safe details."""

    def __init__(
        self, code: str, message: str, *, retryable: bool = False, details: dict | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.details = details or {}

    def to_dict(self) -> dict:
        return {
            "code": self.code, "message": str(self),
            "retryable": self.retryable, "details": self.details,
        }


def _object(
    value: Any, required: set[str], optional: set[str] | frozenset[str] = frozenset(),
) -> dict:
    if type(value) is not dict or not required <= value.keys() or value.keys() - required - optional:
        raise TicketToolError("invalid_arguments", "Unexpected or missing object fields.")
    return value


def _text(value: Any, *, maximum: int, allow_empty: bool = False) -> str:
    if type(value) is not str or len(value) > maximum or (not allow_empty and not value):
        raise TicketToolError("invalid_arguments", "Invalid text value or length.")
    try:
        value.encode("utf-8")
    except UnicodeError:
        raise TicketToolError("invalid_arguments", "Invalid Unicode text.") from None
    return value


def _identifier(value: Any) -> str:
    if type(value) is not str or not re.fullmatch(_ID_PATTERN, value, flags=re.ASCII):
        raise TicketToolError("invalid_arguments", "Invalid business identifier.")
    return value


def _integer(value: Any, *, maximum: int) -> int:
    if type(value) is not int or not 1 <= value <= maximum:
        raise TicketToolError("invalid_arguments", "Invalid positive integer or limit.")
    return value


def _patch(value: Any) -> dict:
    allowed = {"subject", "description", "status", "priority", "assignee"}
    _object(value, set(), allowed)
    if not value:
        raise TicketToolError("invalid_arguments", "The ticket patch must contain a field.")
    result = dict(value)
    for field in ("subject", "description"):
        if field in result:
            _text(result[field], maximum=200 if field == "subject" else 4000,
                  allow_empty=field == "description")
    if "status" in result and (
        type(result["status"]) is not str or result["status"] not in _STATUSES
    ):
        raise TicketToolError("invalid_arguments", "Unknown ticket status.")
    if "priority" in result and (
        type(result["priority"]) is not str or result["priority"] not in _PRIORITIES
    ):
        raise TicketToolError("invalid_arguments", "Unknown ticket priority.")
    if result.get("assignee") is not None:
        _identifier(result["assignee"])
    return result


def _batch_tickets(value: Any) -> list[dict]:
    if type(value) is not list or not 1 <= len(value) <= MAX_BATCH_TICKETS:
        raise TicketToolError("invalid_arguments", "Expected a nonempty bounded ticket array.")
    tickets = []
    seen = set()
    for member in value:
        _object(member, {"ticket_id", "expected_version"})
        ticket_id = _identifier(member["ticket_id"])
        expected_version = _integer(member["expected_version"], maximum=2**63 - 2)
        if ticket_id in seen:
            raise TicketToolError("invalid_arguments", "Duplicate ticket in the selected set.")
        seen.add(ticket_id)
        tickets.append({"ticket_id": ticket_id, "expected_version": expected_version})
    return sorted(tickets, key=lambda member: member["ticket_id"])


def _batch_ticket_ids(value: Any) -> list[str]:
    if type(value) is not list or not 1 <= len(value) <= MAX_BATCH_TICKETS:
        raise TicketToolError("invalid_arguments", "Expected a nonempty bounded ticket ID array.")
    ticket_ids = [_identifier(ticket_id) for ticket_id in value]
    if len(set(ticket_ids)) != len(ticket_ids):
        raise TicketToolError("invalid_arguments", "Duplicate ticket in the selected set.")
    return sorted(ticket_ids)


def _batch_readback_result(receipt: dict, current: list[dict]) -> dict:
    changed = [
        ticket["ticket_id"]
        for committed, ticket in zip(receipt["tickets"], current, strict=True)
        if committed["version"] != ticket["version"]
    ]
    result = {
        "operation": receipt["operation"], "request_id": receipt["request_id"],
        "committed_tickets": receipt["tickets"], "tickets": current,
        "row_count": receipt["row_count"], "changed_ticket_ids": changed,
        "matches_committed_version": not changed,
    }
    # The MCP response contains both this JSON text and structured content.
    # Bound their shared payload before committing, not after a transport failure.
    size = len(json.dumps({"ok": True, "result": result}, ensure_ascii=False,
                          allow_nan=False, sort_keys=True).encode("utf-8"))
    if size > MAX_BATCH_RESPONSE_BYTES:
        raise TicketToolError(
            "query_limit_exceeded", "The complete batch readback exceeds the response byte limit.",
            details={"max_response_bytes": MAX_BATCH_RESPONSE_BYTES},
        )
    return result


def _check_json(value: Any, depth: int = 0) -> None:
    if depth > MAX_JSON_DEPTH:
        raise TicketToolError("invalid_arguments", "JSON nesting exceeds the limit.")
    kind = type(value)
    if kind is dict:
        for key, child in value.items():
            if type(key) is not str:
                raise TicketToolError("invalid_arguments", "JSON object keys must be strings.")
            _check_json(key, depth + 1)
            _check_json(child, depth + 1)
    elif kind is list:
        for child in value:
            _check_json(child, depth + 1)
    elif kind is str:
        _text(value, maximum=MAX_ACTION_BYTES, allow_empty=True)
    elif kind is float:
        if not math.isfinite(value):
            raise TicketToolError("invalid_arguments", "JSON numbers must be finite.")
    elif value is not None and kind not in (int, bool):
        raise TicketToolError("invalid_arguments", "Only JSON values are accepted.")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise TicketToolError("invalid_arguments", "Duplicate JSON object key.")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise TicketToolError("invalid_arguments", "JSON numbers must be finite.")


def _json_action(action: str | bytes | dict) -> dict:
    try:
        if type(action) is dict:
            _check_json(action)
            text = json.dumps(action, ensure_ascii=False, allow_nan=False)
        elif type(action) in (str, bytes):
            if len(action) > MAX_ACTION_BYTES:
                raise TicketToolError("invalid_arguments", "JSON action exceeds the byte limit.")
            text = action.decode("utf-8") if type(action) is bytes else action
        else:
            raise TicketToolError("invalid_arguments", "Expected a JSON object, text or UTF-8 bytes.")
        if len(text.encode("utf-8")) > MAX_ACTION_BYTES:
            raise TicketToolError("invalid_arguments", "JSON action exceeds the byte limit.")
        payload = json.loads(
            text, object_pairs_hook=_unique_object, parse_constant=_reject_constant,
        )
    except (UnicodeError, RecursionError, ValueError) as error:
        if isinstance(error, TicketToolError):
            raise
        raise TicketToolError("invalid_arguments", "Invalid JSON action.") from None
    _check_json(payload)
    return _object(payload, {"name", "arguments"})


def _storage_error(error: sqlite3.Error) -> TicketToolError:
    code = getattr(error, "sqlite_errorcode", 0) & 0xFF
    if code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
        return TicketToolError(
            "temporary_failure", "The business database is temporarily busy. Retry the same request.",
            retryable=True,
        )
    return TicketToolError("storage_error", "The business database operation failed.")


def initialize_database(database: str | Path, *, synthetic_data: dict) -> None:
    """Atomically create a new private database from declared synthetic records.

    The only top-level fields are data_kind, customers and tickets. Records
    accept business fields only. The trusted producer must supply synthetic
    material without evaluation goals, assertions, answers or protected traces.
    Initialization publishes a new database exclusively. Every initial ticket
    starts at version 1.
    """
    _check_json(synthetic_data)
    _object(synthetic_data, {"data_kind", "customers", "tickets"})
    if synthetic_data["data_kind"] != "synthetic":
        raise TicketToolError("invalid_arguments", "Business data must be explicitly synthetic.")
    customers, tickets = synthetic_data["customers"], synthetic_data["tickets"]
    if type(customers) is not list or type(tickets) is not list:
        raise TicketToolError("invalid_arguments", "Synthetic records must be JSON arrays.")
    if len(customers) + len(tickets) > MAX_SYNTHETIC_RECORDS:
        raise TicketToolError("invalid_arguments", "Synthetic record count exceeds the limit.")
    customer_rows = []
    for customer in customers:
        _object(customer, {"tenant_id", "customer_id", "name"})
        customer_rows.append((
            _identifier(customer["tenant_id"]), _identifier(customer["customer_id"]),
            _text(customer["name"], maximum=200),
        ))
    ticket_rows = []
    for ticket in tickets:
        _object(
            ticket, {"tenant_id", "ticket_id", "customer_id", "subject", "description",
                     "status", "priority"}, {"assignee"},
        )
        fields = _patch({key: ticket[key] for key in
                         ("subject", "description", "status", "priority")})
        assignee = ticket.get("assignee")
        if assignee is not None:
            _identifier(assignee)
        ticket_rows.append((
            _identifier(ticket["tenant_id"]), _identifier(ticket["ticket_id"]),
            _identifier(ticket["customer_id"]), fields["subject"], fields["description"],
            fields["status"], fields["priority"], assignee, 1,
        ))
    destination = Path(database).absolute()
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".sqlite") as temporary:
            with closing(sqlite3.connect(temporary.name)) as connection, connection:
                connection.execute("PRAGMA foreign_keys = ON")
                connection.execute("BEGIN")
                for statement in _SCHEMA:
                    connection.execute(statement)
                connection.execute("INSERT INTO metadata VALUES (1, 1, 'synthetic')")
                connection.executemany("INSERT INTO customers VALUES (?, ?, ?)", customer_rows)
                connection.executemany(
                    "INSERT INTO tickets VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", ticket_rows,
                )
            os.link(temporary.name, destination)
    except FileExistsError:
        raise TicketToolError("invalid_arguments", "The database already exists.") from None
    except sqlite3.IntegrityError:
        raise TicketToolError(
            "invalid_arguments", "Duplicate records or an invalid tenant-scoped customer reference.",
        ) from None
    except (OSError, sqlite3.Error):
        raise TicketToolError("storage_error", "Synthetic database initialization failed.") from None


def tool_schemas(*, experimental_batch_updates: bool = False) -> list[dict]:
    """Return fresh schemas, with batch tools only under explicit trusted opt-in."""
    if type(experimental_batch_updates) is not bool:
        raise TicketToolError("invalid_arguments", "The experimental batch setting must be boolean.")
    public_tables = ", ".join(
        f"{table}({', '.join(columns)})" for table, columns in _PUBLIC_COLUMNS.items()
    )
    identifier = {
        "type": "string", "minLength": 1, "maxLength": 64,
        "pattern": f"^{_ID_PATTERN}$",
    }
    patch = {
        "type": "object", "additionalProperties": False, "minProperties": 1,
        "properties": {
            "subject": {"type": "string", "minLength": 1, "maxLength": 200},
            "description": {"type": "string", "maxLength": 4000},
            "status": {"type": "string", "enum": list(_STATUSES)},
            "priority": {"type": "string", "enum": list(_PRIORITIES)},
            "assignee": {"anyOf": [identifier, {"type": "null"}]},
        },
    }
    inputs = {
        "ticket_get": ({"ticket_id": identifier}, ["ticket_id"]),
        "business_query": ({
            "sql": {
                "type": "string", "minLength": 1, "maxLength": MAX_SQL_BYTES,
                "description": (
                    "One SELECT or WITH query. Bind values with ? placeholders. "
                    f"Public tables are {public_tables}."
                ),
            },
            "parameters": {
                "type": "array", "maxItems": MAX_PARAMETERS,
                "items": {"anyOf": [
                    {"type": "string", "maxLength": 4000},
                    {"type": "integer", "minimum": -(2**63), "maximum": 2**63 - 1},
                    {"type": "number"}, {"type": "boolean"}, {"type": "null"},
                ]},
            },
            "max_rows": {"type": "integer", "minimum": 1, "maximum": MAX_QUERY_ROWS, "default": 50},
        }, ["sql", "parameters"]),
        "ticket_update": ({
            "ticket_id": identifier, "request_id": identifier,
            "expected_version": {"type": "integer", "minimum": 1, "maximum": 2**63 - 2},
            "patch": patch,
        }, ["ticket_id", "request_id", "expected_version", "patch"]),
        "ticket_readback": ({
            "ticket_id": identifier, "request_id": identifier,
        }, ["ticket_id", "request_id"]),
    }
    if experimental_batch_updates:
        inputs.update({
            "experimental_ticket_batch_update": ({
                "tickets": {
                    "type": "array", "minItems": 1, "maxItems": MAX_BATCH_TICKETS,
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
                "ticket_ids": {
                    "type": "array", "minItems": 1, "maxItems": MAX_BATCH_TICKETS,
                    "uniqueItems": True, "items": identifier,
                },
                "request_id": identifier,
            }, ["ticket_ids", "request_id"]),
        })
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
    }
    error_schema = {
        "type": "object", "additionalProperties": False,
        "required": ["code", "message", "retryable", "details"],
        "properties": {
            "code": {"type": "string", "enum": list(_ERROR_CODES)},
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
            "outputSchema": output_schema,
            "annotations": {
                "readOnlyHint": name not in {"ticket_update", "experimental_ticket_batch_update"},
                "idempotentHint": True,
            },
        }
        for name, (properties, required) in inputs.items()
    ]


class TicketTools:
    """Bind trusted scope once. Each invocation uses its own SQLite transaction."""

    def __init__(
        self, database: str | Path, *, tenant_id: str, permissions: set[str] | frozenset[str],
        busy_timeout_ms: int = 100, query_step_budget: int = 100000,
        query_timeout_seconds: float = 1.0, experimental_batch_updates: bool = False,
    ) -> None:
        if type(experimental_batch_updates) is not bool:
            raise TicketToolError("invalid_arguments", "The experimental batch setting must be boolean.")
        self._experimental_batch_updates = experimental_batch_updates
        self._tenant_id = _identifier(tenant_id)
        if type(permissions) not in (set, frozenset) or not permissions <= set(_PERMISSIONS.values()):
            raise TicketToolError("invalid_arguments", "Unknown or invalid trusted permissions.")
        _integer(busy_timeout_ms, maximum=60000)
        _integer(query_step_budget, maximum=10000000)
        if (
            type(query_timeout_seconds) not in (int, float)
            or not math.isfinite(query_timeout_seconds)
            or not 0 < query_timeout_seconds <= 60
        ):
            raise TicketToolError("invalid_arguments", "Invalid trusted query timeout.")
        self._database_uri = Path(database).absolute().as_uri() + "?mode=rw"
        self._permissions = frozenset(permissions)
        self._busy_timeout_ms = busy_timeout_ms
        self._query_step_budget = query_step_budget
        self._query_timeout_seconds = query_timeout_seconds
        with self._transaction():
            pass

    @contextmanager
    def _transaction(self, *, write: bool = False):
        connection = None
        try:
            connection = sqlite3.connect(
                self._database_uri, uri=True, timeout=self._busy_timeout_ms / 1000,
                isolation_level=None,
            )
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            metadata = connection.execute(
                "SELECT format_version, data_kind FROM metadata WHERE singleton = 1"
            ).fetchone()
            if metadata is None or tuple(metadata) != (1, "synthetic"):
                raise TicketToolError("storage_error", "Unrecognized synthetic database format.")
            yield connection
            connection.commit()
        except sqlite3.Error as error:
            raise _storage_error(error) from None
        finally:
            if connection is not None:
                connection.close()

    @property
    def experimental_batch_updates(self) -> bool:
        return self._experimental_batch_updates

    def _require(self, tool: str) -> None:
        if tool.startswith("experimental_") and not self._experimental_batch_updates:
            raise TicketToolError("invalid_arguments", "Experimental batch tools are not enabled.")
        if _PERMISSIONS[tool] not in self._permissions:
            raise TicketToolError("permission_denied", "The bound principal lacks this permission.")

    def _ticket(self, connection: sqlite3.Connection, ticket_id: str) -> dict:
        row = connection.execute(
            f"SELECT {', '.join(_PUBLIC_COLUMNS['tickets'])} FROM tickets "
            "WHERE tenant_id = ? AND ticket_id = ?", (self._tenant_id, ticket_id),
        ).fetchone()
        if row is None:
            raise TicketToolError("not_found", "Ticket not found in the bound tenant.")
        return dict(row)

    def dispatch(self, action: str | bytes | dict) -> dict:
        """Dispatch only JSON data to a fixed tool map and return a JSON envelope."""
        try:
            payload = _json_action(action)
            name = payload["name"]
            targets = {
                "ticket_get": self.ticket_get, "business_query": self.business_query,
                "ticket_update": self.ticket_update, "ticket_readback": self.ticket_readback,
            }
            if self._experimental_batch_updates:
                targets.update({
                    "experimental_ticket_batch_update": self.experimental_ticket_batch_update,
                    "experimental_ticket_batch_readback": self.experimental_ticket_batch_readback,
                })
            if type(name) is not str or name not in targets:
                raise TicketToolError("invalid_arguments", "Unknown business tool.")
            schema = next(schema["inputSchema"] for schema in tool_schemas(
                experimental_batch_updates=self._experimental_batch_updates,
            ) if schema["name"] == name)
            arguments = _object(
                payload["arguments"], set(schema["required"]), set(schema["properties"]),
            )
            return {"ok": True, "result": targets[name](**arguments)}
        except TicketToolError as error:
            return {"ok": False, "error": error.to_dict()}

    def ticket_get(self, *, ticket_id: str) -> dict:
        self._require("ticket_get")
        _identifier(ticket_id)
        with self._transaction() as connection:
            return {"ticket": self._ticket(connection, ticket_id)}

    def business_query(self, *, sql: str, parameters: list, max_rows: int = 50) -> dict:
        self._require("business_query")
        _text(sql, maximum=MAX_SQL_BYTES)
        if len(sql.encode("utf-8")) > MAX_SQL_BYTES or not re.match(r"\s*(SELECT|WITH)\b", sql, re.I):
            raise TicketToolError("invalid_arguments", "Expected one SELECT or WITH query.")
        _integer(max_rows, maximum=MAX_QUERY_ROWS)
        if type(parameters) is not list or len(parameters) > MAX_PARAMETERS:
            raise TicketToolError("invalid_arguments", "Expected a bounded SQL parameter array.")
        parameters = list(parameters)
        for value in parameters:
            _check_json(value)
            if type(value) in (dict, list) or (type(value) is int and not -(2**63) <= value < 2**63):
                raise TicketToolError("invalid_arguments", "SQL parameters must be SQLite JSON scalars.")
            if type(value) is str:
                _text(value, maximum=4000, allow_empty=True)

        with closing(sqlite3.connect(":memory:")) as query:
            with self._transaction() as source:
                for table, columns in _PUBLIC_COLUMNS.items():
                    # All identifiers come from the fixed public table declaration.
                    names = ", ".join(columns)
                    definitions = ", ".join(
                        f"{column} {kind}" for column, kind in columns.items()
                    )
                    query.execute(f"CREATE TABLE {table} ({definitions})")
                    rows = source.execute(
                        f"SELECT {names} FROM {table} WHERE tenant_id = ?", (self._tenant_id,),
                    ).fetchall()
                    placeholders = ", ".join("?" for _ in columns)
                    query.executemany(f"INSERT INTO {table} VALUES ({placeholders})", rows)
            query.commit()
            query.execute("PRAGMA query_only = ON")
            query.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_ACTION_BYTES)
            query.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, MAX_SQL_BYTES)
            query.setlimit(sqlite3.SQLITE_LIMIT_COLUMN, 32)
            query.setlimit(sqlite3.SQLITE_LIMIT_EXPR_DEPTH, 32)
            query.setlimit(sqlite3.SQLITE_LIMIT_COMPOUND_SELECT, 16)
            query.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, MAX_PARAMETERS)
            denied = False
            steps = 0
            deadline = time.monotonic() + self._query_timeout_seconds

            def authorize(operation, table, column, database, source):
                nonlocal denied
                if operation == sqlite3.SQLITE_SELECT:
                    return sqlite3.SQLITE_OK
                if (
                    operation == sqlite3.SQLITE_READ and table in _PUBLIC_COLUMNS
                    and (
                        (database == "main" and column in _PUBLIC_COLUMNS[table])
                        # SQLite reports COUNT(*) reads with no column or database.
                        or (database in ("main", None) and column == "")
                    )
                ):
                    return sqlite3.SQLITE_OK
                if (
                    operation == sqlite3.SQLITE_FUNCTION and type(column) is str
                    and column.lower() in _SAFE_FUNCTIONS
                ):
                    return sqlite3.SQLITE_OK
                denied = True
                return sqlite3.SQLITE_DENY

            def progress():
                nonlocal steps
                steps += 100
                return int(steps > self._query_step_budget or time.monotonic() > deadline)

            query.set_authorizer(authorize)
            query.set_progress_handler(progress, 100)
            try:
                cursor = query.execute(sql, parameters)
                rows = cursor.fetchmany(max_rows + 1)
                if len(rows) > max_rows:
                    raise TicketToolError(
                        "query_limit_exceeded", "Query returned too many rows.",
                        details={"max_rows": max_rows},
                    )
                result = {
                    "columns": [column[0] for column in cursor.description],
                    "rows": [list(row) for row in rows], "row_count": len(rows),
                }
                _check_json(result)
                return result
            except sqlite3.Error as error:
                code = getattr(error, "sqlite_errorcode", 0) & 0xFF
                if denied:
                    raise TicketToolError(
                        "permission_denied", "SQL attempted an operation outside the public read scope.",
                    ) from None
                if code in (sqlite3.SQLITE_INTERRUPT, sqlite3.SQLITE_TOOBIG):
                    raise TicketToolError(
                        "query_limit_exceeded", "Query exceeded its work, time or value-size limit.",
                    ) from None
                raise TicketToolError(
                    "invalid_arguments", "SQL or its bound parameters cannot be executed.",
                ) from None

    def ticket_update(
        self, *, ticket_id: str, request_id: str, expected_version: int, patch: dict,
    ) -> dict:
        self._require("ticket_update")
        _identifier(ticket_id)
        _identifier(request_id)
        _integer(expected_version, maximum=2**63 - 2)
        patch = _patch(patch)
        payload_hash = fingerprint({
            "ticket_id": ticket_id, "expected_version": expected_version, "patch": patch,
        })
        with self._transaction(write=True) as connection:
            receipt = connection.execute(
                "SELECT payload_fingerprint, response_json FROM write_requests "
                "WHERE tenant_id = ? AND request_id = ?", (self._tenant_id, request_id),
            ).fetchone()
            if receipt is not None:
                if receipt["payload_fingerprint"] != payload_hash:
                    raise TicketToolError(
                        "idempotency_conflict", "This request ID is already bound to another payload.",
                    )
                return json.loads(receipt["response_json"])
            current = self._ticket(connection, ticket_id)
            if current["version"] != expected_version:
                raise TicketToolError(
                    "version_conflict", "The ticket version changed. Read it before a new update.",
                    details={"current_version": current["version"]},
                )
            columns = sorted(patch)
            assignments = ", ".join(f"{column} = ?" for column in columns)
            changed = connection.execute(
                f"UPDATE tickets SET {assignments}, version = version + 1 "
                "WHERE tenant_id = ? AND ticket_id = ? AND version = ?",
                [patch[column] for column in columns]
                + [self._tenant_id, ticket_id, expected_version],
            )
            if changed.rowcount != 1:
                raise TicketToolError("storage_error", "Ticket write did not affect exactly one record.")
            result = {"request_id": request_id, "ticket": self._ticket(connection, ticket_id)}
            connection.execute(
                "INSERT INTO write_requests VALUES (?, ?, ?, ?)",
                (self._tenant_id, request_id, payload_hash,
                 json.dumps(result, ensure_ascii=False, allow_nan=False)),
            )
            return result

    def experimental_ticket_batch_update(
        self, *, tickets: list[dict], request_id: str, patch: dict,
    ) -> dict:
        """Validate every supplied member and persist all writes with one receipt."""
        self._require("experimental_ticket_batch_update")
        tickets = _batch_tickets(tickets)
        _identifier(request_id)
        patch = _patch(patch)
        operation = "experimental_ticket_batch_update"
        payload_hash = fingerprint({"operation": operation, "tickets": tickets, "patch": patch})
        with self._transaction(write=True) as connection:
            receipt = connection.execute(
                "SELECT payload_fingerprint, response_json FROM write_requests "
                "WHERE tenant_id = ? AND request_id = ?", (self._tenant_id, request_id),
            ).fetchone()
            if receipt is not None:
                if receipt["payload_fingerprint"] != payload_hash:
                    raise TicketToolError(
                        "idempotency_conflict", "This request ID is already bound to another payload.",
                    )
                return json.loads(receipt["response_json"])
            current = [self._ticket(connection, member["ticket_id"]) for member in tickets]
            conflicts = [
                {"ticket_id": member["ticket_id"], "expected_version": member["expected_version"],
                 "current_version": ticket["version"]}
                for member, ticket in zip(tickets, current, strict=True)
                if member["expected_version"] != ticket["version"]
            ]
            if conflicts:
                raise TicketToolError(
                    "version_conflict", "A selected ticket version changed. Read the set before a new update.",
                    details={"conflicts": conflicts},
                )
            columns = sorted(patch)
            assignments = ", ".join(f"{column} = ?" for column in columns)
            for member in tickets:
                changed = connection.execute(
                    f"UPDATE tickets SET {assignments}, version = version + 1 "
                    "WHERE tenant_id = ? AND ticket_id = ? AND version = ?",
                    [patch[column] for column in columns]
                    + [self._tenant_id, member["ticket_id"], member["expected_version"]],
                )
                if changed.rowcount != 1:
                    raise TicketToolError("storage_error", "Ticket write did not affect exactly one record.")
            committed = [self._ticket(connection, member["ticket_id"]) for member in tickets]
            if any(
                ticket["version"] != member["expected_version"] + 1
                or any(ticket[field] != value for field, value in patch.items())
                for member, ticket in zip(tickets, committed, strict=True)
            ):
                raise TicketToolError("storage_error", "Batch readback differs from the requested writes.")
            result = {"operation": operation, "request_id": request_id,
                      "tickets": committed, "row_count": len(committed)}
            _batch_readback_result(result, committed)
            receipt = connection.execute(
                "INSERT INTO write_requests VALUES (?, ?, ?, ?)",
                (self._tenant_id, request_id, payload_hash,
                 json.dumps(result, ensure_ascii=False, allow_nan=False)),
            )
            if receipt.rowcount != 1:
                raise TicketToolError("storage_error", "Batch receipt was not persisted.")
            return result

    def experimental_ticket_batch_readback(self, *, ticket_ids: list[str], request_id: str) -> dict:
        """Return all committed and current rows, or reject mismatched membership."""
        self._require("experimental_ticket_batch_readback")
        ticket_ids = _batch_ticket_ids(ticket_ids)
        _identifier(request_id)
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT response_json FROM write_requests WHERE tenant_id = ? AND request_id = ?",
                (self._tenant_id, request_id),
            ).fetchone()
            if row is None:
                raise TicketToolError("not_found", "Committed batch request not found.")
            receipt = json.loads(row["response_json"])
            if receipt.get("operation") != "experimental_ticket_batch_update":
                raise TicketToolError("not_found", "Committed batch request not found.")
            if [ticket["ticket_id"] for ticket in receipt["tickets"]] != ticket_ids:
                raise TicketToolError("invalid_arguments", "Readback must include the entire committed ticket set.")
            current = [self._ticket(connection, ticket_id) for ticket_id in ticket_ids]
            return _batch_readback_result(receipt, current)

    def ticket_readback(self, *, ticket_id: str, request_id: str) -> dict:
        self._require("ticket_readback")
        _identifier(ticket_id)
        _identifier(request_id)
        with self._transaction() as connection:
            current = self._ticket(connection, ticket_id)
            receipt = connection.execute(
                "SELECT response_json FROM write_requests WHERE tenant_id = ? AND request_id = ?",
                (self._tenant_id, request_id),
            ).fetchone()
            if receipt is None:
                raise TicketToolError("not_found", "Committed request not found for this ticket.")
            payload = json.loads(receipt["response_json"])
            if "ticket" not in payload:
                raise TicketToolError("not_found", "Committed request not found for this ticket.")
            committed = payload["ticket"]
            if committed["ticket_id"] != ticket_id:
                raise TicketToolError("not_found", "Committed request not found for this ticket.")
            return {
                "request_id": request_id, "committed_ticket": committed, "ticket": current,
                "matches_committed_version": current["version"] == committed["version"],
            }
