import copy
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from wll.ticket_tools import (
    MAX_ACTION_BYTES,
    MAX_QUERY_ROWS,
    TicketToolError,
    TicketTools,
    initialize_database,
    tool_schemas,
)

PERMISSIONS = {"ticket:read", "business:read", "ticket:write"}


def synthetic_data():
    customers = [
        {"tenant_id": "alpha", "customer_id": "shared", "name": "Synthetic Alpha"},
        {"tenant_id": "beta", "customer_id": "shared", "name": "Synthetic Beta"},
    ]
    tickets = [
        {
            "tenant_id": tenant, "ticket_id": ticket, "customer_id": "shared",
            "subject": subject, "description": "Synthetic business fixture",
            "status": "open", "priority": "normal", "assignee": None,
        }
        for tenant, ticket, subject in (
            ("alpha", "shared", "Alpha request"),
            ("alpha", "alpha-only", "Second alpha request"),
            ("beta", "shared", "Beta private request"),
            ("beta", "beta-only", "Beta private extra request"),
        )
    ]
    return {"data_kind": "synthetic", "customers": customers, "tickets": tickets}


def test_initialization_commits_schema_and_seed_data_together(tmp_path, monkeypatch):
    connect = sqlite3.connect
    statements = []

    def trace_connection(*args, **kwargs):
        connection = connect(*args, **kwargs)
        connection.set_trace_callback(statements.append)
        return connection

    monkeypatch.setattr(sqlite3, "connect", trace_connection)
    path = tmp_path / "business.sqlite"
    initialize_database(path, synthetic_data=synthetic_data())

    operations = [statement.split()[0] for statement in statements]
    assert operations.count("BEGIN") == operations.count("COMMIT") == 1
    assert operations.index("BEGIN") < operations.index("CREATE") < operations.index("INSERT")
    assert operations[-1] == "COMMIT"


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "business.sqlite"
    initialize_database(path, synthetic_data=synthetic_data())
    return path


@pytest.fixture
def tools(database):
    return TicketTools(database, tenant_id="alpha", permissions=PERMISSIONS)


def call(tools, name, **arguments):
    result = tools.dispatch({"name": name, "arguments": arguments})
    json.dumps(result, allow_nan=False)
    return result


def update(tools, **overrides):
    arguments = {
        "ticket_id": "shared", "request_id": "request-1",
        "expected_version": 1, "patch": {"status": "in_progress"},
    }
    arguments.update(overrides)
    return call(tools, "ticket_update", **arguments)


def error_code(result):
    assert result["ok"] is False
    assert result["error"]["retryable"] is False
    return result["error"]["code"]


def test_get_and_parameterized_join_are_tenant_scoped(tools):
    assert call(tools, "ticket_get", ticket_id="shared")["result"]["ticket"]["subject"] == "Alpha request"
    assert error_code(call(tools, "ticket_get", ticket_id="beta-only")) == "not_found"
    response = call(
        tools, "business_query",
        sql="SELECT t.ticket_id, c.name FROM tickets t JOIN customers c "
            "ON t.customer_id = c.customer_id WHERE t.ticket_id = ?",
        parameters=["shared"],
    )
    assert response["result"] == {
        "columns": ["ticket_id", "name"], "rows": [["shared", "Synthetic Alpha"]], "row_count": 1,
    }


def test_business_query_cannot_leak_other_tenants_without_a_filter(tools):
    result = call(
        tools, "business_query", sql="SELECT subject FROM main.tickets ORDER BY subject", parameters=[],
    )
    assert result["result"]["rows"] == [["Alpha request"], ["Second alpha request"]]
    attack = call(
        tools, "business_query",
        sql="SELECT name FROM customers WHERE customer_id = ? OR ? = 1",
        parameters=["beta-only", 1],
    )
    assert attack["result"]["rows"] == [["Synthetic Alpha"]]


def test_sql_parameters_are_data_and_binding_count_is_checked(tools):
    injection = "shared' OR 1=1; DELETE FROM tickets; --"
    response = call(
        tools, "business_query", sql="SELECT subject FROM tickets WHERE ticket_id = ?",
        parameters=[injection],
    )
    assert response["result"]["rows"] == []
    for parameters in ([], ["shared", "extra"]):
        assert error_code(call(
            tools, "business_query", sql="SELECT subject FROM tickets WHERE ticket_id = ?",
            parameters=parameters,
        )) == "invalid_arguments"
    assert call(tools, "ticket_get", ticket_id="shared")["result"]["ticket"]["version"] == 1


@pytest.mark.parametrize("sql,parameters", [
    ("SELECT * FROM tickets; DELETE FROM tickets", []),
    ("SELECT * FROM tickets; SELECT * FROM customers", []),
    ("UPDATE tickets SET status = 'resolved'", []),
    ("DELETE FROM tickets RETURNING ticket_id", []),
    ("INSERT INTO tickets (ticket_id) VALUES ('injected')", []),
    ("PRAGMA query_only = OFF", []),
    ("ATTACH DATABASE ? AS stolen", ["business.sqlite"]),
    ("CREATE TABLE stolen AS SELECT * FROM tickets", []),
    ("WITH chosen AS (SELECT * FROM tickets) DELETE FROM tickets", []),
    ("SELECT name FROM customers; /* tail */ PRAGMA writable_schema = ON", []),
])
def test_sql_escape_multi_statement_and_write_operations_are_rejected(tools, sql, parameters):
    result = call(tools, "business_query", sql=sql, parameters=parameters)
    assert error_code(result) in {"invalid_arguments", "permission_denied"}
    assert call(tools, "ticket_get", ticket_id="shared")["result"]["ticket"]["version"] == 1


@pytest.mark.parametrize("sql,parameters", [
    ("SELECT name, sql FROM sqlite_master", []),
    ("SELECT * FROM sqlite_schema", []),
    ("SELECT * FROM write_requests", []),
    ("SELECT * FROM metadata", []),
    ("SELECT * FROM pragma_database_list()", []),
    ("SELECT load_extension(?)", ["/tmp/untrusted.so"]),
    ("SELECT randomblob(1000000000)", []),
    ("WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n) SELECT x FROM n", []),
    ("WITH tickets AS (SELECT * FROM main.write_requests) SELECT * FROM tickets", []),
    ("WITH customers AS (SELECT * FROM main.sqlite_master) SELECT * FROM customers", []),
])
def test_authorizer_and_isolated_query_database_reject_private_reads_and_functions(tools, sql, parameters):
    assert error_code(call(
        tools, "business_query", sql=sql, parameters=parameters,
    )) in {"permission_denied", "invalid_arguments"}


def test_select_cte_aggregate_and_duplicate_column_names_work(tools):
    result = call(
        tools, "business_query",
        sql="WITH selected AS (SELECT * FROM tickets WHERE status = ?) "
            "SELECT count(*) AS n, max(version) AS n FROM selected", parameters=["open"],
    )
    assert result["result"] == {"columns": ["n", "n"], "rows": [[2, 1]], "row_count": 1}


def test_count_star_reads_with_no_database_in_authorizer_are_allowed(tools):
    result = call(
        tools, "business_query", sql="SELECT count(*) FROM tickets t1, tickets t2", parameters=[],
    )
    assert result["result"]["rows"] == [[4]]


def test_query_copy_preserves_sqlite_column_affinity(tools):
    response = call(
        tools, "business_query",
        sql="SELECT count(*) FROM tickets WHERE version = ?", parameters=["1"],
    )
    assert response["result"]["rows"] == [[2]]


def test_returned_row_limit_is_enforced_without_silent_truncation(tools):
    assert error_code(call(
        tools, "business_query", sql="SELECT * FROM tickets", parameters=[], max_rows=1,
    )) == "query_limit_exceeded"
    assert call(
        tools, "business_query", sql="SELECT * FROM tickets LIMIT ?", parameters=[1], max_rows=1,
    )["result"]["row_count"] == 1
    assert error_code(call(
        tools, "business_query", sql="SELECT 1", parameters=[], max_rows=MAX_QUERY_ROWS + 1,
    )) == "invalid_arguments"


def test_expensive_aggregate_is_stopped_by_vm_budget(database):
    tools = TicketTools(
        database, tenant_id="alpha", permissions=PERMISSIONS, query_step_budget=100,
    )
    sql = "SELECT count(*) FROM " + ", ".join(f"tickets t{i}" for i in range(12))
    assert error_code(call(tools, "business_query", sql=sql, parameters=[])) == "query_limit_exceeded"


@pytest.mark.parametrize("sql", ["SELECT CAST('abc' AS BLOB)", "SELECT 1e999"])
def test_non_json_sql_outputs_are_rejected(tools, sql):
    assert error_code(call(tools, "business_query", sql=sql, parameters=[])) == "invalid_arguments"


@pytest.mark.parametrize("tool,arguments", [
    ("ticket_get", {"ticket_id": "shared"}),
    ("business_query", {"sql": "SELECT 1", "parameters": []}),
    ("ticket_update", {
        "ticket_id": "shared", "request_id": "r", "expected_version": 1, "patch": {"status": "resolved"},
    }),
    ("ticket_readback", {"ticket_id": "shared", "request_id": "r"}),
])
def test_permissions_are_bound_and_cannot_be_supplied_in_arguments(database, tool, arguments):
    tools = TicketTools(database, tenant_id="alpha", permissions=set())
    assert error_code(call(tools, tool, **arguments)) == "permission_denied"
    assert error_code(call(tools, tool, **arguments, tenant_id="beta")) == "invalid_arguments"


def test_update_readback_and_retry_after_reopening_database(database, tools):
    result = update(tools)
    assert result["result"]["ticket"]["version"] == 2
    assert result["result"]["ticket"]["status"] == "in_progress"
    reopened = TicketTools(database, tenant_id="alpha", permissions=PERMISSIONS)
    assert update(reopened) == result
    readback = call(reopened, "ticket_readback", ticket_id="shared", request_id="request-1")["result"]
    assert readback["committed_ticket"] == readback["ticket"] == result["result"]["ticket"]
    assert readback["matches_committed_version"] is True
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT count(*) FROM write_requests").fetchone()[0] == 1


def test_same_payload_with_different_key_order_is_idempotent(tools):
    first = update(tools, patch={"status": "in_progress", "priority": "high"})
    assert update(tools, patch={"priority": "high", "status": "in_progress"}) == first


def test_editable_text_values_are_parameterized_on_writes(tools):
    injection = "x', version = 999; DELETE FROM tickets; --"
    response = update(tools, patch={"subject": injection, "description": injection})
    assert response["result"]["ticket"]["subject"] == injection
    assert response["result"]["ticket"]["description"] == injection
    assert response["result"]["ticket"]["version"] == 2
    assert call(tools, "ticket_get", ticket_id="alpha-only")["result"]["ticket"]["version"] == 1


@pytest.mark.parametrize("changed", [
    {"patch": {"status": "resolved"}},
    {"expected_version": 2},
    {"ticket_id": "alpha-only"},
])
def test_reused_request_id_with_a_different_payload_is_rejected(tools, changed):
    update(tools)
    assert error_code(update(tools, **changed)) == "idempotency_conflict"
    assert call(tools, "ticket_get", ticket_id="shared")["result"]["ticket"]["version"] == 2


def test_version_conflict_does_not_consume_request_id(tools):
    update(tools)
    result = update(tools, request_id="request-2")
    assert error_code(result) == "version_conflict"
    assert result["error"]["details"] == {"current_version": 2}
    assert update(tools, request_id="request-2", expected_version=2)["result"]["ticket"]["version"] == 3


def test_receipt_replay_and_readback_preserve_prior_write_after_later_updates(tools):
    original = update(tools)
    update(tools, request_id="request-2", expected_version=2, patch={"status": "resolved"})
    assert update(tools) == original
    readback = call(tools, "ticket_readback", ticket_id="shared", request_id="request-1")["result"]
    assert readback["committed_ticket"]["version"] == 2
    assert readback["ticket"]["version"] == 3
    assert readback["matches_committed_version"] is False


def test_cross_tenant_writes_readbacks_and_request_ids_are_isolated(database, tools):
    update(tools)
    beta = TicketTools(database, tenant_id="beta", permissions=PERMISSIONS)
    assert error_code(call(beta, "ticket_readback", ticket_id="shared", request_id="request-1")) == "not_found"
    beta_update = update(beta, patch={"priority": "urgent"})
    assert beta_update["result"]["ticket"]["subject"] == "Beta private request"
    assert call(tools, "ticket_get", ticket_id="shared")["result"]["ticket"]["priority"] == "normal"
    assert error_code(update(tools, ticket_id="beta-only", request_id="new-request")) == "not_found"
    assert error_code(call(
        tools, "ticket_readback", ticket_id="alpha-only", request_id="request-1",
    )) == "not_found"


def test_receipt_insert_failure_rolls_back_ticket_mutation_and_allows_retry(database, tools):
    with sqlite3.connect(database) as connection:
        connection.execute(
            "CREATE TRIGGER fail_receipt BEFORE INSERT ON write_requests "
            "BEGIN SELECT RAISE(ABORT, 'synthetic storage failure'); END"
        )
    assert error_code(update(tools)) == "storage_error"
    assert call(tools, "ticket_get", ticket_id="shared")["result"]["ticket"]["version"] == 1
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT count(*) FROM write_requests").fetchone()[0] == 0
        connection.execute("DROP TRIGGER fail_receipt")
    assert update(tools)["result"]["ticket"]["version"] == 2


def test_ignored_write_cannot_create_a_successful_receipt(database, tools):
    with sqlite3.connect(database) as connection:
        connection.execute(
            "CREATE TRIGGER ignore_write BEFORE UPDATE ON tickets "
            "BEGIN SELECT RAISE(IGNORE); END"
        )
    assert error_code(update(tools)) == "storage_error"
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT count(*) FROM write_requests").fetchone()[0] == 0
    assert call(tools, "ticket_get", ticket_id="shared")["result"]["ticket"]["version"] == 1


def test_actual_database_lock_is_retryable_and_preserves_request_id(database, tools):
    locked = sqlite3.connect(database, isolation_level=None)
    try:
        locked.execute("BEGIN IMMEDIATE")
        response = update(tools)
        assert response["ok"] is False
        assert response["error"]["code"] == "temporary_failure"
        assert response["error"]["retryable"] is True
    finally:
        locked.close()
    assert update(tools)["result"]["ticket"]["version"] == 2


@pytest.mark.parametrize("same_request", [True, False])
def test_concurrent_updates_serialize_idempotency_and_versions(database, same_request):
    tools = TicketTools(database, tenant_id="alpha", permissions=PERMISSIONS, busy_timeout_ms=5000)
    barrier = Barrier(2)

    def invoke(index):
        barrier.wait(timeout=5)
        return update(tools, request_id="r" if same_request else f"r-{index}")

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(invoke, range(2)))
    if same_request:
        assert results[0] == results[1]
        assert results[0]["ok"] is True
    else:
        assert sum(result["ok"] for result in results) == 1
        assert [result["error"]["code"] for result in results if not result["ok"]] == ["version_conflict"]
    assert call(tools, "ticket_get", ticket_id="shared")["result"]["ticket"]["version"] == 2


@pytest.mark.parametrize("changed", [
    {"expected_version": True}, {"expected_version": 0}, {"expected_version": 2**63},
    {"patch": {}}, {"patch": {"tenant_id": "beta"}}, {"patch": {"version": 9}},
    {"patch": {"customer_id": "other"}}, {"patch": {"status": "unknown"}},
    {"patch": {"assignee": []}}, {"patch": {"description": 1}},
    {"ticket_id": "../shared"}, {"request_id": "r' OR 1=1 --"},
])
def test_update_parameter_errors_never_mutate_storage(tools, changed):
    assert error_code(update(tools, **changed)) == "invalid_arguments"
    assert call(tools, "ticket_get", ticket_id="shared")["result"]["ticket"]["version"] == 1


@pytest.mark.parametrize("action", [
    '{"name":"ticket_get","name":"ticket_update","arguments":{"ticket_id":"shared"}}',
    '{"name":"ticket_get","arguments":{"ticket_id":"shared","ticket_id":"beta-only"}}',
    '{"name":"business_query","arguments":{"sql":"SELECT ?","parameters":[NaN]}}',
    b"\xff",
    {"name": "ticket_get", "arguments": {"ticket_id": "shared"}, "permissions": ["ticket:write"]},
    {"name": "__init__", "arguments": {}},
    {"name": "ticket_get", "arguments": []},
    {"name": "ticket_get", "arguments": {"ticket_id": "shared", "python": "raise SystemExit"}},
    {"name": "ticket_get", "arguments": {"ticket_id": "\ud800"}},
    " " * (MAX_ACTION_BYTES + 1),
    {"name": "business_query", "arguments": {"sql": "SELECT ?", "parameters": [float("inf")]}},
])
def test_json_boundary_rejects_ambiguous_invalid_or_executable_fields(tools, action):
    assert error_code(tools.dispatch(action)) == "invalid_arguments"


def test_cyclic_or_deep_json_and_non_json_objects_are_rejected(tools):
    cyclic = {}
    cyclic["cycle"] = cyclic
    assert error_code(tools.dispatch(cyclic)) == "invalid_arguments"
    assert error_code(tools.dispatch({"name": "ticket_get", "arguments": {"ticket_id": object()}})) == "invalid_arguments"
    nested = "[" * 100 + "0" + "]" * 100
    assert error_code(tools.dispatch(nested)) == "invalid_arguments"


def test_utf8_bytes_json_action_and_direct_method_error_contract(tools):
    action = json.dumps({"name": "ticket_get", "arguments": {"ticket_id": "shared"}}).encode()
    assert tools.dispatch(action) == call(tools, "ticket_get", ticket_id="shared")
    with pytest.raises(TicketToolError) as caught:
        tools.ticket_get(ticket_id="beta-only")
    assert caught.value.to_dict()["code"] == "not_found"


@pytest.mark.parametrize("change", [
    {"data_kind": "appworld"}, {"evaluation_goal": "resolved"},
    {"assertions": ["ticket.status == resolved"]}, {"hidden_answer": {"status": "resolved"}},
])
def test_initialization_requires_declared_synthetic_business_fields(tmp_path, change):
    data = synthetic_data()
    data.update(change)
    path = tmp_path / "rejected.sqlite"
    with pytest.raises(TicketToolError) as caught:
        initialize_database(path, synthetic_data=data)
    assert caught.value.code == "invalid_arguments"
    assert not path.exists()


def test_initialization_rejects_answers_inside_record_metadata(tmp_path):
    data = synthetic_data()
    data["tickets"][0]["expected_state"] = {"status": "resolved"}
    with pytest.raises(TicketToolError):
        initialize_database(tmp_path / "rejected.sqlite", synthetic_data=data)


def test_initialization_is_atomic_for_duplicate_and_cross_tenant_reference_failures(tmp_path):
    for index, data in enumerate((synthetic_data(), synthetic_data())):
        if index == 0:
            data["tickets"].append(copy.deepcopy(data["tickets"][0]))
        else:
            data["customers"] = [data["customers"][1]]
        path = tmp_path / f"rejected-{index}.sqlite"
        with pytest.raises(TicketToolError) as caught:
            initialize_database(path, synthetic_data=data)
        assert caught.value.code == "invalid_arguments"
        assert not path.exists()
    assert list(tmp_path.iterdir()) == []


def test_existing_database_is_preserved_and_missing_database_is_not_created(database, tmp_path):
    original = database.read_bytes()
    with pytest.raises(TicketToolError):
        initialize_database(database, synthetic_data=synthetic_data())
    assert database.read_bytes() == original
    assert database.stat().st_mode & 0o777 == 0o600
    missing = tmp_path / "missing.sqlite"
    with pytest.raises(TicketToolError) as caught:
        TicketTools(missing, tenant_id="alpha", permissions=PERMISSIONS)
    assert caught.value.code == "storage_error"
    assert not missing.exists()


def test_public_json_schemas_describe_fixed_scope_inputs_and_errors():
    schemas = tool_schemas()
    assert {schema["name"] for schema in schemas} == {
        "ticket_get", "business_query", "ticket_update", "ticket_readback",
    }
    json.dumps(schemas, allow_nan=False)
    for schema in schemas:
        inputs = schema["inputSchema"]
        assert inputs["type"] == "object"
        assert inputs["additionalProperties"] is False
        assert set(inputs["required"]) <= inputs["properties"].keys()
        assert "tenant_id" not in inputs["properties"]
        assert "permissions" not in inputs["properties"]
        assert schema["outputSchema"]["type"] == "object"
    schemas[0]["inputSchema"]["properties"].clear()
    assert "ticket_id" in tool_schemas()[0]["inputSchema"]["properties"]


def test_experimental_batch_conflict_preserves_the_complete_selection(database, tools):
    assert update(tools, ticket_id="alpha-only", request_id="concurrent-edit")["ok"]
    before = call(
        tools, "business_query",
        sql="SELECT ticket_id, status, priority, version FROM tickets ORDER BY ticket_id",
        parameters=[],
    )["result"]
    batch_tools = TicketTools(
        database, tenant_id="alpha", permissions=PERMISSIONS, experimental_batch_updates=True,
    )
    arguments = {
        "request_id": "selected-set",
        "tickets": [
            {"ticket_id": "shared", "expected_version": 1},
            {"ticket_id": "alpha-only", "expected_version": 1},
        ],
        "patch": {"priority": "urgent"},
    }
    rejected = call(batch_tools, "experimental_ticket_batch_update", **arguments)
    assert error_code(rejected) == "version_conflict"
    assert rejected["error"]["details"]["conflicts"] == [
        {"ticket_id": "alpha-only", "expected_version": 1, "current_version": 2},
    ]
    after = call(
        tools, "business_query",
        sql="SELECT ticket_id, status, priority, version FROM tickets ORDER BY ticket_id",
        parameters=[],
    )["result"]
    assert after == before
    assert error_code(call(
        batch_tools, "experimental_ticket_batch_readback",
        ticket_ids=["shared", "alpha-only"], request_id="selected-set",
    )) == "not_found"
    arguments["tickets"][1]["expected_version"] = 2
    committed = call(batch_tools, "experimental_ticket_batch_update", **arguments)["result"]
    assert committed["operation"] == "experimental_ticket_batch_update"
    assert committed["request_id"] == "selected-set"
    assert committed["row_count"] == 2
    assert [(row["ticket_id"], row["priority"], row["version"]) for row in committed["tickets"]] == [
        ("alpha-only", "urgent", 3), ("shared", "urgent", 2),
    ]
    readback = call(
        batch_tools, "experimental_ticket_batch_readback",
        ticket_ids=["shared", "alpha-only"], request_id="selected-set",
    )["result"]
    assert readback["tickets"] == readback["committed_tickets"] == committed["tickets"]
    assert readback["row_count"] == 2
    assert readback["changed_ticket_ids"] == []
    assert readback["matches_committed_version"] is True


@pytest.fixture
def batch_tools(database):
    return TicketTools(
        database, tenant_id="alpha", permissions=PERMISSIONS, experimental_batch_updates=True,
    )


def batch_update(tools, **overrides):
    arguments = {
        "request_id": "batch-1",
        "tickets": [
            {"ticket_id": "shared", "expected_version": 1},
            {"ticket_id": "alpha-only", "expected_version": 1},
        ],
        "patch": {"priority": "urgent"},
    }
    arguments.update(overrides)
    return call(tools, "experimental_ticket_batch_update", **arguments)


@pytest.mark.parametrize("fault", ["rewritten_member", "ignored_receipt"])
def test_batch_cannot_acknowledge_unwritten_patch_or_missing_receipt(database, batch_tools, fault):
    if fault == "rewritten_member":
        trigger = (
            "CREATE TRIGGER fail_batch AFTER UPDATE ON tickets WHEN NEW.ticket_id = 'shared' "
            "BEGIN UPDATE tickets SET priority = 'normal' "
            "WHERE tenant_id = NEW.tenant_id AND ticket_id = NEW.ticket_id; END"
        )
    else:
        trigger = (
            "CREATE TRIGGER fail_batch BEFORE INSERT ON write_requests "
            "BEGIN SELECT RAISE(IGNORE); END"
        )
    with sqlite3.connect(database) as connection:
        connection.execute(trigger)
    failed = batch_update(batch_tools)
    assert error_code(failed) == "storage_error"
    unchanged = call(
        batch_tools, "business_query",
        sql="SELECT ticket_id, priority, version FROM tickets ORDER BY ticket_id", parameters=[],
    )["result"]["rows"]
    assert unchanged == [["alpha-only", "normal", 1], ["shared", "normal", 1]]
    assert error_code(call(
        batch_tools, "experimental_ticket_batch_readback",
        ticket_ids=["shared", "alpha-only"], request_id="batch-1",
    )) == "not_found"
    with sqlite3.connect(database) as connection:
        connection.execute("DROP TRIGGER fail_batch")
    assert batch_update(batch_tools)["result"]["row_count"] == 2


def test_batch_opt_in_preserves_default_tools_and_normal_single_calls(tools, batch_tools):
    assert error_code(batch_update(tools)) == "invalid_arguments"
    with pytest.raises(TicketToolError) as disabled:
        tools.experimental_ticket_batch_readback(ticket_ids=["shared"], request_id="r")
    assert disabled.value.code == "invalid_arguments"
    assert [definition["name"] for definition in tool_schemas(experimental_batch_updates=True)] == [
        "ticket_get", "business_query", "ticket_update", "ticket_readback",
        "experimental_ticket_batch_update", "experimental_ticket_batch_readback",
    ]
    assert tool_schemas(experimental_batch_updates=True)[:4] == tool_schemas()
    assert update(batch_tools)["result"]["ticket"]["version"] == 2


@pytest.mark.parametrize("changed", [
    {"tickets": []}, {"tickets": ()}, {"tickets": [None]},
    {"tickets": [{"ticket_id": "shared"}]},
    {"tickets": [{"ticket_id": "shared", "expected_version": True}]},
    {"tickets": [{"ticket_id": "shared", "expected_version": 0}]},
    {"tickets": [{"ticket_id": "shared", "expected_version": 2**63 - 1}]},
    {"tickets": [{"ticket_id": "../shared", "expected_version": 1}]},
    {"tickets": [{"ticket_id": "shared", "expected_version": 1, "tenant_id": "beta"}]},
    {"tickets": [{"ticket_id": "shared", "expected_version": 1}] * 2},
    {"tickets": [{"ticket_id": f"t-{index}", "expected_version": 1} for index in range(26)]},
    {"patch": {}}, {"patch": {"version": 2}}, {"patch": {"customer_id": "other"}},
    {"patch": {"priority": "unknown"}}, {"request_id": "../request"},
])
def test_batch_boundary_rejects_invalid_sets_without_writes(batch_tools, changed):
    assert error_code(batch_update(batch_tools, **changed)) == "invalid_arguments"
    assert call(
        batch_tools, "business_query",
        sql="SELECT ticket_id, priority, version FROM tickets ORDER BY ticket_id", parameters=[],
    )["result"]["rows"] == [["alpha-only", "normal", 1], ["shared", "normal", 1]]
    assert batch_update(batch_tools)["ok"]


def test_batch_retries_return_original_receipt_after_reopen_and_later_edits(database, batch_tools):
    original = batch_update(batch_tools, patch={"priority": "urgent", "status": "in_progress"})
    reopened = TicketTools(
        database, tenant_id="alpha", permissions=PERMISSIONS, experimental_batch_updates=True,
    )
    assert batch_update(reopened, tickets=[
        {"expected_version": 1, "ticket_id": "alpha-only"},
        {"expected_version": 1, "ticket_id": "shared"},
    ], patch={"status": "in_progress", "priority": "urgent"}) == original
    assert update(reopened, ticket_id="alpha-only", request_id="later-edit", expected_version=2)["ok"]
    assert batch_update(reopened, patch={"priority": "urgent", "status": "in_progress"}) == original
    readback = call(
        reopened, "experimental_ticket_batch_readback",
        ticket_ids=["shared", "alpha-only"], request_id="batch-1",
    )["result"]
    assert readback["committed_tickets"] == original["result"]["tickets"]
    assert [row["version"] for row in readback["tickets"]] == [3, 2]
    assert readback["changed_ticket_ids"] == ["alpha-only"]
    assert readback["matches_committed_version"] is False


@pytest.mark.parametrize("changed", [
    {"patch": {"priority": "high"}},
    {"tickets": [{"ticket_id": "shared", "expected_version": 1}]},
    {"tickets": [{"ticket_id": "shared", "expected_version": 2},
                 {"ticket_id": "alpha-only", "expected_version": 1}]},
])
def test_batch_request_identity_rejects_changed_payloads(batch_tools, changed):
    original = batch_update(batch_tools)
    assert error_code(batch_update(batch_tools, **changed)) == "idempotency_conflict"
    assert batch_update(batch_tools) == original


@pytest.mark.parametrize("batch_first", [False, True])
def test_request_ids_cannot_cross_single_and_batch_operations(batch_tools, batch_first):
    if batch_first:
        assert batch_update(batch_tools)["ok"]
        assert error_code(update(batch_tools, request_id="batch-1")) == "idempotency_conflict"
        assert error_code(call(
            batch_tools, "ticket_readback", ticket_id="shared", request_id="batch-1",
        )) == "not_found"
    else:
        assert update(batch_tools, request_id="batch-1")["ok"]
        assert error_code(batch_update(batch_tools)) == "idempotency_conflict"
        assert error_code(call(
            batch_tools, "experimental_ticket_batch_readback",
            ticket_ids=["shared", "alpha-only"], request_id="batch-1",
        )) == "not_found"


@pytest.mark.parametrize("ticket_ids", [[], ["shared"], ["shared", "shared"],
                                        ["shared", "alpha-only", "beta-only"]])
def test_batch_readback_rejects_incomplete_extra_or_duplicate_members(batch_tools, ticket_ids):
    assert batch_update(batch_tools)["ok"]
    assert error_code(call(
        batch_tools, "experimental_ticket_batch_readback", ticket_ids=ticket_ids, request_id="batch-1",
    )) == "invalid_arguments"


def test_batch_checks_every_member_version_before_writing(batch_tools):
    assert update(batch_tools, request_id="edit-a")["ok"]
    assert update(batch_tools, ticket_id="alpha-only", request_id="edit-b")["ok"]
    response = batch_update(batch_tools)
    assert error_code(response) == "version_conflict"
    assert response["error"]["details"]["conflicts"] == [
        {"ticket_id": "alpha-only", "expected_version": 1, "current_version": 2},
        {"ticket_id": "shared", "expected_version": 1, "current_version": 2},
    ]
    assert call(
        batch_tools, "business_query",
        sql="SELECT priority, version FROM tickets ORDER BY ticket_id", parameters=[],
    )["result"]["rows"] == [["normal", 2], ["normal", 2]]


def test_batch_real_sqlite_lock_allows_same_request_retry(database, batch_tools):
    with sqlite3.connect(database, isolation_level=None) as blocker:
        blocker.execute("BEGIN IMMEDIATE")
        failed = batch_update(batch_tools)
        assert failed["error"]["code"] == "temporary_failure"
        assert failed["error"]["retryable"] is True
        blocker.rollback()
    committed = batch_update(batch_tools)
    assert committed["ok"]
    assert batch_update(batch_tools) == committed
    assert call(
        batch_tools, "business_query", sql="SELECT version FROM tickets ORDER BY ticket_id", parameters=[],
    )["result"]["rows"] == [[2], [2]]


@pytest.mark.parametrize("fault", ["member_abort", "member_ignore", "receipt_abort"])
def test_batch_member_and_receipt_storage_failures_roll_back_all_rows(database, batch_tools, fault):
    if fault == "receipt_abort":
        trigger = (
            "CREATE TRIGGER fail_batch BEFORE INSERT ON write_requests "
            "BEGIN SELECT RAISE(ABORT, 'synthetic receipt fault'); END"
        )
    else:
        action = "RAISE(IGNORE)" if fault == "member_ignore" else "RAISE(ABORT, 'synthetic member fault')"
        trigger = (
            "CREATE TRIGGER fail_batch BEFORE UPDATE ON tickets WHEN NEW.ticket_id = 'shared' "
            f"BEGIN SELECT {action}; END"
        )
    with sqlite3.connect(database) as connection:
        connection.execute(trigger)
    assert error_code(batch_update(batch_tools)) == "storage_error"
    assert call(
        batch_tools, "business_query", sql="SELECT version FROM tickets ORDER BY ticket_id", parameters=[],
    )["result"]["rows"] == [[1], [1]]
    assert error_code(call(
        batch_tools, "experimental_ticket_batch_readback",
        ticket_ids=["shared", "alpha-only"], request_id="batch-1",
    )) == "not_found"
    with sqlite3.connect(database) as connection:
        connection.execute("DROP TRIGGER fail_batch")
    assert batch_update(batch_tools)["ok"]


def test_batch_tenant_scope_and_permissions_apply_to_every_member(database, batch_tools):
    failed = batch_update(batch_tools, tickets=[
        {"ticket_id": "shared", "expected_version": 1},
        {"ticket_id": "beta-only", "expected_version": 1},
    ])
    assert error_code(failed) == "not_found"
    assert call(batch_tools, "ticket_get", ticket_id="shared")["result"]["ticket"]["version"] == 1
    readonly = TicketTools(
        database, tenant_id="alpha", permissions={"ticket:read"}, experimental_batch_updates=True,
    )
    assert error_code(batch_update(readonly)) == "permission_denied"
    writeonly = TicketTools(
        database, tenant_id="alpha", permissions={"ticket:write"}, experimental_batch_updates=True,
    )
    assert batch_update(writeonly)["ok"]
    assert error_code(call(
        writeonly, "experimental_ticket_batch_readback", ticket_ids=["shared", "alpha-only"], request_id="batch-1",
    )) == "permission_denied"
    beta = TicketTools(
        database, tenant_id="beta", permissions=PERMISSIONS, experimental_batch_updates=True,
    )
    assert error_code(call(
        beta, "experimental_ticket_batch_readback", ticket_ids=["shared", "beta-only"], request_id="batch-1",
    )) == "not_found"
    assert batch_update(beta, tickets=[
        {"ticket_id": "shared", "expected_version": 1},
        {"ticket_id": "beta-only", "expected_version": 1},
    ])["ok"]
    assert call(beta, "ticket_get", ticket_id="shared")["result"]["ticket"]["version"] == 2
    assert call(batch_tools, "ticket_get", ticket_id="shared")["result"]["ticket"]["version"] == 2
    assert error_code(call(
        batch_tools, "experimental_ticket_batch_update", tenant_id="beta",
        tickets=[{"ticket_id": "shared", "expected_version": 2}], patch={"status": "resolved"}, request_id="forged",
    )) == "invalid_arguments"


def test_oversized_complete_readback_is_rejected_before_any_batch_commit(tmp_path):
    data = synthetic_data()
    for row in data["tickets"]:
        if row["tenant_id"] == "alpha":
            row.update(subject="💡" * 200, description="💡" * 4000)
    database = tmp_path / "large-public-rows.sqlite"
    initialize_database(database, synthetic_data=data)
    tools = TicketTools(
        database, tenant_id="alpha", permissions=PERMISSIONS, experimental_batch_updates=True,
    )
    assert error_code(batch_update(tools)) == "query_limit_exceeded"
    assert call(
        tools, "business_query", sql="SELECT priority, version FROM tickets ORDER BY ticket_id", parameters=[],
    )["result"]["rows"] == [["normal", 1], ["normal", 1]]
    assert error_code(call(
        tools, "experimental_ticket_batch_readback", ticket_ids=["shared", "alpha-only"], request_id="batch-1",
    )) == "not_found"


@pytest.mark.parametrize("same_request", [True, False])
def test_concurrent_batches_serialize_complete_sets_and_idempotent_retries(database, same_request):
    tools = TicketTools(
        database, tenant_id="alpha", permissions=PERMISSIONS,
        busy_timeout_ms=5000, experimental_batch_updates=True,
    )
    barrier = Barrier(2)

    def invoke(index):
        barrier.wait(timeout=5)
        return batch_update(tools, request_id="r" if same_request else f"r-{index}")

    with ThreadPoolExecutor(max_workers=2) as pool:
        replies = list(pool.map(invoke, range(2)))
    if same_request:
        assert replies[0] == replies[1]
        assert replies[0]["ok"]
    else:
        assert sum(reply["ok"] for reply in replies) == 1
        assert [reply["error"]["code"] for reply in replies if not reply["ok"]] == ["version_conflict"]
    assert call(
        tools, "business_query", sql="SELECT version FROM tickets ORDER BY ticket_id", parameters=[],
    )["result"]["rows"] == [[2], [2]]
