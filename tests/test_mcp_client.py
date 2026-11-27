"""Real ticket CLI/stdio regressions and bounded, trusted transport fixtures."""

import copy
import json
import os
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from datetime import date, datetime
from importlib.metadata import version
from pathlib import Path
from textwrap import dedent

import pytest

from wll import mcp_client
from wll.document_retrieval import SYNTHETIC_PRODUCT_DOCUMENTS, BM25Index
from wll.mcp_client import MCPClientError, MCPTransportError, TicketMCPClient
from wll.ticket_tools import initialize_database
from wll.ticket_tools import tool_schemas as business_tool_schemas

WORKSPACE = Path(__file__).resolve().parents[1]
AS_OF = date(2026, 11, 22)
PERMISSIONS = {"ticket:read", "ticket:write", "business:read"}


@pytest.fixture
def sdk():
    pytest.importorskip("mcp", reason="optional official mcp==2.3.0 is required")
    if version("mcp") != "2.3.0":
        pytest.skip("the stdio bridge is pinned to official mcp==2.3.0")


@pytest.fixture
def database(tmp_path):
    data = {
        "data_kind": "synthetic",
        "customers": [
            {"tenant_id": tenant, "customer_id": "customer", "name": f"Synthetic {tenant}"}
            for tenant in ("alpha", "beta")
        ],
        "tickets": [
            {
                "tenant_id": tenant, "ticket_id": ticket_id, "customer_id": "customer",
                "subject": f"Synthetic {tenant}", "description": "Synthetic support record",
                "status": "open", "priority": "normal",
            }
            for tenant, ticket_id in (
                ("alpha", "shared"), ("beta", "shared"), ("beta", "beta-only"),
            )
        ],
    }
    source = tmp_path / "synthetic.json"
    source.write_text(json.dumps(data), encoding="utf-8")
    destination = tmp_path / "tickets.sqlite"
    subprocess.run(
        [
            sys.executable, "-m", "wll.cli", "ticket-init",
            "--database", str(destination), "--synthetic-data-file", str(source),
        ],
        cwd=WORKSPACE, capture_output=True, check=True, timeout=10,
    )
    return destination


@pytest.fixture
def batch_database(tmp_path):
    destination = tmp_path / "batch-tickets.sqlite"
    initialize_database(destination, synthetic_data={
        "data_kind": "synthetic",
        "customers": [{"tenant_id": tenant, "customer_id": "c", "name": f"Synthetic {tenant}"}
                      for tenant in ("alpha", "beta")],
        "tickets": [
            {"tenant_id": tenant, "ticket_id": ticket_id, "customer_id": "c",
             "subject": "Public selected ticket", "description": "Authored stdio business fixture",
             "status": "open", "priority": "normal"}
            for tenant, ticket_id in (("alpha", "selected-a"), ("alpha", "selected-b"),
                                      ("alpha", "unselected"), ("beta", "beta-only"))
        ],
    })
    return destination


def test_real_batch_client_opt_in_updates_and_reads_the_complete_selection(sdk, batch_database):
    arguments = {
        "tickets": [{"ticket_id": ticket_id, "expected_version": 1}
                    for ticket_id in ("selected-b", "selected-a")],
        "patch": {"priority": "urgent"}, "request_id": "batch-stdio",
    }
    with connect(batch_database, experimental_batch_updates=True) as client:
        listed = client.list_tools()
        assert listed[:6] == business_tool_schemas(experimental_batch_updates=True)
        assert listed == mcp_client.tool_schemas(experimental_batch_updates=True)
        assert [definition["name"] for definition in listed] == [
            "ticket_get", "business_query", "ticket_update", "ticket_readback",
            "experimental_ticket_batch_update", "experimental_ticket_batch_readback", "document_search",
        ]
        committed = client.call_tool("experimental_ticket_batch_update", arguments)
        assert committed["ok"]
        assert committed["result"]["row_count"] == 2
        assert client.call_tool("experimental_ticket_batch_update", arguments) == committed
        readback = client.call_tool("experimental_ticket_batch_readback", {
            "ticket_ids": ["selected-a", "selected-b"], "request_id": "batch-stdio",
        })["result"]
        assert [(row["ticket_id"], row["priority"], row["version"]) for row in readback["tickets"]] == [
            ("selected-a", "urgent", 2), ("selected-b", "urgent", 2),
        ]
        assert readback["committed_tickets"] == committed["result"]["tickets"]
        assert readback["matches_committed_version"] is True
        assert client.call_tool("ticket_get", {"ticket_id": "unselected"})["result"]["ticket"]["version"] == 1
    assert_reaped(client)
    assert client.cost_summary["dispatch_requests"] == 4
    assert client.cost_summary["write_attempts"] == 4
    assert client.cost_summary["readback_rows"] == 2


@pytest.mark.parametrize("tool_name", ["experimental_ticket_batch_update", "experimental_ticket_batch_readback"])
def test_incomplete_batch_receipt_is_transport_failure_not_success(sdk, batch_database, monkeypatch, tool_name):
    arguments = {
        "tickets": [{"ticket_id": ticket_id, "expected_version": 1}
                    for ticket_id in ("selected-a", "selected-b")],
        "patch": {"priority": "urgent"}, "request_id": "incomplete-receipt",
    }
    decode = mcp_client._decode_json

    def omit_member(text):
        value = decode(text)
        if type(value) is dict and value.get("jsonrpc") == "2.0":
            result = value.get("result", {})
            body = result.get("structuredContent", {})
            receipt = body.get("result", {})
            if receipt.get("request_id") == "incomplete-receipt":
                receipt["tickets"] = receipt["tickets"][:1]
                if "committed_tickets" in receipt:
                    receipt["committed_tickets"] = receipt["committed_tickets"][:1]
                receipt["row_count"] = 1
                result["content"][0]["text"] = json.dumps(body)
        return value

    with connect(batch_database, experimental_batch_updates=True) as client:
        if tool_name == "experimental_ticket_batch_readback":
            assert client.call_tool("experimental_ticket_batch_update", arguments)["ok"]
        with monkeypatch.context() as fault:
            fault.setattr(mcp_client, "_decode_json", omit_member)
            received = arguments if tool_name == "experimental_ticket_batch_update" else {
                "ticket_ids": ["selected-a", "selected-b"], "request_id": "incomplete-receipt",
            }
            with pytest.raises(MCPTransportError) as failed:
                client.call_tool(tool_name, received)
    assert_reaped(client)
    assert failed.value.outcome_unknown is True
    assert client.cost_summary["transport_errors"] == 1
    with connect(batch_database, experimental_batch_updates=True) as retry:
        original = retry.call_tool("experimental_ticket_batch_update", arguments)
        assert original["result"]["row_count"] == 2
        assert [row["version"] for row in original["result"]["tickets"]] == [2, 2]
        assert retry.call_tool("experimental_ticket_batch_readback", {
            "ticket_ids": ["selected-a", "selected-b"], "request_id": "incomplete-receipt",
        })["result"]["matches_committed_version"] is True


@pytest.fixture
def documents_file(tmp_path):
    """Public synthetic references, independent of evaluation labels or frozen data."""
    document = {
        "doc_id": "public-client-reference", "source": "synthetic://mcp-client/reference",
        "version": "fixture-001", "text": "Synthetic reference explains public ticket updates.",
        "content_kind": "synthetic_product_documentation",
        "applies_when": {"product": "ticketdesk", "api_version": "v1"},
        "valid_from": "2026-01-01", "expires_at": None,
    }
    source = tmp_path / "product references.json"
    source.write_text(json.dumps({
        "schema_version": 1, "corpus_id": "synthetic-mcp-client-regression",
        "documents": [document, {
            **document, "doc_id": "other-product-reference",
            "applies_when": {"product": "other", "api_version": "v1"},
        }],
    }), encoding="utf-8")
    return source


def connect(database, **configuration):
    return TicketMCPClient(
        database, tenant_id="alpha", permissions=PERMISSIONS, as_of=AS_OF, **configuration,
    )


def assert_reaped(client):
    assert client.closed
    assert client.cost_summary["cleanup_verified"] is True
    assert client.cost_summary["worker_exit_code"] is not None
    with pytest.raises(ProcessLookupError):
        os.killpg(client.process_id, 0)


def test_real_stdio_all_five_tools_version_conflicts_idempotency_and_readback(sdk, database):
    baseline_threads = {thread.ident for thread in threading.enumerate()}
    with connect(database) as client:
        pid = client.process_id
        assert os.getpgid(pid) == pid
        listed = client.list_tools()
        assert listed[:4] == business_tool_schemas()
        assert [tool["name"] for tool in listed] == [
            "ticket_get", "business_query", "ticket_update", "ticket_readback", "document_search",
        ]
        assert listed == mcp_client.tool_schemas()
        fetched = json.loads(client.execute({
            "name": "ticket_get", "arguments": {"ticket_id": "shared"},
        }))
        assert fetched["result"]["ticket"]["subject"] == "Synthetic alpha"
        assert fetched["result"]["ticket"]["version"] == 1
        queried = client.call_tool("business_query", {
            "sql": "SELECT subject FROM tickets WHERE ticket_id = ? ORDER BY subject",
            "parameters": ["shared"],
        })
        assert queried["result"]["rows"] == [["Synthetic alpha"]]
        arguments = {
            "ticket_id": "shared", "request_id": "stdio-request", "expected_version": 1,
            "patch": {"status": "in_progress", "assignee": "synthetic-agent"},
        }
        updated = client.call_tool("ticket_update", arguments)
        assert updated["result"]["request_id"] == arguments["request_id"]
        assert updated["result"]["ticket"]["version"] == 2
        assert client.call_tool("ticket_update", arguments) == updated
        conflict = client.call_tool("ticket_update", {**arguments, "request_id": "stale"})
        assert conflict["ok"] is False
        assert conflict["error"] == {
            "code": "version_conflict",
            "message": "The ticket version changed. Read it before a new update.",
            "retryable": False, "details": {"current_version": 2},
        }
        changed_retry = client.call_tool("ticket_update", {
            **arguments, "patch": {"status": "resolved"},
        })
        assert changed_retry["error"]["code"] == "idempotency_conflict"
        readback = client.call_tool("ticket_readback", {
            "ticket_id": "shared", "request_id": "stdio-request",
        })
        assert readback["result"]["matches_committed_version"] is True
        assert readback["result"]["committed_ticket"] == updated["result"]["ticket"]
        subsequent = client.call_tool("ticket_update", {
            **arguments, "request_id": "next-request", "expected_version": 2,
            "patch": {"status": "resolved"},
        })
        assert subsequent["result"]["ticket"]["version"] == 3
        stale_readback = client.call_tool("ticket_readback", {
            "ticket_id": "shared", "request_id": "stdio-request",
        })["result"]
        assert stale_readback["matches_committed_version"] is False
        assert stale_readback["committed_ticket"]["version"] == 2
        assert stale_readback["ticket"]["version"] == 3
        query = "工单写入权限"
        retrieved = client.call_tool("document_search", {"query": query})["result"]
        expected = BM25Index(SYNTHETIC_PRODUCT_DOCUMENTS).search(
            query, context={"product": "ticketdesk", "api_version": "v1"}, as_of=AS_OF,
        )
        assert retrieved["hits"][0]["doc_id"] == "ticketdesk-permissions"
        assert retrieved["hits"][0]["source"] == expected.hits[0].source
        assert retrieved["hits"][0]["version"] == expected.hits[0].version
        assert retrieved["context"] == expected.context
        assert retrieved["index_sha256"] == expected.index_sha256
        assert retrieved["token_count"] == expected.token_count
        assert retrieved["character_count"] == expected.character_count
        assert client.call_tool("document_search", {"query": "unmentionedterm"})["result"]["hits"] == []
        metadata = client.public_metadata
        metadata["tools"].clear()
        metadata["permissions"].clear()
        listed[0]["inputSchema"].clear()
        assert len(client.public_metadata["tools"]) == len(client.list_tools()) == 5
        assert client.public_metadata["permissions"] == sorted(PERMISSIONS)

    assert_reaped(client)
    client.close()
    costs = client.cost_summary
    assert costs["actions_received"] == costs["dispatch_requests"] == costs["dispatch_responses"] == 11
    assert costs["rpc_requests"] == 13
    assert costs["tool_errors"] == 2
    assert costs["transport_errors"] == 0
    assert costs["outcome_unknown"] is False
    assert costs["request_bytes"] > 0
    assert costs["response_bytes"] > 0
    assert costs["setup_seconds"] > 0
    assert costs["dispatch_seconds"] > 0
    assert costs["cleanup_seconds"] > 0
    assert all(
        thread.ident in baseline_threads or thread.name != "wll-ticket-mcp"
        for thread in threading.enumerate()
    )


def test_real_retryable_database_error_preserves_request_payload_and_id(sdk, database):
    arguments = {
        "ticket_id": "shared", "request_id": "same-retry", "expected_version": 1,
        "patch": {"priority": "high"},
    }
    snapshot = copy.deepcopy(arguments)
    with connect(database) as client:
        blocker = sqlite3.connect(database, isolation_level=None)
        try:
            blocker.execute("BEGIN IMMEDIATE")
            failed = client.call_tool("ticket_update", arguments)
            assert failed["ok"] is False
            assert failed["error"]["code"] == "temporary_failure"
            assert failed["error"]["retryable"] is True
        finally:
            blocker.rollback()
            blocker.close()
        assert arguments == snapshot
        committed = client.call_tool("ticket_update", arguments)
        assert committed["result"]["request_id"] == "same-retry"
        assert committed["result"]["ticket"]["version"] == 2
        assert client.call_tool("ticket_update", arguments) == committed
    assert_reaped(client)
    assert client.cost_summary["dispatch_requests"] == 3
    assert client.cost_summary["tool_errors"] == 1
    assert client.cost_summary["transport_errors"] == 0


def test_lost_real_update_reply_is_infrastructure_and_retry_reconciles(sdk, database, monkeypatch):
    original_decode = mcp_client._decode_json
    arguments = {
        "ticket_id": "shared", "request_id": "lost-reply", "expected_version": 1,
        "patch": {"status": "resolved"},
    }

    def lose_committed_reply(text):
        value = original_decode(text)
        if (
            type(value) is dict and value.get("jsonrpc") == "2.0"
            and value.get("result", {}).get("structuredContent", {}).get("result", {}).get(
                "request_id",
            ) == "lost-reply"
        ):
            raise ValueError("Trusted test drops an actual committed stdio reply.")
        return value

    with monkeypatch.context() as patch:
        patch.setattr(mcp_client, "_decode_json", lose_committed_reply)
        client = connect(database, cleanup_seconds=0.5)
        with pytest.raises(MCPTransportError) as failed:
            client.call_tool("ticket_update", arguments)
    error = failed.value
    assert error.request_id == "lost-reply"
    assert error.outcome_unknown is True
    assert error.to_dict()["ok"] is False
    assert error.to_dict()["error"]["code"] == "transport_error"
    assert error.to_dict()["error"]["details"]["kind"] == "infrastructure"
    assert_reaped(client)
    assert client.cost_summary["dispatch_requests"] == 1
    assert client.cost_summary["dispatch_responses"] == client.cost_summary["tool_errors"] == 0
    assert client.cost_summary["transport_errors"] == 1
    assert client.cost_summary["outcome_unknown"] is True
    assert error.cost_summary["dispatch_seconds"] > 0
    assert error.cost_summary["cleanup_seconds"] > 0
    with connect(database) as retry:
        committed = retry.call_tool("ticket_update", arguments)
        assert committed["result"]["ticket"]["version"] == 2
        readback = retry.call_tool("ticket_readback", {
            "ticket_id": "shared", "request_id": "lost-reply",
        })["result"]
        assert readback["request_id"] == "lost-reply"
        assert readback["matches_committed_version"] is True
    assert_reaped(retry)


def test_real_permissions_and_tenant_are_bound_once(sdk, database):
    permissions = {"ticket:read"}
    with TicketMCPClient(
        database, tenant_id="alpha", permissions=permissions, as_of=AS_OF,
    ) as client:
        permissions.update(PERMISSIONS)
        assert client.call_tool("ticket_get", {"ticket_id": "shared"})["result"]["ticket"][
            "subject"
        ] == "Synthetic alpha"
        assert client.call_tool("ticket_get", {"ticket_id": "beta-only"})["error"]["code"] == (
            "not_found"
        )
        denied = client.call_tool("ticket_update", {
            "ticket_id": "shared", "request_id": "denied", "expected_version": 1,
            "patch": {"status": "resolved"},
        })
        assert denied["error"]["code"] == "permission_denied"
        assert client.call_tool("business_query", {
            "sql": "SELECT ticket_id FROM tickets", "parameters": [],
        })["error"]["code"] == "permission_denied"
        for name, arguments in (
            ("ticket_get", {"ticket_id": "shared", "tenant_id": "beta"}),
            ("document_search", {"query": "分页", "context": {"product": "other"}}),
            ("document_search", {"query": "分页", "as_of": "2025-01-01"}),
            ("ticket_get", {"ticket_id": "shared", "permissions": sorted(PERMISSIONS)}),
        ):
            assert client.call_tool(name, arguments)["error"]["code"] == "invalid_arguments"
    assert_reaped(client)


@pytest.mark.parametrize("action", [
    b"\xff",
    '{"name":"ticket_get","name":"document_search","arguments":{"ticket_id":"shared"}}',
    '{"name":"business_query","arguments":{"sql":"SELECT ?","parameters":[NaN]}}',
    '{"name":"business_query","arguments":{"sql":"SELECT ?","parameters":[1e999]}}',
    {"name": "ticket_get", "arguments": {"ticket_id": "\ud800"}},
    {"name": "ticket_get", "arguments": {"ticket_id": {"shared"}}},
    {"name": "document_search", "arguments": {"query": "x" * 4097}},
    {"name": "document_search", "arguments": {"query": " "}},
    {"name": "ticket_update", "arguments": {
        "ticket_id": "shared", "request_id": "invalid", "expected_version": True,
        "patch": {"status": "resolved"},
    }},
    {"name": "unknown", "arguments": {}},
    {"name": "finish", "arguments": {}},
    {"name": "ticket_get", "arguments": {}, "command": "arbitrary"},
    {"name": "ticket_get", "arguments": None},
    {"name": "ticket_get", "arguments": {"nested": [[[[[[[[[0]]]]]]]]]}},
    "x" * (mcp_client.MAX_ACTION_BYTES + 1),
    "界" * (mcp_client.MAX_ACTION_BYTES // 3 + 1),
])
def test_invalid_actions_are_structured_and_never_dispatched(sdk, database, action):
    with connect(database) as client:
        result = client.dispatch(action)
        assert result == {
            "ok": False, "error": {
                "code": "invalid_arguments", "message": "Invalid ticket MCP action.",
                "retryable": False, "details": {},
            },
        }
        assert client.cost_summary["rpc_requests"] == 2
        assert client.cost_summary["dispatch_requests"] == 0
        assert client.cost_summary["actions_rejected_locally"] == 1
    assert_reaped(client)


def test_call_budget_counts_invalid_attempts_and_closes(sdk, database):
    with connect(database, max_calls=2) as client:
        assert client.dispatch("invalid")["ok"] is False
        assert client.call_tool("ticket_get", {"ticket_id": "shared"})["ok"] is True
        with pytest.raises(MCPClientError) as error:
            client.call_tool("ticket_get", {"ticket_id": "shared"})
        assert error.value.code == "request_budget_exceeded"
    assert_reaped(client)
    assert client.cost_summary["actions_received"] == 3
    assert client.cost_summary["dispatch_requests"] == 1


def test_real_close_on_caller_exception_and_after_process_death(sdk, database):
    with pytest.raises(LookupError, match="caller failure"), connect(database) as client:
        assert client.call_tool("ticket_get", {"ticket_id": "shared"})["ok"]
        raise LookupError("caller failure")
    assert_reaped(client)
    dead = connect(database, cleanup_seconds=0.3)
    os.killpg(dead.process_id, signal.SIGKILL)
    with pytest.raises(MCPTransportError):
        dead.call_tool("ticket_get", {"ticket_id": "shared"})
    assert_reaped(dead)
    assert dead.cost_summary["dispatch_responses"] == 0
    assert dead.cost_summary["tool_errors"] == 0


@pytest.mark.parametrize("changed", [
    {"tenant_id": "alpha\n"}, {"tenant_id": "--command"}, {"tenant_id": 1},
    {"permissions": ["ticket:read"]}, {"permissions": set()},
    {"permissions": {"unknown"}}, {"as_of": "2026-11-22"},
    {"as_of": datetime(2026, 11, 22)}, {"max_calls": True}, {"max_calls": 0},
    {"max_calls": 1001}, {"request_timeout": 0}, {"request_timeout": float("nan")},
    {"wall_seconds": 901}, {"setup_seconds": True}, {"cleanup_seconds": -1},
    {"retrieval_method": "unsupported"}, {"retrieval_method": None},
    {"retrieval_method": "dense"}, {"retrieval_method": "hybrid"},
    {"min_query_score": 0.0}, {"minimum_dense_score": 0.0},
    {"retrieval_method": "dense", "vector_cache": "unused.json", "min_query_score": 0.032},
    {"retrieval_method": "dense", "vector_cache": "unused.json", "minimum_dense_score": 0.9},
    {"retrieval_method": "hybrid", "min_query_score": float("nan")},
    {"retrieval_method": "hybrid", "min_query_score": float("inf")},
    {"retrieval_method": "hybrid", "min_query_score": True},
    {"retrieval_method": "hybrid", "minimum_dense_score": float("nan")},
    {"retrieval_method": "hybrid", "minimum_dense_score": float("inf")},
    {"retrieval_method": "hybrid", "minimum_dense_score": True},
    {"retrieval_method": "hybrid", "minimum_dense_score": -1.1},
    {"retrieval_method": "hybrid", "minimum_dense_score": 1.1},
])
def test_trusted_configuration_is_validated_before_connecting(database, changed):
    configuration = {"tenant_id": "alpha", "permissions": PERMISSIONS, "as_of": AS_OF, **changed}
    with pytest.raises(ValueError):
        TicketMCPClient(database, **configuration)


def test_no_external_executable_environment_or_context_overrides(database):
    for field, value in (
        ("command", "arbitrary"), ("argv", ["arbitrary"]), ("cwd", "/tmp"),
        ("env", {"PYTHONPATH": "/tmp"}), ("context", {"product": "other"}),
    ):
        with pytest.raises(TypeError):
            connect(database, **{field: value})
    argv = mcp_client._server_argv(database, "alpha", tuple(sorted(PERMISSIONS)), AS_OF)
    assert argv == (
        sys.executable, "-E", "-s", "-B", "-u", "-m", "wll.cli", "ticket-mcp",
        "--database", str(database), "--tenant", "alpha",
        "--permissions", *sorted(PERMISSIONS), "--as-of", AS_OF.isoformat(),
    )


@pytest.mark.parametrize("installed", ["2.2.0", "2.3.1"])
def test_wrong_sdk_version_fails_before_starting_a_process(database, monkeypatch, installed):
    monkeypatch.setattr(mcp_client, "version", lambda package: installed)
    with pytest.raises(RuntimeError, match=r"mcp==2\.3\.0"):
        connect(database)


@pytest.mark.parametrize("python_flags", [(), ("-S",)])
def test_stdlib_import_and_dependency_message_without_optional_packages(tmp_path, python_flags):
    database = tmp_path / "unused.sqlite"
    database.touch()
    program = dedent(f"""
        import importlib.abc
        import sys
        from datetime import date

        blocked = {{"mcp", "anyio", "jsonschema", "pydantic", "torch", "sentence_transformers", "transformers"}}
        server_modules = {{
            "wll.ticket_mcp", "wll.ticket_tools", "wll.ticket_workflow", "wll.vector_retrieval",
        }}

        class BlockOptional(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in blocked or fullname in server_modules:
                    raise ModuleNotFoundError("optional or server module blocked")

        sys.meta_path.insert(0, BlockOptional())
        from wll.mcp_client import TicketMCPClient, main, tool_schemas
        assert len(tool_schemas()) == 5
        for entry in ("module", "project"):
            if entry == "project":
                from wll.cli import main as project_main
                sys.argv = ["wll", "ticket-mcp-client", "--help"]
            try:
                main(["--help"]) if entry == "module" else project_main()
            except SystemExit as error:
                assert error.code == 0
            else:
                raise AssertionError("Help must exit without optional dependencies")
        assert not any(name.split(".")[0] in blocked for name in sys.modules)
        try:
            TicketMCPClient(
                {str(database)!r}, tenant_id="alpha", permissions={{"ticket:read"}},
                as_of=date(2026, 11, 22),
            )
        except RuntimeError as error:
            assert "mcp==2.3.0" in str(error)
        else:
            raise AssertionError("The transport needs the optional dependency")
        assert not any(name.split(".")[0] in blocked for name in sys.modules)
        assert not server_modules.intersection(sys.modules)
    """)
    subprocess.run(
        [sys.executable, *python_flags, "-c", program],
        cwd=WORKSPACE, capture_output=True, check=True, timeout=10,
    )


@pytest.fixture
def fake_stdio(tmp_path, monkeypatch):
    """A trusted real subprocess exercises broken peers, independently of the ticket server."""
    source = tmp_path / "stdio-fixture.py"
    marker = tmp_path / "child.pid"
    source.write_text(dedent(f"""
        import copy
        import json
        import os
        import signal
        import subprocess
        import sys
        import time

        sys.path.insert(0, {str(WORKSPACE)!r})
        from wll.mcp_client import tool_schemas

        mode = sys.argv[1]
        child = None
        if mode == "dead":
            raise SystemExit(0)
        if mode == "group":
            child = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(120)"],
                stdin=subprocess.DEVNULL,
            )
            with open({str(marker)!r}, "w") as output:
                output.write(str(child.pid))
            def reap_group(signum, frame):
                child.wait(timeout=1)
                raise SystemExit(0)
            signal.signal(signal.SIGTERM, reap_group)
        if mode == "kill":
            signal.signal(signal.SIGTERM, signal.SIG_IGN)

        def reply(request, result):
            identifier = request["id"] + 1 if mode == "wrong_id" else request["id"]
            print(json.dumps({{"jsonrpc": "2.0", "id": identifier, "result": result}}), flush=True)

        for line in sys.stdin:
            request = json.loads(line)
            if "id" not in request:
                continue
            method = request["method"]
            if mode == "hang":
                time.sleep(120)
            if mode == "malformed":
                print("invalid-json", flush=True)
                continue
            if mode == "invalid_utf8":
                sys.stdout.buffer.write(b"\\xff\\n")
                sys.stdout.buffer.flush()
                continue
            if mode == "oversized":
                sys.stdout.buffer.write(b"x" * 262145)
                sys.stdout.buffer.flush()
                continue
            if mode == "duplicate_key":
                print('{{"jsonrpc":"2.0","id":0,"id":1,"result":{{}}}}', flush=True)
                continue
            if method == "initialize":
                result = {{
                    "protocolVersion": "2025-11-25",
                    "serverInfo": {{"name": "workflow-ticket-agent", "version": "0.1.0"}},
                    "capabilities": {{"tools": {{"listChanged": False}}}},
                }}
                if mode == "protocol":
                    result["protocolVersion"] = "2025-06-18"
                if mode == "identity":
                    result["serverInfo"]["name"] = "other-server"
                if mode == "capabilities":
                    result["capabilities"]["tools"]["listChanged"] = True
                if mode == "coerced_handshake":
                    result["capabilities"]["tools"]["listChanged"] = "false"
                reply(request, result)
                continue
            if method == "tools/list":
                tools = copy.deepcopy(tool_schemas())
                if mode == "input_schema":
                    tools[0]["inputSchema"]["additionalProperties"] = True
                if mode == "output_schema":
                    tools[0]["outputSchema"] = {{"type": "object"}}
                if mode == "annotations":
                    tools[2]["annotations"]["idempotentHint"] = False
                if mode == "description":
                    tools[0]["description"] = "changed"
                if mode == "extra_tool":
                    tools.append({{**tools[0], "name": "extra"}})
                if mode == "duplicate_tool":
                    tools.append(tools[0])
                result = {{"tools": tools}}
                if mode == "pagination":
                    result["nextCursor"] = "another-page"
                reply(request, result)
                continue
            if mode == "hang_call":
                time.sleep(120)
            if mode == "rpc_error":
                print(json.dumps({{
                    "jsonrpc": "2.0", "id": request["id"],
                    "error": {{"code": -32603, "message": "private fake diagnostic"}},
                }}), flush=True)
                continue
            body = {{"ok": True, "result": {{"ticket": {{"ticket_id": "shared"}}}}}}
            result = {{
                "content": [{{"type": "text", "text": json.dumps(body)}}],
                "structuredContent": body, "isError": False,
            }}
            if mode == "missing_structured":
                del result["structuredContent"]
            if mode == "mismatched_text":
                result["content"][0]["text"] = '{{"ok":true,"result":{{"different":true}}}}'
            if mode == "error_flag":
                result["isError"] = True
            if mode == "coerced_error_flag":
                result["isError"] = "false"
            if mode == "malformed_error":
                result["structuredContent"] = {{
                    "ok": False, "error": {{"code": "storage_error", "retryable": False}},
                }}
                result["isError"] = True
            if mode == "nonfinite":
                result["structuredContent"]["result"]["value"] = float("inf")
            if mode == "surrogate":
                result["structuredContent"]["result"]["value"] = "\\ud800"
            if mode == "request_id":
                result["structuredContent"]["result"]["request_id"] = "different-request"
                result["content"][0]["text"] = json.dumps(result["structuredContent"])
            reply(request, result)
        if mode in {{"group", "kill"}}:
            time.sleep(120)
    """), encoding="utf-8")

    def configure(mode):
        monkeypatch.setattr(
            mcp_client, "_server_argv",
            lambda *arguments, **configuration: (sys.executable, "-B", "-u", str(source), mode),
        )
        return marker

    return configure


@pytest.mark.parametrize("mode", [
    "dead", "hang", "malformed", "invalid_utf8", "oversized", "duplicate_key", "wrong_id",
    "protocol", "identity", "capabilities", "input_schema", "output_schema", "annotations",
    "description", "extra_tool", "duplicate_tool", "pagination", "coerced_handshake",
])
def test_malformed_dead_or_unsupported_stdio_initialization_is_bounded(
    sdk, database, fake_stdio, mode,
):
    fake_stdio(mode)
    started = time.monotonic()
    with pytest.raises(MCPTransportError) as failed:
        with connect(database, setup_seconds=1, request_timeout=0.3, cleanup_seconds=0.3):
            pass
    assert time.monotonic() - started < 2.5
    error = failed.value
    assert error.phase == "initialize"
    assert error.outcome_unknown is False
    assert error.cost_summary["worker_exit_code"] is not None
    assert error.cost_summary["cleanup_verified"] is True
    assert error.cost_summary["setup_seconds"] > 0
    assert error.cost_summary["dispatch_requests"] == 0
    assert error.cost_summary["response_bytes"] <= mcp_client.MAX_RESPONSE_BYTES + 1
    assert error.to_dict()["error"]["details"]["kind"] == "infrastructure"


@pytest.mark.parametrize("mode", [
    "hang_call", "rpc_error", "missing_structured", "mismatched_text", "error_flag",
    "malformed_error", "nonfinite", "surrogate", "request_id", "coerced_error_flag",
])
def test_malformed_and_hung_call_never_becomes_a_successful_example(
    sdk, database, fake_stdio, mode,
):
    fake_stdio(mode)
    client = connect(database, request_timeout=0.3, cleanup_seconds=0.3)
    name = "ticket_update" if mode == "request_id" else "ticket_get"
    arguments = {"ticket_id": "shared"}
    if name == "ticket_update":
        arguments.update({
            "request_id": "original-request", "expected_version": 1,
            "patch": {"status": "resolved"},
        })
    started = time.monotonic()
    with client, pytest.raises(MCPTransportError) as failed:
        client.call_tool(name, arguments)
    assert time.monotonic() - started < 1.5
    assert_reaped(client)
    assert failed.value.outcome_unknown is True
    assert failed.value.request_id == arguments.get("request_id")
    assert "private fake diagnostic" not in json.dumps(failed.value.to_dict())
    assert client.cost_summary["dispatch_requests"] == 1
    assert client.cost_summary["dispatch_responses"] == client.cost_summary["tool_errors"] == 0
    assert client.cost_summary["transport_errors"] == 1


@pytest.mark.parametrize("mode", ["group", "kill"])
def test_close_reaps_process_group_and_escalates_when_needed(sdk, database, fake_stdio, mode):
    marker = fake_stdio(mode)
    client = connect(database, cleanup_seconds=0.6)
    child_pid = int(marker.read_text()) if mode == "group" else None
    started = time.monotonic()
    client.close()
    assert time.monotonic() - started < 1.5
    assert_reaped(client)
    if child_pid is not None:
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)
    if mode == "kill":
        assert client.cost_summary["worker_exit_code"] == -signal.SIGKILL


def test_wall_budget_stops_the_stdio_group_while_idle(sdk, database, fake_stdio):
    fake_stdio("normal")
    client = connect(database, wall_seconds=0.5, request_timeout=0.3, cleanup_seconds=0.3)
    time.sleep(0.6)
    with pytest.raises(MCPClientError) as failed:
        client.call_tool("ticket_get", {"ticket_id": "shared"})
    assert failed.value.code == "time_budget_exceeded"
    assert_reaped(client)
    assert client.cost_summary["dispatch_requests"] == 0


@pytest.mark.parametrize("operation,expected_code", [
    (["--list-tools"], 0),
    (["--action", '{"name":"ticket_get","arguments":{"ticket_id":"shared"}}'], 0),
    (["--action", '{"name":"ticket_get","arguments":{"ticket_id":"shared","tenant_id":"beta"}}'], 2),
])
def test_standalone_module_cli_uses_the_real_server(sdk, database, operation, expected_code):
    result = subprocess.run(
        [
            sys.executable, "-m", "wll.mcp_client",
            "--database", str(database), "--tenant", "alpha",
            "--permissions", *sorted(PERMISSIONS), "--as-of", AS_OF.isoformat(), *operation,
        ],
        cwd=WORKSPACE, capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == expected_code, result.stderr
    assert len(result.stdout.splitlines()) == 1
    reply = json.loads(result.stdout)
    assert reply["ok"] is (expected_code == 0)
    if operation == ["--list-tools"]:
        assert reply["result"]["tools"] == mcp_client.tool_schemas()
    elif expected_code == 0:
        assert reply["result"]["ticket"]["subject"] == "Synthetic alpha"
    else:
        assert reply["error"]["code"] == "invalid_arguments"


def test_main_is_callable_from_the_main_cli(sdk, database, capsys):
    code = mcp_client.main([
        "--database", str(database), "--tenant", "alpha",
        "--permissions", "ticket:read", "--as-of", AS_OF.isoformat(),
        "--action", '{"name":"ticket_get","arguments":{"ticket_id":"shared"}}',
    ])
    assert code == 0
    assert json.loads(capsys.readouterr().out)["result"]["ticket"]["version"] == 1


@pytest.mark.parametrize("entry", ["module", "project"])
@pytest.mark.parametrize("method", ["bm25", "dense", "hybrid"])
def test_client_cli_forwards_trusted_retrieval_configuration(
    tmp_path, monkeypatch, capsys, entry, method,
):
    captured = {}
    action = {"name": "document_search", "arguments": {"query": "synthetic reference"}}
    documents = str(tmp_path / "product references.json")
    cache = str(tmp_path / "vector cache.json")

    class ConfiguredClient:
        def __init__(self, database, **configuration):
            captured.update(database=database, **configuration)

        def __enter__(self):
            return self

        def __exit__(self, *arguments):
            captured["closed"] = True

        def dispatch(self, received):
            assert json.loads(received) == action
            return {"ok": True, "result": {"hits": []}}

    monkeypatch.setattr(mcp_client, "TicketMCPClient", ConfiguredClient)
    arguments = [
        "--database", "synthetic.sqlite", "--tenant", "alpha",
        "--permissions", "ticket:read", "--as-of", AS_OF.isoformat(),
        "--documents", documents, "--retrieval-method", method, "--vector-cache", cache,
        "--request-timeout", "3", "--setup-seconds", "7", "--action", json.dumps(action),
    ]
    if method == "hybrid":
        arguments.extend(["--min-query-score", "0.032", "--minimum-dense-score", "0.9"])
    if entry == "module":
        code = mcp_client.main(arguments)
    else:
        from wll import cli

        monkeypatch.setattr(sys, "argv", ["wll", "ticket-mcp-client", *arguments])
        code = cli.main()
    assert code == 0
    assert json.loads(capsys.readouterr().out) == {"ok": True, "result": {"hits": []}}
    assert captured == {
        "database": "synthetic.sqlite", "tenant_id": "alpha", "permissions": {"ticket:read"},
        "as_of": AS_OF, "documents": documents, "retrieval_method": method, "vector_cache": cache,
        "min_query_score": 0.032 if method == "hybrid" else None,
        "minimum_dense_score": 0.9 if method == "hybrid" else None,
        "request_timeout": 3.0, "setup_seconds": 7.0, "closed": True,
    }


@pytest.mark.parametrize("entry", ["module", "project"])
@pytest.mark.parametrize("flag,value,message", [
    ("--min-query-score", "nan", "min_query_score must be finite"),
    ("--minimum-dense-score", "inf", "minimum_dense_score must be finite"),
    ("--request-timeout", "nan", "Invalid trusted request_timeout"),
    ("--setup-seconds", "0", "Invalid trusted setup_seconds"),
])
def test_client_cli_rejects_invalid_configuration_before_optional_dependencies(
    tmp_path, monkeypatch, capsys, entry, flag, value, message,
):
    database = tmp_path / "unused.sqlite"
    database.touch()

    def unexpected_dependency():
        raise AssertionError("Invalid retrieval configuration acquired optional resources.")

    monkeypatch.setattr(mcp_client, "_require_mcp_version", unexpected_dependency)
    arguments = [
        "--database", str(database), "--tenant", "alpha", "--permissions", "ticket:read",
        "--as-of", AS_OF.isoformat(), "--retrieval-method", "hybrid",
        "--vector-cache", str(tmp_path / "unused.json"), flag, value, "--list-tools",
    ]
    with pytest.raises(SystemExit) as failed:
        if entry == "module":
            mcp_client.main(arguments)
        else:
            from wll import cli

            monkeypatch.setattr(sys, "argv", ["wll", "ticket-mcp-client", *arguments])
            cli.main()
    assert failed.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert message in captured.err


@pytest.mark.parametrize("field", ["documents", "vector_cache"])
def test_retrieval_paths_reject_directories_before_connecting(database, tmp_path, field):
    with pytest.raises(ValueError):
        connect(database, **{field: tmp_path})


def test_retrieval_argv_keeps_explicit_zero_floors(database, documents_file, tmp_path):
    cache = tmp_path / "vector cache.json"
    argv = mcp_client._server_argv(
        database, "alpha", tuple(sorted(PERMISSIONS)), AS_OF,
        documents=documents_file, retrieval_method="hybrid", vector_cache=cache,
        min_query_score=0.0, minimum_dense_score=0.0,
    )
    for flag, value in (
        ("--documents", str(documents_file)), ("--retrieval-method", "hybrid"),
        ("--vector-cache", str(cache)), ("--min-query-score", "0.0"),
        ("--minimum-dense-score", "0.0"),
    ):
        assert argv[argv.index(flag) + 1] == value
    assert "--request-timeout" not in argv
    assert "--setup-seconds" not in argv


def test_real_stdio_custom_corpus_resolves_caller_paths_and_keeps_tool_arguments_public(
    sdk, database, documents_file, tmp_path, monkeypatch,
):
    monkeypatch.chdir(tmp_path)
    with connect(database, documents=documents_file.name) as client:
        assert client.list_tools() == mcp_client.tool_schemas()
        retrieved = client.call_tool("document_search", {"query": "synthetic reference"})["result"]
        assert [(hit["doc_id"], hit["source"], hit["version"]) for hit in retrieved["hits"]] == [
            ("public-client-reference", "synthetic://mcp-client/reference", "fixture-001"),
        ]
        assert retrieved["context"]
        assert retrieved["token_count"] > 0
        assert retrieved["character_count"] == len(retrieved["context"])
        for field, value in (
            ("documents", str(documents_file)), ("retrieval_method", "dense"),
            ("vector_cache", "private-cache.json"), ("min_query_score", 0.032),
            ("minimum_dense_score", 0.9), ("gold", ["synthetic-label"]),
        ):
            assert client.call_tool("document_search", {
                "query": "synthetic reference", field: value,
            })["error"]["code"] == "invalid_arguments"
        assert client.cost_summary["dispatch_requests"] == 1
        assert client.cost_summary["actions_rejected_locally"] == 6
        assert "documents" not in client.public_metadata
        assert "vector_cache" not in client.public_metadata
        assert client.call_tool("ticket_get", {"ticket_id": "shared"})["ok"]
    assert_reaped(client)


@pytest.mark.parametrize("entry", ["module", "project"])
def test_real_client_cli_searches_configured_bm25_corpus(sdk, database, documents_file, entry):
    command = ["-m", "wll.mcp_client"] if entry == "module" else [
        "-m", "wll.cli", "ticket-mcp-client",
    ]
    result = subprocess.run([
        sys.executable, *command,
        "--database", str(database), "--tenant", "alpha", "--permissions", "ticket:read",
        "--as-of", AS_OF.isoformat(), "--documents", os.path.relpath(documents_file, WORKSPACE),
        "--retrieval-method", "bm25",
        "--action", '{"name":"document_search","arguments":{"query":"synthetic reference"}}',
    ], cwd=WORKSPACE, capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert len(result.stdout.splitlines()) == 1
    reply = json.loads(result.stdout)
    assert reply["ok"] is True
    assert [hit["doc_id"] for hit in reply["result"]["hits"]] == ["public-client-reference"]
    assert reply["result"]["hits"][0]["source"] == "synthetic://mcp-client/reference"
    assert reply["result"]["hits"][0]["version"] == "fixture-001"


@pytest.fixture
def synthetic_embedding_stdio(tmp_path, monkeypatch):
    """Official stdio and normal server CLI with a labeled CPU embedding double."""
    environment_report = tmp_path / "synthetic-child-environment.json"
    source = tmp_path / "synthetic-embedding-server.py"
    source.write_text(dedent(f"""
        import json
        import os
        import sys
        import time
        from pathlib import Path

        Path({str(environment_report)!r}).write_text(json.dumps({{
            name: os.environ.get(name) for name in (
                "HF_HOME", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "OMP_NUM_THREADS",
                "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TOKENIZERS_PARALLELISM",
                "CUDA_VISIBLE_DEVICES", "HF_TOKEN",
            )
        }}))

        sys.path.insert(0, {str(WORKSPACE)!r})
        from wll import cli, vector_retrieval
        from wll.vector_retrieval import EmbeddingSpec

        class FixtureEncoder:
            spec = EmbeddingSpec(
                backend="synthetic_test_double", model_id="synthetic://mcp-client/retrieval",
                revision="fixture-001", dimensions=2,
            )

            def encode_documents(self, texts):
                return [(1.0, 0.0) for text in texts]

            def encode_query(self, query):
                if query == "slow synthetic reference":
                    time.sleep(2.1)
                return (0.8, 0.6) if query == "weak reference" else (1.0, 0.0)

        vector_retrieval.BGEEncoder = FixtureEncoder
        cli.main()
    """), encoding="utf-8")
    original_argv = mcp_client._server_argv

    def launcher(*arguments, **configuration):
        argv = original_argv(*arguments, **configuration)
        return (*argv[:5], str(source), *argv[7:])

    monkeypatch.setattr(mcp_client, "_server_argv", launcher)
    return environment_report


@pytest.mark.parametrize("method", ["bm25", "dense", "hybrid"])
def test_stdio_embedding_uses_trusted_cache_and_cpu_settings_only(
    sdk, database, documents_file, tmp_path, monkeypatch, synthetic_embedding_stdio, method,
):
    monkeypatch.chdir(tmp_path)
    settings = {
        "HF_HOME": "offline-model-cache", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    for name, value in settings.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("HF_TOKEN", "synthetic-credential-not-forwarded")
    with connect(
        database, documents=documents_file, retrieval_method=method,
        vector_cache=tmp_path / "vectors.json",
    ) as client:
        assert client.call_tool("document_search", {"query": "synthetic reference"})["ok"]
    assert_reaped(client)
    environment = json.loads(synthetic_embedding_stdio.read_text())
    assert environment["HF_TOKEN"] is None
    if method == "bm25":
        assert all(environment[name] is None for name in settings)
    else:
        settings["HF_HOME"] = str(tmp_path / "offline-model-cache")
        assert {name: environment[name] for name in settings} == settings
        assert environment["CUDA_VISIBLE_DEVICES"] == ""


@pytest.mark.parametrize("method", ["dense", "hybrid"])
def test_real_stdio_configured_vector_cache_and_hybrid_query_floors(
    sdk, database, documents_file, tmp_path, monkeypatch, synthetic_embedding_stdio, method,
):
    cache = tmp_path / "vector cache.json"
    monkeypatch.chdir(tmp_path)
    configuration = {
        "documents": documents_file.name, "retrieval_method": method, "vector_cache": cache.name,
    }
    if method == "hybrid":
        configuration.update(min_query_score=0.032, minimum_dense_score=0.9)
    with connect(database, **configuration) as client:
        assert client.list_tools() == mcp_client.tool_schemas()
        accepted = client.call_tool("document_search", {"query": "synthetic reference"})
        assert accepted["ok"] is True
        assert [hit["doc_id"] for hit in accepted["result"]["hits"]] == ["public-client-reference"]
        for query in ("weak reference", "semantic-only"):
            result = client.call_tool("document_search", {"query": query})["result"]
            if method == "hybrid":
                assert result["hits"] == []
                assert result["context"] == ""
                assert result["token_count"] == result["character_count"] == 0
            else:
                assert [hit["doc_id"] for hit in result["hits"]] == ["public-client-reference"]
        assert client.cost_summary["dispatch_responses"] == 3
        assert client.cost_summary["transport_errors"] == 0
    assert_reaped(client)
    assert cache.is_file()
    assert json.loads(cache.read_text())["model"]["backend"] == "synthetic_test_double"
    cache_bytes = cache.read_bytes()
    with connect(database, **configuration) as reused:
        assert reused.call_tool("document_search", {"query": "synthetic reference"}) == accepted
    assert_reaped(reused)
    assert cache.read_bytes() == cache_bytes


@pytest.mark.parametrize("entry,timeout,expected_code", [
    ("project", 2, 1), ("project", 3, 0), ("module", 3, 0),
])
def test_client_cli_existing_timeout_budget_controls_slow_stdio_retrieval(
    sdk, database, documents_file, tmp_path, monkeypatch, capsys,
    synthetic_embedding_stdio, entry, timeout, expected_code,
):
    clients = []

    def recorded_client(*arguments, **configuration):
        client = TicketMCPClient(*arguments, **configuration)
        clients.append(client)
        return client

    monkeypatch.setattr(mcp_client, "TicketMCPClient", recorded_client)
    arguments = [
        "--database", str(database), "--tenant", "alpha", "--permissions", "ticket:read",
        "--as-of", AS_OF.isoformat(), "--documents", str(documents_file),
        "--retrieval-method", "hybrid", "--vector-cache", str(tmp_path / "vectors.json"),
        "--request-timeout", str(timeout), "--setup-seconds", "7",
        "--action", json.dumps({
            "name": "document_search", "arguments": {"query": "slow synthetic reference"},
        }),
    ]
    if entry == "module":
        code = mcp_client.main(arguments)
    else:
        from wll import cli

        monkeypatch.setattr(sys, "argv", ["wll", "ticket-mcp-client", *arguments])
        code = cli.main()
    assert code == expected_code
    reply = json.loads(capsys.readouterr().out)
    assert reply["ok"] is (expected_code == 0)
    assert len(clients) == 1
    assert_reaped(clients[0])
    assert clients[0].public_metadata["budgets"]["request_timeout"] == timeout
    assert clients[0].public_metadata["budgets"]["setup_seconds"] == 7
    if expected_code == 1:
        assert reply["error"]["code"] == "transport_error"
        assert reply["error"]["details"]["kind"] == "infrastructure"
        assert clients[0].cost_summary["dispatch_responses"] == 0
        assert clients[0].cost_summary["transport_errors"] == 1
    else:
        assert [hit["doc_id"] for hit in reply["result"]["hits"]] == ["public-client-reference"]
        assert clients[0].cost_summary["dispatch_responses"] == 1
        assert clients[0].cost_summary["transport_errors"] == 0
