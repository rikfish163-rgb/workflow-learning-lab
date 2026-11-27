import asyncio
import json
import subprocess
import sys
from dataclasses import asdict, replace
from datetime import date
from importlib.metadata import version
from pathlib import Path
from textwrap import dedent

import pytest

from wll import ticket_mcp
from wll.document_retrieval import SYNTHETIC_PRODUCT_DOCUMENTS, BM25Index
from wll.ticket_tools import (
    MAX_ACTION_BYTES,
    TicketToolError,
    TicketTools,
    initialize_database,
    tool_schemas,
)
from wll.vector_retrieval import EmbeddingSpec, create_retriever, load_documents

WORKSPACE = Path(__file__).resolve().parents[1]
AS_OF = date(2026, 11, 21)
PRODUCT_CONTEXT = {"product": "ticketdesk", "api_version": "v1"}
PERMISSIONS = {"ticket:read", "ticket:write", "business:read"}


@pytest.fixture
def sdk():
    mcp = pytest.importorskip("mcp", reason="optional mcp==2.3.0 is required")
    if version("mcp") != "2.3.0":
        pytest.skip("these integrations require official mcp==2.3.0")
    return mcp


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "synthetic-tickets.sqlite"
    initialize_database(path, synthetic_data={
        "data_kind": "synthetic",
        "customers": [
            {"tenant_id": tenant, "customer_id": "customer", "name": f"Synthetic {tenant}"}
            for tenant in ("alpha", "beta")
        ],
        "tickets": [
            {
                "tenant_id": tenant, "ticket_id": ticket_id, "customer_id": "customer",
                "subject": subject, "description": "Synthetic product support record",
                "status": "open", "priority": "normal",
            }
            for tenant, ticket_id, subject in (
                ("alpha", "shared", "Alpha synthetic request"),
                ("beta", "shared", "Beta synthetic request"),
                ("beta", "beta-only", "Beta synthetic extra request"),
            )
        ],
    })
    return path


@pytest.fixture
def store(database):
    return TicketTools(database, tenant_id="alpha", permissions=PERMISSIONS)


def assert_json_result(result, *, ok):
    from jsonschema import Draft202012Validator

    assert result.is_error is (not ok)
    assert len(result.content) == 1
    assert result.content[0].type == "text"
    payload = json.loads(result.content[0].text)
    assert payload == result.structured_content
    assert payload["ok"] is ok
    Draft202012Validator(tool_schemas()[0]["outputSchema"]).validate(payload)
    return payload["result"] if ok else payload["error"]


def assert_tool_definitions(listed):
    from jsonschema import Draft202012Validator

    definitions = tool_schemas()
    assert [tool.name for tool in listed.tools] == [
        *[definition["name"] for definition in definitions], "document_search",
    ]
    by_name = {tool.name: tool for tool in listed.tools}
    for definition in definitions:
        actual = by_name[definition["name"]]
        assert actual.input_schema == definition["inputSchema"]
        assert actual.output_schema == definition["outputSchema"]
        assert actual.description == definition["description"]
        assert actual.annotations.model_dump(by_alias=True, exclude_unset=True) == (
            definition["annotations"]
        )
    document_search = by_name["document_search"]
    assert document_search.input_schema == {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "additionalProperties": False,
        "required": ["query"],
        "properties": {
            "query": {
                "type": "string", "minLength": 1,
                "maxLength": ticket_mcp.MAX_DOCUMENT_QUERY_CHARS, "pattern": r"\S",
            },
        },
    }
    assert document_search.output_schema == definitions[0]["outputSchema"]
    assert document_search.annotations.model_dump(by_alias=True, exclude_unset=True) == {
        "readOnlyHint": True, "idempotentHint": True,
    }
    for tool in listed.tools:
        Draft202012Validator.check_schema(tool.input_schema)
        Draft202012Validator.check_schema(tool.output_schema)
    return by_name


@pytest.mark.parametrize("python_flags", [(), ("-S",)], ids=[
    "blocked-optional-imports", "stdlib-only",
])
def test_core_import_and_missing_dependency_error_without_mcp(python_flags):
    program = dedent("""
        import asyncio
        import importlib.abc
        import sys
        from datetime import date

        optional_packages = {
            "mcp", "anyio", "jsonschema", "pydantic",
            "torch", "transformers", "sentence_transformers", "numpy",
        }

        class BlockOptionalPackages(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in optional_packages:
                    raise ModuleNotFoundError("optional transport blocked")

        sys.meta_path.insert(0, BlockOptionalPackages())
        from wll import ticket_mcp
        from wll.document_retrieval import BM25Index
        assert not any(name.split(".")[0] in optional_packages for name in sys.modules)
        try:
            ticket_mcp.create_server(
                index=BM25Index(()), context={}, as_of=date(2026, 11, 21),
            )
        except RuntimeError as error:
            assert "mcp==2.3.0" in str(error)
        else:
            raise AssertionError("transport should require the optional dependency")
        try:
            asyncio.run(ticket_mcp.run_stdio(None))
        except RuntimeError as error:
            assert "mcp==2.3.0" in str(error)
        else:
            raise AssertionError("stdio should require the optional dependency")
        assert not any(name.split(".")[0] in optional_packages for name in sys.modules)
    """)
    subprocess.run(
        [sys.executable, *python_flags, "-c", program], cwd=WORKSPACE,
        capture_output=True, text=True, check=True, timeout=10,
    )


@pytest.mark.parametrize("installed_version", ["2.2.0", "2.3.1"])
def test_wrong_sdk_version_is_rejected_by_both_entry_points(monkeypatch, installed_version):
    monkeypatch.setattr(ticket_mcp, "version", lambda package: installed_version)
    with pytest.raises(RuntimeError, match=r"mcp==2\.3\.0"):
        ticket_mcp.create_server(index=BM25Index(()), context={}, as_of=AS_OF)
    with pytest.raises(RuntimeError, match=r"mcp==2\.3\.0"):
        asyncio.run(ticket_mcp.run_stdio(None))


def test_exact_business_schemas_and_bound_retrieval_with_official_client(sdk, store):
    import anyio
    from jsonschema import validate

    context = dict(PRODUCT_CONTEXT)
    documents = (
        *SYNTHETIC_PRODUCT_DOCUMENTS,
        replace(
            SYNTHETIC_PRODUCT_DOCUMENTS[0], doc_id="expired-reference", expires_at=AS_OF,
        ),
        replace(
            SYNTHETIC_PRODUCT_DOCUMENTS[0], doc_id="other-product-reference",
            applies_when={"product": "other"},
        ),
    )
    index = BM25Index(documents, max_tokens=1600, max_chars=3000)
    server = ticket_mcp.create_server(store=store, index=index, context=context, as_of=AS_OF)
    context["product"] = "other"

    async def exercise():
        async with sdk.Client(server, read_timeout_seconds=5) as client:
            listed = await client.list_tools()
            by_name = assert_tool_definitions(listed)
            retrieved = await client.call_tool("document_search", {"query": "分页查询"})
            data = assert_json_result(retrieved, ok=True)
            expected = index.search("分页查询", context=PRODUCT_CONTEXT, as_of=AS_OF)
            assert data["index_sha256"] == index.index_sha256
            assert data["context"] == expected.context
            assert data["token_count"] <= 1600
            assert data["character_count"] <= 3000
            assert data["hits"][0]["doc_id"] == "ticketdesk-pagination"
            assert all(hit["doc_id"] not in {
                "expired-reference", "other-product-reference",
            } for hit in data["hits"])
            validate(retrieved.structured_content, by_name["document_search"].output_schema)
            empty = await client.call_tool("document_search", {"query": "unmentionedterm"})
            assert assert_json_result(empty, ok=True)["hits"] == []

    anyio.run(exercise)


@pytest.mark.parametrize("algorithm", ["bm25", "dense", "hybrid"])
def test_document_retriever_uses_existing_search_result_and_schemas(
    sdk, store, tmp_path, algorithm,
):
    import anyio

    class FixtureEncoder:
        """Harness-only vectors for the MCP retrieval boundary."""

        spec = EmbeddingSpec(
            backend="synthetic_test_double", model_id="synthetic://mcp/retriever-boundary",
            revision="fixture-001", dimensions=2,
        )

        def encode_documents(self, texts):
            return [
                (1.0, 0.0) if "defaults max_rows" in text else (0.0, 1.0)
                for text in texts
            ]

        def encode_query(self, query):
            return (-1.0, 0.0) if query == "unmentionedterm" else (1.0, 0.0)

    documents = load_documents(WORKSPACE / "data/ticket-retrieval-documents.json")
    retriever = create_retriever(
        documents, algorithm=algorithm, cache_path=tmp_path / "vectors.json",
        encoder=FixtureEncoder(), min_similarity=0.9,
        min_query_score=0.032 if algorithm == "hybrid" else None,
        minimum_dense_score=0.9 if algorithm == "hybrid" else None,
    )
    registration = retriever.registration()
    context = dict(PRODUCT_CONTEXT)
    server = ticket_mcp.create_server(
        store=store, index=retriever, context=context, as_of=AS_OF,
    )
    context["product"] = "other"

    async def exercise():
        async with sdk.Client(server, read_timeout_seconds=5) as client:
            assert_tool_definitions(await client.list_tools())
            result = await client.call_tool("document_search", {"query": "max_rows"})
            expected = retriever.search("max_rows", context=PRODUCT_CONTEXT, as_of=AS_OF)
            data = assert_json_result(result, ok=True)
            assert data == json.loads(json.dumps(asdict(expected)))
            assert data["index_sha256"] == registration["index_sha256"]
            assert data["hits"][0]["doc_id"] == "ticketdesk-query-budget"
            empty = assert_json_result(
                await client.call_tool("document_search", {"query": "unmentionedterm"}), ok=True,
            )
            assert empty["hits"] == []
            assert empty["context"] == ""
            assert empty["token_count"] == empty["character_count"] == 0
            assert empty["index_sha256"] == registration["index_sha256"]
            for extra in (
                {"minimum_dense_score": 0.0},
                {"relevant_documents": [{"doc_id": "ticketdesk-query-budget", "version": "1.0"}]},
            ):
                invalid = await client.call_tool("document_search", {"query": "max_rows", **extra})
                assert assert_json_result(invalid, ok=False)["code"] == "invalid_arguments"

    anyio.run(exercise)


@pytest.mark.parametrize("arguments", [
    {},
    {"query": ""},
    {"query": " "},
    {"query": 1},
    {"query": "x" * (ticket_mcp.MAX_DOCUMENT_QUERY_CHARS + 1)},
    {"query": "\ud800"},
    {"query": "分页", "context": {"product": "other"}},
    {"query": "分页", "tenant_id": "beta"},
    {"query": "分页", "as_of": "2025-01-01"},
    {"query": "分页", "index": "other"},
    {"query": "分页", "top_k": 100},
])
def test_document_search_boundary_rejects_invalid_and_scope_arguments(sdk, store, arguments):
    import anyio

    server = ticket_mcp.create_server(
        store=store, index=BM25Index(SYNTHETIC_PRODUCT_DOCUMENTS),
        context=PRODUCT_CONTEXT, as_of=AS_OF,
    )

    async def exercise():
        async with sdk.Client(server, read_timeout_seconds=5) as client:
            result = await client.call_tool("document_search", arguments)
            assert assert_json_result(result, ok=False)["code"] == "invalid_arguments"

    anyio.run(exercise)


def test_business_dispatch_boundaries_and_safe_unexpected_errors(sdk, database):
    import anyio

    class ObservedTools(TicketTools):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.actions = []

        def dispatch(self, action):
            self.actions.append(action)
            ticket_id = action["arguments"].get("ticket_id")
            if ticket_id == "unexpected_failure":
                raise RuntimeError("private-path /home/private/credentials secret-value")
            if ticket_id == "declared_failure":
                raise TicketToolError("temporary_failure", "Service temporarily busy.", retryable=True)
            if ticket_id == "malformed_response":
                return {"ok": True, "result": {"number": float("nan")}}
            return super().dispatch(action)

    store = ObservedTools(database, tenant_id="alpha", permissions=PERMISSIONS)
    server = ticket_mcp.create_server(
        store=store, index=BM25Index(SYNTHETIC_PRODUCT_DOCUMENTS),
        context=PRODUCT_CONTEXT, as_of=AS_OF,
    )

    async def exercise():
        async with sdk.Client(server, read_timeout_seconds=5) as client:
            arguments = {"ticket_id": "shared", "tenant_id": "beta"}
            invalid = await client.call_tool("ticket_get", arguments)
            assert assert_json_result(invalid, ok=False)["code"] == "invalid_arguments"
            assert store.actions[-1] == {"name": "ticket_get", "arguments": arguments}
            call_count = len(store.actions)
            unknown = await client.call_tool("unknown", {})
            assert assert_json_result(unknown, ok=False)["code"] == "invalid_arguments"
            assert len(store.actions) == call_count
            for name in ("unexpected_failure", "malformed_response"):
                failure = await client.call_tool("ticket_get", {"ticket_id": name})
                error = assert_json_result(failure, ok=False)
                assert error == {
                    "code": "storage_error", "message": "The tool could not complete the request.",
                    "retryable": False, "details": {},
                }
                assert "private-path" not in failure.content[0].text
                assert "secret-value" not in failure.content[0].text
            declared = await client.call_tool("ticket_get", {"ticket_id": "declared_failure"})
            assert assert_json_result(declared, ok=False) == {
                "code": "temporary_failure", "message": "Service temporarily busy.",
                "retryable": True, "details": {},
            }

    anyio.run(exercise)


@pytest.mark.parametrize("payload", [
    {"ok": False, "error": {"code": "temporary_failure"}},
    {"ok": False, "error": {
        "code": "undeclared_error", "message": "private-message secret-value",
        "retryable": False, "details": {},
    }},
    {"ok": False, "error": {
        "code": "temporary_failure", "message": 1, "retryable": False, "details": {},
    }},
    {"ok": False, "error": {
        "code": "temporary_failure", "message": "Busy.", "retryable": "false", "details": {},
    }},
    {"ok": False, "error": {
        "code": "temporary_failure", "message": "Busy.", "retryable": True, "details": [],
    }},
    {"ok": True, "result": {"text": "\ud800"}},
    {"ok": True, "result": {1: "converted key"}},
    {"ok": True, "result": {"values": (1, 2)}},
], ids=[
    "missing-error-fields", "undeclared-code", "nontext-message", "nonboolean-retryable",
    "nonobject-details", "invalid-unicode", "nonstring-key", "tuple",
])
def test_malformed_store_responses_return_schema_valid_public_errors(
    sdk, store, monkeypatch, payload,
):
    import anyio

    monkeypatch.setattr(store, "dispatch", lambda action: payload)
    server = ticket_mcp.create_server(
        store=store, index=BM25Index(()), context=PRODUCT_CONTEXT, as_of=AS_OF,
    )

    async def exercise():
        async with sdk.Client(server, read_timeout_seconds=5) as client:
            result = await client.call_tool("ticket_get", {"ticket_id": "shared"})
            assert assert_json_result(result, ok=False) == {
                "code": "storage_error", "message": "The tool could not complete the request.",
                "retryable": False, "details": {},
            }
            assert "private-message" not in result.content[0].text
            assert "secret-value" not in result.content[0].text

    anyio.run(exercise)


@pytest.mark.parametrize("error", [
    TicketToolError("undeclared_error", "private-message secret-value"),
    TicketToolError("temporary_failure", "\ud800"),
    TicketToolError("temporary_failure", "Busy.", details={"text": "\ud800"}),
], ids=["undeclared-code", "invalid-message-unicode", "invalid-details-unicode"])
def test_invalid_declared_errors_return_schema_valid_public_errors(sdk, store, monkeypatch, error):
    import anyio

    def fail(action):
        raise error

    monkeypatch.setattr(store, "dispatch", fail)
    server = ticket_mcp.create_server(
        store=store, index=BM25Index(()), context=PRODUCT_CONTEXT, as_of=AS_OF,
    )

    async def exercise():
        async with sdk.Client(server, read_timeout_seconds=5) as client:
            result = await client.call_tool("ticket_get", {"ticket_id": "shared"})
            assert assert_json_result(result, ok=False) == {
                "code": "storage_error", "message": "The tool could not complete the request.",
                "retryable": False, "details": {},
            }
            assert "private-message" not in result.content[0].text
            assert "secret-value" not in result.content[0].text

    anyio.run(exercise)


@pytest.mark.parametrize("name", [
    "ticket_get", "business_query", "ticket_update", "ticket_readback", "document_search",
])
def test_missing_arguments_return_tool_errors(sdk, store, name):
    import anyio

    server = ticket_mcp.create_server(
        store=store, index=BM25Index(SYNTHETIC_PRODUCT_DOCUMENTS),
        context=PRODUCT_CONTEXT, as_of=AS_OF,
    )

    async def exercise():
        async with sdk.Client(server, read_timeout_seconds=5) as client:
            result = await client.call_tool(name)
            assert assert_json_result(result, ok=False)["code"] == "invalid_arguments"

    anyio.run(exercise)


def test_retrieval_internal_exception_returns_public_error(sdk, store):
    import anyio

    def failed_count(text):
        if text:
            raise RuntimeError("private-tokenizer-path secret-value")
        return 0

    index = BM25Index(
        SYNTHETIC_PRODUCT_DOCUMENTS, count_tokens=failed_count,
        token_counter_id="synthetic-failing-counter-v1",
    )
    server = ticket_mcp.create_server(
        store=store, index=index, context=PRODUCT_CONTEXT, as_of=AS_OF,
    )

    async def exercise():
        async with sdk.Client(server, read_timeout_seconds=5) as client:
            result = await client.call_tool("document_search", {"query": "分页查询"})
            error = assert_json_result(result, ok=False)
            assert error["code"] == "storage_error"
            assert error["message"] == "The tool could not complete the request."
            assert "private-tokenizer-path" not in result.content[0].text
            assert "secret-value" not in result.content[0].text

    anyio.run(exercise)


def test_owned_store_lifespan_closes_once_and_injected_store_retains_ownership(
    sdk, database, monkeypatch,
):
    import anyio

    created = []

    class TrackedTools(TicketTools):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.close_count = 0
            created.append(self)

        def close(self):
            self.close_count += 1

    monkeypatch.setattr(ticket_mcp, "TicketTools", TrackedTools)
    index = BM25Index(SYNTHETIC_PRODUCT_DOCUMENTS)
    permissions = set(PERMISSIONS)
    owned = ticket_mcp.create_server(
        database=database, tenant_id="alpha", permissions=permissions,
        index=index, context=PRODUCT_CONTEXT, as_of=AS_OF,
    )
    permissions.clear()
    assert created == []

    async def exercise_owned():
        async with sdk.Client(owned, read_timeout_seconds=5) as client:
            fetched = await client.call_tool("ticket_get", {"ticket_id": "shared"})
            assert assert_json_result(fetched, ok=True)["ticket"]["subject"] == "Alpha synthetic request"
            assert created[0].close_count == 0

    anyio.run(exercise_owned)
    assert created[0].close_count == 1
    injected_store = TrackedTools(database, tenant_id="alpha", permissions=PERMISSIONS)
    injected = ticket_mcp.create_server(
        store=injected_store, index=index, context=PRODUCT_CONTEXT, as_of=AS_OF,
    )

    async def exercise_injected():
        async with sdk.Client(injected, read_timeout_seconds=5) as client:
            assert_json_result(await client.call_tool("ticket_get", {"ticket_id": "shared"}), ok=True)

    anyio.run(exercise_injected)
    assert injected_store.close_count == 0


def test_owned_store_closes_during_cancelled_session(sdk, database, monkeypatch):
    import anyio

    closed = []

    class TrackedTools(TicketTools):
        def close(self):
            closed.append(self)

    monkeypatch.setattr(ticket_mcp, "TicketTools", TrackedTools)
    server = ticket_mcp.create_server(
        database=database, tenant_id="alpha", permissions=PERMISSIONS,
        index=BM25Index(SYNTHETIC_PRODUCT_DOCUMENTS), context=PRODUCT_CONTEXT, as_of=AS_OF,
    )

    async def exercise():
        with anyio.CancelScope() as scope:
            async with sdk.Client(server, read_timeout_seconds=5) as client:
                assert_json_result(
                    await client.call_tool("ticket_get", {"ticket_id": "shared"}), ok=True,
                )
                scope.cancel()
                await anyio.lowlevel.checkpoint()

    anyio.run(exercise)
    assert len(closed) == 1


@pytest.mark.parametrize("changes", [
    {"database": "other.sqlite"},
    {"tenant_id": "beta"},
    {"permissions": PERMISSIONS},
    {"context": {"product": 1}},
    {"as_of": "2026-11-21"},
    {"index": None},
])
def test_invalid_factory_configuration_is_rejected(sdk, store, changes):
    arguments = {
        "store": store, "index": BM25Index(SYNTHETIC_PRODUCT_DOCUMENTS),
        "context": PRODUCT_CONTEXT, "as_of": AS_OF,
    }
    arguments.update(changes)
    with pytest.raises(ValueError):
        ticket_mcp.create_server(**arguments)


def test_unbound_dispatch_object_is_rejected(sdk):
    class UnboundStore:
        def dispatch(self, action):
            raise AssertionError("An unbound store must be rejected before dispatch.")

    with pytest.raises(ValueError, match="existing tenant and permissions"):
        ticket_mcp.create_server(
            store=UnboundStore(), index=BM25Index(()), context={}, as_of=AS_OF,
        )


def test_mcp_batch_opt_in_preserves_retrieval_and_returns_complete_public_receipts(sdk, tmp_path):
    import anyio

    database = tmp_path / "batch-mcp.sqlite"
    initialize_database(database, synthetic_data={
        "data_kind": "synthetic",
        "customers": [{"tenant_id": "alpha", "customer_id": "c", "name": "Synthetic operations"}],
        "tickets": [
            {"tenant_id": "alpha", "ticket_id": ticket_id, "customer_id": "c",
             "subject": "Public selected ticket", "description": "Authored MCP business fixture",
             "status": "open", "priority": "normal"}
            for ticket_id in ("selected-a", "selected-b", "unselected")
        ],
    })
    store = TicketTools(
        database, tenant_id="alpha", permissions=PERMISSIONS, experimental_batch_updates=True,
    )
    index = BM25Index(SYNTHETIC_PRODUCT_DOCUMENTS)
    control = ticket_mcp.create_server(
        database=database, tenant_id="alpha", permissions=PERMISSIONS,
        index=index, context=PRODUCT_CONTEXT, as_of=AS_OF,
    )
    treatment = ticket_mcp.create_server(store=store, index=index, context=PRODUCT_CONTEXT, as_of=AS_OF)

    async def exercise():
        async with sdk.Client(control, read_timeout_seconds=5) as client:
            assert len((await client.list_tools()).tools) == 5
            reference = assert_json_result(
                await client.call_tool("document_search", {"query": "ticket_update request_id"}), ok=True,
            )
        async with sdk.Client(treatment, read_timeout_seconds=5) as client:
            listed = await client.list_tools()
            assert [tool.name for tool in listed.tools] == [
                "ticket_get", "business_query", "ticket_update", "ticket_readback",
                "experimental_ticket_batch_update", "experimental_ticket_batch_readback", "document_search",
            ]
            for definition, tool in zip(tool_schemas(experimental_batch_updates=True), listed.tools, strict=False):
                assert tool.input_schema == definition["inputSchema"]
                assert tool.description == definition["description"]
            assert assert_json_result(
                await client.call_tool("document_search", {"query": "ticket_update request_id"}), ok=True,
            ) == reference
            arguments = {
                "tickets": [{"ticket_id": ticket_id, "expected_version": 1}
                            for ticket_id in ("selected-a", "selected-b")],
                "request_id": "batch-mcp", "patch": {"priority": "urgent"},
            }
            committed = assert_json_result(
                await client.call_tool("experimental_ticket_batch_update", arguments), ok=True,
            )
            assert committed["row_count"] == 2
            assert [(row["ticket_id"], row["priority"], row["version"]) for row in committed["tickets"]] == [
                ("selected-a", "urgent", 2), ("selected-b", "urgent", 2),
            ]
            assert assert_json_result(
                await client.call_tool("experimental_ticket_batch_update", arguments), ok=True,
            ) == committed
            readback = assert_json_result(await client.call_tool("experimental_ticket_batch_readback", {
                "ticket_ids": ["selected-b", "selected-a"], "request_id": "batch-mcp",
            }), ok=True)
            assert readback["row_count"] == 2
            assert readback["tickets"] == readback["committed_tickets"] == committed["tickets"]
            assert readback["matches_committed_version"] is True
            partial = assert_json_result(await client.call_tool("experimental_ticket_batch_readback", {
                "ticket_ids": ["selected-a"], "request_id": "batch-mcp",
            }), ok=False)
            assert partial["code"] == "invalid_arguments"
            untouched = assert_json_result(await client.call_tool("ticket_get", {
                "ticket_id": "unselected",
            }), ok=True)["ticket"]
            assert (untouched["priority"], untouched["version"]) == ("normal", 1)

    anyio.run(exercise)


@pytest.fixture
def stdio_configuration(sdk, database, tmp_path):
    marker = tmp_path / "owned-store-closed.txt"
    program = dedent("""
        import json
        import sys
        from datetime import date
        from pathlib import Path
        import anyio
        from wll import ticket_mcp
        from wll.document_retrieval import BM25Index, SYNTHETIC_PRODUCT_DOCUMENTS
        from wll.ticket_tools import TicketToolError, TicketTools

        class TrackedTools(TicketTools):
            def dispatch(self, action):
                arguments = action["arguments"]
                if action["name"] == "ticket_get" and type(arguments) is dict:
                    ticket_id = arguments.get("ticket_id")
                    if ticket_id == "unexpected_failure":
                        raise RuntimeError("private-path secret-value")
                    if ticket_id == "malformed_error":
                        return {"ok": False, "error": {"code": "temporary_failure"}}
                    if ticket_id == "invalid_unicode":
                        return {"ok": True, "result": {"text": chr(0xd800)}}
                    if ticket_id == "malformed_declared_error":
                        raise TicketToolError("undeclared_error", "private-path secret-value")
                return super().dispatch(action)

            def close(self):
                with Path(sys.argv[2]).open("a", encoding="utf-8") as stream:
                    stream.write("closed\\n")

        ticket_mcp.TicketTools = TrackedTools
        server = ticket_mcp.create_server(
            database=Path(sys.argv[1]), tenant_id=sys.argv[3],
            permissions=set(json.loads(sys.argv[4])),
            index=BM25Index(SYNTHETIC_PRODUCT_DOCUMENTS),
            context={"product": "ticketdesk", "api_version": "v1"},
            as_of=date(2026, 11, 21),
        )
        anyio.run(ticket_mcp.run_stdio, server)
    """)

    def parameters(*, tenant_id="alpha", permissions=frozenset(PERMISSIONS)):
        return sdk.StdioServerParameters(
            command=sys.executable,
            args=["-c", program, str(database), str(marker), tenant_id, json.dumps(sorted(permissions))],
            env={"PYTHONPATH": str(WORKSPACE)},
            cwd=WORKSPACE,
        )

    return parameters, marker


def test_real_stdio_initialize_list_call_errors_and_owned_store_shutdown(sdk, stdio_configuration):
    import anyio
    from mcp.client.stdio import stdio_client

    make_parameters, marker = stdio_configuration
    forged_scope = {
        "tenant_id": "beta", "permissions": sorted(PERMISSIONS),
        "context": {"product": "other", "api_version": "v2"}, "as_of": "2025-01-01",
    }

    async def exercise():
        with anyio.fail_after(15):
            async with stdio_client(make_parameters()) as (read, write):
                async with sdk.ClientSession(read, write, read_timeout_seconds=5) as session:
                    initialized = await session.initialize()
                    assert initialized.server_info.name == "workflow-ticket-agent"
                    assert initialized.capabilities.tools is not None
                    listed = await session.list_tools()
                    assert_tool_definitions(listed)
                    fetched = await session.call_tool(
                        "ticket_get", {"ticket_id": "shared"}, meta=forged_scope,
                    )
                    assert assert_json_result(fetched, ok=True)["ticket"]["subject"] == (
                        "Alpha synthetic request"
                    )
                    queried = await session.call_tool("business_query", {
                        "sql": "SELECT subject FROM tickets WHERE ticket_id = ? ORDER BY subject",
                        "parameters": ["shared"],
                    })
                    assert assert_json_result(queried, ok=True)["rows"] == [["Alpha synthetic request"]]
                    update_arguments = {
                        "ticket_id": "shared", "request_id": "stdio-request",
                        "expected_version": 1, "patch": {"status": "in_progress"},
                    }
                    updated = await session.call_tool("ticket_update", update_arguments)
                    committed = assert_json_result(updated, ok=True)
                    assert committed["ticket"]["version"] == 2
                    retried = await session.call_tool("ticket_update", update_arguments)
                    assert assert_json_result(retried, ok=True) == committed
                    conflict = await session.call_tool("ticket_update", {
                        **update_arguments, "request_id": "stale-request",
                    })
                    assert assert_json_result(conflict, ok=False)["code"] == "version_conflict"
                    changed_retry = await session.call_tool("ticket_update", {
                        **update_arguments, "patch": {"status": "resolved"},
                    })
                    assert assert_json_result(changed_retry, ok=False)["code"] == "idempotency_conflict"
                    readback = await session.call_tool("ticket_readback", {
                        "ticket_id": "shared", "request_id": "stdio-request",
                    })
                    assert assert_json_result(readback, ok=True)["matches_committed_version"] is True
                    subsequent = await session.call_tool("ticket_update", {
                        **update_arguments, "request_id": "subsequent-request",
                        "expected_version": 2, "patch": {"status": "resolved"},
                    })
                    assert assert_json_result(subsequent, ok=True)["ticket"]["version"] == 3
                    stale_readback = await session.call_tool("ticket_readback", {
                        "ticket_id": "shared", "request_id": "stdio-request",
                    })
                    stale_data = assert_json_result(stale_readback, ok=True)
                    assert stale_data["matches_committed_version"] is False
                    assert stale_data["committed_ticket"]["version"] == 2
                    assert stale_data["ticket"]["version"] == 3
                    retrieved = await session.call_tool(
                        "document_search", {"query": "工单写入权限"}, meta=forged_scope,
                    )
                    retrieval_data = assert_json_result(retrieved, ok=True)
                    expected = BM25Index(SYNTHETIC_PRODUCT_DOCUMENTS).search(
                        "工单写入权限", context=PRODUCT_CONTEXT, as_of=AS_OF,
                    )
                    assert retrieval_data["hits"][0]["doc_id"] == "ticketdesk-permissions"
                    assert retrieval_data["context"] == expected.context
                    assert retrieval_data["index_sha256"] == expected.index_sha256
                    denied = await session.call_tool("ticket_get", {
                        "ticket_id": "shared", "tenant_id": "beta",
                    })
                    assert assert_json_result(denied, ok=False)["code"] == "invalid_arguments"
                    missing = await session.call_tool("ticket_get", {"ticket_id": "beta-only"})
                    assert assert_json_result(missing, ok=False)["code"] == "not_found"
                    invalid = await session.call_tool("ticket_update", {
                        **update_arguments, "request_id": "invalid-request", "expected_version": True,
                    })
                    assert assert_json_result(invalid, ok=False)["code"] == "invalid_arguments"
                    scope_change = await session.call_tool("document_search", {
                        "query": "分页", "context": {"product": "other"},
                    })
                    assert assert_json_result(scope_change, ok=False)["code"] == "invalid_arguments"
                    unknown = await session.call_tool("unknown", {})
                    assert assert_json_result(unknown, ok=False)["code"] == "invalid_arguments"
                    oversized = await session.call_tool("business_query", {
                        "sql": "SELECT ?", "parameters": ["x" * MAX_ACTION_BYTES],
                    })
                    assert assert_json_result(oversized, ok=False)["code"] == "invalid_arguments"
                    for name in (
                        "unexpected_failure", "malformed_error", "invalid_unicode",
                        "malformed_declared_error",
                    ):
                        failure = await session.call_tool("ticket_get", {"ticket_id": name})
                        assert assert_json_result(failure, ok=False) == {
                            "code": "storage_error",
                            "message": "The tool could not complete the request.",
                            "retryable": False, "details": {},
                        }
                        assert "private-path" not in failure.content[0].text
                        assert "secret-value" not in failure.content[0].text
                    final = await session.call_tool("ticket_get", {"ticket_id": "shared"})
                    assert assert_json_result(final, ok=True)["ticket"]["version"] == 3

    anyio.run(exercise)
    assert marker.read_text(encoding="utf-8") == "closed\n"


@pytest.mark.parametrize("tenant_id", ["alpha", "beta"])
def test_real_stdio_permissions_and_tenant_are_bound_at_startup(
    sdk, stdio_configuration, tenant_id,
):
    import anyio
    from mcp.client.stdio import stdio_client

    make_parameters, marker = stdio_configuration
    parameters = make_parameters(tenant_id=tenant_id, permissions={"ticket:read"})
    forged_scope = {
        "tenant_id": "beta" if tenant_id == "alpha" else "alpha",
        "permissions": sorted(PERMISSIONS),
    }

    async def exercise():
        with anyio.fail_after(15):
            async with stdio_client(parameters) as (read, write):
                async with sdk.ClientSession(read, write, read_timeout_seconds=5) as session:
                    await session.initialize()
                    fetched = await session.call_tool(
                        "ticket_get", {"ticket_id": "shared"}, meta=forged_scope,
                    )
                    assert assert_json_result(fetched, ok=True)["ticket"]["subject"] == (
                        f"{tenant_id.title()} synthetic request"
                    )
                    denied_write = await session.call_tool("ticket_update", {
                        "ticket_id": "shared", "request_id": "denied-write",
                        "expected_version": 1, "patch": {"status": "resolved"},
                    }, meta=forged_scope)
                    assert assert_json_result(denied_write, ok=False)["code"] == "permission_denied"
                    denied_query = await session.call_tool("business_query", {
                        "sql": "SELECT subject FROM tickets", "parameters": [],
                    }, meta=forged_scope)
                    assert assert_json_result(denied_query, ok=False)["code"] == "permission_denied"
                    invalid_scope = await session.call_tool("ticket_get", {
                        "ticket_id": "shared", "permissions": sorted(PERMISSIONS),
                    })
                    assert assert_json_result(invalid_scope, ok=False)["code"] == "invalid_arguments"
                    final = await session.call_tool("ticket_get", {"ticket_id": "shared"})
                    ticket = assert_json_result(final, ok=True)["ticket"]
                    assert ticket["version"] == 1
                    assert ticket["status"] == "open"

    anyio.run(exercise)
    assert marker.read_text(encoding="utf-8") == "closed\n"


def test_real_stdio_cancelled_client_closes_owned_store(sdk, stdio_configuration):
    import anyio
    from mcp.client.stdio import stdio_client

    make_parameters, marker = stdio_configuration

    async def exercise():
        with anyio.fail_after(15), anyio.CancelScope() as scope:
            async with stdio_client(make_parameters()) as (read, write):
                async with sdk.ClientSession(read, write, read_timeout_seconds=5) as session:
                    await session.initialize()
                    assert_json_result(
                        await session.call_tool("ticket_get", {"ticket_id": "shared"}), ok=True,
                    )
                    scope.cancel()
                    await anyio.lowlevel.checkpoint()

    anyio.run(exercise)
    assert marker.read_text(encoding="utf-8") == "closed\n"
