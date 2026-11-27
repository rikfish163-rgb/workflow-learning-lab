"""Optional MCP v2 stdio transport for tenant-bound tools and frozen retrieval.

Importing this module uses the stdlib core. The factory loads mcp==2.3.0 when
the transport is requested. Injected TicketTools retain their caller-bound
tenant, permissions and ownership. Database mode binds those settings at server
startup and releases its store at shutdown.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from contextlib import asynccontextmanager
from datetime import date
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

from .document_retrieval import BM25Index
from .ticket_tools import TicketToolError, TicketTools, tool_schemas
from .vector_retrieval import DocumentRetriever

if TYPE_CHECKING:
    from mcp.server import Server

MAX_DOCUMENT_QUERY_CHARS = 4096
_DEPENDENCY_ERROR = "The MCP transport requires the optional mcp==2.3.0 dependency."


def _require_mcp_version() -> None:
    try:
        installed_version = version("mcp")
    except PackageNotFoundError:
        installed_version = None
    if installed_version != "2.3.0":
        raise RuntimeError(_DEPENDENCY_ERROR)


def create_server(
    *,
    index: BM25Index | DocumentRetriever,
    context: Mapping[str, str],
    as_of: date,
    store: TicketTools | None = None,
    database: str | Path | None = None,
    tenant_id: str | None = None,
    permissions: set[str] | frozenset[str] | None = None,
    experimental_batch_updates: bool | None = None,
) -> Server[TicketTools]:
    """Create the official low-level server with caller-fixed scope.

    Supply either an already bound store, or database/tenant_id/permissions.
    Context, date, index settings and authorization are server configuration.
    document_search accepts only a query. Business arguments pass unchanged
    through TicketTools.dispatch, including its strict schema and value checks.
    """
    _require_mcp_version()
    try:
        from anyio import to_thread
        from jsonschema import Draft202012Validator
        from mcp.server import Server, ServerRequestContext
        from mcp.types import (
            CallToolRequestParams,
            CallToolResult,
            ListToolsResult,
            PaginatedRequestParams,
            TextContent,
            Tool,
        )
    except ImportError:
        raise RuntimeError(_DEPENDENCY_ERROR) from None

    if not isinstance(index, (BM25Index, DocumentRetriever)):
        raise ValueError("index must be a frozen BM25Index or DocumentRetriever")
    if not isinstance(context, Mapping):
        raise ValueError("context must be a mapping of observed product attributes")
    bound_context = MappingProxyType(dict(context))
    index.search("", context=bound_context, as_of=as_of)
    if store is None:
        if database is None or tenant_id is None or permissions is None:
            raise ValueError("database mode requires database, tenant_id and permissions")
        if type(permissions) not in (set, frozenset):
            raise ValueError("permissions must be a trusted set")
        database = Path(database).absolute()
        permissions = frozenset(permissions)
    elif (
        not isinstance(store, TicketTools)
        or database is not None or tenant_id is not None or permissions is not None
    ):
        raise ValueError("injected store mode uses the store's existing tenant and permissions")

    if experimental_batch_updates is not None and type(experimental_batch_updates) is not bool:
        raise ValueError("experimental_batch_updates must be a trusted boolean")
    if store is not None and (
        experimental_batch_updates is not None
        and experimental_batch_updates != store.experimental_batch_updates
    ):
        raise ValueError("injected store mode retains the store's experimental batch setting")
    batch_updates = store.experimental_batch_updates if store is not None else bool(experimental_batch_updates)
    definitions = tool_schemas(experimental_batch_updates=batch_updates)
    response_validator = Draft202012Validator(definitions[0]["outputSchema"])
    business_names = frozenset(definition["name"] for definition in definitions)
    definitions.append({
        "name": "document_search",
        "description": (
            "Search frozen product documentation in the server's bound context and date. "
            "Returns source/version citations, retrieval scores and context usage."
        ),
        "inputSchema": {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": False,
            "required": ["query"],
            "properties": {
                "query": {
                    "type": "string", "minLength": 1,
                    "maxLength": MAX_DOCUMENT_QUERY_CHARS, "pattern": r"\S",
                },
            },
        },
        "outputSchema": definitions[0]["outputSchema"],
        "annotations": {"readOnlyHint": True, "idempotentHint": True},
    })

    @asynccontextmanager
    async def lifespan(server: Server[TicketTools]):
        active_store = store
        if active_store is None:
            active_store = TicketTools(
                database, tenant_id=tenant_id, permissions=permissions,
                experimental_batch_updates=batch_updates,
            )
        try:
            yield active_store
        finally:
            if store is None:
                # TicketTools closes each transaction. Resource-owning stores
                # can additionally expose a synchronous public close method.
                close = getattr(active_store, "close", None)
                if callable(close):
                    close()

    async def list_tools(
        ctx: ServerRequestContext[TicketTools], params: PaginatedRequestParams | None,
    ) -> ListToolsResult:
        return ListToolsResult(tools=[
            Tool(
                name=definition["name"],
                description=definition["description"],
                input_schema=definition["inputSchema"],
                output_schema=definition["outputSchema"],
                annotations=definition["annotations"],
            )
            for definition in definitions
        ])

    def response(payload: dict) -> CallToolResult:
        if type(payload) is not dict or type(payload.get("ok")) is not bool:
            raise ValueError("Invalid tool response envelope")
        body = "result" if payload["ok"] else "error"
        if set(payload) != {"ok", body} or type(payload[body]) is not dict:
            raise ValueError("Invalid tool response body")
        text = json.dumps(payload, ensure_ascii=False, allow_nan=False, sort_keys=True)
        text.encode("utf-8")
        snapshot = json.loads(text)
        if snapshot != payload:
            raise ValueError("Tool responses must contain only JSON values")
        response_validator.validate(snapshot)
        return CallToolResult(
            content=[TextContent(type="text", text=text)],
            structured_content=snapshot,
            is_error=not snapshot["ok"],
        )

    async def call_tool(
        ctx: ServerRequestContext[TicketTools], params: CallToolRequestParams,
    ) -> CallToolResult:
        try:
            try:
                if params.name == "document_search":
                    arguments = params.arguments
                    if type(arguments) is not dict or set(arguments) != {"query"}:
                        raise TicketToolError(
                            "invalid_arguments", "document_search requires only a query field.",
                        )
                    query = arguments["query"]
                    if (
                        type(query) is not str or not query.strip()
                        or len(query) > MAX_DOCUMENT_QUERY_CHARS
                    ):
                        raise TicketToolError(
                            "invalid_arguments", "query must be nonblank text within the character limit.",
                        )
                    try:
                        query.encode("utf-8")
                    except UnicodeError:
                        raise TicketToolError("invalid_arguments", "query must contain valid Unicode.") from None
                    result = index.search(query, context=bound_context, as_of=as_of)
                    payload = {"ok": True, "result": {
                        "hits": [
                            {
                                "doc_id": hit.doc_id, "source": hit.source,
                                "version": hit.version, "quote": hit.quote, "score": hit.score,
                            }
                            for hit in result.hits
                        ],
                        "context": result.context,
                        "token_count": result.token_count,
                        "character_count": result.character_count,
                        "token_counter_id": result.token_counter_id,
                        "index_sha256": result.index_sha256,
                    }}
                elif params.name in business_names:
                    payload = await to_thread.run_sync(
                        ctx.lifespan_context.dispatch,
                        {"name": params.name, "arguments": params.arguments},
                    )
                else:
                    raise TicketToolError("invalid_arguments", "Unknown business tool.")
            except TicketToolError as error:
                payload = {"ok": False, "error": error.to_dict()}
            return response(payload)
        except Exception:
            return response({
                "ok": False,
                "error": {
                    "code": "storage_error",
                    "message": "The tool could not complete the request.",
                    "retryable": False,
                    "details": {},
                },
            })

    return Server(
        "workflow-ticket-agent", version="0.1.0",
        lifespan=lifespan, on_list_tools=list_tools, on_call_tool=call_tool,
    )


async def run_stdio(server: Server[TicketTools]) -> None:
    """Serve official MCP protocol streams until disconnect or cancellation."""
    _require_mcp_version()
    try:
        from mcp.server.stdio import stdio_server
    except ImportError:
        raise RuntimeError(_DEPENDENCY_ERROR) from None
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())
