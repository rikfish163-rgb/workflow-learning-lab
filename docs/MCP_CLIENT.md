# Ticket MCP client

`wll.mcp_client.TicketMCPClient` provides a synchronous bridge to the five public
ticket tools through an official MCP 2.3.0 `ClientSession`. It launches the existing
`wll ticket-mcp` stdio entry point. Its `execute(action)` accepts the
`TicketEnvironment` JSON action format and returns a deterministic JSON
observation. `dispatch(action)` and `call_tool(name, arguments)` return dictionaries.
`main(argv)` backs the main CLI alias `wll ticket-mcp-client` and the standalone
module command. Both entries can select the server's existing corpus, BM25,
dense or hybrid retrieval, vector cache and hybrid query floors at startup.
The default built-in BM25 configuration and all five tool schemas remain unchanged.

The supported contract uses MCP's `2025-11-25` initialize handshake, the server
identity `workflow-ticket-agent` version `0.1.0`, and a fixed five-tool listing.
The client checks input schemas, output schemas, descriptions, annotations and
pagination against an independent pinned snapshot before accepting calls.
Handshake and tool-list comparisons use the raw JSON result. Tool replies must
also retain their JSON values through SDK parsing, so coerced booleans and
discarded fields trigger an infrastructure error.

## Local setup and CLI

Use the interpreter containing the optional `mcp==2.3.0` dependency. The repository
declares this dependency in the `mcp` extra. The local installation uses `.venv`.

```bash
.venv/bin/python -m pip install -e '.[mcp]'
```

Initialize an explicitly synthetic database using the existing CLI. The source
file contains the public `data_kind`, `customers` and `tickets` fields accepted by
`ticket-init`.

```bash
.venv/bin/wll ticket-init \
  --database /absolute/path/tickets.sqlite \
  --synthetic-data-file /absolute/path/synthetic.json

.venv/bin/python -m wll.cli ticket-mcp-client \
  --database /absolute/path/tickets.sqlite \
  --tenant alpha \
  --permissions ticket:read ticket:write business:read \
  --as-of 2026-11-22 \
  --list-tools

.venv/bin/python -m wll.cli ticket-mcp-client \
  --database /absolute/path/tickets.sqlite \
  --tenant alpha \
  --permissions ticket:read \
  --as-of 2026-11-22 \
  --action '{"name":"ticket_get","arguments":{"ticket_id":"shared"}}'
```

The installed console command `wll ticket-mcp-client` accepts the same arguments
as `python -m wll.cli ticket-mcp-client` and `python -m wll.mcp_client`.
Supply `--database`, `--tenant`, `--permissions` and `--as-of`, together with
exactly one of `--list-tools` or `--action`.

Each client CLI invocation owns one session and closes it before printing its
single JSON reply. Exit code `0` indicates a successful reply, `2` indicates a
tool or local configuration/budget error, and `1` indicates an infrastructure
failure. Argument and dependency errors use argparse's diagnostic on stderr.

## Server retrieval configuration

These options belong to the trusted server startup configuration. Both client
CLIs and the `TicketMCPClient` constructor accept them; Python parameter names
replace CLI hyphens with underscores.

| Client CLI option | Default | Server behavior |
| --- | --- | --- |
| `--documents` | Built-in synthetic product corpus | Load a product-reference JSON corpus through the existing server loader |
| `--retrieval-method` | `bm25` | Select `bm25`, `dense` or `hybrid` |
| `--vector-cache` | None | Bind the immutable CPU vector cache required by dense and hybrid |
| `--min-query-score` | None | Inclusive whole-query RRF floor, supported only for hybrid |
| `--minimum-dense-score` | None | Inclusive whole-query maximum-cosine floor in `[-1, 1]`, supported only for hybrid |

Corpus and cache paths resolve relative to the caller's working directory before
launch, then pass as absolute paths to the fixed server entry point. Explicit
zero floors are forwarded. Query floors must be finite, and dense/hybrid require
a cache path. A corpus path must name an existing file; a cache path may name a
new file but cannot name a directory. The server owns document-format validation,
cache/corpus/encoder identity checks and retrieval construction. The client does
not load reference text or import server or embedding modules to assemble startup
configuration. Retrieval paths and settings are absent from `public_metadata`.

For dense/hybrid, use an interpreter containing both the MCP extra and the
optional CPU embedding dependencies. Prepare the vector cache with the same
corpus and encoder environment before starting a bounded client session.
[Document retrieval](RETRIEVAL.md) describes the setup and cache command.
A cache miss follows the server's existing cache-creation behavior, within the
client setup budget. Cold model loading can exceed the default setup or call
budget; a prebuilt cache avoids document encoding during startup.

```bash
/tmp/wll-retrieval-env/bin/python3 -m wll.cli ticket-mcp-client \
  --database /absolute/path/tickets.sqlite \
  --tenant alpha --permissions ticket:read --as-of 2026-11-22 \
  --documents data/ticket-retrieval-documents.json \
  --retrieval-method hybrid --vector-cache /absolute/path/bge-vector-cache.json \
  --min-query-score 0.032 --minimum-dense-score 0.614 \
  --request-timeout 30 --setup-seconds 30 \
  --action '{"name":"document_search","arguments":{"query":"Which fields does ticket_readback return?"}}'
```

The example uses the documented retrieval settings, not a calibration claim for
other corpora. Freeze corpus and threshold choices before measurement. The action
still contains only the public `query`; context, date, paths, retrieval settings
and evaluation labels cannot be supplied as tool arguments. Both enabled query
floors must pass, and rejected queries retain the existing empty retrieval result.

`--request-timeout` and `--setup-seconds` control existing client budgets only;
they are not server options or tool arguments. Their defaults remain 2 and 5
seconds, with respective upper bounds of 60 and 30 seconds. Set a suitable call
budget for the optional encoder's first lazy load.

Dense/hybrid children receive an explicit empty `CUDA_VISIBLE_DEVICES` and the
caller's `HF_HOME`, `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, `OMP_NUM_THREADS`,
`MKL_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, and `TOKENIZERS_PARALLELISM` when set.
A relative `HF_HOME` resolves before launch, just like corpus/cache paths. The
launcher does not forward the full parent environment or credentials such as
`HF_TOKEN`. BM25 retains its original minimal environment. These settings remain
controller-side and are not added to tool arguments or public metadata.

The 2026-11-25 real BGE integration initially timed out because the subprocess
lost the prepared model-cache and offline settings. Forwarding those settings
alone restored the query under the same 30-second budget. The complete official
MCP session subsequently discovered all five tools and completed six calls:
reference retrieval, ticket read, SQL query, update, identical retry, and readback.
It recorded zero tool/transport errors, verified process cleanup, and 2.8542 seconds
end-to-end. This is CPU BGE/transport/business integration evidence, with zero LLM
calls; it is not a model workflow score. See
[implementation results](EXECUTION_OPTIMIZATION_2026-11-25.md).

## Controller integration

Keep one client open for a sequence of calls. The database, tenant, permission
set, documentation date and retrieval settings are trusted controller configuration.
Pass `documents`, `retrieval_method`, `vector_cache`, `min_query_score` and
`minimum_dense_score` as optional constructor keywords, never as tool arguments.

```python
import json
from datetime import date

from wll.mcp_client import MCPTransportError, TicketMCPClient

with TicketMCPClient(
    "/absolute/path/tickets.sqlite",
    tenant_id="alpha",
    permissions={"ticket:read", "ticket:write", "business:read"},
    as_of=date(2026, 11, 22),
    max_calls=24,
    request_timeout=2,
    wall_seconds=60,
) as client:
    observed = json.loads(client.execute({
        "name": "ticket_get",
        "arguments": {"ticket_id": "shared"},
    }))
    if observed["ok"]:
        arguments = {
            "ticket_id": "shared",
            "request_id": "controller-request-001",
            "expected_version": observed["result"]["ticket"]["version"],
            "patch": {"status": "in_progress"},
        }
        try:
            updated = client.call_tool("ticket_update", arguments)
        except MCPTransportError as error:
            infrastructure_record = error.to_dict()
            failed_call_cost = error.cost_summary
            raise
        if updated["ok"]:
            receipt = client.call_tool("ticket_readback", {
                "ticket_id": "shared",
                "request_id": arguments["request_id"],
            })

cost = client.cost_summary
```

The main CLI forwards its parsed client arguments to `wll.mcp_client.main(argv)`
and propagates its exit code. Embedded controllers can assemble trusted
configuration and call `TicketMCPClient` directly.
The bridge covers `ticket_get`, `business_query`, `ticket_update`,
`ticket_readback` and `document_search`. Task completion, independent validation,
recovery pairing and model/replay accounting belong to the controller.

## Errors and retries

A verified tool reply has exactly `{"ok": true, "result": {...}}` or
`{"ok": false, "error": {...}}`. Errors contain `code`, `message`, `retryable`
and `details`. The client requires the MCP error flag to agree with `ok`, checks
the output schema for both success and failure, and requires text and structured
content to agree. Successful update/readback replies echo the original business
`request_id`.

Invalid action JSON or arguments return an `invalid_arguments` envelope. Every
dispatch attempt consumes the configured call budget, including locally rejected
actions. Local budget and closed-session failures raise `MCPClientError`.

Business failures preserve the server's error code, details and retry guidance.
For `temporary_failure`, retry the identical update arguments and business
`request_id`. A committed identical retry returns its original receipt.
`version_conflict` requires a current read and a newly identified write.
`idempotency_conflict` reports reuse of an ID with a different payload.
Readback provides both the committed ticket and current ticket, with
`matches_committed_version` indicating subsequent writes.

Pipe failure, timeout, malformed protocol data, incompatible handshake/schema,
JSON-RPC error and invalid tool response raise `MCPTransportError`. Its controller
envelope uses `code="transport_error"` and
`details.kind="infrastructure"`. It records the phase, original business request
ID and whether a dispatched operation has an unknown outcome. The client closes
on these failures. The failed observation remains an infrastructure event in
rollout accounting.

After an uncertain write, a controller can create a fresh client in the same
trusted scope, retry the identical arguments and `request_id`, and read back the
receipt. The client performs each requested call once. MCP transport IDs are
generated and correlated by the official session and forwarded unchanged.

## Bounds and ownership

Defaults are 24 dispatch attempts, 2 seconds per call, 60 seconds per session,
5 seconds for setup and 2 seconds for cleanup. Trusted callers can set bounded
values through the constructor. Maximum values are 1,000 calls, 60 seconds per
call, 900 seconds per session, and 30 seconds each for setup and cleanup.
The action limit is 65,536 UTF-8 bytes. The raw response limit is 262,144 bytes,
including the newline. Action nesting is limited to eight levels.

The stdio adapter bounds bytes before JSON/MCP parsing. It accepts one correlated
response frame per request. Zero-capacity stream queues prevent accumulated
responses. The reader enforces the session deadline while idle as well as during
calls. Server stderr goes to the null device.

The fixed launcher uses the current interpreter with `-E -s -B -u -m wll.cli
ticket-mcp`, the installed package's workspace as its working directory, and an
explicit environment containing `LANG=C.UTF-8`. The executable path retains the
active virtual environment. Configuration accepts an existing database,
validated tenant ID, nonempty known permission set and `date`. Product context
is fixed to TicketDesk API v1 by the existing server entry point. Tool arguments
are restricted by the pinned schemas.

The supported execution platform is POSIX. The server starts in a new process
group. Close releases stdin, gives the group a bounded grace period, then
escalates through `SIGTERM` and `SIGKILL`, checks the entire group and reaps the
leader. Cleanup failures remain explicit infrastructure failures. The
controller owns the database and its retention policy.

`cost_summary` contains attempt and response counts, local rejections, tool
errors, infrastructure errors, request/response bytes, setup/call/cleanup time,
unknown-outcome status, exit code and cleanup verification. A failed constructor
or call exposes its available cost snapshot through `MCPTransportError`.
Model generation, validation and replay costs can be combined with these
transport costs in the controller's journal.

This integration supports a trusted local operator and their fixed stdio
subprocess. It does not add remote transport, authentication infrastructure,
multi-tenant client configuration or arbitrary executable/environment overrides.

## Regression evidence

The client tests initialize synthetic databases through `wll ticket-init` and
exercise the existing `wll ticket-mcp` entry point over real subprocess pipes.
They cover all five tool contracts, retrieval source/version citations,
tenant/permission binding, version conflicts, identical retries, changed-payload
conflicts, readback and clean close. A dropped actual committed update response
checks infrastructure accounting and reconciliation with the same request ID.
Trusted subprocess fixtures exercise malformed, oversized, dead and stalled
transports, incompatible contracts, process-group cleanup and kill escalation.
The main CLI integration test invokes `wll.cli ticket-mcp-client` in a real
subprocess, discovers all five tools and checks that a read-only principal's
update returns `permission_denied` with exit code `2`.

```bash
PATH="$PWD/.venv/bin:$PATH" python3 -m pytest tests/test_mcp_client.py
PATH="$PWD/.venv/bin:$PATH" python3 -m pytest
PATH="$PWD/.venv/bin:$PATH" python3 -m ruff check .
```

These regressions establish synthetic harness and transport behavior. Measured
LLM first-attempt completion and verified recovery require the frozen research
evaluation protocol.

## Validation recorded on 2026-11-22

The client and existing ticket regression run passed all 308 tests,
including 78 client tests. It included `test_mcp_client`, `test_ticket_cli`,
`test_ticket_mcp`, `test_ticket_tools` and `test_ticket_workflow`. The repository
Ruff check passed.

The main project task subsequently reported passing alias integration checks
for five-tool discovery and permission refusal with exit code `2`.

The completed project-wide pytest run recorded 1,923 passed, one skipped and
10 failures in `test_workflow_api`. Following concurrent corrections to that
test module, its focused run passed all 34 tests.

### Unverified consolidated check

A complete project-wide pytest pass after the concurrent project updates remains
unverified in this client's validation record. The main project task owns that
consolidated check.

## Validation recorded on 2026-11-25

The focused baseline passed 79 tests in 28.29 seconds. New regression tests
reproduced both client entries rejecting the existing server retrieval flags
with argparse's `unrecognized arguments` diagnostic. The client parser,
constructor and fixed launcher now forward those settings to the unchanged
server entry point.

The final focused run passed **120 tests in 42.73 seconds**: 119 client tests and
the existing normal database/MCP CLI integration test. Repository-wide Ruff passed.

```bash
PATH="$PWD/.venv/bin:$PATH" python3 -m pytest \
  tests/test_mcp_client.py \
  tests/test_ticket_cli.py::test_ticket_database_and_mcp_stdio_cli -q --tb=short
PATH="$PWD/.venv/bin:$PATH" python3 -m ruff check .
```

The additional checks cover both client parsers, startup-only configuration,
finite query floors, unchanged default argv and tool schemas, explicit zero
floors, caller-relative paths containing spaces, custom-corpus citations and
context filtering, local rejection of private configuration and synthetic labels,
public business calls and resource closure. A newly authored document fixture
initially used an invalid `content_kind`, causing five startup failures. The
fixture was corrected to the existing `synthetic_product_documentation` kind;
all five affected tests then passed before the final focused run. The server
loader and its safety checks were not changed.

Dense/hybrid transport checks use the real official MCP 2.3.0 session and existing
server/retrieval CLI with a trusted subprocess wrapper that substitutes a
`synthetic_test_double` encoder. They verify cache creation/reuse and both hybrid
query floors through observed results. A controlled 2.1-second query times out
with a 2-second client call budget, remains an infrastructure failure, and
completes with a 3-second budget through either client entry. Both outcomes close
and reap their server process. These results are **harness_only**; no real
embedding, model-download, LLM or GPU calls were made in this integration check.

### Unverified integration work

- Real BGE loading/encoding through the configured, unmodified client launcher
  remains unverified here. Dense/hybrid require the optional dependencies and a
  cache registered to the same corpus/encoder environment. A cold cache build
  may exceed even the bounded setup maximum; prepare it separately.
- Failures inside server-side document/cache/dependency setup remain initialize
  infrastructure errors because the worker terminates and stderr is discarded.
  Use the normal retrieval/cache CLI to diagnose those inputs before launching
  a client. Local client configuration errors retain exit code `2`.
- The CLI retains the 60-second session wall budget; longer controller sessions
  use the existing constructor's bounded `wall_seconds` argument.
- No full pytest suite or frozen workflow/LLM evaluation was run for this change.
  Consolidated checks and experimental claims remain with the main project task.
