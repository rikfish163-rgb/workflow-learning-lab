# vLLM loopback gateway

`wll.vllm_gateway` supplies a Python standard-library HTTP gateway for a
supervisor-owned vLLM worker. The default gateway address is
`127.0.0.1:19001`, with the worker at `127.0.0.1:19002`.
The interface is experimental. The gateway factory can be imported from the
installed wheel outside the checkout, with no optional inference dependencies.
The repository's GPU supervisor and benchmark scripts still run from a checkout.

The supervisor obtains the idle ticket and shared GPU lock, verifies its
registered plan and frozen source, starts the worker, and verifies the actual
loaded-model receipt. It supplies the gateway's fixed model ID, backend
identity, binding digests, and limits after those checks. The supervisor owns
worker lifetime, GPU/process accounting, and persistence of gateway receipts.
New serving registrations include `wll/inference_request.py` in the frozen
source inventory. Historical serving receipts still describe the code that ran;
register a fresh plan to run the updated supervisor.

## Factory and owner lifecycle

The module exports `VLLMGateway`, `make_handler(gateway)`, and
`create_server(gateway, host="127.0.0.1", port=19001)`.
`create_server` returns a `GatewayServer` with bounded, non-daemon HTTP
handlers and the standard `serve_forever`, `shutdown`, and `server_close`
methods.

The constructor accepts these keyword arguments.

| Argument | Contract |
| --- | --- |
| `model_id` | One predeclared selected model ID |
| `backend` | Nonempty JSON-serializable mapping from verified supervisor/worker receipts, copied at construction |
| `plan_sha256` | Independently verified registered-plan digest |
| `source_sha256` | Digest binding the verified source inventory |
| `worker_receipt_sha256` | Digest binding the verified loaded-worker receipt snapshot |
| `upstream_endpoint` | Fixed loopback HTTP endpoint, default `http://127.0.0.1:19002/v1` |
| `max_concurrency` | Positive admitted-request limit, default `4` |
| `request_timeout_seconds` | Finite total chat-request budget, default `180` |
| `socket_timeout_seconds` | Finite client I/O and upstream-connect timeout, default `5` |
| `max_context` | Actual registered worker context limit, default `16384` |
| `max_output_tokens` | Declared output limit from `1` through `min(max_context, 1024)`, default `1024` |

Binding digests are lowercase SHA256 strings. For the existing supervisor's
source inventory mapping, use `wll.protocol.fingerprint(plan["source_sha256"])`.
The same canonical hashing function can bind the verified loaded-worker
receipt dictionary. Store that snapshot with its digest in the private
supervisor record. The gateway uses the supplied trusted identities throughout
its lifetime.

The copied backend includes static `gateway_capabilities` metadata.
`response_format` lists `[{"type": "json_object"}]`, and
`response_format_enforcement` is `"upstream"`. This describes the gateway's
supported forwarding contract. The registered upstream worker implements the
selected decoding mode.

The following construction uses values already verified by the supervisor.
The declared context comes from the registered recipe, including a candidate
registered with a 4096-token context.

```python
import threading

from wll.protocol import fingerprint
from wll.vllm_gateway import VLLMGateway, create_server

gateway = VLLMGateway(
    model_id=plan["model_id"],
    backend=verified_backend,
    plan_sha256=verified_plan_sha256,
    source_sha256=fingerprint(plan["source_sha256"]),
    worker_receipt_sha256=fingerprint(verified_worker_receipt),
    upstream_endpoint="http://127.0.0.1:19002/v1",
    max_concurrency=4,
    request_timeout_seconds=180,
    socket_timeout_seconds=5,
    max_context=plan["recipe"]["max_model_len"],
    max_output_tokens=plan["recipe"]["default_max_output_tokens"],
)
server = create_server(gateway, port=19001)
http_owner = threading.Thread(
    target=server.serve_forever,
    kwargs={"poll_interval": 0.05},
)
http_owner.start()
```

On supervisor shutdown, call `shutdown` from outside the serving thread, then
`server_close` and join the serving thread. `server_close` interrupts captured
upstream sockets, interrupts client sockets, and joins every owned handler.
An upstream connection still being established is bounded by the configured
connect timeout and observes closing immediately after connection establishment.
Health probes have a one-second timeout.

```python
from wll.storage import atomic_json

server.shutdown()
server.server_close()
http_owner.join()
atomic_json(private_output / "gateway-accounting.json", {
    **gateway.health(probe=False),
    "closed_requests": gateway.closed_requests(),
})
```

`gateway.close()` also interrupts active upstream exchanges. The owner performs
the HTTP server shutdown and joins. `make_handler` provides the same request
contract and generation-admission limit for an existing HTTP owner.
`create_server` provides bounded handler creation and client-socket shutdown.

## HTTP and existing clients

`POST /v1/chat/completions` uses `wll.inference_request.validate_request`,
shared with the streaming service. Clients supply the fixed
model, messages, output budget, temperature, seed, and streaming choice.
The supported additional fields are `n=1` and
`stream_options={"include_usage": true|false}` for streaming requests.
An optional `response_format={"type":"json_object"}` selects JSON-object mode
for either nonstream or streaming requests. The gateway first validates the
chat body through the existing streaming validator with `response_format`
removed, then checks that field against the exact supported object.
Every other value, including null or additional object keys, receives HTTP 400
`invalid_response_format`. Requests that omit the field use the existing
generation path.
Undeclared fields, a different model, malformed messages, invalid generation
parameters, and requests exceeding the declared output limit receive HTTP 400
before upstream admission.
The registered upstream worker enforces the tokenized context budget.

The gateway forwards normalized `model`, `messages`, `max_tokens`,
`temperature`, `seed`, `stream`, and `n=1` to the fixed upstream chat route.
It forwards the validated `response_format` object unchanged when supplied.
Upstream connections bypass environment proxies and use direct loopback HTTP.
The gateway requests terminal usage for every upstream stream.
Decoding enforcement belongs to the registered upstream worker. The actor's
tool-schema validation applies to the returned content.

Nonstream JSON preserves the existing `LocalModel` contract, including
`choices[0].message.content`, `usage.prompt_tokens`,
`usage.completion_tokens`, and `format_error` when present. It adds the
trusted `backend`, `generation_seconds`, and
`generation_seconds_scope="gateway_request_roundtrip"`.

`generation_seconds` starts when the gateway enters the parsed chat handler and
ends when it receives and validates the complete upstream JSON response.
It includes request-body receipt, validation, connection establishment,
upstream scheduling, and response receipt. The ledger's streaming equivalent
ends at the received upstream `[DONE]`. Failed exchanges use elapsed time at
closure when a terminal event was unavailable. `request_seconds` also includes
downstream delivery and handler cleanup.

SSE forwards complete upstream frames as they arrive, with normalized line
endings. UTF-8 fragmentation, BOM, comments, LF/CRLF/CR, and multiline data are
supported. Nonempty content records actual first/last upstream receipt times.
The gateway forwards usage-only events to clients that requested `include_usage`
and retains their counts in the ledger for every stream.

Accepted terminal finish reasons are `stop`, `length`, `tool_calls`,
`function_call`, and `content_filter`. The gateway forwards `[DONE]` after
receiving it from upstream with an accepted finish reason. Interrupted or
malformed streams receive a sanitized `event: error` after streaming headers.
The event carries observed usage when available. The response closes after the
error.

The existing `scripts.benchmark_inference_service` normal CLI uses the gateway
directly. Freeze its endpoint at `http://127.0.0.1:19001`, together with the
selected model, approved inputs, and tokenizer receipts.

```bash
python3 -m scripts.benchmark_inference_service run \
  --plan /private/inference/plan.json \
  --plan-sha256 "$INFERENCE_PLAN_SHA256" \
  --output /private/inference/aggregate.json
```

The benchmark client measures its own full request latency and content arrival
times through the gateway. Its token counts come from terminal usage.

## Health, concurrency, and failure accounting

`GET /health` returns HTTP 200 with `ready`, `busy`, `backend`, selected `model`,
plan/source/worker-receipt digests, declared limits, and aggregate `accounting`.
`ready` requires an upstream `/health` response with HTTP 200 and an open
gateway. Probing health makes zero inference requests. `busy` records active
admitted chat requests.

Up to `max_concurrency` requests reach upstream simultaneously, allowing a
four-sequence vLLM worker to batch requests. Additional generation requests
receive HTTP 429 `busy` immediately. The server admits at most
`max_concurrency + 2` HTTP handlers, providing capacity for health and short
rejections. Excess accepted connections receive a bounded HTTP 429 response.
Those connections have ledger kind `http_capacity`, with zero upstream attempts.

Request bodies are bounded to 2,000,000 bytes, upstream JSON to 4,000,000 bytes,
SSE events to 1 MiB, and complete SSE bodies to 16 MiB. Body receipt observes
the request budget and client I/O timeout. Upstream response reads observe
the total request budget. A downstream disconnect becomes observable during
response delivery. A stalled upstream exchange remains bounded by its request
deadline or supervisor shutdown.

Validation and overload outcomes are `rejected`. Other closure outcomes are
`completed`, `failed`, `timeout`, `client_disconnected`, and `closed`.
Each recorded chat request closes one ledger row, including failures before
upstream dispatch. Rows have admission-order request IDs and closure-order
sequence numbers.

| Accounting field | Meaning |
| --- | --- |
| `requests_received`, `closed_requests`, `inflight_requests` | Recorded requests and their closure coverage |
| `admitted_requests`, `active_requests`, `peak_active_requests` | Admitted work and its concurrency |
| `json_constrained_requests` | Requests with a validated JSON-object selection |
| `completed_requests`, `rejected_requests`, `failed_requests` | Closed outcomes, with their sum equal to `closed_requests` |
| `upstream_attempts` | All upstream attempts, including active attempts and connection failures |
| `closed_upstream_attempts` | Upstream attempts whose gateway rows closed |
| `pending_usage_requests` | Upstream attempts whose gateway rows remain open |
| `upstream_responses` | Attempts that received upstream HTTP response headers, including errors |
| `upstream_terminal_responses` | Validated terminal JSON or real SSE `[DONE]` observations |
| `known_prompt_tokens`, `known_completion_tokens`, `known_total_tokens` | Valid observed integer fields for closed upstream attempts |
| `unknown_usage_requests` | Closed upstream attempts with incomplete or invalid final usage |
| `failed_known_completion_tokens` | Observed completion-token costs for failed upstream attempts |
| `context_budget_exceeded_requests` | Closed upstream attempts with an explicit context denial or known prompt plus reserve above the declared context |
| `unknown_context_budget_requests` | Closed upstream attempts with no explicit context denial and insufficient usage to compare prompt plus reserve |
| `accounting_complete` | Every recorded request has a closed row |
| `token_cost_complete` | All upstream attempts are closed with valid complete final usage |
| `status_counts`, `failure_codes`, `client_disconnections` | Closure classifications and observed delivery failures |
| `generation_seconds`, `request_seconds` | Summed closed-request durations with the declared timing scope |

Usage is complete when a terminal JSON, finish, usage-only, or error event
reports three nonnegative integer counters with
`total_tokens = prompt_tokens + completion_tokens`.
The ledger stores one observed usage snapshot per request. Repeated terminal
usage replaces earlier values. Partial usage retains previously observed
integer fields for cost coverage. Inconsistent totals and invalid fields
preserve explicit incomplete coverage.

All known token totals include failed requests. Missing final usage contributes
an unknown cost, even after successful stream completion. Complete request
closure can coexist with incomplete token costs. Content timestamps and
SSE event counts retain their transport meanings.

Nonstream failures return sanitized JSON. Upstream HTTP failures preserve
their error status where applicable, with observed usage retained. Responses
with observed `usage` also include `usage_complete`, preserving partial or invalid
final coverage for `LocalModel` failure accounting. HTTP 400 context-length
failures map to `context_budget_exceeded` for `LocalModel`.
Transport and protocol errors use HTTP 502, and request deadlines use HTTP 504
before streaming headers. Shutdown closes owned exchanges with
`gateway_closed`.

## Private receipts and verification

`gateway.closed_requests()` returns detached metadata-only rows in closure
order. Rows contain identifiers, statuses, sanitized error codes, usage,
coverage, and timings. Messages, generated content, and upstream error text
remain transient transport data. Keep supervisor receipts and approved traces
in the private run directory.

Each row includes `json_constrained`, marking a validated JSON-object request
selection. `requested_max_tokens` records the validated output reserve, and
`max_context` records the declared context. `context_budget_exceeded` is true
for an explicit context denial or known prompt plus reserve above that context.
It is false when known usage fits and no denial occurred, and null when neither
classification is known. A true denial flag does not imply known prompt usage
or complete token cost.

`admitted` and `upstream_attempted` record its execution coverage.
The same row retains observed `usage`, `usage_complete`, `generation_seconds`,
and `request_seconds` across successful, rejected, failed, and timed-out
requests. Validation rejections have zero upstream attempts. Missing terminal
usage on an attempted request retains explicit unknown token coverage.

The ledger is process-local. The supervisor persists its final accounting and
closed rows after joining the HTTP owner. Abrupt process death requires the
supervisor's durable process/request evidence to describe interrupted work.
Unknown final token costs remain visible when upstream completion usage was
unavailable.

The focused suite uses real standard-library loopback CPU servers and the
existing `LocalModel` and benchmark clients. A normal module-CLI subprocess
freezes and runs a `synthetic_cpu` schedule through the gateway. Tests cover
incremental streaming, four simultaneous upstream requests, overload,
validation, usage coverage, malformed responses, disconnects, deadlines,
privacy, and joined handler shutdown. A fresh `python -S` subprocess verifies
the import dependency boundary.
Real CPU HTTP fixtures also verify optional JSON-object forwarding, legacy
requests, exact format validation, validation order, static capabilities, and
known or unknown request costs.

```bash
python3 -m pytest tests/test_vllm_gateway.py -q
python3 -m ruff check wll/vllm_gateway.py tests/test_vllm_gateway.py
```

CPU fixtures verify transport and accounting behavior. The main measurement
task supplies real GPU/backend readiness, numerical validation, and throughput
receipts from the independently registered vLLM service.
