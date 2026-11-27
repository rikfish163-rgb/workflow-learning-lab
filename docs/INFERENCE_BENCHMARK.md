# Inference service benchmark

`scripts/benchmark_inference_service.py` measures an existing loopback
OpenAI-compatible streaming service through `/v1/chat/completions`. Its core
transport, receipt validation, scheduling, and aggregation use the Python
standard library. The optional `tokenize` command imports Transformers inside
the CPU tokenization path.

The local HTTP fixtures establish `synthetic_cpu` / `harness_only` behavior.
An `observed_llm` registration identifies a measurement against an independently
registered model service. Model, backend, hardware, and service receipts belong
with that run's experimental record.

Each request uses `stream=true`, `stream_options={"include_usage": true}`, and
`n=1`, together with the frozen model, messages, output budget, temperature, and
seed. The companion `scripts/career_streaming_service.py` implements this
contract when enabled by the pilot's `--stream` option. It sends role/content
deltas, a finish-reason chunk, a final usage-only chunk with `choices=[]`, and
`[DONE]`. Returned token IDs determine usage, including EOS where generated.

The client opens a fresh connection for each request, bypasses environment
proxies, and follows the fixed loopback route. It calls
`http.client.HTTPResponse.read1()` to consume available bytes while generation
continues. It parses UTF-8 SSE events across arbitrary transport fragmentation,
CRLF/LF/CR delimiters, comments, and multiline data.

## Freeze the inputs

Use operator-approved prompts. Keep test feedback, task solutions, evaluation
assertions, and verifier internals out of model-facing benchmark inputs.
Keep protected AppWorld tasks, traces, and derived solution text out of shared
artifacts. A private prompt file uses this format.

```json
{
  "schema_version": 1,
  "prompts": [
    {
      "prompt_id": "p-0001",
      "messages": [
        {"role": "system", "content": "Answer the user's public question briefly."},
        {"role": "user", "content": "Explain what a database transaction does."}
      ]
    }
  ]
}
```

Prompt IDs identify private entries. Each tokenizer receipt binds the canonical
messages digest, model ID, actual input token count, template options, and
trusted tokenizer provenance. Canonical message hashing reuses
`wll.protocol.fingerprint`, which hashes
`json.dumps(messages, sort_keys=True, ensure_ascii=False).encode()`.

The template applies `add_generation_prompt=true`, `enable_thinking=false`,
and `tokenize=false`, followed by encoding with `add_special_tokens=false`.
The service's `tokenizer_receipt(messages, tokenizer=..., model_id=...,
provenance=...)` function and this client's optional CPU path produce the same
per-message receipt schema.

The receipt file contains `schema_version=1`, `model_id`, `prompts_sha256`,
`tokenization_seconds`, and a `receipts` object mapping prompt IDs to those
receipts. Each receipt contains `schema_version`, `model_id`,
`messages_sha256`, `input_tokens`, `template`, `tokenizer_provenance`,
`tokenizer_provenance_sha256`, and `receipt_sha256`. Its receipt digest hashes
the receipt before adding `receipt_sha256`. All prompts use one frozen
tokenizer provenance identity.

Trust in token lengths comes from the tokenizer operation that produced the
receipts and the independently supplied receipt-file digest. The optional
command consumes the existing model-assets manifest and its recorded digest.
It checks the tokenizer files against that manifest before and after counting.
CPU visibility must be explicitly empty. Tokenizer loading uses
`local_files_only=true` and `trust_remote_code=false`.

```bash
CUDA_VISIBLE_DEVICES="" python3 -m scripts.benchmark_inference_service tokenize \
  --prompts /private/inference/prompts.json \
  --assets /private/pilot/assets.json \
  --assets-sha256 "$ASSETS_RECEIPT_SHA256" \
  --model-id "$MODEL_ID" \
  --output /private/inference/token-receipts.json
```

`tokenize` prints only the output file's SHA256. Supply that independently
recorded value to `prepare`.

```bash
python3 -m scripts.benchmark_inference_service prepare \
  --prompts /private/inference/prompts.json \
  --receipts /private/inference/token-receipts.json \
  --receipts-sha256 "$TOKEN_RECEIPTS_SHA256" \
  --endpoint http://127.0.0.1:19001 \
  --model-id "$MODEL_ID" \
  --evidence-kind observed_llm \
  --concurrency 1 2 4 \
  --repetitions 5 \
  --warmup-repetitions 1 \
  --bucket-upper-bounds 128 512 2048 8192 \
  --max-tokens 128 \
  --temperature 0 \
  --seed 17 \
  --timeout-seconds 90 \
  --output /private/inference/plan.json
```

Preparation makes zero inference requests. It freezes the input-file and receipt
identities, prompt identities and lengths, length buckets, concurrency levels,
repetitions, warmup repetitions, generation settings, endpoint, and client
source identity. The new plan is created exclusively with mode `0600`.
Preparation prints its file digest.

## Run the frozen schedule

```bash
python3 -m scripts.benchmark_inference_service run \
  --plan /private/inference/plan.json \
  --plan-sha256 "$INFERENCE_PLAN_SHA256" \
  --output /private/inference/aggregate.json
```

The runner verifies the plan, client source, private inputs, and tokenizer
receipts, then serializes every request body before warmup. Inputs stay fixed
through the run. A fresh output path preserves earlier measurements.

Load is closed-loop with at most the configured number of active client
workers. Levels run in the registered order. At each level, populated length
buckets run in ascending order, with warmup followed by measurement. Within a
phase, repetition order encloses sorted prompt-ID order. Every prompt receives
the configured number of requests for that phase and load. Failed requests
consume their repetition. The client performs zero automatic retries.

Each bucket/load result records its requested concurrency and observed peak
concurrency. The latter counts overlapping client request intervals. A phase
with fewer scheduled requests can reach only that smaller load.

## Service state and warmup

Warmup repetitions define the client request schedule. The main task's service
startup and request-history receipts establish the initial model/cache state.
A first-request cold measurement uses one frozen prompt against a newly ready
service with zero earlier inference requests. The pilot records model-loading
time in its service receipt. Client timing starts when that inference request
begins.

| Measurement configuration | Warmup repetitions | Measurement repetitions | Concurrency |
| --- | --- | --- | --- |
| First request on a receipt-qualified cold service, one prompt | `0` | `1` | `1` |
| Warm concurrency schedule, matching the preparation example | `1` | `5` | `1 2 4` |

Use `--warmup-repetitions`, `--repetitions`, and `--concurrency` to freeze these
values during `prepare`. A cold configuration has one request and one sample
in its populated bucket. Independent cold repetitions require independently
initialized service states supplied by the main task. Warmup outcomes and
usage coverage accompany the warm measurement. Model/cache state can carry
between successive buckets and concurrency levels in one service run.

## Concurrent requests and generation admission

The main measurement task reported HTTP 409 `busy` responses during the
2026-11-22 base `warm001` run at requested concurrency two and four. It reported
completion of the concurrency-one requests in both populated buckets. The
frozen companion service acquires its generation lock with `blocking=False`.
An occupied lock rejects an additional request, giving this backend one
admitted model generation at a time.

Requested concurrency counts configured client workers.
`observed_peak_concurrency` counts overlapping client request intervals,
including rejected requests. Service accounting establishes generation
admission and execution counts. Report the requested load, observed request
peak, generation counts, and recorded backend together.

The registered synthetic prompts have actual input lengths of 127 and 2048
tokens, with one prompt in each populated bucket. Both schedules use requested
concurrency `[1, 2, 4]`, one warmup repetition, `max_tokens=128`,
`temperature=0.0`, `seed=17`, and a 90-second request timeout. The `warm002`
protocol registers six measurement repetitions before its model requests.

| Schedule per model | Measurement requests per bucket/load | Warmup requests per bucket/load | Total measurement requests | Total warmup requests |
| --- | --- | --- | --- | --- |
| `warm001`, three measurement repetitions | 3 | 1 | 18 | 6 |
| `warm002`, six measurement repetitions | 6 | 1 | 36 | 6 |

The `warm001` concurrency-four measurement phase has a request-concurrency
upper bound of three. Each `warm002` measurement phase has six scheduled
requests, supplying enough work for four client workers. Actual request peak
comes from the measured overlap timestamps. Each warmup phase has one request
and a request-concurrency upper bound of one. The service's generation lock
continues to govern admission during all these phases.

Each bucket/load/phase reports its own scheduled, started, completed, failed,
not-started, and unaccounted denominators. An HTTP 409 contributes a failed
started request, its latency, its HTTP status count, and its usage coverage.
A response without complete terminal usage contributes to `unknown_requests`.
Any known usage remains in the cost totals. Completed requests per second
divide completed responses by the full phase wall time. Known output tokens
per second divide reported output tokens by that same wall time, including
dispatch, rejected and failed outcomes, and worker draining.

Each phase retains its latency and TTFT sample denominators and its eligible
usage-based estimated TPOT sample count. The original `warm001` results
contribute all 18 scheduled measurement requests and six scheduled warmup
requests to cumulative cost accounting. The `warm002` results carry their own
plan identity and phase denominators.

## Metrics and denominators

All timing uses a monotonic clock. Request timing starts in the active worker
before connection establishment and includes sending the request, headers,
stream receipt, and connection cleanup. Client queue waiting precedes this
interval. Phase wall time includes dispatch, worker scheduling, all request
outcomes, and draining the workers.

| Field | Measurement and denominator |
| --- | --- |
| `latency_seconds` | Total request latency for every started request, including failures |
| `completed_latency_seconds` | Total latency for completed protocol responses |
| `ttft_seconds` | Start to the first nonempty string in `choices[0].delta.content`, across all requests with observed content |
| `completed_ttft_seconds` | TTFT for completed responses with observed content |
| `output_tokens` | Reported `usage.completion_tokens`, with explicit known/missing coverage |
| `usage_estimated_tpot_seconds` | `(last_content_time - first_content_time) / (usage.completion_tokens - 1)` for eligible requests |
| `completed_requests_per_second` | Completed responses divided by the phase wall time |
| `known_output_tokens_per_second` | Known reported output tokens, including failed requests, divided by phase wall time |
| `completed_known_output_tokens_per_second` | Known output tokens from completed responses divided by phase wall time |

The TPOT field is explicitly a usage-based estimate. Eligibility requires a
completed response, valid complete final usage, more than one output token,
and at least two nonempty content deltas. Stream chunk boundaries provide
content timestamps. Token counts come from usage. Multiple content events
received together can have a zero observed span, which has its own aggregate
counter. Single-content-event responses have their own counter and contribute
zero TPOT samples. Usage can include EOS, reasoning, or other generated tokens
according to the service's accounting.

Every distribution reports `samples`, `unknown`, `p50`, and `p95`. Quantiles use
linear interpolation at `(n - 1) * quantile`. Empty distributions contain
JSON null percentiles. TTFT excludes role-only, empty-content, usage-only, and
keepalive events. Failed responses with visible content contribute observed
TTFT to the all-started distribution. Completed distributions retain their own
denominators.

## Failure, usage, and privacy accounting

Request counters include scheduled, started, completed, failed, not-started, and
unaccounted requests. A completed protocol response has an accepted
finish reason and `[DONE]`, with valid event structure and matching model/input
token identities. `stop`, `length`, `tool_calls`, `function_call`, and
`content_filter` are terminal protocol reasons. A run's `completed` status
records exhaustion of its schedule. Per-request counters describe the observed
response outcomes.

HTTP failures, JSON responses to a streaming request, explicit SSE errors,
malformed events, unknown finish reasons, truncated bodies, missing terminal
markers, timeouts, and connection failures are counted. They remain inference
infrastructure/protocol outcomes in this benchmark. Error-body text and
generated text stay in transient parser memory.

Complete usage requires three nonnegative integer counters with
`total_tokens = prompt_tokens + completion_tokens`, received in a terminal
usage/finish/error event or a terminal JSON response. An early cumulative
snapshot remains partial until terminal usage arrives. Later snapshots replace
earlier snapshots. Null usage events preserve the latest observed counters.
Missing, partial, and invalid usage contribute to the unknown-usage denominator.
Known integer fields remain in cost aggregates, including usage received on a
failed response. A mismatch against the frozen prompt length records a
protocol failure with its reported usage retained.

`complete_all_started`, `complete_all_scheduled`, field coverage, and failed
requests' known output tokens accompany throughput. Partial-coverage token
throughput reflects the reported known portion. Warmup and measurement have
separate results and totals. Validation time, tokenizer time, and full run wall
time remain visible alongside phase/request timing.

Reports contain only configuration, aggregate provenance identities, counters,
coverage, and distributions. They omit prompt IDs, message hashes, file paths,
prompt text, response text, SSE records, and server error details. Reports and
generated receipts use mode `0600`.

The output is checkpointed before and after every phase. A phase underway marks
its scheduled requests as unaccounted until its results are collected.
Keyboard interruption cancels queued requests, drains active requests within
their timeouts, and records started outcomes and not-started requests. A hard
process termination leaves a running checkpoint with an explicit unaccounted
denominator. Preserve that incomplete record when accounting for the attempt.

## Local verification

The focused suite uses a real loopback CPU HTTP server with chunked SSE.
A gated test waits for the client's first-content observation before allowing
the server to send the remaining response. It also covers HTTP/1.0
close-delimited streaming used by the companion service. Normal module-CLI
subprocess tests execute `prepare` and `run` with warmup repetitions of zero
and one, frozen token buckets, and concurrency levels one and two.
Additional fixtures exercise
fragmented UTF-8, multiline/CRLF events, final usage, HTTP failures, stream
errors, aborts, deadlines, fixed concurrent loads, interrupted scheduling,
frozen-input validation, privacy, and deterministic metric arithmetic.

```bash
python3 -m pytest tests/test_benchmark_inference_service.py -q
python3 -m pytest
python3 -m ruff check .
```

Use the repository virtual environment for the installed development tools.
These checks establish harness behavior. Real LLM timings and throughput are
reported from separately recorded service runs, with their hardware/backend
identity and all observed failures and missing usage.
