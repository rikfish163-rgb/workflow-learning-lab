# Document retrieval

The sidecar provides BM25, CPU BGE cosine retrieval, and reciprocal rank fusion
over curated product references. It reuses `Document`, `RetrievalHit`,
`RetrievalResult`, and `BM25Index` from `wll/document_retrieval.py`.
`wll/vector_retrieval.py` and `wll/retrieval_evaluation.py` import only the
standard library at startup.

The included corpus has 13 synthetic English reference units, including two
dated versions of the pagination reference. Its facts are drawn from the
existing synthetic TicketDesk product documentation. The development set has
16 answerable queries and 6 unanswerable queries. Three unanswerable queries
cover unsupported topics and three cover inapplicable context, date, or
version. The JSON files freeze query IDs, scenario membership, seed 0, and the
complete document corpus identity before measurement.

The two synthetic fixtures `data/ticket-retrieval-documents.json` and
`data/ticket-retrieval-dev-queries.json` are included with the repository.
The `data/*` ignore rule explicitly allows these two fixture paths.

## Optional CPU environment

Use an independent environment for the pinned embedding dependencies.

```bash
python3 -m venv /tmp/wll-retrieval-env
/tmp/wll-retrieval-env/bin/python3 -m pip install -r requirements/retrieval.txt
```

`BGEEncoder` uses `BAAI/bge-small-en-v1.5` at immutable commit
`5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`, with sentence-transformers 5.1.1,
Transformers 4.56.2, and the PyTorch 2.8.0 CPU wheel in the reproducible optional
environment. Compatible existing sentence-transformers environments can also
load this model. The encoder records the actual installed implementation
versions in its cache identity, and a version change requires a new cache.
Both construction and
encoding explicitly use `device="cpu"`, float32, and normalized embeddings.
Remote model code is disabled and weights load through safetensors.

Queries receive BGE's English retrieval instruction. Documents receive their
original text without an instruction. The model produces 384-dimensional
vectors and truncates at 512 tokenizer tokens. Corpus units should fit within
that limit. This model choice makes the included English development corpus
usable on CPU. Chinese semantic retrieval has no measured validation here.
The model card documents its query instruction and pooling configuration.
[BGE model card](https://huggingface.co/BAAI/bge-small-en-v1.5)

## Cache and retrieval

```bash
/tmp/wll-retrieval-env/bin/python3 -m wll.vector_retrieval cache \
  --documents data/ticket-retrieval-documents.json \
  --cache /tmp/ticket-retrieval-bge-v1.json

/tmp/wll-retrieval-env/bin/python3 -m wll.vector_retrieval search \
  --documents data/ticket-retrieval-documents.json \
  --cache /tmp/ticket-retrieval-bge-v1.json \
  --algorithm hybrid \
  --query 'Which fields does ticket_readback return?' \
  --context '{"product":"ticketdesk","api_version":"v1"}' \
  --as-of 2026-11-22
```

The JSON vector cache binds every document's text hash, source, version,
content kind, applicability conditions, and validity dates through the BM25
corpus identity. It also binds the encoder identity, instruction,
normalization, dimensions, truncation limit, and pinned implementation.
Document order is canonical by document ID and version. The cache fingerprint
checks the vectors and metadata before reuse, avoiding another embedding pass
to detect an altered artifact.

Creation writes and fsyncs a temporary file, then publishes with an exclusive
hard link. A matching existing cache is validated and reused. A mismatched or
corrupt cache raises an error. A concurrent publication is reloaded and
validated. A new corpus or model identity requires a new cache path.
The serialized cache stores metadata and vectors.

Search requires explicit observable `context` and `as_of`. Applicability
conditions use exact AND matches. `valid_from` is inclusive and `expires_at`
is exclusive. Optional `sources` and `versions` are exact allowlists. `None`
allows every source or version, and an empty collection excludes all.
The CLI exposes repeatable `--source` and `--version` arguments.

BM25 recomputes statistics over the filtered corpus. Dense retrieval ranks
cosine similarities meeting the inclusive `min_similarity` threshold, whose
default is 0.0. Hybrid retrieval fuses all eligible BM25 and accepted dense
candidates using `sum(1 / (60 + rank))` with one-based ranks. The configuration
parameters accept settings frozen before measurement. Optimizing the
similarity threshold, RRF constant, `top_k`, BM25 parameters, or citation
budgets requires a separately frozen training-query split. Each document version contributes once per ranking, and ties
use document ID followed by version. The dense threshold applies to dense
candidates. A positive BM25 match remains eligible in hybrid retrieval.

Hybrid search also accepts an optional `min_query_score`, exposed by both
module CLIs as `--min-query-score`. It checks the highest fused RRF score
before citation budgeting. A score below the configured floor returns an
empty `RetrievalResult` with zero context usage. Equality is accepted.
An accepted query passes its entire fused ranking to the existing citation
renderer.

An enabled query floor is supported only for hybrid search and must be
finite. Its registration includes `min_query_score` and
`query_threshold_scope="whole_query"`. The dense candidate setting keeps
its existing `threshold_scope="dense_candidates_only"`. The default
`min_query_score=None` uses the legacy registration and cache contracts.
`DocumentRetriever`, `create_retriever`, and `run_development_evaluation`
accept the optional Python argument.

Final context uses the existing JSON provenance header and original whole
quote. `top_k`, character limits, and complete-context token limits apply
after ranking or fusion. An oversized citation is skipped so a later one can
fit. The default token counter counts UTF-8 bytes, including headers and
separators. Callers with a model tokenizer can construct `DocumentRetriever`
with a `BM25Index` using its existing custom token counter contract.

The following functions are callable from Python.

```python
from datetime import date

from wll.vector_retrieval import create_retriever, load_documents

documents = load_documents("data/ticket-retrieval-documents.json")
retriever = create_retriever(
    documents,
    algorithm="hybrid",
    cache_path="/tmp/ticket-retrieval-bge-v1.json",
    top_k=5,
)
result = retriever.search(
    "Which fields does ticket_readback return?",
    context={"product": "ticketdesk", "api_version": "v1"},
    as_of=date(2026, 11, 22),
)
registration = retriever.registration()
```

`build_vector_cache` and `load_vector_cache` expose cache creation and
verification separately. `load_vector_cache` defaults to the current BGE
environment identity, using package metadata without importing the model
libraries. Its explicit `spec` argument supports verification against an
already registered encoder identity. The default `create_retriever` algorithm is BM25 and
its path requires the standard library only.

## Ticket MCP entry

`ticket-mcp` defaults to the built-in product corpus and `BM25Index`.
Its server-only options select a document corpus, retrieval method, vector
cache, and the two hybrid query floors. `create_server(index=...)` accepts
`BM25Index` or `DocumentRetriever` and transports their existing search results
and registration fingerprint. The five public tool schemas use the existing
JSON response envelope.

Install MCP in the retrieval environment and use a database prepared by
`ticket-init` from declared synthetic records.

```bash
/tmp/wll-retrieval-env/bin/python3 -m pip install -e '.[mcp]'

CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
/tmp/wll-retrieval-env/bin/python3 -m wll.cli ticket-mcp \
  --database /tmp/tickets.sqlite --tenant demo --permissions ticket:read \
  --as-of 2026-11-22 \
  --documents data/ticket-retrieval-documents.json \
  --retrieval-method hybrid --vector-cache /tmp/ticket-retrieval-bge-v1.json \
  --min-query-score 0.032 --minimum-dense-score 0.614
```

An MCP stdio client starts this command and calls `document_search` with
`{"query": "Which fields does ticket_readback return?"}`. Context, date,
retrieval settings, and tenant authorization are fixed at server startup.
Dense and hybrid load the optional CPU embedding libraries when encoding an
eligible query. `ticket-mcp-client` accepts the same corpus, method, vector-cache and hybrid
query-floor settings. Its default remains the built-in BM25 configuration.
The client resolves corpus, cache and `HF_HOME` paths in the caller's workspace
and forwards only the cache/offline and CPU-thread settings needed by the
optional encoder. See [MCP client configuration](MCP_CLIENT.md#server-retrieval-configuration).

The engineering smoke in
`output/career-strengthening-20261122-001/retrieval-mcp-smoke-001` used the
ordinary CLI and official MCP 2.3.0 stdio client with three recorded genuine
CPU BGE query vectors. It observed the answerable query's citation, an empty
weather result, and the remaining unsupported currency-exchange citations.
Ignored startup instrumentation supplied those vectors and audited factory
registration. Its timings cover cached-vector retrieval and transport.
The existing four-arm workflow comparison uses its frozen BM25 configuration.
The smoke establishes the configured MCP engineering entry.

## Development evaluation

```bash
python3 -m wll.retrieval_evaluation \
  --documents data/ticket-retrieval-documents.json \
  --queries data/ticket-retrieval-dev-queries.json \
  --algorithm bm25

/tmp/wll-retrieval-env/bin/python3 -m wll.retrieval_evaluation \
  --documents data/ticket-retrieval-documents.json \
  --queries data/ticket-retrieval-dev-queries.json \
  --cache /tmp/ticket-retrieval-bge-v1.json \
  --algorithm dense

/tmp/wll-retrieval-env/bin/python3 -m wll.retrieval_evaluation \
  --documents data/ticket-retrieval-documents.json \
  --queries data/ticket-retrieval-dev-queries.json \
  --cache /tmp/ticket-retrieval-bge-v1.json \
  --algorithm hybrid
```

`run_development_evaluation` accepts the same paths and configuration in
Python. `evaluate_retrieval` accepts a retriever and a frozen
`DevelopmentQuerySet`. Reports contain corpus, model, cache, and development
set identities, scenario membership, configuration, per-query outcomes, and
timings. Their `measurement_kind` is
`development_only_synthetic_document_retrieval`.

Recall@k is the mean fraction of gold document versions retrieved among the
first k retained citations. MRR uses the first gold in the complete retained
ranking. MRR@k uses the first gold among the first k citations. Support@k is the fraction of answerable queries
with at least one gold citation. Full support@k requires every gold citation.
These four metrics use the answerable-query denominator. Support measures
reference coverage. Generated answers and workflow completion require their
own evaluation.

The evaluator validates gold eligibility and metric cutoffs before optional
embedding setup. The unanswerable denominator has its own abstention count and rate, plus the
count and rate of queries returning unsupported citations. Answerable
abstentions are also reported. An empty denominator yields `null`.
Retrieval failures remain in the admitted denominators with zero positive
credit and an explicit error count. An errored retrieval has no abstention
credit. Failed query timings remain in the latency distribution.

Timing includes input loading, index setup, query retrieval, validation,
scoring and reporting, and the complete run. Index setup includes document
embedding on a cache miss. Query retrieval includes lazy model loading when
needed. Reports also count returned documents and complete-context tokens
and characters. These measurements contain no LLM generation or AppWorld
execution.

Gold references are loaded only by `wll/retrieval_evaluation.py`. Its
`search_inputs()` allowlist passes query text, observed context, date, and
source/version filters to the retriever. Gold labels, answerability,
scenario IDs, and query IDs stay in evaluation. The document loader rejects
evaluation-shaped records and extra fields. This synthetic set is development
material and must stay outside policy prompts, experience records, training
exports, and retrieval indexes. Threshold changes belong to a recorded
training-query protocol. Freeze training-query membership, IDs, labels, and
seeds before mining or tuning, then freeze the selected retrieval settings
before development or held-out measurement. The bundled 22 development
queries and their feedback remain on the evaluation side. Held-out workflow
outcomes require their own frozen evaluation.

## Training threshold calibration

`data/ticket-retrieval-training-documents.json` contains 14 synthetic citation
units derived from the public schemas for `ticket_get`, `ticket_update`,
`ticket_readback`, `business_query`, and `document_search`. The units describe
required arguments, enums, identifier formats, JSON object constraints, and
public output envelopes. The source snapshot contains tool names,
`inputSchema`, and `outputSchema`.

`data/ticket-retrieval-training-queries.json` freezes 32 answerable and 8
unanswerable queries with seed 0. It records each query's family and
calibration role, the public schema identity, the document corpus identity,
and the selection protocol. Training families cover required parameters,
status and priority enums, request ID formats, request objects, and public
result shapes. The partition records the original development set as
evaluation and score-diagnosis material.

The protocol was frozen on 2026-11-23 before embedding measurement. Its
candidate grid is 0.000 through 0.033 in increments of 0.001. Selection first
requires 32/32 answerable support@5 and Recall@5 of 1.0. Among qualifying
candidates it maximizes abstentions over the eight unanswerable training
queries, then chooses the larger query floor. A selection failure is
recorded when every candidate fails the required answerable coverage.

Training calibration uses the pinned CPU BGE encoder offline, RRF constant
60, dense candidate floor 0.0, `top_k=5`, and the existing context budgets.
The selected query floor is frozen before evaluating the original 22
development queries through the normal API. The ignored receipt
`output/retrieval-training-calibration-001.json` records the frozen protocol,
membership, costs, selection state, and measurement provenance.

The earlier `output/retrieval-dev-calibration-001.json` records a posthoc
development diagnosis of the 0.032 query floor. Development labels informed
that diagnosis. Project candidate selection uses the training protocol above.
The original threshold-0.0 measurements provide the comparison baseline.

## Observed development measurements

On 2026-11-22, one local CPU run per algorithm used Python 3.12.7 and the
optional requirements environment above. `OMP_NUM_THREADS`,
`MKL_NUM_THREADS`, and `OPENBLAS_NUM_THREADS` were each set to 1.
Configuration used `top_k=5`, `max_tokens=2048` with the UTF-8 byte counter,
`max_chars=8000`, `min_similarity=0.0`, and `rrf_constant=60`.
The answerable denominator was 16 and the unanswerable denominator was 6.

| Algorithm | Recall@1 | Recall@3 | Recall@5 | MRR | Supported@1 | Unanswerable abstentions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.90625 | 0.96875 | 1.00000 | 0.96875 | 15/16 | 3/6 |
| Dense BGE | 0.90625 | 1.00000 | 1.00000 | 0.96875 | 15/16 | 3/6 |
| Hybrid RRF | 0.96875 | 1.00000 | 1.00000 | 1.00000 | 16/16 | 3/6 |

Each algorithm had support@5 of 16/16, answerable abstentions of 0/16, and
retrieval errors of 0/22. All three unsupported-topic queries returned
unsupported citations under every algorithm. The three queries with
inapplicable context, date, or version returned empty citations.
These observations measure synthetic development reference retrieval.
Held-out workflow completion belongs to the main experiment's frozen
evaluation protocol.

| Algorithm | Index setup, s | Query total, s | Query mean, ms | Query p50, ms | Query p95, ms | Query max, ms | Run total, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.00128 | 0.00626 | 0.285 | 0.338 | 0.449 | 0.502 | 0.01008 |
| Dense BGE | 45.15083 | 0.41170 | 18.714 | 20.587 | 25.257 | 25.348 | 45.56487 |
| Hybrid RRF | 0.01244 | 6.39493 | 290.679 | 20.805 | 25.787 | 6017.285 | 6.40950 |

The dense run created the vector cache, including model download/loading and
document encoding in index setup. The hybrid run reused that cache and loaded
the model lazily in its first query. Its maximum query time includes that
startup work. Query statistics include all 22 admitted queries, including
the three queries excluded by filters. BM25 returned 80 citations and counted
26,132 context bytes. Dense returned 83 citations and counted 27,276 context
bytes. Hybrid returned 83 citations and counted 27,283 context bytes.

The observed development-set identity was
`3a9d7c5c0dc250c758dc03e647997cfef049f962c3700a743d187e90c5b70f3f`.
The shared dense/hybrid cache identity was
`ded74d2f1e62fb936c8855f7df3ac025fc82a26357b23d3c58c98cad55c4e5c4`.
Both runs recorded the same pinned BGE model revision and installed
implementation versions. The report files contain each query's timing,
retained document IDs, metrics, and error status.

## Verification and unresolved issues

Targeted CPU tests use explicitly labeled synthetic embedding doubles to
exercise cache, filter, fusion, budget, and metric contracts. Their outcomes
establish harness behavior. All 82 targeted tests passed in the core
environment and in the optional environment with pytest 8.3.5. Real BGE
measurements above used the normal development evaluation entry point.

On 2026-11-23, the expanded query-acceptance and training-fixture checks passed
all 99 targeted tests in the core environment and the restored optional CPU
environment. The optional environment used pytest 8.3.5. These checks cover
legacy registration fingerprints, whole-query rejection, equality at the
floor, pre-budget acceptance, factory and CLI propagation, and frozen
training membership.

The default similarity threshold is a configuration value without a
calibration claim. Future threshold optimization requires separately frozen
training queries. The current development measurements use the frozen
0.0 similarity threshold, RRF constant 60, and `top_k=5`.
A dense retriever can return unrelated positive-cosine
candidates. Hybrid BM25 matches can also retrieve unsupported references for
unanswerable queries. The development report retains these weaker outcomes
with the unanswerable denominator visible.

Validation commands follow the project convention.

```bash
python3 -m pytest tests/test_vector_retrieval.py tests/test_retrieval_evaluation.py
python3 -m pytest
python3 -m ruff check .
```

## Observed training-selected query floor

The 2026-11-23 training protocol selected `min_query_score=0.032` from its
34-point grid. Training documents and query membership were frozen at
09:31:29 UTC+8. The selected configuration was frozen at 09:56:02 UTC+8,
before the development evaluation. Selection used only the training metrics
and the predeclared coverage, abstention, and larger-floor ordering.

The restored local CPU environment used Python 3.12.7, Unicode database
15.0.0, and the registered BGE model and package versions. The original
development document cache was reused. A same-environment baseline with
`min_query_score=None` reproduced the original hybrid registration, rankings,
and aggregate metrics. Its baseline and selected evaluations reused the
same newly recorded real BGE query vectors.

| Cohort and query floor | Answerable support@5 | Recall@5 | MRR | Unanswerable abstentions | Unsupported returns |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training, 0.000 | 32/32 | 1.00000 | 0.87500 | 0/8 | 8/8 |
| Training, selected 0.032 | 32/32 | 1.00000 | 0.87500 | 1/8 | 7/8 |
| Development, same-environment `None` | 16/16 | 1.00000 | 1.00000 | 3/6 | 3/6 |
| Development, selected 0.032 | 16/16 | 1.00000 | 1.00000 | 4/6 | 2/6 |

The training floor still returned unsupported citations for seven of eight
negative queries. Training support@1 was 24/32. The selected development
floor still returned citations for the weather and currency-exchange
queries, `dev-unanswerable-semantic-001` and
`dev-unanswerable-semantic-002`. Answerable queries with no gold citation at
five numbered 0/32 in training and 0/16 in development. These measurements
cover the two frozen synthetic retrieval cohorts.

Dependency restoration used cached artifacts for 35 packages and took
39.40 seconds. Restoring the same pinned BGE revision downloaded 11 model
files with a combined payload of 134,505,940 bytes and took 49.44 seconds.
An earlier initialization failure caused by the missing optional environment
is recorded as an infrastructure error. Recorded model encoding comprised
one 14-document call and 59 query calls, with 40 training queries and 19
applicable development queries. Encoding took 2.90 seconds. The measurement
program took 4.15 seconds, including the 34-point training grid and
development checks. LLM and GPU call counts were both zero.

The training grid performed 1,360 cached-query retrievals. The paired
development baseline and selected evaluations performed 38 query-vector
lookups. Each development evaluation also admitted the three queries
excluded by context, date, or version filters.

| Development execution | Evaluation total, s | Retrieval total, s | Mean query, ms | p95 query, ms |
| --- | ---: | ---: | ---: | ---: |
| Normal selected CLI, including BGE query encoding | 0.30795 | 0.30694 | 13.95188 | 15.83782 |
| Cached-vector baseline `None` | 0.01065 | 0.00980 | 0.44557 | 0.59698 |
| Cached-vector selected 0.032 | 0.01362 | 0.00987 | 0.44882 | 0.59802 |

The ordinary `wll.retrieval_evaluation` CLI produced the selected result.
The paired cached-vector timings cover native filtering, ranking, fusion,
acceptance, and citation rendering. Their query-encoding cost is recorded
separately above. The receipt includes every grid point, all cohort
denominators, remaining false positives, query vectors, source hashes,
runtime identity, and preparation costs.

```bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
HF_HOME=output/retrieval-model-cache-001 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
.venv-retrieval/bin/python3 -m wll.retrieval_evaluation \
  --documents data/ticket-retrieval-documents.json \
  --queries data/ticket-retrieval-dev-queries.json \
  --cache output/career-strengthening-20261122-001/retrieval/bge-vector-cache.json \
  --algorithm hybrid --min-query-score 0.032 \
  --min-similarity 0.0 --rrf-constant 60 --top-k 5 \
  --max-tokens 2048 --max-chars 8000
```

## Dense cosine confidence for query acceptance

`DocumentRetriever` and `create_retriever` accept the optional
`minimum_dense_score` parameter for hybrid retrieval. Its default is `None`,
which uses the existing registration and result contract. An enabled floor
must be a finite number in `[-1, 1]`.

Confidence is the maximum genuine cosine score over documents eligible for
the query's context, date, source allowlist, and version allowlist. The query
is accepted when this score is greater than or equal to the configured floor.
This decision precedes the dense candidate cutoff, fusion, and citation
budget. A rejected query returns the established empty `RetrievalResult`.
When `min_query_score` is also configured, both query floors must pass.
`min_similarity` specifies the dense candidate cutoff.

Enabled registration records `minimum_dense_score`,
`dense_confidence_threshold_scope="whole_query"`, and
`dense_confidence_score="maximum_cosine_over_eligible_documents"`.
The search and development evaluation CLIs accept
`--minimum-dense-score`. `run_development_evaluation` forwards the same
parameter through the factory.

## Observed training-selected dense confidence floor

Protocol `retrieval-dense-confidence-001` was frozen at 12:00:41 UTC+8 on
2026-11-23. It reused the frozen 14-document public-schema training corpus,
32 answerable and eight unanswerable training queries, and seed 0. Its grid
covered `0.000` through `1.000` in steps of `0.001`, giving 1,001 candidates.
Its base configuration used the RRF query floor `0.032`, with RRF constant 60,
`min_similarity=0.0`, and `top_k=5`.

Selection first required answerable support@5 of 32/32 and Recall@5 of 1.0,
then maximized unanswerable abstentions, then selected the larger dense
confidence floor. The training-selected value `0.614` was frozen at
12:17:14 UTC+8 before development reevaluation. All 615 coverage-preserving
grid candidates were considered. The original development queries retained
their evaluation role and their disclosed history of score diagnosis.

| Cohort and dense confidence floor | Answerable support@5 | Recall@5 | MRR | Unanswerable abstentions | Unsupported returns |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training, `None`, RRF floor 0.032 | 32/32 | 1.00000 | 0.87500 | 1/8 | 7/8 |
| Training, selected 0.614 | 32/32 | 1.00000 | 0.87500 | 3/8 | 5/8 |
| Development, `None`, RRF floor 0.032 | 16/16 | 1.00000 | 1.00000 | 4/6 | 2/6 |
| Development, selected 0.614 | 16/16 | 1.00000 | 1.00000 | 5/6 | 1/6 |
| Training, measured 0.741 | 29/32 | 0.90625 | 0.79688 | 8/8 | 0/8 |

The lowest answerable training maximum cosine was `0.6145918303753233`.
The five remaining unsupported training queries had maximum cosines from
`0.6602153155137779` through `0.740263800080657`. This overlap limited
coverage-preserving threshold selection. The first grid point with zero
unsupported training returns was `0.741`, with three answerable abstentions.
Their IDs were `train-schema-answerable-027`, `029`, and `030`.
The selected floor's remaining training false positives were
`train-schema-unanswerable-001` through `005`. Training support@1 was
24/32, and selected answerable false negatives at five were 0/32.

Development's weather query had maximum cosine `0.4836317126439542` and
abstained with the selected floor. The currency-exchange query,
`dev-unanswerable-semantic-002`, had maximum cosine
`0.6358644066269735` and still returned unsupported citations. Its nearest
references described ticket updates and readback auditing. The existing RRF
query floor also rejected the archived-record retention query. Selected
development answerable false negatives at five were 0/16. These outcomes
cover the frozen synthetic retrieval cohorts.

This run used the previously recorded real CPU BGE document and query vectors
with the registered model identity. Python was 3.12.7 and the Unicode database
was 15.0.0. Training performed 40,120 retrieval calls, including its baseline,
1,001-point grid, and selected verification. Development performed 66
retrieval calls across the same-environment baseline, normal CLI, and API
verification. Nine development calls ended through eligibility filtering.
Retrieval query-vector lookups numbered 40,120 for training and 57 for
development. The run made zero new embedding, model-download, LLM, and GPU
calls.

The measurement program took 23.54293 seconds, including 23.36574 seconds for
the training grid. Same-environment development query means were 0.43229 ms
for its baseline and 0.41499 ms for its selected API run. These timings cover
CPU retrieval with recorded query vectors. The standard module CLI uses its
configured BGE encoder for query embeddings. Earlier dependency restoration,
model restoration, and the resolved initialization failure are carried in the
new receipt's preparation history.

The four affected code and test files passed all 124 focused tests in both
the core and optional CPU environments. Checks cover weak-cosine rejection
with agreed RRF ranks, inclusive confidence boundaries, filtering, both query
floors, candidate and citation budgets, old registrations and caches, and
factory, search CLI, and evaluation CLI propagation.

The ignored delivery directory is
`output/career-strengthening-20261122-001/retrieval-dense-confidence-001`.
It contains the predeclared protocol, all grid metrics, training selection,
same-environment development reports, score diagnosis, incremental and prior
costs, check logs, source identities, and the preceding source snapshot.
Its `measure.py` replays the recorded real vectors through the existing
retrieval factory and development entry points.
