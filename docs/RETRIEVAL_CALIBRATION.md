# Training retrieval calibration

`python3 -m wll.retrieval_calibration` provides a reproducible training-only
freeze, search, selection, and configuration-publication flow. It reuses the
existing `Document`, `BM25Index`, `DocumentRetriever`, vector-cache, and retrieval
metric contracts. It does not change the main CLI, MCP tools, existing
thresholds, training fixtures, or earlier measurement artifacts.

The focused checks use CPU embedding doubles and establish harness behavior,
including rejection and failure accounting. Main-thread integration on 2026-11-25
also ran the normal CLI with the pinned genuine CPU BGE encoder and the frozen
training corpus. It selected `minimum_dense_score=0.614`, retained 32/32 answerable
support, and abstained on 3/8 unanswerable queries. The remaining 5/8 unsupported
returns are preserved. This reproduces the training calibration; it is not an LLM
or held-out workflow improvement. See [implementation results](EXECUTION_OPTIMIZATION_2026-11-25.md).

## Inputs and fixed protocols

The accepted corpus is `data/ticket-retrieval-training-documents.json`, identified
as `ticket-public-tool-schema-retrieval-training-001`. Its 14 synthetic references
come from public TicketDesk tool schemas. The corresponding
`data/ticket-retrieval-training-queries.json` freezes 32 answerable and eight
unanswerable queries, their scenario membership, calibration roles, source
snapshot, labels, and seed 0.

The loader requires `split="training"`,
`content_kind="synthetic_training_calibration_queries"`, the declared
`public_tool_schema_training_references` corpus role, and the
`training_threshold_calibration` query role. It checks per-query calibration
roles, declared family membership, source-snapshot identity, corpus identity,
unique query IDs, and gold eligibility under the normal filters. Both
answerability cohorts must be nonempty. Development, test, held-out, and
ambiguous `train` roles are rejected.

Two presets reproduce the protocols described in `docs/RETRIEVAL.md`:

| `--threshold` | Candidate grid | Fixed query floors in the base configuration |
| --- | --- | --- |
| `min_query_score` | 0.000 through 0.033, step 0.001; 34 candidates | Both floors initially `None` |
| `minimum_dense_score` (default) | 0.000 through 1.000, step 0.001; 1,001 candidates | `min_query_score=0.032`, `minimum_dense_score=None` |

Both presets use hybrid retrieval, `rrf_constant=60`, `min_similarity=0.0`,
`top_k=5`, `max_tokens=2048`, `max_chars=8000`, and the existing UTF-8 byte counter.
The base configuration is evaluated once, followed by every candidate in order.

Selection requires answerable support@5 and Recall@5 of 1.0 over the entire
admitted answerable denominator. Partial gold coverage is insufficient even
when every answerable query has some support. Among qualifying candidates,
selection maximizes the unanswerable abstention count, then the threshold value.
The unanswerable denominator stays fixed, so maximizing its count also maximizes
its rate. Threshold comparisons retain the retriever's inclusive semantics.
An incomplete grid cannot select a configuration.

The default dense protocol fixes the earlier RRF value of 0.032; it does not
read another run's selection or choose that base value again. The separate RRF
preset reproduces the original RRF selection capability. Neither preset
promises selection of 0.032 or 0.614 in a new run. Changing the grid, gates,
budgets, or other settings requires a new protocol implementation and a new
registration before outcomes are inspected. This module is not a general
hyperparameter-search interface.

## Freeze before search

`freeze` performs input and gold validation using the standard library. It
publishes a new registration without loading model libraries, encoding text,
or calling search. The registration binds the complete training-query record
through `query_set_sha256`, including labels, roles, source metadata, and the
embedded protocol. It also stores the corpus and public-schema identities,
membership, encoder identity, lexical registration, ordered grid, selection
criteria, base settings, timestamp, and input-preparation time.

`run` reloads the training files and reconstructs the expected registration.
Input, role, protocol, or lexical-registration drift is rejected before encoder
setup. Use the same Python environment for both stages: the lexical registration
also records the Unicode tokenizer implementation. The CLI uses the pinned
`BGE_SPEC`, including the BGE revision and registered package versions.

A registration path is published exclusively and is never overwritten. A run
requires a fresh output directory. To repeat a measurement, reuse the same
registration and matching vector cache with a different run directory. Do not
reuse the original frozen delivery paths.

## CPU BGE commands

Prepare the separate CPU environment using the existing optional requirements:

```bash
python3 -m venv /tmp/wll-retrieval-env
/tmp/wll-retrieval-env/bin/python3 -m pip install -r requirements/retrieval.txt
```

Run these commands from the repository root. The example `HF_HOME` is the model
cache location documented in `docs/RETRIEVAL.md`; it must already contain the
pinned BGE revision for offline encoding. Its availability was not checked for
this addition. Replace it with the prepared model cache on the execution
machine if necessary.

```bash
/tmp/wll-retrieval-env/bin/python3 -m wll.retrieval_calibration freeze \
  --documents data/ticket-retrieval-training-documents.json \
  --queries data/ticket-retrieval-training-queries.json \
  --output output/retrieval-calibration-repro-001/dense-protocol.json

CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false \
HF_HOME=output/retrieval-model-cache-001 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
/tmp/wll-retrieval-env/bin/python3 -m wll.retrieval_calibration run \
  --documents data/ticket-retrieval-training-documents.json \
  --queries data/ticket-retrieval-training-queries.json \
  --registration output/retrieval-calibration-repro-001/dense-protocol.json \
  --cache /tmp/ticket-training-bge-v1.json \
  --output-dir output/retrieval-calibration-repro-001/dense-run
```

The document vector cache must match the **training** corpus and encoder. A
cache for the development corpus cannot be substituted. A matching existing
cache is validated and reused. A missing cache is built through the existing
CPU BGE factory; its parent directory must exist. A corrupt or mismatched cache
is rejected without replacement. A missing offline model or incompatible
embedding environment produces an infrastructure-error receipt and no selected
configuration.

For the RRF preset, freeze a separate registration:

```bash
/tmp/wll-retrieval-env/bin/python3 -m wll.retrieval_calibration freeze \
  --documents data/ticket-retrieval-training-documents.json \
  --queries data/ticket-retrieval-training-queries.json \
  --threshold min_query_score \
  --output output/retrieval-calibration-repro-001/rrf-protocol.json
```

Use the same `run` command with that registration and a fresh `rrf-run` output
directory. Each invocation prints its registration or full report as JSON.

| Exit code | Meaning |
| --- | --- |
| 0 | Registration published, or selection completed without retrieval errors |
| 1 | No feasible candidate, incomplete grid, setup failure, or completed retrieval with errors |
| 2 | Argument/input validation error, refused existing output path, or file-publication error |

A negative-query retrieval error can coexist with a coverage-qualified
selection under the declared ordering. That run still exits 1, and both
artifacts disclose `run_outcome="completed_with_retrieval_errors"`. It is not an
error-free measurement.

## Python entry points

```python
from wll.retrieval_calibration import freeze_calibration, run_calibration

freeze_calibration(
    "data/ticket-retrieval-training-documents.json",
    "data/ticket-retrieval-training-queries.json",
    "output/retrieval-calibration-api-001/protocol.json",
)
report = run_calibration(
    "data/ticket-retrieval-training-documents.json",
    "data/ticket-retrieval-training-queries.json",
    "output/retrieval-calibration-api-001/protocol.json",
    cache_path="/tmp/ticket-training-bge-v1.json",
    output_dir="output/retrieval-calibration-api-001/run",
)
```

`freeze_calibration(..., threshold="min_query_score")` selects the RRF preset.
The optional `embedding_spec` and `encoder` function arguments use the existing
embedding contracts for explicitly labeled `synthetic_test_double` harness
fixtures. The CLI has no synthetic-quality mode and no alternate-model flag.

A completed selection produces `selected-config.json`. Its `retrieval_config`
contains only the keyword settings accepted by `create_retriever`; pass that
subobject, not the full calibration receipt, to later retrieval:

```python
import json
from pathlib import Path

from wll.vector_retrieval import create_retriever, load_documents

selected = json.loads(Path(
    "output/retrieval-calibration-api-001/run/selected-config.json",
).read_text(encoding="utf-8"))
retriever = create_retriever(
    load_documents("data/ticket-retrieval-training-documents.json"),
    cache_path="/tmp/ticket-training-bge-v1.json",
    **selected["retrieval_config"],
)
```

Freeze the selected settings before any separately registered development or
held-out evaluation. Do not use those evaluation labels or outcomes to revise
this registration or choose another threshold.

## Receipts and boundaries

`report.json` preserves the frozen registration, base evaluation, all candidate
evaluations and their per-query rows, qualification flags, selection state,
remaining unsupported returns, and costs. It is published before
`selected-config.json`; a failed report publication cannot promote a selected
configuration. No selected-config file is written when selection fails.

The scorer reuses `DevelopmentQuery`, `DevelopmentQuerySet`, and
`evaluate_retrieval` internally as existing validated row and metric contracts.
Only the role-checked training loader constructs that adapter. Reports replace
the evaluator's development registration with the original training identity
and explicitly label the measurement as training calibration or a synthetic
harness test. No development query loader or development feedback file is used.

Retriever calls receive only `query`, observable `context`, `as_of`, `sources`,
and `versions`. IDs, families, roles, answerability, and gold document pairs stay
in calibration/scoring. Source snapshots and partition metadata are not added
to the index or encoder inputs. Document loading retains its existing strict
product-reference schema. This path does not create policy prompts, experience
records, training exports, or an LLM generation call.

Within one run, query embeddings are reused by text across the base and every
candidate. Encoding exceptions are also retained as failures across candidates;
a later candidate cannot receive an extra encoding retry. The in-memory cache
contains query text, encoder results, and encoding-error descriptions, never
gold labels. Filtered or token-empty queries use the retriever's normal early
return and do not encode.

Every retrieval error remains in its answerability cohort's denominator.
Answerable errors receive zero support and recall. Unanswerable errors have
`abstained=null`, zero abstention credit, and explicit error counts. Their
retrieval times remain in the evaluator's timing distribution. All these
failures are infrastructure/retrieval errors, not LLM successes or verified
workflow examples.

Cost fields distinguish repeated admitted retrieval calls (`query_count`) from
actual encoder calls and cached-vector/error lookups. They count successful and
failed retrievals, returned citations, complete-context bytes/tokens, measured
and unattempted candidates, baseline evaluations, document/query encoding
attempts and exceptions, and encoding time. Timing includes input loading and
validation, successful or failed index setup, per-candidate setup, evaluator
validation, retrieval, scoring, selection, and the run until report publication.
The registration carries the earlier input-preparation cost. Generation time,
LLM calls, GPU calls, and AppWorld executions are explicitly zero.

Invalid inputs are rejected before admission and have an argument error rather
than a candidate receipt. A setup failure after admission has a report, the
training denominators, an infrastructure error, and all unattempted candidates.
If the output filesystem itself refuses publication, the CLI reports that
error; it cannot guarantee a durable receipt on an unwritable filesystem.

## Verification and limitations

Focused validation commands:

```bash
python3 -m pytest tests/test_retrieval_calibration.py -q
python3 -m ruff check wll/retrieval_calibration.py tests/test_retrieval_calibration.py
```

Tests cover the normal module CLI and Python flow, both presets, inclusive
thresholds, support and full-recall gates, no feasible candidate, role rejection,
missing/malformed inputs, frozen-identity drift, exact filtering, cached failure
accounting, cache reuse/corruption, and exclusive artifact publication. Embedding
doubles are explicitly synthetic; their selected values are harness outcomes.

Unresolved limits:

- The main-thread genuine CPU BGE run reproduced the earlier selected dense
  threshold. It used 40 new query encodings and reused the training document
  vector cache; 40,080 admitted retrievals covered the baseline and 1,001 grid
  points. The 27.9768-second run excludes final publication I/O. Earlier results
  remain separate artifacts; this run does not establish new held-out quality.
- Source roles and content identities validate the declared frozen materials.
  They do not independently prove the human curation or provenance of a
  relabeled corpus. Keep protected tasks, traces, evaluator internals, and
  derived solution text out of these inputs and shared files.
- The vector cache persists document vectors only. Query vectors are encoded
  again once per applicable distinct text in each independent run; the module
  does not import earlier ignored query-vector receipts.
- Environment preparation outside these commands is not measured. A model
  load or document encoding performed inside `run` is included. Final JSON
  serialization and artifact-publication I/O are excluded from
  `run_before_report_publication`; input-preparation timing also excludes
  registration-publication I/O.
- The dense grid stores all per-query outcomes for 1,001 candidates. Receipts
  can be several megabytes. No resume, distributed search, automatic protocol
  revisions, alternate retriever family, or main-CLI integration is provided.
