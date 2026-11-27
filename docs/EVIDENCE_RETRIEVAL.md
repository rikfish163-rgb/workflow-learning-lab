# Evidence retrieval

## Status

`EvidenceRetriever` is an opt-in Python API. It filters citations with a query/document pair score before the existing citation budget. Existing CLI and MCP callers retain the original retriever.

The calibration-only CPU comparison preserves support for 32 of 32 answerable requests and reduces unsupported returns from 5 of 8 to 3 of 8. The selected pair floor is `-2`. All five repetitions have the same coverage and error counts. This is a measured training calibration result. Independent new-scenario evaluation remains unverified.

The selected retriever is slower. The median total for 40 warm requests is 1.200 seconds, compared with 0.298 seconds for the control. The respective five-run ranges are 1.193 through 1.261 seconds and 0.295 through 0.303 seconds. These times include ranking, CPU pair scoring, request and score validation, and citation rendering. Evaluation-label validation is recorded separately.

The focused checks pass 134 distributable core tests and 9 separate calibration-driver tests. Ruff passes for the owned Python files. Another 126 normal-search comparisons match the frozen baseline, including exact cache bytes and result fields. The default `search` function has the same AST as the baseline. These checks establish program behavior and remain separate from the real-model calibration measurements.

## Public request and result

`EvidenceRetriever.search` accepts `query`, `context`, `as_of`, `sources`, and `versions`. It returns the existing `RetrievalResult`.

| Field | Contract |
| --- | --- |
| `query` | Non-whitespace string with 1 through 4096 characters. |
| `context` | Explicit public applicability observations with nonempty string keys and values. |
| `as_of` | Explicit `datetime.date`. Validity starts inclusively and expires exclusively. |
| `sources` | Exact source allowlist. `None` allows any source. An empty collection excludes every source. |
| `versions` | Exact version allowlist with the same `None` and empty-collection semantics. |
| `hits` | Complete original document text and provenance in the base ranking order. |
| `context` in the result | Whole citations that fit the original token and character budgets. |
| `index_sha256` | Identity of the base retriever, support scorer, candidate limit, and support floor. |

`query_id`, `scenario_id`, `family`, `answerable`, `relevant_documents`, controller goals, and evaluation assertions are not search arguments. The scorer receives only the public query string and eligible document strings.

`DocumentRetriever.rank` exposes the original ranking before final citation budgets. `DocumentRetriever.render` applies the original budgets to a filtered ranking. Existing `DocumentRetriever.search`, registration identities, and vector-cache records remain compatible.

## Support scorer

`SupportScorer` supplies a `SupportSpec` and `score_pairs(query, documents)`. It returns one finite numeric score for each document. Boolean values, missing scores, extra scores, and non-finite scores are errors.

`CrossEncoderSupportScorer` uses these fixed settings.

| Setting | Value |
| --- | --- |
| Public model | `cross-encoder/ms-marco-MiniLM-L6-v2` |
| Revision | `233902d25c440f23af6f7d6e94d2946bac0bee0a` |
| License | Apache-2.0 |
| Score | Raw MS MARCO relevance logit. |
| Activation | `torch.nn.Identity` |
| Device and precision | CPU and float32. |
| Pair order | Query followed by document. |
| Batch size | 16. |
| Maximum sequence length | 512 tokenizer tokens. |
| Truncation | The installed tokenizer's longest-first behavior. |
| Weights | Safetensors. |
| Remote code | Disabled. |
| Authentication | Anonymous public download. |

The source is `https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a`.

The optional environment is `requirements/retrieval.txt`. Heavy libraries load only during model preparation or scoring. `SupportSpec` records the actual package versions. The frozen experiment rejects runtime-version drift.

`CrossEncoderSupportScorer(asset_directory=...)` places downloaded assets in a separate directory. `prepare()` downloads the pinned permitted files and loads the model. `score_pairs()` calls `prepare()` lazily. Repeated calls reuse the loaded CPU model.

`preparation_costs` returns optional-import time, download time, model-load time, preparation attempts, and materialized asset payload bytes. A failed download has an unknown byte count, represented by `None`. Setup times retain failed attempts. Payload bytes do not include HTTP overhead or failed-transfer bytes.

## Citation decision and registration

`EvidenceRetriever(base, scorer, minimum_support, candidate_limit=5)` considers the first five eligible base-ranked citations by default. The support floor is inclusive. Pair scores leave the base ranking order unchanged.

A citation below the support floor is removed before the original whole-citation budget. Rejected citations do not appear in the result context. The remaining citations retain their original base retrieval scores and quotes. No model rewrites a quote.

Invalid requests, dependency failures, download failures, and invalid model outputs raise errors. They do not produce successful empty results. Evaluation callers must count errors separately from correct abstentions.

`registration()` returns detached JSON with these fields.

- `base_index_sha256` identifies the original corpus, encoder, ranking, filters, and context budget.
- `support` records the scorer identity, source, license, package versions, score kind, and preprocessing.
- `minimum_support` records the inclusive floor.
- `candidate_limit` records the number of pairs scored before the final citation budget.
- `threshold`, `ordering`, and `failure` record the decision semantics.
- `index_sha256` fingerprints the complete registration.

Registration contains no query texts or evaluation labels. The public interface is recorded in `output/business-workgroup-20261126-001/role-reports/retrieval/contract.json`. The exact selected configuration is `output/business-workgroup-20261126-001/role-reports/retrieval/selected-scorer.json`. That file identifies the unchanged corpus, vector cache, base settings, support model, inclusive `-2` floor, and registration. It contains no query IDs or gold mappings.

`search_with_evidence` returns the `RetrievalResult`, candidate citations, support scores, ranking time, scoring time, rendering time, and total search time. These measurements remain outside the actor's citation context.

## Frozen training comparison

The experiment uses all 40 existing training queries and the same 14 public-schema citation units as the control. The corpus contains synthetic product-schema references. The scoring models are real CPU models.

| Protocol item | Frozen value |
| --- | --- |
| Answerable requests | 32. |
| Unsupported requests | 8. |
| Seed | 0. |
| Repetitions | 5. |
| Control | Original hybrid retriever with `min_query_score=0.032` and `minimum_dense_score=0.614`. |
| Other control settings | `min_similarity=0`, `rrf_constant=60`, `top_k=5`, `max_tokens=2048`, and `max_chars=8000`. |
| Pair-score floors | `-4`, `-2`, `0`, `2`, `4`, `6`, and `8`. |
| Cheap comparator | Content-token coverage with a fixed English function-word list and exact public-identifier presence. |
| Coverage floors | `0.25`, `0.5`, `0.75`, and `1`. |
| Order | Seeded query shuffle with rotating candidate order for each query and repetition. |
| CPU threads | 4. |
| Budget | 2400 public request attempts and at most 7000 pair scores. No request retries. |
| External LLM or GPU calls | 0. |

Every candidate uses the same corpus, requests, filters, dates, and citation budgets. The cheap comparator is a real deterministic method. Its scores are not substituted for neural-model scores.

A candidate qualifies only if every repetition preserves support for all 32 answerable requests, returns citations on fewer unsupported requests than its matched control, and has zero request errors. Selection first minimizes unsupported returns. It then minimizes non-gold citations under the existing training labels. The fixed candidate order resolves remaining ties. Latency does not relax the coverage requirement.

The prior training-only cosine diagnosis has an answerable minimum of `0.6145918303753233` and an unsupported maximum of `0.740263800080657`. Five unsupported requests exceed that answerable minimum. A higher cosine floor cannot separate every unsupported request without losing an answerable request. The new experiment reproduces the control before interpreting candidate differences.

The freeze includes training IDs, scenario roles, seeds, candidates, model revisions, acceptance, budget, and executable hashes. Labels stay in the evaluation-side driver. Frozen files are not changed for the experiment.

## Experiment entry points

The role-owned driver is `output/business-workgroup-20261126-001/role-reports/retrieval/experiment.py`. It has `freeze` and `run` commands. These commands reject held-out roles, extra goal fields, corpus drift, protocol drift, and executable drift before model work.

The following command creates the immutable training registration.

```bash
.venv-retrieval/bin/python -I output/business-workgroup-20261126-001/role-reports/retrieval/experiment.py freeze \
	--documents data/ticket-retrieval-training-documents.json \
	--queries data/ticket-retrieval-training-queries.json \
	--output output/business-workgroup-20261126-001/role-reports/retrieval/training-freeze-002.json
```

The following command runs the frozen comparison into a new directory.

```bash
HF_HUB_DISABLE_PROGRESS_BARS=1 TOKENIZERS_PARALLELISM=false \
	.venv-retrieval/bin/python -I output/business-workgroup-20261126-001/role-reports/retrieval/experiment.py run \
	--documents data/ticket-retrieval-training-documents.json \
	--queries data/ticket-retrieval-training-queries.json \
	--freeze output/business-workgroup-20261126-001/role-reports/retrieval/training-freeze-002.json \
	--output-dir output/business-workgroup-20261126-001/role-reports/retrieval/training-run-002
```

An existing freeze or run directory is not overwritten. A rerun requires new output paths. The driver records each request, error, returned citation identity, support result, and elapsed cost. Each repetition has a separate file. `summary.json` retains every candidate, including candidates that fail the coverage gate. `costs.json` retains setup, encoding, scoring, validation, request failures, CPU time, resident memory, and total elapsed work.

## Calibration-only outcomes and costs

These counts apply to each repetition of the same 40 unique training queries. Repetitions do not create independent evaluation samples. Every candidate has zero request errors.

| Candidate | Answerable support | Unsupported returns | Non-gold citations | Gate |
| --- | --- | --- | --- | --- |
| Control | 32/32 | 5/8 | 153 | Reproduced. |
| Pair floor `-4` | 32/32 | 4/8 | 103 | Qualifies, not selected. |
| Pair floor `-2` | 32/32 | 3/8 | 86 | Selected. |
| Pair floor `0` | 31/32 | 2/8 | 61 | Fails coverage. |
| Pair floor `2` | 29/32 | 1/8 | 47 | Fails coverage. |
| Pair floor `4` | 27/32 | 0/8 | 27 | Fails coverage. |
| Pair floor `6` | 18/32 | 0/8 | 8 | Fails coverage. |
| Pair floor `8` | 6/32 | 0/8 | 0 | Fails coverage. |
| Coverage floor `0.25` | 32/32 | 5/8 | 98 | No unsupported-return improvement. |
| Coverage floor `0.5` | 29/32 | 0/8 | 41 | Fails coverage. |
| Coverage floor `0.75` | 15/32 | 0/8 | 6 | Fails coverage. |
| Coverage floor `1` | 2/32 | 0/8 | 0 | Fails coverage. |

The revised-head run completes 2400 request attempts and 6475 real pair scores. Its elapsed time is 74.790 seconds. The pair asset has 91,819,431 materialized payload bytes. Download takes 20.947 seconds, optional pair-library imports take 1.163 seconds, and model load takes 0.050 seconds. Torch runtime setup takes 0.499 seconds.

BGE setup takes 1.142 seconds. Document encoding and cache creation take 0.153 seconds. Query encoding takes 17.045 seconds. Pair scoring takes 29.949 seconds. The driver records 0.035 seconds for outcome validation. Peak process resident memory is 671,656 KiB. Request errors and preparation errors are zero. Generation calls, generation tokens, external LLM calls, and GPU calls are zero.

The prior-head run remains archived in the role directory. The default-search restoration and new freeze are recorded in `protocol-amendment-002.json`. Both real runs total 154.274 elapsed seconds, 4800 request attempts, and 12,950 pair scores. Their costs are not dropped because the code changed.

`result-audit-002.json` records an independent recomputation of all 2400 revised-head request outcomes and whole-citation context hashes. Every executable source hash still matches the freeze. The measured executable digest is `cc8b209ea90ba4b0278affa4761615fb91611e06414d6cdd91d9588f32f11622`. This digest is not a Git commit.

The core tests do not depend on local role-run records. The calibration-driver checks are in `output/business-workgroup-20261126-001/role-reports/retrieval/test_calibration.py`. The original-query files, training data, policy, experience writer, CLI, MCP, and unrelated workers' files are unchanged by this implementation.

## Unresolved issues

- Training calibration does not establish transfer to new scenarios. The data and protocol owners freeze independent queries against the same corpus. This worker does not read their private goals or held-out labels.
- A relevance logit is not an entailment proof. Negation, conjunctions, paraphrases, and missing facts require independent evaluation.
- Existing `relevant_documents` labels are not exhaustive adjudication of every possible supporting citation. Non-gold counts must retain that name.
- The model's English ranking training and 512-token limit constrain interpretation. Longer queries and other languages remain unverified.
- The candidate limit can exclude a useful citation below the first five ranks. Citation budgets can also cause abstention after a pair passes.
- Pair scoring adds CPU work and a model download. A retrieval-quality change is not a measured business-completion or customer-impact result.
- The experiment reuses existing BGE assets. Embedding setup includes resolver and load work, but this run does not measure embedding wire bytes.
- The rerun driver and local run records remain in the assigned role-report directory. Publication must archive the approved driver and summaries without distributing protected data or model-generated solution traces.
