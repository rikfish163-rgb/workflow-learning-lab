# Business study protocol

This protocol compares verified first-attempt support-ticket completion and
end-to-end cost. `wll.business_study` composes the existing benchmark runner and
journal verifier. It does not implement a second execution service.

## Evidence status

The implementation has 29 passing focused tests and a passing focused Ruff check.
The normal CLI also freezes a comparison over the actual r2 registry and source
receipts without model execution. These checks establish protocol behavior only.
They do not establish an LLM improvement or production customer impact.

The preserved r2 actual-worker audit completed 690 of 690 control references.
Its control prompts range from 1,692 to 14,985 tokens with a 1024-token reserve.
That audit did not measure treatment prompts.

The r3 audit runs the control worker once per task and counts a parallel treatment
history with the same actions and observations. The protocol loader accepts all
690 bound receipts. All 690 control histories fit,
but two treatment histories exceed the reserve, one train task and one development
task. Those tasks remain recorded. All sixty held-out tasks fit both arms, with
maximum control and treatment prompts of 9,577 and 10,184 tokens. The audit costs
290.9966 seconds of CPU work and produces no model training rows. The maximum
reference has 58 actions. All sixty write families have a nonempty witness. The
125 train, seven development, and twenty-one test no-write instances remain in
their original denominators.

The active protocol is
`output/business-workgroup-20261126-001/role-reports/protocol/protocol-freeze-v2-r2-001.json`,
with fingerprint `f8dfef5c2a2c8d566035eb8258748af7110aa3e5da57bf801a85b0738ee61f90`.
The active registry fingerprint is
`2fc6d70dd8604aa1dacd665400650997916c4ea0353618d97d4348efdad43c61`.
The final audit's `business_scenarios.py` raw SHA256 is
`aea7a4c391c1288875bf99eef0e7c65103dc908eb3b3ee5ab0beb4881fae66c7`.
No model ran in these checks.

The preserved V1 actual-source audit completed 690 of 690 trusted CPU references.
Only 560 fit the full serving context. The other 130 exceeded the context limit.
The maximum full prompt was 36,242 tokens. Eight write families lacked a nonempty
witness. V1 is not model-ready. Its registry, code, coverage, source seal, and
reference costs remain evidence, not discarded attempts.

The V1 source manifest has fingerprint
`b5eee6ff7001ba417dfa6776660f4d49b40832f3fbf595f3eae00e1a60fd1652`.
The V1 registry has fingerprint
`d2b5f6b8db3a3aeeb7fa0cc981bc0f92859a769917c614194463d14acd1a2b7d`.
The audit's `business_scenarios.py` raw SHA256 is
`0d6d47aaffdb19464bc30b937b737b71c301eb2c6da34b432761813c4e849bd5`.
These numbers describe that preserved source, not a later working tree.

The interrupted implementation task's `API400 invalid_encrypted_content` is a
coding transport error. It is not a business-policy attempt or an LLM score.

## Frozen membership and amendments

The original pre-GET family-plan fingerprint is
`306a86c6ac2176f4b12e29895ab79980f7048d2972da5038bca43101bb8507e1`.
The original collection acknowledgement remains separate from model admission.
It does not authorize another source GET.

| Split | Logical families | Instances per family | Planned tasks | Seed |
| --- | ---: | ---: | ---: | ---: |
| Train | 30 | 20 | 600 | 41 |
| Development | 10 | 3 | 30 | 43 |
| Test | 20 | 3 | 60 | 47 |

The first training collection contains the first four numeric instance IDs of
each train family, 120 tasks. The 600-task candidate roster remains intact.
The 500 to 1000 training-row target counts actual verified, distinct model
rows. CPU references and duplicate targets do not fill a shortfall.

A family is authored normalized workflow logic. The twelve public source issues
supply redacted problem metadata. Source issues, derived tasks, logical families,
and verified model rows have separate counts. All sixteen old ticketdesk families
remain exposed and cannot become new held-out families through renamed entities.
The final underscore segment of a task ID is its numeric instance. The prefix is
its `scenario_id` and bootstrap cluster.

A V2 amendment preserves IDs, roles, seeds, source order, source rules, and the
training subset. It records changed mirror rotation, local state strata,
normalized selection signatures, and patch composition before model outcomes.
`build_protocol` retains the original fingerprint, amendment fingerprint,
before/after logical signatures, mirror specifications, and patch amendments.
The active plan still requires distinct logical signatures across splits.
No observed success selects a replacement task.

The reference-only r2 amendment changes trusted CPU action serialization to compact
JSON. It preserves request objects, tasks, data, roles, seeds, and source metadata.
The first V2 audit's two context overflows remain recorded. The protocol binds the
main amendment and this reference-only amendment separately. It retains prior
reference counts, failures, and observed costs. V1 wall time was not recorded in
its old aggregate and remains unknown, not zero.

The source rules admit only redacted title, state, non-personal labels,
`created_at`, and `updated_at`. They exclude bodies, comments, answers, identities,
and solutions. The collector, registry, and protocol use the same sealed rules.

## Control and treatment

Both arms execute the same frozen integration source. Only
`experimental_batch_updates` and the advertised experimental tools differ.
The old 520-file baseline establishes old-default behavior equivalence. It is
not the execution tree for the new registry.

The checkpoint is the original verified 9B rank16 candidate with SHA256
`0c6bc810efa7e788c90fca510b0eaf587be23d138b5b190807fe1babc30f825f`.
The 177-token calibration does not select another checkpoint or policy.

Control has five business/document tools, six including `finish`. Treatment has
seven, eight including `finish`. The only added tools are
`experimental_ticket_batch_update` and `experimental_ticket_batch_readback`.
Treatment retains each original tool's description, schema, and ordering.

Each batch request applies one patch to at most 25 unique ticket IDs. It checks
all observed versions and commits one atomic request. Larger sets and different
patches use several public requests. The complete workflow is not a global
transaction. Selection correctness and complete readback still require independent
validation. [Batch ticket updates](BATCH_TICKET_UPDATES.md) defines the tools.

Both business arms use the original product-reference corpus and index. Batch
parameters appear in public tool descriptions and schemas. No treatment-only
retrieval document is added.

The separate fixed retrieval candidate failed its independent coverage gate.
Its default remains unchanged. Its metadata amendment distinguishes fourteen
calibration document records from thirteen product-reference records, with twelve
distinct product document IDs. That separate result does not block the same-RAG
business pilot and does not permit tuning from independent requests or private gold.

## Budgets and reference admission

| Setting | Value | Unit |
| --- | ---: | --- |
| Generation `max_steps` | 96 | Generation calls |
| Generation `max_tokens` | 1024 | Reserved output tokens per call |
| Generation timeout | 180 | Seconds per generation request |
| Serving context | 16384 | Full prompt plus reserved output tokens |
| Business `max_actions` | 128 | Received JSON actions, including local rejection and finish |
| Business `max_requests` | 256 | Dispatched tool RPCs, excluding lifecycle and finish |
| Tool RPC timeout | 10 | Seconds per tool request |
| Business wall limit | 900 | Seconds |

The policy is `ticket-json-v2`, temperature zero, with `json_output=false`.
Setup, cleanup, and validation limits are five, two, and two seconds respectively.
Worker write attempts count requested ticket rows, including rejected rows.
Committed writes count newly committed ticket rows. Idempotent retries count
rows returned from existing receipts, not additional commits.

`load_reference_checks` reads the data owner's existing private reference
`summary.json` and per-task artifacts. Model admission requires all 690 tasks,
including safe no-write instances. Every write family needs an actual nonempty
witness. Every reference must finish through the original tools with the same
budgets, declared faults, retries, complete readback, and final verification.
Snapshot versions remove redundant per-ticket gets. Actual actions and RPCs,
not a stale arithmetic estimate, determine feasibility. The snapshot, document,
final query, and finish require four calls in addition to update/readback pairs.
The frozen six-action fault allowance must also fit the generation budget.

The full-context counter first calls
`apply_chat_template(tokenize=False, add_generation_prompt=True, enable_thinking=False)`.
It then counts `tokenizer(text, add_special_tokens=False)['input_ids']`.
`tokenize=True` can return a `BatchEncoding`; its key count is not a token count.
Every generation-boundary history has an exact count and a 1024-token reserve.
Missing counts or an overflow do not pass.

Reference summaries bind tokenizer provenance and raw execution-source hashes.
Each task records measured elapsed time, including tokenization, setup, actions,
validation, and cleanup. One complete reference audit is shared by both arms and
phases. Its identifier and cost remain visible so an aggregate report does not
count the same preflight twice.

### Both-arm prompt preflight

The treatment tool schemas add two tools, so the same reference actions produce
longer prompts on the treatment arm. A control-only bound is not a feasibility
proof for the treatment arm. Each per-task reference artifact therefore also
records `treatment_steps`: the same `action` and `observation` values as
`reference_steps`, with the full generation-boundary `prompt_tokens` and
`tokenizer_receipt` measured over the treatment tool schemas. The receipt binds
`messages_sha256` to the treatment history, the serving template, and the shared
tokenizer provenance.

`load_reference_checks` requires `treatment_steps` for every task, rejects a
treatment trace that does not replay the control actions, and records the measured
treatment maximum in `treatment_max_prompt_tokens`. `build_comparison` refuses a
reference check without `treatment_max_prompt_tokens` and
`treatment_steps_sha256`, and refuses any planned task whose treatment maximum plus
the 1024-token reserve exceeds the serving context. An over-limit measurement in a
split that the selected phase does not plan is retained but does not block that
freeze, so a split with headroom can still be admitted. A planned task that cannot
fit both arms is refused rather than excluded or silently rerun.

Comparisons frozen before this requirement carry only control fields. They stay
readable and are labeled `control_only_legacy` in the report's
`reference_preflight` section; new freezes are refused without both-arm receipts.
`scripts/prepare_business_training.py` records the treatment history counts and
writes `treatment_steps` into each private task artifact after the control worker
run. The frozen scenario module remains byte-identical so the registry and public
environment IDs do not change. The pilot entry surfaces a loader refusal as
`reference_audit_not_model_ready`.

## Context-budget accounting in reports

The declared serving context is a prompt plus reserved generation envelope. A
returned generation whose `prompt_tokens` plus `max_tokens` exceeds the frozen
context, or a prompt rejected because it no longer fit, is real attempted work
that exceeded the declared budget. It stays in the planned denominator, its
observed outcome and cost remain reported, and its pair is excluded from valid
paired effects and from every positive gate. The report's `context_budget` section
lists each such attempt with its maximum prompt, excess tokens, over-budget
generation count, and context rejections. A rejected prompt size is unknown, not
zero. `paired.valid_environment_pairs` still counts environment validity
separately from `paired.valid_effect_pairs` and
`paired.context_budget_excluded_pairs`.

The report's `analysis_source` section identifies the analyzer that recomputed the
report and the executed source frozen in the comparison. When they differ, the
report states that the frozen comparison, plans, tasks, and attempt journals were
not rewritten. An amended analyzer can therefore report existing captured attempts
without changing the executed-source identity or the stored events.

## Paired dispatch and private audits

The schedule alternates control-first and treatment-first pairs. One task and one
frozen seed produce one independent fresh environment per arm. There is no suffix
recovery or repeated greedy seed masquerading as another model sample.

`business_environment_registration` supplies each actual environment ID.
`TicketEnvironment.pairing_receipt` records an opaque fresh instance ID, actual
initial database values, canonical initial public observations, execution source,
actual schemas and capability, the complete business budget, and the shared index.
The initial observations exclude the tool-list difference. A mismatched pair stays
in planned coverage and cost but does not estimate a treatment effect.

`TicketEnvironment.business_audit` is a controller-only cached post-evaluation
summary. It has seven fields:

- `business_success` equals the existing independent final-state verifier score.
- `incorrect_writes` counts wrong or unauthorized committed ticket-field values
  across durable receipts, including writes later repaired.
- `omitted_writes` counts missing or wrong required final ticket-field values.
- `false_completion` records a success declaration with a false verified score.
  An explicit fail declaration is not false completion.
- `required_writes` counts required ticket-field values.
- `required_receipts` counts required ticket update receipts.
- `verified_readbacks` counts required receipts confirmed against final rows.

A repaired mistake can coexist with final-state completion. The report retains
that mistake and the historical write-correctness count. It does not replace the
known score with an infrastructure error or erase the harm.

Audit metrics, private snapshots, controller changes, SQL references, verifier
assertions, and private gold never enter `Task`, worker initialization, actor
messages, experience, retrieval, or training. The actor receives public requests,
public schemas, and public observations only.

## Positive-result predicates

Only a real-model held-out comparison can pass either business gate. Both routes
require the full planned population, valid fresh pairs, known outcomes, independent
audits, and twenty informative nonempty families. Unknown is neither a failure
score nor zero cost.

The quality gate requires at least ten percentage points of completion gain,
at least six discordant pairs, and a scenario-clustered 95% confidence interval
whose lower bound exceeds zero. No pair can increase incorrect writes, omissions,
or false completion. Harmed tasks and scenarios remain visible.

The cost gate requires complete token, worker, and end-to-end cost accounting.
Its all-planned paired end-to-end cost interval must have an upper bound below
zero. It allows no lost control success or per-pair increase in errors. Mean cost
must also decrease among paired nonempty successes. Fast rejection alone cannot
pass. Failed work, transport errors, generation, setup, replay overhead, validation,
and cleanup remain counted. Missing external GPU receipts remain a stated limit
on resource-cost claims.

Reports separate empty, single-batch, and multiple-batch strata while retaining
the original denominator. They distinguish final completion, historical correct
writes, declared completion, unknown outcomes, and complete cost coverage.
Degenerate intervals and the single greedy seed remain limitations.

## File and CLI contract

`config/business-study-20261126-001.json` is a frame, not an admitted experiment.
The exclusive freeze commands produce new private JSON files. Existing freezes
are never overwritten. SHA arguments are `wll.protocol.fingerprint` values unless
a field explicitly says raw file SHA256.

The main entry points are:

```bash
python3 -m wll.business_study source --output <new-source-receipt.json>
python3 -m wll.business_study freeze-protocol \
  --frame config/business-study-20261126-001.json \
  --family-plan <active-plan.json> --family-plan-sha256 <active-plan-fingerprint> \
  --original-family-plan <original-plan.json> --original-family-plan-sha256 <original-fingerprint> \
  --amendment <amendment.json> --amendment-sha256 <amendment-fingerprint> \
  --reference-amendment <reference-amendment.json> --reference-amendment-sha256 <reference-amendment-fingerprint> \
  --output <new-protocol.json>
python3 -m wll.business_study freeze-comparison \
  --protocol <protocol.json> --protocol-sha256 <protocol-fingerprint> \
  --business-registry <registry.json> --business-registry-sha256 <registry-fingerprint> \
  --phase pilot --model <fixed-model-id> \
  --backend-file <expected-backend.json> --backend-sha256 <backend-fingerprint> \
  --reference-audit <complete-reference-directory> \
  --control-equivalence <equivalence.json> --control-equivalence-sha256 <equivalence-fingerprint> \
  --output <new-comparison.json>
python3 -m wll.business_study run \
  --protocol <protocol.json> --protocol-sha256 <protocol-fingerprint> \
  --business-registry <registry.json> --business-registry-sha256 <registry-fingerprint> \
  --comparison <comparison.json> --comparison-sha256 <comparison-fingerprint> \
  --endpoint http://127.0.0.1:19301/v1 --output <new-run-directory>
python3 -m wll.business_study report \
  --protocol <protocol.json> --protocol-sha256 <protocol-fingerprint> \
  --business-registry <registry.json> --business-registry-sha256 <registry-fingerprint> \
  --comparison <run-directory/comparison.json> --comparison-sha256 <comparison-fingerprint> \
  --output <new-report.json>
```

`heldout` selects all sixty test tasks. `pilot` selects all thirty development
tasks. `--work-dir` names an existing parent for temporary private environments.
`--run-directory` permits journal reporting when the comparison file lives
elsewhere. Omitted run directories remain unknown in the planned population.

`run --resource-costs-file` accepts a JSON array of unique scheduled-arm receipts.
Each row has `pair_index`, `arm`, `gpu_seconds`, and `source`. The resource receipt
is optional for the end-to-end seconds analysis. It is required for a separate
complete GPU-cost claim.

The source fingerprint is
`fingerprint({p.name: p.read_text() for p in sorted(package.glob('*.py'))})`.
The source receipt also contains raw SHA256 for each Python file. The benchmark
manifest and both arm attestations must match this executed integration source.
The 520-file baseline manifest fingerprint uses
`sha256(json.dumps(manifest).encode())`, with default separators and no trailing
newline. The control schema fingerprint uses
`fingerprint(workflow_tool_schemas(experimental_batch_updates=False))`.

The parent owns the frozen integration snapshot, model service, GPU0
`GPU-611b5774-4c3d-bd17-62a7-c33f576a4d3d`, and model runs. GPU6 belongs to another
job and is not modified. A source change prevents dispatch from a stale comparison.
The module never starts a model service or calls a customer system.

## Admission status when the batch-tool pilot closed

The r3 source-bound references admit the full sixty-task held-out phase, not every
train and development treatment task. The parent's old-default equivalence receipt
binds the seven current control sources. The preserved thirty-pair development
pilot remains `INCONCLUSIVE`. It has 34 infrastructure-unknown attempts and two
context-budget-excluded pairs. No business gate passed and no training collection
has run. The parent still owns the exact serving backend, final integration
snapshot, and real-model dispatch. Local passing tests and CPU-only preparation do
not establish business net benefit.

## Adapter comparison

The later `train-007` run yielded 11 verified first-attempt successes out of
120 scheduled training tasks. Fresh replay produced 132 verified rows. The
4,096-token encoding kept 75 rows and zero update or readback targets. The
resulting adapter completed 50 optimizer updates and passed a fresh reload.
[Collection and training summary](../evidence/business-ticket-train-007.json)

The adapter comparison uses the original rank-16 checkpoint and the
`train-007` checkpoint as its two arms. It uses the full frozen development or
test partition and the original seed, generation budget, and business budget.
Both arms use single-ticket tools. Each task starts in a new environment.
The development result informs candidate selection. Claims about unseen
scenarios require the separate test partition.

Use `python3 -m scripts.run_business_adapter_evaluation --help` to inspect the
entry point. Run `freeze` with both backend registrations before either arm
starts. Run each arm with its ready loopback gateway and a new output directory.
Run `compare` with both sealed arm directories to recompute the paired report.
The report records missing or excluded pairs, first-attempt outcomes, and
generation and tool costs. GPU loading, runtime, and cleanup come from the
separate service receipts.

`context_budget` reports the frozen context and generation reserve. For each arm
it counts attempts and calls rejected for context, and attempts and valid-usage
returns whose prompt plus reserve exceeds the budget. It also reports the largest
known returned prompt, or `null` when usage is unavailable. The affected-pair
counts identify which arm exceeded the budget. A pair can also have a separate
receipt problem recorded in `pair_exclusions`.

For real-model development runs, `development_decision` applies the rule recorded
before the comparison. More matched first attempts must succeed only with the
trained adapter than only with the original. The lower success-rate difference bound across all
scheduled pairs must exceed zero, and observed false completions must not increase.
The decision includes the matched and unknown pair counts and the observed false
completion counts for each arm. Development and test outcomes have separate
denominators.

To freeze the `test` partition (also named `heldout`), supply the prior frozen
real-model development comparison with `--development-comparison` and
`--development-comparison-sha256`, plus its two sealed arm directories with
`--development-original` and `--development-adapter`. The freezer recomputes
admission from the sealed development runs. An aggregate report alone cannot
admit held-out execution. The development comparison must schedule the full
registered development partition and use the same protocol, registry, evaluation
code, context policy, models, serving configuration, and serving runtime. A new
service launch may provide new backend and worker receipts for the same models
and configuration.

Missing, mismatched, or non-passing development evidence blocks the freeze.
Dispatch checks the admission recorded in the frozen comparison before
contacting the gateway. `preflight` remains read-only and does not grant
admission. `compare` can still read historical sealed runs, but development runs
made with a different evaluator version cannot authorize new held-out work.
These checks do not change past decisions or add model results.
Both gateways must report the same serving runtime receipt and launch
environment. A cooperative interruption seals a readable arm journal and its
completed attempts. Unstarted or interrupted attempts remain unknown.

### Context preparation

The adapter entry point accepts `--context-policy`, `--context-policy-sha256`,
and `--tokenizer` for a new comparison. The policy binds
`observation-references-v1`, the serving tokenizer files and revision, the chat
template options, and the existing context and generation capacities. Freeze
the same policy for both arms before either starts. The benchmark plan and the
paired report retain that policy.

Each model request keeps the initial task and every assistant action in order.
Public tool observations carry a sequential `observation_id`. The first
occurrence carries its full JSON `value`. A repeated value carries an
`observation_ref` to that first occurrence. JSON whitespace is compacted.

The client counts the complete prepared prompt with the frozen tokenizer and
the serving chat template. If the prompt would exceed the context with the
full generation reserve, the client replaces older successful query or
document search results with an explicit `omitted_read` marker. It keeps
the most recent successful result for each of those tools, the four most
recent observations, and every error, write and readback. Raw content and
omitted observation numbers remain in the execution records.

If the prepared prompt still exceeds the budget, the client records a
context rejection before transport. Every returned prompt count must match
the server's count. A mismatch retains the known generation cost and ends
that attempt as an infrastructure error.

`context_preparation` reports known preparation receipts for returned, rejected
and failed requests. It includes raw and prepared prompt counts, observation
references and omissions, the largest prepared prompt, and rejection stage.
`generation_calls` and `requests_without_preparation` expose receipt coverage.
`missing_preparation_by_outcome` includes historical failures and pending calls.
Missing receipts leave `preparation_accounting_complete` false. Missing rejection
stage is counted separately rather than inferred from local prompt size.
These local counts are diagnostics, not additional server token cost.

The client retains completed preparation on HTTP, transport and response-parsing
failures without changing the exception type. Failure journals keep sanitized
numeric usage when available. `request_dispatched=false` identifies a local
context rejection before the HTTP opener runs. Upstream rejection without final
usage has unknown token cost, even if its failed task has a known score.
`cost.generation_usage_accounting=2` identifies this cost derivation. Historical
snapshots without the marker are checked against their old derivation. Amended
reports use current cost accounting without rewriting those snapshots or journals.
The report's `analysis_source` retains separate executed and current package and
entrypoint hashes.

Successful reads returned inside a supported fenced block or completed thinking
prefix use the same action extraction as execution when testing omission
eligibility. The raw assistant text remains unchanged. Training exports from a
context-prepared episode reconstruct the model's input from its raw history and
recorded omissions, then keep the supervised action unchanged. The business
exporter compares each reconstructed prefix with the capture in the same
attempt's generation journal before admitting the episode to fresh replay and
SFT. It checks the request digest, recorded omissions, prompt usage, and the
frozen capacity and generation reserve. The check uses the captured receipt;
it does not rerun the tokenizer or prove model quality. Historical collections
without context preparation continue to use the unprepared-history path.
[CPU coverage regression and training-length audit](DATA_AUDIT.md#cpu-回归晚段工具监督)
