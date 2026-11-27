# Public business data

The business registry replays public vLLM issue problem metadata in local ticket
records. It contains 12 distinct public issue sources and 60 authored workflow
families. The families produce 600 training candidates, 30 development tasks,
and 60 held-out tasks. These are derived local tasks, not 690 production tickets.
No verified model training rows have been collected by the data worker.

## Source snapshot

`data/business-public-sources-20261126-001.json` contains the frozen source
snapshot. The collector requests `vllm-project/vllm` issues with the `bug` label,
created between November 1 and November 25, 2026. It sorts by creation time and
issue number and retains the first 12 issues. The actual sources were created
on November 1 and November 2. Nine were open and three were closed at collection.
Three sources have multiple labels.

The collector retains these public fields:

- The redacted issue title.
- The issue state.
- The public label names.
- The UTC creation and update times.

The audit fields record the canonical issue URL, source identity, revision hash,
original and redacted title hashes, response hash, and redaction counts. The
revision hash identifies the observed issue metadata. It is not a Git commit.

The collector does not read issue bodies or comments into its records. It does
not retain authors, assignees, accepted answers, or solutions. It redacts email
addresses, credential strings, credential assignments, URLs inside titles, and
telephone strings. It normalizes whitespace and limits stored titles to 200
characters. The frozen snapshot required two title truncations and no contact or
credential redactions. The complete API response is discarded after its hash is
computed. The download directory contains sanitized records only.

Collection is read-only. No issue, comment, pull request, or customer system is
written. Each collection uses a new empty download directory. The scripts run
with `python3 -I` from the trusted project directory, not from a download directory.

## Registry contract

`wll.business_scenarios.load_business_registry(path, expected_sha256)` loads an
explicit registry. It checks the source file identity, frozen roles, task IDs,
seeds, and implementation hash. The original ticket suite and its data remain
unchanged. All original 16 ticketdesk logical families are exposed and excluded
from the new held-out roster.

The registry has these interfaces:

- `registry.tasks(split, tools=schemas)` returns public `Task` records.
- `registry.task_for_case(task_id, tools=schemas)` returns one public `Task`.
- `registry.case_for_task(task_id)` returns a controller-owned `BusinessCase`.
- `registry.source_bindings(task_id)` returns source provenance for audit.
- `registry.coverage()` reports candidate and logical-goal counts, empty cases,
  nonempty witnesses, patch diversity, and required multi-request coverage.

A public `Task` contains the authored user request and public tool contract.
Task IDs, scenario IDs, and split roles are reporting metadata, not prompt text.
The public supervisor omits controller goals, expected ticket sets, reference
SQL, and verifier information. `BusinessCase.changes` stays on the evaluation
side. Neither reference actions nor private goal files belong in prompts,
retrieval documents, or SFT inputs.

The registry provenance is `public_source_replay`. The existing database API
still requires `data_kind=synthetic` for its local record format. This describes
the local execution state, not the origin of the public issue metadata.

## V2 local representation

The V2 plan is
`output/business-workgroup-20261126-001/role-reports/data/family-plan-v2.json`.
The registry is `role-reports/data/registry-v2-r2.json` under that workgroup.
`role-reports/data/amendment-v2.json` records the changes from V1.

Each task has four fictional replay teams, 28 in-scope local ticket rows, and
one out-of-scope duplicate ticket ID. The source rotation has stride five.
The three development and test instances cover the full frozen source catalog.
The local status, priority, and assignee strata are authored test conditions.
They never change the upstream metadata.

The ticket subject is a problem-title excerpt. The full frozen public title,
state, label names, and timestamps remain available in `source_catalog` on a
deterministically chosen resolved anchor row. Other rows carry `source_key`,
mirrored state and label count, and local markers. Tasks whose public condition
uses creation and update times also carry those exact timestamps on their rows.
This avoids repeating an entire public source record in every update receipt.
The anchor is chosen before selection, not from a private expected write set.

Two large-set instances contain 26 active local rows. The training instance
requires more than one 25-member same-patch batch. The development instance
requires two status-dependent patch groups. Those rows are local replays, not
26 distinct customer reports. They do not increase the source or family count.

The V2 selection SQL signatures remain unchanged across all 60 families. Three
public patch formulas changed to cover composition in training and development:

- `business-union-queues` uses `split_status` in training.
- `business-customer-open-count-band` uses `split_priority` in training.
- `business-subject-mixed-active-statuses` uses `split_status` in development.

The amendment records each old and new normalized logic hash. Selection
signatures are unique across train, development, and test roles. IDs, roles,
seeds, source rules, and the first-four-per-family training pilot are unchanged.

An experimental batch request is atomic within its own membership. A task that
requires multiple requests is not globally atomic. Both arms must complete and
read back the entire authorized set without incorrect writes or false completion.

## V1 evidence and limitations

V1 is retained without overwrite. Its actual-source audit completed all 690
trusted CPU reference attempts, but 130 complete prompts exceeded the serving
context limit. The maximum full prompt contained 36,242 tokens. Its maximum
reference length was 74 actions. Two development and six test families had no
nonempty witness. V1 is not model-ready and is not an LLM result.

V2 retains all planned denominators, including safe empty selections. Its frozen
coverage has 475 nonempty training candidates, 23 nonempty development tasks,
and 39 nonempty test tasks. Every write family has a nonempty witness. There are
125, 7, and 21 empty cases in those partitions, respectively.

The 600 training candidates have 339 distinct normalized logical goals. This
count excludes task names and source-title changes. It does not establish the
requested 500 to 1000 distinct verified model targets. The actual model-row
count remains zero until model collection and successful fresh replay.

## CPU reference records

The `reference` command runs the actual isolated `TicketEnvironment` JSON worker.
It uses the original single-ticket tools, an initial version snapshot, declared
fault retries, complete readbacks, final public SQL verification, and independent
post-closure validation. It never calls a model.

The serving contract is `ticket-json-v2`, JSON output mode disabled, business
RPC timeout 10 seconds, and a 16,384-token context. Each complete prompt reserves
1,024 tokens for generation. The local `Qwen2TokenizerFast` snapshot uses:

```python
text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
)
ids = tokenizer(text, add_special_tokens=False)["input_ids"]
```

The script counts the actual token ID list, not the keys of a mapping. Missing
exact token counts cannot establish model feasibility.

Each private reference directory contains `summary.json` and `<task_id>.json`.
The summary schema is `wll-business-reference-summary-v1`. Each trace has schema
`wll-business-reference-trace-v1`, a task summary, and actual `reference_steps`.
Each step stores action, observation, prompt token count, and a tokenizer receipt
that binds the complete message history to the tokenizer files and template.

The records include action and dispatch counts, measured elapsed time, source
hashes, token ranges, nonempty and empty strata, fixture events, and worker costs.
The script captures the execution-source hashes before the run and verifies them
afterwards. A source conflict preserves the completed records but rejects readiness.
The reference files are evaluation-only and must not be used as model targets.

The preserved `role-reports/data/reference-v2-r2/summary.json` records all 690 CPU
control completions. Its control prompts range from 1,692 to 14,985 tokens and
fit with the 1,024-token generation reserve. It did not measure treatment prompts.

The r3 audit runs the control worker once per task and counts a parallel treatment
history with the same actions and observations. All 690 control histories fit.
Only 688 treatment histories fit, with one train and one development overflow
retained. All sixty held-out tasks fit both arms, with maxima of 9,577 and 10,184
tokens. The actual audit costs 290.9966 CPU seconds. The longest reference uses
58 actions. The frozen scenario source and registry remain unchanged. No reference
record becomes a model training row.

The first V2 audit remains in `reference-v2`. It had two context overflows,
including one prompt of 15,469 tokens before the generation reserve. The
reference-only amendment changes JSON action whitespace, not request objects,
public goals, inputs, roles, or outcomes. `reference-amendment-v2-r2.json` records
that change. Those earlier completions are not discarded or counted as model
results.

## Training preparation

`prepare_business_training.py collection` freezes exactly the first four instances
of each training family, for 120 planned tasks. It reports candidate counts and
zero verified rows without producing imitation labels.

`prepare_business_training.py export` admits only complete successful real-model
first attempts in that frozen training roster. It replays every action in a fresh
environment, requires exact observation equality, independently validates the
result, and preserves generation, failure, replay, cleanup, and validation costs.
It reuses `wll.training.export_first_attempt_examples` and the existing 9B SFT
manifest contract. Rejected actions remain in history but are not imitation targets.
Recovery suffixes, CPU references, held-out episodes, and unverified success flags
cannot become positive training rows.

GPU collection and training belong to the parent worker. This data work does not
run GPU, SSH, or an external LLM. Existing SFT length limits still apply. Complete
histories that exceed a training recipe's length need an explicit measured audit,
not silent truncation.

## Independent retrieval requests

`data/business-retrieval-requests-20261126-001.json` contains 32 independent public
query, context, date, source, and version combinations. The private gold file
stays in `role-reports/data/private-retrieval-gold.json` and never enters a Task,
index, scorer registration, training input, or tuning worker.

The actual evaluation corpus is the original product-reference file
`data/ticket-retrieval-documents.json`, with 13 records and 12 document IDs.
It is not the separate 14-record public schema training corpus. The request
file's initial source description misstated that count. The metadata-only
amendment in `role-reports/data/retrieval-freeze.json` corrects the interpretation
without changing requests or gold.

This is product-corpus query transfer after schema-corpus training calibration.
Both evaluation arms use the same product corpus and cache. The parent owns its
independent evaluation. The frozen requests, gold, and support threshold cannot
be changed after evaluation. The old diagnosed development queries are regression
checks, not new held-out evidence.

## Command reference

The source collector is repeatable in a new directory with the frozen plan and
exact protocol acknowledgement. Existing snapshots are not overwritten.

```bash
python3 -I scripts/collect_public_business_data.py audit \
  --sources data/business-public-sources-20261126-001.json

python3 -I scripts/prepare_business_training.py collection \
  --registry output/business-workgroup-20261126-001/role-reports/data/registry-v2-r2.json \
  --registry-sha256 2fc6d70dd8604aa1dacd665400650997916c4ea0353618d97d4348efdad43c61 \
  --output output/business-workgroup-20261126-001/role-reports/data/train-collection-v2.json

CUDA_VISIBLE_DEVICES='' .venv-retrieval/bin/python3 -I \
  scripts/prepare_business_training.py reference \
  --registry output/business-workgroup-20261126-001/role-reports/data/registry-v2-r2.json \
  --registry-sha256 2fc6d70dd8604aa1dacd665400650997916c4ea0353618d97d4348efdad43c61 \
  --tokenizer-directory output/business-workgroup-20261126-001/tokenizer-snapshot \
  --prompt-version ticket-json-v2 --business-request-timeout 10 \
  --output output/business-workgroup-20261126-001/role-reports/data/reference-v2-new
```

Required focused checks are:

```bash
python3 -m pytest tests/test_business_scenarios.py \
  tests/test_collect_public_business_data.py tests/test_prepare_business_training.py
python3 -m ruff check wll/business_scenarios.py \
  scripts/collect_public_business_data.py scripts/prepare_business_training.py \
  tests/test_business_scenarios.py tests/test_collect_public_business_data.py \
  tests/test_prepare_business_training.py
```

A completed local pipeline establishes execution and data-boundary behavior.
It does not establish first-attempt LLM improvement, training benefit, or
production customer ROI.
