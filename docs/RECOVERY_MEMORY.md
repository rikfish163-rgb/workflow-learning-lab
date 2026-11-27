# Recovery memory

`wll.recovery_memory` builds a frozen bank of parameter-free recovery candidates
from qualified public training projections. It supplies the synchronous
`RecoveryMemory` interface for a benchmark that records each lookup and injects
the returned text for the current generation.

Each entry has `status="candidate"` and `source_role="train_actor"`. The evidence
records qualified suffix recovery. First-attempt utility requires the frozen
held-out evaluation protocol and its own denominator.

The three data-only functions are `freeze_bank`, `load_bank`, and
`select_candidate`. `RecoveryMemory.from_file` reads a snapshot and verifies its
expected identity. `RecoveryMemory.retrieve` measures the synchronous lookup
with a monotonic clock. Dependencies are Python's standard library and the
existing diagnostic and fingerprint helpers.

The projection producer supplies train membership frozen before inspecting
outcomes. It obtains action/observation pairs from the actor-visible channel,
initializes the replay independently, replays the identical prefix, compares
every prefix observation, and obtains a known successful suffix outcome.
AppWorld execution, including replay, follows the constrained Docker worker
requirements in `AGENTS.md`.

The projection has exactly the following keys.

| Key | Value |
| --- | --- |
| `scenario_id` | One member of the caller's frozen `train_scenario_ids` |
| `source_role` | The literal string `"train_actor"` |
| `pairs` | Ordered public action/observation pairs covering the replayed prefix and recovery suffix |
| `replay` | The closed replay receipt below |

Every pair has exactly `action` and `observation`. Each value can be a JSON object
or JSON text. Actions have exactly `name` and `arguments`. Successful observations
have `ok=true` and an object-valued `result`. Error observations have `ok=false`
and an object-valued `error` with a string `code`. The optional error fields are
`message`, `retryable`, and `details`. An optional integer `status_code` is
accepted in either observation envelope.

A successful pair with action name `document_search` admits the finite numeric
public relevance field `result.hits[].score` under this closed result contract.

| Result field | Value |
| --- | --- |
| `hits` | A list of objects with exactly `doc_id`, `source`, `version`, `quote`, and `score` |
| `context` | String |
| `token_count`, `character_count` | Nonnegative integers |
| `token_counter_id` | Nonempty string identifying the document tokenizer counter |
| `index_sha256` | Lowercase SHA-256 of the public document index |

Each hit has string-valued `doc_id`, `source`, `version`, and `quote`, and a finite
JSON number for `score`. Validation uses the paired public operation and retains
the complete original result, including relevance scores, for projection hashing.
Admission rejects `score` in arguments, error details, other operations, and other
result locations. The closed result shape and recursive checks reject verifier,
evaluation, assertion, goal, and other reserved fields in these pairs.

The replay receipt has exactly these keys.

| Key | Value |
| --- | --- |
| `receipt_id` | Content-free identifier for this independent replay |
| `fresh_environment` | Literal boolean `true` |
| `observations_equal` | Literal boolean `true`, attesting equality of every replayed observation |
| `success` | Literal boolean `true`, attesting a known successful recovery outcome |
| `replayed_steps` | Positive integer smaller than `len(pairs)` |

The final replayed pair is the candidate's triggering failed operation.
Corrections must occur in the suffix. A receipt ID binds to one normalized
projection. Repeated identical projections are deduplicated. Admission rejects
receipt reuse across differing projections.

Admission also rejects ordinary episode dictionaries, ordinary step records with
extra fields, unknown projection/receipt/pair/envelope fields, nested instruction,
goal, solution, evaluator, verifier, assertion and test-feedback fields, duplicate
JSON keys, nonfinite numbers, invalid Unicode, and non-JSON actions. Replay flags
require actual booleans. Integer or string substitutes are rejected. Public
actor completion calls such as `supervisor__complete_task` are accepted in the
trajectory. Qualification uses the independent replay receipt.
Projections are bounded to 128 per freeze, 64 pairs each, and 65,536 normalized
UTF-8 bytes each.

The example below uses synthetic public data.

```python
import json
from pathlib import Path

from wll.recovery_memory import RecoveryMemory, freeze_bank, load_bank, select_candidate

source = {
    "scenario_id": "train-synthetic",
    "source_role": "train_actor",
    "pairs": [
        {
            "action": {
                "name": "ticket_update",
                "arguments": {
                    "ticket_id": "T-synthetic",
                    "request_id": "write-source",
                    "expected_version": 1,
                    "patch": {"priority": "high"},
                },
            },
            "observation": {
                "ok": False,
                "error": {
                    "code": "version_conflict",
                    "message": "The ticket version changed.",
                    "retryable": False,
                    "details": {"current_version": 2},
                },
            },
        },
        {
            "action": {"name": "ticket_get", "arguments": {"ticket_id": "T-synthetic"}},
            "observation": {
                "ok": True,
                "result": {"ticket": {"ticket_id": "T-synthetic", "version": 2}},
            },
        },
        {
            "action": {
                "name": "ticket_update",
                "arguments": {
                    "ticket_id": "T-synthetic",
                    "request_id": "write-new",
                    "expected_version": 2,
                    "patch": {"priority": "high"},
                },
            },
            "observation": {
                "ok": True,
                "result": {
                    "request_id": "write-new",
                    "ticket": {"ticket_id": "T-synthetic", "version": 3},
                },
            },
        },
    ],
    "replay": {
        "receipt_id": "fresh-replay-synthetic",
        "fresh_environment": True,
        "observations_equal": True,
        "success": True,
        "replayed_steps": 1,
    },
}

bank = freeze_bank([source], train_scenario_ids=["train-synthetic"])
snapshot = bank.to_dict()
assert load_bank(json.dumps(snapshot)).bank_sha256 == bank.bank_sha256

path = Path("/tmp/synthetic-recovery-bank.json")
path.write_text(json.dumps(snapshot), encoding="utf-8")
memory = RecoveryMemory.from_file(path, bank.bank_sha256)
registration = memory.registration()

current_observation = json.dumps(source["pairs"][0]["observation"])
pure_result = select_candidate(bank, current_observation)
result = memory.retrieve(current_observation)
assert result["text"] == pure_result["text"]
assert memory.retrieve("")["text"] is None
assert memory.retrieve('{"ok":true,"result":{}}')["text"] is None
```

For `version_conflict`, evidence must show a failed `ticket_update`, a successful
`ticket_get` for the same ticket, and the first following update of that ticket
succeeding with the read version, the intended patch, and a valid request ID.
The result must identify that ticket and request and return the next version.
The reread version may have advanced beyond the error's reported version.
Request IDs follow `[A-Za-z0-9][A-Za-z0-9_.-]{0,63}`. TicketTools rolls back an
uncommitted version-conflict write, so its request ID can continue the request
after rereading. An ID already bound to a different payload requires a new ID.
Candidate evidence excludes IDs bound by earlier successful `ticket_update` or
`ticket_readback` pairs, whose cached receipts cannot demonstrate this recovery.

For `temporary_failure`, the first following call of the failed operation must
succeed with an identical complete JSON request, including any request ID.
Successful ticket writes must return the matching request, ticket and next version.
Canonical comparison preserves numeric types and array order while accepting
object-key ordering differences. Intervening public ticket reads, business
queries and documentation reads are permitted. Intervening writes and unknown
operations prevent admission. Temporary-write evidence also requires a request
ID whose earlier successful write or readback is absent from the supplied
prefix, so a cached prior receipt cannot supply apparent write recovery. An explicit
`retryable=false` prevents this candidate's admission and current-error selection.

The bank stores fixed procedures and content-free evidence references. Evidence
includes train scenario membership, the replay receipt ID and qualification
flags, the normalized projection SHA-256, the public operation name, and exact
pair indices and pair SHA-256 values. Rendered text cites the first
deterministically ordered evidence record and reports the total evidence count.
Business IDs, patch values, messages, descriptions, SQL and complete public
pairs are consumed transiently during admission and hashing.

`bank.bank_sha256` identifies the canonical bank content, membership, fixed
procedures and evidence. It is suitable for `Episode.experience_id` whenever
memory is enabled, including abstaining lookups. `candidate_ids` records the
individual returned candidate. The benchmark records its model backend,
generation scaffold and memory registration with their respective identities.

`RecoveryMemory(bank, max_tokens=2048, max_chars=8000, count_tokens=None,
token_counter_id=None)` freezes the adapter configuration. Its
`registration()` returns a detached JSON object containing `bank_sha256`, the
bank snapshot, retrieval settings, and top-level `token_unit` and
`token_counter_id`. The default `token_unit` is `utf8_bytes`. A custom tokenizer
counter uses `token_unit="tokens"` and its declared `token_counter_id`.
A saved bank file contains `bank.to_dict()`.
`from_file(path, expected_sha256, ...)` recomputes the content identity and
requires the supplied expected SHA-256.

`retrieve(observation)` returns a JSON object with `text`, `query_tokens`,
`returned_tokens`, `elapsed_seconds`, `candidate_ids`, and `trigger`. Selection
examines only this supplied observation. Empty, successful, malformed and
unsupported observations produce `text=None`. A recognized error with an empty
bank or an insufficient output budget retains its `trigger` and returns an empty
`candidate_ids` list. At most one whole candidate is returned. The default
returned-text budget is 2,048 UTF-8 bytes and 8,000 characters.

Every retrieval invocation is one lookup for the caller's journal.
`query_tokens` counts the complete supplied observation.
`returned_tokens` counts the complete returned text, including its provenance
header. The default counter identity is `utf8_bytes_v1`. A real tokenizer counter
can be supplied with a distinct tokenizer revision ID and must return a
nonnegative integer, with zero for empty text. These counts are recorded along
with measured retrieval latency. Source generation, replay, validation, model
usage, failed lookups and journal overhead belong to the caller's accounting.
The v4 journal can record `memory_lookup_started`, `memory_lookup_returned`, and
`memory_lookup_failed`; its paired records preserve unknown costs after failure.

The focused command is `python3 -m pytest tests/test_recovery_memory.py`.
Project-wide checks are `python3 -m pytest` and `python3 -m ruff check .`.
Synthetic CPU tests exercise admission, evidence, serialization, retrieval and
the instance contract.

## Unresolved evidence

Replay flags are trusted producer attestations. The producer retains the actual
execution receipt and exact public pairs for audit, including successful
fresh replay and complete prefix equality. Structural validation requires that
provenance and rejects recognizable leakage fields. Producers curate free-form
public values for actor-only content before projection.

The module's checks establish harness behavior. Observed model transfer and
first-attempt utility remain evaluation outcomes to measure. Publication review
applies to scenario identifiers, receipts and caller-retained audit material.
Shared artifacts require approved public or synthetic sources.
