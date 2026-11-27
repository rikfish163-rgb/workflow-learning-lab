# Batch ticket updates

The experimental batch tools update one caller-selected ticket set with one common
patch. SQLite commits every member and the durable receipt together, or commits
none of them. The default five-tool MCP contract remains unchanged.

A successful batch proves that the supplied set was updated. It does not prove
that the caller selected every ticket required by a business request. Independent
post-closure task evaluation remains separate from tool success and `finish`.

## Experimental opt-in

The feature is disabled by default. No batch aliases are provided.

| Entry point | Explicit opt-in |
| --- | --- |
| `TicketTools` | `experimental_batch_updates=True` |
| `wll.ticket_tools.tool_schemas` | `experimental_batch_updates=True` |
| `workflow_tool_schemas` | `experimental_batch_updates=True` |
| `TicketMCPClient` and its pinned schemas | `experimental_batch_updates=True` |
| `create_server` in database mode | `experimental_batch_updates=True` |
| `create_server` with an injected store | The server retains the store's trusted setting |
| `ticket-mcp`, `ticket-mcp-client`, and `python -m wll.mcp_client` | `--experimental-batch-updates` |

An enabled MCP server lists seven tools. An enabled workflow lists eight tools,
including `finish`. Default MCP clients still verify the original five tools and
launch a default five-tool server. The MCP handshake and server version are
unchanged. MCP transport still requires the optional `mcp==2.3.0` dependency.

The initial control and treatment comparison uses the same original frozen
retrieval corpus. Batch parameters and receipts appear in the experimental tools'
public descriptions and schemas. This reference is not a treatment-only RAG input.

## Selection snapshot

The caller owns the selection snapshot. Its public fields are the SQL query,
bound parameters, selected ticket IDs, and observed versions. `business_query` can
return `ticket_id` and `version` together. `ticket_get` supplies the same public
revision for an individual ticket.

The batch tools do not inspect a scenario ID, private task goal, solution,
evaluation assertion, or verifier rule. The tools validate only caller-supplied
business parameters and database facts.

## Batch request

The sole update tool is `experimental_ticket_batch_update`.

```json
{
	"name": "experimental_ticket_batch_update",
	"arguments": {
		"tickets": [
			{"ticket_id": "selected-a", "expected_version": 1},
			{"ticket_id": "selected-b", "expected_version": 1}
		],
		"patch": {"priority": "urgent"},
		"request_id": "priority-run-001"
	}
}
```

The request contains between 1 and 25 unique ticket IDs. Each member has one
`expected_version` between 1 and `2**63 - 2`. Member order and JSON object key order
do not change request identity. The committed receipt sorts rows by `ticket_id`.

The common patch uses the existing editable fields:

| Field | Supported values |
| --- | --- |
| `subject` | Nonempty text, at most 200 characters |
| `description` | Text, at most 4000 characters |
| `status` | `open`, `in_progress`, or `resolved` |
| `priority` | `low`, `normal`, `high`, or `urgent` |
| `assignee` | A public business identifier or `null` |

A patch must contain at least one field. Identifiers use the existing ASCII
identifier format and 64-character limit. Tenant and permission settings belong
to the trusted store or server configuration, not tool arguments. Updates require
`ticket:write`. The tools reject empty, duplicate, oversized, or malformed sets.

## Atomic scope and durable identity

One batch request is one transaction. `BEGIN IMMEDIATE` serializes the version
checks, every row update, the complete initial readback, and the receipt insert.
Every member must exist in the bound tenant and have its supplied revision.
Every successful row advances its revision once, including a same-value patch.
The tool checks that every written row contains the requested patch and revision.

The complete readback success envelope must fit within 65536 UTF-8 bytes. The
update checks that limit before commit. Oversized public rows reject the entire
batch without a receipt. The bound also leaves room for MCP's JSON text and
structured-content copies within the client's existing response-frame limit.
No batch response silently truncates rows.

The atomic scope is at most 25 tickets with one common patch. Larger sets or
heterogeneous patches need several independent calls. Those calls do not make
the whole task one transaction. There is no workflow DSL or task-specific API.

A tenant-scoped `request_id` binds the operation type, canonical member IDs and
expected versions, and the patch. An identical retry returns the original receipt,
even after the database reopens or another request updates a member. A changed
payload or a request ID reused across single-ticket and batch updates produces
`idempotency_conflict` and preserves the original receipt.

The database format remains version 1. The existing `write_requests` table and
its four columns remain unchanged. Existing single-ticket fingerprints and
receipts remain readable.

## Committed receipt and complete readback

The update result contains `operation`, `request_id`, `tickets`, and `row_count`.
`operation` is `experimental_ticket_batch_update`. `tickets` contains every
committed public row, with its actual committed revision. The result does not
contain a task-completion score.

The sole batch readback tool is `experimental_ticket_batch_readback`.

```json
{
	"name": "experimental_ticket_batch_readback",
	"arguments": {
		"ticket_ids": ["selected-a", "selected-b"],
		"request_id": "priority-run-001"
	}
}
```

Readback requires `ticket:read`. Its IDs must equal the entire committed set.
A partial set, an extra ID, or a duplicate ID produces `invalid_arguments`.
A single-ticket receipt is not a batch receipt. The original single-ticket
readback likewise rejects a batch receipt with `not_found`.

The batch readback result has these fields:

| Field | Meaning |
| --- | --- |
| `operation` | `experimental_ticket_batch_update` |
| `request_id` | The original committed request ID |
| `committed_tickets` | Every original public row from the durable receipt |
| `tickets` | Every current public row from one read transaction |
| `row_count` | The complete committed membership count |
| `changed_ticket_ids` | Every member whose current revision differs from its committed revision |
| `matches_committed_version` | True exactly when `changed_ticket_ids` is empty |

Both row arrays use the same canonical order. A later write preserves the
original committed rows and appears in `changed_ticket_ids`. If later rows grow
beyond the response bound, readback returns `query_limit_exceeded`, not a partial
success. The MCP client also rejects incomplete or contradictory batch replies
as infrastructure errors. A dispatched update can already have committed when
its transport reply is lost. The same request ID and payload reconcile that case.

## Rejection and retry contract

The existing `ok/result` and `ok/error` envelopes and error codes remain intact.

| Error | State and retry meaning |
| --- | --- |
| `invalid_arguments` | No batch writes or receipt. The caller can correct an unused request. |
| `permission_denied` | No writes. The bound principal lacks the required permission. |
| `not_found` on update | No writes. At least one member is absent from the bound tenant. |
| `version_conflict` | No writes or receipt. `details.conflicts` lists every stale member's ID, expected revision, and current revision. |
| `temporary_failure` | Retryable database contention. The same request ID and payload can be retried. |
| `idempotency_conflict` | A committed request ID already binds another payload or operation. |
| `query_limit_exceeded` during update | The complete initial readback is too large. The whole transaction rolls back. |
| `storage_error` | The transaction rolls back all row writes and the receipt insert. |

A transport failure has an unknown outcome until readback or an identical retry
reconciles the durable receipt. It is an infrastructure error, not a model failure
or a successful training example.

## Registry and normal CLI integration

The controller explicitly loads the frozen registry with
`load_business_registry(path, expected_sha256)`. `registry.tasks(split, tools=...)`
and `registry.task_for_case(task_id, tools=...)` receive the arm's public schemas.
`registry.case_for_task(task_id)` is controller-only. Its private `changes` stay in
the independent validator after tool execution closes.

`TicketEnvironment` accepts `registry`, `registry_sha256`, and
`experimental_batch_updates`. `business_environment_registration` accepts the
same registry settings and existing budgets, then returns the bound
`environment_id`. The supplied digest must match `BusinessRegistry.registry_sha256`.
An omitted digest uses the explicitly loaded registry's verified digest.

`benchmark-ticket-environment` and `benchmark-ticket-run` accept
`--business-registry`, `--business-registry-sha256`, and
`--experimental-batch-updates`. The registry path and digest are required together.
Experimental benchmark opt-in requires that explicit registry. The normal runner
checks frozen task membership, seeds, runtime limits, and arm identity. Legacy
calibration, suite, prompt, and default CLI behavior remain supported.

The JSON worker accepts only an optional `experimental_batch_updates` boolean
beside its existing initialization settings. It receives business data and public
JSON actions. It receives no registry case, private `changes`, or scoring target.

## Controller-only pairing and audit

`TicketEnvironment.pairing_receipt` returns a detached dictionary captured after
successful initialization, before actor execution. Each world has a new opaque
`environment_instance_id`. The receipt contains actual initial business-data and
public-observation fingerprints, actual environment and schema identities, the
trusted experimental flag, the full business budget, and the shared reference
fingerprint. Initial database revisions must be one and the receipt table empty.
Attestation consumes no actor RPC. Tool and arm differences are excluded from the
initial public-observation fingerprint.

`TicketEnvironment.business_audit` returns a detached cached dictionary after a
known `evaluate()` result. The cache remains available after `close()` removes the
private database. Before known evaluation, or after unknown transport or scoring,
the property raises `TicketEnvironmentScoringError` instead of inventing metrics.

The audit records final business completion, historical incorrect writes, omitted
final field values, required writes, required ticket receipts, verified readbacks,
and false completion. A repaired historical error remains an incorrect write.
The existing final-state evaluator can still report completion after repair.
Both facts remain visible to the controller. An explicit fail declaration does
not count as false completion. Idempotent receipt replay counts one committed
event, not another write.

Both properties are controller-only. They are absent from `Task`,
`public_metadata`, worker initialization, actor messages, experience, retrieval,
and training. Neither property exposes the private database or a private case.

## Row and transport cost

The worker's existing cost keys retain their names. Their write units are rows:

| Counter | Unit |
| --- | --- |
| `write_attempts` | Requested ticket row updates, including rejected attempts. A supplied N-member batch contributes N. |
| `committed_writes` | New committed ticket row writes. A new N-member batch contributes N. |
| `idempotent_retries` | Rows covered by a replayed receipt. An identical N-member retry contributes N and zero new writes. |
| `dispatch_requests` | Tool transport requests, distinct from row work. |

The worker reconstructs known request identities from durable receipts on reopen.
The MCP client also exposes row-based `write_attempts` and `readback_rows`.
`readback_rows` counts current rows returned by successful readback. Transport
bytes, dispatch time, setup, cleanup, failed responses, and unknown outcomes remain
separate. A receipt replay is not counted as a new database write.

[Operations verification](../output/business-workgroup-20261126-001/role-reports/operations/report.md)
records focused checks and authored CPU comparisons. Those results do not establish
an LLM completion improvement, a latency improvement, or production customer impact.
