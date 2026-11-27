from pathlib import Path
from types import SimpleNamespace

import pytest

from wll.prompts import (
    DEFAULT_VERSION,
    SYSTEMS,
    TICKET_JSON_SYSTEM,
    TICKET_JSON_SYSTEM_V2,
    TICKET_JSON_SYSTEM_V3,
    TICKET_JSON_V3_SOURCES,
    initial_messages,
)

# These fixtures use static public instruction clauses from the train branches
# of wll/ticket_suite.py. They contain no trajectory or scoring material.
PUBLIC_TRAINING_INSTRUCTIONS = (
    "set the status of the ticket with subject 'Dashboard access request' to 'resolved'.",
    "reopen the resolved ticket with subject 'Billing confirmation' by setting "
    "status to 'open' and priority to 'high'.",
    "set priority to 'urgent' for every in-progress ticket with priority 'low'.",
)

# Fixed public legacy prompt text protects existing registered caller behavior.
LEGACY_TICKET_V1 = """Process the requested business task through the supplied
JSON tools. Return one JSON object with "name" and "arguments" per turn, without
Python, markdown fences, or extra prose. Use the actual tool responses.

Read the tool schemas, retrieve product documentation with document_search,
query the current ticket and related business records, and perform only the
requested changes. Use the observed version and a stable request_id for each
write. Verify a committed update through ticket_readback. Handle observable
parameter errors, version conflicts and temporary failures within the budget.
Call finish only after checking the requested result. If the task cannot be
completed use its explicit failure status. Follow the trusted authorization
scope and the supplied public tool contracts.
"""

LEGACY_TICKET_V2_EXTENSION = """

Check each response's ok field before continuing. Use the following public
tool contracts when choosing the next call.
Before the first write, retrieve its version and idempotency documentation
through document_search.
- After ticket_update returns ok=true, use its result.request_id for readback.
- After version_conflict, call ticket_get, inspect its current version, then
  retry the requested patch with that observed expected_version.
- After a temporary retryable write error, retry the identical payload with
  its original request_id.
- If ticket_readback returns not_found, inspect the ticket and the actual write
  response to determine which update remains to be committed. Correct that
  update or its identifiers before another readback call.
- If a request ID is already bound to a different payload, use a fresh request
  ID for the new payload and inspect the current ticket version.
Use SQL result.columns with result.rows to interpret query results.
"""


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("ticket-json-v1", LEGACY_TICKET_V1),
        ("ticket-json-v2", LEGACY_TICKET_V1 + LEGACY_TICKET_V2_EXTENSION),
    ],
)
def test_legacy_ticket_prompts_remain_byte_identical(version, expected):
    assert SYSTEMS[version] == expected


@pytest.mark.parametrize("instruction", PUBLIC_TRAINING_INSTRUCTIONS)
@pytest.mark.parametrize("version", ("ticket-json-v1", "ticket-json-v2", "ticket-json-v3"))
def test_ticket_prompt_entry_uses_only_public_task_fields(instruction, version):
    task = SimpleNamespace(supervisor="Synthetic support operator", instruction=instruction)

    assert initial_messages(task, version) == [
        {"role": "system", "content": SYSTEMS[version]},
        {"role": "user", "content": f"Supervisor: {task.supervisor}\nTask: {instruction}"},
    ]


def test_ticket_v3_extends_the_fixed_legacy_prompt():
    expected_prefix = LEGACY_TICKET_V1 + LEGACY_TICKET_V2_EXTENSION

    assert TICKET_JSON_SYSTEM == LEGACY_TICKET_V1
    assert TICKET_JSON_SYSTEM_V2 == expected_prefix
    assert TICKET_JSON_SYSTEM_V3.startswith(expected_prefix)
    assert SYSTEMS["ticket-json-v3"] == TICKET_JSON_SYSTEM_V3


@pytest.mark.parametrize(
    "required_check",
    (
        "internal completion checklist",
        "each requested field",
        "complete candidate set",
        "pre-write values",
        "immediately call ticket_readback",
        "committed_ticket and the current ticket",
        "final public SQL verification",
        "every checklist item",
        "retained selected IDs",
        "within the budget, call finish with status fail",
        "only as business facts",
    ),
)
def test_ticket_v3_completion_checks_are_present(required_check):
    extension = " ".join(TICKET_JSON_SYSTEM_V3[len(TICKET_JSON_SYSTEM_V2):].split())

    assert required_check in extension


def test_ticket_v3_provenance_contains_only_public_sources():
    repository = Path(__file__).resolve().parents[1]
    allowed_sources = {
        "wll/ticket_tools.py",
        "wll/ticket_workflow.py",
        "data/ticket-retrieval-training-documents.json",
        "wll/ticket_suite.py",
    }
    allowed_metadata = {"kind", "path", "entry_point", "partition", "fields"}

    assert {source["path"] for source in TICKET_JSON_V3_SOURCES} == allowed_sources
    for source in TICKET_JSON_V3_SOURCES:
        assert set(source) <= allowed_metadata
        assert (repository / source["path"]).is_file()


def test_ticket_v3_instruction_provenance_is_train_only():
    instruction_sources = [
        source for source in TICKET_JSON_V3_SOURCES
        if source["kind"] == "public_training_instruction"
    ]

    assert instruction_sources == [{
        "kind": "public_training_instruction",
        "path": "wll/ticket_suite.py",
        "entry_point": "suite_tasks",
        "partition": "train",
        "fields": ("instruction",),
    }]


def test_ticket_v3_registration_metadata_stays_out_of_policy_messages():
    task = SimpleNamespace(
        supervisor="Synthetic support operator",
        instruction=PUBLIC_TRAINING_INSTRUCTIONS[0],
    )
    messages = initial_messages(task, "ticket-json-v3")

    assert all(set(message) == {"role", "content"} for message in messages)
    for source in TICKET_JSON_V3_SOURCES:
        assert all(source["path"] not in message["content"] for message in messages)


def test_default_prompt_entry_keeps_the_existing_version():
    task = SimpleNamespace(
        supervisor="Synthetic support operator",
        instruction=PUBLIC_TRAINING_INSTRUCTIONS[0],
    )

    assert DEFAULT_VERSION == "appworld-v2"
    assert initial_messages(task)[0] == {"role": "system", "content": SYSTEMS[DEFAULT_VERSION]}


def test_unknown_prompt_version_is_rejected_at_entry():
    task = SimpleNamespace(
        supervisor="Synthetic support operator",
        instruction=PUBLIC_TRAINING_INSTRUCTIONS[0],
    )

    with pytest.raises(ValueError, match="unknown prompt version"):
        initial_messages(task, "ticket-json-unknown")
