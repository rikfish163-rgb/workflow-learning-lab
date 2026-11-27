import pytest
from test_token_labels import Tokenizer

from wll.protocol import Episode, Step, Task
from wll.training import encode_target, export_first_attempt_examples


def test_recovery_context_is_kept_but_failed_action_is_not_a_positive_target():
    task = Task("synthetic_1", "synthetic", "train", "Count the records")
    failed = Step("print(records['items'])", "Execution failed. TypeError: list indices must be integers")
    fixed = Step("print(len(records))", "3")
    episode = Episode(task, "test-double", 17, [failed, fixed], True, "completed")
    rows = export_first_attempt_examples([episode])
    assert len(rows) == 1
    assert rows[0]["step_index"] == 1
    messages = rows[0]["messages"]
    assert messages[-3:] == [
        {"role": "assistant", "content": failed.action},
        {"role": "user", "content": failed.observation},
        {"role": "assistant", "content": fixed.action},
    ]
    encoded = encode_target(Tokenizer(), messages, 10000)
    targets = bytes(x for x in encoded["labels"] if x != -100).decode()
    assert targets == fixed.action + "</end>"
    assert rows[0]["target_selection"] == "exclude_observed_errors_v2"


def test_policy_rejection_and_generation_failure_cannot_be_sft_targets():
    steps = [Step("import os", "Execution failed. Policy restriction: import not permitted"),
             Step("", "Generation failed: missing final answer"),
             Step("print(1)", "1")]
    episode = Episode(Task("synthetic_1", "synthetic", "train", "Print one"),
                      "test-double", 17, steps, True, "completed")
    rows = export_first_attempt_examples([episode])
    assert [r["step_index"] for r in rows] == [2]
    assert len(rows[0]["messages"]) == 7  # system, task, two old action/observation pairs, target


def test_error_mention_in_an_ordinary_observation_does_not_discard_valid_action():
    episode = Episode(Task("synthetic_1", "synthetic", "train", "Read an error log"),
                      "test-double", 17,
                      [Step("print(log)", "The log contains the phrase Execution failed.")],
                      True, "completed")
    assert len(export_first_attempt_examples([episode])) == 1


def test_native_json_api_failure_is_retained_as_context_and_excluded_as_target():
    failed = Step('{"name":"spotify__login","arguments":{}}',
                  '{"ok":false,"error_type":"ObservedAPIError",'
                  '"message":"Invalid credentials","status_code":401}')
    corrected = Step('{"name":"spotify__login","arguments":{"password":"synthetic"}}',
                     '{"ok":true,"result":{"access_token":"synthetic"}}')
    episode = Episode(Task("synthetic_1", "synthetic", "train", "Synthetic login"),
                      "test-double", 17, [failed, corrected], True, "completed",
                      metadata={"prompt_version": "native-json-v1"})
    rows = export_first_attempt_examples([episode])
    assert [row["step_index"] for row in rows] == [1]
    assert rows[0]["messages"][-2]["content"] == failed.observation


@pytest.mark.parametrize("prompt_version", ["ticket-json-v1", "ticket-json-v2"])
def test_rejected_nonjson_tool_action_is_context_only_after_successful_correction(prompt_version):
    failed = Step("Please update the ticket.",
                  '{"ok":false,"error":{"code":"invalid_arguments"}}')
    corrected = Step('{"name":"ticket_get","arguments":{"ticket_id":"synthetic"}}',
                     '{"ok":true,"result":{"ticket_id":"synthetic"}}')
    episode = Episode(
        Task("synthetic_1", "synthetic", "train", "Synthetic ticket"), "test-double",
        17, [failed, corrected], True, "completed",
        metadata={"prompt_version": prompt_version})
    rows = export_first_attempt_examples([episode])
    assert [row["step_index"] for row in rows] == [1]
    assert rows[0]["messages"][-2]["content"] == failed.observation
