"""Observable context preparation behavior for JSON workflow histories."""

import copy
import hashlib
import json
import sys
import types

import pytest

from wll.model import ContextBudgetExceeded, LocalModel
from wll.prompt_context import (
    CONTEXT_POLICY,
    CONTEXT_SCHEMA,
    compact_observations,
    context_model_options,
    load_context_policy,
    prepare_observations,
)
from wll.prompts import initial_messages
from wll.protocol import Episode, Task, fingerprint
from wll.runner import extract_code, run_episode
from wll.training import export_first_attempt_examples


def history():
    reply = {"ok": True, "result": {"text": "Public documentation " * 80}}
    return [
        {"role": "system", "content": "Use the public JSON tools."},
        {"role": "user", "content": "Resolve the requested ticket."},
        {"role": "assistant", "content": '{"name":"document_search","arguments":{"query":"version"}}'},
        {"role": "user", "content": json.dumps(reply)},
        {"role": "assistant", "content": '{"name":"document_search","arguments":{"query":"version"}}'},
        {"role": "user", "content": json.dumps(reply)},
        {"role": "assistant", "content": '{"name":"ticket_update","arguments":{"request_id":"write-1"}}'},
        {"role": "user", "content": '{"ok":false,"error":{"code":"version_conflict"}}'},
    ]


def count_characters(messages):
    return sum(len(message["content"]) for message in messages)


class Response:
    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def read(self, *_):
        return json.dumps({
            "choices": [{"message": {"content": '{"name":"ticket_get","arguments":{}}'}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 5},
        }).encode()


class Opener:
    def __init__(self):
        self.requests = []

    def open(self, request, *, timeout):
        self.requests.append(json.loads(request.data))
        return Response()


def test_references_preserve_actions_order_and_every_public_observation():
    original = history()
    untouched = copy.deepcopy(original)
    prepared, receipt = compact_observations(original)
    assert original == untouched
    assert prepared[1] == original[1]
    assert prepared[2::2] == original[2::2]
    replies = [json.loads(message["content"]) for message in prepared[3::2]]
    assert [reply["observation_id"] for reply in replies] == [1, 2, 3]
    assert replies[0]["value"] == json.loads(original[3]["content"])
    assert replies[1] == {"observation_id": 2, "observation_ref": 1}
    assert replies[2]["value"] == json.loads(original[7]["content"])
    assert receipt == {"observations": 3, "unique_observations": 2, "observation_references": 1}
    assert count_characters(prepared) < count_characters(original)


def test_a_changed_readback_is_a_new_observation():
    original = history()
    original[3]["content"] = '{"ok":true,"result":{"version":1}}'
    original[5]["content"] = '{"ok":true,"result":{"version":2}}'
    prepared, receipt = compact_observations(original)
    assert receipt["observation_references"] == 0
    assert json.loads(prepared[3]["content"])["value"]["result"]["version"] == 1
    assert json.loads(prepared[5]["content"])["value"]["result"]["version"] == 2


def test_non_json_errors_and_extra_user_context_keep_their_values():
    original = history()
    original[7]["content"] = "Transport retry requested by the public tool."
    extra = {"role": "user", "content": "A previous verified training observation may apply."}
    prepared, _ = compact_observations([*original, extra])
    assert json.loads(prepared[7]["content"])["value"] == original[7]["content"]
    assert prepared[-1] == extra


def test_model_sends_the_prepared_history_with_its_full_generation_reserve():
    prepared, _ = compact_observations(history())
    model = LocalModel(
        "http://127.0.0.1:12345/v1", "fixture", max_tokens=64,
        context_tokens=count_characters(prepared) + 64, token_counter=count_characters,
        context_policy=CONTEXT_POLICY,
    )
    model.opener = opener = Opener()
    result = model.generate(history(), seed=43)
    assert opener.requests[0]["messages"] == prepared
    assert opener.requests[0]["max_tokens"] == 64
    assert result["context_preparation"]["prepared_prompt_tokens"] + 64 == model.context_tokens
    assert result["context_preparation"]["observation_references"] == 1
    assert result["context_preparation"]["raw_prompt_tokens"] > model.context_tokens


def test_unique_content_that_cannot_fit_is_rejected_before_transport():
    prepared, _ = compact_observations(history())
    model = LocalModel(
        "http://127.0.0.1:12345/v1", "fixture", max_tokens=64,
        context_tokens=count_characters(prepared) + 63, token_counter=count_characters,
        context_policy=CONTEXT_POLICY,
    )
    model.opener = opener = Opener()
    with pytest.raises(ContextBudgetExceeded) as caught:
        model.generate(history(), seed=43)
    assert opener.requests == []
    assert caught.value.context_preparation["prepared_prompt_tokens"] + 64 > model.context_tokens


@pytest.mark.parametrize("wrapper", [
    "{}", "```\n{}\n```", "```python\n{}\n```", "<think>Inspect the public read.</think>\n{}",
])
def test_pressure_omits_an_old_successful_read_and_preserves_sensitive_turns(wrapper):
    original = history()[:2]
    old_result = {"ok": True, "result": {"rows": [["older ticket facts " * 200]]}}
    turns = [
        ("business_query", old_result),
        ("ticket_update", {"ok": True, "result": {"request_id": "write-1"}}),
        ("ticket_readback", {"ok": True, "result": {"version": 2}}),
        ("document_search", {"ok": True, "result": {"hits": ["retain the latest documentation"]}}),
        ("document_search", {"ok": False, "error": {"code": "invalid_arguments"}}),
        ("business_query", {"ok": True, "result": {"rows": [["current ticket facts"]]}}),
    ]
    for name, reply in turns:
        original.extend([
            {"role": "assistant", "content": json.dumps({"name": name, "arguments": {}})},
            {"role": "user", "content": json.dumps(reply)},
        ])
    original[2]["content"] = wrapper.format(original[2]["content"])
    original_copy = copy.deepcopy(original)
    expected, _ = compact_observations(original, omitted_reads=[1])
    limit = count_characters(expected)
    prepared, receipt, tokens = prepare_observations(original, count_characters, limit)
    assert prepared == expected and tokens == limit
    assert receipt["omitted_read_observations"] == [1]
    assert prepared[2::2] == original[2::2]
    values = [json.loads(message["content"]) for message in prepared[3::2]]
    assert values[0] == {"observation_id": 1, "omitted_read": True}
    assert [value["value"] for value in values[1:]] == [value for _, value in turns[1:]]
    assert original == original_copy


@pytest.mark.parametrize("wrapper", ["```\n{}\n```", "<think>Read the ticket.</think>\n{}"])
def test_runner_and_training_retain_raw_extracted_actions_with_exact_omission_history(wrapper):
    task = Task("context_1", "context", "train", "Read public ticket facts.")
    turns = [
        ("business_query", {"ok": True, "result": {"rows": [["older facts " * 300]]}}),
        *[("ticket_get", {"ok": True, "result": {"version": i}}) for i in range(4)],
        ("business_query", {"ok": True, "result": {"rows": [["latest facts"]]}}),
        ("finish", {"ok": True, "result": {"accepted": True}}),
    ]
    raw_actions = [json.dumps({"name": name, "arguments": {}}) for name, _ in turns]
    raw_actions[0] = wrapper.format(raw_actions[0])
    full_history = initial_messages(task, "ticket-json-v2")
    for raw, (_, reply) in zip(raw_actions[:-1], turns[:-1], strict=True):
        full_history.extend([
            {"role": "assistant", "content": raw},
            {"role": "user", "content": json.dumps(reply)},
        ])
    expected, _ = compact_observations(full_history, omitted_reads=[1])
    limit = count_characters(compact_observations(full_history)[0]) - 1
    assert count_characters(expected) <= limit

    class PreparedOpener:
        def __init__(self):
            self.requests = []

        def open(self, request, *, timeout):
            payload = json.loads(request.data)
            raw = raw_actions[len(self.requests)]
            self.requests.append(payload)

            class PreparedResponse(Response):
                def read(self, *_):
                    return json.dumps({
                        "choices": [{"message": {"content": raw}}],
                        "usage": {"prompt_tokens": count_characters(payload["messages"]),
                                  "completion_tokens": 2},
                    }).encode()

            return PreparedResponse()

    class World:
        index = 0
        closed = False

        def execute(self, text):
            assert text == extract_code(raw_actions[self.index])
            reply = turns[self.index][1]
            self.index += 1
            return json.dumps(reply)

        def completed(self):
            return self.index == len(turns)

        def evaluate(self):
            return self.completed()

        def close(self):
            self.closed = True

    model = LocalModel(
        "http://127.0.0.1:12345/v1", "synthetic-context", max_tokens=32,
        context_tokens=limit + 32, token_counter=count_characters, context_policy=CONTEXT_POLICY,
    )
    model.opener = opener = PreparedOpener()
    world = World()
    episode = run_episode(
        task, lambda: world, model, max_steps=7, seed=43, prompt_version="ticket-json-v2",
    )
    assert episode.success and world.closed and len(episode.steps) == 7
    assert episode.steps[0].raw_response == raw_actions[0]
    assert episode.metadata["omitted_read_observations"] == {"6": [1]}
    assert opener.requests[-1]["messages"] == expected
    assert count_characters(expected) + 32 <= model.context_tokens
    for row in export_first_attempt_examples([Episode.from_dict(episode.to_dict())]):
        assert row["messages"][:-1] == opener.requests[row["step_index"]]["messages"]
        assert row["messages"][-1]["content"] == episode.steps[row["step_index"]].action


@pytest.mark.parametrize("error", [ConnectionError("synthetic transport"), TimeoutError("synthetic timeout")])
@pytest.mark.parametrize("omit_old_read", [False, True])
def test_failed_prepared_transport_preserves_the_original_exception_and_receipt(error, omit_old_read):
    messages = history()
    omitted_reads = []
    if omit_old_read:
        messages = history()[:2]
        turns = [
            ("business_query", {"ok": True, "result": {"rows": [["older facts " * 300]]}}),
            *[("ticket_get", {"ok": True, "result": {"version": index}}) for index in range(4)],
            ("business_query", {"ok": True, "result": {"rows": [["latest facts"]]}}),
        ]
        for name, reply in turns:
            messages.extend([
                {"role": "assistant", "content": json.dumps({"name": name, "arguments": {}})},
                {"role": "user", "content": json.dumps(reply)},
            ])
        omitted_reads = [1]
    prepared, _ = compact_observations(messages, omitted_reads=omitted_reads)
    unomitted, _ = compact_observations(messages)
    limit = count_characters(unomitted) - int(omit_old_read)
    model = LocalModel(
        "http://127.0.0.1:12345/v1", "fixture", max_tokens=64,
        context_tokens=limit + 64, token_counter=count_characters,
        context_policy=CONTEXT_POLICY,
    )

    class FailedOpener(Opener):
        def open(self, request, *, timeout):
            self.requests.append(json.loads(request.data))
            raise error

    model.opener = opener = FailedOpener()
    with pytest.raises(type(error)) as caught:
        model.generate(messages, seed=43)
    assert caught.value is error
    assert error.request_dispatched is True
    assert error.context_preparation["messages_sha256"] == fingerprint(opener.requests[0]["messages"])
    assert error.context_preparation["prepared_prompt_tokens"] == count_characters(prepared)
    assert error.context_preparation["raw_prompt_tokens"] == count_characters(messages)
    assert opener.requests[0]["messages"] == prepared
    assert error.context_preparation.get("omitted_read_observations", []) == omitted_reads
    assert error.usage is None and error.usage_complete is False


def test_pressure_does_not_omit_a_definition_needed_by_a_later_reference():
    original = history()
    original.extend(original[6:8] * 7)
    recent = {"ok": True, "result": {"hits": ["more recent result"]}}
    original.extend([
        {"role": "assistant", "content": original[2]["content"]},
        {"role": "user", "content": json.dumps(recent)},
    ])
    expected, _ = compact_observations(original)
    prepared, receipt, _ = prepare_observations(original, count_characters, 1000)
    assert prepared == expected and "omitted_read_observations" not in receipt
    assert json.loads(prepared[5]["content"]) == {"observation_id": 2, "observation_ref": 1}


def test_existing_model_requests_keep_their_history():
    model = LocalModel("http://127.0.0.1:12345/v1", "fixture", max_tokens=64)
    model.opener = opener = Opener()
    result = model.generate(history(), seed=43)
    assert opener.requests[0]["messages"] == history()
    assert "context_preparation" not in result


def test_context_exception_keeps_supported_codeact_error_messages():
    assert str(ContextBudgetExceeded("codeact_model_context_budget")) == "codeact_model_context_budget"


def test_training_export_reconstructs_the_actor_context_with_full_raw_actions():
    from wll.protocol import Episode, Step, Task
    from wll.training import export_first_attempt_examples

    raw_action = ' \n{"name":"document_search","arguments":{"query":"version"}}\n'
    action = raw_action.strip()
    reply = '{"ok":true,"result":{"text":"Public version contract"}}'
    episode = Episode(
        Task("training_1", "training", "train", "Resolve a ticket."),
        "fixture", 43, [
            Step(action, reply, 20, 10, 0.1, raw_action),
            Step(action, reply, 30, 10, 0.1, raw_action),
            Step('{"name":"finish","arguments":{"status":"success"}}',
                 '{"ok":true,"result":{"accepted":true}}', 40, 10, 0.1),
        ], True, "completed", metadata={
            "prompt_version": "ticket-json-v2", "context_policy": CONTEXT_POLICY,
        },
    )
    rows = export_first_attempt_examples([episode])
    final_history = rows[-1]["messages"][:-1]
    assert final_history[2]["content"] == final_history[4]["content"] == raw_action
    assert json.loads(final_history[5]["content"]) == {"observation_id": 2, "observation_ref": 1}
    assert rows[-1]["messages"][-1]["content"] == episode.steps[-1].action


SERVING_TEMPLATE = {
    "tokenize": False, "add_generation_prompt": True,
    "enable_thinking": False, "add_special_tokens": False,
}
EXPECTED = {
    "context_tokens": 16384, "max_tokens": 1024, "template": SERVING_TEMPLATE,
    "model_repo": "Qwen/Qwen3.5-9B",
}


def frozen_policy(tmp_path):
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    files = {}
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        (tokenizer / name).write_text(f"CPU fixture for {name}")
        files[name] = hashlib.sha256((tokenizer / name).read_bytes()).hexdigest()
    policy = {
        "schema_version": CONTEXT_SCHEMA, "policy": CONTEXT_POLICY,
        "context_tokens": 16384, "reserved_generation_tokens": 1024,
        "tokenizer": {
            "model_repo": "Qwen/Qwen3.5-9B", "revision": "fixture-revision", "files_sha256": files,
        },
        "template": dict(SERVING_TEMPLATE),
    }
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(policy))
    return path, fingerprint(policy), tokenizer, policy


def test_policy_is_absent_without_any_context_input():
    assert load_context_policy(None, None, None, **EXPECTED) is None


@pytest.mark.parametrize("omitted", [0, 1, 2])
def test_partial_context_inputs_are_refused(tmp_path, omitted):
    inputs = list(frozen_policy(tmp_path)[:3])
    inputs[omitted] = None
    with pytest.raises(ValueError, match="frozen policy and tokenizer directory"):
        load_context_policy(*inputs, **EXPECTED)


def test_frozen_policy_binds_local_tokenizer_assets(tmp_path):
    path, sha, tokenizer, policy = frozen_policy(tmp_path)
    assert load_context_policy(path, sha, tokenizer, **EXPECTED) == policy
    with pytest.raises(ValueError, match="frozen SHA256"):
        load_context_policy(path, "0" * 64, tokenizer, **EXPECTED)
    (tokenizer / "chat_template.jinja").write_text("changed")
    with pytest.raises(ValueError, match="tokenizer assets"):
        load_context_policy(path, sha, tokenizer, **EXPECTED)
    (tokenizer / "chat_template.jinja").unlink()
    with pytest.raises(ValueError, match="tokenizer assets"):
        load_context_policy(path, sha, tokenizer, **EXPECTED)
    path.unlink()
    with pytest.raises(ValueError, match="context policy"):
        load_context_policy(path, sha, tokenizer, **EXPECTED)


@pytest.mark.parametrize(("expectation", "message"), [
    ({"context_tokens": 8192}, "generation envelope"),
    ({"max_tokens": 512}, "generation envelope"),
    ({"template": {**SERVING_TEMPLATE, "enable_thinking": True}}, "generation envelope"),
    ({"model_repo": "other/model"}, "serving model tokenizer"),
])
def test_policy_must_match_the_explicit_serving_expectations(tmp_path, expectation, message):
    path, sha, tokenizer, _ = frozen_policy(tmp_path)
    with pytest.raises(ValueError, match=message):
        load_context_policy(path, sha, tokenizer, **{**EXPECTED, **expectation})


def test_policy_validation_never_imports_the_tokenizer_runtime(tmp_path, monkeypatch):
    path, sha, tokenizer, policy = frozen_policy(tmp_path)
    monkeypatch.setitem(sys.modules, "transformers", None)
    assert load_context_policy(path, sha, tokenizer, **EXPECTED) == policy
    with pytest.raises(ValueError, match="local tokenizer"):
        context_model_options(policy, tokenizer)


def fake_transformers(name):
    """Harness-only stand-in for the tokenizer runtime. Counts are not model tokens."""
    calls = []

    class Tokenizer:
        is_fast = True

        def apply_chat_template(self, messages, **options):
            calls.append(("template", options))
            return "|".join(message["content"] for message in messages)

        def __call__(self, text, **options):
            calls.append(("encode", options))
            return {"input_ids": list(text)}

    Tokenizer.__name__ = name

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(path, **options):
            calls.append(("load", path, options))
            return Tokenizer()

    return types.SimpleNamespace(AutoTokenizer=AutoTokenizer), calls


def test_model_options_count_the_non_thinking_template_from_local_files(tmp_path, monkeypatch):
    _, _, tokenizer, policy = frozen_policy(tmp_path)
    module, calls = fake_transformers("Qwen2TokenizerFast")
    monkeypatch.setitem(sys.modules, "transformers", module)
    options = context_model_options(policy, tokenizer)
    assert set(options) == {"context_tokens", "context_policy", "token_counter"}
    assert (options["context_tokens"], options["context_policy"]) == (16384, CONTEXT_POLICY)
    assert options["token_counter"]([{"role": "user", "content": "abc"}]) == 3
    assert calls == [
        ("load", tokenizer, {"local_files_only": True, "trust_remote_code": False}),
        ("template", {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}),
        ("encode", {"add_special_tokens": False}),
    ]


def test_model_options_refuse_an_unregistered_tokenizer(tmp_path, monkeypatch):
    _, _, tokenizer, policy = frozen_policy(tmp_path)
    module, _ = fake_transformers("LlamaTokenizerFast")
    monkeypatch.setitem(sys.modules, "transformers", module)
    with pytest.raises(ValueError, match="registered Qwen tokenizer"):
        context_model_options(policy, tokenizer)
