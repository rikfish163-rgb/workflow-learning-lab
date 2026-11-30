import json
import multiprocessing
import urllib.error
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from wll.model import ContextBudgetExceeded, LocalModel
from wll.prompt_context import CONTEXT_POLICY, compact_observations
from wll.protocol import fingerprint


def _serve_model(ready, request_log, response_body, status):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            request_log.write_text(json.dumps({
                "method": self.command,
                "path": self.path,
                "content_type": self.headers["Content-Type"],
                "body": json.loads(self.rfile.read(int(self.headers["Content-Length"]))),
            }))
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(response_body)))
            self.end_headers()
            self.wfile.write(response_body)
            self.wfile.flush()

    server = HTTPServer(("127.0.0.1", 0), Handler)
    ready.send(f"http://127.0.0.1:{server.server_port}/v1/")
    ready.close()
    server.serve_forever(poll_interval=0.02)


@contextmanager
def _model_server(tmp_path, response, *, status=200):
    body = response if type(response) is bytes else json.dumps(response).encode()
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    request_log = tmp_path / "request.json"
    process = context.Process(target=_serve_model, args=(sender, request_log, body, status),
                              daemon=True)
    process.start()
    sender.close()
    try:
        assert receiver.poll(10), "CPU HTTP fixture did not start"
        yield receiver.recv(), request_log
    finally:
        receiver.close()
        process.terminate()
        process.join(timeout=5)
        assert not process.is_alive()
        process.close()


def _response(text, *, prompt_tokens=123, completion_tokens=17, format_error=None, backend=None):
    return {
        "choices": [{"message": {"content": text}}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                  "total_tokens": 140},
        "format_error": format_error,
        "backend": backend,
    }


@pytest.mark.parametrize("configuration", [{}, {"json_output": False}, {"json_output": True}])
def test_normal_loopback_request_and_original_return_contract(tmp_path, configuration):
    messages = [{"role": "user", "content": "synthetic fixture input"}]
    backend = {"kind": "synthetic_cpu", "version": 1}
    text = ' \n{"action": "fixture"}\n '
    response = _response(text, backend=backend)
    with _model_server(tmp_path, response) as (endpoint, request_log):
        model = LocalModel(endpoint, "fixture-model", max_tokens=31, temperature=.4, timeout=2,
                           **configuration)
        result = model.generate(messages, seed=23)
        request = json.loads(request_log.read_text())
    expected_payload = {
        "model": "fixture-model", "messages": messages, "seed": 23,
        "max_tokens": 31, "temperature": .4,
    }
    if configuration.get("json_output", False):
        expected_payload["response_format"] = {"type": "json_object"}
    assert request == {
        "method": "POST", "path": "/v1/chat/completions",
        "content_type": "application/json", "body": expected_payload,
    }
    assert result == {
        "text": text, "prompt_tokens": 123, "completion_tokens": 17,
        "format_error": None, "backend": backend,
    }


@pytest.mark.parametrize("json_output", [None, 0, 1, -1, 0.0, 1.0, "true", "false", [], {}])
def test_json_output_requires_an_actual_bool(json_output):
    with pytest.raises(ValueError, match="^json_output must be a bool$"):
        LocalModel("http://127.0.0.1:1/v1", "fixture-model", json_output=json_output)


@pytest.mark.parametrize("json_output", [False, True])
@pytest.mark.parametrize("text", [
    " \n<think>fixture reasoning</think>\ninvalid JSON output\n ",
    '{"unknown_result": ["fixture"]}\n',
    "",
    None,
    {"unknown_result": "fixture"},
])
def test_content_and_format_error_preserve_usage_for_owning_boundary(tmp_path, json_output, text):
    backend = {"unrecognized_backend": ["fixture"]}
    format_error = {"unrecognized_format_error": "fixture"}
    response = _response(text, format_error=format_error, backend=backend)
    with _model_server(tmp_path, response) as (endpoint, _request_log):
        result = LocalModel(endpoint, "fixture-model", json_output=json_output).generate([], 17)
    assert result == {
        "text": text, "prompt_tokens": 123, "completion_tokens": 17,
        "format_error": format_error, "backend": backend,
    }


@pytest.mark.parametrize("json_output", [False, True])
@pytest.mark.parametrize("usage", [
    {"prompt_tokens": 0, "completion_tokens": 0},
    {"prompt_tokens": None, "completion_tokens": "unknown"},
    {"prompt_tokens": True, "completion_tokens": False},
])
def test_usage_values_pass_through_without_coercion(tmp_path, json_output, usage):
    response = _response("fixture")
    response["usage"] = usage
    with _model_server(tmp_path, response) as (endpoint, _request_log):
        result = LocalModel(endpoint, "fixture-model", json_output=json_output).generate([], 17)
    for key, value in usage.items():
        assert result[key] == value
        assert type(result[key]) is type(value)


@pytest.mark.parametrize("json_output", [False, True])
def test_missing_usage_raises_without_fabricating_cost(tmp_path, json_output):
    response = _response("fixture")
    del response["usage"]
    with _model_server(tmp_path, response) as (endpoint, _request_log):
        model = LocalModel(endpoint, "fixture-model", json_output=json_output)
        with pytest.raises(KeyError, match="usage"):
            model.generate([], 17)


@pytest.mark.parametrize("json_output", [False, True])
def test_malformed_protocol_json_continues_to_raise(tmp_path, json_output):
    with _model_server(tmp_path, b"invalid JSON") as (endpoint, _request_log):
        model = LocalModel(endpoint, "fixture-model", json_output=json_output)
        with pytest.raises(json.JSONDecodeError):
            model.generate([], 17)


@pytest.mark.parametrize("body,exception", [
    (b"invalid JSON", json.JSONDecodeError),
    ({"usage": {"prompt_tokens": 40, "completion_tokens": 7, "total_tokens": 47}}, KeyError),
])
def test_prepared_response_parse_failure_retains_known_receipt_without_changing_error(tmp_path, body, exception):
    messages = [{"role": "system", "content": "Use public tools."},
                {"role": "user", "content": "Read ticket facts."}]
    with _model_server(tmp_path, body) as (endpoint, request_log):
        model = LocalModel(
            endpoint, "fixture-model", max_tokens=32, context_tokens=4096,
            context_policy=CONTEXT_POLICY, token_counter=lambda messages: 40,
        )
        with pytest.raises(exception) as caught:
            model.generate(messages, 43)
        sent = json.loads(request_log.read_text())["body"]["messages"]
    error = caught.value
    assert error.request_dispatched is True
    assert error.context_preparation["messages_sha256"] == fingerprint(sent)
    assert error.context_preparation["prepared_prompt_tokens"] == 40
    assert sent == compact_observations(messages)[0]
    if exception is KeyError:
        assert error.usage == body["usage"] and error.usage_complete is True
    else:
        assert error.usage is None and error.usage_complete is False


@pytest.mark.parametrize("usage,complete_flag,expected,complete", [
    ({"prompt_tokens": True, "completion_tokens": 7, "total_tokens": 47}, None,
     {"prompt_tokens": None, "completion_tokens": 7, "total_tokens": 47}, False),
    ({"prompt_tokens": 40, "completion_tokens": -1, "total_tokens": 47}, None,
     {"prompt_tokens": 40, "completion_tokens": None, "total_tokens": 47}, False),
    ({"prompt_tokens": 40, "completion_tokens": "7", "total_tokens": 47}, None,
     {"prompt_tokens": 40, "completion_tokens": None, "total_tokens": 47}, False),
    ({"prompt_tokens": 40, "completion_tokens": 7, "total_tokens": 99}, None,
     {"prompt_tokens": 40, "completion_tokens": 7, "total_tokens": 99}, False),
    ({"prompt_tokens": 40, "completion_tokens": 7, "total_tokens": 47}, False,
     {"prompt_tokens": 40, "completion_tokens": 7, "total_tokens": 47}, False),
    ({"prompt_tokens": 40, "completion_tokens": 7, "total_tokens": 47}, True,
     {"prompt_tokens": 40, "completion_tokens": 7, "total_tokens": 47}, True),
])
def test_http_failure_preserves_only_valid_counters_and_explicit_completeness(
    tmp_path, usage, complete_flag, expected, complete,
):
    body = {"error": {"message": "private failure sentinel"}, "usage": usage}
    if complete_flag is not None:
        body["usage_complete"] = complete_flag
    with _model_server(tmp_path, body, status=503) as (endpoint, _request_log):
        with pytest.raises(urllib.error.HTTPError) as caught:
            LocalModel(endpoint, "fixture-model").generate([], 17)
    error = caught.value
    assert error.request_dispatched is True and error.context_preparation is None
    assert error.usage == expected and error.usage_complete is complete


@pytest.mark.parametrize("json_output", [False, True])
@pytest.mark.parametrize("status,error,exception", [
    (503, {"error": {"message": "fixture failure"}}, urllib.error.HTTPError),
    (400, {"error": {"code": "context_budget_exceeded"}}, ContextBudgetExceeded),
])
def test_existing_http_and_context_errors_propagate(tmp_path, json_output, status, error, exception):
    with _model_server(tmp_path, error, status=status) as (endpoint, _request_log):
        model = LocalModel(endpoint, "fixture-model", json_output=json_output)
        with pytest.raises(exception):
            model.generate([], 17)
