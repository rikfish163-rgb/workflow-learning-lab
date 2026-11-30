"""Real CPU HTTP fixtures exercise the gateway and existing inference clients."""

import http.client
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest

from scripts import benchmark_inference_service as bench
from scripts import run_business_adapter_evaluation as evaluation
from wll import benchmark, study_analysis
from wll.model import ContextBudgetExceeded, LocalModel
from wll.prompt_context import CONTEXT_POLICY
from wll.protocol import Task, fingerprint
from wll.vllm_gateway import VLLMGateway, create_server, make_handler

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "synthetic-cpu-vllm-gateway"
PRIVATE_PROMPT = "PRIVATE_GATEWAY_PROMPT_629c"
PRIVATE_RESPONSE = "PRIVATE_GATEWAY_RESPONSE_18ad"
BACKEND = {
    "model_id": MODEL_ID, "kind": "synthetic_cpu", "revision": "fixture-v1",
    "recipe": {"max_model_len": 4096, "max_num_seqs": 4, "enable_prefix_caching": False},
}
EXPECTED_BACKEND = {
    **BACKEND,
    "gateway_capabilities": {
        "response_format": [{"type": "json_object"}],
        "response_format_enforcement": "upstream",
    },
}


def token_counts(prompt=12, completion=7):
    return {
        "prompt_tokens": prompt, "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }


def request_body(**changes):
    return {
        "model": MODEL_ID, "messages": [{"role": "user", "content": PRIVATE_PROMPT}],
        "max_tokens": 32, "temperature": 0, "seed": 17, **changes,
    }


def json_completion(**changes):
    return {
        "id": "cpu-upstream-001", "object": "chat.completion", "model": MODEL_ID,
        "choices": [{
            "index": 0, "message": {"role": "assistant", "content": PRIVATE_RESPONSE},
            "finish_reason": "stop",
        }],
        "usage": token_counts(), **changes,
    }


def stream_chunk(content=None, *, finish=None, usage=None, model=MODEL_ID):
    delta = {} if content is None else {"content": content}
    return {
        "id": "cpu-upstream-001", "object": "chat.completion.chunk", "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        "usage": usage,
    }


def event(payload, *, newline=b"\n"):
    text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return b"data: " + text.encode() + newline + newline


def wait_for(predicate, *, timeout=5):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "CPU fixture did not reach its expected state"
        time.sleep(0.01)


@contextmanager
def upstream_server(callback):
    state = SimpleNamespace(
        requests=[], errors=[], active=0, peak=0, health_calls=0, ready=True,
        entered=threading.Event(), all_entered=threading.Event(), release=threading.Event(),
    )
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args):
            pass

        def json_response(self, body, *, status=200, media_type="application/json"):
            raw = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", media_type)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            self.wfile.write(raw)
            self.wfile.flush()

        def begin(self, *, chunked=True):
            self.chunked = chunked
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            if chunked:
                self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

        def send(self, raw):
            if self.chunked:
                raw = f"{len(raw):x}\r\n".encode() + raw + b"\r\n"
            self.wfile.write(raw)
            self.wfile.flush()

        def end_stream(self):
            if self.chunked:
                self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

        def do_GET(self):
            assert self.path == "/health"
            with lock:
                state.health_calls += 1
            self.json_response({}, status=200 if state.ready else 503)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                state.requests.append({"path": self.path, "body": body})
                state.active += 1
                state.peak = max(state.peak, state.active)
                if state.active == 4:
                    state.all_entered.set()
            state.entered.set()
            try:
                callback(self, body)
            except OSError:
                # The gateway deliberately closes upstream sockets on failure.
                pass
            except Exception as error:
                state.errors.append(error)
            finally:
                with lock:
                    state.active -= 1

    Handler.control = state
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    owner = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    owner.start()
    state.endpoint = f"http://127.0.0.1:{server.server_port}/v1"
    try:
        yield state
    finally:
        state.release.set()
        server.shutdown()
        server.server_close()
        owner.join(timeout=5)
        assert not owner.is_alive()
        assert not state.errors


def configured_gateway(upstream="http://127.0.0.1:19002/v1", **changes):
    return VLLMGateway(**{
        "model_id": MODEL_ID, "backend": BACKEND,
        "plan_sha256": "1" * 64, "source_sha256": "2" * 64,
        "worker_receipt_sha256": "3" * 64, "upstream_endpoint": upstream,
        "request_timeout_seconds": 10, "socket_timeout_seconds": 2,
        "max_context": 4096, **changes,
    })


@contextmanager
def running_gateway(upstream, **configuration):
    gateway = configured_gateway(upstream.endpoint, **configuration)
    server = create_server(gateway, port=0)
    owner = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    owner.start()

    def stop():
        server.shutdown()
        server.server_close()
        owner.join(timeout=5)
        assert not owner.is_alive()
        assert server.active_handlers == 0

    try:
        yield SimpleNamespace(
            gateway=gateway, server=server, owner=owner, stop=stop,
            endpoint=f"http://127.0.0.1:{server.server_port}/v1",
        )
    finally:
        stop()
        assert gateway.accounting()["accounting_complete"]


def http_request(endpoint, *, body=None, path="/v1/chat/completions", method="POST"):
    address = urlsplit(endpoint)
    connection = http.client.HTTPConnection(address.hostname, address.port, timeout=5)
    try:
        raw = body if isinstance(body, bytes) else json.dumps(body).encode()
        connection.request(
            method, path, body=raw if method == "POST" else None,
            headers={"Content-Type": "application/json", "Connection": "close"},
        )
        response = connection.getresponse()
        return response.status, response.read(), dict(response.getheaders())
    finally:
        connection.close()


def closed_rows(service, count=1):
    wait_for(lambda: len(service.gateway.closed_requests()) >= count)
    return service.gateway.closed_requests()


def streamed_measurement(service, **changes):
    body = request_body(stream=True, stream_options={"include_usage": True}, **changes)
    prompt = bench.FrozenPrompt("p-0001", 12, 0, json.dumps(body).encode())
    return bench.stream_request(
        service.endpoint, prompt, model_id=MODEL_ID, timeout_seconds=5,
    )


def normal_stream(handler, _body):
    counts = token_counts()
    handler.begin()
    handler.send(b": keepalive\n\n")
    handler.send(event(stream_chunk("")))
    handler.send(event(stream_chunk(PRIVATE_RESPONSE)))
    handler.send(event(stream_chunk(" second content event")))
    handler.send(event(stream_chunk(finish="stop", usage=counts)))
    handler.send(event({"model": MODEL_ID, "choices": [], "usage": counts}))
    handler.send(event("[DONE]"))
    handler.end_stream()


def test_local_model_uses_normal_json_contract_and_trusted_backend():
    backend = json.loads(json.dumps(BACKEND))

    def respond(handler, _body):
        handler.json_response(json_completion(
            backend={"kind": "untrusted_upstream_value"}, generation_seconds=999,
            format_error=None,
        ))

    with upstream_server(respond) as upstream, running_gateway(upstream, backend=backend) as service:
        backend["recipe"]["max_model_len"] = 1
        model = LocalModel(service.endpoint, MODEL_ID, max_tokens=31, temperature=.4)
        result = model.generate(request_body()["messages"], seed=23)
        row = closed_rows(service)[0]
        assert result == {
            "text": PRIVATE_RESPONSE, "prompt_tokens": 12, "completion_tokens": 7,
            "format_error": None, "backend": EXPECTED_BACKEND,
        }
        assert upstream.requests == [{
            "path": "/v1/chat/completions", "body": request_body(
                max_tokens=31, temperature=.4, seed=23, stream=False, n=1,
            ),
        }]
        assert row["status"] == "completed" and row["usage_complete"]
        assert row["upstream_request_id"] == "cpu-upstream-001"
        assert 0 <= row["generation_seconds"] <= row["request_seconds"]
        assert row["generation_seconds_scope"] == "gateway_request_roundtrip"
        status, raw, _headers = http_request(service.endpoint, body=request_body())
        data = json.loads(raw)
        assert status == 200 and data["backend"] == EXPECTED_BACKEND
        assert data["generation_seconds"] < 999
        assert data["generation_seconds_scope"] == "gateway_request_roundtrip"
        rows = closed_rows(service, 2)
        counts = service.gateway.accounting()
        assert counts["known_prompt_tokens"] == 24
        assert counts["known_completion_tokens"] == 14
        assert counts["known_total_tokens"] == 38
        assert counts["token_cost_complete"]
        assert PRIVATE_PROMPT not in json.dumps(rows + [counts])
        assert PRIVATE_RESPONSE not in json.dumps(rows + [counts])
        rows[0]["usage"]["completion_tokens"] = 900
        assert service.gateway.closed_requests()[0]["usage"]["completion_tokens"] == 7


@pytest.mark.parametrize("streaming", [False, True])
def test_optional_response_format_forwarding_preserves_legacy_requests(streaming):
    json_content = json.dumps({"kind": "synthetic_cpu_fixture"})

    def respond(handler, body):
        content = json_content if "response_format" in body else PRIVATE_RESPONSE
        if body["stream"]:
            handler.begin()
            handler.send(event(stream_chunk(content)))
            handler.send(event(stream_chunk(finish="stop", usage=token_counts())))
            handler.send(event("[DONE]"))
            handler.end_stream()
        else:
            handler.json_response(json_completion(choices=[{
                "index": 0, "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }]))

    with upstream_server(respond) as upstream, running_gateway(upstream) as service:
        for constrained in (False, True):
            body = request_body(stream=streaming)
            if streaming:
                body["stream_options"] = {"include_usage": True}
            if constrained:
                body["response_format"] = {"type": "json_object"}
            status, raw, _headers = http_request(service.endpoint, body=body)
            assert status == 200
            expected_content = json_content if constrained else PRIVATE_RESPONSE
            if streaming:
                assert event(stream_chunk(expected_content)) in raw
                assert raw.endswith(event("[DONE]"))
            else:
                result = json.loads(raw)
                assert result["choices"][0]["message"]["content"] == expected_content
                assert result["backend"] == EXPECTED_BACKEND
            row = closed_rows(service, int(constrained) + 1)[-1]
            assert row["usage"] == token_counts() and row["usage_complete"]
            assert 0 <= row["generation_seconds"] <= row["request_seconds"]
        assert [row["json_constrained"] for row in service.gateway.closed_requests()] == [False, True]
        assert "response_format" not in upstream.requests[0]["body"]
        assert upstream.requests[1]["body"]["response_format"] == {"type": "json_object"}
        for received in upstream.requests:
            assert received["body"]["messages"] == request_body()["messages"]
            assert received["body"]["max_tokens"] == 32
            assert received["body"]["temperature"] == 0
            assert received["body"]["seed"] == 17
        counts = service.gateway.accounting()
        assert counts["json_constrained_requests"] == 1
        assert counts["upstream_attempts"] == counts["completed_requests"] == 2
        assert counts["known_completion_tokens"] == 14 and counts["known_total_tokens"] == 38
        assert counts["accounting_complete"] and counts["token_cost_complete"]


@pytest.mark.parametrize("response_format", [
    None, "json_object", True, 1, [], {}, {"type": "text"}, {"type": "json_schema"},
    {"type": "JSON_object"}, {"type": []}, {"type": "json_object", "strict": True},
])
def test_response_format_requires_the_exact_json_object_shape(response_format):
    with upstream_server(normal_stream) as upstream, running_gateway(upstream) as service:
        status, raw, _headers = http_request(
            service.endpoint, body=request_body(response_format=response_format),
        )
        assert status == 400 and json.loads(raw)["error"]["code"] == "invalid_response_format"
        row = closed_rows(service)[0]
        assert not row["json_constrained"] and row["status"] == "rejected"
        assert not row["admitted"] and not row["upstream_attempted"]
        assert row["generation_seconds"] is None and row["request_seconds"] >= 0
        assert row["usage"] == dict.fromkeys(token_counts())
        assert not upstream.requests
        counts = service.gateway.accounting()
        assert counts["json_constrained_requests"] == counts["upstream_attempts"] == 0
        assert counts["accounting_complete"] and counts["token_cost_complete"]


@pytest.mark.parametrize("changes,code", [
    ({"model": "undeclared-model"}, "wrong_model"),
    ({"messages": []}, "invalid_messages"),
    ({"arbitrary": PRIVATE_PROMPT}, "unsupported_request_fields"),
    ({"stream_options": {"include_usage": True}}, "invalid_stream_options"),
    ({"temperature": 10**400}, "invalid_generation_parameters"),
])
def test_streaming_request_validation_precedes_response_format_validation(changes, code):
    with upstream_server(normal_stream) as upstream, running_gateway(upstream) as service:
        status, raw, _headers = http_request(
            service.endpoint, body=request_body(response_format=None, **changes),
        )
        assert status == 400 and json.loads(raw)["error"]["code"] == code
        assert not closed_rows(service)[0]["json_constrained"]
        assert not upstream.requests


@pytest.mark.parametrize("streaming", [False, True])
def test_json_constrained_failure_retains_request_cost(streaming):
    def fail(handler, body):
        assert body["response_format"] == {"type": "json_object"}
        failure = {"error": {"message": PRIVATE_PROMPT}, "usage": token_counts()}
        if body["stream"]:
            handler.begin()
            handler.send(b"event: error\n" + event(failure))
            handler.end_stream()
        else:
            handler.json_response(failure, status=503)

    with upstream_server(fail) as upstream, running_gateway(upstream) as service:
        status, raw, _headers = http_request(
            service.endpoint, body=request_body(
                response_format={"type": "json_object"}, stream=streaming,
            ),
        )
        assert status == (200 if streaming else 503)
        assert PRIVATE_PROMPT.encode() not in raw and b"[DONE]" not in raw
        row = closed_rows(service)[0]
        assert row["json_constrained"] and row["status"] == "failed"
        assert row["usage"] == token_counts() and row["usage_complete"]
        assert 0 <= row["generation_seconds"] <= row["request_seconds"]
        counts = service.gateway.accounting()
        assert counts["json_constrained_requests"] == counts["failed_requests"] == 1
        assert counts["failed_known_completion_tokens"] == 7
        assert counts["accounting_complete"] and counts["token_cost_complete"]


def test_json_constrained_timeout_records_unknown_cost():
    def stalled(handler, body):
        assert body["response_format"] == {"type": "json_object"}
        assert handler.control.release.wait(timeout=8)

    with upstream_server(stalled) as upstream:
        with running_gateway(upstream, request_timeout_seconds=.25) as service:
            status, raw, _headers = http_request(
                service.endpoint, body=request_body(response_format={"type": "json_object"}),
            )
            assert status == 504 and b"request_timeout" in raw
            row = closed_rows(service)[0]
            assert row["json_constrained"] and row["status"] == "timeout"
            assert row["upstream_attempted"] and not row["usage_complete"]
            assert row["request_seconds"] >= .25
            counts = service.gateway.accounting()
            assert counts["json_constrained_requests"] == counts["unknown_usage_requests"] == 1
            assert counts["known_completion_tokens"] == 0
            assert counts["accounting_complete"] and not counts["token_cost_complete"]
            upstream.release.set()


def test_response_format_capabilities_are_static_and_detached():
    gateway = configured_gateway()
    capabilities = gateway.backend["gateway_capabilities"]
    assert capabilities == EXPECTED_BACKEND["gateway_capabilities"]
    assert gateway.health(probe=False)["backend"] == EXPECTED_BACKEND
    capabilities["response_format"][0]["type"] = "text"
    assert gateway.backend["gateway_capabilities"] == EXPECTED_BACKEND["gateway_capabilities"]


@pytest.mark.parametrize("changes,code", [
    ({"model": "undeclared-model"}, "wrong_model"),
    ({"backend": {"arbitrary": True}}, "unsupported_request_fields"),
    ({"messages": [{"role": "tool", "content": "text"}]}, "invalid_messages"),
    ({"max_tokens": 0}, "invalid_generation_parameters"),
    ({"temperature": float("nan")}, "invalid_generation_parameters"),
    ({"temperature": 10**400}, "invalid_generation_parameters"),
    ({"seed": True}, "invalid_generation_parameters"),
    ({"stream": "true"}, "invalid_stream"),
    ({"n": 2}, "single_sequence_required"),
    ({"stream_options": {"include_usage": True}}, "invalid_stream_options"),
])
def test_shared_validation_rejects_before_any_upstream_request(changes, code):
    with upstream_server(normal_stream) as upstream, running_gateway(upstream) as service:
        status, raw, _headers = http_request(service.endpoint, body=request_body(**changes))
        assert status == 400 and json.loads(raw)["error"]["code"] == code
        assert not upstream.requests
        row = closed_rows(service)[0]
        assert row["status"] == "rejected" and not row["admitted"]
        counts = service.gateway.accounting()
        assert counts["rejected_requests"] == 1 and counts["failed_requests"] == 0
        assert counts["upstream_attempts"] == 0 and counts["token_cost_complete"]


@pytest.mark.parametrize("raw", [b"{", b'{"messages":"\xff"}', b"[]"])
def test_malformed_request_closes_a_rejected_row(raw):
    with upstream_server(normal_stream) as upstream, running_gateway(upstream) as service:
        status, response, _headers = http_request(service.endpoint, body=raw)
        assert status == 400
        assert json.loads(response)["error"]["code"] in {
            "invalid_request_body", "unsupported_request_fields",
        }
        assert closed_rows(service)[0]["status"] == "rejected"
        assert not upstream.requests


def test_request_byte_limit_and_transfer_encoding_are_rejected():
    with upstream_server(normal_stream) as upstream, running_gateway(upstream) as service:
        port = service.server.server_port
        for headers in (
            {"Content-Length": "2000001"},
            {"Content-Length": "1", "Transfer-Encoding": "chunked"},
        ):
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                connection.putrequest("POST", "/v1/chat/completions")
                for name, value in headers.items():
                    connection.putheader(name, value)
                connection.endheaders()
                response = connection.getresponse()
                assert response.status == 400
                assert json.loads(response.read())["error"]["code"] == "invalid_request_body"
            finally:
                connection.close()
        assert len(closed_rows(service, 2)) == 2
        assert not upstream.requests


def test_health_probes_without_generation_and_reports_registered_bindings():
    with upstream_server(normal_stream) as upstream, running_gateway(upstream) as service:
        status, raw, _headers = http_request(service.endpoint, method="GET", path="/health")
        health = json.loads(raw)
        assert status == 200 and health["ready"] and not health["busy"]
        assert health["backend"] == EXPECTED_BACKEND
        assert health["plan_sha256"] == "1" * 64
        assert health["source_sha256"] == "2" * 64
        assert health["worker_receipt_sha256"] == "3" * 64
        assert health["max_context"] == 4096 and health["max_concurrency"] == 4
        assert health["accounting"]["requests_received"] == 0
        assert upstream.health_calls == 1 and not upstream.requests
        upstream.ready = False
        assert not service.gateway.health()["ready"]
        service.gateway.close()
        assert not service.gateway.health()["ready"]
        assert upstream.health_calls == 2
        status, _raw, _headers = http_request(service.endpoint, method="GET", path="/v1/models")
        assert status == 404


def test_declared_output_limit_is_enforced_at_request_admission():
    with upstream_server(normal_stream) as upstream:
        with running_gateway(upstream, max_output_tokens=16) as service:
            status, raw, _headers = http_request(
                service.endpoint, body=request_body(max_tokens=17),
            )
            assert status == 400
            assert json.loads(raw)["error"]["code"] == "invalid_generation_parameters"
            assert not upstream.requests and not closed_rows(service)[0]["admitted"]


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("prompt,max_tokens,completion,exceeded", [
    (15360, 1024, 7, False),
    (15361, 1024, 7, True),
    (16000, 1024, 384, True),
    (15361, 512, 7, False),
])
def test_returned_context_budget_preserves_successful_cost(
    streaming, prompt, max_tokens, completion, exceeded,
):
    usage = token_counts(prompt, completion)
    backend = {
        **BACKEND, "recipe": {**BACKEND["recipe"], "max_model_len": 16384},
    }

    def respond(handler, _body):
        if streaming:
            handler.begin()
            handler.send(event(stream_chunk(PRIVATE_RESPONSE)))
            handler.send(event(stream_chunk(finish="length", usage=usage)))
            handler.send(event({"model": MODEL_ID, "choices": [], "usage": usage}))
            handler.send(event("[DONE]"))
            handler.end_stream()
        else:
            handler.json_response(json_completion(usage=usage))

    with upstream_server(respond) as upstream:
        with running_gateway(upstream, backend=backend, max_context=16384) as service:
            status, raw, _headers = http_request(
                service.endpoint, body=request_body(
                    max_tokens=max_tokens, stream=streaming,
                    **({"stream_options": {"include_usage": True}} if streaming else {}),
                ),
            )
            assert status == 200
            if streaming:
                assert raw.endswith(event("[DONE]")) and b"event: error" not in raw
                assert event({"model": MODEL_ID, "choices": [], "usage": usage}) in raw
            else:
                result = json.loads(raw)
                assert result["usage"] == usage
                assert result["backend"] == {
                    **backend, "gateway_capabilities": EXPECTED_BACKEND["gateway_capabilities"],
                }
            assert upstream.requests[0]["body"]["max_tokens"] == max_tokens
            row = closed_rows(service)[0]
            assert row["status"] == "completed" and row["terminal_received"]
            assert row["usage"] == usage and row["usage_complete"]
            assert row["requested_max_tokens"] == max_tokens
            assert row["max_context"] == 16384
            assert row["context_budget_exceeded"] is exceeded
            counts = service.gateway.accounting()
            assert counts["upstream_attempts"] == counts["completed_requests"] == 1
            assert counts["known_prompt_tokens"] == prompt
            assert counts["known_completion_tokens"] == completion
            assert counts["known_total_tokens"] == prompt + completion
            assert counts["context_budget_exceeded_requests"] == int(exceeded)
            assert counts["unknown_context_budget_requests"] == 0
            assert counts["accounting_complete"] and counts["token_cost_complete"]
            assert PRIVATE_PROMPT not in json.dumps([row, counts])
            assert PRIVATE_RESPONSE not in json.dumps([row, counts])


def test_closed_gateway_rejects_generation_without_dispatch():
    with upstream_server(normal_stream) as upstream, running_gateway(upstream) as service:
        service.gateway.close()
        status, raw, _headers = http_request(service.endpoint, body=request_body())
        assert status == 503 and json.loads(raw)["error"]["code"] == "gateway_closed"
        row = closed_rows(service)[0]
        assert row["status"] == "closed" and not row["upstream_attempted"]
        assert row["generation_seconds"] is None
        assert service.gateway.accounting()["token_cost_complete"]
        assert not upstream.requests


@pytest.mark.parametrize("chunked", [True, False])
def test_sse_content_arrives_before_tail_is_released(chunked):
    def gated(handler, _body):
        handler.begin(chunked=chunked)
        handler.send(event(stream_chunk("先到达"), newline=b"\r\n"))
        assert handler.control.release.wait(timeout=8)
        handler.send(event(stream_chunk("后来到达")))
        handler.send(event(stream_chunk(finish="stop")))
        handler.send(event({"choices": [], "model": MODEL_ID, "usage": token_counts()}))
        handler.send(event("[DONE]"))
        handler.end_stream()

    with upstream_server(gated) as upstream, running_gateway(upstream) as service:
        connection = http.client.HTTPConnection("127.0.0.1", service.server.server_port, timeout=5)
        try:
            body = request_body(stream=True, stream_options={"include_usage": True})
            connection.request("POST", "/v1/chat/completions", json.dumps(body).encode())
            response = connection.getresponse()
            first = response.read1(65536)
            assert response.status == 200 and "先到达".encode() in first
            assert "后来到达".encode() not in first and b"[DONE]" not in first
            assert not upstream.release.is_set()
            health = service.gateway.health()
            assert health["ready"] and health["busy"]
            counts = health["accounting"]
            assert counts["upstream_attempts"] == counts["pending_usage_requests"] == 1
            assert counts["upstream_responses"] == 1
            assert counts["closed_upstream_attempts"] == 0
            assert not counts["accounting_complete"] and not counts["token_cost_complete"]
            upstream.release.set()
            rest = response.read()
            assert "后来到达".encode() in rest and rest.endswith(b"data: [DONE]\n\n")
            row = closed_rows(service)[0]
            assert row["first_content_seconds"] <= row["last_content_seconds"]
            assert row["last_content_seconds"] <= row["usage_received_seconds"]
            assert row["usage_received_seconds"] <= row["generation_seconds"]
            assert row["usage_complete"] and row["terminal_received"]
        finally:
            upstream.release.set()
            connection.close()


def test_normal_benchmark_client_counts_terminal_usage_once():
    with upstream_server(normal_stream) as upstream, running_gateway(upstream) as service:
        measurement = streamed_measurement(service)
        assert measurement.status == "completed" and measurement.saw_done
        assert measurement.content_events == 2
        assert measurement.usage_state == "complete"
        assert measurement.usage["completion_tokens"] == 7
        row = closed_rows(service)[0]
        counts = service.gateway.accounting()
        assert row["usage"] == token_counts()
        assert counts["known_completion_tokens"] == 7
        assert counts["known_total_tokens"] == 19 and counts["token_cost_complete"]
        assert upstream.requests[0]["body"]["stream_options"] == {"include_usage": True}
        assert upstream.requests[0]["body"]["seed"] == 17


def test_gateway_collects_usage_when_client_does_not_request_usage_events():
    with upstream_server(normal_stream) as upstream, running_gateway(upstream) as service:
        status, raw, _headers = http_request(
            service.endpoint, body=request_body(stream=True),
        )
        assert status == 200 and b"[DONE]" in raw
        assert b'"choices": []' not in raw
        assert upstream.requests[0]["body"]["stream_options"] == {"include_usage": True}
        row = closed_rows(service)[0]
        assert row["usage_complete"] and row["usage"]["completion_tokens"] == 7


def test_sse_handles_split_utf8_bom_crlf_and_multiline_data():
    def fragmented(handler, _body):
        handler.begin()
        content = json.dumps(stream_chunk("你好👍"), ensure_ascii=False).encode()
        split = content.index(b'"choices"')
        wire = (
            b"\xef\xbb\xbf: heartbeat\r\n\r\n"
            + b"data: " + content[:split] + b"\rdata: " + content[split:] + b"\r\r"
            + event(stream_chunk(finish="stop"), newline=b"\r\n")
            + event({"model": MODEL_ID, "choices": [], "usage": token_counts()})
            + event("[DONE]", newline=b"\r\n")
        )
        for byte in wire:
            handler.send(bytes([byte]))
        handler.end_stream()

    with upstream_server(fragmented) as upstream, running_gateway(upstream) as service:
        measurement = streamed_measurement(service)
        assert measurement.status == "completed" and measurement.content_events == 1
        assert measurement.usage_state == "complete" and measurement.saw_done
        assert closed_rows(service)[0]["usage"] == token_counts()


@pytest.mark.parametrize("mode,code,known_tokens", [
    ("missing_done", "upstream_stream_interrupted", 7),
    ("missing_finish", "upstream_missing_finish", 7),
    ("invalid_finish", "upstream_incomplete_finish", 7),
    ("invalid_usage", "invalid_upstream_usage", 7),
    ("malformed_json", "invalid_upstream_stream", 0),
    ("content_after_finish", "upstream_content_after_finish", 7),
    ("error_event", "upstream_stream_error", 7),
    ("truncated_chunk", "upstream_transport_error", 0),
])
def test_stream_failures_preserve_known_cost_without_synthetic_completion(mode, code, known_tokens):
    def fail(handler, _body):
        handler.begin()
        handler.send(event(stream_chunk(PRIVATE_RESPONSE)))
        if mode == "malformed_json":
            handler.send(b"data: {broken\n\n")
        elif mode == "error_event":
            handler.send(b"event: error\n" + event({
                "error": {"message": PRIVATE_PROMPT}, "usage": token_counts(),
            }))
        elif mode == "truncated_chunk":
            handler.wfile.write(b"100\r\ndata: {")
            handler.wfile.flush()
            return
        else:
            if mode != "missing_finish":
                reason = "unknown" if mode == "invalid_finish" else "stop"
                handler.send(event(stream_chunk(finish=reason, usage=token_counts())))
            if mode == "content_after_finish":
                handler.send(event(stream_chunk("extra content")))
            counts = token_counts()
            if mode == "invalid_usage":
                counts["total_tokens"] = 99
            handler.send(event({"choices": [], "model": MODEL_ID, "usage": counts}))
            if mode != "missing_done":
                handler.send(event("[DONE]"))
        handler.end_stream()

    with upstream_server(fail) as upstream, running_gateway(upstream) as service:
        status, raw, _headers = http_request(
            service.endpoint, body=request_body(stream=True, stream_options={"include_usage": True}),
        )
        assert status == 200 and b"event: error" in raw
        assert b"[DONE]" not in raw
        assert PRIVATE_PROMPT.encode() not in raw
        row = closed_rows(service)[0]
        assert row["status"] == "failed" and row["error_code"] == code
        assert not row["terminal_received"]
        counts = service.gateway.accounting()
        assert counts["failed_known_completion_tokens"] == known_tokens
        assert counts["failed_requests"] == 1 and counts["accounting_complete"]
        assert counts["token_cost_complete"] == (known_tokens > 0 and mode != "invalid_usage")


@pytest.mark.parametrize("payload,code", [
    (b'{"value":NaN}', "invalid_upstream_stream"),
    (b'{"value":1e999}', "invalid_upstream_stream"),
    (json.dumps(stream_chunk("text", model="other-model")).encode(), "upstream_model_mismatch"),
    (b'{"choices":[{"index":1,"delta":{}}]}', "invalid_upstream_stream"),
    (b'{"choices":[{"delta":{"content":17}}]}', "invalid_upstream_stream"),
])
def test_invalid_sse_events_return_sanitized_errors_and_unknown_cost(payload, code):
    def respond(handler, _body):
        handler.begin()
        handler.send(b"data: " + payload + b"\n\n")
        handler.end_stream()

    with upstream_server(respond) as upstream, running_gateway(upstream) as service:
        status, raw, _headers = http_request(service.endpoint, body=request_body(stream=True))
        assert status == 200 and code.encode() in raw and b"[DONE]" not in raw
        row = closed_rows(service)[0]
        assert row["error_code"] == code and not row["terminal_received"]
        assert service.gateway.accounting()["unknown_usage_requests"] == 1


def test_oversized_unfinished_sse_frame_is_bounded_and_accounted():
    def respond(handler, _body):
        handler.begin()
        handler.send(b": " + b"x" * (1024 * 1024 + 1))
        handler.end_stream()

    with upstream_server(respond) as upstream, running_gateway(upstream) as service:
        status, raw, _headers = http_request(service.endpoint, body=request_body(stream=True))
        assert status == 200 and b"upstream_event_too_large" in raw
        assert b"[DONE]" not in raw
        row = closed_rows(service)[0]
        assert row["error_code"] == "upstream_event_too_large"
        assert row["status"] == "failed" and service.gateway.accounting()["accounting_complete"]
        assert service.gateway.accounting()["unknown_usage_requests"] == 1


@pytest.mark.parametrize("partial", [False, True])
def test_missing_stream_usage_is_explicit_unknown_cost(partial):
    def respond(handler, _body):
        handler.begin()
        handler.send(event(stream_chunk(PRIVATE_RESPONSE)))
        handler.send(event(stream_chunk(finish="stop")))
        if partial:
            handler.send(event({"choices": [], "usage": {"prompt_tokens": 12}}))
        handler.send(event("[DONE]"))
        handler.end_stream()

    with upstream_server(respond) as upstream, running_gateway(upstream) as service:
        measurement = streamed_measurement(service)
        assert measurement.status == "completed" and measurement.usage_state != "complete"
        row = closed_rows(service)[0]
        assert row["status"] == "completed" and not row["usage_complete"]
        counts = service.gateway.accounting()
        assert counts["unknown_usage_requests"] == 1 and not counts["token_cost_complete"]
        assert counts["known_prompt_tokens"] == (12 if partial else 0)
        assert counts["known_completion_tokens"] == 0
        assert row["requested_max_tokens"] == 32 and row["max_context"] == 4096
        assert row["context_budget_exceeded"] is (False if partial else None)
        assert counts["context_budget_exceeded_requests"] == 0
        assert counts["unknown_context_budget_requests"] == (0 if partial else 1)


@pytest.mark.parametrize("change,code", [
    ({"choices": []}, "invalid_upstream_json"),
    ({"choices": [{
        "message": {"content": PRIVATE_RESPONSE}, "finish_reason": {},
    }]}, "invalid_upstream_json"),
    ({"model": "other-model"}, "upstream_model_mismatch"),
    ({"usage": {"prompt_tokens": 12}}, "upstream_usage_missing"),
    ({"usage": {"prompt_tokens": 12, "completion_tokens": True}}, "invalid_upstream_usage"),
])
def test_invalid_json_responses_close_sanitized_failure_rows(change, code):
    def respond(handler, _body):
        handler.json_response(json_completion(**change))

    with upstream_server(respond) as upstream, running_gateway(upstream) as service:
        status, raw, _headers = http_request(service.endpoint, body=request_body())
        assert status == 502 and json.loads(raw)["error"]["code"] == code
        assert PRIVATE_PROMPT.encode() not in raw and PRIVATE_RESPONSE.encode() not in raw
        row = closed_rows(service)[0]
        assert row["status"] == "failed" and not row["terminal_received"]
        assert row["error_code"] == code
        if "usage" not in change:
            assert row["usage_complete"]
            assert service.gateway.accounting()["failed_known_completion_tokens"] == 7


@pytest.mark.parametrize("raw", [b"[1]", b"{", b'{"value":NaN}', b'{"value":1e999}'])
def test_unparseable_upstream_json_returns_a_closed_error(raw):
    def respond(handler, _body):
        handler.json_response(raw)

    with upstream_server(respond) as upstream, running_gateway(upstream) as service:
        status, response, _headers = http_request(service.endpoint, body=request_body())
        assert status == 502 and json.loads(response)["error"]["code"] == "invalid_upstream_json"
        assert closed_rows(service)[0]["status"] == "failed"
        assert service.gateway.accounting()["unknown_usage_requests"] == 1


def test_json_preserves_missing_total_as_unknown_and_excludes_structured_request_id():
    def respond(handler, _body):
        handler.json_response(json_completion(
            id={"private": PRIVATE_RESPONSE},
            usage={"prompt_tokens": 12, "completion_tokens": 7},
        ))

    with upstream_server(respond) as upstream, running_gateway(upstream) as service:
        result = LocalModel(service.endpoint, MODEL_ID).generate(request_body()["messages"], 17)
        assert result["completion_tokens"] == 7
        row = closed_rows(service)[0]
        assert row["upstream_request_id"] is None and not row["usage_complete"]
        counts = service.gateway.accounting()
        assert counts["known_completion_tokens"] == 7 and counts["known_total_tokens"] == 0
        assert counts["unknown_usage_requests"] == 1 and not counts["token_cost_complete"]
        assert PRIVATE_RESPONSE not in json.dumps(row)


@pytest.mark.parametrize("prompt", [12, 4065])
def test_upstream_http_failure_preserves_usage_and_sanitizes_error(prompt):
    usage = token_counts(prompt=prompt)

    def respond(handler, _body):
        handler.json_response({
            "error": {"message": PRIVATE_PROMPT}, "usage": usage,
        }, status=503)

    with upstream_server(respond) as upstream, running_gateway(upstream) as service:
        status, raw, _headers = http_request(service.endpoint, body=request_body())
        body = json.loads(raw)
        assert status == 503 and body["error"]["code"] == "upstream_http_error"
        assert body["usage"] == usage and PRIVATE_PROMPT.encode() not in raw
        row = closed_rows(service)[0]
        assert row["usage_complete"] and row["response_received"] and not row["terminal_received"]
        counts = service.gateway.accounting()
        assert counts["failed_known_completion_tokens"] == 7 and counts["token_cost_complete"]
        assert row["requested_max_tokens"] == 32 and row["max_context"] == 4096
        assert row["context_budget_exceeded"] is (prompt == 4065)
        assert counts["context_budget_exceeded_requests"] == int(prompt == 4065)
        assert counts["unknown_context_budget_requests"] == 0


def test_json_response_to_stream_request_is_a_protocol_failure():
    def respond(handler, _body):
        handler.json_response(json_completion())

    with upstream_server(respond) as upstream, running_gateway(upstream) as service:
        status, raw, _headers = http_request(service.endpoint, body=request_body(stream=True))
        assert status == 502 and json.loads(raw)["error"]["code"] == "upstream_non_sse_response"
        assert closed_rows(service)[0]["status"] == "failed"
        assert service.gateway.accounting()["unknown_usage_requests"] == 1


def test_unavailable_loopback_worker_is_unready_and_records_connection_failure():
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        upstream = SimpleNamespace(endpoint=f"http://127.0.0.1:{reserved.getsockname()[1]}/v1")
        with running_gateway(upstream) as service:
            assert not service.gateway.health()["ready"]
            status, raw, _headers = http_request(service.endpoint, body=request_body())
            assert status == 502 and json.loads(raw)["error"]["code"] == "upstream_transport_error"
            row = closed_rows(service)[0]
            assert row["upstream_attempted"] and not row["response_received"]
            counts = service.gateway.accounting()
            assert counts["upstream_attempts"] == counts["closed_upstream_attempts"] == 1
            assert counts["upstream_responses"] == 0 and counts["unknown_usage_requests"] == 1
            assert counts["accounting_complete"] and not counts["token_cost_complete"]


def test_local_model_receives_context_budget_exceeded_from_vllm_error():
    def respond(handler, _body):
        handler.json_response({
            "error": {"message": f"maximum context length exceeded {PRIVATE_PROMPT}"},
        }, status=400)

    with upstream_server(respond) as upstream, running_gateway(upstream) as service:
        model = LocalModel(service.endpoint, MODEL_ID)
        with pytest.raises(ContextBudgetExceeded):
            model.generate(request_body()["messages"], 17)
        row = closed_rows(service)[0]
        assert row["error_code"] == "context_budget_exceeded"
        assert row["context_budget_exceeded"] is True
        assert row["usage"]["prompt_tokens"] is None
        counts = service.gateway.accounting()
        assert counts["context_budget_exceeded_requests"] == 1
        assert counts["unknown_context_budget_requests"] == 0
        assert counts["unknown_usage_requests"] == 1
        assert counts["token_cost_complete"] is False


def _failed_client_benchmark(tmp_path, service, *, context_tokens=4096):
    class NoActionWorld:
        def execute(self, action):
            raise AssertionError("Failed or rejected generations must not execute actions")

        def completed(self):
            return False

        def evaluate(self):
            return False

        def close(self):
            pass

        @property
        def cost_summary(self):
            return {"business_audit": {
                "business_success": False, "false_completion": False,
                "incorrect_writes": 0, "omitted_writes": 0, "required_writes": 0,
                "required_receipts": 0, "verified_readbacks": 0,
            }}

    model = LocalModel(
        service.endpoint, MODEL_ID, max_tokens=32, temperature=0,
        context_tokens=context_tokens, context_policy=CONTEXT_POLICY, token_counter=lambda messages: 40,
    )
    task = Task("accounting_1", "accounting", "dev", "Read synthetic public facts.")
    plan = benchmark.build_plan(
        [task.task_id], model_id=MODEL_ID, environment_id="synthetic-accounting",
        expected_backend=service.gateway.backend, split="dev", seeds=[43], max_steps=1,
        max_tokens=32, temperature=0, request_timeout=model.timeout, prompt_version="ticket-json-v2",
        evidence_scope="synthetic_cpu", purpose="first_attempt_comparison", context_management={
            "policy": CONTEXT_POLICY, "context_tokens": context_tokens, "reserved_generation_tokens": 32,
        },
    )
    directory = tmp_path / "failed-benchmark"
    report = benchmark.run_benchmark(
        plan, fingerprint(plan), [task], model, lambda task: NoActionWorld(), output=directory,
    )
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
    common = {"task_ids": [task.task_id], "seeds": [43], "budget": {
        "context_tokens": context_tokens, "generation": plan["budget"],
    }}
    attempts = evaluation._attempts(common, events)
    prepared = evaluation._summarize_context_preparation({"original": attempts})["original"]
    return report, events, prepared


@pytest.mark.parametrize("usage", [
    None, token_counts(prompt=40), {"prompt_tokens": 40},
    {"prompt_tokens": True, "completion_tokens": 7, "total_tokens": 47},
    {"prompt_tokens": 40, "completion_tokens": -1, "total_tokens": 47},
    {"prompt_tokens": 40, "completion_tokens": 7, "total_tokens": 99},
])
def test_failed_client_request_preserves_preparation_and_known_usage_once(tmp_path, usage):
    def respond(handler, _body):
        handler.json_response({"error": {"message": PRIVATE_PROMPT}, "usage": usage}, status=503)

    with upstream_server(respond) as upstream, running_gateway(upstream) as service:
        report, events, prepared = _failed_client_benchmark(tmp_path, service)
        gateway_cost = service.gateway.accounting()
        row = closed_rows(service)[0]
    failure = next(event for event in events if event["event"] == "generation_failed")
    assert failure["error_type"] == "HTTPError" and failure["request_dispatched"] is True
    assert failure["context_preparation"]["prepared_prompt_tokens"] == 40
    if usage is None:
        assert failure["usage"] is None
    else:
        assert failure["usage"] == row["usage"]
    assert report["unknown_outcomes"] == report["infrastructure_errors"] == 1
    assert report["cost"]["generation_returns"] == report["cost"]["generated_steps"] == 0
    assert report["cost"]["generation_failures"] == 1
    assert report["cost"]["known_prompt_tokens"] == gateway_cost["known_prompt_tokens"]
    assert report["cost"]["known_completion_tokens"] == gateway_cost["known_completion_tokens"]
    assert report["cost"]["token_cost_complete"] is gateway_cost["token_cost_complete"]
    assert prepared["prepared_requests"] == prepared["failed_prepared_requests"] == 1
    assert prepared["raw_prompt_tokens"] == prepared["prepared_prompt_tokens"] == 40
    assert prepared["requests_without_preparation"] == 0 and prepared["preparation_accounting_complete"]
    cost = study_analysis._cost(report["cost"], events, benchmark.JOURNAL_VERSION, report)
    assert cost["coverage"]["token_usage_records"] == int(gateway_cost["token_cost_complete"])
    assert cost["coverage"]["generation_calls_with_unknown_usage"] == int(not gateway_cost["token_cost_complete"])
    assert PRIVATE_PROMPT not in json.dumps(report) and PRIVATE_PROMPT not in json.dumps(failure)


@pytest.mark.parametrize("local", [False, True])
def test_context_rejection_distinguishes_local_zero_cost_and_upstream_unknown(tmp_path, local):
    def respond(handler, _body):
        handler.json_response({"error": {"message": "maximum context length exceeded"}}, status=400)

    with upstream_server(respond) as upstream, running_gateway(upstream) as service:
        report, events, prepared = _failed_client_benchmark(
            tmp_path, service, context_tokens=70 if local else 4096,
        )
        gateway_cost = service.gateway.accounting()
    rejection = next(event for event in events if event["event"] == "generation_rejected")
    assert rejection["request_dispatched"] is (not local)
    assert gateway_cost["upstream_attempts"] == int(not local)
    assert report["known_failures"] == report["completed"] == 1
    assert report["cost"]["generation_rejections"] == 1 and report["unknown_outcomes"] == 0
    assert report["cost"]["known_prompt_tokens"] == report["cost"]["known_completion_tokens"] == 0
    assert report["cost"]["token_cost_complete"] is local
    assert prepared["requests_rejected_before_transport"] == int(local)
    assert prepared["requests_rejected_by_gateway"] == int(not local)
    assert prepared["prepared_requests"] == 1 and prepared["preparation_accounting_complete"]
    cost = study_analysis._cost(report["cost"], events, benchmark.JOURNAL_VERSION, report)
    assert cost["coverage"]["generation_calls_with_unknown_usage"] == int(not local)


def test_upstream_context_rejection_retains_known_usage_without_changing_score(tmp_path):
    def respond(handler, _body):
        handler.json_response({"error": {"message": "maximum context length exceeded"},
                               "usage": token_counts(prompt=40)}, status=400)

    with upstream_server(respond) as upstream, running_gateway(upstream) as service:
        report, events, prepared = _failed_client_benchmark(tmp_path, service)
        gateway_cost = service.gateway.accounting()
    rejection = next(event for event in events if event["event"] == "generation_rejected")
    assert rejection["request_dispatched"] is True and rejection["usage_complete"] is True
    assert rejection["usage"] == token_counts(prompt=40)
    assert report["known_failures"] == report["completed"] == 1 and report["unknown_outcomes"] == 0
    assert report["cost"]["known_prompt_tokens"] == gateway_cost["known_prompt_tokens"] == 40
    assert report["cost"]["known_completion_tokens"] == gateway_cost["known_completion_tokens"] == 7
    assert report["cost"]["token_cost_complete"] and gateway_cost["token_cost_complete"]
    assert report["cost"]["generated_steps"] == report["cost"]["generation_returns"] == 0
    assert prepared["requests_rejected_by_gateway"] == 1
    assert prepared["requests_rejected_before_transport"] == 0
    assert prepared["prepared_requests"] == 1 and prepared["preparation_accounting_complete"]


def test_four_requests_reach_upstream_concurrently_and_fifth_is_bounded():
    def gated(handler, _body):
        assert handler.control.release.wait(timeout=8)
        handler.json_response(json_completion())

    with upstream_server(gated) as upstream, running_gateway(upstream) as service:
        with ThreadPoolExecutor(max_workers=4) as clients:
            futures = [clients.submit(http_request, service.endpoint, body=request_body()) for _ in range(4)]
            try:
                assert upstream.all_entered.wait(timeout=5)
                started = time.monotonic()
                status, raw, _headers = http_request(service.endpoint, body=request_body())
                assert status == 429 and json.loads(raw)["error"]["code"] == "busy"
                assert time.monotonic() - started < 2
                status, raw, _headers = http_request(service.endpoint, method="GET", path="/health")
                counts = json.loads(raw)["accounting"]
                assert status == 200 and counts["active_requests"] == 4
                assert counts["upstream_attempts"] == counts["pending_usage_requests"] == 4
                assert counts["rejected_requests"] == 1 and not counts["token_cost_complete"]
            finally:
                upstream.release.set()
            assert all(future.result(timeout=5)[0] == 200 for future in futures)
        rows = closed_rows(service, 5)
        counts = service.gateway.accounting()
        assert upstream.peak == counts["peak_active_requests"] == 4
        assert counts["completed_requests"] == counts["upstream_attempts"] == 4
        assert counts["known_completion_tokens"] == 28 and counts["known_total_tokens"] == 76
        assert counts["token_cost_complete"] and counts["accounting_complete"]
        assert [row["closed_sequence"] for row in rows] == list(range(1, 6))
        assert rows[0]["status"] == "rejected" and rows[0]["request_id"] == 5
        assert len({row["request_id"] for row in rows}) == 5


def test_http_handler_capacity_is_bounded_even_for_slow_request_bodies():
    def gated(handler, _body):
        assert handler.control.release.wait(timeout=8)
        handler.json_response(json_completion())

    with upstream_server(gated) as upstream, running_gateway(upstream) as service:
        slow_clients = []
        with ThreadPoolExecutor(max_workers=4) as clients:
            futures = [clients.submit(http_request, service.endpoint, body=request_body()) for _ in range(4)]
            try:
                assert upstream.all_entered.wait(timeout=5)
                for _ in range(2):
                    client = socket.create_connection(("127.0.0.1", service.server.server_port), timeout=5)
                    client.sendall(
                        b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                        b"Content-Length: 1\r\n\r\n",
                    )
                    slow_clients.append(client)
                wait_for(lambda: service.server.active_handlers == 6)
                status, raw, _headers = http_request(service.endpoint, body=request_body())
                assert status == 429 and json.loads(raw)["error"]["code"] == "busy"
                assert service.server.active_handlers == 6
                row = closed_rows(service)[0]
                assert row["kind"] == "http_capacity" and row["error_code"] == "http_capacity"
                assert not row["upstream_attempted"]
            finally:
                for client in slow_clients:
                    client.close()
                upstream.release.set()
            assert all(future.result(timeout=5)[0] == 200 for future in futures)
        closed_rows(service, 7)
        assert service.gateway.accounting()["upstream_attempts"] == 4


@pytest.mark.parametrize("stage", ["headers", "body", "stream", "after_usage"])
def test_request_deadline_closes_timeout_and_keeps_known_or_unknown_cost(stage):
    def stalled(handler, _body):
        if stage == "body":
            handler.send_response(200)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", "512")
            handler.end_headers()
        elif stage in {"stream", "after_usage"}:
            handler.begin()
            handler.send(event(stream_chunk(PRIVATE_RESPONSE)))
            if stage == "after_usage":
                handler.send(event(stream_chunk(finish="stop")))
                handler.send(event({"choices": [], "usage": token_counts()}))
        assert handler.control.release.wait(timeout=8)

    with upstream_server(stalled) as upstream:
        with running_gateway(upstream, request_timeout_seconds=.25) as service:
            streaming = stage in {"stream", "after_usage"}
            status, raw, _headers = http_request(
                service.endpoint, body=request_body(
                    stream=streaming, **({"stream_options": {"include_usage": True}} if streaming else {}),
                ),
            )
            assert status == (200 if streaming else 504)
            assert b"request_timeout" in raw and b"[DONE]" not in raw
            row = closed_rows(service)[0]
            assert row["status"] == "timeout" and row["error_code"] == "request_timeout"
            assert row["request_seconds"] >= .25 and not row["terminal_received"]
            counts = service.gateway.accounting()
            assert counts["accounting_complete"] and counts["active_requests"] == 0
            assert counts["unknown_usage_requests"] == (0 if stage == "after_usage" else 1)
            assert counts["failed_known_completion_tokens"] == (7 if stage == "after_usage" else 0)
            assert counts["token_cost_complete"] == (stage == "after_usage")
            upstream.release.set()


@pytest.mark.parametrize("known_usage", [False, True])
def test_downstream_disconnect_preserves_observed_cost(known_usage):
    def gated(handler, _body):
        handler.begin()
        handler.send(event(stream_chunk(PRIVATE_RESPONSE)))
        assert handler.control.release.wait(timeout=8)
        if known_usage:
            handler.send(event(stream_chunk(finish="stop", usage=token_counts())))
        else:
            handler.send(event(stream_chunk("next content without usage")))
        handler.send(event("[DONE]"))
        handler.end_stream()

    with upstream_server(gated) as upstream, running_gateway(upstream) as service:
        client = socket.create_connection(("127.0.0.1", service.server.server_port), timeout=5)
        try:
            raw = json.dumps(request_body(stream=True)).encode()
            client.sendall(
                b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
                b"Content-Length: " + str(len(raw)).encode() + b"\r\n\r\n" + raw,
            )
            received = b""
            while PRIVATE_RESPONSE.encode() not in received:
                received += client.recv(65536)
            client.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            client.close()
            upstream.release.set()
            row = closed_rows(service)[0]
            assert row["status"] == "client_disconnected" and row["client_disconnected"]
            assert row["usage_complete"] == known_usage
            counts = service.gateway.accounting()
            assert counts["client_disconnections"] == 1 and counts["accounting_complete"]
            assert counts["failed_known_completion_tokens"] == (7 if known_usage else 0)
            assert counts["unknown_usage_requests"] == (0 if known_usage else 1)
        finally:
            client.close()
            upstream.release.set()


@pytest.mark.parametrize("streaming", [False, True])
def test_server_shutdown_interrupts_upstream_and_joins_every_owned_handler(streaming):
    def stalled(handler, _body):
        if streaming:
            handler.begin()
            handler.send(event(stream_chunk(PRIVATE_RESPONSE)))
        assert handler.control.release.wait(timeout=8)

    with upstream_server(stalled) as upstream, running_gateway(upstream) as service:
        with ThreadPoolExecutor(max_workers=1) as clients:
            future = clients.submit(
                http_request, service.endpoint, body=request_body(stream=streaming),
            )
            try:
                assert upstream.entered.wait(timeout=5)
                if streaming:
                    wait_for(lambda: service.gateway.accounting()["upstream_responses"] == 1)
                owned_threads = list(service.server._threads)
                assert owned_threads and all(thread.is_alive() for thread in owned_threads)
                started = time.monotonic()
                service.stop()
                assert time.monotonic() - started < 3
                assert all(not thread.is_alive() for thread in owned_threads)
                row = service.gateway.closed_requests()[0]
                assert row["status"] == "closed" and row["error_code"] == "gateway_closed"
                counts = service.gateway.accounting()
                assert counts["closed_requests"] == counts["upstream_attempts"] == 1
                assert counts["unknown_usage_requests"] == 1 and counts["active_requests"] == 0
                assert counts["accounting_complete"] and not counts["token_cost_complete"]
                assert not service.gateway.health()["ready"]
                try:
                    future.result(timeout=5)
                except (OSError, http.client.HTTPException):
                    pass
            finally:
                upstream.release.set()


def write_cpu_receipts(tmp_path):
    rows = [{
        "prompt_id": f"p-{index:04}",
        "messages": [{"role": "user", "content": PRIVATE_PROMPT + str(index)}],
    } for index in range(4)]
    prompts = tmp_path / "private-prompts.json"
    prompts.write_text(json.dumps({"schema_version": 1, "prompts": rows}))
    provenance = {"kind": "synthetic_cpu_fixture", "revision": "fixed-v1"}
    receipts = {}
    for row in rows:
        receipt = {
            "schema_version": 1, "model_id": MODEL_ID,
            "messages_sha256": fingerprint(row["messages"]),
            "input_tokens": len(json.dumps(row["messages"]).encode()),
            "template": dict(bench.TEMPLATE), "tokenizer_provenance": provenance,
            "tokenizer_provenance_sha256": fingerprint(provenance),
        }
        receipt["receipt_sha256"] = fingerprint(receipt)
        receipts[row["prompt_id"]] = receipt
    receipt_path = tmp_path / "private-receipts.json"
    receipt_path.write_text(json.dumps({
        "schema_version": 1, "model_id": MODEL_ID,
        "prompts_sha256": bench.file_sha256(prompts),
        "tokenization_seconds": .001, "receipts": receipts,
    }))
    return prompts, receipt_path


def test_normal_benchmark_module_cli_prepares_and_runs_through_gateway(tmp_path):
    def respond(handler, body):
        counts = token_counts(prompt=len(json.dumps(body["messages"]).encode()))
        handler.begin()
        handler.send(event(stream_chunk(PRIVATE_RESPONSE)))
        handler.send(event(stream_chunk("tail")))
        handler.send(event(stream_chunk(finish="stop")))
        handler.send(event({"model": MODEL_ID, "choices": [], "usage": counts}))
        handler.send(event("[DONE]"))
        handler.end_stream()

    prompts, receipts = write_cpu_receipts(tmp_path)
    plan = tmp_path / "private-plan.json"
    output = tmp_path / "aggregate.json"
    command = [sys.executable, "-B", "-m", "scripts.benchmark_inference_service"]
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    with upstream_server(respond) as upstream, running_gateway(upstream) as service:
        prepared = subprocess.run([
            *command, "prepare", "--prompts", str(prompts), "--receipts", str(receipts),
            "--receipts-sha256", bench.file_sha256(receipts),
            "--endpoint", service.endpoint, "--model-id", MODEL_ID,
            "--evidence-kind", "synthetic_cpu", "--concurrency", "1", "4",
            "--repetitions", "1", "--warmup-repetitions", "0", "--max-tokens", "32",
            "--temperature", "0", "--seed", "17", "--timeout-seconds", "5",
            "--output", str(plan),
        ], cwd=ROOT, env=environment, capture_output=True, text=True, timeout=15, check=True)
        plan_sha = json.loads(prepared.stdout)["sha256"]
        assert plan_sha == bench.file_sha256(plan)
        assert not upstream.requests
        completed = subprocess.run([
            *command, "run", "--plan", str(plan), "--plan-sha256", plan_sha,
            "--output", str(output),
        ], cwd=ROOT, env=environment, capture_output=True, text=True, timeout=25, check=True)
        rows = closed_rows(service, 8)
        accounting = service.gateway.accounting()
        report = json.loads(output.read_text())
        assert report["status"] == "completed" and report["evidence_scope"] == "harness_only"
        assert report["configuration"]["concurrency"] == [1, 4]
        assert report["totals"]["measurement"]["completed"] == 8
        assert all(group["measurement"]["usage"]["unknown_requests"] == 0 for group in report["groups"])
        assert json.loads(completed.stdout)["totals"] == report["totals"]
        assert len(upstream.requests) == len(rows) == accounting["completed_requests"] == 8
        assert accounting["known_completion_tokens"] == 56 and accounting["token_cost_complete"]
        assert all(row["usage_complete"] and row["terminal_received"] for row in rows)
        assert all(request["body"]["seed"] == 17 for request in upstream.requests)
        publishable = prepared.stdout + completed.stdout + output.read_text() + json.dumps(rows)
        assert PRIVATE_PROMPT not in publishable and PRIVATE_RESPONSE not in publishable


@pytest.mark.parametrize("changes", [
    {"model_id": ""}, {"backend": {}}, {"plan_sha256": "a" * 63},
    {"source_sha256": "A" * 64}, {"worker_receipt_sha256": None},
    {"max_concurrency": 0}, {"max_concurrency": True},
    {"request_timeout_seconds": float("inf")}, {"socket_timeout_seconds": 0},
    {"max_context": True}, {"max_output_tokens": 2048},
])
def test_factory_requires_trusted_configuration(changes):
    with pytest.raises(ValueError):
        configured_gateway(**changes)


@pytest.mark.parametrize("endpoint", [
    "https://127.0.0.1:19002/v1", "http://192.0.2.1:19002/v1",
    "http://user@127.0.0.1:19002/v1", "http://127.0.0.1:19002/v1?route=other",
    "http://127.0.0.1:19002/v1#fragment", "http://127.0.0.1:0/v1",
    "http://127.0.0.1:19002/other",
])
def test_upstream_requires_static_loopback_http(endpoint):
    with pytest.raises(ValueError):
        configured_gateway(endpoint)


def test_factory_handler_and_server_bind_only_loopback():
    gateway = configured_gateway()
    assert issubclass(make_handler(gateway), BaseHTTPRequestHandler)
    with pytest.raises(ValueError, match="loopback"):
        create_server(gateway, host="0.0.0.0", port=0)
    with pytest.raises(ValueError):
        create_server(None, port=0)


def test_fresh_stdlib_import_loads_no_model_or_web_framework_packages():
    code = (
        "import sys\n"
        "from wll.vllm_gateway import VLLMGateway, make_handler, create_server\n"
        "assert not {'torch','transformers','vllm','bitsandbytes','peft',"
        "'fastapi','uvicorn','requests','httpx'} & sys.modules.keys()\n"
        "print('stdlib gateway import ok')\n"
    )
    completed = subprocess.run(
        [sys.executable, "-B", "-S", "-c", code], cwd=ROOT,
        env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1"),
        capture_output=True, text=True, timeout=10, check=True,
    )
    assert completed.stdout.strip() == "stdlib gateway import ok"
