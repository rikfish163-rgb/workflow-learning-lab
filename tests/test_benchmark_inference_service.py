"""Local CPU HTTP fixtures verify streaming transport and aggregate accounting."""

import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import benchmark_inference_service as bench
from wll.protocol import fingerprint

MODEL_ID = "synthetic-cpu-sse-fixture"
PRIVATE_PROMPT = "PRIVATE_PROMPT_TEXT_7db9"
PRIVATE_RESPONSE = "PRIVATE_RESPONSE_TEXT_183e"


class FixtureTokenizer:
    chat_template = "synthetic-byte-tokenizer-template-v1"

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert tokenize is False and add_generation_prompt is True and enable_thinking is False
        return "".join(f"<{row['role']}>{row['content']}</{row['role']}>" for row in messages) + "<assistant>"

    def __call__(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return {"input_ids": list(text.encode("utf-8"))}


def input_tokens(messages):
    tokenizer = FixtureTokenizer()
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def chunk(content=None, *, finish=None, usage=None, model=MODEL_ID):
    delta = {} if content is None else {"content": content}
    result = {
        "model": model, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    if usage is not None:
        result["usage"] = usage
    return result


def usage(prompt_tokens, output_tokens=7):
    return {
        "prompt_tokens": prompt_tokens, "completion_tokens": output_tokens,
        "total_tokens": prompt_tokens + output_tokens,
    }


def event(payload, *, newline=b"\n"):
    data = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return b"data: " + data.encode() + newline + newline


@contextmanager
def sse_server(callback):
    recorded, errors = [], []
    lock = threading.Lock()
    state = {"active": 0, "peak": 0}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args):
            pass

        def begin(self, *, status=200, chunked_transport=True):
            self.chunked_transport = chunked_transport
            self.send_response(status)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            if chunked_transport:
                self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Connection", "close")
            self.end_headers()

        def send(self, raw):
            wire = f"{len(raw):x}\r\n".encode() + raw + b"\r\n" if self.chunked_transport else raw
            self.wfile.write(wire)
            self.wfile.flush()

        def end_stream(self):
            if self.chunked_transport:
                self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

        def json_response(self, body, *, status=503):
            raw = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)
            self.wfile.flush()

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                recorded.append({"path": self.path, "body": body})
                state["active"] += 1
                state["peak"] = max(state["peak"], state["active"])
            try:
                callback(self, body)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as error:
                errors.append(error)
            finally:
                with lock:
                    state["active"] -= 1

    class Server(ThreadingHTTPServer):
        daemon_threads = True

    server = Server(("127.0.0.1", 0), Handler)
    owner = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    owner.start()
    try:
        yield SimpleNamespace(
            endpoint=f"http://127.0.0.1:{server.server_port}", requests=recorded, state=state)
    finally:
        server.shutdown()
        server.server_close()
        owner.join(timeout=2)
        assert not owner.is_alive()
        assert not errors


def frozen_prompt(content=PRIVATE_PROMPT):
    messages = [{"role": "user", "content": content}]
    body = {
        "model": MODEL_ID, "messages": messages, "stream": True,
        "stream_options": {"include_usage": True}, "n": 1,
        "max_tokens": 128, "temperature": 0, "seed": 17,
    }
    return bench.FrozenPrompt("p-0001", input_tokens(messages), 0, json.dumps(body).encode())


def normal_response(handler, body):
    handler.begin()
    handler.send(b": keepalive\r\n\r\n")
    handler.send(event({
        "model": MODEL_ID, "choices": [{"index": 0, "delta": {"role": "assistant"}}],
        "usage": None,
    }))
    handler.send(event(chunk("")))
    handler.send(event(chunk(PRIVATE_RESPONSE)))
    time.sleep(0.02)
    handler.send(event(chunk("remaining visible content")))
    handler.send(event(chunk(finish="length")))
    handler.send(event({
        "model": MODEL_ID, "choices": [], "usage": usage(input_tokens(body["messages"])),
    }))
    handler.send(event("[DONE]"))
    handler.end_stream()


def registered_inputs(tmp_path, *, endpoint, prompts=None, **configuration):
    prompts = prompts or [PRIVATE_PROMPT]
    rows = [{"prompt_id": f"p-{index:04}", "messages": [{"role": "user", "content": text}]}
            for index, text in enumerate(prompts)]
    prompts_path = tmp_path / "private-prompts.json"
    prompts_path.write_text(json.dumps({"schema_version": 1, "prompts": rows}))
    provenance = {"kind": "synthetic_cpu_fixture", "revision": "fixed-v1"}
    receipts = {}
    for row in rows:
        receipt = {
            "schema_version": 1, "model_id": MODEL_ID,
            "messages_sha256": fingerprint(row["messages"]),
            "input_tokens": input_tokens(row["messages"]), "template": dict(bench.TEMPLATE),
            "tokenizer_provenance": provenance, "tokenizer_provenance_sha256": fingerprint(provenance),
        }
        receipt["receipt_sha256"] = fingerprint(receipt)
        receipts[row["prompt_id"]] = receipt
    receipts_path = tmp_path / "private-receipts.json"
    receipts_path.write_text(json.dumps({
        "schema_version": 1, "model_id": MODEL_ID,
        "prompts_sha256": bench.file_sha256(prompts_path),
        "tokenization_seconds": 0.001, "receipts": receipts,
    }))
    plan_path = tmp_path / "private-plan.json"
    bench.prepare_plan(
        prompts_path=prompts_path, receipts_path=receipts_path,
        receipts_sha256=bench.file_sha256(receipts_path), output_path=plan_path,
        endpoint=endpoint, model_id=MODEL_ID, evidence_kind="synthetic_cpu", **configuration)
    return SimpleNamespace(
        prompts=prompts_path, receipts=receipts_path, plan=plan_path,
        plan_sha=bench.file_sha256(plan_path))


@pytest.mark.parametrize("chunked_transport", [True, False])
def test_actual_transport_observes_content_before_server_releases_tail(monkeypatch, chunked_transport):
    observed = threading.Event()
    release = threading.Event()
    original = bench._record_event

    def observe(*args):
        original(*args)
        if args[0].first_content_at is not None:
            observed.set()

    monkeypatch.setattr(bench, "_record_event", observe)

    def gated(handler, body):
        if not chunked_transport:
            handler.protocol_version = "HTTP/1.0"
        handler.begin(chunked_transport=chunked_transport)
        handler.send(event(chunk("")))
        handler.send(event(chunk("先到达"), newline=b"\r\n"))
        assert release.wait(timeout=3)
        handler.send(event(chunk("后来到达")))
        handler.send(event(chunk(finish="stop")))
        handler.send(event({
            "model": MODEL_ID, "choices": [], "usage": usage(input_tokens(body["messages"]), 5),
        }))
        handler.send(event("[DONE]"))
        handler.end_stream()

    with sse_server(gated) as server, ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(
            bench.stream_request, server.endpoint, frozen_prompt(),
            model_id=MODEL_ID, timeout_seconds=3)
        try:
            assert observed.wait(timeout=2), "First content was buffered until response completion"
            assert not future.done()
            released_at = time.monotonic()
        finally:
            release.set()
        result = future.result(timeout=2)
    assert result.status == "completed"
    assert result.first_content_at < released_at <= result.ended_at
    assert result.content_events == 2
    assert result.usage["completion_tokens"] == 5
    assert result.usage_estimated_tpot_seconds == pytest.approx(
        (result.last_content_at - result.first_content_at) / 4)


def test_split_utf8_multiline_crlf_comments_and_usage_only_final_chunk():
    def fragmented(handler, body):
        handler.begin()
        wire = b"\xef\xbb\xbf: comment\r\nid: ignored\r\nevent: message\r\n"
        wire += b'data: {"model":"' + MODEL_ID.encode() + b'",\r\n'
        wire += b'data: "choices":[{"index":0,"delta":{"content":"\xe4\xbd\xa0"}}]}\r\n\r\n'
        for byte in wire:
            handler.send(bytes([byte]))
        handler.send(event(chunk("second")))
        handler.send(event(chunk(finish="length")))
        handler.send(event({
            "model": MODEL_ID, "choices": [], "usage": usage(input_tokens(body["messages"]), 9),
        }))
        handler.send(event("[DONE]"))
        handler.end_stream()

    with sse_server(fragmented) as server:
        result = bench.stream_request(
            server.endpoint, frozen_prompt(), model_id=MODEL_ID, timeout_seconds=3)
    assert result.status == "completed"
    assert result.finish_reason == "length"
    assert result.content_events == 2
    assert result.usage_state == "complete"
    assert result.usage["completion_tokens"] == 9


def test_cr_only_event_delimiters_are_observed_before_eof():
    def response(handler, body):
        handler.begin()
        for payload in (
            chunk("first"), chunk("second"), chunk(finish="stop"),
            {"choices": [], "usage": usage(input_tokens(body["messages"]))}, "[DONE]",
        ):
            handler.send(event(payload, newline=b"\r"))
        handler.end_stream()

    with sse_server(response) as server:
        result = bench.stream_request(
            server.endpoint, frozen_prompt(), model_id=MODEL_ID, timeout_seconds=2)
    assert result.status == "completed"
    assert result.usage_state == "complete"


@pytest.mark.parametrize(
    ("mode", "status", "usage_state"),
    [
        ("missing_done", "aborted", "complete"),
        ("missing_finish", "aborted", "complete"),
        ("no_usage", "completed", "missing"),
        ("partial_usage", "completed", "partial"),
        ("bad_usage", "protocol_error", "invalid"),
        ("mismatched_prompt_tokens", "protocol_error", "complete"),
        ("error_after_content", "stream_error", "complete"),
        ("invalid_json", "protocol_error", "complete"),
        ("unknown_finish", "stream_error", "complete"),
        ("broken_chunked_body", "transport_error", "complete"),
        ("wrong_model", "protocol_error", "complete"),
    ],
)
def test_failed_and_incomplete_streams_keep_usage_and_failure_counts(mode, status, usage_state):
    def response(handler, body):
        handler.begin()
        handler.send(event(chunk("first")))
        if mode == "invalid_json":
            handler.send(b"data: {broken private response\n\n")
        handler.send(event(chunk("second", model="wrong" if mode == "wrong_model" else MODEL_ID)))
        if mode == "error_after_content":
            handler.send(event({"error": {"message": PRIVATE_RESPONSE, "code": "model_failed"}}))
        elif mode != "missing_finish":
            handler.send(event(chunk(finish="unknown" if mode == "unknown_finish" else "stop")))
        counts = usage(input_tokens(body["messages"]), 5)
        if mode == "partial_usage":
            counts.pop("total_tokens")
        if mode == "bad_usage":
            counts["completion_tokens"] = True
        if mode == "mismatched_prompt_tokens":
            counts = usage(input_tokens(body["messages"]) + 1, 5)
        if mode != "no_usage":
            handler.send(event({"model": MODEL_ID, "choices": [], "usage": counts}))
        if mode not in {"missing_done", "broken_chunked_body", "error_after_content"}:
            handler.send(event("[DONE]"))
        if mode != "broken_chunked_body":
            handler.end_stream()

    with sse_server(response) as server:
        result = bench.stream_request(
            server.endpoint, frozen_prompt(), model_id=MODEL_ID, timeout_seconds=2)
    assert result.status == status
    assert result.usage_state == usage_state
    summary = bench.summarize([result], scheduled=1, wall_seconds=result.latency_seconds)
    assert summary["requests"]["started"] == 1
    assert summary["requests"]["failed"] == int(status != "completed")
    assert summary["usage"]["unknown_requests"] == int(usage_state != "complete")
    assert PRIVATE_RESPONSE not in json.dumps(summary)
    if usage_state == "complete":
        assert summary["usage"]["known_tokens"]["completion_tokens"] == 5
    if status != "completed":
        assert summary["usage_estimated_tpot_seconds"]["samples"] == 0


@pytest.mark.parametrize("http_status", [200, 302, 429, 503])
def test_http_json_errors_are_counted_without_redirecting_or_exposing_body(http_status):
    def response(handler, body):
        handler.json_response({
            "error": {"message": PRIVATE_RESPONSE},
            "usage": usage(input_tokens(body["messages"]), 3),
        }, status=http_status)

    with sse_server(response) as server:
        result = bench.stream_request(
            server.endpoint, frozen_prompt(), model_id=MODEL_ID, timeout_seconds=2)
        assert len(server.requests) == 1
    assert result.status == ("protocol_error" if http_status == 200 else "http_error")
    assert result.http_status == http_status
    assert result.ttft_seconds is None
    summary = bench.summarize([result], scheduled=1, wall_seconds=result.latency_seconds)
    assert summary["requests"]["failed"] == 1
    assert summary["usage"]["failed_requests_known_output_tokens"] == 3
    assert PRIVATE_RESPONSE not in json.dumps(summary)


def test_total_deadline_counts_partial_transport_without_token_inference():
    release = threading.Event()

    def slow(handler, _body):
        handler.begin()
        handler.send(event(chunk("visible text contains many words")))
        assert release.wait(timeout=2)

    with sse_server(slow) as server:
        try:
            result = bench.stream_request(
                server.endpoint, frozen_prompt(), model_id=MODEL_ID, timeout_seconds=0.15)
        finally:
            release.set()
    assert result.status == "timeout"
    assert result.ttft_seconds is not None
    assert result.usage_state == "missing"
    assert result.usage.get("completion_tokens") is None
    assert result.usage_estimated_tpot_seconds is None
    assert result.latency_seconds < 1


def test_connection_failure_is_an_infrastructure_request_failure():
    server = ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    endpoint = f"http://127.0.0.1:{server.server_port}"
    server.server_close()
    result = bench.stream_request(endpoint, frozen_prompt(), model_id=MODEL_ID, timeout_seconds=0.5)
    assert result.status == "transport_error"
    assert result.http_status is None
    summary = bench.summarize([result], scheduled=1, wall_seconds=result.latency_seconds)
    assert summary["requests"]["failed"] == 1
    assert summary["usage"]["unknown_requests"] == 1


def test_usage_snapshots_are_replaced_and_chunks_are_never_counted_as_tokens():
    def response(handler, body):
        handler.begin()
        prompt_tokens = input_tokens(body["messages"])
        for index in range(11):
            handler.send(event(chunk(
                "chunk", usage=usage(prompt_tokens, 2) if index == 0 else None)))
        handler.send(event(chunk(finish="stop")))
        handler.send(event({"choices": [], "usage": usage(prompt_tokens, 7)}))
        handler.send(event("[DONE]"))
        handler.end_stream()

    with sse_server(response) as server:
        result = bench.stream_request(
            server.endpoint, frozen_prompt(), model_id=MODEL_ID, timeout_seconds=2)
    assert result.status == "completed"
    assert result.content_events == 11
    assert result.usage["completion_tokens"] == 7
    assert bench.summarize([result], scheduled=1, wall_seconds=1)["usage"]["known_tokens"][
        "completion_tokens"] == 7


def test_aborted_cumulative_usage_remains_partial_with_known_cost_retained():
    def response(handler, body):
        handler.begin()
        handler.send(event(chunk(
            "provisional content", usage=usage(input_tokens(body["messages"]), 2))))
        handler.end_stream()

    with sse_server(response) as server:
        result = bench.stream_request(
            server.endpoint, frozen_prompt(), model_id=MODEL_ID, timeout_seconds=2)
    assert result.status == "aborted"
    assert result.usage_state == "partial"
    summary = bench.summarize([result], scheduled=1, wall_seconds=1)
    assert summary["usage"]["unknown_requests"] == 1
    assert summary["usage"]["failed_requests_known_output_tokens"] == 2
    assert summary["throughput"]["output_tokens_complete_all_started"] is False


def measurement(*, start, end, first=None, last=None, events=0, output=None, status="completed"):
    result = bench.RequestMeasurement(
        expected_input_tokens=7, started_at=start, ended_at=end, status=status,
        first_content_at=first, last_content_at=last, content_events=events,
        finish_reason="stop" if status == "completed" else None)
    if output is not None:
        result.usage = usage(7, output)
        result.usage_state = "complete"
    return result


def test_deterministic_quantiles_tpot_denominators_and_throughput():
    rows = [
        measurement(start=10, end=16, first=11, last=15, events=2, output=5),
        measurement(start=11, end=17, first=13, last=16, events=3, output=4),
        measurement(start=12, end=14, status="http_error"),
        measurement(start=13, end=18, first=14, last=14, events=1, output=8),
        measurement(start=14, end=20, first=15, last=19, events=2, output=6, status="aborted"),
    ]
    result = bench.summarize(rows, scheduled=7, wall_seconds=10)
    assert {key: result["requests"][key] for key in (
        "scheduled", "started", "completed", "failed", "not_started",
    )} == {"scheduled": 7, "started": 5, "completed": 3, "failed": 2, "not_started": 2}
    assert result["latency_seconds"] == {"samples": 5, "unknown": 0, "p50": 6, "p95": 6}
    assert result["ttft_seconds"]["samples"] == 4
    assert result["ttft_seconds"]["unknown"] == 1
    assert result["ttft_seconds"]["p50"] == 1
    assert result["ttft_seconds"]["p95"] == pytest.approx(1.85)
    assert result["usage_estimated_tpot_seconds"] == {
        "samples": 2, "unknown": 3, "p50": 1, "p95": 1,
    }
    assert result["usage"]["known_tokens"] == {
        "prompt_tokens": 28, "completion_tokens": 23, "total_tokens": 51,
    }
    assert result["usage"]["unknown_requests"] == 1
    assert result["usage"]["failed_requests_known_output_tokens"] == 6
    assert result["throughput"]["known_output_tokens_per_second"] == pytest.approx(2.3)
    assert result["throughput"]["completed_known_output_tokens_per_second"] == pytest.approx(1.7)
    assert result["throughput"]["completed_requests_per_second"] == pytest.approx(0.3)
    assert result["observed_peak_concurrency"] == 4


@pytest.mark.parametrize("output_tokens", [0, 1])
def test_tpot_requires_more_than_one_usage_output_token(output_tokens):
    result = measurement(start=1, end=5, first=2, last=4, events=2, output=output_tokens)
    assert result.usage_estimated_tpot_seconds is None


def test_single_delta_and_unknown_usage_have_no_tpot_sample():
    single_delta = measurement(start=1, end=5, first=2, last=2, events=1, output=10)
    unknown_usage = measurement(start=1, end=5, first=2, last=4, events=50)
    result = bench.summarize([single_delta, unknown_usage], scheduled=2, wall_seconds=4)
    assert result["usage_estimated_tpot_seconds"]["samples"] == 0
    assert result["output_tokens"]["samples"] == 1
    assert result["usage"]["unknown_requests"] == 1
    assert result["single_content_event_requests"] == 1


def test_empty_quantiles_and_zero_wall_time_are_unknown():
    result = bench.summarize([], scheduled=3, wall_seconds=0)
    assert result["ttft_seconds"] == {"samples": 0, "unknown": 0, "p50": None, "p95": None}
    assert result["requests"]["not_started"] == 3
    assert result["throughput"]["completed_requests_per_second"] is None
    assert result["usage"]["complete_all_scheduled"] is False


def test_frozen_multi_bucket_load_runs_actual_http_with_separate_warmup(tmp_path):
    with sse_server(normal_response) as server:
        registered = registered_inputs(
            tmp_path, endpoint=server.endpoint, prompts=[PRIVATE_PROMPT, "long " * 35],
            concurrency=[1, 2], repetitions=2, warmup_repetitions=1,
            bucket_upper_bounds=[64, 256], timeout_seconds=2)
        output = tmp_path / "aggregate.json"
        report = bench.run_benchmark(
            plan_path=registered.plan, plan_sha256=registered.plan_sha, output_path=output)
        requests = list(server.requests)
    assert report["status"] == "completed"
    assert report["evidence_scope"] == "harness_only"
    assert report["totals"]["warmup"] == {
        "scheduled": 4, "started": 4, "completed": 4, "failed": 0, "not_started": 0, "unaccounted": 0,
    }
    assert report["totals"]["measurement"] == {
        "scheduled": 8, "started": 8, "completed": 8, "failed": 0, "not_started": 0, "unaccounted": 0,
    }
    assert len(report["groups"]) == 4
    assert len(requests) == 12
    for group in report["groups"]:
        summary = group["measurement"]
        assert summary["usage"]["complete_all_scheduled"] is True
        assert summary["usage"]["known_tokens"]["completion_tokens"] == 14
        assert summary["latency_seconds"]["samples"] == 2
        assert summary["usage_estimated_tpot_seconds"]["samples"] == 2
        assert summary["observed_peak_concurrency"] == group["concurrency"]
    for request in requests:
        assert request["path"] == "/v1/chat/completions"
        assert request["body"]["stream"] is True
        assert request["body"]["stream_options"] == {"include_usage": True}
        assert request["body"]["n"] == 1
        assert request["body"]["seed"] == 17
    raw = output.read_text()
    assert PRIVATE_PROMPT not in raw and PRIVATE_RESPONSE not in raw
    assert "messages" not in raw and "p-0000" not in raw and "private-prompts.json" not in raw
    assert json.loads(raw) == report
    assert output.stat().st_mode & 0o777 == 0o600
    assert registered.plan.stat().st_mode & 0o777 == 0o600


def test_every_failed_request_is_retained_across_repetitions(tmp_path):
    def error(handler, body):
        handler.json_response({"error": {"message": PRIVATE_RESPONSE}}, status=429)

    with sse_server(error) as server:
        registered = registered_inputs(
            tmp_path, endpoint=server.endpoint, concurrency=[2], repetitions=3,
            warmup_repetitions=1, timeout_seconds=2)
        report = bench.run_benchmark(
            plan_path=registered.plan, plan_sha256=registered.plan_sha,
            output_path=tmp_path / "aggregate.json")
        assert len(server.requests) == 4
    assert report["totals"]["warmup"]["failed"] == 1
    assert report["totals"]["measurement"]["failed"] == 3
    result = report["groups"][0]["measurement"]
    assert result["usage"]["unknown_requests"] == 3
    assert result["requests"]["http_status_counts"] == {"429": 3}
    assert result["throughput"]["completed_requests_per_second"] == 0
    assert result["ttft_seconds"]["samples"] == 0


def test_plan_and_all_request_bodies_are_frozen_before_warmup(tmp_path):
    captured = []
    registered = None
    output = tmp_path / "aggregate.json"

    def response(handler, body):
        if not captured:
            initial_report = json.loads(output.read_text())
            assert initial_report["status"] == "running"
            assert initial_report["totals"]["measurement"]["scheduled"] == 2
            assert initial_report["totals"]["warmup"]["unaccounted"] == 1
            registered.prompts.write_text("mutated after the first HTTP call")
        captured.append(body)
        normal_response(handler, body)

    with sse_server(response) as server:
        registered = registered_inputs(
            tmp_path, endpoint=server.endpoint, repetitions=2, warmup_repetitions=1,
            timeout_seconds=2)
        report = bench.run_benchmark(
            plan_path=registered.plan, plan_sha256=registered.plan_sha, output_path=output)
    assert report["totals"]["measurement"]["completed"] == 2
    assert len(captured) == 3 and all(body == captured[0] for body in captured)


def test_interrupt_drains_active_request_and_counts_unstarted_schedule(tmp_path, monkeypatch):
    active = threading.Event()
    release = threading.Event()

    def gated(handler, body):
        active.set()
        assert release.wait(timeout=3)
        normal_response(handler, body)

    def interrupted_completion(_futures):
        assert active.wait(timeout=2)
        threading.Timer(0.03, release.set).start()
        raise KeyboardInterrupt

    monkeypatch.setattr(bench, "as_completed", interrupted_completion)
    with sse_server(gated) as server:
        registered = registered_inputs(
            tmp_path, endpoint=server.endpoint, concurrency=[1, 2], repetitions=3,
            warmup_repetitions=0, timeout_seconds=2)
        try:
            report = bench.run_benchmark(
                plan_path=registered.plan, plan_sha256=registered.plan_sha,
                output_path=tmp_path / "aggregate.json")
        finally:
            release.set()
    assert report["status"] == "interrupted"
    assert report["totals"]["measurement"] == {
        "scheduled": 6, "started": 1, "completed": 1, "failed": 0, "not_started": 5, "unaccounted": 0,
    }
    assert report["groups"][0]["measurement"]["phase_status"] == "interrupted"
    assert report["groups"][1]["measurement"]["phase_status"] == "pending"


@pytest.mark.parametrize("changed", ["prompts", "receipts", "plan"])
def test_changed_frozen_input_rejects_run_before_any_http_call(tmp_path, changed):
    with sse_server(normal_response) as server:
        registered = registered_inputs(tmp_path, endpoint=server.endpoint)
        getattr(registered, changed).write_text("changed private contents")
        output = tmp_path / "aggregate.json"
        with pytest.raises(ValueError):
            bench.run_benchmark(
                plan_path=registered.plan, plan_sha256=registered.plan_sha, output_path=output)
        assert not server.requests
        assert not output.exists()


@pytest.mark.parametrize(
    "configuration",
    [
        {"concurrency": [0]}, {"concurrency": [1, 1]}, {"repetitions": 0},
        {"warmup_repetitions": -1}, {"timeout_seconds": 0}, {"temperature": float("nan")},
        {"bucket_upper_bounds": [128, 64]}, {"max_tokens": True}, {"seed": -1},
    ],
)
def test_invalid_load_is_rejected_before_inference(tmp_path, configuration):
    with pytest.raises(ValueError):
        registered_inputs(tmp_path, endpoint="http://127.0.0.1:19001", **configuration)
    assert not (tmp_path / "private-plan.json").exists()


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://127.0.0.1:19001", "http://example.com", "http://192.168.0.1:19001",
        "http://user:password@127.0.0.1", "http://127.0.0.1/other",
        "http://127.0.0.1/v1?query=private", "http://127.0.0.1/#private",
        "http://127.0.0.1:0", "http://127.0.0.1:65536",
    ],
)
def test_transport_boundary_accepts_only_loopback_endpoint(endpoint):
    with pytest.raises(ValueError):
        bench.completion_url(endpoint)


def test_companion_tokenizer_receipt_schema_is_accepted(tmp_path):
    companion = pytest.importorskip("scripts.career_streaming_service")
    registered = registered_inputs(tmp_path, endpoint="http://127.0.0.1:19001")
    document = json.loads(registered.prompts.read_text())
    messages = document["prompts"][0]["messages"]
    receipt = companion.tokenizer_receipt(
        messages, tokenizer=FixtureTokenizer(), model_id=MODEL_ID,
        provenance={"kind": "synthetic_cpu_fixture", "revision": "fixed-v1"})
    envelope = json.loads(registered.receipts.read_text())
    assert receipt == envelope["receipts"]["p-0000"]


def test_cli_help_and_import_are_stdlib_only():
    root = Path(__file__).resolve().parents[1]
    code = (
        "import sys\n"
        "from scripts import benchmark_inference_service\n"
        "assert not {'torch','transformers','httpx','requests','fastapi'} & sys.modules.keys()\n"
        "raise SystemExit(benchmark_inference_service.main(['--help']))\n"
    )
    result = subprocess.run(
        [sys.executable, "-S", "-c", code], cwd=root,
        capture_output=True, text=True, timeout=5, check=True)
    assert "{tokenize,prepare,run}" in result.stdout


def test_cli_run_reports_aggregate_results(tmp_path, capsys):
    with sse_server(normal_response) as server:
        registered = registered_inputs(
            tmp_path, endpoint=server.endpoint, repetitions=1, warmup_repetitions=0,
            timeout_seconds=2)
        output = tmp_path / "aggregate.json"
        assert bench.main([
            "run", "--plan", str(registered.plan), "--plan-sha256", registered.plan_sha,
            "--output", str(output),
        ]) == 0
    stdout = json.loads(capsys.readouterr().out)
    assert stdout["totals"]["measurement"]["completed"] == 1
    assert PRIVATE_PROMPT not in json.dumps(stdout) and PRIVATE_RESPONSE not in json.dumps(stdout)


@pytest.mark.parametrize("warmup_repetitions", [0, 1])
def test_normal_module_cli_freezes_and_runs_cpu_sse_load(tmp_path, warmup_repetitions):
    root = Path(__file__).resolve().parents[1]
    command = [sys.executable, "-m", "scripts.benchmark_inference_service"]
    with sse_server(normal_response) as server:
        registered = registered_inputs(
            tmp_path, endpoint=server.endpoint, prompts=[PRIVATE_PROMPT, "long " * 35])
        plan_path = tmp_path / "cli-plan.json"
        prepared = subprocess.run([
            *command, "prepare", "--prompts", str(registered.prompts),
            "--receipts", str(registered.receipts),
            "--receipts-sha256", bench.file_sha256(registered.receipts),
            "--endpoint", server.endpoint, "--model-id", MODEL_ID,
            "--evidence-kind", "synthetic_cpu", "--concurrency", "1", "2",
            "--repetitions", "2", "--warmup-repetitions", str(warmup_repetitions),
            "--bucket-upper-bounds", "64", "256", "--max-tokens", "32",
            "--temperature", "0", "--seed", "17", "--timeout-seconds", "2",
            "--output", str(plan_path),
        ], cwd=root, capture_output=True, text=True, timeout=10, check=True)
        plan_sha = json.loads(prepared.stdout)["sha256"]
        assert plan_sha == bench.file_sha256(plan_path)
        assert not server.requests
        output_path = tmp_path / "cli-aggregate.json"
        completed = subprocess.run([
            *command, "run", "--plan", str(plan_path), "--plan-sha256", plan_sha,
            "--output", str(output_path),
        ], cwd=root, capture_output=True, text=True, timeout=10, check=True)
        requests = list(server.requests)
    report = json.loads(output_path.read_text())
    assert json.loads(completed.stdout)["totals"] == report["totals"]
    assert report["status"] == "completed" and report["evidence_scope"] == "harness_only"
    assert report["configuration"]["concurrency"] == [1, 2]
    assert report["configuration"]["warmup_repetitions"] == warmup_repetitions
    assert report["totals"]["warmup"]["started"] == 4 * warmup_repetitions
    assert report["totals"]["measurement"]["completed"] == 8
    assert len(requests) == 8 + 4 * warmup_repetitions
    assert all(request["body"]["max_tokens"] == 32 for request in requests)
    assert all(request["body"]["seed"] == 17 for request in requests)
    assert PRIVATE_PROMPT not in prepared.stdout + completed.stdout + output_path.read_text()
    assert PRIVATE_RESPONSE not in prepared.stdout + completed.stdout + output_path.read_text()


def test_optional_tokenizer_rejects_gpu_visibility_before_import(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(ValueError, match="CPU tokenization"):
        bench.tokenize_prompts(
            prompts_path=tmp_path / "unused", assets_path=tmp_path / "unused-assets",
            assets_sha256="0" * 64, model_id=MODEL_ID, output_path=tmp_path / "unused-output")


def test_optional_cpu_tokenizer_creates_bound_receipts_for_normal_entrypoint(tmp_path, monkeypatch):
    import importlib.metadata

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    original_version = importlib.metadata.version
    monkeypatch.setattr(importlib.metadata, "version", lambda name: (
        "synthetic-v1" if name == "transformers" else original_version(name)
    ))
    directory = tmp_path / "tokenizer"
    directory.mkdir()
    files = {}
    for name in ("tokenizer.json", "tokenizer_config.json"):
        path = directory / name
        path.write_text("{}")
        files[name] = {"sha256": bench.file_sha256(path)}
    assets = tmp_path / "assets.json"
    assets.write_text(json.dumps({"model": {
        "repo": "synthetic-tokenizer", "revision": "fixture-v1",
        "model_directory": str(directory), "files": files,
    }}))

    def load_tokenizer(path, *, local_files_only, trust_remote_code):
        assert path == directory and local_files_only is True and trust_remote_code is False
        return FixtureTokenizer()

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=load_tokenizer)))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_initialized=lambda: False)))
    registered = registered_inputs(tmp_path, endpoint="http://127.0.0.1:19001")
    output = tmp_path / "cpu-receipts.json"
    document = bench.tokenize_prompts(
        prompts_path=registered.prompts, assets_path=assets,
        assets_sha256=bench.file_sha256(assets), model_id=MODEL_ID, output_path=output)
    plan = bench.prepare_plan(
        prompts_path=registered.prompts, receipts_path=output,
        receipts_sha256=bench.file_sha256(output), output_path=tmp_path / "new-plan.json",
        endpoint="http://127.0.0.1:19001", model_id=MODEL_ID, evidence_kind="synthetic_cpu")
    assert document["receipts"]["p-0000"]["input_tokens"] == plan["inputs"][0]["input_tokens"]
    assert document["receipts"]["p-0000"]["tokenizer_provenance"]["tokenizer_files_sha256"] == {
        name: row["sha256"] for name, row in files.items()
    }
    assert PRIVATE_PROMPT not in output.read_text()
    assert output.stat().st_mode & 0o777 == 0o600


def test_incomplete_phase_checkpoint_preserves_unknown_accounting(tmp_path, monkeypatch):
    registered = registered_inputs(
        tmp_path, endpoint="http://127.0.0.1:19001", repetitions=2, warmup_repetitions=1)
    output = tmp_path / "aggregate.json"

    def failed_phase(*_args):
        raise RuntimeError("synthetic client execution failure")

    monkeypatch.setattr(bench, "_run_phase", failed_phase)
    with pytest.raises(RuntimeError):
        bench.run_benchmark(
            plan_path=registered.plan, plan_sha256=registered.plan_sha, output_path=output)
    report = json.loads(output.read_text())
    assert report["status"] == "failed"
    assert report["groups"][0]["warmup"]["phase_status"] == "running"
    assert report["groups"][0]["measurement"]["phase_status"] == "pending"
    assert report["totals"]["warmup"]["unaccounted"] == 1
    assert report["totals"]["measurement"]["not_started"] == 2


def test_bad_trusted_receipt_cannot_freeze_an_input_count(tmp_path):
    registered = registered_inputs(tmp_path, endpoint="http://127.0.0.1:19001")
    envelope = json.loads(registered.receipts.read_text())
    envelope["receipts"]["p-0000"]["input_tokens"] += 1
    registered.receipts.write_text(json.dumps(envelope))
    with pytest.raises(ValueError, match="receipt binding"):
        bench.prepare_plan(
            prompts_path=registered.prompts, receipts_path=registered.receipts,
            receipts_sha256=bench.file_sha256(registered.receipts), output_path=tmp_path / "new-plan",
            endpoint="http://127.0.0.1:19001", model_id=MODEL_ID, evidence_kind="synthetic_cpu")


def test_existing_aggregate_is_preserved_before_new_calls(tmp_path):
    with sse_server(normal_response) as server:
        registered = registered_inputs(tmp_path, endpoint=server.endpoint)
        output = tmp_path / "aggregate.json"
        output.write_text("existing benchmark record")
        with pytest.raises(FileExistsError):
            bench.run_benchmark(
                plan_path=registered.plan, plan_sha256=registered.plan_sha, output_path=output)
        assert not server.requests
        assert output.read_text() == "existing benchmark record"


def test_cli_input_failure_is_content_free(tmp_path, capsys):
    path = tmp_path / "broken-plan.json"
    path.write_text(PRIVATE_PROMPT)
    with pytest.raises(SystemExit) as error:
        bench.main([
            "run", "--plan", str(path), "--plan-sha256", bench.file_sha256(path),
            "--output", str(tmp_path / "aggregate.json"),
        ])
    assert error.value.code == 2
    assert PRIVATE_PROMPT not in capsys.readouterr().err
