"""CPU token producers verify transport and ownership, with no LLM score."""

import http.client
import json
import queue
import socket
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import career_streaming_service as service
from wll.protocol import fingerprint


class TokenIds:
    def __init__(self, values):
        self.values = values
        self.shape = ((len(values), len(values[0])) if values and isinstance(values[0], list)
                      else (len(values),))
        self.device = "cpu"

    def tolist(self):
        return self.values

    def __getitem__(self, index):
        row, columns = index
        return TokenIds(self.values[row][columns])


class Inputs(dict):
    def __init__(self, values):
        self.input_ids = TokenIds([values])
        super().__init__(input_ids=self.input_ids)

    def to(self, device):
        assert device == "cpu"
        return self


class Tokenizer:
    eos_token_id = 99
    pieces = {
        1: "Hello ", 2: "世界", 3: "!\n", 4: " tail",
        5: '{"', 6: 'name":"', 7: 'tools.list"', 8: ',"arguments":{}}', 99: "",
    }

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert tokenize is False and add_generation_prompt is True and enable_thinking is False
        return "".join(f"<{row['role']}>{row['content']}</{row['role']}>" for row in messages) + "<assistant>"

    def __call__(self, text, *, add_special_tokens, return_tensors=None):
        assert add_special_tokens is False
        tokens = list(text.encode())
        return Inputs(tokens) if return_tensors == "pt" else {"input_ids": tokens}

    def decode(self, values, *, skip_special_tokens, clean_up_tokenization_spaces=False):
        assert skip_special_tokens is True and clean_up_tokenization_spaces is False
        return "".join(self.pieces[value] for value in values)


class CpuTextIteratorStreamer:
    """Exercise Transformers' prompt skip and word/CJK buffering protocol."""

    stop = object()

    def __init__(self, tokenizer, *, skip_prompt, timeout, **decode_kwargs):
        assert skip_prompt is True
        self.tokenizer, self.timeout, self.decode_kwargs = tokenizer, timeout, decode_kwargs
        self.queue = queue.Queue()
        self.prompt_pending = True
        self.tokens = []
        self.printed = 0

    def put(self, values):
        if self.prompt_pending:
            self.prompt_pending = False
            return
        self.tokens.extend(values.tolist())
        text = self.tokenizer.decode(self.tokens, **self.decode_kwargs)
        boundary = text.rfind(" ") + 1
        if text.endswith("\n") or (text and "\u4e00" <= text[-1] <= "\u9fff"):
            boundary = len(text)
        self.queue.put(text[self.printed:boundary])
        self.printed = boundary

    def end(self):
        text = self.tokenizer.decode(self.tokens, **self.decode_kwargs)
        self.queue.put(text[self.printed:])
        self.printed = len(text)
        self.queue.put(self.stop)

    def on_finalized_text(self, text, stream_end=False):
        self.queue.put(text)
        if stream_end:
            self.queue.put(self.stop)

    def __next__(self):
        value = self.queue.get(timeout=self.timeout)
        if value is self.stop:
            raise StopIteration
        return value


class CpuStoppingCriteriaList(list):
    def __call__(self, input_ids, scores=None):
        return any(criterion(input_ids, scores) for criterion in self)


class TokenProducer:
    def __init__(self, tokens=(1, 2, 3, 99)):
        self.tokens = tokens
        self.generation_config = SimpleNamespace(eos_token_id=99)
        self.release = threading.Event()
        self.release.set()
        self.return_gate = threading.Event()
        self.return_gate.set()
        self.first = threading.Event()
        self.cancel_seen = threading.Event()
        self.finished = threading.Event()
        self.options = None
        self.failure = None
        self.pause_each = False
        self.paused = threading.Event()
        self.call_lock = threading.Lock()
        self.call_count = self.active_calls = self.peak_active_calls = 0

    def generate(self, *, input_ids, streamer, stopping_criteria, **options):
        with self.call_lock:
            self.call_count += 1
            self.active_calls += 1
            self.peak_active_calls = max(self.peak_active_calls, self.active_calls)
        self.options = options
        values = []
        streamer.put(input_ids)
        try:
            for token in self.tokens:
                values.append(token)
                streamer.put(TokenIds([token]))
                self.first.set()
                if self.pause_each:
                    self.release.clear()
                    self.paused.set()
                while not self.release.wait(0.005):
                    if stopping_criteria(input_ids):
                        self.cancel_seen.set()
                        assert self.return_gate.wait(3), "test did not release the draining producer"
                        break
                if self.failure is not None:
                    raise self.failure
                if stopping_criteria(input_ids):
                    self.cancel_seen.set()
                    break
            streamer.end()
            return TokenIds([input_ids.tolist()[0] + values])
        finally:
            with self.call_lock:
                self.active_calls -= 1
            self.finished.set()


@pytest.fixture
def runtime(monkeypatch):
    @contextmanager
    def inference_mode():
        yield

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        inference_mode=inference_mode,
        manual_seed=lambda seed: None,
        full=lambda shape, value, **kwargs: value,
        bool=bool,
    ))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        TextIteratorStreamer=CpuTextIteratorStreamer,
        StoppingCriteria=object, StoppingCriteriaList=CpuStoppingCriteriaList,
    ))
    engines = []

    def make(tokens=(1, 2, 3, 99), *, tokenizer=None, queue_capacity=0):
        model = TokenProducer(tokens)
        engine = service.StreamingChatEngine(
            model, tokenizer or Tokenizer(), "synthetic-9b", {"scope": "cpu_harness"}, device="cpu",
            queue_capacity=queue_capacity,
        )
        engine.events = []
        engine.event = lambda name, **details: engine.events.append((name, details))
        engines.append((engine, model))
        return engine, model

    yield make
    for engine, model in engines:
        model.release.set()
        model.return_gate.set()
        engine.close()


def request(*, stream=True, max_tokens=8):
    result = {
        "model": "synthetic-9b", "messages": [{"role": "user", "content": "Synthetic CPU prompt."}],
        "temperature": 0, "seed": 17, "max_tokens": max_tokens,
    }
    if stream:
        result.update(stream=True, stream_options={"include_usage": True}, n=1)
    return result


@contextmanager
def serving(engine, handler=None):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler or service.make_handler(engine))
    controller = threading.Thread(target=server.serve_forever)
    controller.start()
    try:
        yield server.server_address
    finally:
        engine.close()
        server.shutdown()
        server.server_close()
        controller.join(3)
        assert not controller.is_alive()


def next_event(response):
    data = []
    while True:
        line = response.readline()
        if not line:
            return None
        if line in (b"\n", b"\r\n"):
            if data:
                text = "\n".join(data)
                return text if text == "[DONE]" else json.loads(text)
            continue
        if line.startswith(b"data: "):
            data.append(line[6:].decode().rstrip("\r\n"))


def read_events(response):
    events = []
    while (event := next_event(response)) is not None:
        events.append(event)
    return events


def post_completion(address, body):
    connection = http.client.HTTPConnection(*address, timeout=3)
    try:
        connection.request("POST", "/v1/chat/completions", json.dumps(body))
        response = connection.getresponse()
        if response.status == 200 and body.get("stream", False):
            result = read_events(response)
        else:
            result = json.loads(response.read())
        return response.status, result
    finally:
        connection.close()


def wait_for_accounting(engine, field, expected):
    deadline = time.monotonic() + 2
    while engine.accounting()[field] != expected and time.monotonic() < deadline:
        time.sleep(0.005)
    assert engine.accounting()[field] == expected


def test_http_content_arrives_before_generation_finishes_and_usage_counts_eos(runtime):
    engine, model = runtime()
    model.release.clear()
    body = request()
    with serving(engine) as address:
        connection = http.client.HTTPConnection(*address, timeout=3)
        try:
            connection.request("POST", "/v1/chat/completions", json.dumps(body),
                               {"Content-Type": "application/json"})
            response = connection.getresponse()
            assert response.status == 200
            assert response.getheader("Content-Type").startswith("text/event-stream")
            role = next_event(response)
            first = next_event(response)
            assert role["choices"][0]["delta"] == {"role": "assistant"}
            assert first["choices"][0]["delta"]["content"] == "Hello "
            assert not model.finished.is_set()
            assert engine.lock.locked()
            model.release.set()
            events = [role, first, *read_events(response)]
        finally:
            model.release.set()
            connection.close()
        assert events[-1] == "[DONE]"
        final_usage = events[-2]
        assert final_usage["choices"] == []
        assert events[-3]["choices"][0]["finish_reason"] == "stop"
        text = "".join(
            row["choices"][0]["delta"].get("content", "")
            for row in events[:-1] if row["choices"]
        )
        assert text == "Hello 世界!\n"
        count = service.tokenizer_receipt(
            body["messages"], tokenizer=Tokenizer(), model_id=body["model"],
            provenance={"tokenizer_sha256": "a" * 64},
        )["input_tokens"]
        assert final_usage["usage"] == {
            "prompt_tokens": count, "completion_tokens": 4, "total_tokens": count + 4,
        }
        assert model.options["prefill_chunk_size"] == 512
        assert model.options["disable_compile"] is True
        assert 0 < model.options["max_time"] <= 75
        assert not engine.lock.locked() and not engine.active.worker.is_alive()
        assert engine.accounting()["completed_generations"] == 1


def test_length_finish_keeps_exact_final_usage(runtime):
    engine, _ = runtime((1, 2))
    events = list(engine.stream(request(max_tokens=2)))
    assert events[-1] == "[DONE]"
    assert events[-3]["choices"][0]["finish_reason"] == "length"
    assert events[-2]["usage"]["completion_tokens"] == 2
    assert engine.accounting()["known_completion_tokens"] == 2


def test_json_default_preserves_response_shape_and_generation_settings(runtime):
    engine, model = runtime()
    with serving(engine) as address:
        connection = http.client.HTTPConnection(*address, timeout=3)
        try:
            connection.request("POST", "/v1/chat/completions", json.dumps(request(stream=False)))
            response = connection.getresponse()
            body = json.loads(response.read())
        finally:
            connection.close()
        assert response.status == 200
        assert response.getheader("Content-Type") == "application/json"
        assert body["choices"] == [{
            "message": {"role": "assistant", "content": "Hello 世界!\n"}, "finish_reason": "stop",
        }]
        assert body["backend"] == {"scope": "cpu_harness"}
        assert body["format_error"] is None and body["memory"] is None
        assert body["usage"]["completion_tokens"] == 4
        assert model.options["do_sample"] is False
        assert model.options["max_new_tokens"] == 8


def test_busy_request_rejected_and_close_waits_for_cancelled_generator(runtime):
    engine, model = runtime()
    model.release.clear()
    model.return_gate.clear()
    with engine.generation(request()) as generation:
        assert model.first.wait(1)
        with pytest.raises(service.RequestError, match="busy") as busy:
            engine.complete(request(stream=False))
        assert busy.value.status == 409
        closed = threading.Event()

        def close():
            engine.close()
            closed.set()

        closer = threading.Thread(target=close)
        closer.start()
        try:
            assert model.cancel_seen.wait(1)
            assert engine.model is model and engine.lock.locked()
            assert not closed.is_set() and generation.worker.is_alive()
        finally:
            model.return_gate.set()
            closer.join(3)
        assert closed.is_set()
        assert engine.model is None and engine.tokenizer is None
        assert not generation.worker.is_alive() and not engine.lock.locked()
        events = list(generation.chunks())
        assert events[-1]["error"]["code"] == "service_shutdown"
        assert events[-1]["usage"]["completion_tokens"] == 1
        assert "[DONE]" not in events
    assert engine.accounting()["incomplete_generations"] == 1
    assert engine.accounting()["model_failures"] == 0
    with pytest.raises(service.RequestError, match="model_unavailable"):
        engine.complete(request(stream=False))


def test_generation_timeout_retains_usage_and_can_serve_another_request(runtime, monkeypatch):
    engine, model = runtime()
    monkeypatch.setitem(service.STREAM_RECIPE, "generation_max_time_seconds", 0.02)
    model.release.clear()
    events = list(engine.stream(request()))
    assert events[-1]["error"]["code"] == "generation_timeout"
    assert events[-1]["usage"]["completion_tokens"] == 1
    assert "[DONE]" not in events and engine.failed is False
    assert engine.accounting()["incomplete_generations"] == 1
    model.release.set()
    response = engine.complete(request(stream=False))
    assert response["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize("queue_capacity", [0, 4])
def test_request_deadline_cancels_active_generation_with_explicit_error(runtime, queue_capacity):
    engine, model = runtime(queue_capacity=queue_capacity)
    model.release.clear()
    with engine.generation(request(), deadline=time.monotonic() + 0.02) as generation:
        events = list(generation.chunks())
    assert events[-1]["error"]["code"] == "request_timeout"
    assert events[-1]["usage"]["completion_tokens"] == 1
    assert "[DONE]" not in events and not generation.worker.is_alive()
    assert engine.failed is False


def test_model_exception_stream_has_partial_observation_and_unknown_final_usage(runtime):
    engine, model = runtime()
    model.failure = RuntimeError("synthetic model failure")
    events = list(engine.stream(request()))
    assert events[-1]["error"]["code"] == "model_execution_error"
    assert events[-1]["usage"] is None
    assert events[-1]["observed_completion_tokens"] == 1
    assert "[DONE]" not in events
    assert engine.failed is True and not engine.lock.locked()
    assert engine.last_failure["detail"] == "synthetic model failure"
    accounting = engine.accounting()
    assert accounting["unknown_usage_generations"] == accounting["model_failures"] == 1
    assert accounting["known_completion_tokens"] == 0


def test_streamer_decode_failure_still_releases_generator_ownership(runtime, monkeypatch):
    engine, _ = runtime()

    def fail_decode(*args, **kwargs):
        raise ValueError("synthetic decode failure")

    monkeypatch.setattr(engine.tokenizer, "decode", fail_decode)
    events = list(engine.stream(request()))
    assert events[-1]["error"]["code"] == "model_execution_error"
    assert not engine.lock.locked() and not engine.active.worker.is_alive()


def test_disconnect_cancels_and_drains_before_accepting_another_generation(runtime):
    engine, model = runtime()
    model.release.clear()
    model.pause_each = True
    with serving(engine) as address:
        connection = http.client.HTTPConnection(*address, timeout=3)
        connection.request("POST", "/v1/chat/completions", json.dumps(request()))
        response = connection.getresponse()
        assert next_event(response)["choices"][0]["delta"]["role"] == "assistant"
        assert next_event(response)["choices"][0]["delta"]["content"] == "Hello "
        assert model.paused.wait(1)
        # A reset makes the next actual network write report a transport failure.
        sock = response.fp.raw._sock
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        response.close()
        connection.close()
        model.release.set()
        deadline = time.monotonic() + 2
        while engine.accounting()["transport_failures"] == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert engine.accounting()["transport_failures"] == 1
        assert model.cancel_seen.is_set()
        assert not engine.lock.locked() and not engine.active.worker.is_alive()
        assert any(name == "transport_failed" for name, _ in engine.events)
        assert engine.failed is False
        model.pause_each = False
        model.release.set()
        assert engine.complete(request(stream=False))["usage"]["completion_tokens"] == 4


@pytest.mark.parametrize("change", [
    {"stream": "true"}, {"n": 2}, {"n": True},
    {"stream_options": {"include_usage": "true"}},
    {"stream_options": {"unsupported": True}}, {"max_time": 999},
])
def test_invalid_openai_extensions_rejected_before_model_generation(runtime, change):
    engine, model = runtime()
    with pytest.raises(service.RequestError):
        engine.complete({**request(), **change})
    assert model.options is None and not engine.lock.locked()


@pytest.mark.parametrize("changes", [
    {}, {"max_tokens": 1024, "temperature": 0, "seed": 2**31 - 1},
    {"model": "other"}, {"messages": []}, {"messages": [{"role": "tool", "content": "x"}]},
    {"temperature": True}, {"temperature": 2.1}, {"max_tokens": 1025}, {"seed": -1},
    {"unknown": True},
])
def test_streaming_preserves_frozen_json_request_contract(changes):
    body = {"model": "fixture", "messages": [{"role": "user", "content": "x"}], **changes}
    try:
        expected = service.validate_json_request(body, "fixture")
    except service.RequestError as legacy:
        with pytest.raises(service.RequestError) as actual:
            service.validate_request(body, "fixture")
        assert (actual.value.status, str(actual.value)) == (legacy.status, str(legacy))
    else:
        assert service.validate_request(body, "fixture") == {
            **expected, "stream": False, "include_usage": False,
        }


def test_request_options_require_stream_and_usage_can_be_omitted(runtime):
    engine, _ = runtime()
    with pytest.raises(service.RequestError, match="invalid_stream_options"):
        engine.complete({**request(stream=False), "stream_options": {"include_usage": True}})
    body = request()
    body["stream_options"]["include_usage"] = False
    events = list(engine.stream(body))
    assert events[-1] == "[DONE]"
    assert all("usage" not in event for event in events[:-1])


@pytest.mark.parametrize("queue_capacity", [0, 4])
def test_context_rejection_precedes_generator_and_ownership_is_reusable(
    runtime, monkeypatch, queue_capacity,
):
    engine, model = runtime(queue_capacity=queue_capacity)
    monkeypatch.setattr(Tokenizer, "__call__", lambda *args, **kwargs: Inputs([0] * 16384))
    with pytest.raises(service.RequestError, match="context_budget_exceeded"):
        engine.complete(request(stream=False))
    assert model.options is None and not engine.lock.locked()


def test_tokenizer_receipt_uses_exact_template_and_binds_messages_and_provenance():
    body = request()
    provenance = {"repo": "synthetic-cpu", "revision": "fixture",
                  "files": {"chat_template.jinja": "a" * 64}}
    receipt = service.tokenizer_receipt(
        body["messages"], tokenizer=Tokenizer(), model_id=body["model"], provenance=provenance,
    )
    assert receipt["messages_sha256"] == fingerprint(body["messages"])
    assert receipt["tokenizer_provenance_sha256"] == fingerprint(provenance)
    assert receipt["template"] == {
        "add_generation_prompt": True, "enable_thinking": False,
        "tokenize": False, "add_special_tokens": False,
    }
    assert receipt["input_tokens"] == len(Tokenizer().apply_chat_template(
        body["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=False,
    ).encode())
    assert receipt["receipt_sha256"] == fingerprint({
        key: value for key, value in receipt.items() if key != "receipt_sha256"
    })


def test_module_import_and_pilot_help_use_stdlib_only():
    code = (
        "import sys\n"
        "from scripts import career_streaming_service, career_9b_pilot\n"
        "try:\n"
        "    career_9b_pilot.main(['prepare', '--help'])\n"
        "except SystemExit as error:\n"
        "    assert error.code == 0\n"
        "assert not {'torch', 'transformers', 'peft', 'bitsandbytes'} & sys.modules.keys()\n"
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", code], cwd=Path(__file__).resolve().parents[1],
        capture_output=True, text=True, check=True, timeout=10,
    )
    assert "--stream" in result.stdout


@pytest.mark.parametrize("queue_capacity", [0, 4])
def test_interruption_after_thread_start_drains_before_releasing_ownership(
    runtime, monkeypatch, queue_capacity,
):
    engine, model = runtime(queue_capacity=queue_capacity)
    model.release.clear()
    original_start = threading.Thread.start

    def interrupted_start(worker):
        original_start(worker)
        assert model.first.wait(1)
        raise KeyboardInterrupt

    monkeypatch.setattr(threading.Thread, "start", interrupted_start)
    with pytest.raises(KeyboardInterrupt):
        engine.complete(request(stream=False))
    assert model.cancel_seen.is_set() and model.finished.is_set()
    assert not engine.lock.locked() and not engine.active.worker.is_alive()
    assert engine.accounting()["incomplete_generations"] == 1
    assert engine.failed is False


@pytest.mark.parametrize("stream", [False, True])
def test_incomplete_returned_sequence_is_explicit_over_both_transports(runtime, stream):
    engine, _ = runtime((1,))
    with serving(engine) as address:
        connection = http.client.HTTPConnection(*address, timeout=3)
        try:
            connection.request("POST", "/v1/chat/completions", json.dumps(request(stream=stream)))
            response = connection.getresponse()
            if stream:
                events = read_events(response)
                assert response.status == 200 and "[DONE]" not in events
                failure = events[-1]
            else:
                assert response.status == 500
                failure = json.loads(response.read())
        finally:
            connection.close()
        assert failure["error"]["code"] == "incomplete_generation"
        assert failure["usage"]["completion_tokens"] == 1
        assert engine.failed is False
        assert engine.accounting()["incomplete_generations"] == 1


def test_companion_benchmark_consumes_real_incremental_service_and_exact_receipt(runtime):
    from scripts import benchmark_inference_service as benchmark

    engine, _ = runtime()
    body = request()
    receipt = service.tokenizer_receipt(
        body["messages"], tokenizer=Tokenizer(), model_id=body["model"],
        provenance={"tokenizer_sha256": "a" * 64},
    )
    prompt = SimpleNamespace(input_tokens=receipt["input_tokens"], body=json.dumps(body).encode())
    with serving(engine) as address:
        measured = benchmark.stream_request(
            f"http://{address[0]}:{address[1]}", prompt,
            model_id=body["model"], timeout_seconds=3,
        )
    assert measured.status == "completed"
    assert measured.finish_reason == "stop" and measured.saw_done is True
    assert measured.usage_state == "complete"
    assert measured.usage == {
        "prompt_tokens": receipt["input_tokens"], "completion_tokens": 4,
        "total_tokens": receipt["input_tokens"] + 4,
    }
    assert measured.first_content_at is not None


def test_compact_json_has_content_delta_before_generation_finishes(runtime):
    engine, model = runtime((5, 6, 7, 8, 99))
    model.release.clear()
    with serving(engine) as address:
        connection = http.client.HTTPConnection(*address, timeout=0.3)
        try:
            connection.request("POST", "/v1/chat/completions", json.dumps(request()))
            response = connection.getresponse()
            assert next_event(response)["choices"][0]["delta"]["role"] == "assistant"
            first = next_event(response)
            assert first["choices"][0]["delta"]["content"] == '{"'
            assert model.first.is_set() and not model.finished.is_set()
            model.release.set()
            events = [first, *read_events(response)]
        finally:
            model.release.set()
            connection.close()
    content = "".join(
        row["choices"][0]["delta"].get("content", "")
        for row in events[:-1] if row["choices"]
    )
    assert json.loads(content) == {"name": "tools.list", "arguments": {}}
    assert events[-2]["usage"]["completion_tokens"] == 5
    assert events[-1] == "[DONE]"


def test_byte_fragments_emit_complete_utf8_and_final_usage_counts_every_token(runtime):
    class ByteTokenizer(Tokenizer):
        pieces = {10: b"\xe4", 11: b"\xb8", 12: b"\x96",
                  13: b"\xe7", 14: b"\x95", 15: b"\x8c", 99: b""}

        def decode(self, values, *, skip_special_tokens, clean_up_tokenization_spaces=False):
            assert skip_special_tokens is True and clean_up_tokenization_spaces is False
            return b"".join(self.pieces[value] for value in values).decode("utf-8", errors="replace")

    engine, _ = runtime((10, 11, 12, 13, 14, 15, 99), tokenizer=ByteTokenizer())
    events = list(engine.stream(request()))
    content = [row["choices"][0]["delta"]["content"]
               for row in events[:-1] if row["choices"] and "content" in row["choices"][0]["delta"]]
    assert content == ["世", "界"]
    assert events[-2]["usage"]["completion_tokens"] == 7


def test_final_replacement_character_is_flushed_without_losing_a_token(runtime):
    tokenizer = Tokenizer()
    tokenizer.pieces = {16: "\ufffd", 99: ""}
    engine, _ = runtime((16, 99), tokenizer=tokenizer)
    events = list(engine.stream(request()))
    content = "".join(
        row["choices"][0]["delta"].get("content", "")
        for row in events[:-1] if row["choices"]
    )
    assert content == "\ufffd"
    assert events[-2]["usage"]["completion_tokens"] == 2


def test_allocator_failure_retains_exact_usage_after_generation_returns(runtime, monkeypatch):
    engine, _ = runtime()
    engine.device = "cuda:0"
    monkeypatch.setattr(Inputs, "to", lambda self, device: self)
    monkeypatch.setattr(sys.modules["torch"], "cuda", SimpleNamespace(
        empty_cache=lambda: None, reset_peak_memory_stats=lambda: None,
        synchronize=lambda: None, max_memory_reserved=lambda: service.CAP + 1,
    ), raising=False)
    events = list(engine.stream(request()))
    assert events[-1]["error"]["code"] == "model_execution_error"
    assert events[-1]["usage"]["completion_tokens"] == 4
    assert engine.last_failure["detail"] == "allocator_limit_exceeded"
    assert engine.accounting()["unknown_usage_generations"] == 0
    assert engine.accounting()["known_completion_tokens"] == 4
    assert not engine.lock.locked()


@pytest.mark.parametrize("stream", [False, True])
def test_four_http_clients_queue_and_complete_with_one_serial_generator(runtime, stream):
    engine, model = runtime(queue_capacity=4)
    model.release.clear()
    with serving(engine) as address, ThreadPoolExecutor(max_workers=4) as clients:
        futures = [clients.submit(post_completion, address, request(stream=stream)) for _ in range(4)]
        try:
            assert model.first.wait(1)
            wait_for_accounting(engine, "waiting_requests", 3)
            accounting = engine.accounting()
            assert accounting["admitted_inflight"] == accounting["peak_admitted_requests"] == 4
            assert accounting["queued_requests"] == accounting["peak_queue_depth"] == 3
            assert model.call_count == model.peak_active_calls == 1
        finally:
            model.release.set()
        results = [future.result(timeout=3) for future in futures]
        wait_for_accounting(engine, "admitted_inflight", 0)
        for status, result in results:
            assert status == 200
            if stream:
                assert result[-1] == "[DONE]" and result[-2]["choices"] == []
                assert result[-2]["usage"]["completion_tokens"] == 4
                assert result[-3]["choices"][0]["finish_reason"] == "stop"
            else:
                assert result["choices"][0]["finish_reason"] == "stop"
                assert result["usage"]["completion_tokens"] == 4
                assert result["request_seconds"] >= result["queue_wait_seconds"]
        accounting = engine.accounting()
        assert accounting["admission_attempts"] == accounting["admitted_requests"] == 4
        assert accounting["completed_generations"] == model.call_count == 4
        assert accounting["rejected_requests"] == accounting["queue_timeouts"] == 0
        assert accounting["active_generations"] == accounting["waiting_requests"] == 0
        assert accounting["peak_active_generations"] == model.peak_active_calls == 1
        assert accounting["queue_wait_seconds"] > 0 and accounting["model_execution_seconds"] > 0
        assert accounting["request_seconds"] >= accounting["queue_wait_seconds"]
        starts = [details for event, details in engine.events if event == "generation_started"]
        assert [row["admission_id"] for row in starts] == [1, 2, 3, 4]
        assert starts[0]["queue_wait_seconds"] == 0
        assert all(row["queue_wait_seconds"] > 0 for row in starts[1:])
        finished = [details for event, details in engine.events if event == "request_finished"]
        assert len(finished) == 4
        assert all(row["request_seconds"] >= row["queue_wait_seconds"] for row in finished)
        connection = http.client.HTTPConnection(*address, timeout=3)
        try:
            connection.request("GET", "/health")
            health = json.loads(connection.getresponse().read())
        finally:
            connection.close()
        assert health["inference_queue"] == service.inference_queue_recipe(4)
        assert health["accounting"]["queue_capacity"] == 4


@pytest.mark.parametrize("capacity,status,error", [
    (0, 409, "busy"), (1, 429, "queue_full"), (4, 429, "queue_full"),
])
def test_http_admission_rejects_at_registered_capacity_and_keeps_default_busy(
    runtime, capacity, status, error,
):
    engine, model = runtime(queue_capacity=capacity)
    model.release.clear()
    admitted = max(1, capacity)
    with serving(engine) as address, ThreadPoolExecutor(max_workers=admitted) as clients:
        futures = [
            clients.submit(post_completion, address, request(stream=False)) for _ in range(admitted)
        ]
        try:
            assert model.first.wait(1)
            wait_for_accounting(engine, "waiting_requests", admitted - 1)
            assert post_completion(address, request()) == (status, {"error": error})
            accounting = engine.accounting()
            assert accounting["admitted_requests"] == accounting["admitted_inflight"] == admitted
            assert accounting["admission_attempts"] == admitted + 1
            assert accounting["rejected_requests"] == 1
            assert accounting["busy_rejections"] == int(capacity == 0)
            assert accounting["queue_full_rejections"] == int(capacity != 0)
            assert model.call_count == 1
        finally:
            model.release.set()
        assert all(future.result(timeout=3)[0] == 200 for future in futures)
        wait_for_accounting(engine, "admitted_inflight", 0)
        assert model.call_count == admitted and model.peak_active_calls == 1


def test_queued_http_deadline_expires_without_generation_and_releases_capacity(runtime, monkeypatch):
    engine, model = runtime(queue_capacity=4)
    model.release.clear()
    monkeypatch.setitem(service.STREAM_RECIPE, "request_timeout_seconds", 0.05)
    with serving(engine) as address:
        with engine.generation(request(), deadline=time.monotonic() + 3) as generation:
            assert model.first.wait(1)
            started = time.monotonic()
            assert post_completion(address, request()) == (408, {"error": "request_timeout"})
            assert time.monotonic() - started >= 0.04
            accounting = engine.accounting()
            assert accounting["queue_timeouts"] == accounting["queued_requests"] == 1
            assert accounting["waiting_requests"] == accounting["rejected_requests"] == 0
            assert accounting["admitted_inflight"] == model.call_count == 1
            assert accounting["queue_wait_seconds"] >= 0.04
            assert accounting["generation_attempts"] == 0
            rejection = next(
                details for event, details in engine.events if event == "queued_request_rejected"
            )
            assert rejection["queue_wait_seconds"] >= 0.04
            assert rejection["request_seconds"] >= rejection["queue_wait_seconds"]
            model.release.set()
            assert list(generation.chunks())[-1] == "[DONE]"
        assert post_completion(address, request())[0] == 200
        wait_for_accounting(engine, "admitted_inflight", 0)
        assert model.call_count == engine.accounting()["completed_generations"] == 2


def test_queue_wait_reduces_the_http_generation_time_budget(runtime, monkeypatch):
    engine, model = runtime(queue_capacity=4)
    model.release.clear()
    monkeypatch.setitem(service.STREAM_RECIPE, "request_timeout_seconds", 0.5)
    with serving(engine) as address, ThreadPoolExecutor(max_workers=1) as clients:
        with engine.generation(request(), deadline=time.monotonic() + 3) as generation:
            assert model.first.wait(1)
            future = clients.submit(post_completion, address, request(stream=False))
            try:
                wait_for_accounting(engine, "waiting_requests", 1)
                time.sleep(0.08)
            finally:
                model.release.set()
            assert list(generation.chunks())[-1] == "[DONE]"
        status, result = future.result(timeout=3)
        assert status == 200 and result["queue_wait_seconds"] >= 0.08
        assert 0 < model.options["max_time"] < 0.45
        assert result["request_seconds"] >= result["queue_wait_seconds"]


def test_shutdown_wakes_three_http_waiters_and_drains_active_stream_before_disposal(runtime):
    engine, model = runtime(queue_capacity=4)
    model.release.clear()
    model.return_gate.clear()
    with serving(engine) as address, ThreadPoolExecutor(max_workers=3) as clients:
        connection = http.client.HTTPConnection(*address, timeout=3)
        response = closer = None
        try:
            connection.request("POST", "/v1/chat/completions", json.dumps(request()))
            response = connection.getresponse()
            assert next_event(response)["choices"][0]["delta"]["role"] == "assistant"
            assert next_event(response)["choices"][0]["delta"]["content"] == "Hello "
            futures = [
                clients.submit(post_completion, address, request()) for _ in range(3)
            ]
            wait_for_accounting(engine, "waiting_requests", 3)
            active = engine.active
            closer = threading.Thread(target=engine.close)
            closer.start()
            assert model.cancel_seen.wait(1)
            assert all(
                future.result(timeout=3) == (503, {"error": "model_unavailable"})
                for future in futures
            )
            wait_for_accounting(engine, "waiting_requests", 0)
            assert engine.accounting()["queue_cancellations"] == 3
            assert closer.is_alive() and active.worker.is_alive()
            assert engine.model is model and engine.lock.locked()
            assert post_completion(address, request()) == (503, {"error": "model_unavailable"})
            model.return_gate.set()
            closer.join(3)
            assert not closer.is_alive() and not active.worker.is_alive()
            assert engine.model is None and engine.tokenizer is None
            events = read_events(response)
            assert events[-1]["error"]["code"] == "service_shutdown"
            assert events[-1]["usage"]["completion_tokens"] == 1 and "[DONE]" not in events
            wait_for_accounting(engine, "admitted_inflight", 0)
            accounting = engine.accounting()
            assert accounting["active_generations"] == 0 and accounting["unavailable_rejections"] == 1
            assert accounting["incomplete_generations"] == model.call_count == 1
        finally:
            model.release.set()
            model.return_gate.set()
            if closer is not None:
                closer.join(3)
            if response is not None:
                response.close()
            connection.close()


def test_interrupted_queue_wait_releases_its_slot_and_preserves_active_owner(runtime, monkeypatch):
    engine, model = runtime(queue_capacity=4)
    model.release.clear()
    with engine.generation(request()) as generation:
        assert model.first.wait(1)

        def interrupted_wait(timeout=None):
            raise KeyboardInterrupt

        with monkeypatch.context() as waiting:
            waiting.setattr(engine.admission, "wait", interrupted_wait)
            with pytest.raises(KeyboardInterrupt):
                engine.complete(request(stream=False))
        accounting = engine.accounting()
        assert accounting["waiting_requests"] == 0 and accounting["admitted_inflight"] == 1
        assert accounting["queue_cancellations"] == 1 and model.call_count == 1
        assert engine.active is generation and engine.lock.locked()
        model.release.set()
        assert list(generation.chunks())[-1] == "[DONE]"
    assert engine.complete(request(stream=False))["usage"]["completion_tokens"] == 4
    assert engine.accounting()["admitted_inflight"] == 0


@pytest.mark.parametrize("capacity", [-1, 5, True, False, 4.0, "4", None])
def test_engine_rejects_invalid_queue_capacity_without_starting_a_generator(capacity):
    with pytest.raises(ValueError, match="inference queue capacity"):
        service.StreamingChatEngine(None, None, "synthetic-9b", {}, queue_capacity=capacity)
