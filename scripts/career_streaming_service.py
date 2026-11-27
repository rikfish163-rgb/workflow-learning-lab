"""Opt-in OpenAI SSE transport for the registered single-generator 9B pilot."""

import gc
import json
import queue
import threading
import time
from collections import deque
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler

from scripts.probe_allocator import memory
from scripts.probe_chunked_prefill import CAP, require
from scripts.serve_qwen38 import (
    MAX_CONTEXT,
    MAX_OUTPUT,
    ChatEngine,
    ModelExecutionError,
    RequestError,
    finish_reason,
    request_generation_options,
    validate_context,
)
from scripts.serve_qwen38 import validate_request as validate_json_request
from wll.protocol import fingerprint

STREAM_RECIPE = {
    "protocol": "openai_chat_completions_sse_v1",
    "text_streamer": "incremental_token_decode_v1",
    "usage": "exact_returned_token_ids",
    "generation_max_time_seconds": 75,
    "request_timeout_seconds": 90,
    "socket_timeout_seconds": 5,
}
POLL_SECONDS = 0.1
MAX_INFERENCE_QUEUE_CAPACITY = 4


def inference_queue_recipe(capacity):
    """Capacity includes the active request and requests waiting for the model."""
    if type(capacity) is not int or not 1 <= capacity <= MAX_INFERENCE_QUEUE_CAPACITY:
        raise ValueError("invalid inference queue capacity")
    return {
        "capacity": capacity, "capacity_scope": "admitted_requests",
        "order": "fifo", "max_active_generations": 1,
        "wait_budget": "request_deadline",
    }


def validate_request(body, model_id):
    if not isinstance(body, dict):
        raise RequestError("unsupported_request_fields")
    if type(body.get("stream", False)) is not bool:
        raise RequestError("invalid_stream")
    if type(body.get("n", 1)) is not int or body.get("n", 1) != 1:
        raise RequestError("single_sequence_required")
    options = body.get("stream_options", {})
    if (not isinstance(options, dict) or not set(options) <= {"include_usage"}
            or type(options.get("include_usage", False)) is not bool
            or ("stream_options" in body and not body.get("stream", False))):
        raise RequestError("invalid_stream_options")
    request = validate_json_request({
        key: value for key, value in body.items()
        if key not in {"stream", "stream_options", "n"}
    }, model_id)
    return {**request, "stream": body.get("stream", False),
            "include_usage": options.get("include_usage", False)}


def tokenizer_receipt(messages, *, tokenizer, model_id, provenance):
    """Count the serving template on CPU and bind caller-verified tokenizer files."""
    validate_json_request({"model": model_id, "messages": messages}, model_id)
    if not isinstance(provenance, dict) or not provenance:
        raise ValueError("verified tokenizer provenance required")
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    tokens = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if (not isinstance(tokens, list) or not tokens
            or any(type(token) is not int for token in tokens)):
        raise ValueError("CPU tokenizer must return a flat token ID list")
    validate_context(len(tokens), 1)
    receipt = {
        "schema_version": 1, "model_id": model_id, "messages_sha256": fingerprint(messages),
        "input_tokens": len(tokens),
        "template": {"add_generation_prompt": True, "enable_thinking": False,
                     "tokenize": False, "add_special_tokens": False},
        "tokenizer_provenance": provenance,
        "tokenizer_provenance_sha256": fingerprint(provenance),
    }
    return {**receipt, "receipt_sha256": fingerprint(receipt)}


class _TokenRecorder:
    """Retain token IDs and emit stable UTF-8 prefixes during generation."""

    def __init__(self, streamer):
        self.streamer = streamer
        self.tokens = []
        self.prompt_pending = True
        self.text = ""

    def put(self, value):
        if self.prompt_pending:
            self.prompt_pending = False
            return
        values = value.tolist()
        if values and isinstance(values[0], list):
            require(len(values) == 1, "single streamed sequence required")
            values = values[0]
        self.tokens.extend(values)
        self.emit(final=False)

    def emit(self, *, final):
        text = self.streamer.tokenizer.decode(self.tokens, **self.streamer.decode_kwargs)
        if not final:
            # Qwen's byte-level decoder represents incomplete UTF-8 suffixes
            # with replacement characters until the remaining bytes arrive.
            text = text.rstrip("\ufffd")
        require(text.startswith(self.text), "token decoding changed an emitted prefix")
        delta = text[len(self.text):]
        self.text = text
        self.streamer.on_finalized_text(delta, stream_end=final)

    def end(self):
        self.emit(final=True)


class _Generation:
    def __init__(self, engine, request, deadline, request_started):
        self.engine, self.request = engine, request
        self.deadline = deadline
        self.request_started = request_started
        self.admission_id = 0
        self.queued_at = None
        self.queue_wait_seconds = self.model_execution_seconds = 0.0
        self.cancelled = threading.Event()
        self.done = threading.Event()
        self.cancel_reason = None
        self.worker = self.inputs = self.streamer = self.recorder = None
        self.response = self.usage = self.error = None
        self.prompt_tokens = 0
        self.request_id = 0
        self.created = int(time.time())
        self.started = time.monotonic()
        self.elapsed = 0.0
        self.lock_owned = False

    def cancel(self, reason):
        if not self.done.is_set():
            # The first cancellation reason belongs to this request.
            with self.engine.lifecycle:
                if self.cancel_reason is None:
                    self.cancel_reason = reason
                self.cancelled.set()

    def drain(self):
        if self.worker is not None and self.worker.ident is not None:
            self.worker.join()

    def chunk(self, choices):
        result = {
            "id": f"chatcmpl-{self.request_id}-{self.created}",
            "object": "chat.completion.chunk", "created": self.created,
            "model": self.engine.model_id, "choices": choices,
        }
        if self.request["include_usage"]:
            result["usage"] = None
        return result

    def error_event(self):
        result = {
            "error": self.error, "usage": self.usage,
            "observed_completion_tokens": len(self.recorder.tokens),
            "generation_seconds": self.elapsed, "request_id": self.request_id,
        }
        if self.engine.queue_capacity:
            result.update(
                queue_wait_seconds=self.queue_wait_seconds,
                model_execution_seconds=self.model_execution_seconds,
                request_seconds=time.monotonic() - self.request_started,
            )
        return result

    def chunks(self):
        yield self.chunk([{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}])
        text_parts = []
        while True:
            if time.monotonic() >= self.deadline:
                self.cancel("request_timeout")
            try:
                text = next(self.streamer)
            except queue.Empty:
                if self.done.is_set():
                    break
                continue
            except StopIteration:
                break
            if text:
                text_parts.append(text)
                yield self.chunk([{"index": 0, "delta": {"content": text}, "finish_reason": None}])
        self.drain()
        if self.error is None and "".join(text_parts) != self.response["choices"][0]["message"]["content"]:
            self.engine.model_failure(self, ValueError("streamed and final decoded text differ"))
        if self.error is not None:
            yield self.error_event()
            return
        if time.monotonic() >= self.deadline:
            self.error = {"code": "request_timeout", "type": "incomplete_generation",
                          "message": "request_timeout"}
            yield self.error_event()
            return
        reason = self.response["choices"][0]["finish_reason"]
        yield self.chunk([{"index": 0, "delta": {}, "finish_reason": reason}])
        if self.request["include_usage"]:
            yield {**self.chunk([]), "usage": self.usage}
        yield "[DONE]"


class StreamingChatEngine(ChatEngine):
    def __init__(self, *args, queue_capacity=0, **kwargs):
        if type(queue_capacity) is not int:
            raise ValueError("invalid inference queue capacity")
        self.queue_recipe = None if queue_capacity == 0 else inference_queue_recipe(queue_capacity)
        super().__init__(*args, **kwargs)
        self.lifecycle = threading.Lock()
        self.admission = threading.Condition(self.lifecycle)
        self.queue_capacity = queue_capacity
        self.waiting = deque()
        self.admitted_inflight = 0
        self.closing = False
        self.active = None
        self.counters = {
            "generation_attempts": 0, "completed_generations": 0,
            "incomplete_generations": 0, "model_failures": 0,
            "transport_failures": 0, "unknown_usage_generations": 0,
            "known_prompt_tokens": 0, "known_completion_tokens": 0,
            "generation_seconds": 0.0,
            "admission_attempts": 0, "admitted_requests": 0, "rejected_requests": 0,
            "busy_rejections": 0, "queue_full_rejections": 0, "unavailable_rejections": 0,
            "admission_timeouts": 0, "queued_requests": 0,
            "queue_timeouts": 0, "queue_cancellations": 0,
            "peak_queue_depth": 0, "peak_admitted_requests": 0,
            "active_generations": 0, "peak_active_generations": 0,
            "queue_wait_seconds": 0.0, "request_seconds": 0.0,
            "model_execution_seconds": 0.0,
        }

    def accounting(self):
        with self.lifecycle:
            return {
                **self.counters, "queue_capacity": self.queue_capacity,
                "admitted_inflight": self.admitted_inflight, "waiting_requests": len(self.waiting),
            }

    def model_failure(self, generation, cause):
        with self.admission:
            if generation.done.is_set() and generation.error is None:
                self.counters["completed_generations"] -= 1
                self.counters["incomplete_generations"] += 1
                self.counters["model_failures"] += 1
            self.failed = True
            self.admission.notify_all()
        self.last_failure = {"error_type": type(cause).__name__, "detail": str(cause)[:4096]}
        generation.error = {"code": "model_execution_error", "type": type(cause).__name__,
                            "message": "model_execution_error"}
        self.event("model_error_detail", **self.last_failure)

    def transport_failure(self, generation, cause):
        with self.lifecycle:
            self.counters["transport_failures"] += 1
        self.event("transport_failed", error_type=type(cause).__name__,
                   request_id=generation.request_id if generation is not None else None,
                   usage=generation.usage if generation is not None else None)

    def _prepare(self, generation):
        from transformers import TextIteratorStreamer

        prompt = self.tokenizer.apply_chat_template(
            generation.request["messages"], tokenize=False,
            add_generation_prompt=True, enable_thinking=False,
        )
        generation.inputs = self.tokenizer(
            prompt, return_tensors="pt", add_special_tokens=False,
        )
        generation.prompt_tokens = generation.inputs.input_ids.shape[1]
        validate_context(generation.prompt_tokens, generation.request["max_new"])
        if time.monotonic() >= generation.deadline:
            raise RequestError("request_timeout", 408)
        generation.streamer = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, timeout=POLL_SECONDS,
            skip_special_tokens=True, clean_up_tokenization_spaces=False,
        )
        generation.recorder = _TokenRecorder(generation.streamer)

    def _reject_admission(self, code, status, generation):
        # The caller owns the admission condition.
        counter = {
            "busy": "busy_rejections", "queue_full": "queue_full_rejections",
            "model_unavailable": "unavailable_rejections", "request_timeout": "admission_timeouts",
        }[code]
        self.counters["rejected_requests"] += 1
        self.counters[counter] += 1
        elapsed = time.monotonic() - generation.request_started
        self.counters["request_seconds"] += elapsed
        self.event("request_rejected", error=code, request_seconds=elapsed, queue_wait_seconds=0.0)
        raise RequestError(code, status)

    def _admit(self, request, deadline, request_started):
        generation = _Generation(self, request, deadline, request_started)
        with self.admission:
            self.counters["admission_attempts"] += 1
            if self.closing or self.failed:
                self._reject_admission("model_unavailable", 503, generation)
            if time.monotonic() >= deadline:
                self._reject_admission("request_timeout", 408, generation)
            if self.queue_capacity:
                if self.admitted_inflight >= self.queue_capacity:
                    self._reject_admission("queue_full", 429, generation)
            elif not self.lock.acquire(blocking=False):
                self._reject_admission("busy", 409, generation)
            self.admitted_inflight += 1
            self.counters["admitted_requests"] += 1
            generation.admission_id = self.counters["admitted_requests"]
            self.counters["peak_admitted_requests"] = max(
                self.counters["peak_admitted_requests"], self.admitted_inflight,
            )
            if self.queue_capacity:
                self.waiting.append(generation)
                try:
                    try:
                        while True:
                            if self.closing or self.failed:
                                raise RequestError("model_unavailable", 503)
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                raise RequestError("request_timeout", 408)
                            if self.waiting[0] is generation and self.lock.acquire(blocking=False):
                                self.waiting.popleft()
                                break
                            if generation.queued_at is None:
                                generation.queued_at = time.monotonic()
                                self.counters["queued_requests"] += 1
                                self.counters["peak_queue_depth"] = max(
                                    self.counters["peak_queue_depth"], len(self.waiting),
                                )
                            self.admission.wait(remaining)
                    finally:
                        if generation.queued_at is not None:
                            generation.queue_wait_seconds = time.monotonic() - generation.queued_at
                            self.counters["queue_wait_seconds"] += generation.queue_wait_seconds
                except BaseException as exc:
                    self.waiting.remove(generation)
                    self.admitted_inflight -= 1
                    counter = ("queue_timeouts" if isinstance(exc, RequestError)
                               and exc.status == 408 else "queue_cancellations")
                    self.counters[counter] += 1
                    elapsed = time.monotonic() - request_started
                    self.counters["request_seconds"] += elapsed
                    self.admission.notify_all()
                    self.event("queued_request_rejected", error=str(exc), request_seconds=elapsed,
                               queue_wait_seconds=generation.queue_wait_seconds,
                               admission_id=generation.admission_id)
                    raise
            generation.lock_owned = True
            self.active = generation
        return generation

    @contextmanager
    def generation(self, body, *, deadline=None, request_started=None):
        if request_started is None:
            request_started = time.monotonic()
        request = validate_request(body, self.model_id)
        if deadline is None:
            deadline = request_started + STREAM_RECIPE["request_timeout_seconds"]
        generation = self._admit(request, deadline, request_started)
        try:
            self.event("request_admitted", admission_id=generation.admission_id,
                       queue_wait_seconds=generation.queue_wait_seconds)
            self._prepare(generation)
            with self.lifecycle:
                self.calls += 1
                generation.request_id = self.calls
            generation.worker = threading.Thread(
                target=self._generate, args=(generation,), name=f"career-generator-{self.calls}",
            )
            generation.worker.start()
            yield generation
        finally:
            generation.cancel("request_cancelled")
            generation.drain()
            generation.inputs = None
            elapsed = time.monotonic() - request_started
            with self.admission:
                if generation.lock_owned:
                    generation.lock_owned = False
                    self.lock.release()
                    generation.done.set()
                self.admitted_inflight -= 1
                self.counters["request_seconds"] += elapsed
                self.admission.notify_all()
            self.event("request_finished", admission_id=generation.admission_id,
                       request_id=generation.request_id, request_seconds=elapsed,
                       queue_wait_seconds=generation.queue_wait_seconds,
                       model_execution_seconds=generation.model_execution_seconds,
                       error=generation.error)

    def _generate(self, generation):
        inputs = outputs = tokens = torch = None
        with self.lifecycle:
            self.counters["active_generations"] += 1
            self.counters["peak_active_generations"] = max(
                self.counters["peak_active_generations"], self.counters["active_generations"],
            )
        try:
            if generation.cancelled.is_set():
                return
            import torch
            from transformers import StoppingCriteria, StoppingCriteriaList

            generation.started = time.monotonic()
            generation_deadline = min(
                generation.deadline,
                generation.started + STREAM_RECIPE["generation_max_time_seconds"],
            )

            class CancelOrTimeout(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs):
                    if time.monotonic() >= generation_deadline:
                        generation.cancel(
                            "request_timeout" if generation_deadline == generation.deadline
                            else "generation_timeout",
                        )
                    return torch.full(
                        (input_ids.shape[0],), generation.cancelled.is_set(),
                        device=input_ids.device, dtype=torch.bool,
                    )

            if generation.cancelled.is_set():
                return
            if self.device == "cuda:0":
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            inputs = generation.inputs.to(self.device)
            torch.manual_seed(generation.request["seed"])
            options = request_generation_options(
                temperature=generation.request["temperature"],
                max_new=generation.request["max_new"], pad_token_id=self.tokenizer.eos_token_id,
                prompt_length=generation.prompt_tokens,
            )
            options.update(
                streamer=generation.recorder, stopping_criteria=StoppingCriteriaList([CancelOrTimeout()]),
                max_time=max(0.001, generation_deadline - time.monotonic()),
            )
            self.event("generation_started", prompt_tokens=generation.prompt_tokens,
                       max_new=generation.request["max_new"], admission_id=generation.admission_id,
                       queue_wait_seconds=generation.queue_wait_seconds)
            with torch.inference_mode():
                execution_started = time.monotonic()
                try:
                    outputs = self.model.generate(**inputs, **options)
                finally:
                    generation.model_execution_seconds = time.monotonic() - execution_started
            tokens = outputs[0, generation.prompt_tokens:]
            values = tokens.tolist()
            generation.usage = {
                "prompt_tokens": generation.prompt_tokens, "completion_tokens": len(values),
                "total_tokens": generation.prompt_tokens + len(values),
            }
            if self.device == "cuda:0":
                torch.cuda.synchronize()
                require(torch.cuda.max_memory_reserved() <= CAP, "allocator_limit_exceeded")
            require(0 < len(values) <= generation.request["max_new"], "invalid_generation_length")
            require(values == generation.recorder.tokens, "streamed token IDs differ from generation")
            reason = finish_reason(values, generation.request["max_new"],
                                   self.model.generation_config.eos_token_id)
            if reason == "unknown" and generation.cancel_reason is None:
                generation.cancel("incomplete_generation")
            text = self.tokenizer.decode(
                values, skip_special_tokens=True, clean_up_tokenization_spaces=False,
            )
            generation.response = {
                "model": self.model_id,
                "choices": [{"message": {"role": "assistant", "content": text},
                             "finish_reason": reason}],
                "format_error": None, "backend": self.backend, "usage": generation.usage,
                "generation_seconds": time.monotonic() - generation.started,
                "memory": memory(torch) if self.device == "cuda:0" else None,
                "request_id": generation.request_id,
            }
            if self.queue_capacity:
                generation.response.update(
                    queue_wait_seconds=generation.queue_wait_seconds,
                    model_execution_seconds=generation.model_execution_seconds,
                    request_seconds=time.monotonic() - generation.request_started,
                )
        except BaseException as exc:
            self.model_failure(generation, exc)
        finally:
            inputs = outputs = tokens = generation.inputs = None
            try:
                self._finish_generation(generation, torch)
            finally:
                with self.admission:
                    if generation.lock_owned:
                        generation.lock_owned = False
                        self.lock.release()
                    self.counters["active_generations"] -= 1
                    generation.done.set()
                    self.admission.notify_all()

    def _finish_generation(self, generation, torch):
        if torch is not None and self.device == "cuda:0":
            try:
                gc.collect()
                torch.cuda.empty_cache()
            except Exception as exc:
                self.model_failure(generation, exc)
        generation.elapsed = time.monotonic() - generation.started
        if generation.error is None and generation.cancel_reason is not None:
            generation.error = {
                "code": generation.cancel_reason, "type": "incomplete_generation",
                "message": generation.cancel_reason,
            }
        # Decode errors can also make streamer.end() fail. The worker still
        # releases ownership and the consumer observes done.
        if generation.error is not None:
            try:
                generation.recorder.end()
            except Exception as exc:
                self.model_failure(generation, exc)
        with self.lifecycle:
            self.counters["generation_attempts"] += 1
            outcome = "completed_generations" if generation.error is None else "incomplete_generations"
            self.counters[outcome] += 1
            self.counters["model_failures"] += int(
                generation.error is not None and generation.error["code"] == "model_execution_error",
            )
            if generation.usage is None:
                self.counters["unknown_usage_generations"] += 1
            else:
                self.counters["known_prompt_tokens"] += generation.usage["prompt_tokens"]
                self.counters["known_completion_tokens"] += generation.usage["completion_tokens"]
            self.counters["generation_seconds"] += generation.elapsed
            self.counters["model_execution_seconds"] += generation.model_execution_seconds
        self.event("generation_completed" if generation.error is None else "generation_incomplete",
                   usage=generation.usage, generation_seconds=generation.elapsed,
                   model_execution_seconds=generation.model_execution_seconds,
                   queue_wait_seconds=generation.queue_wait_seconds, error=generation.error)

    def complete(self, body, *, deadline=None):
        with self.generation(body, deadline=deadline) as generation:
            # Consume text concurrently so the same generator owns both transports.
            for _ in generation.chunks():
                pass
            if generation.error is not None:
                if generation.error["code"] == "request_timeout":
                    raise RequestError("request_timeout", 408)
                raise ModelExecutionError(generation.error["code"])
            return generation.response

    def stream(self, body):
        with self.generation(body) as generation:
            yield from generation.chunks()

    def close(self):
        with self.admission:
            self.closing = True
            generation = self.active
            self.admission.notify_all()
        if generation is not None:
            generation.cancel("service_shutdown")
        with self.admission:
            while self.waiting:
                self.admission.wait()
        # The worker releases this lock after dropping its CUDA references.
        # Join as well so model disposal always follows the worker's exit.
        with self.lock:
            if generation is not None:
                generation.drain()
            self.model = self.tokenizer = None


def make_handler(engine):
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(STREAM_RECIPE["socket_timeout_seconds"])
            self.transport_failed = False

        def log_message(self, *args):
            pass

        def transport_failure(self, generation, cause):
            if not self.transport_failed:
                self.transport_failed = True
                engine.transport_failure(generation, cause)

        def respond(self, status, body, *, generation=None):
            payload = json.dumps(body).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                self.wfile.flush()
            except OSError as exc:
                self.transport_failure(generation, exc)

        def write_event(self, body, deadline):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("request_timeout")
            self.connection.settimeout(min(remaining, STREAM_RECIPE["socket_timeout_seconds"]))
            data = body if isinstance(body, str) else json.dumps(body, ensure_ascii=False)
            self.wfile.write(f"data: {data}\n\n".encode())
            self.wfile.flush()

        def do_GET(self):
            try:
                if self.path != "/health":
                    self.respond(404, {"error": "not_found"})
                    return
                health = {
                    "model": engine.model_id, "ready": not engine.failed and not engine.closing,
                    "busy": engine.lock.locked(), "max_context": MAX_CONTEXT,
                    "max_output_tokens": MAX_OUTPUT, "backend": engine.backend,
                    "streaming": STREAM_RECIPE, "accounting": engine.accounting(),
                }
                if engine.queue_recipe is not None:
                    health["inference_queue"] = engine.queue_recipe
                self.respond(200, health)
            except OSError as exc:
                self.transport_failure(None, exc)

        def do_POST(self):
            generation = None
            streaming_started = False
            request_started = time.monotonic()
            deadline = request_started + STREAM_RECIPE["request_timeout_seconds"]
            try:
                if self.path != "/v1/chat/completions":
                    self.respond(404, {"error": "not_found"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 < length <= 2_000_000 or self.headers.get("Transfer-Encoding"):
                        raise ValueError()
                    raw = self.rfile.read(length)
                    if len(raw) != length:
                        raise ValueError()
                    body = json.loads(raw)
                except (ValueError, UnicodeError):
                    raise RequestError("invalid_request_body") from None
                request = validate_request(body, engine.model_id)
                with engine.generation(
                    body, deadline=deadline, request_started=request_started,
                ) as generation:
                    if not request["stream"]:
                        for _ in generation.chunks():
                            pass
                        if generation.error is None:
                            self.respond(200, generation.response, generation=generation)
                        else:
                            status = 408 if generation.error["code"] == "request_timeout" else 500
                            self.respond(status, generation.error_event(), generation=generation)
                        return
                    try:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        streaming_started = True
                        self.close_connection = True
                        for event in generation.chunks():
                            self.write_event(event, deadline)
                    except OSError:
                        generation.cancel("client_disconnected")
                        raise
            except RequestError as exc:
                self.respond(exc.status, {"error": str(exc)})
            except ModelExecutionError as exc:
                self.respond(500, {"error": str(exc)})
            except TimeoutError as exc:
                if not streaming_started:
                    self.respond(408, {"error": "request_timeout"})
                self.transport_failure(generation, exc)
            except OSError as exc:
                self.transport_failure(generation, exc)
            finally:
                if engine.failed:
                    threading.Thread(target=self.server.shutdown, daemon=True).start()

    return Handler
