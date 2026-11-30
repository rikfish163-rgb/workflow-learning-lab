"""Stdlib loopback transport for a supervisor-owned, registered vLLM worker."""

from __future__ import annotations

import http.client
import ipaddress
import json
import math
import re
import socket
import threading
import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from .inference_request import MAX_CONTEXT, MAX_OUTPUT, RequestError, validate_request

MAX_REQUEST_BYTES = 2_000_000
MAX_JSON_BYTES = 4_000_000
MAX_EVENT_BYTES = 1024 * 1024
MAX_STREAM_BYTES = 16 * 1024 * 1024
FINISH_REASONS = {"stop", "length", "tool_calls", "function_call", "content_filter"}
TIMING_SCOPE = "gateway_request_roundtrip"
TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")


class _GatewayError(RuntimeError):
    def __init__(self, code, http_status=502, outcome="failed"):
        super().__init__(code)
        self.code = code
        self.http_status = http_status
        self.outcome = outcome


class _ClientDisconnected(OSError):
    pass


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _sha(value):
    return type(value) is str and re.fullmatch("[a-f0-9]{64}", value) is not None


def _json_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite JSON number")
    return number


def _upstream_address(endpoint):
    if type(endpoint) is not str or any(ord(char) <= 32 for char in endpoint):
        raise ValueError("invalid loopback upstream")
    try:
        parsed = urlsplit(endpoint)
        host, port = parsed.hostname, parsed.port
        loopback = host == "localhost" or (
            host is not None and ipaddress.ip_address(host).is_loopback
        )
    except ValueError:
        raise ValueError("invalid loopback upstream") from None
    if (
        parsed.scheme != "http" or not loopback
        or parsed.username or parsed.password or parsed.query or parsed.fragment
        or parsed.path not in {"", "/", "/v1", "/v1/", "/v1/chat/completions"}
        or (port is not None and not 1 <= port <= 65535)
    ):
        raise ValueError("invalid loopback upstream")
    return host, port or 80


@dataclass
class _Exchange:
    request_id: int
    started: float
    kind: str = "chat"
    streaming: bool = False
    json_constrained: bool = False
    requested_max_tokens: int | None = None
    admitted: bool = False
    upstream_attempted: bool = False
    response_received: bool = False
    terminal_received: bool = False
    upstream_request_id: str | None = None
    finish_reason: str | None = None
    usage: dict = field(default_factory=lambda: dict.fromkeys(TOKEN_FIELDS))
    usage_complete: bool = False
    usage_invalid: bool = False
    usage_received_seconds: float | None = None
    first_content_seconds: float | None = None
    last_content_seconds: float | None = None
    generation_seconds: float | None = None
    status: str = "active"
    error_code: str | None = None
    elapsed_seconds: float | None = None
    closed_sequence: int | None = None
    client_disconnected: bool = False
    cancelled: threading.Event = field(default_factory=threading.Event)
    connection: http.client.HTTPConnection | None = None
    transport: socket.socket | None = None

    def context_budget_exceeded(self, max_context: int) -> bool | None:
        if self.error_code == "context_budget_exceeded":
            return True
        prompt_tokens = self.usage["prompt_tokens"]
        if prompt_tokens is None or self.requested_max_tokens is None:
            return None
        return prompt_tokens + self.requested_max_tokens > max_context


class VLLMGateway:
    """Own HTTP exchanges and aggregate usage for one trusted model identity.

    The supervisor verifies the loaded backend against its registered plan and
    supplies the three binding digests. The gateway owns HTTP connections.
    """

    def __init__(
        self, *, model_id: str, backend: Mapping, plan_sha256: str, source_sha256: str,
        worker_receipt_sha256: str, upstream_endpoint="http://127.0.0.1:19002/v1",
        max_concurrency=4, request_timeout_seconds=180, socket_timeout_seconds=5,
        max_context=MAX_CONTEXT, max_output_tokens=MAX_OUTPUT,
    ):
        if type(model_id) is not str or not model_id or any(ord(c) <= 32 for c in model_id):
            raise ValueError("a fixed model ID is required")
        if not isinstance(backend, Mapping) or not backend:
            raise ValueError("a verified backend identity is required")
        if not all(_sha(value) for value in (
            plan_sha256, source_sha256, worker_receipt_sha256,
        )):
            raise ValueError("plan, source and worker receipt digests are required")
        if type(max_concurrency) is not int or max_concurrency < 1:
            raise ValueError("concurrency must be a positive integer")
        if not _positive(request_timeout_seconds) or not _positive(socket_timeout_seconds):
            raise ValueError("HTTP deadlines must be finite positive numbers")
        if (
            type(max_context) is not int or max_context < 1
            or type(max_output_tokens) is not int
            or not 1 <= max_output_tokens <= min(max_context, MAX_OUTPUT)
        ):
            raise ValueError("declared context and output limits are required")
        backend_identity = dict(backend)
        backend_identity["gateway_capabilities"] = {
            "response_format": [{"type": "json_object"}],
            "response_format_enforcement": "upstream",
        }
        self._backend_json = json.dumps(backend_identity, allow_nan=False)
        self.host, self.port = _upstream_address(upstream_endpoint)
        self.model_id = model_id
        self.plan_sha256 = plan_sha256
        self.source_sha256 = source_sha256
        self.worker_receipt_sha256 = worker_receipt_sha256
        self.max_concurrency = max_concurrency
        self.request_timeout_seconds = request_timeout_seconds
        self.socket_timeout_seconds = socket_timeout_seconds
        self.max_context = max_context
        self.max_output_tokens = max_output_tokens
        self._lock = threading.Lock()
        self._records: list[_Exchange] = []
        self._active: set[int] = set()
        self._peak_active = 0
        self._closed_sequence = 0
        self.closing = False

    @property
    def backend(self):
        return json.loads(self._backend_json)

    def begin(self, *, kind="chat"):
        with self._lock:
            exchange = _Exchange(len(self._records) + 1, time.monotonic(), kind=kind)
            self._records.append(exchange)
            return exchange

    def admit(self, exchange, request):
        with self._lock:
            if self.closing:
                raise RequestError("gateway_closed", 503)
            if len(self._active) >= self.max_concurrency:
                raise RequestError("busy", 429)
            exchange.streaming = request["stream"]
            exchange.requested_max_tokens = request["max_new"]
            exchange.admitted = True
            self._active.add(exchange.request_id)
            self._peak_active = max(self._peak_active, len(self._active))

    def remaining(self, exchange):
        if self.closing or exchange.cancelled.is_set():
            raise _GatewayError("gateway_closed", 503, "closed")
        remaining = exchange.started + self.request_timeout_seconds - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("request_timeout")
        return remaining

    def observe_usage(self, exchange, usage, *, final, received_at=None):
        if usage is None:
            return
        if type(usage) is not dict:
            with self._lock:
                exchange.usage_invalid = True
                exchange.usage_complete = False
            raise _GatewayError("invalid_upstream_usage")
        counts = {}
        invalid = False
        for name in TOKEN_FIELDS:
            value = usage.get(name)
            if value is not None and (type(value) is not int or value < 0):
                value = None
                invalid = True
            counts[name] = value
        complete = all(value is not None for value in counts.values())
        if complete and counts["total_tokens"] != counts["prompt_tokens"] + counts["completion_tokens"]:
            invalid = True
            counts["total_tokens"] = None
        if received_at is None:
            received_at = time.monotonic()
        with self._lock:
            exchange.usage = {
                name: value if value is not None else exchange.usage[name]
                for name, value in counts.items()
            }
            exchange.usage_invalid = exchange.usage_invalid or invalid
            exchange.usage_complete = final and complete and not exchange.usage_invalid
            exchange.usage_received_seconds = received_at - exchange.started
        if invalid:
            raise _GatewayError("invalid_upstream_usage")

    def finish(self, exchange, status, error_code=None):
        with self._lock:
            if exchange.closed_sequence is not None:
                return
            exchange.elapsed_seconds = time.monotonic() - exchange.started
            if exchange.generation_seconds is None and exchange.upstream_attempted:
                exchange.generation_seconds = exchange.elapsed_seconds
            exchange.status, exchange.error_code = status, error_code
            self._closed_sequence += 1
            exchange.closed_sequence = self._closed_sequence
            self._active.discard(exchange.request_id)

    def closed_requests(self):
        """Return detached metadata-only rows in closure order."""
        with self._lock:
            records = sorted(
                (record for record in self._records if record.closed_sequence is not None),
                key=lambda record: record.closed_sequence,
            )
            return [{
                "request_id": row.request_id, "closed_sequence": row.closed_sequence,
                "kind": row.kind, "stream": row.streaming, "admitted": row.admitted,
                "json_constrained": row.json_constrained,
                "requested_max_tokens": row.requested_max_tokens,
                "max_context": self.max_context,
                "context_budget_exceeded": row.context_budget_exceeded(self.max_context),
                "upstream_attempted": row.upstream_attempted,
                "response_received": row.response_received,
                "terminal_received": row.terminal_received,
                "upstream_request_id": row.upstream_request_id,
                "finish_reason": row.finish_reason, "status": row.status,
                "error_code": row.error_code, "usage": dict(row.usage),
                "usage_complete": row.usage_complete, "usage_invalid": row.usage_invalid,
                "usage_received_seconds": row.usage_received_seconds,
                "first_content_seconds": row.first_content_seconds,
                "last_content_seconds": row.last_content_seconds,
                "generation_seconds": row.generation_seconds,
                "generation_seconds_scope": TIMING_SCOPE,
                "request_seconds": row.elapsed_seconds,
                "client_disconnected": row.client_disconnected,
            } for row in records]

    def accounting(self):
        with self._lock:
            closed = [row for row in self._records if row.closed_sequence is not None]
            attempted = [row for row in closed if row.upstream_attempted]
            pending = [
                row for row in self._records
                if row.upstream_attempted and row.closed_sequence is None
            ]
            statuses = Counter(row.status for row in closed)
            return {
                "requests_received": len(self._records), "closed_requests": len(closed),
                "inflight_requests": len(self._records) - len(closed),
                "admitted_requests": sum(row.admitted for row in self._records),
                "json_constrained_requests": sum(row.json_constrained for row in self._records),
                "rejected_requests": statuses["rejected"],
                "completed_requests": statuses["completed"],
                "failed_requests": len(closed) - statuses["completed"] - statuses["rejected"],
                "upstream_attempts": len(attempted) + len(pending),
                "closed_upstream_attempts": len(attempted),
                "pending_usage_requests": len(pending),
                "upstream_responses": sum(row.response_received for row in self._records),
                "upstream_terminal_responses": sum(row.terminal_received for row in self._records),
                "active_requests": len(self._active), "peak_active_requests": self._peak_active,
                "max_concurrency": self.max_concurrency,
                "known_prompt_tokens": sum(row.usage["prompt_tokens"] or 0 for row in attempted),
                "known_completion_tokens": sum(
                    row.usage["completion_tokens"] or 0 for row in attempted
                ),
                "known_total_tokens": sum(row.usage["total_tokens"] or 0 for row in attempted),
                "context_budget_exceeded_requests": sum(
                    row.context_budget_exceeded(self.max_context) is True for row in attempted
                ),
                "unknown_context_budget_requests": sum(
                    row.context_budget_exceeded(self.max_context) is None for row in attempted
                ),
                "unknown_usage_requests": sum(not row.usage_complete for row in attempted),
                "failed_known_completion_tokens": sum(
                    row.usage["completion_tokens"] or 0
                    for row in attempted if row.status != "completed"
                ),
                "token_cost_complete": not pending and all(row.usage_complete for row in attempted),
                "accounting_complete": len(closed) == len(self._records),
                "client_disconnections": sum(row.client_disconnected for row in closed),
                "status_counts": dict(statuses),
                "failure_codes": dict(Counter(row.error_code for row in closed if row.error_code)),
                "generation_seconds": sum(row.generation_seconds or 0 for row in closed),
                "generation_seconds_scope": TIMING_SCOPE,
                "request_seconds": sum(row.elapsed_seconds for row in closed),
            }

    def health(self, *, probe=True):
        ready = False
        if probe and not self.closing:
            connection = http.client.HTTPConnection(self.host, self.port, timeout=1)
            try:
                connection.request("GET", "/health", headers={"Connection": "close"})
                response = connection.getresponse()
                ready = response.status == 200
                response.close()
            except (OSError, http.client.HTTPException):
                pass
            finally:
                connection.close()
        accounting = self.accounting()
        return {
            "schema_version": "wll-vllm-gateway-health-experimental-v1",
            "model": self.model_id, "ready": ready and not self.closing,
            "busy": accounting["active_requests"] > 0,
            "backend": self.backend, "plan_sha256": self.plan_sha256,
            "source_sha256": self.source_sha256,
            "worker_receipt_sha256": self.worker_receipt_sha256,
            "max_context": self.max_context, "max_output_tokens": self.max_output_tokens,
            "max_concurrency": self.max_concurrency,
            "request_timeout_seconds": self.request_timeout_seconds,
            "accounting": accounting,
        }

    def close(self):
        """Interrupt owned upstream sockets so handler finalizers can close rows."""
        with self._lock:
            self.closing = True
            transports = []
            for exchange in self._records:
                if exchange.closed_sequence is None:
                    exchange.cancelled.set()
                    if exchange.transport is not None:
                        transports.append(exchange.transport)
        for transport in transports:
            try:
                transport.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        # The handler owns buffered HTTP readers and closes them in its finalizer.


def _read_body(response, transport, gateway, exchange, limit):
    raw = bytearray()
    while not response.isclosed():
        transport.settimeout(gateway.remaining(exchange))
        part = response.read1(min(65536, limit + 1 - len(raw)))
        if not part:
            break
        raw.extend(part)
        if len(raw) > limit:
            raise _GatewayError("upstream_response_too_large")
    gateway.remaining(exchange)
    return bytes(raw)


def _sse_frames(response, transport, gateway, exchange):
    """Yield complete real frames incrementally, with normalized line endings."""
    buffer = b""
    lines, data = [], []
    event_type = ""
    frame_bytes = total_bytes = 0
    first_line = True
    skip_lf = False
    line_end = re.compile(b"\r\n|\r|\n")
    while not response.isclosed():
        transport.settimeout(gateway.remaining(exchange))
        part = response.read1(65536)
        received_at = time.monotonic()
        gateway.remaining(exchange)
        if not part:
            return
        total_bytes += len(part)
        if total_bytes > MAX_STREAM_BYTES:
            raise _GatewayError("upstream_response_too_large")
        if skip_lf:
            part = part.removeprefix(b"\n")
            skip_lf = False
        buffer += part
        while match := line_end.search(buffer):
            if match.group() == b"\r" and match.end() == len(buffer):
                skip_lf = True
            raw_line, buffer = buffer[:match.start()], buffer[match.end():]
            frame_bytes += len(raw_line) + 1
            if frame_bytes > MAX_EVENT_BYTES:
                raise _GatewayError("upstream_event_too_large")
            try:
                line = raw_line.decode("utf-8")
            except UnicodeError:
                raise _GatewayError("invalid_upstream_stream") from None
            if first_line:
                line = line.removeprefix("\ufeff")
                first_line = False
            if not line:
                wire = b"\n".join(lines) + b"\n\n"
                yield wire, event_type, "\n".join(data) if data else None, received_at
                lines, data, event_type, frame_bytes = [], [], "", 0
                continue
            lines.append(raw_line)
            name, separator, value = line.partition(":")
            if separator:
                value = value.removeprefix(" ")
            if name == "data":
                data.append(value)
            elif name == "event":
                event_type = value
        if frame_bytes + len(buffer) > MAX_EVENT_BYTES:
            raise _GatewayError("upstream_event_too_large")


def _stream_event(gateway, exchange, event_type, data, received_at):
    if data is None:
        return False
    if data == "[DONE]":
        if exchange.finish_reason is None:
            raise _GatewayError("upstream_missing_finish")
        with gateway._lock:
            exchange.terminal_received = True
            exchange.generation_seconds = received_at - exchange.started
        return False
    try:
        event = json.loads(data, parse_constant=_json_float, parse_float=_json_float)
    except (ValueError, RecursionError):
        raise _GatewayError("invalid_upstream_stream") from None
    if type(event) is not dict:
        raise _GatewayError("invalid_upstream_stream")
    choices = event.get("choices")
    error = event_type == "error" or event.get("error") is not None
    inline_finish = (
        type(choices) is list and len(choices) == 1 and type(choices[0]) is dict
        and choices[0].get("finish_reason") is not None
    )
    gateway.observe_usage(
        exchange, event.get("usage"),
        final=error or inline_finish or choices == [],
        received_at=received_at,
    )
    if error:
        raise _GatewayError("upstream_stream_error")
    if event.get("model", gateway.model_id) != gateway.model_id:
        raise _GatewayError("upstream_model_mismatch")
    if type(choices) is not list or len(choices) > 1:
        raise _GatewayError("invalid_upstream_stream")
    if type(event.get("id")) is str:
        with gateway._lock:
            exchange.upstream_request_id = event["id"]
    if not choices:
        if event.get("usage") is None:
            raise _GatewayError("invalid_upstream_stream")
        return True
    choice = choices[0]
    if type(choice) is not dict or type(choice.get("index", 0)) is not int or choice.get("index", 0) != 0:
        raise _GatewayError("invalid_upstream_stream")
    delta = choice.get("delta", {})
    if type(delta) is not dict:
        raise _GatewayError("invalid_upstream_stream")
    content = delta.get("content")
    if content is not None and type(content) is not str:
        raise _GatewayError("invalid_upstream_stream")
    if content:
        if exchange.finish_reason is not None:
            raise _GatewayError("upstream_content_after_finish")
        with gateway._lock:
            if exchange.first_content_seconds is None:
                exchange.first_content_seconds = received_at - exchange.started
            exchange.last_content_seconds = received_at - exchange.started
    reason = choice.get("finish_reason")
    if reason is not None:
        if type(reason) is not str or reason not in FINISH_REASONS:
            raise _GatewayError("upstream_incomplete_finish")
        with gateway._lock:
            exchange.finish_reason = reason
    return False


def make_handler(gateway: VLLMGateway):
    """Create a handler for the fixed service. Use create_server for owned threads."""
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self):
            super().setup()
            self.connection.settimeout(gateway.socket_timeout_seconds)

        def log_message(self, *_args):
            pass

        def write(self, data, exchange=None):
            if exchange is not None:
                self.connection.settimeout(min(
                    gateway.socket_timeout_seconds, gateway.remaining(exchange),
                ))
            try:
                self.wfile.write(data)
                self.wfile.flush()
            except OSError:
                raise _ClientDisconnected from None

        def respond(self, status, body, exchange=None):
            raw = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
            except OSError:
                raise _ClientDisconnected from None
            self.write(raw, exchange)

        def error_response(self, status, code, exchange, streaming_started):
            body = {"error": {"code": code, "type": "gateway_error", "message": code}}
            if any(value is not None for value in exchange.usage.values()):
                body["usage"] = dict(exchange.usage)
                body["usage_complete"] = exchange.usage_complete
            try:
                if streaming_started:
                    raw = json.dumps(body, ensure_ascii=False).encode()
                    self.write(b"event: error\ndata: " + raw + b"\n\n")
                else:
                    self.respond(status, body)
            except _ClientDisconnected:
                if not gateway.closing:
                    with gateway._lock:
                        exchange.client_disconnected = True

        def do_GET(self):
            try:
                if self.path != "/health":
                    self.respond(404, {"error": "not_found"})
                    return
                health = gateway.health()
                health["handler_threads"] = getattr(self.server, "active_handlers", None)
                self.respond(200, health)
            except _ClientDisconnected:
                pass

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                try:
                    self.respond(404, {"error": "not_found"})
                except _ClientDisconnected:
                    pass
                return
            exchange = gateway.begin()
            streaming_started = False
            status, error_code = "failed", "gateway_internal_error"
            response = None
            try:
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    if not 0 < length <= MAX_REQUEST_BYTES or self.headers.get("Transfer-Encoding"):
                        raise ValueError
                    raw = bytearray()
                    while len(raw) < length:
                        self.connection.settimeout(min(
                            gateway.socket_timeout_seconds, gateway.remaining(exchange),
                        ))
                        part = self.rfile.read1(min(65536, length - len(raw)))
                        if not part:
                            raise ValueError
                        raw.extend(part)
                    body = json.loads(raw)
                except (ValueError, UnicodeError, RecursionError):
                    raise RequestError("invalid_request_body") from None
                validation_body = body
                if isinstance(body, dict) and "response_format" in body:
                    validation_body = {
                        key: value for key, value in body.items() if key != "response_format"
                    }
                try:
                    request = validate_request(validation_body, gateway.model_id)
                except OverflowError:
                    raise RequestError("invalid_generation_parameters") from None
                if "response_format" in body:
                    if (
                        type(body["response_format"]) is not dict
                        or body["response_format"] != {"type": "json_object"}
                    ):
                        raise RequestError("invalid_response_format")
                    with gateway._lock:
                        exchange.json_constrained = True
                if request["max_new"] > gateway.max_output_tokens:
                    raise RequestError("invalid_generation_parameters")
                gateway.admit(exchange, request)
                payload = {
                    "model": gateway.model_id, "messages": request["messages"],
                    "max_tokens": request["max_new"], "temperature": request["temperature"],
                    "seed": request["seed"], "stream": request["stream"], "n": 1,
                }
                if exchange.json_constrained:
                    payload["response_format"] = body["response_format"]
                if request["stream"]:
                    payload["stream_options"] = {"include_usage": True}
                connection = http.client.HTTPConnection(
                    gateway.host, gateway.port,
                    timeout=min(gateway.socket_timeout_seconds, gateway.remaining(exchange)),
                )
                with gateway._lock:
                    gateway.remaining(exchange)
                    exchange.connection = connection
                    exchange.upstream_attempted = True
                connection.connect()
                transport = connection.sock
                with gateway._lock:
                    exchange.transport = transport
                    gateway.remaining(exchange)
                transport.settimeout(gateway.remaining(exchange))
                connection.request("POST", "/v1/chat/completions", json.dumps(payload).encode(), {
                    "Content-Type": "application/json", "Accept-Encoding": "identity",
                    "Accept": "text/event-stream" if request["stream"] else "application/json",
                    "Connection": "close",
                })
                transport.settimeout(gateway.remaining(exchange))
                response = connection.getresponse()
                with gateway._lock:
                    exchange.response_received = True
                if response.status != 200:
                    raw = _read_body(response, transport, gateway, exchange, MAX_JSON_BYTES)
                    try:
                        error_body = json.loads(
                            raw, parse_constant=_json_float, parse_float=_json_float,
                        )
                    except (ValueError, UnicodeError, RecursionError):
                        error_body = {}
                    if type(error_body) is dict:
                        gateway.observe_usage(exchange, error_body.get("usage"), final=True)
                    code = "upstream_http_error"
                    if response.status == 400 and (
                        b"context_budget_exceeded" in raw or b"maximum context length" in raw
                        or b"max_model_len" in raw or b"context_length_exceeded" in raw
                    ):
                        code = "context_budget_exceeded"
                    raise _GatewayError(code, response.status if response.status >= 400 else 502)
                if response.getheader("Content-Encoding", "identity").lower() != "identity":
                    raise _GatewayError("unsupported_upstream_encoding")
                media_type = response.getheader("Content-Type", "").split(";", 1)[0].strip().lower()
                if request["stream"]:
                    if media_type != "text/event-stream":
                        raise _GatewayError("upstream_non_sse_response")
                    try:
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.close_connection = True
                    except OSError:
                        raise _ClientDisconnected from None
                    streaming_started = True
                    for wire, event_type, data, received_at in _sse_frames(
                        response, transport, gateway, exchange,
                    ):
                        usage_only = _stream_event(
                            gateway, exchange, event_type, data, received_at,
                        )
                        if not usage_only or request["include_usage"]:
                            self.write(wire, exchange)
                        if exchange.terminal_received:
                            break
                    if not exchange.terminal_received:
                        raise _GatewayError("upstream_stream_interrupted")
                else:
                    if media_type != "application/json":
                        raise _GatewayError("upstream_non_json_response")
                    raw = _read_body(response, transport, gateway, exchange, MAX_JSON_BYTES)
                    try:
                        result = json.loads(raw, parse_constant=_json_float, parse_float=_json_float)
                    except (ValueError, UnicodeError, RecursionError):
                        raise _GatewayError("invalid_upstream_json") from None
                    if type(result) is not dict:
                        raise _GatewayError("invalid_upstream_json")
                    gateway.observe_usage(exchange, result.get("usage"), final=True)
                    if result.get("model", gateway.model_id) != gateway.model_id:
                        raise _GatewayError("upstream_model_mismatch")
                    choices = result.get("choices")
                    if (
                        type(choices) is not list or len(choices) != 1
                        or type(choices[0]) is not dict
                        or type(choices[0].get("message")) is not dict
                        or type(choices[0]["message"].get("content")) is not str
                        or type(choices[0].get("finish_reason")) is not str
                        or choices[0].get("finish_reason") not in FINISH_REASONS
                    ):
                        raise _GatewayError("invalid_upstream_json")
                    if any(exchange.usage[name] is None for name in TOKEN_FIELDS[:2]):
                        raise _GatewayError("upstream_usage_missing")
                    with gateway._lock:
                        exchange.finish_reason = choices[0]["finish_reason"]
                        exchange.upstream_request_id = (
                            result["id"] if type(result.get("id")) is str else None
                        )
                        exchange.terminal_received = True
                        exchange.generation_seconds = time.monotonic() - exchange.started
                    result["backend"] = gateway.backend
                    result["generation_seconds"] = exchange.generation_seconds
                    result["generation_seconds_scope"] = TIMING_SCOPE
                    self.respond(200, result, exchange)
                status, error_code = "completed", None
            except RequestError as error:
                status, error_code = "rejected", str(error)
                self.error_response(error.status, error_code, exchange, streaming_started)
            except _GatewayError as error:
                status, error_code = error.outcome, error.code
                self.error_response(error.http_status, error_code, exchange, streaming_started)
            except _ClientDisconnected:
                status, error_code = "client_disconnected", "client_disconnected"
                if gateway.closing:
                    status, error_code = "closed", "gateway_closed"
                else:
                    with gateway._lock:
                        exchange.client_disconnected = True
            except TimeoutError:
                status, error_code = "timeout", "request_timeout"
                if gateway.closing:
                    status, error_code = "closed", "gateway_closed"
                self.error_response(504, error_code, exchange, streaming_started)
            except (OSError, http.client.HTTPException):
                status, error_code = "failed", "upstream_transport_error"
                if gateway.closing:
                    status, error_code = "closed", "gateway_closed"
                self.error_response(502, error_code, exchange, streaming_started)
            finally:
                if response is not None:
                    response.close()
                if exchange.connection is not None:
                    exchange.connection.close()
                gateway.finish(exchange, status, error_code)

    return Handler


class GatewayServer(ThreadingHTTPServer):
    """Bound handler creation and join every owned HTTP thread on server_close."""

    daemon_threads = False
    block_on_close = True

    def __init__(self, address, gateway):
        self.gateway = gateway
        self._handler_slots = threading.BoundedSemaphore(gateway.max_concurrency + 2)
        self._clients_lock = threading.Lock()
        self._clients: set[socket.socket] = set()
        super().__init__(address, make_handler(gateway))

    @property
    def active_handlers(self):
        with self._clients_lock:
            return len(self._clients)

    def process_request(self, request, client_address):
        request.settimeout(self.gateway.socket_timeout_seconds)
        if not self._handler_slots.acquire(blocking=False):
            exchange = self.gateway.begin(kind="http_capacity")
            try:
                request.settimeout(min(0.1, self.gateway.socket_timeout_seconds))
                body = b'{"error":{"code":"busy","type":"gateway_error","message":"busy"}}'
                request.sendall(
                    b"HTTP/1.1 429 Too Many Requests\r\nContent-Type: application/json\r\n"
                    b"Connection: close\r\nContent-Length: " + str(len(body)).encode()
                    + b"\r\n\r\n" + body
                )
            except OSError:
                exchange.client_disconnected = True
            finally:
                self.shutdown_request(request)
                self.gateway.finish(exchange, "rejected", "http_capacity")
            return
        with self._clients_lock:
            self._clients.add(request)
        try:
            super().process_request(request, client_address)
        except Exception:
            with self._clients_lock:
                self._clients.discard(request)
            self._handler_slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self._clients_lock:
                self._clients.discard(request)
            self._handler_slots.release()

    def server_close(self):
        self.gateway.close()
        with self._clients_lock:
            clients = list(self._clients)
        for client in clients:
            try:
                client.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        super().server_close()


def create_server(gateway: VLLMGateway, *, host="127.0.0.1", port=19001):
    """Bind a loopback-only service. Shutdown before server_close from its owner."""
    if not isinstance(gateway, VLLMGateway):
        raise ValueError("a trusted VLLMGateway is required")
    if host != "127.0.0.1" or type(port) is not int or not 0 <= port <= 65535:
        raise ValueError("gateway requires an IPv4 loopback bind")
    return GatewayServer((host, port), gateway)
