"""Freeze inputs and measure a loopback OpenAI SSE service using stdlib transport."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import ipaddress
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

from wll.protocol import fingerprint
from wll.storage import atomic_json

PLAN_SCHEMA = "wll-inference-benchmark-plan-v1"
REPORT_SCHEMA = "wll-inference-benchmark-report-v1"
TEMPLATE = {
    "add_generation_prompt": True, "enable_thinking": False,
    "tokenize": False, "add_special_tokens": False,
}
MAX_INPUT_BYTES = 16 * 1024 * 1024
MAX_EVENT_BYTES = 1024 * 1024
MAX_RESPONSE_BYTES = 16 * 1024 * 1024
FINISH_REASONS = {"stop", "length", "tool_calls", "function_call", "content_filter"}
TOKENIZER_FILES = (
    "config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
    "chat_template.json", "vocab.json", "vocab.txt", "merges.txt", "added_tokens.json",
    "special_tokens_map.json", "tokenizer.model", "spiece.model", "sentencepiece.bpe.model",
)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def _sha(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def _bad_constant(_value):
    raise ValueError("nonfinite JSON number")


def _json(raw):
    try:
        return json.loads(raw, object_pairs_hook=_unique_pairs, parse_constant=_bad_constant)
    except (ValueError, UnicodeError, RecursionError):
        raise ValueError("invalid JSON") from None


def _read_json(path, expected_sha=None):
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_INPUT_BYTES + 1)
    _require(len(raw) <= MAX_INPUT_BYTES, "input file exceeds the byte limit")
    if expected_sha is not None:
        _require(_sha(expected_sha) and hashlib.sha256(raw).hexdigest() == expected_sha,
                 "input receipt identity changed")
    return _json(raw), hashlib.sha256(raw).hexdigest()


def _write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def completion_url(endpoint):
    """Resolve a fixed loopback route without redirects or environment proxies."""
    _require(type(endpoint) is str and not any(ord(char) <= 32 for char in endpoint),
             "invalid loopback endpoint")
    try:
        parsed = urlsplit(endpoint)
        host, port = parsed.hostname, parsed.port
        loopback = host == "localhost" or (host is not None and ipaddress.ip_address(host).is_loopback)
    except ValueError:
        raise ValueError("invalid loopback endpoint") from None
    _require(parsed.scheme == "http" and loopback and not parsed.username and not parsed.password
             and not parsed.query and not parsed.fragment
             and parsed.path in {"", "/", "/v1", "/v1/", "/v1/chat/completions"}
             and (port is None or 1 <= port <= 65535), "invalid loopback endpoint")
    return parsed._replace(path="/v1/chat/completions").geturl()


def _prompts(path, expected_sha=None):
    document, digest = _read_json(path, expected_sha)
    _require(type(document) is dict and set(document) == {"schema_version", "prompts"}
             and document["schema_version"] == 1 and type(document["prompts"]) is list
             and document["prompts"], "invalid prompt file")
    result = {}
    for row in document["prompts"]:
        _require(type(row) is dict and set(row) == {"prompt_id", "messages"},
                 "invalid prompt entry")
        name, messages = row["prompt_id"], row["messages"]
        _require(type(name) is str and re.fullmatch("[A-Za-z0-9._-]{1,80}", name) is not None
                 and name not in result, "invalid or repeated prompt identity")
        _require(type(messages) is list and 1 <= len(messages) <= 256
                 and all(type(message) is dict and set(message) == {"role", "content"}
                         and type(message["role"]) is str
                         and message["role"] in {"system", "user", "assistant"}
                         and type(message["content"]) is str for message in messages),
                 "invalid prompt messages")
        result[name] = messages
    return result, digest


def _receipts(path, expected_sha, prompts, prompts_sha, model_id):
    document, digest = _read_json(path, expected_sha)
    _require(type(document) is dict and set(document) == {
        "schema_version", "model_id", "prompts_sha256", "tokenization_seconds", "receipts",
    } and document["schema_version"] == 1 and document["model_id"] == model_id
             and document["prompts_sha256"] == prompts_sha
             and type(document["receipts"]) is dict
             and document["receipts"].keys() == prompts.keys(),
             "tokenizer receipts differ from frozen prompts")
    _number(document["tokenization_seconds"], minimum=0)
    provenance_hashes = set()
    for name, messages in prompts.items():
        receipt = document["receipts"][name]
        _require(type(receipt) is dict and set(receipt) == {
            "schema_version", "model_id", "messages_sha256", "input_tokens", "template",
            "tokenizer_provenance", "tokenizer_provenance_sha256", "receipt_sha256",
        } and receipt["schema_version"] == 1 and receipt["model_id"] == model_id
                 and receipt["messages_sha256"] == fingerprint(messages)
                 and type(receipt["input_tokens"]) is int and receipt["input_tokens"] > 0
                 and receipt["template"] == TEMPLATE
                 and type(receipt["tokenizer_provenance"]) is dict
                 and receipt["tokenizer_provenance"], "invalid tokenizer receipt")
        provenance_sha = fingerprint(receipt["tokenizer_provenance"])
        _require(receipt["tokenizer_provenance_sha256"] == provenance_sha
                 and receipt["receipt_sha256"] == fingerprint({
                     key: value for key, value in receipt.items() if key != "receipt_sha256"
                 }), "tokenizer receipt binding changed")
        provenance_hashes.add(provenance_sha)
    _require(len(provenance_hashes) == 1, "tokenizer provenance differs across prompts")
    return document, digest, provenance_hashes.pop()


def _number(value, *, minimum, maximum=None):
    _require(type(value) in {int, float} and math.isfinite(value) and value >= minimum
             and (maximum is None or value <= maximum), "invalid numeric configuration")


def _configuration(config):
    _require(type(config) is dict and set(config) == {
        "concurrency", "repetitions", "warmup_repetitions", "bucket_upper_bounds",
        "max_tokens", "temperature", "seed", "timeout_seconds",
    }, "invalid load configuration")
    concurrency, bounds = config["concurrency"], config["bucket_upper_bounds"]
    _require(type(concurrency) is list and concurrency
             and all(type(value) is int and value > 0 for value in concurrency)
             and len(set(concurrency)) == len(concurrency), "invalid concurrency levels")
    _require(type(bounds) is list and bounds
             and all(type(value) is int and value > 0 for value in bounds)
             and bounds == sorted(set(bounds)), "invalid token bucket boundaries")
    for key, minimum in (("repetitions", 1), ("warmup_repetitions", 0), ("max_tokens", 1)):
        _require(type(config[key]) is int and config[key] >= minimum, "invalid repetition or budget")
    _require(type(config["seed"]) is int and 0 <= config["seed"] < 2**31, "invalid policy seed")
    _number(config["temperature"], minimum=0, maximum=2)
    _number(config["timeout_seconds"], minimum=0)
    _require(config["timeout_seconds"] > 0, "request timeout must be positive")
    return config


def _bucket(input_tokens, bounds):
    return next((index for index, upper in enumerate(bounds) if input_tokens <= upper), len(bounds))


def prepare_plan(*, prompts_path, receipts_path, receipts_sha256, output_path, endpoint,
                 model_id, evidence_kind, concurrency=(1,), repetitions=3,
                 warmup_repetitions=1, bucket_upper_bounds=(128, 512, 2048, 8192),
                 max_tokens=128, temperature=0, seed=17, timeout_seconds=90):
    """Freeze receipts and the complete load schedule before any inference call."""
    _require(type(model_id) is str and model_id and evidence_kind in {"synthetic_cpu", "observed_llm"},
             "model identity and evidence kind are required")
    url = completion_url(endpoint)
    prompts, prompts_sha = _prompts(prompts_path)
    receipts, receipt_sha, provenance_sha = _receipts(
        receipts_path, receipts_sha256, prompts, prompts_sha, model_id)
    config = _configuration({
        "concurrency": list(concurrency), "repetitions": repetitions,
        "warmup_repetitions": warmup_repetitions, "bucket_upper_bounds": list(bucket_upper_bounds),
        "max_tokens": max_tokens, "temperature": temperature, "seed": seed,
        "timeout_seconds": timeout_seconds,
    })
    inputs = []
    for name in sorted(prompts):
        receipt = receipts["receipts"][name]
        inputs.append({
            "prompt_id": name, "messages_sha256": receipt["messages_sha256"],
            "input_tokens": receipt["input_tokens"],
            "bucket_index": _bucket(receipt["input_tokens"], config["bucket_upper_bounds"]),
        })
    plan = {
        "schema_version": PLAN_SCHEMA, "created_utc": datetime.now(UTC).isoformat(),
        "client_source_sha256": file_sha256(__file__), "endpoint": url,
        "model_id": model_id, "evidence_kind": evidence_kind,
        "prompts_path": str(Path(prompts_path).resolve()), "prompts_sha256": prompts_sha,
        "receipts_path": str(Path(receipts_path).resolve()), "receipts_sha256": receipt_sha,
        "tokenizer_provenance_sha256": provenance_sha,
        "tokenization_seconds": receipts["tokenization_seconds"],
        "configuration": config, "inputs": inputs,
    }
    _write_new(output_path, plan)
    return plan


def tokenize_prompts(*, prompts_path, assets_path, assets_sha256, model_id, output_path):
    """Optional local CPU tokenization from an operator-trusted asset manifest."""
    _require(os.environ.get("CUDA_VISIBLE_DEVICES") == "",
             "CPU tokenization requires explicitly empty CUDA visibility")
    started = time.monotonic()
    prompts, prompts_sha = _prompts(prompts_path)
    assets, digest = _read_json(assets_path, assets_sha256)
    _require(type(assets) is dict and type(assets.get("model")) is dict, "invalid model assets")
    model = assets["model"]
    _require(type(model.get("files")) is dict and type(model.get("model_directory")) is str
             and type(model.get("repo")) is str and model["repo"]
             and type(model.get("revision")) is str and model["revision"], "invalid tokenizer assets")
    directory = Path(model["model_directory"])
    names = [name for name in TOKENIZER_FILES if (directory / name).exists()]
    _require("tokenizer_config.json" in names and names, "tokenizer files are missing")

    def verified_files():
        result = {}
        for name in names:
            path = directory / name
            metadata = model["files"].get(name)
            _require(type(metadata) is dict and _sha(metadata.get("sha256")) and path.is_file(),
                     "tokenizer file lacks a trusted receipt")
            actual = file_sha256(path)
            _require(actual == metadata["sha256"], "tokenizer asset changed")
            result[name] = actual
        _require(names == [name for name in TOKENIZER_FILES if (directory / name).exists()],
                 "tokenizer inventory changed")
        return result

    before = verified_files()
    from importlib.metadata import version

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        directory, local_files_only=True, trust_remote_code=False)
    provenance = {
        "model_repo": model["repo"], "revision": model["revision"], "assets_sha256": digest,
        "tokenizer_files_sha256": before, "transformers_version": version("transformers"),
        "chat_template_sha256": fingerprint(tokenizer.chat_template),
    }
    result = {}
    for name, messages in prompts.items():
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        _require(type(text) is str, "invalid tokenizer template result")
        tokens = tokenizer(text, add_special_tokens=False)["input_ids"]
        _require(type(tokens) is list and tokens
                 and all(type(token) is int and token >= 0 for token in tokens),
                 "invalid tokenizer result")
        receipt = {
            "schema_version": 1, "model_id": model_id, "messages_sha256": fingerprint(messages),
            "input_tokens": len(tokens), "template": dict(TEMPLATE),
            "tokenizer_provenance": provenance, "tokenizer_provenance_sha256": fingerprint(provenance),
        }
        receipt["receipt_sha256"] = fingerprint(receipt)
        result[name] = receipt
    _require(verified_files() == before, "tokenizer assets changed during counting")
    torch = sys.modules.get("torch")
    _require(torch is None or not torch.cuda.is_initialized(), "CPU tokenizer initialized CUDA")
    document = {
        "schema_version": 1, "model_id": model_id, "prompts_sha256": prompts_sha,
        "tokenization_seconds": time.monotonic() - started, "receipts": result,
    }
    _write_new(output_path, document)
    return document


@dataclass(frozen=True)
class FrozenPrompt:
    prompt_id: str
    input_tokens: int
    bucket_index: int
    body: bytes


@dataclass
class RequestMeasurement:
    expected_input_tokens: int
    started_at: float
    ended_at: float = 0
    status: str = "aborted"
    failure_reason: str | None = None
    http_status: int | None = None
    first_content_at: float | None = None
    last_content_at: float | None = None
    content_events: int = 0
    finish_reason: str | None = None
    saw_done: bool = False
    usage_state: str = "missing"
    usage: dict = field(default_factory=dict)

    @property
    def latency_seconds(self):
        return self.ended_at - self.started_at

    @property
    def ttft_seconds(self):
        if self.first_content_at is None:
            return None
        return self.first_content_at - self.started_at

    @property
    def usage_estimated_tpot_seconds(self):
        output_tokens = self.usage.get("completion_tokens")
        if (self.status != "completed" or self.usage_state != "complete"
                or output_tokens is None or output_tokens <= 1 or self.content_events < 2
                or self.first_content_at is None or self.last_content_at is None):
            return None
        return (self.last_content_at - self.first_content_at) / (output_tokens - 1)


class StreamProtocolError(ValueError):
    pass


def _remaining(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    return remaining


def _sse_events(response, transport_socket, deadline):
    """Read available bytes incrementally and timestamp complete SSE events."""
    buffer = b""
    data = []
    event_type = ""
    event_bytes = total_bytes = 0
    first_line = True
    skip_lf = False
    line_end = re.compile(b"\r\n|\r|\n")
    while True:
        if response.isclosed():
            return
        transport_socket.settimeout(_remaining(deadline))
        part = response.read1(65536)
        received_at = time.monotonic()
        _remaining(deadline)
        if not part:
            return
        total_bytes += len(part)
        if total_bytes > MAX_RESPONSE_BYTES:
            raise StreamProtocolError("response_byte_limit")
        if skip_lf:
            part = part.removeprefix(b"\n")
            skip_lf = False
        buffer += part
        while match := line_end.search(buffer):
            if match.group() == b"\r" and match.end() == len(buffer):
                # A CR ends the line immediately. Consume a following LF once
                # if CRLF is split across transport reads.
                skip_lf = True
            raw_line, buffer = buffer[:match.start()], buffer[match.end():]
            if len(raw_line) > MAX_EVENT_BYTES:
                raise StreamProtocolError("event_byte_limit")
            try:
                line = raw_line.decode("utf-8")
            except UnicodeError:
                raise StreamProtocolError("invalid_utf8") from None
            if first_line:
                line = line.removeprefix("\ufeff")
                first_line = False
            if not line:
                if data:
                    yield event_type, "\n".join(data), received_at
                data, event_type, event_bytes = [], "", 0
                continue
            if line.startswith(":"):
                continue
            name, separator, value = line.partition(":")
            if separator:
                value = value.removeprefix(" ")
            if name == "data":
                data.append(value)
                event_bytes += len(raw_line)
                if event_bytes > MAX_EVENT_BYTES:
                    raise StreamProtocolError("event_byte_limit")
            elif name == "event":
                event_type = value
        if len(buffer) > MAX_EVENT_BYTES:
            raise StreamProtocolError("event_byte_limit")


def _record_usage(measurement, usage, *, final=False):
    if usage is None:
        return
    if type(usage) is not dict:
        measurement.usage_state = "invalid"
        measurement.status, measurement.failure_reason = "protocol_error", "invalid_usage"
        return
    counts = {}
    invalid = False
    for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = usage.get(name)
        if value is not None and (type(value) is not int or value < 0):
            invalid = True
            value = None
        counts[name] = value
    complete = all(value is not None for value in counts.values())
    if complete and counts["total_tokens"] != counts["prompt_tokens"] + counts["completion_tokens"]:
        invalid = True
    measurement.usage = counts
    measurement.usage_state = (
        "invalid" if invalid else "complete" if complete and final
        else "partial" if any(value is not None for value in counts.values()) else "missing"
    )
    if invalid:
        measurement.status, measurement.failure_reason = "protocol_error", "invalid_usage"
    elif counts["prompt_tokens"] is not None and counts["prompt_tokens"] != measurement.expected_input_tokens:
        measurement.status, measurement.failure_reason = "protocol_error", "prompt_token_mismatch"


def _record_event(measurement, event_type, data, received_at, model_id):
    if data == "[DONE]":
        measurement.saw_done = True
        return
    try:
        event = _json(data)
    except ValueError:
        measurement.status, measurement.failure_reason = "protocol_error", "invalid_event_json"
        return
    if type(event) is not dict:
        measurement.status, measurement.failure_reason = "protocol_error", "invalid_event"
        return
    choices = event.get("choices")
    inline_finish = (
        type(choices) is list and len(choices) == 1 and type(choices[0]) is dict
        and choices[0].get("finish_reason") is not None
    )
    _record_usage(measurement, event.get("usage"), final=(
        choices == [] or inline_finish or event_type == "error" or event.get("error") is not None
    ))
    if event_type == "error" or event.get("error") is not None:
        measurement.status, measurement.failure_reason = "stream_error", "server_error"
        return
    if event.get("model", model_id) != model_id:
        measurement.status, measurement.failure_reason = "protocol_error", "model_mismatch"
    if type(choices) is not list or len(choices) > 1:
        measurement.status, measurement.failure_reason = "protocol_error", "invalid_choices"
        return
    if not choices:
        if event.get("usage") is None:
            measurement.status, measurement.failure_reason = "protocol_error", "empty_event"
        return
    choice = choices[0]
    if (type(choice) is not dict or type(choice.get("index", 0)) is not int
            or choice.get("index", 0) != 0):
        measurement.status, measurement.failure_reason = "protocol_error", "invalid_choice"
        return
    delta = choice.get("delta", {})
    if type(delta) is not dict:
        measurement.status, measurement.failure_reason = "protocol_error", "invalid_delta"
        return
    content = delta.get("content")
    if content is not None and type(content) is not str:
        measurement.status, measurement.failure_reason = "protocol_error", "invalid_content_delta"
        return
    if content:
        if measurement.finish_reason is not None:
            measurement.status, measurement.failure_reason = "protocol_error", "content_after_finish"
        if measurement.first_content_at is None:
            measurement.first_content_at = received_at
        measurement.last_content_at = received_at
        measurement.content_events += 1
    reason = choice.get("finish_reason")
    if reason is not None:
        if type(reason) is not str or reason not in FINISH_REASONS:
            measurement.status, measurement.failure_reason = "stream_error", "incomplete_finish"
        else:
            measurement.finish_reason = reason


def _error_body(response, transport_socket, deadline, measurement):
    raw = bytearray()
    while len(raw) <= MAX_EVENT_BYTES:
        if response.isclosed():
            break
        transport_socket.settimeout(_remaining(deadline))
        part = response.read1(min(65536, MAX_EVENT_BYTES + 1 - len(raw)))
        if not part:
            break
        raw.extend(part)
    if len(raw) <= MAX_EVENT_BYTES and raw:
        try:
            document = _json(bytes(raw))
        except ValueError:
            return
        if type(document) is dict:
            _record_usage(measurement, document.get("usage"), final=True)


def stream_request(endpoint, prompt, *, model_id, timeout_seconds):
    """Measure one actual streamed request, preserving failures and known usage."""
    endpoint = completion_url(endpoint)
    measurement = RequestMeasurement(prompt.input_tokens, time.monotonic())
    deadline = measurement.started_at + timeout_seconds
    parsed = urlsplit(endpoint)
    connection = http.client.HTTPConnection(parsed.hostname, parsed.port, timeout=timeout_seconds)
    response = None
    http_error = False
    try:
        connection.connect()
        transport_socket = connection.sock
        transport_socket.settimeout(_remaining(deadline))
        connection.request("POST", parsed.path, body=prompt.body, headers={
            "Content-Type": "application/json", "Accept": "text/event-stream",
            "Accept-Encoding": "identity", "Connection": "close",
        })
        transport_socket.settimeout(_remaining(deadline))
        response = connection.getresponse()
        measurement.http_status = response.status
        http_error = response.status != 200
        media_type = response.getheader("Content-Type", "").split(";", 1)[0].strip().lower()
        if media_type != "text/event-stream":
            measurement.status = "http_error" if http_error else "protocol_error"
            measurement.failure_reason = "http_status" if http_error else "non_sse_response"
            _error_body(response, transport_socket, deadline, measurement)
        elif response.getheader("Content-Encoding", "identity").lower() != "identity":
            measurement.status, measurement.failure_reason = "protocol_error", "unsupported_encoding"
        else:
            for event_type, data, received_at in _sse_events(response, transport_socket, deadline):
                _record_event(measurement, event_type, data, received_at, model_id)
                if measurement.saw_done:
                    break
            if measurement.status == "aborted":
                if measurement.saw_done and measurement.finish_reason is not None:
                    measurement.status = "completed"
                else:
                    measurement.failure_reason = "missing_terminal_event"
    except TimeoutError:
        measurement.status, measurement.failure_reason = "timeout", "request_deadline"
    except StreamProtocolError as error:
        measurement.status, measurement.failure_reason = "protocol_error", str(error)
    except (OSError, http.client.HTTPException):
        measurement.status, measurement.failure_reason = "transport_error", "transport_failure"
    finally:
        if http_error:
            measurement.status, measurement.failure_reason = "http_error", "http_status"
        if response is not None:
            response.close()
        connection.close()
        measurement.ended_at = time.monotonic()
    return measurement


def _distribution(values, denominator):
    values = sorted(value for value in values if value is not None)
    result = {"samples": len(values), "unknown": denominator - len(values), "p50": None, "p95": None}
    if values:
        for key, fraction in (("p50", 0.50), ("p95", 0.95)):
            position = (len(values) - 1) * fraction
            lower = math.floor(position)
            upper = math.ceil(position)
            result[key] = values[lower] + (values[upper] - values[lower]) * (position - lower)
    return result


def summarize(measurements, *, scheduled, wall_seconds):
    """Produce only aggregate counters and empirical, linearly interpolated quantiles."""
    started = len(measurements)
    _require(scheduled >= started and wall_seconds >= 0, "invalid aggregation denominator")
    completed = [row for row in measurements if row.status == "completed"]
    statuses, failures, http_statuses, finish_reasons = {}, {}, {}, {}
    usage_states = {name: 0 for name in ("complete", "partial", "missing", "invalid")}
    known = {name: 0 for name in ("prompt_tokens", "completion_tokens", "total_tokens")}
    coverage = dict.fromkeys(known, 0)
    failed_known_output_tokens = 0
    concurrency_events = []
    for row in measurements:
        concurrency_events.extend(((row.started_at, 1), (row.ended_at, -1)))
        statuses[row.status] = statuses.get(row.status, 0) + 1
        if row.failure_reason:
            failures[row.failure_reason] = failures.get(row.failure_reason, 0) + 1
        if row.http_status is not None:
            key = str(row.http_status)
            http_statuses[key] = http_statuses.get(key, 0) + 1
        if row.finish_reason:
            finish_reasons[row.finish_reason] = finish_reasons.get(row.finish_reason, 0) + 1
        usage_states[row.usage_state] += 1
        for name in known:
            value = row.usage.get(name)
            if value is not None:
                known[name] += value
                coverage[name] += 1
        if row.status != "completed":
            failed_known_output_tokens += row.usage.get("completion_tokens") or 0

    def rate(value):
        return value / wall_seconds if wall_seconds > 0 else None

    active = peak_concurrency = 0
    for _timestamp, change in sorted(concurrency_events):
        active += change
        peak_concurrency = max(peak_concurrency, active)

    return {
        "requests": {
            "scheduled": scheduled, "started": started, "completed": len(completed),
            "failed": started - len(completed), "not_started": scheduled - started,
            "unaccounted": 0,
            "status_counts": statuses, "failure_reasons": failures,
            "http_status_counts": http_statuses, "finish_reason_counts": finish_reasons,
        },
        "wall_seconds": wall_seconds,
        "observed_peak_concurrency": peak_concurrency,
        "submitted_input_tokens": sum(row.expected_input_tokens for row in measurements),
        "usage": {
            "state_counts": usage_states, "unknown_requests": started - usage_states["complete"],
            "complete_all_started": usage_states["complete"] == started,
            "complete_all_scheduled": usage_states["complete"] == scheduled,
            "known_tokens": known, "requests_with_known_tokens": coverage,
            "failed_requests_known_output_tokens": failed_known_output_tokens,
        },
        "throughput": {
            "started_requests_per_second": rate(started),
            "completed_requests_per_second": rate(len(completed)),
            "failed_requests_per_second": rate(started - len(completed)),
            "known_output_tokens_per_second": rate(known["completion_tokens"]),
            "completed_known_output_tokens_per_second": rate(
                known["completion_tokens"] - failed_known_output_tokens),
            "output_tokens_complete_all_started": usage_states["complete"] == started,
        },
        "latency_seconds": _distribution([row.latency_seconds for row in measurements], started),
        "completed_latency_seconds": _distribution(
            [row.latency_seconds for row in completed], len(completed)),
        "ttft_seconds": _distribution([row.ttft_seconds for row in measurements], started),
        "completed_ttft_seconds": _distribution(
            [row.ttft_seconds for row in completed], len(completed)),
        "usage_estimated_tpot_seconds": _distribution(
            [row.usage_estimated_tpot_seconds for row in measurements], started),
        "output_tokens": _distribution(
            [row.usage.get("completion_tokens") for row in measurements], started),
        "single_content_event_requests": sum(row.content_events == 1 for row in measurements),
        "zero_observed_content_span_requests": sum(
            row.content_events > 1 and row.first_content_at == row.last_content_at
            for row in measurements),
    }


def _load_run_inputs(plan_path, plan_sha256):
    plan, _ = _read_json(plan_path, plan_sha256)
    _require(type(plan) is dict and set(plan) == {
        "schema_version", "created_utc", "client_source_sha256", "endpoint", "model_id",
        "evidence_kind", "prompts_path", "prompts_sha256", "receipts_path", "receipts_sha256",
        "tokenizer_provenance_sha256", "tokenization_seconds", "configuration", "inputs",
    } and plan["schema_version"] == PLAN_SCHEMA
             and plan["client_source_sha256"] == file_sha256(__file__),
             "frozen benchmark plan or client changed")
    _require(plan["evidence_kind"] in {"synthetic_cpu", "observed_llm"}
             and type(plan["model_id"]) is str and plan["model_id"], "invalid plan identity")
    _require(completion_url(plan["endpoint"]) == plan["endpoint"], "invalid frozen endpoint")
    config = _configuration(plan["configuration"])
    prompts, prompts_sha = _prompts(plan["prompts_path"], plan["prompts_sha256"])
    receipts, _, provenance_sha = _receipts(
        plan["receipts_path"], plan["receipts_sha256"], prompts, prompts_sha, plan["model_id"])
    expected = [{
        "prompt_id": name, "messages_sha256": fingerprint(prompts[name]),
        "input_tokens": receipts["receipts"][name]["input_tokens"],
        "bucket_index": _bucket(receipts["receipts"][name]["input_tokens"],
                                config["bucket_upper_bounds"]),
    } for name in sorted(prompts)]
    _require(plan["inputs"] == expected and plan["tokenizer_provenance_sha256"] == provenance_sha
             and plan["tokenization_seconds"] == receipts["tokenization_seconds"],
             "frozen prompt counts or tokenizer identity changed")
    result = []
    for row in expected:
        body = json.dumps({
            "model": plan["model_id"], "messages": prompts[row["prompt_id"]],
            "stream": True, "stream_options": {"include_usage": True}, "n": 1,
            "max_tokens": config["max_tokens"], "temperature": config["temperature"],
            "seed": config["seed"],
        }, ensure_ascii=False, allow_nan=False).encode("utf-8")
        result.append(FrozenPrompt(row["prompt_id"], row["input_tokens"], row["bucket_index"], body))
    return plan, result


def _run_phase(plan, prompts, concurrency, repetitions):
    if repetitions == 0:
        return [], 0.0, False
    started = time.monotonic()
    executor = ThreadPoolExecutor(max_workers=concurrency)
    futures = []
    measurements = []
    collected = set()
    interrupted = False
    try:
        for _repetition in range(repetitions):
            for prompt in prompts:
                futures.append(executor.submit(
                    stream_request, plan["endpoint"], prompt, model_id=plan["model_id"],
                    timeout_seconds=plan["configuration"]["timeout_seconds"]))
        for future in as_completed(futures):
            measurements.append(future.result())
            collected.add(future)
    except KeyboardInterrupt:
        interrupted = True
    finally:
        executor.shutdown(wait=True, cancel_futures=interrupted)
        for future in futures:
            if future not in collected and not future.cancelled():
                measurements.append(future.result())
    return measurements, time.monotonic() - started, interrupted


def _phase_totals(groups, phase):
    result = {
        "scheduled": 0, "started": 0, "completed": 0, "failed": 0, "not_started": 0, "unaccounted": 0,
    }
    for group in groups:
        for key in result:
            result[key] += group[phase]["requests"][key]
    return result


def run_benchmark(*, plan_path, plan_sha256, output_path):
    """Run the frozen closed-loop schedule and checkpoint aggregate results."""
    run_started = time.monotonic()
    plan, prompts = _load_run_inputs(plan_path, plan_sha256)
    validation_seconds = time.monotonic() - run_started
    config = plan["configuration"]
    grouped = {}
    for prompt in prompts:
        grouped.setdefault(prompt.bucket_index, []).append(prompt)
    groups = []
    bounds = config["bucket_upper_bounds"]
    for concurrency in config["concurrency"]:
        for index, entries in sorted(grouped.items()):
            group = {
                "bucket_index": index,
                "input_tokens_min": 1 if index == 0 else bounds[index - 1] + 1,
                "input_tokens_max": bounds[index] if index < len(bounds) else None,
                "prompt_count": len(entries), "concurrency": concurrency,
            }
            for phase, repetitions in (
                ("warmup", config["warmup_repetitions"]), ("measurement", config["repetitions"]),
            ):
                group[phase] = summarize([], scheduled=len(entries) * repetitions, wall_seconds=0)
                group[phase]["phase_status"] = "pending"
            groups.append(group)
    report = {
        "schema_version": REPORT_SCHEMA, "plan_sha256": plan_sha256,
        "client_source_sha256": plan["client_source_sha256"], "model_id": plan["model_id"],
        "evidence_kind": plan["evidence_kind"],
        "evidence_scope": "harness_only" if plan["evidence_kind"] == "synthetic_cpu" else "service_inference",
        "tokenizer_provenance_sha256": plan["tokenizer_provenance_sha256"],
        "configuration": config, "prompt_count": len(prompts),
        "started_utc": datetime.now(UTC).isoformat(), "status": "running",
        "validation_seconds": validation_seconds, "tokenization_seconds": plan["tokenization_seconds"],
        "run_wall_seconds": 0, "groups": groups,
        "totals": {phase: _phase_totals(groups, phase) for phase in ("warmup", "measurement")},
        "tpot_method": "usage_based_estimate=(last_content-first_content)/(completion_tokens-1)",
        "percentile_method": "linear_interpolation_at_(n-1)*quantile",
        "load_method": "closed_loop_fixed_workers_new_connection_per_request",
    }
    _write_new(output_path, report)
    interrupted = False
    failed = False
    try:
        for group in groups:
            for phase, repetitions in (
                ("warmup", config["warmup_repetitions"]), ("measurement", config["repetitions"]),
            ):
                group[phase]["phase_status"] = "running"
                group[phase]["requests"]["unaccounted"] = group[phase]["requests"]["scheduled"]
                group[phase]["requests"]["not_started"] = 0
                report["totals"] = {
                    name: _phase_totals(groups, name) for name in ("warmup", "measurement")
                }
                atomic_json(output_path, report)
                measurements, wall_seconds, interrupted = _run_phase(
                    plan, grouped[group["bucket_index"]], group["concurrency"], repetitions)
                group[phase] = summarize(
                    measurements, scheduled=len(grouped[group["bucket_index"]]) * repetitions,
                    wall_seconds=wall_seconds)
                group[phase]["phase_status"] = "interrupted" if interrupted else "completed"
                report["totals"] = {
                    name: _phase_totals(groups, name) for name in ("warmup", "measurement")
                }
                report["run_wall_seconds"] = time.monotonic() - run_started
                atomic_json(output_path, report)
                if interrupted:
                    break
            if interrupted:
                break
    except KeyboardInterrupt:
        interrupted = True
    except Exception:
        failed = True
        raise
    finally:
        report["status"] = "failed" if failed else "interrupted" if interrupted else "completed"
        report["ended_utc"] = datetime.now(UTC).isoformat()
        report["run_wall_seconds"] = time.monotonic() - run_started
        atomic_json(output_path, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    tokenize = commands.add_parser("tokenize", help="Create CPU-only trusted tokenizer receipts")
    tokenize.add_argument("--prompts", type=Path, required=True)
    tokenize.add_argument("--assets", type=Path, required=True)
    tokenize.add_argument("--assets-sha256", required=True)
    tokenize.add_argument("--model-id", required=True)
    tokenize.add_argument("--output", type=Path, required=True)
    prepare = commands.add_parser("prepare", help="Freeze inputs and load before inference")
    prepare.add_argument("--prompts", type=Path, required=True)
    prepare.add_argument("--receipts", type=Path, required=True)
    prepare.add_argument("--receipts-sha256", required=True)
    prepare.add_argument("--endpoint", required=True)
    prepare.add_argument("--model-id", required=True)
    prepare.add_argument("--evidence-kind", choices=["synthetic_cpu", "observed_llm"], required=True)
    prepare.add_argument("--concurrency", type=int, nargs="+", default=[1])
    prepare.add_argument("--repetitions", type=int, default=3)
    prepare.add_argument("--warmup-repetitions", type=int, default=1)
    prepare.add_argument("--bucket-upper-bounds", type=int, nargs="+", default=[128, 512, 2048, 8192])
    prepare.add_argument("--max-tokens", type=int, default=128)
    prepare.add_argument("--temperature", type=float, default=0)
    prepare.add_argument("--seed", type=int, default=17)
    prepare.add_argument("--timeout-seconds", type=float, default=90)
    prepare.add_argument("--output", type=Path, required=True)
    run = commands.add_parser("run", help="Measure the frozen SSE schedule")
    run.add_argument("--plan", type=Path, required=True)
    run.add_argument("--plan-sha256", required=True)
    run.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "tokenize":
            tokenize_prompts(
                prompts_path=args.prompts, assets_path=args.assets,
                assets_sha256=args.assets_sha256, model_id=args.model_id, output_path=args.output)
        elif args.command == "prepare":
            prepare_plan(
                prompts_path=args.prompts, receipts_path=args.receipts,
                receipts_sha256=args.receipts_sha256, output_path=args.output,
                endpoint=args.endpoint, model_id=args.model_id, evidence_kind=args.evidence_kind,
                concurrency=args.concurrency, repetitions=args.repetitions,
                warmup_repetitions=args.warmup_repetitions,
                bucket_upper_bounds=args.bucket_upper_bounds, max_tokens=args.max_tokens,
                temperature=args.temperature, seed=args.seed, timeout_seconds=args.timeout_seconds)
        else:
            report = run_benchmark(
                plan_path=args.plan, plan_sha256=args.plan_sha256, output_path=args.output)
            print(json.dumps({"status": report["status"], "totals": report["totals"]}))
            return 130 if report["status"] == "interrupted" else 0
        print(json.dumps({"sha256": file_sha256(args.output)}))
        return 0
    except (OSError, ValueError, ImportError):
        parser.exit(2, "inference benchmark input, optional tokenizer, or output failed\n")


if __name__ == "__main__":
    raise SystemExit(main())
