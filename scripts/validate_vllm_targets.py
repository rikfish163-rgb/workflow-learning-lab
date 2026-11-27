"""Score frozen causal targets through the vLLM 0.34 completions protocol.

Run with ``python3 -m scripts.validate_vllm_targets run --help``. The synchronous
``run_validation`` callable uses the same input validation and private audit
files. Each frozen row makes one request, including one extra completion token.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import ipaddress
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from urllib.parse import urlsplit

INPUT_SCHEMA = "wll-vllm-target-inputs-v1"
REPORT_SCHEMA = "wll-vllm-target-validation-v1"
EVENT_SCHEMA = "wll-vllm-target-event-v1"
MODEL_ID = (
    "qwen35-9b-career-vllm-nf4-001-sft-"
    "0c6bc810efa7e788c90fca510b0eaf587be23d138b5b190807fe1babc30f825f"
)
MAX_INPUT_BYTES = 16 * 1024 * 1024
MAX_RESPONSE_BYTES = 16 * 1024 * 1024
GENERATION = {
    "add_special_tokens": False,
    "echo": True,
    "max_tokens": 1,
    "prompt_logprobs": 1,
    "logprobs": 1,
    "return_token_ids": True,
    "return_tokens_as_token_ids": True,
    "temperature": 0,
    "seed": 17,
    "presence_penalty": 0,
    "frequency_penalty": 0,
    "repetition_penalty": 1,
}
USAGE_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _sha256(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value) is not None


def _finite_number(value):
    if type(value) not in {int, float}:
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _unique_pairs(pairs):
    value = {}
    for key, entry in pairs:
        _require(key not in value, "duplicate_json_key")
        value[key] = entry
    return value


def _bad_constant(_value):
    raise ValueError("nonfinite_json_number")


def _json_float(value):
    number = float(value)
    _require(math.isfinite(number), "nonfinite_json_number")
    return number


def _json(raw):
    try:
        return json.loads(raw, object_pairs_hook=_unique_pairs, parse_constant=_bad_constant,
                          parse_float=_json_float)
    except (ValueError, UnicodeError, RecursionError):
        raise ValueError("invalid_json") from None


def load_inputs(path, inputs_sha256):
    """Validate the frozen private input once, before admitting any HTTP work."""
    _require(_sha256(inputs_sha256), "invalid_inputs_sha256")
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_INPUT_BYTES + 1)
    _require(len(raw) <= MAX_INPUT_BYTES, "input_byte_limit")
    _require(hashlib.sha256(raw).hexdigest() == inputs_sha256, "inputs_sha256_mismatch")
    document = _json(raw)
    _require(type(document) is dict and set(document) == {
        "schema_version", "protocol_file_sha256", "model_id", "model_revision",
        "rows", "acceptance", "reference",
    } and document["schema_version"] == INPUT_SCHEMA, "invalid_input_schema")
    _require(document["model_id"] == MODEL_ID, "unsupported_model_id")
    _require(_sha256(document["protocol_file_sha256"]), "invalid_protocol_sha256")
    revision = document["model_revision"]
    _require(type(revision) is str and re.fullmatch("[0-9a-f]{40}", revision) is not None,
             "invalid_model_revision")
    rows = document["rows"]
    _require(type(rows) is list and rows, "invalid_rows")
    identities = set()
    target_counts = []
    for row in rows:
        _require(type(row) is dict and set(row) == {
            "row_index", "source_row_sha256", "input_ids", "labels",
            "reference_loss", "reference_correct_tokens",
        }, "invalid_row_schema")
        index = row["row_index"]
        _require(type(index) is int and index >= 0 and index not in identities,
                 "invalid_or_duplicate_row_index")
        identities.add(index)
        _require(_sha256(row["source_row_sha256"]), "invalid_source_row_sha256")
        ids, labels = row["input_ids"], row["labels"]
        _require(type(ids) is list and len(ids) >= 2
                 and all(type(token) is int and token >= 0 for token in ids), "invalid_input_ids")
        _require(type(labels) is list and len(labels) == len(ids)
                 and all(type(label) is int and (label == -100 or label >= 0) for label in labels),
                 "invalid_labels")
        _require(labels[0] == -100, "target_position_zero")
        first_target = next((position for position, label in enumerate(labels) if label != -100),
                            len(labels))
        _require(first_target < len(labels)
                 and labels[first_target:] == ids[first_target:], "invalid_causal_target_suffix")
        count = len(labels) - first_target
        target_counts.append(count)
        _require(_finite_number(row["reference_loss"]) and row["reference_loss"] >= 0,
                 "invalid_reference_loss")
        correct = row["reference_correct_tokens"]
        _require(type(correct) is int and 0 <= correct <= count, "invalid_reference_correct_tokens")
    reference = document["reference"]
    _require(type(reference) is dict and set(reference) == {
        "supervised_tokens", "correct_tokens", "weighted_loss",
    }, "invalid_reference_schema")
    supervised = sum(target_counts)
    correct = sum(row["reference_correct_tokens"] for row in rows)
    _require(type(reference["supervised_tokens"]) is int
             and reference["supervised_tokens"] == supervised
             and type(reference["correct_tokens"]) is int
             and reference["correct_tokens"] == correct, "reference_count_mismatch")
    _require(_finite_number(reference["weighted_loss"]) and reference["weighted_loss"] >= 0,
             "invalid_reference_weighted_loss")
    try:
        weighted_loss = math.fsum(
            row["reference_loss"] * count for row, count in zip(rows, target_counts, strict=True)
        ) / supervised
    except (OverflowError, ValueError):
        raise ValueError("invalid_reference_weighted_loss") from None
    _require(math.isfinite(weighted_loss) and math.isclose(
        reference["weighted_loss"], weighted_loss, rel_tol=1e-10, abs_tol=1e-12,
    ), "reference_weighted_loss_mismatch")
    acceptance = document["acceptance"]
    _require(type(acceptance) is dict and set(acceptance) == {
        "min_correct_tokens", "max_weighted_loss",
    }, "invalid_acceptance_schema")
    minimum = acceptance["min_correct_tokens"]
    maximum = acceptance["max_weighted_loss"]
    _require(type(minimum) is int and 0 <= minimum <= supervised
             and _finite_number(maximum) and maximum >= 0, "invalid_acceptance_thresholds")
    return document


def _endpoint(endpoint):
    _require(type(endpoint) is str and not any(ord(char) <= 32 for char in endpoint),
             "invalid_loopback_endpoint")
    try:
        parsed = urlsplit(endpoint)
        host, port = parsed.hostname, parsed.port
        # Resolve localhost synchronously to a fixed address without DNS.
        address = ipaddress.ip_address("127.0.0.1" if host == "localhost" else host)
    except (ValueError, TypeError):
        raise ValueError("invalid_loopback_endpoint") from None
    _require(parsed.scheme == "http" and address.is_loopback
             and parsed.path == "/v1/completions"
             and parsed.username is None and parsed.password is None
             and not parsed.query and not parsed.fragment
             and (port is None or 1 <= port <= 65535), "invalid_loopback_endpoint")
    return str(address), port or 80


def _remaining(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError
    return remaining


class _DeadlineReader(io.RawIOBase):
    """Apply one absolute deadline to every header and body socket read."""

    def __init__(self, transport_socket, deadline):
        super().__init__()
        self.transport_socket = transport_socket
        self.deadline = deadline
        self.stream = transport_socket.makefile("rb", buffering=0)

    def readable(self):
        return True

    def readinto(self, buffer):
        self.transport_socket.settimeout(_remaining(self.deadline))
        size = self.stream.readinto(buffer)
        _remaining(self.deadline)
        return size

    def close(self):
        try:
            self.stream.close()
        finally:
            super().close()


class _DeadlineResponse(http.client.HTTPResponse):
    def __init__(self, transport_socket, *args, deadline, **kwargs):
        super().__init__(transport_socket, *args, **kwargs)
        self.fp.close()
        self.fp = io.BufferedReader(_DeadlineReader(transport_socket, deadline))


@dataclass
class _HttpResult:
    http_status: int | None = None
    raw: bytes = b""
    returned: bool = False
    error_kind: str | None = None
    error_reason: str | None = None


class _ResponseError(ValueError):
    pass


def _post_completion(address, body, timeout_seconds):
    deadline = time.monotonic() + timeout_seconds
    connection = http.client.HTTPConnection(*address, timeout=timeout_seconds)
    connection.response_class = partial(_DeadlineResponse, deadline=deadline)
    response = None
    result = _HttpResult()
    parts = []
    total = 0
    try:
        connection.connect()
        transport_socket = connection.sock
        transport_socket.settimeout(_remaining(deadline))
        connection.request("POST", "/v1/completions", body=body, headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Accept-Encoding": "identity",
            "Connection": "close",
        })
        transport_socket.settimeout(_remaining(deadline))
        response = connection.getresponse()
        result.http_status = response.status
        if response.getheader("Content-Encoding", "identity").lower() != "identity":
            raise _ResponseError("unsupported_response_encoding")
        if response.length is not None and response.length > MAX_RESPONSE_BYTES:
            raise _ResponseError("response_byte_limit")
        while True:
            part = response.read1(min(65536, MAX_RESPONSE_BYTES + 1 - total))
            if not part:
                break
            parts.append(part)
            total += len(part)
            if total > MAX_RESPONSE_BYTES:
                raise _ResponseError("response_byte_limit")
        if response.length not in {None, 0}:
            result.error_kind, result.error_reason = "transport_error", "incomplete_response"
        else:
            result.returned = True
            media_type = response.getheader("Content-Type", "").split(";", 1)[0].strip().lower()
            if result.http_status == 200 and media_type != "application/json":
                raise _ResponseError("non_json_response")
    except TimeoutError:
        result.error_kind, result.error_reason = "transport_error", "request_deadline"
    except _ResponseError as error:
        result.error_kind, result.error_reason = "protocol_error", str(error)
    except (OSError, http.client.HTTPException):
        result.error_kind, result.error_reason = "transport_error", "transport_failure"
    except KeyboardInterrupt:
        result.error_kind, result.error_reason = "interrupted", "operator_interrupt"
    finally:
        result.raw = b"".join(parts)
        if response is not None:
            response.close()
        connection.close()
    return result


def _usage(document, input_tokens):
    value = document.get("usage") if type(document) is dict else None
    if value is None:
        return {"state": "missing", "reported_tokens": {}}
    if type(value) is not dict:
        return {"state": "invalid", "reported_tokens": {}}
    # Each input token occupies at least one file byte. The request adds one
    # completion token, which also bounds valid usage for this protocol.
    reported = {
        key: value[key] for key in USAGE_FIELDS
        if key in value and type(value[key]) is int
        and 0 <= value[key] <= MAX_INPUT_BYTES + 1
    }
    invalid = any(key in value and key not in reported for key in USAGE_FIELDS)
    if "prompt_tokens" in reported:
        invalid |= reported["prompt_tokens"] != input_tokens
    if "completion_tokens" in reported:
        invalid |= reported["completion_tokens"] > GENERATION["max_tokens"]
    if len(reported) == len(USAGE_FIELDS):
        invalid |= reported["total_tokens"] != reported["prompt_tokens"] + reported["completion_tokens"]
    state = "invalid" if invalid else "complete" if len(reported) == len(USAGE_FIELDS) else "partial"
    return {"state": state, "reported_tokens": reported}


def _empty_score(row):
    count = sum(label != -100 for label in row["labels"])
    return {
        "supervised_tokens": count,
        "scored_tokens": 0,
        "missing_target_logprobs": 0,
        "unavailable_tokens": count,
        "nll_sum": 0.0,
        "correct_tokens_lower": 0,
        "correct_tokens_upper": count,
        "definite_incorrect_tokens": 0,
        "ambiguous_top1_tokens": 0,
        "ambiguous_correct_tokens": 0,
        "unknown_correct_tokens": count,
        "errors": [],
    }


def _logprob_entries(value):
    if type(value) is not dict or not value:
        raise _ResponseError("missing_prompt_logprob")
    entries = {}
    for token, entry in value.items():
        if (type(token) is not str or re.fullmatch(r"0|[1-9][0-9]*", token) is None
                or type(entry) is not dict or set(entry) != {"logprob", "rank", "decoded_token"}
                or not _finite_number(entry["logprob"]) or entry["logprob"] > 0
                or type(entry["rank"]) is not int or entry["rank"] < 1
                or type(entry["decoded_token"]) is not str):
            raise _ResponseError("invalid_prompt_logprob")
        try:
            token_id = int(token)
        except ValueError:
            raise _ResponseError("invalid_prompt_logprob") from None
        entries[token_id] = entry
    return entries


def _score_response(document, row):
    if type(document) is not dict or document.get("model") != MODEL_ID:
        raise _ResponseError("response_model_mismatch")
    choices = document.get("choices")
    if (type(choices) is not list or len(choices) != 1 or type(choices[0]) is not dict
            or type(choices[0].get("index")) is not int or choices[0]["index"] != 0):
        raise _ResponseError("invalid_completion_choice")
    choice = choices[0]
    ids = choice.get("prompt_token_ids")
    if (type(ids) is not list or not all(type(token) is int and token >= 0 for token in ids)
            or ids != row["input_ids"]):
        raise _ResponseError("prompt_token_ids_mismatch")
    probabilities = choice.get("prompt_logprobs")
    if type(probabilities) is not list or len(probabilities) != len(ids):
        raise _ResponseError("prompt_logprobs_length_mismatch")
    if probabilities[0] is not None:
        raise _ResponseError("invalid_causal_logprob_origin")
    score = _empty_score(row)
    score["unavailable_tokens"] = 0
    score["unknown_correct_tokens"] = 0
    score["correct_tokens_upper"] = 0
    losses = []
    errors = set()
    for position, target in enumerate(row["labels"]):
        if target == -100:
            continue
        # Slot p predicts input_ids[p] from input_ids[:p]. The labels already
        # carry the mask, so shifting this slot again would score the wrong token.
        try:
            entries = _logprob_entries(probabilities[position])
        except _ResponseError as error:
            errors.add(str(error))
            score["missing_target_logprobs"] += 1
            score["unknown_correct_tokens"] += 1
            continue
        if target in entries:
            score["scored_tokens"] += 1
            losses.append(-entries[target]["logprob"])
        else:
            score["missing_target_logprobs"] += 1
            errors.add("missing_target_logprob")
        maximum = max(entry["logprob"] for entry in entries.values())
        rank_one = {token for token, entry in entries.items() if entry["rank"] == 1}
        if not rank_one or any(entries[token]["logprob"] != maximum for token in rank_one):
            score["unknown_correct_tokens"] += 1
            errors.add("unresolved_top1")
            continue
        candidates = {token for token, entry in entries.items() if entry["logprob"] == maximum}
        if len(candidates) > 1:
            score["ambiguous_top1_tokens"] += 1
            if target in candidates:
                score["ambiguous_correct_tokens"] += 1
            else:
                score["definite_incorrect_tokens"] += 1
        elif target in candidates:
            score["correct_tokens_lower"] += 1
        else:
            score["definite_incorrect_tokens"] += 1
    try:
        score["nll_sum"] = math.fsum(losses)
    except OverflowError:
        raise _ResponseError("nonfinite_nll") from None
    if not math.isfinite(score["nll_sum"]):
        raise _ResponseError("nonfinite_nll")
    score["correct_tokens_upper"] = (
        score["correct_tokens_lower"] + score["ambiguous_correct_tokens"]
        + score["unknown_correct_tokens"]
    )
    score["errors"] = sorted(errors)
    return score


def _write_private(path, raw):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def _sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _event(stream, binding, event, **values):
    record = {
        "schema_version": EVENT_SCHEMA,
        **binding,
        "event": event,
        "time_utc": datetime.now(UTC).isoformat(),
        **values,
    }
    stream.write(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def _aggregate(document, binding, measurements, *, endpoint, timeout_seconds, elapsed_seconds):
    score_fields = (
        "supervised_tokens", "scored_tokens", "missing_target_logprobs", "unavailable_tokens",
        "correct_tokens_lower", "correct_tokens_upper", "definite_incorrect_tokens",
        "ambiguous_top1_tokens", "ambiguous_correct_tokens", "unknown_correct_tokens",
    )
    scores = {key: sum(row["score"][key] for row in measurements) for key in score_fields}
    planned_targets = document["reference"]["supervised_tokens"]
    scores["unattempted_tokens"] = planned_targets - scores["supervised_tokens"]
    scores["supervised_tokens"] = planned_targets
    scores["correct_tokens_upper"] += scores["unattempted_tokens"]
    nll_sums = [row["score"]["nll_sum"] for row in measurements]
    try:
        scores["nll_sum"] = math.fsum(nll_sums)
    except OverflowError:
        scores["nll_sum"] = None
    scores["nll_sum_overflowed"] = scores["nll_sum"] is None
    # Average before summation so a finite weighted loss survives a total
    # that exceeds the binary64 range.
    scores["partial_weighted_loss"] = (
        math.fsum(value / scores["scored_tokens"] for value in nll_sums)
        if scores["scored_tokens"] else None
    )
    complete = scores["scored_tokens"] == planned_targets
    scores["weighted_loss"] = scores["partial_weighted_loss"] if complete else None
    scores["complete_target_logprobs"] = complete
    status_counts = {}
    reasons = {}
    states = dict.fromkeys(("complete", "partial", "missing", "invalid"), 0)
    reported = dict.fromkeys(USAGE_FIELDS, 0)
    coverage = dict.fromkeys(USAGE_FIELDS, 0)
    failed_reported = dict.fromkeys(USAGE_FIELDS, 0)
    returned = failed_unknown_usage = 0
    for measurement in measurements:
        status = measurement["status"]
        status_counts[status] = status_counts.get(status, 0) + 1
        returned += measurement["http_returned"]
        for reason in measurement["errors"]:
            reasons[reason] = reasons.get(reason, 0) + 1
        usage = measurement["usage"]
        states[usage["state"]] += 1
        for key, value in usage["reported_tokens"].items():
            reported[key] += value
            coverage[key] += 1
            if status != "completed":
                failed_reported[key] += value
        failed_unknown_usage += status != "completed" and usage["state"] != "complete"
    attempted = len(measurements)
    completed = status_counts.get("completed", 0)
    acceptance = document["acceptance"]
    correct_passed = scores["correct_tokens_lower"] >= acceptance["min_correct_tokens"]
    loss_passed = complete and scores["weighted_loss"] <= acceptance["max_weighted_loss"]
    coverage_passed = completed == len(document["rows"]) and complete
    passed = coverage_passed and correct_passed and loss_passed
    return {
        "schema_version": REPORT_SCHEMA,
        **binding,
        "model_id": document["model_id"],
        "model_revision": document["model_revision"],
        "endpoint": endpoint,
        "generation": GENERATION,
        "timeout_seconds": timeout_seconds,
        "elapsed_seconds": elapsed_seconds,
        "status": "interrupted" if status_counts.get("interrupted") else "completed",
        "requests": {
            "planned": len(document["rows"]),
            "attempted": attempted,
            "returned": returned,
            "completed": completed,
            "failed": attempted - completed,
            "not_attempted": len(document["rows"]) - attempted,
            "status_counts": status_counts,
            "error_counts": reasons,
            "http_seconds": sum(row["elapsed_seconds"] for row in measurements),
        },
        "cost": {
            "planned_input_tokens": sum(len(row["input_ids"]) for row in document["rows"]),
            "attempted_input_tokens": sum(row["input_tokens"] for row in measurements),
            "planned_extra_completion_tokens": len(document["rows"]),
            "requested_extra_completion_tokens": attempted,
            "failed_input_tokens": sum(
                row["input_tokens"] for row in measurements if row["status"] != "completed"
            ),
            "failed_requested_completion_tokens": attempted - completed,
            "usage_state_counts": states,
            "reported_tokens": reported,
            "calls_with_reported_tokens": coverage,
            "unknown_usage_calls": attempted - states["complete"],
            "failed_reported_tokens": failed_reported,
            "failed_unknown_usage_calls": failed_unknown_usage,
            "complete_all_attempted": states["complete"] == attempted,
            "complete_all_planned": states["complete"] == len(document["rows"]),
        },
        "scores": scores,
        "reference": document["reference"],
        "acceptance": acceptance,
        "gate": {
            "passed": passed,
            "complete_coverage": coverage_passed,
            "correct_tokens_passed": correct_passed,
            "weighted_loss_passed": loss_passed,
            "correct_tokens_basis": "conservative_lower_bound",
        },
    }


def run_validation(*, inputs_path, inputs_sha256, endpoint, output_path, timeout_seconds=90):
    """Make one bounded synchronous POST per row and return an aggregate.

    The newly created output directory contains fsynced ``events.jsonl``,
    private response bytes, and ``aggregate.json``. HTTP and protocol failures
    retain their cost and coverage counters while the remaining rows continue.
    """
    started = time.monotonic()
    document = load_inputs(inputs_path, inputs_sha256)
    address = _endpoint(endpoint)
    _require(_finite_number(timeout_seconds) and timeout_seconds > 0, "invalid_timeout_seconds")
    binding = {
        "inputs_sha256": inputs_sha256,
        "protocol_file_sha256": document["protocol_file_sha256"],
    }
    output = Path(output_path)
    output.mkdir(mode=0o700)
    measurements = []
    descriptor = os.open(output / "events.jsonl", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as journal:
        _sync_directory(output.parent)
        _sync_directory(output)
        for ordinal, row in enumerate(document["rows"]):
            body = json.dumps({
                "model": document["model_id"], "prompt": row["input_ids"], **GENERATION,
            }, allow_nan=False, separators=(",", ":")).encode("utf-8")
            identity = {
                "call_index": ordinal,
                "row_index": row["row_index"],
                "source_row_sha256": row["source_row_sha256"],
                "input_tokens": len(row["input_ids"]),
                "requested_completion_tokens": 1,
            }
            _event(journal, binding, "http_start", **identity)
            call_started = time.monotonic()
            result = _post_completion(address, body, timeout_seconds)
            elapsed = time.monotonic() - call_started
            measurement = {
                **identity,
                "elapsed_seconds": elapsed,
                "http_status": result.http_status,
                "http_returned": result.returned,
                "status": result.error_kind or "completed",
                "errors": [result.error_reason] if result.error_reason else [],
                "usage": {"state": "missing", "reported_tokens": {}},
                "score": _empty_score(row),
            }
            measurements.append(measurement)
            response_name = f"response-{ordinal:04d}.bin"
            if result.raw:
                _write_private(output / response_name, result.raw)
                _sync_directory(output)
            if result.returned:
                _event(journal, binding, "http_return", **identity, elapsed_seconds=elapsed,
                       http_status=result.http_status, response_bytes=len(result.raw),
                       response_file=response_name if result.raw else None,
                       response_sha256=hashlib.sha256(result.raw).hexdigest())
            document_response = None
            if result.returned:
                try:
                    document_response = _json(result.raw)
                except ValueError:
                    if not measurement["errors"]:
                        measurement["status"] = "protocol_error"
                        measurement["errors"] = ["invalid_response_json"]
                measurement["usage"] = _usage(document_response, len(row["input_ids"]))
            if result.error_kind is None and result.http_status != 200:
                measurement["status"] = "http_error"
                measurement["errors"] = ["http_status"]
            if measurement["status"] == "completed":
                try:
                    measurement["score"] = _score_response(document_response, row)
                    measurement["errors"] = measurement["score"]["errors"]
                except _ResponseError as error:
                    measurement["errors"] = [str(error)]
                if measurement["errors"]:
                    measurement["status"] = "protocol_error"
            if measurement["status"] != "completed":
                _event(journal, binding, "http_error", **identity, elapsed_seconds=elapsed,
                       http_status=result.http_status, error_kind=measurement["status"],
                       errors=measurement["errors"], response_bytes=len(result.raw),
                       response_file=response_name if result.raw else None)
            _event(journal, binding, "row_result", **measurement)
            if measurement["status"] == "interrupted":
                break
        report = _aggregate(
            document, binding, measurements, endpoint=endpoint, timeout_seconds=timeout_seconds,
            elapsed_seconds=time.monotonic() - started,
        )
        _event(journal, binding, "aggregate", aggregate=report)
        _write_private(output / "aggregate.json",
                       (json.dumps(report, allow_nan=False, indent=2) + "\n").encode("utf-8"))
        _sync_directory(output)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Score frozen targets through vLLM prompt logprobs",
                              allow_abbrev=False)
    run.add_argument("--inputs", type=Path, required=True)
    run.add_argument("--inputs-sha256", required=True)
    run.add_argument("--endpoint", required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--timeout-seconds", type=float, default=90)
    args = parser.parse_args(argv)
    try:
        report = run_validation(
            inputs_path=args.inputs, inputs_sha256=args.inputs_sha256, endpoint=args.endpoint,
            output_path=args.output, timeout_seconds=args.timeout_seconds,
        )
    except (OSError, ValueError):
        parser.exit(2, "vLLM target validation input or private output failed\n")
    print(json.dumps(report, allow_nan=False, separators=(",", ":")))
    if report["status"] == "interrupted":
        return 130
    return 0 if report["gate"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
