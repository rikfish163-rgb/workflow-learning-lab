import hashlib
import json
import math
import multiprocessing
import os
import socket
import stat
import subprocess
import sys
import time
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from scripts import validate_vllm_targets as client

PRIVATE_TEXT = "PRIVATE_FIXTURE_TOKEN"


def _inputs(counts=(19, 62, 11, 18, 39, 28), correct=None, minimum=None):
    if correct is None:
        correct = (19, 62, 11, 18, 37, 28) if len(counts) == 6 else counts
    rows = []
    for ordinal, (count, correct_count) in enumerate(zip(counts, correct, strict=True)):
        ids = list(range(1000 + ordinal * 500, 1000 + ordinal * 500 + count + 2))
        rows.append({
            "row_index": (38, 39, 161, 40, 121, 122)[ordinal],
            "source_row_sha256": hashlib.sha256(f"fixture-{ordinal}".encode()).hexdigest(),
            "input_ids": ids,
            "labels": [-100, -100, *ids[2:]],
            "reference_loss": 0.04,
            "reference_correct_tokens": correct_count,
        })
    return {
        "schema_version": client.INPUT_SCHEMA,
        "protocol_file_sha256": "a" * 64,
        "model_id": client.MODEL_ID,
        "model_revision": "b" * 40,
        "rows": rows,
        "acceptance": {
            "min_correct_tokens": sum(correct) - 1 if minimum is None else minimum,
            "max_weighted_loss": 0.06831269688822088,
        },
        "reference": {
            "supervised_tokens": sum(counts),
            "correct_tokens": sum(correct),
            "weighted_loss": 0.04,
        },
    }


def _write_inputs(tmp_path, document):
    path = tmp_path / "inputs.json"
    raw = json.dumps(document, allow_nan=True).encode()
    path.write_bytes(raw)
    path.chmod(0o600)
    return path, hashlib.sha256(raw).hexdigest()


def _entry(probability=-0.04, rank=1):
    return {"logprob": probability, "rank": rank, "decoded_token": PRIVATE_TEXT}


def _fixture_response(row, mode):
    ids = row["input_ids"]
    first = next(position for position, label in enumerate(row["labels"]) if label != -100)
    wrong_count = len(ids) - first - row["reference_correct_tokens"]
    probabilities = [None]
    for position, token in enumerate(ids[1:], 1):
        value = {str(token): _entry(-0.99 if position < first else -0.04)}
        if first <= position < first + wrong_count:
            value = {str(token): _entry(-0.1, 2), str(token + 100000): _entry(-0.01)}
        probabilities.append(value)
    target = ids[first]
    choice = {
        "index": 0,
        "text": PRIVATE_TEXT,
        "finish_reason": "length",
        "prompt_token_ids": ids.copy(),
        "prompt_logprobs": probabilities,
    }
    response = {
        "id": "cpu-fixture",
        "object": "text_completion",
        "created": 0,
        "model": client.MODEL_ID,
        "choices": [choice],
        "usage": {
            "prompt_tokens": len(ids),
            "completion_tokens": 1,
            "total_tokens": len(ids) + 1,
        },
    }
    if mode == "tie":
        probabilities[first] = {
            str(target): _entry(), str(target + 100000): _entry(),
        }
    elif mode == "tie_excludes_target":
        probabilities[first] = {
            str(target): _entry(-0.1, 2),
            str(target + 100000): _entry(-0.01),
            str(target + 100001): _entry(-0.01),
        }
    elif mode == "rounded_tie":
        probabilities[first] = {
            str(target): _entry(-0.04, 2), str(target + 100000): _entry(),
        }
    elif mode == "rank_conflict":
        probabilities[first] = {
            str(target): _entry(-0.04, 2), str(target + 100000): _entry(-0.1),
        }
    elif mode == "missing_top1":
        probabilities[first] = {str(target): _entry(-0.04, 2)}
    elif mode in {"high_loss", "huge_loss"}:
        loss = -0.08 if mode == "high_loss" else -1e308
        for position in range(first, len(ids)):
            probabilities[position] = {str(ids[position]): _entry(loss)}
    elif mode == "missing_target":
        probabilities[first] = {str(target + 100000): _entry()}
    elif mode == "missing_entry":
        probabilities[first] = None
    elif mode == "invalid_entry":
        probabilities[first][str(target)]["logprob"] = 0.1
    elif mode == "huge_token_key":
        probabilities[first] = {"1" * 5000: _entry()}
    elif mode == "no_prompt_probs":
        del choice["prompt_logprobs"]
    elif mode == "id_mismatch":
        choice["prompt_token_ids"][0] += 1
    elif mode == "bool_id":
        choice["prompt_token_ids"][0] = True
    elif mode == "short_probs":
        probabilities.pop()
    elif mode == "bad_origin":
        probabilities[0] = {str(ids[0]): _entry()}
    elif mode == "wrong_model":
        response["model"] = "different-model"
    elif mode == "missing_usage":
        del response["usage"]
    elif mode == "partial_usage":
        response["usage"] = {"prompt_tokens": len(ids)}
    elif mode == "invalid_usage":
        response["usage"]["completion_tokens"] = True
    elif mode == "inconsistent_usage":
        response["usage"]["total_tokens"] += 1
    elif mode == "wrong_usage_prompt":
        response["usage"]["prompt_tokens"] += 1
        response["usage"]["total_tokens"] += 1
    elif mode == "over_completion_budget":
        response["usage"]["completion_tokens"] = 2
        response["usage"]["total_tokens"] += 1
    elif mode == "huge_usage":
        response["usage"]["prompt_tokens"] = 10**4300 - 10
        response["usage"]["total_tokens"] = 10**4300 - 9
    elif mode == "status_503":
        response = {"error": {"message": PRIVATE_TEXT}, "usage": response["usage"]}
    return response


def _serve_fixture(ready, document, modes, request_log):
    """Use one CPU process with a synchronous HTTP server."""
    counter = 0

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args):
            pass

        def do_POST(self):
            nonlocal counter
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with Path(request_log).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"path": self.path, "body": request}) + "\n")
            row = document["rows"][counter]
            mode = modes[counter] if counter < len(modes) else "normal"
            counter += 1
            if mode == "dead":
                self.connection.shutdown(socket.SHUT_RDWR)
                self.close_connection = True
                return
            raw = json.dumps(_fixture_response(row, mode)).encode()
            if mode == "invalid_json":
                raw = b'{"choices":'
            elif mode == "duplicate_json":
                raw = b'{"model":"first","model":"second"}'
            elif mode == "nonfinite_json":
                raw = b'{"unused":1e999}'
            if mode == "slow_headers":
                with suppress(BrokenPipeError, ConnectionResetError):
                    for part in (b"HTTP/1.1 200 OK\r\n", b"Content-Type: ", b"application/json\r\n"):
                        self.connection.sendall(part)
                        time.sleep(0.08)
                self.close_connection = True
                return
            self.send_response(503 if mode == "status_503" else 200)
            self.send_header("Content-Type", "application/json")
            if mode != "no_content_length":
                length = client.MAX_RESPONSE_BYTES + 1 if mode == "oversized" else len(raw)
                self.send_header("Content-Length", str(length))
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            with suppress(BrokenPipeError, ConnectionResetError):
                if mode == "oversized":
                    return
                if mode == "truncated":
                    self.wfile.write(raw[:len(raw) // 2])
                    self.wfile.flush()
                    return
                if mode == "slow_body":
                    for byte in raw:
                        self.wfile.write(bytes([byte]))
                        self.wfile.flush()
                        time.sleep(0.02)
                    return
                self.wfile.write(raw)
                self.wfile.flush()

    server = HTTPServer(("127.0.0.1", 0), Handler)
    ready.send(f"http://127.0.0.1:{server.server_port}/v1/completions")
    ready.close()
    server.serve_forever(poll_interval=0.02)


@contextmanager
def _http_fixture(tmp_path, document, modes=()):
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    request_log = tmp_path / "requests.jsonl"
    process = context.Process(target=_serve_fixture, args=(sender, document, modes, request_log),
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


def _run(tmp_path, document, endpoint, *, timeout=2):
    inputs, digest = _write_inputs(tmp_path, document)
    output = tmp_path / "output"
    report = client.run_validation(
        inputs_path=inputs, inputs_sha256=digest, endpoint=endpoint,
        output_path=output, timeout_seconds=timeout,
    )
    return report, output, digest


def _events(output):
    return [json.loads(line) for line in (output / "events.jsonl").read_text().splitlines()]


def test_exact_protocol_177_targets_cost_and_private_close(tmp_path):
    document = _inputs()
    with _http_fixture(tmp_path, document) as (endpoint, request_log):
        report, output, digest = _run(tmp_path, document, endpoint)
        requests = [json.loads(line) for line in request_log.read_text().splitlines()]
        assert len(requests) == 6
        for request, row in zip(requests, document["rows"], strict=True):
            assert request == {
                "path": "/v1/completions",
                "body": {"model": client.MODEL_ID, "prompt": row["input_ids"], **client.GENERATION},
            }
    assert report["gate"]["passed"]
    assert report["scores"]["supervised_tokens"] == report["scores"]["scored_tokens"] == 177
    assert report["scores"]["correct_tokens_lower"] == report["scores"]["correct_tokens_upper"] == 175
    assert report["scores"]["weighted_loss"] == pytest.approx((175 * 0.04 + 2 * 0.1) / 177)
    assert report["requests"]["completed"] == report["requests"]["returned"] == 6
    input_tokens = sum(len(row["input_ids"]) for row in document["rows"])
    assert report["cost"]["attempted_input_tokens"] == input_tokens
    assert report["cost"]["requested_extra_completion_tokens"] == 6
    assert report["cost"]["reported_tokens"] == {
        "prompt_tokens": input_tokens, "completion_tokens": 6, "total_tokens": input_tokens + 6,
    }
    assert report["cost"]["complete_all_planned"]
    assert json.loads((output / "aggregate.json").read_text()) == report
    events = _events(output)
    assert [event["event"] for event in events] == [
        *["http_start", "http_return", "row_result"] * 6, "aggregate",
    ]
    assert all(event["inputs_sha256"] == digest for event in events)
    assert all(event["protocol_file_sha256"] == document["protocol_file_sha256"] for event in events)
    assert [event["row_index"] for event in events if event["event"] == "http_start"] == [
        row["row_index"] for row in document["rows"]
    ]
    assert stat.S_IMODE(output.stat().st_mode) == 0o700
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in output.iterdir())
    assert len(list(output.glob("response-*.bin"))) == 6
    assert PRIVATE_TEXT not in json.dumps(report)
    assert "input_ids" not in json.dumps(report) and "labels" not in json.dumps(report)


@pytest.mark.parametrize("mode,reason", [
    ("no_prompt_probs", "prompt_logprobs_length_mismatch"),
    ("short_probs", "prompt_logprobs_length_mismatch"),
    ("id_mismatch", "prompt_token_ids_mismatch"),
    ("bool_id", "prompt_token_ids_mismatch"),
    ("bad_origin", "invalid_causal_logprob_origin"),
    ("wrong_model", "response_model_mismatch"),
    ("invalid_json", "invalid_response_json"),
    ("duplicate_json", "invalid_response_json"),
    ("oversized", "response_byte_limit"),
])
def test_invalid_response_never_passes_and_is_audited(tmp_path, mode, reason):
    document = _inputs(counts=(3,))
    with _http_fixture(tmp_path, document, (mode,)) as (endpoint, _request_log):
        report, output, _digest = _run(tmp_path, document, endpoint)
    assert not report["gate"]["passed"]
    assert report["requests"]["failed"] == 1
    assert report["requests"]["status_counts"] == {"protocol_error": 1}
    assert report["requests"]["error_counts"] == {reason: 1}
    assert report["scores"]["unavailable_tokens"] == 3
    assert report["scores"]["weighted_loss"] is None
    assert report["scores"]["correct_tokens_lower"] == 0
    assert report["scores"]["correct_tokens_upper"] == 3
    assert [event["event"] for event in _events(output)][-3:] == [
        "http_error", "row_result", "aggregate",
    ]


@pytest.mark.parametrize("mode,missing,unknown", [
    ("missing_entry", 1, 1),
    ("missing_target", 1, 0),
    ("invalid_entry", 1, 1),
])
def test_missing_probability_preserves_partial_loss_and_full_denominator(tmp_path, mode, missing,
                                                                        unknown):
    document = _inputs(counts=(3,))
    with _http_fixture(tmp_path, document, (mode,)) as (endpoint, _request_log):
        report, _output, _digest = _run(tmp_path, document, endpoint)
    score = report["scores"]
    assert score["supervised_tokens"] == 3
    assert score["scored_tokens"] == 2
    assert score["missing_target_logprobs"] == missing
    assert score["unknown_correct_tokens"] == unknown
    assert score["partial_weighted_loss"] == pytest.approx(0.04)
    assert score["weighted_loss"] is None
    assert not report["gate"]["passed"]
    assert report["cost"]["reported_tokens"]["completion_tokens"] == 1
    assert report["cost"]["failed_reported_tokens"]["completion_tokens"] == 1


@pytest.mark.parametrize("mode", ["dead", "truncated"])
def test_transport_failures_continue_once_per_row_and_count_unknown_cost(tmp_path, mode):
    document = _inputs(counts=(3, 4), correct=(3, 4), minimum=0)
    with _http_fixture(tmp_path, document, (mode, "normal")) as (endpoint, request_log):
        report, output, _digest = _run(tmp_path, document, endpoint)
        assert len(request_log.read_text().splitlines()) == 2
    assert report["requests"]["attempted"] == 2
    assert report["requests"]["status_counts"] == {"transport_error": 1, "completed": 1}
    assert report["requests"]["returned"] == 1
    assert report["scores"]["scored_tokens"] == 4
    assert report["scores"]["unavailable_tokens"] == 3
    assert report["scores"]["weighted_loss"] is None
    assert report["cost"]["requested_extra_completion_tokens"] == 2
    assert report["cost"]["failed_input_tokens"] == 5
    assert report["cost"]["failed_requested_completion_tokens"] == 1
    assert report["cost"]["failed_unknown_usage_calls"] == 1
    assert report["cost"]["unknown_usage_calls"] == 1
    assert not report["cost"]["complete_all_attempted"]
    assert not report["gate"]["passed"]
    assert len([event for event in _events(output) if event["event"] == "http_error"]) == 1


@pytest.mark.parametrize("mode", ["slow_headers", "slow_body"])
def test_deadline_bounds_complete_http_exchange(tmp_path, mode):
    document = _inputs(counts=(3,))
    with _http_fixture(tmp_path, document, (mode,)) as (endpoint, _request_log):
        started = time.monotonic()
        report, _output, _digest = _run(tmp_path, document, endpoint, timeout=0.12)
        elapsed = time.monotonic() - started
    assert elapsed < 1
    assert report["requests"]["error_counts"] == {"request_deadline": 1}
    assert report["requests"]["status_counts"] == {"transport_error": 1}
    assert not report["gate"]["passed"]


@pytest.mark.parametrize("mode,state,known", [
    ("missing_usage", "missing", {}),
    ("partial_usage", "partial", {"prompt_tokens": 5}),
    ("invalid_usage", "invalid", {"prompt_tokens": 5, "total_tokens": 6}),
    ("inconsistent_usage", "invalid", {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 7}),
    ("wrong_usage_prompt", "invalid", {"prompt_tokens": 6, "completion_tokens": 1, "total_tokens": 7}),
    ("over_completion_budget", "invalid", {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}),
])
def test_usage_completeness_is_separate_from_numeric_gate(tmp_path, mode, state, known):
    document = _inputs(counts=(3,))
    with _http_fixture(tmp_path, document, (mode,)) as (endpoint, _request_log):
        report, _output, _digest = _run(tmp_path, document, endpoint)
    assert report["gate"]["passed"]
    assert report["cost"]["usage_state_counts"][state] == 1
    assert report["cost"]["unknown_usage_calls"] == 1
    assert not report["cost"]["complete_all_planned"]
    assert report["cost"]["requested_extra_completion_tokens"] == 1
    for key in client.USAGE_FIELDS:
        assert report["cost"]["reported_tokens"][key] == known.get(key, 0)
        assert report["cost"]["calls_with_reported_tokens"][key] == int(key in known)


def test_http_error_retains_reported_failed_usage(tmp_path):
    document = _inputs(counts=(3,))
    with _http_fixture(tmp_path, document, ("status_503",)) as (endpoint, _request_log):
        report, output, _digest = _run(tmp_path, document, endpoint)
    assert report["requests"]["status_counts"] == {"http_error": 1}
    assert report["requests"]["returned"] == 1
    assert report["cost"]["failed_reported_tokens"] == {
        "prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6,
    }
    assert report["cost"]["failed_unknown_usage_calls"] == 0
    assert not report["gate"]["passed"]
    assert PRIVATE_TEXT not in json.dumps(report)
    assert PRIVATE_TEXT in (output / "response-0000.bin").read_text()


def test_oversized_usage_counts_keep_budget_and_final_audit(tmp_path):
    document = _inputs(counts=(1, 1), correct=(1, 1))
    with _http_fixture(tmp_path, document, ("huge_usage", "huge_usage")) as (endpoint, _request_log):
        report, output, _digest = _run(tmp_path, document, endpoint)
    assert report["gate"]["passed"]
    assert report["cost"]["requested_extra_completion_tokens"] == 2
    assert report["cost"]["usage_state_counts"]["invalid"] == 2
    assert report["cost"]["reported_tokens"] == {
        "prompt_tokens": 0, "completion_tokens": 2, "total_tokens": 0,
    }
    assert report["cost"]["unknown_usage_calls"] == 2
    assert not report["cost"]["complete_all_planned"]
    assert json.loads((output / "aggregate.json").read_text()) == report


@pytest.mark.parametrize("mode", ["tie", "rounded_tie"])
def test_ties_preserve_conservative_bounds(tmp_path, mode):
    document = _inputs(counts=(3,), minimum=3)
    with _http_fixture(tmp_path, document, (mode,)) as (endpoint, _request_log):
        report, _output, _digest = _run(tmp_path, document, endpoint)
    score = report["scores"]
    assert score["correct_tokens_lower"] == 2
    assert score["correct_tokens_upper"] == 3
    assert score["ambiguous_top1_tokens"] == score["ambiguous_correct_tokens"] == 1
    assert report["requests"]["completed"] == 1
    assert report["gate"]["complete_coverage"]
    assert not report["gate"]["correct_tokens_passed"]
    assert not report["gate"]["passed"]


def test_tied_top1_excluding_target_is_definitely_incorrect(tmp_path):
    document = _inputs(counts=(3,), minimum=3)
    with _http_fixture(tmp_path, document, ("tie_excludes_target",)) as (endpoint, _request_log):
        report, _output, _digest = _run(tmp_path, document, endpoint)
    assert report["scores"]["ambiguous_top1_tokens"] == 1
    assert report["scores"]["ambiguous_correct_tokens"] == 0
    assert report["scores"]["correct_tokens_lower"] == report["scores"]["correct_tokens_upper"] == 2
    assert report["scores"]["definite_incorrect_tokens"] == 1


def test_frozen_177_target_gate_uses_lower_bound_of_rank_one_ties(tmp_path):
    document = _inputs()
    with _http_fixture(tmp_path, document, ("tie", "tie")) as (endpoint, _request_log):
        report, _output, _digest = _run(tmp_path, document, endpoint)
    assert report["scores"]["scored_tokens"] == 177
    assert report["scores"]["correct_tokens_lower"] == 173
    assert report["scores"]["correct_tokens_upper"] == 175
    assert report["scores"]["ambiguous_correct_tokens"] == 2
    assert report["acceptance"]["min_correct_tokens"] == 174
    assert report["gate"]["weighted_loss_passed"]
    assert report["gate"]["complete_coverage"]
    assert not report["gate"]["passed"]


def test_weighted_loss_gate_rejects_complete_high_loss_response(tmp_path):
    document = _inputs(counts=(3,))
    with _http_fixture(tmp_path, document, ("high_loss",)) as (endpoint, _request_log):
        report, _output, _digest = _run(tmp_path, document, endpoint)
    assert report["scores"]["correct_tokens_lower"] == 3
    assert report["scores"]["weighted_loss"] == pytest.approx(0.08)
    assert report["gate"]["complete_coverage"] and report["gate"]["correct_tokens_passed"]
    assert not report["gate"]["weighted_loss_passed"]
    assert not report["gate"]["passed"]


def test_nll_total_overflow_preserves_finite_weighted_loss_and_final_audit(tmp_path):
    document = _inputs(counts=(1, 1), correct=(1, 1))
    with _http_fixture(tmp_path, document, ("huge_loss", "huge_loss")) as (endpoint, _request_log):
        report, output, _digest = _run(tmp_path, document, endpoint)
    assert report["scores"]["nll_sum"] is None
    assert report["scores"]["nll_sum_overflowed"]
    assert report["scores"]["weighted_loss"] == 1e308
    assert report["scores"]["scored_tokens"] == 2
    assert report["requests"]["completed"] == 2
    assert not report["gate"]["passed"]
    assert json.loads((output / "aggregate.json").read_text()) == report


@pytest.mark.parametrize("mode", ["missing_top1", "rank_conflict"])
def test_unresolved_top1_keeps_nll_and_prevents_gate(tmp_path, mode):
    document = _inputs(counts=(3,), minimum=0)
    with _http_fixture(tmp_path, document, (mode,)) as (endpoint, _request_log):
        report, _output, _digest = _run(tmp_path, document, endpoint)
    assert report["scores"]["scored_tokens"] == 3
    assert report["scores"]["weighted_loss"] == pytest.approx(0.04)
    assert report["scores"]["unknown_correct_tokens"] == 1
    assert report["requests"]["error_counts"] == {"unresolved_top1": 1}
    assert not report["gate"]["passed"]


def test_no_content_length_body_is_bounded(tmp_path, monkeypatch):
    document = _inputs(counts=(3,))
    monkeypatch.setattr(client, "MAX_RESPONSE_BYTES", 128)
    with _http_fixture(tmp_path, document, ("no_content_length",)) as (endpoint, _request_log):
        report, output, _digest = _run(tmp_path, document, endpoint)
    assert report["requests"]["error_counts"] == {"response_byte_limit": 1}
    assert (output / "response-0000.bin").stat().st_size == 129
    assert not report["gate"]["passed"]


@pytest.mark.parametrize("mode,reason", [
    ("nonfinite_json", "invalid_response_json"),
    ("huge_token_key", "invalid_prompt_logprob"),
])
def test_malformed_numbers_remain_bounded_and_continue_remaining_rows(tmp_path, mode, reason):
    document = _inputs(counts=(3, 4), correct=(3, 4), minimum=0)
    with _http_fixture(tmp_path, document, (mode, "normal")) as (endpoint, request_log):
        report, _output, _digest = _run(tmp_path, document, endpoint)
        assert len(request_log.read_text().splitlines()) == 2
    assert report["requests"]["status_counts"] == {"protocol_error": 1, "completed": 1}
    assert report["requests"]["error_counts"] == {reason: 1}
    assert report["cost"]["requested_extra_completion_tokens"] == 2
    assert not report["gate"]["passed"]


@pytest.mark.parametrize("change,reason", [
    ("schema", "invalid_input_schema"),
    ("model", "unsupported_model_id"),
    ("revision", "invalid_model_revision"),
    ("protocol_sha", "invalid_protocol_sha256"),
    ("source_sha", "invalid_source_row_sha256"),
    ("duplicate_row", "invalid_or_duplicate_row_index"),
    ("bool_token", "invalid_input_ids"),
    ("negative_token", "invalid_input_ids"),
    ("bool_label", "invalid_labels"),
    ("label_length", "invalid_labels"),
    ("target_zero", "target_position_zero"),
    ("mask_hole", "invalid_causal_target_suffix"),
    ("label_mismatch", "invalid_causal_target_suffix"),
    ("no_targets", "invalid_causal_target_suffix"),
    ("correct_count", "reference_count_mismatch"),
    ("target_count", "reference_count_mismatch"),
    ("weighted_loss", "reference_weighted_loss_mismatch"),
    ("nonfinite_loss", "invalid_json"),
    ("threshold", "invalid_acceptance_thresholds"),
])
def test_owning_input_boundary_rejects_bad_frozen_data(tmp_path, change, reason):
    document = _inputs(counts=(3,))
    row = document["rows"][0]
    if change == "schema":
        document["schema_version"] = "different"
    elif change == "model":
        document["model_id"] = "different"
    elif change == "revision":
        document["model_revision"] = "not-a-revision"
    elif change == "protocol_sha":
        document["protocol_file_sha256"] = "invalid"
    elif change == "source_sha":
        row["source_row_sha256"] = "invalid"
    elif change == "duplicate_row":
        document["rows"].append(row.copy())
    elif change == "bool_token":
        row["input_ids"][0] = True
    elif change == "negative_token":
        row["input_ids"][0] = -1
    elif change == "bool_label":
        row["labels"][2] = True
    elif change == "label_length":
        row["labels"].pop()
    elif change == "target_zero":
        row["labels"][0] = row["input_ids"][0]
    elif change == "mask_hole":
        row["labels"][3] = -100
    elif change == "label_mismatch":
        row["labels"][2] += 1
    elif change == "no_targets":
        row["labels"] = [-100] * len(row["labels"])
    elif change == "correct_count":
        document["reference"]["correct_tokens"] -= 1
    elif change == "target_count":
        document["reference"]["supervised_tokens"] -= 1
    elif change == "weighted_loss":
        document["reference"]["weighted_loss"] = 0.1
    elif change == "nonfinite_loss":
        row["reference_loss"] = float("nan")
    elif change == "threshold":
        document["acceptance"]["min_correct_tokens"] = True
    inputs, digest = _write_inputs(tmp_path, document)
    with pytest.raises(ValueError, match=f"^{reason}$"):
        client.run_validation(
            inputs_path=inputs, inputs_sha256=digest, endpoint="http://127.0.0.1:1/v1/completions",
            output_path=tmp_path / "output",
        )
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("endpoint", [
    "http://example.com:19002/v1/completions",
    "http://192.168.1.2:19002/v1/completions",
    "https://127.0.0.1:19002/v1/completions",
    "http://user@127.0.0.1:19002/v1/completions",
    "http://127.0.0.1:19002/v1/chat/completions",
    "http://127.0.0.1:19002/v1/completions?x=1",
    "http://127.0.0.1:19002/v1/completions#x",
    "http://127.0.0.1:0/v1/completions",
    "http://127.0.0.1:65536/v1/completions",
])
def test_only_fixed_loopback_completion_route_is_supported(tmp_path, endpoint):
    inputs, digest = _write_inputs(tmp_path, _inputs(counts=(3,)))
    with pytest.raises(ValueError, match="^invalid_loopback_endpoint$"):
        client.run_validation(inputs_path=inputs, inputs_sha256=digest, endpoint=endpoint,
                              output_path=tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_hash_mismatch_and_existing_output_make_zero_requests(tmp_path):
    document = _inputs(counts=(3,))
    inputs, digest = _write_inputs(tmp_path, document)
    output = tmp_path / "output"
    with _http_fixture(tmp_path, document) as (endpoint, request_log):
        with pytest.raises(ValueError, match="^inputs_sha256_mismatch$"):
            client.run_validation(inputs_path=inputs, inputs_sha256="0" * 64,
                                  endpoint=endpoint, output_path=output)
        output.mkdir()
        with pytest.raises(FileExistsError):
            client.run_validation(inputs_path=inputs, inputs_sha256=digest,
                                  endpoint=endpoint, output_path=output)
        assert not request_log.exists()


def test_each_event_is_fsynced_and_audit_failure_stops_before_http(tmp_path, monkeypatch):
    document = _inputs(counts=(3,))
    fsynced_events = []
    original = os.fsync

    def observe(descriptor):
        original(descriptor)
        path = Path(os.readlink(f"/proc/self/fd/{descriptor}"))
        if path.name == "events.jsonl":
            fsynced_events.append(json.loads(path.read_text().splitlines()[-1])["event"])

    with _http_fixture(tmp_path, document) as (endpoint, _request_log):
        monkeypatch.setattr(client.os, "fsync", observe)
        _report, output, _digest = _run(tmp_path, document, endpoint)
    assert fsynced_events == [event["event"] for event in _events(output)]
    assert fsynced_events == ["http_start", "http_return", "row_result", "aggregate"]
    monkeypatch.setattr(client.os, "fsync", original)
    second = tmp_path / "second"
    second.mkdir()
    inputs, digest = _write_inputs(second, document)

    def fail_start(descriptor):
        path = Path(os.readlink(f"/proc/self/fd/{descriptor}"))
        if path.name == "events.jsonl":
            raise OSError("fixture fsync failure")
        original(descriptor)

    with _http_fixture(second, document) as (endpoint, request_log):
        monkeypatch.setattr(client.os, "fsync", fail_start)
        with pytest.raises(OSError, match="fixture fsync failure"):
            client.run_validation(inputs_path=inputs, inputs_sha256=digest,
                                  endpoint=endpoint, output_path=second / "output")
        assert not request_log.exists()


@pytest.mark.parametrize("mode,exit_code", [("normal", 0), ("id_mismatch", 1)])
def test_standalone_stdlib_cli_prints_only_aggregate(tmp_path, mode, exit_code):
    document = _inputs(counts=(3,))
    inputs, digest = _write_inputs(tmp_path, document)
    output = tmp_path / "output"
    with _http_fixture(tmp_path, document, (mode,)) as (endpoint, _request_log):
        result = subprocess.run([
            sys.executable, "-S", str(Path(client.__file__).resolve()), "run",
            "--inputs", str(inputs), "--inputs-sha256", digest, "--endpoint", endpoint,
            "--output", str(output), "--timeout-seconds", "2",
        ], capture_output=True, text=True, check=False, timeout=10)
    assert result.returncode == exit_code
    assert result.stderr == ""
    assert len(result.stdout.splitlines()) == 1
    assert PRIVATE_TEXT not in result.stdout
    assert "input_ids" not in result.stdout and "labels" not in result.stdout
    report = json.loads(result.stdout)
    assert report == json.loads((output / "aggregate.json").read_text())
    assert report["gate"]["passed"] == (exit_code == 0)


def test_module_cli_invalid_input_is_sanitized_and_exits_two(tmp_path):
    inputs, digest = _write_inputs(tmp_path, _inputs(counts=(3,)))
    result = subprocess.run([
        sys.executable, "-S", "-m", "scripts.validate_vllm_targets", "run",
        "--inputs", str(inputs), "--inputs-sha256", "0" * 64,
        "--endpoint", "http://127.0.0.1:1/v1/completions",
        "--output", str(tmp_path / "output"),
    ], cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
        check=False, timeout=10)
    assert digest != "0" * 64
    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr == "vLLM target validation input or private output failed\n"


def test_reference_weighted_loss_uses_supervised_token_weights(tmp_path):
    document = _inputs(counts=(2, 5), correct=(2, 5))
    document["rows"][0]["reference_loss"] = 0.02
    document["rows"][1]["reference_loss"] = 0.08
    document["reference"]["weighted_loss"] = math.fsum([2 * 0.02, 5 * 0.08]) / 7
    inputs, digest = _write_inputs(tmp_path, document)
    assert client.load_inputs(inputs, digest)["reference"] == document["reference"]
