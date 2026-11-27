"""Frozen, train-derived recovery candidates from qualified public JSON evidence."""

from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .diagnostics import action_key, error_kind
from .protocol import fingerprint

_SOURCE_ROLE = "train_actor"
_SCHEMA_VERSION = 1
_MAX_PROJECTIONS = 128
_MAX_PAIRS = 64
_MAX_PROJECTION_BYTES = 65536
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", re.ASCII)
_REQUEST_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", re.ASCII)
_TOOL_NAME = re.compile(r"[a-z][a-z0-9_]{0,127}", re.ASCII)
_PUBLIC_COMPLETION = "supervisor__complete_task"
_SHA256 = re.compile(r"[0-9a-f]{64}", re.ASCII)
_PRIVATE_FIELDS = frozenset({
    "task", "task_id", "instruction", "instructions", "task_instruction",
    "task_instructions", "goal", "goals", "task_goal", "solution", "solutions",
    "answer", "answers", "gold", "assertion", "assertions", "evaluation",
    "evaluator", "verifier", "scorer", "score", "test", "tests", "test_feedback",
    "expected_output", "expected_answer", "expected_result", "episode", "raw_episode",
    "raw_response", "metadata", "supervisor", "scenario_id", "split", "source_role",
    "success", "task_success", "expected_success", "seed", "seeds", "feedback", "eval",
    "verification", "validation", "private",
})
_PRIVATE_PREFIXES = (
    "evaluation_", "evaluator_", "verifier_", "scorer_", "test_", "gold_",
    "task_instruction", "task_goal", "task_solution", "solution_", "instruction_", "goal_",
    "assertion_", "assertions_",
)
_READ_ONLY_OPERATIONS = frozenset({
    "ticket_get", "ticket_readback", "business_query", "document_search",
    "api_docs__show_app_descriptions", "api_docs__show_api_descriptions", "api_docs__show_api_doc",
})
_RULES = {
    "version_conflict": (
        "Re-read the affected ticket with ticket_get. Use its returned version as "
        "expected_version for one ticket_update with the same ticket_id and intended "
        "patch. After an uncommitted version_conflict, the same request_id can continue "
        "the request. If an ID is already bound to a different payload, use a new request_id. "
        "A valid request_id "
        "has 1 to 64 ASCII letters, digits, underscores, dots or hyphens and starts with "
        "a letter or digit."
    ),
    "temporary_failure": (
        "Retry the identical public operation once with its complete request payload, "
        "including the same request_id when present."
    ),
}


def _json(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":"))


def _object(value, keys, label):
    if type(value) is not dict or set(value) != set(keys):
        raise ValueError(f"invalid {label} fields")
    return value


def _identifier(value, label):
    if type(value) is not str or not _IDENTIFIER.fullmatch(value):
        raise ValueError(f"invalid {label}")
    return value


def _hash(value):
    if type(value) is not str or not _SHA256.fullmatch(value):
        raise ValueError("invalid evidence SHA-256")
    return value


def _private_field(key):
    normalized = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", key).casefold().replace("-", "_").strip("_")
    return normalized in _PRIVATE_FIELDS or normalized.startswith(_PRIVATE_PREFIXES)


def _check_public_json(value, depth=0):
    if depth > 32:
        raise ValueError("public JSON nesting exceeds the limit")
    kind = type(value)
    if kind is dict:
        for key, child in value.items():
            if type(key) is not str or _private_field(key):
                raise ValueError("public JSON contains a reserved field")
            _check_public_json(key, depth + 1)
            _check_public_json(child, depth + 1)
    elif kind is list:
        for child in value:
            _check_public_json(child, depth + 1)
    elif kind is str:
        try:
            value.encode("utf-8")
        except UnicodeError:
            raise ValueError("public JSON must be UTF-8") from None
    elif kind is float:
        if not math.isfinite(value):
            raise ValueError("public JSON numbers must be finite")
    elif value is not None and kind not in (int, bool):
        raise ValueError("only public JSON values are accepted")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError("JSON numbers must be finite")


def _decode(value):
    if type(value) is str:
        try:
            return json.loads(value, object_pairs_hook=_unique_object,
                              parse_constant=_reject_constant)
        except (RecursionError, UnicodeError):
            raise ValueError("invalid JSON") from None
    return value


def _public_action(value):
    value = _decode(value)
    _check_public_json(value)
    _object(value, {"name", "arguments"}, "public action")
    name = value["name"]
    if (type(name) is not str or not _TOOL_NAME.fullmatch(name)
            or (name != _PUBLIC_COMPLETION and any(
                _private_field(part) or part == "admin" for part in name.split("__")
            ))
            or type(value["arguments"]) is not dict):
        raise ValueError("invalid public action")
    return value


def _document_search_validation_result(result):
    """Validate public relevance scores and preserve other reserved-field checks."""
    _object(result, {
        "hits", "context", "token_count", "character_count", "token_counter_id", "index_sha256",
    }, "public document_search result")
    if (type(result["hits"]) is not list
            or any(type(result[key]) is not str for key in (
                "context", "token_counter_id", "index_sha256",
            ))
            or not result["token_counter_id"].strip()
            or any(type(result[key]) is not int or result[key] < 0 for key in (
                "token_count", "character_count",
            ))):
        raise ValueError("invalid public document_search result")
    _hash(result["index_sha256"])
    hits = []
    for hit in result["hits"]:
        _object(hit, {"doc_id", "source", "version", "quote", "score"},
                "public document_search hit")
        if (any(type(hit[key]) is not str for key in ("doc_id", "source", "version", "quote"))
                or type(hit["score"]) not in (int, float)):
            raise ValueError("invalid public document_search hit")
        _check_public_json(hit["score"])
        hits.append({key: child for key, child in hit.items() if key != "score"})
    return {**result, "hits": hits}


def _public_observation(value, *, operation=None):
    value = _decode(value)
    checked = value
    if operation == "document_search" and type(value) is dict and value.get("ok") is True:
        result = value.get("result")
        hits = result.get("hits") if type(result) is dict else None
        if type(hits) is list and any(type(hit) is dict and "score" in hit for hit in hits):
            checked = {**value, "result": _document_search_validation_result(result)}
    _check_public_json(checked)
    if type(value) is not dict or type(value.get("ok")) is not bool:
        raise ValueError("invalid public observation")
    body = "result" if value["ok"] else "error"
    if set(value) - {"ok", body, "status_code"} or body not in value:
        raise ValueError("invalid public observation fields")
    if type(value[body]) is not dict:
        raise ValueError("invalid public observation body")
    if "status_code" in value and type(value["status_code"]) is not int:
        raise ValueError("invalid public status code")
    if not value["ok"]:
        error = value["error"]
        if (set(error) - {"code", "message", "retryable", "details"}
                or type(error.get("code")) is not str
                or ("message" in error and type(error["message"]) is not str)
                or ("retryable" in error and type(error["retryable"]) is not bool)
                or ("details" in error and type(error["details"]) is not dict)):
            raise ValueError("invalid public error")
    return value


@dataclass(frozen=True)
class RecoveryEvidence:
    """Content-free references to exact producer-retained public pairs and replay."""

    scenario_id: str
    source_role: str
    operation: str
    projection_sha256: str
    replay_receipt_id: str
    replayed_steps: int
    fresh_environment: bool
    observations_equal: bool
    success: bool
    pair_indices: tuple[int, ...]
    pair_sha256s: tuple[str, ...]

    def __post_init__(self):
        _identifier(self.scenario_id, "train scenario ID")
        _identifier(self.replay_receipt_id, "replay receipt ID")
        _hash(self.projection_sha256)
        if self.source_role != _SOURCE_ROLE:
            raise ValueError("evidence requires train_actor source role")
        _public_action({"name": self.operation, "arguments": {}})
        if any(type(value) is not bool or not value for value in (
            self.fresh_environment, self.observations_equal, self.success,
        )):
            raise ValueError("evidence requires qualified fresh replay")
        if type(self.replayed_steps) is not int or not 1 <= self.replayed_steps < _MAX_PAIRS:
            raise ValueError("invalid replayed_steps")
        if (type(self.pair_indices) is not tuple or type(self.pair_sha256s) is not tuple
                or len(self.pair_indices) not in (2, 3)
                or len(self.pair_indices) != len(self.pair_sha256s)
                or any(type(index) is not int or not 0 <= index < _MAX_PAIRS
                       for index in self.pair_indices)
                or tuple(sorted(set(self.pair_indices))) != self.pair_indices
                or self.pair_indices[0] != self.replayed_steps - 1):
            raise ValueError("invalid exact evidence references")
        for value in self.pair_sha256s:
            _hash(value)


@dataclass(frozen=True)
class RecoveryCandidate:
    trigger: str
    evidence: tuple[RecoveryEvidence, ...]
    candidate_id: str = field(init=False)

    def __post_init__(self):
        if type(self.trigger) is not str or self.trigger not in _RULES:
            raise ValueError("unsupported candidate trigger")
        if (type(self.evidence) is not tuple or not self.evidence
                or len(self.evidence) > _MAX_PROJECTIONS
                or any(not isinstance(item, RecoveryEvidence) for item in self.evidence)):
            raise ValueError("candidate requires exact train evidence")
        expected_pairs = 3 if self.trigger == "version_conflict" else 2
        if any(len(item.pair_indices) != expected_pairs or (
            self.trigger == "version_conflict" and item.operation != "ticket_update"
        ) for item in self.evidence):
            raise ValueError("evidence differs from candidate procedure")
        evidence = tuple(sorted(set(self.evidence), key=lambda item: (
            item.scenario_id, item.projection_sha256, item.pair_indices,
        )))
        object.__setattr__(self, "evidence", evidence)
        object.__setattr__(self, "candidate_id", fingerprint(self._body()))

    def _body(self):
        return {"trigger": self.trigger, "status": "candidate", "source_role": _SOURCE_ROLE,
                "rule": _RULES[self.trigger],
                "evidence": [asdict(item) for item in self.evidence]}

    def to_dict(self):
        return json.loads(_json({"candidate_id": self.candidate_id, **self._body()}))

    def render(self):
        item = self.evidence[0]
        citation = {
            "candidate_id": self.candidate_id, "status": "candidate",
            "source_role": _SOURCE_ROLE, "trigger": self.trigger,
            "evidence_count": len(self.evidence),
            "evidence": {"projection_sha256": item.projection_sha256,
                         "pair_indices": item.pair_indices, "pair_sha256s": item.pair_sha256s},
        }
        return _json(citation) + "\n" + _RULES[self.trigger]


@dataclass(frozen=True)
class FrozenBank:
    train_scenario_ids: tuple[str, ...]
    source_projection_sha256s: tuple[str, ...]
    candidates: tuple[RecoveryCandidate, ...]
    bank_sha256: str = field(init=False)

    def __post_init__(self):
        if any(type(value) is not tuple for value in (
            self.train_scenario_ids, self.source_projection_sha256s, self.candidates,
        )):
            raise ValueError("bank collections must be frozen tuples")
        for scenario_id in self.train_scenario_ids:
            _identifier(scenario_id, "train scenario ID")
        for value in self.source_projection_sha256s:
            _hash(value)
        if (len(set(self.train_scenario_ids)) != len(self.train_scenario_ids)
                or len(set(self.source_projection_sha256s)) != len(self.source_projection_sha256s)
                or len(self.source_projection_sha256s) > _MAX_PROJECTIONS
                or len(self.candidates) > len(_RULES)
                or any(not isinstance(item, RecoveryCandidate) for item in self.candidates)):
            raise ValueError("invalid frozen bank membership")
        if len({item.trigger for item in self.candidates}) != len(self.candidates):
            raise ValueError("duplicate bank trigger")
        receipts = {}
        for candidate in self.candidates:
            for item in candidate.evidence:
                if (item.scenario_id not in self.train_scenario_ids
                        or item.projection_sha256 not in self.source_projection_sha256s):
                    raise ValueError("evidence is outside the frozen train membership")
                prior = receipts.setdefault(item.replay_receipt_id, item.projection_sha256)
                if prior != item.projection_sha256:
                    raise ValueError("replay receipt is bound to different projections")
        object.__setattr__(self, "train_scenario_ids", tuple(sorted(self.train_scenario_ids)))
        object.__setattr__(self, "source_projection_sha256s",
                           tuple(sorted(self.source_projection_sha256s)))
        object.__setattr__(self, "candidates",
                           tuple(sorted(self.candidates, key=lambda item: item.trigger)))
        object.__setattr__(self, "bank_sha256", fingerprint(self._body()))

    def _body(self):
        return {"schema_version": _SCHEMA_VERSION,
                "train_scenario_ids": list(self.train_scenario_ids),
                "source_projection_sha256s": list(self.source_projection_sha256s),
                "candidates": [item.to_dict() for item in self.candidates]}

    def to_dict(self):
        return {"bank_sha256": self.bank_sha256, **self._body()}


def _project(value, train_ids):
    value = _object(value, {"scenario_id", "source_role", "pairs", "replay"}, "projection")
    if value["source_role"] != _SOURCE_ROLE or value["scenario_id"] not in train_ids:
        raise ValueError("projection requires frozen train_actor membership")
    _identifier(value["scenario_id"], "train scenario ID")
    replay = _object(value["replay"], {
        "receipt_id", "fresh_environment", "observations_equal", "success", "replayed_steps",
    }, "replay receipt")
    _identifier(replay["receipt_id"], "replay receipt ID")
    if any(type(replay[key]) is not bool or not replay[key] for key in (
        "fresh_environment", "observations_equal", "success",
    )):
        raise ValueError("projection requires qualified fresh replay")
    pairs = value["pairs"]
    if (type(pairs) is not list or not 2 <= len(pairs) <= _MAX_PAIRS
            or type(replay["replayed_steps"]) is not int
            or not 1 <= replay["replayed_steps"] < len(pairs)):
        raise ValueError("projection requires a replayed prefix and recovery suffix")
    normalized = []
    for pair in pairs:
        _object(pair, {"action", "observation"}, "public pair")
        action = _public_action(pair["action"])
        normalized.append({"action": action, "observation": _public_observation(
            pair["observation"], operation=action["name"],
        )})
    projection = {**value, "pairs": normalized}
    if len(_json(projection).encode("utf-8")) > _MAX_PROJECTION_BYTES:
        raise ValueError("projection exceeds the byte limit")
    return projection


def _write_arguments(action):
    if action["name"] != "ticket_update":
        return None
    arguments = action["arguments"]
    if (set(arguments) != {"ticket_id", "request_id", "expected_version", "patch"}
            or type(arguments["ticket_id"]) is not str
            or not _REQUEST_ID.fullmatch(arguments["ticket_id"])
            or type(arguments["request_id"]) is not str
            or not _REQUEST_ID.fullmatch(arguments["request_id"])
            or type(arguments["expected_version"]) is not int
            or not 1 <= arguments["expected_version"] <= 2**63 - 2
            or type(arguments["patch"]) is not dict or not arguments["patch"]):
        return None
    patch = arguments["patch"]
    if set(patch) - {"subject", "description", "status", "priority", "assignee"}:
        return None
    for key in ("subject", "description"):
        if key in patch and (
            type(patch[key]) is not str or len(patch[key]) > (200 if key == "subject" else 4000)
            or (key == "subject" and not patch[key])
        ):
            return None
    if "status" in patch and patch["status"] not in ("open", "in_progress", "resolved"):
        return None
    if "priority" in patch and patch["priority"] not in ("low", "normal", "high", "urgent"):
        return None
    assignee = patch.get("assignee")
    if assignee is not None and (type(assignee) is not str or not _REQUEST_ID.fullmatch(assignee)):
        return None
    return arguments


def _version_indices(pairs, pivot):
    failed = _write_arguments(pairs[pivot]["action"])
    if failed is None:
        return None
    read_index = None
    version = None
    for index in range(pivot + 1, len(pairs)):
        action, observation = pairs[index]["action"], pairs[index]["observation"]
        arguments = action["arguments"]
        if action["name"] == "ticket_get" and arguments == {"ticket_id": failed["ticket_id"]}:
            ticket = observation.get("result", {}).get("ticket", {})
            current = ticket.get("version") if type(ticket) is dict else None
            if (observation["ok"] and type(ticket) is dict
                    and ticket.get("ticket_id") == failed["ticket_id"]
                    and type(current) is int and 1 <= current <= 2**63 - 2):
                read_index, version = index, current
            continue
        if action["name"] != "ticket_update" or arguments.get("ticket_id") != failed["ticket_id"]:
            continue
        write = _write_arguments(action)
        committed_ids = {
            pair["action"]["arguments"].get("request_id") for pair in pairs[:index]
            if pair["action"]["name"] in {"ticket_update", "ticket_readback"}
            and pair["observation"]["ok"]
            and type(pair["action"]["arguments"].get("request_id")) is str
        }
        if (read_index is not None and write is not None
                and write["expected_version"] == version
                and version != failed["expected_version"]
                and write["request_id"] not in committed_ids
                and _json(write["patch"]) == _json(failed["patch"])
                and _write_succeeded(observation, write)):
            return pivot, read_index, index
        return None
    return None


def _write_succeeded(observation, arguments):
    result = observation.get("result", {})
    ticket = result.get("ticket", {})
    return (
        observation["ok"] and result.get("request_id") == arguments["request_id"]
        and type(ticket) is dict and ticket.get("ticket_id") == arguments["ticket_id"]
        and type(ticket.get("version")) is int
        and ticket["version"] == arguments["expected_version"] + 1
    )


def _temporary_indices(pairs, pivot):
    failed = pairs[pivot]
    if failed["observation"]["error"].get("retryable") is False:
        return None
    write = _write_arguments(failed["action"])
    if failed["action"]["name"] == "ticket_update" and write is None:
        return None
    if write is not None and any(
        pair["action"]["name"] in {"ticket_update", "ticket_readback"}
        and pair["action"]["arguments"].get("request_id") == write["request_id"]
        and pair["observation"]["ok"]
        for pair in pairs[:pivot]
    ):
        return None
    key = action_key(_json(failed["action"]))
    for index in range(pivot + 1, len(pairs)):
        pair = pairs[index]
        if pair["action"]["name"] != failed["action"]["name"]:
            if pair["action"]["name"] not in _READ_ONLY_OPERATIONS:
                return None
            continue
        if (pair["observation"]["ok"] and action_key(_json(pair["action"])) == key
                and (write is None or _write_succeeded(pair["observation"], write))):
            return pivot, index
        return None
    return None


def freeze_bank(projections: Iterable[dict], *, train_scenario_ids: Iterable[str]) -> FrozenBank:
    """Mine only supplied frozen train membership and qualified replay projections."""
    if not isinstance(train_scenario_ids, Iterable) or isinstance(train_scenario_ids, (str, bytes, dict)):
        raise ValueError("train_scenario_ids must be an ID collection")
    train_ids = tuple(train_scenario_ids)
    for scenario_id in train_ids:
        _identifier(scenario_id, "train scenario ID")
    if len(set(train_ids)) != len(train_ids):
        raise ValueError("duplicate frozen train scenario ID")
    if not isinstance(projections, Iterable) or isinstance(projections, (str, bytes, dict)):
        raise ValueError("projections must be a collection of strict actor projections")
    evidence = {trigger: [] for trigger in _RULES}
    hashes, receipts = set(), {}
    for count, value in enumerate(projections, 1):
        if count > _MAX_PROJECTIONS:
            raise ValueError("bank exceeds the projection limit")
        projection = _project(value, train_ids)
        projection_hash = fingerprint(projection)
        replay, pairs = projection["replay"], projection["pairs"]
        previous = receipts.setdefault(replay["receipt_id"], projection_hash)
        if previous != projection_hash:
            raise ValueError("replay receipt is bound to different projections")
        hashes.add(projection_hash)
        pivot = replay["replayed_steps"] - 1
        pair = pairs[pivot]
        trigger = error_kind(_json(pair["action"]), _json(pair["observation"]))
        if trigger not in _RULES:
            continue
        indices = (_version_indices(pairs, pivot) if trigger == "version_conflict"
                   else _temporary_indices(pairs, pivot))
        if indices is None:
            continue
        evidence[trigger].append(RecoveryEvidence(
            scenario_id=projection["scenario_id"], source_role=_SOURCE_ROLE,
            operation=pair["action"]["name"], projection_sha256=projection_hash,
            replay_receipt_id=replay["receipt_id"], replayed_steps=replay["replayed_steps"],
            fresh_environment=True, observations_equal=True, success=True,
            pair_indices=indices, pair_sha256s=tuple(fingerprint(pairs[index]) for index in indices),
        ))
    candidates = tuple(RecoveryCandidate(trigger, tuple(items))
                       for trigger, items in evidence.items() if items)
    return FrozenBank(train_ids, tuple(hashes), candidates)


def load_bank(value: str | dict) -> FrozenBank:
    """Load a JSON value without filesystem access and recompute its frozen identity."""
    value = _decode(value)
    _object(value, {"schema_version", "bank_sha256", "train_scenario_ids",
                    "source_projection_sha256s", "candidates"}, "bank")
    if type(value["schema_version"]) is not int or value["schema_version"] != _SCHEMA_VERSION:
        raise ValueError("unsupported recovery bank schema")
    if any(type(value[key]) is not list for key in (
        "train_scenario_ids", "source_projection_sha256s", "candidates",
    )):
        raise ValueError("invalid bank collections")
    candidates = []
    for record in value["candidates"]:
        _object(record, {"candidate_id", "trigger", "status", "source_role", "rule", "evidence"},
                "candidate")
        if type(record["evidence"]) is not list:
            raise ValueError("invalid candidate evidence")
        items = []
        for item in record["evidence"]:
            _object(item, RecoveryEvidence.__dataclass_fields__, "evidence")
            if type(item["pair_indices"]) is not list or type(item["pair_sha256s"]) is not list:
                raise ValueError("invalid exact evidence collections")
            items.append(RecoveryEvidence(**{
                **item, "pair_indices": tuple(item["pair_indices"]),
                "pair_sha256s": tuple(item["pair_sha256s"]),
            }))
        candidate = RecoveryCandidate(record["trigger"], tuple(items))
        if candidate.to_dict() != record:
            raise ValueError("candidate differs from its fixed procedure or identity")
        candidates.append(candidate)
    bank = FrozenBank(tuple(value["train_scenario_ids"]),
                      tuple(value["source_projection_sha256s"]), tuple(candidates))
    if bank.bank_sha256 != value["bank_sha256"]:
        raise ValueError("recovery bank identity mismatch")
    return bank


def _counter(count_tokens, token_counter_id):
    if count_tokens is None:
        if token_counter_id not in (None, "utf8_bytes_v1"):
            raise ValueError("default token counter uses utf8_bytes_v1")
        return lambda text: len(text.encode("utf-8")), "utf8_bytes_v1"
    if not callable(count_tokens) or type(token_counter_id) is not str or not token_counter_id.strip():
        raise ValueError("custom token counter requires a tokenizer revision ID")
    if token_counter_id == "utf8_bytes_v1":
        raise ValueError("custom token counter requires its own identity")
    return count_tokens, token_counter_id


def _count(counter, text):
    count = counter(text)
    if type(count) is not int or count < 0 or (not text and count != 0):
        raise ValueError("token counter must return nonnegative integers and zero for empty text")
    return count


def select_candidate(bank: FrozenBank, observation: str, *, max_tokens=2048, max_chars=8000,
                     count_tokens: Callable[[str], int] | None = None,
                     token_counter_id: str | None = None) -> dict:
    """Pure, at-most-one selection from the current observation with complete-text costs."""
    if not isinstance(bank, FrozenBank) or type(observation) is not str:
        raise ValueError("selection requires a frozen bank and current observation text")
    if any(type(value) is not int or value < 0 for value in (max_tokens, max_chars)):
        raise ValueError("retrieval budgets must be nonnegative integers")
    counter, _ = _counter(count_tokens, token_counter_id)
    _count(counter, "")
    query_tokens = _count(counter, observation)
    trigger = None
    try:
        response = _public_observation(observation)
        if not response["ok"] and response["error"]["code"] in _RULES:
            code = response["error"]["code"]
            if code != "temporary_failure" or response["error"].get("retryable") is not False:
                trigger = code
    except ValueError:
        pass
    text, returned_tokens, candidate_ids = None, 0, []
    candidate = next((item for item in bank.candidates if item.trigger == trigger), None)
    if candidate is not None:
        rendered = candidate.render()
        tokens = _count(counter, rendered)
        if tokens <= max_tokens and len(rendered) <= max_chars:
            text, returned_tokens, candidate_ids = rendered, tokens, [candidate.candidate_id]
    return {"text": text, "query_tokens": query_tokens, "returned_tokens": returned_tokens,
            "candidate_ids": candidate_ids, "trigger": trigger}


@dataclass(frozen=True)
class RecoveryMemory:
    """Thin synchronous benchmark adapter with measured retrieval latency."""

    bank: FrozenBank
    max_tokens: int = 2048
    max_chars: int = 8000
    count_tokens: Callable[[str], int] | None = field(default=None, repr=False, compare=False)
    token_counter_id: str | None = None

    def __post_init__(self):
        if not isinstance(self.bank, FrozenBank):
            raise ValueError("RecoveryMemory requires a frozen bank")
        if any(type(value) is not int or value < 0 for value in (self.max_tokens, self.max_chars)):
            raise ValueError("retrieval budgets must be nonnegative integers")
        counter, identity = _counter(self.count_tokens, self.token_counter_id)
        _count(counter, "")
        object.__setattr__(self, "token_counter_id", identity)

    @property
    def bank_sha256(self):
        return self.bank.bank_sha256

    @classmethod
    def from_file(cls, path: str | Path, expected_sha256: str, *, max_tokens=2048,
                  max_chars=8000, count_tokens: Callable[[str], int] | None = None,
                  token_counter_id: str | None = None):
        """Load a frozen bank and require the caller's preregistered content identity."""
        _hash(expected_sha256)
        bank = load_bank(Path(path).read_text(encoding="utf-8"))
        if bank.bank_sha256 != expected_sha256:
            raise ValueError("recovery bank differs from expected_sha256")
        return cls(bank, max_tokens, max_chars, count_tokens, token_counter_id)

    def registration(self):
        return {
            "schema_version": _SCHEMA_VERSION, "bank_sha256": self.bank_sha256,
            "token_unit": "utf8_bytes" if self.token_counter_id == "utf8_bytes_v1" else "tokens",
            "token_counter_id": self.token_counter_id,
            "bank": self.bank.to_dict(),
            "retrieval": {"algorithm": "current_public_error_exact_match_v1",
                          "max_candidates": 1, "max_tokens": self.max_tokens,
                          "max_chars": self.max_chars, "token_counter_id": self.token_counter_id,
                          "query_unit": "complete_supplied_observation",
                          "returned_unit": "complete_candidate_text"},
        }

    def retrieve(self, observation: str) -> dict:
        started = time.perf_counter()
        result = select_candidate(
            self.bank, observation, max_tokens=self.max_tokens, max_chars=self.max_chars,
            count_tokens=self.count_tokens, token_counter_id=self.token_counter_id,
        )
        return {**result, "elapsed_seconds": time.perf_counter() - started}
