"""Prepare public ticket tool observations for a bounded model prompt."""

import hashlib
import json
import re
from pathlib import Path

from .prompts import extract_code
from .protocol import fingerprint

CONTEXT_POLICY = "observation-references-v1"
CONTEXT_SCHEMA = "wll-business-context-policy-v1"
_POLICY_FIELDS = {
    "schema_version", "policy", "context_tokens", "reserved_generation_tokens", "tokenizer",
    "template",
}
_REQUIRED_TOKENIZER_FILES = {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}
_TOKENIZER_FILES = _REQUIRED_TOKENIZER_FILES | {"config.json", "vocab.json", "merges.txt"}
_TOKENIZER_CLASSES = {"Qwen2TokenizerFast", "Qwen2Tokenizer"}
CONTEXT_INSTRUCTION = (
    "\nTool observations are numbered in chronological order. The value field "
    "contains the original tool response, including its ok, result or error fields. "
    "An observation_ref repeats the exact value of the earlier numbered observation. "
    "Read that value as the current tool response before choosing the next tool call."
)
OMITTED_READ_INSTRUCTION = (
    "\nAn omitted_read is an older successful read whose result was left out. "
    "Repeat the read if you still need its data."
)
_READ_TOOLS = {"business_query", "document_search"}
_RECENT_OBSERVATIONS = 4


def _observations(messages):
    return [index for index in range(2, len(messages))
            if messages[index]["role"] == "user" and messages[index - 1]["role"] == "assistant"]


def compact_observations(messages, *, omitted_reads=()):
    """Keep actions in order and refer back to identical observation values."""
    if len(messages) < 2 or messages[0]["role"] != "system" or messages[1]["role"] != "user":
        raise ValueError("observation references require an initial system message and task")
    prepared = [dict(message) for message in messages]
    prepared[0]["content"] += CONTEXT_INSTRUCTION
    omitted = set(omitted_reads)
    if omitted:
        prepared[0]["content"] += OMITTED_READ_INSTRUCTION
    seen = {}
    references = 0
    indices = _observations(messages)
    for number, index in enumerate(indices, start=1):
        if number in omitted:
            prepared[index]["content"] = json.dumps(
                {"observation_id": number, "omitted_read": True}, separators=(",", ":"),
            )
            continue
        content = messages[index]["content"]
        try:
            value = json.loads(content)
            key = True, json.dumps(value, ensure_ascii=False, sort_keys=True,
                                   separators=(",", ":"), allow_nan=False)
        except ValueError:
            value = content
            key = False, content
        if key in seen:
            reply = {"observation_id": number, "observation_ref": seen[key]}
            references += 1
        else:
            seen[key] = number
            reply = {"observation_id": number, "value": value}
        prepared[index]["content"] = json.dumps(
            reply, ensure_ascii=False, separators=(",", ":"), allow_nan=False,
        )
    return prepared, {
        "observations": len(indices),
        "unique_observations": len(seen),
        "observation_references": references,
    }


def _older_successful_reads(messages, prepared):
    indices = _observations(messages)
    latest = {}
    eligible = []
    values = {}
    referenced = set()
    for number, index in enumerate(indices, start=1):
        reply = json.loads(prepared[index]["content"])
        reference = reply.get("observation_ref")
        if reference is None:
            values[number] = reply["value"]
            value = reply["value"]
        else:
            referenced.add(reference)
            value = values[reference]
        if type(value) is not dict or value.get("ok") is not True:
            continue
        try:
            action = json.loads(extract_code(messages[index - 1]["content"]))
        except ValueError:
            continue
        tool = action.get("name") if type(action) is dict else None
        if type(tool) is not str or tool not in _READ_TOOLS:
            continue
        latest[tool] = number
        if reference is None and number <= len(indices) - _RECENT_OBSERVATIONS:
            eligible.append((number, len(prepared[index]["content"])))
    protected = referenced | set(latest.values())
    return [number for number, _ in sorted(eligible, key=lambda item: -item[1])
            if number not in protected]


def prepare_observations(messages, count_tokens, prompt_limit):
    """Count the full prompt, then make room by omitting older successful reads."""
    prepared, receipt = compact_observations(messages)
    prompt_tokens = count_tokens(prepared)
    omitted_reads = []
    if prompt_tokens > prompt_limit:
        trial_reads = []
        for number in _older_successful_reads(messages, prepared):
            trial_reads.append(number)
            trial, trial_receipt = compact_observations(messages, omitted_reads=trial_reads)
            trial_tokens = count_tokens(trial)
            if trial_tokens < prompt_tokens:
                prepared, receipt, prompt_tokens = trial, trial_receipt, trial_tokens
                omitted_reads = sorted(trial_reads)
            if prompt_tokens <= prompt_limit:
                break
    if omitted_reads:
        receipt["omitted_read_observations"] = omitted_reads
    return prepared, receipt, prompt_tokens


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _is_sha256(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _assets_match(directory, files):
    try:
        return directory.is_dir() and all(
            hashlib.sha256((directory / name).read_bytes()).hexdigest() == sha
            for name, sha in files.items())
    except OSError:
        return False


def load_context_policy(policy_path, policy_sha256, tokenizer_path, *, context_tokens, max_tokens,
                        template, model_repo):
    """Return the frozen context policy, or None when no context input is given.

    The policy must match the caller's full context capacity, reserved output,
    serving template, and model repository, and the local tokenizer directory
    must contain the frozen asset bytes. Hashes only local files, so it needs
    no tokenizer runtime. Raises ValueError for any partial or changed input.
    """
    if policy_path is None and policy_sha256 is None and tokenizer_path is None:
        return None
    _require(policy_path is not None and _is_sha256(policy_sha256) and tokenizer_path is not None,
             "context preparation requires a frozen policy and tokenizer directory")
    try:
        policy = json.loads(Path(policy_path).read_text(encoding="utf-8"))
    except OSError as error:
        raise ValueError(f"context policy: {error}") from None
    _require(type(policy) is dict, "context policy must contain a JSON object")
    _require(fingerprint(policy) == policy_sha256, "context policy differs from its frozen SHA256")
    _require(
        set(policy) == _POLICY_FIELDS
        and policy["schema_version"] == CONTEXT_SCHEMA and policy["policy"] == CONTEXT_POLICY
        and type(policy["context_tokens"]) is int
        and type(policy["reserved_generation_tokens"]) is int
        and policy["context_tokens"] == context_tokens
        and policy["reserved_generation_tokens"] == max_tokens
        and policy["template"] == template,
        "context policy differs from the frozen context and generation envelope",
    )
    tokenizer = policy["tokenizer"]
    _require(type(tokenizer) is dict and set(tokenizer) == {"model_repo", "revision", "files_sha256"}
             and tokenizer["model_repo"] == model_repo
             and type(tokenizer["revision"]) is str and bool(tokenizer["revision"]),
             "context policy requires the serving model tokenizer")
    files = tokenizer["files_sha256"]
    _require(type(files) is dict and _REQUIRED_TOKENIZER_FILES <= set(files) <= _TOKENIZER_FILES
             and all(_is_sha256(value) for value in files.values()),
             "context policy requires frozen tokenizer assets")
    _require(_assets_match(Path(tokenizer_path), files),
             "local tokenizer assets differ from the frozen context policy")
    return policy


def context_model_options(policy, tokenizer_path):
    """Load the local tokenizer and return LocalModel options for a validated policy.

    Imports the optional tokenizer runtime only here. Counts the full rendered
    non-thinking prompt, matching the policy's serving template.
    """
    try:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path, local_files_only=True, trust_remote_code=False,
        )
    except (ImportError, OSError) as error:
        raise ValueError(f"context preparation could not load the local tokenizer: {error}") from None
    _require(tokenizer.is_fast and type(tokenizer).__name__ in _TOKENIZER_CLASSES,
             "context preparation requires the registered Qwen tokenizer")

    def count_tokens(messages):
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    return {
        "context_tokens": policy["context_tokens"],
        "context_policy": policy["policy"],
        "token_counter": count_tokens,
    }
