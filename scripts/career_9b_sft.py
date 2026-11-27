"""Registered, idle-admitted Qwen3.5-9B short QLoRA training.

Prepare runs tokenizer work in a CPU subprocess. Enqueue and wait use the
existing idle monitor. Execute requires its fresh ticket and the project lock.
The data manifest is a trusted, SHA-pinned attestation supplied by the collector.
Its schema and the public command arguments are defined in this module.
New plans freeze versioned training-only calibration coverage and token budgets.
Legacy plans retain their recipe, samples and metrics. Source-bound execution
requires the registered source snapshot.
"""

from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from scripts.inspect_training_assets import PACKAGES, file_identity, file_sha256
from wll.protocol import fingerprint
from wll.storage import atomic_json
from wll.training import encode_target

ROOT = Path(__file__).resolve().parents[1]
PROJECT_GPU_LOCK = Path("/home/hts/workflow-learning-lab/artifacts/gpu9.lock")
PLAN_SCHEMA = "wll-career-9b-sft-plan-v1"
DATA_SCHEMA = "wll-career-9b-sft-data-v1"
CHECKPOINT_SCHEMA = "wll-career-9b-sft-checkpoint-v1"
MODEL_REPO = "Qwen/Qwen3.5-9B"
ALLOCATOR = "backend:native,expandable_segments:True"
SOURCE_FILES = (
    "scripts/career_9b_sft.py",
    "scripts/inspect_training_assets.py",
    "scripts/nf4_loader.py",
    "scripts/qwen38_training.py",
    "scripts/target_logits.py",
    "scripts/gpu_idle_watch.py",
    "wll/gpu_policy.py",
    "wll/gpu_idle.py",
    "wll/storage.py",
    "wll/protocol.py",
    "wll/training.py",
    "wll/prompts.py",
    "wll/diagnostics.py",
)
ROW_FIELDS = {
    "messages", "target_role", "task_id", "scenario_id", "split", "source_model",
    "source_experience_id", "source_episode_hash", "step_index", "target_selection",
}
CONTENT_POLICY = {
    "actor_visible_only": True,
    "evaluator_feedback": False,
    "test_feedback": False,
    "task_solutions": False,
    "verifier_internals": False,
}
MAX_LENGTH_CHOICES = (2048, 4096)
LEARNING_RATE_CHOICES = (1e-4, 5e-5)
RANK_CHOICES = (16, 8)
LEGACY_CALIBRATION = {
    "samples": 3, "method": "teacher_forced_target_argmax",
    "loss_atol": 1e-6, "loss_rtol": 1e-5,
    "require_identical_predictions": True,
    "reload": "fresh_nf4_base_and_native_peft_adapter",
}
RECIPE = {
    "quantization": "NF4_double",
    "compute_dtype": "bfloat16",
    "adapter_dtype": "float32",
    "rank": 16,
    "alpha": 32,
    "dropout": 0,
    "attention_implementation": "sdpa",
    "gradient_checkpointing": "non_reentrant",
    "enable_thinking": False,
    "max_length": 2048,
    "microbatch_size": 1,
    "gradient_accumulation": 8,
    "optimizer": "AdamW",
    "learning_rate": 1e-4,
    "betas": [0.9, 0.999],
    "eps": 1e-8,
    "weight_decay": 0,
    "foreach": False,
    "allow_tf32": False,
    "warmup_ratio": 0.03,
    "scheduler": "cosine",
    "max_grad_norm": 1.0,
    "seed": 17,
    "allocator": ALLOCATOR,
    "allocator_limit_mib": 20480,
    "loss_normalization": "summed_target_loss_over_accumulation_group_target_tokens",
    "calibration": {
        **LEGACY_CALIBRATION, "version": 2, "samples": 8,
        "selection_method": "deterministic_action_target_length_coverage",
        "max_input_tokens": 16384, "max_supervised_tokens": 512,
        "input_length_buckets": [2048, 3072],
        "target_length_buckets": [16, 32, 64],
    },
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _candidate_settings(learning_rate, rank, updates):
    require(type(learning_rate) in (int, float) and learning_rate in LEARNING_RATE_CHOICES
            and math.isfinite(learning_rate),
            "learning_rate must be a finite registered 1e-4 or 5e-5 candidate")
    require(type(rank) is int and rank in RANK_CHOICES,
            "rank must be a registered 16 or 8 single-GPU candidate")
    require(type(updates) is int and 50 <= updates <= 100,
            "50–100 frozen updates required")
    return {"learning_rate": learning_rate, "rank": rank, "alpha": 2 * rank, "updates": updates}


def _sha(value):
    return type(value) is str and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _identifier(value):
    return type(value) is str and re.fullmatch(r"[a-z0-9][a-z0-9-]{0,95}", value) is not None


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _stable_sha(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), "regular bound file required")
    before = file_identity(path)
    digest = file_sha256(path)
    require(file_identity(path) == before, "bound file changed during inspection")
    return digest


def _fsync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _new_json(path, value):
    """Publish fully written JSON atomically, with exclusive destination creation."""
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=".registration-",
            delete=False,
        ) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        _fsync_directory(path.parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@contextmanager
def _exclusive_jsonl(path):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        yield stream


def _append(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def _read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    require(bool(rows), "nonempty JSONL dataset required")
    return rows


def _scenarios(values):
    require(type(values) is list and bool(values)
            and all(type(value) is str and value and value.strip() == value for value in values)
            and len(values) == len(set(values)), "explicit unique scenario scope required")
    return set(values)


def _numeric_cost(value):
    if type(value) is dict:
        require(all(type(key) is str for key in value), "invalid source cost keys")
        for item in value.values():
            _numeric_cost(item)
    else:
        require(value is None or type(value) is bool
                or (type(value) in (int, float) and math.isfinite(value) and value >= 0),
                "source cost must contain aggregate numeric accounting")


def validate_dataset(rows, manifest, dataset_sha):
    """Validate collector attestations without opening evaluator files.

    The manifest contains dataset_sha256, rows_sha256 (protocol.fingerprint of
    parsed rows), row_count, exporter, evidence_scope, environment_kind,
    allowed_train_scenarios, excluded_dev_scenarios, excluded_test_scenarios,
    split_manifest_sha256, splits_frozen_before_collection, content_policy,
    episodes and aggregate source_cost. Each episode includes its exporter hash,
    task/scenario/model/split/seed, first-branch and verified-success attestations,
    cleanup/transport status and benchmark plan/report/backend hashes.
    """
    require(type(manifest) is dict and manifest.get("schema_version") == DATA_SCHEMA,
            "trusted data manifest schema differs")
    require(manifest.get("dataset_sha256") == dataset_sha
            and manifest.get("rows_sha256") == fingerprint(rows)
            and type(manifest.get("row_count")) is int
            and manifest["row_count"] == len(rows), "dataset manifest and rows SHA differ")
    require(manifest.get("exporter") == "wll.training.export_first_attempt_examples"
            and manifest.get("evidence_scope") == "real_model"
            and manifest.get("environment_kind") == "ticket_benchmark",
            "verified real-model ticket benchmark export required")
    require(manifest.get("content_policy") == CONTENT_POLICY,
            "actor-visible content and feedback exclusion attestations required")
    require(manifest.get("splits_frozen_before_collection") is True
            and _sha(manifest.get("split_manifest_sha256")),
            "scenario split must be frozen before collection")
    train = _scenarios(manifest.get("allowed_train_scenarios"))
    dev = _scenarios(manifest.get("excluded_dev_scenarios"))
    test = _scenarios(manifest.get("excluded_test_scenarios"))
    require(train.isdisjoint(dev | test) and dev.isdisjoint(test),
            "train/dev/test scenario scopes overlap")
    require(type(manifest.get("source_cost")) is dict and bool(manifest["source_cost"]),
            "source generation, verification and failure cost accounting required")
    _numeric_cost(manifest["source_cost"])
    provenance = manifest.get("episodes")
    require(type(provenance) is list and bool(provenance), "episode provenance required")
    episodes = {}
    for episode in provenance:
        require(type(episode) is dict and _sha(episode.get("source_episode_hash")),
                "valid source episode hash required")
        digest = episode["source_episode_hash"]
        require(digest not in episodes, "duplicate episode provenance")
        require(episode.get("split") == "train" and episode.get("scenario_id") in train
                and episode.get("branch") == "first" and episode.get("replayed_steps") == 0
                and type(episode.get("replayed_steps")) is int
                and episode.get("success") is True and episode.get("verified") is True
                and episode.get("status") == "complete" and episode.get("cleanup_verified") is True
                and type(episode.get("transport_failures")) is int
                and episode["transport_failures"] == 0,
                "only verified successful train first attempts with complete transport may train")
        require(type(episode.get("seed")) is int and 0 <= episode["seed"] < 2**31
                and all(_sha(episode.get(key)) for key in (
                    "benchmark_plan_sha256", "benchmark_report_sha256", "backend_sha256")),
                "frozen real-model benchmark provenance required")
        episodes[digest] = episode
    seen = set()
    for row in rows:
        require(type(row) is dict and set(row) == ROW_FIELDS, "exported row fields differ")
        require(row["split"] == "train" and row["scenario_id"] in train
                and row["scenario_id"] not in dev | test
                and row["target_role"] == "assistant" and row["source_experience_id"] is None
                and row["target_selection"] == "exclude_observed_errors_v2",
                "train-only first-attempt action selection required")
        require(type(row["task_id"]) is str
                and row["task_id"].rsplit("_", 1)[0] == row["scenario_id"]
                and type(row["source_model"]) is str and bool(row["source_model"].strip()),
                "row task/scenario/model identity differs")
        episode = episodes.get(row["source_episode_hash"])
        require(episode is not None and all(
            row[key] == episode.get(key) for key in ("task_id", "scenario_id", "source_model", "split")),
            "row lacks matching trusted episode provenance")
        index = row["step_index"]
        require(type(index) is int and index >= 0, "invalid action index")
        key = (row["source_episode_hash"], index)
        require(key not in seen, "duplicate exported action")
        seen.add(key)
        messages = row["messages"]
        require(type(messages) is list and len(messages) == 3 + 2 * index
                and all(type(message) is dict and set(message) == {"role", "content"}
                        and type(message["content"]) is str for message in messages),
                "only complete actor-visible message history may enter targets")
        roles = ["system", "user"] + [
            "assistant" if position % 2 == 0 else "user"
            for position in range(2 * index + 1)
        ]
        require([message["role"] for message in messages] == roles
                and bool(messages[-1]["content"].strip()), "final assistant action required")
    return {"rows_sha256": fingerprint(rows), "row_count": len(rows),
            "source_episode_count": len({row["source_episode_hash"] for row in rows}),
            "source_cost": manifest["source_cost"]}


def validate_encoded(row, max_length):
    require(type(row) is dict and set(row) == {"input_ids", "attention_mask", "labels"},
            "complete encoded causal context required")
    ids, mask, labels = row["input_ids"], row["attention_mask"], row["labels"]
    require(all(type(value) is list for value in (ids, mask, labels))
            and 2 <= len(ids) <= max_length and len(ids) == len(mask) == len(labels),
            "invalid encoded sample length")
    require(all(type(token) is int and token >= 0 for token in ids)
            and all(type(token) is int and token == 1 for token in mask)
            and all(type(token) is int for token in labels) and labels[0] == -100,
            "invalid token ids or unmasked history")
    positions = [index for index, label in enumerate(labels) if label != -100]
    require(bool(positions) and positions == list(range(positions[0], len(ids)))
            and all(labels[index] == ids[index] for index in positions),
            "non-thinking final-target mask differs")
    return len(positions)


def encode_rows(rows, tokenizer, max_length):
    """Audit every complete row and skip only measured overlength samples."""
    encoded, accounting, first_prompts = [], [], {}
    for index, source in enumerate(rows):
        episode = source["source_episode_hash"]
        if episode not in first_prompts:
            first_tokens = tokenizer.apply_chat_template(
                source["messages"][:2], tokenize=True, add_generation_prompt=True,
                return_dict=False, enable_thinking=False,
            )
            first_prompts[episode] = len(first_tokens)
        row = encode_target(tokenizer, source["messages"], sys.maxsize, enable_thinking=False)
        supervised = validate_encoded(row, sys.maxsize)
        prefix_length = len(row["input_ids"]) - supervised
        served_text = tokenizer.apply_chat_template(
            source["messages"][:-1], tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
        served_ids = tokenizer(served_text, add_special_tokens=False)["input_ids"]
        require(served_ids == row["input_ids"][:prefix_length],
                "training and non-thinking serving prefix tokens differ")
        skipped = len(row["input_ids"]) > max_length
        accounting.append({
            "source_row_index": index, "source_row_sha256": fingerprint(source),
            "input_tokens": len(row["input_ids"]), "supervised_tokens": supervised,
            "prompt_tokens": prefix_length, "first_prompt_tokens": first_prompts[episode],
            "skipped": skipped, "reason": "overlength" if skipped else None,
        })
        if not skipped:
            encoded.append(row)
    kept = [row for row in accounting if not row["skipped"]]
    skipped = [row for row in accounting if row["skipped"]]
    return encoded, {
        "max_length": max_length,
        "raw_rows": len(rows), "encoded_rows": len(kept), "skipped_overlength_rows": len(skipped),
        "audited_input_tokens": sum(row["input_tokens"] for row in accounting),
        "audited_supervised_tokens": sum(row["supervised_tokens"] for row in accounting),
        "kept_input_tokens": sum(row["input_tokens"] for row in kept),
        "kept_supervised_tokens": sum(row["supervised_tokens"] for row in kept),
        "skipped_input_tokens": sum(row["input_tokens"] for row in skipped),
        "skipped_supervised_tokens": sum(row["supervised_tokens"] for row in skipped),
        "minimum_first_prompt_tokens": min(first_prompts.values()),
        "maximum_first_prompt_tokens": max(first_prompts.values()),
        "first_prompt_at_or_over_limit_episodes": sum(
            tokens >= max_length for tokens in first_prompts.values()
        ),
        "nonthinking_serving_prefix_equal": True, "rows": accounting,
    }


def _length_bucket(tokens, boundaries):
    lower = 1
    for upper in boundaries:
        if tokens <= upper:
            return f"{lower}-{upper}"
        lower = upper + 1
    return f"{lower}+"


def select_calibration(rows, encoded, audit, settings):
    """Select complete training histories by marginal action, target and length coverage.

    Exact supervised token tuples distinguish targets, including template endings.
    New action names take priority, followed by new targets and uncovered length
    buckets. Ties use lower input cost, target cost and encoded row index.
    Both token budgets apply to one pass; repeated validation is accounted separately.
    """
    require(all(row["split"] == "train" for row in rows),
            "calibration requires train-only source rows")
    require([entry["source_row_index"] for entry in audit["rows"]] == list(range(len(rows))),
            "calibration source row mapping differs")
    kept = [entry for entry in audit["rows"] if not entry["skipped"]]
    require(len(kept) == len(encoded), "calibration retained row coverage differs")
    candidates = []
    for index, (row, entry) in enumerate(zip(encoded, kept, strict=True)):
        source = rows[entry["source_row_index"]]
        target = tuple(label for label in row["labels"][1:] if label != -100)
        require(entry["source_row_sha256"] == fingerprint(source)
                and entry["input_tokens"] == len(row["input_ids"])
                and entry["supervised_tokens"] == len(target),
                "calibration source identity or token counts differ")
        try:
            action = json.loads(source["messages"][-1]["content"])
        except json.JSONDecodeError:
            action = None
        name = action.get("name") if type(action) is dict else None
        if type(name) is not str or not name.strip():
            name = None
        sample = {
            "row_index": index, "source_row_index": entry["source_row_index"],
            "source_row_sha256": entry["source_row_sha256"], "action_name": name,
            "input_tokens": len(row["input_ids"]), "supervised_tokens": len(target),
            "input_length_bucket": _length_bucket(
                len(row["input_ids"]), settings["input_length_buckets"],
            ),
            "target_length_bucket": _length_bucket(len(target), settings["target_length_buckets"]),
        }
        candidates.append((sample, target))

    def coverage(items):
        samples = [sample for sample, _ in items]
        return {
            "sample_count": len(samples),
            "action_names": sorted({sample["action_name"] for sample in samples
                                    if sample["action_name"] is not None}),
            "distinct_targets": len({target for _, target in items}),
            "input_length_buckets": sorted({sample["input_length_bucket"] for sample in samples}),
            "target_length_buckets": sorted({sample["target_length_bucket"] for sample in samples}),
            "input_tokens": sum(sample["input_tokens"] for sample in samples),
            "supervised_tokens": sum(sample["supervised_tokens"] for sample in samples),
        }

    selected = []
    remaining = list(candidates)
    while len(selected) < settings["samples"]:
        measured = coverage(selected)
        targets = {target for _, target in selected}
        feasible = [
            candidate for candidate in remaining
            if measured["input_tokens"] + candidate[0]["input_tokens"] <= settings["max_input_tokens"]
            and measured["supervised_tokens"] + candidate[0]["supervised_tokens"]
            <= settings["max_supervised_tokens"]
        ]
        if not feasible:
            break

        def priority(candidate, measured=measured, targets=targets):
            sample, target = candidate
            new_action = (sample["action_name"] is not None
                          and sample["action_name"] not in measured["action_names"])
            new_target = target not in targets
            new_lengths = (
                int(sample["input_length_bucket"] not in measured["input_length_buckets"])
                + int(sample["target_length_bucket"] not in measured["target_length_buckets"])
            )
            return (new_action, new_target, new_lengths, -sample["input_tokens"],
                    -sample["supervised_tokens"], -sample["row_index"])

        chosen = max(feasible, key=priority)
        if priority(chosen)[:3] == (False, False, 0):
            break
        selected.append(chosen)
        remaining.remove(chosen)
    require(bool(selected), "no calibration training row fits the frozen token budgets")
    return {
        "samples": [sample for sample, _ in selected],
        "available_coverage": coverage(candidates), "selected_coverage": coverage(selected),
    }


def make_schedule(row_count, updates, accumulation=8, seed=17):
    require(type(row_count) is int and row_count > 0
            and type(updates) is int and updates > 0
            and type(accumulation) is int and accumulation > 0, "positive update schedule required")
    groups, epoch = [], 0
    while len(groups) < updates:
        order = list(range(row_count))
        random.Random(seed + epoch).shuffle(order)
        for offset in range(0, row_count, accumulation):
            groups.append({"epoch": epoch, "offset": offset,
                           "rows": order[offset:offset + accumulation]})
            if len(groups) == updates:
                break
        epoch += 1
    return groups


def normalized_target_loss(loss_sum, group_supervised_tokens):
    require(type(group_supervised_tokens) is int and group_supervised_tokens > 0,
            "actual accumulation-group supervised token count required")
    return loss_sum / group_supervised_tokens


def cursor_for(plan, next_update):
    require(type(next_update) is int and 0 <= next_update <= plan["recipe"]["updates"],
            "checkpoint update cursor exceeds frozen schedule")
    groups = plan["schedule"][:next_update]
    indices = [index for group in groups for index in group["rows"]]
    lengths = plan["encoded_lengths"]
    next_group = plan["schedule"][next_update] if next_update < len(plan["schedule"]) else None
    return {
        "next_update": next_update, "schedule_sha256": fingerprint(plan["schedule"]),
        "next_epoch": next_group["epoch"] if next_group else None,
        "next_offset": next_group["offset"] if next_group else None,
        "microbatches": len(indices),
        "input_tokens": sum(lengths[index]["input_tokens"] for index in indices),
        "supervised_tokens": sum(lengths[index]["supervised_tokens"] for index in indices),
    }


def software_snapshot(assets):
    """Inspect installation metadata and entry files without importing GPU packages."""
    packages = assets["environment"]["packages"]
    require(set(packages) == set(PACKAGES), "complete CPU training software receipt required")
    installed = {}
    for name, receipt in packages.items():
        distribution = importlib.metadata.distribution(name)
        require(distribution.version == receipt["version"], "software differs from CPU preflight")
        module_path = Path(receipt["module_path"])
        require(module_path.is_absolute(), "absolute verified software path required")
        installed[name] = {
            "version": distribution.version, "module_path": str(module_path),
            "module_sha256": _stable_sha(module_path),
            "distribution_root": str(Path(distribution.locate_file("")).resolve()),
        }
    executable = Path(sys.executable).resolve(strict=True)
    return {
        "python": sys.executable, "python_realpath": str(executable),
        "python_sha256": file_sha256(executable), "python_identity": file_identity(executable),
        "python_version": sys.version, "packages": installed,
    }


def _assets(path):
    assets = _read_json(path)
    model, environment = assets.get("model", {}), assets.get("environment", {})
    require(model.get("repo") == MODEL_REPO and type(model.get("revision")) is str
            and bool(model["revision"]) and model.get("model_type") == "qwen3_5"
            and model.get("architectures") == ["Qwen3_5ForConditionalGeneration"]
            and environment.get("cuda_initialized") is False,
            "verified 9B cache and CPU-only training asset receipt required")
    directory = Path(model["model_directory"])
    require(directory.is_absolute() and directory.is_dir(), "absolute cached model directory required")
    files = model.get("files", {})
    required = {"config.json", "tokenizer.json", "tokenizer_config.json",
                "chat_template.jinja", "model.safetensors.index.json", "weight-source.json"}
    require(required <= files.keys() and any(name.endswith(".safetensors") for name in files),
            "complete verified model/tokenizer inventory required")
    for name, receipt in files.items():
        require(Path(name).name == name and _sha(receipt.get("sha256")), "invalid model asset entry")
        actual = file_identity(directory / name)
        require(not (directory / name).is_symlink()
                and actual == {key: receipt.get(key) for key in actual},
                "model cache changed after complete CPU verification")
    return assets


def _policy(path):
    require(Path(path).resolve() == ROOT / "config/gpu-policy.json",
            "the idle monitor's fixed GPU policy path is required")
    policy = _read_json(path)
    require(policy.get("hostname") == "amax" and type(policy.get("gpu_index")) is int
            and policy["gpu_index"] >= 0 and type(policy.get("gpu_uuid")) is str
            and policy["gpu_uuid"].startswith("GPU-")
            and policy.get("allowed_gpus") == {str(policy["gpu_index"]): policy["gpu_uuid"]}
            and policy.get("idle_seconds") == 180 and policy.get("poll_seconds") == 15
            and policy.get("max_poll_gap_seconds") == 35
            and policy.get("max_used_mib") == 128
            and policy.get("max_utilization_percent") == 1
            and policy.get("minimum_free_mib") == 22528,
            "frozen single-GPU 180-second idle policy and 20GiB headroom required")
    return policy


def _verify_bindings(spec):
    require(spec["source_root"] == str(ROOT) and set(spec["source_sha256"]) == set(SOURCE_FILES),
            "source registration differs")
    for name, digest in spec["source_sha256"].items():
        require(_stable_sha(ROOT / name) == digest, "registered source changed")
    for field in ("assets", "policy", "dataset", "data_manifest"):
        require(_stable_sha(spec[f"{field}_path"]) == spec[f"{field}_sha256"],
                f"registered {field} changed")
    _policy(spec["policy_path"])
    assets = _assets(spec["assets_path"])
    require(software_snapshot(assets) == spec["software"], "registered interpreter or software changed")
    rows = _read_rows(spec["dataset_path"])
    manifest = _read_json(spec["data_manifest_path"])
    validate_dataset(rows, manifest, spec["dataset_sha256"])
    return assets, rows, manifest


def _encode_subprocess(spec_path, spec_sha):
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", WLL_GPU9_SHARED="0",
                       PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
    subprocess.run(
        [sys.executable, "-B", "-m", "scripts.career_9b_sft", "_encode",
         "--spec", str(spec_path), "--spec-sha256", spec_sha],
        env=environment, cwd=ROOT, check=True,
    )


def encode_worker(spec_path, spec_sha):
    require("torch" not in sys.modules and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
            "encoding requires a separate CPU-only process")
    require(_stable_sha(spec_path) == spec_sha, "CPU encoding specification changed")
    spec = _read_json(spec_path)
    assets, rows, _ = _verify_bindings(spec)
    started = time.monotonic()
    for name, receipt in spec["software"]["packages"].items():
        module = importlib.import_module(name)
        require(str(Path(module.__file__).resolve()) == receipt["module_path"],
                "imported software path differs")
    import torch
    from transformers import AutoTokenizer

    require(not torch.cuda.is_initialized(), "CPU encoding initialized CUDA")
    tokenizer = AutoTokenizer.from_pretrained(
        assets["model"]["model_directory"], local_files_only=True, trust_remote_code=False,
    )
    encoded, audit = encode_rows(rows, tokenizer, spec["recipe"]["max_length"])
    require(not torch.cuda.is_initialized(), "CPU encoding initialized CUDA")
    audit.update(encoding_seconds=time.monotonic() - started, cuda_initialized=False)
    with _exclusive_jsonl(spec["encoded_path"]) as stream:
        for row in encoded:
            _append(stream, row)
    _new_json(spec["audit_path"], audit)


def prepare(args, *, cpu_encoder=None):
    require("torch" not in sys.modules, "registration must precede optional GPU imports")
    require(_identifier(args.run_id), "valid run ID required")
    candidate = _candidate_settings(
        getattr(args, "learning_rate", RECIPE["learning_rate"]),
        getattr(args, "rank", RECIPE["rank"]), args.updates,
    )
    require(type(args.max_length) is int and args.max_length in MAX_LENGTH_CHOICES,
            "max_length must be a frozen 2048 or 4096 context bucket")
    require(type(args.checkpoint_every) is int and 1 <= args.checkpoint_every <= args.updates
            and type(args.max_runtime_seconds) is int and 1 <= args.max_runtime_seconds <= 7200,
            "invalid checkpoint interval or idle-monitor runtime budget")
    require(_sha(args.data_manifest_sha256)
            and _stable_sha(args.data_manifest) == args.data_manifest_sha256,
            "explicit trusted data manifest SHA required")
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    prepared = output.parent / f"{args.run_id}-prepared"
    run_output = output.parent / args.run_id
    if output.exists() or prepared.exists() or run_output.exists():
        raise FileExistsError("registration or run files already exist")
    assets = _assets(args.assets)
    policy = _policy(args.policy)
    software = software_snapshot(assets)
    rows = _read_rows(args.dataset)
    dataset_sha = _stable_sha(args.dataset)
    data = validate_dataset(rows, _read_json(args.data_manifest), dataset_sha)
    recipe = {**RECIPE, **candidate, "calibration": dict(RECIPE["calibration"]),
              "max_length": args.max_length, "checkpoint_every": args.checkpoint_every}
    spec = {
        "source_root": str(ROOT),
        "source_sha256": {name: _stable_sha(ROOT / name) for name in SOURCE_FILES},
        "assets_path": str(args.assets.resolve()), "assets_sha256": _stable_sha(args.assets),
        "policy_path": str(args.policy.resolve()), "policy_sha256": _stable_sha(args.policy),
        "dataset_path": str(args.dataset.resolve()), "dataset_sha256": dataset_sha,
        "data_manifest_path": str(args.data_manifest.resolve()),
        "data_manifest_sha256": args.data_manifest_sha256,
        "software": software, "recipe": recipe,
        "encoded_path": str(prepared / "encoded.jsonl"), "audit_path": str(prepared / "audit.json"),
    }
    prepared.mkdir(mode=0o700)
    spec_path = prepared / "encoding-spec.json"
    _new_json(spec_path, spec)
    (cpu_encoder or _encode_subprocess)(spec_path, file_sha256(spec_path))
    _verify_bindings(spec)
    audit = _read_json(spec["audit_path"])
    require(audit["encoded_rows"] > 0,
            "all rows exceed the registered context length and the CPU audit is available at "
            f"{spec['audit_path']}")
    encoded = _read_rows(spec["encoded_path"])
    lengths = [{"input_tokens": len(row["input_ids"]),
                "supervised_tokens": validate_encoded(row, recipe["max_length"])} for row in encoded]
    require(audit["max_length"] == recipe["max_length"]
            and audit["cuda_initialized"] is False and audit["encoded_rows"] == len(encoded)
            and audit["raw_rows"] == len(rows) and audit["nonthinking_serving_prefix_equal"] is True,
            "CPU target/mask audit differs")
    calibration = select_calibration(rows, encoded, audit, recipe["calibration"])
    plan = {
        **spec, "schema_version": PLAN_SCHEMA, "run_id": args.run_id,
        "python": sys.executable, "project_gpu_lock": str(PROJECT_GPU_LOCK),
        "output_directory": str(run_output), "registered_utc": datetime.now(UTC).isoformat(),
        "policy": policy, "rows_sha256": data["rows_sha256"],
        "encoded_sha256": _stable_sha(spec["encoded_path"]),
        "audit_sha256": _stable_sha(spec["audit_path"]),
        "encoding_spec_path": str(spec_path), "encoding_spec_sha256": file_sha256(spec_path),
        "encoded_lengths": lengths,
        "schedule": make_schedule(len(encoded), recipe["updates"],
                                  recipe["gradient_accumulation"], recipe["seed"]),
        "calibration_rows": [sample["row_index"] for sample in calibration["samples"]],
        "calibration_selection": calibration, "source_cost": data["source_cost"],
        "budget": {"max_runtime_seconds": args.max_runtime_seconds, "wait_seconds": 1800},
        "resume_policy": "explicit_same_plan_checkpoint_with_new_attempt_and_fresh_idle_ticket",
        "evidence_scope": "short_sft_training_and_reload_validation",
        "workflow_improvement_evaluated": False,
    }
    _new_json(output, plan)
    print(json.dumps({"plan": str(output), "plan_sha256": file_sha256(output),
                      "encoded_rows": len(encoded), "skipped_overlength_rows":
                      audit["skipped_overlength_rows"]}))
    return plan


def load_plan(path, expected_sha):
    require("torch" not in sys.modules, "plan validation must precede optional GPU imports")
    require(_sha(expected_sha) and _stable_sha(path) == expected_sha, "training registration changed")
    plan = _read_json(path)
    require(plan.get("schema_version") == PLAN_SCHEMA and _identifier(plan.get("run_id"))
            and plan.get("project_gpu_lock") == str(PROJECT_GPU_LOCK)
            and plan.get("evidence_scope") == "short_sft_training_and_reload_validation"
            and plan.get("workflow_improvement_evaluated") is False,
            "invalid registered short-training scope")
    recipe = plan["recipe"]
    candidate = _candidate_settings(
        recipe.get("learning_rate"), recipe.get("rank"), recipe.get("updates"),
    )
    calibration = recipe.get("calibration")
    require(type(recipe.get("alpha")) is int
            and type(recipe.get("max_length")) is int
            and recipe["max_length"] in MAX_LENGTH_CHOICES
            and type(recipe.get("checkpoint_every")) is int
            and 1 <= recipe["checkpoint_every"] <= recipe["updates"]
            and calibration in (LEGACY_CALIBRATION, RECIPE["calibration"])
            and recipe == {**RECIPE, **candidate, "calibration": calibration,
                           "max_length": recipe["max_length"],
                           "checkpoint_every": recipe["checkpoint_every"]},
            "frozen short-training recipe differs")
    assets, source_rows, manifest = _verify_bindings(plan)
    require(plan["policy"] == _policy(plan["policy_path"])
            and plan["python"] == sys.executable
            and plan["rows_sha256"] == manifest["rows_sha256"]
            and plan["source_cost"] == manifest["source_cost"], "frozen plan metadata differs")
    for field in ("encoded", "audit", "encoding_spec"):
        path_field = "encoded_path" if field == "encoded" else f"{field}_path"
        require(_stable_sha(plan[path_field]) == plan[f"{field}_sha256"],
                f"registered {field} changed")
    spec = _read_json(plan["encoding_spec_path"])
    require(all(plan.get(key) == value for key, value in spec.items()), "CPU encoding bindings differ")
    encoded = _read_rows(plan["encoded_path"])
    lengths = [{"input_tokens": len(row["input_ids"]),
                "supervised_tokens": validate_encoded(row, recipe["max_length"])} for row in encoded]
    require(lengths == plan["encoded_lengths"] and plan["schedule"] == make_schedule(
        len(encoded), recipe["updates"], recipe["gradient_accumulation"], recipe["seed"]),
        "frozen encoded rows or update schedule differ")
    if calibration == LEGACY_CALIBRATION:
        expected_calibration = sorted(range(len(encoded)), key=lambda index: (
            lengths[index]["supervised_tokens"], lengths[index]["input_tokens"], index,
        ))[:calibration["samples"]]
    else:
        selection = select_calibration(
            source_rows, encoded, _read_json(plan["audit_path"]), calibration,
        )
        require(plan.get("calibration_selection") == selection,
                "frozen calibration selection differs")
        expected_calibration = [sample["row_index"] for sample in selection["samples"]]
    require(plan["calibration_rows"] == expected_calibration, "calibration training sample differs")
    require(Path(plan["output_directory"]) == Path(path).resolve().parent / plan["run_id"]
            and plan["budget"]["wait_seconds"] == 1800
            and type(plan["budget"]["max_runtime_seconds"]) is int
            and 1 <= plan["budget"]["max_runtime_seconds"] <= 7200, "run output or budget differs")
    return plan, assets, encoded


def checkpoint_bindings(plan, plan_sha):
    return {
        "plan_sha256": plan_sha, "run_id": plan["run_id"], "source_root": plan["source_root"],
        "source_sha256": plan["source_sha256"], "assets_sha256": plan["assets_sha256"],
        "data_manifest_sha256": plan["data_manifest_sha256"],
        "dataset_sha256": plan["dataset_sha256"], "rows_sha256": plan["rows_sha256"],
        "encoded_sha256": plan["encoded_sha256"], "software_sha256": fingerprint(plan["software"]),
        "recipe_sha256": fingerprint(plan["recipe"]), "policy_sha256": plan["policy_sha256"],
    }


def register_checkpoint(plan, plan_sha, attempt_id, cursor, writer, evidence):
    """Register only fsynced complete payloads. Failed writes remain unregistered."""
    require(cursor == cursor_for(plan, cursor["next_update"]), "checkpoint cursor differs")
    parent = Path(plan["output_directory"]) / "checkpoints"
    parent.mkdir(exist_ok=True, mode=0o700)
    path = parent / f"checkpoint-{cursor['next_update']:06d}-{attempt_id}"
    path.mkdir(mode=0o700)
    pending = path / ".pending"
    pending.mkdir(mode=0o700)
    writer(pending)
    inventory = {}
    for item in sorted(pending.rglob("*")):
        require(not item.is_symlink(), "checkpoint symlinks are forbidden")
        if item.is_file():
            with item.open("rb") as stream:
                os.fsync(stream.fileno())
            inventory[str(Path("payload") / item.relative_to(pending))] = {
                "sha256": _stable_sha(item), "bytes": item.stat().st_size,
            }
    require({"payload/adapter/adapter_model.safetensors", "payload/adapter/adapter_config.json",
             "payload/training-state.pt"} <= inventory.keys(), "incomplete checkpoint payload")
    for directory in sorted((item for item in pending.rglob("*") if item.is_dir()), reverse=True):
        _fsync_directory(directory)
    _fsync_directory(pending)
    pending.rename(path / "payload")
    receipt = {
        "schema_version": CHECKPOINT_SCHEMA, "bindings": checkpoint_bindings(plan, plan_sha),
        "cursor": cursor, "files": inventory, "evidence": evidence,
        "registered_utc": datetime.now(UTC).isoformat(),
    }
    registration = path / "registration.json"
    _new_json(registration, receipt)
    _fsync_directory(parent)
    pointer = {"registration_path": str(registration),
               "registration_sha256": file_sha256(registration), "plan_sha256": plan_sha}
    atomic_json(Path(plan["output_directory"]) / "latest-checkpoint.json", pointer)
    _fsync_directory(Path(plan["output_directory"]))
    return pointer


def load_checkpoint(registration, expected_sha, plan, plan_sha):
    registration = Path(registration).resolve(strict=True)
    parent = Path(plan["output_directory"]).resolve() / "checkpoints"
    require(registration.name == "registration.json" and registration.parent.parent == parent
            and _sha(expected_sha) and _stable_sha(registration) == expected_sha,
            "checkpoint registration path or SHA differs")
    receipt = _read_json(registration)
    require(receipt.get("schema_version") == CHECKPOINT_SCHEMA
            and receipt.get("bindings") == checkpoint_bindings(plan, plan_sha),
            "checkpoint source/data/recipe/plan binding differs")
    require(receipt["cursor"] == cursor_for(plan, receipt["cursor"]["next_update"]),
            "checkpoint data cursor differs from frozen schedule")
    files = receipt["files"]
    require({"payload/adapter/adapter_model.safetensors", "payload/adapter/adapter_config.json",
             "payload/training-state.pt"} <= files.keys(), "incomplete checkpoint inventory")
    payload = registration.parent / "payload"
    require(not payload.is_symlink()
            and all(not path.is_symlink() for path in payload.rglob("*")),
            "checkpoint payload symlinks are forbidden")
    actual_files = {str(path.relative_to(registration.parent))
                    for path in payload.rglob("*") if path.is_file()}
    require(actual_files == set(files), "checkpoint file inventory differs")
    for name, metadata in files.items():
        relative = Path(name)
        require(not relative.is_absolute() and ".." not in relative.parts
                and relative.parts[0] == "payload", "checkpoint payload path escapes")
        path = registration.parent / relative
        require(_stable_sha(path) == metadata["sha256"] and path.stat().st_size == metadata["bytes"],
                "checkpoint payload changed")
    return receipt


def _process_running(state):
    require(type(state.get("pid")) is int and state["pid"] > 0
            and type(state.get("process_start_ticks")) is str
            and type(state.get("boot_id")) is str,
            "interrupted process identity is unavailable")
    if Path("/proc/sys/kernel/random/boot_id").read_text().strip() != state["boot_id"]:
        return False
    try:
        stat = Path(f"/proc/{state['pid']}/stat").read_text()
    except FileNotFoundError:
        return False
    return stat.split(")", 1)[1].split()[19] == state["process_start_ticks"]


def _attempt(plan, plan_sha, attempt_id, resume, resume_sha):
    require(_identifier(attempt_id), "valid exclusive attempt ID required")
    require((resume is None) == (resume_sha is None), "resume registration and SHA required together")
    output = Path(plan["output_directory"])
    if resume is None:
        require(attempt_id == "initial", "fresh training uses the initial attempt")
        if output.exists():
            raise FileExistsError("run already exists; explicit registered checkpoint resume required")
        return plan["run_id"], None
    require(attempt_id != "initial", "resume needs a new attempt ID and fresh idle ticket")
    state = _read_json(output / "status.json")
    require(state.get("plan_sha256") == plan_sha and state.get("status") != "complete",
            "resume requires a terminal interrupted or failed attempt of the same plan")
    if state.get("status") not in {"interrupted", "failed"}:
        require(not _process_running(state), "previous training process is still running")
    pointer = _read_json(output / "latest-checkpoint.json")
    require(pointer == {"registration_path": str(Path(resume).resolve()),
                        "registration_sha256": resume_sha, "plan_sha256": plan_sha},
            "resume must use the latest registered checkpoint")
    receipt = load_checkpoint(resume, resume_sha, plan, plan_sha)
    return f"{plan['run_id']}-resume-{attempt_id}", receipt


def _job(plan, plan_path, plan_sha, attempt_id, resume, resume_sha):
    job_id, _ = _attempt(plan, plan_sha, attempt_id, resume, resume_sha)
    argv = [plan["python"], "-B", "-m", "scripts.career_9b_sft", "execute",
            "--plan", str(Path(plan_path).resolve()), "--plan-sha256", plan_sha,
            "--attempt-id", attempt_id]
    if resume is not None:
        argv.extend(["--resume", str(Path(resume).resolve()), "--resume-sha256", resume_sha])
    return {"id": job_id, "plan_sha256": plan_sha,
            "max_runtime_seconds": plan["budget"]["max_runtime_seconds"], "argv": argv}


def enqueue(plan_path, plan_sha, *, attempt_id="initial", resume=None, resume_sha=None):
    plan, _, _ = load_plan(plan_path, plan_sha)
    job = _job(plan, plan_path, plan_sha, attempt_id, resume, resume_sha)
    directory = ROOT / "artifacts"
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    queue = directory / "gpu-idle-queue.json"
    heartbeat = directory / f"gpu-idle-heartbeat-{job['id']}"
    with (directory / "gpu-idle-queue-edit.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        markers = [heartbeat, directory / f"gpu-idle-job-{job['id']}.json",
                   directory / f"gpu-idle-ticket-{job['id']}.json",
                   directory / f"gpu-idle-ticket-{job['id']}.consumed.json",
                   Path(plan["output_directory"]) / "attempts" / attempt_id]
        if any(path.exists() for path in markers):
            raise FileExistsError("queue attempt or one-use ticket already exists")
        if queue.exists():
            previous = _read_json(queue)
            require(re.fullmatch(r"[a-z0-9_-]+", previous["id"]) is not None,
                    "invalid previous queue identity")
            result = directory / f"gpu-idle-job-{previous['id']}.json"
            require(result.exists() and _read_json(result).get("status") == "finished"
                    and not (directory / f"gpu-idle-heartbeat-{previous['id']}").exists(),
                    "previous idle queue is unfinished or owned")
            archive = directory / f"gpu-idle-queue-archived-{previous['id']}.json"
            if archive.exists():
                require(archive.read_bytes() == queue.read_bytes(), "different previous queue archive")
            else:
                os.link(queue, archive)
                _fsync_directory(directory)
        descriptor = os.open(heartbeat, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.close(descriptor)
        try:
            atomic_json(queue, job)
        except BaseException:
            heartbeat.unlink(missing_ok=True)
            raise
    print(json.dumps({"queued": job["id"], "plan_sha256": plan_sha}))
    return job


def wait_for_job(plan_path, plan_sha, *, attempt_id="initial", resume=None, resume_sha=None):
    require(_identifier(attempt_id) and (resume is None) == (resume_sha is None),
            "valid attempt ID and paired resume registration/SHA required")
    require((attempt_id == "initial") == (resume is None), "wait attempt mode differs")
    plan, _, _ = load_plan(plan_path, plan_sha)
    # The output may already exist by the time the owner starts waiting.
    job_id = plan["run_id"] if resume is None else f"{plan['run_id']}-resume-{attempt_id}"
    directory = ROOT / "artifacts"
    queue = directory / "gpu-idle-queue.json"
    job = _read_json(queue)
    expected_argv = [plan["python"], "-B", "-m", "scripts.career_9b_sft", "execute",
                     "--plan", str(Path(plan_path).resolve()), "--plan-sha256", plan_sha,
                     "--attempt-id", attempt_id]
    if resume is not None:
        require(_sha(resume_sha), "resume SHA required")
        expected_argv.extend(["--resume", str(Path(resume).resolve()), "--resume-sha256", resume_sha])
    require(job == {"id": job_id, "plan_sha256": plan_sha,
                    "max_runtime_seconds": plan["budget"]["max_runtime_seconds"],
                    "argv": expected_argv}, "idle queue ownership differs")
    heartbeat = directory / f"gpu-idle-heartbeat-{job_id}"
    result = directory / f"gpu-idle-job-{job_id}.json"
    started = time.monotonic()
    admitted = False
    with (directory / f"gpu-idle-wait-{job_id}.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            while time.monotonic() - started < (
                plan["budget"]["max_runtime_seconds"] + plan["budget"]["wait_seconds"]
            ):
                require(_read_json(queue) == job, "idle queue ownership changed")
                os.utime(heartbeat, None)
                if result.exists():
                    state = _read_json(result)
                    require(state.get("job_id") == job_id
                            and state.get("queue_sha256") == file_sha256(queue),
                            "idle worker result identity differs")
                    if not admitted and state["status"] in {"dispatching", "running"}:
                        started = time.monotonic()
                        admitted = True
                    if state["status"] == "finished":
                        if type(state.get("exit_code")) is not int:
                            raise RuntimeError("training worker completion is unknown")
                        if state["exit_code"] == 0:
                            training = _read_json(
                                Path(plan["output_directory"]) / "attempts" / attempt_id / "status.json",
                            )
                            require(training["plan_sha256"] == plan_sha
                                    and training["status"] == "complete"
                                    and training["reload_validation"]["passed"] is True,
                                    "worker exited without completed training and reload validation")
                        print(json.dumps(state))
                        return state["exit_code"]
                time.sleep(15)
            raise TimeoutError("training queue wait exceeded its registered budget")
        finally:
            heartbeat.unlink(missing_ok=True)


def learning_rate_multiplier(step, updates, warmup_ratio=0.03):
    warmup = math.ceil(updates * warmup_ratio)
    if step < warmup:
        return step / warmup
    progress = (step - warmup) / (updates - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def _loss_sum(torch, logits, shifted_labels):
    losses = torch.nn.functional.cross_entropy(
        logits.float().reshape(-1, logits.shape[-1]), shifted_labels.reshape(-1),
        ignore_index=-100, reduction="none",
    )
    return losses.sum(dtype=torch.float64)


def accumulate_group(torch, model, rows, progress):
    """Backpropagate a pooled target-token objective over one complete group."""
    from scripts.qwen38_training import target_batch

    total = sum(sum(label != -100 for label in row["labels"][1:]) for row in rows)
    require(total > 0, "empty supervised accumulation group")
    value = 0.0
    for index, row in enumerate(rows):
        targets = sum(label != -100 for label in row["labels"][1:])
        detail = {"microbatch": index, "input_tokens": len(row["input_ids"]),
                  "supervised_tokens": targets, "group_supervised_tokens": total}
        progress("microbatch_started", detail)
        batch = target_batch({
            key: torch.tensor([tokens], dtype=torch.long, device="cuda:0")
            for key, tokens in row.items()
        })
        # Full input_ids, attention_mask and labels reach the native forward.
        # Target selection shrinks only the vocabulary projection.
        batch["num_items_in_batch"] = total
        output = model(**batch)
        require(tuple(output.logits.shape[:2]) == (1, targets),
                "native target logits coverage differs")
        logits = output.logits
        del output
        loss = normalized_target_loss(_loss_sum(torch, logits, batch["shift_labels"]), total)
        require(bool(torch.isfinite(loss)), "nonfinite normalized target loss")
        scalar = float(loss.detach())
        progress("forward_completed", {**detail, "normalized_loss": scalar})
        loss.backward()
        value += scalar
        progress("backward_completed", detail)
        del batch, logits, loss
    return {"normalized_loss": value, "supervised_tokens": total, "microbatches": len(rows)}


def _rng_state(torch):
    return {"python": random.getstate(), "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state(0)}


def _restore_rng(torch, state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch_cpu"].cpu())
    torch.cuda.set_rng_state(state["torch_cuda"].cpu(), 0)


def _cleanup_cuda(torch):
    """Release failed forward frames while preserving the original exception."""
    primary = sys.exception()
    pending = [primary] if primary is not None else []
    seen = set()
    while pending:
        error = pending.pop()
        if id(error) in seen:
            continue
        seen.add(id(error))
        traceback.clear_frames(error.__traceback__)
        pending.extend(item for item in (error.__cause__, error.__context__) if item is not None)
    try:
        gc.collect()
        torch.cuda.empty_cache()
    except BaseException as cleanup_error:
        if primary is None:
            raise
        primary.add_note(
            f"CUDA cleanup raised {type(cleanup_error).__name__} with message {cleanup_error}",
        )


def _adapter_stats(torch, model):
    tensors, nonzero_b = {}, {"linear_attn": 0, "self_attn": 0}
    for name, parameter in model.named_parameters():
        if ".lora_" not in name:
            continue
        require(parameter.dtype == torch.float32 and str(parameter.device) == "cuda:0"
                and bool(torch.isfinite(parameter).all()), "finite FP32 single-GPU LoRA required")
        value = parameter.detach().cpu().contiguous()
        digest = hashlib.sha256()
        digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode())
        digest.update(value.view(torch.uint8).numpy().tobytes())
        tensors[name] = digest.hexdigest()
        if ".lora_B." in name and bool(torch.count_nonzero(value)):
            for kind in nonzero_b:
                if f".{kind}." in name:
                    nonzero_b[kind] += 1
    require(bool(tensors), "prepared LoRA tensors required")
    return {"state_sha256": fingerprint(tensors), "tensor_sha256": tensors,
            "nonzero_b_tensors": nonzero_b, "tensor_count": len(tensors)}


def training_signal(initial, trained):
    require(initial["tensor_sha256"].keys() == trained["tensor_sha256"].keys(),
            "trained adapter tensor coverage differs")
    changed = [name for name, digest in initial["tensor_sha256"].items()
               if trained["tensor_sha256"][name] != digest]
    families = sorted({kind for name in changed for kind in ("linear_attn", "self_attn")
                       if f".{kind}." in name})
    require(bool(changed) and initial["state_sha256"] != trained["state_sha256"]
            and families == ["linear_attn", "self_attn"]
            and all(trained["nonzero_b_tensors"][kind] > 0 for kind in families),
            "nonzero trained LoRA updates in both attention families required")
    return {"changed_tensor_count": len(changed), "changed_attention_families": families,
            "nonzero_b_tensors": trained["nonzero_b_tensors"],
            "initial_adapter_sha256": initial["state_sha256"],
            "trained_adapter_sha256": trained["state_sha256"]}


def _calibrate(torch, model, rows, indices, progress, *, samples=None, seed=17):
    from scripts.qwen38_training import target_batch

    previous_training = model.training
    rng = _rng_state(torch)
    sample_by_index = {sample["row_index"]: sample for sample in samples or []}
    results = []
    try:
        model.eval()
        torch.manual_seed(seed)
        with torch.inference_mode():
            for index in indices:
                row = rows[index]
                targets = sum(label != -100 for label in row["labels"][1:])
                detail = {
                    "row_index": index, "input_tokens": len(row["input_ids"]),
                    "supervised_tokens": targets,
                }
                if samples is not None:
                    detail.update(sample_by_index[index])
                progress("calibration_started", detail)
                batch = target_batch({
                    key: torch.tensor([tokens], dtype=torch.long, device="cuda:0")
                    for key, tokens in row.items()
                })
                output = model(**batch, num_items_in_batch=targets)
                require(tuple(output.logits.shape[:2]) == (1, targets),
                        "calibration target projection differs")
                loss = normalized_target_loss(_loss_sum(torch, output.logits, batch["shift_labels"]),
                                              targets)
                require(bool(torch.isfinite(loss)), "nonfinite calibration loss")
                predictions = output.logits.argmax(dim=-1)
                result = {
                    **detail, "loss": float(loss),
                    "prediction_sha256": fingerprint(predictions.detach().cpu().tolist()),
                }
                if samples is not None:
                    mask = batch["shift_labels"] != -100
                    denominator = int(mask.sum().item())
                    require(denominator == targets, "calibration supervised denominator differs")
                    correct = int(((predictions == batch["shift_labels"]) & mask).sum().item())
                    result.update(correct_tokens=correct, token_accuracy=correct / denominator)
                results.append(result)
                progress("calibration_completed", results[-1])
                del batch, output, loss, predictions
    finally:
        model.train(previous_training)
        _restore_rng(torch, rng)
    return results


def _token_accuracy(row):
    if "correct_tokens" not in row and "token_accuracy" not in row:
        return None
    total, correct, accuracy = (
        row["supervised_tokens"], row.get("correct_tokens"), row.get("token_accuracy"),
    )
    require(type(total) is int and total > 0 and type(correct) is int and 0 <= correct <= total
            and type(accuracy) in (int, float) and math.isfinite(accuracy)
            and accuracy == correct / total, "invalid calibration token accuracy counts")
    return accuracy


def summarize_calibration(rows):
    require(bool(rows) and all(_token_accuracy(row) is not None for row in rows),
            "complete measured calibration token accuracy required")
    total = sum(row["supervised_tokens"] for row in rows)
    correct = sum(row["correct_tokens"] for row in rows)
    return {
        "sample_count": len(rows), "input_tokens": sum(row["input_tokens"] for row in rows),
        "supervised_tokens": total, "correct_tokens": correct, "token_accuracy": correct / total,
    }


def compare_calibration(before, after, recipe, *, require_reload_match):
    require(len(before) == len(after) and bool(before), "calibration sample coverage differs")
    comparisons = []
    for a, b in zip(before, after, strict=True):
        require(all(a[key] == b[key] for key in (
            "row_index", "input_tokens", "supervised_tokens")), "calibration rows differ")
        require(all(type(row["loss"]) in (int, float) and math.isfinite(row["loss"])
                    and _sha(row["prediction_sha256"]) for row in (a, b)),
                "invalid calibration loss or prediction")
        predictions_equal = a["prediction_sha256"] == b["prediction_sha256"]
        loss_close = math.isclose(a["loss"], b["loss"],
                                 abs_tol=recipe["loss_atol"], rel_tol=recipe["loss_rtol"])
        if require_reload_match:
            require(predictions_equal and loss_close, "deterministic reload prediction/loss differs")
        comparison = {
            "row_index": a["row_index"], "loss_before": a["loss"], "loss_after": b["loss"],
            "loss_change": b["loss"] - a["loss"], "loss_close": loss_close,
            "predictions_equal": predictions_equal,
        }
        accuracy_before, accuracy_after = _token_accuracy(a), _token_accuracy(b)
        if accuracy_before is not None or accuracy_after is not None:
            if require_reload_match:
                require(accuracy_before == accuracy_after
                        and a.get("correct_tokens") == b.get("correct_tokens"),
                        "deterministic reload token accuracy differs")
            comparison.update(
                supervised_tokens=a["supervised_tokens"],
                correct_tokens_before=a.get("correct_tokens"),
                correct_tokens_after=b.get("correct_tokens"),
                token_accuracy_before=accuracy_before, token_accuracy_after=accuracy_after,
                token_accuracy_change=(
                    accuracy_after - accuracy_before
                    if accuracy_before is not None and accuracy_after is not None else None
                ),
            )
        comparisons.append(comparison)
    return comparisons


def _checkpoint_model(torch, model, optimizer, scheduler, plan, plan_sha, attempt_id,
                      cursor, initial, baseline, after, progress):
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file

    stats = _adapter_stats(torch, model)
    state = {
        "bindings": checkpoint_bindings(plan, plan_sha), "cursor": cursor,
        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        "optimizer_parameter_names": [name for name, parameter in model.named_parameters()
                                      if parameter.requires_grad],
        "rng": _rng_state(torch), "initial_adapter": initial, "adapter": stats,
        "baseline_calibration": baseline, "after_calibration": after,
    }

    def writer(path):
        adapter = path / "adapter"
        adapter.mkdir(mode=0o700)
        config = model.peft_config["default"]
        inference_mode = config.inference_mode
        try:
            model.save_pretrained(adapter, safe_serialization=True, save_embedding_layers=False,
                                  selected_adapters=["default"])
        finally:
            config.inference_mode = inference_mode
        saved = load_file(str(adapter / "adapter_model.safetensors"), device="cpu")
        actual = get_peft_model_state_dict(model, adapter_name="default", save_embedding_layers=False)
        require(saved.keys() == actual.keys() and all(
            value.dtype == actual[name].dtype
            and torch.equal(value, actual[name].detach().cpu()) for name, value in saved.items()),
            "serialized adapter differs from live trained tensors")
        saved_config = _read_json(adapter / "adapter_config.json")
        require(saved_config.get("r") == plan["recipe"]["rank"]
                and saved_config.get("lora_alpha") == plan["recipe"]["alpha"]
                and saved_config.get("lora_dropout") == plan["recipe"]["dropout"]
                and saved_config.get("bias") == "none"
                and saved_config.get("base_model_name_or_path") == plan["model_directory"]
                and saved_config.get("inference_mode") is True,
                "serialized adapter recipe differs")
        torch.save(state, path / "training-state.pt")

    progress("checkpoint_started", {"next_update": cursor["next_update"]})
    pointer = register_checkpoint(plan, plan_sha, attempt_id, cursor, writer, stats)
    progress("checkpoint_completed", {"next_update": cursor["next_update"], **pointer})
    return pointer


def _quantization_receipt(model):
    from scripts.nf4_loader import inspect_nf4

    actual = inspect_nf4(model, "cuda:0")
    config = actual["quantization_config"]
    require(str(config.get("bnb_4bit_compute_dtype")).removeprefix("torch.") == "bfloat16",
            "NF4 compute dtype differs from BF16 registration")
    return {key: value for key, value in actual.items() if key != "quantized_module_names"}


def _train_model(torch, plan, plan_sha, assets, rows, attempt_id, resume, receipt, progress):
    from scripts.nf4_loader import load_nf4
    from scripts.qwen38_training import prepare_hybrid_lora

    model = optimizer = scheduler = parameters = base = norm = None
    try:
        progress("loading_started", {})
        base = load_nf4(assets["model"]["model_directory"], "cuda:0")
        quantization = _quantization_receipt(base)
        frozen_storage = {id(parameter): (parameter.data_ptr(), str(parameter.dtype),
                                         str(parameter.device)) for parameter in base.parameters()}
        model = prepare_hybrid_lora(base, rank=plan["recipe"]["rank"])
        parameters = {name: parameter for name, parameter in model.named_parameters()
                      if parameter.requires_grad}
        require(bool(parameters) and all(".lora_" in name and "visual" not in name
                                        and parameter.dtype == torch.float32
                                        and str(parameter.device) == "cuda:0"
                                        for name, parameter in parameters.items()),
                "only FP32 text LoRA may be trainable")
        actual_storage = {
            id(parameter): (parameter.data_ptr(), str(parameter.dtype), str(parameter.device))
            for parameter in model.parameters() if not parameter.requires_grad
        }
        require(actual_storage == frozen_storage, "LoRA preparation changed frozen base storage/dtype")
        require(all(parameter.dtype == torch.bfloat16 for parameter in model.parameters()
                    if not parameter.requires_grad and parameter.is_floating_point()),
                "frozen nonquantized base weights must retain BF16")
        recipe = plan["recipe"]
        samples = None
        if recipe["calibration"] != LEGACY_CALIBRATION:
            samples = plan.get("calibration_selection", {}).get("samples")
        optimizer = torch.optim.AdamW(
            parameters.values(), lr=recipe["learning_rate"], betas=tuple(recipe["betas"]),
            eps=recipe["eps"], weight_decay=recipe["weight_decay"], foreach=recipe["foreach"],
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: learning_rate_multiplier(step, recipe["updates"],
                                                             recipe["warmup_ratio"]),
        )
        progress("loading_completed", {"quantization": quantization,
                                      "trainable_parameters": sum(p.numel() for p in parameters.values()),
                                      "frozen_base_storage_and_dtype_preserved": True})
        after = None
        if resume is None:
            initial = _adapter_stats(torch, model)
            baseline = _calibrate(
                torch, model, rows, plan["calibration_rows"], progress,
                samples=samples, seed=recipe["seed"],
            )
            cursor = cursor_for(plan, 0)
            pointer = _checkpoint_model(
                torch, model, optimizer, scheduler, plan, plan_sha, attempt_id,
                cursor, initial, baseline, None, progress,
            )
        else:
            from peft import set_peft_model_state_dict
            from safetensors.torch import load_file

            payload = Path(resume).parent / "payload"
            state = torch.load(payload / "training-state.pt", map_location="cpu", weights_only=True)
            require(state["bindings"] == checkpoint_bindings(plan, plan_sha)
                    and state["cursor"] == receipt["cursor"]
                    and state["adapter"] == receipt["evidence"]
                    and state["optimizer_parameter_names"] == list(parameters),
                    "serialized checkpoint binding differs")
            saved = load_file(str(payload / "adapter/adapter_model.safetensors"), device="cpu")
            set_peft_model_state_dict(model, saved, adapter_name="default")
            require(_adapter_stats(torch, model) == state["adapter"], "resumed LoRA tensors differ")
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            cursor = state["cursor"]
            require(scheduler.last_epoch == cursor["next_update"], "resumed scheduler cursor differs")
            _restore_rng(torch, state["rng"])
            initial, baseline, after = (
                state["initial_adapter"], state["baseline_calibration"], state["after_calibration"],
            )
            pointer = {"registration_path": str(Path(resume).resolve()),
                       "registration_sha256": file_sha256(resume), "plan_sha256": plan_sha}
            progress("checkpoint_restored", {"next_update": cursor["next_update"], **pointer})
            del saved, state
        model.train()
        for update in range(cursor["next_update"], recipe["updates"]):
            group = [rows[index] for index in plan["schedule"][update]["rows"]]
            progress("update_started", {"update": update, "group_microbatches": len(group),
                                        "learning_rate": optimizer.param_groups[0]["lr"]})
            optimizer.zero_grad(set_to_none=True)
            result = accumulate_group(torch, model, group, progress)
            require(all(parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
                        for parameter in parameters.values())
                    and all(parameter.grad is None for parameter in model.parameters()
                            if not parameter.requires_grad),
                    "missing/nonfinite LoRA gradient or frozen base gradient")
            norm = torch.nn.utils.clip_grad_norm_(
                list(parameters.values()), recipe["max_grad_norm"], error_if_nonfinite=True,
            )
            progress("optimizer_step_started", {"update": update})
            optimizer.step()
            progress("optimizer_step_completed", {"update": update})
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            require(all(bool(torch.isfinite(parameter).all()) for parameter in parameters.values()),
                    "nonfinite trained LoRA")
            cursor = cursor_for(plan, update + 1)
            progress("update_completed", {**result, "cursor": cursor,
                                          "gradient_norm_before_clipping": float(norm)})
            if (update + 1) % recipe["checkpoint_every"] == 0 and update + 1 < recipe["updates"]:
                pointer = _checkpoint_model(
                    torch, model, optimizer, scheduler, plan, plan_sha, attempt_id,
                    cursor, initial, baseline, None, progress,
                )
        trained = _adapter_stats(torch, model)
        signal_evidence = training_signal(initial, trained)
        measured_after = _calibrate(
            torch, model, rows, plan["calibration_rows"], progress,
            samples=samples, seed=recipe["seed"],
        )
        if after is not None:
            compare_calibration(after, measured_after, recipe["calibration"], require_reload_match=True)
        after = measured_after
        repeat = _calibrate(
            torch, model, rows, plan["calibration_rows"], progress,
            samples=samples, seed=recipe["seed"],
        )
        deterministic = compare_calibration(
            after, repeat, recipe["calibration"], require_reload_match=True,
        )
        unchanged_storage = {
            id(parameter): (parameter.data_ptr(), str(parameter.dtype), str(parameter.device))
            for parameter in model.parameters() if not parameter.requires_grad
        }
        require(unchanged_storage == frozen_storage, "training changed frozen base storage/dtype")
        completed_before_resume = (
            receipt is not None and receipt["cursor"]["next_update"] == recipe["updates"]
        )
        if not completed_before_resume:
            pointer = _checkpoint_model(
                torch, model, optimizer, scheduler, plan, plan_sha, attempt_id,
                cursor, initial, baseline, after, progress,
            )
        result = {
            "checkpoint": pointer, "adapter": trained, "training_signal": signal_evidence,
            "before": baseline, "after": after, "repeat": deterministic,
            "before_after": compare_calibration(
                baseline, after, recipe["calibration"], require_reload_match=False,
            ),
            "cursor": cursor,
        }
        if samples is not None:
            result["calibration_summary"] = {
                "before": summarize_calibration(baseline), "after": summarize_calibration(after),
            }
        return result
    finally:
        primary = sys.exception()
        try:
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
        except BaseException as cleanup_error:
            if primary is None:
                raise
            primary.add_note(
                f"Gradient cleanup raised {type(cleanup_error).__name__} with message {cleanup_error}",
            )
        finally:
            model = optimizer = scheduler = parameters = base = norm = None
            _cleanup_cuda(torch)


def _fresh_reload(torch, plan, assets, rows, trained, progress):
    from peft import PeftModel

    from scripts.nf4_loader import load_nf4

    model = base = None
    try:
        progress("reload_started", {})
        base = load_nf4(assets["model"]["model_directory"], "cuda:0")
        quantization = _quantization_receipt(base)
        adapter = Path(trained["checkpoint"]["registration_path"]).parent / "payload/adapter"
        model = PeftModel.from_pretrained(
            base, adapter, adapter_name="default", is_trainable=False,
            autocast_adapter_dtype=True, local_files_only=True,
        )
        model.config.use_cache = model.config.text_config.use_cache = False
        model.eval()
        require(all(not parameter.requires_grad for parameter in model.parameters()),
                "reload validation requires frozen inference parameters")
        require(_adapter_stats(torch, model) == trained["adapter"],
                "fresh reload adapter tensor values differ")
        samples = None
        if plan["recipe"]["calibration"] != LEGACY_CALIBRATION:
            samples = plan.get("calibration_selection", {}).get("samples")
        reloaded = _calibrate(
            torch, model, rows, plan["calibration_rows"], progress,
            samples=samples, seed=plan["recipe"]["seed"],
        )
        comparisons = compare_calibration(
            trained["after"], reloaded, plan["recipe"]["calibration"], require_reload_match=True,
        )
        result = {
            "passed": True, "method": plan["recipe"]["calibration"]["method"],
            "fresh_base_reload": True, "adapter_tensors_equal": True,
            "trained_lora": trained["training_signal"], "before_after": trained["before_after"],
            "after_repeat": trained["repeat"], "after_reload": comparisons,
            "reloaded_calibration": reloaded, "quantization": quantization,
            "workflow_improvement_evaluated": False,
        }
        if samples is not None:
            result.update(
                calibration_version=plan["recipe"]["calibration"]["version"],
                before_calibration=trained["before"], after_calibration=trained["after"],
                calibration_summary={
                    **trained["calibration_summary"],
                    "fresh_reload": summarize_calibration(reloaded),
                },
            )
        progress("reload_completed", result)
        return result
    finally:
        model = base = None
        _cleanup_cuda(torch)


def _configure_allocator():
    require("torch" not in sys.modules, "GPU admission must precede torch import")
    for name in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
        require(os.environ.get(name) in (None, ALLOCATOR), "inherited allocator differs")
    require(os.environ.get("PYTORCH_NO_CUDA_MEMORY_CACHING") in (None, "0"),
            "registered native caching allocator required")
    require(os.environ.get("WLL_GPU9_SHARED", "0") == "0", "idle-only policy forbids GPU sharing")
    os.environ["PYTORCH_ALLOC_CONF"] = ALLOCATOR


def _ticket(plan, job_id):
    path = ROOT / "artifacts" / f"gpu-idle-ticket-{job_id}.json"
    require(os.environ.get("WLL_GPU_IDLE_TICKET") == str(path)
            and path.is_file() and not path.is_symlink(), "fresh queue-owned idle ticket required")
    ticket = _read_json(path)
    require(ticket.get("job_id") == job_id and ticket.get("policy_sha256") == plan["policy_sha256"]
            and ticket.get("gpu_uuid") == plan["policy"]["gpu_uuid"]
            and ticket.get("gpu_index") == plan["policy"]["gpu_index"],
            "idle ticket job or frozen GPU policy differs")
    return ticket


def _gpu_memory(torch):
    torch.cuda.synchronize(0)
    return {
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(0),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(0),
        "allocated_bytes": torch.cuda.memory_allocated(0),
        "reserved_bytes": torch.cuda.memory_reserved(0),
        "num_ooms": torch.cuda.memory_stats(0).get("num_ooms", 0),
        "num_alloc_retries": torch.cuda.memory_stats(0).get("num_alloc_retries", 0),
    }


def _run_accounting(attempts, current):
    previous = [_read_json(path) for path in sorted(attempts.glob("*/status.json"))
                if path.parent.name != current["attempt_id"]]
    history = previous + [current]
    require(all(state["plan_sha256"] == current["plan_sha256"] for state in history),
            "run accounting contains a different plan")
    totals = {key: sum(state.get("cost", {}).get(key, 0) for state in history)
              for key in current["cost"]}
    committed = current.get("checkpoint_cursor", current["cursor"])
    return {
        "attempts": len(history),
        "failed_attempts": sum(state.get("failure_count", 0) for state in history),
        "interrupted_attempts": sum(state.get("interrupted_count", 0) for state in history),
        "known_gpu_seconds": sum(state.get("gpu_seconds", 0) for state in history),
        "known_process_seconds": sum(state.get("observed_process_seconds", 0) for state in history),
        "accounting_complete": all(state.get("accounting_complete", False) for state in history),
        "cost": totals,
        "pending_optimizer_steps": (
            totals.get("optimizer_steps_started", 0) - totals.get("optimizer_steps_completed", 0)
        ),
        "uncommitted_or_repeated_input_tokens": max(
            0, totals["attempted_training_input_tokens"] - committed["input_tokens"],
        ),
        "uncommitted_or_repeated_supervised_tokens": max(
            0, totals["attempted_training_supervised_tokens"] - committed["supervised_tokens"],
        ),
    }


def execute(plan_path, plan_sha, *, attempt_id="initial", resume=None, resume_sha=None):
    plan, assets, rows = load_plan(plan_path, plan_sha)
    job_id, receipt = _attempt(plan, plan_sha, attempt_id, resume, resume_sha)
    # Store a checked base path explicitly for native PEFT serialization.
    plan = {**plan, "model_directory": assets["model"]["model_directory"]}
    output = Path(plan["output_directory"])
    if resume is None:
        output.mkdir(mode=0o700)
    with (output / "run.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        binding = checkpoint_bindings(plan, plan_sha)
        if resume is None:
            _new_json(output / "run.json", binding)
        else:
            require(_read_json(output / "run.json") == binding, "resumed run ownership differs")
            _attempt(plan, plan_sha, attempt_id, resume, resume_sha)
            previous = _read_json(output / "status.json")
            if previous["status"] not in {"interrupted", "failed"}:
                require(_identifier(previous.get("attempt_id")) and not _process_running(previous),
                        "previous attempt identity differs or process is alive")
                previous.update(status="interrupted", failure_count=1, interrupted_count=1,
                                failure_kind="unobserved_interruption", accounting_complete=False)
                atomic_json(output / "attempts" / previous["attempt_id"] / "status.json", previous)
        attempts = output / "attempts"
        attempts.mkdir(exist_ok=True, mode=0o700)
        attempt = attempts / attempt_id
        attempt.mkdir(mode=0o700)
        started = time.monotonic()
        state = {
            "run_id": plan["run_id"], "job_id": job_id, "attempt_id": attempt_id,
            "plan_sha256": plan_sha, "plan_path": str(Path(plan_path).resolve()),
            "resume_registration_path": str(Path(resume).resolve()) if resume else None,
            "resume_registration_sha256": resume_sha, "status": "admitting", "phase": "admitting",
            "pid": os.getpid(),
            "process_start_ticks": Path("/proc/self/stat").read_text().split(")", 1)[1].split()[19],
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            "started_utc": datetime.now(UTC).isoformat(),
            "evidence_scope": plan["evidence_scope"], "workflow_improvement_evaluated": False,
            "failure_count": 0, "interrupted_count": 0, "source_cost": plan["source_cost"],
            "cursor": receipt["cursor"] if receipt else cursor_for(plan, 0),
            "checkpoint_cursor": receipt["cursor"] if receipt else cursor_for(plan, 0),
            "cost": {
                "attempted_training_input_tokens": 0, "attempted_training_supervised_tokens": 0,
                "completed_training_input_tokens": 0, "completed_training_supervised_tokens": 0,
                "attempted_microbatches": 0, "completed_microbatches": 0, "optimizer_updates": 0,
                "optimizer_steps_started": 0, "optimizer_steps_completed": 0,
                "validation_input_tokens": 0, "validation_supervised_tokens": 0,
                "validation_calls": 0, "completed_validation_calls": 0,
                "generation_calls": 0, "generation_tokens": 0,
            },
            "seconds": {"admission": 0.0, "loading": 0.0, "training": 0.0,
                        "calibration": 0.0, "checkpoint": 0.0, "reload": 0.0},
        }
        _new_json(attempt / "status.json", state)
        atomic_json(output / "status.json", state)
        with _exclusive_jsonl(attempt / "events.jsonl") as journal:
            phase_started = time.monotonic()
            phase = "admission"
            torch = None
            gpu_started = None

            def progress(event, detail):
                nonlocal phase, phase_started
                now = time.monotonic()
                cost = state["cost"]
                new_phase = {
                    "loading_started": "loading", "loading_completed": "training",
                    "update_started": "training", "calibration_started": "calibration",
                    "checkpoint_started": "checkpoint", "checkpoint_completed": "training",
                    "reload_started": "reload", "reload_completed": "reload",
                }.get(event, phase)
                if new_phase != phase:
                    state["seconds"][phase] += now - phase_started
                    phase, phase_started = new_phase, now
                if event == "microbatch_started":
                    cost["attempted_microbatches"] += 1
                    cost["attempted_training_input_tokens"] += detail["input_tokens"]
                    cost["attempted_training_supervised_tokens"] += detail["supervised_tokens"]
                elif event == "backward_completed":
                    cost["completed_microbatches"] += 1
                    cost["completed_training_input_tokens"] += detail["input_tokens"]
                    cost["completed_training_supervised_tokens"] += detail["supervised_tokens"]
                elif event == "update_completed":
                    cost["optimizer_updates"] += 1
                    state["cursor"] = detail["cursor"]
                elif event == "optimizer_step_started":
                    cost["optimizer_steps_started"] += 1
                elif event == "optimizer_step_completed":
                    cost["optimizer_steps_completed"] += 1
                elif event == "calibration_started":
                    cost["validation_calls"] += 1
                    cost["validation_input_tokens"] += detail["input_tokens"]
                    cost["validation_supervised_tokens"] += detail["supervised_tokens"]
                elif event == "calibration_completed":
                    cost["completed_validation_calls"] += 1
                elif event in {"checkpoint_completed", "checkpoint_restored"}:
                    state["latest_checkpoint"] = {
                        key: detail[key] for key in (
                            "registration_path", "registration_sha256", "plan_sha256",
                        )
                    }
                    state["checkpoint_cursor"] = cursor_for(plan, detail["next_update"])
                state.update(phase=phase, status=phase, observed_process_seconds=now - started)
                if gpu_started is not None:
                    state["gpu_seconds"] = now - gpu_started
                _append(journal, {"event": event, "elapsed_seconds": now - started, **detail})
                atomic_json(attempt / "status.json", state)
                atomic_json(output / "status.json", state)

            try:
                _configure_allocator()
                state["idle_ticket"] = _ticket(plan, job_id)
                from wll.gpu_policy import acquire_gpu, verify_cuda

                with acquire_gpu(policy_path=plan["policy_path"], lock_path=PROJECT_GPU_LOCK) as gpu:
                    gpu_started = time.monotonic()
                    state["gpu"] = gpu
                    try:
                        require(gpu["gpu_uuid"] == plan["policy"]["gpu_uuid"]
                                and gpu["physical_gpu_index"] == plan["policy"]["gpu_index"]
                                and gpu["policy_sha256"] == plan["policy_sha256"],
                                "admitted GPU differs from frozen policy")
                        import torch

                        verify_cuda(torch)
                        require(os.environ.get("WLL_GPU_ALLOCATOR_LIMIT_MIB") == "20480"
                                and torch.cuda.memory.get_allocator_backend() == "native",
                                "admitted 20GiB native allocator limit required")
                        for name, software in plan["software"]["packages"].items():
                            module = importlib.import_module(name)
                            require(str(Path(module.__file__).resolve()) == software["module_path"],
                                    "GPU runtime imported different software")
                        torch.backends.cuda.matmul.allow_tf32 = plan["recipe"]["allow_tf32"]
                        torch.backends.cudnn.allow_tf32 = plan["recipe"]["allow_tf32"]
                        torch.manual_seed(plan["recipe"]["seed"])
                        random.seed(plan["recipe"]["seed"])
                        torch.cuda.reset_peak_memory_stats(0)
                        state["allocator_limit_mib"] = 20480
                        trained = _train_model(
                            torch, plan, plan_sha, assets, rows, attempt_id, resume, receipt, progress,
                        )
                        gc.collect()
                        torch.cuda.empty_cache()
                        state["training_peak_memory"] = _gpu_memory(torch)
                        load_checkpoint(trained["checkpoint"]["registration_path"],
                                        trained["checkpoint"]["registration_sha256"], plan, plan_sha)
                        state["reload_validation"] = _fresh_reload(
                            torch, plan, assets, rows, trained, progress,
                        )
                        _new_json(attempt / "reload-validation.json", state["reload_validation"])
                        state.update(status="complete", cursor=trained["cursor"],
                                     final_checkpoint=trained["checkpoint"])
                    finally:
                        if torch is not None:
                            try:
                                state["peak_memory"] = _gpu_memory(torch)
                            except Exception as memory_error:
                                state["memory_telemetry_error"] = type(memory_error).__name__
                        state["gpu_seconds"] = time.monotonic() - gpu_started
            except BaseException as error:
                # Registration can commit before its completion event is journaled.
                # Recover the durable cursor when SIGTERM arrives in that window.
                try:
                    pointer_path = output / "latest-checkpoint.json"
                    if pointer_path.exists():
                        pointer = _read_json(pointer_path)
                        require(pointer.get("plan_sha256") == plan_sha,
                                "committed checkpoint plan differs")
                        committed = load_checkpoint(
                            pointer["registration_path"], pointer["registration_sha256"],
                            plan, plan_sha,
                        )
                        state["latest_checkpoint"] = pointer
                        state["checkpoint_cursor"] = committed["cursor"]
                except Exception as checkpoint_error:
                    detail = (
                        f"Checkpoint accounting raised {type(checkpoint_error).__name__} "
                        f"with message {checkpoint_error}"
                    )
                    state["checkpoint_accounting_error"] = detail
                    error.add_note(detail)
                interrupted = isinstance(error, (KeyboardInterrupt, SystemExit))
                state.update(
                    status="interrupted" if interrupted else "failed", failure_count=1,
                    interrupted_count=int(interrupted), error_type=type(error).__name__,
                    error_message=str(error), error_notes=getattr(error, "__notes__", []),
                    failure_phase=phase,
                    failure_kind="interruption" if interrupted else (
                        "training_runtime_error" if phase == "training" else "infrastructure_error"
                    ),
                )
                _append(journal, {"event": state["status"], "elapsed_seconds": time.monotonic() - started,
                                  "error_type": type(error).__name__, "phase": phase})
                raise
            finally:
                now = time.monotonic()
                state["seconds"][phase] += now - phase_started
                state.update(observed_process_seconds=now - started,
                             finished_utc=datetime.now(UTC).isoformat(),
                             accounting_complete=(
                                 "checkpoint_accounting_error" not in state
                                 and state["cost"]["optimizer_steps_started"]
                                 == state["cost"]["optimizer_steps_completed"]
                             ))
                training_seconds = state["seconds"]["training"]
                state["speed"] = {
                    "completed_input_tokens_per_training_second": (
                        state["cost"]["completed_training_input_tokens"] / training_seconds
                        if training_seconds else None
                    ),
                    "completed_supervised_tokens_per_training_second": (
                        state["cost"]["completed_training_supervised_tokens"] / training_seconds
                        if training_seconds else None
                    ),
                }
                state["run_accounting"] = _run_accounting(attempts, state)
                atomic_json(attempt / "status.json", state)
                atomic_json(output / "status.json", state)
                _fsync_directory(attempt)
                _fsync_directory(output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    registration = commands.add_parser("prepare", allow_abbrev=False)
    registration.add_argument("--assets", type=Path, required=True)
    registration.add_argument("--policy", type=Path, required=True)
    registration.add_argument("--dataset", type=Path, required=True)
    registration.add_argument("--data-manifest", type=Path, required=True)
    registration.add_argument("--data-manifest-sha256", required=True)
    registration.add_argument("--run-id", required=True)
    registration.add_argument("--output", type=Path, required=True)
    registration.add_argument("--max-length", type=int, choices=MAX_LENGTH_CHOICES, default=2048)
    registration.add_argument("--learning-rate", type=float, choices=LEARNING_RATE_CHOICES,
                              default=RECIPE["learning_rate"])
    registration.add_argument("--rank", type=int, choices=RANK_CHOICES, default=RECIPE["rank"])
    registration.add_argument("--updates", type=int, default=50)
    registration.add_argument("--checkpoint-every", type=int, default=10)
    registration.add_argument("--max-runtime-seconds", type=int, default=7200)
    for name in ("enqueue", "wait", "execute"):
        command = commands.add_parser(name, allow_abbrev=False)
        command.add_argument("--plan", type=Path, required=True)
        command.add_argument("--plan-sha256", required=True)
        command.add_argument("--attempt-id", default="initial")
        command.add_argument("--resume", type=Path)
        command.add_argument("--resume-sha256")
    worker = commands.add_parser("_encode", allow_abbrev=False, help=argparse.SUPPRESS)
    worker.add_argument("--spec", type=Path, required=True)
    worker.add_argument("--spec-sha256", required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        prepare(args)
    elif args.command == "_encode":
        encode_worker(args.spec, args.spec_sha256)
    else:
        operation = {"enqueue": enqueue, "wait": wait_for_job, "execute": execute}[args.command]
        result = operation(
            args.plan, args.plan_sha256, attempt_id=args.attempt_id,
            resume=args.resume, resume_sha=args.resume_sha256,
        )
        if args.command == "wait":
            return result
    return 0


if __name__ == "__main__":
    def interrupted(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    sys.exit(main())
