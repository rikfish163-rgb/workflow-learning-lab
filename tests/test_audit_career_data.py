"""Real exporter/worker CPU fixtures verify the audit harness, without LLM measurements."""

import copy
import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from types import SimpleNamespace

import pytest

from scripts import audit_career_data as audit
from scripts import export_career_sft as exporter
from scripts.career_9b_sft import PLAN_SCHEMA, encode_rows
from scripts.inspect_training_assets import file_sha256
from wll.benchmark import build_plan, run_benchmark
from wll.prompt_context import CONTEXT_POLICY, prepare_observations
from wll.protocol import fingerprint
from wll.storage import atomic_json
from wll.ticket_suite import suite_registration, suite_tasks
from wll.ticket_workflow import (
    TicketDemoModel,
    TicketEnvironment,
    calibration_registration,
    calibration_tasks,
)


class ByteTokenizer:
    """Deterministic nonthinking byte tokens expose full prompt/target boundaries."""

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt,
                            enable_thinking, return_dict=False):
        assert enable_thinking is False and return_dict is False
        history = messages if add_generation_prompt else messages[:-1]
        text = "".join(f"<{message['role']}>{message['content']}</{message['role']}>"
                       for message in history)
        text += "<assistant><think></think>"
        if not add_generation_prompt:
            text += messages[-1]["content"] + "</assistant>"
        return list(text.encode()) if tokenize else text

    def __call__(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return {"input_ids": list(text.encode())}


class FixtureModel(TicketDemoModel):
    # Collector attestations exercise real-model schema paths using a CPU test double.
    backend = {
        "model_repo": "Qwen/Qwen3.5-9B", "plan_sha256": "a" * 64,
        "gpu_uuid": "CPU-audit-fixture", "purpose": "synthetic_cpu_harness",
    }


class ContextFixtureModel(FixtureModel):
    context_policy = CONTEXT_POLICY
    context_tokens = 200_000

    def _next_action(self, history, customer, subject, patch):
        if len(history) == 1:
            return history[0][0]
        return super()._next_action(history, customer, subject, patch)

    def generate(self, messages, seed):
        result = super().generate(messages, seed)

        def count(values):
            return sum(len(message["content"].encode()) for message in values)

        prepared, receipt, tokens = prepare_observations(
            messages, count, self.context_tokens - self.max_tokens,
        )
        receipt.update({
            "policy": CONTEXT_POLICY, "raw_prompt_tokens": count(messages),
            "prepared_prompt_tokens": tokens, "context_tokens": self.context_tokens,
            "reserved_generation_tokens": self.max_tokens,
            "messages_sha256": fingerprint(prepared),
        })
        return {**result, "prompt_tokens": tokens, "context_preparation": receipt}


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                    encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text())


def rows_at(bundle):
    return [json.loads(line) for line in (bundle / "rows.jsonl").read_text().splitlines()]


def replace_rows(bundle, rows):
    write_rows(bundle / "rows.jsonl", rows)
    manifest = read_json(bundle / "data-manifest.json")
    manifest.update(row_count=len(rows), rows_sha256=fingerprint(rows),
                    dataset_sha256=file_sha256(bundle / "rows.jsonl"))
    atomic_json(bundle / "data-manifest.json", manifest)


def replace_evidence(bundle, evidence):
    atomic_json(bundle / "replay-evidence.json", evidence)
    digest = file_sha256(bundle / "replay-evidence.json")
    for filename in ("data-manifest.json", "replay-proof.json"):
        value = read_json(bundle / filename)
        value["replay_evidence_sha256"] = digest
        atomic_json(bundle / filename, value)


def collect_and_export(root, *, tasks=None, seeds=(17,), registration=None, model=None):
    tasks = list(calibration_tasks()) if tasks is None else list(tasks)
    registration = registration or calibration_registration()
    model = model or FixtureModel()
    suite = registration.get("schema_version") == "wll-ticket-suite-v1"
    if suite:
        partitions = registration["partitions"]
        scopes = {
            "allowed_train_scenarios": partitions["train"]["scenario_ids"],
            "excluded_dev_scenarios": partitions["dev"]["scenario_ids"],
            "excluded_test_scenarios": partitions["test"]["scenario_ids"],
        }
    else:
        scopes = {
            "allowed_train_scenarios": sorted({task.scenario_id for task in tasks}),
            "excluded_dev_scenarios": ["audit-dev"], "excluded_test_scenarios": ["audit-test"],
        }
    plan = build_plan(
        [task.task_id for task in tasks], model_id=model.model_id,
        environment_id=registration["environment_id"], expected_backend=model.backend,
        seeds=seeds, max_steps=24, temperature=model.temperature, request_timeout=model.timeout,
        prompt_version="ticket-json-v2",
        excluded_scenarios=scopes["excluded_dev_scenarios"] + scopes["excluded_test_scenarios"],
        context_management=(
            {"policy": model.context_policy, "context_tokens": model.context_tokens,
             "reserved_generation_tokens": model.max_tokens}
            if getattr(model, "context_policy", None) is not None else None
        ),
    )
    run = root / "run"
    configuration = dict(registration["budgets"])
    if suite:
        configuration["fixture"] = registration["fixture_override"]
    run_benchmark(plan, fingerprint(plan), tasks, model,
                  lambda task: TicketEnvironment(task, **configuration), output=run)
    split = {"task_ids": plan["task_ids"], "seeds": plan["seeds"], **scopes}
    if suite:
        split["suite_sha256"] = fingerprint(registration)
    environment, split_path, gpu = root / "environment.json", root / "split.json", root / "gpu.json"
    atomic_json(environment, registration)
    atomic_json(split_path, split)
    atomic_json(gpu, {
        "observed_process_seconds": 1, "plan_sha256": "a" * 64,
        "gpu": {"gpu_uuid": "CPU-audit-fixture"}, "status": "service_closed",
    })
    bundle = root / "export"
    exporter.export(run, environment, split_path, file_sha256(split_path), bundle, gpu_receipt=gpu)
    return {
        "root": root, "bundle": bundle, "source_run": run,
        "split_manifest_path": split_path, "environment_registration_path": environment,
        "gpu_receipt_path": gpu,
    }


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    return collect_and_export(tmp_path_factory.mktemp("audit-export"))


@pytest.fixture
def bundle(exported, tmp_path):
    result = tmp_path / "export"
    shutil.copytree(exported["bundle"], result)
    return result


def audit_bundle(bundle, **kwargs):
    return audit.audit_export(bundle, **kwargs)


def encoded_bundle(bundle, tmp_path, *, max_length=200_000):
    rows = rows_at(bundle)
    encoded, receipt = encode_rows(rows, ByteTokenizer(), max_length)
    encoded_path, receipt_path = tmp_path / "encoded.jsonl", tmp_path / "encoding-audit.json"
    write_rows(encoded_path, encoded)
    atomic_json(receipt_path, receipt)
    return encoded_path, receipt_path, encoded, receipt


def test_real_export_receipts_source_binding_and_aggregate_only_read_only_result(exported):
    paths = list(exported["root"].rglob("*"))
    before = {str(path.relative_to(exported["root"])): path.read_bytes()
              for path in paths if path.is_file()}
    result = audit_bundle(
        exported["bundle"],
        **{key: value for key, value in exported.items() if key.endswith("_path")},
        manifest_sha256=file_sha256(exported["bundle"] / "data-manifest.json"),
    )
    assert result["status"] == "passed" and result["failed_checks"] == []
    assert all(result["checks"][field] for field in (
        "dataset_contract", "actor_content_boundary", "replay_receipts",
        "replay_evidence_pin", "frozen_source", "frozen_split", "environment_registration",
        "source_gpu_receipt", "manifest_external_pin",
    ))
    assert result["diversity"]["episodes"]["represented_episodes"] == 8
    assert result["diversity"]["scenarios"]["distinct"] == 4
    assert result["diversity"]["scenarios"]["length_selection"] is None
    assert result["diversity"]["actions"]["public_tool_length_selection"] is None
    assert result["diversity"]["sources"]["distinct_models"] == 1
    assert result["checks"]["nonthinking_prefix"] is None
    assert result["checks"]["all_raw_causal_targets"] is None
    assert result["source_cost"]["replay_episodes"] == 8
    assert result["source_cost"]["replay_validation_calls"] == 8
    assert result["source_cost"]["dataset_validation_calls"] == 1
    rendered = json.dumps(result)
    assert str(exported["root"]) not in rendered
    for row in rows_at(exported["bundle"]):
        for message in row["messages"]:
            assert json.dumps(message["content"]) not in rendered
    after = {str(path.relative_to(exported["root"])): path.read_bytes()
             for path in exported["root"].rglob("*") if path.is_file()}
    assert before == after


@pytest.mark.parametrize("mutation", ["dataset_sha", "scope", "pin", "episode_branch"])
def test_manifest_failures_are_detected_with_real_rows(bundle, mutation):
    manifest = read_json(bundle / "data-manifest.json")
    kwargs = {}
    if mutation == "dataset_sha":
        manifest["dataset_sha256"] = "f" * 64
    elif mutation == "scope":
        manifest["excluded_test_scenarios"].append(manifest["allowed_train_scenarios"][0])
    elif mutation == "pin":
        kwargs["manifest_sha256"] = "f" * 64
    else:
        manifest["episodes"][0]["branch"] = "recovery"
    atomic_json(bundle / "data-manifest.json", manifest)
    result = audit_bundle(bundle, **kwargs)
    assert result["status"] == "failed"
    expected = "manifest_external_pin" if mutation == "pin" else "dataset_contract"
    assert expected in result["failed_checks"]


@pytest.mark.parametrize("location", ["target", "observation", "instruction", "supervisor", "metadata"])
def test_verifier_payloads_are_rejected_even_after_repinning_rows(bundle, location):
    rows = rows_at(bundle)
    row = next(row for row in rows if row["step_index"] > 0)
    sentinel = "private-evaluation-sentinel-8472"
    payload = {"eval_goal": sentinel, "assertions": [sentinel]}
    if location == "target":
        action = json.loads(row["messages"][-1]["content"])
        action["arguments"].update(payload)
        row["messages"][-1]["content"] = json.dumps(action)
    elif location == "observation":
        reply = json.loads(row["messages"][3]["content"])
        reply["result"].update(payload)
        row["messages"][3]["content"] = json.dumps(reply)
    elif location == "instruction":
        supervisor, _, _ = row["messages"][1]["content"].partition("\nTask: ")
        row["messages"][1]["content"] = supervisor + "\nTask: " + json.dumps(payload)
    elif location == "supervisor":
        supervisor, _, instruction = row["messages"][1]["content"].partition("\nTask: ")
        public = json.loads(supervisor.removeprefix("Supervisor: "))
        public.update(payload)
        row["messages"][1]["content"] = "Supervisor: " + json.dumps(public) + "\nTask: " + instruction
    else:
        manifest = read_json(bundle / "data-manifest.json")
        manifest["episodes"][0].update(payload)
        atomic_json(bundle / "data-manifest.json", manifest)
    replace_rows(bundle, rows)
    result = audit_bundle(bundle)
    assert result["status"] == "failed"
    assert "actor_content_boundary" in result["failed_checks"]
    assert sentinel not in json.dumps(result)


def test_rejected_historical_action_cannot_hide_verifier_payload(bundle):
    rows = rows_at(bundle)
    row = next(row for row in rows if row["step_index"] > 0)
    action = json.loads(row["messages"][2]["content"])
    action["eval_goal"] = "private-rejected-action-sentinel"
    row["messages"][2]["content"] = json.dumps(action)
    replace_rows(bundle, rows)
    result = audit_bundle(bundle, tokenizer=ByteTokenizer())
    assert "actor_content_boundary" in result["failed_checks"]
    assert "tokenizer_reencoding" not in result["checks"]
    assert "private-rejected-action-sentinel" not in json.dumps(result)


@pytest.mark.parametrize("target", [
    {"name": [], "arguments": {}}, {"name": "finish", "arguments": []},
])
def test_invalid_target_envelope_types_produce_aggregate_failure(bundle, target):
    rows = rows_at(bundle)
    rows[-1]["messages"][-1]["content"] = json.dumps(target)
    replace_rows(bundle, rows)
    result = audit_bundle(bundle)
    assert "actor_content_boundary" in result["failed_checks"]
    assert result["diversity"]["actions"]["invalid_targets"] == 1


def test_repeated_target_text_is_distinct_from_full_row_duplication(exported):
    result = audit_bundle(exported["bundle"])
    duplicates = result["diversity"]["duplicates"]
    assert duplicates["full_history_and_target"]["excess_rows"] == 0
    assert duplicates["repeated_target_text"]["excess_rows"] > 0
    assert duplicates["repeated_target_distinct_context_excess_rows"] > 0


def test_true_full_history_duplicates_from_independent_seed_episodes(tmp_path):
    source = collect_and_export(tmp_path, tasks=calibration_tasks()[:1], seeds=(17, 29))
    result = audit_bundle(source["bundle"])
    assert result["status"] == "passed"
    duplicates = result["diversity"]["duplicates"]
    count = len(rows_at(source["bundle"]))
    assert duplicates["full_history_and_target"]["excess_rows"] == count // 2
    assert duplicates["full_history_and_target"]["rows_in_duplicate_groups"] == count
    assert result["diversity"]["episodes"]["represented_episodes"] == 2
    assert result["diversity"]["episodes"]["distinct_task_seed_pairs"] == 2


def test_duplicate_episode_action_identity_fails_without_deduplicating(bundle):
    rows = rows_at(bundle)
    rows.append(copy.deepcopy(rows[-1]))
    replace_rows(bundle, rows)
    before = (bundle / "rows.jsonl").read_bytes()
    result = audit_bundle(bundle)
    assert "dataset_contract" in result["failed_checks"]
    assert result["diversity"]["duplicates"]["full_history_and_target"]["excess_rows"] == 1
    assert (bundle / "rows.jsonl").read_bytes() == before


@pytest.mark.parametrize("mutation", ["proof_equality", "cost_total", "independent_success",
                                   "observations", "evidence_hash", "missing_evidence", "identity",
                                   "execution_index", "boolean_count"])
def test_replay_receipt_mutations_fail(bundle, mutation):
    manifest = read_json(bundle / "data-manifest.json")
    proof = read_json(bundle / "replay-proof.json")
    evidence = read_json(bundle / "replay-evidence.json")
    expected = "replay_receipts"
    if mutation == "proof_equality":
        proof["observation_equality"] = False
        atomic_json(bundle / "replay-proof.json", proof)
    elif mutation == "cost_total":
        evidence["source_cost"]["replay_tool_calls"] += 1
        manifest["source_cost"] = evidence["source_cost"]
        atomic_json(bundle / "data-manifest.json", manifest)
        replace_evidence(bundle, evidence)
    elif mutation == "independent_success":
        evidence["attempts"][-1]["independent_success"] = False
        replace_evidence(bundle, evidence)
    elif mutation == "observations":
        evidence["attempts"][-1]["observations_checked"] -= 1
        replace_evidence(bundle, evidence)
    elif mutation == "execution_index":
        evidence["attempts"][-1]["events"][0]["execution_index"] = 99
        replace_evidence(bundle, evidence)
    elif mutation == "boolean_count":
        evidence["source_cost"]["replay_pending_executions"] = False
        manifest["source_cost"] = evidence["source_cost"]
        atomic_json(bundle / "data-manifest.json", manifest)
        replace_evidence(bundle, evidence)
    elif mutation == "evidence_hash":
        evidence["dataset_validation_seconds"] += 1
        atomic_json(bundle / "replay-evidence.json", evidence)
        expected = "replay_evidence_pin"
    elif mutation == "missing_evidence":
        (bundle / "replay-evidence.json").unlink()
    else:
        proof["source_identity"]["backend_sha256"] = "e" * 64
        atomic_json(bundle / "replay-proof.json", proof)
    result = audit_bundle(bundle)
    assert result["status"] == "failed" and expected in result["failed_checks"]


@pytest.mark.parametrize(("field", "value"), [
    ("allowed_train_scenarios", None), ("excluded_test_scenarios", {}), ("source_identity", []),
    ("source_cost", None),
])
def test_malformed_manifest_values_fail_with_safe_aggregate_output(bundle, field, value):
    manifest = read_json(bundle / "data-manifest.json")
    manifest[field] = value
    atomic_json(bundle / "data-manifest.json", manifest)
    result = audit_bundle(bundle)
    assert result["status"] == "failed"
    assert json.dumps(result, allow_nan=False)


def test_frozen_source_content_change_is_detected_before_reencoding(bundle, exported, tmp_path):
    run = tmp_path / "source"
    shutil.copytree(exported["source_run"], run)
    plan = read_json(run / "plan.json")
    plan["budget"]["max_tokens"] += 1
    atomic_json(run / "plan.json", plan)
    result = audit_bundle(bundle, source_run=run)
    assert "frozen_source" in result["failed_checks"]


def test_hash_repaired_actor_history_still_differs_from_frozen_source(bundle):
    rows = rows_at(bundle)
    row = next(row for row in rows if row["step_index"] > 0)
    row["messages"][3]["content"] = '{"ok":true,"result":{"business_value":"changed-public-data"}}'
    replace_rows(bundle, rows)
    result = audit_bundle(bundle)
    assert result["checks"]["dataset_contract"] is True
    assert result["checks"]["actor_content_boundary"] is True
    assert "frozen_source" in result["failed_checks"]


def test_reference_context_is_recognized_and_keeps_source_provenance_required(bundle):
    from wll.prompt_context import compact_observations

    rows = rows_at(bundle)
    for row in rows:
        row["messages"] = compact_observations(row["messages"][:-1])[0] + [row["messages"][-1]]
    replace_rows(bundle, rows)
    result = audit_bundle(bundle)
    assert result["checks"]["actor_content_boundary"] is True
    assert "frozen_source" in result["failed_checks"]
    reply = next(row for row in rows if row["step_index"] > 0)["messages"][3]
    value = json.loads(reply["content"])
    value["value"]["eval_goal"] = "private-verifier-sentinel-in-reference-context"
    reply["content"] = json.dumps(value)
    replace_rows(bundle, rows)
    result = audit_bundle(bundle)
    assert "actor_content_boundary" in result["failed_checks"]
    assert "private-verifier-sentinel-in-reference-context" not in json.dumps(result)


def test_context_prepared_export_counts_document_sources_once_and_preserves_provenance(tmp_path):
    exported = collect_and_export(
        tmp_path, tasks=calibration_tasks()[:1], model=ContextFixtureModel(),
    )
    rows = rows_at(exported["bundle"])
    citation_ids = set()
    references = 0
    for row in rows:
        for message in row["messages"][3:-1:2]:
            envelope = json.loads(message["content"])
            references += "observation_ref" in envelope
            for hit in envelope.get("value", {}).get("result", {}).get("hits", []):
                citation_ids.add((hit["source"], hit["doc_id"], hit["version"]))
    assert len(citation_ids) == 3 and references > 0
    result = audit_bundle(exported["bundle"], source_run=exported["source_run"])
    assert result["status"] == "passed" and result["checks"]["frozen_source"] is True
    assert result["diversity"]["sources"]["distinct_document_sources"] == len(citation_ids)
    rendered = json.dumps(result)
    assert all(source not in rendered and doc_id not in rendered
               for source, doc_id, _ in citation_ids)


def test_nonthinking_reencoding_checks_all_rows_and_causal_target_distributions(bundle, tmp_path):
    encoded_path, receipt_path, encoded, receipt = encoded_bundle(bundle, tmp_path)
    result = audit_bundle(bundle, encoded_path=encoded_path, encoding_audit_path=receipt_path,
                          tokenizer=ByteTokenizer())
    assert result["status"] == "passed"
    assert all(result["checks"][key] for key in (
        "token_masks", "all_raw_causal_targets", "nonthinking_prefix",
        "encoding_accounting", "encoded_exact_reencoding", "encoding_receipt_exact_reencoding",
    ))
    count = len(rows_at(bundle))
    distribution = result["tokens"]["all_rows"]
    assert distribution["input_tokens"]["count"] == count
    assert distribution["input_tokens"]["total"] == receipt["audited_input_tokens"]
    assert distribution["supervised_tokens"]["total"] == sum(
        sum(label != -100 for label in row["labels"][1:]) for row in encoded
    )
    assert distribution["input_tokens"]["p95"] >= distribution["input_tokens"]["p50"]


@pytest.mark.parametrize("mutation", ["zero_targets", "history_label", "gap", "attention",
                                   "length", "boolean_token", "wrong_target"])
def test_every_encoded_row_requires_valid_causal_mask_including_last_row(bundle, tmp_path, mutation):
    encoded_path, receipt_path, encoded, _ = encoded_bundle(bundle, tmp_path)
    last = encoded[-1]
    first_target = next(index for index, label in enumerate(last["labels"]) if label != -100)
    if mutation == "zero_targets":
        last["labels"] = [-100] * len(last["labels"])
    elif mutation == "history_label":
        last["labels"][0] = last["input_ids"][0]
    elif mutation == "gap":
        last["labels"][first_target + 1] = -100
    elif mutation == "attention":
        last["attention_mask"][-1] = 0
    elif mutation == "length":
        last["attention_mask"].pop()
    elif mutation == "boolean_token":
        last["input_ids"][0] = True
    else:
        last["labels"][-1] += 1
    write_rows(encoded_path, encoded)
    result = audit_bundle(bundle, encoded_path=encoded_path, encoding_audit_path=receipt_path)
    assert result["status"] == "failed"
    assert result["tokens"]["invalid_encoded_masks"] == 1
    assert "token_masks" in result["failed_checks"]


def test_structural_masks_cannot_verify_nonthinking_prefix_or_token_semantics(bundle, tmp_path):
    encoded_path, receipt_path, encoded, _ = encoded_bundle(bundle, tmp_path)
    encoded[-1]["input_ids"][1] += 1
    write_rows(encoded_path, encoded)
    saved = audit_bundle(bundle, encoded_path=encoded_path, encoding_audit_path=receipt_path)
    assert saved["status"] == "passed"
    assert saved["checks"]["token_masks"] is True
    assert saved["checks"]["nonthinking_prefix"] is None
    assert saved["tokens"]["nonthinking_prefix_receipt_attested"] is True
    regenerated = audit_bundle(bundle, encoded_path=encoded_path, encoding_audit_path=receipt_path,
                               tokenizer=ByteTokenizer())
    assert "encoded_exact_reencoding" in regenerated["failed_checks"]


@pytest.mark.parametrize("mutation", ["source_hash", "source_index", "token_count", "skip_flag",
                                   "empty_supervision", "total"])
def test_saved_encoding_receipt_reconciles_each_source_row(bundle, tmp_path, mutation):
    encoded_path, receipt_path, _, receipt = encoded_bundle(bundle, tmp_path)
    last = receipt["rows"][-1]
    if mutation == "source_hash":
        last["source_row_sha256"] = "b" * 64
    elif mutation == "source_index":
        last["source_row_index"] = 0
    elif mutation == "token_count":
        last["input_tokens"] += 1
    elif mutation == "skip_flag":
        last["skipped"] = True
    elif mutation == "empty_supervision":
        last["supervised_tokens"] = 0
    else:
        receipt["audited_input_tokens"] += 1
    atomic_json(receipt_path, receipt)
    result = audit_bundle(bundle, encoded_path=encoded_path, encoding_audit_path=receipt_path)
    assert "encoding_accounting" in result["failed_checks"]
    assert result["diversity"]["actions"]["public_tool_length_selection"] is None
    assert result["diversity"]["scenarios"]["length_selection"] is None


def test_overlength_and_exact_limit_rows_keep_all_raw_target_accounting(bundle, tmp_path):
    _, _, _, unbounded = encoded_bundle(bundle, tmp_path)
    limit = min(row["input_tokens"] for row in unbounded["rows"])
    encoded_path, receipt_path, _, receipt = encoded_bundle(bundle, tmp_path, max_length=limit)
    saved = audit_bundle(bundle, encoded_path=encoded_path, encoding_audit_path=receipt_path)
    assert saved["status"] == "passed"
    assert saved["checks"]["encoded_source_alignment"] is True
    assert saved["tokens"]["measurement_source"] == "encoding_receipt"
    tools = saved["diversity"]["actions"]["public_tool_length_selection"]
    assert tools["document_search"]["kept_rows"] == 1
    assert tools["document_search"]["skipped_overlength_rows"] == 7
    assert tools["document_search"]["min_context_tokens_for_one_row"] == limit
    for name in ("ticket_update", "ticket_readback"):
        assert tools[name]["kept_rows"] == 0
        assert tools[name]["skipped_overlength_rows"] == 10

    lengths = {}
    for row, record in zip(rows_at(bundle), unbounded["rows"], strict=True):
        name = json.loads(row["messages"][-1]["content"])["name"]
        lengths.setdefault(name, []).append(record["input_tokens"])
    assert tools.keys() == lengths.keys()
    for name, full_lengths in lengths.items():
        assert tools[name]["min_context_tokens_for_one_row"] == min(full_lengths)
        assert tools[name]["min_context_tokens_for_all_rows"] == max(full_lengths)
    assert saved["diversity"]["scenarios"]["length_selection"] == [
        {"kept_rows": 0, "skipped_overlength_rows": 12},
        {"kept_rows": 0, "skipped_overlength_rows": 12},
        {"kept_rows": 0, "skipped_overlength_rows": 13},
        {"kept_rows": 1, "skipped_overlength_rows": 17},
    ]

    result = audit_bundle(bundle, encoded_path=encoded_path, encoding_audit_path=receipt_path,
                          tokenizer=ByteTokenizer(), max_length=limit)
    assert result["status"] == "passed"
    assert result["diversity"] == saved["diversity"]
    tokens = result["tokens"]
    assert tokens["kept_rows"]["input_tokens"]["maximum"] == limit
    assert tokens["skipped_rows"]["input_tokens"]["minimum"] > limit
    assert result["checks"]["all_raw_causal_targets"] is True
    for field in ("input_tokens", "supervised_tokens"):
        assert tokens["all_rows"][field]["total"] == (
            tokens["kept_rows"][field]["total"] + tokens["skipped_rows"][field]["total"]
        )
    assert receipt["skipped_overlength_rows"] > 0


def test_all_overlength_rows_still_require_causal_targets_and_prefix_checks(bundle, tmp_path):
    encoded_path, receipt_path, encoded, _ = encoded_bundle(bundle, tmp_path, max_length=2)
    assert encoded == []
    result = audit_bundle(bundle, encoded_path=encoded_path, encoding_audit_path=receipt_path,
                          tokenizer=ByteTokenizer(), max_length=2)
    assert result["status"] == "passed"
    assert result["checks"]["all_raw_causal_targets"] is True
    assert result["tokens"]["kept_rows"]["input_tokens"]["count"] == 0
    assert result["tokens"]["all_rows"]["supervised_tokens"]["minimum"] > 0


def test_template_mismatch_is_a_failure_even_when_all_rows_are_overlength(bundle):
    class MismatchTokenizer(ByteTokenizer):
        def __call__(self, text, *, add_special_tokens):
            result = super().__call__(text, add_special_tokens=add_special_tokens)
            result["input_ids"][0] += 1
            return result

    result = audit_bundle(bundle, tokenizer=MismatchTokenizer(), max_length=2)
    assert "tokenizer_reencoding" in result["failed_checks"]
    assert result["checks"]["all_raw_causal_targets"] is None


def test_optional_tokenizer_path_loads_local_assets_lazily(bundle, tmp_path, monkeypatch):
    calls = []

    def load(path, **kwargs):
        calls.append((path, kwargs))
        return ByteTokenizer()

    monkeypatch.setitem(
        sys.modules, "transformers",
        SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=load)),
    )
    result = audit_bundle(bundle, tokenizer_path=tmp_path)
    assert result["status"] == "passed" and result["checks"]["nonthinking_prefix"] is True
    assert calls == [(tmp_path, {"local_files_only": True, "trust_remote_code": False})]


def test_legacy_40_row_snapshot_preserves_missing_detailed_evidence_as_unknown(bundle):
    # Derive a legacy-shaped fixture from actual exported rows. This is not the historical LLM data.
    rows = rows_at(bundle)[:40]
    assert len(rows) == 40
    replace_rows(bundle, rows)
    manifest = read_json(bundle / "data-manifest.json")
    proof = read_json(bundle / "replay-proof.json")
    for value in (manifest, proof):
        value.pop("replay_evidence_sha256")
        value.pop("source_identity")
    atomic_json(bundle / "data-manifest.json", manifest)
    atomic_json(bundle / "replay-proof.json", proof)
    (bundle / "replay-evidence.json").unlink()
    result = audit_bundle(bundle)
    assert result["status"] == "passed"
    assert result["diversity"]["rows_analyzed"] == 40
    assert result["replay_detail_available"] is False
    assert result["checks"]["replay_evidence_pin"] is None
    assert result["checks"]["frozen_source"] is None
    assert result["checks"]["nonthinking_prefix"] is None


def test_frozen_task_membership_is_checked_when_source_run_is_unavailable(bundle, exported, tmp_path):
    for filename in ("data-manifest.json", "replay-proof.json"):
        value = read_json(bundle / filename)
        value.pop("source_identity")
        value.pop("replay_evidence_sha256")
        atomic_json(bundle / filename, value)
    (bundle / "replay-evidence.json").unlink()
    split = read_json(exported["split_manifest_path"])
    split["task_ids"].pop()
    split_path = tmp_path / "changed-selection.json"
    atomic_json(split_path, split)
    manifest = read_json(bundle / "data-manifest.json")
    manifest["split_manifest_sha256"] = file_sha256(split_path)
    atomic_json(bundle / "data-manifest.json", manifest)
    result = audit_bundle(bundle, split_manifest_path=split_path)
    assert result["checks"]["frozen_source"] is None
    assert result["checks"]["frozen_split_pin"] is True
    assert "frozen_split" in result["failed_checks"]


def test_frozen_suite_48_task_subset_keeps_full_scope_and_source_failure_costs(tmp_path):
    registration = suite_registration()
    counts = Counter()
    selected = []
    for task in suite_tasks("train"):
        if counts[task.scenario_id] < 6:
            selected.append(task)
            counts[task.scenario_id] += 1
    assert len(selected) == 48 and len(counts) == 8
    # The CPU model supports a subset of public requests. All other attempts remain in source cost.
    source = collect_and_export(tmp_path, tasks=selected, registration=registration)
    result = audit_bundle(
        source["bundle"], split_manifest_path=source["split_manifest_path"],
        environment_registration_path=source["environment_registration_path"],
    )
    assert result["status"] == "passed"
    assert result["checks"]["frozen_split"] is True
    assert result["source_cost"]["all_scheduled"] == 48
    assert result["source_cost"]["source_infrastructure_errors"] > 0
    assert result["source_cost"]["replay_episodes"] < 48
    assert result["source_cost"]["benchmark"]["generation_failures"] > 0
    assert len(registration["partitions"]["train"]["task_ids"]) == 96
    split = read_json(source["split_manifest_path"])
    split["task_ids"][0] = registration["partitions"]["dev"]["task_ids"][0]
    atomic_json(source["split_manifest_path"], split)
    rejected = audit_bundle(
        source["bundle"], split_manifest_path=source["split_manifest_path"],
        environment_registration_path=source["environment_registration_path"],
    )
    assert "frozen_split" in rejected["failed_checks"]
    assert "frozen_split_pin" in rejected["failed_checks"]


def test_training_plan_binds_encoded_rows_receipt_and_recipe(bundle, tmp_path):
    encoded_path, receipt_path, encoded, receipt = encoded_bundle(bundle, tmp_path)
    manifest_path = bundle / "data-manifest.json"
    manifest = read_json(manifest_path)
    spec = {
        "dataset_sha256": file_sha256(bundle / "rows.jsonl"),
        "data_manifest_sha256": file_sha256(manifest_path),
        "encoded_path": str(encoded_path), "audit_path": str(receipt_path),
        "recipe": {"max_length": receipt["max_length"], "enable_thinking": False},
    }
    spec_path = tmp_path / "encoding-spec.json"
    atomic_json(spec_path, spec)
    plan = {
        **spec, "schema_version": PLAN_SCHEMA, "rows_sha256": manifest["rows_sha256"],
        "source_cost": manifest["source_cost"],
        "encoded_sha256": file_sha256(encoded_path), "audit_sha256": file_sha256(receipt_path),
        "encoding_spec_path": str(spec_path), "encoding_spec_sha256": file_sha256(spec_path),
        "encoded_lengths": [
            {"input_tokens": len(row["input_ids"]),
             "supervised_tokens": sum(label != -100 for label in row["labels"][1:])}
            for row in encoded
        ],
    }
    plan_path = tmp_path / "training-plan.json"
    atomic_json(plan_path, plan)
    result = audit_bundle(bundle, training_plan_path=plan_path,
                          training_plan_sha256=file_sha256(plan_path))
    assert result["status"] == "passed"
    assert result["checks"]["training_plan_external_pin"] is True
    assert result["checks"]["training_encoded_lengths"] is True
    plan["recipe"]["enable_thinking"] = True
    atomic_json(plan_path, plan)
    rejected = audit_bundle(bundle, training_plan_path=plan_path,
                            training_plan_sha256=file_sha256(plan_path))
    assert "training_plan" in rejected["failed_checks"]


def test_cli_module_is_stdlib_lazy_and_returns_safe_nonzero_failures(bundle):
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run(
        [sys.executable, "-B", "-m", "scripts.audit_career_data", "--rows", str(bundle)],
        capture_output=True, text=True, env=environment, check=False,
    )
    assert result.returncode == 0
    assert json.loads(result.stdout)["status"] == "passed"
    manifest_path = bundle / "data-manifest.json"
    manifest = read_json(manifest_path)
    manifest["episodes"][0]["assertions"] = ["private-cli-sentinel-5910"]
    atomic_json(manifest_path, manifest)
    result = subprocess.run(
        [sys.executable, "-B", "-m", "scripts.audit_career_data", "--rows", str(bundle)],
        capture_output=True, text=True, env=environment, check=False,
    )
    assert result.returncode == 1
    assert "private-cli-sentinel-5910" not in result.stdout + result.stderr
    assert json.loads(result.stdout)["status"] == "failed"
    code = """
import sys
from scripts.audit_career_data import main

assert all(name not in sys.modules for name in ('torch', 'transformers', 'peft', 'bitsandbytes'))
main(['--help'])
"""
    startup = subprocess.run([sys.executable, "-B", "-S", "-c", code],
                             capture_output=True, text=True, env=environment, check=False)
    assert startup.returncode == 0 and "--tokenizer-path" in startup.stdout
