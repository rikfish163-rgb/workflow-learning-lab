"""CPU-only synthetic fixtures verify registration and training harness contracts."""

import argparse
import copy
import fcntl
import importlib.util
import json
import math
import random
import subprocess
import sys
import weakref
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import career_9b_sft as sft
from scripts.inspect_training_assets import file_identity, file_sha256
from wll.protocol import fingerprint


class Tokenizer:
    """Byte tokens expose every prompt/target boundary without model dependencies."""

    def __init__(self):
        self.options = []

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt,
                            enable_thinking, return_dict=False):
        assert enable_thinking is False
        assert return_dict is False
        self.options.append(enable_thinking)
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


def source_row(index=0, *, step_index=0, instruction="Read the fixture ticket", target=None):
    messages = [
        {"role": "system", "content": "Return a JSON tool action."},
        {"role": "user", "content": instruction},
    ]
    for _ in range(step_index):
        messages.extend([
            {"role": "assistant", "content": '{"name":"ticket_get","arguments":{}}'},
            {"role": "user", "content": '{"ok":false,"error_type":"ToolDispatchError"}'},
        ])
    messages.append({
        "role": "assistant", "content": (
            '{"name":"ticket_get","arguments":{"ticket_id":"fixture"}}' if target is None else target
        ),
    })
    return {
        "messages": messages, "target_role": "assistant", "task_id": f"fixture-train_{index}",
        "scenario_id": "fixture-train", "split": "train", "source_model": "CPU-fixture-attestation",
        "source_experience_id": None, "source_episode_hash": fingerprint(["fixture-episode", index]),
        "step_index": step_index, "target_selection": "exclude_observed_errors_v2",
    }


def provenance(rows, dataset_sha):
    episodes = {}
    for row in rows:
        episodes[row["source_episode_hash"]] = {
            key: row[key] for key in (
                "source_episode_hash", "task_id", "scenario_id", "split", "source_model",
            )
        } | {
            "seed": 17, "branch": "first", "replayed_steps": 0, "success": True,
            "verified": True, "status": "complete", "cleanup_verified": True,
            "transport_failures": 0, "benchmark_plan_sha256": "1" * 64,
            "benchmark_report_sha256": "2" * 64, "backend_sha256": "3" * 64,
        }
    return {
        "schema_version": sft.DATA_SCHEMA, "dataset_sha256": dataset_sha,
        "rows_sha256": fingerprint(rows), "row_count": len(rows),
        "exporter": "wll.training.export_first_attempt_examples",
        "evidence_scope": "real_model", "environment_kind": "ticket_benchmark",
        "allowed_train_scenarios": ["fixture-train"],
        "excluded_dev_scenarios": ["fixture-dev"], "excluded_test_scenarios": ["fixture-test"],
        "split_manifest_sha256": "4" * 64, "splits_frozen_before_collection": True,
        "content_policy": dict(sft.CONTENT_POLICY), "episodes": list(episodes.values()),
        "source_cost": {
            "known_prompt_tokens": 12, "known_completion_tokens": 4,
            "observed_generation_seconds": 0.1, "observed_evaluation_seconds": 0.01,
            "known_failures": 1, "infrastructure_errors": 0, "replayed_steps": 0,
        },
    }


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(sft, "ROOT", tmp_path)
    monkeypatch.setattr(sft, "SOURCE_FILES", ("owned.py",))
    monkeypatch.setattr(sft, "PROJECT_GPU_LOCK", tmp_path / "fixture-project.lock")
    (tmp_path / "owned.py").write_text("# CPU fixture source binding\n")
    model = tmp_path / "model"
    model.mkdir()
    files = {}
    for name in (
        "config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
        "model.safetensors.index.json", "weight-source.json", "model-00001.safetensors",
    ):
        path = model / name
        path.write_bytes(b"CPU fixture asset")
        files[name] = {**file_identity(path), "sha256": file_sha256(path)}
    software = {}
    for name in sft.PACKAGES:
        path = tmp_path / f"fixture-{name}.py"
        path.write_text("# CPU fixture package entry\n")
        software[name] = {
            "version": "fixture", "module_path": str(path), "module_sha256": file_sha256(path),
            "distribution_root": str(tmp_path),
        }
    assets = tmp_path / "assets.json"
    assets.write_text(json.dumps({
        "schema_version": 1,
        "model": {"repo": sft.MODEL_REPO, "revision": "fixture-revision",
                  "model_directory": str(model), "model_type": "qwen3_5",
                  "architectures": ["Qwen3_5ForConditionalGeneration"], "files": files},
        "environment": {"cuda_initialized": False,
                        "packages": {name: {key: entry[key] for key in ("version", "module_path")}
                                     for name, entry in software.items()}},
    }))
    software_receipt = {"python": sys.executable, "packages": software, "fixture": True}
    monkeypatch.setattr(sft, "software_snapshot", lambda assets: copy.deepcopy(software_receipt))
    config = tmp_path / "config"
    config.mkdir()
    policy = config / "gpu-policy.json"
    policy.write_text(json.dumps({
        "hostname": "amax", "gpu_index": 0, "gpu_uuid": "GPU-fixture",
        "allowed_gpus": {"0": "GPU-fixture"}, "idle_seconds": 180, "poll_seconds": 15,
        "max_poll_gap_seconds": 35, "max_used_mib": 128,
        "max_utilization_percent": 1, "minimum_free_mib": 22528,
    }))
    rows = [source_row(index) for index in range(9)]
    dataset = tmp_path / "rows.jsonl"
    dataset.write_text("".join(json.dumps(row) + "\n" for row in rows))
    manifest = tmp_path / "data-manifest.json"
    manifest.write_text(json.dumps(provenance(rows, file_sha256(dataset))))
    args = argparse.Namespace(
        assets=assets, policy=policy, dataset=dataset, data_manifest=manifest,
        data_manifest_sha256=file_sha256(manifest), run_id="fixture-sft-001",
        output=tmp_path / "plan.json", max_length=2048, updates=50,
        checkpoint_every=10, max_runtime_seconds=7200,
    )

    def cpu_encoder(spec_path, spec_sha):
        assert file_sha256(spec_path) == spec_sha
        spec = json.loads(spec_path.read_text())
        encoded, audit = sft.encode_rows(rows, Tokenizer(), spec["recipe"]["max_length"])
        with sft._exclusive_jsonl(spec["encoded_path"]) as stream:
            for row in encoded:
                sft._append(stream, row)
        sft._new_json(spec["audit_path"], {
            **audit, "encoding_seconds": 0.01, "cuda_initialized": False,
        })

    return SimpleNamespace(args=args, rows=rows, cpu_encoder=cpu_encoder, software=software_receipt)


@pytest.fixture
def diverse_inputs(inputs):
    actions = [
        ("finish", {}, 0), ("finish", {}, 0), ("finish", {}, 0),
        ("document_search", {"query": "x"}, 0),
        ("business_query", {"sql": "SELECT 1"}, 2200),
        ("ticket_get", {"ticket_id": "a"}, 900),
        ("ticket_update", {"status": "open"}, 3100),
        ("ticket_readback", {"request_id": "a"}, 2500),
        ("ticket_get", {"ticket_id": "b"}, 1200),
    ]
    inputs.rows[:] = [
        source_row(
            index, instruction="x" * length or "Read the fixture ticket",
            target=json.dumps({"name": name, "arguments": arguments}, separators=(",", ":")),
        )
        for index, (name, arguments, length) in enumerate(actions)
    ]
    inputs.args.max_length = 4096
    inputs.args.dataset.write_text("".join(json.dumps(row) + "\n" for row in inputs.rows))
    inputs.args.data_manifest.write_text(json.dumps(
        provenance(inputs.rows, file_sha256(inputs.args.dataset)),
    ))
    inputs.args.data_manifest_sha256 = file_sha256(inputs.args.data_manifest)
    return inputs


@pytest.fixture
def registered(inputs, request):
    variant = getattr(request, "param", None)
    if type(variant) is dict:
        vars(inputs.args).update(variant)
    sft.prepare(inputs.args, cpu_encoder=inputs.cpu_encoder)
    inputs.path = inputs.args.output
    if variant == "legacy":
        plan = json.loads(inputs.path.read_text())
        plan["recipe"]["calibration"] = {
            "samples": 3, "method": "teacher_forced_target_argmax",
            "loss_atol": 1e-6, "loss_rtol": 1e-5,
            "require_identical_predictions": True,
            "reload": "fresh_nf4_base_and_native_peft_adapter",
        }
        plan.pop("calibration_selection")
        plan["calibration_rows"] = sorted(range(len(plan["encoded_lengths"])), key=lambda index: (
            plan["encoded_lengths"][index]["supervised_tokens"],
            plan["encoded_lengths"][index]["input_tokens"], index,
        ))[:3]
        spec_path = Path(plan["encoding_spec_path"])
        spec = json.loads(spec_path.read_text())
        spec["recipe"] = copy.deepcopy(plan["recipe"])
        spec_path.write_text(json.dumps(spec))
        plan["encoding_spec_sha256"] = file_sha256(spec_path)
        inputs.path.write_text(json.dumps(plan))
    inputs.sha = file_sha256(inputs.path)
    inputs.plan, inputs.assets, inputs.encoded = sft.load_plan(inputs.path, inputs.sha)
    return inputs


def prepare_argv(args):
    return [
        "prepare", "--assets", str(args.assets), "--policy", str(args.policy),
        "--dataset", str(args.dataset), "--data-manifest", str(args.data_manifest),
        "--data-manifest-sha256", args.data_manifest_sha256,
        "--run-id", args.run_id, "--output", str(args.output),
    ]


def test_import_and_cli_help_keep_optional_dependencies_unimported():
    code = (
        "import sys\n"
        "from scripts import career_9b_sft\n"
        "for argv in (['--help'], ['prepare', '--help']):\n"
        "    try:\n"
        "        career_9b_sft.main(argv)\n"
        "    except SystemExit as error:\n"
        "        assert error.code == 0\n"
        "    assert not {'torch', 'transformers', 'peft', 'bitsandbytes'} & sys.modules.keys()\n"
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", code], cwd=Path(__file__).resolve().parents[1],
        capture_output=True, text=True, check=True,
    )
    for command in ("prepare", "enqueue", "wait", "execute"):
        assert command in result.stdout
    for option in ("--learning-rate", "--rank", "--updates"):
        assert option in result.stdout


@pytest.mark.parametrize("options", [
    {}, {"learning_rate": 5e-5}, {"rank": 8},
    {"learning_rate": 5e-5, "rank": 8, "updates": 100},
], ids=["default", "lower-learning-rate", "lower-rank", "combined-upper-budget"])
def test_prepare_cli_freezes_candidate_settings_in_plan_encoding_and_schedule(
    inputs, monkeypatch, options,
):
    original_recipe = copy.deepcopy(sft.RECIPE)
    monkeypatch.setattr(sft, "_encode_subprocess", inputs.cpu_encoder)
    argv = prepare_argv(inputs.args)
    for name, value in options.items():
        argv.extend(["--" + name.replace("_", "-"), str(value)])
    assert sft.main(argv) == 0
    plan_bytes = inputs.args.output.read_bytes()
    plan, _, encoded = sft.load_plan(inputs.args.output, file_sha256(inputs.args.output))
    recipe = {
        **sft.RECIPE, **options, "alpha": 2 * options.get("rank", sft.RECIPE["rank"]),
        "updates": options.get("updates", 50), "checkpoint_every": 10,
    }
    assert plan["recipe"] == recipe
    assert json.loads(Path(plan["encoding_spec_path"]).read_text())["recipe"] == recipe
    assert plan["schedule"] == sft.make_schedule(
        len(encoded), recipe["updates"], recipe["gradient_accumulation"], recipe["seed"],
    )
    assert len(plan["schedule"]) == recipe["updates"]
    assert [len(group["rows"]) for group in plan["schedule"][:4]] == [8, 1, 8, 1]
    assert sft.cursor_for(plan, recipe["updates"])["next_epoch"] is None
    assert sft.checkpoint_bindings(plan, file_sha256(inputs.args.output))["recipe_sha256"] == (
        fingerprint(recipe)
    )
    assert inputs.args.output.read_bytes() == plan_bytes
    assert sft.RECIPE == original_recipe
    assert not {"torch", "transformers", "peft", "bitsandbytes"} & sys.modules.keys()


@pytest.mark.parametrize(("field", "value"), [
    ("learning_rate", float("nan")), ("learning_rate", float("inf")),
    ("learning_rate", -float("inf")), ("learning_rate", 0), ("learning_rate", -5e-5),
    ("learning_rate", 1e-3), ("learning_rate", 1e-5), ("learning_rate", True),
    pytest.param("learning_rate", 10**400, id="learning_rate-oversized-int"),
    ("learning_rate", "5e-5"), ("learning_rate", None),
    ("rank", 0), ("rank", -8), ("rank", 4), ("rank", 32),
    ("rank", 8.0), ("rank", True), ("rank", "8"), ("rank", None),
])
def test_invalid_candidate_settings_fail_before_cpu_encoding(inputs, field, value):
    setattr(inputs.args, field, value)
    with pytest.raises(ValueError, match=field):
        sft.prepare(inputs.args, cpu_encoder=lambda *args: pytest.fail("unexpected encoding"))
    assert not inputs.args.output.exists()
    assert not (inputs.args.output.parent / f"{inputs.args.run_id}-prepared").exists()
    assert not {"torch", "transformers", "peft", "bitsandbytes"} & sys.modules.keys()


@pytest.mark.parametrize(("option", "value"), [
    ("--learning-rate", "nan"), ("--learning-rate", "inf"), ("--learning-rate", "0"),
    ("--rank", "32"), ("--rank", "8.0"), ("--alpha", "16"),
])
def test_prepare_cli_rejects_unsupported_candidates_before_registration(
    inputs, monkeypatch, option, value,
):
    monkeypatch.setattr(sft, "prepare", lambda *args: pytest.fail("unexpected registration"))
    with pytest.raises(SystemExit) as caught:
        sft.main([*prepare_argv(inputs.args), option, value])
    assert caught.value.code == 2
    assert not inputs.args.output.exists()


@pytest.mark.parametrize(("change", "message"), [
    ({"learning_rate": float("nan")}, "learning_rate"),
    ({"learning_rate": float("inf")}, "learning_rate"),
    ({"learning_rate": 0}, "learning_rate"),
    ({"rank": 32, "alpha": 64}, "rank"),
    ({"rank": True}, "rank"),
    ({"rank": 8, "alpha": 32}, "recipe"),
    ({"rank": 8, "alpha": 16.0}, "recipe"),
    ({"updates": 101}, "50–100"),
])
def test_load_plan_rejects_invalid_candidate_recipe_before_optional_imports(
    registered, change, message,
):
    plan = copy.deepcopy(registered.plan)
    plan["recipe"].update(change)
    registered.path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match=message):
        sft.load_plan(registered.path, file_sha256(registered.path))
    assert not Path(plan["output_directory"]).exists()
    assert not {"torch", "transformers", "peft", "bitsandbytes"} & sys.modules.keys()


def test_registration_freezes_recipe_sources_software_and_full_partial_schedule(registered):
    plan = registered.plan
    assert plan["recipe"]["rank"] == 16
    assert plan["recipe"]["alpha"] == 32
    assert plan["recipe"]["max_length"] == 2048
    assert plan["recipe"]["enable_thinking"] is False
    assert plan["recipe"]["warmup_ratio"] == 0.03
    assert plan["software"] == registered.software
    assert plan["source_sha256"] == {"owned.py": file_sha256(sft.ROOT / "owned.py")}
    assert plan["dataset_sha256"] == file_sha256(registered.args.dataset)
    assert plan["data_manifest_sha256"] == registered.args.data_manifest_sha256
    assert plan["rows_sha256"] == fingerprint(registered.rows)
    assert plan["encoded_sha256"] == file_sha256(plan["encoded_path"])
    assert [len(group["rows"]) for group in plan["schedule"][:4]] == [8, 1, 8, 1]
    assert len(plan["schedule"]) == 50
    assert plan["policy"]["allowed_gpus"] == {"0": "GPU-fixture"}
    assert plan["workflow_improvement_evaluated"] is False
    with pytest.raises(FileExistsError):
        sft.prepare(registered.args, cpu_encoder=registered.cpu_encoder)


def test_new_calibration_covers_actions_actual_targets_and_history_lengths(diverse_inputs):
    plan = sft.prepare(diverse_inputs.args, cpu_encoder=diverse_inputs.cpu_encoder)
    settings = plan["recipe"]["calibration"]
    assert settings["version"] == 2
    assert settings["selection_method"] == "deterministic_action_target_length_coverage"
    selection = plan["calibration_selection"]
    samples = selection["samples"]
    assert {sample["action_name"] for sample in samples} == {
        "finish", "document_search", "business_query", "ticket_get",
        "ticket_update", "ticket_readback",
    }
    assert sum(sample["action_name"] == "finish" for sample in samples) == 1
    assert selection["selected_coverage"]["input_length_buckets"] == [
        "1-2048", "2049-3072", "3073+",
    ]
    assert selection["selected_coverage"]["target_length_buckets"] == ["33-64", "65+"]
    assert selection["selected_coverage"]["distinct_targets"] > 3
    assert selection["selected_coverage"]["sample_count"] == len(samples) <= settings["samples"]
    assert sum(sample["input_tokens"] for sample in samples) <= settings["max_input_tokens"]
    assert sum(sample["supervised_tokens"] for sample in samples) <= settings["max_supervised_tokens"]
    audit = json.loads(Path(plan["audit_path"]).read_text())
    encoded = sft._read_rows(plan["encoded_path"])
    for sample in samples:
        source = diverse_inputs.rows[sample["source_row_index"]]
        assert sample["source_row_sha256"] == fingerprint(source)
        assert sample["action_name"] == json.loads(source["messages"][-1]["content"])["name"]
        target = [label for label in encoded[sample["row_index"]]["labels"] if label != -100]
        assert sample["supervised_tokens"] == len(target)
        assert bytes(target).decode() == source["messages"][-1]["content"] + "</assistant>"
    rng = random.getstate()
    try:
        random.seed(9823)
        assert sft.select_calibration(diverse_inputs.rows, encoded, audit, settings) == selection
    finally:
        random.setstate(rng)
    loaded, _, _ = sft.load_plan(diverse_inputs.args.output, file_sha256(diverse_inputs.args.output))
    assert loaded == plan


def test_calibration_maps_retained_rows_after_beginning_and_middle_overlength_skips(inputs):
    rows = [source_row(index) for index in range(5)]
    rows[0]["messages"][1]["content"] = "x" * 5000
    rows[2]["messages"][1]["content"] = "x" * 5000
    rows[3]["messages"][-1]["content"] = '{"name":"finish","arguments":{}}'
    rows[4]["messages"][1]["content"] = "x" * 3000
    rows[4]["messages"][-1]["content"] = '{"name":"ticket_update","arguments":{"status":"open"}}'
    inputs.rows[:] = rows
    inputs.args.max_length = 4096
    inputs.args.dataset.write_text("".join(json.dumps(row) + "\n" for row in rows))
    inputs.args.data_manifest.write_text(json.dumps(
        provenance(rows, file_sha256(inputs.args.dataset)),
    ))
    inputs.args.data_manifest_sha256 = file_sha256(inputs.args.data_manifest)
    plan = sft.prepare(inputs.args, cpu_encoder=inputs.cpu_encoder)
    loaded, _, encoded = sft.load_plan(inputs.args.output, file_sha256(inputs.args.output))
    audit = json.loads(Path(plan["audit_path"]).read_text())
    selection = plan["calibration_selection"]
    assert audit["skipped_overlength_rows"] == 2
    assert {sample["row_index"]: sample["source_row_index"] for sample in selection["samples"]} == {
        0: 1, 1: 3, 2: 4,
    }
    assert selection["selected_coverage"]["distinct_targets"] == 3
    assert selection["selected_coverage"]["sample_count"] == 3
    assert {sample["action_name"] for sample in selection["samples"]} == {
        "ticket_get", "finish", "ticket_update",
    }
    assert loaded["calibration_rows"] == plan["calibration_rows"] == [
        sample["row_index"] for sample in selection["samples"]
    ]
    for sample, encoded_index in zip(selection["samples"], plan["calibration_rows"], strict=True):
        source = rows[sample["source_row_index"]]
        assert sample["source_row_sha256"] == fingerprint(source)
        assert sample["input_tokens"] == len(encoded[encoded_index]["input_ids"])
        target = bytes(label for label in encoded[encoded_index]["labels"] if label != -100).decode()
        assert target == source["messages"][-1]["content"] + "</assistant>"
        assert sample["supervised_tokens"] == len(target.encode())


def test_identical_targets_can_cover_distinct_history_length_buckets_without_padding():
    rows = [source_row(0), source_row(1, instruction="x" * 3000), source_row(2)]
    encoded, audit = sft.encode_rows(rows, Tokenizer(), 4096)
    selection = sft.select_calibration(rows, encoded, audit, sft.RECIPE["calibration"])
    assert [sample["row_index"] for sample in selection["samples"]] == [0, 1]
    assert selection["selected_coverage"]["distinct_targets"] == 1
    assert selection["selected_coverage"]["input_length_buckets"] == ["1-2048", "3073+"]


def test_calibration_budget_includes_exact_limit_and_skips_expensive_candidates():
    rows = [
        source_row(0, instruction="x" * 2000, target='{"name":"finish","arguments":{}}'),
        source_row(1), source_row(2),
    ]
    encoded, audit = sft.encode_rows(rows, Tokenizer(), 4096)
    settings = {
        **sft.RECIPE["calibration"],
        "max_input_tokens": len(encoded[1]["input_ids"]),
        "max_supervised_tokens": audit["rows"][1]["supervised_tokens"],
    }
    selection = sft.select_calibration(rows, encoded, audit, settings)
    assert [sample["source_row_index"] for sample in selection["samples"]] == [1]
    assert selection["selected_coverage"]["input_tokens"] == settings["max_input_tokens"]
    assert selection["selected_coverage"]["supervised_tokens"] == settings["max_supervised_tokens"]
    for field in ("max_input_tokens", "max_supervised_tokens"):
        with pytest.raises(ValueError, match="no calibration training row"):
            sft.select_calibration(rows, encoded, audit, {**settings, field: settings[field] - 1})


def test_calibration_preserves_unnamed_targets_and_rejects_nontraining_sources():
    rows = [source_row(target="a fixture assistant response")]
    encoded, audit = sft.encode_rows(rows, Tokenizer(), 2048)
    selection = sft.select_calibration(rows, encoded, audit, sft.RECIPE["calibration"])
    assert selection["samples"][0]["action_name"] is None
    assert selection["selected_coverage"]["action_names"] == []
    assert selection["selected_coverage"]["distinct_targets"] == 1
    rows[0]["split"] = "test"
    with pytest.raises(ValueError, match="train-only"):
        sft.select_calibration(rows, encoded, audit, sft.RECIPE["calibration"])


@pytest.mark.parametrize("change", ["rows", "source_id", "action", "counts", "coverage", "settings"])
def test_frozen_calibration_selection_drift_fails_before_execution(registered, change):
    plan = copy.deepcopy(registered.plan)
    if change == "rows":
        plan["calibration_rows"] = [1]
    elif change == "source_id":
        plan["calibration_selection"]["samples"][0]["source_row_sha256"] = "f" * 64
    elif change == "action":
        plan["calibration_selection"]["samples"][0]["action_name"] = "finish"
    elif change == "counts":
        plan["calibration_selection"]["samples"][0]["supervised_tokens"] += 1
    elif change == "coverage":
        plan["calibration_selection"]["selected_coverage"]["distinct_targets"] += 1
    else:
        plan["recipe"]["calibration"]["max_input_tokens"] += 1
    registered.path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="registration changed"):
        sft.execute(registered.path, registered.sha)
    with pytest.raises(ValueError, match="calibration|recipe"):
        sft.execute(registered.path, file_sha256(registered.path))
    assert not Path(registered.plan["output_directory"]).exists()
    assert "torch" not in sys.modules


@pytest.mark.parametrize("registered", ["legacy"], indirect=True)
def test_legacy_plan_loading_preserves_recipe_samples_bytes_and_checkpoint_identity(registered):
    plan = registered.plan
    assert plan["recipe"]["calibration"]["samples"] == 3
    assert "version" not in plan["recipe"]["calibration"]
    assert "calibration_selection" not in plan
    assert plan["calibration_rows"] == [0, 1, 2]
    pointer = checkpoint(registered, update=10)
    paths = [registered.path, Path(plan["encoding_spec_path"]), Path(plan["encoded_path"]),
             Path(plan["audit_path"]), Path(pointer["registration_path"])]
    before = {path: path.read_bytes() for path in paths}
    bindings = sft.checkpoint_bindings(plan, registered.sha)
    loaded, _, _ = sft.load_plan(registered.path, registered.sha)
    receipt = sft.load_checkpoint(
        pointer["registration_path"], pointer["registration_sha256"], loaded, registered.sha,
    )
    assert loaded == plan
    assert sft.checkpoint_bindings(loaded, registered.sha) == bindings == receipt["bindings"]
    assert bindings["recipe_sha256"] == fingerprint(plan["recipe"])
    assert {path: path.read_bytes() for path in paths} == before


@pytest.mark.parametrize("registered", ["legacy"], indirect=True)
def test_legacy_plan_preserves_optional_selection_metadata_without_changing_its_samples(registered):
    plan = copy.deepcopy(registered.plan)
    plan["calibration_selection"] = {"samples": [{"row_index": 999, "legacy_note": True}]}
    registered.path.write_text(json.dumps(plan))
    digest = file_sha256(registered.path)
    original = registered.path.read_bytes()
    loaded, _, _ = sft.load_plan(registered.path, digest)
    assert loaded == plan
    assert loaded["calibration_rows"] == [0, 1, 2]
    assert registered.path.read_bytes() == original


@pytest.mark.parametrize("max_length", [2048, 4096])
def test_selected_context_bucket_is_frozen_in_plan_encoding_and_runtime(inputs, max_length):
    inputs.args.max_length = max_length
    inputs.rows[1] = source_row(1, step_index=1)
    inputs.rows[1]["messages"][-2]["content"] = "x" * 3000
    inputs.args.dataset.write_text("".join(json.dumps(row) + "\n" for row in inputs.rows))
    inputs.args.data_manifest.write_text(json.dumps(
        provenance(inputs.rows, file_sha256(inputs.args.dataset)),
    ))
    inputs.args.data_manifest_sha256 = file_sha256(inputs.args.data_manifest)
    plan = sft.prepare(inputs.args, cpu_encoder=inputs.cpu_encoder)
    assert plan["recipe"] == {
        **sft.RECIPE, "max_length": max_length, "updates": 50, "checkpoint_every": 10,
    }
    spec = json.loads(Path(plan["encoding_spec_path"]).read_text())
    audit = json.loads(Path(plan["audit_path"]).read_text())
    assert spec["recipe"]["max_length"] == audit["max_length"] == max_length
    expected_skipped = int(max_length == 2048)
    assert audit["skipped_overlength_rows"] == expected_skipped
    assert audit["encoded_rows"] == len(inputs.rows) - expected_skipped
    assert audit["first_prompt_at_or_over_limit_episodes"] == 0
    assert audit["rows"][1]["prompt_tokens"] > 2048
    loaded, _, encoded = sft.load_plan(inputs.args.output, file_sha256(inputs.args.output))
    assert loaded["recipe"]["max_length"] == max_length
    assert all(len(row["input_ids"]) <= max_length for row in encoded)
    assert (max(len(row["input_ids"]) for row in encoded) > 2048) == (max_length == 4096)


@pytest.mark.parametrize("max_length", [1024, 3072, 8192, True])
def test_unsupported_context_bucket_fails_before_encoding(inputs, max_length):
    inputs.args.max_length = max_length
    with pytest.raises(ValueError, match="2048 or 4096"):
        sft.prepare(inputs.args, cpu_encoder=lambda *args: pytest.fail("unexpected encoding"))
    assert not inputs.args.output.exists()


@pytest.mark.parametrize("max_length", [None, 2048, 4096])
def test_prepare_cli_context_bucket_default_and_choices(inputs, monkeypatch, max_length):
    captured = []
    monkeypatch.setattr(sft, "prepare", captured.append)
    argv = prepare_argv(inputs.args)
    if max_length is not None:
        argv.extend(["--max-length", str(max_length)])
    assert sft.main(argv) == 0
    assert captured[0].max_length == (2048 if max_length is None else max_length)


def test_execute_rejects_context_bucket_drift_before_optional_imports(registered):
    changed = copy.deepcopy(registered.plan)
    changed["recipe"]["max_length"] = 4096
    registered.path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="registration changed"):
        sft.execute(registered.path, registered.sha)
    with pytest.raises(ValueError, match="CPU encoding bindings differ"):
        sft.execute(registered.path, file_sha256(registered.path))
    assert not Path(registered.plan["output_directory"]).exists()


@pytest.mark.parametrize("updates", [49, 101, True, 50.0, float("nan")])
def test_updates_outside_registered_short_budget_fail_before_cpu_encoding(inputs, updates):
    inputs.args.updates = updates
    with pytest.raises(ValueError, match="50–100"):
        sft.prepare(inputs.args, cpu_encoder=lambda *args: pytest.fail("unexpected encoding"))
    assert not inputs.args.output.exists()


@pytest.mark.parametrize("change", [
    {"learning_rate": 5e-5}, {"rank": 8, "alpha": 16}, {"updates": 50},
])
def test_upper_update_budget_is_frozen_and_cannot_be_overridden(inputs, change):
    inputs.args.updates = 100
    plan = sft.prepare(inputs.args, cpu_encoder=inputs.cpu_encoder)
    digest = file_sha256(inputs.args.output)
    assert len(plan["schedule"]) == 100
    assert sft.load_plan(inputs.args.output, digest)[0] == plan
    plan["recipe"].update(change)
    inputs.args.output.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="registration changed"):
        sft.enqueue(inputs.args.output, digest)
    with pytest.raises(ValueError, match="CPU encoding bindings differ"):
        sft.enqueue(inputs.args.output, file_sha256(inputs.args.output))


@pytest.mark.parametrize("field", [
    "owned.py", "rows.jsonl", "data-manifest.json", "assets.json",
    "model/model-00001.safetensors", "fixture-torch.py", "config/gpu-policy.json",
])
def test_file_drift_cannot_enter_idle_queue(registered, field):
    path = sft.ROOT / field
    path.write_bytes(path.read_bytes() + b"\n")
    if field == "fixture-torch.py":
        original = copy.deepcopy(registered.software)
        original["packages"]["torch"]["module_sha256"] = file_sha256(path)
        # Model the production metadata/entry-file snapshot after installation drift.
        registered.software.clear()
        registered.software.update(original)
    with pytest.raises(ValueError):
        sft.enqueue(registered.path, registered.sha)
    assert not (sft.ROOT / "artifacts/gpu-idle-queue.json").exists()


def test_plan_bytes_require_the_explicit_registration_sha(registered):
    registered.path.write_text(registered.path.read_text() + "\n")
    with pytest.raises(ValueError, match="registration changed"):
        sft.load_plan(registered.path, registered.sha)


def test_model_identity_drift_with_same_size_is_rejected(registered):
    path = sft.ROOT / "model/model-00001.safetensors"
    path.write_bytes(b"x" * path.stat().st_size)
    with pytest.raises(ValueError, match="cache changed"):
        sft.load_plan(registered.path, registered.sha)


@pytest.mark.parametrize(("key", "value"), [
    ("idle_seconds", 179), ("minimum_free_mib", 20480),
    ("allowed_gpus", {"0": "GPU-fixture", "1": "GPU-second"}),
    ("hostname", "unauthorized"), ("poll_seconds", 30),
])
def test_gpu_policy_requirements_are_checked_before_registration(inputs, key, value):
    policy = json.loads(inputs.args.policy.read_text())
    policy[key] = value
    inputs.args.policy.write_text(json.dumps(policy))
    with pytest.raises(ValueError, match="single-GPU"):
        sft.prepare(inputs.args, cpu_encoder=inputs.cpu_encoder)


def test_explicit_trusted_manifest_hash_is_required(inputs):
    inputs.args.data_manifest_sha256 = "f" * 64
    with pytest.raises(ValueError, match="trusted data manifest SHA"):
        sft.prepare(inputs.args, cpu_encoder=inputs.cpu_encoder)


@pytest.mark.parametrize(("key", "value"), [
    ("evidence_scope", "synthetic_cpu"), ("environment_kind", "appworld"),
    ("splits_frozen_before_collection", False), ("allowed_train_scenarios", []),
    ("excluded_dev_scenarios", []), ("excluded_test_scenarios", []),
    ("excluded_test_scenarios", ["fixture-train"]), ("rows_sha256", "f" * 64),
    ("content_policy", {**sft.CONTENT_POLICY, "test_feedback": True}),
    ("source_cost", {"feedback": "expected fixture solution"}),
])
def test_manifest_rejects_untrusted_scope_and_feedback_attestations(key, value):
    rows = [source_row()]
    manifest = provenance(rows, "a" * 64)
    manifest[key] = value
    with pytest.raises(ValueError):
        sft.validate_dataset(rows, manifest, "a" * 64)


@pytest.mark.parametrize(("key", "value"), [
    ("success", False), ("verified", False), ("branch", "recovery"), ("replayed_steps", 1),
    ("status", "infrastructure_error"), ("transport_failures", 1), ("cleanup_verified", False),
    ("split", "test"), ("source_model", "different-model"), ("backend_sha256", None),
])
def test_episode_provenance_requires_verified_real_first_attempts(key, value):
    rows = [source_row()]
    manifest = provenance(rows, "a" * 64)
    manifest["episodes"][0][key] = value
    with pytest.raises(ValueError):
        sft.validate_dataset(rows, manifest, "a" * 64)


@pytest.mark.parametrize("change", ["extra_feedback", "missing_provenance", "duplicate",
                                  "target_role", "experience", "message_feedback"])
def test_only_exporter_action_rows_enter_policy_inputs(change):
    rows = [source_row()]
    if change == "extra_feedback":
        rows[0]["evaluator_feedback"] = "fixture result"
    elif change == "missing_provenance":
        rows[0]["source_episode_hash"] = "e" * 64
    elif change == "duplicate":
        rows.append(copy.deepcopy(rows[0]))
    elif change == "target_role":
        rows[0]["target_role"] = "user"
    elif change == "experience":
        rows[0]["source_experience_id"] = "unvalidated-lesson"
    else:
        rows[0]["messages"][-1]["test_feedback"] = "fixture feedback"
    manifest = provenance([source_row()], "a" * 64)
    manifest["rows_sha256"], manifest["row_count"] = fingerprint(rows), len(rows)
    with pytest.raises(ValueError):
        sft.validate_dataset(rows, manifest, "a" * 64)


def test_nonthinking_mask_keeps_error_history_and_supervises_only_final_action():
    row = source_row(step_index=1)
    tokenizer = Tokenizer()
    encoded, audit = sft.encode_rows([row], tokenizer, 2048)
    labels = encoded[0]["labels"]
    target = bytes(token for token in labels if token != -100).decode()
    assert target == row["messages"][-1]["content"] + "</assistant>"
    prefix_length = sum(label == -100 for label in labels)
    prefix = bytes(encoded[0]["input_ids"][:prefix_length]).decode()
    assert "ToolDispatchError" in prefix
    assert labels[0] == -100
    assert all(option is False for option in tokenizer.options)
    assert audit["nonthinking_serving_prefix_equal"] is True
    assert audit["kept_input_tokens"] == len(encoded[0]["input_ids"])
    assert audit["kept_supervised_tokens"] == len(target.encode())


def test_overlength_is_skipped_with_full_input_and_target_accounting():
    rows = [source_row(), source_row(1, instruction="x" * 3000)]
    encoded, audit = sft.encode_rows(rows, Tokenizer(), 2048)
    assert len(encoded) == 1
    assert audit["skipped_overlength_rows"] == 1
    assert audit["skipped_input_tokens"] > 3000
    assert audit["skipped_supervised_tokens"] > 0
    assert audit["audited_input_tokens"] == audit["kept_input_tokens"] + audit["skipped_input_tokens"]
    assert audit["audited_supervised_tokens"] == (
        audit["kept_supervised_tokens"] + audit["skipped_supervised_tokens"]
    )
    empty, skipped = sft.encode_rows(rows[1:], Tokenizer(), 2048)
    assert empty == []
    assert skipped["skipped_overlength_rows"] == 1
    assert skipped["first_prompt_at_or_over_limit_episodes"] == 1
    assert skipped["maximum_first_prompt_tokens"] > 3000


def test_first_prompt_risk_is_audited_even_when_no_row_fits_registration(inputs):
    for row in inputs.rows:
        row["messages"][1]["content"] = "x" * 3000
    inputs.args.dataset.write_text("".join(json.dumps(row) + "\n" for row in inputs.rows))
    inputs.args.data_manifest.write_text(json.dumps(
        provenance(inputs.rows, file_sha256(inputs.args.dataset)),
    ))
    inputs.args.data_manifest_sha256 = file_sha256(inputs.args.data_manifest)
    with pytest.raises(ValueError, match="all rows exceed"):
        sft.prepare(inputs.args, cpu_encoder=inputs.cpu_encoder)
    assert not inputs.args.output.exists()
    audit = json.loads((sft.ROOT / "fixture-sft-001-prepared/audit.json").read_text())
    assert audit["encoded_rows"] == 0
    assert audit["skipped_overlength_rows"] == 9
    assert audit["first_prompt_at_or_over_limit_episodes"] == 9
    assert audit["maximum_first_prompt_tokens"] > 3000
    assert all(row["prompt_tokens"] == row["input_tokens"] - row["supervised_tokens"]
               for row in audit["rows"])


def test_template_mismatch_is_an_error_and_cannot_be_counted_as_overlength(monkeypatch):
    original = Tokenizer.apply_chat_template

    def changed(self, messages, **kwargs):
        result = original(self, messages, **kwargs)
        if kwargs["tokenize"] and not kwargs["add_generation_prompt"]:
            result[0] += 1
        return result

    monkeypatch.setattr(Tokenizer, "apply_chat_template", changed)
    with pytest.raises(ValueError, match="prefix mismatch"):
        sft.encode_rows([source_row()], Tokenizer(), 2048)


def test_prepare_rejects_nonthinking_prefix_mismatch_before_plan_publication(inputs, monkeypatch):
    original = Tokenizer.apply_chat_template

    def mismatched(self, messages, **kwargs):
        assert kwargs["enable_thinking"] is False
        result = original(self, messages, **kwargs)
        if kwargs["tokenize"] and not kwargs["add_generation_prompt"]:
            result[0] += 1
        return result

    monkeypatch.setattr(Tokenizer, "apply_chat_template", mismatched)
    with pytest.raises(ValueError, match="chat template prefix mismatch"):
        sft.prepare(inputs.args, cpu_encoder=inputs.cpu_encoder)
    assert not inputs.args.output.exists()
    assert not (sft.ROOT / "artifacts/gpu-idle-queue.json").exists()


def test_latest_ticket_exporter_keeps_failed_actions_only_in_full_causal_history():
    from wll.protocol import Episode, Step, Task
    from wll.training import export_first_attempt_examples

    failure = Step('{"name":"ticket_get","arguments":{}}',
                   '{"ok":false,"error_type":"ToolDispatchError"}')
    success = Step('{"name":"ticket_get","arguments":{"ticket_id":"fixture"}}',
                   '{"ok":true,"result":{"ticket_id":"fixture"}}')
    episode = Episode(
        Task("fixture-train_0", "fixture-train", "train", "Read the fixture ticket"),
        "CPU-fixture-attestation", 17, [failure, success], True, "completed",
        metadata={"prompt_version": "ticket-json-v1"},
    )
    rows = export_first_attempt_examples([episode])
    assert [row["step_index"] for row in rows] == [1]
    sft.validate_dataset(rows, provenance(rows, "a" * 64), "a" * 64)
    encoded, _ = sft.encode_rows(rows, Tokenizer(), 2048)
    supervised = bytes(label for label in encoded[0]["labels"] if label != -100).decode()
    assert supervised == success.action + "</assistant>"
    prompt_tokens = sum(label == -100 for label in encoded[0]["labels"])
    history = bytes(encoded[0]["input_ids"][:prompt_tokens]).decode()
    assert failure.action in history
    assert failure.observation in history


@pytest.mark.parametrize("labels", [[10, 11, 12], [-100, 11, -100], [-100, -100, -100],
                                  [-100, -200, 12], [-100, 99, 12]])
def test_invalid_or_noncontiguous_target_masks_are_rejected(labels):
    with pytest.raises(ValueError):
        sft.validate_encoded({"input_ids": [10, 11, 12], "attention_mask": [1, 1, 1],
                              "labels": labels}, 2048)


@pytest.mark.parametrize("updates", [50, 100])
def test_scheduler_has_registered_warmup_cosine_and_zero_final_rate(updates):
    warmup = math.ceil(updates * 0.03)
    assert sft.learning_rate_multiplier(0, updates) == 0
    assert sft.learning_rate_multiplier(1, updates) == 1 / warmup
    assert sft.learning_rate_multiplier(warmup, updates) == 1
    assert 0 < sft.learning_rate_multiplier(updates // 2, updates) < 1
    assert sft.learning_rate_multiplier(updates, updates) == 0


def test_accumulation_uses_total_supervised_tokens_even_in_the_final_partial_group(monkeypatch):
    from scripts import qwen38_training

    backward, calls = [], []

    class Loss:
        def __init__(self, value):
            self.value = value

        def __truediv__(self, divisor):
            return Loss(self.value / divisor)

        def detach(self):
            return self.value

        def backward(self):
            backward.append(self.value)

    rows = [{"input_ids": [10, 11] + [20] * targets,
             "attention_mask": [1] * (targets + 2),
             "labels": [-100, -100] + [20] * targets} for targets in range(1, 10)]

    def select(batch):
        targets = sum(label != -100 for label in batch["labels"][0])
        return {**batch, "shift_labels": batch["labels"][0][2:],
                "logits_to_keep": list(range(1, targets + 1))}

    def model(**batch):
        calls.append(batch)
        targets = len(batch["shift_labels"])
        return SimpleNamespace(logits=SimpleNamespace(shape=(1, targets, 2), loss_sum=targets**2))

    monkeypatch.setattr(qwen38_training, "target_batch", select)
    monkeypatch.setattr(sft, "_loss_sum", lambda torch, logits, labels: Loss(logits.loss_sum))
    torch = SimpleNamespace(long="long", tensor=lambda value, **kwargs: value,
                            isfinite=lambda value: math.isfinite(value.value))
    first = sft.accumulate_group(torch, model, rows[:8], lambda *args: None)
    partial = sft.accumulate_group(torch, model, rows[8:], lambda *args: None)
    assert first["normalized_loss"] == pytest.approx(sum(n**2 for n in range(1, 9)) / 36)
    assert partial["normalized_loss"] == 9
    assert [batch["num_items_in_batch"] for batch in calls] == [36] * 8 + [9]
    assert sum(backward[:8]) == pytest.approx(first["normalized_loss"])
    assert backward[-1] == 9
    for batch, original in zip(calls, rows, strict=True):
        assert batch["input_ids"] == [original["input_ids"]]
        assert batch["labels"] == [original["labels"]]
        assert len(batch["input_ids"][0]) > len(batch["logits_to_keep"])


def fixture_checkpoint_writer(path):
    adapter = path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_bytes(b"CPU fixture adapter bytes")
    (adapter / "adapter_config.json").write_text('{"fixture": true}\n')
    (path / "training-state.pt").write_bytes(b"CPU fixture optimizer scheduler RNG and cursor")


def checkpoint(registered, update=0, attempt_id="initial"):
    output = Path(registered.plan["output_directory"])
    output.mkdir(exist_ok=True)
    return sft.register_checkpoint(
        registered.plan, registered.sha, attempt_id, sft.cursor_for(registered.plan, update),
        fixture_checkpoint_writer, {"fixture": True},
    )


def test_atomic_checkpoint_registration_and_exclusive_payloads(registered):
    pointer = checkpoint(registered, update=2)
    receipt = sft.load_checkpoint(pointer["registration_path"], pointer["registration_sha256"],
                                  registered.plan, registered.sha)
    assert receipt["cursor"] == sft.cursor_for(registered.plan, 2)
    assert receipt["cursor"]["microbatches"] == 9
    assert receipt["cursor"]["input_tokens"] == sum(len(row["input_ids"])
                                                  for row in registered.encoded)
    assert "payload/training-state.pt" in receipt["files"]
    assert "payload/adapter/adapter_model.safetensors" in receipt["files"]
    with pytest.raises(FileExistsError):
        checkpoint(registered, update=2)


def test_failed_checkpoint_write_keeps_previous_registered_checkpoint(registered):
    previous = checkpoint(registered)

    def failed(path):
        fixture_checkpoint_writer(path)
        raise OSError("synthetic disk failure")

    with pytest.raises(OSError, match="disk failure"):
        sft.register_checkpoint(
            registered.plan, registered.sha, "initial", sft.cursor_for(registered.plan, 1),
            failed, {"fixture": True},
        )
    output = Path(registered.plan["output_directory"])
    assert json.loads((output / "latest-checkpoint.json").read_text()) == previous
    assert not (output / "checkpoints/checkpoint-000001-initial/registration.json").exists()
    sft.load_checkpoint(previous["registration_path"], previous["registration_sha256"],
                        registered.plan, registered.sha)


@pytest.mark.parametrize("registered", [
    None, {"learning_rate": 5e-5, "rank": 8, "updates": 100},
], indirect=True, ids=["default", "candidate"])
@pytest.mark.parametrize("saved_field", [None, "r", "lora_alpha"])
def test_checkpoint_payload_binds_optimizer_scheduler_rng_cursor_and_parameter_order(
    registered, monkeypatch, saved_field,
):
    captured = {}

    class Tensor:
        requires_grad = True
        dtype = "float32"

        def detach(self):
            return self

        def cpu(self):
            return self

    values = {"layer.linear_attn.lora_B.default.weight": Tensor(),
              "layer.self_attn.lora_B.default.weight": Tensor()}
    model = SimpleNamespace(
        peft_config={"default": SimpleNamespace(inference_mode=False)},
        named_parameters=lambda: values.items(),
    )
    plan = {**registered.plan, "model_directory": registered.assets["model"]["model_directory"]}
    Path(plan["output_directory"]).mkdir()

    def save_pretrained(path, **kwargs):
        assert kwargs["safe_serialization"] is True
        assert kwargs["save_embedding_layers"] is False
        (path / "adapter_model.safetensors").write_bytes(b"CPU fixture adapter")
        config = {
            "r": plan["recipe"]["rank"], "lora_alpha": plan["recipe"]["alpha"],
            "lora_dropout": 0, "bias": "none",
            "base_model_name_or_path": plan["model_directory"], "inference_mode": True,
        }
        if saved_field is not None:
            config[saved_field] *= 2
        (path / "adapter_config.json").write_text(json.dumps(config))

    def save_state(state, path):
        captured.update(state)
        path.write_bytes(b"CPU fixture serialized optimizer scheduler RNG state")

    model.save_pretrained = save_pretrained
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(
        get_peft_model_state_dict=lambda model, **kwargs: values,
    ))
    monkeypatch.setitem(sys.modules, "safetensors.torch", SimpleNamespace(
        load_file=lambda path, **kwargs: values,
    ))
    monkeypatch.setattr(sft, "_adapter_stats", lambda torch, model: {"fixture": True})
    rng = {"python": ("fixture", 17), "torch_cpu": "cpu-state", "torch_cuda": "cuda-state"}
    monkeypatch.setattr(sft, "_rng_state", lambda torch: rng)
    cursor = sft.cursor_for(plan, 2)
    arguments = (
        SimpleNamespace(equal=lambda a, b: a is b, save=save_state), model,
        SimpleNamespace(state_dict=lambda: {"optimizer_step": 2}),
        SimpleNamespace(state_dict=lambda: {"last_epoch": 2}),
        plan, registered.sha, "initial", cursor, {"initial": True}, [{"baseline": True}],
        None, lambda *args: None,
    )
    if saved_field is not None:
        with pytest.raises(ValueError, match="serialized adapter recipe differs"):
            sft._checkpoint_model(*arguments)
        assert not captured
        assert not (Path(plan["output_directory"]) / "latest-checkpoint.json").exists()
        assert model.peft_config["default"].inference_mode is False
        return
    pointer = sft._checkpoint_model(*arguments)
    assert captured["bindings"] == sft.checkpoint_bindings(plan, registered.sha)
    assert captured["optimizer"] == {"optimizer_step": 2}
    assert captured["scheduler"] == {"last_epoch": 2}
    assert captured["cursor"] == cursor
    assert captured["rng"] == rng
    assert captured["optimizer_parameter_names"] == list(values)
    assert model.peft_config["default"].inference_mode is False
    sft.load_checkpoint(pointer["registration_path"], pointer["registration_sha256"],
                        plan, registered.sha)


@pytest.mark.parametrize("binding", [
    "source_sha256", "assets_sha256", "data_manifest_sha256", "dataset_sha256", "rows_sha256",
    "encoded_sha256", "software", "recipe", "policy_sha256",
])
def test_checkpoint_cannot_resume_with_changed_source_data_software_or_recipe(registered, binding):
    pointer = checkpoint(registered)
    changed = copy.deepcopy(registered.plan)
    changed[binding] = {"different": True} if type(changed[binding]) is dict else "f" * 64
    with pytest.raises(ValueError, match="binding differs"):
        sft.load_checkpoint(pointer["registration_path"], pointer["registration_sha256"],
                            changed, registered.sha)


@pytest.mark.parametrize("change", [
    {"max_length": 4096}, {"learning_rate": 5e-5},
    {"rank": 8, "alpha": 16}, {"updates": 100},
])
def test_resume_cannot_change_the_registered_candidate_recipe(registered, change):
    pointer = checkpoint(registered)
    changed = copy.deepcopy(registered.plan)
    changed["recipe"].update(change)
    with pytest.raises(ValueError, match="binding differs"):
        sft.load_checkpoint(pointer["registration_path"], pointer["registration_sha256"],
                            changed, registered.sha)


def test_checkpoint_payload_tampering_is_rejected_before_deserialization(registered):
    pointer = checkpoint(registered)
    state = Path(pointer["registration_path"]).parent / "payload/training-state.pt"
    state.write_bytes(b"replacement CPU fixture state")
    with pytest.raises(ValueError, match="payload changed"):
        sft.load_checkpoint(pointer["registration_path"], pointer["registration_sha256"],
                            registered.plan, registered.sha)


def test_checkpoint_cursor_must_match_the_frozen_group_schedule(registered):
    pointer = checkpoint(registered)
    path = Path(pointer["registration_path"])
    value = json.loads(path.read_text())
    value["cursor"]["input_tokens"] = 1
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="cursor differs"):
        sft.load_checkpoint(path, file_sha256(path), registered.plan, registered.sha)


def test_rng_round_trip_with_injected_cpu_state():
    previous = random.getstate()
    current = {"cpu": "fixture-cpu-rng", "cuda": "fixture-single-device-rng"}

    class State:
        def __init__(self, value):
            self.value = value

        def cpu(self):
            return self

    torch = SimpleNamespace(
        get_rng_state=lambda: State(current["cpu"]),
        set_rng_state=lambda state: current.update(cpu=state.value),
        cuda=SimpleNamespace(
            get_rng_state=lambda device: State(current["cuda"]),
            set_rng_state=lambda state, device: current.update(cuda=state.value),
        ),
    )
    try:
        random.seed(17)
        state = sft._rng_state(torch)
        expected = random.random()
        current.update(cpu="changed", cuda="changed")
        sft._restore_rng(torch, state)
        assert random.random() == expected
        assert current == {"cpu": "fixture-cpu-rng", "cuda": "fixture-single-device-rng"}
    finally:
        random.setstate(previous)


def test_queue_is_exclusive_and_only_archives_finished_unowned_jobs(registered):
    directory = sft.ROOT / "artifacts"
    directory.mkdir()
    queue = directory / "gpu-idle-queue.json"
    old = {"id": "fixture-old", "argv": ["fixture"], "max_runtime_seconds": 1}
    queue.write_text(json.dumps(old))
    with pytest.raises(ValueError, match="unfinished"):
        sft.enqueue(registered.path, registered.sha)
    (directory / "gpu-idle-job-fixture-old.json").write_text(json.dumps({"status": "finished"}))
    previous_bytes = queue.read_bytes()
    job = sft.enqueue(registered.path, registered.sha)
    assert job["id"] == registered.plan["run_id"]
    assert job["argv"][:5] == [sys.executable, "-B", "-m", "scripts.career_9b_sft", "execute"]
    assert (directory / "gpu-idle-queue-archived-fixture-old.json").read_bytes() == previous_bytes
    with pytest.raises(FileExistsError):
        sft.enqueue(registered.path, registered.sha)


def test_wait_rejects_unknown_exit_and_releases_heartbeat(registered):
    job = sft.enqueue(registered.path, registered.sha)
    directory = sft.ROOT / "artifacts"
    (directory / f"gpu-idle-job-{job['id']}.json").write_text(json.dumps({
        "job_id": job["id"], "queue_sha256": file_sha256(directory / "gpu-idle-queue.json"),
        "status": "finished", "exit_code": None,
    }))
    with pytest.raises(RuntimeError, match="completion is unknown"):
        sft.wait_for_job(registered.path, registered.sha)
    assert not (directory / f"gpu-idle-heartbeat-{job['id']}").exists()


@pytest.mark.parametrize("registered", [{"max_runtime_seconds": 60}], indirect=True)
@pytest.mark.parametrize("admission_status", ["dispatching", "running"])
@pytest.mark.parametrize("completed", [True, False])
def test_wait_gives_an_admitted_training_job_its_full_registered_wait_budget(
    registered, monkeypatch, admission_status, completed,
):
    job = sft.enqueue(registered.path, registered.sha)
    directory = sft.ROOT / "artifacts"
    result = directory / f"gpu-idle-job-{job['id']}.json"
    heartbeat = directory / f"gpu-idle-heartbeat-{job['id']}"
    queue = directory / "gpu-idle-queue.json"
    queued_bytes = queue.read_bytes()
    clock = [0]
    monkeypatch.setattr(sft.time, "monotonic", lambda: clock[0])

    def record(status, **fields):
        result.write_text(json.dumps({
            "job_id": job["id"], "queue_sha256": file_sha256(queue),
            "status": status, **fields,
        }))

    def advance(seconds):
        assert seconds == 15
        if clock[0] == 0:
            clock[0] = 1850
            record(admission_status)
        else:
            clock[0] += seconds
            if completed and clock[0] >= 1895:
                record("finished", exit_code=143)
        assert clock[0] <= 3740, "admission repeatedly reset the wait budget"

    monkeypatch.setattr(sft.time, "sleep", advance)
    if completed:
        assert sft.wait_for_job(registered.path, registered.sha) == 143
        assert clock[0] == 1895
    else:
        with pytest.raises(TimeoutError, match="registered budget"):
            sft.wait_for_job(registered.path, registered.sha)
        assert 3710 <= clock[0] <= 3725
    assert not heartbeat.exists()
    assert queue.read_bytes() == queued_bytes


def test_resume_uses_same_plan_and_new_queue_attempt_ticket(registered):
    pointer = checkpoint(registered, update=2)
    output = Path(registered.plan["output_directory"])
    (output / "status.json").write_text(json.dumps({
        "plan_sha256": registered.sha, "status": "interrupted",
    }))
    with pytest.raises(ValueError, match="new attempt ID"):
        sft.enqueue(registered.path, registered.sha, resume=Path(pointer["registration_path"]),
                    resume_sha=pointer["registration_sha256"])
    job = sft.enqueue(
        registered.path, registered.sha, attempt_id="resume-001",
        resume=Path(pointer["registration_path"]), resume_sha=pointer["registration_sha256"],
    )
    assert job["id"] == registered.plan["run_id"] + "-resume-resume-001"
    assert job["argv"][-4:] == [
        "--resume", pointer["registration_path"], "--resume-sha256", pointer["registration_sha256"],
    ]
    assert job["plan_sha256"] == registered.sha
    assert "--updates" not in job["argv"]


def test_resume_rejects_completed_runs_and_older_checkpoints(registered):
    previous = checkpoint(registered)
    newest = checkpoint(registered, update=1)
    output = Path(registered.plan["output_directory"])
    state = output / "status.json"
    state.write_text(json.dumps({"plan_sha256": registered.sha, "status": "complete"}))
    with pytest.raises(ValueError, match="terminal interrupted or failed"):
        sft.enqueue(registered.path, registered.sha, attempt_id="resume-001",
                    resume=Path(newest["registration_path"]), resume_sha=newest["registration_sha256"])
    state.write_text(json.dumps({"plan_sha256": registered.sha, "status": "interrupted"}))
    with pytest.raises(ValueError, match="latest registered"):
        sft.enqueue(registered.path, registered.sha, attempt_id="resume-001",
                    resume=Path(previous["registration_path"]),
                    resume_sha=previous["registration_sha256"])


def test_fresh_ticket_must_belong_to_the_registered_attempt_and_gpu(registered, monkeypatch):
    directory = sft.ROOT / "artifacts"
    directory.mkdir()
    ticket = directory / f"gpu-idle-ticket-{registered.plan['run_id']}.json"
    monkeypatch.setenv("WLL_GPU_IDLE_TICKET", str(ticket))
    value = {"job_id": registered.plan["run_id"], "gpu_index": 0, "gpu_uuid": "GPU-fixture",
             "policy_sha256": registered.plan["policy_sha256"]}
    ticket.write_text(json.dumps(value))
    assert sft._ticket(registered.plan, registered.plan["run_id"]) == value
    for key, replacement in (("job_id", "wrong-attempt"), ("gpu_index", 1),
                             ("gpu_uuid", "GPU-wrong"), ("policy_sha256", "f" * 64)):
        ticket.write_text(json.dumps({**value, key: replacement}))
        with pytest.raises(ValueError, match="ticket job"):
            sft._ticket(registered.plan, registered.plan["run_id"])


def test_training_signal_requires_changed_nonzero_lora_in_both_families():
    names = ["layer.linear_attn.lora_B.default.weight", "layer.self_attn.lora_B.default.weight"]
    initial = {"state_sha256": "a" * 64, "tensor_sha256": dict.fromkeys(names, "b" * 64),
               "nonzero_b_tensors": {"linear_attn": 0, "self_attn": 0}}
    trained = {"state_sha256": "c" * 64, "tensor_sha256": dict.fromkeys(names, "d" * 64),
               "nonzero_b_tensors": {"linear_attn": 1, "self_attn": 1}}
    assert sft.training_signal(initial, trained)["changed_tensor_count"] == 2
    with pytest.raises(ValueError, match="nonzero trained"):
        sft.training_signal(initial, initial)
    trained["nonzero_b_tensors"]["self_attn"] = 0
    with pytest.raises(ValueError, match="both attention"):
        sft.training_signal(initial, trained)


def test_calibration_records_before_after_without_requiring_loss_improvement():
    before = [{"row_index": 0, "input_tokens": 20, "supervised_tokens": 2, "loss": 2.0,
               "prediction_sha256": "a" * 64}]
    after = [{**before[0], "loss": 3.0, "prediction_sha256": "b" * 64}]
    comparison = sft.compare_calibration(
        before, after, sft.RECIPE["calibration"], require_reload_match=False,
    )
    assert comparison[0]["loss_change"] == 1
    assert comparison[0]["predictions_equal"] is False
    with pytest.raises(ValueError, match="reload prediction/loss"):
        sft.compare_calibration(before, after, sft.RECIPE["calibration"], require_reload_match=True)
    assert sft.compare_calibration(
        after, after, sft.RECIPE["calibration"], require_reload_match=True,
    )[0]["predictions_equal"] is True


def test_calibration_accuracy_pools_actual_denominators_and_retains_weaker_results():
    before = [
        {"row_index": 0, "input_tokens": 20, "supervised_tokens": 2, "loss": 2.0,
         "prediction_sha256": "a" * 64, "correct_tokens": 1, "token_accuracy": 0.5},
        {"row_index": 1, "input_tokens": 40, "supervised_tokens": 8, "loss": 1.0,
         "prediction_sha256": "b" * 64, "correct_tokens": 6, "token_accuracy": 0.75},
    ]
    assert sft.summarize_calibration(before) == {
        "sample_count": 2, "input_tokens": 60, "supervised_tokens": 10,
        "correct_tokens": 7, "token_accuracy": 0.7,
    }
    after = [dict(row) for row in before]
    after[1].update(loss=3.0, prediction_sha256="c" * 64, correct_tokens=2, token_accuracy=0.25)
    comparisons = sft.compare_calibration(
        before, after, sft.RECIPE["calibration"], require_reload_match=False,
    )
    assert comparisons[1]["supervised_tokens"] == 8
    assert comparisons[1]["correct_tokens_before"] == 6
    assert comparisons[1]["correct_tokens_after"] == 2
    assert comparisons[1]["token_accuracy_change"] == -0.5
    assert sft.summarize_calibration(after)["token_accuracy"] == 0.3
    forged = copy.deepcopy(before)
    forged[1].update(correct_tokens=2, token_accuracy=0.25)
    with pytest.raises(ValueError, match="reload token accuracy"):
        sft.compare_calibration(
            before, forged, sft.RECIPE["calibration"], require_reload_match=True,
        )


@pytest.mark.parametrize("change", [
    {"correct_tokens": True}, {"correct_tokens": -1}, {"correct_tokens": 3},
    {"correct_tokens": 1.0}, {"token_accuracy": 0.75}, {"token_accuracy": float("nan")},
    {"supervised_tokens": 0}, {"supervised_tokens": True},
])
def test_invalid_calibration_accuracy_counts_are_rejected(change):
    row = {"row_index": 0, "input_tokens": 20, "supervised_tokens": 2, "loss": 2.0,
           "prediction_sha256": "a" * 64, "correct_tokens": 1, "token_accuracy": 0.5}
    row.update(change)
    with pytest.raises(ValueError, match="token accuracy counts"):
        sft.summarize_calibration([row])
    with pytest.raises(ValueError, match="token accuracy counts"):
        sft.compare_calibration(
            [row], [row], sft.RECIPE["calibration"], require_reload_match=True,
        )


def test_legacy_calibration_metrics_remain_unchanged_and_missing_accuracy_stays_unknown():
    legacy = [{"row_index": 0, "input_tokens": 20, "supervised_tokens": 2, "loss": 2.0,
               "prediction_sha256": "a" * 64}]
    original = copy.deepcopy(legacy)
    comparison = sft.compare_calibration(
        legacy, legacy, sft.LEGACY_CALIBRATION, require_reload_match=True,
    )
    assert comparison == [{
        "row_index": 0, "loss_before": 2.0, "loss_after": 2.0, "loss_change": 0.0,
        "loss_close": True, "predictions_equal": True,
    }]
    measured = [{**legacy[0], "correct_tokens": 1, "token_accuracy": 0.5}]
    comparison = sft.compare_calibration(
        legacy, measured, sft.LEGACY_CALIBRATION, require_reload_match=False,
    )
    assert comparison[0]["correct_tokens_before"] is None
    assert comparison[0]["token_accuracy_before"] is None
    assert comparison[0]["token_accuracy_change"] is None
    assert comparison[0]["correct_tokens_after"] == 1
    with pytest.raises(ValueError, match="complete measured"):
        sft.summarize_calibration(legacy)
    assert legacy == original


def test_admission_failure_is_recorded_before_any_optional_gpu_import(registered, monkeypatch):
    from wll import gpu_policy

    directory = sft.ROOT / "artifacts"
    directory.mkdir()
    ticket = directory / f"gpu-idle-ticket-{registered.plan['run_id']}.json"
    ticket.write_text(json.dumps({
        "job_id": registered.plan["run_id"], "gpu_index": 0, "gpu_uuid": "GPU-fixture",
        "policy_sha256": registered.plan["policy_sha256"],
    }))
    monkeypatch.setenv("WLL_GPU_IDLE_TICKET", str(ticket))
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_NO_CUDA_MEMORY_CACHING", raising=False)
    monkeypatch.setenv("WLL_GPU9_SHARED", "0")

    @contextmanager
    def rejected(**kwargs):
        assert "torch" not in sys.modules
        assert kwargs == {"policy_path": registered.plan["policy_path"],
                          "lock_path": sft.PROJECT_GPU_LOCK}
        raise RuntimeError("CPU fixture admission refusal")
        yield  # pragma: no cover

    monkeypatch.setattr(gpu_policy, "acquire_gpu", rejected)
    with pytest.raises(RuntimeError, match="admission refusal"):
        sft.execute(registered.path, registered.sha)
    output = Path(registered.plan["output_directory"])
    state = json.loads((output / "attempts/initial/status.json").read_text())
    assert state["status"] == "failed"
    assert state["failure_count"] == 1
    assert state["failure_kind"] == "infrastructure_error"
    assert state["cost"]["attempted_training_input_tokens"] == 0
    assert "torch" not in sys.modules
    with pytest.raises(FileExistsError):
        sft.execute(registered.path, registered.sha)


def test_cpu_encoding_subprocess_is_explicitly_isolated_before_enqueue(registered, monkeypatch):
    calls = []
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "fixture-inherited-device")
    monkeypatch.setattr(sft.subprocess, "run", lambda argv, **kwargs: calls.append((argv, kwargs)))
    spec = Path(registered.plan["encoding_spec_path"])
    sft._encode_subprocess(spec, file_sha256(spec))
    argv, options = calls[0]
    assert argv[:5] == [sys.executable, "-B", "-m", "scripts.career_9b_sft", "_encode"]
    assert options["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert options["env"]["WLL_GPU9_SHARED"] == "0"
    assert options["check"] is True
    assert sft.os.environ["CUDA_VISIBLE_DEVICES"] == "fixture-inherited-device"


def test_dead_process_resume_requires_verified_identity_and_latest_checkpoint(registered, monkeypatch):
    pointer = checkpoint(registered, update=1)
    output = Path(registered.plan["output_directory"])
    state = {
        "plan_sha256": registered.sha, "status": "training", "pid": 99999999,
        "process_start_ticks": "0",
        "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
    }
    (output / "status.json").write_text(json.dumps(state))
    job_id, receipt = sft._attempt(
        registered.plan, registered.sha, "resume-001",
        Path(pointer["registration_path"]), pointer["registration_sha256"],
    )
    assert job_id.endswith("-resume-resume-001")
    assert receipt["cursor"]["next_update"] == 1
    monkeypatch.setattr(sft, "_process_running", lambda state: True)
    with pytest.raises(ValueError, match="still running"):
        sft._attempt(registered.plan, registered.sha, "resume-001",
                     Path(pointer["registration_path"]), pointer["registration_sha256"])


@pytest.fixture
def cpu_runtime(
    registered, monkeypatch,
):
    """Inject the GPU admission surface while preserving real file-lock ownership."""
    from wll import gpu_policy

    active = {"admitted": False, "fail_reload": True}
    memory_calls = []

    def memory_value(value):
        def measured(*args):
            assert active["admitted"], "CUDA telemetry escaped admission"
            memory_calls.append(value)
            return value
        return measured

    cuda = SimpleNamespace(
        synchronize=memory_value(0), empty_cache=memory_value(0),
        max_memory_allocated=memory_value(128), max_memory_reserved=memory_value(256),
        memory_allocated=memory_value(0), memory_reserved=memory_value(256),
        memory_stats=memory_value({"num_ooms": 0, "num_alloc_retries": 0}),
        reset_peak_memory_stats=memory_value(0),
        memory=SimpleNamespace(get_allocator_backend=lambda: "native"),
    )
    torch = SimpleNamespace(
        __file__=registered.software["packages"]["torch"]["module_path"],
        cuda=cuda, manual_seed=lambda seed: None,
        backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_tf32=True)),
                                 cudnn=SimpleNamespace(allow_tf32=True)),
    )
    directory = sft.ROOT / "artifacts"
    directory.mkdir()
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    monkeypatch.delenv("PYTORCH_NO_CUDA_MEMORY_CACHING", raising=False)
    monkeypatch.setenv("WLL_GPU9_SHARED", "0")
    original_import = sft.importlib.import_module

    def imported(name, *args, **kwargs):
        if name in registered.software["packages"]:
            return SimpleNamespace(__file__=registered.software["packages"][name]["module_path"])
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(sft.importlib, "import_module", imported)

    @contextmanager
    def admitted(**kwargs):
        assert "torch" not in sys.modules
        assert kwargs["lock_path"] == sft.PROJECT_GPU_LOCK
        with sft.PROJECT_GPU_LOCK.open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            path = Path(sft.os.environ["WLL_GPU_IDLE_TICKET"])
            path.rename(path.with_suffix(".consumed.json"))
            active["admitted"] = True
            monkeypatch.setitem(sys.modules, "torch", torch)
            monkeypatch.setenv("WLL_GPU_ALLOCATOR_LIMIT_MIB", "20480")
            try:
                yield {"gpu_uuid": "GPU-fixture", "physical_gpu_index": 0,
                       "policy_sha256": registered.plan["policy_sha256"]}
            finally:
                active["admitted"] = False
                monkeypatch.delitem(sys.modules, "torch")
                fcntl.flock(lock, fcntl.LOCK_UN)

    monkeypatch.setattr(gpu_policy, "acquire_gpu", admitted)
    monkeypatch.setattr(gpu_policy, "verify_cuda", lambda torch: None)

    def calibration(progress):
        for index in registered.plan["calibration_rows"]:
            detail = {"row_index": index, **registered.plan["encoded_lengths"][index]}
            progress("calibration_started", detail)
            progress("calibration_completed", detail)

    def train(torch, plan, plan_sha, assets, rows, attempt_id, resume, receipt, progress):
        assert active["admitted"]
        progress("loading_started", {})
        progress("loading_completed", {})
        if resume is None:
            calibration(progress)
        start = receipt["cursor"]["next_update"] if receipt else 0
        for update in range(start, plan["recipe"]["updates"]):
            progress("update_started", {"update": update})
            for index in plan["schedule"][update]["rows"]:
                detail = plan["encoded_lengths"][index]
                progress("microbatch_started", detail)
                progress("backward_completed", detail)
            progress("optimizer_step_started", {"update": update})
            progress("optimizer_step_completed", {"update": update})
            progress("update_completed", {"cursor": sft.cursor_for(plan, update + 1)})
        calibration(progress)
        calibration(progress)
        cursor = sft.cursor_for(plan, plan["recipe"]["updates"])
        if start < plan["recipe"]["updates"]:
            pointer = sft.register_checkpoint(
                plan, plan_sha, attempt_id, cursor, fixture_checkpoint_writer, {"fixture": True},
            )
            progress("checkpoint_completed", {**pointer, "next_update": cursor["next_update"]})
        else:
            pointer = {"registration_path": str(resume), "registration_sha256": file_sha256(resume),
                       "plan_sha256": plan_sha}
        return {"checkpoint": pointer, "cursor": cursor}

    def reload(torch, plan, assets, rows, trained, progress):
        assert active["admitted"]
        progress("reload_started", {})
        if active["fail_reload"]:
            raise RuntimeError("CPU fixture reload failure")
        calibration(progress)
        result = {"passed": True, "workflow_improvement_evaluated": False, "fixture_only": True}
        progress("reload_completed", result)
        return result

    monkeypatch.setattr(sft, "_train_model", train)
    monkeypatch.setattr(sft, "_fresh_reload", reload)

    def ticket_for(job_id):
        path = directory / f"gpu-idle-ticket-{job_id}.json"
        path.write_text(json.dumps({
            "job_id": job_id, "gpu_index": 0, "gpu_uuid": "GPU-fixture",
            "policy_sha256": registered.plan["policy_sha256"],
        }))
        monkeypatch.setenv("WLL_GPU_IDLE_TICKET", str(path))

    return SimpleNamespace(
        active=active, memory_calls=memory_calls, torch=torch,
        ticket_for=ticket_for, calibration=calibration,
    )


@pytest.mark.parametrize("registered", ["current", "legacy"], indirect=True)
def test_mocked_execute_and_validation_only_resume_keep_cuda_calls_inside_admission(
    registered, cpu_runtime,
):
    active = cpu_runtime.active
    memory_calls = cpu_runtime.memory_calls
    ticket_for = cpu_runtime.ticket_for
    ticket_for(registered.plan["run_id"])
    with pytest.raises(RuntimeError, match="fixture reload failure"):
        sft.execute(registered.path, registered.sha)
    output = Path(registered.plan["output_directory"])
    failed = json.loads((output / "status.json").read_text())
    assert failed["status"] == "failed"
    assert failed["failure_phase"] == "reload"
    assert failed["cost"]["optimizer_updates"] == 50
    assert failed["cost"]["attempted_training_input_tokens"] == failed["cursor"]["input_tokens"]
    assert failed["peak_memory"]["peak_allocated_bytes"] == 128
    pointer = json.loads((output / "latest-checkpoint.json").read_text())
    active["fail_reload"] = False
    ticket_for(registered.plan["run_id"] + "-resume-resume-001")
    sft.execute(
        registered.path, registered.sha, attempt_id="resume-001",
        resume=Path(pointer["registration_path"]), resume_sha=pointer["registration_sha256"],
    )
    completed = json.loads((output / "status.json").read_text())
    assert completed["status"] == "complete"
    assert completed["cost"]["optimizer_updates"] == 0
    assert completed["final_checkpoint"] == pointer
    assert completed["reload_validation"]["passed"] is True
    assert completed["workflow_improvement_evaluated"] is False
    assert completed["run_accounting"]["failed_attempts"] == 1
    assert completed["run_accounting"]["attempts"] == 2
    assert completed["run_accounting"]["cost"]["attempted_training_input_tokens"] == (
        failed["cursor"]["input_tokens"]
    )
    assert completed["run_accounting"]["accounting_complete"] is True
    assert memory_calls
    assert not active["admitted"]


@pytest.mark.parametrize(("completed_updates", "partial_microbatch", "checkpoint_event"), [
    (10, False, True), (10, True, True), (11, True, True), (10, False, False),
])
def test_checkpoint10_sigterm_enqueue_wait_and_same_plan_resume_account_for_lost_work(
    registered, cpu_runtime, monkeypatch, completed_updates, partial_microbatch, checkpoint_event,
):
    cpu_runtime.active["fail_reload"] = False

    def train(torch, plan, plan_sha, assets, rows, attempt_id, resume, receipt, progress):
        assert cpu_runtime.active["admitted"]
        progress("loading_started", {})
        progress("loading_completed", {})
        start = receipt["cursor"]["next_update"] if receipt else 0
        if receipt is None:
            cpu_runtime.calibration(progress)
        else:
            assert receipt["cursor"] == sft.cursor_for(plan, 10)
        stop = completed_updates if receipt is None else plan["recipe"]["updates"]
        pointer = None
        for update in range(start, stop):
            progress("update_started", {"update": update})
            for index in plan["schedule"][update]["rows"]:
                detail = plan["encoded_lengths"][index]
                progress("microbatch_started", detail)
                progress("backward_completed", detail)
            progress("optimizer_step_started", {"update": update})
            progress("optimizer_step_completed", {"update": update})
            cursor = sft.cursor_for(plan, update + 1)
            progress("update_completed", {"cursor": cursor})
            if cursor["next_update"] % 10 == 0:
                pointer = sft.register_checkpoint(
                    plan, plan_sha, attempt_id, cursor, fixture_checkpoint_writer, {"fixture": True},
                )
                if receipt is not None or checkpoint_event:
                    progress("checkpoint_completed", {**pointer, "next_update": cursor["next_update"]})
        if receipt is None:
            if partial_microbatch:
                index = plan["schedule"][stop]["rows"][0]
                progress("microbatch_started", plan["encoded_lengths"][index])
            raise SystemExit(143)
        cpu_runtime.calibration(progress)
        cpu_runtime.calibration(progress)
        return {"checkpoint": pointer, "cursor": cursor}

    monkeypatch.setattr(sft, "_train_model", train)
    directory = sft.ROOT / "artifacts"

    def finish_worker(job, exit_code):
        (directory / f"gpu-idle-job-{job['id']}.json").write_text(json.dumps({
            "job_id": job["id"], "queue_sha256": file_sha256(directory / "gpu-idle-queue.json"),
            "status": "finished", "exit_code": exit_code,
        }))

    initial_job = sft.enqueue(registered.path, registered.sha)
    cpu_runtime.ticket_for(initial_job["id"])
    with pytest.raises(SystemExit) as interrupted:
        sft.execute(registered.path, registered.sha)
    assert interrupted.value.code == 143
    output = Path(registered.plan["output_directory"])
    failed = json.loads((output / "status.json").read_text())
    committed = sft.cursor_for(registered.plan, 10)
    assert failed["status"] == "interrupted"
    assert failed["checkpoint_cursor"] == committed
    assert failed["cursor"] == sft.cursor_for(registered.plan, completed_updates)
    lost = {
        key: failed["cost"][f"attempted_training_{key}"] - committed[key]
        for key in ("input_tokens", "supervised_tokens")
    }
    assert failed["run_accounting"]["uncommitted_or_repeated_input_tokens"] == lost["input_tokens"]
    assert failed["run_accounting"]["uncommitted_or_repeated_supervised_tokens"] == (
        lost["supervised_tokens"]
    )
    assert failed["accounting_complete"] is True
    assert "torch" not in sys.modules
    with sft.PROJECT_GPU_LOCK.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finish_worker(initial_job, 143)
    assert sft.wait_for_job(registered.path, registered.sha) == 143
    assert not (directory / f"gpu-idle-heartbeat-{initial_job['id']}").exists()
    pointer = json.loads((output / "latest-checkpoint.json").read_text())
    resume_args = {
        "attempt_id": "resume-001", "resume": Path(pointer["registration_path"]),
        "resume_sha": pointer["registration_sha256"],
    }
    resume_job = sft.enqueue(registered.path, registered.sha, **resume_args)
    cpu_runtime.ticket_for(resume_job["id"])
    sft.execute(registered.path, registered.sha, **resume_args)
    finish_worker(resume_job, 0)
    assert sft.wait_for_job(registered.path, registered.sha, **resume_args) == 0
    completed = json.loads((output / "status.json").read_text())
    assert completed["status"] == "complete"
    assert completed["cursor"] == completed["checkpoint_cursor"] == sft.cursor_for(registered.plan, 50)
    assert completed["cost"]["optimizer_updates"] == 40
    total = completed["run_accounting"]
    assert total["attempts"] == 2
    assert total["interrupted_attempts"] == total["failed_attempts"] == 1
    assert total["cost"]["optimizer_updates"] == completed_updates + 40
    assert total["uncommitted_or_repeated_input_tokens"] == lost["input_tokens"]
    assert total["uncommitted_or_repeated_supervised_tokens"] == lost["supervised_tokens"]
    assert total["pending_optimizer_steps"] == 0
    assert total["accounting_complete"] is True
    assert total["cost"]["validation_calls"] == 4 * len(registered.plan["calibration_rows"])
    assert completed["source_cost"] == registered.plan["source_cost"]
    assert (directory / f"gpu-idle-ticket-{resume_job['id']}.consumed.json").exists()


def test_optimizer_interruption_records_unknown_step_cost_and_releases_shared_lock(
    registered, cpu_runtime, monkeypatch,
):
    def interrupted(torch, plan, plan_sha, assets, rows, attempt_id, resume, receipt, progress):
        progress("update_started", {"update": 0})
        progress("optimizer_step_started", {"update": 0})
        raise SystemExit(143)

    monkeypatch.setattr(sft, "_train_model", interrupted)
    cpu_runtime.ticket_for(registered.plan["run_id"])
    with pytest.raises(SystemExit):
        sft.execute(registered.path, registered.sha)
    state = json.loads((Path(registered.plan["output_directory"]) / "status.json").read_text())
    assert state["cost"]["optimizer_steps_started"] == 1
    assert state["cost"]["optimizer_steps_completed"] == 0
    assert state["run_accounting"]["pending_optimizer_steps"] == 1
    assert state["run_accounting"]["accounting_complete"] is False
    assert state["accounting_complete"] is False
    assert state["error_message"] == "143"
    assert not cpu_runtime.active["admitted"]
    with sft.PROJECT_GPU_LOCK.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_checkpoint_accounting_failure_preserves_interruption_and_marks_cost_incomplete(
    registered, cpu_runtime, monkeypatch,
):
    def interrupted(torch, plan, plan_sha, assets, rows, attempt_id, resume, receipt, progress):
        sft.register_checkpoint(
            plan, plan_sha, attempt_id, sft.cursor_for(plan, 0),
            fixture_checkpoint_writer, {"fixture": True},
        )
        raise SystemExit(143)

    def unreadable(*args):
        raise OSError("CPU fixture committed checkpoint read failure")

    monkeypatch.setattr(sft, "_train_model", interrupted)
    monkeypatch.setattr(sft, "load_checkpoint", unreadable)
    cpu_runtime.ticket_for(registered.plan["run_id"])
    with pytest.raises(SystemExit) as caught:
        sft.execute(registered.path, registered.sha)
    assert caught.value.code == 143
    state = json.loads((Path(registered.plan["output_directory"]) / "status.json").read_text())
    assert state["status"] == "interrupted"
    assert state["accounting_complete"] is state["run_accounting"]["accounting_complete"] is False
    assert state["error_notes"] == caught.value.__notes__ == [
        "Checkpoint accounting raised OSError with message "
        "CPU fixture committed checkpoint read failure",
    ]
    with sft.PROJECT_GPU_LOCK.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_occupied_shared_lock_rejects_before_optional_imports(registered, cpu_runtime):
    cpu_runtime.ticket_for(registered.plan["run_id"])
    with sft.PROJECT_GPU_LOCK.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            sft.execute(registered.path, registered.sha)
    state = json.loads((Path(registered.plan["output_directory"]) / "status.json").read_text())
    assert state["failure_kind"] == "infrastructure_error"
    assert state["cost"]["attempted_microbatches"] == 0
    assert "torch" not in sys.modules
    assert cpu_runtime.memory_calls == []


def test_cleanup_releases_failed_forward_and_cause_frames_and_preserves_primary_error():
    resources = []

    class Resource:
        pass

    def inner():
        resource = Resource()
        resources.append(weakref.ref(resource))
        raise OSError("CPU fixture cause")

    def forward():
        resource = Resource()
        resources.append(weakref.ref(resource))
        try:
            inner()
        except OSError as error:
            raise RuntimeError("CPU fixture forward failure") from error

    def empty_cache():
        assert all(reference() is None for reference in resources)
        raise OSError("CPU fixture cleanup failure")

    torch = SimpleNamespace(cuda=SimpleNamespace(empty_cache=empty_cache))
    with pytest.raises(RuntimeError, match="forward failure") as caught:
        try:
            forward()
        except RuntimeError:
            assert all(reference() is not None for reference in resources)
            sft._cleanup_cuda(torch)
            raise
    assert str(caught.value.__cause__) == "CPU fixture cause"
    assert caught.value.__notes__ == [
        "CUDA cleanup raised OSError with message CPU fixture cleanup failure",
    ]


def test_cleanup_failure_after_success_is_reported():
    def failed():
        raise OSError("CPU fixture cache cleanup")

    with pytest.raises(OSError, match="cache cleanup"):
        sft._cleanup_cuda(SimpleNamespace(cuda=SimpleNamespace(empty_cache=failed)))


@pytest.mark.parametrize("candidate", [
    {}, {"rank": 8, "alpha": 16, "learning_rate": 5e-5, "updates": 100},
], ids=["default", "candidate"])
def test_training_cleanup_preserves_primary_error_when_gradient_and_cache_cleanup_fail(
    monkeypatch, candidate,
):
    from scripts import nf4_loader, qwen38_training

    recipe = {**sft.RECIPE, "updates": 50, **candidate}
    frozen = SimpleNamespace(
        requires_grad=False, dtype="bfloat16", device="cuda:0",
        data_ptr=lambda: 1, is_floating_point=lambda: True,
    )
    lora = SimpleNamespace(
        requires_grad=True, dtype="float32", device="cuda:0", numel=lambda: 16,
    )
    base = SimpleNamespace(parameters=lambda: [frozen])
    model = SimpleNamespace(
        parameters=lambda: [frozen, lora],
        named_parameters=lambda: [("base.weight", frozen), ("layer.lora_B.default.weight", lora)],
    )

    def failed_gradient_cleanup(**kwargs):
        assert kwargs["set_to_none"] is True
        raise OSError("CPU fixture gradient cleanup")

    def failed_cache_cleanup():
        raise OSError("CPU fixture cache cleanup")

    optimizer = SimpleNamespace(zero_grad=failed_gradient_cleanup)

    def prepare_hybrid(actual_base, *, rank):
        assert actual_base is base
        assert rank == recipe["rank"]
        assert recipe["alpha"] == 2 * rank
        return model

    def adamw(parameters, **kwargs):
        assert list(parameters) == [lora]
        assert kwargs == {
            "lr": recipe["learning_rate"], "betas": tuple(recipe["betas"]),
            "eps": recipe["eps"], "weight_decay": recipe["weight_decay"],
            "foreach": recipe["foreach"],
        }
        return optimizer

    def schedule(actual_optimizer, multiplier):
        assert actual_optimizer is optimizer
        warmup = math.ceil(recipe["updates"] * recipe["warmup_ratio"])
        assert multiplier(0) == 0
        assert multiplier(1) == 1 / warmup
        assert multiplier(warmup) == 1
        assert multiplier(recipe["updates"]) == 0
        return object()

    torch = SimpleNamespace(
        float32="float32", bfloat16="bfloat16",
        optim=SimpleNamespace(AdamW=adamw,
                              lr_scheduler=SimpleNamespace(LambdaLR=schedule)),
        cuda=SimpleNamespace(empty_cache=failed_cache_cleanup),
    )
    monkeypatch.setattr(nf4_loader, "load_nf4", lambda *args: base)
    monkeypatch.setattr(qwen38_training, "prepare_hybrid_lora", prepare_hybrid)
    monkeypatch.setattr(sft, "_quantization_receipt", lambda base: {"fixture": True})

    def failed(event, detail):
        if event == "loading_completed":
            raise RuntimeError("CPU fixture worker failure")

    with pytest.raises(RuntimeError, match="worker failure") as caught:
        sft._train_model(torch, {"recipe": recipe}, "a" * 64,
                         {"model": {"model_directory": "/fixture"}}, [], "initial",
                         None, None, failed)
    assert caught.value.__notes__ == [
        "Gradient cleanup raised OSError with message CPU fixture gradient cleanup",
        "CUDA cleanup raised OSError with message CPU fixture cache cleanup",
    ]


@pytest.mark.parametrize("version", [None, 2])
@pytest.mark.parametrize("mismatch", [None, "adapter", "predictions", "loss", "accuracy"])
def test_fresh_nf4_reload_uses_frozen_peft_contract_and_reproducible_calibration(
    monkeypatch, tmp_path, mismatch, version,
):
    from scripts import nf4_loader

    calls = []
    base = object()
    model = SimpleNamespace(
        config=SimpleNamespace(use_cache=True, text_config=SimpleNamespace(use_cache=True)),
        eval=lambda: None, parameters=lambda: [SimpleNamespace(requires_grad=False)],
    )
    adapter_stats = {"fixture": True}
    calibration = [{"row_index": 0, "input_tokens": 4, "supervised_tokens": 2,
                    "loss": 1.0, "prediction_sha256": "a" * 64}]
    plan = {"recipe": copy.deepcopy(sft.RECIPE), "calibration_rows": [0]}
    if version is None:
        plan["recipe"]["calibration"] = dict(sft.LEGACY_CALIBRATION)
        plan["calibration_selection"] = {"samples": [{"row_index": 999, "legacy_note": True}]}
    else:
        sample = {"row_index": 0, "source_row_index": 7, "source_row_sha256": "d" * 64,
                  "action_name": "ticket_update", "input_tokens": 4, "supervised_tokens": 2,
                  "input_length_bucket": "1-2048", "target_length_bucket": "1-16"}
        plan["calibration_selection"] = {"samples": [sample]}
        calibration[0].update(sample, correct_tokens=1, token_accuracy=0.5)
    trained = {
        "checkpoint": {"registration_path": str(tmp_path / "registration.json")},
        "adapter": adapter_stats, "before": copy.deepcopy(calibration), "after": calibration,
        "training_signal": {"fixture": True},
        "before_after": [], "repeat": [],
    }
    if version is not None:
        trained["calibration_summary"] = {
            "before": sft.summarize_calibration(trained["before"]),
            "after": sft.summarize_calibration(trained["after"]),
        }

    def load(directory, device):
        assert directory == "/fixture/nf4-base"
        assert device == "cuda:0"
        calls.append("fresh_nf4_base")
        return base

    def from_pretrained(actual_base, adapter, **kwargs):
        assert actual_base is base
        assert adapter == tmp_path / "payload/adapter"
        assert kwargs == {
            "adapter_name": "default", "is_trainable": False,
            "autocast_adapter_dtype": True, "local_files_only": True,
        }
        calls.append("native_peft_reload")
        return model

    def calibrate(*args, samples, seed):
        assert model.config.use_cache is model.config.text_config.use_cache is False
        assert seed == plan["recipe"]["seed"]
        assert samples == (plan["calibration_selection"]["samples"] if version == 2 else None)
        result = copy.deepcopy(calibration)
        if mismatch == "predictions":
            result[0]["prediction_sha256"] = "b" * 64
        if mismatch == "loss":
            result[0]["loss"] += 0.1
        if mismatch == "accuracy":
            result[0].update(correct_tokens=0, token_accuracy=0.0)
        return result

    monkeypatch.setattr(nf4_loader, "load_nf4", load)
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(
        PeftModel=SimpleNamespace(from_pretrained=from_pretrained),
    ))
    monkeypatch.setattr(sft, "_quantization_receipt", lambda base: {"fixture": True})
    monkeypatch.setattr(sft, "_adapter_stats",
                        lambda *args: {"different": True} if mismatch == "adapter" else adapter_stats)
    monkeypatch.setattr(sft, "_calibrate", calibrate)
    torch = SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: calls.append("cleanup")))
    arguments = (torch, plan, {"model": {"model_directory": "/fixture/nf4-base"}},
                 [], trained, lambda *args: None)
    if mismatch is None:
        result = sft._fresh_reload(*arguments)
        assert result["passed"] is True
        assert result["reloaded_calibration"] == calibration
        if version is None:
            assert "calibration_summary" not in result
            assert "calibration_version" not in result
            assert "before_calibration" not in result
        else:
            assert result["calibration_version"] == 2
            assert result["before_calibration"] == result["after_calibration"] == calibration
            for stage in ("before", "after", "fresh_reload"):
                assert result["calibration_summary"][stage]["correct_tokens"] == 1
                assert result["calibration_summary"][stage]["supervised_tokens"] == 2
                assert result["calibration_summary"][stage]["token_accuracy"] == 0.5
    else:
        with pytest.raises(ValueError, match="adapter tensor|prediction/loss|token accuracy"):
            sft._fresh_reload(*arguments)
    assert calls == ["fresh_nf4_base", "native_peft_reload", "cleanup"]


def _native_cpu_preflight():
    """Exercise installed APIs with a tiny random hybrid model and CPU RNG doubles."""
    import io
    import tempfile

    import torch
    from peft import PeftModel, get_peft_model_state_dict, set_peft_model_state_dict
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    from scripts.qwen38_training import prepare_hybrid_lora, target_batch

    assert sft.os.environ.get("CUDA_VISIBLE_DEVICES") == ""
    assert not torch.cuda.is_initialized()
    torch.set_num_threads(1)
    torch.manual_seed(17)
    random.seed(17)
    config = Qwen3_5Config(
        text_config={
            "vocab_size": 32, "hidden_size": 32, "intermediate_size": 48,
            "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 16, "linear_key_head_dim": 8, "linear_value_head_dim": 8,
            "linear_num_key_heads": 2, "linear_num_value_heads": 4,
            "layer_types": ["linear_attention", "full_attention"], "use_cache": False,
            "max_position_embeddings": 64,
            "rope_parameters": {
                "rope_type": "default", "rope_theta": 1000000,
                "partial_rotary_factor": 0.25, "mrope_section": [0, 1, 1],
                "mrope_interleaved": True,
            },
        },
        vision_config={
            "depth": 1, "hidden_size": 16, "intermediate_size": 32, "num_heads": 2,
            "patch_size": 2, "temporal_patch_size": 1, "spatial_merge_size": 1,
            "out_hidden_size": 32, "num_position_embeddings": 16,
        },
        image_token_id=28, video_token_id=29, vision_start_token_id=30, vision_end_token_id=31,
    )
    config._attn_implementation = "sdpa"
    base = Qwen3_5ForConditionalGeneration(config).to(dtype=torch.bfloat16)
    initial_base = {name: value.clone() for name, value in base.state_dict().items()}
    frozen_storage = {id(parameter): (parameter.data_ptr(), parameter.dtype)
                      for parameter in base.parameters()}
    model = prepare_hybrid_lora(base, rank=16)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    assert all(parameter.dtype == torch.float32 for parameter in parameters)
    assert {id(parameter): (parameter.data_ptr(), parameter.dtype)
            for parameter in model.parameters() if not parameter.requires_grad} == frozen_storage
    cuda_rng = torch.Generator(device="cpu").manual_seed(19)

    def cpu_tensor(value, *, dtype, device):
        assert device == "cuda:0"
        return torch.tensor(value, dtype=dtype, device="cpu")

    proxy = SimpleNamespace(
        tensor=cpu_tensor, long=torch.long, float64=torch.float64,
        nn=torch.nn, isfinite=torch.isfinite,
        manual_seed=torch.manual_seed, inference_mode=torch.inference_mode,
        get_rng_state=torch.get_rng_state, set_rng_state=torch.set_rng_state,
        cuda=SimpleNamespace(
            get_rng_state=lambda device: cuda_rng.get_state(),
            set_rng_state=lambda value, device: cuda_rng.set_state(value),
        ),
    )
    accuracy_rows = [
        {"input_ids": [2, 3] + list(range(4, 4 + count)),
         "attention_mask": [1] * (count + 2),
         "labels": [-100, -100] + list(range(4, 4 + count))}
        for count in (2, 8)
    ]
    accuracy_samples = [
        {"row_index": index, "source_row_index": index,
         "source_row_sha256": fingerprint(["cpu-accuracy-fixture", index]),
         "action_name": "cpu_fixture", "input_tokens": len(row["input_ids"]),
         "supervised_tokens": sum(label != -100 for label in row["labels"])}
        for index, row in enumerate(accuracy_rows)
    ]

    class FixedLogits(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fail = False

        def forward(self, **batch):
            if self.fail:
                raise RuntimeError("CPU calibration fixture forward failure")
            predictions = batch["shift_labels"][0].tolist()
            incorrect = [0] if len(predictions) == 2 else [0, len(predictions) - 1]
            for position in incorrect:
                predictions[position] = (predictions[position] + 1) % 32
            logits = torch.zeros((1, len(predictions), 32))
            logits[0, torch.arange(len(predictions)), predictions] = 10
            return SimpleNamespace(logits=logits)

    fixed = FixedLogits().train()
    saved_rng = sft._rng_state(proxy)
    events = []
    accuracy = sft._calibrate(
        proxy, fixed, accuracy_rows, [0, 1], lambda event, detail: events.append((event, detail)),
        samples=accuracy_samples, seed=23,
    )
    assert [(row["correct_tokens"], row["supervised_tokens"]) for row in accuracy] == [(1, 2), (6, 8)]
    assert sft.summarize_calibration(accuracy)["token_accuracy"] == 7 / 10
    assert [row["source_row_sha256"] for row in accuracy] == [
        sample["source_row_sha256"] for sample in accuracy_samples
    ]
    assert sum(detail["supervised_tokens"] for event, detail in events
               if event == "calibration_started") == 10
    assert fixed.training
    assert random.getstate() == saved_rng["python"]
    assert torch.equal(torch.get_rng_state(), saved_rng["torch_cpu"])
    assert torch.equal(cuda_rng.get_state(), saved_rng["torch_cuda"])
    legacy_accuracy = sft._calibrate(proxy, fixed, accuracy_rows, [0, 1], lambda *args: None)
    assert all(set(row) == {
        "row_index", "input_tokens", "supervised_tokens", "loss", "prediction_sha256",
    } for row in legacy_accuracy)
    assert [row["prediction_sha256"] for row in legacy_accuracy] == [
        row["prediction_sha256"] for row in accuracy
    ]
    fixed.fail = True
    try:
        sft._calibrate(
            proxy, fixed, accuracy_rows, [0, 1], lambda *args: None, samples=accuracy_samples,
        )
    except RuntimeError as error:
        assert str(error) == "CPU calibration fixture forward failure"
    else:
        raise AssertionError("CPU calibration fixture must exercise a forward failure")
    assert fixed.training
    assert random.getstate() == saved_rng["python"]
    assert torch.equal(torch.get_rng_state(), saved_rng["torch_cpu"])
    assert torch.equal(cuda_rng.get_state(), saved_rng["torch_cuda"])

    rows = [
        {"input_ids": [2, 3] + [4 + index] * (index + 1),
         "attention_mask": [1] * (index + 3),
         "labels": [-100, -100] + [4 + index] * (index + 1)}
        for index in range(9)
    ]
    plan = {
        "recipe": {**sft.RECIPE, "updates": 50},
        "schedule": sft.make_schedule(9, 50),
        "encoded_lengths": [
            {"input_tokens": len(row["input_ids"]),
             "supervised_tokens": sum(label != -100 for label in row["labels"])}
            for row in rows
        ],
    }
    native_indices = [0, 1, 8]
    native_samples = [
        {"row_index": index, "source_row_index": index,
         "source_row_sha256": fingerprint(["tiny-random-cpu-fixture", index]),
         "action_name": "cpu_fixture", **plan["encoded_lengths"][index]}
        for index in native_indices
    ]
    native_before = sft._calibrate(
        proxy, model, rows, native_indices, lambda *args: None, samples=native_samples,
    )
    first_group = [rows[index] for index in plan["schedule"][0]["rows"]]
    actual = sft.accumulate_group(proxy, model, first_group, lambda *args: None)
    actual_gradients = [parameter.grad.clone() for parameter in parameters]
    model.zero_grad(set_to_none=True)
    expected_loss = 0
    target_count = sum(sum(label != -100 for label in row["labels"]) for row in first_group)
    for row in first_group:
        batch = target_batch({name: torch.tensor([tokens]) for name, tokens in row.items()})
        output = model(**batch, num_items_in_batch=target_count)
        expected_loss += sft._loss_sum(torch, output.logits, batch["shift_labels"]) / target_count
    expected_loss.backward()
    assert math.isclose(actual["normalized_loss"], float(expected_loss.detach()), rel_tol=1e-6)
    assert all(torch.allclose(actual_gradient, parameter.grad, atol=1e-6, rtol=1e-5)
               for actual_gradient, parameter in zip(actual_gradients, parameters, strict=True))
    model.zero_grad(set_to_none=True)

    def optimizer_and_scheduler():
        recipe = sft.RECIPE
        optimizer = torch.optim.AdamW(
            parameters, lr=recipe["learning_rate"], betas=tuple(recipe["betas"]),
            eps=recipe["eps"], weight_decay=recipe["weight_decay"], foreach=False,
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: sft.learning_rate_multiplier(step, 50),
        )
        return optimizer, scheduler

    def update(optimizer, scheduler, index):
        draw = (random.random(), float(torch.rand(())), float(torch.rand((), generator=cuda_rng)))
        optimizer.zero_grad(set_to_none=True)
        group = [rows[row_index] for row_index in plan["schedule"][index]["rows"]]
        sft.accumulate_group(proxy, model, group, lambda *args: None)
        assert all(parameter.grad is not None and torch.isfinite(parameter.grad).all()
                   for parameter in parameters)
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        return draw

    optimizer, scheduler = optimizer_and_scheduler()
    expected_draws = []
    checkpoint_bytes = io.BytesIO()
    for index in range(50):
        expected_draws.append(update(optimizer, scheduler, index))
        if index == 9:
            torch.save({
                "adapter": get_peft_model_state_dict(model),
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "rng": sft._rng_state(proxy), "cursor": sft.cursor_for(plan, 10),
                "baseline_calibration": native_before, "after_calibration": None,
                "legacy_calibration": legacy_accuracy,
            }, checkpoint_bytes)
    expected_adapter = {name: value.clone()
                        for name, value in get_peft_model_state_dict(model).items()}
    expected_optimizer = copy.deepcopy(optimizer.state_dict())
    checkpoint_bytes.seek(0)
    state = torch.load(checkpoint_bytes, map_location="cpu", weights_only=True)
    assert state["cursor"] == sft.cursor_for(plan, 10)
    assert state["baseline_calibration"] == native_before
    assert state["after_calibration"] is None
    assert state["legacy_calibration"] == legacy_accuracy
    set_peft_model_state_dict(model, state["adapter"])
    optimizer, scheduler = optimizer_and_scheduler()
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    assert scheduler.last_epoch == 10
    assert optimizer.param_groups[0]["lr"] == 1e-4 * sft.learning_rate_multiplier(10, 50)
    sft._restore_rng(proxy, state["rng"])
    assert [update(optimizer, scheduler, index) for index in range(10, 50)] == expected_draws[10:]
    assert scheduler.last_epoch == 50
    assert optimizer.param_groups[0]["lr"] == 0
    assert all(torch.equal(value, expected_adapter[name])
               for name, value in get_peft_model_state_dict(model).items())
    restored_optimizer = optimizer.state_dict()
    assert restored_optimizer["param_groups"] == expected_optimizer["param_groups"]
    assert all(
        torch.equal(value, expected_optimizer["state"][index][key])
        for index, values in restored_optimizer["state"].items() for key, value in values.items()
    )
    model.eval()
    native_after = sft._calibrate(
        proxy, model, rows, native_indices, lambda *args: None, samples=native_samples,
    )
    batch = target_batch({name: torch.tensor([tokens]) for name, tokens in rows[1].items()})
    with torch.inference_mode():
        trained_output = model(**batch, num_items_in_batch=2)
    with tempfile.TemporaryDirectory(prefix="career-sft-cpu-fixture-") as directory:
        model.save_pretrained(directory, safe_serialization=True, save_embedding_layers=False,
                              selected_adapters=["default"])
        fresh = Qwen3_5ForConditionalGeneration(copy.deepcopy(config)).to(dtype=torch.bfloat16)
        fresh.load_state_dict(initial_base)
        reloaded = PeftModel.from_pretrained(
            fresh, directory, adapter_name="default", is_trainable=False,
            autocast_adapter_dtype=True, local_files_only=True,
        ).eval()
        reloaded.config.use_cache = reloaded.config.text_config.use_cache = False
        assert all(not parameter.requires_grad for parameter in reloaded.parameters())
        assert all(torch.equal(value, expected_adapter[name])
                   for name, value in get_peft_model_state_dict(reloaded).items())
        with torch.inference_mode():
            output = reloaded(**batch, num_items_in_batch=2)
        assert torch.equal(output.logits.argmax(-1), trained_output.logits.argmax(-1))
        assert torch.allclose(output.loss, trained_output.loss, atol=1e-6, rtol=1e-5)
        native_reloaded = sft._calibrate(
            proxy, reloaded, rows, native_indices, lambda *args: None, samples=native_samples,
        )
        sft.compare_calibration(
            native_after, native_reloaded, sft.RECIPE["calibration"], require_reload_match=True,
        )
        assert sft.summarize_calibration(native_after) == sft.summarize_calibration(native_reloaded)
        assert sft.summarize_calibration(native_before)["supervised_tokens"] == 12
    assert not torch.cuda.is_initialized()
    print(json.dumps({"scope": "tiny_random_cpu_fixture", "normalization": True,
                      "checkpoint10_resume50": True, "rng_restore": True,
                      "fresh_peft_reload": True, "supervised_accuracy": True,
                      "pooled_accuracy_correct_tokens": 7, "pooled_accuracy_supervised_tokens": 10,
                      "legacy_metrics_preserved": True, "cuda_initialized": False}))


def test_installed_training_packages_cpu_preflight_is_process_isolated():
    if importlib.util.find_spec("torch") is None:
        pytest.skip("optional training packages are installed in the separate training environment")
    source = str(Path(__file__).resolve())
    code = (
        "import runpy\n"
        f"namespace = runpy.run_path({source!r})\n"
        "namespace['_native_cpu_preflight']()\n"
    )
    environment = dict(sft.os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1",
                       OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    result = subprocess.run(
        [sys.executable, "-B", "-c", code], cwd=Path(source).parents[1], env=environment,
        capture_output=True, text=True, check=True,
    )
    assert '"checkpoint10_resume50": true' in result.stdout
    assert '"cuda_initialized": false' in result.stdout
    assert "torch" not in sys.modules
