"""CPU-only synthetic fixtures exercise the registered serving harness."""

import argparse
import json
import shutil
import subprocess
import sys
import weakref
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import career_9b_pilot as pilot
from scripts import career_9b_sft as sft
from scripts.inspect_training_assets import file_identity, file_sha256
from wll.protocol import fingerprint


def registered_pilot(
    tmp_path, monkeypatch, *, mode="probe", stream=False, max_runtime_seconds=3600,
    inference_queue_capacity=0,
):
    monkeypatch.setattr(pilot, "ROOT", tmp_path)
    monkeypatch.setattr(pilot, "SOURCE_FILES", ("program.py",))
    monkeypatch.setattr(pilot, "PROJECT_GPU_LOCK", tmp_path / "project.lock")
    (tmp_path / "program.py").write_text("# Trusted synthetic fixture.\n")
    if stream:
        for name in pilot.STREAM_SOURCE_FILES:
            source = Path(__file__).resolve().parents[1] / name
            destination = tmp_path / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
    model = tmp_path / "model"
    model.mkdir()
    weight = model / "weight.bin"
    weight.write_bytes(b"synthetic fixture")
    assets = tmp_path / "assets.json"
    assets.write_text(json.dumps({
        "model": {"repo": "Qwen/Qwen3.5-9B", "revision": "fixture-revision",
                  "model_directory": str(model),
                  "files": {"weight.bin": {**file_identity(weight),
                                           "sha256": file_sha256(weight)}}},
        "environment": {"cuda_initialized": False, "packages": {}},
    }))
    config = tmp_path / "config"
    config.mkdir()
    policy = config / "gpu-policy.json"
    policy.write_text(json.dumps({
        "hostname": "amax", "allowed_gpus": {"0": "GPU-synthetic"},
        "gpu_index": 0, "gpu_uuid": "GPU-synthetic", "idle_seconds": 180, "poll_seconds": 15,
    }))
    plan_path = tmp_path / "plan.json"
    pilot.prepare(argparse.Namespace(
        assets=assets, policy=policy, run_id="synthetic-pilot-001",
        mode=mode, port=19001, output=plan_path, stream=stream,
        max_runtime_seconds=max_runtime_seconds,
        inference_queue_capacity=inference_queue_capacity,
    ))
    return plan_path, file_sha256(plan_path)


def test_registration_binds_sources_model_identity_and_one_use_queue(tmp_path, monkeypatch):
    path, digest = registered_pilot(tmp_path, monkeypatch)
    plan, _ = pilot.load_plan(path, digest)
    assert plan["recipe"]["thinking"] is False
    assert plan["recipe"]["text_prefill_adapter"] == "last_axis_qwen35_v1"
    assert plan["recipe"]["cpu_threads"] == 2
    assert plan["recipe"]["generation_max_time_seconds"] == 75
    assert plan["model_id"] == pilot.MODEL_ID
    assert set(plan["source_sha256"]) == set(pilot.SOURCE_FILES)
    assert "adapter" not in plan
    pilot.enqueue(path, digest)
    job = json.loads((tmp_path / "artifacts/gpu-idle-queue.json").read_text())
    assert job["id"] == "synthetic-pilot-001"
    assert "execute" in job["argv"]
    with pytest.raises(FileExistsError):
        pilot.enqueue(path, digest)


def test_changed_source_cannot_enter_queue(tmp_path, monkeypatch):
    path, digest = registered_pilot(tmp_path, monkeypatch)
    (tmp_path / "program.py").write_text("# Different trusted source.\n")
    with pytest.raises(ValueError, match="source changed"):
        pilot.enqueue(path, digest)
    assert not (tmp_path / "artifacts/gpu-idle-queue.json").exists()


def test_changed_cache_cannot_enter_queue(tmp_path, monkeypatch):
    path, digest = registered_pilot(tmp_path, monkeypatch)
    (tmp_path / "model/weight.bin").write_bytes(b"changed fixture")
    with pytest.raises(ValueError, match="cache changed"):
        pilot.enqueue(path, digest)


def test_unknown_child_exit_is_an_error_and_heartbeat_is_released(tmp_path, monkeypatch):
    path, digest = registered_pilot(tmp_path, monkeypatch)
    pilot.enqueue(path, digest)
    directory = tmp_path / "artifacts"
    (directory / "gpu-idle-job-synthetic-pilot-001.json").write_text(json.dumps({
        "status": "finished", "exit_code": None,
    }))
    with pytest.raises(RuntimeError, match="completion is unknown"):
        pilot.wait_for_job(path, digest)
    assert not (directory / "gpu-idle-heartbeat-synthetic-pilot-001").exists()


def test_model_failure_retains_private_cause(monkeypatch):
    engine = object.__new__(pilot.PilotChatEngine)
    events = []
    engine.event = lambda name, **details: events.append((name, details))

    def failed_generation(self, body):
        raise pilot.ModelExecutionError("RuntimeError") from RuntimeError("position shape mismatch")

    monkeypatch.setattr(pilot.ChatEngine, "complete", failed_generation)
    with pytest.raises(pilot.ModelExecutionError):
        engine.complete({})
    assert engine.last_failure == {
        "error_type": "RuntimeError", "detail": "position shape mismatch",
    }
    assert events == [("model_error_detail", engine.last_failure)]


def test_failed_service_cannot_receive_clean_closure_receipt(tmp_path, monkeypatch):
    from scripts import probe_allocator, serve_qwen38
    from wll import gpu_policy

    path, digest = registered_pilot(tmp_path, monkeypatch, mode="serve")

    class FailedEngine:
        failed = True
        last_failure = {"error_type": "RuntimeError", "detail": "synthetic failure"}

    @contextmanager
    def admitted(**configuration):
        yield {"gpu_uuid": "GPU-synthetic", "policy_sha256": file_sha256(path.parent / "config/gpu-policy.json")}

    @contextmanager
    def loaded(*arguments):
        yield FailedEngine()

    class FakeServer:
        def __init__(self, address, handler):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *arguments):
            pass

        def serve_forever(self):
            pass

    monkeypatch.setattr(gpu_policy, "acquire_gpu", admitted)
    monkeypatch.setattr(probe_allocator, "configure_allocator", lambda configuration: None)
    monkeypatch.setattr(pilot, "loaded_engine", loaded)
    monkeypatch.setattr(serve_qwen38, "make_handler", lambda engine: None)
    monkeypatch.setattr("http.server.ThreadingHTTPServer", FakeServer)
    with pytest.raises(RuntimeError, match="execution failure"):
        pilot.execute(path, digest)
    state = json.loads((tmp_path / "synthetic-pilot-001/status.json").read_text())
    assert state["status"] == "failed"
    assert state["model_failure"] == FailedEngine.last_failure


class FixtureTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt,
                            enable_thinking, return_dict=False):
        assert enable_thinking is False
        history = messages if add_generation_prompt else messages[:-1]
        text = "".join(f"<{row['role']}>{row['content']}</{row['role']}>" for row in history)
        text += "<assistant><think></think>"
        if not add_generation_prompt:
            text += messages[-1]["content"] + "</assistant>"
        return list(text.encode()) if tokenize else text

    def __call__(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return {"input_ids": list(text.encode())}


@pytest.fixture
def completed_sft(tmp_path, monkeypatch, request):
    separate_snapshots = getattr(request, "param", None) == "separate_snapshots"
    training_root = tmp_path / "training" if separate_snapshots else tmp_path
    service_root = tmp_path / "service" if separate_snapshots else tmp_path
    if separate_snapshots:
        source_root = Path(__file__).resolve().parents[1]
        sources = set(sft.SOURCE_FILES) | set(pilot.SOURCE_FILES) | {
            "wll/__init__.py", pilot.STREAM_SOURCE_FILE,
        }
        for root in (training_root, service_root):
            for name in sources:
                destination = root / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source_root / name, destination)
    else:
        for module in (pilot, sft):
            monkeypatch.setattr(module, "SOURCE_FILES", ("program.py",))
            monkeypatch.setattr(module, "PROJECT_GPU_LOCK", tmp_path / "project.lock")
        (training_root / "program.py").write_text("# Synthetic registered source.\n")
    for module in (pilot, sft):
        monkeypatch.setattr(module, "ROOT", training_root)
    model = training_root / "model"
    model.mkdir()
    files = {}
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json",
                 "chat_template.jinja", "model.safetensors.index.json",
                 "weight-source.json", "model-00001.safetensors"):
        path = model / name
        path.write_bytes(b"synthetic model file")
        files[name] = {**file_identity(path), "sha256": file_sha256(path)}
    if not separate_snapshots:
        monkeypatch.setattr(sft, "PACKAGES", ("fixture-package",))
    packages = {}
    for name in sft.PACKAGES:
        package = training_root / f"{name}.py"
        package.write_text("raise RuntimeError('optional package imported before GPU admission')\n")
        packages[name] = {"version": "fixture", "module_path": str(package)}
        if separate_snapshots:
            metadata = training_root / f"{name}-fixture.dist-info/METADATA"
            metadata.parent.mkdir()
            metadata.write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: fixture\n")
    distribution = SimpleNamespace(version="fixture", locate_file=lambda name: training_root)
    monkeypatch.setattr(sft.importlib.metadata, "distribution", lambda name: distribution)
    monkeypatch.setattr(pilot.importlib.metadata, "version", lambda name: "fixture")
    assets_path = training_root / "assets.json"
    assets_path.write_text(json.dumps({
        "model": {"repo": sft.MODEL_REPO, "revision": "fixture-revision",
                  "model_directory": str(model), "model_type": "qwen3_5",
                  "architectures": ["Qwen3_5ForConditionalGeneration"], "files": files},
        "environment": {"cuda_initialized": False, "packages": packages},
    }))
    policy_path = training_root / "config/gpu-policy.json"
    policy_path.parent.mkdir(exist_ok=True)
    policy_path.write_text(json.dumps({
        "hostname": "amax", "gpu_index": 0, "gpu_uuid": "GPU-fixture",
        "allowed_gpus": {"0": "GPU-fixture"}, "idle_seconds": 180, "poll_seconds": 15,
        "max_poll_gap_seconds": 35, "max_used_mib": 128,
        "max_utilization_percent": 1, "minimum_free_mib": 22528,
    }))
    episode_sha = fingerprint(["synthetic CPU episode"])
    rows = [{
        "messages": [{"role": "system", "content": "Return a JSON tool action."},
                     {"role": "user", "content": "Read the synthetic fixture."},
                     {"role": "assistant", "content": '{"name":"ticket_get","arguments":{}}'}],
        "target_role": "assistant", "task_id": "fixture-train_0", "scenario_id": "fixture-train",
        "split": "train", "source_model": "synthetic-source", "source_experience_id": None,
        "source_episode_hash": episode_sha, "step_index": 0,
        "target_selection": "exclude_observed_errors_v2",
    }]
    dataset_path = training_root / "dataset.jsonl"
    dataset_path.write_text(json.dumps(rows[0]) + "\n")
    manifest_path = training_root / "manifest.json"
    manifest_path.write_text(json.dumps({
        "schema_version": sft.DATA_SCHEMA, "dataset_sha256": file_sha256(dataset_path),
        "rows_sha256": fingerprint(rows), "row_count": 1,
        "exporter": "wll.training.export_first_attempt_examples", "evidence_scope": "real_model",
        "environment_kind": "ticket_benchmark", "allowed_train_scenarios": ["fixture-train"],
        "excluded_dev_scenarios": ["fixture-dev"], "excluded_test_scenarios": ["fixture-test"],
        "split_manifest_sha256": "1" * 64, "splits_frozen_before_collection": True,
        "content_policy": dict(sft.CONTENT_POLICY),
        "source_cost": {"known_prompt_tokens": 12, "known_completion_tokens": 4,
                        "observed_generation_seconds": 0.1, "observed_evaluation_seconds": 0.01,
                        "known_failures": 0, "infrastructure_errors": 0, "replayed_steps": 0},
        "episodes": [{
            key: rows[0][key] for key in (
                "source_episode_hash", "task_id", "scenario_id", "split", "source_model",
            )
        } | {
            "seed": 17, "branch": "first", "replayed_steps": 0, "success": True,
            "verified": True, "status": "complete", "cleanup_verified": True,
            "transport_failures": 0, "benchmark_plan_sha256": "2" * 64,
            "benchmark_report_sha256": "3" * 64, "backend_sha256": "4" * 64,
        }],
    }))
    training_path = training_root / "sft-plan.json"

    def encode(spec_path, spec_sha):
        assert file_sha256(spec_path) == spec_sha
        spec = json.loads(spec_path.read_text())
        encoded, audit = sft.encode_rows(rows, FixtureTokenizer(), spec["recipe"]["max_length"])
        Path(spec["encoded_path"]).write_text("".join(json.dumps(row) + "\n" for row in encoded))
        Path(spec["audit_path"]).write_text(json.dumps({**audit, "cuda_initialized": False}))

    sft.prepare(argparse.Namespace(
        assets=assets_path, policy=policy_path, dataset=dataset_path,
        data_manifest=manifest_path, data_manifest_sha256=file_sha256(manifest_path),
        run_id="fixture-sft", output=training_path, max_length=2048, updates=50,
        checkpoint_every=10, max_runtime_seconds=7200,
    ), cpu_encoder=encode)
    training_sha = file_sha256(training_path)
    training, _, _ = sft.load_plan(training_path, training_sha)
    output = Path(training["output_directory"])
    output.mkdir()
    tensors = {"base.linear_attn.lora_B.default.weight": "a" * 64,
               "base.self_attn.lora_B.default.weight": "b" * 64}
    stats = {"state_sha256": fingerprint(tensors), "tensor_sha256": tensors,
             "nonzero_b_tensors": {"linear_attn": 1, "self_attn": 1}, "tensor_count": 2}

    def writer(path):
        adapter = path / "adapter"
        adapter.mkdir()
        (adapter / "adapter_model.safetensors").write_bytes(b"synthetic adapter tensors")
        (adapter / "adapter_config.json").write_text(json.dumps({
            "base_model_name_or_path": str(model), "peft_type": "LORA", "task_type": "CAUSAL_LM",
            "r": 16, "lora_alpha": 32, "lora_dropout": 0, "bias": "none", "inference_mode": True,
        }))
        (adapter / "README.md").write_text("Synthetic adapter inventory entry.\n")
        (path / "training-state.pt").write_bytes(b"synthetic optimizer state")

    cursor = sft.cursor_for(training, 50)
    pointer = sft.register_checkpoint(training, training_sha, "initial", cursor, writer, stats)
    quantization = {
        "linear4bit_layers": 2, "parameter_devices": ["cuda:0"],
        "quantization_config": {"load_in_4bit": True, "bnb_4bit_quant_type": "nf4",
                                "bnb_4bit_use_double_quant": True,
                                "bnb_4bit_compute_dtype": "bfloat16"},
    }
    reloaded = [{"row_index": index, **training["encoded_lengths"][index],
                 "loss": 0.5, "prediction_sha256": "c" * 64}
                for index in training["calibration_rows"]]
    comparisons = sft.compare_calibration(
        reloaded, reloaded, training["recipe"]["calibration"], require_reload_match=True,
    )
    reload = {
        "passed": True, "fresh_base_reload": True, "adapter_tensors_equal": True,
        "method": training["recipe"]["calibration"]["method"],
        "workflow_improvement_evaluated": False, "quantization": quantization,
        "after_repeat": comparisons, "after_reload": comparisons,
        "reloaded_calibration": reloaded,
        "trained_lora": {"trained_adapter_sha256": stats["state_sha256"],
                         "initial_adapter_sha256": "d" * 64, "changed_tensor_count": 2,
                         "changed_attention_families": ["linear_attn", "self_attn"],
                         "nonzero_b_tensors": stats["nonzero_b_tensors"]},
    }
    status = {"status": "complete", "attempt_id": "initial", "plan_path": str(training_path),
              "plan_sha256": training_sha, "cursor": cursor, "final_checkpoint": pointer,
              "reload_validation": reload, "finished_utc": "2026-11-22T00:00:00+00:00"}
    attempt = output / "attempts/initial"
    attempt.mkdir(parents=True)
    for path, document in (
        (output / "status.json", status), (attempt / "status.json", status),
        (attempt / "reload-validation.json", reload),
        (output / "run.json", sft.checkpoint_bindings(training, training_sha)),
    ):
        path.write_text(json.dumps(document))
    if separate_snapshots:
        service_policy = service_root / "config/gpu-policy.json"
        service_policy.parent.mkdir()
        shutil.copyfile(policy_path, service_policy)
        policy_path = service_policy
        for module in (pilot, sft):
            monkeypatch.setattr(module, "ROOT", service_root)
    return SimpleNamespace(
        assets=assets_path, policy=policy_path, training_path=training_path,
        training_sha=training_sha, training=training, output=output, attempt=attempt,
        pointer=pointer, stats=stats, quantization=quantization, reload=reload, status=status,
        writer=writer, training_root=training_root, service_root=service_root,
    )


def register_adapter_pilot(fixture, *, mode="serve", stream=False, inference_queue_capacity=0):
    path = fixture.service_root / "adapter-pilot-plan.json"
    pilot.prepare(argparse.Namespace(
        assets=fixture.assets, policy=fixture.policy, run_id="fixture-adapter-pilot",
        mode=mode, port=19001, output=path, stream=stream,
        inference_queue_capacity=inference_queue_capacity,
        adapter_checkpoint=Path(fixture.pointer["registration_path"]),
        adapter_checkpoint_sha256=fixture.pointer["registration_sha256"],
    ))
    return path, file_sha256(path)


@pytest.mark.parametrize("completed_sft", ["separate_snapshots"], indirect=True)
def test_adapter_service_validates_original_training_snapshot_without_mutation(completed_sft):
    root = completed_sft.training_root
    original_files = {
        str(path.relative_to(root)): file_sha256(path)
        for path in root.rglob("*") if path.is_file()
    }
    assert pilot.ROOT == sft.ROOT == completed_sft.service_root != root
    assert original_files["scripts/career_9b_sft.py"] == file_sha256(Path(sft.__file__))
    path, digest = register_adapter_pilot(completed_sft)
    plan, assets = pilot.load_plan(path, digest)
    assert plan["source_root"] == str(completed_sft.service_root)
    assert set(plan["source_sha256"]) == set(pilot.SOURCE_FILES) | set(sft.SOURCE_FILES)
    assert plan["adapter"]["training_source_sha256"] == completed_sft.training["source_sha256"]
    assert plan["adapter"]["training_plan_sha256"] == completed_sft.training_sha
    assert plan["adapter"]["checkpoint_sha256"] == completed_sft.pointer["registration_sha256"]
    assert assets == json.loads(completed_sft.assets.read_text())
    assert pilot.ROOT == sft.ROOT == completed_sft.service_root
    assert {
        str(item.relative_to(root)): file_sha256(item)
        for item in root.rglob("*") if item.is_file()
    } == original_files
    assert not list(root.rglob("__pycache__"))
    assert not (root / "adapter-pilot-plan.json").exists()


@pytest.mark.parametrize("completed_sft", ["separate_snapshots"], indirect=True)
def test_separate_snapshot_baseline_keeps_original_source_inventory(completed_sft):
    path = completed_sft.service_root / "baseline-pilot-plan.json"
    pilot.prepare(argparse.Namespace(
        assets=completed_sft.assets, policy=completed_sft.policy, run_id="fixture-baseline-pilot",
        mode="probe", port=19001, output=path,
    ))
    plan, _ = pilot.load_plan(path, file_sha256(path))
    assert plan["model_id"] == pilot.MODEL_ID
    assert set(plan["source_sha256"]) == set(pilot.SOURCE_FILES)
    assert "adapter" not in plan


@pytest.mark.parametrize("completed_sft", ["separate_snapshots"], indirect=True)
@pytest.mark.parametrize("relative", [
    "scripts/career_9b_sft.py", "scripts/target_logits.py", "wll/training.py",
])
def test_current_serving_sft_helpers_are_bound_independently_of_training(completed_sft, relative):
    path, digest = register_adapter_pilot(completed_sft)
    helper = completed_sft.service_root / relative
    helper.write_bytes(helper.read_bytes() + b"\n# Changed serving snapshot helper.\n")
    with pytest.raises(ValueError, match="pilot source changed"):
        pilot.enqueue(path, digest)
    for name, original_sha in completed_sft.training["source_sha256"].items():
        assert file_sha256(completed_sft.training_root / name) == original_sha
    assert file_sha256(completed_sft.training_path) == completed_sft.training_sha
    assert file_sha256(completed_sft.pointer["registration_path"]) == completed_sft.pointer["registration_sha256"]
    assert not (completed_sft.service_root / "artifacts/gpu-idle-queue.json").exists()


@pytest.mark.parametrize("completed_sft", ["separate_snapshots"], indirect=True)
@pytest.mark.parametrize("phase", ["prepare", "enqueue"])
def test_original_training_script_tamper_is_rejected_before_import(
    completed_sft, monkeypatch, phase,
):
    if phase == "enqueue":
        path, digest = register_adapter_pilot(completed_sft)
    script = completed_sft.training_root / "scripts/career_9b_sft.py"
    script.write_bytes(script.read_bytes() + b"\nraise RuntimeError('tampered source loaded')\n")
    monkeypatch.setattr(pilot.subprocess, "run",
                        lambda *args, **kwargs: pytest.fail("tampered training source was imported"))
    with pytest.raises(ValueError, match="registered training source changed"):
        if phase == "prepare":
            register_adapter_pilot(completed_sft)
        else:
            pilot.enqueue(path, digest)
    assert sft.ROOT == completed_sft.service_root
    assert not (completed_sft.service_root / "artifacts/gpu-idle-queue.json").exists()
    if phase == "prepare":
        assert not (completed_sft.service_root / "adapter-pilot-plan.json").exists()


@pytest.mark.parametrize("completed_sft", ["separate_snapshots"], indirect=True)
@pytest.mark.parametrize("change", ["entry", "version"])
def test_original_training_package_drift_is_rejected_before_enqueue(completed_sft, change):
    path, digest = register_adapter_pilot(completed_sft)
    root = completed_sft.training_root
    if change == "entry":
        (root / "torch.py").write_text("# Changed synthetic package entry.\n")
    else:
        (root / "torch-fixture.dist-info/METADATA").write_text(
            "Metadata-Version: 2.1\nName: torch\nVersion: changed\n",
        )
    with pytest.raises(ValueError, match="recorded training snapshot validation failed"):
        pilot.enqueue(path, digest)
    assert not (completed_sft.service_root / "artifacts/gpu-idle-queue.json").exists()
    assert sft.ROOT == completed_sft.service_root


def test_adapter_registration_pins_identity_full_inventory_and_completion(completed_sft):
    path, digest = register_adapter_pilot(completed_sft)
    plan, _ = pilot.load_plan(path, digest)
    adapter = plan["adapter"]
    assert plan["model_id"] == f"{pilot.ADAPTER_MODEL_PREFIX}-{completed_sft.pointer['registration_sha256']}"
    assert plan["model_id"] != pilot.MODEL_ID
    assert adapter["training_plan_sha256"] == completed_sft.training_sha
    assert adapter["adapter_state_sha256"] == completed_sft.stats["state_sha256"]
    assert set(adapter["adapter_files"]) == {
        "adapter_model.safetensors", "adapter_config.json", "README.md",
    }
    assert adapter["adapter_sha256"] == fingerprint(adapter["adapter_files"])
    for receipt in adapter["evidence_files"].values():
        assert file_sha256(receipt["path"]) == receipt["sha256"]
    pilot.enqueue(path, digest)
    assert (pilot.ROOT / "artifacts/gpu-idle-queue.json").exists()


@pytest.mark.parametrize("relative", [
    "payload/adapter/adapter_model.safetensors", "payload/adapter/adapter_config.json",
    "payload/adapter/README.md", "payload/training-state.pt", "registration.json",
])
def test_adapter_payload_and_receipt_tamper_cannot_enter_queue(completed_sft, relative):
    path, digest = register_adapter_pilot(completed_sft)
    item = Path(completed_sft.pointer["registration_path"]).parent / relative
    item.write_bytes(item.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="registration changed|payload changed"):
        pilot.enqueue(path, digest)
    assert not (pilot.ROOT / "artifacts/gpu-idle-queue.json").exists()


@pytest.mark.parametrize("relative", [
    "program.py", "assets.json", "model/model-00001.safetensors", "sft-plan.json",
    "dataset.jsonl", "manifest.json", "fixture-package.py", "config/gpu-policy.json",
])
def test_adapter_training_bindings_cannot_drift_before_queue(completed_sft, relative):
    path, digest = register_adapter_pilot(completed_sft)
    item = pilot.ROOT / relative
    item.write_bytes(item.read_bytes() + b"\n")
    with pytest.raises(ValueError):
        pilot.enqueue(path, digest)
    assert not (pilot.ROOT / "artifacts/gpu-idle-queue.json").exists()


@pytest.mark.parametrize("relative", [
    "status.json", "attempts/initial/status.json", "run.json",
    "latest-checkpoint.json", "attempts/initial/reload-validation.json",
])
def test_adapter_completion_receipts_are_frozen_before_enqueue(completed_sft, relative):
    path, digest = register_adapter_pilot(completed_sft)
    item = completed_sft.output / relative
    item.write_text(item.read_text() + "\n")
    with pytest.raises(ValueError, match="pilot adapter registration changed"):
        pilot.enqueue(path, digest)


@pytest.mark.parametrize("status", ["training", "reload", "failed", "interrupted"])
def test_unfinished_sft_cannot_register_adapter(completed_sft, status):
    state = {**completed_sft.status, "status": status}
    (completed_sft.output / "status.json").write_text(json.dumps(state))
    with pytest.raises(ValueError, match="completed SFT training"):
        register_adapter_pilot(completed_sft)
    assert not (pilot.ROOT / "adapter-pilot-plan.json").exists()


@pytest.mark.parametrize(("field", "value"), [
    ("passed", False), ("fresh_base_reload", False), ("adapter_tensors_equal", False),
    ("after_repeat", []), ("after_reload", []),
    ("quantization", {"linear4bit_layers": 2, "parameter_devices": ["cpu"]}),
    ("trained_lora", {"trained_adapter_sha256": "f" * 64}),
])
def test_incomplete_reload_evidence_cannot_register_adapter(completed_sft, field, value):
    reload = {**completed_sft.reload, field: value}
    state = {**completed_sft.status, "reload_validation": reload}
    for path, document in (
        (completed_sft.output / "status.json", state),
        (completed_sft.attempt / "status.json", state),
        (completed_sft.attempt / "reload-validation.json", reload),
    ):
        path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="reload|tensor identity"):
        register_adapter_pilot(completed_sft)


def test_only_latest_completed_registered_checkpoint_can_be_served(completed_sft):
    previous = sft.register_checkpoint(
        completed_sft.training, completed_sft.training_sha, "older",
        sft.cursor_for(completed_sft.training, 40), completed_sft.writer, completed_sft.stats,
    )
    completed_sft.pointer = previous
    with pytest.raises(ValueError, match="final completed checkpoint"):
        register_adapter_pilot(completed_sft)


def test_completed_checkpoint_must_also_be_latest(completed_sft):
    path, digest = register_adapter_pilot(completed_sft)
    sft.register_checkpoint(
        completed_sft.training, completed_sft.training_sha, "newer",
        sft.cursor_for(completed_sft.training, 50), completed_sft.writer, completed_sft.stats,
    )
    with pytest.raises(ValueError, match="latest checkpoint differs"):
        pilot.enqueue(path, digest)


def test_completed_reload_resume_can_serve_the_previously_registered_final_checkpoint(completed_sft):
    resumed = {**completed_sft.status, "attempt_id": "reload-resume",
               "resume_registration_path": completed_sft.pointer["registration_path"],
               "resume_registration_sha256": completed_sft.pointer["registration_sha256"]}
    (completed_sft.attempt / "status.json").write_text(json.dumps(
        {**completed_sft.status, "status": "interrupted"},
    ))
    attempt = completed_sft.output / "attempts/reload-resume"
    attempt.mkdir()
    (attempt / "status.json").write_text(json.dumps(resumed))
    (attempt / "reload-validation.json").write_text(json.dumps(completed_sft.reload))
    (completed_sft.output / "status.json").write_text(json.dumps(resumed))
    path, digest = register_adapter_pilot(completed_sft)
    plan, _ = pilot.load_plan(path, digest)
    assert plan["adapter"]["checkpoint_sha256"] == completed_sft.pointer["registration_sha256"]
    assert plan["adapter"]["evidence_files"]["attempt_status"]["path"] == str(attempt / "status.json")


@pytest.mark.parametrize("missing", ["adapter_checkpoint", "adapter_checkpoint_sha256"])
def test_adapter_flags_are_required_together(tmp_path, monkeypatch, missing):
    path, _ = registered_pilot(tmp_path, monkeypatch)
    args = argparse.Namespace(
        assets=tmp_path / "assets.json", policy=tmp_path / "config/gpu-policy.json",
        run_id="other-pilot", mode="serve", port=19001, output=path.parent / "other-plan.json",
        adapter_checkpoint=tmp_path / "registration.json", adapter_checkpoint_sha256="a" * 64,
    )
    setattr(args, missing, None)
    with pytest.raises(ValueError, match="required together"):
        pilot.prepare(args)
    assert not args.output.exists()


def test_adapter_cli_preserves_baseline_defaults_and_exposes_direct_flags(monkeypatch, tmp_path):
    captured = []
    monkeypatch.setattr(pilot, "prepare", captured.append)
    argv = ["prepare", "--assets", str(tmp_path / "assets.json"),
            "--policy", str(tmp_path / "policy.json"), "--run-id", "fixture",
            "--mode", "serve", "--output", str(tmp_path / "plan.json")]
    assert pilot.main(argv) == 0
    assert captured[-1].stream is False
    assert captured[-1].adapter_checkpoint is None
    assert captured[-1].adapter_checkpoint_sha256 is None
    assert pilot.main(argv + ["--adapter-checkpoint", str(tmp_path / "registration.json"),
                              "--adapter-checkpoint-sha256", "a" * 64]) == 0
    assert captured[-1].adapter_checkpoint == tmp_path / "registration.json"
    assert captured[-1].adapter_checkpoint_sha256 == "a" * 64


def test_wrong_checkpoint_hash_fails_before_pilot_registration(completed_sft):
    completed_sft.pointer["registration_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="checkpoint registration changed"):
        register_adapter_pilot(completed_sft)
    assert not (pilot.ROOT / "adapter-pilot-plan.json").exists()


def test_an_unregistered_adapter_directory_cannot_replace_checkpoint_receipt(completed_sft):
    completed_sft.pointer = {
        "registration_path": str(pilot.ROOT / "assets.json"),
        "registration_sha256": file_sha256(pilot.ROOT / "assets.json"),
    }
    with pytest.raises(ValueError, match="registered SFT checkpoint receipt"):
        register_adapter_pilot(completed_sft)


def test_pilot_import_and_cli_help_keep_optional_packages_unimported():
    code = (
        "import sys\n"
        "from scripts import career_9b_pilot\n"
        "try:\n"
        "    career_9b_pilot.main(['prepare', '--help'])\n"
        "except SystemExit as error:\n"
        "    assert error.code == 0\n"
        "assert not {'torch', 'transformers', 'peft', 'bitsandbytes'} & sys.modules.keys()\n"
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", code], cwd=Path(__file__).resolve().parents[1],
        capture_output=True, text=True, check=True,
    )
    assert "--adapter-checkpoint" in result.stdout


@pytest.fixture
def admitted_runtime(monkeypatch):
    from scripts import nf4_loader, probe_allocator, text_chunked_prefill
    from wll import gpu_policy

    calls = []
    base = SimpleNamespace(generation_config=SimpleNamespace())
    model = SimpleNamespace(
        generation_config=base.generation_config, eval=lambda: model,
        parameters=lambda: [SimpleNamespace(requires_grad=False)],
    )

    def optional_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name in {"torch", "transformers", "peft"}:
            assert "admitted" in calls
        return original_import(name, globals, locals, fromlist, level)

    import builtins

    original_import = builtins.__import__
    monkeypatch.setattr(builtins, "__import__", optional_import)

    def load_adapter(loaded_base, directory, **options):
        assert loaded_base is base and base.chunked_prefill is True
        calls.append(("peft", directory, options))
        return model

    @contextmanager
    def admitted(**configuration):
        calls.append("admitted")
        calls.append(configuration)
        monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
            set_num_threads=lambda count: calls.append(("threads", count)),
            cuda=SimpleNamespace(empty_cache=lambda: calls.append("cleanup")),
        ))
        monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: "tokenizer"),
        ))
        monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(
            PeftModel=SimpleNamespace(from_pretrained=load_adapter),
        ))
        yield {"gpu_uuid": json.loads(Path(configuration["policy_path"]).read_text())["gpu_uuid"],
               "policy_sha256": file_sha256(configuration["policy_path"])}

    monkeypatch.setattr(gpu_policy, "acquire_gpu", admitted)
    monkeypatch.setattr(gpu_policy, "verify_cuda", lambda torch: calls.append("verify_cuda"))
    monkeypatch.setattr(probe_allocator, "configure_allocator", lambda mode: calls.append("allocator"))
    monkeypatch.setattr(probe_allocator, "memory", lambda torch: {})
    monkeypatch.setattr(nf4_loader, "load_nf4", lambda *args: base)
    monkeypatch.setattr(nf4_loader, "inspect_nf4", lambda *args: {
        "linear4bit_layers": 2, "quantized_module_names": ["synthetic-module"],
    })
    monkeypatch.setattr(text_chunked_prefill, "install_text_chunked_prefill",
                        lambda loaded_base: setattr(loaded_base, "chunked_prefill", True))
    return SimpleNamespace(calls=calls, base=base, model=model)


@pytest.mark.parametrize("adapter_enabled", [False, True])
def test_probe_uses_admitted_nf4_loader_and_attests_actual_model(
    tmp_path, monkeypatch, completed_sft, admitted_runtime, adapter_enabled,
):
    if adapter_enabled:
        path, digest = register_adapter_pilot(completed_sft, mode="probe")
        monkeypatch.setattr(sft, "_adapter_stats", lambda torch, model: completed_sft.stats)
    else:
        path = tmp_path / "base-pilot-plan.json"
        pilot.prepare(argparse.Namespace(
            assets=completed_sft.assets, policy=completed_sft.policy, run_id="fixture-base-pilot",
            mode="probe", port=19001, output=path,
        ))
        digest = file_sha256(path)
    plan, _ = pilot.load_plan(path, digest)

    def complete(engine, body):
        assert body["model"] == engine.model_id == plan["model_id"]
        assert engine.model is (admitted_runtime.model if adapter_enabled else admitted_runtime.base)
        return {"choices": [{"message": {"content": '{"name":"tools.list","arguments":{}}'}}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 2}, "generation_seconds": 0.01}

    monkeypatch.setattr(pilot.PilotChatEngine, "complete", complete)
    pilot.execute(path, digest)
    backend = json.loads((Path(plan["output_directory"]) / "backend.json").read_text())
    state = json.loads((Path(plan["output_directory"]) / "status.json").read_text())
    assert state["status"] == "probe_completed"
    assert state["task_results_measured"] is False
    assert state["cleanup_verified"] is True
    assert backend["recipe"]["text_prefill_adapter"] == "last_axis_qwen35_v1"
    assert backend["recipe"]["cpu_threads"] == 2
    assert admitted_runtime.base.generation_config.max_time == 75
    assert admitted_runtime.calls[-1] == "cleanup"
    assert admitted_runtime.calls[1] == "admitted"
    assert admitted_runtime.calls[2]["lock_path"] == pilot.PROJECT_GPU_LOCK
    if adapter_enabled:
        assert backend["model_id"] != backend["base_model_id"] == pilot.MODEL_ID
        assert backend["model_kind"] == "sft_adapter"
        assert backend["adapter"]["checkpoint_sha256"] == completed_sft.pointer["registration_sha256"]
        assert backend["adapter"]["training_plan_sha256"] == completed_sft.training_sha
        assert backend["adapter"]["adapter_state_sha256"] == completed_sft.stats["state_sha256"]
        assert backend["adapter"]["adapter_sha256"] == plan["adapter"]["adapter_sha256"]
        assert backend["adapter"]["training_policy_sha256"] == completed_sft.training["policy_sha256"]
        assert backend["gpu_policy_sha256"] == plan["policy_sha256"]
        assert backend["adapter"]["reload_validation_sha256"] == file_sha256(
            completed_sft.attempt / "reload-validation.json",
        )
        peft_call = next(call for call in admitted_runtime.calls if isinstance(call, tuple) and call[0] == "peft")
        assert peft_call[2] == {
            "adapter_name": "default", "is_trainable": False,
            "autocast_adapter_dtype": True, "local_files_only": True,
        }
    else:
        assert "adapter" not in backend
        assert not any(isinstance(call, tuple) and call[0] == "peft" for call in admitted_runtime.calls)


def test_loaded_adapter_tensor_mismatch_fails_before_ready_or_probe(
    completed_sft, admitted_runtime, monkeypatch,
):
    path, digest = register_adapter_pilot(completed_sft, mode="probe")
    monkeypatch.setattr(sft, "_adapter_stats",
                        lambda torch, model: {**completed_sft.stats, "state_sha256": "f" * 64})
    monkeypatch.setattr(pilot.PilotChatEngine, "complete",
                        lambda *args: pytest.fail("unverified adapter reached generation"))
    with pytest.raises(ValueError, match="loaded adapter tensor identity"):
        pilot.execute(path, digest)
    output = pilot.ROOT / "fixture-adapter-pilot"
    state = json.loads((output / "status.json").read_text())
    assert state["status"] == "failed"
    assert not (output / "backend.json").exists()
    assert admitted_runtime.calls[-1] == "cleanup"


@pytest.mark.parametrize("change", [
    "payload", "extra_file", "checkpoint", "training_plan", "completion", "training_policy",
])
def test_adapter_tamper_during_loading_cannot_receive_attested_backend(
    completed_sft, admitted_runtime, monkeypatch, change,
):
    path, digest = register_adapter_pilot(completed_sft, mode="probe")

    def changed_stats(torch, model):
        checkpoint = Path(completed_sft.pointer["registration_path"])
        targets = {
            "payload": checkpoint.parent / "payload/adapter/README.md",
            "extra_file": checkpoint.parent / "payload/adapter/extra.json",
            "checkpoint": checkpoint,
            "training_plan": completed_sft.training_path,
            "completion": completed_sft.attempt / "reload-validation.json",
            "training_policy": Path(completed_sft.training["policy_path"]),
        }
        with targets[change].open("a") as stream:
            stream.write("\n")
        return completed_sft.stats

    monkeypatch.setattr(sft, "_adapter_stats", changed_stats)
    with pytest.raises(ValueError, match="loaded adapter"):
        pilot.execute(path, digest)
    assert not (pilot.ROOT / "fixture-adapter-pilot/backend.json").exists()
    assert admitted_runtime.calls[-1] == "cleanup"


def test_streaming_plan_binds_protocol_source_and_preserves_legacy_json_plan(tmp_path, monkeypatch):
    from scripts.career_streaming_service import STREAM_RECIPE

    path, digest = registered_pilot(tmp_path, monkeypatch, mode="serve", stream=True)
    plan, _ = pilot.load_plan(path, digest)
    assert plan["recipe"]["streaming"] == STREAM_RECIPE
    assert plan["source_sha256"][pilot.STREAM_SOURCE_FILE] == file_sha256(tmp_path / pilot.STREAM_SOURCE_FILE)
    assert set(plan["source_sha256"]) == set(pilot.SOURCE_FILES) | set(pilot.STREAM_SOURCE_FILES)
    assert plan["budget"]["allocator_limit_mib"] == 20480
    del plan["recipe"]["streaming"]
    del plan["job_wall_seconds"]
    for name in pilot.STREAM_SOURCE_FILES:
        del plan["source_sha256"][name]
    path.write_text(json.dumps(plan))
    legacy, _ = pilot.load_plan(path, file_sha256(path))
    assert "streaming" not in legacy["recipe"]
    assert set(legacy["source_sha256"]) == set(pilot.SOURCE_FILES)


@pytest.mark.parametrize("change", ["source", "inventory", "recipe", "null_recipe", "max_time", "cap"])
def test_streaming_binding_drift_cannot_enter_queue(tmp_path, monkeypatch, change):
    path, _ = registered_pilot(tmp_path, monkeypatch, mode="serve", stream=True)
    plan = json.loads(path.read_text())
    if change == "source":
        with (tmp_path / pilot.STREAM_SOURCE_FILE).open("a") as source:
            source.write("\n# Changed synthetic service source.\n")
    elif change == "inventory":
        del plan["source_sha256"][pilot.STREAM_SOURCE_FILE]
    elif change == "recipe":
        plan["recipe"]["streaming"]["request_timeout_seconds"] = 999
    elif change == "null_recipe":
        plan["recipe"]["streaming"] = None
    elif change == "max_time":
        plan["recipe"]["generation_max_time_seconds"] = 999
    else:
        plan["budget"]["allocator_limit_mib"] = 30000
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError):
        pilot.enqueue(path, file_sha256(path))
    assert not (tmp_path / "artifacts/gpu-idle-queue.json").exists()


def test_streaming_cli_is_explicit_and_keeps_json_default(monkeypatch, tmp_path):
    captured = []
    monkeypatch.setattr(pilot, "prepare", captured.append)
    arguments = ["prepare", "--assets", str(tmp_path / "assets.json"),
                 "--policy", str(tmp_path / "policy.json"), "--run-id", "fixture",
                 "--mode", "serve", "--output", str(tmp_path / "plan.json")]
    pilot.main(arguments)
    assert captured[-1].stream is False
    assert captured[-1].max_runtime_seconds == 3600
    assert captured[-1].inference_queue_capacity == 0
    pilot.main([*arguments, "--stream"])
    assert captured[-1].stream is True
    pilot.main([*arguments, "--stream", "--max-runtime-seconds", "7200"])
    assert captured[-1].max_runtime_seconds == 7200
    pilot.main([*arguments, "--stream", "--inference-queue-capacity", "4"])
    assert captured[-1].inference_queue_capacity == 4


def switch_service_gpu(fixture):
    policy = json.loads(fixture.policy.read_text())
    policy.update(gpu_index=7, gpu_uuid="GPU-fixture-7", allowed_gpus={"7": "GPU-fixture-7"})
    fixture.policy.write_text(json.dumps(policy))


@pytest.mark.parametrize("completed_sft", ["separate_snapshots"], indirect=True)
def test_new_adapter_plan_independently_binds_another_authorized_single_gpu(completed_sft):
    original_policy = Path(completed_sft.training["policy_path"])
    original_sha = file_sha256(original_policy)
    switch_service_gpu(completed_sft)
    path, digest = register_adapter_pilot(completed_sft, stream=True)
    plan, _ = pilot.load_plan(path, digest)
    assert plan["policy_sha256"] == file_sha256(completed_sft.policy) != original_sha
    assert plan["adapter"]["training_policy_path"] == str(original_policy)
    assert plan["adapter"]["training_policy_sha256"] == original_sha
    assert plan["adapter"]["training_plan_sha256"] == completed_sft.training_sha
    assert plan["adapter"]["checkpoint_sha256"] == completed_sft.pointer["registration_sha256"]
    assert plan["project_gpu_lock"] == completed_sft.training["project_gpu_lock"]
    assert file_sha256(original_policy) == original_sha
    assert file_sha256(completed_sft.training_path) == completed_sft.training_sha
    pilot.enqueue(path, digest)
    assert (pilot.ROOT / "artifacts/gpu-idle-queue.json").exists()


@pytest.mark.parametrize("completed_sft", ["separate_snapshots"], indirect=True)
@pytest.mark.parametrize("target", [
    "training_policy", "training_plan", "checkpoint", "reload_validation", "service_policy",
])
def test_gpu_switch_continues_validating_original_and_current_evidence(completed_sft, target):
    switch_service_gpu(completed_sft)
    path, digest = register_adapter_pilot(completed_sft)
    targets = {
        "training_policy": Path(completed_sft.training["policy_path"]),
        "training_plan": completed_sft.training_path,
        "checkpoint": Path(completed_sft.pointer["registration_path"]),
        "reload_validation": completed_sft.attempt / "reload-validation.json",
        "service_policy": completed_sft.policy,
    }
    with targets[target].open("a") as changed:
        changed.write("\n")
    with pytest.raises(ValueError):
        pilot.enqueue(path, digest)
    assert not (pilot.ROOT / "artifacts/gpu-idle-queue.json").exists()


@pytest.mark.parametrize("completed_sft", ["separate_snapshots"], indirect=True)
@pytest.mark.parametrize("field", ["training_policy_path", "training_policy_sha256"])
def test_original_training_policy_attestation_cannot_be_replaced(completed_sft, field):
    switch_service_gpu(completed_sft)
    path, _ = register_adapter_pilot(completed_sft)
    plan = json.loads(path.read_text())
    plan["adapter"][field] = str(completed_sft.policy) if field.endswith("path") else "f" * 64
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="adapter registration changed"):
        pilot.load_plan(path, file_sha256(path))


@pytest.mark.parametrize("completed_sft", ["separate_snapshots"], indirect=True)
def test_legacy_adapter_policy_binding_remains_readable_and_requires_matching_policy(completed_sft):
    path, _ = register_adapter_pilot(completed_sft)
    plan = json.loads(path.read_text())
    del plan["adapter"]["training_policy_path"]
    del plan["adapter"]["training_policy_sha256"]
    path.write_text(json.dumps(plan))
    legacy, _ = pilot.load_plan(path, file_sha256(path))
    assert "training_policy_sha256" not in legacy["adapter"]
    switch_service_gpu(completed_sft)
    plan["policy_sha256"] = file_sha256(completed_sft.policy)
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="admission identity differs"):
        pilot.load_plan(path, file_sha256(path))


@pytest.mark.parametrize("completed_sft", ["separate_snapshots"], indirect=True)
def test_policy_switch_preserves_exact_training_model_asset_binding(completed_sft):
    switch_service_gpu(completed_sft)
    assets = json.loads(completed_sft.assets.read_text())
    assets["model"]["revision"] = "different-fixture-revision"
    changed = completed_sft.service_root / "other-assets.json"
    changed.write_text(json.dumps(assets))
    completed_sft.assets = changed
    with pytest.raises(ValueError, match="model/assets/source or admission identity differs"):
        register_adapter_pilot(completed_sft)
    assert not (pilot.ROOT / "adapter-pilot-plan.json").exists()


@pytest.mark.parametrize("completed_sft", ["separate_snapshots"], indirect=True)
@pytest.mark.parametrize("queue_capacity", [0, 4])
def test_streaming_adapter_backend_attests_policies_and_cleanup(
    completed_sft, admitted_runtime, monkeypatch, queue_capacity,
):
    from scripts.career_streaming_service import (
        STREAM_RECIPE,
        StreamingChatEngine,
        inference_queue_recipe,
    )

    switch_service_gpu(completed_sft)
    path, digest = register_adapter_pilot(
        completed_sft, mode="probe", stream=True, inference_queue_capacity=queue_capacity,
    )
    monkeypatch.setattr(sft, "_adapter_stats", lambda torch, model: completed_sft.stats)
    completed = []
    original_close = StreamingChatEngine.close

    def complete(engine, body):
        assert isinstance(engine, StreamingChatEngine)
        assert engine.model is admitted_runtime.model
        assert engine.model.generation_config.max_time == 75
        assert engine.queue_capacity == queue_capacity
        return {"choices": [{"message": {"content": '{"name":"tools.list","arguments":{}}'}}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 2}, "generation_seconds": 0.01}

    def close(engine):
        assert "cleanup" not in admitted_runtime.calls
        original_close(engine)
        completed.append(engine.model is None and engine.tokenizer is None)

    monkeypatch.setattr(StreamingChatEngine, "complete", complete)
    monkeypatch.setattr(StreamingChatEngine, "close", close)
    plan, _ = pilot.load_plan(path, digest)
    pilot.execute(path, digest)
    output = Path(plan["output_directory"])
    backend = json.loads((output / "backend.json").read_text())
    state = json.loads((output / "status.json").read_text())
    assert completed == [True]
    assert backend["streaming"] == STREAM_RECIPE
    if queue_capacity:
        assert backend["inference_queue"] == plan["recipe"]["inference_queue"]
        assert backend["inference_queue"] == inference_queue_recipe(queue_capacity)
    else:
        assert "inference_queue" not in backend and "inference_queue" not in plan["recipe"]
    assert backend["server_sha256"] == plan["source_sha256"][pilot.STREAM_SOURCE_FILE]
    assert backend["source_sha256"] == plan["source_sha256"]
    assert backend["gpu_policy_sha256"] == file_sha256(completed_sft.policy)
    assert backend["gpu_uuid"] == "GPU-fixture-7"
    assert backend["adapter"]["training_policy_sha256"] == completed_sft.training["policy_sha256"]
    assert backend["adapter"]["training_policy_sha256"] != backend["gpu_policy_sha256"]
    assert state["cleanup_verified"] is True
    assert state["service_accounting"]["generation_attempts"] == 0
    assert state["task_results_measured"] is False


def test_failed_loader_frames_are_released_before_cuda_cleanup(tmp_path, monkeypatch, admitted_runtime):
    from scripts import nf4_loader

    path, digest = registered_pilot(tmp_path, monkeypatch)
    references = []

    class LoaderResource:
        pass

    def failed_load(*args):
        retained = LoaderResource()
        references.append(weakref.ref(retained))
        torch = sys.modules["torch"]
        original_cleanup = torch.cuda.empty_cache

        def cleanup():
            assert references[0]() is None
            original_cleanup()

        monkeypatch.setattr(torch.cuda, "empty_cache", cleanup)
        raise RuntimeError("synthetic partial NF4 loading failure")

    monkeypatch.setattr(nf4_loader, "load_nf4", failed_load)
    with pytest.raises(RuntimeError, match="partial NF4 loading failure"):
        pilot.execute(path, digest)
    state = json.loads((tmp_path / "synthetic-pilot-001/status.json").read_text())
    assert state["status"] == "failed"
    assert state["cleanup_verified"] is True
    assert references[0]() is None


@pytest.mark.parametrize("runtime", [1, 3600, 5400, 7200])
def test_streaming_prepare_freezes_job_runtime_and_queue_uses_the_same_limit(
    tmp_path, monkeypatch, runtime,
):
    path, digest = registered_pilot(
        tmp_path, monkeypatch, mode="serve", stream=True, max_runtime_seconds=runtime,
    )
    plan, _ = pilot.load_plan(path, digest)
    assert plan["job_wall_seconds"] == plan["budget"]["max_runtime_seconds"] == runtime
    pilot.enqueue(path, digest)
    job = json.loads((tmp_path / "artifacts/gpu-idle-queue.json").read_text())
    assert job["max_runtime_seconds"] == plan["job_wall_seconds"]


@pytest.mark.parametrize("runtime", [0, -1, 7201, True, 3600.0, "7200", None])
def test_streaming_prepare_rejects_invalid_job_runtime_before_registration(
    tmp_path, monkeypatch, runtime,
):
    with pytest.raises(ValueError, match="job runtime"):
        registered_pilot(
            tmp_path, monkeypatch, mode="serve", stream=True, max_runtime_seconds=runtime,
        )
    assert not (tmp_path / "plan.json").exists()


@pytest.mark.parametrize("change", ["budget", "wall", "bound", "type", "missing"])
def test_streaming_load_rejects_runtime_drift_before_queue_admission(tmp_path, monkeypatch, change):
    path, _ = registered_pilot(
        tmp_path, monkeypatch, mode="serve", stream=True, max_runtime_seconds=7200,
    )
    plan = json.loads(path.read_text())
    if change == "budget":
        plan["budget"]["max_runtime_seconds"] = 3600
    elif change == "wall":
        plan["job_wall_seconds"] = 3600
    elif change == "bound":
        plan["job_wall_seconds"] = plan["budget"]["max_runtime_seconds"] = 7201
    elif change == "type":
        plan["job_wall_seconds"] = 7200.0
    else:
        del plan["job_wall_seconds"]
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="job runtime"):
        pilot.enqueue(path, file_sha256(path))
    assert not (tmp_path / "artifacts/gpu-idle-queue.json").exists()


def test_legacy_streaming_plan_without_wall_field_loads_with_3600_seconds(tmp_path, monkeypatch):
    path, _ = registered_pilot(tmp_path, monkeypatch, mode="serve", stream=True)
    plan = json.loads(path.read_text())
    del plan["job_wall_seconds"]
    path.write_text(json.dumps(plan))
    legacy, _ = pilot.load_plan(path, file_sha256(path))
    assert "job_wall_seconds" not in legacy
    assert legacy["budget"]["max_runtime_seconds"] == 3600


def test_json_prepare_keeps_3600_seconds_and_rejects_custom_runtime(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="job runtime"):
        registered_pilot(tmp_path, monkeypatch, mode="serve", max_runtime_seconds=7200)
    assert not (tmp_path / "plan.json").exists()


def test_legacy_json_plan_loads_and_executes_with_3600_seconds(
    tmp_path, monkeypatch, admitted_runtime,
):
    path, digest = registered_pilot(tmp_path, monkeypatch)
    plan, _ = pilot.load_plan(path, digest)
    assert "job_wall_seconds" not in plan
    assert plan["budget"]["max_runtime_seconds"] == 3600
    monkeypatch.setattr(pilot.PilotChatEngine, "complete", lambda engine, body: {
        "choices": [{"message": {"content": '{"name":"tools.list","arguments":{}}'}}],
        "usage": {"prompt_tokens": 4, "completion_tokens": 2}, "generation_seconds": 0.01,
    })
    pilot.execute(path, digest)
    state = json.loads((Path(plan["output_directory"]) / "status.json").read_text())
    assert state["status"] == "probe_completed"
    assert state["cleanup_verified"] is True


def test_normal_cli_prepares_and_loads_a_frozen_four_request_queue(tmp_path, monkeypatch):
    from scripts.career_streaming_service import STREAM_RECIPE, inference_queue_recipe

    path, _ = registered_pilot(tmp_path, monkeypatch, mode="serve", stream=True)
    defaults = json.loads(path.read_text())
    path.unlink()
    assert pilot.main([
        "prepare", "--assets", defaults["assets_path"], "--policy", defaults["policy_path"],
        "--run-id", defaults["run_id"], "--mode", "serve", "--output", str(path),
        "--stream", "--inference-queue-capacity", "4", "--max-runtime-seconds", "7200",
    ]) == 0
    plan, _ = pilot.load_plan(path, file_sha256(path))
    assert plan["recipe"]["streaming"] == STREAM_RECIPE
    assert plan["recipe"]["inference_queue"] == inference_queue_recipe(4)
    assert plan["job_wall_seconds"] == plan["budget"]["max_runtime_seconds"] == 7200
    assert plan["source_sha256"][pilot.STREAM_SOURCE_FILE] == file_sha256(
        tmp_path / pilot.STREAM_SOURCE_FILE,
    )
    pilot.enqueue(path, file_sha256(path))
    job = json.loads((tmp_path / "artifacts/gpu-idle-queue.json").read_text())
    assert job["max_runtime_seconds"] == 7200


@pytest.mark.parametrize("capacity", [1, 2, 3, 4])
def test_queue_capacity_is_explicitly_registered_without_changing_the_stream_recipe(
    tmp_path, monkeypatch, capacity,
):
    from scripts.career_streaming_service import STREAM_RECIPE, inference_queue_recipe

    path, digest = registered_pilot(
        tmp_path, monkeypatch, mode="serve", stream=True, inference_queue_capacity=capacity,
    )
    plan, _ = pilot.load_plan(path, digest)
    assert plan["recipe"]["streaming"] == STREAM_RECIPE
    assert plan["recipe"]["inference_queue"] == inference_queue_recipe(capacity)


@pytest.mark.parametrize("capacity", [-1, 5, True, False, 4.0, "4", None])
def test_queue_prepare_rejects_invalid_capacity_before_writing_a_plan(tmp_path, monkeypatch, capacity):
    with pytest.raises(ValueError, match="inference queue"):
        registered_pilot(
            tmp_path, monkeypatch, mode="serve", stream=True, inference_queue_capacity=capacity,
        )
    assert not (tmp_path / "plan.json").exists()


def test_queue_prepare_requires_the_registered_streaming_service(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="inference queue"):
        registered_pilot(tmp_path, monkeypatch, mode="serve", inference_queue_capacity=4)
    assert not (tmp_path / "plan.json").exists()


@pytest.mark.parametrize("change", [
    "capacity", "zero", "capacity_type", "order", "scope", "concurrency", "concurrency_type",
    "deadline", "extra",
    "json_recipe", "null",
])
def test_queue_recipe_drift_cannot_enter_the_gpu_idle_queue(tmp_path, monkeypatch, change):
    path, _ = registered_pilot(
        tmp_path, monkeypatch, mode="serve", stream=True, inference_queue_capacity=4,
    )
    plan = json.loads(path.read_text())
    queue = plan["recipe"]["inference_queue"]
    if change == "capacity":
        queue["capacity"] = 5
    elif change == "zero":
        queue["capacity"] = 0
    elif change == "capacity_type":
        queue["capacity"] = 4.0
    elif change == "order":
        queue["order"] = "lifo"
    elif change == "scope":
        queue["capacity_scope"] = "waiting_requests"
    elif change == "concurrency":
        queue["max_active_generations"] = 2
    elif change == "concurrency_type":
        queue["max_active_generations"] = True
    elif change == "deadline":
        queue["wait_budget"] = "separate_timeout"
    elif change == "extra":
        queue["unregistered_setting"] = 1
    elif change == "json_recipe":
        del plan["recipe"]["streaming"]
    else:
        plan["recipe"]["inference_queue"] = None
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="inference queue"):
        pilot.enqueue(path, file_sha256(path))
    assert not (tmp_path / "artifacts/gpu-idle-queue.json").exists()


@pytest.mark.parametrize("stream", [False, True])
def test_legacy_plans_keep_default_busy_without_a_queue_recipe(tmp_path, monkeypatch, stream):
    path, digest = registered_pilot(tmp_path, monkeypatch, mode="serve", stream=stream)
    plan, _ = pilot.load_plan(path, digest)
    assert "inference_queue" not in plan["recipe"]
    assert plan["budget"]["max_runtime_seconds"] == 3600


def test_queued_baseline_pilot_wires_the_registered_engine_and_backend(
    tmp_path, monkeypatch, admitted_runtime,
):
    from scripts.career_streaming_service import StreamingChatEngine, inference_queue_recipe

    path, digest = registered_pilot(
        tmp_path, monkeypatch, stream=True, inference_queue_capacity=4, max_runtime_seconds=7200,
    )
    plan, _ = pilot.load_plan(path, digest)

    def complete(engine, body):
        assert isinstance(engine, StreamingChatEngine)
        assert engine.model is admitted_runtime.base and engine.queue_capacity == 4
        assert engine.queue_recipe == inference_queue_recipe(4)
        return {
            "choices": [{"message": {"content": '{"name":"tools.list","arguments":{}}'}}],
            "usage": {"prompt_tokens": 4, "completion_tokens": 2}, "generation_seconds": 0.01,
        }

    monkeypatch.setattr(StreamingChatEngine, "complete", complete)
    pilot.execute(path, digest)
    output = Path(plan["output_directory"])
    backend = json.loads((output / "backend.json").read_text())
    state = json.loads((output / "status.json").read_text())
    assert backend["inference_queue"] == plan["recipe"]["inference_queue"]
    assert backend["job_wall_seconds"] == 7200
    assert backend["source_sha256"] == plan["source_sha256"]
    assert state["status"] == "probe_completed" and state["cleanup_verified"] is True
    assert state["service_accounting"]["queue_capacity"] == 4
    assert state["service_accounting"]["admitted_inflight"] == 0
