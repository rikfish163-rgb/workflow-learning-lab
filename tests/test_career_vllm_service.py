"""CPU fixtures verify registration, native transport accounting and owned cleanup."""

import asyncio
import hashlib
import json
import os
import platform
import signal
import socket
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from test_career_9b_pilot import completed_sft as completed_sft
from test_vllm_gateway import (
    event,
    http_request,
    json_completion,
    request_body,
    stream_chunk,
    token_counts,
    upstream_server,
    wait_for,
)

from scripts import career_vllm_service as service
from scripts import career_vllm_worker as worker
from scripts.inspect_training_assets import file_identity, file_sha256
from wll.protocol import fingerprint


def synthetic_runtime(directory):
    packages = {}
    files = {}
    for name, version in {**service.RUNTIME_PINS, "transformers": "5.18.0"}.items():
        metadata = directory / f"{name}.dist-info/METADATA"
        metadata.parent.mkdir(parents=True)
        metadata.write_text(f"Name: {name}\nVersion: {version}\n")
        packages[name] = {
            "version": version, "requires_dist": [], "requires_python": ">=3.11,<3.15",
            "metadata_files": {"METADATA": {"path": str(metadata), "sha256": file_sha256(metadata)}},
        }
    for inventory in service.RUNTIME_FILES.values():
        for name in inventory:
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("# Synthetic runtime implementation.\n")
            files[name] = {"path": str(path), "sha256": file_sha256(path)}
    kernel = directory / "vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so"
    kernel.write_bytes(b"synthetic kernel identity")
    executable = Path(sys.executable).resolve()
    report = {
        "schema_version": 1, "python": sys.executable, "python_version": platform.python_version(),
        "python_realpath": str(executable), "python_sha256": file_sha256(executable),
        "python_identity": file_identity(executable), "platform": "linux", "machine": "x86_64",
        "packages": packages, "files": files,
        "kernels": {"vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so":
                    {"path": str(kernel), "sha256": file_sha256(kernel)}},
        "releases": service.RELEASES, "cuda_visible_devices": "", "gpu_imports": [],
    }
    report["receipt_sha256"] = fingerprint(report)
    return report


@pytest.fixture
def candidate(completed_sft, monkeypatch):
    fixture = completed_sft
    root = fixture.service_root
    if not (root / "program.py").exists():
        (root / "program.py").write_text("# Synthetic registered candidate.\n")
    monkeypatch.setattr(service, "ROOT", root)
    monkeypatch.setattr(service, "PROJECT_GPU_LOCK", service.pilot.PROJECT_GPU_LOCK)
    monkeypatch.setattr(service, "SOURCE_FILES", ("program.py",))
    runtime = synthetic_runtime(root / "new-runtime")
    monkeypatch.setattr(service, "inspect_runtime", lambda python: runtime)
    return SimpleNamespace(
        root=root, sft=fixture, runtime=runtime, path=root / "vllm-plan.json",
    )


def prepare_candidate(candidate, *, adapter=False, runtime=3600, port=19003, gateway_port=19001,
                      runtime_environment=None):
    argv = [
        "prepare", "--assets", str(candidate.sft.assets), "--policy", str(candidate.sft.policy),
        "--run-id", "fixture-vllm", "--output", str(candidate.path),
        "--vllm-python", sys.executable, "--max-runtime-seconds", str(runtime),
        "--port", str(port), "--gateway-port", str(gateway_port),
    ]
    if runtime_environment is not None:
        argv += ["--runtime-environment", str(runtime_environment)]
    if adapter:
        pointer = candidate.sft.pointer
        argv += ["--adapter-checkpoint", pointer["registration_path"],
                 "--adapter-checkpoint-sha256", pointer["registration_sha256"]]
    assert service.main(argv) == 0
    candidate.sha = file_sha256(candidate.path)
    candidate.plan, candidate.assets = service.load_plan(candidate.path, candidate.sha)
    return candidate.plan


def rewrite_plan(candidate, plan):
    candidate.path.write_text(json.dumps(plan))
    return file_sha256(candidate.path)


@pytest.mark.parametrize("runtime", [1, 3600, 5400, 7200, 7201, 14400])
def test_normal_prepare_load_and_queue_freeze_native_settings(candidate, runtime):
    plan = prepare_candidate(candidate, runtime=runtime)
    assert plan["recipe"] == service.RECIPE
    assert plan["recipe"]["max_model_len"] == 16384
    assert plan["recipe"]["max_num_seqs"] == 4
    assert plan["recipe"]["max_num_batched_tokens"] == 4096
    assert plan["recipe"]["gateway"] == {
        "max_concurrency": 4, "request_timeout_seconds": 90,
        "socket_timeout_seconds": 5, "max_context": 16384, "max_output_tokens": 1024,
    }
    assert plan["gateway_port"] == 19001
    assert plan["recipe"]["template"] == {
        "add_generation_prompt": True, "enable_thinking": False, "add_special_tokens": False,
    }
    assert plan["runtime"]["packages"]["transformers"]["version"] == "5.18.0"
    assert plan["job_wall_seconds"] == plan["budget"]["max_runtime_seconds"] == runtime
    assert plan["model_id"] == "qwen35-9b-career-vllm-nf4-001"
    argv = plan["vllm_argv"]
    for flag, value in {
        "--max-model-len": "16384", "--max-num-seqs": "4",
        "--max-num-batched-tokens": "4096", "--gpu-memory-utilization": "0.80",
        "--kv-cache-memory-bytes": "6442450944",
        "--attention-backend": "FLASH_ATTN", "--logprobs-mode": "raw_logprobs",
        "--worker-cls": service.WORKER_CLASS,
    }.items():
        assert argv[argv.index(flag) + 1] == value
    assert {"--enable-chunked-prefill", "--no-enable-prefix-caching",
            "--no-enable-extensible-kv-cache", "--enforce-eager", "--language-model-only"} <= set(argv)
    assert "--enable-lora" not in argv
    assert json.loads(argv[argv.index("--structured-outputs-config") + 1]) == {"backend": "auto"}
    service.main(["enqueue", "--plan", str(candidate.path), "--plan-sha256", candidate.sha])
    job = json.loads((candidate.root / "artifacts/gpu-idle-queue.json").read_text())
    assert job["max_runtime_seconds"] == runtime
    assert job["argv"] == [
        sys.executable, "-B", "-m", "scripts.career_vllm_service", "execute",
        "--plan", str(candidate.path), "--plan-sha256", candidate.sha,
    ]
    with pytest.raises(FileExistsError):
        service.enqueue(candidate.path, candidate.sha)


@pytest.mark.parametrize("runtime", [0, -1, 14401])
def test_cli_rejects_wall_budgets_before_runtime_inspection(candidate, monkeypatch, runtime):
    monkeypatch.setattr(service, "inspect_runtime", lambda python: pytest.fail("runtime inspected"))
    with pytest.raises(ValueError, match="prepare"):
        prepare_candidate(candidate, runtime=runtime)
    assert not candidate.path.exists()


@pytest.mark.parametrize("field,value", [
    ("run_id", "../escape"), ("run_id", ""), ("port", 80),
    ("port", True), ("gateway_port", 80), ("gateway_port", 19003),
    ("gateway_port", True), ("job_wall_seconds", 14401),
])
def test_read_plan_rejects_registration_shape_drift(candidate, field, value):
    plan = prepare_candidate(candidate)
    plan[field] = value
    with pytest.raises(ValueError, match="registration"):
        service.load_plan(candidate.path, rewrite_plan(candidate, plan))


def test_load_rejects_budget_and_argv_drift(candidate):
    plan = prepare_candidate(candidate)
    plan["budget"]["max_runtime_seconds"] = 7200
    with pytest.raises(ValueError, match="registration"):
        service.load_plan(candidate.path, rewrite_plan(candidate, plan))
    plan["budget"]["max_runtime_seconds"] = 3600
    plan["vllm_argv"][plan["vllm_argv"].index("--max-model-len") + 1] = "4096"
    with pytest.raises(ValueError, match="argv"):
        service.load_plan(candidate.path, rewrite_plan(candidate, plan))


@pytest.fixture
def short_ipc_directory():
    with TemporaryDirectory(prefix="wllipc-", dir="/tmp") as directory:
        yield Path(directory)


def runtime_environment_file(candidate, *, rpc_path=None):
    path = candidate.root / "runtime-environment.json"
    variables = {
        "CUDA_HOME": str(candidate.root / "cuda"), "VLLM_CACHE_ROOT": str(candidate.root / "cache"),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    if rpc_path is not None:
        variables["VLLM_RPC_BASE_PATH"] = str(rpc_path)
    path.write_text(json.dumps({
        "schema_version": 1, "environment": str(Path(sys.executable).absolute().parent.parent),
        "path_prepend": [str(candidate.root / "venv/bin"), str(candidate.root / "cuda/bin")],
        "environment_variables": variables,
    }))
    return path


@pytest.mark.parametrize("use_rpc_path", [False, True])
def test_normal_prepare_freezes_runtime_launch_environment_and_rejects_drift(
    candidate, short_ipc_directory, use_rpc_path,
):
    path = runtime_environment_file(
        candidate, rpc_path=short_ipc_directory if use_rpc_path else None,
    )
    plan = prepare_candidate(candidate, runtime_environment=path, port=19002)
    assert plan["runtime_environment"] == {
        "path": str(path), "sha256": file_sha256(path),
        "configuration": json.loads(path.read_text()),
    }
    configuration = json.loads(path.read_text())
    key = "VLLM_RPC_BASE_PATH" if use_rpc_path else "CUDA_HOME"
    configuration["environment_variables"][key] += "-changed"
    path.write_text(json.dumps(configuration))
    with pytest.raises(ValueError, match="launch environment changed"):
        service.load_plan(candidate.path, candidate.sha)


@pytest.mark.parametrize("field,value", [
    ("environment", "/unregistered/interpreter"),
    ("environment_variables", {"CUDA_HOME": 1}),
    ("path_prepend", ["relative/bin"]),
    ("schema_version", 2),
])
def test_normal_prepare_rejects_invalid_runtime_launch_settings(candidate, field, value):
    path = runtime_environment_file(candidate)
    configuration = json.loads(path.read_text())
    configuration[field] = value
    path.write_text(json.dumps(configuration))
    with pytest.raises(ValueError, match="launch environment"):
        prepare_candidate(candidate, runtime_environment=path)
    assert not candidate.path.exists()


def test_source_inventory_binds_gateway_and_its_request_validator():
    assert {"wll/vllm_gateway.py", "scripts/career_streaming_service.py"} <= set(service.SOURCE_FILES)
    assert "vllm/v1/worker/gpu/model_runner.py" in service.RUNTIME_FILES["vllm"]
    assert "vllm/v1/worker/gpu_model_runner.py" not in service.RUNTIME_FILES["vllm"]


@pytest.mark.parametrize("changed", ["source", "runtime", "kernel", "metadata", "assets", "model", "policy"])
def test_load_rejects_frozen_identity_drift(candidate, changed):
    prepare_candidate(candidate)
    paths = {
        "source": candidate.root / "program.py",
        "runtime": Path(next(iter(candidate.runtime["files"].values()))["path"]),
        "kernel": Path(next(iter(candidate.runtime["kernels"].values()))["path"]),
        "metadata": Path(candidate.runtime["packages"]["vllm"]["metadata_files"]["METADATA"]["path"]),
        "assets": candidate.sft.assets,
        "model": Path(candidate.assets["model"]["model_directory"]) / "model-00001.safetensors",
        "policy": candidate.sft.policy,
    }
    with paths[changed].open("ab") as stream:
        stream.write(b"\nchanged")
    with pytest.raises(ValueError, match="changed"):
        service.load_plan(candidate.path, candidate.sha)


def test_new_runtime_asset_receipt_preserves_adapter_base_byte_identity(candidate):
    original = json.loads(candidate.sft.assets.read_text())
    new_assets = candidate.root / "new-assets.json"
    original["environment"]["packages"] = {"transformers": {"version": "5.18.0"}}
    new_assets.write_text(json.dumps(original))
    candidate.sft.assets = new_assets
    plan = prepare_candidate(candidate, adapter=True)
    assert plan["assets_sha256"] != plan["training_assets"]["sha256"]
    assert plan["model_identity_sha256"] == service.model_identity(original)
    assert plan["training_assets"]["sha256"] == candidate.sft.training["assets_sha256"]
    assert plan["model_id"].endswith(candidate.sft.pointer["registration_sha256"])
    assert "--enable-lora" in plan["vllm_argv"]
    assert plan["vllm_argv"][plan["vllm_argv"].index("--lora-dtype") + 1] == "bfloat16"


@pytest.mark.parametrize("completed_sft", ["separate_snapshots"], indirect=True)
def test_adapter_keeps_old_snapshot_and_policy_with_new_serving_gpu(candidate):
    policy = json.loads(candidate.sft.policy.read_text())
    policy.update(gpu_index=9, gpu_uuid="GPU-serving", allowed_gpus={"9": "GPU-serving"})
    candidate.sft.policy.write_text(json.dumps(policy))
    plan = prepare_candidate(candidate, adapter=True)
    assert plan["adapter"]["training_policy_sha256"] == candidate.sft.training["policy_sha256"]
    assert plan["policy_sha256"] != plan["adapter"]["training_policy_sha256"]
    assert plan["adapter"]["training_plan_path"] == str(candidate.sft.training_path)
    assert Path(plan["adapter"]["training_plan_path"]).parent == candidate.sft.training_root


@pytest.mark.parametrize("changed", ["checkpoint", "training_policy", "reload", "adapter"])
def test_adapter_original_evidence_remains_bound(candidate, changed):
    plan = prepare_candidate(candidate, adapter=True)
    adapter = plan["adapter"]
    paths = {
        "checkpoint": Path(adapter["checkpoint_path"]),
        "training_policy": Path(adapter["training_policy_path"]),
        "reload": Path(adapter["evidence_files"]["reload_validation"]["path"]),
        "adapter": Path(adapter["adapter_directory"]) / "adapter_model.safetensors",
    }
    with paths[changed].open("ab") as stream:
        stream.write(b"\nchanged")
    with pytest.raises(ValueError, match="changed"):
        service.load_plan(candidate.path, candidate.sha)


def test_adapter_cpu_validation_uses_bound_original_interpreter(candidate, monkeypatch):
    plan = prepare_candidate(candidate, adapter=True)
    calls = []
    expected = {"adapter": plan["adapter"], "training_assets": plan["training_assets"]}
    original_python = sys.executable

    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        return SimpleNamespace(stdout=json.dumps(expected))

    monkeypatch.setattr(service.subprocess, "run", run)
    monkeypatch.setattr(service.sys, "executable", "/synthetic/new-runtime/bin/python")
    result = service.verify_adapter(
        plan["adapter"]["checkpoint_path"], plan["adapter"]["checkpoint_sha256"],
        candidate.assets, plan["policy_sha256"],
    )
    assert result == (expected["adapter"], expected["training_assets"])
    argv, settings = calls[0]
    assert argv[:3] == [original_python, "-B", "-c"]
    assert settings["env"]["CUDA_VISIBLE_DEVICES"] == ""
    assert settings["env"]["WLL_GPU9_SHARED"] == "0"
    assert json.loads(settings["input"])["checkpoint_sha"] == plan["adapter"]["checkpoint_sha256"]


def test_tampered_training_plan_cannot_select_an_interpreter(candidate, monkeypatch):
    plan = prepare_candidate(candidate, adapter=True)
    training_path = Path(plan["adapter"]["training_plan_path"])
    training = json.loads(training_path.read_text())
    training["python"] = "/changed/interpreter"
    training_path.write_text(json.dumps(training))
    monkeypatch.setattr(service.subprocess, "run", lambda *args, **kwargs: pytest.fail("dispatched"))
    with pytest.raises(ValueError, match="training-plan binding"):
        service.verify_adapter(
            plan["adapter"]["checkpoint_path"], plan["adapter"]["checkpoint_sha256"],
            candidate.assets, plan["policy_sha256"],
        )


@pytest.mark.parametrize("exit_code", [0, 124, None])
def test_normal_wait_retains_queue_completion_and_releases_heartbeat(candidate, exit_code):
    prepare_candidate(candidate)
    service.enqueue(candidate.path, candidate.sha)
    directory = candidate.root / "artifacts"
    (directory / "gpu-idle-job-fixture-vllm.json").write_text(json.dumps({
        "status": "finished", "exit_code": exit_code,
    }))
    argv = ["wait", "--plan", str(candidate.path), "--plan-sha256", candidate.sha]
    if exit_code is None:
        with pytest.raises(RuntimeError, match="unknown"):
            service.main(argv)
    else:
        assert service.main(argv) == exit_code
    assert not (directory / "gpu-idle-heartbeat-fixture-vllm").exists()
    (directory / "gpu-idle-queue.json").unlink()
    with pytest.raises(FileExistsError):
        service.enqueue(candidate.path, candidate.sha)


@pytest.mark.parametrize("admission_status", ["dispatching", "running"])
@pytest.mark.parametrize("completed", [True, False])
def test_wait_gives_an_admitted_job_its_full_registered_wait_budget(
    candidate, monkeypatch, admission_status, completed,
):
    prepare_candidate(candidate, runtime=60)
    service.enqueue(candidate.path, candidate.sha)
    directory = candidate.root / "artifacts"
    result = directory / "gpu-idle-job-fixture-vllm.json"
    heartbeat = directory / "gpu-idle-heartbeat-fixture-vllm"
    queue = directory / "gpu-idle-queue.json"
    queued_bytes = queue.read_bytes()
    clock = [0]
    monkeypatch.setattr(service.time, "monotonic", lambda: clock[0])

    def advance(seconds):
        assert seconds == 15
        if clock[0] == 0:
            clock[0] = 1850
            result.write_text(json.dumps({"status": admission_status}))
        else:
            clock[0] += seconds
            if completed and clock[0] >= 1895:
                result.write_text(json.dumps({"status": "finished", "exit_code": 0}))
        assert clock[0] <= 3740, "admission repeatedly reset the wait budget"

    monkeypatch.setattr(service.time, "sleep", advance)
    if completed:
        assert service.wait_for_job(candidate.path, candidate.sha) == 0
        assert clock[0] == 1895
    else:
        with pytest.raises(TimeoutError, match="registered budget"):
            service.wait_for_job(candidate.path, candidate.sha)
        assert 3710 <= clock[0] <= 3725
    assert not heartbeat.exists()
    assert queue.read_bytes() == queued_bytes


def test_runtime_snapshot_checks_real_dependency_declarations_without_gpu_imports(tmp_path, monkeypatch):
    runtime = synthetic_runtime(tmp_path)
    packages = runtime["packages"]
    packages["vllm"]["requires_dist"] = ["torch==2.14.0", "transformers>=5.16.1,<5.23"]
    packages["vllm-bnb-plugin"]["requires_dist"] = ["vllm", "bitsandbytes>=0.48.1"]
    entry = SimpleNamespace(group="vllm.general_plugins", name="bitsandbytes",
                            value="vllm_bnb_plugin:register")
    distributions = {}
    for name, package in packages.items():
        items = [Path(name + ".dist-info/METADATA")]
        items.extend(Path(path) for path in service.RUNTIME_FILES.get(name, ()))
        if name == "vllm":
            items.append(Path("vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so"))
        distributions[name] = SimpleNamespace(
            version=package["version"], requires=package["requires_dist"], files=items,
            metadata={"Requires-Python": package["requires_python"]},
            entry_points=[entry] if name == "vllm-bnb-plugin" else [],
            locate_file=lambda path: tmp_path / path,
        )
    monkeypatch.setattr(service.importlib.metadata, "distribution", distributions.__getitem__)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    report = service.runtime_snapshot()
    service.validate_runtime(report)
    assert report["gpu_imports"] == []
    assert report["packages"]["transformers"]["version"] == "5.18.0"
    distributions["transformers"].version = "5.23.0"
    with pytest.raises(ValueError, match="installed dependency"):
        service.runtime_snapshot()


def test_runtime_inspection_rejects_nonempty_cuda_visibility(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-synthetic")
    with pytest.raises(ValueError, match="empty CUDA"):
        service.runtime_snapshot()


@pytest.fixture
def middleware_directory(tmp_path, monkeypatch):
    ownership = tmp_path / "ownership.json"
    ownership.write_text(json.dumps({"output_directory": str(tmp_path), "plan_sha256": "a" * 64}))
    monkeypatch.setenv("WLL_CAREER_VLLM_OWNERSHIP", str(ownership))
    return tmp_path


def run_response(directory, bodies, *, stream=False, status=200, path="/v1/chat/completions",
                 fail_on_body=None, request_body=None):
    forwarded = []
    request = json.dumps(request_body or {
        "model": "synthetic", "messages": [{"role": "user", "content": "kept private"}],
    }).encode()

    async def receive():
        return {"type": "http.request", "body": request, "more_body": False}

    async def send(message):
        if message["type"] == "http.response.body" and message.get("body") == fail_on_body:
            raise BrokenPipeError("synthetic disconnect")
        forwarded.append(message)

    async def app(scope, receive, send):
        assert (await receive())["body"] == request
        await send({"type": "http.response.start", "status": status,
                    "headers": [(b"content-type", b"text/event-stream" if stream else b"application/json")]})
        for index, body in enumerate(bodies):
            await send({"type": "http.response.body", "body": body, "more_body": index < len(bodies) - 1})

    error = None
    try:
        asyncio.run(service.RequestCostMiddleware(app)(
            {"type": "http", "path": path}, receive, send,
        ))
    except OSError as exc:
        error = exc
    receipts = [json.loads(line) for line in (directory / "upstream-requests.jsonl").read_text().splitlines()]
    return forwarded, receipts[-1], request, error


def sse(payload):
    return b"data: " + json.dumps(payload).encode() + b"\n\n"


USAGE = {"prompt_tokens": 12, "completion_tokens": 1, "total_tokens": 13}


def test_native_json_and_direct_prompt_logprobs_share_exact_cost_receipts(middleware_directory):
    token_ids = list(range(12))
    request_body = {
        "model": "synthetic", "prompt": token_ids, "max_tokens": 1, "echo": True,
        "prompt_logprobs": 1, "logprobs": 1, "return_token_ids": True,
        "return_tokens_as_token_ids": True, "temperature": 0, "presence_penalty": 0,
        "frequency_penalty": 0, "repetition_penalty": 1, "add_special_tokens": False,
    }
    response = {
        "id": "cmpl-synthetic", "choices": [{
            "text": "synthetic output", "finish_reason": "length", "token_ids": [17],
            "prompt_token_ids": token_ids,
            "prompt_logprobs": [None] + [{str(token): {"logprob": -0.1, "rank": 1}}
                                       for token in token_ids[1:]],
        }], "usage": USAGE,
    }
    body = json.dumps(response).encode()
    forwarded, receipt, request, error = run_response(
        middleware_directory, [body[:9], body[9:]], path="/v1/completions", request_body=request_body,
    )
    assert error is None
    assert b"".join(message.get("body", b"") for message in forwarded) == body
    assert receipt["path"] == "/v1/completions"
    assert receipt["usage"] == USAGE
    assert receipt["completed"] is True
    assert receipt["request_sha256"] == hashlib.sha256(request).hexdigest()
    assert receipt["request_body_complete"] is True
    assert receipt["response_bytes_sent"] == receipt["response_bytes_attempted"] == len(body)
    assert receipt["first_content_pre_send_seconds"] >= 0
    exported = (middleware_directory / "upstream-requests.jsonl").read_text()
    assert "kept private" not in exported
    assert "prompt_logprobs" not in exported
    assert "synthetic output" not in exported


def test_six_direct_numerical_requests_retain_six_extra_completion_tokens(middleware_directory):
    response = json.dumps({
        "choices": [{"text": "", "finish_reason": "length"}], "usage": USAGE,
    }).encode()
    for _ in range(6):
        run_response(
            middleware_directory, [response], path="/v1/completions",
            request_body={"model": "synthetic", "prompt": list(range(12)), "max_tokens": 1,
                          "echo": True, "prompt_logprobs": 1, "return_token_ids": True},
        )
    rows = [json.loads(line) for line in (middleware_directory / "upstream-requests.jsonl")
            .read_text().splitlines()]
    assert len(rows) == 6
    assert all(row["completed"] for row in rows)
    assert sum(row["usage"]["completion_tokens"] for row in rows) == 6


@pytest.mark.parametrize("crlf", [False, True])
def test_incremental_native_sse_preserves_usage_length_finish_and_done(middleware_directory, crlf):
    wire = (
        sse({"id": "cmpl-stream", "choices": [{"delta": {"role": "assistant"}, "finish_reason": None}]})
        + sse({"choices": [{"delta": {"content": "你好"}, "finish_reason": None}]})
        + sse({"choices": [{"delta": {}, "finish_reason": "length"}]})
        + sse({"choices": [], "usage": USAGE}) + b"data: [DONE]\n\n"
    )
    if crlf:
        wire = wire.replace(b"\n", b"\r\n")
    forwarded, receipt, _, error = run_response(
        middleware_directory, [wire[index:index + 1] for index in range(len(wire))], stream=True,
    )
    assert error is None
    assert b"".join(message.get("body", b"") for message in forwarded) == wire
    assert receipt["completed"] is True
    assert receipt["finish_reason_observed"] is True
    assert receipt["done_observed"] is True
    assert receipt["usage"] == USAGE
    assert receipt["first_content_pre_send_seconds"] >= 0


@pytest.mark.parametrize("body", [b"native 500", b"<html>native failure</html>", b"[]"])
def test_telemetry_preserves_non_json_native_failures(middleware_directory, body):
    forwarded, receipt, _, error = run_response(middleware_directory, [body], status=500)
    assert error is None
    assert forwarded[-1]["body"] == body
    assert receipt["http_status"] == 500
    assert receipt["completed"] is False
    assert receipt["accounting_error"] in {"non_json_response", "non_object_response"}
    assert receipt["error_type"] is None


def test_error_event_retains_known_usage_and_stays_incomplete(middleware_directory):
    wire = sse({"usage": USAGE, "choices": []}) + sse({"error": {"type": "runtime_failure"}})
    _, receipt, _, _ = run_response(middleware_directory, [wire], stream=True)
    assert receipt["upstream_error_observed"] is True
    assert receipt["completed"] is False
    assert receipt["usage"] == USAGE


def test_usage_observed_before_failed_send_is_retained_as_transport_cost(middleware_directory):
    usage_chunk = sse({"choices": [], "usage": USAGE})
    _, receipt, _, error = run_response(
        middleware_directory,
        [sse({"choices": [{"delta": {}, "finish_reason": "stop"}]}), usage_chunk],
        stream=True, fail_on_body=usage_chunk,
    )
    assert isinstance(error, BrokenPipeError)
    assert receipt["transport_failed"] is True
    assert receipt["completed"] is False
    assert receipt["usage"] == USAGE
    assert receipt["response_bytes_sent"] < receipt["response_bytes_attempted"]
    assert receipt["error_type"] == "BrokenPipeError"


def test_partial_sse_event_has_explicit_incomplete_accounting(middleware_directory):
    _, receipt, _, _ = run_response(middleware_directory, [b'data: {"usage":'], stream=True)
    assert receipt["accounting_error"] == "truncated_sse_event"
    assert receipt["completed"] is False


def test_cli_and_worker_module_import_stay_lazy():
    code = (
        "import importlib.abc, sys\n"
        "class Block(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname.split('.')[0] in {'torch','transformers','peft','bitsandbytes','vllm'}:\n"
        "            raise RuntimeError('optional import reached')\n"
        "sys.meta_path.insert(0, Block())\n"
        "from scripts import career_vllm_service, career_vllm_worker\n"
        "career_vllm_service.main(['--help'])\n"
    )
    result = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert "prepare" in result.stdout


def test_stop_runtime_reaps_its_own_cpu_session():
    child = subprocess.Popen(
        [sys.executable, "-B", "-c", "import time; time.sleep(20)"], start_new_session=True,
    )
    try:
        identity = worker.process_identity(child.pid)
        assert identity["session"] == identity["process_group"] == child.pid
        cleanup = service.stop_runtime(child)
        assert cleanup["processes_reaped"] is True
        assert cleanup["remaining_processes"] == {}
        assert cleanup["root_exit_code"] == -signal.SIGTERM
        assert str(child.pid) in cleanup["processes"]
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=3)


def test_stop_runtime_adopts_and_reaps_owned_descendant(tmp_path):
    code = (
        "import json, os, subprocess, sys, time\n"
        "from scripts.career_vllm_service import stop_runtime\n"
        "from scripts.career_vllm_worker import enable_subreaper\n"
        "enable_subreaper()\n"
        "child_code = \"import subprocess,sys,time; \" + "
        "\"subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']); time.sleep(30)\"\n"
        "child = subprocess.Popen([sys.executable,'-c',child_code],start_new_session=True)\n"
        "time.sleep(0.2)\n"
        "print(json.dumps(stop_runtime(child)))\n"
    )
    result = subprocess.run([sys.executable, "-B", "-c", code],
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    cleanup = json.loads(result.stdout)
    assert cleanup["processes_reaped"] is True
    assert len(cleanup["processes"]) == 2
    assert cleanup["remaining_processes"] == {}


@pytest.mark.parametrize("second_signal", [signal.SIGTERM, signal.SIGINT])
def test_cli_interruption_does_not_abort_runtime_cleanup(tmp_path, second_signal):
    parent_ready = tmp_path / "parent-ready.json"
    child_ready = tmp_path / "child-ready"
    child_stopping = tmp_path / "child-stopping"
    child_code = (
        "import signal,sys,time\n"
        "from pathlib import Path\n"
        "def stop(signum,frame):\n"
        "    Path(sys.argv[1]).write_text('stopping')\n"
        "    time.sleep(0.5)\n"
        "    raise SystemExit(0)\n"
        "signal.signal(signal.SIGTERM,stop)\n"
        "Path(sys.argv[2]).write_text('ready')\n"
        "time.sleep(30)\n"
    )
    code = (
        "import contextlib,io,json,runpy,subprocess,sys,time\n"
        "from pathlib import Path\n"
        "sys.argv=['career_vllm_service','--help']\n"
        "try:\n"
        "    with contextlib.redirect_stdout(io.StringIO()):\n"
        "        runpy.run_module('scripts.career_vllm_service',run_name='__main__')\n"
        "except SystemExit as exc:\n"
        "    assert exc.code == 0\n"
        "from scripts.career_vllm_service import stop_runtime\n"
        f"child=subprocess.Popen([sys.executable,'-B','-c',{child_code!r},"
        f"{str(child_stopping)!r},{str(child_ready)!r}],start_new_session=True)\n"
        "deadline=time.monotonic()+5\n"
        f"while not Path({str(child_ready)!r}).exists():\n"
        "    assert time.monotonic()<deadline\n"
        "    time.sleep(0.01)\n"
        f"Path({str(parent_ready)!r}).write_text(json.dumps({{'pid':child.pid}}))\n"
        "try:\n"
        "    time.sleep(30)\n"
        "except SystemExit as exc:\n"
        "    interruption=exc.code\n"
        "finally:\n"
        "    cleanup=stop_runtime(child)\n"
        "print(json.dumps({'interruption':interruption,'cleanup':cleanup}))\n"
    )
    parent = subprocess.Popen(
        [sys.executable, "-B", "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, start_new_session=True,
    )
    child_identity = None
    try:
        wait_for(parent_ready.exists)
        child_identity = worker.process_identity(json.loads(parent_ready.read_text())["pid"])
        os.kill(parent.pid, signal.SIGTERM)
        wait_for(child_stopping.exists)
        os.kill(parent.pid, second_signal)
        stdout, stderr = parent.communicate(timeout=6)
        assert parent.returncode == 0, stderr
        result = json.loads(stdout)
        assert result["interruption"] == 128 + signal.SIGTERM
        assert result["cleanup"]["processes_reaped"] is True
        assert result["cleanup"]["remaining_processes"] == {}
        assert result["cleanup"]["root_exit_code"] == 0
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait(timeout=3)
        if child_identity is not None:
            try:
                current = worker.process_identity(child_identity["pid"])
                if current["start_ticks"] == child_identity["start_ticks"]:
                    os.killpg(child_identity["pid"], signal.SIGKILL)
            except (FileNotFoundError, ProcessLookupError):
                pass


@pytest.mark.parametrize("outcome", [
    "complete", "startup_failure", "deadline", "cuda_left",
    "gateway_bind_failure", "gateway_cleanup_failure",
])
def test_execute_normal_entrypoint_persists_ready_and_cleanup_under_gpu_lock(
    candidate, monkeypatch, outcome,
):
    plan = prepare_candidate(candidate)
    output = Path(plan["output_directory"])
    events = []
    gpu = {"gpu_uuid": "GPU-fixture", "policy_sha256": plan["policy_sha256"]}

    @contextmanager
    def acquire_gpu(**kwargs):
        assert kwargs == {"policy_path": plan["policy_path"], "lock_path": service.PROJECT_GPU_LOCK}
        events.append("lock_acquired")
        service.PROJECT_GPU_LOCK.touch()
        admission = service.PROJECT_GPU_LOCK.parent / f"gpu9-admission-{os.getpid()}.json"
        admission.write_text(json.dumps({"synthetic": True}))
        try:
            yield gpu
        finally:
            assert "cleanup" in events
            events.append("lock_released")

    class Child:
        pid = 123456
        returncode = None

        def __init__(self):
            self.polls = 0

        def poll(self):
            self.polls += 1
            if outcome == "startup_failure":
                self.returncode = 1
            elif self.polls == 3 and outcome != "deadline":
                self.returncode = 0
            return self.returncode

    def launch(argv, **kwargs):
        assert events == ["lock_acquired"]
        assert kwargs["start_new_session"] is True
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "GPU-fixture"
        assert kwargs["env"]["WLL_GPU_ALLOCATOR_LIMIT_MIB"] == "20480"
        events.append("launched")
        (output / "worker-123456.json").write_text(json.dumps({
            "plan_sha256": candidate.sha, "worker_cls": service.WORKER_CLASS,
            "model_loaded": True, "kv_cache_initialized": True, "warmup_completed": True,
            "shutdown_completed": True, "process": {"pid": 123456},
        }))
        return Child()

    def stop(child):
        expected = ["lock_acquired", "launched"]
        if outcome != "startup_failure":
            expected += ["gateway_closed"]
        assert events == expected
        events.append("cleanup")
        return {"processes": {"123456": {}}, "remaining_processes": {},
                "processes_reaped": True, "forced_termination": False, "root_exit_code": 0}

    from scripts import probe_allocator
    from wll import gpu_policy

    monkeypatch.setattr(gpu_policy, "acquire_gpu", acquire_gpu)
    monkeypatch.setattr(gpu_policy, "query_smi", lambda fields:
                        "GPU-fixture,123456\n" if outcome == "cuda_left" else "")
    monkeypatch.setattr(probe_allocator, "configure_allocator", lambda mode: {})
    monkeypatch.setattr(worker, "enable_subreaper", lambda: None)
    monkeypatch.setattr(worker, "process_identity", lambda pid: {"pid": pid})
    monkeypatch.setattr(service.subprocess, "Popen", launch)
    monkeypatch.setattr(service, "stop_runtime", stop)
    monkeypatch.setattr(service, "runtime_ready", lambda port: True)
    gateway = SimpleNamespace(
        health=lambda: {"ready": True}, model_id=plan["model_id"], closing=False,
    )

    def gateway_factory(**kwargs):
        gateway.backend = kwargs["backend"]
        return gateway

    monkeypatch.setattr(service, "VLLMGateway", gateway_factory)
    monkeypatch.setattr(service, "create_server", lambda gateway, port: SimpleNamespace(
        serve_forever=lambda **kwargs: None,
    ))
    if outcome == "gateway_bind_failure":
        def bind_failure(gateway, port):
            raise OSError("synthetic gateway bind failure")

        monkeypatch.setattr(service, "create_server", bind_failure)

    def stop_gateway(*args):
        events.append("gateway_closed")
        if outcome == "gateway_cleanup_failure":
            raise OSError("synthetic gateway receipt persistence failure")
        return {"accounting_complete": True}

    monkeypatch.setattr(service, "stop_gateway", stop_gateway)
    monkeypatch.setattr(service.time, "sleep", lambda seconds: None)
    if outcome == "deadline":
        ticks = iter(range(0, 100000, 3601))
        monkeypatch.setattr(service.time, "monotonic", lambda: next(ticks))
    argv = ["execute", "--plan", str(candidate.path), "--plan-sha256", candidate.sha]
    if outcome == "complete":
        service.main(argv)
    else:
        error_type = RuntimeError
        if outcome == "deadline":
            error_type = TimeoutError
        elif outcome in {"gateway_bind_failure", "gateway_cleanup_failure"}:
            error_type = OSError
        with pytest.raises(error_type):
            service.main(argv)
    expected = ["lock_acquired", "launched"]
    if outcome != "startup_failure":
        expected += ["gateway_closed"]
    assert events == expected + ["cleanup", "lock_released"]
    state = json.loads((output / "status.json").read_text())
    assert state["status"] == ("service_closed" if outcome == "complete" else "failed")
    assert state["cleanup_verified"] is (outcome not in {"cuda_left", "gateway_cleanup_failure"})
    assert state["cleanup"]["worker_shutdown_verified"] is True
    assert state["task_results_measured"] is False
    if outcome == "startup_failure":
        assert not (output / "backend.json").exists()
        return
    backend = json.loads((output / "backend.json").read_text())
    assert backend["recipe"]["max_model_len"] == 16384
    assert backend["runtime_receipt_sha256"] == candidate.runtime["receipt_sha256"]
    assert backend["upstream_url"] == "http://127.0.0.1:19003"
    assert backend["gateway_url"] == "http://127.0.0.1:19001/v1"
    assert backend["source_fingerprint_sha256"] == fingerprint(plan["source_sha256"])
    assert backend["worker_receipt_sha256"] == fingerprint(backend["worker"])
    assert backend["cost_ledger"]["gateway_usage_is_subset"] is True


@pytest.mark.parametrize("stream,active_shutdown", [(False, False), (True, False), (True, True)])
def test_normal_execute_integrates_real_gateway_four_clients_and_owned_cleanup(
    candidate, monkeypatch, short_ipc_directory, stream, active_shutdown,
):
    from scripts import probe_allocator
    from wll import gpu_policy

    events = []
    native_children = []
    finish = candidate.root / "finish-native"
    errors = []
    bindings = {}
    real_popen = subprocess.Popen
    real_stop = service.stop_runtime

    def native_response(handler, body):
        model = bindings["plan"]["model_id"]
        response_id = f"cpu-request-{threading.get_ident()}"
        raw_request = json.dumps(body).encode()

        async def receive():
            return {"type": "http.request", "body": raw_request, "more_body": False}

        async def send(message):
            if message["type"] == "http.response.start":
                if stream:
                    handler.begin()
            elif stream:
                handler.send(message["body"])
                if not message.get("more_body"):
                    handler.end_stream()
            else:
                handler.json_response(message["body"])

        async def app(scope, receive, send):
            await receive()
            await send({
                "type": "http.response.start", "status": 200,
                "headers": [(b"content-type", b"text/event-stream" if stream else b"application/json")],
            })
            if stream:
                chunk = stream_chunk("CPU content", model=model)
                chunk["id"] = response_id
                await send({"type": "http.response.body", "body": event(chunk), "more_body": True})
            assert handler.control.release.wait(timeout=8)
            if stream:
                chunk = stream_chunk(finish="length", model=model)
                chunk["id"] = response_id
                chunks = (event(chunk) + event({
                    "id": response_id, "model": model, "choices": [], "usage": token_counts(),
                }) + event("[DONE]"))
                await send({"type": "http.response.body", "body": chunks, "more_body": False})
            else:
                await send({
                    "type": "http.response.body", "more_body": False,
                    "body": json.dumps(json_completion(model=model, id=response_id)).encode(),
                })

        asyncio.run(service.RequestCostMiddleware(app)(
            {"type": "http", "path": "/v1/chat/completions"}, receive, send,
        ))

    with upstream_server(native_response) as upstream:
        upstream_port = int(upstream.endpoint.split(":")[2].split("/")[0])
        with socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            gateway_port = reservation.getsockname()[1]
        plan = prepare_candidate(
            candidate, adapter=True, port=upstream_port, gateway_port=gateway_port,
            runtime_environment=runtime_environment_file(candidate, rpc_path=short_ipc_directory),
        )
        bindings["plan"] = plan
        output = Path(plan["output_directory"])
        child_environment_path = output / "cpu-child-environment.json"
        for key in ("CUDA_HOME", "VLLM_CACHE_ROOT", "VLLM_RPC_BASE_PATH",
                    "PYTHONDONTWRITEBYTECODE", "PATH"):
            monkeypatch.setenv(key, os.environ.get(key, ""))
        inherited_tmpdir = candidate.root / "runtime-tmp"
        inherited_tmpdir.mkdir()
        monkeypatch.setenv("TMPDIR", str(inherited_tmpdir))
        monkeypatch.setenv("WLL_CAREER_VLLM_OWNERSHIP", str(output / "ownership.json"))
        gpu = {"gpu_uuid": "GPU-fixture", "policy_sha256": plan["policy_sha256"]}

        def inspect_runtime(python):
            assert python == plan["vllm_python"]
            configuration = plan["runtime_environment"]["configuration"]
            for key, value in configuration["environment_variables"].items():
                assert os.environ[key] == value
            assert os.environ["PATH"].split(os.pathsep)[:2] == configuration["path_prepend"]
            bindings["runtime_environment_checked"] = True
            return candidate.runtime

        monkeypatch.setattr(service, "inspect_runtime", inspect_runtime)

        @contextmanager
        def acquire_gpu(**kwargs):
            assert bindings.get("runtime_environment_checked") is True
            events.append("lock_acquired")
            service.PROJECT_GPU_LOCK.touch()
            admission = service.PROJECT_GPU_LOCK.parent / f"gpu9-admission-{os.getpid()}.json"
            admission.write_text(json.dumps({"synthetic": True}))
            try:
                yield gpu
            finally:
                assert events[-1] == "native_reaped"
                events.append("lock_released")

        def launch(argv, **kwargs):
            assert argv[-1] == "run-vllm"
            assert kwargs["start_new_session"] is True
            configuration = plan["runtime_environment"]["configuration"]
            for key, value in configuration["environment_variables"].items():
                assert kwargs["env"][key] == os.environ[key] == value
            assert kwargs["env"]["PATH"].split(os.pathsep)[:2] == configuration["path_prepend"]
            assert kwargs["env"]["TMPDIR"] == str(inherited_tmpdir)
            child = real_popen(
                [sys.executable, "-B", "-c",
                 "import json,os,pathlib,sys,time\n"
                 "keys = json.loads(sys.argv[3])\n"
                 "pathlib.Path(sys.argv[2]).write_text(json.dumps("
                 "{key: os.environ.get(key) for key in keys}))\n"
                 "while not pathlib.Path(sys.argv[1]).exists(): time.sleep(.01)\n",
                 str(finish), str(child_environment_path),
                 json.dumps([*configuration["environment_variables"], "PATH", "TMPDIR"])],
                env=kwargs["env"],
                start_new_session=True, stdout=kwargs["stdout"], stderr=kwargs["stderr"],
            )
            native_children.append(child)
            receipt = {
                "plan_sha256": candidate.sha, "worker_cls": service.WORKER_CLASS,
                "model_loaded": True, "kv_cache_initialized": True, "warmup_completed": True,
                "adapter_loaded": True, "shutdown_completed": True,
                "process": worker.process_identity(child.pid),
            }
            (output / f"worker-{child.pid}.json").write_text(json.dumps(receipt))
            events.append("native_launched")
            return child

        def stop(child):
            accounting = json.loads((output / "gateway-accounting.json").read_text())
            cleanup = json.loads((output / "gateway-cleanup.json").read_text())
            assert accounting["accounting_complete"] is True
            assert cleanup["server_thread_joined"] is True
            assert cleanup["active_handlers"] == 0
            assert file_sha256(output / "gateway-requests.json") == cleanup["requests_sha256"]
            events.append("gateway_persisted")
            upstream.release.set()
            wait_for(lambda: upstream.active == 0)
            cleanup = real_stop(child)
            assert cleanup["processes_reaped"] is True
            events.append("native_reaped")
            return cleanup

        def run():
            try:
                service.main(["execute", "--plan", str(candidate.path), "--plan-sha256", candidate.sha])
            except BaseException as exc:
                errors.append(exc)

        monkeypatch.setattr(gpu_policy, "acquire_gpu", acquire_gpu)
        monkeypatch.setattr(gpu_policy, "query_smi", lambda fields: "")
        monkeypatch.setattr(probe_allocator, "configure_allocator", lambda mode: {})
        monkeypatch.setattr(worker, "enable_subreaper", lambda: None)
        monkeypatch.setattr(service.subprocess, "Popen", launch)
        monkeypatch.setattr(service, "stop_runtime", stop)
        supervisor = threading.Thread(target=run)
        supervisor.start()
        try:
            wait_for(lambda: (output / "status.json").exists()
                     and json.loads((output / "status.json").read_text())["status"] == "ready")
            endpoint = f"http://127.0.0.1:{gateway_port}/v1"
            status, raw, _ = http_request(endpoint, method="GET", path="/health")
            health = json.loads(raw)
            assert status == 200 and health["ready"] is True
            assert health["max_context"] == 16384
            assert health["max_output_tokens"] == 1024
            assert health["request_timeout_seconds"] == 90
            assert health["plan_sha256"] == candidate.sha
            wait_for(child_environment_path.exists)
            child_environment = json.loads(child_environment_path.read_text())
            for key, value in plan["runtime_environment"]["configuration"][
                "environment_variables"
            ].items():
                assert child_environment[key] == value
            assert child_environment["PATH"].split(os.pathsep)[:2] \
                == plan["runtime_environment"]["configuration"]["path_prepend"]
            assert child_environment["TMPDIR"] == str(inherited_tmpdir)
            backend = json.loads((output / "backend.json").read_text())
            backend_sha = file_sha256(output / "backend.json")
            assert health["backend"] == backend
            assert backend["runtime_environment"] == plan["runtime_environment"]
            assert backend["gateway_capabilities"] == {
                "response_format": [{"type": "json_object"}],
                "response_format_enforcement": "upstream",
            }
            assert health["source_sha256"] == fingerprint(plan["source_sha256"])
            assert health["worker_receipt_sha256"] == fingerprint(backend["worker"])
            request = request_body(model=plan["model_id"], stream=stream, n=1)
            if stream:
                request["stream_options"] = {"include_usage": True}
            with ThreadPoolExecutor(max_workers=4) as clients:
                futures = [clients.submit(http_request, endpoint, body=request) for _ in range(4)]
                assert upstream.all_entered.wait(timeout=5)
                assert upstream.peak == 4
                status, raw, _ = http_request(endpoint, body=request)
                assert status == 429 and json.loads(raw)["error"]["code"] == "busy"
                if active_shutdown:
                    finish.touch()
                else:
                    upstream.release.set()
                responses = [future.result(timeout=8) for future in futures]
                assert all(status == 200 for status, _, _ in responses)
                if not active_shutdown:
                    if stream:
                        assert all(b"[DONE]" in raw and b'"choices": []' in raw
                                   for _, raw, _ in responses)
                    else:
                        assert all(json.loads(raw)["backend"] == backend for _, raw, _ in responses)
                    finish.touch()
            supervisor.join(timeout=8)
            assert not supervisor.is_alive()
            assert errors == []
            assert file_sha256(output / "backend.json") == backend_sha
            final = json.loads((output / "status.json").read_text())
            assert final["status"] == "service_closed"
            assert final["cleanup_verified"] is True
            accounting = json.loads((output / "gateway-accounting.json").read_text())
            assert accounting["requests_received"] == 5
            assert accounting["admitted_requests"] == 4
            assert accounting["rejected_requests"] == 1
            assert accounting["peak_active_requests"] == 4
            assert accounting["active_requests"] == accounting["inflight_requests"] == 0
            gateway_rows = json.loads((output / "gateway-requests.json").read_text())["requests"]
            native_rows = [json.loads(row) for row in (output / "upstream-requests.jsonl")
                           .read_text().splitlines()]
            assert len(native_rows) == 4
            admitted = [row for row in gateway_rows if row["admitted"]]
            assert {row["upstream_request_id"] for row in admitted} \
                == {row["response_id"] for row in native_rows}
            assert all(row["request_seconds"] > 0 for row in admitted)
            if active_shutdown:
                assert accounting["completed_requests"] == 0
                assert accounting["failed_requests"] == 4
                assert accounting["unknown_usage_requests"] == 4
            else:
                assert accounting["completed_requests"] == 4
                assert accounting["known_total_tokens"] == sum(
                    row["usage"]["total_tokens"] for row in native_rows
                ) == 76
            assert events == ["lock_acquired", "native_launched", "gateway_persisted",
                              "native_reaped", "lock_released"]
        finally:
            upstream.release.set()
            finish.touch(exist_ok=True)
            supervisor.join(timeout=10)
            for child in native_children:
                if child.poll() is None:
                    child.terminate()
                    child.wait(timeout=3)
            assert not supervisor.is_alive()


def test_setup_failure_keeps_a_failed_status_receipt(candidate, monkeypatch):
    plan = prepare_candidate(candidate)
    from scripts import probe_allocator

    def failure(mode):
        raise ValueError("synthetic allocator setup failure")

    monkeypatch.setattr(probe_allocator, "configure_allocator", failure)
    with pytest.raises(ValueError, match="setup failure"):
        service.execute(candidate.path, candidate.sha)
    state = json.loads((Path(plan["output_directory"]) / "status.json").read_text())
    assert state["status"] == "failed"
    assert state["error_type"] == "ValueError"
    assert "finished_utc" in state
    assert not (Path(plan["output_directory"]) / "backend.json").exists()
