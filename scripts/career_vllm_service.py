"""Register and run the separate single-device vLLM NF4 inference candidate."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import signal
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from http.client import HTTPConnection
from pathlib import Path

from scripts import career_9b_pilot as pilot
from scripts.inspect_training_assets import _verify_model_snapshot, file_identity, file_sha256
from wll.gpu_idle import MAX_JOB_SECONDS
from wll.protocol import fingerprint
from wll.storage import atomic_json
from wll.vllm_gateway import VLLMGateway, create_server

ROOT = Path(__file__).resolve().parents[1]
PROJECT_GPU_LOCK = pilot.PROJECT_GPU_LOCK
MODEL_ID = "qwen35-9b-career-vllm-nf4-001"
WORKER_CLASS = "scripts.career_vllm_worker.CareerVLLMWorker"
RELEASES = {
    "vllm": {
        "version": "0.34.0",
        "commit": "62d4bc3c7e33b1b6c906e233e6af2d3506c482ca",
        "wheel_sha256": "79ca4b3cd74aec08c4bf476bdf0cb15735b605ae5368526a2faae1e30f044ca2",
    },
    "vllm-bnb-plugin": {
        "version": "0.0.3",
        "commit": "d4914a9e3c5927b33b7ef941385a4fda2187e2b9",
        "wheel_sha256": "46d5ce93018ea8daf92bc15235f19a01078e1f4c16303f5946cc1575404c094c",
    },
}
RUNTIME_PINS = {
    "vllm": "0.34.0", "vllm-bnb-plugin": "0.0.3",
    "torch": "2.14.0", "bitsandbytes": "0.50.2",
}
RUNTIME_FILES = {
    "vllm": (
        "vllm/entrypoints/cli/main.py", "vllm/entrypoints/common/cli_args.py",
        "vllm/engine/arg_utils.py", "vllm/v1/worker/worker_base.py",
        "vllm/v1/worker/gpu_worker.py", "vllm/v1/executor/uniproc_executor.py",
        "vllm/model_executor/models/qwen3_5.py",
        "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py",
        "vllm/v1/worker/gpu/model_runner.py", "vllm/v1/worker/gpu/attn_utils.py",
        "vllm/v1/worker/utils.py", "vllm/lora/worker_manager.py",
        "vllm/lora/model_manager.py", "vllm/lora/lora_model.py", "vllm/lora/lora_weights.py",
        "vllm/lora/layers/column_parallel_linear.py",
        "vllm/config/scheduler.py", "vllm/config/attention.py", "vllm/config/cache.py",
        "vllm/config/model.py", "vllm/platforms/cuda.py",
        "vllm/config/structured_outputs.py", "vllm/sampling_params.py",
        "vllm/v1/structured_output/backend_xgrammar.py",
        "vllm/model_executor/models/interfaces.py",
        "vllm/v1/kv_cache_interface.py", "vllm/v1/core/kv_cache_config_builder.py",
        "vllm/v1/core/kv_cache_planning.py", "vllm/v1/core/kv_cache_utils.py",
        "vllm/v1/attention/backends/flash_attn.py", "vllm/v1/attention/backends/fa_utils.py",
        "vllm/vllm_flash_attn/flash_attn_interface.py",
        "vllm/entrypoints/openai/chat_completion/protocol.py",
        "vllm/entrypoints/generate/base/protocol.py",
        "vllm/entrypoints/openai/completion/protocol.py",
        "vllm/entrypoints/openai/completion/serving.py", "vllm/renderers/params.py",
    ),
    "vllm-bnb-plugin": (
        "vllm_bnb_plugin/__init__.py", "vllm_bnb_plugin/bitsandbytes_loader.py",
        "vllm_bnb_plugin/quantization/config.py", "vllm_bnb_plugin/quantization/linear.py",
    ),
    "torch": ("torch/cuda/__init__.py",),
}
SOURCE_FILES = tuple(dict.fromkeys((
    *pilot.SOURCE_FILES, "scripts/career_vllm_service.py", "scripts/career_vllm_worker.py",
    "scripts/career_streaming_service.py", "wll/vllm_gateway.py",
    "wll/protocol.py", "docs/INFERENCE_RUNTIME_COMPATIBILITY_2026-11-23.md",
)))
RECIPE = {
    "quantization": "bitsandbytes", "load_format": "bitsandbytes",
    "inflight_quant_type": "nf4", "compress_statistics": True,
    "double_quant_metadata_dequantized_on_load": True,
    "dtype": "bfloat16", "lora_dtype": "bfloat16", "max_lora_rank": 16,
    "language_model_only": True, "tensor_parallel_size": 1, "pipeline_parallel_size": 1,
    "distributed_executor_backend": "uni", "gpu_memory_utilization": 0.80,
    "kv_cache_memory_bytes": 6442450944,
    "enable_extensible_kv_cache": False, "enable_sleep_mode": False,
    "enforce_eager": True, "max_model_len": 16384, "max_num_seqs": 4,
    "max_num_batched_tokens": 4096, "enable_prefix_caching": False,
    "enable_chunked_prefill": True,
    "attention_backend": "FLASH_ATTN",
    "gdn_prefill_backend": "triton",
    "logprobs_mode": "raw_logprobs",
    "structured_outputs_backend": "auto",
    "default_max_output_tokens": 1024, "temperature": 0.0, "seed": 17,
    "cpu_threads": 2, "worker_cls": WORKER_CLASS,
    "chat_template_kwargs": {"enable_thinking": False},
    "template": {"add_generation_prompt": True, "enable_thinking": False,
                 "add_special_tokens": False},
    "gateway": {
        "max_concurrency": 4, "request_timeout_seconds": 90,
        "socket_timeout_seconds": 5, "max_context": 16384, "max_output_tokens": 1024,
    },
    "environment": {
        "VLLM_PLUGINS": "bitsandbytes", "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "VLLM_ENABLE_V1_MULTIPROCESSING": "1", "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
    },
}


def runtime_snapshot():
    """Inspect installed distributions and their declared dependencies without CUDA imports."""
    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet
    from packaging.utils import canonicalize_name

    if (sys.platform != "linux" or platform.machine() != "x86_64"
            or not (3, 11) <= sys.version_info[:2] < (3, 15)
            or os.environ.get("CUDA_VISIBLE_DEVICES") != ""):
        raise ValueError("runtime inspection requires Linux x86_64, Python 3.11-3.14 and empty CUDA visibility")
    packages, distributions = {}, {}
    pending = [(name, "") for name in (*RUNTIME_PINS, "transformers")]
    visited = set()
    while pending:
        name, extra = pending.pop()
        name = canonicalize_name(name)
        if (name, extra) in visited:
            continue
        visited.add((name, extra))
        distribution = importlib.metadata.distribution(name)
        distributions[name] = distribution
        python_requirement = distribution.metadata.get("Requires-Python", "")
        if not SpecifierSet(python_requirement).contains(platform.python_version()):
            raise ValueError(f"installed {name} interpreter requirement differs")
        requirements = distribution.requires or []
        metadata_files = {}
        for item in distribution.files or ():
            if item.name in {"METADATA", "RECORD"} and ".dist-info" in str(item):
                path = Path(distribution.locate_file(item)).absolute()
                metadata_files[item.name] = {"path": str(path), "sha256": file_sha256(path)}
        packages[name] = {
            "version": distribution.version, "requires_dist": requirements,
            "requires_python": python_requirement, "metadata_files": metadata_files,
        }
        for text in requirements:
            requirement = Requirement(text)
            if requirement.marker and not requirement.marker.evaluate({"extra": extra}):
                continue
            dependency = importlib.metadata.distribution(requirement.name)
            if not requirement.specifier.contains(dependency.version):
                raise ValueError(f"installed dependency differs: {name} requires {text}")
            pending.extend((requirement.name, value) for value in ("", *requirement.extras))
    for name, expected in RUNTIME_PINS.items():
        if not SpecifierSet(f"=={expected}").contains(packages[name]["version"]):
            raise ValueError(f"registered runtime requires {name}=={expected}")
    if not SpecifierSet(">=5.16.1,<5.23.0").contains(packages["transformers"]["version"]):
        raise ValueError("registered runtime Transformers range differs")
    plugin = distributions["vllm-bnb-plugin"]
    if not any(entry.group == "vllm.general_plugins" and entry.name == "bitsandbytes"
               and entry.value == "vllm_bnb_plugin:register" for entry in plugin.entry_points):
        raise ValueError("official BitsAndBytes plugin entry point differs")
    files = {}
    for name, inventory in RUNTIME_FILES.items():
        for relative in inventory:
            path = Path(distributions[name].locate_file(relative)).absolute()
            files[relative] = {"path": str(path), "sha256": file_sha256(path)}
    kernels = {}
    for item in distributions["vllm"].files or ():
        if item.name.startswith("_vllm_fa2_C") and item.name.endswith(".so"):
            path = Path(distributions["vllm"].locate_file(item)).absolute()
            kernels[str(item)] = {"path": str(path), "sha256": file_sha256(path)}
    if len(kernels) != 1:
        raise ValueError("registered FLASH_ATTN requires the wheel's native FA2 kernel")
    imported = sorted({"torch", "transformers", "bitsandbytes", "vllm", "peft"} & sys.modules.keys())
    if imported:
        raise ValueError("runtime inspection imported optional GPU packages")
    report = {
        "schema_version": 1, "python": sys.executable, "python_version": platform.python_version(),
        "python_realpath": str(Path(sys.executable).resolve()),
        "python_sha256": file_sha256(Path(sys.executable).resolve()),
        "python_identity": file_identity(Path(sys.executable).resolve()),
        "platform": sys.platform, "machine": platform.machine(), "packages": packages,
        "files": files, "kernels": kernels, "releases": RELEASES,
        "cuda_visible_devices": "", "gpu_imports": imported,
    }
    report["receipt_sha256"] = fingerprint(report)
    return report


def inspect_runtime(python):
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", WLL_GPU9_SHARED="0",
                       PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
    result = subprocess.run(
        [str(python), "-B", "-m", "scripts.career_vllm_service", "inspect-runtime"],
        cwd=ROOT, env=environment, capture_output=True, text=True, check=True, timeout=120,
    )
    return json.loads(result.stdout)


def validate_runtime(report):
    receipt = {key: value for key, value in report.items() if key != "receipt_sha256"}
    if (report.get("schema_version") != 1 or report.get("releases") != RELEASES
            or report.get("receipt_sha256") != fingerprint(receipt)
            or report.get("cuda_visible_devices") != "" or report.get("gpu_imports") != []
            or report.get("platform") != "linux" or report.get("machine") != "x86_64"
            or len(report.get("kernels", {})) != 1
            or set(report["files"]) != {name for names in RUNTIME_FILES.values() for name in names}):
        raise ValueError("runtime CPU receipt differs")
    executable = Path(report["python"]).resolve(strict=True)
    if (str(executable) != report["python_realpath"]
            or file_identity(executable) != report["python_identity"]
            or file_sha256(executable) != report["python_sha256"]):
        raise ValueError("runtime interpreter changed")
    for name, expected in RUNTIME_PINS.items():
        if report["packages"][name]["version"].split("+")[0] != expected:
            raise ValueError("runtime version differs")
    for metadata in (*report["files"].values(), *report["kernels"].values()):
        if file_sha256(metadata["path"]) != metadata["sha256"]:
            raise ValueError("runtime implementation changed")
    for package in report["packages"].values():
        for metadata in package["metadata_files"].values():
            if file_sha256(metadata["path"]) != metadata["sha256"]:
                raise ValueError("runtime distribution metadata changed")


def read_runtime_environment(path, python):
    """Bind the CPU installation's launch settings to its selected interpreter."""
    path = Path(path).resolve(strict=True)
    configuration = json.loads(path.read_text())
    if not isinstance(configuration, dict):
        raise ValueError("invalid runtime launch environment")
    variables = configuration.get("environment_variables")
    prefixes = configuration.get("path_prepend")
    if (configuration.get("schema_version") != 1
            or configuration.get("environment") != str(Path(python).absolute().parent.parent)
            or not isinstance(variables, dict)
            or any(not isinstance(key, str) or not key or not isinstance(value, str)
                   for key, value in variables.items())
            or not isinstance(prefixes, list)
            or any(not isinstance(prefix, str) or not Path(prefix).is_absolute()
                   for prefix in prefixes)):
        raise ValueError("invalid runtime launch environment")
    return {"path": str(path), "sha256": file_sha256(path), "configuration": configuration}


def vllm_argv(plan, assets):
    argv = [
        "serve", assets["model"]["model_directory"],
        "--host", "127.0.0.1", "--port", str(plan["port"]),
        "--served-model-name", MODEL_ID,
        "--quantization", "bitsandbytes", "--load-format", "bitsandbytes",
        "--dtype", "bfloat16", "--tensor-parallel-size", "1",
        "--pipeline-parallel-size", "1", "--distributed-executor-backend", "uni",
        "--worker-cls", WORKER_CLASS, "--language-model-only",
        "--gpu-memory-utilization", "0.80", "--no-enable-extensible-kv-cache",
        "--kv-cache-memory-bytes", "6442450944",
        "--no-enable-sleep-mode", "--enforce-eager", "--max-model-len", "16384",
        "--max-num-seqs", "4", "--max-num-batched-tokens", "4096",
        "--enable-chunked-prefill", "--no-enable-prefix-caching",
        "--attention-backend", "FLASH_ATTN",
        "--additional-config", json.dumps({"gdn_prefill_backend": "triton"}),
        "--logprobs-mode", "raw_logprobs", "--seed", "17",
        "--structured-outputs-config", json.dumps({"backend": "auto"}),
        "--generation-config", "vllm",
        "--override-generation-config", json.dumps({"temperature": 0.0, "max_new_tokens": 1024}),
        "--default-chat-template-kwargs", json.dumps({"enable_thinking": False}),
        "--middleware", "scripts.career_vllm_service.RequestCostMiddleware",
    ]
    if "adapter" in plan:
        argv.extend([
            "--enable-lora", "--max-lora-rank", "16", "--lora-dtype", "bfloat16",
            "--max-loras", "1", "--lora-modules",
            json.dumps({"name": plan["model_id"], "path": plan["adapter"]["adapter_directory"]}),
        ])
    return argv


class RequestCostMiddleware:
    """Record native JSON and SSE usage for gateway and direct numerical requests."""

    def __init__(self, app):
        self.app = app
        ownership = json.loads(Path(os.environ["WLL_CAREER_VLLM_OWNERSHIP"]).read_text())
        self.output = Path(ownership["output_directory"]) / "upstream-requests.jsonl"
        self.plan_sha256 = ownership["plan_sha256"]

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] not in {
            "/v1/chat/completions", "/v1/completions",
        }:
            return await self.app(scope, receive, send)
        started = time.monotonic()
        request_hash = hashlib.sha256()
        request_bytes = 0
        response_bytes = 0
        status = None
        streaming = False
        buffer = bytearray()
        usage = None
        response_id = None
        finish = False
        done = False
        first_content = None
        error_type = None
        response_error = False
        accounting_error = None
        response_bytes_sent = 0
        request_body_complete = False
        transport_failed = False

        def observe(payload):
            nonlocal usage, response_id, finish, first_content, response_error, accounting_error
            if not isinstance(payload, dict):
                accounting_error = "non_object_response"
                return
            if payload.get("usage") is not None:
                usage = payload["usage"]
            response_id = payload.get("id", response_id)
            response_error = response_error or "error" in payload
            choices = payload.get("choices", [])
            if not isinstance(choices, list) or any(not isinstance(choice, dict) for choice in choices):
                accounting_error = "invalid_choices"
                return
            finish = finish or any(choice.get("finish_reason") is not None for choice in choices)
            if first_content is None and any(
                (isinstance(choice.get("delta"), dict) and choice["delta"].get("content"))
                or choice.get("text") or
                (isinstance(choice.get("message"), dict) and choice["message"].get("content"))
                for choice in choices
            ):
                first_content = time.monotonic() - started

        def observe_json(data):
            nonlocal accounting_error
            try:
                payload = json.loads(data)
            except (ValueError, UnicodeDecodeError):
                accounting_error = "non_json_response"
                return
            observe(payload)

        async def counted_receive():
            nonlocal request_bytes, request_body_complete
            message = await receive()
            body = message.get("body", b"")
            request_hash.update(body)
            request_bytes += len(body)
            if message["type"] == "http.request" and not message.get("more_body", False):
                request_body_complete = True
            return message

        async def counted_send(message):
            nonlocal response_bytes, response_bytes_sent, status, streaming, done, transport_failed
            if message["type"] == "http.response.start":
                status = message["status"]
                streaming = any(name.lower() == b"content-type" and b"text/event-stream" in value
                                for name, value in message.get("headers", []))
            if message["type"] == "http.response.body":
                body = message.get("body", b"")
                response_bytes += len(body)
                buffer.extend(body)
                if streaming:
                    while True:
                        positions = [(buffer.find(delimiter), delimiter)
                                     for delimiter in (b"\n\n", b"\r\n\r\n")]
                        available = [(index, delimiter) for index, delimiter in positions if index >= 0]
                        if not available:
                            break
                        index, delimiter = min(available)
                        event, remainder = bytes(buffer[:index]), buffer[index + len(delimiter):]
                        buffer[:] = remainder
                        for line in event.splitlines():
                            if line == b"data: [DONE]":
                                done = True
                            elif line.startswith(b"data: "):
                                observe_json(line[6:])
                elif not message.get("more_body", False) and buffer:
                    observe_json(buffer)
                    buffer.clear()
            try:
                await send(message)
            except OSError:
                transport_failed = True
                raise
            if message["type"] == "http.response.body":
                response_bytes_sent += len(message.get("body", b""))

        try:
            await self.app(scope, counted_receive, counted_send)
        except BaseException as exc:
            error_type = type(exc).__name__
            raise
        finally:
            if streaming and buffer.strip() and accounting_error is None:
                accounting_error = "truncated_sse_event"
            completed = (error_type is None and not response_error and accounting_error is None
                         and status is not None and 200 <= status < 300 and finish)
            receipt = {
                "schema_version": 1, "plan_sha256": self.plan_sha256,
                "path": scope["path"], "request_sha256": request_hash.hexdigest(),
                "request_bytes": request_bytes, "response_bytes_attempted": response_bytes,
                "request_body_complete": request_body_complete,
                "response_bytes_sent": response_bytes_sent,
                "response_id": response_id, "http_status": status, "stream": streaming,
                "usage": usage, "usage_available": usage is not None,
                "completed": completed and (done or not streaming),
                "finish_reason_observed": finish, "done_observed": done,
                "first_content_pre_send_seconds": first_content,
                "observed_request_seconds": time.monotonic() - started,
                "error_type": error_type, "utc": datetime.now(UTC).isoformat(),
                "upstream_error_observed": response_error, "accounting_error": accounting_error,
                "transport_failed": transport_failed,
            }
            data = (json.dumps(receipt, separators=(",", ":")) + "\n").encode()
            descriptor = os.open(self.output, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
            try:
                os.write(descriptor, data)
                os.fsync(descriptor)
            finally:
                os.close(descriptor)


def source_inventory(adapter):
    sources = set(SOURCE_FILES)
    if adapter is not None:
        from scripts import career_9b_sft as sft

        sources.update(sft.SOURCE_FILES)
    return sources


def model_identity(assets):
    """Bind verified model bytes across separate CPU software receipts."""
    model = assets["model"]
    return fingerprint({
        "repo": model["repo"], "revision": model["revision"],
        "files": {name: {"bytes": metadata["bytes"], "sha256": metadata["sha256"]}
                  for name, metadata in model["files"].items()},
    })


def verify_adapter(checkpoint_path, checkpoint_sha, assets, policy_sha):
    checkpoint_path = Path(checkpoint_path).resolve(strict=True)
    if file_sha256(checkpoint_path) != checkpoint_sha:
        raise ValueError("adapter checkpoint registration changed")
    if (checkpoint_path.name != "registration.json"
            or checkpoint_path.parent.parent.name != "checkpoints"):
        raise ValueError("registered SFT checkpoint receipt required")
    checkpoint = json.loads(checkpoint_path.read_text())
    status = json.loads((checkpoint_path.parent.parent.parent / "status.json").read_text())
    training_path = Path(status["plan_path"])
    training_sha = checkpoint["bindings"]["plan_sha256"]
    if status["plan_sha256"] != training_sha or file_sha256(training_path) != training_sha:
        raise ValueError("adapter checkpoint training-plan binding differs")
    training = json.loads(training_path.read_text())
    if training["python"] != sys.executable:
        # The frozen training loader validates its original software receipt in
        # the original interpreter. The new serving environment stays independent.
        code = (
            "import json, sys\n"
            "from scripts.career_vllm_service import verify_adapter\n"
            "args = json.load(sys.stdin)\n"
            "adapter, training_assets = verify_adapter(**args)\n"
            "print(json.dumps({'adapter': adapter, 'training_assets': training_assets}))\n"
        )
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", WLL_GPU9_SHARED="0",
                           PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
        try:
            result = subprocess.run(
                [training["python"], "-B", "-c", code], cwd=ROOT, env=environment,
                input=json.dumps({"checkpoint_path": str(checkpoint_path),
                                  "checkpoint_sha": checkpoint_sha, "assets": assets,
                                  "policy_sha": policy_sha}),
                capture_output=True, text=True, check=True, timeout=120,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            raise ValueError("original training interpreter validation failed") from exc
        verified = json.loads(result.stdout)
        if (file_sha256(checkpoint_path) != checkpoint_sha
                or file_sha256(training_path) != training_sha):
            raise ValueError("adapter registration changed during original environment validation")
        return verified["adapter"], verified["training_assets"]
    original_assets_sha = checkpoint["bindings"]["assets_sha256"]
    adapter = pilot._verified_adapter(
        checkpoint_path, checkpoint_sha, original_assets_sha, policy_sha, independent_policy=True,
    )
    original_assets = json.loads(Path(training["assets_path"]).read_text())
    if model_identity(original_assets) != model_identity(assets):
        raise ValueError("inference model bytes differ from the verified adapter base")
    return adapter, {"path": training["assets_path"], "sha256": training["assets_sha256"]}


def read_plan(path, expected_sha):
    """Check frozen files in both the CPU parent and the already-imported GPU worker."""
    path = Path(path)
    if file_sha256(path) != expected_sha:
        raise ValueError("vLLM registration changed")
    plan = json.loads(path.read_text())
    adapter = plan.get("adapter")
    if adapter is not None and not isinstance(adapter, dict):
        raise ValueError("invalid native adapter registration")
    expected_model = MODEL_ID if adapter is None else f"{MODEL_ID}-sft-{adapter['checkpoint_sha256']}"
    if (plan.get("schema_version") != 1 or plan.get("runtime_kind") != "vllm"
            or not isinstance(plan.get("run_id"), str) or not plan["run_id"]
            or any(value not in "abcdefghijklmnopqrstuvwxyz0123456789-" for value in plan["run_id"])
            or plan.get("source_root") != str(ROOT) or plan.get("model_id") != expected_model
            or plan.get("project_gpu_lock") != str(PROJECT_GPU_LOCK) or plan.get("recipe") != RECIPE
            or type(plan.get("port")) is not int or not 1024 <= plan["port"] <= 65535
            or type(plan.get("gateway_port")) is not int
            or not 1024 <= plan["gateway_port"] <= 65535
            or plan["gateway_port"] == plan["port"]
            or type(plan.get("job_wall_seconds")) is not int
            or not 1 <= plan["job_wall_seconds"] <= MAX_JOB_SECONDS
            or plan.get("budget") != {"max_runtime_seconds": plan["job_wall_seconds"],
                                     "allocator_limit_mib": 20480}):
        raise ValueError("invalid vLLM registration")
    launch = plan.get("runtime_environment")
    if launch is not None and not isinstance(launch, dict):
        raise ValueError("invalid runtime launch environment registration")
    if launch is not None and read_runtime_environment(
        launch["path"], plan["vllm_python"],
    ) != launch:
        raise ValueError("runtime launch environment changed")
    if set(plan["source_sha256"]) != source_inventory(adapter):
        raise ValueError("vLLM source inventory differs")
    for name, digest in plan["source_sha256"].items():
        if file_sha256(ROOT / name) != digest:
            raise ValueError("vLLM source changed")
    if file_sha256(plan["policy_path"]) != plan["policy_sha256"]:
        raise ValueError("serving GPU policy changed")
    pilot._service_policy(plan["policy_path"])
    if file_sha256(plan["assets_path"]) != plan["assets_sha256"]:
        raise ValueError("model asset receipt changed")
    assets = json.loads(Path(plan["assets_path"]).read_text())
    if (assets["model"]["repo"] != "Qwen/Qwen3.5-9B"
            or assets["environment"]["cuda_initialized"] is not False):
        raise ValueError("verified CPU Qwen3.5-9B assets required")
    _verify_model_snapshot(assets["model"]["model_directory"], assets["model"]["files"])
    if model_identity(assets) != plan["model_identity_sha256"]:
        raise ValueError("registered model byte identity differs")
    validate_runtime(plan["runtime"])
    if plan["vllm_argv"] != vllm_argv(plan, assets):
        raise ValueError("frozen vLLM argv differs")
    if adapter is not None:
        bindings = [
            (plan["training_assets"]["path"], plan["training_assets"]["sha256"]),
            (adapter["checkpoint_path"], adapter["checkpoint_sha256"]),
            (adapter["training_plan_path"], adapter["training_plan_sha256"]),
            (adapter["training_policy_path"], adapter["training_policy_sha256"]),
            *((row["path"], row["sha256"]) for row in adapter["evidence_files"].values()),
        ]
        for name, digest in bindings:
            if file_sha256(name) != digest:
                raise ValueError("original adapter evidence changed")
        training = json.loads(Path(adapter["training_plan_path"]).read_text())
        if (training["source_sha256"] != adapter["training_source_sha256"]
                or training["policy_sha256"] != adapter["training_policy_sha256"]
                or training["assets_sha256"] != plan["training_assets"]["sha256"]
                or model_identity(json.loads(Path(plan["training_assets"]["path"]).read_text()))
                != plan["model_identity_sha256"]):
            raise ValueError("original training identity differs")
        for name, digest in training["source_sha256"].items():
            if file_sha256(Path(training["source_root"]) / name) != digest:
                raise ValueError("original training source changed")
        directory = Path(adapter["adapter_directory"])
        if (directory.is_symlink()
                or {str(item.relative_to(directory)) for item in directory.rglob("*")
                    if item.is_file()} != set(adapter["adapter_files"])):
            raise ValueError("adapter payload inventory changed")
        for name, metadata in adapter["adapter_files"].items():
            file = directory / name
            if file.is_symlink() or file_sha256(file) != metadata["sha256"]:
                raise ValueError("adapter payload changed")
    return plan, assets


def load_plan(path, expected_sha):
    plan, assets = read_plan(path, expected_sha)
    if "adapter" in plan:
        adapter = plan["adapter"]
        verified, training_assets = verify_adapter(
            adapter["checkpoint_path"], adapter["checkpoint_sha256"],
            assets, plan["policy_sha256"],
        )
        if verified != adapter or training_assets != plan["training_assets"]:
            raise ValueError("vLLM adapter registration differs")
    return plan, assets


def prepare(args):
    if (not args.run_id or any(value not in "abcdefghijklmnopqrstuvwxyz0123456789-"
                               for value in args.run_id)
            or type(args.port) is not int or not 1024 <= args.port <= 65535
            or type(args.gateway_port) is not int or not 1024 <= args.gateway_port <= 65535
            or args.gateway_port == args.port
            or type(args.max_runtime_seconds) is not int
            or not 1 <= args.max_runtime_seconds <= MAX_JOB_SECONDS
            or (args.adapter_checkpoint is None) != (args.adapter_checkpoint_sha256 is None)):
        raise ValueError("invalid vLLM prepare settings")
    python = Path(args.vllm_python).absolute()
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ValueError("executable vLLM interpreter required")
    launch = (read_runtime_environment(args.runtime_environment, python)
              if args.runtime_environment is not None else None)
    pilot._service_policy(args.policy)
    assets = json.loads(args.assets.read_text())
    if (assets["model"]["repo"] != "Qwen/Qwen3.5-9B"
            or assets["environment"]["cuda_initialized"] is not False):
        raise ValueError("verified CPU Qwen3.5-9B assets required")
    _verify_model_snapshot(assets["model"]["model_directory"], assets["model"]["files"])
    runtime = inspect_runtime(python)
    validate_runtime(runtime)
    if runtime["python"] != str(python):
        raise ValueError("vLLM interpreter receipt differs")
    plan = {
        "schema_version": 1, "runtime_kind": "vllm", "run_id": args.run_id,
        "source_root": str(ROOT), "python": sys.executable, "vllm_python": str(python),
        "model_id": MODEL_ID, "port": args.port, "gateway_port": args.gateway_port,
        "recipe": RECIPE, "runtime": runtime, "runtime_environment": launch,
        "assets_path": str(args.assets.resolve()), "assets_sha256": file_sha256(args.assets),
        "model_identity_sha256": model_identity(assets),
        "policy_path": str(args.policy.resolve()), "policy_sha256": file_sha256(args.policy),
        "project_gpu_lock": str(PROJECT_GPU_LOCK),
        "output_directory": str(args.output.resolve().parent / args.run_id),
        "job_wall_seconds": args.max_runtime_seconds,
        "budget": {"max_runtime_seconds": args.max_runtime_seconds, "allocator_limit_mib": 20480},
        "registered_utc": datetime.now(UTC).isoformat(),
        "evidence_scope": "runtime_loading_and_lifecycle",
    }
    if args.adapter_checkpoint is not None:
        plan["adapter"], plan["training_assets"] = verify_adapter(
            args.adapter_checkpoint, args.adapter_checkpoint_sha256,
            assets, plan["policy_sha256"],
        )
        plan["model_id"] = f"{MODEL_ID}-sft-{args.adapter_checkpoint_sha256}"
    plan["source_sha256"] = {name: file_sha256(ROOT / name)
                             for name in sorted(source_inventory(plan.get("adapter")))}
    plan["vllm_argv"] = vllm_argv(plan, assets)
    args.output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(plan, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps({"plan": str(args.output.resolve()), "plan_sha256": file_sha256(args.output),
                      "model_id": plan["model_id"], "vllm_argv": plan["vllm_argv"],
                      "upstream_url": f"http://127.0.0.1:{plan['port']}",
                      "gateway_url": f"http://127.0.0.1:{plan['gateway_port']}/v1",
                      "output_directory": plan["output_directory"],
                      "source_fingerprint_sha256": fingerprint(plan["source_sha256"])}))


def enqueue(plan_path, plan_sha):
    plan, _ = load_plan(plan_path, plan_sha)
    directory = ROOT / "artifacts"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    queue = directory / "gpu-idle-queue.json"
    heartbeat = directory / f"gpu-idle-heartbeat-{plan['run_id']}"
    if (queue.exists() or (directory / f"gpu-idle-job-{plan['run_id']}.json").exists()
            or (directory / f"gpu-idle-ticket-{plan['run_id']}.consumed.json").exists()):
        raise FileExistsError("vLLM queue or attempt already exists")
    job = {
        "id": plan["run_id"], "max_runtime_seconds": plan["job_wall_seconds"],
        "argv": [plan["python"], "-B", "-m", "scripts.career_vllm_service", "execute",
                 "--plan", str(Path(plan_path).resolve()), "--plan-sha256", plan_sha],
    }
    heartbeat.touch(exist_ok=False)
    try:
        with queue.open("x") as stream:
            json.dump(job, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        heartbeat.unlink(missing_ok=True)
        raise
    print(json.dumps({"queued": job["id"]}))


def wait_for_job(plan_path, plan_sha):
    plan, _ = load_plan(plan_path, plan_sha)
    directory = ROOT / "artifacts"
    heartbeat = directory / f"gpu-idle-heartbeat-{plan['run_id']}"
    result = directory / f"gpu-idle-job-{plan['run_id']}.json"
    started = time.monotonic()
    admitted = False
    try:
        while time.monotonic() - started < plan["job_wall_seconds"] + 1800:
            heartbeat.touch()
            if result.exists():
                state = json.loads(result.read_text())
                if not admitted and state["status"] in {"dispatching", "running"}:
                    # Queue idleness must not shorten the admitted serving lease.
                    started = time.monotonic()
                    admitted = True
                if state["status"] == "finished":
                    print(json.dumps(state))
                    if type(state.get("exit_code")) is not int:
                        raise RuntimeError("vLLM worker completion is unknown")
                    return state["exit_code"]
            time.sleep(15)
        raise TimeoutError("vLLM queue wait exceeded its registered budget")
    finally:
        heartbeat.unlink(missing_ok=True)


def job_processes(group):
    from scripts.career_vllm_worker import process_identity

    processes = {}
    for path in Path("/proc").iterdir():
        if not path.name.isdecimal():
            continue
        try:
            identity = process_identity(int(path.name))
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if identity["process_group"] == group and identity["session"] == group:
            processes[path.name] = identity
    return processes


def stop_runtime(child):
    """Stop and reap only the newly created runtime session before releasing GPU ownership."""
    known = job_processes(child.pid)
    forced = False
    for signum, grace in ((signal.SIGTERM, 5), (signal.SIGKILL, 3)):
        current = job_processes(child.pid)
        known.update(current)
        if not current:
            break
        forced = signum == signal.SIGKILL
        try:
            os.killpg(child.pid, signum)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            child.poll()
            current = job_processes(child.pid)
            known.update(current)
            for pid, identity in current.items():
                if int(pid) != child.pid and identity["parent_pid"] == os.getpid():
                    try:
                        os.waitpid(int(pid), os.WNOHANG)
                    except ChildProcessError:
                        pass
            if not job_processes(child.pid):
                break
            time.sleep(0.05)
    wait_error = None
    try:
        child.wait(timeout=1)
    except subprocess.TimeoutExpired as exc:
        wait_error = type(exc).__name__
    remaining = job_processes(child.pid)
    return {"processes": known, "remaining_processes": remaining,
            "forced_termination": forced, "root_exit_code": child.returncode,
            "processes_reaped": not remaining, "wait_error": wait_error}


def runtime_ready(port):
    connection = HTTPConnection("127.0.0.1", port, timeout=1)
    try:
        connection.request("GET", "/health")
        response = connection.getresponse()
        return response.status == 200
    except (OSError, ConnectionError):
        return False
    finally:
        connection.close()


def worker_receipts(output, plan_sha):
    receipts = []
    for path in output.glob("worker-*.json"):
        receipt = json.loads(path.read_text())
        if receipt.get("plan_sha256") != plan_sha or receipt.get("worker_cls") != WORKER_CLASS:
            raise ValueError("actual worker receipt identity differs")
        receipts.append(receipt)
    return receipts


def stop_gateway(gateway, server, owner, output, plan_sha):
    """Close every owned exchange and persist its costs before native shutdown."""
    try:
        gateway.close()
        if owner is not None and owner.ident is not None:
            server.shutdown()
    finally:
        try:
            if server is not None:
                server.server_close()
        finally:
            if owner is not None and owner.ident is not None:
                owner.join(timeout=5)
    accounting = gateway.accounting()
    atomic_json(output / "gateway-accounting.json", accounting)
    atomic_json(output / "gateway-requests.json", {
        "schema_version": 1, "plan_sha256": plan_sha, "model_id": gateway.model_id,
        "requests": gateway.closed_requests(),
    })
    cleanup = {
        "admission_closed": gateway.closing,
        "server_thread_joined": owner is None or not owner.is_alive(),
        "active_handlers": server.active_handlers if server is not None else 0,
        "accounting_complete": accounting["accounting_complete"],
        "accounting_sha256": file_sha256(output / "gateway-accounting.json"),
        "requests_sha256": file_sha256(output / "gateway-requests.json"),
    }
    atomic_json(output / "gateway-cleanup.json", cleanup)
    if (not cleanup["admission_closed"] or not cleanup["server_thread_joined"]
            or cleanup["active_handlers"] or not cleanup["accounting_complete"]):
        raise RuntimeError("owned gateway exchanges or HTTP threads remain")
    return cleanup


def execute(plan_path, plan_sha):
    plan, assets = load_plan(plan_path, plan_sha)
    if sys.executable != plan["python"]:
        raise ValueError("registered parent interpreter differs")
    if plan.get("runtime_environment") is not None:
        launch = plan["runtime_environment"]["configuration"]
        os.environ.update(launch["environment_variables"])
        os.environ["PATH"] = os.pathsep.join([*launch["path_prepend"], os.environ.get("PATH", "")])
    if inspect_runtime(plan["vllm_python"]) != plan["runtime"]:
        raise ValueError("installed vLLM runtime differs from CPU registration")
    output = Path(plan["output_directory"])
    output.mkdir(mode=0o700)
    state = {
        "run_id": plan["run_id"], "plan_path": str(Path(plan_path).resolve()),
        "plan_sha256": plan_sha, "status": "admitting", "cleanup_verified": False,
        "task_results_measured": False, "evidence_scope": plan["evidence_scope"],
    }
    atomic_json(output / "status.json", state)
    from scripts.career_vllm_worker import enable_subreaper, process_identity
    from scripts.probe_allocator import configure_allocator
    from wll.gpu_policy import acquire_gpu, query_smi

    started = time.monotonic()
    child = None
    gateway = server = owner = None
    gateway_closed = True
    try:
        configure_allocator("expandable")
        enable_subreaper()
        with acquire_gpu(policy_path=plan["policy_path"], lock_path=PROJECT_GPU_LOCK) as gpu:
            try:
                if gpu["policy_sha256"] != plan["policy_sha256"]:
                    raise ValueError("admitted serving GPU policy differs")
                lock = PROJECT_GPU_LOCK.stat()
                admission = PROJECT_GPU_LOCK.parent / f"gpu9-admission-{os.getpid()}.json"
                ownership = {
                    "schema_version": 1, "plan_path": str(Path(plan_path).resolve()),
                    "plan_sha256": plan_sha, "output_directory": str(output), "gpu": gpu,
                    "parent": process_identity(os.getpid()),
                    "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                    "project_gpu_lock": str(PROJECT_GPU_LOCK),
                    "lock_device": lock.st_dev, "lock_inode": lock.st_ino,
                    "admission_path": str(admission), "admission_sha256": file_sha256(admission),
                }
                ownership_path = output / "ownership.json"
                atomic_json(ownership_path, ownership)
                environment = dict(os.environ, **RECIPE["environment"],
                                   CUDA_VISIBLE_DEVICES=gpu["gpu_uuid"], WLL_GPU9_SHARED="0",
                                   WLL_GPU_ALLOCATOR_LIMIT_MIB="20480", PYTHONPATH=str(ROOT),
                                   PYTHONDONTWRITEBYTECODE="1",
                                   WLL_CAREER_VLLM_OWNERSHIP=str(ownership_path),
                                   WLL_CAREER_VLLM_OWNERSHIP_SHA256=file_sha256(ownership_path))
                argv = [plan["vllm_python"], "-B", "-m", "scripts.career_vllm_service",
                        "run-vllm"]
                with (output / "vllm.log").open("x") as log:
                    child = subprocess.Popen(argv, cwd=ROOT, env=environment, stdout=log,
                                             stderr=subprocess.STDOUT, start_new_session=True)
                    state.update(status="loading", gpu=gpu, runtime_process=process_identity(child.pid))
                    atomic_json(output / "status.json", state)
                    deadline = started + plan["job_wall_seconds"]
                    ready = False
                    while child.poll() is None:
                        receipts = worker_receipts(output, plan_sha)
                        loaded = (len(receipts) == 1 and receipts[0].get("model_loaded") is True
                                  and receipts[0].get("kv_cache_initialized") is True
                                  and receipts[0].get("warmup_completed") is True)
                        adapter_loaded = ("adapter" not in plan
                                          or (loaded and receipts[0].get("adapter_loaded") is True))
                        if not ready and loaded and adapter_loaded and runtime_ready(plan["port"]):
                            backend = {
                                "model_id": plan["model_id"], "model_repo": assets["model"]["repo"],
                                "revision": assets["model"]["revision"], "assets_sha256": plan["assets_sha256"],
                                "plan_sha256": plan_sha, "gpu_uuid": gpu["gpu_uuid"],
                                "gpu_policy_sha256": plan["policy_sha256"], "recipe": RECIPE,
                                "runtime_receipt_sha256": plan["runtime"]["receipt_sha256"],
                                "runtime_environment": plan.get("runtime_environment"),
                                "releases": RELEASES, "source_sha256": plan["source_sha256"],
                                "source_fingerprint_sha256": fingerprint(plan["source_sha256"]),
                                "worker_receipt_sha256": fingerprint(receipts[0]),
                                "upstream_url": f"http://127.0.0.1:{plan['port']}",
                                "gateway_url": f"http://127.0.0.1:{plan['gateway_port']}/v1",
                                "cost_ledger": {
                                    "token_totals": "upstream-requests.jsonl",
                                    "gateway_requests": "gateway-requests.json",
                                    "join": {"gateway": "upstream_request_id", "upstream": "response_id"},
                                    "gateway_usage_is_subset": True,
                                },
                                "worker": receipts[0],
                            }
                            if "adapter" in plan:
                                backend["adapter"] = plan["adapter"]
                            gateway = VLLMGateway(
                                model_id=plan["model_id"], backend=backend, plan_sha256=plan_sha,
                                source_sha256=backend["source_fingerprint_sha256"],
                                worker_receipt_sha256=backend["worker_receipt_sha256"],
                                upstream_endpoint=f"{backend['upstream_url']}/v1",
                                **plan["recipe"]["gateway"],
                            )
                            gateway_closed = False
                            backend = gateway.backend
                            atomic_json(output / "backend.json", backend)
                            server = create_server(gateway, port=plan["gateway_port"])
                            owner = threading.Thread(
                                target=server.serve_forever, kwargs={"poll_interval": 0.1},
                                name="career-vllm-gateway",
                            )
                            owner.start()
                            health = gateway.health()
                            atomic_json(output / "gateway-health.json", health)
                            if not health["ready"]:
                                raise RuntimeError("loaded native runtime became unavailable to the gateway")
                            ready = True
                            state.update(
                                status="ready", loading_seconds=time.monotonic() - started,
                                model_id=plan["model_id"], gateway_url=backend["gateway_url"],
                                upstream_url=backend["upstream_url"],
                                backend_sha256=file_sha256(output / "backend.json"),
                            )
                            atomic_json(output / "status.json", state)
                        if time.monotonic() >= deadline:
                            raise TimeoutError("registered vLLM job wall budget expired")
                        time.sleep(1)
                    if not ready or child.returncode != 0:
                        raise RuntimeError(f"vLLM runtime exited with code {child.returncode}")
                    state["status"] = "service_closed"
            finally:
                try:
                    if gateway is not None:
                        state["gateway_cleanup"] = stop_gateway(
                            gateway, server, owner, output, plan_sha,
                        )
                        gateway_closed = True
                finally:
                    if child is not None:
                        cleanup = stop_runtime(child)
                        state["cleanup"] = cleanup
                        atomic_json(output / "status.json", state)
                        receipts = worker_receipts(output, plan_sha)
                        owned = {int(pid) for pid in cleanup["processes"]}
                        owned.update(receipt["process"]["pid"] for receipt in receipts)
                        remaining_cuda = [
                            int(row.split(",")[1]) for row in query_smi("gpu_uuid,pid").splitlines()
                            if row.strip() and row.split(",")[0].strip() == gpu["gpu_uuid"]
                            and int(row.split(",")[1]) in owned
                        ]
                        cleanup.update(
                            remaining_cuda_pids=remaining_cuda, worker_receipts=receipts,
                            worker_shutdown_verified=(
                                len(receipts) == 1 and receipts[0].get("shutdown_completed") is True
                            ),
                        )
                        state.update(
                            cleanup=cleanup,
                            cleanup_verified=(
                                gateway_closed and cleanup["processes_reaped"] and not remaining_cuda
                            ),
                        )
                        if not cleanup["processes_reaped"] or remaining_cuda:
                            raise RuntimeError("owned vLLM processes or CUDA contexts remain")
    except BaseException as exc:
        state.update(status="interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed",
                     error_type=type(exc).__name__, error=str(exc)[:2048])
        raise
    finally:
        state.update(observed_process_seconds=time.monotonic() - started,
                     finished_utc=datetime.now(UTC).isoformat())
        atomic_json(output / "status.json", state)


def run_vllm():
    from scripts.career_vllm_worker import read_ownership, set_parent_death_signal

    set_parent_death_signal()
    ownership, plan, _ = read_ownership()
    if sys.executable != plan["vllm_python"] or inspect_runtime(plan["vllm_python"]) != plan["runtime"]:
        raise ValueError("actual runtime child identity differs")
    atomic_json(Path(ownership["output_directory"]) / "frontend.json", {
        "process": ownership["child_process"], "plan_sha256": ownership["plan_sha256"],
        "vllm_argv": plan["vllm_argv"],
    })
    from vllm.entrypoints.cli.main import main as vllm_main

    sys.argv = ["vllm", *plan["vllm_argv"]]
    vllm_main()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    registration = commands.add_parser("prepare")
    registration.add_argument("--assets", type=Path, required=True)
    registration.add_argument("--policy", type=Path, required=True)
    registration.add_argument("--run-id", required=True)
    registration.add_argument("--output", type=Path, required=True)
    registration.add_argument("--vllm-python", type=Path, required=True)
    registration.add_argument("--port", type=int, default=19003)
    registration.add_argument("--gateway-port", type=int, default=19001)
    registration.add_argument("--runtime-environment", type=Path)
    registration.add_argument("--max-runtime-seconds", type=int, default=3600)
    registration.add_argument("--adapter-checkpoint", type=Path)
    registration.add_argument("--adapter-checkpoint-sha256")
    for name in ("enqueue", "wait", "execute"):
        command = commands.add_parser(name)
        command.add_argument("--plan", type=Path, required=True)
        command.add_argument("--plan-sha256", required=True)
    commands.add_parser("inspect-runtime")
    commands.add_parser("run-vllm")
    args = parser.parse_args(argv)
    if args.command == "prepare":
        prepare(args)
    elif args.command == "enqueue":
        enqueue(args.plan, args.plan_sha256)
    elif args.command == "wait":
        return wait_for_job(args.plan, args.plan_sha256)
    elif args.command == "execute":
        execute(args.plan, args.plan_sha256)
    elif args.command == "inspect-runtime":
        print(json.dumps(runtime_snapshot()))
    else:
        run_vllm()
    return 0


if __name__ == "__main__":
    def interrupted(signum, frame):
        # Let the first interruption finish owned cleanup before another signal arrives.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    sys.exit(main())
