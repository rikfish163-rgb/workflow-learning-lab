"""Registered single-device 9B loading and inference pilot through the idle queue."""

import argparse
import gc
import importlib.metadata
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from scripts.inspect_training_assets import file_identity, file_sha256
from scripts.serve_qwen38 import RECIPE, ChatEngine, ModelExecutionError
from wll.protocol import fingerprint
from wll.storage import atomic_json

ROOT = Path(__file__).resolve().parents[1]
PROJECT_GPU_LOCK = Path("/home/hts/workflow-learning-lab/artifacts/gpu9.lock")
SOURCE_FILES = (
    "scripts/career_9b_pilot.py", "scripts/inspect_training_assets.py",
    "scripts/nf4_loader.py", "scripts/serve_qwen38.py",
    "scripts/serve_transformers_presence.py", "scripts/generated_presence.py",
    "scripts/probe_allocator.py", "scripts/probe_chunked_prefill.py",
    "scripts/probe_qwen38.py", "scripts/text_chunked_prefill.py", "scripts/gpu_idle_watch.py",
    "wll/gpu_policy.py", "wll/gpu_idle.py", "wll/storage.py",
)
MODEL_ID = "qwen35-9b-career-baseline-001"
ADAPTER_MODEL_PREFIX = "qwen35-9b-career-sft"
STREAM_SOURCE_FILE = "scripts/career_streaming_service.py"
STREAM_SOURCE_FILES = (STREAM_SOURCE_FILE, "wll/inference_request.py", "wll/protocol.py")
DEFAULT_JOB_WALL_SECONDS = 3600
MAX_STREAM_JOB_WALL_SECONDS = 7200


class PilotChatEngine(ChatEngine):
    def complete(self, body):
        try:
            return super().complete(body)
        except ModelExecutionError as exc:
            cause = exc.__cause__ or exc
            self.last_failure = {
                "error_type": type(cause).__name__,
                "detail": str(cause)[:4096],
            }
            self.event("model_error_detail", **self.last_failure)
            raise

    def close(self):
        # The JSON handler finishes its synchronous generation before releasing
        # this lock. Model disposal follows the last admitted generation.
        with self.lock:
            self.model = self.tokenizer = None


def _load_training_plan(path, expected_sha, *, source_root):
    """Reuse the frozen loader at its recorded source root before GPU admission."""
    from scripts import career_9b_sft as sft

    sft.require("torch" not in sys.modules, "plan validation must precede optional GPU imports")
    sft.require(sft._sha(expected_sha) and sft._stable_sha(path) == expected_sha,
                "training registration changed")
    plan = sft._read_json(path)
    root = Path(source_root)
    sft.require(root.is_absolute() and root.is_dir()
                and plan.get("source_root") == str(root)
                and set(plan["source_sha256"]) == set(sft.SOURCE_FILES),
                "recorded training source root or inventory differs")
    for name, digest in plan["source_sha256"].items():
        sft.require(sft._stable_sha(root / name) == digest, "registered training source changed")
    if root == sft.ROOT:
        training, assets, _ = sft.load_plan(path, expected_sha)
        return training, assets

    # Import the verified frozen module from its own snapshot. Its ROOT and
    # policy checks then use the original paths recorded in the immutable plan.
    code = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "from scripts import career_9b_sft as sft\n"
        "if sft.ROOT != Path(sys.argv[3]):\n"
        "    raise ValueError('training loader source root differs')\n"
        "plan, _, _ = sft.load_plan(sys.argv[1], sys.argv[2])\n"
        "if {'torch', 'transformers', 'peft', 'bitsandbytes'} & sys.modules.keys():\n"
        "    raise ValueError('training validation imported optional GPU packages')\n"
        "print(json.dumps({'plan_sha256': sys.argv[2], 'source_root': plan['source_root']}))\n"
    )
    environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", WLL_GPU9_SHARED="0",
                       PYTHONPATH=str(root), PYTHONDONTWRITEBYTECODE="1")
    try:
        result = subprocess.run(
            [sys.executable, "-B", "-c", code, str(Path(path).resolve()), expected_sha, str(root)],
            cwd=root, env=environment, capture_output=True, text=True, check=True, timeout=60,
        )
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise ValueError("recorded training snapshot validation failed") from exc
    sft.require(json.loads(result.stdout) == {"plan_sha256": expected_sha, "source_root": str(root)}
                and sft._stable_sha(path) == expected_sha,
                "training snapshot validation response or registration differs")
    return plan, sft._assets(plan["assets_path"])


def _verified_adapter(checkpoint_path, checkpoint_sha, assets_sha, policy_sha, *,
                      independent_policy=False):
    """Bind a completed registered SFT run using CPU-only receipt validation."""
    from scripts import career_9b_sft as sft

    sft.require(sft._sha(checkpoint_sha) and sft._stable_sha(checkpoint_path) == checkpoint_sha,
                "adapter checkpoint registration changed")
    checkpoint = Path(checkpoint_path).resolve(strict=True)
    sft.require(checkpoint.name == "registration.json"
                and checkpoint.parent.parent.name == "checkpoints",
                "registered SFT checkpoint receipt required")
    output = checkpoint.parent.parent.parent
    status_path = output / "status.json"
    sft.require(status_path.is_file(), "completed SFT status required")
    status_sha = sft._stable_sha(status_path)
    status = sft._read_json(status_path)
    sft.require(status.get("status") == "complete"
                and type(status.get("finished_utc")) is str
                and sft._identifier(status.get("attempt_id")),
                "completed SFT training and fresh reload required")
    training_path, training_sha = status["plan_path"], status["plan_sha256"]
    registration = sft._read_json(checkpoint)
    sft.require(registration.get("schema_version") == sft.CHECKPOINT_SCHEMA
                and registration["bindings"]["plan_sha256"] == training_sha,
                "adapter checkpoint training-plan binding differs")
    recorded = sft._read_json(training_path)
    training, assets = _load_training_plan(
        training_path, training_sha, source_root=recorded["source_root"],
    )
    sft.require(Path(training["output_directory"]).resolve() == output
                and training["project_gpu_lock"] == str(PROJECT_GPU_LOCK)
                and training["assets_sha256"] == assets_sha
                and (independent_policy or training["policy_sha256"] == policy_sha),
                "adapter training model/assets/source or admission identity differs")
    pointer = {"registration_path": str(checkpoint), "registration_sha256": checkpoint_sha,
               "plan_sha256": training_sha}
    receipt = sft.load_checkpoint(checkpoint, checkpoint_sha, training, training_sha)
    cursor = sft.cursor_for(training, training["recipe"]["updates"])
    sft.require(receipt["cursor"] == cursor and status.get("cursor") == cursor
                and status.get("final_checkpoint") == pointer,
                "adapter requires the final completed checkpoint")
    attempt = output / "attempts" / status["attempt_id"]
    evidence_paths = {
        "status": status_path,
        "attempt_status": attempt / "status.json",
        "run": output / "run.json",
        "latest_checkpoint": output / "latest-checkpoint.json",
        "reload_validation": attempt / "reload-validation.json",
    }
    evidence_files, documents = {}, {}
    for name, path in evidence_paths.items():
        sft.require(path.is_file(), f"completed SFT {name} receipt required")
        digest = status_sha if name == "status" else sft._stable_sha(path)
        evidence_files[name] = {"path": str(path), "sha256": digest}
        documents[name] = status if name == "status" else sft._read_json(path)
    sft.require(documents["attempt_status"] == status
                and documents["run"] == sft.checkpoint_bindings(training, training_sha)
                and documents["latest_checkpoint"] == pointer,
                "adapter completion ownership or latest checkpoint differs")
    reload = documents["reload_validation"]
    calibration = training["recipe"]["calibration"]
    sft.require(reload == status.get("reload_validation")
                and reload.get("passed") is True
                and reload.get("fresh_base_reload") is True
                and reload.get("adapter_tensors_equal") is True
                and reload.get("method") == calibration["method"]
                and reload.get("workflow_improvement_evaluated") is False,
                "completed fresh-NF4 adapter reload evidence required")
    for name in ("after_repeat", "after_reload"):
        comparisons = reload.get(name, [])
        sft.require(type(comparisons) is list
                    and [row["row_index"] for row in comparisons] == training["calibration_rows"]
                    and all(row.get("loss_close") is True
                            and row.get("predictions_equal") is True for row in comparisons),
                    "deterministic adapter reload calibration differs")
    reloaded = reload.get("reloaded_calibration", [])
    sft.compare_calibration(reloaded, reloaded, calibration, require_reload_match=True)
    sft.require([row["row_index"] for row in reloaded] == training["calibration_rows"]
                and all(row["input_tokens"] == training["encoded_lengths"][row["row_index"]]["input_tokens"]
                        and row["supervised_tokens"]
                        == training["encoded_lengths"][row["row_index"]]["supervised_tokens"]
                        for row in reloaded),
                "adapter reload training sample differs")
    quantization = reload.get("quantization", {})
    config = quantization.get("quantization_config", {})
    sft.require(type(quantization.get("linear4bit_layers")) is int
                and quantization["linear4bit_layers"] > 0
                and quantization.get("parameter_devices") == ["cuda:0"]
                and config.get("load_in_4bit") is True
                and config.get("bnb_4bit_quant_type") == "nf4"
                and config.get("bnb_4bit_use_double_quant") is True
                and str(config.get("bnb_4bit_compute_dtype")).removeprefix("torch.") == "bfloat16",
                "fresh reload NF4/BF16 placement evidence differs")
    evidence, signal = receipt["evidence"], reload.get("trained_lora", {})
    tensors = evidence.get("tensor_sha256", {})
    sft.require(bool(tensors) and all(sft._sha(digest) for digest in tensors.values())
                and evidence.get("state_sha256") == fingerprint(tensors)
                and evidence.get("tensor_count") == len(tensors)
                and signal.get("trained_adapter_sha256") == evidence["state_sha256"]
                and sft._sha(signal.get("initial_adapter_sha256"))
                and signal["initial_adapter_sha256"] != evidence["state_sha256"]
                and type(signal.get("changed_tensor_count")) is int
                and 0 < signal["changed_tensor_count"] <= len(tensors)
                and signal.get("changed_attention_families") == ["linear_attn", "self_attn"]
                and signal.get("nonzero_b_tensors") == evidence.get("nonzero_b_tensors")
                and all(evidence["nonzero_b_tensors"].get(name, 0) > 0
                        for name in ("linear_attn", "self_attn")),
                "registered trained adapter tensor identity differs")
    adapter_directory = checkpoint.parent / "payload/adapter"
    adapter_config = sft._read_json(adapter_directory / "adapter_config.json")
    recipe = training["recipe"]
    sft.require(adapter_config.get("base_model_name_or_path") == assets["model"]["model_directory"]
                and adapter_config.get("peft_type") == "LORA"
                and adapter_config.get("task_type") == "CAUSAL_LM"
                and adapter_config.get("r") == recipe["rank"]
                and adapter_config.get("lora_alpha") == recipe["alpha"]
                and adapter_config.get("lora_dropout") == recipe["dropout"]
                and adapter_config.get("bias") == "none"
                and adapter_config.get("inference_mode") is True,
                "registered adapter model or LoRA recipe differs")
    adapter_files = {
        name.removeprefix("payload/adapter/"): metadata
        for name, metadata in receipt["files"].items() if name.startswith("payload/adapter/")
    }
    for metadata in evidence_files.values():
        sft.require(sft._stable_sha(metadata["path"]) == metadata["sha256"],
                    "adapter completion receipt changed during inspection")
    sft.require(sft._stable_sha(training_path) == training_sha
                and sft._stable_sha(checkpoint) == checkpoint_sha
                and sft._stable_sha(training["policy_path"]) == training["policy_sha256"],
                "adapter registration changed during inspection")
    adapter = {
        "checkpoint_path": str(checkpoint), "checkpoint_sha256": checkpoint_sha,
        "training_plan_path": str(Path(training_path).resolve()),
        "training_plan_sha256": training_sha,
        "training_source_sha256": training["source_sha256"],
        "adapter_directory": str(adapter_directory), "adapter_files": adapter_files,
        "adapter_sha256": fingerprint(adapter_files),
        "adapter_state_sha256": evidence["state_sha256"],
        "evidence_files": evidence_files,
    }
    if independent_policy:
        adapter.update(training_policy_path=training["policy_path"],
                       training_policy_sha256=training["policy_sha256"])
    return adapter


def _service_policy(path):
    policy = json.loads(Path(path).read_text())
    if (Path(path).resolve() != ROOT / "config/gpu-policy.json"
            or len(policy["allowed_gpus"]) != 1 or policy["hostname"] != "amax"
            or policy["idle_seconds"] != 180 or policy["poll_seconds"] != 15
            or policy["allowed_gpus"].get(str(policy["gpu_index"])) != policy["gpu_uuid"]):
        raise ValueError("new frozen single-device idle policy required")
    return policy


def load_plan(path, expected_sha):
    path = Path(path)
    if file_sha256(path) != expected_sha:
        raise ValueError("pilot registration changed")
    plan = json.loads(path.read_text())
    adapter = plan.get("adapter")
    if adapter is not None and type(adapter) is not dict:
        raise ValueError("invalid pilot adapter registration")
    model_id = MODEL_ID if adapter is None else f"{ADAPTER_MODEL_PREFIX}-{adapter['checkpoint_sha256']}"
    if (plan.get("schema_version") != 1 or plan.get("source_root") != str(ROOT)
            or plan.get("model_id") != model_id or plan.get("mode") not in {"probe", "serve"}
            or plan.get("project_gpu_lock") != str(PROJECT_GPU_LOCK)
            or plan["budget"]["allocator_limit_mib"] != 20480):
        raise ValueError("invalid pilot registration")
    sources = set(SOURCE_FILES)
    streaming = plan["recipe"].get("streaming")
    runtime = plan["budget"]["max_runtime_seconds"]
    job_wall = plan.get("job_wall_seconds", DEFAULT_JOB_WALL_SECONDS)
    if (type(runtime) is not int or type(job_wall) is not int
            or runtime != job_wall
            or not 1 <= job_wall <= MAX_STREAM_JOB_WALL_SECONDS
            or ("streaming" not in plan["recipe"]
                and job_wall != DEFAULT_JOB_WALL_SECONDS)):
        raise ValueError("pilot job runtime differs")
    if "streaming" in plan["recipe"]:
        from scripts.career_streaming_service import STREAM_RECIPE

        if (streaming != STREAM_RECIPE
                or plan["recipe"]["generation_max_time_seconds"]
                != STREAM_RECIPE["generation_max_time_seconds"]):
            raise ValueError("pilot streaming recipe differs")
        sources.update(STREAM_SOURCE_FILES)
    if "inference_queue" in plan["recipe"]:
        from scripts.career_streaming_service import inference_queue_recipe

        queue = plan["recipe"]["inference_queue"]
        if ("streaming" not in plan["recipe"] or not isinstance(queue, dict)
                or type(queue.get("max_active_generations")) is not int
                or queue != inference_queue_recipe(queue.get("capacity"))):
            raise ValueError("pilot inference queue recipe differs")
    if adapter is not None:
        from scripts import career_9b_sft as sft

        sources.update(sft.SOURCE_FILES)
    if set(plan["source_sha256"]) != sources:
        raise ValueError("pilot source inventory differs")
    for name, digest in plan["source_sha256"].items():
        if file_sha256(ROOT / name) != digest:
            raise ValueError("pilot source changed")
    if file_sha256(plan["assets_path"]) != plan["assets_sha256"]:
        raise ValueError("pilot asset receipt changed")
    if file_sha256(plan["policy_path"]) != plan["policy_sha256"]:
        raise ValueError("pilot GPU policy changed")
    _service_policy(plan["policy_path"])
    assets = json.loads(Path(plan["assets_path"]).read_text())
    if "environment" not in assets or assets["environment"]["cuda_initialized"] is not False:
        raise ValueError("CPU package and tokenizer preflight required")
    directory = Path(assets["model"]["model_directory"])
    for name, metadata in assets["model"]["files"].items():
        actual = file_identity(directory / name)
        if actual != {key: metadata[key] for key in actual}:
            raise ValueError("model cache changed after complete CPU verification")
    if adapter is not None:
        actual = _verified_adapter(adapter["checkpoint_path"], adapter["checkpoint_sha256"],
                                   plan["assets_sha256"], plan["policy_sha256"],
                                   independent_policy="training_policy_sha256" in adapter)
        if actual != adapter:
            raise ValueError("pilot adapter registration changed")
    return plan, assets


def prepare(args):
    if (not args.run_id or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-"
                               for c in args.run_id)
            or args.mode not in {"probe", "serve"} or not 1024 <= args.port <= 65535):
        raise ValueError("invalid pilot settings")
    streaming = getattr(args, "stream", False)
    if type(streaming) is not bool:
        raise ValueError("invalid pilot streaming setting")
    queue_capacity = getattr(args, "inference_queue_capacity", 0)
    if (type(queue_capacity) is not int or not 0 <= queue_capacity <= 4
            or (queue_capacity and not streaming)):
        raise ValueError("invalid pilot inference queue capacity")
    runtime = getattr(args, "max_runtime_seconds", DEFAULT_JOB_WALL_SECONDS)
    if (type(runtime) is not int or not 1 <= runtime <= MAX_STREAM_JOB_WALL_SECONDS
            or (not streaming and runtime != DEFAULT_JOB_WALL_SECONDS)):
        raise ValueError("invalid pilot job runtime")
    checkpoint = getattr(args, "adapter_checkpoint", None)
    checkpoint_sha = getattr(args, "adapter_checkpoint_sha256", None)
    if (checkpoint is None) != (checkpoint_sha is None):
        raise ValueError("adapter checkpoint registration and SHA required together")
    assets = json.loads(args.assets.read_text())
    if (assets["model"]["repo"] != "Qwen/Qwen3.5-9B"
            or "environment" not in assets or assets["environment"]["cuda_initialized"]):
        raise ValueError("verified 9B cache and CPU training environment required")
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    _service_policy(args.policy)
    plan = {
        "schema_version": 1, "run_id": args.run_id, "mode": args.mode,
        "source_root": str(ROOT), "model_id": MODEL_ID, "port": args.port,
        "python": sys.executable, "assets_path": str(args.assets.resolve()),
        "assets_sha256": file_sha256(args.assets),
        "policy_path": str(args.policy.resolve()), "policy_sha256": file_sha256(args.policy),
        "project_gpu_lock": str(PROJECT_GPU_LOCK),
        "output_directory": str(output.parent / args.run_id),
        "source_sha256": {name: file_sha256(ROOT / name) for name in SOURCE_FILES},
        "budget": {"max_runtime_seconds": runtime, "allocator_limit_mib": 20480,
                   "max_context": 16384, "max_output_tokens": 1024},
        "recipe": {**RECIPE, "quantization": "NF4_double", "compute_dtype": "bfloat16",
                   "text_prefill_adapter": "last_axis_qwen35_v1",
                   "cpu_threads": 2,
                   "generation_max_time_seconds": 75, "temperature": 0.0, "seed": 17},
        "registered_utc": datetime.now(UTC).isoformat(),
        "evidence_scope": "real_model_loading_and_generation_probe",
    }
    if streaming:
        from scripts.career_streaming_service import STREAM_RECIPE, inference_queue_recipe

        plan["job_wall_seconds"] = runtime
        plan["recipe"]["streaming"] = dict(STREAM_RECIPE)
        if queue_capacity:
            plan["recipe"]["inference_queue"] = inference_queue_recipe(queue_capacity)
        plan["source_sha256"].update({
            name: file_sha256(ROOT / name) for name in STREAM_SOURCE_FILES
        })
    if checkpoint is not None:
        from scripts import career_9b_sft as sft

        plan["source_sha256"].update({
            name: file_sha256(ROOT / name) for name in sft.SOURCE_FILES
        })
        plan["adapter"] = _verified_adapter(checkpoint, checkpoint_sha,
                                            plan["assets_sha256"], plan["policy_sha256"],
                                            independent_policy=True)
        plan["model_id"] = f"{ADAPTER_MODEL_PREFIX}-{checkpoint_sha}"
    with output.open("x") as stream:
        json.dump(plan, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    print(json.dumps({"plan": str(output), "plan_sha256": file_sha256(output)}))


def enqueue(plan_path, plan_sha):
    plan, _ = load_plan(plan_path, plan_sha)
    directory = ROOT / "artifacts"
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    queue = directory / "gpu-idle-queue.json"
    job = {
        "id": plan["run_id"], "max_runtime_seconds": plan["budget"]["max_runtime_seconds"],
        "argv": [plan["python"], "-B", "-m", "scripts.career_9b_pilot", "execute",
                 "--plan", str(Path(plan_path).resolve()), "--plan-sha256", plan_sha],
    }
    heartbeat = directory / f"gpu-idle-heartbeat-{plan['run_id']}"
    if (queue.exists() or (directory / f"gpu-idle-job-{plan['run_id']}.json").exists()
            or (directory / f"gpu-idle-ticket-{plan['run_id']}.consumed.json").exists()):
        raise FileExistsError("pilot queue or attempt already exists")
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
    try:
        while time.monotonic() - started < plan["budget"]["max_runtime_seconds"] + 1800:
            heartbeat.touch()
            if result.exists():
                state = json.loads(result.read_text())
                if state["status"] == "finished":
                    print(json.dumps(state))
                    if type(state.get("exit_code")) is not int:
                        raise RuntimeError("pilot worker completion is unknown")
                    return state["exit_code"]
            time.sleep(15)
        raise TimeoutError("pilot queue wait exceeded its registered budget")
    finally:
        heartbeat.unlink(missing_ok=True)


@contextmanager
def loaded_engine(plan, assets, output, state, gpu):
    import torch
    from transformers import AutoTokenizer

    from scripts.nf4_loader import inspect_nf4, load_nf4
    from scripts.probe_allocator import memory
    from scripts.text_chunked_prefill import install_text_chunked_prefill
    from wll.gpu_policy import verify_cuda

    model = engine = base = None
    try:
        verify_cuda(torch)
        torch.set_num_threads(plan["recipe"]["cpu_threads"])
        load_started = time.monotonic()
        directory = assets["model"]["model_directory"]
        tokenizer = AutoTokenizer.from_pretrained(
            directory, local_files_only=True, trust_remote_code=False)
        base = load_nf4(directory, "cuda:0")
        install_text_chunked_prefill(base)
        model = base
        adapter = plan.get("adapter")
        adapter_stats = None
        if adapter is not None:
            from peft import PeftModel

            from scripts import career_9b_sft as sft

            model = PeftModel.from_pretrained(
                base, Path(adapter["adapter_directory"]), adapter_name="default",
                is_trainable=False, autocast_adapter_dtype=True, local_files_only=True,
            ).eval()
            adapter_stats = sft._adapter_stats(torch, model)
            if (any(parameter.requires_grad for parameter in model.parameters())
                    or adapter_stats["state_sha256"] != adapter["adapter_state_sha256"]):
                raise ValueError("loaded adapter tensor identity differs")
            adapter_directory = Path(adapter["adapter_directory"])
            actual_files = {str(path.relative_to(adapter_directory))
                            for path in adapter_directory.rglob("*") if path.is_file()}
            if (adapter_directory.is_symlink()
                    or any(path.is_symlink() for path in adapter_directory.rglob("*"))
                    or actual_files != set(adapter["adapter_files"])):
                raise ValueError("loaded adapter file inventory differs")
            for name, metadata in adapter["adapter_files"].items():
                if sft._stable_sha(adapter_directory / name) != metadata["sha256"]:
                    raise ValueError("loaded adapter payload changed")
            if (sft._stable_sha(adapter["checkpoint_path"]) != adapter["checkpoint_sha256"]
                    or sft._stable_sha(adapter["training_plan_path"]) != adapter["training_plan_sha256"]):
                raise ValueError("loaded adapter registration changed")
            for metadata in adapter["evidence_files"].values():
                if sft._stable_sha(metadata["path"]) != metadata["sha256"]:
                    raise ValueError("loaded adapter completion receipt changed")
            recorded_training = sft._read_json(adapter["training_plan_path"])
            if (sft._stable_sha(recorded_training["policy_path"])
                    != recorded_training["policy_sha256"]):
                raise ValueError("loaded adapter training GPU policy changed")
        model.generation_config.max_time = plan["recipe"]["generation_max_time_seconds"]
        quantization = inspect_nf4(model, "cuda:0")
        backend = {
            "model_repo": assets["model"]["repo"], "revision": assets["model"]["revision"],
            "assets_sha256": plan["assets_sha256"], "packages": {
                name: metadata["version"]
                for name, metadata in assets["environment"]["packages"].items()
            }, "recipe": plan["recipe"], "quantization": {
                key: value for key, value in quantization.items()
                if key != "quantized_module_names"
            }, "gpu_uuid": gpu["gpu_uuid"], "plan_sha256": state["plan_sha256"],
        }
        if adapter is not None:
            backend.update(model_id=plan["model_id"], base_model_id=MODEL_ID,
                           model_kind="sft_adapter", adapter={
                               "adapter_sha256": adapter["adapter_sha256"],
                               "adapter_state_sha256": adapter_stats["state_sha256"],
                               "checkpoint_sha256": adapter["checkpoint_sha256"],
                               "training_plan_sha256": adapter["training_plan_sha256"],
                               "training_source_sha256": fingerprint(adapter["training_source_sha256"]),
                               "reload_validation_sha256":
                               adapter["evidence_files"]["reload_validation"]["sha256"],
                           })
            if "training_policy_sha256" in adapter:
                backend["gpu_policy_sha256"] = plan["policy_sha256"]
                backend["adapter"]["training_policy_sha256"] = adapter["training_policy_sha256"]
        if "streaming" in plan["recipe"]:
            from scripts.career_streaming_service import StreamingChatEngine

            backend.update(model_id=plan["model_id"],
                           server_sha256=plan["source_sha256"][STREAM_SOURCE_FILE],
                           source_sha256=plan["source_sha256"],
                           streaming=plan["recipe"]["streaming"],
                           gpu_policy_sha256=plan["policy_sha256"])
            if "job_wall_seconds" in plan:
                backend["job_wall_seconds"] = plan["job_wall_seconds"]
            queue = plan["recipe"].get("inference_queue")
            if queue is not None:
                backend["inference_queue"] = queue
            engine = StreamingChatEngine(
                model, tokenizer, plan["model_id"], backend,
                queue_capacity=queue["capacity"] if queue is not None else 0,
            )
        else:
            engine = PilotChatEngine(model, tokenizer, plan["model_id"], backend)
        atomic_json(output / "backend.json", backend)
        state.update(status="ready", loading_seconds=time.monotonic() - load_started,
                     loaded_memory=memory(torch), quantized_layers=quantization["linear4bit_layers"])
        atomic_json(output / "status.json", state)
        yield engine
    finally:
        if engine is not None:
            engine.close()
            if "streaming" in plan["recipe"]:
                state["service_accounting"] = engine.accounting()
        # Failed loader/forward frames can retain CUDA tensors through both
        # explicit causes and implicit exception contexts after generation ends.
        pending = [sys.exception()] if sys.exception() is not None else []
        cleared = set()
        while pending:
            error = pending.pop()
            if id(error) in cleared:
                continue
            cleared.add(id(error))
            traceback.clear_frames(error.__traceback__)
            pending.extend(item for item in (error.__cause__, error.__context__) if item is not None)
        engine = model = base = None
        gc.collect()
        torch.cuda.empty_cache()
        state["cleanup_verified"] = True


def execute(plan_path, plan_sha):
    plan, assets = load_plan(plan_path, plan_sha)
    if sys.executable != plan["python"]:
        raise ValueError("pilot interpreter differs")
    for name, metadata in assets["environment"]["packages"].items():
        if importlib.metadata.version(name) != metadata["version"]:
            raise ValueError("pilot software differs from CPU preflight")
    output = Path(plan["output_directory"])
    output.mkdir(mode=0o700)
    state = {"run_id": plan["run_id"], "plan_sha256": plan_sha, "plan_path": str(plan_path),
             "status": "admitting",
             "evidence_scope": plan["evidence_scope"], "task_results_measured": False,
             "cleanup_verified": False}
    atomic_json(output / "status.json", state)
    from scripts.probe_allocator import configure_allocator, memory
    from wll.gpu_policy import acquire_gpu

    configure_allocator("expandable")
    started = time.monotonic()
    try:
        with acquire_gpu(policy_path=plan["policy_path"], lock_path=PROJECT_GPU_LOCK) as gpu:
            if gpu["policy_sha256"] != plan["policy_sha256"]:
                raise ValueError("admitted pilot GPU policy differs")
            state.update(status="loading", gpu=gpu, gpu_started_utc=datetime.now(UTC).isoformat())
            atomic_json(output / "status.json", state)
            with loaded_engine(plan, assets, output, state, gpu) as engine:
                server = None
                try:
                    if plan["mode"] == "probe":
                        response = engine.complete({
                            "model": plan["model_id"], "messages": [
                                {"role": "system", "content":
                                 "Return only one JSON object with keys name and arguments."},
                                {"role": "user", "content":
                                 "Call the tool named tools.list with empty arguments."},
                            ], "max_tokens": 128, "temperature": 0.0, "seed": 17,
                        })
                        atomic_json(output / "probe-response.json", response)
                        try:
                            action = json.loads(response["choices"][0]["message"]["content"])
                            json_shape = isinstance(action, dict) and set(action) == {"name", "arguments"}
                        except ValueError:
                            json_shape = False
                        state.update(status="probe_completed", generation_usage=response["usage"],
                                     generation_seconds=response["generation_seconds"],
                                     json_action_shape=json_shape,
                                     peak_memory=memory(sys.modules["torch"]))
                    else:
                        from http.server import ThreadingHTTPServer

                        if "streaming" in plan["recipe"]:
                            from scripts.career_streaming_service import make_handler
                        else:
                            from scripts.serve_qwen38 import make_handler

                        with ThreadingHTTPServer(("127.0.0.1", plan["port"]), make_handler(engine)) as server:
                            try:
                                server.serve_forever()
                            finally:
                                if "streaming" in plan["recipe"]:
                                    engine.close()
                        if engine.failed:
                            state["model_failure"] = getattr(engine, "last_failure", None)
                            raise RuntimeError("model service stopped after execution failure")
                        state["status"] = "service_closed"
                finally:
                    server = engine = None
    except BaseException as exc:
        state.update(status="interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed",
                     error_type=type(exc).__name__)
        raise
    finally:
        state.update(observed_process_seconds=time.monotonic() - started,
                     finished_utc=datetime.now(UTC).isoformat())
        atomic_json(output / "status.json", state)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    registration = commands.add_parser("prepare")
    registration.add_argument("--assets", type=Path, required=True)
    registration.add_argument("--policy", type=Path, required=True)
    registration.add_argument("--run-id", required=True)
    registration.add_argument("--mode", choices=("probe", "serve"), required=True)
    registration.add_argument("--port", type=int, default=19001)
    registration.add_argument("--output", type=Path, required=True)
    registration.add_argument("--adapter-checkpoint", type=Path)
    registration.add_argument("--adapter-checkpoint-sha256")
    registration.add_argument("--stream", action="store_true",
                              help="Freeze the optional SSE service and its bounded generation lifecycle")
    registration.add_argument("--max-runtime-seconds", type=int, default=DEFAULT_JOB_WALL_SECONDS,
                              help="Streaming job wall budget in seconds, from 1 through 7200 (default 3600)")
    registration.add_argument(
        "--inference-queue-capacity", type=int, default=0,
        help="Admitted streaming-service requests, including the active request, from 1 through 4 "
             "(default 0 returns busy immediately)",
    )
    for name in ("enqueue", "execute", "wait"):
        command = commands.add_parser(name)
        command.add_argument("--plan", type=Path, required=True)
        command.add_argument("--plan-sha256", required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        prepare(args)
    elif args.command == "enqueue":
        enqueue(args.plan, args.plan_sha256)
    elif args.command == "wait":
        return wait_for_job(args.plan, args.plan_sha256)
    else:
        execute(args.plan, args.plan_sha256)
    return 0


if __name__ == "__main__":
    def interrupted(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    sys.exit(main())
