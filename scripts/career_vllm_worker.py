"""Lazy native vLLM worker with borrowed parent GPU ownership and load receipts."""

import ctypes
import gc
import json
import os
import signal
import struct
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from scripts.inspect_training_assets import file_sha256
from wll.storage import atomic_json

LIMIT_BYTES = 20480 * 1024**2


def process_identity(pid):
    text = Path(f"/proc/{pid}/stat").read_text()
    fields = text.rpartition(")")[2].split()
    return {"pid": pid, "start_ticks": int(fields[19]), "parent_pid": int(fields[1]),
            "process_group": int(fields[2]), "session": int(fields[3]), "state": fields[0]}


def enable_subreaper():
    # The registered parent adopts and reaps runtime descendants if the API
    # process exits before its engine core.
    library = ctypes.CDLL(None, use_errno=True)
    if library.prctl(36, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "cannot enable runtime child subreaping")


def set_parent_death_signal():
    parent = os.getppid()
    library = ctypes.CDLL(None, use_errno=True)
    if library.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "cannot bind runtime lifetime to its parent")
    if os.getppid() != parent:
        raise RuntimeError("runtime parent exited during lifetime binding")


def parent_holds_lock(ownership):
    lock = Path(ownership["project_gpu_lock"]).stat()
    if (lock.st_dev, lock.st_ino) != (ownership["lock_device"], ownership["lock_inode"]):
        return False
    expected = (os.major(lock.st_dev), os.minor(lock.st_dev), lock.st_ino)
    for line in Path("/proc/locks").read_text().splitlines():
        fields = line.split()
        if (len(fields) < 6 or fields[1:4] != ["FLOCK", "ADVISORY", "WRITE"]
                or fields[4] != str(ownership["parent"]["pid"])):
            continue
        major, minor, inode = fields[5].split(":")
        if (int(major, 16), int(minor, 16), int(inode)) == expected:
            return True
    return False


def read_ownership():
    """Validate the admitted CPU parent without attempting a second GPU lock acquisition."""
    from scripts.career_vllm_service import RECIPE, read_plan

    path = Path(os.environ["WLL_CAREER_VLLM_OWNERSHIP"])
    if file_sha256(path) != os.environ["WLL_CAREER_VLLM_OWNERSHIP_SHA256"]:
        raise ValueError("parent GPU ownership receipt changed")
    ownership = json.loads(path.read_text())
    plan, assets = read_plan(ownership["plan_path"], ownership["plan_sha256"])
    parent = process_identity(ownership["parent"]["pid"])
    if (ownership.get("schema_version") != 1
            or parent["start_ticks"] != ownership["parent"]["start_ticks"]
            or ownership["boot_id"] != Path("/proc/sys/kernel/random/boot_id").read_text().strip()
            or ownership["project_gpu_lock"] != plan["project_gpu_lock"]
            or ownership["output_directory"] != plan["output_directory"]
            or ownership["gpu"]["policy_sha256"] != plan["policy_sha256"]
            or os.environ.get("CUDA_VISIBLE_DEVICES") != ownership["gpu"]["gpu_uuid"]
            or os.environ.get("WLL_GPU_ALLOCATOR_LIMIT_MIB") != "20480"
            or os.environ.get("WLL_GPU9_SHARED", "0") != "0"
            or sys.executable != plan["vllm_python"] or not parent_holds_lock(ownership)):
        raise RuntimeError("actual runtime parent GPU ownership differs")
    for key, expected in RECIPE["environment"].items():
        if os.environ.get(key) != expected:
            raise RuntimeError("actual runtime environment differs")
    if plan.get("runtime_environment") is not None:
        launch = plan["runtime_environment"]["configuration"]
        if (any(os.environ.get(key) != value
                for key, value in launch["environment_variables"].items())
                or not os.environ.get("PATH", "").split(os.pathsep)[:len(launch["path_prepend"])]
                == launch["path_prepend"]):
            raise RuntimeError("actual runtime installation environment differs")
    if os.environ.get("PYTORCH_ALLOC_CONF") != "backend:native,expandable_segments:True":
        raise RuntimeError("actual native allocator environment differs")
    if file_sha256(ownership["admission_path"]) != ownership["admission_sha256"]:
        raise ValueError("parent GPU admission evidence changed")
    admission = json.loads(Path(ownership["admission_path"]).read_text())
    if (admission.get("mode") != "continuous_idle_only"
            or admission["pid"] != parent["pid"] or admission["required_idle_seconds"] != 180
            or admission["allocator_limit_mib"] != 20480
            or admission["gpu_uuid"] != ownership["gpu"]["gpu_uuid"]
            or admission["ticket"]["policy_sha256"] != plan["policy_sha256"]):
        raise RuntimeError("parent idle admission identity differs")
    current = process_identity(os.getpid())
    root = current
    while root["parent_pid"] != parent["pid"]:
        if root["parent_pid"] <= 1:
            raise RuntimeError("runtime process is outside the admitted parent")
        root = process_identity(root["parent_pid"])
    if current["process_group"] != root["pid"] or current["session"] != root["pid"]:
        raise RuntimeError("runtime process session differs from the owned child")
    ownership["child_process"] = current
    return ownership, plan, assets


def validate_configuration(config, plan, torch):
    recipe = plan["recipe"]
    model, cache, parallel, scheduler = (
        config.model_config, config.cache_config, config.parallel_config, config.scheduler_config,
    )
    if (model.quantization != "bitsandbytes" or model.dtype != torch.bfloat16
            or not model.enforce_eager or model.enable_sleep_mode
            or model.max_model_len != recipe["max_model_len"]
            or model.logprobs_mode != "raw_logprobs"
            or not model.get_multimodal_config().language_model_only
            or cache.enable_extensible_kv_cache or cache.enable_prefix_caching
            or cache.gpu_memory_utilization != 0.80
            or cache.kv_cache_memory_bytes != recipe["kv_cache_memory_bytes"]
            or parallel.tensor_parallel_size != 1 or parallel.pipeline_parallel_size != 1
            or parallel.data_parallel_size != 1 or parallel.distributed_executor_backend != "uni"
            or scheduler.max_num_seqs != 4 or scheduler.max_num_batched_tokens != 4096
            or not scheduler.enable_chunked_prefill
            or config.attention_config.backend.name != recipe["attention_backend"]
            or config.structured_outputs_config.backend != recipe["structured_outputs_backend"]
            or config.additional_config.get("gdn_prefill_backend") != recipe["gdn_prefill_backend"]):
        raise ValueError("actual native vLLM configuration differs from registration")
    if "adapter" in plan:
        if (config.lora_config is None or config.lora_config.lora_dtype != torch.bfloat16
                or config.lora_config.max_lora_rank != 16 or config.lora_config.max_loras != 1):
            raise ValueError("actual native LoRA configuration differs")
    elif config.lora_config is not None:
        raise ValueError("unregistered native LoRA configuration")


def allocator_proof(torch):
    from scripts.probe_allocator import memory

    total = torch.cuda.mem_get_info(0)[1]
    fraction = torch.cuda.get_per_process_memory_fraction(0)
    stats = memory(torch)
    if (abs(fraction - LIMIT_BYTES / total) > 1e-12
            or stats["reserved_bytes.all.peak"] > LIMIT_BYTES
            or stats["allocated_bytes.all.peak"] > LIMIT_BYTES):
        raise RuntimeError("actual worker allocator exceeds the registered 20 GiB limit")
    return {"allocator_limit_bytes": LIMIT_BYTES, "allocator_fraction": fraction,
            "total_device_bytes": total, "memory": stats,
            "cuda_visible_devices": os.environ["CUDA_VISIBLE_DEVICES"],
            "visible_device_count": torch.cuda.device_count()}


def inspect_loaded_model(model):
    names, states, seen = [], [], set()
    full_attention, flash_versions, gdn_prefill = set(), set(), set()
    vision = getattr(model, "visual", None)
    for name, module in model.named_modules():
        if ".self_attn." in name and hasattr(module, "attn_backend"):
            full_attention.add(module.attn_backend.get_name())
            flash_versions.add(getattr(module.impl, "vllm_flash_attn_version", None))
        if ".linear_attn." in name and hasattr(module, "gdn_prefill_backend"):
            gdn_prefill.add(module.gdn_prefill_backend)
        weight = getattr(module, "weight", None)
        quant_states = getattr(weight, "bnb_quant_state", None)
        if quant_states is None or id(weight) in seen:
            continue
        seen.add(id(weight))
        if "visual" in name or "lm_head" in name or str(weight.device) != "cuda:0":
            raise ValueError("native NF4 protected module or device differs")
        names.append(name)
        states.extend(quant_states.values())
    if (type(model).__name__ != "Qwen3_5ForConditionalGeneration"
            or (vision is not None and type(vision).__name__
                not in {"PPMissingLayer", "StageMissingLayer"}) or not states
            or any(state.quant_type != "nf4" or state.nested for state in states)
            or not any(".self_attn.qkv_proj" in name for name in names)
            or not any(".linear_attn.in_proj_qkvz" in name for name in names)
            or not any(".linear_attn.in_proj_ba" in name for name in names)
            or full_attention != {"FLASH_ATTN"} or flash_versions != {2}
            or gdn_prefill != {"triton"}):
        raise ValueError("actual native Qwen3.5 NF4 load differs")
    return {"model_class": type(model).__name__, "nf4_modules": names,
            "nf4_quant_states": len(states), "nested_quant_states": 0,
            "double_quant_metadata_dequantized_on_load": True, "vision_loaded": False,
            "full_attention_backend": "FLASH_ATTN", "flash_attn_version": 2,
            "gdn_prefill_backend": "triton"}


def inspect_loaded_adapter(manager, request, model, plan, torch):
    adapter = plan["adapter"]
    if (request.lora_name != plan["model_id"]
            or Path(request.lora_path).resolve() != Path(adapter["adapter_directory"]).resolve()):
        raise ValueError("native adapter request identity differs")
    loaded = manager.get_adapter(request.lora_int_id)
    configuration = json.loads((Path(adapter["adapter_directory"]) / "adapter_config.json").read_text())
    with (Path(adapter["adapter_directory"]) / "adapter_model.safetensors").open("rb") as stream:
        header_length = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(header_length))
    mapper = model.hf_to_vllm_mapper.get_rename_mapper()
    expected = set()
    # PEFT may save suffix selectors in config. Checkpoint keys bind the full
    # trained module paths before vLLM packs their projections.
    for key in header:
        if key == "__metadata__":
            continue
        target, _, factor = key.removeprefix("base_model.model.").rpartition(".lora_")
        if (factor not in {"A.weight", "B.weight"}
                or not any(target == selector or target.endswith("." + selector)
                           for selector in configuration["target_modules"])):
            raise ValueError("registered native adapter tensor names differ")
        name = mapper._map_name(target)
        prefix, separator, suffix = name.rpartition(".")
        for packed, originals in manager.packed_modules_mapping.items():
            if suffix in originals:
                suffix = packed
                break
        expected.add(f"{prefix}{separator}{suffix}")
    expected_rank = configuration["r"]
    if (type(expected_rank) is not int
            or not 0 < expected_rank <= plan["recipe"]["max_lora_rank"]
            or not expected or loaded is None or loaded.rank != expected_rank
            or set(loaded.loras) != expected):
        raise ValueError("complete native language-side LoRA modules differ")
    tensor_count = 0
    for weights in loaded.loras.values():
        for value in (weights.lora_a, weights.lora_b):
            tensors = value if isinstance(value, list) else [value]
            if not tensors or any(tensor is None or tensor.dtype != torch.bfloat16 for tensor in tensors):
                raise ValueError("native adapter BF16 tensor conversion differs")
            tensor_count += len(tensors)
    return {
        "model_id": request.lora_name, "lora_int_id": request.lora_int_id,
        "checkpoint_sha256": adapter["checkpoint_sha256"],
        "adapter_sha256": adapter["adapter_sha256"],
        "original_adapter_state_sha256": adapter["adapter_state_sha256"],
        "training_plan_sha256": adapter["training_plan_sha256"],
        "training_policy_sha256": adapter["training_policy_sha256"],
        "source_dtype": "float32", "loaded_dtype": "bfloat16", "rank": loaded.rank,
        "native_modules": sorted(expected), "loaded_tensor_count": tensor_count,
    }


def record_event(state, event, **details):
    state.update(details)
    state["events"].append({"event": event, "monotonic": time.monotonic(),
                            "utc": datetime.now(UTC).isoformat(), **details})
    atomic_json(Path(state["output_directory"]) / f"worker-{state['process']['pid']}.json", state)


def _worker_class():
    import torch
    from vllm.v1.worker.gpu_worker import Worker

    from wll.gpu_policy import verify_cuda

    class CareerVLLMWorker(Worker):
        def init_device(self):
            set_parent_death_signal()
            ownership, plan, _ = read_ownership()
            self._career_plan = plan
            self._career_state = {
                "schema_version": 1, "worker_cls": plan["recipe"]["worker_cls"],
                "plan_sha256": ownership["plan_sha256"], "process": ownership["child_process"],
                "parent": ownership["parent"], "output_directory": ownership["output_directory"],
                "model_loaded": False, "kv_cache_initialized": False, "adapter_loaded": False,
                "warmup_completed": False, "shutdown_completed": False, "events": [],
                "runtime_environment_sha256": (
                    plan["runtime_environment"]["sha256"]
                    if plan.get("runtime_environment") is not None else None
                ),
            }
            record_event(self._career_state, "device_initializing")
            try:
                validate_configuration(self.vllm_config, plan, torch)
                verify_cuda(torch)
                torch.set_num_threads(2)
                super().init_device()
                record_event(
                    self._career_state, "device_ready", allocator=allocator_proof(torch),
                    structured_outputs_backend=self.vllm_config.structured_outputs_config.backend,
                )
            except BaseException as exc:
                record_event(self._career_state, "device_failed", error_type=type(exc).__name__)
                raise

        def load_model(self, *, load_dummy_weights=False):
            if load_dummy_weights:
                raise ValueError("registered candidate requires actual model weights")
            started = time.monotonic()
            read_ownership()
            record_event(self._career_state, "model_loading")
            try:
                super().load_model(load_dummy_weights=False)
                model = self.model_runner.get_model()
                record_event(
                    self._career_state, "model_loaded", model_loaded=True,
                    loading_seconds=time.monotonic() - started,
                    quantization=inspect_loaded_model(model), allocator=allocator_proof(torch),
                )
            except BaseException as exc:
                record_event(self._career_state, "model_load_failed", error_type=type(exc).__name__)
                raise

        def initialize_from_config(self, kv_cache_config):
            from vllm.v1.core.kv_cache_utils import get_kv_cache_capacity

            validate_configuration(self.vllm_config, self._career_plan, torch)
            record_event(self._career_state, "kv_cache_initializing")
            try:
                super().initialize_from_config(kv_cache_config)
                token_capacity, max_concurrency = get_kv_cache_capacity(
                    self.vllm_config, kv_cache_config,
                )
                storages = {}
                for tensor in self.model_runner.kv_caches:
                    storage = tensor.untyped_storage()
                    storages[storage.data_ptr()] = storage.nbytes()
                record_event(
                    self._career_state, "kv_cache_initialized", kv_cache_initialized=True,
                    kv_cache={
                        "max_model_len": self.model_config.max_model_len,
                        "registered_memory_bytes": self._career_plan["recipe"]["kv_cache_memory_bytes"],
                        "num_blocks": kv_cache_config.num_blocks,
                        "token_capacity": token_capacity,
                        "max_context_concurrency": max_concurrency,
                        "tensor_bytes": sum(storages.values()),
                        "tensor_bytes_scope": "unique_cuda_storage",
                        "groups": [
                            {"layers": group.layer_names,
                             "spec_class": type(group.kv_cache_spec).__name__}
                            for group in kv_cache_config.kv_cache_groups
                        ],
                        "enable_extensible_kv_cache": False, "enable_prefix_caching": False,
                    },
                    allocator=allocator_proof(torch),
                )
            except BaseException as exc:
                record_event(self._career_state, "kv_cache_failed", error_type=type(exc).__name__)
                raise

        def add_lora(self, lora_request):
            _, plan, _ = read_ownership()
            if "adapter" not in plan:
                raise ValueError("adapter request was not registered")
            if (lora_request.lora_name != plan["model_id"]
                    or Path(lora_request.lora_path).resolve()
                    != Path(plan["adapter"]["adapter_directory"]).resolve()):
                raise ValueError("native adapter request identity differs")
            record_event(self._career_state, "adapter_loading")
            try:
                result = super().add_lora(lora_request)
                proof = inspect_loaded_adapter(
                    self.model_runner.lora_manager._adapter_manager, lora_request,
                    self.model_runner.get_model(), plan, torch,
                )
                record_event(self._career_state, "adapter_loaded", adapter_loaded=True,
                             adapter=proof, allocator=allocator_proof(torch))
                return result
            except BaseException as exc:
                record_event(self._career_state, "adapter_load_failed", error_type=type(exc).__name__)
                raise

        def compile_or_warm_up_model(self):
            started = time.monotonic()
            record_event(self._career_state, "warmup_started")
            try:
                result = super().compile_or_warm_up_model()
                record_event(
                    self._career_state, "warmup_completed", warmup_completed=True,
                    warmup_seconds=time.monotonic() - started, allocator=allocator_proof(torch),
                )
                return result
            except BaseException as exc:
                record_event(self._career_state, "warmup_failed", error_type=type(exc).__name__)
                raise

        def shutdown(self):
            if not hasattr(self, "_career_state"):
                return super().shutdown()
            record_event(self._career_state, "shutdown_started")
            try:
                super().shutdown()
                gc.collect()
                torch.cuda.empty_cache()
                record_event(self._career_state, "shutdown_completed", shutdown_completed=True,
                             allocator=allocator_proof(torch))
            except BaseException as exc:
                record_event(self._career_state, "shutdown_failed", error_type=type(exc).__name__)
                raise

    CareerVLLMWorker.__qualname__ = "CareerVLLMWorker"
    return CareerVLLMWorker


def __getattr__(name):
    if name != "CareerVLLMWorker":
        raise AttributeError(name)
    worker = _worker_class()
    globals()[name] = worker
    return worker
