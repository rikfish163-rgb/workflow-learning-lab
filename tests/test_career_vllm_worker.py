"""Native worker doubles verify cap ordering and complete lifecycle receipts on CPU."""

import fcntl
import json
import os
import struct
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
from test_career_vllm_service import candidate as candidate
from test_career_vllm_service import completed_sft as completed_sft
from test_career_vllm_service import prepare_candidate, runtime_environment_file
from test_career_vllm_service import short_ipc_directory as short_ipc_directory

from scripts import career_vllm_service as service
from scripts import career_vllm_worker as worker
from scripts.inspect_training_assets import file_sha256
from wll.protocol import fingerprint


@pytest.mark.parametrize("mutation", [
    None, "parent", "admission", "visibility", "unlocked", "session",
    "runtime_environment_ok", "runtime_environment", "path",
    "rpc_environment_ok", "rpc_environment", "rpc_environment_missing",
])
def test_cpu_child_borrows_only_its_live_parents_frozen_gpu_ownership(
    candidate, short_ipc_directory, mutation,
):
    launch = None
    if mutation in {"runtime_environment_ok", "runtime_environment", "path"}:
        launch = runtime_environment_file(candidate)
    if mutation in {"rpc_environment_ok", "rpc_environment", "rpc_environment_missing"}:
        launch = runtime_environment_file(candidate, rpc_path=short_ipc_directory)
    plan = prepare_candidate(candidate, runtime_environment=launch)
    lock_path = Path(plan["project_gpu_lock"])
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        lock_stat = lock_path.stat()
        admission_path = candidate.root / "cpu-admission.json"
        admission = {
            "mode": "continuous_idle_only", "pid": os.getpid(), "required_idle_seconds": 180,
            "allocator_limit_mib": 20480, "gpu_uuid": "GPU-fixture",
            "ticket": {"policy_sha256": plan["policy_sha256"]},
        }
        if mutation == "admission":
            admission["required_idle_seconds"] = 179
        admission_path.write_text(json.dumps(admission))
        ownership = {
            "schema_version": 1, "plan_path": str(candidate.path), "plan_sha256": candidate.sha,
            "output_directory": plan["output_directory"],
            "gpu": {"gpu_uuid": "GPU-fixture", "policy_sha256": plan["policy_sha256"]},
            "parent": worker.process_identity(os.getpid()),
            "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            "project_gpu_lock": str(lock_path), "lock_device": lock_stat.st_dev,
            "lock_inode": lock_stat.st_ino, "admission_path": str(admission_path),
            "admission_sha256": file_sha256(admission_path),
        }
        if mutation == "parent":
            ownership["parent"]["start_ticks"] += 1
        ownership_path = candidate.root / "cpu-ownership.json"
        ownership_path.write_text(json.dumps(ownership))
        environment = dict(
            os.environ, **service.RECIPE["environment"], CUDA_VISIBLE_DEVICES="GPU-fixture",
            WLL_GPU9_SHARED="0", WLL_GPU_ALLOCATOR_LIMIT_MIB="20480",
            PYTORCH_ALLOC_CONF="backend:native,expandable_segments:True",
            WLL_CAREER_VLLM_OWNERSHIP=str(ownership_path),
            WLL_CAREER_VLLM_OWNERSHIP_SHA256=file_sha256(ownership_path),
        )
        if launch is not None:
            configuration = plan["runtime_environment"]["configuration"]
            environment.update(configuration["environment_variables"])
            environment["PATH"] = os.pathsep.join([
                *configuration["path_prepend"], environment.get("PATH", ""),
            ])
        if mutation == "runtime_environment":
            environment["CUDA_HOME"] = "/changed/cuda"
        if mutation == "rpc_environment":
            environment["VLLM_RPC_BASE_PATH"] += "-changed"
        if mutation == "rpc_environment_missing":
            environment.pop("VLLM_RPC_BASE_PATH")
        if mutation == "path":
            environment["PATH"] = "/changed/bin"
        if mutation == "visibility":
            environment["CUDA_VISIBLE_DEVICES"] = "GPU-unregistered"
        if mutation == "unlocked":
            fcntl.flock(lock, fcntl.LOCK_UN)
        code = (
            "import json, os, sys\n"
            "from pathlib import Path\n"
            "from scripts import career_vllm_service as service\n"
            "service.ROOT = service.pilot.ROOT = Path(sys.argv[1])\n"
            "service.SOURCE_FILES = ('program.py',)\n"
            "service.PROJECT_GPU_LOCK = Path(sys.argv[2])\n"
            "from scripts.career_vllm_worker import read_ownership\n"
            "ownership, plan, assets = read_ownership()\n"
            "print(json.dumps({'parent': ownership['parent']['pid'], "
            "'rpc_base_path': os.environ.get('VLLM_RPC_BASE_PATH'), "
            "'gpu_imports': sorted({'torch','vllm','transformers','bitsandbytes'} & sys.modules.keys())}))\n"
        )
        result = subprocess.run(
            [sys.executable, "-B", "-c", code, str(candidate.root), str(lock_path)],
            env=environment, capture_output=True, text=True, timeout=20,
            start_new_session=mutation != "session",
        )
        if mutation in {None, "runtime_environment_ok", "rpc_environment_ok"}:
            assert result.returncode == 0, result.stderr
            assert json.loads(result.stdout) == {
                "parent": os.getpid(), "gpu_imports": [],
                "rpc_base_path": environment.get("VLLM_RPC_BASE_PATH"),
            }
        else:
            assert result.returncode != 0
            assert "ownership differs" in result.stderr or "identity differs" in result.stderr \
                or "session differs" in result.stderr or "installation environment differs" in result.stderr


def native_configuration(torch, *, adapter=False):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            quantization="bitsandbytes", dtype=torch.bfloat16, enforce_eager=True,
            enable_sleep_mode=False, max_model_len=16384, logprobs_mode="raw_logprobs",
            get_multimodal_config=lambda: SimpleNamespace(language_model_only=True),
        ),
        cache_config=SimpleNamespace(
            enable_extensible_kv_cache=False, enable_prefix_caching=False,
            gpu_memory_utilization=0.80, kv_cache_memory_bytes=6442450944,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1, pipeline_parallel_size=1, data_parallel_size=1,
            distributed_executor_backend="uni",
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=4, max_num_batched_tokens=4096, enable_chunked_prefill=True,
        ),
        attention_config=SimpleNamespace(backend=SimpleNamespace(name="FLASH_ATTN")),
        structured_outputs_config=SimpleNamespace(backend="auto"),
        additional_config={"gdn_prefill_backend": "triton"},
        lora_config=SimpleNamespace(
            lora_dtype=torch.bfloat16, max_lora_rank=16, max_loras=1,
        ) if adapter else None,
    )


def write_adapter_weights(directory, targets, *, rank=16):
    header = {"__metadata__": {"format": "pt"}}
    payload = bytearray()
    for target in targets:
        for factor, shape in (("A", [rank, 1]), ("B", [1, rank])):
            start = len(payload)
            payload.extend(b"\0" * (4 * rank))
            header[f"base_model.model.{target}.lora_{factor}.weight"] = {
                "dtype": "F32", "shape": shape, "data_offsets": [start, len(payload)],
            }
    encoded = json.dumps(header).encode()
    encoded += b" " * (-len(encoded) % 8)
    (directory / "adapter_model.safetensors").write_bytes(
        struct.pack("<Q", len(encoded)) + encoded + payload,
    )


@pytest.fixture
def native_worker(tmp_path, monkeypatch):
    calls = []
    fraction = {"value": 1.0}
    total = 24 * 1024**3
    stats = {}
    for metric in ("allocated_bytes", "reserved_bytes", "active_bytes", "inactive_split_bytes"):
        stats[f"{metric}.all.current"] = 0
        stats[f"{metric}.all.peak"] = 0
    stats.update(num_alloc_retries=0, num_ooms=0, num_device_alloc=0, num_device_free=0)

    def apply_cap(value, device):
        calls.append("cap_applied")
        assert device == 0
        fraction["value"] = value

    torch = ModuleType("torch")
    torch.bfloat16 = "bfloat16"
    torch.float32 = "float32"
    torch.set_num_threads = lambda count: calls.append(("cpu_threads", count))
    torch.cuda = SimpleNamespace(
        is_available=lambda: True, device_count=lambda: 1,
        mem_get_info=lambda device: (total, total),
        set_per_process_memory_fraction=apply_cap,
        get_per_process_memory_fraction=lambda device: fraction["value"],
        memory_stats=lambda device: dict(stats),
        memory=SimpleNamespace(get_allocator_backend=lambda: "native"),
        empty_cache=lambda: calls.append("cache_emptied"),
    )

    class StageMissingLayer:
        pass

    class Mapper:
        def get_rename_mapper(self):
            return self

        def _map_name(self, name):
            return name.replace("model.language_model.", "language_model.model.")

    class Qwen3_5ForConditionalGeneration:
        visual = StageMissingLayer()
        hf_to_vllm_mapper = Mapper()

        def __init__(self):
            state = SimpleNamespace(quant_type="nf4", nested=False)
            self.modules = [
                (name, SimpleNamespace(weight=SimpleNamespace(
                    device="cuda:0", bnb_quant_state={0: state},
                )))
                for name in (
                    "language_model.model.layers.0.self_attn.qkv_proj",
                    "language_model.model.layers.1.linear_attn.in_proj_qkvz",
                    "language_model.model.layers.1.linear_attn.in_proj_ba",
                )
            ]
            self.modules += [
                ("language_model.model.layers.0.self_attn.attn", SimpleNamespace(
                    attn_backend=SimpleNamespace(get_name=lambda: "FLASH_ATTN"),
                    impl=SimpleNamespace(vllm_flash_attn_version=2),
                )),
                ("language_model.model.layers.1.linear_attn.chunk_gated_delta_rule",
                 SimpleNamespace(gdn_prefill_backend="triton")),
            ]

        def named_modules(self):
            return iter([
                ("", self), ("language_model", SimpleNamespace()), ("visual", self.visual),
                *self.modules,
            ])

    model = Qwen3_5ForConditionalGeneration()
    adapter_directory = tmp_path / "adapter"
    adapter_directory.mkdir()
    targets = [
        f"model.language_model.layers.{layer}.{attention}.{projection}"
        for layer, attention, projections in (
            (0, "self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
            (1, "linear_attn", ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")),
        )
        for projection in projections
    ]
    (adapter_directory / "adapter_config.json").write_text(json.dumps({"target_modules": targets, "r": 16}))
    write_adapter_weights(adapter_directory, targets)
    mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
        "in_proj_ba": ["in_proj_b", "in_proj_a"],
    }
    expected = {
        "language_model.model.layers.0.self_attn.qkv_proj",
        "language_model.model.layers.0.self_attn.o_proj",
        "language_model.model.layers.1.linear_attn.in_proj_qkvz",
        "language_model.model.layers.1.linear_attn.in_proj_ba",
        "language_model.model.layers.1.linear_attn.out_proj",
    }
    tensor = SimpleNamespace(dtype=torch.bfloat16)
    loaded = SimpleNamespace(
        rank=16, loras={name: SimpleNamespace(lora_a=tensor, lora_b=tensor) for name in expected},
    )
    manager = SimpleNamespace(packed_modules_mapping=mapping, get_adapter=lambda identity: loaded)
    plan = {
        "model_id": "synthetic-registered-adapter", "recipe": service.RECIPE,
        "adapter": {
            "adapter_directory": str(adapter_directory), "checkpoint_sha256": "a" * 64,
            "adapter_sha256": "b" * 64, "adapter_state_sha256": "c" * 64,
            "training_plan_sha256": "d" * 64, "training_policy_sha256": "e" * 64,
        },
    }
    ownership = {
        "plan_sha256": fingerprint(plan), "output_directory": str(tmp_path),
        "child_process": {"pid": 424242}, "parent": {"pid": 1},
    }

    class NativeWorker:
        def __init__(self):
            self.vllm_config = native_configuration(torch, adapter=True)
            self.model_config = self.vllm_config.model_config
            self.model_runner = SimpleNamespace(
                get_model=lambda: model, lora_manager=SimpleNamespace(_adapter_manager=manager),
                kv_caches=[SimpleNamespace(untyped_storage=lambda: SimpleNamespace(
                    data_ptr=lambda: 7000, nbytes=lambda: 6442450944,
                ))],
            )
            self.failure = None
            self.add_lora_result = True

        def init_device(self):
            assert fraction["value"] == worker.LIMIT_BYTES / total
            calls.append("native_device")

        def load_model(self, *, load_dummy_weights=False):
            calls.append("native_load")
            if self.failure == "load":
                raise RuntimeError("synthetic load failure")

        def initialize_from_config(self, kv_cache_config):
            calls.append("native_kv")
            if self.failure == "kv":
                raise MemoryError("synthetic KV capacity failure")

        def add_lora(self, request):
            calls.append("native_lora")
            return self.add_lora_result

        def compile_or_warm_up_model(self):
            calls.append("native_warmup")
            if self.failure == "warmup":
                raise MemoryError("synthetic profiling failure")
            return "native-compilation-times"

        def shutdown(self):
            calls.append("native_shutdown")
            if self.failure == "shutdown":
                raise RuntimeError("synthetic native shutdown failure")
            self.model_runner = None

    monkeypatch.setitem(sys.modules, "torch", torch)
    module = ModuleType("vllm.v1.worker.gpu_worker")
    module.Worker = NativeWorker
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu_worker", module)
    capacity = ModuleType("vllm.v1.core.kv_cache_utils")
    capacity.get_kv_cache_capacity = lambda config, kv: (65536, 4.0)
    monkeypatch.setitem(sys.modules, "vllm.v1.core.kv_cache_utils", capacity)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-fixture")
    monkeypatch.setenv("WLL_GPU_ALLOCATOR_LIMIT_MIB", "20480")
    monkeypatch.setenv("WLL_GPU9_SHARED", "0")
    monkeypatch.setattr(worker, "set_parent_death_signal", lambda: None)
    monkeypatch.setattr(worker, "read_ownership", lambda: (ownership, plan, {}))
    instance = worker._worker_class()()
    kv = SimpleNamespace(
        num_blocks=512, kv_cache_tensors=[SimpleNamespace(size=6442450944)],
        kv_cache_groups=[SimpleNamespace(
            layer_names=["language_model.model.layers.0.self_attn"],
            kv_cache_spec=SimpleNamespace(),
        )],
    )
    request = SimpleNamespace(
        lora_name=plan["model_id"], lora_path=str(adapter_directory), lora_int_id=1,
    )
    return SimpleNamespace(
        instance=instance, calls=calls, torch=torch, model=model, manager=manager,
        plan=plan, loaded=loaded, kv=kv, request=request, stats=stats, fraction=fraction,
        path=tmp_path / "worker-424242.json", targets=targets,
    )


@pytest.mark.parametrize("target_format", ["full", "suffix"])
@pytest.mark.parametrize("rank", [8, 16])
def test_actual_worker_factory_applies_cap_before_native_device_and_load(native_worker, target_format, rank):
    fixture = native_worker
    fixture.loaded.rank = rank
    directory = Path(fixture.request.lora_path)
    targets = fixture.targets if target_format == "full" else sorted({
        name.rsplit(".", 1)[-1] for name in fixture.targets
    })
    (directory / "adapter_config.json").write_text(json.dumps({"target_modules": targets, "r": rank}))
    write_adapter_weights(directory, fixture.targets, rank=rank)
    instance = fixture.instance
    instance.init_device()
    instance.load_model()
    instance.initialize_from_config(fixture.kv)
    assert instance.compile_or_warm_up_model() == "native-compilation-times"
    assert instance.add_lora(fixture.request) is True
    instance.shutdown()
    assert fixture.calls.index("cap_applied") < fixture.calls.index("native_device") \
        < fixture.calls.index("native_load")
    assert fixture.calls.index("native_shutdown") < fixture.calls.index("cache_emptied")
    receipt = json.loads(fixture.path.read_text())
    assert receipt["worker_cls"] == service.WORKER_CLASS
    assert receipt["model_loaded"] is True
    assert receipt["warmup_completed"] is True
    assert receipt["kv_cache_initialized"] is True
    assert receipt["shutdown_completed"] is True
    assert receipt["allocator"]["allocator_limit_bytes"] == 20480 * 1024**2
    assert receipt["quantization"]["full_attention_backend"] == "FLASH_ATTN"
    assert receipt["quantization"]["flash_attn_version"] == 2
    assert receipt["quantization"]["gdn_prefill_backend"] == "triton"
    assert receipt["structured_outputs_backend"] == "auto"
    assert receipt["kv_cache"]["registered_memory_bytes"] == receipt["kv_cache"]["tensor_bytes"] \
        == 6442450944
    assert receipt["kv_cache"]["max_model_len"] == 16384
    assert receipt["kv_cache"]["token_capacity"] == 65536
    assert receipt["kv_cache"]["max_context_concurrency"] == 4.0
    assert receipt["kv_cache"]["tensor_bytes_scope"] == "unique_cuda_storage"
    assert receipt["adapter"]["source_dtype"] == "float32"
    assert receipt["adapter"]["loaded_dtype"] == "bfloat16"
    assert receipt["adapter"]["rank"] == rank
    assert len(receipt["adapter"]["native_modules"]) == 5


@pytest.mark.parametrize("target_format", ["full", "suffix"])
@pytest.mark.parametrize("mutation", [None, "missing_module", "float32_tensor"])
def test_checkpoint_names_cover_all_hybrid_layers_after_native_packing(
    native_worker, target_format, mutation,
):
    fixture = native_worker
    targets = []
    expected = set()
    for layer in range(32):
        if layer % 4 == 3:
            attention = "self_attn"
            projections = ("q_proj", "k_proj", "v_proj", "o_proj")
            native_projections = ("qkv_proj", "o_proj")
        else:
            attention = "linear_attn"
            projections = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")
            native_projections = ("in_proj_qkvz", "in_proj_ba", "out_proj")
        targets.extend(
            f"model.language_model.layers.{layer}.{attention}.{projection}"
            for projection in projections
        )
        expected.update(
            f"language_model.model.layers.{layer}.{attention}.{projection}"
            for projection in native_projections
        )
    directory = Path(fixture.request.lora_path)
    selectors = targets
    if target_format == "suffix":
        selectors = sorted({target.rsplit(".", 1)[-1] for target in targets})
    (directory / "adapter_config.json").write_text(json.dumps({"target_modules": selectors, "r": 16}))
    write_adapter_weights(directory, targets)
    tensor = SimpleNamespace(dtype=fixture.torch.bfloat16)
    fixture.loaded.loras = {}
    for name in expected:
        suffix = name.rsplit(".", 1)[-1]
        component_count = len(fixture.manager.packed_modules_mapping.get(suffix, [suffix]))
        fixture.loaded.loras[name] = SimpleNamespace(
            lora_a=[tensor] * component_count, lora_b=[tensor] * component_count,
        )
    fixture.instance.init_device()
    if mutation == "missing_module":
        fixture.loaded.loras.pop("language_model.model.layers.31.self_attn.qkv_proj")
    elif mutation == "float32_tensor":
        fixture.loaded.loras["language_model.model.layers.30.linear_attn.in_proj_ba"].lora_b[0] \
            = SimpleNamespace(dtype=fixture.torch.float32)
    if mutation is not None:
        with pytest.raises(ValueError, match="LoRA|BF16"):
            fixture.instance.add_lora(fixture.request)
        assert json.loads(fixture.path.read_text())["events"][-1]["event"] == "adapter_load_failed"
        return
    assert fixture.instance.add_lora(fixture.request) is True
    proof = json.loads(fixture.path.read_text())["adapter"]
    assert len(targets) == 152
    assert len(expected) == 88
    assert set(proof["native_modules"]) == expected
    assert proof["loaded_tensor_count"] == 304
    assert proof["loaded_dtype"] == "bfloat16"
    assert proof["rank"] == 16


def test_actual_kv_bytes_count_shared_storage_once(native_worker):
    instance = native_worker.instance
    instance.init_device()
    instance.load_model()
    shared = instance.model_runner.kv_caches[0]
    instance.model_runner.kv_caches.extend([shared, shared])
    native_worker.kv.kv_cache_tensors.extend([
        SimpleNamespace(size=6442450944), SimpleNamespace(size=6442450944),
    ])
    instance.initialize_from_config(native_worker.kv)
    receipt = json.loads(native_worker.path.read_text())
    assert receipt["kv_cache"]["tensor_bytes"] == 6442450944


@pytest.mark.parametrize("section,field,value", [
    ("model_config", "max_model_len", 4096),
    ("model_config", "logprobs_mode", "processed_logprobs"),
    ("cache_config", "kv_cache_memory_bytes", None),
    ("structured_outputs_config", "backend", "outlines"),
    ("cache_config", "enable_extensible_kv_cache", True),
    ("scheduler_config", "enable_chunked_prefill", False),
    ("scheduler_config", "max_num_seqs", 5),
    ("lora_config", "lora_dtype", "float32"),
])
def test_native_configuration_drift_fails_before_device_allocation(native_worker, section, field, value):
    fixture = native_worker
    setattr(getattr(fixture.instance.vllm_config, section), field, value)
    with pytest.raises(ValueError, match="configuration"):
        fixture.instance.init_device()
    assert "cap_applied" not in fixture.calls
    assert json.loads(fixture.path.read_text())["events"][-1]["event"] == "device_failed"


@pytest.mark.parametrize("phase,method", [
    ("load", "load_model"), ("kv", "initialize_from_config"),
    ("warmup", "compile_or_warm_up_model"), ("shutdown", "shutdown"),
])
def test_native_failure_retains_actual_worker_phase_and_shutdown_evidence(native_worker, phase, method):
    fixture = native_worker
    fixture.instance.init_device()
    fixture.instance.failure = phase
    args = (fixture.kv,) if phase == "kv" else ()
    with pytest.raises((RuntimeError, MemoryError)):
        getattr(fixture.instance, method)(*args)
    state = json.loads(fixture.path.read_text())
    assert state["events"][-1]["event"] in {
        "model_load_failed", "kv_cache_failed", "warmup_failed", "shutdown_failed",
    }
    assert state["shutdown_completed"] is False
    if phase != "shutdown":
        fixture.instance.shutdown()
        assert json.loads(fixture.path.read_text())["shutdown_completed"] is True


def test_unregistered_adapter_identity_is_rejected_before_native_loading(native_worker):
    fixture = native_worker
    fixture.instance.init_device()
    fixture.request.lora_name = "unregistered"
    with pytest.raises(ValueError, match="identity"):
        fixture.instance.add_lora(fixture.request)
    assert "native_lora" not in fixture.calls


def test_cached_adapter_preserves_native_return_value_and_rechecks_complete_bf16_load(native_worker):
    fixture = native_worker
    fixture.instance.init_device()
    fixture.instance.add_lora_result = False
    assert fixture.instance.add_lora(fixture.request) is False
    state = json.loads(fixture.path.read_text())
    assert state["adapter_loaded"] is True
    assert state["adapter"]["rank"] == 16


@pytest.mark.parametrize("rank", [0, 32])
def test_adapter_rank_must_fit_registered_native_capacity(native_worker, rank):
    fixture = native_worker
    configuration = Path(fixture.request.lora_path) / "adapter_config.json"
    configuration.write_text(json.dumps({"target_modules": fixture.targets, "r": rank}))
    fixture.loaded.rank = rank
    fixture.instance.init_device()
    with pytest.raises(ValueError, match="LoRA"):
        fixture.instance.add_lora(fixture.request)
    assert json.loads(fixture.path.read_text())["events"][-1]["event"] == "adapter_load_failed"


@pytest.mark.parametrize("mutation", [
    "missing_module", "extra_module", "float32_tensor", "rank",
    "missing_packed_tensor", "empty_packed_tensor",
])
def test_complete_language_adapter_and_conversion_are_required(native_worker, mutation):
    fixture = native_worker
    fixture.instance.init_device()
    if mutation == "missing_module":
        fixture.loaded.loras.pop(next(iter(fixture.loaded.loras)))
    elif mutation == "extra_module":
        fixture.loaded.loras["language_model.model.layers.0.self_attn.extra"] = SimpleNamespace(
            lora_a=SimpleNamespace(dtype=fixture.torch.bfloat16),
            lora_b=SimpleNamespace(dtype=fixture.torch.bfloat16),
        )
    elif mutation == "float32_tensor":
        next(iter(fixture.loaded.loras.values())).lora_a = SimpleNamespace(dtype="float32")
    elif mutation == "rank":
        fixture.loaded.rank = 8
    elif mutation == "missing_packed_tensor":
        fixture.loaded.loras["language_model.model.layers.1.linear_attn.in_proj_ba"].lora_a = [
            SimpleNamespace(dtype=fixture.torch.bfloat16), None,
        ]
    else:
        fixture.loaded.loras["language_model.model.layers.1.linear_attn.in_proj_ba"].lora_b = []
    with pytest.raises(ValueError, match="LoRA|BF16"):
        fixture.instance.add_lora(fixture.request)
    assert json.loads(fixture.path.read_text())["events"][-1]["event"] == "adapter_load_failed"


@pytest.mark.parametrize("mutation", ["nested", "vision", "flash_version", "gdn"])
def test_native_nf4_and_selected_attention_backends_are_verified(native_worker, mutation):
    fixture = native_worker
    fixture.instance.init_device()
    if mutation == "nested":
        fixture.model.modules[0][1].weight.bnb_quant_state[0].nested = True
    elif mutation == "vision":
        fixture.model.visual = SimpleNamespace()
    elif mutation == "flash_version":
        fixture.model.modules[-2][1].impl.vllm_flash_attn_version = 3
    else:
        fixture.model.modules[-1][1].gdn_prefill_backend = "flashinfer"
    with pytest.raises(ValueError, match="NF4 load"):
        fixture.instance.load_model()
    assert json.loads(fixture.path.read_text())["model_loaded"] is False


def test_allocator_over_cap_is_explicit_in_model_load_receipt(native_worker):
    fixture = native_worker
    fixture.instance.init_device()
    fixture.stats["reserved_bytes.all.peak"] = worker.LIMIT_BYTES + 1
    with pytest.raises(RuntimeError, match="20 GiB"):
        fixture.instance.load_model()
    assert json.loads(fixture.path.read_text())["events"][-1]["event"] == "model_load_failed"


def test_actual_weights_required_and_worker_lookup_remains_narrow(native_worker):
    fixture = native_worker
    fixture.instance.init_device()
    with pytest.raises(ValueError, match="actual model weights"):
        fixture.instance.load_model(load_dummy_weights=True)
    assert "native_load" not in fixture.calls
    with pytest.raises(AttributeError):
        worker.__getattr__("unregistered_worker")
