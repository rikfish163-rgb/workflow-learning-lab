# Inference runtime compatibility on 2026-11-23

The registered single-4090 vLLM service004 reached `ready` in
72.9953360480722 seconds with Qwen3.5-9B NF4, rank-16 BF16 language LoRA,
KV initialization and native warmup completed. Its actual Worker receipt
records 88 native adapter modules, 304 BF16 LoRA tensors and startup allocator
peaks within the registered 20 GiB cap.

vLLM 0.34.0 uses the official `vllm-bnb-plugin` 0.0.3 for this candidate.
SGLang 0.5.23 has source-level gaps in its native BitsAndBytes loader and
the adapter's `in_proj_a` and `in_proj_b` targets. The coordinating task's
frozen runtime plans measure numerical agreement, HTTP performance and
workflow outcomes.

## Fixed releases and source identity

| Project | Release | Commit | Official source |
| --- | --- | --- | --- |
| vLLM | 0.34.0 | `62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` | [Release](https://github.com/vllm-project/vllm/releases/tag/v0.34.0) |
| vLLM BNB plugin | 0.0.3 | `d4914a9e3c5927b33b7ef941385a4fda2187e2b9` | [Tag](https://github.com/vllm-project/vllm-bnb-plugin/tree/v0.0.3) |
| SGLang | 0.5.23 | `297e54fd105e974cdf401e5b4d20253a22c16f90` | [Release](https://github.com/sgl-project/sglang/releases/tag/v0.5.23) |

The vLLM annotated tag object is
`0c57b4195da4a6b69a7725908e428053e51e51b8`, and it resolves to the commit in
the table. The candidate records the installed implementation hashes,
distribution metadata and native FA2 kernel identity in its CPU runtime
receipt.
[Tag reference](https://api.github.com/repos/vllm-project/vllm/git/ref/tags/v0.34.0)

The official plugin distribution is `vllm-bnb-plugin`. Its import package is
`vllm_bnb_plugin`, and its `vllm.general_plugins` entry point is
`bitsandbytes = vllm_bnb_plugin:register`. Version 0.0.3 declares Python
`>=3.10` and dependencies `vllm` and `bitsandbytes>=0.48.1`.
[Project metadata](https://github.com/vllm-project/vllm-bnb-plugin/blob/v0.0.3/pyproject.toml)
· [PyPI metadata](https://pypi.org/pypi/vllm-bnb-plugin/0.0.3/json)

The queried `vllm-bnb/0.0.3` PyPI endpoint returned HTTP 404. The
`vllm-bnb-plugin/0.0.3` endpoint returned the following wheel and source
distribution.
[Queried endpoint](https://pypi.org/pypi/vllm-bnb/0.0.3/json)
· [Published artifacts](https://pypi.org/pypi/vllm-bnb-plugin/0.0.3/json)

| Artifact | Bytes | SHA256 |
| --- | --- | --- |
| `vllm_bnb_plugin-0.0.3-py3-none-any.whl` | 24,315 | `46d5ce93018ea8daf92bc15235f19a01078e1f4c16303f5946cc1575404c094c` |
| `vllm_bnb_plugin-0.0.3.tar.gz` | 24,347 | `e884654a25a8b2a15f41644e0be28b811a176ffbe31a58a9ccc22aefc6525c7c` |
| `vllm-0.34.0-cp38-abi3-manylinux_2_28_x86_64.whl` | 239,039,932 | `79ca4b3cd74aec08c4bf476bdf0cb15735b605ae5368526a2faae1e30f044ca2` |

The vLLM distribution declares Python `>=3.11,<3.15`, `torch==2.14.0` and
`transformers>=5.16.1,<5.23.0`. Its CUDA dependencies also include
`torchaudio==2.11.0`, `torchvision==0.29.0`, `flashinfer-python==0.7.3` and
`nvidia-cutlass-dsl[cu13]==4.8.0`. The distribution's Python requirement
applies when selecting an interpreter for its ABI3 wheel.
[vLLM PyPI metadata](https://pypi.org/pypi/vllm/0.34.0/json)
· [CUDA requirements](https://github.com/vllm-project/vllm/blob/v0.34.0/requirements/cuda.txt)

The existing NF4 recipe uses `bitsandbytes==0.50.2`, which satisfies the
plugin's declared lower bound. That package declares `torch>=2.4,<3`,
`numpy>=1.17` and `packaging>=20.9`. Publisher metadata establishes
distribution availability. Installed dependency consistency and CUDA wheel
compatibility need a separate CPU runtime receipt and GPU validation.
[BitsAndBytes metadata](https://pypi.org/pypi/bitsandbytes/0.50.2/json)

The coordinating task's new CPU environment receipt reports vLLM 0.34.0,
plugin 0.0.3, Torch 2.14.0, Transformers 5.18.0, PEFT 0.21.0, Accelerate
1.15.0, BitsAndBytes 0.50.2 and Safetensors 0.8.0 with successful dependency
and import checks. The earlier Transformers 5.17 candidate declared
`huggingface_hub<2`, while vLLM 0.34 declares `huggingface_hub>=2.0.0`.
The new registration inspects the actual selected environment and freezes
all applicable dependency declarations and versions.
[vLLM dependency declarations](https://github.com/vllm-project/vllm/blob/v0.34.0/requirements/common.txt)

The supplied CPU asset receipt SHA256 is
`2b0d463b46019397966902e6b5db819dcfc6c4a1b5252168eea7ed3ca676b573`.
The supplied CPU environment receipt SHA256 is
`232988244231a2b8392792e8507c5943eca05e2e3cf3c80c7247a46d98b0409a`.
These identities describe CPU preparation. The registered service generates
its own runtime receipt before GPU admission.

## Qwen3.5 and adapter compatibility

The current training helper targets `q_proj`, `k_proj`, `v_proj` and `o_proj`
on full-attention layers, and `in_proj_qkv`, `in_proj_z`, `in_proj_a`,
`in_proj_b` and `out_proj` on linear-attention layers. Targets use the
`model.language_model.layers` prefix. The verified adapter stores FP32
parameters with rank 16, alpha 32 and dropout zero.

vLLM declares Qwen3.5 LoRA support and maps the input projections into
`in_proj_qkvz` and `in_proj_ba`. Its grouped LoRA implementation splits the
QKV B matrix and shares the QKV A matrix across the corresponding output
slices. The native model uses Gated DeltaNet and full attention, and its
weight mapper handles the language-model prefix.
[Model implementation](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/models/qwen3_5.py)
· [Grouped LoRA implementation](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/lora/layers/column_parallel_linear.py#L265)

The plugin's in-flight loader calls `quantize_4bit` with
`quant_type="nf4"` and `compress_statistics=True`. Its linear method uses
BF16 inputs and outputs. The plugin supports a single-GPU entry point for
the original verified HF assets.
[Loader](https://github.com/vllm-project/vllm-bnb-plugin/blob/v0.0.3/vllm_bnb_plugin/bitsandbytes_loader.py#L484)
· [Linear method](https://github.com/vllm-project/vllm-bnb-plugin/blob/v0.0.3/vllm_bnb_plugin/quantization/linear.py#L211)

After quantization, the plugin expands double-quantized scale metadata to
FP32 and clears the nested quantization state. The candidate registers
`double_quant_metadata_dequantized_on_load=true` and checks actual NF4
states with `nested=false`. This scale representation changes the frozen
serving recipe and its memory use.
[Scale expansion](https://github.com/vllm-project/vllm-bnb-plugin/blob/v0.0.3/vllm_bnb_plugin/bitsandbytes_loader.py#L824)

The candidate explicitly selects BF16 LoRA. vLLM's CLI dtype choices are
`auto`, `float16` and `bfloat16`. This changes the loading dtype of the
current FP32 adapter and belongs in a new frozen serving recipe.
[LoRA configuration](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/lora.py#L25)

SGLang's native Qwen3.5 implementation includes hybrid attention. Its
`supported_lora_modules` and `get_hidden_dim` implementation omit
`in_proj_ba`, which represents the current A/B targets. Its BitsAndBytes
loader requires `bitsandbytes_stacked_params_mapping`, which the Qwen3.5
class and its Qwen3VL parent omit. These findings come from the fixed source
paths.
[Qwen3.5 LoRA declarations](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/models/qwen3_5.py#L1710)
· [BitsAndBytes loader](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/model_loader/loader.py#L2864)
· [Qwen3VL parent](https://github.com/sgl-project/sglang/blob/v0.5.23/python/sglang/srt/models/qwen3_vl.py#L1297)

## Single-device memory and lifecycle requirements

SM89's full-attention priority starts with FLASH_ATTN. The fixed FA utility
selects FA2 on SM89, and the wheel's `_vllm_fa2_C` extension supports compute
capability 8 and above. The candidate explicitly selects
`--attention-backend FLASH_ATTN` and registers Triton/FLA GDN prefill with
`--additional-config '{"gdn_prefill_backend":"triton"}'`. Worker loading
receipts inspect the actual full-attention backend, FA version and GDN
prefill implementation.
[CUDA backend priorities](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/platforms/cuda.py#L166)
· [FA version selection](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/attention/backends/fa_utils.py#L112)
· [FA2 extension support](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/vllm_flash_attn/flash_attn_interface.py#L52)
· [Native attention CLI](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/engine/arg_utils.py#L1128)

The candidate freezes one visible GPU UUID, tensor and pipeline parallel
sizes one, the `uni` executor, eager execution, BF16 LoRA and language-model
mode. It disables prefix caching, sleep mode and the extensible KV cache.
Extensible KV memory uses a pool outside the PyTorch allocator.
[GDN selection](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py#L315)
· [Cache configuration](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/cache.py#L216)
· [Worker allocation](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/gpu_worker.py#L332)

The initial budget uses `max_model_len=16384`, `max_num_seqs=4`,
`max_num_batched_tokens=4096`, chunked prefill and
`kv_cache_memory_bytes=6442450944`. The fixed scheduler accepts a batch
token limit smaller than context length when chunked prefill is enabled.
The native CLI supports `--kv-cache-memory-bytes`. Its explicit value
overrides KV sizing from `gpu_memory_utilization`, which remains registered
at 0.80. The independent 20 GiB PyTorch allocator cap continues to constrain
model, cache and temporary tensors.
[Scheduler length validation](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/scheduler.py#L448)
· [KV memory CLI](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/engine/arg_utils.py#L1409)
· [Explicit KV sizing semantics](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/cache.py#L386)

The native planner checks whether the selected cache can hold at least one
request at the registered context length. The worker records actual
`num_blocks`, tensor bytes, cache groups, token capacity and maximum-context
concurrency through the native group-aware capacity helper. Tensor bytes
count unique CUDA backing storage. The fixed allocator places multiple
layer views in a shared allocation, so the worker deduplicates storage
addresses. The 6 GiB choice reserves allocator room for prompt-logprob
tensors. Service004 supplies actual startup memory and group-aware cache
capacity measurements. The frozen numerical and concurrency requests
measure temporary tensor use and request execution. A resource failure
retains its original budget, worker phase and cleanup evidence.
[Memory sufficiency check](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/kv_cache_planning.py#L196)
· [Group-aware capacity](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/kv_cache_utils.py#L1141)
· [Native KV configuration](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/kv_cache_interface.py)
· [Shared backing allocation](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/worker/utils.py#L557)

The registered parent must acquire the existing shared GPU lock and consume
the policy-bound 180-second idle ticket before launching vLLM. The actual
GPU worker must verify that ownership and apply the 20 GiB PyTorch allocator
limit before model loading. Worker model and adapter loading receipts,
process identities, shutdown events and process reaping must remain
available in the candidate's private output directory.

The original training source, training policy, model assets, checkpoint and
reload evidence continue to bind the adapter. Serving policy validation uses
the new candidate's policy identity. CPU fixtures establish harness behavior.
The separately frozen runtime plans measure cancellation behavior and
inference performance.

## Registered candidate entry point

The current SFT registration takes the trusted CPU assets, current
single-device policy, selected runtime interpreter, installation environment
and original checkpoint receipt. Run it from the new frozen source root.

```bash
python3 -B -m scripts.career_vllm_service prepare \
  --assets /home/data4/hts/workflow-learning-lab/runtime-remote-001/private-state/career-vllm-20261123-001/model-assets-cpu.json \
  --policy /path/to/new-frozen-root/config/gpu-policy.json \
  --vllm-python /home/data4/hts/workflow-learning-lab/venvs/career-vllm-4090-001/bin/python \
  --runtime-environment /home/data4/hts/workflow-learning-lab/runtime-remote-001/private-state/career-vllm-cuda130-20261123-001/runtime-environment-main-003.json \
  --run-id career-vllm-sft-runtime-001 \
  --port 19002 --gateway-port 19001 --max-runtime-seconds 7200 \
  --adapter-checkpoint /home/data4/hts/workflow-learning-lab/runtime-remote-001/private-state/career-agent-20261121-001/career-9b-sft-002/checkpoints/checkpoint-000050-initial/registration.json \
  --adapter-checkpoint-sha256 0c6bc810efa7e788c90fca510b0eaf587be23d138b5b190807fe1babc30f825f \
  --output /path/to/new-private-state/career-vllm-sft-plan-001.json
```

The default wall budget remains 3600 seconds. Since 2026-11-26, registration
permits positive integer values through the shared `MAX_JOB_SECONDS` limit of
14400. It binds `job_wall_seconds` to `budget.max_runtime_seconds` and the idle
queue job. The original registrations in this report retain their frozen
7200-second leases and source hashes.

The waiter gives queue admission and an admitted job separate bounded waits.
It resets the serving wait once on the durable `dispatching` or `running` receipt,
not on each poll. The independent hard runtime cap does not reset. The GPU idle
policy, allocator limit, and per-request budgets are unchanged. Optional
`--adapter-checkpoint` and `--adapter-checkpoint-sha256` select the original
verified adapter. Original training validation uses the original plan's
bound interpreter and frozen source root. Model byte identity allows a new
CPU software receipt for the same verified model snapshot.

The command returns `plan`, `plan_sha256`, `model_id`, `vllm_argv`,
`upstream_url`, `gateway_url`, `output_directory` and
`source_fingerprint_sha256`.
`enqueue`, `wait` and `execute` each accept `--plan` and `--plan-sha256`.
`execute` owns GPU admission and launches the separately selected
interpreter. The lazy factory exposes
`scripts.career_vllm_worker.CareerVLLMWorker`, which subclasses the fixed
native Worker.

```bash
python3 -B -m scripts.career_vllm_service enqueue \
  --plan /path/to/new-private-state/career-vllm-sft-plan-001.json \
  --plan-sha256 PREPARE_RETURNED_SHA256

python3 -B -m scripts.career_vllm_service wait \
  --plan /path/to/new-private-state/career-vllm-sft-plan-001.json \
  --plan-sha256 PREPARE_RETURNED_SHA256

env WLL_GPU_IDLE_TICKET=/path/to/new-frozen-root/artifacts/gpu-idle-ticket-career-vllm-sft-runtime-001.json \
  python3 -B -m scripts.career_vllm_service execute \
  --plan /path/to/new-private-state/career-vllm-sft-plan-001.json \
  --plan-sha256 PREPARE_RETURNED_SHA256
```

The idle watcher supplies the policy-bound, unused ticket to its registered
`execute` invocation. The parent interpreter recorded during prepare runs
the admission and gateway supervisor. The native API and Worker use
`vllm_python`. `CUDA_VISIBLE_DEVICES` is empty during CPU prepare and runtime
inspection, and becomes the admitted unique GPU UUID in the owned child.

The installation environment JSON binds
`43c8f945ebd243bb9525bf3392bfda45710f550ee6c5cad61842ad3f4bc5b1ef`.
Its schema version is 1. `environment` names the selected venv,
`path_prepend` supplies the venv and CUDA binary directories in order, and
`environment_variables` supplies `CUDA_HOME`, `VLLM_CACHE_ROOT` and
`PYTHONDONTWRITEBYTECODE=1`. The supervisor verifies the registered file,
updates its CPU environment and passes those settings to the native child.
The Worker verifies the inherited variables and PATH prefixes and records
`runtime_environment_sha256`.

The recipe additionally supplies `VLLM_PLUGINS=bitsandbytes`,
`VLLM_WORKER_MULTIPROC_METHOD=spawn`, `VLLM_ENABLE_V1_MULTIPROCESSING=1`,
`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `OMP_NUM_THREADS=2` and
`MKL_NUM_THREADS=2`. Owned launch adds
`WLL_GPU_ALLOCATOR_LIMIT_MIB=20480`, `WLL_GPU9_SHARED=0`, the frozen
`PYTHONPATH`, the ownership receipt path and SHA, and
`PYTORCH_ALLOC_CONF=backend:native,expandable_segments:True`.

The base alias is `qwen35-9b-career-vllm-nf4-001`. The adapter alias appends
`-sft-<checkpoint_sha256>`. The selected SFT alias is
`qwen35-9b-career-vllm-nf4-001-sft-0c6bc810efa7e788c90fca510b0eaf587be23d138b5b190807fe1babc30f825f`.
Its native upstream is `http://127.0.0.1:19002`, and its normal client
endpoint is `http://127.0.0.1:19001/v1/chat/completions`.
Outputs live in the plan's `output_directory`,
which contains `status.json`, `backend.json`, `ownership.json`,
`frontend.json`, `worker-<pid>.json`, `vllm.log` and
`upstream-requests.jsonl`, plus `gateway-health.json`,
`gateway-accounting.json`, `gateway-requests.json` and
`gateway-cleanup.json`.

Readiness requires one matching actual Worker receipt with model loading,
KV initialization and native warmup completed, optional adapter loading
completed, and a successful native `/health` response. The CPU parent then
constructs the existing `VLLMGateway` and loopback server. It freezes the
loading backend, `plan_sha256`, `fingerprint(plan["source_sha256"])` and
`fingerprint(worker_receipt)`. The recipe registers gateway concurrency
four, request deadline 90 seconds, socket timeout five seconds, context
16384 and output cap 1024. The source inventory includes
`wll/vllm_gateway.py` and its streaming request validator.
The parent persists the gateway's complete detached backend, including
its registered `gateway_capabilities`, before admitting requests.
The SFT source inventory also inherits `wll/prompts.py`, `wll/training.py`
and `wll/diagnostics.py` from the original validation entry point. Their
selected source versions belong in the frozen serving snapshot.

Shutdown stops gateway admission, closes active exchanges, shuts down and
closes the HTTP server, joins owned HTTP threads, and persists gateway
accounting and request receipts. Native stop and reaping follow inside the
shared GPU lock. A gateway bind or receipt-persistence failure still runs
native cleanup. Cleanup retains
worker shutdown events, owned process identities, root exit code, forced
termination and reaping status, and checks for remaining owned CUDA PIDs
before releasing the shared GPU lock.

`status.json` records `cleanup_verified`, native process cleanup and
`gateway_cleanup`. The gateway cleanup records `admission_closed`,
`server_thread_joined`, `active_handlers`, `accounting_complete` and hashes
of the final accounting and request files. Native
`worker_shutdown_verified` records an observed Worker shutdown event.
`processes_reaped` records owned process cleanup. The immutable loading backend remains
available for audit after Worker phase receipts advance.

## Fixed chat and numerical request contracts

The fixed chat request defaults use `add_generation_prompt=true` and
`add_special_tokens=false`. The candidate supplies
`--default-chat-template-kwargs '{"enable_thinking":false}'`.
The coordinating client task reports identical complete encoded input ID
sequences for its 127-token and 2048-token synthetic prompts under the old
Transformers 5.17 and new 5.18 tokenizers. Actual prompt usage is checked by
the frozen transport client during GPU measurement.
[Chat request defaults](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/entrypoints/openai/chat_completion/protocol.py)
· [Template default merge](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/renderers/params.py#L117)

The fixed 0.34 completions route accepts integer token IDs and exposes
prompt token IDs and per-position token-keyed prompt logprobs. Numerical
requests use the following shape, with the registered model alias and
the caller's preformatted input ID sequence.

```json
{
  "model": "qwen35-9b-career-vllm-nf4-001",
  "prompt": [123, 456],
  "max_tokens": 1,
  "echo": true,
  "prompt_logprobs": 1,
  "logprobs": 1,
  "return_token_ids": true,
  "return_tokens_as_token_ids": true,
  "temperature": 0,
  "presence_penalty": 0,
  "frequency_penalty": 0,
  "repetition_penalty": 1,
  "add_special_tokens": false
}
```

The server freezes `--logprobs-mode raw_logprobs`. Each completion choice
returns `prompt_logprobs`, `prompt_token_ids` and generated `token_ids`.
Prompt logprobs contain the actual prompt token and the requested top
candidate. JSON token keys are strings. The first prompt position has no
preceding-token probability. The evaluation reader extracts target
probabilities, ranks and argmax from the actual response.
[Completion protocol](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/entrypoints/openai/completion/protocol.py)
· [Completion response construction](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/entrypoints/openai/completion/serving.py#L703)
· [Raw logprobs CLI](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/engine/arg_utils.py#L1017)

The fixed completion protocol file SHA256 is
`771ba0cef175af6da000f5bcced43d1ad24ac8089544f3d16469bf3bdadf28bf`.
Six numerical requests with `max_tokens=1` generate six additional
completion tokens. The cost middleware covers both native completion
routes and retains exact usage for gateway and direct numerical traffic,
including known usage before a failed downstream send. It records request
SHA256, byte counts, response identity, HTTP status, completion state and
durations. Prompt text, token IDs and logprob contents remain in the
caller's private numerical artifacts.

The middleware's first-content time is recorded before its ASGI send.
The frozen benchmark client measures transport TTFT from before the
request to the first nonempty content delta. Its completion contract
requires a finish reason and `[DONE]`, with final usage in the native
usage-only `choices=[]` SSE chunk. The parent schedules the first cold
external request before the selected numerical validation.

Gateway forwards and direct numerical requests both contribute to
`upstream-requests.jsonl`. Aggregate their token cost once from that ledger.
Join gateway `upstream_request_id` to native `response_id` for gateway
admission, rejection, end-to-end timings and transport outcomes.
`backend.cost_ledger` records this relationship. Gateway receipts retain
known usage and explicit unknown usage for interrupted exchanges.

## JSON object request compatibility

The fixed native chat request accepts
`response_format={"type":"json_object"}` and normalizes it to
`StructuredOutputsParams(json_object=True)`. The candidate explicitly
registers `--structured-outputs-config '{"backend":"auto"}'` and validates
that native configuration in the Worker. For this exact request, the fixed
sampling-parameter validator accepts the JSON-object branch through
xgrammar and selects `xgrammar`. The native backend compiles
`{"type":"object"}` into its JSON constraint. Grammar construction is lazy
on a constrained request. Actual constrained generation belongs in the
separately registered runtime validation.
[Native normalization](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/entrypoints/generate/base/protocol.py)
· [Default backend](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/structured_outputs.py#L22)
· [Fixed auto selection](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/sampling_params.py#L1400)
· [JSON object compilation](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/structured_output/backend_xgrammar.py#L151)
· [Native configuration CLI](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/engine/arg_utils.py#L1934)

## Observed IPC startup failure and CPU repair

The first registered 4090 startup,
`career-9b-vllm-qualification-service-001`, failed with `zmq.error.ZMQError`
when its Unix IPC pathname occupied 119 bytes. The installed PyZMQ reports
a 107-byte maximum. The coordinating task reported process cost
68.994558935 seconds, queue exit code one and `cleanup_verified=true`.
The original failed run retains its logs and registration.

The fixed vLLM source exposes `VLLM_RPC_BASE_PATH`, defaulting to
`tempfile.gettempdir()`. `get_open_zmq_ipc_path()` appends a slash and a
36-character UUID. The installed `vllm/envs.py` and
`vllm/utils/network_utils.py` match the fixed official commit byte-for-byte
with SHA256 values
`c0adcef9664b3777ca9f76888f6dfcf842cdab8e63e47a8f4f8f200800087b47`
and `ff0d8853a93c57f34fe30e0765ecb182331f45c12aa0ade17beaa504520cb2cb`.
[Registered RPC variable](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/envs.py#L773)
· [IPC path construction](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/utils/network_utils.py#L175)

The coordinating task reproduced the 119-byte bind failure and a successful
75-byte bind in the existing vLLM 0.34.0 environment with
`CUDA_VISIBLE_DEVICES=""`. Its CPU check took 0.04747016495093703 seconds
and recorded zero model calls. The selected directory is
`/home/hts/.cache/wll-vllm-ipc-main-002`. This review independently checked
its mode 0700 and ownership by the current remote UID 1031.

The new schema-version-one environment record is
`/home/data4/hts/workflow-learning-lab/runtime-remote-001/private-state/career-vllm-20261123-001/runtime-environment-main-002.json`,
SHA256
`5c1c6ce79e37c9e87ea28f7f537ce9454a152a94a1535d686a47073244bdbd78`.
It registers the short directory in `environment_variables.VLLM_RPC_BASE_PATH`
alongside CUDA compiler, cache and PATH settings. The independent CPU bind
receipt is
`/home/data4/hts/workflow-learning-lab/runtime-remote-001/private-state/career-vllm-20261123-001/ipc-path-repair-main-002.json`,
SHA256
`6286f11377f6ebc27531514a23eb1dc5294635c92141f6844499830aff04a04c`.
The receipt binds both the original and new environment identities.

The existing supervisor applies the registered variables before runtime
inspection and child creation. The child inherits them, and the actual
Worker validates every registered value through `read_ownership()`.
The complete backend contains the environment record, its SHA256 and the
configuration. Worker phase receipts contain `runtime_environment_sha256`.
CPU regressions verify these entry points with the RPC setting and with
legacy environment records.

The coordinating task registered retry plan002 with SHA256
`d72fc34e987b8cb812d824f3fdf35930fcc099b591b01df3c3fff63d54d2e22d`
in a new immutable source root. Its service and worker identities are
`e6dae3a3db5287e3add9a6f3ee47307808ecebedc8b91f13e81ff0a66feef73f`
and `33469b361433c30cfd9c7332f74bb59aedf38761b604fe42e5f16a8713fe8bd7`.

## Observed adapter repair and 4090 readiness

Service003 failed in `inspect_loaded_adapter` after base loading, KV
initialization and warmup. The saved `target_modules` list contains nine
projection suffixes. The original inspection mapped those suffixes and
unpacked `name.rsplit(".", 1)`, which raised `ValueError` for an unqualified
name. The coordinating task recorded process elapsed time
132.22255838499404 seconds and queue elapsed time 143.82438945770264 seconds
for this failed run.

The repair reads complete trained module names from the registered
safetensors header and matches them to suffix or full-path configuration
selectors. It applies the existing native rename and packed projection
maps, then validates the complete loaded module set, rank 16 and BF16
tensors. Normal `add_lora` regressions exercise both target formats and
reject missing or extra modules, missing packed tensors, empty tensor
lists, rank drift and FP32 loaded tensors.

Service004 uses Worker source SHA256
`bdf365273e3b2f288f355d5c6dcd58d300ed16582e748e25312a2fbc79387850`.
Its registered plan is
`/home/data4/hts/workflow-learning-lab/runtime-remote-001/private-state/career-agent-20261121-001/vllm-qualification-service-plan-004.json`,
SHA256
`202535299e672e2a665783d3204ea7d3705d30c3bc408bf02ec012f92b1222d0`.
The immutable loading backend is
`/home/data4/hts/workflow-learning-lab/runtime-remote-001/private-state/career-agent-20261121-001/career-9b-vllm-qualification-service-004/backend.json`,
SHA256
`9a813d8662cae63e12181fe3902814ff8c57711da43c6a0b752a3c7703cef01c`.
Read-only inspection confirmed `model_loaded`, `kv_cache_initialized`,
`warmup_completed` and `adapter_loaded` are all true.

| Startup field | Observed value |
| --- | --- |
| Loading elapsed seconds | 72.9953360480722 |
| Native adapter modules | 88 |
| BF16 LoRA tensors | 304 |
| LoRA rank | 16 |
| Allocator limit bytes | 21,474,836,480 |
| Peak reserved bytes | 15,015,608,320 |
| Peak allocated bytes | 14,584,525,824 |
| Registered KV bytes | 6,442,450,944 |
| Actual unique KV storage bytes | 6,436,159,488 |
| Native cache blocks | 341 |
| Native cache token capacity | 174,592 |
| Native capacity helper's 16K-context concurrency | 10.65625 |
| Registered maximum simultaneous sequences | 4 |

The startup backend records FLASH_ATTN FA2 and Triton GDN prefill.
Its original FP32 adapter state identity is
`d1191c6f9d45a621697cb8991ee4f09c5613da8c63881e43f57711d1870045b5`.
The current registered installation environment is
`/home/data4/hts/workflow-learning-lab/runtime-remote-001/private-state/career-vllm-cuda130-20261123-001/runtime-environment-main-003.json`,
SHA256
`78cbfaf5598e78262a6ca122a304c99a26dd222e3c53510f995e34e385b6a763`.
It binds the isolated CUDA 13.0 compiler, FlashInfer sampling workspace,
short private RPC directory and inherited cache settings.

## CPU validation

Focused tests exercise normal prepare/load/queue/wait/execute paths,
original training snapshot and policy identity, new software receipts for
the same model bytes, native Worker cap ordering and phase receipts,
complete BF16 adapter loading, 6 GiB KV configuration, direct numerical
accounting, incremental SSE, the integrated four-client JSON/SSE gateway,
active stream closure, frozen backend identity, inherited installation
environment, gateway failure cleanup and owned CPU subprocess cleanup. CPU doubles
establish harness behavior. The parent owns the separately registered GPU
loading, numerical and load measurements.

The earlier combined focused command passed 335 CPU tests using
gateway source SHA256
`a71453ff3c07bce0286986728aa3e4df34bce95db5198c90a0583500da1e9675`.
Scoped Ruff passed. The source inventory's 37 vLLM paths and four plugin
paths exist in their fixed official commits.

After the IPC configuration repair, the service and worker suites passed
103 CPU tests in 20.66 seconds. These include all three four-client gateway
and owned-cleanup parameters, environment application before runtime
inspection, actual CPU child environment receipts, the frozen backend
environment, RPC-setting drift rejection and Worker rejection of a missing
or mismatched RPC value. The normal prepare/load path also accepts legacy
schema-version-one environment records. CPU test doubles establish the
supervisor and Worker validation behavior.

After the adapter-name repair, the service and Worker suites passed
113 CPU tests in 22.89 seconds, and scoped Ruff passed. The real checkpoint
CPU check used vLLM 0.34's `LoRAModel.from_local_checkpoint` with
`device="cpu"` and BF16 conversion, its actual model rename mapper and
`PackedLoRALayerWeights.pack`. It loaded 304 FP32 source tensors across
152 source modules and verified 88 packed native modules and 304 BF16
loaded tensors in 11.740072204964235 seconds. A manager facade returned the
actual CPU-loaded LoRAModel to the inspection function. Missing native
modules and an FP32 loaded tensor were rejected.

The CPU probe sets `PIN_MEMORY=False` within its process. An earlier native
CPU-reader attempt failed during pinned allocation with `RuntimeError`
and message `No CUDA GPUs are available`. The receipt represents that
attempt's elapsed time with `null`. The successful check records empty CUDA
visibility, `cuda_initialized=false`, zero model calls and zero GPU jobs.
The checkpoint configuration and weights had identical before/after SHA256
values.

The CPU receipt is
`/home/data4/hts/workflow-learning-lab/runtime-remote-001/private-state/career-vllm-20261123-001/worker-adapter-repair-004/receipt.json`,
SHA256
`45aa68aaf1383374b0c64801888f2eb04ddabe8a5fc5561abdded6cdaaaad8de`.
Its local copy is
`/home/dianrobot/workflowlearninglab/output/career-strengthening-20261122-001/vllm-cpu-environment/worker-adapter-repair-004/receipt.json`.
Both copies are byte-for-byte identical, with file mode 0600 and directory
mode 0700. The receipt binds the checkpoint files, Worker and test sources,
CPU runtime environment, completed checks and service004 plan reference.

```bash
python3 -m pytest tests/test_career_vllm_service.py \
  tests/test_career_vllm_worker.py tests/test_career_9b_pilot.py \
  tests/test_vllm_gateway.py -q

python3 -m ruff check scripts/career_vllm_service.py \
  scripts/career_vllm_worker.py tests/test_career_vllm_service.py \
  tests/test_career_vllm_worker.py
```

## Pending runtime measurements

The coordinating task froze its runtime and actor plans before dispatching
the first cold external request. Those plans measure numerical agreement
on the preselected training histories, cold/warm HTTP behavior, concurrency
loads and workflow attempts. Request completion, token usage, temporary
allocator peaks, cancellation and final cleanup belong to their registered
runtime receipts. Startup readiness and CPU adapter coverage establish
loading and validation behavior.

## Incremental qualification on 2026-11-25

The new qualification uses the same original rank-16 adapter and independently
registered current GPU mapping. Its 32 training/development first attempts all
finished with complete scoring and zero infrastructure unknowns. The v2 control
passed 8/8 training and 7/8 development tasks; the combined v3 public checklist
and JSON-object candidate passed 8/8 and 5/8. Development false completion counts
were one and three. The candidate failed its predeclared development acceptance
and is not the recommended actor profile. These reused development tasks do not
provide a fresh held-out estimate.

The new service was stopped after a controller-side performance-registration
key error. Native and gateway cleanup were verified, and its observed model
process time was 1298.4264 seconds. The previously frozen performance workload
was not executed by that controller; its follow-up must use the CLI's returned
`sha256`, not the benchmark-plan command's different `plan_sha256` field.
Completed first-attempt results remain unchanged.

The CLI interruption handler now ignores subsequent SIGTERM/SIGINT after the
first interruption enters cleanup. Real CPU subprocess regressions reproduced
both interrupted-cleanup exit codes before repair and completed process reaping
after repair. This closes a reachable defect; it does not prove that repeated
signals caused the older service004's incomplete cleanup.

The new training entry also permits rank 8 / alpha 16. Independent review found
that the Worker inspector still required rank 16. The inspector now compares
native rank to the bound adapter configuration and retains the registered
`max_lora_rank=16` capacity check. Both full-path and suffix-name adapters have
normal Worker loading regressions for rank 8 and 16; wrong rank, capacity, module
coverage and BF16 conversion remain rejected. The expanded supervisor/Worker
CPU suite passed 119 tests. CPU fixtures verify this contract; actual new
candidate training and serving receipts are recorded separately in
[implementation results](EXECUTION_OPTIMIZATION_2026-11-25.md).
