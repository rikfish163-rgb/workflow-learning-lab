# CUDA toolchain repair, 2026-11-23

The isolated CUDA 13.0 toolchain compiled the three actual FlashInfer sampling
sources for SM89 and linked `sampling.so` successfully. The complete build took
133.435 seconds. The frozen runtime's `read_runtime_environment` accepted the new
launch configuration. GPU sampling qualification is pending in the parent task.

## Completed configuration

The toolchain target is on SSH host `4090`.

```text
/home/data4/hts/workflow-learning-lab/toolchains/cuda-13.0-vllm-002
```

| Component | Fixed version |
| --- | --- |
| nvidia-cuda-nvcc | 13.0.88 |
| nvidia-cuda-crt | 13.0.88 |
| nvidia-nvvm | 13.0.88 |
| nvidia-cuda-runtime | 13.0.96 |
| nvidia-curand | 10.4.0.35 |

The layout includes `lib64 -> lib` and
`lib/libcudart.so -> libcudart.so.13`, which satisfy the recorded FlashInfer link
command. Package releases, wheel URLs, SHA256 values and both pip reports are
recorded in the private registration. [NVCC release metadata](https://pypi.org/pypi/nvidia-cuda-nvcc/13.0.88/json) · [cuRAND release metadata](https://pypi.org/pypi/nvidia-curand/10.4.0.35/json)

The launch configuration inherits main002's interpreter, RPC setting and vLLM
cache setting. It selects the new `CUDA_HOME`, compiler PATH and a separate
FlashInfer workspace.

```text
/home/data4/hts/workflow-learning-lab/runtime-remote-001/private-state/career-vllm-cuda130-20261123-001/runtime-environment-main-003.json
```

Its SHA256 is
`78cbfaf5598e78262a6ca122a304c99a26dd222e3c53510f995e34e385b6a763`.

The completed sampling cache is available at the following path. Both CPU
installation attempts and both complete-module build attempts have ended.

```text
/home/data4/hts/workflow-learning-lab/runtime-remote-001/private-state/career-vllm-cuda130-20261123-001/flashinfer-workspace-002/.cache/flashinfer/0.7.3/89/cached_ops/sampling
```

## Reproduced failure and repair

Run002 used NVCC, CRT and NVVM 13.5.37 with runtime 13.0.96 headers.
`CUDA_VERSION` and `CUDART_VERSION` were both 13000. FlashInfer's vendored CCCL
was 3.6.0. The separately installed NVIDIA CCCL package was 13.3.5.0.6 and
contained CCCL 3.5.0.

The vendored `cuda_toolkit.h` checks compiler and runtime-header major and minor
versions. A minimal SM89 compilation reproduced its line-41 incompatibility
error in 0.790 seconds. The same probe compiled successfully with NVCC 13.0.88
and runtime 13.0.96 in 3.067 seconds.

The first four-package target, `cuda-13.0-vllm-001`, then failed the actual
sampling build because `curand.h` was absent. That build exited 1 after
0.615 seconds. The second target installed all five fixed packages together,
using the original environment's cuRAND 10.4.0.35 release. The package target
and failed attempt receipts have their own recorded identities.

## Actual compilation evidence

The new Ninja file matches run002's file after replacing CUDA_HOME and output
paths. Compiler flags and source files match, including
`-gencode=arch=compute_89,code=sm_89`. The CCCL compatibility guard is enabled.

| Build output | Ninja elapsed seconds |
| --- | --- |
| `csrc_sampling.cuda.o` | 87.681 |
| `csrc_renorm.cuda.o` | 33.541 |
| `csrc_flashinfer_sampling_binding.cuda.o` | 12.062 |
| `sampling.so` | 0.128 |

The shared library SHA256 is
`8ae0a5fc5e1e009fd20431b491de68ce27f6a4919e1de20e93eb3fe57efc7722`.
Static ELF inspection confirmed its `libcudart.so.13` dependency.

The final audit verified 189 toolchain manifest entries covering 399,488,856
regular-file bytes and 1,436 actual compilation dependencies. Runtime and
cuRAND headers match the corresponding original-environment files by SHA256.
The dependency records use the new target's CUDA headers.

## Receipts and cost

Private receipts are under
`/home/data4/hts/workflow-learning-lab/runtime-remote-001/private-state/career-vllm-cuda130-20261123-001`.

| Receipt | SHA256 |
| --- | --- |
| `toolchain-registration-003.json` | `5544769e0917d749fb851d687b1abcdf554b6036ff703c2b30fb35d456d09700` |
| `cpu-toolchain-validation-003.json` | `a97ea180f9d41a30c052d588869fee4391304967e6ffb04122cc8506f1591c58` |
| `toolchain-files-002.json` | `9fa118dce229a8d9878da96fee68dff129427ab92117f69a572202cb33e43bac` |

The registration includes both installation reports, exact wheel provenance,
all timed-stage receipts, the dependency inventory and object hashes.

- Two installation attempts succeeded. The second reused every wheel.
- One expected old-toolchain probe failure and one missing-header build failure
  are included in the accounting.
- Timed-stage elapsed seconds sum to 159.416. Their recorded CPU measurements
  sum to 142.129 seconds.
- The successful module build used 130.386 CPU seconds and reached a maximum
  child-process RSS of 965,396 KiB, or 942.77 MiB.
- Pip logs account for 99,120,033 downloaded wheel bytes and 163,151,555 reused
  cache bytes.
- These totals cover the recorded install, probe, compile and final-validation
  stages. Earlier discovery queries, package-metadata network bytes and service
  launch overhead have separate scope. Installation receipts additionally
  retain their runner-process CPU measurements.

## Source identity and pending qualification

The CPU validator imported the frozen service's configuration reader.
`torch`, `vllm` and `flashinfer` were absent from its imported modules. All CPU
commands used an empty `CUDA_VISIBLE_DEVICES`. The objects and shared library
were inspected as files.

All 26 registered runtime source files matched their plan hashes. The model
assets receipt, main002 configuration, frozen SFT source, SFT plan002 and
checkpoint50 registration matched their supplied identities.

Schema version 1 binds the launch configuration and paths. The separate
toolchain registration captures package, source and artifact content hashes.
The FlashInfer workspace is a runtime cache with a recorded CPU snapshot.
GPU startup, additional JIT compilation, sampling behavior and qualification
cost require the parent task's subsequent runtime receipts.
