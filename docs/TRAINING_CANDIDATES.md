# 单卡短程训练候选

`prepare` 现在可以显式登记学习率和 LoRA rank。更新次数沿用现有入口。
每次登记把候选值写入 plan 和 CPU encoding spec，再绑定数据调度、训练加载与
checkpoint。更改候选需要新的 run ID 和输出路径，不修改已有冻结 JSON。

本入口落实 [4090 计划 P3](PROJECT_PLAN_4090_2026-11-21.md#p3-在-4090-上训练工具动作)
列出的短程候选。CPU 回归验证参数传递和恢复契约；不构成候选效果或 GPU 显存测量。

## 参数边界

| 参数 | 默认值 | 支持范围 |
| --- | --- | --- |
| `--learning-rate` | `1e-4` | 有限数值 `1e-4` 或 `5e-5` |
| `--rank` | `16` | 整数 `16` 或 `8` |
| `--updates` | `50` | 整数 `50–100`，包含两端 |
| alpha | `32` | 自动冻结为 `2 × rank`，rank 8 对应 alpha 16 |
| `--max-length` | `2048` | 沿用 `2048/4096` 两个完整上下文桶 |

alpha 与 [混合注意力 helper](../scripts/qwen38_training.py) 的实际行为一致，
没有独立 `--alpha` 参数。非有限数值、布尔值、不支持的档位和更新预算在编码前拒绝。
NF4、BF16 compute、FP32 adapter、microbatch 1、accumulation 8、3% warmup、cosine、
seed 17、语言侧混合注意力投影和 20GiB cap 均不变。不开放更高 rank 或通用超参搜索。

## 新建三个同预算登记

从实际登记、执行位置的项目根目录运行。先把下列占位路径与摘要替换为已核验的输入。
`PYTHON` 必须是 asset receipt 绑定的独立训练环境解释器。`prepare` 的 tokenizer 工作
在禁止可见 CUDA 的 CPU 子进程内执行；导入脚本、查看帮助和 `load_plan` 不导入重依赖。

数据必须是训练 split 的完整 actor-visible 首试动作。使用采集器提供的可信 manifest
SHA；不要通过重写 manifest 纳入 held-out 结果、评分反馈、任务解答或 verifier 内容。
三个候选共用同一份数据、来源、上下文桶、种子和更新预算。示例只登记，不启动 GPU。

```bash
PYTHON=/absolute/path/to/training-env/bin/python
ASSETS=/absolute/path/to/verified-training-assets.json
DATASET=/absolute/path/to/train-actions.jsonl
DATA_MANIFEST=/absolute/path/to/trusted-train-manifest.json
DATA_MANIFEST_SHA256='<collector-supplied-sha256>'
OUTPUT=/absolute/path/to/new-candidate-registrations
RUN_PREFIX=ticket-sft-candidates-001
MAX_LENGTH=4096

common=(
  --assets "$ASSETS"
  --policy "$PWD/config/gpu-policy.json"
  --dataset "$DATASET"
  --data-manifest "$DATA_MANIFEST"
  --data-manifest-sha256 "$DATA_MANIFEST_SHA256"
  --max-length "$MAX_LENGTH"
  --updates 50
  --checkpoint-every 10
  --max-runtime-seconds 7200
)

"$PYTHON" -B -m scripts.career_9b_sft prepare "${common[@]}" \
  --run-id "$RUN_PREFIX-default" --output "$OUTPUT/$RUN_PREFIX-default.json" \
  --learning-rate 1e-4 --rank 16

"$PYTHON" -B -m scripts.career_9b_sft prepare "${common[@]}" \
  --run-id "$RUN_PREFIX-low-lr" --output "$OUTPUT/$RUN_PREFIX-low-lr.json" \
  --learning-rate 5e-5 --rank 16

"$PYTHON" -B -m scripts.career_9b_sft prepare "${common[@]}" \
  --run-id "$RUN_PREFIX-rank8" --output "$OUTPUT/$RUN_PREFIX-rank8.json" \
  --learning-rate 1e-4 --rank 8
```

这些 run ID 和输出目录应当尚不存在。`prepare` 使用排他创建，拒绝覆盖已有登记。
省略两个新参数仍得到旧默认配方。`--updates 100` 或两个候选参数的组合也可登记，
但必须使用新 run ID；比较时保持预先约定的预算，并记录实际 microbatch、token 与成本。

## 检查冻结计划并使用既有准入流程

保存 `prepare` 回显的 `plan_sha256`。可以先用公开加载函数检查 recipe 与调度，
不启动模型或 GPU：

```bash
PLAN="$OUTPUT/$RUN_PREFIX-low-lr.json"
PLAN_SHA256='<prepare-reported-plan-sha256>'

"$PYTHON" -B -c '
import json
import sys
from scripts.career_9b_sft import load_plan
plan, _, _ = load_plan(sys.argv[1], sys.argv[2])
print(json.dumps({"recipe": plan["recipe"], "scheduled_updates": len(plan["schedule"])}))
' "$PLAN" "$PLAN_SHA256"
```

获准运行真实候选后，仍使用原来的 `enqueue`、`wait`、fresh idle ticket 和项目锁。
这两条命令会进入 GPU 作业流程，不能用于纯 CPU 验证：

```bash
"$PYTHON" -B -m scripts.career_9b_sft enqueue \
  --plan "$PLAN" --plan-sha256 "$PLAN_SHA256"
"$PYTHON" -B -m scripts.career_9b_sft wait \
  --plan "$PLAN" --plan-sha256 "$PLAN_SHA256"
```

`wait` 分别限制排队等待和准入后的等待。首次读到属于该队列的 `dispatching`
或 `running` 记录时，准入后的等待额度开始计时一次。晚准入不会提前移除正在运行
作业的心跳。监控器对 GPU 作业执行的硬时限仍使用 plan 中的原值。

`enqueue/execute` 不接受学习率、rank 或更新次数覆盖。训练从 plan 读取 rank 与
学习率，warmup/cosine 使用该 plan 的更新次数。保存时核对 adapter 的 rank、alpha、
dropout 与冻结 recipe；checkpoint 的 recipe SHA、plan SHA、数据游标和来源绑定不变。
不能拿旧候选的 checkpoint 恢复一个新候选。

## 兼容性与未验证项

- plan/checkpoint schema 保持 v1。旧默认 recipe、旧 calibration 与 checkpoint
  绑定继续读取，不重写已有字节。缺少新属性的旧 `prepare(Namespace)` 调用保留默认值。
- 来源绑定继续严格执行。真实旧 plan 仍须使用其登记的 source snapshot 与软件环境；
  当前脚本变更会使旧 source SHA 不匹配，不能靠修改旧 JSON 绕过。新候选在新源码上登记。
- 校准选择仍仅使用训练历史与目标 token；本改动不读取开发或测试结果，不改 exporter。
- 允许 rank 8 不代表已完成该候选的真实 20GiB 显存、训练信号、fresh NF4 reload 或独立
  工作流评测。每个候选的失败、恢复、加载、生成和验证成本须保留；本改动不选择赢家。

本地契约检查只运行对应文件：

```bash
python3 -m pytest -q tests/test_career_9b_sft.py
python3 -m ruff check scripts/career_9b_sft.py tests/test_career_9b_sft.py
```
