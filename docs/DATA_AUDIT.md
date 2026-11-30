# 训练数据审计

`scripts/audit_career_data.py` 提供训练专用 SFT 导出的只读审计入口。
它核对 manifest、冻结源文件、重放凭据、训练登记与 token 编码，
输出 JSON 聚合结果。结果中的 `status`、`checks`、`failed_checks` 和
`unverified_checks` 说明已执行检查的结果和证据覆盖范围。

本审计描述数据与凭据的一致性。CPU 工单夹具验证审计程序和 exporter 的执行链路。
真实模型的训练效果与独立场景首试迁移需要各自的实验结果。

## 入口

基础审计读取 `rows.jsonl` 同目录的 `data-manifest.json`、
`replay-proof.json` 和可用的 `replay-evidence.json`。
`--rows` 同时接受导出目录。
manifest 中可访问的源运行目录和 GPU 服务凭据会自动参与核验。

```bash
python3 -m scripts.audit_career_data \
  --rows /private/export/rows.jsonl \
  --manifest-sha256 MANIFEST_FILE_SHA256
```

完整的 suite 绑定审计同时提供采集前冻结的 split 与环境注册。
源文件移动后，可以通过 `--source-run` 和 `--gpu-receipt` 指定本地副本。

```bash
python3 -m scripts.audit_career_data \
  --rows /private/export \
  --source-run /private/collection \
  --split-manifest /private/collection-split.json \
  --environment-registration /private/ticket-suite.json \
  --gpu-receipt /private/source-service-receipt.json \
  --training-plan /private/sft-plan.json \
  --training-plan-sha256 TRAINING_PLAN_FILE_SHA256 \
  --tokenizer-path /local/tokenizer
```

已有编码和逐行核算回执可直接在 CPU 上审计。
`encoding-audit` 使用 `scripts.career_9b_sft.encode_rows` 生成的逐行核算格式。
训练 plan 提供时，审计从其登记路径读取编码、audit 与 encoding spec，
并验证这些文件的摘要。

```bash
python3 -m scripts.audit_career_data \
  --rows /private/export \
  --encoded /private/prepared/encoded.jsonl \
  --encoding-audit /private/prepared/audit.json \
  --max-length 4096
```

添加 `--tokenizer-path /local/tokenizer` 可重编码并逐数组核对已有编码。

退出码 `0` 表示提供证据对应的检查通过，`1` 表示审计发现语义或一致性错误，
`2` 表示参数、文件、JSON 或可选依赖无法使用。
CLI 的失败输出采用固定检查名称，避免异常消息携带源内容。
输出写入标准输出，输入文件保持只读。

## Python 函数契约

```python
def audit_export(
    rows_path,
    manifest_path=None,
    *,
    manifest_sha256=None,
    replay_proof_path=None,
    replay_evidence_path=None,
    source_run=None,
    split_manifest_path=None,
    environment_registration_path=None,
    gpu_receipt_path=None,
    training_plan_path=None,
    training_plan_sha256=None,
    encoded_path=None,
    encoding_audit_path=None,
    tokenizer_path=None,
    tokenizer=None,
    max_length=None,
) -> dict:
    ...
```

路径参数接受 `str` 或 `pathlib.Path`。
`tokenizer` 接受已有实例，`tokenizer_path` 接受本地 tokenizer 目录。
两者选择其一。目录加载使用 `local_files_only=True`、
`trust_remote_code=False`，在明确要求 token 重编码时才导入 Transformers。
常规导入、CLI 帮助和已有编码的检查使用标准库及仓库核心模块。

`max_length=None` 在独立重编码时检查完整序列。
训练 plan 或编码 audit 存在时采用其登记长度，
显式长度需要与登记值一致。函数返回可 JSON 序列化的字典。
输入文件或 JSON 错误可抛出 `OSError`、`ValueError`，
语义错误保存在返回值的 `failed_checks`。

```python
from scripts.audit_career_data import audit_export

result = audit_export(
    "/private/export",
    tokenizer_path="/local/tokenizer",
    max_length=4096,
)
```

## 检查与聚合指标

| 范围 | 检查和输出 |
| --- | --- |
| 训练边界 | 复用 `validate_dataset`，验证数据摘要、场景互斥、训练角色、成功首试 provenance、完整历史结构及 episode/action 唯一身份 |
| Actor 内容 | 核对公开 ticket 系统提示与 supervisor 字段，检查整个历史中的结构化 goal、assertion、solution、feedback 和 verifier 内容，验证目标工具及参数字段 |
| 场景覆盖 | 已允许训练场景数、实际场景数、计划场景及任务数、计划 task/seed 对数、每场景行数与 episode 数分布 |
| 来源覆盖 | 模型、backend、采集 plan、文档引用来源的基数，来源标识仅用于内部计数 |
| Episode 覆盖 | manifest episode 数、包含训练行的 episode 数、无训练行的 provenance 数、不同任务与 task/seed 对数、每 episode 行数分布 |
| 动作覆盖 | 原始行的公开工具目标计数、不同工具数、规范化 JSON 动作基数、无法解析或不支持的目标数 |
| 完整行重复 | 对完整、有序的 `(role, content)` 历史和最终目标进行精确比较，报告不同完整行数、重复组数、组内行数和额外重复行数 |
| 重复目标文本 | 单独比较最终目标的原始文本，保留空白差异，报告相同的计数项 |
| Token 分布 | 完整、保留、超长行各自的 input、prompt、supervised token 数，包含 count、total、minimum、maximum、mean、p50、p90、p95、p99 |
| Mask | 每行数组长度、整数 token、单位 attention、历史屏蔽、连续目标后缀、label/token 相等和 `labels[1:]` 中的正数因果监督 |
| 重放凭据 | 源 episode 与 replay attempt 覆盖、观察计数和一致性、独立成功、零模型生成、完整关闭与清理、逐次执行/验证事件和成本 |
| 成本 | 保留全部源采集任务的分母，核对失败、基础设施错误、生成、验证、重放动作、工具调用、关闭和清理耗时 |

分位数采用 nearest-rank 定义，位置为 `ceil(q * N)`。
空分组的总量为 `0`，位置统计为 `null`。
因果 supervised token 数包含 tokenizer 模板的目标结束 token。

`full_history_and_target.excess_rows` 等于全部行数减去不同完整行数。
`repeated_target_text.excess_rows` 等于全部行数减去不同目标文本数。
`repeated_target_distinct_context_excess_rows` 等于不同完整行数减去不同目标文本数，
表示在去掉完整重复之后，同一目标仍出现于多个上下文的数量。
不同 episode 的序列化摘要可以包含相同历史，因此同时报告 task/seed 身份和内容重复。

文档引用计数兼容原始工具响应和 `observation-references-v1` 的编号 `value` 响应。
`observation_ref` 不增加来源身份，多个训练行中的相同来源也只计一次。

输出仅含固定字段、数值、布尔状态、检查名称及公开工具名称。
原始 instruction、action、observation、source 路径、模型标识、
episode 摘要和引用文本留在输入侧。成本输出也采用固定字段白名单，
任意 receipt 标签和字典键不会进入聚合结果。

## 冻结、旧导出与 suite 子集

源 plan 的协议 fingerprint 与源文件的 SHA-256 分别核验。
源文件集合使用 exporter 的 `RUN_FILES`，
manifest、proof 与 evidence 的 source identity 和 evidence 文件摘要需要一致。
可访问的源 episode 通过同一 `export_first_attempt_examples` 重建，
每个导出行的完整历史和目标都需要匹配其冻结源身份。
已观察错误对应的目标可以被 exporter 排除，后续历史仍包含该错误。

平面 split 中的任务列表与种子需要匹配实际采集 plan。
带 `suite_sha256` 的 split 还绑定环境注册的协议 fingerprint，
核对训练、开发、测试的场景角色及训练任务/种子成员关系。
环境注册文件通过 manifest 的文件 SHA-256 绑定。
审计读取冻结注册中的角色与摘要。
`controller_goals_sha256` 保留为不透明摘要。

当前冻结 suite 有八个训练场景、96 个训练任务。
预先选择每个训练场景前六个变体的采集 plan 包含 48 个任务。
审计同时保留 96 任务的冻结角色范围、48 任务的采集范围和成功 episode 的导出范围。
源失败与基础设施成本继续使用采集范围的分母。
不同分区可以使用相同种子，场景成员关系负责分区边界。
导出行数和每个场景的成功行数由实际运行决定。

原格式的 40 行导出可以缺少后加的 `source_identity` 和详细
`replay-evidence.json`。可用的旧 proof、provenance 和成本仍接受检查，
缺失的详细证据通过 `null` 和 `unverified_checks` 呈现。
声明了 `replay_evidence_sha256` 的导出必须提供对应文件并通过摘要核验。
审计不设固定行数或完整 suite 覆盖门槛。

## Token 证据范围

| 输入证据 | 能验证的范围 |
| --- | --- |
| 原始行与 manifest | 训练结构、内容边界及多样性，token 数和 mask 状态为未验证 |
| 已有 encoded 行 | 对每个已有行测量长度和因果目标数，验证 mask 结构 |
| encoded 与 encoding audit | 额外核对每个 source row 的索引、摘要、长度、监督数、保留顺序和汇总；prefix equality 保留为 receipt attestation |
| tokenizer 与原始行 | 每个完整原始行在长度筛选前完成因果 mask 和 `enable_thinking=False` prefix 检查 |
| tokenizer 与已有编码 | 额外逐数组核对已有编码与重编码结果，并核对编码 receipt |

`diversity.actions.public_tool_counts` 统计原始行中的公开工具目标。
`diversity.actions.public_tool_length_selection` 为这些工具报告 `kept_rows` 和
`skipped_overlength_rows`。某工具的目标全部超长时，其条目中的 `kept_rows` 为 `0`。
`min_context_tokens_for_one_row` 和 `min_context_tokens_for_all_rows` 分别给出
至少保留一行和保留全部原始行所需的最小长度。它们是该工具所有观测行（含超长行）
完整模板输入长度的最小值和最大值，包含目标动作及模板结束 token；等于上限时保留。
未观测到的工具没有条目。这两个阈值不是推理侧的提示长度，也不估算 GPU 显存。
`diversity.scenarios.length_selection` 使用 `kept_rows` 和 `skipped_overlength_rows`
报告原始行中每个场景族的计数。
列表按保留行数、超长行数排序，省略场景标识。

两项长度筛选统计来自通过核对的逐行编码回执，或成功的 tokenizer 重编码。
仅提供原始行或仅提供 encoded 行时，两项均为 `null`。
`tokens.measurement_source` 标明统计来源。已有编码的核对结果见
`checks.encoding_accounting` 和 `checks.encoded_source_alignment`。

历史业务采集 `train-007` 的逐行回执在 4,096 token 上限保留了 75/132 行。
工单读取、写入和读回目标分别保留 0/8、0/3、0/3。
该业务导出可核对编码计数和 mask。完整来源审计使用
`export_career_sft` 的 supervisor 和重放凭据契约，因此该历史业务包仍会报告
`actor_content_boundary`、`replay_proof_readable` 和 `replay_evidence_pin` 失败。
[历史采集聚合](../evidence/business-ticket-train-007.json)

筛选原因可以在训练分区上定位。先核对逐行编码回执或用冻结 tokenizer 重编码，
再对照每类工具的原始行数与实际保留量。上调长度前还需单独核验目标 GPU 的
训练显存和成本。即便多保留了监督目标，是否改善工作流首次成功率仍需另做对照。

没有可用的完整 token 证据时，`all_raw_causal_targets` 为 `null`。
已有编码缺失的超长行仍需要 tokenizer 重编码才能验证其 mask。
全体行超长时，报告会保留所有原始行的 token 分布和零保留行计数。
模板或 prefix 错误会使重编码检查失败。
`status=passed` 需要结合 `unverified_checks` 和 token 证据范围解读。

## CPU 回归：晚段工具监督

```bash
python3 -m pytest -q tests/test_prepare_business_training.py::test_actor_observation_references_retain_late_train_targets_at_4096
```

用同一条合成训练轨迹和确定性的字节 tokenizer，对比原始与引用化历史的完整行编码。
在 4,096 token 的训练上限下，原始历史保留 3/7 行，引用化后保留 6/7 行。
晚段 `ticket_get`、`ticket_update`、`ticket_readback` 目标各从 0/1 变为 1/1。
最后的 `finish` 仍超长：它之前的唯一读回观察完整保留，没有靠截断过关。
测试逐项核对保留行的目标 token 不变，且整个前缀都被 mask。
这是对实际行导出与编码逻辑的夹具回归，不是 Qwen tokenizer 测量、对 `train-007`
的重新编码，也不代表模型效果提升。

## 测试

```bash
python3 -m pytest tests/test_audit_career_data.py
python3 -m pytest
python3 -m ruff check .
```

2026-11-22 的验证结果如下。

- 目标审计测试通过 55 项。
- 仓库级 pytest 通过 1811 项，跳过 102 项。
- 仓库级 Ruff 检查通过。

目标测试通过真实 exporter 与固定 ticket 子进程构造 CPU 夹具，
覆盖 manifest 和摘要修改、训练边界、重放凭据与成本、
独立种子 episode 的完整内容重复、重复目标文本、逐行 mask、
编码核算、精确长度边界、超长行、suite 子集、训练登记和只读 CLI。
兼容性测试从实际 exporter 夹具派生 40 行旧结构样本。

## 尚未验证的事项

- 当前工作区未提供历史 40 行真实模型导出的完整原始文件。
  旧结构兼容性以派生 CPU 夹具验证，历史实测值仍由原实验记录负责。
- `splits_frozen_before_collection` 的布尔值与文件绑定提供冻结 attestation。
  冻结先于采集的时间顺序需要独立的登记历史。
- 对任意自由文本的 verifier 来源判断需要可信采集过程。
  结构化字段检查和冻结源一致性覆盖可见边界，receipt 缺失时保持对应检查未验证。
- tokenizer 检查验证登记的非 thinking 编码合同。
  当前运行服务的完整请求格式和 tokenizer 配置需要服务侧证据。
- collection 的 `raw_response` 与执行 `action` 可能因清除格式标记而不同。
  报告单列选中 episode 的历史步骤差异数，供核查采集历史与导出历史的关系。
- dispatch、wrapper execution、validation 与 GPU 服务时间可以覆盖同一段工作。
  成本字段保留各自计量范围。
