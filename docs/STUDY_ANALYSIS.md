# 冻结四臂首试分析

`wll.study_analysis` 从冻结 master、benchmark 计划和已校验日志生成四臂聚合报告。
测试分区包含四个独立场景族、12 个任务和种子 17、29，因此每臂计划 24 次，
四臂共 96 次。缺失、传输失败、中断和未提交结果都占用原计划分母。
CPU fixtures 的输出标记为 `harness_only`。真实模型结果沿用源报告的证据范围。

| 臂 | 模型参数 | 工作流记忆 |
| --- | --- | --- |
| A | base | off |
| B | base | on |
| C | adapter | off |
| D | adapter | on |

## 冻结与函数入口

master 的 schema 为 `wll-study-comparison-v1`，字段固定如下。

| 字段 | 内容 |
| --- | --- |
| `schema_version` | master 协议版本 |
| `suite_sha256` | 已冻结 suite 的 JSON fingerprint |
| `partition` | `train`、`dev` 或 `test` |
| `task_ids` | 冻结顺序的任务标识 |
| `scenario_ids` | 冻结顺序的场景族标识 |
| `seeds` | 冻结顺序的执行种子 |
| `budget` | benchmark 的完整生成预算 |
| `environment_id` | 四臂共同的执行环境身份 |
| `arms` | A/B/C/D 的登记 |

每个臂包含 `model_id`、`model_factor`、`memory_factor`、
`benchmark_plan_sha256` 和 `expected_backend`。
A/B、C/D 的 `model_id` 和真实模型 `expected_backend` 完全相等。
参数对照的服务、adapter 和后端登记可以不同。

记忆身份由臂计划的 SHA 绑定。B/D 的计划顶层包含
`workflow_memory={"bank_sha256": ..., "registration": ...}`，二者使用同一个 bank SHA。
A/C 的该字段省略或为 `null`。episode 的 `experience_id` 对应 bank SHA 或 `null`。
记忆登记与真实模型后端分别由各自的计划字段绑定。

`freeze_comparison(path, comparison, *, plans=None, suite=None)` 验证并独占创建
权限为 `0600` 的 master 文件，返回 `wll.protocol.fingerprint` 使用的 JSON SHA。
`plans` 接受 A/B/C/D 到计划对象或 JSON 文件路径的映射。
`suite` 接受 suite 对象或 JSON 文件路径。
提供这些输入时，冻结过程同时检查计划身份、分区、预算、环境与共享记忆 bank。
冻结调用只读取登记材料。

`analyze_comparison(path, expected_sha, runs, *, suite=None)` 返回
schema 为 `wll-study-analysis-v1` 的 JSON 可序列化字典。
`runs` 为臂名到独立 benchmark 运行目录的映射。
缺省臂和显式 `None` 生成未知结果与不可用成本。已提供的目录需要存在。
提供 suite 时，还检查场景分区互斥、计划顺序与公开任务元数据 SHA。

下面的示例使用本机私有登记和运行目录。实际 benchmark 执行位于主 CLI。

```python
import json
from pathlib import Path

from wll.protocol import fingerprint
from wll.study_analysis import ARMS, COMPARISON_VERSION, analyze_comparison, freeze_comparison

suite = json.loads(Path("private-state/suite.json").read_text())
plans = {
    name: json.loads(Path(f"private-state/plan-{name}.json").read_text())
    for name in ARMS
}
selected = suite["partitions"]["test"]
comparison = {
    "schema_version": COMPARISON_VERSION,
    "suite_sha256": fingerprint(suite),
    "partition": "test",
    "task_ids": selected["task_ids"],
    "scenario_ids": selected["scenario_ids"],
    "seeds": selected["seeds"],
    "budget": plans["A"]["budget"],
    "environment_id": suite["environment_id"],
    "arms": {
        name: {
            "model_id": plan["model_id"],
            "model_factor": ARMS[name][0],
            "memory_factor": ARMS[name][1],
            "benchmark_plan_sha256": fingerprint(plan),
            "expected_backend": plan["expected_backend"],
        }
        for name, plan in plans.items()
    },
}
master_path = Path("private-state/comparison.json")
comparison_sha = freeze_comparison(master_path, comparison, plans=plans, suite=suite)

# 在运行各臂 benchmark 后分析。
runs = {name: Path(f"output/independent-{name}") for name in ARMS}
report = analyze_comparison(master_path, comparison_sha, runs, suite=suite)
```

主 CLI 的正常命令入口为 `comparison-freeze` 和 `comparison-report`。
`plans.json` 为 A/B/C/D 到计划文件路径的 JSON 映射，
`runs.json` 为 A/B/C/D 到运行目录的 JSON 映射。

```bash
python3 -m wll.cli comparison-freeze \
  --spec private-state/comparison-spec.json \
  --plans-file private-state/plans.json \
  --suite private-state/suite.json \
  --output private-state/comparison.json

python3 -m wll.cli comparison-report \
  --comparison private-state/comparison.json \
  --comparison-sha256 COMPARISON_SHA256 \
  --runs-file private-state/runs.json \
  --suite private-state/suite.json \
  --output output/comparison-report.json
```

`validate_comparison` 可用于纯配置检查。`wilson_interval(successes, trials, *,
confidence=0.95)` 返回 Wilson 区间，无观察时返回 `None`。
`discordant_binomial_test(helped, harmed)` 返回精确双侧 discordant 二项检验 p 值。
模块仅使用标准库与项目现有 core。

## 源数据与记忆配对校验

分析首先调用 `wll.benchmark.report_benchmark` 重算源报告。
benchmark 负责日志顺序、种子、生成预算、模型后端、score 与 episode SHA、
执行关闭及各类调用成本的校验。分析再核对源计划与 master 的绑定，
检查首试 branch、零 replay 和记忆身份，并将提交的 attempt 与重算计数对应。
已保存的 `report.json` 中有值的结果与成本字段需要与重算值相符。
旧快照缺少的新字段由日志重算。中断运行可以没有保存的报告。

日志 v1/v2/v3/v4 可由 benchmark 读取。
训练校准计划继续保留 `baseline_calibration` 语义和训练分区。
dev/test 分析要求源计划用途为 `first_attempt_comparison`。
比较报告的 `calibration_gate.status` 为 `not_applicable`。
通过训练校准门槛不能建立留出迁移结果。

`memory_prefix_checks` 对 B−A 和 D−C 逐对检查首次
`memory_lookup_returned.candidate_ids` 非空的查找。
首次候选必须发生在已有公开错误观察之后。
在 `generation_index=g` 处触发时，前缀包括索引 `0` 到 `g−1` 的动作与观察。
两个独立运行的这些值逐步完全相等才能获得 `matched`。
检查只读取执行侧公开动作和观察。

每对记录 `pair_index`、`first_trigger_generation_index`、
`checked_prefix_steps`、`status` 和首个不相等步骤。
`pair_index` 和步骤索引从 0 开始，对应 master 的任务外层、种子内层顺序。
状态包括 `matched`、`mismatch`、`not_triggered`、`unavailable` 和 `invalid_trigger`。
完整结束且所有记忆查找均已返回、候选始终为空时记录 `not_triggered`。
候选前缀缺失或查找尚未返回时记录 `unavailable`。

`valid_arm_comparison` 使用有完整结果且状态为 `matched` 或 `not_triggered` 的配对。
`triggered_matched_comparison` 使用有完整结果且状态为 `matched` 的配对。
两者都显示完整的 `scheduled_pairs`、`outcome_complete_pairs`、
`n_pairs`、`excluded_complete_pairs`、`unknown_outcome_pairs` 和有效 `scenario_count`。
`memory_valid_factorial` 要求四臂结果完整且两个记忆对照均满足相应前缀条件。
四臂成绩、原始 complete-case 对照和全部成本按源记录进入报告。

## 分母、区间与成本覆盖

臂级报告包含原计划 `scheduled`、已观察尝试、完整验证结果、成功、
已知失败、基础设施错误、中断、未启动和未知结果。
`false_completion_count` 和 `model_reported_complete` 直接采用 benchmark
从已提交验证 episode 重算的计数。缺失整臂时这两个字段为 `None`，
旧快照缺少字段时由日志重算。
缺少整个源目录时，实际 `attempted`、`unstarted` 等计数为 `None`，
`unobserved_attempts` 保留完整计划数量。

有未知结果时，`success_rate_all_scheduled` 为 `None`。
`success_bounds_all_scheduled` 为
`[successes / scheduled, (successes + unknown_outcomes) / scheduled]`。
`success_rate_completed_only` 使用有完整验证结果的分母。
配对差值使用两臂都已验证的 complete cases，同时显示原计划配对数和未知配对数。
`delta_bounds_all_scheduled` 在原计划分母上计算未知结果允许的差值范围。

Wilson 区间用于尝试比例。完整计划含未知结果时，完整计划 Wilson 区间为空。
`success_bounds_all_scheduled_wilson_envelope_ci95` 使用成功上下界分别对应的
Wilson 外侧端点，描述未知结果允许的比例区间范围。
discordant 检验在完整验证配对中计算
`2 × P[Binomial(helped + harmed, 0.5) ≤ min(helped, harmed)]`，上限为 1。
有完整配对且没有 discordant 时 p 值为 1，没有完整配对时 p 值为空。

场景聚类 bootstrap 固定为 2,000 次、统计种子 0。
这是分析 schema 的固定方法。执行种子仍由 master 冻结。
每次重采样完整场景族，保留该场景内的任务、种子和配对关系。
报告包括臂成功率、配对差值、四臂参数主效应、记忆主效应与交互的聚类区间，
并报告有效场景数与 `bootstrap_degenerate`。
`scenarios` 按 master 的场景顺序使用从 1 开始的 `scenario_index`。
`scenario_macro` 对有观察的场景等权计算，并显示可用场景分母。

四个场景族中的任务变体与重复种子存在相关性。
温度 0 时，种子 17、29 可能产生相同轨迹。
以 24 次尝试计算的比例区间用于描述尝试覆盖，
discordant p 值的独立配对假设需要结合场景聚类区间与有效场景数审查。
所有对照的 p 值均未作多重比较调整。
退化聚类区间和四个场景族本身都限制总体迁移推断。
按触发和前缀有效性筛选的估计还条件于实际暴露与结果可用性。

成本沿用 benchmark 的已知 token、生成失败与拒绝、pending 调用、执行请求、
评分、环境关闭、worker 和资源计数。记忆查找成本单独记录，
包括失败、pending、候选触发、查询与返回计数以及耗时。
记忆查询单位取自登记。单位不相符时，跨臂查询与返回数量的总和为空。
模型响应缺失时保留未知 token 成本。

`cost.coverage` 同时给出尝试、usage、环境和 worker 记录的数量与完整性。
部分 worker 回执不能建立覆盖全部尝试的成本完整性。
没有相关回执时，可选 worker 和环境阶段成本为空。
`cost_all_arms.known_totals` 配合 `arms_with_metric` 显示已有成本与源覆盖数。
资源成本仅保留提供的 GPU 秒数，来源正文留在私有源目录。

## 未验证事项

独占 master 与 SHA 绑定提供冻结内容的校验。
冻结时间早于结果检查，以及每臂实际使用新环境，仍需要执行流程和审计材料。
相同冻结 suite 环境身份绑定参数对照的初始业务数据。
未提供 suite 时，报告显示 `suite_binding_verified=false` 并记录分区成员校验的限制。
真实模型 test 分区的 `analysis_scope` 为 `test_first_attempt_suite_unverified`。
模型与 adapter 登记所对应的实际训练过程需要其原始训练审计材料。

分析输出使用聚合指标、内容无关的前缀核对状态和冻结场景顺序。
任务正文、动作、观察、候选正文、候选 ID、关闭回执路径和 verifier 内部材料
由权限受限的源目录管理。对外分享仍需使用项目批准的汇总材料。

回归测试通过正常 `freeze_comparison`、`run_benchmark`、
`report_benchmark` 和 `analyze_comparison` 入口覆盖完整四臂、
未知结果、成本缺口、记忆前缀、旧日志、源身份和统计边界。
这些 fixture 分数验证分析程序行为。
