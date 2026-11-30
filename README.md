# Workflow Learning Lab

工单 Agent 工程与 AppWorld 工作流恢复研究。工单路径提供结构化工具、MCP、文档检索、持久化任务 API 和独立终态核验。AppWorld 路径研究已核验的恢复行为能否改善未见场景的首次尝试。历史自编面板两臂各成功 3/27，成功的是同一组任务。独立官方面板两臂各为 0/27。两次评测均未观察到成功率提升。 [实验结果](docs/RESULTS.md)

## 在 CPU 上运行工单演示

在 Linux 上从仓库根目录运行，使用 Python 3.11 或更新版本。快速演示使用标准库、合成工单和规则生成的工具动作。

```bash
demo_dir="$(mktemp -d)"
python3 -m wll.cli benchmark-ticket-demo --output "$demo_dir/run" > "$demo_dir/demo.json"
python3 -m wll.cli benchmark-report --run "$demo_dir/run" --output "$demo_dir/report.json"
```

在重算的报告中核对 `evidence_scope=synthetic_cpu`、`calibration_gate.status=harness_only`、`first_attempts=8`、`successes=8` 和 `recovered_suffixes=0`。这些数值是夹具的预期输出。通过本机 HTTP 提交合成任务并检查重复提交。在一个 MCP 会话中完成检索、更新、重试和读回。 [评审复现指南](docs/PROJECT_WALKTHROUGH.md) · [面试演示与证据边界](docs/INTERVIEW.md) · [基线评测说明](docs/BENCHMARK.md)

## 可复核的 Agent 能力

岗位调研将任务调度与可观测性、MCP Server 和 Client、RAG 检索验证、批量评测、SFT 和流式推理列为相关能力。岗位原文与实现记录分别见以下两份文档。 [岗位要求复核](docs/JOB_REQUIREMENTS_UPDATE_2026-11-22.md) · [2026-11-25 实施与验证](docs/EXECUTION_OPTIMIZATION_2026-11-25.md)

| 岗位要求 | 评审可复核的行为 | 源码与契约 |
| --- | --- | --- |
| Workflow、任务调度与可观测性 | HTTP 接收任务，SQLite 持久化登记。用同一请求重试会返回原任务。服务限制并发，处理取消与重启对账，并返回脱敏终态、聚合结果和进程成本。 | [工作流 API](docs/WORKFLOW_API.md) · [服务实现](wll/workflow_api.py) |
| MCP、工具调用与 RAG | 官方 MCP 2.3.0 stdio 客户端发现并核对五个工具契约。工单更新检查版本与幂等键，读回核对提交记录。检索保留出处和版本，支持 BM25、BGE 稠密检索及 RRF 混合检索。 | [客户端](docs/MCP_CLIENT.md) · [服务实现](wll/ticket_mcp.py) · [文档检索](docs/RETRIEVAL.md) |
| 首试评测、数据质量与 SFT | 按场景冻结划分、任务、种子与预算。独立评分统计首试和恢复后缀。适配器评测从封存的开发集日志复算留出集准入。训练导出筛查首试与重放资格，并核对压缩历史的原请求回执。编码只监督目标助手动作。数据审计按工具报告保留行所需的长度，并按场景族统计超长筛除。 | [评测协议](docs/BUSINESS_STUDY_PROTOCOL.md) · [数据审计](docs/DATA_AUDIT.md) · [训练实现](scripts/career_9b_sft.py) |
| 模型服务与推理性能 | OpenAI 风格流式接口记录实际 SSE 首个非空内容、完整延迟、token 用量和失败成本。历史冻结负载完成 54/54 次测量和 9/9 次预热。 | [推理测量](docs/INFERENCE_BENCHMARK.md) · [vLLM 网关](docs/VLLM_GATEWAY.md) · [历史负载](docs/EXECUTION_OPTIMIZATION_2026-11-25.md) |

工作流 API 为面向本机单操作者的实验接口，绑定 loopback。CPU 演示的证据覆盖执行、传输和评测程序。生产鉴权、多机部署和客户业务效果仍需各自的验收。 [接口范围](docs/WORKFLOW_API.md)

## 历史工单评测与训练

- 2026-11-28 上下文修复后的复验中，30 对初始观察一致，上下文超限排除为 0/30。27 对均有评分的任务中，原适配器和 `train-007` 的核验首试成功分别为 3/27 和 2/27，另有 3 对基础设施未知。全体 30 对的成功率差值界限为 −3.3 至 +6.7 个百分点。完整上下文验收与开发集准入均未通过，原适配器保留，留出集未运行。 [复验结果](docs/RESULTS.md#上下文修复后的工单开发集复验) · [复验聚合回执](evidence/business-ticket-context-dev-20261128.json)
- 2026-11-27 的 GPU 1 冻结开发集初测中，原适配器和 `train-007` 适配器在 11 对符合预算的配对中分别核验成功 2 次和 3 次。另有 19 对触发上下文上限，全体 30 对的成功率差值界限为 −60.0 至 +66.7 个百分点。新版未通过留出集准入门槛，原适配器保留。初测回执的成本完整标记沿用旧推导，不能据此认定服务端 token 成本完整。 [初测结果](docs/RESULTS.md#工单适配器开发集初测) · [初测聚合回执](evidence/business-ticket-adapter-dev-20261127.json)
- 历史业务 `train-007` 的真实模型采集按计划分母取得 11/120 次核验首试成功。重放导出 132 行，包含 34 个不同目标。4,096 token 编码保留 75 行，写入和读回目标均未进入训练。训练后的适配器在新加载的基座上精确重载，LoRA 张量一致。较早的业务批量工具留出集对照结论为 `INCONCLUSIVE`。 [train-007 聚合回执](evidence/business-ticket-train-007.json) · [业务评测协议](docs/BUSINESS_STUDY_PROTOCOL.md) · [采集与导出实现](scripts/prepare_business_training.py)
- 较早的 9B QLoRA 使用 355 条核验目标。合成业务四臂的 96 次模型首试取得 94 份独立评分，两条 adapter 臂各成功 18/24，记忆的配对净收益为 0。 [四臂实施记录](docs/EXECUTION_STRENGTHENING_4090_2026-11-22.md)
- 2026-11-25 记录的开发复核中，联合 v3+JSON 首试为 5/8，v2 为 7/8。联合配置未通过准入，v2 保留为参考配置。三个同预算 QLoRA 候选各完成 50 次更新并通过 fresh reload，校准覆盖六条训练历史的 177 个目标 token，独立工作流优胜者待评定。rank8 的 native vLLM 加载核对了 88 个融合模块和 304 个 BF16 LoRA tensor。 [训练候选](docs/TRAINING_CANDIDATES.md) · [开发与推理记录](docs/EXECUTION_OPTIMIZATION_2026-11-25.md)
- 同一实施记录验收了真实 CPU BGE 和官方 MCP 的合成工单闭环。训练检索在 dense floor 0.614 下，32/32 条可回答查询在前 5 个命中中得到支持。8 条不可回答查询中拒答 3 条，另 5 条返回了无支持结果。 [MCP 与检索实测](docs/EXECUTION_OPTIMIZATION_2026-11-25.md)

## AppWorld 恢复研究

- 使用 NF4 量化与 LoRA，在单张 24GB GPU 上完成 27B 模型成功轨迹 SFT，共 344 条动作样本、86 次参数更新。训练保留完整历史，仅监督目标助手动作。
- 实现 CodeAct 沙箱执行与原生 JSON 工具两条执行路径，记录生成、工具调用、预算停止和任务终态。
- 完成 12 项 CodeAct 来源任务评测，其中 8 项官方通过。任务属于已暴露的训练场景。
- 在两个受控遗漏场景中核验模型补回缺失写入的行为，检查目标、接口、参数和返回的一致性。
- 在四个受控工作流中核验同一资源的前读、写入前拒绝、一次同参纠正和后读。
- 从匿名顺序证据中生成一条通过结构筛查及模型复审的候选经验。自编面板完成 27 对、54 份独立评分和 14 次 GPU 释放审计。

独立官方 `test_normal` 面板 003 经授权另行冻结 9 个未使用场景，和旧中断面板的场景互斥。两臂共享已登记的 75 秒单次生成限制。27 对任务的 54 份评分和 14 次 GPU 释放均已核验。旧运行保留原终态。 [003 聚合终态](evidence/state-recovery-official-003.json) · [003 执行入口](scripts/run_native_state_recovery_official_003.py)

配对分支从新环境重放相同前缀，核对分支点的观察一致性。两臂使用同一模型、随机种子和预算，仅改变经验输入。模型自报完成和官方评分分别记录。额外恢复机会的结果按恢复后缀单独统计。场景级统计处理同场景多题的相关性，缺失或未可靠关闭的结果保留为 unknown。 [实验结果](docs/RESULTS.md) · [复现入口](docs/REPRODUCING.md) · [面试准备](docs/INTERVIEW.md)

### AppWorld 代码入口

| 环节 | 文件 |
| --- | --- |
| 通用运行与比较命令 | [wll/cli.py](wll/cli.py) |
| 任务、轨迹与配对统计 | [wll/protocol.py](wll/protocol.py) |
| 执行循环与恢复 | [wll/runner.py](wll/runner.py)、[wll/recovery.py](wll/recovery.py) |
| 训练样本与目标损失 | [wll/training.py](wll/training.py)、[scripts/qwen38_training.py](scripts/qwen38_training.py) |
| 显存受限的更新实现 | [scripts/hybrid_target_updates.py](scripts/hybrid_target_updates.py) |
| CodeAct 工作流执行 | [scripts/codeact_within_episode_001.py](scripts/codeact_within_episode_001.py) |
| 工具执行与隔离 | [scripts/owned_appworld_v3.py](scripts/owned_appworld_v3.py)、[scripts/native_appworld_controller_006.py](scripts/native_appworld_controller_006.py) |
| 经验生成与审核 | [scripts/native_experience_writer_001.py](scripts/native_experience_writer_001.py)、[scripts/native_experience_content_001.py](scripts/native_experience_content_001.py) |
| 完整配对评测 | [scripts/native_experience_utility_001.py](scripts/native_experience_utility_001.py) |
| 受控纠错与顺序证据 | [scripts/run_native_state_recovery_fixture_001.py](scripts/run_native_state_recovery_fixture_001.py)、[scripts/native_state_recovery_fixture_transitions_001.py](scripts/native_state_recovery_fixture_transitions_001.py) |
| 已审核经验与最终评测 | [scripts/native_state_recovery_transition_review_002.py](scripts/native_state_recovery_transition_review_002.py)、[scripts/run_native_state_recovery_official_003.py](scripts/run_native_state_recovery_official_003.py) |
| 结果公开投影 | [scripts/report_paired_omission_utility_001.py](scripts/report_paired_omission_utility_001.py) |

脚本文件名中的版本后缀用于保留各次实验的执行代码。阅读时可先从 wll 核心和上表入口开始。

## 项目检查

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e '.[dev,api,mcp]'
CUDA_VISIBLE_DEVICES= PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest
python3 -m ruff check .
```

GitHub Actions 配置在拉取请求和更新 `main` 时运行 CPU 检查，并在源码目录之外从独立安装的 wheel 导入和创建推理网关。 [工作流配置](.github/workflows/cpu-checks.yml)

## 数据与复现范围

仓库提供实现、合成夹具和批准的聚合结果。AppWorld 受保护任务、原始轨迹、派生解答、凭据和权重另行管理。真实 AppWorld 运行使用保留上游安全检查的受约束 Docker worker。历史训练及 GPU 控制器绑定原环境的路径和哈希，在新环境运行需要获准资产和新的实验登记。 [AppWorld 复现说明](docs/REPRODUCING.md) · [发布范围](docs/PUBLICATION_REVIEW.md) · [聚合证据](evidence)
