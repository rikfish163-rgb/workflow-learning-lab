# 2026-11-25 岗位导向实施结果

本轮完成可冻结的 QLoRA 候选入口、训练专用检索校准、可配置 MCP 客户端及三项
可复现兼容性/生命周期修复。真实 BGE 校准与完整 MCP 业务链路已验收，32 次真实
9B 训练/开发首试均取得评分。v3+JSON 联合候选的开发结果弱于 v2，未通过预声明
准入，不作为推荐 actor 配置。三个同预算新训练候选已各完成 50 次更新与 fresh reload；
vLLM 实际冻结负载完成 54/54 measurement、9/9 warmup，新的 rank8 checkpoint 已完成
native 加载与一次 SSE 生成。所有本轮模型服务和训练进程已核对关闭回执。

开始日期为 2026-11-25，最终核验更新于 2026-11-26，时区 Asia/Shanghai。计划见
[本轮优化计划](PROJECT_OPTIMIZATION_2026-11-25.md)，岗位依据见
[岗位要求复核](JOB_REQUIREMENTS_UPDATE_2026-11-22.md)。本轮没有重新核验岗位空缺，
没有发布受保护 AppWorld 数据，也没有创建提交或推送。

## 实施与岗位对照

| 岗位能力 | 本轮交付 | 正常入口与证据 |
| --- | --- | --- |
| SFT/LoRA、可复现实验 | 冻结 learning rate、rank、alpha 与更新预算；修复 checkpoint rank 硬编码 | `scripts.career_9b_sft prepare`；[候选说明](TRAINING_CANDIDATES.md) |
| RAG、检索验证 | 将训练侧 34 点 RRF/1,001 点 dense 阈值校准做成模块 CLI | `wll.retrieval_calibration freeze/run`；[校准说明](RETRIEVAL_CALIBRATION.md) |
| MCP Server/Client、工具联调 | 客户端传递语料、缓存、方法、阈值及已有时限；修复执行端缓存环境丢失 | `wll.cli ticket-mcp-client`；[客户端说明](MCP_CLIENT.md) |
| 推理适配、生命周期 | vLLM inspector 支持绑定的 rank 8/16，保留容量 16；终止信号不再重入清理 | [运行时说明](INFERENCE_RUNTIME_COMPATIBILITY_2026-11-23.md) |
| 评测、badcase、成本 | 核对历史终态；完成冻结的训练/开发首试并拒绝弱候选 | 本文以下独立分母、失败及限制 |

五个规划、实现与审核角色均使用用户指定的 `magpie/anyrouter/gpt-6.1-sol`。
实现分文件并行，GPU 由主线程顺序执行。独立审核覆盖训练、检索校准和 vLLM 增量；
MCP 收尾由主线程定向回归与真实 BGE/官方 stdio 联调验证。这不代表项目新增了
已评测的多智能体算法。

## 数据审计与训练登记

新运行前重新读取原有 355 条训练目标、48 个来源首试的完整重放凭据、冻结分区、
环境注册、来源 GPU 回执、原训练计划与 tokenizer。审计状态为 passed，
`failed_checks` 和 `unverified_checks` 均为空；原始 token masks、完整因果目标、
non-thinking prefix、已有编码与重编码逐数组相等。

同一份数据来自八个训练场景族，不包含开发/测试评分、解答或 verifier 内部信息。
数据与原有场景分组保持原样，没有为本轮候选重写训练 manifest。

[预声明候选协议](../config/training-candidates-20261125-001.json) 固定三个候选：

| 候选 | Learning rate | Rank / alpha | 更新数 | 数据和调度 |
| --- | --- | --- | --- | --- |
| default | 1e-4 | 16 / 32 | 50 | 相同 355 条目标、完整历史、seed 17 |
| low-lr | 5e-5 | 16 / 32 | 50 | 同上 |
| rank8 | 1e-4 | 8 / 16 | 50 | 同上 |

三份公开 `prepare` 登记均通过，4096 桶保留 355/355、丢弃 0。
编码、长度、数据、源代码、校准选择和调度一致性已核对。
每个候选独立初始化，使用单卡 20 GiB allocator 上限、180 秒空闲票据和同一项目锁。
每次模型进程的墙钟上限为 3600 秒，不直接消费历史计划的 48 GPU 小时预算。
当前设备 UUID 未变、物理序号从旧登记的 9 变为 6；使用新策略
[gpu-policy-career-agent-006.json](../config/gpu-policy-career-agent-006.json)，旧策略不改写。

三次 GPU 尝试均完成 50 次更新、395 个 microbatch，训练输入/监督 token 每次为
1,113,326 / 12,941，24 次校准 forward 另计 59,892 / 708 token。
每个候选的 304 个 LoRA tensor 均更新，覆盖两类注意力；五次 checkpoint 与 fresh
NF4/PEFT reload 已验证，参数、预测与 loss 一致。OOM、allocator retry、失败、中断、
pending update 及未提交/重复训练 token 均为 0，accounting complete 为 true。

| 候选 | 六条训练历史正确目标 token，前→后→reload | 训练阶段时间 | 模型进程时间 | 峰值 allocated / reserved |
| --- | --- | --- | --- | --- |
| default | 170→175→175 / 177 | 1529.5162 秒 | 1608.2050 秒 | 11.3933 / 11.6895 GiB |
| low-lr | 170→175→175 / 177 | 1580.9462 秒 | 1705.4516 秒 | 11.3933 / 11.6895 GiB |
| rank8 | 170→176→176 / 177 | 1517.4642 秒 | 1567.5535 秒 | 11.2708 / 11.5508 GiB |

合计 150 updates、1185 microbatch、3,339,978 训练输入和 38,823 监督 token。
模型进程时间合计 4881.2102 秒，GPU admission 后时间合计 4879.9202 秒。
顺序 controller 墙钟为 6637.1931 秒，包含等待其他本轮模型释放设备、空闲资格和调度。
同一数据集的历史采集/重放成本是复用来源，不在三个候选的新增成本中重复计三次。

新 checkpoint SHA-256 为 default `66cde3881e99afebe4691625767b1313b46de3133a49a92b3427cd96fe2f23bb`、
low-lr `9145948de4e203e6610a7263e586e06f9f1e9b226999f0eb5e407f4d49d0973c`、
rank8 `fa144add7659ed188c80a1ea57d7ccf7fc270fde5970cb1abf093c973ff34849`。

这仍是训练信号与恢复/加载比较。Rank8 多一个正确 token 的分母只有 177 个训练目标，
不能用它单独选任务赢家；三个新候选尚无独立工作流首试对照。共享服务器的顺序时间
也不能作为有控制的训练性能收益。

## 真实 BGE 训练校准

正常新 CLI 使用固定 `BAAI/bge-small-en-v1.5`、14 份训练文档、32 条可回答和
8 条不可回答训练查询；复用训练文档向量缓存，实际重新编码 40 条查询。
RRF floor 固定 0.032，搜索 0.000–1.000 的 1,001 个 dense 候选。
配置在搜索前冻结，未使用开发或盲测标签选择阈值。

| 指标 | 新正常入口实测 |
| --- | --- |
| 选定 dense floor | 0.614 |
| 可回答 support@5 / Recall@5 | 32/32 / 1.0000 |
| 可回答 MRR | 0.8750 |
| 不可回答拒答 | 3/8 |
| 不可回答无支持返回 | 5/8 |
| 检索错误 | 0/40,080 次 admitted retrieval |
| 新文档 / 查询编码调用 | 0 / 40 |
| 查询编码时间 | 2.9577 秒 |
| 搜索前验证至报告发布前 | 27.9768 秒 |
| LLM / GPU / AppWorld 调用 | 0 / 0 / 0 |

40,080 次检索覆盖一次 baseline 与全部网格，查询向量仅在本次运行内复用。
最终 JSON 序列化/发布 I/O 未计入最后一项时间。该结果复现既有训练阈值，
仍保留 5/8 无支持返回；没有建立新的独立检索或 LLM 工作流正收益。

## 官方 MCP 与真实 BGE 业务闭环

在同时安装 MCP 2.3.0 和固定 CPU embedding 依赖的独立环境中，通过正常 CLI
和 `TicketMCPClient` 完成工具发现、真实 BGE 查询、工单读取、受约束 SQL、更新、
同参幂等重试与读回。样本仅含本地显式合成工单。

一次会话发现五个工具，完成六次业务 dispatch；setup、dispatch、cleanup 分别为
0.6260、1.8033、0.4159 秒，总时间 2.8542 秒。工具错误、transport error 和
未知 outcome 均为 0，worker 退出 0，session/process cleanup 验证通过。
这项证据属于 CPU embedding、传输和业务集成，LLM 调用数为 0。

最初真实 BGE 查询在 30 秒预算下超时。实际 stdio 子进程回归确认调用方的
`HF_HOME` 和离线配置被清空；只补传缓存/离线配置、保持相同预算后，查询恢复。
最终补齐文档中已有的 CPU-thread 配置并显式禁止可见 CUDA。默认 BM25 启动环境
保持原样，不转发完整父进程环境、HF_TOKEN 或评测内容；配置不进入 tool arguments
或 public metadata。相关 191 项 MCP/CLI/server 定向检查通过。

## 真实 9B actor 复验与准入

使用原有已核验 rank-16 adapter、冻结的八个训练任务、八个开发任务、seed 17，
每组独立新业务环境。共同预算为 24 步、每步 256 token、temperature 0、
90 秒生成等待与 10 秒工具 RPC，文档检索固定为 BM25，memory off。
变化仅为 v2 与联合 v3 public completion checklist + JSON-object grammar。
本轮完成 32/32 首试、32/32 评分，基础设施未知为 0。

| 分组 | 计划首试 | 成功 | 验证失败 | 错误完成 | JSON 格式失败 | 生成调用 |
| --- | --- | --- | --- | --- | --- | --- |
| train / v2 | 8 | 8 | 0 | 0 | 0 | 64 |
| train / v3+JSON | 8 | 8 | 0 | 0 | 0 | 72 |
| dev / v2 | 8 | 7 | 1 | 1 | 0 | 70 |
| dev / v3+JSON | 8 | 5 | 3 | 3 | 0 | 81 |

| 分组 | 输入 / 输出 token | 生成时间 | 首试研究时间 |
| --- | --- | --- | --- |
| train / v2 | 168,028 / 2,063 | 203.2315 秒 | 224.8521 秒 |
| train / v3+JSON | 224,403 / 2,575 | 261.1551 秒 | 289.1046 秒 |
| dev / v2 | 192,583 / 2,111 | 217.0942 秒 | 240.6316 秒 |
| dev / v3+JSON | 269,462 / 2,737 | 304.5517 秒 | 336.2123 秒 |

四组重复失败动作均为 0。训练两组均饱和，不能证明结构化输出改善；开发联合候选
成功数下降、错误完成和成本增加。根据结果产生前固定的“开发成功不低于参考、
错误完成不高于参考”条件，候选 failed，不替代推荐的 v2 基线。
该联合处理不能分离 checklist 与 grammar 的各自效应。

开发材料已有历史 runtime/diagnosis 暴露，这次是开发复核，不是 fresh held-out。
本轮没有从开发失败解答生成训练目标，未更改旧测试面板。历史四臂的零记忆净收益，
自编/官方两臂各 3/27、0/27，以及跨零场景聚类区间仍由
[原实施记录](EXECUTION_STRENGTHENING_4090_2026-11-22.md) 和 [研究结果](RESULTS.md) 保留。

## 已修复的可达错误

- **QLoRA checkpoint 配置硬编码。** 保存使用已冻结 rank/alpha，并拒绝跨候选恢复；
  正常 prepare→load→schedule 与 checkpoint 回归通过。
- **rank8 无法进入 native ready。** 审核独立复现 inspector 强制 rank16；主线程补充
  rank8/16、全路径/后缀的真实 Worker seam 红测，再改为匹配 bound config 与容量。
  supervisor/Worker 119 项检查通过。真实新 rank8 serving 的独立回执已核对，见下一节。
- **终止信号重入打断清理。** 第二次 SIGTERM/SIGINT 原先使实际 CPU 回收分别以
  143/130 退出；首次信号后忽略后续信号，两项回归通过。新 GPU 服务关闭的
  `cleanup_verified=true` 已核对，不将旧 service004 的 incomplete cleanup 回填为成功。
- **MCP 执行端丢失缓存环境。** 如上实子进程和真实 BGE 复验通过，未放宽数据、
  schema 或时限。

## 流式推理与 rank8 native 验收

性能-only follow-up 沿用结果产生前写入的原始 performance plan，未重跑 32 次业务首试。
该 plan 的实际输入是 **57、1357、5257 token 三个 prompt**，并发 1/2/4，
每组六次 measurement 和一次 warmup，因此分母为 **54 + 9**，不是早期计划文字
按两个输入估算的 36 + 6。此处按真实冻结文件更正计数；不把它与历史 HF 的
127/2048-token、实际生成 128-token 负载合并比较。

本次 54/54 measurement、9/9 warmup 均 HTTP200 完成，usage 和 accounting 完整。
输出上限为 128，但实际输出分别为 15/32/32 token，finish reason 均为 stop。
网关峰值 active request 为 4；63 次请求累计 140,091 输入和 1,659 输出 token，
失败及 unknown usage 为 0。benchmark wall 为 132.3699 秒，模型加载为 107.7605 秒，
模型进程为 244.5752 秒，controller 为 459.337 秒；native/gateway cleanup 验证通过。

| 输入 token | 并发 | measurement | TTFT p95，秒 | 完整延迟 p95，秒 | 已完成输出 token/s |
| --- | --- | --- | --- | --- | --- |
| 57 | 1 | 6/6 | 0.3447 | 1.8789 | 9.4591 |
| 1357 | 1 | 6/6 | 0.3270 | 3.7312 | 10.0087 |
| 5257 | 1 | 6/6 | 0.9154 | 4.3398 | 7.8905 |
| 57 | 2 | 6/6 | 0.3819 | 1.5512 | 19.9354 |
| 1357 | 2 | 6/6 | 0.4850 | 3.3967 | 20.3907 |
| 5257 | 2 | 6/6 | 1.4204 | 5.6629 | 13.9860 |
| 57 | 4 | 6/6 | 0.4621 | 2.1518 | 21.7185 |
| 1357 | 4 | 6/6 | 0.8340 | 4.5060 | 22.4792 |
| 5257 | 4 | 6/6 | 2.5702 | 5.7897 | 20.8876 |

TTFT 是实际 SSE 首个非空内容到达时间；TPOT 使用
`(last_content-first_content)/(completion_tokens-1)` 的 usage-based estimate。
分位数采用 `(n-1)*q` 插值，单组仅六次观测。服务器上同时存在其他 GPU 的工作负载，
本结果不构成随机化的引擎优劣或生产性能保证。

新的 rank8 checkpoint 使用自己的新 source/plan/policy 登记并实际进入 ready：
47.6317 秒加载，88 个融合模块、304 个 BF16 LoRA tensor，实际 rank 为 8，容量上限
仍为 16。冻结的单次 SSE smoke 完成 1/1、usage 完整，模型进程为 50.7694 秒，
controller 为 257.181 秒，清理验证通过。SSH 等待命令以 255 中断，但 systemd
记录和远端回执证明任务自行完成；没有重复启动。

这项 rank8 证据是加载/生成协议验收，不是新的工作流首试或 native/HF 全面数值一致性
评测。六条训练历史的 176/177 来自独立训练/reload 校准，不能替代它们。

## 失败与执行成本

第一次本轮 controller 在 GPU admission 前混淆 suite 的文件 SHA 与 protocol
fingerprint，88 毫秒退出，GPU/模型调用为 0。修正到公开 `load_suite` 所用的
fingerprint 后才启动新模型。

随后 controller 在 32 次首试完成后，把 inference CLI 的 `sha256` 键误当成
另一条 benchmark CLI 的 `plan_sha256`，因此没有发起流式负载。
该次 controller 墙钟 1538.874 秒；已核对模型进程 1298.4264 秒及 gateway/native
cleanup。原首试与失败终态保留，键名已修复，后续只执行先前冻结的性能 workload，
不重跑已完成的模型首试。

一次 MCP probe 使用超过公开上限的 setup 值，被本地拒绝；另一次 smoke 缺少
SQL schema 必填 `parameters`，在本地 dispatch 校验中拒绝。它们是 controller
输入错误，不是 LLM 失败，未通过放宽服务校验修复。该两项早期本地 probe 的精确
elapsed 没有保留，属于成本记录限制。

## 项目检查

在项目 `.venv` 的已声明 dev/API/MCP 环境中执行 `python3 -m pytest`：
**2718 passed、1 skipped，621.26 秒**，退出 0。跳过项需要本地未安装的可选原生
训练依赖；此检查仅代表 harness/regression，不是 LLM 得分。服务器模型环境未安装
pytest，直接执行同一个 `_native_cpu_preflight` 隔离函数，29.6841 秒通过真实安装 API
的 loss normalization、10→50 checkpoint/RNG 恢复和 fresh PEFT reload；CUDA 未初始化。
它是 tiny random CPU fixture，不是 9B 模型结果，未为此改动训练环境依赖。
`python3 -m ruff check .`、`git diff --check` 通过。AGENTS.md 与 RESULTS.md 的初始
内容保持相同。代码、配置和文档的初始副本保存在本地忽略目录用于增量审核。

## 未解决事项与后续范围

- 三个新候选的训练/reload、实际冻结负载和 rank8 native smoke 已完成，但尚未用新的
  独立工作流对照选择模型；不能根据 177 个训练 token 的校准差异宣布赢家。
- 当前性能 profile 实际为三个输入、54 measurement/9 warmup，输出仅 15/32 token；
  更长输出、更多重复与和历史 HF 完全匹配的 workload 比较没有在本轮完成。
- Rank8 尚无完整 native/HF 数值迁移与独立任务质量评测；单次 SSE 不能代替它们。
- v3+JSON 未通过开发准入；推荐 v2 仍有 1/8 开发错误完成。新的 actor 研究须在产生
  新结果前登记，不能用已有盲测解答纠错。
- 训练检索仍有 5/8 无支持返回；不通过降低覆盖要求或在已诊断开发集上选阈值掩盖。
- 尚未扩展到 500–1000 不同训练目标、更多场景族或新的独立盲测；未实现 RL、
  cluster fencing、多操作者认证、生产级多机部署或已验证的多智能体算法。
