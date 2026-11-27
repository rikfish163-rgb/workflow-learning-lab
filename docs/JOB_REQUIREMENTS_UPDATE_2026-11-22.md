# 岗位要求增量复核与项目对齐

检索日期为 **2026-11-22，Asia/Shanghai**。本轮重新读取 4 个旧实习锚点，新增纳入 9 个岗位。新增正文明确提到批量评测与回归报告、MCP Server／Client、向量化与检索验证、任务调度、模型服务接入、流式输出和推理性能分析。这些要求可以对应现有工单 Agent，以及正在实施的独立四组对照、向量检索、恢复经验、MCP 客户端、任务服务和流式测量。[小红书平台岗](https://job.xiaohongshu.com/campus/intern/position/22526) · [DXC 应用岗](https://dxctechnology.wd1.myworkdayjobs.com/en-US/DXCJobs/job/AI_51589643) · [阿里推理缓存岗](https://campus-talent.alibaba.com/campus/position/199909660004)

资格判断沿用旧文档暂定的 **2028 届人工智能本科、日常实习**背景，毕业年份仍待本人确认。9 个新增岗位中，5 个明示本科或本科及以上资格，3 个只写相关专业在校生，1 个页头学历为不限。后 4 个暂纳入本科申请的资格核对范围，实际学位准入仍待招聘方确认。原有两份报告及三份结构化记录用于判断岗位是否已经全文核验。[旧招聘对照](JOB_REQUIREMENTS_2026-11-21.md) · [旧项目对齐报告](CAREER_PROJECT_ALIGNMENT_2026-11-21.md) · [应用记录](JOBS_AGENT_APPLICATION_2026-11-21.json) · [Infra 记录](JOBS_AGENT_INFRA_2026-11-21.json) · [算法记录](JOBS_ALGORITHM_2026-11-21.json)

**来源和计数**

| 核对项目 | 实际数量与口径 |
| --- | --- |
| Exa 定向搜索 | 3 次，分别聚焦应用／MCP／RAG、推理／部署、Agent 算法／训练 |
| 请求搜索结果名额 | 8 + 8 + 6 = 22，沿用 Search 技能的 `sources_reviewed` 口径 |
| 实际返回搜索条目 | 22 条，规范化后为 22 个唯一 URL |
| Exa 全文抓取 | 4 次批量调用，取得 14 个唯一来源页面 |
| 实际核对的唯一相关岗位全文 | 15 条，每条均读到职责和任职条件 |
| 本文纳入的岗位 | 4 个旧锚点 + 9 个新增岗位 = 13 条，来自 12 个唯一页面 |
| 另外完整读取的资格参照 | 2 条，来自另外 2 个页面 |

去重采用规范化 URL、岗位 ID，以及企业和岗位名称。东方算芯的同一招聘页包含两个职责与要求独立的相关实习岗位，因此计为 1 个来源页面、2 个岗位全文。新增岗位相对于旧报告已经纳入的全文记录确定，其中微观博易和西安华为云的链接来自旧搜索候选，本轮补读其正文。正文可读取，**全部 15 条岗位的实时空缺状态均记为未知**，实际剩余名额、提前关闭和续招情况需要招聘方确认。[东方算芯招聘页](https://www.dfsx.com/about/careers/internship-recruitment)

**重新取得全文的四个旧锚点**

1. **百川智能｜【源点顶尖人才计划】Agent 算法实习生（A182745）**。北京，2027 年及以后毕业、本科及以上在校生，专业不限。页头要求每周 5 天、至少 3 个月，投递期为 **2026-09-04 至 2026-12-31**。职责覆盖规划推理、工具调用、记忆、Agent Loop、Harness、训练与强化学习、多智能体和长程任务。基本要求包括理解大模型原理、熟悉 Prompt、了解 Agent 关键机制、实验设计与复杂问题拆解能力。知名比赛成绩、解决真实问题的 Agent 项目为加分项。按暂定 2028 届背景，毕业年在公布范围内。[岗位原文](https://www.nowcoder.com/jobs/detail/465315)

2. **姚记集团｜AI Agent 开发工程师（实习生）**。上海。正文要求相关专业本科及以上在读，每周至少 4 天、持续 3 个月以上，页头则显示学历不限、每周 5 天、至少 6 个月，实习安排存在字段差异。投递期为 **2026-10-16 至 2027-04-14**，毕业年份未给出。基本要求包括至少一门编程语言、数据结构与算法、至少一种开发框架或数据库，以及竞赛获奖或实际项目经历。大模型应用、Agent、编排、工具调用和检索实践为优先项。职责还明确要求自测、联调、故障原因与验证结果记录、工具接口及部署文档、Git 和代码审查。[岗位原文](https://www.nowcoder.com/jobs/detail/471001)

3. **小红书｜AI Agent 算法实习生（企业智能）**。北京、上海，本科及以上在读，每周至少 4 天、连续至少 3 个月，6 个月以上优先。毕业年份、发布日期和投递起止日期未给出。基本要求包括 Python、机器学习／深度学习／NLP 基础、实验与问题拆解能力。相关专业、应用开发或算法实验经历，以及 RAG、检索排序、SQL 生成、数据分析 Agent、论文／竞赛／开源等项目为优先或加分项。职责直接覆盖任务拆解、工具调用、上下文、记忆、结果校验、评测集、指标和 badcase 分析。[岗位原文](https://job.xiaohongshu.com/campus/position/21085)

4. **小红书｜AI Agent 研发实习生-引擎架构**。北京，本科及以上在校生，每周稳定实习 4 天以上，6 个月以上优先。毕业年份、发布日期和投递起止日期未给出。基本要求包括 Java／Python／Go／C++ 至少一门、扎实工程基础，以及实际做过 AI 工具、Agent、脚本或工程项目。后端、分布式、稳定性和可观测性在正文中以兴趣方向表述。职责包括 Runtime、Workflow、工具、记忆与评测，将日志、指标、Trace 和业务数据封装为工具，并通过任务完成率、采纳率持续评价。[岗位原文](https://job.xiaohongshu.com/campus/intern/theme/position/21231)

**新增全文岗位**

1. **小红书｜Agent 平台全栈研发工程师（练习生）**。官方实习招聘页面，北京、上海。要求计算机／软件工程／人工智能等相关专业在校生，学历层级、毕业年份、每周天数、实习月数及招聘日期均未给出，本科准入待确认。基本要求包括 Go／Python／Java 至少一门、系统基础、了解 MySQL／Redis／MQ、使用 AI 工具完成开发与验证，以及大模型 API 应用经验。流式输出、结构化输出、工具调用、上下文压缩和结果评估出现在基本要求中。Agent／Workflow／RAG、MCP Server／Client、OpenAI 风格接口、完整 Web／AI 应用和作品展示为加分项。职责具体包含数据集管理、批量评测、回归测试、评测报告、任务调度、权限、配置、模型服务和可观测性。[岗位原文](https://job.xiaohongshu.com/campus/intern/position/22526)

2. **DXC Technology｜AI 应用开发实习生（51589643）**。上海，本科及以上在读，相关专业优先。抓取元数据给出的发布日期为 **2026-10-08**，毕业年份、投递起止日期和实习时长未知。基本要求为熟练 Python、数据结构与算法、基础后端能力、LLM API／Prompt／简单 Agent 实践、了解 RAG 流程，以及 MySQL／Redis／FastAPI／Flask 等基础工具。Linux／Git／Docker，向量数据库、知识库、文档检索及 LangChain／LlamaIndex／Dify 经历为更佳或优先项。职责完整列出清洗、切分、向量化、索引构建、检索链路优化和效果验证，也要求接口联调、测试、文档及交付说明。[岗位原文](https://dxctechnology.wd1.myworkdayjobs.com/en-US/DXCJobs/job/AI_51589643)

3. **微观博易｜大模型应用开发实习生（北京／上海）**。牛客页头地点为上海，标题列北京／上海，实际地点待确认。要求国内外知名高校相关专业本科及以上，毕业年份和招聘日期未知，“知名高校”的具体范围未说明。正文要求每周至少 3 天、至少 3 个月，页头显示每周 4 天、至少 3 个月。基本要求为编程与工程实现能力、熟悉 Hugging Face／OpenAI API 和 LangChain／AutoGen 等工具、了解 Memory／MCP／A2A，并能跨团队协作。前端全栈和开源贡献为加分项。职责包含 Agent、Tool、Model、Memory、Knowledge 集成、模型评估与后续训练、准入与权限，以及响应时间、成本、扩展性和可观测性优化。[岗位原文](https://www.nowcoder.com/jobs/detail/457302)

4. **西安华为云计算技术有限公司｜AI 应用开发工程师-实习生**。沿用牛客公司标签，地点西安，页头学历不限、每周 5 天、至少 3 个月。正文未给学历层级、毕业年或招聘日期，本科准入待确认。基本技术要求包括精通 Python、FastAPI／Flask 等 Web 框架、至少一种向量数据库的运维与优化、真实 LLM 应用项目、Docker／Kubernetes 部署及 Git Flow／Code Review。TypeScript／Java 为优先项，云厂商 AI 服务、行业经验、GPU 显存与 vLLM／TensorRT 实践、开源及技术分享等为加分项。职责涉及低延迟 API、Embedding 选型、向量化、检索策略、Agent 编排、Prompt 测试与版本管理、生产监控和排障。向量数据库运维、Kubernetes 和生产部署需要对应的实际工程证据。[岗位原文](https://www.nowcoder.com/jobs/detail/441594)

5. **美图｜Agent 开发实习生**。北京，本科及以上在读，计算机／人工智能／网络安全等相关专业优先。页面发布日期为 **2026-05-28**，毕业年份、投递截止和实习时长未知。基本要求包括 Python、PyTorch 或 TensorFlow、理解 Transformer／LoRA／PPO、NLP 基础，以及分析和解决模型应用与性能问题的能力。重要项目、高水平论文、竞赛、LLM 研究方向、领域训练和 Agent 开发经验为优先项。职责为 Agent 平台核心功能、企业系统与工具链集成，以及可复用 Harness 组件的稳定性和扩展性建设。[岗位原文](https://hr.meitu.com/en/jobIntern/89d29a38-b952-46ae-8758-241999428882)

6. **东方算芯｜AI 算法应用实习生**。招聘页学历标签为本科及以上，正文要求计算机／AI／软件工程等专业在读，能稳定实习 6 个月以上。发布日期为 **2026-07-17**，地点、毕业年、每周天数和投递截止未知。基本要求为 Transformer 等模型原理、Python、PyTorch 使用、阅读开源模型代码和基础调试能力。LLM／多模态／CV 方向、vLLM／DeepSpeed、量化与硬件性能兴趣、技术笔记和项目为加分项。职责覆盖模型适配、训练／推理链路验证、Model Zoo、模型评估、性能观察和实践文档。[岗位原文](https://www.dfsx.com/about/careers/internship-recruitment)

7. **东方算芯｜AI 训练／推理框架开发实习生**。相关专业本科及以上在读，发布日期为 **2026-07-17**，地点、毕业年和投递截止未知。每周可实习 4 天及以上，实习 3 个月以上列为优先。基本要求包括 Python、了解 C++、PyTorch、Transformer 与训练／推理流程，并了解分布式训练、推理、GPU／NPU／AI 芯片或算子等至少一个方向。框架使用与源码阅读、CUDA／Triton、部署和性能分析为优先项。职责涉及 Megatron／SGLang／vLLM／PyTorch 适配、精度验证、算子和通信接口、单测回归，以及 NaN、loss、通信 hang、性能和内存异常的复现与定位。[岗位原文](https://www.dfsx.com/about/careers/internship-recruitment)

8. **阿里巴巴｜日常实习生-算法工程师-大语言模型（Agent 方向）**。官方项目实习岗位，更新时间为 **2026-08-11**，毕业日期范围为 **2026-12-31 至 2030-12-31**，包含暂定 2028 届。学位层级、地点、每周天数、月数及投递起止未知，本科准入待确认。基本要求包括理解 SFT／RLHF／RLVR、具备大模型训练、评测或 Agent 开发实践，以及实验设计、实现、分析与迭代能力。尽快入职为优先项。职责涉及训练数据构造、任务与奖励设计、SFT／Agentic RL、效果评估，以及 Harness 中的工具、上下文、多轮规划和执行调度。[岗位原文](https://campus-talent.alibaba.com/campus/position/199908580003)

9. **阿里巴巴｜LLM 推理系统研发实习生（推理缓存方向）**。北京、杭州，更新时间为 **2026-10-29**，毕业日期范围为 **2027-10-31 至 2030-06-29**，包含暂定 2028 届。正文要求相关专业在校生，学位层级未知，本科准入待确认。每周至少 3 天、连续至少 6 个月，长期实习优先，投递起止未知。基本要求为 C++／Go／Python 至少一门、数据结构／操作系统／网络、Linux，以及缓存／并发／RPC／分布式基础和项目经历。LLM／KVCache／推理引擎、缓存存储或资源调度、Kubernetes／Ray、性能压测与 Prometheus／Grafana 为加分项。职责具体要求 KVCache 配额与生命周期、复用与淘汰、分层存储、vLLM／SGLang 集成，以及首 token 延迟、生成速度、吞吐和显存分析。[岗位原文](https://campus-talent.alibaba.com/campus/position/199909660004)

**另外两条完整读取的资格参照**

- **小红书牛客发布｜Ai 大模型应用开发（实习，471879）**。北京，本科及以上，页头明确 **2027 届**，每周 5 天、至少 3 个月，投递期为 **2025-09-01 至 2028-11-26**。技术要求包含 Python、Go／TypeScript 至少一种、Agent／RAG／工具／记忆、至少一个 Agent 框架和真实业务经验。它支持服务化、MCP、场景评测与监控的能力对照，毕业年限制需要与个人实际年份核对。实时名额和较长投递窗口的有效性未知。[岗位原文](https://www.nowcoder.com/jobs/detail/471879)
- **京东探索研究院｜Agent 大模型算法工程师**。页面同时列社招／校招／实习，北京／上海／深圳。要求 Python／PyTorch、Coding／DeepResearch／GUI Agent 项目、环境与轨迹合成实践，硕士／博士、竞赛、项目贡献和论文为优先项。学历最低层级、毕业年、日期和实习安排未知。本科实际准入待确认，方向还涉及 Agent SFT／RL、沙盒、长上下文和复杂评测。[岗位原文](https://research.joyai.com/career/agent-llm-algorithm-engineer)

**对应项目交付与验收证据**

下述模型数值引用已有运行报告，功能状态来自本轮源码与文档阅读。现有工单链路已包含工具契约、版本与幂等更新、写入读回、BM25、MCP stdio、预算冻结、独立终态校验和聚合指标。新模块正在并行实现，正常入口集成和真实运行结果由后续验收记录提供。[现有实施记录](EXECUTION_4090_2026-11-22.md) · [评测说明](BENCHMARK.md) · [项目计划](PROJECT_PLAN_4090_2026-11-21.md)

| 已有比较 | 第一臂 | 第二臂 | 已记录范围 |
| --- | --- | --- | --- |
| 同协议 v2 工单训练校准 | 基座首次成功 6/8 | adapter 首次成功 8/8 | 训练范围，adapter 超过冻结的 90% 校准上限，校准门槛状态为失败 |
| 历史自编独立面板 | 无经验首次成功 3/27 | 有经验首次成功 3/27 | 同一 27 对任务 |
| 历史 AppWorld 官方独立面板 | 无经验首次成功 0/27 | 有经验首次成功 0/27 | 同一 27 对任务 |

工单 v2 基座与 adapter 的生成请求分别为 97 次、60 次，生成总耗时分别为 440.03 秒、253.45 秒，原报告保留失败、工具错误和 token 成本。短程 QLoRA 已记录 40 个动作、50 次更新、检查点恢复和新基座加载。跨场景首次成功率正收益仍待新的独立比较验证。[训练与校准记录](EXECUTION_4090_2026-11-22.md) · [历史结果](RESULTS.md)

- **独立评测、回归报告与恢复经验**。百川和小红书直接要求实验设计、Agent 评测、badcase 和工程反馈。现有预算／轨迹审计可支撑批量评测，正在实施的四臂比较按基座／adapter 与关闭／开启恢复经验组织。交付应包含冻结的场景、IDs、种子、预算和来源，全部计划尝试的覆盖与未知结果、配对改善／受损、错误完成和完整成本。恢复候选来自训练范围的公开动作／观察及重放资格记录，模型输入遵守 actor-only 边界。首次尝试和额外恢复分支各自保留分母，配对分支通过新环境重放及观察一致性取得比较资格。[百川](https://www.nowcoder.com/jobs/detail/465315) · [小红书企业智能](https://job.xiaohongshu.com/campus/position/21085) · [场景实现](../wll/ticket_suite.py) · [比较分析实现](../wll/study_analysis.py) · [评测入口](../wll/benchmark.py)

- **真实向量检索与检索效果验证**。DXC 明确要求切分、向量化、索引和验证，西安华为云还要求向量数据库运维。既有 BM25 的 `Document`、来源、版本、日期和预算契约可以复用。本轮已可见 BGE 编码、冻结向量缓存、稠密召回与 RRF 混合检索源码，以及开发检索评测模块。后续交付需要真实编码器的来源绑定、相同语料上的 BM25／向量／混合对照、Recall@5、MRR、引用支持、可回答与拒答的各自分母、耗时和最终工作流效果。开发标签由评测侧持有，索引与训练输入使用允许的训练材料或公开合成文档。数据库索引维护和部署性能需要追加相应运行证据。[DXC](https://dxctechnology.wd1.myworkdayjobs.com/en-US/DXCJobs/job/AI_51589643) · [西安华为云](https://www.nowcoder.com/jobs/detail/441594) · [BM25 契约](../wll/document_retrieval.py) · [向量实现](../wll/vector_retrieval.py) · [检索评测实现](../wll/retrieval_evaluation.py)

- **MCP 客户端、工具发现与业务联调**。小红书平台岗直接将 MCP Server／Client 项目列为加分项，微观博易要求理解 MCP／A2A。既有官方 MCP 2.3.0 stdio 服务共用工单与检索契约。正在实施的客户端应通过正常入口完成握手、工具发现、schema 核验、检索、查询、更新和读回，留下超时、取消、关闭与调用成本记录。版本冲突、同参幂等重试和传输失败需要各自可重放的验证，传输失败计入基础设施成本。公开演示使用合成工单，CPU 回执标注 `harness_only`。[小红书平台岗](https://job.xiaohongshu.com/campus/intern/position/22526) · [微观博易](https://www.nowcoder.com/jobs/detail/457302) · [现有 MCP 服务](../wll/ticket_mcp.py) · [业务工具](../wll/ticket_tools.py)

- **任务服务、状态与取消**。小红书平台岗要求任务调度、权限、配置、微服务和可观测性，姚记强调接口、运行文档和可追踪的验证过程。已有 FastAPI 服务提供冻结聚合报告和 Prometheus 指标。正在实施的工作流任务服务应交付持久化准入、同请求身份的幂等提交、状态查询、排队／运行取消、并发限额、重启后的状态核对，以及失败和运行成本。验收材料需覆盖正常 HTTP 入口与可信子进程，状态和结果提供可公开聚合，执行权限与运行环境由控制器确定。[小红书平台岗](https://job.xiaohongshu.com/campus/intern/position/22526) · [姚记](https://www.nowcoder.com/jobs/detail/471001) · [现有报告 API](../wll/report_api.py) · [服务交付计划](PROJECT_PLAN_4090_2026-11-21.md)

- **流式推理、负载与性能分析**。小红书平台岗把流式输出放在基本要求中，阿里缓存岗要求首 token 延迟、生成速度、吞吐与显存分析，东方算芯关注适配、精度和性能。现有模型客户端记录完整请求往返耗时，当前服务来源为 Transformers／NF4。本轮已可见流式服务和测量客户端源码。后续交付应绑定服务、模型、adapter、提示输入及实际 tokenizer 长度，预先登记并发和重复次数，给出真实 SSE 首个非空内容到达的 TTFT、完整延迟、吞吐、分位数及失败请求覆盖。TPOT 使用确切输出 token 用量的估计公式并披露定义，记录预热与测量开销。vLLM／SGLang 引擎适配、KVCache 资源管理和缓存策略还需要各自的兼容性及模块验证记录。[小红书平台岗](https://job.xiaohongshu.com/campus/intern/position/22526) · [阿里缓存岗](https://campus-talent.alibaba.com/campus/position/199909660004) · [东方算芯](https://www.dfsx.com/about/careers/internship-recruitment) · [现有模型客户端](../wll/model.py) · [流式服务实现](../scripts/career_streaming_service.py) · [测量实现](../scripts/benchmark_inference_service.py)

- **SFT／LoRA、数据质量与复现**。美图要求理解 LoRA，阿里 Agent 岗要求训练／评测实践，百川涉及 Agent 训练。已有动作级 QLoRA、历史上下文监督、重放筛选、检查点恢复和重新加载记录，可以展示数据来源、有效目标 token、训练配置和成本。正在实施的训练校准与数据审计应进一步给出动作类别覆盖、目标与完整样本重复率、长度和有效监督比例，以及数值校准的准确数／总数。模型任务效果由冻结的独立首试比较测量，公开交付使用聚合数据与获准材料，AppWorld 受保护任务、轨迹和派生解答遵循仓库发布边界。[美图](https://hr.meitu.com/en/jobIntern/89d29a38-b952-46ae-8758-241999428882) · [阿里 Agent 岗](https://campus-talent.alibaba.com/campus/position/199908580003) · [训练记录](EXECUTION_4090_2026-11-22.md) · [训练入口](../scripts/career_9b_sft.py) · [发布规则](PUBLICATION_REVIEW.md)

## 未解决事项

- 暂定 2028 届背景仍待本人确认。新增小红书平台岗、两条阿里岗位和西安华为云的本科准入需要招聘方核实。微观博易的高校范围、地点与每周安排，姚记的每周天数和实习月数也存在待确认字段。[小红书平台岗](https://job.xiaohongshu.com/campus/intern/position/22526) · [阿里 Agent 岗](https://campus-talent.alibaba.com/campus/position/199908580003) · [阿里缓存岗](https://campus-talent.alibaba.com/campus/position/199909660004) · [西安华为云](https://www.nowcoder.com/jobs/detail/441594) · [微观博易](https://www.nowcoder.com/jobs/detail/457302) · [姚记](https://www.nowcoder.com/jobs/detail/471001)
- 全部 15 条全文记录的实时空缺为未知。明确投递日期、官网更新日期、抓取元数据发布日期和毕业日期范围按各自字段保留，当前接受申请及剩余名额待招聘方确认。[百川](https://www.nowcoder.com/jobs/detail/465315) · [DXC](https://dxctechnology.wd1.myworkdayjobs.com/en-US/DXCJobs/job/AI_51589643) · [阿里缓存岗](https://campus-talent.alibaba.com/campus/position/199909660004)
- 独立四组对照、真实编码器检索结果、MCP 客户端完整链路、任务服务生命周期和流式负载指标仍需主项目的集成与运行验收。现有训练校准和历史独立结果保留原范围与分母，新的运行报告更新完成状态和实测指标。[现有实施记录](EXECUTION_4090_2026-11-22.md) · [评测说明](BENCHMARK.md) · [后续计划](PROJECT_PLAN_4090_2026-11-21.md)
