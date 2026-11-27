# 基线评测与聚合报告

本入口用于在新环境中登记和运行无经验首试基线。任务标识、种子、模型、推理后端、
执行环境、生成预算和校准门槛在执行前冻结。CodeAct 使用现有 Docker worker，
原生 AppWorld 与工单工作流分别使用预绑定 JSON 工具和可信执行子进程。
任务正文、动作和观察保存在权限受限的运行目录，聚合报告可供人工审查和 API 查询。
历史实验记录继续由各自的原登记与审计脚本管理。

安装开发与可选 API 依赖后，可先运行公开合成演示。

```bash
source .venv/bin/activate
python3 -m pip install -e '.[dev,api]'
python3 -m wll.cli benchmark-demo --output output/benchmark-demo-001
python3 -m wll.cli benchmark-report \
  --run output/benchmark-demo-001 \
  --output output/benchmark-demo-001-recomputed.json
python3 -m wll.cli serve-report --run output/benchmark-demo-001 --port 8765
```

演示覆盖正常完成、步数耗尽、提前自报完成、模型传输故障和生成格式失败五种路径。
`evidence_scope=synthetic_cpu` 和 `calibration_gate.status=harness_only` 表明这些结果
验证的是评测程序行为。演示动作只由确定的合成模型返回，合成环境用显式分支处理动作。
真实模型产生的 Python 经既有受限 Docker worker 执行。

HTTP 入口为 `GET /healthz`、`GET /v1/report` 和 Prometheus 格式的 `GET /metrics`。
服务启动时从日志重算并冻结一份聚合报告，每个请求读取同一份报告快照。
`http://127.0.0.1:8765/docs` 提供接口说明。当前服务采用本机 loopback 绑定，
适合作为评测结果查询与指标导出的工程演示。

真实基线需要准备私有的训练场景任务标识、已使用场景排除清单、推理后端身份 JSON、
AppWorld 数据和不可变 Docker 镜像 ID，然后创建新的登记文件。
`backend.json` 中的对象应与模型服务返回的 `backend` 完全一致。

```bash
python3 -m wll.cli benchmark-plan \
  --task-ids-file private-state/baseline-task-ids.txt \
  --excluded-scenarios-file private-state/used-scenarios.txt \
  --model MODEL_ID \
  --environment-id sha256:IMAGE_DIGEST \
  --backend-file private-state/backend.json \
  --seeds 17 29 41 \
  --steps 30 --max-tokens 512 --request-timeout 180 \
  --min-scenarios 8 --min-success-rate 0.1 --max-success-rate 0.9 \
  --output private-state/baseline-plan-001.json
```

命令返回登记的 `plan_sha256`，执行时传入该值。
同名登记与运行目录采用独占创建。任务按冻结顺序加载，每个任务与种子创建新环境。
请求超时沿用模型客户端的请求限制，程序记录实际耗时。

```bash
python3 -m wll.cli benchmark-run \
  --plan private-state/baseline-plan-001.json \
  --plan-sha256 PLAN_SHA256 \
  --data-dir data/appworld \
  --deps-dir private-state/appworld-deps \
  --image wll-appworld:local \
  --endpoint http://127.0.0.1:18876/v1 \
  --output output/baseline-001
```

可选的 `--resource-cost-file` 接受形如
`{"gpu_seconds": 3600, "source": "private GPU lease receipt"}` 的外部成本回执。
报告保留该成本的来源。GPU 租约和空闲检查由原环境的资源控制器负责，
本入口面向已经运行、通过本机或 SSH tunnel 访问的推理服务。

运行目录包含下列文件。

| 文件 | 用途 |
| --- | --- |
| `plan.json` | 冻结的场景标识、预算、模型与后端身份 |
| `tasks.json` | 私有任务元数据及其摘要绑定 |
| `events.jsonl` | 持久记录尝试、生成、执行、评分和终态 |
| `steps.jsonl` | 私有动作与观察 |
| `episodes.jsonl` | 完成且可靠关闭后的首试记录 |
| `manifest.json` | 登记摘要、代码摘要、日志版本、运行状态及外部成本 |
| `report.json` | 从登记与日志重算的聚合报告 |

报告记录完成、已知失败、基础设施错误、未知结果和未启动任务。
存在未知结果时，整体成功率保留为空，并给出已安排任务的成功率上下界。
完整 episode 落盘后、尝试提交前发生中断时，报告记录 `uncommitted_episodes`，
相应结果保留为未知。评分开始事件在调用前持久化，进程终止后可重算
`evaluation_calls` 与 `pending_evaluation_calls`，未返回评分的耗时保留未知。
读取第一版日志时兼容既有评分结束事件，未完结运行通过
`evaluation_call_accounting_complete=false` 标注评分调用计数的限制。
`model_reported_complete` 统计进入已终止状态的首试，包括显式失败声明。
`false_completion_count` 统计已终止但评分失败的首试，扣除能从最后一条独立动作
确认的显式 `status="fail"` 声明。完整的终止声明与显式失败计数同时保存在诊断摘要中。
成本包括失败尝试中已返回的 token、没有返回的调用、生成和执行延迟、独立评分耗时。
一条执行请求可能触发多个 AppWorld API，所以 `execution_requests` 的单位是动作派发。
生成延迟按模型客户端的一次完整请求往返计算，包含失败和拒绝调用的已观察耗时。
TTFT、TPOT 和多并发吞吐需要推理服务另行测量。缺失响应的 token 成本保留未知。

校准门槛检查研究终态、结果完整性、场景数量和无经验基线成功率，
默认四个场景与 10%–90% 为可调整的工程设置。
正式研究应在运行前确定相应门槛。通过校准后，可以另行登记场景独立的经验迁移实验。
第三版日志将执行环境关闭、业务工具和原生 worker 成本以及私有关闭回执单独持久化。
报告保留执行关闭与独立评分耗时，并兼容前两版日志。
报告 API 读取聚合快照，私有动作、观察和关闭回执由运行目录管理。

## 工单工作流入口

工单校准队列采用四个训练场景族，共八个任务与种子 17。
工具包括 `document_search`、`ticket_get`、`business_query`、
`ticket_update`、`ticket_readback` 和完成声明。
工具执行结束后，控制器独立读取业务数据库校验终态。

```bash
python3 -m wll.cli benchmark-ticket-demo --output output/ticket-demo-001
python3 -m wll.cli benchmark-ticket-environment \
  --steps 24 --tool-requests 24 --wall-seconds 900
```

真实模型运行前，将环境命令返回的完整 JSON 保存为私有登记，
使用其中的 `environment_id` 创建 `benchmark-plan`。
任务列表须与登记中的校准队列一致，使用
`--prompt-version ticket-json-v1 --seeds 17`。
工单基线执行命令为 `benchmark-ticket-run`，采用与登记相同的工具预算。

```bash
python3 -m wll.cli benchmark-ticket-run \
  --plan private-state/ticket-plan-001.json \
  --plan-sha256 PLAN_SHA256 \
  --tool-requests 24 --tool-rpc-timeout 2 --wall-seconds 900 \
  --endpoint http://127.0.0.1:19001/v1 \
  --output output/ticket-baseline-001
```

工单数据、产品文档与错误注入为合成业务材料。
演示模型通过确定性规则生成动作，报告标记为 `synthetic_cpu`。
真实模型基线、成功轨迹重放与训练采用各自的新登记。

## 原生 AppWorld 入口

`benchmark-native-environment` 绑定源代码、私有 AppWorld 资产、
worker 解释器与执行预算。`benchmark-native-run` 在冻结任务标识后
只向模型投影公开元数据，并为每次尝试创建新原生环境。
评分前关闭执行进程、核验关闭回执和进程状态，再启动独立评分器。

真实 4090 环境、模型校验和当前实验范围见实施记录。
[4090 工单 Agent 实施记录](EXECUTION_4090_2026-11-22.md)
