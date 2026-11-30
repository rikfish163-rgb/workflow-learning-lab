# Experimental workflow job API

该接口把可信 benchmark 子进程登记为本地持久化 job，提供提交、状态、
取消和聚合结果。SQLite 历史、runner 配置、stdout、stderr 和运行目录保存在
专用私有目录。`completed` 表示子进程退出并完成聚合报告校验。
实验完成率、失败数、未知结果和恢复后缀计数由 `result` 中的独立指标表示。
CPU fixture 的结果使用 `synthetic_cpu` 和 `harness_only`。

接口稳定性为 experimental。路由使用 `/v1/workflows`，
OpenAPI operation ID 使用 `experimental_workflow_*`，
返回 schema 使用 `wll-workflow-*-experimental-v1`。
接口、存储和集成入口目前供本地单个操作者使用。

## Factory 和主 CLI 集成

`wll.workflow_api` 的模块导入、配置解析和 CLI help 使用 stdlib。
`create_app` 调用时导入 FastAPI，`serve_workflows` 调用时导入 Uvicorn。
主 CLI 的 `serve-workflows` 分支已委托 `main(argv)`。
可信服务调用方也可以使用以下 factory 和服务入口。

```python
from wll.workflow_api import TrustedRunner, create_app, serve_workflows

runner = TrustedRunner(
    argv=(
        python_executable,
        "-B", "-m", "wll.cli", "benchmark-ticket-run",
        "--plan", str(frozen_plan),
        "--plan-sha256", frozen_plan_sha256,
        "--suite", str(frozen_suite),
        "--suite-sha256", frozen_suite_sha256,
        "--tool-requests", str(registered_tool_requests),
        "--tool-rpc-timeout", "{rpc_timeout}",
        "--wall-seconds", str(registered_wall_seconds),
        "--output", "{out}",
    ),
    cwd=repository_directory,
    environment=trusted_environment,
    inputs={"rpc_timeout": {"registered": str(registered_rpc_timeout)}},
    timeout_seconds=3600,
    terminate_seconds=0.5,
)

app = create_app(private_state_directory, runner, max_concurrency=2)

# 可信服务调用方可通过此入口启动并管理 app lifespan。
serve_workflows(
    state_directory=private_state_directory,
    runner=runner,
    max_concurrency=2,
    port=8766,
)
```

上述路径、hash、工具预算、模型 endpoint 和环境变量由服务配置提供。
现有 `benchmark-ticket-run` 校验 plan、suite hash、冻结 partition、
scenario 子集、seeds 和执行预算。保留原 8 任务入口的配置可以省略
`--suite` 和 `--suite-sha256`。已检查的 CLI 使用 `--output`。
可信适配器支持其他 runner 所声明的 `--out` 或 `--run-id` 参数，
这些参数通过服务端 argv 模板配置。

`WorkflowService(state_directory, runner, max_concurrency=2, report_loader=...)`
也可供 stdlib 调用方使用。调用方依次调用 `start()`、`admit()`、
`status()`、`summary()`、`cancel()` 和 `close()`。
`admit(request_id, inputs)` 返回 `(snapshot, created)`。
服务对象在 `start()` 时获取资源，在 `close()` 时停止派发并回收其子进程。
FastAPI factory 通过 lifespan 完成这些操作。

默认 `report_loader` 调用现有 `report_benchmark(run_directory)`，
从私有 journals 重算并校验 aggregate。factory 允许可信调用方提供
具有相同聚合字段契约的 loader。返回值仍经过 `sanitize_report`。

## 服务入口

主 CLI 提供 `serve-workflows` 命令，通过 `wll.workflow_api.main(argv)`
解析可信配置并启动服务。

```bash
python3 -m wll.cli serve-workflows \
  --runner-config /private/workflow-runner.json \
  --state /private/workflow-jobs \
  --max-concurrency 2 \
  --port 8766
```

独立模块入口也接受这四个参数。

```bash
python3 -m wll.workflow_api \
  --runner-config /private/workflow-runner.json \
  --state /private/workflow-jobs \
  --max-concurrency 2 \
  --port 8766
```

`serve_workflows` 绑定 `127.0.0.1`，使用一个 Uvicorn worker。
服务需要 POSIX `waitid(WNOWAIT)`、`wait4`、进程组和本地 `flock` 支持。
安装现有 optional API dependencies 后可以运行该入口。

```bash
pip install -e '.[api]'
```

`--runner-config` 是服务操作者维护的 JSON，字段对应 `TrustedRunner`。
`argv` 是字符串数组，`cwd` 是既有目录，`environment` 是显式环境字典。
`inputs` 为公开 selector 到可信参数值的有限映射。
`timeout_seconds` 和 `terminate_seconds` 必须为有限正数。

```json
{
  "argv": [
    "/home/dianrobot/workflowlearninglab/.venv/bin/python3",
    "-B", "-m", "wll.cli", "benchmark-ticket-demo",
    "--output", "{out}"
  ],
  "cwd": "/home/dianrobot/workflowlearninglab",
  "environment": {"LANG": "C.UTF-8"},
  "inputs": {},
  "timeout_seconds": 120,
  "terminate_seconds": 0.5
}
```

此示例运行真实 CPU 子进程中的既有 synthetic demo。它验证服务和 benchmark
harness 的连接，报告的 scope 保持 `synthetic_cpu`。
真实模型运行需要操作者配置冻结计划与对应可信 runner。
涉及 AppWorld 的 runner 应使用项目既有受约束 Docker 执行路径并保留上游检查。

模板只替换完整 argv token。`{out}` 是该 job 私有目录下尚未创建的
`run` 路径，`{run_id}` 是服务生成的 opaque job ID，
`{request_id}` 是已校验的请求 ID。其他 placeholder 绑定声明的 run input。
配置必须使用 `{out}`，每个声明的 input 必须用于 argv。
可执行文件是固定 token。`Popen` 使用 `shell=False`。

## HTTP 契约

| 方法和路由 | 行为 |
| --- | --- |
| `POST /v1/workflows` | 原子登记 request ID 和规范化 payload，首次返回 202，匹配重试返回 200 |
| `GET /v1/workflows` | job 状态数量和累计 process cost |
| `GET /v1/workflows/{job_id}` | job 状态、脱敏历史、process cost 和聚合结果快照 |
| `POST /v1/workflows/{job_id}/cancel` | 取消已登记排队 job，或通知当前活跃 job 的执行者终止其进程组 |

提交只接受 `request_id` 和 `inputs`。

```json
{
  "request_id": "ticket-calibration-001",
  "inputs": {"rpc_timeout": "registered"}
}
```

ID 和 selector 使用 `[A-Za-z0-9][A-Za-z0-9._-]{0,63}`，区分大小写。
input 名称使用 `[a-z][a-z0-9_]{0,63}`。所有声明的 input 都必须提供。
当配置的 `inputs` 为空时，请求可省略 `inputs`，其规范化值为 `{}`。
command、argv、shell、cwd、environment、env、tenant 和服务生成的身份、
输出字段属于服务配置边界。

成功提交返回 `job_id` 和 `Location`。状态包含 `status`、`error_code`、
`result`、`process_cost` 和 `history`。
history 只包含全局递增的 `sequence`、事件名和 Unix 时间戳。
状态依次覆盖 `queued`、`starting`、`running`、`validating` 及终态
`completed`、`failed`、`cancelled`、`interrupted_unknown`。
取消和服务关闭期间还会出现 `cancelling` 和 `interrupting`。

不同 payload 复用既有 request ID 返回 409。
结构或声明 input 校验失败返回 422。未知 job 返回 404。
错误响应只包含固定错误 code。
cancel 接受空 body 或 `{}`，对既有终态 job 返回原快照。
活跃 job 接受取消后，状态查询、匹配的提交重试、取消重试和汇总都显示
`cancelling`，直到写入终态。进程回收和报告校验仍记录在 `history` 和
`process_cost` 中。

## 持久化、重启和执行所有权

SQLite 使用 WAL 和 `synchronous=FULL`。首次登记在一个事务中保存
规范化 payload、已解析可信 argv/cwd/environment、执行期限和 `admitted`
事件。该事务提交后才唤醒派发器。重试比较原 payload，
沿用首个绑定、job ID 和执行配置。
已登记的匹配重试在服务配置改变后仍返回原 job。
新的请求使用当前声明的 input 规则。

状态从 append-only ordered events 重建。派发器按 admission 顺序取工作，
先提交 `dispatch_started`，再启动子进程。`max_concurrency` 限制当前 owner
占用的执行槽，槽位在子进程回收和报告处理结束后释放。
排队取消提交终态事件后结束该 admission。

每个子进程使用 `start_new_session=True` 创建进程组。
活跃取消和服务关闭通过内存中当前执行者的控制对象传递。
执行者向自己启动的进程组发送 TERM，等待配置的 grace，再发送 KILL。
正常 leader 退出时也清理该组中剩余的子进程。
`waitid(WNOWAIT)` 保留 leader 身份直到最后一次 group signal，
随后 `wait4` 回收 leader 并取得独立 resource usage。

服务关闭会停止派发，终止并回收活跃子进程，将其记录为
`interrupted_unknown`，保留排队 admission。
服务启动取得本地独占文件锁后，将此前已经派发且缺少终态的 job
记录为 `interrupted_unknown`，继续派发原有排队 admission。
进程启动与 `process_started` 提交之间发生崩溃时，启动结果保持未知。
重启后的 job 状态保留该不确定性。

## 聚合与成本

默认 loader 在进程组清理、leader 回收后重算报告，保存经校验的聚合快照。
允许字段包括 scope、plan hash、run status、attempt 数、完成率及区间、
已知失败、基础设施错误、未知结果、first attempt、recovered suffix、
生成、重放、执行、验证成本、受限 business tool 计数和 latency。
缺失的旧报告字段用 `null` 表示。
校准 gate 仅保留枚举状态，解释文字由服务按 scope 生成。

process cost 单独记录 launch attempt、启动、回收、启动失败、跳过启动、
待确认启动结果、未回收进程、非零退出、已观察 wall time、已知 user/system
CPU 秒数、stdout/stderr 字节数、报告校验调用、失败和已观察校验时间。
`observed_process_seconds` 包含 group cleanup 和回收时间。
`wait4` 的 CPU 计数对应 leader，以及 leader 已回收的后代成本。
其他后代的 CPU 成本保持在此计数的覆盖范围之外。
generation、replay、execution、evaluation 和工具成本保留在 benchmark aggregate。

非零退出、deadline 和报告不可用进入 `failed`。
有效的部分报告仍可保留已知失败与未知结果。
崩溃前缺少回收或校验结束记录时，已观察成本继续累计，
`accounting_complete` 为 `false`，相应 pending/unreaped 计数保持可见。
这些运行状态描述服务执行，模型任务 outcome 使用报告的独立分母和指标。

## 验证与限制

`tests/test_workflow_api.py` 覆盖正常 HTTP 请求、并发重复提交与冲突、
input 边界、进程失败、报告字段泄漏、timeout、活跃和排队取消、leader
退出后的 group cleanup、正常关闭、真实 Uvicorn owner 崩溃及排队恢复。
测试运行固定可信 CPU 子进程，并通过独立模块服务入口运行既有 ticket demo。
CPU 测试的计数和得分属于 harness 证据。

主任务回传的真实 Uvicorn 主 CLI 集成验证通过
`python3 -m wll.cli serve-workflows` 运行了既有 ticket demo。
相同 `request_id` 的并发 HTTP 提交返回 202/200 和同一 `job_id`，
`process_cost.reaped_processes` 为 1，
`process_cost.accounting_complete` 为 `true`，服务退出码为 0。
该集成验证使用 CPU harness，运行报告的 scope 为 `synthetic_cpu`。

```bash
python3 -m pytest tests/test_workflow_api.py
python3 -m pytest
python3 -m ruff check .
```

服务支持同一台机器的一个本地 owner。`flock` 用于阻止该 store 的同时启动。
其保证范围是本地进程所有权和事务化登记。跨机器部署、cluster fencing
和 exactly-once 执行需要对应实现与验证。

owner 被强制杀死时，其子进程可能继续存活。新 owner 保存未知 outcome，
对旧 PID 的处理交给操作者确认实际进程身份后完成。
并发上限覆盖当前 owner 的执行槽。重启前遗留进程需要单独清理。
可信 runner 的子进程应留在所创建的进程组中。

HTTP 服务供同一操作者使用，job ID 用于关联其本地请求。
面向多个操作者的认证、授权和独立存储上下文由主任务明确设计。
