# 工单 Agent 评审复现指南

从仓库根目录在 Linux 上运行命令，使用 Python 3.11 或更新版本。先按 README 安装开发、API 和 MCP 依赖，再运行工单 CLI 演示。下面的 HTTP 和 MCP 示例使用临时目录、合成数据和本机进程，依赖装好后即可离线运行。 [安装与 CLI 演示](../README.md)

## 通过 HTTP 提交并核验持久化任务

在第一个终端激活虚拟环境，写入可信 runner 配置并启动服务。端口 8766 需要可用。子进程运行 README 中的同一个工单演示，其命令和输出目录由服务控制。

```bash
source .venv/bin/activate
workflow_demo="$(mktemp -d)"
python3 - "$workflow_demo/runner.json" <<'PY'
import json
import sys
from pathlib import Path

configuration = {
    "argv": [sys.executable, "-m", "wll.cli", "benchmark-ticket-demo", "--output", "{out}"],
    "cwd": str(Path.cwd()),
    "environment": {"LANG": "C.UTF-8", "CUDA_VISIBLE_DEVICES": ""},
    "inputs": {},
    "timeout_seconds": 60,
}
Path(sys.argv[1]).write_text(json.dumps(configuration), encoding="utf-8")
PY
python3 -m wll.cli serve-workflows \
  --runner-config "$workflow_demo/runner.json" --state "$workflow_demo/state" \
  --max-concurrency 1 --port 8766
```

服务启动后，在第二个终端从仓库根目录执行以下命令。第一次提交返回 HTTP 202，重复提交返回 HTTP 200 和同一个 `job_id`。状态查询最终返回 `completed`、已核验的聚合报告和一次子进程执行的成本。

```bash
source .venv/bin/activate
python3 - <<'PY'
from time import monotonic, sleep

import httpx

route = "/v1/workflows"
payload = {"request_id": "review-ticket-demo"}
with httpx.Client(base_url="http://127.0.0.1:8766", timeout=5, trust_env=False) as client:
    admitted = client.post(route, json=payload)
    assert admitted.status_code == 202, admitted.text
    job_id = admitted.json()["job_id"]
    retried = client.post(route, json=payload)
    assert retried.status_code == 200 and retried.json()["job_id"] == job_id, retried.text

    deadline = monotonic() + 60
    while True:
        job = client.get(f"{route}/{job_id}").raise_for_status().json()
        if job["status"] in {"completed", "failed", "cancelled", "interrupted_unknown"}:
            break
        if monotonic() >= deadline:
            raise TimeoutError(job)
        sleep(0.2)

assert job["status"] == "completed", job
report = job["result"]
assert report["evidence_scope"] == "synthetic_cpu", report
assert report["calibration_gate"]["status"] == "harness_only", report
assert report["first_attempts"] == report["successes"] == 8, report
assert report["recovered_suffixes"] == 0, report
assert job["process_cost"]["started_processes"] == 1, job
assert job["process_cost"]["accounting_complete"], job
print(job_id, job["status"], "synthetic_cpu/harness_only", "8/8 verified fixture attempts")
PY
```

在第一个终端按 Ctrl+C 停止服务。重新演示首次准入时，按上面的启动命令创建新的状态目录。取消与重启对账的验收场景见最后一节。接口返回聚合快照，SQLite 历史和子进程日志由服务保存在私有状态目录。 [接口契约](WORKFLOW_API.md) · [服务源码](../wll/workflow_api.py)

## 在一个 MCP 会话中检索、更新和读回

在已激活虚拟环境的仓库根目录创建一个合成工单。客户端启动官方 MCP 2.3.0 stdio 会话，并核验内置的五个工具契约。默认 BM25 索引使用内置合成产品文档。

```bash
mcp_demo="$(mktemp -d)"
cat > "$mcp_demo/tickets.json" <<'JSON'
{
  "data_kind": "synthetic",
  "customers": [{"tenant_id": "review", "customer_id": "demo", "name": "Synthetic account"}],
  "tickets": [{
    "tenant_id": "review", "ticket_id": "demo-ticket", "customer_id": "demo",
    "subject": "Synthetic support ticket", "description": "Local reviewer fixture",
    "status": "open", "priority": "normal"
  }]
}
JSON
python3 -m wll.cli ticket-init \
  --database "$mcp_demo/tickets.sqlite" --synthetic-data-file "$mcp_demo/tickets.json"
python3 - "$mcp_demo/tickets.sqlite" <<'PY'
import sys
from datetime import date

from wll.mcp_client import TicketMCPClient

with TicketMCPClient(
    sys.argv[1], tenant_id="review",
    permissions={"ticket:read", "ticket:write", "business:read"},
    as_of=date(2026, 11, 22),
) as client:
    assert len(client.list_tools()) == 5
    search = client.call_tool("document_search", {"query": "工单写入权限"})
    assert search["ok"], search
    hit = search["result"]["hits"][0]
    assert hit["doc_id"] == "ticketdesk-permissions" and hit["source"] and hit["version"], hit

    ticket = client.call_tool("ticket_get", {"ticket_id": "demo-ticket"})
    version = ticket["result"]["ticket"]["version"]
    rows = client.call_tool("business_query", {
        "sql": "SELECT status FROM tickets WHERE ticket_id = ?",
        "parameters": ["demo-ticket"],
    })
    assert rows["result"]["rows"] == [["open"]], rows
    arguments = {
        "ticket_id": "demo-ticket", "request_id": "review-update", "expected_version": version,
        "patch": {"status": "in_progress"},
    }
    updated = client.call_tool("ticket_update", arguments)
    assert updated["ok"] and client.call_tool("ticket_update", arguments) == updated, updated
    receipt = client.call_tool("ticket_readback", {
        "ticket_id": "demo-ticket", "request_id": "review-update",
    })["result"]
    assert receipt["matches_committed_version"], receipt
    assert receipt["committed_ticket"] == updated["result"]["ticket"], receipt
    assert receipt["committed_ticket"]["version"] == version + 1, receipt
    assert receipt["committed_ticket"]["status"] == "in_progress", receipt

assert client.cost_summary["cleanup_verified"], client.cost_summary
assert client.cost_summary["transport_errors"] == 0, client.cost_summary
print(hit["source"], hit["version"], receipt["committed_ticket"]["version"], "cleanup_verified")
PY
```

核对输出中的引用来源、文档版本、工单版本 2 和 `cleanup_verified`。这条链路验证合成环境下的 stdio、检索和业务工具。真实 BGE 编码与 RRF 另有 CPU 依赖、语料与向量缓存的绑定。历史 BGE 校准在 8 条训练不可回答查询中有 5 条无支持返回，相关数字和复现前提由原记录提供。 [MCP 客户端](MCP_CLIENT.md) · [检索入口与缓存](RETRIEVAL.md) · [历史实测](EXECUTION_OPTIMIZATION_2026-11-25.md)

## 核对取消、评测与训练边界

以下测试覆盖排队和运行取消、服务重启后的未知状态、MCP 版本冲突与重试，以及检索失败的分母。业务评测将初始观察不一致的配对排除在处理效应统计之外。即使样本自报成功，held-out 来源也会在训练导出阶段被拒绝。编码保留上下文，损失只监督最后一个助手动作。

```bash
CUDA_VISIBLE_DEVICES= PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q \
  tests/test_workflow_api.py::test_bounded_dispatch_and_cancel_only_admitted_owned_jobs \
  tests/test_workflow_api.py::test_real_http_owner_crash_preserves_original_admission_and_reports_unknown_cost \
  tests/test_mcp_client.py::test_real_stdio_all_five_tools_version_conflicts_idempotency_and_readback \
  tests/test_retrieval_calibration.py::test_failed_queries_remain_in_denominators_without_abstention_credit \
  tests/test_business_study.py::test_observation_mismatch_is_not_a_treatment_effect \
  tests/test_prepare_business_training.py::test_heldout_source_is_rejected_even_if_its_success_flag_is_true \
  tests/test_token_labels.py::test_only_final_assistant_tokens_are_supervised
```

这些 CPU 检查验证程序行为。真实模型的开发集结果记录可比较的配对、触发上下文上限的尝试、误报完成和成本。训练审计可复核 4,096 token 上限剔除了哪些工具的监督目标。单条合成轨迹的 CPU 回归可以单独核验引用化前后的保留量和目标 mask。 [开发集复验结果](RESULTS.md#上下文修复后的工单开发集复验) · [业务评测协议](BUSINESS_STUDY_PROTOCOL.md) · [CPU 监督覆盖回归](DATA_AUDIT.md#cpu-回归晚段工具监督)
