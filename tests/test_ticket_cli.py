"""Exercise the public database and MCP CLI entry points."""

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest

from wll.ticket_tools import TicketTools


def test_ticket_database_and_mcp_stdio_cli(tmp_path):
    mcp = pytest.importorskip("mcp")
    from mcp.client.stdio import stdio_client

    data = {
        "data_kind": "synthetic",
        "customers": [{"tenant_id": "demo", "customer_id": "c1", "name": "Synthetic"}],
        "tickets": [{"tenant_id": "demo", "ticket_id": "t1", "customer_id": "c1",
                     "subject": "Synthetic", "description": "Synthetic",
                     "status": "open", "priority": "normal"}],
    }
    source = tmp_path / "synthetic.json"
    source.write_text(json.dumps(data))
    database = tmp_path / "tickets.sqlite"
    subprocess.run([
        sys.executable, "-m", "wll.cli", "ticket-init", "--database", str(database),
        "--synthetic-data-file", str(source),
    ], check=True, timeout=10)
    store = TicketTools(database, tenant_id="demo", permissions={"ticket:read"})
    assert store.dispatch({"name": "ticket_get", "arguments": {"ticket_id": "t1"}})["ok"]

    client_command = [
        sys.executable, "-m", "wll.cli", "ticket-mcp-client",
        "--database", str(database), "--tenant", "demo",
        "--permissions", "ticket:read", "--as-of", "2026-11-22",
    ]
    listing = subprocess.run(
        [*client_command, "--list-tools"],
        check=True, capture_output=True, text=True, timeout=15,
    )
    assert len(json.loads(listing.stdout)["result"]["tools"]) == 5
    denied_call = subprocess.run(
        [*client_command, "--action", json.dumps({
            "name": "ticket_update", "arguments": {
                "ticket_id": "t1", "expected_version": 1, "request_id": "client-request",
                "patch": {"status": "resolved"},
            },
        })],
        capture_output=True, text=True, timeout=15,
    )
    assert denied_call.returncode == 2
    assert json.loads(denied_call.stdout)["error"]["code"] == "permission_denied"

    async def exercise():
        parameters = mcp.StdioServerParameters(command=sys.executable, args=[
            "-m", "wll.cli", "ticket-mcp", "--database", str(database),
            "--tenant", "demo", "--permissions", "ticket:read",
            "--as-of", "2026-11-22",
        ])
        async with stdio_client(parameters) as (read, write):
            async with mcp.ClientSession(read, write, read_timeout_seconds=5) as session:
                await session.initialize()
                definitions = await session.list_tools()
                assert len(definitions.tools) == 5
                result = await session.call_tool("ticket_get", {"ticket_id": "t1"})
                assert result.structured_content["ok"] is True
                denied = await session.call_tool("ticket_update", {
                    "ticket_id": "t1", "expected_version": 1,
                    "request_id": "cli-request", "patch": {"status": "resolved"},
                })
                assert denied.is_error
                assert denied.structured_content["error"]["code"] == "permission_denied"

    asyncio.run(exercise())


@pytest.mark.parametrize("entry", ["module", "project"])
def test_batch_cli_opt_in_updates_and_reads_every_selected_row(tmp_path, entry):
    pytest.importorskip("mcp", reason="optional mcp==2.3.0 is required")
    from importlib.metadata import version

    if version("mcp") != "2.3.0":
        pytest.skip("the batch stdio client requires mcp==2.3.0")
    source = tmp_path / "authored-business.json"
    source.write_text(json.dumps({
        "data_kind": "synthetic",
        "customers": [{"tenant_id": "demo", "customer_id": "c", "name": "Synthetic operations"}],
        "tickets": [
            {"tenant_id": "demo", "ticket_id": ticket_id, "customer_id": "c",
             "subject": "Public selected record", "description": "Authored CLI business fixture",
             "status": "open", "priority": "normal"}
            for ticket_id in ("selected-a", "selected-b", "unselected")
        ],
    }), encoding="utf-8")
    database = tmp_path / "batch-cli.sqlite"
    subprocess.run([
        sys.executable, "-m", "wll.cli", "ticket-init", "--database", str(database),
        "--synthetic-data-file", str(source),
    ], check=True, capture_output=True, timeout=10)
    command = [sys.executable, "-m", "wll.mcp_client"] if entry == "module" else [
        sys.executable, "-m", "wll.cli", "ticket-mcp-client",
    ]
    command.extend([
        "--database", str(database), "--tenant", "demo", "--permissions", "ticket:read", "ticket:write",
        "--as-of", "2026-11-22", "--experimental-batch-updates",
    ])

    def action(name, arguments):
        run = subprocess.run([*command, "--action", json.dumps({"name": name, "arguments": arguments})],
                             capture_output=True, text=True, timeout=15)
        assert run.returncode == 0, run.stderr
        return json.loads(run.stdout)

    listing = subprocess.run([*command, "--list-tools"], capture_output=True, text=True, check=True, timeout=15)
    assert len(json.loads(listing.stdout)["result"]["tools"]) == 7
    arguments = {"tickets": [{"ticket_id": ticket_id, "expected_version": 1}
                             for ticket_id in ("selected-a", "selected-b")],
                 "patch": {"priority": "urgent"}, "request_id": "complete-selection"}
    committed = action("experimental_ticket_batch_update", arguments)
    assert committed["result"]["row_count"] == 2
    assert action("experimental_ticket_batch_update", arguments) == committed
    readback = action("experimental_ticket_batch_readback", {
        "ticket_ids": ["selected-b", "selected-a"], "request_id": "complete-selection",
    })["result"]
    assert [(row["ticket_id"], row["priority"], row["version"]) for row in readback["tickets"]] == [
        ("selected-a", "urgent", 2), ("selected-b", "urgent", 2),
    ]
    assert readback["committed_tickets"] == committed["result"]["tickets"]
    assert readback["matches_committed_version"] is True
    assert action("ticket_get", {"ticket_id": "unselected"})["result"]["ticket"]["version"] == 1


def test_registry_environment_cli_loads_verified_registry_and_public_arm_contract(tmp_path, monkeypatch, capsys):
    from wll import business_scenarios, cli, ticket_workflow
    from wll.protocol import fingerprint

    registry_path = tmp_path / "authored-registry.json"
    digest = "f" * 64
    loaded = []

    class PublicRegistryFixture:
        registry_sha256 = digest
        registration = {"data_kind": "synthetic", "plan": {"seeds": {"train": [41]}}}

        def case_for_task(self, task_id):
            raise AssertionError("Environment registration must not inspect a private task goal.")

    def load_registry(path, expected_sha256):
        loaded.append((path, expected_sha256))
        return PublicRegistryFixture()

    monkeypatch.setattr(business_scenarios, "load_business_registry", load_registry)
    monkeypatch.setattr(sys, "argv", [
        "wll", "benchmark-ticket-environment", "--business-registry", str(registry_path),
        "--business-registry-sha256", digest, "--experimental-batch-updates",
        "--steps", "8", "--tool-requests", "8", "--wall-seconds", "60",
    ])
    cli.main()
    registration = json.loads(capsys.readouterr().out)
    assert loaded == [(str(registry_path), digest)]
    assert registration["registry_sha256"] == digest
    assert registration["experimental_batch_updates"] is True
    assert registration["budgets"]["max_actions"] == registration["budgets"]["max_requests"] == 8
    assert registration["tool_schemas_sha256"] == fingerprint(
        ticket_workflow.workflow_tool_schemas(experimental_batch_updates=True),
    )
    assert registration["document_index"] == ticket_workflow._DOCUMENT_INDEX.registration()


@pytest.mark.parametrize("batch_updates", [False, True])
def test_registry_run_cli_routes_frozen_tasks_to_real_worker(tmp_path, monkeypatch, capsys, batch_updates):
    from wll import benchmark, business_scenarios, cli, ticket_workflow
    from wll.protocol import Task, fingerprint

    data = {
        "data_kind": "synthetic",
        "customers": [{"tenant_id": ticket_workflow.TENANT_ID, "customer_id": "c", "name": "Synthetic operations"}],
        "tickets": [{"tenant_id": ticket_workflow.TENANT_ID, "ticket_id": "selected-a", "customer_id": "c",
                     "subject": "Public selected ticket", "description": "Authored CLI registry fixture",
                     "status": "open", "priority": "normal", "assignee": None}],
    }
    case = ticket_workflow._Case("operations-cli_1", "Set selected-a to urgent and verify the update.",
                                 (("selected-a", (("priority", "urgent"),)),), initial_data=data)

    class PublicRegistryFixture:
        registry_sha256 = fingerprint({"kind": "authored-cli-registry-fixture"})
        registration = {"data_kind": "synthetic", "plan": {"seeds": {"train": [41]}}}

        def case_for_task(self, task_id):
            assert task_id == case.task_id
            return case

        def task_for_case(self, task_id, *, tools=None):
            assert task_id == case.task_id
            return Task(task_id, "operations-cli", "train", case.instruction,
                        supervisor=json.dumps({"tools": tools}, sort_keys=True))

        def tasks(self, split, *, tools=None):
            assert split == "train"
            return (self.task_for_case(case.task_id, tools=tools),)

    registry = PublicRegistryFixture()
    configuration = {"max_actions": 8, "max_requests": 8, "request_timeout": 2,
                     "wall_seconds": 60, "setup_seconds": 5, "cleanup_seconds": 2, "validation_seconds": 2}
    registration = ticket_workflow.business_environment_registration(
        registry, registry_sha256=registry.registry_sha256, experimental_batch_updates=batch_updates,
        **configuration,
    )
    plan = benchmark.build_plan(
        [case.task_id], model_id="not-executed-cpu-routing-fixture", environment_id=registration["environment_id"],
        expected_backend={"kind": "not_executed_cpu_fixture"}, seeds=[41], max_steps=8, temperature=0,
        prompt_version="ticket-json-v3", json_output=True,
    )
    plan_path = tmp_path / "routing-plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    monkeypatch.setattr(business_scenarios, "load_business_registry", lambda path, expected_sha256: registry)
    monkeypatch.setattr(cli, "LocalModel", lambda *arguments, **keywords: object())

    def run_routing_fixture(received_plan, received_sha, tasks, model, factory, *, output, memory):
        assert received_plan == plan and received_sha == fingerprint(plan)
        expected = registry.task_for_case(case.task_id, tools=ticket_workflow.workflow_tool_schemas(
            experimental_batch_updates=batch_updates,
        ))
        assert tasks == [expected]
        world = factory(tasks[0])
        try:
            assert world.environment_id == registration["environment_id"]
            assert world.public_metadata["tools"] == ticket_workflow.workflow_tool_schemas(
                experimental_batch_updates=batch_updates,
            )
            observation = json.loads(world.execute({"name": "business_query", "arguments": {
                "sql": "SELECT ticket_id, version FROM tickets ORDER BY ticket_id", "parameters": [],
            }}))
            assert observation["result"]["rows"] == [["selected-a", 1]]
        finally:
            world.close()
        return {"evidence_scope": "synthetic_cpu", "fixture_only": True, "model_calls": 0}

    monkeypatch.setattr(benchmark, "run_benchmark", run_routing_fixture)
    arguments = [
        "wll", "benchmark-ticket-run", "--plan", str(plan_path), "--plan-sha256", fingerprint(plan),
        "--business-registry", str(tmp_path / "authored-registry.json"),
        "--business-registry-sha256", registry.registry_sha256,
        "--tool-requests", "8", "--wall-seconds", "60", "--output", str(tmp_path / "unused-output"),
    ]
    if batch_updates:
        arguments.append("--experimental-batch-updates")
    monkeypatch.setattr(sys, "argv", arguments)
    cli.main()
    assert json.loads(capsys.readouterr().out) == {
        "evidence_scope": "synthetic_cpu", "fixture_only": True, "model_calls": 0,
    }


def test_ticket_benchmark_demo_runs_the_normal_cli(tmp_path):
    output = tmp_path / "demo"
    result = subprocess.run([
        sys.executable, "-m", "wll.cli", "benchmark-ticket-demo", "--output", str(output),
    ], check=True, capture_output=True, text=True, timeout=30)
    report = json.loads(result.stdout)
    assert report["evidence_scope"] == "synthetic_cpu"
    assert report["calibration_gate"]["status"] == "harness_only"
    assert report["scheduled"] == report["completed"] == report["successes"] == 8
    assert report["cost"]["business_worker_cost_complete"] is True
    assert report["cost"]["known_business_tool_calls"] > 40


@pytest.mark.parametrize(("prompt_version", "json_output"), [
    ("ticket-json-v1", False), ("ticket-json-v2", False), ("ticket-json-v3", True),
])
def test_frozen_ticket_prompt_versions_reach_episode_entry_point(
    tmp_path, monkeypatch, capsys, prompt_version, json_output,
):
    from wll import cli
    from wll.benchmark import build_plan, write_plan
    from wll.ticket_workflow import (
        TicketDemoModel,
        calibration_registration,
        calibration_tasks,
    )

    # The model substitute establishes CLI routing only.
    model = TicketDemoModel()
    registration = calibration_registration(wall_seconds=60)
    plan = build_plan(
        [task.task_id for task in calibration_tasks()], model_id=model.model_id,
        environment_id=registration["environment_id"], expected_backend=model.backend,
        max_steps=24, max_tokens=model.max_tokens, temperature=model.temperature,
        request_timeout=model.timeout, prompt_version=prompt_version,
        json_output=json_output,
    )
    plan_path = tmp_path / "plan.json"
    digest = write_plan(plan_path, plan)
    output = tmp_path / "run"
    def construct_model(*arguments, **configuration):
        assert configuration["json_output"] is json_output
        model.json_output = configuration["json_output"]
        return model

    monkeypatch.setattr(cli, "LocalModel", construct_model)
    monkeypatch.setattr(sys, "argv", [
        "wll", "benchmark-ticket-run", "--plan", str(plan_path),
        "--plan-sha256", digest, "--wall-seconds", "60", "--output", str(output),
    ])
    cli.main()
    report = json.loads(capsys.readouterr().out)
    assert report["completed"] == report["successes"] == 8
    episodes = [
        json.loads(line)["episode"]
        for line in (output / "episodes.jsonl").read_text().splitlines()
    ]
    assert all(episode["metadata"]["prompt_version"] == prompt_version for episode in episodes)


def test_json_output_plan_option_is_persisted_by_the_normal_cli(tmp_path, monkeypatch, capsys):
    from wll import cli

    task_ids = tmp_path / "task-ids.txt"
    task_ids.write_text("synthetic-train_1\n")
    backend = tmp_path / "backend.json"
    backend.write_text('{"kind":"cpu-plan-routing-check"}')
    output = tmp_path / "plan.json"
    monkeypatch.setattr(sys, "argv", [
        "wll", "benchmark-plan", "--task-ids-file", str(task_ids),
        "--backend-file", str(backend), "--model", "synthetic-model",
        "--environment-id", "synthetic-environment", "--prompt-version", "ticket-json-v3",
        "--json-output", "--output", str(output),
    ])
    cli.main()
    assert json.loads(capsys.readouterr().out)["scheduled"] == 1
    plan = json.loads(output.read_text())
    assert plan["budget"]["json_output"] is True
    assert plan["budget"]["prompt_version"] == "ticket-json-v3"


def test_suite_freeze_and_comparison_run_use_normal_cli(tmp_path, monkeypatch, capsys):
    from wll import cli
    from wll.benchmark import build_plan, write_plan
    from wll.ticket_suite import load_suite, suite_tasks

    path = tmp_path / "suite.json"
    monkeypatch.setattr(sys, "argv", [
        "wll", "ticket-suite-freeze", "--wall-seconds", "60", "--output", str(path),
    ])
    cli.main()
    frozen = json.loads(capsys.readouterr().out)
    suite = load_suite(path, frozen["suite_sha256"])
    tasks = [task for task in suite_tasks("test") if task.task_id == "ticketdesk-cross-ticket-gate_103"]

    class FinishedModel:
        model_id = "cpu-routing-check"
        max_tokens = 64
        temperature = 0.0
        timeout = 2.0

        def generate(self, messages, seed):
            return {
                "text": '{"name":"finish","arguments":{}}',
                "prompt_tokens": 1, "completion_tokens": 1, "backend": {"kind": "cpu-routing-check"},
            }

    model = FinishedModel()
    plan = build_plan(
        [task.task_id for task in tasks], model_id=model.model_id, split="test",
        environment_id=suite["environment_id"], expected_backend={"kind": "cpu-routing-check"},
        seeds=(17, 29), max_steps=24, max_tokens=model.max_tokens, temperature=model.temperature,
        request_timeout=model.timeout, prompt_version="ticket-json-v2",
        purpose="first_attempt_comparison",
    )
    plan_path = tmp_path / "plan.json"
    digest = write_plan(plan_path, plan)
    output = tmp_path / "run"
    monkeypatch.setattr(cli, "LocalModel", lambda *arguments, **configuration: model)
    monkeypatch.setattr(sys, "argv", [
        "wll", "benchmark-ticket-run", "--plan", str(plan_path), "--plan-sha256", digest,
        "--suite", str(path), "--suite-sha256", frozen["suite_sha256"],
        "--wall-seconds", "60", "--output", str(output),
    ])
    cli.main()
    report = json.loads(capsys.readouterr().out)
    assert report["scheduled"] == report["completed"] == report["successes"] == 2
    assert report["calibration_gate"]["status"] == "not_applicable"


def test_suite_cli_requires_registration_pair_before_loading_files(monkeypatch, capsys):
    from wll import cli

    monkeypatch.setattr(sys, "argv", [
        "wll", "benchmark-ticket-run", "--plan", "absent", "--plan-sha256", "absent",
        "--suite", "absent", "--output", "absent",
    ])
    with pytest.raises(SystemExit):
        cli.main()
    assert "--suite and --suite-sha256 are required together" in capsys.readouterr().err


def test_ticket_mcp_cli_defaults_to_builtin_bm25(monkeypatch):
    from wll import cli, ticket_mcp, vector_retrieval
    from wll.document_retrieval import SYNTHETIC_PRODUCT_DOCUMENTS, BM25Index

    captured = []
    transport = object()

    def server_factory(**configuration):
        captured.append(configuration)
        return transport

    async def run_stdio(server):
        assert server is transport

    def unexpected_encoder():
        raise AssertionError("Default BM25 must reach transport without an optional encoder.")

    monkeypatch.setattr(ticket_mcp, "create_server", server_factory)
    monkeypatch.setattr(ticket_mcp, "run_stdio", run_stdio)
    monkeypatch.setattr(vector_retrieval, "BGEEncoder", unexpected_encoder)
    monkeypatch.setattr(sys, "argv", [
        "wll", "ticket-mcp", "--database", "unused.sqlite", "--tenant", "demo",
        "--permissions", "ticket:read", "--as-of", "2026-11-22",
    ])
    cli.main()
    assert len(captured) == 1
    index = captured[0]["index"]
    assert type(index) is BM25Index
    assert index.registration() == BM25Index(SYNTHETIC_PRODUCT_DOCUMENTS).registration()


@pytest.mark.parametrize("algorithm", ["bm25", "dense", "hybrid"])
def test_ticket_mcp_cli_routes_custom_retriever_and_query_floors(
    tmp_path, monkeypatch, algorithm,
):
    from wll import cli, ticket_mcp, vector_retrieval
    from wll.vector_retrieval import (
        DocumentRetriever,
        EmbeddingSpec,
        build_vector_cache,
        load_documents,
    )

    class FixtureEncoder:
        """Harness-only vectors for public ticket-mcp configuration routing."""

        spec = EmbeddingSpec(
            backend="synthetic_test_double", model_id="synthetic://cli/mcp-retriever",
            revision="fixture-001", dimensions=2,
        )

        def __init__(self):
            self.document_calls = 0

        def encode_documents(self, texts):
            self.document_calls += 1
            return [
                (1.0, 0.0) if "defaults max_rows" in text else (-1.0, 0.0)
                for text in texts
            ]

        def encode_query(self, query):
            return (1.0, 0.0)

    documents_path = Path(__file__).resolve().parents[1] / "data/ticket-retrieval-documents.json"
    documents = load_documents(documents_path)
    encoder = FixtureEncoder()
    cache_path = tmp_path / "vectors.json"
    cache = build_vector_cache(documents, cache_path, encoder=encoder)
    cache_bytes = cache_path.read_bytes()
    encoder_constructions = []
    captured = []
    transport = object()

    def encoder_factory():
        encoder_constructions.append(True)
        return encoder

    def server_factory(**configuration):
        captured.append(configuration)
        return transport

    async def run_stdio(server):
        assert server is transport

    monkeypatch.setattr(vector_retrieval, "BGEEncoder", encoder_factory)
    monkeypatch.setattr(ticket_mcp, "create_server", server_factory)
    monkeypatch.setattr(ticket_mcp, "run_stdio", run_stdio)
    arguments = [
        "wll", "ticket-mcp", "--database", "unused.sqlite", "--tenant", "demo",
        "--permissions", "ticket:read", "--as-of", "2026-11-22",
        "--documents", str(documents_path), "--retrieval-method", algorithm,
        "--vector-cache", str(cache_path),
    ]
    if algorithm == "hybrid":
        arguments.extend(["--min-query-score", "0.032", "--minimum-dense-score", "0.9"])
    monkeypatch.setattr(sys, "argv", arguments)
    cli.main()
    assert len(captured) == 1
    index = captured[0]["index"]
    assert isinstance(index, DocumentRetriever)
    assert index.algorithm == algorithm
    assert index.documents == documents
    assert bool(encoder_constructions) is (algorithm != "bm25")
    if algorithm in {"dense", "hybrid"}:
        assert index.registration()["vector_cache_sha256"] == cache.cache_sha256
    if algorithm == "hybrid":
        assert index.registration()["retrieval"]["min_query_score"] == 0.032
        assert index.registration()["retrieval"]["minimum_dense_score"] == 0.9
    assert cache_path.read_bytes() == cache_bytes
    assert encoder.document_calls == 1


@pytest.mark.parametrize("arguments", [
    ["--retrieval-method", "hybrid"],
    ["--retrieval-method", "dense", "--min-query-score", "0.032"],
    ["--minimum-dense-score", "0.9"],
    ["--retrieval-method", "hybrid", "--vector-cache", "absent", "--minimum-dense-score", "nan"],
    ["--documents", "absent.json"],
    ["--documents", str(Path(__file__).resolve().parents[1] / "data/ticket-retrieval-dev-queries.json")],
    ["--retrieval-method", "unsupported"],
])
def test_ticket_mcp_cli_rejects_invalid_retrieval_before_server_start(monkeypatch, arguments):
    from wll import cli, ticket_mcp, vector_retrieval

    def unexpected_factory(*arguments, **configuration):
        raise AssertionError("Invalid retrieval configuration reached resource acquisition.")

    monkeypatch.setattr(ticket_mcp, "create_server", unexpected_factory)
    monkeypatch.setattr(vector_retrieval, "BGEEncoder", unexpected_factory)
    monkeypatch.setattr(sys, "argv", [
        "wll", "ticket-mcp", "--database", "unused.sqlite", "--tenant", "demo",
        "--permissions", "ticket:read", "--as-of", "2026-11-22", *arguments,
    ])
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2
