"""CPU-only ticket export fixtures for actor-prefix receipt admission."""

import json
from types import SimpleNamespace

import pytest

from scripts.prepare_business_training import export_business_training, training_collection_plan
from wll.benchmark import build_plan, run_benchmark
from wll.prompt_context import CONTEXT_POLICY, compact_observations
from wll.protocol import Task, fingerprint
from wll.ticket_workflow import TicketEnvironment, business_environment_registration


def collect_fixture(tmp_path, *, managed, capacity=8192):
    # Distinct initial prompts distinguish attempts even when both follow the same actions.
    tasks = [Task(f"fixture_{i}", "fixture", "train", f"Check empty selection number {i}.") for i in (1, 2)]
    by_id = {task.task_id: task for task in tasks}
    registration = {
        "plan": {"families": [{"split": split, "scenario_id": name} for split, name in
                              [("train", "fixture"), ("dev", "unused-dev"), ("test", "unused-test")]],
                 "train_collection_pilot_task_ids": list(by_id)},
        "data_kind": "synthetic_cpu_fixture", "sources": {"records": []}, "sources_sha256": "a" * 64,
    }
    registry = SimpleNamespace(
        registration=registration, registry_sha256=fingerprint(registration),
        tasks=lambda split, tools: tasks if split == "train" else (),
        task_for_case=lambda task_id, tools: by_id[task_id],
        case_for_task=lambda task_id: SimpleNamespace(initial_data=None, fixture="none", changes=()),
    )
    collection = training_collection_plan(registry)
    environment = business_environment_registration(registry)
    # Match the export's provenance schema while explicitly identifying the temporary test backend.
    backend = {"kind": "cpu_contract_fixture", "model_repo": "Qwen/Qwen3.5-9B",
               "plan_sha256": "a" * 64, "gpu_uuid": "CPU-fixture"}
    policy = {"policy": CONTEXT_POLICY, "context_tokens": capacity, "reserved_generation_tokens": 64}
    requests = []

    class Actor:
        model_id = "contract-fixture"
        context_policy = CONTEXT_POLICY if managed else None
        context_tokens = capacity
        max_tokens = 64
        temperature = 0
        timeout = 10

        def generate(self, messages, seed):
            prepared = compact_observations(messages)[0] if managed else list(messages)
            requests.append(prepared)
            count = sum(len(message["content"]) for message in prepared)
            raw = ('```\n{"name":"business_query","arguments":{"sql":"SELECT ticket_id FROM tickets WHERE 0",'
                   '"parameters":[]}}\n```' if len(messages) == 2 else '{"name":"finish","arguments":{}}')
            result = {"text": raw, "prompt_tokens": count, "completion_tokens": 1, "backend": backend}
            if managed:
                result["context_preparation"] = {
                    **policy, "messages_sha256": fingerprint(prepared),
                    "raw_prompt_tokens": sum(len(message["content"]) for message in messages),
                    "prepared_prompt_tokens": count,
                }
            return result

    actor = Actor()
    plan = build_plan(
        list(by_id), model_id=actor.model_id, environment_id=environment["environment_id"],
        expected_backend=backend, split="train", seeds=collection["seeds"], max_steps=2,
        max_tokens=actor.max_tokens, temperature=actor.temperature, request_timeout=actor.timeout,
        prompt_version="ticket-json-v2", purpose="first_attempt_comparison",
        excluded_scenarios=["unused-dev", "unused-test"], context_management=policy if managed else None,
    )
    run = tmp_path / "run"
    report = run_benchmark(plan, fingerprint(plan), tasks, actor,
                           lambda task: TicketEnvironment(task, registry=registry), output=run)
    assert report["successes"] == 2
    gpu = tmp_path / "cpu-receipt.json"
    gpu.write_text(json.dumps({"plan_sha256": backend["plan_sha256"], "gpu": {"gpu_uuid": "CPU-fixture"},
                               "status": "service_closed", "observed_process_seconds": 0}))
    budgets = {"generation": plan["budget"], "business": {}}
    if managed:
        budgets["context_tokens"] = policy["context_tokens"]
    return {
        "run": run, "registry": registry, "collection": collection, "collection_sha256": fingerprint(collection),
        "gpu_receipt": gpu, "output": tmp_path / "export",
        "protocol_contract": {"role": "protocol", "data_plan_sha256": collection["data_plan_sha256"],
                              "fixed_budgets": budgets},
    }, requests


@pytest.mark.parametrize("managed", [True, False], ids=["context-managed", "legacy"])
def test_business_export_admits_empty_selection_and_finish(tmp_path, managed):
    arguments, requests = collect_fixture(tmp_path, managed=managed)
    report = export_business_training(**arguments)
    assert report["verified_first_attempts"] == 2 and report["verified_rows"] == 4
    rows = [json.loads(line) for line in (arguments["output"] / "rows.jsonl").read_text().splitlines()]
    assert [row["step_index"] for row in rows] == [0, 1, 0, 1]
    if managed:
        assert [row["messages"][:-1] for row in rows] == requests
    else:
        assert rows[1]["messages"][2]["content"] == rows[0]["messages"][-1]["content"]
    assert all("messages_sha256" not in str(row["messages"]) for row in rows)


@pytest.mark.parametrize("damage", ["missing", "wrong_attempt", "wrong_usage", "protocol_capacity", "unregistered"])
def test_business_export_rejects_unwitnessed_actor_prompt_before_replay(tmp_path, damage):
    arguments, _ = collect_fixture(tmp_path, managed=damage != "unregistered")
    path = arguments["run"] / "events.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()]
    finishes = [event for event in events if event["event"] == "generation_returned" and event["generation_index"] == 1]
    if damage == "missing":
        del finishes[0]["context_preparation"]
    elif damage == "wrong_attempt":
        finishes[0]["context_preparation"] = finishes[1]["context_preparation"]
    elif damage == "wrong_usage":
        finishes[0]["context_preparation"]["prepared_prompt_tokens"] -= 1
    elif damage == "protocol_capacity":
        arguments["protocol_contract"]["fixed_budgets"]["context_tokens"] += 1
    else:
        finishes[0]["context_preparation"] = {"policy": CONTEXT_POLICY}
    path.write_text("".join(json.dumps(event) + "\n" for event in events))
    with pytest.raises(ValueError, match="captured request evidence differs at step 1|frozen policy"):
        export_business_training(**arguments)
    evidence = json.loads((arguments["output"] / "replay-evidence.json").read_text())
    assert evidence["status"] == "failed" and evidence["attempts"] == []
    assert not (arguments["output"] / "rows.jsonl").exists()


def test_business_export_rejects_metered_request_over_the_frozen_capacity(tmp_path):
    arguments, _ = collect_fixture(tmp_path, managed=True, capacity=128)
    with pytest.raises(ValueError, match="captured request evidence differs at step 0"):
        export_business_training(**arguments)
    assert not (arguments["output"] / "rows.jsonl").exists()
