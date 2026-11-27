"""CPU harness coverage for scenario roles and trusted JSON workflow execution."""

import json
from collections import Counter
from dataclasses import replace

import pytest

from wll.protocol import assert_disjoint, fingerprint
from wll.ticket_suite import (
    SEEDS,
    case_for_task,
    freeze_suite,
    load_suite,
    suite_cases,
    suite_registration,
    suite_tasks,
)
from wll.ticket_workflow import TENANT_ID, TicketEnvironment, calibration_tasks


def call(world, name, **arguments):
    return json.loads(world.execute({"name": name, "arguments": arguments}))


def complete_case(world, case):
    """Test-controller oracle exercising public actions in a CPU fixture."""
    for index, (ticket_id, fields) in enumerate(case.changes):
        patch = dict(fields)
        current = call(world, "ticket_get", ticket_id=ticket_id)["result"]["ticket"]
        arguments = {
            "ticket_id": ticket_id, "expected_version": current["version"],
            "request_id": f"test-write-{index}", "patch": patch,
        }
        result = call(world, "ticket_update", **arguments)
        if result.get("error", {}).get("code") == "version_conflict":
            current = call(world, "ticket_get", ticket_id=ticket_id)["result"]["ticket"]
            arguments.update(expected_version=current["version"], request_id=f"test-new-{index}")
            result = call(world, "ticket_update", **arguments)
        if result.get("error", {}).get("code") == "temporary_failure":
            result = call(world, "ticket_update", **arguments)
        assert result["ok"] is True
        assert call(
            world, "ticket_readback", ticket_id=ticket_id, request_id=arguments["request_id"],
        )["result"]["matches_committed_version"] is True
    assert call(world, "finish")["ok"] is True
    assert world.evaluate() is True


def test_scenario_roles_and_seed_rosters_are_disjoint_before_collection():
    partitions = [suite_tasks(role) for role in SEEDS]
    assert [len(tasks) for tasks in partitions] == [96, 8, 12]
    assert_disjoint(*partitions)
    assert {task.scenario_id for task in calibration_tasks()} <= {
        task.scenario_id for task in partitions[0]
    }
    assert [len({task.scenario_id for task in tasks}) for tasks in partitions] == [8, 4, 4]
    assert all(
        task.split == role for role, tasks in zip(SEEDS, partitions, strict=True)
        for task in tasks
    )
    assert SEEDS == {"train": (17,), "dev": (17,), "test": (17, 29)}
    assert Counter(case.fixture for case in suite_cases() if case.split == "train") == {
        "none": 32, "version_conflict_once": 32, "temporary_update_once": 32,
    }


def test_each_required_patch_changes_initial_state():
    for case in suite_cases():
        initial = {
            row["ticket_id"]: row for row in case.initial_data["tickets"]
            if row["tenant_id"] == TENANT_ID
        }
        for ticket_id, patch in case.changes:
            assert any(initial[ticket_id][name] != value for name, value in patch)


@pytest.mark.parametrize("fixture", [None, "none", "temporary_update_once"])
def test_freeze_load_preserves_source_roles_data_and_fixture(tmp_path, fixture):
    path = tmp_path / "suite.json"
    digest = freeze_suite(path, fixture=fixture)
    assert digest == fingerprint(suite_registration(fixture=fixture))
    registration = load_suite(path, digest)
    assert registration["fixture_override"] == fixture
    assert path.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        freeze_suite(path, fixture=fixture)
    registration["scenario_roles"][0]["partition"] = "test"
    path.write_text(json.dumps(registration))
    with pytest.raises(ValueError, match="changed"):
        load_suite(path, digest)
    with pytest.raises(ValueError, match="roles"):
        load_suite(path, fingerprint(registration))


@pytest.mark.parametrize("case", suite_cases(), ids=lambda case: case.task_id)
def test_all_family_variants_can_finish_in_fresh_trusted_worlds(tmp_path, case):
    world = TicketEnvironment(case.task_id, work_dir=tmp_path, max_actions=40, max_requests=40)
    try:
        complete_case(world, case)
        cost = world.cost_summary
        assert cost["execution_closed"] is True
        assert cost["validation_status"] == "scored"
        assert cost["worker_exit_code"] == 0
        assert cost["outcome_unknown"] is False
        assert cost["worker_cost_complete"] is True
    finally:
        world.close()
    assert world.cost_summary["cleanup_verified"] is True


def test_fresh_world_isolation_and_metadata_boundary(tmp_path):
    task = suite_tasks("test")[0]
    first = TicketEnvironment(task, work_dir=tmp_path)
    second = TicketEnvironment(task, work_dir=tmp_path)
    try:
        case = case_for_task(task.task_id)
        complete_case(first, case)
        current = call(second, "ticket_get", ticket_id="T-01")["result"]["ticket"]
        assert current["status"] == "open" and current["version"] == 1
        assert "changes" not in first.public_metadata
        assert "initial_data" not in first.public_metadata
        assert first.public_metadata["environment_id"] == suite_registration(
            wall_seconds=60,
        )["environment_id"]
        assert first._database != second._database
    finally:
        first.close()
        second.close()
    with pytest.raises(ValueError, match="frozen"):
        TicketEnvironment(replace(task, split="train"), work_dir=tmp_path)
