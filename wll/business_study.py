"""Preregistered two-arm ticket comparisons over the existing benchmark journals.

Public tasks contain no controller audits. Singleton runs preserve normal runner
accounting while allowing alternating arm order and independently fresh worlds.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from typing import TypedDict

from . import benchmark, study_analysis
from .protocol import fingerprint

PROTOCOL_VERSION = "wll-business-study-protocol-v2"
COMPARISON_VERSION = "wll-business-comparison-v2"
REPORT_VERSION = "wll-business-study-report-v2"
CHECKPOINT_SHA256 = "0c6bc810efa7e788c90fca510b0eaf587be23d138b5b190807fe1babc30f825f"
BASELINE_MANIFEST_SHA256 = "2f543db5e4b09291a218ef8264af6f6889aa44a0dca056047512b8325e56c8f5"
CONTROL_SCHEMAS_SHA256 = "cc68e2d169cddb3e5d07fa3c265d5828d7f00456577a04dd1e3e699a2eb1de2a"
ORIGINAL_DATA_PLAN_SHA256 = "306a86c6ac2176f4b12e29895ab79980f7048d2972da5038bca43101bb8507e1"
SOURCE_MANIFEST_SHA256 = "b5eee6ff7001ba417dfa6776660f4d49b40832f3fbf595f3eae00e1a60fd1652"
SOURCE_METHOD = "wll.protocol.fingerprint({p.name: p.read_text() for p in sorted(package.glob('*.py'))})"
REFERENCE_SOURCES = frozenset({
    "business_scenarios.py", "ticket_workflow.py", "ticket_tools.py",
    "document_retrieval.py", "protocol.py", "prompts.py",
})
SERVING_TEMPLATE = {
    "tokenize": False, "add_generation_prompt": True,
    "enable_thinking": False, "add_special_tokens": False,
}
BUDGET_UNITS = {
    "generation.max_steps": "generation calls",
    "business.max_actions": "received JSON actions including finish and local rejection",
    "business.max_requests": "dispatched tool RPCs excluding lifecycle and finish",
    "write_attempts": "requested ticket row writes including rejected rows",
    "committed_writes": "new committed ticket row writes",
    "idempotent_retries": "ticket rows covered by replayed receipts",
}
ARMS = ("control", "treatment")
PHASES = {"pilot": "dev", "heldout": "test"}
BATCH_TOOL_NAMES = frozenset({"experimental_ticket_batch_update", "experimental_ticket_batch_readback"})
CONTROL_EQUIVALENCE_SOURCES = frozenset({
    "ticket_tools.py", "ticket_workflow.py", "vector_retrieval.py",
    "document_retrieval.py", "prompts.py", "model.py", "runner.py",
})
AUDIT_COUNTS = (
    "incorrect_writes", "omitted_writes", "required_writes",
    "required_receipts", "verified_readbacks",
)
EXPOSED_SCENARIOS = frozenset({
    "ticketdesk-routing", "ticketdesk-priority", "ticketdesk-resolution",
    "ticketdesk-correction", "ticketdesk-reopen", "ticketdesk-subject-rename",
    "ticketdesk-unowned-assignment", "ticketdesk-stalled-escalation",
    "ticketdesk-count-threshold", "ticketdesk-ordered-selection",
    "ticketdesk-priority-transition", "ticketdesk-reference-owner",
    "ticketdesk-cross-ticket-gate", "ticketdesk-duplicate-consolidation",
    "ticketdesk-largest-backlog", "ticketdesk-untrusted-description",
})


class ReferenceCheck(TypedDict):
    task_id: str
    verified: bool
    steps: int
    actions: int
    requests: int
    max_prompt_tokens: int
    elapsed_seconds: float
    reference_sha256: str
    selected_tickets: int
    distinct_patches: int
    fixture: str
    initial_business_data_sha256: str
    source_sha256: dict[str, str]
    tokenizer_sha256: str
    reference_script_sha256: str


# Added after the first frozen comparisons. Comparisons frozen before the
# treatment-arm preflight carry only the control fields and stay readable.
TREATMENT_FEASIBILITY_FIELDS = frozenset({"treatment_max_prompt_tokens", "treatment_steps_sha256"})


class PairingReceipt(TypedDict):
    environment_instance_id: str
    fresh: bool
    environment_id: str
    initial_business_data_sha256: str
    initial_observation_sha256: str
    execution_source_sha256: str
    tool_schemas_sha256: str
    experimental_batch_updates: bool
    business_budget: dict
    public_reference_sha256: str


class BusinessAudit(TypedDict):
    business_success: bool
    false_completion: bool
    incorrect_writes: int
    omitted_writes: int
    required_writes: int
    required_receipts: int
    verified_readbacks: int


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(value, label):
    _require(type(value) is str and len(value) == 64
             and all(character in "0123456789abcdef" for character in value),
             f"invalid {label}")


def _strings(values, label):
    _require(type(values) is list and bool(values)
             and all(type(value) is str and value and value.strip() == value for value in values)
             and len(values) == len(set(values)), f"invalid or duplicate {label}")


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _object(value):
    if isinstance(value, (str, Path)):
        value = json.loads(Path(value).read_text())
    _require(type(value) is dict, "expected a JSON object")
    return value


def _write_new(path, value):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _membership(value):
    return {partition: {field: copy.deepcopy(value[partition][field])
                        for field in ("task_ids", "scenario_ids", "seeds")}
            for partition in ("train", "dev", "test")}


def _training_subset(partition):
    return [task for family in partition["scenario_ids"]
            for task in sorted((task for task in partition["task_ids"]
                                if task.rsplit("_", 1)[0] == family),
                               key=lambda task: int(task.rsplit("_", 1)[1]))[:4]]


def _family_membership(plan):
    families = plan["families"]
    roles = [{"scenario_id": family["scenario_id"], "partition": family["split"],
              "logic_signature": family["logic_sha256"], "exposure": family.get("exposure", "new")}
             for family in families]
    partitions = {split: {
        "task_ids": [task for family in families if family["split"] == split for task in family["task_ids"]],
        "scenario_ids": [family["scenario_id"] for family in families if family["split"] == split],
        "seeds": copy.deepcopy(plan["seeds"][split]),
    } for split in ("train", "dev", "test")}
    return roles, partitions


def build_protocol(frame, family_freeze, *, original_family_freeze=None, amendment=None,
                   reference_amendment=None, reference_history=()):
    """Bind the active plan while retaining the original pre-GET seal and amendments."""
    frame, active = _object(frame), _object(family_freeze)
    original = _object(original_family_freeze) if original_family_freeze is not None else active
    _require(frame["source_rules"] == active.get("source_rules") == original.get("source_rules"),
             "source collection rules differ")
    roles, partitions = _family_membership(active)
    old_roles, old_partitions = _family_membership(original)
    amendment_record = None
    if active != original:
        record = _object(amendment)
        _require(record.get("previous_plan_sha256") == fingerprint(original)
                 and active.get("previous_plan_sha256") == fingerprint(original)
                 and record.get("model_outcomes_inspected") is False and record.get("model_calls") == 0
                 and record.get("sources_sha256") == SOURCE_MANIFEST_SHA256
                 and record.get("plan_sha256") == fingerprint(active),
                 "amendment must retain the source seal and precede model outcomes")
        _require(partitions == old_partitions
                 and [(r["scenario_id"], r["partition"], r["exposure"]) for r in roles]
                 == [(r["scenario_id"], r["partition"], r["exposure"]) for r in old_roles]
                 and active["known_exposed_scenarios"] == original["known_exposed_scenarios"],
                 "amendment changed IDs, roles, seeds, or exposed membership")
        old_signatures = {r["scenario_id"]: r["logic_signature"] for r in old_roles}
        amendment_record = {
            "record": copy.deepcopy(record), "record_sha256": fingerprint(record),
            "original_plan_sha256": fingerprint(original), "active_plan_sha256": fingerprint(active),
            "logic_changes": [{"scenario_id": r["scenario_id"], "before": old_signatures[r["scenario_id"]],
                               "after": r["logic_signature"]} for r in roles
                              if old_signatures[r["scenario_id"]] != r["logic_signature"]],
            "mirror_before": copy.deepcopy(original.get("mirror_spec")),
            "mirror_after": copy.deepcopy(active.get("mirror_spec")),
            "patch_mode_amendments": copy.deepcopy(active.get("patch_mode_amendments", {})),
        }
    else:
        _require(amendment is None, "an unchanged plan does not need an amendment")
    if reference_amendment is not None:
        reference_record = _object(reference_amendment)
        _require(amendment_record is not None
                 and reference_record.get("previous_registry_sha256") == amendment_record["record"].get("registry_sha256")
                 and reference_record.get("plan_sha256") == fingerprint(active)
                 and reference_record.get("model_calls") == 0 and reference_record.get("model_results_used") is False,
                 "reference amendment must retain the active plan and precede model outcomes")
        _sha(reference_record.get("registry_sha256"), "reference-amended registry SHA")
        amendment_record.update(reference_record=copy.deepcopy(reference_record),
                                reference_record_sha256=fingerprint(reference_record),
                                reference_history=copy.deepcopy(list(reference_history)))
    protocol = copy.deepcopy(frame)
    protocol.update(
        family_freeze_sha256=fingerprint(active), original_family_freeze_sha256=fingerprint(original),
        amendment=amendment_record, scenario_roles=roles, partitions=partitions,
        known_exposed_scenarios=copy.deepcopy(active["known_exposed_scenarios"]),
    )
    protocol["training_collection"]["task_ids"] = _training_subset(partitions["train"])
    validate_protocol(protocol)
    return protocol


def validate_protocol(protocol):
    """Reject incomplete freezes, leaked families, duplicate seeds, and changed gates."""
    _require(type(protocol) is dict and set(protocol) == {
        "schema_version", "study_id", "baseline", "source_rules", "target_families",
        "instances_per_family", "seeds", "budget", "statistics", "gates",
        "family_freeze_sha256", "scenario_roles", "partitions", "known_exposed_scenarios",
        "training_collection", "retrieval_evaluation", "execution", "stratification",
        "original_family_freeze_sha256", "amendment", "budget_units",
    }, "invalid business protocol fields")
    _require(protocol["schema_version"] == PROTOCOL_VERSION, "unsupported business protocol")
    _require(type(protocol["study_id"]) is str and bool(protocol["study_id"].strip()),
             "invalid study identity")
    _sha(protocol["family_freeze_sha256"], "family freeze SHA")
    _sha(protocol["original_family_freeze_sha256"], "original family freeze SHA")
    _require(protocol["budget_units"] == BUDGET_UNITS, "budget units differ")
    amendment = protocol["amendment"]
    if protocol["family_freeze_sha256"] == protocol["original_family_freeze_sha256"]:
        _require(amendment is None, "unchanged plan has an amendment")
    else:
        amendment_fields = {"record", "record_sha256", "original_plan_sha256", "active_plan_sha256",
                            "logic_changes", "mirror_before", "mirror_after", "patch_mode_amendments"}
        _require(type(amendment) is dict and set(amendment) in (
            amendment_fields, amendment_fields | {"reference_record", "reference_record_sha256", "reference_history"},
        ), "missing explicit plan amendment")
        record = amendment["record"]
        _require(type(record) is dict and fingerprint(record) == amendment["record_sha256"]
                 and record.get("model_outcomes_inspected") is False and record.get("model_calls") == 0
                 and record.get("sources_sha256") == SOURCE_MANIFEST_SHA256
                 and record.get("plan_sha256") == amendment["active_plan_sha256"]
                 and record.get("previous_plan_sha256") == amendment["original_plan_sha256"]
                 == protocol["original_family_freeze_sha256"]
                 and amendment["active_plan_sha256"] == protocol["family_freeze_sha256"],
                 "amendment does not bind the pre-outcome source and plan chain")
        if "reference_record" in amendment:
            reference_record = amendment["reference_record"]
            _require(type(reference_record) is dict
                     and fingerprint(reference_record) == amendment["reference_record_sha256"]
                     and reference_record.get("previous_registry_sha256") == record.get("registry_sha256")
                     and reference_record.get("plan_sha256") == protocol["family_freeze_sha256"]
                     and reference_record.get("model_calls") == 0 and reference_record.get("model_results_used") is False
                     and type(amendment["reference_history"]) is list,
                     "reference amendment changed the plan or does not precede model outcomes")
            _sha(reference_record.get("registry_sha256"), "reference-amended registry SHA")
    baseline = protocol["baseline"]
    _require(type(baseline) is dict and set(baseline) == {
        "directory", "manifest", "file_count", "manifest_sha256",
        "control_tool_schemas_sha256", "checkpoint_sha256",
    }, "invalid baseline identity")
    _require(baseline["file_count"] == 520 and baseline["checkpoint_sha256"] == CHECKPOINT_SHA256
             and baseline["manifest_sha256"] == BASELINE_MANIFEST_SHA256
             and baseline["control_tool_schemas_sha256"] == CONTROL_SCHEMAS_SHA256,
             "comparison requires the fixed 520-file baseline and original rank16 checkpoint")
    for name in ("manifest_sha256", "control_tool_schemas_sha256"):
        _sha(baseline[name], name)
    for name in ("directory", "manifest"):
        _require(type(baseline[name]) is str and bool(baseline[name]), "invalid baseline path")
    rules = protocol["source_rules"]
    _require(type(rules) is dict
             and rules.get("fields") == ["title", "state", "labels", "created_at", "updated_at"]
             and rules.get("order") == "created_ascending_then_issue_number"
             and rules.get("transport") == "read_only_github_rest_get"
             and {"pull_requests", "body", "comments", "answers", "authors", "assignees"}
             <= set(rules.get("exclude", [])),
             "source collection must use fixed public metadata and exclude solutions")
    execution = protocol["execution"]
    _require(type(execution) is dict and execution == {
        "gpu_uuid": "GPU-611b5774-4c3d-bd17-62a7-c33f576a4d3d",
        "gpu_policy": "config/gpu-policy-business-workgroup-20261126-001.json",
        "same_registration_for_all_arms": True, "owner": "parent",
    }, "all new model comparisons require the newly registered parent-owned GPU0")
    _require(protocol["target_families"] == {"train": 30, "dev": 10, "test": 20}
             and protocol["instances_per_family"] == {"train": 20, "dev": 3, "test": 3},
             "initial study requires the full 30/10/20 family roster")
    _require(protocol["seeds"] == {"train": [41], "dev": [43], "test": [47]},
             "initial greedy study requires one frozen seed per partition")
    _require(protocol["statistics"] == {
        "cluster_unit": "scenario_id", "confidence": 0.95,
        "bootstrap_samples": study_analysis.BOOTSTRAP_SAMPLES,
        "bootstrap_seed": study_analysis.BOOTSTRAP_SEED,
    }, "business statistics differ from the registered scenario bootstrap")
    _require(protocol["gates"] == {
        "quality_ci95_lower_gt": 0, "quality_delta_min": 0.1,
        "quality_discordant_pairs_min": 6, "informative_nonempty_families_min": 20,
        "quality_per_pair_error_increase_max": 0, "cost_ci95_upper_lt": 0,
        "cost_metric": "observed_study_seconds", "cost_success_harm_max": 0,
        "cost_per_pair_error_increase_max": 0, "require_full_planned_coverage": True,
        "require_matched_success_cost_reduction": True,
    }, "positive-result predicates differ")
    _require(protocol["stratification"] == {
        "empty": "selected_tickets == 0",
        "single_batch": "0 < selected_tickets <= 25 and distinct_patches == 1",
        "multiple_batches": "selected_tickets > 25 or distinct_patches > 1",
        "freeze_before_model_outcomes": True, "retain_all_planned_tasks": True,
        "control_query_and_finish_actions": 2, "control_fault_margin_actions": 6,
        "atomicity_unit": "one BatchRequest, not the entire heterogeneous workflow",
    }, "capability and empty strata differ")
    exposed = protocol["known_exposed_scenarios"]
    _strings(exposed, "exposed scenarios")
    _require(EXPOSED_SCENARIOS <= set(exposed), "old logical families lost their exposed role")
    roles = protocol["scenario_roles"]
    _require(type(roles) is list and len(roles) == 60, "all 60 scenario roles are required")
    role_index, signatures = {}, set()
    for role in roles:
        _require(type(role) is dict and all(name in role for name in (
            "scenario_id", "partition", "logic_signature", "exposure")),
            "scenario role requires logical-family and exposure metadata")
        identifier, signature = role["scenario_id"], role["logic_signature"]
        _require(type(identifier) is str and identifier and identifier not in role_index
                 and type(signature) is str and signature and signature not in signatures
                 and role["partition"] in {"train", "dev", "test"}
                 and role["exposure"] in {"new", "exposed"}, "invalid or reused logical family")
        _require(role["partition"] != "test" or (
            role["exposure"] == "new" and identifier not in exposed),
            "an exposed family cannot be a new held-out family")
        role_index[identifier] = role
        signatures.add(signature)
    partitions = protocol["partitions"]
    _require(type(partitions) is dict and set(partitions) == {"train", "dev", "test"},
             "all scenario partitions are required")
    seen = set()
    for split, partition in partitions.items():
        _require(type(partition) is dict and set(partition) == {
            "task_ids", "scenario_ids", "seeds"}, "invalid partition fields")
        _strings(partition["task_ids"], "task IDs")
        _strings(partition["scenario_ids"], "scenario IDs")
        scenarios = set(partition["scenario_ids"])
        counts = Counter()
        for task_id in partition["task_ids"]:
            family, separator, instance = task_id.rpartition("_")
            _require(bool(separator) and instance.isdigit() and family in scenarios,
                     "task IDs must identify their logical family")
            counts[family] += 1
        _require(len(scenarios) == protocol["target_families"][split]
                 and set(counts) == scenarios and set(counts.values()) == {
                     protocol["instances_per_family"][split]}
                 and scenarios.isdisjoint(seen), "scenario partition or instance count differs")
        _require(scenarios == {name for name, role in role_index.items()
                               if role["partition"] == split}, "role and task membership differs")
        _require(partition["seeds"] == protocol["seeds"][split], "partition seeds differ")
        seen.update(scenarios)
    collection = protocol["training_collection"]
    _require(type(collection) is dict and set(collection) == {
        "selection", "task_ids", "seed", "target_verified_rows", "shortfall_policy"}
        and collection["selection"] == "first_four_instances_in_frozen_family_order"
        and collection["task_ids"] == _training_subset(partitions["train"])
        and len(collection["task_ids"]) == 120 and collection["seed"] == 41
        and collection["target_verified_rows"] == [500, 1000]
        and type(collection["shortfall_policy"]) is str and bool(collection["shortfall_policy"]),
        "training collection must use the first four numeric instance IDs of every train family")
    retrieval = protocol["retrieval_evaluation"]
    _require(type(retrieval) is dict and retrieval.get("document_count") == 13
        and retrieval.get("distinct_document_ids") == 12
        and retrieval.get("corpus") == "data/ticket-retrieval-documents.json"
        and retrieval.get("corpus_file_sha256")
        == "fb71ee78a8f0e8566ff199ff54371641e09854854b8a4e7d26a8cfc0a0637921"
        and retrieval.get("calibration_document_count") == 14
        and retrieval.get("actor_request_fields") == ["query", "context", "as_of", "sources", "versions"]
        and retrieval.get("gold_boundary") == "evaluation_only"
        and retrieval.get("independent_query_freeze_required") is True
        and retrieval.get("same_business_corpus_for_both_arms") is True
        and retrieval.get("treatment_only_documents") is False,
        "product-reference transfer metadata or shared business corpus differs")
    _validate_budget(protocol["budget"])
    json.dumps(protocol, allow_nan=False)


def _validate_budget(budget):
    _require(type(budget) is dict and set(budget) == {"generation", "context_tokens", "business"}
             and budget["context_tokens"] == 16384, "invalid study budget or context capacity")
    generation = budget["generation"]
    _require(type(generation) is dict and generation == {
        "max_steps": 96, "max_tokens": 1024, "temperature": 0, "request_timeout": 180,
        "json_output": False, "prompt_version": "ticket-json-v2",
    } and _finite(generation["temperature"]), "both arms require the fixed greedy v2 policy without JSON forcing")
    _require(budget["business"] == {
        "max_actions": 128, "max_requests": 256, "request_timeout": 10,
        "wall_seconds": 900, "setup_seconds": 5, "cleanup_seconds": 2, "validation_seconds": 2,
    }, "worker budget must retain the fixed action/RPC units and RPC10 timeout")


def freeze_protocol(path, protocol):
    validate_protocol(protocol)
    _write_new(path, protocol)
    return fingerprint(protocol)


def load_protocol(path, expected_sha):
    protocol = _object(path)
    _require(fingerprint(protocol) == expected_sha, "frozen business protocol changed")
    validate_protocol(protocol)
    return protocol


def registry_contract(registry):
    """Extract controller-only identities and coverage from the verified registry API."""
    if isinstance(registry, (dict, str, Path)):
        return _object(registry)
    from .business_scenarios import BusinessRegistry

    _require(isinstance(registry, BusinessRegistry), "expected a verified BusinessRegistry")
    registration = registry.registration
    _require(fingerprint(registration) == registry.registry_sha256, "verified registry identity changed")
    plan = registration["plan"]
    _, partitions = _family_membership(plan)
    initial_data, counts = {}, {}
    for partition in partitions.values():
        for task_id in partition["task_ids"]:
            case = registry.case_for_task(task_id)
            initial_data[task_id] = fingerprint(case.initial_data)
            counts[task_id] = {"selected_tickets": len(case.changes),
                               "distinct_patches": len({patch for _, patch in case.changes}),
                               "fixture": case.fixture}
    records = registration["sources"]["records"]
    return {
        "registry_sha256": registry.registry_sha256,
        "family_freeze_sha256": registration["plan_sha256"],
        "source_manifest_sha256": registration["sources_sha256"],
        "source_rules": plan["source_rules"], "partitions": partitions,
        "initial_business_data_sha256": initial_data, "task_counts": counts,
        "controller_goals_sha256": fingerprint({name: registration[name] for name in (
            "definition_sha256", "plan_sha256", "sources_sha256")}),
        "source_sha256": {"business_scenarios.py": registration["definition_sha256"]},
        "environment_id": registry.environment_id,
        "source_counts": {"source_issues": len({record["source_id"] for record in records}),
                          "derived_tasks": len(initial_data), "logical_families": len(plan["families"])},
    }


def _registry_sha(registry):
    return registry["registry_sha256"]


def _match_registry(protocol, registry):
    _require(registry.get("family_freeze_sha256") == protocol["family_freeze_sha256"]
             and registry.get("source_rules") == protocol["source_rules"]
             and _membership(registry["partitions"]) == protocol["partitions"],
             "registry differs from the pre-collection freeze")
    if protocol["amendment"] is not None:
        latest = protocol["amendment"].get("reference_record", protocol["amendment"]["record"])
        _require(latest.get("registry_sha256") == registry.get("registry_sha256"),
                 "registry differs from the explicit active-plan amendment")
    data = registry.get("initial_business_data_sha256")
    all_tasks = {task for partition in protocol["partitions"].values()
                 for task in partition["task_ids"]}
    _require(type(data) is dict and set(data) == all_tasks, "initial data coverage differs")
    _sha(registry.get("source_manifest_sha256"), "source manifest SHA")
    _sha(registry.get("registry_sha256"), "registry SHA")
    _require(type(registry.get("task_counts")) is dict and set(registry["task_counts"]) == all_tasks,
             "pre-outcome selection and fixture coverage differs")
    for digest in data.values():
        _sha(digest, "initial business data SHA")
    _sha(registry.get("controller_goals_sha256"), "controller goals SHA")
    _require(type(registry.get("environment_id")) is str and registry["environment_id"]
             and type(registry.get("source_sha256")) is dict and registry["source_sha256"],
             "registry environment and source identities are required")
    for digest in registry["source_sha256"].values():
        _sha(digest, "registry source SHA")


def _public_task(task):
    value = asdict(task)
    supervisor = json.loads(value["supervisor"])
    _require(type(supervisor) is dict and type(supervisor.get("tools")) is list,
             "task supervisor must advertise public tools")
    value["supervisor"] = {name: entry for name, entry in supervisor.items()
                           if name not in {"tools", "responseSchema"}}
    return value


def _source_identity():
    paths = sorted(Path(__file__).resolve().parent.glob("*.py"))
    return fingerprint({path.name: path.read_text() for path in paths}), {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
    }


def _parse_reference_check(value, budget, *, require_treatment=False,
                           enforce_treatment_limit=True) -> ReferenceCheck:
    fields = set(ReferenceCheck.__annotations__)
    _require(type(value) is dict and set(value) in (fields, fields | TREATMENT_FEASIBILITY_FIELDS),
             "invalid reference feasibility fields")
    if require_treatment:
        _require(set(value) == fields | TREATMENT_FEASIBILITY_FIELDS,
                 "treatment prompt feasibility receipt is missing")
    selected, patches = value["selected_tickets"], value["distinct_patches"]
    _require(type(selected) is int and selected >= 0 and type(patches) is int and patches >= 0
             and ((selected == patches == 0) or 1 <= patches <= selected),
             "invalid pre-outcome selection and patch counts")
    _require(value["verified"] is True and _finite(value["elapsed_seconds"])
             and value["fixture"] in {"none", "temporary_update_once", "version_conflict_once"},
             "control feasibility, fixture, or cost is unknown")
    for name, limit in (
        ("steps", budget["generation"]["max_steps"]), ("actions", budget["business"]["max_actions"]),
        ("requests", budget["business"]["max_requests"]),
        ("max_prompt_tokens", budget["context_tokens"] - budget["generation"]["max_tokens"]),
    ):
        _require(type(value[name]) is int and 0 < value[name] <= limit,
                 "control reference exceeds an actual execution or context limit")
    if "treatment_max_prompt_tokens" in value:
        limit = budget["context_tokens"] - budget["generation"]["max_tokens"]
        _require(type(value["treatment_max_prompt_tokens"]) is int
                 and 0 < value["treatment_max_prompt_tokens"]
                 and (not enforce_treatment_limit or value["treatment_max_prompt_tokens"] <= limit),
                 "treatment reference exceeds the common context reserve")
        _sha(value["treatment_steps_sha256"], "treatment reference steps SHA")
    minimum = 2 * selected + 4
    _require(value["steps"] >= minimum and value["steps"] == value["actions"]
             and minimum + 6 <= budget["generation"]["max_steps"],
             "control lacks document/snapshot/update/readback/final-query/finish work or fault margin")
    for name in ("reference_sha256", "initial_business_data_sha256", "tokenizer_sha256", "reference_script_sha256"):
        _sha(value[name], name)
    _require(type(value["source_sha256"]) is dict
             and REFERENCE_SOURCES <= value["source_sha256"].keys(), "reference executed source is missing")
    for digest in value["source_sha256"].values():
        _sha(digest, "reference source SHA")
    return value


def _treatment_feasibility(task_id, registry, control_trace, treatment_trace, budget,
                           tokenizer_provenance):
    """Bind the treatment full-prompt history to the same reference actions.

    This measures and records the treatment bound. Admission against the context
    reserve happens in build_comparison for the tasks the selected phase plans.
    """
    from .prompts import initial_messages
    from .ticket_workflow import workflow_tool_schemas

    _require(type(treatment_trace) is list and len(treatment_trace) == len(control_trace),
             "treatment reference steps are missing or incomplete")
    history = initial_messages(
        registry.task_for_case(task_id, tools=workflow_tool_schemas(experimental_batch_updates=True)),
        "ticket-json-v2")
    maximum = 0
    for step, treatment in zip(control_trace, treatment_trace, strict=True):
        _require(type(treatment) is dict
                 and treatment.get("action") == step["action"]
                 and treatment.get("observation") == step["observation"],
                 "treatment reference did not replay the control actions")
        prompt = treatment.get("prompt_tokens")
        receipt = treatment.get("tokenizer_receipt")
        _require(type(prompt) is int and prompt > 0 and type(receipt) is dict
                 and receipt.get("input_tokens") == prompt
                 and receipt.get("messages_sha256") == fingerprint(history)
                 and receipt.get("template") == SERVING_TEMPLATE
                 and receipt.get("tokenizer_provenance_sha256") == fingerprint(tokenizer_provenance),
                 "treatment token receipt does not bind the full generation-boundary history")
        maximum = max(maximum, prompt)
        history.extend([{"role": "assistant", "content": step["action"]},
                        {"role": "user", "content": step["observation"]}])
    return maximum, fingerprint(treatment_trace)


def load_reference_checks(directory, registry, protocol) -> tuple[ReferenceCheck, ...]:
    """Read the data owner's complete private audit, never export reference actions."""
    validate_protocol(protocol)
    identity = registry_contract(registry)
    _match_registry(protocol, identity)
    directory = Path(directory)
    summary = _object(directory / "summary.json")
    all_tasks = [task for partition in protocol["partitions"].values() for task in partition["task_ids"]]
    _require(summary.get("role") == "evaluation_only_not_training"
             and summary.get("registry_sha256") == identity["registry_sha256"]
             and summary.get("reference_tasks") == summary.get("reference_completed") == len(all_tasks)
             and summary.get("model_rows") == 0 and summary.get("serving_template") == SERVING_TEMPLATE,
             "reference audit does not cover the frozen registry with the serving text template")
    tokenizer = summary.get("tokenizer_provenance")
    _require(type(tokenizer) is dict and {"tokenizer.json", "tokenizer_config.json"} <= tokenizer.keys(),
             "exact tokenizer provenance is missing")
    for digest in tokenizer.values():
        _sha(digest, "tokenizer file SHA")
    raw_sources = summary.get("source_sha256")
    _require(type(raw_sources) is dict
             and {f"wll/{name}" for name in REFERENCE_SOURCES} <= raw_sources.keys(),
             "actual reference execution sources are not frozen")
    source = {name: raw_sources[f"wll/{name}"] for name in REFERENCE_SOURCES}
    script_sha = summary.get("reference_script_sha256")
    _sha(script_sha, "reference script SHA")
    _require(raw_sources.get("scripts/prepare_business_training.py") == script_sha,
             "reference script identity differs")
    checks = []
    for task_id in all_tasks:
        artifact = _object(directory / f"{task_id}.json")
        row, trace = artifact["summary"], artifact["reference_steps"]
        _require(artifact.get("role") == "evaluation_only_not_training"
                 and row["task_id"] == task_id and row["success"] is True
                 and row["fresh_environment"] is True and row["complete_readback"] is True
                 and row["model_training_rows"] == 0 and row["prompt_version"] == "ticket-json-v2"
                 and row["tool_schemas_sha256"] == CONTROL_SCHEMAS_SHA256
                 and row["environment_configuration"] == {
                     **protocol["budget"]["business"], "experimental_batch_updates": False,
                 }, "reference task identity, completion, tools, or budgets differ")
        _require(type(trace) is list and len(trace) == row["actions_with_finish"]
                 and trace and all(type(step.get("prompt_tokens")) is int and step["prompt_tokens"] > 0
                                   for step in trace)
                 and row["context_status"] == "verified" and row["context_fits"] is True
                 and row["maximum_full_prompt_tokens"] == max(step["prompt_tokens"] for step in trace)
                 and row["context_tokens"] == protocol["budget"]["context_tokens"]
                 and row["generation_reserve_tokens"] == protocol["budget"]["generation"]["max_tokens"],
                 "complete generation-boundary token counts are missing or overflow")
        from .prompts import initial_messages
        from .ticket_workflow import workflow_tool_schemas

        _require(not isinstance(registry, (dict, str, Path)), "full-history reference checks require a verified registry")
        history = initial_messages(registry.task_for_case(task_id, tools=workflow_tool_schemas()), "ticket-json-v2")
        for step in trace:
            token_receipt = step.get("tokenizer_receipt")
            _require(type(token_receipt) is dict and token_receipt.get("input_tokens") == step["prompt_tokens"]
                     and token_receipt.get("messages_sha256") == fingerprint(history)
                     and token_receipt.get("template") == SERVING_TEMPLATE
                     and token_receipt.get("tokenizer_provenance_sha256") == fingerprint(tokenizer),
                     "reference token receipt does not bind the full generation-boundary history")
            history.extend([{"role": "assistant", "content": step["action"]},
                            {"role": "user", "content": step["observation"]}])
        treatment_max, treatment_sha = _treatment_feasibility(
            task_id, registry, trace, artifact.get("treatment_steps"), protocol["budget"], tokenizer)
        _require(all(source.get(name) == digest for name, digest in row["execution_source_sha256"].items()),
                 "task reference execution source differs from the aggregate")
        worker = row["worker_cost"]
        _require(worker["worker_cost_complete"] is True and worker["outcome_unknown"] is False
                 and worker["actions_received"] == len(trace) and worker["cleanup_verified"] is True,
                 "actual control worker cost or closure is unknown")
        counts = identity["task_counts"][task_id]
        _require(row["selected_count"] == counts["selected_tickets"]
                 and row["fixture"] == counts["fixture"]
                 and row["initial_snapshot_sha256"] == identity["initial_business_data_sha256"][task_id],
                 "reference snapshot selection differs from the active registry")
        checks.append(_parse_reference_check({
            "task_id": task_id, "verified": True, "steps": len(trace), "actions": worker["actions_received"],
            "requests": worker["dispatch_requests"], "max_prompt_tokens": row["maximum_full_prompt_tokens"],
            "elapsed_seconds": row["elapsed_seconds"], "reference_sha256": fingerprint(artifact),
            "treatment_max_prompt_tokens": treatment_max, "treatment_steps_sha256": treatment_sha,
            **counts, "initial_business_data_sha256": row["initial_snapshot_sha256"],
            "source_sha256": copy.deepcopy(source), "tokenizer_sha256": fingerprint(tokenizer),
            "reference_script_sha256": script_sha,
        }, protocol["budget"], require_treatment=True, enforce_treatment_limit=False))
    return tuple(checks)


def _stratum(receipt: ReferenceCheck):
    if receipt["selected_tickets"] == 0:
        return "empty"
    if receipt["selected_tickets"] <= 25 and receipt["distinct_patches"] == 1:
        return "single_batch"
    return "multiple_batches"


def _validate_equivalence(receipt, source_shas):
    _require(type(receipt) is dict and set(receipt) == {
        "verified", "evidence_sha256", "baseline_manifest_sha256", "source_sha256"}
        and receipt["verified"] is True
        and receipt["baseline_manifest_sha256"] == BASELINE_MANIFEST_SHA256,
        "old-default control equivalence evidence is required")
    _sha(receipt["evidence_sha256"], "control equivalence evidence SHA")
    _require(type(receipt["source_sha256"]) is dict
        and CONTROL_EQUIVALENCE_SOURCES <= set(receipt["source_sha256"])
        and all(source_shas.get(name) == digest for name, digest in receipt["source_sha256"].items()),
        "control equivalence was checked on different executed source")


def build_comparison(protocol, protocol_sha, registry, tasks, schemas, *, phase,
                     model_id, expected_backend, context_limit_tokens, reference_checks,
                     control_equivalence, public_reference_sha256, evidence_scope="real_model",
                     environment_registrations=None):
    """Freeze a candidate after development, without reading any attempt outcomes.

    Reference checks contain only controller-side feasibility receipts and cost.
    The original control schemas must equal the pre-change baseline identity.
    """
    validate_protocol(protocol)
    _require(fingerprint(protocol) == protocol_sha, "protocol SHA differs")
    if environment_registrations is None:
        from .ticket_workflow import business_environment_registration

        _require(not isinstance(registry, (dict, str, Path)),
                 "saved registry contracts require actual arm environment registrations")
        environment_registrations = {arm: business_environment_registration(
            registry, registry_sha256=registry.registry_sha256,
            experimental_batch_updates=arm == "treatment", **protocol["budget"]["business"],
        ) for arm in ARMS}
    registry = registry_contract(registry)
    _match_registry(protocol, registry)
    _require(phase in PHASES and evidence_scope in benchmark.SCOPES, "invalid phase or evidence scope")
    if evidence_scope == "real_model":
        _require(protocol["original_family_freeze_sha256"] == ORIGINAL_DATA_PLAN_SHA256
                 and registry["source_manifest_sha256"] == SOURCE_MANIFEST_SHA256,
                 "real-model comparison requires the original exact data and source seals")
    split = PHASES[phase]
    partition = protocol["partitions"][split]
    _require(type(tasks) is dict and type(schemas) is dict and set(tasks) == set(schemas) == set(ARMS),
             "both public task and schema arms are required")
    _require(fingerprint(schemas["control"]) == protocol["baseline"]["control_tool_schemas_sha256"],
             "control schemas differ from the original single-operation tools")
    control_names = {schema["name"] for schema in schemas["control"]}
    _require({schema["name"] for schema in schemas["treatment"]} == control_names | BATCH_TOOL_NAMES
             and [schema for schema in schemas["treatment"] if schema["name"] not in BATCH_TOOL_NAMES]
             == schemas["control"],
             "treatment must retain every control tool and add only the two declared batch tools")
    _require(type(environment_registrations) is dict and set(environment_registrations) == set(ARMS),
             "actual arm environment registrations are required")
    for arm, registration in environment_registrations.items():
        _require(registration["registry_sha256"] == registry["registry_sha256"]
                 and registration["budgets"] == protocol["budget"]["business"]
                 and registration["tool_schemas_sha256"] == fingerprint(schemas[arm])
                 and registration["experimental_batch_updates"] is (arm == "treatment")
                 and registration["document_index"]["index_sha256"] == public_reference_sha256,
                 "actual arm registration differs from the frozen registry, budgets, tools, or RAG")
    _require(type(expected_backend) is dict and expected_backend.get("adapter", {}).get(
        "checkpoint_sha256") == CHECKPOINT_SHA256, "backend is not the fixed original checkpoint")
    _require(type(context_limit_tokens) is int
             and context_limit_tokens == protocol["budget"]["context_tokens"],
             "served context capacity differs")
    task_hashes, public = {}, {}
    for arm in ARMS:
        arm_tasks = list(tasks[arm])
        _require([task.task_id for task in arm_tasks] == partition["task_ids"]
                 and all(task.split == split and task.scenario_id == task.task_id.rsplit("_", 1)[0]
                         for task in arm_tasks), "loaded public task membership differs")
        _require(type(schemas[arm]) is list and bool(schemas[arm]), "public schemas are required")
        advertised = [{name: schema[name] for name in ("name", "description", "inputSchema")}
                      for schema in schemas[arm]]
        _require(all(json.loads(task.supervisor).get("tools") == advertised
                     and ("responseSchema" not in json.loads(task.supervisor)
                          or json.loads(task.supervisor)["responseSchema"] == schemas[arm][0]["outputSchema"])
                     for task in arm_tasks), "advertised tools differ from the frozen arm schemas")
        task_hashes[arm] = {task.task_id: fingerprint(asdict(task)) for task in arm_tasks}
        public[arm] = [_public_task(task) for task in arm_tasks]
    _require(public["control"] == public["treatment"],
             "arm requests or non-tool public context differ")
    code_sha, source_shas = _source_identity()
    all_tasks = {task for part in protocol["partitions"].values() for task in part["task_ids"]}
    planned_tasks = set(partition["task_ids"])
    reference_checks = list(reference_checks)
    _require(len(reference_checks) == len(all_tasks), "all 690 tasks need control feasibility receipts")
    all_receipts, witnesses = {}, Counter()
    for value in reference_checks:
        planned = (type(value) is dict and type(value.get("task_id")) is str
                   and value["task_id"] in planned_tasks)
        receipt = _parse_reference_check(value, protocol["budget"], require_treatment=True,
                                         enforce_treatment_limit=planned)
        task_id = receipt["task_id"]
        _require(task_id in all_tasks and task_id not in all_receipts,
                 "control reference is missing, duplicated, or unplanned")
        counts = registry["task_counts"][task_id]
        _require(all(receipt[name] == counts[name] for name in ("selected_tickets", "distinct_patches", "fixture"))
                 and receipt["initial_business_data_sha256"] == registry["initial_business_data_sha256"][task_id]
                 and all(source_shas.get(name) == digest for name, digest in receipt["source_sha256"].items()),
                 "control reference used a different registry snapshot or executed source")
        all_receipts[task_id] = receipt
        if receipt["selected_tickets"]:
            witnesses[task_id.rsplit("_", 1)[0]] += 1
    _require(set(witnesses) == {role["scenario_id"] for role in protocol["scenario_roles"]},
             "a write family has no actual nonempty witness")
    _require(len({r["tokenizer_sha256"] for r in reference_checks}) == 1,
             "reference checks used different tokenizer assets")
    script_sha = hashlib.sha256((Path(__file__).resolve().parents[1] / "scripts/prepare_business_training.py").read_bytes()).hexdigest()
    _require(all(r["reference_script_sha256"] == script_sha for r in reference_checks),
             "reference script differs from the audited source")
    receipts = {task_id: all_receipts[task_id] for task_id in partition["task_ids"]}
    reference_audit = {
        "task_count": len(all_receipts), "checks_sha256": fingerprint(reference_checks),
        "elapsed_seconds": sum(r["elapsed_seconds"] for r in reference_checks),
        "nonempty_witness_counts": dict(witnesses),
        "empty_tasks": sum(r["selected_tickets"] == 0 for r in reference_checks),
        "tokenizer_sha256": reference_checks[0]["tokenizer_sha256"],
        "source_sha256": copy.deepcopy(reference_checks[0]["source_sha256"]),
        "reference_script_sha256": script_sha,
    }
    _validate_equivalence(control_equivalence, source_shas)
    _sha(public_reference_sha256, "shared public reference SHA")
    comparison = {
        "schema_version": COMPARISON_VERSION, "protocol_sha256": protocol_sha,
        "phase": phase, "partition": split, "evidence_scope": evidence_scope,
        "registry_sha256": _registry_sha(registry), "environment_id": registry["environment_id"],
        "source_manifest_sha256": registry["source_manifest_sha256"],
        "source_counts": copy.deepcopy(registry["source_counts"]), "source_method": SOURCE_METHOD,
        **copy.deepcopy(partition), "budget": copy.deepcopy(protocol["budget"]),
        "budget_units": copy.deepcopy(BUDGET_UNITS), "reference_audit": reference_audit,
        "model_id": model_id, "expected_backend": copy.deepcopy(expected_backend),
        "context_limit_tokens": context_limit_tokens,
        "arms": {arm: {"tool_schemas_sha256": fingerprint(schemas[arm]),
                       "task_metadata_sha256": task_hashes[arm],
                       "environment_id": environment_registrations[arm]["environment_id"]} for arm in ARMS},
        "public_requests_sha256": fingerprint(public["control"]),
        "public_reference_sha256": public_reference_sha256,
        "initial_business_data_sha256": {
            task: registry["initial_business_data_sha256"][task] for task in partition["task_ids"]},
        "reference_checks": copy.deepcopy(list(receipts.values())),
        "strata": {task_id: _stratum(receipt) for task_id, receipt in receipts.items()},
        "control_equivalence": copy.deepcopy(control_equivalence),
        "control_source_sha256": code_sha, "treatment_source_sha256": code_sha,
        "code_sha256": code_sha, "source_sha256": source_shas,
    }
    attempt_plan(comparison, 0, "control")
    return comparison


def attempt_plan(comparison, pair_index, arm):
    """Produce the normal benchmark plan for one frozen task/seed/arm."""
    _require(arm in ARMS and type(pair_index) is int
             and 0 <= pair_index < len(comparison["task_ids"]), "invalid scheduled arm")
    task_id = comparison["task_ids"][pair_index]
    return benchmark.build_plan(
        [task_id], seeds=comparison["seeds"], model_id=comparison["model_id"],
        expected_backend=comparison["expected_backend"], split=comparison["partition"],
        environment_id=comparison["arms"][arm]["environment_id"],
        evidence_scope=comparison["evidence_scope"], purpose="first_attempt_comparison",
        min_scenarios=1, **comparison["budget"]["generation"],
    )


def schedule(comparison):
    """Alternate control-first and treatment-first pairs. Never duplicate greedy seeds."""
    return [(index, arm) for index in range(len(comparison["task_ids"]))
            for arm in (ARMS if index % 2 == 0 else ARMS[::-1])]


def validate_comparison(comparison):
    _require(type(comparison) is dict and set(comparison) == {
        "schema_version", "protocol_sha256", "phase", "partition", "evidence_scope",
        "registry_sha256", "environment_id", "task_ids", "scenario_ids", "seeds", "budget",
        "model_id", "expected_backend", "context_limit_tokens", "arms", "public_requests_sha256",
        "initial_business_data_sha256", "reference_checks", "code_sha256", "source_sha256",
        "control_source_sha256", "treatment_source_sha256", "control_equivalence", "strata",
        "public_reference_sha256", "source_manifest_sha256", "source_counts", "source_method",
        "budget_units", "reference_audit",
    }, "invalid business comparison fields")
    _require(comparison["schema_version"] == COMPARISON_VERSION
             and comparison["phase"] in PHASES
             and comparison["partition"] == PHASES[comparison["phase"]]
             and comparison["evidence_scope"] in benchmark.SCOPES, "invalid business comparison phase")
    for name in ("protocol_sha256", "registry_sha256", "public_requests_sha256", "code_sha256",
                 "public_reference_sha256", "source_manifest_sha256"):
        _sha(comparison[name], name)
    _require(comparison["source_method"] == SOURCE_METHOD and comparison["budget_units"] == BUDGET_UNITS,
             "executed source fingerprint method or budget units differ")
    _strings(comparison["task_ids"], "comparison task IDs")
    _strings(comparison["scenario_ids"], "comparison scenario IDs")
    _require(comparison["seeds"] == [43 if comparison["phase"] == "pilot" else 47],
             "comparison seed differs")
    families = Counter(task.rsplit("_", 1)[0] for task in comparison["task_ids"])
    _require(set(families) == set(comparison["scenario_ids"])
             and len(families) == (10 if comparison["phase"] == "pilot" else 20)
             and set(families.values()) == {3}, "comparison membership differs")
    budget = comparison["budget"]
    _validate_budget(budget)
    _require(comparison["context_limit_tokens"] == budget["context_tokens"], "comparison context differs")
    _require(type(comparison["arms"]) is dict and set(comparison["arms"]) == set(ARMS),
             "both comparison arms are required")
    for arm in comparison["arms"].values():
        _require(type(arm) is dict and set(arm) == {
            "tool_schemas_sha256", "task_metadata_sha256", "environment_id",
        } and type(arm["environment_id"]) is str and bool(arm["environment_id"])
                 and type(arm["task_metadata_sha256"]) is dict
                 and set(arm["task_metadata_sha256"]) == set(comparison["task_ids"]),
                 "arm task metadata coverage differs")
        _sha(arm["tool_schemas_sha256"], "arm tool schema SHA")
        for digest in arm["task_metadata_sha256"].values():
            _sha(digest, "arm task metadata SHA")
    _require(comparison["arms"]["control"]["tool_schemas_sha256"] == CONTROL_SCHEMAS_SHA256
             and comparison["arms"]["treatment"]["tool_schemas_sha256"] != CONTROL_SCHEMAS_SHA256,
             "comparison requires original control and opt-in treatment schemas")
    backend = comparison["expected_backend"]
    _require(type(backend) is dict and type(backend.get("adapter")) is dict
             and backend["adapter"].get("checkpoint_sha256") == CHECKPOINT_SHA256,
             "comparison checkpoint differs")
    if comparison["evidence_scope"] == "real_model":
        _require(backend.get("gpu_uuid") == "GPU-611b5774-4c3d-bd17-62a7-c33f576a4d3d",
                 "new real-model comparisons must use the registered GPU0")
        _sha(backend.get("gpu_policy_sha256"), "GPU policy SHA")
    _require(type(comparison["source_sha256"]) is dict and bool(comparison["source_sha256"]),
             "candidate source identities are required")
    for digest in comparison["source_sha256"].values():
        _sha(digest, "candidate source SHA")
    _require(comparison["control_source_sha256"] == comparison["treatment_source_sha256"]
             == comparison["code_sha256"], "both arms must execute the same frozen integration source")
    _validate_equivalence(comparison["control_equivalence"], comparison["source_sha256"])
    _require(type(comparison["initial_business_data_sha256"]) is dict
             and set(comparison["initial_business_data_sha256"]) == set(comparison["task_ids"]),
             "candidate initial data coverage differs")
    for digest in comparison["initial_business_data_sha256"].values():
        _sha(digest, "candidate initial data SHA")
    receipts = comparison["reference_checks"]
    _require(type(receipts) is list and len(receipts) == len(comparison["task_ids"])
             and {receipt["task_id"] for receipt in receipts} == set(comparison["task_ids"]),
             "candidate control feasibility coverage differs")
    _require(comparison["strata"] == {receipt["task_id"]: _stratum(receipt) for receipt in receipts},
             "capability or empty strata changed after preflight")
    audit = comparison["reference_audit"]
    _require(type(audit) is dict and set(audit) == {
        "task_count", "checks_sha256", "elapsed_seconds", "nonempty_witness_counts", "empty_tasks",
        "tokenizer_sha256", "source_sha256", "reference_script_sha256",
    } and audit["task_count"] == 690 and _finite(audit["elapsed_seconds"])
             and type(audit["nonempty_witness_counts"]) is dict
             and len(audit["nonempty_witness_counts"]) == 60
             and all(type(count) is int and count > 0 for count in audit["nonempty_witness_counts"].values())
             and type(audit["empty_tasks"]) is int and 0 <= audit["empty_tasks"] < 690,
             "complete reference audit or nonempty family coverage is missing")
    for name in ("checks_sha256", "tokenizer_sha256", "reference_script_sha256"):
        _sha(audit[name], name)
    _require(type(audit["source_sha256"]) is dict and REFERENCE_SOURCES <= audit["source_sha256"].keys()
             and all(comparison["source_sha256"].get(name) == digest
                     for name, digest in audit["source_sha256"].items()), "reference audit source differs")
    for receipt in receipts:
        _parse_reference_check(receipt, budget)
        _require(receipt["tokenizer_sha256"] == audit["tokenizer_sha256"]
                 and receipt["reference_script_sha256"] == audit["reference_script_sha256"]
                 and all(comparison["source_sha256"].get(name) == digest
                         for name, digest in receipt["source_sha256"].items()), "reference source or tokenizer differs")
    attempt_plan(comparison, 0, "control")
    json.dumps(comparison, allow_nan=False)


def freeze_comparison(path, comparison):
    validate_comparison(comparison)
    _write_new(path, comparison)
    return fingerprint(comparison)


def _load_comparison(path, expected_sha, protocol, protocol_sha, registry):
    comparison = _object(path)
    _require(fingerprint(comparison) == expected_sha, "frozen business candidate changed")
    validate_comparison(comparison)
    validate_protocol(protocol)
    _require(fingerprint(protocol) == protocol_sha == comparison.get("protocol_sha256"),
             "candidate protocol identity differs")
    _match_registry(protocol, registry)
    _require(comparison["registry_sha256"] == _registry_sha(registry)
             and comparison["environment_id"] == registry["environment_id"]
             and comparison["source_manifest_sha256"] == registry["source_manifest_sha256"]
             and comparison["source_counts"] == registry["source_counts"], "candidate registry or source differs")
    _require(comparison["budget"] == protocol["budget"], "candidate budget differs")
    if comparison["evidence_scope"] == "real_model":
        _require(protocol["original_family_freeze_sha256"] == ORIGINAL_DATA_PLAN_SHA256
                 and comparison["source_manifest_sha256"] == SOURCE_MANIFEST_SHA256,
                 "real-model comparison lost the original collection seals")
    selected = protocol["partitions"][comparison["partition"]]
    _require(all(comparison.get(name) == selected[name] for name in ("task_ids", "scenario_ids", "seeds"))
             and comparison.get("initial_business_data_sha256") == {
                 task: registry["initial_business_data_sha256"][task] for task in selected["task_ids"]},
             "candidate planned membership or data differs")
    _require(comparison["arms"]["control"]["tool_schemas_sha256"]
             == protocol["baseline"]["control_tool_schemas_sha256"]
             and comparison["expected_backend"].get("adapter", {}).get("checkpoint_sha256")
             == CHECKPOINT_SHA256, "candidate control or checkpoint differs")
    return comparison


def _validate_attestation(receipt) -> PairingReceipt:
    _require(type(receipt) is dict and set(receipt) == set(PairingReceipt.__annotations__),
             "invalid fresh-environment attestation")
    _require(type(receipt["environment_instance_id"]) is str and receipt["environment_instance_id"]
             and type(receipt["environment_id"]) is str and receipt["environment_id"]
             and type(receipt["fresh"]) is bool and type(receipt["experimental_batch_updates"]) is bool,
             "invalid environment instance or capability identity")
    _require(type(receipt["business_budget"]) is dict and bool(receipt["business_budget"]),
             "actual environment budgets are required")
    for name in ("initial_business_data_sha256", "initial_observation_sha256", "execution_source_sha256",
                 "public_reference_sha256", "tool_schemas_sha256"):
        _sha(receipt[name], name)
    return receipt


def _validate_audit(audit) -> BusinessAudit:
    _require(type(audit) is dict and set(audit) == {
        "business_success", "false_completion", *AUDIT_COUNTS}, "invalid private business audit")
    _require(type(audit["business_success"]) is bool and type(audit["false_completion"]) is bool
             and all(type(audit[name]) is int and audit[name] >= 0 for name in AUDIT_COUNTS),
             "invalid business audit metrics")
    _require(audit["omitted_writes"] <= audit["required_writes"]
             and audit["verified_readbacks"] <= audit["required_receipts"],
             "business audit counts exceed their opportunities")
    if audit["business_success"]:
        _require(audit["omitted_writes"] == 0
                 and audit["verified_readbacks"] == audit["required_receipts"]
                 and not audit["false_completion"], "business success contradicts its final-state audit")
    return audit


class _MeasuredWorld:
    def __init__(self, world, attest, audit, seen_instances, expected_data, expected_source,
                 expected_budget, expected_reference, expected_arm, arm):
        self.world, self.attest, self.audit = world, attest, audit
        self.seen_instances, self.expected_data = seen_instances, expected_data
        self.expected_source, self.expected_budget = expected_source, expected_budget
        self.expected_reference, self.expected_arm, self.arm = expected_reference, expected_arm, arm
        self.receipt: PairingReceipt | None = None
        self.metrics: BusinessAudit | None = None

    def completed(self):
        if self.receipt is None:
            receipt = _validate_attestation(self.attest(self.world))
            self.receipt = copy.deepcopy(receipt)
            identifier = receipt["environment_instance_id"]
            _require(receipt["fresh"] and identifier not in self.seen_instances,
                     "environment was not freshly and independently initialized")
            self.seen_instances.add(identifier)
            _require(receipt["initial_business_data_sha256"] == self.expected_data
                     and receipt["execution_source_sha256"] == self.expected_source
                     and receipt["business_budget"] == self.expected_budget
                     and receipt["public_reference_sha256"] == self.expected_reference
                     and receipt["environment_id"] == self.expected_arm["environment_id"]
                     and receipt["tool_schemas_sha256"] == self.expected_arm["tool_schemas_sha256"]
                     and receipt["experimental_batch_updates"] is (self.arm == "treatment"),
                     "initialized data, execution source, actual budget, or references differ")
        return self.world.completed()

    @property
    def termination_reason(self):
        return getattr(self.world, "termination_reason", None)

    def execute(self, action):
        return self.world.execute(action)

    def evaluate(self):
        score = self.world.evaluate()
        metrics = _validate_audit(self.audit(self.world))
        _require(type(score) is bool and metrics["business_success"] == score,
                 "business audit and verifier score differ")
        self.metrics = copy.deepcopy(metrics)
        return score

    def close(self):
        self.world.close()

    @property
    def cost_summary(self):
        return {**(getattr(self.world, "cost_summary", None) or {}),
                "pairing_receipt": self.receipt, "business_audit": self.metrics}

    @property
    def execution_receipt_binding(self):
        return getattr(self.world, "execution_receipt_binding", None)


def run_comparison(path, expected_sha, protocol, protocol_sha, registry, tasks, model,
                   world_factory, *, output, attest, audit, resource_costs=None):
    """Run the fixed pilot or held-out schedule through run_benchmark, without retries.

    ``attest`` and ``audit`` are trusted controller callbacks. Neither return value
    enters actor messages. A callback failure remains an infrastructure error.
    """
    registry = registry_contract(registry)
    comparison = _load_comparison(path, expected_sha, protocol, protocol_sha, registry)
    _require(type(tasks) is dict and set(tasks) == set(ARMS), "both task arms are required")
    task_index = {}
    for arm in ARMS:
        arm_tasks = list(tasks[arm])
        _require([task.task_id for task in arm_tasks] == comparison["task_ids"]
                 and {task.task_id: fingerprint(asdict(task)) for task in arm_tasks}
                 == comparison["arms"][arm]["task_metadata_sha256"], "execution tasks differ")
        task_index[arm] = {task.task_id: task for task in arm_tasks}
    output = Path(output)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    _write_new(output / "comparison.json", comparison)
    seen_instances = set()
    runs = {}
    for pair_index, arm in schedule(comparison):
        _require(_source_identity()[0] == comparison["code_sha256"], "candidate source changed")
        task_id = comparison["task_ids"][pair_index]
        task = task_index[arm][task_id]
        plan = attempt_plan(comparison, pair_index, arm)

        def fresh_world(task=task, arm=arm):
            return _MeasuredWorld(
                world_factory(task, arm), attest, audit, seen_instances,
                comparison["initial_business_data_sha256"][task.task_id],
                comparison[f"{arm}_source_sha256"], comparison["budget"]["business"],
                comparison["public_reference_sha256"], comparison["arms"][arm], arm,
            )

        directory = output / f"{pair_index:03d}-{arm}"
        runs[(pair_index, arm)] = directory
        resource = (resource_costs or {}).get((pair_index, arm))
        benchmark.run_benchmark(plan, fingerprint(plan), [task], model, fresh_world,
                                output=directory, resource_cost=resource)
    report = analyze_comparison(output / "comparison.json", expected_sha, protocol,
                                protocol_sha, registry, runs)
    _write_new(output / "report.json", report)
    return report


def _context_usage(comparison, plan, events=()):
    """Account every returned prompt against the declared common context budget.

    A returned generation that reserved more than the frozen context, or a rejected
    prompt that no longer fit, is real attempted work that exceeded the declared
    budget. It stays in the planned denominator but is not valid paired evidence.
    """
    reserve = plan["budget"]["max_tokens"]
    limit = comparison["context_limit_tokens"]
    usage = {"max_prompt_tokens": None, "generation_reserve_tokens": reserve,
             "context_limit_tokens": limit, "over_budget_generations": [],
             "context_rejections": 0, "over_budget": False}
    for event in events:
        if event["event"] == "generation_returned" and event["usage_valid"]:
            prompt = event["prompt_tokens"]
            if usage["max_prompt_tokens"] is None or prompt > usage["max_prompt_tokens"]:
                usage["max_prompt_tokens"] = prompt
            if prompt + reserve > limit:
                usage["over_budget_generations"].append({
                    "generation_index": event["generation_index"], "prompt_tokens": prompt,
                    "completion_tokens": event["completion_tokens"],
                    "excess_tokens": prompt + reserve - limit,
                })
        elif event["event"] == "generation_rejected" and event.get("reason") == "context_budget":
            usage["context_rejections"] += 1
    usage["over_budget"] = bool(usage["over_budget_generations"] or usage["context_rejections"])
    return usage


def _read_source(comparison, pair_index, arm, directory):
    plan = attempt_plan(comparison, pair_index, arm)
    record = {"task_id": comparison["task_ids"][pair_index],
              "scenario_id": comparison["task_ids"][pair_index].rsplit("_", 1)[0],
              "seed": comparison["seeds"][0], "status": "unobserved", "success": None,
              "uncommitted": False, "finished": False}
    if directory is None:
        cost = study_analysis._cost(None, [], 0, {"scheduled": 1})
        return {"record": record, "report": None, "cost": cost, "receipt": None, "audit": None,
                "context": _context_usage(comparison, plan)}
    directory = Path(directory)
    _require(_object(directory / "plan.json") == plan, "source arm plan or budget differs")
    report = benchmark.report_benchmark(directory)
    _require(report["recovered_suffixes"] == report["cost"]["replayed_steps"] == 0,
             "business comparison contains recovered work")
    manifest = _object(directory / "manifest.json")
    _require(manifest["code_sha256"] == comparison["code_sha256"], "source candidate code differs")
    saved_tasks = json.loads((directory / "tasks.json").read_text())
    _require(len(saved_tasks) == 1 and fingerprint(saved_tasks[0])
             == comparison["arms"][arm]["task_metadata_sha256"][record["task_id"]],
             "source public task differs")
    events = study_analysis._journal(directory / "events.jsonl")
    record["status"] = "unstarted"
    receipt, audit = None, None
    for event in events:
        if event["event"] == "attempt_started":
            record["status"] = "interrupted"
        elif event["event"] == "attempt_finished":
            record.update(status=event["status"], success=event["success"], finished=True)
        elif event["event"] == "environment_finished" and event["cost"] is not None:
            receipt = event["cost"].get("pairing_receipt")
            audit = event["cost"].get("business_audit")
    context = _context_usage(comparison, plan, events)
    record["uncommitted"] = bool(report["uncommitted_episodes"])
    if receipt is not None:
        _validate_attestation(receipt)
    if audit is not None:
        _validate_audit(audit)
        if record["success"] is not None:
            _require(audit["business_success"] == record["success"]
                     and int(audit["false_completion"]) == report["false_completion_count"],
                     "audit contradicts verified business or completion outcome")
    cost = study_analysis._cost(report["cost"], events, manifest["journal_version"],
                                {"scheduled": 1})
    if cost["coverage"]["business_worker_cost_records"] == 0:
        cost["business_tools"] = dict.fromkeys(study_analysis._BUSINESS_COUNTS)
    return {"record": record, "report": report, "cost": cost, "receipt": receipt, "audit": audit,
            "context": context}


def _pair_valid(left, right, expected_data, expected_source, expected_budget, expected_reference, arms):
    receipts = [source["receipt"] for source in (left, right)]
    if any(receipt is None for receipt in receipts):
        return False
    a, b = receipts
    return (a["fresh"] and b["fresh"]
            and a["environment_instance_id"] != b["environment_instance_id"]
            and a["initial_business_data_sha256"] == b["initial_business_data_sha256"] == expected_data
            and a["initial_observation_sha256"] == b["initial_observation_sha256"]
            and a["execution_source_sha256"] == b["execution_source_sha256"] == expected_source
            and a["business_budget"] == b["business_budget"] == expected_budget
            and a["public_reference_sha256"] == b["public_reference_sha256"] == expected_reference
            and all(receipt["environment_id"] == arms[arm]["environment_id"]
                    and receipt["tool_schemas_sha256"] == arms[arm]["tool_schemas_sha256"]
                    and receipt["experimental_batch_updates"] is (arm == "treatment")
                    for arm, receipt in zip(ARMS, receipts, strict=True)))


def _cost_difference(comparison, sources, valid, *, successful_only=False):
    groups, differences = {}, []
    for index, accepted in enumerate(valid):
        a, b = (sources[arm][index] for arm in ARMS)
        costs = [source["cost"]["observed_study_seconds"] for source in (a, b)]
        if not accepted or any(cost is None for cost in costs):
            continue
        if successful_only and (comparison["strata"][comparison["task_ids"][index]] == "empty"
                                or not all(source["record"]["success"] is True for source in (a, b))):
            continue
        difference = costs[1] - costs[0]
        differences.append(difference)
        family = comparison["task_ids"][index].rsplit("_", 1)[0]
        groups.setdefault(family, []).append(difference)
    interval = study_analysis._cluster_interval(groups)
    planned = sum(comparison["strata"][task] != "empty" for task in comparison["task_ids"]) \
        if successful_only else len(comparison["task_ids"])
    return {"scheduled_pairs": planned, "n_pairs": len(differences),
            "delta_seconds": mean(differences) if differences else None,
            "delta_all_scheduled_seconds": mean(differences) if differences and len(differences) == planned else None,
            "cluster_bootstrap_ci95": interval["ci95"], "scenario_count": interval["scenario_count"],
            "bootstrap_degenerate": interval["degenerate"]}


def evaluate_business_gates(protocol, *, phase, evidence_scope, paired, informative_family_count,
                            error_regressions, full_coverage, cost_complete, cost_difference,
                            matched_success_cost):
    """Evaluate frozen predicates on aggregate inputs. This function measures nothing."""
    heldout = phase == "heldout" and evidence_scope == "real_model"
    enough_families = informative_family_count >= protocol["gates"]["informative_nonempty_families_min"]
    success_ci = paired["cluster_bootstrap_ci95"]
    quality = bool(
        heldout and full_coverage and enough_families and error_regressions == 0
        and paired["delta_all_scheduled"] >= protocol["gates"]["quality_delta_min"]
        and paired["discordant_pairs"] >= protocol["gates"]["quality_discordant_pairs_min"]
        and success_ci is not None and success_ci[0] > 0)
    cost_ci = cost_difference["cluster_bootstrap_ci95"]
    lower_cost = bool(
        heldout and full_coverage and enough_families and cost_complete and paired["harmed"] == 0
        and error_regressions == 0 and cost_ci is not None and cost_ci[1] < 0
        and matched_success_cost["n_pairs"] > 0 and matched_success_cost["delta_seconds"] < 0)
    return {"full_known_valid_coverage": full_coverage, "complete_cost": cost_complete,
            "informative_families_sufficient": enough_families,
            "quality_gain": quality, "cost_gain": lower_cost,
            "positive_business_result": quality or lower_cost}


def _arm_summary(sources):
    records = [source["record"] for source in sources]
    outcomes = study_analysis._outcomes(records)
    outcomes["context_budget_exceeded_attempts"] = sum(
        source["context"]["over_budget"] for source in sources)
    reports = [source["report"] for source in sources if source["report"] is not None]
    outcomes.update(false_completion_count=sum(row["false_completion_count"] for row in reports),
                    model_reported_complete=sum(row["model_reported_complete"] for row in reports))
    audited = [source["audit"] for source in sources
               if source["audit"] is not None and source["record"]["success"] is not None]
    business = {
        "audited_attempts": len(audited), "unknown_audits": len(records) - len(audited),
        **{name: sum(audit[name] for audit in audited) if audited else None for name in AUDIT_COUNTS},
        "write_correct_attempts": sum(audit["incorrect_writes"] == audit["omitted_writes"] == 0
                                      for audit in audited) if audited else None,
        "completion_semantics": "Verified final-state completion. Historical incorrect commits are reported separately even when repaired.",
    }
    costs = study_analysis._total_cost(dict(enumerate(sources)))
    costs["business_tools"], costs["business_attempts_with_metric"] = {}, {}
    for name in study_analysis._BUSINESS_COUNTS:
        known = [source["cost"]["business_tools"][name] for source in sources
                 if source["cost"]["business_tools"][name] is not None]
        costs["business_tools"][name] = sum(known) if known else None
        costs["business_attempts_with_metric"][name] = len(known)
    costs["business_cost_complete_all_scheduled"] = all(
        source["cost"]["coverage"]["business_worker_cost_complete_all_started_attempts"] is True
        for source in sources)
    costs["end_to_end_cost_complete_all_scheduled"] = all(
        source["cost"]["coverage"]["all_scheduled_attempts_finished"]
        and source["cost"]["observed_study_seconds"] is not None for source in sources)
    return {"outcomes": outcomes, "business": business, "cost": costs}


def analyze_comparison(path, expected_sha, protocol, protocol_sha, registry, runs=None):
    """Recompute all planned outcomes and failed cost. Unknown is never a zero score."""
    registry = registry_contract(registry)
    comparison = _load_comparison(path, expected_sha, protocol, protocol_sha, registry)
    if runs is None:
        directory = Path(path).parent
        runs = {(index, arm): directory / f"{index:03d}-{arm}"
                for index, arm in schedule(comparison)
                if (directory / f"{index:03d}-{arm}").is_dir()}
    _require(type(runs) is dict and set(runs) <= set(schedule(comparison)),
             "run mapping contains unplanned or duplicate arm keys")
    sources = {arm: [_read_source(comparison, index, arm, runs.get((index, arm)))
                     for index in range(len(comparison["task_ids"]))] for arm in ARMS}
    valid = [_pair_valid(*(sources[arm][index] for arm in ARMS),
                         comparison["initial_business_data_sha256"][task],
                         comparison["code_sha256"], comparison["budget"]["business"],
                         comparison["public_reference_sha256"], comparison["arms"])
             for index, task in enumerate(comparison["task_ids"])]
    environment_valid = list(valid)
    budget_valid = [not any(sources[arm][index]["context"]["over_budget"] for arm in ARMS)
                    for index in range(len(valid))]
    valid = [accepted and budget for accepted, budget in zip(environment_valid, budget_valid, strict=True)]
    identities = [source["receipt"]["environment_instance_id"]
                  for arm in ARMS for source in sources[arm] if source["receipt"] is not None]
    repeated = {name for name, count in Counter(identities).items() if count > 1}
    for index in range(len(valid)):
        if any(sources[arm][index]["receipt"] is not None
               and sources[arm][index]["receipt"]["environment_instance_id"] in repeated for arm in ARMS):
            valid[index] = False
            environment_valid[index] = False
    arms, eligible = {}, {}
    for arm in ARMS:
        arms[arm] = _arm_summary(sources[arm])
        eligible[arm] = [{**source["record"], "success": source["record"]["success"] if valid[index] else None}
                         for index, source in enumerate(sources[arm])]
    paired = study_analysis._paired(eligible["control"], eligible["treatment"])
    paired.update(valid_environment_pairs=sum(environment_valid),
                  invalid_environment_pairs=len(environment_valid) - sum(environment_valid),
                  valid_effect_pairs=sum(valid),
                  context_budget_excluded_pairs=sum(
                      accepted and not budget for accepted, budget
                      in zip(environment_valid, budget_valid, strict=True)))
    cost_difference = _cost_difference(comparison, sources, valid)
    successful_cost = _cost_difference(comparison, sources, valid, successful_only=True)
    per_pair_error_regressions, error_harmed_scenarios = 0, set()
    for index, accepted in enumerate(valid):
        audits = [sources[arm][index]["audit"] for arm in ARMS]
        if accepted and all(audit is not None for audit in audits):
            a, b = audits
            if any(b[name] > a[name] for name in ("incorrect_writes", "omitted_writes", "false_completion")):
                per_pair_error_regressions += 1
                error_harmed_scenarios.add(comparison["task_ids"][index].rsplit("_", 1)[0])
    complete = (all(valid) and paired["unknown_pairs"] == 0
                and all(arms[arm]["business"]["unknown_audits"] == 0 for arm in ARMS))
    informative = {receipt["task_id"].rsplit("_", 1)[0] for receipt in comparison["reference_checks"]
                   if receipt["selected_tickets"] > 0}
    cost_complete = all(arms[arm]["cost"][name] for arm in ARMS for name in (
        "token_cost_complete_all_scheduled", "business_cost_complete_all_scheduled",
        "end_to_end_cost_complete_all_scheduled"))
    gates = evaluate_business_gates(
        protocol, phase=comparison["phase"], evidence_scope=comparison["evidence_scope"], paired=paired,
        informative_family_count=len(informative), error_regressions=per_pair_error_regressions,
        full_coverage=complete, cost_complete=cost_complete, cost_difference=cost_difference,
        matched_success_cost=successful_cost,
    )
    harmed_scenarios = sorted({comparison["task_ids"][index].rsplit("_", 1)[0]
                              for index, accepted in enumerate(valid) if accepted
                              and sources["control"][index]["record"]["success"] is True
                              and sources["treatment"][index]["record"]["success"] is False})
    strata = {}
    for stratum in ("empty", "single_batch", "multiple_batches"):
        indices = [index for index, task_id in enumerate(comparison["task_ids"])
                   if comparison["strata"][task_id] == stratum]
        strata[stratum] = {
            "planned_pairs": len(indices), "valid_environment_pairs": sum(valid[i] for i in indices),
            "arms": {arm: _arm_summary([sources[arm][i] for i in indices]) for arm in ARMS} if indices else None,
            "paired": study_analysis._paired(*([eligible[arm][i] for i in indices] for arm in ARMS)) if indices else None,
        }
    over_budget_attempts = []
    for index in range(len(valid)):
        for arm in ARMS:
            source = sources[arm][index]
            if not source["context"]["over_budget"]:
                continue
            other = ARMS[1] if arm == ARMS[0] else ARMS[0]
            over_budget_attempts.append({
                "pair_index": index, "task_id": source["record"]["task_id"], "arm": arm,
                "status": source["record"]["status"], "success": source["record"]["success"],
                "max_prompt_tokens": source["context"]["max_prompt_tokens"],
                "excess_tokens": max((row["excess_tokens"] for row
                                      in source["context"]["over_budget_generations"]), default=None),
                "over_budget_generations": len(source["context"]["over_budget_generations"]),
                "context_rejections": source["context"]["context_rejections"],
                "counterpart": {
                    "arm": other, "status": sources[other][index]["record"]["status"],
                    "success": sources[other][index]["record"]["success"]},
            })
    context_budget = {
        "declared_context_tokens": comparison["context_limit_tokens"],
        "generation_reserve_tokens": comparison["budget"]["generation"]["max_tokens"],
        "max_prompt_tokens": {
            arm: max((source["context"]["max_prompt_tokens"] for source in sources[arm]
                      if source["context"]["max_prompt_tokens"] is not None), default=None)
            for arm in ARMS},
        "over_budget_attempt_count": len(over_budget_attempts),
        "over_budget_pairs": sorted({row["pair_index"] for row in over_budget_attempts}),
        "over_budget_attempts": over_budget_attempts,
        "accounting": "A returned generation whose prompt plus the frozen generation reserve "
                      "exceeded the declared common context, or a prompt rejected because it no "
                      "longer fit, is real attempted work. It stays in the planned denominator and "
                      "its observed outcome is reported, but the pair is excluded from valid paired "
                      "effects and positives. A rejected prompt size is unknown, not zero.",
    }
    receipts = comparison["reference_checks"]
    treatment_prompts = [receipt.get("treatment_max_prompt_tokens") for receipt in receipts]
    both_arms = all(value is not None for value in treatment_prompts)
    reference_preflight = {
        "context_tokens": comparison["context_limit_tokens"],
        "generation_reserve_tokens": comparison["budget"]["generation"]["max_tokens"],
        "arms_validated": "both" if both_arms else "control_only_legacy",
        "max_prompt_tokens": {
            "control": max(receipt["max_prompt_tokens"] for receipt in receipts),
            "treatment": max(treatment_prompts) if both_arms else None},
        "accounting": ("Both arm prompts are bound to the same reference actions and tokenizer "
                       "receipts before freeze." if both_arms else
                       "Frozen before the treatment-arm preflight. Only the control prompt bound is "
                       "attested; treatment prompt growth beyond the reserve is reported in "
                       "context_budget."),
    }
    analysis_code_sha256, analysis_sources = _source_identity()
    analysis_source = {
        "executed_code_sha256": comparison["code_sha256"],
        "analysis_code_sha256": analysis_code_sha256,
        "amended": analysis_code_sha256 != comparison["code_sha256"],
        "source_sha256": analysis_sources,
        "statement": "The frozen comparison, plans, tasks, and attempt journals were not rewritten. "
                     "This report was recomputed by the analyzer identified here; executed-source "
                     "identity remains the frozen comparison's.",
    }
    return {
        "schema_version": REPORT_VERSION, "comparison_sha256": expected_sha,
        "status": "VERIFIED" if gates["positive_business_result"] else "HARNESS_ONLY"
        if comparison["evidence_scope"] == "synthetic_cpu" else "INCONCLUSIVE"
        if not complete else "PILOT_ONLY" if comparison["phase"] == "pilot" else "NOT_VERIFIED",
        "protocol_sha256": protocol_sha, "registry_sha256": comparison["registry_sha256"],
        "phase": comparison["phase"], "evidence_scope": comparison["evidence_scope"],
        "planned_pairs": len(valid), "planned_attempts": 2 * len(valid),
        "planned_scenarios": len(comparison["scenario_ids"]), "arms": arms, "paired": paired,
        "harmed_scenario_count": len(harmed_scenarios), "harmed_scenarios": harmed_scenarios,
        "per_pair_error_regressions": per_pair_error_regressions,
        "error_harmed_scenarios": sorted(error_harmed_scenarios), "strata": strata,
        "cost_difference_all_planned": cost_difference,
        "cost_difference_matched_successes": successful_cost,
        "preflight_cost": {"reference_checks": comparison["reference_audit"]["task_count"],
                           "earlier_audits": (protocol["amendment"] or {}).get("reference_history", []),
                           "earlier_cost_interpretation": "Earlier failed-context audits are retained. Missing V1 wall time is unknown, not zero; these are shared preflight costs, not LLM failures.",
                           "observed_seconds": comparison["reference_audit"]["elapsed_seconds"],
                           "audit_sha256": comparison["reference_audit"]["checks_sha256"],
                           "generation_calls": 0, "shared_between_arms": True,
                           "accounting": "One shared full-registry preflight audit, not one extra audit per arm or phase."},
        "reference_preflight": reference_preflight, "context_budget": context_budget,
        "analysis_source": analysis_source,
        "gates": gates,
        "source_sha256": comparison["source_sha256"], "source_method": comparison["source_method"],
        "control_source_sha256": comparison["control_source_sha256"],
        "treatment_source_sha256": comparison["treatment_source_sha256"],
        "source_manifest_sha256": comparison["source_manifest_sha256"],
        "source_counts": comparison["source_counts"], "budget_units": comparison["budget_units"],
        "limitations": [
            "CPU fixture results test the protocol only and cannot pass business-result gates.",
            "Development outcomes are exposed pilot evidence, not held-out transfer.",
            "Unknown outcomes, invalid pairs, and missing audits remain in planned coverage.",
            "Attempts that exceeded the declared common context budget are reported in "
            "context_budget and excluded from valid paired effects.",
            "Scenario signatures reject exact overlap but do not certify semantic novelty.",
            "One greedy seed is not an independent repeated model sample.",
            "Degenerate bootstrap intervals do not establish equivalence or population certainty.",
            "End-to-end seconds include failed work, generation, setup, validation, and cleanup. "
            "Reference validation is reported once as shared preflight cost. GPU costs require "
            "separate caller-supplied receipts. These local replays are not production impact.",
        ],
    }


def _frozen_input(path, expected_sha):
    value = _object(path)
    _sha(expected_sha, "input SHA")
    _require(fingerprint(value) == expected_sha, "frozen input changed")
    return value


def main(argv=None):
    """Compose existing registry, model, environment, and benchmark entry points."""
    parser = argparse.ArgumentParser(description="Freeze and report a paired business comparison.")
    commands = parser.add_subparsers(dest="command", required=True)
    source = commands.add_parser("source", help="Record current integration source fingerprints")
    source.add_argument("--output")
    freeze = commands.add_parser("freeze-protocol", help="Retain the original seal and bind an active amendment")
    freeze.add_argument("--frame", default="config/business-study-20261126-001.json")
    freeze.add_argument("--family-plan", required=True)
    freeze.add_argument("--family-plan-sha256", required=True)
    freeze.add_argument("--original-family-plan")
    freeze.add_argument("--original-family-plan-sha256")
    freeze.add_argument("--amendment")
    freeze.add_argument("--amendment-sha256")
    freeze.add_argument("--reference-amendment")
    freeze.add_argument("--reference-amendment-sha256")
    freeze.add_argument("--output", required=True)
    for name in ("freeze-comparison", "run", "report"):
        command = commands.add_parser(name)
        command.add_argument("--protocol", required=True)
        command.add_argument("--protocol-sha256", required=True)
        command.add_argument("--business-registry", required=True)
        command.add_argument("--business-registry-sha256", required=True)
        command.add_argument("--output", required=True)
        if name == "freeze-comparison":
            command.add_argument("--phase", choices=PHASES, required=True)
            command.add_argument("--model", required=True)
            command.add_argument("--backend-file", required=True)
            command.add_argument("--backend-sha256", required=True)
            command.add_argument("--reference-audit", required=True)
            command.add_argument("--control-equivalence", required=True)
            command.add_argument("--control-equivalence-sha256", required=True)
            command.add_argument("--evidence-scope", choices=sorted(benchmark.SCOPES), default="real_model")
        else:
            command.add_argument("--comparison", required=True)
            command.add_argument("--comparison-sha256", required=True)
            if name == "run":
                command.add_argument("--endpoint", required=True)
                command.add_argument("--work-dir")
                command.add_argument("--resource-costs-file")
            else:
                command.add_argument("--run-directory")
    args = parser.parse_args(argv)
    if args.command == "source":
        code, hashes = _source_identity()
        result = {"code_sha256": code, "source_sha256": hashes, "method": SOURCE_METHOD}
        if args.output:
            _write_new(args.output, result)
    elif args.command == "freeze-protocol":
        for path, digest in ((args.original_family_plan, args.original_family_plan_sha256),
                             (args.amendment, args.amendment_sha256),
                             (args.reference_amendment, args.reference_amendment_sha256)):
            if bool(path) != bool(digest):
                parser.error("a frozen input path and its SHA256 are required together")
        active = _frozen_input(args.family_plan, args.family_plan_sha256)
        original = _frozen_input(args.original_family_plan, args.original_family_plan_sha256) \
            if args.original_family_plan else active
        amendment = _frozen_input(args.amendment, args.amendment_sha256) if args.amendment else None
        reference_amendment = _frozen_input(args.reference_amendment, args.reference_amendment_sha256) \
            if args.reference_amendment else None
        history = []
        if args.reference_amendment:
            for label in ("reference-v1", "reference-v2"):
                prior = _object(Path(args.reference_amendment).parent / label / "summary.json")
                history.append({"label": label, "summary_sha256": fingerprint(prior),
                                "reference_tasks": prior["reference_tasks"],
                                "reference_completed": prior["reference_completed"],
                                "context_overflow_tasks": prior["context_overflow_tasks"],
                                "elapsed_seconds": prior.get("elapsed_seconds"), "model_calls": 0})
        protocol = build_protocol(args.frame, active, original_family_freeze=original, amendment=amendment,
                                  reference_amendment=reference_amendment, reference_history=history)
        result = {"protocol_sha256": freeze_protocol(args.output, protocol)}
    else:
        from .business_scenarios import load_business_registry
        from .ticket_workflow import DOCUMENT_INDEX_SHA256, TicketEnvironment, workflow_tool_schemas

        protocol = load_protocol(args.protocol, args.protocol_sha256)
        registry = load_business_registry(args.business_registry, args.business_registry_sha256)
        if args.command == "freeze-comparison":
            schemas = {arm: workflow_tool_schemas(experimental_batch_updates=arm == "treatment") for arm in ARMS}
            tasks = {arm: registry.tasks(PHASES[args.phase], tools=schemas[arm]) for arm in ARMS}
            comparison = build_comparison(
                protocol, args.protocol_sha256, registry, tasks, schemas, phase=args.phase,
                model_id=args.model, expected_backend=_frozen_input(args.backend_file, args.backend_sha256),
                context_limit_tokens=protocol["budget"]["context_tokens"],
                reference_checks=load_reference_checks(args.reference_audit, registry, protocol),
                control_equivalence=_frozen_input(args.control_equivalence, args.control_equivalence_sha256),
                public_reference_sha256=DOCUMENT_INDEX_SHA256, evidence_scope=args.evidence_scope,
            )
            result = {"comparison_sha256": freeze_comparison(args.output, comparison)}
        elif args.command == "run":
            from .model import LocalModel

            comparison = _frozen_input(args.comparison, args.comparison_sha256)
            _require(comparison["evidence_scope"] == "real_model", "CLI model dispatch requires real-model scope")
            tasks = {arm: registry.tasks(comparison["partition"], tools=workflow_tool_schemas(
                experimental_batch_updates=arm == "treatment")) for arm in ARMS}
            generation = comparison["budget"]["generation"]
            model = LocalModel(args.endpoint, comparison["model_id"], max_tokens=generation["max_tokens"],
                               temperature=generation["temperature"], timeout=generation["request_timeout"],
                               json_output=generation["json_output"])
            resource_costs = None
            if args.resource_costs_file:
                rows = json.loads(Path(args.resource_costs_file).read_text())
                _require(type(rows) is list, "resource costs must be per-scheduled-arm receipt rows")
                resource_costs = {}
                for row in rows:
                    _require(type(row) is dict and set(row) == {"pair_index", "arm", "gpu_seconds", "source"},
                             "invalid resource cost row")
                    key = (row["pair_index"], row["arm"])
                    _require(key in schedule(comparison) and key not in resource_costs,
                             "resource receipt is duplicated or unplanned")
                    resource_costs[key] = {name: row[name] for name in ("gpu_seconds", "source")}

            def world_factory(task, arm):
                return TicketEnvironment(
                    task, registry=registry, registry_sha256=registry.registry_sha256,
                    experimental_batch_updates=arm == "treatment", work_dir=args.work_dir,
                    **comparison["budget"]["business"],
                )

            result = run_comparison(
                args.comparison, args.comparison_sha256, protocol, args.protocol_sha256, registry, tasks,
                model, world_factory, output=args.output, attest=lambda world: world.pairing_receipt,
                audit=lambda world: world.business_audit, resource_costs=resource_costs,
            )
        else:
            comparison = _frozen_input(args.comparison, args.comparison_sha256)
            directory = Path(args.run_directory) if args.run_directory else Path(args.comparison).parent
            runs = {(index, arm): directory / f"{index:03d}-{arm}" for index, arm in schedule(comparison)
                    if (directory / f"{index:03d}-{arm}").is_dir()}
            result = analyze_comparison(args.comparison, args.comparison_sha256, protocol,
                                        args.protocol_sha256, registry, runs)
            _write_new(args.output, result)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
