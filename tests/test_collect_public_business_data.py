from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.collect_public_business_data import (
    collect_public_business_data,
    normalize_public_issues,
    redact_public_text,
    source_request_url,
)
from wll.business_scenarios import SOURCE_RULES, business_family_plan, validate_business_sources
from wll.protocol import fingerprint


def payload(count=12):
    return {
        "incomplete_results": False,
        "items": [{"number": 80000 + index, "html_url": f"https://github.com/vllm-project/vllm/issues/{80000 + index}",
                   "title": f"Public bug report {index}", "created_at": f"2026-11-01T00:{index:02}:00Z",
                   "updated_at": "2026-11-04T00:00:00Z", "state": "open" if index % 2 == 0 else "closed",
                   "labels": [{"name": "bug"}] + ([{"name": "runtime"}] if index % 2 else []),
                   "body": "A private contact and an accepted solution must not be collected.",
                   "user": {"login": "do-not-collect"}, "assignees": [{"login": "do-not-collect"}]}
                  for index in range(count)],
    }


def test_collection_requires_exact_protocol_ack_before_fetch(tmp_path):
    called = []
    with pytest.raises(ValueError):
        collect_public_business_data(plan=business_family_plan(), protocol_contract={"role": "protocol"},
                                     raw_dir=tmp_path / "download", output=tmp_path / "sources.json",
                                     fetcher=lambda url: called.append(url))
    assert called == []
    assert not (tmp_path / "download").exists()


def test_collector_retains_public_facts_but_no_body_identity_or_solution(tmp_path):
    source = payload()
    source["items"][0]["title"] = "Bug contact agent@example.org token=super-secret-data"
    source["items"][0]["body"] = "accepted_answer: write this solution; email hidden@example.org"
    source["items"].reverse()
    plan = business_family_plan()
    urls = []

    def fetch(url):
        urls.append(url)
        return source, hashlib.sha256(json.dumps(source).encode()).hexdigest()

    result = collect_public_business_data(plan=plan,
                                         protocol_contract={"role": "protocol", "data_plan_sha256": fingerprint(plan)},
                                         raw_dir=tmp_path / "download", output=tmp_path / "sources.json", fetcher=fetch)
    manifest = json.loads((tmp_path / "sources.json").read_text())
    validate_business_sources(manifest)
    saved = (tmp_path / "sources.json").read_text() + (tmp_path / "download/source-records.json").read_text()
    assert urls == [source_request_url()]
    assert result["source_count"] == 12
    assert [row["issue_number"] for row in manifest["records"]] == list(range(80000, 80012))
    assert manifest["records"][0]["state"] == "open"
    assert manifest["records"][1]["labels"] == ["bug", "runtime"]
    assert manifest["records"][0]["created_at"] == "2026-11-01T00:00:00Z"
    assert manifest["records"][0]["updated_at"] == "2026-11-04T00:00:00Z"
    assert "agent@example.org" not in saved
    assert "super-secret-data" not in saved
    assert "accepted_answer" not in saved
    assert "hidden@example.org" not in saved
    assert "do-not-collect" not in saved
    assert manifest["records"][0]["redactions"] == {"credential_assignment": 1, "email": 1}
    assert manifest["source_rules"]["fields"] == ["title", "state", "labels", "created_at", "updated_at"]


@pytest.mark.parametrize("mutation", [
    lambda item: item.update(html_url="https://github.com/other/project/issues/80000"),
    lambda item: item.update(created_at="2026-10-31T23:59:59Z"),
    lambda item: item.update(labels=[{"name": "feature"}]),
    lambda item: item.update(state="private"),
    lambda item: item.update(number=True),
])
def test_source_role_repository_window_and_public_identity_are_checked(mutation):
    source = payload(1)
    mutation(source["items"][0])
    with pytest.raises(ValueError):
        normalize_public_issues(source)


def test_pull_requests_and_incomplete_search_cannot_become_issue_records():
    source = payload(2)
    source["items"][0]["pull_request"] = {"url": "not-a-support-issue"}
    assert len(normalize_public_issues(source)) == 1
    source["incomplete_results"] = True
    with pytest.raises(ValueError):
        normalize_public_issues(source)


def test_duplicate_issue_ids_are_not_artificial_source_diversity():
    source = payload(1)
    source["items"].append(copy.deepcopy(source["items"][0]))
    with pytest.raises(ValueError):
        normalize_public_issues(source)


def test_redaction_does_not_remove_the_problem_description():
    title, counts = redact_public_text("CUDA failure; ghp_12345678901234567890; call +1 555 123 4567")
    assert title.startswith("CUDA failure;")
    assert "ghp_12345678901234567890" not in title
    assert "+1 555" not in title
    assert counts == {"credential": 1, "phone": 1}


def test_shortfall_is_recorded_without_padding_or_overwriting(tmp_path):
    plan = business_family_plan()
    result = collect_public_business_data(plan=plan,
                                         protocol_contract={"role": "protocol", "data_plan_sha256": fingerprint(plan)},
                                         raw_dir=tmp_path / "download", output=tmp_path / "sources.json",
                                         fetcher=lambda url: (payload(2), "a" * 64))
    assert result["source_shortfall"] is True
    assert result["source_count"] == 2
    original = (tmp_path / "sources.json").read_bytes()
    with pytest.raises(FileExistsError):
        collect_public_business_data(plan=plan,
                                     protocol_contract={"role": "protocol", "data_plan_sha256": fingerprint(plan)},
                                     raw_dir=tmp_path / "another-download", output=tmp_path / "sources.json")
    assert (tmp_path / "sources.json").read_bytes() == original
    assert not (tmp_path / "another-download").exists()


def test_cli_requires_isolated_python_before_reading_downloads(tmp_path):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, str(root / "scripts/collect_public_business_data.py"),
                             "audit", "--sources", str(tmp_path / "missing.json")],
                            capture_output=True, text=True, cwd=root)
    assert result.returncode == 2
    assert "python3 -I" in result.stderr
    assert SOURCE_RULES["exclude"] == ["pull_requests", "body", "comments", "answers", "authors", "assignees"]
