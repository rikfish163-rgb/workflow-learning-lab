#!/usr/bin/env python3
"""Freeze and collect read-only public issue problem metadata, without answers."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wll.business_scenarios import (
    DATA_KIND,
    SOURCE_RULES,
    SOURCE_VERSION,
    freeze_business_plan,
    load_business_plan,
    redact_public_text,
    validate_business_sources,
)
from wll.protocol import fingerprint


def _timestamp(value: str) -> str:
    if type(value) is not str:
        raise ValueError("Public source timestamps must be UTC strings.")
    try:
        timestamp = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        raise ValueError("Public source timestamps must be canonical UTC strings.") from None
    return timestamp.strftime("%Y-%m-%dT%H:%M:%SZ")


def source_request_url() -> str:
    repository = SOURCE_RULES["repository"]
    window = f"{SOURCE_RULES['created_after'][:10]}..{SOURCE_RULES['created_before'][:10]}"
    query = f"repo:{repository} is:issue label:{SOURCE_RULES['label']} created:{window}"
    parameters = urllib.parse.urlencode({"q": query, "sort": "created", "order": "asc", "per_page": 100})
    return "https://api.github.com/search/issues?" + parameters


def fetch_public_issues(url: str) -> tuple[dict, str]:
    if url != source_request_url():
        raise ValueError("The collector can only request its frozen public issue query.")
    request = urllib.request.Request(url, headers={
        "Accept": "application/vnd.github+json", "User-Agent": "wll-public-business-collector-v1",
        "X-GitHub-Api-Version": "2022-11-28",
    })
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            raw = response.read(8 * 1024 * 1024 + 1)
    except urllib.error.HTTPError as error:
        raise ValueError(f"Public source GET failed with HTTP {error.code}.") from None
    except urllib.error.URLError:
        raise ValueError("Public source GET failed before receiving a complete response.") from None
    if len(raw) > 8 * 1024 * 1024:
        raise ValueError("Public issue response exceeds the collection limit.")
    try:
        value = json.loads(raw)
    except (ValueError, UnicodeError):
        raise ValueError("Public source GET returned invalid JSON.") from None
    return value, hashlib.sha256(raw).hexdigest()


def normalize_public_issues(payload: dict) -> list[dict]:
    """Read only whitelisted problem metadata. Never access body or comment text."""
    if (type(payload) is not dict or type(payload.get("items")) is not list
            or payload.get("incomplete_results") is not False):
        raise ValueError("Public issue search is incomplete or has an invalid shape.")
    records = []
    repository = SOURCE_RULES["repository"]
    seen = set()
    for item in payload["items"]:
        if type(item) is not dict:
            raise ValueError("Public issue search contains an invalid item.")
        if "pull_request" in item:
            continue
        number = item.get("number")
        expected_url = f"https://github.com/{repository}/issues/{number}"
        if type(number) is not int or number < 1 or item.get("html_url") != expected_url:
            raise ValueError("Public issue repository or issue identity is invalid.")
        if number in seen:
            raise ValueError("Public issue search repeats an issue.")
        seen.add(number)
        created = _timestamp(item.get("created_at"))
        updated = _timestamp(item.get("updated_at"))
        if not SOURCE_RULES["created_after"] <= created <= SOURCE_RULES["created_before"]:
            raise ValueError("Public issue lies outside the frozen time window.")
        state = item.get("state")
        if type(state) is not str or state not in {"open", "closed"}:
            raise ValueError("Public issue state is invalid.")
        labels = item.get("labels")
        if type(labels) is not list or len(labels) > 50:
            raise ValueError("Public issue label names are invalid.")
        title, counts = redact_public_text(item.get("title"))
        clean_labels = []
        for label in labels:
            if type(label) is not dict:
                raise ValueError("Public issue label names are invalid.")
            name, redactions = redact_public_text(label.get("name"), maximum=64)
            clean_labels.append(name)
            for key, count in redactions.items():
                counts[key] = counts.get(key, 0) + count
        clean_labels = sorted(set(clean_labels))
        if SOURCE_RULES["label"] not in clean_labels:
            raise ValueError("Public issue is missing the frozen required label.")
        original_sha = hashlib.sha256(item["title"].encode("utf-8")).hexdigest()
        source_id = f"github:{repository}:{number}"
        revision = {"source_id": source_id, "updated_at": updated,
                    "original_title_sha256": original_sha, "state": state, "labels": clean_labels}
        records.append({
            "source_id": source_id, "repository": repository, "issue_number": number,
            "source_url": expected_url, "created_at": created, "updated_at": updated,
            "title": title, "state": state, "labels": clean_labels,
            "title_sha256": hashlib.sha256(title.encode("utf-8")).hexdigest(),
            "original_title_sha256": original_sha, "revision_sha256": fingerprint(revision),
            "redactions": counts,
        })
    records.sort(key=lambda row: (row["created_at"], row["issue_number"]))
    return records[:SOURCE_RULES["record_limit"]]


def _write_json(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2)
        stream.write("\n")


def collect_public_business_data(
    *, plan: dict, protocol_contract: dict, raw_dir: str | Path,
    output: str | Path, fetcher=fetch_public_issues,
) -> dict:
    """Collect after exact protocol acknowledgement and preserve an immutable snapshot."""
    plan_sha = fingerprint(plan)
    if (type(protocol_contract) is not dict or protocol_contract.get("role") != "protocol"
            or protocol_contract.get("data_plan_sha256") != plan_sha):
        raise ValueError("Protocol has not acknowledged this exact pre-collection data plan.")
    destination = Path(output)
    directory = Path(raw_dir)
    if destination.exists() or directory.exists():
        raise FileExistsError("Collection needs a new output and a new empty download directory.")
    directory.mkdir(mode=0o700, parents=True)
    payload, response_sha = fetcher(source_request_url())
    records = normalize_public_issues(payload)
    manifest = {
        "schema_version": SOURCE_VERSION, "data_kind": DATA_KIND,
        "plan_sha256": plan_sha, "source_rules": dict(SOURCE_RULES), "records": records,
        "collection": {
            "request_url": source_request_url(), "method": "GET", "response_sha256": response_sha,
            "collected_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "collector_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "stored_fields": "redacted problem metadata only; full response discarded",
            "source_count": len(records), "source_limit": SOURCE_RULES["record_limit"],
            "source_shortfall": len(records) < SOURCE_RULES["record_limit"],
            "answers_collected": False, "individual_identities_collected": False,
        },
    }
    validate_business_sources(manifest)
    # The download snapshot is already sanitized. Raw bodies, author identities,
    # comments, and credentials are neither written nor included in the manifest.
    _write_json(directory / "source-records.json", {"records": records, "response_sha256": response_sha})
    _write_json(destination, manifest)
    return {"sources_sha256": fingerprint(manifest), "source_count": len(records),
            "source_shortfall": manifest["collection"]["source_shortfall"], "data_kind": DATA_KIND}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("freeze", help="Freeze exact family membership before collection")
    freeze.add_argument("--output", type=Path, required=True)
    collect = commands.add_parser("collect", help="Read the preregistered public source query once")
    collect.add_argument("--plan", type=Path, required=True)
    collect.add_argument("--plan-sha256", required=True)
    collect.add_argument("--protocol-contract", type=Path, required=True)
    collect.add_argument("--raw-dir", type=Path, required=True)
    collect.add_argument("--output", type=Path, required=True)
    audit = commands.add_parser("audit", help="Validate a sanitized source manifest without network access")
    audit.add_argument("--sources", type=Path, required=True)
    args = parser.parse_args(argv)
    if not sys.flags.isolated:
        parser.error("Run this script with python3 -I from the trusted project directory.")
    try:
        if args.command == "freeze":
            result = {"plan_sha256": freeze_business_plan(args.output)}
        elif args.command == "collect":
            plan = load_business_plan(args.plan, args.plan_sha256)
            contract = json.loads(args.protocol_contract.read_text(encoding="utf-8"))
            result = collect_public_business_data(plan=plan, protocol_contract=contract,
                                                  raw_dir=args.raw_dir, output=args.output)
        else:
            sources = json.loads(args.sources.read_text(encoding="utf-8"))
            validate_business_sources(sources)
            result = {"sources_sha256": fingerprint(sources), "source_count": len(sources["records"]),
                      "answers_collected": False, "data_kind": DATA_KIND}
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
