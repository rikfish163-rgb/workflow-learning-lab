"""Compare the legacy default ticket entry point with its frozen pre-change source."""

import argparse
import ast
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "ticket_tools.py", "ticket_workflow.py", "vector_retrieval.py",
    "document_retrieval.py", "prompts.py", "model.py", "runner.py",
)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def search_ast(path):
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "DocumentRetriever")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "search")
    return ast.dump(method, include_attributes=False)


def public_episodes(path):
    rows = []
    for line in (path / "episodes.jsonl").read_text().splitlines():
        value = json.loads(line)["episode"]
        rows.append({"task_id": value["task"]["task_id"], "success": value["success"],
                     "termination": value["termination"],
                     "steps": [{key: step[key] for key in ("action", "observation")}
                               for step in value["steps"]]})
    return rows


def verify(baseline, output):
    baseline, output = Path(baseline).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    manifest_path = baseline.parent / "baseline-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for name, expected in manifest.items():
        if file_sha(baseline / name) != expected:
            raise ValueError("frozen baseline changed")
    manifest_sha = hashlib.sha256(json.dumps(manifest).encode()).hexdigest()
    original = {name: file_sha(baseline / "wll" / name) for name in SOURCES}
    current = {name: file_sha(ROOT / "wll" / name) for name in SOURCES}
    unchanged = ("document_retrieval.py", "prompts.py", "model.py", "runner.py")
    if any(original[name] != current[name] for name in unchanged):
        raise ValueError("legacy model, prompt, runner, or citation boundary changed")
    if search_ast(baseline / "wll/vector_retrieval.py") != search_ast(ROOT / "wll/vector_retrieval.py"):
        raise ValueError("default vector search changed")
    runs = {}
    for label, root in (("baseline", baseline), ("current", ROOT)):
        path = output / label
        env = dict(os.environ, PYTHONPATH=str(root), CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
        started = time.monotonic()
        with (output / f"{label}.log").open("x") as log:
            result = subprocess.run(
                [sys.executable, "-B", "-m", "wll.cli", "benchmark-ticket-demo", "--output", str(path)],
                cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=180,
            )
        if result.returncode:
            raise RuntimeError(f"{label} control demo failed")
        runs[label] = {"seconds": time.monotonic() - started, "episodes": public_episodes(path)}
    if runs["baseline"]["episodes"] != runs["current"]["episodes"]:
        raise ValueError("legacy default public episode observations changed")
    if current != {name: file_sha(ROOT / "wll" / name) for name in SOURCES}:
        raise ValueError("control source changed during verification")
    evidence = {
        "scope": "synthetic_cpu_legacy_control_equivalence_not_llm_quality",
        "baseline_manifest_sha256": manifest_sha,
        "baseline_source_sha256": original, "source_sha256": current,
        "episodes_per_side": len(runs["baseline"]["episodes"]),
        "public_episodes_equal": True, "default_search_ast_equal": True,
        "public_projection_sha256": fingerprint(runs["baseline"]["episodes"]),
        "timings_recorded_not_latency_claim": {key: value["seconds"] for key, value in runs.items()},
        "model_calls": 0,
    }
    evidence_path = output / "evidence.json"
    evidence_path.write_text(json.dumps(evidence, indent=2) + "\n")
    receipt = {"verified": True, "evidence_sha256": file_sha(evidence_path),
               "baseline_manifest_sha256": manifest_sha, "source_sha256": current}
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify(args.baseline, args.output)


if __name__ == "__main__":
    main()
