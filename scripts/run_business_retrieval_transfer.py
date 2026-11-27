"""Evaluate a frozen support scorer on independently authored product queries."""

import argparse
import hashlib
import json
import os
import statistics
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _read(path):
    return json.loads(Path(path).read_text())


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write_new(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def run(freeze_path, scorer_path, output, *, repetitions=5):
    if repetitions != 5:
        raise ValueError("the frozen transfer comparison uses five alternating repetitions")
    started = time.perf_counter()
    frozen = _read(freeze_path)
    if frozen.get("status") != "sealed_before_new_request_scoring" or frozen.get("seed") != 53:
        raise ValueError("expected the sealed independent transfer request set")
    inputs = {}
    for key in ("public_requests", "private_gold", "corpus"):
        path = ROOT / frozen[f"{key}_path"]
        if _sha(path) != frozen[f"{key}_file_sha256"]:
            raise ValueError("frozen transfer data changed")
        inputs[key] = _read(path)
    public, gold = inputs["public_requests"], inputs["private_gold"]
    if public.get("gold_included") is not False or gold.get("role") != "evaluation_only":
        raise ValueError("public requests and private gold must be separate")
    if public["request_set_id"] != gold["request_set_id"]:
        raise ValueError("request and gold identities differ")
    requests = {row["request_id"]: row for row in public["requests"]}
    labels = {row["request_id"]: row for row in gold["gold"]}
    if list(requests) != frozen["request_ids"] or set(labels) != set(requests):
        raise ValueError("frozen query membership changed")
    if len(requests) != frozen["request_count"]:
        raise ValueError("duplicate or missing transfer requests")
    selected = _read(scorer_path)
    if selected.get("claim_scope") != "calibration-only; no independent or business-outcome claim":
        raise ValueError("expected the training-selected scorer configuration")
    if selected["minimum_support"] != -2 or selected["candidate_limit"] != 5:
        raise ValueError("transfer must not retune the selected floor or candidate limit")
    if len(inputs["corpus"]["documents"]) != frozen["physical_document_count"]:
        raise ValueError("frozen corpus count changed")
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=False)
    code = ("scripts/run_business_retrieval_transfer.py", "wll/evidence_retrieval.py",
            "wll/vector_retrieval.py", "wll/retrieval_evaluation.py", "wll/document_retrieval.py")
    source = {name: _sha(ROOT / name) for name in code}
    protocol = {
        "scope": "independent_product_corpus_query_transfer_not_business_completion",
        "frozen_before_scoring_epoch": time.time(), "data_freeze": frozen,
        "scorer_file_sha256": _sha(scorer_path), "source_sha256": source,
        "minimum_support": -2, "candidate_limit": 5, "repetitions": repetitions,
        "order": ["control,selected" if index % 2 == 0 else "selected,control"
                  for index in range(repetitions)],
        "unique_query_denominator": len(requests), "repetitions_are_not_new_queries": True,
        "acceptance": "zero errors, no answerable support loss, fewer unsupported returns; latency separately reported",
        "input_validation_seconds": time.perf_counter() - started,
    }
    _write_new(directory / "protocol.json", protocol)

    from wll.evidence_retrieval import CrossEncoderSupportScorer, EvidenceRetriever
    from wll.retrieval_evaluation import DevelopmentQuery, DevelopmentQuerySet, evaluate_retrieval
    from wll.vector_retrieval import create_retriever, load_documents

    documents = load_documents(ROOT / frozen["corpus_path"])
    config = dict(selected["base_configuration"])
    config["cache_path"] = str(ROOT / "output/career-strengthening-20261122-001/retrieval/bge-vector-cache.json")
    setup_started = time.perf_counter()
    base = create_retriever(documents, **config)
    scorer = CrossEncoderSupportScorer(asset_directory=ROOT / selected["scorer_kwargs"]["asset_directory"])
    treatment = EvidenceRetriever(base, scorer, minimum_support=-2, candidate_limit=5)
    if scorer.spec.registration() != selected["registration"]["support"]:
        raise ValueError("support model or optional package identity changed")
    corpus_sha = base.bm25.registration()["corpus_sha256"]
    queries = []
    for name in frozen["request_ids"]:
        row, label = requests[name], labels[name]
        queries.append(DevelopmentQuery(
            name, label["family"], row["query"], row["context"], date.fromisoformat(row["as_of"]),
            label["answerable"], tuple((item["doc_id"], item["version"])
                                      for item in label["relevant_documents"]),
            row["sources"], row["versions"],
        ))
    query_set = DevelopmentQuerySet(public["request_set_id"], corpus_sha, tuple(queries), frozen["seed"])
    scorer.prepare()
    setup_seconds = time.perf_counter() - setup_started
    warm_inputs = {"query": "Which fields does ticket_readback return?",
                   "context": {"product": "ticketdesk", "api_version": "v1"},
                   "as_of": date(2026, 11, 26)}
    warm_started = time.perf_counter()
    base.search(**warm_inputs)
    treatment.search(**warm_inputs)
    warm_seconds = time.perf_counter() - warm_started

    class Adapter:
        def __init__(self, retriever):
            self.retriever = retriever
            self.documents = documents
            self.scoring_seconds = 0.0
            self.real_pair_scores = 0

        def registration(self):
            return self.retriever.registration()

        def search(self, **public_inputs):
            if self.retriever is base:
                return base.search(**public_inputs)
            evidence = treatment.search_with_evidence(**public_inputs)
            self.scoring_seconds += evidence.scoring_seconds
            self.real_pair_scores += len(evidence.support_scores)
            return evidence.result

    adapters = {"control": Adapter(base), "selected": Adapter(treatment)}
    results = {"control": [], "selected": []}
    for index in range(repetitions):
        order = ("control", "selected") if index % 2 == 0 else ("selected", "control")
        for arm in order:
            report = evaluate_retrieval(adapters[arm], query_set)
            report["measurement_kind"] = "independent_authored_product_query_transfer"
            report["transfer_set"] = report.pop("development_set")
            _write_new(directory / f"{arm}-{index:02d}.json", report)
            results[arm].append(report)
    if source != {name: _sha(ROOT / name) for name in code}:
        raise ValueError("executed retrieval source changed during comparison")
    summary = {}
    for arm, runs in results.items():
        counts = [{"support": row["answerable"]["support_count_at_k"]["5"],
                   "answerable": row["answerable"]["query_count"],
                   "answerable_abstentions": row["answerable"]["abstention_count"],
                   "unsupported_returns": row["unanswerable"]["unsupported_return_count"],
                   "unsupported": row["unanswerable"]["query_count"],
                   "correct_abstentions": row["unanswerable"]["abstention_count"],
                   "errors": row["totals"]["retrieval_errors"]} for row in runs]
        times = [row["timings_seconds"]["retrieval_total"] for row in runs]
        summary[arm] = {"unique_query_counts": counts[0], "same_counts_every_repetition": all(row == counts[0] for row in counts),
                        "repetitions": repetitions, "queries_per_run": len(requests),
                        "timing_unit": "one full request-set run, not one query",
                        "all_repetition_counts": counts,
                        "request_attempts": sum(row["totals"]["query_count"] for row in runs),
                        "warm_request_seconds_median": statistics.median(times),
                        "warm_request_seconds_range": [min(times), max(times)],
                        "pair_scoring_seconds": adapters[arm].scoring_seconds,
                        "real_pair_scores": adapters[arm].real_pair_scores}
    report = {"protocol": protocol, "results": summary,
              "reference_coverage_gain": all(
                  right["support"] >= left["support"]
                  and right["unsupported_returns"] < left["unsupported_returns"]
                  and left["errors"] == right["errors"] == 0
                  for left, right in zip(summary["control"]["all_repetition_counts"],
                                         summary["selected"]["all_repetition_counts"], strict=True)
              ),
              "business_completion_claim": False, "scoring_is_not_entailment": True,
              "cold_setup_seconds": setup_seconds, "separate_warmup_seconds": warm_seconds,
              "scorer_preparation": scorer.preparation_costs,
              "whole_run_seconds_before_publication": time.perf_counter() - started,
              "llm_generation_calls": 0, "gpu_calls": 0}
    _write_new(directory / "report.json", report)
    print(json.dumps({"reference_coverage_gain": report["reference_coverage_gain"], "results": summary,
                      "business_completion_claim": False}, indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--scorer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.freeze, args.scorer, args.output)


if __name__ == "__main__":
    main()
