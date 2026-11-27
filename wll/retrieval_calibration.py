"""Reproduce the two frozen TicketDesk training-only threshold protocols.

Freeze input identity, the candidate grid, coverage gates, and encoder identity
before running retrieval. DevelopmentQuery is reused only as the evaluator's
validated row contract; development or held-out files are never accepted here.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime
from pathlib import Path

from .document_retrieval import BM25Index, Document
from .protocol import fingerprint
from .retrieval_evaluation import DevelopmentQuery, DevelopmentQuerySet, evaluate_retrieval
from .vector_retrieval import (
    BGE_SPEC,
    BGEEncoder,
    DocumentRetriever,
    EmbeddingEncoder,
    EmbeddingSpec,
    create_retriever,
    filter_documents,
    load_documents,
)

_TRAINING_CORPUS_ID = "ticket-public-tool-schema-retrieval-training-001"
_BASE_CONFIG = {
    "algorithm": "hybrid", "top_k": 5, "max_tokens": 2048, "max_chars": 8000,
    "min_similarity": 0.0, "rrf_constant": 60,
    "min_query_score": None, "minimum_dense_score": None,
}
_QUERY_PROTOCOL = {
    "protocol_id": "retrieval-training-calibration-001", "seed": 0,
    "candidate_min_query_scores": [index / 1000 for index in range(34)],
    "algorithm": "hybrid", "min_similarity": 0.0, "rrf_constant": 60,
    "top_k": 5, "max_tokens": 2048, "max_chars": 8000,
    "token_counter_id": "utf8_bytes_v1",
    "selection_order": [
        "require_answerable_support_at_5_1.0", "require_answerable_recall_at_5_1.0",
        "maximize_unanswerable_abstention", "maximize_min_query_score",
    ],
}
_QUERY_FIELDS = {
    "query_id", "scenario_id", "query", "context", "as_of", "answerable",
    "relevant_documents", "sources", "versions",
}


@dataclass(frozen=True)
class _TrainingInputs:
    documents: tuple[Document, ...]
    evaluation_set: DevelopmentQuerySet
    registration_json: str

    def registration(self) -> dict:
        return json.loads(self.registration_json)


def _string_list(value) -> bool:
    return isinstance(value, list) and all(
        isinstance(item, str) and item.strip() for item in value
    ) and len(set(value)) == len(value)


def _load_training_inputs(documents_path: str | Path, queries_path: str | Path) -> _TrainingInputs:
    record = json.loads(Path(queries_path).read_text(encoding="utf-8"))
    if (
        not isinstance(record, dict)
        or set(record) != {
            "schema_version", "query_set_id", "split", "content_kind", "corpus_sha256",
            "seed", "source", "partition", "protocol", "queries",
        }
        or type(record["schema_version"]) is not int or record["schema_version"] != 1
        or record["split"] != "training"
        or record["content_kind"] != "synthetic_training_calibration_queries"
        or not isinstance(record["queries"], list)
    ):
        raise ValueError("expected an explicit version-1 synthetic training calibration query set")
    source = record["source"]
    if (
        not isinstance(source, dict)
        or set(source) != {"functions", "public_schema_sha256", "schema_snapshot"}
        or not _string_list(source["functions"])
        or set(source["functions"]) != {
            "wll.ticket_tools.tool_schemas", "wll.ticket_workflow.workflow_tool_schemas",
            "wll.ticket_tools public module docstring for name/arguments call format",
        }
        or not isinstance(source["schema_snapshot"], list)
        or any(
            not isinstance(schema, dict)
            or set(schema) != {"name", "inputSchema", "outputSchema"}
            or not isinstance(schema["name"], str)
            or not isinstance(schema["inputSchema"], dict)
            or not isinstance(schema["outputSchema"], dict)
            for schema in source["schema_snapshot"]
        )
        or sorted(schema["name"] for schema in source["schema_snapshot"]) != [
            "business_query", "document_search", "ticket_get", "ticket_readback", "ticket_update",
        ]
        or fingerprint(source["schema_snapshot"]) != source["public_schema_sha256"]
    ):
        raise ValueError("training public schema source identity mismatch")
    partition = record["partition"]
    if (
        not isinstance(partition, dict)
        or set(partition) != {
            "corpus_role", "query_role", "answerable_families", "development_role",
            "development_query_set_sha256", "development_intents_excluded_from_training",
        }
        or partition["corpus_role"] != "public_tool_schema_training_references"
        or partition["query_role"] != "training_threshold_calibration"
        or partition["development_role"] != "frozen_evaluation_and_score_diagnosis"
        or not _string_list(partition["answerable_families"])
        or not _string_list(partition["development_intents_excluded_from_training"])
    ):
        raise ValueError("training corpus/query partition roles mismatch")
    protocol = record["protocol"]
    if (
        not isinstance(protocol, dict)
        or set(protocol) != set(_QUERY_PROTOCOL) | {"no_qualifying_candidate", "measurement_order"}
        or fingerprint({name: protocol[name] for name in _QUERY_PROTOCOL})
        != fingerprint(_QUERY_PROTOCOL)
        or not isinstance(protocol["no_qualifying_candidate"], str)
        or not protocol["no_qualifying_candidate"].strip()
        or not _string_list(protocol["measurement_order"])
        or type(record["seed"]) is not int or record["seed"] != protocol["seed"]
    ):
        raise ValueError("expected the frozen retrieval-training-calibration-001 protocol and seed")

    queries = []
    for item in record["queries"]:
        if (
            not isinstance(item, dict) or set(item) != _QUERY_FIELDS | {"family", "role"}
            or not isinstance(item["family"], str) or not item["family"].strip()
            or item["family"] in partition["development_intents_excluded_from_training"]
            or item["role"] != (
                "threshold_calibration_answerable" if item["answerable"] is True
                else "threshold_calibration_unanswerable"
            )
        ):
            raise ValueError("training query fields, family, or calibration role mismatch")
        values = {name: item[name] for name in _QUERY_FIELDS}
        if not isinstance(values["as_of"], str):
            raise ValueError("training query as_of must be an ISO date string")
        values["as_of"] = date.fromisoformat(values["as_of"])
        if not isinstance(values["relevant_documents"], list) or any(
            not isinstance(identity, list) for identity in values["relevant_documents"]
        ):
            raise ValueError("training golds must be JSON document/version arrays")
        if any(
            values[name] is not None and not isinstance(values[name], list)
            for name in ("sources", "versions")
        ):
            raise ValueError("training source/version filters must be JSON arrays or null")
        queries.append(DevelopmentQuery(**values))
    evaluation_set = DevelopmentQuerySet(
        record["query_set_id"], record["corpus_sha256"], tuple(queries), record["seed"],
    )
    answerable_count = sum(query.answerable for query in queries)
    if not answerable_count or answerable_count == len(queries):
        raise ValueError("training calibration requires answerable and unanswerable denominators")
    if {item["family"] for item in record["queries"] if item["answerable"]} != set(
        partition["answerable_families"],
    ):
        raise ValueError("training answerable family membership mismatch")

    corpus_record = json.loads(Path(documents_path).read_text(encoding="utf-8"))
    if not isinstance(corpus_record, dict) or corpus_record.get("corpus_id") != _TRAINING_CORPUS_ID:
        raise ValueError("expected the public-tool-schema training reference corpus role")
    documents = load_documents(documents_path)
    if BM25Index(documents).registration()["corpus_sha256"] != evaluation_set.corpus_sha256:
        raise ValueError("training query/corpus identity mismatch")
    for query in queries:
        eligible = filter_documents(
            documents, context=query.context, as_of=query.as_of,
            sources=query.sources, versions=query.versions,
        )
        if not set(query.relevant_documents) <= {(doc.doc_id, doc.version) for doc in eligible}:
            raise ValueError(f"training golds are absent or ineligible for {query.query_id}")
    registration = {
        "query_set_id": evaluation_set.query_set_id, "split": "training",
        "content_kind": record["content_kind"], "corpus_id": _TRAINING_CORPUS_ID,
        "corpus_role": partition["corpus_role"], "query_role": partition["query_role"],
        "corpus_sha256": evaluation_set.corpus_sha256, "query_set_sha256": fingerprint(record),
        "public_schema_sha256": source["public_schema_sha256"], "seed": evaluation_set.seed,
        "query_ids": [query.query_id for query in queries],
        "scenario_membership": [
            {name: item[name] for name in ("query_id", "scenario_id", "family", "role")}
            for item in record["queries"]
        ],
        "answerable_query_count": answerable_count,
        "unanswerable_query_count": len(queries) - answerable_count,
    }
    return _TrainingInputs(documents, evaluation_set, json.dumps(registration, sort_keys=True))


def _plan(inputs: _TrainingInputs, threshold: str, embedding: dict) -> dict:
    if threshold not in ("min_query_score", "minimum_dense_score"):
        raise ValueError("threshold must be min_query_score or minimum_dense_score")
    base_config = dict(_BASE_CONFIG)
    if threshold == "minimum_dense_score":
        base_config["min_query_score"] = 0.032
    index = BM25Index(
        inputs.documents, top_k=base_config["top_k"], max_tokens=base_config["max_tokens"],
        max_chars=base_config["max_chars"],
    )
    return {
        "schema_version": 1, "artifact_kind": "frozen_training_retrieval_calibration",
        "training_set": inputs.registration(), "embedding": embedding,
        "lexical_index": index.registration(),
        "protocol": {
            "protocol_id": (
                "retrieval-training-calibration-001" if threshold == "min_query_score"
                else "retrieval-dense-confidence-001"
            ),
            "threshold": threshold, "seed": inputs.evaluation_set.seed,
            "candidates": [index / 1000 for index in range(
                34 if threshold == "min_query_score" else 1001,
            )],
            "base_config": base_config, "cutoffs": [1, 3, 5],
            "selection_order": [
                "require_answerable_support_at_5_1.0", "require_answerable_recall_at_5_1.0",
                "maximize_unanswerable_abstention_count", f"maximize_{threshold}",
            ],
            "no_qualifying_candidate": "selection_failed",
            "incomplete_candidate_grid": "selection_failed",
            "query_encoding": "reuse_vectors_and_encoding_failures_within_this_run",
            "baseline": "evaluate_base_config_before_all_candidates",
        },
    }


def _write_once(path: Path, record: dict) -> None:
    """Use the existing registration/cache exclusive-publication contract."""
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.",
    ) as stream:
        stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, path)


def freeze_calibration(
    documents_path: str | Path, queries_path: str | Path, output_path: str | Path, *,
    threshold: str = "minimum_dense_score", embedding_spec: EmbeddingSpec | None = None,
) -> dict:
    """Validate the training inputs and publish a plan without encoding or search.

    The CLI pins BGE_SPEC. Explicit synthetic_test_double specs support CPU
    harness tests through the same function and retriever contracts.
    """
    started = time.perf_counter()
    inputs = _load_training_inputs(documents_path, queries_path)
    spec = embedding_spec if embedding_spec is not None else BGE_SPEC
    if not isinstance(spec, EmbeddingSpec) or (
        spec != BGE_SPEC and spec.backend != "synthetic_test_double"
    ):
        raise ValueError("calibration requires pinned CPU BGE or an explicit synthetic_test_double")
    record = _plan(inputs, threshold, spec.registration())
    record["frozen_at_utc"] = datetime.now(UTC).isoformat()
    record["preparation_seconds"] = time.perf_counter() - started
    record["registration_sha256"] = fingerprint(record)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_once(path, record)
    return record


def _read_plan(path: str | Path, inputs: _TrainingInputs) -> dict:
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        not isinstance(record, dict)
        or set(record) != {
            "schema_version", "artifact_kind", "training_set", "embedding", "lexical_index",
            "protocol", "frozen_at_utc", "preparation_seconds", "registration_sha256",
        }
        or type(record["schema_version"]) is not int or record["schema_version"] != 1
        or fingerprint({name: value for name, value in record.items() if name != "registration_sha256"})
        != record["registration_sha256"]
        or not isinstance(record["protocol"], dict)
        or "threshold" not in record["protocol"]
        or not isinstance(record["embedding"], dict)
        or not isinstance(record["frozen_at_utc"], str)
        or type(record["preparation_seconds"]) not in (int, float)
        or not math.isfinite(record["preparation_seconds"]) or record["preparation_seconds"] < 0
    ):
        raise ValueError("expected a frozen training calibration registration")
    frozen_at = datetime.fromisoformat(record["frozen_at_utc"])
    if frozen_at.tzinfo is None:
        raise ValueError("frozen calibration timestamp requires a timezone")
    expected = _plan(inputs, record["protocol"]["threshold"], record["embedding"])
    expected["frozen_at_utc"] = record["frozen_at_utc"]
    expected["preparation_seconds"] = record["preparation_seconds"]
    expected["registration_sha256"] = fingerprint(expected)
    if record != expected:
        raise ValueError("frozen training inputs, protocol, or registration identity mismatch")
    return record


class _RecordingEncoder:
    """Cache only encoder inputs/results, never calibration roles or labels."""

    def __init__(self, encoder: EmbeddingEncoder):
        self.encoder = encoder
        self.queries = {}
        self.errors = {}
        self.costs = {
            "document_encoding_calls": 0, "document_encoding_inputs": 0,
            "failed_document_encoding_calls": 0, "query_encoding_calls": 0,
            "failed_query_encoding_calls": 0, "cached_query_vector_lookups": 0,
            "cached_query_error_lookups": 0, "encoding_seconds": 0.0,
        }

    @property
    def spec(self) -> EmbeddingSpec:
        return self.encoder.spec

    def encode_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        self.costs["document_encoding_calls"] += 1
        self.costs["document_encoding_inputs"] += len(texts)
        started = time.perf_counter()
        try:
            return self.encoder.encode_documents(texts)
        except (OSError, RuntimeError, ValueError):
            self.costs["failed_document_encoding_calls"] += 1
            raise
        finally:
            self.costs["encoding_seconds"] += time.perf_counter() - started

    def encode_query(self, query: str) -> Sequence[float]:
        if query in self.errors:
            self.costs["cached_query_error_lookups"] += 1
            raise RuntimeError(f"cached encoding failure: {self.errors[query]}")
        if query in self.queries:
            self.costs["cached_query_vector_lookups"] += 1
            return self.queries[query]
        self.costs["query_encoding_calls"] += 1
        started = time.perf_counter()
        try:
            vector = self.encoder.encode_query(query)
            self.queries[query] = tuple(vector) if isinstance(vector, Sequence) else vector
            return self.queries[query]
        except (OSError, RuntimeError, ValueError) as error:
            self.costs["failed_query_encoding_calls"] += 1
            self.errors[query] = f"{type(error).__name__}: {error}"
            raise
        finally:
            self.costs["encoding_seconds"] += time.perf_counter() - started


def _evaluate_training(retriever: DocumentRetriever, inputs: _TrainingInputs) -> dict:
    report = evaluate_retrieval(retriever, inputs.evaluation_set, ks=(1, 3, 5))
    del report["development_set"]
    report["training_set"] = inputs.registration()
    report["measurement_kind"] = (
        "harness_only_synthetic_document_retrieval"
        if retriever.encoder.spec.backend == "synthetic_test_double"
        else "training_only_cpu_bge_document_retrieval"
    )
    return report


def run_calibration(
    documents_path: str | Path, queries_path: str | Path, registration_path: str | Path, *,
    cache_path: str | Path, output_dir: str | Path, encoder: EmbeddingEncoder | None = None,
) -> dict:
    """Run a previously frozen plan and publish all outcomes in a fresh directory.

    Invalid inputs are rejected before admission/model setup. Admitted setup
    failures and query errors have receipts; an incomplete grid cannot select.
    No selected configuration is written when no candidate preserves coverage.
    """
    started = time.perf_counter()
    inputs = _load_training_inputs(documents_path, queries_path)
    frozen = _read_plan(registration_path, inputs)
    validated = time.perf_counter()
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=False)
    recorder = _RecordingEncoder(encoder if encoder is not None else BGEEncoder())
    protocol = frozen["protocol"]
    report = {
        "schema_version": 1, "measurement_kind": "training_only_retrieval_threshold_calibration",
        "registration": frozen, "baseline": None, "candidates": [],
        "selection": {"status": "selection_failed", "selected_value": None},
    }
    setup_started = time.perf_counter()
    setup_seconds = 0.0
    candidate_setup_seconds = 0.0
    try:
        if recorder.spec.registration() != frozen["embedding"]:
            raise ValueError("frozen calibration encoder identity mismatch")
        retriever = create_retriever(
            inputs.documents, cache_path=cache_path, encoder=recorder, **protocol["base_config"],
        )
        setup_seconds = time.perf_counter() - setup_started
        report["measurement_kind"] = (
            "harness_only_synthetic_training_threshold_calibration"
            if recorder.spec.backend == "synthetic_test_double"
            else "training_only_cpu_bge_threshold_calibration"
        )
        report["baseline"] = _evaluate_training(retriever, inputs)
        for value in protocol["candidates"]:
            candidate_started = time.perf_counter()
            candidate = replace(retriever, **{protocol["threshold"]: value})
            candidate_setup_seconds += time.perf_counter() - candidate_started
            evaluation = _evaluate_training(candidate, inputs)
            positives = evaluation["answerable"]
            report["candidates"].append({
                "value": value,
                "qualifies": (
                    positives["support_at_k"]["5"] == 1.0
                    and positives["recall_at_k"]["5"] == 1.0
                ),
                "evaluation": evaluation,
            })
    except (OSError, RuntimeError, ValueError) as error:
        if not setup_seconds:
            setup_seconds = time.perf_counter() - setup_started
        report["infrastructure_error"] = {"error_type": type(error).__name__, "error": str(error)}

    selection_started = time.perf_counter()
    qualifying = [candidate for candidate in report["candidates"] if candidate["qualifies"]]
    complete = len(report["candidates"]) == len(protocol["candidates"])
    report["selection"]["qualifying_candidate_count"] = len(qualifying)
    selected = None
    if complete and qualifying and "infrastructure_error" not in report:
        selected = max(qualifying, key=lambda candidate: (
            candidate["evaluation"]["unanswerable"]["abstention_count"], candidate["value"],
        ))
        config = dict(protocol["base_config"])
        config[protocol["threshold"]] = selected["value"]
        report["selection"].update({
            "status": "selected", "selected_value": selected["value"], "retrieval_config": config,
        })
    else:
        report["selection"]["reason"] = (
            "no_candidate_preserves_answerable_coverage" if complete
            else "incomplete_candidate_grid"
        )
    selection_seconds = time.perf_counter() - selection_started

    evaluations = ([report["baseline"]] if report["baseline"] is not None else []) + [
        candidate["evaluation"] for candidate in report["candidates"]
    ]
    report["costs"] = {
        name: sum(evaluation["totals"][name] for evaluation in evaluations)
        for name in (
            "query_count", "successful_retrievals", "retrieval_errors", "returned_document_count",
            "context_token_count", "context_character_count",
        )
    }
    report["costs"].update({
        "candidate_count": len(protocol["candidates"]),
        "measured_candidates": len(report["candidates"]),
        "unattempted_candidates": len(protocol["candidates"]) - len(report["candidates"]),
        "baseline_evaluations": int(report["baseline"] is not None),
        "embedding": dict(recorder.costs),
        "llm_calls": 0, "gpu_calls": 0, "appworld_executions": 0, "generation_seconds": 0.0,
        "frozen_input_preparation_seconds": frozen["preparation_seconds"],
    })
    report["run_outcome"] = (
        "infrastructure_error" if "infrastructure_error" in report else (
            "completed_with_retrieval_errors" if report["costs"]["retrieval_errors"] else "completed"
        )
    )
    report["timings_seconds"] = {
        name: math.fsum(evaluation["timings_seconds"][name] for evaluation in evaluations)
        for name in ("validation", "retrieval_total", "scoring_and_reporting", "evaluation_total")
    }
    report["timings_seconds"].update({
        "input_loading_and_validation": validated - started, "index_setup": setup_seconds,
        "candidate_setup": candidate_setup_seconds, "selection": selection_seconds,
    })
    report["timings_seconds"]["run_before_report_publication"] = time.perf_counter() - started
    _write_once(directory / "report.json", report)
    if selected is not None:
        _write_once(directory / "selected-config.json", {
            "schema_version": 1, "artifact_kind": "training_selected_retrieval_configuration",
            "frozen_at_utc": datetime.now(UTC).isoformat(),
            "registration_sha256": frozen["registration_sha256"],
            "measurement_kind": report["measurement_kind"],
            "training_set": inputs.registration(), "selection": dict(report["selection"]),
            "retrieval_config": report["selection"]["retrieval_config"],
            "retriever": selected["evaluation"]["retriever"],
            "answerable": selected["evaluation"]["answerable"],
            "unanswerable": selected["evaluation"]["unanswerable"],
            "run_outcome": report["run_outcome"],
        })
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freezing = commands.add_parser("freeze", help="Freeze training inputs and a fixed candidate protocol")
    freezing.add_argument("--documents", required=True)
    freezing.add_argument("--queries", required=True)
    freezing.add_argument("--output", required=True)
    freezing.add_argument(
        "--threshold", choices=("min_query_score", "minimum_dense_score"),
        default="minimum_dense_score",
    )
    running = commands.add_parser("run", help="Measure a frozen training plan in a fresh output directory")
    running.add_argument("--documents", required=True)
    running.add_argument("--queries", required=True)
    running.add_argument("--registration", required=True)
    running.add_argument("--cache", required=True)
    running.add_argument("--output-dir", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "freeze":
            report = freeze_calibration(
                args.documents, args.queries, args.output, threshold=args.threshold,
            )
        else:
            report = run_calibration(
                args.documents, args.queries, args.registration,
                cache_path=args.cache, output_dir=args.output_dir,
            )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
    if args.command == "run":
        return int(report["selection"]["status"] != "selected" or report["run_outcome"] != "completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
