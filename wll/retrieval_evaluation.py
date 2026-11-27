"""Development-only evaluation of curated synthetic document retrieval.

Gold references stay on this side of the boundary. Retriever calls receive
only query text, observable applicability context, dates, and source/version
filters. These measurements concern reference retrieval on a development set.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from statistics import median
from types import MappingProxyType
from typing import Protocol

from .document_retrieval import BM25Index, Document, RetrievalResult
from .protocol import fingerprint
from .vector_retrieval import (
    EmbeddingDependencyError,
    create_retriever,
    filter_documents,
    load_documents,
)


@dataclass(frozen=True)
class DevelopmentQuery:
    query_id: str
    scenario_id: str
    query: str
    context: Mapping[str, str]
    as_of: date
    answerable: bool
    relevant_documents: tuple[tuple[str, str], ...]
    sources: tuple[str, ...] | None = None
    versions: tuple[str, ...] | None = None

    def __post_init__(self):
        for name in ("query_id", "scenario_id", "query"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        filter_documents(
            (), context=self.context, as_of=self.as_of, sources=self.sources, versions=self.versions,
        )
        relevant = tuple(tuple(identity) for identity in self.relevant_documents)
        if any(
            len(identity) != 2 or any(
                not isinstance(value, str) or not value.strip() for value in identity
            )
            for identity in relevant
        ) or len(set(relevant)) != len(relevant):
            raise ValueError("relevant_documents must contain unique document/version pairs")
        if type(self.answerable) is not bool or self.answerable != bool(relevant):
            raise ValueError("answerable queries require golds and unanswerable queries require none")
        object.__setattr__(self, "context", MappingProxyType(dict(sorted(self.context.items()))))
        object.__setattr__(self, "relevant_documents", tuple(sorted(relevant)))
        for name in ("sources", "versions"):
            values = getattr(self, name)
            if values is not None:
                object.__setattr__(self, name, tuple(sorted(set(values))))

    def search_inputs(self) -> dict:
        """Construct the complete allowlist of retriever-visible input fields."""
        return {
            "query": self.query,
            "context": dict(self.context),
            "as_of": self.as_of,
            "sources": self.sources,
            "versions": self.versions,
        }

    def evaluation_record(self) -> dict:
        """Gold-bearing record used only for development-set identity."""
        return {
            "query_id": self.query_id,
            "scenario_id": self.scenario_id,
            "query": self.query,
            "context": dict(self.context),
            "as_of": self.as_of.isoformat(),
            "answerable": self.answerable,
            "relevant_documents": [list(identity) for identity in self.relevant_documents],
            "sources": list(self.sources) if self.sources is not None else None,
            "versions": list(self.versions) if self.versions is not None else None,
        }


@dataclass(frozen=True)
class DevelopmentQuerySet:
    """Frozen membership and corpus identity for synthetic development queries."""

    query_set_id: str
    corpus_sha256: str
    queries: tuple[DevelopmentQuery, ...]
    seed: int = 0

    def __post_init__(self):
        if not isinstance(self.query_set_id, str) or not self.query_set_id.strip():
            raise ValueError("query_set_id must be a nonempty string")
        if not isinstance(self.corpus_sha256, str) or not re.fullmatch(
            r"[0-9a-f]{64}", self.corpus_sha256,
        ):
            raise ValueError("development queries must be bound to a corpus SHA-256")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("development seed must be a nonnegative integer")
        queries = tuple(self.queries)
        if any(not isinstance(query, DevelopmentQuery) for query in queries):
            raise ValueError("development query sets require DevelopmentQuery instances")
        if len({query.query_id for query in queries}) != len(queries):
            raise ValueError("duplicate development query_id")
        object.__setattr__(self, "queries", queries)

    def registration(self) -> dict:
        record = {
            "schema_version": 1,
            "query_set_id": self.query_set_id,
            "split": "development",
            "content_kind": "synthetic_development_queries",
            "corpus_sha256": self.corpus_sha256,
            "seed": self.seed,
            "queries": [query.evaluation_record() for query in self.queries],
        }
        return {
            "query_set_id": self.query_set_id,
            "split": "development",
            "content_kind": "synthetic_development_queries",
            "corpus_sha256": self.corpus_sha256,
            "seed": self.seed,
            "query_set_sha256": fingerprint(record),
            "query_ids": [query.query_id for query in self.queries],
            "scenario_membership": [
                {"query_id": query.query_id, "scenario_id": query.scenario_id}
                for query in self.queries
            ],
        }


def load_development_queries(path: str | Path) -> DevelopmentQuerySet:
    """Load only the explicit synthetic development schema."""
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        not isinstance(record, dict)
        or set(record) != {
            "schema_version", "query_set_id", "split", "content_kind",
            "corpus_sha256", "seed", "queries",
        }
        or type(record["schema_version"]) is not int or record["schema_version"] != 1
        or record["split"] != "development"
        or record["content_kind"] != "synthetic_development_queries"
        or not isinstance(record["queries"], list)
    ):
        raise ValueError("expected a version-1 synthetic development query set")
    fields = {
        "query_id", "scenario_id", "query", "context", "as_of",
        "answerable", "relevant_documents", "sources", "versions",
    }
    queries = []
    for item in record["queries"]:
        if not isinstance(item, dict) or set(item) != fields:
            raise ValueError("development query record fields mismatch")
        values = dict(item)
        if not isinstance(values["as_of"], str):
            raise ValueError("development query as_of must be an ISO date string")
        values["as_of"] = date.fromisoformat(values["as_of"])
        if not isinstance(values["relevant_documents"], list) or any(
            not isinstance(identity, list) for identity in values["relevant_documents"]
        ):
            raise ValueError("development golds must be JSON document/version arrays")
        queries.append(DevelopmentQuery(**values))
    return DevelopmentQuerySet(
        record["query_set_id"], record["corpus_sha256"], tuple(queries), record["seed"],
    )


class DevelopmentRetriever(Protocol):
    @property
    def documents(self) -> tuple[Document, ...]: ...

    def registration(self) -> dict: ...

    def search(
        self, query: str, *, context: Mapping[str, str], as_of: date,
        sources: Collection[str] | None = None, versions: Collection[str] | None = None,
    ) -> RetrievalResult: ...


def _rate(total: float, denominator: int) -> float | None:
    return total / denominator if denominator else None


def _checked_cutoffs(ks: Sequence[int]) -> tuple[int, ...]:
    cutoffs = tuple(ks)
    if not cutoffs or any(type(k) is not int or k <= 0 for k in cutoffs):
        raise ValueError("ks must contain positive integer cutoffs")
    return tuple(sorted(set(cutoffs)))


def _validate_development_set(
    documents: Sequence[Document], query_set: DevelopmentQuerySet,
) -> dict[str, dict[tuple[str, str], Document]]:
    """Validate gold eligibility on the evaluation side before model setup."""
    if not isinstance(query_set, DevelopmentQuerySet):
        raise ValueError("evaluation requires a frozen DevelopmentQuerySet")
    corpus = BM25Index(tuple(documents))
    if corpus.registration()["corpus_sha256"] != query_set.corpus_sha256:
        raise ValueError("development query/corpus identity mismatch")
    eligible_by_query = {}
    for query in query_set.queries:
        eligible = filter_documents(
            corpus.documents, context=query.context, as_of=query.as_of,
            sources=query.sources, versions=query.versions,
        )
        identities = {(document.doc_id, document.version) for document in eligible}
        if not set(query.relevant_documents) <= identities:
            raise ValueError(f"development golds are absent or ineligible for {query.query_id}")
        eligible_by_query[query.query_id] = {
            (document.doc_id, document.version): document for document in eligible
        }
    return eligible_by_query


def evaluate_retrieval(
    retriever: DevelopmentRetriever, query_set: DevelopmentQuerySet, *,
    ks: Sequence[int] = (1, 3, 5), clock: Callable[[], float] = time.perf_counter,
) -> dict:
    """Measure retained citations, counting failed retrievals in coverage and cost."""
    started = clock()
    cutoffs = _checked_cutoffs(ks)
    eligible_by_query = _validate_development_set(retriever.documents, query_set)
    validated = clock()
    rows = []
    for query in query_set.queries:
        row = {
            "query_id": query.query_id,
            "scenario_id": query.scenario_id,
            "answerable": query.answerable,
            "relevant_document_count": len(query.relevant_documents),
            "status": "ok",
            "abstained": None,
            "retrieved_documents": [],
            "token_count": 0,
            "character_count": 0,
            "reciprocal_rank": 0.0,
            "recall_at_k": {str(k): 0.0 for k in cutoffs},
            "mrr_at_k": {str(k): 0.0 for k in cutoffs},
            "support_at_k": {str(k): 0 for k in cutoffs},
            "full_support_at_k": {str(k): 0 for k in cutoffs},
        }
        search_started = clock()
        try:
            result = retriever.search(**query.search_inputs())
            search_finished = clock()
            if not isinstance(result, RetrievalResult):
                raise ValueError("retrievers must return RetrievalResult")
            identities = [(hit.doc_id, hit.version) for hit in result.hits]
            if len(set(identities)) != len(identities):
                raise ValueError("retrieval returned duplicate document versions")
            for hit in result.hits:
                document = eligible_by_query[query.query_id].get((hit.doc_id, hit.version))
                if document is None or (hit.source, hit.quote) != (document.source, document.text):
                    raise ValueError("retrieval returned an ineligible or invalid citation")
            row["abstained"] = not result.hits
            row["retrieved_documents"] = [list(identity) for identity in identities]
            row["token_count"] = result.token_count
            row["character_count"] = result.character_count
            if query.answerable:
                relevant = set(query.relevant_documents)
                first_rank = next(
                    (rank for rank, identity in enumerate(identities, 1) if identity in relevant),
                    None,
                )
                row["reciprocal_rank"] = 1.0 / first_rank if first_rank else 0.0
                for k in cutoffs:
                    ranked = identities[:k]
                    found = relevant.intersection(ranked)
                    first_rank = next(
                        (rank for rank, identity in enumerate(ranked, 1) if identity in relevant),
                        None,
                    )
                    row["recall_at_k"][str(k)] = len(found) / len(relevant)
                    row["mrr_at_k"][str(k)] = 1.0 / first_rank if first_rank else 0.0
                    row["support_at_k"][str(k)] = int(bool(found))
                    row["full_support_at_k"][str(k)] = int(found == relevant)
        except (OSError, RuntimeError, ValueError) as error:
            search_finished = clock()
            row["status"] = "retrieval_error"
            row["error_type"] = type(error).__name__
            row["error"] = str(error)
        row["retrieval_seconds"] = search_finished - search_started
        rows.append(row)
    positives = [row for row in rows if row["answerable"]]
    negatives = [row for row in rows if not row["answerable"]]
    positive_abstentions = sum(row["abstained"] is True for row in positives)
    negative_abstentions = sum(row["abstained"] is True for row in negatives)
    unsupported_returns = sum(row["abstained"] is False for row in negatives)
    durations = sorted(row["retrieval_seconds"] for row in rows)
    retrieval_seconds = math.fsum(durations)
    report = {
        "schema_version": 1,
        "measurement_kind": "development_only_synthetic_document_retrieval",
        "development_set": query_set.registration(),
        "retriever": retriever.registration(),
        "cutoffs": list(cutoffs),
        "totals": {
            "query_count": len(rows),
            "successful_retrievals": sum(row["status"] == "ok" for row in rows),
            "retrieval_errors": sum(row["status"] == "retrieval_error" for row in rows),
            "returned_document_count": sum(len(row["retrieved_documents"]) for row in rows),
            "context_token_count": sum(row["token_count"] for row in rows),
            "context_character_count": sum(row["character_count"] for row in rows),
        },
        "answerable": {
            "query_count": len(positives),
            "mrr": _rate(math.fsum(row["reciprocal_rank"] for row in positives), len(positives)),
            "recall_at_k": {
                str(k): _rate(math.fsum(row["recall_at_k"][str(k)] for row in positives), len(positives))
                for k in cutoffs
            },
            "mrr_at_k": {
                str(k): _rate(math.fsum(row["mrr_at_k"][str(k)] for row in positives), len(positives))
                for k in cutoffs
            },
            "support_count_at_k": {
                str(k): sum(row["support_at_k"][str(k)] for row in positives) for k in cutoffs
            },
            "support_at_k": {
                str(k): _rate(sum(row["support_at_k"][str(k)] for row in positives), len(positives))
                for k in cutoffs
            },
            "full_support_at_k": {
                str(k): _rate(sum(row["full_support_at_k"][str(k)] for row in positives), len(positives))
                for k in cutoffs
            },
            "abstention_count": positive_abstentions,
            "abstention_rate": _rate(positive_abstentions, len(positives)),
            "retrieval_errors": sum(row["status"] == "retrieval_error" for row in positives),
        },
        "unanswerable": {
            "query_count": len(negatives),
            "abstention_count": negative_abstentions,
            "abstention_rate": _rate(negative_abstentions, len(negatives)),
            "unsupported_return_count": unsupported_returns,
            "unsupported_return_rate": _rate(unsupported_returns, len(negatives)),
            "retrieval_errors": sum(row["status"] == "retrieval_error" for row in negatives),
        },
        "timings_seconds": {
            "validation": validated - started,
            "retrieval_total": retrieval_seconds,
            "mean_query": _rate(retrieval_seconds, len(rows)),
            "p50_query": median(durations) if durations else None,
            "p95_query": durations[math.ceil(0.95 * len(durations)) - 1] if durations else None,
            "max_query": max(durations) if durations else None,
        },
        "queries": rows,
    }
    finished = clock()
    report["timings_seconds"]["scoring_and_reporting"] = finished - validated - retrieval_seconds
    report["timings_seconds"]["evaluation_total"] = finished - started
    return report


def run_development_evaluation(
    documents_path: str | Path, queries_path: str | Path, *, algorithm: str = "bm25",
    cache_path: str | Path | None = None, ks: Sequence[int] = (1, 3, 5), top_k: int = 5,
    max_tokens: int = 2048, max_chars: int = 8000, min_similarity: float = 0.0,
    rrf_constant: int = 60, min_query_score: float | None = None,
    minimum_dense_score: float | None = None,
) -> dict:
    """CLI-callable evaluation with corpus/model/cache setup cost recorded."""
    started = time.perf_counter()
    documents = load_documents(documents_path)
    query_set = load_development_queries(queries_path)
    loaded = time.perf_counter()
    ks = _checked_cutoffs(ks)
    _validate_development_set(documents, query_set)
    retriever = create_retriever(
        documents, algorithm=algorithm, cache_path=cache_path, top_k=top_k,
        max_tokens=max_tokens, max_chars=max_chars, min_similarity=min_similarity,
        rrf_constant=rrf_constant, min_query_score=min_query_score,
        minimum_dense_score=minimum_dense_score,
    )
    initialized = time.perf_counter()
    report = evaluate_retrieval(retriever, query_set, ks=ks)
    report["timings_seconds"]["input_loading"] = loaded - started
    report["timings_seconds"]["index_setup"] = initialized - loaded
    report["timings_seconds"]["run_total"] = time.perf_counter() - started
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--algorithm", choices=("bm25", "dense", "hybrid"), default="bm25")
    parser.add_argument("--cache")
    parser.add_argument("--k", type=int, action="append", dest="ks")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--max-chars", type=int, default=8000)
    parser.add_argument("--min-similarity", type=float, default=0.0)
    parser.add_argument("--rrf-constant", type=int, default=60)
    parser.add_argument(
        "--min-query-score", type=float,
        help="Accept a hybrid query when its highest fused score meets this inclusive floor",
    )
    parser.add_argument(
        "--minimum-dense-score", type=float,
        help="Accept a hybrid query when its highest eligible cosine meets this inclusive floor",
    )
    args = parser.parse_args(argv)
    try:
        report = run_development_evaluation(
            args.documents, args.queries, algorithm=args.algorithm, cache_path=args.cache,
            ks=args.ks if args.ks is not None else (1, 3, 5), top_k=args.top_k,
            max_tokens=args.max_tokens, max_chars=args.max_chars,
            min_similarity=args.min_similarity, rrf_constant=args.rrf_constant,
            min_query_score=args.min_query_score, minimum_dense_score=args.minimum_dense_score,
        )
    except (ValueError, OSError, EmbeddingDependencyError) as error:
        parser.error(str(error))
    print(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
