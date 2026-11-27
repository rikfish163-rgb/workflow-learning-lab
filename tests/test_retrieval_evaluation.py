import json
from dataclasses import FrozenInstanceError, replace
from datetime import date
from pathlib import Path

import pytest

from wll.document_retrieval import BM25Index, Document, RetrievalHit, RetrievalResult
from wll.protocol import fingerprint
from wll.retrieval_evaluation import (
    DevelopmentQuery,
    DevelopmentQuerySet,
    evaluate_retrieval,
    load_development_queries,
    main,
    run_development_evaluation,
)
from wll.vector_retrieval import EmbeddingSpec, build_vector_cache, load_documents

AS_OF = date(2026, 11, 22)
CONTEXT = {"product": "ticketdesk", "api_version": "v1"}
ROOT = Path(__file__).resolve().parents[1]


def reference(doc_id):
    return Document(
        doc_id=doc_id, source=f"synthetic://reference/{doc_id}", version="1.0",
        text=f"Independent reference {doc_id}.", content_kind="synthetic_product_documentation",
        applies_when=CONTEXT, valid_from=date(2026, 1, 1), expires_at=date(2027, 1, 1),
    )


DOCUMENTS = tuple(reference(doc_id) for doc_id in ("a", "b", "c"))
CORPUS_SHA256 = BM25Index(DOCUMENTS).registration()["corpus_sha256"]


def query(query_id, relevant=(), **changes):
    fields = {
        "query_id": query_id,
        "scenario_id": "synthetic-reference-scenario",
        "query": f"Development reference query {query_id}",
        "context": dict(CONTEXT),
        "as_of": AS_OF,
        "answerable": bool(relevant),
        "relevant_documents": tuple((doc_id, "1.0") for doc_id in relevant),
    }
    fields.update(changes)
    return DevelopmentQuery(**fields)


def retrieval(doc_ids):
    documents = {document.doc_id: document for document in DOCUMENTS}
    hits = tuple(
        RetrievalHit(doc_id, documents[doc_id].source, "1.0", documents[doc_id].text, 1.0)
        for doc_id in doc_ids
    )
    context = "\n\n".join(
        json.dumps(
            {"doc_id": hit.doc_id, "source": hit.source, "version": hit.version}, sort_keys=True,
        ) + "\n" + hit.quote
        for hit in hits
    )
    return RetrievalResult(
        hits, context, len(context.encode("utf-8")), len(context), "utf8_bytes_v1", CORPUS_SHA256,
    )


class ScriptedRetriever:
    """Harness-only ranking fixture whose inputs reveal any gold leakage."""

    documents = DOCUMENTS

    def __init__(self, responses):
        self.responses = responses
        self.inputs = []

    def registration(self):
        return {"algorithm": "synthetic_test_double", "corpus_sha256": CORPUS_SHA256}

    def search(self, **inputs):
        self.inputs.append(inputs)
        response = self.responses[inputs["query"]]
        if isinstance(response, Exception):
            raise response
        return response


class StepClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        self.now += 0.25
        return self.now


def test_recall_mrr_support_and_abstention_have_separate_denominators():
    queries = (
        query("multi", ("a", "b")), query("single", ("b",)), query("positive-empty", ("a", "b")),
        query("negative-empty"), query("negative-returned"),
    )
    retriever = ScriptedRetriever({
        queries[0].query: retrieval(("c", "a")),
        queries[1].query: retrieval(("b",)),
        queries[2].query: retrieval(()),
        queries[3].query: retrieval(()),
        queries[4].query: retrieval(("c",)),
    })
    report = evaluate_retrieval(
        retriever, DevelopmentQuerySet("synthetic-dev-fixture", CORPUS_SHA256, queries),
        ks=(1, 2, 3), clock=StepClock(),
    )
    positives = report["answerable"]
    negatives = report["unanswerable"]
    assert positives["query_count"] == 3
    assert negatives["query_count"] == 2
    assert positives["recall_at_k"] == pytest.approx({"1": 1 / 3, "2": 1 / 2, "3": 1 / 2})
    assert positives["mrr_at_k"] == pytest.approx({"1": 1 / 3, "2": 1 / 2, "3": 1 / 2})
    assert positives["support_count_at_k"] == {"1": 1, "2": 2, "3": 2}
    assert positives["support_at_k"]["2"] == pytest.approx(2 / 3)
    assert positives["full_support_at_k"]["2"] == pytest.approx(1 / 3)
    assert positives["abstention_count"] == 1
    assert positives["abstention_rate"] == pytest.approx(1 / 3)
    assert negatives["abstention_count"] == negatives["unsupported_return_count"] == 1
    assert negatives["abstention_rate"] == negatives["unsupported_return_rate"] == 0.5
    assert report["totals"]["returned_document_count"] == 4
    assert report["totals"]["retrieval_errors"] == 0
    assert report["timings_seconds"]["retrieval_total"] == 1.25
    assert report["timings_seconds"]["p95_query"] == 0.25
    assert report["retriever"]["algorithm"] == "synthetic_test_double"


def test_full_support_and_mrr_are_computed_at_the_requested_cutoff():
    case = query("multi", ("a", "b"))
    retriever = ScriptedRetriever({case.query: retrieval(("a", "b"))})
    report = evaluate_retrieval(
        retriever, DevelopmentQuerySet("synthetic-dev-fixture", CORPUS_SHA256, (case,)), ks=(2, 1, 2),
    )
    assert report["cutoffs"] == [1, 2]
    assert report["answerable"]["recall_at_k"] == {"1": 0.5, "2": 1.0}
    assert report["answerable"]["mrr_at_k"] == {"1": 1.0, "2": 1.0}
    assert report["answerable"]["full_support_at_k"] == {"1": 0.0, "2": 1.0}
    assert report["unanswerable"]["query_count"] == 0
    assert report["unanswerable"]["abstention_rate"] is None


def test_overall_mrr_uses_retained_ranking_even_beyond_metric_cutoffs():
    case = query("late-gold", ("a",))
    report = evaluate_retrieval(
        ScriptedRetriever({case.query: retrieval(("c", "b", "a"))}),
        DevelopmentQuerySet("synthetic-dev-fixture", CORPUS_SHA256, (case,)), ks=(1, 2),
    )
    assert report["answerable"]["mrr"] == pytest.approx(1 / 3)
    assert report["answerable"]["mrr_at_k"] == {"1": 0.0, "2": 0.0}


def test_retrieval_errors_remain_in_denominators_and_get_no_abstention_credit():
    cases = (
        query("positive-ok", ("a",)), query("positive-error", ("a",)),
        query("negative-ok"), query("negative-error"),
    )
    retriever = ScriptedRetriever({
        cases[0].query: retrieval(("a",)),
        cases[1].query: OSError("synthetic transport failure"),
        cases[2].query: retrieval(()),
        cases[3].query: RuntimeError("synthetic encoder failure"),
    })
    report = evaluate_retrieval(
        retriever, DevelopmentQuerySet("synthetic-dev-fixture", CORPUS_SHA256, cases),
        ks=(1,), clock=StepClock(),
    )
    assert report["totals"]["query_count"] == 4
    assert report["totals"]["successful_retrievals"] == 2
    assert report["totals"]["retrieval_errors"] == 2
    assert report["answerable"]["query_count"] == report["unanswerable"]["query_count"] == 2
    assert report["answerable"]["recall_at_k"]["1"] == 0.5
    assert report["answerable"]["abstention_count"] == 0
    assert report["unanswerable"]["abstention_rate"] == 0.5
    assert report["unanswerable"]["unsupported_return_count"] == 0
    assert report["answerable"]["retrieval_errors"] == report["unanswerable"]["retrieval_errors"] == 1
    assert [report["queries"][index]["abstained"] for index in (1, 3)] == [None, None]
    assert report["timings_seconds"]["retrieval_total"] == 1.0


def test_evaluation_golds_and_identity_never_enter_retriever_inputs():
    case = query(
        "gold-only-id", ("a",), sources=("synthetic://reference/a",), versions=("1.0",),
    )
    retriever = ScriptedRetriever({case.query: retrieval(("a",))})
    query_set = DevelopmentQuerySet("synthetic-dev-fixture", CORPUS_SHA256, (case,))
    evaluate_retrieval(retriever, query_set)
    assert retriever.inputs == [{
        "query": case.query, "context": CONTEXT, "as_of": AS_OF,
        "sources": ("synthetic://reference/a",), "versions": ("1.0",),
    }]
    assert set(retriever.inputs[0]) == {"query", "context", "as_of", "sources", "versions"}
    retriever.inputs[0]["context"]["product"] = "changed"
    assert case.context["product"] == "ticketdesk"
    changed = replace(query_set, queries=(replace(case, relevant_documents=(("b", "1.0"),)),))
    assert changed.registration()["query_set_sha256"] != query_set.registration()["query_set_sha256"]
    assert retriever.registration() == {
        "algorithm": "synthetic_test_double", "corpus_sha256": CORPUS_SHA256,
    }
    with pytest.raises(FrozenInstanceError):
        case.answerable = False


@pytest.mark.parametrize("result", [
    replace(retrieval(("a",)), hits=(replace(retrieval(("a",)).hits[0], quote="Incorrect quote."),)),
    replace(retrieval(("a",)), hits=(replace(retrieval(("a",)).hits[0], source="synthetic://wrong"),)),
    retrieval(("a", "a")),
])
def test_invalid_citations_receive_error_counts_and_zero_positive_credit(result):
    case = query("citation", ("a",))
    report = evaluate_retrieval(
        ScriptedRetriever({case.query: result}),
        DevelopmentQuerySet("synthetic-dev-fixture", CORPUS_SHA256, (case,)), ks=(1,),
    )
    assert report["totals"]["retrieval_errors"] == 1
    assert report["answerable"]["support_at_k"]["1"] == 0.0
    assert report["answerable"]["abstention_count"] == 0


@pytest.mark.parametrize("changes", [
    {"relevant_documents": (("missing", "1.0"),)},
    {"as_of": date(2027, 1, 1)},
    {"sources": ()},
    {"versions": ("2.0",)},
    {"context": {"product": "another-product"}},
])
def test_absent_or_ineligible_golds_are_rejected_before_search(changes):
    case = replace(query("invalid", ("a",)), **changes)
    retriever = ScriptedRetriever({case.query: retrieval(("a",))})
    with pytest.raises(ValueError, match="absent or ineligible"):
        evaluate_retrieval(
            retriever, DevelopmentQuerySet("synthetic-dev-fixture", CORPUS_SHA256, (case,)),
        )
    assert retriever.inputs == []


def test_corpus_drift_is_rejected_before_search():
    case = query("corpus", ("a",))
    retriever = ScriptedRetriever({case.query: retrieval(("a",))})
    with pytest.raises(ValueError, match="corpus identity mismatch"):
        evaluate_retrieval(
            retriever, DevelopmentQuerySet("synthetic-dev-fixture", "0" * 64, (case,)),
        )
    assert retriever.inputs == []


def test_invalid_development_protocol_fails_before_optional_embedding_setup(tmp_path, monkeypatch):
    record = json.loads((ROOT / "data/ticket-retrieval-dev-queries.json").read_text(encoding="utf-8"))
    record["queries"][0]["relevant_documents"] = [["absent-reference", "1.0"]]
    path = tmp_path / "invalid-development.json"
    path.write_text(json.dumps(record), encoding="utf-8")

    def unexpected_setup(*args, **kwargs):
        pytest.fail("invalid development protocol reached embedding setup")

    monkeypatch.setattr("wll.retrieval_evaluation.create_retriever", unexpected_setup)
    with pytest.raises(ValueError, match="absent or ineligible"):
        run_development_evaluation(
            ROOT / "data/ticket-retrieval-documents.json", path,
            algorithm="dense", cache_path=tmp_path / "vectors.json",
        )
    assert not (tmp_path / "vectors.json").exists()


def test_empty_development_set_keeps_empty_denominators_explicit():
    report = evaluate_retrieval(
        ScriptedRetriever({}), DevelopmentQuerySet("synthetic-empty-dev", CORPUS_SHA256, ()),
    )
    assert report["totals"]["query_count"] == 0
    assert report["answerable"]["recall_at_k"] == {"1": None, "3": None, "5": None}
    assert report["answerable"]["abstention_rate"] is None
    assert report["unanswerable"]["abstention_rate"] is None
    assert report["timings_seconds"]["mean_query"] is None


@pytest.mark.parametrize("ks", [(), (0,), (True,), (1.5,)])
def test_invalid_metric_cutoffs_are_rejected(ks):
    with pytest.raises(ValueError, match="positive integer"):
        evaluate_retrieval(
            ScriptedRetriever({}), DevelopmentQuerySet("synthetic-empty-dev", CORPUS_SHA256, ()),
            ks=ks,
        )


@pytest.mark.parametrize("changes", [
    {"answerable": False, "relevant_documents": (("a", "1.0"),)},
    {"answerable": True, "relevant_documents": ()},
    {"answerable": 1, "relevant_documents": (("a", "1.0"),)},
    {"relevant_documents": (("a", "1.0"), ("a", "1.0"))},
])
def test_gold_label_contract_is_validated(changes):
    with pytest.raises(ValueError):
        replace(query("invalid-label", ("a",)), **changes)


@pytest.mark.parametrize("split", ["train", "test", "held_out"])
def test_loader_requires_explicit_development_membership(tmp_path, split):
    record = json.loads((ROOT / "data/ticket-retrieval-dev-queries.json").read_text(encoding="utf-8"))
    record["split"] = split
    path = tmp_path / "queries.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="synthetic development"):
        load_development_queries(path)


def test_shipped_synthetic_corpus_and_development_protocol_are_consistent():
    documents = load_documents(ROOT / "data/ticket-retrieval-documents.json")
    query_set = load_development_queries(ROOT / "data/ticket-retrieval-dev-queries.json")
    assert len(documents) == 13
    assert query_set.seed == 0
    assert len(query_set.queries) == 22
    assert sum(case.answerable for case in query_set.queries) == 16
    assert sum(not case.answerable for case in query_set.queries) == 6
    assert query_set.corpus_sha256 == BM25Index(documents).registration()["corpus_sha256"]
    assert all(document.content_kind == "synthetic_product_documentation" for document in documents)
    report = run_development_evaluation(
        ROOT / "data/ticket-retrieval-documents.json", ROOT / "data/ticket-retrieval-dev-queries.json",
    )
    assert report["measurement_kind"] == "development_only_synthetic_document_retrieval"
    assert report["totals"]["query_count"] == 22
    assert report["totals"]["retrieval_errors"] == 0
    assert report["timings_seconds"]["index_setup"] >= 0
    assert report["timings_seconds"]["run_total"] >= report["timings_seconds"]["evaluation_total"]


def test_training_schema_calibration_fixture_freezes_membership_and_protocol():
    documents = load_documents(ROOT / "data/ticket-retrieval-training-documents.json")
    path = ROOT / "data/ticket-retrieval-training-queries.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    assert len(documents) == 14
    assert record["split"] == "training"
    assert record["content_kind"] == "synthetic_training_calibration_queries"
    assert record["seed"] == record["protocol"]["seed"] == 0
    assert record["corpus_sha256"] == BM25Index(documents).registration()["corpus_sha256"]
    cases = record["queries"]
    assert len({case["query_id"] for case in cases}) == len(cases) == 40
    assert sum(case["answerable"] for case in cases) == 32
    assert sum(not case["answerable"] for case in cases) == 8
    identities = {(document.doc_id, document.version) for document in documents}
    for case in cases:
        assert case["answerable"] == bool(case["relevant_documents"])
        expected_role = "threshold_calibration_answerable" if case["answerable"] else (
            "threshold_calibration_unanswerable"
        )
        assert case["role"] == expected_role
        assert all(tuple(identity) in identities for identity in case["relevant_documents"])
    assert record["protocol"]["candidate_min_query_scores"] == [
        index / 1000 for index in range(34)
    ]
    assert record["protocol"]["selection_order"] == [
        "require_answerable_support_at_5_1.0", "require_answerable_recall_at_5_1.0",
        "maximize_unanswerable_abstention", "maximize_min_query_score",
    ]
    snapshot = record["source"]["schema_snapshot"]
    assert {schema["name"] for schema in snapshot} == {
        "ticket_get", "ticket_update", "ticket_readback", "business_query", "document_search",
    }
    assert all(set(schema) == {"name", "inputSchema", "outputSchema"} for schema in snapshot)
    assert fingerprint(snapshot) == record["source"]["public_schema_sha256"]
    document_text = "\n".join(document.text for document in documents)
    assert "matches_committed_version" not in document_text
    assert {case["family"] for case in cases if case["answerable"]} == set(
        record["partition"]["answerable_families"]
    )
    with pytest.raises(ValueError, match="synthetic development"):
        load_development_queries(path)
    with pytest.raises(ValueError, match="product document corpus"):
        load_documents(path)


def test_normal_evaluation_cli_emits_a_development_report(capsys):
    assert main([
        "--documents", str(ROOT / "data/ticket-retrieval-documents.json"),
        "--queries", str(ROOT / "data/ticket-retrieval-dev-queries.json"),
        "--algorithm", "bm25", "--k", "1", "--k", "3",
    ]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["development_set"]["split"] == "development"
    assert report["cutoffs"] == [1, 3]
    assert report["answerable"]["query_count"] == 16
    assert report["unanswerable"]["query_count"] == 6


@pytest.mark.parametrize("minimum_dense_score", [None, 0.9])
def test_normal_hybrid_evaluation_cli_passes_query_score(
    tmp_path, monkeypatch, capsys, minimum_dense_score,
):
    documents_path = ROOT / "data/ticket-retrieval-documents.json"
    documents = load_documents(documents_path)

    class QueryScoreEncoder:
        """Harness-only vectors for checking the evaluation configuration path."""

        spec = EmbeddingSpec(
            backend="synthetic_test_double", model_id="synthetic://evaluation/query-score",
            revision="fixture-001", dimensions=2,
        )

        def encode_documents(self, texts):
            return [
                (0.8, 0.6) if "defaults max_rows" in text else (-1.0, 0.0)
                for text in texts
            ]

        def encode_query(self, query_text):
            return (1.0, 0.0)

    encoder = QueryScoreEncoder()
    cache_path = tmp_path / "vectors.json"
    cache = build_vector_cache(documents, cache_path, encoder=encoder)
    monkeypatch.setattr("wll.vector_retrieval.BGEEncoder", lambda: encoder)
    arguments = [
        "--documents", str(documents_path),
        "--queries", str(ROOT / "data/ticket-retrieval-dev-queries.json"),
        "--algorithm", "hybrid", "--cache", str(cache_path), "--min-query-score", "0.032",
    ]
    if minimum_dense_score is not None:
        arguments.extend(["--minimum-dense-score", str(minimum_dense_score)])
    assert main(arguments) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["retriever"]["retrieval"]["min_query_score"] == 0.032
    assert report["retriever"]["retrieval"]["query_threshold_scope"] == "whole_query"
    assert report["retriever"]["retrieval"]["threshold_scope"] == "dense_candidates_only"
    assert report["retriever"]["vector_cache_sha256"] == cache.cache_sha256
    assert report["totals"]["retrieval_errors"] == 0
    by_id = {row["query_id"]: row for row in report["queries"]}
    if minimum_dense_score is None:
        assert by_id["dev-budget-002"]["support_at_k"]["5"] == 1
        assert "minimum_dense_score" not in report["retriever"]["retrieval"]
    else:
        assert report["retriever"]["retrieval"]["minimum_dense_score"] == 0.9
        assert report["retriever"]["retrieval"]["dense_confidence_threshold_scope"] == "whole_query"
        assert report["answerable"]["abstention_count"] == 16
        assert report["unanswerable"]["abstention_count"] == 6
    assert all(
        by_id[f"dev-unanswerable-semantic-{index:03d}"]["abstained"]
        for index in range(1, 4)
    )
