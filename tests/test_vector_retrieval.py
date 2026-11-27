import json
import math
import subprocess
import sys
from dataclasses import FrozenInstanceError, replace
from datetime import date, datetime
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from types import ModuleType

import pytest

from wll.document_retrieval import BM25Index, Document, RetrievalHit
from wll.vector_retrieval import (
    BGE_SPEC,
    BGEEncoder,
    DocumentRetriever,
    EmbeddingDependencyError,
    EmbeddingSpec,
    VectorCache,
    build_vector_cache,
    create_retriever,
    load_documents,
    load_vector_cache,
    main,
    reciprocal_rank_fusion,
)

AS_OF = date(2026, 11, 22)
CONTEXT = {"product": "ticketdesk", "api_version": "v1"}
TEST_SPEC = EmbeddingSpec(
    backend="synthetic_test_double",
    model_id="synthetic://retrieval-test/unit-vectors",
    revision="fixture-001",
    dimensions=2,
)
ROOT = Path(__file__).resolve().parents[1]


def reference(doc_id, text="Audit reference.", **changes):
    fields = {
        "doc_id": doc_id,
        "source": f"synthetic://ticketdesk/reference/{doc_id}",
        "version": "1.0",
        "text": text,
        "content_kind": "synthetic_product_documentation",
        "applies_when": dict(CONTEXT),
        "valid_from": date(2026, 1, 1),
        "expires_at": date(2027, 1, 1),
    }
    fields.update(changes)
    return Document(**fields)


class SyntheticEncoder:
    """Harness-only embeddings with an identity distinct from real BGE."""

    def __init__(self, vectors=None, query_vector=(1.0, 0.0), spec=TEST_SPEC):
        self.spec = spec
        self.vectors = vectors or {}
        self.query_vector = query_vector
        self.document_inputs = []
        self.query_inputs = []

    def encode_documents(self, texts):
        self.document_inputs.append(tuple(texts))
        return [self.vectors.get(text, (1.0, 0.0)) for text in texts]

    def encode_query(self, query):
        self.query_inputs.append(query)
        return self.query_vector


def test_import_and_bm25_entry_point_work_without_optional_site_packages():
    script = """
import sys
from datetime import date
from wll.vector_retrieval import create_retriever, load_documents
import wll.retrieval_evaluation
documents = load_documents("data/ticket-retrieval-documents.json")
retriever = create_retriever(documents)
assert retriever.search(
    "max_rows", context={"product": "ticketdesk", "api_version": "v1"},
    as_of=date(2026, 11, 22),
).hits
assert not {"torch", "transformers", "sentence_transformers", "numpy"} & set(sys.modules)
"""
    subprocess.run([sys.executable, "-S", "-c", script], cwd=ROOT, check=True)


def test_bge_pins_cpu_revision_instruction_and_real_backend(monkeypatch):
    constructors = []
    encodings = []
    unit = [1.0] + [0.0] * (BGE_SPEC.dimensions - 1)

    class Rows(list):
        def tolist(self):
            return list(self)

    class Row(list):
        def tolist(self):
            return list(self)

    class Model:
        def __init__(self, model_id, **kwargs):
            constructors.append((model_id, kwargs))

        def float(self):
            return self

        def get_sentence_embedding_dimension(self):
            return BGE_SPEC.dimensions

        def encode(self, texts, **kwargs):
            encodings.append((texts, kwargs))
            return Rows(Row(unit) for _ in texts)

    module = ModuleType("sentence_transformers")
    module.SentenceTransformer = Model
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    monkeypatch.setattr(
        "wll.vector_retrieval.version", lambda package: BGE_SPEC.package_versions[package],
    )
    encoder = BGEEncoder()
    assert encoder.encode_documents(["Original product reference."]) == [unit]
    assert encoder.encode_query("What does the product do?") == unit
    assert constructors == [(
        BGE_SPEC.model_id, {
            "revision": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
            "device": "cpu",
            "trust_remote_code": False,
            "model_kwargs": {"use_safetensors": True},
        },
    )]
    assert encodings[0][0] == ["Original product reference."]
    assert encodings[1][0] == [BGE_SPEC.query_instruction + "What does the product do?"]
    assert all(
        kwargs["device"] == "cpu" and kwargs["normalize_embeddings"]
        and kwargs["precision"] == "float32" for _, kwargs in encodings
    )


def test_existing_compatible_runtime_versions_are_part_of_cache_identity(monkeypatch):
    versions = dict(BGE_SPEC.package_versions)
    versions.update({"torch": "2.14.0", "transformers": "5.17.0"})
    monkeypatch.setattr("wll.vector_retrieval.version", versions.__getitem__)
    encoder = BGEEncoder()
    assert dict(encoder.spec.package_versions) == versions
    assert encoder.spec.revision == BGE_SPEC.revision
    assert encoder.spec.registration()["device"] == "cpu"
    assert encoder.spec != BGE_SPEC


def test_missing_optional_environment_has_an_actionable_error(monkeypatch):
    def absent(package):
        raise PackageNotFoundError(package)

    monkeypatch.setattr("wll.vector_retrieval.version", absent)
    with pytest.raises(EmbeddingDependencyError, match="requirements/retrieval.txt"):
        _ = BGEEncoder().spec


def test_cache_reuses_exact_canonical_corpus_without_reembedding(tmp_path):
    a = reference("a", "Audit reference A.")
    b = reference("b", "Audit reference B.")
    encoder = SyntheticEncoder({a.text: (1.0, 0.0), b.text: (0.0, 1.0)})
    path = tmp_path / "vectors.json"
    first = build_vector_cache((b, a), path, encoder=encoder)
    second = build_vector_cache((a, b), path, encoder=encoder)
    assert first == second
    assert first.document_order == (("a", "1.0"), ("b", "1.0"))
    assert encoder.document_inputs == [(a.text, b.text)]
    assert load_vector_cache(path, (b, a), spec=TEST_SPEC) == first
    assert a.text not in path.read_text(encoding="utf-8")
    assert first.model.backend == "synthetic_test_double"
    with pytest.raises(FileExistsError):
        first.write(path)
    with pytest.raises(FrozenInstanceError):
        first.vectors = ()
    detached = first.record()
    detached["vectors"][0][0] = 0.0
    assert first.vectors[0] == (1.0, 0.0)


@pytest.mark.parametrize("changes", [
    {"text": "Changed independent reference."},
    {"source": "synthetic://ticketdesk/another-source"},
    {"version": "1.1"},
    {"content_kind": "public_product_documentation"},
    {"applies_when": {"product": "another-product"}},
    {"valid_from": date(2026, 2, 1)},
    {"expires_at": date(2026, 12, 1)},
])
def test_cache_rejects_document_drift_without_overwriting_or_reembedding(tmp_path, changes):
    document = reference("a")
    encoder = SyntheticEncoder()
    path = tmp_path / "vectors.json"
    build_vector_cache((document,), path, encoder=encoder)
    original = path.read_bytes()
    with pytest.raises(ValueError, match="identity mismatch"):
        build_vector_cache((replace(document, **changes),), path, encoder=encoder)
    assert path.read_bytes() == original
    assert encoder.document_inputs == [(document.text,)]


@pytest.mark.parametrize("changes", [
    {"revision": "fixture-002"},
    {"query_instruction": "Different query instruction. "},
    {"dimensions": 3},
    {"package_versions": {"synthetic-encoder": "2.0"}},
])
def test_cache_rejects_encoder_and_preprocessing_drift(tmp_path, changes):
    document = reference("a")
    path = tmp_path / "vectors.json"
    build_vector_cache((document,), path, encoder=SyntheticEncoder())
    with pytest.raises(ValueError, match="model identity mismatch"):
        load_vector_cache(path, (document,), spec=replace(TEST_SPEC, **changes))


@pytest.mark.parametrize("vector", [(0.0, 0.0), (1.0,), (math.nan, 0.0), (True, 0.0)])
def test_cache_rejects_invalid_vectors_at_the_storage_boundary(tmp_path, vector):
    document = reference("a")
    path = tmp_path / "vectors.json"
    build_vector_cache((document,), path, encoder=SyntheticEncoder())
    record = json.loads(path.read_text(encoding="utf-8"))
    record["vectors"] = [list(vector)]
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="embedding vectors"):
        load_vector_cache(path, (document,), spec=TEST_SPEC)


def test_cache_rejects_changed_unit_vector_and_missing_rows(tmp_path):
    documents = (reference("a"), reference("b"))
    path = tmp_path / "vectors.json"
    cache = build_vector_cache(documents, path, encoder=SyntheticEncoder())
    record = cache.record()
    record["vectors"][0] = [0.0, 1.0]
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="integrity mismatch"):
        load_vector_cache(path, documents, spec=TEST_SPEC)
    record["vectors"].pop()
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="one vector"):
        load_vector_cache(path, documents, spec=TEST_SPEC)


def test_failed_cache_publication_leaves_no_partial_target_and_can_retry(tmp_path, monkeypatch):
    document = reference("a")
    encoder = SyntheticEncoder()
    path = tmp_path / "vectors.json"

    def fail_link(*args):
        raise OSError("simulated publication failure")

    monkeypatch.setattr("wll.vector_retrieval.os.link", fail_link)
    with pytest.raises(OSError, match="publication failure"):
        build_vector_cache((document,), path, encoder=encoder)
    assert not path.exists()
    assert list(tmp_path.iterdir()) == []
    monkeypatch.undo()
    build_vector_cache((document,), path, encoder=encoder)
    assert len(encoder.document_inputs) == 2


def test_concurrent_cache_publication_reloads_the_winner(tmp_path, monkeypatch):
    document = reference("a")
    path = tmp_path / "vectors.json"
    original_write = VectorCache.write

    def competing_write(cache, target):
        original_write(cache, target)
        original_write(cache, target)

    monkeypatch.setattr(VectorCache, "write", competing_write)
    cache = build_vector_cache((document,), path, encoder=SyntheticEncoder())
    assert cache == load_vector_cache(path, (document,), spec=TEST_SPEC)
    assert [file.name for file in tmp_path.iterdir()] == ["vectors.json"]


@pytest.mark.parametrize("algorithm", ["bm25", "dense", "hybrid"])
def test_source_version_date_and_applicability_filters_precede_ranking(tmp_path, algorithm):
    source = "synthetic://ticketdesk/reference/audit"
    current = reference("audit", source=source, version="2.0", valid_from=AS_OF)
    documents = (
        reference("audit", source=source, version="1.0", expires_at=AS_OF),
        current,
        reference("future", source=source, version="2.0", valid_from=date(2026, 12, 1)),
        reference("different-source", version="2.0"),
        reference("different-product", source=source, version="2.0",
                  applies_when={"product": "another-product"}),
        reference("missing-condition", source=source, version="2.0",
                  applies_when={"product": "ticketdesk", "edition": "enterprise"}),
    )
    retriever = create_retriever(
        documents, algorithm=algorithm, cache_path=tmp_path / "vectors.json",
        encoder=SyntheticEncoder(),
    )
    result = retriever.search(
        "audit", context=CONTEXT, as_of=AS_OF, sources=[source], versions=["2.0"],
    )
    assert [(hit.doc_id, hit.version) for hit in result.hits] == [("audit", "2.0")]
    if algorithm == "bm25":
        expected = BM25Index((current,)).search("audit", context=CONTEXT, as_of=AS_OF)
        assert result.hits == expected.hits
    assert result.index_sha256 == retriever.index_sha256


@pytest.mark.parametrize("query,changes", [
    ("!!!", {}),
    ("audit", {"sources": []}),
    ("audit", {"versions": []}),
    ("audit", {"as_of": date(2027, 1, 1)}),
    ("audit", {"context": {"product": "another-product"}}),
])
def test_abstention_without_eligible_text_avoids_query_embedding(tmp_path, query, changes):
    encoder = SyntheticEncoder()
    retriever = create_retriever(
        (reference("a"),), algorithm="hybrid", cache_path=tmp_path / "vectors.json", encoder=encoder,
    )
    arguments = {"context": CONTEXT, "as_of": AS_OF}
    arguments.update(changes)
    result = retriever.search(query, **arguments)
    assert result.hits == ()
    assert result.context == ""
    assert result.token_count == result.character_count == 0
    assert encoder.query_inputs == []


@pytest.mark.parametrize("changes", [
    {"sources": "synthetic://source"},
    {"versions": "1.0"},
    {"sources": {"source": "value"}},
    {"versions": [True]},
    {"context": {"product": 1}},
    {"as_of": datetime(2026, 11, 22)},
    {"query": None},
])
def test_invalid_query_inputs_are_rejected_before_embedding(tmp_path, changes):
    encoder = SyntheticEncoder()
    retriever = create_retriever(
        (reference("a"),), algorithm="dense", cache_path=tmp_path / "vectors.json", encoder=encoder,
    )
    arguments = {"query": "audit", "context": CONTEXT, "as_of": AS_OF}
    arguments.update(changes)
    with pytest.raises(ValueError):
        retriever.search(**arguments)
    assert encoder.query_inputs == []


def test_rrf_deduplicates_per_ranking_and_ties_by_document_then_version():
    a = RetrievalHit("a", "synthetic://a", "1.0", "Reference A.", 99.0)
    a2 = replace(a, version="2.0")
    b = RetrievalHit("b", "synthetic://b", "1.0", "Reference B.", 0.1)
    result = reciprocal_rank_fusion(((b, b, a), (a, b)))
    assert result == reciprocal_rank_fusion(((a, b), (b, a)))
    assert [hit.doc_id for hit in result] == ["a", "b"]
    assert result[0].score == result[1].score == pytest.approx(1 / 61 + 1 / 62)
    assert [(hit.doc_id, hit.version) for hit in reciprocal_rank_fusion(((b, a2, a),))] == [
        ("b", "1.0"), ("a", "2.0"), ("a", "1.0"),
    ]
    with pytest.raises(ValueError, match="consistent provenance"):
        reciprocal_rank_fusion(((a,), (replace(a, quote="Changed quote."),)))
    with pytest.raises(ValueError, match="positive integer"):
        reciprocal_rank_fusion(((a,),), rank_constant=True)


def test_hybrid_fuses_bm25_and_dense_ranks_and_keeps_lexical_threshold_scope(tmp_path):
    documents = (
        reference("a", "Audit records describe history."),
        reference("b", "Credentials allow access."),
        reference("c", "Other reference material."),
    )
    encoder = SyntheticEncoder({
        documents[0].text: (0.8, 0.6), documents[1].text: (1.0, 0.0),
        documents[2].text: (-1.0, 0.0),
    })
    cache = build_vector_cache(documents, tmp_path / "vectors.json", encoder=encoder)
    base = BM25Index(documents)
    dense = DocumentRetriever(base, "dense", cache, encoder).search(
        "audit", context=CONTEXT, as_of=AS_OF,
    )
    hybrid = DocumentRetriever(base, "hybrid", cache, encoder).search(
        "audit", context=CONTEXT, as_of=AS_OF,
    )
    assert [hit.doc_id for hit in dense.hits] == ["b", "a"]
    assert [hit.doc_id for hit in hybrid.hits] == ["a", "b"]
    assert hybrid.hits[0].score == pytest.approx(1 / 61 + 1 / 62)
    thresholded = DocumentRetriever(base, "hybrid", cache, encoder, min_similarity=0.95).search(
        "audit", context=CONTEXT, as_of=AS_OF,
    )
    assert [hit.doc_id for hit in thresholded.hits] == ["a", "b"]
    assert thresholded.hits[0].score == thresholded.hits[1].score


def test_hybrid_query_score_accepts_agreement_and_rejects_the_whole_weak_ranking(tmp_path):
    documents = (
        reference("a", "Audit records describe history."),
        reference("b", "Credentials allow access."),
    )
    encoder = SyntheticEncoder({
        documents[0].text: (1.0, 0.0), documents[1].text: (0.8, 0.6),
    })
    retriever = create_retriever(
        documents, algorithm="hybrid", cache_path=tmp_path / "vectors.json",
        encoder=encoder, min_query_score=0.0326,
    )
    supported = retriever.search("audit", context=CONTEXT, as_of=AS_OF)
    assert [hit.doc_id for hit in supported.hits] == ["a", "b"]
    assert supported.hits[0].score == pytest.approx(2 / 61)
    assert supported.hits[1].score < retriever.min_query_score

    weak = replace(retriever, min_query_score=None).search(
        "credentials", context=CONTEXT, as_of=AS_OF,
    )
    assert [hit.doc_id for hit in weak.hits] == ["b", "a"]
    assert weak.hits[0].score == pytest.approx(1 / 61 + 1 / 62)
    rejected = retriever.search("credentials", context=CONTEXT, as_of=AS_OF)
    assert rejected.hits == ()
    assert rejected.context == ""
    assert rejected.token_count == rejected.character_count == 0
    assert rejected.token_counter_id == retriever.bm25.token_counter_id
    assert rejected.index_sha256 == retriever.index_sha256
    assert encoder.document_inputs == [tuple(document.text for document in documents)]


def test_hybrid_query_score_threshold_includes_equality(tmp_path):
    documents = (reference("a", "Audit history."), reference("b", "Credentials."))
    encoder = SyntheticEncoder()
    cache = build_vector_cache(documents, tmp_path / "vectors.json", encoder=encoder)
    retriever = DocumentRetriever(BM25Index(documents), "hybrid", cache, encoder)
    baseline = retriever.search("audit", context=CONTEXT, as_of=AS_OF)
    threshold = baseline.hits[0].score
    inclusive = replace(retriever, min_query_score=threshold)
    accepted = inclusive.search("audit", context=CONTEXT, as_of=AS_OF)
    assert accepted.hits == baseline.hits
    assert accepted.context == baseline.context
    assert accepted.index_sha256 == inclusive.index_sha256
    assert not replace(
        retriever, min_query_score=math.nextafter(threshold, math.inf),
    ).search("audit", context=CONTEXT, as_of=AS_OF).hits


def test_dense_confidence_rejects_weak_cosine_despite_agreed_hybrid_ranks(tmp_path):
    document = reference("a", "Audit history.")
    encoder = SyntheticEncoder({document.text: (0.6, 0.8)})
    retriever = create_retriever(
        (document,), algorithm="hybrid", cache_path=tmp_path / "vectors.json",
        encoder=encoder, min_query_score=0.032, minimum_dense_score=0.7,
    )
    baseline = replace(retriever, minimum_dense_score=None).search(
        "audit", context=CONTEXT, as_of=AS_OF,
    )
    assert baseline.hits[0].score == pytest.approx(2 / 61)
    rejected = retriever.search("audit", context=CONTEXT, as_of=AS_OF)
    assert rejected.hits == ()
    assert rejected.context == ""
    assert rejected.token_count == rejected.character_count == 0
    assert rejected.token_counter_id == retriever.bm25.token_counter_id
    assert rejected.index_sha256 == retriever.index_sha256

    encoder.query_vector = (0.6, 0.8)
    supported = retriever.search("audit", context=CONTEXT, as_of=AS_OF)
    assert [hit.doc_id for hit in supported.hits] == ["a"]
    assert encoder.document_inputs == [(document.text,)]


def test_dense_confidence_threshold_includes_equality(tmp_path):
    document = reference("a", "Audit history.")
    encoder = SyntheticEncoder({document.text: (0.8, 0.6)})
    retriever = create_retriever(
        (document,), algorithm="hybrid", cache_path=tmp_path / "vectors.json",
        encoder=encoder, minimum_dense_score=0.8,
    )
    assert retriever.search("audit", context=CONTEXT, as_of=AS_OF).hits
    assert not replace(
        retriever, minimum_dense_score=math.nextafter(0.8, math.inf),
    ).search("audit", context=CONTEXT, as_of=AS_OF).hits


@pytest.mark.parametrize("minimum_dense_score", [-1, 0, 1])
def test_dense_confidence_accepts_integer_and_domain_boundaries(tmp_path, minimum_dense_score):
    retriever = create_retriever(
        (reference("a", "Audit history."),), algorithm="hybrid",
        cache_path=tmp_path / "vectors.json", encoder=SyntheticEncoder(),
        minimum_dense_score=minimum_dense_score,
    )
    assert retriever.search("audit", context=CONTEXT, as_of=AS_OF).hits


@pytest.mark.parametrize(("excluded_changes", "search_filters"), [
    ({}, {"sources": ("synthetic://ticketdesk/reference/a",)}),
    ({"version": "2.0"}, {"versions": ("1.0",)}),
    ({"expires_at": AS_OF}, {}),
    ({"applies_when": {**CONTEXT, "product": "other"}}, {}),
])
def test_dense_confidence_uses_only_eligible_documents(
    tmp_path, excluded_changes, search_filters,
):
    documents = (
        reference("a", "Audit history."),
        reference("b", "Other reference.", **excluded_changes),
    )
    encoder = SyntheticEncoder({
        documents[0].text: (0.6, 0.8), documents[1].text: (1.0, 0.0),
    })
    retriever = create_retriever(
        documents, algorithm="hybrid", cache_path=tmp_path / "vectors.json",
        encoder=encoder, minimum_dense_score=0.7,
    )
    assert replace(retriever, minimum_dense_score=None).search(
        "audit", context=CONTEXT, as_of=AS_OF, **search_filters,
    ).hits
    assert not retriever.search(
        "audit", context=CONTEXT, as_of=AS_OF, **search_filters,
    ).hits


def test_dense_confidence_precedes_dense_candidate_cutoff(tmp_path):
    document = reference("a", "Audit history.")
    retriever = create_retriever(
        (document,), algorithm="hybrid", cache_path=tmp_path / "vectors.json",
        encoder=SyntheticEncoder({document.text: (0.8, 0.6)}),
        min_similarity=0.9, minimum_dense_score=0.8,
    )
    result = retriever.search("audit", context=CONTEXT, as_of=AS_OF)
    assert [hit.doc_id for hit in result.hits] == ["a"]
    assert result.hits[0].score == pytest.approx(1 / 61)
    assert retriever.registration()["retrieval"]["threshold_scope"] == "dense_candidates_only"


def test_dense_confidence_precedes_citation_budget(tmp_path):
    large = reference("a", "Audit " * 100)
    small = reference("b", "Credentials.")
    expected = BM25Index((small,)).search("credentials", context=CONTEXT, as_of=AS_OF)
    retriever = create_retriever(
        (large, small), algorithm="hybrid", cache_path=tmp_path / "vectors.json",
        encoder=SyntheticEncoder({large.text: (1.0, 0.0), small.text: (0.8, 0.6)}),
        max_chars=expected.character_count, min_query_score=0.032, minimum_dense_score=0.95,
    )
    result = retriever.search("audit", context=CONTEXT, as_of=AS_OF)
    assert [hit.doc_id for hit in result.hits] == ["b"]
    assert result.context == expected.context


def test_dense_confidence_acceptance_also_requires_configured_rrf_floor(tmp_path):
    retriever = create_retriever(
        (reference("a", "Audit history."),), algorithm="hybrid",
        cache_path=tmp_path / "vectors.json", encoder=SyntheticEncoder(),
        min_query_score=0.033, minimum_dense_score=0.9,
    )
    assert replace(retriever, min_query_score=None).search(
        "audit", context=CONTEXT, as_of=AS_OF,
    ).hits
    assert not retriever.search("audit", context=CONTEXT, as_of=AS_OF).hits


def test_dense_confidence_with_empty_eligibility_avoids_query_embedding(tmp_path):
    encoder = SyntheticEncoder()
    retriever = create_retriever(
        (reference("a"),), algorithm="hybrid", cache_path=tmp_path / "vectors.json",
        encoder=encoder, minimum_dense_score=0.9,
    )
    assert not retriever.search("audit", context=CONTEXT, as_of=AS_OF, sources=()).hits
    assert encoder.query_inputs == []


@pytest.mark.parametrize(("algorithm", "legacy_index_sha256"), [
    ("bm25", "f71662f0dad06396aedad9f646f48b9ac56406343ae06de6fc28f01819060479"),
    ("dense", "7cc4c12c0b51bfc10cc783d020c21142cf8f85fe6d805a6e7a8fdfe0417d1e4d"),
    ("hybrid", "7b31363aac15f3185b99c299b60c7486850177482475ede6103745a4568ac242"),
])
def test_default_query_score_preserves_legacy_registration_and_result(
    tmp_path, algorithm, legacy_index_sha256,
):
    documents = (
        reference("a", "Audit records describe history."),
        reference("b", "Credentials allow access."),
    )
    encoder = SyntheticEncoder({
        documents[0].text: (1.0, 0.0), documents[1].text: (0.8, 0.6),
    })
    cache = build_vector_cache(documents, tmp_path / "vectors.json", encoder=encoder)
    cache_record = cache.record()
    retriever = DocumentRetriever(BM25Index(documents), algorithm, cache, encoder)
    explicit_default = replace(retriever, min_query_score=None, minimum_dense_score=None)
    assert retriever.index_sha256 == legacy_index_sha256
    assert retriever.registration() == explicit_default.registration()
    assert "min_query_score" not in retriever.registration()["retrieval"]
    assert "query_threshold_scope" not in retriever.registration()["retrieval"]
    assert "minimum_dense_score" not in retriever.registration()["retrieval"]
    assert "dense_confidence_threshold_scope" not in retriever.registration()["retrieval"]
    assert "dense_confidence_score" not in retriever.registration()["retrieval"]
    assert retriever.search("audit", context=CONTEXT, as_of=AS_OF) == explicit_default.search(
        "audit", context=CONTEXT, as_of=AS_OF,
    )
    if algorithm == "hybrid":
        configured = replace(retriever, min_query_score=0.032)
        settings = configured.registration()["retrieval"]
        assert settings["min_query_score"] == 0.032
        assert settings["query_threshold_scope"] == "whole_query"
        assert settings["threshold_scope"] == "dense_candidates_only"
        assert configured.index_sha256 != legacy_index_sha256
        confident = replace(configured, minimum_dense_score=0.9)
        settings = confident.registration()["retrieval"]
        assert settings["minimum_dense_score"] == 0.9
        assert settings["dense_confidence_threshold_scope"] == "whole_query"
        assert settings["dense_confidence_score"] == "maximum_cosine_over_eligible_documents"
        assert confident.search("audit", context=CONTEXT, as_of=AS_OF).hits
        assert confident.index_sha256 != configured.index_sha256
    assert cache.record() == cache_record


def test_query_score_uses_highest_fused_score_before_citation_budget(tmp_path):
    large = reference("a", "Audit " * 100)
    small = reference("b", "Credentials.")
    expected = BM25Index((small,)).search("credentials", context=CONTEXT, as_of=AS_OF)
    encoder = SyntheticEncoder({large.text: (1.0, 0.0), small.text: (0.8, 0.6)})
    cache = build_vector_cache((large, small), tmp_path / "vectors.json", encoder=encoder)
    retriever = DocumentRetriever(
        BM25Index((large, small), max_chars=expected.character_count),
        "hybrid", cache, encoder, min_query_score=0.032,
    )
    result = retriever.search("audit", context=CONTEXT, as_of=AS_OF)
    assert [hit.doc_id for hit in result.hits] == ["b"]
    assert result.hits[0].score < retriever.min_query_score
    assert result.context == expected.context


@pytest.mark.parametrize("algorithm", ["dense", "hybrid"])
@pytest.mark.parametrize("budget", ["max_chars", "max_tokens"])
def test_final_budget_skips_oversized_citations_and_matches_bm25_rendering(
    tmp_path, algorithm, budget,
):
    large = reference("a", "Audit " * 100)
    small = reference("b", "Audit 日志。")
    expected = BM25Index((small,)).search("audit", context=CONTEXT, as_of=AS_OF)
    amount = expected.character_count if budget == "max_chars" else expected.token_count
    encoder = SyntheticEncoder()
    cache = build_vector_cache((large, small), tmp_path / "vectors.json", encoder=encoder)
    retriever = DocumentRetriever(BM25Index((large, small), **{budget: amount}), algorithm, cache, encoder)
    result = retriever.search("audit", context=CONTEXT, as_of=AS_OF)
    assert [hit.doc_id for hit in result.hits] == ["b"]
    assert result.context == expected.context
    assert result.token_count == len(result.context.encode("utf-8"))
    assert result.character_count == len(result.context)
    limited = replace(retriever, bm25=replace(retriever.bm25, **{budget: amount - 1}))
    assert not limited.search("audit", context=CONTEXT, as_of=AS_OF).hits


def test_custom_token_counter_and_frozen_registration_cover_complete_context(tmp_path):
    documents = (reference("a", "Audit A."), reference("b", "Audit B."))
    cache = build_vector_cache(documents, tmp_path / "vectors.json", encoder=SyntheticEncoder())
    base = BM25Index(
        documents, top_k=2, count_tokens=len, token_counter_id="synthetic-codepoints-v1",
    )
    retriever = DocumentRetriever(base, "dense", cache, SyntheticEncoder())
    result = retriever.search("audit", context=CONTEXT, as_of=AS_OF)
    assert len(result.hits) == 2
    assert "\n\n" in result.context
    assert result.token_count == result.character_count
    assert result.token_counter_id == base.token_counter_id
    registration = retriever.registration()
    assert registration["embedding"]["backend"] == "synthetic_test_double"
    assert registration["vector_cache_sha256"] == cache.cache_sha256
    registration["retrieval"]["top_k"] = 99
    assert retriever.registration()["retrieval"]["top_k"] == 2
    assert replace(retriever, min_similarity=0.5).index_sha256 != retriever.index_sha256


@pytest.mark.parametrize("settings", [
    {"algorithm": "unsupported"},
    {"min_similarity": math.nan},
    {"min_similarity": True},
    {"min_similarity": 1.1},
    {"rrf_constant": 0},
    {"top_k": 0},
    {"min_query_score": 0.032},
    {"algorithm": "dense", "min_query_score": 0.0},
    {"algorithm": "hybrid", "min_query_score": math.nan},
    {"algorithm": "hybrid", "min_query_score": math.inf},
    {"algorithm": "hybrid", "min_query_score": -math.inf},
    {"algorithm": "hybrid", "min_query_score": True},
    {"algorithm": "hybrid", "min_query_score": "0.032"},
    {"minimum_dense_score": 0.9},
    {"algorithm": "dense", "minimum_dense_score": 0.9},
    {"algorithm": "hybrid", "minimum_dense_score": math.nan},
    {"algorithm": "hybrid", "minimum_dense_score": math.inf},
    {"algorithm": "hybrid", "minimum_dense_score": -math.inf},
    {"algorithm": "hybrid", "minimum_dense_score": True},
    {"algorithm": "hybrid", "minimum_dense_score": "0.9"},
    {"algorithm": "hybrid", "minimum_dense_score": -1.1},
    {"algorithm": "hybrid", "minimum_dense_score": 1.1},
])
def test_invalid_configuration_fails_before_cache_generation(tmp_path, settings):
    encoder = SyntheticEncoder()
    with pytest.raises(ValueError):
        create_retriever(
            (reference("a"),), cache_path=tmp_path / "vectors.json", encoder=encoder, **settings,
        )
    assert encoder.document_inputs == []
    assert list(tmp_path.iterdir()) == []


def test_product_loader_rejects_extra_gold_fields_and_evaluation_records(tmp_path):
    record = json.loads((ROOT / "data/ticket-retrieval-documents.json").read_text(encoding="utf-8"))
    record["documents"][0]["relevant_documents"] = [["reference", "1.0"]]
    path = tmp_path / "documents.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="only the Document contract"):
        load_documents(path)
    with pytest.raises(ValueError, match="product document corpus"):
        load_documents(ROOT / "data/ticket-retrieval-dev-queries.json")


def test_normal_module_cli_returns_the_existing_result_contract(capsys):
    assert main([
        "search", "--documents", str(ROOT / "data/ticket-retrieval-documents.json"),
        "--query", "max_rows", "--context", json.dumps(CONTEXT),
        "--as-of", AS_OF.isoformat(), "--top-k", "1",
    ]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["hits"][0]["doc_id"] == "ticketdesk-query-budget"
    assert result["token_counter_id"] == "utf8_bytes_v1"
    assert result["index_sha256"]


@pytest.mark.parametrize(("query_text", "expected_doc_ids"), [
    ("max_rows", ["ticketdesk-query-budget", "ticketdesk-query-response"]),
    ("unrecognized-schema-token", []),
])
def test_normal_hybrid_search_cli_passes_query_score(
    tmp_path, monkeypatch, capsys, query_text, expected_doc_ids,
):
    documents_path = ROOT / "data/ticket-retrieval-documents.json"
    documents = load_documents(documents_path)
    encoder = SyntheticEncoder({
        document.text: (1.0, 0.0) if document.doc_id == "ticketdesk-query-budget" else (-1.0, 0.0)
        for document in documents
    })
    cache_path = tmp_path / "vectors.json"
    build_vector_cache(documents, cache_path, encoder=encoder)
    cache_bytes = cache_path.read_bytes()
    monkeypatch.setattr("wll.vector_retrieval.BGEEncoder", lambda: encoder)
    assert main([
        "search", "--documents", str(documents_path), "--algorithm", "hybrid",
        "--cache", str(cache_path), "--query", query_text, "--context", json.dumps(CONTEXT),
        "--as-of", AS_OF.isoformat(), "--min-query-score", "0.032",
    ]) == 0
    result = json.loads(capsys.readouterr().out)
    assert [hit["doc_id"] for hit in result["hits"]] == expected_doc_ids
    configured = create_retriever(
        documents, algorithm="hybrid", cache_path=cache_path, encoder=encoder,
        min_query_score=0.032,
    )
    assert result["index_sha256"] == configured.index_sha256
    assert cache_path.read_bytes() == cache_bytes
    assert len(encoder.document_inputs) == 1


@pytest.mark.parametrize(("query_vector", "expected_doc_ids"), [
    ((0.8, 0.6), ["ticketdesk-query-budget", "ticketdesk-query-response"]),
    ((1.0, 0.0), []),
])
def test_normal_hybrid_search_cli_passes_dense_confidence(
    tmp_path, monkeypatch, capsys, query_vector, expected_doc_ids,
):
    documents_path = ROOT / "data/ticket-retrieval-documents.json"
    documents = load_documents(documents_path)
    encoder = SyntheticEncoder({
        document.text: (0.8, 0.6) if document.doc_id == "ticketdesk-query-budget" else (-1.0, 0.0)
        for document in documents
    }, query_vector=query_vector)
    cache_path = tmp_path / "vectors.json"
    build_vector_cache(documents, cache_path, encoder=encoder)
    cache_bytes = cache_path.read_bytes()
    monkeypatch.setattr("wll.vector_retrieval.BGEEncoder", lambda: encoder)
    assert main([
        "search", "--documents", str(documents_path), "--algorithm", "hybrid",
        "--cache", str(cache_path), "--query", "max_rows", "--context", json.dumps(CONTEXT),
        "--as-of", AS_OF.isoformat(), "--min-query-score", "0.032",
        "--minimum-dense-score", "0.9",
    ]) == 0
    result = json.loads(capsys.readouterr().out)
    assert [hit["doc_id"] for hit in result["hits"]] == expected_doc_ids
    configured = create_retriever(
        documents, algorithm="hybrid", cache_path=cache_path, encoder=encoder,
        min_query_score=0.032, minimum_dense_score=0.9,
    )
    assert result["index_sha256"] == configured.index_sha256
    assert cache_path.read_bytes() == cache_bytes
    assert len(encoder.document_inputs) == 1


@pytest.mark.parametrize("algorithm", ["bm25", "dense", "hybrid"])
def test_unbudgeted_ranking_can_be_filtered_then_use_original_citation_budgets(tmp_path, algorithm):
    documents = (reference("a", "Audit " * 100), reference("b", "Audit reference."))
    expected = BM25Index((documents[1],)).search("audit", context=CONTEXT, as_of=AS_OF)
    encoder = SyntheticEncoder()
    retriever = create_retriever(
        documents, algorithm=algorithm, cache_path=tmp_path / "vectors.json", encoder=encoder,
        top_k=1, max_chars=expected.character_count,
    )
    registration = retriever.registration()
    ranking = retriever.rank("audit", context=CONTEXT, as_of=AS_OF)
    assert {hit.doc_id for hit in ranking} == {"a", "b"}
    result = retriever.render(ranking)
    assert [hit.doc_id for hit in result.hits] == ["b"]
    assert result.context == expected.context
    assert result == retriever.search("audit", context=CONTEXT, as_of=AS_OF)
    assert retriever.registration() == registration


def test_unbudgeted_ranking_keeps_existing_query_acceptance_and_encoder_cache(tmp_path):
    document = reference("a", "Audit reference.")
    encoder = SyntheticEncoder({document.text: (0.6, 0.8)})
    path = tmp_path / "vectors.json"
    retriever = create_retriever(
        (document,), algorithm="hybrid", cache_path=path, encoder=encoder,
        minimum_dense_score=0.7,
    )
    original_cache = path.read_bytes()
    assert not retriever.rank("audit", context=CONTEXT, as_of=AS_OF)
    assert replace(retriever, minimum_dense_score=0.6).rank(
        "audit", context=CONTEXT, as_of=AS_OF,
    )[0].doc_id == "a"
    assert path.read_bytes() == original_cache
    assert encoder.document_inputs == [(document.text,)]
    assert not retriever.rank("audit", context=CONTEXT, as_of=AS_OF, sources=())
    assert len(encoder.query_inputs) == 2
