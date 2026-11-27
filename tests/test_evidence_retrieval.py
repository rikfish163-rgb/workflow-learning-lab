import json
import math
import subprocess
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from wll.document_retrieval import BM25Index, Document
from wll.evidence_retrieval import (
    CROSS_ENCODER_SPEC,
    CrossEncoderSupportScorer,
    EvidenceRetriever,
    SupportSpec,
)
from wll.vector_retrieval import create_retriever

ROOT = Path(__file__).resolve().parents[1]
AS_OF = date(2026, 11, 26)
CONTEXT = {"product": "ticketdesk", "api_version": "v1"}
TEST_SPEC = SupportSpec(
    backend="synthetic_test_double", model_id="synthetic://support-test/pair-scores",
    revision="fixture-001", score_kind="harness_only_scores", source="synthetic://support-test",
    license="test-fixture",
)


def reference(doc_id, text, **changes):
    values = {
        "doc_id": doc_id, "text": text, "source": f"synthetic://reference/{doc_id}",
        "version": "1.0", "content_kind": "synthetic_product_documentation",
        "applies_when": dict(CONTEXT), "valid_from": date(2026, 1, 1), "expires_at": None,
    }
    values.update(changes)
    return Document(**values)


class FixtureScorer:
    spec = TEST_SPEC

    def __init__(self, scores):
        self.scores = scores
        self.inputs = []

    def score_pairs(self, query, documents):
        self.inputs.append((query, tuple(documents)))
        return [self.scores[text] for text in documents]


def test_core_import_never_loads_optional_models():
    script = """
import sys
from wll.evidence_retrieval import CROSS_ENCODER_SPEC, EvidenceRetriever
assert CROSS_ENCODER_SPEC.revision == '233902d25c440f23af6f7d6e94d2946bac0bee0a'
assert not {'torch', 'transformers', 'sentence_transformers', 'numpy'} & set(sys.modules)
"""
    subprocess.run([sys.executable, "-S", "-c", script], cwd=ROOT, check=True)


def test_support_filters_individual_citations_without_changing_base_order():
    documents = (reference("a", "Status allowed values."), reference("b", "Status warranty note."))
    base = create_retriever(documents)
    scorer = FixtureScorer({documents[0].text: 2.0, documents[1].text: -2.0})
    retriever = EvidenceRetriever(base, scorer, 0.0)
    result = retriever.search("status", context=CONTEXT, as_of=AS_OF)
    assert [(hit.doc_id, hit.quote) for hit in result.hits] == [("a", documents[0].text)]
    assert "warranty" not in result.context
    assert result.index_sha256 == retriever.index_sha256
    assert result.token_count == len(result.context.encode())
    assert scorer.inputs == [("status", tuple(hit.quote for hit in base.rank(
        "status", context=CONTEXT, as_of=AS_OF,
    )))]
    assert [hit.doc_id for hit in base.search("status", context=CONTEXT, as_of=AS_OF).hits] == ["a", "b"]


def test_inclusive_pair_floor_and_complete_abstention_result():
    document = reference("a", "Status reference.")
    base = create_retriever((document,))
    scorer = FixtureScorer({document.text: 0.5})
    accepted = EvidenceRetriever(base, scorer, 0.5).search("status", context=CONTEXT, as_of=AS_OF)
    assert [hit.doc_id for hit in accepted.hits] == ["a"]
    rejected = EvidenceRetriever(base, scorer, math.nextafter(0.5, math.inf)).search(
        "status", context=CONTEXT, as_of=AS_OF,
    )
    assert rejected.hits == ()
    assert rejected.context == ""
    assert rejected.token_count == rejected.character_count == 0
    assert rejected.token_counter_id == base.bm25.token_counter_id


@pytest.mark.parametrize("filter_changes", [
    {"sources": []}, {"versions": []}, {"as_of": date(2025, 1, 1)},
    {"context": {"product": "other"}},
])
def test_empty_eligibility_does_not_send_any_text_to_support_model(filter_changes):
    document = reference("a", "Status reference.")
    scorer = FixtureScorer({document.text: 1.0})
    retriever = EvidenceRetriever(create_retriever((document,)), scorer, 0.0)
    request = {"query": "status", "context": CONTEXT, "as_of": AS_OF, **filter_changes}
    observation = retriever.search_with_evidence(**request)
    assert observation.result.hits == ()
    assert observation.candidates == observation.support_scores == ()
    assert scorer.inputs == []


def test_date_source_version_and_conditions_filter_before_pair_scoring():
    source = "synthetic://reference/status"
    current = reference("a", "Status current reference.", source=source, version="2", valid_from=AS_OF)
    documents = (
        current,
        reference("a", "Status expired reference.", source=source, expires_at=AS_OF),
        reference("future", "Status future reference.", valid_from=date(2027, 1, 1)),
        reference("other-product", "Status other reference.", applies_when={"product": "other"}),
        reference("missing-condition", "Status gated reference.", applies_when={**CONTEXT, "edition": "paid"}),
        reference("other-source", "Status other source.", version="2"),
    )
    scorer = FixtureScorer({current.text: 1.0})
    retriever = EvidenceRetriever(create_retriever(documents), scorer, 0.0)
    result = retriever.search(
        "status", context=CONTEXT, as_of=AS_OF, sources=[source], versions=["2"],
    )
    assert [hit.doc_id for hit in result.hits] == ["a"]
    assert scorer.inputs == [("status", (current.text,))]


@pytest.mark.parametrize("changes", [
    {"query": ""}, {"query": "  "}, {"query": None}, {"query": "a" * 4097},
    {"sources": "source"}, {"versions": "1.0"}, {"context": {"product": 1}},
    {"as_of": "2026-11-26"},
])
def test_invalid_public_requests_fail_before_pair_scoring(changes):
    document = reference("a", "Status reference.")
    scorer = FixtureScorer({document.text: 1.0})
    retriever = EvidenceRetriever(create_retriever((document,)), scorer, 0.0)
    request = {"query": "status", "context": CONTEXT, "as_of": AS_OF, **changes}
    with pytest.raises(ValueError):
        retriever.search(**request)
    assert scorer.inputs == []


@pytest.mark.parametrize("name", ["answerable", "relevant_documents", "scenario_id", "goals", "role"])
def test_actor_interface_has_no_evaluation_fields(name):
    document = reference("a", "Status reference.")
    scorer = FixtureScorer({document.text: 1.0})
    retriever = EvidenceRetriever(create_retriever((document,)), scorer, 0.0)
    with pytest.raises(TypeError):
        retriever.search("status", context=CONTEXT, as_of=AS_OF, **{name: "private"})
    assert scorer.inputs == []


def test_pair_filter_precedes_budget_and_does_not_quote_oversized_support():
    large = reference("a", "Status " * 100)
    small = reference("b", "Status reference.")
    expected = BM25Index((small,)).search("status", context=CONTEXT, as_of=AS_OF)
    base = create_retriever((large, small), top_k=1, max_chars=expected.character_count)
    scorer = FixtureScorer({large.text: 2.0, small.text: 1.0})
    observation = EvidenceRetriever(base, scorer, 0.0, candidate_limit=2).search_with_evidence(
        "status", context=CONTEXT, as_of=AS_OF,
    )
    assert {hit.doc_id for hit in observation.candidates} == {"a", "b"}
    assert [hit.doc_id for hit in observation.result.hits] == ["b"]
    assert observation.result.context == expected.context
    assert observation.result.character_count == expected.character_count
    assert observation.result.token_count == expected.token_count


def test_candidate_limit_and_query_document_text_are_explicit():
    documents = tuple(reference(str(i), f"Status reference {i}.") for i in range(3))
    scorer = FixtureScorer({document.text: 1.0 for document in documents})
    retriever = EvidenceRetriever(create_retriever(documents), scorer, 0.0, candidate_limit=1)
    observation = retriever.search_with_evidence("status", context=CONTEXT, as_of=AS_OF)
    assert len(observation.result.hits) == len(observation.candidates) == 1
    assert len(scorer.inputs[0][1]) == 1
    assert "scenario_id" not in scorer.inputs[0][1][0]


@pytest.mark.parametrize("scores", [[], [math.nan], [math.inf], [True], ["1"], [1.0, 1.0]])
def test_invalid_model_outputs_raise_instead_of_becoming_abstentions(scores):
    class InvalidScorer:
        spec = TEST_SPEC

        def score_pairs(self, query, documents):
            return scores

    retriever = EvidenceRetriever(create_retriever((reference("a", "Status reference."),)), InvalidScorer(), 0.0)
    with pytest.raises(ValueError):
        retriever.search("status", context=CONTEXT, as_of=AS_OF)


def test_model_failure_propagates_instead_of_returning_an_empty_success():
    class FailedScorer:
        spec = TEST_SPEC

        def score_pairs(self, query, documents):
            raise OSError("fixture download failure")

    retriever = EvidenceRetriever(create_retriever((reference("a", "Status reference."),)), FailedScorer(), 0.0)
    with pytest.raises(OSError):
        retriever.search("status", context=CONTEXT, as_of=AS_OF)


def test_successful_measurement_accounts_all_search_stages():
    document = reference("a", "Status reference.")
    observation = EvidenceRetriever(
        create_retriever((document,)), FixtureScorer({document.text: 1.0}), 0.0,
    ).search_with_evidence("status", context=CONTEXT, as_of=AS_OF)
    assert observation.total_seconds == pytest.approx(
        observation.ranking_seconds + observation.scoring_seconds + observation.rendering_seconds,
    )
    assert min(observation.ranking_seconds, observation.scoring_seconds, observation.rendering_seconds) >= 0
    assert observation.support_scores == (1.0,)


def test_registration_is_detached_reproducible_and_has_no_gold():
    document = reference("a", "Status reference.")
    base = create_retriever((document,))
    retriever = EvidenceRetriever(base, FixtureScorer({document.text: 1.0}), 0.0)
    record = retriever.registration()
    assert record["base_index_sha256"] == base.index_sha256
    assert record["support"]["backend"] == "synthetic_test_double"
    assert "answerable" not in json.dumps(record)
    assert "relevant_documents" not in json.dumps(record)
    record["support"]["revision"] = "changed"
    assert retriever.registration()["support"]["revision"] == "fixture-001"
    assert replace(retriever, minimum_support=1.0).index_sha256 != retriever.index_sha256
    assert replace(retriever, candidate_limit=6).index_sha256 != retriever.index_sha256
    assert base.registration()["retrieval"]["algorithm"] == "bm25"


@pytest.mark.parametrize("changes", [{"minimum_support": True}, {"minimum_support": math.nan},
                                     {"candidate_limit": 0}, {"candidate_limit": True}])
def test_invalid_support_configuration_is_rejected(changes):
    document = reference("a", "Status reference.")
    fields = {"minimum_support": 0.0, **changes}
    with pytest.raises(ValueError):
        EvidenceRetriever(create_retriever((document,)), FixtureScorer({document.text: 1.0}), **fields)


def test_real_scorer_pins_cpu_asset_identity_and_only_sends_public_pairs(tmp_path, monkeypatch):
    calls = []
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "model.safetensors").write_bytes(b"fixture weights are not executed")
    (snapshot / "config.json").write_text("{}", encoding="utf-8")

    class Rows(list):
        def tolist(self):
            return list(self)

    class Model:
        config = SimpleNamespace(num_labels=1)

        def __init__(self, path, **kwargs):
            calls.append(("constructor", path, kwargs))

        def float(self):
            return self

        def predict(self, pairs, **kwargs):
            calls.append(("pairs", pairs, kwargs))
            return Rows([2.0 for _ in pairs])

    def download(model_id, **kwargs):
        calls.append(("download", model_id, kwargs))
        return str(snapshot)

    hub = ModuleType("huggingface_hub")
    hub.snapshot_download = download
    sbert = ModuleType("sentence_transformers")
    sbert.CrossEncoder = Model
    torch = ModuleType("torch")
    torch.nn = SimpleNamespace(Identity=lambda: "fixture-identity")
    for name, module in (("huggingface_hub", hub), ("sentence_transformers", sbert), ("torch", torch)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr("wll.evidence_retrieval.version", CROSS_ENCODER_SPEC.package_versions.__getitem__)
    scorer = CrossEncoderSupportScorer(asset_directory=tmp_path / "assets")
    assert scorer.score_pairs("What is the status?", ["Status reference."]) == [2.0]
    assert scorer.score_pairs("Second public query", ["Second public reference."]) == [2.0]
    downloads = [call for call in calls if call[0] == "download"]
    assert len(downloads) == 1
    assert downloads[0][1] == CROSS_ENCODER_SPEC.model_id
    assert downloads[0][2]["revision"] == CROSS_ENCODER_SPEC.revision
    assert downloads[0][2]["token"] is False
    assert "model.safetensors" in downloads[0][2]["allow_patterns"]
    constructor = next(call for call in calls if call[0] == "constructor")
    assert constructor[2]["device"] == "cpu"
    assert constructor[2]["trust_remote_code"] is False
    assert constructor[2]["local_files_only"] is True
    assert constructor[2]["model_kwargs"] == {"use_safetensors": True}
    assert constructor[2]["activation_fn"] == "fixture-identity"
    assert next(call for call in calls if call[0] == "pairs")[1] == [
        ("What is the status?", "Status reference."),
    ]
    costs = scorer.preparation_costs
    assert costs["preparation_attempts"] == 1
    assert costs["asset_payload_bytes"] == sum(path.stat().st_size for path in snapshot.iterdir())
    assert all(costs[name] >= 0 for name in ("optional_import_seconds", "download_seconds", "model_load_seconds"))
    costs["preparation_attempts"] = 99
    assert scorer.preparation_costs["preparation_attempts"] == 1


def test_failed_model_preparation_keeps_cost_and_can_retry(tmp_path, monkeypatch):
    hub = ModuleType("huggingface_hub")

    def download(*args, **kwargs):
        raise OSError("fixture transport failure")

    hub.snapshot_download = download
    sbert = ModuleType("sentence_transformers")
    sbert.CrossEncoder = object
    torch = ModuleType("torch")
    torch.nn = SimpleNamespace(Identity=object)
    for name, module in (("huggingface_hub", hub), ("sentence_transformers", sbert), ("torch", torch)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr("wll.evidence_retrieval.version", CROSS_ENCODER_SPEC.package_versions.__getitem__)
    scorer = CrossEncoderSupportScorer(asset_directory=tmp_path / "assets")
    for attempt in (1, 2):
        with pytest.raises(OSError):
            scorer.score_pairs("Public query", ["Public reference."])
        costs = scorer.preparation_costs
        assert costs["preparation_attempts"] == attempt
        assert costs["download_seconds"] > 0
        assert costs["optional_import_seconds"] >= 0
        assert costs["model_load_seconds"] == 0
        assert costs["asset_payload_bytes"] is None
