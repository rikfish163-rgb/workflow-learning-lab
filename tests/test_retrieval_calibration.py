import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest

from wll.document_retrieval import BM25Index, Document
from wll.protocol import fingerprint
from wll.retrieval_calibration import freeze_calibration, main, run_calibration
from wll.vector_retrieval import BGE_SPEC, DocumentRetriever, EmbeddingSpec, build_vector_cache

ROOT = Path(__file__).resolve().parents[1]
TRAINING_QUERIES = ROOT / "data/ticket-retrieval-training-queries.json"
TRAINING_DOCUMENTS = ROOT / "data/ticket-retrieval-training-documents.json"
CONTEXT = {"product": "ticketdesk", "api_version": "v1"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, record):
    path.write_text(json.dumps(record), encoding="utf-8")


def reference_record(doc_id, text):
    return {
        "doc_id": doc_id, "source": f"synthetic://ticketdesk/public-tool-schema/{doc_id}",
        "version": "1.0", "text": text, "content_kind": "synthetic_product_documentation",
        "applies_when": dict(CONTEXT), "valid_from": "2026-01-01", "expires_at": "2027-01-01",
    }


def documents_from_record(record):
    return tuple(Document(**{
        **item, "valid_from": date.fromisoformat(item["valid_from"]),
        "expires_at": date.fromisoformat(item["expires_at"]) if item["expires_at"] else None,
    }) for item in record["documents"])


def query_record(query_id, text, relevant=()):
    return {
        "query_id": query_id, "scenario_id": "public-schema-required_parameters",
        "family": "required_parameters", "role": (
            "threshold_calibration_answerable" if relevant else "threshold_calibration_unanswerable"
        ),
        "query": text, "context": dict(CONTEXT), "as_of": "2026-11-23",
        "sources": None, "versions": None, "answerable": bool(relevant),
        "relevant_documents": [[doc_id, "1.0"] for doc_id in relevant],
    }


@pytest.fixture
def training_files(tmp_path):
    corpus = {
        "schema_version": 1, "corpus_id": "ticket-public-tool-schema-retrieval-training-001",
        "documents": [
            reference_record("train-schema-alpha", "alpha required input field."),
            reference_record("train-schema-beta", "beta optional input field."),
        ],
    }
    queries = read_json(TRAINING_QUERIES)
    queries["query_set_id"] = "synthetic-harness-training-calibration"
    queries["queries"] = [
        query_record("train-answerable", "Which alpha input field is required?", ("train-schema-alpha",)),
        query_record("train-unanswerable", "Which alpha input field has warranty coverage?"),
    ]
    queries["partition"]["answerable_families"] = ["required_parameters"]
    queries["corpus_sha256"] = BM25Index(documents_from_record(corpus)).registration()["corpus_sha256"]
    documents_path = tmp_path / "documents.json"
    queries_path = tmp_path / "queries.json"
    write_json(documents_path, corpus)
    write_json(queries_path, queries)
    return documents_path, queries_path


class HarnessEncoder:
    """Synthetic unit vectors exercise the harness, not BGE or LLM quality."""

    spec = EmbeddingSpec(
        backend="synthetic_test_double", model_id="synthetic://calibration/harness",
        revision="fixture-001", dimensions=2,
    )

    def __init__(self, *, fail_query=None, fail_documents=False):
        self.document_inputs = []
        self.query_inputs = []
        self.fail_query = fail_query
        self.fail_documents = fail_documents

    def encode_documents(self, texts):
        self.document_inputs.append(tuple(texts))
        if self.fail_documents:
            raise RuntimeError("synthetic document encoding failure")
        return [(0.8, 0.6) if text.startswith("alpha") else (-1.0, 0.0) for text in texts]

    def encode_query(self, query):
        self.query_inputs.append(query)
        if self.fail_query and self.fail_query in query:
            raise OSError("synthetic query transport failure")
        return (0.0, 1.0) if "warranty" in query else (1.0, 0.0)


def frozen_harness_plan(training_files, tmp_path, *, threshold="min_query_score", encoder=None):
    encoder = encoder if encoder is not None else HarnessEncoder()
    plan_path = tmp_path / "frozen-plan.json"
    freeze_calibration(*training_files, plan_path, threshold=threshold, embedding_spec=encoder.spec)
    return plan_path, encoder


def run_harness(training_files, tmp_path, *, threshold="min_query_score", encoder=None):
    plan_path, encoder = frozen_harness_plan(
        training_files, tmp_path, threshold=threshold, encoder=encoder,
    )
    output_dir = tmp_path / "run"
    report = run_calibration(
        *training_files, plan_path, cache_path=tmp_path / "vectors.json",
        output_dir=output_dir, encoder=encoder,
    )
    return report, output_dir, encoder


def test_freeze_binds_real_training_membership_roles_sources_seed_and_default_dense_protocol(tmp_path):
    path = tmp_path / "default-plan.json"
    plan = freeze_calibration(TRAINING_DOCUMENTS, TRAINING_QUERIES, path)
    assert read_json(path) == plan
    registration = plan["training_set"]
    assert registration["split"] == "training"
    assert registration["corpus_role"] == "public_tool_schema_training_references"
    assert registration["query_role"] == "training_threshold_calibration"
    assert registration["seed"] == 0
    assert registration["query_set_sha256"] == fingerprint(read_json(TRAINING_QUERIES))
    assert len(registration["query_ids"]) == 40
    assert registration["answerable_query_count"] == 32
    assert registration["unanswerable_query_count"] == 8
    assert plan["embedding"] == BGE_SPEC.registration()
    assert plan["protocol"]["base_config"]["min_query_score"] == 0.032
    assert plan["protocol"]["candidates"] == [index / 1000 for index in range(1001)]
    assert plan["protocol"]["selection_order"][-1] == "maximize_minimum_dense_score"
    assert plan["registration_sha256"] == fingerprint({
        name: value for name, value in plan.items() if name != "registration_sha256"
    })


def test_function_flow_uses_frozen_query_grid_and_preserves_all_outcomes(training_files, tmp_path):
    report, output_dir, encoder = run_harness(training_files, tmp_path)
    assert report["measurement_kind"] == "harness_only_synthetic_training_threshold_calibration"
    assert report["run_outcome"] == "completed"
    assert report["selection"]["status"] == "selected"
    assert report["selection"]["selected_value"] == 0.032
    assert len(report["candidates"]) == 34
    assert [row["value"] for row in report["candidates"]] == [index / 1000 for index in range(34)]
    assert report["selection"]["qualifying_candidate_count"] == 33
    assert report["candidates"][-1]["evaluation"]["answerable"]["support_at_k"]["5"] == 0.0
    assert not report["candidates"][-1]["qualifies"]
    assert report["baseline"]["answerable"]["query_count"] == 1
    assert report["baseline"]["unanswerable"]["query_count"] == 1
    assert all("development_set" not in row["evaluation"] for row in report["candidates"])
    assert report["baseline"]["training_set"]["split"] == "training"
    assert read_json(output_dir / "report.json") == report
    selected = read_json(output_dir / "selected-config.json")
    assert selected["selection"] == report["selection"]
    assert selected["retrieval_config"]["min_query_score"] == 0.032
    assert selected["retrieval_config"]["minimum_dense_score"] is None
    assert selected["retriever"]["retrieval"]["min_query_score"] == 0.032
    assert selected["registration_sha256"] == report["registration"]["registration_sha256"]
    assert selected["measurement_kind"].startswith("harness_only_")
    assert report["costs"]["query_count"] == 70
    assert report["costs"]["successful_retrievals"] == 70
    assert report["costs"]["retrieval_errors"] == 0
    assert report["costs"]["embedding"]["document_encoding_calls"] == 1
    assert report["costs"]["embedding"]["query_encoding_calls"] == len(encoder.query_inputs) == 2
    assert report["costs"]["embedding"]["cached_query_vector_lookups"] == 68
    assert report["costs"]["llm_calls"] == report["costs"]["gpu_calls"] == 0
    assert report["costs"]["generation_seconds"] == 0.0
    assert all(value >= 0 for value in report["timings_seconds"].values())


def test_dense_grid_requires_coverage_then_maximizes_abstention_then_larger_floor(
    training_files, tmp_path,
):
    report, output_dir, _ = run_harness(training_files, tmp_path, threshold="minimum_dense_score")
    assert report["selection"]["selected_value"] == 0.8
    assert report["selection"]["qualifying_candidate_count"] == 801
    assert report["selection"]["retrieval_config"]["min_query_score"] == 0.032
    assert report["selection"]["retrieval_config"]["minimum_dense_score"] == 0.8
    by_value = {row["value"]: row for row in report["candidates"]}
    assert by_value[0.6]["evaluation"]["unanswerable"]["abstention_count"] == 0
    assert by_value[0.601]["evaluation"]["unanswerable"]["abstention_count"] == 1
    assert by_value[0.8]["qualifies"]
    assert not by_value[0.801]["qualifies"]
    assert report["costs"]["query_count"] == 2004
    assert report["costs"]["embedding"]["query_encoding_calls"] == 2
    assert read_json(output_dir / "selected-config.json")["retrieval_config"]["minimum_dense_score"] == 0.8


def test_recall_gate_rejects_partial_gold_support(training_files, tmp_path):
    documents_path, queries_path = training_files
    corpus = read_json(documents_path)
    corpus["documents"][1]["text"] = "beta " + "oversized citation " * 1000
    write_json(documents_path, corpus)
    queries = read_json(queries_path)
    queries["corpus_sha256"] = BM25Index(documents_from_record(corpus)).registration()["corpus_sha256"]
    queries["queries"][0]["relevant_documents"].append(["train-schema-beta", "1.0"])
    write_json(queries_path, queries)
    report, output_dir, _ = run_harness(training_files, tmp_path)
    assert report["baseline"]["answerable"]["support_at_k"]["5"] == 1.0
    assert report["baseline"]["answerable"]["recall_at_k"]["5"] == 0.5
    assert report["selection"]["status"] == "selection_failed"
    assert report["selection"]["qualifying_candidate_count"] == 0
    assert len(report["candidates"]) == 34
    assert not (output_dir / "selected-config.json").exists()


def test_no_feasible_candidate_has_receipt_and_no_selected_artifact(training_files, tmp_path):
    documents_path, queries_path = training_files
    corpus = read_json(documents_path)
    corpus["documents"][0]["text"] = "alpha " + "oversized citation " * 1000
    write_json(documents_path, corpus)
    queries = read_json(queries_path)
    queries["corpus_sha256"] = BM25Index(documents_from_record(corpus)).registration()["corpus_sha256"]
    write_json(queries_path, queries)
    report, output_dir, _ = run_harness(training_files, tmp_path)
    assert report["selection"]["status"] == "selection_failed"
    assert report["selection"]["selected_value"] is None
    assert report["selection"]["reason"] == "no_candidate_preserves_answerable_coverage"
    assert report["costs"]["measured_candidates"] == 34
    assert report["costs"]["unattempted_candidates"] == 0
    assert report["costs"]["query_count"] == 70
    assert not (output_dir / "selected-config.json").exists()
    assert read_json(output_dir / "report.json") == report


@pytest.mark.parametrize("failed_query", ["required?", "warranty"])
def test_failed_queries_remain_in_denominators_without_abstention_credit(
    training_files, tmp_path, failed_query,
):
    report, output_dir, encoder = run_harness(
        training_files, tmp_path, encoder=HarnessEncoder(fail_query=failed_query),
    )
    assert report["run_outcome"] == "completed_with_retrieval_errors"
    assert report["costs"]["retrieval_errors"] == 35
    assert report["costs"]["query_count"] == 70
    assert report["costs"]["embedding"]["failed_query_encoding_calls"] == 1
    assert report["costs"]["embedding"]["cached_query_error_lookups"] == 34
    assert len(encoder.query_inputs) == 2
    selected_cohort = "answerable" if failed_query == "required?" else "unanswerable"
    for evaluation in [report["baseline"], *(row["evaluation"] for row in report["candidates"])]:
        assert evaluation[selected_cohort]["query_count"] == 1
        assert evaluation[selected_cohort]["retrieval_errors"] == 1
        assert evaluation[selected_cohort]["abstention_count"] == 0
        row = next(row for row in evaluation["queries"] if row["status"] == "retrieval_error")
        assert row["abstained"] is None
        assert row["reciprocal_rank"] == 0.0
        assert row["retrieval_seconds"] >= 0
    if selected_cohort == "answerable":
        assert report["selection"]["status"] == "selection_failed"
        assert not (output_dir / "selected-config.json").exists()
    else:
        assert report["selection"]["status"] == "selected"
        selected = read_json(output_dir / "selected-config.json")
        assert selected["run_outcome"] == "completed_with_retrieval_errors"
        assert selected["unanswerable"]["abstention_rate"] == 0.0


def test_admitted_setup_failure_records_failed_work_and_unattempted_candidates(training_files, tmp_path):
    report, output_dir, encoder = run_harness(
        training_files, tmp_path, encoder=HarnessEncoder(fail_documents=True),
    )
    assert report["run_outcome"] == "infrastructure_error"
    assert report["infrastructure_error"]["error_type"] == "RuntimeError"
    assert report["selection"]["reason"] == "incomplete_candidate_grid"
    assert report["costs"]["measured_candidates"] == 0
    assert report["costs"]["unattempted_candidates"] == 34
    assert report["costs"]["baseline_evaluations"] == 0
    assert report["costs"]["embedding"]["failed_document_encoding_calls"] == 1
    assert report["costs"]["query_count"] == 0
    assert encoder.query_inputs == []
    assert read_json(output_dir / "report.json") == report
    assert not (output_dir / "selected-config.json").exists()


@pytest.mark.parametrize("filters", [
    {"context": {"product": "other", "api_version": "v1"}},
    {"as_of": "2027-01-01"},
    {"sources": []},
    {"versions": ["2.0"]},
])
def test_filtered_negatives_are_admitted_without_encoding_and_exact_filters_are_forwarded(
    training_files, tmp_path, monkeypatch, filters,
):
    documents_path, queries_path = training_files
    queries = read_json(queries_path)
    filtered = query_record("train-filtered", "Filtered alpha reference")
    filtered.update(filters)
    queries["queries"].append(filtered)
    write_json(queries_path, queries)
    search_inputs = []
    original_search = DocumentRetriever.search

    def inspected_search(self, **inputs):
        search_inputs.append(inputs)
        return original_search(self, **inputs)

    monkeypatch.setattr(DocumentRetriever, "search", inspected_search)
    report, _, encoder = run_harness(training_files, tmp_path)
    assert encoder.document_inputs == [("alpha required input field.", "beta optional input field.")]
    assert set(encoder.query_inputs) == {item["query"] for item in queries["queries"][:2]}
    assert len(search_inputs) == report["costs"]["query_count"] == 105
    assert all(set(inputs) == {"query", "context", "as_of", "sources", "versions"} for inputs in search_inputs)
    forwarded = next(inputs for inputs in search_inputs if inputs["query"] == filtered["query"])
    assert forwarded["context"] == filtered["context"]
    assert forwarded["as_of"] == date.fromisoformat(filtered["as_of"])
    assert forwarded["sources"] == (tuple(filtered["sources"]) if filtered["sources"] is not None else None)
    assert forwarded["versions"] == (tuple(filtered["versions"]) if filtered["versions"] is not None else None)
    for evaluation in [report["baseline"], *(row["evaluation"] for row in report["candidates"])]:
        assert evaluation["unanswerable"]["query_count"] == 2
        filtered_row = next(row for row in evaluation["queries"] if row["query_id"] == "train-filtered")
        assert filtered_row["status"] == "ok"
        assert filtered_row["abstained"] is True
        assert filtered_row["token_count"] == filtered_row["character_count"] == 0


@pytest.mark.parametrize("changes", [
    {"split": "development"}, {"split": "test"}, {"split": "held_out"}, {"split": "train"},
    {"content_kind": "synthetic_development_queries"}, {"schema_version": True},
])
def test_non_training_roles_are_rejected_before_freeze(training_files, tmp_path, changes):
    _, queries_path = training_files
    queries = read_json(queries_path)
    queries.update(changes)
    write_json(queries_path, queries)
    path = tmp_path / "rejected-plan.json"
    with pytest.raises(ValueError, match="training"):
        freeze_calibration(*training_files, path)
    assert not path.exists()


@pytest.mark.parametrize("field,value", [
    ("corpus_role", "development_references"), ("query_role", "frozen_evaluation"),
    ("development_role", "threshold_calibration"),
])
def test_partition_roles_cannot_relabel_evaluation_as_training(training_files, tmp_path, field, value):
    _, queries_path = training_files
    queries = read_json(queries_path)
    queries["partition"][field] = value
    write_json(queries_path, queries)
    with pytest.raises(ValueError, match="partition roles"):
        freeze_calibration(*training_files, tmp_path / "plan.json")


@pytest.mark.parametrize("changes", [
    {"role": "development_evaluation"}, {"family": "pagination"},
    {"answerable": False}, {"relevant_documents": []}, {"relevant_documents": [["absent", "1.0"]]},
    {"relevant_documents": ["not-an-array"]}, {"relevant_documents": [["train-schema-alpha", "1.0"]] * 2},
    {"as_of": "invalid-date"}, {"as_of": None}, {"context": None},
    {"sources": []}, {"versions": ["2.0"]}, {"sources": "not-an-array"},
    {"test_feedback": "not training input"},
])
def test_bad_query_and_gold_inputs_are_rejected_before_search(training_files, tmp_path, changes):
    _, queries_path = training_files
    queries = read_json(queries_path)
    queries["queries"][0].update(changes)
    write_json(queries_path, queries)
    with pytest.raises(ValueError):
        freeze_calibration(*training_files, tmp_path / "plan.json")
    assert not (tmp_path / "plan.json").exists()


@pytest.mark.parametrize("failure", ["source_hash", "corpus_hash", "protocol_grid", "seed", "duplicate_id", "empty", "only_positive", "only_negative"])
def test_input_identity_protocol_and_denominators_are_required(training_files, tmp_path, failure):
    _, queries_path = training_files
    queries = read_json(queries_path)
    if failure == "source_hash":
        queries["source"]["public_schema_sha256"] = "0" * 64
    elif failure == "corpus_hash":
        queries["corpus_sha256"] = "0" * 64
    elif failure == "protocol_grid":
        queries["protocol"]["candidate_min_query_scores"] = [0.032]
    elif failure == "seed":
        queries["seed"] = 1
    elif failure == "duplicate_id":
        queries["queries"][1]["query_id"] = queries["queries"][0]["query_id"]
    elif failure == "empty":
        queries["queries"] = []
    else:
        queries["queries"] = [queries["queries"][0 if failure == "only_positive" else 1]]
    write_json(queries_path, queries)
    with pytest.raises(ValueError):
        freeze_calibration(*training_files, tmp_path / "plan.json")


@pytest.mark.parametrize("failure", ["development_id", "extra_label", "bad_date"])
def test_non_training_or_evaluation_shaped_corpus_is_rejected(training_files, tmp_path, failure):
    documents_path, _ = training_files
    corpus = read_json(documents_path)
    if failure == "development_id":
        corpus["corpus_id"] = "ticket-retrieval-development-corpus"
    elif failure == "extra_label":
        corpus["documents"][0]["relevant_documents"] = []
    else:
        corpus["documents"][0]["valid_from"] = "invalid-date"
    write_json(documents_path, corpus)
    with pytest.raises(ValueError):
        freeze_calibration(*training_files, tmp_path / "plan.json")


@pytest.mark.parametrize("drift", ["query_text", "gold", "split", "protocol", "plan_hash", "rehashed_grid"])
def test_run_rejects_frozen_input_or_plan_drift_before_encoder_setup(training_files, tmp_path, drift):
    plan_path, encoder = frozen_harness_plan(training_files, tmp_path)
    _, queries_path = training_files
    if drift in ("query_text", "gold", "split"):
        queries = read_json(queries_path)
        if drift == "query_text":
            queries["queries"][0]["query"] += " Changed after freeze."
        elif drift == "gold":
            queries["queries"][0]["relevant_documents"] = [["train-schema-beta", "1.0"]]
        else:
            queries["split"] = "development"
        write_json(queries_path, queries)
    else:
        plan = read_json(plan_path)
        if drift == "plan_hash":
            plan["registration_sha256"] = "0" * 64
        else:
            plan["protocol"]["candidates"] = [0.032]
            if drift == "rehashed_grid":
                plan["registration_sha256"] = fingerprint({
                    name: value for name, value in plan.items() if name != "registration_sha256"
                })
        write_json(plan_path, plan)
    with pytest.raises(ValueError):
        run_calibration(
            *training_files, plan_path, cache_path=tmp_path / "vectors.json",
            output_dir=tmp_path / "rejected-run", encoder=encoder,
        )
    assert encoder.document_inputs == encoder.query_inputs == []
    assert not (tmp_path / "vectors.json").exists()
    assert not (tmp_path / "rejected-run").exists()


@pytest.mark.parametrize("missing", ["documents", "queries", "registration"])
def test_missing_inputs_are_reported_without_encoding(training_files, tmp_path, missing):
    plan_path, encoder = frozen_harness_plan(training_files, tmp_path)
    paths = [*training_files, plan_path]
    paths[("documents", "queries", "registration").index(missing)] = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError):
        run_calibration(
            *paths, cache_path=tmp_path / "vectors.json", output_dir=tmp_path / "run", encoder=encoder,
        )
    assert encoder.document_inputs == encoder.query_inputs == []


@pytest.mark.parametrize("target", ["queries", "registration"])
def test_malformed_json_is_an_input_error(training_files, tmp_path, target):
    plan_path, encoder = frozen_harness_plan(training_files, tmp_path)
    path = training_files[1] if target == "queries" else plan_path
    path.write_text("{broken", encoding="utf-8")
    with pytest.raises(ValueError):
        run_calibration(
            *training_files, plan_path, cache_path=tmp_path / "vectors.json",
            output_dir=tmp_path / "run", encoder=encoder,
        )
    assert encoder.document_inputs == encoder.query_inputs == []


def test_matching_vector_cache_is_reused_for_independent_reproduction(training_files, tmp_path):
    plan_path, encoder = frozen_harness_plan(training_files, tmp_path)
    cache_path = tmp_path / "vectors.json"
    first = run_calibration(
        *training_files, plan_path, cache_path=cache_path, output_dir=tmp_path / "first", encoder=encoder,
    )
    cache_bytes = cache_path.read_bytes()
    second_encoder = HarnessEncoder()
    second = run_calibration(
        *training_files, plan_path, cache_path=cache_path,
        output_dir=tmp_path / "second", encoder=second_encoder,
    )
    assert cache_path.read_bytes() == cache_bytes
    assert second_encoder.document_inputs == []
    assert len(second_encoder.query_inputs) == 2
    assert second["costs"]["embedding"]["document_encoding_calls"] == 0
    assert first["selection"] == second["selection"]
    assert [row["evaluation"]["answerable"] for row in first["candidates"]] == [
        row["evaluation"]["answerable"] for row in second["candidates"]
    ]


def test_corrupt_cache_is_preserved_and_has_infrastructure_receipt(training_files, tmp_path):
    plan_path, encoder = frozen_harness_plan(training_files, tmp_path)
    corpus = read_json(training_files[0])
    cache_path = tmp_path / "vectors.json"
    build_vector_cache(documents_from_record(corpus), cache_path, encoder=encoder)
    cache = read_json(cache_path)
    cache["cache_sha256"] = "0" * 64
    write_json(cache_path, cache)
    cache_bytes = cache_path.read_bytes()
    encoder = HarnessEncoder()
    report = run_calibration(
        *training_files, plan_path, cache_path=cache_path, output_dir=tmp_path / "run", encoder=encoder,
    )
    assert report["run_outcome"] == "infrastructure_error"
    assert "integrity mismatch" in report["infrastructure_error"]["error"]
    assert report["costs"]["unattempted_candidates"] == 34
    assert encoder.document_inputs == encoder.query_inputs == []
    assert cache_path.read_bytes() == cache_bytes


def test_frozen_encoder_mismatch_has_receipt_without_encoding(training_files, tmp_path):
    plan_path, _ = frozen_harness_plan(training_files, tmp_path)
    encoder = HarnessEncoder()
    encoder.spec = EmbeddingSpec(
        backend="synthetic_test_double", model_id="synthetic://calibration/drift",
        revision="fixture-002", dimensions=2,
    )
    report = run_calibration(
        *training_files, plan_path, cache_path=tmp_path / "vectors.json",
        output_dir=tmp_path / "run", encoder=encoder,
    )
    assert report["run_outcome"] == "infrastructure_error"
    assert "encoder identity mismatch" in report["infrastructure_error"]["error"]
    assert encoder.document_inputs == encoder.query_inputs == []


def test_frozen_artifacts_and_existing_run_directories_are_never_overwritten(training_files, tmp_path):
    plan_path, encoder = frozen_harness_plan(training_files, tmp_path)
    previous = plan_path.read_bytes()
    with pytest.raises(FileExistsError):
        freeze_calibration(*training_files, plan_path, embedding_spec=encoder.spec)
    assert plan_path.read_bytes() == previous
    output_dir = tmp_path / "existing"
    output_dir.mkdir()
    marker = output_dir / "report.json"
    marker.write_text("keep previous results", encoding="utf-8")
    with pytest.raises(FileExistsError):
        run_calibration(
            *training_files, plan_path, cache_path=tmp_path / "vectors.json",
            output_dir=output_dir, encoder=encoder,
        )
    assert marker.read_text(encoding="utf-8") == "keep previous results"
    assert encoder.document_inputs == encoder.query_inputs == []


def test_report_publication_failure_cannot_publish_a_selected_configuration(
    training_files, tmp_path, monkeypatch,
):
    plan_path, encoder = frozen_harness_plan(training_files, tmp_path)

    def reject_publication(path, record):
        assert path.name == "report.json"
        raise OSError("synthetic receipt publication failure")

    monkeypatch.setattr("wll.retrieval_calibration._write_once", reject_publication)
    output_dir = tmp_path / "failed-publication"
    with pytest.raises(OSError, match="receipt publication failure"):
        run_calibration(
            *training_files, plan_path, cache_path=tmp_path / "vectors.json",
            output_dir=output_dir, encoder=encoder,
        )
    assert not (output_dir / "selected-config.json").exists()
    assert len(encoder.query_inputs) == 2


def test_normal_module_freeze_cli_needs_no_embedding_dependencies(training_files, tmp_path):
    path = tmp_path / "cli-plan.json"
    completed = subprocess.run([
        sys.executable, "-m", "wll.retrieval_calibration", "freeze",
        "--documents", str(training_files[0]), "--queries", str(training_files[1]),
        "--output", str(path), "--threshold", "min_query_score",
    ], cwd=ROOT, capture_output=True, text=True, check=False)
    assert completed.returncode == 0, completed.stderr
    assert json.loads(completed.stdout) == read_json(path)
    assert read_json(path)["embedding"] == BGE_SPEC.registration()
    assert read_json(path)["protocol"]["threshold"] == "min_query_score"


@pytest.mark.parametrize("failure", [None, "positive", "negative", "setup"])
def test_normal_run_cli_returns_selection_and_infrastructure_exit_codes(
    training_files, tmp_path, monkeypatch, capsys, failure,
):
    encoder = HarnessEncoder(
        fail_query="required?" if failure == "positive" else ("warranty" if failure == "negative" else None),
        fail_documents=failure == "setup",
    )
    plan_path, _ = frozen_harness_plan(training_files, tmp_path, encoder=encoder)
    monkeypatch.setattr("wll.retrieval_calibration.BGEEncoder", lambda: encoder)
    code = main([
        "run", "--documents", str(training_files[0]), "--queries", str(training_files[1]),
        "--registration", str(plan_path), "--cache", str(tmp_path / "vectors.json"),
        "--output-dir", str(tmp_path / "cli-run"),
    ])
    report = json.loads(capsys.readouterr().out)
    assert code == (0 if failure is None else 1)
    assert read_json(tmp_path / "cli-run" / "report.json") == report
    assert report["registration"]["training_set"]["split"] == "training"
    assert report["selection"]["status"] == (
        "selection_failed" if failure in ("positive", "setup") else "selected"
    )


def test_cli_bad_inputs_use_argparse_error(training_files, tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        main([
            "freeze", "--documents", str(training_files[0]), "--queries", str(tmp_path / "missing.json"),
            "--output", str(tmp_path / "plan.json"),
        ])
    assert error.value.code == 2
    assert "error:" in capsys.readouterr().err
    assert not (tmp_path / "plan.json").exists()
