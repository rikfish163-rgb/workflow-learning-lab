import hashlib
import json
import math
from dataclasses import FrozenInstanceError, replace
from datetime import date, datetime

import pytest

from wll.document_retrieval import (
    SYNTHETIC_PRODUCT_DOCUMENTS,
    BM25Index,
    Document,
    tokenize,
)

AS_OF = date(2026, 11, 21)
PRODUCT_CONTEXT = {"product": "ticketdesk", "api_version": "v1"}


def product_document(doc_id, reference_text, **changes):
    """Only synthetic, task-independent product reference fixtures."""
    fields = {
        "doc_id": doc_id,
        "source": f"synthetic://ticketdesk/product-reference/{doc_id}",
        "version": "1.0",
        "text": reference_text,
        "content_kind": "synthetic_product_documentation",
        "applies_when": PRODUCT_CONTEXT,
        "valid_from": date(2026, 1, 1),
        "expires_at": date(2027, 1, 1),
    }
    fields.update(changes)
    return Document(**fields)


def test_chinese_segmentation_and_product_reference_retrieval():
    assert tokenize("工单API，ＴＩＣＫＥＴ_ID") == (
        "工", "单", "工单", "api", "ticket", "id",
    )
    documents = (
        product_document("refund", "合成产品工单台支持退款工单类别。退款工单包含金额和币种字段。"),
        product_document("account", "合成产品工单台支持账户查询。账户列表按创建时间排列。"),
    )
    result = BM25Index(documents).search("退款", context=PRODUCT_CONTEXT, as_of=AS_OF)
    assert [hit.doc_id for hit in result.hits] == ["refund"]
    assert result.hits[0].source == documents[0].source
    assert result.hits[0].version == "1.0"
    assert result.hits[0].quote == documents[0].text
    assert result.hits[0].score > 0


def test_english_is_casefolded_and_uses_whole_words():
    documents = (
        product_document("audit", "Audit logs record changes in TicketDesk."),
        product_document("auth", "Authentication credentials have a role."),
    )
    result = BM25Index(documents).search("ＡＵＤＩＴ", context=PRODUCT_CONTEXT, as_of=AS_OF)
    assert [hit.doc_id for hit in result.hits] == ["audit"]
    assert not BM25Index(documents).search("auth", context=PRODUCT_CONTEXT, as_of=AS_OF).hits


def test_synthetic_example_corpus_has_explicit_provenance_and_returns_citations():
    result = BM25Index(SYNTHETIC_PRODUCT_DOCUMENTS).search(
        "分页查询", context=PRODUCT_CONTEXT, as_of=AS_OF,
    )
    assert result.hits[0].doc_id == "ticketdesk-pagination"
    header, quote = result.context.split("\n", 1)
    metadata = json.loads(header)
    assert metadata == {
        "doc_id": result.hits[0].doc_id,
        "source": result.hits[0].source,
        "version": result.hits[0].version,
    }
    assert quote.startswith(result.hits[0].quote)
    assert all(
        document.content_kind == "synthetic_product_documentation"
        and document.source.startswith("synthetic://")
        for document in SYNTHETIC_PRODUCT_DOCUMENTS
    )


def test_stable_ties_and_registration_ignore_input_order():
    documents = (
        product_document("b", "Audit logs record changes."),
        product_document("a", "Audit logs record changes.", version="2.0"),
        product_document("a", "Audit logs record changes.", version="1.0"),
    )
    forward = BM25Index(documents)
    reverse = BM25Index(tuple(reversed(documents)))
    assert forward.registration() == reverse.registration()
    first = forward.search("audit", context=PRODUCT_CONTEXT, as_of=AS_OF)
    second = reverse.search("audit audit", context=PRODUCT_CONTEXT, as_of=AS_OF)
    assert first == second
    assert [(hit.doc_id, hit.version) for hit in first.hits] == [
        ("a", "1.0"), ("a", "2.0"), ("b", "1.0"),
    ]
    assert len({hit.score for hit in first.hits}) == 1


@pytest.mark.parametrize("query", ["", "!!!", "unmentionedterm", "火星"])
def test_zero_matches_have_empty_context(query):
    result = BM25Index(SYNTHETIC_PRODUCT_DOCUMENTS).search(
        query, context=PRODUCT_CONTEXT, as_of=AS_OF,
    )
    assert result.hits == ()
    assert result.context == ""
    assert result.token_count == result.character_count == 0


def test_empty_and_tokenless_corpora_do_not_divide_by_zero():
    for documents in ((), (product_document("punctuation", "!!!"),)):
        result = BM25Index(documents).search("audit", context=PRODUCT_CONTEXT, as_of=AS_OF)
        assert result.hits == ()


def test_conditions_require_all_keys_and_allow_extra_observations():
    documents = (
        product_document("scoped", "Audit logs record changes.", applies_when={
            "product": "ticketdesk", "edition": "enterprise",
        }),
        product_document("unconditional", "Audit logs record changes.", applies_when={}),
    )
    index = BM25Index(documents)
    partial = index.search("audit", context={"product": "ticketdesk"}, as_of=AS_OF)
    wrong = index.search(
        "audit", context={"product": "ticketdesk", "edition": "basic"}, as_of=AS_OF,
    )
    matching = index.search(
        "audit", context={"product": "ticketdesk", "edition": "enterprise", "locale": "zh"},
        as_of=AS_OF,
    )
    assert [hit.doc_id for hit in partial.hits] == ["unconditional"]
    assert partial == wrong
    assert [hit.doc_id for hit in matching.hits] == ["scoped", "unconditional"]


def test_expiry_is_exclusive_start_is_inclusive_and_open_ended_is_explicit():
    documents = (
        product_document("expired", "Audit logs record changes.", expires_at=AS_OF),
        product_document("future", "Audit logs record changes.", valid_from=date(2026, 12, 1)),
        product_document("current", "Audit logs record changes.", valid_from=AS_OF),
        product_document("open-ended", "Audit logs record changes.", expires_at=None),
    )
    index = BM25Index(documents)
    result = index.search("audit", context=PRODUCT_CONTEXT, as_of=AS_OF)
    assert [hit.doc_id for hit in result.hits] == ["current", "open-ended"]
    prior = index.search("audit", context=PRODUCT_CONTEXT, as_of=date(2026, 11, 20))
    assert [hit.doc_id for hit in prior.hits] == ["expired", "open-ended"]


def test_ineligible_documents_do_not_change_bm25_statistics():
    active = product_document("active", "Audit logs record changes.")
    excluded = (
        product_document("expired", "Audit audit audit.", expires_at=AS_OF),
        product_document("wrong-product", "Audit audit audit.", applies_when={"product": "other"}),
    )
    alone = BM25Index((active,)).search("audit", context=PRODUCT_CONTEXT, as_of=AS_OF)
    mixed = BM25Index((active, *excluded)).search("audit", context=PRODUCT_CONTEXT, as_of=AS_OF)
    assert mixed.hits == alone.hits
    assert alone.hits[0].score == pytest.approx(math.log1p(0.5 / 1.5))


def test_bm25_term_frequency_and_document_length_match_reference_formula():
    documents = (
        product_document("z", "Audit audit audit logs."),
        product_document("a", "Audit logs."),
    )
    index = BM25Index(documents)
    result = index.search("audit", context=PRODUCT_CONTEXT, as_of=AS_OF)
    idf = math.log1p(0.5 / 2.5)
    expected_repeated = idf * 3 * 2.2 / (3 + 1.2 * (0.25 + 0.75 * 4 / 3))
    expected_short = idf * 2.2 / (1 + 1.2 * (0.25 + 0.75 * 2 / 3))
    assert [hit.doc_id for hit in result.hits] == ["z", "a"]
    assert result.hits[0].score == pytest.approx(expected_repeated)
    assert result.hits[1].score == pytest.approx(expected_short)


@pytest.mark.parametrize("budget_name", ["max_chars", "max_tokens"])
def test_complete_citation_budget_is_exact_and_includes_headers(budget_name):
    document = product_document("audit", "Audit 日志。")
    full = BM25Index((document,)).search("audit", context=PRODUCT_CONTEXT, as_of=AS_OF)
    amount = full.character_count if budget_name == "max_chars" else full.token_count
    exact = BM25Index((document,), **{budget_name: amount}).search(
        "audit", context=PRODUCT_CONTEXT, as_of=AS_OF,
    )
    short = BM25Index((document,), **{budget_name: amount - 1}).search(
        "audit", context=PRODUCT_CONTEXT, as_of=AS_OF,
    )
    assert exact.hits == full.hits
    assert short.hits == ()
    assert full.token_count == len(full.context.encode("utf-8"))
    assert full.token_count > len(document.text.encode("utf-8"))
    assert full.character_count == len(full.context)


def test_multi_citation_budget_counts_separators_and_keeps_quotes_whole():
    documents = (
        product_document("a", "Audit logs record changes."),
        product_document("b", "Audit logs record changes."),
    )
    full = BM25Index(documents).search("audit", context=PRODUCT_CONTEXT, as_of=AS_OF)
    limited = BM25Index(documents, max_chars=full.character_count - 1).search(
        "audit", context=PRODUCT_CONTEXT, as_of=AS_OF,
    )
    assert len(full.hits) == 2
    assert len(limited.hits) == 1
    assert limited.hits[0].quote == documents[0].text
    assert "\n\n" in full.context


def test_oversized_high_ranked_citation_allows_next_document_to_fit():
    large = product_document("a", "Audit " * 80)
    small = product_document("b", "Audit logs record changes.")
    reference = BM25Index((small,)).search("audit", context=PRODUCT_CONTEXT, as_of=AS_OF)
    index = BM25Index(
        (large, small), max_tokens=reference.token_count, max_chars=reference.character_count,
    )
    result = index.search("audit", context=PRODUCT_CONTEXT, as_of=AS_OF)
    assert [hit.doc_id for hit in result.hits] == ["b"]
    assert result.context == reference.context


@pytest.mark.parametrize("budget_name", ["max_chars", "max_tokens"])
def test_zero_budget_returns_no_citations(budget_name):
    result = BM25Index(SYNTHETIC_PRODUCT_DOCUMENTS, **{budget_name: 0}).search(
        "audit", context=PRODUCT_CONTEXT, as_of=AS_OF,
    )
    assert result.hits == ()
    assert result.token_count == result.character_count == 0


def test_custom_token_counter_receives_complete_context_and_is_registered():
    seen = []

    def count_codepoints(text):
        seen.append(text)
        return len(text)

    document = product_document("audit", "Audit 日志。")
    index = BM25Index(
        (document,), count_tokens=count_codepoints, token_counter_id="synthetic-codepoint-v1",
    )
    result = index.search("audit", context=PRODUCT_CONTEXT, as_of=AS_OF)
    assert seen[-1] == result.context
    assert result.token_count == len(result.context)
    assert result.token_counter_id == "synthetic-codepoint-v1"
    assert index.registration()["context_budget"]["token_counter_id"] == result.token_counter_id
    limited = BM25Index(
        (document,), count_tokens=count_codepoints, token_counter_id="synthetic-codepoint-v1",
        max_tokens=result.token_count - 1,
    )
    assert not limited.search("audit", context=PRODUCT_CONTEXT, as_of=AS_OF).hits


def test_top_k_is_frozen_and_limits_accepted_citations():
    documents = tuple(product_document(str(i), "Audit logs record changes.") for i in range(3))
    index = BM25Index(documents, top_k=2)
    result = index.search("audit", context=PRODUCT_CONTEXT, as_of=AS_OF)
    assert [hit.doc_id for hit in result.hits] == ["0", "1"]
    assert index.registration()["retrieval"]["top_k"] == 2


def test_registration_binds_text_metadata_and_settings_and_refuses_overwrite(tmp_path):
    document = product_document("audit", "Audit logs record changes.")
    index = BM25Index((document,))
    registration = index.registration()
    path = tmp_path / "retrieval-index.json"
    index.write_registration(path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved == registration
    index.verify_registration(saved)
    assert saved["documents"][0]["content_sha256"] == hashlib.sha256(
        document.text.encode("utf-8"),
    ).hexdigest()
    assert "Audit logs record changes." not in path.read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        index.write_registration(path)
    changed_indexes = (
        BM25Index((replace(document, text="Audit logs record versions."),)),
        BM25Index((replace(document, source="synthetic://ticketdesk/reference/audit-v2"),)),
        BM25Index((replace(document, version="2.0"),)),
        BM25Index((replace(document, applies_when={"product": "other"}),)),
        BM25Index((replace(document, expires_at=None),)),
        BM25Index((document,), k1=1.5),
        BM25Index((document,), b=0.5),
        BM25Index((document,), max_tokens=1024),
        BM25Index((document,), max_chars=1024),
        BM25Index((document,), top_k=1),
    )
    for changed in changed_indexes:
        assert changed.index_sha256 != index.index_sha256
        with pytest.raises(ValueError, match="registration mismatch"):
            changed.verify_registration(saved)
    saved["tokenizer"]["version"] = "different"
    with pytest.raises(ValueError, match="registration mismatch"):
        index.verify_registration(saved)


def test_failed_registration_publish_is_retryable_without_partial_target(tmp_path, monkeypatch):
    index = BM25Index(SYNTHETIC_PRODUCT_DOCUMENTS)
    path = tmp_path / "retrieval-index.json"

    def failed_link(*args):
        raise OSError("simulated publication failure")

    monkeypatch.setattr("wll.document_retrieval.os.link", failed_link)
    with pytest.raises(OSError, match="publication failure"):
        index.write_registration(path)
    assert not path.exists()
    assert list(tmp_path.iterdir()) == []
    monkeypatch.undo()
    index.write_registration(path)
    index.verify_registration(json.loads(path.read_text(encoding="utf-8")))


def test_document_index_and_returned_registration_are_isolated_from_mutation():
    conditions = dict(PRODUCT_CONTEXT)
    document = product_document("audit", "Audit logs record changes.", applies_when=conditions)
    input_documents = [document]
    index = BM25Index(input_documents)
    original = index.registration()
    conditions["product"] = "changed"
    input_documents.clear()
    detached = index.registration()
    detached["documents"][0]["applies_when"]["product"] = "changed"
    assert index.registration() == original
    assert index.search("audit", context=PRODUCT_CONTEXT, as_of=AS_OF).hits
    with pytest.raises(TypeError):
        document.applies_when["product"] = "changed"
    with pytest.raises(FrozenInstanceError):
        index.max_tokens = 1


@pytest.mark.parametrize("content_kind", [
    "task_goal", "scorer", "test_feedback", "known_solution", "experience", "", None, [],
])
def test_non_product_material_kinds_are_rejected(content_kind):
    with pytest.raises(ValueError, match="content_kind"):
        product_document("audit", "Audit logs record changes.", content_kind=content_kind)


@pytest.mark.parametrize("changes", [
    {"source": ""},
    {"version": " "},
    {"text": ""},
    {"applies_when": {"product": True}},
    {"applies_when": {"": "ticketdesk"}},
    {"valid_from": "2026-01-01"},
    {"expires_at": datetime(2027, 1, 1)},
    {"expires_at": date(2026, 1, 1)},
])
def test_document_metadata_validation(changes):
    with pytest.raises(ValueError):
        product_document("audit", "Audit logs record changes.", **changes)


@pytest.mark.parametrize("settings", [
    {"k1": 0},
    {"k1": math.nan},
    {"b": math.inf},
    {"b": -0.1},
    {"b": 1.1},
    {"top_k": 0},
    {"top_k": True},
    {"max_tokens": -1},
    {"max_chars": 1.5},
    {"count_tokens": len},
    {"count_tokens": len, "token_counter_id": ""},
    {"count_tokens": lambda text: 1, "token_counter_id": "special-tokens"},
    {"count_tokens": lambda text: True, "token_counter_id": "boolean"},
])
def test_invalid_index_settings_are_rejected(settings):
    with pytest.raises(ValueError):
        BM25Index(SYNTHETIC_PRODUCT_DOCUMENTS, **settings)


def test_duplicate_versions_and_non_document_payloads_are_rejected():
    document = product_document("audit", "Audit logs record changes.")
    with pytest.raises(ValueError, match="duplicate"):
        BM25Index((document, replace(document, source="synthetic://other/reference")))
    with pytest.raises(ValueError, match="Document"):
        BM25Index(({"task_goal": "not a document"},))


def test_explicit_query_context_and_date_validation():
    index = BM25Index(SYNTHETIC_PRODUCT_DOCUMENTS)
    with pytest.raises(ValueError, match="string"):
        index.search(None, context=PRODUCT_CONTEXT, as_of=AS_OF)
    with pytest.raises(ValueError, match="context"):
        index.search("audit", context={"product": 1}, as_of=AS_OF)
    with pytest.raises(ValueError, match="explicit date"):
        index.search("audit", context=PRODUCT_CONTEXT, as_of="2026-11-21")


def test_invalid_nonempty_token_count_is_rejected_during_search():
    def invalid_count(text):
        return -1 if text else 0

    index = BM25Index(
        SYNTHETIC_PRODUCT_DOCUMENTS, count_tokens=invalid_count, token_counter_id="invalid-v1",
    )
    with pytest.raises(ValueError, match="nonnegative integer"):
        index.search("readback", context=PRODUCT_CONTEXT, as_of=AS_OF)
