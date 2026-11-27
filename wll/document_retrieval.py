"""Frozen BM25 retrieval over curated public or synthetic product documentation.

Each Document is a complete citation unit. Callers curate these units before
evaluation, excluding task goals, solutions, scorer material and test feedback.
Source labels record provenance and require that curation.

The document, registration and result contracts are the comparison boundary for
a future vector baseline. This module implements BM25 with stdlib dependencies.
"""

import hashlib
import json
import math
import os
import re
import tempfile
import unicodedata
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from types import MappingProxyType

from .protocol import fingerprint

_HAN_RANGES = (
    "\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    "\U00020000-\U0002fa1f\U00030000-\U000323af"
)
_TEXT_PARTS = re.compile(f"[{_HAN_RANGES}]+|[^{_HAN_RANGES}]+")
_HAN_RUN = re.compile(f"[{_HAN_RANGES}]+")
_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_DEFAULT_COUNTER_ID = "utf8_bytes_v1"
_DOCUMENT_KINDS = frozenset({
    "public_product_documentation",
    "synthetic_product_documentation",
})


def tokenize(text: str) -> tuple[str, ...]:
    """NFKC/casefold words and overlapping Han unigrams and bigrams.

    Han runs are separated from adjacent Latin identifiers. Punctuation,
    underscores and hyphens separate words. No stopword list is applied.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    normalized = unicodedata.normalize("NFKC", text).casefold()
    tokens = []
    for part in _TEXT_PARTS.findall(normalized):
        if _HAN_RUN.fullmatch(part):
            tokens.extend(part)
            tokens.extend(part[i:i + 2] for i in range(len(part) - 1))
        else:
            tokens.extend(_WORD.findall(part))
    return tuple(tokens)


def _utf8_byte_count(text: str) -> int:
    """Conservative byte budget for byte-based tokenizers, excluding scaffolds."""
    return len(text.encode("utf-8"))


@dataclass(frozen=True)
class Document:
    """Product reference with explicit provenance and observable applicability.

    Conditions are an AND of exact string matches against caller observations.
    An empty mapping explicitly means unconditional applicability. Validity is
    [valid_from, expires_at), measured in calendar dates. None explicitly denotes
    an open-ended expiry. A doc_id can have multiple distinct versions.
    """

    doc_id: str
    source: str
    version: str
    text: str
    content_kind: str
    applies_when: Mapping[str, str]
    valid_from: date
    expires_at: date | None

    def __post_init__(self):
        for name in ("doc_id", "source", "version", "text"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        if not isinstance(self.content_kind, str) or self.content_kind not in _DOCUMENT_KINDS:
            raise ValueError("content_kind must identify public or synthetic product documentation")
        if not isinstance(self.applies_when, Mapping) or any(
            not isinstance(key, str) or not key.strip()
            or not isinstance(value, str) or not value.strip()
            for key, value in self.applies_when.items()
        ):
            raise ValueError("applies_when must map nonempty strings to nonempty strings")
        if type(self.valid_from) is not date or (
            self.expires_at is not None and type(self.expires_at) is not date
        ):
            raise ValueError("validity requires date values")
        if self.expires_at is not None and self.expires_at <= self.valid_from:
            raise ValueError("expires_at must be later than valid_from")
        object.__setattr__(
            self, "applies_when", MappingProxyType(dict(sorted(self.applies_when.items())))
        )


@dataclass(frozen=True)
class RetrievalHit:
    doc_id: str
    source: str
    version: str
    quote: str
    score: float


@dataclass(frozen=True)
class RetrievalResult:
    hits: tuple[RetrievalHit, ...]
    context: str
    token_count: int
    character_count: int
    token_counter_id: str
    index_sha256: str


@dataclass(frozen=True)
class BM25Index:
    """Immutable documents, lexical settings and complete-context budgets.

    Statistics are recomputed over applicable, currently valid documents.
    Query terms are unique. Positive-score ties use doc_id then version in
    lexicographic order. Whole citations that exceed either budget are skipped,
    allowing the next ranked citation to fit. Quotes retain the original text.

    The default token_count is UTF-8 bytes. For a model's exact token budget,
    supply count_tokens with a tokenizer revision ID and disabled special-token
    insertion. It must return zero for an empty string. Counts include citation
    headers and separators. The caller reserves its other prompt content.
    """

    documents: tuple[Document, ...]
    k1: float = 1.2
    b: float = 0.75
    top_k: int = 5
    max_tokens: int = 2048
    max_chars: int = 8000
    count_tokens: Callable[[str], int] = field(
        default=_utf8_byte_count, repr=False, compare=False
    )
    token_counter_id: str = _DEFAULT_COUNTER_ID
    index_sha256: str = field(init=False)
    _term_counts: tuple[Mapping[str, int], ...] = field(init=False, repr=False, compare=False)
    _lengths: tuple[int, ...] = field(init=False, repr=False, compare=False)
    _registration_json: str = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        documents = tuple(self.documents)
        if any(not isinstance(document, Document) for document in documents):
            raise ValueError("index inputs must be curated Document instances")
        identities = [(document.doc_id, document.version) for document in documents]
        if len(set(identities)) != len(identities):
            raise ValueError("duplicate doc_id and version")
        for name in ("k1", "b"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, float(value))
        if self.k1 <= 0 or not 0 <= self.b <= 1:
            raise ValueError("k1 must be positive and b must be between zero and one")
        if type(self.top_k) is not int or self.top_k <= 0:
            raise ValueError("top_k must be a positive integer")
        for name in ("max_tokens", "max_chars"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if not callable(self.count_tokens) or (
            not isinstance(self.token_counter_id, str) or not self.token_counter_id.strip()
        ):
            raise ValueError("a token counting function and its identity are required")
        if (self.count_tokens is _utf8_byte_count) != (
            self.token_counter_id == _DEFAULT_COUNTER_ID
        ):
            raise ValueError("a custom count_tokens requires a distinct tokenizer revision ID")
        if self._checked_token_count("") != 0:
            raise ValueError("count_tokens must exclude special tokens and return zero for empty text")

        documents = tuple(sorted(documents, key=lambda document: (document.doc_id, document.version)))
        object.__setattr__(self, "documents", documents)
        counts = tuple(MappingProxyType(dict(Counter(tokenize(document.text)))) for document in documents)
        lengths = tuple(sum(count.values()) for count in counts)
        object.__setattr__(self, "_term_counts", counts)
        object.__setattr__(self, "_lengths", lengths)

        records = []
        for document, length in zip(documents, lengths, strict=True):
            record = {
                "doc_id": document.doc_id,
                "source": document.source,
                "version": document.version,
                "content_kind": document.content_kind,
                "applies_when": dict(document.applies_when),
                "valid_from": document.valid_from.isoformat(),
                "expires_at": document.expires_at.isoformat() if document.expires_at else None,
                "content_sha256": hashlib.sha256(document.text.encode("utf-8")).hexdigest(),
            }
            record["document_sha256"] = fingerprint(record)
            record["indexed_token_count"] = length
            records.append(record)
        registration = {
            "schema_version": 1,
            "corpus_sha256": fingerprint([record["document_sha256"] for record in records]),
            "documents": records,
            "document_order": [[document.doc_id, document.version] for document in documents],
            "tokenizer": {
                "version": "unicode_han_1_2grams_v1",
                "normalization": "NFKC_then_casefold",
                "unicode_version": unicodedata.unidata_version,
                "han_ranges": _HAN_RANGES,
                "han_ngrams": [1, 2],
                "word_pattern": _WORD.pattern,
                "stopwords": [],
            },
            "retrieval": {
                "algorithm": "bm25",
                "k1": self.k1,
                "b": self.b,
                "idf": "log(1 + (N - df + 0.5) / (df + 0.5))",
                "query_terms": "sorted_unique",
                "statistics_scope": "applicable_valid_documents",
                "indexed_fields": ["text"],
                "positive_scores_only": True,
                "tie_break": "doc_id_then_version_lexicographic",
                "top_k": self.top_k,
                "conditions": "exact_string_matches_all_required_keys",
                "validity": "valid_from_inclusive_expires_at_exclusive",
            },
            "context_budget": {
                "max_tokens": self.max_tokens,
                "max_chars": self.max_chars,
                "token_counter_id": self.token_counter_id,
                "character_unit": "unicode_code_points",
                "accounted_text": "complete_context_including_headers_and_separators",
                "overflow": "skip_whole_citation",
                "rendering": "json_provenance_header_then_original_text_v1",
            },
        }
        registration["index_sha256"] = fingerprint(registration)
        object.__setattr__(self, "index_sha256", registration["index_sha256"])
        object.__setattr__(
            self, "_registration_json",
            json.dumps(registration, ensure_ascii=False, sort_keys=True, indent=2),
        )

    def registration(self) -> dict:
        """Return a detached, JSON-serializable registration without document text."""
        return json.loads(self._registration_json)

    def write_registration(self, path: str | Path) -> None:
        """Atomically publish a durable registration with exclusive creation."""
        path = Path(path)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.",
        ) as stream:
            stream.write(self._registration_json + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.link(stream.name, path)

    def verify_registration(self, registration: Mapping) -> None:
        """Reject document, preprocessing, ranking or budget drift before use."""
        if registration != self.registration():
            raise ValueError("frozen index registration mismatch")

    def _checked_token_count(self, text: str) -> int:
        count = self.count_tokens(text)
        if type(count) is not int or count < 0:
            raise ValueError("count_tokens must return a nonnegative integer")
        return count

    def search(
        self, query: str, *, context: Mapping[str, str], as_of: date,
    ) -> RetrievalResult:
        """Filter using explicit observations and date, then score and budget."""
        query_terms = sorted(set(tokenize(query)))
        if not isinstance(context, Mapping) or any(
            not isinstance(key, str) or not key.strip()
            or not isinstance(value, str) or not value.strip()
            for key, value in context.items()
        ):
            raise ValueError("context must map nonempty strings to nonempty strings")
        if type(as_of) is not date:
            raise ValueError("as_of must be an explicit date")
        eligible = [
            index for index, document in enumerate(self.documents)
            if document.valid_from <= as_of
            and (document.expires_at is None or as_of < document.expires_at)
            and all(context.get(key) == value for key, value in document.applies_when.items())
        ]
        average_length = sum(self._lengths[index] for index in eligible) / len(eligible) if eligible else 0
        idfs = {}
        for term in query_terms:
            frequency = sum(term in self._term_counts[index] for index in eligible)
            if frequency:
                idfs[term] = math.log1p((len(eligible) - frequency + 0.5) / (frequency + 0.5))
        ranked = []
        for index in eligible:
            score = 0.0
            for term, idf in idfs.items():
                frequency = self._term_counts[index].get(term, 0)
                if frequency:
                    normalization = 1 - self.b + self.b * self._lengths[index] / average_length
                    score += idf * frequency * (self.k1 + 1) / (frequency + self.k1 * normalization)
            if score > 0:
                ranked.append((score, index))
        ranked.sort(key=lambda item: (
            -item[0], self.documents[item[1]].doc_id, self.documents[item[1]].version
        ))

        hits = []
        rendered = ""
        token_count = 0
        for score, index in ranked:
            document = self.documents[index]
            header = json.dumps(
                {"doc_id": document.doc_id, "source": document.source, "version": document.version},
                ensure_ascii=False, sort_keys=True,
            )
            citation = header + "\n" + document.text
            candidate = rendered + "\n\n" + citation if rendered else citation
            if len(candidate) > self.max_chars:
                continue
            candidate_tokens = self._checked_token_count(candidate)
            if candidate_tokens > self.max_tokens:
                continue
            hits.append(RetrievalHit(
                document.doc_id, document.source, document.version, document.text, score,
            ))
            rendered = candidate
            token_count = candidate_tokens
            if len(hits) == self.top_k:
                break
        return RetrievalResult(
            tuple(hits), rendered, token_count, len(rendered),
            self.token_counter_id, self.index_sha256,
        )


SYNTHETIC_PRODUCT_DOCUMENTS = (
    Document(
        doc_id="ticketdesk-pagination",
        source="synthetic://ticketdesk/product-reference/pagination",
        version="1.0",
        text=(
            "合成产品工单台 TicketDesk 使用 business_query 查询当前租户的 customers 和 tickets。"
            "只允许单条只读 SQL，parameters 绑定查询参数。max_rows 默认为 50，上限为 100。"
            "分页查询需要在 SQL 中明确 LIMIT 和稳定排序条件。响应包含 columns、rows 和 row_count。"
            "超出返回行数或执行预算时返回 query_limit_exceeded。"
        ),
        content_kind="synthetic_product_documentation",
        applies_when={"product": "ticketdesk", "api_version": "v1"},
        valid_from=date(2026, 1, 1),
        expires_at=date(2027, 1, 1),
    ),
    Document(
        doc_id="ticketdesk-permissions",
        source="synthetic://ticketdesk/product-reference/permissions",
        version="1.0",
        text=(
            "合成产品工单台 TicketDesk 的工单写入权限为 ticket:write。"
            "ticket_get 和 ticket_readback 需要 ticket:read，business_query 需要 business:read。"
            "可信入口绑定 tenant_id 与权限集合，工具参数无法切换租户。缺少权限返回 permission_denied。"
        ),
        content_kind="synthetic_product_documentation",
        applies_when={"product": "ticketdesk", "api_version": "v1"},
        valid_from=date(2026, 1, 1),
        expires_at=date(2027, 1, 1),
    ),
    Document(
        doc_id="ticketdesk-audit",
        source="synthetic://ticketdesk/product-reference/audit",
        version="1.0",
        text=(
            "合成产品工单台 TicketDesk 使用工单版本和写入回执支持审计与 readback。"
            "ticket_update 需要 ticket_id、expected_version、request_id 与 patch。"
            "相同 request_id 和相同 payload 重试返回原提交回执，不同 payload 返回 idempotency_conflict。"
            "ticket_readback 返回提交时记录、当前记录和 matches_committed_version。"
        ),
        content_kind="synthetic_product_documentation",
        applies_when={"product": "ticketdesk", "api_version": "v1"},
        valid_from=date(2026, 1, 1),
        expires_at=date(2027, 1, 1),
    ),
)
