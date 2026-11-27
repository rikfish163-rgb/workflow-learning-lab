"""Optional CPU BGE retrieval over the curated Document/BM25 contracts.

This module has stdlib imports only. Embedding dependencies are loaded on the
first real encoding call. Corpus files contain product references, and vector
caches contain their identities and embeddings. Development labels belong in
retrieval_evaluation and never enter this module's input schema.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
import time
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import date
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import MappingProxyType
from typing import Protocol

from .document_retrieval import BM25Index, Document, RetrievalHit, RetrievalResult, tokenize
from .protocol import fingerprint


@dataclass(frozen=True)
class EmbeddingSpec:
    """Identity of the encoder, preprocessing, and pinned implementation."""

    backend: str
    model_id: str
    revision: str
    dimensions: int
    query_instruction: str = ""
    max_sequence_length: int = 512
    package_versions: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self):
        for name in ("backend", "model_id", "revision"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        if self.backend == "sentence-transformers" and not re.fullmatch(
            r"[0-9a-f]{40}", self.revision,
        ):
            raise ValueError("embedding revision must be an immutable 40-character commit")
        for name in ("dimensions", "max_sequence_length"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.query_instruction, str):
            raise ValueError("query_instruction must be a string")
        if not isinstance(self.package_versions, Mapping) or any(
            not isinstance(key, str) or not key.strip()
            or not isinstance(value, str) or not value.strip()
            for key, value in self.package_versions.items()
        ):
            raise ValueError("package_versions must map package names to pinned versions")
        object.__setattr__(
            self, "package_versions", MappingProxyType(dict(sorted(self.package_versions.items()))),
        )

    def registration(self) -> dict:
        return {
            "backend": self.backend,
            "model_id": self.model_id,
            "revision": self.revision,
            "dimensions": self.dimensions,
            "query_instruction": self.query_instruction,
            "document_instruction": "",
            "max_sequence_length": self.max_sequence_length,
            "device": "cpu",
            "precision": "float32",
            "normalize_embeddings": True,
            "package_versions": dict(self.package_versions),
        }


BGE_SPEC = EmbeddingSpec(
    backend="sentence-transformers",
    model_id="BAAI/bge-small-en-v1.5",
    revision="5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
    dimensions=384,
    query_instruction="Represent this sentence for searching relevant passages: ",
    package_versions={
        "huggingface-hub": "0.34.4",
        "numpy": "1.26.4",
        "safetensors": "0.6.2",
        "sentence-transformers": "5.1.1",
        "tokenizers": "0.22.0",
        "transformers": "4.56.2",
        "torch": "2.8.0+cpu",
    },
)


class EmbeddingEncoder(Protocol):
    @property
    def spec(self) -> EmbeddingSpec: ...

    def encode_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]: ...

    def encode_query(self, query: str) -> Sequence[float]: ...


class EmbeddingDependencyError(RuntimeError):
    """The optional, pinned CPU embedding environment is unavailable."""


class BGEEncoder:
    """Lazy sentence-transformers encoder with a pinned BGE revision on CPU."""

    def __init__(self):
        self._model = None
        self._spec = None

    @property
    def spec(self) -> EmbeddingSpec:
        if self._spec is None:
            try:
                packages = {package: version(package) for package in BGE_SPEC.package_versions}
            except PackageNotFoundError as error:
                raise EmbeddingDependencyError(
                    "Install requirements/retrieval.txt in an optional CPU environment."
                ) from error
            self._spec = replace(BGE_SPEC, package_versions=packages)
        return self._spec

    def _load_model(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as error:
            raise EmbeddingDependencyError(
                "Install requirements/retrieval.txt in an optional CPU environment."
            ) from error
        model = SentenceTransformer(
            self.spec.model_id,
            revision=self.spec.revision,
            device="cpu",
            trust_remote_code=False,
            model_kwargs={"use_safetensors": True},
        )
        model.max_seq_length = self.spec.max_sequence_length
        model.float()
        if model.get_sentence_embedding_dimension() != self.spec.dimensions:
            raise ValueError("BGE embedding dimensions differ from the pinned identity")
        self._model = model
        return model

    def encode_documents(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        if not texts:
            return ()
        return self._load_model().encode(
            list(texts), batch_size=16, device="cpu", show_progress_bar=False,
            normalize_embeddings=True, convert_to_numpy=True, precision="float32",
        ).tolist()

    def encode_query(self, query: str) -> Sequence[float]:
        return self._load_model().encode(
            [self.spec.query_instruction + query], device="cpu", show_progress_bar=False,
            normalize_embeddings=True, convert_to_numpy=True, precision="float32",
        )[0].tolist()


def _checked_vector(values: Sequence[float], dimensions: int) -> tuple[float, ...]:
    if not isinstance(values, Sequence) or len(values) != dimensions or any(
        isinstance(value, bool) or not isinstance(value, (int, float))
        or not math.isfinite(value)
        for value in values
    ):
        raise ValueError("embedding vectors must have the registered dimensions and finite numbers")
    vector = tuple(float(value) for value in values)
    if not math.isclose(math.hypot(*vector), 1.0, rel_tol=1e-5, abs_tol=1e-5):
        raise ValueError("embedding vectors must be unit-normalized")
    return vector


@dataclass(frozen=True)
class VectorCache:
    """Immutable JSON artifact bound to the complete corpus and encoder."""

    corpus_sha256: str
    model: EmbeddingSpec
    document_order: tuple[tuple[str, str], ...]
    vectors: tuple[tuple[float, ...], ...]
    cache_sha256: str = field(init=False)
    _record_json: str = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if not isinstance(self.model, EmbeddingSpec):
            raise ValueError("cache model must be an EmbeddingSpec")
        if not isinstance(self.corpus_sha256, str) or not re.fullmatch(
            r"[0-9a-f]{64}", self.corpus_sha256,
        ):
            raise ValueError("cache corpus identity must be a SHA-256")
        order = tuple(tuple(identity) for identity in self.document_order)
        if any(
            len(identity) != 2 or any(
                not isinstance(value, str) or not value.strip() for value in identity
            )
            for identity in order
        ) or len(set(order)) != len(order) or order != tuple(sorted(order)):
            raise ValueError("cache document_order must contain sorted, unique document versions")
        vectors = tuple(_checked_vector(vector, self.model.dimensions) for vector in self.vectors)
        if len(vectors) != len(order):
            raise ValueError("cache must contain one vector for every document version")
        object.__setattr__(self, "document_order", order)
        object.__setattr__(self, "vectors", vectors)
        record = {
            "schema_version": 1,
            "corpus_sha256": self.corpus_sha256,
            "model": self.model.registration(),
            "document_order": [list(identity) for identity in order],
            "vectors": [list(vector) for vector in vectors],
        }
        record["cache_sha256"] = fingerprint(record)
        object.__setattr__(self, "cache_sha256", record["cache_sha256"])
        object.__setattr__(
            self, "_record_json", json.dumps(record, ensure_ascii=False, sort_keys=True, indent=2),
        )

    def record(self) -> dict:
        return json.loads(self._record_json)

    def verify(self, index: BM25Index, spec: EmbeddingSpec) -> None:
        if (
            self.corpus_sha256 != index.registration()["corpus_sha256"]
            or self.document_order != tuple((doc.doc_id, doc.version) for doc in index.documents)
            or self.model != spec
        ):
            raise ValueError("vector cache corpus/model identity mismatch")

    def write(self, path: str | Path) -> None:
        """Publish once, atomically, using the registration writer's contract."""
        path = Path(path)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.",
        ) as stream:
            stream.write(self._record_json + "\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.link(stream.name, path)


def load_documents(path: str | Path) -> tuple[Document, ...]:
    """Read only the product-reference schema, rejecting evaluation fields."""
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        not isinstance(record, dict)
        or set(record) != {"schema_version", "corpus_id", "documents"}
        or type(record["schema_version"]) is not int or record["schema_version"] != 1
        or not isinstance(record["corpus_id"], str) or not record["corpus_id"].strip()
        or not isinstance(record["documents"], list)
    ):
        raise ValueError("expected a version-1 product document corpus")
    fields = {
        "doc_id", "source", "version", "text", "content_kind",
        "applies_when", "valid_from", "expires_at",
    }
    documents = []
    for item in record["documents"]:
        if not isinstance(item, dict) or set(item) != fields:
            raise ValueError("document records must contain only the Document contract fields")
        values = dict(item)
        for name in ("valid_from", "expires_at"):
            value = values[name]
            if name == "expires_at" and value is None:
                continue
            if not isinstance(value, str):
                raise ValueError("document dates must be ISO date strings")
            values[name] = date.fromisoformat(value)
        documents.append(Document(**values))
    return BM25Index(tuple(documents)).documents


def load_vector_cache(
    path: str | Path, documents: Sequence[Document], *, spec: EmbeddingSpec | None = None,
) -> VectorCache:
    """Validate identity and vector integrity without loading an embedding model."""
    spec = spec if spec is not None else BGEEncoder().spec
    index = BM25Index(tuple(documents))
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        not isinstance(record, dict)
        or set(record) != {
            "schema_version", "corpus_sha256", "model", "document_order", "vectors", "cache_sha256",
        }
        or type(record["schema_version"]) is not int or record["schema_version"] != 1
        or record["model"] != spec.registration()
        or not isinstance(record["document_order"], list)
        or not isinstance(record["vectors"], list)
    ):
        raise ValueError("vector cache schema/model identity mismatch")
    if any(not isinstance(identity, list) for identity in record["document_order"]):
        raise ValueError("cache document_order must be JSON arrays")
    cache = VectorCache(
        record["corpus_sha256"], spec, tuple(record["document_order"]), tuple(record["vectors"]),
    )
    cache.verify(index, spec)
    if record["cache_sha256"] != cache.cache_sha256:
        raise ValueError("vector cache integrity mismatch")
    return cache


def build_vector_cache(
    documents: Sequence[Document], path: str | Path, *, encoder: EmbeddingEncoder | None = None,
) -> VectorCache:
    """Reuse an exact cache or encode and publish it once. Drift requires a new path."""
    encoder = encoder if encoder is not None else BGEEncoder()
    index = BM25Index(tuple(documents))
    try:
        return load_vector_cache(path, index.documents, spec=encoder.spec)
    except FileNotFoundError:
        pass
    cache = VectorCache(
        index.registration()["corpus_sha256"], encoder.spec,
        tuple((document.doc_id, document.version) for document in index.documents),
        tuple(encoder.encode_documents([document.text for document in index.documents])),
    )
    try:
        cache.write(path)
    except FileExistsError:
        return load_vector_cache(path, index.documents, spec=encoder.spec)
    return cache


def _checked_filter(values: Collection[str] | None, name: str) -> frozenset[str] | None:
    if values is None:
        return None
    if not isinstance(values, Collection) or isinstance(values, (str, bytes, Mapping)) or any(
        not isinstance(value, str) or not value.strip() for value in values
    ):
        raise ValueError(f"{name} must be a collection of nonempty strings or None")
    return frozenset(values)


def filter_documents(
    documents: Sequence[Document], *, context: Mapping[str, str], as_of: date,
    sources: Collection[str] | None = None, versions: Collection[str] | None = None,
) -> tuple[Document, ...]:
    """Apply the Document validity/applicability contract and exact allowlists."""
    if not isinstance(context, Mapping) or any(
        not isinstance(key, str) or not key.strip()
        or not isinstance(value, str) or not value.strip()
        for key, value in context.items()
    ):
        raise ValueError("context must map nonempty strings to nonempty strings")
    if type(as_of) is not date:
        raise ValueError("as_of must be an explicit date")
    sources = _checked_filter(sources, "sources")
    versions = _checked_filter(versions, "versions")
    return tuple(
        document for document in documents
        if document.valid_from <= as_of
        and (document.expires_at is None or as_of < document.expires_at)
        and all(context.get(key) == value for key, value in document.applies_when.items())
        and (sources is None or document.source in sources)
        and (versions is None or document.version in versions)
    )


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[RetrievalHit]], *, rank_constant: int = 60,
) -> tuple[RetrievalHit, ...]:
    """Fuse unique document versions with stable sums and lexicographic ties."""
    if type(rank_constant) is not int or rank_constant <= 0:
        raise ValueError("rank_constant must be a positive integer")
    originals = {}
    contributions = {}
    for ranking in rankings:
        seen = set()
        rank = 0
        for hit in ranking:
            if not isinstance(hit, RetrievalHit):
                raise ValueError("rankings must contain RetrievalHit instances")
            identity = (hit.doc_id, hit.version)
            if identity in originals and (
                originals[identity].source != hit.source or originals[identity].quote != hit.quote
            ):
                raise ValueError("a fused document version must have consistent provenance and text")
            if identity in seen:
                continue
            seen.add(identity)
            rank += 1
            originals[identity] = hit
            contributions.setdefault(identity, []).append(1.0 / (rank_constant + rank))
    scores = {identity: math.fsum(values) for identity, values in contributions.items()}
    ordered = sorted(scores, key=lambda identity: (-scores[identity], *identity))
    return tuple(replace(originals[identity], score=scores[identity]) for identity in ordered)


def _render_result(
    ranked: Sequence[RetrievalHit], index: BM25Index, index_sha256: str,
) -> RetrievalResult:
    """Use BM25's whole-citation rendering and complete-context budget semantics."""
    accepted = []
    rendered = ""
    token_count = 0
    for hit in ranked:
        header = json.dumps(
            {"doc_id": hit.doc_id, "source": hit.source, "version": hit.version},
            ensure_ascii=False, sort_keys=True,
        )
        citation = header + "\n" + hit.quote
        candidate = rendered + "\n\n" + citation if rendered else citation
        if len(candidate) > index.max_chars:
            continue
        candidate_tokens = index.count_tokens(candidate)
        if type(candidate_tokens) is not int or candidate_tokens < 0:
            raise ValueError("count_tokens must return a nonnegative integer")
        if candidate_tokens > index.max_tokens:
            continue
        accepted.append(hit)
        rendered = candidate
        token_count = candidate_tokens
        if len(accepted) == index.top_k:
            break
    return RetrievalResult(
        tuple(accepted), rendered, token_count, len(rendered), index.token_counter_id, index_sha256,
    )


def _validate_retrieval_settings(
    algorithm: str, min_similarity: float, rrf_constant: int,
    min_query_score: float | None = None, minimum_dense_score: float | None = None,
) -> None:
    if algorithm not in ("bm25", "dense", "hybrid"):
        raise ValueError("algorithm must be bm25, dense, or hybrid")
    if (
        isinstance(min_similarity, bool) or not isinstance(min_similarity, (int, float))
        or not math.isfinite(min_similarity) or not -1 <= min_similarity <= 1
    ):
        raise ValueError("min_similarity must be finite and between -1 and 1")
    if type(rrf_constant) is not int or rrf_constant <= 0:
        raise ValueError("rrf_constant must be a positive integer")
    if min_query_score is not None:
        if algorithm != "hybrid":
            raise ValueError("min_query_score is supported only for hybrid retrieval")
        if (
            isinstance(min_query_score, bool) or not isinstance(min_query_score, (int, float))
            or not math.isfinite(min_query_score)
        ):
            raise ValueError("min_query_score must be finite")
    if minimum_dense_score is not None:
        if algorithm != "hybrid":
            raise ValueError("minimum_dense_score is supported only for hybrid retrieval")
        if (
            isinstance(minimum_dense_score, bool)
            or not isinstance(minimum_dense_score, (int, float))
            or not math.isfinite(minimum_dense_score) or not -1 <= minimum_dense_score <= 1
        ):
            raise ValueError("minimum_dense_score must be finite and between -1 and 1")


@dataclass(frozen=True)
class DocumentRetriever:
    """BM25, dense cosine, or RRF hybrid search with shared filters and budgets."""

    bm25: BM25Index
    algorithm: str = "bm25"
    cache: VectorCache | None = None
    encoder: EmbeddingEncoder | None = field(default=None, repr=False, compare=False)
    min_similarity: float = 0.0
    rrf_constant: int = 60
    min_query_score: float | None = None
    minimum_dense_score: float | None = None
    index_sha256: str = field(init=False)
    _registration_json: str = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if not isinstance(self.bm25, BM25Index):
            raise ValueError("bm25 must be a frozen BM25Index")
        _validate_retrieval_settings(
            self.algorithm, self.min_similarity, self.rrf_constant, self.min_query_score,
            self.minimum_dense_score,
        )
        baseline = self.bm25.registration()
        registration = {
            "schema_version": 1,
            "corpus_sha256": baseline["corpus_sha256"],
            "documents": baseline["documents"],
            "document_order": baseline["document_order"],
            "context_budget": baseline["context_budget"],
            "retrieval": {
                "algorithm": self.algorithm,
                "top_k": self.bm25.top_k,
                "conditions": "exact_string_matches_all_required_keys",
                "validity": "valid_from_inclusive_expires_at_exclusive",
                "sources_and_versions": "exact_allowlists_None_unrestricted_empty_excludes_all",
                "tie_break": "doc_id_then_version_lexicographic",
                "rankings_scope": "all_eligible_documents_before_final_citation_budget",
            },
        }
        if self.algorithm in ("bm25", "hybrid"):
            registration["bm25"] = baseline
        if self.algorithm in ("dense", "hybrid"):
            encoder = self.encoder if self.encoder is not None else BGEEncoder()
            if not isinstance(self.cache, VectorCache):
                raise ValueError("dense and hybrid retrieval require an immutable vector cache")
            self.cache.verify(self.bm25, encoder.spec)
            object.__setattr__(self, "encoder", encoder)
            registration["embedding"] = encoder.spec.registration()
            registration["vector_cache_sha256"] = self.cache.cache_sha256
            registration["retrieval"]["min_similarity"] = float(self.min_similarity)
            registration["retrieval"]["similarity"] = "cosine_inclusive_threshold"
        if self.algorithm == "hybrid":
            registration["retrieval"]["rrf_constant"] = self.rrf_constant
            registration["retrieval"]["fusion"] = "sum_1_over_constant_plus_one_based_rank"
            registration["retrieval"]["threshold_scope"] = "dense_candidates_only"
            if self.min_query_score is not None:
                registration["retrieval"]["min_query_score"] = float(self.min_query_score)
                registration["retrieval"]["query_threshold_scope"] = "whole_query"
            if self.minimum_dense_score is not None:
                registration["retrieval"]["minimum_dense_score"] = float(self.minimum_dense_score)
                registration["retrieval"]["dense_confidence_threshold_scope"] = "whole_query"
                registration["retrieval"]["dense_confidence_score"] = (
                    "maximum_cosine_over_eligible_documents"
                )
        registration["index_sha256"] = fingerprint(registration)
        object.__setattr__(self, "index_sha256", registration["index_sha256"])
        object.__setattr__(
            self, "_registration_json",
            json.dumps(registration, ensure_ascii=False, sort_keys=True, indent=2),
        )

    @property
    def documents(self) -> tuple[Document, ...]:
        return self.bm25.documents

    def registration(self) -> dict:
        """Return detached frozen metadata containing no reference text or labels."""
        return json.loads(self._registration_json)

    def search(
        self, query: str, *, context: Mapping[str, str], as_of: date,
        sources: Collection[str] | None = None, versions: Collection[str] | None = None,
    ) -> RetrievalResult:
        query_terms = tokenize(query)
        eligible = filter_documents(
            self.documents, context=context, as_of=as_of, sources=sources, versions=versions,
        )
        if not query_terms or not eligible:
            return _render_result((), self.bm25, self.index_sha256)
        if self.algorithm == "bm25":
            result = replace(self.bm25, documents=eligible).search(
                query, context=context, as_of=as_of,
            )
            return replace(result, index_sha256=self.index_sha256)

        query_vector = _checked_vector(self.encoder.encode_query(query), self.cache.model.dimensions)
        eligible_ids = {(document.doc_id, document.version) for document in eligible}
        dense = []
        for document, vector in zip(self.documents, self.cache.vectors, strict=True):
            if (document.doc_id, document.version) not in eligible_ids:
                continue
            similarity = max(-1.0, min(1.0, math.fsum(
                left * right for left, right in zip(query_vector, vector, strict=True)
            )))
            dense.append(RetrievalHit(
                document.doc_id, document.source, document.version, document.text, similarity,
            ))
        if (
            self.minimum_dense_score is not None
            and max(hit.score for hit in dense) < self.minimum_dense_score
        ):
            return _render_result((), self.bm25, self.index_sha256)
        dense = [hit for hit in dense if hit.score >= self.min_similarity]
        dense.sort(key=lambda hit: (-hit.score, hit.doc_id, hit.version))
        ranked = dense
        if self.algorithm == "hybrid":
            lexical = BM25Index(
                eligible, k1=self.bm25.k1, b=self.bm25.b, top_k=len(eligible),
                max_tokens=sys.maxsize, max_chars=sys.maxsize,
            ).search(query, context=context, as_of=as_of)
            ranked = reciprocal_rank_fusion(
                (lexical.hits, dense), rank_constant=self.rrf_constant,
            )
            if (
                ranked and self.min_query_score is not None
                and ranked[0].score < self.min_query_score
            ):
                return _render_result((), self.bm25, self.index_sha256)
        return _render_result(ranked, self.bm25, self.index_sha256)

    def render(self, ranked: Sequence[RetrievalHit]) -> RetrievalResult:
        """Apply the frozen whole-citation budgets to an already filtered ranking."""
        return _render_result(ranked, self.bm25, self.index_sha256)

    def rank(
        self, query: str, *, context: Mapping[str, str], as_of: date,
        sources: Collection[str] | None = None, versions: Collection[str] | None = None,
    ) -> tuple[RetrievalHit, ...]:
        """Opt in to the original search with unbounded citation budgets."""
        unbounded = replace(
            self.bm25, top_k=max(1, len(self.documents)),
            max_tokens=sys.maxsize, max_chars=sys.maxsize,
        )
        return replace(self, bm25=unbounded).search(
            query, context=context, as_of=as_of, sources=sources, versions=versions,
        ).hits


def create_retriever(
    documents: Sequence[Document], *, algorithm: str = "bm25", cache_path: str | Path | None = None,
    encoder: EmbeddingEncoder | None = None, top_k: int = 5, max_tokens: int = 2048,
    max_chars: int = 8000, min_similarity: float = 0.0, rrf_constant: int = 60,
    min_query_score: float | None = None, minimum_dense_score: float | None = None,
) -> DocumentRetriever:
    """CLI-callable factory. The BM25 path requires no optional dependencies."""
    _validate_retrieval_settings(
        algorithm, min_similarity, rrf_constant, min_query_score, minimum_dense_score,
    )
    index = BM25Index(tuple(documents), top_k=top_k, max_tokens=max_tokens, max_chars=max_chars)
    cache = None
    if algorithm in ("dense", "hybrid"):
        if cache_path is None:
            raise ValueError("dense and hybrid retrieval require cache_path")
        encoder = encoder if encoder is not None else BGEEncoder()
        cache = build_vector_cache(index.documents, cache_path, encoder=encoder)
    return DocumentRetriever(
        index, algorithm, cache, encoder, min_similarity, rrf_constant,
        min_query_score=min_query_score, minimum_dense_score=minimum_dense_score,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cache_parser = commands.add_parser("cache", help="Build or verify an immutable CPU BGE cache")
    cache_parser.add_argument("--documents", required=True)
    cache_parser.add_argument("--cache", required=True)
    search_parser = commands.add_parser("search", help="Retrieve whole product-reference citations")
    search_parser.add_argument("--documents", required=True)
    search_parser.add_argument("--algorithm", choices=("bm25", "dense", "hybrid"), default="bm25")
    search_parser.add_argument("--cache")
    search_parser.add_argument("--query", required=True)
    search_parser.add_argument("--context", required=True, type=json.loads)
    search_parser.add_argument("--as-of", required=True, type=date.fromisoformat)
    search_parser.add_argument("--source", action="append", dest="sources")
    search_parser.add_argument("--version", action="append", dest="versions")
    search_parser.add_argument("--top-k", type=int, default=5)
    search_parser.add_argument("--max-tokens", type=int, default=2048)
    search_parser.add_argument("--max-chars", type=int, default=8000)
    search_parser.add_argument("--min-similarity", type=float, default=0.0)
    search_parser.add_argument("--rrf-constant", type=int, default=60)
    search_parser.add_argument(
        "--min-query-score", type=float,
        help="Accept a hybrid query when its highest fused score meets this inclusive floor",
    )
    search_parser.add_argument(
        "--minimum-dense-score", type=float,
        help="Accept a hybrid query when its highest eligible cosine meets this inclusive floor",
    )
    args = parser.parse_args(argv)
    started = time.perf_counter()
    try:
        documents = load_documents(args.documents)
        if args.command == "cache":
            cache = build_vector_cache(documents, args.cache)
            output = {
                "corpus_sha256": cache.corpus_sha256,
                "cache_sha256": cache.cache_sha256,
                "model": cache.model.registration(),
                "document_count": len(cache.document_order),
                "elapsed_seconds": time.perf_counter() - started,
            }
        else:
            retriever = create_retriever(
                documents, algorithm=args.algorithm, cache_path=args.cache, top_k=args.top_k,
                max_tokens=args.max_tokens, max_chars=args.max_chars,
                min_similarity=args.min_similarity, rrf_constant=args.rrf_constant,
                min_query_score=args.min_query_score, minimum_dense_score=args.minimum_dense_score,
            )
            output = asdict(retriever.search(
                args.query, context=args.context, as_of=args.as_of,
                sources=args.sources, versions=args.versions,
            ))
    except (ValueError, OSError, EmbeddingDependencyError) as error:
        parser.error(str(error))
    print(json.dumps(output, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
