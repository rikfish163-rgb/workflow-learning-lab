"""Opt-in pair support filtering over the existing document retriever.

The scorer receives only public query and eligible reference text. Calibration
labels belong to an evaluation caller, never to this module or its registration.
The default vector retriever and vector cache format are unchanged.
"""

from __future__ import annotations

import json
import math
import re
import tempfile
import time
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import MappingProxyType
from typing import Protocol

from .document_retrieval import RetrievalHit, RetrievalResult
from .protocol import fingerprint
from .vector_retrieval import BGE_SPEC, DocumentRetriever, EmbeddingDependencyError


@dataclass(frozen=True)
class SupportSpec:
    backend: str
    model_id: str
    revision: str
    score_kind: str
    source: str
    license: str
    max_sequence_length: int = 512
    batch_size: int = 16
    package_versions: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self):
        for name in ("backend", "model_id", "revision", "score_kind", "source", "license"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a nonempty string")
        if self.backend == "sentence-transformers-cross-encoder" and not re.fullmatch(
            r"[0-9a-f]{40}", self.revision,
        ):
            raise ValueError("support model revision must be an immutable 40-character commit")
        for name in ("max_sequence_length", "batch_size"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.package_versions, Mapping) or any(
            not isinstance(key, str) or not key.strip()
            or not isinstance(value, str) or not value.strip()
            for key, value in self.package_versions.items()
        ):
            raise ValueError("package_versions must map nonempty package names to versions")
        object.__setattr__(
            self, "package_versions", MappingProxyType(dict(sorted(self.package_versions.items()))),
        )

    def registration(self) -> dict:
        return {
            "backend": self.backend,
            "model_id": self.model_id,
            "revision": self.revision,
            "score_kind": self.score_kind,
            "source": self.source,
            "license": self.license,
            "max_sequence_length": self.max_sequence_length,
            "batch_size": self.batch_size,
            "pair_order": "query_then_document",
            "preprocessing": "original_text",
            "truncation": "tokenizer_longest_first",
            "device": "cpu",
            "precision": "float32",
            "package_versions": dict(self.package_versions),
        }


CROSS_ENCODER_SPEC = SupportSpec(
    backend="sentence-transformers-cross-encoder",
    model_id="cross-encoder/ms-marco-MiniLM-L6-v2",
    revision="233902d25c440f23af6f7d6e94d2946bac0bee0a",
    score_kind="ms_marco_relevance_logit_not_entailment_probability",
    source=(
        "https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/"
        "tree/233902d25c440f23af6f7d6e94d2946bac0bee0a"
    ),
    license="apache-2.0",
    package_versions=BGE_SPEC.package_versions,
)


class SupportScorer(Protocol):
    @property
    def spec(self) -> SupportSpec: ...

    def score_pairs(self, query: str, documents: Sequence[str]) -> Sequence[float]: ...


class CrossEncoderSupportScorer:
    """Lazy, pinned CPU cross-encoder. Downloaded assets are never executed."""

    def __init__(self, *, asset_directory: str | Path | None = None):
        self._asset_directory = Path(asset_directory) if asset_directory is not None else None
        self._model = None
        self._spec = None
        self._costs = {
            "optional_import_seconds": 0.0,
            "download_seconds": 0.0,
            "model_load_seconds": 0.0,
            "asset_payload_bytes": None,
            "preparation_attempts": 0,
        }

    @property
    def spec(self) -> SupportSpec:
        if self._spec is None:
            try:
                packages = {
                    package: version(package) for package in CROSS_ENCODER_SPEC.package_versions
                }
            except PackageNotFoundError as error:
                raise EmbeddingDependencyError(
                    "Install requirements/retrieval.txt in an optional CPU environment."
                ) from error
            self._spec = replace(CROSS_ENCODER_SPEC, package_versions=packages)
        return self._spec

    @property
    def preparation_costs(self) -> dict:
        """Return accumulated setup work, including failed preparation attempts."""
        return dict(self._costs)

    def prepare(self) -> None:
        if self._model is not None:
            return
        self._costs["preparation_attempts"] += 1
        started = time.perf_counter()
        try:
            from huggingface_hub import snapshot_download
            from sentence_transformers import CrossEncoder
            from torch import nn
        except ImportError as error:
            raise EmbeddingDependencyError(
                "Install requirements/retrieval.txt in an optional CPU environment."
            ) from error
        finally:
            self._costs["optional_import_seconds"] += time.perf_counter() - started

        if self._asset_directory is None:
            self._asset_directory = Path(tempfile.mkdtemp(prefix="wll-support-assets-"))
        else:
            self._asset_directory.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        try:
            snapshot = Path(snapshot_download(
                self.spec.model_id, revision=self.spec.revision,
                cache_dir=str(self._asset_directory),
                allow_patterns=[
                    "config.json", "model.safetensors", "tokenizer.json",
                    "tokenizer_config.json", "special_tokens_map.json", "vocab.txt", "README.md",
                ],
                token=False,
            ))
            self._costs["asset_payload_bytes"] = sum(
                path.stat().st_size for path in snapshot.iterdir() if path.is_file()
            )
        finally:
            self._costs["download_seconds"] += time.perf_counter() - started
        started = time.perf_counter()
        try:
            model = CrossEncoder(
                str(snapshot), revision=self.spec.revision, local_files_only=True,
                device="cpu", trust_remote_code=False, token=False,
                max_length=self.spec.max_sequence_length, activation_fn=nn.Identity(),
                model_kwargs={"use_safetensors": True},
            )
            model.float()
            if model.config.num_labels != 1:
                raise ValueError("the pinned support model must return one relevance logit per pair")
            self._model = model
        finally:
            self._costs["model_load_seconds"] += time.perf_counter() - started

    def score_pairs(self, query: str, documents: Sequence[str]) -> Sequence[float]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a nonempty public string")
        if not isinstance(documents, Sequence) or isinstance(documents, (str, bytes)) or any(
            not isinstance(text, str) or not text.strip() for text in documents
        ):
            raise ValueError("documents must be a sequence of nonempty public reference strings")
        if not documents:
            return ()
        self.prepare()
        return self._model.predict(
            [(query, text) for text in documents], batch_size=self.spec.batch_size,
            show_progress_bar=False, apply_softmax=False, convert_to_numpy=True,
        ).tolist()


@dataclass(frozen=True)
class EvidenceSearch:
    result: RetrievalResult
    candidates: tuple[RetrievalHit, ...]
    support_scores: tuple[float, ...]
    ranking_seconds: float
    scoring_seconds: float
    rendering_seconds: float
    total_seconds: float


@dataclass(frozen=True)
class EvidenceRetriever:
    """Filter individual citations by support before the original context budget.

    Pair scores leave the base ranking order intact. A scoring failure raises,
    rather than returning an empty success. The floor is inclusive. Rejected
    pairs and evaluation labels never enter the rendered citation context.
    """

    base: DocumentRetriever
    scorer: SupportScorer = field(repr=False, compare=False)
    minimum_support: float
    candidate_limit: int = 5
    index_sha256: str = field(init=False)
    _registration_json: str = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        if not isinstance(self.base, DocumentRetriever):
            raise ValueError("base must be a DocumentRetriever")
        if (
            isinstance(self.minimum_support, bool)
            or not isinstance(self.minimum_support, (int, float))
            or not math.isfinite(self.minimum_support)
        ):
            raise ValueError("minimum_support must be finite")
        if type(self.candidate_limit) is not int or self.candidate_limit <= 0:
            raise ValueError("candidate_limit must be a positive integer")
        if not isinstance(self.scorer.spec, SupportSpec) or not callable(self.scorer.score_pairs):
            raise ValueError("scorer must provide a SupportSpec and score_pairs")
        record = {
            "schema_version": 1,
            "base_index_sha256": self.base.index_sha256,
            "support": self.scorer.spec.registration(),
            "minimum_support": float(self.minimum_support),
            "candidate_limit": self.candidate_limit,
            "threshold": "individual_pair_inclusive_before_whole_citation_budget",
            "ordering": "base_ranking_unchanged",
            "failure": "raise_without_abstention_credit",
        }
        record["index_sha256"] = fingerprint(record)
        object.__setattr__(self, "index_sha256", record["index_sha256"])
        object.__setattr__(self, "_registration_json", json.dumps(record, sort_keys=True))

    def registration(self) -> dict:
        return json.loads(self._registration_json)

    def search(
        self, query: str, *, context: Mapping[str, str], as_of: date,
        sources: Collection[str] | None = None, versions: Collection[str] | None = None,
    ) -> RetrievalResult:
        return self.search_with_evidence(
            query, context=context, as_of=as_of, sources=sources, versions=versions,
        ).result

    def search_with_evidence(
        self, query: str, *, context: Mapping[str, str], as_of: date,
        sources: Collection[str] | None = None, versions: Collection[str] | None = None,
    ) -> EvidenceSearch:
        started = time.perf_counter()
        if not isinstance(query, str) or not query.strip() or len(query) > 4096:
            raise ValueError("query must be a non-whitespace public string of 1 through 4096 characters")
        candidates = self.base.rank(
            query, context=context, as_of=as_of, sources=sources, versions=versions,
        )[:self.candidate_limit]
        ranked_at = time.perf_counter()
        values = self.scorer.score_pairs(query, [hit.quote for hit in candidates]) if candidates else ()
        if not isinstance(values, Sequence) or len(values) != len(candidates) or any(
            isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) for value in values
        ):
            raise ValueError("support scores must contain one finite number per candidate")
        scores = tuple(float(value) for value in values)
        scored_at = time.perf_counter()
        accepted = tuple(
            hit for hit, score in zip(candidates, scores, strict=True)
            if score >= self.minimum_support
        )
        result = replace(self.base.render(accepted), index_sha256=self.index_sha256)
        finished = time.perf_counter()
        return EvidenceSearch(
            result, candidates, scores, ranked_at - started, scored_at - ranked_at,
            finished - scored_at, finished - started,
        )
