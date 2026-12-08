"""Hybrid BM25 + TF-IDF cosine retriever over campus document chunks."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .chunker import DocumentChunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer used by BM25."""
    return _TOKEN_RE.findall(text.lower())


def _normalize_scores(scores: np.ndarray) -> np.ndarray:
    """Scale non-negative score arrays cleanly without collapsing single peaks."""
    if scores.size == 0:
        return scores
    max_val = float(np.max(scores))
    if max_val <= 0.0:
        return np.zeros_like(scores, dtype=float)
    return scores.astype(float) / max_val


@dataclass(frozen=True)
class RetrievalResult:
    """A retrieved chunk paired with its fused relevance score."""

    chunk: DocumentChunk
    score: float
    bm25_score: float
    tfidf_score: float


class HybridRetriever:
    """Combines lexical BM25 and n-gram TF-IDF cosine similarity."""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        bm25_weight: float = 0.55,
        tfidf_weight: float = 0.45,
    ) -> None:
        if not chunks:
            raise ValueError("Cannot build HybridRetriever with an empty chunk list.")
        self.chunks = chunks
        self.bm25_weight = bm25_weight
        self.tfidf_weight = tfidf_weight

        corpus_tokens = [_tokenize(c.text) for c in chunks]
        self._bm25 = BM25Okapi(corpus_tokens)

        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
        )
        self._tfidf_matrix = self._vectorizer.fit_transform([c.text for c in chunks])

    def search(self, query: str, top_k: int = 4, min_score: float = 0.08) -> list[RetrievalResult]:
        """Return up to `top_k` chunks matching `query` above `min_score`."""
        cleaned = query.strip()
        if not cleaned:
            return []

        query_tokens = _tokenize(cleaned)
        if not query_tokens:
            return []

        raw_bm25 = np.asarray(self._bm25.get_scores(query_tokens), dtype=float)
        raw_bm25 = np.maximum(raw_bm25, 0.0)

        query_vec = self._vectorizer.transform([cleaned])
        raw_tfidf = cosine_similarity(query_vec, self._tfidf_matrix).ravel()
        raw_tfidf = np.maximum(raw_tfidf, 0.0)

        # If neither lexical nor TF-IDF finds any signal, return empty immediately.
        if float(np.max(raw_bm25)) == 0.0 and float(np.max(raw_tfidf)) == 0.0:
            return []

        norm_bm25 = _normalize_scores(raw_bm25)
        norm_tfidf = _normalize_scores(raw_tfidf)
        fused = (self.bm25_weight * norm_bm25) + (self.tfidf_weight * norm_tfidf)

        # Weight by raw signal strength so weak unrelated queries do not score 1.0.
        signal_strength = min(1.0, float(np.max(raw_tfidf)) * 2.5 + (0.25 if np.max(raw_bm25) > 0 else 0.0))
        adjusted = fused * signal_strength

        top_indices = np.argsort(adjusted)[::-1][:top_k]
        results: list[RetrievalResult] = []
        for idx in top_indices:
            score = float(adjusted[idx])
            if score < min_score:
                continue
            results.append(
                RetrievalResult(
                    chunk=self.chunks[int(idx)],
                    score=round(score, 4),
                    bm25_score=round(float(raw_bm25[idx]), 4),
                    tfidf_score=round(float(raw_tfidf[idx]), 4),
                )
            )
        return results
