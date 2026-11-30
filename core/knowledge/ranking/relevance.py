"""Relevance scoring for evidence candidate rows."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from core.retrieval_relevance import lexical_tokens

# Words of at least 3 characters (2 for the web filter); CJK runs as character
# pairs (plan S39, D79: a Chinese question used to have no tokens at all).
_MIN_TOKEN_LEN = 3


def token_overlap_score(query: str, text: str) -> float:
    q_tokens = lexical_tokens(query, _MIN_TOKEN_LEN)
    if not q_tokens:
        return 0.0
    t_tokens = lexical_tokens(text, _MIN_TOKEN_LEN)
    if not t_tokens:
        return 0.0
    return len(q_tokens & t_tokens) / len(q_tokens)


def row_text(row: dict[str, Any]) -> str:
    return " ".join(
        str(row.get(key) or "")
        for key in ("title", "snippet", "full_text")
    ).strip()


def score_evidence_row(
    row: dict[str, Any],
    *,
    query: str,
    query_vector: np.ndarray | None = None,
    embed_fn: Callable[[str], np.ndarray] | None = None,
) -> float:
    """Combined token + optional embedding relevance in [0, 1]."""
    text = row_text(row)
    token = token_overlap_score(query, text)
    semantic: float | None = None
    if query_vector is not None and embed_fn is not None and text:
        try:
            doc_vec = embed_fn(text[:512])
            if doc_vec is not None and len(doc_vec) == len(query_vector):
                qn = float(np.linalg.norm(query_vector))
                dn = float(np.linalg.norm(doc_vec))
                if qn > 0 and dn > 0:
                    semantic = float(np.dot(query_vector, doc_vec) / (qn * dn))
                    semantic = max(0.0, min(1.0, (semantic + 1.0) / 2.0))
        except Exception:
            semantic = None
    if semantic is not None:
        return max(0.0, min(1.0, token * 0.45 + semantic * 0.55))
    return max(0.0, min(1.0, token))


def score_rows(
    rows: list[dict[str, Any]],
    *,
    query: str,
    query_vector: np.ndarray | None = None,
    embed_fn: Callable[[str], np.ndarray] | None = None,
    min_score: float = 0.12,
    trial_signals: frozenset[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Score rows and partition into kept vs rejected by min_score."""
    if trial_signals:
        from core.knowledge.ranking.trial_grounding import trial_grounding_boost

    kept: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    for row in rows:
        copy = dict(row)
        rel = score_evidence_row(
            copy,
            query=query,
            query_vector=query_vector,
            embed_fn=embed_fn,
        )
        if trial_signals:
            boost = trial_grounding_boost(copy, trial_signals)
            if boost:
                copy["_trial_grounding_boost"] = boost
                rel = min(1.0, rel + boost)
        copy["_scientific_relevance"] = rel
        if rel >= min_score:
            kept.append(copy)
        else:
            rejected.append(copy)
    kept.sort(key=lambda r: float(r.get("_scientific_relevance") or 0.0), reverse=True)
    return kept, rejected
