"""
Deterministic query–snippet relevance helpers for retrieval channels.

Pure functions; no Qt, no LanceDB, no network I/O.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from typing import Any, Callable, Optional

import numpy as np

DEFAULT_WEB_MIN_TOKEN_OVERLAP = 0.15
DEFAULT_WEB_MIN_SEMANTIC_SCORE = 0.30

_WORD_RE = re.compile(r"[^\W_]+")


def _is_cjk(ch: str) -> bool:
    o = ord(ch)
    return (
        0x3040 <= o <= 0x30FF  # hiragana, katakana
        or 0x3400 <= o <= 0x4DBF  # CJK extension A
        or 0x4E00 <= o <= 0x9FFF  # CJK unified ideographs
        or 0xF900 <= o <= 0xFAFF  # CJK compatibility ideographs
        or 0xAC00 <= o <= 0xD7AF  # Hangul syllables
        or 0x20000 <= o <= 0x2FA1F  # CJK extensions B and later
    )


@lru_cache(maxsize=4096)
def _char_class(ch: str) -> str:
    if ch.isascii():
        return "ascii"
    if _is_cjk(ch):
        return "cjk"
    if "LATIN" in unicodedata.name(ch, ""):
        return "latin"
    # Letters of other scripts; anything else (sub- and superscript digits,
    # symbols) separates words, as it did before S39.
    return "other" if ch.isalpha() else "separator"


def lexical_tokens(text: str, min_len: int) -> set[str]:
    """Lower-cased word tokens for the lexical relevance checks (plan S39, D79).

    * ASCII letters and digits: words of at least ``min_len`` characters, as the
      former ``[a-z0-9]{n,}`` pattern found them. Accented Latin letters still
      split a word (``"Mindestlohnerhöhungen"`` → ``"mindestlohnerh"``,
      ``"hungen"``), so Latin-script questions score exactly as before.
    * Chinese, Japanese and Korean runs, which carry no spaces between words:
      overlapping character pairs (a single character stays as it is).
    * Letters of any other script (Cyrillic, Greek, Arabic, …): words of at
      least ``min_len`` characters. Other characters (``"₁₀"``, ``"²"``)
      separate words.

    Before S39 a question without ASCII letters or digits had no tokens, so the
    web filter and the scholarly fallback rejected every row (V114, V116).
    """
    out: set[str] = set()
    for word in _WORD_RE.findall((text or "").lower()):
        if word.isascii():
            if len(word) >= min_len:
                out.add(word)
            continue
        run = ""
        cls: str | None = None
        for ch in word + "\0":
            c = _char_class(ch) if ch != "\0" else None
            if c == cls and ch != "\0":
                run += ch
                continue
            if run:
                if cls == "cjk":
                    if len(run) > 1:
                        out.update(run[i : i + 2] for i in range(len(run) - 1))
                    else:
                        out.add(run)
                elif cls in ("ascii", "other") and len(run) >= min_len:
                    out.add(run)
            run, cls = ch, c
    return out


def _token_set(text: str) -> set[str]:
    return lexical_tokens(text, 2)


_WEB_META_STOPWORDS: frozenset[str] = frozenset(
    {
        "online",
        "search",
        "web",
        "internet",
        "answer",
        "please",
        "also",
        "nice",
        "would",
        "can",
        "you",
        "the",
        "for",
        "an",
        "do",
        "a",
        "yes",
        "that",
    }
)


def _query_tokens_for_relevance(query: str) -> set[str]:
    tokens = _token_set(query)
    if not tokens:
        return set()
    stripped = tokens - _WEB_META_STOPWORDS
    if len(stripped) >= 2:
        return stripped
    if stripped:
        return stripped
    return set()


def query_snippet_token_overlap(query: str, snippet: str) -> float:
    """Fraction of query tokens present in snippet (0.0–1.0)."""
    q_tokens = _query_tokens_for_relevance(query)
    s_tokens = _token_set(snippet)
    if not q_tokens:
        return 0.0
    if not s_tokens:
        return 0.0
    return len(q_tokens & s_tokens) / len(q_tokens)


def passes_web_relevance_gate(
    query: str,
    title: str,
    snippet: str,
    *,
    min_ratio: float = DEFAULT_WEB_MIN_TOKEN_OVERLAP,
) -> bool:
    combined = f"{title or ''} {snippet or ''}".strip()
    return query_snippet_token_overlap(query, combined) >= min_ratio


def _semantic_score_from_vectors(
    query_vector: np.ndarray,
    text_vector: np.ndarray,
) -> float:
    q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
    t = np.asarray(text_vector, dtype=np.float32).reshape(-1)
    if q.size == 0 or t.size == 0 or q.shape != t.shape:
        return 0.0
    q_norm = float(np.linalg.norm(q))
    t_norm = float(np.linalg.norm(t))
    if q_norm <= 1e-9 or t_norm <= 1e-9:
        return 0.0
    cosine = float(np.dot(q, t) / (q_norm * t_norm))
    return max(0.0, min(1.0, cosine))


def filter_web_results(
    query: str,
    items: list[dict[str, Any]],
    *,
    min_token_ratio: float = DEFAULT_WEB_MIN_TOKEN_OVERLAP,
    query_vector: Optional[np.ndarray] = None,
    embed_text_fn: Optional[Callable[[str], np.ndarray]] = None,
    min_semantic_score: float = DEFAULT_WEB_MIN_SEMANTIC_SCORE,
    use_embedding_gate: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Drop web hits that fail lexical (and optional embedding) relevance vs ``query``.

    Returns (kept_items, diagnostics_dict).
    """
    raw_count = len(items or [])
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    use_embed = bool(
        use_embedding_gate
        and query_vector is not None
        and embed_text_fn is not None
    )

    for item in items or []:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        snippet = str(item.get("snippet") or "").strip()
        token_overlap = query_snippet_token_overlap(
            query, f"{title} {snippet}".strip()
        )
        semantic_score: Optional[float] = None
        passes_token = token_overlap >= min_token_ratio
        passes_semantic = True
        if use_embed:
            body = f"{title}\n{snippet}".strip()
            if body:
                try:
                    text_vector = embed_text_fn(body)
                    semantic_score = _semantic_score_from_vectors(
                        query_vector, text_vector
                    )
                    passes_semantic = semantic_score >= min_semantic_score
                except Exception:
                    passes_semantic = passes_token
            else:
                passes_semantic = False

        if passes_token and passes_semantic:
            row = dict(item)
            if semantic_score is not None:
                row["_web_semantic_score"] = round(semantic_score, 4)
            row["_web_token_overlap"] = round(token_overlap, 4)
            kept.append(row)
        else:
            dropped.append(
                {
                    "title": title[:80],
                    "token_overlap": round(token_overlap, 4),
                    "semantic_score": (
                        round(semantic_score, 4)
                        if semantic_score is not None
                        else None
                    ),
                }
            )

    diagnostics = {
        "web_results_raw_count": raw_count,
        "web_results_kept_count": len(kept),
        "web_relevance_min_overlap": min_token_ratio,
        "web_relevance_dropped": dropped,
        "web_relevance_embedding_gate": use_embed,
    }
    if use_embed:
        diagnostics["web_relevance_min_semantic"] = min_semantic_score
    return kept, diagnostics
