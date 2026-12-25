"""Facts the user asked Qube to remember, on a plain chat turn (docs/user_instructions_plan.md, U26b; UV135, UD116).

A plain chat turn searches preferences and context only, so a fact from "Remember that ..." was found on recall turns
and nowhere else. This search looks at those facts alone and keeps the few that bear on the question:

* scored by the relevance model: ``KEEP_SCORE`` or more. Stricter than recall's -6 (D55), since most chat turns need no
  fact at all;
* without it (off, not on disk, a language it can't score): a similarity cut for each search model. A custom search
  model has none, and then nothing is added.

Facts taken from documents stay out. Measured on 28 and 528 facts with 140 questions; the numbers are in the plan.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np

from core.lance_row_id import LANCE_ROW_ID_SELECT, lance_row_id
from core.memory_filters import is_memory_actionable

logger = logging.getLogger("Qube.StatedFacts")

CANDIDATES = 10
MAX_FACTS = 3
KEEP_SCORE = -2.0
SIMILARITY_CUTS = {"fast": 0.70, "balanced": 0.84, "power": 0.66}

# Requested facts are knowledge; one that Qube promoted for being used often keeps that category as a preference.
_WHERE = (
    "(source LIKE 'qube_memory::knowledge::%' OR source LIKE 'qube_memory::preference::knowledge%')"
    " AND text LIKE '%\"origin\": \"user_stated\"%'"
)


def _candidates(vector, store) -> list[tuple[str | None, str, float]]:
    """``(row id, fact, similarity)`` of the nearest facts the user stated, nearest first."""
    rows = store.table.search(vector).select(LANCE_ROW_ID_SELECT).where(_WHERE).limit(CANDIDATES).to_list()
    query = np.asarray(vector, dtype=np.float32).reshape(-1)
    out = []
    for row in rows:
        try:
            payload = json.loads(row.get("text") or "{}")
        except Exception:
            continue
        content = str(payload.get("content") or "").strip()
        if not content or not is_memory_actionable(payload):
            continue
        if payload.get("preference_kind") == "presentation":
            continue  # how replies should look is applied through the user's profile
        fact = np.asarray(row.get("vector"), dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(query) * np.linalg.norm(fact))
        out.append((lance_row_id(row), content, float(np.dot(query, fact)) / norm if norm else 0.0))
    return out


def _keep(question: str, found: list[tuple[str | None, str, float]], mode_id: str | None) -> list[tuple[int, float]]:
    """``(index, score)`` of the facts to use, best first."""
    from core.knowledge.ranking import rerank
    from core.knowledge.ranking.library_memory_gate import gate_passages
    from core.knowledge.ranking.library_memory_shadow import memory_passage
    from core.knowledge.ranking.sufficiency import SufficiencyThresholds

    if rerank.unavailable_reason(question) in (rerank.SKIP_NO_CONTENT, rerank.SKIP_EMPTY):
        return []  # "Thanks!": there is no question a fact could answer
    thresholds = SufficiencyThresholds(keep=KEEP_SCORE, strong=2.0, min_strong_for_sufficient=2)
    gate = gate_passages(question, [memory_passage(text) for _, text, _ in found], thresholds, calibration="memory")
    if gate is not None:
        return [(i, gate.scores[i]) for i in gate.kept_indices][:MAX_FACTS]
    cut = SIMILARITY_CUTS.get(str(mode_id or ""))
    if cut is None:
        return []
    ranked = sorted(((i, item[2]) for i, item in enumerate(found) if item[2] >= cut), key=lambda pair: -pair[1])
    return ranked[:MAX_FACTS]


def find_stated_facts(
    question: str,
    vector,
    store,
    *,
    mode_id: str | None,
    query_fingerprint: str | None = None,
) -> list[dict[str, Any]]:
    """Memory sources for the facts the user stated that bear on ``question``, best first. Never raises."""
    from core.reindex_state import is_reindex_in_progress

    if vector is None or store is None or not (question or "").strip() or is_reindex_in_progress():
        return []
    try:
        found = _candidates(vector, store)
        kept = _keep(question, found, mode_id) if found else []
    except Exception as e:
        logger.debug("[StatedFacts] search failed: %s", e)
        return []
    if not kept:
        return []
    from core.memory_usage_recorder import get_memory_usage_recorder

    recorder = get_memory_usage_recorder()
    sources = []
    for index, _score in kept:
        row_id, content, similarity = found[index]
        sources.append({"id": len(sources) + 1, "filename": "Memory: Knowledge", "content": content, "type": "memory",
                        "memory_id": row_id})
        if row_id:
            recorder.record_retrieved(str(row_id), query_fingerprint=query_fingerprint, retrieval_score=similarity)
    logger.info("[StatedFacts] %d of %d facts used on a chat turn", len(sources), len(found))
    return sources


def add_stated_facts(facts: list[dict[str, Any]], result: dict[str, Any]) -> dict[str, Any]:
    """``result`` of the plain-chat memory search with ``facts`` in front, each memory once."""
    if not facts:
        return result
    seen = {fact["content"] for fact in facts}
    others = [s for s in result.get("memory_sources") or [] if s.get("content") not in seen]
    sources = [*facts, *others]
    for i, source in enumerate(sources, start=1):
        source["id"] = i
    context = "\n".join(f"- {source['content']}" for source in sources)
    return {**result, "memory_context": context, "memory_sources": sources}


__all__ = ["CANDIDATES", "KEEP_SCORE", "MAX_FACTS", "SIMILARITY_CUTS", "add_stated_facts", "find_stated_facts"]
