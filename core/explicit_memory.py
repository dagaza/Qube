"""Save what the user asks Qube to remember, before the reply is written (docs/user_instructions_plan.md, U26a).

"Remember that ..." is a request, so it is carried out on the chat turn itself: with **Enable Memory Enrichment &
Reflection** on or off, and without a chat or background model. The reply confirms only what was saved; when nothing
was, Qube writes the reply itself (``not_saved_reply``), so no model can claim otherwise.

What Qube picks up by itself stays with ``EnrichmentWorker``. Both write rows built by ``new_fact_payload``.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any

from core.lance_row_id import LANCE_ROW_ID_SELECT, lance_row_delete_filter, lance_row_id
from core.memory_filters import derive_memory_tier, detect_explicit_remember, merge_action_boundary_fields
from core.preference_inference import apply_inferred_to_profile, classify_preference_from_fact

logger = logging.getLogger("Qube.ExplicitMemory")

MAX_FACT_CHARS = 300
MAX_STRENGTH = 50
EXPLICIT_CONFIDENCE = 0.95

REASON_REPROCESSING = "reprocessing"
REASON_NO_SEARCH_MODEL = "no_search_model"
REASON_TOO_LONG = "too_long"
REASON_WRITE_FAILED = "write_failed"


@dataclass(frozen=True)
class ExplicitSaveResult:
    saved: bool
    reason: str = ""  # why not, one of REASON_*
    chars: int = 0


def explicit_fact(body: str, user_text: str) -> dict[str, Any]:
    """The typed fact for a request to remember ``body``, found in the message ``user_text``."""
    return {
        "subject": "third_party",
        "source_role": "user",
        "durability": "long_term",
        "category": "knowledge",
        "content": body,
        "provenance_quote": (user_text or "").strip(),
        "confidence": EXPLICIT_CONFIDENCE,
        "_explicit_remember": True,
    }


def new_fact_payload(
    fact: dict[str, Any],
    *,
    origin: str,
    cluster: str,
    session_id: str,
    source_message_ids: list,
    links_to_document_ids: list,
    now_ts: int,
) -> dict[str, Any]:
    """The JSON payload of a new memory row, with every counter at its start value."""
    confidence = float(fact.get("confidence", 0.0))
    payload = {
        "type": "fact",
        "category": str(fact.get("category") or "context").strip().lower(),
        "content": str(fact.get("content") or "").strip(),
        "confidence": confidence,
        # typed schema (Phase A)
        "subject": str(fact.get("subject") or "").strip().lower(),
        "source_role": str(fact.get("source_role") or "").strip().lower(),
        "durability": str(fact.get("durability") or "long_term").strip().lower(),
        "provenance_quote": (fact.get("provenance_quote") or "").strip(),
        # Phase B provenance
        "source_session_id": session_id,
        "source_message_ids": list(source_message_ids),
        "origin": origin,
        "links_to_document_ids": list(links_to_document_ids),
        # v5 core
        "strength": 1,
        # clustering (embedding-based)
        "cluster": cluster,
        # v6 importance + decay
        "importance": confidence,
        "decay": 1.0,
        # Phase C usage counters + reflection bookkeeping
        "times_retrieved": 0,
        "times_cited_positively": 0,
        "last_used_at": now_ts,
        "last_reflected_at": 0,
        "flagged_for_review": False,
        "timestamp": now_ts,
        "first_seen_at": now_ts,
        "retrieval_query_fps": [],
        "unique_query_count": 0,
        "retrieval_days": [],
        "retrieval_score_sum": 0.0,
        "retrieval_score_count": 0,
        "times_salvage_considered": 0,
        "times_episode_overlap": 0,
    }
    if fact.get("_explicit_remember"):
        payload["_explicit_remember"] = True
    return payload


def _same_text(a: str, b: str) -> bool:
    return " ".join(a.lower().split()).rstrip(".!") == " ".join(b.lower().split()).rstrip(".!")


def is_requested_memory(payload: dict[str, Any]) -> bool:
    """True for a fact the user asked Qube to remember, which only the user removes (UV140).

    Rows saved before U26a carry no mark; they hold the message they came from, and its request is their content.
    """
    if payload.get("_explicit_remember"):
        return True
    if payload.get("origin") != "user_stated" or payload.get("category") != "knowledge":
        return False
    body = detect_explicit_remember(str(payload.get("provenance_quote") or ""))
    return bool(body) and _same_text(body, str(payload.get("content") or ""))


def _nearest_memories(store, vector) -> list[dict]:
    try:
        return (
            store.table.search(vector)
            .select(LANCE_ROW_ID_SELECT)
            .where("source LIKE 'qube_memory::%'")
            .limit(5)
            .to_list()
        )
    except Exception as e:
        logger.debug("[ExplicitMemory] search for an earlier copy failed: %s", e)
        return []


def _payload_of(row: dict) -> dict:
    try:
        payload = json.loads(row.get("text") or "{}")
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def save_explicit_fact(
    body: str,
    *,
    user_text: str,
    embedder,
    store,
    session_id: str = "",
    message_id=None,
) -> ExplicitSaveResult:
    """Save ``body`` to memory now. Never raises.

    Unlike facts Qube extracts itself, a request isn't checked against the list of deleted memories (asking again
    overrides the deletion), and only the same text replaces an earlier row: no model decides here whether two facts
    are the same, so nothing else the user saved can be lost. The new row is written before the old one is removed.
    """
    from core.reindex_state import is_reindex_in_progress

    content = (body or "").strip()
    chars = len(content)

    def failed(reason: str) -> ExplicitSaveResult:
        logger.warning("[ExplicitMemory] not saved: %s (%d characters)", reason, chars)
        return ExplicitSaveResult(False, reason, chars)

    if chars > MAX_FACT_CHARS:
        return failed(REASON_TOO_LONG)
    if is_reindex_in_progress():
        return failed(REASON_REPROCESSING)
    if embedder is None or store is None:
        return failed(REASON_NO_SEARCH_MODEL)

    try:
        fact = explicit_fact(content, user_text)
        vector = embedder.embed_query(content)
        now_ts = int(time.time())
        earlier = [
            (row, old)
            for row, old in ((r, _payload_of(r)) for r in _nearest_memories(store, vector))
            if old.get("_explicit_remember") or old.get("category") == "knowledge"
            if _same_text(str(old.get("content") or ""), content)
        ]
        payload = new_fact_payload(
            fact,
            origin="user_stated",
            cluster=f"knowledge::m_{now_ts}_{message_id or 0}",
            session_id=str(session_id or ""),
            source_message_ids=[message_id] if message_id else [],
            links_to_document_ids=[],
            now_ts=now_ts,
        )
        if earlier:
            old = earlier[0][1]
            payload["strength"] = min(int(old.get("strength") or 1) + 1, MAX_STRENGTH)
            payload["cluster"] = old.get("cluster") or payload["cluster"]
            for key in ("times_retrieved", "times_cited_positively", "first_seen_at"):
                payload[key] = int(old.get(key) or payload[key])
        merge_action_boundary_fields(fact, payload)
        kind, profile_key = classify_preference_from_fact(payload)
        payload["preference_kind"] = kind
        if profile_key:
            payload["profile_key"] = profile_key
        tier = derive_memory_tier({**fact, "origin": "user_stated"})
        store.table.add(
            [
                {
                    "text": json.dumps(payload),
                    "vector": vector,
                    "source": f"qube_memory::{tier}::{payload['category']}",
                    "chunk_id": 0,
                }
            ]
        )
    except Exception:
        logger.exception("[ExplicitMemory] write failed")
        return failed(REASON_WRITE_FAILED)

    # Saved. What follows only tidies up, so a failure here doesn't change the reply.
    for row, _old in earlier:
        try:
            row_filter = lance_row_delete_filter(lance_row_id(row))
            if row_filter:
                store.table.delete(row_filter)
        except Exception as e:
            logger.debug("[ExplicitMemory] earlier copy not removed: %s", e)
    if payload["preference_kind"] == "presentation":
        try:
            apply_inferred_to_profile(payload, confidence=EXPLICIT_CONFIDENCE)
        except Exception as e:
            logger.debug("[ExplicitMemory] profile not updated: %s", e)
    logger.info("[ExplicitMemory] saved (%d characters)", chars)
    return ExplicitSaveResult(True, "", chars)


def not_saved_reply(result: ExplicitSaveResult) -> str:
    """What Qube answers, without a model, when a request to remember something wasn't carried out."""
    if result.reason == REASON_TOO_LONG:
        return (
            f"I couldn't save that to memory: it has {result.chars} characters, and a memory can have at most "
            f"{MAX_FACT_CHARS}. Please send a shorter version, or split it into several."
        )
    if result.reason == REASON_REPROCESSING:
        return (
            "I couldn't save that to memory: your library is being reprocessed, and memory is paused until it's done. "
            "Please ask me again afterwards."
        )
    if result.reason == REASON_NO_SEARCH_MODEL:
        return (
            "I couldn't save that to memory: it needs Qube's search model, which isn't loaded. "
            "Please ask me again once it is."
        )
    return "I couldn't save that to memory: writing it failed. Please try again. If it keeps failing, restart Qube."


__all__ = [
    "ExplicitSaveResult",
    "MAX_FACT_CHARS",
    "MAX_STRENGTH",
    "REASON_NO_SEARCH_MODEL",
    "REASON_REPROCESSING",
    "REASON_TOO_LONG",
    "REASON_WRITE_FAILED",
    "explicit_fact",
    "is_requested_memory",
    "new_fact_payload",
    "not_saved_reply",
    "save_explicit_fact",
]
