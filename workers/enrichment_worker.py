from PyQt6.QtCore import QThread, QMutex, QMutexLocker, pyqtSignal
import logging
import time
import numpy as np
import json
import re
from queue import Queue, Empty

from core.explicit_memory import MAX_FACT_CHARS, MAX_STRENGTH, explicit_fact, is_requested_memory, new_fact_payload
from core.lance_row_id import LANCE_ROW_ID_SELECT, lance_row_delete_filter, lance_row_id
from core.preference_inference import (
    apply_inferred_to_profile,
    classify_preference_from_fact,
)
from core.memory_filters import (
    derive_memory_tier,
    detect_explicit_remember,
    is_assistant_failure_message,
    is_thin_content,
    merge_action_boundary_fields,
)
# T3.2 episode summary constants — exposed for testing + ``.cursorrules``
# reference. Turn cadence + idle window + summary length cap live here so
# unit tests can monkeypatch without touching the worker instance.
EPISODE_SUMMARY_TURN_CADENCE = 8
EPISODE_SUMMARY_IDLE_SEC = 15 * 60
# Plan S20 (V51, D32): the Qwen3 sidecar never answers SKIP for small talk, so a
# window whose user messages are this short is not summarised at all.
EPISODE_SUMMARY_MIN_USER_WORDS = 20
MAX_EPISODE_CHARS = 800
SALVAGE_MAX_MESSAGES = 24
SALVAGE_RATE_LIMIT_SEC = 5 * 60
DAILY_ROLLUP_IDLE_SEC = 24 * 60 * 60
MAX_EXTRACTION_RESCHEDULE_ATTEMPTS = 2
EXTRACTION_RESCHEDULE_BACKOFF_SEC = 2.0
from core.memory_usage_recorder import (
    KIND_CITED,
    KIND_RETRIEVED,
    get_memory_usage_recorder,
)
from core.memory_usage_drain import apply_usage_deltas_to_payload
from core.app_settings import get_enable_memory_v7_salvage
from core.log_text import size
from core.memory_negative_list import (
    DEFAULT_REJECT_DISTANCE,
    get_memory_negative_list,
)

logger = logging.getLogger("Qube.EnrichmentWorker")


# Allowed enum values for the Phase A typed extraction schema.
_ALLOWED_SUBJECTS = frozenset({"user", "third_party", "system"})
_ALLOWED_SOURCE_ROLES = frozenset({"user", "assistant", "derived"})
_ALLOWED_DURABILITY = frozenset({"long_term", "session", "transient"})
_ALLOWED_CATEGORIES = frozenset(
    {"preference", "identity", "project", "knowledge", "context"}
)


class EnrichmentWorker(QThread):
    """
    Async Atomic Memory Worker (Memory v6 - Phase A hardening).

    v6 Phase A upgrades on top of the v5.1 base:
    - Typed extraction schema (``subject``, ``source_role``, ``durability``,
      ``provenance_quote``) with explicit negative examples for the
      ``person_name`` and ``no internet`` regressions.
    - Role-aware preprocessing: assistant refusal / limitation messages are
      scrubbed before the extraction prompt is built so they cannot become
      memories.
    - Server-side validation that drops third-party content unless the user
      explicitly asked to remember it, drops system-subject claims, drops
      thin one-token stubs, and drops facts without provenance.
    - Explicit ``remember that ...`` bypass so that user-requested
      third-party / knowledge memories survive the subject filter.
    """

    extraction_finished = pyqtSignal(str, int)  # session_id, facts_stored

    def __init__(
        self,
        embedder,
        store,
        db,
        *,
        extraction_llm=None,
        cognition_llm=None,
        llm=None,
    ):
        super().__init__()

        if llm is not None and extraction_llm is None:
            extraction_llm = llm
        if cognition_llm is None:
            cognition_llm = extraction_llm
        self.extraction_llm = extraction_llm
        self.cognition_llm = cognition_llm
        self.llm = extraction_llm
        self.embedder = embedder
        self.store = store
        self.db = db

        self.queue = Queue()
        self.is_running = True
        self.is_processing = False
        self._last_facts_stored = 0

        self._enabled_mutex = QMutex()
        self._is_enabled = True

        self.MAX_MESSAGES = 12

        # Quality controls
        self.MIN_CONFIDENCE = 0.65
        self.MAX_FACT_LENGTH = MAX_FACT_CHARS

        # Similarity threshold for deduplication
        self.DUPLICATE_DISTANCE_THRESHOLD = 0.22

        # Reinforcement safety cap (prevents infinite growth)
        self.MAX_STRENGTH = MAX_STRENGTH

        # Phase B: nearest-neighbor cluster join threshold.
        # If the closest existing memory is within this vector distance we
        # adopt its cluster id; otherwise we mint a new cluster. Tuned a
        # little looser than the duplicate threshold so related-but-distinct
        # facts ("I like dark roast" vs "my favorite is arabica") can share
        # a cluster and trigger the contradiction judge.
        self.CLUSTER_JOIN_DISTANCE = 0.30

        # Phase C: maintenance cadences + thresholds.
        # USAGE_DRAIN_INTERVAL_SEC controls how often the recorder queue is
        # flushed to disk. DECAY_SWEEP_INTERVAL_SEC controls the periodic
        # decay/purge sweep. DECAY_PURGE_THRESHOLD is the cutoff below
        # which a memory is removed.
        self.USAGE_DRAIN_INTERVAL_SEC = 30.0
        self.DECAY_SWEEP_INTERVAL_SEC = 24 * 60 * 60.0
        self.DECAY_PURGE_THRESHOLD = 0.15
        self._last_usage_drain = 0.0
        self._last_decay_sweep = 0.0

        # T3.2 episode summary bookkeeping — per-session turn counter + last
        # turn wall-clock ts. The summariser fires on
        # (counter >= EPISODE_SUMMARY_TURN_CADENCE) OR
        # (idle > EPISODE_SUMMARY_IDLE_SEC since previous turn).
        self._session_turns_since_summary: dict[str, int] = {}
        self._session_last_turn_ts: dict[str, float] = {}
        self._salvage_last_ts: dict[str, float] = {}
        # D26: message ids already salvaged, per session (in memory; a restart
        # forgets them). Each dropped message is salvaged once.
        self._salvaged_ids: dict[str, set[str]] = {}
        self._last_daily_rollup_ts = 0.0

    # ============================================================
    # CLUSTERING (NOW ACTUALLY USED)
    # ============================================================

    def _get_cluster_key(self, content: str, category: str) -> str:
        """Legacy keyword-based cluster key.

        Retained as a fallback when the embedding-based cluster assignment
        in :meth:`_assign_cluster` fails (e.g. table not yet populated,
        vector search error). Phase B prefers the embedding join.
        """
        words = content.lower().split()

        key_terms = [w for w in words if len(w) > 6][:3]

        if not key_terms:
            key_terms = [category]

        return f"{category}::" + "_".join(key_terms)

    def _assign_cluster(self, vector, category: str) -> str | None:
        """Phase B: embedding-based cluster assignment.

        Finds the nearest existing memory by vector distance on the full
        memory table. If the top hit is within ``CLUSTER_JOIN_DISTANCE`` we
        adopt its ``cluster`` id so related facts share a cluster (enabling
        the contradiction judge to see them together). Otherwise we mint a
        new uuid-based cluster id. No centroid storage is needed — cluster
        identity is purely nearest-neighbor join, which LanceDB supports
        efficiently.

        Returns ``None`` on error so the caller can fall back to the
        keyword-length heuristic.
        """
        try:
            results = (
                self.store.table
                .search(vector)
                .where("source LIKE 'qube_memory::%'")
                .limit(3)
                .to_list()
            )
        except Exception as e:
            logger.debug(f"[Memory v6] _assign_cluster search failed: {e}")
            return None

        if results:
            top = results[0]
            dist = top.get("_distance", 1.0)
            if dist is not None and dist < self.CLUSTER_JOIN_DISTANCE:
                try:
                    old_payload = json.loads(top.get("text", "{}") or "{}")
                except Exception:
                    old_payload = {}
                old_cluster = old_payload.get("cluster")
                if old_cluster:
                    return str(old_cluster)

        import uuid as _uuid
        return f"{category}::c_{_uuid.uuid4().hex[:12]}"

    # ============================================================
    # CONTRADICTION DETECTION
    # ============================================================

    def _is_contradiction(self, a: str, b: str) -> bool:
        """Legacy rule-based contradiction detector.

        Retained as a last-resort fallback; Phase B's
        :meth:`_judge_contradiction` prefers a Jaccard fast-path and a
        short LLM micro-call.
        """
        a, b = (a or "").lower(), (b or "").lower()

        pairs = [
            ("likes", "dislikes"),
            ("prefer", "avoid"),
            ("use", "stopped"),
            ("is", "is not"),
            ("works with", "does not use"),
        ]

        return any(x in a and y in b or y in a and x in b for x, y in pairs)

    def _jaccard(self, a: str, b: str) -> float:
        """Simple token-set Jaccard similarity, used as the fast path of
        the two-stage contradiction judge."""
        ta = {t for t in re.findall(r"\w+", (a or "").lower()) if t}
        tb = {t for t in re.findall(r"\w+", (b or "").lower()) if t}
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / len(ta | tb)

    def _judge_contradiction(self, old_content: str, new_content: str) -> str:
        """Phase B two-stage classifier.

        Returns one of:
          - ``"duplicate"``    : same fact, reinforce strength (do not re-insert)
          - ``"contradiction"``: new fact replaces old (delete old, insert new)
          - ``"complement"``   : facts coexist (keep old, insert new)

        Stage 1 — cheap Jaccard fast path:
          - near-identical text (>= 0.85) is treated as duplicate.
        Stage 2 — LLM micro-call:
          - short prompt, single-word answer, ~10 max tokens. Falls back to
            the legacy rule-based ``_is_contradiction`` on any LLM failure.
        """
        old_s = (old_content or "").strip()
        new_s = (new_content or "").strip()
        if not old_s or not new_s:
            return "complement"

        jaccard = self._jaccard(old_s, new_s)
        if jaccard >= 0.85:
            return "duplicate"

        judge_prompt = (
            "You classify the relationship between two short facts ABOUT THE SAME USER.\n"
            "Respond with EXACTLY one word: duplicate, contradiction, or complement.\n"
            " - duplicate    : A and B assert the same thing (paraphrase).\n"
            " - contradiction: A and B directly conflict; B should replace A.\n"
            " - complement   : A and B are compatible and both can be true.\n\n"
            f"A: {old_s}\n"
            f"B: {new_s}\n\n"
            "Answer:"
        )
        try:
            from core.sidecar_types import SidecarTask

            result = self.cognition_llm.complete(
                SidecarTask.contradiction_judge,
                timeout_sec=60.0,
                old_content=old_s,
                new_content=new_s,
            )
            if result.ok and result.parsed:
                verdict = str(result.parsed.get("verdict") or "").strip().lower()
                if verdict in ("duplicate", "contradiction", "complement"):
                    return verdict
            raw = (result.text or "").strip().lower()
        except Exception as e:
            logger.debug(f"[Memory v6] contradiction judge LLM failed: {e}")
            return "contradiction" if self._is_contradiction(old_s, new_s) else "duplicate"

        raw_first = raw.split()[0] if raw else ""
        if raw_first.startswith("duplicate"):
            return "duplicate"
        if raw_first.startswith("contradict"):
            return "contradiction"
        if raw_first.startswith("complement"):
            return "complement"

        if "contradict" in raw:
            return "contradiction"
        if "duplicate" in raw:
            return "duplicate"
        if "complement" in raw or "compatible" in raw:
            return "complement"

        return "contradiction" if self._is_contradiction(old_s, new_s) else "duplicate"

    # ============================================================
    # PUBLIC API
    # ============================================================

    def enqueue(self, session_id_or_payload) -> None:
        """Queue a session for extraction.

        Accepts either a bare ``session_id`` (legacy) or a dict payload
        containing ``{session_id, last_user_msg_id, last_assistant_msg_id,
        rag_chunk_ids, skip_enrichment, enrichment_mode, skip_reason}``
        (Phase B per-turn context + T3.3 tool-aware skip plumbing). When a
        payload is provided the worker will extract only from the exact
        user+assistant pair that ended the turn, and each stored fact will
        carry the matching provenance + ``links_to_document_ids``.

        T3.3 fields:
            - ``skip_enrichment`` (bool, default False): when True the
              extractor is short-circuited. Cadence-based maintenance
              (usage drain, decay sweep) still runs.
            - ``enrichment_mode`` (str, optional): one of ``full`` /
              ``explicit_only`` / ``skip``. ``explicit_only`` skips the
              extractor LLM call but still lets the explicit-remember
              bypass seed its knowledge fact.
            - ``skip_reason`` (str, optional): diagnostic only.
        """
        if not self._is_enabled_read():
            logger.debug("[Memory v6] enqueue ignored — enrichment disabled")
            return
        if isinstance(session_id_or_payload, dict):
            payload = dict(session_id_or_payload)
            if not payload.get("session_id"):
                return
            self.queue.put(payload)
        else:
            if not session_id_or_payload:
                return
            self.queue.put(str(session_id_or_payload))

    def set_enabled(self, enabled: bool) -> None:
        """Toggle enrichment from the main thread; worker stays alive when disabled."""
        enabled = bool(enabled)
        with QMutexLocker(self._enabled_mutex):
            was_enabled = self._is_enabled
            self._is_enabled = enabled
        if was_enabled and not enabled:
            dropped = self._drain_queue()
            if dropped:
                logger.info(
                    "[Memory v6] enrichment disabled; dropped %d queued turn(s)",
                    dropped,
                )
        logger.debug("[Memory v5.1] enrichment enabled=%s", self._is_enabled)

    def _drain_queue(self) -> int:
        """Drop all pending extraction jobs (non-blocking). Returns count dropped."""
        dropped = 0
        while True:
            try:
                self.queue.get_nowait()
                dropped += 1
            except Empty:
                break
        return dropped

    def _is_enabled_read(self) -> bool:
        with QMutexLocker(self._enabled_mutex):
            return self._is_enabled

    def _extraction_was_preempted(self) -> bool:
        checker = getattr(self.extraction_llm, "was_last_native_job_cancelled", None)
        return bool(checker()) if callable(checker) else False

    def _reschedule_turn(self, payload: dict) -> bool:
        attempt = int(payload.get("reschedule_attempt") or 0)
        session_id = str(payload.get("session_id") or "")
        if attempt >= MAX_EXTRACTION_RESCHEDULE_ATTEMPTS:
            logger.warning(
                "[Memory v6] extraction preempted; reschedule cap reached session=%s",
                session_id,
            )
            return False
        retry = dict(payload)
        retry["reschedule_attempt"] = attempt + 1
        time.sleep(EXTRACTION_RESCHEDULE_BACKOFF_SEC)
        self.queue.put(retry)
        logger.info(
            "[Memory v6] extraction preempted; rescheduled attempt=%d session=%s",
            attempt + 1,
            session_id,
        )
        return True

    def _wait_for_chat_llm_idle(self) -> bool:
        """
        Avoid concurrent blocking requests to the local LLM (single-slot servers).
        Returns False if we give up after a long wait (skip this extraction).
        """
        deadline = time.time() + 300.0
        while self.extraction_llm.isRunning():
            if time.time() > deadline:
                logger.warning(
                    "[Memory v5.1] Chat LLM still busy after 300s; skipping extraction for this turn"
                )
                return False
            self.msleep(100)
        return True

    def stop(self):
        self.is_running = False

    # ============================================================
    # MAIN LOOP
    # ============================================================

    def run(self):
        logger.info("[Memory v6] Worker started.")

        # Run the first decay sweep early so old payloads (without Phase C
        # fields) get migrated and stale rows are pruned at startup.
        self._last_decay_sweep = time.time()

        while self.is_running:
            enabled = self._is_enabled_read()
            item = None
            try:
                if enabled:
                    try:
                        item = self.queue.get(timeout=0.5)
                    except Empty:
                        pass
                else:
                    self.msleep(500)

                if item is not None:
                    self.is_processing = True
                    if isinstance(item, dict):
                        # T3.3: honour the per-turn skip flag emitted by
                        # LLMWorker. Maintenance (usage drain + decay sweep)
                        # is cadence-driven and stays on its own timers via
                        # the ``finally`` block below.
                        if item.get("skip_enrichment"):
                            logger.info(
                                "[Memory v6] enrichment skipped for session=%s reason=%r",
                                item.get("session_id"),
                                item.get("skip_reason") or "unspecified",
                            )
                        elif str(item.get("enrichment_mode") or "").lower() == "salvage":
                            if get_enable_memory_v7_salvage():
                                self._process_salvage(item)
                            else:
                                logger.debug("[Memory v7] salvage disabled via settings")
                        else:
                            self._process_turn(item)
                    else:
                        self._process_session(item)
                else:
                    # Idle tick — maintenance runs even when extraction is disabled.
                    self._maybe_drain_usage_recorder()
                    self._maybe_run_decay_sweep()
                    self._maybe_daily_episode_rollup()

            except Exception as e:
                logger.error(f"[Memory v6] Loop error: {e}")

            finally:
                self.is_processing = False
                if item is not None:
                    self._maybe_drain_usage_recorder()
                    self._maybe_run_decay_sweep()

    # ============================================================
    # PIPELINE
    # ============================================================

    def _process_turn(self, payload: dict) -> None:
        """Phase B per-turn extraction path.

        Narrows extraction to just the user + assistant pair that ended this
        turn so ``source_message_ids`` on each stored memory points at
        exactly those two messages, and so ``links_to_document_ids``
        accurately reflects the RAG chunks that were in context.
        """
        session_id = str(payload.get("session_id") or "")
        if not session_id:
            return

        last_user_msg_id = payload.get("last_user_msg_id")
        last_assistant_msg_id = payload.get("last_assistant_msg_id")
        rag_chunk_ids = list(payload.get("rag_chunk_ids") or [])

        # T3.3: ``enrichment_mode`` from LLMWorker controls whether we run
        # the normal extractor (``full``), only the explicit-remember
        # bypass (``explicit_only``), or nothing at all (``skip``). The
        # ``skip`` case is already short-circuited in ``run()`` before we
        # reach this method, but we still guard defensively here.
        mode = str(payload.get("enrichment_mode") or "full").lower()
        if mode not in ("full", "explicit_only", "skip"):
            mode = "full"
        if mode == "skip":
            return

        # U26a: the chat turn already saved what the user asked to remember, or told them it couldn't. There is nothing
        # left to store; keep the turn's place in the episode cadence and report the save.
        saved_in_turn = payload.get("explicit_remember_saved")
        if mode == "explicit_only" and saved_in_turn is not None:
            if saved_in_turn:
                try:
                    self._maybe_summarise_session(session_id)
                except Exception as e:
                    logger.debug(f"[Memory v6] episode summariser failed: {e}")
                self.extraction_finished.emit(session_id, 1)
            return

        if not self._wait_for_chat_llm_idle():
            return

        try:
            all_messages = self.db.get_session_history(session_id) or []
        except Exception as e:
            logger.error(f"[Memory v6] DB error (turn): {e}")
            return

        if not all_messages:
            return

        # Scope to just the user+assistant pair for this turn when we have ids.
        turn_messages: list[dict]
        if last_user_msg_id or last_assistant_msg_id:
            turn_messages = [
                m
                for m in all_messages
                if m.get("id") in {last_user_msg_id, last_assistant_msg_id}
            ]
            turn_messages.sort(
                key=lambda m: (
                    0 if m.get("id") == last_user_msg_id else 1
                )
            )
        else:
            turn_messages = all_messages[-2:]

        if not turn_messages:
            return

        self._extract_and_store(
            session_id=session_id,
            messages=turn_messages,
            last_user_msg_id=last_user_msg_id,
            last_assistant_msg_id=last_assistant_msg_id,
            rag_chunk_ids=rag_chunk_ids,
            mode=mode,
            reschedule_payload=payload,
        )
        stored = getattr(self, "_last_facts_stored", 0)
        self.extraction_finished.emit(session_id, int(stored))
        self._last_facts_stored = 0

    def _process_salvage(self, payload: dict) -> None:
        """v7: extract durable facts from messages dropped by history windowing.

        D26: the worker sends every message id the message window and S17's
        token fit dropped, oldest first. A run takes the oldest ones this
        session has not salvaged yet, up to ``SALVAGE_MAX_MESSAGES``, so each
        message is salvaged once and its facts are not reinforced again on
        every later turn. A run that is rate-limited, waits in vain for the
        chat model or cannot read the session marks nothing.
        """
        session_id = str(payload.get("session_id") or "")
        done = self._salvaged_ids.get(session_id) or set()
        msg_ids = [
            mid
            for mid in dict.fromkeys(str(i) for i in (payload.get("salvage_message_ids") or []) if i)
            if mid not in done
        ][:SALVAGE_MAX_MESSAGES]
        if not session_id or not msg_ids:
            return

        now = time.time()
        last = self._salvage_last_ts.get(session_id, 0.0)
        if now - last < SALVAGE_RATE_LIMIT_SEC:
            logger.debug("[Memory v7] salvage rate-limited session=%s", session_id)
            return
        self._salvage_last_ts[session_id] = now

        if not self._wait_for_chat_llm_idle():
            return

        try:
            all_messages = self.db.get_session_history(session_id) or []
        except Exception as e:
            logger.error("[Memory v7] salvage DB error: %s", e)
            return

        id_set = set(msg_ids)
        messages = [m for m in all_messages if str(m.get("id")) in id_set]
        self._salvaged_ids.setdefault(session_id, set()).update(msg_ids)
        if not messages:
            return

        messages.sort(key=lambda m: all_messages.index(m) if m in all_messages else 0)
        scrubbed = self._scrub_assistant_failures(messages)
        conversation = "\n".join(
            f"{m.get('role') or 'user'}: {m.get('content') or ''}" for m in scrubbed
        )
        if not conversation.strip():
            return

        prompt = self._build_salvage_prompt(conversation)
        raw = self._generate_memory(prompt)
        facts = self._extract_json_facts(raw)
        if not facts:
            logger.info("[Memory v7] salvage found no new facts session=%s", session_id)
            return

        self._store_facts(
            facts,
            {
                "session_id": session_id,
                "source_message_ids": [m.get("id") for m in messages if m.get("id")],
                "links_to_document_ids": [],
                "conversation_text": conversation,
                "salvage_mode": True,
            },
        )
        stored = getattr(self, "_last_facts_stored", 0)
        logger.info("[Memory v7] salvage stored %d fact(s) session=%s", stored, session_id)
        self._last_facts_stored = 0

    def _build_salvage_prompt(self, conversation: str) -> str:
        return f"""Extract ONLY durable user facts from this conversation segment that may not
have been stored yet. Skip duplicates of obvious preferences already implied.
Return [] when nothing new qualifies.

{self._build_extraction_rules_block()}

Conversation:
{conversation}
"""

    def _build_extraction_rules_block(self) -> str:
        return """Rules:
- ONLY extract durable facts about the user (preferences, identity, long-term knowledge).
- Optional action-boundary fields when the user states timing/approval constraints:
  expires_at (unix epoch int), safe_to_act_after (unix epoch int),
  action_constraints (short plain text), authority ("user"|"system"|"third_party").
- NEVER extract assistant limitations or thin stubs.

Return JSON ONLY:
[
  {
    "subject": "user" | "third_party" | "system",
    "source_role": "user" | "assistant" | "derived",
    "durability": "long_term" | "session" | "transient",
    "category": "preference" | "identity" | "project" | "knowledge" | "context",
    "content": "...",
    "provenance_quote": "...",
    "confidence": 0.0,
    "expires_at": null,
    "safe_to_act_after": null,
    "action_constraints": null,
    "authority": null
  }
]"""

    def _process_session(self, session_id: str):
        if not self._wait_for_chat_llm_idle():
            return

        try:
            all_messages = self.db.get_session_history(session_id)
            messages = all_messages[-self.MAX_MESSAGES:] if all_messages else []
        except Exception as e:
            logger.error(f"[Memory v6] DB error: {e}")
            return

        if not messages:
            return

        self._extract_and_store(
            session_id=session_id,
            messages=messages,
            last_user_msg_id=None,
            last_assistant_msg_id=None,
            rag_chunk_ids=[],
        )

    def _extract_and_store(
        self,
        *,
        session_id: str,
        messages: list[dict],
        last_user_msg_id,
        last_assistant_msg_id,
        rag_chunk_ids: list[str],
        mode: str = "full",
        reschedule_payload: dict | None = None,
    ) -> None:
        """Shared extraction path used by both whole-session and per-turn modes.

        All provenance + link fields are threaded down to ``_store_facts`` so
        Phase B's richer payload schema is populated uniformly.

        ``mode``: ``full`` (default) runs the normal extractor LLM call.
        ``explicit_only`` skips the extractor and only lets the
        explicit-remember bypass seed its knowledge fact — used on turns
        where the assistant's acknowledgement is cheap write-confirmation
        text and mining it would introduce third-party false positives.
        """
        if mode not in ("full", "explicit_only"):
            mode = "full"

        if mode == "explicit_only":
            # Skip the extractor LLM call; only the bypass below seeds a fact.
            facts: list[dict] = []
        else:
            raw = self._generate_memory(messages)
            if not raw and self._extraction_was_preempted():
                if reschedule_payload and self._reschedule_turn(reschedule_payload):
                    return
                facts = []
            else:
                facts = self._extract_json_facts(raw) if raw else []

        # Explicit "remember that ..." bypass. Even if the LLM extractor
        # returns nothing (or drops the user's explicit ask because
        # subject=third_party would otherwise be filtered), we pre-seed a
        # knowledge-category fact so the user-requested memory survives.
        last_user = next(
            (m for m in reversed(messages) if (m.get("role") or "") == "user"),
            None,
        )
        if last_user:
            user_text = last_user.get("content") or ""
            body = detect_explicit_remember(user_text)
            if body:
                facts = list(facts) + [explicit_fact(body, user_text)]
                logger.info(
                    "[Memory v6] explicit-remember bypass seeded (%s)",
                    size(body),
                )

        if not facts:
            self._last_facts_stored = 0
            return

        source_message_ids: list = []
        if last_user_msg_id:
            source_message_ids.append(last_user_msg_id)
        if last_assistant_msg_id:
            source_message_ids.append(last_assistant_msg_id)
        if not source_message_ids:
            # Fallback: use the ids we have from the message rows themselves.
            for m in messages:
                mid = m.get("id")
                if mid:
                    source_message_ids.append(mid)

        # Pass a normalized copy of the conversation text down to
        # ``_validate_fact`` so each candidate's ``provenance_quote`` can be
        # verified as a real substring of what was actually said. This kills
        # the small-LLM failure mode where the extractor copies a proper-noun
        # fact (e.g. "the user's sister is called <name>") straight from the
        # few-shot POSITIVE examples in the prompt.
        conversation_text = "\n".join(
            [(m.get("content") or "") for m in messages or []]
        )

        turn_context = {
            "session_id": session_id,
            "source_message_ids": source_message_ids,
            "rag_chunk_ids": [str(c) for c in (rag_chunk_ids or []) if c],
            "conversation_text": conversation_text,
        }
        self._last_facts_stored = self._store_facts(facts, turn_context=turn_context)

        # T3.2: after the atomic-fact flush, opportunistically summarise
        # the session into a single ``episode`` row. Cadence + idle window
        # are bounded inside the helper so a bad LLM response here cannot
        # block the atomic-fact path above.
        try:
            self._maybe_summarise_session(session_id)
        except Exception as e:
            logger.debug(f"[Memory v6] episode summariser failed: {e}")

    # ============================================================
    # T3.2: EPISODE SUMMARIES
    # ============================================================

    def _maybe_summarise_session(self, session_id: str) -> None:
        """Cadence-gated hook that may write a ``qube_memory::episode::%``
        row summarising the recent conversation.

        Fires when EITHER:
          - the per-session turn counter has reached
            ``EPISODE_SUMMARY_TURN_CADENCE`` turns since the last summary,
            OR
          - the session has been idle for more than
            ``EPISODE_SUMMARY_IDLE_SEC`` since the previous turn (in
            which case we summarise on the first turn back).

        Failures are logged at debug level; the atomic-fact pipeline is
        not affected.
        """
        if not session_id:
            return

        now = time.time()
        prev_ts = self._session_last_turn_ts.get(session_id)
        counter = self._session_turns_since_summary.get(session_id, 0) + 1
        self._session_turns_since_summary[session_id] = counter
        self._session_last_turn_ts[session_id] = now

        idle_fire = (
            prev_ts is not None
            and counter >= 2
            and (now - prev_ts) >= EPISODE_SUMMARY_IDLE_SEC
        )
        cadence_fire = counter >= EPISODE_SUMMARY_TURN_CADENCE

        if not (cadence_fire or idle_fire):
            return

        fired_reason = "cadence" if cadence_fire else "idle"
        try:
            self._summarise_session_now(session_id, reason=fired_reason)
        finally:
            self._session_turns_since_summary[session_id] = 0

    def _summarise_session_now(self, session_id: str, reason: str = "cadence") -> None:
        """Generate one episode summary for ``session_id`` and store it."""
        try:
            all_messages = self.db.get_session_history(session_id) or []
        except Exception as e:
            logger.debug(f"[Memory v6] episode history load failed: {e}")
            return
        if not all_messages:
            return

        # Bound the window to roughly the cadence window (user+assistant
        # pair per turn) so we never feed the full session into a small
        # summariser LLM.
        window = all_messages[-(EPISODE_SUMMARY_TURN_CADENCE * 2):]
        scrubbed = self._scrub_assistant_failures(window)
        if not scrubbed:
            return

        user_words = sum(
            len(str(m.get("content") or "").split())
            for m in scrubbed
            if (m.get("role") or "user") == "user"
        )
        if user_words < EPISODE_SUMMARY_MIN_USER_WORDS:
            logger.debug(
                "[Memory v6] episode summary skipped (small talk): %d user words < %d",
                user_words,
                EPISODE_SUMMARY_MIN_USER_WORDS,
            )
            return

        conversation = "\n".join(
            f"{m.get('role') or 'user'}: {m.get('content') or ''}"
            for m in scrubbed
        )
        if not conversation.strip():
            return

        try:
            from core.sidecar_types import SidecarTask

            result = self.cognition_llm.complete(
                SidecarTask.episode_summary,
                timeout_sec=120.0,
                conversation=conversation,
            )
        except Exception as e:
            logger.debug("[Memory v6] episode summariser failed: %s", e)
            return

        if not result.ok or not result.parsed:
            return

        summary = str(result.parsed.get("summary") or "").strip()
        topics = list(result.parsed.get("topics") or [])
        if not summary:
            logger.debug("[Memory v6] episode summariser returned no SUMMARY line")
            return

        summary_clean = summary.strip()
        if summary_clean.upper() == "SKIP":
            logger.debug("[Memory v6] episode summariser returned SKIP")
            return

        if is_thin_content(summary_clean):
            logger.debug("[Memory v6] episode summary rejected (thin_content)")
            return
        if is_assistant_failure_message(summary_clean):
            logger.debug("[Memory v6] episode summary rejected (assistant_failure)")
            return
        if len(summary_clean) > MAX_EPISODE_CHARS:
            summary_clean = summary_clean[:MAX_EPISODE_CHARS]

        msg_ids: list = [m.get("id") for m in window if m.get("id")]

        try:
            vector = self.embedder.embed_query(summary_clean)
        except Exception as e:
            logger.debug(f"[Memory v6] episode embed failed: {e}")
            return

        # Phase C negative-list reject: if the user already deleted a
        # near-identical episode summary, do not recreate it.
        try:
            neg_list = get_memory_negative_list()
            if neg_list.is_negative(vector, threshold=DEFAULT_REJECT_DISTANCE):
                logger.info(
                    "[Memory v6] episode summary dropped (negative_list, %s)",
                    size(summary_clean),
                )
                return
        except Exception:
            pass

        self._replace_episode_row(
            session_id=session_id,
            summary=summary_clean,
            topics=topics,
            source_message_ids=msg_ids,
            vector=vector,
            reason=reason,
            turn_count=len(window) // 2,
        )

    def _replace_episode_row(
        self,
        *,
        session_id: str,
        summary: str,
        topics: list[str],
        source_message_ids: list,
        vector,
        reason: str,
        turn_count: int,
    ) -> None:
        """Delete any existing episode row for ``session_id`` and write a
        fresh one. Episodes are "replace in place" per session — we only
        ever keep one episode row per session id so the Memory Manager
        view stays readable.
        """
        # Build the per-session source namespace used by retrieval policy.
        safe_session = (session_id or "unknown").replace("'", "''")
        source = f"qube_memory::episode::{safe_session}"

        # Delete any prior episode for this session (safe no-op if none).
        try:
            self.store.table.delete(f"source = '{source}'")
        except Exception as e:
            logger.debug(f"[Memory v6] episode replace-delete failed: {e}")

        now_ts = int(time.time())
        payload = {
            "type": "fact",
            "category": "episode",
            "content": summary,

            # typed schema reused for uniform Memory Manager rendering.
            "subject": "user",
            "source_role": "derived",
            "durability": "long_term",
            "provenance_quote": "",

            # Phase B provenance.
            "source_session_id": session_id,
            "source_message_ids": list(source_message_ids),
            "origin": "session_summary",
            "links_to_document_ids": [],

            # T3.2 episode-specific fields.
            "topics": list(topics),
            "turn_count": int(turn_count),
            "episode_reason": reason,

            # Reuse the standard bookkeeping so the Memory Manager +
            # retrieval ranking / decay pipeline don't need a special
            # case for episodes.
            "strength": 1,
            "confidence": 0.85,
            "importance": 0.85,
            "decay": 1.0,
            "cluster": f"episode::{safe_session}",

            "times_retrieved": 0,
            "times_cited_positively": 0,
            "last_used_at": now_ts,
            "last_reflected_at": 0,
            "flagged_for_review": False,

            "timestamp": now_ts,
        }

        try:
            self.store.table.add([{
                "text": json.dumps(payload),
                "vector": vector,
                "source": source,
                "chunk_id": 0,
            }])
            logger.info(
                "[Memory v6] wrote episode summary session=%s turns=%d reason=%s topics=%d",
                safe_session,
                turn_count,
                reason,
                len(topics),
            )
        except Exception as e:
            logger.error(f"[Memory v6] episode write failed: {e}")

    # ============================================================
    # PROMPT
    # ============================================================

    def _build_extraction_system_prompt(self) -> str:
        return """You extract DURABLE FACTS ABOUT THE USER from a conversation between the user and an AI assistant. Return a JSON array. If nothing qualifies, return an empty array [].

A durable fact about the user is something like:
- a stable preference ("the user prefers dark mode")
- an identity trait ("the user is a PhD student in linguistics")
- an ongoing project ("the user is writing a thesis on X")
- an explicit thing the user asked you to remember (see POSITIVE example below)

ANTI-LEAKAGE (CRITICAL):
The EXAMPLES block below is for illustration ONLY. It contains placeholder
names, places, and preferences that are NOT part of the real conversation.
You MUST NOT copy any name, place, relationship, or detail from the examples
into your output. Only extract facts that literally appear in the
CONVERSATION block at the very end of this prompt. If the CONVERSATION block
does not contain a durable user fact, return [].

STRICT RULES:
- NEVER extract names, topics, or entities that the user merely asked about.
  A question like "can you tell me about <person>?" does NOT mean that person
  is a fact about the user.
- NEVER extract statements that describe the assistant's capabilities or
  limitations (e.g. "has no internet access", "cannot browse the web",
  "is offline"). Those are stale system claims, not user facts.
- NEVER extract apologies, refusals, or error messages.
- NEVER extract a single bare proper noun as a fact on its own.
- NEVER summarize the conversation.
- NEVER invent facts. Every provenance_quote MUST be a verbatim substring of
  the actual conversation below — if you cannot quote the supporting
  sentence word-for-word from the CONVERSATION block, drop the fact.
- When the user states a temporary constraint, approval boundary, or expiry
  (e.g. "don't act on this until...", "this expires Friday"), include optional
  fields: expires_at (unix epoch int), safe_to_act_after (unix epoch int),
  action_constraints (short text), authority ("user"|"system"|"third_party").
- Content must be a complete sentence of at least 3 words with real
  information.

Return JSON ONLY in exactly this schema:

[
  {
    "subject": "user" | "third_party" | "system",
    "source_role": "user" | "assistant" | "derived",
    "durability": "long_term" | "session" | "transient",
    "category": "preference" | "identity" | "project" | "knowledge" | "context",
    "content": "full sentence describing the fact",
    "provenance_quote": "exact sentence from the conversation that supports this fact",
    "confidence": 0.0,
    "expires_at": null,
    "safe_to_act_after": null,
    "action_constraints": null,
    "authority": null
  }
]

NEGATIVE EXAMPLES (illustrative only — do NOT copy names / details):

  Conversation:
    user: Can you tell me about <EXAMPLE_PERSON>?
    assistant: <EXAMPLE_PERSON> is a researcher mentioned in your documents.
  -> []
  (The user is asking a question. The named person is not a user fact.)

  Conversation:
    user: Check the weather online.
    assistant: I don't have access to the internet right now.
  -> []
  (Assistant refusal is not a user fact.)

  Conversation:
    user: Summarize the introduction of the PDF.
    assistant: The introduction mentions <EXAMPLE_NAME> and 19th century England.
  -> []
  (Document content is not a user fact.)

POSITIVE EXAMPLES (illustrative only — do NOT copy these facts verbatim):

  Conversation:
    user: Please remember that my driving license expires next July.
  -> [
    {
      "subject": "user",
      "source_role": "user",
      "durability": "long_term",
      "category": "knowledge",
      "content": "The user's driving license expires next July.",
      "provenance_quote": "Please remember that my driving license expires next July.",
      "confidence": 0.95
    }
  ]

  Conversation:
    user: I always take my coffee black, no sugar.
  -> [
    {
      "subject": "user",
      "source_role": "user",
      "durability": "long_term",
      "category": "preference",
      "content": "The user drinks coffee black with no sugar.",
      "provenance_quote": "I always take my coffee black, no sugar.",
      "confidence": 0.92
    }
  ]

===== END OF EXAMPLES — everything below is the REAL conversation =====
"""

    def _build_extraction_user_prompt(self, messages: list) -> str:
        scrubbed = self._scrub_assistant_failures(messages)
        conversation = "\n".join(
            [f"{m['role']}: {m['content']}" for m in scrubbed]
        )
        return f"Conversation:\n{conversation}"

    def _build_prompt(self, messages: list) -> str:
        """Backward-compat single-string prompt (tests / diagnostics only)."""
        return (
            f"{self._build_extraction_system_prompt()}\n\n"
            f"{self._build_extraction_user_prompt(messages)}"
        )

    def _scrub_assistant_failures(self, messages: list) -> list:
        """Replace assistant refusal / limitation messages with a placeholder.

        Prevents the extraction LLM from seeing sentences like "I don't have
        access to the internet" and turning them into memories. User messages
        and normal assistant replies pass through unchanged.
        """
        scrubbed: list[dict] = []
        for m in messages or []:
            role = m.get("role") or "user"
            content = m.get("content") or ""
            if role == "assistant" and is_assistant_failure_message(content):
                scrubbed.append(
                    {"role": "assistant", "content": "[failure message omitted]"}
                )
            else:
                scrubbed.append({"role": role, "content": content})
        return scrubbed

    # ============================================================
    # LLM CALL
    # ============================================================

    def _generate_extraction(self, messages: list) -> str:
        try:
            from core.llm_execution_contract import PrimaryEngineTask

            return self.extraction_llm.generate(
                task=PrimaryEngineTask.memory_extraction,
                system=self._build_extraction_system_prompt(),
                user=self._build_extraction_user_prompt(messages),
                debug_caller="memory_extraction",
            ).strip()
        except Exception as e:
            logger.error(f"[Memory v5.1] extraction LLM error: {e}")
            return ""

    def _generate_memory(self, messages: list) -> str:
        """Backward-compat alias for extraction paths."""
        return self._generate_extraction(messages)

    # ============================================================
    # JSON EXTRACTION
    # ============================================================

    def _extract_json_facts(self, raw: str):
        try:
            match = re.search(r'\[[\s\S]*\]', raw)

            if match:
                return json.loads(match.group(0))

            return json.loads(raw)

        except Exception:
            logger.warning("[Memory v5.1] JSON parse failed")
            return []

    # ============================================================
    # DUPLICATION SEARCH
    # ============================================================

    def _find_duplicate(self, vector):
        try:
            results = (
                self.store.table
                .search(vector)
                .where("source LIKE 'qube_memory::%'")
                .limit(1)
                .to_list()
            )

            if not results:
                return None

            if results[0].get("_distance", 1.0) < self.DUPLICATE_DISTANCE_THRESHOLD:
                return results[0]

            return None

        except Exception:
            return None

    # ============================================================
    # STORAGE ENGINE (SAFE + FULL FIDELITY)
    # ============================================================

    @staticmethod
    def _normalize_for_match(text: str) -> str:
        """Lower + collapse whitespace so provenance substring checks are
        tolerant to line-wrapping and trailing punctuation differences."""
        if not text:
            return ""
        return re.sub(r"\s+", " ", text.lower()).strip()

    @staticmethod
    def _with_known_category(fact: dict) -> dict:
        """``fact``, with a category the model made up replaced by ``context``.

        Some models file a right fact under "pet" or "health". A wrong label is
        no reason to lose the fact; a missing one counts as ``context``, too.
        """
        category = str(fact.get("category") or "").strip().lower()
        if not category or category in _ALLOWED_CATEGORIES:
            return fact
        logger.debug("[Memory v6] unknown category %r stored as context", category[:40])
        return {**fact, "category": "context"}

    def _validate_fact(self, fact: dict, conversation_text: str = "") -> tuple[bool, str]:
        """Apply Phase A server-side validation.

        Returns ``(ok, reason)``. When ``ok`` is False, ``reason`` is a short
        DEBUG-logged explanation of why the candidate was dropped.

        When ``conversation_text`` is provided, candidates whose
        ``provenance_quote`` does not appear (case / whitespace insensitive)
        inside that text are rejected as hallucinations. Candidates that
        were pre-seeded via the explicit-remember bypass skip this check
        (they were synthesized server-side from the user's own message).
        """
        if not isinstance(fact, dict):
            return False, "not a dict"

        explicit_remember = bool(fact.get("_explicit_remember", False))

        content = (fact.get("content") or "").strip()
        if not content:
            return False, "empty content"
        if len(content) > self.MAX_FACT_LENGTH:
            return False, "content exceeds MAX_FACT_LENGTH"

        try:
            confidence = float(fact.get("confidence", 0.0))
        except Exception:
            return False, "non-numeric confidence"
        if confidence < self.MIN_CONFIDENCE:
            return False, f"confidence {confidence:.2f} < {self.MIN_CONFIDENCE}"

        subject = str(fact.get("subject") or "").strip().lower()
        source_role = str(fact.get("source_role") or "").strip().lower()
        durability = str(fact.get("durability") or "").strip().lower()
        category = str(fact.get("category") or "").strip().lower() or "context"

        if subject not in _ALLOWED_SUBJECTS:
            return False, f"invalid subject={subject!r}"
        if source_role not in _ALLOWED_SOURCE_ROLES:
            return False, f"invalid source_role={source_role!r}"
        if durability not in _ALLOWED_DURABILITY:
            return False, f"invalid durability={durability!r}"
        if category not in _ALLOWED_CATEGORIES:
            return False, f"invalid category={category!r}"

        if subject == "system":
            return False, "subject=system is never stored"
        if source_role == "assistant" and not explicit_remember:
            return False, "source_role=assistant without explicit-remember bypass"
        if subject == "third_party" and category != "knowledge":
            return False, "third_party subject requires category=knowledge"
        if durability != "long_term":
            return False, f"durability={durability} (only long_term is stored)"

        if is_thin_content(content):
            return False, "thin content (bare name / < 3 words / stopwords)"
        if is_assistant_failure_message(content):
            return False, "content matches assistant-failure pattern"

        provenance = (fact.get("provenance_quote") or "").strip()
        if not provenance:
            return False, "missing provenance_quote"

        # Hallucination guard: the provenance MUST literally appear in the
        # real conversation. This catches small-LLM failures where the
        # extractor echoes a sentence from the few-shot examples in the
        # prompt (e.g. copying "Remember that my sister is called <name>"
        # verbatim when the user only said something short or ambiguous).
        # Skipped for explicit-remember bypass facts, which are synthesized
        # by the worker from the user's own message.
        if conversation_text and not explicit_remember:
            norm_prov = self._normalize_for_match(provenance)
            norm_conv = self._normalize_for_match(conversation_text)
            if norm_prov and norm_prov not in norm_conv:
                return False, "provenance_quote not found verbatim in conversation"

        return True, "ok"

    def _store_facts(self, facts, turn_context: dict | None = None) -> int:
        from core.reindex_state import is_reindex_in_progress

        if is_reindex_in_progress():
            logger.info("[Memory v6] Skipping memory writes during library reprocessing.")
            return 0
        if self.embedder is None:
            logger.info("[Memory v6] Skipping memory store — search embedder not loaded.")
            return 0
        turn_context = turn_context or {}
        session_id = str(turn_context.get("session_id") or "")
        source_message_ids = list(turn_context.get("source_message_ids") or [])
        links_to_document_ids = list(turn_context.get("rag_chunk_ids") or [])
        conversation_text = str(turn_context.get("conversation_text") or "")
        has_rag_context = bool(links_to_document_ids)

        records_to_add = []

        for fact in facts:
            try:
                fact = self._with_known_category(fact)
                ok, reason = self._validate_fact(fact, conversation_text=conversation_text)
                if not ok:
                    logger.debug(
                        "[Memory v6] dropped candidate (%s): %s",
                        reason,
                        size(fact.get("content")),
                    )
                    continue

                content = (fact["content"] or "").strip()
                category = str(fact.get("category") or "context").strip().lower()
                confidence = float(fact.get("confidence", 0.0))
                subject = str(fact.get("subject") or "").strip().lower()
                source_role = str(fact.get("source_role") or "").strip().lower()
                durability = str(fact.get("durability") or "long_term").strip().lower()
                provenance_quote = (fact.get("provenance_quote") or "").strip()

                vector = self.embedder.embed_query(content)

                # Phase C: reject candidates that the user has already
                # explicitly removed via the Memory Manager. Cheap L2
                # check against an in-memory matrix kept in sync with
                # ``~/.qube/memory_negatives.json``.
                # A request to remember overrides an earlier deletion (U26a).
                try:
                    neg_list = get_memory_negative_list()
                    if not fact.get("_explicit_remember") and neg_list.is_negative(vector, threshold=DEFAULT_REJECT_DISTANCE):
                        logger.info(
                            "[Memory v6] dropped candidate (negative_list, %s)",
                            size(content),
                        )
                        continue
                except Exception:
                    pass

                existing = self._find_duplicate(vector)

                # Phase B: embedding-based cluster assignment replaces the
                # keyword-length heuristic. Falls back to the legacy keyword
                # cluster when the vector nearest-neighbor lookup fails.
                cluster_key = self._assign_cluster(vector, category) or self._get_cluster_key(content, category)

                # Derive per-memory Phase B provenance fields.
                if fact.get("_explicit_remember"):
                    origin = "user_stated"
                elif subject == "user" and source_role == "user":
                    origin = "user_stated"
                elif subject == "user" and source_role == "assistant":
                    origin = "user_confirmed"
                elif has_rag_context:
                    origin = "document_derived"
                else:
                    origin = "system_derived"

                # ========================================================
                # MEMORY PAYLOAD (v6 Phase B)
                #
                # Phase A introduced the typed schema (subject / source_role
                # / durability / provenance_quote). Phase B adds explicit
                # provenance (``source_session_id`` / ``source_message_ids``
                # / ``origin``) and link-back to the RAG chunks that were in
                # context when the memory was formed
                # (``links_to_document_ids``). Phase C will add usage
                # counters + decay bookkeeping on top.
                # ========================================================

                now_ts = int(time.time())
                base_payload = new_fact_payload(
                    fact,
                    origin=origin,
                    cluster=cluster_key,
                    session_id=session_id,
                    source_message_ids=source_message_ids,
                    links_to_document_ids=links_to_document_ids,
                    now_ts=now_ts,
                )
                if turn_context.get("salvage_mode"):
                    base_payload["times_salvage_considered"] = 1
                merge_action_boundary_fields(fact, base_payload)

                pref_kind, profile_key = classify_preference_from_fact(base_payload)
                base_payload["preference_kind"] = pref_kind
                if profile_key:
                    base_payload["profile_key"] = profile_key
                if pref_kind == "presentation":
                    apply_inferred_to_profile(
                        base_payload,
                        confidence=float(confidence),
                    )

                skip_insert = False
                if existing:
                    old_payload = {}
                    try:
                        old_payload = json.loads(existing.get("text", "{}"))
                    except Exception:
                        pass

                    old_strength = min(old_payload.get("strength", 1), self.MAX_STRENGTH)
                    old_content = old_payload.get("content", "") or ""

                    # Phase B two-stage judge (Jaccard fast-path + LLM micro-call).
                    verdict = self._judge_contradiction(old_content, content)
                    logger.debug(
                        "[Memory v6] contradiction judge verdict=%s old=%s new=%s",
                        verdict, size(old_content), size(content),
                    )

                    if verdict == "duplicate" and is_requested_memory(old_payload):
                        # The user's own request already says it: keep their row, and its protection (UV140).
                        continue
                    if verdict == "duplicate":
                        # Reinforce strength on the existing row, do NOT insert a
                        # new row. Use SAFE delete+re-add so we can bump strength.
                        try:
                            dup_filter = lance_row_delete_filter(lance_row_id(existing))
                            if dup_filter:
                                self.store.table.delete(dup_filter)
                        except Exception:
                            pass
                        base_payload["strength"] = min(old_strength + 1, self.MAX_STRENGTH)
                        # Preserve the original cluster identity on duplicates.
                        if old_payload.get("cluster"):
                            base_payload["cluster"] = old_payload["cluster"]
                        # Preserve cumulative usage counters across reinforcement.
                        base_payload["times_retrieved"] = int(old_payload.get("times_retrieved", 0))
                        base_payload["times_cited_positively"] = int(old_payload.get("times_cited_positively", 0))
                        base_payload["last_used_at"] = int(old_payload.get("last_used_at", now_ts))
                    elif verdict == "contradiction":
                        # Replace old with new.
                        try:
                            dup_filter = lance_row_delete_filter(lance_row_id(existing))
                            if dup_filter:
                                self.store.table.delete(dup_filter)
                        except Exception:
                            pass
                        base_payload["strength"] = 1
                    else:
                        # Complement: keep the old row AND insert the new one.
                        # Share the same cluster so future retrieval groups
                        # them together.
                        if old_payload.get("cluster"):
                            base_payload["cluster"] = old_payload["cluster"]
                        base_payload["strength"] = 1

                if not skip_insert:
                    # T3.4 tier-aware namespacing. The tier is a
                    # deterministic function of the payload (see
                    # derive_memory_tier) and lands in the LanceDB
                    # ``source`` column as
                    # ``qube_memory::<tier>::<category>`` so the
                    # retrieval layer can scope queries by tier via
                    # cheap prefix LIKE filters. Episodes keep their
                    # T3.2 per-session namespace and never flow through
                    # this branch (_replace_episode_row writes them).
                    tier = derive_memory_tier({
                        **fact,
                        "category": category,
                        "subject": subject,
                        "origin": origin,
                    })
                    records_to_add.append({
                        "text": json.dumps(base_payload),
                        "vector": vector,
                        "source": f"qube_memory::{tier}::{category}",
                        "chunk_id": 0
                    })

            except Exception as e:
                logger.debug(f"[Memory v6] fact error: {e}")

        if records_to_add:
            try:
                self.store.table.add(records_to_add)
                logger.info(f"[Memory v6] stored {len(records_to_add)} facts")
                return len(records_to_add)
            except Exception as e:
                logger.error(f"[Memory v6] write failed: {e}")
        return 0

    # ============================================================
    # PHASE C: USAGE COUNTERS + DECAY MAINTENANCE
    # ============================================================

    def _load_memory_row(self, memory_id: str) -> dict | None:
        """Fetch a single memory row by LanceDB row key."""
        if not memory_id:
            return None
        row_filter = lance_row_delete_filter(memory_id)
        if not row_filter:
            return None
        try:
            rows = (
                self.store.table.search()
                .select(LANCE_ROW_ID_SELECT)
                .where(row_filter)
                .limit(1)
                .to_list()
            )
        except Exception as e:
            logger.debug(f"[Memory v6] _load_memory_row({memory_id}) failed: {e}")
            return None
        return rows[0] if rows else None

    def _rewrite_memory_row(self, row: dict, payload: dict) -> bool:
        """Safely replace ``row`` with the same vector + new ``payload`` JSON.

        Mirrors the existing delete+add pattern used by ``_store_facts``.
        Returns True on success.
        """
        rid = lance_row_id(row)
        delete_filter = lance_row_delete_filter(rid)
        if not delete_filter:
            return False
        try:
            self.store.table.delete(delete_filter)
        except Exception as e:
            logger.debug(f"[Memory v6] _rewrite delete failed for {rid}: {e}")
            return False
        try:
            self.store.table.add([{
                "text": json.dumps(payload),
                "vector": row.get("vector"),
                "source": row.get("source"),
                "chunk_id": row.get("chunk_id", 0),
            }])
            return True
        except Exception as e:
            logger.error(f"[Memory v6] _rewrite re-add failed for {rid}: {e}")
            return False

    def _maybe_drain_usage_recorder(self) -> None:
        """Drain the recorder queue at most once every USAGE_DRAIN_INTERVAL_SEC.

        Aggregates all events for a given memory id into a single
        delete+re-add so we don't write amplify when the same row appears
        multiple times in a burst.
        """
        now = time.time()
        if now - self._last_usage_drain < self.USAGE_DRAIN_INTERVAL_SEC:
            return
        self._last_usage_drain = now

        recorder = get_memory_usage_recorder()
        events = recorder.drain(max_items=512)
        if not events:
            return

        deltas: dict[str, dict] = {}
        for kind, mid, query_fp, retrieval_score in events:
            d = deltas.setdefault(
                mid,
                {"retrieved": 0, "cited": 0, "fps": [], "scores": []},
            )
            if kind == KIND_RETRIEVED:
                d["retrieved"] += 1
                if query_fp:
                    d["fps"].append(str(query_fp))
                if retrieval_score is not None:
                    d["scores"].append(float(retrieval_score))
            elif kind == KIND_CITED:
                d["cited"] += 1

        applied = 0
        now_ts = time.time()
        for mid, d in deltas.items():
            row = self._load_memory_row(mid)
            if not row:
                continue
            try:
                payload = json.loads(row.get("text", "{}") or "{}")
            except Exception:
                continue
            payload = apply_usage_deltas_to_payload(
                payload,
                retrieved=d["retrieved"],
                cited=d["cited"],
                query_fps=d.get("fps") or [],
                retrieval_scores=d.get("scores") or [],
                now_ts=now_ts,
            )
            if self._rewrite_memory_row(row, payload):
                applied += 1

        if applied:
            logger.info(
                f"[Memory v6] drained {len(events)} usage events into {applied} memory row(s)"
            )

    def _maybe_run_decay_sweep(self) -> None:
        """Run the periodic decay/purge sweep at most every
        DECAY_SWEEP_INTERVAL_SEC. Purges rows whose decay drops below
        DECAY_PURGE_THRESHOLD."""
        now = time.time()
        if now - self._last_decay_sweep < self.DECAY_SWEEP_INTERVAL_SEC:
            return
        self._last_decay_sweep = now

        try:
            rows = (
                self.store.table.search()
                .select(LANCE_ROW_ID_SELECT)
                .where("source LIKE 'qube_memory::%'")
                .limit(10000)
                .to_list()
            )
        except Exception as e:
            logger.debug(f"[Memory v6] decay sweep load failed: {e}")
            return

        if not rows:
            return

        purged = 0
        rewritten = 0
        for row in rows:
            try:
                payload = json.loads(row.get("text", "{}") or "{}")
            except Exception:
                continue

            # What the user asked Qube to remember stays until they delete it (UV140).
            if is_requested_memory(payload):
                continue

            last_used = int(payload.get("last_used_at") or payload.get("timestamp") or now)
            days_idle = max(0.0, (now - last_used) / 86400.0)
            retrieved = int(payload.get("times_retrieved", 0))
            cited = int(payload.get("times_cited_positively", 0))
            usefulness = (cited + 1) / (retrieved + 1)

            old_decay = float(payload.get("decay", 1.0))
            # Exponential decay tempered by usefulness:
            # rows that get cited slow their decay; rows that are retrieved
            # but never cited lose ground faster than the base rate.
            new_decay = old_decay * pow(0.99, days_idle) * (0.5 + 0.5 * usefulness)
            new_decay = max(0.0, min(1.0, new_decay))

            if new_decay < self.DECAY_PURGE_THRESHOLD:
                delete_filter = lance_row_delete_filter(lance_row_id(row))
                if delete_filter:
                    try:
                        self.store.table.delete(delete_filter)
                        purged += 1
                    except Exception:
                        pass
                continue

            if abs(new_decay - old_decay) > 0.005:
                payload["decay"] = new_decay
                if self._rewrite_memory_row(row, payload):
                    rewritten += 1

        if purged or rewritten:
            logger.info(
                f"[Memory v6] decay sweep: purged={purged} rewritten={rewritten} (n={len(rows)})"
            )

    def _maybe_daily_episode_rollup(self) -> None:
        """v7: merge session episode rows into one calendar-day summary row."""
        now = time.time()
        if now - self._last_daily_rollup_ts < DAILY_ROLLUP_IDLE_SEC:
            return
        self._last_daily_rollup_ts = now

        day_key = time.strftime("%Y%m%d", time.localtime(now))
        source_prefix = f"qube_memory::episode::{day_key}"
        if len(day_key) != 8 or not day_key.isdigit():
            return

        try:
            rows = (
                self.store.table.search()
                .where("source LIKE 'qube_memory::episode::%'")
                .limit(500)
                .to_list()
            )
        except Exception as e:
            logger.debug("[Memory v7] daily rollup scan failed: %s", e)
            return

        summaries: list[str] = []
        topics: set[str] = set()
        for row in rows:
            src = str(row.get("source") or "")
            if src.endswith(day_key) and src.count("::") >= 3:
                continue
            if f"::episode::{day_key}" in src:
                continue
            try:
                payload = json.loads(row.get("text", "{}") or "{}")
            except Exception:
                continue
            if str(payload.get("category") or "").lower() != "episode":
                continue
            body = (payload.get("content") or "").strip()
            if body:
                summaries.append(body)
            for t in payload.get("topics") or []:
                if str(t).strip():
                    topics.add(str(t).strip())

        if not summaries:
            return

        merged = " ".join(summaries)
        if len(merged) > MAX_EPISODE_CHARS:
            merged = merged[: MAX_EPISODE_CHARS - 3] + "..."
        topic_line = list(topics)[:12]

        try:
            vector = self.embedder.embed_query(merged)
        except Exception as e:
            logger.debug("[Memory v7] daily rollup embed failed: %s", e)
            return

        daily_source = f"qube_memory::episode::{day_key}"
        payload = {
            "type": "fact",
            "category": "episode",
            "content": merged,
            "confidence": 0.75,
            "subject": "user",
            "source_role": "derived",
            "durability": "long_term",
            "provenance_quote": merged[:200],
            "origin": "daily_rollup",
            "topics": topic_line,
            "episode_reason": "daily_rollup",
            "timestamp": int(now),
        }
        safe_source = daily_source.replace("'", "''")
        try:
            self.store.table.delete(f"source = '{safe_source}'")
            self.store.table.add(
                [
                    {
                        "text": json.dumps(payload),
                        "vector": vector,
                        "source": daily_source,
                        "chunk_id": 0,
                    }
                ]
            )
        except Exception as e:
            logger.debug("[Memory v7] daily rollup write failed: %s", e)
            return
        self._bump_episode_overlap_counters(merged)
        logger.info("[Memory v7] daily episode rollup written for %s", day_key)

    def _bump_episode_overlap_counters(self, episode_text: str) -> None:
        """Best-effort: mark atomic rows whose content appears in a daily episode."""
        needle = (episode_text or "").strip().lower()
        if len(needle) < 12:
            return
        try:
            rows = (
                self.store.table.search()
                .where("source LIKE 'qube_memory::%'")
                .limit(300)
                .to_list()
            )
        except Exception:
            return
        for row in rows:
            src = str(row.get("source") or "").lower()
            if "::episode::" in src:
                continue
            try:
                payload = json.loads(row.get("text", "{}") or "{}")
            except Exception:
                continue
            content = (payload.get("content") or "").strip().lower()
            if len(content) < 12 or content not in needle:
                continue
            payload["times_episode_overlap"] = int(payload.get("times_episode_overlap", 0)) + 1
            self._rewrite_memory_row(row, payload)