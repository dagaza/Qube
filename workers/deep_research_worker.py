"""Async deep-research worker (Phase 4).

Always enabled at startup; Settings no longer expose a toggle. An Enterprise
kill switch could reintroduce ``qube.knowledge.deep_research_enabled`` later.
"""

from __future__ import annotations

import logging
import time
from queue import Empty, Queue
from typing import Any

from PyQt6.QtCore import QMutex, QMutexLocker, QThread, pyqtSignal

from core.knowledge.deep_research import (
    DeepResearchCancelled,
    DeepResearchProgress,
    DeepResearchResult,
    run_deep_research,
)
from core.knowledge.deep_research_synthesis import (
    compose_deep_research_report,
    synthesize_deep_research_findings,
)
from core.helper_progress_wait import (
    STATUS_EMPTY,
    STATUS_FAILED,
    HelperCallResult,
    HelperProgress,
    format_elapsed,
)
from core.knowledge.evidence_transparency import build_evidence_transparency
from core.knowledge.graph.bundle_codec import bundle_to_dict
from core.knowledge.observability import build_retrieval_trace, record_retrieval_trace
from core.knowledge.types import SERVICE_SCIENTIFIC_EVIDENCE
from core.knowledge.ui_adapter import bundle_to_ui_sources
from core.llm_execution_contract import PrimaryEngineTask
from core.user_instructions.prompt import resolve_turn_instructions
from core.user_instructions.types import TurnInstructions

logger = logging.getLogger("Qube.DeepResearchWorker")


class DeepResearchWorker(QThread):
    """Background deep-research jobs; does not block chat LLM turns."""

    progress = pyqtSignal(dict)
    finished = pyqtSignal(dict)

    def __init__(self, synthesis_llm=None) -> None:
        super().__init__()
        self.queue: Queue[dict] = Queue()
        self.is_running = True
        self._enabled_mutex = QMutex()
        self._cancel_mutex = QMutex()
        self._is_enabled = False
        self._cancelled_ids: set[str] = set()
        self._active_request_id: str | None = None
        self._synthesis_llm = synthesis_llm

    def set_synthesis_llm(self, llm_worker) -> None:
        self._synthesis_llm = llm_worker

    def enqueue(self, payload: dict) -> None:
        """Queue ``{request_id, session_id, query, knowledge_service?}``."""
        if not self._is_enabled_read():
            logger.debug("[DeepResearch] enqueue ignored — worker disabled")
            return
        if not isinstance(payload, dict):
            return
        if not str(payload.get("query") or "").strip():
            return
        self.queue.put(dict(payload))

    def cancel_request(self, request_id: str) -> None:
        """Mark an in-flight or queued request as cancelled."""
        rid = str(request_id or "").strip()
        if not rid:
            return
        with QMutexLocker(self._cancel_mutex):
            self._cancelled_ids.add(rid)
        if rid == self._active_request_id:
            self._cancel_synthesis_llm()

    def _cancel_synthesis_llm(self) -> None:
        llm = self._synthesis_llm
        if llm is None:
            return
        cancel = getattr(llm, "cancel_generation", None)
        if callable(cancel):
            try:
                cancel()
            except Exception as exc:
                logger.debug("[DeepResearch] synthesis cancel failed: %s", exc)

    def _is_cancelled(self, request_id: str) -> bool:
        with QMutexLocker(self._cancel_mutex):
            return request_id in self._cancelled_ids

    def _clear_cancelled(self, request_id: str) -> None:
        with QMutexLocker(self._cancel_mutex):
            self._cancelled_ids.discard(request_id)

    def set_enabled(self, enabled: bool) -> None:
        with QMutexLocker(self._enabled_mutex):
            self._is_enabled = bool(enabled)

    def _is_enabled_read(self) -> bool:
        with QMutexLocker(self._enabled_mutex):
            return self._is_enabled

    def _emit_progress(self, prog: DeepResearchProgress, *, request_id: str) -> None:
        self.progress.emit(
            {
                "request_id": request_id,
                "phase": prog.phase,
                "message": prog.message,
                "sub_query_index": prog.sub_query_index,
                "sub_query_total": prog.sub_query_total,
                "sources_found": prog.sources_found,
                "sub_queries": list(prog.sub_queries),
            }
        )

    def _decompose_generate(self, system: str, user: str) -> str:
        """LLM callback for ``decompose_query_with_llm`` (positional system, user)."""
        llm = self._synthesis_llm
        if llm is None or not hasattr(llm, "generate"):
            return ""
        try:
            return str(
                llm.generate(
                    task=PrimaryEngineTask.deep_research_decompose,
                    system=system,
                    user=user,
                    temperature=0.15,
                    max_tokens=180,
                    debug_caller="deep_research_decompose",
                )
                or ""
            ).strip()
        except Exception as exc:
            logger.warning("[DeepResearch] LLM decompose failed: %s", exc)
            return ""

    def _record_bundle_trace(
        self,
        bundle,
        *,
        request_id: str,
        session_id: str,
        diagnostics: dict | None = None,
    ) -> None:
        if bundle is None:
            return
        from core.knowledge.deep_research_relevance import build_merge_relevance_diag

        relevance_diag = None
        if diagnostics:
            relevance_diag = build_merge_relevance_diag(diagnostics)
        trace = build_retrieval_trace(
            bundle,
            relevance_diag=relevance_diag,
            request_id=request_id,
            session_id=session_id or None,
        )
        record_retrieval_trace(trace, sources=bundle.sources)

    @staticmethod
    def _embedding_context(query: str, llm) -> tuple:
        if llm is None:
            return None, None
        cache = getattr(llm, "embedding_cache", None)
        embedder = getattr(cache, "embedder", None) if cache is not None else None
        if embedder is None:
            return None, None
        try:
            query_vector = embedder.embed_query(query)
            return embedder.embed_query, query_vector
        except Exception:
            return None, None

    def _synthesis_generate(
        self,
        *,
        system: str,
        user: str,
        max_tokens: int,
        should_stop=None,
        on_progress=None,
        think: bool = False,
    ) -> HelperCallResult:
        """The synthesis call: waits for as long as the model makes progress (S62, D148).

        ``think`` (S63, D149): the user had Think on as the request started, so the call may
        reason; the result carries the reasoning, or why there was none.
        """
        llm = self._synthesis_llm
        if llm is None or not hasattr(llm, "generate"):
            return HelperCallResult("", STATUS_FAILED)
        kw = dict(
            task=PrimaryEngineTask.deep_research_synthesis,
            system=system,
            user=user,
            temperature=0.2,
            max_tokens=max_tokens,
            debug_caller="deep_research_synthesis",
        )
        try:
            if hasattr(llm, "generate_with_progress"):
                res = llm.generate_with_progress(
                    **kw,
                    should_stop=should_stop,
                    on_progress=on_progress,
                    **({"think": True} if think else {}),
                )
                reasoning = getattr(res, "reasoning", None)
                return HelperCallResult(
                    str(res.text or "").strip(),
                    res.status,
                    res.seconds,
                    res.tokens,
                    reasoning=dict(reasoning) if isinstance(reasoning, dict) else None,
                    reasoning_skipped=str(getattr(res, "reasoning_skipped", "") or ""),
                )
            text = str(llm.generate(**kw) or "").strip()
            return HelperCallResult(text, "ok" if text else STATUS_EMPTY)
        except Exception as exc:
            logger.warning("[DeepResearch] synthesis LLM failed: %s", exc)
            return HelperCallResult("", STATUS_FAILED)

    @staticmethod
    def _job_instructions() -> TurnInstructions:
        """U6 (§5.5): the user's instructions for this job, read once as it starts. A store that can't be read means
        no instructions: the report is written as without a profile."""
        try:
            return resolve_turn_instructions()
        except Exception as exc:
            logger.warning("[DeepResearch] could not read the user's instructions: %s", exc)
            return TurnInstructions(skipped_reason="none_active")

    def _synthesis_n_ctx(self) -> int | None:
        """The synthesis model's window: the loaded one, else the configured limit; None when unknown."""
        window = getattr(self._synthesis_llm, "_active_context_window", None)
        if not callable(window):
            return None
        refresh = getattr(self._synthesis_llm, "refresh_server_window", None)
        try:
            if callable(refresh):
                refresh(lambda: self._is_cancelled(self._active_request_id))
            value = window()
        except Exception:
            return None
        return int(value) if value else None

    def _synthesis_token_counter(self):
        """The synthesis model's tokenizer, as chat counts with it (``_turn_token_counter``); None on an external
        engine, where the fit check falls back to the estimate (U3e, UV101). Tokenizing only reads the vocabulary."""
        if self._synthesis_llm is None:
            return None
        from workers.llm_worker import _turn_token_counter

        try:
            return _turn_token_counter(self._synthesis_llm)
        except Exception:
            return None

    def _synthesis_progress_cb(self, request_id: str):
        """The panel's line while the synthesis runs, at most about once a second."""
        state = {"last_emit": 0.0, "last_message": ""}

        def _cb(p: HelperProgress) -> None:
            if p.phase in ("writing", "checking"):
                message = (
                    f"Writing the findings · {format_elapsed(p.elapsed_s)} · {p.words} words"
                )
            elif p.phase in ("thinking", "rereading"):
                message = f"Thinking about the sources · {format_elapsed(p.elapsed_s)}"
            else:
                message = "Reading the sources…"
            now = time.monotonic()
            if message == state["last_message"] or now - state["last_emit"] < 1.0:
                return
            state["last_emit"], state["last_message"] = now, message
            self._emit_progress(
                DeepResearchProgress(phase="synthesizing", message=message),
                request_id=request_id,
            )

        return _cb

    def _finalize_report(
        self,
        result: DeepResearchResult,
        payload: dict,
        *,
        request_id: str,
        session_id: str,
        profile_spec,
        instructions: TurnInstructions | None = None,
    ) -> tuple[str, list[dict], dict[str, Any], dict[str, Any], Any, dict | None]:
        if self._is_cancelled(request_id):
            raise DeepResearchCancelled()

        bundle = result.merged_bundle
        self._record_bundle_trace(
            bundle,
            request_id=request_id,
            session_id=session_id,
            diagnostics=result.diagnostics,
        )

        generate_fn = None
        # S63 (D149): the Think setting the user had as the request started.
        think = bool(payload.get("think"))
        last_call: dict[str, HelperCallResult] = {}
        if bundle and bundle.sources and self._synthesis_llm is not None:
            self._emit_progress(
                DeepResearchProgress(
                    phase="synthesizing",
                    message="Reading the sources…",
                ),
                request_id=request_id,
            )
            max_tokens = profile_spec.synthesis_max_tokens
            on_progress = self._synthesis_progress_cb(request_id)

            def generate_fn(system: str, user: str, max_tokens: int = max_tokens) -> HelperCallResult:
                # S68 (D159): a smaller ``max_tokens`` when the window can't hold the findings' whole limit.
                res = self._synthesis_generate(
                    system=system,
                    user=user,
                    max_tokens=max_tokens,
                    should_stop=lambda: self._is_cancelled(request_id),
                    on_progress=on_progress,
                    think=think,
                )
                last_call["result"] = res
                return res

        if instructions is None:
            instructions = TurnInstructions(skipped_reason="none_active")
        synthesis = synthesize_deep_research_findings(
            result.query,
            bundle,
            generate_fn=generate_fn,
            profile=profile_spec,
            # U6 (UD18): language and tone of the findings only; left out when the window can't hold it (UD57).
            user_instructions=instructions.block,
            # S68 (D159): the sources are fitted to the synthesis model's window, with or without instructions.
            n_ctx=self._synthesis_n_ctx(),
            count_tokens=self._synthesis_token_counter(),
        )
        if synthesis.instructions_skipped_reason:
            instructions = instructions.left_out(synthesis.instructions_skipped_reason)
            logger.info(
                "[DeepResearch] user instructions left out: the window can't hold them (%d characters)",
                instructions.block_chars,
            )

        if self._is_cancelled(request_id):
            raise DeepResearchCancelled()

        report = compose_deep_research_report(
            query=result.query,
            bundle=bundle,
            sub_queries=result.sub_queries,
            synthesis=synthesis,
        )
        sources = synthesis.ui_sources if synthesis.ui_sources else (
            bundle_to_ui_sources(bundle) if bundle else []
        )
        diagnostics = dict(result.diagnostics)
        diagnostics["synthesis_applied"] = synthesis.synthesized
        diagnostics["synthesis_status"] = synthesis.status
        reasoning = _synthesis_reasoning(last_call.get("result"), think=think)
        diagnostics["synthesis_reasoning"] = reasoning["summary"]
        # U6: whether the user's instructions shaped the findings, and why not; never their text or name.
        diagnostics["instructions_active"] = instructions.active
        diagnostics["instructions_skipped_reason"] = instructions.skipped_reason
        transparency = build_evidence_transparency(
            bundle,
            diagnostics=diagnostics,
            sub_queries=result.sub_queries,
        )
        bundle_dict = bundle_to_dict(bundle) if bundle is not None else None
        return report, sources, diagnostics, transparency, bundle_dict, reasoning["saved"]

    def run(self) -> None:
        while self.is_running:
            try:
                payload = self.queue.get(timeout=0.5)
            except Empty:
                continue
            if not self._is_enabled_read():
                continue

            request_id = str(payload.get("request_id") or "")
            session_id = str(payload.get("session_id") or "")
            query = str(payload.get("query") or "").strip()
            knowledge_service = str(
                payload.get("knowledge_service") or SERVICE_SCIENTIFIC_EVIDENCE
            )
            profile_id = payload.get("deep_research_profile")
            force_thorough = bool(payload.get("deep_research_force_thorough"))
            from core.deep_research_pro_features import resolve_deep_research_profile

            resolved_profile = resolve_deep_research_profile(
                profile_id=str(profile_id) if profile_id else None,
                force_thorough=force_thorough,
            )
            profile_spec = resolved_profile.spec

            if self._is_cancelled(request_id):
                self._clear_cancelled(request_id)
                continue

            self._active_request_id = request_id
            # U6 (§5.5): one snapshot of the user's instructions for the whole job.
            instructions = self._job_instructions()
            logger.info(
                "[DeepResearch] start request_id=%s session_id=%s profile=%s query=%r",
                request_id,
                session_id,
                profile_spec.id,
                query[:120],
            )

            try:
                embed_fn, query_vector = self._embedding_context(
                    query, self._synthesis_llm
                )
                decompose_fn = None
                if self._synthesis_llm is not None:
                    decompose_fn = self._decompose_generate
                result = run_deep_research(
                    query,
                    knowledge_service=knowledge_service,
                    progress_cb=lambda p: self._emit_progress(
                        p, request_id=request_id
                    ),
                    should_cancel=lambda: self._is_cancelled(request_id),
                    embed_fn=embed_fn,
                    query_vector=query_vector,
                    decompose_generate_fn=decompose_fn,
                    profile=profile_spec,
                    profile_id=str(profile_id) if profile_id else None,
                    force_thorough=force_thorough,
                )
                report, sources, diagnostics, transparency, bundle_dict, reasoning = self._finalize_report(
                    result,
                    payload,
                    request_id=request_id,
                    session_id=session_id,
                    profile_spec=profile_spec,
                    instructions=instructions,
                )
                finished = self._result_payload(result, payload)
                finished["report_markdown"] = report
                finished["sources"] = sources
                finished["diagnostics"] = diagnostics
                finished["evidence_transparency"] = transparency
                finished["bundle_dict"] = bundle_dict
                finished["synthesis_applied"] = diagnostics.get("synthesis_applied", False)
                finished["synthesis_status"] = diagnostics.get("synthesis_status", "")
                finished["synthesis_reasoning"] = reasoning
                finished["deep_research_profile"] = profile_spec.id
                finished["deep_research_profile_downgraded"] = resolved_profile.downgraded
                self.finished.emit(finished)
            except DeepResearchCancelled:
                logger.info("[DeepResearch] cancelled request_id=%s", request_id)
                self.finished.emit(
                    {
                        "request_id": request_id,
                        "session_id": session_id,
                        "query": query,
                        "status": "cancelled",
                    }
                )
            except Exception as exc:
                logger.exception("[DeepResearch] job failed: %s", exc)
                self.finished.emit(
                    {
                        "request_id": request_id,
                        "session_id": session_id,
                        "query": query,
                        "status": "error",
                        "error": str(exc),
                    }
                )
            finally:
                self._active_request_id = None
                self._clear_cancelled(request_id)

    def stop(self) -> None:
        self.is_running = False
        self.wait(3000)

    @staticmethod
    def _result_payload(result: DeepResearchResult, payload: dict) -> dict:
        bundle = result.merged_bundle
        sources: list[dict] = []
        if bundle is not None and bundle.sources:
            sources = bundle_to_ui_sources(bundle)
        return {
            "request_id": str(payload.get("request_id") or ""),
            "session_id": str(payload.get("session_id") or ""),
            "query": result.query,
            "status": "ok" if bundle and bundle.sources else "no_results",
            "sub_queries": list(result.sub_queries),
            "report_markdown": result.report_markdown,
            "latency_ms": round(result.latency_ms, 1),
            "diagnostics": dict(result.diagnostics),
            "bundle_id": bundle.bundle_id if bundle else None,
            "coverage": bundle.coverage if bundle else None,
            "confidence": round(bundle.confidence, 4) if bundle else None,
            "source_count": len(bundle.sources) if bundle else 0,
            "sources": sources,
            "synthesis_applied": False,
        }


def _synthesis_reasoning(res: HelperCallResult | None, *, think: bool) -> dict[str, Any]:
    """The synthesis's reasoning for the report (S63, D149).

    ``saved`` is the block shown folded above the report and saved with it (text, seconds,
    tokens, cut_short), only when the findings came with it. ``summary`` is for the
    diagnostics, without the text: how the reasoning ended, or why there was none.
    """
    if not think:
        return {"saved": None, "summary": {"skipped": "think_off"}}
    if res is None:
        return {"saved": None, "summary": {"skipped": "no_call"}}
    reasoning = res.reasoning if isinstance(res.reasoning, dict) else None
    if reasoning and str(reasoning.get("text") or "").strip():
        summary = {
            "tokens": int(reasoning.get("tokens") or 0),
            "seconds": float(reasoning.get("seconds") or 0.0),
            "cut_short": str(reasoning.get("cut_short") or ""),
        }
        saved = dict(reasoning) if res.status in ("ok", "cut_off") and res.text.strip() else None
        return {"saved": saved, "summary": summary}
    return {"saved": None, "summary": {"skipped": res.reasoning_skipped or "none"}}
