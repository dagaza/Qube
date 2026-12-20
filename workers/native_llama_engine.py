"""
Persistent QThread that owns a llama-cpp-python Llama instance.
All load, unload, and streaming inference run on this thread only.
"""
from __future__ import annotations

import copy
import gc
import logging
import os
import queue
import threading
import time
import uuid
from contextlib import nullcontext
from dataclasses import replace
from typing import Any, Callable, Dict, Optional

from PyQt6.QtCore import QThread, pyqtSignal

logger = logging.getLogger("Qube.NativeLLM")
_debug_logger = logging.getLogger("Qube.NativeLLM.Debug")

class _StopEventUnion:
    """True when any wrapped threading.Event is set (for ablation cancel)."""

    __slots__ = ("_events",)

    def __init__(self, *events: threading.Event) -> None:
        self._events = events

    def is_set(self) -> bool:
        return any(e.is_set() for e in self._events)


from core.llama_cpp_import import get_llama_class

from core.app_settings import (
    get_engine_mode,
    get_internal_prompt_layout_override,
    get_native_reasoning_display_user_override,
    llama_chat_format_kwarg,
    missing_gguf_shards,
    resolve_internal_model_path,
)
from core.prompt_layout import PromptLayoutResolution, resolve_prompt_layout
from core.reasoning_channel import (
    REASONING_STREAM_EXTRA_S,
    REASONING_TIME_BUDGET_S,
    REASONING_TOKEN_BUDGET,
    ReasoningChannelSplitter,
    prompt_opens_reasoning,
    run_reasoning_stream,
    strip_saved_reasoning,
)
from core.execution_policy import (
    ExecutionPolicy,
    resolve_execution_policy,
    thinking_off_for_call,
)
from core.native_llama_chat import normalize_chat_messages
from core.native_prompt_bos import prepare_completion_prompt
from core.native_llama_inference import native_chat_completion_kwargs
from core.native_llm_debug import (
    llama_eos_bos_strings,
    log_engine_input_trace_ground_truth,
    log_native_inference_request,
    merge_stop_lists,
    reconstruct_formatted_prompt,
)
from core.model_chat_contract import (
    ChatContract,
    build_model_info_from_llama,
    chat_contract_to_resolution,
    detect_chat_contract_violation,
    map_chat_contract_to_llama_chat_format,
    resolve_chat_contract,
)
from core.template_output_profile import (
    TemplateOutputProfile,
    resolve_template_output_profile,
)
from core.prompt_template_router import RenderPromptBundle, build_prompt_bundle
from core.chat_format_mode import ChatFormatMode
from core.llm_truth_diff import emit_l1_engine_request, emit_l2_prompt
from core.llm_execution_contract import (
    PrimaryEngineTask,
    check_task_prompt_policy,
    message_roles_summary,
    normalize_messages_for_task,
    policy_for_task,
)
from core.harmony_protocol import is_harmony_contract
from core.prompt_contract import (
    PromptContract,
    assert_prompt_contract,
    contains_template_markers,
    resolve_prompt_contract,
    stops_for_format,
)
from core.output_validation_flow import run_output_validation_and_retry
from core.output_validation import OutputValidationResult
from core.engine_input_trace import (
    EngineInputTrace,
    EngineInputTracer,
    engine_input_trace_enabled,
)
from core.response_quality import evaluate_response_quality
from core.model_performance_store import ModelPerformanceStore
from core.gpu_offload_diagnostics import dri_render_node_accessible
from core.inference_transparency import (
    get_build_snapshot,
    gpu_offload_inactive_reason,
    log_inference_transparency,
    merge_native_telemetry_snapshot,
    snapshot_from_loaded_llama,
)
from core.model_router import (
    RoutingDecision,
    extract_last_user_query,
    get_registry_models,
    record_inference_feedback,
    route_model,
    upsert_profile_from_loaded_model,
)
from core.llm_counterfactual import (
    counterfactual_report_enabled,
    maybe_emit_counterfactual_simulations,
)
from core.llm_execution_causality import (
    causality_report_enabled,
    maybe_emit_execution_causality_report,
)
from core.model_behavior import (
    ModelBehaviorProfile,
    apply_behavior_override_to_policy,
    behavior_profile_log_event,
    classify_model_behavior,
    override_materially_changes_policy,
    resolve_behavior_override,
)
from core.model_reasoning_profile import (
    ModelReasoningProfile,
    detect_model_reasoning_profile,
)
from core.model_publisher_guidance import apply_guidance_to_reasoning_profile
from core.publisher_guidance_service import PublisherGuidanceService
from core.model_override_store import get_override
from core.prompt_ablation_harness import SCENARIO_BASELINE, run_ablation_test
from core.prompt_integrity_validator import (
    compute_parity_score,
    load_lm_studio_reference_from_env,
    log_prompt_validation_jsonlines,
    native_snapshot_for_parity,
    validate_chat_inference,
)
from core.native_sampler_gt import (
    build_prompt_tokens_for_completion,
    detokenize_sampler_token_ids,
    sampler_token_generate_capture,
)
from core.native_token_trace import (
    LiveStreamTokenTrace,
    emit_posthoc_token_trace_fallback,
    emit_sampler_ground_truth_complete,
    emit_sampler_ground_truth_early,
    token_trace_early_n,
    token_trace_enabled,
)
from core.generation_debug_capture import apply_debug_stop_mode
from core.native_engine_queue import (
    EnginePriority,
    PriorityCommandQueue,
    priority_for_op,
    priority_label,
)
from core.native_engine_timing import EngineJobTiming, timing_from_cmd
from core.model_memory_fit import (
    ModelMemoryPressure,
    available_memory_bytes,
    discrete_gpu_detected,
    estimate_file_backed_weight_bytes,
    job_reads_show_paging,
    load_fit_at_risk,
    process_disk_read_bytes,
    weights_stay_mapped,
)
from core.llm_debug_markers import (
    log_engine_job_timing,
    log_engine_queue_snapshot,
    log_inference_token_begin,
    log_inference_token_end,
)


def _completion_text_from_result(result: Any) -> str:
    if not isinstance(result, dict):
        return ""
    return str((result.get("choices") or [{}])[0].get("text") or "")


_THINKING_STOP_FRAGMENTS: tuple[str, ...] = (
    "<think>",
    "</think>",
    "<thinking>",
    "</thinking>",
)


def _minimal_safe_stops(llama: Any, merged_stops: list[str]) -> list[str]:
    """Eos + format stops only — drop thinking-tag policy stops that can zero out generation."""
    eos_s, _ = llama_eos_bos_strings(llama)
    out: list[str] = []
    if eos_s:
        out.append(eos_s)
    for stop in merged_stops or []:
        if not stop or stop in out:
            continue
        if any(tag in stop for tag in _THINKING_STOP_FRAGMENTS):
            continue
        out.append(stop)
    return out or list(merged_stops or [])


class NativeLlamaEngine(QThread):
    """
    Command loop: LOAD, UNLOAD, GENERATE (streaming deltas returned via token_queue).
    Signals are emitted from this thread; Qt will queue them to the UI thread.
    """

    status_update = pyqtSignal(str)
    load_finished = pyqtSignal(bool, str)  # ok, message
    # core.model_memory_fit.ModelMemoryPressure: weights don't fit in free memory
    memory_pressure_warning = pyqtSignal(object)

    def __init__(self):
        super().__init__()
        self._cmd_queue = PriorityCommandQueue()
        self._stop = threading.Event()
        self._cancel_behavior_profile = threading.Event()
        self._generation_epoch: int = 0
        self._active_job_epoch: int = 0
        self._last_job_cancelled: bool = False
        self._last_job_timing: Optional[EngineJobTiming] = None
        self._active_cmd: Optional[dict] = None
        self._llama: Any = None
        # Held by another thread while it asks _llama (loaded_n_ctx, count_tokens), and by this thread while it takes
        # the model out of _llama to free it: a reader sees the whole model or None, never one being freed (U4f).
        self._llama_lock = threading.Lock()
        self._model_path: Optional[str] = None
        self._n_gpu_layers: int = 0
        self._n_ctx: int = 4096
        # loaded_n_ctx(), recorded on this thread when a load finishes, for other threads (UD73).
        self._loaded_window: Optional[int] = None
        self._n_threads: int = 1
        self._cancel_generation = False
        # S62 (V230): a Stop cancels the helper jobs put on the queue up to this seq, not later ones.
        self._cancel_through_seq: int = -1
        self._last_prompt_validation: Any = None
        self._last_parity_report: Any = None
        self._last_trace_preflight: Optional[dict[str, Any]] = None
        self._last_formatted_prompt: Optional[str] = None
        self._gt_token_ids: list[int] = []
        self._gt_token_texts: list[str] = []
        self._last_inference_messages: list[dict] = []
        self._last_merged_stops: list[str] = []
        self._last_eos_token_str: str = ""
        self._last_prompt_contract: Optional[PromptContract] = None
        self._harmony_model_active: bool = False
        self._model_reasoning_profile: Optional[ModelReasoningProfile] = None
        self._execution_mode: str = "unknown"
        self.execution_policy: Optional[ExecutionPolicy] = None
        self._model_behavior_profile: Optional[ModelBehaviorProfile] = None
        self._model_behavior_override: Optional[Dict[str, Any]] = None
        self._sampling_overrides: dict[str, Any] = {}
        self._behavior_override_material: bool = False
        self._last_router_decision: Optional[RoutingDecision] = None
        self._router_profile_key: Optional[str] = None
        self._performance_store = ModelPerformanceStore()
        self._chat_contract: Optional[ChatContract] = None
        self._prompt_layout_resolution: Optional[PromptLayoutResolution] = None
        self._last_template_safety: Optional[dict[str, Any]] = None
        # True when unsafe template caused per-request ChatContract lock to be skipped.
        self._last_chat_contract_lock_skipped: bool = False
        # Set by _prepare_validation_and_logs when using build_prompt_bundle (messages path).
        self._last_render_bundle: Optional[RenderPromptBundle] = None
        self._bundle_contract_id: Optional[int] = None
        self._last_reasoning_mode: Optional[str] = None
        self._last_chat_template_kwargs: dict[str, Any] = {}
        # Policy used for the current call (thinking off for helpers and retries).
        self._last_call_policy: Optional[ExecutionPolicy] = None
        self._publisher_guidance: Any = None
        self._publisher_guidance_service = PublisherGuidanceService()
        self._template_output_profile: Optional[TemplateOutputProfile] = None
        self._last_retrieval_context: str = ""
        self._inference_transparency_native: Optional[Dict[str, Any]] = None
        self._gpu_offload_inactive_reason: str | None = None
        # Memory fit (core.model_memory_fit): weights held in the file cache, the
        # loaded model's details for the toast, and the disk-read counter at job start.
        self._file_backed_weight_bytes: int = 0
        self._memory_fit_context: Optional[Dict[str, Any]] = None
        self._job_disk_read_start: Optional[tuple[int, float]] = None

    def stop_engine(self, *, wait_ms: int = 30_000) -> None:
        """Request shutdown and optionally wait for the thread to finish."""
        self._stop.set()
        self._stamp_enqueue_meta({"op": "shutdown"}, priority=EnginePriority.control)
        if wait_ms > 0:
            self.wait(wait_ms)

    def request_cancel_generation(self) -> None:
        # The seq first: a helper job reads the flag, then compares its own seq with this one.
        self._cancel_through_seq = self._cmd_queue.last_seq()
        self._cancel_generation = True

    def consume_last_job_cancelled(self) -> bool:
        """Read-and-clear whether the most recent background job was preempted."""
        v = self._last_job_cancelled
        self._last_job_cancelled = False
        return v

    def consume_last_job_timing(self) -> Optional[EngineJobTiming]:
        """Read-and-clear timing for the most recently finished engine job."""
        t = self._last_job_timing
        self._last_job_timing = None
        return t

    def _purge_pending_profile_ops(self) -> None:
        """Drop queued behavior profiling so user-facing generate is not blocked."""
        self._cmd_queue.purge(lambda c: c.get("op") == "profile_behavior")

    def _purge_pending_background_ops(self) -> None:
        """Drop queued background extraction and maintenance ops when chat preempts."""
        self._cmd_queue.purge(
            lambda c: c.get("op") in ("chat_once", "profile_behavior")
        )

    def _purge_queue_for_unload(self) -> None:
        """Drop pending load/generate/profile ops so eject is not stuck behind them."""
        self._cmd_queue.purge(lambda c: c.get("op") != "shutdown")

    def _stamp_enqueue_meta(self, cmd: dict, *, priority: EnginePriority) -> dict:
        snap = self._cmd_queue.snapshot()
        cmd = dict(cmd)
        cmd["request_id"] = cmd.get("request_id") or uuid.uuid4().hex[:12]
        cmd["priority_label"] = priority_label(int(priority))
        cmd["_timing_meta"] = {
            "queue_depth_at_submit": int(snap.get("depth_total") or 0),
            "queued_behind": list(snap.get("queued_callers") or []),
        }
        task = cmd.get("task")
        if task is not None:
            cmd["task_type"] = str(getattr(task, "value", task) or "")
        log_engine_queue_snapshot(
            {
                "action": "enqueue",
                "request_id": cmd["request_id"],
                "op": cmd.get("op"),
                "debug_caller": cmd.get("debug_caller"),
                "priority": cmd["priority_label"],
                **snap,
            }
        )
        return self._cmd_queue.put(cmd, priority=priority)

    def _should_cancel_background_job(self, cmd: dict) -> bool:
        if cmd.get("op") != "chat_once":
            return bool(self._cancel_generation)
        job_cancel = cmd.get("cancel_event")
        if job_cancel is not None and job_cancel.is_set():
            return True
        epoch = int(cmd.get("epoch") or 0)
        if epoch < self._generation_epoch:
            return True
        # S62 (V230): the cancel flag stays set until the next chat turn, so it applies only to
        # the helper jobs queued before the Stop (or running then), never to later ones.
        return bool(self._cancel_generation) and int(cmd.get("seq", -1)) <= self._cancel_through_seq

    def _emit_job_timing(self, cmd: dict, *, finished_at: float | None = None) -> None:
        if not cmd:
            return
        meta = dict(cmd.get("_timing_meta") or {})
        meta["queue_depth_at_start"] = meta.get("queue_depth_at_start", 0)
        stamped = dict(cmd)
        stamped["_timing_meta"] = meta
        timing = timing_from_cmd(stamped, finished_at=finished_at)
        self._last_job_timing = timing
        background = cmd.get("op") == "chat_once" and str(
            cmd.get("debug_caller") or ""
        ) != "chat"
        log_engine_job_timing(timing.to_dict(), background=background)

    def _begin_active_job(self, cmd: dict) -> None:
        self._active_cmd = cmd
        self._active_job_epoch = int(cmd.get("epoch") or 0)
        meta = dict(cmd.get("_timing_meta") or {})
        meta["queue_depth_at_start"] = self._cmd_queue.qsize()
        cmd["_timing_meta"] = meta
        self._job_disk_read_start = None
        if cmd.get("op") in ("generate", "chat_once") and self._file_backed_weight_bytes > 0:
            start = process_disk_read_bytes()
            if start is not None:
                self._job_disk_read_start = (start, time.monotonic())

    def _end_active_job(self, cmd: dict, *, cancelled: bool = False) -> None:
        if cancelled:
            cmd["cancelled"] = True
            if cmd.get("op") == "chat_once":
                cmd["preempted_by"] = "chat"
                self._last_job_cancelled = True
        cmd["finished_at"] = time.monotonic()
        self._emit_job_timing(cmd, finished_at=cmd["finished_at"])
        self._active_cmd = None
        self._check_job_disk_reads(cmd)

    def file_backed_weight_bytes(self) -> int:
        """Weights of the loaded model held in the file cache (0 when none or all on GPU).

        Read by the UI's RAM gauge; a single int written on the engine thread.
        """
        return int(self._file_backed_weight_bytes)

    def _memory_fit_after_load(self, path: str, n_gpu: int) -> Optional[ModelMemoryPressure]:
        """Record how much of the model sits in the file cache; warn if it won't fit."""
        self._file_backed_weight_bytes = 0
        self._memory_fit_context = None
        try:
            snap = self._inference_transparency_native or {}
            raw_layers = snap.get("model_n_layers")
            n_layers = int(raw_layers) if raw_layers else None
            # GPU layers requested but offload inactive: every layer runs on the CPU.
            effective_gpu = 0 if self._gpu_offload_inactive_reason else int(n_gpu)
            stay_mapped = weights_stay_mapped()
            file_backed = estimate_file_backed_weight_bytes(
                model_file_bytes=os.path.getsize(path),
                n_layers=n_layers,
                n_gpu_layers=effective_gpu,
                weights_stay_mapped=stay_mapped,
            )
            context: Dict[str, Any] = {
                "model_name": os.path.basename(path),
                "n_layers": n_layers,
                "n_gpu_layers": effective_gpu,
                "weights_stay_mapped": stay_mapped,
                "discrete_gpu": discrete_gpu_detected(),
            }
            available = available_memory_bytes()
            at_risk = available is not None and load_fit_at_risk(
                file_backed_bytes=file_backed, available_bytes=available
            )
            logger.info(
                "[MemoryFit] model=%s file_backed=%.2f GB available=%s n_layers=%s "
                "gpu_layers=%s at_risk=%s",
                context["model_name"],
                file_backed / 1024**3,
                f"{available / 1024**3:.2f} GB" if available is not None else "unknown",
                n_layers,
                effective_gpu,
                at_risk,
            )
            self._file_backed_weight_bytes = file_backed
            self._memory_fit_context = context
            if at_risk:
                return ModelMemoryPressure(
                    kind="predicted",
                    file_backed_bytes=file_backed,
                    available_bytes=int(available or 0),
                    **context,
                )
        except Exception as e:
            logger.debug("[MemoryFit] load check failed: %s", e)
        return None

    def _check_job_disk_reads(self, cmd: dict) -> None:
        """After a generation, warn if the weights were read from disk more than once."""
        start = self._job_disk_read_start
        self._job_disk_read_start = None
        context = self._memory_fit_context
        if start is None or not context:
            return
        try:
            now = process_disk_read_bytes()
            if now is None:
                return
            read_bytes = max(0, now - start[0])
            elapsed = max(0.0, time.monotonic() - start[1])
            if not job_reads_show_paging(
                disk_read_bytes=read_bytes,
                file_backed_bytes=self._file_backed_weight_bytes,
            ):
                return
            available = available_memory_bytes() or 0
            logger.warning(
                "[MemoryFit] model weights read from disk again during %s: "
                "read=%.2f GB in %.1f s (file_backed=%.2f GB, available=%.2f GB)",
                cmd.get("debug_caller") or cmd.get("op"),
                read_bytes / 1024**3,
                elapsed,
                self._file_backed_weight_bytes / 1024**3,
                available / 1024**3,
            )
            self.memory_pressure_warning.emit(
                ModelMemoryPressure(
                    kind="observed",
                    file_backed_bytes=self._file_backed_weight_bytes,
                    available_bytes=int(available),
                    disk_read_bytes=read_bytes,
                    elapsed_s=elapsed,
                    **context,
                )
            )
        except Exception as e:
            logger.debug("[MemoryFit] job disk read check failed: %s", e)

    def get_execution_policy(self) -> ExecutionPolicy:
        """
        Single source of truth for reasoning display, stripping, and enforcement (recomputed live).
        Applies load-time model behavior overrides when present (no prompt/sampling changes).
        """
        pol = resolve_execution_policy(
            self._model_reasoning_profile,
            get_native_reasoning_display_user_override(),
            get_engine_mode(),
        )
        pol = apply_behavior_override_to_policy(pol, self._model_behavior_override)
        self.execution_policy = pol
        return pol

    def _policy_with_user_think(self, user_think: bool) -> ExecutionPolicy:
        """The execution policy with the user's Think taken as ``user_think``.

        S63 (D149): deep research's synthesis follows the Think setting the user had as the
        request started, not the one at the moment it runs. The model and engine mode still
        decide whether a call can reason. ``self.execution_policy`` is left as it is.
        """
        pol = resolve_execution_policy(
            self._model_reasoning_profile,
            bool(user_think),
            get_engine_mode(),
        )
        return apply_behavior_override_to_policy(pol, self._model_behavior_override)

    def get_model_reasoning_telemetry(self) -> Dict[str, Any]:
        """
        Read-only snapshot for UI telemetry (main thread may read while engine thread updates).
        """
        def _safe_float(v: Any) -> Optional[float]:
            if v is None:
                return None
            try:
                return float(v)
            except (TypeError, ValueError):
                return None

        rp = self._model_reasoning_profile
        path = self._model_path or ""
        pol = self.get_execution_policy()
        mb = self._model_behavior_profile
        mo = self._model_behavior_override
        pc = self._last_prompt_contract
        out: Dict[str, Any] = {
            "loaded": self._llama is not None,
            "model_basename": os.path.basename(path) if path else "",
            "model_name": rp.model_name if rp else "",
            "supports_thinking_tokens": bool(rp.supports_thinking_tokens) if rp else False,
            "execution_mode": str(self._execution_mode or "unknown"),
            "confidence": _safe_float(rp.reasoning_confidence) if rp else None,
            "detection_method": str(rp.detection_method) if rp else "",
            "ui_display_thinking": pol.ui_display_thinking,
            "strip_thinking_output": pol.strip_thinking_output,
            "tts_strip_thinking": pol.tts_strip_thinking,
            "policy_execution_mode": pol.execution_mode,
            "policy_enforcement": pol.enforcement_mode,
            "allow_thinking_tokens": pol.allow_thinking_tokens,
            "behavior_class": mb.behavior_class.value if mb else None,
            "behavior_confidence": _safe_float(mb.confidence) if mb else None,
            "override_active": bool(getattr(self, "_behavior_override_material", False)),
            "override_summary": ((mo or {}).get("reason") or "")[:240] if mo else "",
            "prompt_contract_mode": getattr(pc, "mode", None) if pc else None,
            "prompt_contract_chat_format": getattr(pc, "chat_format", None) if pc else None,
            "prompt_contract_template_source": getattr(pc, "template_source", None) if pc else None,
            "prompt_contract_confidence": getattr(pc, "confidence", None) if pc else None,
            "harmony_model_active": bool(getattr(self, "_harmony_model_active", False)),
        }
        plr = self._prompt_layout_resolution
        if plr is not None:
            out["prompt_layout"] = plr.layout
            out["prompt_layout_source"] = plr.source
            out["prompt_layout_degraded"] = bool(plr.degraded)
            out["prompt_layout_evidence"] = (plr.evidence or "")[:240]
        else:
            out["prompt_layout"] = None
            out["prompt_layout_source"] = None
            out["prompt_layout_degraded"] = None
            out["prompt_layout_evidence"] = None
        pg = self._publisher_guidance
        if pg is not None:
            out["publisher_guidance_source"] = str(getattr(pg, "source", "") or "")
            out["publisher_default_reasoning"] = str(
                getattr(pg, "default_reasoning_without_system", "unknown") or "unknown"
            )
            out["publisher_thinking_tags"] = list(getattr(pg, "thinking_tags", ()) or ())
            out["publisher_guidance_confidence"] = _safe_float(getattr(pg, "confidence", None))
        else:
            out["publisher_guidance_source"] = None
            out["publisher_default_reasoning"] = None
            out["publisher_thinking_tags"] = None
            out["publisher_guidance_confidence"] = None
        rd = self._last_router_decision
        if rd is not None:
            out["router_selected_model"] = rd.selected_model
            out["router_confidence"] = rd.confidence
            out["router_task"] = rd.task
            out["router_scores"] = dict(rd.scores)
            out["router_reasoning"] = list(rd.reasoning)
        else:
            out["router_selected_model"] = None
            out["router_confidence"] = None
            out["router_task"] = None
            out["router_scores"] = None
            out["router_reasoning"] = None
        cc = self._chat_contract
        ts = getattr(self, "_last_template_safety", None)
        ts_dict = dict(ts) if isinstance(ts, dict) else None
        if self._llama is not None and (cc is not None or ts_dict):
            chat_blob: dict[str, Any] = {}
            if cc is not None:
                chat_blob = {
                    "model": cc.model_name,
                    "format": cc.format_name,
                    "source": cc.source,
                    "locked": bool(cc.locked),
                    "load_time_format": cc.format_name,
                    "load_time_source": cc.source,
                }
            if ts_dict is not None:
                chat_blob = {**chat_blob, "template_safety": ts_dict}
            if pc is not None:
                chat_blob = {
                    **chat_blob,
                    "effective_chat_format": getattr(pc, "chat_format", None),
                    "effective_template_source": getattr(pc, "template_source", None),
                    "per_request_lock_skipped": bool(
                        getattr(self, "_last_chat_contract_lock_skipped", False)
                    ),
                }
            out["chat_contract"] = chat_blob or None
        else:
            out["chat_contract"] = None
        out["inference_transparency"] = merge_native_telemetry_snapshot(
            self._inference_transparency_native
        )
        out["inference_transparency_native"] = (
            dict(self._inference_transparency_native)
            if self._inference_transparency_native
            else {"loaded": False, "role": "native"}
        )
        top = self._template_output_profile
        if top is not None:
            out.update(top.to_telemetry_dict())
        return out

    def loaded_n_ctx(self) -> Optional[int]:
        """Context size the model was actually loaded with (after any cap), or None.

        It asks llama.cpp while holding ``_llama_lock``, so the worker can call it from its own thread: while a
        model is being freed it returns None (UV106, U4f).
        """
        with self._llama_lock:
            llama = self._llama
            if llama is None:
                return None
            try:
                value = int(getattr(llama, "n_ctx", lambda: 0)() or self._n_ctx)
            except Exception:
                value = int(self._n_ctx or 0)
        return value if value > 0 else None

    def loaded_window(self) -> Optional[int]:
        """The loaded model's context size, as recorded when its load finished, or None. Safe from any thread.

        It never asks llama.cpp, so it never waits for ``_llama_lock``: the Settings page reads it (UD73).
        """
        return self._loaded_window

    def count_tokens(self, text: str) -> Optional[int]:
        """Tokens for ``text`` with the loaded model's tokenizer (no BOS), or None if unloaded.

        Plan S17: the worker fits chat history with it on the native path.
        Tokenizing only reads the model's vocabulary; it does not touch the context.
        It holds ``_llama_lock``, so a model is never freed during a count from another thread (UV108, U4f).
        """
        with self._llama_lock:
            llama = self._llama
            if llama is None or not callable(getattr(llama, "tokenize", None)):
                return None
            try:
                return len(llama.tokenize((text or "").encode("utf-8"), add_bos=False, special=True) or [])
            except Exception:
                return None

    def _clamp_max_tokens_for_prompt(
        self,
        max_tokens: int,
        *,
        context_window: int,
        limit_enabled: bool,
    ) -> int:
        """Clamp ``max_tokens`` to the room the formatted prompt leaves in the window.

        Plan S16 (V21): this used ``int(getattr(self._llama, "n_ctx", 0))``. In
        llama-cpp-python 0.3.x ``n_ctx`` is a method, so ``int()`` raised and every
        clamp was skipped ("clamp skipped" in the debug log). ``loaded_n_ctx()``
        calls it, falling back to the loaded and then the requested window.
        """
        from core.output_token_budget import (
            clamp_max_tokens_to_context,
            count_prompt_tokens_for_budget,
        )

        if not (self._last_formatted_prompt or "").strip():
            return max_tokens
        try:
            prompt_tokens_for_budget = count_prompt_tokens_for_budget(
                self._llama, self._last_formatted_prompt or ""
            )
            n_ctx = int(self.loaded_n_ctx() or context_window or 4096)
            clamped_max = clamp_max_tokens_to_context(
                n_ctx=n_ctx,
                prompt_token_count=prompt_tokens_for_budget,
                requested_max_tokens=max_tokens,
                limit_enabled=limit_enabled,
            )
            if clamped_max != max_tokens:
                _debug_logger.info(
                    "[OutputTokenBudget] max_tokens %s -> %s (prompt=%s n_ctx=%s limit_enabled=%s)",
                    max_tokens,
                    clamped_max,
                    prompt_tokens_for_budget,
                    n_ctx,
                    limit_enabled,
                )
            return clamped_max
        except Exception as exc:
            _debug_logger.warning(
                "[OutputTokenBudget] clamp skipped: %s (using max_tokens=%s)",
                exc,
                max_tokens,
            )
            return max_tokens

    def get_template_output_profile(self) -> Optional[TemplateOutputProfile]:
        return self._template_output_profile

    def _log_chat_contract_violation_if_any(self, text: str) -> None:
        bad, markers = detect_chat_contract_violation(text or "")
        if bad:
            logger.warning(
                "[ChatContract] CHAT CONTRACT VIOLATION DETECTED markers=%s",
                markers,
            )

    def load_model(
        self,
        model_path: str,
        n_gpu_layers: int,
        n_ctx: int,
        n_threads: int,
    ) -> None:
        # Collapse queued load bursts (A->B->C clicks) so only the latest pending load remains.
        self._cmd_queue.purge(
            lambda c: c.get("op") in ("load", "profile_behavior")
        )
        self._stamp_enqueue_meta(
            {
                "op": "load",
                "path": model_path,
                "n_gpu_layers": int(n_gpu_layers),
                "n_ctx": int(n_ctx),
                "n_threads": max(1, int(n_threads)),
            },
            priority=EnginePriority.control,
        )

    def unload_model(self) -> None:
        """Request immediate unload: cancel in-flight work and jump ahead of queued ops."""
        self.request_cancel_generation()
        self._cancel_behavior_profile.set()
        self._purge_pending_profile_ops()
        self._purge_queue_for_unload()
        self._stamp_enqueue_meta({"op": "unload"}, priority=EnginePriority.control)

    def set_sampling_overrides(self, **kwargs: Any) -> None:
        """User-controlled sampling knobs merged over native_chat_completion_kwargs defaults."""
        allowed = ("top_k", "top_p", "repeat_penalty", "presence_penalty", "min_p")
        self._sampling_overrides = {
            key: kwargs[key]
            for key in allowed
            if key in kwargs and kwargs[key] is not None
        }

    def enqueue_generation(
        self,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
        token_queue: queue.Queue,
        done_event: threading.Event,
        *,
        retrieval_context: str = "",
        task: PrimaryEngineTask | str = PrimaryEngineTask.chat,
        chat_format_mode: ChatFormatMode = "structured",
        reply_shape_policy: Any = None,
        sampling_overrides: dict[str, Any] | None = None,
        output_token_limit_enabled: bool = True,
        context_window: int = 4096,
        debug_caller: str = "chat",
        debug_exchange_id: int | None = None,
        debug_session_id: str = "",
    ) -> None:
        self._cancel_behavior_profile.set()
        self._generation_epoch += 1
        self._purge_pending_background_ops()
        self._purge_pending_profile_ops()
        self.request_cancel_generation()
        self._last_retrieval_context = (retrieval_context or "").strip()
        # Clear cancel before queueing so a job picked up immediately is not aborted.
        self._cancel_generation = False
        stamped = self._stamp_enqueue_meta(
            {
                "op": "generate",
                "messages": messages,
                "temperature": float(temperature),
                "max_tokens": int(max_tokens),
                "token_queue": token_queue,
                "done_event": done_event,
                "retrieval_context": self._last_retrieval_context,
                "task": task,
                "chat_format_mode": chat_format_mode,
                "reply_shape_policy": reply_shape_policy,
                "sampling_overrides": dict(sampling_overrides or {}),
                "output_token_limit_enabled": bool(output_token_limit_enabled),
                "context_window": int(context_window),
                "debug_caller": debug_caller,
                "debug_exchange_id": debug_exchange_id,
                "debug_session_id": debug_session_id,
                "epoch": self._generation_epoch,
            },
            priority=EnginePriority.interactive,
        )
        _ = stamped

    def enqueue_simple_completion(
        self,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
        out: list,
        done_event: threading.Event,
        *,
        task: PrimaryEngineTask | str,
        debug_caller: str = "helper",
        debug_exchange_id: int | None = None,
        progress: dict | None = None,
        cancel_event: threading.Event | None = None,
        think: bool = False,
    ) -> None:
        """Non-streaming completion for LLMWorker.generate() helpers (same thread as other ops).

        ``progress`` (S62): a dict this job updates as it runs (phase, tokens, text so far; see
        ``core.helper_progress_wait``). ``cancel_event``: set it to cancel this job alone.
        ``think`` (S63): the user had Think on as the request started; the job reasons when the
        model can and the context holds the reasoning budget (deep research's synthesis only).
        """
        self._purge_pending_profile_ops()
        self._stamp_enqueue_meta(
            {
                "op": "chat_once",
                "messages": messages,
                "temperature": float(temperature),
                "max_tokens": int(max_tokens),
                "out": out,
                "done_event": done_event,
                "task": task,
                "debug_caller": debug_caller,
                "debug_exchange_id": debug_exchange_id,
                "epoch": self._generation_epoch,
                "progress": progress,
                "cancel_event": cancel_event,
                "think": bool(think),
            },
            priority=EnginePriority.background,
        )

    def run(self) -> None:
        while not self._stop.is_set():
            try:
                cmd = self._cmd_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            self._begin_active_job(cmd)
            op = cmd.get("op")
            try:
                if op == "shutdown":
                    self._do_unload()
                    break
                if op == "load":
                    self._do_load(cmd)
                elif op == "unload":
                    self._do_unload()
                elif op == "profile_behavior":
                    self._do_profile_behavior()
                elif op == "generate":
                    self._do_generate(cmd)
                elif op == "chat_once":
                    self._do_chat_once(cmd)
            finally:
                if op not in ("generate", "chat_once"):
                    self._end_active_job(cmd)

    def _instantiate_llama(
        self,
        Llama,
        *,
        path: str,
        n_gpu_layers: int,
        n_ctx: int,
        n_threads: int,
    ):
        from core.native_llama_load import is_retryable_native_load_error, native_load_attempts

        last_exc: Exception | None = None
        for gpu_layers, ctx, label in native_load_attempts(n_gpu_layers, n_ctx):
            try:
                if label != "requested":
                    if label == "cpu_ctx2048":
                        self.status_update.emit("Retrying load on CPU with smaller context…")
                    elif label.startswith("gpu_ctx"):
                        self.status_update.emit(
                            f"Retrying GPU load with smaller context ({ctx:,} tokens)…"
                        )
                    else:
                        self.status_update.emit("Retrying load on CPU (GPU layers = 0)…")
                init_kw = dict(
                    model_path=path,
                    n_gpu_layers=gpu_layers,
                    n_ctx=ctx,
                    n_threads=n_threads,
                    verbose=False,
                )
                init_kw.update(llama_chat_format_kwarg())
                llama = Llama(**init_kw)
                if label != "requested":
                    logger.warning(
                        "[Native] Loaded with fallback %s (n_gpu_layers=%s n_ctx=%s)",
                        label,
                        gpu_layers,
                        ctx,
                    )
                return llama, gpu_layers, ctx, label
            except Exception as exc:
                last_exc = exc
                if not is_retryable_native_load_error(exc):
                    raise
                continue
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("Native model load produced no result")

    def _do_load(self, cmd: dict) -> None:
        path = resolve_internal_model_path(cmd.get("path") or "")
        requested_n_gpu = int(cmd.get("n_gpu_layers", 0))
        n_gpu = requested_n_gpu
        requested_n_ctx = int(cmd.get("n_ctx", 4096))
        from core.native_context_cap import cap_native_load_n_ctx

        n_ctx, ctx_cap_reason = cap_native_load_n_ctx(
            requested=requested_n_ctx,
            n_gpu_layers=n_gpu,
            model_path=path,
        )
        if ctx_cap_reason:
            self.status_update.emit(
                f"Context capped to {n_ctx:,} tokens for GPU load (unified memory)"
            )
        n_threads = int(cmd.get("n_threads") or 0)
        if n_threads < 1:
            n_threads = max(1, int(os.cpu_count() or 4))

        if not path or not os.path.isfile(path):
            self.load_finished.emit(False, f"Model file not found: {path}")
            self.status_update.emit("Native engine: no model file")
            return
        missing = missing_gguf_shards(path)
        if missing:
            shown = ", ".join(missing[:3])
            if len(missing) > 3:
                shown += f", +{len(missing) - 3} more"
            msg = f"Missing model shards: {shown}"
            self.load_finished.emit(False, msg)
            self.status_update.emit("Native engine load failed: missing shard files")
            return

        self._do_unload()
        Llama = get_llama_class()
        if Llama is None:
            self.load_finished.emit(False, "llama_cpp not available in this build")
            self.status_update.emit("Native engine: llama_cpp unavailable")
            return
        try:
            self.status_update.emit("Loading native model…")
            self._llama, n_gpu, n_ctx, load_label = self._instantiate_llama(
                Llama,
                path=path,
                n_gpu_layers=n_gpu,
                n_ctx=n_ctx,
                n_threads=n_threads,
            )
            self._model_path = path
            self._n_gpu_layers = n_gpu
            self._n_ctx = n_ctx
            self._n_threads = n_threads
            self._load_fallback_label = load_label
            try:
                self._model_reasoning_profile = detect_model_reasoning_profile(
                    self._llama,
                    model_path=self._model_path,
                )
                self._publisher_guidance = self._publisher_guidance_service.lookup_for_load(
                    path,
                    self._model_reasoning_profile.model_name
                    if self._model_reasoning_profile
                    else os.path.basename(path),
                )
                if self._publisher_guidance is not None and self._model_reasoning_profile is not None:
                    self._model_reasoning_profile = apply_guidance_to_reasoning_profile(
                        self._model_reasoning_profile,
                        self._publisher_guidance,
                    )
                self._execution_mode = str(self._model_reasoning_profile.default_mode)
            except Exception as e:
                logger.debug("[Native] reasoning profile detection failed: %s", e)
                self._model_reasoning_profile = None
                self._publisher_guidance = None
                self._execution_mode = "unknown"
            if self._model_reasoning_profile is not None:
                rp = self._model_reasoning_profile
                _debug_logger.info(
                    "[LLM-DEBUG] reasoning_profile=%s execution_mode=%s confidence=%.2f "
                    "detection=%s model_name=%s patterns=%s",
                    rp.supports_thinking_tokens,
                    self._execution_mode,
                    rp.reasoning_confidence,
                    rp.detection_method,
                    rp.model_name,
                    rp.thinking_token_patterns[:8],
                )
            if self._publisher_guidance is not None:
                pg = self._publisher_guidance
                _debug_logger.info(
                    "[README-GUIDANCE] load source=%s default=%s tags=%s",
                    pg.source,
                    pg.default_reasoning_without_system,
                    list(pg.thinking_tags)[:4],
                )
            pol = self.get_execution_policy()
            _debug_logger.info("[LLM-DEBUG] execution_policy=%s", pol)

            self.execution_policy = self.get_execution_policy()
            try:
                probe = resolve_prompt_contract(
                    self._llama,
                    [{"role": "user", "content": "hello"}],
                )
                self._last_prompt_contract = probe.contract
                self._harmony_model_active = is_harmony_contract(probe.contract)
                if probe.warning:
                    self.status_update.emit(probe.warning)
                    logger.warning("[PromptContract] %s model=%s", probe.warning, os.path.basename(path))
            except Exception as e:
                logger.warning("[PromptContract] load-time contract probe failed: %s", e)

            self._chat_contract = None
            try:
                mi = build_model_info_from_llama(llama=self._llama, model_path=path)
                resolved = resolve_chat_contract(mi)
                hk = {str(x) for x in (mi.get("chat_handler_keys") or []) if str(x).strip()}
                locked_cf = map_chat_contract_to_llama_chat_format(
                    resolved, handler_keys=hk or None
                )
                if locked_cf != resolved.format_name:
                    resolved = replace(
                        resolved,
                        format_name=locked_cf,
                        binding_reasoning=list(resolved.binding_reasoning)
                        + [f"handler_map -> {locked_cf}"],
                    )
                self._chat_contract = resolved
                try:
                    self._llama.chat_format = locked_cf
                except Exception as e:
                    logger.warning(
                        "[ChatContract] failed to pin llama.chat_format=%s: %s",
                        locked_cf,
                        e,
                    )
                reso = chat_contract_to_resolution(self._chat_contract)
                logger.info(
                    "[ChatContract] bound model=%s format=%s source=%s fallback_used=%s "
                    "reasoning=%s llama_chat_format=%s",
                    reso.model_name,
                    reso.selected_format,
                    self._chat_contract.source,
                    reso.fallback_used,
                    reso.reasoning,
                    getattr(self._llama, "chat_format", "?"),
                )
            except Exception as e:
                logger.warning("[ChatContract] bind failed: %s", e)
                self._chat_contract = None

            try:
                locked_cf = str(getattr(self._llama, "chat_format", "") or "").strip()
                self._template_output_profile = resolve_template_output_profile(
                    self._llama,
                    model_path=path,
                    harmony_model_active=bool(self._harmony_model_active),
                    effective_chat_format=locked_cf or None,
                    supports_thinking_tokens=bool(
                        self._model_reasoning_profile.supports_thinking_tokens
                        if self._model_reasoning_profile
                        else False
                    ),
                )
                top = self._template_output_profile
                logger.info(
                    "[TemplateOutputProfile] family=%s tier=%s runtime=%s jinja=%s scaffolds=%d",
                    top.family,
                    top.grammar_tier,
                    top.runtime_chat_format,
                    top.jinja_runtime,
                    len(top.scaffold_tokens()),
                )
                _debug_logger.info(
                    "[LLM-DEBUG] template_output_profile=%s",
                    top.to_telemetry_dict(),
                )
            except Exception as e:
                logger.warning("[TemplateOutputProfile] resolve failed: %s", e)
                self._template_output_profile = None

            reg_name = (
                (self._model_reasoning_profile.model_name if self._model_reasoning_profile else "")
                or ""
            ).strip() or os.path.basename(path)
            try:
                self._prompt_layout_resolution = resolve_prompt_layout(
                    model_id=reg_name,
                    model_display_name=reg_name,
                    model_path=path,
                    settings_override=get_internal_prompt_layout_override(),
                )
                plr = self._prompt_layout_resolution
                logger.info(
                    "[PromptLayout] layout=%s source=%s degraded=%s evidence=%s model=%s",
                    plr.layout,
                    plr.source,
                    plr.degraded,
                    plr.evidence,
                    reg_name,
                )
                _debug_logger.info(
                    "[LLM-DEBUG] prompt_layout=%s prompt_layout_source=%s "
                    "prompt_layout_degraded=%s",
                    plr.layout,
                    plr.source,
                    plr.degraded,
                )
            except Exception as e:
                logger.warning("[PromptLayout] resolve failed: %s", e)
                self._prompt_layout_resolution = None

            logger.info(
                "[Native] Loaded %s (n_gpu_layers=%s, n_ctx=%s, n_threads=%s, chat_format=%s)",
                path,
                n_gpu,
                n_ctx,
                n_threads,
                getattr(self._llama, "chat_format", "?"),
            )
            try:
                self._inference_transparency_native = snapshot_from_loaded_llama(
                    self._llama,
                    model_path=path,
                    requested_n_gpu_layers=requested_n_gpu,
                    n_ctx=n_ctx,
                    n_threads=n_threads,
                    role="native",
                )
                build = get_build_snapshot(refresh=True)
                self._gpu_offload_inactive_reason = gpu_offload_inactive_reason(
                    requested_n_gpu_layers=requested_n_gpu,
                    supports_gpu_offload=bool(build.get("supports_gpu_offload")),
                    load_fallback_label=load_label,
                    dri_render_accessible=dri_render_node_accessible(),
                )
                if self._gpu_offload_inactive_reason:
                    extra = ""
                    if self._gpu_offload_inactive_reason in (
                        "vulkan_runtime_unavailable",
                        "vulkan_loader_shadowed",
                        "libdrm_shadowed",
                    ):
                        from core.gpu_driver_preload import (
                            radv_icd_mapped,
                            shadowing_libdrm_amdgpu_path,
                            shadowing_libvulkan_loader_path,
                        )

                        extra = (
                            " libvulkan_shadow=%s libdrm_shadow=%s radv_icd=%s"
                            % (
                                shadowing_libvulkan_loader_path(),
                                shadowing_libdrm_amdgpu_path(),
                                radv_icd_mapped(),
                            )
                        )
                    logger.warning(
                        "[Native] GPU offload inactive (reason=%s, requested_n_gpu_layers=%s)%s",
                        self._gpu_offload_inactive_reason,
                        requested_n_gpu,
                        extra,
                    )
                log_inference_transparency(
                    logger,
                    role="Native",
                    snapshot=merge_native_telemetry_snapshot(
                        self._inference_transparency_native
                    ),
                )
            except Exception as e:
                logger.debug("[Native] inference transparency capture failed: %s", e)
                self._inference_transparency_native = None
                self._gpu_offload_inactive_reason = None
            self._router_profile_key = reg_name
            try:
                upsert_profile_from_loaded_model(
                    model_path=path,
                    display_name=reg_name,
                    context_length=int(n_ctx),
                )
            except Exception as e:
                logger.debug("[ModelRouter] upsert_profile_from_loaded_model failed: %s", e)
            self._cancel_generation = False
            ready_msg = f"Native model ready: {os.path.basename(path)}"
            if str(getattr(self, "_load_fallback_label", "requested")).startswith("cpu"):
                ready_msg += " (CPU fallback — adjust GPU layers in Settings)"
            elif self._gpu_offload_inactive_reason:
                ready_msg += " (CPU only — GPU offload unavailable in this session)"
            memory_pressure = self._memory_fit_after_load(path, n_gpu)
            self._loaded_window = self.loaded_n_ctx()  # before load_finished, which the Settings page follows
            self.load_finished.emit(True, os.path.basename(path))
            self.status_update.emit(ready_msg)
            if memory_pressure is not None:
                self.memory_pressure_warning.emit(memory_pressure)
            # Behavior profiling runs on a separate queued op so chat/generate is not
            # blocked behind load-time ablation (Gemma 4 can hang in diagnostic completions).
            self._stamp_enqueue_meta(
                {"op": "profile_behavior", "debug_caller": "profile_behavior"},
                priority=EnginePriority.maintenance,
            )
        except Exception as e:
            logger.exception("[Native] Load failed: %s", e)
            self._loaded_window = None
            self._close_llama(self._take_llama())
            self._model_path = None
            self._inference_transparency_native = None
            self._gpu_offload_inactive_reason = None
            self._file_backed_weight_bytes = 0
            self._memory_fit_context = None
            self._model_reasoning_profile = None
            self._execution_mode = "unknown"
            self.execution_policy = None
            self._prompt_layout_resolution = None
            self._model_behavior_profile = None
            self._model_behavior_override = None
            self._behavior_override_material = False
            self._router_profile_key = None
            self._chat_contract = None
            self.load_finished.emit(False, str(e))
            self.status_update.emit("Native engine load failed")

    def _do_profile_behavior(self) -> None:
        """Load-time model behavior profiling (ablation); must not run inside _do_load."""
        if self._llama is None:
            return
        if self._cancel_behavior_profile.is_set():
            return
        path = self._model_path or ""
        pol = self.get_execution_policy()
        stop_union = _StopEventUnion(self._stop, self._cancel_behavior_profile)
        self._model_behavior_profile = None
        self._model_behavior_override = None
        self._behavior_override_material = False
        try:
            mname = (
                self._model_reasoning_profile.model_name
                if self._model_reasoning_profile
                else ""
            ) or os.path.basename(path)
            if get_override(mname) is not None:
                _debug_logger.info(
                    "[LLM-SELF-HEAL] skip ablation — persisted override for model=%s",
                    mname,
                )
                ablation = None
            else:
                ablation = run_ablation_test(
                    self._llama,
                    messages=[{"role": "user", "content": "Hello"}],
                    model_profile=self._model_reasoning_profile,
                    execution_policy=pol,
                    scenarios=(SCENARIO_BASELINE,),
                    max_tokens=32,
                    temperature=0.0,
                    seed=42,
                    model_name=mname,
                    completion_timeout_sec=90.0,
                    stop_event=stop_union,
                )
            behavior_profile = classify_model_behavior(
                ablation_report=ablation,
                ground_truth_trace=None,
                causality_report=None,
                model_name=mname,
            )
            override = resolve_behavior_override(behavior_profile)
            self._model_behavior_profile = behavior_profile
            self._model_behavior_override = override
            self._behavior_override_material = override_materially_changes_policy(
                pol, override
            )
            _debug_logger.info(
                behavior_profile_log_event(
                    model=mname,
                    profile=behavior_profile,
                    override=override,
                    override_active=self._behavior_override_material,
                )
            )
            self.execution_policy = self.get_execution_policy()
        except Exception as e:
            logger.debug("[Native] model behavior profiling skipped: %s", e)
        finally:
            self._cancel_behavior_profile.clear()

    def _take_llama(self) -> Any:
        """Take the model out of ``_llama``, under ``_llama_lock``: no other thread can ask it from then on (U4f).

        Waits for a read already holding the lock (one ``n_ctx()`` or ``tokenize()``).
        """
        with self._llama_lock:
            llama, self._llama = self._llama, None
        return llama

    @staticmethod
    def _close_llama(llama: Any) -> None:
        """Free a model already taken out of ``_llama`` (``_take_llama``), on this thread."""
        if llama is None:
            return
        try:
            # llama-cpp-python exposes .close() on Llama in recent versions
            close = getattr(llama, "close", None)
            if callable(close):
                close()
        except Exception as e:
            logger.debug("[Native] close(): %s", e)

    def _do_unload(self) -> None:
        self._loaded_window = None  # first: the Settings page stops showing the window at once (UD73)
        self.request_cancel_generation()
        self._cancel_behavior_profile.set()
        self._chat_contract = None
        # The model leaves _llama before it is freed: llama-cpp-python frees its context, then the model, and a read
        # from another thread in that time crashed Qube (UV106, UV108).
        llama = self._take_llama()
        if llama is None:
            return
        try:
            self.status_update.emit("Unloading native model…")
            self._close_llama(llama)
        except Exception as e:
            logger.debug("[Native] close(): %s", e)
        finally:
            del llama  # as before, the model's last reference goes before gc.collect() below
            self._model_path = None
            self._inference_transparency_native = None
            self._gpu_offload_inactive_reason = None
            self._file_backed_weight_bytes = 0
            self._memory_fit_context = None
            self._last_trace_preflight = None
            self._last_formatted_prompt = None
            self._gt_token_ids = []
            self._gt_token_texts = []
            self._last_inference_messages = []
        self._last_merged_stops = []
        self._last_eos_token_str = ""
        self._last_prompt_contract = None
        self._harmony_model_active = False
        self._last_template_safety = None
        self._last_chat_contract_lock_skipped = False
        self._last_render_bundle = None
        self._bundle_contract_id = None
        self._model_reasoning_profile = None
        self._publisher_guidance = None
        self._template_output_profile = None
        self._execution_mode = "unknown"
        self.execution_policy = None
        self._model_behavior_profile = None
        self._model_behavior_override = None
        self._behavior_override_material = False
        self._router_profile_key = None
        self._prompt_layout_resolution = None
        self.status_update.emit("Native model unloaded")
        logger.info("[Native] Model unloaded")
        gc.collect()

    def _emit_token_trace_safe(
        self,
        assistant_text: str,
        live_collector: Optional[LiveStreamTokenTrace] = None,
        *,
        gt_capture_ids: Optional[list[int]] = None,
        prompt_tokens_for_gt: Optional[list[int]] = None,
    ) -> None:
        if self._llama is None or not token_trace_enabled():
            return
        cf = str(getattr(self._llama, "chat_format", "") or "")
        pre = self._last_trace_preflight or {}
        try:
            if live_collector is not None:
                live_collector.finalize(assistant_text)
            else:
                emit_posthoc_token_trace_fallback(
                    self._llama,
                    assistant_generated_text=assistant_text,
                    trace_preflight=self._last_trace_preflight,
                    chat_format=cf,
                )
            if (
                gt_capture_ids is not None
                and prompt_tokens_for_gt is not None
                and len(gt_capture_ids) > 0
            ):
                emit_sampler_ground_truth_complete(
                    self._llama,
                    gt_token_ids=list(gt_capture_ids),
                    prompt_tokens=prompt_tokens_for_gt,
                    live_trace=live_collector,
                    assistant_full_text=assistant_text,
                    trace_preflight=pre,
                    chat_format=cf,
                )
        except Exception as e:
            logger.debug("[Native] token trace emit failed: %s", e)

    def _emit_causality_safe(
        self,
        assistant_text: str,
        live_trace: Optional[LiveStreamTokenTrace],
        gt_ids: Optional[list[int]],
        prompt_tok: Optional[list[int]],
    ) -> None:
        """Post-inference only; gated by QUBE_LLM_CAUSALITY=1."""
        if not causality_report_enabled() or self._llama is None:
            return
        pv = self._last_prompt_validation
        if pv is None:
            return
        try:
            maybe_emit_execution_causality_report(
                self._llama,
                assistant_text=assistant_text,
                prompt_validation=pv,
                parity=self._last_parity_report,
                trace_preflight=self._last_trace_preflight or {},
                chat_format=str(getattr(self._llama, "chat_format", "") or ""),
                lm_studio_reference=load_lm_studio_reference_from_env(),
                live_token_ids=list(live_trace.token_ids)
                if live_trace is not None
                else None,
                ground_truth_token_ids=gt_ids,
                prompt_tokens=prompt_tok,
            )
        except Exception as e:
            logger.debug("[Native] causality emit failed: %s", e)

    def _emit_counterfactual_safe(
        self,
        assistant_text: str,
        live_trace: Optional[LiveStreamTokenTrace],
        gt_ids: Optional[list[int]],
        prompt_tok: Optional[list[int]],
    ) -> None:
        """Post-inference analytical scenarios; gated by QUBE_LLM_COUNTERFACTUAL=1."""
        if not counterfactual_report_enabled() or self._llama is None:
            return
        if not (self._last_formatted_prompt or "").strip():
            return
        try:
            maybe_emit_counterfactual_simulations(
                self._llama,
                rendered_prompt=self._last_formatted_prompt,
                messages=list(self._last_inference_messages or []),
                chat_format=str(getattr(self._llama, "chat_format", "") or ""),
                merged_stop_tokens=list(self._last_merged_stops or []),
                eos_token_str=self._last_eos_token_str or "",
                model_metadata=getattr(self._llama, "metadata", None) or {},
                parity_baseline=self._last_parity_report,
                assistant_text=assistant_text,
                ground_truth_token_ids=gt_ids,
                prompt_tokens=prompt_tok,
                live_token_ids=list(live_trace.token_ids)
                if live_trace is not None
                else None,
            )
        except Exception as e:
            logger.debug("[Native] counterfactual emit failed: %s", e)

    def _prepare_validation_and_logs(
        self,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
        stream: bool,
        *,
        task: PrimaryEngineTask | str = PrimaryEngineTask.chat,
        chat_format_mode: ChatFormatMode = "structured",
        reply_shape_policy: Any = None,
        turn_sampling_overrides: dict[str, Any] | None = None,
        debug_caller: str = "native",
        debug_exchange_id: int | None = None,
        debug_session_id: str = "",
        allow_thinking: bool = True,
        user_think: bool | None = None,
    ) -> tuple[PromptContract, dict[str, Any]]:
        """Resolve prompt contract, then emit prompt integrity validation + logs.

        ``allow_thinking=False`` renders the prompt with thinking off whatever the
        chat's Think setting (helper tasks and one-shot completions). ``user_think``
        (S63): resolve the call's policy with this Think setting instead of the live one.
        """
        assert self._llama is not None
        self._last_debug_exchange_id = debug_exchange_id
        self._last_debug_session_id = debug_session_id
        self._last_render_bundle = None
        self._bundle_contract_id = None
        task_policy = policy_for_task(
            task,
            harmony_model_active=self._harmony_model_active,
        )
        self._last_execution_task = task_policy.task
        self._last_task_policy = task_policy
        self._last_chat_format_mode = chat_format_mode
        self._last_reply_shape_policy = reply_shape_policy
        messages = normalize_messages_for_task(messages, task_policy.task)
        cc_kw = {
            **native_chat_completion_kwargs(self._llama),
            **self._sampling_overrides,
            **(turn_sampling_overrides or {}),
        }
        try:
            uq = extract_last_user_query(messages)
            ctx_blob = " ".join(
                str((m or {}).get("content") or "")
                for m in (messages or [])[-4:]
                if isinstance(m, dict)
            )
            models = get_registry_models()
            decision = route_model(uq, models, context=ctx_blob, task_hint=None)
            self._last_router_decision = decision
            loaded_bn = os.path.basename(self._model_path or "") or ""
            logger.info(
                "[ModelRouter] selected_model=%s confidence=%.4f task=%s loaded_model=%s aligned=%s "
                "scores=%s reasoning=%s",
                decision.selected_model,
                decision.confidence,
                decision.task,
                loaded_bn,
                bool(loaded_bn and decision.selected_model == loaded_bn),
                decision.scores,
                decision.reasoning,
            )
        except Exception as e:
            logger.warning("[ModelRouter] routing skipped: %s", e)
            self._last_router_decision = None
        contract_result = resolve_prompt_contract(
            self._llama,
            messages,
            task=task_policy.task,
            chat_format_mode=chat_format_mode,
            reply_shape_policy=reply_shape_policy,
        )
        contract = contract_result.contract
        self._harmony_model_active = is_harmony_contract(contract)
        self._last_template_safety = getattr(contract_result, "template_safety", None)
        if contract_result.warning:
            logger.warning("[PromptContract] %s", contract_result.warning)
        assert_prompt_contract(contract)

        ts_blob = getattr(contract_result, "template_safety", None) or {}
        _unsafe_template = contract.template_source == "fallback_unsafe_gguf" or bool(
            ts_blob.get("unsafe") if isinstance(ts_blob, dict) else False
        )

        lock_eligible = (
            self._chat_contract is not None
            and self._chat_contract.locked
            and contract.mode == "messages"
        )
        locked_cf_would: Optional[str] = None
        if lock_eligible:
            h = getattr(self._llama, "_chat_handlers", None) or {}
            hk = {str(k) for k in h.keys()} if isinstance(h, dict) else set()
            locked_cf_would = map_chat_contract_to_llama_chat_format(
                self._chat_contract, handler_keys=hk or None
            )

        logger.info(
            "[PromptContractLock] resolved_chat_format=%s resolved_template_source=%s "
            "unsafe_template=%s lock_eligible=%s locked_cf_would=%s",
            contract.chat_format,
            contract.template_source,
            _unsafe_template,
            lock_eligible,
            locked_cf_would,
        )

        if not _unsafe_template and lock_eligible and locked_cf_would is not None:
            if contract.chat_format != locked_cf_would:
                logger.info(
                    "[ChatContract] enforcing locked format=%s (prompt_contract had %s)",
                    locked_cf_would,
                    contract.chat_format,
                )
                contract = replace(
                    contract,
                    chat_format=locked_cf_would,
                    stop=stops_for_format(locked_cf_would),
                )
            try:
                self._llama.chat_format = locked_cf_would
            except Exception as e:
                logger.warning(
                    "[ChatContract] failed to set llama.chat_format=%s: %s",
                    locked_cf_would,
                    e,
                )

        self._last_chat_contract_lock_skipped = bool(_unsafe_template and lock_eligible)

        logger.info(
            "[PromptContractLock] after_lock_block chat_format=%s template_source=%s "
            "per_request_lock_skipped=%s",
            contract.chat_format,
            contract.template_source,
            self._last_chat_contract_lock_skipped,
        )

        if _unsafe_template and (contract.chat_format or "").strip() == "chat_template.default":
            logger.critical(
                "ChatContract override violation: unsafe template forced GGUF format "
                "(contract.chat_format=%r template_source=%r)",
                contract.chat_format,
                contract.template_source,
            )

        if contains_template_markers(contract.messages or []):
            logger.warning(
                "[PromptContract] possible_double_templating model=%s mode=%s",
                os.path.basename(self._model_path or "") or "unknown",
                contract.mode,
            )

        if contract.mode == "messages" and contract.chat_format:
            try:
                self._llama.chat_format = contract.chat_format
            except Exception as e:
                logger.warning("[PromptContract] failed to set chat_format=%s: %s", contract.chat_format, e)
            act_cf = str(getattr(self._llama, "chat_format", "") or "").strip()
            want_cf = str(contract.chat_format).strip()
            if act_cf != want_cf:
                logger.warning(
                    "[PromptContract] llama.chat_format mismatch after assignment: intended=%r actual=%r",
                    contract.chat_format,
                    getattr(self._llama, "chat_format", None),
                )

        pol = (
            self.get_execution_policy()
            if user_think is None
            else self._policy_with_user_think(user_think)
        )
        if not allow_thinking:
            pol = thinking_off_for_call(pol)
        self._last_call_policy = pol
        if contract.mode == "rendered":
            prompt_txt = contract.prompt or ""
            recon_note = "contract_mode=rendered"
            merged_stops = list(contract.stop or [])
            self._last_render_bundle = None
            self._bundle_contract_id = None
            self._last_reasoning_mode = None
            self._last_chat_template_kwargs = {}
        else:
            bundle, recon_note, _fmt_stop = build_prompt_bundle(
                self._llama,
                list(contract.messages or messages),
                self._model_reasoning_profile,
                pol,
                effective_chat_format=contract.chat_format,
                suppress_gguf_metadata=_unsafe_template,
                prompt_contract_stops=list(contract.stop or []),
                publisher_guidance=self._publisher_guidance,
                template_output_profile=self._template_output_profile,
            )
            prompt_txt = bundle.prompt
            merged_stops = list(bundle.stop_tokens)
            self._last_render_bundle = bundle
            self._bundle_contract_id = id(contract)
            from core.qwen3_thinking_policy import template_kwargs_for_thinking_policy

            self._last_reasoning_mode = str(bundle.reasoning_mode)
            self._last_chat_template_kwargs = template_kwargs_for_thinking_policy(
                pol,
                model_path=str(self._model_path or ""),
                model_name=(
                    self._model_reasoning_profile.model_name
                    if self._model_reasoning_profile
                    else os.path.basename(self._model_path or "")
                ),
            )
        eos_s, _ = llama_eos_bos_strings(self._llama)
        merged_stops = apply_debug_stop_mode(list(merged_stops or []), eos_s)
        _val_cf = (
            str(contract.chat_format or "").strip()
            if contract.mode == "messages" and contract.chat_format
            else str(getattr(self._llama, "chat_format", "") or "")
        )
        pv = validate_chat_inference(
            rendered_prompt=prompt_txt or "",
            messages=messages,
            chat_format=_val_cf,
            merged_stop_tokens=merged_stops,
            eos_token_str=eos_s,
            model_metadata=getattr(self._llama, "metadata", None) or {},
            reconstruction_ok=bool(prompt_txt is not None),
            model_reasoning_profile_detected=self._model_reasoning_profile is not None,
            execution_mode=str(pol.execution_mode),
            task=task_policy.task,
            harmony_reply_guidance_applied=task_policy.include_harmony_reply_guidance,
            harmony_phrase_stops_applied=task_policy.include_harmony_phrase_stops,
        )
        self._last_prompt_validation = pv
        ref = load_lm_studio_reference_from_env()
        parity = None
        if ref:
            snap = native_snapshot_for_parity(
                rendered_prompt=prompt_txt or "",
                chat_format=_val_cf,
                stop_tokens=merged_stops,
                messages=contract.messages or messages,
            )
            parity = compute_parity_score(snap, ref)
        self._last_parity_report = parity
        log_prompt_validation_jsonlines(
            pv,
            parity,
            chat_format=_val_cf,
            merged_stop_count=len(merged_stops),
            reconstruction_note=recon_note or "",
            task_type=task_policy.task.value,
            chat_format_mode=(
                chat_format_mode
                if task_policy.task == PrimaryEngineTask.chat
                else None
            ),
            harmony_reply_guidance_applied=task_policy.include_harmony_reply_guidance,
            harmony_phrase_stops_applied=task_policy.include_harmony_phrase_stops,
        )
        log_native_inference_request(
            self._llama,
            model_path=self._model_path,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=stream,
            native_cc_kw={**cc_kw, "stop": merged_stops},
            contract=contract,
            precomputed_prompt=prompt_txt,
            precomputed_merged_stops=merged_stops,
            precomputed_recon_note=recon_note or "",
            task_type=task_policy.task.value,
            chat_format_mode=(
                chat_format_mode
                if task_policy.task == PrimaryEngineTask.chat
                else None
            ),
            message_roles=message_roles_summary(messages),
            harmony_reply_guidance_applied=task_policy.include_harmony_reply_guidance,
            harmony_phrase_stops_applied=task_policy.include_harmony_phrase_stops,
            debug_caller=debug_caller,
            debug_exchange_id=debug_exchange_id,
        )
        self._last_trace_preflight = {
            "prompt_tail": (prompt_txt or "")[-200:],
            "assistant_anchor_present": pv.assistant_anchor_present,
            "merged_stops": list(merged_stops[:50]),
            "eos_token_str": eos_s,
            "sampling_snapshot": {
                "temperature": temperature,
                "max_tokens": max_tokens,
                "top_p": cc_kw.get("top_p"),
                "repeat_penalty": cc_kw.get("repeat_penalty"),
                "stream": stream,
            },
        }
        self._last_formatted_prompt = prompt_txt
        self._last_inference_messages = list(messages)
        self._last_merged_stops = list(merged_stops)
        self._last_eos_token_str = eos_s
        self._last_prompt_contract = contract
        return contract, cc_kw

    def _completion_prompt_and_stops(
        self,
        contract: PromptContract,
        messages: list[dict],
        *,
        thinking_off: bool = False,
    ) -> tuple[str, list[str]]:
        """
        Build the exact prompt string and merged stop list passed to ``create_completion``.

        Uses ``PromptContract`` + ``reconstruct_formatted_prompt`` (messages-style contracts)
        or ``contract.prompt`` (rendered). ``llama.chat_format`` is set from ``contract.chat_format``
        when present so reconstruction matches the chosen template.

        ``thinking_off=True`` re-renders the turn's own contract with thinking off
        instead of reusing its bundle (the empty-stream fallback of a Think turn).
        """
        assert self._llama is not None
        _ts = getattr(self, "_last_template_safety", None)
        _unsafe_completion = contract.template_source == "fallback_unsafe_gguf" or (
            isinstance(_ts, dict) and bool(_ts.get("unsafe"))
        )
        if _unsafe_completion:
            logger.debug(
                "[ChatHandlerBypass] model=%s reason=unsafe_template mode=raw_completion",
                os.path.basename(self._model_path or "") or "(unknown)",
            )
        if contract.chat_format:
            try:
                self._llama.chat_format = contract.chat_format
            except Exception as e:
                logger.warning("[PromptContract] failed to set chat_format=%s: %s", contract.chat_format, e)
            act_cf = str(getattr(self._llama, "chat_format", "") or "").strip()
            want_cf = str(contract.chat_format).strip()
            if act_cf != want_cf:
                logger.warning(
                    "[PromptContract] llama.chat_format mismatch after assignment: intended=%r actual=%r",
                    contract.chat_format,
                    getattr(self._llama, "chat_format", None),
                )

        if contract.mode == "rendered":
            return (contract.prompt or ""), list(contract.stop or [])

        if (
            not thinking_off
            and self._last_render_bundle is not None
            and self._bundle_contract_id is not None
            and id(contract) == self._bundle_contract_id
        ):
            b = self._last_render_bundle
            return (b.prompt, list(b.stop_tokens))

        # A contract without the turn's bundle is an output-check retry: it never
        # thinks (plan: Think fixes). Templates with ``enable_thinking`` get it off;
        # a plain ChatML prompt for a Qwen3-family model gets the empty block.
        from core.cognition_prompt_adapter import prefill_qwen3_empty_think
        from core.qwen3_thinking_policy import template_kwargs_for_thinking_policy

        off_kwargs = template_kwargs_for_thinking_policy(
            thinking_off_for_call(self.get_execution_policy()),
            model_path=str(self._model_path or ""),
            model_name=(
                self._model_reasoning_profile.model_name
                if self._model_reasoning_profile
                else os.path.basename(self._model_path or "")
            ),
        )
        prompt_txt, fmt_stop, _note = reconstruct_formatted_prompt(
            self._llama,
            list(contract.messages or messages),
            effective_chat_format=contract.chat_format,
            suppress_gguf_metadata=_unsafe_completion,
            chat_template_kwargs=off_kwargs or None,
        )
        if prompt_txt is None:
            logger.warning(
                "[Native] reconstruct_formatted_prompt returned None (%s); using empty prompt",
                _note,
            )
            prompt_txt = ""
        elif off_kwargs:
            prompt_txt = prefill_qwen3_empty_think(
                prompt_txt, "chatml", str(self._model_path or "")
            )
        merged, _ = merge_stop_lists(list(contract.stop or []), fmt_stop)
        return prompt_txt, list(merged)

    def _finalize_engine_input_trace(
        self,
        *,
        prompt_str: str,
        merged_stops: list[str],
        messages_snapshot: Optional[list[dict[str, Any]]],
        contract_mode: str,
    ) -> None:
        """``serialized_input`` is exactly the string passed to ``Llama.create_completion``."""
        trace = EngineInputTrace(
            model_name=os.path.basename(self._model_path or "") or "(unknown)",
            timestamp=time.time(),
            input_mode="completion",
            messages=messages_snapshot,
            prompt=prompt_str,
            serialized_input=prompt_str,
            chat_format=str(getattr(self._llama, "chat_format", "") or "") or None,
            stop_tokens=list(merged_stops),
            source="llama_cpp_completion",
            capture_notes=f"prompt_contract_mode={contract_mode}",
        )
        EngineInputTracer().log(trace)
        log_engine_input_trace_ground_truth(EngineInputTracer().get_last())

    def _execute_from_contract(
        self,
        contract: PromptContract,
        messages: list[dict],
        *,
        temperature: float,
        max_tokens: int,
        cc_kw: dict[str, Any],
        stream: bool,
    ) -> Any:
        assert self._llama is not None
        assert_prompt_contract(contract)
        prompt_str, merged_stops = self._completion_prompt_and_stops(contract, messages)
        prompt_str = prepare_completion_prompt(self._llama, prompt_str)
        pol = self.get_execution_policy()
        td_ctx = {
            "request_id": getattr(self, "_last_debug_exchange_id", None),
            "exchange_id": getattr(self, "_last_debug_exchange_id", None),
            "session_id": str(getattr(self, "_last_debug_session_id", "") or ""),
            "model_name": os.path.basename(self._model_path or "") or "",
        }
        emit_l2_prompt(
            prompt_str,
            {
                **td_ctx,
                "template_source": str(getattr(contract, "template_source", "") or ""),
                "chat_format_mode": str(getattr(self, "_last_chat_format_mode", "") or ""),
                "execution_mode": str(getattr(pol, "execution_mode", "") or ""),
                "prompt_contract_mode": str(getattr(contract, "mode", "") or ""),
                "chat_format": str(getattr(contract, "chat_format", "") or ""),
            },
        )
        cc_payload = {
            k: v
            for k, v in cc_kw.items()
            if k not in ("messages",)
        }
        emit_l1_engine_request(
            {
                "prompt": prompt_str,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "stream": stream,
                "echo": False,
                "stop": merged_stops,
                **cc_payload,
            },
            td_ctx,
        )
        out = self._llama.create_completion(
            prompt=prompt_str,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=stream,
            echo=False,
            stop=merged_stops,
            **cc_kw,
        )
        if engine_input_trace_enabled():
            snap: Optional[list[dict[str, Any]]] = None
            if contract.mode == "messages":
                snap = copy.deepcopy(list(contract.messages or messages))
            self._finalize_engine_input_trace(
                prompt_str=prompt_str,
                merged_stops=merged_stops,
                messages_snapshot=snap,
                contract_mode=str(contract.mode),
            )
        return out

    def _continue_after_reasoning(
        self,
        contract: PromptContract,
        messages: list[dict],
        continuation: str,
        *,
        temperature: float,
        max_tokens: int,
        context_window: int,
        output_token_limit_enabled: bool,
        cc_kw: dict[str, Any],
    ) -> Any:
        """Stream the answer after the reasoning was closed early.

        The prompt is the turn's prompt, then ``continuation`` (the reasoning so
        far, a short note and the closing tag), so the model goes on with the
        answer. ``max_tokens`` is the answer's limit, clamped to the room left.
        """
        from core.output_token_budget import (
            clamp_max_tokens_to_context,
            count_prompt_tokens_for_budget,
        )

        assert self._llama is not None
        prompt_str, merged_stops = self._completion_prompt_and_stops(contract, messages)
        prompt_str = prepare_completion_prompt(self._llama, prompt_str) + continuation
        answer_max = max_tokens
        try:
            answer_max = clamp_max_tokens_to_context(
                n_ctx=int(self.loaded_n_ctx() or context_window or 4096),
                prompt_token_count=count_prompt_tokens_for_budget(self._llama, prompt_str),
                requested_max_tokens=max_tokens,
                limit_enabled=output_token_limit_enabled,
            )
        except Exception as exc:
            _debug_logger.warning("[Think] continuation clamp skipped: %s", exc)
        _debug_logger.info(
            "[Think] reasoning closed early; continuing with the answer "
            "(continuation_chars=%d max_tokens=%d)",
            len(continuation),
            answer_max,
        )
        return self._llama.create_completion(
            prompt=prompt_str,
            temperature=temperature,
            max_tokens=answer_max,
            stream=True,
            echo=False,
            stop=merged_stops,
            **cc_kw,
        )

    def execute_from_contract(self, contract: PromptContract, messages: list[dict]) -> str:
        """
        Adapter consumed by adaptive_retry.maybe_retry().
        Uses conservative defaults for a one-shot retry.
        """
        retry_budget = int(getattr(self, "_adaptive_retry_max_tokens", None) or 512)
        r = self._execute_from_contract(
            contract,
            messages,
            temperature=0.2,
            max_tokens=max(retry_budget, 512),
            cc_kw=native_chat_completion_kwargs(self._llama),
            stream=False,
        )
        text = str((r.get("choices") or [{}])[0].get("text") or "")
        # A retry may replace the streamed answer: keep reasoning out of it.
        return strip_saved_reasoning(text)

    def _do_generate(self, cmd: dict) -> None:
        token_queue: queue.Queue = cmd["token_queue"]
        done_event: threading.Event = cmd["done_event"]
        raw_messages = cmd.get("messages") or []
        messages = normalize_chat_messages(raw_messages)
        temperature = float(cmd.get("temperature", 0.7))
        max_tokens = int(cmd.get("max_tokens", 512))
        output_token_limit_enabled = bool(cmd.get("output_token_limit_enabled", True))
        context_window = int(cmd.get("context_window") or 4096)
        effective_max_tokens = max_tokens

        if self._llama is None:
            token_queue.put(("error", "Native model not loaded, please load a model first or use the external server mode"))
            token_queue.put(("end", ""))
            self._end_active_job(cmd)
            done_event.set()
            return

        if self._cancel_generation:
            _debug_logger.warning(
                "[Native] generate aborted before prompt prep (cancelled=%s exchange=%s)",
                True,
                cmd.get("debug_exchange_id"),
            )
            token_queue.put(("end", ""))
            self._end_active_job(cmd)
            done_event.set()
            return

        self._cancel_behavior_profile.clear()
        started_at = time.perf_counter()
        stream_t0 = time.monotonic()
        final_text = ""
        live_trace: Optional[LiveStreamTokenTrace] = None
        gt_capture_ids: list[int] = []
        prompt_tokens_for_gt: list[int] = []
        self._gt_token_ids = []
        self._gt_token_texts = []

        try:
            gen_task = cmd.get("task") or PrimaryEngineTask.chat
            contract, _cc_kw = self._prepare_validation_and_logs(
                messages,
                temperature,
                max_tokens,
                stream=True,
                task=gen_task,
                chat_format_mode=cmd.get("chat_format_mode") or "structured",
                reply_shape_policy=cmd.get("reply_shape_policy"),
                turn_sampling_overrides=cmd.get("sampling_overrides"),
                debug_caller=str(cmd.get("debug_caller") or "chat"),
                debug_exchange_id=cmd.get("debug_exchange_id"),
                debug_session_id=str(cmd.get("debug_session_id") or ""),
                allow_thinking=gen_task == PrimaryEngineTask.chat,
            )
            max_tokens = self._clamp_max_tokens_for_prompt(
                max_tokens,
                context_window=context_window,
                limit_enabled=output_token_limit_enabled,
            )
            effective_max_tokens = max_tokens
            # Think: a turn that may reason gets its own channel for the reasoning,
            # and the reasoning budget on top of the answer's token limit.
            call_pol = getattr(self, "_last_call_policy", None)
            reasoning_splitter: Optional[ReasoningChannelSplitter] = None
            first_call_max_tokens = max_tokens
            if call_pol is not None and bool(call_pol.allow_thinking_tokens):
                reasoning_splitter = ReasoningChannelSplitter(
                    prompt_opens_reasoning(self._last_formatted_prompt or "")
                )
                first_call_max_tokens = self._clamp_max_tokens_for_prompt(
                    max_tokens + REASONING_TOKEN_BUDGET,
                    context_window=context_window,
                    limit_enabled=True,
                )
            reasoning_result = None
            cf = str(getattr(self._llama, "chat_format", "") or "")
            pre = self._last_trace_preflight or {}

            gt_early_sent = False
            chunk_count = 0
            stream_finish_reason = ""
            # How the reply the user keeps ended ("stop": the model's own end), for
            # the worker's history check (S65). Unknown ("") when a fallback or a
            # retry wrote it.
            self.last_turn_finish_reason = ""
            finish_reason_known = True

            if token_trace_enabled():
                live_trace = LiveStreamTokenTrace(
                    self._llama,
                    self._last_trace_preflight,
                    cf,
                )
                ptxt = self._last_formatted_prompt or ""
                prompt_tokens_for_gt = build_prompt_tokens_for_completion(
                    self._llama, ptxt
                )

                def _gt_early(ids: list[int]) -> None:
                    nonlocal gt_early_sent
                    gt_early_sent = True
                    emit_sampler_ground_truth_early(
                        self._llama,
                        token_ids=list(ids),
                        prompt_tokens=prompt_tokens_for_gt,
                        trace_preflight=pre,
                        chat_format=cf,
                    )

                ctx = sampler_token_generate_capture(
                    capture_ids=gt_capture_ids,
                    early_n=token_trace_early_n(),
                    early_callback=_gt_early,
                )
            else:
                ctx = None

            _stream_cm = ctx if ctx is not None else nullcontext()
            with _stream_cm:
                log_inference_token_begin(
                    caller=str(cmd.get("debug_caller") or "chat"),
                    exchange_id=cmd.get("debug_exchange_id"),
                    stream=True,
                )
                cmd["inference_started_at"] = time.monotonic()
                stream = self._execute_from_contract(
                    contract,
                    messages,
                    temperature=temperature,
                    max_tokens=first_call_max_tokens,
                    cc_kw=_cc_kw,
                    stream=True,
                )
                if reasoning_splitter is not None:
                    wall_cap_s = 600.0 + REASONING_STREAM_EXTRA_S

                    def _abort_reason() -> Optional[str]:
                        if self._cancel_generation:
                            return "cancelled"
                        if (time.monotonic() - stream_t0) > wall_cap_s:
                            logger.warning(
                                "[Native] generate stream wall timeout (%ss)", int(wall_cap_s)
                            )
                            return "timeout"
                        return None

                    def _on_raw_chunk(delta: str, finish_reason: Optional[str]) -> None:
                        nonlocal chunk_count
                        chunk_count += 1
                        if live_trace is not None:
                            live_trace.feed_delta(delta, finish_reason)

                    def _continue(continuation: str):
                        return self._continue_after_reasoning(
                            contract,
                            messages,
                            continuation,
                            temperature=temperature,
                            max_tokens=max_tokens,
                            context_window=context_window,
                            output_token_limit_enabled=output_token_limit_enabled,
                            cc_kw=_cc_kw,
                        )

                    reasoning_result = run_reasoning_stream(
                        stream,
                        splitter=reasoning_splitter,
                        start_continuation=_continue,
                        on_reasoning=lambda r: token_queue.put(("reasoning", r)),
                        on_answer=lambda a: token_queue.put(("delta", a)),
                        on_reasoning_end=lambda info: token_queue.put(
                            ("reasoning_end", dict(info))
                        ),
                        should_abort=_abort_reason,
                        answer_token_budget=max_tokens,
                        reasoning_token_budget=REASONING_TOKEN_BUDGET,
                        reasoning_time_budget_s=REASONING_TIME_BUDGET_S,
                        on_raw_chunk=_on_raw_chunk,
                    )
                    final_text = reasoning_result.answer_text
                    if reasoning_result.finish_reason in ("stop", "length"):
                        stream_finish_reason = reasoning_result.finish_reason
                    cmd["reasoning"] = {
                        "text": reasoning_result.reasoning_text,
                        "seconds": reasoning_result.reasoning_seconds,
                        "tokens": reasoning_result.reasoning_tokens,
                        "cut_short": reasoning_result.cut_short,
                    }
                    logger.info(
                        "[Think] reasoning_tokens=%d reasoning_s=%.1f answer_tokens=%d "
                        "cut_short=%s continued=%s finish=%s",
                        reasoning_result.reasoning_tokens,
                        reasoning_result.reasoning_seconds,
                        reasoning_result.answer_tokens,
                        reasoning_result.cut_short or "-",
                        reasoning_result.continued,
                        reasoning_result.finish_reason or "-",
                    )
                else:
                    for chunk in stream:
                        chunk_count += 1
                        if self._cancel_generation:
                            break
                        if (time.monotonic() - stream_t0) > 600.0:
                            logger.warning("[Native] generate stream wall timeout (600s)")
                            break
                        try:
                            ch0 = chunk.get("choices", [{}])[0]
                            delta = ch0.get("text") or ""
                            finish_reason = ch0.get("finish_reason")
                        except Exception:
                            delta = ""
                            finish_reason = None
                        if live_trace is not None:
                            live_trace.feed_delta(delta, finish_reason)
                        if delta:
                            final_text += delta
                            token_queue.put(("delta", delta))
                        if finish_reason in ("stop", "length"):
                            stream_finish_reason = str(finish_reason or "")
                            break
                cmd["inference_finished_at"] = time.monotonic()
                log_inference_token_end(
                    caller=str(cmd.get("debug_caller") or "chat"),
                    exchange_id=cmd.get("debug_exchange_id"),
                )
                if (
                    not self._cancel_generation
                    and (final_text or "").strip()
                ):
                    from core.output_token_budget import probable_max_tokens_truncation

                    trunc_reason = probable_max_tokens_truncation(
                        final_text,
                        stream_finish_reason=stream_finish_reason,
                        max_tokens=effective_max_tokens,
                        limit_enabled=output_token_limit_enabled,
                    )
                    if trunc_reason:
                        token_queue.put(
                            (
                                "notice",
                                {"kind": "max_tokens", "reason": trunc_reason},
                            )
                        )
                    cmd["truncation_notice_reason"] = trunc_reason
                cmd["stream_finish_reason"] = stream_finish_reason
                cmd["effective_max_tokens"] = effective_max_tokens

            if self._cancel_generation:
                _debug_logger.warning(
                    "[Native] generate aborted after prompt prep without token stream "
                    "(cancelled=%s exchange=%s inference_started=%s chunks=%s)",
                    True,
                    cmd.get("debug_exchange_id"),
                    bool(cmd.get("inference_started_at")),
                    chunk_count,
                )
                token_queue.put(("end", final_text))
            elif not (final_text or "").strip():
                logger.warning(
                    "[Native] Streaming produced no text (chunks=%d); retrying non-stream once",
                    chunk_count,
                )
                try:
                    # A Think turn that gave no answer falls back without thinking.
                    prompt_str, merged_stops = self._completion_prompt_and_stops(
                        contract, messages, thinking_off=reasoning_splitter is not None
                    )
                    prompt_str = prepare_completion_prompt(self._llama, prompt_str)
                    safe_stops = _minimal_safe_stops(self._llama, merged_stops)
                    ns_result = self._llama.create_completion(
                        prompt=prompt_str,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        stream=False,
                        echo=False,
                        stop=safe_stops,
                        **_cc_kw,
                    )
                    recovered = strip_saved_reasoning(
                        _completion_text_from_result(ns_result)
                    ).strip()
                    if recovered:
                        final_text = recovered
                        finish_reason_known = False
                        # Hold UI/TTS until validation/retry — a format
                        # fallback may replace this provisional output.
                        token_queue.put(("recovery", recovered))
                except Exception as exc:
                    logger.warning(
                        "[Native] empty-stream non-stream fallback failed: %s", exc
                    )

            if not self._cancel_generation and token_trace_enabled() and gt_capture_ids:
                self._gt_token_ids = list(gt_capture_ids)
                self._gt_token_texts = detokenize_sampler_token_ids(
                    self._llama, prompt_tokens_for_gt, self._gt_token_ids
                )
                if not gt_early_sent and self._gt_token_ids:
                    emit_sampler_ground_truth_early(
                        self._llama,
                        token_ids=self._gt_token_ids[: token_trace_early_n()],
                        prompt_tokens=prompt_tokens_for_gt,
                        trace_preflight=pre,
                        chat_format=cf,
                    )

            if not self._cancel_generation:

                def _turn_notice(kind: str, payload: dict | None = None) -> None:
                    body: dict = {"kind": kind}
                    if payload:
                        body.update(payload)
                    token_queue.put(("notice", body))

                self._turn_notice_hook = _turn_notice
                try:
                    final_text, final_contract, val_trace, validation = (
                        run_output_validation_and_retry(
                            self,
                            final_text=final_text,
                            contract=contract,
                            messages=messages,
                            max_tokens=max_tokens,
                            session_id=str(cmd.get("debug_session_id") or ""),
                            phase="post_stream",
                            inference_finished_at=cmd.get("inference_finished_at"),
                            stream_finish_reason=str(
                                cmd.get("stream_finish_reason") or ""
                            ),
                            truncation_notice_reason=cmd.get(
                                "truncation_notice_reason"
                            ),
                            effective_max_tokens=int(
                                cmd.get("effective_max_tokens") or max_tokens
                            ),
                        )
                    )
                finally:
                    if hasattr(self, "_turn_notice_hook"):
                        delattr(self, "_turn_notice_hook")
                retry_used = val_trace.retry_used
                logger.info(
                    "[OutputValidation] validation_issues=%s severity=%s retry_attempted=%s retry_used=%s retry_reason=%s post_inference_ms=%s original_format=%s final_format=%s sanitized_len=%d raw_len=%d",
                    validation.issues,
                    validation.severity,
                    val_trace.retry_attempted,
                    retry_used,
                    val_trace.retry_reason,
                    val_trace.post_inference_ms,
                    val_trace.original_format,
                    val_trace.final_format,
                    val_trace.sanitized_len,
                    val_trace.first_pass_raw_len,
                )
                if val_trace.retry_replaced_stream:
                    token_queue.put(("replace", final_text))
                self.last_turn_finish_reason = (
                    str(cmd.get("stream_finish_reason") or "")
                    if finish_reason_known and not val_trace.retry_replaced_stream
                    else ""
                )
                self._last_prompt_contract = final_contract
                latest_user_query = ""
                for _m in reversed(messages):
                    if str((_m or {}).get("role", "")).lower() == "user":
                        latest_user_query = str((_m or {}).get("content") or "")
                        break
                quality = evaluate_response_quality(
                    user_query=latest_user_query,
                    output=final_text,
                    context=self._last_retrieval_context,
                )
                needs_review = quality.score < 0.4
                logger.info(
                    "[ResponseQuality] response_quality_score=%.3f response_quality_issues=%s "
                    "response_quality_confidence=%s needs_review=%s",
                    quality.score,
                    quality.issues,
                    quality.confidence,
                    needs_review,
                )
                self._log_chat_contract_violation_if_any(final_text)
                try:
                    record_inference_feedback(
                        (self._router_profile_key or "").strip()
                        or os.path.basename(self._model_path or ""),
                        float(quality.score),
                    )
                except Exception as e:
                    logger.debug("[ModelRouter] record_inference_feedback failed: %s", e)
                model_key = (self._router_profile_key or "").strip() or os.path.basename(
                    self._model_path or ""
                )
                latency = max(0.0, time.perf_counter() - started_at)
                try:
                    perf = self._performance_store.update_model_metrics(
                        model_name=model_key,
                        validation_result=validation,
                        quality_score=float(quality.score),
                        latency=latency,
                        retry_used=bool(retry_used),
                    )
                    if perf is not None:
                        logger.info(
                            "[ModelPerformance] %s",
                            {
                                "model": model_key,
                                "performance_update": {
                                    "quality": round(float(perf.avg_response_quality), 4),
                                    "latency": round(float(perf.avg_latency), 4),
                                    "retry_used": bool(retry_used),
                                    "failure_rate": round(float(perf.structural_failure_rate), 4),
                                },
                            },
                        )
                except Exception as e:
                    logger.debug("[ModelPerformance] update failed: %s", e)

                self._emit_token_trace_safe(
                    final_text,
                    live_trace,
                    gt_capture_ids=gt_capture_ids if gt_capture_ids else None,
                    prompt_tokens_for_gt=prompt_tokens_for_gt
                    if prompt_tokens_for_gt
                    else None,
                )
                self._emit_causality_safe(
                    final_text,
                    live_trace,
                    gt_capture_ids if gt_capture_ids else None,
                    prompt_tokens_for_gt if prompt_tokens_for_gt else None,
                )
                self._emit_counterfactual_safe(
                    final_text,
                    live_trace,
                    gt_capture_ids if gt_capture_ids else None,
                    prompt_tokens_for_gt if prompt_tokens_for_gt else None,
                )
                token_queue.put(("end", final_text))
        except Exception as e:
            logger.exception("[Native] Generation error: %s", e)
            _debug_logger.exception("[Native] Generation error: %s", e)
            token_queue.put(("error", str(e)))
            self._emit_token_trace_safe(
                final_text,
                live_trace,
                gt_capture_ids=gt_capture_ids if gt_capture_ids else None,
                prompt_tokens_for_gt=prompt_tokens_for_gt
                if prompt_tokens_for_gt
                else None,
            )
            self._emit_causality_safe(
                final_text,
                live_trace,
                gt_capture_ids if gt_capture_ids else None,
                prompt_tokens_for_gt if prompt_tokens_for_gt else None,
            )
            self._emit_counterfactual_safe(
                final_text,
                live_trace,
                gt_capture_ids if gt_capture_ids else None,
                prompt_tokens_for_gt if prompt_tokens_for_gt else None,
            )
            token_queue.put(("end", final_text))
        finally:
            if not cmd.get("inference_finished_at"):
                cmd["inference_finished_at"] = time.monotonic()
            self._end_active_job(cmd)
            done_event.set()

    def _helper_reasoning_skip_reason(self, max_tokens: int) -> str:
        """Why a helper job the user asked to reason will not (S63, D149), or ``""``.

        ``"model"``: the call's policy allows no reasoning (the model cannot reason, or the engine
        is not the internal one). ``"context"``: the loaded context cannot hold the prompt, the
        full reasoning budget and the answer's limit.
        """
        call_pol = getattr(self, "_last_call_policy", None)
        if call_pol is None or not bool(call_pol.allow_thinking_tokens):
            return "model"
        try:
            from core.output_token_budget import count_prompt_tokens_for_budget

            prompt_tokens = int(
                count_prompt_tokens_for_budget(self._llama, self._last_formatted_prompt or "")
            )
        except Exception as exc:
            _debug_logger.warning("[Think] helper context check skipped: %s", exc)
            return ""
        n_ctx = int(self.loaded_n_ctx() or 0)
        if n_ctx and prompt_tokens + REASONING_TOKEN_BUDGET + int(max_tokens) > n_ctx:
            logger.info(
                "[Think] helper context too small for reasoning: prompt=%d budget=%d answer=%d n_ctx=%d",
                prompt_tokens,
                REASONING_TOKEN_BUDGET,
                int(max_tokens),
                n_ctx,
            )
            return "context"
        return ""

    def _helper_reasoning_stream(
        self,
        cmd: dict,
        stream: Any,
        *,
        splitter: ReasoningChannelSplitter,
        contract: PromptContract,
        messages: list[dict],
        temperature: float,
        max_tokens: int,
        cc_kw: dict[str, Any],
        note: Callable[..., None],
        track: bool,
    ) -> Any:
        """A helper job's stream through the reasoning channel (S63, D149).

        The chat's channel: the same splitter, budget, loop guard and close. The budget is the
        2,048 tokens alone, with no time limit, so the reasoning's length does not depend on the
        hardware's speed (D149 a). Progress for the wait (``core.helper_progress_wait``): every
        token counts; the phase is ``"thinking"`` while the model reasons, ``"rereading"`` while it
        reads the prompt and its reasoning again after an early close (a quiet phase), and
        ``"writing"`` from the first answer token. Timestamps are written before the phase.
        """
        state = {"phase": "reading", "tokens": 0, "answer": ""}

        def _phase(name: str) -> None:
            if track and state["phase"] != name:
                state["phase"] = name
                note(phase_at=time.monotonic(), phase=name)

        def _on_raw_chunk(delta: str, finish_reason: Optional[str]) -> None:
            if track and (delta or not finish_reason):
                _t = time.monotonic()
                state["tokens"] += 1
                note(tokens=state["tokens"], last_token_at=_t)
                if state["tokens"] == 1:
                    note(first_token_at=_t)

        def _on_answer(piece: str) -> None:
            state["answer"] += piece
            note(text=state["answer"])
            _phase("writing")

        def _abort() -> Optional[str]:
            return "cancelled" if self._should_cancel_background_job(cmd) else None

        def _continue(continuation: str):
            _phase("rereading")
            return self._continue_after_reasoning(
                contract,
                messages,
                continuation,
                temperature=temperature,
                max_tokens=max_tokens,
                context_window=int(self.loaded_n_ctx() or 4096),
                output_token_limit_enabled=True,
                cc_kw=cc_kw,
            )

        return run_reasoning_stream(
            stream,
            splitter=splitter,
            start_continuation=_continue,
            on_reasoning=lambda _r: _phase("thinking"),
            on_answer=_on_answer,
            on_reasoning_end=lambda _info: None,
            should_abort=_abort,
            answer_token_budget=max_tokens,
            reasoning_token_budget=REASONING_TOKEN_BUDGET,
            reasoning_time_budget_s=float("inf"),
            on_raw_chunk=_on_raw_chunk,
        )

    def _do_chat_once(self, cmd: dict) -> None:
        out: list = cmd["out"]
        done_event: threading.Event = cmd["done_event"]
        raw_messages = cmd.get("messages") or []
        messages = normalize_chat_messages(raw_messages)
        temperature = float(cmd.get("temperature", 0.1))
        max_tokens = int(cmd.get("max_tokens", 1000))
        cancelled = False
        progress: Optional[dict] = cmd.get("progress")

        def _note(**kw: Any) -> None:
            # S62: the waiting side reads this dict; single assignments only (engine thread writes).
            if progress is not None:
                for k, v in kw.items():
                    progress[k] = v

        if self._llama is None:
            _note(failed=True)
            out.append("")
            self._end_active_job(cmd)
            done_event.set()
            return

        if self._should_cancel_background_job(cmd):
            _note(cancelled=True)
            out.append("")
            self._end_active_job(cmd, cancelled=True)
            done_event.set()
            return

        started_at = time.perf_counter()
        _now = time.monotonic()
        _note(started_at=_now, phase_at=_now, phase="reading")
        text = ""
        n_tokens = 0
        think_requested = bool(cmd.get("think"))
        reasoning_splitter: Optional[ReasoningChannelSplitter] = None
        reasoning_payload: Optional[dict] = None
        try:
            contract, _cc_kw = self._prepare_validation_and_logs(
                messages,
                temperature,
                max_tokens,
                stream=True,
                task=cmd.get("task") or PrimaryEngineTask.chat,
                debug_caller=str(cmd.get("debug_caller") or "helper"),
                debug_exchange_id=cmd.get("debug_exchange_id"),
                # Helper tasks never think (no reasoning display, small budgets), except deep
                # research's synthesis when the user had Think on as the request started (S63).
                allow_thinking=think_requested,
                user_think=True if think_requested else None,
            )
            first_call_max_tokens = max_tokens
            if think_requested:
                skipped = self._helper_reasoning_skip_reason(max_tokens)
                if skipped == "context":
                    # D149 (b): the budget S60 measured or none; render the prompt without it.
                    contract, _cc_kw = self._prepare_validation_and_logs(
                        messages,
                        temperature,
                        max_tokens,
                        stream=True,
                        task=cmd.get("task") or PrimaryEngineTask.chat,
                        debug_caller=str(cmd.get("debug_caller") or "helper"),
                        debug_exchange_id=cmd.get("debug_exchange_id"),
                        allow_thinking=False,
                    )
                if skipped:
                    _note(reasoning_skipped=skipped)
                    logger.info("[Think] helper reasoning skipped: %s", skipped)
                else:
                    reasoning_splitter = ReasoningChannelSplitter(
                        prompt_opens_reasoning(self._last_formatted_prompt or "")
                    )
                    first_call_max_tokens = max_tokens + REASONING_TOKEN_BUDGET
            cf = str(getattr(self._llama, "chat_format", "") or "")
            pre = self._last_trace_preflight or {}
            gt_capture_ids: list[int] = []
            prompt_tokens_for_gt: list[int] = []
            self._gt_token_ids = []
            self._gt_token_texts = []
            gt_early_sent = False

            if token_trace_enabled():
                ptxt = self._last_formatted_prompt or ""
                prompt_tokens_for_gt = build_prompt_tokens_for_completion(
                    self._llama, ptxt
                )

                def _gt_early_once(ids: list[int]) -> None:
                    nonlocal gt_early_sent
                    gt_early_sent = True
                    emit_sampler_ground_truth_early(
                        self._llama,
                        token_ids=list(ids),
                        prompt_tokens=prompt_tokens_for_gt,
                        trace_preflight=pre,
                        chat_format=cf,
                    )

                _once_cm = sampler_token_generate_capture(
                    capture_ids=gt_capture_ids,
                    early_n=token_trace_early_n(),
                    early_callback=_gt_early_once,
                )
            else:
                _once_cm = nullcontext()

            with _once_cm:
                log_inference_token_begin(
                    caller=str(cmd.get("debug_caller") or "helper"),
                    exchange_id=cmd.get("debug_exchange_id"),
                    stream=True,
                )
                cmd["inference_started_at"] = time.monotonic()
                stream = self._execute_from_contract(
                    contract,
                    messages,
                    temperature=temperature,
                    max_tokens=first_call_max_tokens,
                    cc_kw=_cc_kw,
                    stream=True,
                )
                if reasoning_splitter is not None:
                    reasoning_result = self._helper_reasoning_stream(
                        cmd,
                        stream,
                        splitter=reasoning_splitter,
                        contract=contract,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        cc_kw=_cc_kw,
                        note=_note,
                        track=progress is not None,
                    )
                    cancelled = reasoning_result.finish_reason == "cancelled"
                    text = "" if cancelled else reasoning_result.answer_text
                    n_tokens = int(progress.get("tokens") or 0) if progress is not None else 0
                    if reasoning_result.saw_reasoning:
                        reasoning_payload = {
                            "text": reasoning_result.reasoning_text.strip(),
                            "seconds": reasoning_result.reasoning_seconds,
                            "tokens": reasoning_result.reasoning_tokens,
                            "cut_short": reasoning_result.cut_short,
                        }
                    cmd["reasoning"] = reasoning_payload
                    logger.info(
                        "[Think] helper reasoning_tokens=%d reasoning_s=%.1f answer_tokens=%d "
                        "cut_short=%s continued=%s finish=%s",
                        reasoning_result.reasoning_tokens,
                        reasoning_result.reasoning_seconds,
                        reasoning_result.answer_tokens,
                        reasoning_result.cut_short or "-",
                        reasoning_result.continued,
                        reasoning_result.finish_reason or "-",
                    )
                else:
                    for chunk in stream:
                        if self._should_cancel_background_job(cmd):
                            cancelled = True
                            break
                        try:
                            ch0 = chunk.get("choices", [{}])[0]
                            delta = ch0.get("text") or ""
                            finish_reason = ch0.get("finish_reason")
                        except Exception:
                            delta = ""
                            finish_reason = None
                        if progress is not None and (delta or not finish_reason):
                            _t = time.monotonic()
                            n_tokens += 1
                            # Timestamps before the phase: the waiting side reads key by key.
                            _note(tokens=n_tokens, last_token_at=_t)
                            if n_tokens == 1:
                                _note(phase_at=_t, first_token_at=_t, phase="writing")
                        if delta:
                            text += delta
                            _note(text=text)
                        if finish_reason in ("stop", "length"):
                            break
                cmd["inference_finished_at"] = time.monotonic()
                if not cancelled:
                    _note(phase_at=time.monotonic(), phase="checking")
                log_inference_token_end(
                    caller=str(cmd.get("debug_caller") or "helper"),
                    exchange_id=cmd.get("debug_exchange_id"),
                )

            if reasoning_payload is not None and not cancelled:
                _note(reasoning=reasoning_payload)
            if cancelled:
                _note(cancelled=True)
                text = ""
                out.append("")
            else:
                text, final_contract, val_trace, validation = run_output_validation_and_retry(
                    self,
                    final_text=text,
                    contract=contract,
                    messages=messages,
                    max_tokens=max_tokens,
                    session_id=str(cmd.get("debug_session_id") or ""),
                    phase="chat_once",
                    inference_finished_at=cmd.get("inference_finished_at"),
                )
                retry_used = val_trace.retry_used
                logger.info(
                    "[OutputValidation] validation_issues=%s severity=%s retry_attempted=%s retry_used=%s retry_reason=%s post_inference_ms=%s original_format=%s final_format=%s sanitized_len=%d raw_len=%d",
                    validation.issues,
                    validation.severity,
                    val_trace.retry_attempted,
                    retry_used,
                    val_trace.retry_reason,
                    val_trace.post_inference_ms,
                    val_trace.original_format,
                    val_trace.final_format,
                    val_trace.sanitized_len,
                    val_trace.first_pass_raw_len,
                )
                self._last_prompt_contract = final_contract
                latest_user_query = ""
                for _m in reversed(messages):
                    if str((_m or {}).get("role", "")).lower() == "user":
                        latest_user_query = str((_m or {}).get("content") or "")
                        break
                quality = evaluate_response_quality(
                    user_query=latest_user_query,
                    output=text,
                    context=self._last_retrieval_context,
                )
                needs_review = quality.score < 0.4
                logger.info(
                    "[ResponseQuality] response_quality_score=%.3f response_quality_issues=%s "
                    "response_quality_confidence=%s needs_review=%s",
                    quality.score,
                    quality.issues,
                    quality.confidence,
                    needs_review,
                )
                self._log_chat_contract_violation_if_any(text)
                try:
                    record_inference_feedback(
                        (self._router_profile_key or "").strip()
                        or os.path.basename(self._model_path or ""),
                        float(quality.score),
                    )
                except Exception as e:
                    logger.debug("[ModelRouter] record_inference_feedback failed: %s", e)
                model_key = (self._router_profile_key or "").strip() or os.path.basename(
                    self._model_path or ""
                )
                latency = max(0.0, time.perf_counter() - started_at)
                try:
                    perf = self._performance_store.update_model_metrics(
                        model_name=model_key,
                        validation_result=validation,
                        quality_score=float(quality.score),
                        latency=latency,
                        retry_used=bool(retry_used),
                    )
                    if perf is not None:
                        logger.info(
                            "[ModelPerformance] %s",
                            {
                                "model": model_key,
                                "performance_update": {
                                    "quality": round(float(perf.avg_response_quality), 4),
                                    "latency": round(float(perf.avg_latency), 4),
                                    "retry_used": bool(retry_used),
                                    "failure_rate": round(float(perf.structural_failure_rate), 4),
                                },
                            },
                        )
                except Exception as e:
                    logger.debug("[ModelPerformance] update failed: %s", e)
                out.append(text)
            once_trace: Optional[LiveStreamTokenTrace] = None
            if token_trace_enabled() and not cancelled:
                once_trace = LiveStreamTokenTrace(
                    self._llama,
                    self._last_trace_preflight,
                    cf,
                )
                once_trace.feed_delta(text, "stop")
                if gt_capture_ids:
                    self._gt_token_ids = list(gt_capture_ids)
                    self._gt_token_texts = detokenize_sampler_token_ids(
                        self._llama, prompt_tokens_for_gt, self._gt_token_ids
                    )
                    if not gt_early_sent and self._gt_token_ids:
                        emit_sampler_ground_truth_early(
                            self._llama,
                            token_ids=self._gt_token_ids[: token_trace_early_n()],
                            prompt_tokens=prompt_tokens_for_gt,
                            trace_preflight=pre,
                            chat_format=cf,
                        )
            self._emit_token_trace_safe(
                text,
                once_trace,
                gt_capture_ids=gt_capture_ids if gt_capture_ids else None,
                prompt_tokens_for_gt=prompt_tokens_for_gt
                if prompt_tokens_for_gt
                else None,
            )
            self._emit_causality_safe(
                text,
                once_trace,
                gt_capture_ids if gt_capture_ids else None,
                prompt_tokens_for_gt if prompt_tokens_for_gt else None,
            )
            self._emit_counterfactual_safe(
                text,
                once_trace,
                gt_capture_ids if gt_capture_ids else None,
                prompt_tokens_for_gt if prompt_tokens_for_gt else None,
            )
        except Exception as e:
            logger.exception("[Native] chat_once error: %s", e)
            _note(failed=True)
            out.append("")
        finally:
            if not cmd.get("inference_finished_at"):
                cmd["inference_finished_at"] = time.monotonic()
            self._end_active_job(cmd, cancelled=cancelled)
            done_event.set()
