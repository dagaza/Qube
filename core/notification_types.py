"""Structured notification events for tray, in-app toasts, and OS notifications."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from core.app_notification_types import AppNotificationRequest

if TYPE_CHECKING:
    from core.gpu_offload_fit import GpuOffloadReduction
    from core.model_memory_fit import ModelMemoryPressure


class NotificationSeverity(str, Enum):
    INFO = "info"
    SUCCESS = "success"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


NotificationCategory = Literal[
    "voice",
    "turn",
    "tool",
    "system",
    "background",
    "memory",
    "update",
]


@dataclass(frozen=True)
class NotificationAction:
    label: str
    action_id: str


@dataclass
class NotificationEvent:
    """Canonical notification payload consumed by NotificationService."""

    title: str
    body: str
    severity: NotificationSeverity = NotificationSeverity.INFO
    category: NotificationCategory = "system"
    event_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    action_label: str | None = None
    action_id: str | None = None
    auto_dismiss_ms: int = 0
    dedupe_key: str | None = None
    coalesce_group: str | None = None
    rate_limit_key: str | None = None
    rate_limit_sec: float = 0.0
    tray_bump: bool = False
    timestamp: float = field(default_factory=time.time)
    show_preview: bool = False
    show_countdown: bool = False
    icon_name: str | None = None

    def to_app_request(self) -> AppNotificationRequest:
        return AppNotificationRequest(
            title=self.title,
            body=self.body,
            action_label=self.action_label,
            action_id=self.action_id,
            auto_dismiss_ms=self.auto_dismiss_ms,
            show_countdown=self.show_countdown,
            icon_name=self.icon_name,
            severity=self.severity.value,
            category=self.category,
            event_id=self.event_id,
            dedupe_key=self.dedupe_key,
        )


# Well-known event builders
def turn_complete_event(*, session_id: str, preview: str = "") -> NotificationEvent:
    body = preview.strip() if preview else "Your assistant finished responding."
    return NotificationEvent(
        title="Reply ready",
        body=body,
        severity=NotificationSeverity.SUCCESS,
        category="turn",
        action_label="Open Qube",
        action_id="open_main_window",
        auto_dismiss_ms=5000,
        dedupe_key=f"turn_complete:{session_id}",
        rate_limit_key="turn_complete",
        rate_limit_sec=0.0,
    )


def turn_failed_event(*, session_id: str, reason: str = "", in_front: bool = False) -> NotificationEvent:
    """In place of "Reply ready" when the reply failed; the chat itself says why. ``in_front``: the user is in Qube, but not in
    that chat, so there is no "Open Qube"."""
    failed = replace(
        turn_complete_event(session_id=session_id, preview=reason or "Open the chat to see what happened."),
        title="The reply failed",
        severity=NotificationSeverity.WARNING,
        auto_dismiss_ms=10_000,
    )
    return replace(failed, action_label=None, action_id=None) if in_front else failed


def stt_failed_event(*, reason: str = "") -> NotificationEvent:
    body = reason.strip() or "I didn't catch that — try again."
    return NotificationEvent(
        title="Voice input",
        body=body,
        severity=NotificationSeverity.WARNING,
        category="voice",
        action_label="Open Qube",
        action_id="open_main_window",
        auto_dismiss_ms=6000,
        dedupe_key="stt_failed",
        rate_limit_key="stt_failed",
        rate_limit_sec=10.0,
        tray_bump=True,
    )


VOICE_INPUT_UNAVAILABLE_BODY = (
    "Voice input unavailable — another application may be using your microphone. "
    "You may still use the text-based mode for interaction with your assistant."
)


def voice_input_unavailable_event() -> NotificationEvent:
    """Tier-A reactive notice when mic capture cannot open (e.g. call app holds the device)."""
    return NotificationEvent(
        title="Voice input unavailable",
        body=VOICE_INPUT_UNAVAILABLE_BODY,
        severity=NotificationSeverity.WARNING,
        category="voice",
        auto_dismiss_ms=0,
        dedupe_key="voice_input_unavailable",
        rate_limit_key="voice_input_unavailable",
        rate_limit_sec=60.0,
        tray_bump=True,
    )


def mic_error_event(*, detail: str = "") -> NotificationEvent:
    """Legacy builder — prefer ``voice_input_unavailable_event`` for mic open failures."""
    body = detail.strip() or "Microphone unavailable — check audio settings."
    return NotificationEvent(
        title="Microphone",
        body=body,
        severity=NotificationSeverity.WARNING,
        category="voice",
        action_label="Open Settings",
        action_id="open_settings",
        auto_dismiss_ms=0,
        dedupe_key="mic_error",
        rate_limit_key="mic_error",
        rate_limit_sec=60.0,
        tray_bump=True,
    )


def native_gpu_offload_inactive_event(
    *,
    model_name: str,
    reason: str,
) -> NotificationEvent:
    """Warn when GPU layers are configured but llama.cpp runs on CPU only."""
    name = str(model_name or "").strip() or "Model"
    if reason == "no_dri_access":
        detail = (
            "Chat still works on CPU. The GPU device nodes under /dev/dri are not "
            "accessible to this Qube process. Start Qube from your normal desktop "
            "session (not a restricted IDE terminal), then log out and back in if "
            "you were recently added to the render group."
        )
    elif reason == "libdrm_shadowed":
        detail = (
            "Chat still works on CPU. A Python package (usually a ROCm build of torch) "
            "loaded its own older libdrm_amdgpu before the Vulkan driver, so no Vulkan "
            "GPU device was found. Restart Qube; if this persists, report it with "
            "~/.qube/logs/qube.log."
        )
    elif reason == "vulkan_loader_shadowed":
        detail = (
            "Chat still works on CPU. The app loaded a bundled Vulkan loader instead of "
            "the system libvulkan used by Mesa RADV. Install the next Qube update or restart "
            "after upgrading; if this persists, report it with ~/.qube/logs/qube.log."
        )
    elif reason == "vulkan_runtime_unavailable":
        detail = (
            "Chat still works on CPU. A Vulkan-capable llama-cpp build is installed, "
            "but no Vulkan GPU device was found in this session. Check that "
            "`vulkaninfo --summary` lists your GPU (mesa-vulkan-drivers installed), "
            "then restart Qube and reload the model."
        )
    else:
        detail = (
            "Chat still works on CPU. Install a GPU-capable llama-cpp build "
            "(Vulkan on AMD/Intel Linux): run ./scripts/install_llama_cpp_gpu.sh "
            "from the Qube repo, then restart Qube."
        )
    body = (
        f"{name} loaded successfully, but GPU offload is inactive while Settings "
        f"still request GPU layers. {detail}"
    )
    return NotificationEvent(
        title="Model on CPU (GPU offload inactive)",
        body=body,
        severity=NotificationSeverity.WARNING,
        category="system",
        action_label="Open AI & Models",
        action_id="open_settings_section:ai.models",
        auto_dismiss_ms=0,
        dedupe_key=f"native_gpu_offload_inactive:{reason}",
        rate_limit_key="native_gpu_offload_inactive",
        rate_limit_sec=120.0,
        tray_bump=True,
    )


NATIVE_RELOAD_DEDUPE_KEY = "native_hardware_reload"  # one notification: waiting, reloading, reloaded


def _changed_load_settings(before: tuple[str, int, int, int] | None, after: tuple[str, int, int, int] | None) -> str:
    """For a sentence: "a context limit of 16,384 and 20 GPU layers". Both are path, GPU layers, context, threads."""
    if before is None or after is None:
        return "your new settings"
    changes = []
    if after[2] != before[2]:
        changes.append(f"a context limit of {after[2]:,}")
    if after[1] != before[1]:
        changes.append(f"{after[1]} GPU layer{'' if after[1] == 1 else 's'}")
    if after[3] != before[3]:
        changes.append(f"{after[3]} CPU thread{'' if after[3] == 1 else 's'}")
    return " and ".join(changes) or "your new settings"


def native_model_reload_waits_event() -> NotificationEvent:
    """A changed setting reloads the model, but a reply is being written."""
    return NotificationEvent(
        title="The model reloads after this reply",
        body="Your new setting needs a reload of the model. Qube finishes this reply first.",
        dedupe_key=NATIVE_RELOAD_DEDUPE_KEY,
        icon_name="fa5s.cube",
    )


def native_model_reloading_event(
    before: tuple[str, int, int, int] | None, after: tuple[str, int, int, int] | None
) -> NotificationEvent:
    """While the model loads again for a changed setting. ``before`` and ``after``: path, GPU layers, context, threads."""
    name = Path(after[0]).name if after else ""
    return NotificationEvent(
        title="Reloading the model",
        body=(
            f"{name or 'The model'} loads again with {_changed_load_settings(before, after)}. A large model can take a "
            "while. You can go on writing: Qube answers when the model is ready."
        ),
        dedupe_key=NATIVE_RELOAD_DEDUPE_KEY,
        icon_name="fa5s.cube",
    )


def native_model_reloaded_from_settings_event(
    *,
    model_name: str,
    cpu_fallback: bool = False,
) -> NotificationEvent:
    """Toast when a settings-driven native reload succeeds (GPU/CPU/context)."""
    name = str(model_name or "").strip() or "Model"
    if cpu_fallback:
        body = (
            f"{name} is ready on CPU — GPU offload did not fit in memory. "
            "Lower GPU layers in Settings → AI & Models if you want to try again."
        )
    else:
        body = (
            f"{name} is ready with your updated hardware settings "
            "(GPU layers, CPU threads, or context limit)."
        )
    return NotificationEvent(
        title="Model reloaded",
        body=body,
        severity=NotificationSeverity.SUCCESS,
        category="system",
        auto_dismiss_ms=6000,
        dedupe_key=NATIVE_RELOAD_DEDUPE_KEY,
        rate_limit_key="native_hardware_reload",
        rate_limit_sec=3.0,
        icon_name="fa5s.cube",
    )


def _format_duration(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    if s < 60:
        return f"{s} s"
    return f"{s // 60} min {s % 60} s"


def native_model_memory_pressure_event(pressure: ModelMemoryPressure) -> NotificationEvent:
    """Warn when the native model's weights don't fit in free memory and are read from disk.

    ``predicted`` comes right after a load; ``observed`` after a reply during which the
    weights were read from disk more than once.
    """
    gib = 1024**3
    name = str(pressure.model_name or "").strip() or "The model"
    weights_gb = pressure.file_backed_bytes / gib
    free_gb = max(0, pressure.available_bytes) / gib
    where = f"about {weights_gb:.1f} GB of its weights in system memory"
    if not pressure.weights_stay_mapped and pressure.n_layers:
        cpu_layers = max(0, pressure.n_layers - max(0, pressure.n_gpu_layers))
        where += f" ({cpu_layers} of {pressure.n_layers} layers on the CPU)"
    advice = "Close other apps or choose a smaller model"
    if pressure.discrete_gpu:
        advice += ", or raise GPU offload layers in Settings → AI & Models"
    advice += "."
    if pressure.kind == "observed":
        title = "Model is being read from disk"
        body = (
            f"While answering, Qube read {pressure.disk_read_bytes / gib:.1f} GB from disk "
            f"in {_format_duration(pressure.elapsed_s)}. {name} keeps {where}, but only "
            f"{free_gb:.1f} GB is free, so parts of it are dropped and read again for every "
            f"word. That is why replies are slow and your computer may stall. {advice}"
        )
        rate_limit_sec = 900.0
    else:
        title = "Model may not fit in memory"
        body = (
            f"{name} keeps {where}, but only {free_gb:.1f} GB is free. Parts of it will be "
            "read from disk again for every word, which makes replies very slow and can "
            f"make your computer stall. {advice}"
        )
        rate_limit_sec = 120.0
    return NotificationEvent(
        title=title,
        body=body,
        severity=NotificationSeverity.WARNING,
        category="system",
        action_label="Open AI & Models",
        action_id="open_settings_section:ai.models",
        auto_dismiss_ms=0,
        dedupe_key=f"native_model_memory_pressure:{pressure.kind}",
        rate_limit_key=f"native_model_memory_pressure:{pressure.kind}",
        rate_limit_sec=rate_limit_sec,
        tray_bump=True,
    )


def native_gpu_offload_reduced_event(reduction: GpuOffloadReduction) -> NotificationEvent:
    """Say that a model was loaded with fewer GPU layers than Settings asks for."""
    gib = 1024**3
    name = str(reduction.model_name or "").strip() or "The model"
    if reduction.n_gpu_layers <= 0:
        title = "Model loaded on the CPU"
        result = "Qube loaded it on the CPU instead"
    else:
        title = "Model loaded partly on the GPU"
        result = (
            f"Qube put {reduction.n_gpu_layers} of its {reduction.n_layers} layers on the "
            "GPU and the rest on the CPU"
        )
    body = (
        f"{name} needs about {reduction.needed_bytes / gib:.1f} GB of graphics memory with "
        f"your GPU offload layers, but only {reduction.free_bytes / gib:.1f} GB is free. "
        f"{result}, so replies may be slower. To use the GPU more, close other apps and "
        "load the model again, or choose a smaller model."
    )
    return NotificationEvent(
        title=title,
        body=body,
        severity=NotificationSeverity.WARNING,
        category="system",
        action_label="Open AI & Models",
        action_id="open_settings_section:ai.models",
        auto_dismiss_ms=0,
        dedupe_key=f"native_gpu_offload_reduced:{name}",
        rate_limit_key=f"native_gpu_offload_reduced:{name}",
        rate_limit_sec=120.0,
        tray_bump=True,
    )


def needs_model_event() -> NotificationEvent:
    from core.app_settings import get_engine_mode
    from core.local_gguf_library import has_local_gguf_models

    dismiss_ms = 5000
    has_local = get_engine_mode() == "internal" and has_local_gguf_models()
    if has_local:
        return NotificationEvent(
            title="Model required",
            body="Pick a downloaded model from Select AI Model in the toolbar.",
            severity=NotificationSeverity.CRITICAL,
            category="system",
            action_label="Select AI Model",
            action_id="open_local_model_picker",
            auto_dismiss_ms=dismiss_ms,
            show_countdown=True,
            icon_name="fa5s.cube",
            dedupe_key="needs_model",
            tray_bump=True,
        )
    return NotificationEvent(
        title="Model required",
        body="Load a model to start chatting.",
        severity=NotificationSeverity.CRITICAL,
        category="system",
        action_label="Open Models",
        action_id="open_models",
        auto_dismiss_ms=dismiss_ms,
        show_countdown=True,
        icon_name="fa5s.cube",
        dedupe_key="needs_model",
        tray_bump=True,
    )


def ingestion_complete_event(*, file_count: int) -> NotificationEvent:
    noun = "document" if file_count == 1 else "documents"
    return NotificationEvent(
        title="Library updated",
        body=f"{file_count} {noun} added to your library.",
        severity=NotificationSeverity.SUCCESS,
        category="background",
        action_label="Open Library",
        action_id="open_library",
        auto_dismiss_ms=5000,
        coalesce_group="ingestion_complete",
        dedupe_key=f"ingestion_complete:{file_count}",
    )


def output_truncated_max_tokens_event(*, session_id: str) -> NotificationEvent:
    return NotificationEvent(
        title="Response truncated",
        body=(
            "The model reached its maximum length for this reply. "
            "The answer may be incomplete — try a shorter question or ask for a specific section."
        ),
        severity=NotificationSeverity.WARNING,
        category="turn",
        auto_dismiss_ms=10_000,
        dedupe_key=f"max_tokens:{session_id}",
        rate_limit_key="max_tokens_truncated",
        rate_limit_sec=5.0,
    )


# A turn that skips skills (``core.skills.activation._should_skip``) leaves out every skill the user asked for.
_SKILLS_SKIPPED_BECAUSE = {
    "explicit_remember": "Qube is saving something you asked it to remember",
    "web_capability_blocked": "web search is off",
    "rag_capability_blocked": "library search is off",
    "explicit_web_empty_results": "the web search found nothing",
}
_COUNT_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


def skill_dropped_event(
    *,
    session_id: str,
    skills: list[dict],
    limit: int = 3,
) -> NotificationEvent:
    """Skills the user asked for with @ that this reply left out, a line for each (U16; UD27, UD85, UD87).

    ``skills``: ``{"name", "reason", "with"}`` from ``core.skills.left_out_notice``. Warning level, as for a cut reply:
    information-level notices aren't shown while Qube's window has focus.
    """
    lines: list[str] = []
    skipped = [s for s in skills if str(s.get("reason") or "") in _SKILLS_SKIPPED_BECAUSE]
    for skill in skills:
        name = str(skill.get("name") or "")
        reason = str(skill.get("reason") or "")
        if reason == "budget":
            lines.append(f"“{name}” was left out: it doesn't fit in the space set aside for skills.")
        elif reason == "window":
            lines.append(f"“{name}” was left out: it doesn't fit with this model's context window.")
        elif reason == "limit":
            count = int(limit)
            apply = "skill applies" if count == 1 else "skills apply"
            lines.append(f"“{name}” was left out: at most {_COUNT_WORDS.get(count, str(count))} {apply} to one message.")
        elif reason == "exclusion":
            other = str(skill.get("with") or "")
            if other:
                lines.append(f"“{name}” was left out: it can't be used together with “{other}”.")
            else:
                lines.append(f"“{name}” was left out: it can't be used together with another skill you asked for.")
    deleted = sum(1 for s in skills if str(s.get("reason") or "") == "missing")
    if deleted == 1:
        lines.append("One of your skills wasn't used, because it no longer exists.")
    elif deleted:
        count = _COUNT_WORDS.get(deleted, str(deleted)).capitalize()
        lines.append(f"{count} of your skills weren't used, because they no longer exist.")
    if skipped:
        because = _SKILLS_SKIPPED_BECAUSE[str(skipped[0].get("reason"))]
        if len(skipped) == 1:
            lines.append(f"“{skipped[0].get('name') or ''}” wasn't used for this reply, because {because}.")
        else:
            lines.append(f"Skills weren't used for this reply, because {because}.")
    return NotificationEvent(
        title="Skill left out" if len(skills) == 1 else "Skills left out",
        body="\n".join(lines),
        severity=NotificationSeverity.WARNING,
        category="turn",
        auto_dismiss_ms=10_000,
        dedupe_key=f"skill_dropped:{session_id}",
        rate_limit_key="skill_dropped",
        rate_limit_sec=5.0,
    )


def document_partial_event(*, session_id: str, name: str, share: float) -> NotificationEvent:
    """The attached document didn't fit whole, so the reply is based on passages from all over it (U25)."""
    percent = min(99, max(1, round(100 * float(share))))
    return NotificationEvent(
        title="Based on part of the document",
        body=(
            f"“{' '.join(str(name).split())}” doesn't fit in this model's context window. "
            f"This reply is based on passages from all over it, about {percent}% of its text."
        ),
        severity=NotificationSeverity.WARNING,
        category="turn",
        auto_dismiss_ms=10_000,
        dedupe_key=f"document_partial:{session_id}",
        rate_limit_key="document_partial",
        rate_limit_sec=5.0,
    )


def format_retry_in_progress_event(
    *,
    session_id: str,
    issues: list[str] | None = None,
) -> NotificationEvent:
    issue_set = {str(i) for i in (issues or [])}
    if "degeneration" in issue_set:
        detail = (
            "Output quality checks flagged possible repetition or formatting issues."
        )
    elif "template_leakage" in issue_set:
        detail = "Template artifacts were detected in the raw output."
    elif "role_confusion" in issue_set:
        detail = "The reply looked like a dialog leak rather than a single answer."
    elif "meta_preamble" in issue_set:
        detail = "The reply looked like internal planning text rather than a final answer."
    else:
        detail = "Output quality checks flagged a formatting issue."
    return NotificationEvent(
        title="Improving response",
        body=(
            f"Qube is re-generating this answer for better formatting. {detail} "
            "This may take a minute."
        ),
        severity=NotificationSeverity.WARNING,
        category="turn",
        auto_dismiss_ms=12_000,
        dedupe_key=f"format_retry:{session_id}",
        rate_limit_key="format_retry_in_progress",
        rate_limit_sec=5.0,
    )


def enrichment_complete_event(*, session_id: str, facts_stored: int) -> NotificationEvent:
    if facts_stored <= 0:
        return NotificationEvent(
            title="Memory",
            body="Memory extraction finished with no new facts.",
            severity=NotificationSeverity.INFO,
            category="memory",
            auto_dismiss_ms=4000,
            dedupe_key=f"enrichment:{session_id}:0",
        )
    noun = "memory" if facts_stored == 1 else "memories"
    return NotificationEvent(
        title="Memories saved",
        body=f"Saved {facts_stored} {noun} from your chat.",
        severity=NotificationSeverity.SUCCESS,
        category="memory",
        action_label="View Memories",
        action_id="open_memories",
        auto_dismiss_ms=8000,
        dedupe_key=f"enrichment:{session_id}:{facts_stored}",
        coalesce_group="enrichment_complete",
    )


def auto_backup_complete_event(*, destination: Path | str) -> NotificationEvent:
    path = Path(destination)
    return NotificationEvent(
        title="Local backup saved",
        body=f"Automatic backup saved to {path.name}.",
        severity=NotificationSeverity.SUCCESS,
        category="background",
        auto_dismiss_ms=8000,
        dedupe_key="auto_backup_complete",
        rate_limit_key="auto_backup_complete",
        rate_limit_sec=300.0,
    )


def auto_backup_failed_event(*, error: str = "") -> NotificationEvent:
    detail = (error or "").strip() or "Automatic backup could not be completed."
    return NotificationEvent(
        title="Automatic backup failed",
        body=detail,
        severity=NotificationSeverity.WARNING,
        category="background",
        auto_dismiss_ms=12_000,
        dedupe_key="auto_backup_failed",
        rate_limit_key="auto_backup_failed",
        rate_limit_sec=300.0,
        tray_bump=True,
    )


def deep_research_complete_event(
    *,
    session_id: str,
    query: str,
    source_count: int,
    synthesis_applied: bool = False,
    synthesis_status: str = "",
) -> NotificationEvent:
    from core.helper_progress_wait import NO_FINDINGS_STATUSES, STATUS_CUT_OFF

    preview = (query or "").strip()
    if len(preview) > 72:
        preview = preview[:69] + "…"
    detail = f"{source_count} source(s)"
    if synthesis_status == STATUS_CUT_OFF:
        detail = f"findings cut off · {detail}"
    elif synthesis_applied:
        detail = f"synthesized report · {detail}"
    elif synthesis_status in NO_FINDINGS_STATUSES:
        detail = f"sources only, no findings · {detail}"
    body = f"{preview} — {detail}" if preview else detail
    return NotificationEvent(
        title="Deep research complete",
        body=body,
        severity=NotificationSeverity.SUCCESS,
        category="system",
        auto_dismiss_ms=8000,
        dedupe_key=f"deep_research:{session_id}:{preview}",
        coalesce_group="deep_research_complete",
    )


def provider_limit_notification_event(event: object) -> NotificationEvent:
    """Informational notice when an anonymous provider quota is exhausted."""
    from core.knowledge.provider_credentials import get_provider_credential_spec

    provider_id = getattr(event, "provider_id", "")
    spec = get_provider_credential_spec(str(provider_id))
    label = spec.label if spec is not None else str(provider_id or "Provider")
    body = (
        f"You've reached the anonymous limit for {label} today. "
        "Add a free API key in Settings → Live sources for a higher daily budget, "
        "or try again after midnight UTC."
    )
    return NotificationEvent(
        title=f"{label} quota reached",
        body=body,
        severity=NotificationSeverity.INFO,
        category="system",
        action_label="Open Settings",
        action_id=f"open_settings_knowledge_credentials:{provider_id}",
        auto_dismiss_ms=12000,
        dedupe_key=f"provider_limit:{provider_id}",
        rate_limit_key=f"provider_limit:{provider_id}",
        rate_limit_sec=86400.0,
    )


ACTION_DDG_VERIFY_CHALLENGE = "ddg_verify_challenge"
ACTION_DDG_RESUME_SEARCH = "ddg_resume_search"


def ddg_backoff_event(*, remaining_seconds: int = 0, reason: str = "bot_challenge") -> NotificationEvent:
    """Warn when DuckDuckGo is paused after a bot challenge or (S12) an HTTP 429."""
    from core.knowledge.discovery.backoff import ddg_bot_backoff_seconds

    if reason == "rate_limited":
        minutes = max(1, (int(remaining_seconds or 0) + 59) // 60)
        return NotificationEvent(
            title="DuckDuckGo search paused",
            body=(
                f"DuckDuckGo rate-limited Qube's searches (HTTP 429), so DDG searches "
                f"are paused for about {minutes} minutes. Brave or Wikipedia fallbacks "
                "are used meanwhile."
            ),
            severity=NotificationSeverity.WARNING,
            category="tool",
            auto_dismiss_ms=20000,
            dedupe_key="ddg_backoff",
            rate_limit_key="ddg_backoff",
            rate_limit_sec=300.0,
            tray_bump=True,
        )
    total_seconds = ddg_bot_backoff_seconds()
    minutes = max(1, (total_seconds + 59) // 60)
    pause = f"for {minutes} minutes"
    if remaining_seconds > 0:
        remaining_minutes = max(1, (remaining_seconds + 59) // 60)
        pause = f"for about {remaining_minutes} more minutes (~{minutes} min total)"
    body = (
        f"DuckDuckGo asked to verify you're human, so DDG searches are paused {pause}. "
        "Brave or Wikipedia fallbacks are used meanwhile. To skip the wait, complete "
        "the check in your browser, then resume the search in Qube."
    )
    return NotificationEvent(
        title="DuckDuckGo search paused",
        body=body,
        severity=NotificationSeverity.WARNING,
        category="tool",
        action_label="Verify in browser",
        action_id=ACTION_DDG_VERIFY_CHALLENGE,
        auto_dismiss_ms=20000,
        dedupe_key="ddg_backoff",
        rate_limit_key="ddg_backoff",
        rate_limit_sec=300.0,
        tray_bump=True,
    )


def ddg_resume_ready_event(*, has_blocked_turn: bool) -> NotificationEvent:
    """Shown after the challenge opens in the browser; resumes once the user is done."""
    if has_blocked_turn:
        body = (
            "Complete the DuckDuckGo check in your browser (it may also just show "
            "results). When you're done, resume to re-ask your last question with "
            "live web results."
        )
        action_label = "Resume search"
    else:
        body = (
            "Complete the DuckDuckGo check in your browser (it may also just show "
            "results). When you're done, re-enable DuckDuckGo for your next searches."
        )
        action_label = "Re-enable DuckDuckGo"
    return NotificationEvent(
        title="Finish the check, then resume",
        body=body,
        severity=NotificationSeverity.INFO,
        category="tool",
        action_label=action_label,
        action_id=ACTION_DDG_RESUME_SEARCH,
        auto_dismiss_ms=0,
        dedupe_key="ddg_resume_ready",
    )


def ddg_search_resumed_event(*, rerun_started: bool) -> NotificationEvent:
    body = (
        "DuckDuckGo is re-enabled. Re-asking your last question with live web results."
        if rerun_started
        else "DuckDuckGo is re-enabled for your next web searches."
    )
    return NotificationEvent(
        title="Web search resumed",
        body=body,
        severity=NotificationSeverity.SUCCESS,
        category="tool",
        auto_dismiss_ms=6000,
        dedupe_key="ddg_search_resumed",
    )


def ddg_resume_busy_event() -> NotificationEvent:
    return NotificationEvent(
        title="Qube is still replying",
        body="Wait for the current reply to finish, then click Resume search again.",
        severity=NotificationSeverity.INFO,
        category="tool",
        action_label="Resume search",
        action_id=ACTION_DDG_RESUME_SEARCH,
        auto_dismiss_ms=0,
        dedupe_key="ddg_resume_ready",
    )


def discovery_tier_b_suggestion_event() -> NotificationEvent:
    """Suggest optional API fallback after repeated DDG challenges (private tier)."""
    return NotificationEvent(
        title="Repeated search blocks detected",
        body=(
            "DuckDuckGo has challenged several searches in the last 24 hours. "
            "Consider enabling “Private + API fallback” in Settings → Knowledge → "
            "Web search discovery and adding a free Brave Search API key for "
            "better reliability — DDG stays primary when it works."
        ),
        severity=NotificationSeverity.INFO,
        category="tool",
        action_label="Discovery settings",
        action_id="open_settings_knowledge_web_discovery",
        auto_dismiss_ms=20000,
        dedupe_key="discovery_tier_b_suggestion",
        rate_limit_key="discovery_tier_b_suggestion",
        rate_limit_sec=86400.0,
        tray_bump=True,
    )
