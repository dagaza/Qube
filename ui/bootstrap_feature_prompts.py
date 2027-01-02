"""Confirm-and-download prompts when a feature needs a missing bootstrap model."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from PyQt6.QtCore import QObject, QThread, pyqtSignal
from PyQt6.QtWidgets import QWidget

from core.bootstrap_download import model_is_present
from core.bootstrap_manifest import BOOTSTRAP_MODELS, BootstrapModelId, format_byte_size
from core.bootstrap_selection import apply_downloaded_bootstrap_model
from core.notification_types import NotificationEvent, NotificationSeverity
from core.policy import restrictions
from ui.components.prestige_dialog import PrestigeDialog
from workers.bootstrap_model_download_worker import BootstrapModelDownloadWorker

logger = logging.getLogger("Qube.UI.BootstrapFeaturePrompts")

MAIN_LLM_REQUIRED_TITLE = "Model required"
_MAIN_LLM_ON_THIS_COMPUTER = (
    "Chat needs a model.\n\n"
    "Open Model Manager to download one that fits your hardware, "
    "then select it from the toolbar."
)
MAIN_LLM_REQUIRED_BODY = (
    f"{_MAIN_LLM_ON_THIS_COMPUTER} If your models run on a server, such as LM Studio "
    "or Ollama, choose External Server in Settings → AI & Models."
)


def _open_model_manager_from_parent(parent: QWidget) -> None:
    window = parent.window()
    if window is None:
        return
    if hasattr(window, "_open_model_manager_page"):
        window._open_model_manager_page()
    elif hasattr(window, "_on_notification_action"):
        window._on_notification_action("open_models")

def format_bootstrap_model_confirm_body(
    model_id: BootstrapModelId,
    *,
    feature_label: str,
) -> str:
    spec = BOOTSTRAP_MODELS[model_id]
    size = format_byte_size(spec.size_bytes)
    return (
        f"{feature_label} needs {spec.label} (~{size} download).\n\n"
        f"Source: {spec.source_display}\n\n"
        "Download now and enable this feature?"
    )


_going: dict[str, "_Work"] = {}  # what is being prepared, by what it is


class _Work(QObject):
    """A download with its own thread. It goes on when the user hides its window."""

    progressed = pyqtSignal(str)
    ended = pyqtSignal()

    def __init__(self, key: str, label: str, window: Any, worker: QThread, finish: Callable[..., str]) -> None:
        super().__init__()
        self.error = ""
        self.hidden = False
        self._key, self._label, self._window, self._worker, self._finish = key, label, window, worker, finish
        # Slots of an object that lives on the UI thread, so that they run there, and all of them before ``ended``.
        worker.finished_ok.connect(self._on_ok)
        worker.failed.connect(self._on_failed)
        if hasattr(worker, "progress"):
            worker.progress.connect(self._on_progress)
        worker.finished.connect(self._on_finished)
        _going[key] = self
        worker.start()

    @property
    def running(self) -> bool:
        return _going.get(self._key) is self

    def _on_ok(self, *args: Any) -> None:
        try:
            self.error = self._finish(*args)
        except Exception as e:
            logger.exception("%s was downloaded but can't be used", self._label)
            self.error = str(e) or type(e).__name__

    def _on_failed(self, message: str) -> None:
        self.error = message or "The download failed."

    def _on_progress(self, _step: str, filename: str, percent: int, _source: str) -> None:
        self.progressed.emit(f"{filename}: {max(0, min(100, percent))} %")

    def _on_finished(self) -> None:
        _going.pop(self._key, None)
        self.ended.emit()
        if self.hidden and hasattr(self._window, "emit_notification"):
            self._window.emit_notification(NotificationEvent(
                title="Download failed" if self.error else "Download complete",
                body=f"{self._label}: {self.error}" if self.error else f"{self._label} is ready. You can switch on what needs it now.",
                severity=NotificationSeverity.WARNING if self.error else NotificationSeverity.SUCCESS,
            ))


def _wait_for(work: _Work, parent: QWidget, title: str, text: str, *, failed_title: str, is_dark: bool) -> bool:
    """Show the download's window until it ends. True when all went well; False also when the user hides the window."""
    work.hidden = False
    window = PrestigeDialog(parent, title, text, is_dark=is_dark, show_cancel=False, confirm_text="Hide", dialog_width=460)
    work.progressed.connect(lambda now: window.message_label.setText(f"{text}\n\n{now}"))
    work.ended.connect(window.accept)
    window.exec()
    if work.running:
        work.hidden = True
        return False
    if work.error:
        PrestigeDialog(parent, failed_title, work.error, is_dark=is_dark, show_cancel=False).exec()
        return False
    return True


def ensure_bootstrap_model_downloaded(
    parent: QWidget,
    model_id: BootstrapModelId,
    *,
    feature_label: str,
    is_dark: bool | None = None,
) -> bool:
    """Return True when the model is on disk (after optional download)."""
    if model_is_present(model_id):
        return True

    if is_dark is None:
        is_dark = getattr(parent.window(), "_is_dark_theme", True)

    label = BOOTSTRAP_MODELS[model_id].label
    work = _going.get(model_id.value)
    if work is None:
        confirm = PrestigeDialog(
            parent,
            f"Download {label}?",
            format_bootstrap_model_confirm_body(model_id, feature_label=feature_label),
            is_dark=is_dark,
            dialog_width=460,
            confirm_text="Download",
        )
        if not confirm.exec():
            return False

        def _use(used_mock: bool) -> str:
            if used_mock:
                return (
                    "Mock download finished but no files were written. "
                    "Unset QUBE_BOOTSTRAP_MOCK_DOWNLOAD or use QUBE_BOOTSTRAP_REAL_DOWNLOAD=1."
                )
            apply_downloaded_bootstrap_model(model_id)
            _reload_runtime_for_model(parent, model_id)
            return "" if model_is_present(model_id) else "The files aren't complete. Please try again."

        work = _Work(model_id.value, label, parent.window(), BootstrapModelDownloadWorker(model_id), _use)
    return _wait_for(
        work,
        parent,
        f"Downloading {label}",
        "This can take a while. You can hide this window: Qube goes on and tells you when it's done.",
        failed_title="Download failed",
        is_dark=is_dark,
    )


def _reload_runtime_for_model(parent: QWidget, model_id: BootstrapModelId) -> None:
    window = parent.window()
    workers = getattr(window, "workers", None) or {}
    settings_view = getattr(window, "_settings_view", None)

    if model_id == BootstrapModelId.WHISPER_SMALL:
        stt = workers.get("stt")
        if stt is not None and hasattr(stt, "reload_from_settings"):
            try:
                stt.reload_from_settings()
            except Exception:
                logger.debug("STT reload after download failed", exc_info=True)
        if settings_view is not None and hasattr(settings_view, "_reload_stt_from_settings"):
            settings_view._reload_stt_from_settings()
        return

    if model_id == BootstrapModelId.KOKORO_TTS:
        if settings_view is not None and hasattr(settings_view, "_reload_tts_from_settings"):
            settings_view._reload_tts_from_settings()
        tts = workers.get("tts")
        if tts is not None:
            try:
                from core.tts_models import resolve_boot_tts_path

                tts.load_voice(resolve_boot_tts_path())
            except Exception:
                logger.debug("TTS reload after download failed", exc_info=True)
        return

    if model_id in {BootstrapModelId.SIDECAR_QWEN17, BootstrapModelId.SIDECAR_QWEN05}:
        sidecar_worker = workers.get("sidecar_worker")
        if sidecar_worker is not None and hasattr(sidecar_worker, "reload_from_settings"):
            try:
                sidecar_worker.reload_from_settings()
            except Exception:
                logger.debug("Sidecar reload after download failed", exc_info=True)
        if settings_view is not None and hasattr(settings_view, "_reload_sidecar_from_settings"):
            settings_view._reload_sidecar_from_settings()
        return

    if model_id in {
        BootstrapModelId.LLM_QWEN35_9B,
        BootstrapModelId.LLM_GEMMA4_E4B,
        BootstrapModelId.LLM_NEMOTRON_NANO,
    }:
        llm = workers.get("llm")
        if llm is not None and hasattr(llm, "refresh_native_model_from_settings"):
            try:
                llm.refresh_native_model_from_settings()
            except Exception:
                logger.debug("Native LLM reload after download failed", exc_info=True)
        if settings_view is not None and hasattr(settings_view, "_sync_active_native_label"):
            settings_view._sync_active_native_label()


def ensure_search_models_for_feature(
    parent: QWidget,
    *,
    feature_label: str,
    is_dark: bool | None = None,
) -> bool:
    from core.embedding_models import embedding_model_available, probe_embedding_preset_available

    if embedding_model_available():
        return True

    if is_dark is None:
        is_dark = getattr(parent.window(), "_is_dark_theme", True)

    work = _going.get("search")
    if work is None:
        confirm = PrestigeDialog(
            parent,
            "Prepare search models?",
            (
                f"{feature_label} needs the active Fast/Balanced/Power search preset.\n\n"
                "Download and load it now? (Requires internet on first use.)"
            ),
            is_dark=is_dark,
            dialog_width=420,
            confirm_text="Download",
        )
        if not confirm.exec():
            return False

        from ui.views.settings.handlers.bootstrap_downloads import EmbeddingWarmupWorker

        def _use() -> str:
            window = parent.window()
            workers = getattr(window, "workers", None) or {}
            settings_view = getattr(window, "_settings_view", None)
            if settings_view is not None and hasattr(settings_view, "_reload_embedder_from_settings"):
                settings_view._reload_embedder_from_settings()
                if hasattr(settings_view, "embedding_model_changed"):
                    settings_view.embedding_model_changed.emit()
            llm = workers.get("llm")
            if llm is not None:
                try:
                    from rag.embedder import EmbeddingModel

                    embedder = EmbeddingModel()
                    llm.embedder = embedder
                    workers["embedder"] = embedder
                    from workers.intent_router import EmbeddingCache

                    llm.embedding_cache = EmbeddingCache(embedder)
                except Exception:
                    logger.debug("Embedder reload after search warmup failed", exc_info=True)
            return "" if probe_embedding_preset_available() else "Could not prepare search models."

        work = _Work("search", "The search models", parent.window(), EmbeddingWarmupWorker(), _use)
    return _wait_for(
        work,
        parent,
        "Preparing search models",
        "Downloading and loading the active search preset. You can hide this window: Qube goes on and tells you when it's done.",
        failed_title="Search models not ready",
        is_dark=is_dark,
    )


def show_connections_after_first_start(window, first_start: bool) -> None:
    """Who chose their own server at the first start goes on with its connection (CD69). An organisation's may need nothing more."""
    from core.app_settings import get_engine_mode

    if first_start and get_engine_mode() == "external" and not organisations_server_is_ready():
        window._open_settings_section("ai.models", anchor="engine")


def organisations_server_is_ready() -> bool:
    """Whether chats go to the server of the organisation's choice, and it needs neither a key nor a model from the user."""
    from core import policy
    from core.inference import secrets
    from core.inference.capabilities import defaults_for
    from core.inference.connections import ConnectionStore

    given, active = policy.default(), ConnectionStore().active()
    if given is None or active.id != given.connection.id:
        return False
    wants_key = active.auth.type in ("bearer", "header") and not active.auth.env_var and not secrets.where(active.id)
    wants_model = not active.model and (active.server_type == "auto" or defaults_for(active.server_type).model_required)
    return not wants_key and not wants_model


def main_llm_model_available() -> bool:
    import os

    from core.app_settings import get_engine_mode, get_internal_model_path, resolve_internal_model_path

    if get_engine_mode() != "internal":
        return True
    path = resolve_internal_model_path(get_internal_model_path() or "")
    return bool(path and os.path.isfile(path))


def ensure_main_llm_for_chat(parent: QWidget, *, is_dark: bool | None = None) -> bool:
    """Return True when a conversational model is ready; otherwise prompt for Model Manager."""
    if main_llm_model_available():
        return True

    if is_dark is None:
        is_dark = getattr(parent.window(), "_is_dark_theme", True)

    confirm = PrestigeDialog(
        parent,
        MAIN_LLM_REQUIRED_TITLE,
        _MAIN_LLM_ON_THIS_COMPUTER if restrictions.engine() == "internal" else MAIN_LLM_REQUIRED_BODY,
        is_dark=is_dark,
        dialog_width=460,
        confirm_text="Open Model Manager",
    )
    if confirm.exec():
        _open_model_manager_from_parent(parent)
    return False
