"""The Model row under Connection: which model the external server answers with (external inference plan, C2b)."""
from __future__ import annotations

import logging
import threading

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QShowEvent
from PyQt6.QtWidgets import QApplication, QHBoxLayout, QMenu, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from core import policy
from core.app_settings import get_engine_mode
from core.inference.capabilities import defaults_for, follows_model_defaults
from core.inference.connection_check import last_check
from core.inference.connections import ConnectionStore, InferenceConnection, model_name
from core.inference.discovery import NO_LIST, ListedModel, Loaded, list_models, only_choice, what_is_loaded, with_type
from core.inference.errors import Failure, RequestFailed
from core.inference.locality import Locality, classify, host_of
from core.inference.report import connection_report
from ui.components.instructions_editor import NoticeLabel
from ui.components.prestige_dialog import PrestigeDialog
from core.theme.widget_styles import SETTINGS_NOTICE
from ui.views.settings.settings_theme import resolve_settings_theme
from ui.components.selector_button import SelectorButton
from ui.views.settings.widgets import SETTINGS_SELECTOR_MAX_WIDTH_PROP, fit_settings_selector_width

logger = logging.getLogger("Qube.UI.Settings")

LOADED_MODEL = "Loaded model"
NO_SERVER = "No server"
CHOOSE_MODEL = "Choose a model…"
TYPE_A_NAME = "Type a name…"
TYPE_A_NAME_ID = "__type_a_name__"
COPY_REPORT = "Copy report"
REPORT_TIP = "For somebody who helps you. It names the server and the model, and holds no key and nothing from your chats."
_MAX_WIDTH = 420
_STATUS_TIMEOUTS = (1.0, 3.0)
_PLACES = {Locality.THIS_COMPUTER: "on this computer", Locality.PRIVATE: "on your private network", Locality.INTERNET: "on the internet"}


def active_connection() -> InferenceConnection:
    store = ConnectionStore()
    return store.typed(store.active())


def _labels(models: list[str]) -> dict[str, str]:
    """How each model is shown: by its name, or whole where two would look the same."""
    names = [model_name(m) for m in models]
    return {m: name if names.count(name) == 1 else m for m, name in zip(models, names)}


def model_text(connection: InferenceConnection) -> str:
    """The chosen model, or what happens without one."""
    if connection.is_none:
        return NO_SERVER
    return model_name(connection.model) or (CHOOSE_MODEL if defaults_for(connection.server_type).model_required else LOADED_MODEL)


def model_tooltip(connection: InferenceConnection) -> str:
    if connection.is_none:
        return ""
    if connection.model_given:
        return f"{connection.model}. {given_model_text()}"
    return connection.model or ("The model that answers." if defaults_for(connection.server_type).model_required
                                else "The server answers with the model it has loaded.")


def given_model_text() -> str:
    return f"{policy.organisation(first=True)} chose this model."


def model_entries(connection: InferenceConnection, models: list[ListedModel] | None) -> list[tuple[str, str]]:
    """The entries of a menu: a label, and the model's name."""
    if connection.is_none:
        return []
    if connection.model_given:
        return [(model_name(connection.model), connection.model)]
    names = [m.id for m in models or [] if m.is_chat]
    if connection.model and connection.model not in names:
        names.insert(0, connection.model)
    entries = [] if defaults_for(connection.server_type).model_required else [(LOADED_MODEL, "")]
    return entries + [(label, name) for name, label in _labels(names).items()] + [(TYPE_A_NAME, TYPE_A_NAME_ID)]


def ask_for_a_name(window: QWidget, connection: InferenceConnection) -> str:
    """The model's name that the user types, or nothing."""
    dialog = PrestigeDialog(
        window, "Model name", f"Enter the name as {connection.label} knows it:", getattr(window, "_is_dark_theme", True),
        is_input=True, default_text=connection.model, confirm_text="Save",
    )
    return (dialog.result_text or "").strip() if dialog.exec() else ""


def describe(connection: InferenceConnection, loaded: Loaded | None = None) -> str:
    """The status line of a server that has just answered. It may ask the server: never on the UI thread."""
    loaded = loaded or what_is_loaded(connection, timeouts=_STATUS_TIMEOUTS)
    model = model_name(connection.model or loaded.model)
    facts = ConnectionStore().capabilities(connection, model)
    window = min((w for w in (loaded.window or facts.get("context_tokens"), connection.context_tokens) if w), default=None)
    place = connection.place_given or _PLACES.get(classify(host_of(connection.base_url)))
    parts = ["Connected", place, f"answers with {model}" if model and not connection.model else "",
             f"context window: {window:,} tokens" if window else "", "can think before it answers" if facts.get("thinks_when_asked") else "thinks before it answers" if facts.get("thinks") else ""]
    return " · ".join(part for part in parts if part)


class SamplingNotice(NoticeLabel):
    """Shown while the chosen server uses the model's own sampling, and Temperature and its like do nothing (CD20)."""

    def __init__(self) -> None:
        super().__init__()
        self.setWordWrap(True)
        self.setProperty("class", "SettingsHint")
        self.hide()  # until it has its place on the page, or it would be a window of its own

    def sync(self) -> None:
        connection = active_connection()
        shown = get_engine_mode() == "external" and follows_model_defaults(connection)
        self.setText(
            f"{connection.label} uses the model's own settings for how it writes. Temperature and the advanced sampling "
            "settings below don't apply to it." if shown else ""
        )
        self.setVisible(shown)


class ExternalModelRow(QWidget):
    """The server is asked from a thread of its own, whenever the row comes into view and on Refresh."""

    updated = pyqtSignal()  # another engine, server or model
    _answered = pyqtSignal(int, object)  # the question's number; its models, or why the server can't be asked
    _told = pyqtSignal(int, str, int)  # the question's number; the status line; the server's context window, or 0

    def __init__(self, host, *, is_dark: bool) -> None:
        super().__init__()
        self._host = host
        self._connection = active_connection()
        self._models: list[ListedModel] | None = None  # None: not known
        self._failed: Failure | None = None
        self._question = 0
        self._status, self._window = "", 0

        self.selector = SelectorButton(LOADED_MODEL, is_dark=is_dark)
        self.selector.setProperty(SETTINGS_SELECTOR_MAX_WIDTH_PROP, _MAX_WIDTH)
        self.selector.setMenu(QMenu(self.selector))
        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.setToolTip("Ask the server for its models again.")
        self.refresh_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.refresh_btn.clicked.connect(lambda _checked=False: self.refresh())
        self.report_btn = QPushButton(COPY_REPORT)
        self.report_btn.setToolTip(REPORT_TIP)
        self.report_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.report_btn.clicked.connect(self._copy_report)
        self._copied = QTimer(self)
        self._copied.setSingleShot(True)
        self._copied.setInterval(2000)
        self._copied.timeout.connect(self._no_longer_copied)  # no lambda: Python may free one before the timer goes, and Qube crashes
        self.notice = NoticeLabel()
        self.notice.setWordWrap(True)
        self.notice.setMinimumWidth(1)  # a long name in it doesn't widen the page
        self.notice.setTextFormat(Qt.TextFormat.PlainText)  # it can hold a name the server sent

        self.status = NoticeLabel()
        self.status.setWordWrap(True)
        self.status.setMinimumWidth(1)
        self.status.setTextFormat(Qt.TextFormat.PlainText)

        controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setSpacing(8)
        controls.addWidget(self.selector, 1)  # up to its own largest width
        controls.addWidget(self.refresh_btn)
        controls.addStretch(0)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addLayout(controls)
        layout.addWidget(self.notice)
        layout.addWidget(self.status)
        layout.addWidget(self.report_btn, alignment=Qt.AlignmentFlag.AlignLeft)
        self._answered.connect(self._on_answered)
        self._told.connect(self._on_told)
        self.apply_theme(resolve_settings_theme(is_dark=is_dark))
        self._update()

    def apply_theme(self, theme) -> None:
        self.notice.setStyleSheet(f"color: {theme.warning}; font-size: 13px; font-weight: normal; background: transparent; border: none;")
        self.status.setStyleSheet(theme.style(SETTINGS_NOTICE))

    def build_menu(self) -> None:
        self._host._build_prestige_menu(self.selector, self._entries, self._on_picked)

    def sync(self) -> None:
        """Follow the settings: the engine, the server and its model may have changed."""
        connection = active_connection()
        if (connection.id, connection.base_url) != (self._connection.id, self._connection.base_url):
            self._forget()
        self._connection = connection
        self._update()
        if self.isVisible():
            self.refresh()

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802 (Qt)
        super().showEvent(event)
        self.sync()

    def refresh(self) -> None:
        if get_engine_mode() != "external" or self._connection.is_none:
            return
        self._question += 1
        self.refresh_btn.setEnabled(False)
        threading.Thread(target=self._ask, args=(self._question, self._connection), name="external-models", daemon=True).start()

    def _ask(self, question: int, connection: InferenceConnection) -> None:
        answer: list[ListedModel] | Failure
        try:
            connection = with_type(connection, ConnectionStore())
            answer = list_models(connection)
        except RequestFailed as e:
            logger.info("[Settings] %s doesn't list its models: %s", connection.label, e.failure.kind)
            answer = e.failure
        try:
            self._answered.emit(question, answer)
            if not isinstance(answer, Failure) or answer.status in NO_LIST:
                loaded = what_is_loaded(connection, timeouts=_STATUS_TIMEOUTS)
                self._told.emit(question, describe(connection, loaded), loaded.window or 0)
        except RuntimeError:
            pass  # Qube closed in the meantime

    def _on_told(self, question: int, status: str, window: int = 0) -> None:
        if question == self._question and get_engine_mode() == "external":
            self._status, self._window = status, window
            self._update()

    def _on_answered(self, question: int, answer: list[ListedModel] | Failure) -> None:
        if question != self._question or get_engine_mode() != "external":
            return  # another server, engine or a newer question since
        self._failed = answer if isinstance(answer, Failure) else None
        self._models = models = None if self._failed else answer
        self._status, self._window = "", 0
        self._connection = ConnectionStore().typed(self._connection)
        choice = only_choice(self._connection, models or [])
        if choice:
            self._save(choice)
        self._update()

    def _copy_report(self) -> None:
        connection = active_connection()
        report = connection_report(connection, check=last_check(connection), window=self._window or None, failure=self._failed)
        QApplication.clipboard().setText(report)
        self.report_btn.setText("Copied")
        self._copied.start()

    def _no_longer_copied(self) -> None:
        self.report_btn.setText(COPY_REPORT)

    def _forget(self) -> None:
        self._question += 1
        self._models, self._failed, self._status, self._window = None, None, "", 0

    def _entries(self) -> list[tuple[str, str]]:
        return model_entries(self._connection, self._models)

    def _on_picked(self, model: str) -> None:
        if model == TYPE_A_NAME_ID:
            QTimer.singleShot(0, self._type_a_name)  # once the menu is closed
            return
        self._save(model)
        self._update()

    def _type_a_name(self) -> None:
        name = ask_for_a_name(self.window(), self._connection)
        if name:
            self._save(name)
            self._update()

    def _save(self, model: str) -> None:
        self._connection = ConnectionStore().typed(ConnectionStore().set_model(self._connection.id, model))
        if self._host.llm_worker:
            self._host.llm_worker.reload_connection()

    def _update(self) -> None:
        external = get_engine_mode() == "external"
        required = defaults_for(self._connection.server_type).model_required
        text = model_text(self._connection)
        self.selector.setText(text)
        fit_settings_selector_width(self.selector, text)
        self.selector.setToolTip(model_tooltip(self._connection))
        self.selector.setEnabled(external and not self._connection.model_given and not self._connection.is_none)
        self.refresh_btn.setEnabled(external)
        self.refresh_btn.setVisible(external and not self._connection.is_none)
        self.report_btn.setVisible(external)
        self.selector.apply_theme(getattr(self.window(), "_is_dark_theme", self.selector._is_dark))
        notice = self._notice(required) if external else ""
        self.notice.setText(notice)
        self.notice.setVisible(bool(notice))
        self.status.setText(self._status if external else "")
        self.status.setVisible(bool(self.status.text()))
        self.updated.emit()

    def _notice(self, required: bool) -> str:
        server, saved = self._connection.label, self._connection.model
        if self._connection.is_none:
            return ConnectionStore().why_none()
        if self._failed and self._failed.status in NO_LIST:
            return "" if saved else f"{server} has no list of its models. Choose “{TYPE_A_NAME}” in the menu."
        if self._failed and self._failed.kind in ("Unreachable", "Timeout"):
            return f"{server} didn't answer. Check that its server is running, then click Refresh."
        if self._failed:
            return self._failed.message
        if self._models is None:
            return ""
        if saved:
            return "" if any(m.id == saved for m in self._models) else f"{server} doesn't list “{model_name(saved)}”."
        if not any(m.is_chat for m in self._models):
            if self._connection.server_type in ("lmstudio", "ollama"):
                return f"{server} has no chat model yet. Download one in {server}, then click Refresh."
            return f"{server} names no chat model. Choose “{TYPE_A_NAME}” in the menu."
        return f"{server} needs to know which model to use." if required else ""
