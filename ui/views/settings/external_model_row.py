"""The Model row under External Provider: which model the external server answers with (external inference plan, C2b)."""
from __future__ import annotations

import logging
import threading

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QShowEvent
from PyQt6.QtWidgets import QHBoxLayout, QMenu, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from core.app_settings import get_engine_mode
from core.inference.capabilities import defaults_for, follows_model_defaults
from core.inference.connections import ConnectionStore, InferenceConnection, model_name
from core.inference.discovery import ListedModel, list_models, only_choice, with_type
from core.inference.errors import RequestFailed
from ui.components.instructions_editor import NoticeLabel
from ui.components.prestige_dialog import PrestigeDialog
from ui.components.selector_button import SelectorButton
from ui.views.settings.widgets import SETTINGS_SELECTOR_MAX_WIDTH_PROP, fit_settings_selector_width

logger = logging.getLogger("Qube.UI.Settings")

LOADED_MODEL = "Loaded model"
CHOOSE_MODEL = "Choose a model…"
TYPE_A_NAME = "Type a name…"
_TYPE_A_NAME = "__type_a_name__"
_MAX_WIDTH = 420


def _active() -> InferenceConnection:
    store = ConnectionStore()
    return store.typed(store.active())


def _labels(models: list[str]) -> dict[str, str]:
    """How each model is shown: by its name, or whole where two would look the same."""
    names = [model_name(m) for m in models]
    return {m: name if names.count(name) == 1 else m for m, name in zip(models, names)}


class SamplingNotice(NoticeLabel):
    """Shown while the chosen server uses the model's own sampling, and Temperature and its like do nothing (CD20)."""

    def __init__(self) -> None:
        super().__init__()
        self.setWordWrap(True)
        self.setProperty("class", "SettingsHint")
        self.hide()  # until it has its place on the page, or it would be a window of its own

    def sync(self) -> None:
        connection = _active()
        shown = get_engine_mode() == "external" and follows_model_defaults(connection)
        self.setText(
            f"{connection.label} uses the model's own settings for how it writes. Temperature and the advanced sampling "
            "settings below don't apply to it." if shown else ""
        )
        self.setVisible(shown)


class ExternalModelRow(QWidget):
    """The server is asked from a thread of its own, whenever the row comes into view and on Refresh."""

    updated = pyqtSignal()  # another engine, server or model
    _answered = pyqtSignal(int, object)  # the question's number; its models, or None when the server can't be asked

    def __init__(self, host, *, is_dark: bool) -> None:
        super().__init__()
        self._host = host
        self._connection = _active()
        self._models: list[ListedModel] | None = None  # None: not known
        self._failed = False
        self._question = 0

        self.selector = SelectorButton(LOADED_MODEL, is_dark=is_dark)
        self.selector.setProperty(SETTINGS_SELECTOR_MAX_WIDTH_PROP, _MAX_WIDTH)
        self.selector.setMenu(QMenu(self.selector))
        self.refresh_btn = QPushButton("Refresh")
        self.refresh_btn.setToolTip("Ask the server for its models again.")
        self.refresh_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.refresh_btn.clicked.connect(lambda _checked=False: self.refresh())
        self.notice = NoticeLabel()
        self.notice.setWordWrap(True)
        self.notice.setMinimumWidth(1)  # a long name in it doesn't widen the page
        self.notice.setProperty("class", "SettingsHint")
        self.notice.setTextFormat(Qt.TextFormat.PlainText)  # it can hold a name the server sent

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
        self._answered.connect(self._on_answered)
        self._update()

    def build_menu(self) -> None:
        self._host._build_prestige_menu(self.selector, self._entries, self._on_picked)

    def sync(self) -> None:
        """Follow the settings: the engine, the server and its model may have changed."""
        connection = _active()
        if connection.id != self._connection.id:
            self._forget()
        self._connection = connection
        self._update()
        if self.isVisible():
            self.refresh()

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802 (Qt)
        super().showEvent(event)
        self.sync()

    def refresh(self) -> None:
        if get_engine_mode() != "external":
            return
        self._question += 1
        self.refresh_btn.setEnabled(False)
        threading.Thread(target=self._ask, args=(self._question, self._connection), name="external-models", daemon=True).start()

    def _ask(self, question: int, connection: InferenceConnection) -> None:
        models = None
        try:
            models = list_models(with_type(connection, ConnectionStore()))
        except RequestFailed as e:
            logger.info("[Settings] %s doesn't list its models: %s", connection.label, e.failure.kind)
        try:
            self._answered.emit(question, models)
        except RuntimeError:
            pass  # Qube closed in the meantime

    def _on_answered(self, question: int, models: list[ListedModel] | None) -> None:
        if question != self._question or get_engine_mode() != "external":
            return  # another server, engine or a newer question since
        self._models, self._failed = models, models is None
        self._connection = ConnectionStore().typed(self._connection)
        choice = only_choice(self._connection, models or [])
        if choice:
            self._save(choice)
        self._update()

    def _forget(self) -> None:
        self._question += 1
        self._models, self._failed = None, False

    def _entries(self) -> list[tuple[str, str]]:
        names = [m.id for m in self._models or [] if m.is_chat]
        saved = self._connection.model
        if saved and saved not in names:
            names.insert(0, saved)
        entries = [] if defaults_for(self._connection.server_type).model_required else [(LOADED_MODEL, "")]
        return entries + [(label, name) for name, label in _labels(names).items()] + [(TYPE_A_NAME, _TYPE_A_NAME)]

    def _on_picked(self, model: str) -> None:
        if model == _TYPE_A_NAME:
            QTimer.singleShot(0, self._type_a_name)  # once the menu is closed
            return
        self._save(model)
        self._update()

    def _type_a_name(self) -> None:
        is_dark = getattr(self.window(), "_is_dark_theme", True)
        dialog = PrestigeDialog(
            self.window(), "Model name", f"Enter the name as {self._connection.label} knows it:", is_dark,
            is_input=True, default_text=self._connection.model,
        )
        if dialog.exec() and dialog.result_text and dialog.result_text.strip():
            self._save(dialog.result_text)
            self._update()

    def _save(self, model: str) -> None:
        self._connection = ConnectionStore().typed(ConnectionStore().set_model(self._connection.id, model))
        if self._host.llm_worker:
            self._host.llm_worker.reload_connection()

    def _update(self) -> None:
        external = get_engine_mode() == "external"
        required = defaults_for(self._connection.server_type).model_required
        text = model_name(self._connection.model) or (CHOOSE_MODEL if required else LOADED_MODEL)
        self.selector.setText(text)
        fit_settings_selector_width(self.selector, text)
        self.selector.setToolTip(
            self._connection.model
            or ("The model that answers." if required else "The server answers with the model it has loaded.")
        )
        self.selector.setEnabled(external)
        self.refresh_btn.setEnabled(external)
        self.refresh_btn.setVisible(external)
        self.selector.apply_theme(getattr(self.window(), "_is_dark_theme", self.selector._is_dark))
        notice = self._notice(required) if external else ""
        self.notice.setText(notice)
        self.notice.setVisible(bool(notice))
        self.updated.emit()

    def _notice(self, required: bool) -> str:
        server, saved = self._connection.label, self._connection.model
        if self._failed:
            return f"{server} didn't answer. Check that its server is running, then click Refresh."
        if self._models is None:
            return ""
        if saved:
            return "" if any(m.id == saved for m in self._models) else f"{server} doesn't list “{model_name(saved)}”."
        if not any(m.is_chat for m in self._models):
            return f"{server} has no chat model yet. Download one in {server}, then click Refresh."
        return f"{server} needs to know which model to use." if required else ""
