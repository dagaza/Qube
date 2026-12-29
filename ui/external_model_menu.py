"""The toolbar's model menu while a server answers, instead of the built-in engine (external inference plan, C12c).

The server is asked for its models when the menu is opened, on a thread of its own: never when Qube starts, for that could
make a locked keychain ask for its password. Until it answers, the menu shows what is known.
"""
from __future__ import annotations

import logging
import threading
from typing import Any

from PyQt6.QtCore import QObject, Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import QListWidget, QListWidgetItem, QMenu

from core.app_settings import get_engine_mode
from core.inference.connections import ConnectionStore, InferenceConnection
from core.inference.discovery import NO_LIST, ListedModel, list_models, only_choice, with_type
from core.inference.errors import RequestFailed
from ui.views.settings.external_model_row import TYPE_A_NAME_ID, active_connection, ask_for_a_name, given_model_text, model_entries, model_text, model_tooltip

logger = logging.getLogger("Qube.UI.MainWindow")
_ROW_HEIGHT = 32


class ExternalModelMenu(QObject):
    _answered = pyqtSignal(int, object)  # the question's number; the server's models, or None when it can't be asked

    def __init__(self, window: Any, button: Any) -> None:
        super().__init__(window)
        self._window, self._button = window, button
        self._connection = active_connection()
        self._models: list[ListedModel] | None = None
        self._note = ""  # instead of the list, while there is none
        self._question = self._fills = 0
        self._menu: QMenu | None = None
        self._list: QListWidget | None = None
        self._answered.connect(self._on_answered)

    def show(self) -> None:
        """Give the button the name of the server's model, and its menu."""
        connection = active_connection()
        if (connection.id, connection.base_url) != (self._connection.id, self._connection.base_url):
            self._question += 1
            self._models, self._note = None, ""
        self._connection = connection
        if self._menu is None or self._button.menu() is not self._menu:  # the built-in engine had its own
            self._build()
        self._fill()
        metrics = self._button.fontMetrics()
        width = max(100, min(self._button.width(), self._window.tools_content.width()) - 56)  # the button's is too large until it is shown
        self._button.setText(metrics.elidedText(model_text(connection), Qt.TextElideMode.ElideMiddle, width))
        self._button.setToolTip(f"{connection.label}: {model_tooltip(connection)}" if not connection.is_none else ConnectionStore().why_none())
        self._button.setEnabled(True)
        self._name_the_server(connection)

    def _name_the_server(self, connection: InferenceConnection) -> None:
        """The heading above the button. "External" would sound like the internet, also for Ollama on this computer."""
        name, title = connection.label, self._window._tools_llm_title
        margins = self._window.tools_content.layout().contentsMargins()
        width = self._window.tools_content.width() - margins.left() - margins.right()
        title.ensurePolished()  # its font comes from the theme
        title.setTextFormat(Qt.TextFormat.PlainText)  # the user can have typed the name
        title.setText(title.fontMetrics().elidedText(name.upper(), Qt.TextElideMode.ElideRight, width))
        title.setToolTip(ConnectionStore().why_none() if connection.is_none else f"{name} answers your chats, instead of Qube's own engine.")

    def _build(self) -> None:
        if self._menu is not None:
            self._menu.deleteLater()
        self._window._build_prestige_menu(self._button, [], self._on_picked, menu_width="fit_content", min_menu_width=280)
        self._menu = self._button.menu()
        self._list = self._menu.actions()[0].defaultWidget()
        self._list.setLayoutDirection(Qt.LayoutDirection.LeftToRight)  # the button's, for its arrow, would put the dots before the words
        self._list.itemClicked.disconnect()  # the window's own would show the label of an entry such as "Type a name…"
        self._list.itemClicked.connect(self._on_clicked)
        self._menu.aboutToShow.connect(self._on_open)

    def _fill(self) -> None:
        self._list.clear()
        for label, model in model_entries(self._connection, self._models):
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, model)
            self._list.addItem(item)
        given = self._connection.model_given
        note = given_model_text() if given else "Choose a connection in Settings → AI & Models" if self._connection.is_none and self._any() else self._note
        if note:
            item = QListWidgetItem(note)
            item.setFlags(Qt.ItemFlag.NoItemFlags)  # only to be read
            self._list.insertItem(self._list.count() - (0 if given or self._connection.is_none else 1), item)
        self._list.ensurePolished()
        height = max(_ROW_HEIGHT, self._list.sizeHintForRow(0))
        self._list.setFixedHeight(min(self._list.count() * height + 10, int(self._window.height() * 0.5)))
        self._fills += 1
        self._menu.actions()[0].setData(self._fills)  # a changed entry makes Qt measure the menu again, also one that was open before

    @staticmethod
    def _any() -> bool:
        return bool(ConnectionStore().all())

    def _on_open(self) -> None:
        if self._connection.model_given or self._connection.is_none:
            return  # there is nothing to choose
        self._question += 1
        if self._models is None:
            self._note = f"Asking {self._connection.label}…"
            self._fill()
        threading.Thread(target=self._ask, args=(self._question, self._connection), name="external-models", daemon=True).start()

    def _ask(self, question: int, connection: InferenceConnection) -> None:
        models = None
        try:
            models = list_models(with_type(connection, ConnectionStore()))
        except RequestFailed as e:
            logger.info("[Toolbar] %s doesn't list its models: %s", connection.label, e.failure.kind)
            if e.failure.status in NO_LIST:
                models = []
        try:
            self._answered.emit(question, models)
        except RuntimeError:
            pass  # Qube closed in the meantime

    def _on_answered(self, question: int, models: list[ListedModel] | None) -> None:
        if question != self._question or get_engine_mode() != "external":
            return
        self._models, self._note = models, f"{self._connection.label} didn't answer" if models is None else ""
        self._connection = active_connection()
        choice = only_choice(self._connection, models or [])
        if choice:
            self._save(choice)
            return
        self._fill()
        menu = self._menu
        if menu.isVisible():  # it was opened with fewer entries
            menu.aboutToShow.disconnect(self._on_open)
            menu.aboutToShow.emit()  # the window's own, which sets the width
            menu.aboutToShow.connect(self._on_open)
            menu.adjustSize()

    def _on_clicked(self, item: QListWidgetItem) -> None:
        model = item.data(Qt.ItemDataRole.UserRole)
        self._menu.hide()
        QTimer.singleShot(0, lambda: self._on_picked(model))  # it fills the list anew, which Qt is still at work on now

    def _on_picked(self, model: str) -> None:
        if model == TYPE_A_NAME_ID:
            model = ask_for_a_name(self._window, self._connection)
            if not model:
                return
        self._save(model)

    def _save(self, model: str) -> None:
        ConnectionStore().set_model(self._connection.id, model)
        self._window.on_external_model_changed()
