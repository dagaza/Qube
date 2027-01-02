"""Settings → AI & Models → the cogwheel next to Connection (external inference plan, §5.14, C12b).

The user adds, changes, tests and deletes connections here, after the pattern of "Your skills". The settings are the only
state. Whatever may wait for a server, a name or the system's keychain has a thread of its own.
"""
from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import replace

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QShowEvent
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMenu,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from core import policy
from core.inference import certificates, secrets, token_command
from core.inference.capabilities import defaults_for
from core.inference.connection_check import ConnectionCheck, Step, last_check, run_connection_test
from core.inference.connections import (
    BUILTINS,
    ADDRESS_NOT_ALLOWED,
    TRIAL,
    AddressRefused,
    AuthSpec,
    ConnectionStore,
    InferenceConnection,
    checked_auth,
    clean_address,
    is_azure,
)
from core.inference.locality import check_url, host_of
from core.inference.network import NO_PROXY, checked_address
from core.inference.report import connection_report
from core.policy import restrictions
from core.platform.frameless_window import apply_frameless_dialog_chrome, configure_frameless_dialog_host
from core.theme.view_theme import view_resolved_theme
from core.theme.widget_styles import (
    PRESTIGE_DIALOG_LIST,
    PRESTIGE_DIALOG_TITLE,
    PRESTIGE_SOURCE_CONTAINER,
    SETTINGS_HINT,
    SETTINGS_LABEL,
    SETTINGS_LINE_EDIT,
    SETTINGS_WARNING_LABEL,
)
from ui.components.dialog_card import DialogCard
from ui.components.brand_buttons import BRAND_SECONDARY, apply_brand_danger, apply_brand_primary, apply_brand_style
from ui.components.inference_consent_dialog import may_run_command
from ui.components.instructions_editor import NoticeLabel
from ui.components.prestige_dialog import PrestigeDialog, _frame_dialog_within_host, _resolve_is_dark_from_parent
from ui.components.selector_button import SelectorButton
from ui.views.settings.external_model_row import COPY_REPORT, REPORT_TIP
from ui.views.settings.handlers.prestige_menu import PrestigeMenuMixin
from ui.views.settings.widgets import SETTINGS_SELECTOR_LABELS_PROP, fit_settings_selector_width

logger = logging.getLogger("Qube.UI.Connections")

INTRO_TEXT = "Connect Qube to a server that runs models: on this computer, on your network or on the internet."
NO_OWN_TEXT = "{who} has switched off connections of your own. Those that you had stay saved, and can be used again when that ends."
BUILTIN_TEXT = "{label} comes with Qube, so only its model can be changed, in Settings. You can test the connection here."
MANAGED_TEXT = "{who} set up this connection. {rest}"
MANAGED_REST = {  # by whether the key and the model are the user's to choose
    (True, True): "You can enter your key and choose the model.", (True, False): "You can only enter your key.",
    (False, True): "You can only choose the model.", (False, False): "You can use and test it, but not change it.",
}
KEY_FROM_VARIABLE = " The key comes from the environment variable {name} of this computer."
TYPES = [
    ("Auto-detect", "auto"), ("LM Studio", "lmstudio"), ("Ollama", "ollama"), ("llama.cpp server", "llamacpp"),
    ("vLLM or SGLang", "vllm"), ("OpenAI-compatible", "openai"),
]
SIGN_IN = [("None", "none"), ("API key", "bearer"), ("API key in a custom header", "header"), ("Token from a command", "token_command")]
PROXIES = [("The system's proxy", ""), ("No proxy", NO_PROXY), ("Another proxy", "own")]
_MORE = ("env", "helper", "ca", "cert", "cert_key", "proxy_address", "connect", "stall", "wall")  # the fields under "More options"
UNLOADS_TEXT = ("{server} may unload the chat's model to load this one, and your next message waits until it is loaded again.")
SAMPLING = [("Auto", "auto"), ("The model's own settings", "model_defaults"), ("Qube's settings", "qube_settings")]
STEP_NAMES = {
    "address": "Address", "place": "Place", "reach": "Connection", "sign_in": "Sign-in", "server": "Server", "model": "Model",
    "reply": "Reply", "window": "Context window", "thinking": "Thinking",
}
MARKS = {"running": "…", "ok": "✓", "note": "!", "failed": "✗"}
SPOKEN = {"running": "Running", "ok": "Passed", "note": "Note", "failed": "Failed"}
STORED = {
    secrets.KEYCHAIN: "Stored in your system's keychain. Type here to replace it.",
    secrets.FILE: "Stored in a file that only you can read. Type here to replace it.",
}
REPORT_COPIED = "The report is copied. Look through it before you send it: it names the server and the model."
SAVED_KEY = {
    secrets.KEYCHAIN: " The key is in your system's keychain.",
    secrets.FILE: " The key is in a file that only you can read, because the system's keychain can't be used.",
}
_SMALLEST_WINDOW = 1024  # who types less means thousands


def in_use_label(connection: InferenceConnection, active_id: str) -> str:
    return f"{connection.label}  ·  in use" if connection.id == active_id else connection.label


def delete_message(connection: InferenceConnection, *, in_use: bool) -> str:
    key = " Its key is deleted, too." if secrets.where(connection.id) else ""
    return f'Delete "{connection.label}"?{key}' + (f" It's in use: Qube goes back to {ConnectionStore().fallback().label}." if in_use else "")


class _NotUsable(ValueError):
    """What was typed into a field can't be used."""

    def __init__(self, field: str, message: str) -> None:
        super().__init__(message)
        self.field = field


def _number(field: str, text: str, message: str, *, at_least: float) -> float | None:
    """The number in a field; None for an empty one."""
    if not text.strip():
        return None
    try:
        value = float(text.replace(",", "."))
    except ValueError:
        value = 0.0
    if not at_least <= value < 1e9:  # nor "nan" or "inf"
        raise _NotUsable(field, message)
    return value


class _Choice(SelectorButton):
    """A menu that holds one of a few values."""

    changed = pyqtSignal()

    def __init__(self, dialog: ConnectionDialog, options: list[tuple[str, str]]) -> None:
        super().__init__(options[0][0], is_dark=dialog._is_dark_theme)
        self._labels = {value: label for label, value in options}
        self.value = options[0][1]
        dialog._build_prestige_menu(self, options, self._picked)
        fit_settings_selector_width(self, *self._labels.values())
        self.setProperty(SETTINGS_SELECTOR_LABELS_PROP, list(self._labels.values()))

    def show_value(self, value: str) -> None:
        self.value = value
        self.setText(self._labels.get(value, value))

    def _picked(self, value: str) -> None:
        self.show_value(value)
        self.changed.emit()


class ConnectionDialog(QDialog, PrestigeMenuMixin):
    """The connections on the left, the chosen one on the right."""

    _stepped = pyqtSignal(int, object)  # the test's number, a Step
    _tested = pyqtSignal(int, object)  # the test's number, the ConnectionCheck, or None when it broke down
    _done_waiting = pyqtSignal(str, bool)  # what the status says, and whether it warns

    def __init__(self, parent: QWidget | None = None, *, is_dark: bool | None = None) -> None:
        super().__init__(parent)
        self._is_dark_theme = _resolve_is_dark_from_parent(parent) if is_dark is None else is_dark  # the menus ask for it
        self._store = ConnectionStore()
        self._connections: list[InferenceConnection] = []
        self._shown_id: str | None = None  # the saved connection in the fields; None: a new one
        self._baseline: tuple[str, ...] = ()
        self._azure = False  # whether the address is one of Azure's
        self._loading = self._busy = False
        self._models: list[str] = []
        self._model_menus: dict[SelectorButton, QMenu] = {}
        self._asks_for: SelectorButton | None = None  # whose menu opens when the server has named its models
        self._test = 0
        self._stop: threading.Event | None = None  # ends the test that runs
        self._check: ConnectionCheck | None = None  # the last test of the fields as they are now
        self._result: tuple[InferenceConnection, ConnectionCheck] | None = None  # likewise, while they aren't saved

        self.setWindowTitle("Manage connections")
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        configure_frameless_dialog_host(self)
        self._build()
        self._apply_styles()
        self._stepped.connect(self._on_stepped)
        self._tested.connect(self._on_tested)
        self._done_waiting.connect(self._on_done_waiting)
        self._reload()
        self._show(self._store.find(self._store.active().id) or next(iter(self._connections), None))  # None when the organisation allows none of them

    # -- set-up -------------------------------------------------------------

    def _build(self) -> None:
        outer = QVBoxLayout(self)
        self._container = QFrame()
        self._container.setObjectName("ConnectionsContainer")
        root = QVBoxLayout(self._container)
        root.setContentsMargins(24, 22, 24, 20)
        root.setSpacing(12)
        outer.addWidget(self._container)
        self._title = QLabel("Manage connections")
        self._own_allowed = restrictions.own_connections()
        self._intro = QLabel(INTRO_TEXT if self._own_allowed else NO_OWN_TEXT.format(who=policy.organisation(first=True)))
        self._intro.setTextFormat(Qt.TextFormat.PlainText)
        self._intro.setWordWrap(True)
        root.addWidget(self._title)
        root.addWidget(self._intro)

        columns = QHBoxLayout()
        columns.setSpacing(18)
        root.addLayout(columns, stretch=1)
        left = QVBoxLayout()
        left.setSpacing(8)
        self.connection_list = QListWidget()
        self.connection_list.setAccessibleName("Connections")
        self.connection_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.connection_list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.connection_list.currentRowChanged.connect(self._on_row_changed)
        left.addWidget(self.connection_list, stretch=1)
        self.new_btn = QPushButton("New")
        self.new_btn.setAccessibleName("New connection")
        self.new_btn.clicked.connect(self._on_new)
        self.delete_btn = QPushButton("Delete")
        self.delete_btn.setAccessibleName("Delete connection")
        self.delete_btn.clicked.connect(self._on_delete)
        list_buttons = QHBoxLayout()
        list_buttons.setSpacing(8)
        list_buttons.addWidget(self.new_btn)
        list_buttons.addWidget(self.delete_btn)
        left.addLayout(list_buttons)
        columns.addLayout(left, stretch=2)

        self._form = QWidget()
        self._form.setObjectName("ConnectionsForm")
        self._build_form(QVBoxLayout(self._form))
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._scroll.setWidget(self._form)
        columns.addWidget(self._scroll, stretch=5)

        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.test_btn = QPushButton("Test connection")
        self.test_btn.setToolTip("Sends the server a few short, fixed texts, and nothing of yours.")
        self.test_btn.clicked.connect(self._on_test)
        self.report_btn = QPushButton(COPY_REPORT)
        self.report_btn.setToolTip(REPORT_TIP)
        self.report_btn.clicked.connect(self._on_report)
        self.use_btn = QPushButton("Use this connection")
        self.use_btn.clicked.connect(self._on_use)
        self.save_btn = QPushButton("Save")
        self.save_btn.clicked.connect(self._on_save)
        self.close_btn = QPushButton("Close")
        self.close_btn.clicked.connect(self.reject)
        root.addWidget(self.status)
        buttons.addWidget(self.test_btn)
        buttons.addWidget(self.report_btn)
        buttons.addStretch(1)
        for button in (self.use_btn, self.save_btn, self.close_btn):
            buttons.addWidget(button)
        root.addLayout(buttons)
        for button in (self.new_btn, self.delete_btn, self.use_btn, self.close_btn, self.test_btn, self.report_btn, self.more_btn, self.forget_btn, self.delete_key_btn):
            button.setAutoDefault(False)
        self.save_btn.setDefault(True)  # Enter in a field saves

    def _build_form(self, form: QVBoxLayout) -> None:
        form.setContentsMargins(0, 0, 6, 0)
        form.setSpacing(10)
        self._rows: dict[str, QWidget] = {}
        self._errors: dict[str, QLabel] = {}
        self._builtin_note = QLabel()
        self._builtin_note.setWordWrap(True)
        self._builtin_note.setTextFormat(Qt.TextFormat.PlainText)  # it can hold an organisation's words
        form.addWidget(self._builtin_note)

        self.name_edit = self._line(form, "name", "Name", "Optional")
        self.address_edit = self._line(form, "address", "Address", "https://models.example.com/v1")
        self.address_edit.setToolTip("Where the server is. Qube adds /v1 when the address has no path.")
        self.type_btn = self._field(form, "type", "Server type", _Choice(self, TYPES))
        self.auth_btn = self._field(form, "auth", "Sign-in", _Choice(self, SIGN_IN))
        self.header_edit = self._line(form, "header", "Name of the header", "X-API-Key")
        self.key_edit = self._line(form, "key", "Key", "")
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.delete_key_btn = QPushButton("Delete your key")
        self.delete_key_btn.clicked.connect(self._on_delete_key)
        form.addWidget(self.delete_key_btn, alignment=Qt.AlignmentFlag.AlignLeft)
        self.command_edit = self._line(form, "command", "Command that prints the token", "gcloud auth print-access-token")
        self.command_edit.setToolTip("Qube runs it, without a shell, whenever it needs a new token. Don't write a key into it: Qube saves the command as it is.")

        self.model_edit, self.model_btn = self._model(form, "model", "Model", "Choose one of the server's models")

        self.window_edit = self._line(form, "window", "Context window, in tokens", "Auto: what the server says")
        self.window_edit.setToolTip("How much text the model takes at once. Enter it when the server doesn't say.")
        self.learned_label = NoticeLabel()
        self.learned_label.setWordWrap(True)
        self.forget_btn = QPushButton("Forget")
        self.forget_btn.setAccessibleName("Forget the context window that Qube found out")
        self.forget_btn.clicked.connect(self._on_forget)
        self._learned = QWidget()
        learned = QHBoxLayout(self._learned)
        learned.setContentsMargins(0, 0, 0, 0)
        learned.addWidget(self.learned_label, stretch=1)
        learned.addWidget(self.forget_btn, alignment=Qt.AlignmentFlag.AlignTop)
        form.addWidget(self._learned)

        self.more_btn = QPushButton()
        self.more_btn.setCheckable(True)
        self.more_btn.toggled.connect(self._show_more)
        form.addWidget(self.more_btn, alignment=Qt.AlignmentFlag.AlignLeft)
        self._more = QWidget()
        more = QVBoxLayout(self._more)
        more.setContentsMargins(0, 0, 0, 0)
        more.setSpacing(10)
        self.env_edit = self._line(more, "env", "Read the key from an environment variable", "MY_SERVER_KEY")
        self.env_edit.setToolTip("When the variable is set, it comes before a stored key.")
        self.helper_edit, self.helper_btn = self._model(more, "helper", "Model for background jobs", "Choose the model for background jobs")
        self.helper_edit.setPlaceholderText("The same as for chats")
        self.helper_edit.setToolTip("For finding what Qube remembers from your chats, and for planning the searches of Deep Research. "
                                    "Your chats and the reports stay with the model above.")
        self.unloads_label = NoticeLabel()
        self.unloads_label.setWordWrap(True)
        more.addWidget(self.unloads_label)
        self.sampling_btn = self._field(more, "sampling", "Temperature and other sampling", _Choice(self, SAMPLING))
        self.sampling_btn.setToolTip("Auto: the model's own settings for a server elsewhere, Qube's settings for one on this computer.")
        self._file_btns: list[QPushButton] = []
        self.ca_edit = self._file(more, "ca", "Certificate file of the server's issuer", "Only when this computer doesn't know the server's issuer",
                                  "Choose a certificate file", "Certificates (*.pem *.crt *.cer)")
        self.ca_edit.setToolTip("A PEM file with the root certificate of your company's own authority. It counts beside the system's certificates, "
                                "for this connection only.")
        self.cert_edit = self._file(more, "cert", "Client certificate file", "Only when the server asks who you are",
                                    "Choose a client certificate file", "Certificates (*.pem *.crt *.cer)")
        self.cert_edit.setToolTip("A PEM file that shows the server who you are. It can hold the key, too.")
        self.cert_key_edit = self._file(more, "cert_key", "Key file of the client certificate", "Only when the certificate file has no key",
                                        "Choose a key file", "Keys (*.key *.pem)")
        self.cert_key_edit.setToolTip("A PEM file without a password. Qube keeps only its path.")
        self.proxy_btn = self._field(more, "proxy", "Proxy", _Choice(self, PROXIES))
        self.proxy_btn.setToolTip("The way to a server elsewhere. Qube always asks a server on this computer directly.")
        self.proxy_edit = self._line(more, "proxy_address", "Address of the proxy", "http://proxy.example.com:3128")
        self.connect_edit = self._line(more, "connect", "Longest wait for a connection, in seconds", "Auto")
        self.stall_edit = self._line(more, "stall", "Longest silence during a reply, in seconds", "Auto")
        self.wall_edit = self._line(more, "wall", "Longest reply, in seconds", "Auto")
        form.addWidget(self._more)

        self.step_labels: dict[str, NoticeLabel] = {}
        for name in STEP_NAMES:
            label = self.step_labels[name] = NoticeLabel()
            label.setWordWrap(True)
            label.setTextFormat(Qt.TextFormat.PlainText)  # it can hold what the server sent
            label.setVisible(False)
            form.addWidget(label)
        form.addStretch(1)

        self._edits = {
            "name": self.name_edit, "address": self.address_edit, "header": self.header_edit, "key": self.key_edit, "command": self.command_edit, "model": self.model_edit,
            "helper": self.helper_edit, "window": self.window_edit, "env": self.env_edit, "ca": self.ca_edit, "cert": self.cert_edit,
            "cert_key": self.cert_key_edit, "proxy_address": self.proxy_edit, "connect": self.connect_edit, "stall": self.stall_edit, "wall": self.wall_edit,
        }
        self._choices = {"type": self.type_btn, "auth": self.auth_btn, "sampling": self.sampling_btn, "proxy": self.proxy_btn}
        for name, edit in self._edits.items():
            edit.textChanged.connect(lambda _text, name=name: self._on_edited(name))
        for name, choice in self._choices.items():
            choice.changed.connect(lambda name=name: self._on_edited(name))
        self._show_more(False)

    def _field(self, form: QVBoxLayout, name: str, text: str, field: QWidget, *, buddy: QWidget | None = None):
        """A label, its field and the line for the field's error, in a row that can be hidden."""
        row = self._rows[name] = QWidget()
        layout = QVBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        label = QLabel(text)
        label.setObjectName("ConnectionsFieldLabel")
        label.setBuddy(buddy or field)
        (buddy or field).setAccessibleName(text)
        error = self._errors[name] = QLabel()
        error.setWordWrap(True)
        error.setVisible(False)
        layout.addWidget(label)
        layout.addWidget(field)
        layout.addWidget(error)
        form.addWidget(row)
        return field

    def _line(self, form: QVBoxLayout, name: str, text: str, placeholder: str) -> QLineEdit:
        edit = QLineEdit()
        edit.setPlaceholderText(placeholder)
        return self._field(form, name, text, edit)

    def _model(self, form: QVBoxLayout, name: str, text: str, choose: str) -> tuple[QLineEdit, SelectorButton]:
        """A field for a model's name, with a button for those that the server lists. It asks the server when Qube doesn't know them."""
        edit, button, both = QLineEdit(), SelectorButton("Choose…", is_dark=self._is_dark_theme), QWidget()
        button.setMenu(QMenu(button))
        button.setAccessibleName(choose)
        button.setAutoDefault(False)
        self._build_prestige_menu(button, lambda: [(m, m) for m in self._models], edit.setText)
        self._model_menus[button] = button.menu()
        button.clicked.connect(lambda: self._on_ask_for_models(button))  # it has its menu once there are models
        button.setProperty(SETTINGS_SELECTOR_LABELS_PROP, ["Choose…"])  # it keeps its own text
        fit_settings_selector_width(button, "Choose…")
        row = QHBoxLayout(both)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        row.addWidget(edit, stretch=1)
        row.addWidget(button)
        self._field(form, name, text, both, buddy=edit)
        return edit, button

    def _file(self, form: QVBoxLayout, name: str, text: str, placeholder: str, title: str, kinds: str) -> QLineEdit:
        """A field for a file's path, with a button beside it."""
        edit, button, both = QLineEdit(), QPushButton("Choose…"), QWidget()
        edit.setPlaceholderText(placeholder)
        button.setAccessibleName(title)
        button.setAutoDefault(False)
        button.clicked.connect(lambda: self._on_choose_file(edit, title, kinds))
        self._file_btns.append(button)
        row = QHBoxLayout(both)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        row.addWidget(edit, stretch=1)
        row.addWidget(button)
        self._field(form, name, text, both, buddy=edit)
        return edit

    def _apply_styles(self) -> None:
        theme = view_resolved_theme(self.parentWidget(), is_dark=self._is_dark_theme)
        self._card = DialogCard(self, self._container, theme)
        self._hint_style, self._warning_style = theme.style(SETTINGS_HINT), theme.style(SETTINGS_WARNING_LABEL)
        self._container.setStyleSheet(theme.style(PRESTIGE_SOURCE_CONTAINER, object_name="ConnectionsContainer"))
        self._title.setStyleSheet(theme.style(PRESTIGE_DIALOG_TITLE))
        label_style = theme.style(SETTINGS_LABEL)
        for label in (self._intro, self._builtin_note, *self._form.findChildren(QLabel, "ConnectionsFieldLabel")):
            label.setStyleSheet(label_style)
        for label in self._errors.values():
            label.setStyleSheet(self._warning_style)
        for label in (self.learned_label, self.unloads_label, *self.step_labels.values()):
            label.setStyleSheet(self._hint_style)
        self._scroll.setStyleSheet(
            "QScrollArea { background: transparent; border: none; } QWidget#ConnectionsForm { background: transparent; }"
        )
        self._scroll.viewport().setAutoFillBackground(False)
        self.connection_list.setStyleSheet(theme.style(PRESTIGE_DIALOG_LIST))
        for edit in self._edits.values():
            edit.setStyleSheet(theme.style(SETTINGS_LINE_EDIT))
        apply_brand_primary(self.save_btn, theme=theme)
        apply_brand_danger(self.delete_btn, theme=theme)
        apply_brand_danger(self.delete_key_btn, theme=theme)
        for button in (self.new_btn, self.use_btn, self.close_btn, self.test_btn, self.report_btn, self.more_btn, self.forget_btn, *self._file_btns):
            apply_brand_style(button, BRAND_SECONDARY, theme=theme)

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802 (Qt)
        super().showEvent(event)
        apply_frameless_dialog_chrome(self)
        _frame_dialog_within_host(self, preferred_width=900, preferred_height=700, min_width=600, min_height=420)

    # -- showing a connection -------------------------------------------------

    def _reload(self) -> None:
        """The list, as the settings have it. The fields stay as they are."""
        self._connections = self._store.all()
        active = self._store.active().id
        self._loading = True
        try:
            self.connection_list.clear()
            for connection in self._connections:
                self.connection_list.addItem(in_use_label(connection, active))
                self.connection_list.item(self.connection_list.count() - 1).setToolTip(connection.base_url)
        finally:
            self._loading = False
        self._select_shown_row()

    def _select_shown_row(self) -> None:
        self._loading = True
        try:
            self.connection_list.setCurrentRow(next((i for i, c in enumerate(self._connections) if c.id == self._shown_id), -1))
        finally:
            self._loading = False

    def _show(self, connection: InferenceConnection | None) -> None:
        """Put a connection in the fields, or empty ones for a new one."""
        self._end_test()
        self._shown_id, self._models = connection.id if connection else None, []
        c = connection or InferenceConnection("", "", "auto", "")
        own_proxy = c.proxy not in ("", NO_PROXY)
        texts = {
            "name": c.label, "address": c.base_url, "header": c.auth.header, "key": "", "command": token_command.join(c.auth.command), "model": c.model, "helper": c.helper_model, "env": c.auth.env_var, "ca": c.ca_file, "cert": c.client_cert_file, "cert_key": c.client_key_file,
            "proxy_address": c.proxy if own_proxy else "",
            "window": str(c.context_tokens or ""), "connect": _as_text(c.connect_timeout_s), "stall": _as_text(c.stall_timeout_s), "wall": _as_text(c.wall_timeout_s),
        }
        self._loading = True
        try:
            for name, text in texts.items():
                self._edits[name].setText(text)
                self._edits[name].setCursorPosition(0)
            for name, value in (("type", c.server_type), ("auth", c.auth.type), ("sampling", c.sampling_mode), ("proxy", "own" if own_proxy else c.proxy)):
                self._choices[name].show_value(value)
        finally:
            self._loading = False
        self._azure = is_azure(c.base_url)
        self._baseline = self._fields()
        self.more_btn.setChecked(not c.managed and (any(texts[n] for n in _MORE) or c.sampling_mode != "auto" or bool(c.proxy)))
        self._builtin_note.setText(self._managed_text(c) if c.managed else BUILTIN_TEXT.format(label=c.label))
        self._builtin_note.setVisible(self._is_builtin() or c.managed)
        self.key_edit.setPlaceholderText(STORED.get(secrets.where(c.id), "") if connection else "")
        self._clear_errors()
        self._set_status("")
        self._select_shown_row()
        self._sync()

    def _is_builtin(self) -> bool:
        return self._shown_id in BUILTINS

    def _is_managed(self) -> bool:
        return policy.managed(self._shown_id or "") is not None

    def _open_fields(self) -> set[str]:
        """The fields that the user may change. On an organisation's connection their own key, where the policy says nothing about
        where it comes from, and the model, where the policy names none (CD72)."""
        if self._is_builtin() or (self._shown_id is None and not self._own_allowed):
            return set()
        given = policy.managed(self._shown_id or "")
        if given is None:
            return {*self._edits, *self._choices}
        auth, chosen = given.connection.auth, bool(given.connection.model)
        return {name for name, is_open in (("key", auth.type in ("bearer", "header") and not auth.env_var), ("model", not chosen)) if is_open}

    def _managed_text(self, connection: InferenceConnection) -> str:
        fields, auth = self._open_fields(), connection.auth
        text = MANAGED_TEXT.format(who=policy.organisation(first=True), rest=MANAGED_REST["key" in fields, "model" in fields])
        return text + (KEY_FROM_VARIABLE.format(name=auth.env_var) if auth.env_var else "")

    def _show_more(self, shown: bool) -> None:
        self._more.setVisible(shown)
        self.more_btn.setText("Fewer options" if shown else "More options")

    def _sync(self) -> None:
        """What can be used now, and which rows are there."""
        builtin, managed, changed, fields = self._is_builtin(), self._is_managed(), self.has_unsaved_changes(), self._open_fields()
        signs_in = self.auth_btn.value in ("bearer", "header")
        for name, shown in (("header", self.auth_btn.value == "header"), ("key", signs_in and (not managed or "key" in fields)), ("env", signs_in), ("command", self.auth_btn.value == "token_command"),
                            ("proxy_address", self.proxy_btn.value == "own")):
            self._rows[name].setVisible(shown)
        for name, edit in self._edits.items():
            edit.setReadOnly(name not in fields or self._busy)
        for name, choice in self._choices.items():
            choice.setEnabled(name in fields and not self._busy)
        for button in self._file_btns:
            button.setEnabled(not builtin and not managed and not self._busy)
        self.more_btn.setVisible(not builtin)
        self._more.setVisible(self.more_btn.isChecked() and not builtin)
        for name, button in (("model", self.model_btn), ("helper", self.helper_btn)):
            button.setVisible(name in fields and (bool(self._models) or not self._azure))  # Azure's list isn't about what is deployed
            button.setMenu(self._model_menus[button] if self._models else None)
            button.ensurePolished()
            fit_settings_selector_width(button, "Choose…")  # its font was another one before it was in the window
            button.setEnabled(not self._busy and self._stop is None)
        kind = self._server_type()
        self.unloads_label.setText(UNLOADS_TEXT.format(server=self.type_btn._labels.get(kind, "")))
        self.unloads_label.setVisible(kind in ("ollama", "lmstudio"))
        self.model_edit.setPlaceholderText("The name of your deployment" if self._azure else "Choose it, or type its name" if defaults_for(self.type_btn.value).model_required
                                           else "The model the server has loaded, or its only one")
        self.connection_list.setEnabled(not self._busy)
        self.new_btn.setEnabled(not self._busy and self._own_allowed)
        self.delete_btn.setVisible(not builtin and not managed and self._shown_id is not None)
        self.delete_btn.setEnabled(not self._busy)
        self.delete_key_btn.setVisible(managed and "key" in fields and bool(secrets.where(self._shown_id or "")))  # for one of the user's own: another sign-in, or Delete
        self.delete_key_btn.setEnabled(not self._busy)
        nothing = self._shown_id is None and not self._own_allowed  # none is allowed, and none can be added
        self.save_btn.setVisible(bool(fields))
        self.save_btn.setEnabled(changed and not self._busy and not nothing)
        self.use_btn.setEnabled(not self._busy and not changed and self._shown_id not in (None, self._store.active().id))
        self.test_btn.setEnabled(not self._busy and not nothing)
        self.report_btn.setEnabled(not self._busy and self._stop is None)
        self.test_btn.setText("Test connection" if self._stop is None else "Cancel" if self._asks_for else "Cancel the test")
        saved = self._store.find(self._shown_id) if self._shown_id else None
        known = self._store.learned_windows(saved) if saved else {}
        self.learned_label.setText("Qube fits chats to what the server said when one got too long: "
                                   + ", ".join(f"{window:,} tokens for {model}" for model, window in known.items()) + ".")
        self._learned.setVisible(bool(known))

    def _server_type(self) -> str:
        """The type chosen, or the one that a test or a chat found."""
        saved = self._store.find(self._shown_id) if self._shown_id else None
        if self.type_btn.value != "auto":
            return self.type_btn.value
        if self._check:
            return self._check.connection.server_type
        return self._store.typed(saved).server_type if saved and saved.base_url == self.address_edit.text().strip() else "auto"

    # -- editing ----------------------------------------------------------------

    def _fields(self) -> tuple[str, ...]:
        return (*(edit.text().strip() for edit in self._edits.values()), *(choice.value for choice in self._choices.values()))

    def has_unsaved_changes(self) -> bool:
        return not self._is_builtin() and self._fields() != self._baseline

    def _on_edited(self, name: str) -> None:
        if self._loading:
            return
        if name == "address":
            self._suggest_for_azure()
        if name in ("address", "type", "auth", "key", "header", "command", "env"):  # another server, or another account there
            self._models = []
        if name != "name":  # what a test found is about another connection now
            self._end_test()
        self._clear_errors()
        self._set_status("")
        self._sync()

    def _suggest_for_azure(self) -> None:
        """Azure wants the key in a header of its own. Only when the address becomes one of Azure's, so that the user's choice stays."""
        before, self._azure = self._azure, is_azure(self.address_edit.text().strip())
        if self._azure and not before and self.auth_btn.value == "none":
            self.auth_btn.show_value("header")
            self._loading = True
            self.header_edit.setText("api-key")
            self._loading = False

    def _on_choose_file(self, edit: QLineEdit, title: str, kinds: str) -> None:
        path, _ = QFileDialog.getOpenFileName(self, title, edit.text().strip(), f"{kinds};;All files (*)")
        if path:
            edit.setText(path)

    def _clear_errors(self) -> None:
        for label in self._errors.values():
            label.clear()
            label.setVisible(False)

    def _set_status(self, text: str, *, warns: bool = False) -> None:
        self.status.setText(text)
        self.status.setStyleSheet(self._warning_style if warns else self._hint_style)

    def _typed(self, *, for_a_report: bool = False) -> tuple[InferenceConnection, str] | None:
        """The connection in the fields, not saved, and the key typed for it. None when a field says why it can't be used.
        A report is wanted all the more when the certificate file has gone."""
        text = {name: edit.text().strip() for name, edit in self._edits.items()}
        kind, key = self.auth_btn.value, ""
        given = self._store.find(self._shown_id) if self._is_managed() else None
        self._clear_errors()
        try:
            if given:
                try:
                    key = secrets.checked(text["key"]) if "key" in self._open_fields() else ""
                except secrets.KeyProblem as e:
                    raise _NotUsable("key", str(e)) from None
                return replace(given, model=text["model"]), key
            try:
                address = clean_address(text["address"])
            except AddressRefused as e:
                raise _NotUsable("address", str(e)) from None
            if not for_a_report and not restrictions.allows_address(address):
                raise _NotUsable("address", ADDRESS_NOT_ALLOWED.format(who=policy.organisation(first=True)))
            by_command = kind == "token_command"
            try:
                auth = checked_auth(AuthSpec(kind, text["header"], command=token_command.split(text["command"]) if by_command else ()))
            except ValueError as e:
                raise _NotUsable("command" if by_command else "header", str(e)) from None
            try:
                key = secrets.checked(text["key"]) if kind in ("bearer", "header") else ""
            except secrets.KeyProblem as e:
                raise _NotUsable("key", str(e)) from None
            window = _number("window", text["window"].replace(".", "").replace(",", "").replace(" ", ""),
                             "Enter the number of tokens, such as 32768, or leave this empty.", at_least=_SMALLEST_WINDOW)
            try:
                auth = auth if by_command else checked_auth(AuthSpec(kind, text["header"], text["env"]))
            except ValueError as e:
                raise _NotUsable("env", str(e)) from None
            try:
                ca_file, cert_file, key_file = text["ca"], text["cert"], text["cert_key"]
                if not for_a_report:
                    ca_file, (cert_file, key_file) = certificates.checked(ca_file), certificates.checked_client(cert_file, key_file)
            except certificates.FileUnusable as e:
                raise _NotUsable({"key": "cert_key"}.get(e.about, e.about), str(e)) from None
            proxy = self.proxy_btn.value
            if proxy == "own":
                try:
                    proxy = checked_address(text["proxy_address"])
                except ValueError as e:
                    raise _NotUsable("proxy_address", str(e)) from None
            connect, stall, wall = (_number(n, text[n], "Enter a number of seconds, or leave this empty.", at_least=1) for n in ("connect", "stall", "wall"))
        except _NotUsable as e:
            self._errors[e.field].setText(str(e))
            self._errors[e.field].setVisible(True)
            if e.field in _MORE:
                self.more_btn.setChecked(True)
            self._edits[e.field].setFocus()
            self._bring_into_view(self._rows[e.field])
            return None
        return InferenceConnection(
            self._shown_id or "", text["name"] or host_of(address), self.type_btn.value, address, text["model"], self.sampling_btn.value,
            int(window) if window else None, connect, stall, wall, auth, ca_file, cert_file, key_file, proxy,
            text["helper"],
        ), key

    def _bring_into_view(self, widget: QWidget) -> None:
        QTimer.singleShot(0, lambda: self._scroll.ensureWidgetVisible(widget, 0, 12))  # once it has its place

    # -- testing ----------------------------------------------------------------

    def _on_ask_for_models(self, button: SelectorButton) -> None:
        if not self._models and self._stop is None:  # else its menu has opened
            self._start_test(asks_for=button)

    def _on_test(self) -> None:
        if self._stop:
            text = "Cancelled." if self._asks_for else "The test was cancelled."
            self._end_test()
            self._set_status(text)
            self._sync()
            return
        self._start_test()

    def _start_test(self, *, asks_for: SelectorButton | None = None) -> None:
        """``asks_for``: only fetch the names of the models, and open this button's menu with them."""
        typed = self._typed()
        if typed is None or not (self._typed_command(typed[0]) or may_run_command(self, typed[0])):
            return
        self._end_test()
        connection, key = typed
        if key or not connection.id:  # an id of its own, so that a typed key reaches this test and nothing else
            connection = replace(connection, id=f"{TRIAL}{uuid.uuid4()}")
        number, stop = self._test, threading.Event()
        self._stop, self._asks_for = stop, asks_for
        self._set_status("Asking the server for its models…" if asks_for else "")
        self._sync()

        def work() -> None:
            check = None
            try:
                with secrets.lent(connection.id, key) if key else nullcontext(), token_command.allowed(connection):
                    check = run_connection_test(connection, lambda step: self._tell(self._stepped, number, step), stop.is_set, only_models=asks_for is not None)
            except Exception:
                logger.exception("[Connections] the test broke down")
            self._tell(self._tested, number, check)

        threading.Thread(target=work, name="connection-test", daemon=True).start()

    @staticmethod
    def _tell(signal, *values) -> None:
        try:
            signal.emit(*values)
        except RuntimeError:
            pass  # the dialog is gone

    def _end_test(self) -> None:
        """Stop a test that runs, and take away what one has shown."""
        if self._stop:
            self._stop.set()
            self._stop = None
        self._asks_for = None
        self._test += 1  # nobody listens to the old one
        self._check = self._result = None
        for label in self.step_labels.values():
            label.setVisible(False)

    def _on_stepped(self, number: int, step: Step) -> None:
        label = self.step_labels[step.name]
        if number != self._test or step.state == "skipped" or (self._asks_for and step.state != "failed"):
            return
        text = f"{STEP_NAMES[step.name]}{f': {step.text}' if step.text else '…'}"
        label.setText(f"{MARKS[step.state]}  {text}")
        label.setAccessibleName(f"{SPOKEN[step.state]}: {text}")
        label.setStyleSheet(self._warning_style if step.state in ("failed", "note") else self._hint_style)
        label.setVisible(True)
        self._bring_into_view(label)

    def _on_tested(self, number: int, check: ConnectionCheck | None) -> None:
        if number != self._test:
            return
        self._stop, asks_for = None, self._asks_for
        self._asks_for = None
        if asks_for:
            self._show_models(asks_for, check)
            return
        if check is None:
            self._set_status("The test couldn't be finished.", warns=True)
            self._sync()
            return
        self._check = check
        self._models = [m.id for m in check.models or () if m.is_chat]
        if self.has_unsaved_changes():
            self._result = (check.connection, check)
        elif self._shown_id:
            check.keep(self._store)
        found = check.connection.model
        if found and not self.model_edit.text().strip():  # the server's only one
            unchanged = not self.has_unsaved_changes()
            self._loading = True
            self.model_edit.setText(found)
            self._loading = False
            if unchanged and self._shown_id:
                self._baseline = self._fields()  # it was kept
        unsaved = self.has_unsaved_changes()
        if check.works:
            self._set_status("The connection works." + (" Save it to use it." if unsaved else ""))
        else:
            self._set_status("The connection doesn't work yet." + (" You can save it all the same." if unsaved else ""), warns=True)
        self._sync()

    def _show_models(self, button: SelectorButton, check: ConnectionCheck | None) -> None:
        """It was no test of the connection, so nothing about that is kept."""
        self._models = [m.id for m in (check.models if check else None) or () if m.is_chat]
        if self._models:
            self._set_status("")
        elif check is None or any(step.state == "failed" for step in check.steps.values()):
            self._set_status("Qube couldn't get the list of models. You can type the model's name.", warns=True)
        else:
            self._set_status("The server lists no chat model. Type the model's name.", warns=True)
        self._sync()
        if self._models and button.isVisible():
            button.setFocus()  # it was switched off meanwhile
            self._model_menus[button].popup(button.mapToGlobal(button.rect().bottomLeft()))

    def _on_report(self) -> None:
        """About the fields as they are, saved or not."""
        typed = self._typed(for_a_report=True)
        if typed is None:
            return
        connection, _key = typed
        check = self._check or (None if self.has_unsaved_changes() else last_check(connection))
        QApplication.clipboard().setText(connection_report(connection, check=check))
        self._set_status(REPORT_COPIED)

    # -- saving, using and deleting -------------------------------------------------

    def _in_background(self, status: str, action: Callable[[], tuple[str, bool]]) -> None:
        """For the keychain, which can ask the user and wait. The list and the form wait with it, the window doesn't."""
        self._busy = True
        self._set_status(status)
        self._sync()

        def work() -> None:
            try:
                status, warns = action()
            except Exception:
                logger.exception("[Connections] saving or deleting broke down")
                status, warns = "Qube couldn't finish this. The details are in its log.", True
            self._tell(self._done_waiting, status, warns)

        threading.Thread(target=work, name="connection-save", daemon=True).start()

    def _on_done_waiting(self, status: str, warns: bool) -> None:
        self._busy = False
        self.key_edit.setPlaceholderText(STORED.get(secrets.where(self._shown_id), "") if self._shown_id else "")
        self._set_status(status, warns=warns)
        self._sync()

    def _typed_command(self, connection: InferenceConnection) -> bool:
        """Whether the user typed the connection's token command here or agreed to it before. One that was restored asks first (CD68)."""
        saved = self._store.find(self._shown_id) if self._shown_id else None
        return saved is None or saved.auth.command != connection.auth.command or not token_command.must_ask(saved) or not token_command.must_ask(connection)

    def _on_save(self) -> None:
        if self._busy or not self.has_unsaved_changes():
            return
        typed = self._typed()
        if typed is None:
            return
        if self._stop:
            self._end_test()
        connection, key = typed
        typed_command = connection.auth.type == "token_command" and self._typed_command(connection)
        values = {name: getattr(connection, name) for name in (
            "server_type", "base_url", "model", "sampling_mode", "context_tokens", "connect_timeout_s", "stall_timeout_s", "wall_timeout_s", "auth", "ca_file",
            "client_cert_file", "client_key_file", "proxy", "helper_model")}
        values["label"] = self.name_edit.text()
        if connection.managed:
            saved = self._store.set_model(connection.id, connection.model)
        else:
            saved = self._store.update(connection.id, **values) if self._store.find(connection.id) else self._store.add(values.pop("base_url"), **values)
        failed = False
        if self._result:
            tested, check = self._result
            check.connection = replace(tested, id=saved.id)
            check.keep(self._store)
            failed = not check.works
        models, result = self._models, {n: label for n, label in self.step_labels.items() if not label.isHidden()}
        self._show(saved)
        self._models = models
        for label in result.values():  # what the test said still holds
            label.setVisible(True)
        self._reload()

        def finish() -> tuple[str, bool]:
            text, warns = ("Saved, although the test failed." if failed else "Saved."), failed
            try:
                if key:
                    text += SAVED_KEY[secrets.store(saved.id, key)]
                elif saved.auth.type in ("none", "token_command") and not saved.managed:
                    if not secrets.forget(saved.id):
                        text, warns = f"{text} The old key may still be in your system's keychain.", True
                    if typed_command:
                        token_command.agree(saved)
            except secrets.KeyProblem as e:
                text, warns = f"The connection is saved, but its key isn't. {e}", True
            problem = check_url(saved.base_url)
            return (f"{text} {problem.message}", True) if problem else (text, warns)

        self._in_background("Saving the key in your system's keychain…" if key else "Saving…", finish)

    def _on_use(self) -> None:
        if self._shown_id and self._store.find(self._shown_id):
            self._set_status(f"Qube uses {self._store.set_active(self._shown_id).label} for the External Server now.")
            self._reload()
            self._sync()

    def _on_forget(self) -> None:
        saved = self._store.find(self._shown_id) if self._shown_id else None
        for model in self._store.learned_windows(saved) if saved else ():
            self._store.learn(saved, model, context_tokens=None)
        self._sync()

    def _on_delete_key(self) -> None:
        """The user's own key for an organisation's connection, which itself they can't delete."""
        connection = self._store.find(self._shown_id or "")
        if connection is None or self._busy:
            return
        message = f'Delete your key for "{connection.label}"? To use this connection again, you have to enter a key.'
        if not PrestigeDialog(self, "Delete your key", message, is_dark=self._is_dark_theme, tone="danger", confirm_text="Delete").exec():
            return
        self._in_background("Deleting the key…", lambda: ("Your key is deleted.", False) if secrets.forget(connection.id)
                            else ("Your key may still be in your system's keychain.", True))

    def _on_delete(self) -> None:
        connection = next((c for c in self._connections if c.id == self._shown_id), None)
        if connection is None or connection.id in BUILTINS or connection.managed or self._busy:
            return
        in_use, has_key = connection.id == self._store.active().id, bool(secrets.where(connection.id))
        dialog = PrestigeDialog(self, "Delete connection", delete_message(connection, in_use=in_use), is_dark=self._is_dark_theme, tone="danger",
                                confirm_text="Delete")
        if not dialog.exec():
            return
        row = self._connections.index(connection)
        try:
            self._store.remove(connection.id, with_key=False)
        except KeyError:
            pass  # it is gone from the settings file already
        self._shown_id = None
        self._reload()
        self._show(self._connections[min(row, len(self._connections) - 1)])
        if has_key:
            self._in_background("Deleting the key…", lambda: ("Deleted.", False) if secrets.forget(connection.id)
                                else ("Deleted, but its key may still be in your system's keychain.", True))
        else:
            secrets.forget(connection.id)  # without a key it asks no keychain; a yes to a token command may be there
            self._set_status("Deleted.")

    # -- leaving ----------------------------------------------------------------

    def _may_leave(self) -> bool:
        """True when nothing is unsaved, or the user gives the changes up. Enter keeps them."""
        if not self.has_unsaved_changes():
            return True
        name = self._store.get(self._shown_id).label if self._shown_id else ""
        dialog = PrestigeDialog(
            self, "Unsaved changes", f'Discard your changes to "{name}"?' if name else "Discard your new connection?",
            is_dark=self._is_dark_theme, tone="danger", confirm_text="Discard", cancel_text="Keep editing",
        )
        return bool(dialog.exec())

    def _on_row_changed(self, row: int) -> None:
        if self._loading or not 0 <= row < len(self._connections) or self._connections[row].id == self._shown_id:
            return
        connection = self._connections[row]
        if self._may_leave():
            self._show(connection)
        else:
            QTimer.singleShot(0, self._select_shown_row)  # after Qt has finished moving the selection

    def _on_new(self) -> None:
        if not self._busy and self._may_leave():
            self._show(None)
            self.address_edit.setFocus()

    def reject(self) -> None:
        """Every way out comes here: Close, Escape, and the window's own close, also when Qube quits."""
        if self._may_leave():
            self._end_test()
            super().reject()


def _as_text(seconds: float | None) -> str:
    return f"{seconds:g}" if seconds else ""


def show_connections(parent: QWidget | None = None, *, is_dark: bool | None = None) -> None:
    dialog = ConnectionDialog(parent, is_dark=is_dark)
    try:
        dialog.exec()
    finally:
        dialog.deleteLater()  # its parent, the main window, would keep every one opened
