"""The Model row under External Provider (external inference plan, C2b; CD37)."""
from __future__ import annotations

import gc
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
from PyQt6.QtWidgets import QApplication, QVBoxLayout, QWidget

import ui.views.settings.external_model_row as row_module
from core import app_settings
from core.inference import connection_check
from core.inference.connection_check import ConnectionCheck, Step
from core.inference.connections import BUILTINS, LMSTUDIO_ID, OLLAMA_ID, ConnectionStore
from core.inference.discovery import ListedModel, Loaded
from core.inference.errors import Failure, RequestFailed
from core.settings_store import get_settings_store
from tests.fixtures.fake_inference_server import FakeInferenceServer, model_list
from ui.views.settings.external_model_row import CHOOSE_MODEL, LOADED_MODEL, TYPE_A_NAME, ExternalModelRow
from ui.views.settings.handlers.prestige_menu import PrestigeMenuMixin

KEYS = (app_settings.KEY_INFERENCE_CONNECTIONS, app_settings.KEY_INFERENCE_ACTIVE_CONNECTION_ID, app_settings.KEY_ENGINE_MODE)
LISTS = {
    "nothing": [],
    "one": [ListedModel("qwen3:0.6b"), ListedModel("nomic-embed-text", False)],
    "two": [ListedModel("qwen3:0.6b"), ListedModel("gemma3:4b"), ListedModel("nomic-embed-text", False)],
}


class _Host(QWidget, PrestigeMenuMixin):
    def __init__(self) -> None:
        super().__init__()
        self._is_dark_theme = True
        self.reloads = 0
        self.llm_worker = SimpleNamespace(reload_connection=self._reload)

    def _reload(self) -> None:
        self.reloads += 1


@pytest.fixture
def asked(monkeypatch):
    """The servers' answers: a list, or an exception. It also keeps who was asked."""
    state = SimpleNamespace(answer=[], servers=[])

    def list_models(connection):
        state.servers.append(connection.id)
        if isinstance(state.answer, Exception):
            raise state.answer
        return state.answer

    monkeypatch.setattr(row_module, "list_models", list_models)
    monkeypatch.setattr(row_module, "what_is_loaded", lambda _connection, **_options: Loaded())
    return state


@pytest.fixture
def open_row(_qube_app):
    def clear() -> None:
        for key in KEYS:
            get_settings_store().remove(key)

    clear()
    hosts = []

    def start(server: str = OLLAMA_ID, *, engine: str = "external", model: str = "") -> ExternalModelRow:
        app_settings.set_engine_mode(engine)
        ConnectionStore().set_active(server)
        if model:
            ConnectionStore().set_model(server, model)
        host = _Host()
        hosts.append(host)
        host.resize(700, 300)
        row = ExternalModelRow(host, is_dark=True)
        QVBoxLayout(host).addWidget(row)
        row.build_menu()
        host.show()
        _settle(row)
        return row

    yield start
    for host in hosts:
        host.close()
        host.deleteLater()
    clear()


def _settle(row: ExternalModelRow, timeout: float = 10.0) -> None:
    """Wait for the server's answer: Refresh is off while a question is open."""
    end = time.monotonic() + timeout
    while app_settings.get_engine_mode() == "external" and not row.refresh_btn.isEnabled():
        assert time.monotonic() < end, "no answer"
        QApplication.processEvents()
        time.sleep(0.005)


def _entries(row: ExternalModelRow) -> list[str]:
    row.selector.menu().aboutToShow.emit()
    entries = row.selector.menu().actions()[0].defaultWidget()
    return [entries.item(i).text() for i in range(entries.count())]


def _pick(row: ExternalModelRow, label: str) -> None:
    index = _entries(row).index(label)
    entries = row.selector.menu().actions()[0].defaultWidget()
    entries.itemClicked.emit(entries.item(index))


def _saved() -> str:
    return ConnectionStore().active().model


@pytest.mark.parametrize(
    ("server", "models", "shown", "entries", "notice"),
    [
        (LMSTUDIO_ID, "nothing", LOADED_MODEL, [LOADED_MODEL], "LM Studio has no chat model yet."),
        (LMSTUDIO_ID, "one", LOADED_MODEL, [LOADED_MODEL, "qwen3:0.6b"], ""),
        (LMSTUDIO_ID, "two", LOADED_MODEL, [LOADED_MODEL, "qwen3:0.6b", "gemma3:4b"], ""),
        (OLLAMA_ID, "nothing", CHOOSE_MODEL, [], "Ollama has no chat model yet."),
        (OLLAMA_ID, "one", "qwen3:0.6b", ["qwen3:0.6b"], ""),
        (OLLAMA_ID, "two", CHOOSE_MODEL, ["qwen3:0.6b", "gemma3:4b"], "Ollama needs to know which model to use."),
    ],
)
def test_what_each_server_s_list_gives(open_row, asked, server, models, shown, entries, notice) -> None:
    asked.answer = LISTS[models]
    row = open_row(server)
    assert row.selector.text() == shown
    assert _entries(row) == [*entries, TYPE_A_NAME]
    assert row.notice.text().startswith(notice) and bool(row.notice.text()) == bool(notice) == row.notice.isVisible()
    assert _saved() == (shown if server == OLLAMA_ID and models == "one" else ""), "only what a server requires (CD37)"
    assert row._host.reloads == bool(_saved())


def test_a_picked_model_is_saved_and_used(open_row, asked) -> None:
    asked.answer = LISTS["two"]
    row = open_row(LMSTUDIO_ID)
    _pick(row, "gemma3:4b")
    assert (_saved(), row.selector.text(), row._host.reloads) == ("gemma3:4b", "gemma3:4b", 1)
    _pick(row, LOADED_MODEL)
    assert (_saved(), row.selector.text(), row._host.reloads) == ("", LOADED_MODEL, 2)


@pytest.mark.parametrize(("typed", "saved"), [("  my model ", "my model"), ("  ", "old"), (None, "old")])
def test_a_typed_name(open_row, asked, monkeypatch, typed, saved) -> None:
    offered = []

    def dialog(*_args, default_text="", **_options):
        offered.append(default_text)
        return SimpleNamespace(exec=lambda: typed is not None, result_text=typed)

    monkeypatch.setattr(row_module, "PrestigeDialog", dialog)
    row = open_row(model="old")
    _pick(row, TYPE_A_NAME)
    assert not offered, "the menu closes first"
    QApplication.processEvents()
    assert offered == ["old"]
    assert _saved() == row.selector.text() == saved


def test_a_saved_model_that_is_not_listed_stays(open_row, asked) -> None:
    asked.answer = LISTS["one"]
    row = open_row(model="gone")
    assert _saved() == row.selector.text() == "gone"
    assert row.notice.text() == "Ollama doesn't list “gone”."
    assert _entries(row) == ["gone", "qwen3:0.6b", TYPE_A_NAME]


def test_a_server_that_does_not_answer(open_row, asked) -> None:
    asked.answer = RequestFailed(Failure("Unreachable", "no server"))
    row = open_row(model="mine")
    assert row.notice.text().startswith("Ollama didn't answer.")
    assert _saved() == row.selector.text() == "mine"
    asked.answer = [ListedModel("mine")]
    row.refresh_btn.click()
    _settle(row)
    assert not row.notice.isVisible()


@pytest.mark.parametrize(("server_type", "answer", "model", "says"), [
    ("vllm", RequestFailed(Failure("AuthRejected", "It wants a key.", status=401)), "", "It wants a key."),
    ("openai", RequestFailed(Failure("BadRequest", "no", status=404)), "", "Mine has no list of its models. Choose “Type a name…” in the menu."),
    ("openai", RequestFailed(Failure("BadRequest", "no", status=404)), "m", ""), ("vllm", [], "", "Mine names no chat model. Choose “Type a name…” in the menu."),
])
def test_other_servers_say_what_is_missing(open_row, asked, server_type, answer, model, says) -> None:
    open_row()
    asked.answer = answer
    own = ConnectionStore().add("http://127.0.0.1:9", label="Mine", server_type=server_type, model=model)
    assert open_row(own.id).notice.text() == says


def test_the_status_line_follows_the_answer(open_row, asked, monkeypatch) -> None:
    asked.answer = LISTS["two"]
    monkeypatch.setattr(row_module, "describe", lambda connection, _loaded: f"Connected to {connection.label}")
    row = open_row(LMSTUDIO_ID)
    _wait_for(lambda: row.status.isVisible())
    assert row.status.text() == "Connected to LM Studio" and not row.notice.isVisible()
    asked.answer = RequestFailed(Failure("Unreachable", "no server"))
    row.refresh()
    _settle(row)
    assert not row.status.isVisible() and row.notice.isVisible()
    row._on_told(row._question - 1, "Connected to another")
    assert not row.status.isVisible()
    app_settings.set_engine_mode("internal")
    row._on_told(row._question, "Connected")
    assert not row.status.isVisible()


def _wait_for(ready, timeout: float = 10.0) -> None:
    end = time.monotonic() + timeout
    while not ready():
        assert time.monotonic() < end
        QApplication.processEvents()
        time.sleep(0.005)


def test_a_slow_server_does_not_hold_the_page_up(open_row, monkeypatch) -> None:
    monkeypatch.setattr(row_module, "list_models", lambda _connection: time.sleep(0.5) or [])
    row = open_row()
    before = time.monotonic()
    row.refresh()
    assert time.monotonic() - before < 0.2
    _settle(row)


def test_an_answer_that_comes_too_late(open_row, asked) -> None:
    asked.answer = LISTS["two"]
    row = open_row()
    ConnectionStore().set_active(LMSTUDIO_ID)
    old = row._question
    row.sync()
    row._on_answered(old, LISTS["one"])  # Ollama's, after the switch
    assert row._models is None and _saved() == ""
    _settle(row)
    assert asked.servers == [OLLAMA_ID, LMSTUDIO_ID] and row.selector.text() == LOADED_MODEL
    app_settings.set_engine_mode("internal")
    row._on_answered(row._question, None)
    assert not row.notice.text()


def test_an_answer_after_the_page_is_gone(open_row, asked) -> None:
    from PyQt6 import sip

    row = open_row()
    sip.delete(row)
    row._ask(1, BUILTINS[OLLAMA_ID])


def test_the_built_in_engine_asks_nobody(open_row, asked) -> None:
    row = open_row(engine="internal")
    row.refresh()
    row.sync()
    assert asked.servers == []
    assert not row.selector.isEnabled() and not row.refresh_btn.isEnabled() and not row.notice.isVisible()


def test_nobody_is_asked_while_the_page_is_hidden(open_row, asked) -> None:
    row = open_row()
    row._host.hide()
    row.sync()
    assert len(asked.servers) == 1
    row._host.show()
    _settle(row)
    assert len(asked.servers) == 2


@pytest.mark.parametrize("name", ["hf.co/some-publisher/A-Very-Long-Model-Name-Instruct-2512-GGUF:UD-Q4_K_XL", "x" * 75])
def test_a_long_name_does_not_widen_the_page(open_row, asked, name) -> None:
    row = open_row(model=name)
    assert row.selector.width() == 420 and row.selector.toolTip() == name
    assert row._host.minimumSizeHint().width() < 300


def test_the_open_menu_shows_every_entry(open_row, asked) -> None:
    asked.answer = LISTS["two"]
    row = open_row(LMSTUDIO_ID)
    row._host.resize(700, 600)  # a menu takes up to half the window's height
    menu = row.selector.menu()
    menu.setStyleSheet("QListWidget::item { padding: 14px; }")
    menu.popup(row._host.mapToGlobal(row._host.rect().bottomLeft()))
    QApplication.processEvents()
    try:
        entries = menu.actions()[0].defaultWidget()
        assert entries.count() == 4 and entries.verticalScrollBar().maximum() == 0
    finally:
        menu.close()


def test_with_a_real_request(open_row, monkeypatch) -> None:
    with FakeInferenceServer() as server:
        server.pages["/v1/models"] = model_list("a", "words")
        server.pages["/api/v0/models"] = {"data": [{"id": "a", "type": "llm"}, {"id": "words", "type": "embeddings"}]}
        monkeypatch.setitem(BUILTINS, LMSTUDIO_ID, replace(BUILTINS[LMSTUDIO_ID], base_url=server.base_url))
        assert _entries(open_row(LMSTUDIO_ID)) == [LOADED_MODEL, "a", TYPE_A_NAME]


def test_the_report(open_row, asked, monkeypatch) -> None:
    asked.answer = LISTS["two"]
    monkeypatch.setattr(row_module, "what_is_loaded", lambda _connection, **_options: Loaded(8192))
    row = open_row(model="gemma3:4b")
    _wait_for(lambda: "8,192" in row.status.text())
    row.report_btn.click()
    found = QApplication.clipboard().text()
    assert "Type: Ollama" in found and "Model: gemma3:4b" in found and "8,192 tokens (from the server)" in found and "Now:" not in found
    assert row.report_btn.text() == "Copied" and row._copied.isActive()
    row._copied.timeout.emit()
    assert row.report_btn.text() == row_module.COPY_REPORT
    asked.answer = RequestFailed(Failure("Unreachable", "no"))
    row.refresh()
    _wait_for(lambda: row._failed is not None)
    row.report_btn.click()
    assert "Now: Unreachable" in QApplication.clipboard().text() and "8,192" not in QApplication.clipboard().text(), "that was before"


def test_the_report_has_the_last_test(open_row, asked, monkeypatch) -> None:
    row = open_row(model="gemma3:4b")
    done = ConnectionCheck(ConnectionStore().active(), {"reply": Step("reply", "ok")}, model="gemma3:4b")
    monkeypatch.setitem(connection_check._last, OLLAMA_ID, done)
    row.report_btn.click()
    assert "reply: ok" in QApplication.clipboard().text()


def test_settings_goes_while_copied_is_shown(_qube_app, open_row, asked) -> None:
    """It crashed Qube: Python had freed what the timer was to call."""
    app_settings.set_engine_mode("external")
    for deleted in (True, False) * 5:
        host = _Host()
        row = ExternalModelRow(host, is_dark=True)
        QVBoxLayout(host).addWidget(row)
        row._copied.setInterval(2)
        row.report_btn.click()
        if deleted:
            host.deleteLater()
        del host, row
        gc.collect()
        time.sleep(0.004)
        QApplication.processEvents()


def test_no_report_about_the_built_in_engine(open_row) -> None:
    assert open_row(engine="internal").report_btn.isHidden()
