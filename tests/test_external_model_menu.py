"""The toolbar's model menu with an external server, and the status line in Settings (external inference plan, C12c)."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

import ui.external_model_menu as menu_module
import ui.views.settings.external_model_row as row_module
from core import app_settings
from core.inference.capabilities import answers_for_another
from core.inference.connections import LMSTUDIO_ID, OLLAMA_ID, ConnectionStore, InferenceConnection
from core.inference.discovery import ListedModel, Loaded
from core.inference.errors import Failure, RequestFailed
from core.settings_store import get_settings_store
from tests.external_engine_bench import ExternalBench
from tests.fixtures.fake_inference_server import FakeInferenceServer
from ui.views.settings.external_model_row import CHOOSE_MODEL, LOADED_MODEL, TYPE_A_NAME, describe

KEYS = (app_settings.KEY_INFERENCE_CONNECTIONS, app_settings.KEY_INFERENCE_ACTIVE_CONNECTION_ID, app_settings.KEY_ENGINE_MODE)
TWO = [ListedModel("qwen3:0.6b"), ListedModel("gemma3:4b"), ListedModel("nomic-embed-text", False)]


@pytest.fixture
def asked(monkeypatch):
    """The server's answer: a list, or an exception. ``held`` keeps it back."""
    state = SimpleNamespace(answer=TWO, servers=[], held=threading.Event(), threads=set())
    state.held.set()

    def list_models(connection, **_options):
        state.servers.append(connection.id)
        state.threads.add(threading.current_thread().name)
        state.held.wait(10)
        if isinstance(state.answer, Exception):
            raise state.answer
        return state.answer

    for module in (menu_module, row_module):
        monkeypatch.setattr(module, "list_models", list_models)
    monkeypatch.setattr(row_module, "what_is_loaded", lambda _connection, **_options: Loaded())
    yield state
    state.held.set()


@pytest.fixture
def window(main_window, asked, monkeypatch, tmp_path):
    def clear() -> None:
        for key in KEYS:
            get_settings_store().remove(key)

    clear()
    monkeypatch.setattr("ui.main_window.get_llm_models_dir", lambda: str(tmp_path))
    main_window.reloads = 0

    def reload_connection() -> None:
        main_window.reloads += 1

    before = main_window._llm_worker
    main_window._llm_worker = SimpleNamespace(reload_connection=reload_connection)
    yield main_window
    assert not main_window.isVisible(), "once shown, it builds pages that later tests expect not to be there"
    main_window._llm_worker = before
    clear()
    main_window.refresh_toolbar_native_model_dropdown("internal")


def _external(window, server: str = OLLAMA_ID, model: str = ""):
    app_settings.set_engine_mode("external")
    ConnectionStore().set_active(server)
    if model:
        ConnectionStore().set_model(server, model)
    window.refresh_toolbar_native_model_dropdown()
    return window.toolbar_native_model_selector


def _wait(ready, timeout: float = 10.0) -> None:
    end = time.monotonic() + timeout
    while not ready():
        assert time.monotonic() < end, "it never came"
        QApplication.processEvents()
        time.sleep(0.005)


def _items(button) -> list:
    entries = button.menu().actions()[0].defaultWidget()
    return [entries.item(i) for i in range(entries.count())]


def _entries(button) -> list[str]:
    return [item.text() for item in _items(button)]


def _open(window, button) -> None:
    """Open the menu and wait for the server's answer."""
    button.menu().aboutToShow.emit()
    _wait(lambda: not any(t.name == "external-models" for t in threading.enumerate()))
    QApplication.processEvents()


def _pick(button, label: str) -> None:
    entries = button.menu().actions()[0].defaultWidget()
    entries.itemClicked.emit(next(i for i in _items(button) if i.text() == label))
    QApplication.processEvents()


# ---------------------------------------------------------------- the toolbar


@pytest.mark.parametrize(("server", "model", "text", "tip"), [
    (LMSTUDIO_ID, "", LOADED_MODEL, "LM Studio: The server answers with the model it has loaded."), (OLLAMA_ID, "", CHOOSE_MODEL, "Ollama: The model that answers."),
    (OLLAMA_ID, "qwen3:0.6b", "qwen3:0.6b", "Ollama: qwen3:0.6b"),
])
def test_the_button_names_the_server_s_model(window, asked, server, model, text, tip) -> None:
    button = _external(window, server, model)
    assert (button.text(), button.toolTip(), button.isEnabled()) == (text, tip, True)
    name = ConnectionStore().active().label
    assert (window._tools_llm_title.text(), window._tools_llm_title.toolTip()) == (name.upper(), f"{name} answers your chats, instead of Qube's own engine.")
    assert window._tools_auto_load_row.isHidden(), "a server loads its models itself"
    assert not window.toolbar_native_model_eject_btn.isEnabled()
    assert asked.servers == [], "nobody is asked before the menu is opened"


def test_the_heading_follows_the_server(window, asked) -> None:
    """The user's own name for it, also one that is too long for the panel, and one that looks like HTML."""
    title, panel = window._tools_llm_title, window.tools_content
    for name, shown in (("Workshop", "WORKSHOP"), ("<b>GPU</b>", "<B>GPU</B>"), ("The very long name of a server in the cellar", None)):
        _external(window, ConnectionStore().add("http://192.168.1.20:8000/v1", label=name).id)
        assert title.text() == shown or shown is None and title.text().startswith("THE VERY LONG") and title.text().endswith("…")
        assert title.toolTip().startswith(name) and title.textFormat() is Qt.TextFormat.PlainText
        assert title.sizeHint().width() <= panel.width() and panel.minimumSizeHint().width() <= panel.width()


@pytest.mark.parametrize("loading", [False, True])
def test_the_heading_is_close_to_its_field(window, asked, loading) -> None:
    """The bar that shows a model loading takes no room of its own."""
    window._set_native_model_progress_loading(loading)
    window.tools_content.layout().activate()
    title, bar, button = (w.geometry() for w in (window._tools_llm_title, window.toolbar_native_model_progress, window.toolbar_native_model_selector))
    window._set_native_model_progress_loading(False)
    assert button.top() - title.bottom() - 1 == 8 and title.bottom() < bar.top() and bar.bottom() < button.top()


def test_picking_a_model(window, asked) -> None:
    button = _external(window)
    _open(window, button)
    assert _entries(button) == ["qwen3:0.6b", "gemma3:4b", TYPE_A_NAME] and asked.threads == {"external-models"}
    assert button.menu().actions()[0].defaultWidget().layoutDirection() is Qt.LayoutDirection.LeftToRight
    _pick(button, "gemma3:4b")
    assert button.text() == "gemma3:4b" == ConnectionStore().active().model and window.reloads == 1


def test_with_the_mouse(window, asked) -> None:
    """Picking one fills the list anew: not while Qt is still at work on the click."""
    button = _external(window)
    for name in ("gemma3:4b", "qwen3:0.6b") * 3:
        button.menu().popup(button.mapToGlobal(button.rect().bottomLeft()))
        _wait(lambda: name in _entries(button))
        entries = button.menu().actions()[0].defaultWidget()
        QTest.mouseClick(entries.viewport(), Qt.MouseButton.LeftButton, pos=entries.visualItemRect(_items(button)[_entries(button).index(name)]).center())
        QApplication.processEvents()
        assert button.text() == name and not button.menu().isVisible()


def test_a_slow_server_doesn_t_hold_the_window_up(window, asked) -> None:
    asked.held.clear()
    button = _external(window, LMSTUDIO_ID, "mine")
    begun = time.monotonic()
    button.menu().aboutToShow.emit()
    assert time.monotonic() - begun < 1 and _entries(button) == [LOADED_MODEL, "mine", "Asking LM Studio…", TYPE_A_NAME]
    assert _items(button)[2].flags() == Qt.ItemFlag.NoItemFlags
    asked.held.set()
    _open(window, button)
    assert _entries(button) == [LOADED_MODEL, "mine", "qwen3:0.6b", "gemma3:4b", TYPE_A_NAME]


def test_the_open_menu_grows_with_the_answer(window, asked) -> None:
    asked.held.clear()
    button = _external(window)
    menu = button.menu()
    menu.popup(button.mapToGlobal(button.rect().bottomLeft()))
    QApplication.processEvents()
    before, questions = menu.height(), len(asked.servers)
    asked.held.set()
    _wait(lambda: len(_entries(button)) == 3)
    QApplication.processEvents()
    entries = menu.actions()[0].defaultWidget()
    assert menu.isVisible() and menu.height() > before and entries.verticalScrollBar().maximum() == 0 and len(asked.servers) == max(questions, 1)
    menu.hide()
    tall = menu.height()
    asked.held.clear()
    ConnectionStore().set_active(LMSTUDIO_ID)
    window.refresh_toolbar_native_model_dropdown()
    menu.popup(button.mapToGlobal(button.rect().bottomLeft()))
    QApplication.processEvents()
    assert len(_entries(button)) == 3 and menu.height() == tall, "as large as its entries, each time"
    menu.hide()
    asked.answer = TWO[1:2]
    asked.held.set()
    _open(window, button)
    menu.popup(button.mapToGlobal(button.rect().bottomLeft()))
    _wait(lambda: len(_entries(button)) == 3)
    menu.hide()


@pytest.mark.parametrize(("answer", "entries"), [
    (RequestFailed(Failure("Unreachable", "no")), ["Ollama didn't answer", TYPE_A_NAME]), (RequestFailed(Failure("BadRequest", "no", status=404)), [TYPE_A_NAME]),
])
def test_a_server_without_a_list(window, asked, answer, entries) -> None:
    asked.answer = answer
    button = _external(window)
    _open(window, button)
    assert _entries(button) == entries


def test_a_typed_name(window, asked, monkeypatch) -> None:
    monkeypatch.setattr(row_module, "PrestigeDialog", lambda *_a, **_o: SimpleNamespace(exec=lambda: True, result_text=" my model "))
    button = _external(window)
    _open(window, button)
    button.menu().actions()[0].defaultWidget().itemClicked.emit(_items(button)[-1])
    assert button.text() == CHOOSE_MODEL, "not the entry's own label"
    QApplication.processEvents()
    assert button.text() == "my model" == ConnectionStore().active().model


def test_the_only_model_a_server_needs(window, asked) -> None:
    asked.answer = TWO[:1]
    button = _external(window)
    _open(window, button)
    assert button.text() == "qwen3:0.6b" == ConnectionStore().active().model and window.reloads == 1


def test_an_answer_that_comes_too_late(window, asked) -> None:
    asked.held.clear()
    button = _external(window)
    button.menu().aboutToShow.emit()
    ConnectionStore().set_active(LMSTUDIO_ID)
    window.refresh_toolbar_native_model_dropdown()
    asked.held.set()
    _wait(lambda: not any(t.name == "external-models" for t in threading.enumerate()))
    QApplication.processEvents()
    assert _entries(button) == [LOADED_MODEL, TYPE_A_NAME], "that was Ollama's list"


def test_back_to_the_built_in_engine(window, asked, tmp_path) -> None:
    """Exactly as it was, with and without models."""
    button = window.toolbar_native_model_selector
    app_settings.set_engine_mode("internal")
    window.refresh_toolbar_native_model_dropdown()
    before = (button.text(), button.toolTip(), button.menu(), button.styleSheet(), button.isEnabled())
    _external(window, model="qwen3:0.6b")
    app_settings.set_engine_mode("internal")
    window.refresh_toolbar_native_model_dropdown()
    assert (button.text(), button.toolTip(), button.menu(), button.styleSheet(), button.isEnabled()) == before
    assert before[:3] == ("Select AI Model", "No local .gguf models found. Click to open Model Manager and download one.", None)
    assert (window._tools_llm_title.text(), window._tools_llm_title.toolTip()) == ("LOCAL LLM", "")
    assert not window._tools_auto_load_row.isHidden()
    (tmp_path / "small.gguf").write_bytes(b"GGUF")
    window.refresh_toolbar_native_model_dropdown()
    assert len(_entries(button)) == 1 and asked.servers == []
    _external(window)
    assert _entries(button)[-1] == TYPE_A_NAME


def test_a_menu_isn_t_made_twice(window, asked) -> None:
    button = _external(window)
    menu = button.menu()
    window.refresh_toolbar_native_model_dropdown()
    assert button.menu() is menu, "it may be open"


def test_a_long_name_stays_inside_the_button(window) -> None:
    name = "hf.co/some-publisher/A-Very-Long-Model-Name-Instruct-2512-GGUF:UD-Q4_K_XL"
    button = _external(window, model=name)
    assert "…" in button.text() and button.toolTip() == f"Ollama: {name}"


def test_settings_and_the_toolbar_agree(window, asked) -> None:
    if window.peek_settings_view() is None:
        window.nav_settings.click()
    settings = window.peek_settings_view()
    settings._ensure_section_built("ai.models")
    settings._populate_engine_selectors()
    before, settings.llm_worker = settings.llm_worker, None
    try:
        button = _external(window)
        settings._sync_provider_label()
        _open(window, button)
        _pick(button, "gemma3:4b")
        assert settings.external_model_row.selector.text() == "gemma3:4b"
        settings.external_model_row._on_picked("qwen3:0.6b")
        assert button.text() == "qwen3:0.6b"
        settings._on_provider_selected(LMSTUDIO_ID)
        ConnectionStore().set_active(LMSTUDIO_ID)
        settings._sync_provider_label()
        assert button.text() == LOADED_MODEL
    finally:
        settings.llm_worker = before


# ---------------------------------------------------------------- the status line


@pytest.mark.parametrize(("connection", "loaded", "facts", "line"), [
    (InferenceConnection("x", "X", "lmstudio", "http://127.0.0.1:9/v1"), Loaded(8192, "gemma"), {},
     "Connected · on this computer · answers with gemma · context window: 8,192 tokens"),
    (InferenceConnection("x", "X", "vllm", "http://192.168.1.2/v1", "m"), Loaded(32768), {"thinks": "marked"},
     "Connected · on your private network · context window: 32,768 tokens · thinks before it answers"),
    (InferenceConnection("x", "X", "vllm", "http://192.168.1.2/v1", "m"), Loaded(), {"thinks": "marked", "thinks_when_asked": True},
     "Connected · on your private network · can think before it answers"),
    (InferenceConnection("x", "X", "openai", "https://8.8.8.8/v1", "m"), Loaded(), {"context_tokens": 4096}, "Connected · on the internet · context window: 4,096 tokens"),
    (InferenceConnection("x", "X", "openai", "https://8.8.8.8/v1", "m", context_tokens=2048), Loaded(4096), {}, "Connected · on the internet · context window: 2,048 tokens"),
    (InferenceConnection("x", "X", "ollama", "http://127.0.0.1:9/v1", "m"), Loaded(0), {}, "Connected · on this computer"),
])
def test_the_status_line(_qube_app, monkeypatch, connection, loaded, facts, line) -> None:
    monkeypatch.setattr(row_module, "what_is_loaded", lambda _connection, **_options: loaded)
    monkeypatch.setattr(ConnectionStore, "capabilities", lambda _self, _connection, model: facts if model in ("m", "gemma") else {})
    assert describe(connection) == line


# ---------------------------------------------------------------- another model than the chosen one


@pytest.mark.parametrize(("server_type", "chosen", "answered", "another"), [
    ("lmstudio", "gemma", "qwen", True), ("llamacpp", "gemma", "qwen", True), ("lmstudio", "", "qwen", False), ("lmstudio", "gemma", "", False),
    ("lmstudio", "google/gemma-3@q4_k_m", "google/gemma-3", False), ("lmstudio", "gemma", "Gemma:2", False), ("llamacpp", "/models/gemma.gguf", "gemma", False),
    ("openai", "team-chat", "qwen", False), ("vllm", "gemma", "qwen", False), ("ollama", "qwen3", "qwen3:latest", False),
])
def test_who_answers_for_another(server_type, chosen, answered, another) -> None:
    assert answers_for_another(InferenceConnection("x", "X", server_type, "http://127.0.0.1:9/v1", chosen), answered) is another


def test_the_chat_says_so_once(_qube_app, tmp_path) -> None:
    with FakeInferenceServer() as server:
        bench = ExternalBench(server, tmp_path)
        bench.reset()
        bench.start_worker()
        bench.connect("lmstudio", "gone")
        turn = bench.ask()
        assert [n["kind"] for n in turn.notices] == ["other_model"] and turn.saved_reply
        assert turn.notices[0]["message"] == ("The server answered with test-model, not with gone, which it doesn't seem to have. "
                                              "You can choose another model in Settings → AI & Models.") and turn.notices[0]["message_id"]
        assert bench.ask().notices == [], "once is enough"
        bench.connect("lmstudio", "test-model")
        assert bench.ask().notices == []
