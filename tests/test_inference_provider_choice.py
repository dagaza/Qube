"""The choice between LM Studio and Ollama is saved, applied and shown (external inference plan, C3; CV2, CD36)."""
from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

import core.inference.connections as connections
from core import app_settings
from core.inference.connections import BUILTINS, LMSTUDIO_ID, OLLAMA_ID, ConnectionStore
from core.inference.discovery import Loaded
from core.settings_section_reset import reset_settings_section
from core.settings_store import get_settings_store
from tests.external_engine_bench import ExternalBench
from tests.fixtures.fake_inference_server import FakeInferenceServer
from ui.views.settings.external_model_row import CHOOSE_MODEL, LOADED_MODEL

KEYS = (app_settings.KEY_INFERENCE_CONNECTIONS, app_settings.KEY_INFERENCE_ACTIVE_CONNECTION_ID, app_settings.KEY_ENGINE_MODE)
MODELS = {LMSTUDIO_ID: LOADED_MODEL, OLLAMA_ID: CHOOSE_MODEL}  # when none is chosen
LABELS = {LMSTUDIO_ID: "LM Studio (Port 1234)", OLLAMA_ID: "Ollama (Port 11434)"}


@pytest.fixture(scope="module")
def _bench(_qube_app, tmp_path_factory):
    with FakeInferenceServer() as server:
        yield ExternalBench(server, tmp_path_factory.mktemp("choice"))


@pytest.fixture
def open_ports(monkeypatch):
    """Which servers answer; no test looks at this computer's own."""
    ports: set[int] = set()
    monkeypatch.setattr(connections, "is_port_open", ports.__contains__)
    return ports


@pytest.fixture
def bench(_bench, open_ports):
    def clear():
        for key in KEYS:
            get_settings_store().remove(key)

    clear()
    _bench.reset()
    yield _bench
    clear()


def _start(bench, mode: str):
    app_settings.set_engine_mode(mode)
    bench.start_worker()
    bench.worker.engine_mode = mode
    return bench.worker


def test_the_choice_holds_after_a_restart(bench, monkeypatch) -> None:
    monkeypatch.setitem(BUILTINS, OLLAMA_ID, replace(BUILTINS[OLLAMA_ID], base_url=bench.server.base_url))
    ConnectionStore().set_model(OLLAMA_ID, "test-model")
    _start(bench, "external").set_active_connection(OLLAMA_ID)
    _start(bench, "external")
    assert bench.ask().saved_reply == "Hello there."
    assert [r.body["model"] for r in bench.server.requests] == ["test-model"]


def test_who_used_the_external_engine_before_stays_on_lm_studio(bench, open_ports) -> None:
    open_ports.add(11434)
    worker = _start(bench, "external")
    worker.set_engine_mode("external")  # chosen again in the menu
    assert worker.connection.id == LMSTUDIO_ID and app_settings.get_inference_active_connection_id() == ""


@pytest.mark.parametrize(
    ("answering", "found"),
    [({1234}, LMSTUDIO_ID), ({11434}, OLLAMA_ID), ({1234, 11434}, LMSTUDIO_ID), (set(), LMSTUDIO_ID)],
)
def test_the_first_switch_to_external_saves_what_it_finds(bench, open_ports, answering, found) -> None:
    open_ports |= answering
    worker = _start(bench, "internal")
    worker.set_engine_mode("external")
    assert worker.connection.id == found == app_settings.get_inference_active_connection_id()
    open_ports.clear()
    open_ports |= {1234, 11434} - answering
    worker.set_engine_mode("internal")
    worker.set_engine_mode("external")
    assert worker.connection.id == found, "looked at once only"


def test_the_built_in_engine_never_looks_for_servers(bench, monkeypatch) -> None:
    monkeypatch.setattr(connections, "is_port_open", lambda _port: pytest.fail("looked for a server"))
    _start(bench, "internal").set_engine_mode("internal")
    assert app_settings.get_inference_active_connection_id() == ""


# ---------------------------------------------------------------- settings.json, the page's reset, and the label


@pytest.fixture
def app(bench, main_window, monkeypatch):
    """What main.py connects: the worker, the settings page and the two handlers."""
    from main import Qube

    monkeypatch.setattr("ui.views.settings.external_model_row.list_models", lambda _connection: [])
    monkeypatch.setattr("ui.views.settings.external_model_row.what_is_loaded", lambda _connection, **_options: Loaded())
    if main_window.peek_settings_view() is None:
        main_window.nav_settings.click()
    settings = main_window.peek_settings_view()
    settings._ensure_section_built("ai.models")
    before, settings.llm_worker = settings.llm_worker, _start(bench, "internal")
    settings._engine_selectors_populated = False
    settings._populate_engine_selectors()
    host = SimpleNamespace(window=main_window, llm_worker=bench.worker, _refresh_conversations_think_toggle=lambda: None)
    host._on_engine_mode_changed = lambda mode: Qube._on_engine_mode_changed(host, mode)
    host._on_external_settings_reloaded = lambda keys: Qube._on_external_settings_reloaded(host, keys)
    settings.engine_mode_changed.connect(host._on_engine_mode_changed)
    settings.external_settings_reloaded.connect(host._on_external_settings_reloaded)
    host.settings = settings
    yield host
    settings.engine_mode_changed.disconnect(host._on_engine_mode_changed)
    settings.external_settings_reloaded.disconnect(host._on_external_settings_reloaded)
    settings.llm_worker = before


def _pick(button, label: str) -> None:
    """Click an entry of a settings menu."""
    entries = button.menu().actions()[0].defaultWidget()
    entries.itemClicked.emit(next(entries.item(i) for i in range(entries.count()) if entries.item(i).text() == label))


def _assert_agree(app, connection_id: str) -> None:
    assert app.llm_worker.connection.id == connection_id
    assert app.settings.provider_selector.text() == LABELS[connection_id]
    assert app.settings.external_model_row.selector.text() == MODELS[connection_id]


def _edit_settings_file(app, connection: str, engine: str | None = None) -> None:
    app_settings.set_inference_active_connection_id(connection)
    changed = {app_settings.KEY_INFERENCE_ACTIVE_CONNECTION_ID}
    if engine:
        app_settings.set_engine_mode(engine)
        changed.add(app_settings.KEY_ENGINE_MODE)
    app.settings._on_settings_editor_applied(changed)


def test_the_label_never_follows_the_ports(app, open_ports) -> None:
    open_ports.add(11434)
    app.settings._engine_selectors_populated = False
    app.settings._populate_engine_selectors()
    _assert_agree(app, LMSTUDIO_ID)


def test_a_provider_picked_in_the_menu(app) -> None:
    _pick(app.settings.provider_selector, LABELS[OLLAMA_ID])
    _assert_agree(app, OLLAMA_ID)
    assert app_settings.get_inference_active_connection_id() == OLLAMA_ID
    _pick(app.settings.provider_selector, LABELS[LMSTUDIO_ID])
    _assert_agree(app, LMSTUDIO_ID)
    assert app_settings.get_inference_active_connection_id() == LMSTUDIO_ID


def test_a_connection_of_the_user_s_own_in_the_menu(app) -> None:
    long = "A gateway with quite a long name for the whole department " * 2
    own = ConnectionStore().add("https://models.example.test", label=long, model="m")
    menu = app.settings.provider_selector
    menu.menu().aboutToShow.emit()  # it wasn't there when the menu was built
    _pick(menu, f"{own.label} (models.example.test)")
    assert app.llm_worker.connection.id == own.id and menu.text() == f"{own.label} (models.example.test)" and menu.maximumWidth() == 420
    ConnectionStore().remove(own.id)
    app.settings._sync_provider_label()
    assert menu.text() == LABELS[LMSTUDIO_ID] and menu.maximumWidth() < 420


def test_the_first_switch_in_the_menu_shows_what_it_found(app, open_ports) -> None:
    open_ports.add(11434)
    _pick(app.settings.engine_selector, "External Server")
    _assert_agree(app, OLLAMA_ID)
    assert app.settings.provider_selector.isEnabled()


def test_an_edit_of_the_settings_file(app, open_ports) -> None:
    open_ports.add(1234)
    _edit_settings_file(app, engine="external", connection=OLLAMA_ID)
    _assert_agree(app, OLLAMA_ID)
    _edit_settings_file(app, connection="")
    _assert_agree(app, LMSTUDIO_ID)


def test_a_model_named_in_the_settings_file(app) -> None:
    app.llm_worker.set_active_connection(OLLAMA_ID)
    ConnectionStore().set_model(OLLAMA_ID, "some-model")
    app.settings._on_settings_editor_applied({app_settings.KEY_INFERENCE_CONNECTIONS})
    assert app.llm_worker.connection.model == "some-model"


def test_a_reset_of_the_page(app) -> None:
    app.llm_worker.set_engine_mode("external")
    app.llm_worker.set_active_connection(OLLAMA_ID)
    changed = set(reset_settings_section("ai.models"))
    app.settings._apply_section_defaults_to_ui("ai.models")
    app.settings.external_settings_reloaded.emit(changed)
    _assert_agree(app, LMSTUDIO_ID)
    assert app.llm_worker.engine_mode == "internal"
