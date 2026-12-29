"""The first start on a company's computer (external inference plan, C21d; CD63, CD73, CV94)."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from PyQt6.QtWidgets import QApplication

from core import app_settings, bootstrap_model_folder, bootstrap_selection
from core.bootstrap_manifest import BootstrapModelId
from core.inference import connections, locality, secrets
from core.inference.connections import LMSTUDIO_ID, NO_CONNECTION, OLLAMA_ID, ConnectionStore
from core.settings_section_reset import reset_settings_section
from core.settings_store import get_settings_store
from tests.external_engine_bench import ExternalBench
from tests.fixtures.fake_inference_server import FakeInferenceServer, finish, stream, text
from tests.fixtures.made_up_policy import use_policy
from ui.splash_overlay import StartupSplashController
from ui.bootstrap_consent_dialog import BootstrapConsentPanel, _use_text
from ui.bootstrap_feature_prompts import organisations_server_is_ready, show_connections_after_first_start
from ui.views.settings.connection_dialog import delete_message

ID, OTHER = "managed:gpu", "managed:other"
GPU: dict[str, Any] = {"id": "gpu", "label": "Example GPU", "base_url": "https://gpu.example.com/v1", "model": "m"}
SEARCH = {BootstrapModelId.SEARCH_PRESET_BALANCED}
KEYS = (app_settings.KEY_ENGINE_MODE, app_settings.KEY_INFERENCE_CONNECTIONS, app_settings.KEY_INFERENCE_USED_WITHOUT_CHOICE, app_settings.KEY_INFERENCE_ACTIVE_CONNECTION_ID,
        app_settings.KEY_INFERENCE_CONSENTS, bootstrap_selection.KEY_COMPLETED, bootstrap_selection.KEY_SELECTED)


@pytest.fixture
def new(_qube_app: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """An installation that was never started. No test asks a port of this computer."""
    store = get_settings_store()
    before = {key: store.get(key) for key in KEYS if store.contains(key)}
    for key in KEYS:
        store.remove(key)
    secrets.forget(ID)
    monkeypatch.setattr(connections, "is_port_open", lambda _port: pytest.fail("asked a port"))
    yield store
    secrets.forget(ID)
    for key in KEYS:
        store.set(key, before[key], force=True) if key in before else store.remove(key)


def _with_default(monkeypatch: pytest.MonkeyPatch, default: str = "gpu", **more: Any) -> None:
    use_policy(monkeypatch, GPU | more, GPU | {"id": "other", "label": "Other"}, default_connection=default)


# ---------------------------------------------------------------- the engine and the server


def test_a_new_installation_starts_with_the_organisations_server(new: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _with_default(monkeypatch)
    assert app_settings.ensure_engine_mode_initialized() == "external" == app_settings.get_engine_mode()
    assert ConnectionStore().active().id == ID and app_settings.get_inference_active_connection_id() == "", "nobody chose it"
    _with_default(monkeypatch, "other")
    assert ConnectionStore().active().id == OTHER, "so it follows the policy"


def test_without_a_default_it_starts_as_before(new: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    use_policy(monkeypatch, GPU)
    assert app_settings.ensure_engine_mode_initialized() == "internal" and ConnectionStore().active().id == LMSTUDIO_ID


def test_who_uses_the_built_in_engine_stays_there(new: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    app_settings.ensure_engine_mode_initialized()
    new.set(bootstrap_selection.KEY_COMPLETED, True)
    _with_default(monkeypatch)
    assert app_settings.ensure_engine_mode_initialized() == "internal"
    reset_settings_section("ai.models")
    assert not new.contains(app_settings.KEY_ENGINE_MODE) and app_settings.ensure_engine_mode_initialized() == "internal"


@pytest.mark.parametrize(("chosen", "then"), [("", ID), (LMSTUDIO_ID, LMSTUDIO_ID), (OLLAMA_ID, OLLAMA_ID), (OTHER, OTHER), ("managed:gone", ID), ("a-lost-one", NO_CONNECTION.id)])
def test_who_uses_a_server_keeps_the_chosen_one(new: Any, monkeypatch: pytest.MonkeyPatch, chosen: str, then: str) -> None:
    app_settings.set_engine_mode("external")
    if chosen:
        app_settings.set_inference_active_connection_id(chosen)
    _with_default(monkeypatch)
    assert app_settings.ensure_engine_mode_initialized() == "external" and ConnectionStore().active().id == then
    use_policy(monkeypatch)  # the organisation takes it all back
    assert ConnectionStore().active().id == (LMSTUDIO_ID if not chosen else then if then in connections.BUILTINS else NO_CONNECTION.id)


def test_a_server_that_was_used_without_a_choice_is_missed_too(new: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Chats went to the organisation's default. It takes that back: LM Studio, which nobody chose, doesn't get them."""
    app_settings.set_engine_mode("external")
    _with_default(monkeypatch)
    app_settings.set_inference_used_without_choice(ID)
    assert ConnectionStore().active().id == ID
    use_policy(monkeypatch)
    store = ConnectionStore()
    assert store.active().is_none and store.choose_if_none().is_none and "Choose another one" in store.why_none()
    store.set_active(OLLAMA_ID)
    app_settings.set_inference_active_connection_id("")
    assert store.active().id == LMSTUDIO_ID, "it isn't missed any more"


def test_the_first_switch_to_a_server_chooses_nothing_for_good(new: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _with_default(monkeypatch)
    assert ConnectionStore().choose_if_none().id == ID and app_settings.get_inference_active_connection_id() == ""


def test_after_a_deleted_connection_the_default_is_used(new: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    store = ConnectionStore()
    own = store.add("https://own.example.com")
    assert delete_message(own, in_use=True).endswith("Qube goes back to LM Studio.")
    store.set_active(own.id)
    _with_default(monkeypatch)
    assert delete_message(own, in_use=True).endswith("Qube goes back to Example GPU.")
    store.remove(own.id)
    assert store.active().id == ID


# ---------------------------------------------------------------- the window


@pytest.fixture
def open_panel(new: Any, qtbot: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    module = "ui.bootstrap_consent_dialog."
    monkeypatch.setattr(module + "preflight_download", lambda *_a, **_k: (True, ""))
    monkeypatch.setattr(module + "can_proceed_with_selection", lambda *_a, **_k: (True, ""))

    def make() -> SimpleNamespace:
        app_settings.ensure_engine_mode_initialized()
        panel, confirmed = BootstrapConsentPanel(), []
        qtbot.addWidget(panel)
        panel.selection_confirmed.connect(confirmed.append)
        return SimpleNamespace(panel=panel, confirmed=confirmed)

    return make


def test_the_organisations_server_is_the_suggested_choice(open_panel: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _with_default(monkeypatch)
    opened = open_panel()
    button = opened.panel._own_server_btn
    assert button.text() == "Use Example GPU" and button.isDefault() and not opened.panel._download_btn.isDefault()
    assert (button.objectName(), opened.panel._download_btn.objectName()) == ("BootstrapPrimaryBtn", "BootstrapPrimaryBtn")
    assert button.toolTip().startswith("Your chats go to Example GPU. Downloads only the search models (")
    button.click()
    assert opened.confirmed == [SEARCH] and app_settings.get_engine_mode() == "external" and ConnectionStore().active().id == ID


def test_the_models_are_on_a_second_page(open_panel: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _with_default(monkeypatch)
    panel = open_panel().panel
    models = (panel._download_btn, panel._advanced_btn, panel._recommended_btn, panel._list_section, panel._details_panel)
    assert "has set up a server for your chats" in panel._title.text() and "Example GPU" in panel._intro.text()
    assert all(w.isHidden() for w in (*models, panel._back_btn)) and not panel._own_server_btn.isHidden() and not panel._models_btn.isHidden()
    panel._refresh_totals()  # the sizes have come
    assert "has set up a server" in panel._title.text() and "Example GPU" in panel._intro.text()
    panel._models_btn.click()
    assert not any(w.isHidden() for w in (*models, panel._back_btn)) and panel._own_server_btn.isHidden() and panel._download_btn.isDefault()
    assert panel._title.text() == "Recommended configuration" and "Example GPU" not in panel._intro.text()
    panel._advanced_btn.click()
    panel._back_btn.click()
    assert panel._title.text() == "Recommended configuration"
    panel._back_btn.click()
    assert "has set up a server" in panel._title.text() and panel._own_server_btn.isDefault() and panel._download_btn.isHidden()


@pytest.mark.parametrize("wider", [100, 110])
def test_both_pages_fit_into_the_window(new: Any, monkeypatch: pytest.MonkeyPatch, wider: int) -> None:
    """The real window, with the logo on the left. Its height is fixed once it is on screen. ``wider``: other systems have wider
    fonts, in percent."""
    monkeypatch.setattr("workers.bootstrap_metadata_worker.BootstrapMetadataWorker.start", lambda *_a: None)  # it asks the internet for sizes
    heights = []
    for default in ({}, {"default_connection": "gpu"}):
        use_policy(monkeypatch, GPU, **default)
        splash = StartupSplashController(needs_consent=True)
        panel, shell = splash._consent_panel, splash._shell
        shell.show()
        QApplication.processEvents()
        buttons = (panel._back_btn, panel._advanced_btn, panel._recommended_btn, panel._download_btn)
        for button in buttons:
            font = button.font()
            font.setStretch(wider)
            button.setFont(font)
        splash._stabilize_splash_after_show()
        QApplication.processEvents()
        heights.append(shell.height())
        if default:
            text = panel._title.geometry().united(panel._intro.geometry())
            assert abs(text.center().y() - panel._models_btn.y() / 2) < 40, "in the middle, not at the top"
            panel._models_btn.click()
            QApplication.processEvents()
        assert panel._scroll.height() >= 300
        for button in buttons:
            assert button.isHidden() or button.width() >= button.sizeHint().width(), button.text()
        shell.hide()
        shell.deleteLater()
    assert abs(heights[0] - heights[1]) < 60


def test_the_window_without_a_default_is_as_before(open_panel: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    use_policy(monkeypatch, GPU)
    panel = open_panel().panel
    assert panel._own_server_btn.text() == "I use my own server" and panel._download_btn.isDefault() and not panel._own_server_btn.isDefault()
    assert (panel._own_server_btn.objectName(), panel._download_btn.objectName()) == ("BootstrapBulkPill", "BootstrapPrimaryBtn")
    assert panel._own_server_btn.toolTip().endswith("then opens the connection settings.")


def test_the_button_uses_the_server_it_names(open_panel: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """An earlier first start was given up after another choice."""
    app_settings.set_engine_mode("internal")
    app_settings.set_inference_active_connection_id(LMSTUDIO_ID)
    _with_default(monkeypatch)
    open_panel().panel._own_server_btn.click()
    assert ConnectionStore().active().id == ID and app_settings.get_engine_mode() == "external"


@pytest.mark.parametrize(("models", "chosen", "engine"), [
    (SEARCH | {BootstrapModelId.LLM_QWEN35_9B}, "", "internal"), (SEARCH, "", "external"), (SEARCH | {BootstrapModelId.LLM_QWEN35_9B}, OLLAMA_ID, "external"),
])
def test_who_downloads_a_chat_model_uses_it(open_panel: Any, monkeypatch: pytest.MonkeyPatch, models: set, chosen: str, engine: str) -> None:
    _with_default(monkeypatch)
    if chosen:
        app_settings.set_inference_active_connection_id(chosen)
    opened = open_panel()
    monkeypatch.setattr(opened.panel, "_current_selection", lambda: set(models))
    opened.panel._download_btn.click()
    assert opened.confirmed == [models] and app_settings.get_engine_mode() == engine


def test_a_chat_model_beside_an_own_server_changes_no_engine(open_panel: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    app_settings.set_engine_mode("external")
    opened = open_panel()
    monkeypatch.setattr(opened.panel, "_current_selection", lambda: SEARCH | {BootstrapModelId.LLM_QWEN35_9B})
    opened.panel._download_btn.click()
    assert app_settings.get_engine_mode() == "external"


def test_a_long_label_fits_on_the_button() -> None:
    assert _use_text("R&D") == "Use R&&D" and _use_text("x" * 36) == "Use " + "x" * 36
    assert _use_text("x" * 37) == "Use " + "x" * 35 + "…"


# ---------------------------------------------------------------- after it


NO_MODEL = {key: value for key, value in GPU.items() if key != "model"}


@pytest.mark.parametrize(("more", "ready"), [
    ({}, True), (NO_MODEL, False), (NO_MODEL | {"server_type": "vllm"}, False), (NO_MODEL | {"server_type": "llamacpp"}, True),
    ({"auth": {"type": "bearer"}}, False), ({"auth": {"type": "header", "header": "X-Key"}}, False),
    ({"auth": {"type": "bearer", "env_var": "MADE_UP"}}, True), ({"auth": {"type": "token_command", "command": ["x"]}}, True),
])
def test_settings_open_only_when_something_is_missing(new: Any, monkeypatch: pytest.MonkeyPatch, more: dict, ready: bool) -> None:
    use_policy(monkeypatch, more if "id" in more else GPU | more, default_connection="gpu")
    app_settings.ensure_engine_mode_initialized()
    assert organisations_server_is_ready() is ready
    window = MagicMock()
    show_connections_after_first_start(window, True)
    assert window._open_settings_section.called is not ready
    if "auth" in more and not ready:
        monkeypatch.setattr(secrets, "where", lambda _id: secrets.FILE)
        assert organisations_server_is_ready()


def test_another_server_than_the_organisations_is_not_ready(new: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    assert not organisations_server_is_ready()
    _with_default(monkeypatch)
    ConnectionStore().set_active(OTHER)
    assert not organisations_server_is_ready()


def test_the_first_message_goes_to_the_organisations_server(new: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(locality, "_known", {})
    with FakeInferenceServer() as server:
        server.reply = stream(text("Fine."), finish())
        use_policy(monkeypatch, GPU | {"base_url": server.base_url, "server_type": "openai"}, default_connection="gpu")
        assert app_settings.ensure_engine_mode_initialized() == "external"
        bench = ExternalBench(server, tmp_path)
        assert bench.worker.connection.id == ID and bench.ask().saved_reply == "Fine." and len(server.requests) == 1
        assert app_settings.get_inference_used_without_choice() == ID and app_settings.get_inference_active_connection_id() == ""
        use_policy(monkeypatch)  # the organisation takes it back
        bench.worker.reload_connection()
        turn = bench.ask()
        assert turn.saved_reply is None and "isn't available any more" in turn.explained and len(server.requests) == 1


# ---------------------------------------------------------------- the folder with models


def test_the_policys_folder_and_the_variable(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(bootstrap_model_folder.VARIABLE, raising=False)
    assert bootstrap_model_folder.folder() is None
    use_policy(monkeypatch, parts={"bootstrap": {"model_source_dir": str(tmp_path)}})
    assert bootstrap_model_folder.folder() == tmp_path and bootstrap_model_folder.described() == "your organisation's folder with models"
    monkeypatch.setenv(bootstrap_model_folder.VARIABLE, str(tmp_path / "mine"))
    assert bootstrap_model_folder.folder() == tmp_path / "mine" and bootstrap_model_folder.described() == "the folder that QUBE_MODEL_SOURCE_DIR names"
