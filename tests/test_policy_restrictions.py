"""The engine and the user's own servers, where an organisation decides (external inference plan, C22b; CD15, CD76)."""
from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import pytest
from PyQt6.QtWidgets import QApplication, QLabel, QPushButton, QWidget

from core import app_settings, bootstrap_selection, capabilities, policy
from core.bootstrap_manifest import MAIN_LLM_GROUP, BootstrapModelId
from core.inference import locality
from core.inference.client import InferenceClient
from core.inference.connections import LMSTUDIO_ID, NO_CONNECTION, OLLAMA_ID, AddressRefused, ConnectionStore
from core.inference.errors import RequestFailed
from core.inference.report import connection_report
from core.policy import restrictions
from core.settings_store import get_settings_store
from tests.fixtures.fake_inference_server import FakeInferenceServer
from tests.fixtures.made_up_policy import use_policy
from tests.test_inference_provider_choice import _bench, _start, app, bench, open_ports  # noqa: F401 - fixtures
from ui import bootstrap_feature_prompts as prompts
from ui.bootstrap_consent_dialog import BootstrapConsentDialog, BootstrapConsentPanel, _defaults
from ui.onboarding import local_llm_setup_tour
from ui.views.settings.connection_dialog import INTRO_TEXT, ConnectionDialog
from ui.views.settings.handlers.ai_models import ENGINE_TIP, provider_choices
from ui.views.settings.policy_notice import PolicyNotice, policy_license_notice, policy_text, sync_policy_notice
from ui.views.settings.sections import help as help_section

GPU: dict[str, Any] = {"id": "gpu", "label": "Example GPU", "base_url": "https://gpu.example.com/v1", "model": "m"}
ID = "managed:gpu"
KEYS = (app_settings.KEY_ENGINE_MODE, app_settings.KEY_INFERENCE_CONNECTIONS, app_settings.KEY_INFERENCE_USED_WITHOUT_CHOICE, app_settings.KEY_INFERENCE_ACTIVE_CONNECTION_ID,
        app_settings.KEY_INFERENCE_CONSENTS, bootstrap_selection.KEY_COMPLETED, bootstrap_selection.KEY_SELECTED)
NOT_ENFORCED = "Your organisation's restrictions need a Qube Team license. They are not enforced on this device."
TIMEOUTS = (5.0, 5.0)


@pytest.fixture
def team(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Whether there is a Team licence. There is one at first."""
    def have(licensed: bool) -> None:
        monkeypatch.setattr(capabilities, "has_feature", lambda feature: licensed)

    have(True)
    return have


@pytest.fixture
def saved(_qube_app: Any, team: Any) -> Any:
    """The settings, empty before and after."""
    store = get_settings_store()
    before = {key: store.get(key) for key in KEYS if store.contains(key)}
    for key in KEYS:
        store.remove(key)
    yield store
    for key in KEYS:
        store.set(key, before[key], force=True) if key in before else store.remove(key)


# ---------------------------------------------------------------- which restrictions count


@pytest.mark.parametrize(("inference", "needs"), [
    ({}, False), ({"engine": "any", "allow_user_connections": True, "require_tls": False, "egress_record": False}, False), ({"allow_http_hosts": ["a.example.com"]}, False),
    ({"engine": "internal"}, True), ({"allow_user_connections": False}, True), ({"require_tls": True}, True), ({"egress_record": True}, True),
    ({"allowed_base_urls": []}, True),
])
def test_only_restrictions_need_a_licence(saved: Any, team: Any, monkeypatch: pytest.MonkeyPatch, inference: dict, needs: bool) -> None:
    use_policy(monkeypatch, **inference)
    assert restrictions.wanted() is needs and not restrictions.lacks_license()
    team(False)
    assert restrictions.lacks_license() is needs and (NOT_ENFORCED in policy_text(policy.state())) is needs


def test_without_a_policy_no_licence_is_read(saved: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(capabilities, "has_feature", lambda _feature: pytest.fail("read the licence"))
    assert app_settings.get_engine_mode() == "internal" and ConnectionStore().active().id == LMSTUDIO_ID
    assert not restrictions.lacks_license() and restrictions.described() == [] and restrictions.why_not(own=True, url="http://a.example.com/v1") == ""


def test_each_has_its_own_feature(saved: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(capabilities, "has_feature", lambda feature: feature == "policy.external_server_allowlist")
    use_policy(monkeypatch, engine="internal", allow_user_connections=False, allowed_base_urls=[])
    assert restrictions.engine() == "" and restrictions.own_connections() and restrictions.lacks_license()


def test_the_log_and_the_report_say_whether_they_count(saved: Any, team: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    use_policy(monkeypatch, engine="external")
    policy.log_state()
    assert "restrictions" not in caplog.text and "Restrictions of the policy: enforced\n" in connection_report(ConnectionStore().active())
    team(False)
    policy.log_state()
    assert "restrictions need a Team license" in caplog.text and "Restrictions of the policy: not enforced without a Team license\n" in connection_report(ConnectionStore().active())
    use_policy(monkeypatch)
    assert "Restrictions" not in connection_report(ConnectionStore().active())


# ---------------------------------------------------------------- the engine


@pytest.mark.parametrize("chosen", ["", "internal", "external"])
@pytest.mark.parametrize("only", ["internal", "external"])
def test_the_policys_engine_counts_whatever_the_settings_say(saved: Any, team: Any, monkeypatch: pytest.MonkeyPatch, only: str, chosen: str) -> None:
    if chosen:
        app_settings.set_engine_mode(chosen)
    use_policy(monkeypatch, engine=only)
    assert app_settings.get_engine_mode() == only
    for tried in ("internal", "external"):
        app_settings.set_engine_mode(tried)
        assert app_settings.get_engine_mode() == only
    team(False)
    assert app_settings.get_engine_mode() == (chosen or "internal"), "the user's choice is still there"


def test_a_new_installation(saved: Any, team: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    use_policy(monkeypatch, GPU, default_connection="gpu", engine="internal")
    assert app_settings.ensure_engine_mode_initialized() == "internal"
    saved.remove(app_settings.KEY_ENGINE_MODE)
    use_policy(monkeypatch, engine="external")
    assert app_settings.ensure_engine_mode_initialized() == "external"


@pytest.mark.parametrize(("only", "other"), [("internal", "external"), ("external", "internal")])
def test_the_worker_stays_with_the_policys_engine(bench: Any, team: Any, monkeypatch: pytest.MonkeyPatch, only: str, other: str) -> None:  # noqa: F811
    app_settings.set_engine_mode(other)
    use_policy(monkeypatch, engine=only)
    worker = bench.worker
    worker.engine_mode = only
    worker.set_engine_mode(other)
    assert worker.engine_mode == only


# ---------------------------------------------------------------- the user's own servers


def _own(url: str = "https://own.example.net/v1") -> str:
    own = ConnectionStore().add(url, label="My server", model="m")
    ConnectionStore().set_active(own.id)
    return own.id


@pytest.mark.parametrize(("default", "then"), [({}, NO_CONNECTION.id), ({"default_connection": "gpu"}, ID)])
def test_own_servers_are_put_aside_and_come_back(saved: Any, team: Any, monkeypatch: pytest.MonkeyPatch, default: dict, then: str) -> None:
    own, store = _own(), ConnectionStore()
    kept = app_settings.get_inference_connections()
    use_policy(monkeypatch, GPU, allow_user_connections=False, **default)
    assert store.active().id == then and store.find(own) is None and [c.id for c in store.all()] == [ID, LMSTUDIO_ID, OLLAMA_ID]
    assert not any("My server" in label for label, _id in provider_choices())
    with pytest.raises(AddressRefused, match="Example Ltd has switched off connections of your own"):
        store.add("https://another.example.net/v1")
    for change in (store.set_active, lambda i: store.set_model(i, "x"), lambda i: store.update(i, label="x")):
        with pytest.raises(KeyError):
            change(own)
    assert app_settings.get_inference_connections() == kept and app_settings.get_inference_active_connection_id() == own
    team(False)
    assert store.active().id == own and store.find(own).label == "My server"


def test_the_ones_that_come_with_qube_stay(saved: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    use_policy(monkeypatch, allow_user_connections=False)
    assert ConnectionStore().set_active(OLLAMA_ID).id == OLLAMA_ID and restrictions.why_not(own=False, url="http://127.0.0.1:1234/v1") == ""


# ---------------------------------------------------------------- nothing is sent, whoever asks


@pytest.mark.parametrize("user_data", [True, False])
@pytest.mark.parametrize(("inference", "why"), [
    ({"engine": "internal"}, "Example Ltd allows only the built-in engine."),
    ({"allow_user_connections": False}, "Example Ltd has switched off connections of your own. Choose another one in Settings → AI & Models."),
])
def test_no_request_leaves(saved: Any, team: Any, monkeypatch: pytest.MonkeyPatch, inference: dict, why: str, user_data: bool) -> None:
    """Also for one that somebody still holds from before."""
    monkeypatch.setattr(locality, "_known", {})
    with FakeInferenceServer() as server:
        held = ConnectionStore().find(_own(server.base_url))
        assert held.own
        client = InferenceClient()
        use_policy(monkeypatch, **inference)
        asks = [
            lambda: client.may_ask(held),
            lambda: client.complete(held, {"messages": []}, timeouts=TIMEOUTS, user_data=user_data),
            lambda: client.get_json(held, held.base_url + "/models", timeouts=TIMEOUTS, user_data=user_data),
        ]
        for ask in asks:
            with pytest.raises(RequestFailed) as failed:
                ask()
            assert failed.value.failure.kind == "NotAllowed" and str(failed.value.failure.message) == f"Nothing was sent to My server. {why}"
        assert server.connections == 0, "not even a page was asked for"
        team(False)
        client.may_ask(held)


# ---------------------------------------------------------------- Settings


def _apply(app: Any, *keys: str) -> None:  # noqa: F811
    """What the settings window does after somebody has changed the settings file."""
    for section in ("advanced", "general", "ai.models"):
        app.settings._ensure_section_built(section)
    app.settings._on_settings_editor_applied(set(keys))


def _policy_starts(app: Any) -> None:  # noqa: F811
    app.settings._sync_pro_features_after_license_change()  # it follows a licence that was entered, imported or removed


@pytest.mark.parametrize(("only", "label", "other"), [("external", "External Server", "internal"), ("internal", "Internal Engine (native)", "external")])
def test_the_engine_can_not_be_chosen(app: Any, team: Any, monkeypatch: pytest.MonkeyPatch, only: str, label: str, other: str) -> None:  # noqa: F811
    app.settings.engine_mode_changed.emit(other)
    app.settings._ensure_section_built("help")
    team(False)
    use_policy(monkeypatch, engine=only)
    notice = PolicyNotice("", warns=False, is_dark=True)
    monkeypatch.setattr(app.settings, "policy_notice_label", notice)
    _policy_starts(app)
    button, tour = app.settings.engine_selector, app.settings.replay_local_llm_tour_btn
    assert notice.text().endswith(NOT_ENFORCED) and notice.warns and tour.isEnabled()
    assert button.isEnabled() and app.llm_worker.engine_mode == other and button.toolTip() == ENGINE_TIP
    team(True)  # the user has entered a Team licence
    _policy_starts(app)
    assert not button.isEnabled() and button.text() == label and app.llm_worker.engine_mode == only
    assert button.toolTip() == f"Example Ltd allows only this: {label}."
    assert "switched off" in notice.text() and NOT_ENFORCED not in notice.text() and not notice.warns and tour.isEnabled() is (only == "internal")
    assert app.settings.provider_selector.isEnabled() is (only == "external")
    # the settings file, while Qube runs
    get_settings_store().set(app_settings.KEY_ENGINE_MODE, other, force=True)
    _apply(app, app_settings.KEY_ENGINE_MODE)
    assert app.llm_worker.engine_mode == only and button.text() == label and not button.isEnabled()
    app.settings.engine_mode_changed.emit(other)
    assert app.llm_worker.engine_mode == only
    team(False)  # and removed it again
    _policy_starts(app)
    assert button.isEnabled() and app.llm_worker.engine_mode == other and button.toolTip() == ENGINE_TIP


def test_the_license_page_says_what_is_missing(saved: Any, team: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    host = SimpleNamespace()
    assert policy_license_notice(host, is_dark=True) is None and vars(host) == {}
    use_policy(monkeypatch, engine="external")
    team(False)
    notice = policy_license_notice(host, is_dark=True)
    assert notice.warns and notice.text() == NOT_ENFORCED and not notice.isHidden()
    for has in (True, False):
        team(has)
        sync_policy_notice(host)
        assert notice.isHidden() is has


def test_the_page_when_qube_starts_with_the_policy(app: Any, team: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    use_policy(monkeypatch, engine="internal")
    app.settings._engine_selectors_populated = False
    app.settings._populate_engine_selectors()
    assert not app.settings.engine_selector.isEnabled()
    monkeypatch.undo()
    app.settings._sync_allowed_engine()
    assert app.settings.engine_selector.isEnabled()


def test_an_own_server_in_the_settings_file(app: Any, team: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    use_policy(monkeypatch, GPU, default_connection="gpu", allow_user_connections=False)
    entry = {"made-up": {"label": "My server", "base_url": "https://own.example.net/v1", "model": "m"}}
    app_settings.set_inference_connections(entry)
    app_settings.set_inference_active_connection_id("made-up")
    _apply(app, app_settings.KEY_INFERENCE_CONNECTIONS, app_settings.KEY_INFERENCE_ACTIVE_CONNECTION_ID)
    assert app.llm_worker.connection.id == ID and "Example GPU" in app.settings.provider_selector.text()
    team(False)
    _policy_starts(app)
    assert app.llm_worker.connection.id == "made-up" and "My server" in app.settings.provider_selector.text()
    team(True)
    _policy_starts(app)
    assert app.llm_worker.connection.id == ID


def test_another_licence_changes_nothing_without_restrictions(app: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    told: list[Any] = []
    app.settings.external_settings_reloaded.connect(told.append)
    try:
        _policy_starts(app)
        use_policy(monkeypatch, GPU)
        _policy_starts(app)
        assert told == []
    finally:
        app.settings.external_settings_reloaded.disconnect(told.append)


@pytest.mark.parametrize(("inference", "lines"), [
    ({"engine": "external"}, ["Chats go to a server. The built-in engine is switched off."]),
    ({"engine": "internal", "allow_user_connections": False}, ["Chats stay on this computer, with the built-in engine. Servers are switched off."]),
    ({"allow_user_connections": False}, ["Connections of your own are switched off. Those that you had stay saved."]),
    ({}, []),
])
def test_the_notice_names_them(saved: Any, monkeypatch: pytest.MonkeyPatch, inference: dict, lines: list) -> None:
    use_policy(monkeypatch, **inference)
    assert policy_text(policy.state()).split("\n")[1:] == [f"•  {line}" for line in lines]


@pytest.mark.parametrize("allowed", [True, False])
def test_the_window_for_connections(saved: Any, qtbot: Any, monkeypatch: pytest.MonkeyPatch, allowed: bool) -> None:
    _own()
    use_policy(monkeypatch, GPU, allow_user_connections=allowed)
    dialog = ConnectionDialog(None, is_dark=True)
    qtbot.addWidget(dialog)
    names = [dialog.connection_list.item(i).text() for i in range(dialog.connection_list.count())]
    assert dialog.new_btn.isEnabled() is allowed and any("My server" in name for name in names) is allowed
    assert dialog._intro.text() == (INTRO_TEXT if allowed else "Example Ltd has switched off connections of your own. "
                                    "Those that you had stay saved, and can be used again when that ends.")


def test_the_tour_of_the_built_in_engine(saved: Any, team: Any, qtbot: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    host = QWidget()
    qtbot.addWidget(host)
    help_section.sync_local_llm_tour(host)  # the page isn't built yet
    host.replay_local_llm_tour_btn = QPushButton(host)
    for only, enabled in (("external", False), ("internal", True), ("any", True)):
        use_policy(monkeypatch, engine=only)
        help_section.sync_local_llm_tour(host)
        assert host.replay_local_llm_tour_btn.isEnabled() is enabled
        assert ("switched off the built-in engine" in host.replay_local_llm_tour_btn.toolTip()) is not enabled


def test_no_advice_to_use_the_engine_that_is_switched_off(app: Any, team: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """The line under the engine tells how to get at the built-in engine's settings."""
    hint = app.settings._ai_external_engine_hint
    app.settings.engine_mode_changed.emit("external")
    team(False)
    use_policy(monkeypatch, engine="external")
    _policy_starts(app)
    assert not hint.isHidden() and "Switch AI Engine to Internal" in hint.text()
    team(True)
    _policy_starts(app)
    assert hint.isHidden()
    app.settings.engine_mode_changed.emit("external")
    assert hint.isHidden(), "also after the engine is set again"
    team(False)
    _policy_starts(app)
    assert not hint.isHidden()


@pytest.mark.parametrize("only", ["any", "internal"])
def test_no_server_is_offered_where_none_may_be_used(saved: Any, team: Any, qtbot: Any, monkeypatch: pytest.MonkeyPatch, only: str) -> None:
    asked: list[str] = []

    class Dialog:
        def __init__(self, _parent: Any, _title: str, body: str, **_options: Any) -> None:
            asked.append(body)

        def exec(self) -> bool:
            return False

    use_policy(monkeypatch, engine=only)
    monkeypatch.setattr(prompts, "main_llm_model_available", lambda: False)
    monkeypatch.setattr(prompts, "PrestigeDialog", Dialog)
    parent = QWidget()
    qtbot.addWidget(parent)
    assert not prompts.ensure_main_llm_for_chat(parent)
    monkeypatch.setattr(local_llm_setup_tour, "OnboardingTour", lambda *args, **options: (args, options))
    built = repr(local_llm_setup_tour.build_local_llm_setup_tour(QWidget()))
    offered = only == "any"
    assert "Open Model Manager" in asked[0] and ("server" in asked[0]) is offered
    assert ("external server" in built.lower()) is offered and ("Example Ltd chose the Internal Engine." in built) is not offered


# ---------------------------------------------------------------- the first start


@pytest.fixture
def open_panel(saved: Any, qtbot: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    def make() -> BootstrapConsentPanel:
        app_settings.ensure_engine_mode_initialized()
        panel = BootstrapConsentPanel()
        qtbot.addWidget(panel)
        return panel

    return make


def test_the_first_start_with_only_servers(open_panel: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    use_policy(monkeypatch, engine="external")
    panel = open_panel()
    for show in (panel._apply_recommended_preset, panel._apply_advanced_defaults, panel._select_all_visible):
        show()
        panel._rebuild_model_list(persist_first=False)
        assert not MAIN_LLM_GROUP & (set(panel._visible_model_ids()) | panel._current_selection() | set(panel._checkboxes))
        assert BootstrapModelId.SEARCH_PRESET_BALANCED in panel._visible_model_ids()
    assert not MAIN_LLM_GROUP & _defaults(advanced=False), "else the window says that a model was left out for want of space"
    assert panel._main_llm_hint.isHidden() and not panel._own_server_btn.parentWidget().isHidden()


def test_the_suggested_button_still_looks_like_one(saved: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Shown too early, before it has its name, it keeps the look of the others."""
    monkeypatch.setattr("workers.bootstrap_metadata_worker.BootstrapMetadataWorker.start", lambda *_a: None)  # it asks the internet for sizes
    looks = []
    for default, label in (({}, "Download && Continue"), ({"default_connection": "gpu"}, "Use Example GPU")):
        use_policy(monkeypatch, GPU, engine="external", **default)
        dialog = BootstrapConsentDialog()
        dialog.show()
        QApplication.processEvents()
        [button] = [b for b in dialog.findChildren(QPushButton, "BootstrapPrimaryBtn") if b.isVisible()]
        assert button.text() == label
        looks.append(button.grab().toImage().pixelColor(button.width() // 2, 4).name())
        dialog.close()
        dialog.deleteLater()
    assert looks[0] == looks[1]


def test_the_first_start_with_only_the_built_in_engine(open_panel: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    use_policy(monkeypatch, GPU, default_connection="gpu", engine="internal")
    panel = open_panel()
    assert MAIN_LLM_GROUP & set(panel._visible_model_ids()) and panel._download_btn.isDefault() and not panel._main_llm_hint.isHidden()
    assert panel._own_server_btn.parentWidget().isHidden() and app_settings.get_engine_mode() == "internal"


def test_the_first_start_without_a_licence_is_as_before(open_panel: Any, team: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    team(False)
    use_policy(monkeypatch, engine="external")
    panel = open_panel()
    assert MAIN_LLM_GROUP & set(panel._visible_model_ids()) and not panel._main_llm_hint.isHidden() and app_settings.get_engine_mode() == "internal"
