"""The Think button with an external server (external inference plan, C17b; CD59)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from core import app_settings
from core.inference.connection_check import run_connection_test
from core.inference.connections import LMSTUDIO_ID, ConnectionStore
from core.settings_store import get_settings_store
from tests.external_engine_bench import ExternalBench
from tests.fixtures.fake_inference_server import FakeInferenceServer, finish, reasoning, stream, text

ENGINE = {"loaded": True, "supports_thinking_tokens": True, "ui_display_thinking": True}


@pytest.fixture(scope="module")
def _bench(_qube_app, tmp_path_factory):
    with FakeInferenceServer() as server:
        yield ExternalBench(server, tmp_path_factory.mktemp("button"))


@pytest.fixture
def bench(_bench, main_window, monkeypatch):
    """The real window with a real worker, whose server has the model "m"."""
    _bench.reset()
    view, worker, store = main_window.conversations_view, _bench.worker, get_settings_store()
    keys = (app_settings.KEY_NATIVE_REASONING_DISPLAY, app_settings.KEY_ENGINE_MODE, app_settings.KEY_INFERENCE_CONNECTIONS,
            app_settings.KEY_INFERENCE_ACTIVE_CONNECTION_ID)
    before = {key: store.get(key) for key in keys if store.contains(key)}
    for key in keys:
        store.remove(key)
    app_settings.set_engine_mode("external")
    worker._always_thinks.clear()
    worker.set_active_connection(ConnectionStore().add(_bench.server.base_url, label="My server", server_type="openai", model="m").id)
    monkeypatch.setattr(view, "llm", worker)
    monkeypatch.setattr(main_window, "_llm_worker", worker)
    monkeypatch.setitem(view.workers, "native_engine", SimpleNamespace(get_model_reasoning_telemetry=lambda: dict(ENGINE)))
    monkeypatch.setattr("ui.external_model_menu.ExternalModelMenu.show", lambda _self: None)  # it would ask the server
    _bench.view = view
    view.refresh_think_toggle()
    yield _bench
    worker._always_thinks.clear()
    for key in keys:
        store.set(key, before[key]) if key in before else store.remove(key)
    _bench.connect("lmstudio", "", LMSTUDIO_ID)
    monkeypatch.undo()
    view.refresh_think_toggle()


def learn(bench, model: str = "m", **facts) -> None:
    ConnectionStore().learn(bench.worker.connection, model, **facts)
    bench.view.refresh_think_toggle()


def shown(bench) -> bool:
    return not bench.view.think_btn.isHidden()


def test_never_touched_means_off(bench) -> None:
    learn(bench, thinks="marked")
    assert shown(bench) and bench.view.think_btn.isEnabled() and not bench.view.think_btn.isChecked()
    assert not app_settings.is_think_on()


def test_a_click_is_kept_for_both_engines(bench) -> None:
    learn(bench, thinks="marked")
    bench.view.think_btn.click()
    assert app_settings.is_think_on() and app_settings.get_native_reasoning_display_user_override() is True
    bench.view.refresh_think_toggle()
    assert bench.view.think_btn.isChecked()
    bench.view.think_btn.click()
    assert not app_settings.is_think_on() and not bench.view.think_btn.isChecked()


def test_a_model_that_thinks_only_when_asked(bench) -> None:
    learn(bench, thinks_when_asked=True)
    assert shown(bench) and not bench.view.think_btn.isChecked()


@pytest.mark.parametrize("facts", [{}, {"thinks": "marked", "thinking_off": "stays"}, {"thinking_off": "effort"}])
def test_no_button_without_a_choice(bench, facts) -> None:
    learn(bench, **facts)
    assert not shown(bench) and not bench.view.think_btn.isEnabled()


def test_the_button_goes_when_the_model_always_thinks(bench) -> None:
    """Qube finds that out from a reply, which then ends as every other."""
    learn(bench, thinks="marked")
    bench.server.reply = stream(reasoning("Hm."), text("Fine."), finish())
    turn = bench.ask(think=app_settings.is_think_on())
    assert shown(bench)
    bench.view.on_llm_response_finished(turn.session, turn.final)
    assert not shown(bench)


def test_the_first_reply_that_thinks_brings_the_button(bench) -> None:
    assert not shown(bench)
    fine, thinks = stream(text("Fine."), finish()), stream(reasoning("Hm."), text("Fine."), finish())
    bench.server.reply = lambda handler, body: (fine if "reasoning_effort" in body else thinks)(handler, body)
    assert not app_settings.is_think_on()
    turn = bench.ask(think=app_settings.is_think_on())
    bench.view.on_llm_response_finished(turn.session, turn.final)
    assert shown(bench)


def test_a_report_can_bring_it_too(bench) -> None:
    ConnectionStore().learn(bench.worker.connection, "m", thinks="marked")
    bench.view.on_deep_research_finished({"request_id": "none", "status": "cancelled"})
    assert shown(bench)


def test_another_model_and_another_server(bench, main_window) -> None:
    learn(bench, thinks="marked")
    ConnectionStore().set_model(bench.worker.connection.id, "other")
    main_window.on_external_model_changed()
    assert not shown(bench)
    ConnectionStore().set_model(bench.worker.connection.id, "m")
    main_window.on_external_model_changed()
    assert shown(bench)
    bench.worker.set_active_connection(LMSTUDIO_ID)
    main_window.refresh_toolbar_native_model_dropdown()
    assert not shown(bench)


def test_a_change_in_the_settings_file(bench, main_window) -> None:
    from main import Qube

    learn(bench, thinks="marked")
    host = SimpleNamespace(window=main_window, llm_worker=bench.worker)
    host._refresh_conversations_think_toggle = lambda: Qube._refresh_conversations_think_toggle(host)
    app_settings.set_inference_active_connection_id(LMSTUDIO_ID)
    Qube._on_external_settings_reloaded(host, {app_settings.KEY_INFERENCE_ACTIVE_CONNECTION_ID})
    assert not shown(bench)


def test_the_internal_engine_asks_its_own_model(bench, monkeypatch) -> None:
    """What was learned about a server's model says nothing there, and the other way round."""
    app_settings.set_engine_mode("internal")
    bench.view.refresh_think_toggle()
    assert shown(bench) and bench.view.think_btn.isChecked(), "as its telemetry says"
    monkeypatch.setitem(bench.view.workers, "native_engine", SimpleNamespace(get_model_reasoning_telemetry=lambda: {"loaded": False}))
    learn(bench, thinks="marked")
    assert not shown(bench)
    monkeypatch.setattr(bench.worker, "engine_mode", "internal")
    assert not bench.worker.may_choose_to_think()
    monkeypatch.setattr(bench.worker, "engine_mode", "external")
    app_settings.set_engine_mode("external")
    bench.view.refresh_think_toggle()
    assert shown(bench)


# ---------------------------------------------------------------- without a chosen model (C17d, CV98)


def loads(bench, *models: str) -> None:
    """What LM Studio says that it has loaded."""
    bench.server.pages["/api/v0/models"] = {"data": [{"id": m, "type": "llm", "state": "loaded", "loaded_context_length": 8192} for m in models]}


@pytest.fixture
def unchosen(bench):
    """A connection that leaves the model to its server, which has "m" loaded."""
    loads(bench, "m")
    bench.worker.set_active_connection(ConnectionStore().add(bench.server.base_url, label="Its own", server_type="lmstudio").id)
    bench.view.refresh_think_toggle()
    return bench


def restart(bench) -> None:
    """As much of a new start as the button knows of."""
    bench.worker._server_model = bench.worker._server_window = None
    bench.worker.reload_connection()
    bench.view.refresh_think_toggle()


def test_the_button_is_there_after_a_restart(unchosen) -> None:
    learn(unchosen, thinks="marked")
    assert not shown(unchosen), "nobody has asked yet what is loaded"
    unchosen.ask()
    restart(unchosen)
    before = len(unchosen.server.requests) + len(unchosen.server.page_requests)
    unchosen.view.refresh_think_toggle()
    assert shown(unchosen) and len(unchosen.server.requests) + len(unchosen.server.page_requests) == before
    assert unchosen.worker._external_model_name() == "", "for anything but the button it isn't known"


def test_the_button_is_there_after_a_test(unchosen) -> None:
    unchosen.server.reply = stream(reasoning("Hm."), text("Fine."), finish())
    run_connection_test(unchosen.worker.connection).keep(ConnectionStore())
    unchosen.view.refresh_think_toggle()
    assert shown(unchosen) and unchosen.worker.connection.model == "" and "model" not in app_settings.get_inference_connections()[unchosen.worker.connection.id]


def test_the_next_reply_corrects_it(unchosen) -> None:
    learn(unchosen, thinks="marked")
    unchosen.ask()
    restart(unchosen)
    loads(unchosen, "other")
    unchosen.ask()
    unchosen.view.refresh_think_toggle()
    assert not shown(unchosen)
    restart(unchosen)
    assert not shown(unchosen)
    loads(unchosen)  # it says nothing: the last name stays
    unchosen.ask()
    assert ConnectionStore().loaded_model(unchosen.worker.connection) == "other"


def test_a_model_chosen_since_goes_first(unchosen, main_window) -> None:
    learn(unchosen, thinks="marked")
    unchosen.ask()
    ConnectionStore().set_model(unchosen.worker.connection.id, "chosen")
    main_window.on_external_model_changed()
    assert not shown(unchosen), "nothing is known about this one"


def test_only_for_a_connection_without_a_chosen_model(bench) -> None:
    store, own = ConnectionStore(), bench.worker.connection
    store.learn_loaded(own, "other")
    assert store.loaded_model(own) == "", "the user chose one"
    store.set_model(own.id, "")
    store.learn(own, "m", thinks="marked")
    store.learn_loaded(own, "")
    assert store.loaded_model(own) == ""
    store.learn_loaded(own, "m")
    assert store.loaded_model(own) == "m" and store.capabilities(own, "m") == {"thinks": "marked"}, "beside what is known"
    store.update(own.id, base_url="http://127.0.0.1:9/v1")
    store.learn_loaded(own, "m")
    assert store.loaded_model(own) == "", "another server"


@pytest.mark.parametrize("saved", [None, "m", {"loaded_model": 7}, {"loaded_model": None}])
def test_a_settings_file_that_was_edited_by_hand(bench, saved) -> None:
    own = bench.worker.connection
    app_settings.set_inference_connections({own.id: {"base_url": own.base_url, "learned": saved}})
    assert ConnectionStore().loaded_model(own) == ""
    ConnectionStore().learn_loaded(own, "m")
    assert ConnectionStore().loaded_model(own) == "m"


def test_a_name_that_is_a_file_s_path(bench) -> None:
    bench.server.pages["/v1/models"] = {"data": [{"id": "/srv/someone/m.gguf", "owned_by": "llamacpp", "meta": {"n_ctx": 8192}}]}
    bench.worker.set_active_connection(ConnectionStore().add(bench.server.base_url, server_type="llamacpp").id)
    bench.ask()
    assert ConnectionStore().loaded_model(bench.worker.connection) == "m.gguf", "without what could name a user (CV66)"


def test_drawing_the_button_asks_no_server(bench) -> None:
    learn(bench, thinks="marked")
    assert bench.server.requests == [] and bench.server.page_requests == []


# ---------------------------------------------------------------- what goes to the worker


@pytest.mark.parametrize("on", [None, False, True])
@pytest.mark.parametrize("way", ["typed", "again after a blocked search", "spoken"])
def test_each_way_of_asking_gives_the_wish(bench, main_window, monkeypatch, on, way) -> None:
    from main import Qube

    view, sent, asked = bench.view, [], "What do tomatoes need?"
    if on is not None:
        app_settings.set_native_reasoning_display_enabled(on)
    monkeypatch.setattr(bench.worker, "generate_response", lambda *a, **k: sent.append((a[0], k["think"])))
    monkeypatch.setattr(view, "active_session_id", bench.new_session(), raising=False)
    for name in ("log_user_message", "_sync_telemetry_session_egress", "apply_presence_label"):
        monkeypatch.setattr(view, name, lambda *_a, **_k: None)
    monkeypatch.setattr(view, "_before_send_callback", None)
    monkeypatch.setattr(view, "_llm_in_progress", False)
    monkeypatch.setattr(view, "_voice_turn_active", False, raising=False)
    try:
        if way == "typed":
            view.text_input.setPlainText(asked)
            view._handle_text_submit()
        elif way == "spoken":
            presence = SimpleNamespace(snapshot=lambda: SimpleNamespace(presence_label=""))
            window = SimpleNamespace(conversations_view=view, _presence_service=presence)
            Qube._handle_voice_prompt(SimpleNamespace(window=window, llm_worker=bench.worker, _voice_stt_epoch=1, _before_chat_send=lambda: True), asked, 1)
        else:
            assert view.resubmit_web_search_turn(view.active_session_id, asked)
    finally:
        view._llm_in_progress = view._voice_turn_active = False
        view.set_input_enabled(True)
        view._refresh_send_stop_button()
    assert sent == [(asked, bool(on))]
