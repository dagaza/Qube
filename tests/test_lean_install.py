"""Qube without the helper model (sidecar), and without any local model at all (external inference plan, C15f)."""
from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, call

import pytest

from core import app_settings, bootstrap_download, bootstrap_selection as selection
from core.bootstrap_manifest import BOOTSTRAP_MODELS, BootstrapModelId, format_byte_size
from core.database import DatabaseManager
from core.inference import connections
from core.session_titling import MAX_QUESTION_TITLE_CHARS, title_from_question
from core.settings_store import get_settings_store
from core.sidecar_llm import SidecarLlmClient
from core.sidecar_types import SidecarResult, SidecarTask
from ui.bootstrap_consent_dialog import BootstrapConsentPanel
from ui.bootstrap_feature_prompts import show_connections_after_first_start
from ui.views.settings.handlers.memory import MemoryHandlersMixin
from workers.memory_reflection_worker import REFLECT_INTERVAL_SEC, MemoryReflectionWorker
from workers.sidecar_llm_worker import SidecarLlmWorker

NO_FILE = "/nowhere/helper.gguf"
QUESTION = "What can I plant on a balcony?"


# ---------------------------------------------------------------- titles


@pytest.mark.parametrize("question, title", [
    (QUESTION, "What can I plant on a balcony"),
    ("what can I plant?", "What can I plant"),
    ("Fix this:\n```python\nprint('x')\n```", "Fix this"),
    ("\n\n  \n**Compost** for beginners", "Compost for beginners"),
    ("---\nCompost for beginners", "Compost for beginners"),
    ("Photosynthesis", "Photosynthesis"),
    ("Why me?", "Why me"),
    ("@[file:report.pdf] Summarise the second chapter", "Summarise the second chapter"),
    ("如何种植番茄？", "如何种植番茄？"),
])
def test_the_question_makes_the_title(question, title):
    assert title_from_question(question) == title


@pytest.mark.parametrize("question", ["", "   \n ", "Hi", "Hello!", "Bonjour", "???", "```"])
def test_a_question_that_says_nothing_makes_no_title(question):
    assert title_from_question(question) == ""


@pytest.mark.parametrize("question, title", [
    ("What should I plant on a small balcony that gets sun only in the morning?", "What should I plant on a small balcony that gets…"),
    ("Which vegetables grow without much sunshine in northern countries?", "Which vegetables grow without much sunshine in…"),
    ("Which vegetables grow without much sunshine, considering northern countries?", "Which vegetables grow without much sunshine…"),
])
def test_a_long_question_is_cut_between_words(question, title):
    assert title_from_question(question) == title
    assert len(title) <= MAX_QUESTION_TITLE_CHARS


@pytest.mark.parametrize("question", ["https://example.org/" + "a" * 80, "See https://example.org/" + "a" * 80, "番" * 80])
def test_a_text_without_spaces_is_cut_too(question):
    title = title_from_question(question)
    assert len(title) == MAX_QUESTION_TITLE_CHARS and title.endswith("…")


def test_a_question_of_exactly_the_longest_length_stays_whole():
    question = "A" + " b" * 24 + "c"
    assert len(question) == MAX_QUESTION_TITLE_CHARS and title_from_question(question) == question


@pytest.fixture
def helper(tmp_path, monkeypatch):
    """The real helper worker on a real database, with no model file."""
    monkeypatch.setattr("workers.sidecar_llm_worker.resolve_active_cognition_path", lambda: NO_FILE)
    db = DatabaseManager(str(tmp_path / "chats.db"))
    worker = SidecarLlmWorker(db)
    told = []
    worker.title_generated.connect(lambda sid, title: told.append((sid, title)))
    yield SimpleNamespace(db=db, worker=worker, told=told)
    worker.stop_engine()
    assert worker.wait(5000)


def _titled(helper, question: str, title: str = "New Conversation") -> str:
    sid = helper.db.create_session(title)
    helper.worker.enqueue_title(question, sid, assistant_reply="Herbs.")
    after = threading.Event()  # the queue keeps its order: once this job was refused, the title is through
    helper.worker.enqueue_task(SidecarTask.reflection_label, {}, [], after)
    helper.worker.start()
    assert after.wait(10), "the helper's queue didn't move"
    return (helper.db.get_session(sid) or {})["title"]


def test_a_chat_gets_its_title_without_the_helper(helper, qapp):
    assert _titled(helper, QUESTION) == "What can I plant on a balcony"
    qapp.processEvents()
    assert [title for _sid, title in helper.told] == ["What can I plant on a balcony"]


def test_a_title_the_user_gave_is_kept(helper, qapp):
    assert _titled(helper, QUESTION, title="My garden") == "My garden"
    qapp.processEvents()
    assert helper.told == []


def test_a_greeting_leaves_the_chat_for_the_next_question(helper):
    assert _titled(helper, "Hi") == "New Conversation"


def test_a_helper_that_is_only_reloading_still_makes_the_title_later(helper):
    helper.worker._reloading = True
    assert _titled(helper, QUESTION) == "New Conversation"


# ---------------------------------------------------------------- memory reviews


def _reviewer(llm):
    worker = MemoryReflectionWorker(llm=llm, store=SimpleNamespace(table=object()))
    rows = [{"id": str(i), "source": "qube_memory::context::x", "payload": {"content": f"The user has {i} plants.", "subject": "user"}} for i in range(3)]
    kept = []
    worker._fetch_candidates = lambda _n: rows
    worker._rewrite_memory = lambda cand, payload: kept.append(payload) or True
    return worker, kept


def test_without_the_helper_no_memory_is_doubted(helper):
    helper.worker.start()
    worker, kept = _reviewer(SidecarLlmClient(helper.worker))
    assert worker._run_cycle() == REFLECT_INTERVAL_SEC
    assert kept == []


def test_the_review_stops_at_the_first_memory_the_helper_cannot_answer_for():
    llm = MagicMock(available=False)
    llm.complete.return_value = SidecarResult(ok=False, error="model_not_found")
    worker, kept = _reviewer(llm)
    worker._run_cycle()
    assert llm.complete.call_count == 1 and kept == []


@pytest.mark.parametrize("result, label, flagged", [
    (SidecarResult(ok=True, parsed={"label": "durable_user_fact"}), "durable_user_fact", False),
    (SidecarResult(ok=True, parsed={"label": "transient"}), "transient", True),
    (SidecarResult(ok=False, error="empty_output"), "unclear", True),
])
def test_with_the_helper_reviews_stay_as_they_were(result, label, flagged):
    llm = MagicMock(available=True)
    llm.complete.return_value = result
    worker, kept = _reviewer(llm)
    worker._run_cycle()
    assert [(p["reflection_label"], p["flagged_for_review"]) for p in kept] == [(label, flagged)] * 3


def test_a_memory_without_text_does_not_end_the_review():
    llm = MagicMock(available=True)
    llm.complete.return_value = SidecarResult(ok=True, parsed={"label": "durable_user_fact"})
    worker, kept = _reviewer(llm)
    worker._fetch_candidates(3)[0]["payload"]["content"] = " "
    worker._run_cycle()
    assert len(kept) == 2


# ---------------------------------------------------------------- the memory switch


@pytest.fixture
def switch(monkeypatch):
    """The switch's handler. ``asked`` lists the models it wanted, and ``has`` answers for them."""
    asked, saved, has = [], [], {"helper": False, "search": True}
    handlers = "ui.views.settings.handlers.memory."
    monkeypatch.setattr("ui.bootstrap_feature_prompts.ensure_bootstrap_model_downloaded", lambda *_a, **_k: asked.append("helper") or has["helper"])
    monkeypatch.setattr("ui.bootstrap_feature_prompts.ensure_search_models_for_feature", lambda *_a, **_k: asked.append("search") or has["search"])
    monkeypatch.setattr(handlers + "set_enable_memory_enrichment", saved.append)

    def turn_on(engine: str):
        monkeypatch.setattr(handlers + "get_engine_mode", lambda: engine)
        host = MagicMock()
        MemoryHandlersMixin._on_memory_enrichment_toggled(host, True)
        return host

    return SimpleNamespace(turn_on=turn_on, asked=asked, saved=saved, has=has)


def test_with_a_server_the_memory_switch_does_not_ask_for_the_helper(switch):
    host = switch.turn_on("external")
    assert switch.asked == ["search"] and switch.saved == [True]
    host.memory_enrichment_changed.emit.assert_called_once_with(True)


def test_with_a_server_the_search_models_are_still_needed(switch):
    switch.has["search"] = False
    host = switch.turn_on("external")
    assert switch.saved == []
    host.memory_enrichment_toggle.setChecked.assert_called_once_with(False)


def test_with_the_internal_engine_the_switch_asks_as_before(switch):
    host = switch.turn_on("internal")
    assert switch.asked == ["helper"] and switch.saved == []
    host.memory_enrichment_toggle.setChecked.assert_called_once_with(False)
    switch.has["helper"] = True
    switch.turn_on("internal")
    assert switch.asked == ["helper", "helper", "search"] and switch.saved == [True]


# ---------------------------------------------------------------- the first start


@pytest.fixture
def nothing_chosen(monkeypatch):
    """The first start was answered with "no models", and none is on the disk."""
    store = get_settings_store()
    before = {key: store.get(key, None) for key in (selection.KEY_COMPLETED, selection.KEY_SELECTED)}
    monkeypatch.setattr(bootstrap_download, "infer_installed_selection", lambda: set())
    monkeypatch.setattr(bootstrap_download, "model_is_present", lambda _id: False)
    monkeypatch.setattr("core.winget_validation.is_winget_validation_mode", lambda: False)
    store.set(selection.KEY_COMPLETED, True)
    store.set(selection.KEY_SELECTED, "[]")
    yield
    for key, value in before.items():
        store.remove(key) if value is None else store.set(key, value)


@pytest.mark.parametrize("engine, asks", [("external", False), ("internal", True)])
def test_the_first_start_is_not_repeated_with_a_server(nothing_chosen, monkeypatch, engine, asks):
    monkeypatch.setattr(selection, "get_engine_mode", lambda: engine)
    assert selection.should_show_bootstrap_consent() is asks
    assert selection.should_show_bootstrap_consent() is asks  # and at the start after that


SEARCH_ONLY = {BootstrapModelId.SEARCH_PRESET_BALANCED}


@pytest.fixture
def panel(qtbot, monkeypatch):
    """The first-start screen. Its engine and its connection go into ``told``, not into the settings."""
    module = "ui.bootstrap_consent_dialog."
    told: dict = {"confirmed": [], "engine": [], "picked": 0, "warned": []}

    class Store:
        def choose_if_none(self):
            told["picked"] += 1

    monkeypatch.setattr(module + "set_engine_mode", told["engine"].append)
    monkeypatch.setattr(module + "ConnectionStore", Store)
    monkeypatch.setattr(module + "preflight_download", lambda *_a, **_k: (True, ""))
    monkeypatch.setattr(module + "QMessageBox.warning", lambda _p, title, _m: told["warned"].append(title))
    screen = BootstrapConsentPanel()
    qtbot.addWidget(screen)
    screen.selection_confirmed.connect(told["confirmed"].append)
    screen.told = told
    return screen


@pytest.mark.parametrize("advanced", [False, True])
def test_my_own_server_needs_only_the_search_models(panel, advanced):
    if advanced:
        panel._open_advanced()
    panel._own_server_btn.click()
    assert panel.told["confirmed"] == [SEARCH_ONLY] and panel.selected_models() == SEARCH_ONLY
    assert panel.told["engine"] == ["external"] and panel.told["picked"] == 1


def test_the_button_says_what_it_downloads(panel):
    size = format_byte_size(BOOTSTRAP_MODELS[BootstrapModelId.SEARCH_PRESET_BALANCED].size_bytes)
    assert size in panel._own_server_btn.toolTip() and "connection settings" in panel._own_server_btn.toolTip()


def test_my_own_server_without_room_on_the_disk_changes_nothing(panel, monkeypatch):
    monkeypatch.setattr("ui.bootstrap_consent_dialog.preflight_download", lambda *_a, **_k: (False, "Not enough disk space."))
    panel._own_server_btn.click()
    assert panel.told["warned"] == ["Insufficient disk space"]
    assert (panel.told["confirmed"], panel.told["engine"], panel.told["picked"]) == ([], [], 0)


def test_the_other_way_through_the_first_start_is_unchanged(panel):
    chosen = panel._current_selection()
    panel._download_btn.click()
    assert panel.told["confirmed"] == [chosen] and BootstrapModelId.SIDECAR_QWEN17 in chosen
    assert panel.told["engine"] == [] and panel.told["picked"] == 0


@pytest.mark.parametrize("yes", [False, True])
def test_no_model_at_all_still_asks(panel, monkeypatch, yes):
    monkeypatch.setattr(panel, "_confirm_shell_install", lambda: yes)
    panel._open_advanced()
    panel._deselect_all_visible()
    panel._download_btn.click()
    assert panel.told["confirmed"] == ([set()] if yes else [])


@pytest.mark.parametrize("first_start, engine, opens", [
    (True, "external", True), (True, "internal", False), (False, "external", False),
])
def test_the_connection_settings_open_after_that_first_start_only(monkeypatch, first_start, engine, opens):
    monkeypatch.setattr(app_settings, "get_engine_mode", lambda: engine)
    window = MagicMock()
    show_connections_after_first_start(window, first_start)
    assert window._open_settings_section.call_args_list == ([call("ai.models", anchor="engine")] if opens else [])


@pytest.mark.parametrize("engine, starts", [("internal", True), ("external", False)])
def test_the_tour_of_the_internal_engine_leaves_server_users_alone(monkeypatch, engine, starts):
    from ui import main_window

    monkeypatch.setattr(main_window, "get_engine_mode", lambda: engine)
    monkeypatch.setattr(main_window, "get_onboarding_local_llm_tour_completed", lambda: False)
    window = MagicMock(_active_tour=None)
    main_window.MainWindow._maybe_start_local_llm_onboarding(window)
    assert window._start_tour.called is starts
    main_window.MainWindow.start_local_llm_onboarding_tour(window)  # Settings → Help starts it in any case
    assert window._start_tour.called


@pytest.mark.parametrize("answers, server", [("ollama", "ollama"), ("lmstudio", "lmstudio"), (None, "lmstudio")])
def test_the_server_on_this_computer_that_answers_is_picked(monkeypatch, answers, server):
    ports = {key: c.port for key, c in connections.BUILTINS.items()}
    chosen: list[str] = []
    monkeypatch.setattr(app_settings, "get_inference_active_connection_id", lambda: "")
    monkeypatch.setattr(connections, "is_port_open", lambda port: answers is not None and port == next(p for key, p in ports.items() if answers in key))
    monkeypatch.setattr(connections.ConnectionStore, "set_active", lambda _self, cid: chosen.append(cid))
    monkeypatch.setattr(connections.ConnectionStore, "active", lambda _self: None)
    connections.ConnectionStore().choose_if_none()
    assert len(chosen) == 1 and server in chosen[0]
