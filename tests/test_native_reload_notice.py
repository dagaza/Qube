"""How the user learns that the model loads again, and what a running or new reply does meanwhile.

A reload for a changed setting waits for the running reply. A load that takes longer than a moment is told at the message
field and, for a changed setting, in one notification that goes from waiting to reloading to reloaded. A message sent
while the model loads waits for it. No model is loaded here.
"""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QSlider, QVBoxLayout, QWidget

import workers.llm_worker as llm_worker
import workers.native_llama_engine as engine_mod
from core.notification_types import (
    native_model_reload_waits_event,
    native_model_reloaded_from_settings_event,
    native_model_reloading_event,
)
from tests.fixtures.timers import wait_for_timer
from ui.components.app_notifications import AppNotificationCenter

BEFORE = ("/models/gemma.gguf", 10, 32000, 4)
AFTER = ("/models/gemma.gguf", 10, 16384, 4)


# -- the engine: when a load is over -----------------------------------------------------------------------------------


@pytest.fixture
def engine(monkeypatch):
    """An engine whose loads take until ``release`` allows one."""
    release = threading.Semaphore(0)
    ended: list[tuple[str, bool]] = []

    def load(self, cmd) -> None:
        release.acquire(timeout=5)
        self._end_load(cmd, True, cmd["path"])
        ended.append((cmd["path"], self.loads_over()))

    monkeypatch.setattr(engine_mod.NativeLlamaEngine, "_do_load", load)
    made = engine_mod.NativeLlamaEngine()
    made.release, made.ended = release, ended
    made.start()
    yield made
    made._stop.set()
    release.release(5)
    made.wait(3000)


def _until(condition, seconds: float = 3) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.01)
    return False


def test_a_reply_waits_for_the_newest_load(engine) -> None:
    engine.load_model("a", 0, 4096, 1)
    assert _until(lambda: (engine._active_cmd or {}).get("path") == "a")
    engine.load_model("b", 0, 4096, 1)
    waited: list[bool] = []
    waiting = threading.Thread(target=lambda: waited.append(engine.wait_until_loaded(lambda: False)))
    waiting.start()
    engine.release.release()
    assert _until(lambda: engine.ended == [("a", False)])  # whoever hears of it knows that another one follows
    time.sleep(0.15)
    assert waited == []
    engine.release.release()
    waiting.join(3)
    assert waited == [True]
    assert engine.ended[-1] == ("b", True)


def test_stop_ends_the_wait_for_a_load(engine) -> None:
    engine.load_model("a", 0, 4096, 1)
    assert engine.wait_until_loaded(lambda: True) is False


def test_nothing_to_wait_for_without_a_load_or_after_an_eject(engine) -> None:
    assert engine.wait_until_loaded(lambda: False)
    engine.load_model("a", 0, 4096, 1)
    engine.unload_model()
    assert engine.wait_until_loaded(lambda: False)


# -- the worker --------------------------------------------------------------------------------------------------------


@pytest.fixture
def worker(_qube_app, monkeypatch, tmp_path):
    model = tmp_path / "gemma.gguf"
    model.write_bytes(b"")
    monkeypatch.setattr(llm_worker, "get_internal_model_path", lambda: str(model))
    monkeypatch.setattr(llm_worker, "resolve_internal_model_path", lambda p: p)
    monkeypatch.setattr(llm_worker, "get_internal_n_gpu_layers", lambda: 10)
    monkeypatch.setattr(llm_worker, "get_internal_n_threads", lambda: 4)
    monkeypatch.setattr(llm_worker, "set_llm_context_limit", lambda _v: None)
    monkeypatch.setattr(llm_worker, "persist_engine_mode", lambda _m: None)
    monkeypatch.setattr(llm_worker.LLMWorker, "NATIVE_RELOAD_DELAY_MS", 10)
    db = MagicMock()
    db.get_rag_triggers.return_value = []
    made = llm_worker.LLMWorker(MagicMock(), MagicMock(), db, native_engine=engine_mod.NativeLlamaEngine())
    made.engine_mode = "internal"
    made.context_window = 32000
    made.refresh_native_model_from_settings()
    made.loads = []
    monkeypatch.setattr(made._native_engine, "load_model", lambda *settings: made.loads.append(settings[2]))
    made.replying = True
    monkeypatch.setattr(made, "isRunning", lambda: made.replying)
    made.cancel_generation = MagicMock()
    made.told = []
    made.native_reload_waiting.connect(made.told.append)
    yield made
    made._native_reload_timer.stop()


def test_a_reload_waits_for_the_running_reply(worker) -> None:
    worker.set_context_window(16384)
    wait_for_timer(worker._native_reload_timer)
    assert worker.told == [True]
    assert worker.loads == []
    worker.set_context_window(8192)  # changed again: still one notification
    wait_for_timer(worker._native_reload_timer)
    assert worker.told == [True]
    worker.replying = False
    worker.finished.emit()
    assert worker.loads == [8192]
    worker.cancel_generation.assert_not_called()
    assert worker.native_load_before_reload[2] == 32000
    worker.finished.emit()
    assert worker.loads == [8192]


def test_nothing_waits_any_more_when_the_value_is_back(worker) -> None:
    worker.set_context_window(16384)
    wait_for_timer(worker._native_reload_timer)
    worker.set_context_window(32000)
    wait_for_timer(worker._native_reload_timer)
    assert worker.told == [True, False]
    worker.replying = False
    worker.finished.emit()
    assert worker.loads == []


@pytest.mark.parametrize("ending", ["another model", "eject", "external"])
def test_nothing_waits_any_more_when_the_model_changes(worker, ending) -> None:
    worker.set_context_window(16384)
    wait_for_timer(worker._native_reload_timer)
    if ending == "another model":
        worker.refresh_native_model_from_settings()
    elif ending == "eject":
        worker.eject_loaded_native_model()
    else:
        worker.set_engine_mode("external")
    assert worker.told == [True, False]
    loads = list(worker.loads)
    worker.replying = False
    worker.finished.emit()
    assert worker.loads == loads == ([16384] if ending == "another model" else [])


def test_the_next_message_comes_after_a_waiting_reload(worker, monkeypatch) -> None:
    monkeypatch.setattr(worker, "start", lambda: None)
    worker.set_context_window(16384)
    wait_for_timer(worker._native_reload_timer)
    worker.replying = False
    worker.generate_response("Hello", "s1")  # before the end of the last reply got through
    assert worker.loads == [16384]


def test_a_turn_stopped_while_the_model_loads_ends_at_once(worker, monkeypatch) -> None:
    worker._native_engine._loads_over.clear()
    worker._cancel_requested = True
    worker.session_id, worker.prompt, worker._persist_content = "s1", "Hello", "Hello"
    bounded = MagicMock()
    monkeypatch.setattr(worker, "_bound_session_history", bounded)
    assert worker._execute_llm_turn() == ""
    worker.db.add_message.assert_called_once_with("s1", "user", "Hello")  # the message stays in the chat
    bounded.assert_not_called()


# -- the texts ---------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("before", "after", "words"),
    [
        (BEFORE, AFTER, "gemma.gguf loads again with a context limit of 16,384."),
        (BEFORE, ("/models/gemma.gguf", 1, 32000, 8), "with 1 GPU layer and 8 CPU threads."),
        (None, AFTER, "with your new settings."),
    ],
)
def test_the_notification_names_what_changed(before, after, words) -> None:
    assert words in native_model_reloading_event(before, after).body


def test_the_three_notifications_take_each_others_place() -> None:
    events = (
        native_model_reload_waits_event(),
        native_model_reloading_event(BEFORE, AFTER),
        native_model_reloaded_from_settings_event(model_name="gemma.gguf"),
    )
    assert len({event.dedupe_key for event in events}) == 1
    assert [event.auto_dismiss_ms > 0 for event in events] == [False, False, True]


# -- the window --------------------------------------------------------------------------------------------------------


@pytest.fixture
def window(main_window, monkeypatch):
    main_window._native_load_notice_timer.setInterval(30)
    worker = SimpleNamespace(_notify_native_hardware_reload=True, native_load_before_reload=BEFORE)
    engine = MagicMock(over=True, _gpu_offload_reduction=None, _load_fallback_label="requested")
    engine.load_request.return_value = AFTER
    engine.loads_over.side_effect = lambda: engine.over
    monkeypatch.setattr(main_window, "_llm_worker", worker)
    monkeypatch.setattr(main_window, "_native_engine", engine)
    monkeypatch.setattr(main_window, "emit_notification", lambda _event: None)  # held back, as while Qube is in front
    monkeypatch.setattr(main_window, "refresh_toolbar_native_model_dropdown", lambda: None)
    yield main_window
    main_window._set_native_model_progress_loading(False)
    main_window._native_model_loading = main_window._native_model_unloading = False
    main_window._native_load_notice_timer.setInterval(1000)
    for toast in list(main_window.notification_center._toasts):
        main_window.notification_center._remove_toast(toast)


def _titles(window) -> list[str]:
    return [toast._title.text() for toast in window.notification_center._toasts]


def _line(window) -> str:
    label = window.conversations_view.composer_model_status
    return "" if label.isHidden() else label.text()


def test_one_notification_from_waiting_to_reloaded(window) -> None:
    window._on_native_reload_waiting(True)
    assert _titles(window) == ["The model reloads after this reply"]
    for status in ("Unloading native model…", "Native model unloaded", "Loading native model…"):
        window._on_native_engine_status_update(status)
    assert _titles(window) == ["The model reloads after this reply"]
    wait_for_timer(window._native_load_notice_timer)
    assert _titles(window) == ["Reloading the model"]
    assert "Loading the model" in _line(window)
    window._on_native_model_load_finished_ui(True, "gemma.gguf")
    assert _titles(window) == ["Model reloaded"]
    assert _line(window) == ""


def test_a_quick_load_is_not_announced(window) -> None:
    window._on_native_engine_status_update("Loading native model…")
    window._on_native_model_load_finished_ui(True, "gemma.gguf")
    wait_for_timer(window._native_load_notice_timer)
    assert _titles(window) == []
    assert _line(window) == ""


def test_another_model_is_told_at_the_message_field_only(window) -> None:
    window._llm_worker._notify_native_hardware_reload = False
    window._on_native_engine_status_update("Loading native model…")
    wait_for_timer(window._native_load_notice_timer)
    assert "Loading the model" in _line(window)
    assert _titles(window) == []


def test_the_end_of_an_older_load_is_not_the_end(window) -> None:
    window._on_native_engine_status_update("Loading native model…")
    wait_for_timer(window._native_load_notice_timer)
    window._native_engine.over = False
    window._on_native_model_load_finished_ui(True, "gemma.gguf")
    assert _titles(window) == ["Reloading the model"]
    assert window._llm_worker._notify_native_hardware_reload
    window._native_engine.over = True
    window._on_native_model_load_finished_ui(True, "gemma.gguf")
    assert _titles(window) == ["Model reloaded"]


def test_a_warning_after_the_load_takes_the_place_of_the_notification(window) -> None:
    window._on_native_engine_status_update("Loading native model…")
    wait_for_timer(window._native_load_notice_timer)
    window._native_engine._gpu_offload_reduction = object()  # its own notification says that the model is loaded
    window._on_native_model_load_finished_ui(True, "gemma.gguf")
    assert _titles(window) == []


def test_a_closed_notification_does_not_come_back(window) -> None:
    window._on_native_engine_status_update("Loading native model…")
    wait_for_timer(window._native_load_notice_timer)
    window.notification_center._toasts[0]._close_btn.click()
    window._on_native_model_load_finished_ui(True, "gemma.gguf")
    assert _titles(window) == []


def test_switched_off_notifications_stay_off(window, monkeypatch) -> None:
    import core.app_settings as settings

    monkeypatch.setattr(settings, "get_notifications_enabled", lambda: False)
    window._on_native_reload_waiting(True)
    assert _titles(window) == []


# -- the keyboard ------------------------------------------------------------------------------------------------------


def test_a_slider_keeps_the_arrow_keys(_qube_app) -> None:
    host = QWidget()
    host.resize(800, 600)
    slider = QSlider(Qt.Orientation.Horizontal)
    QVBoxLayout(host).addWidget(slider)
    center = AppNotificationCenter(host)
    host.show()
    host.activateWindow()
    slider.setFocus()
    center.show_notification(native_model_reloading_event(BEFORE, AFTER).to_app_request())
    QTest.qWait(100)
    assert slider.hasFocus()
    QTest.keyClick(slider, Qt.Key.Key_Right)
    assert slider.value() == 1
    host.close()
    host.deleteLater()
