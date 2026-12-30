"""What belongs to the built-in engine's model never touches a chat on an external server.

The app has a built-in engine even when a server answers, so here the worker has both. No model is loaded.
"""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PyQt6.QtCore import QCoreApplication
from PyQt6.QtTest import QTest

import workers.llm_worker as llm_worker
import workers.native_llama_engine as engine_mod
from tests.external_engine_bench import QUESTION, ExternalBench, Turn
from tests.fixtures.fake_inference_server import FakeInferenceServer, Pause, finish, stream, text
from tests.fixtures.timers import wait_for_timer


@pytest.fixture
def loading(monkeypatch):
    """Lets the built-in engine's load end; until then it is loading."""
    release = threading.Event()

    def load(self, cmd) -> None:
        release.wait(10)
        self._end_load(cmd, True, "model.gguf")

    monkeypatch.setattr(engine_mod.NativeLlamaEngine, "_do_load", load)
    yield release
    release.set()


@pytest.fixture
def bench(_qube_app, tmp_path, loading, monkeypatch):
    model = tmp_path / "model.gguf"
    model.write_bytes(b"")
    monkeypatch.setattr(llm_worker, "get_internal_model_path", lambda: str(model))
    monkeypatch.setattr(llm_worker, "resolve_internal_model_path", lambda p: p)
    monkeypatch.setattr(llm_worker, "set_llm_context_limit", lambda _v: None)
    monkeypatch.setattr(llm_worker, "persist_engine_mode", lambda _m: None)
    monkeypatch.setattr(llm_worker.LLMWorker, "NATIVE_RELOAD_DELAY_MS", 10)
    with FakeInferenceServer() as server:
        made = ExternalBench(server, tmp_path)
        made.reset()
        engine = made.worker._native_engine = engine_mod.NativeLlamaEngine()
        engine.start()
        made.waiting = []
        made.worker.native_reload_waiting.connect(made.waiting.append)
        yield made
        loading.set()
        made.worker.wait(5000)
        engine._stop.set()
        engine.wait(5000)


def test_a_new_context_limit_leaves_a_servers_reply_and_the_built_in_engine_alone(bench) -> None:
    worker = bench.worker
    bench.server.reply = stream(text("One "), Pause(0.5), text("two "), text("three."), finish())
    turn = bench._turn = Turn(bench.new_session())
    worker.generate_response(QUESTION, turn.session)
    assert bench.server.wait_for_requests(1)
    worker.set_context_window(worker.context_window - 1024)  # on the window's thread, as in the app
    QTest.qWait(100)
    assert worker.isRunning()
    assert worker.wait(10_000)
    QCoreApplication.processEvents()  # the end of the turn reaches the worker
    QTest.qWait(50)
    assert turn.shown == "One two three."
    assert bench.waiting == []
    assert worker._native_engine.load_request() is None


def test_a_server_answers_at_once_while_the_built_in_model_still_loads(bench) -> None:
    worker = bench.worker
    worker.engine_mode = "internal"
    worker.refresh_native_model_from_settings()
    assert not worker._native_engine.loads_over()
    connection = worker.connection
    worker.set_engine_mode("external")  # the running load can't be interrupted
    worker.connection = connection
    bench.server.reply = stream(text("Here."), finish())
    started = time.monotonic()
    turn = bench.ask()
    assert turn.shown == "Here."
    assert time.monotonic() - started < 3


def test_a_reload_that_waited_is_forgotten_with_the_switch_to_a_server(bench, monkeypatch) -> None:
    worker = bench.worker
    worker.engine_mode = "internal"
    monkeypatch.setattr(worker, "isRunning", lambda: True)
    monkeypatch.setattr(worker, "cancel_generation", MagicMock())
    worker.set_context_window(worker.context_window - 1024)
    wait_for_timer(worker._native_reload_timer)
    assert bench.waiting == [True]
    worker.set_engine_mode("external")
    assert bench.waiting == [True, False]
    monkeypatch.undo()
    worker.finished.emit()
    assert worker._native_engine.load_request() is None


@pytest.mark.parametrize("when", ["before the load says that it starts", "after", "after it was announced"])
def test_the_window_says_nothing_about_a_local_load_once_a_server_answers(main_window, monkeypatch, when) -> None:
    worker = SimpleNamespace(
        engine_mode="internal", _notify_native_hardware_reload=True, native_load_before_reload=None
    )
    monkeypatch.setattr(main_window, "_llm_worker", worker)
    interval = main_window._native_load_notice_timer.interval()
    main_window._native_load_notice_timer.setInterval(20)
    try:
        if when.startswith("after"):
            main_window._on_native_engine_status_update("Loading native model…")
            if when == "after it was announced":
                wait_for_timer(main_window._native_load_notice_timer)
                assert not main_window.conversations_view.composer_model_status.isHidden()
                assert len(main_window.notification_center._toasts) == 1
            worker.engine_mode = "external"
            if when == "after it was announced":
                main_window.refresh_toolbar_native_model_dropdown("external")  # Settings tells the window
        else:
            worker.engine_mode = "external"
            main_window._on_native_engine_status_update("Loading native model…")
        wait_for_timer(main_window._native_load_notice_timer)
        assert main_window.conversations_view.composer_model_status.isHidden()
        assert main_window.notification_center._toasts == []
    finally:
        main_window._set_native_model_progress_loading(False)
        main_window._native_model_loading = False
        main_window._native_load_notice_timer.setInterval(interval)
        main_window.refresh_toolbar_native_model_dropdown()
        for toast in list(main_window.notification_center._toasts):
            main_window.notification_center._remove_toast(toast)
