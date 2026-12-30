"""When a changed context limit, GPU offload or thread count reloads the built-in engine's model.

Once per change: not for a half-typed number, not for each step of an arrow or a slider, and not when the value is back
where it was. No model is loaded here; the engine's thread isn't started, and the tests read its queue.
"""
from __future__ import annotations

import queue
from unittest.mock import MagicMock

import pytest
from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtGui import QFocusEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

import workers.llm_worker as llm_worker
import workers.native_llama_engine as engine_mod
from tests.fixtures.timers import wait_for_timer
from ui.views.settings.handlers.ai_models import AiModelsHandlersMixin

DELAY_MS = 30


def _loads(engine) -> list[int]:
    """Take every queued job; the context size of each load."""
    sizes = []
    while True:
        try:
            job = engine._cmd_queue.get(timeout=0.01)
        except queue.Empty:
            return sizes
        if job["op"] == "load":
            sizes.append(job["n_ctx"])


@pytest.fixture
def hardware(monkeypatch, tmp_path) -> dict:
    """The saved model, GPU layers and threads."""
    model = tmp_path / "model.gguf"
    model.write_bytes(b"")
    values = {"path": str(model), "gpu": 10, "threads": 4}
    monkeypatch.setattr(llm_worker, "get_internal_model_path", lambda: values["path"])
    monkeypatch.setattr(llm_worker, "resolve_internal_model_path", lambda p: p)
    monkeypatch.setattr(llm_worker, "get_internal_n_gpu_layers", lambda: values["gpu"])
    monkeypatch.setattr(llm_worker, "get_internal_n_threads", lambda: values["threads"])
    monkeypatch.setattr(llm_worker, "set_llm_context_limit", lambda v: values.__setitem__("context", v))
    return values


@pytest.fixture
def worker(_qube_app, hardware, monkeypatch):
    monkeypatch.setattr(llm_worker.LLMWorker, "NATIVE_RELOAD_DELAY_MS", DELAY_MS)
    db = MagicMock()
    db.get_rag_triggers.return_value = []
    made = llm_worker.LLMWorker(MagicMock(), MagicMock(), db, native_engine=engine_mod.NativeLlamaEngine())
    made.engine_mode = "internal"
    made.context_window = 32000
    made.refresh_native_model_from_settings()
    assert _loads(made._native_engine) == [32000]
    yield made
    made._native_reload_timer.stop()


# -- the fields --------------------------------------------------------------------------------------------------------


@pytest.fixture(params=["tools panel", "settings"])
def context_field(request, main_window):
    if request.param == "tools panel":
        spin = main_window.ctx_spin
    else:
        spin = main_window.settings_view.llm_ctx_spin
    spin.blockSignals(True)
    spin.setValue(32000)
    spin.blockSignals(False)
    seen: list[int] = []
    spin.valueChanged.connect(seen.append)
    yield spin, seen
    spin.valueChanged.disconnect(seen.append)


@pytest.mark.parametrize("number", ["8192", "16384", "128000"])
def test_a_typed_context_limit_counts_once_it_is_entered(context_field, number) -> None:
    spin, seen = context_field
    spin.selectAll()
    QTest.keyClicks(spin, number)
    assert seen == []
    QTest.keyClick(spin, Qt.Key.Key_Return)
    assert seen == [int(number)]


def test_leaving_the_field_enters_the_number(context_field) -> None:
    spin, seen = context_field
    spin.selectAll()
    QTest.keyClicks(spin, "16384")
    QApplication.sendEvent(spin, QFocusEvent(QEvent.Type.FocusOut, Qt.FocusReason.MouseFocusReason))
    assert seen == [16384]


# -- the reload --------------------------------------------------------------------------------------------------------


def test_many_steps_reload_once_with_the_last_value(worker, hardware) -> None:
    for value in range(32256, 34048 + 1, 256):  # a held arrow
        worker.set_context_window(value)
    assert _loads(worker._native_engine) == []
    assert hardware["context"] == 34048  # saved at once, so a restart keeps it
    wait_for_timer(worker._native_reload_timer)
    assert _loads(worker._native_engine) == [34048]
    wait_for_timer(worker._native_reload_timer)
    assert _loads(worker._native_engine) == []


def test_a_value_back_where_it_was_reloads_nothing(worker) -> None:
    worker.refresh_native_model_from_settings = MagicMock()  # it would also stop a running reply
    worker.set_context_window(40000)
    worker.set_context_window(32000)
    wait_for_timer(worker._native_reload_timer)
    worker.refresh_native_model_from_settings.assert_not_called()


def test_a_value_back_where_it_was_after_a_reload_loads_again(worker) -> None:
    worker.set_context_window(40000)
    wait_for_timer(worker._native_reload_timer)
    worker.set_context_window(32000)
    wait_for_timer(worker._native_reload_timer)
    assert _loads(worker._native_engine) == [32000]  # it replaced the queued 40000


def test_a_message_sent_before_the_reload_gets_the_new_window(worker, monkeypatch) -> None:
    monkeypatch.setattr(worker, "start", lambda: None)
    worker.set_context_window(16384)
    worker.generate_response("Hello", "s1")
    assert _loads(worker._native_engine) == [16384]
    wait_for_timer(worker._native_reload_timer)  # no second load, which would stop the reply
    assert _loads(worker._native_engine) == []


@pytest.mark.parametrize("ending", ["eject", "external"])
def test_no_reload_after_the_model_was_let_go(worker, ending, monkeypatch) -> None:
    monkeypatch.setattr(llm_worker, "persist_engine_mode", lambda _m: None)
    worker.set_context_window(16384)
    if ending == "eject":
        worker.eject_loaded_native_model()
    else:
        worker.set_engine_mode("external")
    wait_for_timer(worker._native_reload_timer)
    assert _loads(worker._native_engine) == []


def test_another_load_takes_the_place_of_a_waiting_reload(worker) -> None:
    worker.set_context_window(16384)
    worker.refresh_native_model_from_settings()  # another model was picked, say
    assert _loads(worker._native_engine) == [16384]
    wait_for_timer(worker._native_reload_timer)
    assert _loads(worker._native_engine) == []


def test_an_external_server_reloads_nothing(worker) -> None:
    worker.engine_mode = "external"
    worker.set_context_window(16384)
    assert not worker._native_reload_timer.isActive()


@pytest.mark.parametrize("slider", ["gpu", "threads"])
def test_a_dragged_slider_reloads_once(worker, hardware, slider, monkeypatch) -> None:
    import ui.views.settings.handlers.ai_models as handlers

    monkeypatch.setattr(handlers, "set_internal_n_gpu_layers", lambda v: hardware.__setitem__("gpu", v))
    monkeypatch.setattr(handlers, "set_internal_n_threads", lambda v: hardware.__setitem__("threads", v))
    view = MagicMock()
    view.workers = {"llm": worker}
    view._on_native_gpu_layers_changed = lambda v: AiModelsHandlersMixin._on_native_gpu_layers_changed(view, v)
    name = "_on_gpu_layers_slider_changed" if slider == "gpu" else "_on_cpu_threads_slider_changed"
    for position in (5, 6, 7, 8):
        getattr(AiModelsHandlersMixin, name)(view, position)
    assert _loads(worker._native_engine) == []
    wait_for_timer(worker._native_reload_timer)
    assert _loads(worker._native_engine) == [32000]
    assert hardware[slider] == 8


# -- what the engine remembers -----------------------------------------------------------------------------------------


def test_the_engine_forgets_a_request_that_left_no_model() -> None:
    engine = engine_mod.NativeLlamaEngine()
    settings = ("model.gguf", 10, 4096, 4)
    engine.load_model(*settings)
    assert engine.has_load_request(*settings)
    assert not engine.has_load_request("model.gguf", 10, 8192, 4)
    job = engine._cmd_queue.get(timeout=0.01)
    engine.load_model("model.gguf", 10, 8192, 4)
    engine._forget_failed_load(job)  # the older one failed; the newer one still waits
    assert engine.has_load_request("model.gguf", 10, 8192, 4)
    engine._forget_failed_load(engine._cmd_queue.get(timeout=0.01))
    assert not engine.has_load_request("model.gguf", 10, 8192, 4)
    engine.load_model(*settings)
    engine.unload_model()
    assert not engine.has_load_request(*settings)
