"""The window the Settings page's note reads (user-instructions plan, U4b; A15, UV106, UD73), and the worker's own
reads of the loaded model while the engine frees it (U4f; UV106, UV108).

``LLMWorker.active_context_window`` is for other threads than the worker's: it reads the window the engine recorded
when its load finished, never llama.cpp, whose context is gone while a model is being freed. The worker's budget asks
the model itself (``loaded_n_ctx``, ``count_tokens``) from its own thread: the engine takes the model out of ``_llama``
under a lock before freeing it, so those reads see the whole model or None. No model is loaded here.
"""

from __future__ import annotations

import os
import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import core.native_context_cap as context_cap
import workers.native_llama_engine as engine_mod
from core.retrieval_budget import estimate_tokens
from workers.llm_worker import LLMWorker, _turn_token_counter


class _Llama:
    """Stands in for a loaded model. Its window comes from ``n_ctx()``, as llama-cpp-python's does."""

    chat_format = "chatml"
    metadata: dict = {}

    def __init__(self, n_ctx: int, engine=None) -> None:
        self._n_ctx = n_ctx
        self.engine = engine
        self.window_while_freed = "not freed"

    def n_ctx(self) -> int:
        return self._n_ctx

    def close(self) -> None:  # llama-cpp-python frees the context here, before the engine clears _llama
        self.window_while_freed = self.engine.loaded_window() if self.engine else None


class _NoLlama:
    """A model being freed: asking it anything is what crashes Qube."""

    def __getattr__(self, name):
        raise AssertionError(f"llama.cpp was asked for {name} from another thread")


def _engine():
    return engine_mod.NativeLlamaEngine()


def _load(engine, *, llama=None, fail: bool = False, tmp_path) -> list:
    """Run the engine's load on this thread, with a stand-in model and nothing written to the user's folder."""
    path = tmp_path / "model.gguf"
    path.write_bytes(b"")
    seen: list = []
    engine.load_finished.connect(lambda ok, _message: seen.append((ok, engine.loaded_window())))

    def instantiate(self, _llama_class, **_kwargs):
        if fail:
            raise RuntimeError("load failed")
        return llama, 0, llama.n_ctx(), "requested"

    with (
        patch.object(engine_mod, "resolve_internal_model_path", lambda p: p),
        patch.object(context_cap, "cap_native_load_n_ctx", lambda **kw: (kw["requested"], None)),
        patch.object(engine_mod, "missing_gguf_shards", lambda _p: []),
        patch.object(engine_mod, "get_llama_class", lambda: _Llama),
        patch.object(engine_mod, "upsert_profile_from_loaded_model", lambda **_kw: None),
        patch.object(engine_mod.NativeLlamaEngine, "_instantiate_llama", instantiate),
        patch.object(engine_mod.NativeLlamaEngine, "_memory_fit_after_load", lambda self, _p, _n: None),
    ):
        engine._do_load({"path": os.fspath(path), "n_ctx": 3072, "n_gpu_layers": 0})
    return seen


def _status_failing_once_ready(sent: list):
    """The load's status line fails once the model is ready: its last step, after the window was recorded."""

    def emit(message):
        sent.append(message)
        if message.startswith("Native model ready"):
            raise RuntimeError("status line failed")

    return patch.object(engine_mod.NativeLlamaEngine, "status_update", SimpleNamespace(emit=emit))


# -- the engine ------------------------------------------------------------------------------------------------------


def test_no_window_is_recorded_before_a_load() -> None:
    assert _engine().loaded_window() is None


def test_the_window_is_recorded_before_load_finished_is_sent(tmp_path) -> None:
    engine = _engine()
    seen = _load(engine, llama=_Llama(3072), tmp_path=tmp_path)
    assert seen == [(True, 3072)]  # the Settings page reads it in its load_finished slot
    assert engine.loaded_window() == engine.loaded_n_ctx() == 3072


def test_a_failed_load_records_none(tmp_path) -> None:
    engine = _engine()
    engine._loaded_window = 2048  # an earlier model
    seen = _load(engine, fail=True, tmp_path=tmp_path)
    assert seen == [(False, None)]
    assert engine.loaded_window() is None


def test_a_load_that_fails_after_the_window_was_recorded_clears_it(tmp_path) -> None:
    engine = _engine()
    sent: list = []
    with _status_failing_once_ready(sent):
        seen = _load(engine, llama=_Llama(3072), tmp_path=tmp_path)
    assert seen == [(True, 3072), (False, None)]
    assert engine.loaded_window() is None and engine._llama is None
    assert sent[-1] == "Native engine load failed"


def test_an_unload_clears_the_window_before_the_model_is_freed() -> None:
    engine = _engine()
    engine._llama = _Llama(4096, engine)
    engine._loaded_window = 4096
    llama = engine._llama
    engine._do_unload()
    assert llama.window_while_freed is None
    assert engine.loaded_window() is None and engine._llama is None


def test_reading_the_recorded_window_never_asks_llama() -> None:
    engine = _engine()
    engine._llama = _NoLlama()
    engine._loaded_window = 4096
    assert engine.loaded_window() == 4096


# -- the worker ------------------------------------------------------------------------------------------------------


def _worker(engine, *, mode: str = "internal", setting=8192):
    return SimpleNamespace(engine_mode=mode, _native_engine=engine, context_window=setting)


def test_the_loaded_window_comes_first() -> None:
    engine = _engine()
    engine._llama = _NoLlama()
    engine._loaded_window = 2048
    assert LLMWorker.active_context_window(_worker(engine)) == 2048


def test_while_a_model_is_freed_it_is_the_setting() -> None:
    engine = _engine()
    engine._llama = _NoLlama()  # close() has freed the context; _llama isn't cleared yet
    assert LLMWorker.active_context_window(_worker(engine)) == 8192


@pytest.mark.parametrize(
    ("worker", "window"),
    [
        (SimpleNamespace(engine_mode="external", _native_engine=SimpleNamespace(loaded_window=lambda: 2048),
                         context_window=8192), 8192),
        (SimpleNamespace(engine_mode="internal", _native_engine=None, context_window=4096), 4096),
        (SimpleNamespace(engine_mode="internal", _native_engine=SimpleNamespace(), context_window=4096), 4096),
        (SimpleNamespace(engine_mode="internal", _native_engine=None, context_window=0), None),
        (SimpleNamespace(engine_mode="internal", _native_engine=None, context_window="many"), None),
    ],
)
def test_otherwise_the_setting(worker, window) -> None:
    assert LLMWorker.active_context_window(worker) == window


@pytest.mark.parametrize("loaded", [None, 2048, 32768])
def test_it_agrees_with_the_budget_once_a_model_is_loaded(loaded) -> None:
    engine = SimpleNamespace(loaded_n_ctx=lambda: loaded, loaded_window=lambda: loaded)
    worker = _worker(engine)
    assert LLMWorker.active_context_window(worker) == LLMWorker._active_context_window(worker)


# -- the worker's own reads while the engine frees a model (U4f; UV106, UV108) ---------------------------------------


class _FreedLlama:
    """Stands in for a loaded model whose free takes a while. Asking it anything once its free has begun is what
    crashed Qube (llama-cpp-python frees the context, then the model); this stand-in records it instead."""

    def __init__(self, n_ctx: int = 2048) -> None:
        self._n_ctx = n_ctx
        self.freeing = threading.Event()  # set when close() starts
        self.release = threading.Event()  # close() returns once it is set
        self.asked_while_freed: list[str] = []
        self.closed = 0

    def n_ctx(self) -> int:
        if self.freeing.is_set():
            self.asked_while_freed.append("n_ctx")
        return self._n_ctx

    def tokenize(self, data: bytes, add_bos: bool = False, special: bool = True) -> list[int]:
        if self.freeing.is_set():
            self.asked_while_freed.append("tokenize")
        return [0] * max(1, len(data) // 3)  # not the estimate (4 characters a token), so a fallback shows

    def close(self) -> None:
        self.closed += 1
        self.freeing.set()
        assert self.release.wait(5)


class _SlowReadLlama(_FreedLlama):
    """A model whose read, a count or its window, is still running when the unload begins."""

    def __init__(self, slow: str) -> None:
        super().__init__()
        self.slow = slow
        self.reading = threading.Event()
        self.finish_read = threading.Event()

    def _hold(self, name: str) -> None:
        if name == self.slow:
            self.reading.set()
            assert self.finish_read.wait(5)

    def n_ctx(self) -> int:
        self._hold("n_ctx")
        return super().n_ctx()

    def tokenize(self, data: bytes, add_bos: bool = False, special: bool = True) -> list[int]:
        self._hold("tokenize")
        return super().tokenize(data, add_bos, special)


def _loaded(llama) -> engine_mod.NativeLlamaEngine:
    engine = _engine()
    engine._llama = llama
    engine._loaded_window = 2048
    return engine


def _unload_in_thread(engine) -> threading.Thread:
    unload = threading.Thread(target=engine._do_unload, daemon=True)
    unload.start()
    return unload


_TEXT = "Please answer in short paragraphs, in plain words."


def test_reads_from_another_thread_during_an_unload_never_reach_the_model() -> None:
    llama = _FreedLlama()
    engine = _loaded(llama)
    unload = _unload_in_thread(engine)
    assert llama.freeing.wait(5)
    try:
        window, count = engine.loaded_n_ctx(), engine.count_tokens(_TEXT)
    finally:
        llama.release.set()
        unload.join(5)
    assert (window, count) == (None, None)
    assert llama.asked_while_freed == []
    assert llama.closed == 1 and engine._llama is None and not unload.is_alive()


def test_the_worker_falls_back_to_the_setting_and_the_estimate_during_an_unload() -> None:
    llama = _FreedLlama()
    engine = _loaded(llama)
    worker = _worker(engine, setting=8192)
    count = _turn_token_counter(worker)  # built once, before the budget, as a turn does
    assert LLMWorker._active_context_window(worker) == 2048
    assert count(_TEXT) == len(_TEXT) // 3
    unload = _unload_in_thread(engine)
    assert llama.freeing.wait(5)
    try:
        window, tokens = LLMWorker._active_context_window(worker), count(_TEXT)
    finally:
        llama.release.set()
        unload.join(5)
    assert window == 8192  # the setting, as with no model loaded
    assert tokens == estimate_tokens(_TEXT)
    assert llama.asked_while_freed == []


@pytest.mark.parametrize(
    ("slow", "read", "expected"),
    [
        ("tokenize", lambda engine: engine.count_tokens(_TEXT), len(_TEXT) // 3),
        ("n_ctx", lambda engine: engine.loaded_n_ctx(), 2048),
    ],
    ids=["count", "window"],
)
def test_an_unload_waits_for_a_read_in_flight_then_frees_the_model_once(slow, read, expected) -> None:
    llama = _SlowReadLlama(slow)
    engine = _loaded(llama)
    results: list = []
    reader = threading.Thread(target=lambda: results.append(read(engine)), daemon=True)
    reader.start()
    assert llama.reading.wait(5)
    unload = _unload_in_thread(engine)
    try:
        assert not llama.freeing.wait(0.2)  # the read holds the model; the unload waits
        llama.finish_read.set()
        assert llama.freeing.wait(5)
    finally:
        llama.finish_read.set()
        llama.release.set()
        reader.join(5)
        unload.join(5)
    assert results == [expected]  # the read finished with the model it started on
    assert llama.closed == 1 and llama.asked_while_freed == []


def test_a_count_that_fails_leaves_the_model_free_to_unload() -> None:
    llama = _FreedLlama()
    llama.release.set()

    def broken(_data, add_bos=False, special=True):
        raise RuntimeError("tokenizer failed")

    llama.tokenize = broken
    engine = _loaded(llama)
    assert engine.count_tokens(_TEXT) is None
    unload = _unload_in_thread(engine)
    unload.join(5)
    assert not unload.is_alive() and llama.closed == 1 and engine._llama is None


class _CountedLlama(_Llama):
    """A loaded model that counts its frees, and notes whether the engine still offered it while it was freed."""

    def __init__(self, n_ctx: int, engine, *, free_fails: bool = False) -> None:
        super().__init__(n_ctx, engine)
        self.closed = 0
        self.offered_while_freed = None
        self.free_fails = free_fails

    def close(self) -> None:
        self.closed += 1
        self.offered_while_freed = self.engine._llama is self
        super().close()
        if self.free_fails:
            raise RuntimeError("free failed")


def test_a_load_that_fails_after_the_model_was_set_frees_it_once(tmp_path) -> None:
    engine = _engine()
    llama = _CountedLlama(3072, engine)
    with _status_failing_once_ready([]):
        seen = _load(engine, llama=llama, tmp_path=tmp_path)
    assert seen == [(True, 3072), (False, None)]
    assert llama.closed == 1  # freed on the engine's thread, not by whichever thread drops it last
    assert llama.offered_while_freed is False  # taken out of _llama first, as an unload does
    assert engine._llama is None and engine.loaded_n_ctx() is None and engine.count_tokens(_TEXT) is None


def test_a_failed_load_whose_free_fails_still_reports_the_failure(tmp_path) -> None:
    engine = _engine()
    llama = _CountedLlama(3072, engine, free_fails=True)
    with _status_failing_once_ready([]):
        seen = _load(engine, llama=llama, tmp_path=tmp_path)
    assert seen == [(True, 3072), (False, None)]
    assert llama.closed == 1 and engine._llama is None


def test_an_unload_whose_free_fails_still_clears_the_engine() -> None:
    llama = _FreedLlama()

    def broken() -> None:
        llama.closed += 1
        raise RuntimeError("free failed")

    llama.close = broken
    engine = _loaded(llama)
    engine._model_path = "model.gguf"
    engine._do_unload()
    assert llama.closed == 1
    assert engine._llama is None and engine._model_path is None and engine.loaded_window() is None
