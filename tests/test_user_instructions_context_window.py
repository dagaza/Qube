"""The window the Settings page's note reads (user-instructions plan, U4b; A15, UV106, UD73).

``LLMWorker.active_context_window`` is for other threads than the worker's: it reads the window the engine recorded
when its load finished, never llama.cpp, whose context is gone while a model is being freed. No model is loaded here.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import core.native_context_cap as context_cap
import workers.native_llama_engine as engine_mod
from workers.llm_worker import LLMWorker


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

    def fail(self, *_args, **_kwargs):
        raise RuntimeError("queue closed")

    with patch.object(engine_mod.NativeLlamaEngine, "_stamp_enqueue_meta", fail):
        seen = _load(engine, llama=_Llama(3072), tmp_path=tmp_path)
    assert seen == [(True, 3072), (False, None)]
    assert engine.loaded_window() is None and engine._llama is None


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
