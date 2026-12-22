"""What the engine queues around a model load (user-instructions plan, F3; UV76, UD81).

A finished load queues nothing after it: the model check it used to queue never ran and is gone. A chat request drops
queued background jobs and keeps a queued load; a new load replaces a queued one. No model is loaded here, and the
engine's thread isn't started: the tests read its queue.
"""
from __future__ import annotations

import os
import queue
import threading
from unittest.mock import patch

import core.native_context_cap as context_cap
import workers.native_llama_engine as engine_mod


class _Llama:
    chat_format = "chatml"
    metadata: dict = {}

    def n_ctx(self) -> int:
        return 4096

    def close(self) -> None:
        pass


def _queued(engine) -> list[dict]:
    """Take every queued job."""
    jobs = []
    while True:
        try:
            jobs.append(engine._cmd_queue.get(timeout=0.01))
        except queue.Empty:
            return jobs


def test_a_finished_load_queues_nothing_after_it(tmp_path) -> None:
    engine = engine_mod.NativeLlamaEngine()
    path = tmp_path / "model.gguf"
    path.write_bytes(b"")
    loaded: list = []
    engine.load_finished.connect(lambda ok, _message: loaded.append(ok))
    with (
        patch.object(engine_mod, "resolve_internal_model_path", lambda p: p),
        patch.object(context_cap, "cap_native_load_n_ctx", lambda **kw: (kw["requested"], None)),
        patch.object(engine_mod, "missing_gguf_shards", lambda _p: []),
        patch.object(engine_mod, "get_llama_class", lambda: _Llama),
        patch.object(engine_mod, "upsert_profile_from_loaded_model", lambda **_kw: None),
        patch.object(engine_mod.NativeLlamaEngine, "_instantiate_llama", lambda self, _c, **_kw: (_Llama(), 0, 4096, "requested")),
        patch.object(engine_mod.NativeLlamaEngine, "_memory_fit_after_load", lambda self, _p, _n: None),
    ):
        engine._do_load({"path": os.fspath(path), "n_ctx": 4096, "n_gpu_layers": 0})
    assert loaded == [True]
    assert _queued(engine) == []


def test_a_chat_request_drops_queued_background_jobs_and_keeps_a_queued_load() -> None:
    engine = engine_mod.NativeLlamaEngine()
    engine.load_model("next.gguf", 0, 4096, 2)
    engine._stamp_enqueue_meta(
        {"op": "chat_once", "debug_caller": "memory_extraction"}, priority=engine_mod.EnginePriority.background
    )
    engine.enqueue_generation(
        [{"role": "user", "content": "Hello"}], 0.7, 64, queue.Queue(), threading.Event()
    )
    assert sorted(job["op"] for job in _queued(engine)) == ["generate", "load"]


def test_a_new_load_replaces_a_queued_one_and_keeps_background_jobs() -> None:
    engine = engine_mod.NativeLlamaEngine()
    engine.load_model("first.gguf", 0, 4096, 2)
    engine._stamp_enqueue_meta(
        {"op": "chat_once", "debug_caller": "memory_extraction"}, priority=engine_mod.EnginePriority.background
    )
    engine.load_model("second.gguf", 0, 4096, 2)
    jobs = sorted((job["op"], job.get("path") or "") for job in _queued(engine))
    assert jobs == [("chat_once", ""), ("load", "second.gguf")]
