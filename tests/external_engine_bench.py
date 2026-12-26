"""Whole turns of a real ``LLMWorker`` on an external server (external inference plan, C1a). No window, no model.

The engine mode is set on the worker alone: saving it would switch every later test in the process to external.
"""
from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PyQt6.QtCore import Qt

import workers.llm_worker as llm_worker
from core.database import DatabaseManager
from core.inference.connections import LMSTUDIO_ID, InferenceConnection
from rag.store import DocumentStore
from tests.fixtures.fake_inference_server import FakeInferenceServer

QUESTION = "Tell me about tomato plants."
_DIM = 8


class _Embedder:
    vector_dim = expected_vector_dim = _DIM
    active_mode_id = "balanced"

    def embed(self, texts):
        return np.ones((len(texts), _DIM), dtype=np.float32) / np.sqrt(_DIM)

    embed_queries = embed

    def embed_query(self, _text):
        return np.ones(_DIM, dtype=np.float32) / np.sqrt(_DIM)


@dataclass
class Turn:
    """What one turn showed, spoke and saved."""

    session: str
    shown: str = ""
    spoken: list[str] = field(default_factory=list)
    reasoning: str = ""
    reasoning_ends: list[dict[str, Any]] = field(default_factory=list)
    log: list[str] = field(default_factory=list)  # what the chat view and the voice were told, in order
    notices: list[dict[str, Any]] = field(default_factory=list)
    final: str = ""
    saved: list[tuple[str, str]] = field(default_factory=list)  # the whole chat, (role, text)
    seconds: float = 0.0  # of the turn, or from Stop to its end

    @property
    def explained(self) -> str:
        """What the chat says went wrong."""
        return " | ".join(n["message"] for n in self.notices if n["kind"] == "connection_error")

    @property
    def saved_reply(self) -> str | None:
        return self.saved[-1][1] if self.saved and self.saved[-1][0] == "assistant" else None


class ExternalBench:
    def __init__(self, server: FakeInferenceServer, folder: Path) -> None:
        self.server = server
        self._folder = folder
        self.db = DatabaseManager(str(folder / "chats.db"))
        self.start_worker()

    def start_worker(self) -> None:
        """A new worker with the saved settings, as after a restart of Qube."""
        store = DocumentStore(self._folder / "lance", expected_vector_dim=_DIM, quiet=True)
        self.worker = llm_worker.LLMWorker(_Embedder(), store, self.db, native_engine=None, sidecar_client=None)
        self.worker.engine_mode = "external"
        self.worker.USE_COGNITIVE_ROUTER = False  # plain chat, and no search
        self.worker._STREAM_CONNECT_TIMEOUT = 2
        self._turn = Turn("")
        direct = Qt.ConnectionType.DirectConnection  # the turn's own thread: no event loop runs here
        self.worker.token_streamed.connect(self._on_token, direct)
        self.worker.sentence_ready.connect(lambda t, _s: self._turn.spoken.append(t), direct)
        self.worker.reasoning_streamed.connect(self._on_reasoning, direct)
        self.worker.reasoning_finished.connect(self._on_reasoning_end, direct)
        self.worker.stream_replaced.connect(self._on_replaced, direct)
        self.worker.tts_turn_superseded.connect(self._on_superseded, direct)
        self.worker.turn_notice.connect(lambda _s, n: self._turn.notices.append(dict(n)), direct)
        self.worker.response_finished.connect(self._on_finished, direct)

    def _on_token(self, _session: str, token: str) -> None:
        self._turn.shown += token
        self._turn.log.append("text")

    def _on_reasoning(self, _session: str, piece: str) -> None:
        self._turn.reasoning += piece
        self._turn.log.append("reasoning")

    def _on_reasoning_end(self, _session: str, info: dict[str, Any]) -> None:
        self._turn.reasoning_ends.append(info)
        self._turn.log.append("reasoning ends")

    def _on_replaced(self, _session: str, text: str) -> None:
        self._turn.shown = text
        self._turn.log.append("replaced")

    def _on_superseded(self, _session: str) -> None:
        self._turn.log.append("speech dropped")

    def _on_finished(self, _session: str, final: str) -> None:
        self._turn.final = final

    def reset(self) -> None:
        self.server.reset()
        self.connect()
        self.worker._STREAM_READ_TIMEOUT = 5
        self.worker._last_completed_llm_session_id = None  # no cache hint before the first turn
        self.worker._server_kv_cleared_for_session_id = None

    def connect(self, server_type: str = "lmstudio", model: str = "", connection_id: str = LMSTUDIO_ID) -> None:
        self.worker.connection = InferenceConnection(connection_id, "The server", server_type, self.server.base_url, model)

    def new_session(self) -> str:
        return self.db.create_session(title="external")

    def ask(self, question: str = QUESTION, session: str | None = None, *, stop_after: float | None = None, **options: Any) -> Turn:
        """One turn, to its end. With ``stop_after``, the user presses Stop that long after the request arrives."""
        turn = self._turn = Turn(session or self.new_session())
        sent = len(self.server.requests)
        started = time.monotonic()
        self.worker.generate_response(question, turn.session, **options)  # in a thread of its own, as in the app
        try:
            if stop_after is not None:
                assert self.server.wait_for_requests(sent + 1), "the turn didn't reach the server"
                time.sleep(stop_after)
                started = time.monotonic()
                self.worker.cancel_generation()
        finally:
            ended = self.worker.wait(20_000)
        assert ended, "the turn didn't end"
        turn.seconds = time.monotonic() - started
        turn.saved = [(m["role"], m["content"]) for m in self.db.get_session_history(turn.session)]
        return turn


@contextmanager
def worker_log(level: int = logging.DEBUG):
    """The worker's log messages from ``level`` up, whatever other tests did to the loggers."""
    messages: list[str] = []

    class _Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            messages.append(record.getMessage())

    handler = _Collect(level=level)
    llm_worker.logger.addHandler(handler)
    try:
        yield messages
    finally:
        llm_worker.logger.removeHandler(handler)
