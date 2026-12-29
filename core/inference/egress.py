"""What left this computer for a model's server: one line for each try of a request (external inference plan, §5.17, C23a; CD25, CD79).

Only where an organisation's policy asks for it, with a Team licence. The file is on the user's computer, and they can read and
change it. So it is a record for them and their organisation, not proof. It holds numbers and names, never what was
asked or answered, a key, or anything a server says in words of its own.
"""
from __future__ import annotations

import atexit
import json
import logging
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from core.inference.connections import InferenceConnection, model_name
from core.inference.errors import from_stream
from core.inference.locality import host_of, known
from core.inference.sse import Finish, StreamError, StreamEvent, Usage
from core.paths import logs_dir
from core.policy import restrictions

logger = logging.getLogger("Qube.LLM")

FILE_NAME = "inference_egress.jsonl"
# What a request is for. ``Record`` takes "other" for one that doesn't say.
CHAT, HINT, TEST, SERVER_INFO, REPLAY, OTHER = "chat", "kv_hint", "test", "server_info", "replay", "other"
_LARGEST, _KEPT = 10 * 1024 * 1024, 5  # as the other logs

_open: set[Record] = set()  # tries that haven't ended
_lock = threading.Lock()


def path() -> Path:
    return logs_dir() / FILE_NAME


class Record:
    """The tries of one request. Without a policy that wants the record it does nothing."""

    def __init__(self, connection: InferenceConnection, task: str) -> None:
        self.on = restrictions.records_egress()
        self._connection, self._task = connection, str(getattr(task, "value", task)) or OTHER
        self._tries = 0
        self._line: dict[str, Any] | None = None
        self._reply: Any = None  # the client's response
        self._began = 0.0
        self._streamed = self._whole = False  # whole: a reply that ended as replies do, or has its reason already

    @contextmanager
    def kept(self) -> Iterator[None]:
        """Around one try: its line is written when that ends, however it ends."""
        try:
            yield
        except BaseException as e:
            self._end(e)
            raise
        self._end()

    def begin(self, body: dict[str, Any] | None, content: bytes, *, streamed: bool) -> None:
        """A request goes out now."""
        if not self.on:
            return
        self._tries += 1
        host = host_of(self._connection.base_url)
        place, model = known(host), (body or {}).get("model")
        self._reply, self._streamed, self._whole = None, streamed, False
        self._line = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "try": self._tries, "connection_id": self._connection.id,
            "host": host, "locality": place.value if place else None, "model": model_name(model) if isinstance(model, str) and model else None,
            "task": self._task, "request_bytes": len(content), "response_bytes": 0, "prompt_tokens": None, "completion_tokens": None,
            "cached_tokens": None, "status": None, "error_kind": None, "duration_ms": None, "first_byte_ms": None,
        }
        self._began = time.monotonic()
        with _lock:
            _open.add(self)

    def answered(self, reply: Any) -> None:
        self._reply = reply
        if self._line:
            self._line["status"] = reply.status_code

    def pieces(self, reply: Any) -> Iterator[bytes]:
        """The reply's, with the time of the first one."""
        for piece in reply.iter_bytes():
            if self._line and piece and self._line["first_byte_ms"] is None:
                self._line["first_byte_ms"] = self._since()
            yield piece

    def note(self, event: StreamEvent | None) -> None:
        """What a reply says about itself. None: nobody wants the rest of it."""
        if self._line is None:
            return
        if event is None:
            if not self._whole:
                self._line["error_kind"], self._whole = "Stopped", True
        elif isinstance(event, Usage):
            self._line.update(prompt_tokens=event.prompt_tokens, completion_tokens=event.completion_tokens, cached_tokens=event.cached_tokens)
        elif isinstance(event, StreamError):
            self._line["error_kind"], self._whole = from_stream(event, self._connection).kind, True
        elif isinstance(event, Finish):
            self._whole = True

    def _end(self, problem: BaseException | str | None = None) -> None:
        """``problem``: why the try failed, or its kind."""
        with _lock:
            line, self._line = self._line, None
            _open.discard(self)
        if line is None:
            return
        if self._reply is not None:
            line["response_bytes"] = self._reply.num_bytes_downloaded
        kind = problem
        if isinstance(problem, BaseException):
            failure = getattr(getattr(problem, "failed", problem), "failure", None)  # the client's own exceptions have it, too
            kind = failure.kind if failure else "Internal"
        if kind is None and self._streamed and not self._whole:
            kind = "Incomplete"
        line["error_kind"] = line["error_kind"] or kind
        line["duration_ms"] = self._since()
        _write(line)

    def _since(self) -> int:
        return int((time.monotonic() - self._began) * 1000)


def finish() -> None:
    """Qube closes: what is still on its way has a line as well."""
    with _lock:
        left = list(_open)
    for record in left:
        record._end("QubeClosed")


atexit.register(finish)


class _File(RotatingFileHandler):
    """A record that can't be written never stops a chat; the log says so once."""

    told = False

    def doRollover(self) -> None:  # noqa: N802 - logging's name
        try:
            super().doRollover()
        except OSError:  # somebody has the file open, on Windows: go on in it
            self.stream = self.stream or self._open()

    def handleError(self, _record: logging.LogRecord) -> None:  # noqa: N802
        if not _File.told:
            _File.told = True
            logger.warning("[Policy] the record of requests to servers can't be written")


_file: _File | None = None


def _write(line: dict[str, Any]) -> None:
    global _file
    text = logging.makeLogRecord({"msg": json.dumps(line)})
    try:
        where = path()
        with _lock:
            if _file is None or _file.baseFilename != os.path.abspath(where):
                _file = _File(where, maxBytes=_LARGEST, backupCount=_KEPT, encoding="utf-8", delay=True)
            elif not where.exists():  # the user has deleted it: begin a new one
                _file.close()
            _file.handle(text)
    except OSError:  # not even its folder
        _File.handleError(None, text)

