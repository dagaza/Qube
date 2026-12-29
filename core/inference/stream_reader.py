"""Reads a streamed reply on a thread of its own, so that Stop is noticed while the server is silent (CD33, CV31).

Closing a response from another thread doesn't wake a read that waits. So the read isn't woken: it is left alone, and
closes its own connection as soon as it ends. It is a daemon thread, holds no lock, and has nobody left to send to.
"""
from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager
from dataclasses import dataclass

from core.inference.errors import Failure
from core.inference.sse import Content, Finish, Reasoning, StreamEvent, lines, parse

_POLL_S = 0.1
_AFTER_FINISH_S = 2.0  # for the token counts, which come last; some servers never close


class Opened:
    """The server accepted the request: its headers are here, its text may take longer."""


@dataclass(frozen=True)
class Retrying:
    """The request failed before anything arrived. It is sent again in ``seconds``."""

    seconds: float
    failure: Failure


Pause = Callable[[float, Failure], bool]  # waits before the next try; False when nobody wants the reply anymore


class StreamReader:
    def __init__(self, send: Callable[[Pause], AbstractContextManager[Iterator[bytes]]], *, to_the_end: bool = False,
                 note: Callable[[StreamEvent | None], None] | None = None) -> None:
        """``send`` makes the request, on this reader's thread, and gives the pieces of the reply. ``to_the_end``: also
        what follows the last event is read, or the connection can't be used again. ``note`` hears what isn't text, and None when
        nobody wants the rest."""
        self._note = note
        self._send = send
        self._to_the_end = to_the_end
        self._items: queue.SimpleQueue[Opened | Retrying | StreamEvent | Exception | None] = queue.SimpleQueue()  # None: the end
        self._left = threading.Event()
        threading.Thread(target=self._read, name="external-stream", daemon=True).start()

    def events(self, cancelled: Callable[[], bool]) -> Iterator[Opened | Retrying | StreamEvent]:
        """The reply's events, until it ends or ``cancelled``. Raises what the request raised, unless the reply was whole."""
        finished_at: float | None = None
        while not cancelled():
            try:
                item = self._items.get(timeout=_POLL_S)
            except queue.Empty:
                if finished_at is not None and time.monotonic() - finished_at > _AFTER_FINISH_S:
                    return
                continue
            if item is None:
                return
            if isinstance(item, Exception):
                if finished_at is not None:
                    return
                raise item
            if isinstance(item, Finish):
                finished_at = time.monotonic()
            yield item

    def close(self) -> None:
        self._left.set()

    def _pause(self, seconds: float, failure: Failure) -> bool:
        self._items.put(Retrying(seconds, failure))
        return not self._left.wait(seconds)

    def _read(self) -> None:
        try:
            with self._send(self._pause) as pieces:
                self._items.put(Opened())
                for event in parse(lines(pieces)):
                    if self._left.is_set():
                        if self._note:
                            self._note(None)
                        return
                    self._items.put(event)
                    if self._note and not isinstance(event, (Content, Reasoning)):
                        self._note(event)
                self._items.put(None)
                if self._to_the_end:
                    for _piece in pieces:
                        if self._left.is_set():
                            return
        except Exception as e:  # noqa: BLE001 - handed to the turn, which tells them apart
            self._items.put(e)
        finally:
            self._items.put(None)
