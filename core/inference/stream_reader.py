"""Reads a streamed reply on a thread of its own, so that Stop is noticed while the server is silent (CD33, CV31).

Closing a response from another thread doesn't wake a read that waits. So the read isn't woken: it is left alone, and
closes its own connection as soon as it ends. It is a daemon thread, holds no lock, and has nobody left to send to.
"""
from __future__ import annotations

import queue
import threading
from collections.abc import Callable, Iterator
from typing import Any

import requests

from core.inference.errors import raise_if_refused
from core.inference.sse import StreamEvent, parse

_POLL_S = 0.1


class Opened:
    """The server accepted the request: its headers are here, its text may take longer."""


class StreamReader:
    def __init__(self, url: str, payload: dict[str, Any], *, timeout: tuple[float, float]) -> None:
        self._request = (url, payload, timeout)
        self._items: queue.SimpleQueue[Opened | StreamEvent | Exception | None] = queue.SimpleQueue()  # None: the end
        self._left = threading.Event()
        threading.Thread(target=self._read, name="external-stream", daemon=True).start()

    def events(self, cancelled: Callable[[], bool]) -> Iterator[Opened | StreamEvent]:
        """The reply's events, until it ends or ``cancelled``. Raises what the request raised."""
        while not cancelled():
            try:
                item = self._items.get(timeout=_POLL_S)
            except queue.Empty:
                continue
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            yield item

    def close(self) -> None:
        self._left.set()

    def _read(self) -> None:
        url, payload, timeout = self._request
        try:
            with requests.post(url, json=payload, stream=True, timeout=timeout, headers={"Connection": "close"}) as reply:
                raise_if_refused(reply)
                self._items.put(Opened())
                for event in parse(reply.iter_lines()):
                    if self._left.is_set():
                        return
                    self._items.put(event)
        except Exception as e:  # noqa: BLE001 - handed to the turn, which tells them apart
            self._items.put(e)
        finally:
            self._items.put(None)
