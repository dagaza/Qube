"""Waiting for something slow without keeping the user from ending it."""
from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from contextvars import copy_context
from typing import Any


def unless(cancelled: Callable[[], bool], action: Callable[[], Any]) -> Any:
    """What ``action`` gives or raises, or None once ``cancelled``. It runs on a thread of its own, so that Stop is
    noticed whatever it waits for."""
    ended: queue.SimpleQueue[tuple[Any, Exception | None]] = queue.SimpleQueue()

    def work() -> None:
        try:
            ended.put((action(), None))
        except Exception as e:  # noqa: BLE001 - raised again below
            ended.put((None, e))

    threading.Thread(target=copy_context().run, args=(work,), name="external-wait", daemon=True).start()
    while True:
        try:
            value, error = ended.get(timeout=0.1)
            break
        except queue.Empty:
            if cancelled():
                return None
    if error is not None:
        raise error
    return value
