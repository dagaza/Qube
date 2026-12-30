"""Waiting for a QTimer in a test."""
from __future__ import annotations

import time

from PyQt6.QtCore import QTimer
from PyQt6.QtTest import QTest


def wait_for_timer(timer: QTimer, seconds: float = 5.0) -> None:
    """Run events until a single-shot timer has fired or was stopped.

    A fixed wait isn't enough: the first events can be slow, such as the deletion of the thousands of widgets that an
    earlier test file has left, and a fixed wait can then end before the timer has had its turn.
    """
    end = time.monotonic() + seconds
    QTest.qWait(10)
    while timer.isActive():
        assert time.monotonic() < end, "the timer never fired"
        QTest.qWait(10)
