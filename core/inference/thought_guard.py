"""Notices when a server's model thinks in circles (external inference plan, CV123)."""
from __future__ import annotations

import zlib

from core.stream_repetition_guard import create_stream_repetition_guard

# Of the last characters of a thought, a loop leaves next to nothing when they are compressed. Measured on recorded replies
# of several models: none of 473 good replies comes below 9 percent. A thought that goes through a table row by row in the
# same words comes down to 6, so the limit is lower than the recordings ask for.
_LAST_CHARS = 3000
_LOOP_SHARE = 0.04
_EVERY_CHARS = 300


class ThoughtGuard:
    """The built-in engine's check, and one for what it passes over: very short lines, and one line without an end.

    Only for thinking. An answer may repeat itself because the user asked for it.
    """

    def __init__(self) -> None:
        self._lines = create_stream_repetition_guard()
        self._last = ""
        self._unchecked = 0
        self._loop = False

    @property
    def trip_reason(self) -> str | None:
        return "nothing but repetition" if self._loop else self._lines.trip_reason

    def observe(self, delta: str) -> bool:
        return self._loop or self._lines.observe(delta) or self._only_repeats(delta)

    def _only_repeats(self, delta: str) -> bool:
        self._last = (self._last + delta)[-_LAST_CHARS:]
        self._unchecked += len(delta)
        if len(self._last) < _LAST_CHARS or self._unchecked < _EVERY_CHARS:
            return False
        self._unchecked = 0
        text = self._last.encode("utf-8", "replace")
        self._loop = len(zlib.compress(text)) < _LOOP_SHARE * len(text)
        return self._loop
