"""
Streaming degeneration guard for LLM output.

Some local models (especially when the system prompt pushes a short fallback
token like a citation tag, e.g. ``[W]`` for web sources) can lock into a
repeat-loop and emit the same short atom indefinitely until the wall-time
cap ends the stream. This guard watches the tail of the live stream and
signals when the output has collapsed into degenerate repetition so the
worker can cancel the generation instead of waiting minutes.

Observer-only: it never mutates tokens and never modifies what the user
sees while the stream is still making real progress.
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING, Optional

from core.degeneration_markdown import (
    PUNCT_CHARS,
    PUNCT_RUN,
    SPACED_PUNCT_MIN_CHARS,
    SPACED_PUNCT_RUN,
    mask_markdown_structure,
    repetition_atoms,
)

if TYPE_CHECKING:
    from core.generation_risk_profile import GenerationRiskProfile

_PUNCT_RUN = PUNCT_RUN
_PUNCT_CHARS_RE = PUNCT_CHARS
_SPACED_PUNCT_TAIL_RE = SPACED_PUNCT_RUN
_NUMBERED_LINE = re.compile(r"^\s*\d+\.\s*(.*)$")
# A numbered line that holds only these has no text.
_EMPTY_ITEM_CHARS = " .…·•‐‑‒–—-*_|:"
_EMPTY_ITEMS_FOR_LOOP = 4
# A loop repeats one, two or three items in turn. Short items are often answers
# ("True", "B") or a plan ("Rest"), and those repeat in ordinary lists.
_MAX_REPEATED_ITEMS = 3
_SHORT_ITEM_CHARS = 12
_REPEATS_FOR_LOOP = 4
_REPEATS_FOR_LOOP_SHORT = 8
# Three long items, four times over, don't fit in the other checks' tail.
_LIST_TAIL_CHARS = 2000


def _numbered_list_loop_degenerate(tail: str) -> bool:
    """True when the numbered list at the end of the stream is empty or repeats itself.

    Numbers in a row are no sign of a loop: every list has them. Only finished
    lines count, because the last one is still being written.
    """
    items: list[str] = []
    for line in (tail or "").split("\n")[:-1]:
        if not line.strip():
            continue
        match = _NUMBERED_LINE.match(line)
        if match is None:
            items.clear()
            continue
        items.append(match.group(1).strip(_EMPTY_ITEM_CHARS).casefold())
    if len(items) < _EMPTY_ITEMS_FOR_LOOP:
        return False
    if not any(items[-_EMPTY_ITEMS_FOR_LOOP:]):
        return True
    for size in range(1, _MAX_REPEATED_ITEMS + 1):
        block = items[-size:]
        short = any(len(item) <= _SHORT_ITEM_CHARS for item in block)
        repeats = _REPEATS_FOR_LOOP_SHORT if short else _REPEATS_FOR_LOOP
        if items[-size * repeats:] == block * repeats:
            return True
    return False


def create_stream_repetition_guard(
    profile: "GenerationRiskProfile | None" = None,
    *,
    min_repeats: int | None = None,
    tail_chars: int | None = None,
    enable_list_loop_guard: bool | None = None,
) -> "StreamRepetitionGuard":
    """Build a guard tuned to the turn's generation risk profile."""
    kwargs: dict = {}
    if profile is not None:
        kwargs["min_repeats"] = profile.stream_guard_min_repeats
        kwargs["tail_chars"] = profile.stream_guard_tail_chars
        kwargs["enable_list_loop_guard"] = profile.enable_list_loop_guard
    if min_repeats is not None:
        kwargs["min_repeats"] = min_repeats
    if tail_chars is not None:
        kwargs["tail_chars"] = tail_chars
    if enable_list_loop_guard is not None:
        kwargs["enable_list_loop_guard"] = enable_list_loop_guard
    return StreamRepetitionGuard(**kwargs)


class StreamRepetitionGuard:
    """Detects runaway token-level repetition in streaming LLM output.

    Heuristic: tokenize the recent tail of the stream by whitespace and
    look at the last ``min_repeats`` "atoms". If every one of them is the
    same short string (length ``<= max_atom_chars``), the stream is almost
    certainly in a degenerate loop (``[W] [W] [W] ...``, ``lol lol lol ...``,
    ``[1] [1] [1] ...``). Legitimate prose does not produce that many
    consecutive identical whitespace-separated tokens.

    The guard is fed every streamed delta via :meth:`observe`; once it trips
    it stays tripped (idempotent) and the caller should break out of the
    stream loop and cancel the underlying generation.
    """

    __slots__ = (
        "_buffer",
        "_tail_chars",
        "_min_repeats",
        "_max_atom_chars",
        "_min_atom_chars",
        "_enable_list_loop_guard",
        "_list_tail",
        "_tripped",
        "_trip_reason",
    )

    def __init__(
        self,
        *,
        min_repeats: int = 10,
        max_atom_chars: int = 12,
        min_atom_chars: int = 1,
        tail_chars: int = 600,
        enable_list_loop_guard: bool = False,
    ) -> None:
        self._buffer: str = ""
        self._tail_chars: int = int(tail_chars)
        self._min_repeats: int = int(min_repeats)
        self._max_atom_chars: int = int(max_atom_chars)
        self._min_atom_chars: int = int(min_atom_chars)
        self._enable_list_loop_guard: bool = bool(enable_list_loop_guard)
        self._list_tail: str = ""
        self._tripped: bool = False
        self._trip_reason: Optional[str] = None

    def observe(self, delta: str) -> bool:
        """Feed a streamed delta; return True if degeneration was detected.

        Once tripped, further calls always return True without re-scanning.
        """
        if self._tripped:
            return True
        if not delta:
            return False

        self._buffer += delta
        if len(self._buffer) > self._tail_chars:
            self._buffer = self._buffer[-self._tail_chars:]

        # A table's separator rows and rule lines are not punctuation loops (S65).
        punct_view = mask_markdown_structure(self._buffer)
        if _PUNCT_RUN.search(punct_view):
            self._tripped = True
            self._trip_reason = "punctuation run degeneration in stream tail"
            return True
        spaced_tail = _SPACED_PUNCT_TAIL_RE.search(punct_view)
        if (
            spaced_tail is not None
            and len(_PUNCT_CHARS_RE.findall(spaced_tail.group(0))) >= SPACED_PUNCT_MIN_CHARS
        ):
            self._tripped = True
            self._trip_reason = "spaced punctuation degeneration in stream tail"
            return True

        if self._enable_list_loop_guard:
            self._list_tail = (self._list_tail + delta)[-_LIST_TAIL_CHARS:]
            # Only finished lines count, so there is nothing new to read without one.
            if "\n" in delta and _numbered_list_loop_degenerate(self._list_tail):
                self._tripped = True
                self._trip_reason = "numbered list loop degeneration in stream tail"
                return True

        # Empty table cells are not a repeated atom (S65).
        atoms = repetition_atoms(self._buffer)
        if len(atoms) < self._min_repeats:
            return False

        tail = atoms[-self._min_repeats:]
        first = tail[0]
        n = len(first)
        if n < self._min_atom_chars or n > self._max_atom_chars:
            return False

        for other in tail[1:]:
            if other != first:
                return False

        self._tripped = True
        self._trip_reason = (
            f"repeated atom {first!r} x{self._min_repeats} in stream tail"
        )
        return True

    @property
    def tripped(self) -> bool:
        return self._tripped

    @property
    def trip_reason(self) -> Optional[str]:
        return self._trip_reason
