"""
Markdown structure that the degeneration checks must not read as a loop (S65).

Shared by the live stream checks (``core.stream_repetition_guard``, the stream
observer in ``core.output_degeneration`` and ``core.harmony_degeneration``), the
post-turn score, and gpt-oss's punctuation-tail strip in
``core.output_artifact_strip``. A markdown document repeats its own structure: a table's
separator row is a run of dashes, empty cells are a run of ``|``, rule lines
come back between sections, and tables of one shape share a header. None of
that is a loop. Each helper has a bound past which text is read as before, so a
real loop of the same shape is still caught.
"""
from __future__ import annotations

import re
from collections import Counter

# One definition of the punctuation-loop rule (it was copied in three modules).
_PUNCT_CLASS = r".…?…‐‑‒–—\-"
PUNCT_RUN = re.compile(rf"[{_PUNCT_CLASS}]{{24,}}")
PUNCT_CHARS = re.compile(rf"[{_PUNCT_CLASS}]")
SPACED_PUNCT_RUN = re.compile(
    rf"[\s     {_PUNCT_CLASS}]{{28,}}"
)
SPACED_PUNCT_MIN_CHARS = 12

# Bounds: past them, a line is read as before.
TABLE_SEPARATOR_MAX_CHARS = 400
RULE_LINE_MAX_CHARS = 80
TABLE_ROW_MAX_BARS = 32
REPEATED_LINE_MIN_COUNT = 3
REPEATED_LINE_MAX_CHARS = 48

_SEPARATOR_CHARS = frozenset("|-: \t")
_RULE_CHARS = frozenset("-*_")


def is_markdown_structure_line(line: str) -> bool:
    """True for a table separator row or a rule line within its bound.

    A separator row holds only ``|``, ``-``, ``:`` and spaces, with at least one
    ``|`` and one ``-`` (``|---|:--:|``); a rule line is one of ``-``, ``*`` or
    ``_`` repeated, spaces allowed (``---``, ``* * *``). The line may still be
    being written.
    """
    s = (line or "").strip()
    if not s:
        return False
    if (
        len(s) <= TABLE_SEPARATOR_MAX_CHARS
        and "|" in s
        and "-" in s
        and set(s) <= _SEPARATOR_CHARS
    ):
        return True
    if len(s) > RULE_LINE_MAX_CHARS:
        return False
    compact = s.replace(" ", "").replace("\t", "")
    return (
        len(compact) >= 3
        and compact[0] in _RULE_CHARS
        and compact == compact[0] * len(compact)
    )


def mask_markdown_structure(text: str) -> str:
    """Blank table separator rows and rule lines, keeping every line break."""
    if not text or not any(c in text for c in _RULE_CHARS):
        return text
    lines = text.split("\n")
    return "\n".join("" if is_markdown_structure_line(ln) else ln for ln in lines)


def blank_markdown_structure(text: str) -> str:
    """Like ``mask_markdown_structure``, with spaces in place of each character, so offsets still match ``text``."""
    if not text or not any(c in text for c in _RULE_CHARS):
        return text
    lines = text.split("\n")
    return "\n".join(" " * len(ln) if is_markdown_structure_line(ln) else ln for ln in lines)


def punctuation_loop_score(tail: str) -> float:
    """0.95 for 24 punctuation characters in a row, 0.9 for a spaced run of them.

    Table separator rows and rule lines are set aside first (R1).
    """
    masked = mask_markdown_structure(tail or "")
    if not masked:
        return 0.0
    if PUNCT_RUN.search(masked):
        return 0.95
    spaced = SPACED_PUNCT_RUN.search(masked)
    if spaced is not None and len(PUNCT_CHARS.findall(spaced.group(0))) >= SPACED_PUNCT_MIN_CHARS:
        return 0.9
    return 0.0


def repetition_atoms(text: str) -> list[str]:
    """Whitespace tokens, with each run of bare ``|`` in a table row counted once (R2).

    A table row is a line that starts or ends with ``|`` and has at most
    ``TABLE_ROW_MAX_BARS`` bars; empty cells there are not a repeated word. A
    longer row of bars is tokenized as before, so a runaway row still trips.
    """
    atoms: list[str] = []
    for line in (text or "").split("\n"):
        tokens = line.split()
        if not tokens:
            continue
        s = line.strip()
        table_row = (s.startswith("|") or s.endswith("|")) and s.count("|") <= TABLE_ROW_MAX_BARS
        if not table_row:
            atoms.extend(tokens)
            continue
        for tok in tokens:
            if tok == "|" and atoms and atoms[-1] == "|":
                continue
            atoms.append(tok)
    return atoms


def repeated_line_loop(
    lines: list[str],
    *,
    min_count: int = REPEATED_LINE_MIN_COUNT,
    max_chars: int = REPEATED_LINE_MAX_CHARS,
) -> bool:
    """True when a short line repeats and what lies between its repeats repeats too (R4).

    For some three consecutive occurrences of the line, the lines between the
    first and second equal those between the second and third: the text is
    cycling. Back-to-back repeats count (nothing in between). The same line
    under different headings or rows (``---`` between sections, a table header
    in tables of one shape, a day plan's "- Rest") is not a loop.
    """
    counts = Counter(lines)
    for line, count in counts.items():
        if count < min_count or len(line) > max_chars:
            continue
        positions = [i for i, ln in enumerate(lines) if ln == line]
        for a, b, c in zip(positions, positions[1:], positions[2:]):
            if lines[a:b] == lines[b:c]:
                return True
    return False
