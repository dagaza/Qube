"""A message's own line breaks (docs/user_instructions_plan.md, U24; UV131).

``parse_composer_input`` makes a message one line, for routing, search queries and detectors. The model gets the
message as it was written: on one line, pasted code loses its indentation, a table its empty cells and a letter its
paragraphs.
"""

from __future__ import annotations

import re

from core.composer_skills import strip_all_composer_tokens_for_display

_TOKEN = re.compile(r"[ \t]*@\[(?:file|chat|tool|cap|skill):[^\]]+\][ \t]*", re.IGNORECASE)
_LINE_END = re.compile(r"\r\n?|[\v\f\x1c-\x1e\x85\u2028\u2029]")
_ODD_SPACE = re.compile(r"[^\S\n\t ]")
_WORD = re.compile(r"(\s*)(\S+)")
_REACH = 40  # words that Qube's version may put in place of up to ``_REPLACED`` of the message's
_REPLACED = 4


def one_line(text: str) -> str:
    return " ".join((text or "").split())


def message_lines(text: str) -> str:
    """``text`` without its ``@[kind:id]`` tokens, with its lines and indentation. A message of one line is
    what ``strip_all_composer_tokens_for_display`` makes of it, as before."""

    def without(match: re.Match[str]) -> str:
        at_edge = match.start() == 0 or text[match.start() - 1] == "\n" or text[match.end() : match.end() + 1] in ("", "\n")
        return "" if at_edge else " "

    raw = text or ""
    text = _TOKEN.sub(without, _LINE_END.sub("\n", raw))  # a file name in a token can hold a line break
    if "\n" not in text.strip():
        return strip_all_composer_tokens_for_display(raw)
    lines = (line.rstrip(" ") for line in _ODD_SPACE.sub(" ", text).split("\n"))
    return re.sub(r"\n{4,}", "\n\n\n", "\n".join(lines)).strip()


def restore_lines(rewritten: str, message: str) -> str:
    """``rewritten``, Qube's one-line version of ``message``, with the lines of ``message``.

    Qube puts words in front ("[Referring to Python]"), or a name in place of a pronoun. Each word they share gets the
    space it has in ``message``. One line when ``message`` has one, or when the two differ by more than that.
    """
    written = message_lines(message)
    flat = one_line(rewritten)
    if "\n" not in written:
        return flat
    old, new = _WORD.findall(written), _WORD.findall(rewritten)
    out: list[str] = []
    i = j = 0
    while j < len(new):
        if i < len(old) and new[j][1] == old[i][1]:
            out += (old[i][0] if i else new[j][0]), new[j][1]
            i, j = i + 1, j + 1
            continue
        step = _next_shared(old, new, i, j)
        if step is None:
            # Changed at the very end, or another text altogether.
            if i == 0 or i < len(old) - _REPLACED:
                return flat
            step = len(old) - i, len(new) - j
        dropped, added = step
        for k in range(added):
            out += (old[i][0] if k == 0 and dropped and i else new[j + k][0]), new[j + k][1]
        i, j = i + dropped, j + added
    return "".join(out).strip() if i >= len(old) - _REPLACED else flat


def _next_shared(old: list[tuple[str, str]], new: list[tuple[str, str]], i: int, j: int) -> tuple[int, int] | None:
    """How many words to skip in each until both go on alike, for two words or to the end."""
    for skipped in range(1, _REACH + _REPLACED):
        for dropped in range(min(skipped, _REPLACED) + 1):
            added = skipped - dropped
            words = [word for _space, word in old[i + dropped : i + dropped + 2]]
            if words and words == [word for _space, word in new[j + added : j + added + 2]]:
                return dropped, added
    return None


__all__ = ["message_lines", "one_line", "restore_lines"]
