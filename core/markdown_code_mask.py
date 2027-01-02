"""Hide the code of a Markdown text, so that a rewrite of its prose can't touch it.

``items[0]`` and ``[1, 2, 3]`` look like citations. Outside code, brackets with a 0 in them, such as the interval
``[0, 1]``, are hidden too: source numbers start at 1. Anything that rewrites citations works on the masked text and
puts the code back afterwards, character for character.
"""
from __future__ import annotations

import re
from collections.abc import Collection

# Unicode noncharacters: they never occur in text that is meant to be exchanged, and NFKC leaves them alone.
_OPEN, _CLOSE = "\ufdd0", "\ufdd1"
_PLACEHOLDER = re.compile(f"{_OPEN}(\\d+){_CLOSE}")

_FENCE = re.compile(r"^[ \t>]*(?:(?:[-*+]|\d+[.)])[ \t]+)?(`{3,}|~{3,})(.*)$")
# "Here you go: ```python": small models forget the line break before a fence.
_GLUED_FENCE = re.compile(r"(?<!`)(`{3,})(?!`)[\w+#.-]*[ \t]*$")
_INLINE = re.compile(r"(?<!`)(`+)(?!`)(.*?[^`])\1(?!`)")
_CITATION_ONLY = re.compile(r"\[\s*(\d+|[wW])\s*\]")
# Brackets with nothing but numbers, and those that follow directly: "[1, 2]", "[0:5]", "[0][1]".
_NUMBERS = re.compile(r"\[([\s\d,:]+)\](?:\[\s*\d+\s*\])*")
# Models wrap a whole reply in ```markdown. What is inside is prose, and it can hold code of its own.
_PROSE_FENCE_INFO = frozenset({"markdown", "md"})


def _has_zero(numbers: str) -> bool:
    """For what stands in brackets: "0", "0, 1", "1, 0", or a slice from 0."""
    start, colon, _ = numbers.partition(":")
    return any(n.strip() and not n.strip().strip("0") for n in ([start] if colon else numbers.split(",")))


def mask_code(text: str, *, citation_ids: Collection[str] = ()) -> tuple[str, list[str]]:
    """``text`` with its code blocks, inline code and brackets with a 0 replaced by placeholders, and what they hide.

    Models also put citations in backticks. Inline code that is nothing but ``[n]``, with n in ``citation_ids``, is
    such a citation: it stays in the text, without its backticks.
    """
    if _OPEN in text:
        return text, []  # masked already: the citation functions call each other

    codes: list[str] = []

    def keep(code: str) -> str:
        codes.append(code)
        return f"{_OPEN}{len(codes) - 1}{_CLOSE}"

    def finish(masked: str) -> tuple[str, list[str]]:
        return _NUMBERS.sub(lambda m: keep(m.group(0)) if _has_zero(m.group(1)) else m.group(0), masked), codes

    if "`" not in text and "~~~" not in text:
        return finish(text)

    def inline(match: re.Match[str]) -> str:
        cite = _CITATION_ONLY.fullmatch(match.group(2).strip())
        if cite and cite.group(1).upper() in citation_ids:
            return f"[{cite.group(1).upper()}]"
        return keep(match.group(0))

    out: list[str] = []
    before = ""  # what stands in front of the open code block, on its first line
    block: list[str] = []  # the lines of that block
    fence = ""  # the fence that closes it
    prose_fence = ""  # the fence that closes a ```markdown wrapper
    for line in text.split("\n"):
        match = _FENCE.match(line)
        mark, info = (match.group(1), match.group(2).strip()) if match else ("", "")
        if block:
            block.append(line)
            if mark.startswith(fence) and not info:
                out.append(before + keep("\n".join(block)))
                before, block = "", []
            continue
        if mark and prose_fence and mark.startswith(prose_fence) and not info:
            prose_fence = ""
            out.append(line)
            continue
        if mark and not (mark[0] == "`" and "`" in info):
            if not prose_fence and info.lower() in _PROSE_FENCE_INFO:
                prose_fence = mark
                out.append(line)
            else:
                fence, block = mark, [line]
            continue
        glued = _GLUED_FENCE.search(line)
        if glued:
            before = _INLINE.sub(inline, line[: glued.start()])
            fence, block = glued.group(1), [line[glued.start() :]]
            continue
        out.append(_INLINE.sub(inline, line))
    if block:  # cut off, or still being written
        out.append(before + keep("\n".join(block)))
    return finish("\n".join(out))


def unmask_code(text: str, codes: list[str]) -> str:
    """Put the code that :func:`mask_code` took out back in."""
    if not codes:
        return text

    def restore(match: re.Match[str]) -> str:
        index = int(match.group(1))
        return codes[index] if index < len(codes) else match.group(0)

    return _PLACEHOLDER.sub(restore, text)
