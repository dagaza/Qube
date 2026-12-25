"""Takes the reasoning a server left in the text out of the answer (external inference plan, §5.10, C4b).

Most servers send reasoning in a field of its own. Others leave it in the text: between tags, or, where the model's
template opened the block in the prompt, with the closing tag alone (CV18, CV33).
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from core.inference.sse import Content, Finish, Reasoning, StreamEvent
from core.reasoning_channel import REASONING_TAG_PAIRS, ReasoningChannelSplitter

_LONGEST_TAG = max(len(close) for _open, close in REASONING_TAG_PAIRS)


@dataclass(frozen=True)
class WasReasoning:
    """All the ``Content`` so far was reasoning, not the answer: its closing tag came, and it had no opening one."""

    text: str


def separate(events: Iterable[StreamEvent]) -> Iterator[StreamEvent | WasReasoning]:
    """The same events, with inline reasoning as ``Reasoning``. A ``Content`` always gives at least one event."""
    splitter = ReasoningChannelSplitter()
    answer = ""
    settled = False  # the reasoning is known: a closing tag from here on is the answer's own text

    def sort(reasoning: str, text: str, *, at_end: bool = False) -> Iterator[StreamEvent | WasReasoning]:
        nonlocal answer, settled
        if reasoning:
            yield Reasoning(reasoning)
        settled = settled or splitter.saw_reasoning
        if settled and not answer:
            text = text.lstrip()
        searched = max(0, len(answer) - _LONGEST_TAG)
        answer += text
        close = None if settled else _lone_closing_tag(answer, searched, at_end=at_end)
        if close is not None:
            settled = True
            yield WasReasoning(answer[: close[0]].strip())
            answer = text = answer[close[1]:].lstrip()
        if text:
            yield Content(text)

    for event in events:
        if isinstance(event, Content):
            sorted_out = list(sort(*splitter.feed(event.text)))
            yield from sorted_out or [Content("")]
            continue
        if isinstance(event, Reasoning):
            settled = True
        elif isinstance(event, Finish):
            yield from sort(*splitter.flush(), at_end=True)
        yield event
    yield from sort(*splitter.flush(), at_end=True)


def _lone_closing_tag(text: str, start: int, *, at_end: bool) -> tuple[int, int] | None:
    """Where a closing tag starts and ends that no opening tag belongs to.

    It must begin or end its line, as models write it. One in a code block, or after an opening tag, is being quoted.
    """
    for opening, closing in REASONING_TAG_PAIRS:
        i = text.find(closing, start)
        if i < 0:
            continue
        before, end = text[:i], i + len(closing)
        begins_line = not before.strip() or before.endswith("\n")
        ends_line = text[end : end + 1] in ("\r", "\n") or (at_end and end == len(text))
        if (begins_line or ends_line) and opening not in before and before.count("```") % 2 == 0:
            return i, end
    return None
