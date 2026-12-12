"""Reasoning ("Think") channel for thinking-capable models on the internal engine.

Some chat templates open the reasoning block themselves: with ``enable_thinking``
on, Qwen3.5's template ends the prompt with ``<think>\\n``, so the model's output
starts inside the block and never writes an opening tag. Other models (Qwen3)
write ``<think>`` themselves. Either way the stream holds reasoning, a closing
tag, then the answer.

This module splits that stream into two channels at its source, so everything
that consumes the answer (stream guards, the output check, speech, the saved
reply, the next turn's history) sees the answer only, and the reasoning goes to
its own display. It also bounds the reasoning: when the reasoning runs past its
token or time budget, or loops, the block is closed and the model is asked for
the answer, so a reply always arrives.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional

from core.redacted_thinking_filter import _longest_suffix_that_is_prefix_of

REASONING_TAG_PAIRS: tuple[tuple[str, str], ...] = (
    ("<think>", "</think>"),
    ("<thinking>", "</thinking>"),
    ("<redacted_thinking>", "</redacted_thinking>"),
)
_OPEN_TAGS = tuple(o for o, _ in REASONING_TAG_PAIRS)
_CLOSE_TAGS = tuple(c for _, c in REASONING_TAG_PAIRS)
_CLOSE_BY_OPEN = dict(REASONING_TAG_PAIRS)

# Defaults for the reasoning budget. The time budget counts from the first
# reasoning token, so reading the prompt does not use it up.
REASONING_TOKEN_BUDGET = 2048
REASONING_TIME_BUDGET_S = 300.0
# The engine's and the chat worker's stream caps are raised by this much on a
# turn that reasons, so the answer keeps the time it has without Think.
REASONING_STREAM_EXTRA_S = REASONING_TIME_BUDGET_S
# Appended to the reasoning when it is cut short, before the closing tag.
FORCED_CLOSE_NOTE = "\n\nConsidering the limited time, I have to give the answer now.\n"

CUT_SHORT_TOKENS = "tokens"
CUT_SHORT_TIME = "time"
CUT_SHORT_LOOP = "loop"
CUT_SHORT_ENDED = "ended"


def prompt_opens_reasoning(prompt: str) -> Optional[str]:
    """The closing tag to wait for when ``prompt`` ends inside an open reasoning block.

    True only when the last opening tag in the prompt is followed by nothing but
    whitespace (the template pre-filled it). An empty block the template closed
    itself (``<think>\\n\\n</think>\\n\\n``, thinking off) returns ``None``.
    """
    text = prompt or ""
    best_idx = -1
    best_open = ""
    for open_tag in _OPEN_TAGS:
        idx = text.rfind(open_tag)
        if idx > best_idx:
            best_idx = idx
            best_open = open_tag
    if best_idx < 0:
        return None
    if text[best_idx + len(best_open) :].strip():
        return None
    return _CLOSE_BY_OPEN[best_open]


def _last_closing_tag_on_own_line(text: str) -> tuple[int, int]:
    """``(index, length)`` of the last closing tag with a line break (or the text's
    edge) right before or after it; ``(-1, 0)`` when there is none."""
    best = (-1, 0)
    for tag in _CLOSE_TAGS:
        start = 0
        while True:
            idx = text.find(tag, start)
            if idx < 0:
                break
            after = idx + len(tag)
            before_ok = idx == 0 or text[idx - 1] == "\n"
            after_ok = after >= len(text) or text[after] in "\r\n"
            if (before_ok or after_ok) and idx > best[0]:
                best = (idx, len(tag))
            start = idx + 1
    return best


def split_saved_reply(text: str) -> tuple[str, str]:
    """``(reasoning, answer)`` of a saved reply that still carries reasoning.

    Replies saved before the reasoning channel hold the reasoning, a closing tag
    on its own line, then the answer (the opening tag was in the prompt, or opens
    the reply). Tags mentioned inside a sentence are text, as in the splitter.
    Without such a closing tag the reply is all answer: ``("", text)``.
    """
    t = text or ""
    idx, length = _last_closing_tag_on_own_line(t)
    if idx < 0:
        return "", t
    reasoning = t[:idx]
    lead = reasoning.lstrip()
    for open_tag in _OPEN_TAGS:
        if lead.startswith(open_tag):
            reasoning = lead[len(open_tag) :]
            break
    return reasoning.strip(), t[idx + length :].lstrip()


def strip_saved_reasoning(text: str) -> str:
    """The answer part of a saved reply that still carries reasoning (see
    :func:`split_saved_reply`); text without such reasoning is returned unchanged."""
    return split_saved_reply(text)[1]


class ReasoningChannelSplitter:
    """Split streamed model text into (reasoning, answer) pieces.

    Tags may be split across chunks. ``opened_close_tag`` is the closing tag to
    wait for when the prompt itself opened the block (see
    :func:`prompt_opens_reasoning`); otherwise the splitter starts in the answer
    and enters reasoning only when the output opens with a reasoning tag.

    A closing tag ends the reasoning only on its own line (a line break right
    before or after it), as models write it; a tag the model quotes inside its
    reasoning ("You may use <think>...</think>", `</think>`) stays reasoning text.
    Once the answer has begun, tags in it are plain text. The whitespace right
    after a block is trimmed.
    """

    def __init__(self, opened_close_tag: Optional[str] = None) -> None:
        self.in_reasoning = opened_close_tag is not None
        self.opened_by_prompt = opened_close_tag is not None
        self.saw_reasoning = opened_close_tag is not None
        self.reasoning_closed = False
        self.reasoning_text = ""
        self.answer_text = ""
        self.raw_text = ""
        self._close_tag = opened_close_tag or ""
        self._buf = ""
        self._trim_answer_lead = False

    @property
    def close_tag(self) -> str:
        return self._close_tag or "</think>"

    def _emit_reasoning(self, piece: str, out: list[str]) -> None:
        if piece:
            self.reasoning_text += piece
            out.append(piece)

    def _emit_answer(self, piece: str, out: list[str]) -> None:
        if not piece:
            return
        if self._trim_answer_lead:
            piece = piece.lstrip()
            if not piece:
                return
            self._trim_answer_lead = False
        self.answer_text += piece
        out.append(piece)

    def _close_reasoning(self) -> None:
        self.in_reasoning = False
        self.reasoning_closed = True
        self._trim_answer_lead = True

    def _scan_reasoning(self, out: list[str], *, at_end: bool = False) -> bool:
        """Emit reasoning up to an accepted closing tag; True when the block closed."""
        tag = self._close_tag
        start = 0
        while True:
            idx = self._buf.find(tag, start)
            if idx < 0:
                hold = 0 if at_end else _longest_suffix_that_is_prefix_of(self._buf, tag)
                cut = len(self._buf) - hold
                self._emit_reasoning(self._buf[:cut], out)
                self._buf = self._buf[cut:]
                return False
            after = idx + len(tag)
            if idx > 0:
                line_before = self._buf[idx - 1] == "\n"
            else:
                line_before = not self.reasoning_text or self.reasoning_text.endswith("\n")
            if after >= len(self._buf) and not line_before and not at_end:
                # Cannot tell a quoted tag yet: wait for the next character.
                self._emit_reasoning(self._buf[:idx], out)
                self._buf = self._buf[idx:]
                return False
            line_after = after >= len(self._buf) or self._buf[after] in "\r\n"
            if line_before or line_after:
                self._emit_reasoning(self._buf[:idx], out)
                self._buf = self._buf[after:]
                self._close_reasoning()
                return True
            start = idx + 1

    def _scan_answer(self, out: list[str], *, at_end: bool = False) -> bool:
        """Emit answer text; True when the output opened a reasoning block."""
        if self.answer_text.strip() or self.reasoning_closed:
            self._emit_answer(self._buf, out)
            self._buf = ""
            return False
        lead = self._buf.lstrip()
        for open_tag in _OPEN_TAGS:
            if lead.startswith(open_tag):
                self._buf = lead[len(open_tag) :]
                self.in_reasoning = True
                self.saw_reasoning = True
                self._close_tag = _CLOSE_BY_OPEN[open_tag]
                return True
        if not at_end and lead and any(t.startswith(lead) for t in _OPEN_TAGS):
            return False  # may still become an opening tag
        if not lead and not at_end:
            return False  # only whitespace so far
        self._emit_answer(self._buf, out)
        self._buf = ""
        return False

    def feed(self, chunk: str) -> tuple[str, str]:
        if not chunk:
            return "", ""
        self.raw_text += chunk
        self._buf += chunk
        reasoning: list[str] = []
        answer: list[str] = []
        while True:
            if self.in_reasoning:
                if not self._scan_reasoning(reasoning):
                    break
                continue
            if not self._scan_answer(answer):
                break
        return "".join(reasoning), "".join(answer)

    def settle(self) -> tuple[str, str]:
        """At the end of a stream: resolve a closing tag held for its next character."""
        reasoning: list[str] = []
        answer: list[str] = []
        if self.in_reasoning and self._buf.startswith(self._close_tag):
            self._scan_reasoning(reasoning, at_end=True)
        return "".join(reasoning), "".join(answer)

    def flush(self) -> tuple[str, str]:
        """Emit what is held back at the end of the stream."""
        reasoning: list[str] = []
        answer: list[str] = []
        r0, a0 = self.settle()
        if self.in_reasoning:
            self._emit_reasoning(self._buf, reasoning)
            self._buf = ""
        else:
            self._scan_answer(answer, at_end=True)
        return r0 + "".join(reasoning), a0 + "".join(answer)

    def force_close(self) -> tuple[str, str]:
        """Close an open block early.

        Returns ``(reasoning_tail, continuation)``: the held-back reasoning to
        display, and the text to append to the prompt (everything the model wrote
        so far, a short note and the closing tag) so the model goes on with its
        answer.
        """
        tail: list[str] = []
        if self.in_reasoning:
            self._emit_reasoning(self._buf, tail)
            self._buf = ""
        continuation = (
            self.raw_text.rstrip() + FORCED_CLOSE_NOTE + self.close_tag + "\n\n"
        )
        self._close_reasoning()
        return "".join(tail), continuation


@dataclass
class ReasoningStreamResult:
    answer_text: str
    reasoning_text: str
    raw_text: str
    finish_reason: str
    saw_reasoning: bool
    reasoning_tokens: int
    reasoning_seconds: float
    answer_tokens: int
    cut_short: str
    continued: bool


def _chunk_delta(chunk: Any) -> tuple[str, Optional[str]]:
    try:
        ch0 = chunk.get("choices", [{}])[0]
        return str(ch0.get("text") or ""), ch0.get("finish_reason")
    except Exception:
        return "", None


def run_reasoning_stream(
    first_stream: Iterable[Any],
    *,
    splitter: ReasoningChannelSplitter,
    start_continuation: Callable[[str], Iterable[Any]],
    on_reasoning: Callable[[str], None],
    on_answer: Callable[[str], None],
    on_reasoning_end: Callable[[dict], None],
    should_abort: Callable[[], Optional[str]],
    answer_token_budget: int,
    reasoning_token_budget: int = REASONING_TOKEN_BUDGET,
    reasoning_time_budget_s: float = REASONING_TIME_BUDGET_S,
    on_raw_chunk: Optional[Callable[[str, Optional[str]], None]] = None,
    clock: Callable[[], float] = time.monotonic,
) -> ReasoningStreamResult:
    """Consume a completion stream through the reasoning channel.

    ``should_abort`` returns a reason (for example ``"cancelled"``) to stop at
    once. When the reasoning passes a budget, loops, or the stream ends while it
    is still open, the block is closed and ``start_continuation`` is called once
    with the text to append to the prompt; its stream supplies the answer.
    ``answer_token_budget`` limits the answer alone (finish ``"length"``).
    """
    from core.stream_repetition_guard import create_stream_repetition_guard

    loop_guard = create_stream_repetition_guard()
    reasoning_tokens = 0
    answer_tokens = 0
    reasoning_started: Optional[float] = clock() if splitter.in_reasoning else None
    reasoning_ended: Optional[float] = None
    ended_reported = False
    cut_short = ""
    finish = ""
    continued = False
    stream: Iterable[Any] = first_stream

    def _report_end() -> None:
        nonlocal ended_reported, reasoning_ended
        if ended_reported or not splitter.saw_reasoning:
            return
        ended_reported = True
        reasoning_ended = clock()
        seconds = (
            max(0.0, reasoning_ended - reasoning_started)
            if reasoning_started is not None
            else 0.0
        )
        on_reasoning_end(
            {
                "seconds": round(seconds, 1),
                "tokens": reasoning_tokens,
                "cut_short": cut_short,
            }
        )

    while True:
        need_close = ""
        for chunk in stream:
            abort = should_abort()
            if abort:
                finish = abort
                break
            delta, fr = _chunk_delta(chunk)
            if on_raw_chunk is not None:
                on_raw_chunk(delta, fr)
            if delta:
                was_reasoning = splitter.in_reasoning
                r, a = splitter.feed(delta)
                if was_reasoning or splitter.in_reasoning:
                    reasoning_tokens += 1
                    if reasoning_started is None:
                        reasoning_started = clock()
                else:
                    answer_tokens += 1
                if r:
                    on_reasoning(r)
                    if splitter.in_reasoning and loop_guard.observe(r):
                        need_close = CUT_SHORT_LOOP
                if splitter.reasoning_closed and not splitter.in_reasoning:
                    _report_end()
                if a:
                    on_answer(a)
                if answer_tokens >= max(1, int(answer_token_budget)):
                    finish = "length"
                    break
                if splitter.in_reasoning and not need_close:
                    if reasoning_tokens >= max(1, int(reasoning_token_budget)):
                        need_close = CUT_SHORT_TOKENS
                    elif (
                        reasoning_started is not None
                        and clock() - reasoning_started >= reasoning_time_budget_s
                    ):
                        need_close = CUT_SHORT_TIME
                if need_close:
                    break
            if fr in ("stop", "length"):
                finish = str(fr)
                break
        close = getattr(stream, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass
        if not need_close and finish in ("", "stop", "length") and splitter.in_reasoning:
            # The stream ended: a closing tag held for its next character closes here.
            r, a = splitter.settle()
            if r:
                on_reasoning(r)
            if not splitter.in_reasoning:
                _report_end()
            if a:
                on_answer(a)
        if finish not in ("", "stop", "length") or not splitter.in_reasoning or continued:
            break
        cut_short = need_close or CUT_SHORT_ENDED
        tail, continuation = splitter.force_close()
        if tail:
            on_reasoning(tail)
        _report_end()
        continued = True
        finish = ""
        stream = start_continuation(continuation)

    r, a = splitter.flush()
    if r:
        on_reasoning(r)
    if a:
        on_answer(a)
    _report_end()
    seconds = 0.0
    if reasoning_started is not None:
        seconds = max(0.0, (reasoning_ended or clock()) - reasoning_started)
    return ReasoningStreamResult(
        answer_text=splitter.answer_text,
        reasoning_text=splitter.reasoning_text,
        raw_text=splitter.raw_text,
        finish_reason=finish,
        saw_reasoning=splitter.saw_reasoning,
        reasoning_tokens=reasoning_tokens,
        reasoning_seconds=round(seconds, 1),
        answer_tokens=answer_tokens,
        cut_short=cut_short,
        continued=continued,
    )


__all__ = [
    "CUT_SHORT_ENDED",
    "CUT_SHORT_LOOP",
    "CUT_SHORT_TIME",
    "CUT_SHORT_TOKENS",
    "FORCED_CLOSE_NOTE",
    "REASONING_STREAM_EXTRA_S",
    "REASONING_TAG_PAIRS",
    "REASONING_TIME_BUDGET_S",
    "REASONING_TOKEN_BUDGET",
    "ReasoningChannelSplitter",
    "ReasoningStreamResult",
    "prompt_opens_reasoning",
    "run_reasoning_stream",
    "split_saved_reply",
    "strip_saved_reasoning",
]
