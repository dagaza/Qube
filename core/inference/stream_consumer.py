"""What a turn makes of a streamed reply (external inference plan, §5.7, CD22, C7c). Without Qt: it reports through callbacks.

The answer goes to the chat and, sentence by sentence, to the voice. Reasoning is shown in its own block; it is never
spoken or part of the answer, and is left when it only repeats itself, as on the built-in engine.
"""
from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Protocol

from core.inference.connections import InferenceConnection, model_name
from core.inference.errors import Failure, RequestFailed, from_end, from_stream
from core.inference.reasoning import WasReasoning, separate
from core.inference.sse import AnsweredBy, Content, Finish, Reasoning, StreamError, StreamEvent, Usage
from core.inference.stream_reader import Opened, Retrying
from core.output_artifact_strip import strip_output_artifacts
from core.reasoning_channel import CUT_SHORT_LOOP, REASONING_STREAM_EXTRA_S
from core.stream_repetition_guard import create_stream_repetition_guard

logger = logging.getLogger("Qube.LLM")


@dataclass(frozen=True)
class StreamCallbacks:
    first_text: Callable[[float], None]  # milliseconds since the consumer was made
    text: Callable[[str], None]
    replaced: Callable[[str], None]  # all the text shown so far was reasoning; this is the answer's beginning
    sentence: Callable[[str], None]  # to be spoken
    speech_dropped: Callable[[], None]  # the sentences so far were reasoning
    reasoning: Callable[[str], None]
    reasoning_ended: Callable[[dict[str, Any]], None]  # seconds, tokens, cut_short
    retrying: Callable[[Retrying | None], None]  # None: after all, the server accepted the request


class Guard(Protocol):
    trip_reason: str | None

    def observe(self, delta: str) -> bool: ...


@dataclass
class TurnResult:
    text: str = ""  # the answer
    raw_text: str = ""  # before artifacts were taken out
    unspoken: str = ""  # the last sentence, when nothing ended it
    reasoned: bool = False
    unmarked_reasoning: bool = False  # it looked like the answer until its closing tag
    finish: str | None = None  # the server's reason; None without an end
    usage: Usage | None = None  # the server's own counts
    failure: Failure | None = None
    guard: str = ""  # the guard that ended the reply, as the reason to teach the memory nothing
    tokens: int = 0  # of the answer, estimated
    first_text_at: float | None = None
    started_at: float = 0.0
    first_reasoning_at: float | None = None
    first_answer_at: float | None = None  # later than ``first_text_at`` when the first text was reasoning
    answered_by: str = ""  # the model's name, as the server gives it
    retries: list[str] = field(default_factory=list)  # why each earlier try failed, as a failure's kind
    stopped_thinking: bool = False  # left at the first thought, which nobody wanted ("unknown" in ``run``)
    in_circles: bool = False  # left because the thinking only repeated itself (CV123)
    answer_as_reasoning: bool = False  # the answer came in the field for reasoning, and is in ``text`` all the same


class TurnStreamConsumer:
    """One reply. ``result`` holds what there is so far, also when ``run`` is left by an exception."""

    def __init__(self, on: StreamCallbacks, *, guards: Callable[[], tuple[Guard, Guard]], time_limit_s: float) -> None:
        """``guards`` makes a new repetition guard and degeneration observer: the answer may have to start afresh."""
        self.result = TurnResult(started_at=time.time())
        self._on = on
        self._new_guards = guards
        self._time_limit_s = time_limit_s
        self._reasoning_since: float | None = None
        self._reasoning_tokens = 0
        self._reasoning_ended = False
        self._replace_shown = False
        self._answer_limit: int | None = None
        self._unmarked = self._without_thinking = self._is_off = self._finding_out = False
        self._thought_guard: Guard = create_stream_repetition_guard()
        self._thoughts = ""  # what came in the field for reasoning
        self._answer_pieces = 0

    def run(self, events: Iterable[Opened | Retrying | StreamEvent], connection: InferenceConnection, *, bound: str = "setting",
            answer_limit: int | None = None, unmarked: bool = False, instead_of: TurnResult | None = None, off: str = "") -> TurnResult:
        """``bound`` is what limits the reply's length: see ``errors.from_end``. ``answer_limit``: the most tokens for the
        answer alone, where the request had room for thinking too. ``unmarked``: this model's thinking looks like the
        answer until its closing tag, so nothing is counted before that. ``instead_of``: an earlier reply that was
        nothing but thinking. This one was asked for without: if the model thinks all the same, leave and show nothing.
        ``off``: the user wants no thinking, and the request holds a switch. "trial": leave as well if it doesn't work.
        "known": it has worked before, so a whole reply that arrives as reasoning is the answer (CD60). "unknown": the request
        holds no switch, as nobody knows yet whether the model thinks; if the reply begins with a thought, leave."""
        self._answer_limit, self._unmarked, self._without_thinking = answer_limit, unmarked, instead_of is not None or off == "trial"
        self._is_off, self._finding_out = off == "known", off == "unknown"
        self._replace_shown = instead_of is not None and instead_of.first_text_at is not None  # its thinking looked like an answer
        result = self.result
        try:
            self._read(events, connection)
        except RequestFailed as e:
            result.failure = e.failure
        finally:
            self._end_reasoning()
        if not result.text.strip() and result.finish == "stop" and self._thoughts.strip():
            result.answer_as_reasoning, result.reasoned, result.first_reasoning_at = True, False, None
            self._text(self._thoughts.strip())
        result.raw_text = result.text
        if result.text:
            result.text = strip_output_artifacts(result.text, harmony_active=False)
        if result.failure is None and not result.guard:
            result.failure = from_end(connection, text=result.text, reasoned=result.reasoned, finish=result.finish, bound=bound,
                                      in_circles=result.in_circles)
        return result

    def _read(self, events: Iterable[Opened | Retrying | StreamEvent], connection: InferenceConnection) -> None:
        result = self.result
        since, waited = time.time(), False
        self._repetition, self._degeneration = self._new_guards()
        if self._without_thinking and self._unmarked:  # only the end tells whether it is an answer
            events = list(events)
            if any(isinstance(e, WasReasoning) and e.text.strip() for e in separate(events)):
                result.reasoned = True
                return
        for event in separate(self._noted(events) if self._is_off else events):
            if isinstance(event, Opened):
                since = time.time()
                if waited:
                    self._on.retrying(None)
                continue
            if isinstance(event, Retrying):
                waited = True
                result.retries.append(event.failure.kind)
                self._on.retrying(event)
                continue
            if time.time() - since > self._time_limit_s:
                logger.error("[LLM] SSE stream exceeded wall-time cap; closing.")
                return
            if isinstance(event, AnsweredBy):
                result.answered_by = event.model
                if connection.model and event.model != connection.model:  # LM Studio, for a name it doesn't know (CV41)
                    logger.warning(
                        "[LLM] %s answers with the model %s, not the chosen %s", connection.label, model_name(event.model), model_name(connection.model)
                    )
            elif isinstance(event, Finish):
                result.finish = event.reason
            elif isinstance(event, Usage):
                result.usage = event
            elif isinstance(event, StreamError):
                result.failure = from_stream(event, connection)
                return
            elif isinstance(event, Reasoning) and self._without_thinking:
                if event.text.strip():  # an empty block is what some templates put there instead
                    result.reasoned = True
                    return
            elif isinstance(event, Reasoning) and self._finding_out and not result.text.strip() and event.text.strip():
                result.reasoned = result.stopped_thinking = True
                return
            elif isinstance(event, Reasoning):
                if (self._is_off or self._finding_out) and self._reasoning_since is None and not event.text.strip():
                    continue  # likewise
                self._reasoning(event.text, time.time())
                if self._thought_guard.observe(event.text):
                    logger.warning("[LLM] The model thinks in circles (%s); leaving the reply.", self._thought_guard.trip_reason)
                    result.in_circles = True
                    return
            elif isinstance(event, WasReasoning):
                self._start_afresh(event.text)
            elif isinstance(event, Content) and event.text:
                if self._is_long_enough():
                    result.finish = "length"
                    return
                self._text(event.text)
                if self._is_degenerate(event.text):
                    return

    def _noted(self, events: Iterable[Opened | Retrying | StreamEvent]) -> Iterable[Opened | Retrying | StreamEvent]:
        for event in events:
            if isinstance(event, Reasoning):
                self._thoughts += event.text
            yield event

    def _text(self, piece: str) -> None:
        result = self.result
        self._end_reasoning()
        if result.first_text_at is None:
            self._on.first_text((time.time() - result.started_at) * 1000)
            result.first_text_at = time.time()
        if result.first_answer_at is None:
            result.first_answer_at = time.time()
        result.unspoken += piece
        result.text += piece
        result.tokens += _tokens(piece)
        if self._replace_shown:
            self._replace_shown = False
            self._on.replaced(result.text)
        else:
            self._on.text(piece)
        if any(p in piece for p in ".!?"):
            self._on.sentence(result.unspoken)
            result.unspoken = ""

    def _is_long_enough(self) -> bool:
        """Whether the answer has all its tokens before this piece. A server sends one for each token, or fewer: this never
        ends an answer too early."""
        if self._answer_limit is None or (self._unmarked and self._reasoning_since is None):
            return False
        self._answer_pieces += 1
        return self._answer_pieces > self._answer_limit

    def _is_degenerate(self, piece: str) -> bool:
        if self._repetition.observe(piece):
            logger.error("[LLM] SSE stream degeneration detected (%s); cancelling.", self._repetition.trip_reason)
            self.result.guard = "stream_repetition_cancelled"
        elif self._degeneration.observe(piece):
            logger.error("[LLM] Output degeneration HIGH during stream (%s); cancelling.", self._degeneration.trip_reason)
            self.result.guard = "output_degeneration_stream_cancelled"
        return bool(self.result.guard)

    def _start_afresh(self, thought: str) -> None:
        """The text so far was reasoning."""
        result = self.result
        result.unmarked_reasoning = True
        self._answer_pieces = 0
        if thought:
            self._reasoning(thought, result.first_text_at or time.time())
            self._end_reasoning()
        result.text = result.unspoken = ""
        result.first_answer_at = None
        self._replace_shown = result.first_text_at is not None
        self._repetition, self._degeneration = self._new_guards()
        self._on.speech_dropped()

    def _reasoning(self, piece: str, since: float) -> None:
        if self._reasoning_since is None:
            self._reasoning_since = self.result.first_reasoning_at = since
            self._time_limit_s += REASONING_STREAM_EXTRA_S
            self.result.reasoned = True
        self._reasoning_tokens += _tokens(piece)
        self._on.reasoning(piece)

    def _end_reasoning(self) -> None:
        if self._reasoning_since is None or self._reasoning_ended:
            return
        self._reasoning_ended = True
        seconds = round(max(0.0, time.time() - self._reasoning_since), 1)
        self._on.reasoning_ended({"seconds": seconds, "tokens": self._reasoning_tokens, "cut_short": CUT_SHORT_LOOP if self.result.in_circles else ""})


def _tokens(text: str) -> int:
    return len(text.split())  # an estimate for the display, as on the built-in engine
