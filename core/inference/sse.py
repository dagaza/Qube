"""The one parser for streamed replies of OpenAI-compatible servers (external inference plan, §5.6, C4a)."""
from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

_MAX_BROKEN_IN_A_ROW = 20


@dataclass(frozen=True)
class Content:
    """A piece of the answer. Empty for a chunk that carries nothing, which still shows that the server is at work."""

    text: str


@dataclass(frozen=True)
class Reasoning:
    """A piece of the reasoning, where the server sends it in a field of its own."""

    text: str


@dataclass(frozen=True)
class Finish:
    """The reply has ended. Without a reason when the server only sent ``[DONE]``."""

    reason: str


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int | None
    completion_tokens: int | None  # reasoning included
    cached_tokens: int | None = None  # of the prompt, already known to the server
    reasoning_tokens: int | None = None


@dataclass(frozen=True)
class AnsweredBy:
    """The model the server says it answers with. Once, before anything else."""

    model: str


@dataclass(frozen=True)
class StreamError:
    message: str
    code: Any = None
    param: str | None = None
    window: int | None = None  # llama-server's fields for a prompt that is too long
    prompt_tokens: int | None = None


StreamEvent = Content | Reasoning | Finish | Usage | AnsweredBy | StreamError


def lines(pieces: Iterable[bytes]) -> Iterator[bytes]:
    """A reply's lines, each as soon as it is whole. ``httpx`` would also split inside a text, at U+2028 (CV55)."""
    rest = b""
    for piece in pieces:
        found = (rest + piece).splitlines(keepends=True)
        rest = found.pop() if found and not found[-1].endswith(b"\n") else b""
        yield from found
    if rest:
        yield rest


def parse(lines: Iterable[bytes | str]) -> Iterator[StreamEvent]:
    """The events of a reply's raw lines, up to ``[DONE]`` or an error.

    Lines come as bytes and are UTF-8, whatever the headers say (CV34).
    """
    named = finished = False
    broken = 0
    for raw in lines:
        line = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
        if not line.startswith("data:"):
            continue  # a blank line, a comment, or an event's name
        data = line[5:].strip()
        if data == "[DONE]":
            if not finished:
                yield Finish("")
            return
        try:
            packet = json.loads(data)
        except json.JSONDecodeError:
            packet = None
        if not isinstance(packet, dict):
            broken += 1
            if broken > _MAX_BROKEN_IN_A_ROW:
                yield StreamError("The server's reply can't be read.")
                return
            continue
        broken = 0
        if packet.get("error"):
            yield error_of(packet["error"])
            return
        if not named and isinstance(packet.get("model"), str) and packet["model"]:
            named = True
            yield AnsweredBy(packet["model"])
        for event in _choice(packet.get("choices")):
            finished = finished or isinstance(event, Finish)
            yield event
        if isinstance(packet.get("usage"), dict):
            yield usage_of(packet["usage"])


def usage_of(usage: dict[str, Any]) -> Usage:
    return Usage(_count(usage, "prompt_tokens"), _count(usage, "completion_tokens"),
                 _count(usage.get("prompt_tokens_details"), "cached_tokens"),
                 _count(usage.get("completion_tokens_details"), "reasoning_tokens"))


def _choice(choices: Any) -> Iterator[StreamEvent]:
    """No choices is no error: Azure's first chunk and a usage chunk have none (CV5)."""
    choice = choices[0] if isinstance(choices, list) and choices else None
    if not isinstance(choice, dict):
        return
    delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
    reasoning = _text(delta, "reasoning_content") or _text(delta, "reasoning")
    content = _text(delta, "content")
    finish = choice.get("finish_reason")
    if reasoning:
        yield Reasoning(reasoning)
    if content or not (reasoning or finish):
        yield Content(content)
    if finish:
        yield Finish(str(finish))


def _text(delta: dict[str, Any], field: str) -> str:
    value = delta.get(field)
    return value if isinstance(value, str) else ""


def _count(usage: Any, field: str) -> int | None:
    return usage[field] if isinstance(usage, dict) and isinstance(usage.get(field), int) else None


def error_of(error: Any) -> StreamError:
    """OpenAI's servers send an object, LM Studio sometimes a bare string (CV42)."""
    if not isinstance(error, dict):
        return StreamError(str(error))
    return StreamError(str(error.get("message") or error), error.get("code"), error.get("param"),
                       _count(error, "n_ctx"), _count(error, "n_prompt_tokens"))
