"""When a server refuses a field of a chat request, or the system message (external inference plan, §5.4, C10c; CD11, CD47).

``lesson`` reads from the refusal what the server doesn't take, and ``adapt`` leaves that out of a request. The client
keeps a lesson only once the server has accepted a request without it, for that connection and model.
"""
from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from core.inference.sse import StreamError

# What a request can do without. Never the messages or the model; the switches for thinking have ``thinking.py``.
_FIELDS = ("max_tokens", "temperature", "top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty", "cache_prompt")
_THE_VALUE = re.compile(r"(unsupported|invalid)[_ ]value|only the default", re.IGNORECASE)
_THE_FIELD = re.compile(r"unsupported|not support|unknown|unrecogni[sz]ed|unexpected|extra|not (permitted|allowed)|deprecated|\bboth\b", re.IGNORECASE)
_NO_SYSTEM = re.compile(r"only user and assistant roles(?!.{0,60}system)|system (role|message|prompt)s?( \w+)? not (supported|allowed)", re.IGNORECASE)


def adapt(body: dict[str, Any], known: Mapping[str, Any]) -> dict[str, Any]:
    """The request as this model's server takes it. ``known`` comes from the settings file, which anything can have edited."""
    refused = known.get("refused")
    refused = refused if isinstance(refused, dict) else {}
    adapted: dict[str, Any] = {}
    for name, value in body.items():
        without = refused.get(name) if name in _FIELDS else None
        if without is True and name == "max_tokens":
            adapted["max_completion_tokens"] = value  # OpenAI's newer name for it
        elif without is not True and not (isinstance(without, list) and value in without):
            adapted[name] = value
    if known.get("no_system") is True:
        adapted["messages"] = _without_system(body["messages"])
    return adapted


def lesson(refusal: StreamError, body: Mapping[str, Any], known: Mapping[str, Any]) -> dict[str, Any] | None:
    """What a refusal of ``body`` adds to what is ``known``; None when it is about something else.

    A field the server doesn't know is left out from now on. When it only refused the value, that value is.
    """
    said = f"{refusal.code or ''} {refusal.message}"
    if _NO_SYSTEM.search(said) and body["messages"] and body["messages"][0]["role"] == "system":
        return {"no_system": True}
    names = _named(refusal, body)
    whole = bool(_THE_FIELD.search(said)) and not _THE_VALUE.search(said)
    if len(names) > 1 and re.search(r"\bboth\b", said, re.IGNORECASE):
        names = names[1:]  # one or the other
    if "max_tokens" in names and not whole and "max_completion_tokens" not in said:
        names.remove("max_tokens")  # its value is too high for the model: the user has to know
    if not names:
        return None
    before = known.get("refused")
    refused = dict(before) if isinstance(before, dict) else {}
    for name in names:
        earlier = refused.get(name)
        refused[name] = True if whole or name == "max_tokens" else [*(earlier if isinstance(earlier, list) else ()), body[name]]
    return {"refused": refused}


def _named(refusal: StreamError, body: Mapping[str, Any]) -> list[str]:
    """The fields that the server complains about, of those Qube sent. Its own field for that goes before its words."""
    if refusal.param:
        name = str(refusal.param).rpartition(".")[2]  # vLLM: "body.top_p"
        return [name] if name in _FIELDS and name in body else []
    return [name for name in _FIELDS if name in body and re.search(rf"(?<!\w){name}(?!\w)", refusal.message)]


def _without_system(messages: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    """The system message's text at the head of the last question, as in Qube's own layout for such models."""
    if not messages or messages[0]["role"] != "system":
        return list(messages)
    system, rest = messages[0]["content"], list(messages[1:])
    last = next((i for i in reversed(range(len(rest))) if rest[i]["role"] == "user"), None)
    if last is None:
        return [*rest, {"role": "user", "content": system}]
    rest[last] = {**rest[last], "content": f"{system}\n\n{rest[last]['content']}"}
    return rest
