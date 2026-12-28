"""Models that think before they answer: helper jobs, and the switches (external inference plan, §5.10, C11a, C17a; CD18, CD48, CD60).

A helper job has a small limit, and such a model can use all of it for thinking (CV19). No server says beforehand whether
its model thinks, so nothing is sent to find out: only after a reply that was all thinking is the job sent again, with the
switches that servers know for turning it off (CV60).
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from core.inference.errors import Failure, RequestFailed

SWITCHES: dict[str, dict[str, Any]] = {
    "effort": {"reasoning_effort": "none"},  # new vLLM, SGLang, llama-server, Ollama; LM Studio where the model allows it
    "template": {"chat_template_kwargs": {"enable_thinking": False}},  # older vLLM and llama-server
}
WHEN_ASKED: dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": True, "thinking": True}}
"""For models that think only when a request asks for it (``thinks_when_asked``): Gemma 4 knows the first name, Granite 3.2 and
DeepSeek-V3.1 the second (CV87). Servers ignore the other. Never ``reasoning_effort``, which others refuse (CV82)."""
STAYS = "stays"  # neither turns it off
CHAT_ALLOWANCE_TOKENS = 4096  # a chat reply's room for thinking, on top of its limit (CD18)


@dataclass(frozen=True)
class JobReply:
    text: str
    finish: str = ""
    reasoned: bool = False
    thoughts: str = ""  # what came in the field for reasoning, not between tags

    @property
    def only_thinking(self) -> bool:
        return self.reasoned and not self.text.strip()


def not_known_to(failure: Failure) -> bool:
    """Whether the server refused a switch. LiteLLM does so with a 500 (CV60)."""
    return failure.kind in ("Refused", "ServerError")


def thinks_by_itself(facts: Mapping[str, Any]) -> str:
    """How the model's thinking arrives when a request doesn't mention it: "marked", "unmarked" or, if it doesn't think, ""."""
    return "" if facts.get("thinks_when_asked") else str(facts.get("thinks") or "")


def asks_for(facts: Mapping[str, Any], wanted: bool | None) -> dict[str, Any]:
    """What a request holds so that the model thinks, when the user wants that and it does so only when asked (C17c)."""
    return WHEN_ASKED if wanted and facts.get("thinks_when_asked") else {}


def switches_for(facts: Mapping[str, Any], wanted: bool | None) -> list[str]:
    """The switches to try for a chat reply, the one that is known to work first. ``wanted``: whether the user wants the model
    to think, None when nobody asked them. Only "no" needs a switch, and only for a model that thinks by itself."""
    if wanted is not False or not thinks_by_itself(facts):
        return []
    return sorted(SWITCHES, key=lambda name: name != facts.get("thinking_off"))


def ask(send: Callable[[dict[str, Any], int], JobReply], known: str, learn: Callable[[str], None], *,
        may_think: bool = False, cancelled: Callable[[], bool] = lambda: False) -> JobReply:
    """A job's reply, asked for again while it is nothing but thinking: with each switch, then with twice the limit.

    ``send(fields, times)`` sends the job with these fields and so many times its limit. ``known`` is what an earlier job
    learned about the model: a switch that works, ``STAYS`` or "". ``may_think``: the first try leaves thinking on, also
    where a switch is known.
    """
    left = list(SWITCHES)
    refused = False
    if known in SWITCHES and not may_think:
        reply = _with(known, send)
        refused = reply is None
        if reply is not None:
            left.remove(known)
            if not reply.only_thinking or cancelled():
                return reply
            if (answer := _as_answer(reply)) is not None:
                return answer
    if known == STAYS and not may_think:
        return send({}, 2)
    if len(left) == len(SWITCHES):
        reply = send({}, 1)
        if refused:
            learn("")  # it works without: another model or server answers under this name now
            known = ""
        if not reply.only_thinking or cancelled():
            return reply
    if known == STAYS:
        return send({}, 2)
    left.sort(key=lambda name: name != known)
    for name in left:
        reply = _with(name, send)
        if reply is None:
            continue
        if cancelled():
            return reply
        if not reply.only_thinking:
            if not reply.reasoned:
                learn(name)
            return reply
        if name == known and (answer := _as_answer(reply)) is not None:
            return answer
    learn(STAYS)
    return send({}, 2)


def ask_without(send: Callable[[dict[str, Any], int], JobReply], ways: list[str], known: str, learn: Callable[[str], None], *,
                cancelled: Callable[[], bool] = lambda: False) -> JobReply | None:
    """The reply to a job that the user wants without thinking, asked for with each of ``ways`` until one brings text; None
    when none did. A text that the model thought about all the same is kept: a report takes minutes."""
    for name in ways:
        reply = _with(name, send)
        if reply is None:
            continue
        if cancelled():
            return reply
        if reply.only_thinking:
            if name == known and (answer := _as_answer(reply)) is not None:
                return answer
            continue
        if reply.reasoned:
            learn(STAYS)
        elif name != known and reply.text.strip():
            learn(name)
        return reply
    return None


def _with(name: str, send: Callable[[dict[str, Any], int], JobReply]) -> JobReply | None:
    """None when the server refuses the switch."""
    try:
        return send(SWITCHES[name], 1)
    except RequestFailed as e:
        if not_known_to(e.failure):
            return None
        raise


def _as_answer(reply: JobReply) -> JobReply | None:
    """With thinking off, a whole text in the field for reasoning is the answer: nobody asked for thinking (CV53, CD48)."""
    return replace(reply, text=reply.thoughts) if reply.finish == "stop" and reply.thoughts.strip() else None
