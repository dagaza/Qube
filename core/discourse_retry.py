"""
Retry requests: "Try again.", "Retry", "I turned it on, try now".

A retry names no subject of its own. Routing, live-web detection and web
search used to run on the literal phrase, so a web search for "Try again."
returned pages about a song of that name, and a retry sent right after the
user switched internet search on stayed in plain chat and never searched.
A retry stands for the previous question: the worker routes, searches and
answers the turn as that question.

Two tiers:

* ``is_retry_request`` — phrasings that ask for a retry whatever came
  before ("Try again.", "Go again", "Search for it now").
* ``is_retry_after_failure`` — phrasings that are a retry only right after a
  failed reply ("How about now?" after "I can't search the web right now").
  Elsewhere they mean something else: after "What was the population in
  1900?", "What about now?" asks about today.

A match covers the whole message, so a retry phrase inside a longer request
("try again with a shorter poem") is not a retry. English only.

Pure functions; no Qt, no I/O.
"""
from __future__ import annotations

import re
from typing import Any

from core.memory_filters import is_assistant_failure_message

# Openers that carry no request of their own: "Ok, try again", "Please retry".
_FILLER = r"(?:ok(?:ay)?|alright|all\s+right|right|sure|fine|great|good|cool|thanks|thank\s+you|yes|yeah|so|well|now|please|and|hm+)"

# What the user switched on: Qube's internet features, or "it" / "that".
_THING = (
    r"(?:(?:the|my)\s+)?"
    r"(?:hybrid(?:\s+internet)?(?:\s+mode)?|internet(?:\s+(?:search|access|mode))?|"
    r"web(?:\s+(?:search|mode|button))?|online\s+search|search|it|that|this)"
)

# "I turned it on", "I've switched on Hybrid Internet Mode", "web is on now".
_ENABLE_NOTICE = (
    r"(?:"
    r"i(?:'ve|\s+have)?\s+(?:just\s+|now\s+)?"
    r"(?:turned|switched|toggled|enabled|activated|put)\s+"
    r"(?:on\s+" + _THING + r"|" + _THING + r"(?:\s+(?:back\s+)?on)?)"
    r"|" + _THING + r"(?:\s+is|'s)\s+(?:now\s+)?(?:on|enabled|turned\s+on|switched\s+on)"
    r")(?:\s+now)?"
)

_IT = r"(?:it|that|this)"

# The retry itself.
_RETRY_CORE = (
    r"(?:(?:can|could|would|will)\s+you\s+)?(?:please\s+)?"
    r"(?:"
    r"(?:try|check|search(?:\s+for)?|look|do|run|ask|go)\s+(?:" + _IT + r"\s+)?"
    r"(?:again|once\s+more|one\s+more\s+time)"
    r"|look\s+(?:" + _IT + r"\s+)?up\s+(?:again|once\s+more|one\s+more\s+time)"
    r"|re-?(?:try|do)(?:\s+" + _IT + r")?"
    r"|(?:try|check|search(?:\s+for)?)(?:\s+" + _IT + r")?\s+now"
    r"|look\s+(?:" + _IT + r"\s+)?up\s+now"
    r"|(?:give\s+it|have)\s+(?:another|a\s+second)\s+(?:try|go|shot|look)"
    r"|again|one\s+more\s+time|once\s+more"
    r")"
    r"(?:\s+(?:please|now|for\s+me))*"
)

# Phrasings that are a retry only right after a failed reply.
_RETRY_AFTER_FAILURE_CORE = (
    r"(?:"
    r"(?:how|what)\s+about\s+now"
    r"|and\s+now"
    r"|any\s+luck(?:\s+now)?"
    r"|(?:does|did|will)\s+it\s+work\s+now"
    r"|is\s+it\s+working\s+now"
    r"|(?:it|that)?\s*should\s+work\s+now"
    r"|(?:can|could)\s+you\s+(?:see|access|search|check|find|get|reach|do)"
    r"(?:\s+(?:it|that|this|the\s+(?:web|internet)))?\s+now"
    r"|now"
    r")"
)

_SEP = r"[\s,.;:!?-]*"


def _whole_message(core: str) -> re.Pattern[str]:
    """``core`` with optional openers, "I turned it on" before or after, and "please"."""
    return re.compile(
        "".join(
            (
                r"^", _SEP, r"(?:", _FILLER, _SEP, r")*",
                r"(?:", _ENABLE_NOTICE, _SEP, r"(?:(?:and|so)\s+)?)?",
                core,
                r"(?:", _SEP, r"(?:(?:now\s+)?that\s+|since\s+|as\s+)?", _ENABLE_NOTICE, r")?",
                _SEP, r"(?:please", _SEP, r")?$",
            )
        ),
        re.I,
    )


_RETRY_RE = _whole_message(r"(?:" + _RETRY_CORE + r")")
_ENABLE_ONLY_RE = re.compile(
    "".join(
        (r"^", _SEP, r"(?:", _FILLER, _SEP, r")*", _ENABLE_NOTICE, _SEP, r"$")
    ),
    re.I,
)
_RETRY_AFTER_FAILURE_RE = _whole_message(_RETRY_AFTER_FAILURE_CORE)

# Failed replies ``is_assistant_failure_message`` does not cover: "I still
# cannot access", "I can’t check" (curly apostrophe), search switched off, a
# search that found nothing usable, sources that don't answer.
_A = r"['’]"
_SEARCH_FAILURE_RE = re.compile(
    r"(?:"
    r"\b(?:i|we|qube)(?:" + _A + r"m)?\s+"
    r"(?:(?:still|currently|really|just|also|unfortunately)\s+)*"
    r"(?:could\s+not|couldn" + _A + r"?t|cannot|can" + _A + r"?t|"
    r"(?:am\s+|was\s+)?(?:unable|not\s+able)\s+to|wasn" + _A + r"?t\s+able\s+to)\s+"
    r"(?:(?:still|currently)\s+)?"
    r"(?:access|browse|reach|look\s+up|search|connect|check|find|get|retrieve|see)\b"
    r"|\b(?:internet|web|online)\s+(?:search|access)\s+is\s+(?:turned\s+|switched\s+)?(?:off|disabled)"
    r"|\b(?:did\s+not|didn" + _A + r"?t)\s+return\s+(?:any\s+)?(?:usable|relevant)\s+(?:results|sources)"
    r"|\bno\s+(?:usable|relevant)\s+(?:results|sources)\b"
    r"|\bnone\s+of\s+(?:these|the)\s+(?:sources|results)\b"
    r")",
    re.I,
)

_MAX_RETRY_CHARS = 120

# Prompt text the model sees in place of the retry (history keeps the original).
RETRY_GROUNDED_TEMPLATE = "[Trying again] {question}"


def is_retry_request(text: str) -> bool:
    """True when the whole message asks to retry the previous question."""
    t = (text or "").strip()
    if not t or len(t) > _MAX_RETRY_CHARS:
        return False
    return bool(_RETRY_RE.match(t) or _ENABLE_ONLY_RE.match(t))


def is_retry_after_failure(text: str) -> bool:
    """True for phrasings that are a retry when the previous reply failed."""
    t = (text or "").strip()
    if not t or len(t) > _MAX_RETRY_CHARS:
        return False
    return bool(_RETRY_AFTER_FAILURE_RE.match(t))


def reply_failed(text: str) -> bool:
    """True when an assistant reply says it couldn't answer, search or find anything."""
    t = (text or "").strip()
    if not t:
        return False
    return is_assistant_failure_message(t) or bool(_SEARCH_FAILURE_RE.search(t))


def previous_reply_failed(history: list[dict[str, Any]] | None) -> bool:
    """True when the latest assistant reply in ``history`` failed."""
    for msg in reversed(history or []):
        if str(msg.get("role", "")).lower() == "assistant":
            return reply_failed(str(msg.get("content") or ""))
    return False


def retry_grounded_prompt(question: str) -> str:
    """The user turn the model answers on a retry: the previous question."""
    return RETRY_GROUNDED_TEMPLATE.format(question=(question or "").strip())
