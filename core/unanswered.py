"""Questions that got no answer: the server was away, or the user pressed Stop before the first word.

They stay in the chat, but they don't go to the model with the next question, or it answers both. The exception is a next
message that refers to them: "Try again.", "And in winter?", "I mean the app".
"""
from __future__ import annotations

import re
from typing import Any

from core.composer_skills import strip_all_composer_tokens_for_display
from core.discourse_patterns import DEICTIC_PRONOUN_RE, question_after_frame
from core.discourse_retry import is_retry_after_failure, is_retry_request

_WHOLE_QUESTION = re.compile(
    r"(?:how|what|why|when|where|who|which|whose|is|are|was|were|do|does|did|can|could|should|would|will|has|have)(?:['’](?:s|re|ll|d))?\s+(?!about\b)\S+\s+\S+", re.I)
_POINTS_BACK = re.compile(r"\b(?:his|her|their|again|instead|else|another|also|too|previous|earlier|above|same)\b", re.I)
_GOES_ON = re.compile(r"(?:and|or|but|so|then|also|no|yes|not|i mean|i meant|what about|how about|in|with|without|for|as|please)\b", re.I)
_ENGLISH = re.compile(r"\b(?:the|a|is|are|of|to|about|with|my|me|you|your)\b", re.I)
_SHORT, _LONG = 5, 25  # words


def stands_alone(text: str) -> bool:
    """Whether a message can be understood without the question before it. In doubt it can't: then the model gets both."""
    if is_retry_request(text) or is_retry_after_failure(text):
        return False
    text = question_after_frame(text).strip()
    words = len(text.split())
    if words > _LONG:
        return True  # what it points at is most likely in it
    if DEICTIC_PRONOUN_RE.search(text) or _POINTS_BACK.search(text) or _GOES_ON.match(text):
        return False
    return bool(_WHOLE_QUESTION.match(text)) or (words >= _SHORT and bool(_ENGLISH.search(text)))


def without_unanswered(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The chat without the questions that got no answer, unless the message after them needs them. The last message stays."""
    kept: list[dict[str, Any]] = []
    needed = True  # by the message after it, when that is the user's, too
    for message in reversed(history):
        if message.get("role") != "user":
            needed = True
        elif kept and kept[-1].get("role") == "user" and not needed:
            continue
        else:
            needed = not stands_alone(strip_all_composer_tokens_for_display(str(message.get("content") or "")))
        kept.append(message)
    return kept[::-1]
