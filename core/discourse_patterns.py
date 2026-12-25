"""
Shared deictic / possessive patterns for discourse tracking.

Single source of truth for discourse_state and discourse_intent.
"""
from __future__ import annotations

import re

DEICTIC_PRONOUN_RE = re.compile(
    r"\b("
    r"this|that|it|its|they|them|their|those|these|"
    r"he|him|his|she|her|hers|"
    r"we|our|us|you|your|"
    r"the same|the above|the latter"
    r")\b",
    re.I,
)

_POSSESSIVE_ANAPHOR_RE = re.compile(
    r"\b(its|his|her|their|our|your)\s+\w+",
    re.I,
)


# Plan S66 (B1, D155): "Answer this one in English, please: how does a kettle switch
# itself off?" asks a new question. Its frame points forward, to the question after the
# colon, not back to the conversation.
_FRAME_BEFORE_QUESTION = re.compile(r"^\s*([^:?]{2,80}?):\s+(\S.*)$", re.S)
_FRAME_MAX_WORDS = 10
_QUESTION_LEAD = re.compile(
    r"^(?:how|what|why|when|where|who|which|whose|is|are|was|were|do|does|did|can|could|should|would|will|has|have)"
    r"\b\s+\S+\s+\S+",
    re.I,
)
_FORWARD_FRAME_WORDS = re.compile(
    r"\b(?:for\s+)?this\s+(?:one|time|once|question)\b|^\s*please\b|\b(?:keep|make)\s+it\s+(?:short|brief|simple|quick)\b",
    re.I,
)
_FRAME_BACK_REFERENCE = re.compile(
    r"\b(?:this|that|it|its|they|them|their|those|these|he|him|his|she|her|hers|the same|the above|the latter)\b",
    re.I,
)
# "This one: how much does it weigh?", "And this one: is it waterproof?" point at an item.
_POINTING_FRAME = re.compile(r"^\s*(?:(?:and|so|now|then|also|but|ok|okay)\s+)?(?:what\s+about\s+)?this\s+one\s*$", re.I)


def question_after_frame(text: str) -> str:
    """The question of a turn "<frame>: <question>" whose frame only points forward, else the turn.

    The frame has at most 10 words, and holds a forward "this one / this time / this
    once / this question", a leading "please" or "keep / make it short", and no other
    back-reference; a frame that is only "(and) this one" points at an item. "About
    that: how long does it keep?" and "And this one: is it waterproof?" are returned
    whole (plan S66, D155).
    """
    t = (text or "").strip()
    m = _FRAME_BEFORE_QUESTION.match(t)
    if not m or len(m.group(1).split()) > _FRAME_MAX_WORDS or not _QUESTION_LEAD.match(m.group(2).strip()):
        return t
    frame = m.group(1)
    rest = _FORWARD_FRAME_WORDS.sub(" ", frame)
    if rest == frame or _FRAME_BACK_REFERENCE.search(rest) or _POINTING_FRAME.match(frame):
        return t
    return m.group(2).strip()


def is_deictic_prompt(text: str) -> bool:
    """True when the prompt contains deictic follow-up markers (a forward frame's aside, plan S66)."""
    return bool(DEICTIC_PRONOUN_RE.search(question_after_frame(text)))


def is_deictic_topic_phrase(topic: str) -> bool:
    """True when an extracted topic phrase still contains unresolved deictic refs."""
    t = (topic or "").strip()
    if not t:
        return False
    return bool(DEICTIC_PRONOUN_RE.search(t)) or bool(_POSSESSIVE_ANAPHOR_RE.search(t))


def has_possessive_anaphor(text: str) -> bool:
    """True when text contains a possessive pronoun anchoring a noun phrase."""
    return bool(_POSSESSIVE_ANAPHOR_RE.search((text or "").strip()))


# Search venues the user names as *where* to look, not *what* to look up.
_REFERENCE_SOURCES = (
    r"(?:wikipedia|wiki|pubmed|arxiv|britannica|encyclopedia|google\s+scholar|"
    r"(?:the\s+)?(?:web|internet))"
)
# Company names double as real topics ("CEO at Google"), so only search-style prepositions.
_SEARCH_ENGINES = r"(?:google|bing|duckduckgo)"
_POLITE_TAIL = r"(?:\s+(?:please|for\s+me|too|as\s+well|now|instead|again))*"

_SOURCE_VENUE_RE = re.compile(
    r"\s*\b(?:"
    r"(?:on|in|from|via|using|through|against|with|by\s+(?:checking|searching|using))\s+"
    r"(?:the\s+)?" + _REFERENCE_SOURCES
    + r"|(?:on|via|using|through|by\s+(?:checking|searching|using))\s+" + _SEARCH_ENGINES
    + r")\b",
    re.I,
)
_TRAILING_ONLINE_RE = re.compile(r"\s+online(?=" + _POLITE_TAIL + r"\s*[?.!]*\s*$)", re.I)
_SOURCE_NAME_RE = re.compile(
    r"^(?:the\s+)?(?:" + _REFERENCE_SOURCES + r"|" + _SEARCH_ENGINES + r"|online)"
    + _POLITE_TAIL + r"[?.!]*$",
    re.I,
)
_COMPOSER_TOKEN_RE = re.compile(r"@\[[a-z_]+:[^\]]*\]|(?:(?<=\s)|^)@[a-z][\w-]*", re.I)


def is_source_name(topic: str) -> bool:
    """True when an extracted topic is just a search venue (``Wikipedia``, ``the web``)."""
    return bool(_SOURCE_NAME_RE.match((topic or "").strip()))


def mentions_source_venue(text: str) -> bool:
    """True when the text names a venue to search ("on Wikipedia", "online")."""
    t = (text or "").strip()
    return bool(_SOURCE_VENUE_RE.search(t) or _TRAILING_ONLINE_RE.search(t))


def strip_source_venue_phrases(text: str) -> str:
    """Drop composer tokens and venue phrases, leaving what the user asked about."""
    s = _COMPOSER_TOKEN_RE.sub(" ", text or "")
    s = _SOURCE_VENUE_RE.sub("", s)
    s = _TRAILING_ONLINE_RE.sub("", s)
    s = re.sub(r"\s+([?.!,])", r"\1", s)
    return re.sub(r"\s{2,}", " ", s).strip()
