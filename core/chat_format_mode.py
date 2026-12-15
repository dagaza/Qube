"""
Chat formatting gate for task_type=chat (Phase 2).

Selects Harmony reply-shape guidance: brief, structured, or mixed.
Does not affect memory extraction, sidecar, stops, or task routing.
"""
from __future__ import annotations

import re
from typing import Literal

ChatFormatMode = Literal["brief", "structured", "mixed"]

# What decided the mode: an explicit request for structure in the message, a topic word that only
# suggests it, a retrieval route, a short lookup question, or nothing.
ChatFormatSource = Literal["query_explicit", "query_topic", "route", "lookup", "default"]

# Both lists below make the mode "structured". They are apart because the first is the user asking for
# structure and the second is Qube's guess from the topic (user instructions plan, UD25).
_EXPLICIT_STRUCTURE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.I)
    for p in (
        r"\bcompare\b",
        r"\bcomparison\b",
        r"\bstep(?:s)?\s+to\b",
        r"\blist\b",
        r"\bdifference\s+between\b",
        r"\bpros\s+and\s+cons\b",
        r"\bwalk\s+me\s+through\b",
        r"\binstructions?\s+for\b",
    )
)

_TOPIC_STRUCTURE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.I)
    for p in (
        r"\bexplain\b",
        r"\bhow\s+to\b",
        r"\bhow\s+do\s+i\b",
        r"\bwhy\s+(?:is|are|does|do|did|was|were)\b",
        r"\btroubleshoot\b",
        r"\bwrite\s+(?:a|an|me)\b",
        r"\btell\s+me\s+a\s+(?:story|joke)\b",
        r"\bdescribe\b",
        r"\bsummarize\b",
        r"\bsummary\s+of\b",
    )
)

_BRIEF_LOOKUP_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.I)
    for p in (
        r"^what\s+is\b",
        r"^who\s+is\b",
        r"^when\s+is\b",
        r"^when\s+was\b",
        r"^where\s+is\b",
        r"^how\s+much\s+is\b",
        r"^how\s+many\b",
        r"\bcapital\s+of\b",
        r"\bconvert\b",
        r"\bdefinition\s+of\b",
        r"^define\b",
        r"^what\s+year\b",
        r"^what\s+date\b",
    )
)


def resolve_chat_format_mode_with_source(
    *,
    execution_route: str,
    user_query: str,
) -> tuple[ChatFormatMode, ChatFormatSource]:
    """
    Deterministic chat-only formatting mode from route + user query, and what decided it.

    Precedence: structured signals > retrieval routes > brief lookup > mixed. A message that asks
    for structure and also has a topic word ("Explain the difference between…") counts as asking.

    A turn with no retrieval (route NONE) that matches no pattern is "mixed",
    which adds no length hint: the model sizes the reply to the request.
    Before S64 it was "brief", so a request to create a document or a plan
    ("Create a job description…", "Draft a cover letter…") was told to keep
    to one short paragraph (S64, D151).
    """
    route = str(execution_route or "").upper().strip()
    q = (user_query or "").strip()
    if not q:
        return "mixed", "default"

    q_lower = q.lower()

    for pat in _EXPLICIT_STRUCTURE_PATTERNS:
        if pat.search(q_lower):
            return "structured", "query_explicit"

    for pat in _TOPIC_STRUCTURE_PATTERNS:
        if pat.search(q_lower):
            return "structured", "query_topic"

    if route in ("RAG", "HYBRID", "MEMORY", "WEB", "INTERNET"):
        return "structured", "route"

    for pat in _BRIEF_LOOKUP_PATTERNS:
        if pat.search(q_lower):
            return "brief", "lookup"

    return "mixed", "default"


def resolve_chat_format_mode(
    *,
    execution_route: str,
    user_query: str,
) -> ChatFormatMode:
    """The mode alone; see ``resolve_chat_format_mode_with_source``."""
    mode, _source = resolve_chat_format_mode_with_source(
        execution_route=execution_route,
        user_query=user_query,
    )
    return mode
