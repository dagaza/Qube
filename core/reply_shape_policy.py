"""
Unified reply-shape policy: intent, formatting mode, and instruction coherence.

Combines route/query signals, discourse follow-up classification, and
instruction-conflict resolution into one deterministic policy per turn.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

from core.chat_format_mode import (
    ChatFormatMode,
    ChatFormatSource,
    resolve_chat_format_mode_with_source,
)
from core.discourse_intent import FollowUpClassification, FollowUpKind
from core.prompt_tiers import Dimension, PromptTier, TaggedPart

FormatIntent = Literal[
    "brief",
    "structured",
    "mixed",
    "enumeration",
    "follow_up",
]

_STRUCTURED_HINT = (
    " When the user asks for a list, comparison, or step-by-step explanation, "
    "use clear Markdown structure (bullets, numbered lists, or tables as appropriate). "
    "For substantial multi-section answers, prefer Markdown headings (##, ###) "
    "over bold-only section labels. "
    "Skip headings for single-sentence or single-fact answers. "
    "Do not force a single sentence when more structure improves clarity."
)

_BRIEF_HINT = (
    " Keep the response concise — typically one short paragraph or a few sentences."
)

_ENUMERATION_HINT = (
    " The user is asking for an enumeration. Provide a complete, well-organized list. "
    "Do not truncate to a single concise sentence."
)

_FOLLOW_UP_HINT = (
    " This is a follow-up question; use prior conversation context to resolve "
    "pronouns and references. If uncertain about the referent, ask briefly rather "
    "than guessing."
)

_UNCERTAINTY_HINT = (
    " If you are not confident in a factual claim, say so rather than inventing details."
)

_ENUMERATION_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.I)
    for p in (
        r"\blist\b",
        r"\bname\b.{0,36}\b(all|every|each|major|main|primary|key)\b",
        r"\bwhat are\b.{0,48}\b("
        r"groups|types|kinds|examples|reasons|steps|ways|sites|attractions|"
        r"languages|minorities|festivals|dishes|regions|categories|options"
        r")\b",
        r"\bwhich\b.{0,48}\b(are|were|include|contain|exist)\b",
        r"\bhow many\b",
        r"\bmajor\b.{0,36}\b("
        r"groups|ethnic|religious|languages|festivals|attractions|sites|rivers|peaks"
        r")\b",
        r"\btypes of\b",
        r"\bkinds of\b",
        r"\benumerate\b",
        r"\bname the\b",
    )
)


@dataclass(frozen=True)
class ReplyShapePolicy:
    chat_format_mode: ChatFormatMode
    format_intent: FormatIntent
    allow_structured_output: bool
    require_list_format: bool
    system_reply_hint: str
    instruction_conflicts: tuple[str, ...]
    resolution_notes: tuple[str, ...]
    # What decided ``format_intent``. An enumeration, and a compare or expand follow-up, are requests.
    format_source: ChatFormatSource = "default"
    # ``system_reply_hint`` as tagged parts. They join to one space and the hint.
    hint_parts: tuple[TaggedPart, ...] = ()
    # What the user's standing instructions cover. The guidance for gpt-oss leaves out its soft parts on these.
    governed_dimensions: frozenset[Dimension] = frozenset()

    def trace_fields(self) -> dict[str, Any]:
        return {
            "chat_format_mode": self.chat_format_mode,
            "format_intent": self.format_intent,
            "allow_structured_output": self.allow_structured_output,
            "require_list_format": self.require_list_format,
            "instruction_conflicts": list(self.instruction_conflicts),
            "resolution_notes": list(self.resolution_notes),
        }


def detect_enumeration_intent(user_query: str) -> bool:
    q = (user_query or "").strip()
    if not q:
        return False
    q_lower = q.lower()
    for pat in _ENUMERATION_PATTERNS:
        if pat.search(q_lower):
            return True
    return False


def _hint_parts(
    *,
    format_intent: FormatIntent,
    format_source: ChatFormatSource,
    prior_turn_unreliable: bool,
) -> tuple[TaggedPart, ...]:
    parts: list[TaggedPart] = []
    if format_intent == "enumeration":
        parts.append(TaggedPart("reply_shape.enumeration", _ENUMERATION_HINT, PromptTier.REQUEST))
    elif format_intent == "structured":
        if format_source == "query_explicit":
            parts.append(TaggedPart("reply_shape.structured_request", _STRUCTURED_HINT, PromptTier.REQUEST))
        else:
            parts.append(
                TaggedPart("reply_shape.structured_default", _STRUCTURED_HINT, PromptTier.SOFT, Dimension.FORMAT)
            )
    elif format_intent == "follow_up":
        parts.append(TaggedPart("reply_shape.follow_up", _FOLLOW_UP_HINT))
    elif format_intent == "brief":
        parts.append(TaggedPart("reply_shape.brief", _BRIEF_HINT, PromptTier.SOFT, Dimension.LENGTH))
    if prior_turn_unreliable:
        parts.append(TaggedPart("reply_shape.uncertainty", _UNCERTAINTY_HINT))
    return tuple(parts)


def resolve_reply_shape_policy(
    *,
    execution_route: str,
    user_query: str,
    follow_up: FollowUpClassification | None = None,
    prior_turn_unreliable: bool = False,
    has_retrieval_sources: bool = False,
    governed_dimensions: frozenset[Dimension] = frozenset(),
) -> ReplyShapePolicy:
    """
    Resolve chat formatting mode and non-Harmony system hints for one turn.

    Applies instruction-conflict resolution when brevity constraints would fight
    list/enumeration or compare intents. ``governed_dimensions`` (what the user's
    standing instructions cover, U3a) is only carried: gpt-oss's guidance reads it.
    """
    base_mode, format_source = resolve_chat_format_mode_with_source(
        execution_route=execution_route,
        user_query=user_query,
    )
    conflicts: list[str] = []
    notes: list[str] = []
    require_list = detect_enumeration_intent(user_query)
    fu = follow_up or FollowUpClassification(FollowUpKind.NONE, 0.0)

    format_intent: FormatIntent
    if require_list:
        format_intent = "enumeration"
        format_source = "query_explicit"
    elif fu.active and fu.kind in (
        FollowUpKind.ANAPHORIC,
        FollowUpKind.ELLIPSIS,
        FollowUpKind.TIPS_FOR_THIS,
    ):
        format_intent = "follow_up"
    elif fu.active and fu.kind in (FollowUpKind.COMPARE, FollowUpKind.EXPAND):
        format_intent = "structured"
        format_source = "query_explicit"
    elif base_mode == "structured":
        format_intent = "structured"
    elif base_mode == "brief":
        format_intent = "brief"
    else:
        format_intent = "mixed"

    mode = base_mode

    # A turn with no retrieval that matches no pattern starts "mixed" (S64, D151),
    # where it used to start "brief"; on that route enumerations and compare
    # follow-ups are still upgraded to "structured", so they keep their format.
    route = str(execution_route or "").upper().strip()
    none_default = route == "NONE" and bool((user_query or "").strip())
    upgradable = ("brief", "mixed") if none_default else ("brief",)

    if require_list and mode in upgradable:
        if mode == "brief":
            conflicts.append("brief_vs_enumeration")
        notes.append(f"upgraded_{mode}_to_structured_for_enumeration")
        mode = "structured"

    if fu.active and fu.kind == FollowUpKind.COMPARE and mode in upgradable:
        if mode == "brief":
            conflicts.append("brief_vs_compare")
        notes.append(f"upgraded_{mode}_to_structured_for_compare")
        mode = "structured"

    # An expand follow-up asks for more than the answer before it. Left "brief", gpt-oss would be told to answer
    # in one concise reply (UV51); "mixed" stays as it is (UD56).
    if fu.active and fu.kind == FollowUpKind.EXPAND and mode == "brief":
        conflicts.append("brief_vs_expand")
        notes.append("upgraded_brief_to_structured_for_expand")
        mode = "structured"

    if format_intent == "follow_up" and mode == "brief" and not require_list:
        mode = "mixed"
        notes.append("relaxed_brief_to_mixed_for_follow_up")

    if has_retrieval_sources and mode == "brief" and require_list:
        mode = "structured"
        notes.append("structured_for_grounded_enumeration")

    allow_structured = mode in ("structured", "mixed") or require_list
    if require_list and not allow_structured:
        allow_structured = True
        notes.append("forced_structured_for_enumeration")

    hint_parts = _hint_parts(
        format_intent=format_intent,
        format_source=format_source,
        prior_turn_unreliable=prior_turn_unreliable,
    )

    return ReplyShapePolicy(
        chat_format_mode=mode,
        format_intent=format_intent,
        allow_structured_output=allow_structured,
        require_list_format=require_list,
        system_reply_hint="".join(part.text for part in hint_parts).strip(),
        instruction_conflicts=tuple(conflicts),
        resolution_notes=tuple(notes),
        format_source=format_source,
        hint_parts=hint_parts,
        governed_dimensions=frozenset(governed_dimensions),
    )
