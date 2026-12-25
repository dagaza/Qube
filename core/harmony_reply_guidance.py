"""
Extra system guidance for gpt-oss / Harmony final-channel completions.

Kept separate from the global persona so only Harmony rendered prompts receive it.
Wording avoids phrases that gpt-oss echoes as visible planning (e.g. ``final answer``).
"""
from __future__ import annotations

from core.chat_format_mode import ChatFormatMode
from core.prompt_tiers import Dimension, PromptTier, TaggedPart, split_governed
from core.reply_shape_policy import ReplyShapePolicy


def _join(parts: tuple[TaggedPart, ...]) -> str:
    return "".join(part.text for part in parts)


_FINAL_PARTS = (
    TaggedPart(
        "harmony.structure",
        "Structure the user-visible reply as a brief opening line, then 2–4 short sections. "
        "Put each section label on its own line (examples: Cleaning, Temperature, Social). "
        "Write complete sentences in every section and end the reply after the last section.",
        PromptTier.SOFT,
        Dimension.FORMAT,
    ),
    TaggedPart(
        "harmony.rule",
        " Do not restate the question, add a sources list, or narrate your reasoning process.",
    ),
)

_BRIEF_PARTS = (
    TaggedPart("harmony.brief_format", "Do not use section formatting.", PromptTier.SOFT, Dimension.FORMAT),
    TaggedPart("harmony.brief_length", " Respond in a single concise answer.", PromptTier.SOFT, Dimension.LENGTH),
)

_MIXED_PARTS = (
    TaggedPart(
        "harmony.mixed",
        "Use section formatting only if it improves clarity.",
        PromptTier.SOFT,
        Dimension.FORMAT,
    ),
)

_ENUMERATION_PARTS = (
    TaggedPart(
        "harmony.enumeration",
        "Provide a complete enumerated answer: a brief opening line, then numbered or "
        "bulleted items. Stop after the list is complete; do not repeat items or restart "
        "numbering.",
        PromptTier.REQUEST,
    ),
)

HARMONY_GUIDANCE_PARTS = (*_FINAL_PARTS, *_BRIEF_PARTS, *_MIXED_PARTS, *_ENUMERATION_PARTS)
HARMONY_FINAL_REPLY_GUIDANCE = _join(_FINAL_PARTS)
HARMONY_BRIEF_REPLY_GUIDANCE = _join(_BRIEF_PARTS)
HARMONY_MIXED_REPLY_GUIDANCE = _join(_MIXED_PARTS)
HARMONY_ENUMERATION_REPLY_GUIDANCE = _join(_ENUMERATION_PARTS)


def _parts_for_mode(mode: ChatFormatMode) -> tuple[TaggedPart, ...]:
    if mode == "brief":
        return _BRIEF_PARTS
    if mode == "mixed":
        return _MIXED_PARTS
    return _FINAL_PARTS


def harmony_reply_guidance_for_mode(mode: ChatFormatMode) -> str:
    return _join(_parts_for_mode(mode))


def harmony_reply_guidance_parts(policy: ReplyShapePolicy) -> tuple[TaggedPart, ...]:
    """Harmony reply guidance from unified reply-shape policy, as tagged parts. All of them, governed or not."""
    if policy.format_intent == "enumeration":
        return _ENUMERATION_PARTS
    return _parts_for_mode(policy.chat_format_mode)


def harmony_reply_guidance_for_policy(policy: ReplyShapePolicy) -> str:
    """The guidance to send, without the parts the user's instructions cover. Empty when none is left."""
    kept, _dropped = split_governed(harmony_reply_guidance_parts(policy), policy.governed_dimensions)
    return _join(kept).strip()


def merge_harmony_system_content(
    system_chunks: list[str],
    *,
    include_reply_guidance: bool = True,
    chat_format_mode: ChatFormatMode = "structured",
    reply_shape_policy: ReplyShapePolicy | None = None,
) -> str:
    """Append Harmony reply shape hints to the system message when allowed (idempotent)."""
    parts = [str(s).strip() for s in system_chunks if str(s).strip()]
    merged = "\n\n".join(parts).strip()
    if not include_reply_guidance:
        return merged
    if reply_shape_policy is not None:
        guidance = harmony_reply_guidance_for_policy(reply_shape_policy)
    else:
        guidance = harmony_reply_guidance_for_mode(chat_format_mode)
    if not guidance or guidance in merged:
        return merged
    if merged:
        return f"{merged}\n\n{guidance}"
    return guidance
