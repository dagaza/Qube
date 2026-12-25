"""
Turns standing instructions into the text a prompt carries (docs/user_instructions_plan.md §5.3).

The text is cleaned here and not when it is saved (UD28), so a file edited by hand is covered too, and the
user's own words never change under their cursor.
"""
from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import TYPE_CHECKING

from core.retrieval_budget import estimate_tokens
from core.user_instructions.types import InstructionLayer, TurnInstructions

if TYPE_CHECKING:
    from core.user_instructions.store import InstructionStore

_INTRODUCTION = (
    "The user wrote these standing instructions for all of your replies. Follow them. "
    "They take precedence over Qube's default tone, length and formatting hints. "
    "If the user's current message asks for something different, follow the message. "
    "Qube's rules on sources, citations and accuracy in this message still apply."
)
# Left out where the block and those rules are in different messages.
_WHERE_THE_RULES_ARE = " in this message"
# Without it, replies to "always cite your sources" name sources from memory more often (UD50). With any other text it
# costs replies that follow the current message (UD51), so it is only for texts with one of these words.
_NO_SOURCES = "This reply has no sources to draw on, so don't name any."
_SPEAKS_OF_SOURCES = re.compile(
    r"\b(?:sources?|cit(?:e|es|ed|ing|ation|ations)|references?|bibliograph\w*|footnotes?|links?|urls?|websites?|web ?pages?"
    r"|further reading|stud(?:y|ies)|research papers?|evidence|experts?"
    r"|quellen?|belege?|literatur\w*|fuentes?|referencias?|enlaces?|références?|liens?|études?|fonti|bronnen)\b"
    r"|where\b.*\bfrom\b",
    re.I,
)
_CONFLICTS = (
    "Where these sections conflict, the later section wins, except the organisation's, which always applies."
)

# In the order they appear.
_HEADINGS = {
    "organisation": "From your organisation:",
    "user": "Your instructions:",
    "folder": "For this folder:",
    "chat": "For this chat:",
}

_SYSTEM_START = "=== USER INSTRUCTIONS ==="
_SYSTEM_END = "=== END USER INSTRUCTIONS ==="
_MESSAGE_START = "[USER INSTRUCTIONS]"
QUESTION_START = "[USER QUESTION]"
# The skills the user asked for with @, just before the question (U18b, UQ17).
REQUESTED_APPROACH_START = "[REQUESTED APPROACH]"

# A line of the body that looks like the frame would end the block early.
_FRAME_LINE = re.compile(r"^[ \t]*(?:=+[ \t]*((?:END[ \t]+)?USER INSTRUCTIONS)[ \t]*=+|\[[ \t]*(USER INSTRUCTIONS)[ \t]*\])[ \t]*$", re.M | re.I)

# The labels of what follows the block in a user message (``core/prompt_renderers.py``).
_SECTION_LINE = re.compile(
    r"^[ \t]*(?:\[[ \t]*(ASSISTANT INSTRUCTIONS|ACTIVE TOPIC|USER QUESTION|(?:RETRIEVED|BACKGROUND) CONTEXT"
    r"|REFERENCED CONVERSATION|REQUESTED APPROACH)[ \t]*\]"
    r"|=+[ \t]*((?:SYSTEM RETRIEVED CONTEXT|POTENTIALLY RELEVANT USER CONTEXT|CITATION FORMAT"
    r"|(?:END[ \t]+)?REFERENCED CONVERSATION)\b[^=\n]*?)[ \t]*=+"
    r"|(USER (?:QUERY|QUESTION)):)[ \t]*$",
    re.M | re.I,
)

# Text that a chat template's tokenizer reads as one special token: "<|im_end|>", "<turn|>", "[INST]" (UV52, UV62).
_TEMPLATE_MARKER = re.compile(
    r"<[|\uff5c][^\s<>|\uff5c]{1,40}[|\uff5c]?>"
    r"|<[^\s<>|\uff5c]{1,40}[|\uff5c]>"
    r"|</?(?:s|bos|eos|pad|unk|mask|think|tool_call|tool_response|(?:start|end)_of_(?:turn|image)|tts_[a-z_]+)>"
    r"|\[/?(?:INST|SYSTEM_PROMPT|THINK|AVAILABLE_TOOLS|TOOL_(?:CALLS|RESULTS|CONTENT)|control_\d+)\]"
)


def clean_text(body: str) -> str:
    """The user's text as saved, unable to close its block or to pass for a chat template's marker."""
    body = _FRAME_LINE.sub(lambda m: m[1] or m[2], body.strip("\n").rstrip())
    # A space after the first bracket is enough: "< |im_end|>" is ordinary text to every tokenizer tried.
    return _TEMPLATE_MARKER.sub(lambda m: f"{m[0][0]} {m[0][1:]}", body)


def render_instructions_text(layers: Sequence[InstructionLayer]) -> str:
    """The introduction and the instructions, without a frame. Empty when no layer has text."""
    active = [layer for kind in _HEADINGS for layer in layers if layer.kind == kind and layer.body.strip()]
    if not active:
        return ""
    if all(layer.kind == "user" for layer in active):
        return "\n".join([_INTRODUCTION, *(clean_text(layer.body) for layer in active)])
    introduction = f"{_INTRODUCTION} {_CONFLICTS}" if len(active) > 1 else _INTRODUCTION
    sections = [f"{_HEADINGS[layer.kind]}\n{clean_text(layer.body)}" for layer in active]
    return f"{introduction}\n" + "\n\n".join(sections)


def resolve_turn_instructions(
    *, excluded_reason: str | None = None, store: InstructionStore | None = None
) -> TurnInstructions:
    """The turn's snapshot (§5.5, U3a): the active profile, read once, with its block and what it governs.

    ``excluded_reason`` names a path that goes without instructions, such as ``"diagnostics"``; it is the reason only
    when a profile is active. ``store`` defaults to the app's one store.
    """
    if store is None:
        from core.user_instructions.store import get_instruction_store

        store = get_instruction_store()
    active = store.active_instructions()
    if active is None:
        return TurnInstructions(skipped_reason="none_active")
    if excluded_reason:
        return TurnInstructions(skipped_reason=excluded_reason)
    from core.user_instructions.governs import governed_dimensions

    layers = (InstructionLayer("user", active.body, active.profile_id),)
    block = render_instructions_text(layers)
    governs: frozenset = frozenset().union(*(governed_dimensions(layer.body) for layer in layers))
    return TurnInstructions(
        layers=layers,
        block=block,
        block_chars=len(block),
        hash8=hashlib.sha256(block.encode("utf-8")).hexdigest()[:8],
        governs=governs,
    )


def speaks_of_sources(text: str) -> bool:
    """True when the text has one of UD51's words for sources; the Settings page's sources note uses it too (UD66)."""
    return _SPEAKS_OF_SOURCES.search(text) is not None


def for_a_turn_without_sources(text: str) -> str:
    """Says so at the end of the introduction, which is the first line, if the user's own words speak of sources."""
    introduction, line_end, rest = text.partition("\n")
    if not speaks_of_sources(rest):
        return text
    return f"{introduction} {_NO_SOURCES}{line_end}{rest}"


@lru_cache(maxsize=16)
def prompt_chars(text: str) -> int:
    """The most characters the block adds to a prompt, in any layout: its frame and the line for a turn without sources
    included. The budget counts this (U3b, UD57); a turn asks several times, so it is cached."""
    if not text:
        return 0
    text = for_a_turn_without_sources(text)
    return max(len(frame_for_system(text)), len(frame_for_user_message(text)))


def prompt_tokens(text: str, count: Callable[[str], int] | None = None) -> int:
    """The most tokens the block adds to a prompt, in ``prompt_chars``'s layouts. The budget counts this (U3e, UV101).

    ``count`` is the loaded model's tokenizer when there is one; else ``estimate_tokens``, which counts every character
    outside ASCII as a token. Never characters / 4: that undercounts other scripts, so a block the window can't hold
    would be kept and the engine would refuse the prompt."""
    if not text:
        return 0
    text = for_a_turn_without_sources(text)
    measure = count or estimate_tokens
    return max(int(measure(frame_for_system(text))), int(measure(frame_for_user_message(text))))


def frame_for_system(text: str) -> str:
    """The block for a system message."""
    return f"{_SYSTEM_START}\n{text}\n{_SYSTEM_END}" if text else ""


def frame_for_user_message(text: str) -> str:
    """The section in front of the question. No line of it can pass for the next section."""
    return f"{_MESSAGE_START}\n" + _SECTION_LINE.sub(lambda m: m[1] or m[2] or m[3], text) if text else ""


def without_section_lines(text: str) -> str:
    """Text that goes in front of the question with no line that can pass for one of its sections' labels."""
    return _SECTION_LINE.sub(lambda m: m[1] or m[2] or m[3], text)


def frame_away_from_the_rules(text: str) -> str:
    """The same section when Qube's rules are in the system message."""
    introduction, line_end, rest = text.partition("\n")
    return frame_for_user_message(f"{introduction.replace(_WHERE_THE_RULES_ARE, '')}{line_end}{rest}")


def without_instructions(message: str) -> str:
    """A user message without the blocks in front of its question, for code that reads the question back: the user's
    instructions, and the skills they asked for (U18b)."""
    if not message.startswith((f"{_MESSAGE_START}\n", f"{REQUESTED_APPROACH_START}\n")):
        return message
    return message.split(f"{QUESTION_START}\n", 1)[-1]
