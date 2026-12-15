"""
Turns standing instructions into the text a prompt carries (docs/user_instructions_plan.md §5.3).

The text is cleaned here and not when it is saved (UD28), so a file edited by hand is covered too, and the
user's own words never change under their cursor.
"""
from __future__ import annotations

import re
from collections.abc import Sequence

from core.user_instructions.types import InstructionLayer

_INTRODUCTION = (
    "The user wrote these standing instructions for all of your replies. Follow them. "
    "They take precedence over Qube's default tone, length and formatting hints. "
    "If the user's current message asks for something different, follow the message. "
    "Qube's rules on sources, citations and accuracy in this message still apply."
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

# A line of the body that looks like the frame would end the block early.
_FRAME_LINE = re.compile(r"^[ \t]*(?:=+[ \t]*((?:END[ \t]+)?USER INSTRUCTIONS)[ \t]*=+|\[[ \t]*(USER INSTRUCTIONS)[ \t]*\])[ \t]*$", re.M | re.I)

# The labels of the sections that follow in a layout without a system message (``core/prompt_renderers.py``).
_SECTION_LINE = re.compile(
    r"^[ \t]*\[[ \t]*(ASSISTANT INSTRUCTIONS|ACTIVE TOPIC|USER QUESTION|(?:RETRIEVED|BACKGROUND) CONTEXT"
    r"|REFERENCED CONVERSATION)[ \t]*\][ \t]*$",
    re.M | re.I,
)

# Text that a chat template's tokenizer reads as one special token: "<|im_end|>", "<turn|>", "[INST]" (UV52, UV62).
_TEMPLATE_MARKER = re.compile(
    r"<[|\uff5c][^\s<>|\uff5c]{1,40}[|\uff5c]?>"
    r"|<[^\s<>|\uff5c]{1,40}[|\uff5c]>"
    r"|</?(?:s|bos|eos|pad|unk|mask|think|tool_call|tool_response|(?:start|end)_of_(?:turn|image)|tts_[a-z_]+)>"
    r"|\[/?(?:INST|SYSTEM_PROMPT|THINK|AVAILABLE_TOOLS|TOOL_(?:CALLS|RESULTS|CONTENT)|control_\d+)\]"
)


def _clean(body: str) -> str:
    """The body as saved, unable to close its block or to pass for a chat template's marker."""
    body = _FRAME_LINE.sub(lambda m: m[1] or m[2], body.strip("\n").rstrip())
    # A space after the first bracket is enough: "< |im_end|>" is ordinary text to every tokenizer tried.
    return _TEMPLATE_MARKER.sub(lambda m: f"{m[0][0]} {m[0][1:]}", body)


def render_instructions_text(layers: Sequence[InstructionLayer]) -> str:
    """The introduction and the instructions, without a frame. Empty when no layer has text."""
    active = [layer for kind in _HEADINGS for layer in layers if layer.kind == kind and layer.body.strip()]
    if not active:
        return ""
    if all(layer.kind == "user" for layer in active):
        return "\n".join([_INTRODUCTION, *(_clean(layer.body) for layer in active)])
    introduction = f"{_INTRODUCTION} {_CONFLICTS}" if len(active) > 1 else _INTRODUCTION
    sections = [f"{_HEADINGS[layer.kind]}\n{_clean(layer.body)}" for layer in active]
    return f"{introduction}\n" + "\n\n".join(sections)


def frame_for_system(text: str) -> str:
    """The block for a system message."""
    return f"{_SYSTEM_START}\n{text}\n{_SYSTEM_END}" if text else ""


def frame_for_user_message(text: str) -> str:
    """The section for a layout without a system message. No line of it can pass for the next section."""
    return f"{_MESSAGE_START}\n" + _SECTION_LINE.sub(r"\1", text) if text else ""
