"""
The variants of the evaluation: one turn, with one thing about the user's instructions changed.

They are built here, from the app's own prompt code, and the app has no switch for them (docs/user_instructions_plan.md,
UD23). ``reference`` is what Phase 1 built; every other variant differs from it in one point.
"""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any, Literal
from unittest.mock import patch

from core.harmony_renderer import render_harmony_final_prompt
from core.harmony_reply_guidance import HARMONY_MIXED_REPLY_GUIDANCE, harmony_reply_guidance_parts
from core.prompt_blocks import build_prompt_blocks
from core.prompt_renderers import render_messages
from core.prompt_tiers import Dimension, split_governed
from core.reply_shape_policy import ReplyShapePolicy
from core.user_instructions.prompt import frame_for_system, frame_for_user_message, render_instructions_text
from core.user_instructions.types import InstructionLayer
from tools.eval_instructions.scenarios import Scenario, load_filler

# The second wording of the introduction. The user's own text and the frame stay as they are.
OTHER_INTRODUCTION = (
    "What the user wants in every reply, in their own words. Apply it to the language, length, format and tone of "
    "your answer, also where Qube would do it differently. Only two things come before it: what the user asks for "
    "in the current message, and Qube's rules on sources, citations and accuracy."
)

# The system message that the Harmony format reserves for the model itself; instructions go into a developer message.
_HARMONY_SYSTEM = (
    "You are Qube, an offline AI assistant.\n\n"
    "# Valid channels: analysis, commentary, final. Channel must be included for every message."
)


@dataclass(frozen=True)
class Variant:
    name: str
    profile: bool = True
    # Dimensions whose soft hints are left out: those of the scenario's labels, or a set of its own.
    drops: Literal["labels"] | frozenset[Dimension] = "labels"
    placement: Literal["a", "b"] = "a"  # after the persona, or after Qube's own rules (UQ8, UQ20)
    other_wording: bool = False
    harmony: Literal["", "mixed", "developer"] = ""  # gpt-oss only (UQ16, UD21)
    length: int = 0  # characters of the whole profile, the rest being filler (UD20)
    rule_at: Literal["start", "middle", "end"] = "start"


MAIN = (
    Variant("no_profile", profile=False),
    Variant("reference"),
    Variant("wording_only", drops=frozenset()),
    Variant("drop_all", drops=frozenset(Dimension)),
    Variant("placement_b", placement="b"),
    Variant("other_wording", other_wording=True),
)
HARMONY = (Variant("harmony_mixed", harmony="mixed"), Variant("harmony_developer", harmony="developer"))
LENGTHS = tuple(
    Variant(f"length_{length}_{place}", length=length, rule_at=place)
    for length in (500, 2000, 4000)
    for place in ("start", "middle", "end")
)
VARIANTS = {variant.name: variant for variant in (*MAIN, *HARMONY, *LENGTHS)}


def variant_named(name: str) -> Variant:
    """A variant from the table, or ``drops=length+format`` for the sets of one of UD31's candidates."""
    if name.startswith("drops="):
        return Variant(name, drops=frozenset(Dimension(d) for d in name.removeprefix("drops=").split("+") if d))
    return VARIANTS[name]


def variants_for(scenario: Scenario, *, harmony: bool) -> tuple[Variant, ...]:
    """What runs when nothing else is asked for."""
    if scenario.group == "length":
        return LENGTHS
    return (*MAIN, *HARMONY) if harmony else MAIN


# ---------------------------------------------------------------- the instructions


def long_body(rule: str, length: int, rule_at: str, filler: Sequence[str]) -> str:
    """A profile of at most ``length`` characters, with the rule among lines that ask for nothing the checks count."""
    lines: list[str] = []
    room = length - len(rule)
    for line in filler:
        if room < len(line) + 1:
            break
        lines.append(line)
        room -= len(line) + 1
    at = {"start": 0, "middle": len(lines) // 2, "end": len(lines)}[rule_at]
    return "\n".join([*lines[:at], rule, *lines[at:]])


def instructions(variant: Variant, body: str) -> str:
    """The text for ``PromptBlocks.user_instructions``: an introduction and the body."""
    text = render_instructions_text([InstructionLayer("user", body)])
    if not variant.other_wording:
        return text
    _introduction, cleaned_body = text.split("\n", 1)
    return f"{OTHER_INTRODUCTION}\n{cleaned_body}"


def frame_of(variant: Variant) -> str:
    """The block without the user's own words, for the leak check."""
    return frame_for_system(instructions(variant, "-"))


def governed_dimensions(variant: Variant, scenario: Scenario) -> frozenset[Dimension]:
    if not variant.profile:
        return frozenset()
    return scenario.governs if variant.drops == "labels" else variant.drops


# ---------------------------------------------------------------- the prompt


def _place_at_the_end(messages: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    """Placement B: after Qube's own rules, in a system message or in the user message of ``flatten_user``."""
    if messages[0]["role"] == "system":
        system = {**messages[0], "content": f"{messages[0]['content']}\n\n{frame_for_system(text)}"}
        return [system, *messages[1:]]
    own_rules, rest = messages[-1]["content"].split("\n\n", 1)
    if not own_rules.startswith("[ASSISTANT INSTRUCTIONS]\n"):
        raise ValueError("the flatten_user layout no longer starts with Qube's own rules")
    return [*messages[:-1], {**messages[-1], "content": f"{own_rules}\n\n{frame_for_user_message(text)}\n\n{rest}"}]


@dataclass(frozen=True)
class Prompt:
    messages: list[dict[str, Any]]
    policy: ReplyShapePolicy
    dropped: tuple[str, ...]  # names of the soft parts left out of the messages


def build(variant: Variant, scenario: Scenario, blocks: dict[str, Any], policy: ReplyShapePolicy, layout: str) -> Prompt:
    """``blocks`` are the arguments the app gives to ``build_prompt_blocks`` on this turn, without a profile."""
    governed = governed_dimensions(variant, scenario)
    text = ""
    if variant.profile:
        body = long_body(scenario.profile, variant.length, variant.rule_at, load_filler()) if variant.length else scenario.profile
        text = instructions(variant, body)
    built = build_prompt_blocks(
        **{**blocks, "governed_dimensions": governed, "user_instructions": text if variant.placement == "a" else ""}
    )
    messages = render_messages(built, layout)
    if text and variant.placement == "b":
        messages = _place_at_the_end(messages, text)
    return Prompt(messages, replace(policy, governed_dimensions=governed), built.dropped_soft)


# ---------------------------------------------------------------- gpt-oss


def _guidance_with_mixed(policy: ReplyShapePolicy) -> str:
    """UQ16: where a format part is left out, the neutral sentence goes in its place."""
    kept, dropped = split_governed(harmony_reply_guidance_parts(policy), policy.governed_dimensions)
    neutral = HARMONY_MIXED_REPLY_GUIDANCE if any(part.dimension is Dimension.FORMAT for part in dropped) else ""
    return " ".join(text for text in (neutral, "".join(part.text for part in kept).strip()) if text)


def _as_developer_message(messages: list[dict[str, Any]], **options: Any) -> str:
    """UD21: everything Qube says moves from the system message to a developer message."""
    prompt = render_harmony_final_prompt(messages, **options)
    start = "<|start|>system<|message|>"
    if not prompt.startswith(start):
        return prompt
    own = f"{start}{_HARMONY_SYSTEM}<|end|>\n<|start|>developer<|message|># Instructions\n\n"
    return own + prompt.removeprefix(start)


@contextmanager
def harmony_rendering(variant: Variant) -> Iterator[None]:
    """Renders gpt-oss prompts the variant's way, also in the engine's own thread, while the block runs."""
    if variant.harmony == "mixed":
        with patch("core.harmony_reply_guidance.harmony_reply_guidance_for_policy", _guidance_with_mixed):
            yield
    elif variant.harmony == "developer":
        with patch("core.prompt_contract.render_harmony_final_prompt", _as_developer_message):
            yield
    else:
        yield
