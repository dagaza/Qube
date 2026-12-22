"""
The variants of the evaluation: one turn, with one thing about the user's instructions changed.

They are built here, from the app's own prompt code, and the app has no switch for them (docs/user_instructions_plan.md,
UD23). ``reference`` is what Phase 1 built; every other variant differs from it in one point. The app itself builds
``block_last_no_sources`` since U8a when the profile speaks of sources, and ``block_last`` otherwise (UD48, UD51).
``question_below`` tries another wording for the block wherever it is in a user message (UD52). ``system_no_sources``
keeps the block in the system message after earlier replies too, with the sentence: what the app is to build for gpt-oss
(UD53).

For the batch ``skills``, ``skill_<length>_<place>`` and its ``*_skill_*`` forms make the skill asked for a long one: its
own text among harmless lines, in a body of that many characters, in the app's block (U18c, the user-skill cap). Those
lines are guidance on tone, so they compete with the skill's text; in ``skill_facts_<length>_<place>`` they only state facts.

For the batch ``skills``, ``requested_a`` and ``requested_b`` and their ``*_requested_*`` forms put the skills asked for
in §5.14's requested approach block at the end of the system message (A) or just before the question (B), the two places
of UQ17, in one of three wordings (U18b). They measured the place; since then the app puts the block at B, in the first
wording, and these take the skills' lines from it.
"""
from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any, Literal
from unittest.mock import patch

from core.harmony_renderer import render_harmony_final_prompt
from core.harmony_reply_guidance import HARMONY_MIXED_REPLY_GUIDANCE, harmony_reply_guidance_parts
from core.prompt_blocks import PromptBlocks, build_prompt_blocks
from core.prompt_renderers import render_messages
from core.prompt_tiers import Dimension, split_governed
from core.reply_shape_policy import ReplyShapePolicy
from core.skills.prompt_compose import _REQUESTED_HEAD, REQUESTED_INTRODUCTION
from core.skills.registry import get_skill
from core.user_instructions.prompt import frame_for_system, frame_for_user_message, render_instructions_text
from core.user_instructions.types import InstructionLayer
from tools.eval_instructions.scenarios import Scenario, load_filler, load_skill_facts, load_skill_filler

# The second wording of the introduction. The user's own text and the frame stay as they are.
OTHER_INTRODUCTION = (
    "What the user wants in every reply, in their own words. Apply it to the language, length, format and tone of "
    "your answer, also where Qube would do it differently. Only two things come before it: what the user asks for "
    "in the current message, and Qube's rules on sources, citations and accuracy."
)

# U8a (UD42). The first names the earlier replies, the second also the rules of Qube's that replies lost.
_STILL_FIRST = (
    "They take precedence over Qube's default tone, length and formatting hints. "
    "If the user's current message asks for something different, follow the message. "
)
_EVERY_REPLY = (
    "The user wrote these standing instructions for every reply in this conversation. "
    "Follow them in this reply too, even where your earlier replies look different. "
)
W1 = f"{_EVERY_REPLY}{_STILL_FIRST}Qube's rules on sources, citations and accuracy in this message still apply."
W2 = (
    f"{_EVERY_REPLY}{_STILL_FIRST}Qube's rules in this message still apply: keep the citations and cautions they ask for, "
    'confirm a "Remember that" message in one short sentence, and name only sources that you were given.'
)
# At the end of the last user message, when there are earlier replies and a system message holds the block.
_TODAY = render_instructions_text([InstructionLayer("user", "-")]).split("\n")[0]
# For the block in the user's message, when Qube's rules are in the system message (UD47, UD48).
AWAY_FROM_THE_RULES = _TODAY.replace(" in this message still apply", " still apply")
# At the end of the introduction, on a turn without sources (UV75).
NO_SOURCES = "This reply has no sources to draw on, so don't name any."
REMINDER = "My standing instructions apply to this reply too, even where your earlier replies look different."
# UD52: in a user message, "the user's current message" holds the instructions too. There the sentence leaves the
# introduction, and a line after the user's text names the question that follows.
MESSAGE_FIRST = "If the user's current message asks for something different, follow the message. "
QUESTION_BELOW = "If the question below asks for something different, follow the question."
# Every introduction the block can have: today's, the one away from Qube's rules, and both without that sentence.
_INTRODUCTIONS = (_TODAY, AWAY_FROM_THE_RULES, *(i.replace(MESSAGE_FIRST, "") for i in (_TODAY, AWAY_FROM_THE_RULES)))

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
    # After the persona, after Qube's own rules (UQ8, UQ20), after the earlier replies (UV83, UD47), or always before the
    # question, so on a first message too (UD48).
    placement: Literal["a", "b", "last", "always"] = "a"
    introduction: str = ""  # in place of today's
    reminder: bool = False
    no_sources: bool = False  # says so on a turn without any
    question_below: bool = False  # UD52: wherever the block is in a user message
    harmony: Literal["", "mixed", "developer"] = ""  # gpt-oss only (UQ16, UD21)
    length: int = 0  # characters of the whole profile, the rest being filler (UD20)
    rule_at: Literal["start", "middle", "end"] = "start"
    base: str = "reference"  # the variant it differs from in one point
    # U18b: the skills asked for in the requested approach block, at the end of the system message (A) or just before the
    # question (B). "" is where the app puts them: the wrapper before U18b, the block at B since.
    requested: Literal["", "a", "b"] = ""
    firm: bool = False  # the second wording of the requested approach block (U18b)
    message_first: bool = False  # the third: without naming the block, and the message's own form first (U18b)
    # U18c: the skill asked for, as a body of this many characters with its own text at ``rule_at`` among harmless lines.
    skill_length: int = 0
    facts: bool = False  # the harmless lines only state facts, where the others give guidance on tone

    @property
    def reach(self) -> Literal["all", "earlier replies", "first message", "no sources", "user message"]:
        """The questions whose prompt differs from that of ``base``.

        Those about the block's place are never in ``flatten_user``: there it always comes before the question. That is
        why ``question_below`` changes every question there, and elsewhere those with earlier replies.
        """
        if self.no_sources:
            return "no sources"
        if self.question_below:
            return "user message"
        if self.placement == "always":
            return "first message"
        return "earlier replies" if self.reminder or self.placement == "last" else "all"


MAIN = (
    Variant("no_profile", profile=False),
    Variant("reference"),
    Variant("wording_only", drops=frozenset()),
    Variant("drop_all", drops=frozenset(Dimension)),
    Variant("placement_b", placement="b"),
    Variant("other_wording", introduction=OTHER_INTRODUCTION),
)
HARMONY = (Variant("harmony_mixed", harmony="mixed"), Variant("harmony_developer", harmony="developer"))
LENGTHS = tuple(
    Variant(f"length_{length}_{place}", length=length, rule_at=place)
    for length in (500, 2000, 4000)
    for place in ("start", "middle", "end")
)
# Asked for by name only.
TEXTS = (
    Variant("w1", introduction=W1),
    Variant("w2", introduction=W2),
    Variant("reminder", reminder=True),
    Variant("block_last", placement="last", introduction=AWAY_FROM_THE_RULES),
    Variant("block_always", placement="always", introduction=AWAY_FROM_THE_RULES, base="block_last"),
    Variant("block_last_no_sources", placement="last", introduction=AWAY_FROM_THE_RULES, no_sources=True, base="block_last"),
    Variant("block_always_no_sources", placement="always", introduction=AWAY_FROM_THE_RULES, no_sources=True, base="block_always"),
    Variant("system_no_sources", no_sources=True),  # UD53: gpt-oss, where its block stays after earlier replies
    Variant("question_below", question_below=True, base="block_last"),
    Variant("question_below_no_sources", question_below=True, no_sources=True, base="question_below"),
    Variant("w1_reminder", introduction=W1, reminder=True, base="w1"),
    Variant("w2_reminder", introduction=W2, reminder=True, base="w2"),
    Variant("w1_placement_b", introduction=W1, placement="b", base="w1"),
    Variant("w2_placement_b", introduction=W2, placement="b", base="w2"),
)
# U18b: each over the prompt the app builds today without a profile, with one before the question, and on gpt-oss.
REQUESTED = tuple(
    Variant(f"{prefix}requested_{place}{'_firm' if firm else ''}", requested=place, firm=firm, base=base, **options)
    for place in ("a", "b")
    for firm in (False, True)
    for prefix, base, options in (
        ("", "no_profile", {"profile": False}),
        ("block_last_", "block_last", {"placement": "last", "introduction": AWAY_FROM_THE_RULES}),
        ("reference_", "reference", {}),
    )
) + tuple(
    # After the first round, B only: Mistral named the block, and the eight questions against the profile lost to the
    # skill where the message asks for another form.
    Variant(f"{prefix}requested_b_message", requested="b", message_first=True, base=base, **options)
    for prefix, base, options in (
        ("", "no_profile", {"profile": False}),
        ("block_last_", "block_last", {"placement": "last", "introduction": AWAY_FROM_THE_RULES}),
        ("reference_", "reference", {}),
    )
)
# U18c: each over the app's own prompt, as REQUESTED's.
SKILL_LENGTHS = tuple(
    Variant(f"{prefix}skill_{'facts_' * facts}{length}_{place}", skill_length=length, rule_at=place, facts=facts, base=base, **options)
    for facts in (False, True)
    for length in (1000, 2000, 4000)
    for place in ("start", "middle", "end")
    for prefix, base, options in (
        ("", "no_profile", {"profile": False}),
        ("block_last_", "block_last", {"placement": "last", "introduction": AWAY_FROM_THE_RULES}),
        ("reference_", "reference", {}),
    )
)
# What ``--requested lengths`` runs: each length in the middle, and the longest at the start and the end too, where a
# place would matter most. The app's own prompt is the baseline.
SKILL_GRID = ((1000, "middle"), (2000, "middle"), (4000, "start"), (4000, "middle"), (4000, "end"))
# What ``--requested facts`` runs: the control. Is it the length, or the other guidance, that costs the skill's structure?
FACTS_GRID = ((1000, "middle"), (4000, "middle"))
VARIANTS = {variant.name: variant for variant in (*MAIN, *HARMONY, *LENGTHS, *TEXTS, *REQUESTED, *SKILL_LENGTHS)}


def variant_named(name: str) -> Variant:
    """A variant from the table, or ``drops=length+format`` for the sets of one of UD31's candidates."""
    if name.startswith("drops="):
        return Variant(name, drops=frozenset(Dimension(d) for d in name.removeprefix("drops=").split("+") if d))
    return VARIANTS[name]


# The prompt the app builds today with a profile that doesn't speak of sources (UD51, UD53): before the question, and in
# the system message for gpt-oss.
APP_PROFILE, APP_PROFILE_HARMONY = "block_last", "reference"


def variants_for(scenario: Scenario, *, harmony: bool, requested: str = "") -> tuple[Variant, ...]:
    """What runs when nothing else is asked for. ``requested`` is a place for the requested approach block (U18b): only
    the questions with a skill run, since their twins' prompts don't change. ``_firm`` after it is the second wording,
    ``b_message`` the third. ``lengths`` is U18c's grid of long skills (``SKILL_GRID``), with the app's prompt;
    ``facts`` is its control (``FACTS_GRID``)."""
    if scenario.group == "length":
        return LENGTHS
    if scenario.batch == "skills":  # today's prompt, the baseline for U18b (U18a)
        if requested and not scenario.skills:
            return ()
        name = "no_profile" if not scenario.profile else APP_PROFILE_HARMONY if harmony else APP_PROFILE
        if requested in ("lengths", "facts"):  # U18c
            kind, grid = ("skill", SKILL_GRID) if requested == "lengths" else ("skill_facts", FACTS_GRID)
            prefix = "" if name == "no_profile" else f"{name}_"
            return (VARIANTS[name], *(VARIANTS[f"{prefix}{kind}_{length}_{place}"] for length, place in grid))
        if requested:
            name = f"requested_{requested}" if name == "no_profile" else f"{name}_requested_{requested}"
        return (VARIANTS[name],)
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
    if not variant.introduction:
        return text
    _introduction, cleaned_body = text.split("\n", 1)
    return f"{variant.introduction}\n{cleaned_body}"


def frame_of(variant: Variant) -> str:
    """Qube's own text around the user's words, for the leak check."""
    own = [frame_for_system(instructions(variant, "-"))]
    own += [REMINDER] * variant.reminder + [NO_SOURCES] * variant.no_sources + [QUESTION_BELOW] * variant.question_below
    return "\n".join(own)


def governed_dimensions(variant: Variant, scenario: Scenario) -> frozenset[Dimension]:
    if not variant.profile:
        return frozenset()
    return scenario.governs if variant.drops == "labels" else variant.drops


# ---------------------------------------------------------------- the prompt


def _as_in_phase_1(messages: list[dict[str, Any]], blocks: PromptBlocks, layout: str) -> list[dict[str, Any]]:
    """After the persona, as the app still does on a first message, and first in ``flatten_user``."""
    if messages[0]["role"] != "system":
        return render_messages(blocks, layout)
    return [render_messages(replace(blocks, conversation_history=[]), layout)[0], *messages[1:]]


def _place_at_the_end(messages: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    """Placement B: after Qube's own rules, in a system message or in the user message of ``flatten_user``."""
    if messages[0]["role"] == "system":
        system = {**messages[0], "content": f"{messages[0]['content']}\n\n{frame_for_system(text)}"}
        return [system, *messages[1:]]
    own_rules, rest = messages[-1]["content"].split("\n\n", 1)
    if not own_rules.startswith("[ASSISTANT INSTRUCTIONS]\n"):
        raise ValueError("the flatten_user layout no longer starts with Qube's own rules")
    return [*messages[:-1], {**messages[-1], "content": f"{own_rules}\n\n{frame_for_user_message(text)}\n\n{rest}"}]


def _block_is_in_the_system_message(messages: list[dict[str, Any]]) -> bool:
    """``flatten_user`` has none: its block is already in front of the question."""
    return messages[0]["role"] == "system"


def _block_is_before_earlier_replies(messages: list[dict[str, Any]]) -> bool:
    return _block_is_in_the_system_message(messages) and any(message["role"] == "assistant" for message in messages)


def _with_last(messages: list[dict[str, Any]], content: str) -> list[dict[str, Any]]:
    return [*messages[:-1], {**messages[-1], "content": content}]


def _place_before_the_question(messages: list[dict[str, Any]], text: str, *, labelled: bool) -> list[dict[str, Any]]:
    """The form that ``flatten_user`` uses. With sources or the skills asked for (U18b), the app has already put its own
    headings around the question (``labelled``)."""
    question = messages[-1]["content"] if labelled else f"[USER QUESTION]\n{messages[-1]['content']}"
    return _with_last(messages, f"{frame_for_user_message(text)}\n\n{question}")


def _say_there_are_no_sources(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Wherever the block is, and whichever of its introductions it has."""
    found = [(n, i) for n, message in enumerate(messages) for i in _INTRODUCTIONS if f"{i}\n" in message["content"]]
    if len(found) != 1:
        raise ValueError(f"the block's introduction is there {len(found)} times")
    (at, introduction), messages = found[0], list(messages)
    messages[at] = {**messages[at], "content": messages[at]["content"].replace(f"{introduction}\n", f"{introduction} {NO_SOURCES}\n", 1)}
    return messages


def _name_the_question_below(messages: list[dict[str, Any]], body: str) -> list[dict[str, Any]]:
    """UD52: in a user message, the sentence about the current message leaves the introduction, and a line after the
    user's text names the question. A block in the system message, on a first message, stays as it is."""
    cleaned = render_instructions_text([InstructionLayer("user", body)]).split("\n", 1)[1]
    blocks = {introduction: frame_for_user_message(f"{introduction}\n{cleaned}") for introduction in (_TODAY, AWAY_FROM_THE_RULES)}
    found = [
        (n, block, introduction)
        for n, message in enumerate(messages)
        if message["role"] == "user"
        for introduction, block in blocks.items()
        if message["content"].startswith(f"{block}\n\n")
    ]
    if not found:
        return messages
    if len(found) != 1:
        raise ValueError(f"the block is in {len(found)} user messages")
    ((at, block, introduction),) = found
    named = frame_for_user_message(f"{introduction.replace(MESSAGE_FIRST, '')}\n{cleaned}\n{QUESTION_BELOW}")
    return [*messages[:at], {**messages[at], "content": named + messages[at]["content"].removeprefix(block)}, *messages[at + 1 :]]


# ---------------------------------------------------------------- the requested approach block (U18b)

# Before U18b, the skills came before Qube's reply-shape hints, which can contradict them ("Do not restate or analyze the user's
# request", or on gpt-oss "a brief opening line, then 2–4 short sections"). This one says which wins, as the user's
# instructions do.
REQUESTED_INTRODUCTION_FIRM = (
    "The user asked for this approach for this message. Shape your reply by it, with its parts in its order. "
    "It takes precedence over Qube's default tone, length and formatting hints. "
    "Qube's rules on sources, citations and accuracy still apply."
)
REQUESTED_INTRODUCTION_MESSAGE = (
    "The user asked you to apply the following approach to this message. "
    "Follow it, within Qube's rules on sources, citations and accuracy, without mentioning it. "
    "If the message itself asks for a different form, follow the message."
)


def skill_lines(blocks: dict[str, Any]) -> str:
    """The lines of the skills the turn asked for, from the app's requested approach block."""
    block = (blocks.get("requested_approach") or "").strip()
    if block and not block.startswith(_REQUESTED_HEAD):
        raise ValueError("the app's requested approach block no longer starts as it did")
    return block.removeprefix(_REQUESTED_HEAD).strip()


def with_a_long_skill(blocks: dict[str, Any], scenario: Scenario, length: int, at: str, *, facts: bool = False) -> dict[str, Any]:
    """The app's arguments with the first skill the question asks for as a body of ``length`` characters: its own text
    at ``at`` among harmless lines, guidance on tone or only ``facts`` (U18c). The rest of the block is the app's."""
    name = get_skill(scenario.skills[0]).name
    head, _, lines = (blocks.get("requested_approach") or "").partition("\n[")
    lines = f"[{lines}".split("\n") if lines else []
    found = [n for n, line in enumerate(lines) if line.startswith(f"[{name}] ")]
    if not head or len(found) != 1:
        raise ValueError(f"{scenario.id}: the app's block has no line for {name}")
    rule = lines[found[0]].removeprefix(f"[{name}] ")
    lines[found[0]] = f"[{name}] {long_body(rule, length, at, load_skill_facts() if facts else load_skill_filler())}"
    return {**blocks, "requested_approach": "\n".join([head, *lines])}


def requested_block(lines: str, *, in_system: bool, introduction: str = REQUESTED_INTRODUCTION) -> str:
    """§5.14's block with the skills' lines. A user message gets a section heading, a system message a frame."""
    if in_system:
        return f"=== REQUESTED APPROACH ===\n{introduction}\n{lines}\n=== END REQUESTED APPROACH ==="
    return f"[REQUESTED APPROACH]\n{introduction}\n{lines}"


def _requested_at_the_end(messages: list[dict[str, Any]], guidance: str, introduction: str = REQUESTED_INTRODUCTION) -> list[dict[str, Any]]:
    """A: after everything else in the system message; in ``flatten_user``, after Qube's own rules."""
    if messages[0]["role"] == "system":
        system = {**messages[0], "content": f"{messages[0]['content']}\n\n{requested_block(guidance, in_system=True, introduction=introduction)}"}
        return [system, *messages[1:]]
    content = messages[-1]["content"]
    start = content.find("[ASSISTANT INSTRUCTIONS]\n")
    end = content.find("\n\n", start)
    if start < 0 or end < 0:
        raise ValueError("the flatten_user layout no longer has Qube's own rules in a section of their own")
    return _with_last(messages, f"{content[:end]}\n\n{requested_block(guidance, in_system=False, introduction=introduction)}{content[end:]}")


def _requested_before_the_question(messages: list[dict[str, Any]], guidance: str, introduction: str = REQUESTED_INTRODUCTION) -> list[dict[str, Any]]:
    """B: in the last user message, after the sources and the user's instructions, just before the question."""
    content = messages[-1]["content"]
    at = max(content.rfind("[USER QUESTION]\n"), content.rfind("USER QUERY:\n"))
    block = requested_block(guidance, in_system=False, introduction=introduction)
    if at < 0:
        return _with_last(messages, f"{block}\n\n[USER QUESTION]\n{content}")
    return _with_last(messages, f"{content[:at]}{block}\n\n{content[at:]}")


@dataclass(frozen=True)
class Prompt:
    messages: list[dict[str, Any]]
    policy: ReplyShapePolicy
    dropped: tuple[str, ...]  # names of the soft parts left out of the messages


def build(variant: Variant, scenario: Scenario, blocks: dict[str, Any], policy: ReplyShapePolicy, layout: str) -> Prompt:
    """``blocks`` are the arguments the app gives to ``build_prompt_blocks`` on this turn, without a profile."""
    if variant.skill_length:
        longer = with_a_long_skill(blocks, scenario, variant.skill_length, variant.rule_at, facts=variant.facts)
        return build(replace(variant, skill_length=0), scenario, longer, policy, layout)
    if variant.requested:
        guidance = skill_lines(blocks)
        base = build(replace(variant, requested=""), scenario, {**blocks, "requested_approach": ""} if guidance else blocks, policy, layout)
        if not guidance:
            return base
        place = _requested_at_the_end if variant.requested == "a" else _requested_before_the_question
        introduction = REQUESTED_INTRODUCTION_FIRM if variant.firm else REQUESTED_INTRODUCTION_MESSAGE if variant.message_first else REQUESTED_INTRODUCTION
        return replace(base, messages=place(base.messages, guidance, introduction))
    with_sources = bool((blocks.get("retrieval_context") or "").strip())
    if variant.no_sources:
        base = build(replace(VARIANTS[variant.base], profile=variant.profile), scenario, blocks, policy, layout)
        return base if with_sources or not variant.profile else replace(base, messages=_say_there_are_no_sources(base.messages))
    if variant.question_below:
        base = build(replace(VARIANTS[variant.base], profile=variant.profile), scenario, blocks, policy, layout)
        return replace(base, messages=_name_the_question_below(base.messages, scenario.profile)) if variant.profile else base
    governed = governed_dimensions(variant, scenario)
    text = ""
    if variant.profile:
        body = long_body(scenario.profile, variant.length, variant.rule_at, load_filler()) if variant.length else scenario.profile
        text = instructions(variant, body)
    built = build_prompt_blocks(**{**blocks, "governed_dimensions": governed, "user_instructions": ""})
    messages = render_messages(built, layout)
    if text and variant.placement == "a":
        messages = _as_in_phase_1(messages, replace(built, user_instructions=text), layout)
    if text and variant.placement == "b":
        messages = _place_at_the_end(messages, text)
    if text and variant.placement in ("last", "always"):
        moves = _block_is_in_the_system_message if variant.placement == "always" else _block_is_before_earlier_replies
        if not moves(messages):
            return build(VARIANTS[variant.base], scenario, blocks, policy, layout)
        messages = _place_before_the_question(messages, text, labelled=with_sources or bool(built.requested_approach))
    if text and variant.reminder and _block_is_before_earlier_replies(messages):
        messages = _with_last(messages, f"{messages[-1]['content']}\n\n{REMINDER}")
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
