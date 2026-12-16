"""Qube leaves out its own style hints where the user's instructions cover them (docs/user_instructions_plan.md, U2b).

A hint goes only when it is soft and its dimension is governed; rules and requests always stay. What counts as soft
is the approved table in ``test_prompt_tiers.py``. Nothing passes governed dimensions yet, and with none the prompts
stay as they are: ``test_prompt_characterisation.py`` checks every one of them against its golden file.
"""
from __future__ import annotations

from dataclasses import fields, replace
from itertools import combinations

import pytest

from core.harmony_renderer import render_harmony_final_prompt
from core.harmony_reply_guidance import (
    harmony_reply_guidance_for_policy,
    harmony_reply_guidance_parts,
    merge_harmony_system_content,
)
from core.prompt_blocks import build_prompt_blocks
from core.prompt_renderers import render_messages
from core.prompt_tiers import Dimension, PromptTier, TaggedPart, split_governed
from core.reply_shape_policy import ReplyShapePolicy, resolve_reply_shape_policy
from core.user_instructions.prompt import frame_for_system, render_instructions_text
from core.user_instructions.types import InstructionLayer
from tests.prompt_characterisation_cases import CASES, PromptCase, build_case
from tests.test_prompt_tiers import TIER_TABLE

_SUBSETS = [frozenset(dims) for size in range(4) for dims in combinations(Dimension, size)]
_ALL = frozenset(Dimension)
_SOFT = {name: dimension for name, (tier, dimension) in TIER_TABLE.items() if tier is PromptTier.SOFT}


def _build(case: PromptCase, governed: frozenset[Dimension], text: str = "") -> tuple:
    policy, blocks = build_case(
        replace(case, blocks={**case.blocks, "governed_dimensions": governed, "user_instructions": text})
    )
    return replace(policy, governed_dimensions=governed), blocks


def _goes(part: TaggedPart, governed: frozenset[Dimension]) -> bool:
    """From the approved table, not from the part's own tag."""
    return _SOFT.get(part.name) in governed


def _joined(parts) -> str:
    return "".join(part.text for part in parts)


each_turn = pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)

# -- the system text ----------------------------------------------------------


@each_turn
def test_only_governed_soft_parts_go(case: PromptCase) -> None:
    _, before = _build(case, frozenset())
    for governed in _SUBSETS:
        _, after = _build(case, governed)
        left = [tuple(part for part in parts if not _goes(part, governed)) for parts in before.suffix_parts]

        assert after.suffix_parts == [parts for parts in left if parts]
        assert after.system_suffixes == [_joined(parts) for parts in left if parts]
        assert after.dropped_soft == tuple(p.name for parts in before.suffix_parts for p in parts if _goes(p, governed))


@each_turn
def test_rules_and_requests_always_stay(case: PromptCase) -> None:
    def firm(blocks) -> list[tuple[str, str]]:
        return [(p.name, p.text) for parts in blocks.suffix_parts for p in parts if p.name not in _SOFT]

    _, before = _build(case, frozenset())
    for governed in _SUBSETS:
        assert firm(_build(case, governed)[1]) == firm(before)


@each_turn
def test_nothing_else_in_the_turn_changes(case: PromptCase) -> None:
    _, before = _build(case, frozenset())
    changed = {"system_suffixes", "suffix_parts", "dropped_soft"}
    for governed in _SUBSETS:
        _, after = _build(case, governed)
        for field in fields(before):
            if field.name not in changed or not after.dropped_soft:
                assert getattr(after, field.name) == getattr(before, field.name), field.name


@pytest.mark.parametrize("name", sorted(_SOFT))
def test_each_soft_part_goes_with_its_own_dimension_only(name: str) -> None:
    turns = 0
    for case in CASES:
        policy, before = _build(case, frozenset())
        parts = {p.name: p for p in (*(p for parts in before.suffix_parts for p in parts), *harmony_reply_guidance_parts(policy))}
        if name not in parts:
            continue
        turns += 1
        for dimension in Dimension:
            governed_policy, blocks = _build(case, frozenset({dimension}))
            sent = _joined(p for parts in blocks.suffix_parts for p in parts) + harmony_reply_guidance_for_policy(governed_policy)
            assert (parts[name].text.strip() in sent) == (dimension is not _SOFT[name]), (case.name, dimension)
    assert turns, "no turn sends this part"


# -- the messages -------------------------------------------------------------


@each_turn
def test_both_system_layouts_lose_exactly_the_dropped_texts(case: PromptCase) -> None:
    _, before = _build(case, frozenset())
    for governed in _SUBSETS:
        _, after = _build(case, governed)
        gone = [p.text for parts in before.suffix_parts for p in parts if _goes(p, governed)]
        for layout in ("system_ok", "short_system"):
            want, got = render_messages(before, layout), render_messages(after, layout)
            for text in gone:
                assert want[0]["content"].count(text) == 1
                want[0]["content"] = want[0]["content"].replace(text, "")
            assert got == want, layout


@each_turn
def test_flatten_user_loses_exactly_the_dropped_texts(case: PromptCase) -> None:
    _, before = _build(case, frozenset())
    for governed in _SUBSETS:
        want = render_messages(before, "flatten_user")
        for parts in before.suffix_parts:
            kept = tuple(part for part in parts if not _goes(part, governed))
            if kept == parts:
                continue
            bullet, left = (" ".join(_joined(p).split()) for p in (parts, kept))
            assert want[-1]["content"].count(f"\n- {bullet}") == 1
            want[-1]["content"] = want[-1]["content"].replace(f"\n- {bullet}", f"\n- {left}" if left else "")
        assert render_messages(_build(case, governed)[1], "flatten_user") == want


def test_a_sentence_sent_twice_goes_twice() -> None:
    """A file search in strict isolation asks for prose in both rules. No turn of the case table has both."""
    for governed, copies in ((frozenset(), 2), (frozenset({Dimension.FORMAT}), 0)):
        blocks = build_prompt_blocks(
            execution_route="RAG",
            explicit_remember_active=False,
            file_search_active=True,
            strict_isolation_enabled=True,
            has_retrieval_sources=True,
            conversation_history=[{"role": "user", "content": "Hi"}],
            current_date="",
            governed_dimensions=governed,
        )
        assert len(blocks.dropped_soft) == 2 - copies
        for layout in ("system_ok", "short_system", "flatten_user"):
            contents = "".join(message["content"] for message in render_messages(blocks, layout))
            assert contents.count("Always answer with natural prose.") == copies, layout


# -- gpt-oss ------------------------------------------------------------------


@each_turn
def test_gpt_oss_guidance_loses_exactly_the_dropped_texts(case: PromptCase) -> None:
    plain, _ = _build(case, frozenset())
    whole = _joined(harmony_reply_guidance_parts(plain))
    assert harmony_reply_guidance_for_policy(plain) == whole
    for governed in _SUBSETS:
        policy, blocks = _build(case, governed)
        messages = render_messages(blocks, "system_ok")
        left = _joined(p for p in harmony_reply_guidance_parts(plain) if not _goes(p, governed)).strip()

        assert harmony_reply_guidance_for_policy(policy) == left
        assert harmony_reply_guidance_parts(policy) == harmony_reply_guidance_parts(plain), "the caller sees every part"
        with_all = render_harmony_final_prompt(messages, reply_shape_policy=plain)
        assert with_all.count(f"\n\n{whole}<|end|>") == 1
        want = with_all.replace(f"\n\n{whole}<|end|>", f"\n\n{left}<|end|>" if left else "<|end|>")
        assert render_harmony_final_prompt(messages, reply_shape_policy=policy) == want


def _policy(query: str, *governed: Dimension, route: str = "NONE") -> ReplyShapePolicy:
    return replace(
        resolve_reply_shape_policy(execution_route=route, user_query=query), governed_dimensions=frozenset(governed)
    )


_MIXED, _BRIEF, _STRUCTURED, _LIST = "Tell me about compost.", "What is the capital of Peru?", "Explain how compost works.", "List the main types of soil."


@pytest.mark.parametrize(
    ("query", "governed", "left"),
    [
        (_MIXED, (Dimension.FORMAT,), ""),
        (_MIXED, (Dimension.LENGTH, Dimension.FOLLOW_UPS), "Use section formatting only if it improves clarity."),
        (_BRIEF, (Dimension.FORMAT,), "Respond in a single concise answer."),
        (_BRIEF, (Dimension.LENGTH,), "Do not use section formatting."),
        (_BRIEF, (Dimension.LENGTH, Dimension.FORMAT), ""),
        (_STRUCTURED, tuple(Dimension), "Do not restate the question, add a sources list, or narrate your reasoning process."),
    ],
)
def test_what_is_left_of_the_guidance(query: str, governed: tuple[Dimension, ...], left: str) -> None:
    policy = _policy(query, *governed)
    assert harmony_reply_guidance_for_policy(policy) == left
    assert merge_harmony_system_content(["You are Qube."], reply_shape_policy=policy) == "You are Qube." + (f"\n\n{left}" if left else "")


def test_a_request_for_a_list_keeps_its_guidance() -> None:
    assert harmony_reply_guidance_for_policy(_policy(_LIST, *Dimension)) == harmony_reply_guidance_for_policy(_policy(_LIST))


def test_no_empty_system_message_is_sent() -> None:
    """With no guidance left and no system text, as in a layout without a system message."""
    policy = _policy(_MIXED, Dimension.FORMAT)
    assert merge_harmony_system_content([], reply_shape_policy=policy) == ""
    question = [{"role": "user", "content": "Hi"}]
    for messages in (question, [*question, {"role": "assistant", "content": "Hello."}, {"role": "user", "content": "Go on"}]):
        assert "<|start|>system" in render_harmony_final_prompt(messages, reply_shape_policy=_policy(_MIXED))
        prompt = render_harmony_final_prompt(messages, reply_shape_policy=policy)
        assert "<|start|>system" not in prompt and prompt.startswith("<|start|>user<|message|>")


# -- the pieces ---------------------------------------------------------------


def test_split_governed() -> None:
    rule = TaggedPart("rule", " R")
    request = TaggedPart("request", " Q", PromptTier.REQUEST)
    skill = TaggedPart("skill", " S", PromptTier.AUTO_SKILL)
    length = TaggedPart("length", " L", PromptTier.SOFT, Dimension.LENGTH)
    offers = TaggedPart("offers", " F", PromptTier.SOFT, Dimension.FOLLOW_UPS)
    parts = (length, rule, request, offers, skill)

    assert split_governed(parts, frozenset()) == (parts, ())
    assert split_governed(parts, frozenset({Dimension.FORMAT})) == (parts, ())
    assert split_governed(parts, frozenset({Dimension.LENGTH})) == ((rule, request, offers, skill), (length,))
    assert split_governed(parts, _ALL) == ((rule, request, skill), (length, offers))
    assert split_governed((length,), _ALL) == ((), (length,))


def test_a_firm_part_stays_even_with_a_dimension() -> None:
    """No part has both today; the tier decides."""
    for tier in (PromptTier.HARD, PromptTier.REQUEST, PromptTier.AUTO_SKILL):
        part = TaggedPart("x", " x", tier, Dimension.LENGTH)
        assert split_governed((part,), _ALL) == ((part,), ())


def test_a_policy_covers_nothing_by_default() -> None:
    policy = resolve_reply_shape_policy(execution_route="NONE", user_query="Hi")
    assert policy.governed_dimensions == frozenset()
    assert "governed_dimensions" not in policy.trace_fields()


def test_a_profile_on_length_format_and_offers() -> None:
    """The whole system message of an ordinary question, with the block in place of the hints it covers."""
    case = next(case for case in CASES if case.name == "none_brief")
    text = render_instructions_text([InstructionLayer("user", "Answer at length, in plain prose, with no offers at the end.")])
    _, before = _build(case, frozenset(), text)
    _, after = _build(case, _ALL, text)
    system = render_messages(after, "system_ok")[0]["content"]
    assert after.user_instructions.endswith(text.split("\n", 1)[1]) and frame_for_system(after.user_instructions) in system
    assert after.dropped_soft == ("reply_shape.brief", "align.soft_length", "nudge.offer", "nudge.format")
    assert len(system) < len(render_messages(before, "system_ok")[0]["content"])
    for name, hint in {p.name: p.text.strip() for parts in before.suffix_parts for p in parts}.items():
        assert (hint in system) == (name not in _SOFT), name
