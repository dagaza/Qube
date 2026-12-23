"""Every piece of text ``build_prompt_blocks`` adds is tagged, and so is the guidance for gpt-oss
(user instructions plan, U15).

The table below is the approved one (§5.4 of docs/user_instructions_plan.md). A soft part may later be
dropped when the user's own instructions cover its dimension, so a wrong tag would drop the wrong text.
Change the table only with an approved change to the plan's.
"""
from __future__ import annotations

import pytest

from core.harmony_reply_guidance import harmony_reply_guidance_parts, merge_harmony_system_content
from core.memory_filters import (
    CHAT_PERSONALITY_SUFFIX,
    FILE_SEARCH_SYSTEM_SUFFIX,
    STRICT_ISOLATION_SYSTEM_SUFFIX,
)
from core.prompt_blocks import _INTERNAL_ALIGN_DEFAULT, _INTERNAL_ALIGN_NVIDIA
from core.prompt_tiers import Dimension, PromptTier
from tests.prompt_characterisation_cases import CASES, build_case

_HARD = (
    "align.anti_leak",
    "date",
    "diagnostics.hint",
    "disclaimer.financial",
    "disclaimer.legal",
    "disclaimer.medical",
    "empty.document_missing",
    "empty.finance",
    "empty.help",
    "empty.legal",
    "empty.library",
    "empty.library_and_memory_insufficient",
    "empty.library_insufficient",
    "empty.library_off",
    "empty.memory_insufficient",
    "empty.no_sources",
    "empty.retrieval_insufficient",
    "empty.web",
    "empty.web_composer",
    "empty.web_off",
    "follow_up.no_sources",
    "follow_up.web_empty",
    "harmony.rule",
    "memory.not_saved",
    "nudge.rule",
    "prefs.apply",
    "prefs.hint",
    "prior_unreliable",
    "reply_shape.follow_up",
    "reply_shape.uncertainty",
    "reply_shape.untagged",
    "route.capability",
    "route.citation_discipline",
    "route.cite_must",
    "route.conversation_ref",
    "route.evidence_conflict",
    "route.file_search",
    "route.grounding",
    "route.help",
    "route.help_canonical",
    "route.low_reliability",
    "route.multi_source",
    "route.narrative",
    "route.recall_fusion",
    "route.strict_isolation",
    "salience",
)

TIER_TABLE: dict[str, tuple[PromptTier, Dimension | None]] = {
    **{name: (PromptTier.HARD, None) for name in _HARD},
    "align.soft_length": (PromptTier.SOFT, Dimension.LENGTH),
    "harmony.brief_format": (PromptTier.SOFT, Dimension.FORMAT),
    "harmony.brief_length": (PromptTier.SOFT, Dimension.LENGTH),
    "harmony.enumeration": (PromptTier.REQUEST, None),
    "harmony.mixed": (PromptTier.SOFT, Dimension.FORMAT),
    "harmony.structure": (PromptTier.SOFT, Dimension.FORMAT),
    "nudge.format": (PromptTier.SOFT, Dimension.FORMAT),
    "nudge.offer": (PromptTier.SOFT, Dimension.FOLLOW_UPS),
    "reply_shape.brief": (PromptTier.SOFT, Dimension.LENGTH),
    "reply_shape.enumeration": (PromptTier.REQUEST, None),
    "reply_shape.structured_default": (PromptTier.SOFT, Dimension.FORMAT),
    "reply_shape.structured_request": (PromptTier.REQUEST, None),
    "route.file_search_prose": (PromptTier.SOFT, Dimension.FORMAT),
    "route.strict_isolation_prose": (PromptTier.SOFT, Dimension.FORMAT),
    "skills.auto": (PromptTier.AUTO_SKILL, None),
}

_BUILT = {case.name: build_case(case) for case in CASES}
_BLOCKS = {name: blocks for name, (_policy, blocks) in _BUILT.items()}
_HARMONY_PARTS = {name: harmony_reply_guidance_parts(policy) for name, (policy, _blocks) in _BUILT.items()}
# The same turns from a caller that passes the reply-shape hint as plain text.
_PLAIN_HINT_BLOCKS = {case.name: build_case(case, tagged_reply_shape=False)[1] for case in CASES}


def _parts(blocks):
    return [part for suffix in blocks.suffix_parts for part in suffix]


@pytest.mark.parametrize("name", _BLOCKS)
def test_parts_join_to_each_suffix(name) -> None:
    blocks = _BLOCKS[name]
    assert ["".join(part.text for part in parts) for parts in blocks.suffix_parts] == blocks.system_suffixes


@pytest.mark.parametrize("name", _BLOCKS)
def test_harmony_parts_join_to_the_guidance_sent(name) -> None:
    policy, _blocks = _BUILT[name]
    guidance = "".join(part.text for part in _HARMONY_PARTS[name])
    assert merge_harmony_system_content(["You are Qube."], reply_shape_policy=policy) == f"You are Qube.\n\n{guidance}"


@pytest.mark.parametrize("name", _BLOCKS)
def test_names_unique_within_a_prompt(name) -> None:
    names = [part.name for part in (*_parts(_BLOCKS[name]), *_HARMONY_PARTS[name])]
    assert len(names) == len(set(names))


@pytest.mark.parametrize("name", _BLOCKS)
def test_reply_shape_parts_give_the_same_prompt_as_the_hint(name) -> None:
    tagged, plain = _BLOCKS[name], _PLAIN_HINT_BLOCKS[name]
    assert tagged.system_suffixes == plain.system_suffixes
    assert not any(part.name == "reply_shape.untagged" for part in _parts(tagged))


def test_tier_table_is_pinned() -> None:
    used = {
        (part.name, (part.tier, part.dimension))
        for blocks in (*_BLOCKS.values(), *_PLAIN_HINT_BLOCKS.values())
        for part in _parts(blocks)
    } | {(part.name, (part.tier, part.dimension)) for parts in _HARMONY_PARTS.values() for part in parts}
    assert dict(sorted(used)) == dict(sorted(TIER_TABLE.items()))
    assert len(used) == len(TIER_TABLE), "a name has two different tags"


def test_only_soft_parts_have_a_dimension() -> None:
    for name, (tier, dimension) in TIER_TABLE.items():
        assert (dimension is not None) == (tier is PromptTier.SOFT), name


def test_any_part_of_a_mixed_suffix_can_be_left_out() -> None:
    """Each part brings its own leading space, so no words run together and no space is left over."""
    mixed = {parts for blocks in _BLOCKS.values() for parts in blocks.suffix_parts if len(parts) > 1}
    assert {parts[0].name for parts in mixed} == {
        "align.anti_leak",
        "nudge.offer",
        "reply_shape.brief",
        "reply_shape.enumeration",
        "reply_shape.follow_up",
        "reply_shape.structured_default",
        "route.file_search",
        "route.strict_isolation",
    }
    for parts in mixed:
        for part in parts:
            assert part.text == f" {part.text.strip()}", part.name


def test_joined_texts_keep_their_names() -> None:
    joined = {suffix for blocks in _BLOCKS.values() for suffix in blocks.system_suffixes}
    assert {
        CHAT_PERSONALITY_SUFFIX,
        FILE_SEARCH_SYSTEM_SUFFIX,
        STRICT_ISOLATION_SYSTEM_SUFFIX,
        _INTERNAL_ALIGN_DEFAULT,
        _INTERNAL_ALIGN_NVIDIA,
    } <= joined


def test_skill_guidance_is_set() -> None:
    """The renderers can find the skills block; it is empty when none was sent."""
    with_skill = 0
    for case in CASES:
        blocks = _BLOCKS[case.name]
        sent = [part.text for part in _parts(blocks) if part.name == "skills.auto"]
        assert sent == ([f" {blocks.skill_guidance}"] if blocks.skill_guidance else []), case.name
        with_skill += bool(sent)
    assert with_skill and any(
        case.blocks.get("skill_guidance") and not _BLOCKS[case.name].skill_guidance for case in CASES
    ), "the cases must hold a skill that is sent and one that isn't"
