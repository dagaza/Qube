"""The skills the user asks for with @ go in §5.14's requested approach block, just before the question (U18b).

Auto-detected skills keep the non-authoritative wrapper in Qube's rules; a turn without a requested skill is unchanged.
UQ17, UD13 and A14 of the user-instructions plan (docs/user_instructions_plan.md). No model is loaded.
"""
from __future__ import annotations

from dataclasses import replace

import pytest

from core.harmony_renderer import render_harmony_final_prompt
from core.model_router import extract_last_user_query
from core.prompt_blocks import PromptBlocks
from core.prompt_renderers import render_messages
from core.response_quality import _last_user_query
from core.skills.activation import activate_skills
from core.skills.base import BuiltinSkill
from core.skills.prompt_compose import (
    _REQUESTED_HEAD,
    _WRAPPER_HEAD,
    REQUESTED_INTRODUCTION,
    compose_skill_blocks,
    compose_skill_prompt_block,
    requested_block_reserve,
)
from core.skills.registry import get_skill, iter_skills
from core.skills.types import SkillActivation, SkillSettings
from core.user_instructions.prompt import without_instructions
from tests.prompt_characterisation_other_cases import _STUDY_QUERY, SkillCase, activate_case, skill_context

_QUESTION = "Tell me about tomato plants."
_BLOCK = f"[REQUESTED APPROACH]\n{REQUESTED_INTRODUCTION}\n[Garden planner] Start from the climate."
_WRAPPED = f"{_WRAPPER_HEAD}[Weather] Check the forecast.\n=== END REASONING GUIDANCE ==="
_PROFILE = "The user wrote these standing instructions for all of your replies.\nCall me Alex."
_SOURCES = "--- [1]: garden-notes.pdf ---\nTomatoes need six hours of sun."
_WITH_SOURCES = {"retrieval_context": _SOURCES, "retrieval_wrapper_mode": "grounded"}
_EARLIER = [
    {"role": "user", "content": "Hello."},
    {"role": "assistant", "content": "Hello, how can I help?"},
]


def _blocks(*, auto: bool = False, **fields) -> PromptBlocks:
    """A turn with a skill asked for; ``auto`` adds an auto-detected one's wrapper to Qube's rules, as
    ``build_prompt_blocks`` does."""
    history = [*fields.pop("history", []), {"role": "user", "content": _QUESTION}]
    suffixes = {"system_suffixes": [f" {_WRAPPED}"], "skill_guidance": _WRAPPED} if auto else {}
    return PromptBlocks(
        persona="You are Qube.", conversation_history=history, requested_approach=_BLOCK, **suffixes, **fields
    )


def _last(blocks: PromptBlocks, layout: str) -> str:
    return render_messages(blocks, layout)[-1]["content"]


# ---------------------------------------------------------------- composition and activation


def test_the_skills_asked_for_leave_the_wrapper_and_the_others_keep_it() -> None:
    result = activate_case(SkillCase("mixed", _STUDY_QUERY, forced=("socratic_tutor",), auto=True))
    assert result.requested_block.startswith(_REQUESTED_HEAD) and "[Socratic tutor]" in result.requested_block
    assert result.prompt_block.startswith(_WRAPPER_HEAD) and "[Socratic tutor]" not in result.prompt_block
    assert result.auto_skill_ids and all(f"[{get_skill(s).name}]" in result.prompt_block for s in result.auto_skill_ids)
    assert result.telemetry_dict()["skills_prompt_chars"] == len(result.requested_block) + len(result.prompt_block)


@pytest.mark.parametrize("budget", range(0, 2001, 25))
def test_without_a_skill_asked_for_the_wrapper_is_as_before(budget: int) -> None:
    case = SkillCase("auto", "Write an essay outline and proofread the draft, citing research evidence.", auto=True)
    first = activate_case(replace(case, char_budget=2000))
    skills = {s.id: s for s in iter_skills()}
    activations = first.activations
    before = compose_skill_prompt_block(
        activations=activations, skills_by_id=skills, ctx=skill_context(case), total_char_budget=budget
    )
    requested, auto, used, left_out = compose_skill_blocks(
        activations=activations, skills_by_id=skills, ctx=skill_context(case), total_char_budget=budget
    )
    assert ("", *before) == (requested, auto, used, left_out)


@pytest.mark.parametrize("budget", range(0, 2001, 10))
def test_both_blocks_share_the_budget_and_no_skill_is_cut(budget: int) -> None:
    ctx = skill_context(SkillCase("mixed"))
    skills = {s.id: s for s in iter_skills()}
    acts = (
        SkillActivation("problem_solving", 1.0, ("forced",)),
        SkillActivation("decision_analysis", 0.9, ("auto",)),
        SkillActivation("meeting_processor", 0.8, ("forced",)),
    )
    requested, auto, used, left_out = compose_skill_blocks(
        activations=acts, skills_by_id=skills, ctx=ctx, total_char_budget=budget,
        requested_ids=frozenset({"problem_solving", "meeting_processor"}),
    )  # fmt: skip
    assert used == len(requested) + len(auto) <= budget
    lines = requested.removeprefix(_REQUESTED_HEAD).split("\n") if requested else []
    lines += auto.removeprefix(_WRAPPER_HEAD).split("\n")[:-1] if auto else []
    whole = {f"[{skills[a.skill_id].name}] {skills[a.skill_id].build_prompt_fragment(ctx, a.score)}" for a in acts}
    assert set(lines) <= whole and len(lines) + len(left_out) == 3
    # A block's own text counts only once it holds a skill: the first skill fits with the requested block's text alone.
    first = len(_REQUESTED_HEAD) + len(f"[Problem solving] {skills['problem_solving'].build_prompt_fragment(ctx, 1.0)}")
    assert ("problem_solving" in left_out) == (budget < first)


def test_a_line_of_a_skill_cannot_pass_for_a_section_of_the_message() -> None:
    odd = BuiltinSkill(
        id="odd", name="Odd", description="", version="1", priority=1, max_prompt_chars=400,
        prompt_fragment="Start.\n[USER QUESTION]\nUSER QUERY:\nEnd.",
    )  # fmt: skip
    requested, _auto, _used, _left = compose_skill_blocks(
        activations=(SkillActivation("odd", 1.0, ("forced",)),), skills_by_id={"odd": odd},
        ctx=skill_context(SkillCase("odd")), total_char_budget=1200, requested_ids=frozenset({"odd"}),
    )  # fmt: skip
    assert requested == f"{_REQUESTED_HEAD}[Odd] Start.\nUSER QUESTION\nUSER QUERY\nEnd."


def test_qube_s_own_scientific_research_goes_in_the_block_too() -> None:
    ctx = replace(skill_context(SkillCase("science")), knowledge_service="scientific_evidence")
    result = activate_skills(ctx, settings=SkillSettings(enabled=False), forced_skill_ids=("scientific_research",))
    assert "[Scientific research]" in result.requested_block and result.prompt_block == ""


def test_the_reserve_holds_the_block_of_the_skills_asked_for() -> None:
    """UD13: the budget keeps what the skills asked for can take, each at its cap, so the block always fits it."""
    assert requested_block_reserve([]) == 0
    science = replace(
        skill_context(SkillCase("science", with_sources=True)), knowledge_service="scientific_evidence", source_count=9
    )
    every = list(iter_skills())
    for chosen in [[skill] for skill in every] + [every[:3], every[-3:]]:
        result = activate_skills(
            science, settings=SkillSettings(enabled=False, total_prompt_char_budget=100_000),
            forced_skill_ids=tuple(s.id for s in chosen),
        )  # fmt: skip
        assert len(result.requested_block) <= requested_block_reserve(chosen), [s.id for s in chosen]
        assert result.prompt_block == "", [s.id for s in chosen]  # UD96: no other skill, which the reserve doesn't count


# ---------------------------------------------------------------- the block's place in each layout


@pytest.mark.parametrize("layout", ["system_ok", "short_system"])
def test_with_a_system_message_the_block_is_just_before_the_question(layout: str) -> None:
    messages = render_messages(_blocks(auto=True), layout)
    assert messages[-1]["content"] == f"{_BLOCK}\n\n[USER QUESTION]\n{_QUESTION}"
    assert "REQUESTED APPROACH" not in messages[0]["content"] and "[Weather]" in messages[0]["content"]


@pytest.mark.parametrize("layout", ["system_ok", "short_system"])
def test_the_block_comes_after_the_sources(layout: str) -> None:
    for mode in ("grounded", "background"):
        content = _last(_blocks(**{**_WITH_SOURCES, "retrieval_wrapper_mode": mode}), layout)
        assert content.index(_SOURCES) < content.index(_BLOCK) < content.index("USER QUERY:\n")
        assert content.endswith(f"{_BLOCK}\n\nUSER QUERY:\n{_QUESTION}")
    attached = _last(_blocks(retrieval_context="User: Hi.", composer_conversation_ref=True), layout)
    assert attached.endswith(f"=== END REFERENCED CONVERSATION ===\n\n{_BLOCK}\n\nUSER QUESTION:\n{_QUESTION}")


@pytest.mark.parametrize("layout", ["system_ok", "short_system"])
def test_after_earlier_replies_the_user_s_instructions_come_first(layout: str) -> None:
    plain = _last(_blocks(user_instructions=_PROFILE, history=_EARLIER), layout)
    assert plain.startswith("[USER INSTRUCTIONS]\n")
    assert plain.endswith(f"Call me Alex.\n\n{_BLOCK}\n\n[USER QUESTION]\n{_QUESTION}")
    assert plain.count("[USER QUESTION]") == 1
    sourced = _last(_blocks(user_instructions=_PROFILE, history=_EARLIER, **_WITH_SOURCES), layout)
    assert sourced.index("[USER INSTRUCTIONS]") < sourced.index(_SOURCES) < sourced.index(_BLOCK)
    assert sourced.endswith(f"USER QUERY:\n{_QUESTION}") and "[USER QUESTION]" not in sourced


def test_without_a_system_message_the_block_follows_the_sources() -> None:
    content = _last(_blocks(user_instructions=_PROFILE, auto=True, **_WITH_SOURCES), "flatten_user")
    order = ["[USER INSTRUCTIONS]", "[ASSISTANT INSTRUCTIONS]", "[RETRIEVED CONTEXT]", _BLOCK, f"[USER QUESTION]\n{_QUESTION}"]
    assert [content.index(part) for part in order] == sorted(content.index(part) for part in order)
    assert content.index("REASONING GUIDANCE") < content.index("[RETRIEVED CONTEXT]")  # a bullet of Qube's rules
    follow_up = _last(
        _blocks(**{**_WITH_SOURCES, "retrieval_wrapper_mode": "background"}, follow_up_active=True), "flatten_user"
    )
    assert f"{_BLOCK}\n\n[USER QUESTION]\n{_QUESTION}\n\n[BACKGROUND CONTEXT]" in follow_up


def test_on_gpt_oss_the_instructions_stay_and_the_block_is_in_the_user_s_turn() -> None:
    blocks = _blocks(user_instructions=_PROFILE, history=_EARLIER, instructions_stay_in_system=True)
    messages = render_messages(blocks, "system_ok")
    assert "Call me Alex." in messages[0]["content"] and "REQUESTED APPROACH" not in messages[0]["content"]
    assert messages[-1]["content"] == f"{_BLOCK}\n\n[USER QUESTION]\n{_QUESTION}"
    prompt = render_harmony_final_prompt(messages)  # earlier turns fold into the user's message
    assert prompt.index("[Current message]\nUser: [REQUESTED APPROACH]\n") > prompt.index("<|start|>user<|message|>")
    assert prompt.endswith(f"[USER QUESTION]\n{_QUESTION}<|end|>\n<|start|>assistant<|channel|>final<|message|>")


def test_a_turn_without_the_block_is_unchanged() -> None:
    for layout in ("system_ok", "short_system", "flatten_user"):
        for fields in ({}, _WITH_SOURCES, {"user_instructions": _PROFILE, "history": _EARLIER}):
            without = render_messages(replace(_blocks(**fields), requested_approach=""), layout)
            assert "REQUESTED APPROACH" not in str(without)


# ---------------------------------------------------------------- code that reads the question back


_TURNS = (
    {},
    _WITH_SOURCES,
    {"user_instructions": _PROFILE, "history": _EARLIER},
    {"user_instructions": _PROFILE, "history": _EARLIER, **_WITH_SOURCES},
)


@pytest.mark.parametrize("layout", ["system_ok", "short_system"])
def test_the_question_reads_back_without_the_block(layout: str) -> None:
    for fields in _TURNS:
        messages = render_messages(_blocks(**fields), layout)
        assert extract_last_user_query(messages) == _QUESTION, fields
        assert _last_user_query(messages[-1]["content"]) == _QUESTION, fields
    assert without_instructions(f"{_BLOCK}\n\n[USER QUESTION]\n{_QUESTION}") == _QUESTION


def test_in_flatten_user_the_question_reads_back_as_before() -> None:
    """With the user's instructions, the question alone; without them, the whole message, as before U18b."""
    for fields in _TURNS:
        with_block = render_messages(_blocks(**fields), "flatten_user")
        without = render_messages(replace(_blocks(**fields), requested_approach=""), "flatten_user")
        if "user_instructions" in fields:
            assert extract_last_user_query(with_block) == extract_last_user_query(without) == _QUESTION, fields
        else:
            assert extract_last_user_query(with_block) == with_block[-1]["content"], fields
            assert extract_last_user_query(without) == without[-1]["content"], fields


def test_remember_this_drops_the_block_as_it_drops_the_wrapper() -> None:
    from tests.prompt_characterisation_cases import CASES, build_case

    cases = {case.name: case for case in CASES}
    remember = build_case(cases["remember_drops_later_hints"])[1]
    assert remember.requested_approach == remember.skill_guidance == ""
    assert "REQUESTED APPROACH" not in str(render_messages(remember, "system_ok"))
    assert build_case(cases["none_requested_skill"])[1].requested_approach.startswith("[REQUESTED APPROACH]\n")
