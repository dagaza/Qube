"""The skills block, the deep research system prompt and the "User prefs" hint stay as they are (U14b).

See ``tests/test_prompt_characterisation.py`` for what to do when one of these fails.
"""
from __future__ import annotations

import pytest

from core.preference_policy import PreferenceField, PreferencePolicy
from core.skills.registry import get_skill
from tests.prompt_characterisation_cases import describe_difference, read_golden
from tests.prompt_characterisation_other_cases import (
    OTHER_CASES,
    OTHER_GOLDEN_DIR,
    SKILL_CASES,
    THREE_LONGEST_SKILLS,
    SkillCase,
    activate_case,
    render_other_case,
    skill_context,
)

_SKILLS = {case.name: case for case in SKILL_CASES}


@pytest.mark.parametrize("case", OTHER_CASES, ids=lambda c: c.name)
def test_other_prompt_matches_golden(case) -> None:
    stored = read_golden(case.name, OTHER_GOLDEN_DIR)
    assert stored is not None, f"no golden file for {case.name}"
    rendered = render_other_case(case)
    if rendered != stored:
        pytest.fail(f"the text of {case.name} changed:\n{describe_difference(stored, rendered)}", pytrace=False)


def test_goldens_and_cases_match_one_to_one() -> None:
    names = [case.name for case in OTHER_CASES]
    assert len(names) == len(set(names)), "case names must be unique"
    assert sorted(names) == sorted(path.stem for path in OTHER_GOLDEN_DIR.glob("*"))


@pytest.mark.parametrize(
    ("name", "active", "auto"),
    [
        ("skills_none_match", (), ()),
        ("skills_forced", ("scientific_research",), ()),
        ("skills_auto", ("scientific_research",), ("scientific_research",)),
        ("skills_forced_and_auto", ("socratic_tutor", "scientific_research"), ("scientific_research",)),
        ("skills_auto_ranked_by_score", ("writing_assistance", "scientific_research"), ("writing_assistance", "scientific_research")),
        ("skills_three_forced", THREE_LONGEST_SKILLS, ()),
        # UV50: the fourth skill, and one of two that exclude each other, are dropped.
        ("skills_four_forced", THREE_LONGEST_SKILLS, ()),
        ("skills_two_forced_of_one_group", ("software_engineering",), ()),
    ],
)
def test_skill_cases_activate_what_they_claim(name, active, auto) -> None:
    result = activate_case(_SKILLS[name])
    assert tuple(a.skill_id for a in result.activations) == active
    assert result.auto_skill_ids == auto
    assert result.forced_skill_ids == _SKILLS[name].forced


def test_skill_budget_boundary() -> None:
    """The block fits when the budget is one character longer than it, and loses a skill below that."""

    def block(char_budget: int) -> str:
        return activate_case(SkillCase("boundary", forced=THREE_LONGEST_SKILLS, char_budget=char_budget)).prompt_block

    whole = block(1200)
    assert block(len(whole) + 1) == whole
    assert block(len(whole)).count("\n[") == 2


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="UV30: a skill longer than the budget is cut mid-text; U16 drops it whole",
)
def test_requested_skill_is_never_cut() -> None:
    case = _SKILLS["skills_budget_cuts_text"]
    fragment = get_skill(case.forced[0]).build_prompt_fragment(skill_context(case), 1.0)
    block = activate_case(case).prompt_block
    assert block == "" or fragment in block


@pytest.mark.parametrize("name", ["skills_budget_drops_last", "skills_budget_below_wrapper"])
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="UV49: a skill left out for the budget is still reported as active; U16 fixes it",
)
def test_active_skill_is_in_the_block(name) -> None:
    result = activate_case(_SKILLS[name])
    missing = [a.skill_id for a in result.activations if f"[{get_skill(a.skill_id).name}]" not in result.prompt_block]
    assert not missing


def _hint(*, route: str = "NONE", query: str = "", **fields: tuple[str, str]) -> str:
    policy = PreferencePolicy(fields={key: PreferenceField(*value) for key, value in fields.items()})
    return policy.compact_prompt_context(query=query, route=route)


_INFERRED = {
    "units": ("imperial", "inferred"),
    "display_name": ("Alex", "inferred"),
    "verbosity": ("concise", "inferred"),
}


@pytest.mark.parametrize(
    ("expected", "kwargs"),
    [
        ("", {}),
        ("", {"locale": ("en-GB", "explicit")}),
        ("User prefs: metric units. Apply silently.", {"units": ("metric", "explicit")}),
        ("User prefs: metric units. Apply silently.", {"temperature": ("celsius", "inferred")}),
        ("User prefs: imperial units. Apply silently.", {"temperature": ("fahrenheit", "inferred")}),
        ('User prefs: call user "Alex". Apply silently.', {"display_name": ("Alex", "explicit")}),
        ('User prefs: imperial units, call user "Alex", concise tone. Apply silently.', _INFERRED),
        ("User prefs: metric units. Apply silently.", {"route": "WEB", "units": ("metric", "explicit")}),
        ("User prefs: metric units. Apply silently.", {"route": "INTERNET", "units": ("metric", "explicit")}),
        ("", {"route": "RAG", "units": ("metric", "explicit")}),
        (
            "User prefs: metric units. Apply silently.",
            {"route": "RAG", "query": "What's the weather today?", "units": ("metric", "explicit")},
        ),
    ],
)
def test_preference_hint_text(expected, kwargs) -> None:
    assert _hint(**kwargs) == expected


def test_preference_hint_ignores_where_a_value_came_from() -> None:
    """U3a changes this while a profile is active: inferred values then leave the hint (UD17)."""
    explicit = {key: (value, "explicit") for key, (value, _) in _INFERRED.items()}
    assert _hint(**explicit) == _hint(**_INFERRED)


def test_preference_hint_is_cut_at_120_characters() -> None:
    longest = _hint(**{**_INFERRED, "units": ("metric", "explicit"), "display_name": ("N" * 51, "explicit")})
    assert longest.endswith("concise tone. Apply silently.") and len(longest) == 120
    cut = _hint(**{**_INFERRED, "units": ("metric", "explicit"), "display_name": ("N" * 52, "explicit")})
    assert cut.endswith("Apply silently") and len(cut) == 120
