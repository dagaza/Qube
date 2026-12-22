"""Case table for the prompt texts outside chat assembly that the user instructions plan changes (U14b).

The skills block, the deep research system prompt and the @diagnostics system text (U3f, UV102) have golden
files in ``other/``, next to the chat prompts' (``tests/prompt_characterisation_cases.py``). The chat cases'
@diagnostics turn passes a stand-in for that text, so it is pinned here. The "User prefs" hint is one short line, so its
expected text sits in ``tests/test_prompt_characterisation_other.py``.
"""
from __future__ import annotations

from dataclasses import dataclass

from core.knowledge.deep_research_synthesis import build_deep_research_system_prompt
from core.turn_diagnostics_prompts import diagnostics_system_addendum
from core.skills.activation import activate_skills
from core.skills.types import SkillActivationResult, SkillContext, SkillSettings
from tests.prompt_characterisation_cases import GOLDEN_DIR

OTHER_GOLDEN_DIR = GOLDEN_DIR.parent / "other"


@dataclass(frozen=True)
class SkillCase:
    """One turn's skills. ``forced`` are the skills asked for with ``@``; ``auto`` turns auto-detection on."""

    name: str
    query: str = "Help me with this."
    forced: tuple[str, ...] = ()
    auto: bool = False
    with_sources: bool = False
    char_budget: int = 1200  # the setting's default


@dataclass(frozen=True)
class DeepResearchCase:
    name: str
    coverage: str
    has_conflicts: bool


@dataclass(frozen=True)
class DiagnosticsCase:
    """The @diagnostics system text for a bundle whose explained turn has these instruction fields (None: none)."""

    name: str
    instructions: dict | None


_STUDY_QUERY = "Review the evidence from this clinical trial study."
THREE_LONGEST_SKILLS = ("meeting_processor", "decision_analysis", "problem_solving")

SKILL_CASES: tuple[SkillCase, ...] = (
    SkillCase("skills_none_match", auto=True),
    SkillCase("skills_forced", forced=("scientific_research",)),
    SkillCase("skills_forced_with_sources", forced=("scientific_research",), with_sources=True),
    # The same skill, found by auto-detection: it keeps the wrapper, where ``skills_forced`` has the requested approach
    # block (U18b).
    SkillCase("skills_auto", _STUDY_QUERY, auto=True),
    SkillCase("skills_forced_and_auto", _STUDY_QUERY, forced=("socratic_tutor",), auto=True),
    # The higher score comes first, although the other skill has the higher priority.
    SkillCase("skills_auto_ranked_by_score", "Write an essay outline and proofread the draft, citing research evidence.", auto=True),
    SkillCase("skills_three_forced", forced=THREE_LONGEST_SKILLS),
    # A requested skill is left out: the limit is three skills, and two skills of one group exclude each other. U16
    # says so in the chat (UV50).
    SkillCase("skills_four_forced", forced=(*THREE_LONGEST_SKILLS, "scientific_research")),
    SkillCase("skills_two_forced_of_one_group", forced=("creative_writing", "software_engineering")),
    # Budgets below the default, which only settings.json can set (UV30, UV49).
    SkillCase("skills_budget_cuts_text", forced=("scientific_research",), char_budget=300),
    SkillCase("skills_budget_drops_last", forced=THREE_LONGEST_SKILLS, char_budget=800),
    SkillCase("skills_budget_below_wrapper", forced=("scientific_research",), char_budget=100),
)

DEEP_RESEARCH_CASES: tuple[DeepResearchCase, ...] = tuple(
    DeepResearchCase(f"deep_research_{coverage}_{'conflicts' if conflicts else 'no_conflicts'}", coverage, conflicts)
    for coverage in ("adequate", "poor", "none")
    for conflicts in (False, True)
)

DIAGNOSTICS_CASES: tuple[DiagnosticsCase, ...] = (
    # No profile: the text every @diagnostics turn sent before U3f (UD6).
    DiagnosticsCase("diagnostics_no_profile", {"instructions_active": False, "instructions_skipped_reason": "none_active"}),
    DiagnosticsCase("diagnostics_with_profile", {"instructions_active": True, "instructions_skipped_reason": ""}),
)

OTHER_CASES: tuple[SkillCase | DeepResearchCase | DiagnosticsCase, ...] = (
    SKILL_CASES + DEEP_RESEARCH_CASES + DIAGNOSTICS_CASES
)


def diagnostics_bundle(case: DiagnosticsCase) -> dict:
    record = {} if case.instructions is None else {"instructions": dict(case.instructions)}
    return {"orchestration": {"routing": {"status": "recorded", "source": "message_forensics", "record": record}}}


def skill_context(case: SkillCase) -> SkillContext:
    return SkillContext(
        user_query=case.query,
        clean_query=case.query,
        execution_route="WEB" if case.with_sources else "NONE",
        has_retrieval_sources=case.with_sources,
        source_count=2 if case.with_sources else 0,
        follow_up_active=False,
        explicit_remember_active=False,
        file_search_active=False,
        narrative_active=False,
    )


def activate_case(case: SkillCase) -> SkillActivationResult:
    """Explicit settings, so no setting is read."""
    return activate_skills(
        skill_context(case),
        settings=SkillSettings(enabled=case.auto, total_prompt_char_budget=case.char_budget),
        forced_skill_ids=case.forced,
    )


def render_other_case(case: SkillCase | DeepResearchCase | DiagnosticsCase) -> str:
    if isinstance(case, SkillCase):
        result = activate_case(case)
        # The skills asked for go in the requested approach block, then come the others' wrapper (U18b).
        text = f"{result.requested_block}\n[end]\n{result.prompt_block}" if result.requested_block else result.prompt_block
    elif isinstance(case, DiagnosticsCase):
        text = diagnostics_system_addendum(diagnostics_bundle(case))
    else:
        text = build_deep_research_system_prompt(coverage=case.coverage, has_conflicts=case.has_conflicts)
    return f"{text}\n[end]\n"
