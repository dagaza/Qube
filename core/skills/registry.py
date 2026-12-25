"""The skill registry: the built-in skills, and the user's own from the instruction store (U10a)."""

from __future__ import annotations

from typing import Iterable

from core.skills.builtin.consumer_buying import CONSUMER_BUYING
from core.skills.builtin.debate_critical_thinking import DEBATE_CRITICAL_THINKING
from core.skills.builtin.decision_analysis import DECISION_ANALYSIS
from core.skills.builtin.interview_preparation import INTERVIEW_PREPARATION
from core.skills.builtin.learning_coach import LEARNING_COACH
from core.skills.builtin.meeting_processor import MEETING_PROCESSOR
from core.skills.builtin.memory_reflection import MEMORY_REFLECTION
from core.skills.builtin.optional import (
    CALENDAR_TASKS,
    CREATIVE_WRITING,
    DATA_INTERPRETATION,
)
from core.skills.builtin.problem_solving import PROBLEM_SOLVING
from core.skills.builtin.productivity_planning import PRODUCTIVITY_PLANNING
from core.skills.builtin.prompt_engineering import PROMPT_ENGINEERING
from core.skills.builtin.research_synthesis import RESEARCH_SYNTHESIS
from core.skills.builtin.scientific_research import SCIENTIFIC_RESEARCH
from core.skills.builtin.software_engineering import SOFTWARE_ENGINEERING
from core.skills.builtin.socratic_tutor import SOCRATIC_TUTOR
from core.skills.builtin.task_decomposition import TASK_DECOMPOSITION
from core.skills.builtin.writing_assistance import WRITING_ASSISTANCE
from core.skills.types import Skill
from core.skills.user_skill import UserSkill, is_user_skill_id
from core.user_instructions.store import get_instruction_store

_BUILTIN_SKILLS: tuple[Skill, ...] = (
    TASK_DECOMPOSITION,
    PROBLEM_SOLVING,
    SOFTWARE_ENGINEERING,
    DECISION_ANALYSIS,
    PRODUCTIVITY_PLANNING,
    MEETING_PROCESSOR,
    PROMPT_ENGINEERING,
    RESEARCH_SYNTHESIS,
    SCIENTIFIC_RESEARCH,
    DEBATE_CRITICAL_THINKING,
    CONSUMER_BUYING,
    WRITING_ASSISTANCE,
    SOCRATIC_TUTOR,
    LEARNING_COACH,
    MEMORY_REFLECTION,
    INTERVIEW_PREPARATION,
    CALENDAR_TASKS,
    DATA_INTERPRETATION,
    CREATIVE_WRITING,
)

_REGISTRY: dict[str, Skill] = {s.id: s for s in _BUILTIN_SKILLS}


def iter_builtin_skills() -> Iterable[Skill]:
    """Qube's own skills only, for text that is published or the same for everyone, such as the help (UV23)."""
    return _REGISTRY.values()


def iter_skills() -> Iterable[Skill]:
    """Qube's skills, then the user's. The store is read each time, from memory, so an edit counts at once."""
    return (*_REGISTRY.values(), *map(UserSkill.from_saved, get_instruction_store().list_skills()))


def get_skill(skill_id: str) -> Skill | None:
    skill = _REGISTRY.get(skill_id)
    if skill is None and is_user_skill_id(skill_id):
        saved = get_instruction_store().get_skill(skill_id)
        return UserSkill.from_saved(saved) if saved is not None else None
    return skill


def register_skill(skill: Skill, *, replace: bool = False) -> None:
    """Test-only registration hook."""
    if skill.id in _REGISTRY and not replace:
        raise ValueError(f"Skill already registered: {skill.id}")
    _REGISTRY[skill.id] = skill


def reset_registry_for_tests() -> None:
    global _REGISTRY
    _REGISTRY = {s.id: s for s in _BUILTIN_SKILLS}
