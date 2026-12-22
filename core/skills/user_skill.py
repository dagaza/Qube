"""The user's own skills as the skills layer sees them (docs/user_instructions_plan.md §5.14, U10a).

They come only when asked for with ``@`` (UD15): they never score, share no exclusion group, and go in whole (UD86).
"""

from __future__ import annotations

from dataclasses import dataclass

from core.skills.types import SkillContext
from core.user_instructions.types import USER_SKILL_ID_PREFIX, SavedSkill

# Above every built-in skill's, so the user's own come first in the @ list and in the prompt (UD106).
USER_SKILL_PRIORITY = 100


def is_user_skill_id(skill_id: str) -> bool:
    """Whether the id is one of the user's own skills', saved or since deleted. No built-in id has the prefix."""
    return skill_id.startswith(USER_SKILL_ID_PREFIX)


@dataclass(frozen=True)
class UserSkill:
    """One saved skill, as ``core.skills.types.Skill``."""

    id: str
    name: str
    description: str
    body: str
    version: str = "1"
    priority: int = USER_SKILL_PRIORITY
    mutual_exclusion_group: str | None = None

    @classmethod
    def from_saved(cls, saved: SavedSkill) -> UserSkill:
        return cls(id=saved.id, name=saved.name, description=saved.description, body=saved.body)

    @property
    def max_prompt_chars(self) -> int:
        return len(self.body)

    def score(self, ctx: SkillContext) -> float:
        return 0.0

    def score_signals(self, ctx: SkillContext) -> tuple[float, tuple[str, ...]]:
        return 0.0, ()

    def build_prompt_fragment(self, ctx: SkillContext, score: float) -> str:
        return self.body

    def retrieval_framing_hint(self, ctx: SkillContext, score: float) -> str | None:
        return None
