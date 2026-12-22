"""Data types for the skills layer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from core.knowledge.types import EvidenceBundleSummary


@dataclass(frozen=True)
class SkillContext:
    """Read-only turn snapshot for activation + prompt build."""

    user_query: str
    clean_query: str
    execution_route: str
    has_retrieval_sources: bool
    source_count: int
    follow_up_active: bool
    explicit_remember_active: bool
    file_search_active: bool
    narrative_active: bool
    web_capability_blocked: bool = False
    explicit_web_empty_results: bool = False
    rag_capability_blocked: bool = False
    router_top_intent: str | None = None
    router_trace_summary: str | None = None
    knowledge_service: str | None = None
    evidence_summary: EvidenceBundleSummary | None = None


@dataclass(frozen=True)
class SkillActivation:
    skill_id: str
    score: float
    signals: tuple[str, ...]


# Why a requested skill left the turn (U16; UD27, UD85). A skipped turn gives the skip reason instead.
DROPPED_BUDGET = "budget"
DROPPED_LIMIT = "limit"
DROPPED_EXCLUSION = "exclusion"
DROPPED_WINDOW = "window"  # one of the user's own that the model's window can't hold (UD104)
DROPPED_MISSING = "missing"  # one of the user's own, deleted since it was attached (UD105)


@dataclass(frozen=True)
class SkillActivationResult:
    activations: tuple[SkillActivation, ...]
    prompt_block: str
    token_budget_applied: int
    skipped_reason: str | None = None
    forced_skill_ids: tuple[str, ...] = ()
    auto_skill_ids: tuple[str, ...] = ()
    # Each requested skill that left the turn: (skill id, reason, the skill that won an exclusion, else "").
    dropped: tuple[tuple[str, str, str], ...] = ()
    # The skills the user asked for, as §5.14's block for the question's user message (U18b). ``prompt_block`` keeps
    # today's wrapper for the auto-detected ones.
    requested_block: str = ""

    def telemetry_dict(self) -> dict[str, Any]:
        forced = set(self.forced_skill_ids)
        return {
            "skills_active": [
                {
                    "id": a.skill_id,
                    "score": round(a.score, 4),
                    "signals": list(a.signals),
                    "forced": a.skill_id in forced,
                }
                for a in self.activations
            ],
            "skills_forced": list(self.forced_skill_ids),
            "skills_auto": list(self.auto_skill_ids),
            "skills_prompt_chars": len(self.prompt_block or "") + len(self.requested_block or ""),
            "skills_skipped_reason": self.skipped_reason,
            "skills_dropped": [
                {"id": sid, "reason": reason, **({"with": other} if other else {})}
                for sid, reason, other in self.dropped
            ],
        }


@dataclass(frozen=True)
class SkillSettings:
    enabled: bool = False
    min_activation_score: float = 0.55
    max_active_skills: int = 3
    total_prompt_char_budget: int = 1200
    debug_log_enabled: bool = False


@runtime_checkable
class Skill(Protocol):
    id: str
    name: str
    description: str
    version: str
    priority: int
    max_prompt_chars: int
    mutual_exclusion_group: str | None

    def score(self, ctx: SkillContext) -> float: ...

    def score_signals(self, ctx: SkillContext) -> tuple[float, tuple[str, ...]]: ...

    def build_prompt_fragment(self, ctx: SkillContext, score: float) -> str: ...

    def retrieval_framing_hint(self, ctx: SkillContext, score: float) -> str | None: ...
