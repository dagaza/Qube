"""Data types and limits for the user's standing instructions."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal

from core.prompt_tiers import Dimension

MAX_BODY_CHARS = 4000  # UD38: set from U7c's length runs
MAX_NAME_CHARS = 60
MAX_PROFILES = 50

# The user's own skills (UD99, UD106).
MAX_SKILL_BODY_CHARS = 1000
MAX_SKILL_DESCRIPTION_CHARS = 120
MAX_SKILLS = 50
USER_SKILL_ID_PREFIX = "u."


@dataclass(frozen=True)
class InstructionProfile:
    """One named set of instructions. Times are UTC, as ``YYYY-MM-DDTHH:MM:SSZ``."""

    id: str
    name: str
    body: str
    created_at: str = ""
    updated_at: str = ""


@dataclass(frozen=True)
class SavedSkill:
    """One of the user's own skills. ``id`` is ``u.`` and 8 hex digits: made by Qube and never from the name, because ids
    are logged (UD101). Times are as in ``InstructionProfile``."""

    id: str
    name: str
    body: str
    description: str = ""
    created_at: str = ""
    updated_at: str = ""


@dataclass(frozen=True)
class ActiveInstructions:
    """The active profile's text, as a turn needs it."""

    profile_id: str
    body: str


LayerKind = Literal["organisation", "user", "folder", "chat"]


@dataclass(frozen=True)
class InstructionLayer:
    """One source of standing instructions for a turn. Only the user's own exists today."""

    kind: LayerKind
    body: str
    source_id: str = ""


@dataclass(frozen=True)
class TurnInstructions:
    """A turn's snapshot of the standing instructions (§5.5): read once, at the turn's start, and used for all of it.

    ``block`` is the text for ``PromptBlocks.user_instructions``: the introduction and the instructions, without a
    frame. It is empty when the turn goes without them, and ``skipped_reason`` says why: ``"none_active"``, an
    excluded path such as ``"diagnostics"``, or ``"window"`` once the budget leaves it out (U3b, UD57).
    """

    layers: tuple[InstructionLayer, ...] = ()
    block: str = ""
    block_chars: int = 0
    hash8: str = ""  # the first 8 hex digits of SHA-256 over ``block`` (§5.9)
    governs: frozenset[Dimension] = frozenset()
    skipped_reason: str = ""

    @property
    def active(self) -> bool:
        return bool(self.block)

    def left_out(self, reason: str) -> TurnInstructions:
        """The same snapshot for a turn that goes without it (U3b, UD57): no block and nothing governed, so the turn is
        built as one with no profile. ``block_chars`` and ``hash8`` stay, so telemetry can say what was left out."""
        return replace(self, block="", governs=frozenset(), skipped_reason=reason)

    def trace_fields(self, soft_hints_dropped: tuple[str, ...] | list[str] = ()) -> dict[str, Any]:
        """The routing-debug fields (§5.9, UD9, UD19, U3c): whether the instructions applied to the turn, and why not.

        Never the text or the profile's name. ``instructions_chars`` is the body's length, as the editor counts it;
        ``soft_hints_dropped`` are tier-table names from ``PromptBlocks.dropped_soft``.
        """
        profile_id = next((layer.source_id for layer in self.layers if layer.kind == "user"), "")
        return {
            "instructions_active": self.active,
            "instructions_profile_id": profile_id or None,
            "instructions_chars": sum(len(layer.body) for layer in self.layers),
            "instructions_hash8": self.hash8,
            "instructions_governs": sorted(dimension.value for dimension in self.governs),
            "soft_hints_dropped": list(soft_hints_dropped),
            "instructions_skipped_reason": self.skipped_reason,
        }
