"""Data types and limits for the user's standing instructions."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from core.prompt_tiers import Dimension

MAX_BODY_CHARS = 4000  # UD38: set from U7c's length runs
MAX_NAME_CHARS = 60
MAX_PROFILES = 50


@dataclass(frozen=True)
class InstructionProfile:
    """One named set of instructions. Times are UTC, as ``YYYY-MM-DDTHH:MM:SSZ``."""

    id: str
    name: str
    body: str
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
