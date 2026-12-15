"""
Tags for the pieces of text Qube adds to a chat prompt.

Each piece has a stable name, a tier saying how it ranks against the user's own standing
instructions, and, when it is only a style default, the dimension it sets. ``split_governed`` leaves
out the style defaults that the user's instructions replace. See docs/user_instructions_plan.md §5.4.

This module imports nothing from ``core``, so any prompt module can use it.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class PromptTier(str, Enum):
    HARD = "hard"  # a rule, or a fact about the turn: never dropped
    REQUEST = "request"  # comes from the user's current message: never dropped
    SOFT = "soft"  # a style default, which the user's instructions may replace
    AUTO_SKILL = "auto_skill"  # guidance from the skills block


class Dimension(str, Enum):
    """What a soft part sets."""

    LENGTH = "length"
    FORMAT = "format"
    FOLLOW_UPS = "follow_ups"


@dataclass(frozen=True)
class TaggedPart:
    """
    One piece of a suffix.

    ``name`` is unique within a prompt and always has the same tier and dimension. In a suffix of
    several parts, each ``text`` brings its own leading space, so any of them can be left out.
    """

    name: str
    text: str
    tier: PromptTier = PromptTier.HARD
    dimension: Dimension | None = None


def split_governed(
    parts: tuple[TaggedPart, ...], governed: frozenset[Dimension]
) -> tuple[tuple[TaggedPart, ...], tuple[TaggedPart, ...]]:
    """The parts to keep, and the soft ones on a dimension that the user's instructions cover."""
    if not governed:
        return parts, ()
    dropped = tuple(part for part in parts if part.tier is PromptTier.SOFT and part.dimension in governed)
    return tuple(part for part in parts if part not in dropped), dropped
