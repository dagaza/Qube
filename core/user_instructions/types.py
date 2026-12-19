"""Data types and limits for the user's standing instructions."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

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
