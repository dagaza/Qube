"""Data types and limits for the user's standing instructions."""
from __future__ import annotations

from dataclasses import dataclass

MAX_BODY_CHARS = 2000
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
