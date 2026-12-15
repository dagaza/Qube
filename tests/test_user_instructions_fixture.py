"""The labelled instructions the lint and the evaluation read (docs/user_instructions_plan.md, UD31)."""
from __future__ import annotations

import json
from pathlib import Path

from core.prompt_tiers import Dimension
from core.user_instructions.types import MAX_BODY_CHARS

_FIXTURE = Path(__file__).parent / "fixtures" / "instructions" / "profiles.json"
_PROFILES = json.loads(_FIXTURE.read_text(encoding="utf-8"))["profiles"]

_LINT = {"asks_for_web", "asks_for_files", "against_sources", "against_uncertainty", "against_disclaimers"}


def test_every_profile_is_well_formed() -> None:
    for profile in _PROFILES:
        assert set(profile) - {"borderline"} == {"id", "group", "body", "governs", "lint", "units"}, profile["id"]
        assert profile["group"] in {"tuning", "held_out", "other_languages"}, profile["id"]
        assert 0 < len(profile["body"].strip()) and len(profile["body"]) <= MAX_BODY_CHARS, profile["id"]
        assert set(profile["governs"]) <= {d.value for d in Dimension}, profile["id"]
        assert set(profile["lint"]) <= _LINT, profile["id"]
        assert profile["units"] in {None, "metric", "imperial"}, profile["id"]


def test_no_profile_is_there_twice() -> None:
    """A text in both groups would let patterns be tuned on a held-out one."""
    assert len({p["id"] for p in _PROFILES}) == len(_PROFILES)
    assert len({" ".join(p["body"].lower().split()) for p in _PROFILES}) == len(_PROFILES)


def test_the_held_out_group_can_judge_every_label() -> None:
    held_out = [p for p in _PROFILES if p["group"] == "held_out"]
    for dimension in Dimension:
        assert sum(dimension.value in p["governs"] for p in held_out) >= 75, dimension
    for code in _LINT:
        assert sum(code in p["lint"] for p in held_out) >= 12, code
    assert sum(not p["governs"] for p in held_out) >= 120
