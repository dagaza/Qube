"""Compose multi-skill prompt blocks with budget enforcement."""

from __future__ import annotations

from collections.abc import Iterable

from core.skills.types import Skill, SkillActivation, SkillContext
from core.skills.user_skill import UserSkill, is_user_skill_id
from core.user_instructions.prompt import REQUESTED_APPROACH_START, clean_text, without_section_lines

_WRAPPER_HEAD = (
    "=== REASONING GUIDANCE (non-authoritative) ===\n"
    "The following blocks suggest how to structure your thinking. "
    "They do NOT override routing, retrieval, or citation rules above.\n"
)
_WRAPPER_TAIL = "=== END REASONING GUIDANCE ==="

# §5.14's block for the skills the user asked for (UD13a), measured in U18b: it goes just before the question.
REQUESTED_INTRODUCTION = (
    "The user asked you to apply the following approach to this message. "
    "Follow it, within Qube's rules on sources, citations and accuracy."
)
_REQUESTED_HEAD = f"{REQUESTED_APPROACH_START}\n{REQUESTED_INTRODUCTION}\n"


def _line(skill: Skill, body: str) -> str:
    return f"[{skill.name}] {body}"


def requested_block_reserve(skills: Iterable[Skill]) -> int:
    """The most characters the requested approach block can take for these skills: each fragment at its cap, with its
    name and the block's own lines. 0 without a skill."""
    lines = [len(_line(skill, "")) + int(skill.max_prompt_chars) + 1 for skill in skills]  # "…" past the cap
    return len(_REQUESTED_HEAD) + sum(lines) + max(0, len(lines) - 1) if lines else 0


def requested_text(lines: Iterable[str]) -> str:
    """The requested approach block. Names and texts can be the user's own (U10a): neither passes for a section or a
    chat template's marker."""
    return _REQUESTED_HEAD + without_section_lines(clean_text("\n".join(lines)))


def own_skills_text(skills: Iterable[UserSkill]) -> str:
    """The most text the user's own skills add to a prompt: a block of their own. The budget counts it (U10c, UV124)."""
    lines = [_line(skill, skill.body.strip()) for skill in skills]
    return requested_text(lines) if lines else ""


def compose_skill_prompt_block(
    *,
    activations: tuple[SkillActivation, ...],
    skills_by_id: dict[str, Skill],
    ctx: SkillContext,
    total_char_budget: int,
) -> tuple[str, int, tuple[str, ...]]:
    """
    Build the wrapped skill guidance string.

    Returns (prompt_block, chars_used, left_out). Skills go in by score, then priority, then id. Each goes in whole or
    not at all (UD86): one that doesn't fit the budget is left out, its id is in ``left_out``, and the next is tried.
    No text is cut (UV30, UV49).
    """
    if not activations:
        return "", 0, ()

    fragments: list[tuple[float, int, str, str]] = []
    for act in activations:
        skill = skills_by_id.get(act.skill_id)
        if skill is None:
            continue
        body = skill.build_prompt_fragment(ctx, act.score).strip()
        if not body:
            continue
        line = f"[{skill.name}] {body}"
        fragments.append((act.score, skill.priority, skill.id, line))

    if not fragments:
        return "", 0, ()

    overhead = len(_WRAPPER_HEAD) + len(_WRAPPER_TAIL) + 2
    budget = max(0, int(total_char_budget) - overhead)

    ordered = sorted(fragments, key=lambda x: (-x[0], -x[1], x[2]))
    kept: list[str] = []
    left_out: list[str] = []
    used = 0
    for _score, _prio, sid, line in ordered:
        extra = len(line) + (1 if kept else 0)
        if used + extra > budget:
            left_out.append(sid)
            continue
        kept.append(line)
        used += extra

    if not kept:
        return "", 0, tuple(left_out)

    body = "\n".join(kept)
    block = f"{_WRAPPER_HEAD}{body}\n{_WRAPPER_TAIL}"
    return block, len(block), tuple(left_out)


def compose_skill_blocks(
    *,
    activations: tuple[SkillActivation, ...],
    skills_by_id: dict[str, Skill],
    ctx: SkillContext,
    total_char_budget: int,
    requested_ids: frozenset[str] = frozenset(),
    last_ids: frozenset[str] = frozenset(),
) -> tuple[str, str, int, tuple[str, ...]]:
    """
    The requested approach block for the skills the user asked for (``requested_ids``), and today's wrapper for the
    others (U18b, UD13a).

    Returns (requested_block, auto_block, chars_used, left_out). Both share the budget, and the order and the rule of
    ``compose_skill_prompt_block``: by score, then priority, then id (the user's own, as asked for), each skill whole or
    not at all. Without a requested skill, the wrapper is exactly ``compose_skill_prompt_block``'s.

    The user's own skills go in outside the budget (U10c, UD103): the window decides about them before the turn's
    prompt is built. ``last_ids`` take only the room that the other requested skills leave (UD107).
    """
    if not any(act.skill_id in requested_ids for act in activations):
        auto, used, left_out = compose_skill_prompt_block(
            activations=activations, skills_by_id=skills_by_id, ctx=ctx, total_char_budget=total_char_budget
        )
        return "", auto, used, left_out

    fragments: list[tuple[float, int, str, str]] = []
    for act in activations:
        skill = skills_by_id.get(act.skill_id)
        if skill is None:
            continue
        body = skill.build_prompt_fragment(ctx, act.score).strip()
        if body:
            fragments.append((act.score, skill.priority, skill.id, _line(skill, body)))

    def order(fragment: tuple[float, int, str, str]) -> tuple[float, int, str]:
        # The user's own share a priority and have random ids: they stay in the order they were asked for.
        score, priority, sid, _text = fragment
        return -score, -priority, "" if is_user_skill_id(sid) else sid

    # Each block's own text counts with its first skill, as ``compose_skill_prompt_block`` counts the wrapper's.
    heads = {True: len(_REQUESTED_HEAD), False: len(_WRAPPER_HEAD) + len(_WRAPPER_TAIL) + 2}
    budget = max(0, int(total_char_budget))

    ordered = sorted(fragments, key=order)
    ids = [sid for _score, _prio, sid, _text in ordered]
    asked_last = max((i for i, sid in enumerate(ids) if sid in requested_ids - last_ids), default=-1)
    # Room is given in the prompt's order, but ``last_ids`` wait for the last of the other requested skills.
    turns = sorted(range(len(ids)), key=lambda i: (max(i, asked_last), i < asked_last and ids[i] in last_ids))
    in_prompt: set[str] = set()
    counted = {True: 0, False: 0}
    used = 0
    for i in turns:
        _score, _prio, sid, line = ordered[i]
        if is_user_skill_id(sid):
            in_prompt.add(sid)
            continue
        is_requested = sid in requested_ids
        extra = len(line) + (1 if counted[is_requested] else heads[is_requested])
        if used + extra > budget:
            continue
        in_prompt.add(sid)
        counted[is_requested] += 1
        used += extra

    requested = [line for _score, _prio, sid, line in ordered if sid in in_prompt and sid in requested_ids]
    auto = [line for _score, _prio, sid, line in ordered if sid in in_prompt and sid not in requested_ids]
    left_out = [sid for sid in ids if sid not in in_prompt]
    requested_block = requested_text(requested) if requested else ""
    auto_block = f"{_WRAPPER_HEAD}{chr(10).join(auto)}\n{_WRAPPER_TAIL}" if auto else ""
    return requested_block, auto_block, len(requested_block) + len(auto_block), tuple(left_out)
