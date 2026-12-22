"""Skill activation engine — scoring, ranking, and prompt composition."""

from __future__ import annotations

import logging
from typing import Iterable

from core.skills.prompt_compose import compose_skill_blocks
from core.skills.registry import get_skill, iter_skills
from core.skills.types import (
    DROPPED_BUDGET,
    DROPPED_EXCLUSION,
    DROPPED_LIMIT,
    DROPPED_MISSING,
    DROPPED_WINDOW,
    Skill,
    SkillActivation,
    SkillActivationResult,
    SkillContext,
    SkillSettings,
)
from core.skills.user_skill import UserSkill, is_user_skill_id

logger = logging.getLogger("Qube.Skills")

_JACCARD_DUP_THRESHOLD = 0.7
_FORCED_SIGNAL = "forced:composer"


def _should_skip(ctx: SkillContext, settings: SkillSettings) -> str | None:
    if ctx.explicit_remember_active:
        return "explicit_remember"
    if ctx.web_capability_blocked:
        return "web_capability_blocked"
    if ctx.rag_capability_blocked:
        return "rag_capability_blocked"
    if ctx.explicit_web_empty_results:
        return "explicit_web_empty_results"
    return None


def _trigger_word_set(skill: Skill) -> set[str]:
    triggers = getattr(skill, "activation_triggers", ()) or ()
    return {t.lower() for t in triggers if t}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def _is_forced(act: SkillActivation) -> bool:
    return _FORCED_SIGNAL in act.signals


def _apply_mutual_exclusion(
    ranked: list[tuple[Skill, SkillActivation]],
) -> list[tuple[Skill, SkillActivation]]:
    seen_groups: dict[str, tuple[Skill, SkillActivation]] = {}
    out: list[tuple[Skill, SkillActivation]] = []
    for skill, act in ranked:
        group = skill.mutual_exclusion_group
        if not group:
            out.append((skill, act))
            continue
        prev = seen_groups.get(group)
        if prev is None:
            seen_groups[group] = (skill, act)
            out.append((skill, act))
            continue
        prev_forced = _is_forced(prev[1])
        act_forced = _is_forced(act)
        if act_forced and not prev_forced:
            out = [(s, a) for s, a in out if s.mutual_exclusion_group != group]
            seen_groups[group] = (skill, act)
            out.append((skill, act))
        elif prev_forced and not act_forced:
            continue
        elif act.score > prev[1].score or (
            act.score == prev[1].score and skill.priority > prev[0].priority
        ):
            out = [(s, a) for s, a in out if s.mutual_exclusion_group != group]
            seen_groups[group] = (skill, act)
            out.append((skill, act))
    return out


def _apply_near_duplicate_suppression(
    ranked: list[tuple[Skill, SkillActivation]],
) -> list[tuple[Skill, SkillActivation]]:
    kept: list[tuple[Skill, SkillActivation]] = []
    kept_sets: list[tuple[set[str], int]] = []
    for skill, act in ranked:
        if _is_forced(act):
            kept.append((skill, act))
            kept_sets.append((_trigger_word_set(skill), skill.priority))
            continue
        words = _trigger_word_set(skill)
        drop = False
        for other_words, other_prio in kept_sets:
            if _jaccard(words, other_words) > _JACCARD_DUP_THRESHOLD:
                if skill.priority <= other_prio:
                    drop = True
                    break
        if drop:
            continue
        kept.append((skill, act))
        kept_sets.append((words, skill.priority))
    return kept


def _score_skill(
    skill: Skill,
    ctx: SkillContext,
    settings: SkillSettings,
) -> SkillActivation | None:
    base_score, signals = skill.score_signals(ctx)
    sig_list = list(signals)
    final = min(1.0, base_score)
    if final < settings.min_activation_score:
        return None
    return SkillActivation(skill_id=skill.id, score=final, signals=tuple(sig_list))


def _resolve_forced_pairs(
    forced_skill_ids: tuple[str, ...],
    skill_by_id: dict[str, Skill],
    *,
    announce: bool = True,
) -> list[tuple[Skill, SkillActivation]]:
    pairs: list[tuple[Skill, SkillActivation]] = []
    for sid in forced_skill_ids:
        skill = skill_by_id.get(sid) or get_skill(sid)
        if skill is None:
            if announce:
                logger.warning("[Skills] Unknown enforced skill id=%s (ignored)", sid)
            continue
        pairs.append(
            (
                skill,
                SkillActivation(
                    skill_id=skill.id,
                    score=1.0,
                    signals=(_FORCED_SIGNAL,),
                ),
            )
        )
    return pairs


def _within_limit(
    pairs: list[tuple[Skill, SkillActivation]], max_active: int, added_ids: Iterable[str]
) -> list[tuple[Skill, SkillActivation]]:
    """At most ``max_active`` skills, in order; the ones Qube adds itself, which follow the ones asked for, come beside
    them (UV127, UD107)."""
    return [pair for i, pair in enumerate(pairs) if i < max(1, max_active) or pair[0].id in added_ids]


def own_skills_that_come(
    own_skills: Iterable[UserSkill], *, forced_skill_ids: tuple[str, ...], added_skill_ids: tuple[str, ...], max_active: int
) -> tuple[UserSkill, ...]:
    """The user's own skills that ``activate_skills`` keeps after the exclusions and the limit, in the order asked for:
    the ones the budget has to make room for (U10c)."""
    own = {skill.id: skill for skill in own_skills}
    pairs = _apply_mutual_exclusion(_resolve_forced_pairs(forced_skill_ids, own, announce=False))
    kept = _within_limit(pairs, max_active, added_skill_ids)
    return tuple(own[skill.id] for skill, _act in kept if skill.id in own)


def _is_deleted(skill_id: str, skill_by_id: dict[str, Skill]) -> bool:
    return is_user_skill_id(skill_id) and skill_id not in skill_by_id and get_skill(skill_id) is None


def activate_skills(
    ctx: SkillContext,
    *,
    settings: SkillSettings | None = None,
    skills: Iterable[Skill] | None = None,
    forced_skill_ids: tuple[str, ...] = (),
    added_skill_ids: tuple[str, ...] = (),
    own_skills: Iterable[UserSkill] = (),
    window_left_out: Iterable[str] = (),
) -> SkillActivationResult:
    """Score, rank, and compose skill prompt injection for one turn.

    ``added_skill_ids``: the forced skills Qube brings itself, which don't count toward the limit (UD107).
    ``own_skills``: the user's own as the turn read them, so an edit meanwhile changes nothing; ``window_left_out``: the
    ids of those its window can't hold (U10c).
    """
    if settings is None:
        from core.app_settings import get_skill_settings

        settings = get_skill_settings()

    forced_unique = tuple(dict.fromkeys(forced_skill_ids))
    skip = _should_skip(ctx, settings)
    if skip:
        return SkillActivationResult(
            activations=(),
            prompt_block="",
            token_budget_applied=0,
            skipped_reason=skip,
            forced_skill_ids=forced_unique,
            dropped=tuple(
                (sid, DROPPED_MISSING if _is_deleted(sid, {}) else skip, "") for sid in forced_unique
            ),  # UV112, UD85
        )

    if not settings.enabled and not forced_unique:
        return SkillActivationResult(
            activations=(),
            prompt_block="",
            token_budget_applied=0,
            skipped_reason="disabled",
            forced_skill_ids=forced_unique,
        )

    skill_list = list(skills) if skills is not None else list(iter_skills())
    skill_by_id = {s.id: s for s in (*skill_list, *own_skills)}
    forced_pairs = _resolve_forced_pairs(forced_unique, skill_by_id)
    forced_ids = {s.id for s, _a in forced_pairs}

    auto_candidates: list[tuple[Skill, SkillActivation]] = []
    for skill in skill_list if settings.enabled else ():  # auto-detection off: only the skills asked for (UD96)
        if skill.id in forced_ids or is_user_skill_id(skill.id):  # the user's own come only when asked for (UD15)
            continue
        act = _score_skill(skill, ctx, settings)
        if act is not None:
            auto_candidates.append((skill, act))

    auto_candidates.sort(
        key=lambda pair: (-pair[1].score, -pair[0].priority, pair[0].id)
    )
    slots = max(0, settings.max_active_skills - len(forced_pairs))
    merged = list(forced_pairs) + auto_candidates[:slots]
    excluded = _apply_mutual_exclusion(merged)
    merged = _apply_near_duplicate_suppression(excluded)  # never drops a requested skill
    merged = _within_limit(merged, settings.max_active_skills, added_skill_ids)
    # Beyond the limit, Qube's own addition takes only the room the others leave (UD107); within it, as ever.
    beyond_limit = frozenset(added_skill_ids) if len(merged) > max(1, settings.max_active_skills) else frozenset()

    # Which requested skills the limits removed, and why (UD27). Which skill wins doesn't change.
    after_exclusion = {s.id for s, _a in excluded}
    kept = {s.id for s, _a in merged}
    dropped: list[tuple[str, str, str]] = [
        (sid, DROPPED_MISSING, "") for sid in forced_unique if _is_deleted(sid, skill_by_id)
    ]
    for skill, _act in forced_pairs:
        if skill.id not in after_exclusion:
            winner = next(
                (s.id for s, _a in excluded if s.mutual_exclusion_group == skill.mutual_exclusion_group),
                "",
            )
            dropped.append((skill.id, DROPPED_EXCLUSION, winner))
        elif skill.id not in kept:
            dropped.append((skill.id, DROPPED_LIMIT, ""))
        elif skill.id in window_left_out:
            dropped.append((skill.id, DROPPED_WINDOW, ""))
    merged = [pair for pair in merged if pair[0].id not in window_left_out]

    activations = tuple(act for _skill, act in merged)
    skills_by_id = {s.id: s for s, _a in merged}

    requested_block, prompt_block, chars_used, left_out = compose_skill_blocks(
        activations=activations,
        skills_by_id=skills_by_id,
        ctx=ctx,
        total_char_budget=settings.total_prompt_char_budget,
        requested_ids=frozenset(forced_ids),
        last_ids=beyond_limit,
    )
    if left_out:
        # A skill the budget leaves out is no longer active (UV49); a requested one is recorded.
        dropped.extend(
            (skill.id, DROPPED_BUDGET, "") for skill, _act in forced_pairs if skill.id in left_out
        )
        activations = tuple(a for a in activations if a.skill_id not in left_out)
    auto_ids = tuple(
        a.skill_id for a in activations if a.skill_id not in forced_ids
    )

    if activations or dropped:
        logger.info(
            "[Skills] active=%s forced=%s chars=%s dropped=%s",
            [a.skill_id for a in activations],
            list(forced_ids),
            chars_used,
            dropped,
        )

    return SkillActivationResult(
        activations=activations,
        prompt_block=prompt_block,
        token_budget_applied=chars_used,
        skipped_reason=None,
        forced_skill_ids=forced_unique,
        auto_skill_ids=auto_ids,
        dropped=tuple(dropped),
        requested_block=requested_block,
    )


def left_out_notice(
    result: SkillActivationResult,
    *,
    requested: tuple[str, ...],
    max_active_skills: int,
) -> dict | None:
    """The ``turn_notice`` payload for the user's own ``@`` skills that left the turn, else None (U16; UD27, UD87).

    ``requested`` are the skills the user attached; a skill Qube forces and auto-detected skills are recorded in the
    result, not announced.
    """
    mine = {sid.lower() for sid in requested}

    def name(sid: str) -> str:
        skill = get_skill(sid)
        return skill.name if skill is not None else sid

    skills = [
        {"name": name(sid), "reason": reason, "with": name(other) if other else ""}
        for sid, reason, other in result.dropped
        if sid.lower() in mine
    ]
    if not skills:
        return None
    return {"kind": "skill_dropped", "skills": skills, "limit": int(max_active_skills)}
