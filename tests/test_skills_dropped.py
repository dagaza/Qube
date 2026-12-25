"""A skill the user asked for is never cut, and never left out without the user being told why (U16).

UV30, UV49, UV50 and UV112 of the user-instructions plan; UD27 and UD85–UD87. No model is loaded.
"""
from __future__ import annotations

import unittest
from dataclasses import replace

from core.notification_policy import plan_delivery
from core.notification_types import NotificationSeverity, skill_dropped_event
from core.skills.activation import activate_skills, left_out_notice
from core.skills.prompt_compose import _REQUESTED_HEAD
from core.skills.registry import get_skill, iter_skills, reset_registry_for_tests
from core.skills.types import DROPPED_BUDGET, DROPPED_EXCLUSION, DROPPED_LIMIT, SkillSettings
from tests.prompt_characterisation_other_cases import (
    SKILL_CASES,
    THREE_LONGEST_SKILLS,
    SkillCase,
    activate_case,
    skill_context,
)

_SKIPS = {
    "explicit_remember": {"explicit_remember_active": True},
    "web_capability_blocked": {"web_capability_blocked": True},
    "rag_capability_blocked": {"rag_capability_blocked": True},
    "explicit_web_empty_results": {"explicit_web_empty_results": True},
}


def _block_lines(block: str) -> list[str]:
    """The skills' lines of the requested approach block, where the skills asked for go (U18b)."""
    assert block.startswith(_REQUESTED_HEAD)
    return block[len(_REQUESTED_HEAD) :].split("\n")


def _fragment(skill_id: str, ctx) -> str:
    skill = get_skill(skill_id)
    return f"[{skill.name}] {skill.build_prompt_fragment(ctx, 1.0).strip()}"


class RequestedSkillsDroppedTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_registry_for_tests()

    def test_the_budget_leaves_a_skill_out_whole(self) -> None:
        result = activate_case(SkillCase("cut", forced=("scientific_research",), char_budget=300))
        self.assertEqual(result.requested_block + result.prompt_block, "")  # it was cut mid-text before (UV30)
        self.assertEqual(result.dropped, (("scientific_research", DROPPED_BUDGET, ""),))
        self.assertEqual(result.activations, ())  # no longer listed as active (UV49)

    def test_below_the_wrapper_the_skill_is_recorded_and_not_active(self) -> None:
        result = activate_case(SkillCase("tiny", forced=("scientific_research",), char_budget=100))
        self.assertEqual(result.requested_block + result.prompt_block, "")
        self.assertEqual(result.dropped, (("scientific_research", DROPPED_BUDGET, ""),))
        self.assertEqual(result.telemetry_dict()["skills_active"], [])

    def test_a_skill_left_out_by_the_budget_lets_a_shorter_one_in(self) -> None:
        result = activate_case(SkillCase("budget", forced=THREE_LONGEST_SKILLS, char_budget=800))
        kept = {a.skill_id for a in result.activations}
        dropped = {sid for sid, reason, _ in result.dropped if reason == DROPPED_BUDGET}
        self.assertTrue(dropped)
        self.assertEqual(kept | dropped, set(THREE_LONGEST_SKILLS))
        self.assertEqual(len(_block_lines(result.requested_block)), len(kept))

    def test_four_requested_skills_record_the_fourth_under_the_limit(self) -> None:
        result = activate_case(SkillCase("four", forced=(*THREE_LONGEST_SKILLS, "scientific_research")))
        self.assertEqual(result.dropped, (("scientific_research", DROPPED_LIMIT, ""),))
        self.assertEqual({a.skill_id for a in result.activations}, set(THREE_LONGEST_SKILLS))

    def test_two_skills_of_one_group_record_the_loser_and_the_winner(self) -> None:
        result = activate_case(SkillCase("pair", forced=("creative_writing", "software_engineering")))
        self.assertEqual(result.dropped, (("creative_writing", DROPPED_EXCLUSION, "software_engineering"),))
        self.assertEqual([a.skill_id for a in result.activations], ["software_engineering"])

    def test_a_turn_that_skips_skills_records_every_requested_one(self) -> None:
        for reason, fields in _SKIPS.items():
            with self.subTest(reason=reason):
                ctx = replace(skill_context(SkillCase("skip")), **fields)
                result = activate_skills(
                    ctx, settings=SkillSettings(), forced_skill_ids=("socratic_tutor", "decision_analysis")
                )
                self.assertEqual(result.skipped_reason, reason)
                self.assertEqual(
                    result.dropped, (("socratic_tutor", reason, ""), ("decision_analysis", reason, ""))
                )

    def test_auto_detected_skills_are_never_recorded(self) -> None:
        query = "Write an essay outline and proofread the draft, citing research evidence."
        for budget in (100, 300, 1200):
            with self.subTest(budget=budget):
                result = activate_case(SkillCase("auto", query, auto=True, char_budget=budget))
                self.assertEqual(result.dropped, ())

    def test_the_telemetry_lists_dropped_skills(self) -> None:
        pair = activate_case(SkillCase("pair", forced=("creative_writing", "software_engineering")))
        self.assertEqual(
            pair.telemetry_dict()["skills_dropped"],
            [{"id": "creative_writing", "reason": "exclusion", "with": "software_engineering"}],
        )
        self.assertEqual(activate_case(SkillCase("one", forced=("socratic_tutor",))).telemetry_dict()["skills_dropped"], [])

    def test_every_requested_skill_missing_from_the_block_is_recorded(self) -> None:
        """U16's acceptance, over U14b's skill cases."""
        for case in SKILL_CASES:
            with self.subTest(case=case.name):
                result = activate_case(case)
                in_block = {a.skill_id for a in result.activations}
                recorded = {sid for sid, _reason, _other in result.dropped}
                self.assertEqual(set(case.forced) - in_block, recorded)

    def test_no_skill_text_is_ever_cut(self) -> None:
        """Every line of the block is a skill's whole text, for each built-in and three together, at every budget."""
        sets = [(skill.id,) for skill in iter_skills()] + [THREE_LONGEST_SKILLS, ("scientific_research", "socratic_tutor")]
        for forced in sets:
            ctx = skill_context(SkillCase("any", forced=forced))
            whole = {_fragment(sid, ctx) for sid in forced}
            for budget in range(0, 8001, 50):
                result = activate_case(SkillCase("any", forced=forced, char_budget=budget))
                self.assertEqual(result.prompt_block, "")
                if not result.requested_block:
                    self.assertEqual({sid for sid, _r, _o in result.dropped}, set(forced))
                    continue
                for line in _block_lines(result.requested_block):
                    self.assertIn(line, whole, (forced, budget))
                self.assertLessEqual(len(result.requested_block), budget)


class LeftOutNoticeTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_registry_for_tests()

    def test_the_users_skills_are_named_with_their_reason(self) -> None:
        result = activate_case(SkillCase("pair", forced=("creative_writing", "software_engineering")))
        notice = left_out_notice(
            result, requested=("creative_writing", "software_engineering"), max_active_skills=3
        )
        self.assertEqual(
            notice,
            {
                "kind": "skill_dropped",
                "skills": [{"name": "Creative writing", "reason": "exclusion", "with": "Software engineering"}],
                "limit": 3,
            },
        )

    def test_a_skill_qube_forces_is_not_announced(self) -> None:
        result = activate_case(SkillCase("cut", forced=("scientific_research",), char_budget=300))
        self.assertIsNone(left_out_notice(result, requested=(), max_active_skills=3))
        self.assertIsNotNone(left_out_notice(result, requested=("scientific_research",), max_active_skills=3))

    def test_nothing_left_out_gives_no_notice(self) -> None:
        result = activate_case(SkillCase("one", forced=("socratic_tutor",)))
        self.assertIsNone(left_out_notice(result, requested=("socratic_tutor",), max_active_skills=3))


class SkillDroppedEventTests(unittest.TestCase):
    def test_a_line_for_each_reason(self) -> None:
        event = skill_dropped_event(
            session_id="s",
            skills=[
                {"name": "Meeting processor", "reason": "budget", "with": ""},
                {"name": "Scientific research", "reason": "limit", "with": ""},
                {"name": "Creative writing", "reason": "exclusion", "with": "Software engineering"},
            ],
        )
        self.assertEqual(event.title, "Skills left out")
        self.assertEqual(
            event.body.split("\n"),
            [
                "“Meeting processor” was left out: it doesn't fit in the space set aside for skills.",
                "“Scientific research” was left out: at most three skills apply to one message.",
                "“Creative writing” was left out: it can't be used together with “Software engineering”.",
            ],
        )

    def test_the_limit_follows_the_setting(self) -> None:
        one = skill_dropped_event(session_id="s", skills=[{"name": "A", "reason": "limit"}], limit=1)
        self.assertEqual(one.title, "Skill left out")
        self.assertEqual(one.body, "“A” was left out: at most one skill applies to one message.")
        twelve = skill_dropped_event(session_id="s", skills=[{"name": "A", "reason": "limit"}], limit=12)
        self.assertIn("at most 12 skills apply", twelve.body)

    def test_a_skipped_turn_says_why_once(self) -> None:
        reasons = {
            "explicit_remember": "Qube is saving something you asked it to remember",
            "web_capability_blocked": "web search is off",
            "rag_capability_blocked": "library search is off",
            "explicit_web_empty_results": "the web search found nothing",
        }
        for reason, because in reasons.items():
            with self.subTest(reason=reason):
                one = skill_dropped_event(session_id="s", skills=[{"name": "Socratic tutor", "reason": reason}])
                self.assertEqual(one.body, f"“Socratic tutor” wasn't used for this reply, because {because}.")
                two = skill_dropped_event(
                    session_id="s",
                    skills=[{"name": "A", "reason": reason}, {"name": "B", "reason": reason}],
                )
                self.assertEqual(two.body, f"Skills weren't used for this reply, because {because}.")

    def test_it_shows_while_qube_has_focus(self) -> None:
        event = skill_dropped_event(session_id="s", skills=[{"name": "A", "reason": "budget"}])
        self.assertEqual(event.severity, NotificationSeverity.WARNING)
        self.assertEqual(event.category, "turn")
        self.assertTrue(plan_delivery(event, window_visible=True, window_focused=True).show_in_app)


if __name__ == "__main__":
    unittest.main()


class AnnouncedTests(unittest.TestCase):
    """The worker sends the notice, and main shows it."""

    def setUp(self) -> None:
        reset_registry_for_tests()

    def test_the_worker_sends_one_notice_for_the_users_skills(self) -> None:
        from types import SimpleNamespace

        from workers.llm_worker import _announce_skills_left_out

        sent: list = []
        worker = SimpleNamespace(
            _turn_enforced_skills=("creative_writing", "software_engineering"),
            session_id="s1",
            turn_notice=SimpleNamespace(emit=lambda sid, payload: sent.append((sid, payload))),
        )
        result = activate_case(SkillCase("pair", forced=("creative_writing", "software_engineering")))
        _announce_skills_left_out(worker, result, SkillSettings())
        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0][0], "s1")
        self.assertEqual(sent[0][1]["kind"], "skill_dropped")
        sent.clear()
        _announce_skills_left_out(worker, activate_case(SkillCase("one", forced=("socratic_tutor",))), SkillSettings())
        self.assertEqual(sent, [])

    def test_main_shows_the_notice(self) -> None:
        from types import SimpleNamespace

        from main import Qube

        shown: list = []
        app = SimpleNamespace(window=SimpleNamespace(emit_notification=shown.append))
        payload = {"kind": "skill_dropped", "skills": [{"name": "A", "reason": "limit", "with": ""}], "limit": 2}
        Qube._on_llm_turn_notice(app, "s1", payload)
        self.assertEqual(len(shown), 1)
        self.assertEqual(shown[0].body, "“A” was left out: at most two skills apply to one message.")
        self.assertEqual(shown[0].dedupe_key, "skill_dropped:s1")
