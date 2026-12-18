"""Reply-shape policy: intent-aware formatting and instruction conflict resolution."""
from __future__ import annotations

import unittest

from core.discourse_intent import FollowUpClassification, FollowUpKind
from core.prompt_tiers import Dimension, PromptTier
from core.reply_shape_policy import (
    detect_enumeration_intent,
    resolve_reply_shape_policy,
)


class TestEnumerationIntent(unittest.TestCase):
    def test_list_query_detected(self) -> None:
        self.assertTrue(detect_enumeration_intent("List the major ethnic groups in Nepal"))

    def test_factual_lookup_not_enumeration(self) -> None:
        self.assertFalse(detect_enumeration_intent("What is the capital of France?"))


class TestReplyShapePolicy(unittest.TestCase):
    def test_brief_lookup_stays_brief(self) -> None:
        policy = resolve_reply_shape_policy(
            execution_route="NONE",
            user_query="What is the capital of France?",
        )
        self.assertEqual(policy.chat_format_mode, "brief")
        self.assertEqual(policy.format_intent, "brief")

    def test_enumeration_upgrades_brief_conflict(self) -> None:
        # A lookup pattern ("What is…") makes the base mode brief; the enumeration wins.
        # Since S64 (D151) a NONE turn without a lookup pattern starts "mixed" and has
        # no brief conflict: tests/test_s64_reply_length.py covers that case.
        policy = resolve_reply_shape_policy(
            execution_route="NONE",
            user_query="What is the population of each of the major ethnic groups in Nepal?",
        )
        self.assertEqual(policy.chat_format_mode, "structured")
        self.assertEqual(policy.format_intent, "enumeration")
        self.assertTrue(policy.require_list_format)
        self.assertIn("brief_vs_enumeration", policy.instruction_conflicts)

    def test_enumeration_without_lookup_is_structured(self) -> None:
        policy = resolve_reply_shape_policy(
            execution_route="NONE",
            user_query="What are the major ethnic groups in Nepal?",
        )
        self.assertEqual(policy.chat_format_mode, "structured")
        self.assertEqual(policy.format_intent, "enumeration")
        self.assertTrue(policy.require_list_format)
        self.assertEqual(policy.instruction_conflicts, ())
        self.assertIn("upgraded_mixed_to_structured_for_enumeration", policy.resolution_notes)

    def test_compare_follow_up_structured(self) -> None:
        fu = FollowUpClassification(FollowUpKind.COMPARE, 0.7, ("compare",))
        policy = resolve_reply_shape_policy(
            execution_route="NONE",
            user_query="Compare Hinduism and Buddhism in Nepal",
            follow_up=fu,
        )
        self.assertEqual(policy.format_intent, "structured")

    def test_expand_follow_up_after_a_lookup_is_structured(self) -> None:
        """UV51 (U8d): a "brief" start would tell gpt-oss to answer in one concise reply."""
        fu = FollowUpClassification(FollowUpKind.EXPAND, 0.7, ("expand",))
        for route in ("NONE", "LLM", ""):
            policy = resolve_reply_shape_policy(execution_route=route, user_query="What is humus in more detail?", follow_up=fu)
            self.assertEqual((policy.chat_format_mode, policy.format_intent), ("structured", "structured"), route)
            self.assertEqual(policy.instruction_conflicts, ("brief_vs_expand",))
            self.assertEqual(policy.resolution_notes, ("upgraded_brief_to_structured_for_expand",))
        without = resolve_reply_shape_policy(execution_route="NONE", user_query="What is humus in more detail?")
        self.assertEqual(without.chat_format_mode, "brief")

    def test_expand_follow_up_keeps_the_other_modes(self) -> None:
        """UD56: only "brief" upgrades; unlike a compare follow-up, "mixed" stays."""
        fu = FollowUpClassification(FollowUpKind.EXPAND, 0.7, ("expand",))
        for route, query, mode in (("NONE", "Say more.", "mixed"), ("RAG", "What is humus in more detail?", "structured"), ("WEB", "Say more.", "structured")):
            policy = resolve_reply_shape_policy(execution_route=route, user_query=query, follow_up=fu)
            self.assertEqual((policy.chat_format_mode, policy.format_intent), (mode, "structured"), route)
            self.assertEqual((policy.instruction_conflicts, policy.resolution_notes), ((), ()), route)
        inactive = FollowUpClassification(FollowUpKind.EXPAND, 0.1, ("expand",))
        self.assertFalse(inactive.active)
        policy = resolve_reply_shape_policy(execution_route="NONE", user_query="What is humus in more detail?", follow_up=inactive)
        self.assertEqual(policy.chat_format_mode, "brief")
        for kind in set(FollowUpKind) - {FollowUpKind.EXPAND}:
            other = FollowUpClassification(kind, 0.7, (kind.value,))
            policy = resolve_reply_shape_policy(execution_route="NONE", user_query="What is humus?", follow_up=other)
            self.assertNotIn("brief_vs_expand", policy.instruction_conflicts, kind)
            self.assertNotIn("upgraded_brief_to_structured_for_expand", policy.resolution_notes, kind)
            if kind in (FollowUpKind.ANAPHORIC, FollowUpKind.ELLIPSIS, FollowUpKind.TIPS_FOR_THIS):
                self.assertEqual((policy.chat_format_mode, policy.resolution_notes), ("mixed", ("relaxed_brief_to_mixed_for_follow_up",)), kind)

    def test_structured_intent_includes_markdown_heading_guidance(self) -> None:
        policy = resolve_reply_shape_policy(
            execution_route="NONE",
            user_query="Explain how photosynthesis works.",
        )
        self.assertEqual(policy.format_intent, "structured")
        hint = policy.system_reply_hint.lower()
        self.assertIn("substantial multi-section", hint)
        self.assertIn("##", policy.system_reply_hint)
        self.assertIn("bold-only", hint)
        self.assertIn("skip headings", hint)

    def test_brief_lookup_omits_structured_heading_guidance(self) -> None:
        policy = resolve_reply_shape_policy(
            execution_route="NONE",
            user_query="What is the capital of France?",
        )
        self.assertEqual(policy.format_intent, "brief")
        self.assertNotIn("substantial multi-section", policy.system_reply_hint.lower())
        self.assertNotIn("bold-only", policy.system_reply_hint.lower())
        self.assertNotIn("##", policy.system_reply_hint)

    def test_anaphoric_follow_up_mixed_or_follow_up(self) -> None:
        fu = FollowUpClassification(FollowUpKind.ANAPHORIC, 0.7, ("anaphoric",))
        policy = resolve_reply_shape_policy(
            execution_route="NONE",
            user_query="And its religious minorities?",
            follow_up=fu,
        )
        self.assertIn(policy.format_intent, ("follow_up", "mixed", "brief"))
        self.assertIn("follow-up", policy.system_reply_hint.lower())

    def test_prior_turn_unreliable_adds_uncertainty_hint(self) -> None:
        policy = resolve_reply_shape_policy(
            execution_route="NONE",
            user_query="What is the capital of France?",
            prior_turn_unreliable=True,
        )
        self.assertIn("confident", policy.system_reply_hint.lower())


class TestHintParts(unittest.TestCase):
    """The hint's tags (user instructions plan, U15b): a request is never dropped, a guess may be."""

    REQUEST = (PromptTier.REQUEST, None)
    SOFT_FORMAT = (PromptTier.SOFT, Dimension.FORMAT)
    SOFT_LENGTH = (PromptTier.SOFT, Dimension.LENGTH)
    HARD = (PromptTier.HARD, None)

    def _check(self, query, name, tag, source, *, route="NONE", kind=None) -> None:
        follow_up = FollowUpClassification(kind, 0.9) if kind is not None else None
        for unreliable in (False, True):
            with self.subTest(query=query, route=route, kind=kind, unreliable=unreliable):
                policy = resolve_reply_shape_policy(
                    execution_route=route, user_query=query, follow_up=follow_up, prior_turn_unreliable=unreliable
                )
                expected = [(f"reply_shape.{name}", *tag)] if name else []
                if unreliable:
                    expected.append(("reply_shape.uncertainty", *self.HARD))
                self.assertEqual([(p.name, p.tier, p.dimension) for p in policy.hint_parts], expected)
                self.assertEqual(policy.format_source, source)
                joined = "".join(p.text for p in policy.hint_parts)
                self.assertEqual(joined, f" {policy.system_reply_hint}" if policy.system_reply_hint else "")

    def test_requests_in_the_message(self) -> None:
        self._check("Compare clay and loam", "structured_request", self.REQUEST, "query_explicit")
        self._check("Compare clay and loam", "structured_request", self.REQUEST, "query_explicit", route="WEB")
        self._check("Explain the difference between clay and loam", "structured_request", self.REQUEST, "query_explicit")

    def test_enumerations_are_requests_whatever_set_the_mode(self) -> None:
        self._check("List common garden pests", "enumeration", self.REQUEST, "query_explicit")
        self._check("What are the main types of soil?", "enumeration", self.REQUEST, "query_explicit")
        self._check("Explain the types of soil", "enumeration", self.REQUEST, "query_explicit")
        self._check("What are the main types of soil?", "enumeration", self.REQUEST, "query_explicit", route="RAG")

    def test_compare_and_expand_follow_ups_are_requests(self) -> None:
        for kind in (FollowUpKind.COMPARE, FollowUpKind.EXPAND):
            self._check("Say more", "structured_request", self.REQUEST, "query_explicit", kind=kind)
            self._check("Explain that", "structured_request", self.REQUEST, "query_explicit", kind=kind)

    def test_guesses_are_soft(self) -> None:
        self._check("Explain photosynthesis", "structured_default", self.SOFT_FORMAT, "query_topic")
        self._check("What is the capital of France?", "structured_default", self.SOFT_FORMAT, "route", route="WEB")
        self._check("What is the capital of France?", "brief", self.SOFT_LENGTH, "lookup")

    def test_other_follow_ups_are_hard(self) -> None:
        for kind in (FollowUpKind.ANAPHORIC, FollowUpKind.ELLIPSIS, FollowUpKind.TIPS_FOR_THIS):
            self._check("And in winter?", "follow_up", self.HARD, "default", kind=kind)

    def test_no_hint_without_a_signal(self) -> None:
        self._check("Thoughts on the meeting yesterday", None, None, "default")


if __name__ == "__main__":
    unittest.main()
