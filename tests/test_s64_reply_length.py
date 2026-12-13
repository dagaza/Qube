"""S64 (D151): a chat turn with no retrieval that matches no pattern gets no length hint.

Before S64 such a turn was "brief", and the system prompt asked for "one short
paragraph or a few sentences" even when the request was for a document or a
plan. Lookups keep "brief"; enumerations, follow-ups and retrieval routes keep
their format. All requests here are synthetic.
"""
from __future__ import annotations

import unittest

from core.chat_format_mode import resolve_chat_format_mode
from core.discourse_intent import FollowUpClassification, FollowUpKind
from core.harmony_reply_guidance import (
    HARMONY_BRIEF_REPLY_GUIDANCE,
    HARMONY_ENUMERATION_REPLY_GUIDANCE,
    HARMONY_FINAL_REPLY_GUIDANCE,
    HARMONY_MIXED_REPLY_GUIDANCE,
    harmony_reply_guidance_for_policy,
)
from core.prompt_blocks import build_prompt_blocks, compose_system_prompt
from core.reply_shape_policy import resolve_reply_shape_policy
from core.turn_context import resolve_turn_context

BRIEF_TEXT = "one short paragraph"

# Requests for a document, a plan or a schedule whose verb is not in the
# structured patterns (before S64 every one of them was "brief").
DOCUMENT_REQUESTS = (
    "Create a job description for a data engineer at a logistics company.",
    "Draft a cover letter for a marketing role.",
    "Generate a weekly meal plan for a vegetarian.",
    "Make a lesson plan on photosynthesis for 8th graders.",
    "Give me a business plan for a small bakery.",
    "Put together a project proposal for a mobile app.",
    "Prepare an onboarding checklist for new engineers.",
    "Outline a 12-week marathon training schedule.",
    "Compose an email to my landlord about a broken heater.",
    "Help me with a resignation letter.",
    "I need a privacy policy for my website.",
    "Can you create a study guide for the French Revolution?",
    "Design a 3-day itinerary for Lisbon.",
)

OPEN_REQUESTS = (
    "Tell me about the French Revolution.",
    "Thoughts on remote work for small teams?",
    "Hi there",
)

LOOKUPS = (
    "What is the capital of Australia?",
    "Who is the author of Pride and Prejudice?",
    "When was the Eiffel Tower completed?",
    "Where is Machu Picchu?",
    "Convert 100 Fahrenheit to Celsius.",
    "Define photosynthesis.",
    "What year did the Berlin Wall fall?",
    "What is a job description?",
)

ENUMERATIONS = (
    "List the planets in order from the sun.",
    "What are the main types of renewable energy?",
    "Name the major rivers of Europe.",
    "Which countries are members of the Nordic Council?",
)

RETRIEVAL_ROUTES = ("RAG", "HYBRID", "MEMORY", "WEB", "INTERNET")


class TestS64FormatMode(unittest.TestCase):
    def test_document_requests_are_mixed_on_none(self) -> None:
        for q in DOCUMENT_REQUESTS:
            with self.subTest(q=q):
                self.assertEqual(resolve_chat_format_mode(execution_route="NONE", user_query=q), "mixed")

    def test_open_requests_are_mixed_on_none(self) -> None:
        for q in OPEN_REQUESTS:
            with self.subTest(q=q):
                self.assertEqual(resolve_chat_format_mode(execution_route="NONE", user_query=q), "mixed")

    def test_lookups_stay_brief(self) -> None:
        for q in LOOKUPS:
            with self.subTest(q=q):
                self.assertEqual(resolve_chat_format_mode(execution_route="NONE", user_query=q), "brief")

    def test_structured_verbs_unchanged(self) -> None:
        for q in ("Write a job description for a nurse manager.", "Explain how vaccines work."):
            with self.subTest(q=q):
                self.assertEqual(resolve_chat_format_mode(execution_route="NONE", user_query=q), "structured")

    def test_retrieval_routes_unchanged(self) -> None:
        for route in RETRIEVAL_ROUTES:
            for q in DOCUMENT_REQUESTS[:3] + LOOKUPS[:2]:
                with self.subTest(route=route, q=q):
                    self.assertEqual(resolve_chat_format_mode(execution_route=route, user_query=q), "structured")


class TestS64ReplyShapePolicy(unittest.TestCase):
    def test_document_requests_get_no_length_hint(self) -> None:
        for q in DOCUMENT_REQUESTS + OPEN_REQUESTS:
            with self.subTest(q=q):
                policy = resolve_reply_shape_policy(execution_route="NONE", user_query=q)
                self.assertEqual(policy.chat_format_mode, "mixed")
                self.assertEqual(policy.format_intent, "mixed")
                self.assertNotIn(BRIEF_TEXT, policy.system_reply_hint)
                self.assertEqual(policy.system_reply_hint, "")

    def test_lookups_keep_the_brief_hint(self) -> None:
        for q in LOOKUPS:
            with self.subTest(q=q):
                policy = resolve_reply_shape_policy(execution_route="NONE", user_query=q)
                self.assertEqual(policy.format_intent, "brief")
                self.assertIn(BRIEF_TEXT, policy.system_reply_hint)

    def test_enumerations_stay_structured(self) -> None:
        for q in ENUMERATIONS:
            with self.subTest(q=q):
                policy = resolve_reply_shape_policy(execution_route="NONE", user_query=q)
                self.assertEqual(policy.chat_format_mode, "structured")
                self.assertEqual(policy.format_intent, "enumeration")
                self.assertTrue(policy.allow_structured_output)
                self.assertNotIn(BRIEF_TEXT, policy.system_reply_hint)

    def test_compare_follow_up_stays_structured(self) -> None:
        fu = FollowUpClassification(FollowUpKind.COMPARE, 0.7, ("compare",))
        policy = resolve_reply_shape_policy(
            execution_route="NONE", user_query="And how does it differ from the other one?", follow_up=fu
        )
        self.assertEqual(policy.chat_format_mode, "structured")
        self.assertEqual(policy.format_intent, "structured")
        self.assertIn("upgraded_mixed_to_structured_for_compare", policy.resolution_notes)

    def test_anaphoric_follow_up_keeps_its_hint(self) -> None:
        fu = FollowUpClassification(FollowUpKind.ANAPHORIC, 0.7, ("anaphoric",))
        policy = resolve_reply_shape_policy(execution_route="NONE", user_query="And its population?", follow_up=fu)
        self.assertEqual(policy.chat_format_mode, "mixed")
        self.assertEqual(policy.format_intent, "follow_up")
        self.assertIn("follow-up", policy.system_reply_hint.lower())

    def test_uncertainty_hint_still_added(self) -> None:
        policy = resolve_reply_shape_policy(
            execution_route="NONE", user_query=DOCUMENT_REQUESTS[0], prior_turn_unreliable=True
        )
        self.assertIn("confident", policy.system_reply_hint.lower())
        self.assertNotIn(BRIEF_TEXT, policy.system_reply_hint)

    def test_generation_risk_unchanged_for_mixed(self) -> None:
        # Only "structured" counts toward the turn's risk, so "mixed" scores as "brief" did.
        ctx = resolve_turn_context(execution_route="NONE", user_query=DOCUMENT_REQUESTS[0])
        self.assertEqual(ctx.generation_risk.risk_tier, "low")
        self.assertNotIn("structured_reply_mode", ctx.generation_risk.signals)


class TestS64Harmony(unittest.TestCase):
    def test_document_request_gets_mixed_guidance(self) -> None:
        policy = resolve_reply_shape_policy(execution_route="NONE", user_query=DOCUMENT_REQUESTS[0])
        self.assertEqual(harmony_reply_guidance_for_policy(policy), HARMONY_MIXED_REPLY_GUIDANCE)

    def test_lookup_keeps_brief_guidance(self) -> None:
        policy = resolve_reply_shape_policy(execution_route="NONE", user_query=LOOKUPS[0])
        self.assertEqual(harmony_reply_guidance_for_policy(policy), HARMONY_BRIEF_REPLY_GUIDANCE)

    def test_enumeration_and_structured_unchanged(self) -> None:
        enum = resolve_reply_shape_policy(execution_route="NONE", user_query=ENUMERATIONS[0])
        self.assertEqual(harmony_reply_guidance_for_policy(enum), HARMONY_ENUMERATION_REPLY_GUIDANCE)
        structured = resolve_reply_shape_policy(execution_route="NONE", user_query="Explain how vaccines work.")
        self.assertEqual(harmony_reply_guidance_for_policy(structured), HARMONY_FINAL_REPLY_GUIDANCE)


class TestS64SystemPrompt(unittest.TestCase):
    def _system_prompt(self, query: str, *, engine_mode: str = "internal") -> str:
        ctx = resolve_turn_context(execution_route="NONE", user_query=query)
        blocks = build_prompt_blocks(
            execution_route="NONE",
            explicit_remember_active=False,
            chat_personality_enabled=True,
            engine_mode=engine_mode,
            reply_shape_hint=ctx.reply_shape.system_reply_hint,
        )
        return compose_system_prompt(blocks)

    def test_document_request_prompt_has_no_brief_text(self) -> None:
        for engine_mode in ("internal", "external"):
            with self.subTest(engine_mode=engine_mode):
                self.assertNotIn(BRIEF_TEXT, self._system_prompt(DOCUMENT_REQUESTS[0], engine_mode=engine_mode))

    def test_lookup_prompt_keeps_brief_text(self) -> None:
        for engine_mode in ("internal", "external"):
            with self.subTest(engine_mode=engine_mode):
                self.assertIn(BRIEF_TEXT, self._system_prompt(LOOKUPS[0], engine_mode=engine_mode))


if __name__ == "__main__":
    unittest.main()
