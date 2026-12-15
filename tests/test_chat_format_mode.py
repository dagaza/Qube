"""Chat formatting gate (Phase 2) — deterministic mode resolution."""
from __future__ import annotations

import unittest

from core.chat_format_mode import (
    resolve_chat_format_mode,
    resolve_chat_format_mode_with_source,
)
from core.harmony_renderer import render_harmony_final_prompt
from core.prompt_contract import resolve_prompt_contract


class _FakeLlama:
    def __init__(self, *, name: str):
        self.metadata = {"general.name": name}
        self._chat_handlers = {"chatml": object()}
        self.chat_format = "llama-2"
        self.model_path = f"/tmp/{name}.gguf"


class TestResolveChatFormatMode(unittest.TestCase):
    def test_factual_none_route_is_brief(self) -> None:
        mode = resolve_chat_format_mode(
            execution_route="NONE",
            user_query="What is the capital of France?",
        )
        self.assertEqual(mode, "brief")

    def test_explain_none_route_is_structured(self) -> None:
        mode = resolve_chat_format_mode(
            execution_route="NONE",
            user_query="Explain how photosynthesis works.",
        )
        self.assertEqual(mode, "structured")

    def test_rag_route_is_structured(self) -> None:
        mode = resolve_chat_format_mode(
            execution_route="RAG",
            user_query="What is the capital of France?",
        )
        self.assertEqual(mode, "structured")

    def test_ambiguous_route_is_mixed(self) -> None:
        mode = resolve_chat_format_mode(
            execution_route="CHAT",
            user_query="Thoughts on the meeting yesterday",
        )
        self.assertEqual(mode, "mixed")


class TestChatFormatSource(unittest.TestCase):
    """What decided the mode (user instructions plan, UD25): the user's request, or Qube's guess."""

    def _check(self, queries: tuple[str, ...], mode: str, source: str, route: str = "NONE") -> None:
        for q in queries:
            with self.subTest(route=route, query=q):
                self.assertEqual(
                    resolve_chat_format_mode_with_source(execution_route=route, user_query=q), (mode, source)
                )
                self.assertEqual(resolve_chat_format_mode(execution_route=route, user_query=q), mode)

    def test_explicit_requests_for_structure(self) -> None:
        queries = (
            "Compare clay and loam",
            "Give me a comparison of clay and loam",
            "What are the steps to repot a fern?",
            "One step to fix a squeaky door",
            "List common garden pests",
            "The difference between clay and loam",
            "Pros and cons of raised beds",
            "Walk me through repotting a fern",
            "Instructions for repotting a fern",
        )
        self._check(queries, "structured", "query_explicit")
        self._check(queries, "structured", "query_explicit", route="WEB")

    def test_topic_words(self) -> None:
        queries = (
            "Explain photosynthesis",
            "How to repot a fern",
            "How do I repot a fern?",
            "Why are leaves green?",
            "Troubleshoot my printer",
            "Write a short poem about rain",
            "Tell me a joke",
            "Describe a sunset",
            "Summarize this chapter",
            "A summary of this chapter",
        )
        self._check(queries, "structured", "query_topic")
        self._check(queries, "structured", "query_topic", route="RAG")

    def test_a_request_wins_over_a_topic_word(self) -> None:
        self._check(
            (
                "Explain the difference between clay and loam",
                "Describe the pros and cons of raised beds",
                "Write a comparison of clay and loam",
            ),
            "structured",
            "query_explicit",
        )

    def test_route_lookup_and_default(self) -> None:
        lookup = ("What is the capital of France?",)
        for route in ("RAG", "HYBRID", "MEMORY", "WEB", "INTERNET"):
            self._check(lookup, "structured", "route", route=route)
        self._check(lookup, "brief", "lookup")
        self._check(("Thoughts on the meeting yesterday",), "mixed", "default")
        self._check(("", "   "), "mixed", "default", route="WEB")


class TestHarmonyBriefMode(unittest.TestCase):
    def test_brief_mode_omits_section_formatting(self) -> None:
        prompt = render_harmony_final_prompt(
            [
                {"role": "system", "content": "You are Qube."},
                {"role": "user", "content": "What is the capital of France?"},
            ],
            chat_format_mode="brief",
        )
        self.assertIn("single concise answer", prompt)
        self.assertNotIn("2–4 short sections", prompt)

    def test_gpt_oss_chat_brief_via_contract(self) -> None:
        llama = _FakeLlama(name="gpt-oss-20b")
        contract = resolve_prompt_contract(
            llama,
            [
                {"role": "system", "content": "You are Qube."},
                {"role": "user", "content": "What is the capital of France?"},
            ],
            task="chat",
            chat_format_mode="brief",
        ).contract
        prompt = contract.prompt or ""
        self.assertNotIn("2–4 short sections", prompt)
        self.assertIn("single concise answer", prompt)


if __name__ == "__main__":
    unittest.main()
