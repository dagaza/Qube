"""Retry requests ("Try again.") stand for the earlier question.

Regression: after a live-data question was refused with internet search off,
"Try again." with Hybrid Internet Mode on stayed in plain chat, and with the
Web button on it searched the web for the literal phrase "Try again." (pages
about a song of that name).
"""
from __future__ import annotations

import os
import sys
import unittest

_WS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _WS_ROOT not in sys.path:
    sys.path.insert(0, _WS_ROOT)

from core.discourse_intent import FollowUpClassification, FollowUpKind  # noqa: E402
from core.discourse_prompt_rewrite import resolve_discourse_prompt_rewrite  # noqa: E402
from core.discourse_query import (  # noqa: E402
    build_resolved_retrieval_query,
    prior_substantive_user_query,
    resolve_retry_question,
)
from core.discourse_retry import (  # noqa: E402
    is_retry_after_failure,
    is_retry_request,
    previous_reply_failed,
    reply_failed,
    retry_grounded_prompt,
)
from core.discourse_state import update_discourse_state  # noqa: E402
from core.memory_filters import (  # noqa: E402
    WEB_CAPABILITY_DISABLED_SUFFIX,
    query_implies_live_web_intent,
)

_QUESTION = "What's the weather like in Lisbon today?"
_REFUSAL = (
    "I can't check live weather right now because internet search is off."
)


def _history(*user_turns: str) -> list[dict[str, str]]:
    """The question, a refusal, then ``user_turns`` (the last is the current turn)."""
    out = [
        {"role": "user", "content": _QUESTION},
        {"role": "assistant", "content": _REFUSAL},
    ]
    for i, text in enumerate(user_turns):
        out.append({"role": "user", "content": text})
        if i < len(user_turns) - 1:
            out.append({"role": "assistant", "content": _REFUSAL})
    return out


class IsRetryRequestTests(unittest.TestCase):
    def test_retry_phrases(self) -> None:
        for text in (
            "Try again.",
            "try again",
            "Try again please",
            "Please try again!",
            "Ok, try again.",
            "Okay now try again",
            "Can you try again?",
            "Could you please try that again?",
            "Try it again.",
            "Retry",
            "Re-try",
            "Again?",
            "One more time",
            "Try now",
            "Check again",
            "Search again.",
            "Do it again",
            "Give it another try",
            "I turned it on, try again.",
            "I've switched on Hybrid Internet Mode. Try again",
            "I turned on the web, try now",
            "Internet is on now, try again",
            "I turned it on",
            "I enabled web search",
            "It's on now",
            "Go again",
            "Have another go",
            "Redo",
            "Redo it",
            "Please look it up again",
            "Search for it now",
            "Can you search now?",
            "Try again, the web is on",
            "Try again now that Hybrid Internet Mode is on",
            "Try again. I turned it on",
        ):
            with self.subTest(text=text):
                self.assertTrue(is_retry_request(text))

    def test_not_retry(self) -> None:
        for text in (
            "",
            "Now",
            "What about now?",
            "How about now?",
            "Try again with a shorter poem",
            "Try the other recipe",
            "Say that again",
            "I turned the oven on",
            "Again, what is the capital of France?",
            "Why did you fail again?",
            "What's the weather like in Lisbon today?",
            "Tell me a joke",
            "Go",
            "Have a look",
            "Look it up",
            "Redo the intro paragraph",
            "Now tell me a joke",
            "Any luck now?",
            "It should work now",
        ):
            with self.subTest(text=text):
                self.assertFalse(is_retry_request(text))


class IsRetryAfterFailureTests(unittest.TestCase):
    def test_after_failure_phrases(self) -> None:
        for text in (
            "How about now?",
            "What about now?",
            "And now?",
            "Any luck now?",
            "Any luck?",
            "Does it work now?",
            "Is it working now?",
            "It should work now",
            "Should work now.",
            "Can you see it now?",
            "Ok now?",
            "Now",
            "I turned it on, how about now?",
        ):
            with self.subTest(text=text):
                self.assertTrue(is_retry_after_failure(text))

    def test_not_after_failure_phrases(self) -> None:
        for text in (
            "",
            "Now tell me a joke",
            "What about tomorrow?",
            "How about Paris?",
            "Why now?",
        ):
            with self.subTest(text=text):
                self.assertFalse(is_retry_after_failure(text))


class ReplyFailedTests(unittest.TestCase):
    def test_failed_replies(self) -> None:
        for text in (
            _REFUSAL,
            "I can’t check live data right now.",
            "Sorry, I still cannot access current forecasts.",
            "I'm unable to search the web at the moment.",
            "I wasn't able to find anything about that.",
            "Unfortunately I couldn't retrieve current results.",
            "The live web search did not return usable results right now.",
            "None of these sources contain data on today's temperatures.",
        ):
            with self.subTest(text=text):
                self.assertTrue(reply_failed(text))

    def test_answers_are_not_failures(self) -> None:
        for text in (
            "",
            "Lisbon is 18°C and sunny today [1].",
            "Here's a haiku about autumn leaves.",
            "You can't check your balance without logging in.",
            "The population in 1900 was about 400,000.",
        ):
            with self.subTest(text=text):
                self.assertFalse(reply_failed(text))

    def test_previous_reply_is_the_latest_assistant_turn(self) -> None:
        self.assertTrue(previous_reply_failed(_history("How about now?")))
        self.assertFalse(previous_reply_failed([{"role": "user", "content": "Hi"}]))


class ResolveRetryQuestionTests(unittest.TestCase):
    def test_retry_stands_for_previous_question(self) -> None:
        self.assertEqual(
            resolve_retry_question(_history("Try again."), "Try again."),
            _QUESTION,
        )

    def test_repeated_retries_reach_the_question(self) -> None:
        history = _history("Try again.", "I turned it on, try now")
        self.assertEqual(
            resolve_retry_question(history, "I turned it on, try now"), _QUESTION
        )

    def test_not_a_retry(self) -> None:
        self.assertIsNone(
            resolve_retry_question(_history("And tomorrow?"), "And tomorrow?")
        )

    def test_no_earlier_question(self) -> None:
        history = [{"role": "user", "content": "Try again."}]
        self.assertIsNone(resolve_retry_question(history, "Try again."))

    def test_after_failure_phrase_retries_after_a_failed_reply(self) -> None:
        self.assertEqual(
            resolve_retry_question(_history("How about now?"), "How about now?"),
            _QUESTION,
        )

    def test_after_failure_phrase_is_not_a_retry_after_an_answer(self) -> None:
        history = [
            {"role": "user", "content": "What was the population of Lisbon in 1900?"},
            {"role": "assistant", "content": "The population in 1900 was about 360,000."},
            {"role": "user", "content": "What about now?"},
        ]
        self.assertIsNone(resolve_retry_question(history, "What about now?"))

    def test_chain_of_retries_skips_after_failure_phrases(self) -> None:
        history = _history("How about now?", "Try again.")
        self.assertEqual(resolve_retry_question(history, "Try again."), _QUESTION)

    def test_prior_query_skips_retries(self) -> None:
        history = _history("Try again.", "Search the web for that")
        self.assertEqual(
            prior_substantive_user_query(history, "Search the web for that"),
            _QUESTION,
        )


class RetryWebQueryTests(unittest.TestCase):
    """The worker passes the earlier question as the inference text on a retry."""

    def _resolved(self, *, web_tool_attached: bool):
        history = _history("Try again.")
        question = resolve_retry_question(history, "Try again.")
        self.assertEqual(question, _QUESTION)
        discourse = update_discourse_state(history, None, "Try again.")
        return build_resolved_retrieval_query(
            raw_text="Try again.",
            inference_text=question,
            follow_up=FollowUpClassification(
                FollowUpKind.NONE, 0.0, ("retry_prior_question",)
            ),
            discourse=discourse,
            history=history,
            web_tool_attached=web_tool_attached,
        )

    def test_web_button_searches_the_question(self) -> None:
        resolved = self._resolved(web_tool_attached=True)
        self.assertEqual(resolved.web_text, _QUESTION)
        self.assertNotIn("Try again", resolved.routing_text)

    def test_hybrid_turn_searches_the_question(self) -> None:
        resolved = self._resolved(web_tool_attached=False)
        self.assertEqual(resolved.web_text, _QUESTION)

    def test_question_has_live_web_intent(self) -> None:
        # The worker checks live-web intent on the question, not "try again".
        self.assertFalse(query_implies_live_web_intent("try again."))
        self.assertTrue(query_implies_live_web_intent(_QUESTION.lower()))


class RetryPromptRewriteTests(unittest.TestCase):
    _NONE = FollowUpClassification(FollowUpKind.NONE, 0.0)

    def test_model_answers_the_question(self) -> None:
        rewrite = resolve_discourse_prompt_rewrite(
            user_message="Try again.",
            resolved_query=None,
            follow_up=self._NONE,
            discourse=None,
            retry_question=_QUESTION,
        )
        self.assertTrue(rewrite.applied)
        self.assertEqual(rewrite.grounded, retry_grounded_prompt(_QUESTION))
        self.assertIn(_QUESTION, rewrite.grounded)
        self.assertEqual(rewrite.rewrite_reason, "retry_prior_question")

    def test_conversation_health_still_blocks_rewrite(self) -> None:
        rewrite = resolve_discourse_prompt_rewrite(
            user_message="Try again.",
            resolved_query=None,
            follow_up=self._NONE,
            discourse=None,
            allow_rewrite=False,
            retry_question=_QUESTION,
        )
        self.assertFalse(rewrite.applied)

    def test_no_retry_unchanged(self) -> None:
        rewrite = resolve_discourse_prompt_rewrite(
            user_message="Tell me a joke",
            resolved_query=None,
            follow_up=self._NONE,
            discourse=None,
        )
        self.assertFalse(rewrite.applied)


class WebOffGuidanceTests(unittest.TestCase):
    def test_points_to_qube_web_controls(self) -> None:
        text = WEB_CAPABILITY_DISABLED_SUFFIX
        self.assertIn("Hybrid Internet Mode", text)
        self.assertIn("Web button", text)
        self.assertIn("Settings → Privacy & data", text)
        self.assertIn("Do NOT tell the user to use a browser", text)


class WorkerRetryWiringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        path = os.path.join(_WS_ROOT, "workers", "llm_worker.py")
        with open(path, "r", encoding="utf-8") as f:
            cls.src = f.read()

    def test_retry_resolves_before_routing(self) -> None:
        resolve_at = self.src.index("resolve_retry_question(history, self.prompt)")
        self.assertLess(resolve_at, self.src.index("hard_web = detect_hard_explicit_web_request(clean_prompt)"))
        self.assertIn("clean_prompt = retry_question.lower().strip()", self.src)
        self.assertIn("inference_user_text = retry_question", self.src)
        self.assertIn("retry_question=retry_question", self.src)


if __name__ == "__main__":
    unittest.main()
