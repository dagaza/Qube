"""Request-frame stripping for retrieval queries (plan S5; claim-check frames, plan S43)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.knowledge.discovery.types import CandidateUrl, DiscoveryResult  # noqa: E402
from core.knowledge.pipeline_general_web import run_general_web_evidence_pipeline  # noqa: E402
from core.knowledge.pipeline_trusted import TrustedEvidencePipeline  # noqa: E402
from core.knowledge.search_outcome import SearchOutcome, SearchOutcomeKind  # noqa: E402
from core.knowledge.types import (  # noqa: E402
    SERVICE_TRUSTED_KNOWLEDGE,
    RetrievalBudget,
    RetrievalContext,
)
from core.retrieval_query_cleanup import has_claim_frame, strip_request_frames  # noqa: E402


class StripRequestFramesTests(unittest.TestCase):
    def test_strips_frames(self) -> None:
        cases = [
            (
                "Yes, please tell me how ANT analyzes Artificial Inteligence for example.",
                "how ANT analyzes Artificial Inteligence",
            ),
            ("Yes, tell me how MS is treated", "how MS is treated"),
            ("Sure! Can you explain how statins work?", "how statins work?"),
            ("ok, could you please tell me about heat pumps, thanks", "heat pumps"),
            ("Please, what is OAuth?", "what is OAuth?"),
            ("please tell me more about the JIT compiler", "the JIT compiler"),
            ("What is actor-network theory?>", "What is actor-network theory?"),
            ("What is actor-network theory>", "What is actor-network theory"),
            ("give an overview of ANT, for instance.", "give an overview of ANT"),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                self.assertEqual(strip_request_frames(text), expected)

    def test_leaves_questions_alone(self) -> None:
        # Boundary-only: nothing inside the question is removed.
        unchanged = [
            "example-based learning for robots",
            "for example, how do vaccines work",  # leading "for example" is content-bearing
            "Tell Me Lies song meaning",
            "Please Please Me album",
            "Yes Minister episodes",
            "Thanks for the memories lyrics",
            "OK Computer review",
            "what is x > 5 in python",
            "What does the literature say about dapagliflozin in HFrEF?",
            "Explain U.S. politics.",
        ]
        for text in unchanged:
            with self.subTest(text=text):
                self.assertEqual(strip_request_frames(text), text)

    def test_frame_only_text_is_returned_unchanged(self) -> None:
        # Nothing to search for once the frame is gone: keep the original
        # (S6 resolves bare affirmations from the conversation).
        for text in ("Yes, please.", "Please.", "OK, thanks.", "sure!", "", "   "):
            with self.subTest(text=text):
                self.assertEqual(strip_request_frames(text), text.strip())


class ClaimFrameTests(unittest.TestCase):
    """Plan S43 (D112): the plan's claim-check frames, leading and trailing."""

    def test_strips_the_leading_claim_frames(self) -> None:
        claim = "cast iron pans rust if you use soap"
        for frame in (
            "I've heard that", "I\u2019ve heard that", "Ive heard that", "I've heard rumors that",
            "I've heard rumours that", "I heard that", "I read that", "I've read that", "I read somewhere that",
            "Someone told me that", "Someone told me", "People say that", "People say", "Is it true that",
            "Apparently,",
        ):
            with self.subTest(frame=frame):
                self.assertEqual(strip_request_frames(f"{frame} {claim}"), claim)
                self.assertTrue(has_claim_frame(f"{frame} {claim}"))

    def test_strips_the_trailing_verification_questions(self) -> None:
        claim = "Cats sleep 16 hours a day"
        for question in ("Is that true?", "Is this true?", "Is that right?", "Is this correct?", "Am I right?",
                         "True or false?", "is that true??"):
            for sep in (". ", ", ", " "):
                with self.subTest(question=question, sep=sep):
                    self.assertEqual(strip_request_frames(f"{claim}{sep}{question}"), claim)
                    self.assertTrue(has_claim_frame(f"{claim}{sep}{question}"))

    def test_with_the_other_frames(self) -> None:
        self.assertEqual(
            strip_request_frames("Yes, I've heard that cats sleep 16 hours. Is this true? Thanks"),
            "cats sleep 16 hours",
        )
        self.assertEqual(
            strip_request_frames("Is it true that you shouldn't charge an EV to 100 percent every day?"),
            "you shouldn't charge an EV to 100 percent every day?",
        )

    def test_keeps_what_is_not_a_claim_frame(self) -> None:
        for text in (
            "I've heard of Rust. What is it used for?",
            "I read the manual but the printer still jams",
            "Someone told meh nothing",
            "Apparently not everyone agrees on this",
            "Is that true for modern iPhones?",
            "Is that true, or is a bit of soap fine on cast iron?",
            "Why do people say that cats have nine lives?",
        ):
            with self.subTest(text=text):
                self.assertEqual(strip_request_frames(text), text)
                self.assertFalse(has_claim_frame(text))

    def test_a_bare_frame_stays(self) -> None:
        # Nothing would remain: a follow-up about the last answer, resolved by S6.
        for text in ("Is that true?", "Am I right?", "True or false?", "I've heard that.", "Apparently, yes."):
            with self.subTest(text=text):
                self.assertEqual(strip_request_frames(text), text)
                self.assertFalse(has_claim_frame(text))

    def test_the_flag_ignores_the_other_frames(self) -> None:
        self.assertFalse(has_claim_frame("Yes, please tell me how ANT analyzes AI for example."))
        self.assertFalse(has_claim_frame("What is the boiling point of ethanol?"))
        self.assertFalse(has_claim_frame(""))


def _discovery(*urls: str) -> DiscoveryResult:
    candidates = tuple(
        CandidateUrl(url=u, title="Multiple sclerosis treatment", snippet="MS therapies.", source="duckduckgo")
        for u in urls
    )
    return DiscoveryResult(
        candidates=candidates,
        raw_rows=tuple({"title": c.title, "snippet": c.snippet, "url": c.url} for c in candidates),
        search_outcome=SearchOutcome(kind=SearchOutcomeKind.SERP_SUCCESS, candidate_count=len(candidates)),
    )


class WebPathUsesCleanQueryTests(unittest.TestCase):
    RAW = "Yes, tell me how multiple sclerosis (MS) is treated"
    CLEAN = "how multiple sclerosis (MS) is treated"

    @patch("core.knowledge.pipeline_general_web.discover_full")
    def test_general_web_discovers_with_clean_query(self, mock_discover) -> None:
        mock_discover.return_value = _discovery()
        ctx = RetrievalContext(query=self.RAW, semantic_query=self.RAW, budget=RetrievalBudget(max_results=3))
        bundle, _diag, _raw = run_general_web_evidence_pipeline(ctx)
        self.assertEqual(mock_discover.call_args.args[0], self.CLEAN)
        self.assertEqual(bundle.query_raw, self.RAW)
        self.assertEqual(bundle.query_resolved, self.CLEAN)

    @patch("core.knowledge.pipeline_trusted.discover_full_with_fallback")
    @patch("core.knowledge.pipeline_trusted.search_wikipedia")
    def test_trusted_searches_with_clean_query(self, mock_wiki, mock_discover) -> None:
        mock_wiki.return_value = []
        mock_discover.return_value = _discovery()
        ctx = RetrievalContext(
            query=self.RAW,
            semantic_query=self.RAW,
            knowledge_service=SERVICE_TRUSTED_KNOWLEDGE,
            budget=RetrievalBudget(max_results=3),
        )
        TrustedEvidencePipeline().run(ctx)
        self.assertEqual(mock_wiki.call_args.args[0], self.CLEAN)
        self.assertEqual(mock_discover.call_args.args[0], self.CLEAN)

    @patch("core.knowledge.pipeline_general_web.discover_full")
    def test_plain_question_is_unchanged(self, mock_discover) -> None:
        mock_discover.return_value = _discovery()
        q = "What is the boiling point of ethanol?"
        _bundle, diag, _raw = run_general_web_evidence_pipeline(
            RetrievalContext(query=q, semantic_query=q, budget=RetrievalBudget(max_results=3))
        )
        self.assertEqual(mock_discover.call_args.args[0], q)
        self.assertIs(diag["claim_check"], False)

    @patch("core.knowledge.pipeline_general_web.discover_full")
    def test_general_web_searches_the_claim_and_flags_it(self, mock_discover) -> None:
        # Plan S43 (D113, D114): the search and the gate get the claim; the
        # diagnostics get a flag and no text.
        raw = "I've heard that cast iron pans rust if you use soap. Is that true?"
        mock_discover.return_value = _discovery("https://example.org/cast-iron")
        bundle, diag, _raw = run_general_web_evidence_pipeline(
            RetrievalContext(query=raw, semantic_query=raw, budget=RetrievalBudget(max_results=3))
        )
        self.assertEqual(mock_discover.call_args.args[0], "cast iron pans rust if you use soap")
        self.assertEqual(bundle.query_resolved, "cast iron pans rust if you use soap")
        self.assertIs(diag["claim_check"], True)

    @patch("core.knowledge.pipeline_general_web.discover_full")
    def test_a_failed_search_keeps_the_flag(self, mock_discover) -> None:
        mock_discover.return_value = DiscoveryResult(
            candidates=(),
            raw_rows=({"error": "blocked"},),
            search_outcome=SearchOutcome(kind=SearchOutcomeKind.SERP_SUCCESS, candidate_count=0),
        )
        with patch("core.knowledge.pipeline_general_web.is_failure_sentinel", return_value=True):
            _bundle, diag, _raw = run_general_web_evidence_pipeline(
                RetrievalContext(query="Is it true that bats are blind?", semantic_query=None,
                                 budget=RetrievalBudget(max_results=3))
            )
        self.assertEqual(mock_discover.call_args.args[0], "bats are blind?")
        self.assertIs(diag["claim_check"], True)


if __name__ == "__main__":
    unittest.main()
