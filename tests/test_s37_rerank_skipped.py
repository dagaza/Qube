"""Plan S37: recording cross-encoder scores for a corpus whose questions the reranker may decline.

Most of the multilingual corpus's questions are not English, so the reranker
declines them (``rerank.unavailable_reason`` -> ``non_english``) and
production keeps the floors. ``record_rerank_scores(..., skip=...)`` records
such a question with its reason instead of refusing the whole recording, and
the recording carries the fingerprint of the corpus it scored.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.knowledge import library_memory_eval as lme  # noqa: E402

ML_CORPUS = ROOT / "eval" / "library_memory_corpus" / "v1_multilingual.json"


class TestRecordSkipped(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.corpus = lme.load_corpus()
        cls.captures = [lme.load_json(ROOT / "eval" / "fixtures" / "library_memory" / "captured_balanced.json")]
        cls.questions = sorted({q for q, _ref, _p in lme._rerank_pairs(cls.captures, cls.corpus)})

    @staticmethod
    def _zeros(question: str, passages: list[str]) -> list[float]:
        return [0.0] * len(passages)

    def test_without_skip_a_declined_question_is_an_error(self) -> None:
        with self.assertRaises(RuntimeError):
            lme.record_rerank_scores(
                self.captures, self.corpus, lambda q, p: None, model="m", text_chars=1
            )

    def test_without_skip_nothing_is_recorded_as_skipped(self) -> None:
        recorded = lme.record_rerank_scores(self.captures, self.corpus, self._zeros, model="m", text_chars=1)
        self.assertNotIn("skipped", recorded)
        self.assertEqual(sorted(recorded["scores"]), self.questions)
        self.assertEqual(recorded["corpus_fingerprint"], lme.corpus_fingerprint())

    def test_skip_records_the_reason_and_scores_the_rest(self) -> None:
        declined = self.questions[0]
        calls: list[str] = []

        def score(question: str, passages: list[str]) -> list[float]:
            calls.append(question)
            return self._zeros(question, passages)

        recorded = lme.record_rerank_scores(
            self.captures,
            self.corpus,
            score,
            model="m",
            text_chars=1,
            skip=lambda q: "non_english" if q == declined else None,
        )
        self.assertEqual(recorded["skipped"], {declined: "non_english"})
        self.assertNotIn(declined, recorded["scores"])
        self.assertNotIn(declined, calls)
        self.assertEqual(sorted(recorded["scores"]), self.questions[1:])

    def test_fingerprint_is_the_scored_corpus(self) -> None:
        recorded = lme.record_rerank_scores(
            self.captures, self.corpus, self._zeros, model="m", text_chars=1, corpus_path=ML_CORPUS
        )
        self.assertEqual(recorded["corpus_fingerprint"], lme.corpus_fingerprint(ML_CORPUS))
        self.assertNotEqual(recorded["corpus_fingerprint"], lme.corpus_fingerprint())


if __name__ == "__main__":
    unittest.main()
