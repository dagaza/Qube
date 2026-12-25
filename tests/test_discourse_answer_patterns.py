"""Assistant answer pattern extraction for discourse referent promotion."""
from __future__ import annotations

import os
import sys
import time
import unittest

_WS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _WS_ROOT not in sys.path:
    sys.path.insert(0, _WS_ROOT)

from core.discourse_answer_patterns import (  # noqa: E402
    extract_referent_from_assistant_answer,
)


class TestDiscourseAnswerPatterns(unittest.TestCase):
    def test_capital_of_city_first(self) -> None:
        match = extract_referent_from_assistant_answer(
            "Kathmandu is the capital of Nepal."
        )
        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match.referent, "Kathmandu")
        self.assertEqual(match.referent_type, "city")
        self.assertEqual(match.pattern_id, "capital_of")

    def test_capital_of_country_first(self) -> None:
        match = extract_referent_from_assistant_answer(
            "The capital of Nepal is Kathmandu."
        )
        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match.referent, "Kathmandu")
        self.assertEqual(match.pattern_id, "capital_of_alt")

    def test_ceo_pattern(self) -> None:
        match = extract_referent_from_assistant_answer(
            "Tim Cook is the CEO of Apple."
        )
        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match.referent, "Tim Cook")
        self.assertEqual(match.referent_type, "person")
        self.assertEqual(match.pattern_id, "ceo_of")

    def test_founded_by_pattern(self) -> None:
        match = extract_referent_from_assistant_answer(
            "Steve Jobs founded Apple."
        )
        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match.referent, "Steve Jobs")
        self.assertEqual(match.pattern_id, "founded_by")

    def test_thin_answer_no_match(self) -> None:
        self.assertIsNone(
            extract_referent_from_assistant_answer("I don't have that information.")
        )

    def test_names_with_small_words(self) -> None:
        for text, referent, pattern_id in (
            ("The University of Oxford is the oldest and largest.", None, None),
            ("Isle of Man is in the Irish Sea.", "Isle of Man", "located_in"),
            ("Trinidad and Tobago is in the Caribbean.", "Trinidad and Tobago", "located_in"),
            ("Once upon a Time in the West is the longest of them.", "Once upon a Time in the West", "superlative"),
        ):
            match = extract_referent_from_assistant_answer(text)
            self.assertEqual((match.referent, match.pattern_id) if match else (None, None), (referent, pattern_id))

    def test_a_long_first_sentence_takes_no_time(self) -> None:
        """The time doubled with every few words: a reply without a full stop froze the window."""
        prose = "the garden was quiet and the old gate stood open while she carried water to the tomato plants "
        for words in (prose, "again and again "):
            for length in (450, 20_000):  # the short one first: with the old pattern, the long one never ends
                text = (words * (length // len(words) + 1))[:length]
                started = time.perf_counter()
                self.assertIsNone(extract_referent_from_assistant_answer(text))
                self.assertLess(time.perf_counter() - started, 0.25, f"{length} characters")


if __name__ == "__main__":
    unittest.main()
