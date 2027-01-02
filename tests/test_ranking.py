"""Tests for Phase 3 ranking modules."""

from __future__ import annotations

import os
import sys
import unittest
from datetime import UTC, datetime
from unittest import mock

_WS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _WS_ROOT not in sys.path:
    sys.path.insert(0, _WS_ROOT)

from core.knowledge.ranking.diversity import mmr_select_rows  # noqa: E402
from core.knowledge.ranking.freshness import freshness_score  # noqa: E402
from core.knowledge.ranking.relevance import score_rows  # noqa: E402
from core.knowledge.ranking.reliability import apply_reliability_scores  # noqa: E402
from core.knowledge.ranking.stopping import adaptive_stop_reason  # noqa: E402

_PUBMED = {
    "title": "Semaglutide and cardiovascular outcomes",
    "snippet": "Semaglutide reduced major adverse cardiovascular events.",
    "full_text": "Semaglutide reduced major adverse cardiovascular events in adults.",
    "_adapter": "pubmed",
    "_scientific_relevance": 0.82,
}

_OPENALEX = {
    "title": "Cardiovascular effects of GLP-1 agonists",
    "snippet": "GLP-1 receptor agonists including semaglutide show cardiovascular benefit.",
    "full_text": "GLP-1 receptor agonists including semaglutide show cardiovascular benefit.",
    "_adapter": "openalex",
    "_scientific_relevance": 0.75,
}

_TANGENTIAL = {
    "title": "Digital Twins for Healthcare Systems",
    "snippet": "We propose a digital twin framework for hospital operations.",
    "full_text": "We propose a digital twin framework for hospital operations.",
    "_adapter": "arxiv",
    "_scientific_relevance": 0.05,
}


class TestRanking(unittest.TestCase):
    def test_relevance_filters_tangential_hits(self) -> None:
        rows = [_PUBMED, _TANGENTIAL]
        kept, rejected = score_rows(
            rows,
            query="semaglutide cardiovascular outcomes",
            min_score=0.12,
        )
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["_adapter"], "pubmed")
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0]["_adapter"], "arxiv")

    def test_mmr_prefers_adapter_diversity(self) -> None:
        dup = dict(_PUBMED)
        dup["title"] = "Semaglutide cardiovascular trial duplicate"
        # Calibrated (un-normalised) relevance: near-equal scores (0.82 vs 0.75)
        # let a different-index source beat a near-duplicate. This passed before
        # 2026-11-23 only because of the relevance-misalignment bug; with the
        # legacy min-max scaling the 0.07 gap becomes 1 vs 0 (see next test).
        selected = mmr_select_rows(
            [_PUBMED, dup, _OPENALEX],
            max_results=2,
            normalize=False,
        )
        adapters = {r["_adapter"] for r in selected}
        self.assertEqual(len(selected), 2)
        self.assertIn("pubmed", adapters)
        self.assertIn("openalex", adapters)

    def test_mmr_legacy_normalised_relevance_keeps_higher_row(self) -> None:
        dup = dict(_PUBMED)
        dup["title"] = "Semaglutide cardiovascular trial duplicate"
        selected = mmr_select_rows([_PUBMED, dup, _OPENALEX], max_results=2)
        self.assertEqual([r["title"] for r in selected], [_PUBMED["title"], dup["title"]])

    def test_reliability_scores_applied(self) -> None:
        scored = apply_reliability_scores([_PUBMED, _OPENALEX])
        for row in scored:
            self.assertIn("_reliability_score", row)
            self.assertGreaterEqual(row["_reliability_score"], 0.0)
            self.assertLessEqual(row["_reliability_score"], 0.95)

    def test_freshness_falls_with_the_age_in_years(self) -> None:
        with mock.patch("core.knowledge.ranking.freshness.datetime") as clock:
            clock.now.return_value = datetime(2026, 6, 15, tzinfo=UTC)
            for published, score in (
                ("2026-06", 1.0),
                ("2024-01", 1.0),
                ("2023-12-31", 0.85),
                ("2021", 0.85),
                ("2020", 0.65),
                ("2016", 0.65),
                ("2015", 0.62),
                ("1950", 0.35),
                ("2027-01", 1.0),  # announced for next year
                ("", None),
                ("undated", None),
            ):
                with self.subTest(published=published):
                    self.assertEqual(freshness_score(published), score)
            clock.now.return_value = datetime(2027, 1, 1, tzinfo=UTC)
            self.assertEqual(freshness_score("2024-01"), 0.85)

    def test_adaptive_stop_sufficient_evidence(self) -> None:
        reason = adaptive_stop_reason(
            kept_count=3,
            max_results=3,
            avg_relevance=0.45,
            adapter_count=2,
            abstract_count=2,
        )
        self.assertEqual(reason, "sufficient_evidence")


if __name__ == "__main__":
    unittest.main()
