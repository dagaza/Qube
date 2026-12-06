"""Plan S44 + S45: the relative rule above the general-web bar and near-miss page reads.

D116 / D118 / D121: when the best row reaches ``keep``, rows within ``WEB_RELATIVE_KEEP``
of it are kept and strong if they name the question's unusual names. When the gate keeps nothing and the best row is ≥
``NEAR_MISS_FLOOR``, the profile's pages are read from the best dropped rows, only pages
naming the question's unusual names count, and their sections decide the state
(D118–D120). Fast reads no page (D119).
"""

from __future__ import annotations

import os
import sys
import unittest
from unittest.mock import patch

_WS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _WS_ROOT not in sys.path:
    sys.path.insert(0, _WS_ROOT)

from core.knowledge.discovery.types import CandidateUrl, DiscoveryResult  # noqa: E402
from core.knowledge.fetch.engine import fetch_html_string  # noqa: E402
from core.knowledge.ranking import near_miss  # noqa: E402
from core.knowledge.ranking.rerank import set_reranker_scorer_for_tests  # noqa: E402
from core.knowledge.ranking.web_gate import (  # noqa: E402
    SERP_RANK_PRIOR,
    TRUSTED_THRESHOLDS,
    WEB_RELATIVE_KEEP,
    WEB_THRESHOLDS,
    gate_rows,
)
from core.knowledge.search_outcome import SearchOutcome, SearchOutcomeKind  # noqa: E402
from core.knowledge.spelling import spelling_available  # noqa: E402
from core.knowledge.types import RetrievalContext  # noqa: E402


def _keyword_scorer(scores: dict[str, float], default: float = -8.0):
    def score(_question: str, docs: list[str]) -> list[float]:
        out = []
        for doc in docs:
            hit = [v for k, v in scores.items() if k in doc]
            out.append(max(hit) if hit else default)
        return out

    return score


def _row(title: str, snippet: str, url: str) -> dict:
    return {"title": title, "snippet": snippet, "url": url}


def _discovery(rows: list[dict]) -> DiscoveryResult:
    return DiscoveryResult(
        candidates=tuple(
            CandidateUrl(url=r["url"], title=r["title"], snippet=r["snippet"], source="duckduckgo") for r in rows
        ),
        raw_rows=tuple(rows),
        search_outcome=SearchOutcome(kind=SearchOutcomeKind.SERP_SUCCESS, candidate_count=len(rows)),
    )


def _ctx(profile: str, query: str) -> RetrievalContext:
    from core.knowledge.retrieval_profiles import get_profile_spec

    spec = get_profile_spec(profile)
    return RetrievalContext(query=query, semantic_query=query, retrieval_profile=spec.id, budget=spec.budget)


def _page(title: str, body: str) -> str:
    return (
        f"<html><head><title>{title}</title></head><body><article><h1>{title}</h1>"
        f"<p>{body}</p><p>{body} Owners report the same on wet grass in the morning.</p>"
        "</article></body></html>"
    )


class _ScorerCase(unittest.TestCase):
    def tearDown(self) -> None:
        set_reranker_scorer_for_tests(None)

    def use(self, scores: dict[str, float], default: float = -8.0) -> None:
        set_reranker_scorer_for_tests(_keyword_scorer(scores, default))


class QuestionNamesTests(unittest.TestCase):
    """S44's measured name rule, as S45's check reads it (D118)."""

    def test_name_runs(self) -> None:
        q = (
            "I've heard that the Drennick MX-40 robot lawn mower can't handle slopes steeper than 20 percent. "
            "Is that true?"
        )
        self.assertEqual(near_miss.question_names(q), ["Drennick MX-40"])
        self.assertEqual(near_miss.question_names("Zorblax 9000 smart toaster firmware update instructions"),
                         ["Zorblax 9000"])
        self.assertEqual(
            near_miss.question_names("Kindle Paperwhite or Kobo Clara for reading in bed?"),
            ["Kindle Paperwhite", "Kobo Clara"],
        )

    def test_sentence_starts_and_pronouns_are_not_names(self) -> None:
        self.assertEqual(near_miss.question_names("What is a heat pump? Is it worth it?"), [])
        self.assertEqual(near_miss.question_names("I want chickens in my garden in England."), ["England"])
        self.assertEqual(near_miss.question_names(""), [])

    @unittest.skipUnless(spelling_available(), "pyspellchecker's word list is not installed")
    def test_unusual_names_use_the_word_list(self) -> None:
        self.assertEqual(
            near_miss.unusual_names("Can the Drennick MX-40 robot mower handle slopes?"), ("Drennick MX-40",)
        )
        self.assertEqual(near_miss.unusual_names("Can I keep chickens in my back garden in England?"), ())
        self.assertEqual(near_miss.unusual_names("How do I make dense sourdough lighter?"), ())

    def test_without_the_word_list_nothing_is_unusual(self) -> None:
        with patch("core.knowledge.spelling.english_word_count", return_value=None):
            self.assertIsNone(near_miss.unusual_names("Can the Drennick MX-40 robot mower handle slopes?"))
        with patch("core.knowledge.spelling.english_word_count", return_value=None):
            self.assertEqual(near_miss.unusual_names("how do robot mowers handle slopes"), ())

    def test_document_names(self) -> None:
        from core.knowledge.document.types import Document, DocumentSection

        doc = Document(
            url="https://example.org/x",
            title="Robot mowers on hills",
            sections=[DocumentSection(heading="Slopes", level=2, text="The Drennick MX-40 climbs 35 %.")],
        )
        self.assertTrue(near_miss.document_names(doc, ("Drennick MX-40",)))
        self.assertFalse(near_miss.document_names(doc, ("Zorblax 9000",)))
        self.assertTrue(near_miss.document_names(doc, ()))


class NearMissRowsTests(unittest.TestCase):
    def test_dropped_rows_in_survivor_order(self) -> None:
        gated = [
            {"url": "a", "_rerank_score": 2.0},  # 2.0 - log2(2) = 1.0
            {"url": "b", "_rerank_score": 2.5},  # 2.5 - log2(3) = 0.92
            {"url": "c", "_rerank_score": -1.0},
            {"url": "d", "_rerank_score": 2.9},  # 2.9 - log2(5) = 0.58
        ]
        dropped = sorted(gated, key=lambda r: -r["_rerank_score"])
        rows = near_miss.near_miss_rows(dropped, gated, rank_prior=SERP_RANK_PRIOR)
        self.assertEqual([r["url"] for r in rows], ["a", "b", "d", "c"])
        self.assertEqual(near_miss.best_dropped_score(dropped), 2.9)
        self.assertIsNone(near_miss.best_dropped_score([]))


class RelativeKeepTests(_ScorerCase):
    ROWS = [
        {"title": "Best", "snippet": "", "url": "https://example.org/best"},
        {"title": "Close", "snippet": "", "url": "https://example.org/close"},
        {"title": "Far", "snippet": "", "url": "https://example.org/far"},
    ]

    def _gate(self, scores, **kw):
        self.use(scores)
        return gate_rows("a question about robot mowers", [dict(r) for r in self.ROWS], budget=3,
                         thresholds=WEB_THRESHOLDS, rank_prior=SERP_RANK_PRIOR, **kw)

    def test_rows_within_x_of_the_best_are_kept_and_strong(self) -> None:
        gate = self._gate({"Best": 4.0, "Close": 2.6, "Far": 2.4}, relative_keep=WEB_RELATIVE_KEEP)
        self.assertEqual([r["title"] for r in gate.kept], ["Best", "Close"])
        self.assertEqual(gate.sufficiency.state.value, "sufficient")
        self.assertAlmostEqual(gate.diag["threshold_keep"], 2.5)
        self.assertEqual(gate.diag["relative_keep"], {"x": 1.5, "best": 4.0})

    def test_without_the_rule_the_bar_is_three(self) -> None:
        gate = self._gate({"Best": 4.0, "Close": 2.6, "Far": 2.4})
        self.assertEqual([r["title"] for r in gate.kept], ["Best"])
        self.assertEqual(gate.sufficiency.state.value, "partial")
        self.assertNotIn("relative_keep", gate.diag)

    def test_never_above_todays_bar_and_nothing_below_it(self) -> None:
        high = self._gate({"Best": 6.0, "Close": 3.2, "Far": 2.9}, relative_keep=WEB_RELATIVE_KEEP)
        self.assertEqual([r["title"] for r in high.kept], ["Best", "Close"])  # 6.0 - 1.5 > 3: keep stays 3
        self.assertNotIn("relative_keep", high.diag)
        low = self._gate({"Best": 2.9, "Close": 2.5, "Far": 1.0}, relative_keep=WEB_RELATIVE_KEEP)
        self.assertEqual(low.kept, [])
        self.assertEqual(low.sufficiency.state.value, "insufficient")

    def test_rows_the_rule_adds_must_name_the_unusual_names(self) -> None:
        rows = [
            {"title": "Pellingham Glass Harmonica Festival 2026", "snippet": "", "url": "https://example.org/p"},
            {"title": "Glass harmonica festivals in Europe", "snippet": "", "url": "https://example.org/g"},
            {"title": "Pellingham Glass Harmonica Festival tickets", "snippet": "", "url": "https://example.org/t"},
        ]
        self.use({"2026": 4.0, "Europe": 2.8, "tickets": 2.7})
        gate = gate_rows("When is the Pellingham Glass Harmonica Festival?", [dict(r) for r in rows], budget=3,
                         thresholds=WEB_THRESHOLDS, rank_prior=SERP_RANK_PRIOR, relative_keep=WEB_RELATIVE_KEEP,
                         relative_names=lambda: ("Pellingham Glass Harmonica Festival",))
        self.assertEqual([r["url"] for r in gate.kept], ["https://example.org/p", "https://example.org/t"])
        self.assertEqual(gate.diag["relative_keep"]["rows_without_names"], 1)
        self.assertEqual(gate.dropped[0]["_rerank_score"], 2.8)  # raw scores stay on the rows
        self.assertFalse(gate.dropped[0]["_rerank_strong"])

    def test_without_the_word_list_the_rule_adds_nothing_for_names(self) -> None:
        gate = self._gate({"Best": 4.0, "Close": 2.6, "Far": 2.4}, relative_keep=WEB_RELATIVE_KEEP,
                          relative_names=lambda: None)
        self.assertEqual([r["title"] for r in gate.kept], ["Best"])
        self.assertEqual(gate.diag["threshold_keep"], 3.0)
        self.assertEqual(gate.diag["relative_keep"]["skipped"], "names_without_word_list")

    def test_the_names_are_asked_only_when_the_rule_would_add_a_row(self) -> None:
        asked = []
        self._gate({"Best": 6.0, "Close": 3.2, "Far": 2.9}, relative_keep=WEB_RELATIVE_KEEP,
                   relative_names=lambda: asked.append(1) or ())
        self._gate({"Best": 2.9, "Close": 2.5}, relative_keep=WEB_RELATIVE_KEEP,
                   relative_names=lambda: asked.append(1) or ())
        self.assertEqual(asked, [])

    def test_names_for_the_relative_rule(self) -> None:
        with patch("core.knowledge.spelling.english_word_count", side_effect=_word_count):
            self.assertEqual(near_miss.names_for_relative_rule(DRENNICK_Q), ("Drennick MX-40",))
            self.assertEqual(near_miss.names_for_relative_rule(SLOPES_Q), ())
        with patch("core.knowledge.spelling.english_word_count", return_value=None):
            self.assertIsNone(near_miss.names_for_relative_rule(DRENNICK_Q))
            self.assertEqual(near_miss.names_for_relative_rule(SLOPES_Q), ())

    def test_trusted_and_finance_gates_are_unchanged(self) -> None:
        self.use({"Best": 4.0, "Close": -0.5})
        gate = gate_rows("a question", [dict(r) for r in self.ROWS], budget=3, thresholds=TRUSTED_THRESHOLDS)
        self.assertEqual([r["title"] for r in gate.kept], ["Best"])


SLOPES_Q = "How well do robot lawn mowers handle steep slopes and wet grass?"
ROWS = [
    _row("Robot mowers on slopes", "Robot mower slopes and grass.", "https://a.example/slopes"),
    _row("Mowing wet grass", "Robot mower wet grass tips.", "https://b.example/wet"),
    _row("Garden furniture", "Chairs and tables.", "https://c.example/chairs"),
]
PAGES = {
    "https://a.example/slopes": _page("Robot mowers on slopes", "SLOPE_ANSWER robot mower slopes steep grass."),
    "https://b.example/wet": _page("Mowing wet grass", "WET_ANSWER robot mower wet grass steep slopes."),
    "https://c.example/chairs": _page("Garden furniture", "Chairs robot mower."),
}


def _run_pipeline(case, scores, *, profile="balanced", query=SLOPES_Q, pages=None):
    from core.knowledge.pipeline_general_web import run_general_web_evidence_pipeline

    case.use(scores)
    pages = pages or PAGES
    with patch("core.knowledge.pipeline_general_web.discover_full", return_value=_discovery(ROWS)), patch(
        "core.knowledge.pipeline_general_web.fetch_url",
        side_effect=lambda url, **_kw: fetch_html_string(pages[url], url=url),
    ) as mock_fetch:
        bundle, diag, _raw = run_general_web_evidence_pipeline(_ctx(profile, query))
    return bundle, diag, [c.args[0] for c in mock_fetch.call_args_list]


# The snippets score below ``keep`` (a near miss); page sections never contain them.
SNIPPETS = {"Robot mower slopes and grass.": 2.0, "Robot mower wet grass tips.": 2.5, "Chairs and tables.": -3.0}
ANSWERS = {"SLOPE_ANSWER": 5.0, "WET_ANSWER": 4.0}


class NearMissPipelineTests(_ScorerCase):
    def test_the_pipeline_gates_with_the_relative_rule(self) -> None:
        bundle, diag, _fetched = _run_pipeline(
            self, {"Robot mower slopes and grass.": 4.0, "Robot mower wet grass tips.": 2.6}, profile="fast"
        )
        self.assertEqual([s.title for s in bundle.sources], ["Robot mowers on slopes", "Mowing wet grass"])
        self.assertEqual(bundle.sufficiency, "sufficient")
        self.assertEqual(diag["rerank"]["relative_keep"], {"x": 1.5, "best": 4.0})

    def test_near_miss_pages_answer(self) -> None:
        bundle, diag, fetched = _run_pipeline(self, {**SNIPPETS, **ANSWERS})
        # Balanced reads 2 pages, in the order survivors are read (2.0 at rank 0 before 2.5 at rank 1).
        self.assertEqual(fetched, ["https://a.example/slopes", "https://b.example/wet"])
        self.assertEqual(bundle.stop_reason, "near_miss_fetch")
        self.assertEqual(bundle.sufficiency, "sufficient")
        self.assertTrue(all(s.fetch_status == "full_extract" for s in bundle.sources))
        nm = diag["near_miss_fetch"]
        self.assertEqual((nm["floor"], nm["best_score"], nm["rows_read"], nm["pages_read"]), (1.0, 2.5, 2, 2))
        self.assertGreater(nm["sections_kept"], 0)
        self.assertEqual(nm["state"], "sufficient")
        self.assertIn("rerank_sections", diag)
        self.assertIn("fetch_provenance", diag)
        self.assertEqual(diag["sufficiency"], "insufficient")  # the snippets' own state

    def test_below_the_floor_nothing_is_read(self) -> None:
        bundle, diag, fetched = _run_pipeline(self, {"Robot mower slopes and grass.": 0.9, **ANSWERS})
        self.assertEqual(fetched, [])
        self.assertEqual(bundle.sufficiency, "insufficient")
        self.assertEqual(bundle.stop_reason, "no_evidence")
        self.assertEqual(diag["near_miss_fetch"]["skipped"], "below_floor")

    def test_fast_reads_no_page(self) -> None:
        bundle, diag, fetched = _run_pipeline(self, {**SNIPPETS, **ANSWERS}, profile="fast")
        self.assertEqual(fetched, [])
        self.assertEqual(bundle.sufficiency, "insufficient")
        self.assertEqual(diag["near_miss_fetch"]["skipped"], "no_page_reads")

    def test_irrelevant_pages_keep_todays_state(self) -> None:
        bundle, diag, fetched = _run_pipeline(self, SNIPPETS)
        self.assertEqual(len(fetched), 2)
        self.assertEqual(bundle.sources, ())
        self.assertEqual(bundle.sufficiency, "insufficient")
        self.assertEqual(bundle.stop_reason, "no_evidence")
        self.assertIn("near_miss_pages_irrelevant", bundle.warnings)
        self.assertEqual(diag["near_miss_fetch"]["sections_kept"], 0)
        self.assertIn("fetch_provenance", diag)

    def test_kept_rows_are_not_a_near_miss(self) -> None:
        bundle, diag, fetched = _run_pipeline(self, {"Robot mower slopes and grass.": 3.5, **ANSWERS}, profile="fast")
        self.assertNotIn("near_miss_fetch", diag)
        self.assertEqual(fetched, [])
        self.assertEqual([s.title for s in bundle.sources], ["Robot mowers on slopes"])


DRENNICK_Q = "Can the Drennick MX-40 robot lawn mower handle steep slopes and wet grass?"


def _word_count(word: str) -> int:
    return 0 if word.lower() == "drennick" else 1000


class NearMissNamesTests(_ScorerCase):
    def test_a_page_without_the_names_is_not_read_into_sections(self) -> None:
        from core.knowledge.fetch import section_ranker

        with patch("core.knowledge.spelling.english_word_count", side_effect=_word_count), patch(
            "core.knowledge.pipeline_general_web.document_to_evidence_objects",
            wraps=section_ranker.document_to_evidence_objects,
        ) as select:
            bundle, diag, fetched = _run_pipeline(self, {**SNIPPETS, **ANSWERS}, query=DRENNICK_Q)
        self.assertEqual(len(fetched), 2)
        self.assertEqual(select.call_count, 0)  # rejected before section selection (V165)
        self.assertEqual(bundle.sufficiency, "insufficient")
        self.assertIn("near_miss_pages_irrelevant", bundle.warnings)
        nm = diag["near_miss_fetch"]
        self.assertEqual((nm["names_checked"], nm["pages_without_names"], nm["pages_read"]), (1, 2, 0))
        reasons = [a["failure_reason"] for a in diag["fetch"]["attempts"]]
        self.assertEqual(reasons, ["names_missing", "names_missing"])

    def test_a_page_naming_them_counts(self) -> None:
        pages = dict(PAGES)
        pages["https://a.example/slopes"] = _page(
            "Drennick MX-40 on slopes", "SLOPE_ANSWER the Drennick MX-40 robot mower climbs steep slopes."
        )
        with patch("core.knowledge.spelling.english_word_count", side_effect=_word_count):
            bundle, diag, _fetched = _run_pipeline(self, {**SNIPPETS, **ANSWERS}, query=DRENNICK_Q, pages=pages)
        self.assertEqual(bundle.stop_reason, "near_miss_fetch")
        self.assertEqual({s.url for s in bundle.sources}, {"https://a.example/slopes"})
        self.assertEqual(diag["near_miss_fetch"]["pages_without_names"], 1)

    def test_without_the_word_list_a_question_with_names_reads_nothing(self) -> None:
        with patch("core.knowledge.spelling.english_word_count", return_value=None):
            bundle, diag, fetched = _run_pipeline(self, {**SNIPPETS, **ANSWERS}, query=DRENNICK_Q)
            self.assertEqual(fetched, [])
            self.assertEqual(diag["near_miss_fetch"]["skipped"], "names_without_word_list")
            self.assertEqual(bundle.sufficiency, "insufficient")
            # A question without names still reads (D120).
            bundle, diag, fetched = _run_pipeline(self, {**SNIPPETS, **ANSWERS}, query=SLOPES_Q)
            self.assertEqual(len(fetched), 2)
            self.assertEqual(bundle.stop_reason, "near_miss_fetch")


class BaselineTests(unittest.TestCase):
    """``kq_s45_web_long_*``: S42's set replayed with the relative rule (D116, D118, D121).

    The snippet replay has no page text, so S45's near-miss reads are not in it; §6 S45
    replays them end to end on the local page store (18 of 26 sufficient). S8's
    knowledge-quality corpus replays equal to ``kq_s25_ce_*`` in both query modes.
    """

    MODES = ("production", "standalone")

    @classmethod
    def setUpClass(cls) -> None:
        import json
        from pathlib import Path

        from core.knowledge import quality_eval as qe

        root = Path(__file__).resolve().parents[1]
        cls.baselines = root / "eval" / "retrieval_corpus" / "baselines"
        corpus = json.loads((root / "eval" / "retrieval_corpus" / "v1_web_long.json").read_text(encoding="utf-8"))
        cls.fixtures = {c["id"]: qe.load_json(c["fixture"]) for c in corpus["queries"]}

    def _run(self, name: str) -> dict:
        import json

        return json.loads((self.baselines / f"{name}.json").read_text(encoding="utf-8"))

    def _results(self, name: str) -> dict:
        return {r["id"]: r for r in self._run(name)["results"]}

    def test_token_baselines_are_todays_replay_and_s43s(self) -> None:
        from core.knowledge import quality_eval as qe

        for mode in self.MODES:
            stored = self._results(f"kq_s45_web_long_token_{mode}")
            self.assertEqual(stored, self._results(f"kq_s43_web_long_token_{mode}"))
            for fid, fx in self.fixtures.items():
                with self.subTest(mode=mode, fixture=fid):
                    rep = qe.evaluate_fixture(fx, ranker="token", query_mode=mode, pool_mode="widened")
                    self.assertEqual(rep["kept_titles"], stored[fid]["kept_titles"])

    def test_the_gate_with_the_relative_rule(self) -> None:
        from collections import Counter

        want_changed = {
            "production": {
                "web_long_claude_code_api_vs_subscription", "web_mid_claim_ev_charge_full", "web_long_bg_cup_flour_grams",
                "web_long_cmp_kindle_vs_kobo", "web_long_multi_schengen_90_180", "web_long_multi_espresso_descale",
            },
            "standalone": {"web_long_bg_wifi_evening_drops", "web_long_cmp_kindle_vs_kobo"},
        }
        want_states = {
            "production": {"sufficient": 15, "partial": 2, "insufficient": 13},
            "standalone": {"sufficient": 25, "partial": 3, "insufficient": 2},
        }
        want_kept = {
            "production": {"relevant": 39, "partial": 5},
            "standalone": {"relevant": 68, "partial": 4, "irrelevant": 3},
        }
        for mode in self.MODES:
            with self.subTest(mode=mode):
                run = self._run(f"kq_s45_web_long_ce_{mode}")
                self.assertEqual((run["ranker"], run["query_mode"], run["pool_mode"], run["evaluated"], run["failures"]),
                                 ("ce", mode, "widened", 30, []))
                before = self._results(f"kq_s43_web_long_ce_{mode}")
                after = {r["id"]: r for r in run["results"]}
                self.assertEqual({cid for cid in before if before[cid] != after[cid]}, want_changed[mode])
                self.assertEqual(Counter(r["state"] for r in after.values()), want_states[mode])
                self.assertEqual(Counter(lab for r in after.values() for lab in r["kept_labels"]), want_kept[mode])
                # No abstain case changes (V166: without the names, Pellingham's short wording
                # turned sufficient on generic festival pages).
                for cid, r in after.items():
                    if "abstain" in cid:
                        self.assertEqual((r["state"], r["kept_labels"]), (before[cid]["state"], before[cid]["kept_labels"]))


if __name__ == "__main__":
    unittest.main()
