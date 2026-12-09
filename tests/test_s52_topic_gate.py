"""Plan S52 (D131, D133): the scientific gate judges the question's topic as well as the sentence.

``core/knowledge/ranking/topic_gate.py`` builds the topic wording (acronyms the
pool defines expanded) and the guard; ``pipeline_scientific._rank_candidates_gated``
scores each row with the higher of the whole question's and the topic's score,
for English questions MiniLM-L-6 scores. The offline fit's numbers (§6 S52,
Progress) are pinned on the committed ``kq_s52_*`` baselines. No test makes a
live call.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.knowledge import pipeline_scientific as ps  # noqa: E402
from core.knowledge import quality_eval as qe  # noqa: E402
from core.knowledge.ranking import rerank  # noqa: E402
from core.knowledge.ranking import topic_gate as tg  # noqa: E402
from core.knowledge.ranking.rerank import set_reranker_scorer_for_tests  # noqa: E402
from core.knowledge.spelling import spelling_available  # noqa: E402
from core.knowledge.types import RetrievalBudget, RetrievalContext  # noqa: E402

BASELINES = ROOT / "eval" / "retrieval_corpus" / "baselines"
WORD_LIST = unittest.skipUnless(spelling_available(), "pyspellchecker's word list is not installed")

LAZY_EYE = "Do the latest treatments for a lazy eye still work in older children and adults, or only in toddlers?"
RCV = "Does switching to RCV for city elections make campaigns less negative and help moderate candidates win?"
INVENTED = "Has the zorblaxine trial for migraine shown fewer headache days each month?"


def _row(title: str, snippet: str = "", url: str | None = None) -> dict:
    return {
        "title": title,
        "snippet": snippet,
        "url": url or f"https://example.org/{abs(hash(title))}",
        "adapter": "openalex",
        "year": 2023,
    }


def _scorer(whole: str, *, topic_hits: tuple[str, ...], whole_score: float = -2.0):
    """Every row scores ``whole_score`` under ``whole``; under any other wording, rows
    naming one of ``topic_hits`` score 3.0 and the rest -5.0."""

    def score(question: str, docs: list[str]) -> list[float]:
        if question == whole:
            return [whole_score] * len(docs)
        return [3.0 if any(h in d.lower() for h in topic_hits) else -5.0 for d in docs]

    return score


@WORD_LIST
class TopicWordingTests(unittest.TestCase):
    def test_the_topic_without_the_questions_shape(self) -> None:
        wording = tg.topic_wording(LAZY_EYE, [])
        self.assertIsNotNone(wording)
        self.assertIn("lazy eye", wording.wording)
        self.assertNotIn("Do the", wording.wording)
        self.assertEqual(wording.long_forms, {})

    def test_acronyms_the_pool_defines_are_expanded(self) -> None:
        rows = [
            _row("Ranked-choice voting (RCV) and campaign civility"),
            _row("Effects of ranked choice voting (RCV) in US cities"),
            _row("Instant runoff", "Ranked-choice voting (RCV) in Maine"),
        ]
        wording = tg.topic_wording(RCV, rows)
        self.assertIn("RCV (Ranked-choice voting)", wording.wording)
        self.assertEqual(wording.long_forms, {"RCV": "Ranked-choice voting"})
        self.assertIn("RCV", wording.guard_words)

    def test_unknown_subject_words_are_guard_words(self) -> None:
        wording = tg.topic_wording(INVENTED, [])
        self.assertIn("zorblaxine", wording.guard_words)

    def test_no_word_list_no_topic(self) -> None:
        with patch("core.knowledge.spelling.english_word_count", return_value=None):
            self.assertIsNone(tg.topic_wording(LAZY_EYE, []))


class GuardTests(unittest.TestCase):
    WORDING = tg.TopicWording(
        wording="switching RCV (ranked-choice voting) city elections",
        long_forms={"RCV": "ranked-choice voting"},
        guard_words=("RCV",),
    )

    def test_a_row_naming_the_word_passes(self) -> None:
        self.assertTrue(tg.row_names_guard_words(_row("RCV in New York City"), self.WORDING))

    def test_the_long_form_counts_in_any_spelling(self) -> None:
        self.assertTrue(tg.row_names_guard_words(_row("Ranked choice voting and civility"), self.WORDING))

    def test_a_row_without_it_fails(self) -> None:
        self.assertFalse(tg.row_names_guard_words(_row("Negative campaigning in city elections"), self.WORDING))

    def test_the_title_and_snippet_are_read(self) -> None:
        self.assertTrue(tg.row_names_guard_words(_row("City elections", "Under RCV, ..."), self.WORDING))


class CombineTests(unittest.TestCase):
    WORDING = tg.TopicWording(wording="topic", guard_words=("Zorblax",))

    def test_the_higher_score_wins(self) -> None:
        rows = [_row("Zorblax a"), _row("b"), _row("c")]
        out = tg.combine_scores(rows, [1.0, 2.5, -3.0], [2.0, 1.0, -1.0], self.WORDING, keep=0.0)
        self.assertEqual(out.scores, (2.0, 2.5, -1.0))
        self.assertEqual((out.passed_by_topic, out.guarded), (0, 0))

    def test_a_row_passing_only_under_the_topic_must_name_the_guard_words(self) -> None:
        rows = [_row("Zorblax trial"), _row("A generic trial")]
        out = tg.combine_scores(rows, [-1.0, -1.0], [2.0, 2.0], self.WORDING, keep=0.0)
        self.assertEqual(out.scores, (2.0, -1.0))
        self.assertEqual((out.passed_by_topic, out.guarded), (1, 1))

    def test_no_guard_words_no_guard(self) -> None:
        wording = tg.TopicWording(wording="topic")
        out = tg.combine_scores([_row("x")], [-1.0], [0.5], wording, keep=0.0)
        self.assertEqual(out.scores, (0.5,))


@WORD_LIST
class GateTests(unittest.TestCase):
    """The pipeline's gate with an injected scorer."""

    def tearDown(self) -> None:
        set_reranker_scorer_for_tests(None)

    def _gate(self, question: str, rows: list[dict]):
        ctx = RetrievalContext(query=question, semantic_query=question, budget=RetrievalBudget(max_results=3))
        return ps._rank_candidates_gated([dict(r) for r in rows], ctx=ctx, max_results=3, question=question)

    def test_a_row_the_topic_finds_is_kept(self) -> None:
        set_reranker_scorer_for_tests(_scorer(LAZY_EYE, topic_hits=("amblyopia", "lazy eye")))
        rows = [_row("Amblyopia treatment in older children", "lazy eye therapy"), _row("Pedestrian safety")]
        ranking = self._gate(LAZY_EYE, rows)
        self.assertEqual([r["title"] for r in ranking.kept], ["Amblyopia treatment in older children"])
        self.assertEqual(ranking.kept[0]["_rerank_score"], 3.0)
        diag = ranking.rerank_diag["topic_gate"]
        self.assertEqual((diag["passed_by_topic"], diag["guarded"]), (1, 0))
        self.assertIn("lazy eye", diag["wording"])
        json.dumps(ranking.rerank_diag)  # trace-serialisable

    def test_the_guard_keeps_an_invented_subjects_generic_rows_out(self) -> None:
        set_reranker_scorer_for_tests(_scorer(INVENTED, topic_hits=("migraine",)))
        rows = [_row("Migraine prevention trial", "fewer headache days"), _row("Topiramate for migraine")]
        ranking = self._gate(INVENTED, rows)
        self.assertEqual(ranking.kept, [])
        self.assertEqual(ranking.sufficiency.state.value, "insufficient")
        self.assertEqual(ranking.rerank_diag["topic_gate"]["guarded"], 2)

    def test_whole_question_scores_stand_without_a_word_list(self) -> None:
        set_reranker_scorer_for_tests(_scorer(LAZY_EYE, topic_hits=("amblyopia",)))
        with patch("core.knowledge.spelling.english_word_count", return_value=None):
            ranking = self._gate(LAZY_EYE, [_row("Amblyopia treatment")])
        self.assertEqual(ranking.kept, [])
        self.assertNotIn("topic_gate", ranking.rerank_diag)

    def test_a_failed_topic_scoring_keeps_todays_scores(self) -> None:
        set_reranker_scorer_for_tests(_scorer(LAZY_EYE, topic_hits=("amblyopia",)))
        real = rerank.rerank_rows

        def first_call_only(question, rows, **kwargs):
            return real(question, rows, **kwargs) if question == LAZY_EYE else None

        with patch.object(rerank, "rerank_rows", side_effect=first_call_only):
            ranking = self._gate(LAZY_EYE, [_row("Amblyopia treatment")])
        self.assertEqual(ranking.kept, [])
        self.assertEqual(ranking.rerank_diag["topic_gate"]["skipped"], rerank.SKIP_ERROR)

    def test_only_english_questions_minilm_scores_get_a_topic(self) -> None:
        result = SimpleNamespace(scores=(-1.0,), model=rerank.MODEL_MULTILINGUAL)
        diag: dict = {}
        rows = [_row("Amblyopia")]
        self.assertEqual(ps._with_topic_scores(LAZY_EYE, rows, rows, result, cap=40, keep=0.0, diag=diag), (-1.0,))
        result = SimpleNamespace(scores=(-1.0,), model=rerank.MODEL_ENGLISH)
        with patch.object(rerank, "needs_multilingual", return_value=True):
            self.assertEqual(ps._with_topic_scores(LAZY_EYE, rows, rows, result, cap=40, keep=0.0, diag=diag),
                             (-1.0,))
        self.assertEqual(diag, {})


class ModelOptionTests(unittest.TestCase):
    """V195: a keyword wording is scored with the model the question chose."""

    def tearDown(self) -> None:
        set_reranker_scorer_for_tests(None)

    def test_the_model_option_skips_the_language_check(self) -> None:
        set_reranker_scorer_for_tests(lambda q, docs: [1.0] * len(docs))
        wording = "standard care plantar fasciitis"
        self.assertFalse(rerank.is_probably_english(wording))
        self.assertIsNone(rerank.rerank_texts(wording, ["a"]))
        result = rerank.rerank_texts(wording, ["a", "b"], model=rerank.MODEL_ENGLISH)
        self.assertEqual(result.scores, (1.0, 1.0))
        rows = rerank.rerank_rows(wording, [{"title": "a"}], model=rerank.MODEL_ENGLISH)
        self.assertEqual(rows.scores, (1.0,))

    def test_an_unavailable_or_unknown_model_scores_nothing(self) -> None:
        set_reranker_scorer_for_tests(lambda q, docs: [1.0] * len(docs))
        self.assertIsNone(rerank.rerank_texts("x y", ["a"], model=rerank.MODEL_MULTILINGUAL))
        self.assertIsNone(rerank.rerank_texts("x y", ["a"], model="other"))


def _results(name: str) -> dict[str, dict]:
    run = json.loads((BASELINES / f"{name}.json").read_text(encoding="utf-8"))
    return {r["fixture_id"]: r for r in run["results"]}


class BaselineTests(unittest.TestCase):
    """The committed ``kq_s52_*`` runs (S52's A as wired) against the runs before it."""

    def test_the_long_set_as_the_offline_fit(self) -> None:
        now = _results("kq_s52_evidence_long_ce_production")
        before = _results("kq_s49_evidence_long_ce_production")
        answerable = [k for k, r in now.items() if r["category"] != "abstain"]
        states = [now[k]["state"] for k in answerable]
        self.assertEqual((states.count("sufficient"), states.count("partial"), states.count("insufficient")),
                         (7, 7, 16))
        before_states = [before[k]["state"] for k in answerable]
        self.assertEqual(before_states.count("sufficient"), 1)
        for key, run in now.items():
            if run["category"] == "abstain":
                self.assertEqual(run["state"], "insufficient", key)
                self.assertEqual(run["kept_labels"], [], key)
            self.assertGreaterEqual(run["kept_labels"].count("relevant"),
                                    before[key]["kept_labels"].count("relevant"), key)
        kept = [label for k in answerable for label in now[k]["kept_labels"]]
        self.assertEqual((kept.count("relevant"), kept.count("partial"), kept.count("irrelevant")), (7, 12, 11))

    def test_the_short_set_holds(self) -> None:
        now = _results("kq_s52_ce_production")
        before = _results("kq_s25_ce_production")
        self.assertEqual(set(now), set(before))
        changed = {k for k in now if (now[k]["state"], now[k]["kept_labels"]) != (before[k]["state"], before[k]["kept_labels"])}
        self.assertEqual(changed, {"sci_phys_dark_matter", "kq_no_good_sources", "s13_phys_ligo_detection"})
        for key in now:
            self.assertEqual(now[key]["state"], before[key]["state"], key)
            self.assertGreaterEqual(now[key]["kept_labels"].count("relevant"),
                                    before[key]["kept_labels"].count("relevant"), key)
        # The no-good-sources case keeps one partial row more, still partial.
        self.assertEqual(sorted(now["kq_no_good_sources"]["kept_labels"]), ["irrelevant", "partial", "partial"])

    def test_no_local_paths_in_the_baselines(self) -> None:
        for name in ("kq_s52_ce_production", "kq_s52_ce_standalone",
                     "kq_s52_evidence_long_ce_production", "kq_s52_evidence_long_ce_standalone"):
            text = (BASELINES / f"{name}.json").read_text(encoding="utf-8")
            self.assertNotIn("/home/", text, name)
            self.assertNotIn("\\\\Users\\\\", text, name)


@pytest.mark.real_reranker
@WORD_LIST
@unittest.skipUnless(rerank.reranker_available(), "the reranker is not on disk")
class RealGateTests(unittest.TestCase):
    """The real reranker reproduces the committed long-set baseline (states and kept labels)."""

    def test_the_long_set_replays_as_committed(self) -> None:
        set_reranker_scorer_for_tests(None)
        committed = _results("kq_s52_evidence_long_ce_production")
        ranker = qe.get_fixture_ranker("ce")
        corpus = json.loads((ROOT / "eval" / "retrieval_corpus" / "v1_evidence_long.json").read_text(encoding="utf-8"))
        with patch("core.app_settings.get_knowledge_reranker_enabled", return_value=True):
            for entry in corpus["queries"]:
                fixture = qe.load_json(entry["fixture"])
                report = qe.evaluate_fixture(fixture, ranker=ranker, query_mode="production", pool_mode="widened")
                want = committed[entry["id"]]
                self.assertEqual((report["state"], list(report["kept_labels"])),
                                 (want["state"], want["kept_labels"]), entry["id"])


if __name__ == "__main__":
    unittest.main()
