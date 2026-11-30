"""Plan S37: replays of the non-English library and memory captures, and the findings they record.

The multilingual corpus (``eval/library_memory_corpus/v1_multilingual.json``)
was captured on all three embedders at each one's S33 clock
(``eval/fixtures/library_memory/multilingual``). Its cross-encoder scores
were recorded for the 8 questions the reranker takes; the other 32 are
recorded as skipped (``non_english``), and production keeps the floors for
them.

Baselines: ``lm_s37_ml_*`` (the floors) and ``lm_s37_ml_gated_*`` (S35's
gate, today's behaviour) in ``eval/library_memory_corpus/baselines``.
"""

from __future__ import annotations

import json
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.knowledge import library_memory_eval as lme  # noqa: E402
from core.knowledge.ranking import rerank  # noqa: E402

MODES = ("balanced", "fast", "power")
LM_CORPUS = ROOT / "eval" / "library_memory_corpus" / "v1_multilingual.json"
CAPTURE_DIR = ROOT / "eval" / "fixtures" / "library_memory" / "multilingual"
BASELINE_DIR = ROOT / "eval" / "library_memory_corpus" / "baselines"
FLOORS_BASELINE = "lm_s37_ml"
GATED_BASELINE = "lm_s37_ml_gated"


def _baseline(stage: str, mode: str) -> dict:
    return lme.load_json(BASELINE_DIR / f"{stage}_{mode}.json")


class TestMultilingualReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.corpus = lme.load_corpus(LM_CORPUS)
        cls.captures = {m: lme.load_json(CAPTURE_DIR / f"captured_{m}.json") for m in MODES}
        cls.recorded = lme.load_json(CAPTURE_DIR / "rerank_scores.json")
        cls.s33_captures = {
            m: lme.load_json(ROOT / "eval" / "fixtures" / "library_memory" / f"captured_{m}.json") for m in MODES
        }

    def test_captures_match_corpus_and_floors(self) -> None:
        from mcp.memory_tool import MIN_SEMANTIC_SCORE, SOFT_DISTANCE_CUTOFF
        from mcp.rag_tool import MIN_RAG_SEMANTIC_SCORE

        fingerprint = lme.corpus_fingerprint(LM_CORPUS)
        for mode, cap in self.captures.items():
            with self.subTest(mode=mode):
                self.assertEqual(cap["schema"], lme.CAPTURE_SCHEMA)
                self.assertEqual(cap["embedding_mode"], mode)
                self.assertEqual(cap["corpus_fingerprint"], fingerprint, "corpus changed: re-capture")
                self.assertEqual(
                    cap["floors"],
                    {
                        "MIN_RAG_SEMANTIC_SCORE": MIN_RAG_SEMANTIC_SCORE,
                        "MIN_SEMANTIC_SCORE": MIN_SEMANTIC_SCORE,
                        "SOFT_DISTANCE_CUTOFF": SOFT_DISTANCE_CUTOFF,
                    },
                )
                self.assertEqual(cap["library_tool_top_k"], lme.library_tool_top_k())
                self.assertEqual(set(cap["cases"]), {c["id"] for c in self.corpus["cases"]})
                self.assertEqual(sorted(cap["stores"]), sorted(self.corpus["stores"]))

    def test_captured_at_each_embedders_s33_clock(self) -> None:
        for mode, cap in self.captures.items():
            with self.subTest(mode=mode):
                self.assertEqual(cap["captured_now"], self.s33_captures[mode]["captured_now"])

    def test_replay_reproduces_what_production_kept(self) -> None:
        for mode, cap in self.captures.items():
            for case in self.corpus["cases"]:
                for run in lme.case_runs(case):
                    with self.subTest(mode=mode, case=case["id"], run=run):
                        self.assertEqual(
                            lme.replay_run(cap, case, run),
                            cap["cases"][case["id"]]["runs"][run]["kept"],
                        )

    def test_floors_baseline_is_todays_replay(self) -> None:
        for mode, cap in self.captures.items():
            with self.subTest(mode=mode):
                baseline = _baseline(FLOORS_BASELINE, mode)
                report = json.loads(json.dumps(lme.build_report(cap, self.corpus, stage=baseline["stage"])))
                self.assertEqual(report, baseline)

    def test_gated_baseline_is_todays_replay(self) -> None:
        for mode, cap in self.captures.items():
            with self.subTest(mode=mode):
                baseline = _baseline(GATED_BASELINE, mode)
                report = lme.build_report(cap, self.corpus, stage=baseline["stage"], rerank_scores=self.recorded)
                self.assertEqual(json.loads(json.dumps(report)), baseline)

    def test_recorded_scores_cover_the_questions_the_reranker_takes(self) -> None:
        self.assertEqual(self.recorded["corpus_fingerprint"], lme.corpus_fingerprint(LM_CORPUS))
        self.assertEqual(self.recorded["model"], rerank.RERANKER_MODEL_ID)
        questions = {c["query"] for c in self.corpus["cases"]}
        self.assertEqual(set(self.recorded["scores"]) | set(self.recorded["skipped"]), questions)
        self.assertEqual(set(self.recorded["skipped"].values()), {rerank.SKIP_NON_ENGLISH})
        for question in questions:
            with self.subTest(question=question):
                self.assertEqual(question in self.recorded["scores"], rerank.is_probably_english(question))

    def test_skipped_questions_keep_the_floors(self) -> None:
        skipped = set(self.recorded["skipped"])
        for mode in MODES:
            floors = {(r["id"], r["run"]): r for r in _baseline(FLOORS_BASELINE, mode)["cases"]}
            for row in _baseline(GATED_BASELINE, mode)["cases"]:
                if row["search_text"] not in skipped:
                    continue
                with self.subTest(mode=mode, case=row["id"], run=row["run"]):
                    self.assertEqual(row["kept"], floors[(row["id"], row["run"])]["kept"])
                    if row["run"] in lme.GATED_RUNS:
                        self.assertEqual(row["sufficiency"], "unscored")


class TestS37Findings(unittest.TestCase):
    """The S37 findings, as recorded in the S37 baselines."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.corpus = lme.load_corpus(LM_CORPUS)
        cls.cases = {c["id"]: c for c in cls.corpus["cases"]}
        cls.gated = {m: _baseline(GATED_BASELINE, m)["cases"] for m in MODES}

    def test_language_check_takes_danish_for_english(self) -> None:
        taken = Counter(c["language"] for c in self.corpus["cases"] if rerank.is_probably_english(c["query"]))
        self.assertEqual(dict(taken), {"da": 7, "de": 1})

    def test_cross_lingual_questions_find_nothing(self) -> None:
        for mode, rows in self.gated.items():
            for row in rows:
                if not self.cases[row["id"]]["cross_lingual"]:
                    continue
                with self.subTest(mode=mode, case=row["id"], run=row["run"]):
                    self.assertEqual(row["relevant_recall"], 0.0)

    def test_chinese_gets_no_full_text_rows(self) -> None:
        for mode, rows in self.gated.items():
            zh = [r for r in rows if self.cases[r["id"]]["language"] == "zh"]
            others = [r for r in rows if self.cases[r["id"]]["language"] != "zh"]
            with self.subTest(mode=mode):
                self.assertEqual(len(zh), 14)
                self.assertEqual(sum(r["fts_rows"] for r in zh), 0)
                self.assertGreater(sum(r["fts_rows"] for r in others), 0)


KQ_CORPUS = ROOT / "eval" / "retrieval_corpus" / "v1_multilingual.json"
KQ_BASELINES = ROOT / "eval" / "retrieval_corpus" / "baselines"


class TestKnowledgeFixtures(unittest.TestCase):
    """The 20 web and scholarly cases, captured live on 2026-11-29 and labelled blind (D3)."""

    @classmethod
    def setUpClass(cls) -> None:
        from core.knowledge import quality_eval as qe

        cls.qe = qe
        cls.entries = json.loads(KQ_CORPUS.read_text(encoding="utf-8"))["queries"]
        cls.fixtures = {e["id"]: qe.load_json(e["fixture"]) for e in cls.entries}

    def test_every_fixture_is_valid_and_labelled(self) -> None:
        self.assertEqual(len(self.fixtures), 20)
        for cid, fx in self.fixtures.items():
            with self.subTest(case=cid):
                self.assertEqual(self.qe.validate_fixture(fx), [])
                self.assertTrue(fx["candidates"])
                self.assertEqual({c["label_source"] for c in fx["candidates"]}, {"model"})
                self.assertTrue({c["label"] for c in fx["candidates"]} <= {"relevant", "partial", "irrelevant"})

    def test_web_captures_came_from_duckduckgo(self) -> None:
        for entry in self.entries:
            if entry["path"] != "general_web":
                continue
            fx = self.fixtures[entry["id"]]
            with self.subTest(case=entry["id"]):
                self.assertEqual(fx["discovery_provider"], {"production": "duckduckgo"})
                self.assertNotIn("capture_degraded", fx)

    def test_token_baseline_is_todays_replay_outside_chinese(self) -> None:
        # S39 (D79) gave Chinese questions lexical tokens; every other case
        # replays as S37 recorded it (tests/test_s39_multilingual_gate.py
        # checks the S39 baseline, Chinese included).
        base = json.loads((KQ_BASELINES / "kq_s37_ml_token_production.json").read_text(encoding="utf-8"))
        stored = {r["id"]: r for r in base["results"]}
        self.assertEqual(set(stored), set(self.fixtures))
        for entry in self.entries:
            if entry["language"] == "zh":
                continue
            with self.subTest(case=entry["id"]):
                rep = self.qe.evaluate_fixture(self.fixtures[entry["id"]], ranker="token", query_mode="production")
                want = stored[entry["id"]]
                self.assertEqual(rep["kept_titles"], want["kept_titles"])
                self.assertEqual(rep["pool_size"], want["pool_size"])
                self.assertEqual(rep["relevant_in_pool"], want["relevant_in_pool"])

    def test_chinese_questions_kept_nothing(self) -> None:
        # S37's finding, as recorded: the fallback rankings scored ASCII word
        # overlap, and a Chinese question had none (V114; fixed in S39, D79).
        base = json.loads((KQ_BASELINES / "kq_s37_ml_token_production.json").read_text(encoding="utf-8"))
        stored = {r["id"]: r for r in base["results"]}
        for entry in self.entries:
            if entry["language"] != "zh":
                continue
            with self.subTest(case=entry["id"]):
                self.assertEqual(stored[entry["id"]]["kept_count"], 0)
                self.assertGreater(stored[entry["id"]]["pool_size"], 0)


if __name__ == "__main__":
    unittest.main()
