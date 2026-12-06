"""Plan S43 (D112-D115): claim-check frames (Tier 0a).

``strip_request_frames`` drops the plan's claim-check frames: a leading "I've
heard (rumors) that", "I('ve) read (somewhere) that", "someone told me (that)",
"people say (that)", "is it true that" or "apparently,", and a final "Is that
true?" and its kin (D112). Every caller gets the claim (D113): the general-web
search and gate, ``@trusted``, the scientific planner and S6's turn cleanup.

Of the 2,583 texts in the files committed under ``eval/`` (fixtures and baselines
aside), only the 8 claim-framed cases of S42's set change. S43 measured 10,075 on
the developer's machine, whose git-ignored ``eval/runs/`` and ``eval/cache/`` hold
the rest (V172); the test reads only what git tracks, so it sees the same texts
everywhere. ``kq_s43_web_long_*`` replay S42's set
with this code. The production pools were searched with the frames, so only the
gate's side of the change is measured (D115). The frame tests themselves are in
``tests/test_retrieval_query_cleanup.py``.
"""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.knowledge import quality_eval as qe  # noqa: E402
from core.retrieval_query_cleanup import has_claim_frame, strip_request_frames  # noqa: E402

EVAL = ROOT / "eval"
CORPUS = EVAL / "retrieval_corpus" / "v1_web_long.json"
BASELINES = EVAL / "retrieval_corpus" / "baselines"
# The frame each claim-framed case loses, and its trailing question if any.
FRAMES = {
    "web_long_claude_code_api_vs_subscription": ("I've heard rumors that ", ". Is that true?"),
    "web_long_claim_iphone_overnight_charging": ("I've heard that ", ""),
    "web_long_claim_cast_iron_soap": ("Someone told me that ", ""),
    "web_long_claim_germany_car_kit": ("I read somewhere that ", ""),
    "web_long_claim_heic_rename": ("Apparently, ", ""),
    "web_mid_claim_ev_charge_full": ("Is it true that ", ""),
    "web_long_abstain_pellingham_festival": ("I read that ", ""),
    "web_long_abstain_drennick_mower_slopes": ("I've heard that ", ""),
}
TEXT_KEYS = ("query", "prompt", "standalone_question", "content", "question", "text", "turn")


def _committed_eval_json() -> list[Path]:
    """The JSON files git tracks under ``eval/`` (V172: local runs and caches are ignored)."""
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z", "--", "eval"],
            cwd=ROOT,
            capture_output=True,
            check=True,
        ).stdout.decode("utf-8")
    except (OSError, subprocess.CalledProcessError) as exc:
        raise unittest.SkipTest(f"git ls-files unavailable: {exc}") from exc
    return sorted(ROOT / rel for rel in out.split("\0") if rel.endswith(".json"))


def _eval_texts() -> list[str]:
    texts: list[str] = []

    def walk(node) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if isinstance(value, str) and key in TEXT_KEYS:
                    texts.append(value)
                else:
                    walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    for path in _committed_eval_json():
        if {"fixtures", "baselines"} & set(path.relative_to(EVAL).parts):
            continue
        try:
            walk(json.loads(path.read_text(encoding="utf-8")))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    return texts


class _Set(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cases = {c["id"]: c for c in json.loads(CORPUS.read_text(encoding="utf-8"))["queries"]}
        cls.fixtures = {cid: qe.load_json(c["fixture"]) for cid, c in cls.cases.items()}

    @staticmethod
    def _run(name: str) -> dict:
        return json.loads((BASELINES / f"{name}.json").read_text(encoding="utf-8"))


class QueryTextTests(_Set):
    def test_only_s42s_claim_framed_cases_change(self) -> None:
        texts = _eval_texts()
        self.assertGreater(len(texts), 2_500)
        changed = {t for t in texts if has_claim_frame(t)}
        self.assertEqual(changed, {self.cases[cid]["query"] for cid in FRAMES})

    def test_the_claim_is_what_is_searched_and_scored(self) -> None:
        for cid, (frame, tail) in FRAMES.items():
            with self.subTest(case=cid):
                query = self.cases[cid]["query"]
                self.assertTrue(query.startswith(frame) and query.endswith(tail))
                claim = query[len(frame): len(query) - len(tail)]
                self.assertEqual(strip_request_frames(query), claim)
                fx = self.fixtures[cid]
                self.assertEqual(qe.resolved_production_query(fx), claim)
                self.assertEqual(qe.fixture_ranking_query(fx, query_mode="production"), claim)

    def test_the_pools_were_searched_with_the_frames(self) -> None:
        # D115: no re-capture; the gate's side of the change is what is measured.
        for cid in FRAMES:
            with self.subTest(case=cid):
                self.assertEqual(self.fixtures[cid]["web_arms"]["production"]["search_text"], self.cases[cid]["query"])

    def test_the_other_cases_and_the_short_wording_are_untouched(self) -> None:
        for cid, case in self.cases.items():
            with self.subTest(case=cid):
                self.assertEqual(strip_request_frames(case["standalone_question"]), case["standalone_question"].strip())
                if cid not in FRAMES:
                    self.assertEqual(strip_request_frames(case["query"]), case["query"])


class BaselineTests(_Set):
    MODES = ("production", "standalone")

    def test_token_baselines_are_todays_replay(self) -> None:
        for mode in self.MODES:
            run = self._run(f"kq_s43_web_long_token_{mode}")
            self.assertEqual((run["corpus"], run["ranker"], run["query_mode"], run["pool_mode"]),
                             ("eval/retrieval_corpus/v1_web_long.json", "token", mode, "widened"))
            stored = {r["id"]: r for r in run["results"]}
            self.assertEqual(set(stored), set(self.fixtures))
            for fid, fx in self.fixtures.items():
                with self.subTest(mode=mode, fixture=fid):
                    rep = qe.evaluate_fixture(fx, ranker="token", query_mode=mode, pool_mode="widened")
                    self.assertEqual(rep["kept_titles"], stored[fid]["kept_titles"])
                    self.assertEqual(rep["pool_size"], stored[fid]["pool_size"])
                    self.assertEqual(rep["query"], stored[fid]["query"])

    def test_only_the_eight_cases_change_from_s42(self) -> None:
        for ranker in ("ce", "token"):
            for mode in self.MODES:
                with self.subTest(ranker=ranker, mode=mode):
                    before = {r["id"]: r for r in self._run(f"kq_s42_web_long_{ranker}_{mode}")["results"]}
                    after = {r["id"]: r for r in self._run(f"kq_s43_web_long_{ranker}_{mode}")["results"]}
                    changed = {cid for cid in before if before[cid] != after[cid]}
                    self.assertEqual(changed, set(FRAMES) if mode == "production" else set())

    def test_the_gate_with_the_reranker(self) -> None:
        # ``--ranker ce --pool-mode widened``, production wording: 11 -> 13 of 26
        # answerable cases sufficient; the abstain cases still abstain.
        run = self._run("kq_s43_web_long_ce_production")
        self.assertEqual((run["ranker"], run["query_mode"], run["pool_mode"]), ("ce", "production", "widened"))
        self.assertEqual((run["evaluated"], run["failures"]), (30, []))
        results = {r["id"]: r for r in run["results"]}
        self.assertEqual(Counter(r["state"] for r in results.values()),
                         {"sufficient": 13, "partial": 4, "insufficient": 13})
        self.assertEqual(Counter(lab for r in results.values() for lab in r["kept_labels"]),
                         {"relevant": 34, "partial": 4})
        agg = run["aggregates"]["all"]["all"]
        self.assertAlmostEqual(agg["relevant_recall"], 0.467, places=3)
        self.assertEqual(agg["irrelevant_kept_rate"], 0.0)
        before = {r["id"]: r for r in self._run("kq_s42_web_long_ce_production")["results"]}
        moved = {cid: (before[cid]["state"], results[cid]["state"], results[cid]["kept_labels"])
                 for cid in FRAMES if before[cid]["state"] != results[cid]["state"]}
        self.assertEqual(moved, {
            "web_long_claude_code_api_vs_subscription": ("insufficient", "sufficient", ["partial", "relevant"]),
            "web_mid_claim_ev_charge_full": ("partial", "sufficient", ["relevant", "relevant"]),
        })
        for cid in ("web_long_abstain_pellingham_festival", "web_long_abstain_drennick_mower_slopes"):
            self.assertEqual((results[cid]["state"], results[cid]["kept_labels"]), ("insufficient", []))


if __name__ == "__main__":
    unittest.main()
