"""Plan S24 (D80–D83): the committed recapture of the ``sufficient`` scientific cases.

On 2026-11-30 the 27 scientific cases that ``kq_s23_ce_production`` calls
``sufficient`` were recaptured once each with the shipped scientific search
(``scientific_search_plan``: production's routes, collector and deadlines, no
OpenAlex key). The recapture is stored beside the first capture as stage S24
and is the default replay pool since then (D81). Its new pool rows were
labelled blind (D3); a 40-row check against old labels agreed on 37.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.knowledge import quality_eval as qe  # noqa: E402

CORPUS = "eval/retrieval_corpus/v1_knowledge_quality.json"
BASELINES = ROOT / "eval" / "retrieval_corpus" / "baselines"
# Adapters whose searches missed Balanced's 5 s per-adapter timeout; their rows
# stay out of the default pool (production discards them).
_LATE = {
    "kq_ace_hf_single": ["europe_pmc"],
    "s13_chem_her_catalysts": ["pubchem", "chembl", "chemrxiv"],
    "s13_qt_trial_registry_psilocybin": ["europe_pmc"],
    "s13_trial_dapa_hf": ["europe_pmc"],
    "s13_trial_emperor_reduced": ["europe_pmc"],
    "s13_trial_paradigm_hf": ["europe_pmc"],
}


def _relevant(fx: dict, as_of: str | None) -> int:
    pool = qe.fixture_pool(fx, query_mode="production", pool_mode="widened", as_of=as_of)
    return sum(1 for row in pool if qe.candidate_gain(row) == 2)


class RecapturedFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        corpus = qe.load_json(CORPUS)
        cls.entries = [e for e in corpus["queries"] if e.get("fixture")]
        cls.fixtures = {e["id"]: qe.load_json(e["fixture"]) for e in cls.entries}
        cls.recaptured = {fid: fx for fid, fx in cls.fixtures.items() if fx.get("recaptures")}

    def test_the_recaptured_cases_are_s23s_sufficient_scientific_cases(self) -> None:
        run = json.loads((BASELINES / "kq_s23_ce_production.json").read_text(encoding="utf-8"))
        chosen = {
            r["id"] for r in run["results"] if r.get("path") == "scientific_evidence" and r.get("state") == "sufficient"
        }
        self.assertEqual(len(chosen), 27)
        self.assertEqual(set(self.recaptured), chosen)
        for fid, fx in self.recaptured.items():
            self.assertEqual(set(fx["recaptures"]), {"S24"}, fid)

    def test_each_recapture_sent_the_keyless_shipped_searches(self) -> None:
        # Without an OpenAlex key the raw wording is never sent (D8), and none of
        # the 27 questions has a spelling correction (D6): one search per routed
        # adapter, OpenAlex once per case, 27 OpenAlex searches in all.
        for fid, fx in self.recaptured.items():
            with self.subTest(fixture=fid):
                rec = fx["recaptures"]["S24"]
                self.assertEqual(
                    (rec["variant"], rec["capture_profile"], rec["per_adapter"], rec["late_searches_finished"]),
                    ("production", "balanced", 3, True),
                )
                self.assertEqual(rec["spelling_corrections"], [])
                self.assertEqual([t["adapter"] for t in rec["tasks"]], list(rec["route"]))
                self.assertEqual({t["variant"] for t in rec["tasks"]}, {"primary"})
                self.assertEqual([t["adapter"] for t in rec["tasks"]].count("openalex"), 1)
                for skip in rec["adapter_skips"]:
                    self.assertEqual(skip["reason"], "no_key")
                    self.assertIn(skip["adapter"], {"nice", "epo_espacenet"})

    def test_no_host_answered_429(self) -> None:
        for fid, fx in self.recaptured.items():
            for host, stats in fx["recaptures"]["S24"]["http_summary"]["by_host"].items():
                self.assertEqual(stats.get("429", 0), 0, (fid, host))

    def test_late_searches_and_their_rows_stay_out_of_the_pool(self) -> None:
        late = {}
        for fid, fx in self.recaptured.items():
            adapters = [t["adapter"] for t in fx["recaptures"]["S24"]["tasks"] if t.get("late")]
            if adapters:
                late[fid] = adapters
            pool = qe.fixture_pool(fx, query_mode="production", pool_mode="widened")
            for row in pool:
                hits = [h for h in row.get("retrieved") or [] if h.get("recapture") == "S24"]
                self.assertTrue(any(not h.get("late") for h in hits), (fid, row.get("title")))
        self.assertEqual(late, _LATE)

    def test_todays_pools_are_labelled(self) -> None:
        for fid, fx in self.recaptured.items():
            for query_mode in ("production", "standalone"):
                for pool_mode in ("production", "widened"):
                    pool = qe.fixture_pool(fx, query_mode=query_mode, pool_mode=pool_mode)
                    unlabelled = [r.get("title") for r in pool if qe.candidate_gain(r) is None]
                    self.assertEqual(unlabelled, [], (fid, query_mode, pool_mode))

    def test_relevant_rows_in_the_pool_before_and_after_s24(self) -> None:
        # D82: the target is judged on the 14 cases S2 captured before S8
        # (27 -> at least 32); the 13 S13 cases, captured after S8, are the
        # drift control.
        counts = {}
        for group in ("S2", "S13"):
            ids = [fid for fid in self.recaptured if fid.startswith("s13_") == (group == "S13")]
            counts[group] = tuple(sum(_relevant(self.recaptured[i], as_of) for i in ids) for as_of in (None, "S23", "S24"))
            counts[group + " cases"] = len(ids)
        self.assertEqual(
            counts,
            {"S2": (27, 27, 39), "S2 cases": 14, "S13": (19, 22, 22), "S13 cases": 13},
        )

    def test_s24_token_baselines_are_the_replay_as_of_s24(self) -> None:
        # S24's pools are still today's; S25's trusted split (V146, D97) is
        # off, as it was for every run before S25.
        for mode in ("production", "standalone"):
            with self.subTest(mode=mode):
                base = json.loads((BASELINES / f"kq_s24_token_{mode}.json").read_text(encoding="utf-8"))
                stored = {r["id"]: r for r in base["results"]}
                self.assertEqual(len(stored), len(self.entries))
                for entry in self.entries:
                    rep = qe.evaluate_fixture(
                        self.fixtures[entry["id"]], ranker="token", query_mode=mode, adapter_by_hit=False
                    )
                    want = stored[entry["id"]]
                    self.assertNotIn("replay_adapter_by_hit", want)
                    self.assertEqual(rep["kept_titles"], want["kept_titles"], entry["id"])
                    self.assertEqual(rep["pool_size"], want["pool_size"], entry["id"])
                    self.assertEqual(want["pool_refresh"], "S24")

    def test_fixtures_that_were_not_recaptured_keep_s23s_pools(self) -> None:
        run = json.loads((BASELINES / "kq_s24_ce_production.json").read_text(encoding="utf-8"))
        before = json.loads((BASELINES / "kq_s23_ce_production.json").read_text(encoding="utf-8"))
        old = {r["id"]: r for r in before["results"]}
        for rep in run["results"]:
            if rep["id"] in self.recaptured:
                continue
            with self.subTest(fixture=rep["id"]):
                self.assertEqual(rep["pool_size"], old[rep["id"]]["pool_size"])
                self.assertEqual(rep["kept_titles"], old[rep["id"]]["kept_titles"])


if __name__ == "__main__":
    unittest.main()
