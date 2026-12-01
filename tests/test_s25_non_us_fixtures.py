"""Plan S25 (V145, V147; D93-D97): the five non-US ``@trusted`` fixtures, both DuckDuckGo arms.

Captured live on 2026-12-01 with ``tools/capture_knowledge_fixture.py
--trusted-arms`` under a scratch home: production's own searches
(``trusted_search_plan``), the Wikipedia API once per case and DuckDuckGo
twice, scoped (``site:wikipedia.org OR site:gov OR site:int OR site:edu``, D19)
and unscoped. Every row was labelled blind (D3) by the model, with the S2
rubric and D94's rule: another country's rule or figure is irrelevant.
``kq_s25_tnu_*`` hold the replays, per arm, and ``fallback``: production since
D98, scoped and then unscoped when the reranker found the scoped rows not
sufficient. No test here makes a live call.
"""

from __future__ import annotations

import json
import re
import sys
import unittest
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.knowledge import quality_eval as qe  # noqa: E402
from core.knowledge.ranking.authority import is_allowlisted_url  # noqa: E402

CORPUS = "eval/retrieval_corpus/v1_trusted_non_us.json"
BASELINES = ROOT / "eval" / "retrieval_corpus" / "baselines"
SCOPED_PREFIX = "site:wikipedia.org OR site:gov OR site:int OR site:edu "
ARMS = ("scoped", "unscoped")
REPLAY_ARMS = (*ARMS, "fallback")
# (relevant, partial, irrelevant) per fixture, every candidate of both arms and Wikipedia.
LABELS = {
    "tnu_nhs_alcohol_units": (9, 2, 9),
    "tnu_govuk_state_pension_age": (7, 4, 7),
    "tnu_europa_roaming": (8, 1, 9),
    "tnu_abs_population": (7, 10, 2),
    "tnu_canada_parental_benefits": (6, 5, 9),
}


def _epoch(stamp: str) -> float:
    return datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp()


def _host(url: str) -> str:
    return (urlparse(url).hostname or "").lower()


class _Fixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        corpus = qe.load_json(CORPUS)
        cls.entries = corpus["queries"]
        cls.fixtures = {e["id"]: qe.load_json(e["fixture"]) for e in cls.entries}

    def _serp(self, fid: str, arm: str) -> list[dict]:
        """The arm's DuckDuckGo rows within production's depth (6), in rank order."""
        fx = self.fixtures[fid]
        depth = fx["production_depth"]["duckduckgo"]
        hits = [
            (h["rank"], c)
            for c in fx["candidates"]
            for h in c["retrieved"]
            if h["adapter"] == "duckduckgo" and h.get("arm") == arm and h["rank"] < depth
        ]
        return [c for _, c in sorted(hits, key=lambda t: t[0])]


class CaptureTests(_Fixtures):
    def test_every_fixture_holds_both_arms_of_productions_searches(self) -> None:
        self.assertEqual(list(self.fixtures), list(LABELS))
        for entry in self.entries:
            fx = self.fixtures[entry["id"]]
            with self.subTest(fixture=entry["id"]):
                self.assertEqual(qe.validate_fixture(fx), [])
                self.assertEqual(fx["path"], "trusted_knowledge")
                self.assertEqual(fx["production_depth"], {"wikipedia_api": 2, "duckduckgo": 6})
                self.assertEqual(fx["default_arm"], "fallback")  # production's order (D98)
                self.assertEqual(set(fx["discovery_arms"]), set(ARMS))
                for arm, search in fx["discovery_arms"].items():
                    self.assertEqual(
                        (search["provider"], search["outcome"], search["http_status"], search["rows"]),
                        ("duckduckgo", "serp_success", 200, 8),
                        arm,
                    )
                self.assertEqual(fx["discovery_arms"]["scoped"]["search_text"], SCOPED_PREFIX + entry["query"])
                self.assertEqual(fx["discovery_arms"]["unscoped"]["search_text"], entry["query"])
                self.assertEqual(fx["discovery_arms"]["unscoped"]["site_scope"], [])

    def test_wikipedia_was_searched_once_per_case(self) -> None:
        for fid, fx in self.fixtures.items():
            with self.subTest(fixture=fid):
                self.assertEqual((fx["wikipedia_search"]["rows"], fx["wikipedia_search"]["max_results"]), (5, 6))
                ranks = sorted(h["rank"] for c in fx["candidates"] for h in c["retrieved"]
                               if h["adapter"] == "wikipedia_api")
                self.assertEqual(ranks, [0, 1, 2, 3, 4])
                self.assertTrue(all("arm" not in h for c in fx["candidates"] for h in c["retrieved"]
                                    if h["adapter"] == "wikipedia_api"))

    def test_the_searches_kept_their_pause_and_the_one_challenge_is_recorded(self) -> None:
        attempts = sorted(
            (a["searched_at"], fid, a) for fid, fx in self.fixtures.items() for a in fx["discovery_attempts"]
        )
        self.assertEqual(len(attempts), 11)
        gaps = [int(_epoch(b[0]) - _epoch(a[0])) for a, b in zip(attempts, attempts[1:])]
        # The second search came 300 s after the first and was challenged (V145);
        # the capture waited out Qube's 30-minute backoff, then searched every 600 s (D96).
        self.assertEqual(gaps, [300, 1847] + [600] * 8)
        failed = [(fid, a) for _, fid, a in attempts if not a["ok"]]
        self.assertEqual(len(failed), 1)
        fid, a = failed[0]
        self.assertEqual(
            (fid, a["arm"], a["outcome"], a["http_status"], a["block_cause"], a["provider"]),
            ("tnu_nhs_alcohol_units", "unscoped", "bot_challenge", 202, "provider_challenge", "wikipedia"),
        )
        self.assertIn("marker:anomaly-modal", a["signals"])

    def test_no_local_paths_or_addresses(self) -> None:
        for entry in self.entries:
            text = (ROOT / entry["fixture"]).read_text(encoding="utf-8")
            with self.subTest(fixture=entry["id"]):
                self.assertNotIn("/home/", text)
                self.assertNotIn("/Users/", text)
                self.assertNotIn("/tmp/", text)
                emails = set(re.findall(r"[\w.+-]+@[\w-]+\.[\w.]+", text))
                self.assertLessEqual(emails, {"local@qube.app"})


class LabelTests(_Fixtures):
    def test_every_row_is_labelled_by_the_model(self) -> None:
        totals = Counter()
        for fid, fx in self.fixtures.items():
            labels = Counter(c["label"] for c in fx["candidates"])
            with self.subTest(fixture=fid):
                self.assertEqual({c.get("label_source") for c in fx["candidates"]}, {"model"})
                self.assertEqual((labels["relevant"], labels["partial"], labels["irrelevant"]), LABELS[fid])
                self.assertEqual(sum(labels.values()), len(fx["candidates"]))
            totals.update(labels)
        self.assertEqual((totals["relevant"], totals["partial"], totals["irrelevant"]), (37, 22, 36))


class ArmTests(_Fixtures):
    """What each arm's DuckDuckGo search returned within production's depth (V147)."""

    def test_the_scoped_arm_finds_no_non_us_official_page(self) -> None:
        rows = [c for fid in self.fixtures for c in self._serp(fid, "scoped")]
        self.assertEqual(len(rows), 30)
        self.assertTrue(all(is_allowlisted_url(c["url"]) for c in rows))
        hosts = [_host(c["url"]) for c in rows]
        self.assertEqual([h for h in hosts if re.search(r"\.gov\.[a-z]{2}$|\.(uk|eu|ca|au)$", h)], [])
        zones = Counter("wikipedia.org" if h.endswith("wikipedia.org") else h.rsplit(".", 1)[-1] for h in hosts)
        self.assertEqual(zones, Counter({"wikipedia.org": 13, "gov": 12, "int": 5}))
        labels = Counter(c["label"] for c in rows)
        self.assertEqual((labels["relevant"], labels["partial"], labels["irrelevant"]), (4, 12, 14))
        # Three relevant scoped rows are Wikipedia pages; the fourth a paper on the UK guideline.
        self.assertEqual(
            Counter(_host(c["url"]) for c in rows if c["label"] == "relevant"),
            Counter({"en.wikipedia.org": 3, "pmc.ncbi.nlm.nih.gov": 1}),
        )

    def test_the_unscoped_arm_finds_the_expected_sources(self) -> None:
        allowlisted = expected = 0
        labels = Counter()
        for entry in self.entries:
            rows = self._serp(entry["id"], "unscoped")
            self.assertEqual(len(rows), 6)
            allowlisted += sum(is_allowlisted_url(c["url"]) for c in rows)
            expected += sum(
                any(_host(c["url"]) == d or _host(c["url"]).endswith("." + d) for d in entry["expected_sources"])
                for c in rows
            )
            labels.update(c["label"] for c in rows)
        self.assertEqual((allowlisted, expected), (16, 12))
        self.assertEqual((labels["relevant"], labels["partial"], labels["irrelevant"]), (26, 4, 0))

    def test_rows_the_replay_split_moves(self) -> None:
        # V146: pool rows Wikipedia found below its depth and DuckDuckGo within its.
        moved = {}
        for fid, fx in self.fixtures.items():
            for arm in ARMS:
                before = qe.fixture_pool(fx, discovery_arm=arm, adapter_by_hit=False)
                after = qe.fixture_pool(fx, discovery_arm=arm)
                n = sum(a["_adapter"] != b["_adapter"] for a, b in zip(after, before))
                if n:
                    moved[(fid, arm)] = n
        self.assertEqual(
            moved,
            {
                ("tnu_govuk_state_pension_age", "scoped"): 2,
                ("tnu_govuk_state_pension_age", "unscoped"): 1,
                ("tnu_europa_roaming", "scoped"): 1,
                ("tnu_abs_population", "scoped"): 1,
                ("tnu_abs_population", "unscoped"): 1,
                ("tnu_canada_parental_benefits", "scoped"): 1,
            },
        )


class BaselineTests(_Fixtures):
    @staticmethod
    def _run(name: str) -> dict:
        return json.loads((BASELINES / f"{name}.json").read_text(encoding="utf-8"))

    def test_token_baselines_are_todays_replay(self) -> None:
        for arm in REPLAY_ARMS:
            run = self._run(f"kq_s25_tnu_token_{arm}")
            self.assertEqual((run["corpus"], run["trusted_arm"]), (CORPUS, arm))
            stored = {r["id"]: r for r in run["results"]}
            self.assertEqual(set(stored), set(self.fixtures))
            for fid, fx in self.fixtures.items():
                with self.subTest(arm=arm, fixture=fid):
                    rep = qe.evaluate_fixture(fx, ranker="token", discovery_arm=arm)
                    want = stored[fid]
                    self.assertEqual(want["discovery_arm"], arm)
                    # The legacy path (no reranker) never sends the unscoped search.
                    self.assertIs(want.get("trusted_fallback", False), False)
                    self.assertIs(want["replay_adapter_by_hit"], True)
                    self.assertEqual(rep["kept_titles"], want["kept_titles"])
                    self.assertEqual(rep["pool_size"], want["pool_size"])

    def test_the_gate_with_the_reranker_on_each_arm(self) -> None:
        # ``--ranker ce --pool-mode widened``: pipeline_trusted's gate, MiniLM-L-6 (English).
        want = {
            "scoped": {
                "pool": [7, 8, 7, 8, 8],
                "relevant_in_pool": [1, 1, 1, 1, 0],
                "state": ["partial", "sufficient", "partial", "sufficient", "partial"],
                "expect": ["partial"] * 5,
                "kept": (4, 4, 2),
            },
            "unscoped": {
                "pool": [8, 8, 7, 8, 8],
                "relevant_in_pool": [6, 5, 6, 5, 4],
                "state": ["partial", "sufficient", "sufficient", "sufficient", "sufficient"],
                "expect": ["sufficient"] * 5,
                "kept": (9, 3, 0),
            },
            # D98: the unscoped search follows where the scoped gate said partial
            # (NHS, roaming, Canada); the pension and ABS over-claims stay.
            "fallback": {
                "pool": [13, 8, 12, 8, 14],
                "relevant_in_pool": [7, 1, 6, 1, 4],
                "state": ["partial", "sufficient", "sufficient", "sufficient", "sufficient"],
                "expect": ["sufficient", "partial", "sufficient", "partial", "sufficient"],
                "kept": (8, 5, 1),
                "fired": [True, False, True, False, True],
            },
        }
        for arm in REPLAY_ARMS:
            with self.subTest(arm=arm):
                run = self._run(f"kq_s25_tnu_ce_{arm}")
                self.assertEqual((run["ranker"], run["pool_mode"], run["trusted_arm"]), ("ce", "widened", arm))
                results = [next(r for r in run["results"] if r["id"] == fid) for fid in self.fixtures]
                kept = Counter(label for r in results for label in r["kept_labels"])
                self.assertEqual([r["pool_size"] for r in results], want[arm]["pool"])
                self.assertEqual([r["relevant_in_pool"] for r in results], want[arm]["relevant_in_pool"])
                self.assertEqual([r["state"] for r in results], want[arm]["state"])
                self.assertEqual([r["expect"] for r in results], want[arm]["expect"])
                self.assertEqual((kept["relevant"], kept["partial"], kept["irrelevant"]), want[arm]["kept"])
                self.assertTrue(all(r["abstain_correct"] for r in results))
                if "fired" in want[arm]:
                    self.assertEqual([r["trusted_fallback"] for r in results], want[arm]["fired"])


if __name__ == "__main__":
    unittest.main()
