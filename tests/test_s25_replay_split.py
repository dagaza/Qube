"""Plan S25 (V146, D97): the trusted replay splits its pool by the search that found each row.

``pipeline_trusted`` keeps the first ``min(2, budget)`` Wikipedia API rows and
gates DuckDuckGo's rows apart from them. A capture stores one ``_adapter`` per
URL: the first search that returned it. A page the Wikipedia API returned below
its depth (2) and DuckDuckGo within its depth (6) is a DuckDuckGo row in
production; the replay used to drop it from both lists. ``quality_eval``
now gives each pool row the adapter of the hit that put it in the pool, on the
trusted path only; ``adapter_by_hit=False`` rebuilds the runs stored before
S25. ``kq_s25_*`` are today's replay; they differ from ``kq_s24_*`` on one
fixture, ``kq_trusted_who`` with the standalone question.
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
RUNS = [(ranker, mode) for ranker in ("token", "embed", "ce") for mode in ("production", "standalone")]


def _row(title: str, url: str, adapter: str, hits: list[tuple[str, int]]) -> dict:
    return {
        "title": title,
        "url": url,
        "snippet": title,
        "_adapter": adapter,
        "label": "relevant",
        "retrieved": [{"query": "production", "adapter": a, "rank": r} for a, r in hits],
    }


def _fixture(path: str = "trusted_knowledge") -> dict:
    """Two Wikipedia rows in depth, one below it that DuckDuckGo also found, one only below it."""
    question = "What is the State Pension age in the UK?"
    return {
        "schema_version": 2,
        "id": "s25_split",
        "path": path,
        "category": "official_rules",
        "query_raw": question,
        "query_clean": question,
        "retrieval_query": question,
        "budget": 3,
        "captured_at": "2026-12-01T10:00:00+0000",
        "production_depth": {"wikipedia_api": 2, "duckduckgo": 6},
        "candidates": [
            _row("Wiki 0", "https://en.wikipedia.org/wiki/W0", "wikipedia_api", [("wikipedia_api", 0)]),
            # Within Wikipedia's depth and DuckDuckGo's: a Wikipedia row (production drops the SERP copy).
            _row("Wiki 1", "https://en.wikipedia.org/wiki/W1", "wikipedia_api",
                 [("wikipedia_api", 1), ("duckduckgo", 2)]),
            # Below Wikipedia's depth, within DuckDuckGo's: a DuckDuckGo row.
            _row("Deep", "https://en.wikipedia.org/wiki/Deep", "wikipedia_api",
                 [("wikipedia_api", 3), ("duckduckgo", 0)]),
            # Below Wikipedia's depth only: not in the pool.
            _row("Gone", "https://en.wikipedia.org/wiki/Gone", "wikipedia_api", [("wikipedia_api", 4)]),
            _row("Serp 1", "https://www.gov.uk/state-pension-age", "duckduckgo", [("duckduckgo", 1)]),
        ],
    }


def _adapters(pool: list[dict]) -> dict[str, str]:
    return {r["title"]: r["_adapter"] for r in pool}


class SplitTests(unittest.TestCase):
    def test_a_row_below_wikipedias_depth_is_a_duckduckgo_row(self) -> None:
        pool = qe.fixture_pool(_fixture())
        self.assertEqual([r["title"] for r in pool], ["Wiki 0", "Wiki 1", "Deep", "Serp 1"])
        self.assertEqual(
            _adapters(pool),
            {"Wiki 0": "wikipedia_api", "Wiki 1": "wikipedia_api", "Deep": "duckduckgo", "Serp 1": "duckduckgo"},
        )

    def test_off_keeps_the_stored_adapter_and_the_same_rows(self) -> None:
        fx = _fixture()
        before = qe.fixture_pool(fx, adapter_by_hit=False)
        self.assertEqual([r["title"] for r in before], [r["title"] for r in qe.fixture_pool(fx)])
        self.assertEqual(_adapters(before)["Deep"], "wikipedia_api")

    def test_the_full_pool_keeps_the_wikipedia_hit(self) -> None:
        pool = qe.fixture_pool(_fixture(), pool_mode="full")
        self.assertEqual(_adapters(pool)["Deep"], "wikipedia_api")
        self.assertEqual(_adapters(pool)["Gone"], "wikipedia_api")

    def test_other_paths_keep_the_stored_adapter(self) -> None:
        for path in ("scientific_evidence", "general_web", "finance_knowledge"):
            with self.subTest(path=path):
                self.assertEqual(_adapters(qe.fixture_pool(_fixture(path)))["Deep"], "wikipedia_api")

    def test_the_fixture_is_not_changed(self) -> None:
        fx = _fixture()
        qe.fixture_pool(fx)
        self.assertEqual(fx["candidates"][2]["_adapter"], "wikipedia_api")

    def test_the_ranker_sees_the_split_and_the_report_records_it(self) -> None:
        seen: list[dict[str, str]] = []
        token = qe.get_fixture_ranker("token")

        def recording(query, rows, budget, path):
            seen.append(_adapters(rows))
            return token(query, rows, budget, path)

        fx = _fixture()
        on = qe.evaluate_fixture(fx, ranker=recording)
        off = qe.evaluate_fixture(fx, ranker=recording, adapter_by_hit=False)
        self.assertEqual([s["Deep"] for s in seen], ["duckduckgo", "wikipedia_api"])
        self.assertIs(on["replay_adapter_by_hit"], True)
        self.assertIs(off["replay_adapter_by_hit"], False)
        self.assertEqual(on["pool_size"], off["pool_size"])


class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        corpus = qe.load_json(CORPUS)
        cls.entries = [e for e in corpus["queries"] if e.get("fixture")]
        cls.fixtures = {e["id"]: qe.load_json(e["fixture"]) for e in cls.entries}

    @staticmethod
    def _results(name: str) -> dict[str, dict]:
        run = json.loads((BASELINES / f"{name}.json").read_text(encoding="utf-8"))
        return {r["id"]: r for r in run["results"]}

    def test_s25_token_baselines_are_todays_replay(self) -> None:
        for mode in ("production", "standalone"):
            with self.subTest(mode=mode):
                stored = self._results(f"kq_s25_token_{mode}")
                self.assertEqual(len(stored), len(self.entries))
                for entry in self.entries:
                    rep = qe.evaluate_fixture(self.fixtures[entry["id"]], ranker="token", query_mode=mode)
                    want = stored[entry["id"]]
                    self.assertEqual(rep["kept_titles"], want["kept_titles"], entry["id"])
                    self.assertEqual(rep["pool_size"], want["pool_size"], entry["id"])
                    self.assertIs(want["replay_adapter_by_hit"], True)
                    self.assertEqual(want["pool_refresh"], "S24")

    def test_s25_differs_from_s24_on_one_trusted_fixture(self) -> None:
        for ranker, mode in RUNS:
            with self.subTest(ranker=ranker, mode=mode):
                old = self._results(f"kq_s24_{ranker}_{mode}")
                new = self._results(f"kq_s25_{ranker}_{mode}")
                self.assertEqual(set(old), set(new))
                changed = {}
                for fid, was in old.items():
                    now = {k: v for k, v in new[fid].items() if k != "replay_adapter_by_hit"}
                    keys = sorted(k for k in set(was) | set(now) if was.get(k) != now.get(k))
                    if keys:
                        changed[fid] = keys
                if mode == "production":
                    self.assertEqual(changed, {})
                elif ranker == "ce":
                    self.assertEqual(changed, {"kq_trusted_who": ["kept_titles"]})
                else:
                    self.assertEqual(list(changed), ["kq_trusted_who"])
                    self.assertNotIn("Air quality guideline", old["kq_trusted_who"]["kept_titles"])
                    self.assertIn("Air quality guideline", new["kq_trusted_who"]["kept_titles"])
                    self.assertEqual(
                        new["kq_trusted_who"]["kept_labels"], [*old["kq_trusted_who"]["kept_labels"], "relevant"]
                    )

    def test_the_split_row_on_the_english_corpus(self) -> None:
        # Only one row of the 63 fixtures changes adapter, in every pool mode:
        # WHO's "Air quality guideline", found by Wikipedia for the production
        # wording and by DuckDuckGo for the standalone one.
        moved = []
        for entry in self.entries:
            fx = self.fixtures[entry["id"]]
            for mode in ("production", "standalone"):
                for pool_mode in qe.POOL_MODES:
                    before = qe.fixture_pool(fx, query_mode=mode, pool_mode=pool_mode, adapter_by_hit=False)
                    after = qe.fixture_pool(fx, query_mode=mode, pool_mode=pool_mode)
                    self.assertEqual([r.get("url") for r in after], [r.get("url") for r in before])
                    for was, row in zip(before, after):
                        if row.get("_adapter") != was.get("_adapter"):
                            moved.append((entry["id"], mode, pool_mode, row["title"], row["_adapter"]))
        self.assertEqual(
            moved,
            [("kq_trusted_who", "standalone", pm, "Air quality guideline", "duckduckgo") for pm in qe.POOL_MODES],
        )


if __name__ == "__main__":
    unittest.main()
