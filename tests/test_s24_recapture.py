"""Plan S24 (D80, D81): re-capture scientific pools with production's own searches.

``tools/capture_knowledge_fixture.py --recapture-stage`` sends the searches
``pipeline_scientific.scientific_search_plan`` plans (route, wordings, depth)
through production's collector. The fixture keeps its first capture: from the
recapture's refresh on, the default pool is the recapture's; before it, and in
the S13 arm replays, it is the first capture's.
"""

from __future__ import annotations

import copy
import dataclasses
import importlib.util
import subprocess
import sys
import time
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.knowledge import quality_eval as qe  # noqa: E402
from core.knowledge.adapter_collection import VARIANT_PRIMARY, VARIANT_RAW, VARIANT_SPELLING  # noqa: E402
from core.knowledge.pipeline_scientific import ScientificEvidencePipeline, scientific_search_plan  # noqa: E402
from core.knowledge.ranking.rerank import set_reranker_scorer_for_tests  # noqa: E402
from core.knowledge.retrieval_profiles import get_profile_spec  # noqa: E402
from core.knowledge.scientific_adapters import ROUTE_NO_DISCIPLINE, ROUTE_PRODUCTION  # noqa: E402
from core.knowledge.spelling import spelling_available  # noqa: E402
from core.knowledge.types import RetrievalBudget, RetrievalContext  # noqa: E402

MISSPELT = "How does actor-network theory analyze Artificial Inteligence?"


def _load_capture_tool():
    spec = importlib.util.spec_from_file_location(
        "capture_knowledge_fixture_s24", ROOT / "tools" / "capture_knowledge_fixture.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _scorer(_question, texts):
    return [1.0 for _ in texts]


def _paper(title: str, doi: str | None = None) -> dict:
    row = {"title": title, "snippet": title, "url": f"https://example.test/{abs(hash(title)) % 100_000}"}
    if doi:
        row["doi"] = doi
    return row


def _old(title: str, adapter: str, rank: int, *, label: str, doi: str | None = None, query: str = "production") -> dict:
    row = {
        "title": title,
        "label": label,
        "label_source": "model",
        "_adapter": adapter,
        "retrieved": [{"query": query, "adapter": adapter, "rank": rank}],
    }
    if doi:
        row["doi"] = doi
    return row


def _fixture() -> dict:
    """A first capture from before S8: OpenAlex and arXiv only, plus a standalone row."""
    return {
        "schema_version": 2,
        "id": "s24_fx",
        "path": "scientific_evidence",
        "category": "social_science",
        "query_raw": "@[tool:evidence] Does remote work affect employee productivity?",
        "query_clean": "Does remote work affect employee productivity?",
        "retrieval_query": "Does remote work affect employee productivity",
        "budget": 3,
        "history": [],
        "captured_at": "2026-11-23T17:03:54+0100",
        "production_depth": {"openalex": 3, "arxiv": 3},
        "adapter_queries": {"production": {"openalex": "q", "arxiv": "q"}},
        "candidates": [
            _old("Old relevant", "openalex", 0, label="relevant", doi="10.1/old"),
            _old("Old arxiv", "arxiv", 0, label="irrelevant"),
            _old("Old standalone", "openalex", 0, label="partial", query="standalone"),
        ],
    }


def _fast_profile():
    return dataclasses.replace(get_profile_spec("balanced"), adapter_timeout_s=0.3, collection_deadline_s=0.5)


class _Adapters:
    """Fake searches: OpenAlex finds an old paper again and a new one; arXiv is late."""

    def __init__(self, late_s: float = 0.9) -> None:
        self.calls: list[tuple[str, str, int]] = []
        self.late_s = late_s

    def lookup(self, adapter_id: str):
        def fn(query: str, max_results: int = 3) -> list[dict]:
            self.calls.append((adapter_id, query, max_results))
            if adapter_id == "openalex":
                if "Intelligence" in query:
                    return [_paper("Spelt OA paper", "10.1/spelt")]
                return [_paper("Old relevant (found again)", "10.1/OLD"), _paper("New OA paper", "10.1/new")]
            if adapter_id == "crossref":
                return [_paper("Crossref paper", "10.2/x")]
            if adapter_id == "arxiv":
                time.sleep(self.late_s)
                return [_paper("Late arxiv paper")]
            return []

        return fn


class SearchPlanTests(unittest.TestCase):
    """The pipeline and the capture tool search the same plan."""

    def setUp(self) -> None:
        set_reranker_scorer_for_tests(_scorer)

    def tearDown(self) -> None:
        set_reranker_scorer_for_tests(None)

    def _ctx(self, query: str, query_raw: str | None = None) -> RetrievalContext:
        return RetrievalContext(
            query=query, semantic_query=query, budget=RetrievalBudget(max_results=3), query_raw=query_raw
        )

    def _routes(self, adapters):
        return patch("core.knowledge.pipeline_scientific.resolve_service_adapters", return_value=adapters)

    @unittest.skipUnless(spelling_available(), "pyspellchecker not installed")
    def test_run_sends_exactly_the_plans_searches(self) -> None:
        adapters = _Adapters(late_s=0.0)
        table = {aid: adapters.lookup(aid) for aid in ("openalex", "crossref", "arxiv")}
        ctx = self._ctx(MISSPELT)
        with self._routes(("openalex", "crossref", "arxiv")), patch(
            "core.knowledge.adapters.registry.SEARCH_FUNCTIONS", table
        ), patch("core.knowledge.pipeline_scientific.get_cached_rows", return_value=None), patch(
            "core.knowledge.pipeline_scientific.set_cached_rows"
        ):
            planned = sorted((t.adapter_id, t.query) for t in scientific_search_plan(ctx).tasks())
            ScientificEvidencePipeline().run(ctx)
        self.assertEqual(sorted((a, q) for a, q, _ in adapters.calls), planned)
        self.assertEqual({n for _, _, n in adapters.calls}, {3})
        self.assertIn(("openalex", "How does actor-network theory analyze Artificial Intelligence"), planned)

    def test_keyless_plan_has_no_raw_wording(self) -> None:
        ctx = self._ctx("actor-network theory and artificial intelligence", query_raw="How does ANT analyze AI?")
        with self._routes(("openalex", "crossref")):
            with patch("core.knowledge.pipeline_scientific._openalex_key_configured", return_value=False):
                keyless = scientific_search_plan(ctx)
            with patch("core.knowledge.pipeline_scientific._openalex_key_configured", return_value=True):
                keyed = scientific_search_plan(ctx)
        self.assertEqual([v for v, _ in keyless.variants], [])
        self.assertEqual([(t.adapter_id, t.variant) for t in keyless.tasks()],
                         [("openalex", VARIANT_PRIMARY), ("crossref", VARIANT_PRIMARY)])
        self.assertEqual([(t.adapter_id, t.variant) for t in keyed.tasks()],
                         [("openalex", VARIANT_PRIMARY), ("crossref", VARIANT_PRIMARY), ("openalex", VARIANT_RAW)])

    def test_key_required_adapters_are_left_out_and_named(self) -> None:
        with self._routes(("pubmed", "nice", "openalex")):
            search = scientific_search_plan(self._ctx("ACE inhibitors heart failure outcomes"))
        self.assertEqual(search.adapter_ids, ("pubmed", "openalex"))
        self.assertEqual([s["adapter"] for s in search.adapter_skips], ["nice"])
        self.assertEqual(search.per_adapter, 3)


class RecaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tool = _load_capture_tool()

    def setUp(self) -> None:
        set_reranker_scorer_for_tests(_scorer)

    def tearDown(self) -> None:
        set_reranker_scorer_for_tests(None)

    def _recapture(self, fx: dict, *, query: str | None = None, route=("openalex", "crossref", "arxiv")):
        adapters = _Adapters()
        ctx = self.tool.scientific_search_context(query or fx["query_clean"], [], "evidence")
        with patch("core.knowledge.pipeline_scientific.resolve_service_adapters", return_value=route), patch(
            "core.knowledge.pipeline_scientific.get_profile_spec", return_value=_fast_profile()
        ):
            counts = self.tool.recapture_scientific(
                fx, stage="S24", ctx=ctx, search_fn_for=adapters.lookup, late_wait_s=10.0
            )
        return counts, adapters

    def _titles(self, fx: dict, **kwargs) -> list[str]:
        return [r["title"] for r in qe.fixture_pool(fx, **kwargs)]

    def test_recapture_becomes_the_pool_and_the_first_capture_stays(self) -> None:
        fx = _fixture()
        counts, adapters = self._recapture(fx)
        self.assertEqual(counts, {"tasks": 3, "hits": 4, "late_hits": 1, "new_candidates": 3})
        self.assertEqual([(a, n) for a, _, n in adapters.calls], [("openalex", 3), ("crossref", 3), ("arxiv", 3)])
        # Today's pool: the recapture's on-time rows, in production's task order.
        self.assertEqual(self._titles(fx), ["Old relevant", "New OA paper", "Crossref paper"])
        # The first capture still replays as it was, before S24 and before every refresh.
        for as_of in ("S23", None):
            self.assertEqual(self._titles(fx, as_of=as_of), ["Old relevant", "Old arxiv"])
        # Only the production variant was recaptured.
        self.assertEqual(self._titles(fx, query_mode="standalone"), ["Old standalone"])
        # A late search's rows are kept, outside the pool.
        self.assertIn("Late arxiv paper", self._titles(fx, pool_mode="full"))

    def test_rows_found_again_keep_their_candidate_and_label(self) -> None:
        fx = _fixture()
        self._recapture(fx)
        old = next(c for c in fx["candidates"] if c["title"] == "Old relevant")
        self.assertEqual(old["label"], "relevant")
        self.assertEqual(
            old["retrieved"][-1],
            {"query": "production", "adapter": "openalex", "rank": 0, "recapture": "S24", "wording": VARIANT_PRIMARY},
        )
        new = {c["title"]: c for c in fx["candidates"]}
        self.assertIsNone(new["New OA paper"]["label"])
        self.assertEqual(new["Late arxiv paper"]["retrieved"][0]["late"], True)
        self.assertEqual(fx["production_depth"], {"openalex": 3, "arxiv": 3, "crossref": 3})
        self.assertEqual(qe.validate_fixture(fx), [])

    def test_recapture_records_its_searches(self) -> None:
        fx = _fixture()
        self._recapture(fx)
        cap = fx["recaptures"]["S24"]
        self.assertEqual(cap["variant"], "production")
        self.assertEqual(cap["route"], ["openalex", "crossref", "arxiv"])
        self.assertEqual(cap["per_adapter"], 3)
        self.assertEqual(cap["query"], "Does remote work affect employee productivity?")
        self.assertEqual([(t["adapter"], t["rows"], t.get("late", False)) for t in cap["tasks"]],
                         [("openalex", 2, False), ("crossref", 1, False), ("arxiv", 1, True)])
        self.assertEqual([t["adapter"] for t in cap["adapter_timeouts"]], ["arxiv"])
        self.assertTrue(cap["late_searches_finished"])
        self.assertIn("by_host", cap["http_summary"])
        self.assertEqual(self.tool.openalex_429s(fx, "S24"), 0)

    def test_the_recaptured_pool_is_dated_by_its_recapture(self) -> None:
        fx = _fixture()
        self._recapture(fx)
        fx["recaptures"]["S24"]["captured_at"] = "2026-11-30T10:00:00+0100"
        self.assertEqual(qe.fixture_today(fx), date(2026, 11, 30))
        self.assertEqual(qe.fixture_today(fx, as_of="S23"), date(2026, 11, 23))
        self.assertEqual(qe.fixture_today(fx, query_mode="standalone"), date(2026, 11, 23))
        rep = qe.evaluate_fixture(fx, ranker="token")
        self.assertEqual((rep["pool_refresh"], rep["pool_size"]), ("S24", 3))
        self.assertEqual(qe.evaluate_fixture(fx, ranker="token", as_of="S23")["pool_size"], 2)

    def test_arm_replays_read_the_first_capture(self) -> None:
        fx = _fixture()
        fx["routes"] = {"production": {ROUTE_PRODUCTION: ["openalex", "arxiv"], ROUTE_NO_DISCIPLINE: ["openalex"]}}
        before = {arm: self._titles(fx, route_arm=arm) for arm in (ROUTE_PRODUCTION, ROUTE_NO_DISCIPLINE)}
        self._recapture(fx)
        after = {arm: self._titles(fx, route_arm=arm) for arm in (ROUTE_PRODUCTION, ROUTE_NO_DISCIPLINE)}
        self.assertEqual(after, before)
        self.assertEqual(before[ROUTE_PRODUCTION], ["Old relevant", "Old arxiv"])

    @unittest.skipUnless(spelling_available(), "pyspellchecker not installed")
    def test_a_variant_wording_is_recorded_and_ranks_after_the_primary_searches(self) -> None:
        fx = _fixture()
        fx["candidates"] = []
        self._recapture(fx, query=MISSPELT, route=("openalex", "crossref"))
        wordings = {c["title"]: c["retrieved"][0]["wording"] for c in fx["candidates"]}
        self.assertEqual(wordings["Spelt OA paper"], VARIANT_SPELLING)
        self.assertEqual(self._titles(fx), ["Old relevant (found again)", "New OA paper", "Crossref paper",
                                            "Spelt OA paper"])

    def test_refusals(self) -> None:
        fx = _fixture()
        self._recapture(fx)
        with self.assertRaises(SystemExit):
            self._recapture(fx)  # already recaptured at S24
        with self.assertRaises(SystemExit):
            self.tool.recapture_scientific(_fixture(), stage="S99", ctx=None)
        set_reranker_scorer_for_tests(None)  # conftest hides the model: no gate, no variants
        with self.assertRaises(SystemExit) as raised:
            self._recapture(_fixture())
        self.assertIn("reranker is unavailable", str(raised.exception))

    def test_a_hit_naming_an_unrecorded_recapture_fails_validation(self) -> None:
        fx = _fixture()
        fx["candidates"][0]["retrieved"].append({"query": "production", "adapter": "openalex", "rank": 0,
                                                 "recapture": "S24"})
        self.assertTrue(any("does not record" in e for e in qe.validate_fixture(fx)))


class RefreshAfterRecaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tool = _load_capture_tool()

    def setUp(self) -> None:
        set_reranker_scorer_for_tests(_scorer)
        self.fx = _fixture()
        with patch(
            "core.knowledge.pipeline_scientific.resolve_service_adapters",
            return_value=("openalex", "crossref", "arxiv"),
        ), patch("core.knowledge.pipeline_scientific.get_profile_spec", return_value=_fast_profile()):
            self.tool.recapture_scientific(
                self.fx,
                stage="S24",
                ctx=self.tool.scientific_search_context(self.fx["query_clean"], [], "evidence"),
                search_fn_for=_Adapters(late_s=0.0).lookup,
            )

    def tearDown(self) -> None:
        set_reranker_scorer_for_tests(None)

    def _refresh(self, route) -> dict:
        with patch("core.knowledge.pipeline_scientific.resolve_service_adapters", return_value=route), patch.object(
            qe, "POOL_REFRESHES", ("S22", "S23", "S24", "S99")
        ):
            return self.tool.refresh_routes(self.fx, stage="S99")

    def test_a_dropped_adapter_leaves_the_recaptured_pool_only(self) -> None:
        counts = self._refresh(("openalex", "arxiv"))
        self.assertEqual(counts, {"left_pool": 1, "joined_pool": 0})
        with patch.object(qe, "POOL_REFRESHES", ("S22", "S23", "S24", "S99")):
            self.assertEqual([r["title"] for r in qe.fixture_pool(self.fx, as_of="S99")],
                             ["Old relevant", "New OA paper", "Late arxiv paper"])
            self.assertEqual([r["title"] for r in qe.fixture_pool(self.fx, as_of="S24")],
                             ["Old relevant", "New OA paper", "Crossref paper", "Late arxiv paper"])
            self.assertEqual([r["title"] for r in qe.fixture_pool(self.fx, as_of="S23")],
                             ["Old relevant", "Old arxiv"])
        self.assertEqual(self.fx["recaptures"]["S24"]["route"], ["openalex", "arxiv"])

    def test_a_newly_routed_adapter_needs_a_new_recapture(self) -> None:
        with self.assertRaises(SystemExit) as raised:
            self._refresh(("openalex", "crossref", "arxiv", "pubmed"))
        self.assertIn("never searched by the S24 recapture", str(raised.exception))

    def test_add_routes_leaves_a_recaptured_variant_alone(self) -> None:
        self.fx["routes"] = {"production": {ROUTE_PRODUCTION: ["openalex", "arxiv", "pubmed"]}}
        before = copy.deepcopy(self.fx["candidates"])
        with patch.object(self.tool, "_query_scientific_adapters", side_effect=AssertionError("live call")):
            self.assertEqual(self.tool.add_routes(self.fx, depth=3), 0)
        self.assertEqual(self.fx["candidates"], before)


class RecaptureCliTests(unittest.TestCase):
    def test_cli_requires_a_known_stage(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(ROOT / "tools" / "capture_knowledge_fixture.py"), "--recapture-stage", "S1",
             "--case", "sci_bio_microplastics"],
            cwd=ROOT, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(proc.returncode, 2, proc.stderr)
        self.assertIn("--recapture-stage must be one of", proc.stderr)


if __name__ == "__main__":
    unittest.main()
