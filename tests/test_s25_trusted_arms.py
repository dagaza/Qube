"""Plan S25 (D92-D95): both DuckDuckGo arms of a ``@trusted`` turn in one fixture.

``pipeline_trusted`` scopes its DuckDuckGo search to the allowlist's main zones
(``site:wikipedia.org OR site:gov OR site:int OR site:edu``, D19), so non-US
official pages (gov.uk, nhs.uk, europa.eu, ...) cannot come from DuckDuckGo on
``@trusted`` (V28). S25 measures that on non-US cases, scoped and unscoped.
``tools/capture_knowledge_fixture.py --trusted-arms`` sends production's own
searches (``trusted_search_plan``) for both arms into one fixture: the
Wikipedia API rows once, each DuckDuckGo hit tagged with its ``arm``.
``quality_eval`` replays the ``default_arm`` unless ``discovery_arm`` picks
another: new captures default to ``fallback``, production's order since D98
(scoped, then unscoped when the reranker found the scoped rows not
sufficient). No test here makes a live call.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.knowledge import quality_eval as qe  # noqa: E402
from core.knowledge.discovery.types import CandidateUrl, DiscoveryResult  # noqa: E402
from core.knowledge.pipeline_trusted import (  # noqa: E402
    TRUSTED_DISCOVERY_SITE_SCOPE,
    TrustedEvidencePipeline,
    trusted_search_plan,
)
from core.knowledge.ranking.authority import is_allowlisted_url  # noqa: E402
from core.knowledge.ranking.rerank import has_retrieval_content, needs_multilingual  # noqa: E402
from core.knowledge.search_outcome import SearchOutcome, SearchOutcomeKind  # noqa: E402
from core.knowledge.types import RetrievalBudget, RetrievalContext, SERVICE_TRUSTED_KNOWLEDGE  # noqa: E402
from core.retrieval_query_cleanup import strip_request_frames  # noqa: E402

CORPUS = ROOT / "eval" / "retrieval_corpus" / "v1_trusted_non_us.json"
SCOPED_PREFIX = "site:wikipedia.org OR site:gov OR site:int OR site:edu "
QUESTION = "What is the State Pension age in the UK?"


def _load_capture_tool():
    spec = importlib.util.spec_from_file_location(
        "capture_knowledge_fixture_s25", ROOT / "tools" / "capture_knowledge_fixture.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _serp(urls: list[str], *, provider: str = "duckduckgo", outcome: SearchOutcome | None = None) -> DiscoveryResult:
    candidates = tuple(
        CandidateUrl(url=u, title=f"Page {i} {u.split('/')[2]}", snippet=f"snippet {i}", source=provider, rank=i)
        for i, u in enumerate(urls)
    )
    return DiscoveryResult(
        candidates=candidates,
        raw_rows=tuple({"title": c.title, "snippet": c.snippet, "url": c.url} for c in candidates),
        search_outcome=outcome or SearchOutcome(kind=SearchOutcomeKind.SERP_SUCCESS, http_status=200),
        provider_id=provider,
    )


SCOPED_URLS = [
    "https://en.wikipedia.org/wiki/State_Pension_(United_Kingdom)",
    "https://www.ssa.gov/benefits/retirement/planner/agereduction.html",
    "https://www.usa.gov/retirement",
    "https://www.example.edu/pensions",
]
UNSCOPED_URLS = [
    "https://www.gov.uk/state-pension-age",
    "https://en.wikipedia.org/wiki/State_Pension_(United_Kingdom)",  # also in the scoped arm
    "https://www.example.com/pension-news",
    "https://www.moneyhelper.org.uk/en/pensions-and-retirement",
]
WIKI_ROWS = [
    {"title": "State Pension (United Kingdom)", "snippet": "The State Pension ...",
     "url": "https://en.wikipedia.org/wiki/State_Pension_(United_Kingdom)"},
    {"title": "Pensions in the United Kingdom", "snippet": "Pensions ...",
     "url": "https://en.wikipedia.org/wiki/Pensions_in_the_United_Kingdom"},
    {"title": "Retirement age", "snippet": "Retirement age ...", "url": "https://en.wikipedia.org/wiki/Retirement_age"},
]


class _FakeDiscovery:
    """Records each search and answers by scope; ``fail_on`` (1-based) answers a bot challenge."""

    def __init__(self, fail_on: int | None = None, fallback: bool = False) -> None:
        self.calls: list[dict] = []
        self.fail_on = fail_on
        self.fallback = fallback

    def __call__(self, query, *, max_results=5, site_bias=None, retrieval_profile=None, **_kw):
        self.calls.append({"query": query, "max_results": max_results, "site_bias": site_bias})
        if self.fail_on is not None and len(self.calls) == self.fail_on:
            primary = SearchOutcome(
                kind=SearchOutcomeKind.BOT_CHALLENGE,
                http_status=202,
                bot_challenge_signals=("marker:anomaly-modal",),
                failure_sentinel_reason="ddg_bot_challenge",
            )
            if self.fallback:
                outcome = SearchOutcome(
                    kind=SearchOutcomeKind.SERP_SUCCESS,
                    provider="wikipedia",
                    fallback_from="duckduckgo",
                    fallback_reason="bot_challenge",
                    primary_outcome=primary.to_dict(),
                )
                return _serp([WIKI_ROWS[0]["url"]], provider="wikipedia", outcome=outcome)
            return DiscoveryResult(candidates=(), raw_rows=(), search_outcome=primary, provider_id="duckduckgo")
        return _serp(SCOPED_URLS if site_bias else UNSCOPED_URLS)


def _entry(tmp: Path, case_id: str = "s25_fx", query: str = QUESTION) -> dict:
    return {
        "id": case_id,
        "fixture": str(tmp / f"{case_id}.json"),
        "path": "trusted_knowledge",
        "category": "official_rules",
        "tool": "trusted",
        "multi_turn": False,
        "query": query,
        "standalone_question": query,
        "gold_subject": "UK State Pension",
        "gold_facet": "State Pension age",
    }


class TrustedSearchPlanTests(unittest.TestCase):
    def _ctx(self, query: str, budget: int = 3) -> RetrievalContext:
        return RetrievalContext(
            query=query,
            semantic_query=query,
            knowledge_service=SERVICE_TRUSTED_KNOWLEDGE,
            budget=RetrievalBudget(max_results=budget),
        )

    def test_the_plan_is_balanceds_searches(self) -> None:
        plan = trusted_search_plan(self._ctx("Can you tell me what the State Pension age in the UK is?"))
        self.assertEqual(plan.search_query, strip_request_frames("Can you tell me what the State Pension age in the UK is?"))
        self.assertNotEqual(plan.search_query, "Can you tell me what the State Pension age in the UK is?")
        self.assertEqual((plan.budget, plan.wiki_max_results, plan.discovery_max_results), (3, 2, 6))
        self.assertEqual(plan.site_scope, TRUSTED_DISCOVERY_SITE_SCOPE)
        self.assertEqual(plan.site_scope, ("wikipedia.org", "gov", "int", "edu"))

    def test_run_sends_the_plans_searches(self) -> None:
        ctx = self._ctx("Can you tell me what the State Pension age in the UK is?")
        plan = trusted_search_plan(ctx)
        wiki_calls: list[tuple] = []
        fake = _FakeDiscovery()

        def wiki(query, max_results=2):
            wiki_calls.append((query, max_results))
            return [dict(r) for r in WIKI_ROWS[:max_results]]

        with patch("core.knowledge.pipeline_trusted.search_wikipedia", wiki), patch(
            "core.knowledge.pipeline_trusted.discover_full_with_fallback", fake
        ):
            TrustedEvidencePipeline().run(ctx)
        self.assertEqual(wiki_calls, [(plan.search_query, plan.wiki_max_results)])
        self.assertEqual(
            fake.calls,
            [{"query": plan.search_query, "max_results": plan.discovery_max_results, "site_bias": plan.site_scope}],
        )

    def test_the_tools_context_is_the_balanced_budget(self) -> None:
        tool = _load_capture_tool()
        ctx = tool.trusted_search_context(f"@[tool:trusted] {QUESTION}")
        self.assertEqual(ctx.query, QUESTION)
        self.assertEqual(ctx.knowledge_service, SERVICE_TRUSTED_KNOWLEDGE)
        self.assertEqual(ctx.budget.max_results, 3)


class CaptureTrustedArmsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tool = _load_capture_tool()
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.wiki_calls: list[tuple] = []

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _wiki(self, query, max_results=2):
        self.wiki_calls.append((query, max_results))
        return [dict(r) for r in WIKI_ROWS[:max_results]]

    def _run(self, entries, fake, *, now: float | None = None) -> int:
        patches = [
            patch("core.knowledge.discovery.discover_full_with_fallback", fake),
            patch("core.knowledge.adapters.wikipedia_api.search_wikipedia", self._wiki),
            patch.object(self.tool.time, "sleep", lambda _s: None),
        ]
        if now is not None:
            patches.append(patch.object(self.tool.time, "time", lambda: now))
        for p in patches:
            p.start()
        try:
            return self.tool.run_trusted_arms(entries, depth=8, pause=0.0, force=False)
        finally:
            for p in reversed(patches):
                p.stop()

    def _fixture(self, entry) -> dict:
        return json.loads(Path(entry["fixture"]).read_text(encoding="utf-8"))

    def test_both_arms_share_one_wikipedia_search(self) -> None:
        entry = _entry(self.tmp)
        fake = _FakeDiscovery()
        self.assertEqual(self._run([entry], fake), 0)
        fx = self._fixture(entry)
        self.assertEqual(qe.validate_fixture(fx), [])
        self.assertEqual(self.wiki_calls, [(QUESTION, 6)])  # once, at the fallback's depth
        self.assertEqual(
            [(c["query"], c["max_results"], c["site_bias"]) for c in fake.calls],
            [(QUESTION, 8, TRUSTED_DISCOVERY_SITE_SCOPE), (QUESTION, 8, None)],  # scoped first on case 0
        )
        self.assertEqual(set(fx["discovery_arms"]), {"scoped", "unscoped"})
        # Production's order since D98: scoped, then the unscoped fallback.
        self.assertEqual(fx["default_arm"], "fallback")
        self.assertEqual(fx["discovery_arms"]["scoped"]["search_text"], SCOPED_PREFIX + QUESTION)
        self.assertEqual(fx["discovery_arms"]["unscoped"]["search_text"], QUESTION)
        self.assertEqual(fx["discovery_arms"]["scoped"]["site_scope"], list(TRUSTED_DISCOVERY_SITE_SCOPE))
        self.assertEqual([a["ok"] for a in fx["discovery_attempts"]], [True, True])
        self.assertEqual(fx["production_depth"], {"wikipedia_api": 2, "duckduckgo": 6})
        by_url = {c["url"]: c for c in fx["candidates"]}
        self.assertEqual(len(by_url), len(fx["candidates"]))
        shared = by_url[WIKI_ROWS[0]["url"]]["retrieved"]
        self.assertEqual(
            sorted((h["adapter"], h.get("arm")) for h in shared),
            [("duckduckgo", "scoped"), ("duckduckgo", "unscoped"), ("wikipedia_api", None)],
        )
        self.assertTrue(all(c["label"] is None for c in fx["candidates"]))
        self.assertFalse(any(k.startswith("_") and k != "_adapter" for c in fx["candidates"] for k in c))

    def test_arm_order_alternates_by_case(self) -> None:
        entries = [_entry(self.tmp, "s25_a"), _entry(self.tmp, "s25_b")]
        fake = _FakeDiscovery()
        self.assertEqual(self._run(entries, fake), 0)
        self.assertEqual(
            [bool(c["site_bias"]) for c in fake.calls], [True, False, False, True]
        )

    def test_a_block_stops_the_run_and_the_same_command_resumes(self) -> None:
        entries = [_entry(self.tmp, "s25_a"), _entry(self.tmp, "s25_b")]
        fake = _FakeDiscovery(fail_on=2)
        self.assertEqual(self._run(entries, fake), 3)
        self.assertFalse(Path(entries[1]["fixture"]).exists())
        fx = self._fixture(entries[0])
        self.assertEqual(set(fx["discovery_arms"]), {"scoped"})
        failed = fx["discovery_attempts"][-1]
        self.assertEqual(
            (failed["arm"], failed["ok"], failed["outcome"], failed["http_status"], failed["block_cause"]),
            ("unscoped", False, "bot_challenge", 202, "provider_challenge"),
        )
        self.assertTrue(any("capture incomplete" in e for e in qe.validate_fixture(fx)))
        self.assertFalse(any(h.get("arm") == "unscoped" for c in fx["candidates"] for h in c["retrieved"]))

        # Within Qube's 30-minute backoff the tool does not search at all.
        blocked_at = self.tool._utc_epoch(failed["searched_at"])
        retry = _FakeDiscovery()
        self.assertEqual(self._run(entries, retry, now=blocked_at + 600), 3)
        self.assertEqual(retry.calls, [])

        # After it, only the missing arm and the next case run; Wikipedia is not searched again for s25_a.
        wiki_before = len(self.wiki_calls)
        self.assertEqual(self._run(entries, retry, now=blocked_at + 1801), 0)
        self.assertEqual([bool(c["site_bias"]) for c in retry.calls], [False, False, True])
        self.assertEqual(len(self.wiki_calls), wiki_before + 1)
        for entry in entries:
            self.assertEqual(qe.validate_fixture(self._fixture(entry)), [], entry["id"])
        self.assertEqual([a["ok"] for a in self._fixture(entries[0])["discovery_attempts"]], [True, False, True])

    def test_a_fallback_answer_is_not_an_arm(self) -> None:
        entry = _entry(self.tmp)
        fake = _FakeDiscovery(fail_on=1, fallback=True)
        self.assertEqual(self._run([entry], fake), 3)
        fx = self._fixture(entry)
        self.assertEqual(fx["discovery_arms"], {})
        failed = fx["discovery_attempts"][0]
        # The record names DuckDuckGo's own outcome, not the fallback's.
        self.assertEqual(
            (failed["provider"], failed["outcome"], failed["http_status"], failed["block_cause"], failed["ok"]),
            ("wikipedia", "bot_challenge", 202, "provider_challenge", False),
        )

    def test_an_empty_results_page_is_an_arm(self) -> None:
        entry = _entry(self.tmp)

        def empty(query, *, max_results=5, site_bias=None, **_kw):
            return DiscoveryResult(
                candidates=(), raw_rows=(),
                search_outcome=SearchOutcome(kind=SearchOutcomeKind.NO_RESULTS, http_status=200),
            )

        self.assertEqual(self._run([entry], empty), 0)
        fx = self._fixture(entry)
        self.assertEqual(qe.validate_fixture(fx), [])
        self.assertEqual({a: r["rows"] for a, r in fx["discovery_arms"].items()}, {"scoped": 0, "unscoped": 0})

    def test_a_one_arm_fixture_is_not_replaced_without_force(self) -> None:
        entry = _entry(self.tmp)
        Path(entry["fixture"]).write_text(json.dumps({"id": "s25_fx", "candidates": []}), encoding="utf-8")
        fake = _FakeDiscovery()
        self.assertEqual(self._run([entry], fake), 2)
        self.assertEqual(fake.calls, [])

    def test_the_next_search_waits_for_the_pause(self) -> None:
        fx = {"discovery_attempts": [{"searched_at": "2026-12-01T10:00:00Z", "ok": True, "arm": "scoped"}]}
        at = self.tool._utc_epoch("2026-12-01T10:00:00Z")
        self.assertEqual(self.tool.trusted_arms_wait([fx], pause=300.0, now=at + 100), (200.0, None))
        self.assertEqual(self.tool.trusted_arms_wait([fx], pause=300.0, now=at + 400), (0.0, None))
        self.assertEqual(self.tool.trusted_arms_wait([], pause=300.0, now=at), (0.0, None))
        self.assertEqual(self.tool.TRUSTED_ARMS_MIN_PAUSE_S, 300.0)


def _two_arm_fixture() -> dict:
    """Wikipedia rows (no arm), 8 scoped and 7 unscoped DuckDuckGo hits.

    The scoped arm's first hit is the first Wikipedia row (one candidate, two hits).
    """
    candidates = []
    for i in range(3):
        candidates.append({
            "title": f"Wiki {i}", "url": f"https://en.wikipedia.org/wiki/W{i}", "_adapter": "wikipedia_api",
            "label": "partial", "retrieved": [{"query": "production", "adapter": "wikipedia_api", "rank": i}],
        })
    for i in range(7):
        candidates.append({
            "title": f"Scoped {i}", "url": f"https://www.agency{i}.gov/page", "_adapter": "duckduckgo",
            "label": "irrelevant",
            "retrieved": [{"query": "production", "adapter": "duckduckgo", "rank": i + 1, "arm": "scoped"}],
        })
    for i in range(7):
        candidates.append({
            "title": f"Unscoped {i}", "url": f"https://www.gov.uk/page{i}", "_adapter": "duckduckgo",
            "label": "relevant",
            "retrieved": [{"query": "production", "adapter": "duckduckgo", "rank": i, "arm": "unscoped"}],
        })
    # The first Wikipedia row is also the scoped arm's first DuckDuckGo hit.
    candidates[0]["retrieved"].append({"query": "production", "adapter": "duckduckgo", "rank": 0, "arm": "scoped"})
    return {
        "schema_version": 2,
        "id": "s25_two_arms",
        "path": "trusted_knowledge",
        "category": "official_rules",
        "query_raw": f"@[tool:trusted] {QUESTION}",
        "query_clean": QUESTION,
        "retrieval_query": QUESTION,
        "budget": 3,
        "captured_at": "2026-12-01T10:00:00+0000",
        "production_depth": {"wikipedia_api": 2, "duckduckgo": 6},
        "default_arm": "scoped",
        "discovery_arms": {
            "scoped": {"searched_at": "2026-12-01T10:00:00Z", "search_text": SCOPED_PREFIX + QUESTION},
            "unscoped": {"searched_at": "2026-12-01T10:05:00Z", "search_text": QUESTION},
        },
        "candidates": candidates,
    }


class ArmReplayTests(unittest.TestCase):
    def test_the_default_pool_is_the_scoped_arm(self) -> None:
        fx = _two_arm_fixture()
        default = [r["title"] for r in qe.fixture_pool(fx)]
        self.assertEqual(default, [r["title"] for r in qe.fixture_pool(fx, discovery_arm="scoped")])
        # Wikipedia rank 0 and 1 (depth 2), then the scoped hits at ranks 1-5 (depth 6).
        self.assertEqual(default, ["Wiki 0", "Wiki 1", "Scoped 0", "Scoped 1", "Scoped 2", "Scoped 3", "Scoped 4"])

    def test_the_unscoped_arm(self) -> None:
        fx = _two_arm_fixture()
        pool = [r["title"] for r in qe.fixture_pool(fx, discovery_arm="unscoped")]
        self.assertEqual(pool, ["Wiki 0", "Wiki 1"] + [f"Unscoped {i}" for i in range(6)])
        full = qe.fixture_pool(fx, discovery_arm="unscoped", pool_mode="full")
        self.assertEqual(sum(1 for r in full if r["title"].startswith("Scoped")), 0)
        self.assertEqual(len(full), 3 + 7)

    def test_an_unknown_arm_is_refused(self) -> None:
        with self.assertRaises(ValueError):
            qe.fixture_pool(_two_arm_fixture(), discovery_arm="both")

    def test_one_arm_fixtures_keep_their_pool(self) -> None:
        corpus = qe.load_json("eval/retrieval_corpus/v1_knowledge_quality.json")
        trusted = [e for e in corpus["queries"] if e.get("path") == "trusted_knowledge"]
        self.assertEqual(len(trusted), 5)
        for entry in trusted:
            fx = qe.load_json(entry["fixture"])
            self.assertNotIn("discovery_arms", fx)
            self.assertIsNone(qe.fixture_discovery_arm(fx, "unscoped"))
            for mode in qe.POOL_MODES:
                want = qe.fixture_pool(fx, pool_mode=mode)
                for arm in (None, "scoped", "unscoped"):
                    self.assertEqual(qe.fixture_pool(fx, pool_mode=mode, discovery_arm=arm), want, (entry["id"], arm))
            report = qe.evaluate_fixture(fx, ranker="token", discovery_arm="unscoped")
            self.assertNotIn("discovery_arm", report)

    def test_reports_name_the_arm_and_rebuild_its_pool(self) -> None:
        fx = _two_arm_fixture()
        for arm in ("scoped", "unscoped"):
            report = qe.evaluate_fixture(fx, ranker="token", discovery_arm=arm)
            self.assertEqual(report["discovery_arm"], arm)
            spec = qe.run_pool_spec({}, {**report, "replay_merge": True})
            self.assertEqual(spec["discovery_arm"], arm)
            self.assertEqual(len(qe.fixture_pool(fx, **qe._pool_args(spec))), report["pool_size"])
        self.assertEqual(qe.evaluate_fixture(fx, ranker="token")["discovery_arm"], "scoped")
        union = qe.shared_pool(fx, [{"discovery_arm": "scoped"}, {"discovery_arm": "unscoped"}])
        self.assertEqual(len(union), 2 + 5 + 6)

    def test_validation(self) -> None:
        self.assertEqual(qe.validate_fixture(_two_arm_fixture()), [])
        fx = _two_arm_fixture()
        del fx["discovery_arms"]["unscoped"]
        errors = qe.validate_fixture(fx)
        self.assertTrue(any("capture incomplete" in e and "unscoped" in e for e in errors), errors)
        self.assertTrue(any("does not record" in e for e in errors), errors)
        fx = _two_arm_fixture()
        fx["discovery_arms"]["both"] = {}
        fx["default_arm"] = "both"
        errors = qe.validate_fixture(fx)
        self.assertTrue(any("not in DISCOVERY_ARMS" in e for e in errors), errors)
        self.assertTrue(any("default_arm" in e for e in errors), errors)

    def test_the_eval_cli_picks_an_arm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fx_path = Path(tmp) / "s25_two_arms.json"
            fx_path.write_text(json.dumps(_two_arm_fixture()), encoding="utf-8")
            corpus = Path(tmp) / "corpus.json"
            corpus.write_text(json.dumps({"queries": [{"id": "s25_two_arms", "fixture": str(fx_path),
                                                       "path": "trusted_knowledge"}]}), encoding="utf-8")
            pools = {}
            for arm in (None, "scoped", "unscoped"):
                cmd = [sys.executable, str(ROOT / "tools" / "evaluate_knowledge_quality.py"),
                       "--corpus", str(corpus), "--ranker", "token", "--json"]
                if arm:
                    cmd += ["--trusted-arm", arm]
                proc = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=300)
                self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
                summary = json.loads(proc.stdout)
                result = summary["results"][0]
                pools[arm] = (result["discovery_arm"], result["pool_size"], result["relevant_in_pool"])
                self.assertEqual(summary.get("trusted_arm"), arm)
        self.assertEqual(pools[None], ("scoped", 7, 0))
        self.assertEqual(pools["scoped"], ("scoped", 7, 0))
        self.assertEqual(pools["unscoped"], ("unscoped", 8, 6))


class FrozenCorpusTests(unittest.TestCase):
    """The S25 cases, frozen before any capture (D93), and the labelling rule (D94)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
        cls.entries = cls.corpus["queries"]

    def test_five_single_turn_trusted_cases(self) -> None:
        self.assertEqual(self.corpus["frozen"], "2026-12-01")
        self.assertEqual(
            [e["id"] for e in self.entries],
            ["tnu_nhs_alcohol_units", "tnu_govuk_state_pension_age", "tnu_europa_roaming",
             "tnu_abs_population", "tnu_canada_parental_benefits"],
        )
        for e in self.entries:
            self.assertEqual((e["path"], e["tool"], e["multi_turn"]), ("trusted_knowledge", "trusted", False), e["id"])
            self.assertEqual(e["standalone_question"], e["query"], e["id"])  # one wording: two searches per case
            self.assertEqual(e["fixture"], f"eval/fixtures/knowledge_quality_trusted_non_us/{e['id']}.json")
            self.assertTrue(e["gold_subject"] and e["gold_facet"] and e["expected_sources"], e["id"])
        self.assertIn("another country's rule or figure", self.corpus["labelling"])

    def test_production_searches_the_question_as_written(self) -> None:
        tool = _load_capture_tool()
        for e in self.entries:
            plan = trusted_search_plan(tool.trusted_search_context(e["query"]))
            self.assertEqual(plan.search_query, e["query"], e["id"])
            self.assertTrue(has_retrieval_content(e["query"]), e["id"])
            self.assertFalse(needs_multilingual(e["query"]), e["id"])  # English: MiniLM-L-6 scores it

    def test_the_expected_sources_are_allowlisted_and_outside_the_scope(self) -> None:
        scope = TRUSTED_DISCOVERY_SITE_SCOPE
        for e in self.entries:
            for domain in e["expected_sources"]:
                self.assertTrue(is_allowlisted_url(f"https://www.{domain}/page"), (e["id"], domain))
                in_scope = any(domain == s or domain.endswith("." + s) for s in scope)
                self.assertFalse(in_scope, (e["id"], domain))


if __name__ == "__main__":
    unittest.main()
