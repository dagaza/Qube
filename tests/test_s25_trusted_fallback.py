"""Plan S25 (D98, D99): ``@trusted``'s unscoped fallback and the Wikipedia fallback's text.

D98: ``pipeline_trusted`` keeps D19's scoped DuckDuckGo search; when the
reranker judged the rows and they are not sufficient, one unscoped search
follows, and its new allowlisted rows are gated with the Wikipedia and scoped
rows. Without the reranker (the legacy path), after a blocked or failed scoped
search, or when the scoped gate is sufficient, nothing more is sent.
``quality_eval``'s ``fallback`` arm replays the same on two-arm fixtures.

D99 (V144): when DuckDuckGo fails, the Wikipedia discovery fallback searches
the question, not the ``site:`` clause.

The reranker, the searches and Wikipedia are faked: no test here loads a model
or makes a live call.
"""

from __future__ import annotations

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

from core.knowledge import pipeline_trusted  # noqa: E402
from core.knowledge import quality_eval as qe  # noqa: E402
from core.knowledge.discovery.duckduckgo import DuckDuckGoDiscovery  # noqa: E402
from core.knowledge.discovery.registry import _fallback_query_for_provider, discover_full_with_fallback  # noqa: E402
from core.knowledge.discovery.types import CandidateUrl, DiscoveryResult  # noqa: E402
from core.knowledge.discovery.wikipedia import WikipediaDiscovery  # noqa: E402
from core.knowledge.pipeline_trusted import TRUSTED_DISCOVERY_SITE_SCOPE, TrustedEvidencePipeline  # noqa: E402
from core.knowledge.ranking.sufficiency import Sufficiency, SufficiencyResult  # noqa: E402
from core.knowledge.ranking.web_gate import WebGateResult  # noqa: E402
from core.knowledge.search_outcome import SearchOutcome, SearchOutcomeKind  # noqa: E402
from core.knowledge.types import RetrievalContext, SERVICE_TRUSTED_KNOWLEDGE  # noqa: E402

QUESTION = "What is the State Pension age in the UK?"
SCOPED_TEXT = "site:wikipedia.org OR site:gov OR site:int OR site:edu " + QUESTION

WIKI = [
    {"title": "State Pension (United Kingdom)", "url": "https://en.wikipedia.org/wiki/State_Pension_(United_Kingdom)",
     "snippet": "The State Pension is a regular payment.", "_adapter": "wikipedia_api"},
]
SCOPED = [
    "https://www.ssa.gov/benefits/retirement/",
    "https://en.wikipedia.org/wiki/Pension",
]
UNSCOPED = [
    "https://www.gov.uk/state-pension-age",
    "https://www.ssa.gov/benefits/retirement/",  # also a scoped row
    "https://pension-helper.example.co.uk/state-pension-age",  # not on the allowlist
    "https://www.nhs.uk/live-well/",
]
# The fake reranker keeps these, best first; the gate is sufficient from two kept rows.
GOOD = ["https://www.gov.uk/state-pension-age", "https://en.wikipedia.org/wiki/State_Pension_(United_Kingdom)"]


def _outcome(kind: SearchOutcomeKind, **kw) -> SearchOutcome:
    return SearchOutcome(kind=kind, provider=kw.pop("provider", "duckduckgo"), **kw)


def _serp(urls: list[str], kind: SearchOutcomeKind = SearchOutcomeKind.SERP_SUCCESS, **kw) -> DiscoveryResult:
    candidates = tuple(
        CandidateUrl(url=u, title=f"Page {i}", snippet=f"About {QUESTION}", source="duckduckgo", rank=i)
        for i, u in enumerate(urls)
    )
    return DiscoveryResult(candidates=candidates, raw_rows=(), search_outcome=_outcome(kind, **kw),
                           provider_id=kw.get("provider", "duckduckgo"))


def _gate(rows, budget: int, state: Sufficiency) -> WebGateResult:
    suff = SufficiencyResult(state=state, kept_indices=(), strong_count=0, max_score=1.0, rationale=state.value)
    return WebGateResult(kept=list(rows)[:budget], survivors=list(rows), dropped=[], sufficiency=suff)


class FakeGate:
    """A stand-in for the reranker: keeps the rows in ``GOOD``; two or more is sufficient."""

    def __init__(self, *, available: bool = True, sufficient_from: int = 2) -> None:
        self.available = available
        self.sufficient_from = sufficient_from
        self.calls: list[list[str]] = []

    def __call__(self, question, rows, *, budget, **_kw):
        if not self.available:
            return None
        urls = [str(r.get("url")) for r in rows]
        self.calls.append(urls)
        kept = sorted((r for r in rows if r.get("url") in GOOD), key=lambda r: GOOD.index(r["url"]))
        if len(kept) >= self.sufficient_from:
            state = Sufficiency.SUFFICIENT
        else:
            state = Sufficiency.PARTIAL if kept else Sufficiency.INSUFFICIENT
        return _gate(kept, budget, state)


class FakeDiscovery:
    def __init__(self, scoped: DiscoveryResult, unscoped: DiscoveryResult | None = None) -> None:
        self.results = {True: scoped, False: unscoped}
        self.calls: list[tuple[str, tuple[str, ...] | None, int]] = []

    def __call__(self, query, *, max_results, site_bias=None, retrieval_profile=None):
        self.calls.append((query, site_bias, max_results))
        result = self.results[site_bias is not None]
        assert result is not None, "unexpected unscoped search"
        return result


def _ctx() -> RetrievalContext:
    return RetrievalContext(query=QUESTION, semantic_query=QUESTION, knowledge_service=SERVICE_TRUSTED_KNOWLEDGE)


class PipelineFallbackTests(unittest.TestCase):
    def _run(self, discovery: FakeDiscovery, gate: FakeGate | None = None, wiki=None):
        gate = gate or FakeGate()
        with patch.object(pipeline_trusted, "search_wikipedia", return_value=[dict(r) for r in (wiki or WIKI)]), \
                patch.object(pipeline_trusted, "discover_full_with_fallback", side_effect=discovery), \
                patch.object(pipeline_trusted, "gate_rows", side_effect=gate):
            bundle, diag, audit = TrustedEvidencePipeline().run(_ctx())
        return bundle, diag or {}, audit, gate

    def test_a_partial_scoped_gate_sends_one_unscoped_search(self) -> None:
        discovery = FakeDiscovery(_serp(SCOPED), _serp(UNSCOPED))
        bundle, diag, audit, gate = self._run(discovery)
        self.assertEqual(
            discovery.calls, [(QUESTION, TRUSTED_DISCOVERY_SITE_SCOPE, 6), (QUESTION, None, 6)]
        )
        # Wikipedia alone, then with the scoped rows, then with the unscoped arm's new allowlisted rows.
        self.assertEqual(gate.calls[-1], [WIKI[0]["url"], *SCOPED, UNSCOPED[0], UNSCOPED[3]])
        self.assertEqual(len(gate.calls), 3)
        self.assertEqual(diag["sufficiency"], "sufficient")
        self.assertEqual(
            diag["unscoped_fallback"],
            {"provider": "duckduckgo", "rows": 4, "new_allowlisted": 2, "used": True,
             "search_outcome": _outcome(SearchOutcomeKind.SERP_SUCCESS).to_dict()},
        )
        self.assertEqual([s.url for s in bundle.sources], GOOD)
        self.assertEqual(len(audit), len(WIKI) + len(SCOPED) + len(UNSCOPED))

    def test_the_diagnostic_holds_no_question_or_url(self) -> None:
        _bundle, diag, _audit, _gate = self._run(FakeDiscovery(_serp(SCOPED), _serp(UNSCOPED)))
        text = json.dumps(diag["unscoped_fallback"])
        self.assertNotIn("Pension", text)
        self.assertNotIn("://", text)

    def test_a_sufficient_scoped_gate_sends_nothing_more(self) -> None:
        discovery = FakeDiscovery(_serp([GOOD[0], *SCOPED]))
        _bundle, diag, _audit, _gate = self._run(discovery)
        self.assertEqual(len(discovery.calls), 1)
        self.assertNotIn("unscoped_fallback", diag)

    def test_the_legacy_path_sends_nothing_more(self) -> None:
        discovery = FakeDiscovery(_serp(SCOPED))
        _bundle, diag, _audit, _gate = self._run(discovery, FakeGate(available=False))
        self.assertEqual(len(discovery.calls), 1)
        self.assertNotIn("unscoped_fallback", diag)

    def test_a_blocked_or_handed_over_scoped_search_sends_nothing_more(self) -> None:
        blocked = _serp([], SearchOutcomeKind.BOT_CHALLENGE, http_status=202)
        handed = _serp(["https://en.wikipedia.org/wiki/Pension"], provider="wikipedia", fallback_from="duckduckgo")
        for scoped in (blocked, handed, _serp([], SearchOutcomeKind.NETWORK_ERROR), _serp([], SearchOutcomeKind.EMPTY_PARSE)):
            with self.subTest(outcome=scoped.search_outcome.kind, fallback_from=scoped.search_outcome.fallback_from):
                discovery = FakeDiscovery(scoped)
                _bundle, diag, _audit, _gate = self._run(discovery)
                self.assertEqual(len(discovery.calls), 1)
                self.assertNotIn("unscoped_fallback", diag)

    def test_an_empty_scoped_serp_still_falls_back(self) -> None:
        discovery = FakeDiscovery(_serp([], SearchOutcomeKind.NO_RESULTS), _serp(UNSCOPED))
        _bundle, diag, _audit, gate = self._run(discovery)
        self.assertEqual([c[1] for c in discovery.calls], [TRUSTED_DISCOVERY_SITE_SCOPE, None])
        self.assertEqual(gate.calls[-1], [WIKI[0]["url"], UNSCOPED[0], UNSCOPED[1], UNSCOPED[3]])
        self.assertTrue(diag["unscoped_fallback"]["used"])

    def test_nothing_new_keeps_the_scoped_gate(self) -> None:
        discovery = FakeDiscovery(_serp(SCOPED), _serp([SCOPED[0], UNSCOPED[2]]))
        bundle, diag, _audit, gate = self._run(discovery)
        self.assertEqual(len(gate.calls), 2)
        self.assertEqual(diag["unscoped_fallback"]["new_allowlisted"], 0)
        self.assertFalse(diag["unscoped_fallback"]["used"])
        self.assertEqual(diag["sufficiency"], "partial")
        self.assertEqual([s.url for s in bundle.sources], [GOOD[1]])

    def test_a_failed_fallback_search_is_recorded_and_changes_nothing(self) -> None:
        refused = DiscoveryResult(
            candidates=(),
            raw_rows=({"title": "", "snippet": "Internet search deferred: Qube's search budget."},),
            search_outcome=_outcome(SearchOutcomeKind.NO_RESULTS, failure_sentinel_reason="burst_budget_exhausted"),
            provider_id="duckduckgo",
        )
        bundle, diag, _audit, gate = self._run(FakeDiscovery(_serp(SCOPED), refused))
        self.assertEqual(len(gate.calls), 2)
        fallback = diag["unscoped_fallback"]
        self.assertEqual((fallback["rows"], fallback["used"]), (0, False))
        self.assertEqual(fallback["search_outcome"]["block_cause"], "qube_limit")
        self.assertEqual([s.url for s in bundle.sources], [GOOD[1]])


class WikipediaFallbackTextTests(unittest.TestCase):
    """V144 (D99): the Wikipedia fallback searches the question, other fallbacks keep the scope."""

    def setUp(self) -> None:
        from core.knowledge.discovery.backoff import reset_discovery_backoff
        from core.knowledge.discovery.cache import reset_discovery_cache

        reset_discovery_backoff()
        reset_discovery_cache()

    def test_the_fallback_query_per_provider(self) -> None:
        scope = TRUSTED_DISCOVERY_SITE_SCOPE
        self.assertEqual(_fallback_query_for_provider("wikipedia", QUESTION, scope), (QUESTION, None))
        self.assertEqual(_fallback_query_for_provider("wikipedia", QUESTION, None), (QUESTION, None))
        self.assertEqual(_fallback_query_for_provider("brave_search", QUESTION, scope), (SCOPED_TEXT, scope))

    @patch.object(WikipediaDiscovery, "discover_full")
    @patch.object(DuckDuckGoDiscovery, "discover_full")
    def test_a_blocked_scoped_search_hands_wikipedia_the_question(self, mock_ddg, mock_wiki) -> None:
        mock_ddg.return_value = DiscoveryResult(
            candidates=(),
            raw_rows=({"title": "", "snippet": "Internet search blocked: DuckDuckGo bot challenge."},),
            search_outcome=_outcome(SearchOutcomeKind.BOT_CHALLENGE, http_status=202,
                                    failure_sentinel_reason="ddg_bot_challenge"),
            provider_id="duckduckgo",
        )
        mock_wiki.return_value = _serp(["https://en.wikipedia.org/wiki/Pension"], provider="wikipedia")
        result = discover_full_with_fallback(QUESTION, max_results=6, site_bias=TRUSTED_DISCOVERY_SITE_SCOPE)
        self.assertEqual(result.provider_id, "wikipedia")
        mock_wiki.assert_called_once_with(QUESTION, max_results=6, site_bias=None)


def _row(title: str, url: str, adapter: str, hits: list[tuple[str, int, str | None]], label: str) -> dict:
    retrieved = []
    for a, r, arm in hits:
        hit = {"query": "production", "adapter": a, "rank": r}
        if arm:
            hit["arm"] = arm
        retrieved.append(hit)
    return {"title": title, "url": url, "snippet": title, "_adapter": adapter, "label": label, "retrieved": retrieved}


def _fixture(default_arm: str = "fallback") -> dict:
    return {
        "schema_version": 2,
        "id": "s25_fallback",
        "path": "trusted_knowledge",
        "category": "official_rules",
        "query_raw": QUESTION,
        "query_clean": QUESTION,
        "retrieval_query": QUESTION,
        "budget": 3,
        "captured_at": "2026-12-01T10:00:00+0000",
        "production_depth": {"wikipedia_api": 2, "duckduckgo": 6},
        "default_arm": default_arm,
        "discovery_arms": {
            "scoped": {"searched_at": "2026-12-01T10:00:00Z", "search_text": SCOPED_TEXT},
            "unscoped": {"searched_at": "2026-12-01T10:10:00Z", "search_text": QUESTION},
        },
        "candidates": [
            _row("Wiki", "https://en.wikipedia.org/wiki/W", "wikipedia_api", [("wikipedia_api", 0, None)], "partial"),
            _row("Scoped 0", "https://www.ssa.gov/a", "duckduckgo", [("duckduckgo", 0, "scoped")], "irrelevant"),
            # Found by both arms: one row, in the scoped arm's place.
            _row("Both", "https://www.gov.uk/both", "duckduckgo",
                 [("duckduckgo", 1, "scoped"), ("duckduckgo", 0, "unscoped")], "relevant"),
            _row("Unscoped 1", "https://www.gov.uk/u1", "duckduckgo", [("duckduckgo", 1, "unscoped")], "relevant"),
            _row("Unscoped 2", "https://www.nhs.uk/u2", "duckduckgo", [("duckduckgo", 2, "unscoped")], "relevant"),
        ],
    }


class StubRanker:
    """Keeps the first rows; ``states`` is what each call reports."""

    def __init__(self, *states: str) -> None:
        self.states = list(states)
        self.pools: list[list[str]] = []

    def __call__(self, query, rows, budget, path):
        self.pools.append([r["title"] for r in rows])
        return qe.RankerOutput(kept=list(rows)[:budget], rejected=list(rows)[budget:], state=self.states.pop(0))


class ReplayFallbackTests(unittest.TestCase):
    def test_the_fallback_pool_lists_scoped_rows_first(self) -> None:
        fx = _fixture()
        titles = lambda arm: [r["title"] for r in qe.fixture_pool(fx, discovery_arm=arm)]  # noqa: E731
        self.assertEqual(titles("scoped"), ["Wiki", "Scoped 0", "Both"])
        self.assertEqual(titles("unscoped"), ["Wiki", "Both", "Unscoped 1", "Unscoped 2"])
        self.assertEqual(titles("fallback"), ["Wiki", "Scoped 0", "Both", "Unscoped 1", "Unscoped 2"])
        self.assertEqual(titles(None), titles("fallback"))

    def test_a_partial_scoped_ranking_ranks_both_arms(self) -> None:
        for state in ("partial", "insufficient", "none"):
            with self.subTest(state=state):
                ranker = StubRanker(state, "sufficient")
                rep = qe.evaluate_fixture(_fixture(), ranker=ranker)
                self.assertEqual(ranker.pools, [["Wiki", "Scoped 0", "Both"],
                                                ["Wiki", "Scoped 0", "Both", "Unscoped 1", "Unscoped 2"]])
                self.assertEqual((rep["discovery_arm"], rep["trusted_fallback"]), ("fallback", True))
                self.assertEqual((rep["pool_size"], rep["relevant_in_pool"], rep["state"]), (5, 3, "sufficient"))

    def test_a_sufficient_or_unscored_scoped_ranking_stops(self) -> None:
        for state in ("sufficient", "unscored"):
            with self.subTest(state=state):
                ranker = StubRanker(state)
                rep = qe.evaluate_fixture(_fixture(), ranker=ranker)
                self.assertEqual(len(ranker.pools), 1)
                self.assertFalse(rep["trusted_fallback"])
                # The pool is what production saw: Wikipedia and the scoped rows.
                self.assertEqual((rep["pool_size"], rep["relevant_in_pool"]), (3, 1))

    def test_no_scoped_search_no_fallback(self) -> None:
        # Budget 1: Wikipedia's row fills it, so production sends no DuckDuckGo search.
        fx = _fixture()
        fx["budget"] = 1
        ranker = StubRanker("partial")
        rep = qe.evaluate_fixture(fx, ranker=ranker)
        self.assertFalse(rep["trusted_fallback"])

    def test_the_token_ranker_is_the_legacy_path(self) -> None:
        rep = qe.evaluate_fixture(_fixture(), ranker="token")
        self.assertEqual((rep["state"], rep["trusted_fallback"], rep["pool_size"]), ("unscored", False, 3))

    def test_a_stored_fallback_run_rebuilds_its_pool(self) -> None:
        fx = _fixture()
        for states, size in ((("partial", "sufficient"), 5), (("sufficient",), 3)):
            with self.subTest(states=states):
                rep = qe.evaluate_fixture(fx, ranker=StubRanker(*states))
                spec = qe.run_pool_spec({}, {**rep, "replay_merge": True})
                self.assertEqual(len(qe.fixture_pool(fx, **qe._pool_args(spec))), size)
                run = {"results": [{**rep, "id": fx["id"]}]}
                (again,), skipped = qe.shared_pool_reports({fx["id"]: fx}, [run])
                self.assertEqual(skipped, [])
                self.assertEqual(again[0]["abstain_correct"], rep["abstain_correct"])

    def test_validation_and_arms(self) -> None:
        self.assertEqual(qe.REPLAY_ARMS, ("scoped", "unscoped", "fallback"))
        self.assertEqual(qe.validate_fixture(_fixture()), [])
        self.assertEqual(qe.validate_fixture(_fixture("scoped")), [])
        errors = qe.validate_fixture(_fixture("both"))
        self.assertTrue(any("default_arm" in e for e in errors), errors)
        fx = _fixture()
        fx["discovery_arms"]["fallback"] = {}
        errors = qe.validate_fixture(fx)
        self.assertTrue(any("not in DISCOVERY_ARMS" in e for e in errors), errors)
        with self.assertRaises(ValueError):
            qe.fixture_pool(_fixture(), discovery_arm="both")

    def test_the_eval_cli_replays_the_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fx_path = Path(tmp) / "s25_fallback.json"
            fx_path.write_text(json.dumps(_fixture()), encoding="utf-8")
            corpus = Path(tmp) / "corpus.json"
            corpus.write_text(json.dumps({"queries": [{"id": "s25_fallback", "fixture": str(fx_path),
                                                       "path": "trusted_knowledge"}]}), encoding="utf-8")
            cmd = [sys.executable, str(ROOT / "tools" / "evaluate_knowledge_quality.py"),
                   "--corpus", str(corpus), "--ranker", "token", "--trusted-arm", "fallback"]
            text = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=300)
            self.assertEqual(text.returncode, 0, text.stderr[-2000:])
            self.assertIn("arm=fallback fallback=no", text.stdout)
            proc = subprocess.run([*cmd, "--json"], capture_output=True, text=True, cwd=ROOT, timeout=300)
            self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
            result = json.loads(proc.stdout)["results"][0]
            self.assertEqual((result["discovery_arm"], result["trusted_fallback"]), ("fallback", False))


if __name__ == "__main__":
    unittest.main()
