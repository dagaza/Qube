"""Plan S42 (D102, D105-D107): the long-question general-web set and its capture.

``eval/retrieval_corpus/v1_web_long.json`` is frozen before any capture (D105).
``tools/capture_knowledge_fixture.py --web-arms`` captures both query variants of
each case as separate DuckDuckGo searches, at least 600 s apart, stopping at the
first failed search (D106). With ``--pages-dir`` it reads the production pool's
pages with production's fetcher and extractor into a store that stays out of
the repo; the fixture keeps per-page metadata only (D107). No test here makes a
live call: discovery and page fetches are fakes, and the pages are synthetic.

The 30 fixtures were captured live on 2026-12-02 in three sessions (D106,
D109): 60 DuckDuckGo searches, none blocked. Every row was labelled blind (D3)
by the model, with S2's rubric and D94. ``kq_s42_web_long_*`` hold the replays
(``--pool-mode widened``), each arm with its own wording.

Since S43 (D113), production drops the claim frame of 8 cases ("I've heard that
…"); ``tests/test_s43_claim_frames.py`` replays them against ``kq_s43_web_long_*``.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.knowledge import quality_eval as qe  # noqa: E402
from core.knowledge.discovery.types import CandidateUrl, DiscoveryResult  # noqa: E402
from core.knowledge.extractors.registry import extract_document  # noqa: E402
from core.knowledge.fetch.section_ranker import document_to_evidence_objects  # noqa: E402
from core.knowledge.fetch.types import FetchResult  # noqa: E402
from core.knowledge.search_outcome import SearchOutcome, SearchOutcomeKind  # noqa: E402
from core.retrieval_query_cleanup import strip_request_frames  # noqa: E402

CORPUS = ROOT / "eval" / "retrieval_corpus" / "v1_web_long.json"
OWNER_TURN = "web_long_claude_code_api_vs_subscription"
QUESTION = (
    "I've heard that my neighbour's Flombix 3 kettle needs descaling every week when the water is hard, "
    "and that vinegar damages its heating plate. Is that true, and what should I use instead?"
)
# What production searches since S43: the claim without its frame (D113).
SEARCHED = (
    "my neighbour's Flombix 3 kettle needs descaling every week when the water is hard, "
    "and that vinegar damages its heating plate. Is that true, and what should I use instead?"
)
STANDALONE = "How often should a Flombix 3 kettle be descaled, and is vinegar safe for it?"
# S42's cases whose production wording S43 changes (D113).
S43_CLAIM_FRAMED = frozenset({
    "web_long_claude_code_api_vs_subscription", "web_long_claim_iphone_overnight_charging",
    "web_long_claim_cast_iron_soap", "web_long_claim_germany_car_kit", "web_long_claim_heic_rename",
    "web_mid_claim_ev_charge_full", "web_long_abstain_pellingham_festival",
    "web_long_abstain_drennick_mower_slopes",
})
AD_URL = "https://duckduckgo.com/y.js?ad_domain=example.com&u3=x"


def _load_capture_tool():
    spec = importlib.util.spec_from_file_location(
        "capture_knowledge_fixture_s42", ROOT / "tools" / "capture_knowledge_fixture.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _words(text: str) -> int:
    return len(text.split())


def _page_html(n: int) -> str:
    """A synthetic article long enough for the extractor."""
    paragraphs = "".join(
        f"<p>Paragraph {i} of synthetic page {n}. Descaling a kettle removes limescale that builds up when "
        f"water is hard. Citric acid and a commercial descaler both dissolve the deposits; rinse the kettle "
        f"twice afterwards and boil fresh water once before use. This text exists only for tests.</p>"
        for i in range(6)
    )
    return (
        f"<html><head><title>Synthetic page {n}</title></head><body><article>"
        f"<h1>Synthetic page {n}</h1><h2>How often to descale</h2>{paragraphs}"
        f"<h2>What to use</h2>{paragraphs}</article></body></html>"
    )


def _serp(urls: list[str], *, outcome: SearchOutcome | None = None, provider: str = "duckduckgo") -> DiscoveryResult:
    candidates = tuple(
        CandidateUrl(url=u, title=f"Result {i}", snippet=f"snippet {i}", source=provider, rank=i)
        for i, u in enumerate(urls)
    )
    return DiscoveryResult(
        candidates=candidates,
        raw_rows=tuple({"title": c.title, "snippet": c.snippet, "url": c.url} for c in candidates),
        search_outcome=outcome or SearchOutcome(kind=SearchOutcomeKind.SERP_SUCCESS, http_status=200),
        provider_id=provider,
    )


# Ten production rows: an ad at rank 2, and ranks 8-9 outside the gated pool of 8.
PRODUCTION_URLS = [f"https://site{i}.example.org/page" for i in range(10)]
PRODUCTION_URLS[2] = AD_URL
STANDALONE_URLS = ["https://site0.example.org/page", "https://other.example.net/a", "https://other.example.net/b"]


class _FakeDiscovery:
    """Answers by query text; ``fail_on`` (1-based) answers a bot challenge."""

    def __init__(self, fail_on: int | None = None) -> None:
        self.calls: list[dict] = []
        self.fail_on = fail_on

    def __call__(self, query, *, max_results=5, site_bias=None, retrieval_profile=None, **_kw):
        self.calls.append({"query": query, "max_results": max_results, "profile": retrieval_profile})
        if self.fail_on is not None and len(self.calls) == self.fail_on:
            return DiscoveryResult(
                candidates=(), raw_rows=(),
                search_outcome=SearchOutcome(
                    kind=SearchOutcomeKind.BOT_CHALLENGE, http_status=202,
                    bot_challenge_signals=("marker:anomaly-modal",), failure_sentinel_reason="ddg_bot_challenge",
                ),
                provider_id="duckduckgo",
            )
        return _serp(STANDALONE_URLS if query == STANDALONE else PRODUCTION_URLS)


class _FakeFetch:
    """Serves synthetic pages; ``site3`` answers 403 and ``site5`` serves a page with no text."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def __call__(self, url, *, egress_policy=None, max_fetch_bytes=None, timeout=10.0, **_kw):
        self.calls.append({"url": url, "max_fetch_bytes": max_fetch_bytes, "timeout": timeout,
                           "egress_max": getattr(egress_policy, "max_response_bytes", None)})
        if "site3." in url:
            return FetchResult(url=url, final_url=url, success=False, failure_reason="http_error", status_code=403,
                               content_type_header="text/html", html=None, fetch_tier="http", total_bytes=771)
        n = int(url.split("site")[1].split(".")[0])
        html = "<html><body></body></html>" if n == 5 else _page_html(n)
        return FetchResult(url=url, final_url=url, success=True, failure_reason=None, status_code=200,
                           content_type_header="text/html", html=html, fetch_tier="http",
                           total_bytes=len(html.encode("utf-8")))


def _entry(tmp: Path, case_id: str = "s42_fx", query: str = QUESTION) -> dict:
    return {
        "id": case_id,
        "fixture": str(tmp / f"{case_id}.json"),
        "path": "general_web",
        "category": "claim_check",
        "tool": "internet",
        "multi_turn": False,
        "query": query,
        "standalone_question": STANDALONE,
        "gold_subject": "Flombix 3 kettle",
        "gold_facet": "descaling",
    }


class FrozenSetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
        cls.cases = cls.corpus["queries"]

    def test_thirty_single_turn_general_web_cases(self) -> None:
        self.assertEqual(self.corpus["frozen"], "2026-12-02")
        self.assertEqual(len(self.cases), 30)
        ids = [c["id"] for c in self.cases]
        self.assertEqual(len(set(ids)), 30)
        for case in self.cases:
            self.assertEqual(case["path"], "general_web", case["id"])
            self.assertFalse(case["multi_turn"], case["id"])
            self.assertEqual(
                case["fixture"], f"eval/fixtures/knowledge_quality_web_long/{case['id']}.json", case["id"]
            )
            for key in ("query", "standalone_question", "gold_subject", "gold_facet"):
                self.assertTrue(str(case.get(key) or "").strip(), (case["id"], key))

    def test_the_categories(self) -> None:
        counts: dict[str, int] = {}
        for case in self.cases:
            counts[case["category"]] = counts.get(case["category"], 0) + 1
        self.assertEqual(
            counts,
            {"claim_check": 8, "long_background": 8, "comparison": 6, "multi_question": 4, "abstain": 4},
        )
        self.assertGreaterEqual(counts["abstain"], 3)

    def test_the_lengths(self) -> None:
        mid = [c for c in self.cases if c.get("length_band") == "mid"]
        long_ = [c for c in self.cases if c.get("length_band") != "mid"]
        self.assertEqual(len(mid), 3)
        self.assertTrue(all(23 <= _words(c["query"]) <= 25 for c in mid))
        self.assertTrue(all(_words(c["query"]) >= 35 for c in long_))
        self.assertTrue(all(c["category"] != "abstain" for c in mid))

    def test_the_owner_turn_is_included_as_a_plain_web_turn(self) -> None:
        case = next(c for c in self.cases if c["id"] == OWNER_TURN)
        self.assertEqual(_words(case["query"]), 42)
        self.assertTrue(case["query"].startswith("I've heard rumors that when using Claude Code over API"))
        self.assertNotIn("tool", case)  # the web toggle, no tool token (D103)
        tool = _load_capture_tool()
        self.assertEqual(tool.new_web_arms_fixture(case)["query_raw"], case["query"])

    def test_what_production_searches(self) -> None:
        # At capture, S5 stripped nothing. Since S43, production drops the claim
        # frame of 8 cases (D113); their fixtures keep the search as typed (D115).
        tool = _load_capture_tool()
        for case in self.cases:
            text = tool.web_search_text(case, "production")
            if case["id"] in S43_CLAIM_FRAMED:
                self.assertEqual(text, strip_request_frames(case["query"]), case["id"])
                self.assertLess(_words(text), _words(case["query"]), case["id"])
            else:
                self.assertEqual(text, case["query"], case["id"])
            self.assertNotEqual(tool.web_search_text(case, "standalone").lower(), text.lower(), case["id"])


class CaptureWebArmsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tool = _load_capture_tool()
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.pages = self.tmp / "pages"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run(self, entries, fake, *, fetch=None, now: float | None = None, pages: bool = True) -> int:
        self.fetch = fetch or _FakeFetch()
        patches = [
            patch("core.knowledge.discovery.discover_full", fake),
            patch("core.knowledge.fetch.engine.fetch_url", self.fetch),
            patch.object(self.tool.time, "sleep", lambda _s: None),
        ]
        if now is not None:
            patches.append(patch.object(self.tool.time, "time", lambda: now))
        for p in patches:
            p.start()
        try:
            return self.tool.run_web_arms(
                entries, depth=8, pause=0.0, force=False, pages_dir=self.pages if pages else None
            )
        finally:
            for p in reversed(patches):
                p.stop()

    def _fixture(self, entry) -> dict:
        return json.loads(Path(entry["fixture"]).read_text(encoding="utf-8"))

    def test_both_arms_and_the_production_pages(self) -> None:
        entry = _entry(self.tmp)
        fake = _FakeDiscovery()
        self.assertEqual(self._run([entry], fake), 0)
        fx = self._fixture(entry)
        self.assertEqual(qe.validate_fixture(fx), [])
        self.assertEqual(
            [(c["query"], c["max_results"], c["profile"]) for c in fake.calls],
            [(SEARCHED, 8, "balanced"), (STANDALONE, 8, "balanced")],  # production first on case 0
        )
        self.assertEqual(set(fx["web_arms"]), {"production", "standalone"})
        self.assertEqual([a["ok"] for a in fx["discovery_attempts"]], [True, True])
        self.assertEqual(fx["web_arms"]["production"]["search_text"], SEARCHED)
        self.assertEqual(fx["adapter_queries"], {"production": {"duckduckgo": SEARCHED},
                                                 "standalone": {"duckduckgo": STANDALONE}})
        self.assertEqual(fx["discovery_provider"], {"production": "duckduckgo", "standalone": "duckduckgo"})
        self.assertEqual(fx["capture_profile"], "balanced")
        self.assertEqual(fx["production_depth"], {"duckduckgo": 4})
        self.assertEqual(fx["query_raw"], f"@[tool:internet] {QUESTION}")
        by_url = {c["url"]: c for c in fx["candidates"]}
        self.assertEqual(len(by_url), len(fx["candidates"]))
        self.assertEqual(
            sorted((h["query"], h["rank"]) for h in by_url[STANDALONE_URLS[0]]["retrieved"]),
            [("production", 0), ("standalone", 0)],
        )
        self.assertTrue(all(c["label"] is None for c in fx["candidates"]))

        # The replay's pools: the gated 8 production rows, and the standalone arm's.
        production_pool = qe.fixture_pool(fx, query_mode="production", pool_mode="widened")
        self.assertEqual([r["url"] for r in production_pool], PRODUCTION_URLS[:8])
        standalone_pool = qe.fixture_pool(fx, query_mode="standalone", pool_mode="widened")
        self.assertEqual([r["url"] for r in standalone_pool], STANDALONE_URLS)

        # Pages: the gated pool without the ad, read once each, under Balanced's budget.
        fetched = [c["url"] for c in self.fetch.calls]
        self.assertEqual(fetched, [u for u in PRODUCTION_URLS[:8] if u != AD_URL])
        self.assertTrue(all(c["max_fetch_bytes"] == 524_288 and c["egress_max"] == 524_288 for c in self.fetch.calls))
        self.assertTrue(all(c["timeout"] == 8.0 for c in self.fetch.calls))
        pages = fx["pages"]
        self.assertEqual((pages["store"], pages["arm"], pages["profile"]), ("s42_fx.json", "production", "balanced"))
        rows = {r["rank"]: r for r in pages["rows"]}
        self.assertEqual(sorted(rows), [0, 1, 3, 4, 5, 6, 7])
        self.assertEqual((rows[3]["ok"], rows[3]["failure_reason"], rows[3]["status_code"]), (False, "http_error", 403))
        self.assertEqual((rows[5]["ok"], rows[5]["failure_reason"]), (False, "empty_extract"))
        self.assertEqual(rows[5]["text_chars"], 0)
        for rank in (0, 1, 4, 6, 7):
            self.assertTrue(rows[rank]["ok"], rank)
            self.assertGreater(rows[rank]["sections"], 0)
            self.assertGreater(rows[rank]["text_chars"], 500)
            self.assertTrue(rows[rank]["extractor"])
        # The fixture holds no page text; the store does, matching each recorded hash.
        self.assertNotIn("descaling a kettle", json.dumps(fx).lower())
        store = json.loads((self.pages / "s42_fx.json").read_text(encoding="utf-8"))
        self.assertEqual([p["rank"] for p in store["pages"]], [0, 1, 3, 4, 5, 6, 7])
        for page in store["pages"]:
            self.assertEqual(self.tool._page_text_sha256(page["document"]), rows[page["rank"]]["text_sha256"])
        self.assertIsNone(next(p for p in store["pages"] if p["rank"] == 3)["document"])

    def test_a_block_stops_the_run_and_the_same_command_resumes(self) -> None:
        entries = [_entry(self.tmp, "s42_a"), _entry(self.tmp, "s42_b")]
        fake = _FakeDiscovery(fail_on=2)
        self.assertEqual(self._run(entries, fake), 3)
        self.assertEqual(len(fake.calls), 2)  # nothing is searched after the block
        self.assertFalse(Path(entries[1]["fixture"]).exists())
        fx = self._fixture(entries[0])
        self.assertEqual(set(fx["web_arms"]), {"production"})
        self.assertIn("pages", fx)  # read right after the production search
        failed = fx["discovery_attempts"][-1]
        self.assertEqual(
            (failed["arm"], failed["ok"], failed["outcome"], failed["http_status"], failed["block_cause"]),
            ("standalone", False, "bot_challenge", 202, "provider_challenge"),
        )
        self.assertTrue(any("capture incomplete: web arms" in e for e in qe.validate_fixture(fx)))
        self.assertFalse(any(h["query"] == "standalone" for c in fx["candidates"] for h in c["retrieved"]))

        # Within Qube's 30-minute backoff the tool does not search at all.
        blocked_at = self.tool._utc_epoch(failed["searched_at"])
        retry = _FakeDiscovery()
        self.assertEqual(self._run(entries, retry, now=blocked_at + 600), 3)
        self.assertEqual(retry.calls, [])

        # After it, only the missing arm and the next case run; s42_a's pages are not read again.
        self.assertEqual(self._run(entries, retry, now=blocked_at + 1801), 0)
        self.assertEqual([c["query"] for c in retry.calls], [STANDALONE, STANDALONE, SEARCHED])  # s42_b: standalone first
        self.assertEqual(len(self.fetch.calls), 7)  # s42_b's pool only
        for entry in entries:
            self.assertEqual(qe.validate_fixture(self._fixture(entry)), [], entry["id"])
        self.assertEqual([a["ok"] for a in self._fixture(entries[0])["discovery_attempts"]], [True, False, True])

    def test_missing_pages_are_read_on_resume_without_a_search(self) -> None:
        entry = _entry(self.tmp)
        self.assertEqual(self._run([entry], _FakeDiscovery(), pages=False), 0)
        self.assertNotIn("pages", self._fixture(entry))
        later = self.tool._utc_epoch(self._fixture(entry)["discovery_attempts"][-1]["searched_at"]) + 601
        again = _FakeDiscovery()
        self.assertEqual(self._run([entry], again, now=later), 0)
        self.assertEqual(again.calls, [])
        self.assertEqual(len(self._fixture(entry)["pages"]["rows"]), 7)

    def test_a_fallback_answer_is_not_an_arm(self) -> None:
        entry = _entry(self.tmp)

        def fallback(query, *, max_results=5, **_kw):
            outcome = SearchOutcome(
                kind=SearchOutcomeKind.SERP_SUCCESS, provider="wikipedia", fallback_from="duckduckgo",
                fallback_reason="bot_challenge",
                primary_outcome=SearchOutcome(kind=SearchOutcomeKind.BOT_CHALLENGE, http_status=202).to_dict(),
            )
            return _serp(["https://en.wikipedia.org/wiki/Kettle"], outcome=outcome, provider="wikipedia")

        self.assertEqual(self._run([entry], fallback), 3)
        fx = self._fixture(entry)
        self.assertEqual(fx["web_arms"], {})
        self.assertEqual(fx["candidates"], [])
        self.assertNotIn("pages", fx)
        self.assertEqual(
            (fx["discovery_attempts"][0]["provider"], fx["discovery_attempts"][0]["outcome"]),
            ("wikipedia", "bot_challenge"),
        )

    def test_an_older_web_fixture_is_not_replaced_without_force(self) -> None:
        entry = _entry(self.tmp)
        Path(entry["fixture"]).write_text(json.dumps({"id": "s42_fx", "candidates": []}), encoding="utf-8")
        fake = _FakeDiscovery()
        self.assertEqual(self._run([entry], fake), 2)
        self.assertEqual(fake.calls, [])

    def test_the_pause_is_at_least_600_seconds(self) -> None:
        self.assertEqual(self.tool.WEB_ARMS_MIN_PAUSE_S, 600.0)
        fx = {"discovery_attempts": [{"searched_at": "2026-12-02T10:00:00Z", "ok": True, "arm": "production"}]}
        at = self.tool._utc_epoch("2026-12-02T10:00:00Z")
        self.assertEqual(self.tool.trusted_arms_wait([fx], pause=600.0, now=at + 100), (500.0, None))

    def test_the_cli_enforces_the_pause_and_pairs_the_options(self) -> None:
        calls: list[dict] = []
        with patch.object(self.tool, "run_web_arms", lambda entries, **kw: calls.append(kw) or 0), \
                patch.object(sys, "argv", ["capture", "--corpus", str(CORPUS), "--web-arms", "--discovery-pause", "120",
                                           "--pages-dir", str(self.pages), "--case", OWNER_TURN]):
            self.assertEqual(self.tool.main(), 0)
        self.assertEqual(calls[0]["pause"], 600.0)
        self.assertEqual(calls[0]["pages_dir"], self.pages.resolve())
        self.assertEqual(len(calls[0]["corpus_entries"]), 30)
        with patch.object(sys, "argv", ["capture", "--corpus", str(CORPUS), "--pages-dir", str(self.pages),
                                        "--case", OWNER_TURN]), \
                patch("sys.stderr"), self.assertRaises(SystemExit):
            self.tool.main()


class PageRecordTests(unittest.TestCase):
    def test_the_stored_record_rebuilds_the_sections_production_ranks(self) -> None:
        tool = _load_capture_tool()
        document = extract_document(_page_html(1), "https://site1.example.org/page")
        record = json.loads(json.dumps(tool.page_document_record(document)))
        rebuilt = tool.page_document_from_record(record)
        self.assertEqual(tool.page_document_record(rebuilt), record)
        for question in (QUESTION, STANDALONE, "Flombix 3 kettle descaling"):
            original = document_to_evidence_objects(document, query=question, max_results=3)
            replayed = document_to_evidence_objects(rebuilt, query=question, max_results=3)
            self.assertGreater(len(original), 0)
            self.assertEqual(
                [(s.title, s.excerpt, s.source_id, s.publication_date) for s in original],
                [(s.title, s.excerpt, s.source_id, s.publication_date) for s in replayed],
            )

    def test_the_page_store_is_ignored_by_git(self) -> None:
        lines = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        self.assertIn("eval/fixtures/knowledge_quality_web_long/pages/", lines)


# (relevant, partial, irrelevant) per fixture, every candidate of both arms.
LABELS = {
    "web_long_claude_code_api_vs_subscription": (9, 5, 0),
    "web_long_claim_iphone_overnight_charging": (13, 0, 1),
    "web_long_claim_cast_iron_soap": (14, 1, 0),
    "web_long_claim_great_wall_space": (12, 0, 0),
    "web_long_claim_germany_car_kit": (9, 1, 0),
    "web_long_claim_heic_rename": (3, 10, 0),
    "web_long_claim_ecb_mortgage_rates": (6, 9, 0),
    "web_mid_claim_ev_charge_full": (9, 2, 0),
    "web_long_bg_water_softener_restart": (9, 7, 0),
    "web_long_bg_wifi_evening_drops": (8, 2, 0),
    "web_long_bg_sourdough_dense": (13, 0, 0),
    "web_long_bg_runner_outer_knee": (7, 5, 0),
    "web_long_bg_python2_script": (9, 3, 0),
    "web_long_bg_cup_flour_grams": (15, 1, 0),
    "web_long_bg_github_ssh_publickey": (9, 1, 0),
    "web_mid_bg_dishwasher_film": (12, 0, 0),
    "web_long_cmp_phev_vs_ev": (6, 2, 8),
    "web_long_cmp_postgres_vs_sqlite": (9, 4, 0),
    "web_long_cmp_mortgage_vs_index_fund": (14, 1, 0),
    "web_long_cmp_kindle_vs_kobo": (9, 2, 0),
    "web_long_cmp_heat_pump_vs_gas_boiler": (11, 2, 0),
    "web_mid_cmp_travel_insurance": (11, 1, 0),
    "web_long_multi_munich_venice_drive": (4, 11, 1),
    "web_long_multi_schengen_90_180": (13, 0, 0),
    "web_long_multi_espresso_descale": (15, 0, 0),
    "web_long_multi_backyard_chickens_england": (12, 0, 0),
    "web_long_abstain_veltrona_k7_firmware": (0, 0, 15),
    "web_long_abstain_pellingham_festival": (0, 0, 13),
    "web_long_abstain_quorvel_notes_sync": (0, 0, 15),
    "web_long_abstain_drennick_mower_slopes": (0, 0, 16),
}
BASELINES = ROOT / "eval" / "retrieval_corpus" / "baselines"
PAGES = ROOT / "eval" / "fixtures" / "knowledge_quality_web_long" / "pages"
# A page row is metadata: no title, section or text field (D107).
PAGE_ROW_KEYS = {
    "rank", "url", "final_url", "ok", "failure_reason", "error_type", "status_code", "tier", "total_bytes",
    "ms", "extractor", "extractor_version", "sections", "text_chars", "text_sha256",
}


class _Captured(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.entries = json.loads(CORPUS.read_text(encoding="utf-8"))["queries"]
        cls.fixtures = {e["id"]: qe.load_json(e["fixture"]) for e in cls.entries}

    @staticmethod
    def _run(name: str) -> dict:
        return json.loads((BASELINES / f"{name}.json").read_text(encoding="utf-8"))


class CapturedSetTests(_Captured):
    def test_every_case_holds_both_arms_from_duckduckgo(self) -> None:
        self.assertEqual(set(self.fixtures), set(LABELS))
        for fid, fx in self.fixtures.items():
            with self.subTest(fixture=fid):
                self.assertEqual(qe.validate_fixture(fx), [])
                self.assertEqual(sorted(fx["web_arms"]), ["production", "standalone"])
                self.assertEqual(fx["discovery_provider"], {"production": "duckduckgo", "standalone": "duckduckgo"})
                self.assertEqual((fx["capture_profile"], fx["production_depth"]), ("balanced", {"duckduckgo": 4}))
                attempts = fx["discovery_attempts"]
                self.assertEqual(sorted(a["arm"] for a in attempts), ["production", "standalone"])
                self.assertTrue(all(a["ok"] and a["rows"] == 8 and a["block_cause"] is None for a in attempts))
                self.assertEqual(
                    {a["arm"]: a["search_text"] for a in attempts},
                    {"production": fx["retrieval_query"], "standalone": fx["standalone_question"]},
                )

    def test_the_searches_kept_their_pause(self) -> None:
        tool = _load_capture_tool()
        stamps = sorted(a["searched_at"] for fx in self.fixtures.values() for a in fx["discovery_attempts"])
        self.assertEqual(len(stamps), 60)
        self.assertEqual((stamps[0], stamps[-1]), ("2026-12-02T08:44:18Z", "2026-12-02T18:49:12Z"))
        epochs = [tool._utc_epoch(s) for s in stamps]
        self.assertGreaterEqual(min(b - a for a, b in zip(epochs, epochs[1:])), 600.0)

    def test_the_fixtures_hold_page_metadata_only(self) -> None:
        rows = [r for fx in self.fixtures.values() for r in fx["pages"]["rows"]]
        self.assertEqual(len(rows), 240)
        self.assertEqual(sum(r["ok"] for r in rows), 179)
        self.assertEqual(
            Counter(r["failure_reason"] for r in rows if not r["ok"]),
            {"http_error": 43, "empty_extract": 13, "timeout": 3, "js_rendered": 2},
        )
        self.assertEqual(sum((r["total_bytes"] or 0) >= 524_288 for r in rows), 22)  # V160
        for fid, fx in self.fixtures.items():
            pages = fx["pages"]
            with self.subTest(fixture=fid):
                self.assertEqual((pages["store"], pages["arm"], pages["profile"]), (f"{fid}.json", "production", "balanced"))
                self.assertEqual((pages["max_fetch_bytes"], pages["timeout_s"]), (524_288, 8.0))
                self.assertEqual(
                    set(pages), {"store", "arm", "captured_at", "profile", "max_fetch_bytes", "timeout_s", "rows"}
                )
                for r in pages["rows"]:
                    self.assertEqual(set(r), PAGE_ROW_KEYS)
                    if r["ok"]:
                        self.assertGreater(r["text_chars"], 0)
                        self.assertRegex(r["text_sha256"], r"^[0-9a-f]{64}$")

    @unittest.skipUnless(PAGES.is_dir(), "the page store is local only (D107)")
    def test_the_local_page_store_matches_the_recorded_hashes(self) -> None:
        tool = _load_capture_tool()
        for fid, fx in self.fixtures.items():
            store = json.loads((PAGES / fx["pages"]["store"]).read_text(encoding="utf-8"))
            recorded = {r["rank"]: r["text_sha256"] for r in fx["pages"]["rows"]}
            with self.subTest(fixture=fid):
                self.assertEqual(sorted(p["rank"] for p in store["pages"]), sorted(recorded))
                for page in store["pages"]:
                    self.assertEqual(tool._page_text_sha256(page["document"]), recorded[page["rank"]])

    def test_no_local_paths_or_addresses(self) -> None:
        for entry in self.entries:
            text = (ROOT / entry["fixture"]).read_text(encoding="utf-8")
            outside_urls = re.sub(r'https?://[^\s"]+', "", text)  # tomsguide.com/home/… is a URL
            with self.subTest(fixture=entry["id"]):
                for local in ("/home/", "/Users/", "/tmp/", "\\Users\\"):
                    self.assertNotIn(local, outside_urls)
                emails = set(re.findall(r"[\w.+-]+@[\w-]+\.[\w.]+", text))
                self.assertLessEqual(emails, {"git@github.com"})


class LabelTests(_Captured):
    def test_every_row_is_labelled_by_the_model(self) -> None:
        totals = Counter()
        for fid, fx in self.fixtures.items():
            labels = Counter(c["label"] for c in fx["candidates"])
            with self.subTest(fixture=fid):
                self.assertEqual({c.get("label_source") for c in fx["candidates"]}, {"model"})
                self.assertEqual((labels["relevant"], labels["partial"], labels["irrelevant"]), LABELS[fid])
                self.assertEqual(sum(labels.values()), len(fx["candidates"]))
            totals.update(labels)
        self.assertEqual((totals["relevant"], totals["partial"], totals["irrelevant"]), (261, 70, 69))

    def test_the_abstain_cases_hold_no_useful_row(self) -> None:
        # D94: pages on other products or events, matching only on the facet.
        for fid, fx in self.fixtures.items():
            if fx["category"] == "abstain":
                self.assertEqual({c["label"] for c in fx["candidates"]}, {"irrelevant"}, fid)
                self.assertEqual(qe.derive_expect(fx["candidates"]), "insufficient", fid)


class BaselineTests(_Captured):
    MODES = ("production", "standalone")

    def test_token_baselines_are_todays_replay(self) -> None:
        # S43 changed the production wording of 8 cases (D113); their replay is
        # checked against kq_s43_web_long_* in tests/test_s43_claim_frames.py.
        for mode in self.MODES:
            run = self._run(f"kq_s42_web_long_token_{mode}")
            self.assertEqual((run["corpus"], run["ranker"], run["query_mode"], run["pool_mode"]),
                             ("eval/retrieval_corpus/v1_web_long.json", "token", mode, "widened"))
            stored = {r["id"]: r for r in run["results"]}
            self.assertEqual(set(stored), set(self.fixtures))
            for fid, fx in self.fixtures.items():
                if mode == "production" and fid in S43_CLAIM_FRAMED:
                    continue
                with self.subTest(mode=mode, fixture=fid):
                    rep = qe.evaluate_fixture(fx, ranker="token", query_mode=mode, pool_mode="widened")
                    self.assertEqual(rep["kept_titles"], stored[fid]["kept_titles"])
                    self.assertEqual(rep["pool_size"], stored[fid]["pool_size"])
                    self.assertEqual(rep["query"], stored[fid]["query"])

    def test_the_gate_with_the_reranker_on_each_arm(self) -> None:
        # ``--ranker ce --pool-mode widened``: pipeline_general_web's gate, MiniLM-L-6.
        # Long wording: 11 of 26 answerable cases sufficient; the short one 23 (V159).
        insufficient_today = {
            "claude_code_api_vs_subscription", "bg_water_softener_restart", "bg_wifi_evening_drops",
            "bg_sourdough_dense", "bg_runner_outer_knee", "bg_python2_script", "cmp_phev_vs_ev",
            "cmp_heat_pump_vs_gas_boiler", "multi_munich_venice_drive", "multi_backyard_chickens_england",
        }
        partial_today = {
            "claim_ecb_mortgage_rates", "mid_claim_ev_charge_full", "bg_cup_flour_grams",
            "cmp_postgres_vs_sqlite", "multi_schengen_90_180",
        }
        want = {
            "production": {
                "states": {"sufficient": 11, "partial": 5, "insufficient": 14},
                "kept": {"relevant": 32, "partial": 3},
                "recall": 0.44,
            },
            "standalone": {
                "states": {"sufficient": 24, "partial": 4, "insufficient": 2},
                "kept": {"relevant": 66, "partial": 4, "irrelevant": 3},
                "recall": 0.859,
            },
        }
        for mode in self.MODES:
            with self.subTest(mode=mode):
                run = self._run(f"kq_s42_web_long_ce_{mode}")
                self.assertEqual((run["ranker"], run["query_mode"], run["pool_mode"]), ("ce", mode, "widened"))
                self.assertEqual((run["evaluated"], run["failures"]), (30, []))
                results = {r["id"].replace("web_long_", "").replace("web_", ""): r for r in run["results"]}
                self.assertEqual(Counter(r["state"] for r in results.values()), want[mode]["states"])
                self.assertEqual(Counter(lab for r in results.values() for lab in r["kept_labels"]), want[mode]["kept"])
                self.assertAlmostEqual(run["aggregates"]["all"]["all"]["relevant_recall"], want[mode]["recall"], places=3)
        production = {r["id"].replace("web_long_", "").replace("web_", ""): r["state"]
                      for r in self._run("kq_s42_web_long_ce_production")["results"]}
        self.assertEqual({k for k, s in production.items() if s == "insufficient" and "abstain" not in k}, insufficient_today)
        self.assertEqual({k for k, s in production.items() if s == "partial"}, partial_today)

    def test_the_abstain_cases_under_each_wording(self) -> None:
        # Today's long wording abstains on all four; the short wording keeps generic
        # robot-mower and festival pages for two invented names (V159).
        for mode, want in (
            ("production", {"veltrona_k7_firmware": ("insufficient", []), "pellingham_festival": ("insufficient", []),
                            "quorvel_notes_sync": ("insufficient", []), "drennick_mower_slopes": ("insufficient", [])}),
            ("standalone", {"veltrona_k7_firmware": ("insufficient", []),
                            "pellingham_festival": ("partial", ["irrelevant"]),
                            "quorvel_notes_sync": ("insufficient", []),
                            "drennick_mower_slopes": ("sufficient", ["irrelevant", "irrelevant"])}),
        ):
            got = {
                r["id"].replace("web_long_abstain_", ""): (r["state"], r["kept_labels"])
                for r in self._run(f"kq_s42_web_long_ce_{mode}")["results"]
                if r["category"] == "abstain"
            }
            self.assertEqual(got, want, mode)


if __name__ == "__main__":
    unittest.main()
