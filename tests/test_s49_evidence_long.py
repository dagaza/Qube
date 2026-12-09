"""Plan S49 (D125-D127): the long-question Evidence set and what its capture records.

``eval/retrieval_corpus/v1_evidence_long.json`` is frozen before any capture: 34
synthetic ``@evidence`` questions across 13 disciplines (the owner's 2026-12-07
turn is not a case, D125). The capture (``tools/capture_knowledge_fixture.py``)
also routes each case as its labelled discipline (``gold_discipline``), gives
Europe PMC a longer read timeout and records every adapter's wall time (V177),
and leaves out key-required adapters without a key, as production does (D35).
OpenAlex and Europe PMC rows carry the field's own words as ``subject_terms``
(V176), which nothing reads before S51. The captured fixtures are labelled blind
by the model (S2's rubric, D94), and ``kq_s49_evidence_long_*`` hold the
baselines. S50's ``topic`` arm (D128) and S51's ``second`` arm (D131) later
added rows that only their searches found; the counts here are S49's own rows,
and those stages' tests count the rest. No
test here makes a live call or needs a model.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.knowledge import quality_eval as qe  # noqa: E402
from core.knowledge.adapters import europe_pmc, openalex  # noqa: E402
from core.knowledge.adapters.subject_terms import (  # noqa: E402
    MAX_SUBJECT_TERMS,
    europe_pmc_subject_terms,
    openalex_subject_terms,
    unique_terms,
)
from core.knowledge.scientific_adapters import (  # noqa: E402
    ROUTE_ARMS,
    ROUTE_GOLD_DISCIPLINE,
    ROUTE_NO_DISCIPLINE,
    ROUTE_PRODUCTION,
    discipline_ordered_adapters,
    scientific_adapter_routes,
)
from core.knowledge.scientific_discipline import (  # noqa: E402
    detect_scientific_discipline,
    preferred_adapters_for_discipline,
)

CORPUS = ROOT / "eval" / "retrieval_corpus" / "v1_evidence_long.json"
DISCIPLINES = {
    "medicine", "biology", "chemistry", "physics", "engineering", "computer_science",
    "mathematics", "psychology", "economics", "political_science", "sociology",
    "earth_environment", "humanities",
}
# The discipline id each labelled discipline's sources are routed as.
ROUTE_FOR = {"medicine": "biomedical", "mathematics": "general_science", "humanities": "general_science"}
ENABLED = (
    "pubmed", "nice", "cdc", "clinicaltrials_gov", "openfda", "openalex", "europe_pmc",
    "crossref", "arxiv", "inspire_hep",
)


def _load_capture_tool():
    spec = importlib.util.spec_from_file_location(
        "capture_knowledge_fixture_s49", ROOT / "tools" / "capture_knowledge_fixture.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FrozenSetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
        cls.cases = cls.corpus["queries"]

    def test_frozen_before_capture(self) -> None:
        self.assertEqual(self.corpus["frozen"], "2026-12-07")
        self.assertEqual(len(self.cases), 34)
        self.assertEqual(len({c["id"] for c in self.cases}), 34)

    def test_single_turn_evidence_cases_with_gold_fields(self) -> None:
        for case in self.cases:
            with self.subTest(case=case["id"]):
                self.assertEqual(case["path"], "scientific_evidence")
                self.assertEqual(case["tool"], "evidence")
                self.assertFalse(case["multi_turn"])
                self.assertEqual(
                    case["fixture"],
                    f"eval/fixtures/knowledge_quality_evidence_long/{case['id']}.json",
                )
                for key in ("query", "standalone_question", "gold_subject", "gold_facet"):
                    self.assertTrue(str(case[key]).strip(), key)
                self.assertNotEqual(case["query"], case["standalone_question"])

    def test_every_discipline_at_least_twice(self) -> None:
        counts = Counter(c["discipline"] for c in self.cases if c["category"] != "abstain")
        self.assertEqual(set(counts), DISCIPLINES)
        self.assertTrue(all(n >= 2 for n in counts.values()), counts)

    def test_lengths(self) -> None:
        bands = Counter(c["length_band"] for c in self.cases)
        self.assertEqual(bands, Counter({"long": 24, "mid": 10}))
        for case in self.cases:
            words = len(case["query"].split())
            with self.subTest(case=case["id"], words=words):
                if case["length_band"] == "mid":
                    self.assertTrue(16 <= words <= 20)
                else:
                    self.assertTrue(22 <= words <= 30)

    def test_shapes_and_abstain_cases(self) -> None:
        shapes = Counter(s for c in self.cases for s in c["shapes"])
        self.assertEqual(shapes["abstain"], 4)
        self.assertGreaterEqual(shapes["acronym"], 7)
        self.assertGreaterEqual(shapes["lay_term"], 8)
        self.assertGreaterEqual(shapes["plural"], 20)
        for case in self.cases:
            abstain = "abstain" in case["shapes"]
            with self.subTest(case=case["id"]):
                self.assertEqual(case["category"] == "abstain", abstain)
                self.assertEqual(case["gold_field_terms"] == [], abstain)

    def test_gold_route_is_a_discipline_production_routes_as(self) -> None:
        for case in self.cases:
            with self.subTest(case=case["id"]):
                route = case["gold_route_discipline"]
                self.assertEqual(route, ROUTE_FOR.get(case["discipline"], case["discipline"]))
                self.assertTrue(preferred_adapters_for_discipline(route))
        # "medicine" is a pack id production never detects, and not PubMed-eligible.
        self.assertEqual(detect_scientific_discipline("cancer treatment").discipline, "biomedical")
        self.assertNotIn("pubmed", discipline_ordered_adapters(ENABLED, discipline="medicine"))
        self.assertIn("pubmed", discipline_ordered_adapters(ENABLED, discipline="biomedical"))

    def test_today_every_question_is_searched_whole(self) -> None:
        """V173 on the set: the planner's keyword query is the whole question."""
        from core.knowledge.scientific_query_planner import plan_scientific_query

        for case in self.cases:
            with self.subTest(case=case["id"]):
                plan = plan_scientific_query(case["query"])
                self.assertEqual(plan.keyword_query, case["query"].rstrip("?"))


class SubjectTermsTests(unittest.TestCase):
    def test_unique_terms(self) -> None:
        self.assertEqual(
            unique_terms(["Heat  transfer", "heat transfer", "", None, 3, "Fluid dynamics"]),
            ("Heat transfer", "Fluid dynamics"),
        )
        self.assertEqual(len(unique_terms([f"t{i}" for i in range(40)])), MAX_SUBJECT_TERMS)

    def test_openalex_keywords_then_topics(self) -> None:
        work = {
            "keywords": [{"display_name": "Grain boundary"}, {"display_name": "Creep"}],
            "primary_topic": {"display_name": "High-temperature alloys"},
            "topics": [{"display_name": "High-temperature alloys"}, {"display_name": "Fatigue"}],
        }
        self.assertEqual(
            openalex_subject_terms(work),
            ("Grain boundary", "Creep", "High-temperature alloys", "Fatigue"),
        )
        self.assertEqual(openalex_subject_terms({}), ())

    def test_europe_pmc_keywords_then_mesh(self) -> None:
        entry = {
            "keywordList": {"keyword": ["Sleep", "Memory consolidation"]},
            "meshHeadingList": {"meshHeading": [{"descriptorName": "Sleep"}, {"descriptorName": "Adolescent"}]},
        }
        self.assertEqual(europe_pmc_subject_terms(entry), ("Sleep", "Memory consolidation", "Adolescent"))
        self.assertEqual(europe_pmc_subject_terms({"keywordList": "x"}), ())

    def test_openalex_rows_carry_terms_only_when_present(self) -> None:
        payload = {
            "results": [
                {"display_name": "Tagged", "abstract_inverted_index": {"text": [0]},
                 "keywords": [{"display_name": "Creep"}]},
                {"display_name": "Untagged", "abstract_inverted_index": {"text": [0]}},
            ]
        }

        class _Resp:
            def raise_for_status(self) -> None:
                return None

            def json(self):
                return payload

        with patch.object(openalex, "knowledge_get", return_value=_Resp()):
            rows = openalex.search_openalex("creep in alloys", max_results=2)
        self.assertEqual(rows[0]["subject_terms"], ("Creep",))
        self.assertNotIn("subject_terms", rows[1])

    def test_europe_pmc_rows_and_timeout(self) -> None:
        row = europe_pmc.row_from_europe_pmc_entry(
            {"title": "T", "abstractText": "A", "keywordList": {"keyword": ["Sleep"]}}
        )
        self.assertEqual(row["subject_terms"], ("Sleep",))
        self.assertNotIn("subject_terms", europe_pmc.row_from_europe_pmc_entry({"title": "T"}))
        seen = {}

        def fake_fetch(q, **kwargs):
            seen.update(kwargs)
            return {"resultList": {"result": []}}

        with patch.object(europe_pmc, "fetch_search_results", side_effect=fake_fetch):
            europe_pmc.search_europe_pmc("sleep and memory")
            self.assertEqual(seen["timeout"], 12.0)  # production's default is unchanged
            europe_pmc.search_europe_pmc("sleep and memory", timeout=60.0)
            self.assertEqual(seen["timeout"], 60.0)

    def test_preprint_adapters_pass_their_timeout_on(self) -> None:
        from core.knowledge.adapters import biorxiv, chembl, chemrxiv

        for module, fn, default in (
            (biorxiv, biorxiv.search_biorxiv, 12.0),
            (chemrxiv, chemrxiv.search_chemrxiv, 12.0),
            (chembl, chembl.search_chembl, 20.0),
        ):
            seen = []
            with self.subTest(adapter=module.__name__), patch.object(
                module, "fetch_search_results", side_effect=lambda q, **kw: seen.append(kw["timeout"]) or {}
            ):
                fn("sleep and memory")
                fn("sleep and memory", timeout=60.0)
                self.assertEqual(seen, [default, 60.0])  # production's default is unchanged

    def test_evidence_objects_ignore_the_field(self) -> None:
        """Nothing reads ``subject_terms`` before S51: evidence objects copy named fields."""
        from core.knowledge.bundle_builder import build_scientific_evidence_bundle

        row = {"title": "T", "snippet": "S", "url": "https://example.org/w", "_adapter": "openalex",
               "subject_terms": ("Creep",)}
        bundle = build_scientific_evidence_bundle(
            query_raw="q", query_resolved="q", kept_rows=[row], rejected_count=0, latency_ms=1.0,
            adapter_calls=("openalex",), stop_reason="test", medical_query=False,
        )
        self.assertNotIn("Creep", json.dumps([s.raw_metadata for s in bundle.sources], default=str))


class GoldRouteTests(unittest.TestCase):
    def test_override_matches_detection(self) -> None:
        query = "Does statin therapy reduce mortality in heart failure?"
        detected = detect_scientific_discipline(query).discipline
        self.assertEqual(
            discipline_ordered_adapters(ENABLED, discipline=detected),
            discipline_ordered_adapters(ENABLED, query=query),
        )

    def test_gold_arm_only_when_asked(self) -> None:
        query = "Why does concrete crack in old bridges?"
        routes = scientific_adapter_routes(ENABLED, query=query)
        self.assertEqual(set(routes), set(ROUTE_ARMS))
        routes = scientific_adapter_routes(ENABLED, query=query, gold_discipline="physics")
        self.assertEqual(set(routes), {ROUTE_PRODUCTION, ROUTE_NO_DISCIPLINE, ROUTE_GOLD_DISCIPLINE})
        self.assertEqual(routes[ROUTE_GOLD_DISCIPLINE], discipline_ordered_adapters(ENABLED, discipline="physics"))
        self.assertNotIn(ROUTE_GOLD_DISCIPLINE, ROUTE_ARMS)


class CaptureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tool = _load_capture_tool()
        self.calls: list[tuple[str, dict]] = []
        # The capture tool as S49 ran it: the biomedical route still searched
        # Europe PMC, the slow source these tests time (S53, D135, left it out).
        patcher = patch("core.knowledge.scientific_adapters.FIRST_SEARCH_EXCLUDED", frozenset())
        patcher.start()
        self.addCleanup(patcher.stop)

    def _fake_search(self, aid: str):
        def fn(q, **kwargs):
            self.calls.append((aid, dict(kwargs)))
            return [{"title": f"{aid} row", "url": f"https://example.org/{aid}", "snippet": "s"}]

        return fn

    def _capture(self, entry: dict) -> dict:
        def get_fn(aid):
            return self._fake_search(aid)

        with patch("core.knowledge.adapters.registry.get_search_function", side_effect=get_fn), \
                patch.object(self.tool, "_pace", lambda provider: None), \
                patch.object(self.tool, "_scientific_routes", side_effect=self._routes):
            return self.tool.capture_case(entry, depth=3)

    def _routes(self, query, gold_discipline=None):
        routes = {k: list(v) for k, v in scientific_adapter_routes(
            ENABLED, query=query, gold_discipline=gold_discipline).items()}
        return routes

    def test_gold_route_latency_timeout_and_key_skips(self) -> None:
        entry = {
            "id": "s49_case", "path": "scientific_evidence", "tool": "evidence",
            "query": "Which recent experiments measured the lifetime of free neutrons most precisely?",
            "standalone_question": "Precise measurements of the free neutron lifetime",
            "gold_route_discipline": "biomedical",
        }
        with patch("core.knowledge.adapter_key_gate.missing_required_key", side_effect=lambda a: a == "nice"):
            fixture = self._capture(entry)
        self.assertEqual(fixture["gold_route_discipline"], "biomedical")
        for variant in ("production", "standalone"):
            with self.subTest(variant=variant):
                routes = fixture["routes"][variant]
                self.assertIn(ROUTE_GOLD_DISCIPLINE, routes)
                self.assertIn("europe_pmc", routes[ROUTE_GOLD_DISCIPLINE])
                self.assertEqual(fixture["adapters_skipped_no_key"][variant], ["nice"])
                latency = fixture["adapter_latency_ms"][variant]
                self.assertNotIn("nice", latency)
                self.assertIn("europe_pmc", latency)
                self.assertTrue(all(isinstance(ms, float) for ms in latency.values()))
        self.assertNotIn("nice", {aid for aid, _ in self.calls})
        for aid, kwargs in self.calls:
            with self.subTest(adapter=aid):
                self.assertEqual(kwargs.get("timeout"), self.tool.CAPTURE_TIMEOUT_S.get(aid))
        # Adapters only in the gold arm are not in the default (production) pool.
        production_route = set(fixture["routes"]["production"][ROUTE_PRODUCTION])
        for cand in fixture["candidates"]:
            for hit in cand["retrieved"]:
                self.assertEqual(hit.get("route_added", False), hit["adapter"] not in production_route)
        self.assertEqual(self.tool._case_gold_discipline, [])

    def test_europe_pmc_gets_its_timeout_past_the_platform_cap(self) -> None:
        from core.knowledge import egress_policy

        cap = egress_policy.MAX_USER_TIMEOUT_SEC
        seen: dict[str, float] = {}

        def get_fn(aid):
            def fn(q, **kwargs):
                seen[aid] = egress_policy.cap_timeout(kwargs.get("timeout"))
                if aid == "europe_pmc":
                    raise RuntimeError("read timed out")
                return []

            return fn

        with patch("core.knowledge.adapters.registry.get_search_function", side_effect=get_fn), \
                patch.object(self.tool, "_pace", lambda provider: None):
            self.tool._query_scientific_adapters("neutron lifetime", ["openalex", "europe_pmc"], 3)
        self.assertEqual(seen["europe_pmc"], self.tool.CAPTURE_TIMEOUT_S["europe_pmc"])
        self.assertGreater(seen["europe_pmc"], cap)
        self.assertEqual(seen["openalex"], egress_policy.cap_timeout(None))
        self.assertEqual(egress_policy.MAX_USER_TIMEOUT_SEC, cap)  # restored, even after a raise
        self.assertIn("europe_pmc", self.tool._last_failed)
        self.assertIn("europe_pmc", self.tool._last_latency)

    def test_a_sweep_keeps_production_s_circuit_breaker_out_of_reach(self) -> None:
        import os

        from core.knowledge.host_scheduler import circuit_failure_threshold

        before = os.environ.get("QUBE_CIRCUIT_FAILURE_THRESHOLD")
        seen = []

        def get_fn(aid):
            def fn(q, **kwargs):
                seen.append(circuit_failure_threshold())
                raise RuntimeError("read timed out")

            return fn

        with patch("core.knowledge.adapters.registry.get_search_function", side_effect=get_fn), \
                patch.object(self.tool, "_pace", lambda provider: None):
            self.tool._query_scientific_adapters("q", ["crossref", "arxiv", "openalex", "pubmed"], 3)
        self.assertEqual(seen, [self.tool.CAPTURE_CIRCUIT_THRESHOLD] * 4)
        self.assertEqual(os.environ.get("QUBE_CIRCUIT_FAILURE_THRESHOLD"), before)

    def test_add_routes_fills_a_failed_adapter_and_keeps_the_gold_arm(self) -> None:
        entry = {
            "id": "s49_refill", "path": "scientific_evidence", "tool": "evidence",
            "query": "Which recent experiments measured the lifetime of free neutrons most precisely?",
            "standalone_question": "Precise measurements of the free neutron lifetime",
            "gold_route_discipline": "biomedical",
        }
        europe_pmc_calls = []

        def get_fn(aid):
            if aid != "europe_pmc":
                return self._fake_search(aid)

            def fn(q, **kwargs):
                europe_pmc_calls.append(q)
                if len(europe_pmc_calls) == 1:  # the production arm's call fails
                    raise RuntimeError("read timed out")
                return [{"title": f"europe_pmc row {len(europe_pmc_calls)}", "url": f"https://example.org/e{len(europe_pmc_calls)}"}]

            return fn

        with patch("core.knowledge.adapters.registry.get_search_function", side_effect=get_fn), \
                patch("core.knowledge.adapter_key_gate.missing_required_key", side_effect=lambda a: a == "nice"), \
                patch.object(self.tool, "_pace", lambda provider: None), \
                patch.object(self.tool, "_scientific_routes", side_effect=self._routes):
            fixture = self.tool.capture_case(entry, depth=3)
            self.assertEqual(fixture["deferred_adapters"], {"production": ["europe_pmc"]})
            self.tool.add_routes(fixture, depth=3)
        self.assertIn("nice", fixture["routes"]["production"][ROUTE_GOLD_DISCIPLINE])
        self.assertNotIn("nice", {aid for aid, _ in self.calls})  # the refill skips it too
        self.assertNotIn("deferred_adapters", fixture)
        self.assertEqual(len(europe_pmc_calls), 3)  # production failed, standalone, the refill
        for variant in ("production", "standalone"):
            with self.subTest(variant=variant):
                self.assertIn(ROUTE_GOLD_DISCIPLINE, fixture["routes"][variant])
                self.assertIn("europe_pmc", fixture["adapter_latency_ms"][variant])
        refilled = [
            hit for cand in fixture["candidates"] for hit in cand["retrieved"]
            if hit["adapter"] == "europe_pmc" and hit["query"] == "production"
        ]
        self.assertEqual(len(refilled), 1)
        self.assertTrue(refilled[0]["route_added"])  # Europe PMC is not on this question's route

    def test_add_routes_refills_an_arm_that_returned_nothing(self) -> None:
        fixture = {
            "id": "s49_empty_arm", "path": "scientific_evidence", "query_clean": "q", "retrieval_query": "q",
            "standalone_question": "an invented device's efficiency",
            "adapter_queries": {"production": {"openalex": "q"}, "standalone": {"openalex": "s"}},
            "routes": {"standalone": {ROUTE_PRODUCTION: ["openalex", "crossref"], ROUTE_NO_DISCIPLINE: ["openalex", "crossref"]}},
            "deferred_adapters": {"standalone": ["crossref"]},
            "candidates": [{"title": "p", "url": "https://example.org/p", "retrieved": [{"query": "production", "adapter": "openalex", "rank": 0}]}],
        }

        def get_fn(aid):
            return lambda q, **kwargs: [] if aid == "crossref" else [{"title": "x", "url": "https://example.org/x"}]

        with patch("core.knowledge.adapters.registry.get_search_function", side_effect=get_fn), \
                patch.object(self.tool, "_pace", lambda provider: None), \
                patch.object(self.tool, "_scientific_routes", side_effect=self._routes):
            self.tool.add_routes(fixture, depth=3)
        self.assertNotIn("deferred_adapters", fixture)  # crossref answered, with no rows
        self.assertIn("crossref", fixture["adapter_queries"]["standalone"])

    def test_real_routes_thread_the_gold_discipline(self) -> None:
        query = "Why do neutron lifetime measurements disagree?"
        self.assertNotIn(ROUTE_GOLD_DISCIPLINE, self.tool._scientific_routes(query))
        routes = self.tool._scientific_routes(query, "economics")
        self.assertEqual(routes[ROUTE_GOLD_DISCIPLINE][:1], list(preferred_adapters_for_discipline("economics"))[:1])

    def test_without_a_gold_discipline_nothing_changes(self) -> None:
        entry = {"id": "s49_plain", "path": "scientific_evidence", "tool": "evidence",
                 "query": "Why do neutron lifetime measurements disagree?"}
        fixture = self._capture(entry)
        self.assertNotIn("gold_route_discipline", fixture)
        self.assertEqual(set(fixture["routes"]["production"]), set(ROUTE_ARMS))


# (relevant, partial, irrelevant) per fixture, labelled blind by the model (D3, D94).
LABELS = {
    "ev_long_med_migraine_preventive": (9, 14, 52),
    "ev_long_med_lazy_eye_older": (13, 20, 50),
    "ev_long_med_glp1_heart": (2, 22, 48),
    "ev_long_bio_gut_after_antibiotics": (8, 9, 46),
    "ev_long_bio_ant_fungus": (5, 15, 36),
    "ev_long_bio_crispr_in_vivo": (5, 18, 37),
    "ev_long_chem_pfas_water": (6, 8, 48),
    "ev_long_chem_lithium_sulfur": (9, 11, 41),
    "ev_long_phys_neutron_lifetime": (22, 8, 24),
    "ev_long_phys_mond_galaxies": (12, 12, 23),
    "ev_long_phys_ghost_particles": (6, 15, 25),
    "ev_long_eng_concrete_cancer": (7, 13, 35),
    "ev_long_eng_printed_metal_fatigue": (8, 16, 22),
    "ev_long_cs_llm_making_up_facts": (22, 19, 25),
    "ev_long_cs_road_shortest_paths": (6, 25, 35),
    "ev_long_math_prime_gaps": (11, 8, 27),
    "ev_long_math_rubiks_cube": (4, 8, 21),
    "ev_long_psych_emdr_ptsd": (8, 12, 39),
    "ev_long_psych_growth_mindset": (10, 14, 30),
    "ev_long_econ_rates_house_prices": (4, 16, 57),
    "ev_long_econ_shrinking_packages": (6, 4, 68),
    "ev_long_econ_ubi_work": (6, 11, 62),
    "ev_long_pol_rcv_campaigns": (5, 8, 31),
    "ev_long_pol_feeds_polarization": (12, 17, 10),
    "ev_long_soc_remote_work_moves": (9, 1, 37),
    "ev_long_soc_young_adult_loneliness": (3, 11, 33),
    "ev_long_earth_city_cooling": (17, 16, 47),
    "ev_long_earth_alpine_glaciers": (6, 13, 60),
    "ev_long_hum_bronze_age_collapse": (14, 7, 20),
    "ev_long_hum_unwritten_languages": (2, 10, 36),
    "ev_long_abstain_invented_drug": (0, 0, 52),
    "ev_long_abstain_invented_compound": (0, 0, 47),
    "ev_long_abstain_invented_theory": (0, 0, 32),
    "ev_long_abstain_invented_device": (0, 0, 22),
}
BASELINES = ROOT / "eval" / "retrieval_corpus" / "baselines"
MODES = ("production", "standalone")


class _Captured(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.entries = json.loads(CORPUS.read_text(encoding="utf-8"))["queries"]
        cls.fixtures = {e["id"]: qe.load_json(e["fixture"]) for e in cls.entries}

    @staticmethod
    def _run(name: str) -> dict:
        return json.loads((BASELINES / f"{name}.json").read_text(encoding="utf-8"))

    @staticmethod
    def _s49_rows(fx: dict) -> list[dict]:
        # S49's own rows: those its production or standalone searches found. Rows that
        # only S50's topic search (D128) or S51's second search (D131) found are
        # labelled and counted in those stages' tests.
        return [c for c in fx["candidates"]
                if any(h["query"] not in ("topic", "second", "second_production") for h in c["retrieved"])]

    @staticmethod
    def _key(row: dict) -> str:
        # validate_fixture's identity: DOI, else URL, else title.
        return str(row.get("doi") or row.get("url") or row.get("title")).strip().lower()


class CapturedSetTests(_Captured):
    def test_every_fixture_is_complete_and_valid(self) -> None:
        self.assertEqual(set(self.fixtures), set(LABELS))
        self.assertEqual(sum(len(self._s49_rows(fx)) for fx in self.fixtures.values()), 1916)
        for fid, fx in self.fixtures.items():
            with self.subTest(fixture=fid):
                self.assertEqual(qe.validate_fixture(fx), [])
                self.assertFalse(fx.get("deferred_adapters"))
                for mode in MODES:
                    self.assertTrue(qe.fixture_has_routes(fx, mode))
                    self.assertIn(ROUTE_GOLD_DISCIPLINE, fx["routes"][qe.pool_variant(fx, mode)])


class LabelTests(_Captured):
    def test_every_row_is_labelled_by_the_model(self) -> None:
        totals = Counter()
        for fid, fx in self.fixtures.items():
            rows = self._s49_rows(fx)
            labels = Counter(c["label"] for c in rows)
            with self.subTest(fixture=fid):
                self.assertEqual({c.get("label_source") for c in fx["candidates"]}, {"model"})
                self.assertEqual((labels["relevant"], labels["partial"], labels["irrelevant"]), LABELS[fid])
                self.assertEqual(sum(labels.values()), len(rows))
            totals.update(labels)
        self.assertEqual((totals["relevant"], totals["partial"], totals["irrelevant"]), (257, 381, 1278))

    def test_the_abstain_cases_hold_no_useful_row(self) -> None:
        # D94: works on other compounds, drugs, theories or devices, matching only on the facet.
        for fid, fx in self.fixtures.items():
            if fid.startswith("ev_long_abstain_"):
                self.assertEqual({c["label"] for c in fx["candidates"]}, {"irrelevant"}, fid)
                self.assertEqual(qe.derive_expect(fx["candidates"]), "insufficient", fid)

    def test_the_search_gap(self) -> None:
        # Relevant rows in each wording's own pool (its production route, widened depth):
        # the long question's searches find 15 on the 30 answerable cases, the short one's 89;
        # 86 of those are rows only the short search found, on 27 cases.
        found = {mode: 0 for mode in MODES}
        gap = cases = 0
        for fid, fx in self.fixtures.items():
            if fid.startswith("ev_long_abstain_"):
                continue
            rel = {
                mode: {self._key(r) for r in qe.fixture_pool(fx, query_mode=mode, pool_mode="widened")
                       if r.get("label") == "relevant"}
                for mode in MODES
            }
            for mode in MODES:
                found[mode] += len(rel[mode])
            only_short = rel["standalone"] - rel["production"]
            gap += len(only_short)
            cases += bool(only_short)
        self.assertEqual((found["production"], found["standalone"], gap, cases), (15, 89, 86, 27))


class BaselineTests(_Captured):
    def test_token_baselines_are_todays_replay(self) -> None:
        for mode in MODES:
            run = self._run(f"kq_s49_evidence_long_token_{mode}")
            self.assertEqual((run["corpus"], run["ranker"], run["query_mode"], run["pool_mode"]),
                             ("eval/retrieval_corpus/v1_evidence_long.json", "token", mode, "widened"))
            stored = {r["id"]: r for r in run["results"]}
            self.assertEqual(set(stored), set(self.fixtures))
            for fid, fx in self.fixtures.items():
                with self.subTest(mode=mode, fixture=fid):
                    rep = qe.evaluate_fixture(fx, ranker="token", query_mode=mode, pool_mode="widened")
                    self.assertEqual(rep["kept_titles"], stored[fid]["kept_titles"])
                    self.assertEqual(rep["pool_size"], stored[fid]["pool_size"])
                    self.assertEqual(rep["query"], stored[fid]["query"])

    def test_the_gate_with_the_reranker_on_each_wording(self) -> None:
        # ``--ranker ce --pool-mode widened``: pipeline_scientific's gate, MiniLM-L-6.
        # Long wording: 1 of 30 answerable cases sufficient; the short one 27.
        want = {
            "production": {
                "states": {"sufficient": 1, "partial": 11, "insufficient": 22},
                "kept": {"relevant": 4, "partial": 10, "irrelevant": 10},
                "recall": 0.273,
            },
            "standalone": {
                "states": {"sufficient": 28, "partial": 1, "insufficient": 5},
                "kept": {"relevant": 47, "partial": 29, "irrelevant": 10},
                "recall": 0.660,
            },
        }
        for mode in MODES:
            with self.subTest(mode=mode):
                run = self._run(f"kq_s49_evidence_long_ce_{mode}")
                self.assertEqual((run["ranker"], run["query_mode"], run["pool_mode"]), ("ce", mode, "widened"))
                self.assertEqual((run["evaluated"], run["failures"]), (34, []))
                results = {r["id"]: r for r in run["results"]}
                self.assertEqual(set(results), set(self.fixtures))
                self.assertEqual(Counter(r["state"] for r in results.values()), want[mode]["states"])
                self.assertEqual(Counter(lab for r in results.values() for lab in r["kept_labels"]), want[mode]["kept"])
                self.assertAlmostEqual(run["aggregates"]["all"]["all"]["relevant_recall"], want[mode]["recall"], places=3)
        production = self._run("kq_s49_evidence_long_ce_production")["results"]
        self.assertEqual([r["id"] for r in production if r["state"] == "sufficient"], ["ev_long_phys_mond_galaxies"])

    def test_the_abstain_cases_under_each_wording(self) -> None:
        # The long wording abstains on all four. The short one keeps three perovskite-doping
        # works for the invented dopant, none naming it (V185).
        for mode, kept_on in (("production", {}), ("standalone", {"ev_long_abstain_invented_compound": 3})):
            results = {r["id"]: r for r in self._run(f"kq_s49_evidence_long_ce_{mode}")["results"]}
            for fid in (f for f in self.fixtures if f.startswith("ev_long_abstain_")):
                with self.subTest(mode=mode, fixture=fid):
                    rep = results[fid]
                    kept = kept_on.get(fid, 0)
                    self.assertEqual(rep["kept_labels"], ["irrelevant"] * kept)
                    self.assertEqual(rep["state"], "sufficient" if kept else "insufficient")
                    self.assertEqual(rep["abstained"], not kept)


if __name__ == "__main__":
    unittest.main()
