"""Plan S49 (D125-D127): the long-question Evidence set and what its capture records.

``eval/retrieval_corpus/v1_evidence_long.json`` is frozen before any capture: 34
synthetic ``@evidence`` questions across 13 disciplines (the owner's 2026-12-07
turn is not a case, D125). The capture (``tools/capture_knowledge_fixture.py``)
also routes each case as its labelled discipline (``gold_discipline``), gives
Europe PMC a longer read timeout and records every adapter's wall time (V177),
and leaves out key-required adapters without a key, as production does (D35).
OpenAlex and Europe PMC rows carry the field's own words as ``subject_terms``
(V176), which nothing reads before S51. No test here makes a live call.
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
            if aid == "europe_pmc":
                self.assertEqual(kwargs["timeout"], self.tool.CAPTURE_TIMEOUT_S["europe_pmc"])
            else:
                self.assertNotIn("timeout", kwargs)
        # Adapters only in the gold arm are not in the default (production) pool.
        production_route = set(fixture["routes"]["production"][ROUTE_PRODUCTION])
        for cand in fixture["candidates"]:
            for hit in cand["retrieved"]:
                self.assertEqual(hit.get("route_added", False), hit["adapter"] not in production_route)
        self.assertEqual(self.tool._case_gold_discipline, [])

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


if __name__ == "__main__":
    unittest.main()
