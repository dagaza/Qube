"""Plan S51 (D130): the field's words for a second scientific search, from the first results.

``core/knowledge/field_terms.py`` builds one second query from the first
(topic) pool's rows: the expanded acronym the rows define (spellings folded,
the majority form on a split), else the field term the reranker scores highest
against the question, plus the topic's facet words. Nothing is wired into
retrieval: ``tools/capture_knowledge_fixture.py --second-arm`` captures the
search as arm ``second``. D132 adds a guard: no second search when a subject
word the word list does not know is named by no first-pool row. The capture
(2026-12-08) and its labels are pinned below, and so is the capture of the
second search drawn from production's own first pool (arm
``second_production``, 2026-12-09); D133 keeps the search out of production.
No test makes a live call.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import discourse_acronyms as da  # noqa: E402
from core.knowledge import field_terms as ft  # noqa: E402
from core.knowledge import quality_eval as qe  # noqa: E402
from core.knowledge.ranking import rerank  # noqa: E402
from core.knowledge.scientific_adapters import ROUTE_PRODUCTION, scientific_adapter_routes  # noqa: E402
from core.knowledge.scientific_query_planner import plan_scientific_second_query  # noqa: E402
from core.knowledge.spelling import spelling_available  # noqa: E402

S49_CORPUS = ROOT / "eval" / "retrieval_corpus" / "v1_evidence_long.json"
FIXTURE_DIRS = (ROOT / "eval" / "fixtures" / "knowledge_quality_evidence_long",
                ROOT / "eval" / "fixtures" / "knowledge_quality")
WORD_LIST = unittest.skipUnless(spelling_available(), "pyspellchecker's word list is not installed")


def _row(title: str, snippet: str = "", terms: tuple[str, ...] = (), mesh: tuple[str, ...] = ()) -> dict:
    row = {"title": title, "snippet": snippet, "url": f"https://example.org/{abs(hash(title))}"}
    if terms:
        row["subject_terms"] = list(terms)
    if mesh:
        row["mesh_terms"] = list(mesh)
    return row


def _by_length(question, texts):
    """A stand-in reranker: the longest term scores highest."""
    return [float(len(t)) for t in texts]


class AcronymTests(unittest.TestCase):
    def test_public_helpers_match_the_history_extraction(self) -> None:
        text = "Effects of ranked choice voting (RCV) on campaigns. RCV (ranked choice voting) again."
        self.assertEqual(da.acronym_definitions_in(text), list(da._definitions_in(text)))
        self.assertTrue(da.is_acronym_token("GLP-1"))
        self.assertFalse(da.is_acronym_token("Glp"))

    def test_question_acronyms(self) -> None:
        question = "Do weekly GLP-1 injections help, and is EMDR better than talking therapy for PTSD?"
        self.assertEqual(ft.question_acronyms(question), ["GLP-1", "EMDR", "PTSD"])

    def test_spellings_fold_together(self) -> None:
        self.assertEqual(ft.fold_long_form("Eye Movement Desensitization and Reprocessing"),
                         ft.fold_long_form("eye movement desensitisation and reprocessing"))
        self.assertEqual(ft.fold_long_form("ranked-choice voting"), ft.fold_long_form("Ranked Choice Voting"))
        self.assertEqual(ft.fold_long_form("post-traumatic stress disorders"),
                         ft.fold_long_form("Post traumatic stress disorder"))

    def test_the_majority_form_wins_a_split(self) -> None:
        rows = [
            _row("A", "Universal basic income (UBI) pilots."),
            _row("B", "A universal basic income (UBI) trial."),
            _row("C", "An unconditional basic income (UBI) study."),
        ]
        self.assertEqual(ft.acronym_long_forms(rows, ["UBI"]), {"UBI": "Universal basic income"})

    def test_variants_count_as_one_form(self) -> None:
        rows = [
            _row("A", "Eye movement desensitization and reprocessing (EMDR) works."),
            _row("B", "Eye movement desensitisation and reprocessing (EMDR) works."),
            _row("C", "Eye-movement integration (EMI) is another."),
        ]
        self.assertEqual(ft.acronym_long_forms(rows, ["EMDR", "EMI", "PTSD"]),
                         {"EMDR": "Eye movement desensitization and reprocessing",
                          "EMI": "Eye-movement integration"})


@WORD_LIST
class CandidateTests(unittest.TestCase):
    QUESTION = "Do treatments for lazy eye still work in older children and adults?"

    def _topic(self):
        from core.retrieval_question_topic import question_topic

        return question_topic(self.QUESTION)

    def test_row_terms_once_each(self) -> None:
        row = _row("A", terms=("Amblyopia", "Vision"), mesh=("amblyopia", "Child"))
        self.assertEqual(ft.row_terms(row), ["Amblyopia", "Vision", "Child"])

    def test_shared_terms_that_add_a_word(self) -> None:
        rows = [
            _row("A", terms=("Amblyopia", "Lazy eye", "Optometry")),
            _row("B", terms=("amblyopia", "Lazy eye")),
            _row("C", terms=("Strabismus",)),
        ]
        terms = {t.term: t for t in ft.field_term_candidates(rows, self.QUESTION, self._topic())}
        self.assertIn("Amblyopia", terms)
        self.assertEqual((terms["Amblyopia"].rows, terms["Amblyopia"].rule), (2, "shared"))
        self.assertNotIn("Lazy eye", terms)  # the question says it already
        self.assertNotIn("Optometry", terms)  # one row, which does not name the rarest word

    def test_a_row_naming_the_rarest_words_offers_its_terms(self) -> None:
        rare = ft.rare_topic_words(self._topic())
        self.assertTrue(rare)
        rows = [_row(f"Patching for {' '.join(rare)}", terms=("Occlusion therapy",))]
        terms = {t.term: t for t in ft.field_term_candidates(rows, self.QUESTION, self._topic())}
        self.assertEqual(terms["Occlusion therapy"].rule, "named")

    def test_the_reranker_picks_the_term_and_the_facet_follows(self) -> None:
        rows = [
            _row("A", terms=("Amblyopia", "Vision disorders")),
            _row("B", terms=("Amblyopia", "Vision disorders")),
        ]
        search = ft.second_search(self.QUESTION, rows, score_terms=lambda q, t: [5.0 if x == "Amblyopia" else 1.0
                                                                                 for x in t])
        self.assertEqual((search.source, search.term, search.head), (ft.SOURCE_TERM, "Amblyopia", "Amblyopia"))
        self.assertEqual(search.facet, self._topic().facet)
        self.assertEqual(search.query, " ".join(["Amblyopia", *self._topic().facet]))
        self.assertEqual(set(search.candidates), {"Amblyopia", "Vision disorders"})

    def test_no_candidate_no_search(self) -> None:
        self.assertIsNone(ft.second_search(self.QUESTION, [_row("A", terms=("Optometry",))], score_terms=_by_length))

    def test_no_reranker_no_term(self) -> None:
        rows = [_row("A", terms=("Amblyopia",)), _row("B", terms=("Amblyopia",))]
        self.assertIsNone(ft.second_search(self.QUESTION, rows, score_terms=lambda q, t: None))

    def test_no_word_list_no_search(self) -> None:
        rows = [_row("A", terms=("Amblyopia",)), _row("B", terms=("Amblyopia",))]
        with patch("core.retrieval_question_topic.question_topic", return_value=None):
            self.assertIsNone(ft.second_search(self.QUESTION, rows, score_terms=_by_length))


@WORD_LIST
class UnnamedSubjectGuardTests(unittest.TestCase):
    """D132 (V198): an invented subject's pool shares broad terms without naming it."""

    QUESTION = "What do clinical trials show about zelvoraxine for migraine?"
    ROWS = [
        _row("Topiramate for the prevention of migraine", terms=("Migraine Disorders",)),
        _row("Outcome measures in migraine trials", terms=("Migraine Disorders", "Headache")),
    ]

    def _topic(self):
        from core.retrieval_question_topic import question_topic

        return question_topic(self.QUESTION)

    def test_a_subject_no_row_names_means_no_second_search(self) -> None:
        self.assertEqual(ft.unnamed_unknown_words(self.ROWS, self._topic()), ["zelvoraxine"])
        self.assertTrue(ft.field_term_candidates(self.ROWS, self.QUESTION, self._topic()))  # a term exists
        self.assertIsNone(ft.second_search(self.QUESTION, self.ROWS, score_terms=_by_length))

    def test_one_row_naming_it_is_enough(self) -> None:
        rows = [*self.ROWS, _row("Zelvoraxine in a phase 2 trial")]
        self.assertEqual(ft.unnamed_unknown_words(rows, self._topic()), [])
        search = ft.second_search(self.QUESTION, rows, score_terms=_by_length)
        self.assertEqual(search.term, "Migraine Disorders")

    def test_known_words_need_no_row(self) -> None:
        from core.retrieval_question_topic import question_topic

        topic = question_topic("Do treatments for lazy eye still work in older children and adults?")
        self.assertEqual(ft.unnamed_unknown_words([], topic), [])


@WORD_LIST
class AcronymSearchTests(unittest.TestCase):
    QUESTION = ("After switching to RCV in city elections, did campaigns get less negative, "
                "and did it help moderate candidates win?")

    def test_the_expansion_comes_first_and_needs_no_reranker(self) -> None:
        rows = [
            _row("A", "Ranked-choice voting (RCV) in US cities.", terms=("Local elections",)),
            _row("B", "ranked choice voting (RCV) and civility", terms=("Local elections",)),
        ]
        search = ft.second_search(self.QUESTION, rows, score_terms=lambda q, t: None)
        self.assertEqual(search.source, ft.SOURCE_ACRONYM)
        self.assertEqual(search.long_forms, {"RCV": "Ranked-choice voting"})
        self.assertIsNone(search.term)
        self.assertTrue(search.query.startswith("Ranked-choice voting"))
        self.assertIn("Local elections", search.candidates)

    def test_the_planner_sends_the_query_to_every_source(self) -> None:
        plan = plan_scientific_second_query("  Ranked-choice voting  negative? ")
        self.assertEqual((plan.keyword_query, plan.semantic_query), ("Ranked-choice voting negative",) * 2)
        self.assertIsNone(plan_scientific_second_query("   "))

    def test_the_pipeline_does_not_use_it_yet(self) -> None:
        source = (ROOT / "core" / "knowledge" / "pipeline_scientific.py").read_text(encoding="utf-8")
        self.assertNotIn("field_terms", source)
        self.assertNotIn("plan_scientific_second_query", source)


@WORD_LIST
@unittest.skipUnless(rerank.reranker_available(), "the reranker is not on disk")
class S49FitTests(unittest.TestCase):
    """The offline fit (§6 S51, Progress): the topic pool's second queries on S49."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.searches = {}
        for entry in json.loads(S49_CORPUS.read_text(encoding="utf-8"))["queries"]:
            fixture = qe.load_json(entry["fixture"])
            first = qe.fixture_pool(fixture, query_mode="topic", pool_mode="widened")
            cls.searches[entry["id"]] = ft.second_search(entry["query"], first)

    def test_which_cases_get_a_second_query(self) -> None:
        none = sorted(k.removeprefix("ev_long_") for k, v in self.searches.items() if v is None)
        self.assertEqual(none, [
            "abstain_invented_compound", "abstain_invented_device", "abstain_invented_drug",
            "abstain_invented_theory", "cs_llm_making_up_facts", "earth_city_cooling", "econ_shrinking_packages",
            "hum_bronze_age_collapse", "phys_neutron_lifetime",
        ])  # city cooling and the Bronze Age by D132's guard: British spellings the word list counts 0

    def test_acronyms_expand_where_the_pool_defines_them(self) -> None:
        acronym = {k.removeprefix("ev_long_"): v.long_forms for k, v in self.searches.items()
                   if v is not None and v.source == ft.SOURCE_ACRONYM}
        self.assertEqual(sorted(acronym), ["bio_crispr_in_vivo", "econ_ubi_work", "pol_rcv_campaigns",
                                           "psych_emdr_ptsd"])
        self.assertEqual(acronym["econ_ubi_work"], {"UBI": "universal basic income"})
        self.assertEqual(set(acronym["psych_emdr_ptsd"]), {"EMDR", "PTSD"})

    def test_queries_where_the_pool_was_on_topic(self) -> None:
        self.assertEqual(self.searches["ev_long_med_lazy_eye_older"].query, "amblyopia work older children")
        self.assertEqual(self.searches["ev_long_med_glp1_heart"].query, "GLP-1 receptor agonists")
        self.assertEqual(self.searches["ev_long_pol_rcv_campaigns"].query, "ranked-choice voting negative")


def _second_fixtures() -> dict[str, dict]:
    out = {}
    for folder in FIXTURE_DIRS:
        for path in sorted(folder.glob("*.json")):
            fixture = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(fixture.get("second"), dict):
                out[fixture["id"]] = fixture
    return out


def _merged(fixture: dict) -> dict:
    """The second search's hits counted as the first (topic) pool's: one merged pool."""
    fixture = copy.deepcopy(fixture)
    for cand in fixture["candidates"]:
        cand["retrieved"] = [dict(h, query="topic") if h.get("query") == "second" else h
                             for h in cand.get("retrieved") or []]
    return fixture


class S51CaptureTests(unittest.TestCase):
    """The live capture of the second search (2026-12-08, D131) and its blind labels (§6 S51, Progress)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.fixtures = _second_fixtures()

    def test_every_case_with_a_topic_arm_has_a_second_record(self) -> None:
        self.assertEqual(len(self.fixtures), 37)
        queried = {k for k, f in self.fixtures.items() if f["second"].get("query")}
        self.assertEqual(len(queried), 30)
        self.assertEqual(sorted(k for k in queried if not k.startswith("ev_long_")),
                         ["s13_econ_tariffs_gdp", "s13_qt_statistics_lagos", "sci_abstain_fictional_drug"])
        self.assertEqual({f["second"]["first_pool"] for f in self.fixtures.values()}, {"topic"})
        for key, fixture in self.fixtures.items():
            if fixture.get("category") == "abstain" and key.startswith("ev_long_"):
                self.assertIsNone(fixture["second"]["query"], key)

    def test_calls_and_unanswered_sources(self) -> None:
        calls = sum(len((f.get("adapter_queries") or {}).get("second") or {}) for f in self.fixtures.values())
        self.assertEqual(calls, 171)
        unanswered = {k: f["second"]["unanswered"] for k, f in self.fixtures.items() if f["second"].get("unanswered")}
        self.assertEqual(unanswered, {"ev_long_chem_pfas_water": ["chembl"]})
        for fixture in self.fixtures.values():
            query = fixture["second"].get("query")
            for adapter, sent in ((fixture.get("adapter_queries") or {}).get("second") or {}).items():
                self.assertEqual(sent, query, (fixture["id"], adapter))

    def test_the_new_rows_are_labelled_blind(self) -> None:
        labels = {"relevant": 0, "partial": 0, "irrelevant": 0}
        for fixture in self.fixtures.values():
            self.assertEqual(qe.validate_fixture(fixture), [], fixture["id"])
            for cand in fixture["candidates"]:
                hits = cand.get("retrieved") or []
                hits = [h for h in hits if h.get("query") != "second_production"]  # D132's later arm
                if hits and all(h.get("query") == "second" for h in hits):
                    labels[cand["label"]] += 1
        self.assertEqual(labels, {"relevant": 25, "partial": 162, "irrelevant": 674})

    def test_the_merged_pools_hold_more_relevant_rows(self) -> None:
        before = after = 0
        for key, fixture in self.fixtures.items():
            if not key.startswith("ev_long_") or not fixture["second"].get("query"):
                continue
            first = qe.fixture_pool(fixture, query_mode="topic", pool_mode="widened")
            merged = qe.fixture_pool(_merged(fixture), query_mode="topic", pool_mode="widened")
            self.assertGreaterEqual(len(merged), len(first), key)
            before += sum(1 for r in first if r.get("label") == "relevant")
            after += sum(1 for r in merged if r.get("label") == "relevant")
        self.assertEqual((before, after), (25, 39))

    @WORD_LIST
    def test_the_guard_blocks_three_recorded_queries(self) -> None:
        from core.retrieval_question_topic import question_topic

        blocked = {}
        for key, fixture in self.fixtures.items():
            if not fixture["second"].get("query"):
                continue
            question = str(fixture.get("retrieval_query") or fixture.get("query_clean"))
            first = qe.fixture_pool(fixture, query_mode="topic", pool_mode="widened")
            words = ft.unnamed_unknown_words(first, question_topic(question))
            if words:
                blocked[key] = words
        self.assertEqual(blocked, {
            "ev_long_earth_city_cooling": ["neighbourhoods"],
            "ev_long_hum_bronze_age_collapse": ["civilisations"],
            "sci_abstain_fictional_drug": ["zelvoraxine"],
        })


def _production_fixtures() -> dict[str, dict]:
    out = {}
    for folder in FIXTURE_DIRS:
        for path in sorted(folder.glob("*.json")):
            fixture = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(fixture.get("second_production"), dict):
                out[fixture["id"]] = fixture
    return out


def _merged_production(fixture: dict) -> dict:
    """The second search's hits counted as production's first pool's (D132).

    Each hit keeps its ``route_added`` flag, so the merged pool holds only the
    rows of the sources production's route queries (V202).
    """
    fixture = copy.deepcopy(fixture)
    for cand in fixture["candidates"]:
        cand["retrieved"] = [dict(h, query="production") if h.get("query") == "second_production" else h
                             for h in cand.get("retrieved") or []]
    return fixture


class S51ProductionCaptureTests(unittest.TestCase):
    """The second search drawn from production's own first pool (2026-12-09, D132, D133):
    the live capture, its blind labels and the merged pools (§6 S51, Progress)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.fixtures = _production_fixtures()

    def test_every_single_turn_scientific_fixture_has_a_record(self) -> None:
        self.assertEqual(len(self.fixtures), 67)
        self.assertEqual({f["second_production"]["first_pool"] for f in self.fixtures.values()}, {"production"})
        queried = {k for k, f in self.fixtures.items() if f["second_production"].get("query")}
        self.assertEqual(len(queried), 29)
        self.assertEqual(sorted(k for k in queried if not k.startswith("ev_long_")), [
            "kq_ace_hf_single", "s13_qt_standard_nist_csf", "s13_trial_dapa_hf", "s13_trial_emperor_reduced",
            "sci_sts_scot",
        ])
        self.assertEqual([k for k in queried if self.fixtures[k].get("category") == "abstain"], [])
        sources = [self.fixtures[k]["second_production"]["source"] for k in queried]
        self.assertEqual((sources.count("acronym"), sources.count("term")), (7, 22))
        self.assertEqual(self.fixtures["ev_long_med_lazy_eye_older"]["second_production"]["query"],
                         "amblyopia work older children")
        self.assertEqual(self.fixtures["kq_ace_hf_single"]["second_production"]["query"],
                         "angiotensin-converting enzyme")

    def test_calls_every_source_answered(self) -> None:
        calls = sum(len((f.get("adapter_queries") or {}).get("second_production") or {})
                    for f in self.fixtures.values())
        self.assertEqual(calls, 169)
        self.assertEqual([k for k, f in self.fixtures.items() if f["second_production"].get("unanswered")], [])
        for fixture in self.fixtures.values():
            query = fixture["second_production"].get("query")
            for adapter, sent in ((fixture.get("adapter_queries") or {}).get("second_production") or {}).items():
                self.assertEqual(sent, query, (fixture["id"], adapter))

    def test_the_new_rows_are_labelled_blind(self) -> None:
        labels = {"relevant": 0, "partial": 0, "irrelevant": 0}
        for fixture in self.fixtures.values():
            self.assertEqual(qe.validate_fixture(fixture), [], fixture["id"])
            for cand in fixture["candidates"]:
                hits = cand.get("retrieved") or []
                if hits and all(h.get("query") == "second_production" for h in hits):
                    labels[cand["label"]] += 1
        self.assertEqual(labels, {"relevant": 11, "partial": 36, "irrelevant": 487})

    def test_the_merged_pools_keep_productions_route(self) -> None:
        before = after = 0
        for key, fixture in self.fixtures.items():
            if not key.startswith("ev_long_") or not fixture["second_production"].get("query"):
                continue
            first = qe.fixture_pool(fixture, query_mode="production", pool_mode="widened")
            merged = qe.fixture_pool(_merged_production(fixture), query_mode="production", pool_mode="widened")
            self.assertGreaterEqual(len(merged), len(first), key)
            before += sum(1 for r in first if r.get("label") == "relevant")
            after += sum(1 for r in merged if r.get("label") == "relevant")
        self.assertEqual((before, after), (10, 23))
        # Hits of sources only the other arms query stay out (V202): PubMed is not on
        # production's route for the lazy-eye question, and its rows stay out of the pool.
        lazy = self.fixtures["ev_long_med_lazy_eye_older"]
        added = {h["adapter"] for c in lazy["candidates"] for h in c.get("retrieved") or []
                 if h.get("query") == "second_production" and h.get("route_added")}
        self.assertIn("pubmed", added)
        merged_rows = qe.fixture_pool(_merged_production(lazy), query_mode="production", pool_mode="widened")
        titles = {r.get("title") for r in merged_rows}
        for cand in lazy["candidates"]:
            hits = cand.get("retrieved") or []
            if hits and all(h.get("query") == "second_production" and h.get("route_added") for h in hits):
                self.assertNotIn(cand.get("title"), titles)

    def test_third_party_e_mails_are_redacted(self) -> None:
        for fixture in self.fixtures.values():
            for cand in fixture["candidates"]:
                for author in cand.get("authors") or []:
                    self.assertNotRegex(str(author), r"@\s?[A-Za-z0-9-]+\.\s?[A-Za-z]", fixture["id"])


ENABLED = (
    "pubmed", "cdc", "clinicaltrials_gov", "openfda", "openalex", "europe_pmc", "crossref", "arxiv", "inspire_hep",
)


def _load_capture_tool():
    spec = importlib.util.spec_from_file_location(
        "capture_knowledge_fixture_s51", ROOT / "tools" / "capture_knowledge_fixture.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@WORD_LIST
class SecondArmCaptureTests(unittest.TestCase):
    QUESTION = "Do treatments for lazy eye still work in older children and adults, or only in toddlers?"

    def setUp(self) -> None:
        self.tool = _load_capture_tool()
        self.calls: list[tuple[str, str]] = []
        self.failing: set[str] = set()

    def _routes(self, query, gold_discipline=None):
        return {k: list(v) for k, v in scientific_adapter_routes(ENABLED, query=query).items()}

    def _get_fn(self, aid):
        def fn(q, **kwargs):
            self.calls.append((aid, q))
            if aid in self.failing:
                raise RuntimeError("read timed out")
            return [
                {"title": f"{aid} shared row", "url": "https://example.org/shared",
                 "subject_terms": ["Amblyopia", "Vision disorders"]},
                {"title": f"{aid} row for {q[:12]}", "url": f"https://example.org/{aid}/{len(q)}",
                 "subject_terms": ["Amblyopia"]},
            ]

        return fn

    def _run(self, fn, *args, **kwargs):
        with patch("core.knowledge.adapters.registry.get_search_function", side_effect=self._get_fn), \
                patch("core.knowledge.adapter_key_gate.missing_required_key", return_value=False), \
                patch.object(self.tool, "_pace", lambda provider: None), \
                patch.object(self.tool, "_scientific_routes", side_effect=self._routes):
            return fn(*args, **kwargs)

    def _fixture(self, *, topic: bool = True) -> dict:
        entry = {"id": "s51_case", "path": "scientific_evidence", "tool": "evidence", "query": self.QUESTION,
                 "standalone_question": "Amblyopia treatment effectiveness in older children and adults"}
        fixture = self._run(self.tool.capture_case, entry, depth=3)
        if topic:
            self._run(self.tool.add_topic_arm, fixture, depth=3)
        for cand in fixture["candidates"]:
            cand["label"], cand["label_source"] = "partial", "model"
        self.calls.clear()
        return fixture

    @staticmethod
    def _scores(question, texts):
        return [5.0 if t == "Amblyopia" else 0.0 for t in texts]

    def test_the_second_arm_searches_the_topic_routes_with_the_second_query(self) -> None:
        fixture = self._fixture()
        before = len(fixture["candidates"])
        added = self._run(self.tool.add_second_arm, fixture, depth=3, score_terms=self._scores)
        record = fixture["second"]
        self.assertEqual((record["source"], record["term"], record["first_pool"]), ("term", "Amblyopia", "topic"))
        self.assertTrue(record["query"].startswith("Amblyopia"))
        routes = fixture["routes"]["topic"]
        union = list(dict.fromkeys(a for ids in routes.values() for a in ids))
        self.assertEqual(sorted(a for a, _ in self.calls), sorted(union))
        self.assertEqual({q for _, q in self.calls}, {record["query"]})
        self.assertEqual(fixture["routes"]["second"], routes)
        self.assertEqual(fixture["adapter_queries"]["second"], {a: record["query"] for a in union})
        self.assertNotIn("unanswered", record)
        self.assertEqual(added, len(fixture["candidates"]) - before)
        self.assertEqual({c["label"] for c in fixture["candidates"][:before]}, {"partial"})
        self.assertEqual({c["label"] for c in fixture["candidates"][before:]}, {None})
        production_route = set(routes[ROUTE_PRODUCTION])
        for cand in fixture["candidates"]:
            for hit in cand["retrieved"]:
                if hit["query"] == "second":
                    self.assertEqual(hit.get("route_added", False), hit["adapter"] not in production_route)
        self.assertEqual(qe.validate_fixture(fixture), [])
        # The other pools replay as before: a row only the second search found is in none.
        for mode in ("production", "topic"):
            pool = qe.fixture_pool(fixture, query_mode=mode, pool_mode="widened")
            self.assertTrue(all(any(h["query"] == mode for h in r["retrieved"]) for r in pool))

    def test_a_rerun_keeps_the_query_and_fills_only_the_sources_that_did_not_answer(self) -> None:
        fixture = self._fixture()
        self.failing = {"crossref"}
        self._run(self.tool.add_second_arm, fixture, depth=3, score_terms=self._scores)
        self.assertEqual(fixture["second"]["unanswered"], ["crossref"])
        query, first = fixture["second"]["query"], fixture["second"]["captured_at"]
        self.failing, self.calls = set(), []
        self._run(self.tool.add_second_arm, fixture, depth=3, score_terms=lambda q, t: None)
        self.assertEqual(self.calls, [("crossref", query)])
        self.assertNotIn("unanswered", fixture["second"])
        self.assertEqual((fixture["second"]["query"], fixture["second"]["captured_at"]), (query, first))

    def test_no_term_no_search(self) -> None:
        fixture = self._fixture()
        added = self._run(self.tool.add_second_arm, fixture, depth=3, score_terms=lambda q, t: None)
        self.assertEqual((added, self.calls), (0, []))
        self.assertIsNone(fixture["second"]["query"])
        self.assertNotIn("second", fixture["adapter_queries"])

    def test_production_first_pool_writes_its_own_arm(self) -> None:
        # D132: the second query drawn from the whole question's pool, over production's routes.
        fixture = self._fixture(topic=False)
        before = len(fixture["candidates"])
        self._run(self.tool.add_second_arm, fixture, depth=3, score_terms=self._scores, first_pool="production")
        self.assertNotIn("second", fixture)
        record = fixture["second_production"]
        self.assertEqual((record["source"], record["term"], record["first_pool"]), ("term", "Amblyopia", "production"))
        routes = fixture["routes"]["production"]
        union = list(dict.fromkeys(a for ids in routes.values() for a in ids))
        self.assertEqual(sorted(a for a, _ in self.calls), sorted(union))
        self.assertEqual(fixture["routes"]["second_production"], routes)
        self.assertEqual(fixture["adapter_queries"]["second_production"], {a: record["query"] for a in union})
        self.assertEqual({c["label"] for c in fixture["candidates"][before:]}, {None})
        queries = {h["query"] for c in fixture["candidates"] for h in c["retrieved"]}
        self.assertIn("second_production", queries)
        self.assertFalse(queries & {"topic", "second"})
        self.assertEqual(qe.validate_fixture(fixture), [])
        pool = qe.fixture_pool(fixture, query_mode="production", pool_mode="widened")
        self.assertTrue(all(any(h["query"] == "production" for h in r["retrieved"]) for r in pool))

    def test_both_arms_keep_apart(self) -> None:
        fixture = self._fixture()
        self._run(self.tool.add_second_arm, fixture, depth=3, score_terms=self._scores)
        calls = len(self.calls)
        self._run(self.tool.add_second_arm, fixture, depth=3, score_terms=self._scores, first_pool="production")
        self.assertEqual(fixture["second"]["first_pool"], "topic")
        self.assertEqual(fixture["second_production"]["first_pool"], "production")
        self.assertGreater(len(self.calls), calls)  # the production arm searches for itself
        self.assertTrue(set(fixture["adapter_queries"]).issuperset({"second", "second_production"}))

    def test_an_unknown_first_pool_is_refused(self) -> None:
        fixture = self._fixture()
        with self.assertRaises(SystemExit):
            self._run(self.tool.add_second_arm, fixture, depth=3, score_terms=self._scores, first_pool="standalone")

    def test_a_subject_no_row_names_is_not_searched(self) -> None:
        fixture = self._fixture()
        for cand in fixture["candidates"]:
            cand["title"] = "Vision row"
        with patch("core.retrieval_question_topic.word_rarity_count", return_value=0):
            added = self._run(self.tool.add_second_arm, fixture, depth=3, score_terms=self._scores)
        self.assertEqual((added, self.calls), (0, []))
        self.assertIsNone(fixture["second"]["query"])

    def test_it_needs_the_topic_arm(self) -> None:
        fixture = self._fixture(topic=False)
        with self.assertRaises(SystemExit):
            self._run(self.tool.add_second_arm, fixture, depth=3, score_terms=self._scores)

    def test_other_paths_are_not_second_captured(self) -> None:
        with self.assertRaises(SystemExit):
            self.tool.add_second_arm({"id": "web", "path": "general_web"}, depth=3)


if __name__ == "__main__":
    unittest.main()
