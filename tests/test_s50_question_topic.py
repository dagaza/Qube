"""Plan S50 (D125): a question's topic without how it is asked.

``core/retrieval_question_topic.py`` removes request frames, function and
question words, qualifiers, research nouns and hedges (one closed English list,
no discipline's words), and splits what is left into subject runs (with a rare
word) and facet words by the English word list's counts. Nothing is wired into
retrieval yet: ``scientific_query_planner.plan_scientific_topic_query`` builds
the sources' queries from it, ``tools/capture_knowledge_fixture.py --topic-arm``
captures them as a third arm, ``topic``, and ``quality_eval``'s ``topic`` query
mode replays that pool against the production query.

The live capture (2026-12-08, D128) searched the topic for S49's 34 long cases
and the 33 single-turn short fixtures. Its new rows are labelled blind, and
``kq_s50_*_topic`` hold the replays. The topic did not close S49's search gap
(V187-V190), so production keeps today's queries (D129). No test makes a live
call.
"""

from __future__ import annotations

import importlib.util
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import retrieval_question_topic as qt  # noqa: E402
from core.knowledge import quality_eval as qe  # noqa: E402
from core.knowledge import scientific_discipline  # noqa: E402
from core.knowledge.scientific_adapters import ROUTE_PRODUCTION, scientific_adapter_routes  # noqa: E402
from core.knowledge.scientific_query_planner import (  # noqa: E402
    adapter_query_for,
    plan_scientific_query,
    plan_scientific_topic_query,
)
from core.knowledge.spelling import spelling_available  # noqa: E402

S49_CORPUS = ROOT / "eval" / "retrieval_corpus" / "v1_evidence_long.json"
WORD_LIST = unittest.skipUnless(spelling_available(), "pyspellchecker's word list is not installed")


def _stem(word: str) -> str:
    w = re.sub(r"(?:'|’)s$", "", word.lower())
    if len(w) > 4 and w.endswith("ies"):
        w = w[:-3] + "y"
    elif len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
        w = w[:-1]
    return w[:5]


def _content_stems(text: str) -> set[str]:
    return {_stem(t.rstrip(".")) for t in qt._WORD.findall(text) if not qt._is_shape_word(t.rstrip("."))}


class ClosedListTests(unittest.TestCase):
    def test_no_discipline_word_in_the_closed_list(self) -> None:
        # D125: no stage depends on a list of any discipline's words. No shape word
        # may be one the discipline router reads as a field's word.
        patterns = []
        for name in dir(scientific_discipline):
            value = getattr(scientific_discipline, name)
            if isinstance(value, re.Pattern):
                patterns.append(value)
            elif isinstance(value, (tuple, list)) and value and all(isinstance(p, re.Pattern) for p in value):
                patterns.extend(value)
        self.assertGreaterEqual(len(patterns), 10)
        hits = sorted(w for w in qt.SHAPE_WORDS for p in patterns if p.search(w))
        self.assertEqual(hits, [])

    def test_words_that_name_what_is_studied_stay(self) -> None:
        for word in ("treatment", "treatments", "therapy", "trial", "trials", "experiment", "experiments",
                     "survey", "surveys", "efficacy", "effect", "effects", "safety", "causes"):
            self.assertNotIn(word, qt.SHAPE_WORDS, word)


@WORD_LIST
class TopicTests(unittest.TestCase):
    def test_frames_qualifiers_and_research_words_go(self) -> None:
        topic = qt.question_topic(
            "Which of the newest methods for breaking down PFAS in drinking water have been proven "
            "at treatment-plant scale?"
        )
        self.assertEqual(topic.text, "breaking PFAS drinking water treatment-plant scale")
        self.assertIn("PFAS", topic.subject)

    def test_request_and_claim_frames_go_first(self) -> None:
        self.assertEqual(
            qt.question_topic("Yes, please tell me what the latest studies say about microplastics in rivers").text,
            "microplastics rivers",
        )

    def test_how_phrases_are_shape(self) -> None:
        topic = qt.question_topic("How long does it usually take for gut bacteria to recover after antibiotics?")
        self.assertEqual(topic.text, "gut bacteria recover antibiotics")

    def test_invented_names_and_acronyms_are_subject(self) -> None:
        for question, name in (
            ("Have independent engineers confirmed that the Quillon magnetic gearbox delivers its efficiency gains?",
             "Quillon"),
            ("Does switching to RCV make campaigns less negative?", "RCV"),
            ("Do GLP-1 injections reduce heart attacks?", "GLP-1"),
            ("Has anyone proven the fewest moves that solve any Rubik's cube?", "Rubik's"),
        ):
            with self.subTest(name=name):
                self.assertIn(name, qt.question_topic(question).subject)

    def test_a_subject_run_keeps_its_neighbours(self) -> None:
        topic = qt.question_topic("What is the evidence on lithium-sulfur batteries and their capacity?")
        self.assertEqual(topic.runs, (("lithium-sulfur", "batteries"), ("capacity",)))
        self.assertEqual(topic.subject[:2], ("lithium-sulfur", "batteries"))

    def test_repeated_words_once(self) -> None:
        self.assertEqual(
            qt.question_topic("Does EMDR therapy work better than talking therapy for PTSD?").text,
            "EMDR therapy work talking PTSD",
        )

    def test_nothing_but_shape_is_none(self) -> None:
        self.assertIsNone(qt.question_topic("What do the latest studies show?"))
        self.assertIsNone(qt.question_topic(""))

    def test_rarity_counts(self) -> None:
        self.assertEqual(qt.word_rarity_count("PTSD"), 0)
        self.assertEqual(qt.word_rarity_count("3D"), 0)
        self.assertEqual(qt.word_rarity_count("Thoravexine-doped"), 0)
        self.assertLess(qt.word_rarity_count("lithium-sulfur"), qt.SUBJECT_MAX_COUNT)
        self.assertGreater(qt.word_rarity_count("people"), qt.SUBJECT_MAX_COUNT)


class WithoutTheWordListTests(unittest.TestCase):
    def test_no_topic_without_the_word_list(self) -> None:
        # D120's precedent: without the word list callers keep today's query.
        with patch("core.knowledge.spelling.english_word_count", return_value=None):
            self.assertIsNone(qt.word_rarity_count("PFAS"))
            self.assertIsNone(qt.question_topic("Which methods break down PFAS in drinking water?"))


@WORD_LIST
class S49FitTests(unittest.TestCase):
    """Offline fit on S49's long questions (§6 S50, Progress)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cases = json.loads(S49_CORPUS.read_text(encoding="utf-8"))["queries"]
        cls.topics = {c["id"]: qt.question_topic(c["query"]) for c in cls.cases}

    def test_every_word_the_short_question_shares_with_the_long_one_stays(self) -> None:
        for c in self.cases:
            shared = _content_stems(c["standalone_question"]) & _content_stems(c["query"])
            with self.subTest(case=c["id"]):
                self.assertLessEqual(shared, {_stem(w) for w in self.topics[c["id"]].words})

    def test_the_topic_is_far_shorter(self) -> None:
        long_words = statistics.median(len(c["query"].split()) for c in self.cases)
        topic_words = statistics.median(len(t.words) for t in self.topics.values())
        self.assertEqual((long_words, topic_words), (25.0, 9.5))

    def test_the_abstain_cases_keep_their_invented_names_in_the_subject(self) -> None:
        names = {"ev_long_abstain_invented_drug": "Velnorastat",
                 "ev_long_abstain_invented_compound": "Thoravexine-doped",
                 "ev_long_abstain_invented_theory": "Merrowfield's",
                 "ev_long_abstain_invented_device": "Quillon"}
        for fid, name in names.items():
            self.assertIn(name, self.topics[fid].subject, fid)


@WORD_LIST
class TopicPlanTests(unittest.TestCase):
    def test_every_source_gets_the_topic(self) -> None:
        question = "Which of the newest methods for breaking down PFAS in drinking water have been proven at scale?"
        plan = plan_scientific_topic_query(question)
        self.assertEqual(plan.semantic_query, "breaking PFAS drinking water scale")
        for adapter in ("pubmed", "arxiv", "openalex", "crossref", "europe_pmc", "clinicaltrials_gov"):
            self.assertEqual(adapter_query_for(plan, adapter), "breaking PFAS drinking water scale", adapter)

    def test_entity_keywords_stay_for_keyword_sources(self) -> None:
        question = "What were the main results of the DAPA-HF trial?"
        today = plan_scientific_query(question, semantic_query=question)
        self.assertTrue(today.entity_keywords)
        plan = plan_scientific_topic_query(question)
        self.assertEqual(plan.keyword_query, today.keyword_query)
        self.assertEqual(plan.semantic_query, "DAPA-HF trial")

    def test_no_topic_plan_without_the_word_list(self) -> None:
        with patch("core.knowledge.spelling.english_word_count", return_value=None):
            self.assertIsNone(plan_scientific_topic_query("Which methods break down PFAS in drinking water?"))

    def test_the_pipeline_does_not_use_it_yet(self) -> None:
        source = (ROOT / "core" / "knowledge" / "pipeline_scientific.py").read_text(encoding="utf-8")
        self.assertNotIn("plan_scientific_topic_query", source)
        self.assertNotIn("question_topic", source)


ENABLED = (
    "pubmed", "cdc", "clinicaltrials_gov", "openfda", "openalex", "europe_pmc", "crossref", "arxiv", "inspire_hep",
)


def _load_capture_tool():
    spec = importlib.util.spec_from_file_location(
        "capture_knowledge_fixture_s50", ROOT / "tools" / "capture_knowledge_fixture.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@WORD_LIST
class TopicArmCaptureTests(unittest.TestCase):
    QUESTION = "Which of the newest methods for breaking down PFAS in drinking water have been proven at scale?"
    TOPIC = "breaking PFAS drinking water scale"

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
                {"title": f"{aid} shared row", "url": "https://example.org/shared"},
                {"title": f"{aid} row for {q[:12]}", "url": f"https://example.org/{aid}/{len(q)}"},
            ]

        return fn

    def _run(self, fn, *args, **kwargs):
        with patch("core.knowledge.adapters.registry.get_search_function", side_effect=self._get_fn), \
                patch("core.knowledge.adapter_key_gate.missing_required_key", return_value=False), \
                patch.object(self.tool, "_pace", lambda provider: None), \
                patch.object(self.tool, "_scientific_routes", side_effect=self._routes):
            return fn(*args, **kwargs)

    def _fixture(self) -> dict:
        entry = {"id": "s50_case", "path": "scientific_evidence", "tool": "evidence", "query": self.QUESTION,
                 "standalone_question": "Scalable methods for destroying PFAS in drinking water"}
        fixture = self._run(self.tool.capture_case, entry, depth=3)
        for cand in fixture["candidates"]:
            cand["label"], cand["label_source"] = "partial", "model"
        self.calls.clear()
        return fixture

    def test_the_topic_arm_searches_the_production_routes_with_the_topic(self) -> None:
        fixture = self._fixture()
        before = len(fixture["candidates"])
        added = self._run(self.tool.add_topic_arm, fixture, depth=3)
        routes = fixture["routes"]["production"]
        union = list(dict.fromkeys(a for ids in routes.values() for a in ids))
        self.assertEqual(sorted(a for a, _ in self.calls), sorted(union))
        self.assertEqual({q for _, q in self.calls}, {self.TOPIC})
        self.assertEqual(fixture["routes"]["topic"], routes)
        self.assertEqual(fixture["adapter_queries"]["topic"], {a: self.TOPIC for a in union})
        self.assertEqual(sorted(fixture["adapter_latency_ms"]["topic"]), sorted(union))
        record = fixture["topic"]
        self.assertEqual((record["query"], record["keyword_query"]), (self.TOPIC, self.TOPIC))
        self.assertIn("PFAS", record["subject"])
        self.assertNotIn("unanswered", record)
        # Rows already captured keep their labels; new rows wait for blind labels.
        self.assertEqual(added, len(fixture["candidates"]) - before)
        self.assertEqual({c["label"] for c in fixture["candidates"][:before]}, {"partial"})
        self.assertEqual({c["label"] for c in fixture["candidates"][before:]}, {None})
        production_route = set(routes[ROUTE_PRODUCTION])
        for cand in fixture["candidates"]:
            for hit in cand["retrieved"]:
                if hit["query"] == "topic":
                    self.assertEqual(hit.get("route_added", False), hit["adapter"] not in production_route)
        self.assertEqual(qe.validate_fixture(fixture), [])

    def test_a_rerun_fills_only_the_sources_that_did_not_answer(self) -> None:
        fixture = self._fixture()
        self.failing = {"crossref"}
        self._run(self.tool.add_topic_arm, fixture, depth=3)
        self.assertEqual(fixture["topic"]["unanswered"], ["crossref"])
        self.assertNotIn("crossref", fixture["adapter_queries"]["topic"])
        first = fixture["topic"]["captured_at"]
        self.failing, self.calls = set(), []
        self._run(self.tool.add_topic_arm, fixture, depth=3)
        self.assertEqual(self.calls, [("crossref", self.TOPIC)])
        self.assertNotIn("unanswered", fixture["topic"])
        self.assertEqual(fixture["topic"]["captured_at"], first)

    def test_the_replay_reads_the_topic_pool_against_the_production_query(self) -> None:
        fixture = self._fixture()
        self.assertEqual(qe.pool_variant(fixture, "topic"), "production")  # not captured yet
        self._run(self.tool.add_topic_arm, fixture, depth=3)
        self.assertEqual(qe.pool_variant(fixture, "topic"), "topic")
        self.assertEqual(qe.fixture_ranking_query(fixture, query_mode="topic"),
                         qe.fixture_ranking_query(fixture, query_mode="production"))
        pool = qe.fixture_pool(fixture, query_mode="topic", pool_mode="widened")
        self.assertTrue(pool)
        self.assertTrue(all(any(h["query"] == "topic" for h in r["retrieved"]) for r in pool))
        self.assertEqual(str(qe.fixture_today(fixture, query_mode="topic")), fixture["topic"]["captured_at"][:10])

    def test_other_paths_are_not_topic_captured(self) -> None:
        with self.assertRaises(SystemExit):
            self.tool.add_topic_arm({"id": "web", "path": "general_web"}, depth=3)


# ---- The live capture of 2026-12-08 (D128), its labels and its replays (D129).

SHORT_CORPUS = ROOT / "eval" / "retrieval_corpus" / "v1_knowledge_quality.json"
BASELINES = ROOT / "eval" / "retrieval_corpus" / "baselines"
# The short set's follow-ups are rewritten first (S6), so the arm skips them.
FOLLOW_UPS = {"kq_ant_ai_followup", "mt_ant_followup_live", "mt_pronoun_statins"}
LONG_ABSTAIN = ("ev_long_abstain_invented_drug", "ev_long_abstain_invented_compound",
                "ev_long_abstain_invented_theory", "ev_long_abstain_invented_device")
SHORT_ABSTAIN = ("sci_abstain_city_council", "sci_abstain_fictional_drug")


def _scientific_entries(corpus: Path) -> list[dict]:
    return [e for e in json.loads(corpus.read_text(encoding="utf-8"))["queries"]
            if e.get("path") == "scientific_evidence"]


class _TopicCapture(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.long_meta = {e["id"]: e for e in _scientific_entries(S49_CORPUS)}
        cls.long = {fid: qe.load_json(e["fixture"]) for fid, e in cls.long_meta.items()}
        cls.short = {e["id"]: qe.load_json(e["fixture"]) for e in _scientific_entries(SHORT_CORPUS)}
        cls.captured = {**cls.long, **{k: v for k, v in cls.short.items() if k not in FOLLOW_UPS}}

    @staticmethod
    def _pool(fx: dict, mode: str) -> list[int]:
        return qe._pool_indices(fx, include_synthetic=False, query_mode=mode, pool_mode="widened", route_arm=None)

    @classmethod
    def _relevant(cls, fx: dict, mode: str) -> set[int]:
        return {i for i in cls._pool(fx, mode) if fx["candidates"][i].get("label") == "relevant"}

    @staticmethod
    def _topic_only(fx: dict) -> list[dict]:
        # S50's own rows: S51's later "second" hits (D131, D132) are left out of the count.
        out = []
        for c in fx["candidates"]:
            hits = [h for h in c["retrieved"] if h["query"] not in ("second", "second_production")]
            if hits and all(h["query"] == "topic" for h in hits):
                out.append(c)
        return out

    @staticmethod
    def _zero_row_calls(fx: dict, variant: str) -> tuple[int, int]:
        # S49's count: the wording's production route, less the sources skipped for want of a key.
        route = fx["routes"][variant]["production"]
        skipped = set((fx.get("adapters_skipped_no_key") or {}).get(variant) or [])
        answered = fx["adapter_queries"][variant]
        hits = Counter(h["adapter"] for c in fx["candidates"] for h in c["retrieved"]
                       if h["query"] == variant and not h.get("recapture"))
        called = [a for a in route if a not in skipped and a in answered]
        return len(called), sum(1 for a in called if not hits[a])

    @staticmethod
    def _run(name: str) -> dict:
        return json.loads((BASELINES / f"{name}.json").read_text(encoding="utf-8"))


class TopicCaptureTests(_TopicCapture):
    def test_the_67_cases_hold_a_complete_topic_arm(self) -> None:
        self.assertEqual((len(self.long), len(self.captured)), (34, 67))
        self.assertEqual({k for k, fx in self.short.items() if "topic" not in fx}, FOLLOW_UPS)
        calls = Counter()
        for fid, fx in self.captured.items():
            with self.subTest(fixture=fid):
                self.assertEqual(qe.validate_fixture(fx), [])
                record = fx["topic"]
                self.assertTrue(record["query"])
                self.assertNotIn("unanswered", record)
                self.assertEqual(record["captured_at"][:10], "2026-12-08")
                self.assertIn("openalex", fx["adapter_queries"]["topic"])
                self.assertIn("topic", fx["routes"])
                self.assertEqual(qe.pool_variant(fx, "topic"), "topic")
            calls.update(list(fx["adapter_queries"]["topic"]))
        self.assertEqual(sum(calls.values()), 347)
        self.assertEqual((calls["openalex"], calls["crossref"], calls["arxiv"]), (67, 67, 67))


class TopicLabelTests(_TopicCapture):
    def test_every_pool_row_is_labelled_by_the_model(self) -> None:
        for fid, fx in self.captured.items():
            modes = ("production", "standalone", "topic") if fid in self.long else ("production", "topic")
            with self.subTest(fixture=fid):
                for mode in modes:
                    rows = [fx["candidates"][i] for i in self._pool(fx, mode)]
                    self.assertTrue(rows, mode)
                    self.assertEqual({(c["label"] is None, c.get("label_source")) for c in rows},
                                     {(False, "model")}, mode)

    def test_the_rows_only_the_topic_found(self) -> None:
        # (relevant, partial, irrelevant), labelled blind (D3, D94, S49's borderline rules).
        for name, fixtures, want in (("long", self.long, (48, 119, 458)),
                                     ("short", {k: v for k, v in self.captured.items() if k in self.short},
                                      (114, 193, 358))):
            labels = Counter(c["label"] for fx in fixtures.values() for c in self._topic_only(fx))
            self.assertEqual((labels["relevant"], labels["partial"], labels["irrelevant"]), want, name)

    def test_the_abstain_cases_hold_no_useful_row(self) -> None:
        for fid in LONG_ABSTAIN + SHORT_ABSTAIN:
            self.assertEqual({c["label"] for c in self.captured[fid]["candidates"]}, {"irrelevant"}, fid)


class TopicMeasureTests(_TopicCapture):
    """D128's acceptance, with S49's definitions (V187-V190)."""

    def test_the_search_gap_barely_moves(self) -> None:
        # On the 30 answerable long cases: 85 of the 86 relevant rows only the short
        # wording's search found are still missing from the topic's pool (target: 43).
        found = Counter()
        gap = cases = 0
        for fid, fx in self.long.items():
            if fid in LONG_ABSTAIN:
                continue
            rel = {mode: self._relevant(fx, mode) for mode in ("production", "standalone", "topic")}
            found.update({mode: len(r) for mode, r in rel.items()})
            missing = rel["standalone"] - rel["topic"]
            gap += len(missing)
            cases += bool(missing)
        self.assertEqual((found["production"], found["standalone"], found["topic"]), (15, 89, 26))
        self.assertEqual((gap, cases), (85, 27))

    def test_zero_row_calls_fall(self) -> None:
        totals = {variant: [0, 0] for variant in ("production", "topic")}
        for fx in self.long.values():
            for variant in totals:
                calls, zero = self._zero_row_calls(fx, variant)
                totals[variant][0] += calls
                totals[variant][1] += zero
        self.assertEqual(totals, {"production": [120, 30], "topic": [120, 23]})

    def test_no_discipline_falls_below_production(self) -> None:
        per = defaultdict(Counter)
        losing_cases = set()
        for fid, fx in self.long.items():
            if fid in LONG_ABSTAIN:
                continue
            prod, topic = len(self._relevant(fx, "production")), len(self._relevant(fx, "topic"))
            per[self.long_meta[fid]["discipline"]].update({"production": prod, "topic": topic})
            if topic < prod:
                losing_cases.add(fid)
        self.assertEqual(len(per), 13)
        self.assertEqual([d for d, c in per.items() if c["topic"] < c["production"]], [])
        # V190: two cases lose their one relevant row; other cases of their discipline make it up.
        self.assertEqual(losing_cases, {"ev_long_chem_pfas_water", "ev_long_math_prime_gaps"})

    def test_six_short_fixtures_lose_relevant_rows(self) -> None:
        # V188: per fixture, the topic's pool must hold at least production's relevant rows.
        # 16 fixtures lose a row and 6 end with fewer: OpenAlex and Crossref rank titles worded
        # like the short question lower for the topic. The set's total still grows. Fixtures
        # with an S24 recapture replay it as production.
        totals = Counter()
        losing = set()
        for fid, fx in self.captured.items():
            if fid in self.long:
                continue
            prod, topic = self._relevant(fx, "production"), self._relevant(fx, "topic")
            totals.update({"production": len(prod), "topic": len(topic), "lose_a_row": bool(prod - topic)})
            if len(topic) < len(prod):
                losing.add(fid)
        self.assertEqual((totals["production"], totals["topic"], totals["lose_a_row"]), (66, 79, 16))
        self.assertEqual(losing, {"s13_phys_ligo_detection", "s13_qt_guideline_plantar", "s13_qt_standard_nist_csf",
                                  "sci_bio_fasting_insulin", "sci_cs_rust_ownership", "sci_phys_dark_matter"})


class TopicBaselineTests(_TopicCapture):
    RUNS = (("kq_s50_evidence_long_{}_topic", "eval/retrieval_corpus/v1_evidence_long.json"),
            ("kq_s50_{}_topic", "eval/retrieval_corpus/v1_knowledge_quality.json"))

    def test_token_baselines_are_todays_replay(self) -> None:
        for name, corpus in self.RUNS:
            run = self._run(name.format("token"))
            self.assertEqual((run["corpus"], run["ranker"], run["query_mode"], run["pool_mode"]),
                             (corpus, "token", "topic", "widened"))
            stored = {r["id"]: r for r in run["results"]}
            fixtures = self.long if "evidence_long" in name else self.short
            for fid, fx in fixtures.items():
                with self.subTest(run=name, fixture=fid):
                    rep = qe.evaluate_fixture(fx, ranker="token", query_mode="topic", pool_mode="widened")
                    self.assertEqual(rep["kept_titles"], stored[fid]["kept_titles"])
                    self.assertEqual(rep["pool_size"], stored[fid]["pool_size"])
                    self.assertEqual(rep["query"], stored[fid]["query"])

    def test_the_gate_with_the_reranker(self) -> None:
        # ``--ranker ce --query-mode topic --pool-mode widened``. Long set: 5 of 30 answerable
        # cases sufficient (1 for the long question's own pool, 27 for the short wording's).
        run = self._run("kq_s50_evidence_long_ce_topic")
        self.assertEqual((run["ranker"], run["query_mode"], run["pool_mode"]), ("ce", "topic", "widened"))
        self.assertEqual((run["evaluated"], run["failures"]), (34, []))
        results = {r["id"]: r for r in run["results"]}
        self.assertEqual(Counter(r["state"] for r in results.values()),
                         {"sufficient": 5, "partial": 11, "insufficient": 18})
        self.assertEqual(Counter(lab for r in results.values() for lab in r["kept_labels"]),
                         {"relevant": 8, "partial": 15, "irrelevant": 11})
        self.assertAlmostEqual(run["aggregates"]["all"]["all"]["relevant_recall"], 0.302, places=3)
        short = {r["id"]: r for r in self._run("kq_s50_ce_topic")["results"] if r["id"] in self.short}
        self.assertEqual(len(short), 36)
        self.assertEqual(Counter(r["state"] for r in short.values()),
                         {"sufficient": 27, "partial": 5, "insufficient": 4})

    def test_the_abstain_cases(self) -> None:
        # The 4 long cases abstain. The invented migraine drug does not: PubMed's second row
        # for the topic, a migraine outcome-measures framework, passes the gate (V189).
        long = {r["id"]: r for r in self._run("kq_s50_evidence_long_ce_topic")["results"]}
        short = {r["id"]: r for r in self._run("kq_s50_ce_topic")["results"]}
        for fid in LONG_ABSTAIN + ("sci_abstain_city_council",):
            rep = long.get(fid) or short[fid]
            with self.subTest(fixture=fid):
                self.assertEqual((rep["state"], rep["kept_labels"], rep["abstained"]), ("insufficient", [], True))
        drug = short["sci_abstain_fictional_drug"]
        self.assertEqual((drug["state"], drug["kept_labels"], drug["abstained"]), ("partial", ["irrelevant"], False))


if __name__ == "__main__":
    unittest.main()
