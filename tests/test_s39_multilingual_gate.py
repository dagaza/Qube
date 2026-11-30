"""Plan S39: the multilingual relevance gate (D84–D88) and lexical tokens for other scripts (D79).

* Questions in other languages are scored by ``cross-encoder/mmarco-mMiniLMv2-L12-H384-v1``
  (int8, 256 tokens per pair), downloaded on demand; its scores are mapped onto
  MiniLM-L-6's scale per path, so every gate keeps its thresholds.
* Until it is downloaded, today's route applies (D88).
* The lexical fallbacks (web filter, scholarly pre-order) read CJK and other scripts.

Baselines: ``lm_s39_ml_gated_*`` (S37's library and memory set, both models) and
``kq_s39_ml_{token,ce}_production`` (S37's web and scholarly set). The ce baseline
was run live under a scratch HOME with both models on disk; replays here use the
recorded scores.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import threading
import unicodedata
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.knowledge import library_memory_eval as lme  # noqa: E402
from core.knowledge.ranking import rerank  # noqa: E402
from core.knowledge.ranking import rerank_calibration as cal  # noqa: E402

# Taken at import, before conftest replaces it with a no-op for every test.
_REAL_REQUEST_DOWNLOAD = rerank._request_multilingual_download

MODES = ("balanced", "fast", "power")
LM_CORPUS = ROOT / "eval" / "library_memory_corpus" / "v1_multilingual.json"
LM_CAPTURES = ROOT / "eval" / "fixtures" / "library_memory" / "multilingual"
LM_BASELINES = ROOT / "eval" / "library_memory_corpus" / "baselines"
KQ_CORPUS = ROOT / "eval" / "retrieval_corpus" / "v1_multilingual.json"
KQ_EN_CORPUS = ROOT / "eval" / "retrieval_corpus" / "v1_knowledge_quality.json"
KQ_BASELINES = ROOT / "eval" / "retrieval_corpus" / "baselines"

GERMAN_ON_ENGLISH = "Was bedeuten die Fehlercodes an meiner Wärmepumpe?"


def _s37_questions() -> list[tuple[str, str]]:
    """(language, question) for S37's library, memory, web and scholarly cases."""
    corpus = lme.load_corpus(LM_CORPUS)
    out = [(c["language"], c["query"]) for c in corpus["cases"]]
    for entry in json.loads(KQ_CORPUS.read_text(encoding="utf-8"))["queries"]:
        fx = json.loads((ROOT / entry["fixture"]).read_text(encoding="utf-8"))
        out.append((entry["language"], fx["query_raw"]))
    return out


class _ScorerReset(unittest.TestCase):
    def tearDown(self) -> None:
        rerank.set_reranker_scorer_for_tests(None)
        rerank.set_multilingual_scorer_for_tests(None)
        rerank.unload_reranker()


# ---------------------------------------------------------------------------
# D79: lexical tokens
# ---------------------------------------------------------------------------


class TestLexicalTokens(unittest.TestCase):
    def test_ascii_words_as_before(self) -> None:
        from core.retrieval_relevance import lexical_tokens

        texts: list[str] = []
        for entry in json.loads(KQ_EN_CORPUS.read_text(encoding="utf-8"))["queries"]:
            fx = json.loads((ROOT / entry["fixture"]).read_text(encoding="utf-8"))
            texts.append(str(fx.get("query_raw") or ""))
            for c in fx.get("candidates") or []:
                texts.append(f"{c.get('title') or ''} {c.get('snippet') or ''}")
        texts += ["Mindestlohnerhöhungen", "Jørn Utzon's Opera House", "naïve café_au-lait 10-K", "İstanbul K", "PM₁₀ m²"]
        self.assertGreater(len(texts), 1000)
        latin_only = 0
        for n in (2, 3):
            old = re.compile(r"[a-z0-9]{%d,}" % n)
            for text in texts:
                want = set(old.findall(text.lower()))
                got = lexical_tokens(text, n)
                self.assertEqual({t for t in got if t.isascii()}, want, text[:80])
                # Text in Latin script alone (accents included) tokenizes exactly as before.
                if all(not ch.isalpha() or ch.isascii() or "LATIN" in unicodedata.name(ch, "") for ch in text):
                    latin_only += 1
                    self.assertEqual(got, want, text[:80])
        self.assertGreater(latin_only, 2000)

    def test_cjk_runs_become_character_pairs(self) -> None:
        from core.retrieval_relevance import lexical_tokens

        self.assertEqual(lexical_tokens("热泵是什么", 3), {"热泵", "泵是", "是什", "什么"})
        self.assertEqual(lexical_tokens("热", 3), {"热"})
        self.assertEqual(lexical_tokens("iPhone 15 价格", 2), {"iphone", "15", "价格"})
        self.assertEqual(lexical_tokens("ヒートポンプ", 3), {"ヒー", "ート", "トポ", "ポン", "ンプ"})

    def test_other_scripts_are_words(self) -> None:
        from core.retrieval_relevance import lexical_tokens

        self.assertEqual(lexical_tokens("Тепловой насос и я", 2), {"тепловой", "насос"})
        self.assertEqual(lexical_tokens("PM₁₀ und ２０２４年", 2), {"pm", "und", "年"})

    def test_chinese_question_passes_the_web_filter_on_its_topic(self) -> None:
        from core.retrieval_relevance import filter_web_results

        items = [
            {"title": "热泵是如何工作的？附三种主流热泵技术对比", "snippet": "热泵利用少量电能"},
            {"title": "Weather forecast", "snippet": "Sunny with light winds"},
        ]
        kept, diag = filter_web_results("热泵是如何工作的", items, use_embedding_gate=False)
        self.assertEqual([r["title"] for r in kept], [items[0]["title"]])
        self.assertEqual(diag["web_results_kept_count"], 1)

    def test_chinese_question_scores_rows_by_overlap(self) -> None:
        from core.knowledge.ranking.relevance import score_rows

        rows = [
            {"title": "最低工资标准上调对就业的影响", "snippet": ""},
            {"title": "Coral reef bleaching", "snippet": "Ocean temperatures"},
        ]
        kept, rejected = score_rows(rows, query="最低工资上涨对就业有什么影响")
        self.assertEqual([r["title"] for r in kept], [rows[0]["title"]])
        self.assertEqual([r["_scientific_relevance"] for r in rejected], [0.0])


# ---------------------------------------------------------------------------
# D84 / D88: which model scores a question
# ---------------------------------------------------------------------------


def _ones(_q: str, docs: list[str]) -> list[float]:
    return [1.0] * len(docs)


class TestLanguageRouting(_ScorerReset):
    def test_extended_check_sends_every_s37_question_but_one(self) -> None:
        missed = [(lang, q) for lang, q in _s37_questions() if lang != "en" and not rerank.needs_multilingual(q)]
        # Two English function words ("was", "an") balance two German ones.
        self.assertEqual(missed, [("de", GERMAN_ON_ENGLISH)])

    def test_extended_check_keeps_english_questions(self) -> None:
        questions = []
        for entry in json.loads(KQ_EN_CORPUS.read_text(encoding="utf-8"))["queries"]:
            fx = json.loads((ROOT / entry["fixture"]).read_text(encoding="utf-8"))
            questions.append(str(fx.get("query_raw") or ""))
        questions += [c["query"] for c in lme.load_corpus(lme.DEFAULT_CORPUS)["cases"]]
        questions += ["heat pump 5 min defrost", "med school ranking", "Jørn Utzon", "Bled Castle opening hours"]
        for q in questions:
            if rerank.is_probably_english(q):
                with self.subTest(question=q):
                    self.assertFalse(rerank.needs_multilingual(q))

    def test_until_downloaded_todays_route(self) -> None:
        rerank.set_reranker_scorer_for_tests(_ones)
        self.assertEqual(rerank.scoring_model("How does a heat pump work?"), rerank.MODEL_ENGLISH)
        # D88: Danish that today's check calls English stays on MiniLM-L-6.
        self.assertEqual(rerank.scoring_model("Hvad hedder min kat?"), rerank.MODEL_ENGLISH)
        for q in ("Wie funktioniert eine Wärmepumpe?", "热泵是如何工作的？"):
            with self.subTest(question=q):
                self.assertIsNone(rerank.scoring_model(q))
                self.assertEqual(rerank.unavailable_reason(q), rerank.SKIP_NON_ENGLISH)

    def test_multilingual_model_takes_other_languages(self) -> None:
        rerank.set_reranker_scorer_for_tests(_ones)
        rerank.set_multilingual_scorer_for_tests(_ones)
        self.assertEqual(rerank.scoring_model("How does a heat pump work?"), rerank.MODEL_ENGLISH)
        for q in ("Hvad hedder min kat?", "Wie funktioniert eine Wärmepumpe?", "热泵是如何工作的？"):
            with self.subTest(question=q):
                self.assertEqual(rerank.scoring_model(q), rerank.MODEL_MULTILINGUAL)
        self.assertEqual(rerank.unavailable_reason("   "), rerank.SKIP_EMPTY)

    def test_english_only_replays_the_fallback(self) -> None:
        rerank.set_reranker_scorer_for_tests(_ones)
        rerank.set_multilingual_scorer_for_tests(_ones)
        with rerank.english_only():
            self.assertEqual(rerank.scoring_model("Hvad hedder min kat?"), rerank.MODEL_ENGLISH)
            self.assertIsNone(rerank.scoring_model("Wie funktioniert eine Wärmepumpe?"))
        self.assertEqual(rerank.scoring_model("Wie funktioniert eine Wärmepumpe?"), rerank.MODEL_MULTILINGUAL)

    def test_no_download_while_a_test_scorer_is_set(self) -> None:
        rerank.set_reranker_scorer_for_tests(_ones)
        with patch.object(rerank, "_request_multilingual_download", _REAL_REQUEST_DOWNLOAD), patch(
            "core.bootstrap_download.request_multilingual_reranker_download"
        ) as request:
            rerank.unavailable_reason("Wie funktioniert eine Wärmepumpe?")
        request.assert_not_called()

    def test_download_requested_for_another_language_when_english_is_installed(self) -> None:
        with patch.object(rerank, "_request_multilingual_download", _REAL_REQUEST_DOWNLOAD), patch(
            "core.bootstrap_download.request_multilingual_reranker_download"
        ) as request, patch.object(rerank, "_enabled", return_value=True):
            with patch.object(rerank, "_model_path", return_value="/models/reranker"):
                self.assertEqual(rerank.unavailable_reason("How does a heat pump work?"), None)
                request.assert_not_called()
                self.assertEqual(
                    rerank.unavailable_reason("Wie funktioniert eine Wärmepumpe?"), rerank.SKIP_NON_ENGLISH
                )
                request.assert_called_once()
            request.reset_mock()
            with patch.object(rerank, "_model_path", return_value=None):
                rerank.unavailable_reason("Wie funktioniert eine Wärmepumpe?")
            request.assert_not_called()


# ---------------------------------------------------------------------------
# D86: the per-path maps
# ---------------------------------------------------------------------------


class TestCalibration(_ScorerReset):
    def test_maps_are_monotone_with_41_knots(self) -> None:
        self.assertEqual(set(cal._KNOTS), set(cal.CALIBRATIONS))
        for path, knots in cal._KNOTS.items():
            with self.subTest(path=path):
                self.assertEqual(len(knots), 41)
                xs = [x for x, _ in knots]
                ys = [y for _, y in knots]
                self.assertEqual(xs, sorted(xs))
                self.assertEqual(ys, sorted(ys))
                grid = [cal.calibrate_multilingual_score(v / 10.0, path) for v in range(-150, 151)]
                self.assertEqual(grid, sorted(grid))

    def test_knots_map_to_minilm_scores_and_ends_continue_with_slope_one(self) -> None:
        for path, knots in cal._KNOTS.items():
            xs = [x for x, _ in knots]
            for x, y in knots:
                if xs.count(x) == 1:
                    self.assertAlmostEqual(cal.calibrate_multilingual_score(x, path), y, places=9)
            (x0, y0), (x1, y1) = knots[0], knots[-1]
            self.assertAlmostEqual(cal.calibrate_multilingual_score(x0 - 2.0, path), y0 - 2.0, places=9)
            self.assertAlmostEqual(cal.calibrate_multilingual_score(x1 + 3.0, path), y1 + 3.0, places=9)

    def test_known_points(self) -> None:
        zero = {p: round(cal.calibrate_multilingual_score(0.0, p), 2) for p in cal.CALIBRATIONS}
        self.assertEqual(
            zero, {"scientific": 2.48, "web": 3.2, "trusted_finance": 2.1, "library": 2.38, "memory": -2.82}
        )
        self.assertEqual(cal.calibrate_multilingual_score(0.0, "unknown"), cal.calibrate_multilingual_score(0.0))

    def test_rerank_texts_maps_multilingual_scores_only(self) -> None:
        rerank.set_reranker_scorer_for_tests(lambda _q, docs: [0.0, -5.0][: len(docs)])
        rerank.set_multilingual_scorer_for_tests(lambda _q, docs: [0.0, -5.0][: len(docs)])
        res = rerank.rerank_texts("Wie funktioniert eine Wärmepumpe?", ["a", "b"], calibration="memory")
        self.assertEqual(res.model, rerank.MODEL_MULTILINGUAL)
        self.assertEqual(res.model_id, rerank.MULTILINGUAL_RERANKER_MODEL_ID)
        self.assertEqual(res.raw_scores, (0.0, -5.0))
        self.assertEqual(res.scores, tuple(cal.calibrate_multilingual_score(s, "memory") for s in (0.0, -5.0)))
        en = rerank.rerank_texts("How does a heat pump work?", ["a", "b"], calibration="memory")
        self.assertEqual((en.model, en.model_id, en.scores, en.raw_scores), (rerank.MODEL_ENGLISH, rerank.RERANKER_MODEL_ID, (0.0, -5.0), None))


class TestGatesPassTheirPath(_ScorerReset):
    def setUp(self) -> None:
        rerank.set_reranker_scorer_for_tests(_ones)
        rerank.set_multilingual_scorer_for_tests(lambda _q, docs: [0.0] * len(docs))

    def test_web_gate(self) -> None:
        from core.knowledge.ranking.web_gate import TRUSTED_THRESHOLDS, gate_rows

        q = "Wie funktioniert eine Wärmepumpe?"
        for calibration, want in ((None, "web"), ("trusted_finance", "trusted_finance")):
            rows = [{"title": "Wärmepumpe", "snippet": "x", "url": "https://example.org/a"}]
            res = gate_rows(q, rows, budget=3, thresholds=TRUSTED_THRESHOLDS, calibration=calibration)
            with self.subTest(calibration=calibration):
                self.assertEqual(rows[0]["_rerank_score"], round(cal.calibrate_multilingual_score(0.0, want), 4))
                self.assertEqual(res.diag["model"], rerank.MULTILINGUAL_RERANKER_MODEL_ID)

    def test_library_and_memory_gate(self) -> None:
        from core.knowledge.ranking.library_memory_gate import LIBRARY_THRESHOLDS, gate_passages

        q = "Wie heißt meine Katze?"
        for calibration in ("library", "memory"):
            res = gate_passages(q, ["a", "b"], LIBRARY_THRESHOLDS, calibration=calibration)
            with self.subTest(calibration=calibration):
                self.assertEqual(res.scores, (cal.calibrate_multilingual_score(0.0, calibration),) * 2)
                self.assertEqual(res.diag["model"], rerank.MULTILINGUAL_RERANKER_MODEL_ID)


# ---------------------------------------------------------------------------
# Loading the multilingual export (D84, D87)
# ---------------------------------------------------------------------------


class _FakeTokenizer:
    def __init__(self) -> None:
        self.truncation: list[int] = []

    def enable_truncation(self, max_length: int) -> None:
        self.truncation.append(max_length)


class _FakeEncoder:
    registered: list[dict] = []
    instances: list["_FakeEncoder"] = []
    fail = False

    @classmethod
    def add_custom_model(cls, **kwargs) -> None:
        cls.registered.append(kwargs)

    def __init__(self, model_name: str, **kwargs) -> None:
        if _FakeEncoder.fail:
            raise RuntimeError("broken export")
        self.model_name = model_name
        self.kwargs = kwargs
        self.model = SimpleNamespace(tokenizer=_FakeTokenizer())
        _FakeEncoder.instances.append(self)

    def rerank(self, _query: str, docs: list[str], batch_size: int = 16) -> list[float]:
        return [0.5] * len(docs)


class TestMultilingualLoad(_ScorerReset):
    def setUp(self) -> None:
        rerank.unload_reranker()
        _FakeEncoder.registered, _FakeEncoder.instances, _FakeEncoder.fail = [], [], False
        for target, value in (
            ("fastembed.rerank.cross_encoder.TextCrossEncoder", _FakeEncoder),
            ("core.knowledge.ranking.rerank._multilingual_model_path", lambda: "/models/reranker-multilingual"),
            ("core.knowledge.ranking.rerank._enabled", lambda: True),
            ("core.bootstrap_search_download.multilingual_reranker_onnx_file", lambda: "onnx/model_quint8_avx2.onnx"),
        ):
            p = patch(target, value)
            p.start()
            self.addCleanup(p.stop)

    def test_registers_this_machines_export_and_caps_pairs_at_256_tokens(self) -> None:
        res = rerank.rerank_texts("Wie funktioniert eine Wärmepumpe?", ["a", "b"])
        self.assertEqual(res.model, rerank.MODEL_MULTILINGUAL)
        self.assertEqual(res.raw_scores, (0.5, 0.5))
        self.assertEqual(res.scores, (cal.calibrate_multilingual_score(0.5),) * 2)
        (reg,) = _FakeEncoder.registered
        self.assertEqual(reg["model_file"], "onnx/model_quint8_avx2.onnx")
        self.assertEqual(reg["sources"].hf, rerank.MULTILINGUAL_RERANKER_MODEL_ID)
        (enc,) = _FakeEncoder.instances
        self.assertEqual(enc.model_name, reg["model"])
        self.assertEqual(enc.kwargs["specific_model_path"], "/models/reranker-multilingual")
        self.assertEqual(enc.model.tokenizer.truncation, [rerank.MULTILINGUAL_MAX_TOKENS])
        self.assertEqual(rerank.MULTILINGUAL_MAX_TOKENS, 256)
        rerank.rerank_texts("Wie funktioniert eine Wärmepumpe?", ["c"])
        self.assertEqual(len(_FakeEncoder.instances), 1, "the model stays loaded")

    def test_a_failed_load_backs_off(self) -> None:
        _FakeEncoder.fail = True
        self.assertIsNone(rerank.rerank_texts("Wie funktioniert eine Wärmepumpe?", ["a"]))
        self.assertEqual(rerank.multilingual_unavailable_reason(), rerank.SKIP_LOAD_FAILED)


# ---------------------------------------------------------------------------
# D85: the on-demand download
# ---------------------------------------------------------------------------


class TestDownloadSpec(unittest.TestCase):
    def setUp(self) -> None:
        from core import bootstrap_search_download as bsd

        self.bsd = bsd
        self.addCleanup(self._clean)

    def _clean(self) -> None:
        from core import bootstrap_download as bd

        shutil.rmtree(self.bsd.multilingual_reranker_dir(), ignore_errors=True)
        bd._clear_multilingual_reranker_download_failed()

    def test_export_per_machine(self) -> None:
        for machine in ("arm64", "aarch64", "ARM64", "armv8l"):
            self.assertEqual(self.bsd.multilingual_reranker_onnx_file(machine), "onnx/model_qint8_arm64.onnx")
        for machine in ("x86_64", "AMD64", "i686", ""):
            self.assertEqual(self.bsd.multilingual_reranker_onnx_file(machine), "onnx/model_quint8_avx2.onnx")

    def test_complete_only_with_every_file(self) -> None:
        spec = self.bsd.multilingual_reranker_download_spec()
        self.assertEqual(spec.hf_repo, self.bsd.MULTILINGUAL_RERANKER_REPO)
        self.assertEqual(spec.model_marker, self.bsd.multilingual_reranker_onnx_file())
        self.assertIn("tokenizer.json", spec.files)
        base = self.bsd.multilingual_reranker_dir()
        self.assertEqual(base.name, "reranker-multilingual")
        self.assertIsNone(self.bsd.resolve_multilingual_reranker_path())
        for rel in spec.files:
            (base / rel).parent.mkdir(parents=True, exist_ok=True)
            (base / rel).write_bytes(b"x")
        self.assertEqual(self.bsd.resolve_multilingual_reranker_path(), str(base))
        (base / "tokenizer.json").unlink()
        self.assertFalse(self.bsd.multilingual_reranker_complete())

    def test_request_starts_one_background_download(self) -> None:
        from core import bootstrap_download as bd

        release, calls = threading.Event(), []

        def fake_download() -> None:
            calls.append(1)
            release.wait(5)

        with patch.dict("os.environ", {"HF_HUB_OFFLINE": ""}), patch.object(
            bd, "_search_reranker_wanted", return_value=True
        ), patch("core.bootstrap_search_download.download_multilingual_reranker_no_progress", fake_download):
            self.assertTrue(bd.request_multilingual_reranker_download())
            self.assertTrue(bd.request_multilingual_reranker_download())
            self.assertTrue(bd.multilingual_reranker_downloading())
            release.set()
            bd._multilingual_download_thread.join(5)
        self.assertEqual(calls, [1])
        self.assertFalse(bd._multilingual_reranker_download_backing_off())

    def test_a_failure_backs_off_for_a_day(self) -> None:
        from core import bootstrap_download as bd

        def failing() -> None:
            raise RuntimeError("network down")

        with patch.dict("os.environ", {"HF_HUB_OFFLINE": ""}), patch.object(
            bd, "_search_reranker_wanted", return_value=True
        ), patch("core.bootstrap_search_download.download_multilingual_reranker_no_progress", failing):
            self.assertTrue(bd.request_multilingual_reranker_download())
            bd._multilingual_download_thread.join(5)
            self.assertTrue(bd._multilingual_reranker_download_backing_off())
            self.assertFalse(bd.request_multilingual_reranker_download())

    def test_no_request_offline_or_switched_off(self) -> None:
        from core import bootstrap_download as bd

        with patch("core.bootstrap_search_download.download_multilingual_reranker_no_progress") as dl:
            with patch.dict("os.environ", {"HF_HUB_OFFLINE": "1"}), patch.object(
                bd, "_search_reranker_wanted", return_value=True
            ):
                self.assertFalse(bd.request_multilingual_reranker_download())
            with patch.dict("os.environ", {"HF_HUB_OFFLINE": ""}), patch.object(
                bd, "_search_reranker_wanted", return_value=False
            ):
                self.assertFalse(bd.request_multilingual_reranker_download())
        dl.assert_not_called()


# ---------------------------------------------------------------------------
# Baselines and findings
# ---------------------------------------------------------------------------


class TestS39Baselines(_ScorerReset):
    @classmethod
    def setUpClass(cls) -> None:
        cls.corpus = lme.load_corpus(LM_CORPUS)
        cls.captures = {m: lme.load_json(LM_CAPTURES / f"captured_{m}.json") for m in MODES}
        cls.english = lme.load_json(LM_CAPTURES / "rerank_scores.json")
        cls.multilingual = lme.load_json(LM_CAPTURES / "rerank_scores_multilingual.json")

    def test_multilingual_recording_covers_the_questions_it_takes(self) -> None:
        rec = self.multilingual
        self.assertEqual(rec["model"], rerank.MULTILINGUAL_RERANKER_MODEL_ID)
        self.assertEqual(rec["max_tokens"], rerank.MULTILINGUAL_MAX_TOKENS)
        self.assertEqual(rec["onnx_file"], "onnx/model_quint8_avx2.onnx")
        self.assertEqual(rec["text_chars"], rerank.DEFAULT_TEXT_CHARS)
        self.assertEqual(rec["corpus_fingerprint"], lme.corpus_fingerprint(LM_CORPUS))
        rerank.set_reranker_scorer_for_tests(_ones)
        rerank.set_multilingual_scorer_for_tests(_ones)
        questions = {c["query"] for c in self.corpus["cases"]}
        taken = {q for q in questions if rerank.scoring_model(q) == rerank.MODEL_MULTILINGUAL}
        self.assertEqual(set(rec["scores"]), taken)
        self.assertEqual(rec["skipped"], {GERMAN_ON_ENGLISH: "english_model"})
        self.assertIn(GERMAN_ON_ENGLISH, self.english["scores"])

    def test_gated_baseline_is_the_replay_with_both_models(self) -> None:
        for mode, cap in self.captures.items():
            with self.subTest(mode=mode):
                baseline = lme.load_json(LM_BASELINES / f"lm_s39_ml_gated_{mode}.json")
                report = lme.build_report(
                    cap,
                    self.corpus,
                    stage=baseline["stage"],
                    rerank_scores=self.english,
                    multilingual_scores=self.multilingual,
                )
                self.assertEqual(json.loads(json.dumps(report)), baseline)
                self.assertEqual(
                    baseline["relevance_gate"]["multilingual_model"], rerank.MULTILINGUAL_RERANKER_MODEL_ID
                )

    def test_memory_recall_keeps_no_irrelevant_memory(self) -> None:
        for mode in MODES:
            summary = lme.load_json(LM_BASELINES / f"lm_s39_ml_gated_{mode}.json")["summary"]
            with self.subTest(mode=mode):
                self.assertEqual(summary["memory_recall"]["aggregate"]["irrelevant_kept_rate"], 0.0)

    def test_token_baseline_is_todays_replay(self) -> None:
        from core.knowledge import quality_eval as qe

        base = json.loads((KQ_BASELINES / "kq_s39_ml_token_production.json").read_text(encoding="utf-8"))
        stored = {r["id"]: r for r in base["results"]}
        entries = json.loads(KQ_CORPUS.read_text(encoding="utf-8"))["queries"]
        self.assertEqual(set(stored), {e["id"] for e in entries})
        for entry in entries:
            with self.subTest(case=entry["id"]):
                rep = qe.evaluate_fixture(qe.load_json(entry["fixture"]), ranker="token", query_mode="production")
                self.assertEqual(rep["kept_titles"], stored[entry["id"]]["kept_titles"])
                if entry["language"] == "zh":
                    self.assertGreater(rep["kept_count"], 0)

    def test_ce_baseline_ran_on_the_gates_widened_pools(self) -> None:
        base = json.loads((KQ_BASELINES / "kq_s39_ml_ce_production.json").read_text(encoding="utf-8"))
        self.assertEqual((base["ranker"], base["query_mode"], base["pool_mode"]), ("ce", "production", "widened"))
        self.assertEqual(base["evaluated"], 20)
        sci = [r for r in base["results"] if r["path"] == "scientific_evidence"]
        self.assertEqual(len(sci), 10)
        for r in sci:
            with self.subTest(case=r["id"]):
                self.assertFalse(r.get("irrelevant_kept_rate"))


if __name__ == "__main__":
    unittest.main()
