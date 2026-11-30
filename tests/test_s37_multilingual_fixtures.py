"""Plan S37: the non-English fixtures, frozen before any retrieval run (D73, D76).

Two sets, each case the translation of an existing English case (its twin):

* ``eval/library_memory_corpus/v1_multilingual.json``: 8 library and memory
  cases per language (German, French, Spanish, Danish, Chinese). Each runs in
  a store where three S33 documents and four S33 memories are replaced by
  their translations (``eval/fixtures/library_memory/docs_multilingual``).
  Six cases ask about the translated material, two ask about English
  documents in the language (``cross_lingual``).
* ``eval/retrieval_corpus/v1_multilingual.json``: 2 web and 2 scholarly
  knowledge-quality cases per language, captured live afterwards.

These tests check the sets' structure against their twins. They run no
retrieval.
"""

from __future__ import annotations

import json
import re
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.knowledge import library_memory_eval as lme  # noqa: E402

LANGS = ("de", "fr", "es", "da", "zh")
LM_CORPUS = ROOT / "eval" / "library_memory_corpus" / "v1_multilingual.json"
KQ_CORPUS = ROOT / "eval" / "retrieval_corpus" / "v1_multilingual.json"
ML_DOCS = ROOT / "eval" / "fixtures" / "library_memory" / "docs_multilingual"
TRANSLATED_DOCS = ("contents_insurance_policy.md", "sourdough_notebook.md", "bike_service_log.md")
TRANSLATED_MEMS = ("mem_cat", "mem_sourdough", "mem_bike_commute", "mem_insurance_quotes")
KQ_TWINS = ("web_def_heat_pump", "web_howto_descale_kettle", "sci_bio_microplastics", "sci_econ_minimum_wage")


def _translation(name: str, lang: str) -> str:
    stem, ext = name.rsplit(".", 1)
    return f"{stem}.{lang}.{ext}"


def _production_chunks(corpus: dict) -> dict:
    """Every document's chunks as the capture ingests them (no embedder)."""
    from core.chunking.ingest_pipeline import chunk_document_for_ingest
    from core.knowledge.document.builders.library_builder import build_document_from_path
    from rag.embed_utils import MAX_EMBED_CHARS

    chunks: dict = {}
    for path in lme.list_doc_paths(corpus):
        for i, record in enumerate(chunk_document_for_ingest(build_document_from_path(path))):
            chunks[lme.chunk_key(path.name, i)] = {"source": path.name, "text": record.body[:MAX_EMBED_CHARS]}
    return chunks


class TestLibraryMemorySet(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.corpus = lme.load_corpus(LM_CORPUS)
        cls.s33 = lme.load_corpus()
        cls.s33_cases = {c["id"]: c for c in cls.s33["cases"]}

    def test_valid_with_production_chunks(self) -> None:
        self.assertEqual(lme.validate_corpus(self.corpus, _production_chunks(self.corpus)), [])

    def test_translations_chunk_like_their_originals(self) -> None:
        from core.chunking.ingest_pipeline import chunk_document_for_ingest
        from core.knowledge.document.builders.library_builder import build_document_from_path

        en_dir = ROOT / "eval" / "fixtures" / "library_memory" / "docs"
        for name in TRANSLATED_DOCS:
            n_en = len(chunk_document_for_ingest(build_document_from_path(en_dir / name)))
            for lang in LANGS:
                with self.subTest(doc=name, lang=lang):
                    path = ML_DOCS / _translation(name, lang)
                    self.assertEqual(len(chunk_document_for_ingest(build_document_from_path(path))), n_en)

    def test_documents_are_the_fifteen_translations(self) -> None:
        names = sorted(p.name for p in ML_DOCS.iterdir() if p.is_file())
        self.assertEqual(names, sorted(_translation(n, lang) for n in TRANSLATED_DOCS for lang in LANGS))

    def test_each_store_swaps_the_originals_for_translations(self) -> None:
        s33_docs = set(lme.store_doc_names(self.s33, "full"))
        s33_mems = set(lme.store_memory_ids(self.s33, "full"))
        self.assertEqual(sorted(self.corpus["stores"]), sorted(f"lang_{lang}" for lang in LANGS))
        for lang in LANGS:
            with self.subTest(lang=lang):
                store = f"lang_{lang}"
                self.assertEqual(
                    set(lme.store_doc_names(self.corpus, store)),
                    (s33_docs - set(TRANSLATED_DOCS)) | {_translation(n, lang) for n in TRANSLATED_DOCS},
                )
                self.assertEqual(
                    set(lme.store_memory_ids(self.corpus, store)),
                    (s33_mems - set(TRANSLATED_MEMS)) | {f"mem_{lang}_{m[4:]}" for m in TRANSLATED_MEMS},
                )

    def test_translated_memories_keep_their_originals_fields(self) -> None:
        mems = {m["id"]: m for m in self.corpus["memories"]}
        originals = {m["id"]: m for m in self.s33["memories"]}
        for oid, original in originals.items():
            self.assertEqual(mems[oid], original)
        for lang in LANGS:
            for oid in TRANSLATED_MEMS:
                with self.subTest(lang=lang, memory=oid):
                    m = mems[f"mem_{lang}_{oid[4:]}"]
                    self.assertEqual((m["language"], m["translates"]), (lang, oid))
                    expect = {k: v for k, v in originals[oid].items() if k not in ("id", "content")}
                    got = {k: v for k, v in m.items() if k not in ("id", "content", "language", "translates")}
                    self.assertEqual(got, expect)
                    self.assertNotEqual(m["content"], originals[oid]["content"])

    def test_cases_mirror_their_twins(self) -> None:
        cases = self.corpus["cases"]
        self.assertEqual(len(cases), 40)
        self.assertEqual(Counter(c["language"] for c in cases), {lang: 8 for lang in LANGS})
        for case in cases:
            with self.subTest(case=case["id"]):
                twin = self.s33_cases[case["twin"]]
                self.assertEqual(case["store"], f"lang_{case['language']}")
                for key in ("path", "category", "mode"):
                    self.assertEqual(case.get(key), twin.get(key))
                self.assertNotEqual(case["query"], twin["query"])
                kinds = [lbl["label"] for lbl in case["labels"]]
                self.assertEqual(kinds, [lbl["label"] for lbl in twin["labels"]])
                if case["cross_lingual"]:
                    self.assertEqual(case["labels"], twin["labels"])
                else:
                    for lbl in case["labels"]:
                        if "doc" in lbl:
                            self.assertTrue(lbl["doc"].endswith(f".{case['language']}.md"))
                        else:
                            self.assertTrue(lbl["memory"].startswith(f"mem_{case['language']}_"))
        per_lang = Counter((c["language"], c["cross_lingual"]) for c in cases)
        for lang in LANGS:
            self.assertEqual((per_lang[(lang, False)], per_lang[(lang, True)]), (6, 2))


class TestKnowledgeSet(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.corpus = json.loads(KQ_CORPUS.read_text(encoding="utf-8"))
        kq = json.loads((ROOT / "eval" / "retrieval_corpus" / "v1_knowledge_quality.json").read_text(encoding="utf-8"))
        cls.twins = {q["id"]: q for q in kq["queries"]}

    def test_cases_mirror_their_twins(self) -> None:
        queries = self.corpus["queries"]
        self.assertEqual(len(queries), 20)
        self.assertEqual(Counter((q["twin"], q["language"]) for q in queries), {(t, lang): 1 for t in KQ_TWINS for lang in LANGS})
        for q in queries:
            with self.subTest(case=q["id"]):
                twin = self.twins[q["twin"]]
                for key in ("path", "category", "tool", "multi_turn"):
                    self.assertEqual(q[key], twin[key])
                self.assertEqual(q["id"], f"ml_{q['language']}_{q['twin']}")
                self.assertEqual(q["fixture"], f"eval/fixtures/knowledge_quality_multilingual/{q['id']}.json")
                self.assertEqual(q["query"], q["standalone_question"])
                self.assertNotEqual(q["standalone_question"], twin["standalone_question"])


class TestPrivacy(unittest.TestCase):
    EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    HOME_PATH = re.compile(r"(/home/|/Users/|[A-Za-z]:\\\\?Users\\\\?)[^\s\"'/\\]+", re.IGNORECASE)

    def test_no_email_addresses_or_home_paths(self) -> None:
        files = [LM_CORPUS, KQ_CORPUS, *sorted(p for p in ML_DOCS.iterdir() if p.is_file())]
        self.assertEqual(len(files), 17)
        for path in files:
            text = path.read_text(encoding="utf-8")
            with self.subTest(file=path.name):
                self.assertIsNone(self.EMAIL.search(text))
                self.assertIsNone(self.HOME_PATH.search(text))


if __name__ == "__main__":
    unittest.main()
