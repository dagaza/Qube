"""Plan S37: a library and memory corpus may read its documents from several directories.

The multilingual corpus keeps S33's English documents where they are and adds
its translations from a second directory (``docs_dirs``). A corpus with a
single ``docs_dir``, as S33's, lists and fingerprints its documents as before.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.knowledge import library_memory_eval as lme  # noqa: E402

S33_FINGERPRINT = "87e31bb260f66b8c"  # recorded in eval/fixtures/library_memory/captured_*.json


def _rel(path: Path) -> str:
    # Corpus paths are joined to the repo root; an absolute path stays as it is,
    # so the test directories need not live inside the repository.
    return str(path)


class TestDocsDirs(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        base = Path(self._tmp.name)
        self.a = base / "a"
        self.b = base / "b"
        self.a.mkdir()
        self.b.mkdir()
        (self.a / "one.md").write_text("# One\n\nFirst.\n", encoding="utf-8")
        (self.a / "two.md").write_text("# Two\n\nSecond.\n", encoding="utf-8")
        (self.b / "three.md").write_text("# Three\n\nThird.\n", encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _corpus(self, **dirs: object) -> dict:
        corpus = {"schema": lme.CORPUS_SCHEMA, "stores": {"full": {"docs": "*", "memories": "*"}}}
        corpus.update(dirs)
        return corpus

    def test_single_docs_dir_lists_its_files(self) -> None:
        corpus = self._corpus(docs_dir=_rel(self.a))
        self.assertEqual([p.name for p in lme.list_doc_paths(corpus)], ["one.md", "two.md"])
        self.assertEqual(lme.corpus_docs_dirs(corpus), [self.a])

    def test_docs_dirs_lists_every_directory(self) -> None:
        corpus = self._corpus(docs_dirs=[_rel(self.a), _rel(self.b)], docs_dir=_rel(self.b))
        self.assertEqual(
            [p.name for p in lme.list_doc_paths(corpus)], ["one.md", "two.md", "three.md"]
        )
        self.assertEqual(lme.store_doc_names(corpus, "full"), ["one.md", "two.md", "three.md"])
        self.assertEqual(lme.corpus_docs_dir(corpus), self.a)

    def test_repeated_document_names_are_refused(self) -> None:
        (self.b / "one.md").write_text("# Another one\n", encoding="utf-8")
        corpus = self._corpus(docs_dirs=[_rel(self.a), _rel(self.b)])
        with self.assertRaisesRegex(ValueError, "one.md"):
            lme.list_doc_paths(corpus)

    def test_fingerprint_covers_every_directory(self) -> None:
        corpus_path = Path(self._tmp.name) / "corpus.json"
        corpus_path.write_text(json.dumps(self._corpus(docs_dirs=[_rel(self.a), _rel(self.b)])), encoding="utf-8")
        before = lme.corpus_fingerprint(corpus_path)
        (self.b / "three.md").write_text("# Three\n\nChanged.\n", encoding="utf-8")
        self.assertNotEqual(lme.corpus_fingerprint(corpus_path), before)

    def test_capture_chunks_merges_every_store(self) -> None:
        capture = {
            "stores": {
                "lang_a": {"chunks": {"x.md::0": {"text": "a"}, "shared.md::0": {"text": "s"}}},
                "lang_b": {"chunks": {"y.md::0": {"text": "b"}, "shared.md::0": {"text": "s"}}},
            }
        }
        self.assertEqual(sorted(lme.capture_chunks(capture)), ["shared.md::0", "x.md::0", "y.md::0"])

    def test_capture_chunks_of_s33_are_its_full_store(self) -> None:
        for mode in ("balanced", "fast", "power"):
            capture = lme.load_json(ROOT / "eval" / "fixtures" / "library_memory" / f"captured_{mode}.json")
            with self.subTest(mode=mode):
                self.assertEqual(lme.capture_chunks(capture), capture["stores"]["full"]["chunks"])

    def test_s33_corpus_is_unchanged(self) -> None:
        corpus = lme.load_corpus()
        self.assertNotIn("docs_dirs", corpus)
        self.assertEqual(len(lme.list_doc_paths(corpus)), 15)
        self.assertEqual(lme.corpus_fingerprint(), S33_FINGERPRINT)
        for mode in ("balanced", "fast", "power"):
            capture = lme.load_json(ROOT / "eval" / "fixtures" / "library_memory" / f"captured_{mode}.json")
            self.assertEqual(capture["corpus_fingerprint"], S33_FINGERPRINT)


if __name__ == "__main__":
    unittest.main()
