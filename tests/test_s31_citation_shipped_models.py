"""Plan S31: the labelled citation set from Qube's shipped chat models stays well-formed.

``eval/citation_grounding/v2_shipped_models_pairs.json`` holds S11's 38 stored source sets
regenerated with Qwen3.5-9B-Q6_K and Gemma 4 E4B, with the shipped citation prompt
(``current``) and the S31 candidate (``s31_v1``, not shipped: D69). The rates the plan
records (V97, V98) are pinned here, recomputed from the stored answers. No reranker needed.
"""

from __future__ import annotations

import collections
import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core import citation_grounding as cg  # noqa: E402

CORPUS = ROOT / "eval" / "citation_grounding" / "v2_shipped_models_pairs.json"
S11_CORPUS = ROOT / "eval" / "citation_grounding" / "v1_labelled_pairs.json"
BASELINE = ROOT / "eval" / "citation_grounding" / "baselines" / "s31_v2.json"
QWEN = "Qwen3.5-9B-Q6_K.gguf"
GEMMA = "gemma-4-E4B-it-Q5_K_M.gguf"


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _answer_pairs(corpus: dict) -> dict[tuple[str, str, str], list[tuple[int, str, str]]]:
    """(model, prompt, fixture) -> [(claim index, claim text, source id)] from the stored answers."""
    out = {}
    for a in corpus["answers"]:
        rows = []
        for c in cg.extract_cited_claims(a["answer"]):
            rows.extend((c.index, c.text, str(sid)) for sid in c.cited_ids)
        out[(a["model"], a["prompt"], a["fixture_id"])] = rows
    return out


class CorpusShapeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.corpus = _load(CORPUS)
        cls.by_key = {(p["model"], p["fixture_id"], p["claim"], p["source_id"]): p for p in cls.corpus["pairs"]}

    def test_pairs_are_labelled_cited_pairs(self) -> None:
        pairs = self.corpus["pairs"]
        self.assertEqual(len(pairs), 497)
        self.assertEqual(len({p["pair_id"] for p in pairs}), len(pairs))
        self.assertEqual(len(self.by_key), len(pairs))
        for p in pairs:
            self.assertEqual(p["kind"], "cited")
            self.assertIn(p["label"], ("supported", "partial", "unsupported"))
            self.assertEqual(p["label_source"], "model")
            self.assertTrue(set(p["prompts"]) <= {"current", "s31_v1"} and p["prompts"])
            self.assertTrue(p["claim"] and p["source_text"])
        counts = collections.Counter(f"cited:{p['label']}" for p in pairs)
        self.assertEqual(dict(counts), self.corpus["counts"])
        self.assertEqual(self.corpus["counts"], {"cited:partial": 80, "cited:supported": 401, "cited:unsupported": 16})

    def test_every_cited_pair_of_every_answer_is_labelled(self) -> None:
        # And every labelled pair comes from an answer of each prompt it lists.
        seen = collections.defaultdict(set)
        for (model, prompt, fixture), rows in _answer_pairs(self.corpus).items():
            for _i, claim, sid in rows:
                p = self.by_key.get((model, fixture, claim, sid))
                self.assertIsNotNone(p, (model, prompt, fixture, claim[:60], sid))
                seen[p["pair_id"]].add(prompt)
        for p in self.corpus["pairs"]:
            self.assertEqual(seen[p["pair_id"]], set(p["prompts"]), p["pair_id"])

    def test_same_sources_as_s11(self) -> None:
        s11 = {}
        for a in _load(S11_CORPUS)["answers"]:
            s11.setdefault(a["fixture_id"], a["sources"])
        answers = self.corpus["answers"]
        self.assertEqual(len(answers), 152)
        self.assertEqual({a["fixture_id"] for a in answers}, set(s11))
        for a in answers:
            self.assertEqual(a["sources"], s11[a["fixture_id"]], a["fixture_id"])
        for p in self.corpus["pairs"]:
            src = {str(s["id"]): s for s in s11[p["fixture_id"]]}[p["source_id"]]
            self.assertEqual((p["source_title"], p["source_text"]), (src["filename"], src["content"]))

    def test_frozen_split(self) -> None:
        cells = collections.Counter((a["model"], a["prompt"], a["split"]) for a in self.corpus["answers"])
        for model in (QWEN, GEMMA):
            for prompt in ("current", "s31_v1"):
                self.assertEqual(cells[(model, prompt, "dev")], 20)
                self.assertEqual(cells[(model, prompt, "heldout")], 18)
        for a in self.corpus["answers"]:
            even = int(hashlib.sha256(a["fixture_id"].encode()).hexdigest(), 16) % 2 == 0
            self.assertEqual(a["split"], "dev" if even else "heldout")

    def test_baseline_matches_corpus(self) -> None:
        base = _load(BASELINE)
        self.assertEqual(base["corpus"], self.corpus["id"])
        self.assertEqual(base["pairs"], len(self.corpus["pairs"]))
        self.assertEqual(base["counts"], self.corpus["counts"])
        self.assertEqual(base["default_mode"], f"{cg.DEFAULT_CLAIM_UNIT}/{cg.DEFAULT_MODE}")


class RecordedRatesTests(unittest.TestCase):
    """V97 and V98, recomputed from the stored answers and their labels."""

    @classmethod
    def setUpClass(cls) -> None:
        corpus = _load(CORPUS)
        labels = {(p["model"], p["fixture_id"], p["claim"], p["source_id"]): p["label"] for p in corpus["pairs"]}
        cls.cells = {}
        for (model, prompt, fixture), rows in _answer_pairs(corpus).items():
            split = next(a["split"] for a in corpus["answers"] if (a["model"], a["prompt"], a["fixture_id"]) == (model, prompt, fixture))
            for key in ((model, prompt, split), (model, prompt, "all")):
                cell = cls.cells.setdefault(key, collections.Counter())
                cell["answers"] += 1
                ids_per_claim = collections.Counter(i for i, _c, _s in rows)
                cell["multi_id_claims"] += sum(1 for n in ids_per_claim.values() if n > 1)
                for _i, claim, sid in rows:
                    cell["pairs"] += 1
                    cell[labels[(model, fixture, claim, sid)]] += 1

    def _cell(self, model: str, prompt: str, split: str) -> tuple[int, int, int, int]:
        c = self.cells[(model, prompt, split)]
        return c["unsupported"], c["pairs"], c["supported"], c["multi_id_claims"]

    def test_current_prompt_rarely_cites_unsupported(self) -> None:
        # V97: S11's 19 % came mostly from Phi-4-mini; the shipped models, today's prompt.
        self.assertEqual(self._cell(QWEN, "current", "all"), (6, 103, 73, 3))
        self.assertEqual(self._cell(GEMMA, "current", "all"), (1, 144, 127, 22))

    def test_candidate_does_not_reduce_unsupported_pairs(self) -> None:
        # V98: s31_v1 over all 38 source sets, and the halves disagree on Qwen.
        self.assertEqual(self._cell(QWEN, "s31_v1", "all"), (9, 128, 100, 7))
        self.assertEqual(self._cell(GEMMA, "s31_v1", "all"), (0, 153, 131, 24))
        self.assertEqual(self._cell(QWEN, "current", "dev")[:2], (1, 52))
        self.assertEqual(self._cell(QWEN, "s31_v1", "dev")[:2], (7, 70))
        self.assertEqual(self._cell(QWEN, "current", "heldout")[:2], (5, 51))
        self.assertEqual(self._cell(QWEN, "s31_v1", "heldout")[:2], (2, 58))


if __name__ == "__main__":
    unittest.main()
