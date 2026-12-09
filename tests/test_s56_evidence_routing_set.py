"""Plan S56 (D138, D140, D141): the frozen sets for routing questions to Evidence.

S56 measured routing prompts on the 1.7B sidecar offline and closed without code
(D141): routing to Evidence stays manual. Its held-out set was written and frozen
by hash before any prompt was tried on it, and is kept so that a stronger sidecar
can be measured on the same questions. These tests keep it frozen and keep the
dev labels in step with the corpora they label.
"""

from __future__ import annotations

import hashlib
import json
import re
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "eval" / "retrieval_corpus"
HELDOUT = CORPUS / "evidence_routing_heldout_v1.json"
DEV_LABELS = CORPUS / "evidence_routing_dev_labels_v1.json"
HELDOUT_SHA256 = "08fdceb8b89331aba77ac9141476e8477441c987c546969c4885bd3741d42870"
KINDS = {"scholarly", "practical", "reference", "textbook", "personal", "task", "context"}


class HeldOutSetTests(unittest.TestCase):
    def test_frozen_by_hash(self):
        # The hash is of the bytes as frozen and committed, with LF line endings;
        # a Windows checkout may turn them into CRLF.
        data = HELDOUT.read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(hashlib.sha256(data).hexdigest(), HELDOUT_SHA256)

    def test_composition(self):
        cases = json.loads(HELDOUT.read_text(encoding="utf-8"))["cases"]
        self.assertEqual(len(cases), 40)
        self.assertEqual(len({c["id"] for c in cases}), 40)
        self.assertEqual(sum(c["route"] for c in cases), 12)
        self.assertEqual(
            Counter(c["kind"] for c in cases),
            Counter({"research": 12, "web": 10, "how_to": 6, "textbook": 4, "task": 4, "fragment": 4}),
        )
        for c in cases:
            self.assertEqual(c["route"], c["kind"] == "research", c["id"])


class DevLabelTests(unittest.TestCase):
    def setUp(self):
        self.labels = json.loads(DEV_LABELS.read_text(encoding="utf-8"))

    def test_web_long_ids_match_the_corpus(self):
        corpus = json.loads((CORPUS / "v1_web_long.json").read_text(encoding="utf-8"))
        self.assertEqual(set(self.labels["web_long"]), {q["id"] for q in corpus["queries"]})
        self.assertEqual(sum(k == "scholarly" for k in self.labels["web_long"].values()), 1)

    def test_router_ids_match_the_corpus(self):
        corpus = json.loads((ROOT / "eval" / "router_corpus" / "v1_baseline.json").read_text(encoding="utf-8"))
        self.assertEqual(set(self.labels["router_v1_baseline"]), {c["id"] for c in corpus["cases"]})
        self.assertNotIn("scholarly", set(self.labels["router_v1_baseline"].values()))

    def test_kinds(self):
        for group in ("web_long", "router_v1_baseline"):
            self.assertLessEqual(set(self.labels[group].values()), KINDS, group)


class PrivacyTests(unittest.TestCase):
    def test_no_email_addresses_or_home_paths(self):
        email = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
        home = re.compile(r"(/home/|/Users/|[A-Za-z]:\\\\?Users\\\\?)[^\s\"'/\\]+", re.IGNORECASE)
        for path in (HELDOUT, DEV_LABELS):
            text = path.read_text(encoding="utf-8")
            self.assertIsNone(email.search(text), path.name)
            self.assertIsNone(home.search(text), path.name)


if __name__ == "__main__":
    unittest.main()
