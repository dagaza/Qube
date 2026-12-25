"""Plan S53 (D135): every scientific route searches OpenAlex and Crossref, except
the biomedical one, and no route searches Europe PMC first.

The routing policy is ``core/knowledge/scientific_adapters.py``; the eval
replays it with the ``policy`` route arm (``quality_eval.policy_route``). The
offline fit's numbers (§6 S53, Progress) are pinned on the committed
``kq_s53_*`` runs: today's route (the recorded ``production`` arm) against the
policy, on the same captures. No test makes a live call.
"""

from __future__ import annotations

import glob
import json
import re
import sys
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.knowledge import quality_eval as qe  # noqa: E402
from core.knowledge import scientific_adapters as sa  # noqa: E402
from core.knowledge import scientific_discipline as sd  # noqa: E402
from core.knowledge.ranking import rerank  # noqa: E402
from core.knowledge.source_preferences import (  # noqa: E402
    get_effective_enabled_adapters,
    resolve_service_adapters,
)
from core.knowledge.types import SERVICE_SCIENTIFIC_EVIDENCE  # noqa: E402

BASELINES = ROOT / "eval" / "retrieval_corpus" / "baselines"
FIXTURE_DIRS = (
    ROOT / "eval" / "fixtures" / "knowledge_quality_evidence_long",
    ROOT / "eval" / "fixtures" / "knowledge_quality",
)
DISCIPLINES = (
    "biomedical", "medicine", "biology", "chemistry", "physics", "computer_science", "economics",
    "psychology", "sociology", "political_science", "earth_environment", "engineering", "general_science",
)


def _enabled() -> tuple[str, ...]:
    return get_effective_enabled_adapters(SERVICE_SCIENTIFIC_EVIDENCE, stored_preferences=None)


class RoutePolicyTests(unittest.TestCase):
    def test_every_route_but_the_biomedical_one_searches_both_broad_indexes(self) -> None:
        for disc in DISCIPLINES:
            route = sa.discipline_ordered_adapters(_enabled(), discipline=disc)
            with self.subTest(discipline=disc):
                self.assertIn("openalex", route)
                if disc in ("biomedical", "medicine"):
                    self.assertNotIn("crossref", route)
                else:
                    self.assertIn("crossref", route)
        # Added at the end: each discipline's own sources keep their places.
        self.assertEqual(sa.discipline_ordered_adapters(_enabled(), discipline="economics"),
                         ("repec", "world_bank", "oecd", "openalex", "crossref"))

    def test_no_route_searches_europe_pmc_first(self) -> None:
        for disc in DISCIPLINES:
            with self.subTest(discipline=disc):
                self.assertNotIn("europe_pmc", sa.discipline_ordered_adapters(_enabled(), discipline=disc))
        self.assertEqual(sa.discipline_ordered_adapters(_enabled(), discipline="biomedical"),
                         ("pubmed", "nice", "cdc", "clinicaltrials_gov", "openfda", "openalex"))

    def test_only_enabled_sources_are_added(self) -> None:
        enabled = tuple(a for a in _enabled() if a != "crossref")
        self.assertNotIn("crossref", sa.discipline_ordered_adapters(enabled, discipline="biology"))

    def test_a_route_of_europe_pmc_alone_keeps_it(self) -> None:
        self.assertEqual(sa.discipline_ordered_adapters(("europe_pmc",), discipline="biology"), ("europe_pmc",))
        self.assertEqual(sa.discipline_ordered_adapters(("pubmed", "europe_pmc"), discipline="biology"), ("pubmed",))

    def test_a_composer_that_names_europe_pmc_still_searches_it(self) -> None:
        self.assertEqual(
            resolve_service_adapters(SERVICE_SCIENTIFIC_EVIDENCE, query="gut microbiome recovery",
                                     composer_adapter_filter=("europe_pmc",)),
            ("europe_pmc",),
        )

    def test_the_question_routes_as_before(self) -> None:
        # Detection is unchanged (D135): only each route's sources change.
        route = sa.apply_scientific_adapter_policy(_enabled(), query="CRISPR base editing in vivo delivery")
        self.assertEqual(route[:2], ("pubmed", "biorxiv"))
        self.assertEqual(route[-1], "crossref")


def _routed_fixtures():
    for folder in FIXTURE_DIRS:
        for path in sorted(folder.glob("*.json")):
            fixture = json.loads(path.read_text(encoding="utf-8"))
            for variant in ("production", "standalone"):
                if ((fixture.get("routes") or {}).get(variant) or {}).get("production") is not None:
                    yield fixture, variant


# The medical words the captures were routed with, before plan S67 (D156) let
# each one match its plural.
_MEDICAL_HINTS_BEFORE_S67 = re.compile(
    r"\b(drug|medication|medicine|disease|symptom|treatment|clinical|patient|"
    r"therapy|diagnosis|fda|vaccine|diabetes|cancer|ozempic|semaglutide|trial|"
    r"hospital|mortality|efficacy|randomized)\b",
    re.IGNORECASE,
)


class PolicyArmTests(unittest.TestCase):
    def test_the_old_policy_reproduces_every_recorded_route(self) -> None:
        # The arm is faithful: with S53's step switched off, and the medical
        # words as the captures had them (before S67), today's code routes each
        # captured question exactly as its capture recorded.
        count = 0
        with (
            patch.object(sa, "_finish_route", lambda route, pool, disc: tuple(route)),
            patch.object(sd, "_MEDICAL_HINTS", _MEDICAL_HINTS_BEFORE_S67),
        ):
            for fixture, variant in _routed_fixtures():
                recorded = fixture["routes"][variant]["production"]
                searched = {a for ids in fixture["routes"][variant].values() for a in ids}
                with self.subTest(fixture=fixture["id"], variant=variant):
                    self.assertEqual(qe.policy_route(fixture, variant),
                                     tuple(a for a in recorded if a in searched))
                count += 1
        self.assertEqual(count, 94)

    def test_plurals_reroute_exactly_two_captured_questions(self) -> None:
        # Plan S67 (D156): "treatments" and "therapies" now count as medical, so
        # two long questions take the biomedical route; every other captured
        # question routes as before.
        def routes() -> dict[tuple[str, str], tuple[str, ...] | None]:
            return {(f["id"], v): qe.policy_route(f, v) for f, v in _routed_fixtures()}

        with patch.object(sd, "_MEDICAL_HINTS", _MEDICAL_HINTS_BEFORE_S67):
            before = routes()
        after = routes()
        changed = {key for key in after if after[key] != before[key]}
        self.assertEqual(changed, {("ev_long_med_lazy_eye_older", "production"),
                                   ("ev_long_med_migraine_preventive", "production")})
        for key in changed:
            self.assertEqual(before[key], ("openalex", "crossref", "arxiv"), key)
            self.assertEqual(after[key][0], "pubmed", key)
            self.assertNotIn("crossref", after[key], key)

    def test_the_policy_arm_on_a_long_case(self) -> None:
        fixture = qe.load_json("eval/fixtures/knowledge_quality_evidence_long/ev_long_bio_crispr_in_vivo.json")
        route = qe.policy_route(fixture, "production")
        self.assertIn("crossref", route)
        self.assertNotIn("europe_pmc", route)
        self.assertIsNone(qe.policy_route(fixture, "topic"))
        self.assertIsNone(qe.policy_route({"routes": {}}, "production"))


def _results(name: str) -> dict[str, dict]:
    run = json.loads((BASELINES / f"{name}.json").read_text(encoding="utf-8"))
    return {r["fixture_id"]: r for r in run["results"]}


def _totals(results: dict[str, dict]):
    states, kept, relevant, abstain = Counter(), Counter(), Counter(), 0
    for r in results.values():
        labels = r.get("kept_labels") or []
        if r["category"] == "abstain":
            abstain += len(labels)
            continue
        states[r["state"]] += 1
        kept.update(labels)
        relevant[r["category"]] += r.get("relevant_in_pool") or 0
    return states, kept, relevant, abstain


class BaselineTests(unittest.TestCase):
    """The committed runs: the recorded production route against the policy, same captures."""

    def _pair(self, prefix: str):
        return _results(f"{prefix}_route_production"), _results(f"{prefix}_route_policy")

    def test_the_long_set(self) -> None:
        today, policy = self._pair("kq_s53_evidence_long_ce_production")
        (s0, k0, r0, a0), (s1, k1, r1, a1) = _totals(today), _totals(policy)
        self.assertEqual((s0["sufficient"], s0["partial"], s0["insufficient"]), (7, 7, 16))
        self.assertEqual((s1["sufficient"], s1["partial"], s1["insufficient"]), (6, 8, 16))
        self.assertEqual((k0["relevant"], k0["partial"], k0["irrelevant"]), (7, 12, 11))
        self.assertEqual((k1["relevant"], k1["partial"], k1["irrelevant"]), (8, 11, 10))
        self.assertEqual((sum(r0.values()), sum(r1.values())), (15, 16))
        self.assertEqual((a0, a1), (0, 0))
        for category in r0:
            self.assertGreaterEqual(r1[category], r0[category], category)
        # EMDR's sufficient rested on Europe PMC's partial row and two irrelevant ones.
        self.assertEqual(today["ev_long_psych_emdr_ptsd"]["state"], "sufficient")
        self.assertEqual(policy["ev_long_psych_emdr_ptsd"]["kept_labels"], ["irrelevant"])

    def test_the_long_set_in_short_wording(self) -> None:
        today, policy = self._pair("kq_s53_evidence_long_ce_standalone")
        (s0, k0, r0, a0), (s1, k1, r1, a1) = _totals(today), _totals(policy)
        self.assertEqual((s1["sufficient"], s1["partial"], s1["insufficient"]), (27, 2, 1))
        self.assertEqual((k0["relevant"], k1["relevant"], k1["irrelevant"]), (47, 49, 7))
        self.assertEqual((sum(r0.values()), sum(r1.values())), (89, 94))
        self.assertEqual(a1, a0)
        for category in r0:
            self.assertGreaterEqual(r1[category], r0[category], category)

    def test_the_short_set(self) -> None:
        for mode in ("production", "standalone"):
            today, policy = self._pair(f"kq_s53_ce_{mode}")
            (s0, k0, r0, a0), (s1, k1, r1, a1) = _totals(today), _totals(policy)
            with self.subTest(mode=mode):
                self.assertEqual(s1, s0)
                self.assertEqual(a1, a0)
                self.assertGreater(k1["relevant"], k0["relevant"])
                self.assertLessEqual(k1["irrelevant"], k0["irrelevant"])
                for category in r0:
                    self.assertGreaterEqual(r1[category], r0[category], category)
                for key, run in today.items():
                    if run["category"] == "abstain":
                        self.assertEqual(policy[key]["kept_labels"], run["kept_labels"], key)

    def test_no_local_paths_in_the_runs(self) -> None:
        for path in glob.glob(str(BASELINES / "kq_s53_*.json")):
            text = Path(path).read_text(encoding="utf-8")
            self.assertNotIn("/home/", text, path)
            self.assertNotIn("\\\\Users\\\\", text, path)


@pytest.mark.real_reranker
@unittest.skipUnless(rerank.reranker_available(), "the reranker is not on disk")
class RealPolicyTests(unittest.TestCase):
    """The real reranker replays the long set's policy arm as committed."""

    def test_the_long_set_replays_as_committed(self) -> None:
        committed = _results("kq_s53_evidence_long_ce_production_route_policy")
        ranker = qe.get_fixture_ranker("ce")
        corpus = json.loads((ROOT / "eval" / "retrieval_corpus" / "v1_evidence_long.json").read_text(encoding="utf-8"))
        with patch("core.app_settings.get_knowledge_reranker_enabled", return_value=True):
            for entry in corpus["queries"]:
                fixture = qe.load_json(entry["fixture"])
                report = qe.evaluate_fixture(fixture, ranker=ranker, query_mode="production",
                                             pool_mode="widened", route_arm=qe.ROUTE_POLICY)
                want = committed[entry["id"]]
                self.assertEqual((report["state"], list(report["kept_labels"])),
                                 (want["state"], want["kept_labels"]), entry["id"])


if __name__ == "__main__":
    unittest.main()
