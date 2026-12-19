"""Tests for deep-research LLM synthesis (Phase 4 slice 3)."""

from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

_WS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _WS_ROOT not in sys.path:
    sys.path.insert(0, _WS_ROOT)

from core import helper_progress_wait as hpw  # noqa: E402
from core.knowledge.deep_research import DeepResearchResult  # noqa: E402
from core.knowledge.deep_research_synthesis import (  # noqa: E402
    DEEP_RESEARCH_INSTRUCTIONS_SCOPE,
    INSTRUCTIONS_MIN_FINDINGS_TOKENS,
    _strip_redundant_findings_heading,
    build_deep_research_system_prompt,
    build_numbered_retrieval_context,
    compose_deep_research_report,
    instructions_fit_synthesis,
    synthesize_deep_research_findings,
)
from core.knowledge.types import EvidenceObject, EvidenceBundle  # noqa: E402
from core.retrieval_budget import estimate_tokens  # noqa: E402
from core.user_instructions.prompt import frame_for_system, render_instructions_text  # noqa: E402
from core.user_instructions.types import InstructionLayer, TurnInstructions  # noqa: E402


def _bundle(*, sources: tuple[EvidenceObject, ...], query: str = "test") -> EvidenceBundle:
    return EvidenceBundle(
        bundle_id="b1",
        query_raw=query,
        query_resolved=query,
        knowledge_service="scientific_evidence",
        retrieval_strategy="deep_research_merged",
        profile_version="0.1.0",
        retrieved_at=0.0,
        latency_ms=10.0,
        confidence=0.85,
        coverage="adequate",
        coverage_rationale="2 merged sources",
        authority_summary=0.8,
        reliability_summary=0.7,
        diversity_summary=0.6,
        sources=sources,
        rejected_count=0,
        warnings=(),
        conflicts=(),
        stop_reason="sufficient_evidence",
        adapter_calls=("pubmed",),
    )


def _source(*, sid: str, title: str) -> EvidenceObject:
    return EvidenceObject(
        id=sid,
        source_id=sid,
        adapter="pubmed",
        retrieval_method="abstract",
        title=title,
        excerpt=f"Abstract for {title}",
        full_text=f"Abstract for {title}",
        url=f"https://example.org/{sid}",
        document_type="journal_abstract",
        relevance_score=0.7,
        authority_score=0.9,
        reliability_score=0.8,
        fetch_status="abstract",
    )


class TestDeepResearchSynthesis(unittest.TestCase):
    def test_strip_redundant_findings_heading(self) -> None:
        raw = "## Findings\n\nACE inhibitors reduce mortality. [1]"
        self.assertEqual(
            _strip_redundant_findings_heading(raw),
            "ACE inhibitors reduce mortality. [1]",
        )

    def test_numbered_retrieval_context(self) -> None:
        ui = [
            {"id": 1, "filename": "Trial A", "content": "Outcome improved."},
            {"id": 2, "filename": "Trial B", "content": "No benefit."},
        ]
        ctx = build_numbered_retrieval_context(ui)
        self.assertIn("--- [1]: Trial A ---", ctx)
        self.assertIn("--- [2]: Trial B ---", ctx)

    def test_synthesize_renumbers_citations(self) -> None:
        bundle = _bundle(
            sources=(
                _source(sid="ek_1", title="Trial A"),
                _source(sid="ek_2", title="Trial B"),
            )
        )

        def _gen(*, system: str, user: str) -> str:
            _ = system, user
            return "ACE inhibitors reduce mortality. [2] Another line. [1]"

        result = synthesize_deep_research_findings(
            "ACE inhibitors HF",
            bundle,
            generate_fn=_gen,
        )
        self.assertTrue(result.synthesized)
        self.assertIn("[1]", result.findings_markdown)
        self.assertEqual(len(result.ui_sources), 2)

    def test_compose_report_includes_findings_and_bibliography(self) -> None:
        bundle = _bundle(sources=(_source(sid="ek_1", title="Trial A"),))
        from core.knowledge.deep_research_synthesis import DeepResearchSynthesisResult

        synthesis = DeepResearchSynthesisResult(
            findings_markdown="Key finding. [1]",
            ui_sources=[{"id": 1, "filename": "Trial A", "content": "x"}],
            synthesized=True,
        )
        report = compose_deep_research_report(
            query="test query",
            bundle=bundle,
            sub_queries=("test query",),
            synthesis=synthesis,
        )
        self.assertIn("## Findings", report)
        self.assertIn("Key finding. [1]", report)
        self.assertIn("## Bibliography", report)
        self.assertIn("Trial A", report)


# --- U6: the user's instructions in the synthesis (UD18; UD57 for deep research) ---------------------------------------
_PERSONA = (
    "You are Qube's deep-research synthesizer. Write a concise, evidence-grounded "
    "answer using ONLY the numbered source blocks provided.\n\n"
)
_BODY = "Write the findings in German.\nKeep a plain, friendly tone and explain any technical term."
_CASES = [(coverage, conflicts) for coverage in ("adequate", "poor", "none") for conflicts in (False, True)]


def _block(body: str = _BODY) -> str:
    return render_instructions_text((InstructionLayer("user", body, "p-0a1b2c3d"),))


def _snapshot(body: str = _BODY) -> TurnInstructions:
    block = _block(body)
    return TurnInstructions(
        layers=(InstructionLayer("user", body, "p-0a1b2c3d"),), block=block, block_chars=len(block), hash8="0123abcd",
    )


def _capture():
    calls: list[dict] = []

    def gen(*, system: str, user: str) -> str:
        calls.append({"system": system, "user": user})
        return "Ein Befund. [1] Noch einer. [2]"

    return calls, gen


def _two_sources() -> EvidenceBundle:
    return _bundle(sources=(_source(sid="a", title="Trial A"), _source(sid="b", title="Trial B")))


def _prompt_tokens(call: dict) -> int:
    return estimate_tokens(call["system"]) + estimate_tokens(call["user"]) + 16


class TestUserInstructionsInSynthesis(unittest.TestCase):
    def test_no_instructions_leave_the_prompt_unchanged(self) -> None:
        for coverage, conflicts in _CASES:
            today = build_deep_research_system_prompt(coverage=coverage, has_conflicts=conflicts)
            self.assertEqual(
                build_deep_research_system_prompt(coverage=coverage, has_conflicts=conflicts, user_instructions=""),
                today,
            )
            self.assertNotIn(DEEP_RESEARCH_INSTRUCTIONS_SCOPE, today)
            self.assertNotIn("USER INSTRUCTIONS", today)

    def test_the_block_follows_the_persona_with_the_scope_line(self) -> None:
        for coverage, conflicts in _CASES:
            today = build_deep_research_system_prompt(coverage=coverage, has_conflicts=conflicts)
            text = build_deep_research_system_prompt(coverage=coverage, has_conflicts=conflicts, user_instructions=_block())
            self.assertTrue(today.startswith(_PERSONA))
            # The rest of today's prompt (guidance, structure, citation rules) follows unchanged.
            self.assertEqual(
                text,
                _PERSONA + frame_for_system(_block()) + "\n" + DEEP_RESEARCH_INSTRUCTIONS_SCOPE + "\n\n"
                + today[len(_PERSONA):],
            )
            self.assertEqual(text.count(DEEP_RESEARCH_INSTRUCTIONS_SCOPE), 1)

    def test_the_synthesis_sends_the_block(self) -> None:
        calls, gen = _capture()
        result = synthesize_deep_research_findings("Q", _two_sources(), generate_fn=gen, user_instructions=_block())
        self.assertIn(frame_for_system(_block()), calls[0]["system"])
        self.assertIn(DEEP_RESEARCH_INSTRUCTIONS_SCOPE, calls[0]["system"])
        self.assertNotIn("USER INSTRUCTIONS", calls[0]["user"])
        self.assertEqual(result.instructions_skipped_reason, "")
        self.assertTrue(result.synthesized)

    def test_a_window_that_cant_hold_it_leaves_it_out(self) -> None:
        plain_calls, plain = _capture()
        synthesize_deep_research_findings("Q", _two_sources(), generate_fn=plain)
        full_calls, full = _capture()
        synthesize_deep_research_findings("Q", _two_sources(), generate_fn=full, user_instructions=_block())
        holds = _prompt_tokens(full_calls[0]) + 64 + INSTRUCTIONS_MIN_FINDINGS_TOKENS
        for n_ctx, kept in ((holds, True), (holds - 1, False), (_prompt_tokens(plain_calls[0]) + 64 + 512, False),
                            (32000, True), (None, True)):
            calls, gen = _capture()
            result = synthesize_deep_research_findings(
                "Q", _two_sources(), generate_fn=gen, user_instructions=_block(), n_ctx=n_ctx
            )
            with self.subTest(n_ctx=n_ctx):
                self.assertEqual(calls[0]["system"], (full_calls if kept else plain_calls)[0]["system"])
                self.assertEqual(calls[0]["user"], plain_calls[0]["user"])
                self.assertEqual(result.instructions_skipped_reason, "" if kept else "window")
                self.assertTrue(result.synthesized)

    def test_the_fit_at_its_edges(self) -> None:
        system, user = "s" * 4000, "u" * 8000
        prompt = 1000 + 2000 + 16
        self.assertTrue(instructions_fit_synthesis(n_ctx=prompt + 64 + 512, system=system, user=user, max_tokens=1400))
        self.assertFalse(instructions_fit_synthesis(n_ctx=prompt + 64 + 511, system=system, user=user, max_tokens=1400))
        # A limit under the minimum is the whole limit.
        self.assertTrue(instructions_fit_synthesis(n_ctx=prompt + 64 + 300, system=system, user=user, max_tokens=300))
        self.assertFalse(instructions_fit_synthesis(n_ctx=prompt + 64 + 299, system=system, user=user, max_tokens=300))
        for unknown in (None, 0):
            self.assertTrue(instructions_fit_synthesis(n_ctx=unknown, system=system, user=user, max_tokens=1400))
        # Characters beyond ASCII count one token each, as the chat budget counts them.
        greek = "\u03b1" * 4000
        self.assertFalse(instructions_fit_synthesis(n_ctx=prompt + 64 + 512, system=greek, user=user, max_tokens=1400))

    def test_the_fit_counts_with_the_models_tokenizer(self) -> None:
        """U3e (UV101): the synthesis model's count, when there is one, decides; the estimate otherwise."""
        system, user = "s" * 4000, "u" * 8000
        by_estimate = 1000 + 2000 + 16
        fits = {"system": system, "user": user, "max_tokens": 1400}
        self.assertTrue(instructions_fit_synthesis(n_ctx=by_estimate + 64 + 512, **fits))
        # A tokenizer at one token a character can't fit what the estimate can, and fits exactly its own count.
        self.assertFalse(instructions_fit_synthesis(n_ctx=by_estimate + 64 + 512, count_tokens=len, **fits))
        self.assertTrue(instructions_fit_synthesis(n_ctx=12_016 + 64 + 512, count_tokens=len, **fits))
        self.assertFalse(instructions_fit_synthesis(n_ctx=12_016 + 64 + 511, count_tokens=len, **fits))
        # One with pieces for the script fits Greek the estimate wouldn't.
        greek = {"system": "\u03b1" * 4000, "user": user, "max_tokens": 1400}
        self.assertFalse(instructions_fit_synthesis(n_ctx=by_estimate + 64 + 512, **greek))
        self.assertTrue(instructions_fit_synthesis(n_ctx=by_estimate + 64 + 512, count_tokens=lambda t: len(t) // 4, **greek))

    def test_the_synthesis_counts_with_the_counter_it_is_given(self) -> None:
        full_calls, full = _capture()
        synthesize_deep_research_findings("Q", _two_sources(), generate_fn=full, user_instructions=_block())
        holds = _prompt_tokens(full_calls[0]) + 64 + INSTRUCTIONS_MIN_FINDINGS_TOKENS  # by the estimate
        for counter, kept in ((None, True), (lambda t: estimate_tokens(t) * 2, False), (lambda t: estimate_tokens(t) // 2, True)):
            calls, gen = _capture()
            result = synthesize_deep_research_findings(
                "Q", _two_sources(), generate_fn=gen, user_instructions=_block(), n_ctx=holds, count_tokens=counter
            )
            with self.subTest(counter=counter):
                self.assertEqual("USER INSTRUCTIONS" in calls[0]["system"], kept)
                self.assertEqual(result.instructions_skipped_reason, "" if kept else "window")

    def test_no_findings_still_say_why_it_was_left_out(self) -> None:
        def failed(*, system: str, user: str):
            _ = system, user
            return hpw.HelperCallResult("", hpw.STATUS_FAILED)

        result = synthesize_deep_research_findings(
            "Q", _two_sources(), generate_fn=failed, user_instructions=_block(), n_ctx=600
        )
        self.assertFalse(result.synthesized)
        self.assertEqual(result.instructions_skipped_reason, "window")

    def test_no_call_no_reason(self) -> None:
        self.assertEqual(
            synthesize_deep_research_findings("Q", None, user_instructions=_block(), n_ctx=600).instructions_skipped_reason,
            "",
        )
        self.assertEqual(
            synthesize_deep_research_findings(
                "Q", _two_sources(), user_instructions=_block(), n_ctx=600
            ).instructions_skipped_reason,
            "",
        )


class TestUserInstructionsInTheJob(unittest.TestCase):
    """U6 on the deep-research worker: one snapshot per job, the loaded window, and the job's diagnostics."""

    def _worker(self, *, n_ctx=None):
        from workers.deep_research_worker import DeepResearchWorker

        calls: list[dict] = []
        res = hpw.HelperCallResult("Ein Befund. [1] Noch einer. [2]", "ok", 3.0, 9)
        llm = SimpleNamespace(
            generate=lambda **k: "unused",
            generate_with_progress=lambda **k: calls.append(k) or res,
        )
        if n_ctx is not None:
            llm._active_context_window = lambda: n_ctx
        return DeepResearchWorker(synthesis_llm=llm), calls

    def _finalize(self, drw, instructions):
        from core.deep_research_pro_features import resolve_deep_research_profile

        result = DeepResearchResult(query="Q", sub_queries=("Q",), merged_bundle=_two_sources())
        with patch.object(drw, "_record_bundle_trace"), patch.object(drw, "_emit_progress"):
            return drw._finalize_report(
                result, {}, request_id="r1", session_id="s1",
                profile_spec=resolve_deep_research_profile().spec, instructions=instructions,
            )

    def test_the_job_sends_its_snapshot_and_says_so(self) -> None:
        drw, calls = self._worker(n_ctx=32000)
        report, _sources, diagnostics, _tr, _bd, _reasoning = self._finalize(drw, _snapshot())
        self.assertIn(frame_for_system(_block()), calls[0]["system"])
        self.assertEqual(diagnostics["instructions_active"], True)
        self.assertEqual(diagnostics["instructions_skipped_reason"], "")
        # The report keeps its structure.
        for heading in ("# Deep Research Report", "## Findings", "## Evidence summary", "## Bibliography"):
            self.assertIn(heading, report)

    def test_a_small_window_leaves_it_out_and_says_why(self) -> None:
        drw, calls = self._worker(n_ctx=1200)
        _report, _sources, diagnostics, _tr, _bd, _reasoning = self._finalize(drw, _snapshot("x" * 3000))
        self.assertNotIn("USER INSTRUCTIONS", calls[0]["system"])
        self.assertEqual(diagnostics["instructions_active"], False)
        self.assertEqual(diagnostics["instructions_skipped_reason"], "window")

    def test_no_profile_and_no_snapshot_are_the_same_job(self) -> None:
        drw, calls = self._worker(n_ctx=32000)
        _r, _s, none_active, *_ = self._finalize(drw, TurnInstructions(skipped_reason="none_active"))
        _r, _s, no_snapshot, *_ = self._finalize(drw, None)
        self.assertEqual(calls[0]["system"], calls[1]["system"])
        self.assertNotIn("USER INSTRUCTIONS", calls[0]["system"])
        for diagnostics in (none_active, no_snapshot):
            self.assertEqual(diagnostics["instructions_active"], False)
            self.assertEqual(diagnostics["instructions_skipped_reason"], "none_active")
        self.assertNotIn(_BODY, str(none_active))

    def test_an_unknown_window_keeps_it(self) -> None:
        drw, calls = self._worker()
        self.assertIsNone(drw._synthesis_n_ctx())
        _r, _s, diagnostics, *_ = self._finalize(drw, _snapshot("x" * 3000))
        self.assertIn("USER INSTRUCTIONS", calls[0]["system"])
        self.assertEqual(diagnostics["instructions_skipped_reason"], "")

    def test_the_job_counts_with_the_synthesis_models_tokenizer(self) -> None:
        """U3e (UV101): on the built-in engine the synthesis model's tokenizer decides; on an external one, the
        estimate. 2,048 tokens hold the job's prompt (about 431 tokens) by the estimate, not by a count ten times
        denser."""
        counted: list[str] = []

        def dense(text: str) -> int:
            counted.append(text)
            return estimate_tokens(text) * 10

        for engine_mode, kept in (("internal", False), ("external", True)):
            with self.subTest(engine_mode=engine_mode):
                counted.clear()
                drw, calls = self._worker(n_ctx=2048)
                drw._synthesis_llm.engine_mode = engine_mode
                drw._synthesis_llm._native_engine = SimpleNamespace(count_tokens=dense)
                _r, _s, diagnostics, *_ = self._finalize(drw, _snapshot())
                self.assertEqual("USER INSTRUCTIONS" in calls[0]["system"], kept)
                self.assertEqual(diagnostics["instructions_skipped_reason"], "" if kept else "window")
                self.assertEqual(bool(counted), engine_mode == "internal")
        # No synthesis model, or one without a tokenizer: the estimate.
        from workers.deep_research_worker import DeepResearchWorker

        self.assertIsNone(DeepResearchWorker(synthesis_llm=None)._synthesis_token_counter())
        drw, _calls = self._worker()
        drw._synthesis_llm.engine_mode = "internal"
        drw._synthesis_llm._native_engine = SimpleNamespace(count_tokens=lambda _t: None)
        self.assertIsNone(drw._synthesis_token_counter())
        # A job with no profile doesn't count at all.
        counted.clear()
        drw, _calls = self._worker(n_ctx=2048)
        drw._synthesis_llm.engine_mode = "internal"
        drw._synthesis_llm._native_engine = SimpleNamespace(count_tokens=dense)
        self._finalize(drw, TurnInstructions(skipped_reason="none_active"))
        self.assertEqual(counted, [])

    def test_one_snapshot_per_job_taken_as_it_starts(self) -> None:
        drw, calls = self._worker(n_ctx=32000)
        drw.set_enabled(True)
        snapshots = iter([_snapshot("Write the findings in German."), _snapshot("Write the findings in French.")])
        reads: list[str] = []

        def resolve():
            reads.append("read")
            return next(snapshots)

        finished: list[dict] = []

        def on_finished(payload: dict) -> None:
            finished.append(payload)
            drw.is_running = len(finished) < 2

        drw.finished.connect(on_finished)
        for n in (1, 2):
            drw.enqueue({"request_id": f"r{n}", "session_id": "s1", "query": f"Question {n}"})
        result = DeepResearchResult(query="Q", sub_queries=("Q",), merged_bundle=_two_sources())
        with patch("workers.deep_research_worker.resolve_turn_instructions", side_effect=resolve), \
                patch("workers.deep_research_worker.run_deep_research", return_value=result), \
                patch.object(drw, "_record_bundle_trace"), patch.object(drw, "_emit_progress"):
            drw.run()
        self.assertEqual(len(reads), 2)
        self.assertEqual([p.get("status") for p in finished], ["ok", "ok"])
        self.assertIn("Write the findings in German.", calls[0]["system"])
        self.assertIn("Write the findings in French.", calls[1]["system"])

    def test_a_store_that_cant_be_read_means_no_instructions(self) -> None:
        from workers.deep_research_worker import DeepResearchWorker

        with patch("workers.deep_research_worker.resolve_turn_instructions", side_effect=OSError("unreadable")):
            snapshot = DeepResearchWorker._job_instructions()
        self.assertEqual(snapshot, TurnInstructions(skipped_reason="none_active"))


if __name__ == "__main__":
    unittest.main()
