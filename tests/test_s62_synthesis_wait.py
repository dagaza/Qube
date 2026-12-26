"""S62 (D148): deep research's synthesis waits while the model makes progress, says why when
its findings are missing, and a Stop cancels only the helper jobs queued before it (V223,
V230, V231). Fake models and fake clocks; no network."""
from __future__ import annotations

import os
import sys
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

_WS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _WS_ROOT not in sys.path:
    sys.path.insert(0, _WS_ROOT)

import workers.native_llama_engine as ne  # noqa: E402
from core import helper_progress_wait as hpw  # noqa: E402
from core.execution_policy import _policy_thinking_user_off  # noqa: E402
from core.inference.connections import InferenceConnection
from core.knowledge.deep_research_synthesis import (  # noqa: E402
    compose_deep_research_report,
    synthesis_note,
    synthesize_deep_research_findings,
)
from core.llm_execution_contract import PrimaryEngineTask  # noqa: E402
from core.notification_types import deep_research_complete_event  # noqa: E402
from core.prompt_template_router import RenderPromptBundle  # noqa: E402
from tests.fixtures.fake_inference_server import FakeInferenceServer, Pause, finish, stream, text  # noqa: E402
from tests.test_deep_research_synthesis import _bundle, _source  # noqa: E402
from workers.deep_research_worker import DeepResearchWorker  # noqa: E402
from workers.llm_worker import LLMWorker  # noqa: E402

PROMPT = (
    "<|im_start|>system\nYou write findings.<|im_end|>\n"
    "<|im_start|>user\nQuestion<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\n"
)
MSGS = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]


# --- the wait rule, on a simulated clock --------------------------------------------------------
class _SimJob:
    """A job whose progress follows ``script(t)``; waiting advances the simulated clock."""

    def __init__(self, script, *, finish_at: float | None = None) -> None:
        self.t = 0.0
        self.script = script
        self.finish_at = finish_at
        self.progress = hpw.new_progress(enqueued_at=0.0)

    def clock(self) -> float:
        return self.t

    def wait(self, timeout: float) -> bool:
        self.t += timeout
        self.script(self.t, self.progress)
        return self.finish_at is not None and self.t >= self.finish_at

    def run(self, **kw) -> str:
        done = SimpleNamespace(wait=self.wait)
        return hpw.wait_for_helper_job(done, self.progress, clock=self.clock, poll_s=1.0, **kw)


def _writer(start: float, every: float, until: float):
    """Reading from ``start``; a token every ``every`` s from start + 10 until ``until``."""

    def script(t: float, p: dict) -> None:
        if t >= start and "started_at" not in p:
            p.update(started_at=start, phase_at=start, phase="reading")
        first = start + 10
        if t >= first:
            last = min(t, until)
            n = int((last - first) // every) + 1
            if p.get("phase") == "reading":
                p.update(phase="writing", phase_at=first, first_token_at=first)
            p.update(tokens=n, last_token_at=first + (n - 1) * every, text="word " * n)

    return script


class TestWaitRule(unittest.TestCase):
    def test_keeps_waiting_past_120_s_while_tokens_arrive(self) -> None:
        job = _SimJob(_writer(0, 0.5, 600), finish_at=601)
        self.assertEqual(job.run(), hpw.WAIT_DONE)
        self.assertGreater(job.t, 120)

    def test_writing_stall_ends_the_wait(self) -> None:
        job = _SimJob(_writer(0, 1.0, 100))
        self.assertEqual(job.run(), hpw.WAIT_STALLED)
        self.assertAlmostEqual(job.t, 100 + hpw.STALL_AFTER_WRITING_S, delta=2)

    def test_long_reading_ends_the_wait(self) -> None:
        job = _SimJob(lambda t, p: p.update(started_at=0.0, phase_at=0.0, phase="reading"))
        self.assertEqual(job.run(), hpw.WAIT_NO_FIRST_TOKEN)
        self.assertAlmostEqual(job.t, hpw.QUIET_PHASE_S, delta=2)

    def test_queue_time_has_its_own_allowance(self) -> None:
        # Queued 600 s behind another job, then 800 s of reading: neither passes 15 min alone.
        def script(t: float, p: dict) -> None:
            if t >= 600 and "started_at" not in p:
                p.update(started_at=600.0, phase_at=600.0, phase="reading")
            if t >= 1400 and p.get("phase") == "reading":
                p.update(phase="writing", phase_at=t, first_token_at=t)
            if p.get("phase") == "writing":
                p.update(tokens=1, last_token_at=t, text="w")

        job = _SimJob(script, finish_at=1500)
        self.assertEqual(job.run(), hpw.WAIT_DONE)

    def test_checking_phase_gets_the_quiet_allowance(self) -> None:
        def script(t: float, p: dict) -> None:
            if "started_at" not in p:
                p.update(started_at=0.0, phase_at=0.0, phase="writing", last_token_at=0.0)
            if t >= 5 and p.get("phase") == "writing":
                p.update(phase="checking", phase_at=5.0)  # a validation retry, no stream

        job = _SimJob(script, finish_at=5 + hpw.STALL_AFTER_WRITING_S + 60)
        self.assertEqual(job.run(), hpw.WAIT_DONE)

    def test_stale_timestamps_at_a_phase_change_do_not_end_the_wait(self) -> None:
        # The engine thread writes key by key: the wait may see "writing" while phase_at and
        # last_token_at are still the reading phase's, 20 minutes old (a slow CPU, a long prompt).
        def script(t: float, p: dict) -> None:
            if "phase" not in p:
                p.update(started_at=-1200.0, phase_at=-1200.0, phase="writing")

        job = _SimJob(script, finish_at=60)
        self.assertEqual(job.run(), hpw.WAIT_DONE)

    def test_stop_ends_the_wait_at_once(self) -> None:
        job = _SimJob(_writer(0, 1.0, 10_000))
        self.assertEqual(job.run(should_stop=lambda: job.t >= 30), hpw.WAIT_STOPPED)
        self.assertAlmostEqual(job.t, 30, delta=1)

    def test_progress_snapshot(self) -> None:
        seen: list[hpw.HelperProgress] = []
        job = _SimJob(_writer(0, 1.0, 50), finish_at=50)
        job.run(on_progress=seen.append)
        self.assertEqual(seen[0].phase, "reading")
        self.assertEqual(seen[-1].phase, "writing")
        self.assertEqual(seen[-1].words, seen[-1].tokens)
        self.assertAlmostEqual(seen[-1].elapsed_s, 49, delta=1)

    def test_format_elapsed(self) -> None:
        self.assertEqual(hpw.format_elapsed(45.2), "45 s")
        self.assertEqual(hpw.format_elapsed(80), "1 min 20 s")
        self.assertEqual(hpw.format_elapsed(720), "12 min")


# --- the engine: progress, a job's own cancel, and the Stop flag (V230) ----------------------
class _Model:
    def token_get_text(self, _tid: int) -> str:
        return ""

    def token_cls(self) -> int:
        return -1

    def token_sep(self) -> int:
        return -1

    def add_bos_token(self) -> bool:
        return False

    def add_eos_token(self) -> bool:
        return False


class _Llama:
    def __init__(self, pieces: list[str]) -> None:
        self.metadata = {"general.name": "Qwen3.5-9B"}
        self._chat_handlers = {"chatml": object()}
        self.chat_format = "chatml"
        self.model_path = "/m/Qwen3.5-9B-Q6_K.gguf"
        self._model = _Model()
        self.pieces = pieces
        self.calls = 0

    def token_eos(self) -> int:
        return 2

    def token_bos(self) -> int:
        return 1

    def tokenize(self, data, add_bos=False, special=False):
        return [1] * max(1, len(data) // 4) if isinstance(data, bytes) and data else [1]

    def create_completion(self, **kwargs):
        self.calls += 1
        pieces = list(self.pieces)

        def _chunks():
            for piece in pieces:
                yield {"choices": [{"text": piece, "finish_reason": None}]}
            yield {"choices": [{"text": "", "finish_reason": "stop"}]}

        return _chunks()


def _bundle_stub(*_a, **_k):
    return (
        RenderPromptBundle(
            prompt=PROMPT,
            chat_format="chatml",
            stop_tokens=["<|im_end|>"],
            template_type="chatml",
            reasoning_mode="soft",
        ),
        "stub",
        None,
    )


class TestEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.llama = _Llama(["Findings ", "with ", "citations [1]."])
        self.eng = ne.NativeLlamaEngine()
        self.eng._llama = self.llama
        self.eng._model_path = self.llama.model_path

    def _enqueue(self, **kw):
        out, ev = [], threading.Event()
        self.eng.enqueue_simple_completion(
            MSGS, 0.2, 100, out, ev, task=PrimaryEngineTask.deep_research_synthesis, **kw
        )
        return out, ev

    def _run_next(self) -> None:
        cmd = self.eng._cmd_queue.get(timeout=1)
        self.eng._begin_active_job(cmd)
        with patch.object(ne, "build_prompt_bundle", side_effect=_bundle_stub), patch.object(
            self.eng, "get_execution_policy", return_value=_policy_thinking_user_off()
        ):
            self.eng._do_chat_once(cmd)

    def test_stop_cancels_jobs_queued_before_it_not_after(self) -> None:
        before_out, before_ev = self._enqueue()
        self.eng.request_cancel_generation()  # Stop (LLMWorker.cancel_generation)
        after_out, after_ev = self._enqueue()
        self._run_next()
        self.assertEqual(before_out, [""])
        self.assertTrue(self.eng.consume_last_job_cancelled())
        self._run_next()
        self.assertEqual(after_out, ["Findings with citations [1]."])
        self.assertEqual(self.llama.calls, 1)

    def test_a_later_helper_runs_while_the_flag_stays_set(self) -> None:
        # V230: before S62 every helper after a Stop returned "" until the next chat turn.
        self.eng.request_cancel_generation()
        self.assertTrue(self.eng._cancel_generation)
        out, _ev = self._enqueue()
        self._run_next()
        self.assertEqual(out, ["Findings with citations [1]."])

    def test_chat_turn_still_preempts_queued_helpers(self) -> None:
        out, _ev = self._enqueue()
        self.eng._generation_epoch += 1  # what enqueue_generation does for a chat turn
        self._run_next()
        self.assertEqual(out, [""])

    def test_job_cancel_event_cancels_that_job_alone(self) -> None:
        cancel = threading.Event()
        progress = hpw.new_progress()
        out1, _ = self._enqueue(progress=progress, cancel_event=cancel)
        out2, _ = self._enqueue()
        cancel.set()
        self._run_next()
        self._run_next()
        self.assertEqual(out1, [""])
        self.assertTrue(progress.get("cancelled"))
        self.assertEqual(out2, ["Findings with citations [1]."])

    def test_progress_reports_phase_tokens_and_text(self) -> None:
        progress = hpw.new_progress()
        out, ev = self._enqueue(progress=progress)
        self._run_next()
        self.assertTrue(ev.is_set())
        self.assertEqual(out, ["Findings with citations [1]."])
        self.assertEqual(progress["tokens"], 3)
        self.assertEqual(progress["text"], "Findings with citations [1].")
        self.assertEqual(progress["phase"], "checking")
        self.assertLessEqual(progress["started_at"], progress["first_token_at"])
        self.assertLessEqual(progress["first_token_at"], progress["last_token_at"])

    def test_progress_marks_a_missing_model_as_failed(self) -> None:
        self.eng._llama = None
        progress = hpw.new_progress()
        out, _ = self._enqueue(progress=progress)
        self._run_next()
        self.assertEqual(out, [""])
        self.assertTrue(progress.get("failed"))


# --- LLMWorker.generate_with_progress, with a fake engine (real time, short allowances) ------
class _FakeEngine:
    """Plays a token schedule on a thread, like the engine thread filling ``progress``."""

    def __init__(self, schedule: list[tuple[float, str]], *, read_s: float = 0.0,
                 cancelled: bool = False) -> None:
        self.schedule = schedule
        self.read_s = read_s
        self.cancelled = cancelled
        self.cancel_event: threading.Event | None = None

    def consume_last_job_cancelled(self) -> bool:
        return self.cancelled

    def enqueue_simple_completion(self, messages, temperature, max_tokens, out, done, *,
                                  task, debug_caller, progress, cancel_event) -> None:
        self.cancel_event = cancel_event

        def _run() -> None:
            now = time.monotonic()
            progress.update(started_at=now, phase_at=now, phase="reading")
            time.sleep(self.read_s)
            text = ""
            for i, (gap, piece) in enumerate(self.schedule):
                if cancel_event.wait(gap):
                    progress["cancelled"] = True
                    out.append("")
                    done.set()
                    return
                t = time.monotonic()
                if i == 0:
                    progress.update(phase="writing", phase_at=t, first_token_at=t)
                text += piece
                progress.update(tokens=i + 1, last_token_at=t, text=text)
            if self.cancelled:
                progress["cancelled"] = True
                text = ""
            out.append(text)
            done.set()

        threading.Thread(target=_run, daemon=True).start()


def _worker(engine=None, *, mode: str = "internal", base_url: str = "http://127.0.0.1:9/v1"):
    return SimpleNamespace(
        engine_mode=mode,
        _native_engine=engine,
        _connection_for_request=lambda: InferenceConnection("test", "Test", "llamacpp", base_url),
        _ask_for_a_job=lambda _connection, _task, send, **_how: send({}, 1), _external_model_name=lambda: "",
    )


def _call(w, **kw):
    w._stream_helper_over_http = lambda *a, **k: LLMWorker._stream_helper_over_http(w, *a, **k)
    return LLMWorker.generate_with_progress(
        w, task=PrimaryEngineTask.deep_research_synthesis, system="s", user="u",
        temperature=0.2, max_tokens=100, debug_caller="deep_research_synthesis", **kw,
    )


class TestGenerateWithProgress(unittest.TestCase):
    def test_slow_steady_job_keeps_its_text(self) -> None:
        eng = _FakeEngine([(0.05, f"w{i} ") for i in range(16)])
        res = _call(_worker(eng), stall_after_s=0.3, quiet_phase_s=0.3)
        self.assertEqual(res.status, hpw.STATUS_OK)
        self.assertGreater(res.seconds, 0.6)  # longer than either allowance: no fixed limit
        self.assertEqual(res.tokens, 16)
        self.assertTrue(res.text.startswith("w0 w1"))

    def test_stall_after_writing_keeps_the_partial_and_cancels_the_job(self) -> None:
        eng = _FakeEngine([(0.01, "Part "), (0.01, "one. "), (5.0, "never")])
        res = _call(_worker(eng), stall_after_s=0.3, quiet_phase_s=5)
        self.assertEqual(res.status, hpw.STATUS_CUT_OFF)
        self.assertEqual(res.text, "Part one. ")
        self.assertTrue(eng.cancel_event.is_set())

    def test_no_first_token_within_the_allowance(self) -> None:
        eng = _FakeEngine([(5.0, "late")])
        res = _call(_worker(eng), stall_after_s=5, quiet_phase_s=0.3)
        self.assertEqual(res.status, hpw.STATUS_NO_FIRST_TOKEN)
        self.assertEqual(res.text, "")
        self.assertTrue(eng.cancel_event.is_set())

    def test_stop_returns_at_once(self) -> None:
        eng = _FakeEngine([(0.05, "x ")] * 200)
        stop_at = time.monotonic() + 0.2
        res = _call(_worker(eng), should_stop=lambda: time.monotonic() >= stop_at)
        self.assertEqual(res.status, hpw.STATUS_STOPPED)
        self.assertLess(res.seconds, 1.0)
        self.assertTrue(eng.cancel_event.is_set())

    def test_engine_cancel_is_named(self) -> None:
        res = _call(_worker(_FakeEngine([(0.01, "x")], cancelled=True)))
        self.assertEqual(res.status, hpw.STATUS_CANCELLED)

    def test_external_engine_streams_under_the_same_rule(self) -> None:
        with FakeInferenceServer() as server:
            server.reply = stream(text("Streamed "), text("findings [1]."), finish())
            res = _call(_worker(mode="external", base_url=server.base_url))
        self.assertEqual(res.status, hpw.STATUS_OK)
        self.assertEqual(res.text, "Streamed findings [1].")
        self.assertEqual(res.tokens, 2)
        self.assertTrue(server.requests[0].body["stream"])

    def test_a_cancelled_external_job_leaves_a_silent_server_at_once(self) -> None:
        with FakeInferenceServer() as server:
            server.reply = stream(text("Part "), Pause(5), text("two."), finish())
            res = _call(_worker(mode="external", base_url=server.base_url), stall_after_s=0.3, quiet_phase_s=5)
            self.assertEqual((res.status, res.text), (hpw.STATUS_CUT_OFF, "Part "))
            deadline = time.monotonic() + 1
            while any(t.name == "helper-http-stream" for t in threading.enumerate()) and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertFalse([t for t in threading.enumerate() if t.name == "helper-http-stream"])

    def test_external_engine_failure_is_named(self) -> None:
        with FakeInferenceServer() as server:
            pass  # gone again
        res = _call(_worker(mode="external", base_url=server.base_url))
        self.assertEqual(res.status, hpw.STATUS_FAILED)


# --- the synthesis result, the report's line, the notification, the panel -------------------
class TestReportAndNotification(unittest.TestCase):
    def setUp(self) -> None:
        self.bundle = _bundle(sources=(_source(sid="a", title="Trial A"), _source(sid="b", title="Trial B")))

    def _synth(self, result):
        return synthesize_deep_research_findings("Q", self.bundle, generate_fn=lambda **_k: result)

    def _report(self, synthesis) -> str:
        return compose_deep_research_report(query="Q", bundle=self.bundle, sub_queries=(), synthesis=synthesis)

    def test_ok_result_matches_the_plain_text_path(self) -> None:
        text = "Finding one [2]. Finding two [1]."
        a = self._synth(text)
        b = self._synth(hpw.HelperCallResult(text, hpw.STATUS_OK))
        self.assertEqual(a, b)
        self.assertEqual(b.status, hpw.STATUS_OK)
        self.assertNotIn("_No findings", self._report(b))
        self.assertNotIn("stop here", self._report(b))

    def test_cut_off_keeps_the_text_with_a_note(self) -> None:
        syn = self._synth(hpw.HelperCallResult("Finding one [1]. Finding tw", hpw.STATUS_CUT_OFF))
        self.assertTrue(syn.synthesized)
        report = self._report(syn)
        self.assertIn("Finding one [1]. Finding tw", report)
        self.assertIn("_The findings stop here: the model wrote nothing new for 5 minutes.", report)

    def test_each_missing_findings_reason_is_named(self) -> None:
        expected = {
            hpw.STATUS_NO_FIRST_TOKEN: "did not start writing within 15 minutes",
            hpw.STATUS_STALLED: "wrote nothing for 5 minutes",
            hpw.STATUS_EMPTY: "returned no text",
            hpw.STATUS_CANCELLED: "interrupted by another request",
            hpw.STATUS_FAILED: "the model call failed",
        }
        for status, phrase in expected.items():
            with self.subTest(status=status):
                syn = self._synth(hpw.HelperCallResult("", status))
                self.assertFalse(syn.synthesized)
                self.assertEqual(syn.status, status)
                report = self._report(syn)
                self.assertIn("## Findings\n\n_No findings: ", report)
                self.assertIn(phrase, report)
                self.assertIn("ask again to retry", report)
                self.assertIn("## Bibliography", report)

    def test_empty_plain_text_is_named_too(self) -> None:
        syn = self._synth("   ")
        self.assertEqual(syn.status, hpw.STATUS_EMPTY)
        self.assertIn("returned no text", self._report(syn))

    def test_no_model_call_means_no_note(self) -> None:
        syn = synthesize_deep_research_findings("Q", self.bundle, generate_fn=None)
        self.assertEqual(syn.status, "not_run")
        self.assertNotIn("## Findings", self._report(syn))
        self.assertEqual(synthesis_note("not_run"), "")
        self.assertEqual(synthesis_note(hpw.STATUS_STOPPED), "")

    def test_notification_names_the_outcome(self) -> None:
        def body(**kw):
            return deep_research_complete_event(session_id="s", query="Q", source_count=4, **kw).body

        self.assertEqual(body(synthesis_applied=True, synthesis_status="ok"), "Q — synthesized report · 4 source(s)")
        self.assertEqual(body(synthesis_applied=True, synthesis_status="cut_off"), "Q — findings cut off · 4 source(s)")
        self.assertEqual(body(synthesis_status="no_first_token"), "Q — sources only, no findings · 4 source(s)")
        self.assertEqual(body(), "Q — 4 source(s)")

    def test_worker_synthesis_call_and_panel_line(self) -> None:
        captured: list[dict] = []
        drw = DeepResearchWorker(synthesis_llm=SimpleNamespace(
            generate=lambda **k: "unused",
            generate_with_progress=lambda **k: captured.append(k) or hpw.HelperCallResult(" text ", "ok", 3.0, 2),
        ))
        res = drw._synthesis_generate(system="s", user="u", max_tokens=1400, should_stop=lambda: False)
        self.assertEqual((res.text, res.status), ("text", "ok"))
        self.assertEqual(captured[0]["task"], PrimaryEngineTask.deep_research_synthesis)
        self.assertEqual((captured[0]["temperature"], captured[0]["max_tokens"]), (0.2, 1400))

        old = DeepResearchWorker(synthesis_llm=SimpleNamespace(generate=lambda **k: ""))
        self.assertEqual(old._synthesis_generate(system="s", user="u", max_tokens=10).status, hpw.STATUS_EMPTY)

        emitted: list[str] = []
        with patch.object(drw, "_emit_progress", side_effect=lambda p, request_id: emitted.append(p.message)):
            cb = drw._synthesis_progress_cb("r1")
            cb(hpw.HelperProgress("reading", 2.0, 0, 0))
            cb(hpw.HelperProgress("reading", 2.5, 0, 0))  # same line: not sent again
            with patch("workers.deep_research_worker.time.monotonic", return_value=time.monotonic() + 5):
                cb(hpw.HelperProgress("writing", 80.0, 180, 240))
        self.assertEqual(emitted, ["Reading the sources…", "Writing the findings · 1 min 20 s · 180 words"])


if __name__ == "__main__":
    unittest.main()
