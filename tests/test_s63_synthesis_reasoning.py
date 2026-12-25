"""S63 (D149): deep research's synthesis reasons when the user had Think on as the request
started, through the chat's reasoning channel, with the 2,048-token budget alone; the reasoning
is saved with the report and shown folded above it (V234, V235). Fake models; no network."""
from __future__ import annotations

import json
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
from core.execution_policy import (  # noqa: E402
    _policy_non_thinking,
    _policy_thinking_user_off,
    _policy_thinking_user_on,
)
from core.inference.connections import InferenceConnection
from core.knowledge.deep_research import DeepResearchResult  # noqa: E402
from core.llm_execution_contract import PrimaryEngineTask  # noqa: E402
from core.prompt_template_router import RenderPromptBundle  # noqa: E402
from core.reasoning_channel import FORCED_CLOSE_NOTE  # noqa: E402
from tests.test_deep_research_synthesis import _bundle, _source  # noqa: E402
from tests.test_s62_synthesis_wait import MSGS, PROMPT, _Llama, _SimJob  # noqa: E402
from workers.deep_research_worker import DeepResearchWorker, _synthesis_reasoning  # noqa: E402
from workers.llm_worker import LLMWorker  # noqa: E402

# Qwen3.5's template with thinking on ends the prompt inside an open reasoning block.
PROMPT_OPEN = (
    "<|im_start|>system\nYou write findings.<|im_end|>\n"
    "<|im_start|>user\nQuestion<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n"
)


def _bundle_by_policy(_llama, _messages, _profile, pol, **_k):
    prompt = PROMPT_OPEN if pol.allow_thinking_tokens else PROMPT
    return (
        RenderPromptBundle(
            prompt=prompt,
            chat_format="chatml",
            stop_tokens=["<|im_end|>"],
            template_type="chatml",
            reasoning_mode="soft",
        ),
        "stub",
        None,
    )


class _ThinkLlama(_Llama):
    """Streams ``first`` on the first call and ``second`` on the next (the answer after a close)."""

    def __init__(self, first: list[str], second: list[str] = (), on_piece=None) -> None:
        super().__init__(list(first))
        self.second = list(second)
        self.on_piece = on_piece
        self.prompts: list[str] = []
        self.max_tokens: list[int] = []

    def create_completion(self, **kwargs):
        self.prompts.append(str(kwargs.get("prompt") or ""))
        self.max_tokens.append(int(kwargs.get("max_tokens") or 0))
        pieces = list(self.pieces if self.calls == 0 else self.second)
        self.calls += 1

        def _chunks():
            for piece in pieces:
                if self.on_piece is not None:
                    self.on_piece(piece)
                yield {"choices": [{"text": piece, "finish_reason": None}]}
            yield {"choices": [{"text": "", "finish_reason": "stop"}]}

        return _chunks()


class _PhaseLog(dict):
    """A progress dict that records every phase the engine writes, in order."""

    def __init__(self, *a, **k) -> None:
        super().__init__(*a, **k)
        self.phases: list[str] = []

    def __setitem__(self, key, value) -> None:
        if key == "phase":
            self.phases.append(value)
        super().__setitem__(key, value)

    def update(self, *a, **kw) -> None:  # the HTTP path writes with update()
        for key, value in dict(*a, **kw).items():
            self[key] = value


REASONED = ["Let me ", "weigh [1] ", "and [2].", "\n</think>\n\n", "Findings ", "with [1]."]


# --- the engine's helper job ---------------------------------------------------------------------
class TestEngineReasoning(unittest.TestCase):
    def setUp(self) -> None:
        self.eng = ne.NativeLlamaEngine()

    def _load(self, llama: _ThinkLlama) -> None:
        self.llama = llama
        self.eng._llama = llama
        self.eng._model_path = llama.model_path

    def _run(self, *, think: bool, request_policy=None, cancel=None):
        progress = _PhaseLog(hpw.new_progress())
        out, ev = [], threading.Event()
        self.eng.enqueue_simple_completion(
            MSGS, 0.2, 100, out, ev, task=PrimaryEngineTask.deep_research_synthesis,
            progress=progress, cancel_event=cancel, think=think,
        )
        cmd = self.eng._cmd_queue.get(timeout=1)
        self.eng._begin_active_job(cmd)
        # The live Think setting is off: the request's setting decides (D149).
        with patch.object(ne, "build_prompt_bundle", side_effect=_bundle_by_policy), patch.object(
            self.eng, "get_execution_policy", return_value=_policy_thinking_user_off()
        ), patch.object(
            self.eng, "_policy_with_user_think",
            return_value=request_policy or _policy_thinking_user_on(),
        ):
            self.eng._do_chat_once(cmd)
        self.assertTrue(ev.is_set())
        return out, progress

    def test_think_on_reasons_and_the_answer_is_the_text(self) -> None:
        self._load(_ThinkLlama(REASONED))
        out, progress = self._run(think=True)
        self.assertEqual(out[0].strip(), "Findings with [1].")
        self.assertNotIn("weigh", out[0])
        self.assertEqual(self.llama.prompts[0], PROMPT_OPEN)
        # The answer keeps its limit; the reasoning budget comes on top.
        self.assertEqual(self.llama.max_tokens[0], 100 + ne.REASONING_TOKEN_BUDGET)
        reasoning = progress["reasoning"]
        self.assertIn("weigh [1]", reasoning["text"])
        self.assertEqual(reasoning["cut_short"], "")
        self.assertGreater(reasoning["tokens"], 0)
        self.assertEqual(progress["text"].strip(), "Findings with [1].")
        self.assertNotIn("reasoning_skipped", progress)
        # Thinking, then writing, then the output check.
        self.assertEqual(progress.phases, ["reading", "thinking", "writing", "checking"])
        self.assertEqual(progress["tokens"], len(REASONED))

    def test_the_budget_closes_the_reasoning_and_the_model_answers(self) -> None:
        self._load(_ThinkLlama(["a ", "b ", "c ", "d ", "e ", "f "], ["Findings ", "[1]."]))
        with patch.object(ne, "REASONING_TOKEN_BUDGET", 3):
            out, progress = self._run(think=True)
        self.assertEqual(out[0].strip(), "Findings [1].")
        self.assertEqual(self.llama.calls, 2)
        self.assertEqual(self.llama.max_tokens[0], 103)
        # The model reads the prompt and its reasoning again, with the note and the closing tag.
        self.assertTrue(self.llama.prompts[1].startswith(PROMPT_OPEN))
        self.assertIn(FORCED_CLOSE_NOTE.strip(), self.llama.prompts[1])
        self.assertIn("</think>", self.llama.prompts[1])
        self.assertEqual(progress["reasoning"]["cut_short"], "tokens")
        self.assertEqual(progress["reasoning"]["tokens"], 3)
        self.assertEqual(
            progress.phases, ["reading", "thinking", "rereading", "writing", "checking"]
        )

    def test_no_time_limit_on_the_reasoning(self) -> None:
        # D149 (a): the 2,048 tokens alone; the chat's 300 s does not apply here.
        seen: dict = {}
        real = ne.run_reasoning_stream

        def _spy(*a, **k):
            seen.update(k)
            return real(*a, **k)

        self._load(_ThinkLlama(REASONED))
        with patch.object(ne, "run_reasoning_stream", side_effect=_spy):
            self._run(think=True)
        self.assertEqual(seen["reasoning_time_budget_s"], float("inf"))
        self.assertEqual(seen["reasoning_token_budget"], ne.REASONING_TOKEN_BUDGET)
        self.assertEqual(seen["answer_token_budget"], 100)

    def test_think_off_is_s62s_call(self) -> None:
        self._load(_ThinkLlama(["Findings ", "with [1]."]))
        out, progress = self._run(think=False)
        self.assertEqual(out, ["Findings with [1]."])
        self.assertEqual(self.llama.prompts, [PROMPT])
        self.assertEqual(self.llama.max_tokens, [100])
        self.assertNotIn("reasoning", progress)
        self.assertNotIn("reasoning_skipped", progress)
        self.assertEqual(progress.phases, ["reading", "writing", "checking"])

    def test_a_model_that_cannot_reason_is_named(self) -> None:
        self._load(_ThinkLlama(["Findings ", "with [1]."]))
        out, progress = self._run(think=True, request_policy=_policy_non_thinking())
        self.assertEqual(out, ["Findings with [1]."])
        self.assertEqual(self.llama.prompts, [PROMPT])
        self.assertEqual(self.llama.max_tokens, [100])
        self.assertEqual(progress["reasoning_skipped"], "model")
        self.assertNotIn("reasoning", progress)

    def test_too_small_a_context_does_not_reason(self) -> None:
        # D149 (b): the prompt, the full budget and the answer must fit, or no reasoning.
        self._load(_ThinkLlama(["Findings ", "with [1]."]))
        self.eng._n_ctx = 1000
        out, progress = self._run(think=True)
        self.assertEqual(out, ["Findings with [1]."])
        self.assertEqual(self.llama.prompts, [PROMPT])  # rendered again, thinking off
        self.assertEqual(self.llama.max_tokens, [100])
        self.assertEqual(progress["reasoning_skipped"], "context")

    def test_the_context_check_counts_prompt_budget_and_answer(self) -> None:
        self._load(_ThinkLlama(REASONED))
        prompt_tokens = len(PROMPT_OPEN) // 4  # the stand-in tokenizer
        self.eng._n_ctx = prompt_tokens + ne.REASONING_TOKEN_BUDGET + 100
        _out, progress = self._run(think=True)
        self.assertIn("reasoning", progress)
        self.eng._n_ctx -= 1
        self._load(_ThinkLlama(REASONED))
        _out, progress = self._run(think=True)
        self.assertEqual(progress["reasoning_skipped"], "context")

    def test_stop_while_thinking_cancels_the_job(self) -> None:
        cancel = threading.Event()
        seen: list[str] = []

        def _on_piece(piece: str) -> None:
            seen.append(piece)
            if len(seen) == 2:
                cancel.set()

        self._load(_ThinkLlama(REASONED, on_piece=_on_piece))
        out, progress = self._run(think=True, cancel=cancel)
        self.assertEqual(out, [""])
        self.assertTrue(progress.get("cancelled"))
        self.assertNotIn("reasoning", progress)
        self.assertEqual(len(seen), 2)

    def test_the_request_setting_resolves_the_policy(self) -> None:
        captured: list = []

        def _resolve(profile, user_think, mode):
            captured.append(user_think)
            return _policy_thinking_user_on()

        with patch.object(ne, "resolve_execution_policy", side_effect=_resolve), patch.object(
            ne, "get_engine_mode", return_value="internal"
        ):
            pol = self.eng._policy_with_user_think(True)
        self.assertEqual(captured, [True])
        self.assertTrue(pol.allow_thinking_tokens)


# --- the wait rule with reasoning, on a simulated clock -----------------------------------------
def _script(steps):
    """``steps``: (from_t, phase, token_every or None) in order; tokens add no text while thinking."""

    def script(t: float, p: dict) -> None:
        current = None
        for start, phase, every in steps:
            if t >= start:
                current = (start, phase, every)
        if current is None:
            return
        start, phase, every = current
        p.setdefault("started_at", 0.0)
        if every:
            n = int((t - start) // every) + 1
            p.update(tokens=int(p.get("base", 0)) + n, last_token_at=start + (n - 1) * every)
        if p.get("phase") != phase:
            p.update(phase=phase, phase_at=start)

    return script


class TestWaitRuleWithReasoning(unittest.TestCase):
    def test_a_long_reasoning_keeps_the_wait_going(self) -> None:
        # 25 minutes of reasoning on a slow machine: tokens are progress, not a quiet phase.
        job = _SimJob(_script([(0, "reading", None), (10, "thinking", 5.0)]), finish_at=1500)
        self.assertEqual(job.run(), hpw.WAIT_DONE)

    def test_reasoning_that_stops_is_a_stall(self) -> None:
        steps = _script([(0, "reading", None), (10, "thinking", 5.0)])

        def script(t: float, p: dict) -> None:
            steps(min(t, 100.0), p)  # the last token comes at 100 s

        job = _SimJob(script)
        self.assertEqual(job.run(), hpw.WAIT_STALLED)
        self.assertLess(job.t, 100 + hpw.STALL_AFTER_WRITING_S + 5)

    def test_the_read_after_an_early_close_is_a_quiet_phase(self) -> None:
        # 10 minutes to read the prompt and the reasoning again: within the 15-minute allowance.
        job = _SimJob(
            _script([(0, "reading", None), (10, "thinking", 5.0), (300, "rereading", None),
                     (900, "writing", 5.0)]),
            finish_at=1000,
        )
        self.assertEqual(job.run(), hpw.WAIT_DONE)

    def test_a_read_past_the_allowance_ends_the_wait(self) -> None:
        job = _SimJob(_script([(0, "reading", None), (10, "thinking", 5.0), (300, "rereading", None)]))
        self.assertEqual(job.run(), hpw.WAIT_NO_FIRST_TOKEN)
        self.assertGreater(job.t, 300 + hpw.QUIET_PHASE_S)


# --- LLMWorker.generate_with_progress --------------------------------------------------------------
class _ThinkFakeEngine:
    def __init__(self, *, reasoning: dict | None = None, skipped: str = "") -> None:
        self.reasoning = reasoning
        self.skipped = skipped
        self.kwargs: dict = {}

    def consume_last_job_cancelled(self) -> bool:
        return False

    def enqueue_simple_completion(self, messages, temperature, max_tokens, out, done, **kw) -> None:
        self.kwargs = dict(kw)
        progress = kw["progress"]

        def _run() -> None:
            now = time.monotonic()
            progress.update(started_at=now, phase_at=now, phase="reading")
            if kw.get("think") and self.reasoning:
                progress.update(tokens=1, last_token_at=now)
                progress.update(phase_at=now, phase="thinking")
            t = time.monotonic()
            progress.update(tokens=2, last_token_at=t, text="Findings [1].")
            progress.update(phase_at=t, phase="writing")
            if kw.get("think") and self.reasoning:
                progress["reasoning"] = dict(self.reasoning)
            if kw.get("think") and self.skipped:
                progress["reasoning_skipped"] = self.skipped
            out.append("Findings [1].")
            done.set()

        threading.Thread(target=_run, daemon=True).start()


def _worker(engine=None, *, mode: str = "internal"):
    w = SimpleNamespace(
        engine_mode=mode,
        _native_engine=engine,
        _connection_for_request=lambda: InferenceConnection("test", "Test", "llamacpp", "http://127.0.0.1:8080/v1"),
    )
    w._stream_helper_over_http = lambda *a, **k: LLMWorker._stream_helper_over_http(w, *a, **k)
    return w


def _call(w, **kw):
    return LLMWorker.generate_with_progress(
        w, task=PrimaryEngineTask.deep_research_synthesis, system="s", user="u",
        temperature=0.2, max_tokens=100, debug_caller="deep_research_synthesis", **kw,
    )


class _Resp:
    def __init__(self, lines: list[str]) -> None:
        self.lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def raise_for_status(self):
        return None

    def iter_lines(self, decode_unicode=False):
        yield from self.lines


class TestGenerateWithProgress(unittest.TestCase):
    REASONING = {"text": "weighing [1]", "seconds": 4.0, "tokens": 1, "cut_short": ""}

    def test_think_reaches_the_engine_and_the_reasoning_comes_back(self) -> None:
        eng = _ThinkFakeEngine(reasoning=self.REASONING)
        res = _call(_worker(eng), think=True)
        self.assertTrue(eng.kwargs.get("think"))
        self.assertEqual((res.text, res.status), ("Findings [1].", hpw.STATUS_OK))
        self.assertEqual(res.reasoning, self.REASONING)
        self.assertEqual(res.reasoning_skipped, "")

    def test_think_off_sends_nothing_new(self) -> None:
        eng = _ThinkFakeEngine(reasoning=self.REASONING)
        res = _call(_worker(eng))
        self.assertNotIn("think", eng.kwargs)
        self.assertIsNone(res.reasoning)
        self.assertEqual(res.reasoning_skipped, "")

    def test_why_the_engine_did_not_reason_comes_back(self) -> None:
        res = _call(_worker(_ThinkFakeEngine(skipped="context")), think=True)
        self.assertEqual(res.status, hpw.STATUS_OK)
        self.assertEqual(res.reasoning_skipped, "context")

    def test_an_external_engine_never_gets_qubes_think(self) -> None:
        lines = [
            'data: {"choices":[{"delta":{"content":"Findings [1]."},"finish_reason":null}]}',
            "data: [DONE]",
        ]
        seen: dict = {}

        def _post(url, **kw):
            seen.update(kw)
            return _Resp(lines)

        with patch("workers.llm_worker.requests.post", side_effect=_post):
            res = _call(_worker(mode="external"), think=True)
        self.assertEqual(res.text, "Findings [1].")
        self.assertEqual(res.reasoning_skipped, "external")
        self.assertIsNone(res.reasoning)
        self.assertNotIn("chat_template_kwargs", seen["json"])

    def test_external_reasoning_in_its_own_field_shows_as_thinking(self) -> None:
        # V235: the panel read "Writing the findings · 0 words" while the server sent reasoning.
        lines = [
            'data: {"choices":[{"delta":{"role":"assistant","content":null},"finish_reason":null}]}',
            'data: {"choices":[{"delta":{"reasoning_content":"Weighing "},"finish_reason":null}]}',
            'data: {"choices":[{"delta":{"reasoning":"the sources."},"finish_reason":null}]}',
            'data: {"choices":[{"delta":{"content":"Findings "},"finish_reason":null}]}',
            'data: {"choices":[{"delta":{"content":"[1]."},"finish_reason":null}]}',
            'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}',
            "data: [DONE]",
        ]
        progress = _PhaseLog(hpw.new_progress())
        out, done = [], threading.Event()
        w = _worker(mode="external")
        with patch("workers.llm_worker.requests.post", return_value=_Resp(lines)):
            LLMWorker._stream_helper_over_http(
                w, MSGS, 0.2, 100, out, done, progress, threading.Event(), read_timeout_s=5.0
            )
        self.assertEqual(out, ["Findings [1]."])
        self.assertEqual(progress.phases, ["reading", "thinking", "writing"])
        self.assertEqual(progress["text"], "Findings [1].")
        self.assertEqual(progress["tokens"], 5)


# --- the deep-research worker, the report and the chat ------------------------------------------
class TestWorkerAndReport(unittest.TestCase):
    REASONING = {"text": "Source [1] says more than [2].", "seconds": 207.0, "tokens": 2048,
                 "cut_short": "tokens"}

    def test_the_synthesis_call_passes_think_and_keeps_the_reasoning(self) -> None:
        captured: list[dict] = []
        res_in = hpw.HelperCallResult(" Findings [1]. ", "ok", 3.0, 9, reasoning=self.REASONING)
        drw = DeepResearchWorker(synthesis_llm=SimpleNamespace(
            generate=lambda **k: "unused",
            generate_with_progress=lambda **k: captured.append(k) or res_in,
        ))
        res = drw._synthesis_generate(system="s", user="u", max_tokens=1400, think=True)
        self.assertTrue(captured[0]["think"])
        self.assertEqual(res.text, "Findings [1].")
        self.assertEqual(res.reasoning, self.REASONING)
        drw._synthesis_generate(system="s", user="u", max_tokens=1400)
        self.assertNotIn("think", captured[1])

    def test_the_planner_never_thinks(self) -> None:
        captured: list[dict] = []
        drw = DeepResearchWorker(synthesis_llm=SimpleNamespace(
            generate=lambda **k: captured.append(k) or '{"queries": ["a b c"]}',
        ))
        drw._decompose_generate("system", "user")
        self.assertTrue(captured)
        self.assertNotIn("think", captured[0])
        self.assertEqual(captured[0]["task"], PrimaryEngineTask.deep_research_decompose)

    def test_the_panel_says_thinking(self) -> None:
        drw = DeepResearchWorker(synthesis_llm=None)
        emitted: list[str] = []
        with patch.object(drw, "_emit_progress",
                          side_effect=lambda p, request_id: emitted.append(p.message)):
            cb = drw._synthesis_progress_cb("r1")
            cb(hpw.HelperProgress("reading", 2.0, 0, 0))
            with patch("workers.deep_research_worker.time.monotonic", return_value=time.monotonic() + 5):
                cb(hpw.HelperProgress("thinking", 125.0, 0, 900))
            with patch("workers.deep_research_worker.time.monotonic", return_value=time.monotonic() + 10):
                cb(hpw.HelperProgress("writing", 250.0, 180, 2300))
        self.assertEqual(emitted, [
            "Reading the sources…",
            "Thinking about the sources · 2 min 5 s",
            "Writing the findings · 4 min 10 s · 180 words",
        ])

    def test_reasoning_summary_and_saved_block(self) -> None:
        self.assertEqual(_synthesis_reasoning(None, think=False),
                         {"saved": None, "summary": {"skipped": "think_off"}})
        ok = hpw.HelperCallResult("Findings [1].", "ok", reasoning=self.REASONING)
        r = _synthesis_reasoning(ok, think=True)
        self.assertEqual(r["saved"], self.REASONING)
        self.assertEqual(r["summary"], {"tokens": 2048, "seconds": 207.0, "cut_short": "tokens"})
        self.assertNotIn("text", r["summary"])
        # No findings: no block, but the diagnostics keep what happened.
        empty = hpw.HelperCallResult("", "empty", reasoning=self.REASONING)
        self.assertIsNone(_synthesis_reasoning(empty, think=True)["saved"])
        skipped = hpw.HelperCallResult("Findings [1].", "ok", reasoning_skipped="context")
        self.assertEqual(_synthesis_reasoning(skipped, think=True),
                         {"saved": None, "summary": {"skipped": "context"}})

    def _finalize(self, *, think: bool):
        res = hpw.HelperCallResult("Finding one [1]. Finding two [2].", "ok", 3.0, 9,
                                   reasoning=self.REASONING if think else None)
        captured: list[dict] = []
        drw = DeepResearchWorker(synthesis_llm=SimpleNamespace(
            generate=lambda **k: "unused",
            generate_with_progress=lambda **k: captured.append(k) or res,
        ))
        bundle = _bundle(sources=(_source(sid="a", title="Trial A"), _source(sid="b", title="Trial B")))
        result = DeepResearchResult(query="Q", sub_queries=("Q",), merged_bundle=bundle)
        from core.deep_research_pro_features import resolve_deep_research_profile

        with patch.object(drw, "_record_bundle_trace"), patch.object(drw, "_emit_progress"):
            out = drw._finalize_report(
                result, {"think": think}, request_id="r1", session_id="s1",
                profile_spec=resolve_deep_research_profile().spec,
            )
        return captured, out

    def test_the_report_carries_the_reasoning_apart_from_its_text(self) -> None:
        captured, (report, _src, diagnostics, _tr, _bd, reasoning) = self._finalize(think=True)
        self.assertTrue(captured[0]["think"])
        self.assertEqual(reasoning, self.REASONING)
        self.assertNotIn("Source [1] says more", report)
        self.assertEqual(diagnostics["synthesis_reasoning"]["cut_short"], "tokens")
        self.assertEqual(diagnostics["synthesis_status"], "ok")

    def test_think_off_report_has_no_reasoning(self) -> None:
        captured, (_report, _src, diagnostics, _tr, _bd, reasoning) = self._finalize(think=False)
        self.assertNotIn("think", captured[0])
        self.assertIsNone(reasoning)
        self.assertEqual(diagnostics["synthesis_reasoning"], {"skipped": "think_off"})


class TestChatView(unittest.TestCase):
    REASONING = {"text": "Source [1] says more than [2].", "seconds": 207.0, "tokens": 2048,
                 "cut_short": "tokens"}

    def _view(self):
        from ui.views.conversations_view import ConversationsView

        calls: dict[str, list] = {"add_message": [], "blocks": [], "enqueue": []}
        view = SimpleNamespace(
            _active_deep_research_request_id="r1",
            _deep_research_session_id="s1",
            _deep_research_in_progress=True,
            active_session_id="s1",
            _is_agent_typing=False,
            current_agent_msg=None,
        )
        view._hide_deep_research_progress = lambda: None
        view._refresh_send_stop_button = lambda: None
        view._flush_agent_markdown_coalesce_immediate = lambda **k: None
        view.db = SimpleNamespace(
            add_message=lambda *a, **k: calls["add_message"].append((a, k)) or "m1"
        )
        view.log_agent_token = lambda *a, **k: setattr(view, "_is_agent_typing", True)
        view._ensure_reasoning_block = lambda saved=None: calls["blocks"].append(saved)
        return ConversationsView, view, calls

    def test_the_report_shows_and_saves_its_reasoning_folded(self) -> None:
        cls, view, calls = self._view()
        cls.on_deep_research_finished(view, {
            "request_id": "r1", "session_id": "s1", "status": "ok",
            "report_markdown": "## Findings\nFinding one [1].", "sources": [],
            "synthesis_reasoning": self.REASONING,
        })
        (args, kw), = calls["add_message"]
        self.assertEqual(args[2], "## Findings\nFinding one [1].")
        self.assertEqual(json.loads(kw["sources_json"])["reasoning"], self.REASONING)
        self.assertEqual(calls["blocks"], [self.REASONING])

    def test_a_report_without_reasoning_is_unchanged(self) -> None:
        cls, view, calls = self._view()
        cls.on_deep_research_finished(view, {
            "request_id": "r1", "session_id": "s1", "status": "ok",
            "report_markdown": "## Findings\nFinding one [1].", "sources": [],
        })
        (_args, kw), = calls["add_message"]
        self.assertIsNone(kw["sources_json"])
        self.assertEqual(calls["blocks"], [])

    def test_the_request_carries_the_think_setting(self) -> None:
        cls, view, calls = self._view()
        view._ensure_active_session_for_send = lambda: "s1"
        view.log_user_message = lambda *a, **k: None
        view._notify_composer_toast = lambda *a, **k: None
        view._begin_deep_research_progress = lambda *a, **k: None
        view.workers = {"deep_research": SimpleNamespace(enqueue=calls["enqueue"].append)}
        for setting, expected in ((True, True), (False, False), (None, False)):
            with patch("ui.views.conversations_view.get_native_reasoning_display_user_override",
                       return_value=setting):
                cls._submit_deep_research(view, raw="Q", query="Q", enforced_skills=())
            self.assertIs(calls["enqueue"][-1]["think"], expected)


if __name__ == "__main__":
    unittest.main()
