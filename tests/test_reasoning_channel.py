"""Think fixes: the reasoning channel, its budget, and where reasoning may not go.

The recorded fixture holds two raw Qwen3.5-9B outputs with Think on (synthetic
questions); see its ``_about``.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.execution_policy import (  # noqa: E402
    _policy_non_thinking,
    _policy_thinking_user_on,
    thinking_off_for_call,
)
from core.knowledge.ui_sources_payload import (  # noqa: E402
    decode_forensics_payload,
    decode_reasoning_payload,
    decode_sources_payload,
    encode_sources_payload,
)
from core.prompt_template_router import apply_reasoning_injection  # noqa: E402
from core.reasoning_channel import (  # noqa: E402
    CUT_SHORT_ENDED,
    CUT_SHORT_LOOP,
    CUT_SHORT_TIME,
    CUT_SHORT_TOKENS,
    FORCED_CLOSE_NOTE,
    ReasoningChannelSplitter,
    prompt_opens_reasoning,
    run_reasoning_stream,
    split_saved_reply,
    strip_saved_reasoning,
)

FIXTURE = ROOT / "tests" / "fixtures" / "think_raw_outputs_recorded.json"
QWEN35_THINK_ON_TAIL = "<|im_start|>assistant\n<think>\n"
QWEN35_THINK_OFF_TAIL = "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def _feed_all(splitter: ReasoningChannelSplitter, text: str, step: int) -> tuple[str, str]:
    reasoning, answer = "", ""
    for i in range(0, len(text), step):
        r, a = splitter.feed(text[i : i + step])
        reasoning += r
        answer += a
    r, a = splitter.flush()
    return reasoning + r, answer + a


def _chunks(pieces: list[str], finish: str = "stop"):
    for piece in pieces:
        yield {"choices": [{"text": piece, "finish_reason": None}]}
    yield {"choices": [{"text": "", "finish_reason": finish}]}


class _Recorder:
    def __init__(self) -> None:
        self.events: list[tuple[str, object]] = []
        self.continuations: list[str] = []

    def reasoning(self) -> str:
        return "".join(str(v) for k, v in self.events if k == "reasoning")

    def answer(self) -> str:
        return "".join(str(v) for k, v in self.events if k == "answer")

    def ends(self) -> list[dict]:
        return [v for k, v in self.events if k == "end"]  # type: ignore[misc]


def _run(first, continuation=None, **kw):
    rec = _Recorder()

    def _cont(text: str):
        rec.continuations.append(text)
        return continuation if continuation is not None else _chunks([])

    params = dict(
        splitter=ReasoningChannelSplitter("</think>"),
        start_continuation=_cont,
        on_reasoning=lambda r: rec.events.append(("reasoning", r)),
        on_answer=lambda a: rec.events.append(("answer", a)),
        on_reasoning_end=lambda info: rec.events.append(("end", info)),
        should_abort=lambda: None,
        answer_token_budget=1000,
    )
    params.update(kw)
    result = run_reasoning_stream(first, **params)
    return rec, result


class TestPromptOpensReasoning(unittest.TestCase):
    def test_template_prefilled_open_tag(self) -> None:
        self.assertEqual(prompt_opens_reasoning("...user turn" + QWEN35_THINK_ON_TAIL), "</think>")

    def test_empty_closed_block_is_not_open(self) -> None:
        self.assertIsNone(prompt_opens_reasoning("...user turn" + QWEN35_THINK_OFF_TAIL))

    def test_plain_assistant_header(self) -> None:
        self.assertIsNone(prompt_opens_reasoning("<|im_start|>assistant\n"))

    def test_tag_earlier_in_history_is_not_open(self) -> None:
        prompt = "<|im_start|>user\nWhat is <think>?<|im_end|>\n<|im_start|>assistant\n"
        self.assertIsNone(prompt_opens_reasoning(prompt))


class TestSplitter(unittest.TestCase):
    def test_prompt_opened_block_any_chunking(self) -> None:
        raw = "Let me add.\n2 + 2 = 4.\n</think>\n\nThe answer is **4**."
        for step in (1, 2, 3, 5, 64):
            splitter = ReasoningChannelSplitter("</think>")
            reasoning, answer = _feed_all(splitter, raw, step)
            self.assertEqual(reasoning, "Let me add.\n2 + 2 = 4.\n", step)
            self.assertEqual(answer, "The answer is **4**.", step)
            self.assertTrue(splitter.reasoning_closed)

    def test_model_opened_block(self) -> None:
        raw = "<think>\nShort.\n</think>\n\nHello!"
        splitter = ReasoningChannelSplitter(None)
        reasoning, answer = _feed_all(splitter, raw, 2)
        self.assertEqual(reasoning.strip(), "Short.")
        self.assertEqual(answer, "Hello!")
        self.assertTrue(splitter.saw_reasoning)

    def test_no_tags_is_all_answer(self) -> None:
        splitter = ReasoningChannelSplitter(None)
        reasoning, answer = _feed_all(splitter, "a < b and <b>bold</b>", 1)
        self.assertEqual((reasoning, answer), ("", "a < b and <b>bold</b>"))
        self.assertFalse(splitter.saw_reasoning)

    def test_tags_inside_an_answer_stay_text(self) -> None:
        raw = "Qwen writes <think> first and </think> last."
        reasoning, answer = _feed_all(ReasoningChannelSplitter(None), raw, 4)
        self.assertEqual((reasoning, answer), ("", raw))

    def test_quoted_close_tag_stays_reasoning(self) -> None:
        raw = (
            'The prompt says "You may use <think>...</think> internally", and `</think>` '
            "is a tag.\nDone.\n</think>\n\nAnswer."
        )
        for step in (1, 7):
            reasoning, answer = _feed_all(ReasoningChannelSplitter("</think>"), raw, step)
            self.assertIn("`</think>` is a tag.", reasoning)
            self.assertEqual(answer, "Answer.")

    def test_close_tag_after_text_on_the_same_line(self) -> None:
        reasoning, answer = _feed_all(ReasoningChannelSplitter("</think>"), "Done.</think>\nHi", 3)
        self.assertEqual((reasoning, answer), ("Done.", "Hi"))

    def test_close_tag_at_the_very_end(self) -> None:
        splitter = ReasoningChannelSplitter("</think>")
        reasoning, answer = _feed_all(splitter, "Done.</think>", 3)
        self.assertEqual((reasoning, answer), ("Done.", ""))
        self.assertFalse(splitter.in_reasoning)

    def test_force_close_continuation(self) -> None:
        splitter = ReasoningChannelSplitter("</think>")
        splitter.feed("Step one.\nStep tw")
        tail, continuation = splitter.force_close()
        self.assertEqual(splitter.reasoning_text, "Step one.\nStep tw")
        self.assertEqual(continuation, "Step one.\nStep tw" + FORCED_CLOSE_NOTE + "</think>\n\n")
        self.assertFalse(splitter.in_reasoning)
        _r, answer = splitter.feed("\n\nThe answer.")
        self.assertEqual(answer, "The answer.")
        self.assertEqual(tail, "")

    def test_recorded_qwen35_outputs(self) -> None:
        data = json.loads(FIXTURE.read_text(encoding="utf-8"))
        self.assertTrue(data["prompt_tail"].endswith("<think>\n"))
        opened = prompt_opens_reasoning(data["prompt_tail"])
        self.assertEqual(opened, "</think>")
        for run in data["runs"]:
            raw = run["raw"]
            cut = int(run["real_close_at_char"])
            for step in (1, 4, 9):
                splitter = ReasoningChannelSplitter(opened)
                reasoning, answer = _feed_all(splitter, raw, step)
                self.assertEqual(reasoning, raw[:cut], (run["qid"], step))
                self.assertEqual(answer, raw[cut + len("</think>") :].lstrip(), (run["qid"], step))
                self.assertNotIn("</think>", answer)
        puzzle = next(r for r in data["runs"] if r["qid"] == "puzzle")
        self.assertEqual(puzzle["quoted_close_tags"], 5)


class TestSavedReplies(unittest.TestCase):
    def test_strip_legacy_reply(self) -> None:
        self.assertEqual(strip_saved_reasoning("I think.\n</think>\n\nAnswer."), "Answer.")
        self.assertEqual(strip_saved_reasoning("<think>\nx\n</think>\n\nAnswer."), "Answer.")
        self.assertEqual(strip_saved_reasoning("Done.</think>\nAnswer."), "Answer.")

    def test_strip_leaves_plain_text(self) -> None:
        for text in (
            "I think the answer is 4.",
            "Qwen ends its reasoning with `</think>` and then answers.",
            "A block looks like <think>...</think> in the raw output.",
            "",
        ):
            self.assertEqual(strip_saved_reasoning(text), text)

    def test_split_legacy_reply(self) -> None:
        self.assertEqual(split_saved_reply("Hmm.\n</think>\n\nAnswer."), ("Hmm.", "Answer."))
        self.assertEqual(split_saved_reply("<think>\nHmm.\n</think>\n\nA."), ("Hmm.", "A."))
        self.assertEqual(split_saved_reply("Just an answer."), ("", "Just an answer."))

    def test_recorded_outputs_saved_as_one_reply(self) -> None:
        data = json.loads(FIXTURE.read_text(encoding="utf-8"))
        for run in data["runs"]:
            reasoning, answer = split_saved_reply(run["raw"])
            self.assertTrue(reasoning)
            self.assertNotIn("</think>", answer)
            self.assertEqual(answer, strip_saved_reasoning(run["raw"]))


class TestRunReasoningStream(unittest.TestCase):
    def test_reasoning_then_answer(self) -> None:
        rec, result = _run(_chunks(["Think", "ing.\n", "</think>", "\n\nThe ", "answer."]))
        self.assertEqual(rec.reasoning(), "Thinking.\n")
        self.assertEqual(rec.answer(), "The answer.")
        self.assertEqual(len(rec.ends()), 1)
        kinds = [k for k, _v in rec.events]
        self.assertLess(kinds.index("end"), kinds.index("answer"))
        self.assertEqual(rec.continuations, [])
        self.assertEqual(result.finish_reason, "stop")
        self.assertEqual(result.cut_short, "")
        self.assertFalse(result.continued)

    def test_token_budget_closes_and_continues(self) -> None:
        words = [f"w{i} " for i in range(40)]
        rec, result = _run(
            _chunks(words),
            continuation=_chunks(["\n\nFinal ", "answer."]),
            reasoning_token_budget=10,
        )
        self.assertEqual(len(rec.continuations), 1)
        cont = rec.continuations[0]
        self.assertTrue(cont.startswith("w0 w1 "))
        self.assertTrue(cont.endswith(FORCED_CLOSE_NOTE + "</think>\n\n"))
        self.assertEqual(rec.answer(), "Final answer.")
        self.assertEqual(result.cut_short, CUT_SHORT_TOKENS)
        self.assertTrue(result.continued)
        self.assertEqual(result.reasoning_tokens, 10)
        self.assertEqual(rec.ends()[0]["cut_short"], CUT_SHORT_TOKENS)

    def test_time_budget_closes(self) -> None:
        now = [0.0]

        def clock() -> float:
            now[0] += 1.0
            return now[0]

        rec, result = _run(
            _chunks([f"w{i} " for i in range(40)]),
            continuation=_chunks(["Answer."]),
            reasoning_time_budget_s=5.0,
            clock=clock,
        )
        self.assertEqual(result.cut_short, CUT_SHORT_TIME)
        self.assertEqual(rec.answer(), "Answer.")

    def test_loop_closes(self) -> None:
        rec, result = _run(
            _chunks(["Wait "] * 200),
            continuation=_chunks(["Answer."]),
        )
        self.assertEqual(result.cut_short, CUT_SHORT_LOOP)
        self.assertEqual(rec.answer(), "Answer.")

    def test_stream_ending_inside_reasoning_continues(self) -> None:
        rec, result = _run(
            _chunks(["Still ", "thinking"], finish="length"),
            continuation=_chunks(["Answer."]),
        )
        self.assertEqual(result.cut_short, CUT_SHORT_ENDED)
        self.assertEqual(rec.answer(), "Answer.")
        self.assertEqual(len(rec.ends()), 1)

    def test_close_tag_as_last_text_does_not_continue(self) -> None:
        rec, result = _run(_chunks(["Done.", "</think>"]))
        self.assertEqual(rec.continuations, [])
        self.assertEqual(rec.reasoning(), "Done.")
        self.assertEqual(result.cut_short, "")

    def test_abort_stops_without_continuation(self) -> None:
        calls = [0]

        def abort():
            calls[0] += 1
            return "cancelled" if calls[0] > 2 else None

        rec, result = _run(_chunks(["a ", "b ", "c ", "d "]), should_abort=abort)
        self.assertEqual(result.finish_reason, "cancelled")
        self.assertEqual(rec.continuations, [])

    def test_answer_budget(self) -> None:
        rec, result = _run(
            _chunks(["R.\n", "</think>\n\n", "one ", "two ", "three ", "four "]),
            answer_token_budget=2,
        )
        self.assertEqual(result.finish_reason, "length")
        self.assertEqual(rec.answer(), "one two ")


class TestThinkingOffForCall(unittest.TestCase):
    def test_think_on_becomes_off(self) -> None:
        pol = thinking_off_for_call(_policy_thinking_user_on())
        self.assertFalse(pol.allow_thinking_tokens)
        self.assertTrue(pol.strip_thinking_output)

    def test_off_unchanged(self) -> None:
        pol = _policy_non_thinking()
        self.assertIs(thinking_off_for_call(pol), pol)


class TestSoftLineSkippedForQwen3(unittest.TestCase):
    PROMPT = (
        "<|im_start|>system\nYou are Qube.<|im_end|>\n"
        "<|im_start|>user\nHi<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n"
    )

    def test_qwen35_think_on_has_no_soft_line(self) -> None:
        out = apply_reasoning_injection(
            self.PROMPT, "chatml", "soft", model_path="/m/Qwen3.5-9B-Q6_K.gguf"
        )
        self.assertEqual(out, self.PROMPT)

    def test_other_models_keep_the_soft_line(self) -> None:
        out = apply_reasoning_injection(self.PROMPT, "chatml", "soft", model_path="/m/other.gguf")
        self.assertIn("You may use <think>", out)

    def test_qwen35_think_off_unchanged(self) -> None:
        out = apply_reasoning_injection(
            self.PROMPT, "chatml", "disabled", model_path="/m/Qwen3.5-9B-Q6_K.gguf"
        )
        self.assertIn("Write only the user-facing response.", out)


class TestReasoningPayload(unittest.TestCase):
    REASONING = {"text": "Because.", "seconds": 12.5, "tokens": 40, "cut_short": ""}

    def test_round_trip_alone(self) -> None:
        raw = encode_sources_payload([], reasoning=self.REASONING)
        self.assertIsNotNone(raw)
        self.assertEqual(decode_reasoning_payload(raw), self.REASONING)
        self.assertEqual(decode_sources_payload(raw), ([], None))

    def test_round_trip_with_sources_and_forensics(self) -> None:
        raw = encode_sources_payload(
            [{"title": "t"}], forensics={"k": 1}, reasoning=self.REASONING
        )
        self.assertEqual(decode_reasoning_payload(raw), self.REASONING)
        self.assertEqual(decode_sources_payload(raw)[0], [{"title": "t"}])
        self.assertEqual(decode_forensics_payload(raw), {"k": 1})

    def test_older_payloads_have_none(self) -> None:
        self.assertIsNone(decode_reasoning_payload(json.dumps([{"title": "t"}])))
        self.assertIsNone(decode_reasoning_payload(encode_sources_payload([], forensics={"k": 1})))
        self.assertIsNone(decode_reasoning_payload(None))

    def test_unchanged_without_reasoning(self) -> None:
        self.assertEqual(encode_sources_payload([{"title": "t"}]), json.dumps([{"title": "t"}]))
        self.assertIsNone(encode_sources_payload([]))


class TestHistoryGetsAnswersOnly(unittest.TestCase):
    def test_bound_session_history_strips_saved_reasoning(self) -> None:
        import workers.llm_worker as lw

        worker = SimpleNamespace(
            max_history_messages=10,
            CHAT_HISTORY_SINGLE_MESSAGE_MAX_CHARS=lw.LLMWorker.CHAT_HISTORY_SINGLE_MESSAGE_MAX_CHARS,
            _pending_salvage_message_ids=[],
        )
        history = [
            {"id": "1", "role": "user", "content": "What is </think> for?"},
            {"id": "2", "role": "assistant", "content": "Let me see.\n</think>\n\nIt ends reasoning."},
            {"id": "3", "role": "user", "content": "Thanks"},
        ]
        out = lw.LLMWorker._bound_session_history(worker, history)
        self.assertEqual(out[0]["content"], "What is </think> for?")
        self.assertEqual(out[1]["content"], "It ends reasoning.")


if __name__ == "__main__":
    unittest.main()
