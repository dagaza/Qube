"""Think fixes in the internal engine: the reasoning channel, its budget, and
thinking off for helper calls and output-check retries (fake model)."""
from __future__ import annotations

import queue
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import workers.native_llama_engine as ne  # noqa: E402
from core.cognition_prompt_adapter import QWEN3_EMPTY_THINK  # noqa: E402
from core.execution_policy import (  # noqa: E402
    _policy_thinking_user_off,
    _policy_thinking_user_on,
)
from core.prompt_contract import PromptContract, stops_for_format  # noqa: E402
from core.prompt_template_router import RenderPromptBundle  # noqa: E402
from core.reasoning_channel import FORCED_CLOSE_NOTE  # noqa: E402

THINK_ON_PROMPT = (
    "<|im_start|>system\nYou are Qube.<|im_end|>\n"
    "<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n"
)
THINK_OFF_PROMPT = THINK_ON_PROMPT + "\n</think>\n\n"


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


class _ScriptedLlama:
    """Each streamed call plays the next script; non-stream calls return ``text``."""

    def __init__(self, scripts: list[list[str]], text: str = "ok") -> None:
        self.metadata = {"general.name": "Qwen3.5-9B"}
        self._chat_handlers = {"chatml": object()}
        self.chat_format = "chatml"
        self.model_path = "/m/Qwen3.5-9B-Q6_K.gguf"
        self._model = _Model()
        self.scripts = list(scripts)
        self.text = text
        self.calls: list[dict] = []

    def token_eos(self) -> int:
        return 2

    def token_bos(self) -> int:
        return 1

    def tokenize(self, data, add_bos=False, special=False):
        if isinstance(data, bytes):
            return [1] * max(1, len(data) // 4) if data else []
        return [1]

    def create_completion(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs.get("stream"):
            pieces = self.scripts.pop(0) if self.scripts else []

            def _chunks():
                for piece in pieces:
                    yield {"choices": [{"text": piece, "finish_reason": None}]}
                yield {"choices": [{"text": "", "finish_reason": "stop"}]}

            return _chunks()
        return {"choices": [{"text": self.text}]}


def _bundle_stub(prompt: str):
    policies: list = []

    def _inner(*args, **kwargs):
        policies.append(args[3] if len(args) > 3 else kwargs.get("execution_policy"))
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

    _inner.policies = policies  # type: ignore[attr-defined]
    return _inner


def _engine(llama: _ScriptedLlama) -> ne.NativeLlamaEngine:
    eng = ne.NativeLlamaEngine()
    eng._llama = llama
    eng._model_path = llama.model_path
    return eng


def _generate(eng, policy, prompt: str, *, max_tokens: int = 300) -> list[tuple[str, object]]:
    tq: queue.Queue = queue.Queue()
    cmd = {
        "token_queue": tq,
        "done_event": threading.Event(),
        "messages": [{"role": "user", "content": "What is 2 + 2?"}],
        "temperature": 0.7,
        "max_tokens": max_tokens,
        "task": "chat",
        "context_window": 8192,
    }
    with patch.object(ne, "build_prompt_bundle", side_effect=_bundle_stub(prompt)), patch.object(
        eng, "get_execution_policy", return_value=policy
    ):
        eng._do_generate(cmd)
    events = []
    while not tq.empty():
        events.append(tq.get_nowait())
    return events


def _joined(events, kind: str) -> str:
    return "".join(str(v) for k, v in events if k == kind)


class TestThinkStream(unittest.TestCase):
    def test_reasoning_has_its_own_channel(self) -> None:
        llama = _ScriptedLlama(
            [["Two plus ", "two.\n", "</thi", "nk>\n\n", "The answer ", "is **4**."]]
        )
        events = _generate(_engine(llama), _policy_thinking_user_on(), THINK_ON_PROMPT)
        self.assertEqual(_joined(events, "reasoning"), "Two plus two.\n")
        self.assertEqual(_joined(events, "delta"), "The answer is **4**.")
        self.assertNotIn("</think>", _joined(events, "delta"))
        ends = [v for k, v in events if k == "reasoning_end"]
        self.assertEqual(len(ends), 1)
        self.assertEqual(ends[0]["cut_short"], "")
        self.assertEqual(events[-1], ("end", "The answer is **4**."))
        self.assertEqual(len(llama.calls), 1)
        # The reasoning allowance comes on top of the answer limit (300; floor 256).
        self.assertGreater(int(llama.calls[0]["max_tokens"]), 300)

    def test_budget_closes_reasoning_and_continues(self) -> None:
        words = [f"step{i} " for i in range(30)]
        llama = _ScriptedLlama([words, ["\n\nIt is ", "4."]])
        with patch.object(ne, "REASONING_TOKEN_BUDGET", 8):
            events = _generate(_engine(llama), _policy_thinking_user_on(), THINK_ON_PROMPT)
        self.assertEqual(len(llama.calls), 2)
        second = llama.calls[1]
        self.assertTrue(second["stream"])
        self.assertEqual(
            second["prompt"],
            THINK_ON_PROMPT + "".join(words[:8]).rstrip() + FORCED_CLOSE_NOTE + "</think>\n\n",
        )
        self.assertLessEqual(int(second["max_tokens"]), 300)
        self.assertEqual(_joined(events, "delta"), "It is 4.")
        ends = [v for k, v in events if k == "reasoning_end"]
        self.assertEqual(ends[0]["cut_short"], "tokens")
        self.assertEqual(events[-1], ("end", "It is 4."))

    def test_think_off_stream_unchanged(self) -> None:
        llama = _ScriptedLlama([["The answer ", "is 4."]])
        events = _generate(_engine(llama), _policy_thinking_user_off(), THINK_OFF_PROMPT)
        self.assertEqual(_joined(events, "reasoning"), "")
        self.assertEqual(_joined(events, "delta"), "The answer is 4.")
        self.assertFalse([k for k, _v in events if k == "reasoning_end"])
        self.assertEqual(int(llama.calls[0]["max_tokens"]), 300)


class TestHelpersAndRetriesNeverThink(unittest.TestCase):
    def test_helper_call_renders_with_thinking_off(self) -> None:
        llama = _ScriptedLlama([["Title"]])
        eng = _engine(llama)
        stub = _bundle_stub(THINK_OFF_PROMPT)
        cmd = {
            "out": [],
            "done_event": threading.Event(),
            "messages": [{"role": "user", "content": "Name this chat."}],
            "temperature": 0.2,
            "max_tokens": 16,
        }
        with patch.object(ne, "build_prompt_bundle", side_effect=stub), patch.object(
            eng, "get_execution_policy", return_value=_policy_thinking_user_on()
        ):
            eng._do_chat_once(cmd)
        self.assertTrue(stub.policies)
        self.assertFalse(stub.policies[0].allow_thinking_tokens)

    def test_retry_renders_with_thinking_off_and_drops_reasoning(self) -> None:
        llama = _ScriptedLlama([], text="Hmm.\n</think>\n\nFixed answer.")
        eng = _engine(llama)
        rendered = "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
        retry_contract = PromptContract(
            mode="messages",
            chat_format="chatml",
            prompt=None,
            messages=[{"role": "user", "content": "Hi"}],
            stop=stops_for_format("chatml"),
            template_source="fallback",
            confidence="medium",
        )
        with patch.object(
            ne, "reconstruct_formatted_prompt", return_value=(rendered, ["<|im_end|>"], "n")
        ) as recon, patch.object(
            eng, "get_execution_policy", return_value=_policy_thinking_user_on()
        ):
            out = eng.execute_from_contract(retry_contract, [{"role": "user", "content": "Hi"}])
        self.assertEqual(out, "Fixed answer.")
        self.assertEqual(recon.call_args.kwargs.get("chat_template_kwargs"), {"enable_thinking": False})
        self.assertTrue(llama.calls[-1]["prompt"].endswith(QWEN3_EMPTY_THINK))


if __name__ == "__main__":
    unittest.main()
