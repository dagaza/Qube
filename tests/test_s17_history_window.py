"""Plan S17 (V20): token-aware chat history windowing.

U3b (docs/user_instructions_plan.md, UD57) adds the user's instructions as a fixed cost, and the turns that go without
them when even no history would leave the answer its minimum. The bodies are made up.

History windowing counted messages (default 10, each up to 14 000 chars), so
history alone could overflow a 4k window, and the S10 retrieval budget then sat
at its 1000-char floor. ``history_token_budget`` / ``fit_history_to_token_budget``
drop the oldest messages until history fits, keeping room for retrieval on
turns with sources. The matrix reuses the S10 worst-case prompt helpers.
"""

from __future__ import annotations

import math
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

_TESTS = Path(__file__).resolve().parent
for _p in (str(_TESTS.parent), str(_TESTS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core.retrieval_budget import (  # noqa: E402
    DEFAULT_RETRIEVAL_CHARS,
    TRUNCATION_SUFFIX,
    estimate_tokens,
    fit_history_to_token_budget,
    history_token_budget,
    instructions_fit,
    message_tokens,
    output_reserve_tokens,
    retrieval_char_budget,
)
from core.user_instructions.prompt import prompt_chars, prompt_tokens, render_instructions_text  # noqa: E402
from core.user_instructions.types import InstructionLayer, TurnInstructions  # noqa: E402
from core.prompt_blocks import build_prompt_blocks  # noqa: E402
from core.prompt_renderers import render_messages  # noqa: E402
from test_s10_evidence_pack import _MATRIX, _format, _history, _prompt_tokens, _sources  # noqa: E402

_SKILLS = "S" * 1200
# Up to the overflow cases: V20's ten 1500-char turns, a 30-message window, and
# ten messages at the 14 000-char single-message cap.
_HISTORY_SIZES = ((0, 0), (4, 300), (6, 600), (8, 900), (10, 1500), (30, 1500), (10, 14000))


def _turn(n_ctx: int, history: list[dict], *, has_retrieval: bool = True, count_tokens=None, instructions_tokens: int = 0):
    """What the worker does per turn: fit history, then size the block from the kept history."""
    window = fit_history_to_token_budget(
        history,
        history_token_budget(
            n_ctx=n_ctx,
            skills_chars=len(_SKILLS),
            max_output_tokens=4096,
            reserve_retrieval=has_retrieval,
            instructions_tokens=instructions_tokens,
        ),
        count_tokens=count_tokens,
    )
    budget = retrieval_char_budget(
        n_ctx=n_ctx,
        history=window.messages,
        skills_chars=len(_SKILLS),
        max_output_tokens=4096,
        count_tokens=count_tokens,
        instructions_tokens=instructions_tokens,
    )
    return window, budget


def _dense(text: str) -> int:
    """A tokenizer at 2 chars per token (tables, code, logs: the estimate assumes 4)."""
    return (len(text) + 1) // 2


def _msgs(*roles_and_chars: tuple[str, int]) -> list[dict]:
    return [{"role": r, "content": "x" * n, "id": f"m{i}"} for i, (r, n) in enumerate(roles_and_chars)]


class HistoryTokenBudgetTests(unittest.TestCase):
    def test_unknown_n_ctx_means_no_limit(self) -> None:
        for n_ctx in (None, 0, -1, "x"):
            self.assertIsNone(history_token_budget(n_ctx=n_ctx))  # type: ignore[arg-type]
        history = _history(30, 14000)
        window = fit_history_to_token_budget(history, None)
        self.assertEqual(window.reason, "no_ctx")
        self.assertEqual(len(window.messages), len(history))
        self.assertEqual(window.dropped, 0)

    def test_retrieval_turn_splits_the_room(self) -> None:
        # 4k: 4096 - 1024 reserve - 1500 overhead (4800 + 1200 skills chars) - 128 margin = 1444.
        self.assertEqual(history_token_budget(n_ctx=4096, skills_chars=1200, max_output_tokens=4096, reserve_retrieval=False), 1444)
        # Small window: retrieval keeps half (722), history the other half.
        self.assertEqual(history_token_budget(n_ctx=4096, skills_chars=1200, max_output_tokens=4096), 722)
        # Large window: retrieval keeps its full cap (8000 chars = 2000 tokens), history the rest.
        room_32k = 32768 - 4096 - 1500 - 128
        self.assertEqual(history_token_budget(n_ctx=32768, skills_chars=1200, max_output_tokens=4096), room_32k - 2000)

    def test_extra_context_comes_out_of_the_history_budget(self) -> None:
        # 32k: retrieval keeps its full cap either way, so history pays the whole 1000 tokens.
        base = history_token_budget(n_ctx=32768, skills_chars=1200, max_output_tokens=4096)
        with_attachment = history_token_budget(
            n_ctx=32768, skills_chars=1200, max_output_tokens=4096, extra_context_chars=4000
        )
        self.assertEqual(base - with_attachment, 1000)
        # 8k: the room drops below twice the cap, so the cost is shared with retrieval.
        base_8k = history_token_budget(n_ctx=8192, skills_chars=1200, max_output_tokens=4096)
        with_attachment_8k = history_token_budget(
            n_ctx=8192, skills_chars=1200, max_output_tokens=4096, extra_context_chars=4000
        )
        self.assertEqual((base_8k, with_attachment_8k), (4516 - 2000, 3516 - 3516 // 2))

    def test_budget_never_negative(self) -> None:
        self.assertEqual(history_token_budget(n_ctx=1024, skills_chars=20000, max_output_tokens=4096), 0)


class FitHistoryTests(unittest.TestCase):
    def test_fits_returns_the_same_messages(self) -> None:
        history = _msgs(("user", 400), ("assistant", 400), ("user", 40))
        window = fit_history_to_token_budget(history, 1000)
        self.assertEqual(window.reason, "fits")
        self.assertEqual(window.dropped, 0)
        self.assertEqual(len(window.messages), 3)
        for kept, orig in zip(window.messages, history):
            self.assertIs(kept, orig)  # ids and any other keys survive

    def test_drops_oldest_first_and_keeps_a_contiguous_tail(self) -> None:
        history = _msgs(("user", 800), ("assistant", 800), ("user", 800), ("assistant", 800), ("user", 40))
        per = message_tokens(history[0])  # 208
        window = fit_history_to_token_budget(history, 2 * per + message_tokens(history[-1]) + 5)
        self.assertEqual(window.reason, "trimmed")
        self.assertEqual([m["id"] for m in window.messages], ["m2", "m3", "m4"])
        self.assertEqual(window.dropped, 2)
        self.assertLessEqual(window.tokens, window.budget_tokens)

    def test_leading_assistant_is_dropped(self) -> None:
        history = _msgs(("user", 800), ("assistant", 800), ("user", 40))
        # Room for the last two only: the tail would start with the assistant turn.
        window = fit_history_to_token_budget(history, message_tokens(history[1]) + message_tokens(history[2]))
        self.assertEqual([m["id"] for m in window.messages], ["m2"])
        self.assertEqual(window.messages[0]["role"], "user")
        self.assertEqual(window.dropped, 2)

    def test_current_question_is_always_kept(self) -> None:
        history = _msgs(("user", 400), ("assistant", 400), ("user", 20000))
        window = fit_history_to_token_budget(history, 100)
        self.assertEqual(window.reason, "over_budget")
        self.assertEqual([m["id"] for m in window.messages], ["m2"])
        self.assertGreater(window.tokens, 100)

    def test_trace(self) -> None:
        window = fit_history_to_token_budget(_msgs(("user", 4000), ("assistant", 4000), ("user", 40)), 500)
        self.assertEqual(
            window.as_trace(),
            {
                "kept": 1,
                "dropped": 2,
                "tokens": window.tokens,
                "budget_tokens": 500,
                "reason": "trimmed",
                "truncated": False,
            },
        )

    def test_boundary_user_message_is_kept_truncated(self) -> None:
        history = _msgs(("user", 4000), ("assistant", 800), ("user", 40))
        budget = message_tokens(history[1]) + message_tokens(history[2]) + 300
        window = fit_history_to_token_budget(history, budget)
        self.assertEqual(window.reason, "trimmed")
        self.assertTrue(window.truncated)
        self.assertEqual([m["id"] for m in window.messages], ["m0", "m1", "m2"])
        head = window.messages[0]
        self.assertTrue(head["content"].endswith(TRUNCATION_SUFFIX))
        self.assertLess(len(head["content"]), len(history[0]["content"]))
        self.assertEqual(head["role"], "user")
        self.assertIsNot(head, history[0])  # a copy; the session history is not modified
        self.assertEqual(len(history[0]["content"]), 4000)
        self.assertLessEqual(window.tokens, budget)
        self.assertGreater(window.tokens, budget - 10)  # the room is used, not wasted
        self.assertEqual(window.dropped, 0)

    def test_little_room_drops_instead_of_truncating(self) -> None:
        history = _msgs(("user", 4000), ("assistant", 800), ("user", 40))
        budget = message_tokens(history[1]) + message_tokens(history[2]) + 100  # < 128 left
        window = fit_history_to_token_budget(history, budget)
        self.assertFalse(window.truncated)
        self.assertEqual([m["id"] for m in window.messages], ["m2"])  # leading assistant dropped too

    def test_boundary_assistant_message_is_not_truncated(self) -> None:
        # Kept truncated, it would lead the history; templates expect a user turn first.
        history = _msgs(("user", 400), ("assistant", 4000), ("user", 40))
        window = fit_history_to_token_budget(history, message_tokens(history[2]) + 500)
        self.assertFalse(window.truncated)
        self.assertEqual([m["id"] for m in window.messages], ["m2"])

    def test_model_counter_is_used_for_every_cost(self) -> None:
        history = _history(10, 1500)
        by_estimate = fit_history_to_token_budget(history, 2000)
        by_model = fit_history_to_token_budget(history, 2000, count_tokens=_dense)
        self.assertLess(len(by_model.messages), len(by_estimate.messages))
        self.assertEqual(by_model.tokens, sum(_dense(m["content"]) + 8 for m in by_model.messages))
        self.assertLessEqual(by_model.tokens, 2000)

    def test_messages_older_than_the_cut_are_not_tokenized(self) -> None:
        seen: list[int] = []

        def counting(text: str) -> int:
            seen.append(len(text))
            return estimate_tokens(text)

        history = _msgs(*([("user", 1000), ("assistant", 1000)] * 40), ("user", 40))
        fit_history_to_token_budget(history, 1500, count_tokens=counting)
        self.assertLess(len(seen), 30)  # 81 messages; only the tail and the truncation search


class HistoryMatrixTests(unittest.TestCase):
    """Acceptance: on 4k / 8k / 32k, prompt + answer reserve fit the window, history included."""

    def test_matrix_prompt_never_exceeds_n_ctx(self) -> None:
        for n_ctx in _MATRIX:
            reserve = output_reserve_tokens(n_ctx, 4096)
            for turns, chars in _HISTORY_SIZES:
                for has_retrieval in (True, False):
                    with self.subTest(n_ctx=n_ctx, turns=turns, chars=chars, retrieval=has_retrieval):
                        window, budget = _turn(n_ctx, _history(turns, chars), has_retrieval=has_retrieval)
                        self.assertNotEqual(window.reason, "over_budget")
                        self.assertEqual(window.messages[-1]["role"], "user")
                        body = _format(_sources(), budget.chars) if has_retrieval else ""
                        if has_retrieval:
                            # Neither starves: retrieval never falls to the floor.
                            self.assertNotEqual(budget.reason, "floor")
                        prompt = _prompt_tokens(window.messages, body, skills=_SKILLS, service="scientific_evidence")
                        self.assertLessEqual(prompt + reserve, n_ctx)

    def test_v20_case_overflowed_before_and_fits_now(self) -> None:
        history = _history(10, 1500)
        before = retrieval_char_budget(n_ctx=4096, history=history, skills_chars=len(_SKILLS), max_output_tokens=4096)
        self.assertEqual(before.reason, "floor")
        untrimmed = _prompt_tokens(history, _format(_sources(), before.chars), skills=_SKILLS, service="general_web")
        self.assertGreater(untrimmed + output_reserve_tokens(4096, 4096), 4096)

        window, after = _turn(4096, history)
        self.assertEqual(window.reason, "trimmed")
        self.assertGreater(after.chars, before.chars)
        trimmed = _prompt_tokens(window.messages, _format(_sources(), after.chars), skills=_SKILLS, service="general_web")
        self.assertLessEqual(trimmed + output_reserve_tokens(4096, 4096), 4096)

    def test_everything_fits_is_unchanged(self) -> None:
        """When history and a full retrieval block fit, S17 changes nothing (S10's budget too)."""
        cases = [(32768, size) for size in _HISTORY_SIZES[:5]] + [(8192, size) for size in _HISTORY_SIZES[:4]]
        for n_ctx, (turns, chars) in cases:
            for has_retrieval in (True, False):
                with self.subTest(n_ctx=n_ctx, turns=turns, chars=chars, retrieval=has_retrieval):
                    history = _history(turns, chars)
                    window, budget = _turn(n_ctx, history, has_retrieval=has_retrieval)
                    self.assertEqual(window.reason, "fits")
                    self.assertEqual(window.messages, history)
                    s10 = retrieval_char_budget(
                        n_ctx=n_ctx, history=history, skills_chars=len(_SKILLS), max_output_tokens=4096
                    )
                    self.assertEqual(budget, s10)

    def test_small_window_keeps_the_last_exchange(self) -> None:
        """4k with sources and 1500-char turns: the previous exchange survives, cut to fit."""
        window, budget = _turn(4096, _history(10, 1500))
        self.assertEqual([m["role"] for m in window.messages], ["user", "assistant", "user"])
        self.assertTrue(window.truncated)
        self.assertNotEqual(budget.reason, "floor")

    def test_dense_text_with_the_model_counter(self) -> None:
        """Text at 2 chars/token: with the model's own count the matrix still fits."""
        for n_ctx in _MATRIX:
            reserve = output_reserve_tokens(n_ctx, 4096)
            for turns, chars in _HISTORY_SIZES:
                for has_retrieval in (True, False):
                    with self.subTest(n_ctx=n_ctx, turns=turns, chars=chars, retrieval=has_retrieval):
                        window, budget = _turn(
                            n_ctx, _history(turns, chars), has_retrieval=has_retrieval, count_tokens=_dense
                        )
                        self.assertNotEqual(window.reason, "over_budget")
                        if has_retrieval:
                            self.assertNotEqual(budget.reason, "floor")
                        history_real = sum(_dense(m["content"]) + 8 for m in window.messages)
                        # Fixed costs and the block as the S10 budget assumes them.
                        overhead = (4800 + len(_SKILLS) + 3) // 4
                        block = (budget.tokens or 0) if has_retrieval and budget.reason != "floor" else 0
                        self.assertLessEqual(history_real + overhead + block + reserve + 128, n_ctx)

    def test_no_retrieval_turn_keeps_more_history(self) -> None:
        history = _history(10, 1500)
        with_sources, _ = _turn(8192, history, has_retrieval=True)
        chat_only, _ = _turn(8192, history, has_retrieval=False)
        self.assertGreater(len(chat_only.messages), len(with_sources.messages))


def _plain_prompt_tokens(
    history: list[dict], *, attached: str = "", route: str = "NONE", user_instructions: str = "", count=estimate_tokens
) -> int:
    """A chat turn without sources, with a full skills block.

    Attached text goes where sources would, and brings their longer instructions.
    It counts at 2 chars/token here (tables, code).
    """
    blocks = build_prompt_blocks(
        execution_route=route,
        explicit_remember_active=False,
        has_retrieval_sources=bool(attached),
        conversation_history=history,
        retrieval_context=attached,
        current_date="2026-11-24",
        engine_mode="internal",
        skill_guidance=_SKILLS,
        preference_context="The user prefers concise answers with metric units. " * 4,
        reply_shape_hint="Answer in two short paragraphs.",
        follow_up_active=True,
        chat_personality_enabled=True,
        scientific_medical_disclaimer=bool(attached),
        financial_disclaimer=bool(attached),
        legal_disclaimer=bool(attached),
        user_instructions=user_instructions,
    )
    messages = render_messages(blocks, "system_ok")
    total = sum(count(str(m.get("content") or "")) + 8 for m in messages)
    return total + _dense(attached) - count(attached)


def _chat(exchanges: int, reply_chars: int) -> list[dict]:
    """Short questions and longer replies, as chats usually go, ending in a question."""
    return _msgs(*([("user", 120), ("assistant", reply_chars)] * exchanges), ("user", 60))


class SmallWindowTests(unittest.TestCase):
    """A 2,048-token window used to forget the whole conversation on every turn."""

    def test_small_window_remembers_the_conversation(self) -> None:
        for n_ctx in (2048, 2560, 3072):
            for reply_chars in (300, 900, 1500, 2400):
                with self.subTest(n_ctx=n_ctx, reply_chars=reply_chars):
                    window, _ = _turn(n_ctx, _chat(3, reply_chars), has_retrieval=False)
                    self.assertGreaterEqual(len(window.messages), 3)
                    self.assertEqual(window.messages[0]["role"], "user")

    def test_short_exchange_survives_next_to_sources(self) -> None:
        window, _ = _turn(2048, _chat(3, 300))
        self.assertEqual([m["role"] for m in window.messages], ["user", "assistant", "user"])

    def test_small_windows_never_overflow(self) -> None:
        for n_ctx in (2048, 2560, 3072):
            for exchanges, reply_chars in ((1, 300), (3, 900), (5, 1500), (5, 14000)):
                with self.subTest(n_ctx=n_ctx, exchanges=exchanges, reply_chars=reply_chars):
                    history = _chat(exchanges, reply_chars)
                    window, _ = _turn(n_ctx, history, has_retrieval=False)
                    self.assertLessEqual(_plain_prompt_tokens(window.messages) + 512, n_ctx)
                    window, budget = _turn(n_ctx, history)
                    body = _format(_sources(), budget.chars)
                    prompt = _prompt_tokens(window.messages, body, skills=_SKILLS, service="scientific_evidence")
                    self.assertLessEqual(prompt + 256, n_ctx)

    def test_dense_attachment_comes_first(self) -> None:
        """Attached text at 2 chars/token takes its room before the minimum does."""
        for n_ctx, chars in ((2048, 400), (2560, 400), (2560, 1200), (3072, 800), (3072, 2000), (4096, 4000)):
            for route in ("NONE", "CAPABILITY", "RAG"):
                with self.subTest(n_ctx=n_ctx, chars=chars, route=route):
                    budget = history_token_budget(
                        n_ctx=n_ctx,
                        skills_chars=1200,
                        max_output_tokens=4096,
                        reserve_retrieval=False,
                        extra_context_chars=chars,
                    )
                    window = fit_history_to_token_budget(_chat(6, 300), budget)
                    prompt = _plain_prompt_tokens(window.messages, attached="x" * chars, route=route)
                    self.assertLessEqual(prompt + 256, n_ctx)

    def test_larger_windows_are_unchanged(self) -> None:
        for n_ctx, plain, with_sources in ((4096, 1444, 722), (8192, 4516, 2516), (32768, 27044, 25044)):
            with self.subTest(n_ctx=n_ctx):
                kw = {"n_ctx": n_ctx, "skills_chars": 1200, "max_output_tokens": 4096}
                self.assertEqual(history_token_budget(**kw, reserve_retrieval=False), plain)
                self.assertEqual(history_token_budget(**kw), with_sources)


def _block(body_chars: int) -> str:
    """The block for a made-up body of ``body_chars`` characters, as UV94 measured it ("" for none)."""
    if not body_chars:
        return ""
    body = ("Answer in plain English and keep it short. " * 200)[:body_chars]
    return render_instructions_text([InstructionLayer("user", body)])


_BODIES = (0, 1000, 2000, 4000)
# A made-up profile in another script, which characters / 4 undercounts (U3e, UV101).
_GREEK = "Απάντα στα ελληνικά, με σύντομες και καθαρές προτάσεις. Εξήγησε κάθε όρο με απλά λόγια. "


def _greek_block(body_chars: int) -> str:
    return render_instructions_text([InstructionLayer("user", (_GREEK * 100)[:body_chars])])


def _byte_fallback(text: str) -> int:
    """A tokenizer with no pieces for the script: ASCII at 4 characters a token, every other character two tokens
    (its UTF-8 bytes). Mistral 7B v0.3 counts Greek about this densely; the estimate counts it one a character."""
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    return math.ceil((len(text) - non_ascii) / 4) + 2 * non_ascii


class UserInstructionsBudgetTests(unittest.TestCase):
    """U3b (UD57): the block is a fixed cost; a turn that can't hold it goes without it."""

    def _history_tokens(self, n_ctx: int, body: int, *, sources: bool, skills: int) -> int | None:
        """History's budget with the block, or None when the turn can't hold it."""
        tokens = prompt_tokens(_block(body))
        if not instructions_fit(n_ctx=n_ctx, instructions_tokens=tokens, skills_chars=skills, has_sources=sources):
            return None
        return history_token_budget(
            n_ctx=n_ctx, skills_chars=skills, max_output_tokens=4096, reserve_retrieval=sources, instructions_tokens=tokens
        )

    def test_without_instructions_nothing_changes(self) -> None:
        for n_ctx in (None, 1024, 2048, 3072, 4096, 8192, 32768):
            for sources in (True, False):
                for extra in (0, 400, 3000):
                    with self.subTest(n_ctx=n_ctx, sources=sources, extra=extra):
                        kw = {"n_ctx": n_ctx, "skills_chars": 1200, "max_output_tokens": 4096, "extra_context_chars": extra}
                        self.assertEqual(
                            history_token_budget(**kw, reserve_retrieval=sources, instructions_tokens=0),
                            history_token_budget(**kw, reserve_retrieval=sources),
                        )
                        history = _history(4, 600)
                        self.assertEqual(
                            retrieval_char_budget(**kw, history=history, instructions_tokens=0),
                            retrieval_char_budget(**kw, history=history),
                        )
                        self.assertTrue(
                            instructions_fit(n_ctx=n_ctx, instructions_tokens=0, extra_context_chars=extra, has_sources=sources)
                        )

    def test_uv94_estimates(self) -> None:
        """UV94's table, which left out the skills reserve: the block's tokens and history's budget."""
        self.assertEqual(
            [math.ceil(prompt_chars(_block(n)) / 4) for n in (1000, 2000, 4000)], [343, 593, 1093]
        )
        # For English the estimate counts as characters / 4 did (U3e).
        self.assertEqual([prompt_tokens(_block(n)) for n in (1000, 2000, 4000)], [343, 593, 1093])
        expected = {(2048, False): (768, 768, 623, 123), (2048, True): (256, 135, None, None)}
        for (n_ctx, sources), row in expected.items():
            for body, tokens in zip(_BODIES, row):
                with self.subTest(n_ctx=n_ctx, sources=sources, body=body):
                    self.assertEqual(self._history_tokens(n_ctx, body, sources=sources, skills=0), tokens)
        for n_ctx in (3072, 4096):
            for sources in (True, False):
                floor = 256 if sources else 768
                for body in _BODIES:
                    with self.subTest(n_ctx=n_ctx, sources=sources, body=body):
                        self.assertGreaterEqual(self._history_tokens(n_ctx, body, sources=sources, skills=0), floor)

    def test_with_the_default_skills_reserve(self) -> None:
        """UV96: the budget keeps 1,200 characters for skills, so on 2,048 a profile fits far less often."""
        expected = {
            (2048, False): (768, 573, 323, None),
            (2048, True): (178, None, None, None),
            (3072, True): (338, 256, 256, 109),  # earlier messages give way first
        }
        for (n_ctx, sources), row in expected.items():
            for body, tokens in zip(_BODIES, row):
                with self.subTest(n_ctx=n_ctx, sources=sources, body=body):
                    self.assertEqual(self._history_tokens(n_ctx, body, sources=sources, skills=1200), tokens)
        for n_ctx, sources in ((3072, False), (4096, False), (4096, True)):
            floor = 256 if sources else 768
            for body in _BODIES:
                with self.subTest(n_ctx=n_ctx, sources=sources, body=body):
                    self.assertGreaterEqual(self._history_tokens(n_ctx, body, sources=sources, skills=1200), floor)

    def test_instructions_fit_at_its_edges(self) -> None:
        cases = (
            # n_ctx, sources, attached chars, skills chars, the most block tokens that fit
            (2048, True, 0, 0, 478),
            (2048, True, 0, 1200, 178),
            (2048, False, 0, 1200, 916),
            (2048, False, 400, 0, 86),  # attached text brings the sources' costs and counts double
            (3072, True, 0, 1200, 1202),
        )
        for n_ctx, sources, attached, skills, longest in cases:
            with self.subTest(n_ctx=n_ctx, sources=sources, attached=attached, skills=skills):
                kw = {"n_ctx": n_ctx, "extra_context_chars": attached, "skills_chars": skills, "has_sources": sources}
                self.assertTrue(instructions_fit(instructions_tokens=longest, **kw))
                self.assertFalse(instructions_fit(instructions_tokens=longest + 1, **kw))
        # The current question can't give way: a 60-character one (23 tokens with its template) costs the block 23.
        question = message_tokens({"content": "x" * 60})
        self.assertEqual(question, 23)
        kw = {"n_ctx": 2048, "skills_chars": 1200, "has_sources": True, "question_tokens": question}
        self.assertTrue(instructions_fit(instructions_tokens=155, **kw))
        self.assertFalse(instructions_fit(instructions_tokens=156, **kw))
        self.assertTrue(instructions_fit(n_ctx=None, instructions_tokens=100_000, has_sources=True))
        self.assertTrue(instructions_fit(n_ctx="x", instructions_tokens=100_000))  # type: ignore[arg-type]
        # A turn already over its minimums has nothing to leave out without a block.
        self.assertTrue(instructions_fit(n_ctx=1024, instructions_tokens=0, skills_chars=1200, has_sources=True))
        self.assertFalse(instructions_fit(n_ctx=1024, instructions_tokens=1, skills_chars=1200, has_sources=True))

    def test_the_line_for_a_turn_without_sources_is_counted(self) -> None:
        plain = render_instructions_text([InstructionLayer("user", "Keep it short.")])
        about_sources = render_instructions_text([InstructionLayer("user", "Always cite your sources.")])
        self.assertEqual(prompt_chars(""), 0)
        self.assertGreater(prompt_chars(plain), len(plain))
        self.assertGreater(prompt_chars(about_sources) - len(about_sources), prompt_chars(plain) - len(plain))
        # Counted in tokens too (U3e): at one token a character, exactly the characters above.
        for block in (plain, about_sources):
            self.assertEqual(prompt_tokens(block, len), prompt_chars(block))

    def test_a_profile_the_turn_holds_never_overflows(self) -> None:
        """The real prompt, block included, fits whenever ``instructions_fit`` says so (the skills block full)."""
        held = left_out = 0
        question = message_tokens(_chat(1, 300)[-1])  # every chat here ends in the same question
        for n_ctx in (2048, 2560, 3072, 4096, 8192):
            for body in (300, 1000, 2000, 4000):
                block = _block(body)
                tokens = prompt_tokens(block)
                for sources in (True, False):
                    if not instructions_fit(
                        n_ctx=n_ctx, instructions_tokens=tokens, skills_chars=len(_SKILLS), has_sources=sources,
                        question_tokens=question,
                    ):
                        left_out += 1
                        continue
                    held += 1
                    for exchanges, reply_chars in ((1, 300), (3, 900), (5, 1500), (5, 14000)):
                        with self.subTest(n_ctx=n_ctx, body=body, sources=sources, exchanges=exchanges, reply=reply_chars):
                            history = _chat(exchanges, reply_chars)
                            window, budget = _turn(n_ctx, history, has_retrieval=sources, instructions_tokens=tokens)
                            self.assertNotEqual(window.reason, "over_budget")
                            if sources:
                                body_text = _format(_sources(), budget.chars)
                                prompt = _prompt_tokens(
                                    window.messages, body_text, skills=_SKILLS, service="scientific_evidence",
                                    user_instructions=block,
                                )
                                self.assertLessEqual(prompt + 256, n_ctx)
                            else:
                                prompt = _plain_prompt_tokens(window.messages, user_instructions=block)
                                self.assertLessEqual(prompt + 512, n_ctx)
        self.assertGreater(held, 20)
        self.assertGreater(left_out, 3)

    def test_the_block_is_counted_in_tokens_never_characters_over_four(self) -> None:
        """U3e (UV101): characters / 4 undercounts other scripts; the estimate counts them one a character, and the
        model's tokenizer counts them as it will."""
        for body in (300, 1000, 2000, 4000):
            block = _greek_block(body)
            framed_chars = prompt_chars(block)
            with self.subTest(body=body):
                self.assertGreater(prompt_tokens(block), math.ceil(framed_chars / 4) * 2)
                self.assertGreater(prompt_tokens(block, _byte_fallback), prompt_tokens(block))
                # One token a character counts exactly the framed characters: the longest layout, its lines included.
                self.assertEqual(prompt_tokens(block, len), framed_chars)
        self.assertEqual((prompt_tokens(""), prompt_tokens("", len)), (0, 0))

    def test_a_profile_the_turn_holds_never_overflows_by_the_models_count(self) -> None:
        """The real prompt, counted by a tokenizer denser than the estimate, fits whenever ``instructions_fit`` holds
        the block by that tokenizer's count (UV101; Mistral 7B overflowed on 4,096 with characters / 4)."""
        held = left_out = 0
        question = message_tokens(_chat(1, 300)[-1], _byte_fallback)
        for n_ctx in (2048, 2560, 3072, 4096, 8192):
            for body in (300, 1000, 2000, 4000):
                block = _greek_block(body)
                tokens = prompt_tokens(block, _byte_fallback)
                for sources in (True, False):
                    if not instructions_fit(
                        n_ctx=n_ctx, instructions_tokens=tokens, skills_chars=len(_SKILLS), has_sources=sources,
                        question_tokens=question,
                    ):
                        left_out += 1
                        continue
                    held += 1
                    for exchanges, reply_chars in ((1, 300), (3, 900), (5, 1500)):
                        with self.subTest(n_ctx=n_ctx, body=body, sources=sources, exchanges=exchanges):
                            history = _chat(exchanges, reply_chars)
                            window, budget = _turn(
                                n_ctx, history, has_retrieval=sources, count_tokens=_byte_fallback,
                                instructions_tokens=tokens,
                            )
                            self.assertNotEqual(window.reason, "over_budget")
                            if sources:
                                body_text = _format(_sources(), budget.chars)
                                prompt = _prompt_tokens(
                                    window.messages, body_text, skills=_SKILLS, service="scientific_evidence",
                                    user_instructions=block, count=_byte_fallback,
                                )
                                self.assertLessEqual(prompt + 256, n_ctx)
                            else:
                                prompt = _plain_prompt_tokens(
                                    window.messages, user_instructions=block, count=_byte_fallback
                                )
                                self.assertLessEqual(prompt + 512, n_ctx)
        self.assertGreater(held, 10)
        self.assertGreater(left_out, 10)


class WorkerHistoryWiringTests(unittest.TestCase):
    def _fake(self, **kw):
        from workers.llm_worker import LLMWorker

        fake = SimpleNamespace(
            engine_mode="internal",
            _native_engine=SimpleNamespace(loaded_n_ctx=lambda: 4096),
            context_window=32000,
            prompt="How do heat pumps compare with gas boilers on running cost?",
            MAX_TOTAL_RETRIEVAL_CHARS=DEFAULT_RETRIEVAL_CHARS,
            _max_tokens_completion=lambda native: 4096,
        )
        for k, v in kw.items():
            setattr(fake, k, v)
        fake._active_context_window = lambda: LLMWorker._active_context_window(fake)
        return fake, LLMWorker

    def _skills(self, enabled: bool = True):
        """Skills auto-detection on (the full reserve, U3e) unless ``enabled`` is False."""
        return patch(
            "workers.llm_worker.get_skill_settings",
            return_value=SimpleNamespace(total_prompt_char_budget=len(_SKILLS), enabled=enabled),
        )

    def test_loaded_4k_window_trims_and_logs(self) -> None:
        fake, worker = self._fake()
        history = _history(10, 1500)
        with self._skills(), self.assertLogs("Qube.LLM", level="INFO") as logs:
            window = worker._fit_history_for_turn(fake, history, has_retrieval=True)
        self.assertEqual(window.reason, "trimmed")
        self.assertEqual(window.budget_tokens, 722)
        self.assertIn("token-fitted", "\n".join(logs.output))
        budget = worker._retrieval_budget_for_turn(fake, window.messages)
        self.assertEqual(budget.reason, "n_ctx")

    def test_loaded_2k_window_keeps_the_last_exchange(self) -> None:
        fake, LLMWorker = self._fake(_native_engine=SimpleNamespace(loaded_n_ctx=lambda: 2048))
        with self._skills():
            window = LLMWorker._fit_history_for_turn(fake, _chat(3, 900), has_retrieval=False)
        self.assertGreaterEqual(len(window.messages), 3)
        self.assertEqual(window.messages[-1]["content"], "x" * 60)

    def test_external_32k_setting_leaves_history_alone(self) -> None:
        fake, worker = self._fake(engine_mode="external")
        history = _history(10, 1500)
        with self._skills():
            window = worker._fit_history_for_turn(fake, history, has_retrieval=True)
        self.assertEqual(window.reason, "fits")
        self.assertEqual(window.messages, history)

    def test_native_counter_uses_the_loaded_tokenizer(self) -> None:
        from workers.llm_worker import _turn_token_counter
        from workers.native_llama_engine import NativeLlamaEngine

        engine = NativeLlamaEngine.__new__(NativeLlamaEngine)
        engine._llama_lock = threading.Lock()  # set by __init__, which __new__ skips (U4f)
        engine._llama = None
        self.assertIsNone(engine.count_tokens("hello"))
        engine._llama = SimpleNamespace(tokenize=lambda b, add_bos=False, special=True: list(b))  # 1 token/byte
        self.assertEqual(engine.count_tokens("hello"), 5)

        fake, _ = self._fake(_native_engine=engine)
        count = _turn_token_counter(fake)
        self.assertIsNotNone(count)
        self.assertEqual(count("abcdefgh"), 8)  # the model's count, not the estimate (2)

    def test_counter_falls_back_to_the_estimate(self) -> None:
        from core.inference.token_count import TokenEstimate
        from workers.llm_worker import _turn_token_counter

        fake, _ = self._fake(engine_mode="external")
        self.assertEqual(_turn_token_counter(fake), TokenEstimate())  # by kind of character (CD55)
        fake, _ = self._fake(_native_engine=SimpleNamespace(count_tokens=lambda text: None))
        self.assertIsNone(_turn_token_counter(fake))  # model not loaded
        fake, _ = self._fake(_native_engine=SimpleNamespace(loaded_n_ctx=lambda: 4096))
        self.assertIsNone(_turn_token_counter(fake))  # engine without count_tokens

        calls = {"n": 0}

        def flaky(text: str):
            calls["n"] += 1
            if calls["n"] > 1:
                raise RuntimeError("tokenizer broke")
            return 1

        fake, _ = self._fake(_native_engine=SimpleNamespace(count_tokens=flaky))
        count = _turn_token_counter(fake)
        self.assertEqual(count("abcdefgh"), 2)  # this text falls back to the estimate

    def test_worker_fits_with_the_turn_counter(self) -> None:
        fake, worker = self._fake()
        history = _history(10, 1500)
        with self._skills():
            by_estimate = worker._fit_history_for_turn(fake, history, has_retrieval=False)
            by_model = worker._fit_history_for_turn(fake, history, has_retrieval=False, count_tokens=_dense)
            budget = worker._retrieval_budget_for_turn(fake, by_model.messages, count_tokens=_dense)
        self.assertLess(len(by_model.messages), len(by_estimate.messages))
        s10 = worker._retrieval_budget_for_turn(fake, by_model.messages)
        self.assertLessEqual(budget.chars, s10.chars)  # dense history leaves less room

    def test_routing_debug_snapshot_carries_the_window(self) -> None:
        from mcp.routing_debug import build_retrieval_outcome_snapshot

        trace = {"kept": 3, "dropped": 8, "tokens": 700, "budget_tokens": 722, "reason": "trimmed"}
        snap = build_retrieval_outcome_snapshot(
            decision={"history_window": trace},
            execution_route_pre_downgrade="WEB",
            execution_route_final="WEB",
            memory_hits=0,
            rag_hits=0,
            web_hits=3,
        )
        self.assertEqual(snap["history_window"], trace)
        empty = build_retrieval_outcome_snapshot(
            decision={},
            execution_route_pre_downgrade="NONE",
            execution_route_final="NONE",
            memory_hits=0,
            rag_hits=0,
            web_hits=0,
        )
        self.assertEqual(empty["history_window"], {})

    # U3b (UD57): the turn's instructions in the worker's budget.

    def _instructions(self, body_chars: int) -> TurnInstructions:
        block = _block(body_chars)
        return TurnInstructions(block=block, block_chars=len(block), hash8="0badf00d")

    def test_the_budget_counts_the_turns_instructions(self) -> None:
        from workers.llm_worker import _turn_budget_inputs

        snapshot = self._instructions(1000)
        tokens = prompt_tokens(snapshot.block)
        fake, worker = self._fake(_turn_instructions=snapshot)
        with self._skills():
            self.assertEqual(_turn_budget_inputs(fake), (1200, 4096, tokens))
            window = worker._fit_history_for_turn(fake, _history(10, 1500), has_retrieval=True)
            budget = worker._retrieval_budget_for_turn(fake, window.messages)
        kw = {"n_ctx": 4096, "skills_chars": 1200, "max_output_tokens": 4096, "instructions_tokens": tokens}
        self.assertEqual(window.budget_tokens, history_token_budget(**kw))
        self.assertLess(window.budget_tokens, 722)
        self.assertEqual(budget, retrieval_char_budget(**kw, history=window.messages))

    def test_without_a_block_the_budget_counts_nothing(self) -> None:
        from workers.llm_worker import _turn_budget_inputs

        for snapshot in (None, TurnInstructions(skipped_reason="none_active"), self._instructions(1000).left_out("window")):
            with self.subTest(snapshot=snapshot):
                fake, worker = self._fake() if snapshot is None else self._fake(_turn_instructions=snapshot)
                with self._skills():
                    self.assertEqual(_turn_budget_inputs(fake), (1200, 4096, 0))
                    window = worker._fit_history_for_turn(fake, _history(10, 1500), has_retrieval=True)
                self.assertEqual(window.budget_tokens, 722)

    def test_a_window_too_small_leaves_the_instructions_out(self) -> None:
        snapshot = self._instructions(2000)
        fake, worker = self._fake(_native_engine=SimpleNamespace(loaded_n_ctx=lambda: 2048), _turn_instructions=snapshot)
        with self._skills(), self.assertLogs("Qube.LLM", level="INFO") as logs:
            worker._fit_turn_instructions_to_window(fake, _chat(1, 300), has_sources=True)
        left = fake._turn_instructions
        self.assertEqual(left, snapshot.left_out("window"))
        self.assertFalse(left.active)
        self.assertEqual((left.block, left.governs, left.skipped_reason), ("", frozenset(), "window"))
        # What was left out stays known, for telemetry (U3c).
        self.assertEqual((left.block_chars, left.hash8), (snapshot.block_chars, snapshot.hash8))
        self.assertIn("left out", "\n".join(logs.output))

    def test_a_window_that_holds_them_keeps_them(self) -> None:
        for n_ctx, body, sources in ((2048, 2000, False), (3072, 4000, True), (32768, 4000, True)):
            with self.subTest(n_ctx=n_ctx, body=body, sources=sources):
                snapshot = self._instructions(body)
                fake, worker = self._fake(
                    _native_engine=SimpleNamespace(loaded_n_ctx=lambda n=n_ctx: n), _turn_instructions=snapshot
                )
                with self._skills():
                    worker._fit_turn_instructions_to_window(fake, _chat(1, 300), has_sources=sources)
                self.assertIs(fake._turn_instructions, snapshot)
        # No snapshot (a fake turn, or none taken yet): nothing to do.
        fake, worker = self._fake()
        with self._skills():
            worker._fit_turn_instructions_to_window(fake, _chat(1, 300), has_sources=True)
        self.assertFalse(hasattr(fake, "_turn_instructions"))

    def test_the_question_counts_when_the_window_is_tight(self) -> None:
        # 2,048 with sources: 178 tokens after the minimums. A block of 600 characters (prompt_chars) takes 150, leaving 28.
        snapshot = TurnInstructions(block="b" * 544, block_chars=544, hash8="0badf00d")
        self.assertEqual(prompt_chars(snapshot.block), 600)
        engine = SimpleNamespace(loaded_n_ctx=lambda: 2048)
        for question_chars, kept in ((60, True), (200, False)):
            with self.subTest(question_chars=question_chars):
                fake, worker = self._fake(_native_engine=engine, _turn_instructions=snapshot, prompt="q" * question_chars)
                with self._skills():
                    worker._fit_turn_instructions_to_window(fake, [], has_sources=True)  # the question from self.prompt
                self.assertEqual(fake._turn_instructions.active, kept)
        # The last message is the question when it is the user's, counted by the turn's counter.
        fake, worker = self._fake(_native_engine=engine, _turn_instructions=snapshot, prompt="")
        with self._skills():
            worker._fit_turn_instructions_to_window(fake, _msgs(("user", 60)), has_sources=True, count_tokens=_dense)
        self.assertFalse(fake._turn_instructions.active)  # 30 + 8 tokens by that counter, 23 by the estimate; 28 are left

    def test_the_skills_reserve_only_when_a_skill_can_come(self) -> None:
        """U3e (UV96): the budget keeps room for skills only on a turn where one can come."""
        from workers.llm_worker import _turn_budget_inputs, _turn_skills_reserve_chars

        science = SimpleNamespace(knowledge_service="scientific_evidence", sources=("s1",))
        cases = (
            # auto-detection on, the turn's attributes, the reserve, history's budget on 4,096 with sources
            (True, {}, 1200, 722),
            (False, {}, 0, 872),
            # Auto-detection off: what the skills the turn forces can take in the requested approach block (U18b),
            # each at its cap: 578 characters (145 tokens) and 629 (158), which history and the sources share.
            (False, {"_turn_enforced_skills": ("task_decomposition",)}, 578, 800),  # attached with @
            (False, {"_turn_evidence_bundle": science}, 629, 793),  # scientific_research comes
            (False, {"_turn_enforced_skills": ("step_by_step",)}, 0, 872),  # no such skill: none comes
            # Three of the longest skills could take 1,459 characters: the skills budget caps the reserve.
            (False, {"_turn_enforced_skills": ("meeting_processor", "decision_analysis", "problem_solving")}, 1200, 722),
            (False, {"_turn_evidence_bundle": SimpleNamespace(knowledge_service="scientific_evidence", sources=())}, 0, 872),
            (False, {"_turn_evidence_bundle": SimpleNamespace(knowledge_service="general_web", sources=("s1",))}, 0, 872),
            (False, {"_turn_enforced_skills": (), "_turn_evidence_bundle": None}, 0, 872),
        )
        for enabled, attributes, reserve, history_budget in cases:
            with self.subTest(enabled=enabled, attributes=attributes):
                fake, worker = self._fake(**attributes)
                with self._skills(enabled):
                    self.assertEqual(_turn_skills_reserve_chars(fake), reserve)
                    self.assertEqual(_turn_budget_inputs(fake), (reserve, 4096, 0))
                    window = worker._fit_history_for_turn(fake, _history(10, 1500), has_retrieval=True)
                    retrieval = worker._retrieval_budget_for_turn(fake, [])
                self.assertEqual(window.budget_tokens, history_budget)
                self.assertEqual(
                    retrieval,
                    retrieval_char_budget(n_ctx=4096, query=fake.prompt, skills_chars=reserve, max_output_tokens=4096),
                )
        # The reserve is the user's skills budget, whatever its size.
        fake, _worker = self._fake()
        with patch(
            "workers.llm_worker.get_skill_settings",
            return_value=SimpleNamespace(total_prompt_char_budget=3000, enabled=True),
        ):
            self.assertEqual(_turn_skills_reserve_chars(fake), 3000)
        # Settings that can't be read keep the default reserve.
        with patch("workers.llm_worker.get_skill_settings", side_effect=RuntimeError("store")):
            self.assertEqual(_turn_skills_reserve_chars(fake), 1200)

    def test_activation_gets_the_skills_the_reserve_counts(self) -> None:
        from workers.llm_worker import _turn_forced_skill_ids

        science = SimpleNamespace(knowledge_service="scientific_evidence", sources=("s1",))
        fake, _worker = self._fake(_turn_enforced_skills=("step_by_step",), _turn_evidence_bundle=science)
        self.assertEqual(_turn_forced_skill_ids(fake), ("step_by_step", "scientific_research"))
        fake, _worker = self._fake(_turn_enforced_skills=("scientific_research", "step_by_step"), _turn_evidence_bundle=science)
        self.assertEqual(_turn_forced_skill_ids(fake), ("scientific_research", "step_by_step"))
        self.assertEqual(_turn_forced_skill_ids(self._fake()[0]), ())

    def test_the_budget_counts_the_block_with_the_turns_counter(self) -> None:
        """U3e (UV101): the model's tokenizer when the turn has one, else the estimate; once a turn."""
        from workers.llm_worker import LLMWorker, _turn_budget_inputs

        block = _greek_block(2000)
        snapshot = TurnInstructions(block=block, block_chars=len(block), hash8="0badf00d")
        seen: list[str] = []

        def counter(text: str) -> int:
            seen.append(text)
            return _byte_fallback(text)

        def counted_blocks() -> int:
            return sum(1 for text in seen if _GREEK[:24] in text)

        # 8,192 tokens hold the block by either count, so it stays in for the whole turn.
        fake, worker = self._fake(_native_engine=SimpleNamespace(loaded_n_ctx=lambda: 8192), _turn_instructions=snapshot)
        with self._skills():
            self.assertEqual(_turn_budget_inputs(fake)[2], prompt_tokens(block))
            self.assertEqual(_turn_budget_inputs(fake, counter)[2], prompt_tokens(block, _byte_fallback))
            self.assertEqual(counted_blocks(), 2)  # both layouts
            window = worker._fit_history_for_turn(fake, _history(2, 200), has_retrieval=True, count_tokens=counter)
            worker._retrieval_budget_for_turn(fake, window.messages, count_tokens=counter)
            worker._fit_turn_instructions_to_window(fake, window.messages, has_sources=True, count_tokens=counter)
            self.assertIs(fake._turn_instructions, snapshot)
            self.assertEqual(counted_blocks(), 2)  # counted once a turn
            # The estimate after the model's count, and back: each counted as asked.
            self.assertEqual(_turn_budget_inputs(fake)[2], prompt_tokens(block))
            self.assertEqual(_turn_budget_inputs(fake, counter)[2], prompt_tokens(block, _byte_fallback))
        kw = {"n_ctx": 8192, "skills_chars": 1200, "max_output_tokens": 4096}
        self.assertEqual(
            window.budget_tokens,
            history_token_budget(**kw, instructions_tokens=prompt_tokens(block, _byte_fallback)),
        )
        # A new turn counts again: the model may have changed.
        LLMWorker._reset_turn_trace_capture_state(fake)
        self.assertIsNone(fake._turn_instructions_tokens_memo)

    def test_a_profile_characters_over_four_undercount_is_left_out(self) -> None:
        """UV101: a made-up Greek profile of 2,000 characters on 4,096 tokens, no earlier messages. Characters / 4
        say 593 tokens; the estimate 1,804, which fits; a tokenizer with no pieces for the script 3,419, which
        doesn't. The engine would have refused that prompt (Mistral 7B: "Requested tokens exceed context window")."""
        block = _greek_block(2000)
        self.assertEqual((math.ceil(prompt_chars(block) / 4), prompt_tokens(block), prompt_tokens(block, _byte_fallback)),
                         (593, 1804, 3419))
        for counter, kept in ((None, True), (_byte_fallback, False)):
            with self.subTest(counter=counter):
                snapshot = TurnInstructions(block=block, block_chars=len(block), hash8="0badf00d")
                fake, worker = self._fake(_turn_instructions=snapshot, prompt="")
                with self._skills(enabled=False):
                    worker._fit_turn_instructions_to_window(fake, _msgs(("user", 60)), has_sources=False, count_tokens=counter)
                self.assertEqual(fake._turn_instructions.active, kept)


if __name__ == "__main__":
    unittest.main()
