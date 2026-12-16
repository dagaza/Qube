from __future__ import annotations

import unittest

from core.stream_repetition_guard import StreamRepetitionGuard, create_stream_repetition_guard
from core.generation_risk_profile import resolve_generation_risk_profile


class StreamRepetitionGuardTests(unittest.TestCase):
    def test_trips_on_spaced_unicode_punctuation_tail(self) -> None:
        guard = StreamRepetitionGuard()
        self.assertFalse(
            guard.observe(
                "Got it—he wasn’t talking about Microsoft Cloud Platform. "
            )
        )
        self.assertTrue(
            guard.observe(
                "In that context MCP is just another way of saying the … … "
                "……‑…‑…‑…‑……… … … ‑ …‑… … …………"
            )
        )
        self.assertEqual(
            guard.trip_reason,
            "spaced punctuation degeneration in stream tail",
        )

    def test_does_not_trip_on_normal_short_punctuation(self) -> None:
        guard = StreamRepetitionGuard()
        self.assertFalse(guard.observe("Wait... are you sure? Yes—probably."))

    def test_list_loop_guard_trips_on_empty_numbered_lines(self) -> None:
        guard = StreamRepetitionGuard(enable_list_loop_guard=True, min_repeats=20)
        payload = "Groups include:\n1.\n2.\n3.\n4.\n5."
        self.assertTrue(guard.observe(payload))
        self.assertEqual(
            guard.trip_reason,
            "numbered list loop degeneration in stream tail",
        )

    def test_create_from_risk_profile_disables_list_guard_for_enumeration(self) -> None:
        profile = resolve_generation_risk_profile(
            user_query="List major sites",
            chat_format_mode="structured",
            require_list_format=True,
            prior_turn_unreliable=True,
            history_turn_count=8,
        )
        guard = create_stream_repetition_guard(profile)
        self.assertFalse(guard.observe("1.\n2.\n3.\n4.\n"))


def _numbered(items: list[str], *, gap: str = "\n") -> str:
    return "Here it is:\n\n" + "".join(f"{i}. {item}{gap}" for i, item in enumerate(items, 1))


_LONG_ITEMS = [
    "Make sure that the frame is sturdy and that the canopy is made of a fabric that keeps water out.",
    "Check that the handle is comfortable to hold and that the button opens it with one hand only.",
    "Compare the price with the guarantee, because a cheap one that breaks in a storm costs more.",
]

_ORDINARY_LISTS = {
    "different steps": _numbered([f"Put part {w} in place and let it dry." for w in "ABCDEFGHIJ"]) + "\nDone!",
    "one word each": _numbered(["River", "Stone", "Lamp", "Garden", "Window", "Basket", "Ladder", "Candle"]),
    "answer key": _numbered(list("BDACBADCCA")),
    "true or false": _numbered(["True", "True", "True", "True", "False", "True", "False", "True", "False"]),
    "small numbers": _numbered(["12", "7", "45", "9", "30", "8"]),
    "emoji": _numbered(["\U0001f34e", "\U0001f34c", "\U0001f347", "\U0001f352", "\U0001f34b"]),
    "training plan": _numbered(["Run 5 km at an easy pace", "Rest"] * 5),
    "two lists": _numbered(["Cut", "Fold", "Glue", "Dry"]) + "\nThen:\n\n" + _numbered(["Paint", "Sand", "Hang", "Clean"]),
    "blank lines between": _numbered([f"Put part {w} in place." for w in "ABCDEF"], gap="\n\n"),
}

_LIST_LOOPS = {
    "no text": _numbered([""] * 12),
    "dashes only": _numbered(["-"] * 12),
    "one item": _numbered(["Check the weather first."] * 12),
    "one item, blank lines": _numbered(["Check the weather first."] * 12, gap="\n\n"),
    "two items in turn": _numbered(["Check the size.", "Check the frame."] * 12),
    "two short items in turn": _numbered(["Size", "Frame"] * 12),
    "three long items in turn": _numbered(_LONG_ITEMS * 6),
    "stuck number": "Tips:\n" + "1. Check the weather first.\n" * 12,
}


class NumberedListGuardTests(unittest.TestCase):
    """The list check used to stop every list at its fourth number."""

    def _first_trip(self, guard: StreamRepetitionGuard, text: str, step: int) -> str | None:
        for i in range(0, len(text), step):
            if guard.observe(text[i : i + step]):
                return guard.trip_reason
        return None

    def test_ordinary_lists_are_not_cut(self) -> None:
        for name, text in _ORDINARY_LISTS.items():
            for step in (1, 4, len(text)):
                with self.subTest(name=name, step=step):
                    guard = StreamRepetitionGuard(enable_list_loop_guard=True)
                    self.assertIsNone(self._first_trip(guard, text, step))

    def test_list_loops_are_stopped(self) -> None:
        for name, text in _LIST_LOOPS.items():
            for step in (1, 4, len(text)):
                with self.subTest(name=name, step=step):
                    guard = StreamRepetitionGuard(enable_list_loop_guard=True, min_repeats=1000)
                    self.assertEqual(
                        self._first_trip(guard, text, step),
                        "numbered list loop degeneration in stream tail",
                    )

    def test_how_to_question_in_a_longer_chat_gets_its_whole_list(self) -> None:
        """The turn that showed the fault: Qube asks for a structured reply and turns the list check on."""
        profile = resolve_generation_risk_profile(
            user_query="How do I choose a good umbrella?",
            chat_format_mode="structured",
            require_list_format=False,
            prior_turn_unreliable=True,
            history_turn_count=8,
        )
        self.assertTrue(profile.enable_list_loop_guard)
        guard = create_stream_repetition_guard(profile)
        self.assertIsNone(self._first_trip(guard, _ORDINARY_LISTS["different steps"], 4))


if __name__ == "__main__":
    unittest.main()
