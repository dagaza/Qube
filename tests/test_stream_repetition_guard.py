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



_PARAGRAPH = (
    "A lighthouse keeper's day starts before dawn, when the lamp has to be cleaned and the clockwork that turns the lens "
    "has to be wound again. The keeper checks the oil, trims the wick, notes the weather in the log and looks out for "
    "ships that might need help, because a lamp that fails on a stormy night can cost lives along the whole coast."
)
_BLOCK = (
    "Before a long drive, check the tyre pressure and the tread on every wheel.\n"
    "Top up the oil, the coolant and the screen wash if any of them is low.\n"
    "Make sure that the lights, the indicators and the horn all work.\n"
)
_CHORUS = (
    "Oh, carry me home on the long and winding road that leads me back to you again,\n"
    "Carry me home with a lighter load and a song that never seems to find its end,\n"
    "Sing it out where the rivers flow and the willows bow down low beside the bend,\n"
    "Carry me home, for I'm ready to go, and the morning's calling like an old friend.\n"
)
_VERSES = (
    "Morning light across the harbour wall,\nGulls are calling out above it all,\nI pack the bread, I lace my boots,\n",
    "Past the mill and past the stony lane,\nThrough the barley and the summer rain,\nEvery bend a story told,\n",
    "When the evening settles on the hill,\nAnd the lanterns flicker, low and still,\nI count the miles I carried home,\n",
)


def _code(tests: int) -> str:
    lines = ["import unittest", "", "", "class TestCart(unittest.TestCase):"]
    for i in range(tests):
        lines += [
            f"    def test_case_{i}(self) -> None:",
            '        cart = Cart(currency="EUR", rounding="half_up", tax_rate=0.2)',
            f'        cart.add("item-{i}", quantity={i + 1}, unit_price=9.99)',
            '        self.assertEqual(cart.validate(), [], msg="the cart should be valid after adding items")',
            "",
        ]
    return "\n".join(lines) + "\n"


# Texts that repeat lines on purpose. None of them may be cut.
_REPEATS_ON_PURPOSE = {
    "a song whose last choruses come back to back": (
        "".join(f"[Verse]\n{verse}\n[Chorus]\n{_CHORUS}\n" for verse in _VERSES) + f"[Chorus]\n{_CHORUS}\n[Outro]\n{_CHORUS}"
    ),
    "ten form emails": "".join(
        f"Dear customer {i},\n\nThank you for your order number {1000 + i}. It left our warehouse today.\n\n"
        "If you have any questions about your order, please reply to this email or call our customer service team, "
        "who are available from Monday to Friday between 9 am and 5 pm.\n\nKind regards,\nThe Garden Shop team\n\n---\n"
        for i in range(10)
    ),
    "fifteen plants with the same care line": "".join(
        f"### Plant {i}\nA hardy perennial that grows to about {20 + 5 * i} cm and flowers in early summer.\n"
        "Care: water regularly in the first season, then only in long dry spells; cut back the old stems in late autumn.\n\n"
        for i in range(15)
    ),
    "tests with the same set-up and check": _code(25),
    "a long code block printed twice": f"Here is the code:\n{_code(25)}And the complete file again:\n{_code(25)}",
}
# Loops that the tail of the other checks is too short to see.
_PARAGRAPH_LOOPS = {
    "a paragraph over and over": "Here is how it works.\n\n" + f"{_PARAGRAPH}\n\n" * 30,
    "a block of lines over and over": "Checklist:\n" + _BLOCK * 30,
    "a paragraph that comes back between other lines": "Checklist:\n" + "".join(
        f"{line}\nRemember: {_PARAGRAPH}\n" for _ in range(10) for line in _BLOCK.splitlines()
    ),
}
_NOTHING_NEW = "repeated lines with nothing new in stream"


class RepeatedLinesGuardTests(unittest.TestCase):
    """UV88: a paragraph that the model repeats is longer than the tail the other checks read."""

    def _first_trip(self, guard: StreamRepetitionGuard, text: str, step: int) -> tuple[int, str] | None:
        for i in range(0, len(text), step):
            if guard.observe(text[i : i + step]):
                return min(i + step, len(text)), str(guard.trip_reason)
        return None

    def test_paragraph_loops_are_stopped(self) -> None:
        for name, text in _PARAGRAPH_LOOPS.items():
            for step in (1, 4, 37, len(text)):
                for guard in (StreamRepetitionGuard(), create_stream_repetition_guard()):
                    with self.subTest(name=name, step=step):
                        trip = self._first_trip(guard, text, step)
                        self.assertIsNotNone(trip)
                        self.assertEqual(trip[1], _NOTHING_NEW)

    def test_a_paragraph_loop_stops_soon_after_its_third_copy(self) -> None:
        """Two copies are news; then 1,200 characters of copies stop it."""
        copy = f"{_PARAGRAPH}\n\n"
        at, _reason = self._first_trip(StreamRepetitionGuard(), copy * 30, 4)
        self.assertGreater(at, 3 * len(copy))
        self.assertLessEqual(at, (2 + 4) * len(copy))

    def test_texts_that_repeat_on_purpose_are_not_cut(self) -> None:
        for name, text in _REPEATS_ON_PURPOSE.items():
            for step in (1, 4, len(text)):
                with self.subTest(name=name, step=step):
                    self.assertIsNone(self._first_trip(StreamRepetitionGuard(), text, step))

    def test_something_new_starts_the_count_again(self) -> None:
        stale = f"{_PARAGRAPH}\n" * 2 + f"{_PARAGRAPH}\n" * 3  # 2 news, then about 1,000 characters of copies
        text = stale + "A new line that the model has not written before.\n" + f"{_PARAGRAPH}\n" * 3
        self.assertIsNone(self._first_trip(StreamRepetitionGuard(), text, 4))
        self.assertEqual(self._first_trip(StreamRepetitionGuard(), text + f"{_PARAGRAPH}\n" * 2, 4)[1], _NOTHING_NEW)

    def test_spaces_and_case_do_not_hide_a_repeat(self) -> None:
        """Six spellings of one paragraph, twice each. Each differs from the others in case and in spaces, so only
        comparing them without case and spaces finds the same line twelve times."""
        cases = (str, str.upper, str.lower, str.swapcase, str.title, lambda t: t.title().swapcase())
        spaces = (" ", "  ", "\t", "   ", " \t", "\t\t")
        variants = [f"{gap}{case(_PARAGRAPH).replace(' ', gap)}{gap}" for case, gap in zip(cases, spaces)]
        self.assertEqual((len({v.casefold() for v in variants}), len({" ".join(v.split()) for v in variants})), (6, 6))
        text = "".join(f"{v}\n" for v in variants * 2)
        self.assertEqual(self._first_trip(StreamRepetitionGuard(), text, 4)[1], _NOTHING_NEW)

    def test_short_lines_and_the_unfinished_line_do_not_count(self) -> None:
        short = "".join(f"Step {i % 3}: rest.\n" for i in range(400))  # under 20 characters each
        self.assertIsNone(self._first_trip(StreamRepetitionGuard(min_repeats=1000), short, 4))
        unfinished = f"{_PARAGRAPH}\n" * 5 + _PARAGRAPH * 20  # the last line never ends
        self.assertIsNone(self._first_trip(StreamRepetitionGuard(min_repeats=1000), unfinished, 4))

    def test_a_stream_without_line_breaks_keeps_a_bounded_line(self) -> None:
        guard = StreamRepetitionGuard(min_repeats=1000)
        for _ in range(2000):
            guard.observe("words without any line break at all ")
        self.assertLessEqual(len(guard._line_partial), 4000)
        self.assertFalse(guard.tripped)


if __name__ == "__main__":
    unittest.main()
