"""S65: well-formed markdown is not read as degeneration; loops still are.

R1 table separator rows and rule lines are not punctuation runs (within bounds).
R2 empty table cells are not a repeated word (rows of up to 32 bars).
R3 live only: a bold list item still being written is not a malformed list.
R4 a repeated line is a loop only when what lies between its repeats repeats too.
R5 a reply the model ended itself is kept in history, and is not a health anomaly,
   when only its ending looks unfinished.
R1 also covers gpt-oss's punctuation-tail strip on the visible reply, which cut a
   training plan at its table's separator row after the model had written it all.
R6 the output validator counts repeated 4-word phrases only: a document that repeats
   its subject ("the water" in a water-cycle lesson) is not retried as a loop.
"""
from __future__ import annotations

import types
import unittest

import core.harmony_degeneration as harmony_degeneration
import core.output_degeneration as output_degeneration
import core.stream_repetition_guard as stream_repetition_guard
from core.conversation_health import (
    TurnAnomalyOutcome,
    initial_conversation_health,
    update_conversation_health,
)
from core.degeneration_markdown import (
    PUNCT_RUN,
    RULE_LINE_MAX_CHARS,
    TABLE_ROW_MAX_BARS,
    TABLE_SEPARATOR_MAX_CHARS,
    blank_markdown_structure,
    is_markdown_structure_line,
    mask_markdown_structure,
    punctuation_loop_score,
    repeated_line_loop,
    repetition_atoms,
)
from core.harmony_degeneration import harmony_tail_degenerate
from core.history_degeneration import (
    HISTORY_SUPPRESSION_PLACEHOLDER,
    degeneration_risk_for_health,
    history_suppression_reason,
    resolve_assistant_history_content,
    score_history_degeneration,
)
from core.output_degeneration import (
    OutputDegenerationStreamObserver,
    detect_output_degeneration,
    detect_stream_pathology,
)
from core.output_artifact_strip import strip_output_artifacts
from core.output_validation import analyze_degeneration, validate_output
from core.prompt_contract import PromptContract
from core.stream_repetition_guard import create_stream_repetition_guard

# --- synthetic samples (no real conversations) ---------------------------------

_WIDE_TABLE = (
    "**10-Week Beginner 10 km Training Plan**\n\n"
    "| Week | Run Days | Distance/Intensity (km) | Notes |\n"
    "|------|----------|-------------------------|-------|\n"
    "| 1 | 3 | 2-3 km easy | Walk breaks allowed |\n"
    "| 2 | 3 | 3 km easy | Add a 4 km long run |\n"
)
_ALIGNED_TABLE = _WIDE_TABLE.replace(
    "|------|----------|-------------------------|-------|",
    "|:-----|:--------:|------------------------:|:------|",
)
_DAY = (
    "**Day {d}**\n\n| Meal | Dish | Notes |\n|------|------|-------|\n"
    "| Breakfast | Overnight oats with berries | |\n| Lunch | Quinoa salad with feta | |\n"
    "| Snack | Carrot sticks and hummus | |\n| Dinner | Lentil curry with rice | Use coconut milk |\n\n---\n\n"
)
_MEAL_PLAN = "".join(_DAY.format(d=d) for d in range(1, 8)) + (
    "**Tips for the week**\n\n1. **Batch-cook grains** on Sunday.\n2. **Prep vegetables** ahead.\n"
)
_SECTIONS = "".join(
    f"## Section {i}\n\nA short paragraph about part {i} of the plan, with a detail or two.\n\n---\n\n"
    for i in range(1, 6)
)
_DIVIDERS = "Morning routine\n\n" + "-" * 32 + "\n\nEvening routine\n\n" + "-" * 32 + "\n\nWeekend\n"
_DAY_PLAN = "Here is the plan for your first week of training.\n\n" + "".join(
    f"**{d}**\n- {a}\n\n"
    for d, a in (
        ("Monday", "Rest"),
        ("Tuesday", "Easy run, 3 km"),
        ("Wednesday", "Rest"),
        ("Thursday", "Intervals, 6 x 400 m"),
        ("Friday", "Rest"),
        ("Saturday", "Long run, 5 km"),
        ("Sunday", "Rest"),
    )
)
_CHECKLIST = "Let's check the numbers against each rule:\n\n" + "".join(
    f"{i}. **Does rule {i} hold?**\n   * Check: {i * 7} + {i * 3} = {i * 10}\n   * ✅ **Correct**\n\n"
    for i in range(1, 5)
)
_FILL_IN = "| Date | Distance | Time | Notes |\n|---|---|---|---|\n" + "".join(
    f"| Day {i} | | | |\n" for i in range(1, 8)
)

LEGITIMATE = {
    "wide table": _WIDE_TABLE,
    "aligned table": _ALIGNED_TABLE,
    "seven tables of one shape": _MEAL_PLAN,
    "sections with rules": _SECTIONS,
    "32-dash dividers": _DIVIDERS,
    "day plan with repeated Rest": _DAY_PLAN,
    "checklist with a repeated tick": _CHECKLIST,
    "fill-in table": _FILL_IN,
}

LOOPS = {
    "token loop": "The sources say " + " ".join(["[W]"] * 30),
    "dot loop": "The answer is" + "." * 60,
    "em-dash loop": "And then" + "—" * 40,
    "dash loop in prose": "Result: " + "-" * 200,
    "same line repeated": "Here it is.\n" + "I can help with that.\n" * 12,
    "two-line block repeated": "Summary:\n" + "- Point one is key.\n- See point one.\n" * 6,
    "separator row past its bound": "| A | B |\n|---|" + "-" * (TABLE_SEPARATOR_MAX_CHARS + 20),
    "dash line past its bound": "Notes\n\n" + "-" * (RULE_LINE_MAX_CHARS + 40),
    "row of 40 empty cells": "| x |" + " |" * 40,
    "table row repeated": "| Item | Qty |\n|---|---|\n" + "| Apples | 3 |\n" * 12,
}


def _stream(text: str, *, step: int = 4) -> dict[str, str]:
    """Feed ``text`` in small pieces to the live checks; return the ones that tripped."""
    guard = create_stream_repetition_guard()
    list_guard = create_stream_repetition_guard(enable_list_loop_guard=True)
    observer = OutputDegenerationStreamObserver()
    tripped: dict[str, str] = {}
    seen = ""
    for i in range(0, len(text), step):
        piece = text[i : i + step]
        seen += piece
        if "guard" not in tripped and guard.observe(piece):
            tripped["guard"] = str(guard.trip_reason)
        if "list_guard" not in tripped and list_guard.observe(piece):
            tripped["list_guard"] = str(list_guard.trip_reason)
        if "observer" not in tripped and observer.observe(piece):
            tripped["observer"] = str(observer.trip_reason)
        if "harmony" not in tripped and harmony_tail_degenerate(seen):
            tripped["harmony"] = "harmony_tail_degenerate"
    return tripped


class LiveChecksTests(unittest.TestCase):
    def test_legitimate_markdown_trips_no_live_check(self) -> None:
        for name, text in LEGITIMATE.items():
            with self.subTest(name):
                self.assertEqual(_stream(text), {})

    def test_loops_still_trip(self) -> None:
        for name, text in LOOPS.items():
            with self.subTest(name):
                self.assertTrue(_stream(text), name)

    def test_wide_separator_row_does_not_trip_but_a_runaway_one_does(self) -> None:
        self.assertEqual(punctuation_loop_score(_WIDE_TABLE), 0.0)
        self.assertGreater(punctuation_loop_score(LOOPS["separator row past its bound"]), 0.0)

    def test_meal_plan_streams_to_the_end(self) -> None:
        # S64's cut: empty cells plus the tips list's bold label being written.
        partial = _MEAL_PLAN[: _MEAL_PLAN.index("**Batch") + len("**Bat")]
        components = detect_stream_pathology(partial).components
        self.assertEqual(components.malformed_list, 0.0)
        self.assertLess(components.repetition, 0.45)
        self.assertEqual(_stream(_MEAL_PLAN), {})


class HelperTests(unittest.TestCase):
    def test_one_definition_of_the_punctuation_rule(self) -> None:
        self.assertIs(harmony_degeneration._PUNCT_RUN, PUNCT_RUN)
        self.assertIs(output_degeneration._PUNCT_RUN, PUNCT_RUN)
        self.assertIs(stream_repetition_guard._PUNCT_RUN, PUNCT_RUN)

    def test_structure_lines(self) -> None:
        for line in (
            "|---|---|",
            "|:---|---:|:---:|",
            "---|---",
            "| " + "-" * 30 + " | --- |",
            "|------|-----------",  # still being written
            "---",
            "* * *",
            "___",
            "-" * RULE_LINE_MAX_CHARS,
        ):
            with self.subTest(line):
                self.assertTrue(is_markdown_structure_line(line))
        for line in (
            "",
            "--",
            "- item",
            "Result: ----------",
            "| a | b |",
            "-" * (RULE_LINE_MAX_CHARS + 1),
            "|" + "-" * TABLE_SEPARATOR_MAX_CHARS,
            "-*-*-*",
        ):
            with self.subTest(line):
                self.assertFalse(is_markdown_structure_line(line))

    def test_mask_keeps_line_breaks(self) -> None:
        text = "a\n|---|---|\nb\n---\nc"
        self.assertEqual(mask_markdown_structure(text), "a\n\nb\n\nc")
        self.assertEqual(mask_markdown_structure("plain text"), "plain text")

    def test_blank_keeps_offsets(self) -> None:
        text = "a\n|---|---|\nb\n---\nc"
        blanked = blank_markdown_structure(text)
        self.assertEqual(blanked, "a\n" + " " * 9 + "\nb\n   \nc")
        self.assertEqual(len(blanked), len(text))
        self.assertEqual(blank_markdown_structure("plain text"), "plain text")

    def test_repetition_atoms_collapse_empty_cells_in_table_rows_only(self) -> None:
        self.assertEqual(repetition_atoms("| a | | |\n| b | c |"), ["|", "a", "|", "b", "|", "c", "|"])
        self.assertEqual(repetition_atoms("x | | | y"), ["x", "|", "|", "|", "y"])
        wide = "| x |" + " |" * (TABLE_ROW_MAX_BARS + 5)
        self.assertGreater(repetition_atoms(wide).count("|"), TABLE_ROW_MAX_BARS)
        self.assertEqual(repetition_atoms("[W] [W]\n[W]"), ["[W]", "[W]", "[W]"])

    def test_repeated_line_loop(self) -> None:
        self.assertTrue(repeated_line_loop(["a", "a", "a"]))
        self.assertTrue(repeated_line_loop(["x", "a", "b", "a", "b", "a", "b"]))
        self.assertFalse(repeated_line_loop(["Mon", "Rest", "Tue", "Run", "Wed", "Rest", "Thu", "Run", "Fri", "Rest"]))
        self.assertFalse(repeated_line_loop(["## A", "text a", "---", "## B", "text b", "---", "## C", "text c", "---"]))
        self.assertFalse(repeated_line_loop(["a", "a"]))
        self.assertFalse(repeated_line_loop(["x" * 49] * 3))

    def test_post_turn_score_keeps_its_bold_item_rule(self) -> None:
        partial = "Tips:\n\n1. **Batch"
        self.assertGreaterEqual(detect_output_degeneration(partial).components.malformed_list, 0.7)
        self.assertEqual(detect_stream_pathology(partial).components.malformed_list, 0.0)


_GPTOSS_PLAN = (
    "**10\u2011Week Beginner 10 km Training Plan**\n\n"
    "| Week | Running Days | Key Focus | Typical Session (min/km) |\n"
    "|------|--------------|-----------|--------------------------|\n"
    "| 1 | 3 | Run\u2011walk | 20 min: 1 min run / 2 min walk |\n"
    "| 2 | 3 | Run\u2011walk | 25 min: 2 min run / 2 min walk |\n\n"
    + "-" * 30
    + "\n\nRest on the days between runs, and finish each session with an easy walk."
)


class GptOssVisibleStripTests(unittest.TestCase):
    """gpt-oss's punctuation-tail strip on the visible reply (``core.output_artifact_strip``)."""

    def _strip(self, text: str) -> str:
        return strip_output_artifacts(text, harmony_active=True)

    def test_wide_table_and_divider_are_kept(self) -> None:
        self.assertEqual(self._strip(_GPTOSS_PLAN), _GPTOSS_PLAN)
        for name in ("wide table", "aligned table", "sections with rules", "32-dash dividers"):
            with self.subTest(name):
                self.assertEqual(self._strip(LEGITIMATE[name]).strip(), LEGITIMATE[name].strip())

    def test_punctuation_filler_is_still_cut(self) -> None:
        answer = "Here is your plan. It starts easy."
        for name, filler in (
            ("dash filler", " " + "\u2011" * 40),
            ("dot filler", "\n\n" + ". " * 20),
            ("separator row past its bound", "\n\n|" + "-" * (TABLE_SEPARATOR_MAX_CHARS + 10) + "|"),
            ("dash line past its bound", "\n\n" + "-" * (RULE_LINE_MAX_CHARS + 10)),
        ):
            with self.subTest(name):
                out = self._strip(answer + filler)
                self.assertTrue(out.startswith("Here is your plan."))
                self.assertNotIn("----", out)
                self.assertNotIn("\u2011", out)
                self.assertNotIn(". .", out)


_LESSON = (
    "# The Water Cycle: a 45-minute lesson for Grade 4\n\n"
    "## Objective\n"
    "Students describe how the water on Earth moves between the ground, the air and the clouds.\n\n"
    "## Warm-up (5 min)\n"
    "Ask: where does the water in a puddle go on a sunny afternoon? List the answers on the board.\n\n"
    "## Demonstration (10 min)\n"
    "Heat a pan so the water inside starts to steam, then hold a cold lid above it. "
    "As the water vapour rises, it cools on the lid, and the water drips back down like rain.\n\n"
    "## Stations (20 min)\n"
    "1. **Evaporation:** students mark the water level in a cup by the window and check it after lunch.\n"
    "2. **Condensation:** a cold glass collects the water from the classroom air on its outside.\n"
    "3. **Precipitation:** a sponge soaked with the water from a jug shows how clouds release rain.\n"
    "4. **Collection:** students trace where the water ends up on a map of rivers, lakes and oceans.\n\n"
    "## Wrap-up (10 min)\n"
    "Each group draws the cycle and labels where the water is a liquid, a gas or ice. "
    "Close by asking how the water we drink today may once have fallen as snow on a mountain.\n"
)

_VALIDATOR_LOOPS = {
    "same line repeated": LOOPS["same line repeated"],
    "two-line block repeated": LOOPS["two-line block repeated"],
    "table row repeated": LOOPS["table row repeated"],
    "two-word loop": "The answer is " + "very good " * 12,
    "sentence loop in prose": "Here is the summary. " + "The results show growth in sales. " * 8,
}


def _contract() -> PromptContract:
    return PromptContract(
        mode="messages",
        chat_format="chatml",
        prompt=None,
        messages=[{"role": "user", "content": "Write a lesson plan."}],
        stop=[],
        template_source="fallback",
        confidence="medium",
    )


class ValidatorTests(unittest.TestCase):
    def test_a_document_that_repeats_its_subject_is_not_a_loop(self) -> None:
        # Before R6: "the water" 12 times, 4 of them within 40 words, scored 1.0 and was retried.
        self.assertGreaterEqual(_LESSON.lower().count("the water"), 12)
        self.assertFalse(analyze_degeneration(_LESSON).flagged)
        self.assertNotIn("degeneration", validate_output(_LESSON, _contract()).issues)

    def test_legitimate_markdown_is_not_flagged(self) -> None:
        # Not the template-shaped samples ("sections with rules", the checklist, the fill-in table):
        # the validator drops one-digit words, so "Day 1 … Day 7" reads as one line repeated,
        # before R6 as after it (V261).
        template_shaped = {"sections with rules", "checklist with a repeated tick", "fill-in table"}
        for name, text in LEGITIMATE.items():
            if name in template_shaped:
                continue
            with self.subTest(name):
                self.assertFalse(analyze_degeneration(text).flagged)

    def test_loops_are_still_retried(self) -> None:
        for name, text in _VALIDATOR_LOOPS.items():
            with self.subTest(name):
                self.assertTrue(analyze_degeneration(text).retry_eligible)
                self.assertEqual(validate_output(text, _contract()).severity, "high")


_BULLET_END_DOCUMENT = (
    "# Cleaning business plan\n\n"
    "**Services:** deep cleans, move-out cleans and weekly visits for busy households.\n\n"
    "**Operations**\n"
    "*   **Scheduling:** route planning keeps travel under 20 minutes between jobs.\n"
    "*   **Safety:** every crew follows a written checklist for chemicals and ladders.\n"
)
_LOOP_REPLY = "The answer is " + " ".join(["[W]"] * 20)


class HistoryTests(unittest.TestCase):
    def test_bullet_end_is_high_but_kept_after_a_natural_end(self) -> None:
        self.assertEqual(detect_output_degeneration(_BULLET_END_DOCUMENT).risk, "HIGH")
        stored, today = resolve_assistant_history_content(_BULLET_END_DOCUMENT)
        self.assertEqual(stored, HISTORY_SUPPRESSION_PLACEHOLDER)
        self.assertEqual(degeneration_risk_for_health(today), "HIGH")

        stored, kept = resolve_assistant_history_content(_BULLET_END_DOCUMENT, natural_end=True)
        self.assertEqual(stored, _BULLET_END_DOCUMENT.strip())
        self.assertTrue(kept.kept_after_natural_end)
        self.assertEqual(degeneration_risk_for_health(kept), "LOW")
        self.assertEqual(history_suppression_reason(kept), "natural_end_class_b_kept")
        self.assertTrue(kept.trace_fields()["history_degeneration_natural_end"])

    def test_loops_are_suppressed_even_after_a_natural_end(self) -> None:
        stored, result = resolve_assistant_history_content(_LOOP_REPLY, natural_end=True)
        self.assertEqual(stored, HISTORY_SUPPRESSION_PLACEHOLDER)
        self.assertEqual(degeneration_risk_for_health(result), "HIGH")

    def test_bare_list_marker_end_keeps_todays_rule(self) -> None:
        for text in ("Kathmandu attractions include:\n\n1.\n", "Attractions:\n\n1. The old temple\n2."):
            with self.subTest(text):
                self.assertTrue(score_history_degeneration(text).should_suppress)
                self.assertTrue(score_history_degeneration(text, natural_end=True).should_suppress)

    def test_cancel_wins_over_natural_end(self) -> None:
        result = score_history_degeneration(
            _BULLET_END_DOCUMENT, stream_cancelled=True, natural_end=True
        )
        self.assertFalse(result.natural_end)
        self.assertFalse(result.should_suppress)

    def test_kept_reply_does_not_degrade_conversation_health(self) -> None:
        kept = score_history_degeneration(_BULLET_END_DOCUMENT, natural_end=True)
        state = initial_conversation_health()
        for _ in range(2):
            risk = degeneration_risk_for_health(kept)
            state = update_conversation_health(
                state,
                outcome=TurnAnomalyOutcome(
                    degeneration_risk=risk,
                    history_suppressed=kept.should_suppress,
                    collapse_risk=risk,
                ),
            )
        self.assertEqual(state.mode, "normal")


class WorkerNaturalEndTests(unittest.TestCase):
    def test_natural_end_needs_the_models_own_stop_and_no_cancel(self) -> None:
        from workers.llm_worker import LLMWorker

        def ended(finish: str, cancelled: bool) -> bool:
            stub = types.SimpleNamespace(
                _turn_model_finish=finish, _turn_stream_degeneration_cancelled=cancelled
            )
            return LLMWorker._turn_ended_naturally(stub)

        self.assertTrue(ended("stop", False))
        self.assertFalse(ended("stop", True))
        self.assertFalse(ended("length", False))
        self.assertFalse(ended("", False))


if __name__ == "__main__":
    unittest.main()
