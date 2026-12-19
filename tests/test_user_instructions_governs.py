"""What a user's instructions govern (docs/user_instructions_plan.md, U17a and U8b).

The fixture's `held_out` texts were written and labelled by others than the patterns' author, and the patterns
were locked before they were scored. Never tune the patterns on them: a change that needs new evidence needs new
held-out texts, and these then move to `tuning`.
"""
from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from core.prompt_tiers import Dimension
from core.user_instructions import governs
from core.user_instructions.governs import governed_dimensions
from core.user_instructions.types import MAX_BODY_CHARS

_FIXTURE = Path(__file__).parent / "fixtures" / "instructions" / "profiles.json"
_PROFILES = json.loads(_FIXTURE.read_text(encoding="utf-8"))["profiles"]
_ENGLISH = [p for p in _PROFILES if p["group"] != "other_languages"]

L, F, U = Dimension.LENGTH, Dimension.FORMAT, Dimension.FOLLOW_UPS


def _found(body: str) -> set[str]:
    return {d.value for d in governed_dimensions(body)}


def _as_list(body: str, mark: Callable[[int], str]) -> str:
    """Every line as a list item. Lines that are one already stay as they are."""
    lines = enumerate(body.split("\n"), 1)
    return "\n".join(line if re.match(r"\s*(?:[-*•–]|\d+[.)])\s", line) else mark(n) + line for n, line in lines)


# -- what it reaches on texts it wasn't written on (UD44) ----------------------


@pytest.mark.parametrize(
    ("dimension", "right", "wrong"),
    [(L, 40, 5), (F, 57, 1), (U, 39, 3)],  # of 79, 78 and 82 texts that govern it
    ids=lambda value: getattr(value, "value", None),
)
def test_it_finds_as_much_as_when_it_was_measured(dimension: Dimension, right: int, wrong: int) -> None:
    found = [p for p in _PROFILES if p["group"] == "held_out" and dimension.value in _found(p["body"])]
    mistakes = [p["id"] for p in found if dimension.value not in p["governs"]]
    assert len(found) - len(mistakes) >= right
    assert len(mistakes) <= wrong, mistakes


# -- phrase families ----------------------------------------------------------


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        # length
        ("Be concise.", {L}),
        ("Write concisely.", {L}),
        ("Keep answers short when I'm at work.", {L}),
        ("Answer in two or three sentences.", {L}),
        ("150-200 words per answer", {L}),
        ("No more than five lines.", {L}),
        ("I want detailed answers.", {L}),
        ("Explain everything in great detail.", {L}),
        ("Cut the waffle.", {L}),
        ("Don't write me a novel.", {L}),
        ("The shorter the better.", {L}),
        ("Your answers are too long.", {L}),
        ("I'm on a phone, keep it short.", {L}),
        # format
        ("Use bullet points.", {F}),
        ("No emojis!", {F}),
        ("Tables are fine.", {F}),
        ("I prefer prose to lists.", {F}),
        ("Show comparisons as tables.", {F}),
        ("Highlight key terms in bold.", {F}),
        ("Explain things step by step.", {F}),
        ("Use short paragraphs.", {F}),
        ("Formatting: none.", {F}),
        ("I'm dyslexic, so use headings.", {F}),
        # follow-ups
        ("Don't ask follow-up questions.", {U}),
        ("End with a question.", {U}),
        ("Suggest next steps.", {U}),
        ("Don't ask me whether I need anything else.", {U}),
        ("Don't offer to write more.", {U}),
        ("Quiz me after each explanation.", {U}),
        ("No intro, no outro.", {U}),
        ("Stop when you've answered.", {U}),
        # several at once
        ("Short answers, no lists, and no closing questions.", {L, F, U}),
        ("- Be brief\n- Use tables\n- Suggest next steps", {L, F, U}),
    ],
)
def test_instructions_are_found(body: str, expected: set[Dimension]) -> None:
    assert governed_dimensions(body) == expected


@pytest.mark.parametrize(
    "body",
    [
        # about the user, their work, or other people
        "I work short shifts and long weekends.",
        "I'm a carpenter. I make tables.",
        "Tables, chairs and beds are what I build.",
        "I love long messages from my sister.",
        "Long messages from my boss stress me out.",
        "My emails are always too long.",
        "I keep a bullet journal.",
        "I have to write a short report for work each Thursday.",
        "I'm at the end of my degree.",
        "As a nurse I write long reports every evening.",
        # about a topic
        "Help me plan my next steps.",
        "Suggest novels under 300 pages.",
        "Help me choose a table lamp.",
        "Include coffee tables when you suggest furniture.",
        "Keep track of my next steps.",
        "Teach me five words a day.",
        "Give me two pages a day to read.",
        "At the end of each week, suggest a film.",
        "Refer back to the last question I asked.",
        "Check whether I need a visa.",
        "Keep in mind that long flights tire me.",
        "Ask me for more details before you answer.",
        # the length of one part of a reply, and style
        "Keep code comments short.",
        "Explain new terms in one sentence.",
        "Correct my mistakes briefly.",
        "Use short sentences.",
        "No exclamation marks.",
        "Close with a fun fact.",
    ],
)
def test_other_sentences_govern_nothing(body: str) -> None:
    assert governed_dimensions(body) == frozenset()


# -- odd input ----------------------------------------------------------------


@pytest.mark.parametrize("body", ["", " ", "\n\n", "...", "- \n- ", "•", "\U0001f600", "\x00", "?!" * 1000])
def test_text_without_words_governs_nothing(body: str) -> None:
    assert governed_dimensions(body) == frozenset()


def test_other_languages_have_no_wrong_match() -> None:
    """It reads English only (UD41). A wrong match in another language would still be a fault."""
    for profile in _PROFILES:
        if profile["group"] == "other_languages":
            assert _found(profile["body"]) <= set(profile["governs"]), profile["id"]


@pytest.mark.parametrize(
    "change",
    [
        str.upper,
        str.title,
        lambda body: body.replace("\n", "\r\n"),
        lambda body: body.replace("'", "’"),
        lambda body: _as_list(body, lambda n: "- "),
        lambda body: _as_list(body, lambda n: f"{n}. "),
        lambda body: "  " + body + "\n\n",
    ],
    ids=["upper", "title", "crlf", "curly apostrophes", "bullets", "numbers", "spaces"],
)
def test_same_answer_however_it_is_typed(change) -> None:
    for profile in _ENGLISH:
        assert governed_dimensions(change(profile["body"])) == governed_dimensions(profile["body"]), profile["id"]


@pytest.mark.parametrize(
    "piece",
    [
        "a ", "in ", "use ", "no ", "the your ", "answers: a, ", "a few ", "more ", "keep it ", "use a b c ", "end a ", "i want a b ",
        "so i ", "at the end ", "if you need ", "- ", "1. ", "\n", " ", ",", ".", "'", "x", "1", "long ", "i ",
    ],
)
def test_repeated_text_is_not_slow(piece: str) -> None:
    """A pattern that backtracks without limit takes seconds on one of these. The limit leaves room for a busy machine."""
    body = (piece * MAX_BODY_CHARS)[:MAX_BODY_CHARS]
    started = time.perf_counter()
    governed_dimensions.__wrapped__(body)
    assert time.perf_counter() - started < 0.25


def test_the_answer_is_cached() -> None:
    governed_dimensions.cache_clear()
    assert governed_dimensions("Be brief.") is governed_dimensions("Be brief.")
    assert governed_dimensions.cache_info().hits == 1
    assert isinstance(governed_dimensions("Be brief."), frozenset)  # a caller can't change the cached answer


def test_the_module_needs_no_qt_and_no_model() -> None:
    source = Path(governs.__file__).read_text(encoding="utf-8")
    imports = [line for line in source.splitlines() if line.startswith(("import ", "from "))]
    assert imports == [
        "from __future__ import annotations",
        "import re",
        "from collections.abc import Iterator",
        "from functools import lru_cache",
        "from core.prompt_tiers import Dimension",
    ]
