"""The notes under the instructions editor (docs/user_instructions_plan.md, U8c and U4b; UD45, UD50, UD66, UD67)."""
from __future__ import annotations

from pathlib import Path

import pytest

from core.user_instructions import window_note as window_note_module
from core.user_instructions.lint import LintNotice
from core.user_instructions.prompt import for_a_turn_without_sources, speaks_of_sources
from core.user_instructions.window_note import SOURCES_NOTE, sources_note, window_note

SMALL = "Long instructions leave less room for your documents and chat history with this model."
VERY_SMALL = (  # UD66 (UV104)
    "This model's context window is very small. With instructions this long, Qube keeps little of the earlier "
    "conversation, and may leave your instructions out of replies that use your documents or the web."
)
SOURCES = (  # UD50, UD66
    "Qube can only name sources it was given, such as your documents or a web search. Without any, it doesn't name "
    "sources."
)


@pytest.mark.parametrize(
    ("context_tokens", "body_chars", "code"),
    [
        # The stronger note: 2,048 tokens or less, more than 1,000 characters.
        (2048, 1001, "very_small_window"),
        (2048, 4000, "very_small_window"),
        (1024, 1001, "very_small_window"),
        (512, 4000, "very_small_window"),
        # The note: 2,049 to 4,096 tokens, more than 1,000 characters.
        (2049, 1001, "small_window"),
        (3072, 2000, "small_window"),
        (4096, 1001, "small_window"),
        (4096, 4000, "small_window"),
        # A larger window, or a profile of 1,000 characters or less.
        (4097, 1001, None),
        (4097, 4000, None),
        (32768, 4000, None),
        (4096, 1000, None),
        (2048, 1000, None),
        (512, 1000, None),
        (2048, 0, None),
        # The window isn't known.
        (None, 4000, None),
        (0, 4000, None),
        (-1, 4000, None),
    ],
)
def test_which_note(context_tokens: int | None, body_chars: int, code: str | None) -> None:
    note = window_note(context_tokens, body_chars)
    assert (note.code if note else None) == code


def test_the_page_shows_one_note_at_most() -> None:
    assert isinstance(window_note(2048, 4000), LintNotice)  # one notice, not a list of both


def test_the_note_is_the_agreed_text() -> None:
    assert window_note(4096, 4000) == LintNotice("small_window", SMALL)


def test_the_stronger_note_is_the_agreed_text() -> None:
    assert window_note(2048, 4000) == LintNotice("very_small_window", VERY_SMALL)


def test_the_thresholds_are_the_agreed_ones() -> None:
    assert window_note_module.SMALL_WINDOW_TOKENS == 4096
    assert window_note_module.VERY_SMALL_WINDOW_TOKENS == 2048
    assert window_note_module.LONG_BODY_CHARS == 1000


def test_the_module_needs_no_qt_settings_or_model() -> None:
    source = Path(window_note_module.__file__).read_text(encoding="utf-8")
    imports = [line for line in source.splitlines() if line.startswith(("import ", "from "))]
    assert imports == [
        "from __future__ import annotations",
        "from core.user_instructions.lint import LintNotice",
        "from core.user_instructions.prompt import speaks_of_sources",
    ]


# -- the sources note (U4b; UD50, UD66) ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        "Always cite your sources.",
        "Give me references at the end.",
        "Add a link to anything you mention.",
        "Tell me where the figures come from.",
        "Nenne immer deine Quellen.",
    ],
)
def test_the_sources_note_when_the_instructions_speak_of_sources(body: str) -> None:
    assert sources_note(body) == SOURCES_NOTE == LintNotice("sources", SOURCES)


@pytest.mark.parametrize("body", ["", "Reply in British English.", "Keep answers short and use bullet points."])
def test_no_sources_note_otherwise(body: str) -> None:
    assert sources_note(body) is None


@pytest.mark.parametrize(
    "body", ["Always cite your sources.", "Reply in British English.", "Tell me where the figures come from."]
)
def test_the_note_and_the_prompt_use_the_same_words(body: str) -> None:
    """UD51's word list decides both: the note, and the prompt's line for a turn without sources."""
    block = "Introduction.\n" + body
    assert speaks_of_sources(body) == (sources_note(body) is not None) == (for_a_turn_without_sources(block) != block)
