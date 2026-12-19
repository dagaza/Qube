"""The note when a long profile crowds a small context window (docs/user_instructions_plan.md, U8c; UD45, UD54)."""
from __future__ import annotations

from pathlib import Path

import pytest

from core.user_instructions import window_note as window_note_module
from core.user_instructions.lint import LintNotice
from core.user_instructions.window_note import window_note

SMALL = "Long instructions leave less room for your documents and chat history with this model."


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


def test_the_stronger_note_names_earlier_messages_and_sources() -> None:
    message = window_note(2048, 4000).message
    assert message != SMALL
    assert "very small" in message and "earlier messages" in message and "documents or the web" in message


def test_the_thresholds_are_the_agreed_ones() -> None:
    assert window_note_module.SMALL_WINDOW_TOKENS == 4096
    assert window_note_module.VERY_SMALL_WINDOW_TOKENS == 2048
    assert window_note_module.LONG_BODY_CHARS == 1000


def test_the_module_needs_no_qt_settings_or_model() -> None:
    source = Path(window_note_module.__file__).read_text(encoding="utf-8")
    imports = [line for line in source.splitlines() if line.startswith(("import ", "from "))]
    assert imports == ["from __future__ import annotations", "from core.user_instructions.lint import LintNotice"]
