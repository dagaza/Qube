"""Tables in a reply are shown as tables, and drawings made of characters as drawings."""

from __future__ import annotations

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtGui import QTextDocument, QTextTable

from ui.views.conversations_view import AgentMessageLabel, _qt_safe_markdown

_NUMBERS = "| Year | Q1 | Q2 |\n|---|---|---|\n| 2021 | 120 | 135 |\n| 2022 | 1,400 | 17% |"
_WORDS = "| Part | Job |\n|---|---|\n| door | keeps the heat |\n| vent | lets it out |"
_BOX = "+---+---+\n| A | B |\n+---+---+\n| C | D |\n+---+---+"


def _shown(markdown: str) -> tuple[list[tuple[int, int]], str]:
    """The size of each table, and all the text."""
    document = QTextDocument()
    document.setMarkdown(_qt_safe_markdown(markdown))
    tables = [frame for frame in document.rootFrame().childFrames() if isinstance(frame, QTextTable)]
    return [(table.rows(), table.columns()) for table in tables], document.toPlainText()


@pytest.mark.parametrize(
    "table, size",
    [
        (_NUMBERS, (3, 3)),
        (_WORDS, (3, 2)),
        ("| 1 | 2 | 3 |\n|---|---|---|\n| 4 | 5 | 6 |\n| 7 | 8 | 9 |", (3, 3)),
        ("| a | b |\n|---|---|\n| c | d |\n| e | f |", (3, 2)),
        ("| Feature | A | B |\n|:--|:-:|--:|\n| Fast | ✓ | ✗ |\n| | ✓ | ✓ |\n| | ✗ | ✓ |", (4, 3)),
        ("| City | 2020 |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |\n| Paris is big | 5 |\n| 6 | 7 |\n| 8 | 9 |", (6, 2)),
        ("| Year | Sum |\n|---|---|\n| -- | - |\n| - | -- |\n| 1+1 | 2 |", (4, 2)),
        ("a | b\n---|---\n1 | 2\n3 | 4", (3, 2)),
        ("| a \\| b | c |\n|---|---|\n| 1 | 2 |\n| 3 | 4 |", (3, 2)),
        ("| 1 |\n|---|\n| 2 |\n| 3 |", (3, 1)),
    ],
)
@pytest.mark.parametrize("above", ["", "Here it is:\n\n", "Here it is:\n", "### Sales\n", "**Sales**\n", "- Sales:\n", "1. Sales\n"])
def test_a_table_is_shown_as_it_was_written(_qube_app, table, size, above) -> None:
    sizes, text = _shown(f"{above}{table}\n\nDone.")
    assert sizes == [size]
    assert "```" not in text and "|---" not in text and text.endswith("Done.")


def test_a_table_inside_a_list_item(_qube_app) -> None:
    indented = _NUMBERS.replace("\n", "\n   ")
    sizes, text = _shown(f"1. Sales:\n   {indented}\n2. More")
    assert sizes == [(3, 3)] and "```" not in text and text.endswith("More")


def test_a_quoted_table_gets_no_fence(_qube_app) -> None:
    quoted = "> " + _NUMBERS.replace("\n", "\n> ")
    assert _qt_safe_markdown(quoted) == quoted


def test_several_tables_and_the_text_between_them(_qube_app) -> None:
    sizes, text = _shown(f"One:\n{_NUMBERS}\n\nTwo:\n{_WORDS}\nThree\n\n{_BOX}\n\n{_NUMBERS}")
    assert sizes[0] == (3, 3) and sizes[-1] == (3, 3) and len(sizes) == 3
    assert _BOX in text


@pytest.mark.parametrize(
    "drawing",
    [
        _BOX,
        "+---+---+\n| a | b |\n|---|---|\n| c | d |\n+---+---+",
        "+-------+\n| 1 | 2 |\n|---|---|\n| 3 | 4 |\n+-------+",
        "| | | |\n+--+--+\n| | | |",
        "+--+     +--+\n|  |-----|  |\n+--+     +--+",
    ],
)
@pytest.mark.parametrize("below", ["", f"\n\n{_NUMBERS}", f"\n\n{_WORDS}"])
def test_a_drawing_stays_a_drawing(_qube_app, drawing, below) -> None:
    before = _shown(f"Map:\n\n{drawing}{below}")
    assert len(before[0]) == (1 if below else 0)
    for line in drawing.split("\n"):
        assert line in before[1]


@pytest.mark.parametrize("fence", ["```", "~~~"])
def test_code_is_left_alone(_qube_app, fence) -> None:
    code = f"Write it so:\n{fence}markdown\nSales:\n{_NUMBERS}\n{_BOX}\n{fence}\nDone."
    assert _qt_safe_markdown(code) == code


@pytest.mark.parametrize("text", ["", "a | b", "a | b\n\nc | d", "x --- y\n---\nz", "either | or\n| not\n", "| a | b |\n|---|\n| c | d |"])
def test_other_text_is_left_alone(text) -> None:
    assert _qt_safe_markdown(text) == text


def test_a_table_that_is_still_being_written_gets_no_stray_rows(_qube_app) -> None:
    reply = f"Sales:\n{_NUMBERS}\n\nDone."
    written = reply.index("|---|---|---|") + len("|---|---|---|")
    for end in range(written, len(reply) + 1):
        sizes, text = _shown(reply[:end])
        assert len(sizes) == 1 and "```" not in text, reply[:end]


def test_the_reply_itself_is_kept_for_copies(_qube_app) -> None:
    label = AgentMessageLabel()
    reply = f"Sales:\n{_NUMBERS}"
    label.set_agent_markdown(reply, is_dark=True)
    assert label.markdown_for_clipboard() == reply
    assert "135" in label.toPlainText() and "|" not in label.toPlainText()
    label.cleanup_before_destruction()
