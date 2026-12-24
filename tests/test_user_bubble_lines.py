"""The chat shows a sent message with its line breaks (U24, UV150). The view's method runs on a stand-in host."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtWidgets import QApplication, QMenu, QVBoxLayout, QWidget

import ui.views.conversations_view as conversations_view
from ui.views.conversations_view import ChatUserBubble, ConversationsView

LETTER = "Change this letter.\n\nDear Mr Holt,\n\n" + "I will send the keys on Monday. " * 8 + "\n\nKind regards,\nNora"
CODE = "Why does it fail?\n\ndef f(x):\n    if x:\n        return 1"
TABLE = "Which is cheapest?\n\nItem\tStock\tPrice\nOak table\t\t220"


@pytest.fixture
def show(qapp):
    host = QWidget()
    layout = QVBoxLayout(host)
    host.resize(700, 900)

    def show(text: str) -> ChatUserBubble:
        view = MagicMock(transcript_layout=layout, _focus_mode_enabled=False)
        view._user_bubble_frame_bg.return_value = "#333333"
        ConversationsView.log_user_message(view, text)
        host.show()
        for _ in range(10):
            QApplication.processEvents()
        return host.findChildren(ChatUserBubble)[-1]

    yield show
    host.close()


@pytest.mark.parametrize("text", [LETTER, CODE, TABLE, "What is a kiln?"])
def test_a_message_shows_as_it_was_written(show, text) -> None:
    bubble = show(text)
    assert bubble.toPlainText() == text.replace(" \n", "\n")
    assert bubble.verticalScrollBar().maximum() == 0  # nothing is cut off


def test_the_tokens_do_not_show(show) -> None:
    assert show(f"@[skill:creative_writing] @[file:a.md] {CODE}").toPlainText() == CODE


def test_a_message_of_one_line_shows_as_before(show) -> None:
    assert show("What  is\ta kiln? ").toPlainText() == "What is a kiln?"


def test_copying_a_selection_copies_line_breaks(show, monkeypatch) -> None:
    bubble, copied, actions = show(CODE), [], []
    bubble.selectAll()
    monkeypatch.setattr(conversations_view, "_parent_conversations_view", lambda _w: None)
    monkeypatch.setattr(QMenu, "exec", lambda menu, *_a: actions.extend(menu.actions()))
    monkeypatch.setattr(QApplication, "clipboard", lambda: MagicMock(setText=copied.append))
    bubble.contextMenuEvent(MagicMock())
    next(a for a in actions if "copy" in a.text().lower()).trigger()
    assert copied == [CODE]
