"""Ctrl+A selects the whole chat, and every way to copy it gives the same tagged text."""

from __future__ import annotations

import types

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtCore import QPoint, QRect, Qt
from PyQt6.QtGui import QClipboard, QContextMenuEvent, QPalette
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMenu

from core.theme.accessors import theme_for
from core.theme.color_utils import contrast_ratio, rgba_tuple
from core.theme.schemes import BUILTIN_SCHEMES
from ui.components.transcript_selection import document_text
from ui.views.conversations_view import AgentMessageLabel, ConversationsView

_CTRL = Qt.KeyboardModifier.ControlModifier
_SAVED = {"text": "Let me think about kilns."}
_CHAT = [
    {"id": "m1", "role": "user", "content": "What is a kiln?\n\nIn short."},
    {"id": "m2", "role": "assistant", "content": "A **hot** oven:\n\n1. for pots\n2. for bricks", "reasoning": _SAVED},
    {"id": "m3", "role": "user", "content": "@[skill:creative_writing]"},
    {"id": "m4", "role": "assistant", "content": "Done. " * 60},
    {"id": "m5", "role": "user", "content": "Thanks"},
]
_TEXT = (
    "User said:\nWhat is a kiln?\n\nIn short.\n\n"
    "Qube said:\nA hot oven:\n1. for pots\n2. for bricks\n\n"
    f"Qube said:\n{('Done. ' * 60).strip()}\n\n"
    "User said:\nThanks"
)


def _settle() -> None:
    for _ in range(10):
        QApplication.processEvents()


@pytest.fixture
def chats():
    return {"one": _CHAT, "two": [{"id": "n1", "role": "user", "content": "Hello"}]}


@pytest.fixture
def view(module_main_window, monkeypatch, chats):
    view = module_main_window.conversations_view
    db = types.SimpleNamespace(get_session_history=lambda sid: chats.get(sid, []), get_latest_message_id=lambda *_a, **_k: "")
    monkeypatch.setattr(view, "db", db)
    for name in ("_sync_telemetry_session_egress", "_restore_session_sticky_file_chip"):
        monkeypatch.setattr(view, name, lambda *_a: None)
    before = view.active_session_id
    monkeypatch.setattr(module_main_window, "_maybe_start_local_llm_onboarding", lambda: None)  # the tour takes the keyboard
    module_main_window.show()
    _settle()
    module_main_window.resize(1400, 900)  # the smallest window has no room for the chat
    view._open_session("one")
    _settle()
    # Only now: offscreen, a window loses the keyboard when a chat's rows are added.
    module_main_window.activateWindow()
    assert QTest.qWaitForWindowActive(module_main_window, 5000)
    assert view.scroll_area.viewport().width() > 400
    yield view
    view._message_notes.clear()
    view._turn_errors_by_session.clear()
    view._clear_transcript()
    view.active_session_id = before
    module_main_window.hide()
    _settle()


def _bodies(view) -> list:
    return [body for _is_user, body in view._transcript_messages()]


def _highlighted(view) -> list[bool]:
    return [bool(body.extraSelections()) for body in _bodies(view)]


def _press(body, key) -> None:
    body.setFocus()
    QTest.keyClick(body, key, _CTRL)
    _settle()


def _menu(body, monkeypatch) -> dict:
    """The right-click menu of a message, without showing it."""
    actions: list = []
    monkeypatch.setattr(QMenu, "exec", lambda menu, *_a: actions.extend(menu.actions()))
    body.contextMenuEvent(QContextMenuEvent(QContextMenuEvent.Reason.Mouse, QPoint(5, 5), QPoint(5, 5)))
    return {action.text(): action for action in actions if action.text()}


def _copied_by(view, body, monkeypatch) -> list[str]:
    """What Ctrl+C and the menu's Copy put in the clipboard."""
    clipboard, copied = QApplication.clipboard(), []
    for copy in (lambda: _press(body, Qt.Key.Key_C), lambda: _menu(body, monkeypatch)["Copy"].trigger()):
        clipboard.setText("old")
        copy()
        copied.append(clipboard.text())
        assert not clipboard.mimeData().hasHtml()
    return copied


# ---------------------------------------------------------------- select and copy


@pytest.mark.parametrize("clicked", [0, 1, 3])
def test_every_way_to_copy_gives_the_same_tagged_text(view, monkeypatch, clicked) -> None:
    body = _bodies(view)[clicked]
    _press(body, Qt.Key.Key_A)
    assert _highlighted(view) == [True] * 4
    assert _copied_by(view, body, monkeypatch) == [_TEXT, _TEXT]


def test_the_menu_selects_the_conversation_or_one_message(view, monkeypatch) -> None:
    question, reply = _bodies(view)[:2]
    for body in (question, reply):
        _menu(body, monkeypatch)["Select conversation"].trigger()
        assert _highlighted(view) == [True] * 4
        _menu(body, monkeypatch)["Select message"].trigger()
        assert _highlighted(view) == [False] * 4
        _press(body, Qt.Key.Key_C)
        assert QApplication.clipboard().text() == body.toPlainText()


def test_the_middle_button_pastes_the_same_text(view, monkeypatch) -> None:
    pasted: list = []
    clipboard = types.SimpleNamespace(supportsSelection=lambda: True, setText=lambda *args: pasted.append(args))
    monkeypatch.setattr(QApplication, "clipboard", lambda: clipboard)
    _press(_bodies(view)[0], Qt.Key.Key_A)
    assert pasted == [(_TEXT, QClipboard.Mode.Selection)]


def test_notes_and_errors_are_not_copied(view) -> None:
    view.show_message_note("one", "m5", "Only its start was used.")
    view.show_turn_error("one", "The server didn't answer.")
    _press(_bodies(view)[0], Qt.Key.Key_A)
    assert view._transcript_selection.text() == _TEXT


def test_a_selection_inside_one_message_gives_way(view) -> None:
    question, reply = _bodies(view)[:2]
    question.selectAll()
    _press(reply, Qt.Key.Key_A)
    assert not question.textCursor().hasSelection()


def test_one_message_is_selected_and_copied_as_before(view) -> None:
    view._open_session("two")
    _settle()
    (body,) = _bodies(view)
    _press(body, Qt.Key.Key_A)
    assert body.textCursor().selectedText() == "Hello" and _highlighted(view) == [False]
    _press(body, Qt.Key.Key_C)
    assert QApplication.clipboard().text() == "Hello"


def test_the_message_field_keeps_its_own_ctrl_a(view) -> None:
    view.text_input.setPlainText("A draft")
    _press(view.text_input, Qt.Key.Key_A)
    assert view.text_input.textCursor().selectedText() == "A draft"
    assert _highlighted(view) == [False] * 4
    view.text_input.clear()


# ---------------------------------------------------------------- a reply being written


def test_a_reply_being_written_is_left_out_and_keeps_the_rest_selected(view, monkeypatch) -> None:
    monkeypatch.setattr(view, "_llm_in_progress", True)
    view.log_agent_token("The first words")
    live = _bodies(view)[-1]
    _press(live, Qt.Key.Key_A)  # before the first text is shown
    assert view._transcript_selection.text() == _TEXT
    view._flush_coalesced_agent_markdown()
    view.log_agent_token(" and more")
    view._flush_coalesced_agent_markdown()
    _settle()
    assert live.toPlainText() == "The first words and more"
    assert _highlighted(view) == [True] * 4 + [False]
    assert _copied_by(view, live, monkeypatch) == [_TEXT, _TEXT]

    view._flush_agent_markdown_coalesce_immediate(finalize=True)
    monkeypatch.setattr(view, "_llm_in_progress", False)
    _press(live, Qt.Key.Key_A)
    assert view._transcript_selection.text() == _TEXT + "\n\nQube said:\nThe first words and more"


# ---------------------------------------------------------------- what clears it


def _click(widget, button) -> None:
    QTest.mouseClick(widget, button, pos=QPoint(4, 4))
    _settle()


def test_a_left_click_clears_it_and_a_right_click_keeps_it(view, monkeypatch) -> None:
    monkeypatch.setattr(QMenu, "exec", lambda *_a: None)
    question, reply = _bodies(view)[:2]
    for clicked in (question, reply):
        _press(question, Qt.Key.Key_A)
        _click(clicked.viewport(), Qt.MouseButton.RightButton)
        assert _highlighted(view) == [True] * 4
        _click(clicked.viewport(), Qt.MouseButton.LeftButton)
        assert _highlighted(view) == [False] * 4


def test_going_to_the_message_field_clears_it(view) -> None:
    _press(_bodies(view)[0], Qt.Key.Key_A)
    view.text_input.setFocus()
    _settle()
    assert not view._transcript_selection.is_active() and not any(_highlighted(view))


@pytest.mark.parametrize("change", ["_refresh_all_readability", "_refresh_transcript_theme"])
def test_a_new_look_clears_it(view, change) -> None:
    _press(_bodies(view)[0], Qt.Key.Key_A)
    getattr(view, change)()
    _settle()
    assert not view._transcript_selection.is_active() and not any(_highlighted(view))


def test_a_click_beside_the_messages_clears_it(view) -> None:
    row = view._transcript_waypoints[-1].wrapper  # a short question: the row is empty on its left
    for beside in (row, view.scroll_area.viewport(), view.chat_stage):
        _press(_bodies(view)[0], Qt.Key.Key_A)
        assert view._transcript_selection.is_active()
        _click(beside, Qt.MouseButton.LeftButton)
        assert not view._transcript_selection.is_active()


def test_another_chat_clears_it(view) -> None:
    _press(_bodies(view)[0], Qt.Key.Key_A)
    view._open_session("two")
    assert not view._transcript_selection.is_active()
    _settle()
    assert view._transcript_selection.text() == ""


# ---------------------------------------------------------------- the highlight


def _over(colour, background: str) -> str:
    """The highlight as it looks on a background."""
    alpha = colour.alphaF()
    mixed = zip(colour.getRgb()[:3], rgba_tuple(background)[:3])
    return "#%02x%02x%02x" % tuple(round(top * alpha + under * (1 - alpha)) for top, under in mixed)


@pytest.mark.parametrize("scheme_id", BUILTIN_SCHEMES)
@pytest.mark.parametrize("high_contrast", [False, True])
def test_selected_text_stays_readable_in_every_theme(scheme_id, high_contrast) -> None:
    light = any(name in scheme_id for name in ("light", "latte"))
    theme = theme_for(is_dark=not light, scheme_id=scheme_id)
    host = types.SimpleNamespace(_high_contrast_enabled=high_contrast, _theme=lambda *_a: theme)
    host._user_bubble_frame_bg = lambda dark: ConversationsView._user_bubble_frame_bg(host, dark)
    question = ConversationsView._user_bubble_label_colors(host, theme.is_dark)[0], host._user_bubble_frame_bg(theme.is_dark)
    for is_user, text, background in ((True, *question), (False, theme.text_primary, theme.background)):
        selected = _over(ConversationsView._selection_highlight(host, is_user), background)
        assert contrast_ratio(selected, background) > 1.2  # it shows
        assert contrast_ratio(text, selected) > min(4.5, 0.6 * contrast_ratio(text, background))


def test_list_numbers_stay_visible(view) -> None:
    reply = _bodies(view)[1]
    _press(reply, Qt.Key.Key_A)
    block = reply.document().lastBlock()  # "2. for bricks"
    cursor = reply.textCursor()
    cursor.setPosition(block.position())
    text = reply.cursorRect(cursor)
    image = reply.viewport().grab(QRect(text.left() - 30, text.top(), 28, text.height())).toImage()
    number = {image.pixelColor(x, y).name() for x in range(image.width()) for y in range(image.height())}
    written = reply.palette().color(QPalette.ColorRole.Text).name()
    assert min(contrast_ratio(written, colour) for colour in number) < 1.5  # some of it is in the text's colour


# ---------------------------------------------------------------- the bubbles stay as they are


def _geometry(view) -> list[tuple]:
    bar = view.scroll_area.verticalScrollBar()
    shapes = [(b.geometry().getRect(), b.verticalScrollBar().value(), b.verticalScrollBar().maximum()) for b in _bodies(view)]
    return [*shapes, (bar.value(), bar.maximum())]


def test_selecting_moves_nothing(view) -> None:
    before = _geometry(view)
    _press(_bodies(view)[1], Qt.Key.Key_A)
    assert _highlighted(view) == [True] * 4
    assert _geometry(view) == before
    view._transcript_selection.clear()
    _settle()
    assert _geometry(view) == before


def test_a_new_look_gives_the_same_bubbles_with_and_without_a_selection(view) -> None:
    view._refresh_all_readability()
    _settle()
    before = _geometry(view)
    _press(_bodies(view)[1], Qt.Key.Key_A)
    view._refresh_all_readability()
    _settle()
    assert _geometry(view) == before


# ---------------------------------------------------------------- a reply's text


@pytest.mark.parametrize(
    ("markdown", "text"),
    [
        ("1. one\n2. two\n   - deep\n\n- flat", "1. one\n2. two\n   - deep\n- flat"),
        ("3. three\n4. four", "3. three\n4. four"),
        ("- [ ] open\n- [x] done", "[ ] open\n[x] done"),
        ("| Item | Price |\n|---|---|\n| Oak | 220 |\n| Pine |  |", "Item\tPrice\nOak\t220\nPine"),
        ("```\ndef f(x):\n    return 1\n```", "def f(x):\n    return 1"),
        ("# Title\n\nSee [the site](https://example.org).", "Title\nSee the site."),
    ],
)
def test_a_reply_reads_as_on_screen(_qube_app, markdown, text) -> None:
    label = AgentMessageLabel()
    label.set_agent_markdown(markdown, is_dark=True)
    assert document_text(label.document()) == text
