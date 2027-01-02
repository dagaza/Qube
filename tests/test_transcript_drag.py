"""Dragging over several messages selects what is highlighted, and moves no message."""

from __future__ import annotations

import types

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QClipboard, QContextMenuEvent, QMouseEvent, QPalette, QTextDocument
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMenu

from ui.components.transcript_drag import scroll_step
from ui.components.transcript_selection import document_text

_LEFT, _NONE = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
_ANSWER = (
    "Intro [link](https://example.org) text.\n\n1. for pots\n2. for bricks\n\n"
    "| Kiln part | What it does |\n|---|---|\n| The door | keeps the heat |\n| The vent | lets it out |\n\nIt ends."
)
_TABLE = "Kiln part\tWhat it does\nThe door\tkeeps the heat\nThe vent\tlets it out"
_WHOLE = f"Intro link text.\n1. for pots\n2. for bricks\n{_TABLE}\n\nIt ends."


def _chat(*texts: str) -> list[dict]:
    return [{"id": f"m{n}", "role": "assistant" if n % 2 else "user", "content": text} for n, text in enumerate(texts)]


_CHATS = {
    "short": _chat("Question 0 about kilns", _ANSWER, "Question 2 about kilns", _ANSWER, "Question 4 about kilns", "Yes."),
    "long": _chat("Why is it hot?", "It gets very warm. " * 900, "Thanks"),
}


@pytest.fixture
def view(module_main_window, monkeypatch):
    window, view = module_main_window, module_main_window.conversations_view
    db = types.SimpleNamespace(get_session_history=lambda sid: _CHATS[sid], get_latest_message_id=lambda *_a, **_k: "")
    monkeypatch.setattr(view, "db", db)
    monkeypatch.setattr(view, "_llm_in_progress", False)
    for name in ("_sync_telemetry_session_egress", "_restore_session_sticky_file_chip"):
        monkeypatch.setattr(view, name, lambda *_a: None)
    before = view.active_session_id
    monkeypatch.setattr(window, "_maybe_start_local_llm_onboarding", lambda: None)  # the tour takes the keyboard
    window.show()
    QTest.qWait(20)
    window.resize(1400, 900)
    _open(view, "short")
    window.activateWindow()
    assert QTest.qWaitForWindowActive(window, 5000)
    assert view.scroll_area.viewport().width() > 400
    yield view
    view._clear_transcript()
    view.active_session_id = before
    window.hide()
    QApplication.processEvents()


def _open(view, chat: str) -> None:
    view._open_session(chat)
    _settle(view)
    _bar(view).setValue(0)
    QTest.qWait(20)


def _bar(view):
    return view.scroll_area.verticalScrollBar()


def _settle(view, *, longer_than: int = 0) -> None:
    """Wait until the chat has its full height and stands still. In rounds: a busy machine needs longer for each."""
    last, calm = None, 0
    for _ in range(600):
        QTest.qWait(20)
        now = (_bar(view).value(), _bar(view).maximum())
        calm = calm + 1 if now == last and now[1] > longer_than else 0
        last = now
        if calm == 8:
            return
    raise AssertionError(f"the chat did not settle: at {last[0]} of {last[1]} px")


def _bodies(view) -> list:
    return [body for _is_user, body in view._transcript_messages()]


def _text(view) -> str:
    return view._transcript_selection.text()


def _send(widget, kind, where: QPoint, button, buttons) -> None:
    event = QMouseEvent(kind, QPointF(widget.mapFromGlobal(where)), QPointF(where), button, buttons, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(widget, event)


def _press(widget, where: QPoint) -> None:
    _send(widget, QEvent.Type.MouseButtonPress, where, _LEFT, _LEFT)


def _move(widget, where: QPoint) -> None:
    _send(widget, QEvent.Type.MouseMove, where, _NONE, _LEFT)


def _release(widget, where: QPoint) -> None:
    _send(widget, QEvent.Type.MouseButtonRelease, where, _LEFT, _NONE)


def _at(body, text: str, *, end: bool = False) -> QPoint:
    """Where a text stands on the screen: before it, or after it."""
    found = body.document().find(text)
    assert found.hasSelection(), text
    found.setPosition(found.selectionEnd() if end else found.selectionStart())
    return body.viewport().mapToGlobal(body.cursorRect(found).center())


def _drag(widget, *way: QPoint) -> None:
    """As the mouse does it: the widget of the press gets everything up to the release."""
    _press(widget, way[0])
    for where in way[1:]:
        _move(widget, where)
    _release(widget, way[-1])


def _wait_for(done) -> None:
    for _ in range(1500):
        if done():
            return
        QTest.qWait(10)
    raise AssertionError("it did not happen")


def _geometry(view) -> list[tuple]:
    bodies = [(body.geometry().getRect(), body.verticalScrollBar().value(), body.toPlainText()) for body in _bodies(view)]
    return [*bodies, (_bar(view).value(), _bar(view).maximum())]


# ---------------------------------------------------------------- what is selected


def test_down_into_the_next_message(view) -> None:
    first, second = _bodies(view)[:2]
    _drag(first.viewport(), _at(first, "about"), _at(second, "text", end=True))
    assert _text(view) == "User said:\nabout kilns\n\nQube said:\nIntro link text"


def test_up_into_the_message_before(view) -> None:
    _first, second, third = _bodies(view)[:3]
    _drag(third.viewport(), _at(third, "about"), _at(second, "ends"))
    assert _text(view) == "Qube said:\nends.\n\nUser said:\nQuestion 2"


def test_whole_messages_lie_between_and_a_shrinking_drag_lets_them_go(view) -> None:
    bodies = _bodies(view)
    _drag(bodies[0].viewport(), _at(bodies[0], "about"), _at(bodies[5], "Yes", end=True), _at(bodies[2], "about"))
    assert _text(view) == f"User said:\nabout kilns\n\nQube said:\n{_WHOLE}\n\nUser said:\nQuestion 2"
    assert [bool(body.extraSelections()) for body in bodies] == [True] * 3 + [False] * 3


def test_back_in_the_first_message_qt_goes_on_from_the_same_place(view) -> None:
    first, second = _bodies(view)[:2]
    _drag(first.viewport(), _at(first, "about"), _at(second, "text"), _at(first, "kilns"))
    assert not view._transcript_selection.is_active()
    assert first.textCursor().selectedText() == "about "


def test_qt_does_not_select_again_in_the_first_message(view) -> None:
    first, second = _bodies(view)[:2]
    way = [_at(first, "about"), first.viewport().mapToGlobal(QPoint(40, first.height() + 5)), _at(second, "text")]
    _press(first.viewport(), way[0])
    for where in way[1:]:
        _move(first.viewport(), where)
    QTest.qWait(250)  # Qt's own timer fires every 100 ms while the pointer is outside
    assert not first.textCursor().hasSelection() and view._transcript_selection.is_active()
    _release(first.viewport(), way[-1])


def test_a_drag_within_one_message_stays_qts(view) -> None:
    second = _bodies(view)[1]
    _drag(second.viewport(), _at(second, "pots"), _at(second, "bricks", end=True))
    assert not view._transcript_selection.is_active()
    assert second.textCursor().selection().toPlainText().strip() == "pots\nfor bricks"


def test_from_the_end_of_a_message_only_the_next_one_is_selected_without_a_tag(view) -> None:
    first, second = _bodies(view)[:2]
    _drag(first.viewport(), _at(first, "kilns", end=True), _at(second, "link"))
    assert view._transcript_selection.is_active() and _text(view) == "Intro"


def test_a_double_clicked_word_stays_whole(view) -> None:
    _first, second, third, fourth = _bodies(view)[:4]
    for target, expected in (
        (_at(second, "ends"), "Qube said:\nends.\n\nUser said:\nQuestion 2 about"),
        (_at(fourth, "link"), "User said:\nabout kilns\n\nQube said:\nIntro"),
    ):
        where = _at(third, "bout")
        _send(third.viewport(), QEvent.Type.MouseButtonDblClick, where, _LEFT, _LEFT)
        assert third.textCursor().selectedText() == "about"
        _move(third.viewport(), target)
        assert _text(view) == expected
        _release(third.viewport(), target)


@pytest.mark.parametrize(
    "start, end, text",
    [
        ("for pots", None, f"1. for pots\n2. for bricks\n{_TABLE}\n\nIt ends."),
        ("pots", None, f"pots\n2. for bricks\n{_TABLE}\n\nIt ends."),
        ("keeps", None, "The door\tkeeps the heat\nThe vent\tlets it out\n\nIt ends."),
        (None, "door", "Intro link text.\n1. for pots\n2. for bricks\nKiln part\tWhat it does\nThe door\tkeeps the heat"),
        (None, "for bricks", "Intro link text.\n1. for pots"),
    ],
)
def test_lists_keep_markers_of_whole_items_and_tables_whole_rows(view, start, end, text) -> None:
    first, second, third = _bodies(view)[:3]
    if start is not None:
        _drag(third.viewport(), _at(third, "Question"), _at(second, start))
        assert _text(view) == text  # nothing of the question, so no tags
    else:
        _drag(first.viewport(), _at(first, "kilns"), _at(second, end))
        assert _text(view) == f"User said:\nkilns\n\nQube said:\n{text}"


def test_every_way_to_copy_gives_the_highlighted_text(view, monkeypatch) -> None:
    first, second = _bodies(view)[:2]
    clipboard = QApplication.clipboard()
    middle_click: list = []
    monkeypatch.setattr(type(clipboard), "supportsSelection", lambda _self: True)
    real = type(clipboard).setText
    monkeypatch.setattr(
        type(clipboard), "setText",
        lambda self, text, mode=QClipboard.Mode.Clipboard: middle_click.append(text)
        if mode == QClipboard.Mode.Selection else real(self, text, mode),
    )
    _press(first.viewport(), _at(first, "about"))
    _move(first.viewport(), _at(second, "link"))
    assert middle_click == []  # once, at the end: not with every move
    _release(first.viewport(), _at(second, "link"))
    expected = "User said:\nabout kilns\n\nQube said:\nIntro"
    assert middle_click == [expected]
    QTest.keyClick(first, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
    assert clipboard.text() == expected
    actions: list = []
    monkeypatch.setattr(QMenu, "exec", lambda menu, *_a: actions.extend(menu.actions()))
    clipboard.setText("old")
    second.contextMenuEvent(QContextMenuEvent(QContextMenuEvent.Reason.Mouse, QPoint(5, 5), QPoint(5, 5)))
    next(action for action in actions if action.text() == "Copy").trigger()
    assert clipboard.text() == expected


def test_a_drag_moves_nothing(view) -> None:
    before, bodies = _geometry(view), _bodies(view)
    _drag(bodies[0].viewport(), _at(bodies[0], "about"), _at(bodies[3], "bricks"), _at(bodies[1], "door"))
    QTest.qWait(30)
    assert _geometry(view) == before


def test_a_drag_from_a_link_does_not_open_it_and_a_click_does(view) -> None:
    bodies, opened = _bodies(view), []
    for body in (bodies[1], bodies[3]):
        body.anchorClicked.connect(opened.append)
    _drag(bodies[1].viewport(), _at(bodies[1], "ink"), _at(bodies[3], "ink"))
    assert view._transcript_selection.is_active() and opened == []
    _drag(bodies[1].viewport(), _at(bodies[1], "ink"))
    assert len(opened) == 1 and not view._transcript_selection.is_active()


def test_selected_text_is_left_to_qt(view) -> None:
    """Qt drags selected text as text, into the message field for example."""
    first, second = _bodies(view)[:2]
    first.selectAll()
    _press(first.viewport(), _at(first, "about"))
    assert view._transcript_drag._body() is None
    _release(first.viewport(), _at(first, "about"))


@pytest.mark.parametrize("is_user", [True, False])
def test_the_colour_is_the_same_inside_one_message(view, is_user) -> None:
    for _ in range(2):
        body = _bodies(view)[0 if is_user else 1]
        _wait_for(
            lambda: body.palette().color(QPalette.ColorRole.Highlight).name() == view._selection_highlight(is_user).name()
        )
        was_dark = view._theme().is_dark
        view.window()._toggle_theme()
        _wait_for(lambda: view._theme().is_dark != was_dark)
        QTest.qWait(300)  # the new theme fades in


# ---------------------------------------------------------------- from the empty space beside the messages


def _beside(view, where: QPoint):
    """The widget that the mouse would press there."""
    return view.childAt(view.mapFromGlobal(where)) or view


def _left_of(view, body, text: str) -> QPoint:
    return QPoint(view.scroll_area.viewport().mapToGlobal(QPoint(20, 0)).x(), _at(body, text).y())


def test_from_beside_a_question_down(view) -> None:
    first, second = _bodies(view)[:2]
    start = _left_of(view, first, "about")
    _drag(_beside(view, start), start, _at(second, "link"))
    assert _text(view) == "User said:\nQuestion 0 about kilns\n\nQube said:\nIntro"
    QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier)
    assert QApplication.clipboard().text() == _text(view)


def test_from_the_right_edge_up(view) -> None:
    host = view._transcript_column_host
    _first, second, third = _bodies(view)[:3]
    start = QPoint(host.mapToGlobal(QPoint(host.width() - 2, 0)).x(), _at(third, "about").y())
    _drag(_beside(view, start), start, _at(second, "ends"))
    assert _text(view) == "Qube said:\nends.\n\nUser said:\nQuestion 2 about kilns"


def test_from_the_margin_left_of_the_column(view) -> None:
    first, second = _bodies(view)[:2]
    edge = view.chat_stage.mapToGlobal(QPoint(2, 0)).x()
    assert edge < view._transcript_column_host.mapToGlobal(QPoint(0, 0)).x()
    start = QPoint(edge, _at(first, "about").y())
    _drag(_beside(view, start), start, _at(second, "link"))
    assert _text(view) == "User said:\nQuestion 0 about kilns\n\nQube said:\nIntro"


def test_from_between_two_messages_only_what_the_pointer_passes(view) -> None:
    first, second = _bodies(view)[:2]
    start = first.viewport().mapToGlobal(QPoint(10, first.height() + 25))
    _drag(_beside(view, start), start, _at(second, "link"))
    assert _text(view) == "Intro"
    _drag(_beside(view, start), start, _at(first, "kilns"))
    assert _text(view) == "kilns"


def test_a_click_beside_the_messages_stays_a_click(view) -> None:
    first, second = _bodies(view)[:2]
    _drag(first.viewport(), _at(first, "about"), _at(second, "text"))
    view.text_input.setFocus()
    start = _left_of(view, first, "about")
    _drag(_beside(view, start), start, start + QPoint(2, 1))  # a hand is never quite still
    assert not view._transcript_selection.is_active()
    assert QApplication.focusWidget() is view.text_input


def test_a_drag_from_outside_the_chat_selects_nothing(view) -> None:
    target, stage = _at(_bodies(view)[1], "text"), view.chat_stage
    for outside in (stage.mapToGlobal(QPoint(2, stage.height() - 3)), stage.mapToGlobal(QPoint(2, 2)), view.mapToGlobal(QPoint(2, 300))):
        _drag(view, outside, target)
        assert not view._transcript_selection.is_active()


def test_a_drag_beside_the_messages_never_moves_the_window(view, monkeypatch) -> None:
    """The main window moves with a drag of its top bar, and asks Qt whether the mouse is over that."""
    monkeypatch.setattr(view.window().top_bar, "underMouse", lambda: True)
    first, second = _bodies(view)[:2]
    place, start = view.window().pos(), _left_of(view, first, "about")
    _drag(_beside(view, start), start, _at(second, "link"))
    assert view.window().pos() == place


def test_an_empty_chat_has_nothing_to_drag_over(view) -> None:
    view._clear_transcript()
    start = view._transcript_column_host.mapToGlobal(QPoint(30, 30))
    _drag(_beside(view, start), start, start + QPoint(50, 90))
    assert not view._transcript_selection.is_active() and not view._transcript_drag._dragging


# ---------------------------------------------------------------- at the edges, and beside a live reply


@pytest.mark.parametrize("y, step", [(0, 0), (500, 0), (501, 2), (600, 17), (5000, 45), (-1, -2), (-100, -17), (-5000, -45)])
def test_the_chat_scrolls_faster_further_out(y, step) -> None:
    assert scroll_step(y, 500) == step


@pytest.mark.parametrize("beside", [False, True])
def test_past_an_edge_the_chat_scrolls_and_the_selection_goes_on(view, beside, monkeypatch) -> None:
    monkeypatch.setattr(QApplication, "mouseButtons", staticmethod(lambda: _LEFT))  # a sent event doesn't set it
    _open(view, "long")
    area, reply = view.scroll_area.viewport(), _bodies(view)[1]
    if beside:
        start = _left_of(view, _bodies(view)[0], "Why")
        widget = _beside(view, start)
    else:
        _bar(view).setValue(200)
        QTest.qWait(20)
        assert not view._pinned_question.isHidden()
        start, widget = area.mapToGlobal(QPoint(120, 100)), reply.viewport()
    above = _bar(view).value()
    _press(widget, start)
    _move(widget, area.mapToGlobal(QPoint(120, area.height() + 40)))
    _wait_for(
        lambda: _bar(view).value() > above + 30
        and len(_text(view) if beside else reply.textCursor().selectedText()) > 500
    )
    assert view._pinned_question.isHidden()
    _move(widget, area.mapToGlobal(QPoint(120, area.height() + 400)))
    _wait_for(lambda: _bar(view).value() == _bar(view).maximum())
    assert _text(view).endswith("It gets very warm.\n\nUser said:\nThanks")
    _move(widget, area.mapToGlobal(QPoint(120, -400)))
    _wait_for(lambda: _bar(view).value() == 0)
    if beside:
        assert _text(view) == ""  # back where it began
    else:
        assert _text(view).startswith("User said:\nWhy is it hot?\n\nQube said:\nIt gets")
    _release(widget, area.mapToGlobal(QPoint(120, -400)))
    _bar(view).setValue(200)
    QTest.qWait(60)
    assert _bar(view).value() == 200 and not view._pinned_question.isHidden()


@pytest.fixture
def live(view, monkeypatch):
    monkeypatch.setattr(view, "_llm_in_progress", True)
    view.log_user_message("Tell me more", pending_assistant=True)
    _write(view)
    assert _bar(view).value() == _bar(view).maximum()
    return view


def _write(view) -> None:
    for _ in range(6):
        view.log_agent_token("It gets warm and warmer. " * 8)
        view._flush_coalesced_agent_markdown()
        QTest.qWait(5)


def test_a_live_reply_is_left_out_and_does_not_pull_the_chat_away(live) -> None:
    earlier, question, reply = _bodies(live)[-3:]
    _press(earlier.viewport(), _at(earlier, "Yes"))
    _move(earlier.viewport(), _at(reply, "warmer"))
    place, text = _bar(live).value(), "Qube said:\nYes.\n\nUser said:\nTell me more"
    assert _text(live) == text
    _write(live)
    assert _bar(live).value() == place and _text(live) == text
    _release(earlier.viewport(), _at(question, "more"))
    _write(live)
    assert _bar(live).value() == place and live._transcript_selection.is_active()
    _bar(live).setValue(_bar(live).maximum())
    _write(live)
    assert _bar(live).value() == _bar(live).maximum()


def test_a_small_drag_at_the_end_goes_on_following(live) -> None:
    earlier = _bodies(live)[-3]
    _drag(earlier.viewport(), _at(earlier, "Yes"), _at(earlier, "Yes", end=True))
    _write(live)
    assert _bar(live).value() == _bar(live).maximum()


def test_another_chat_during_a_drag_opens_at_its_end(view) -> None:
    first, second = _bodies(view)[:2]
    _press(first.viewport(), _at(first, "about"))
    _move(first.viewport(), _at(second, "text"))
    view._open_session("long")
    _settle(view, longer_than=1000)
    assert not view._transcript_selection.is_active()
    assert _bar(view).value() == _bar(view).maximum()


# ---------------------------------------------------------------- the text of a part


def test_any_part_of_a_document_is_a_part_of_its_text(_qube_app) -> None:
    document = QTextDocument()
    document.setMarkdown("One two.\n\n- three\n- four\n\nFive\n")
    whole = document_text(document)
    for start in range(document.characterCount()):
        assert whole.endswith(document_text(document, start)), start
        assert whole.startswith(document_text(document, 0, start)), start
