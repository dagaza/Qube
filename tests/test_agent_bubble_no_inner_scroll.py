"""An assistant bubble never scrolls inside itself; the transcript is the only scroller.

The bubble is sized to its last line of text, a few px shorter than its document
(the document height adds the last line's extra line spacing). Without a guard Qt
gives the hidden scrollbar that difference as a range, and the wheel, or
End/PageDown in a clicked bubble, nudge the text up inside the bubble.
"""

from __future__ import annotations

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QFont, QKeyEvent, QTextCursor, QWheelEvent
from PyQt6.QtWidgets import QApplication, QVBoxLayout, QWidget

from ui.views.conversations_view import AgentMessageLabel

_REPLY = (
    "Paragraph one with a few words.\n\n"
    "Paragraph two ends the reply and is long enough to wrap " + "onto more lines " * 8
)
_ENDS_WITH_LIST = "Intro line.\n\n- one\n- two\n- three"


def _settle() -> None:
    for _ in range(5):
        QApplication.processEvents()


def _bubble(markdown: str, *, line_height_percent: int, streaming: bool = False):
    host = QWidget()
    host.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    lay = QVBoxLayout(host)
    lay.setContentsMargins(0, 0, 0, 0)
    label = AgentMessageLabel()
    font = QFont()
    font.setPointSize(11)
    label.setFont(font)
    lay.addWidget(label)
    lay.addStretch(1)
    host.resize(560, 800)
    host.show()
    label.set_agent_markdown(
        markdown,
        is_dark=True,
        line_height_percent=line_height_percent,
        streaming=streaming,
    )
    _settle()
    return host, label


def _document_overflows_viewport(label: AgentMessageLabel) -> bool:
    doc_h = label.document().documentLayout().documentSize().height()
    return doc_h > label.viewport().height()


def _wheel(label: AgentMessageLabel, dy: int) -> bool:
    vp = label.viewport()
    event = QWheelEvent(
        QPointF(10, 10),
        QPointF(vp.mapToGlobal(QPoint(10, 10))),
        QPoint(0, 0),
        QPoint(0, dy),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(vp, event)
    _settle()
    return event.isAccepted()


@pytest.mark.parametrize("line_height_percent", [125, 145, 165])
@pytest.mark.parametrize("markdown", [_REPLY, _ENDS_WITH_LIST])
def test_finished_bubble_has_no_hidden_scroll_range(
    _qube_app, markdown: str, line_height_percent: int
) -> None:
    host, label = _bubble(markdown, line_height_percent=line_height_percent)
    try:
        # The tight sizing that causes the overflow stays as it was.
        assert _document_overflows_viewport(label)
        bar = label.verticalScrollBar()
        assert (bar.minimum(), bar.maximum()) == (0, 0)
    finally:
        host.close()


def test_wheel_over_bubble_passes_to_transcript(_qube_app) -> None:
    host, label = _bubble(_REPLY, line_height_percent=145)
    try:
        bar = label.verticalScrollBar()
        for dy in (-120, -120, 120, 120):
            # Not accepted: Qt hands the wheel event on to the transcript.
            assert _wheel(label, dy) is False
            assert bar.value() == 0
    finally:
        host.close()


@pytest.mark.parametrize(
    "key",
    [Qt.Key.Key_End, Qt.Key.Key_PageDown, Qt.Key.Key_Space, Qt.Key.Key_Down],
)
def test_keys_in_focused_bubble_do_not_shift_text(_qube_app, key) -> None:
    host, label = _bubble(_REPLY, line_height_percent=145)
    try:
        label.setFocus()
        QApplication.sendEvent(
            label, QKeyEvent(QEvent.Type.KeyPress, key, Qt.KeyboardModifier.NoModifier)
        )
        _settle()
        assert label.verticalScrollBar().value() == 0
    finally:
        host.close()


def test_selection_works_without_shifting_text(_qube_app) -> None:
    host, label = _bubble(_REPLY, line_height_percent=145)
    try:
        label.selectAll()
        _settle()
        assert label.textCursor().hasSelection()
        assert label.verticalScrollBar().value() == 0

        cursor = label.textCursor()
        cursor.setPosition(0)
        cursor.setPosition(len("Paragraph one"), QTextCursor.MoveMode.KeepAnchor)
        label.setTextCursor(cursor)
        _settle()
        assert label.textCursor().selectedText() == "Paragraph one"
        assert label.verticalScrollBar().value() == 0
    finally:
        host.close()


def test_range_stays_zero_from_streaming_to_finished_and_on_resize(_qube_app) -> None:
    host, label = _bubble(_REPLY, line_height_percent=145, streaming=True)
    try:
        bar = label.verticalScrollBar()
        assert bar.maximum() == 0
        label.set_agent_markdown(_REPLY, is_dark=True, line_height_percent=145)
        _settle()
        assert bar.maximum() == 0
        host.resize(420, 800)
        _settle()
        assert _document_overflows_viewport(label)
        assert bar.maximum() == 0
    finally:
        host.close()
