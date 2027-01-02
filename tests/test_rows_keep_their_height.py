"""While a reply is written, the messages before it keep their height and place."""

from __future__ import annotations

import types

import pytest
from PyQt6.QtCore import QEvent, QObject
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QVBoxLayout, QWidget

from ui.components.transcript_rows_layout import TranscriptRowsLayout

_SENTENCE = "It gets very warm. "
_ROWS_PER_TURN = 3  # the question, the name above the reply, the reply


def _bar(view):
    return view.scroll_area.verticalScrollBar()


def _rows(view) -> list[QWidget]:
    return [view.transcript_layout.itemAt(i).widget() for i in range(view.transcript_layout.count())]


def _settle(view) -> None:
    """Wait until the chat stands still. In rounds: a busy machine needs longer for each."""
    last, calm = None, 0
    for _ in range(600):
        QTest.qWait(20)
        now = (_bar(view).value(), _bar(view).maximum(), [row.geometry().getRect() for row in _rows(view)])
        calm = calm + 1 if now == last else 0
        last = now
        if calm == 8:
            return
    raise AssertionError("the chat did not settle")


@pytest.fixture
def open_chat(module_main_window, monkeypatch):
    """Opens a chat with replies of these lengths (in sentences), and starts a new reply."""
    view = module_main_window.conversations_view
    for name in ("_sync_telemetry_session_egress", "_restore_session_sticky_file_chip"):
        monkeypatch.setattr(view, name, lambda *_a: None)
    monkeypatch.setattr(module_main_window, "_maybe_start_local_llm_onboarding", lambda: None)
    before = view.active_session_id

    def start(*lengths: int):
        history = []
        for number, length in enumerate(lengths):
            history.append({"id": f"q{number}", "role": "user", "content": "Thanks"})
            history.append({"id": f"a{number}", "role": "assistant", "content": _SENTENCE * length})
        db = types.SimpleNamespace(get_session_history=lambda _s: history, get_latest_message_id=lambda *_a, **_k: "")
        monkeypatch.setattr(view, "db", db)
        module_main_window.show()
        QApplication.processEvents()
        module_main_window.resize(1400, 900)
        view._open_session("chat")
        _settle(view)
        monkeypatch.setattr(view, "_llm_in_progress", True)
        view.log_user_message("Tell me more")
        view.log_agent_token("Well. ")
        view._flush_coalesced_agent_markdown()
        _settle(view)
        return view

    yield start
    view._clear_transcript()
    view.active_session_id = before
    module_main_window.hide()
    QApplication.processEvents()


class _Watch(QObject):
    """Every height a row gets, and where it is on the screen each time the chat is painted."""

    def __init__(self, view, rows) -> None:
        super().__init__()
        self._view, self._rows = view, rows
        self.heights = {number: {row.height()} for number, row in enumerate(rows)}
        self.places: set = set()
        self._watched = (*rows, view.transcript_container)
        for widget in self._watched:
            widget.installEventFilter(self)

    def stop(self) -> None:
        for widget in self._watched:
            widget.removeEventFilter(self)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802
        if event.type() == QEvent.Type.Resize and watched in self._rows:
            self.heights[self._rows.index(watched)].add(event.size().height())
        elif event.type() == QEvent.Type.Paint and watched is self._view.transcript_container:
            self.places.add(tuple(row.y() - _bar(self._view).value() for row in self._rows))
        return False


def _write(view, pieces: int = 20) -> None:
    for _ in range(pieces):
        view.log_agent_token("It gets very warm in there, and then warmer. " * 2)
        view._flush_coalesced_agent_markdown()
        QTest.qWait(5)


@pytest.mark.parametrize(
    ("lengths", "turn", "from_its_end"),
    [
        ((40, 400, 200), 2, None),  # below the longest reply
        ((40, 400, 200), 1, 300),  # at its end
        ((200, 400, 60), 0, None),  # above it
        ((200, 200, 200), 2, None),  # replies of the same length
    ],
)
def test_the_text_you_read_stands_still(open_chat, lengths, turn, from_its_end) -> None:
    view = open_chat(*lengths)
    rows = _rows(view)[:-1]  # all but the new reply
    reply = rows[turn * _ROWS_PER_TURN + 2]
    _bar(view).setValue(reply.y() + (60 if from_its_end is None else reply.height() - from_its_end))
    _settle(view)
    before, height = [row.geometry().getRect() for row in rows], view.transcript_container.height()
    watch = _Watch(view, rows)
    _write(view)
    _settle(view)
    watch.stop()
    assert all(len(heights) == 1 for heights in watch.heights.values()), watch.heights
    assert len(watch.places) == 1
    assert [row.geometry().getRect() for row in rows] == before
    assert view.transcript_container.height() > height + 200  # the new reply did grow


def test_at_the_end_the_new_reply_is_followed(open_chat) -> None:
    view = open_chat(40, 400, 60)
    watch = _Watch(view, _rows(view)[:-1])
    _write(view)
    _settle(view)
    watch.stop()
    assert all(len(heights) == 1 for heights in watch.heights.values()), watch.heights
    assert _bar(view).value() == _bar(view).maximum()


def test_the_chat_is_as_high_as_its_rows_when_the_reply_is_finished(open_chat) -> None:
    view = open_chat(40, 400, 60)
    _write(view)
    _settle(view)
    while_written = view.transcript_container.height()
    view._flush_agent_markdown_coalesce_immediate(finalize=True)
    _settle(view)
    container, layout = view.transcript_container, view.transcript_layout
    assert container.height() == layout.heightForWidth(container.width()) < while_written
    last = _rows(view)[-1]
    assert last.y() + last.height() == container.height()


# ---------------------------------------------------------------- the layout alone


class _Row(QWidget):
    """Like a row of the chat: its height follows from its width, and nothing else keeps it."""

    def __init__(self, height: int) -> None:
        super().__init__()
        self._height = height

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, _width: int) -> int:  # noqa: N802
        return self._height


@pytest.mark.parametrize(("layout_class", "tallest"), [(QVBoxLayout, 270), (TranscriptRowsLayout, 300)])
def test_a_container_that_is_too_short(_qube_app, layout_class, tallest) -> None:
    container = QWidget()
    layout = layout_class(container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(0)
    rows = [_Row(height) for height in (100, 300, 50)]
    for row in rows:
        layout.addWidget(row)
    layout.setGeometry(container.rect().adjusted(0, 0, 400 - container.width(), 420 - container.height()))
    assert [row.height() for row in rows] == [100, tallest, 50]


def test_a_container_with_room_to_spare_is_used_as_before(_qube_app) -> None:
    sizes = []
    for layout_class in (QVBoxLayout, TranscriptRowsLayout):
        container = QWidget()
        layout = layout_class(container)
        rows = [_Row(height) for height in (100, 300, 50)]
        for row in rows:
            layout.addWidget(row)
        layout.setGeometry(container.rect().adjusted(0, 0, 400 - container.width(), 900 - container.height()))
        sizes.append([row.geometry().getRect() for row in rows])
    assert sizes[0] == sizes[1]
