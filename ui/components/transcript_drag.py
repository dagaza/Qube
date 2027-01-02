"""Selecting with the mouse across the messages of the chat.

A drag can begin on a message's text, or in the empty space beside the messages. The
widget in which it began gets every move of the mouse until the button is let go.

On text, Qt selects while only that message is concerned. As soon as another message
is, ``TranscriptSelection`` takes over, and gives back when the pointer returns. A drag
from the empty space is ``TranscriptSelection``'s from the start, and begins at the
text nearest to it.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Iterable

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QObject, QPoint, QPointF, Qt, QTimer
from PyQt6.QtGui import QMouseEvent, QTextCursor
from PyQt6.QtWidgets import QApplication, QScrollArea

from ui.components.transcript_selection import MessageBody, TranscriptSelection, last_position

_TICK_MS = 16
_SLOWEST = 2.0  # px per tick, just past the edge
_FASTEST = 45.0
_FASTER_PER_PX = 0.15


def scroll_step(y: int, height: int) -> int:
    """How far to scroll in one tick for a pointer at ``y`` of an area this high. 0 inside it."""
    outside = y if y < 0 else max(0, y - height)
    if not outside:
        return 0
    step = min(_FASTEST, _SLOWEST + abs(outside) * _FASTER_PER_PX)
    return round(step if outside > 0 else -step)


class TranscriptDrag(QObject):
    """``messages`` gives the chat's messages as ``TranscriptSelection`` gets them.
    ``on_dragging`` hears True when a drag begins, and False when it ends."""

    def __init__(
        self,
        scroll_area: QScrollArea,
        selection: TranscriptSelection,
        messages: Callable[[], Iterable[tuple[bool, MessageBody]]],
        on_dragging: Callable[[bool], None],
    ) -> None:
        super().__init__(scroll_area)
        self._scroll_area = scroll_area
        self._selection = selection
        self._messages = messages
        self._on_dragging = on_dragging
        self._origin: weakref.ref | None = None  # the message in which the selection begins
        self._from = self._to = 0  # its place there: one place, or a double-clicked word
        self._beside = False  # the press was in the empty space
        self._pressed_at = QPoint()
        self._pointer = QPoint()
        self._dragging = False
        self._taken_over = False
        self._timer = QTimer(self)
        self._timer.setInterval(_TICK_MS)
        self._timer.timeout.connect(self._scroll)

    # -- hooks for the message widgets -------------------------------------- #

    def pressed(self, body: MessageBody, event: QMouseEvent, *, double: bool = False) -> None:
        """After Qt handled the press. On selected text, Qt moves that text or keeps the selection."""
        self.cancel()
        cursor = body.textCursor()
        if event.button() != Qt.MouseButton.LeftButton or (cursor.hasSelection() and not double):
            return
        self._origin = weakref.ref(body)
        self._from, self._to = cursor.selectionStart(), cursor.selectionEnd()
        self._pressed_at = event.globalPosition().toPoint()

    def moved(self, body: MessageBody, event: QMouseEvent) -> bool:
        """True: Qt must not see this move."""
        if self._beside or self._body() is not body or not self._goes_on(event):
            return False
        return self._extend()

    def released(self, body: MessageBody, event: QMouseEvent) -> bool:
        """True: Qt must not see this release."""
        if self._beside or self._body() is not body or event.button() != Qt.MouseButton.LeftButton:
            return False
        taken_over = self._taken_over
        if taken_over:
            # Qt ends its part at a place without text, so that it can't take this for a click on a link.
            nowhere = QPointF(-100, -100)
            body.let_qt_release(
                QMouseEvent(
                    QEvent.Type.MouseButtonRelease, nowhere, event.globalPosition(),
                    event.button(), event.buttons(), event.modifiers(),
                )
            )
            self._selection.offer_for_middle_click()
        self.cancel()
        return taken_over

    # -- hooks for the empty space beside the messages ----------------------- #

    def pressed_beside(self, event: QMouseEvent) -> bool:
        """Nothing happens before the mouse moves: a click there stays a click.
        Each of these three returns True if the event was for the drag."""
        self.cancel()
        self._beside = event.button() == Qt.MouseButton.LeftButton
        self._pressed_at = event.globalPosition().toPoint()
        return self._beside

    def moved_beside(self, event: QMouseEvent) -> bool:
        if not self._beside:
            return False
        if self._goes_on(event):
            self._extend()
        return True

    def released_beside(self, event: QMouseEvent) -> bool:
        if not self._beside or event.button() != Qt.MouseButton.LeftButton:
            return False
        if self._selection.is_active():
            self._selection.offer_for_middle_click()
        self.cancel()
        return True

    # ------------------------------------------------------------------------ #

    def cancel(self) -> None:
        """The button was let go, or the chat changed. What is selected stays."""
        self._timer.stop()
        self._origin = None
        self._beside = self._taken_over = False
        if self._dragging:
            self._dragging = False
            self._on_dragging(False)

    def _body(self) -> MessageBody | None:
        body = self._origin() if self._origin is not None else None
        return None if body is None or sip.isdeleted(body) else body

    def _goes_on(self, event: QMouseEvent) -> bool:
        """Follow the pointer. False: this is no drag (yet, or any more)."""
        if not event.buttons() & Qt.MouseButton.LeftButton:
            self.cancel()
            return False
        self._pointer = event.globalPosition().toPoint()
        if not self._dragging:
            if (self._pointer - self._pressed_at).manhattanLength() < QApplication.startDragDistance():
                return False
            if self._beside and not self._begin_beside():
                self.cancel()
                return False
            self._dragging = True
            self._on_dragging(True)
        viewport = self._scroll_area.viewport()
        if not scroll_step(viewport.mapFromGlobal(self._pointer).y(), viewport.height()):
            self._timer.stop()
        elif not self._timer.isActive():
            self._timer.start()
        return True

    def _begin_beside(self) -> bool:
        rows = list(self._messages())
        if not rows:
            return False
        index, place = self._place_of(self._pressed_at, rows)
        body = rows[index][1]
        self._origin = weakref.ref(body)
        self._from = self._to = place
        body.setFocus(Qt.FocusReason.MouseFocusReason)  # for Ctrl+C, as after a click on text
        return True

    def _scroll(self) -> None:
        body = self._body()
        if body is None or not QApplication.mouseButtons() & Qt.MouseButton.LeftButton:
            self.cancel()  # the release went elsewhere
            return
        viewport, bar = self._scroll_area.viewport(), self._scroll_area.verticalScrollBar()
        before = bar.value()
        bar.setValue(before + scroll_step(viewport.mapFromGlobal(self._pointer).y(), viewport.height()))
        if bar.value() != before and not self._extend():
            self._let_qt_move(body, self._in_message(self._pointer, body))

    # -- what the drag selects ------------------------------------------------- #

    def _extend(self) -> bool:
        """Select up to the pointer. False: that is within the first message, and Qt's to do."""
        rows, body = list(self._messages()), self._body()
        start = next((index for index, (_is_user, row) in enumerate(rows) if row is body), None)
        if start is None:
            return False
        end, place = self._place_of(self._pointer, rows)
        down = (end, place) >= (start, self._from)
        first = (start, self._from) if down else (end, place)
        last = (end, place) if down else (start, self._to)
        parts = [
            (
                *rows[index],
                first[1] if index == first[0] else 0,
                last[1] if index == last[0] else last_position(rows[index][1]),
            )
            for index in range(first[0], last[0] + 1)
        ]
        if self._beside:
            if not self._selection.select_parts(parts):
                self._selection.clear()
            return True
        if end != start and self._selection.select_parts(parts, more_than=body):
            if not self._taken_over:
                self._taken_over = True
                self._quiet_qt(body)
            return True
        if self._taken_over:
            self._taken_over = False
            self._selection.clear()
        return False

    def _place_of(self, pointer: QPoint, rows: list[tuple[bool, MessageBody]]) -> tuple[int, int]:
        """The message, and the place in its text. Between two messages: the end of the upper one."""
        found = (0, 0)
        for index, (_is_user, body) in enumerate(rows):
            at = self._in_message(pointer, body)
            if at.y() < 0:
                break
            if at.y() < body.viewport().height():
                return index, body.cursorForPosition(at).position()
            found = (index, last_position(body))
        return found

    def _in_message(self, pointer: QPoint, body: MessageBody) -> QPoint:
        """The pointer, held inside the visible part of the chat, in a message's coordinates."""
        viewport = self._scroll_area.viewport()
        at = viewport.mapFromGlobal(pointer)
        at.setY(max(0, min(viewport.height() - 1, at.y())))
        return body.viewport().mapFromGlobal(viewport.mapToGlobal(at))

    # -- Qt's own part ----------------------------------------------------------- #

    def _let_qt_move(self, body: MessageBody, place: QPoint) -> None:
        body.let_qt_move(
            QMouseEvent(
                QEvent.Type.MouseMove, QPointF(place), QPointF(body.viewport().mapToGlobal(place)),
                Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
            )
        )

    def _quiet_qt(self, body: MessageBody) -> None:
        """While the pointer is outside a message, a timer of Qt's selects in it again and again.
        A move to inside stops that. Its selection goes, but can go on from the same place."""
        self._let_qt_move(body, body.viewport().rect().center())
        cursor = QTextCursor(body.document())
        cursor.setPosition(self._from)
        body.setTextCursor(cursor)
