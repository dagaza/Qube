"""Select every message of the chat at once, and copy them with "User said:" / "Qube said:".

Each message stays its own widget. The selection is painted over them (Qt's extra
selections), so it changes no message's text, size or scroll position. Selecting
text inside one message is left to Qt.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Iterable

from PyQt6 import sip
from PyQt6.QtCore import QObject, Qt, pyqtSlot
from PyQt6.QtGui import (
    QClipboard,
    QColor,
    QKeyEvent,
    QKeySequence,
    QPalette,
    QTextBlock,
    QTextBlockFormat,
    QTextCharFormat,
    QTextCursor,
    QTextDocument,
    QTextListFormat,
)
from PyQt6.QtWidgets import QApplication, QPlainTextEdit, QTextEdit, QWidget

USER_SAID = "User said:"
QUBE_SAID = "Qube said:"

MessageBody = QPlainTextEdit | QTextEdit

_NUMBERED = frozenset(
    {
        QTextListFormat.Style.ListDecimal,
        QTextListFormat.Style.ListLowerAlpha,
        QTextListFormat.Style.ListUpperAlpha,
        QTextListFormat.Style.ListLowerRoman,
        QTextListFormat.Style.ListUpperRoman,
    }
)
_CHECKBOXES = {
    QTextBlockFormat.MarkerType.Checked: "[x]",
    QTextBlockFormat.MarkerType.Unchecked: "[ ]",
}


def _list_prefix(block: QTextBlock) -> str:
    """The number, bullet or checkbox Qt draws in front of a list item, but leaves out of its text."""
    items = block.textList()
    if items is None:
        return ""
    style = items.format()
    mark = _CHECKBOXES.get(block.blockFormat().marker())
    if mark is None:
        mark = items.itemText(block).strip() if style.style() in _NUMBERED else "-"
    return "   " * max(0, style.indent() - 1) + mark + " "


def document_text(document: QTextDocument) -> str:
    """Plain text as it reads on screen: lists keep their markers, a table row is one line with tabs."""
    lines: list[str] = []
    last_cell: tuple[int, int, int] | None = None  # table, row, column
    block = document.firstBlock()
    while block.isValid():
        text = _list_prefix(block) + block.text().replace("\u2028", "\n").replace("\u00a0", " ")
        cursor = QTextCursor(block)
        table = cursor.currentTable()
        cell = None
        if table is not None:
            at = table.cellAt(cursor)
            cell = (table.firstPosition(), at.row(), at.column())
        if cell is not None and last_cell is not None and cell[:2] == last_cell[:2]:
            lines[-1] += (" " if cell == last_cell else "\t") + text
        else:
            lines.append(text)
        last_cell = cell
        block = block.next()
    return "\n".join(lines).strip()


def message_text(body: MessageBody) -> str:
    """A user's message is plain text, and is copied as it was written."""
    if isinstance(body, QPlainTextEdit):
        return body.toPlainText().strip()
    return document_text(body.document())


def _paint_selected(body: MessageBody, colour: QColor) -> None:
    extra = QTextEdit.ExtraSelection()
    cursor = QTextCursor(body.document())
    cursor.select(QTextCursor.SelectionType.Document)
    extra.cursor = cursor
    look = QTextCharFormat()
    look.setBackground(colour)
    if isinstance(body, QTextEdit):
        # Qt draws a selected list number in the selection's own text colour; without one it is gone.
        look.setForeground(body.palette().brush(QPalette.ColorGroup.Active, QPalette.ColorRole.Text))
    extra.format = look
    body.setExtraSelections([extra])


def _drop_own_selection(body: MessageBody) -> None:
    cursor = body.textCursor()
    if cursor.hasSelection():
        cursor.clearSelection()
        body.setTextCursor(cursor)


class TranscriptSelection(QObject):
    """The selection over several messages. Empty most of the time.

    ``messages`` gives the chat's messages from top to bottom as (is_user, body).
    ``is_being_written`` tells which one is still changing; it is never selected.
    ``highlight`` gives the colour behind the text of a user's message, or of a reply.
    The rows are destroyed at once when the chat changes, so bodies are held weakly.
    """

    def __init__(
        self,
        messages: Callable[[], Iterable[tuple[bool, MessageBody]]],
        is_being_written: Callable[[MessageBody], bool],
        highlight: Callable[[bool], QColor],
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._messages = messages
        self._is_being_written = is_being_written
        self._highlight = highlight
        self._selected: list[tuple[bool, weakref.ref]] = []

    # -- state ---------------------------------------------------------- #

    def is_active(self) -> bool:
        return bool(self._selected)

    def can_select_all(self) -> bool:
        return len(self._selectable()) > 1

    def _selectable(self) -> list[tuple[bool, MessageBody]]:
        return [
            (is_user, body)
            for is_user, body in self._messages()
            if not self._is_being_written(body) and message_text(body)
        ]

    def _bodies(self) -> list[tuple[bool, MessageBody]]:
        found = ((is_user, ref()) for is_user, ref in self._selected)
        return [(is_user, body) for is_user, body in found if body is not None and not sip.isdeleted(body)]

    # -- select and clear ------------------------------------------------ #

    def select_all(self) -> bool:
        """Select the conversation. False with fewer than two messages: Qt's own selection does then."""
        self.clear()
        chosen = self._selectable()
        if len(chosen) < 2:
            return False
        for _is_user, body in self._messages():
            _drop_own_selection(body)
        for is_user, body in chosen:
            _paint_selected(body, self._highlight(is_user))
            # Queued: the message is in the middle of its own change when this arrives.
            body.document().contentsChanged.connect(self.clear, Qt.ConnectionType.QueuedConnection)
        self._selected = [(is_user, weakref.ref(body)) for is_user, body in chosen]
        QApplication.instance().focusChanged.connect(self._on_focus_changed)
        clipboard = QApplication.clipboard()
        if clipboard.supportsSelection():  # Linux: paste with the middle button
            clipboard.setText(self.text(), QClipboard.Mode.Selection)
        return True

    @pyqtSlot()
    def clear(self) -> None:
        if not self._selected:
            return
        bodies = self._bodies()
        self._selected = []
        QApplication.instance().focusChanged.disconnect(self._on_focus_changed)
        for _is_user, body in bodies:
            body.document().contentsChanged.disconnect(self.clear)
            body.setExtraSelections([])

    def _on_focus_changed(self, _old: QWidget | None, new: QWidget | None) -> None:
        """Ctrl+C now belongs to another part of Qube. None: another window, or a menu."""
        if new is not None and all(new is not body for _is_user, body in self._messages()):
            self.clear()

    # -- copy ------------------------------------------------------------ #

    def text(self) -> str:
        return "\n\n".join(
            f"{USER_SAID if is_user else QUBE_SAID}\n{message_text(body)}" for is_user, body in self._bodies()
        )

    def copy(self) -> None:
        text = self.text()
        if text:
            QApplication.clipboard().setText(text)

    # -- hooks for the message widgets ------------------------------------ #

    def handle_key(self, event: QKeyEvent) -> bool:
        """Ctrl+A, and Ctrl+C while the conversation is selected. False: the message handles the key."""
        if event.matches(QKeySequence.StandardKey.SelectAll):
            handled = self.select_all()
        elif self.is_active() and event.matches(QKeySequence.StandardKey.Copy):
            self.copy()
            handled = True
        else:
            return False
        if handled:
            event.accept()
        return handled

    def handle_press(self, button: Qt.MouseButton) -> None:
        """A left click drops the selection. The right button opens the menu that copies it."""
        if button == Qt.MouseButton.LeftButton:
            self.clear()
