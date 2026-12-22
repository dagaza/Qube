"""The capped text editor and the notes under it, for the Custom instructions card and the Your skills dialog
(user-instructions plan §5.11, U4a, U4b, U11a; UD68)."""

from __future__ import annotations

import unicodedata

from PyQt6.QtCore import QMimeData, QSize, pyqtSignal
from PyQt6.QtGui import QFocusEvent, QInputMethodEvent, QKeyEvent, QResizeEvent
from PyQt6.QtWidgets import QLabel, QPlainTextEdit, QWidget

from core.user_instructions.store import normalize_body
from core.user_instructions.types import MAX_BODY_CHARS


def instructions_length(text: str) -> int:
    """The length the counter shows and the cap applies to: the text as the store will save it."""
    return len(normalize_body(text))


def _is_typed_text(text: str) -> bool:
    """True when a key press inserts this text, rather than editing or moving (Backspace, Ctrl+A …)."""
    return bool(text) and all(
        ch in "\r\n\t" or unicodedata.category(ch) not in ("Cc", "Cf", "Cs", "Co", "Cn") for ch in text
    )


class InstructionsEditor(QPlainTextEdit):
    """A text editor that never grows its text past the cap (UD68).

    Typing past the cap is blocked; a paste inserts what fits. A text already over the cap, as a stored one can be,
    may still be edited, as long as an edit doesn't make it longer.
    """

    insert_blocked = pyqtSignal()
    paste_truncated = pyqtSignal(int)  # how many characters of the paste were inserted
    focus_left = pyqtSignal()

    def __init__(self, cap: int = MAX_BODY_CHARS, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._cap = cap

    @property
    def cap(self) -> int:
        return self._cap

    def _lengths_with(self, inserted: str) -> tuple[int, int]:
        """The length now, and after ``inserted`` replaces the selection."""
        text = self.toPlainText()
        cursor = self.textCursor()
        start, end = cursor.selectionStart(), cursor.selectionEnd()
        return instructions_length(text), instructions_length(text[:start] + inserted + text[end:])

    def _allows(self, inserted: str) -> bool:
        before, after = self._lengths_with(inserted)
        return after <= self._cap or after <= before

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 (Qt)
        text = event.text()
        if _is_typed_text(text) and not self._allows(text.replace("\r", "\n")):
            event.accept()
            self.insert_blocked.emit()
            return
        super().keyPressEvent(event)

    def inputMethodEvent(self, event: QInputMethodEvent) -> None:  # noqa: N802 (Qt)
        commit = event.commitString()
        if commit and not self._allows(commit):
            event.setCommitString("")
            self.insert_blocked.emit()
        super().inputMethodEvent(event)

    def insertFromMimeData(self, source: QMimeData) -> None:  # noqa: N802 (Qt)
        """Paste and drop: insert what fits, as one step that Undo takes back."""
        if source is None or not source.hasText():
            super().insertFromMimeData(source)
            return
        pasted = source.text()
        if self._allows(pasted):
            super().insertFromMimeData(source)
            return
        low, high = 0, len(pasted)
        while low < high:  # the longest start of the paste that fits
            mid = (low + high + 1) // 2
            if self._lengths_with(pasted[:mid])[1] <= self._cap:
                low = mid
            else:
                high = mid - 1
        if low == 0:
            self.insert_blocked.emit()
            return
        self.textCursor().insertText(pasted[:low])
        self.ensureCursorVisible()
        self.paste_truncated.emit(instructions_length(pasted[:low]))

    def focusOutEvent(self, event: QFocusEvent) -> None:  # noqa: N802 (Qt)
        super().focusOutEvent(event)
        self.focus_left.emit()


class NoticeLabel(QLabel):
    """A wrapped notice whose height follows its width.

    The settings form sizes a row by its widget's size hint, and a wrapped QLabel's hint guesses a narrower width,
    so each notice would get a spare line.
    """

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt)
        hint = super().sizeHint()
        if self.wordWrap() and self.width() > 0:
            hint.setHeight(self.heightForWidth(self.width()))
        return hint

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 (Qt)
        super().resizeEvent(event)
        if event.oldSize().width() != event.size().width():
            self.updateGeometry()
