"""The layout of the chat's rows: a row keeps its height while another one grows."""

from __future__ import annotations

from PyQt6.QtCore import QRect
from PyQt6.QtWidgets import QVBoxLayout


class TranscriptRowsLayout(QVBoxLayout):
    """Places the rows at the height they need, also while their container is still too short.

    When a reply gets a new line, Qt lays out the rows before the scroll area makes the container
    taller. QVBoxLayout takes what is missing from the tallest rows, and that can be painted: the
    text below them jumps up and back with every new line.
    """

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802 (Qt)
        needed = self.heightForWidth(rect.width()) if self.hasHeightForWidth() else self.minimumSize().height()
        if needed > rect.height():
            rect = QRect(rect.x(), rect.y(), rect.width(), needed)
        super().setGeometry(rect)
