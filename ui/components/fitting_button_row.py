"""A row of buttons that stays readable where there is little room, such as above the message field with both side panels open."""
from __future__ import annotations

from collections.abc import Sequence

from PyQt6.QtCore import QEvent, Qt
from PyQt6.QtWidgets import QHBoxLayout, QPushButton, QSizePolicy, QWidget

_WIDE, _CLOSE = 8, 4  # between two buttons


class FittingButtonRow(QWidget):
    """Too narrow, the buttons move closer together; then those with a shorter name take it."""

    def __init__(self, buttons: Sequence[QPushButton], short_names: dict[QPushButton, str]) -> None:
        super().__init__()
        self._buttons = list(buttons)
        self._names = {button: (button.text(), short) for button, short in short_names.items()}
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(_WIDE)
        self._layout.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self._layout.setSizeConstraint(QHBoxLayout.SizeConstraint.SetNoConstraint)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        for button in self._buttons:
            self._layout.addWidget(button)
        for button, (full, _short) in self._names.items():
            button.setAccessibleName(full)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._fit()

    def event(self, event: QEvent) -> bool:
        if event.type() == QEvent.Type.LayoutRequest:  # a button came, went or changed its font
            self._fit()
        return super().event(event)

    def _fit(self) -> None:
        shown = [button for button in self._buttons if not button.isHidden()]
        gaps = max(0, len(shown) - 1)
        full = sum(self._width(button, 0) for button in shown)
        self._layout.setSpacing(_WIDE if full + gaps * _WIDE <= self.width() else _CLOSE)
        which = 0 if full + gaps * _CLOSE <= self.width() else 1
        for button, names in self._names.items():
            if button.text() != names[which]:
                button.setText(names[which])

    def _width(self, button: QPushButton, which: int) -> int:
        """What the button needs with that name, whichever it has now."""
        width = button.sizeHint().width()
        if button in self._names:
            metrics = button.fontMetrics()
            width += metrics.horizontalAdvance(self._names[button][which]) - metrics.horizontalAdvance(button.text())
        return width
