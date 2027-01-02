"""Keeps a question in view while its answer is read.

A card laid over the top of the chat shows the first two lines of the question whose
answer is on screen, once the question itself has scrolled away. It is a child of the
scroll area's viewport and no part of any layout: showing it moves nothing.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from PyQt6.QtCore import QEvent, QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen, QTextLayout, QTextOption
from PyQt6.QtWidgets import QScrollArea, QSlider, QWidget

from core.theme.color_utils import contrast_ratio
from core.theme.tokens import ResolvedTheme

# A jump to a question stops this far above it (``compute_scroll_target_for_waypoint_y``).
# What is left of the card before it by then is only a strip: it goes.
STRIP_PX = 24

_MAX_LINES = 2
_MAX_CHARS = 1000  # far more than two lines hold, at any width
_PADDING_X = 16
_PADDING_Y = 8
_RADIUS = 10.0

Span = tuple[int, int]  # top and bottom of a question in the chat


def question_to_pin(scroll_top: int, questions: Sequence[Span]) -> int | None:
    """The question whose answer is at the top of the screen, if all of the question is above it."""
    above = None
    for index, (top, bottom) in enumerate(questions):
        if top > scroll_top:
            break
        above = index if bottom <= scroll_top else None
    return above


def card_offset(scroll_top: int, next_top: int | None, height: int) -> int | None:
    """The card's place: 0, or less while the next question pushes it out. None: only a strip is left."""
    if next_top is None:
        return 0
    room = next_top - scroll_top
    return None if room <= STRIP_PX else min(0, room - height)


def fit_lines(text: str, font: QFont, width: int) -> list[str]:
    """The text in at most two lines, ending in "…" when there is more of it."""
    text = " ".join(text.split())
    if not text:
        return []
    shown = text[:_MAX_CHARS]
    layout = QTextLayout(shown, font)
    option = QTextOption()
    option.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
    layout.setTextOption(option)
    starts: list[int] = []
    layout.beginLayout()
    while len(starts) <= _MAX_LINES:
        line = layout.createLine()
        if not line.isValid():
            break
        line.setLineWidth(max(1, width))
        starts.append(line.textStart())
    layout.endLayout()
    lines = [shown[a:b].strip() for a, b in zip(starts, [*starts[1:], len(shown)])]
    if len(starts) <= _MAX_LINES and len(shown) == len(text):
        return lines
    rest = shown[starts[min(len(starts), _MAX_LINES) - 1] :]
    last = QFontMetrics(font).elidedText(rest + "…", Qt.TextElideMode.ElideRight, max(1, width))
    return [*lines[: _MAX_LINES - 1], last]


class PinnedQuestionCard(QWidget):
    """The card. ``follow`` shows, places and hides it for a scroll position."""

    clicked = pyqtSignal(int)  # the question's index

    def __init__(self, scroll_area: QScrollArea) -> None:
        super().__init__(scroll_area.viewport())
        self.setObjectName("PinnedQuestionCard")
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Go to this question")
        self._scroll_area = scroll_area
        self._spans: list[Span] = []
        self._texts: list[str] = []
        self._index: int | None = None
        self._lines: list[str] = []
        self._pressed = False
        self._put_away = False
        self._background = self._text = self._border = self._hover = QColor()
        self.hide()
        scroll_area.viewport().installEventFilter(self)
        scroll_area.verticalScrollBar().actionTriggered.connect(self._shorten_page_step)

    # -- which question, and where ----------------------------------------- #

    def follow(self, questions: Sequence[Span], texts: Sequence[str]) -> None:
        """The questions of the chat, from top to bottom, as they lie now."""
        self._spans, self._texts = list(questions), list(texts)
        self._place()

    def put_away(self, away: bool) -> None:
        """Out of the way while text is being selected."""
        self._put_away = away
        self._place()

    def _place(self) -> None:
        scroll_top = self._scroll_area.verticalScrollBar().value()
        index = question_to_pin(scroll_top, self._spans)
        lines = self._lines_for(index)
        height = self._height(lines)
        offset = None
        if index is not None and lines and not self._put_away:
            next_top = self._spans[index + 1][0] if index + 1 < len(self._spans) else None
            offset = card_offset(scroll_top, next_top, height)
        if offset is None:
            self._index = None
            self.hide()
            return
        if (index, lines) != (self._index, self._lines):
            self._index, self._lines = index, lines
            self.setAccessibleName("Question: " + " ".join(lines))
            self.update()
        self.setGeometry(0, offset, self._scroll_area.viewport().width(), height)
        if self.isHidden():
            self.raise_()
            self.show()

    def _lines_for(self, index: int | None) -> list[str]:
        if index is None:
            return []
        return fit_lines(self._texts[index], self.font(), self._scroll_area.viewport().width() - 2 * _PADDING_X)

    def _height(self, lines: list[str]) -> int:
        return math.ceil(len(lines) * self.fontMetrics().lineSpacing()) + 2 * _PADDING_Y

    def _shorten_page_step(self, action: int) -> None:
        """Page Down or a click beside the scrollbar's handle: keep the lines under the card in reach."""
        bar = self._scroll_area.verticalScrollBar()
        here, there = bar.value(), bar.sliderPosition()
        if action == QSlider.SliderAction.SliderPageStepAdd.value:
            covered = self._height(lines) if (lines := self._lines_for(question_to_pin(there, self._spans))) else 0
            bar.setSliderPosition(max(here, min(there, here + bar.pageStep() - covered)))
        elif action == QSlider.SliderAction.SliderPageStepSub.value and not self.isHidden():
            bar.setSliderPosition(min(here, max(there, here - bar.pageStep() + self.geometry().bottom() + 1)))

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 (Qt)
        if event.type() == QEvent.Type.Resize and not self.isHidden():
            self._place()
        return super().eventFilter(watched, event)

    # -- looks --------------------------------------------------------------- #

    def apply_style(self, theme: ResolvedTheme, *, font: QFont, high_contrast: bool) -> None:
        faint = contrast_ratio(theme.text_primary, theme.surface_elevated) < 4.5
        self._background = theme.qcolor(theme.background if high_contrast or faint else theme.surface_elevated)
        self._background.setAlpha(255)  # the answer passes behind it
        self._text = theme.qcolor(theme.text_primary)
        self._border = theme.qcolor(theme.text_primary if high_contrast else theme.border)
        self._hover = theme.qcolor(theme.accent)
        self.setFont(font)
        self._place()
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(self._background)  # up to the edge: a theme's border can be see-through
        painter.drawRoundedRect(QRectF(self.rect()), _RADIUS, _RADIUS)
        painter.setPen(QPen(self._hover if self.underMouse() else self._border, 1.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), _RADIUS, _RADIUS)
        painter.setPen(self._text)
        metrics = self.fontMetrics()
        for number, line in enumerate(self._lines):
            painter.drawText(QPointF(_PADDING_X, _PADDING_Y + metrics.ascent() + number * metrics.lineSpacing()), line)

    def enterEvent(self, event) -> None:  # noqa: N802 (Qt)
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802 (Qt)
        self.update()
        super().leaveEvent(event)

    # -- click ----------------------------------------------------------------- #

    def mousePressEvent(self, event) -> None:  # noqa: N802 (Qt)
        self._pressed = event.button() == Qt.MouseButton.LeftButton
        event.setAccepted(self._pressed)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 (Qt)
        pressed, self._pressed = self._pressed, False
        if pressed and self._index is not None and self.rect().contains(event.position().toPoint()):
            self.clicked.emit(self._index)
