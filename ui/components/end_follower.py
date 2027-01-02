"""Keeps a scroll area at its end while its content grows, until the user scrolls away."""

from __future__ import annotations

from PyQt6.QtCore import QObject
from PyQt6.QtWidgets import QScrollBar


class EndFollower(QObject):
    """Remembers whether the user is at the end, and stays there when the range changes.

    The content gets its new height some time after it changed, often in several steps.
    A scroll to the end at a fixed moment can come too early, and a look at the distance
    to the end can take growing content for a user who scrolled away.
    """

    def __init__(self, bar: QScrollBar, *, tolerance: int) -> None:
        super().__init__(bar)
        self._bar = bar
        self._tolerance = tolerance
        self._following = True
        self._resume_when_folded = False
        self._cut_short = False
        self._held = False
        bar.valueChanged.connect(self._on_value_changed)
        bar.rangeChanged.connect(self._on_range_changed)

    @property
    def following(self) -> bool:
        return self._following

    def follow(self) -> None:
        """Go to the end, now and whenever it moves."""
        self._following = True
        self._resume_when_folded = False
        self._bar.setValue(self._bar.maximum())

    def hold(self, held: bool) -> None:
        """Stay put during a drag. Afterwards, go on if the user is still at the end."""
        self._held = held
        if self._following and not held:
            self._following = self._bar.maximum() - self._bar.value() <= self._tolerance

    def fold_toggled(self, opened: bool) -> None:
        """A block in the content opens: leave it in view. When it closes untouched, go on as before."""
        if opened:
            self._resume_when_folded, self._following = self._following, False
        elif self._resume_when_folded:
            self._resume_when_folded = False
            self._following = True

    def _on_value_changed(self, value: int) -> None:
        if self._cut_short:
            self._cut_short = False  # the content got shorter than the user's place: they didn't scroll
            return
        self._following = self._bar.maximum() - value <= self._tolerance
        self._resume_when_folded = False

    def _on_range_changed(self, _minimum: int, maximum: int) -> None:
        if self._following and not self._held:
            self._bar.setValue(maximum)
        else:
            self._cut_short = self._bar.value() > maximum  # Qt moves the value right after this
