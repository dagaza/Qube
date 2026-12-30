"""A short cross-fade between the light and the dark look of a window."""

from __future__ import annotations

from collections.abc import Callable

from PyQt6 import sip
from PyQt6.QtCore import QEasingCurve, QObject, QTimer, QVariantAnimation, Qt
from PyQt6.QtGui import QPainter, QPixmap
from PyQt6.QtWidgets import QWidget

FADE_MS = 150
# How long the old picture stays while the new one is still being made
# (a wallpaper is built on a worker thread).
WAIT_MAX_MS = 250
_WAIT_STEP_MS = 10


class _FadePicture(QWidget):
    """Covers the window with the old picture, on its way to the new one."""

    def __init__(self, window: QWidget, old: QPixmap) -> None:
        super().__init__(window)
        self.setObjectName("ThemeCrossfade")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.old = old
        self.new: QPixmap | None = None
        self.progress = 0.0
        self.setGeometry(window.rect())

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        # Replace, don't blend: the window's rounded corners are see-through.
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        painter.drawPixmap(0, 0, self.old if self.new is None else self.new)
        if self.new is not None:
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
            painter.setOpacity(1.0 - self.progress)
            painter.drawPixmap(0, 0, self.old)
        painter.end()


class ThemeCrossfade(QObject):
    """``capture()`` before the theme changes, ``start()`` after it.

    Both looks are pictures, so a frame costs two blits and no widget repaints.
    The window below works as usual meanwhile: the fade takes no clicks, no
    keys and no focus.
    """

    def __init__(
        self,
        window: QWidget,
        *,
        is_ready: Callable[[], bool] = lambda: True,
        reduced_motion: Callable[[], bool] = lambda: False,
    ) -> None:
        super().__init__(window)
        self._window = window
        self._is_ready = is_ready
        self._reduced_motion = reduced_motion
        self._old: QPixmap | None = None
        self._cover: _FadePicture | None = None
        self._waited_ms = 0
        self._wait = QTimer(self)
        self._wait.setInterval(_WAIT_STEP_MS)
        self._wait.timeout.connect(self._fade_when_ready)
        self._animation = QVariantAnimation(self)
        self._animation.setDuration(FADE_MS)
        self._animation.setStartValue(0.0)
        self._animation.setEndValue(1.0)
        self._animation.setEasingCurve(QEasingCurve.Type.InOutQuad)
        self._animation.valueChanged.connect(self._on_progress)
        self._animation.finished.connect(self.stop)

    def is_running(self) -> bool:
        return self._cover is not None

    def capture(self) -> None:
        """Keep the picture on screen now; mid-fade that is the half-faded one."""
        window = self._window
        self._old = None
        if window.isVisible() and not window.isMinimized() and not self._reduced_motion():
            self._old = window.grab()
        self.stop()

    def start(self) -> None:
        """Fade from the captured picture to the window as it looks now."""
        old, self._old = self._old, None
        self.stop()
        if old is None or old.isNull() or not self._window.isVisible():
            return
        self._cover = _FadePicture(self._window, old)
        self._cover.show()
        self._cover.raise_()
        self._waited_ms = 0
        self._wait.start()

    def stop(self) -> None:
        """Show the window itself, at once."""
        self._wait.stop()
        cover, self._cover = self._cover, None
        self._animation.stop()
        if cover is not None and not sip.isdeleted(cover):
            cover.hide()
            cover.deleteLater()

    def _window_was_resized(self) -> bool:
        return self._cover is None or self._cover.size() != self._window.size()

    def _fade_when_ready(self) -> None:
        if self._window_was_resized():
            self.stop()
            return
        self._waited_ms += _WAIT_STEP_MS
        if self._waited_ms < WAIT_MAX_MS and not self._is_ready():
            return
        self._wait.stop()
        cover = self._cover
        cover.hide()  # out of the picture; the screen isn't painted before show()
        cover.new = self._window.grab()
        cover.show()
        cover.raise_()
        self._animation.start()

    def _on_progress(self, value) -> None:
        if self._cover is None:
            return
        if self._window_was_resized():
            self.stop()
            return
        self._cover.progress = float(value)
        self._cover.update()
