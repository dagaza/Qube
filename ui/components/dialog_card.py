"""What every frameless dialog of Qube has around its content: a shadow, a dimmed window behind it and a focus ring.

A dialog is a transparent window with one ``QFrame``, the card, in it. The styles in ``core.theme.widget_styles``
(``PRESTIGE_DIALOG_CONTAINER`` and its like) give the card its colour and edge; :class:`DialogCard` does the rest.
"""

from __future__ import annotations

import ctypes
import ctypes.util
from functools import lru_cache
from weakref import WeakMethod

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QObject, QRect, QRectF, Qt
from PyQt6.QtGui import QColor, QGuiApplication, QPainter, QPainterPath, QPen, QRegion
from PyQt6.QtWidgets import QApplication, QDialog, QFrame, QPushButton, QWidget

from core.theme.tokens import ResolvedTheme
from core.theme.widget_styles import DIALOG_BUTTON_RADIUS, DIALOG_CARD_RADIUS, dialog_palette
from ui.components.modal_backdrop import ModalBackdrop, resolve_modal_backdrop_host

CARD_MARGIN = 32  # transparent, on each side of the card: room for the shadow
_SHADOW_DROP = 8  # the shadow lies this much lower than the card
_SHADOW_STEPS = 12
_RING_GAP = 2
_RING_WIDTH = 2


@lru_cache(maxsize=1)
def _windows_can_be_transparent() -> bool:
    """False on an X11 desktop without a compositor, where a transparent window is black. Everywhere else it works."""
    if QGuiApplication.platformName() != "xcb":
        return True
    try:
        x11 = ctypes.CDLL(ctypes.util.find_library("X11") or "libX11.so.6")
        x11.XOpenDisplay.restype = ctypes.c_void_p
        x11.XInternAtom.restype = x11.XGetSelectionOwner.restype = ctypes.c_ulong
        x11.XInternAtom.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
        x11.XGetSelectionOwner.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        x11.XDefaultScreen.argtypes = x11.XCloseDisplay.argtypes = [ctypes.c_void_p]
        display = x11.XOpenDisplay(None)
        if not display:
            return True
        try:
            atom = x11.XInternAtom(display, f"_NET_WM_CM_S{x11.XDefaultScreen(display)}".encode(), 0)
            return bool(x11.XGetSelectionOwner(display, atom))
        finally:
            x11.XCloseDisplay(display)
    except (OSError, AttributeError):
        return True


def window_margin() -> int:
    """The transparent margin around a dialog's card."""
    return CARD_MARGIN if _windows_can_be_transparent() else 0


class _Shadow(QWidget):
    """Painted under the card, and only where the card isn't. A ``QGraphicsDropShadowEffect`` would draw the whole card
    again for every change in it, each key typed in an editor included."""

    def __init__(self, dialog: QWidget, card: QWidget) -> None:
        super().__init__(dialog)
        self._card = card
        self._strength = 0.0
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.lower()

    def set_dark(self, is_dark: bool) -> None:
        self._strength = 0.5 if is_dark else 0.2
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 (Qt)
        card = self._card.geometry()
        inner = card.adjusted(DIALOG_CARD_RADIUS, DIALOG_CARD_RADIUS, -DIALOG_CARD_RADIUS, -DIALOG_CARD_RADIUS)
        outside = event.region().subtracted(QRegion(inner))
        if outside.isEmpty():
            return
        painter = QPainter(self)
        painter.setClipRegion(outside)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        reach = CARD_MARGIN - _SHADOW_DROP
        base = QRectF(card).translated(0, _SHADOW_DROP)
        for step in range(_SHADOW_STEPS):  # from the outermost, faintest edge inwards
            closeness = (step + 1) / _SHADOW_STEPS
            grow = reach * (1 - step / _SHADOW_STEPS)
            painter.setBrush(QColor(0, 0, 0, max(1, round(255 * self._strength * 2 * closeness / (_SHADOW_STEPS + 1)))))
            radius = DIALOG_CARD_RADIUS + grow
            painter.drawRoundedRect(base.adjusted(-grow, -grow, grow, grow), radius, radius)
        painter.end()


class _FocusRing(QWidget):
    """Around the button that Enter and Space press. Qt's stylesheets can only draw such a line inside the button."""

    def __init__(self, parent: QWidget, color: QColor) -> None:
        super().__init__(parent)
        self._color = color
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.hide()

    def surround(self, button: QWidget) -> None:
        room = _RING_GAP + _RING_WIDTH
        self.setGeometry(button.geometry().adjusted(-room, -room, room, room))
        self.raise_()
        self.setVisible(button.isVisibleTo(self.parentWidget()))

    def paintEvent(self, _event) -> None:  # noqa: N802 (Qt)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(self._color, _RING_WIDTH))
        half = _RING_WIDTH / 2
        radius = DIALOG_BUTTON_RADIUS + _RING_GAP + half
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(half, half, -half, -half), radius, radius)
        painter.end()


def _grow(dialog: QDialog, by: int) -> None:
    low, high, size = dialog.minimumSize(), dialog.maximumSize(), dialog.size()
    sized = dialog.testAttribute(Qt.WidgetAttribute.WA_Resized)
    no_limit = 16777215  # QWIDGETSIZE_MAX
    dialog.setMaximumSize(*(edge if edge >= no_limit else edge + by for edge in (high.width(), high.height())))
    dialog.setMinimumSize(*(edge + by if edge else 0 for edge in (low.width(), low.height())))
    if sized:
        dialog.resize(size.width() + by, size.height() + by)


class DialogCard(QObject):
    """Gives ``dialog``, whose layout holds ``card``, its shadow, its focus ring and the dimmed window behind it.

    Create it once the dialog has its sizes and the card is in its layout; it lives as long as the dialog. The sizes set
    until then are the card's: the dialog grows by the margin for the shadow. The window dims only while a dialog that
    blocks it is open. A dialog opened from this one dims this one's card in turn.

    It must not keep a reference to the dialog, its parent: a dialog in such a circle is taken apart piece by piece by
    Python's garbage collector, at any moment, and Qt then crashes on the half that is left.
    """

    def __init__(self, dialog: QDialog, card: QFrame, theme: ResolvedTheme) -> None:
        super().__init__(dialog)
        self._card = card
        self._dimmed: QWidget | None = None  # what this dialog dims, while it is open
        self._backdrop: ModalBackdrop | None = None
        self._depth = 0  # dialogs open over this one
        self._button: QWidget | None = None
        self._ring: _FocusRing | None = None
        self._shadow: _Shadow | None = None
        margin = window_margin()
        dialog.layout().setContentsMargins(margin, margin, margin, margin)
        if margin:
            self._shadow = _Shadow(dialog, card)
            _grow(dialog, 2 * margin)
        self.apply_theme(theme)
        # The nearest of these up the parents is what a dialog dims (``resolve_modal_backdrop_host``).
        acquire, release = WeakMethod(self.acquire_modal_backdrop), WeakMethod(self.release_modal_backdrop)
        dialog.acquire_modal_backdrop = lambda: (method := acquire()) and method()
        dialog.release_modal_backdrop = lambda: (method := release()) and method()
        dialog.installEventFilter(self)
        card.installEventFilter(self)
        QApplication.instance().focusChanged.connect(self._on_focus_changed)

    def apply_theme(self, theme: ResolvedTheme) -> None:
        self._is_dark = theme.is_dark
        self._ring_color = QColor(dialog_palette(theme)["focus"])
        if self._shadow is not None:
            self._shadow.set_dark(theme.is_dark)
        self._drop_ring()
        dialog = self.parent()
        self._follow(dialog.focusWidget() if dialog.isActiveWindow() else None)

    # -- dimming --------------------------------------------------------------

    def acquire_modal_backdrop(self) -> None:
        self._depth += 1
        if self._depth == 1:
            if self._backdrop is None:
                self._backdrop = ModalBackdrop(self._card, radius=DIALOG_CARD_RADIUS)
            self._backdrop.apply_theme(self._is_dark)
            self._backdrop.show_animated()

    def release_modal_backdrop(self) -> None:
        if self._depth:
            self._depth -= 1
            if not self._depth and self._backdrop is not None:
                self._backdrop.hide_animated()

    def _dim(self) -> None:
        dialog = self.parent()
        if self._dimmed is None and dialog.isModal():
            self._dimmed = resolve_modal_backdrop_host(dialog.parentWidget())
            if self._dimmed is not None:
                self._dimmed.acquire_modal_backdrop()

    def _undim(self) -> None:
        host, self._dimmed = self._dimmed, None
        if host is not None and not sip.isdeleted(host):
            host.release_modal_backdrop()

    # -- the focus ring ---------------------------------------------------------

    def _on_focus_changed(self, _old: QWidget | None, now: QWidget | None) -> None:
        if self.parent() is not None:
            self._follow(now)

    def _follow(self, widget: QWidget | None) -> None:
        button = widget if isinstance(widget, QPushButton) and self.parent().isAncestorOf(widget) else None
        if button is self._button and (button is None or self._ring is not None):
            return
        self._drop_ring()
        if button is not None:
            self._button = button
            self._ring = _FocusRing(button.parentWidget(), self._ring_color)
            button.installEventFilter(self)
            self._ring.surround(button)

    def _drop_ring(self) -> None:
        button, self._button = self._button, None
        ring, self._ring = self._ring, None
        if button is not None and not sip.isdeleted(button):
            button.removeEventFilter(self)
        if ring is not None and not sip.isdeleted(ring):
            ring.hide()
            ring.deleteLater()

    # -------------------------------------------------------------------------

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 (Qt)
        if not hasattr(self, "_dimmed"):  # the garbage collector has been here (a dialog in some other circle)
            return False
        kind = event.type()
        dialog = self.parent()
        if watched is dialog:
            if kind == QEvent.Type.Show and not event.spontaneous():
                self._dim()
            elif kind == QEvent.Type.Hide and not event.spontaneous():
                self._undim()  # also when the dialog is deleted while it is open: Qt hides it first
            elif kind == QEvent.Type.Resize and self._shadow is not None:
                self._shadow.setGeometry(QRect(0, 0, dialog.width(), dialog.height()))
        elif watched is self._card:
            if kind in (QEvent.Type.Move, QEvent.Type.Resize):
                if self._shadow is not None:
                    self._shadow.update()
                else:
                    dialog.setMask(self._card_shape())
        elif watched is self._button and self._ring is not None:
            if kind in (QEvent.Type.Move, QEvent.Type.Resize, QEvent.Type.Show, QEvent.Type.Hide):
                self._ring.surround(self._button)
        return False

    def _card_shape(self) -> QRegion:
        path = QPainterPath()
        path.addRoundedRect(QRectF(self._card.geometry()), DIALOG_CARD_RADIUS, DIALOG_CARD_RADIUS)
        return QRegion(path.toFillPolygon().toPolygon())


__all__ = ["DialogCard", "window_margin"]
