"""The theme's stylesheet, set on Qube's windows instead of on the whole application.

``QApplication.setStyleSheet`` restyles every widget once for each of its ancestors (Qt 6.11,
``QStyleSheetStyle::repolish``), so with the Settings page built one theme switch blocked Qube for four seconds.
The same sheet on a window restyles its widgets about twice, and Qt ranks the rules in the same order.

A widget takes the sheet from its window, and a dialog or menu with a parent from the parent's window. Only windows
without a parent need it themselves: those that exist get it in :func:`apply_window_stylesheet`, later ones when Qt
prepares them for the screen (``QubeApplication.notify`` calls :func:`style_new_window`).
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication, QMainWindow, QWidget

_current = ""

# A plain widget without a parent has the type ``Window``, too, but mostly it only waits for its place in a layout. It
# must not keep a sheet of its own there, so only a QMainWindow counts among those.
_WINDOW_TYPES = frozenset(
    {
        Qt.WindowType.Dialog,
        Qt.WindowType.Sheet,
        Qt.WindowType.Popup,
        Qt.WindowType.Tool,
        Qt.WindowType.ToolTip,
        Qt.WindowType.SplashScreen,
    }
)


def _takes_the_sheet(widget: QWidget) -> bool:
    if widget.parentWidget() is not None:
        return False
    return isinstance(widget, QMainWindow) or widget.windowType() in _WINDOW_TYPES


def apply_window_stylesheet(qss: str) -> None:
    """Set ``qss`` on every window without a parent, and keep it for later ones. ``""`` takes it away."""
    global _current
    previous, _current = _current, qss
    for window in QApplication.topLevelWidgets():
        # A window with a stylesheet of its own (the tray menu, for one) styles itself.
        if _takes_the_sheet(window) and window.styleSheet() in ("", previous):
            window.setStyleSheet(qss)


def style_new_window(widget: QWidget) -> None:
    """Give a window that is about to be shown for the first time the current sheet, if it needs one."""
    if _current and _takes_the_sheet(widget) and not widget.styleSheet():
        widget.setStyleSheet(_current)
