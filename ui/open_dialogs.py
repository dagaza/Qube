"""Closing the open dialogs before Qube quits or restarts."""

from __future__ import annotations

from PyQt6 import sip
from PyQt6.QtWidgets import QApplication, QDialog


def close_open_dialogs() -> bool:
    """Close every open dialog, the one in front first. False when one stays open: the user keeps their unsaved changes.

    ``QApplication.quit()`` asks them too, but in no fixed order, and once the main window is closed or in the tray it
    quits whatever they answer.
    """
    while (modal := QApplication.activeModalWidget()) is not None:
        modal.close()
        if modal.isVisible():
            return False
    for dialog in [w for w in QApplication.topLevelWidgets() if isinstance(w, QDialog)]:
        if sip.isdeleted(dialog) or not dialog.isVisible():
            continue
        dialog.close()
        if dialog.isVisible():
            return False
    return True


__all__ = ["close_open_dialogs"]
