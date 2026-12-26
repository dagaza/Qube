"""Deletes what is left of the windows before the application goes, so that PyQt doesn't crash over it (CV76).

When the QApplication goes, or Python ends, PyQt walks through its table of wrapped objects and deletes those that Python
owns. Deleting a window runs Python code, such as event filters, and that adds objects to the table. When the table is
full, PyQt replaces it, but the walk goes on in the old one, which is freed. Here the same objects are deleted from a list
instead, so that the walk finds nothing left to delete.
"""
from __future__ import annotations

import gc


def delete_qobjects() -> None:
    """Delete the QObjects that Python owns, except for the application and running threads: PyQt leaves those out, too.

    Call it after the event loop has ended, while the application still exists.
    """
    from PyQt6 import sip
    from PyQt6.QtCore import QCoreApplication, QObject, QThread

    for obj in [o for o in gc.get_objects() if issubclass(type(o), QObject)]:
        if sip.isdeleted(obj) or not sip.ispyowned(obj) or isinstance(obj, QCoreApplication):
            continue
        if isinstance(obj, QThread) and obj.isRunning():
            continue
        sip.delete(obj)
