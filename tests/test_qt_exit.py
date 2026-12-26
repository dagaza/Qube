"""Qube ends without a crash in PyQt's clean-up (external inference plan, CV76). Each test needs a process of its own."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

WINDOWS = """
import sys
from PyQt6.QtCore import QObject, QPoint, QThread
from PyQt6.QtWidgets import QApplication, QLabel, QWidget
from core.qt_exit import delete_qobjects

class Filter(QObject):
    kept = []
    def eventFilter(self, obj, event):
        self.kept.extend(QPoint() for _ in range(50))  # each is new in PyQt's table, which has to grow
        return False

def windows():
    found = []
    for _ in range(40):
        window = QWidget()
        for _ in range(5):
            QLabel("x", window)
        window.show()
        found.append(window)
    return found
"""


def _run(code: str, tmp_path: Path) -> str:
    """The marked memory turns reading freed memory into a crash, each time."""
    env = {**os.environ, "HOME": str(tmp_path), "USERPROFILE": str(tmp_path), "QT_QPA_PLATFORM": "offscreen", "PYTHONMALLOC": "debug",
           "PYTHONPATH": str(ROOT)}
    done = subprocess.run([sys.executable, "-c", WINDOWS + code], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, (done.returncode, done.stderr[-2000:])
    return done.stdout


def test_the_table_may_grow_while_windows_are_deleted(tmp_path) -> None:
    _run("app = QApplication([]); keep = windows(); f = Filter(); app.installEventFilter(f); delete_qobjects()", tmp_path)


def test_what_is_deleted_and_what_stays(tmp_path) -> None:
    out = _run("""
from PyQt6 import sip
class Endless(QThread):
    def run(self): self.exec()
app = QApplication([]); keep = windows(); label = keep[0].findChild(QLabel); done, busy, plain = QThread(), Endless(), QObject()
clipboard, style = app.clipboard(), app.style()  # Qt's own
busy.start()
while not busy.isRunning(): pass
delete_qobjects()
print([sip.isdeleted(o) for o in (*keep, label, done, plain)].count(False), *map(sip.isdeleted, (app, busy, clipboard, style)))
delete_qobjects()
busy.quit(); busy.wait()
""", tmp_path)
    assert out.split() == ["0", *["False"] * 4]


def test_qube_deletes_its_windows_before_the_application_goes(tmp_path) -> None:
    out = _run("""
import types
from PyQt6 import sip
import qube_entry
kept, still_there = [], []
def run_application(*, app, early_splash, single_instance):
    still_there.append(app)  # else PyQt deletes everything as ``run`` ends
    kept.extend(windows())
    return 7
sys.modules["main"] = types.SimpleNamespace(run_application=run_application)
sys.argv = ["qube"]
code = qube_entry.run()
print("ended", code, all(sip.isdeleted(o) for o in kept))
""", tmp_path)
    assert out.split()[-3:] == ["ended", "7", "True"]
