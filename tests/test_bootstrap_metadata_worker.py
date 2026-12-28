"""The sizes on the first-start screen, where the network swallows connections. Nothing here goes to the internet."""
from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path

import pytest
from PyQt6.QtCore import QEvent
from PyQt6.QtWidgets import QApplication

from core import bootstrap_hf_metadata as sizes
from core.bootstrap_manifest import BootstrapModelId
from workers.bootstrap_metadata_worker import BootstrapMetadataWorker

ROOT = Path(__file__).resolve().parents[1]
GONE = '''
import sys, threading
from PyQt6.QtCore import QEvent
from PyQt6.QtWidgets import QApplication
app = QApplication(["test"])
from core import bootstrap_hf_metadata as sizes
asked, answer = threading.Event(), threading.Event()
sizes.resolve_bootstrap_size = lambda _model: (asked.set(), answer.wait(60))
from ui.bootstrap_consent_dialog import BootstrapConsentPanel
panel = BootstrapConsentPanel()
panel.show()
app.processEvents()
assert asked.wait(20)
panel.close()
panel.deleteLater()
app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
app.processEvents()
print("still here", flush=True)
'''


def test_the_screen_goes_while_the_network_is_silent() -> None:
    """In a program of its own, as Qt ended the whole program: "QThread: Destroyed while thread is still running"."""
    done = subprocess.run([sys.executable, "-c", GONE], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert "still here" in done.stdout and done.returncode == 0, done.stderr[-2000:]


@pytest.fixture
def slow(_qube_app, monkeypatch):
    """Each question waits until the test lets it go."""
    asked, answer = [], threading.Semaphore(0)

    def size(model_id):
        asked.append(model_id)
        assert answer.acquire(timeout=20)
        return model_id

    monkeypatch.setattr(sizes, "resolve_bootstrap_size", size)
    return asked, answer



def test_all_sizes_arrive(slow, qtbot) -> None:
    asked, answer = slow
    worker = BootstrapMetadataWorker()
    answer.release(len(BootstrapModelId))
    with qtbot.waitSignal(worker.finished_ok, timeout=20000) as told:
        worker.start()
    assert set(told.args[0]) == set(asked) == set(BootstrapModelId)


def test_an_error_arrives(slow, qtbot, monkeypatch) -> None:
    monkeypatch.setattr(sizes, "resolve_bootstrap_size", lambda _model: 1 / 0)
    worker = BootstrapMetadataWorker()
    with qtbot.waitSignal(worker.failed, timeout=20000) as told:
        worker.start()
    assert told.args == ["division by zero"]


def test_after_the_screen_nothing_more_is_asked(slow) -> None:
    from ui.bootstrap_consent_dialog import BootstrapConsentPanel

    asked, answer = slow
    before = set(threading.enumerate())
    panel = BootstrapConsentPanel()
    panel.show()
    QApplication.processEvents()
    thread = next(t for t in threading.enumerate() if t not in before and t.name == "bootstrap-sizes")
    told: list = []
    panel._metadata_worker.finished_ok.connect(told.append)
    panel.close()
    panel.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    answer.release(len(BootstrapModelId))
    thread.join(20)
    QApplication.processEvents()
    assert not thread.is_alive() and len(asked) <= 1 and told == []
