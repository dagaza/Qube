"""The window for a model that a feature needs: Qube goes on working, and the result is the real one."""
from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
from PyQt6.QtCore import QThread, QTimer, pyqtSignal
from PyQt6.QtWidgets import QApplication, QWidget

import ui.bootstrap_feature_prompts as prompts
from core.bootstrap_manifest import BootstrapModelId

WHISPER = BootstrapModelId.WHISPER_SMALL


class Host(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.told = []
        self.emit_notification = self.told.append


@pytest.fixture
def bench(_qube_app, monkeypatch):
    """A download that ends when the test says so. ``during`` runs in the event loop while its window is open."""
    state = SimpleNamespace(host=Host(), go=threading.Event(), ends=("ok", False), on_disk=False, titles=[], started=0, during=None, used=0, agree=True)

    class Download(QThread):
        finished_ok = pyqtSignal(bool)
        failed = pyqtSignal(str)
        progress = pyqtSignal(str, str, int, str)

        def __init__(self, _model=None) -> None:
            super().__init__()

        def run(self) -> None:
            state.started += 1
            self.progress.emit("Downloading", "model.bin", 43, "somewhere")
            state.go.wait(20)
            kind, value = state.ends
            if kind == "ok":
                state.on_disk = True
                self.finished_ok.emit(value)
            else:
                self.failed.emit(value)

    class Dialog(prompts.PrestigeDialog):
        def exec(self):
            title = self.findChildren(type(self.message_label))[0].text()
            state.titles.append(title)
            if not title.startswith(("DOWNLOADING", "PREPARING")):
                return state.agree or None
            QTimer.singleShot(50, lambda: state.during(self))
            return super().exec()

    def use(*_args) -> None:
        assert QThread.currentThread() is QApplication.instance().thread()
        state.used += 1

    monkeypatch.setattr(prompts, "PrestigeDialog", Dialog)
    monkeypatch.setattr(prompts, "BootstrapModelDownloadWorker", Download)
    monkeypatch.setattr(prompts, "model_is_present", lambda _m: state.on_disk)
    monkeypatch.setattr(prompts, "apply_downloaded_bootstrap_model", lambda _m: None)
    monkeypatch.setattr(prompts, "_reload_runtime_for_model", use)
    state.during = lambda _window: state.go.set()
    state.ask = lambda: prompts.ensure_bootstrap_model_downloaded(state.host, WHISPER, feature_label="Voice input")
    yield state
    state.go.set()
    _until(lambda: not prompts._going)


def _until(ready) -> None:
    for _ in range(1000):
        if ready():
            return
        QApplication.processEvents()
        QThread.msleep(10)
    raise AssertionError("it never came")


def test_a_download_that_works(bench) -> None:
    seen = []

    def during(window) -> None:  # it only runs because the event loop does
        _until(lambda: "43 %" in window.message_label.text())
        seen.append(window.message_label.text())
        bench.go.set()

    bench.during = during
    assert bench.ask() is True
    assert seen and bench.titles == ["DOWNLOAD WHISPER SMALL?", "DOWNLOADING WHISPER SMALL"] and bench.used == 1
    assert bench.host.told == [] and bench.ask() is True and bench.started == 1


@pytest.mark.parametrize("ends", [("failed", "No internet"), ("ok", True)])
def test_a_download_that_fails(bench, ends) -> None:
    """Also a mock download, which writes nothing."""
    bench.ends = ends
    assert bench.ask() is False
    assert bench.titles[-1] == "DOWNLOAD FAILED" and bench.used == 0 and not prompts._going


def test_nothing_starts_without_a_yes(bench) -> None:
    bench.agree = False
    assert bench.ask() is False and bench.started == 0


@pytest.mark.parametrize("ends", [("ok", False), ("failed", "No internet")])
def test_a_hidden_window(bench, ends) -> None:
    """The download goes on, a second try shows it again, and Qube says how it ended."""
    bench.ends = ends
    bench.during = lambda window: window.confirm_button.click()
    assert bench.ask() is False and bench.ask() is False
    assert bench.started == 1 and bench.titles == ["DOWNLOAD WHISPER SMALL?", *["DOWNLOADING WHISPER SMALL"] * 2]
    assert bench.host.told == []
    bench.go.set()
    _until(lambda: bench.host.told)
    (event,) = bench.host.told
    assert event.title == ("Download complete" if ends[0] == "ok" else "Download failed") and "Whisper Small" in event.body
    assert bench.used == (ends[0] == "ok") and not prompts._going


def test_the_search_models_wait_the_same_way(bench, monkeypatch) -> None:
    import core.embedding_models as embedding
    import ui.views.settings.handlers.bootstrap_downloads as downloads

    class Warmup(QThread):
        finished_ok = pyqtSignal()
        failed = pyqtSignal(str)

        def run(self) -> None:
            bench.go.wait(20)
            self.finished_ok.emit()

    monkeypatch.setattr(downloads, "EmbeddingWarmupWorker", Warmup)
    monkeypatch.setattr(embedding, "embedding_model_available", lambda: False)
    monkeypatch.setattr(embedding, "probe_embedding_preset_available", lambda **_k: True)
    assert prompts.ensure_search_models_for_feature(bench.host, feature_label="Memory enrichment") is True
    assert bench.titles == ["PREPARE SEARCH MODELS?", "PREPARING SEARCH MODELS"]
