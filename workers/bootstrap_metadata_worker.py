"""Background Hugging Face size resolution for bootstrap consent."""

from __future__ import annotations

import logging
import threading

from PyQt6.QtCore import QObject, pyqtSignal

from core.bootstrap_hf_metadata import resolve_all_bootstrap_sizes

logger = logging.getLogger("Qube.Bootstrap.HFMetadata")


class BootstrapMetadataWorker(QObject):
    """Fetch live Hugging Face file sizes for bootstrap models.

    Not a QThread: where the network swallows connections, each question takes 10 seconds or more, and the first-start
    screen is deleted before the last one. Qt aborts the program when a QThread is deleted while it runs. A daemon thread
    holds nothing up, neither the screen's end nor the program's. Give this object no parent, for the same reason.
    """

    finished_ok = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        self._stopped = threading.Event()

    def start(self) -> None:
        threading.Thread(target=self.run, name="bootstrap-sizes", daemon=True).start()

    def stop(self) -> None:
        """Nobody waits for the sizes any more: ask for no further one, and say nothing."""
        self._stopped.set()

    def run(self) -> None:
        try:
            resolved = resolve_all_bootstrap_sizes(go_on=lambda: not self._stopped.is_set())
            signal, value = self.finished_ok, resolved
        except Exception as exc:
            signal, value = self.failed, str(exc)
        if self._stopped.is_set():
            return
        try:
            signal.emit(value)
        except RuntimeError:  # the program is ending, and Qt's part of this object is gone
            logger.debug("sizes came after the end")
