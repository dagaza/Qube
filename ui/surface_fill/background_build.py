"""Off-thread wallpaper cache composition for transcript hosts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from PyQt6 import sip
from PyQt6.QtCore import QObject, QRunnable, QThreadPool, pyqtSignal

from core.surface_fill.models import SurfaceProfile
from core.surface_fill.renderer import SurfaceFillRenderer
from core.theme.tokens import ResolvedTheme


@dataclass(frozen=True)
class BackgroundBuildRequest:
    """Snapshot of inputs needed to compose a host background off the GUI thread."""

    generation: int
    width: int
    height: int
    cache_key: tuple[Any, ...]
    theme: ResolvedTheme
    profile: SurfaceProfile
    resolved_wallpaper: Any
    overlay_boost: int
    suppressed: bool


class _BuildDispatcher(QObject):
    """Relays finished builds from worker threads to bridges on the GUI thread.

    A bridge is a child of its host, so it is deleted with the host, possibly
    while a build is still running. Workers therefore never touch a bridge:
    they emit on this dispatcher, which lives for the whole process, and the
    GUI thread (where hosts are deleted) checks that the bridge still exists.
    Emitting on a deleted bridge from the worker raised RuntimeError there,
    which PyQt turns into an abort when no excepthook is installed.
    """

    delivered = pyqtSignal(object, int, object, object)

    def __init__(self) -> None:
        super().__init__()
        self.delivered.connect(self._deliver)

    def _deliver(
        self,
        bridge: "BackgroundBuildBridge",
        generation: int,
        image: Any,
        cache_key: tuple[Any, ...],
    ) -> None:
        if sip.isdeleted(bridge):
            return
        bridge.build_finished.emit(generation, image, cache_key)


_dispatcher: _BuildDispatcher | None = None


def _gui_dispatcher() -> _BuildDispatcher:
    """The process-wide dispatcher; first created on the GUI thread by ``start``."""
    global _dispatcher
    if _dispatcher is None or sip.isdeleted(_dispatcher):
        _dispatcher = _BuildDispatcher()
    return _dispatcher


class _BackgroundBuildRunnable(QRunnable):
    def __init__(
        self,
        *,
        bridge: "BackgroundBuildBridge",
        dispatcher: _BuildDispatcher,
        request: BackgroundBuildRequest,
        renderer: SurfaceFillRenderer,
    ) -> None:
        super().__init__()
        self.setAutoDelete(True)
        self._bridge = bridge
        self._dispatcher = dispatcher
        self._request = request
        self._renderer = renderer

    def run(self) -> None:
        req = self._request
        from PyQt6.QtCore import QSize

        image = self._renderer.render_to_image(
            QSize(req.width, req.height),
            req.profile,
            theme=req.theme,
            overlay_boost=req.overlay_boost,
            suppressed=req.suppressed,
            resolved_wallpaper=req.resolved_wallpaper,
        )
        self._dispatcher.delivered.emit(
            self._bridge, req.generation, image, req.cache_key
        )


class BackgroundBuildBridge(QObject):
    """Delivers completed QImages back on the GUI thread via queued signal delivery.

    A build that finishes after the bridge (or its host) was deleted is dropped.
    """

    build_finished = pyqtSignal(int, object, object)

    def start(
        self,
        request: BackgroundBuildRequest,
        *,
        renderer: SurfaceFillRenderer,
    ) -> None:
        QThreadPool.globalInstance().start(
            _BackgroundBuildRunnable(
                bridge=self,
                dispatcher=_gui_dispatcher(),
                request=request,
                renderer=renderer,
            )
        )
