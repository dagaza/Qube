"""Performance-related surface fill behavior."""

from __future__ import annotations

from pathlib import Path

from PyQt6.QtCore import QRect
from PyQt6.QtGui import QImage, QPixmap

from core.surface_fill.compositor import (
    SurfaceFillCompositor,
    _load_scaled_image_pixmap,
)
from core.surface_fill.models import WallpaperImage
from core.surface_fill.thumbnails import (
    clear_wallpaper_thumbnail_cache,
    preset_thumbnail_pixmap,
    user_wallpaper_thumbnail_pixmap,
)


def test_load_scaled_image_pixmap_decodes_near_target_size(_qube_app, tmp_path):
    path = tmp_path / "large.png"
    image = QImage(2400, 1350, QImage.Format.Format_RGB32)
    image.fill(0x336699)
    assert image.save(str(path))

    rect = QRect(0, 0, 96, 56)
    pixmap = _load_scaled_image_pixmap(path, rect)
    assert pixmap is not None
    assert not pixmap.isNull()
    assert pixmap.width() <= 2400
    assert pixmap.height() <= 1350
    assert pixmap.width() >= rect.width()
    assert pixmap.height() >= rect.height()


def test_preset_thumbnail_cache_reuses_pixmap(_qube_app):
    clear_wallpaper_thumbnail_cache()
    first = preset_thumbnail_pixmap("builtin.mist", size=48, is_dark=True)
    second = preset_thumbnail_pixmap("builtin.mist", size=48, is_dark=True)
    assert first.cacheKey() == second.cacheKey()


def test_user_thumbnail_cache_reuses_pixmap(_qube_app, monkeypatch, tmp_path):
    from core.surface_fill import thumbnails

    clear_wallpaper_thumbnail_cache()
    image_path = tmp_path / "user-wall.jpg"
    image = QImage(1800, 1000, QImage.Format.Format_RGB32)
    image.fill(0xAA5522)
    assert image.save(str(image_path))

    monkeypatch.setattr(
        thumbnails,
        "wallpapers_directory",
        lambda: tmp_path,
    )
    monkeypatch.setattr(
        thumbnails,
        "list_picker_user_image_filenames",
        lambda: ["user-wall.jpg"],
    )

    first = user_wallpaper_thumbnail_pixmap(
        "user-wall.jpg",
        width=96,
        height=56,
        is_dark=True,
    )
    second = user_wallpaper_thumbnail_pixmap(
        "user-wall.jpg",
        width=96,
        height=56,
        is_dark=True,
    )
    assert first.cacheKey() == second.cacheKey()


def test_saturation_scale_is_cached(_qube_app):
    compositor = SurfaceFillCompositor()
    source = QPixmap(32, 32)
    source.fill(0xFF0000)
    first = compositor.apply_saturation_scale(source, 0.7)
    second = compositor.apply_saturation_scale(source, 0.7)
    assert first.cacheKey() == second.cacheKey()


def test_compose_image_wallpaper_uses_cache(_qube_app, tmp_path, monkeypatch):
    path = tmp_path / "wall.jpg"
    image = QImage(800, 600, QImage.Format.Format_RGB32)
    image.fill(0x445566)
    assert image.save(str(path))

    monkeypatch.setattr(
        "core.surface_fill.compositor.resolve_wallpaper_image_path",
        lambda _source: path,
    )
    comp = SurfaceFillCompositor()
    theme = __import__("core.theme.accessors", fromlist=["theme_for"]).theme_for(
        is_dark=True
    )
    rect = QRect(0, 0, 96, 56)
    wallpaper = WallpaperImage(source="ignored.jpg")
    first = comp.compose_wallpaper(wallpaper, rect, theme=theme)
    second = comp.compose_wallpaper(wallpaper, rect, theme=theme)
    assert first.pixmap is not None and second.pixmap is not None
    assert first.pixmap.cacheKey() == second.pixmap.cacheKey()


def test_transcript_wallpaper_host_scales_stale_cache_during_resize(_qube_app):
    from core.surface_fill.constants import SURFACE_CHAT_TRANSCRIPT
    from core.surface_fill.models import SurfaceProfile, WallpaperSolid
    from PyQt6.QtWidgets import QLabel

    from ui.surface_fill.transcript_host import TranscriptWallpaperHost

    host = TranscriptWallpaperHost(
        SURFACE_CHAT_TRANSCRIPT,
        QLabel("hello"),
    )
    host.set_preview_profile(
        SurfaceProfile(wallpaper=WallpaperSolid(color="#336699")),
        theme=__import__("core.theme.accessors", fromlist=["theme_for"]).theme_for(
            is_dark=True
        ),
    )
    host.resize(100, 80)
    host.show()
    _qube_app.processEvents()

    host._background_pixmap()
    w0, h0 = host.width(), host.height()
    assert w0 > 0 and h0 > 0
    first = host._background_cache
    assert first is not None
    assert first.width() == w0 and first.height() == h0

    host.resize(w0 + 120, h0 + 80)
    # Avoid processEvents() here — debounced rebuild should not have run yet.

    assert host._background_cache_is_current() is False
    host._schedule_background_cache_build()
    assert host._cache_build_pending is True


def test_transcript_wallpaper_rebuild_keeps_stale_pixmap(_qube_app):
    from core.surface_fill.constants import SURFACE_CHAT_TRANSCRIPT
    from core.surface_fill.models import SurfaceProfile, WallpaperSolid
    from PyQt6.QtWidgets import QLabel

    from ui.surface_fill.transcript_host import TranscriptWallpaperHost

    host = TranscriptWallpaperHost(
        SURFACE_CHAT_TRANSCRIPT,
        QLabel("hello"),
    )
    host.set_preview_profile(
        SurfaceProfile(wallpaper=WallpaperSolid(color="#336699")),
        theme=__import__("core.theme.accessors", fromlist=["theme_for"]).theme_for(
            is_dark=True
        ),
    )
    host.resize(100, 80)
    host.show()
    _qube_app.processEvents()

    host._background_pixmap()
    stale = host._background_cache
    assert stale is not None
    host.resize(180, 120)
    host._rebuild_background_cache_for_size_change()
    assert host._background_cache is stale


def test_transcript_wallpaper_no_build_while_resize_paused(_qube_app):
    from core.surface_fill.constants import SURFACE_CHAT_TRANSCRIPT
    from core.surface_fill.models import SurfaceProfile, WallpaperSolid
    from PyQt6.QtWidgets import QLabel

    from ui.surface_fill.transcript_host import TranscriptWallpaperHost

    host = TranscriptWallpaperHost(
        SURFACE_CHAT_TRANSCRIPT,
        QLabel("hello"),
    )
    host.set_preview_profile(
        SurfaceProfile(wallpaper=WallpaperSolid(color="#336699")),
        theme=__import__("core.theme.accessors", fromlist=["theme_for"]).theme_for(
            is_dark=True
        ),
    )
    host.resize(120, 80)
    host.show()
    _qube_app.processEvents()

    host._background_pixmap()
    host.resize(200, 120)
    host.set_expensive_resize_paused(True)
    host._schedule_background_cache_build()
    assert host._cache_build_pending is False
    assert host._pending_resize_work is True


def test_transcript_wallpaper_async_build_applies_cache(_qube_app):
    from core.surface_fill.constants import SURFACE_CHAT_TRANSCRIPT
    from core.surface_fill.models import SurfaceProfile, WallpaperSolid
    from PyQt6.QtWidgets import QLabel

    from ui.surface_fill.transcript_host import TranscriptWallpaperHost

    host = TranscriptWallpaperHost(
        SURFACE_CHAT_TRANSCRIPT,
        QLabel("hello"),
    )
    host.set_preview_profile(
        SurfaceProfile(wallpaper=WallpaperSolid(color="#336699")),
        theme=__import__("core.theme.accessors", fromlist=["theme_for"]).theme_for(
            is_dark=True
        ),
    )
    host.resize(96, 64)
    host.show()
    _qube_app.processEvents()

    host._schedule_background_cache_build()
    for _ in range(30):
        _qube_app.processEvents()
    assert host._background_cache_is_current()


def test_transcript_wallpaper_host_reuses_background_cache(_qube_app):
    from core.surface_fill.constants import SURFACE_CHAT_TRANSCRIPT
    from core.surface_fill.models import SurfaceProfile, WallpaperSolid
    from PyQt6.QtWidgets import QLabel

    from ui.surface_fill.transcript_host import TranscriptWallpaperHost

    host = TranscriptWallpaperHost(
        SURFACE_CHAT_TRANSCRIPT,
        QLabel("hello"),
    )
    host.set_preview_profile(
        SurfaceProfile(wallpaper=WallpaperSolid(color="#336699")),
        theme=__import__("core.theme.accessors", fromlist=["theme_for"]).theme_for(
            is_dark=True
        ),
    )
    host.resize(120, 80)
    host.show()
    _qube_app.processEvents()

    first = host._background_pixmap()
    second = host._background_pixmap()
    assert first is not None and second is not None
    assert first.cacheKey() == second.cacheKey()


class _GatedRenderer:
    """Renders a blank image once ``gate`` is set, so a test controls when a build ends."""

    def __init__(self) -> None:
        import threading

        self.gate = threading.Event()

    def render_to_image(self, size, profile, **_kwargs):
        self.gate.wait(5)
        image = QImage(size, QImage.Format.Format_ARGB32_Premultiplied)
        image.fill(0)
        return image


def _start_gated_build(parent):
    from ui.surface_fill.background_build import (
        BackgroundBuildBridge,
        BackgroundBuildRequest,
    )

    bridge = BackgroundBuildBridge(parent)
    received: list[int] = []
    bridge.build_finished.connect(lambda generation, *_: received.append(generation))
    renderer = _GatedRenderer()
    bridge.start(
        BackgroundBuildRequest(
            generation=7,
            width=4,
            height=4,
            cache_key=("key",),
            theme=None,
            profile=None,
            resolved_wallpaper=None,
            overlay_boost=0,
            suppressed=False,
        ),
        renderer=renderer,
    )
    return bridge, renderer, received


def _finish_builds(app, renderer) -> None:
    from PyQt6.QtCore import QThreadPool

    renderer.gate.set()
    assert QThreadPool.globalInstance().waitForDone(5000)
    app.processEvents()


def test_background_build_delivers_to_a_live_bridge(_qube_app):
    from PyQt6.QtCore import QObject

    host = QObject()
    _bridge, renderer, received = _start_gated_build(host)
    _finish_builds(_qube_app, renderer)
    assert received == [7]


def test_background_build_after_host_deleted_is_dropped(_qube_app):
    """A host deleted mid-build: the worker must not emit on the deleted bridge.

    It used to raise RuntimeError in the worker thread, which pytest-qt reported
    against whichever test ran next (the 1.4.2 release run) and which aborts the
    app when no excepthook is installed.
    """
    from PyQt6 import sip
    from PyQt6.QtCore import QObject

    host = QObject()
    bridge, renderer, received = _start_gated_build(host)
    sip.delete(host)
    assert sip.isdeleted(bridge)
    _finish_builds(_qube_app, renderer)
    assert received == []
