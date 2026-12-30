"""Compose wallpaper layers into paint-ready output."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import numpy as np
from PyQt6.QtCore import QPointF, QRect, QSize, Qt
from PyQt6.QtGui import QImage, QImageReader, QLinearGradient, QPainter, QPixmap

from core.surface_fill.compositor_cache import (
    cache_key_for_path,
    get_cached_image,
    store_cached_image,
)
from core.surface_fill.image_paths import resolve_wallpaper_image_path
from core.surface_fill.models import (
    Wallpaper,
    WallpaperGradient,
    WallpaperImage,
    WallpaperNone,
    WallpaperSolid,
)
from core.theme.color_utils import adjust_saturation, theme_qcolor
from core.theme.tokens import ResolvedTheme

_SATURATION_CACHE: OrderedDict[tuple[int, float], QPixmap] = OrderedDict()
_SATURATION_CACHE_MAX = 48
# A gradient is a new pixmap every time it is composed, so its entry never
# hits. At the size of a window that is 16 MB each: cap the bytes, not only the count.
_SATURATION_CACHE_MAX_BYTES = 64 * 1024 * 1024
# Wallpapers are built on worker threads, for several hosts at once.
_SATURATION_CACHE_LOCK = Lock()


def _cached_saturation(key: tuple[int, float]) -> QPixmap | None:
    with _SATURATION_CACHE_LOCK:
        cached = _SATURATION_CACHE.get(key)
        if cached is None or cached.isNull():
            return None
        _SATURATION_CACHE.move_to_end(key)
        return cached


def _store_saturation(key: tuple[int, float], pixmap: QPixmap) -> None:
    with _SATURATION_CACHE_LOCK:
        _SATURATION_CACHE[key] = pixmap
        _SATURATION_CACHE.move_to_end(key)
        total = sum(p.width() * p.height() * 4 for p in _SATURATION_CACHE.values())
        while len(_SATURATION_CACHE) > 1 and (
            len(_SATURATION_CACHE) > _SATURATION_CACHE_MAX
            or total > _SATURATION_CACHE_MAX_BYTES
        ):
            _, dropped = _SATURATION_CACHE.popitem(last=False)
            total -= dropped.width() * dropped.height() * 4


def _load_scaled_image_pixmap(path: Path, rect: QRect) -> QPixmap | None:
    """Decode only as many pixels as needed for *rect* (KeepAspectRatioByExpanding)."""
    target_w = max(1, rect.width())
    target_h = max(1, rect.height())

    reader = QImageReader(str(path))
    reader.setAutoTransform(True)
    source_size = reader.size()
    if source_size.isValid() and source_size.width() > 0 and source_size.height() > 0:
        scale = max(
            target_w / source_size.width(),
            target_h / source_size.height(),
        )
        decode_w = max(1, int(round(source_size.width() * scale)))
        decode_h = max(1, int(round(source_size.height() * scale)))
        reader.setScaledSize(QSize(decode_w, decode_h))
        image = reader.read()
        if not image.isNull():
            return QPixmap.fromImage(image)

    pixmap = QPixmap(str(path))
    if pixmap.isNull():
        return None
    return pixmap.scaled(
        rect.size(),
        Qt.AspectRatioMode.KeepAspectRatioByExpanding,
        Qt.TransformationMode.SmoothTransformation,
    )


def _center_crop_pixmap(source: QPixmap, rect: QRect) -> QPixmap:
    if source.width() < rect.width() or source.height() < rect.height():
        return source
    x = max(0, (source.width() - rect.width()) // 2)
    y = max(0, (source.height() - rect.height()) // 2)
    cropped = source.copy(x, y, rect.width(), rect.height())
    return cropped if not cropped.isNull() else source


@dataclass(frozen=True)
class ComposedWallpaper:
    """Wallpaper layer only (no overlay scrim)."""

    pixmap: QPixmap | None = None
    fill_color: str | None = None


class SurfaceFillCompositor:
    """Build wallpaper imagery for a target rectangle."""

    def compose_wallpaper(
        self,
        wallpaper: Wallpaper,
        rect: QRect,
        *,
        theme: ResolvedTheme,
    ) -> ComposedWallpaper:
        if rect.width() <= 0 or rect.height() <= 0:
            return ComposedWallpaper(fill_color=theme.background)

        if isinstance(wallpaper, WallpaperNone):
            return ComposedWallpaper(fill_color=theme.background)

        if isinstance(wallpaper, WallpaperSolid):
            return ComposedWallpaper(fill_color=wallpaper.color)

        if isinstance(wallpaper, WallpaperGradient):
            pixmap = self._compose_gradient(wallpaper, rect)
            return ComposedWallpaper(pixmap=pixmap)

        if isinstance(wallpaper, WallpaperImage):
            pixmap = self._compose_image(wallpaper, rect)
            if pixmap is None:
                return ComposedWallpaper(fill_color=theme.background)
            return ComposedWallpaper(pixmap=pixmap)

        return ComposedWallpaper(fill_color=theme.background)

    def _compose_gradient(self, wallpaper: WallpaperGradient, rect: QRect) -> QPixmap:
        pixmap = QPixmap(rect.size())
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        try:
            gradient = QLinearGradient()
            self._configure_gradient_endpoints(gradient, wallpaper.direction, rect)
            for stop in wallpaper.stops:
                gradient.setColorAt(
                    float(stop.position),
                    theme_qcolor(stop.color),
                )
            painter.fillRect(pixmap.rect(), gradient)
        finally:
            painter.end()
        return pixmap

    def _configure_gradient_endpoints(
        self,
        gradient: QLinearGradient,
        direction: str,
        rect: QRect,
    ) -> None:
        if direction == "vertical":
            gradient.setStart(QPointF(rect.left(), rect.top()))
            gradient.setFinalStop(QPointF(rect.left(), rect.bottom()))
            return
        if direction == "horizontal":
            gradient.setStart(QPointF(rect.left(), rect.top()))
            gradient.setFinalStop(QPointF(rect.right(), rect.top()))
            return
        if direction == "diagonal_down":
            gradient.setStart(QPointF(rect.left(), rect.top()))
            gradient.setFinalStop(QPointF(rect.right(), rect.bottom()))
            return
        if direction == "diagonal_up":
            gradient.setStart(QPointF(rect.left(), rect.bottom()))
            gradient.setFinalStop(QPointF(rect.right(), rect.top()))
            return
        gradient.setStart(QPointF(rect.left(), rect.top()))
        gradient.setFinalStop(QPointF(rect.left(), rect.bottom()))

    def _compose_image(self, wallpaper: WallpaperImage, rect: QRect) -> QPixmap | None:
        path = resolve_wallpaper_image_path(wallpaper.source)
        if path is None or not path.is_file():
            return None
        cache_key = cache_key_for_path(path, rect.width(), rect.height())
        if cache_key is not None:
            cached = get_cached_image(cache_key)
            if cached is not None:
                return cached
        source = _load_scaled_image_pixmap(path, rect)
        if source is None or source.isNull():
            return None
        composed = _center_crop_pixmap(source, rect)
        if cache_key is not None and not composed.isNull():
            store_cached_image(cache_key, composed)
        return composed

    @staticmethod
    def fill_rect_color(painter: QPainter, rect: QRect, color: str) -> None:
        painter.fillRect(rect, theme_qcolor(color))

    @staticmethod
    def apply_saturation_scale(pixmap: QPixmap, scale: float) -> QPixmap:
        """Desaturate a composed wallpaper pixmap (1.0 = unchanged)."""
        factor = max(0.0, min(1.0, float(scale)))
        if factor >= 0.999 or pixmap.isNull():
            return pixmap

        cache_key = (int(pixmap.cacheKey()), round(factor, 3))
        cached = _cached_saturation(cache_key)
        if cached is not None:
            return cached

        image = pixmap.toImage().convertToFormat(QImage.Format.Format_ARGB32)
        if image.isNull():
            return pixmap
        # PyQt6 does not expose QImage.isDetached(); copy ensures an exclusive buffer
        # before in-place edits via bits().
        image = image.copy()

        SurfaceFillCompositor._desaturate_argb32_image(image, factor)
        result = QPixmap.fromImage(image)
        _store_saturation(cache_key, result)
        return result

    @staticmethod
    def _desaturate_argb32_image(image: QImage, factor: float) -> None:
        """In-place BGRA saturation scale; fully transparent pixels stay as they are.

        numpy instead of a loop over the pixels: a loop takes seconds for a large
        window, and holds the GIL meanwhile, so the window stutters although the
        wallpaper is built on a worker thread.
        """
        width = image.width()
        height = image.height()
        if width <= 0 or height <= 0:
            return

        ptr = image.bits()
        ptr.setsize(image.sizeInBytes())
        rows = np.frombuffer(ptr, dtype=np.uint8).reshape(height, image.bytesPerLine())

        levels = np.arange(256, dtype=np.float64)
        red, green, blue = 0.299 * levels, 0.587 * levels, 0.114 * levels
        gray_level = levels[:, None]
        # scaled[gray * 256 + channel]
        scaled = np.rint(gray_level + (levels[None, :] - gray_level) * float(factor))
        scaled = scaled.astype(np.uint8).ravel()

        band = 64  # rows at a time, so that the work fits the processor's cache
        for top in range(0, height, band):
            pixels = rows[top : top + band, : width * 4].reshape(-1, width, 4)
            gray = red[pixels[..., 2]] + green[pixels[..., 1]] + blue[pixels[..., 0]]
            index = gray.astype(np.intp)[..., None] * 256 + pixels[..., :3]
            pixels[..., :3] = np.where(pixels[..., 3:] == 0, pixels[..., :3], scaled[index])

    @staticmethod
    def tint_fill_color(color: str, *, saturation_scale: float) -> str:
        return adjust_saturation(color, saturation_scale)
