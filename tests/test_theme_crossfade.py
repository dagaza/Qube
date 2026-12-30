"""The cross-fade between light and dark (ui/components/theme_crossfade.py)."""

from __future__ import annotations

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QPushButton, QVBoxLayout, QWidget

from ui.components.theme_crossfade import FADE_MS, WAIT_MAX_MS, ThemeCrossfade


@pytest.fixture
def window(_qube_app):
    w = QWidget()
    w.resize(80, 60)
    w.setStyleSheet("background: #000000;")
    w.show()
    yield w
    w.deleteLater()


def _shade(window: QWidget) -> int:
    return window.grab().toImage().pixelColor(5, 5).red()


def _switch(window: QWidget, fade: ThemeCrossfade, color: str = "#ffffff") -> None:
    fade.capture()
    window.setStyleSheet(f"background: {color};")
    fade.start()


def test_the_old_picture_stays_first_and_the_window_is_free_afterwards(window, qtbot):
    fade = ThemeCrossfade(window)
    _switch(window, fade)
    assert _shade(window) == 0
    qtbot.waitUntil(lambda: not fade.is_running(), timeout=3000)
    assert _shade(window) == 255
    assert not any(c.isVisible() for c in window.findChildren(QWidget, "ThemeCrossfade"))


def test_it_passes_through_the_shades_between(window, qtbot):
    fade = ThemeCrossfade(window)
    _switch(window, fade)
    qtbot.waitUntil(lambda: fade._cover is not None and fade._cover.new is not None, timeout=3000)
    fade._animation.pause()
    fade._on_progress(0.5)
    assert 110 < _shade(window) < 145


def test_it_waits_for_the_new_picture_but_not_for_ever(window, qtbot):
    fade = ThemeCrossfade(window, is_ready=lambda: False)
    _switch(window, fade)
    fade._fade_when_ready()
    assert fade._cover.new is None
    qtbot.waitUntil(lambda: not fade.is_running(), timeout=WAIT_MAX_MS + FADE_MS + 3000)


def test_clicks_reach_the_window_below(window, qtbot):
    clicks = []
    button = QPushButton("x")
    button.clicked.connect(lambda: clicks.append(1))
    QVBoxLayout(window).addWidget(button)
    qtbot.wait(20)
    fade = ThemeCrossfade(window)
    _switch(window, fade)
    assert fade.is_running()
    assert window.childAt(button.geometry().center()) is button
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    assert clicks == [1]


def test_a_second_switch_starts_from_the_shade_on_screen(window, qtbot):
    fade = ThemeCrossfade(window)
    _switch(window, fade)
    qtbot.waitUntil(lambda: fade._cover is not None and fade._cover.new is not None, timeout=3000)
    fade._animation.pause()
    fade._on_progress(0.5)
    before = _shade(window)
    _switch(window, fade, "#000000")
    assert abs(_shade(window) - before) <= 2
    qtbot.waitUntil(lambda: not fade.is_running(), timeout=3000)
    assert _shade(window) == 0


def test_a_new_window_size_ends_it(window, qtbot):
    fade = ThemeCrossfade(window)
    _switch(window, fade)
    window.resize(120, 90)
    fade._fade_when_ready()
    assert not fade.is_running()


@pytest.mark.parametrize("why", ["reduced motion", "hidden window"])
def test_there_is_none(window, why):
    fade = ThemeCrossfade(window, reduced_motion=lambda: why == "reduced motion")
    if why == "hidden window":
        window.hide()
    _switch(window, fade)
    assert not fade.is_running()


def test_the_window_fades_between_light_and_dark_only(main_window_dark, qtbot):
    window = main_window_dark
    window.show()
    fade = window._theme_crossfade
    window.theme_manager.apply(persist=False)  # the same theme again
    assert not fade.is_running()
    window._toggle_theme()
    assert fade.is_running()
    qtbot.waitUntil(lambda: not fade.is_running(), timeout=3000)
    ids = {d.base_mode: i for i, d in window.theme_manager.list_schemes().items()}
    other = ids["light" if window._is_dark_theme else "dark"]
    window.theme_manager.apply(scheme_id=other, persist=False)  # as Settings does it
    assert fade.is_running()
    fade.stop()
