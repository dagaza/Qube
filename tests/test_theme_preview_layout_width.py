"""Measure theme preview layout widths at minimum window size."""

from __future__ import annotations

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QFrame, QScrollArea, QVBoxLayout

from ui.components.theme_preview_panel import (
    _PREVIEW_LAYOUT_MIN_WIDTH,
    _SETTINGS_SECTION_CARD,
    ThemeComponentsPreviewPanel,
    ThemeLibraryPreviewPanel,
    ThemePreviewPanel,
    _design_preview_width_at_min_window,
    _preview_card_inner_width,
    _preview_scroll_viewport_width,
)


@pytest.mark.parametrize("panel_type", [ThemePreviewPanel, ThemeComponentsPreviewPanel, ThemeLibraryPreviewPanel])
def test_the_preview_follows_the_visible_part_of_the_page(main_window, qtbot, panel_type):
    """A card with a minimum width keeps its size when the page gets narrower, such as when a scroll bar appears."""
    panel = panel_type()
    card = QFrame()
    card.setObjectName(_SETTINGS_SECTION_CARD)
    card.setMinimumWidth(500)
    QVBoxLayout(card).addWidget(panel)
    page = QScrollArea()
    page.setWidgetResizable(True)
    page.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    page.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    page.setWidget(card)
    page.resize(420, 400)
    page.show()
    panel.apply_theme(main_window.theme_manager.current)
    try:
        for width in (420, 400, 440):
            page.resize(width, 400)
            qtbot.waitUntil(lambda: panel.width() == _preview_scroll_viewport_width(panel), timeout=2000)
    finally:
        page.close()
        page.deleteLater()


def _wait_for_preview_card_layout(qtbot, panel) -> int:
    """Wait until the settings card has a stable inner width for assertions."""

    def ready() -> bool:
        card_inner = _preview_card_inner_width(panel)
        return (
            card_inner is not None
            and card_inner >= _PREVIEW_LAYOUT_MIN_WIDTH
            and panel.width() > 0
        )

    qtbot.waitUntil(ready, timeout=5000)
    card_inner = _preview_card_inner_width(panel)
    assert card_inner is not None
    return card_inner


def _ensure_window_shown(main_window, qtbot) -> None:
    """Frameless MainWindow ignores pre-show resize; show before measuring layout."""
    if not main_window.isVisible():
        main_window.show()
        qtbot.waitExposed(main_window)


def _hide_window_if_shown(main_window) -> None:
    if main_window.isVisible():
        main_window.hide()


@pytest.fixture(autouse=True)
def _reset_main_window_visibility_after_preview(main_window, request):
    """Avoid leaving the session MainWindow visible for later UI tests."""
    if "main_window" not in request.fixturenames:
        yield
        return
    yield
    _hide_window_if_shown(main_window)


def _open_themes_preview(main_window, qtbot):
    win = main_window
    win._set_tools_pane_expanded(False, animate=False)
    qtbot.wait(50)
    settings = win.ensure_settings_view()
    settings.select_settings_section("appearance.themes")
    settings._ensure_themes_preview_initialized()
    qtbot.wait(200)
    settings._refresh_themes_preview()
    qtbot.wait(200)
    return settings


def _open_themes_library_preview(main_window, qtbot):
    win = main_window
    win._set_tools_pane_expanded(False, animate=False)
    qtbot.wait(50)
    settings = win.ensure_settings_view()
    settings.select_settings_section("appearance.themes")
    settings._ensure_themes_library_preview_initialized()
    qtbot.wait(200)
    settings._refresh_themes_library_preview()
    qtbot.wait(200)
    return settings


def test_theme_preview_fits_settings_card_at_min_window(main_window, qtbot):
    win = main_window
    _ensure_window_shown(win, qtbot)
    win.resize(1200, 950)
    qtbot.wait(50)
    settings = _open_themes_preview(win, qtbot)

    panel = settings.themes_preview_panel
    viewport_w = _preview_scroll_viewport_width(panel) or 0

    design = _design_preview_width_at_min_window()
    card_inner = _wait_for_preview_card_layout(qtbot, panel)
    pixmap = panel._conversations_view.grab()

    assert pixmap.width() == panel.width()
    assert panel.width() <= design + 2
    assert pixmap.width() <= card_inner + 2, (
        f"pixmap={pixmap.width()} card_inner={card_inner} panel={panel.width()} "
        f"viewport={viewport_w} design={design}"
    )
    if viewport_w >= _PREVIEW_LAYOUT_MIN_WIDTH:
        assert pixmap.width() <= viewport_w + 2, (
            f"pixmap={pixmap.width()} viewport={viewport_w} card_inner={card_inner}"
        )


def test_theme_preview_stays_capped_on_wide_window(main_window, qtbot):
    win = main_window
    _ensure_window_shown(win, qtbot)
    win.resize(1600, 950)
    qtbot.wait(50)
    settings = _open_themes_preview(win, qtbot)

    panel = settings.themes_preview_panel
    design = _design_preview_width_at_min_window()
    card_inner = _wait_for_preview_card_layout(qtbot, panel)
    pixmap = panel._conversations_view.grab()

    assert pixmap.width() == panel.width()
    assert panel.width() <= design + 2
    assert card_inner >= design - 2, (
        f"wide window should afford design cap: card_inner={card_inner} design={design}"
    )
    assert pixmap.width() == design
    assert panel.width() == design


def test_library_preview_fits_settings_card_at_min_window(main_window, qtbot):
    win = main_window
    _ensure_window_shown(win, qtbot)
    win.resize(1200, 950)
    qtbot.wait(50)
    settings = _open_themes_library_preview(win, qtbot)

    panel = settings.themes_library_preview_panel
    viewport_w = _preview_scroll_viewport_width(panel) or 0

    design = _design_preview_width_at_min_window()
    card_inner = _wait_for_preview_card_layout(qtbot, panel)
    pixmap = panel._view.grab()

    assert pixmap.width() == panel.width()
    assert panel.width() <= design + 2
    assert pixmap.width() <= card_inner + 2
    if viewport_w >= _PREVIEW_LAYOUT_MIN_WIDTH:
        assert pixmap.width() <= viewport_w + 2


def test_library_preview_stays_capped_on_wide_window(main_window, qtbot):
    win = main_window
    _ensure_window_shown(win, qtbot)
    win.resize(1600, 950)
    qtbot.wait(50)
    settings = _open_themes_library_preview(win, qtbot)

    panel = settings.themes_library_preview_panel
    design = _design_preview_width_at_min_window()
    card_inner = _wait_for_preview_card_layout(qtbot, panel)
    pixmap = panel._view.grab()

    assert pixmap.width() == panel.width()
    assert panel.width() <= design + 2
    assert card_inner >= design - 2, (
        f"wide window should afford design cap: card_inner={card_inner} design={design}"
    )
    assert pixmap.width() == design
    assert panel.width() == design
