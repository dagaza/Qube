"""The theme's stylesheet on the windows, and what keeps a theme switch fast (docs/theme_refresh_contract.md)."""

from __future__ import annotations

import pytest
from PyQt6.QtCore import QEvent, QObject, Qt
from PyQt6.QtWidgets import QApplication, QDialog, QLabel, QMenu, QVBoxLayout, QWidget

from core import window_stylesheet
from core.window_stylesheet import apply_window_stylesheet
from ui.main_window import MAIN_STAGE_CONVERSATIONS

_RED, _BLUE = "QLabel { color: #ff0000; }", "QLabel { color: #0000ff; }"


@pytest.fixture
def sheet(_qube_app, monkeypatch):
    """Sets a sheet on the test's own windows only: those that other tests left open take many seconds in CI."""
    others = QApplication.topLevelWidgets()

    class OwnWindows:
        @staticmethod
        def topLevelWidgets() -> list[QWidget]:
            return [window for window in QApplication.topLevelWidgets() if window not in others]

    monkeypatch.setattr(window_stylesheet, "QApplication", OwnWindows)
    monkeypatch.setattr(window_stylesheet, "_current", "")
    return apply_window_stylesheet


def _color(label: QLabel) -> str:
    label.ensurePolished()
    return label.palette().color(label.foregroundRole()).name()


def test_the_application_itself_has_no_stylesheet(main_window_dark):
    """With one there, Qt restyles each widget once for each of its ancestors."""
    main_window_dark._toggle_theme()
    assert QApplication.instance().styleSheet() == ""
    assert main_window_dark.styleSheet() == window_stylesheet._current != ""


def test_a_new_window_without_a_parent_gets_the_sheet_and_follows_it(sheet):
    sheet(_RED)
    dialog = QDialog()
    label = QLabel("x", dialog)
    dialog.ensurePolished()
    assert _color(label) == "#ff0000"
    sheet(_BLUE)
    assert _color(label) == "#0000ff"
    dialog.deleteLater()


def test_a_window_with_its_own_sheet_keeps_it(sheet):
    sheet(_RED)
    menu = QMenu()
    menu.setStyleSheet("QMenu { padding: 3px; }")
    menu.ensurePolished()
    sheet(_BLUE)
    assert menu.styleSheet() == "QMenu { padding: 3px; }"
    menu.deleteLater()


def test_a_widget_that_waits_for_its_place_gets_no_sheet_of_its_own(sheet):
    """It would rank above the styles of the containers that the widget goes into."""
    sheet(_RED)
    window = QWidget(None, Qt.WindowType.Dialog)
    window.ensurePolished()
    label = QLabel("x")
    label.ensurePolished()
    assert label.styleSheet() == ""
    QVBoxLayout(window).addWidget(label)
    assert _color(label) == "#ff0000"
    window.deleteLater()


@pytest.mark.ui
def test_the_start_of_a_tour_builds_no_page(fresh_main_window):
    """The welcome tour starts by itself after a first start and used to build Library and Settings."""
    fresh_main_window._start_tour(fresh_main_window._local_llm_tour)
    fresh_main_window.finish_active_tour()
    assert fresh_main_window._main_stage_built == {MAIN_STAGE_CONVERSATIONS}


class _StyleChanges(QObject):
    """Counts how often the widgets of one window are restyled, not those of windows that other tests left behind."""

    def __init__(self, window: QWidget) -> None:
        super().__init__()
        self.window, self.count = window, 0

    def eventFilter(self, watched, event) -> bool:
        if event.type() == QEvent.Type.StyleChange and isinstance(watched, QWidget) and watched.window() is self.window:
            self.count += 1
        return False


@pytest.mark.ui
def test_a_theme_switch_restyles_each_widget_only_a_few_times(main_window_dark):
    """A count, as a time depends on the computer: about 3 for each widget; over 10 with the sheet on the application."""
    main_window_dark.ensure_settings_view()
    app, changes = QApplication.instance(), _StyleChanges(main_window_dark)
    main_window_dark._toggle_theme()
    app.installEventFilter(changes)
    try:
        main_window_dark._toggle_theme()
    finally:
        app.removeEventFilter(changes)
    widgets = [widget for widget in main_window_dark.findChildren(QWidget) if widget.window() is main_window_dark]
    assert len(widgets) > 500
    assert len(widgets) < changes.count < 6 * len(widgets)


def test_a_hidden_page_takes_the_theme_when_it_is_opened(main_window_dark, qtbot):
    """Not right after the switch: that froze the window a second time."""
    window = main_window_dark
    window._route_view(1, window.nav_library)
    window._route_view(0, window.nav_chat)
    refreshed = []
    refresh = window._refresh_stage_theme
    window._refresh_stage_theme = lambda index, is_dark: (refreshed.append((index, is_dark)), refresh(index, is_dark))

    window._toggle_theme()
    qtbot.wait(50)
    assert [index for index, _ in refreshed] == [0]

    window._route_view(1, window.nav_library)
    assert refreshed[1:] == [(1, False)]
    window._route_view(0, window.nav_chat)
    window._route_view(1, window.nav_library)
    assert len(refreshed) == 2, "once is enough"
