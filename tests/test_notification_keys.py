"""Which key presses a notification takes: Enter is its own only while it has the keyboard (Escape always closes it)."""
from __future__ import annotations

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QLineEdit, QPlainTextEdit, QPushButton, QSpinBox, QVBoxLayout, QWidget

from core.app_notification_types import AppNotificationRequest
from ui.components.app_notifications import AppNotificationCenter

FOCUS_DELAY_MS = 120  # a toast asks for the keyboard after 50 ms


class _Window(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.resize(800, 600)
        self.spin = QSpinBox()
        self.spin.setRange(1024, 128000)
        self.spin.setKeyboardTracking(False)
        self.line = QLineEdit()
        self.composer = QPlainTextEdit()
        self.button = QPushButton("Other")
        layout = QVBoxLayout(self)
        for widget in (self.spin, self.line, self.composer, self.button):
            layout.addWidget(widget)
        self.center = AppNotificationCenter(self)
        self.actions: list[str] = []
        self.center.action_triggered.connect(self.actions.append)

    def notify(self, action: str = "open_settings") -> None:
        self.center.show_notification(
            AppNotificationRequest(title="Model loaded on the CPU", body="…", action_label="Open", action_id=action)
        )
        QTest.qWait(FOCUS_DELAY_MS)


@pytest.fixture
def window(_qube_app):
    made = _Window()
    made.show()
    made.activateWindow()
    QTest.qWait(20)
    yield made
    for toast in list(made.center._toasts):
        made.center._remove_toast(toast)
    made.close()
    made.deleteLater()


@pytest.mark.parametrize("name", ["spin", "line", "composer"])
def test_a_notification_leaves_the_keyboard_to_someone_who_is_typing(window, name) -> None:
    field = getattr(window, name)
    field.setFocus()
    window.notify()
    assert QApplication.focusWidget() is field
    QTest.keyClick(field, Qt.Key.Key_Return)
    assert window.actions == []
    assert window.center.has_visible_toasts()


def test_a_half_typed_number_is_not_entered_by_a_notification(window) -> None:
    window.spin.setFocus()
    window.spin.selectAll()
    QTest.keyClicks(window.spin, "1638")
    window.notify()
    assert window.spin.value() == 1024
    QTest.keyClicks(window.spin, "4")
    QTest.keyClick(window.spin, Qt.Key.Key_Return)
    assert window.spin.value() == 16384
    assert window.actions == []


def test_enter_on_a_button_elsewhere_is_not_the_notifications(window) -> None:
    window.notify()
    window.button.setFocus()
    QTest.keyClick(window.button, Qt.Key.Key_Return)
    assert window.actions == []


def test_enter_presses_the_button_when_nobody_is_typing(window) -> None:
    window.button.setFocus()
    window.notify("first")
    window.notify("second")
    QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_Return)
    QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_Return)  # the one below takes over
    assert window.actions == ["second", "first"]


def test_escape_closes_it_from_anywhere(window) -> None:
    window.line.setFocus()
    window.notify()
    QTest.keyClick(window.line, Qt.Key.Key_Escape)
    assert not window.center.has_visible_toasts()
    assert window.actions == []
