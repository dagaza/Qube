"""Every notification on screen shows all of its text, however many there are."""
from __future__ import annotations

import pytest
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QLabel, QWidget

from core.app_notification_types import AppNotificationRequest
from ui.components.app_notifications import AppNotificationCenter

BODY = (
    "The model needs about 17.9 GB of graphics memory with your GPU offload layers, but only 9.8 GB is free. Qube loaded "
    "it on the CPU instead, so replies may be slower. To use the GPU more, close other apps and load the model again."
)


@pytest.fixture
def host(_qube_app):
    made = QWidget()
    made.resize(1400, 900)
    made.center = AppNotificationCenter(made)
    made.show()
    yield made
    for toast in list(made.center._toasts):
        made.center._remove_toast(toast)
    made.close()
    made.deleteLater()


def _notify(host, count: int, *, pause_ms: int = 0) -> None:
    for number in range(count):
        host.center.show_notification(
            AppNotificationRequest(title=f"Notification {number}", body=BODY, action_label="Open", action_id="open")
        )
        if pause_ms:
            QTest.qWait(pause_ms)
    QTest.qWait(80)


def _shown(host) -> list:
    return [toast for toast in host.center._toasts if toast.isVisible()]


def _assert_readable(host) -> None:
    """All text has its height, nothing overlaps, and all of it is inside the window."""
    bottom = 0
    for toast in _shown(host):
        assert toast.y() >= bottom
        bottom = toast.y() + toast.height()
        for label in toast.findChildren(QLabel):
            if label.wordWrap():
                assert label.height() >= label.heightForWidth(label.width())
        button = toast._action_btn
        assert button.height() >= button.minimumSizeHint().height()
    assert bottom <= host.center.height()
    assert host.rect().contains(host.center.geometry())


@pytest.mark.parametrize("pause_ms", [0, 100])
@pytest.mark.parametrize("count", [1, 2, 4])
def test_all_of_the_text_is_shown(host, count, pause_ms) -> None:
    _notify(host, count, pause_ms=pause_ms)
    assert len(_shown(host)) == count
    _assert_readable(host)


def test_a_small_window_shows_the_newest_and_the_others_when_there_is_room(host) -> None:
    _notify(host, 1)
    one = host.center._toasts[0].height()
    host.resize(1400, 2 * one + 60)
    _notify(host, 3)
    newest = host.center._toasts[-2:]
    assert _shown(host) == newest
    _assert_readable(host)
    host.center._remove_toast(newest[-1])
    QTest.qWait(20)
    assert len(_shown(host)) == 2
    _assert_readable(host)


def test_notifications_from_while_the_window_was_closed(host) -> None:
    host.hide()
    _notify(host, 2)
    host.show()
    QTest.qWait(20)
    assert len(_shown(host)) == 2
    _assert_readable(host)


def test_notifications_stay_inside_a_window_that_changes_its_size(host) -> None:
    """The system does that, too: Windows makes a window fit the screen after it was shown."""
    _notify(host, 2)
    for width, height in ((1028, 600), (700, 500), (1200, 800)):
        host.resize(width, height)
        QTest.qWait(20)
        _assert_readable(host)
        assert host.center.geometry().right() > host.width() - 30  # the system may allow less than asked


def test_a_longer_text_in_a_notification_that_is_shown_already(host) -> None:
    for body in ("Short.", BODY):
        host.center.show_notification(
            AppNotificationRequest(title="Same", body=body, action_label="Open", action_id="open", dedupe_key="k")
        )
        QTest.qWait(20)
    assert len(_shown(host)) == 1
    _assert_readable(host)


def test_a_button_shows_its_ampersand(host) -> None:
    host.center.show_notification(
        AppNotificationRequest(title="Title", body="Body", action_label="Open AI & Models", action_id="open")
    )
    assert host.center._toasts[0]._action_btn.text() == "Open AI && Models"  # Qt draws "&&" as "&"
