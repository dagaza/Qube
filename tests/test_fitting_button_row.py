"""The buttons above the message field stay readable in a narrow window."""
from __future__ import annotations

import pytest
from PyQt6.QtWidgets import QApplication, QPushButton, QSizePolicy

from ui.components.fitting_button_row import FittingButtonRow


@pytest.fixture
def row(_qube_app):
    buttons = [QPushButton(name) for name in ("Web", "Evidence", "Trusted", "Deep Research", "Think")]
    for button in buttons:
        button.setStyleSheet("padding: 6px 12px; font-weight: bold;")
        button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
    row = FittingButtonRow(buttons, {buttons[3]: "Research"})
    row.buttons = buttons
    row.show()
    QApplication.processEvents()
    yield row
    row.hide()
    row.deleteLater()


def at(row: FittingButtonRow, width: int) -> tuple[str, int]:
    """The changing button's name and the room between two buttons. No button may be narrower than its text needs."""
    row.resize(width, row.sizeHint().height())
    for _ in range(3):
        QApplication.processEvents()
    shown = [button for button in row.buttons if not button.isHidden()]
    assert all(button.width() >= button.sizeHint().width() for button in shown)
    assert shown[-1].geometry().right() < width
    return row.buttons[3].text(), shown[1].x() - shown[0].geometry().right() - 1


def test_it_takes_the_room_there_is(row) -> None:
    needed = sum(button.sizeHint().width() for button in row.buttons)
    assert at(row, needed + 32) == ("Deep Research", 8)
    assert at(row, needed + 31) == ("Deep Research", 4)
    assert at(row, needed + 16) == ("Deep Research", 4)
    assert at(row, needed + 15) == ("Research", 4)
    assert row.buttons[3].accessibleName() == "Deep Research"
    assert at(row, needed + 32) == ("Deep Research", 8), "and back"


def test_a_button_that_comes_or_goes(row) -> None:
    """Think is only there for a model that can think."""
    needed = sum(button.sizeHint().width() for button in row.buttons)
    row.buttons[4].hide()
    assert at(row, needed) == ("Deep Research", 8)
    row.buttons[4].show()
    QApplication.processEvents()
    assert row.buttons[3].text() == "Research"
