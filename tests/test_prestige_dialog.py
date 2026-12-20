"""U4g (user-instructions plan; UV110, UD79): Enter in a PrestigeDialog with a text field confirms it, as a click on
the confirm button does; in a dialog without a field, Enter still cancels.

Each dialog runs as a user meets it: ``exec()``, with the keys pressed once it shows. All texts are made up.
"""

from __future__ import annotations

import pytest
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QPushButton, QWidget

from ui.components.prestige_dialog import PrestigeDialog

pytestmark = pytest.mark.ui

KEYS = [Qt.Key.Key_Return, Qt.Key.Key_Enter]  # the main key and the keypad's


@pytest.fixture
def host(_qube_app):
    widget = QWidget()
    widget.show()
    yield widget
    widget.close()


def _dialog(host: QWidget, *, is_input: bool) -> PrestigeDialog:
    if is_input:
        return PrestigeDialog(host, "New folder", "Name the folder.", is_input=True, default_text="Reading list",
                              confirm_text="CREATE")
    return PrestigeDialog(host, "Delete folder", "Delete the folder?", confirm_text="DELETE")


def _run(dialog: PrestigeDialog, action) -> dict:
    """``exec()`` the dialog; once it shows, do ``action`` to it. A dialog the action leaves open is closed, and said."""
    outcome: dict = {}

    def act(tries: int = 200) -> None:
        if not dialog.isVisible():
            if tries:
                QTimer.singleShot(5, lambda: act(tries - 1))
            return
        action(dialog)
        outcome["left_open"] = dialog.isVisible()
        if outcome["left_open"]:
            dialog.reject()

    QTimer.singleShot(0, act)
    outcome["exec"] = dialog.exec()
    return outcome


def _buttons(dialog: PrestigeDialog) -> dict[str, QPushButton]:
    return {button.text(): button for button in dialog.findChildren(QPushButton)}


@pytest.mark.parametrize("key", KEYS, ids=["return", "keypad-enter"])
def test_enter_in_the_field_confirms_and_gives_the_text(host, key) -> None:
    def type_and_press(dialog: PrestigeDialog) -> None:
        dialog.field.setText("  Reading list 2 ")
        QTest.keyClick(dialog.field, key)

    outcome = _run(_dialog(host, is_input=True), type_and_press)
    assert outcome == {"left_open": False, "exec": "Reading list 2"}


@pytest.mark.parametrize("key", KEYS, ids=["return", "keypad-enter"])
def test_enter_in_a_dialog_without_a_field_still_cancels(host, key) -> None:
    def press(dialog: PrestigeDialog) -> None:
        QTest.keyClick(QApplication.focusWidget() or dialog, key)

    outcome = _run(_dialog(host, is_input=False), press)
    assert outcome == {"left_open": False, "exec": None}


@pytest.mark.parametrize("is_input", [True, False], ids=["with-a-field", "without"])
def test_only_a_dialog_with_a_field_makes_its_confirm_button_the_default(host, is_input) -> None:
    seen: dict = {}

    def look(dialog: PrestigeDialog) -> None:
        seen.update({text: button.isDefault() for text, button in _buttons(dialog).items()})
        dialog.reject()

    _run(_dialog(host, is_input=is_input), look)
    confirm = "CREATE" if is_input else "DELETE"
    assert seen[confirm] is is_input
    assert not (is_input and seen["CANCEL"])


def test_a_click_on_cancel_still_cancels_what_was_typed(host) -> None:
    def type_and_cancel(dialog: PrestigeDialog) -> None:
        dialog.field.setText("Reading list 2")
        _buttons(dialog)["CANCEL"].click()

    assert _run(_dialog(host, is_input=True), type_and_cancel) == {"left_open": False, "exec": None}


def test_a_click_on_the_confirm_button_still_confirms(host) -> None:
    def type_and_click(dialog: PrestigeDialog) -> None:
        dialog.field.setText("Reading list 2")
        _buttons(dialog)["CREATE"].click()

    assert _run(_dialog(host, is_input=True), type_and_click) == {"left_open": False, "exec": "Reading list 2"}
