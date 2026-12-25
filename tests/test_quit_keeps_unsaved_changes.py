"""Exit and Restart change nothing when the user keeps unsaved changes: Qube goes on, with its tray icon and desktop
companion. The window's methods run on a plain window, with the real dialogs."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication, QDialog, QMainWindow

import ui.components.settings_json_editor_dialog as json_editor
import ui.components.your_skills_dialog as your_skills
import ui.main_window as main_window
from ui.main_window import MainWindow
from ui.open_dialogs import close_open_dialogs


class _Window(QMainWindow):
    _is_dark_theme = True
    _force_app_exit = False
    routing_debug_tool_view = canonical_trace_diff_view = tray_icon = None
    closeEvent = MainWindow.closeEvent
    exit = MainWindow._request_app_exit
    restart = MainWindow.request_application_restart
    _should_hide_to_tray = MainWindow._should_hide_to_tray


@pytest.fixture
def questions(monkeypatch) -> list[bool]:
    """The answers to "Discard your changes?", in order; the last one is given to every later question."""
    answers: list[bool] = [False]
    question = MagicMock()
    question.return_value.exec.side_effect = lambda: answers.pop(0) if len(answers) > 1 else answers[0]
    monkeypatch.setattr(your_skills, "PrestigeDialog", question)
    monkeypatch.setattr(json_editor, "PrestigeDialog", question)
    return answers


@pytest.fixture
def window(qapp, monkeypatch):
    for left_open in QApplication.topLevelWidgets():  # by other tests
        if isinstance(left_open, QDialog):
            left_open.hide()
    window = _Window()
    window.tray_controller = MagicMock(available=True)
    window._companion_controller, window._notification_service = MagicMock(), MagicMock()
    window.left = MagicMock(return_value=True)
    monkeypatch.setattr(QApplication, "quit", window.left)
    monkeypatch.setattr(main_window, "relaunch_and_quit", window.left)
    window.show()
    yield window
    for dialog in window.findChildren(QDialog):
        dialog.hide()
    window._force_app_exit = True
    window.close()


def _skill(window) -> QDialog:
    dialog = your_skills.YourSkillsDialog(window, is_dark=True)
    dialog.body_edit.setPlainText("Write short lines.")
    dialog.setModal(True)
    dialog.show()
    assert dialog.has_unsaved_changes()
    return dialog


def _settings_file(window) -> QDialog:
    dialog = json_editor.SettingsJsonEditorDialog(window, is_dark=True)
    dialog.show()
    dialog._dirty = True
    return dialog


def _nothing_happened(window) -> bool:
    return not (
        window.left.called
        or window._force_app_exit
        or window.tray_controller.hide_tray.called
        or window._companion_controller.shutdown.called
        or window._notification_service.shutdown.called
    )


@pytest.mark.parametrize("way_out", ["exit", "restart"])
@pytest.mark.parametrize("editor", [_skill, _settings_file])
@pytest.mark.parametrize("in_tray", [False, True])
def test_keeping_the_changes_keeps_qube_as_it_was(window, questions, way_out, editor, in_tray) -> None:
    dialog = editor(window)
    if in_tray:
        window.hide()
    getattr(window, way_out)()
    assert _nothing_happened(window) and dialog.isVisible() and window.isVisible() is not in_tray
    questions[:] = [True]
    getattr(window, way_out)()
    assert window.left.call_count == 1 and window._force_app_exit and not dialog.isVisible()


def test_leaving_takes_the_tray_icon_and_the_companion_away(window) -> None:
    window.exit()
    window.tray_controller.hide_tray.assert_called_once_with()
    window._companion_controller.shutdown.assert_called_once_with()
    window.left.assert_called_once_with()


def test_after_a_restart_that_fails_the_close_button_hides_to_the_tray_again(window, monkeypatch) -> None:
    window.left.return_value = False
    monkeypatch.setattr(main_window, "PrestigeDialog", MagicMock())
    window.restart()
    assert not window._force_app_exit and window._should_hide_to_tray()


def test_the_dialog_in_front_is_asked_first(window, questions, monkeypatch) -> None:
    behind, front = _settings_file(window), _skill(window)
    monkeypatch.setattr(QApplication, "topLevelWidgets", lambda: [window, behind, front])  # Qt's order is random
    questions[:] = [True, False]
    window.exit()
    assert not front.isVisible() and behind.isVisible() and _nothing_happened(window)


def test_exit_while_the_question_is_open(window, monkeypatch) -> None:
    """The second Exit closes the question, which keeps the changes."""
    dialog = _skill(window)

    class Question(QDialog):
        def __init__(self, parent, *_args, **_kwargs) -> None:
            super().__init__(parent)

    monkeypatch.setattr(your_skills, "PrestigeDialog", Question)
    QTimer.singleShot(0, window.exit)
    window.exit()
    assert dialog.isVisible() and _nothing_happened(window)


def test_a_dialog_that_only_hides_does_not_hold_qube_back(window) -> None:
    class Hides(QDialog):
        def closeEvent(self, event) -> None:
            event.ignore()
            self.hide()

    Hides(window).show()
    assert close_open_dialogs()
