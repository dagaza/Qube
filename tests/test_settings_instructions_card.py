"""U4a (user-instructions plan §5.11; UD64, UD68): the Custom instructions card in Settings → AI & Models.

Every test uses a store in a temporary folder, so no test sees another's file. All texts are made up.
"""

from __future__ import annotations

import json

import pytest
from PyQt6.QtCore import QEvent, QMimeData, Qt
from PyQt6.QtGui import QFocusEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QVBoxLayout, QWidget

import core.user_instructions.store as store_mod
from core.user_instructions.store import InstructionStore, LoadProblem, StoreWriteError
from core.user_instructions.types import MAX_BODY_CHARS
from ui.views.settings.handlers.instructions import (
    CHOICE_FAILED_TEXT,
    OVER_CAP_TEXT,
    PROBLEM_TEXTS,
    SAVE_FAILED_TEXT,
    InstructionsHandlersMixin,
)
from ui.views.settings.handlers.prestige_menu import PrestigeMenuMixin
from ui.views.settings.sections.ai_models_instructions import (
    EDITOR_PLACEHOLDER,
    EDITOR_PLACEHOLDER_NONE,
    NONE_PROFILE_LABEL,
    build_instructions_card,
)

pytestmark = pytest.mark.ui

STORE_NAME = "instruction_profiles.json"


class _Host(QWidget, PrestigeMenuMixin, InstructionsHandlersMixin):
    """The parts of SettingsView the card needs."""

    def __init__(self) -> None:
        super().__init__()
        self._current_settings_section_id = "ai.models"
        self._settings_section_cards = []
        self._settings_collapsible_cards_by_section = {}


@pytest.fixture
def store_path(tmp_path, monkeypatch):
    path = tmp_path / STORE_NAME
    monkeypatch.setattr(store_mod, "_store", InstructionStore(path))
    return path


def _store() -> InstructionStore:
    return store_mod.get_instruction_store()


def _write_file(path, profiles, *, active=None, version=1) -> None:
    path.write_text(
        json.dumps({"schema_version": version, "active_profile_id": active, "profiles": profiles}),
        encoding="utf-8",
    )


def _entry(pid: str, name: str, body: str) -> dict:
    return {"id": pid, "name": name, "body": body, "created_at": "2026-12-20T00:00:00Z", "updated_at": ""}


@pytest.fixture
def make_card(_qube_app, store_path):
    hosts = []

    def make() -> _Host:
        host = _Host()
        layout = QVBoxLayout(host)
        layout.addWidget(build_instructions_card(host, is_dark=True))
        host.resize(700, 500)
        host.show()
        QApplication.processEvents()
        hosts.append(host)
        return host

    yield make
    for host in hosts:
        host._instructions_save_timer.stop()
        host.close()
        host.deleteLater()
    QApplication.processEvents()


def _choose(host: _Host, label: str) -> None:
    """Click the selector's entry, as a user does."""
    list_widget = host.instructions_profile_selector.menu().actions()[0].defaultWidget()
    rows = [list_widget.item(i).text() for i in range(list_widget.count())]
    list_widget.itemClicked.emit(list_widget.item(rows.index(label)))
    QApplication.processEvents()


def _menu_labels(host: _Host) -> list[str]:
    list_widget = host.instructions_profile_selector.menu().actions()[0].defaultWidget()
    return [list_widget.item(i).text() for i in range(list_widget.count())]


def _focus_out(host: _Host) -> None:
    QApplication.sendEvent(host.instructions_editor, QFocusEvent(QEvent.Type.FocusOut))


def _body(pid: str) -> str:
    return next(p.body for p in _store().list_profiles() if p.id == pid)


def _type_at_end(host: _Host, text: str) -> None:
    editor = host.instructions_editor
    cursor = editor.textCursor()
    cursor.movePosition(cursor.MoveOperation.End)
    editor.setTextCursor(cursor)
    QTest.keyClicks(editor, text)


def _paste(host: _Host, text: str) -> None:
    mime = QMimeData()
    mime.setText(text)
    host.instructions_editor.insertFromMimeData(mime)


# -- the selector ---------------------------------------------------------------


def test_selector_lists_none_then_the_profiles_in_the_stores_order(make_card):
    _store().create_profile("Work", "Reply in British English.")
    _store().create_profile("Home", "Keep it short.")
    host = make_card()
    assert _menu_labels(host) == [NONE_PROFILE_LABEL, "Work", "Home"]
    assert host.instructions_profile_selector.text() == NONE_PROFILE_LABEL
    assert not host.instructions_editor.isEnabled()
    assert host.instructions_editor.placeholderText() == EDITOR_PLACEHOLDER_NONE


def test_choosing_a_profile_makes_it_active_and_loads_its_text(make_card):
    work = _store().create_profile("Work", "Reply in British English.")
    host = make_card()
    _choose(host, "Work")
    assert _store().active_profile_id == work.id
    assert host.instructions_profile_selector.text() == "Work"
    assert host.instructions_editor.isEnabled()
    assert host.instructions_editor.toPlainText() == "Reply in British English."


def test_the_active_profile_is_shown_when_the_card_is_built(make_card):
    work = _store().create_profile("Work", "Use metric units.")
    _store().set_active(work.id)
    host = make_card()
    assert host.instructions_profile_selector.text() == "Work"
    assert host.instructions_editor.toPlainText() == "Use metric units."


def test_none_disables_the_editor_and_keeps_every_profile(make_card):
    work = _store().create_profile("Work", "Reply in British English.")
    _store().set_active(work.id)
    host = make_card()
    _choose(host, NONE_PROFILE_LABEL)
    assert _store().active_profile_id is None
    assert [p.name for p in _store().list_profiles()] == ["Work"]
    assert _body(work.id) == "Reply in British English."
    assert not host.instructions_editor.isEnabled()
    assert host.instructions_editor.toPlainText() == ""


def test_an_empty_profile_shows_the_examples(make_card):
    blank = _store().create_profile("Blank")
    _store().set_active(blank.id)
    host = make_card()
    assert host.instructions_editor.placeholderText() == EDITOR_PLACEHOLDER
    assert "British English" in EDITOR_PLACEHOLDER


def test_a_profile_named_like_none_is_chosen_by_its_row(make_card):
    twin = _store().create_profile(NONE_PROFILE_LABEL, "Answer in French.")
    host = make_card()
    list_widget = host.instructions_profile_selector.menu().actions()[0].defaultWidget()
    list_widget.itemClicked.emit(list_widget.item(1))
    QApplication.processEvents()
    assert _store().active_profile_id == twin.id
    assert host.instructions_editor.toPlainText() == "Answer in French."


def test_switching_saves_the_shown_text_first(make_card):
    work = _store().create_profile("Work", "One.")
    _store().create_profile("Home", "Two.")
    _store().set_active(work.id)
    host = make_card()
    _type_at_end(host, " More.")
    _choose(host, "Home")  # within the pause
    assert _body(work.id) == "One. More."
    assert host.instructions_editor.toPlainText() == "Two."


def test_a_failed_choice_keeps_the_card_as_it_was(make_card, monkeypatch):
    work = _store().create_profile("Work", "One.")
    host = make_card()

    def fail(_pid):
        raise StoreWriteError("disk full")

    monkeypatch.setattr(_store(), "set_active", fail)
    _choose(host, "Work")
    assert host.instructions_profile_selector.text() == NONE_PROFILE_LABEL
    assert host.instructions_status_label.text() == CHOICE_FAILED_TEXT
    assert _store().active_profile_id is None
    assert work.id


# -- the counter and the cap (UD68) ----------------------------------------------


def test_the_counter_counts_the_text_as_it_will_be_saved(make_card):
    work = _store().create_profile("Work", "Short.")
    _store().set_active(work.id)
    host = make_card()
    assert host.instructions_counter_label.text() == f"6 / {MAX_BODY_CHARS:,}"
    _type_at_end(host, "   ")  # trailing spaces are not saved, so not counted
    assert host.instructions_counter_label.text() == f"6 / {MAX_BODY_CHARS:,}"


def test_typing_past_the_cap_is_blocked_and_the_counter_shows_why(make_card):
    work = _store().create_profile("Work", "a" * (MAX_BODY_CHARS - 2))
    _store().set_active(work.id)
    host = make_card()
    _type_at_end(host, "bcde")
    assert host.instructions_editor.toPlainText() == "a" * (MAX_BODY_CHARS - 2) + "bc"
    assert host.instructions_counter_label.text() == f"{MAX_BODY_CHARS:,} / {MAX_BODY_CHARS:,}"
    assert host.instructions_counter_label.objectName() == "InstructionsWarning"
    host._end_instructions_counter_flash()
    assert host.instructions_counter_label.objectName() == "SettingsHint"


def test_text_after_a_line_break_at_the_cap_is_blocked_but_deleting_is_not(make_card):
    work = _store().create_profile("Work", "a" * MAX_BODY_CHARS)
    _store().set_active(work.id)
    host = make_card()
    editor = host.instructions_editor
    _type_at_end(host, "")
    QTest.keyClick(editor, Qt.Key.Key_Return)  # a line break at the end isn't saved, so it fits
    QTest.keyClick(editor, Qt.Key.Key_X)  # the letter after it would be the 4,002nd character
    assert editor.toPlainText() == "a" * MAX_BODY_CHARS + "\n"
    QTest.keyClick(editor, Qt.Key.Key_Backspace)
    QTest.keyClick(editor, Qt.Key.Key_Backspace)
    assert editor.toPlainText() == "a" * (MAX_BODY_CHARS - 1)


def test_a_paste_over_the_cap_inserts_what_fits_and_says_so(make_card):
    blank = _store().create_profile("Blank")
    _store().set_active(blank.id)
    host = make_card()
    _paste(host, "x" * (MAX_BODY_CHARS + 500))
    assert host.instructions_editor.toPlainText() == "x" * MAX_BODY_CHARS
    assert host.instructions_status_label.text() == "Only the first 4,000 characters were pasted"
    assert host.instructions_status_label.isVisible()
    host.instructions_editor.undo()
    assert host.instructions_editor.toPlainText() == ""


def test_a_paste_into_text_says_how_much_was_pasted(make_card):
    work = _store().create_profile("Work", "b" * 1000)
    _store().set_active(work.id)
    host = make_card()
    _type_at_end(host, "")
    _paste(host, "y" * 5000)
    assert len(host.instructions_editor.toPlainText()) == MAX_BODY_CHARS
    assert host.instructions_status_label.text() == "Only the first 3,000 characters were pasted"


def test_the_clipboard_paste_goes_through_the_cap(make_card):
    blank = _store().create_profile("Blank")
    _store().set_active(blank.id)
    host = make_card()
    QApplication.clipboard().setText("z" * (MAX_BODY_CHARS + 10))
    host.instructions_editor.paste()
    assert host.instructions_editor.toPlainText() == "z" * MAX_BODY_CHARS


def test_a_stored_text_over_the_cap_shows_in_full_and_waits_to_be_saved(make_card, store_path, qtbot):
    long_body = "c" * (MAX_BODY_CHARS + 100)
    _write_file(store_path, [_entry("p-long", "Long", long_body)], active="p-long")
    host = make_card()
    editor = host.instructions_editor
    assert editor.toPlainText() == long_body
    assert host.instructions_counter_label.text() == f"{MAX_BODY_CHARS + 100:,} / {MAX_BODY_CHARS:,}"
    assert host.instructions_counter_label.objectName() == "InstructionsWarning"
    assert host.instructions_status_label.text() == OVER_CAP_TEXT

    _type_at_end(host, "d")  # makes it longer: blocked
    assert editor.toPlainText() == long_body
    for _ in range(50):  # shorter, still over the cap: not saved
        QTest.keyClick(editor, Qt.Key.Key_Backspace)
    qtbot.wait(700)
    assert _body("p-long") == long_body
    assert host.instructions_status_label.text() == OVER_CAP_TEXT
    _choose(host, NONE_PROFILE_LABEL)  # switching would lose the edit: refused
    assert _store().active_profile_id == "p-long"

    for _ in range(50):
        QTest.keyClick(editor, Qt.Key.Key_Backspace)
    qtbot.wait(700)
    assert _body("p-long") == "c" * MAX_BODY_CHARS
    assert host.instructions_status_label.text() == ""


def test_over_the_cap_an_edit_that_shortens_the_text_is_allowed(make_card, store_path):
    long_body = "e" * (MAX_BODY_CHARS + 100)
    _write_file(store_path, [_entry("p-long", "Long", long_body)], active="p-long")
    host = make_card()
    editor = host.instructions_editor
    cursor = editor.textCursor()
    cursor.setPosition(0)
    cursor.setPosition(10, cursor.MoveMode.KeepAnchor)  # select 10 characters
    editor.setTextCursor(cursor)
    QTest.keyClicks(editor, "f")  # replaces them: 9 fewer
    assert editor.toPlainText() == "f" + "e" * (MAX_BODY_CHARS + 90)


# -- saving -------------------------------------------------------------------------


def test_saves_after_the_pause(make_card, qtbot):
    work = _store().create_profile("Work", "One.")
    _store().set_active(work.id)
    host = make_card()
    _type_at_end(host, " Two.")
    assert _body(work.id) == "One."
    assert host._instructions_save_timer.isActive()
    qtbot.waitUntil(lambda: _body(work.id) == "One. Two.", timeout=2000)


def test_saves_on_focus_out(make_card):
    work = _store().create_profile("Work", "One.")
    _store().set_active(work.id)
    host = make_card()
    _type_at_end(host, " Two.")
    _focus_out(host)
    assert _body(work.id) == "One. Two."
    assert not host._instructions_save_timer.isActive()


def test_saves_when_flushed_as_on_hide_and_quit(make_card):
    work = _store().create_profile("Work", "One.")
    _store().set_active(work.id)
    host = make_card()
    _type_at_end(host, " Two.")
    assert host._flush_instructions_save() is True
    assert _body(work.id) == "One. Two."


def test_quitting_qube_saves(make_card):
    app = QApplication.instance()
    before = app.receivers(app.aboutToQuit)
    make_card()
    assert app.receivers(app.aboutToQuit) == before + 1


def test_no_save_without_a_change(make_card, monkeypatch):
    work = _store().create_profile("Work", "One.")
    _store().set_active(work.id)
    host = make_card()
    calls = []
    monkeypatch.setattr(_store(), "update_body", lambda pid, body: calls.append((pid, body)))
    _focus_out(host)
    host._flush_instructions_save()
    _type_at_end(host, "   ")  # only trailing spaces: the saved text would be the same
    _focus_out(host)
    assert calls == []


def test_a_failed_save_keeps_the_text_and_tries_again(make_card, monkeypatch, qtbot):
    work = _store().create_profile("Work", "One.")
    _store().set_active(work.id)
    host = make_card()
    real_update = _store().update_body
    fails = {"left": 1}

    def flaky(pid, body):
        if fails["left"]:
            fails["left"] -= 1
            raise StoreWriteError("locked")
        real_update(pid, body)

    monkeypatch.setattr(_store(), "update_body", flaky)
    _type_at_end(host, " Two.")
    _focus_out(host)
    assert host.instructions_editor.toPlainText() == "One. Two."
    assert host.instructions_status_label.text() == SAVE_FAILED_TEXT
    assert _body(work.id) == "One."

    _type_at_end(host, " Three.")  # the next pause tries again
    qtbot.waitUntil(lambda: _body(work.id) == "One. Two. Three.", timeout=2000)
    assert host.instructions_status_label.text() == ""


def test_a_failed_save_blocks_switching_so_nothing_is_lost(make_card, monkeypatch):
    work = _store().create_profile("Work", "One.")
    _store().create_profile("Home", "Two.")
    _store().set_active(work.id)
    host = make_card()

    def fail(pid, body):
        raise StoreWriteError("locked")

    monkeypatch.setattr(_store(), "update_body", fail)
    _type_at_end(host, " Edited.")
    _choose(host, "Home")
    assert _store().active_profile_id == work.id
    assert host.instructions_editor.toPlainText() == "One. Edited."
    assert host.instructions_status_label.text() == SAVE_FAILED_TEXT


# -- load problems (§5.2) -------------------------------------------------------------


def test_a_damaged_file_is_set_aside_and_said_once(make_card, store_path):
    store_path.write_text("{not json", encoding="utf-8")
    host = make_card()
    assert _store().load_problem is LoadProblem.DAMAGED
    assert host.instructions_problem_row.isVisible()
    assert host.instructions_problem_label.text() == PROBLEM_TEXTS[LoadProblem.DAMAGED]
    assert host.instructions_problem_dismiss_btn.isVisible()
    assert host.instructions_profile_selector.isEnabled()
    host.instructions_problem_dismiss_btn.click()
    assert not host.instructions_problem_row.isVisible()


def test_a_partly_damaged_file_keeps_the_rest(make_card, store_path):
    _write_file(store_path, [_entry("p-ok", "Work", "One."), {"id": 7}], active="p-ok")
    host = make_card()
    assert host.instructions_problem_label.text() == PROBLEM_TEXTS[LoadProblem.PARTLY_DAMAGED]
    assert host.instructions_editor.toPlainText() == "One."
    assert not host.instructions_editor.isReadOnly()


def test_a_newer_file_is_read_only(make_card, store_path):
    _write_file(store_path, [_entry("p-new", "Work", "One.")], active="p-new", version=99)
    host = make_card()
    assert host.instructions_problem_label.text() == PROBLEM_TEXTS[LoadProblem.NEWER]
    assert host.instructions_editor.toPlainText() == "One."
    assert host.instructions_editor.isReadOnly()
    assert not host.instructions_profile_selector.isEnabled()
    assert not host.instructions_problem_dismiss_btn.isVisible()  # the line says why it is read-only
    host._dismiss_instructions_problem()
    assert host.instructions_problem_row.isVisible()
    assert host._flush_instructions_save() is True


def test_an_unreadable_file_is_read_only(make_card, store_path):
    store_path.mkdir()  # reading it fails with an OSError, as a locked file does
    host = make_card()
    assert _store().load_problem is LoadProblem.UNREADABLE
    assert host.instructions_problem_label.text() == PROBLEM_TEXTS[LoadProblem.UNREADABLE]
    assert host.instructions_editor.isReadOnly()
    assert not host.instructions_profile_selector.isEnabled()


# -- in Settings ----------------------------------------------------------------------


def _page_card(widget: QWidget) -> tuple[QWidget, QWidget]:
    """The AI & Models page, and the card on it that holds ``widget``."""
    child, parent = widget, widget.parentWidget()
    while parent is not None and parent.objectName() != "SettingsFormContainer":
        child, parent = parent, parent.parentWidget()
    assert parent is not None, "not on a settings page"
    return parent, child


def test_the_card_sits_between_generation_and_chat_style_and_saves_on_hide(main_window, store_path):
    from PyQt6.QtGui import QHideEvent

    settings = main_window.peek_settings_view()
    if settings is None:
        main_window.nav_settings.click()
        settings = main_window.peek_settings_view()
    settings._ensure_section_built("ai.models")
    page, instructions = _page_card(settings.instructions_editor)
    _, generation = _page_card(settings.llm_presence_penalty_spin)
    _, chat_style = _page_card(settings.chat_personality_toggle)
    layout = page.layout()
    assert layout.indexOf(generation) + 1 == layout.indexOf(instructions)
    assert layout.indexOf(instructions) + 1 == layout.indexOf(chat_style)

    work = _store().create_profile("Work", "One.")
    _store().set_active(work.id)
    settings._refresh_instructions_card()  # the section may have been built with another store
    assert settings.instructions_editor.toPlainText() == "One."
    _type_at_end(settings, " Two.")
    settings.hideEvent(QHideEvent())
    assert _body(work.id) == "One. Two."
    settings._instructions_save_timer.stop()


# -- managing profiles (U4d) -----------------------------------------------------------

import ui.views.settings.handlers.instructions as instructions_mod  # noqa: E402
from ui.views.settings.handlers.instructions import (  # noqa: E402
    LIMIT_TEXT,
    NAME_ERROR_TEXTS,
    PROFILES_CHANGE_FAILED_TEXT,
    delete_message,
    free_profile_name,
)


class _Dialogs:
    """Stands in for PrestigeDialog: answers in order, and records what each dialog said."""

    def __init__(self, answers) -> None:
        self.answers = list(answers)
        self.calls: list[tuple[str, str, dict]] = []

    def __call__(self, _parent, title, message, **kwargs):
        outer = self

        class _Dialog:
            def exec(self):
                outer.calls.append((title, message, kwargs))
                return outer.answers.pop(0)

        return _Dialog()


@pytest.fixture
def dialogs(monkeypatch):
    def install(*answers) -> _Dialogs:
        stand_in = _Dialogs(answers)
        monkeypatch.setattr(instructions_mod, "PrestigeDialog", stand_in)
        return stand_in

    return install


def _names() -> list[str]:
    return [p.name for p in _store().list_profiles()]


def _active_name() -> str | None:
    active = _store().active_profile_id
    return next((p.name for p in _store().list_profiles() if p.id == active), None)


def test_new_makes_a_blank_active_profile_with_the_cursor_in_the_editor(make_card, dialogs):
    host = make_card()
    asked = dialogs("New profile")
    host.instructions_new_btn.click()
    assert _names() == ["New profile"]
    assert _active_name() == "New profile"
    title, message, kwargs = asked.calls[0]
    assert kwargs["is_input"] is True and kwargs["default_text"] == "New profile"
    editor = host.instructions_editor
    assert editor.isEnabled() and editor.toPlainText() == ""
    assert editor.placeholderText() == EDITOR_PLACEHOLDER
    assert host.instructions_profile_selector.text() == "New profile"
    assert _menu_labels(host) == [NONE_PROFILE_LABEL, "New profile"]


def test_new_offers_the_next_free_name(make_card, dialogs):
    _store().create_profile("new profile")
    host = make_card()
    asked = dialogs(None)
    host.instructions_new_btn.click()
    assert asked.calls[0][2]["default_text"] == "New profile 2"
    assert free_profile_name(["New profile", "New Profile 2"]) == "New profile 3"


def test_a_refused_name_opens_the_dialog_again_with_the_reason(make_card, dialogs):
    _store().create_profile("Work")
    host = make_card()
    too_long = "n" * (instructions_mod.MAX_NAME_CHARS + 1)
    asked = dialogs("", too_long, "work", "Notes")
    host.instructions_new_btn.click()
    messages = [message for _title, message, _kwargs in asked.calls]
    assert messages[0] == instructions_mod.NEW_MESSAGE
    assert messages[1].startswith(NAME_ERROR_TEXTS["name_empty"])
    assert messages[2].startswith(NAME_ERROR_TEXTS["name_too_long"])
    assert messages[3].startswith("A profile with this name already exists.")
    assert asked.calls[3][2]["default_text"] == "work"  # the name as typed
    assert _names() == ["Work", "Notes"]
    assert _active_name() == "Notes"


def test_cancelling_new_changes_nothing(make_card, dialogs):
    work = _store().create_profile("Work", "One.")
    _store().set_active(work.id)
    host = make_card()
    dialogs(None)
    host.instructions_new_btn.click()
    assert _names() == ["Work"]
    assert _active_name() == "Work"
    assert host.instructions_editor.toPlainText() == "One."


def test_new_saves_the_shown_text_first(make_card, dialogs):
    work = _store().create_profile("Work", "One.")
    _store().set_active(work.id)
    host = make_card()
    _type_at_end(host, " Two.")
    dialogs("Home")
    host.instructions_new_btn.click()
    assert _body(work.id) == "One. Two."
    assert _active_name() == "Home"


def test_new_waits_while_the_shown_text_is_over_the_cap(make_card, dialogs, store_path):
    _write_file(store_path, [_entry("p-long", "Long", "g" * (MAX_BODY_CHARS + 10))], active="p-long")
    host = make_card()
    _type_at_end(host, "")
    QTest.keyClick(host.instructions_editor, Qt.Key.Key_Backspace)  # an edit that can't be saved yet
    assert host._instructions_unsaved()
    asked = dialogs("Other")
    host.instructions_new_btn.click()
    assert asked.calls == []
    assert _names() == ["Long"]


def test_new_and_duplicate_stop_at_the_limit(make_card, store_path):
    profiles = [_entry(f"p-{i:02d}", f"Profile {i}", "") for i in range(instructions_mod.MAX_PROFILES)]
    _write_file(store_path, profiles, active="p-00")
    host = make_card()
    assert not host.instructions_new_btn.isEnabled()
    assert host.instructions_new_btn.toolTip() == LIMIT_TEXT
    assert not host.instructions_duplicate_btn.isEnabled()
    assert host.instructions_rename_btn.isEnabled() and host.instructions_delete_btn.isEnabled()


def test_rename_changes_the_name_and_keeps_the_editors_text(make_card, dialogs):
    work = _store().create_profile("Work", "One.")
    _store().set_active(work.id)
    host = make_card()
    _type_at_end(host, " Two.")
    asked = dialogs("Office")
    host.instructions_rename_btn.click()
    assert asked.calls[0][0] == instructions_mod.RENAME_TITLE
    assert asked.calls[0][2]["default_text"] == "Work"
    assert _names() == ["Office"]
    assert host.instructions_profile_selector.text() == "Office"
    assert _menu_labels(host) == [NONE_PROFILE_LABEL, "Office"]
    assert host.instructions_editor.toPlainText() == "One. Two."
    host._flush_instructions_save()
    assert _body(work.id) == "One. Two."


def test_rename_to_a_taken_name_says_so_and_cancel_keeps_the_name(make_card, dialogs):
    work = _store().create_profile("Work", "One.")
    _store().create_profile("Home")
    _store().set_active(work.id)
    host = make_card()
    asked = dialogs("HOME", None)
    host.instructions_rename_btn.click()
    assert asked.calls[1][1].startswith("A profile with this name already exists.")
    assert _names() == ["Work", "Home"]


def test_duplicate_copies_the_latest_text_and_makes_the_copy_active(make_card):
    work = _store().create_profile("Work", "One.")
    _store().set_active(work.id)
    host = make_card()
    _type_at_end(host, " Two.")
    host.instructions_duplicate_btn.click()
    assert _names() == ["Work", "Work copy"]
    assert _active_name() == "Work copy"
    assert host.instructions_editor.toPlainText() == "One. Two."
    assert _body(work.id) == "One. Two."


def test_delete_asks_first_and_cancel_keeps_the_profile(make_card, dialogs):
    work = _store().create_profile("Work", "One.")
    _store().set_active(work.id)
    host = make_card()
    asked = dialogs(None)
    host.instructions_delete_btn.click()
    title, message, kwargs = asked.calls[0]
    assert title == instructions_mod.DELETE_TITLE
    assert message == delete_message("Work") == 'Delete "Work"? Its instructions can\'t be recovered.'
    assert kwargs["tone"] == "danger"
    assert _names() == ["Work"]
    assert host.instructions_editor.toPlainText() == "One."


def test_deleting_the_active_profile_leaves_none_active(make_card, dialogs):
    work = _store().create_profile("Work", "One.")
    _store().create_profile("Home", "Two.")
    _store().set_active(work.id)
    host = make_card()
    dialogs(True)
    host.instructions_delete_btn.click()
    assert _names() == ["Home"]
    assert _store().active_profile_id is None
    assert _store().active_instructions() is None  # the next turn has no profile
    assert host.instructions_profile_selector.text() == NONE_PROFILE_LABEL
    assert not host.instructions_editor.isEnabled()
    assert _menu_labels(host) == [NONE_PROFILE_LABEL, "Home"]


def test_the_buttons_follow_the_shown_profile(make_card, store_path):
    _store().create_profile("Work", "One.")
    host = make_card()  # "None" shown
    assert host.instructions_new_btn.isEnabled()
    for button in (host.instructions_rename_btn, host.instructions_duplicate_btn, host.instructions_delete_btn):
        assert not button.isEnabled()
    _choose(host, "Work")
    for button in (host.instructions_rename_btn, host.instructions_duplicate_btn, host.instructions_delete_btn):
        assert button.isEnabled()


def test_the_buttons_are_off_while_the_card_is_read_only(make_card, store_path):
    _write_file(store_path, [_entry("p-new", "Work", "One.")], active="p-new", version=99)
    host = make_card()
    for button in (
        host.instructions_new_btn,
        host.instructions_rename_btn,
        host.instructions_duplicate_btn,
        host.instructions_delete_btn,
    ):
        assert not button.isEnabled()


def test_a_change_that_cant_be_saved_says_so(make_card, dialogs, monkeypatch):
    host = make_card()

    def fail(name, body=""):
        raise StoreWriteError("disk full")

    monkeypatch.setattr(_store(), "create_profile", fail)
    dialogs("Work")
    host.instructions_new_btn.click()
    assert host.instructions_status_label.text() == PROFILES_CHANGE_FAILED_TEXT
    assert _names() == []
