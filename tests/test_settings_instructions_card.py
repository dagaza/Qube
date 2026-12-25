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
    # U4c: a screen reader hears the reason too
    assert host.instructions_new_btn.accessibleDescription() == LIMIT_TEXT
    assert host.instructions_duplicate_btn.accessibleDescription() == LIMIT_TEXT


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


# -- the real name dialog, answered by Enter (U4g; UV110, UD79) ------------------------------------------------------
# The tests above answer with a stand-in, which hid that Enter in the real dialog cancelled it.

from PyQt6.QtCore import QTimer  # noqa: E402

from ui.components.prestige_dialog import PrestigeDialog  # noqa: E402


def _answer_by_enter(name: str) -> list[str]:
    """Once the real dialog shows, type ``name`` in its field and press Enter, as a user does. Returns the dialogs
    seen; one left open by Enter is closed, so a failing run ends."""
    seen: list[str] = []

    def answer(tries: int = 200) -> None:
        dialog = QApplication.activeModalWidget()
        if not isinstance(dialog, PrestigeDialog):
            if tries:
                QTimer.singleShot(5, lambda: answer(tries - 1))
            return
        seen.append(dialog.field.text())
        dialog.field.setText(name)
        QTest.keyClick(dialog.field, Qt.Key.Key_Return)
        if dialog.isVisible():
            seen.append("left open")
            dialog.reject()

    QTimer.singleShot(0, answer)
    return seen


def test_new_by_enter_in_the_real_dialog_makes_and_shows_the_profile(make_card):
    host = make_card()
    seen = _answer_by_enter("Work")
    host.instructions_new_btn.click()
    assert seen == ["New profile"]  # the dialog's offer, then Enter closed it
    assert _names() == ["Work"] and _active_name() == "Work"
    assert host.instructions_profile_selector.text() == "Work"
    assert _menu_labels(host) == [NONE_PROFILE_LABEL, "Work"]
    assert host.instructions_editor.isEnabled()


def test_rename_by_enter_in_the_real_dialog_renames_the_profile(make_card):
    work = _store().create_profile("Work", "One.")
    _store().set_active(work.id)
    host = make_card()
    seen = _answer_by_enter("Office")
    host.instructions_rename_btn.click()
    assert seen == ["Work"]
    assert _names() == ["Office"] and host.instructions_profile_selector.text() == "Office"
    assert host.instructions_editor.toPlainText() == "One."


# -- what the instructions set, and the notices (U4b; UD66, UD73) ---------------------------------------------------

from types import SimpleNamespace  # noqa: E402
from unittest.mock import MagicMock  # noqa: E402

from PyQt6.QtCore import QObject, pyqtSignal  # noqa: E402
from PyQt6.QtWidgets import QSpinBox  # noqa: E402

import core.user_instructions.lint as lint_mod  # noqa: E402
from core.prompt_tiers import Dimension  # noqa: E402
from core.theme.view_theme import view_resolved_theme  # noqa: E402
from core.theme.widget_styles import ACCENT_CHIP  # noqa: E402
from core.user_instructions.window_note import SOURCES_NOTE, window_note  # noqa: E402
from ui.views.settings.handlers.instructions import FEEDBACK_PAUSE_MS  # noqa: E402
from ui.views.settings.sections.ai_models_instructions import NOTICE_SLOTS, governs_text  # noqa: E402

LONG = ("Reply in British English. " * 48).strip()  # over the window notes' 1,000 characters
assert len(LONG) > 1000


class _Engine(QObject):
    load_finished = pyqtSignal(bool, str)


class _WiredHost(_Host):
    """SettingsView's parts the notes follow: the worker, the engine, the engine switch and the context setting."""

    engine_mode_changed = pyqtSignal(str)

    def __init__(self, window) -> None:
        super().__init__()
        self.window_tokens = window
        self.llm_worker = SimpleNamespace(active_context_window=lambda: self.window_tokens)
        self.workers = {"native_engine": _Engine()}
        self.llm_ctx_spin = QSpinBox(self)
        self.llm_ctx_spin.setRange(1024, 128000)
        self.llm_ctx_spin.hide()


@pytest.fixture
def wired_card(_qube_app, store_path):
    hosts = []

    def make(body: str | None = None, *, window: int | None = 8192) -> _WiredHost:
        if body is not None:
            profile = _store().create_profile("Work", body)
            _store().set_active(profile.id)
        host = _WiredHost(window)
        layout = QVBoxLayout(host)
        layout.addWidget(build_instructions_card(host, is_dark=True))
        host.resize(700, 700)
        host.show()
        QApplication.processEvents()
        hosts.append(host)
        return host

    yield make
    for host in hosts:
        for timer in (host._instructions_save_timer, host._instructions_feedback_timer, host._instructions_window_timer):
            timer.stop()
        host.close()
        host.deleteLater()
    QApplication.processEvents()


def _chips(host) -> list[str]:
    return [chip.text() for chip in host.instructions_governs_chips.values() if not chip.isHidden()]


def _notices(host) -> list[str]:
    return [label.property("noticeCode") for label in host.instructions_notice_labels if not label.isHidden()]


def _notice_texts(host) -> list[str]:
    return [label.text() for label in host.instructions_notice_labels if not label.isHidden()]


def _type_and_pause(host, text: str) -> None:
    """Replace the text, then let the pause pass (the timer itself is tested once, below)."""
    host.instructions_editor.setPlainText(text)
    assert host._instructions_feedback_timer.isActive()
    host._instructions_feedback_timer.stop()
    host._refresh_instructions_feedback()


def test_the_line_reads_as_agreed() -> None:
    assert governs_text(frozenset(Dimension)) == "Your instructions set: length · formatting · follow-up questions"
    assert governs_text({Dimension.FOLLOW_UPS, Dimension.LENGTH}) == "Your instructions set: length · follow-up questions"
    assert governs_text(frozenset()) == ""


@pytest.mark.parametrize(
    ("text", "chips"),
    [
        ("Keep answers short.", ["length"]),
        ("Use bullet points.", ["formatting"]),
        ("Don't ask follow-up questions.", ["follow-up questions"]),
        ("Don't ask follow-up questions. Use bullet points. Keep answers short.",
         ["length", "formatting", "follow-up questions"]),
        ("Reply in British English.", []),
    ],
)
def test_the_chips_show_what_the_instructions_set(wired_card, text, chips):
    host = wired_card("Reply in British English.")
    _type_and_pause(host, text)
    assert _chips(host) == chips
    assert host.instructions_governs_row.isHidden() == (not chips)
    expected = governs_text({d for d, chip in host.instructions_governs_chips.items() if chip.text() in chips})
    assert host.instructions_governs_row.accessibleName() == expected
    assert host.instructions_governs_row.toolTip() == (
        "Qube leaves out its own suggestions on these, so your instructions decide them."
    )


@pytest.mark.parametrize(
    ("text", "code"),
    [
        ("Search the web for anything recent.", "asks_for_web"),
        ("Read my files before you answer.", "asks_for_files"),
        ("Never cite sources.", "against_sources"),
        ("Never say you don't know.", "against_uncertainty"),
        ("Don't add disclaimers.", "against_disclaimers"),
        ("Always cite your sources.", "sources"),
    ],
)
def test_each_notice_appears_and_clears(wired_card, text, code):
    host = wired_card("Reply in British English.")
    assert _notices(host) == []
    _type_and_pause(host, text)
    assert code in _notices(host)
    shown = dict(zip(_notices(host), _notice_texts(host)))
    expected = SOURCES_NOTE.message if code == "sources" else lint_mod._MESSAGES[code]
    assert shown[code] == expected
    _type_and_pause(host, "Reply in British English.")
    assert _notices(host) == []


@pytest.mark.parametrize(
    ("window", "code"), [(2048, "very_small_window"), (4096, "small_window"), (8192, None), (None, None)]
)
def test_the_window_note_follows_the_window(wired_card, window, code):
    host = wired_card(LONG, window=window)
    assert _notices(host) == ([code] if code else [])
    if code:
        assert _notice_texts(host) == [window_note(window, len(LONG)).message]
    _type_and_pause(host, "Reply in British English.")  # 1,000 characters or less: no note
    assert _notices(host) == []


def test_the_window_note_is_refreshed_after_a_load_an_engine_switch_and_a_new_context_setting(wired_card):
    host = wired_card(LONG, window=8192)
    assert _notices(host) == []
    host.window_tokens = 2048
    host.workers["native_engine"].load_finished.emit(True, "model.gguf")
    assert _notices(host) == []  # deferred, so the worker's own slots run first
    QApplication.processEvents()
    assert _notices(host) == ["very_small_window"]
    host.window_tokens = 4096
    host.engine_mode_changed.emit("external")
    QApplication.processEvents()
    assert _notices(host) == ["small_window"]
    host.window_tokens = 8192
    host.llm_ctx_spin.setValue(8192)
    QApplication.processEvents()
    assert _notices(host) == []


@pytest.mark.parametrize(
    "worker",
    [
        MagicMock(),  # not a number
        SimpleNamespace(active_context_window=lambda: 0),
        SimpleNamespace(active_context_window=lambda: True),
        SimpleNamespace(active_context_window=lambda: (_ for _ in ()).throw(RuntimeError("the worker is gone"))),
        SimpleNamespace(),
        None,
    ],
)
def test_an_unknown_window_gives_no_window_note(wired_card, worker):
    host = wired_card(LONG + " Never cite sources.", window=2048)
    host.llm_worker = worker
    host._refresh_instructions_feedback()
    assert _notices(host) == ["against_sources", "sources"]


def test_the_chips_and_notices_wait_for_a_pause(wired_card):
    host = wired_card("Reply in British English.")
    _type_at_end(host, " Keep answers short. Never cite sources.")
    assert _chips(host) == [] and _notices(host) == []
    QTest.qWait(FEEDBACK_PAUSE_MS + 300)
    assert _chips(host) == ["length"]
    assert _notices(host) == ["against_sources", "sources"]


def test_every_notice_fits_in_its_order(wired_card):
    assert NOTICE_SLOTS == len(lint_mod._MESSAGES) + 2  # the lint's notices, the window note, the sources note
    text = (
        "Search the web for anything recent. Read my files before you answer. Never cite sources. "
        "Never say you don't know. Don't add disclaimers. " + LONG
    )
    host = wired_card(text, window=2048)
    assert _notices(host) == [*lint_mod._MESSAGES, "very_small_window", "sources"]


def test_notices_never_block_saving(wired_card):
    host = wired_card("Reply in British English.", window=2048)
    text = "Never cite sources. Search the web for anything recent. " + LONG
    host.instructions_editor.setPlainText(text)
    QTest.qWait(FEEDBACK_PAUSE_MS + 300)
    assert len(_notices(host)) == 4
    assert _body(_store().active_profile_id) == text
    assert host.instructions_status_label.text() == ""  # notices are advice, not warnings


def test_none_shows_no_chips_or_notices(wired_card):
    host = wired_card("Keep answers short. Never cite sources.")
    assert _chips(host) == ["length"] and _notices(host) == ["against_sources", "sources"]
    _choose(host, NONE_PROFILE_LABEL)
    assert _chips(host) == [] and _notices(host) == []
    assert host.instructions_governs_row.isHidden()


def test_switching_profiles_shows_the_other_profiles_feedback(wired_card):
    host = wired_card("Keep answers short.")
    _store().create_profile("Home", "Always cite your sources.")
    host._refresh_instructions_card()
    _choose(host, "Home")
    assert _chips(host) == [] and _notices(host) == ["sources"]
    _choose(host, "Work")
    assert _chips(host) == ["length"] and _notices(host) == []


def test_the_chips_follow_the_theme(wired_card):
    host = wired_card("Keep answers short.")
    chip = host.instructions_governs_chips[Dimension.LENGTH]
    assert chip.styleSheet() == view_resolved_theme(host, is_dark=True).style(ACCENT_CHIP)
    host._restyle_instructions_card(False)
    assert chip.styleSheet() == view_resolved_theme(host, is_dark=False).style(ACCENT_CHIP)


def test_each_notice_takes_the_height_of_its_text(wired_card):
    host = wired_card(LONG, window=2048)
    QApplication.processEvents()
    label = next(label for label in host.instructions_notice_labels if not label.isHidden())
    assert label.height() == label.heightForWidth(label.width())


def test_settings_refreshes_the_notes_on_an_engine_switch_a_new_context_setting_and_when_shown(main_window, store_path):
    from PyQt6.QtGui import QShowEvent

    settings = main_window.peek_settings_view()
    if settings is None:
        main_window.nav_settings.click()
        settings = main_window.peek_settings_view()
    settings._ensure_section_built("ai.models")
    work = _store().create_profile("Work", LONG)
    _store().set_active(work.id)
    window = {"tokens": 8192}
    real_worker = settings.llm_worker
    settings.llm_worker = SimpleNamespace(active_context_window=lambda: window["tokens"])
    try:
        settings._refresh_instructions_card()
        assert _notices(settings) == []
        window["tokens"] = 2048
        settings.engine_mode_changed.emit("internal")
        QApplication.processEvents()
        assert _notices(settings) == ["very_small_window"]
        window["tokens"] = 4096
        settings.llm_ctx_spin.setValue(settings.llm_ctx_spin.value() + 256)
        QApplication.processEvents()
        assert _notices(settings) == ["small_window"]
        window["tokens"] = 8192
        settings.showEvent(QShowEvent())
        assert _notices(settings) == []
    finally:
        settings.llm_worker = real_worker
        settings._instructions_save_timer.stop()


# -- by keyboard and screen reader (U4c) ------------------------------------------------------------------------------

from ui.views.settings.sections.ai_models_instructions import (  # noqa: E402
    EDITOR_ACCESSIBLE_DESCRIPTION,
    EDITOR_ACCESSIBLE_NAME,
    NOTICE_ACCESSIBLE_DESCRIPTION,
    SELECTOR_ACCESSIBLE_DESCRIPTION,
    SELECTOR_ACCESSIBLE_NAME,
)


def _tab_order(host, start, steps: int) -> list:
    """Press Tab from ``start``, as a user does, and list where focus goes."""
    host.activateWindow()
    start.setFocus(Qt.FocusReason.TabFocusReason)
    QApplication.processEvents()
    seen = [QApplication.focusWidget()]
    for _ in range(steps):
        QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_Tab)
        QApplication.processEvents()
        seen.append(QApplication.focusWidget())
    return seen


def test_tab_goes_from_the_selector_to_the_editor_then_the_buttons(make_card):
    work = _store().create_profile("Work", "One.")
    _store().set_active(work.id)
    host = make_card()
    seen = _tab_order(host, host.instructions_profile_selector, 5)
    assert seen == [
        host.instructions_profile_selector,
        host.instructions_editor,
        host.instructions_new_btn,
        host.instructions_rename_btn,
        host.instructions_duplicate_btn,
        host.instructions_delete_btn,
    ]
    assert host.instructions_editor.toPlainText() == "One."  # Tab moved focus; it didn't type


def test_shift_tab_goes_back_the_same_way(make_card):
    work = _store().create_profile("Work", "One.")
    _store().set_active(work.id)
    host = make_card()
    host.activateWindow()
    host.instructions_delete_btn.setFocus(Qt.FocusReason.TabFocusReason)
    seen = [QApplication.focusWidget()]
    for _ in range(5):
        QTest.keyClick(QApplication.focusWidget(), Qt.Key.Key_Backtab, Qt.KeyboardModifier.ShiftModifier)
        QApplication.processEvents()
        seen.append(QApplication.focusWidget())
    assert seen == [
        host.instructions_delete_btn,
        host.instructions_duplicate_btn,
        host.instructions_rename_btn,
        host.instructions_new_btn,
        host.instructions_editor,
        host.instructions_profile_selector,
    ]


def test_every_control_has_a_name_and_a_description(make_card):
    host = make_card()
    selector = host.instructions_profile_selector
    assert (selector.accessibleName(), selector.accessibleDescription()) == (
        SELECTOR_ACCESSIBLE_NAME,
        SELECTOR_ACCESSIBLE_DESCRIPTION,
    )
    editor = host.instructions_editor
    assert (editor.accessibleName(), editor.accessibleDescription()) == (
        EDITOR_ACCESSIBLE_NAME,
        EDITOR_ACCESSIBLE_DESCRIPTION,
    )
    for button, name in (
        (host.instructions_new_btn, "New profile"),
        (host.instructions_rename_btn, "Rename profile"),
        (host.instructions_duplicate_btn, "Duplicate profile"),
        (host.instructions_delete_btn, "Delete profile"),
    ):
        assert button.accessibleName() == name
        assert button.accessibleDescription() == button.toolTip() != ""
    for label in host.instructions_notice_labels:
        assert label.accessibleDescription() == NOTICE_ACCESSIBLE_DESCRIPTION
    assert host.instructions_profile_label.text() == "Profile"
    assert host.instructions_profile_label.buddy() is selector


def test_the_counter_says_its_value_in_words(make_card):
    work = _store().create_profile("Work", "One.")
    _store().set_active(work.id)
    host = make_card()
    assert host.instructions_counter_label.accessibleName() == "4 of 4,000 characters"
    _type_at_end(host, " Two.")
    assert host.instructions_counter_label.text() == "9 / 4,000"
    assert host.instructions_counter_label.accessibleName() == "9 of 4,000 characters"


def test_the_order_holds_in_settings(fresh_main_window, store_path):
    """The chain is set while the card is built; it must survive the card joining the page."""
    main_window = fresh_main_window
    main_window._onboarding_start_scheduled = True  # no first-run tour: its panel would take the focus
    main_window.nav_settings.click()
    settings = main_window.peek_settings_view()
    settings._ensure_section_built("ai.models")
    work = _store().create_profile("Work", "One.")
    _store().set_active(work.id)
    settings._refresh_instructions_card()
    main_window.show()
    main_window.activateWindow()
    settings.select_settings_section("ai.models", anchor="instructions")
    QApplication.processEvents()
    seen = _tab_order(main_window, settings.instructions_profile_selector, 5)
    assert seen == [
        settings.instructions_profile_selector,
        settings.instructions_editor,
        settings.instructions_new_btn,
        settings.instructions_rename_btn,
        settings.instructions_duplicate_btn,
        settings.instructions_delete_btn,
    ]
    assert settings.instructions_card.isAncestorOf(settings.instructions_editor)
    settings._instructions_save_timer.stop()
