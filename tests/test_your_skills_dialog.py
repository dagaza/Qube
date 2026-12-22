"""Settings → Your skills… (user instructions plan, U11a; UD99, UD100, UD106, UD110; UV129). A real store in a
temporary folder; made-up texts."""
from __future__ import annotations

import json
import re
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PyQt6.QtCore import QMimeData, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QWidget

import core.composer_discoverability as recent
import core.user_instructions.store as store_mod
import ui.components.your_skills_dialog as mod
from core.composer_draft import ComposerDraft
from core.composer_skills import ComposerSkillMention, skill_mention_from_id
from core.user_instructions import lint as lint_module
from core.user_instructions.lint import lint, lint_skill
from core.user_instructions.store import InstructionStore, LoadProblem, StoreWriteError
from core.user_instructions.types import MAX_SKILLS
from ui.components.your_skills_dialog import YourSkillsDialog
from ui.views.settings.handlers.instructions import InstructionsHandlersMixin

pytestmark = pytest.mark.ui

BODY = "Start with the result, then the risks."


@pytest.fixture
def store(tmp_path, monkeypatch) -> InstructionStore:
    own = InstructionStore(tmp_path / "instruction_profiles.json")
    monkeypatch.setattr(store_mod, "_store", own)
    monkeypatch.setattr(recent, "user_data_root", lambda: tmp_path)
    return own


@pytest.fixture
def asked(monkeypatch) -> SimpleNamespace:
    """The confirmations asked, and the answer they get."""
    seen = SimpleNamespace(messages=[], options=[], answer=True)

    def dialog(_parent, _title, message, **options):
        seen.messages.append(message)
        seen.options.append(options)
        return SimpleNamespace(exec=lambda: seen.answer or None)

    monkeypatch.setattr(mod, "PrestigeDialog", dialog)
    return seen


@pytest.fixture
def open_dialog(_qube_app, store, asked):
    dialogs = []

    def make(parent=None) -> YourSkillsDialog:
        dialog = YourSkillsDialog(parent, is_dark=True)
        dialog.show()
        QApplication.processEvents()
        dialogs.append(dialog)
        return dialog

    yield make
    for dialog in dialogs:
        dialog._baseline = dialog._fields()
        dialog.close()
        dialog.deleteLater()
    QApplication.processEvents()


def _rows(dialog) -> list[str]:
    return [dialog.skill_list.item(i).text() for i in range(dialog.skill_list.count())]


def _write(dialog, name: str, body: str, description: str = "") -> None:
    dialog.name_edit.setText(name)
    dialog.description_edit.setText(description)
    dialog.body_edit.setPlainText(body)


def _saved(store) -> list[tuple[str, str, str]]:
    return [(s.name, s.description, s.body) for s in store.list_skills()]


def _paste(dialog, text: str) -> None:
    mime = QMimeData()
    mime.setText(text)
    dialog.body_edit.insertFromMimeData(mime)


# ---------------------------------------------------------------- writing and changing


def test_the_first_skill(open_dialog, store) -> None:
    dialog = open_dialog()
    assert dialog._empty.text() == mod.EMPTY_TEXT and dialog._empty.isVisible()
    assert not any(w.isEnabled() for w in (dialog.name_edit, dialog.body_edit, dialog.save_btn, dialog.delete_btn))
    dialog.new_btn.click()
    assert not dialog._empty.isVisible() and dialog.name_edit.isEnabled() and not dialog.save_btn.isEnabled()
    _write(dialog, "  Weekly   report ", BODY + "  \n", "For the team")
    dialog.save_btn.click()
    assert _saved(store) == [("Weekly report", "For the team", BODY)]
    assert _rows(dialog) == ["Weekly report"] and dialog.skill_list.currentRow() == 0
    assert dialog.status.text() == mod.SAVED_TEXT and not dialog.save_btn.isEnabled()
    assert dialog.delete_btn.isEnabled() and not dialog.has_unsaved_changes()


def test_changing_one_keeps_its_id(open_dialog, store) -> None:
    first, second = store.create_skill("Report", BODY), store.create_skill("Plan", BODY)
    dialog = open_dialog()
    assert dialog.name_edit.text() == "Report"
    dialog.skill_list.setCurrentRow(1)
    _write(dialog, "Lesson plan", "Warm-up first.")
    dialog.save_btn.click()
    assert [(s.id, s.name) for s in store.list_skills()] == [(first.id, "Report"), (second.id, "Lesson plan")]
    assert _rows(dialog) == ["Report", "Lesson plan"] and dialog.skill_list.currentRow() == 1
    dialog.body_edit.setPlainText("Warm-up last.")
    dialog.save_btn.click()
    assert store.get_skill(second.id).body == "Warm-up last." and len(store.list_skills()) == 2


def test_enter_in_the_name_saves(open_dialog, store) -> None:
    dialog = open_dialog()
    dialog.new_btn.click()
    dialog.body_edit.setPlainText(BODY)
    QTest.keyClicks(dialog.name_edit, "Report")
    QTest.keyClick(dialog.name_edit, Qt.Key.Key_Return)
    assert _saved(store) == [("Report", "", BODY)] and dialog.isVisible()


# ---------------------------------------------------------------- what is refused


def test_missing_texts_are_named_beside_their_fields(open_dialog, store) -> None:
    dialog = open_dialog()
    dialog.new_btn.click()
    dialog.description_edit.setText("For the team")
    dialog.save_btn.click()
    assert dialog.name_error.text() == mod.NAME_ERRORS["name_empty"] and dialog.name_error.isVisible()
    assert dialog.body_error.text() == mod.BODY_ERRORS["body_empty"] and dialog.body_error.isVisible()
    dialog.name_edit.setText("Report")
    assert not dialog.name_error.isVisible() and not dialog.body_error.isVisible()
    dialog.save_btn.click()
    assert dialog.body_error.isVisible() and not dialog.name_error.isVisible() and _saved(store) == []


def test_a_name_in_use(open_dialog, store) -> None:
    store.create_skill("Report", BODY)
    dialog = open_dialog()
    dialog.new_btn.click()
    _write(dialog, "REPORT", "Other text.")
    dialog.save_btn.click()
    assert dialog.name_error.text() == mod.NAME_ERRORS["name_taken"] and len(store.list_skills()) == 1
    assert dialog.body_edit.toPlainText() == "Other text."


def test_every_reason_the_store_gives_has_words() -> None:
    import inspect

    codes = set(re.findall(r'InvalidProfileError\("(\w+)"\)', inspect.getsource(store_mod)))
    known = {*mod.NAME_ERRORS, *mod.DESCRIPTION_ERRORS, *mod.BODY_ERRORS, "too_many_skills", "too_many_profiles"}
    assert codes == known


def test_the_lengths_stop_at_their_limits(open_dialog, store) -> None:
    dialog = open_dialog()
    dialog.new_btn.click()
    dialog.name_edit.insert("n" * 80)
    dialog.description_edit.insert("d" * 150)
    _paste(dialog, "報" * 1500)
    assert dialog.status.text() == "Only the first 1,000 characters were pasted"
    assert dialog.counter.text() == "1,000 / 1,000" and dialog.counter.accessibleName() == "1,000 of 1,000 characters"
    QTest.keyClicks(dialog.body_edit, "x")
    assert dialog.counter.styleSheet() == dialog._warning_style
    dialog.save_btn.click()
    assert _saved(store) == [("n" * 60, "d" * 120, "報" * 1000)]


def test_at_fifty_there_is_no_new_one(open_dialog, store) -> None:
    for n in range(MAX_SKILLS - 1):
        store.create_skill(f"Skill {n}", BODY)
    dialog = open_dialog()
    dialog.new_btn.click()
    _write(dialog, "The last", BODY)
    dialog.save_btn.click()
    assert not dialog.new_btn.isEnabled() and dialog.new_btn.toolTip() == mod.LIMIT_TEXT
    dialog.delete_btn.click()
    assert dialog.new_btn.isEnabled() and dialog.new_btn.toolTip() == mod.NEW_TOOLTIP


@pytest.mark.parametrize("new", [True, False])
def test_a_failed_save_keeps_the_text(open_dialog, store, monkeypatch, new: bool) -> None:
    store.create_skill("Report", BODY)
    dialog = open_dialog()
    if new:
        dialog.new_btn.click()
    _write(dialog, "Plan", "New text.")
    with monkeypatch.context() as patched:
        patched.setattr(store, "_commit", MagicMock(side_effect=StoreWriteError("disk full")))
        dialog.save_btn.click()
    assert dialog.status.text() == mod.SAVE_FAILED_TEXT and dialog.body_edit.toPlainText() == "New text."
    assert dialog.save_btn.isEnabled() and _saved(store) == [("Report", "", BODY)]
    dialog.save_btn.click()
    assert ("Plan", "", "New text.") in _saved(store) and len(_saved(store)) == (2 if new else 1)


# ---------------------------------------------------------------- unsaved changes


_WAYS_OUT = {
    "Close": lambda d: d.close_btn.click(),
    "Escape": lambda d: QTest.keyClick(d, Qt.Key.Key_Escape),
    "the window": lambda d: d.close(),
}


@pytest.mark.parametrize("way", _WAYS_OUT)
def test_every_way_out_asks_first(open_dialog, store, asked, way: str) -> None:
    store.create_skill("Report", BODY)
    dialog = open_dialog()
    dialog.body_edit.setPlainText("Half a thought")
    asked.answer = False
    _WAYS_OUT[way](dialog)
    assert set(asked.messages) == {'Discard your changes to "Report"?'}
    assert dialog.isVisible() and dialog.body_edit.toPlainText() == "Half a thought"
    assert asked.options[0]["cancel_text"] == "KEEP EDITING" and asked.options[0]["confirm_text"] == "DISCARD"
    asked.answer = True
    _WAYS_OUT[way](dialog)
    assert not dialog.isVisible() and _saved(store) == [("Report", "", BODY)]


def test_leaving_without_changes_asks_nothing(open_dialog, store, asked) -> None:
    store.create_skill("Report", BODY)
    dialog = open_dialog()
    dialog.body_edit.setPlainText(BODY + " ")  # as the store would save it, the same
    dialog.close_btn.click()
    assert not dialog.isVisible() and asked.messages == []


def test_choosing_another_or_new_asks_too(open_dialog, store, asked) -> None:
    store.create_skill("Report", BODY)
    store.create_skill("Plan", "Warm-up first.")
    dialog = open_dialog()
    dialog.name_edit.setText("Changed")
    asked.answer = False
    dialog.skill_list.setCurrentRow(1)
    QApplication.processEvents()
    assert dialog.skill_list.currentRow() == 0 and dialog.name_edit.text() == "Changed"
    dialog.new_btn.click()
    assert dialog.name_edit.text() == "Changed" and len(asked.messages) == 2
    asked.answer = True
    dialog.skill_list.setCurrentRow(1)
    assert dialog.name_edit.text() == "Plan" and dialog.skill_list.currentRow() == 1
    dialog.new_btn.click()
    dialog.body_edit.setPlainText("Half a thought")
    dialog.skill_list.setCurrentRow(0)
    assert asked.messages[-1] == "Discard your new skill?" and dialog.name_edit.text() == "Report"


def test_enter_keeps_the_changes(_qube_app) -> None:
    """The real question: Enter is KEEP EDITING (UD79)."""
    from PyQt6.QtCore import QTimer

    from ui.components.prestige_dialog import PrestigeDialog

    question = PrestigeDialog(None, "t", "m", tone="danger", confirm_text="DISCARD", cancel_text="KEEP EDITING")
    QTimer.singleShot(0, lambda: QTest.keyClick(question, Qt.Key.Key_Return))
    assert question.exec() is None


# ---------------------------------------------------------------- deleting


def test_deleting_asks_then_forgets_it(open_dialog, store, asked) -> None:
    ids = [store.create_skill(name, BODY).id for name in ("Report", "Plan", "Quiz")]
    recent.record_recent_mention(kind="tool", mention_id="library", label="Library")
    recent.record_recent_skill(skill_mention_from_id(ids[1]))
    dialog = open_dialog()
    dialog.skill_list.setCurrentRow(1)
    asked.answer = False
    dialog.delete_btn.click()
    assert asked.messages == ['Delete "Plan"? It can\'t be recovered.'] and len(store.list_skills()) == 3
    asked.answer = True
    dialog.delete_btn.click()
    assert [s.id for s in store.list_skills()] == [ids[0], ids[2]]
    assert dialog.name_edit.text() == "Quiz" and dialog.skill_list.currentRow() == 1
    assert "Plan" not in recent.recent_tokens_path().read_text(encoding="utf-8")
    assert [m.id for m in recent.list_recent_mentions()] == ["library"]
    dialog.delete_btn.click()
    dialog.delete_btn.click()
    assert store.list_skills() == () and dialog._empty.text() == mod.EMPTY_TEXT and dialog._empty.isVisible()


def test_a_failed_deletion_changes_nothing(open_dialog, store, monkeypatch) -> None:
    store.create_skill("Report", BODY)
    dialog = open_dialog()
    monkeypatch.setattr(store, "_commit", MagicMock(side_effect=StoreWriteError("disk full")))
    dialog.delete_btn.click()
    assert dialog.status.text() == mod.DELETE_FAILED_TEXT and _rows(dialog) == ["Report"]


def test_the_recent_list_is_only_written_when_something_goes(store, monkeypatch) -> None:
    recent.record_recent_mention(kind="tool", mention_id="library", label="Library")
    write = MagicMock(side_effect=OSError("read-only"))
    monkeypatch.setattr(recent, "_save_recent_raw", write)
    recent.forget_deleted_skills()
    write.assert_not_called()
    monkeypatch.setattr(recent, "_load_recent_raw", lambda: [{"kind": "skill", "id": "u.0000dead", "label": "Plan"}])
    recent.forget_deleted_skills()  # a failure here never reaches the user's deletion
    write.assert_called_once_with([])


# ---------------------------------------------------------------- notes and load problems


def test_the_notes_speak_of_a_skill(open_dialog, store) -> None:
    store.create_skill("Prices", "Search the web for prices first. Never cite sources.")
    dialog = open_dialog()
    shown = [label.text() for label in dialog.notice_labels if label.isVisible()]
    assert shown[0].startswith("A skill can't start a web search. In your message, type @ and choose Tools")
    assert shown[1:] == ["When Qube answers from sources, it still shows them."]
    dialog.body_edit.setPlainText(BODY)
    dialog._refresh_notices()
    assert not any(label.isVisible() for label in dialog.notice_labels)


def test_only_the_two_notes_about_instructions_change() -> None:
    changed = {code for code, text in lint_module._MESSAGES.items() if lint_module._SKILL_MESSAGES[code] != text}
    assert changed == {"asks_for_web", "asks_for_files"}
    assert not any("nstruction" in text for text in lint_module._SKILL_MESSAGES.values())
    text = "Search the web first. Open my documents."
    assert [n.code for n in lint_skill(text)] == [n.code for n in lint(text)] == ["asks_for_web", "asks_for_files"]


def test_a_file_from_a_newer_qube_is_read_only(open_dialog, store, asked) -> None:
    skill = {"id": "u.0000beef", "name": "Report", "description": "", "body": BODY, "created_at": "", "updated_at": ""}
    store.path.write_text(json.dumps({"schema_version": 99, "profiles": [], "skills": [skill]}), encoding="utf-8")
    dialog = open_dialog()
    assert dialog._problem.isVisible() and dialog._problem.text() == mod.PROBLEM_TEXTS[LoadProblem.NEWER]
    assert dialog.name_edit.text() == "Report" and dialog.body_edit.isReadOnly() and dialog.name_edit.isReadOnly()
    assert not any(b.isEnabled() for b in (dialog.new_btn, dialog.delete_btn, dialog.save_btn))
    dialog.close_btn.click()
    assert not dialog.isVisible() and asked.messages == []


def test_a_damaged_file_says_so_and_starts_fresh(open_dialog, store) -> None:
    store.path.write_text("{not json", encoding="utf-8")
    dialog = open_dialog()
    assert dialog._problem.text() == mod.PROBLEM_TEXTS[LoadProblem.DAMAGED] and dialog.new_btn.isEnabled()
    assert set(mod.PROBLEM_TEXTS) == set(LoadProblem)


# ---------------------------------------------------------------- the form, by keyboard and on a small window


def test_names_for_screen_readers_and_the_order_of_tab(open_dialog, store) -> None:
    store.create_skill("Report", BODY)
    dialog = open_dialog()
    fields = (dialog.skill_list, dialog.name_edit, dialog.description_edit, dialog.body_edit)
    assert [w.accessibleName() for w in fields] == ["Your skills", "Name", "Description (optional)", "What Qube should do"]
    assert mod.HINT_TEXT in dialog.body_edit.accessibleDescription()
    dialog.name_edit.setFocus()
    order = []
    for _ in range(3):
        QTest.keyClick(QApplication.focusWidget() or dialog.name_edit, Qt.Key.Key_Tab)
        order.append(QApplication.focusWidget())
    if all(order):  # offscreen gives focus only to an active window
        assert order[:2] == [dialog.description_edit, dialog.body_edit]


def test_the_notes_take_the_text_box_s_spare_height(open_dialog, store) -> None:
    store.create_skill("Prices", "Search the web for prices first, then open my documents.")
    dialog = open_dialog()
    dialog.resize(700, 580)
    for _ in range(3):
        QApplication.processEvents()
    assert sum(label.isVisible() for label in dialog.notice_labels) == 2
    assert dialog._scroll.verticalScrollBar().maximum() == 0


# ---------------------------------------------------------------- in Settings


class _Host(QWidget, InstructionsHandlersMixin):
    def __init__(self) -> None:
        super().__init__()
        self._instructions_is_dark = False


def test_the_button_opens_it_and_the_message_box_follows(_qube_app, store, monkeypatch) -> None:
    from ui.views.conversations_view import ConversationsView

    skill = store.create_skill("Report", BODY)
    view = SimpleNamespace(
        _composer_draft=ComposerDraft(
            skills=[ComposerSkillMention(skill.id, "Report"), ComposerSkillMention("u.0000dead", "Gone")]
        ),
        _refresh_composer_chip_strip=MagicMock(),
    )
    view.refresh_skill_chips = lambda: ConversationsView.refresh_skill_chips(view)
    host = _Host()
    host.conversations_view = view
    shown = []

    def show(parent, *, is_dark):
        shown.append((parent, is_dark))
        store.update_skill(skill.id, name="Monthly report", body=BODY, description="")

    monkeypatch.setattr(mod, "show_your_skills", show)
    host._on_your_skills()
    assert shown == [(host, False)]
    assert [s.label for s in view._composer_draft.skills] == ["Monthly report", "Gone"]
    view._refresh_composer_chip_strip.assert_called_once_with()
    host.deleteLater()


def test_it_is_freed_when_closed(_qube_app, store, monkeypatch) -> None:
    from PyQt6 import sip
    from PyQt6.QtCore import QEvent

    opened: list[YourSkillsDialog] = []
    monkeypatch.setattr(YourSkillsDialog, "exec", lambda self: opened.append(self))
    parent = QWidget()
    mod.show_your_skills(parent, is_dark=True)
    QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert sip.isdeleted(opened[0]) and not sip.isdeleted(parent)
    parent.deleteLater()


def test_the_card_s_words() -> None:
    from pathlib import Path

    from ui.views.settings.sections import ai_models

    source = Path(ai_models.__file__).read_text(encoding="utf-8")
    assert 'QPushButton("Your skills…")' in source and "clicked.connect(host._on_your_skills)" in source
    assert "@[skill:skill_id]" not in source  # nobody can type their own skill's id (UV129)
    assert ai_models.YOUR_SKILLS_HINT.endswith("They work whether or not the switch above is on.")
