"""Settings → AI & Models → Reasoning skills → Your skills… (user instructions plan, U11a; UD99, UD100, UD106, UD110).

The user writes, changes and deletes their own skills here. The instruction store is the only state; unlike the
profiles' card, a skill is saved with a button, because one without a text can't be stored. Leaving unsaved changes,
by any way out, asks first.
"""
from __future__ import annotations

import logging

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QShowEvent
from PyQt6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from core.composer_discoverability import forget_deleted_skills
from core.platform.frameless_window import apply_frameless_dialog_chrome, configure_frameless_dialog_host
from core.theme.view_theme import view_resolved_theme
from core.theme.widget_styles import (
    PRESTIGE_DIALOG_LIST,
    PRESTIGE_DIALOG_TITLE,
    PRESTIGE_SOURCE_CONTAINER,
    SETTINGS_HINT,
    SETTINGS_LABEL,
    SETTINGS_LINE_EDIT,
    SETTINGS_WARNING_LABEL,
)
from core.user_instructions.lint import lint_skill
from core.user_instructions.store import (
    InvalidProfileError,
    LoadProblem,
    StoreWriteError,
    get_instruction_store,
    normalize_body,
    normalize_name,
)
from core.user_instructions.types import (
    MAX_NAME_CHARS,
    MAX_SKILL_BODY_CHARS,
    MAX_SKILL_DESCRIPTION_CHARS,
    MAX_SKILLS,
    SavedSkill,
)
from ui.components.dialog_card import DialogCard
from ui.components.brand_buttons import BRAND_SECONDARY, apply_brand_danger, apply_brand_primary, apply_brand_style
from ui.components.instructions_editor import InstructionsEditor, NoticeLabel, instructions_length
from ui.components.prestige_dialog import PrestigeDialog, _frame_dialog_within_host, _resolve_is_dark_from_parent

logger = logging.getLogger("Qube.UI.YourSkills")

FEEDBACK_PAUSE_MS = 500
COUNTER_FLASH_MS = 1500
NOTICE_SLOTS = 5  # the lint's

INTRO_TEXT = (
    "A skill tells Qube how to go about a task. To use one, type @ in your message, choose Skills, then pick it."
)
EMPTY_TEXT = "You haven't written any skills yet. Choose New to write your first."
CHOOSE_TEXT = "Choose a skill to change it, or New to write another."
HINT_TEXT = "One clear approach works better than many small rules."
PLACEHOLDER = (
    "For example: Turn my notes into a weekly report. Start with the result, then the risks, then the plan for "
    "next week."
)
SAVED_TEXT = "Saved."
SAVE_FAILED_TEXT = "Couldn't save this skill. Your text is still here: try again."
DELETE_FAILED_TEXT = "Couldn't delete this skill."
LIMIT_TEXT = f"You have {MAX_SKILLS} skills, the most Qube keeps. Delete one to add another."
NEW_TOOLTIP = "Write a new skill."

NAME_ERRORS = {
    "name_empty": "Give the skill a name.",
    "name_too_long": f"Names can be up to {MAX_NAME_CHARS} characters.",
    "name_taken": "You already have a skill with this name.",
}
DESCRIPTION_ERRORS = {
    "description_too_long": f"Descriptions can be up to {MAX_SKILL_DESCRIPTION_CHARS} characters.",
}
BODY_ERRORS = {
    "body_empty": "Write what Qube should do.",
    "body_too_long": f"Not saved: shorten to {MAX_SKILL_BODY_CHARS:,} characters.",
}

PROBLEM_TEXTS = {
    LoadProblem.DAMAGED: (
        "Your saved skills couldn't be read, so Qube set them aside and started fresh. "
        "The old file is kept next to the new one."
    ),
    LoadProblem.PARTLY_DAMAGED: (
        "Some saved skills or instructions couldn't be read. The rest are here, and a copy of the old file is kept."
    ),
    LoadProblem.UNREADABLE: (
        "Qube can't read your saved skills right now (the file may be locked). Changes can't be saved until it can."
    ),
    LoadProblem.NEWER: "These skills were saved by a newer version of Qube, so they can't be changed here.",
}
READ_ONLY_PROBLEMS = frozenset({LoadProblem.UNREADABLE, LoadProblem.NEWER})


def delete_message(name: str) -> str:
    return f'Delete "{name}"? It can\'t be recovered.'


def discard_message(name: str) -> str:
    return f'Discard your changes to "{name}"?' if name else "Discard your new skill?"


class YourSkillsDialog(QDialog):
    """The user's skills on the left, the chosen one on the right."""

    def __init__(self, parent: QWidget | None = None, *, is_dark: bool | None = None) -> None:
        super().__init__(parent)
        self._is_dark = _resolve_is_dark_from_parent(parent) if is_dark is None else is_dark
        self._skills: tuple[SavedSkill, ...] = ()
        self._shown_id: str | None = None  # the saved skill in the fields
        self._writing_new = False
        self._baseline = ("", "", "")  # the fields as last loaded or saved
        self._read_only = False
        self._loading = False

        self.setWindowTitle("Your skills")
        self.setWindowModality(Qt.WindowModality.ApplicationModal)
        configure_frameless_dialog_host(self)
        self._feedback_timer = QTimer(self)
        self._feedback_timer.setSingleShot(True)
        self._feedback_timer.setInterval(FEEDBACK_PAUSE_MS)
        self._feedback_timer.timeout.connect(self._refresh_notices)
        self._flash_timer = QTimer(self)
        self._flash_timer.setSingleShot(True)
        self._flash_timer.setInterval(COUNTER_FLASH_MS)
        self._flash_timer.timeout.connect(self._sync_counter)

        self._build()
        self._apply_styles()
        self._reload()
        if self._skills:
            self._show(self._skills[0])
        else:
            self._show(None)

    # -- set-up -------------------------------------------------------------

    def _build(self) -> None:
        outer = QVBoxLayout(self)
        self._container = QFrame()
        self._container.setObjectName("YourSkillsContainer")
        root = QVBoxLayout(self._container)
        root.setContentsMargins(24, 22, 24, 20)
        root.setSpacing(12)
        outer.addWidget(self._container)

        self._title = QLabel("Your skills")
        self._intro = QLabel(INTRO_TEXT)
        self._intro.setWordWrap(True)
        self._problem = QLabel()
        self._problem.setWordWrap(True)
        for label in (self._title, self._intro, self._problem):
            root.addWidget(label)

        columns = QHBoxLayout()
        columns.setSpacing(18)
        root.addLayout(columns, stretch=1)

        left = QVBoxLayout()
        left.setSpacing(8)
        self.skill_list = QListWidget()
        self.skill_list.setAccessibleName("Your skills")
        self.skill_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.skill_list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.skill_list.currentRowChanged.connect(self._on_row_changed)
        left.addWidget(self.skill_list, stretch=1)
        self.new_btn = QPushButton("New")
        self.new_btn.setAccessibleName("New skill")
        self.new_btn.clicked.connect(self._on_new)
        self.delete_btn = QPushButton("Delete")
        self.delete_btn.setAccessibleName("Delete skill")
        self.delete_btn.setToolTip("Delete this skill.")
        self.delete_btn.clicked.connect(self._on_delete)
        list_buttons = QHBoxLayout()
        list_buttons.setSpacing(8)
        list_buttons.addWidget(self.new_btn)
        list_buttons.addWidget(self.delete_btn)
        left.addLayout(list_buttons)
        columns.addLayout(left, stretch=2)

        # The form scrolls, so notes and errors never push the buttons off a small screen.
        self._form = QWidget()
        self._form.setObjectName("YourSkillsForm")
        form = QVBoxLayout(self._form)
        form.setContentsMargins(0, 0, 6, 0)
        form.setSpacing(6)
        self._empty = QLabel()
        self._empty.setWordWrap(True)
        form.addWidget(self._empty)

        self.name_edit = QLineEdit()
        self.name_edit.setMaxLength(MAX_NAME_CHARS)
        self.name_error = self._add_field(form, "Name", self.name_edit)
        self.description_edit = QLineEdit()
        self.description_edit.setMaxLength(MAX_SKILL_DESCRIPTION_CHARS)
        self.description_edit.setToolTip("Shown beside the name in the @ list, and searched there too.")
        self.description_error = self._add_field(form, "Description (optional)", self.description_edit)
        self.body_edit = InstructionsEditor(cap=MAX_SKILL_BODY_CHARS)
        self.body_edit.setPlaceholderText(PLACEHOLDER)
        self.body_edit.setTabChangesFocus(True)
        # It takes the spare height, and gives it up to notes and errors before the form scrolls.
        self.body_edit.setMinimumHeight(110)
        self.body_edit.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.body_error = self._add_field(form, "What Qube should do", self.body_edit, stretch=1)
        self.body_edit.setAccessibleDescription(f"Up to {MAX_SKILL_BODY_CHARS:,} characters. {HINT_TEXT}")

        below = QHBoxLayout()
        self._hint = QLabel(HINT_TEXT)
        self._hint.setWordWrap(True)
        self.counter = QLabel()
        below.addWidget(self._hint, stretch=1)
        below.addWidget(self.counter, alignment=Qt.AlignmentFlag.AlignTop)
        form.addLayout(below)
        self.notice_labels = []
        for _slot in range(NOTICE_SLOTS):
            label = NoticeLabel()
            label.setWordWrap(True)
            label.setAccessibleDescription("A note about your skill. It doesn't stop it from being saved.")
            label.setVisible(False)
            form.addWidget(label)
            self.notice_labels.append(label)

        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._scroll.setWidget(self._form)
        columns.addWidget(self._scroll, stretch=5)

        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.save_btn = QPushButton("Save")
        self.save_btn.clicked.connect(self._on_save)
        self.close_btn = QPushButton("Close")
        self.close_btn.clicked.connect(self.reject)
        buttons.addWidget(self.status, stretch=1)
        buttons.addWidget(self.save_btn)
        buttons.addWidget(self.close_btn)
        root.addLayout(buttons)

        for button in (self.new_btn, self.delete_btn, self.close_btn):
            button.setAutoDefault(False)
        self.save_btn.setDefault(True)  # Enter in Name or Description saves (UD79)

        for field in (self.name_edit, self.description_edit, self.body_edit):
            field.textChanged.connect(self._on_edited)
        self.body_edit.insert_blocked.connect(self._on_insert_blocked)
        self.body_edit.paste_truncated.connect(self._on_paste_truncated)

        chain = (self.skill_list, self.name_edit, self.description_edit, self.body_edit, self.save_btn, self.close_btn,
                 self.new_btn, self.delete_btn)
        for first, second in zip(chain, chain[1:]):
            QWidget.setTabOrder(first, second)

    def _add_field(self, form: QVBoxLayout, text: str, field: QWidget, *, stretch: int = 0) -> QLabel:
        """A label, its field and the line for the field's error, which is returned."""
        label = QLabel(text)
        label.setObjectName("YourSkillsFieldLabel")
        label.setBuddy(field)
        field.setAccessibleName(text)
        error = QLabel()
        error.setWordWrap(True)
        error.setVisible(False)
        form.addWidget(label)
        form.addWidget(field, stretch=stretch)
        form.addWidget(error)
        return error

    def _apply_styles(self) -> None:
        theme = view_resolved_theme(self.parentWidget(), is_dark=self._is_dark)
        self._card = DialogCard(self, self._container, theme)
        self._hint_style, self._warning_style = theme.style(SETTINGS_HINT), theme.style(SETTINGS_WARNING_LABEL)
        self._container.setStyleSheet(
            theme.style(PRESTIGE_SOURCE_CONTAINER, object_name="YourSkillsContainer")
        )
        self._title.setStyleSheet(theme.style(PRESTIGE_DIALOG_TITLE))
        label_style = theme.style(SETTINGS_LABEL)
        for label in (self._intro, self._empty, *self._form.findChildren(QLabel, "YourSkillsFieldLabel")):
            label.setStyleSheet(label_style)
        for label in (self._problem, self.name_error, self.description_error, self.body_error):
            label.setStyleSheet(self._warning_style)
        for label in (self._hint, *self.notice_labels):
            label.setStyleSheet(self._hint_style)
        self._scroll.setStyleSheet(
            "QScrollArea { background: transparent; border: none; } QWidget#YourSkillsForm { background: transparent; }"
        )
        self._scroll.viewport().setAutoFillBackground(False)
        self.skill_list.setStyleSheet(theme.style(PRESTIGE_DIALOG_LIST))
        for field in (self.name_edit, self.description_edit, self.body_edit):
            field.setStyleSheet(theme.style(SETTINGS_LINE_EDIT))
        apply_brand_primary(self.save_btn, theme=theme)
        apply_brand_danger(self.delete_btn, theme=theme)
        for button in (self.new_btn, self.close_btn):
            apply_brand_style(button, BRAND_SECONDARY, theme=theme)

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802 (Qt)
        super().showEvent(event)
        apply_frameless_dialog_chrome(self)
        _frame_dialog_within_host(self, preferred_width=860, preferred_height=620, min_width=560, min_height=400)

    # -- reading the store ----------------------------------------------------

    def _reload(self) -> None:
        """The list and any load problem, as the store has them. The fields stay as they are."""
        store = get_instruction_store()
        self._skills = store.list_skills()
        problem = store.load_problem
        self._read_only = problem in READ_ONLY_PROBLEMS
        self._problem.setText(PROBLEM_TEXTS.get(problem, ""))
        self._problem.setVisible(problem is not None)
        self._loading = True
        try:
            self.skill_list.clear()
            for skill in self._skills:
                self.skill_list.addItem(skill.name)
        finally:
            self._loading = False
        self._select_shown_row()

    def _select_shown_row(self) -> None:
        row = next((i for i, skill in enumerate(self._skills) if skill.id == self._shown_id), -1)
        self._loading = True
        try:
            self.skill_list.setCurrentRow(row)
        finally:
            self._loading = False

    def _show(self, skill: SavedSkill | None, *, new: bool = False) -> None:
        """Put a skill in the fields, or empty ones for a new skill; with neither, say how to begin."""
        self._shown_id = skill.id if skill else None
        self._writing_new = new
        self._loading = True
        try:
            self.name_edit.setText(skill.name if skill else "")
            self.description_edit.setText(skill.description if skill else "")
            self.body_edit.setPlainText(skill.body if skill else "")
        finally:
            self._loading = False
        self.name_edit.setCursorPosition(0)
        self.description_edit.setCursorPosition(0)
        self._baseline = self._fields()
        self._select_shown_row()
        shown = skill is not None or new
        for widget in (self.name_edit, self.description_edit, self.body_edit):
            widget.setEnabled(shown)
            widget.setReadOnly(self._read_only)
        self._empty.setText("" if shown else (CHOOSE_TEXT if self._skills else EMPTY_TEXT))
        self._empty.setVisible(not shown and not self._read_only)
        self._clear_errors()
        self._set_status("")
        self._refresh_notices()
        self._sync()

    # -- editing ----------------------------------------------------------------

    def _fields(self) -> tuple[str, str, str]:
        """The three texts as the store would save them."""
        return (
            normalize_name(self.name_edit.text()),
            normalize_name(self.description_edit.text()),
            normalize_body(self.body_edit.toPlainText()),
        )

    def has_unsaved_changes(self) -> bool:
        return not self._read_only and self._fields() != self._baseline

    def _on_edited(self, *_args) -> None:
        if self._loading:
            return
        self._clear_errors()
        self._set_status("")
        self._feedback_timer.start()
        self._sync()

    def _on_insert_blocked(self) -> None:
        self._flash_timer.start()
        self._sync_counter()

    def _on_paste_truncated(self, inserted: int) -> None:
        self._set_status(f"Only the first {inserted:,} characters were pasted", warns=True)

    def _sync(self) -> None:
        at_limit = len(self._skills) >= MAX_SKILLS
        self.new_btn.setEnabled(not self._read_only and not at_limit)
        self.new_btn.setToolTip(LIMIT_TEXT if at_limit else NEW_TOOLTIP)
        self.new_btn.setAccessibleDescription(self.new_btn.toolTip())
        self.delete_btn.setEnabled(not self._read_only and self._shown_id is not None)
        self.save_btn.setEnabled(self.has_unsaved_changes())
        self._sync_counter()

    def _sync_counter(self) -> None:
        length = instructions_length(self.body_edit.toPlainText())
        warns = length > MAX_SKILL_BODY_CHARS or self._flash_timer.isActive()
        self.counter.setText(f"{length:,} / {MAX_SKILL_BODY_CHARS:,}")
        self.counter.setAccessibleName(f"{length:,} of {MAX_SKILL_BODY_CHARS:,} characters")
        self.counter.setStyleSheet(self._warning_style if warns else self._hint_style)

    def _refresh_notices(self) -> None:
        """What a skill can't do (UD16), after typing pauses. Saving never waits on them."""
        self._feedback_timer.stop()
        notices = lint_skill(normalize_body(self.body_edit.toPlainText()))
        for index, label in enumerate(self.notice_labels):
            notice = notices[index] if index < len(notices) else None
            label.setText(notice.message if notice else "")
            label.setVisible(notice is not None)

    def _set_status(self, text: str, *, warns: bool = False) -> None:
        self.status.setText(text)
        self.status.setStyleSheet(self._warning_style if warns else self._hint_style)

    def _clear_errors(self) -> None:
        for label in (self.name_error, self.description_error, self.body_error):
            label.clear()
            label.setVisible(False)

    def _show_error(self, code: str) -> bool:
        """The reason beside its field. False for a reason that belongs to no field."""
        for texts, label in (
            (NAME_ERRORS, self.name_error),
            (DESCRIPTION_ERRORS, self.description_error),
            (BODY_ERRORS, self.body_error),
        ):
            if code in texts:
                label.setText(texts[code])
                label.setVisible(True)
                return True
        return False

    # -- saving and deleting ------------------------------------------------------

    def _on_save(self) -> bool:
        if not self.has_unsaved_changes():
            return True
        name, description, body = self._fields()
        self._clear_errors()
        if not name or not body:  # both at once; the store would name the first only
            if not name:
                self._show_error("name_empty")
            if not body:
                self._show_error("body_empty")
            (self.body_edit if name else self.name_edit).setFocus()
            return False
        store = get_instruction_store()
        try:
            if self._shown_id is None:
                self._shown_id = store.create_skill(name, body, description).id
            else:
                store.update_skill(self._shown_id, name=name, body=body, description=description)
        except InvalidProfileError as exc:
            if not self._show_error(exc.code):
                self._set_status(LIMIT_TEXT if exc.code == "too_many_skills" else SAVE_FAILED_TEXT, warns=True)
            return False
        except (StoreWriteError, KeyError) as exc:
            logger.warning("[Settings] your skills: saving failed: %s", type(exc).__name__)
            self._set_status(SAVE_FAILED_TEXT, warns=True)
            return False
        self._writing_new = False
        self._baseline = (name, description, body)
        self._reload()
        self._set_status(SAVED_TEXT)
        self._sync()
        return True

    def _may_leave(self) -> bool:
        """True when nothing is unsaved, or the user gives the changes up. Enter keeps them."""
        if not self.has_unsaved_changes():
            return True
        dialog = PrestigeDialog(
            self,
            "Unsaved changes",
            discard_message(self._baseline[0]),
            is_dark=self._is_dark,
            tone="danger",
            confirm_text="Discard",
            cancel_text="Keep editing",
        )
        return bool(dialog.exec())

    def _on_row_changed(self, row: int) -> None:
        if self._loading or not 0 <= row < len(self._skills):
            return
        skill = self._skills[row]
        if skill.id == self._shown_id:
            return
        if self._may_leave():
            self._show(skill)
        else:
            # After Qt has finished moving the selection.
            QTimer.singleShot(0, self._select_shown_row)

    def _on_new(self) -> None:
        if self._read_only or len(self._skills) >= MAX_SKILLS or not self._may_leave():
            return
        self._show(None, new=True)
        self.name_edit.setFocus()

    def _on_delete(self) -> None:
        skill = next((s for s in self._skills if s.id == self._shown_id), None)
        if skill is None or self._read_only:
            return
        dialog = PrestigeDialog(
            self, "Delete skill", delete_message(skill.name), is_dark=self._is_dark, tone="danger", confirm_text="Delete"
        )
        if not dialog.exec():
            return
        row = self._skills.index(skill)
        try:
            get_instruction_store().delete_skill(skill.id)
        except (StoreWriteError, KeyError) as exc:
            logger.warning("[Settings] your skills: deleting failed: %s", type(exc).__name__)
            self._set_status(DELETE_FAILED_TEXT, warns=True)
            return
        forget_deleted_skills()
        self._shown_id = None
        self._reload()
        self._show(self._skills[min(row, len(self._skills) - 1)] if self._skills else None)

    # -- leaving ----------------------------------------------------------------

    def reject(self) -> None:
        """Every way out comes here: Close, Escape, and the window's own close, also when Qube quits."""
        if self._may_leave():
            super().reject()


def show_your_skills(parent: QWidget | None = None, *, is_dark: bool | None = None) -> None:
    dialog = YourSkillsDialog(parent, is_dark=is_dark)
    try:
        dialog.exec()
    finally:
        dialog.deleteLater()  # its parent, the main window, would keep every one opened
