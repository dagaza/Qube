"""AI & Models → Custom instructions: the card (user-instructions plan §5.11, U4a to U4d; UD64, UD66, UD68).

The card holds no state of its own: the instruction store is the only state, and
``InstructionsHandlersMixin`` (``ui/views/settings/handlers/instructions.py``) reads and saves it.
"""

from __future__ import annotations

import unicodedata

from PyQt6.QtCore import QMimeData, QSize, pyqtSignal
from PyQt6.QtGui import QFocusEvent, QInputMethodEvent, QKeyEvent, QResizeEvent
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QSizePolicy, QWidget

from core.prompt_tiers import Dimension
from core.user_instructions.store import normalize_body
from core.user_instructions.types import MAX_BODY_CHARS
from ui.components.brand_buttons import apply_brand_danger
from ui.components.selector_button import SelectorButton
from ui.views.settings.settings_card_style import begin_settings_section_card
from ui.views.settings.widgets import (
    add_settings_field_row,
    add_settings_full_width_row,
    add_subsection_to_form,
    prepare_settings_card_form,
    prepare_settings_wrapped_label,
)

NONE_PROFILE_LABEL = "None (Qube's defaults)"

INSTRUCTIONS_TOOLTIP = (
    "Instructions Qube follows in its replies and deep research reports, such as the language, "
    "length or format you prefer. They don't choose tools or searches: use @ in the composer or "
    "the Web button for those. Qube's rules on sources still apply. The desktop companion keeps "
    "its own notes."
)

# UD64: three short made-up examples (language, length, format).
EDITOR_PLACEHOLDER = (
    "Tell Qube how you'd like it to answer. For example:\n"
    "• Reply in British English.\n"
    "• Keep answers short unless I ask for more detail.\n"
    "• Use bullet points for steps and lists."
)
EDITOR_PLACEHOLDER_NONE = (
    "No profile is active, so Qube uses its defaults. Choose a profile to edit its instructions."
)

NEW_TOOLTIP = "Create a blank profile and make it the active one."
DUPLICATE_TOOLTIP = "Copy this profile, and make the copy the active one."

# U4b (UD66): what the instructions set, as chips under the editor, in this order.
GOVERNS_PREFIX = "Your instructions set:"
DIMENSION_WORDS = {
    Dimension.LENGTH: "length",
    Dimension.FORMAT: "formatting",
    Dimension.FOLLOW_UPS: "follow-up questions",
}
GOVERNS_TOOLTIP = "Qube leaves out its own suggestions on these, so your instructions decide them."
# The most notices at once: the lint's five, the window note and the sources note.
NOTICE_SLOTS = 7

# U4c: for screen readers. The counter's name is set with its value ("74 of 4,000 characters").
SELECTOR_ACCESSIBLE_NAME = "Custom instructions profile"
SELECTOR_ACCESSIBLE_DESCRIPTION = "The profile Qube follows in its replies. Choose None to use Qube's defaults."
EDITOR_ACCESSIBLE_NAME = "Custom instructions"
EDITOR_ACCESSIBLE_DESCRIPTION = (
    f"Qube follows these in its replies. They are saved as you type, up to {MAX_BODY_CHARS:,} characters."
)
NOTICE_ACCESSIBLE_DESCRIPTION = "A note about your instructions. It doesn't stop them from being saved."


def counter_accessible_name(length: int) -> str:
    return f"{length:,} of {MAX_BODY_CHARS:,} characters"


def governs_text(dimensions) -> str:
    """UD66's line: "Your instructions set: length · formatting · follow-up questions", or "" when none is found."""
    words = [word for dimension, word in DIMENSION_WORDS.items() if dimension in dimensions]
    return f"{GOVERNS_PREFIX} {' · '.join(words)}" if words else ""


def instructions_length(text: str) -> int:
    """The length the counter shows and the cap applies to: the text as the store will save it."""
    return len(normalize_body(text))


def _is_typed_text(text: str) -> bool:
    """True when a key press inserts this text, rather than editing or moving (Backspace, Ctrl+A …)."""
    return bool(text) and all(
        ch in "\r\n\t" or unicodedata.category(ch) not in ("Cc", "Cf", "Cs", "Co", "Cn") for ch in text
    )


class InstructionsEditor(QPlainTextEdit):
    """A text editor that never grows its text past the cap (UD68).

    Typing past the cap is blocked; a paste inserts what fits. A text already over the cap, as a stored one can be,
    may still be edited, as long as an edit doesn't make it longer.
    """

    insert_blocked = pyqtSignal()
    paste_truncated = pyqtSignal(int)  # how many characters of the paste were inserted
    focus_left = pyqtSignal()

    def __init__(self, cap: int = MAX_BODY_CHARS, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._cap = cap

    @property
    def cap(self) -> int:
        return self._cap

    def _lengths_with(self, inserted: str) -> tuple[int, int]:
        """The length now, and after ``inserted`` replaces the selection."""
        text = self.toPlainText()
        cursor = self.textCursor()
        start, end = cursor.selectionStart(), cursor.selectionEnd()
        return instructions_length(text), instructions_length(text[:start] + inserted + text[end:])

    def _allows(self, inserted: str) -> bool:
        before, after = self._lengths_with(inserted)
        return after <= self._cap or after <= before

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 (Qt)
        text = event.text()
        if _is_typed_text(text) and not self._allows(text.replace("\r", "\n")):
            event.accept()
            self.insert_blocked.emit()
            return
        super().keyPressEvent(event)

    def inputMethodEvent(self, event: QInputMethodEvent) -> None:  # noqa: N802 (Qt)
        commit = event.commitString()
        if commit and not self._allows(commit):
            event.setCommitString("")
            self.insert_blocked.emit()
        super().inputMethodEvent(event)

    def insertFromMimeData(self, source: QMimeData) -> None:  # noqa: N802 (Qt)
        """Paste and drop: insert what fits, as one step that Undo takes back."""
        if source is None or not source.hasText():
            super().insertFromMimeData(source)
            return
        pasted = source.text()
        if self._allows(pasted):
            super().insertFromMimeData(source)
            return
        low, high = 0, len(pasted)
        while low < high:  # the longest start of the paste that fits
            mid = (low + high + 1) // 2
            if self._lengths_with(pasted[:mid])[1] <= self._cap:
                low = mid
            else:
                high = mid - 1
        if low == 0:
            self.insert_blocked.emit()
            return
        self.textCursor().insertText(pasted[:low])
        self.ensureCursorVisible()
        self.paste_truncated.emit(instructions_length(pasted[:low]))

    def focusOutEvent(self, event: QFocusEvent) -> None:  # noqa: N802 (Qt)
        super().focusOutEvent(event)
        self.focus_left.emit()


class NoticeLabel(QLabel):
    """A wrapped notice whose height follows its width.

    The settings form sizes a row by its widget's size hint, and a wrapped QLabel's hint guesses a narrower width,
    so each notice would get a spare line.
    """

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt)
        hint = super().sizeHint()
        if self.wordWrap() and self.width() > 0:
            hint.setHeight(self.heightForWidth(self.width()))
        return hint

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 (Qt)
        super().resizeEvent(event)
        if event.oldSize().width() != event.size().width():
            self.updateGeometry()


def build_instructions_card(host, *, is_dark: bool) -> QWidget:
    """The "Custom instructions" card, between Generation and Chat style & Reasoning skills (§5.11)."""
    card, card_layout = begin_settings_section_card(host, is_dark=is_dark)
    form_host, form = prepare_settings_card_form(card_layout)
    title = add_subsection_to_form(form, "Custom instructions", anchor="instructions")
    title.setToolTip(INSTRUCTIONS_TOOLTIP)

    # A load problem (§5.2): one line, above the controls.
    host.instructions_problem_row = QWidget()
    problem_layout = QHBoxLayout(host.instructions_problem_row)
    problem_layout.setContentsMargins(0, 0, 0, 0)
    host.instructions_problem_label = QLabel()
    prepare_settings_wrapped_label(host.instructions_problem_label)
    host.instructions_problem_dismiss_btn = QPushButton("Dismiss")
    host.instructions_problem_dismiss_btn.clicked.connect(host._dismiss_instructions_problem)
    problem_layout.addWidget(host.instructions_problem_label, stretch=1)
    problem_layout.addWidget(host.instructions_problem_dismiss_btn)
    host.instructions_problem_row.setVisible(False)
    add_settings_full_width_row(form, host.instructions_problem_row)

    host.instructions_profile_selector = SelectorButton(NONE_PROFILE_LABEL, is_dark=is_dark)
    host.instructions_profile_selector.setToolTip(INSTRUCTIONS_TOOLTIP)
    host.instructions_profile_selector.setAccessibleName(SELECTOR_ACCESSIBLE_NAME)
    host.instructions_profile_selector.setAccessibleDescription(SELECTOR_ACCESSIBLE_DESCRIPTION)
    # A label of its own, so the controls help lists it (U4c); its buddy ties it to the selector, as a text label's would.
    host.instructions_profile_label = QLabel("Profile")
    host.instructions_profile_label.setBuddy(host.instructions_profile_selector)
    add_settings_field_row(form, host.instructions_profile_label, host.instructions_profile_selector)

    # Managing profiles (U4d, UD64): New, Rename, Duplicate and Delete.
    buttons_row = QWidget()
    buttons_layout = QHBoxLayout(buttons_row)
    buttons_layout.setContentsMargins(0, 0, 0, 0)
    buttons_layout.setSpacing(8)
    host.instructions_new_btn = QPushButton("New")
    host.instructions_new_btn.setToolTip(NEW_TOOLTIP)
    host.instructions_new_btn.clicked.connect(host._on_instructions_new)
    host.instructions_rename_btn = QPushButton("Rename")
    host.instructions_rename_btn.setToolTip("Rename this profile.")
    host.instructions_rename_btn.clicked.connect(host._on_instructions_rename)
    host.instructions_duplicate_btn = QPushButton("Duplicate")
    host.instructions_duplicate_btn.setToolTip(DUPLICATE_TOOLTIP)
    host.instructions_duplicate_btn.clicked.connect(host._on_instructions_duplicate)
    host.instructions_delete_btn = QPushButton("Delete")
    apply_brand_danger(host.instructions_delete_btn)
    host.instructions_delete_btn.setToolTip("Delete this profile and its instructions.")
    host.instructions_delete_btn.clicked.connect(host._on_instructions_delete)
    for button in (
        host.instructions_new_btn,
        host.instructions_rename_btn,
        host.instructions_duplicate_btn,
        host.instructions_delete_btn,
    ):
        buttons_layout.addWidget(button)
    buttons_layout.addStretch(1)
    add_settings_full_width_row(form, buttons_row)

    for button, name in (
        (host.instructions_new_btn, "New profile"),
        (host.instructions_rename_btn, "Rename profile"),
        (host.instructions_duplicate_btn, "Duplicate profile"),
        (host.instructions_delete_btn, "Delete profile"),
    ):
        button.setAccessibleName(name)
        button.setAccessibleDescription(button.toolTip())

    host.instructions_editor = InstructionsEditor()
    host.instructions_editor.setAccessibleName(EDITOR_ACCESSIBLE_NAME)
    host.instructions_editor.setAccessibleDescription(EDITOR_ACCESSIBLE_DESCRIPTION)
    host.instructions_editor.setMinimumHeight(150)
    host.instructions_editor.setTabChangesFocus(True)
    host.instructions_editor.setToolTip(INSTRUCTIONS_TOOLTIP)
    add_settings_full_width_row(form, host.instructions_editor)

    status_row = QWidget()
    status_layout = QHBoxLayout(status_row)
    status_layout.setContentsMargins(0, 0, 0, 0)
    host.instructions_status_label = QLabel()
    host.instructions_status_label.setObjectName("SettingsHint")
    prepare_settings_wrapped_label(host.instructions_status_label)
    host.instructions_counter_label = QLabel()
    host.instructions_counter_label.setObjectName("SettingsHint")
    status_layout.addWidget(host.instructions_status_label, stretch=1)
    status_layout.addWidget(host.instructions_counter_label)
    add_settings_full_width_row(form, status_row)

    # What the instructions set, and the notices (U4b; UD16, UD50, UD66): refreshed after typing pauses, and never
    # in the way of saving. One form row each, so wrapped lines get their height; a hidden row takes no room.
    host.instructions_governs_row = QWidget()
    host.instructions_governs_row.setToolTip(GOVERNS_TOOLTIP)
    host.instructions_governs_row.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
    governs_layout = QHBoxLayout(host.instructions_governs_row)
    governs_layout.setContentsMargins(0, 2, 0, 2)
    governs_layout.setSpacing(6)
    host.instructions_governs_prefix = QLabel(GOVERNS_PREFIX)
    host.instructions_governs_prefix.setObjectName("SettingsHint")
    governs_layout.addWidget(host.instructions_governs_prefix)
    host.instructions_governs_chips = {}
    for dimension, word in DIMENSION_WORDS.items():
        chip = QLabel(word)
        chip.setObjectName("InstructionsChip")
        chip.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        governs_layout.addWidget(chip)
        host.instructions_governs_chips[dimension] = chip
    governs_layout.addStretch(1)
    host.instructions_governs_row.setVisible(False)
    add_settings_full_width_row(form, host.instructions_governs_row)

    host.instructions_notice_labels = []
    for _slot in range(NOTICE_SLOTS):
        label = NoticeLabel()
        label.setAccessibleDescription(NOTICE_ACCESSIBLE_DESCRIPTION)
        label.setObjectName("SettingsHint")
        prepare_settings_wrapped_label(label)
        label.setVisible(False)
        add_settings_full_width_row(form, label)
        host.instructions_notice_labels.append(label)

    card_layout.addWidget(form_host)

    # By keyboard (U4c): the selector, the editor, then New, Rename, Duplicate and Delete.
    chain = (
        host.instructions_profile_selector,
        host.instructions_editor,
        host.instructions_new_btn,
        host.instructions_rename_btn,
        host.instructions_duplicate_btn,
        host.instructions_delete_btn,
    )
    for first, second in zip(chain, chain[1:]):
        QWidget.setTabOrder(first, second)

    host.instructions_card = card  # the AI & Models tour points at it (U4c)
    host._init_instructions_card(is_dark=is_dark)
    return card
