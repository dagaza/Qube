"""Settings handler mixin: InstructionsHandlersMixin (user-instructions plan §5.11, U4a, U4d and U4b; UD64, UD66, UD68).

The Custom instructions card reads the instruction store and saves to it. Nothing the user types is lost:
the text is saved 500 ms after typing stops, when the editor loses focus, when Settings hides (closing the
window sends that too) and when Qube quits. A failed save keeps the text in the editor and tries again.
"""

from __future__ import annotations

import logging
import unicodedata

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import QApplication, QListWidget, QMenu, QWidgetAction

from core.theme.view_theme import view_resolved_theme
from core.theme.widget_styles import ACCENT_CHIP, SETTINGS_HINT, SETTINGS_WARNING_LABEL
from core.user_instructions.governs import governed_dimensions
from core.user_instructions.lint import LintNotice, lint
from core.user_instructions.store import (
    InvalidProfileError,
    LoadProblem,
    StoreWriteError,
    get_instruction_store,
    normalize_body,
    normalize_name,
)
from core.user_instructions.types import MAX_BODY_CHARS, MAX_NAME_CHARS, MAX_PROFILES
from core.user_instructions.window_note import sources_note, window_note
from ui.components.prestige_dialog import PrestigeDialog

logger = logging.getLogger("Qube.UI.Settings.Instructions")

SAVE_PAUSE_MS = 500
COUNTER_FLASH_MS = 1500
FEEDBACK_PAUSE_MS = 500  # the chips and notices follow typing pauses, as saving does

SAVE_FAILED_TEXT = "Couldn't save your instructions. Qube will try again when you next edit them."
CHOICE_FAILED_TEXT = "Couldn't change the profile: Qube couldn't save your choice."
OVER_CAP_TEXT = f"Not saved: shorten to {MAX_BODY_CHARS:,} characters"  # UD68
PROFILES_CHANGE_FAILED_TEXT = "Couldn't save the change to your profiles."
LIMIT_TEXT = f"You have {MAX_PROFILES} profiles, the most Qube keeps. Delete one to add another."

# U4d: managing profiles.
NEW_PROFILE_NAME = "New profile"
NEW_TITLE, NEW_MESSAGE = "New profile", "Name your new profile."
RENAME_TITLE, RENAME_MESSAGE = "Rename profile", "Enter a new name for this profile."
DELETE_TITLE = "Delete profile"
NAME_ERROR_TEXTS = {
    "name_empty": "The name can't be empty.",
    "name_too_long": f"Names can be up to {MAX_NAME_CHARS} characters.",
    "name_taken": "A profile with this name already exists.",
}


def delete_message(name: str) -> str:
    return f'Delete "{name}"? Its instructions can\'t be recovered.'


def free_profile_name(names, base: str = NEW_PROFILE_NAME) -> str:
    """"New profile", then "New profile 2" …: the first name no profile has (names compare as the store does)."""
    taken = {unicodedata.normalize("NFC", normalize_name(name)).casefold() for name in names}
    candidate, number = base, 1
    while unicodedata.normalize("NFC", candidate).casefold() in taken:
        number += 1
        candidate = f"{base} {number}"
    return candidate


def paste_truncated_text(inserted: int) -> str:
    """UD68's line; with an empty editor it reads "Only the first 4,000 characters were pasted"."""
    return f"Only the first {inserted:,} characters were pasted"


PROBLEM_TEXTS = {
    LoadProblem.DAMAGED: (
        "Your saved instructions couldn't be read, so Qube set them aside and started fresh. "
        "The old file is kept next to the new one."
    ),
    LoadProblem.PARTLY_DAMAGED: (
        "Some saved instructions couldn't be read. The rest are here, and a copy of the old file is kept."
    ),
    LoadProblem.UNREADABLE: (
        "Qube can't read your saved instructions right now (the file may be locked). "
        "Changes can't be saved until it can."
    ),
    LoadProblem.NEWER: (
        "These instructions were saved by a newer version of Qube, so they can't be changed here."
    ),
}
# With these, the card is read-only, because choosing a profile writes the file too (set_active).
READ_ONLY_PROBLEMS = frozenset({LoadProblem.UNREADABLE, LoadProblem.NEWER})


class InstructionsHandlersMixin:
    """Handlers for the Custom instructions card (``sections/ai_models_instructions.py``)."""

    # -- set-up -------------------------------------------------------------

    def _init_instructions_card(self, *, is_dark: bool) -> None:
        self._instructions_is_dark = is_dark
        self._instructions_profile_id: str | None = None  # the profile shown in the editor
        self._instructions_loading = False
        self._instructions_read_only = False
        self._instructions_save_failed = False
        self._instructions_paste_note = ""
        self._instructions_status_override = ""
        self._instructions_counter_flash = False
        self._instructions_problem: LoadProblem | None = None
        self._instructions_problem_dismissed = False

        self._instructions_save_timer = QTimer(self)
        self._instructions_save_timer.setSingleShot(True)
        self._instructions_save_timer.setInterval(SAVE_PAUSE_MS)
        self._instructions_save_timer.timeout.connect(self._save_instructions_now)
        self._instructions_flash_timer = QTimer(self)
        self._instructions_flash_timer.setSingleShot(True)
        self._instructions_flash_timer.setInterval(COUNTER_FLASH_MS)
        self._instructions_flash_timer.timeout.connect(self._end_instructions_counter_flash)
        self._instructions_feedback_timer = QTimer(self)
        self._instructions_feedback_timer.setSingleShot(True)
        self._instructions_feedback_timer.setInterval(FEEDBACK_PAUSE_MS)
        self._instructions_feedback_timer.timeout.connect(self._refresh_instructions_feedback)
        self._instructions_window_timer = QTimer(self)
        self._instructions_window_timer.setSingleShot(True)
        self._instructions_window_timer.setInterval(0)
        self._instructions_window_timer.timeout.connect(self._refresh_instructions_feedback)
        self._style_instructions_feedback()

        # The window note follows the window the budget uses: a model load, an engine switch, the context setting
        # (A15, UD73). An eject sends nothing; the note catches up at the next pause, or when Settings is shown.
        engine_mode_changed = getattr(self, "engine_mode_changed", None)
        if engine_mode_changed is not None:
            engine_mode_changed.connect(self._on_instructions_window_changed)
        native_engine = (getattr(self, "workers", None) or {}).get("native_engine")
        if native_engine is not None and hasattr(native_engine, "load_finished"):
            native_engine.load_finished.connect(self._on_instructions_window_changed)
        context_spin = getattr(self, "llm_ctx_spin", None)
        if context_spin is not None:
            context_spin.valueChanged.connect(self._on_instructions_window_changed)

        editor = self.instructions_editor
        editor.textChanged.connect(self._on_instructions_text_changed)
        editor.focus_left.connect(self._flush_instructions_save)
        editor.insert_blocked.connect(self._on_instructions_insert_blocked)
        editor.paste_truncated.connect(self._on_instructions_paste_truncated)
        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self._flush_instructions_save)

        self._refresh_instructions_card()

    def _instructions_card_built(self) -> bool:
        return getattr(self, "_instructions_save_timer", None) is not None

    # -- reading the store ----------------------------------------------------

    def _refresh_instructions_card(self) -> None:
        """Show the store as it is: the load problem, the profiles, and the active one's text."""
        store = get_instruction_store()
        problem = store.load_problem
        if problem is not None and problem is not self._instructions_problem:
            self._instructions_problem = problem
            self._instructions_problem_dismissed = False
        profiles = store.list_profiles()
        active_id = store.active_profile_id
        self._instructions_read_only = problem in READ_ONLY_PROBLEMS
        self._rebuild_instructions_selector(profiles)
        self._show_instructions_profile(active_id, profiles)
        self._sync_instructions_problem_row()

    def _rebuild_instructions_selector(self, profiles) -> None:
        from ui.views.settings.sections.ai_models_instructions import NONE_PROFILE_LABEL
        from ui.views.settings.widgets import register_settings_selector_width

        selector = self.instructions_profile_selector
        items = [(NONE_PROFILE_LABEL, None)] + [(profile.name, profile.id) for profile in profiles]
        register_settings_selector_width(selector, *(label for label, _pid in items))

        old_menu = selector.menu()
        if old_menu is not None:
            old_menu.deleteLater()
        menu = QMenu(selector)
        menu.setObjectName("PrestigeMenu")
        menu.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        if hasattr(self, "_apply_menu_theme"):
            self._apply_menu_theme(menu, self._instructions_is_dark)
        list_widget = QListWidget()
        list_widget.setObjectName("PrestigeMenuList")
        for label, _pid in items:
            list_widget.addItem(label)
        list_widget.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        list_widget.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        list_widget.setFixedHeight(min(len(items) * 32 + 10, 400))
        menu.aboutToShow.connect(
            lambda: list_widget.setFixedWidth(max(selector.width() - 8, list_widget.sizeHintForColumn(0) + 40, 220))
        )

        def chosen(item) -> None:
            # By row, not by label: a profile may be named like the "None" entry.
            row = list_widget.row(item)
            menu.hide()
            if 0 <= row < len(items):
                self._on_instructions_profile_chosen(items[row][1])

        list_widget.itemClicked.connect(chosen)
        action = QWidgetAction(menu)
        action.setDefaultWidget(list_widget)
        menu.addAction(action)
        selector.setMenu(menu)
        selector.setEnabled(not self._instructions_read_only)

    def _show_instructions_profile(self, profile_id: str | None, profiles=None) -> None:
        """Put a profile's text in the editor (or none, for "None"), without saving anything."""
        from ui.views.settings.sections.ai_models_instructions import (
            EDITOR_PLACEHOLDER,
            EDITOR_PLACEHOLDER_NONE,
            NONE_PROFILE_LABEL,
        )
        from ui.views.settings.widgets import refit_settings_selector_width

        if profiles is None:
            profiles = get_instruction_store().list_profiles()
        profile = next((p for p in profiles if p.id == profile_id), None)
        self._instructions_profile_id = profile.id if profile else None
        self._instructions_save_timer.stop()
        self._instructions_save_failed = False
        self._instructions_paste_note = ""
        self._instructions_status_override = ""

        editor = self.instructions_editor
        self._instructions_loading = True
        try:
            editor.setPlainText(profile.body if profile else "")
        finally:
            self._instructions_loading = False
        editor.setPlaceholderText(EDITOR_PLACEHOLDER if profile else EDITOR_PLACEHOLDER_NONE)
        editor.setEnabled(profile is not None)  # "None" disables the editor (UD64)
        editor.setReadOnly(self._instructions_read_only)

        selector = self.instructions_profile_selector
        selector.setText(profile.name if profile else NONE_PROFILE_LABEL)
        refit_settings_selector_width(selector)
        self._sync_instructions_buttons(len(profiles))
        self._sync_instructions_status()
        self._refresh_instructions_feedback()

    # -- choosing ------------------------------------------------------------

    def _on_instructions_profile_chosen(self, profile_id: str | None) -> None:
        """Choosing a profile makes it active and loads its text; "None" keeps every profile (UQ14, UD64)."""
        if self._instructions_read_only or profile_id == self._instructions_profile_id:
            return
        if not self._flush_instructions_save():
            return  # the shown text isn't saved: switching would lose it
        try:
            get_instruction_store().set_active(profile_id)
        except (StoreWriteError, KeyError) as exc:
            logger.warning("[Settings] instructions: choosing a profile failed: %s", type(exc).__name__)
            self._refresh_instructions_card()
            self._set_instructions_status_override(CHOICE_FAILED_TEXT)
            return
        self._show_instructions_profile(profile_id)

    # -- editing and saving ---------------------------------------------------

    def _on_instructions_text_changed(self) -> None:
        if self._instructions_loading:
            return
        self._instructions_paste_note = ""
        self._instructions_status_override = ""
        self._sync_instructions_status()
        if self._instructions_profile_id is not None:
            self._instructions_feedback_timer.start()
        if self._instructions_profile_id is not None and not self._instructions_read_only:
            self._instructions_save_timer.start()

    def _instructions_unsaved(self) -> bool:
        """True when the editor holds text the store doesn't have."""
        if self._instructions_profile_id is None or self._instructions_read_only:
            return False
        profile = next(
            (p for p in get_instruction_store().list_profiles() if p.id == self._instructions_profile_id), None
        )
        if profile is None:
            return False
        return normalize_body(self.instructions_editor.toPlainText()) != profile.body

    def _save_instructions_now(self) -> bool:
        """Save the editor's text if it changed. True when the store now has what the editor shows."""
        if not self._instructions_card_built():
            return True
        self._instructions_save_timer.stop()
        profile_id = self._instructions_profile_id
        if profile_id is None or self._instructions_read_only:
            return True
        body = normalize_body(self.instructions_editor.toPlainText())
        if not self._instructions_unsaved():
            if self._instructions_save_failed:
                self._instructions_save_failed = False
                self._sync_instructions_status()
            return True
        if len(body) > MAX_BODY_CHARS:
            return False  # saving waits until the text is short enough; the status line says so (UD68)
        try:
            get_instruction_store().update_body(profile_id, body)
        except StoreWriteError as exc:
            logger.warning("[Settings] instructions: save failed: %s", exc)
            self._instructions_save_failed = True
            self._sync_instructions_status()
            return False
        except (KeyError, InvalidProfileError) as exc:
            logger.warning("[Settings] instructions: save refused: %s", type(exc).__name__)
            self._instructions_save_failed = True
            self._sync_instructions_status()
            return False
        self._instructions_save_failed = False
        self._sync_instructions_status()
        return True

    def _flush_instructions_save(self) -> bool:
        """Save now, as on focus-out, hide and quit. True when nothing is left unsaved."""
        if not self._instructions_card_built():
            return True
        try:
            return self._save_instructions_now()
        except RuntimeError:  # the card's widgets are gone (Qube is closing)
            return True

    # -- managing profiles (U4d) -------------------------------------------------

    def _sync_instructions_buttons(self, profile_count: int) -> None:
        from ui.views.settings.sections.ai_models_instructions import DUPLICATE_TOOLTIP, NEW_TOOLTIP

        if not hasattr(self, "instructions_new_btn"):
            return
        writable = not self._instructions_read_only
        shown = self._instructions_profile_id is not None
        at_limit = profile_count >= MAX_PROFILES
        self.instructions_new_btn.setEnabled(writable and not at_limit)
        self.instructions_new_btn.setToolTip(LIMIT_TEXT if at_limit else NEW_TOOLTIP)
        self.instructions_new_btn.setAccessibleDescription(self.instructions_new_btn.toolTip())  # U4c
        self.instructions_rename_btn.setEnabled(writable and shown)
        self.instructions_duplicate_btn.setEnabled(writable and shown and not at_limit)
        self.instructions_duplicate_btn.setToolTip(LIMIT_TEXT if at_limit else DUPLICATE_TOOLTIP)
        self.instructions_duplicate_btn.setAccessibleDescription(self.instructions_duplicate_btn.toolTip())
        self.instructions_delete_btn.setEnabled(writable and shown)

    def _ask_instructions_name(self, *, title: str, message: str, default: str, confirm: str, attempt):
        """Ask for a name until ``attempt(name)`` accepts it, or the user cancels (None).

        A name the store refuses opens the dialog again, with the reason and the name as typed.
        """
        error, text = "", default
        while True:
            dialog = PrestigeDialog(
                self.window(),
                title,
                f"{error}\n\n{message}" if error else message,
                is_dark=self._instructions_is_dark,
                is_input=True,
                default_text=text,
                confirm_text=confirm,
            )
            answer = dialog.exec()
            if answer is None:
                return None
            try:
                return attempt(answer)
            except InvalidProfileError as exc:
                if exc.code not in NAME_ERROR_TEXTS:
                    raise
                error, text = NAME_ERROR_TEXTS[exc.code], answer

    def _instructions_change_failed(self, exc: Exception) -> None:
        logger.warning("[Settings] instructions: changing profiles failed: %s", type(exc).__name__)
        text = LIMIT_TEXT if getattr(exc, "code", "") == "too_many_profiles" else PROFILES_CHANGE_FAILED_TEXT
        self._refresh_instructions_card()
        self._set_instructions_status_override(text)

    def _focus_instructions_editor(self) -> None:
        editor = self.instructions_editor
        editor.setFocus()
        cursor = editor.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        editor.setTextCursor(cursor)

    def _on_instructions_new(self) -> None:
        """A blank profile, named in a dialog, made active, with the cursor in the editor (UD64)."""
        if self._instructions_read_only or not self._flush_instructions_save():
            return  # the shown text isn't saved: showing another profile would lose it
        store = get_instruction_store()
        try:
            profile = self._ask_instructions_name(
                title=NEW_TITLE,
                message=NEW_MESSAGE,
                default=free_profile_name(p.name for p in store.list_profiles()),
                confirm="CREATE",
                attempt=store.create_profile,
            )
            if profile is None:
                return
            store.set_active(profile.id)
        except (InvalidProfileError, StoreWriteError) as exc:
            self._instructions_change_failed(exc)
            return
        self._refresh_instructions_card()
        self._focus_instructions_editor()

    def _on_instructions_rename(self) -> None:
        profile_id = self._instructions_profile_id
        if profile_id is None or self._instructions_read_only:
            return
        store = get_instruction_store()
        current = next((p.name for p in store.list_profiles() if p.id == profile_id), "")

        def rename(name: str) -> str:
            store.rename_profile(profile_id, name)
            return name

        try:
            if self._ask_instructions_name(
                title=RENAME_TITLE, message=RENAME_MESSAGE, default=current, confirm="RENAME", attempt=rename
            ) is None:
                return
        except (InvalidProfileError, StoreWriteError, KeyError) as exc:
            self._instructions_change_failed(exc)
            return
        # The editor keeps its text, saved or not: only the names change.
        from ui.views.settings.widgets import refit_settings_selector_width

        profiles = store.list_profiles()
        self._rebuild_instructions_selector(profiles)
        self.instructions_profile_selector.setText(next(p.name for p in profiles if p.id == profile_id))
        refit_settings_selector_width(self.instructions_profile_selector)

    def _on_instructions_duplicate(self) -> None:
        """A copy of the shown profile, with its latest text, made active."""
        profile_id = self._instructions_profile_id
        if profile_id is None or self._instructions_read_only or not self._flush_instructions_save():
            return
        store = get_instruction_store()
        try:
            copy = store.duplicate_profile(profile_id)
            store.set_active(copy.id)
        except (InvalidProfileError, StoreWriteError, KeyError) as exc:
            self._instructions_change_failed(exc)
            return
        self._refresh_instructions_card()

    def _on_instructions_delete(self) -> None:
        profile_id = self._instructions_profile_id
        if profile_id is None or self._instructions_read_only:
            return
        self._flush_instructions_save()  # a waiting save runs first, in case the deletion is cancelled
        store = get_instruction_store()
        name = next((p.name for p in store.list_profiles() if p.id == profile_id), "")
        dialog = PrestigeDialog(
            self.window(),
            DELETE_TITLE,
            delete_message(name),
            is_dark=self._instructions_is_dark,
            tone="danger",
            confirm_text="DELETE",
        )
        if not dialog.exec():
            return
        try:
            store.delete_profile(profile_id)  # if it was the active one, none is active now
        except (StoreWriteError, KeyError) as exc:
            self._instructions_change_failed(exc)
            return
        self._refresh_instructions_card()

    # -- the cap (UD68) ---------------------------------------------------------

    def _on_instructions_insert_blocked(self) -> None:
        self._instructions_counter_flash = True
        self._instructions_flash_timer.start()
        self._sync_instructions_status()

    def _end_instructions_counter_flash(self) -> None:
        self._instructions_counter_flash = False
        self._sync_instructions_status()

    def _on_instructions_paste_truncated(self, inserted: int) -> None:
        self._instructions_paste_note = paste_truncated_text(inserted)
        self._sync_instructions_status()

    # -- the lines under the editor -------------------------------------------

    def _set_instructions_status_override(self, text: str) -> None:
        self._instructions_status_override = text
        self._sync_instructions_status()

    def _instructions_status_text(self) -> tuple[str, bool]:
        """The line under the editor, and whether it is a warning. One line: the most important first."""
        length = len(normalize_body(self.instructions_editor.toPlainText()))
        if self._instructions_status_override:
            return self._instructions_status_override, True
        if self._instructions_save_failed:
            return SAVE_FAILED_TEXT, True
        if self._instructions_profile_id is not None and length > MAX_BODY_CHARS:
            return OVER_CAP_TEXT, True
        if self._instructions_paste_note:
            return self._instructions_paste_note, True
        return "", False

    def _sync_instructions_status(self) -> None:
        from ui.views.settings.sections.ai_models_instructions import counter_accessible_name

        theme = view_resolved_theme(self, is_dark=self._instructions_is_dark)
        hint, warning = theme.style(SETTINGS_HINT), theme.style(SETTINGS_WARNING_LABEL)

        length = len(normalize_body(self.instructions_editor.toPlainText()))
        counter = self.instructions_counter_label
        counter.setText(f"{length:,} / {MAX_BODY_CHARS:,}")
        counter.setAccessibleName(counter_accessible_name(length))
        counter_warns = length > MAX_BODY_CHARS or self._instructions_counter_flash
        counter.setObjectName("InstructionsWarning" if counter_warns else "SettingsHint")
        counter.setStyleSheet(warning if counter_warns else hint)
        counter.setVisible(self._instructions_profile_id is not None)

        text, warns = self._instructions_status_text()
        status = self.instructions_status_label
        status.setText(text)
        status.setObjectName("InstructionsWarning" if warns else "SettingsHint")
        status.setStyleSheet(warning if warns else hint)

    def _restyle_instructions_card(self, is_dark: bool) -> None:
        """After a theme change."""
        if not self._instructions_card_built():
            return
        self._instructions_is_dark = is_dark
        self._sync_instructions_status()
        self._style_instructions_feedback()
        self._sync_instructions_problem_row()

    # -- what the instructions set, and the notices (U4b) --------------------------

    def _on_instructions_window_changed(self, *_args) -> None:
        """Deferred, so the worker's own slots for the same change run first."""
        if self._instructions_card_built():
            self._instructions_window_timer.start()

    def _instructions_context_window(self) -> int | None:
        """The window the budget uses (``LLMWorker.active_context_window``, UD73), or None when it isn't known."""
        read = getattr(getattr(self, "llm_worker", None), "active_context_window", None)
        if not callable(read):
            return None
        try:
            value = read()
        except Exception as exc:  # the note is advice: without a window there is none
            logger.debug("[Settings] instructions: no context window: %s", type(exc).__name__)
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            return None
        return value

    def _instructions_feedback(self) -> tuple[frozenset, tuple[LintNotice, ...]]:
        """The dimensions and notices for the editor's text as it will be saved; none without text (as for "None")."""
        body = normalize_body(self.instructions_editor.toPlainText())
        if not body:
            return frozenset(), ()
        notices = list(lint(body))
        for note in (window_note(self._instructions_context_window(), len(body)), sources_note(body)):
            if note is not None:
                notices.append(note)
        return governed_dimensions(body), tuple(notices)

    def _refresh_instructions_feedback(self) -> None:
        """The chips and the notices: the lint's, the window note, the sources note (UD66). Saving never waits on them."""
        from ui.views.settings.sections.ai_models_instructions import governs_text

        if not self._instructions_card_built():
            return
        self._instructions_feedback_timer.stop()
        self._instructions_window_timer.stop()
        dimensions, notices = self._instructions_feedback()
        for dimension, chip in self.instructions_governs_chips.items():
            chip.setVisible(dimension in dimensions)
        self.instructions_governs_row.setVisible(bool(dimensions))
        self.instructions_governs_row.setAccessibleName(governs_text(dimensions))

        for index, label in enumerate(self.instructions_notice_labels):
            notice = notices[index] if index < len(notices) else None
            label.setText(notice.message if notice else "")
            label.setProperty("noticeCode", notice.code if notice else "")
            label.setVisible(notice is not None)

    def _style_instructions_feedback(self) -> None:
        theme = view_resolved_theme(self, is_dark=self._instructions_is_dark)
        hint = theme.style(SETTINGS_HINT)
        self.instructions_governs_prefix.setStyleSheet(hint)
        chip = theme.style(ACCENT_CHIP)
        for label in self.instructions_governs_chips.values():
            label.setStyleSheet(chip)
        for label in self.instructions_notice_labels:
            label.setStyleSheet(hint)

    # -- the user's own skills (U11a) ---------------------------------------------

    def _on_your_skills(self) -> None:
        from ui.components.your_skills_dialog import show_your_skills

        show_your_skills(self.window(), is_dark=self._instructions_is_dark)
        # A renamed or deleted skill may be among the message box's chips and recent mentions.
        conversations = getattr(self.window(), "conversations_view", None)
        if conversations is not None and hasattr(conversations, "refresh_skill_chips"):
            conversations.refresh_skill_chips()

    # -- load problems (§5.2) ---------------------------------------------------

    def _sync_instructions_problem_row(self) -> None:
        problem = self._instructions_problem
        row = self.instructions_problem_row
        if problem is None or self._instructions_problem_dismissed:
            row.setVisible(False)
            return
        theme = view_resolved_theme(self, is_dark=self._instructions_is_dark)
        self.instructions_problem_label.setText(PROBLEM_TEXTS[problem])
        self.instructions_problem_label.setStyleSheet(theme.style(SETTINGS_WARNING_LABEL))
        # While the card is read-only, the line says why, so it stays.
        self.instructions_problem_dismiss_btn.setVisible(problem not in READ_ONLY_PROBLEMS)
        row.setVisible(True)

    def _dismiss_instructions_problem(self) -> None:
        if self._instructions_problem in READ_ONLY_PROBLEMS:
            return
        self._instructions_problem_dismissed = True
        self._sync_instructions_problem_row()
