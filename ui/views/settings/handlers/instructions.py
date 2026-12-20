"""Settings handler mixin: InstructionsHandlersMixin (user-instructions plan §5.11, U4a; UD64, UD68).

The Custom instructions card reads the instruction store and saves to it. Nothing the user types is lost:
the text is saved 500 ms after typing stops, when the editor loses focus, when Settings hides (closing the
window sends that too) and when Qube quits. A failed save keeps the text in the editor and tries again.
"""

from __future__ import annotations

import logging

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import QApplication, QListWidget, QMenu, QWidgetAction

from core.theme.view_theme import view_resolved_theme
from core.theme.widget_styles import SETTINGS_HINT, SETTINGS_WARNING_LABEL
from core.user_instructions.store import (
    InvalidProfileError,
    LoadProblem,
    StoreWriteError,
    get_instruction_store,
    normalize_body,
)
from core.user_instructions.types import MAX_BODY_CHARS

logger = logging.getLogger("Qube.UI.Settings.Instructions")

SAVE_PAUSE_MS = 500
COUNTER_FLASH_MS = 1500

SAVE_FAILED_TEXT = "Couldn't save your instructions. Qube will try again when you next edit them."
CHOICE_FAILED_TEXT = "Couldn't change the profile: Qube couldn't save your choice."
OVER_CAP_TEXT = f"Not saved: shorten to {MAX_BODY_CHARS:,} characters"  # UD68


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
        self._sync_instructions_status()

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
        theme = view_resolved_theme(self, is_dark=self._instructions_is_dark)
        hint, warning = theme.style(SETTINGS_HINT), theme.style(SETTINGS_WARNING_LABEL)

        length = len(normalize_body(self.instructions_editor.toPlainText()))
        counter = self.instructions_counter_label
        counter.setText(f"{length:,} / {MAX_BODY_CHARS:,}")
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
        self._sync_instructions_problem_row()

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
