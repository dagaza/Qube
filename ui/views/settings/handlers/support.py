"""Support / contact handlers for SettingsView."""

from __future__ import annotations

from core.support_feedback import QUBE_WEBSITE_URL, open_external_url, qube_website_url
from ui.components.prestige_dialog import PrestigeDialog
from ui.views.settings.registry import SETTINGS_SECTIONS


class SupportHandlersMixin:
    def _on_open_qube_website_clicked(self) -> None:
        if open_external_url(qube_website_url()):
            return
        is_dark = getattr(self.window(), "_is_dark_theme", True)
        PrestigeDialog(
            self.window(),
            "Browser unavailable",
            (
                "Qube could not open your web browser.\n\n"
                f"Visit this URL manually:\n{QUBE_WEBSITE_URL}"
            ),
            is_dark=is_dark,
            show_cancel=False,
        ).exec()

    def _on_ui_language_toggled(self, button, checked: bool) -> None:
        if not checked:
            if not any(cb.isChecked() for cb in self.ui_language_cbs.values()):
                button.blockSignals(True)
                button.setChecked(True)
                button.blockSignals(False)
            return
        from core import app_settings as _lang_settings
        from core.ui_language import normalize_ui_language

        language_id = normalize_ui_language(button.property("ui_language_id"))
        if _lang_settings.get_ui_language() == language_id:
            return
        _lang_settings.set_ui_language(language_id.value)
        self._apply_ui_language_to_settings()
        self.ui_language_changed.emit()
        win = self.window()
        if win is not None and hasattr(win, "_apply_ui_language"):
            win._apply_ui_language()

    def _apply_ui_language_to_settings(self) -> None:
        """Set the few texts that depend on the language again, in their widgets.

        Not by building the sections anew: the tools panel, the lists and the theme
        refresh hold on to the widgets of the first build.
        """
        from core.ui_language import tr

        for _section_id, setter, text in self._language_texts:
            setter(tr(text))
        changed = {section_id for section_id, _setter, _text in self._language_texts}
        for sec_def in SETTINGS_SECTIONS:
            if sec_def.id in changed:
                content = self._sections_waiting.get(sec_def.id) or self._section_content_hosts[sec_def.id]
                self._index_section_for_search(sec_def, content)
