"""Settings handler mixin: ThemesHandlersMixin."""

from __future__ import annotations

import json
import logging
import zipfile
from pathlib import Path

from PyQt6.QtWidgets import QCheckBox, QFileDialog
from PyQt6.QtCore import QTimer

from core.app_settings import (
    get_ui_assistant_message_background,
    get_ui_library_transcript_background,
    get_ui_reading_font,
    set_ui_assistant_message_background,
    set_ui_library_transcript_background,
    set_ui_reading_font,
)
from core.surface_fill.constants import (
    SURFACE_CHAT_TRANSCRIPT,
    SURFACE_LIBRARY_PREVIEW,
)
from core.surface_fill.import_wallpaper import import_wallpaper_image
from core.surface_fill.models import (
    SurfaceProfileSet,
    default_surface_profile,
    default_surface_profile_set,
)
from core.surface_fill.serialization import (
    surface_profile_set_to_json,
    surface_profile_to_dict,
)
from core.theme.catalog import ThemeCatalog, family_display_name
from core.theme.customization_identity import (
    customization_identity_text,
    customization_is_active,
    suggested_custom_theme_name,
)
from core.theme.color_utils import adjust_text_for_contrast
from core.theme.constants import UNRESOLVED_TOKEN_COLOR
from core.theme.follow_system import ThemeAppearancePreference
from core.theme.schemes import DEFAULT_SCHEME_ID_DARK, BUILTIN_SCHEMES
from core.theme.tokens import CORE_TOKEN_KEYS, ResolvedTheme, ThemeMode
from core.theme.validation import ThemeValidationResult, ThemeValidator
from core.theme_pro_features import (
    LICENSE_REQUIRED_MESSAGE,
    sync_share_themes_pro_features,
    user_has_pro_share_themes,
)
from core.reading_fonts import (
    DEFAULT_READING_FONT_ID,
    READING_FONT_BROWSE_SYSTEM,
    READING_FONT_BROWSE_SYSTEM_LABEL,
    READING_FONT_CHOICES,
    make_system_reading_font_id,
    normalize_reading_font_id,
    parse_system_reading_font_family,
    reading_font_display_label,
    reading_font_qt_family,
)
from ui.components.brand_buttons import (
    apply_brand_caution,
    apply_brand_danger,
    apply_brand_primary,
    apply_brand_secondary,
)
from ui.components.prestige_dialog import PrestigeDialog
from ui.components.selector_button import SelectorButton
from ui.components.theme_color_swatch import ThemeColorSwatch
from ui.components.theme_picker_button import ThemePickerButton
from ui.components.wallpaper_picker import WallpaperEditorWidget

logger = logging.getLogger("Qube.UI.Settings.Themes")

_THEME_JSON_FILTER = "Qube color scheme (*.json);;All files (*.*)"
_THEME_PACK_FILTER = "Qube theme pack (*.qube-theme.zip);;All files (*.*)"


def _themes_preview_widget_in_layout(panel, layout) -> bool:
    if panel is None or layout is None:
        return False
    for index in range(layout.count()):
        item = layout.itemAt(index)
        if item is not None and item.widget() is panel:
            return True
    return False


class ThemesHandlersMixin:
    """Draft / preview / apply flow for Settings → Themes."""

    def _settings_theme_manager(self):
        win = self.window()
        if win is not None and hasattr(win, "theme_manager"):
            return win.theme_manager
        return None

    def _themes_catalog(self) -> ThemeCatalog | None:
        manager = self._settings_theme_manager()
        if manager is None:
            return None
        return ThemeCatalog(manager.list_schemes())

    def _ensure_themes_draft_controls_synced(self, *, defer_preview: bool = True) -> None:
        """Populate swatches and related controls from the running app theme."""
        if getattr(self, "_themes_draft_controls_synced", False):
            return
        self._themes_draft_scheme_id = DEFAULT_SCHEME_ID_DARK
        self._themes_draft_overrides = {}
        self._themes_draft_appearance = None
        self._themes_draft_surface_profiles = default_surface_profile_set()
        self._themes_draft_reading_font = get_ui_reading_font()
        self._themes_pending_fallback_scheme_id = None
        self._ensure_themes_manager_subscription()
        self._sync_themes_draft_from_applied(defer_preview=defer_preview)
        self._themes_draft_controls_synced = True

    def _wire_themes_section(self, *, is_dark: bool) -> None:
        self._ensure_themes_draft_controls_synced(defer_preview=True)
        picker = getattr(self, "themes_theme_picker", None)
        if isinstance(picker, ThemePickerButton):
            picker.apply_theme(is_dark)
        toggle = getattr(self, "themes_advanced_toggle", None)
        if toggle is not None:
            toggle.apply_theme(is_dark=is_dark)
        for name in ("themes_chat_wallpaper", "themes_library_wallpaper"):
            editor = getattr(self, name, None)
            apply_theme = getattr(editor, "apply_theme", None)
            if callable(apply_theme):
                apply_theme(is_dark)
        reading_selector = getattr(self, "themes_reading_font_selector", None)
        if isinstance(reading_selector, SelectorButton):
            reading_selector.apply_theme(is_dark)
        self._build_themes_reading_font_menu()
        self._apply_themes_action_button_styles(is_dark)
        self._sync_share_themes_pro_features()
        self._ensure_themes_manager_subscription()

    def _ensure_themes_preview_initialized(self, *, is_dark: bool | None = None) -> None:
        panel = getattr(self, "themes_preview_panel", None)
        layout = getattr(self, "themes_preview_layout", None)
        if getattr(self, "_themes_preview_initialized", False):
            if _themes_preview_widget_in_layout(panel, layout):
                return
            if panel is not None:
                panel.deleteLater()
            self.themes_preview_panel = None
            self._themes_preview_initialized = False

        from ui.components.theme_preview_panel import ThemePreviewPanel
        from ui.views.settings.knowledge_access_badge import coalesce_settings_is_dark

        if is_dark is None:
            is_dark = coalesce_settings_is_dark(self)

        panel = getattr(self, "themes_preview_panel", None)
        layout = getattr(self, "themes_preview_layout", None)
        placeholder = getattr(self, "themes_preview_placeholder", None)
        if panel is None and layout is not None:
            if placeholder is not None:
                layout.removeWidget(placeholder)
                placeholder.deleteLater()
                self.themes_preview_placeholder = None
            panel = ThemePreviewPanel(parent=self)
            self.themes_preview_panel = panel
            layout.addWidget(panel)
        if panel is None:
            return

        self._themes_preview_initialized = True
        self._wire_themes_section(is_dark=is_dark)
        self._refresh_themes_conversations_preview()

    def _ensure_themes_components_preview_initialized(self, *, is_dark: bool | None = None) -> None:
        panel = getattr(self, "themes_components_preview_panel", None)
        layout = getattr(self, "themes_components_preview_layout", None)
        if getattr(self, "_themes_components_preview_initialized", False):
            if _themes_preview_widget_in_layout(panel, layout):
                return
            if panel is not None:
                panel.deleteLater()
            self.themes_components_preview_panel = None
            self._themes_components_preview_initialized = False

        from ui.components.theme_preview_panel import ThemeComponentsPreviewPanel
        from ui.views.settings.knowledge_access_badge import coalesce_settings_is_dark

        if is_dark is None:
            is_dark = coalesce_settings_is_dark(self)

        panel = getattr(self, "themes_components_preview_panel", None)
        layout = getattr(self, "themes_components_preview_layout", None)
        placeholder = getattr(self, "themes_components_preview_placeholder", None)
        if panel is None and layout is not None:
            if placeholder is not None:
                layout.removeWidget(placeholder)
                placeholder.deleteLater()
                self.themes_components_preview_placeholder = None
            panel = ThemeComponentsPreviewPanel(parent=self)
            self.themes_components_preview_panel = panel
            layout.addWidget(panel)
        if panel is None:
            return

        self._themes_components_preview_initialized = True
        if not getattr(self, "_themes_preview_initialized", False):
            self._wire_themes_section(is_dark=is_dark)
        else:
            self._refresh_themes_components_preview()

    def _ensure_themes_library_preview_initialized(self, *, is_dark: bool | None = None) -> None:
        panel = getattr(self, "themes_library_preview_panel", None)
        layout = getattr(self, "themes_library_preview_layout", None)
        if getattr(self, "_themes_library_preview_initialized", False):
            if _themes_preview_widget_in_layout(panel, layout):
                return
            if panel is not None:
                panel.deleteLater()
            self.themes_library_preview_panel = None
            self._themes_library_preview_initialized = False

        from ui.components.theme_preview_panel import ThemeLibraryPreviewPanel
        from ui.views.settings.knowledge_access_badge import coalesce_settings_is_dark

        if is_dark is None:
            is_dark = coalesce_settings_is_dark(self)

        panel = getattr(self, "themes_library_preview_panel", None)
        layout = getattr(self, "themes_library_preview_layout", None)
        placeholder = getattr(self, "themes_library_preview_placeholder", None)
        if panel is None and layout is not None:
            if placeholder is not None:
                layout.removeWidget(placeholder)
                placeholder.deleteLater()
                self.themes_library_preview_placeholder = None
            panel = ThemeLibraryPreviewPanel(parent=self)
            self.themes_library_preview_panel = panel
            layout.addWidget(panel)
        if panel is None:
            return

        self._themes_library_preview_initialized = True
        if not getattr(self, "_themes_preview_initialized", False):
            self._wire_themes_section(is_dark=is_dark)
        else:
            self._refresh_themes_library_preview()

    def _ensure_themes_previews_initialized(self, *, is_dark: bool | None = None) -> None:
        self._ensure_themes_preview_initialized(is_dark=is_dark)
        self._ensure_themes_components_preview_initialized(is_dark=is_dark)
        self._ensure_themes_library_preview_initialized(is_dark=is_dark)

    def _schedule_themes_preview_refresh(self) -> None:
        # Preview panels mount lazily on first Themes section enter; defer until then.
        if not getattr(self, "_themes_preview_initialized", False):
            return
        QTimer.singleShot(0, self._refresh_themes_draft_previews)

    def _schedule_themes_library_preview_refresh(self) -> None:
        QTimer.singleShot(0, self._refresh_themes_library_preview)

    def _schedule_themes_components_preview_refresh(self) -> None:
        QTimer.singleShot(0, self._refresh_themes_components_preview)

    def _ensure_themes_manager_subscription(self) -> None:
        if getattr(self, "_themes_manager_subscribed", False):
            return
        manager = self._settings_theme_manager()
        if manager is None:
            return
        manager.subscribe(self._on_global_theme_applied_from_nav)
        self._themes_manager_subscribed = True

    def _release_themes_manager_subscription(self) -> None:
        if not getattr(self, "_themes_manager_subscribed", False):
            return
        manager = self._settings_theme_manager()
        if manager is not None:
            manager.unsubscribe(self._on_global_theme_applied_from_nav)
        self._themes_manager_subscribed = False

    def _themes_applied_scheme_id(self) -> str:
        manager = self._settings_theme_manager()
        if manager is None:
            return DEFAULT_SCHEME_ID_DARK
        return manager.scheme_id

    def _applied_core_overrides(self) -> dict[str, str]:
        manager = self._settings_theme_manager()
        if manager is None:
            return {}
        base = manager.preview_resolve(scheme_id=manager.scheme_id)
        current = manager.current.core_tokens().as_dict()
        base_values = base.core_tokens().as_dict()
        return {
            key: current[key]
            for key in CORE_TOKEN_KEYS
            if current.get(key) != base_values.get(key)
        }

    def _themes_applied_appearance(self) -> ThemeAppearancePreference | None:
        manager = self._settings_theme_manager()
        if manager is None:
            return None
        return manager.appearance_preference

    def _themes_effective_appearance_for_ui(self) -> ThemeAppearancePreference:
        applied = self._themes_applied_appearance()
        if applied is not None:
            return applied
        manager = self._settings_theme_manager()
        if manager is not None and not manager.is_dark:
            return ThemeAppearancePreference.LIGHT
        return ThemeAppearancePreference.DARK

    def _themes_draft_appearance_value(self) -> ThemeAppearancePreference:
        draft = getattr(self, "_themes_draft_appearance", None)
        if isinstance(draft, ThemeAppearancePreference):
            return draft
        return self._themes_effective_appearance_for_ui()

    def _applied_surface_profiles(self) -> SurfaceProfileSet:
        manager = self._settings_theme_manager()
        if manager is None:
            return default_surface_profile_set()
        return self._normalized_surface_profiles(manager.surface_profiles_active)

    def _normalized_surface_profiles(self, profile_set: SurfaceProfileSet) -> SurfaceProfileSet:
        merged = dict(default_surface_profile_set().profiles)
        merged.update(profile_set.profiles)
        return SurfaceProfileSet(profiles=merged)

    def _themes_surface_profiles_dirty(self) -> bool:
        draft = getattr(self, "_themes_draft_surface_profiles", default_surface_profile_set())
        applied = self._applied_surface_profiles()
        return surface_profile_set_to_json(draft) != surface_profile_set_to_json(applied)

    def _surface_profile_dirty(self, surface_id: str) -> bool:
        draft = self._draft_surface_profiles().for_surface(surface_id)
        applied = self._applied_surface_profiles().for_surface(surface_id)
        return surface_profile_to_dict(draft) != surface_profile_to_dict(applied)

    def _themes_colors_draft_at_preset_defaults(self) -> bool:
        return not bool(getattr(self, "_themes_draft_overrides", {}))

    def _draft_surface_profile_at_default(self, surface_id: str) -> bool:
        draft = self._draft_surface_profiles().for_surface(surface_id)
        return surface_profile_to_dict(draft) == surface_profile_to_dict(
            default_surface_profile()
        )

    def _reset_colors_draft_to_preset_defaults(self) -> None:
        self._themes_draft_overrides = {}
        self._update_themes_controls_from_draft()
        self._refresh_themes_preview()
        self._update_themes_action_buttons()

    def _themes_colors_draft_is_dirty(self) -> bool:
        draft_overrides = dict(getattr(self, "_themes_draft_overrides", {}))
        return draft_overrides != self._applied_core_overrides()

    def _themes_scheme_draft_is_dirty(self) -> bool:
        applied_scheme = self._themes_applied_scheme_id()
        draft_scheme = getattr(self, "_themes_draft_scheme_id", applied_scheme)
        if draft_scheme != applied_scheme:
            return True
        applied_appearance = self._themes_applied_appearance()
        draft_appearance = getattr(self, "_themes_draft_appearance", None)
        if draft_appearance is not None and draft_appearance != applied_appearance:
            return True
        return False

    def _themes_theme_draft_is_dirty(self) -> bool:
        return self._themes_scheme_draft_is_dirty() or self._themes_colors_draft_is_dirty()

    def _themes_chat_card_is_dirty(self) -> bool:
        return self._themes_scheme_draft_is_dirty() or self._surface_profile_dirty(
            SURFACE_CHAT_TRANSCRIPT
        )

    def _themes_library_card_is_dirty(self) -> bool:
        return self._surface_profile_dirty(SURFACE_LIBRARY_PREVIEW)

    def _draft_reading_font_id(self) -> str:
        return normalize_reading_font_id(
            getattr(self, "_themes_draft_reading_font", DEFAULT_READING_FONT_ID)
        )

    def _themes_reading_font_draft_is_dirty(self) -> bool:
        return self._draft_reading_font_id() != get_ui_reading_font()

    def _draft_reading_font_qt_family(self) -> str:
        return reading_font_qt_family(self._draft_reading_font_id())

    def _build_themes_reading_font_menu(self) -> None:
        selector = getattr(self, "themes_reading_font_selector", None)
        if not isinstance(selector, SelectorButton):
            return
        items = [(choice.label, choice.font_id) for choice in READING_FONT_CHOICES]
        items.append((READING_FONT_BROWSE_SYSTEM_LABEL, READING_FONT_BROWSE_SYSTEM))
        self._build_prestige_menu(
            selector,
            items,
            self._on_themes_reading_font_selected,
        )
        self._sync_themes_reading_font_controls()

    def _open_system_reading_font_picker(self) -> None:
        from ui.components.reading_font_picker_dialog import ReadingFontPickerDialog

        draft_id = self._draft_reading_font_id()
        initial_family = parse_system_reading_font_family(draft_id)
        is_dark = getattr(self.window(), "_is_dark_theme", True)
        dialog = ReadingFontPickerDialog(
            self.window(),
            initial_family=initial_family,
            is_dark=is_dark,
        )
        if dialog.exec() != dialog.DialogCode.Accepted:
            self._sync_themes_reading_font_controls()
            return
        family = dialog.selected_family()
        font_id = make_system_reading_font_id(family)
        if font_id is None:
            return
        self._themes_draft_reading_font = font_id
        self._sync_themes_reading_font_controls()
        self._refresh_themes_draft_previews()
        self._update_themes_action_buttons()

    def _style_themes_reading_font_sample(self) -> None:
        sample = getattr(self, "themes_reading_font_sample", None)
        if sample is None:
            return
        from ui.views.settings.settings_theme import resolve_settings_theme

        is_dark = getattr(self.window(), "_is_dark_theme", True)
        theme = resolve_settings_theme(self, is_dark=is_dark)
        family = self._draft_reading_font_qt_family()
        escaped = str(family).replace("\\", "\\\\").replace('"', '\\"')
        sample.setStyleSheet(
            f"color: {theme.text_muted}; "
            f"font-size: 12px; font-weight: normal; "
            f'font-family: "{escaped}"; '
            f"background: transparent; border: none;"
        )
        font = sample.font()
        font.setFamily(family)
        font.setPointSizeF(12.0)
        sample.setFont(font)

    def _sync_themes_reading_font_controls(self) -> None:
        selector = getattr(self, "themes_reading_font_selector", None)
        if not isinstance(selector, SelectorButton):
            return
        font_id = self._draft_reading_font_id()
        selector.setText(reading_font_display_label(font_id))
        self._style_themes_reading_font_sample()
        from ui.views.settings.widgets import fit_settings_selector_width

        label_pool = [choice.label for choice in READING_FONT_CHOICES]
        label_pool.append(READING_FONT_BROWSE_SYSTEM_LABEL)
        label_pool.append(reading_font_display_label(font_id))
        fit_settings_selector_width(selector, *label_pool)

    def _sync_reading_font_draft_from_applied(self) -> None:
        self._themes_draft_reading_font = get_ui_reading_font()
        self._sync_themes_reading_font_controls()

    def _notify_reading_font_applied(self) -> None:
        win = self.window()
        conversations = getattr(win, "conversations_view", None)
        if conversations is not None and hasattr(conversations, "refresh_reading_font"):
            conversations.refresh_reading_font()
        peek = getattr(win, "peek_library_view", None)
        library = peek() if callable(peek) else getattr(win, "_library_view", None)
        if library is not None and hasattr(library, "refresh_reading_font"):
            library.refresh_reading_font()

    def _on_themes_reading_font_selected(self, font_id: str) -> None:
        if font_id == READING_FONT_BROWSE_SYSTEM:
            self._open_system_reading_font_picker()
            return
        self._themes_draft_reading_font = normalize_reading_font_id(font_id)
        self._sync_themes_reading_font_controls()
        self._refresh_themes_draft_previews()
        self._update_themes_action_buttons()

    def _on_themes_reading_font_reset_clicked(self) -> None:
        if self._draft_reading_font_id() == DEFAULT_READING_FONT_ID:
            return
        self._themes_draft_reading_font = DEFAULT_READING_FONT_ID
        self._sync_themes_reading_font_controls()
        self._refresh_themes_draft_previews()
        self._update_themes_action_buttons()

    def _on_themes_reading_font_revert_clicked(self) -> None:
        if not self._themes_reading_font_draft_is_dirty():
            return
        self._sync_reading_font_draft_from_applied()
        self._refresh_themes_draft_previews()
        self._update_themes_action_buttons()

    def _on_themes_reading_font_cancel_clicked(self) -> None:
        self._on_themes_reading_font_revert_clicked()

    def _on_themes_reading_font_apply_clicked(self) -> None:
        if not self._themes_reading_font_draft_is_dirty():
            return
        set_ui_reading_font(self._draft_reading_font_id())
        self._sync_reading_font_draft_from_applied()
        self._notify_reading_font_applied()
        self._refresh_themes_draft_previews()
        self._update_themes_action_buttons()
        logger.info("Applied reading font draft from Settings → Themes")

    def _apply_active_surface_profile(self, surface_id: str, *, persist: bool = True) -> None:
        manager = self._settings_theme_manager()
        if manager is None:
            return
        profile = self._draft_surface_profiles().for_surface(surface_id)
        active = manager.surface_profiles_active.with_surface(surface_id, profile)
        manager._surface_profiles_active = active
        manager._surface_profiles_draft = None
        manager._surface_storage.save_active(active, persist=persist)
        manager._surface_storage.save_draft(None, persist=persist)
        manager._notify_surface_refresh()

    def _sync_surface_draft_from_applied(self, surface_id: str) -> None:
        draft = self._draft_surface_profiles()
        applied = self._applied_surface_profiles()
        self._themes_draft_surface_profiles = draft.with_surface(
            surface_id,
            applied.for_surface(surface_id),
        )

    def _sync_chat_card_draft_from_applied(self, *, defer_preview: bool = False) -> None:
        library_profile = self._draft_surface_profiles().for_surface(
            SURFACE_LIBRARY_PREVIEW
        )
        color_overrides = dict(getattr(self, "_themes_draft_overrides", {}))
        self._themes_draft_scheme_id = self._themes_applied_scheme_id()
        self._themes_draft_overrides = color_overrides
        self._themes_draft_appearance = self._themes_applied_appearance()
        self._sync_surface_draft_from_applied(SURFACE_CHAT_TRANSCRIPT)
        self._themes_draft_surface_profiles = (
            self._draft_surface_profiles().with_surface(
                SURFACE_LIBRARY_PREVIEW, library_profile
            )
        )
        self._themes_pending_fallback_scheme_id = None
        self._update_themes_controls_from_draft()
        if defer_preview:
            self._schedule_themes_preview_refresh()
        else:
            self._refresh_themes_draft_previews()
        self._update_themes_action_buttons()

    def _sync_colors_draft_from_applied(self, *, defer_preview: bool = False) -> None:
        self._themes_draft_overrides = self._applied_core_overrides()
        self._update_themes_controls_from_draft()
        if defer_preview:
            self._schedule_themes_preview_refresh()
        else:
            self._refresh_themes_draft_previews()
        self._update_themes_action_buttons()

    def _sync_library_wallpaper_draft_from_applied(self) -> None:
        self._sync_surface_draft_from_applied(SURFACE_LIBRARY_PREVIEW)
        self._update_themes_wallpaper_controls()
        self._refresh_themes_library_preview()
        self._update_themes_action_buttons()

    def _draft_surface_profiles(self) -> SurfaceProfileSet:
        return getattr(self, "_themes_draft_surface_profiles", default_surface_profile_set())

    def _set_draft_surface_profile(self, surface_id: str, profile) -> None:
        from core.surface_fill.models import SurfaceProfile

        if not isinstance(profile, SurfaceProfile):
            return
        draft = self._draft_surface_profiles().with_surface(surface_id, profile)
        self._themes_draft_surface_profiles = draft
        if surface_id == SURFACE_LIBRARY_PREVIEW:
            self._refresh_themes_library_preview()
        elif surface_id == SURFACE_CHAT_TRANSCRIPT:
            self._refresh_themes_conversations_preview()
        else:
            self._refresh_themes_draft_previews()
        self._update_themes_action_buttons()

    def _resolved_draft_chat_profile(self):
        manager = self._settings_theme_manager()
        if manager is None:
            return None, None
        draft = self._draft_surface_profiles()
        profile = draft.for_surface(SURFACE_CHAT_TRANSCRIPT)
        resolved = manager._surface_resolver.effective_profile(
            draft,
            SURFACE_CHAT_TRANSCRIPT,
            schemes=manager.list_schemes(),
            scheme_id=self._draft_scheme_id(),
            mode=manager.preview_resolve(
                scheme_id=self._draft_scheme_id(),
                overrides=self._effective_draft_overrides(),
            ).mode,
        )
        return profile, resolved.wallpaper

    def _resolved_draft_library_profile(self):
        manager = self._settings_theme_manager()
        if manager is None:
            return None, None
        draft = self._draft_surface_profiles()
        profile = draft.for_surface(SURFACE_LIBRARY_PREVIEW)
        resolved = manager._surface_resolver.effective_profile(
            draft,
            SURFACE_LIBRARY_PREVIEW,
            schemes=manager.list_schemes(),
            scheme_id=self._draft_scheme_id(),
            mode=manager.preview_resolve(
                scheme_id=self._draft_scheme_id(),
                overrides=self._effective_draft_overrides(),
            ).mode,
        )
        return profile, resolved.wallpaper

    def _update_themes_wallpaper_controls(self) -> None:
        draft = self._draft_surface_profiles()
        manager = self._settings_theme_manager()
        draft_theme = None
        is_dark = getattr(self.window(), "_is_dark_theme", True)
        if manager is not None:
            draft_theme = manager.preview_resolve(
                scheme_id=self._draft_scheme_id(),
                overrides=self._effective_draft_overrides(),
            )
            is_dark = draft_theme.is_dark
        for surface_id, attr in (
            (SURFACE_CHAT_TRANSCRIPT, "themes_chat_wallpaper"),
            (SURFACE_LIBRARY_PREVIEW, "themes_library_wallpaper"),
        ):
            editor = getattr(self, attr, None)
            if isinstance(editor, WallpaperEditorWidget):
                editor.blockSignals(True)
                editor.apply_theme(is_dark, theme=draft_theme)
                editor.set_profile(draft.for_surface(surface_id), block_signals=True)
                editor.blockSignals(False)

    def _on_themes_chat_wallpaper_changed(self) -> None:
        editor = getattr(self, "themes_chat_wallpaper", None)
        if isinstance(editor, WallpaperEditorWidget):
            self._set_draft_surface_profile(SURFACE_CHAT_TRANSCRIPT, editor.profile())

    def _on_themes_library_wallpaper_changed(self) -> None:
        editor = getattr(self, "themes_library_wallpaper", None)
        if isinstance(editor, WallpaperEditorWidget):
            self._set_draft_surface_profile(SURFACE_LIBRARY_PREVIEW, editor.profile())

    def _on_wallpaper_import_requested(self, editor: WallpaperEditorWidget) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self.window(),
            "Import wallpaper",
            str(Path.home()),
            "Images (*.png *.jpg *.jpeg *.webp);;All files (*.*)",
        )
        if not path:
            return
        try:
            result = import_wallpaper_image(Path(path))
        except OSError as exc:
            PrestigeDialog(
                self.window(),
                "Import failed",
                str(exc),
                self._themes_dialog_is_dark(),
                show_cancel=False,
            ).exec()
            return
        editor.apply_imported_image(result.filename)
        if result.downscaled and result.stored_dimensions is not None:
            width, height = result.stored_dimensions
            PrestigeDialog(
                self.window(),
                "Image optimized",
                f"The image was resized to {width}×{height} px for smoother performance.",
                self._themes_dialog_is_dark(),
                show_cancel=False,
            ).exec()

    def _themes_draft_is_dirty(self) -> bool:
        return (
            self._themes_chat_card_is_dirty()
            or self._themes_library_card_is_dirty()
            or self._themes_colors_draft_is_dirty()
            or self._themes_reading_font_draft_is_dirty()
        )

    def _effective_draft_overrides(self) -> dict[str, str] | None:
        overrides = dict(getattr(self, "_themes_draft_overrides", {}))
        if not overrides:
            return None
        if getattr(self, "themes_auto_adjust_cb", None) is not None:
            if self.themes_auto_adjust_cb.isChecked():
                background = overrides.get("background")
                text = overrides.get("text_primary")
                manager = self._settings_theme_manager()
                if manager is not None and background and text:
                    overrides["text_primary"] = adjust_text_for_contrast(text, background)
        return overrides

    def _sync_themes_draft_from_applied(self, *, defer_preview: bool = False) -> None:
        self._sync_chat_card_draft_from_applied(defer_preview=defer_preview)
        self._sync_surface_draft_from_applied(SURFACE_LIBRARY_PREVIEW)
        self._sync_reading_font_draft_from_applied()
        self._update_themes_wallpaper_controls()
        self._update_themes_action_buttons()

    def _draft_scheme_id(self) -> str:
        return getattr(self, "_themes_draft_scheme_id", DEFAULT_SCHEME_ID_DARK)

    def _base_core_values(self) -> dict[str, str]:
        manager = self._settings_theme_manager()
        if manager is None:
            return {}
        return manager.preview_resolve(scheme_id=self._draft_scheme_id()).core_tokens().as_dict()

    def _effective_token_color(self, token_key: str) -> str:
        overrides = getattr(self, "_themes_draft_overrides", {})
        if token_key in overrides:
            return overrides[token_key]
        base = self._base_core_values()
        return base.get(token_key, UNRESOLVED_TOKEN_COLOR)

    def _themes_has_customization(self) -> bool:
        return customization_is_active(getattr(self, "_themes_draft_overrides", {}))

    def _update_themes_identity_label(self) -> None:
        label = getattr(self, "themes_identity_label", None)
        catalog = self._themes_catalog()
        if label is None or catalog is None:
            return
        text = customization_identity_text(
            scheme_id=self._draft_scheme_id(),
            overrides=getattr(self, "_themes_draft_overrides", {}),
            catalog=catalog,
        )
        label.setText(text)

    def _themes_save_as_default_name(self) -> str:
        catalog = self._themes_catalog()
        if catalog is None:
            return "My theme"
        return suggested_custom_theme_name(self._draft_scheme_id(), catalog)

    def _themes_display_name(self, scheme_id: str) -> str:
        catalog = self._themes_catalog()
        if catalog is not None:
            try:
                return catalog.display_name(scheme_id)
            except KeyError:
                pass
        definition = BUILTIN_SCHEMES.get(scheme_id)
        return definition.name if definition is not None else scheme_id

    def _clear_variant_row(self) -> None:
        group = getattr(self, "themes_variant_group", None)
        layout = getattr(self, "themes_variant_layout", None)
        if group is not None:
            for button in list(group.buttons()):
                group.removeButton(button)
                button.deleteLater()
        if layout is not None:
            while layout.count():
                item = layout.takeAt(0)
                widget = item.widget()
                if widget is not None:
                    widget.deleteLater()
        self.themes_variant_cbs = {}

    def _variant_choice_label(self, catalog: ThemeCatalog, scheme_id: str) -> str:
        definition = catalog.get_definition(scheme_id)
        polarity = "Dark" if definition.base_mode == "dark" else "Light"
        variant = catalog.variant_label(scheme_id)
        if variant:
            return f"{polarity} ({variant})"
        return polarity

    def _rebuild_variant_row(self, catalog: ThemeCatalog, scheme_id: str) -> None:
        self._clear_variant_row()
        unavailable_row = getattr(self, "themes_unavailable_row", None)
        variant_row = getattr(self, "themes_variant_row", None)
        if unavailable_row is not None:
            unavailable_row.setVisible(False)

        family = catalog.family_of(scheme_id)
        members = catalog.members_of_family(family)
        polarities = {catalog.get_definition(member).base_mode for member in members}

        if len(polarities) > 1:
            if variant_row is not None:
                variant_row.setVisible(True)
            for member_id in members:
                label = self._variant_choice_label(catalog, member_id)
                cb = QCheckBox(label)
                cb.setProperty("scheme_id", member_id)
                cb.toggled.connect(
                    lambda checked, sid=member_id: self._on_themes_variant_toggled(sid, checked)
                )
                self.themes_variant_group.addButton(cb)
                self.themes_variant_cbs[member_id] = cb
                self.themes_variant_layout.addWidget(cb)
                cb.blockSignals(True)
                cb.setChecked(member_id == scheme_id)
                cb.blockSignals(False)
            self.themes_variant_layout.addStretch()
            return

        if variant_row is not None:
            variant_row.setVisible(len(members) <= 1)

        current = catalog.get_definition(scheme_id)
        current_polarity = "Dark" if current.base_mode == "dark" else "Light"
        missing_mode = ThemeMode.LIGHT if current.base_mode == "dark" else ThemeMode.DARK
        missing_polarity = "light" if missing_mode is ThemeMode.LIGHT else "dark"

        if variant_row is not None and len(members) == 1:
            variant_row.setVisible(True)
            cb = QCheckBox(f"{current_polarity} (current)")
            cb.setEnabled(False)
            cb.setChecked(True)
            self.themes_variant_layout.addWidget(cb)
            self.themes_variant_layout.addStretch()

        fallback_id = catalog.fallback_for_family(family, missing_mode)
        fallback_name = catalog.display_name(fallback_id)
        self._themes_pending_fallback_scheme_id = fallback_id

        if unavailable_row is not None:
            unavailable_row.setVisible(True)
            label = getattr(self, "themes_unavailable_label", None)
            btn = getattr(self, "themes_unavailable_btn", None)
            if label is not None:
                family_name = family_display_name(family)
                label.setText(f"{family_name} has no {missing_polarity} variant.")
            if btn is not None:
                btn.setText(f"Use {fallback_name} instead")

    def _update_themes_appearance_row(self) -> None:
        appearance = self._themes_draft_appearance_value()
        radios = getattr(self, "themes_appearance_cbs", {})
        for pref_id, cb in radios.items():
            if not isinstance(cb, QCheckBox):
                continue
            cb.blockSignals(True)
            cb.setChecked(pref_id == appearance.value)
            cb.blockSignals(False)

    def _apply_themes_action_button_styles(self, is_dark: bool) -> None:
        from ui.views.settings.settings_theme import resolve_settings_theme

        theme = resolve_settings_theme(self, is_dark=is_dark)
        for prefix in (
            "themes_reset",
            "themes_colors_reset",
            "themes_library_reset",
            "themes_reading_font_reset",
        ):
            btn = getattr(self, f"{prefix}_btn", None)
            if btn is not None:
                apply_brand_danger(
                    btn, icon_name="fa5s.undo", theme=theme, is_dark=is_dark
                )
        revert_btn = getattr(self, "themes_revert_btn", None)
        if revert_btn is not None:
            apply_brand_caution(
                revert_btn, icon_name="fa5s.undo", theme=theme, is_dark=is_dark
            )
        cancel_btn = getattr(self, "themes_cancel_btn", None)
        if cancel_btn is not None:
            apply_brand_secondary(cancel_btn, theme=theme, is_dark=is_dark)
        apply_btn = getattr(self, "themes_apply_btn", None)
        if apply_btn is not None:
            apply_brand_primary(apply_btn, theme=theme, is_dark=is_dark)
        for prefix, caution in (
            ("themes_colors_revert", True),
            ("themes_colors_cancel", False),
            ("themes_colors_apply", False),
            ("themes_library_revert", True),
            ("themes_library_cancel", False),
            ("themes_library_apply", False),
            ("themes_reading_font_revert", True),
            ("themes_reading_font_cancel", False),
            ("themes_reading_font_apply", False),
        ):
            if prefix.endswith("_revert"):
                btn = getattr(self, f"{prefix}_btn", None)
                if btn is not None:
                    apply_brand_caution(
                        btn, icon_name="fa5s.undo", theme=theme, is_dark=is_dark
                    )
            elif prefix.endswith("_cancel"):
                btn = getattr(self, f"{prefix}_btn", None)
                if btn is not None:
                    apply_brand_secondary(btn, theme=theme, is_dark=is_dark)
            else:
                btn = getattr(self, f"{prefix}_btn", None)
                if btn is not None:
                    apply_brand_primary(btn, theme=theme, is_dark=is_dark)

    def _apply_themes_choice_checkbox_styles(self) -> None:
        """Re-apply Prestige checkbox styling after dynamic theme variant rebuild."""
        apply_style = getattr(self, "_apply_settings_checkbox_style", None)
        if apply_style is None:
            return
        for cb in getattr(self, "themes_appearance_cbs", {}).values():
            apply_style(cb)
        for cb in getattr(self, "themes_variant_cbs", {}).values():
            apply_style(cb)
        apply_style(getattr(self, "themes_assistant_message_background_cb", None))
        apply_style(getattr(self, "themes_library_transcript_background_cb", None))
        for editor in (
            getattr(self, "themes_chat_wallpaper", None),
            getattr(self, "themes_library_wallpaper", None),
        ):
            if editor is None:
                continue
            for cb in getattr(editor, "_mode_cbs", {}).values():
                apply_style(cb)
            for cb in getattr(editor, "_overlay_cbs", {}).values():
                apply_style(cb)
        layout = getattr(self, "themes_variant_layout", None)
        if layout is not None:
            for idx in range(layout.count()):
                item = layout.itemAt(idx)
                if item is None:
                    continue
                widget = item.widget()
                if isinstance(widget, QCheckBox):
                    apply_style(widget)

    def _update_themes_controls_from_draft(self) -> None:
        scheme_id = self._draft_scheme_id()
        catalog = self._themes_catalog()

        self._update_themes_appearance_row()

        picker = getattr(self, "themes_theme_picker", None)
        if isinstance(picker, ThemePickerButton) and catalog is not None:
            model = catalog.themes_for_picker()
            picker.set_picker_model(
                entries=model.entries,
                current_scheme_id=scheme_id,
                display_name=self._themes_display_name(scheme_id),
            )
            is_dark = getattr(self.window(), "_is_dark_theme", True)
            picker.apply_theme(is_dark)
            from ui.views.settings.widgets import fit_settings_selector_width

            fit_settings_selector_width(
                picker,
                *(entry.display_name for entry in model.entries),
            )

        if catalog is not None:
            self._rebuild_variant_row(catalog, scheme_id)

        self._update_themes_identity_label()

        draft_theme = self._draft_resolved_theme()
        for token_key, swatch in getattr(self, "themes_color_swatches", {}).items():
            if isinstance(swatch, ThemeColorSwatch):
                swatch.blockSignals(True)
                if draft_theme is not None:
                    swatch.apply_theme(draft_theme)
                swatch.set_color(self._effective_token_color(token_key))
                swatch.blockSignals(False)

        self._update_themes_wallpaper_controls()
        self._apply_themes_choice_checkbox_styles()
        assistant_bg_cb = getattr(self, "themes_assistant_message_background_cb", None)
        if isinstance(assistant_bg_cb, QCheckBox):
            assistant_bg_cb.blockSignals(True)
            assistant_bg_cb.setChecked(get_ui_assistant_message_background())
            assistant_bg_cb.blockSignals(False)
        library_bg_cb = getattr(self, "themes_library_transcript_background_cb", None)
        if isinstance(library_bg_cb, QCheckBox):
            library_bg_cb.blockSignals(True)
            library_bg_cb.setChecked(get_ui_library_transcript_background())
            library_bg_cb.blockSignals(False)
        self._sync_themes_reading_font_controls()

    def _on_themes_assistant_message_background_toggled(self, checked: bool) -> None:
        set_ui_assistant_message_background(bool(checked))
        win = self.window()
        conversations = getattr(win, "conversations_view", None)
        if conversations is not None and hasattr(
            conversations, "refresh_assistant_message_background"
        ):
            conversations.refresh_assistant_message_background()
        self._refresh_themes_conversations_preview()

    def _draft_resolved_theme(self) -> ResolvedTheme | None:
        manager = self._settings_theme_manager()
        if manager is None:
            return None
        return manager.preview_resolve(
            scheme_id=self._draft_scheme_id(),
            overrides=self._effective_draft_overrides(),
        )

    def _refresh_themes_conversations_preview(self) -> None:
        panel = getattr(self, "themes_preview_panel", None)
        resolved = self._draft_resolved_theme()
        if panel is None or resolved is None:
            return
        chat_profile, chat_wallpaper = self._resolved_draft_chat_profile()
        panel.apply_theme(
            resolved,
            chat_profile=chat_profile,
            chat_resolved_wallpaper=chat_wallpaper,
            reading_font_family=self._draft_reading_font_qt_family(),
        )

    def _refresh_themes_components_preview(self) -> None:
        panel = getattr(self, "themes_components_preview_panel", None)
        resolved = self._draft_resolved_theme()
        if panel is None or resolved is None:
            return
        panel.apply_theme(resolved)

    def _refresh_themes_draft_previews(self) -> None:
        self._ensure_themes_previews_initialized()
        self._refresh_themes_conversations_preview()
        self._refresh_themes_components_preview()
        self._refresh_themes_library_preview()
        self._update_theme_contrast_status()

    def _refresh_themes_preview(self) -> None:
        """Refresh all draft theme previews (colors, chat shell, library shell)."""
        self._refresh_themes_draft_previews()

    def _refresh_themes_library_preview(self) -> None:
        panel = getattr(self, "themes_library_preview_panel", None)
        resolved = self._draft_resolved_theme()
        if panel is None or resolved is None:
            return
        library_profile, library_wallpaper = self._resolved_draft_library_profile()
        panel.apply_theme(
            resolved,
            library_profile=library_profile,
            library_resolved_wallpaper=library_wallpaper,
            reading_font_family=self._draft_reading_font_qt_family(),
        )

    def _on_themes_library_transcript_background_toggled(self, checked: bool) -> None:
        set_ui_library_transcript_background(bool(checked))
        win = self.window()
        peek = getattr(win, "peek_library_view", None)
        library = peek() if callable(peek) else getattr(win, "_library_view", None)
        if library is not None and hasattr(
            library, "refresh_library_transcript_background"
        ):
            library.refresh_library_transcript_background()
        self._refresh_themes_library_preview()

    def _draft_validation(self) -> ThemeValidationResult | None:
        manager = self._settings_theme_manager()
        if manager is None:
            return None
        resolved = manager.preview_resolve(
            scheme_id=self._draft_scheme_id(),
            overrides=self._effective_draft_overrides(),
        )
        return ThemeValidator().validate(resolved)

    def _update_theme_contrast_status(self) -> None:
        label = getattr(self, "themes_contrast_status", None)
        if label is None:
            return
        result = self._draft_validation()
        if result is None:
            label.setText("")
            return
        if not result.checks:
            label.setText("")
            return
        body = next((check for check in result.checks if "canvas" in check.label.lower()), result.checks[0])
        ratio_text = f"{body.ratio:.1f}:1"
        if result.errors:
            label.setText(
                f"Contrast too low ({ratio_text}) — adjust colors or enable auto-adjust text."
            )
        elif result.warnings:
            label.setText(f"Contrast warning ({ratio_text}) — readability may suffer.")
        else:
            label.setText(f"Contrast OK ({ratio_text})")

    def _update_themes_action_buttons(self) -> None:
        chat_dirty = self._themes_chat_card_is_dirty()
        colors_dirty = self._themes_colors_draft_is_dirty()
        validation = self._draft_validation()
        can_save = validation.can_save if validation is not None else True
        is_dark = getattr(self.window(), "_is_dark_theme", True)
        self._apply_themes_action_button_styles(is_dark)

        chat_wallpaper_default = self._draft_surface_profile_at_default(
            SURFACE_CHAT_TRANSCRIPT
        )
        library_wallpaper_default = self._draft_surface_profile_at_default(
            SURFACE_LIBRARY_PREVIEW
        )
        colors_at_preset = self._themes_colors_draft_at_preset_defaults()

        reset_btn = getattr(self, "themes_reset_btn", None)
        if reset_btn is not None:
            reset_btn.setEnabled(not chat_wallpaper_default)
        revert_btn = getattr(self, "themes_revert_btn", None)
        cancel_btn = getattr(self, "themes_cancel_btn", None)
        apply_btn = getattr(self, "themes_apply_btn", None)
        if revert_btn is not None:
            revert_btn.setEnabled(chat_dirty)
        if cancel_btn is not None:
            cancel_btn.setEnabled(chat_dirty)
        if apply_btn is not None:
            apply_btn.setEnabled(chat_dirty)
            if chat_dirty:
                apply_btn.setToolTip(
                    "Apply the theme-preset and chat wallpaper draft to the running app."
                )
            else:
                apply_btn.setToolTip(
                    "Change theme preset or chat wallpaper settings to enable Apply."
                )
        colors_reset = getattr(self, "themes_colors_reset_btn", None)
        if colors_reset is not None:
            colors_reset.setEnabled(not colors_at_preset)
        colors_revert = getattr(self, "themes_colors_revert_btn", None)
        colors_cancel = getattr(self, "themes_colors_cancel_btn", None)
        colors_apply = getattr(self, "themes_colors_apply_btn", None)
        colors_can_apply = colors_dirty and can_save
        if colors_revert is not None:
            colors_revert.setEnabled(colors_dirty)
        if colors_cancel is not None:
            colors_cancel.setEnabled(colors_dirty)
        if colors_apply is not None:
            colors_apply.setEnabled(colors_can_apply)
            if colors_can_apply:
                colors_apply.setToolTip(
                    "Apply the color draft to the running app."
                )
            elif colors_dirty:
                colors_apply.setToolTip(
                    "Fix contrast issues before applying this color draft."
                )
            else:
                colors_apply.setToolTip(
                    "Change theme colors to enable Apply."
                )
        library_reset = getattr(self, "themes_library_reset_btn", None)
        if library_reset is not None:
            library_reset.setEnabled(not library_wallpaper_default)
        library_revert = getattr(self, "themes_library_revert_btn", None)
        library_cancel = getattr(self, "themes_library_cancel_btn", None)
        library_apply = getattr(self, "themes_library_apply_btn", None)
        library_dirty = self._themes_library_card_is_dirty()
        if library_revert is not None:
            library_revert.setEnabled(library_dirty)
        if library_cancel is not None:
            library_cancel.setEnabled(library_dirty)
        if library_apply is not None:
            library_apply.setEnabled(library_dirty)
            if library_dirty:
                library_apply.setToolTip(
                    "Apply the library wallpaper draft to the running app."
                )
            else:
                library_apply.setToolTip(
                    "Change library wallpaper settings to enable Apply."
                )
        reading_font_dirty = self._themes_reading_font_draft_is_dirty()
        reading_font_at_default = self._draft_reading_font_id() == DEFAULT_READING_FONT_ID
        reading_font_reset = getattr(self, "themes_reading_font_reset_btn", None)
        if reading_font_reset is not None:
            reading_font_reset.setEnabled(not reading_font_at_default)
        reading_font_revert = getattr(self, "themes_reading_font_revert_btn", None)
        reading_font_cancel = getattr(self, "themes_reading_font_cancel_btn", None)
        reading_font_apply = getattr(self, "themes_reading_font_apply_btn", None)
        if reading_font_revert is not None:
            reading_font_revert.setEnabled(reading_font_dirty)
        if reading_font_cancel is not None:
            reading_font_cancel.setEnabled(reading_font_dirty)
        if reading_font_apply is not None:
            reading_font_apply.setEnabled(reading_font_dirty)
            if reading_font_dirty:
                reading_font_apply.setToolTip(
                    "Apply the reading font draft to Conversations and Library."
                )
            else:
                reading_font_apply.setToolTip(
                    "Choose a different reading font to enable Apply."
                )
        save_btn = getattr(self, "themes_save_as_btn", None)
        if save_btn is not None:
            has_overrides = self._themes_has_customization()
            save_btn.setEnabled(has_overrides and can_save)
            if has_overrides:
                save_btn.setToolTip(
                    "Save your color changes as a new custom theme in ~/.qube/themes/"
                )
            else:
                save_btn.setToolTip("Adjust at least one color before saving a custom theme")

    def _on_themes_color_changed(self, token_key: str, color: str) -> None:
        overrides = dict(getattr(self, "_themes_draft_overrides", {}))
        base = self._base_core_values()
        if color == base.get(token_key):
            overrides.pop(token_key, None)
        else:
            overrides[token_key] = color
        self._themes_draft_overrides = overrides
        self._update_themes_controls_from_draft()
        self._refresh_themes_preview()
        self._update_themes_action_buttons()

    def _on_themes_auto_adjust_toggled(self, _checked: bool) -> None:
        self._refresh_themes_preview()
        self._update_themes_action_buttons()

    def _on_themes_colors_reset_clicked(self) -> None:
        if self._themes_colors_draft_at_preset_defaults():
            return
        self._reset_colors_draft_to_preset_defaults()

    def _on_themes_chat_reset_clicked(self) -> None:
        if self._draft_surface_profile_at_default(SURFACE_CHAT_TRANSCRIPT):
            return
        self._set_draft_surface_profile(
            SURFACE_CHAT_TRANSCRIPT,
            default_surface_profile(),
        )

    def _on_themes_library_reset_clicked(self) -> None:
        if self._draft_surface_profile_at_default(SURFACE_LIBRARY_PREVIEW):
            return
        self._set_draft_surface_profile(
            SURFACE_LIBRARY_PREVIEW,
            default_surface_profile(),
        )

    def _on_themes_appearance_toggled(self, pref_id: str, checked: bool) -> None:
        if not checked:
            return
        try:
            self._themes_draft_appearance = ThemeAppearancePreference(pref_id)
        except ValueError:
            return
        self._refresh_themes_preview()
        self._update_themes_action_buttons()

    def _on_themes_variant_toggled(self, scheme_id: str, checked: bool) -> None:
        if not checked or scheme_id == self._draft_scheme_id():
            return
        self._select_themes_scheme(scheme_id)

    def _on_themes_use_fallback_clicked(self) -> None:
        fallback_id = getattr(self, "_themes_pending_fallback_scheme_id", None)
        if fallback_id:
            self._select_themes_scheme(fallback_id)

    def _select_themes_scheme(self, scheme_id: str) -> None:
        self._themes_draft_scheme_id = scheme_id
        self._themes_draft_overrides = {}
        self._update_themes_controls_from_draft()
        self._refresh_themes_preview()
        self._update_themes_action_buttons()

    def _on_themes_apply_clicked(self) -> None:
        if not self._themes_chat_card_is_dirty():
            return
        manager = self._settings_theme_manager()
        if manager is None:
            return
        scheme_dirty = self._themes_scheme_draft_is_dirty()
        chat_surface_dirty = self._surface_profile_dirty(SURFACE_CHAT_TRANSCRIPT)
        if scheme_dirty:
            applied_appearance = self._themes_applied_appearance()
            draft_appearance = getattr(self, "_themes_draft_appearance", None)
            draft_scheme = self._draft_scheme_id()
            applied_scheme = self._themes_applied_scheme_id()
            appearance_changed = (
                draft_appearance is not None and draft_appearance != applied_appearance
            )
            scheme_changed = draft_scheme != applied_scheme
            applied_overrides = self._applied_core_overrides()

            if draft_appearance is not None:
                manager.set_appearance_preference(draft_appearance, persist=True)

            if appearance_changed and not scheme_changed:
                manager.apply_from_appearance_preference(persist=True)
            else:
                manager.apply(
                    scheme_id=draft_scheme,
                    overrides=applied_overrides or None,
                    persist=True,
                )

            self._themes_draft_scheme_id = manager.scheme_id
            self._themes_draft_appearance = manager.appearance_preference

        if chat_surface_dirty:
            self._apply_active_surface_profile(SURFACE_CHAT_TRANSCRIPT, persist=True)
            self._sync_surface_draft_from_applied(SURFACE_CHAT_TRANSCRIPT)

        self._update_themes_controls_from_draft()
        self._update_themes_identity_label()
        self._refresh_themes_draft_previews()
        self._update_themes_action_buttons()
        logger.info("Applied chat theme/wallpaper draft from Settings → Themes")

    def _on_themes_colors_apply_clicked(self) -> None:
        if not self._themes_colors_draft_is_dirty():
            return
        manager = self._settings_theme_manager()
        if manager is None:
            return
        validation = self._draft_validation()
        if validation is not None and not validation.can_save:
            PrestigeDialog(
                self.window(),
                "Cannot apply colors",
                validation.errors[0] if validation.errors else "Contrast is too low.",
                self._themes_dialog_is_dark(),
                show_cancel=False,
            ).exec()
            return

        manager.apply(
            scheme_id=self._themes_applied_scheme_id(),
            overrides=self._effective_draft_overrides(),
            persist=True,
        )
        self._themes_draft_overrides = self._applied_core_overrides()
        self._update_themes_controls_from_draft()
        self._update_themes_identity_label()
        self._refresh_themes_draft_previews()
        self._update_themes_action_buttons()
        logger.info("Applied theme color draft from Settings → Themes")

    def _on_themes_library_apply_clicked(self) -> None:
        if not self._themes_library_card_is_dirty():
            return
        self._apply_active_surface_profile(SURFACE_LIBRARY_PREVIEW, persist=True)
        self._sync_surface_draft_from_applied(SURFACE_LIBRARY_PREVIEW)
        self._update_themes_wallpaper_controls()
        self._refresh_themes_draft_previews()
        self._update_themes_action_buttons()
        logger.info("Applied library wallpaper draft from Settings → Themes")

    def _on_themes_revert_clicked(self) -> None:
        if not self._themes_chat_card_is_dirty():
            return
        self._sync_chat_card_draft_from_applied()

    def _on_themes_cancel_clicked(self) -> None:
        if not self._themes_chat_card_is_dirty():
            return
        self._sync_chat_card_draft_from_applied()

    def _on_themes_colors_revert_clicked(self) -> None:
        if not self._themes_colors_draft_is_dirty():
            return
        self._sync_colors_draft_from_applied()

    def _on_themes_colors_cancel_clicked(self) -> None:
        if not self._themes_colors_draft_is_dirty():
            return
        self._sync_colors_draft_from_applied()

    def _on_themes_library_revert_clicked(self) -> None:
        if not self._themes_library_card_is_dirty():
            return
        self._sync_library_wallpaper_draft_from_applied()

    def _on_themes_library_cancel_clicked(self) -> None:
        if not self._themes_library_card_is_dirty():
            return
        self._sync_library_wallpaper_draft_from_applied()

    def _finish_themes_section_enter(self) -> None:
        """Mount lazy preview panels, then paint snapshots (init must precede refresh)."""
        self._ensure_themes_previews_initialized()
        self._refresh_themes_draft_previews()
        # Layout may settle after the scroll area first shows the Themes page.
        QTimer.singleShot(150, self._refresh_themes_draft_previews)

    def _on_themes_section_enter(self) -> None:
        self._update_themes_action_buttons()
        self._sync_share_themes_pro_features()
        is_dark = getattr(self.window(), "_is_dark_theme", True)
        QTimer.singleShot(0, lambda: self._apply_themes_action_button_styles(is_dark))
        # Sync swatches before the next paint; preview refresh runs after lazy init.
        self._ensure_themes_draft_controls_synced(defer_preview=True)
        self._build_themes_reading_font_menu()
        reading_selector = getattr(self, "themes_reading_font_selector", None)
        if isinstance(reading_selector, SelectorButton):
            reading_selector.apply_theme(is_dark)
        QTimer.singleShot(0, self._finish_themes_section_enter)

    def _on_themes_section_leave(self) -> None:
        if self._themes_draft_is_dirty():
            self._sync_themes_draft_from_applied()

    def _apply_themes_defaults_to_ui(self) -> None:
        """Restore Themes page settings and re-apply the built-in default theme."""
        manager = self._settings_theme_manager()
        if manager is None:
            return

        manager._storage._appearance_preference = None
        manager._storage._last_scheme_by_polarity.clear()
        _mode, scheme_id = manager._storage.load()
        manager.apply(scheme_id=scheme_id, overrides=None, persist=True)

        manager._surface_profiles_active = default_surface_profile_set()
        manager._surface_profiles_draft = None
        manager._surface_storage.save_active(manager._surface_profiles_active, persist=True)
        manager._surface_storage.save_draft(None, persist=True)
        manager._notify_surface_refresh()

        auto_cb = getattr(self, "themes_auto_adjust_cb", None)
        if auto_cb is not None:
            auto_cb.blockSignals(True)
            auto_cb.setChecked(False)
            auto_cb.blockSignals(False)

        assistant_bg_cb = getattr(self, "themes_assistant_message_background_cb", None)
        if assistant_bg_cb is not None:
            assistant_bg_cb.blockSignals(True)
            assistant_bg_cb.setChecked(False)
            assistant_bg_cb.blockSignals(False)
        set_ui_assistant_message_background(False)
        win = self.window()
        conversations = getattr(win, "conversations_view", None)
        if conversations is not None and hasattr(
            conversations, "refresh_assistant_message_background"
        ):
            conversations.refresh_assistant_message_background()

        library_bg_cb = getattr(self, "themes_library_transcript_background_cb", None)
        if library_bg_cb is not None:
            library_bg_cb.blockSignals(True)
            library_bg_cb.setChecked(False)
            library_bg_cb.blockSignals(False)
        set_ui_library_transcript_background(False)
        peek = getattr(win, "peek_library_view", None)
        library = peek() if callable(peek) else getattr(win, "_library_view", None)
        if library is not None and hasattr(
            library, "refresh_library_transcript_background"
        ):
            library.refresh_library_transcript_background()

        adv_toggle = getattr(self, "themes_advanced_toggle", None)
        adv_panel = getattr(self, "themes_advanced_panel", None)
        if adv_toggle is not None:
            adv_toggle.blockSignals(True)
            adv_toggle.setChecked(False)
            adv_toggle.blockSignals(False)
        if adv_panel is not None:
            adv_panel.setVisible(False)

        set_ui_reading_font(DEFAULT_READING_FONT_ID)
        self._themes_draft_reading_font = DEFAULT_READING_FONT_ID
        self._sync_themes_reading_font_controls()
        self._notify_reading_font_applied()

        self._sync_themes_draft_from_applied()

    def _on_global_theme_applied_from_nav(self, resolved: ResolvedTheme) -> None:
        section_id = getattr(self, "_settings_active_section_id", None)
        if section_id != "appearance.themes":
            return
        if not self._themes_draft_is_dirty():
            self._sync_themes_draft_from_applied()
        else:
            self._update_themes_action_buttons()

    def _themes_dialog_is_dark(self) -> bool:
        return getattr(self.window(), "_is_dark_theme", True)

    def _show_share_themes_license_dialog(self) -> None:
        from ui.components.prestige_dialog import PrestigeDialog

        PrestigeDialog(
            self.window(),
            "Pro license required",
            LICENSE_REQUIRED_MESSAGE,
            self._themes_dialog_is_dark(),
            show_cancel=False,
        ).exec()

    def _sync_share_themes_pro_features(self) -> None:
        sync_share_themes_pro_features(self)

    def _ensure_share_themes_licensed(self) -> bool:
        if user_has_pro_share_themes():
            return True
        self._show_share_themes_license_dialog()
        return False

    def _on_themes_save_as_clicked(self) -> None:
        if not self._ensure_share_themes_licensed():
            return
        manager = self._settings_theme_manager()
        if manager is None:
            return
        validation = self._draft_validation()
        if validation is not None and not validation.can_save:
            PrestigeDialog(
                self.window(),
                "Cannot save theme",
                validation.errors[0] if validation.errors else "Contrast is too low.",
                self._themes_dialog_is_dark(),
                show_cancel=False,
            ).exec()
            return
        is_dark = self._themes_dialog_is_dark()
        dlg = PrestigeDialog(
            self.window(),
            "Save custom theme",
            "Enter a name for your custom theme:",
            is_dark,
            is_input=True,
            default_text=self._themes_save_as_default_name(),
            confirm_text="Save",
        )
        name = dlg.exec()
        if not name:
            return
        name = str(name).strip()
        if not name:
            return
        try:
            definition = manager.save_draft_as_custom_scheme(
                name=name,
                scheme_id=self._draft_scheme_id(),
                overrides=self._effective_draft_overrides(),
            )
        except ValueError as exc:
            PrestigeDialog(
                self.window(),
                "Save failed",
                str(exc),
                is_dark,
                show_cancel=False,
            ).exec()
            return
        self._themes_draft_overrides = {}
        self._select_themes_scheme(definition.id)
        logger.info("Saved custom color scheme %s", definition.id)

    def _on_themes_import_clicked(self) -> None:
        if not self._ensure_share_themes_licensed():
            return
        manager = self._settings_theme_manager()
        if manager is None:
            return
        is_dark = self._themes_dialog_is_dark()
        path, _ = QFileDialog.getOpenFileName(
            self.window(),
            "Import theme",
            str(Path.home()),
            _THEME_JSON_FILTER,
        )
        if not path:
            return
        try:
            definition = manager.import_scheme_from_path(Path(path))
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            PrestigeDialog(
                self.window(),
                "Import failed",
                str(exc),
                is_dark,
                show_cancel=False,
            ).exec()
            return
        self._themes_draft_overrides = {}
        self._select_themes_scheme(definition.id)
        logger.info("Imported color scheme %s", definition.id)

    def _on_themes_export_clicked(self) -> None:
        if not self._ensure_share_themes_licensed():
            return
        manager = self._settings_theme_manager()
        if manager is None:
            return
        is_dark = self._themes_dialog_is_dark()
        scheme_id = self._draft_scheme_id()
        try:
            definition = manager.get_scheme_definition(scheme_id)
        except KeyError:
            PrestigeDialog(
                self.window(),
                "Export failed",
                "The selected theme could not be found.",
                is_dark,
                show_cancel=False,
            ).exec()
            return
        default_name = f"{definition.id.rsplit('.', 1)[-1]}.json"
        path, _ = QFileDialog.getSaveFileName(
            self.window(),
            "Export theme",
            str(Path.home() / default_name),
            _THEME_JSON_FILTER,
        )
        if not path:
            return
        try:
            manager.export_scheme_to_path(scheme_id, Path(path))
        except OSError as exc:
            PrestigeDialog(
                self.window(),
                "Export failed",
                str(exc),
                is_dark,
                show_cancel=False,
            ).exec()
            return
        logger.info("Exported color scheme %s to %s", scheme_id, path)

    def _on_themes_import_pack_clicked(self) -> None:
        if not self._ensure_share_themes_licensed():
            return
        manager = self._settings_theme_manager()
        if manager is None:
            return
        is_dark = self._themes_dialog_is_dark()
        path, _ = QFileDialog.getOpenFileName(
            self.window(),
            "Import theme pack",
            str(Path.home()),
            _THEME_PACK_FILTER,
        )
        if not path:
            return
        try:
            result = manager.import_theme_pack_from_path(Path(path))
        except (OSError, json.JSONDecodeError, ValueError, zipfile.BadZipFile) as exc:
            PrestigeDialog(
                self.window(),
                "Import failed",
                str(exc),
                is_dark,
                show_cancel=False,
            ).exec()
            return
        self._themes_draft_overrides = {}
        self._themes_draft_surface_profiles = self._normalized_surface_profiles(
            result.surface_profiles
        )
        self._select_themes_scheme(result.scheme_id)
        asset_note = ""
        if result.assets_imported:
            asset_note = (
                f"\n\nImported {len(result.assets_imported)} wallpaper image(s) "
                "into your library."
            )
        PrestigeDialog(
            self.window(),
            "Theme pack imported",
            "Review the draft theme and click Apply when you are ready."
            + asset_note,
            is_dark,
            show_cancel=False,
        ).exec()
        logger.info(
            "Imported theme pack as scheme %s (%d assets)",
            result.scheme_id,
            len(result.assets_imported),
        )

    def _on_themes_export_pack_clicked(self) -> None:
        if not self._ensure_share_themes_licensed():
            return
        manager = self._settings_theme_manager()
        if manager is None:
            return
        is_dark = self._themes_dialog_is_dark()
        scheme_id = self._draft_scheme_id()
        try:
            definition = manager.get_scheme_definition(scheme_id)
        except KeyError:
            PrestigeDialog(
                self.window(),
                "Export failed",
                "The selected theme could not be found.",
                is_dark,
                show_cancel=False,
            ).exec()
            return
        slug = definition.id.rsplit(".", 1)[-1]
        default_name = f"{slug}.qube-theme.zip"
        path, _ = QFileDialog.getSaveFileName(
            self.window(),
            "Export theme pack",
            str(Path.home() / default_name),
            _THEME_PACK_FILTER,
        )
        if not path:
            return
        destination = Path(path)
        if not destination.name.endswith(".qube-theme.zip"):
            if destination.suffix.lower() == ".zip":
                destination = destination.with_name(f"{destination.stem}.qube-theme.zip")
            else:
                destination = destination.with_suffix(".qube-theme.zip")
        try:
            manager.export_theme_pack_to_path(
                destination,
                scheme_id=scheme_id,
                surface_profiles=self._draft_surface_profiles(),
                overrides=self._effective_draft_overrides(),
            )
        except OSError as exc:
            PrestigeDialog(
                self.window(),
                "Export failed",
                str(exc),
                is_dark,
                show_cancel=False,
            ).exec()
            return
        logger.info("Exported theme pack for %s to %s", scheme_id, destination)
