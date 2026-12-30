"""Tests for lazy Settings section construction."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QCheckBox, QPushButton, QWidget

from core.theme.widget_styles import SETTINGS_CHECKBOX
from ui.components.selector_button import SelectorButton
from ui.views.settings.registry import SETTINGS_SECTIONS


def test_settings_open_with_ai_models_and_voice_is_last(main_window, qtbot):
    qtbot.mouseClick(main_window.nav_settings, Qt.MouseButton.LeftButton)
    settings = main_window.peek_settings_view()
    assert settings is not None

    assert SETTINGS_SECTIONS[-1].id == "voice.audio"
    assert {"ai.models", "voice.audio"} <= settings._sections_built, "the tools panel needs the voice page's controls"
    assert settings._settings_active_section_id == "ai.models"
    assert settings.settings_section_stack.currentIndex() == settings._section_stack_index_by_id[
        "ai.models"
    ]

    settings.select_settings_section("memory")
    qtbot.wait(10)
    assert "memory" in settings._sections_built


def test_settings_rag_toolbar_controls_exist_without_knowledge(main_window, qtbot):
    qtbot.mouseClick(main_window.nav_settings, Qt.MouseButton.LeftButton)
    settings = main_window.peek_settings_view()
    assert settings is not None

    assert settings.rag_kb_cb is not None
    assert settings.auto_activator_cb is not None


def test_settings_prefetch_builds_remaining_sections(main_window, qtbot):
    from PyQt6.QtWidgets import QApplication

    qtbot.mouseClick(main_window.nav_settings, Qt.MouseButton.LeftButton)
    settings = main_window.peek_settings_view()
    assert settings is not None

    for _ in range(len(SETTINGS_SECTIONS) * 2):
        QApplication.processEvents()
        if len(settings._sections_built) == len(SETTINGS_SECTIONS):
            break

    assert settings._sections_built == {sec.id for sec in SETTINGS_SECTIONS}


def test_lazy_built_settings_checkboxes_get_prestige_style(main_window, qtbot):
    """Sections built after init must receive SETTINGS_CHECKBOX QSS (not only voice.audio)."""
    from core.theme.view_theme import view_resolved_theme

    qtbot.mouseClick(main_window.nav_settings, Qt.MouseButton.LeftButton)
    settings = main_window.peek_settings_view()
    assert settings is not None

    settings._ensure_section_built("notifications")
    cb = settings.notifications_enabled_cb
    theme = view_resolved_theme(settings)
    expected = theme.style(SETTINGS_CHECKBOX).strip()
    assert cb.styleSheet().strip() == expected

    settings._ensure_section_built("ai.models")
    llm_cb = settings.llm_output_limit_cb
    assert llm_cb.styleSheet().strip() == expected


def test_companion_commentary_checkboxes_keep_prestige_style_when_disabled(
    main_window, qtbot
):
    """Commentary checkboxes are gated by the master switch; disabled must not revert to native GTK."""
    from core.theme.view_theme import view_resolved_theme
    from core.theme.widget_styles import SETTINGS_CHECKBOX

    qtbot.mouseClick(main_window.nav_settings, Qt.MouseButton.LeftButton)
    settings = main_window.peek_settings_view()
    assert settings is not None

    settings._ensure_section_built("companion.desktop")
    theme = view_resolved_theme(settings)
    expected = theme.style(SETTINGS_CHECKBOX).strip()

    settings.companion_enabled_cb.blockSignals(True)
    settings.companion_enabled_cb.setChecked(False)
    settings.companion_enabled_cb.blockSignals(False)
    settings._sync_companion_verbal_controls_enabled()

    for name in (
        "companion_verbal_enabled_cb",
        "companion_verbal_react_ingest_cb",
    ):
        cb = getattr(settings, name)
        assert not cb.isEnabled()
        assert theme.surface_pressed in cb.styleSheet()
        assert "image: none" in cb.styleSheet()

    visibility_cb = settings.companion_tray_hidden_cb
    assert visibility_cb.isEnabled()
    assert visibility_cb.styleSheet().strip() == expected


def test_lazy_built_ai_models_gguf_list_gets_bordered_panel(main_window, qtbot):
    """Downloaded-models list must receive SETTINGS_BORDERED_LIST QSS after lazy build."""
    from core.theme.view_theme import view_resolved_theme

    qtbot.mouseClick(main_window.nav_settings, Qt.MouseButton.LeftButton)
    settings = main_window.peek_settings_view()
    assert settings is not None

    settings._ensure_section_built("ai.models")
    theme = view_resolved_theme(settings)
    sheet = settings.local_gguf_list.styleSheet()
    assert theme.background in sheet
    assert theme.border_subtle in sheet or theme.border in sheet
    assert "border-radius: 8px" in sheet


def _settings_with_a_waiting_section(main_window, qtbot, widget_type):
    """Settings, and a section that is built but was never shown, with a *widget_type* in it."""
    main_window._route_view(5, main_window.nav_settings)
    settings = main_window.peek_settings_view()
    qtbot.waitUntil(lambda: len(settings._sections_built) == len(SETTINGS_SECTIONS), timeout=20000)
    for section_id, content in settings._sections_waiting.items():
        found = content.findChildren(widget_type)
        if found:
            return settings, section_id, found[0]
    raise AssertionError(f"no section with a {widget_type.__name__} waits: {list(settings._sections_waiting)}")


def test_a_section_built_ahead_joins_the_window_when_it_is_shown(main_window, qtbot):
    """In the window, a theme switch restyles it although nobody has looked at it."""
    settings, section_id, button = _settings_with_a_waiting_section(main_window, qtbot, QPushButton)
    assert not settings.isAncestorOf(button)
    entry = next(e for e in settings._settings_search_index if e["section_id"] == section_id)
    assert len(entry["keywords"]) > 5, "the search knows its words all the same"

    settings.select_settings_section(section_id)
    assert settings.isAncestorOf(button)
    assert section_id not in settings._sections_waiting


def test_a_section_that_waits_takes_a_new_theme(main_window, qtbot):
    from core.theme.view_theme import view_resolved_theme

    settings, section_id, checkbox = _settings_with_a_waiting_section(main_window, qtbot, QCheckBox)
    old = checkbox.styleSheet()
    main_window._toggle_theme()
    settings.refresh_menu_themes(main_window._is_dark_theme)
    assert not settings.isAncestorOf(checkbox)
    new = view_resolved_theme(settings).style(SETTINGS_CHECKBOX).strip()
    assert checkbox.styleSheet().strip() == new != old.strip()


def test_a_menu_button_that_waited_is_as_wide_as_its_labels_need(main_window, qtbot):
    """Outside the window, it is measured before the theme's font is known."""
    from ui.views.settings.widgets import SETTINGS_SELECTOR_LABELS_PROP, refit_settings_selector_width

    settings, _section_id, _button = _settings_with_a_waiting_section(main_window, qtbot, SelectorButton)
    for section_id, content in list(settings._sections_waiting.items()):
        settings.select_settings_section(section_id)
        for button in content.findChildren(SelectorButton):
            if button.property(SETTINGS_SELECTOR_LABELS_PROP):
                shown = button.maximumWidth()
                refit_settings_selector_width(button)
                assert shown == button.maximumWidth(), (section_id, button.text())


def test_a_new_language_replaces_a_section_that_waits(main_window, monkeypatch):
    settings = main_window.settings_view
    old, new = QWidget(), QWidget()
    monkeypatch.setattr(settings, "_sections_waiting", {"license": old})
    monkeypatch.setattr(settings, "_sections_built", {"license"})
    monkeypatch.setattr(settings, "_section_builders_for_rebuild", {"license": lambda *_a, **_k: new})
    settings._rebuild_settings_sections_for_ui_language()
    assert settings._sections_waiting == {"license": new}
    assert not settings.isAncestorOf(new)
