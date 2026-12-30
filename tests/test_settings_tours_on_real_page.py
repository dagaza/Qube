"""The settings tours on the real pages: every step has to show its control.

The tests with stand-in controls can't see a control that is hidden, or a card that has come without a step.
"""
from __future__ import annotations

import pytest

from core import app_settings
from ui.onboarding.tour_registry import build_tour, settings_section_tour_id
from ui.views.settings.registry import SETTINGS_SECTIONS
from ui.views.settings.settings_card_style import set_settings_collapsible_cards_expanded

EXTERNAL_ONLY = {"connections", "external_model"}
INTERNAL_ONLY = {
    "local_gguf", "startup", "advanced_hardware_toggle", "gpu_layers", "cpu_threads", "inference_stack",
    "advanced_chat_template_toggle", "chat_template", "chat_template_reset",
}


@pytest.fixture
def engine():
    before = app_settings.get_engine_mode()
    yield app_settings.set_engine_mode
    app_settings.set_engine_mode(before)


def _settings_page(window, qtbot, section_id: str, mode: str):
    window.show()
    window.resize(1400, 900)
    qtbot.waitExposed(window)
    window.ensure_settings_view()
    settings = window.settings_view
    settings._settings_prefetch_queue.clear()  # no other page is built meanwhile
    window._route_view(5, window.nav_settings)
    settings.select_settings_section(section_id)
    qtbot.wait(50)
    if section_id == "ai.models":
        settings._sync_ai_provider_enabled_for_inference(mode)
    return settings


def _walk(window, qtbot, settings, section_id: str) -> tuple[list[str], list[str]]:
    """The steps that the user sees, and those of them that show nothing."""
    tour = build_tour(settings_section_tour_id(section_id), window)
    seen, blank = [], []
    window._start_tour(tour)
    try:
        while tour.is_active:
            step = tour._steps[tour._index]
            seen.append(step.step_id)
            if step.target_getter is not None:
                try:
                    qtbot.waitUntil(lambda: step.target_getter(window).isVisible(), timeout=600)
                except Exception:  # noqa: BLE001 - also a control that doesn't exist
                    blank.append(step.step_id)
                tour.refresh_layout()
                assert settings._section_scroll_by_id[section_id].horizontalScrollBar().value() == 0
            assert len(seen) <= len(tour._steps)
            set_settings_collapsible_cards_expanded(settings, section_id, expanded=False)  # each step opens its own card
            tour.next()
    finally:
        window.finish_active_tour()
    return seen, blank


@pytest.mark.ui
@pytest.mark.parametrize("section_id", [section.id for section in SETTINGS_SECTIONS])
def test_every_step_shows_its_control(module_main_window, qtbot, engine, section_id):
    engine("internal")
    settings = _settings_page(module_main_window, qtbot, section_id, "internal")
    _seen, blank = _walk(module_main_window, qtbot, settings, section_id)
    assert not blank, ", ".join(blank)


@pytest.mark.ui
@pytest.mark.parametrize(("mode", "left_out"), [("internal", EXTERNAL_ONLY), ("external", INTERNAL_ONLY)])
def test_ai_models_tour_follows_the_engine(module_main_window, qtbot, engine, mode, left_out):
    engine(mode)
    settings = _settings_page(module_main_window, qtbot, "ai.models", mode)
    seen, blank = _walk(module_main_window, qtbot, settings, "ai.models")
    every = [step.step_id for step in build_tour("settings.ai_models", module_main_window)._steps]
    assert not blank, ", ".join(blank)
    assert seen == [step_id for step_id in every if step_id not in left_out]


@pytest.mark.ui
def test_ai_models_tour_follows_an_engine_that_changes_during_it(module_main_window, qtbot, engine):
    engine("internal")
    _settings_page(module_main_window, qtbot, "ai.models", "internal")
    tour = build_tour("settings.ai_models", module_main_window)
    module_main_window._start_tour(tour)
    try:
        for _ in range(2):
            tour.next()
        assert tour._steps[tour._index].step_id == "provider"
        engine("external")
        tour.refresh_layout()
        assert tour._panel.step_lbl.text() == f"Step 3 of {len(tour._steps) - len(INTERNAL_ONLY)}"
        tour.next()
        assert tour._steps[tour._index].step_id == "connections"
        engine("internal")
        tour.back()
        assert tour._steps[tour._index].step_id == "provider"
        tour.next()
        assert tour._steps[tour._index].step_id == "local_gguf"
    finally:
        module_main_window.finish_active_tour()


@pytest.mark.ui
@pytest.mark.parametrize(
    ("section_id", "anchor", "control"),
    [
        ("knowledge", "knowledge_presets", "knowledge_preset_save_btn"),  # the link "Open My knowledge"
        ("ai.models", "cognition", "advanced_engine_toggle"),  # the Companion page's link
        ("ai.models", "chat_template", "advanced_chat_template_toggle"),  # a heading inside a card
    ],
)
def test_a_link_to_a_card_opens_it_and_scrolls_to_it(module_main_window, qtbot, engine, section_id, anchor, control):
    engine("internal")
    settings = _settings_page(module_main_window, qtbot, section_id, "internal")
    set_settings_collapsible_cards_expanded(settings, section_id, expanded=False)
    settings.select_settings_section(section_id, anchor=anchor)
    qtbot.waitUntil(lambda: getattr(settings, control).isVisible(), timeout=1000)

    set_settings_collapsible_cards_expanded(settings, section_id, expanded=True)
    qtbot.wait(50)
    bar = settings._section_scroll_by_id[section_id].verticalScrollBar()
    bar.setValue(0)
    settings.select_settings_section(section_id, anchor=anchor)
    qtbot.waitUntil(lambda: bar.value() > 0, timeout=1000)


@pytest.mark.ui
@pytest.mark.parametrize(
    ("section_id", "headings"),
    [
        ("ai.models", ["Local models", "Startup", "Chat style", "Reasoning skills"]),
        ("voice.audio", ["Wakeword", "Speech Detection", "Advanced Voice & Audio Options", "Speech-to-text (STT)", "Text-to-speech (TTS)"]),
    ],
)
def test_every_heading_of_a_card_is_on_the_page(module_main_window, qtbot, engine, section_id, headings):
    from PyQt6.QtWidgets import QLabel

    engine("internal")
    settings = _settings_page(module_main_window, qtbot, section_id, "internal")
    if section_id == "ai.models":  # and after a while with a server, which hides some
        for mode in ("external", "internal"):
            engine(mode)
            settings._sync_ai_provider_enabled_for_inference(mode)
    page = settings._section_scroll_by_id[section_id].widget()
    shown = [label.text() for label in page.findChildren(QLabel) if label.isVisible()]
    assert [h for h in headings if shown.count(h) != 1] == []
