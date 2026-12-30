"""British or American spelling in Settings: the texts change, the widgets stay."""

from __future__ import annotations

import pytest
from PyQt6 import sip
from PyQt6.QtCore import QCoreApplication, QEvent
from PyQt6.QtWidgets import QLabel

from core.ui_language import UiLanguage
from ui.views.settings.registry import SETTINGS_SECTIONS


@pytest.fixture
def settings(main_window, qtbot):
    main_window._route_view(5, main_window.nav_settings)
    view = main_window.peek_settings_view()
    qtbot.waitUntil(lambda: len(view._sections_built) == len(SETTINGS_SECTIONS), timeout=20000)
    _choose(view, UiLanguage.BRITISH)
    yield view
    _choose(view, UiLanguage.BRITISH)


def _choose(settings, language: UiLanguage) -> None:
    """As the user does it, up to the point where deleted widgets are gone."""
    settings.ui_language_cbs[language].click()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)


def _texts(settings) -> str:
    page = settings.companion_preview
    while page.parentWidget() is not None and page.objectName() != "SettingsFormContainer":
        page = page.parentWidget()
    return " ".join(
        [settings.companion_tray_hidden_cb.toolTip(), settings.companion_snap_compass.toolTip()]
        + [label.text() for label in page.findChildren(QLabel)]
    )


def test_the_texts_change_and_change_back(settings):
    british = _texts(settings)
    assert "minimised" in british and "centre" in british and "glow colour" in british
    _choose(settings, UiLanguage.AMERICAN)
    american = _texts(settings)
    assert "minimized" in american and "center" in american and "glow color" in american
    assert settings.ui_language_cbs[UiLanguage.AMERICAN].isChecked()
    _choose(settings, UiLanguage.BRITISH)
    assert _texts(settings) == british


def test_the_search_finds_the_new_spelling(settings):
    def words(section_id):
        entry = next(e for e in settings._settings_search_index if e["section_id"] == section_id)
        return " ".join(entry["keywords"])

    assert "glow colour" in words("companion.desktop")
    _choose(settings, UiLanguage.AMERICAN)
    assert "glow color" in words("companion.desktop") and "glow colour" not in words("companion.desktop")


def test_each_section_still_opens_without_an_error(settings, qtbot):
    _choose(settings, UiLanguage.AMERICAN)
    with qtbot.captureExceptions() as errors:
        for section in SETTINGS_SECTIONS:
            settings.select_settings_section(section.id)
    assert errors == []


def test_every_card_still_follows_the_theme(settings):
    cards = list(settings._settings_section_cards)
    assert len(cards) > 50
    _choose(settings, UiLanguage.AMERICAN)
    assert settings._settings_section_cards == cards
    assert not any(sip.isdeleted(card) for card in cards)


def test_the_tools_panel_still_follows_settings(main_window, settings):
    _choose(settings, UiLanguage.AMERICAN)
    field, panel = settings.timeout_spinner, main_window.toolbar_timeout_spin
    before = field.value()
    field.setValue(before + field.singleStep())
    assert panel.value() == pytest.approx(field.value()) != before
    panel.setValue(before)
    assert field.value() == pytest.approx(before)


def test_the_choices_describe_themselves_in_their_own_spelling(settings):
    _choose(settings, UiLanguage.AMERICAN)
    assert "colour" in settings.ui_language_cbs[UiLanguage.BRITISH].toolTip()


def test_no_text_keeps_a_british_spelling_in_american(settings):
    """A new form of a word (``minimised`` next to ``minimise``) needs a line in the list, too."""
    import re

    from core.ui_language import localize_text

    british = re.compile(r"\w*(?:colour|behaviour|favourite|centre|grey|labell|modell)\w*|\w+is(?:e|ed|es|ing|ation)\b", re.I)
    ordinary = {"otherwise", "precise", "raise", "raised", "noise", "exercise", "enterprise", "promise", "rise", "advise"}
    left = {
        word
        for _section, _setter, text in settings._language_texts
        for word in british.findall(localize_text(text, UiLanguage.AMERICAN))
        if word.lower() not in ordinary
    }
    assert left == set()
