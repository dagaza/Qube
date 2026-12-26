"""The "AI model" line in "What leaves your device" (external inference plan, §5.13, C13c)."""
from __future__ import annotations

import socket

import pytest
from PyQt6.QtWidgets import QLabel

import ui.views.settings.external_model_row as row_module
from core import app_settings
from core.inference import locality
from core.inference.connections import LMSTUDIO_ID, OLLAMA_ID, ConnectionStore
from core.inference.discovery import Loaded
from core.inference.locality import Locality
from core.knowledge.discovery.privacy_policy import ai_model_line, what_leaves_device_lines
from core.settings_store import get_settings_store

KEYS = (app_settings.KEY_INFERENCE_CONNECTIONS, app_settings.KEY_INFERENCE_ACTIVE_CONNECTION_ID, app_settings.KEY_ENGINE_MODE)
SENT, ASKS = "AI model: Qube sends your messages, and what a reply needs, to ", " It asks you before the first message goes there."


@pytest.fixture
def store(_qube_app, monkeypatch):
    def clear() -> None:
        for key in KEYS:
            get_settings_store().remove(key)

    clear()
    monkeypatch.setattr(locality, "_known", {"near.example.com": Locality.PRIVATE, "far.example.com": Locality.INTERNET, "gone.example.com": Locality.UNKNOWN,
                                             "here.example.com": Locality.THIS_COMPUTER})
    yield ConnectionStore()
    clear()


def test_the_built_in_engine(store) -> None:
    store.set_active(store.add("https://far.example.com/v1").id)
    app_settings.set_engine_mode("internal")
    assert ai_model_line() == "AI model: it runs in Qube, on this computer. Your chats aren't sent to a server for it."


@pytest.mark.parametrize(("address", "line"), [
    ("http://127.0.0.1:8000/v1", "Mine on this computer. What it does with them is up to its own settings."),
    ("https://here.example.com/v1", "Mine on this computer. What it does with them is up to its own settings."),
    ("http://192.168.1.20:8000/v1", "Mine (192.168.1.20), on your private network." + ASKS),
    ("https://near.example.com/v1", "Mine (near.example.com), on your private network." + ASKS),
    ("https://far.example.com/v1", "Mine (far.example.com), on the internet." + ASKS),
    ("https://gone.example.com/v1", "Mine (gone.example.com), not on this computer." + ASKS),
    ("https://new.example.com/v1", "Mine (new.example.com), not on this computer." + ASKS),
])
def test_each_place(store, monkeypatch, address, line) -> None:
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_k: pytest.fail("looked a name up on the UI thread"))
    app_settings.set_engine_mode("external")
    store.set_active(store.add(address, label="Mine").id)
    assert ai_model_line() == SENT + line and ai_model_line() in what_leaves_device_lines()


def test_the_built_in_connections(store) -> None:
    app_settings.set_engine_mode("external")
    assert ai_model_line().startswith(SENT + "LM Studio on this computer.")
    store.set_active(OLLAMA_ID)
    assert ai_model_line().startswith(SENT + "Ollama on this computer.")


def test_both_cards_follow_settings(main_window, store, monkeypatch) -> None:
    monkeypatch.setattr(row_module, "list_models", lambda _connection, **_options: [])
    monkeypatch.setattr(row_module, "what_is_loaded", lambda _connection, **_options: Loaded())
    if main_window.peek_settings_view() is None:
        main_window.nav_settings.click()
    settings = main_window.peek_settings_view()
    for section in ("ai.models", "privacy.data", "knowledge"):
        settings._ensure_section_built(section)

    def shown() -> list[str]:
        cards = (settings.privacy_data_what_leaves_card, settings.discovery_privacy_help_card)
        return [label.text().removeprefix("•  ") for card in cards for label in card._content.findChildren(QLabel) if "AI model" in label.text()]

    try:
        for mode, server in (("external", OLLAMA_ID), ("external", LMSTUDIO_ID), ("internal", LMSTUDIO_ID)):
            app_settings.set_engine_mode(mode)
            store.set_active(server)
            settings.external_model_row.sync()
            assert shown() == [ai_model_line()] * 2
    finally:
        for key in KEYS:
            get_settings_store().remove(key)
        settings.external_model_row.sync()
