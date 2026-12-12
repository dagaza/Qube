"""A voice capture that ends without speech gives the composer back.

The audio worker says "Working..." when it hands an utterance to speech-to-text,
and "Voice capture idle" when the mic closes with none (no speech after the
wakeword, a cancel, or the capture's time limit). Before the fix, that second
status left the view in its capture state: Stop showed "Stop listening" and the
composer read "Working..." until the next turn.
"""

from __future__ import annotations

import pytest


def _reset(win):
    conv = win.conversations_view
    conv.on_generation_stopped()
    win.update_status("Idle", force=True)
    return conv


@pytest.fixture
def window(main_window):
    _reset(main_window)
    yield main_window
    _reset(main_window)


def _listen(win) -> None:
    win.update_status("Listening")
    conv = win.conversations_view
    assert conv._voice_capture_active
    assert conv._stop_button_tooltip() == "Stop listening"


def test_no_speech_after_the_wakeword_gives_the_composer_back(window):
    conv = window.conversations_view
    _listen(window)

    window.update_status("Voice capture idle", force=True)

    assert not conv._voice_capture_active
    assert not conv._voice_turn_active
    assert not conv._is_stop_mode()
    assert conv._stop_button_tooltip() == "Send message"
    assert conv.text_input.isEnabled()
    assert conv.text_input.placeholderText() != "Working..."


def test_speech_handed_to_transcription_keeps_stop(window):
    conv = window.conversations_view
    _listen(window)

    window.update_status("Working...")

    assert not conv._voice_capture_active
    assert conv._voice_turn_active
    assert conv._is_stop_mode()
    assert conv._stop_button_tooltip() == "Stop response"


def test_a_reply_in_progress_keeps_stop_after_an_empty_capture(window):
    conv = window.conversations_view
    conv._llm_in_progress = True
    _listen(window)

    window.update_status("Voice capture idle", force=True)

    assert not conv._voice_capture_active
    assert conv._is_stop_mode()
    assert conv._stop_button_tooltip() == "Stop response"
