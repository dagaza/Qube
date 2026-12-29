"""Voice input and spoken replies: every switch keeps the choice, and a paused microphone still serves the Test Lab."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import workers.audio_worker as audio_module


@pytest.fixture
def window(main_window, monkeypatch):
    """The main window, and what it stored."""
    kept: dict[str, bool] = {}
    monkeypatch.setattr("ui.main_window.set_voice_input_default", lambda on: kept.__setitem__("in", on))
    monkeypatch.setattr("ui.main_window.set_voice_output_default", lambda on: kept.__setitem__("out", on))
    allowed = SimpleNamespace(yes=True)
    monkeypatch.setattr("ui.bootstrap_feature_prompts.ensure_bootstrap_model_downloaded", lambda *_a, **_k: allowed.yes)
    monkeypatch.setattr("core.tts_models.any_supported_tts_model_on_disk", lambda: False)
    switches = main_window.voice_input_toggle, main_window.voice_bypass_toggle
    before = [s.isChecked() for s in switches]
    yield SimpleNamespace(main=main_window, kept=kept, allowed=allowed, switches=switches)
    allowed.yes = True
    for switch, on in zip(switches, before):
        switch.setChecked(on)


@pytest.mark.parametrize("way", ["tools panel", "settings", "tray"])
def test_each_switch_keeps_the_choice(window, way) -> None:
    main = window.main
    ways = {"tools panel": (main.voice_input_toggle.setChecked, main.voice_bypass_toggle.setChecked),
            "settings": (main._on_settings_voice_input_enabled_toggled, main._on_settings_tts_voice_enabled_toggled),
            "tray": (main._on_tray_voice_input_toggled, main._on_tray_voice_output_toggled)}
    for switch in window.switches:
        switch.setChecked(True)
    for on in (False, True):
        for turn in ways[way]:
            turn(on)
        assert window.kept == {"in": on, "out": on}
        assert [s.isChecked() for s in window.switches] == [on, on]


def test_without_the_model_it_stays_off(window) -> None:
    for switch in window.switches:
        switch.setChecked(False)
    window.allowed.yes = False  # the user doesn't want the download
    for switch in window.switches:
        switch.setChecked(True)
        assert not switch.isChecked()
    assert window.kept == {"in": False, "out": False}


@pytest.mark.parametrize(("paused", "testing", "listens"), [(True, False, False), (True, True, True), (False, False, True)])
def test_the_test_lab_listens_while_voice_input_is_off(monkeypatch, paused, testing, listens) -> None:
    """The real loop, up to the point where it opens the microphone."""
    opened = []
    turns = iter(range(3))
    monkeypatch.setattr(audio_module.AudioListenerWorker, "refresh_wakewords", lambda *_a, **_k: {})  # no download
    worker = audio_module.AudioListenerWorker()
    worker.oww_model, worker.pending_wakeword = object(), None

    def sleep(_seconds) -> None:
        worker.running = next(turns, None) is not None

    monkeypatch.setattr(audio_module, "time", SimpleNamespace(sleep=sleep, time=lambda: 0.0))
    monkeypatch.setattr(worker, "_open_mic_with_warmup", lambda: opened.append(True))  # it fails, so the loop waits and tries again
    worker.running = True
    worker.set_paused(paused)
    worker.set_test_mode(testing)
    worker.run()
    assert bool(opened) is listens


def test_nobody_opens_the_microphone_before_voice_is_switched_on() -> None:
    """The worker gets the choice before its thread starts, so a first start never touches the microphone."""
    from pathlib import Path

    source = (Path(__file__).resolve().parent.parent / "main.py").read_text(encoding="utf-8")
    assert source.index("audio_worker.set_paused(not get_voice_input_default())") < source.index("self.audio_worker.start()")


@pytest.mark.parametrize("there", [True, False])
def test_a_start_loads_the_voice_model_only_when_it_is_there(monkeypatch, tmp_path, there) -> None:
    """Without it, a start with voice off would report an error each time."""
    import main

    model, loaded = tmp_path / "kokoro-v1.0.onnx", []
    if there:
        model.touch()
    monkeypatch.setattr(main, "resolve_boot_tts_path", lambda: str(model))
    monkeypatch.setattr("core.winget_validation.is_winget_validation_mode", lambda: False)
    app = SimpleNamespace(audio_worker=SimpleNamespace(start=lambda: None), tts_worker=SimpleNamespace(load_voice=loaded.append))
    main.Qube._boot_runtime(app, lambda _text: None)
    assert loaded == ([str(model)] if there else [])
