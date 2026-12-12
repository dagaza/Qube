"""The splash's main bar: downloads fill most of it by size, and it never goes back."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from PyQt6.QtCore import QObject

from core.bootstrap_manifest import BootstrapModelId
from ui.splash_overlay import (
    _DOWNLOAD_DONE_PERCENT,
    _DOWNLOAD_SHARE_PERCENT,
    _EMBEDDER_DONE_PERCENT,
    _PHASE_PERCENTS,
    StartupSplashController,
)


def _splash(download_share: int | None) -> StartupSplashController:
    splash = StartupSplashController.__new__(StartupSplashController)
    QObject.__init__(splash)
    splash._split = None
    splash._card = MagicMock()
    splash._progress_percent = 0
    splash._download_share = download_share
    return splash


def _shown(splash: StartupSplashController) -> int:
    return splash._card.set_progress_percent.call_args.args[0]


def test_without_downloads_the_stages_keep_their_percents() -> None:
    splash = _splash(0)
    for percent in (_DOWNLOAD_DONE_PERCENT, _EMBEDDER_DONE_PERCENT, *_PHASE_PERCENTS):
        assert splash._stage_percent(percent) == percent


def test_with_downloads_the_stages_share_what_the_downloads_leave() -> None:
    splash = _splash(_DOWNLOAD_SHARE_PERCENT)
    stages = [_DOWNLOAD_DONE_PERCENT, _EMBEDDER_DONE_PERCENT, *_PHASE_PERCENTS]
    mapped = [splash._stage_percent(p) for p in stages]
    assert mapped[0] == _DOWNLOAD_SHARE_PERCENT
    assert mapped[-1] == 100
    assert mapped == sorted(mapped)


def test_download_progress_fills_the_download_share() -> None:
    splash = _splash(_DOWNLOAD_SHARE_PERCENT)
    splash._apply_download_overall(0.5)
    assert _shown(splash) == _DOWNLOAD_SHARE_PERCENT // 2
    splash._apply_download_overall(1.0)
    assert _shown(splash) == _DOWNLOAD_SHARE_PERCENT


def test_the_bar_never_goes_back() -> None:
    splash = _splash(_DOWNLOAD_SHARE_PERCENT)
    splash._apply_download_overall(0.6)
    held = _shown(splash)
    # A repair download starts its own run from zero: the bar holds.
    splash._apply_download_overall(0.1)
    assert _shown(splash) == held
    splash._set_progress(splash._stage_percent(_DOWNLOAD_DONE_PERCENT))
    assert _shown(splash) == _DOWNLOAD_SHARE_PERCENT
    splash._apply_download_overall(0.2)
    assert _shown(splash) == _DOWNLOAD_SHARE_PERCENT


@pytest.mark.parametrize("share", [0, None])
def test_download_progress_is_ignored_when_nothing_was_to_download(share: int | None) -> None:
    splash = _splash(share)
    splash._apply_download_overall(0.7)
    splash._card.set_progress_percent.assert_not_called()


def test_whisper_detail_shows_whisper_size_not_another_models() -> None:
    splash = _splash(_DOWNLOAD_SHARE_PERCENT)
    splash._exit_requested = False
    # A list fixes the order: the sidecar comes first, as a set may put it.
    splash._selected_models = [BootstrapModelId.SIDECAR_QWEN17, BootstrapModelId.WHISPER_SMALL]
    splash._download_progress_bridge = MagicMock()
    splash._emit_download_progress("Downloading Whisper Small", "Whisper Small", 40, "src")
    detail = splash._download_progress_bridge.publish.call_args.args[-1]
    assert detail.startswith("Downloading Whisper Small (500 MB) — 40%")
