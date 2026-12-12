"""The splash's overall download progress: weighted by size, never going back."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

import core.bootstrap_download as bootstrap_download
from core.bootstrap_download import (
    download_bootstrap_models,
    estimated_download_bytes,
    simulate_bootstrap_downloads,
)
from core.bootstrap_download_progress import BootstrapDownloadProgress
from core.bootstrap_manifest import BOOTSTRAP_MODELS, SEARCH_RERANKER_SIZE_BYTES, BootstrapModelId
from core.stt_models import BUNDLED_WHISPER_WEIGHT_FILES


def _non_decreasing(values: list[float]) -> bool:
    return all(b >= a for a, b in zip(values, values[1:]))


def test_models_count_by_size_and_the_next_model_does_not_restart_the_bar() -> None:
    seen: list[float] = []
    progress = BootstrapDownloadProgress({"small": 100, "large": 300}, seen.append)

    progress.begin_model("small")
    progress.file_started(100)
    progress.add_bytes(50)
    assert progress.fraction == pytest.approx(50 / 400)
    progress.finish_model("small")
    assert progress.fraction == pytest.approx(0.25)

    progress.begin_model("large")
    progress.file_started(300)
    progress.add_bytes(1)
    assert progress.fraction > 0.25
    progress.add_bytes(149)
    assert progress.fraction == pytest.approx((100 + 150) / 400)
    progress.finish_model("large")

    assert progress.fraction == 1.0
    assert _non_decreasing(seen)
    assert seen[-1] == 1.0


def test_a_model_stays_short_of_full_until_its_turn_ends() -> None:
    progress = BootstrapDownloadProgress({"m": 100})
    progress.begin_model("m")
    progress.file_started(100)
    progress.add_bytes(100)
    assert progress.fraction == pytest.approx(0.99)
    progress.finish_model("m")
    assert progress.fraction == 1.0


def test_the_files_of_one_model_add_up_instead_of_restarting() -> None:
    progress = BootstrapDownloadProgress({"whisper": 1000})
    progress.begin_model("whisper")
    progress.file_started(10)
    progress.add_bytes(10)
    after_small_file = progress.fraction
    progress.file_started(990)
    progress.add_bytes(495)
    assert progress.fraction > after_small_file
    assert progress.fraction == pytest.approx(505 / 1000)


def test_models_already_on_disk_do_not_move_the_bar() -> None:
    progress = BootstrapDownloadProgress({"present": 0, "missing": 100})
    progress.begin_model("present")
    progress.file_started(50)
    progress.add_bytes(50)
    progress.finish_model("present")
    assert progress.fraction == 0.0


def test_a_file_larger_than_its_estimate_follows_the_real_size() -> None:
    progress = BootstrapDownloadProgress({"m": 100})
    progress.begin_model("m")
    progress.file_started(200)
    progress.add_bytes(100)
    assert progress.fraction == pytest.approx(0.5)


def test_a_failed_model_still_counts_as_done() -> None:
    progress = BootstrapDownloadProgress({"a": 100, "b": 100})
    progress.begin_model("a")
    progress.finish_model("a")
    assert progress.fraction == pytest.approx(0.5)


def test_reports_at_most_once_per_tenth_of_a_percent() -> None:
    seen: list[float] = []
    progress = BootstrapDownloadProgress({"m": 1_000_000}, seen.append)
    progress.begin_model("m")
    progress.file_started(1_000_000)
    for _ in range(1000):
        progress.add_bytes(100)
    assert progress.fraction == pytest.approx(0.1)
    assert len(seen) <= 101
    assert seen == sorted(set(seen))


def test_estimate_counts_only_what_is_missing() -> None:
    gguf = BootstrapModelId.SIDECAR_QWEN17
    with patch("core.bootstrap_download.model_is_present", return_value=True):
        assert estimated_download_bytes(gguf) == 0
    with patch("core.bootstrap_download.model_is_present", return_value=False):
        assert estimated_download_bytes(gguf) == BOOTSTRAP_MODELS[gguf].size_bytes


@pytest.mark.parametrize(
    ("preset_present", "reranker_missing", "expected"),
    [
        (False, True, BOOTSTRAP_MODELS[BootstrapModelId.SEARCH_PRESET_BALANCED].size_bytes),
        (True, True, SEARCH_RERANKER_SIZE_BYTES),
        (
            False,
            False,
            BOOTSTRAP_MODELS[BootstrapModelId.SEARCH_PRESET_BALANCED].size_bytes - SEARCH_RERANKER_SIZE_BYTES,
        ),
        (True, False, 0),
    ],
)
def test_estimate_splits_balanced_search_into_preset_and_reranker(
    preset_present: bool, reranker_missing: bool, expected: int
) -> None:
    with patch(
        "core.bootstrap_search_models.balanced_search_preset_present", return_value=preset_present
    ), patch("core.bootstrap_download.search_reranker_missing", return_value=reranker_missing):
        assert estimated_download_bytes(BootstrapModelId.SEARCH_PRESET_BALANCED) == expected


class _FakeResponse:
    def __init__(self, size: int, chunk: int = 100) -> None:
        self._size = size
        self._chunk = chunk
        self.headers = {"content-length": str(size)}

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, chunk_size: int):
        del chunk_size
        sent = 0
        while sent < self._size:
            part = min(self._chunk, self._size - sent)
            sent += part
            yield b"x" * part


def test_real_run_fills_the_bar_once_across_models_and_their_files(tmp_path: Path) -> None:
    gguf = BootstrapModelId.SIDECAR_QWEN17
    whisper = BootstrapModelId.WHISPER_SMALL
    whisper_sizes = {"model.bin": 1600}
    for name in BUNDLED_WHISPER_WEIGHT_FILES:
        whisper_sizes.setdefault(name, 100)
    sizes = {BOOTSTRAP_MODELS[gguf].hf_filename: 6000, **whisper_sizes}
    weights = {gguf: 6000, whisper: sum(whisper_sizes.values())}
    total = sum(weights.values())

    def fake_get(url: str, **_kwargs: object) -> _FakeResponse:
        return _FakeResponse(sizes[url.rsplit("/", 1)[-1]])

    seen: list[float] = []
    with patch.object(bootstrap_download.requests, "get", side_effect=fake_get), patch(
        "core.bootstrap_download.estimated_download_bytes", side_effect=lambda mid: weights[mid]
    ), patch(
        "core.bootstrap_download.resolve_model_destination",
        return_value=tmp_path / "llm" / BOOTSTRAP_MODELS[gguf].hf_filename,
    ), patch("core.bootstrap_download.model_is_present", return_value=False), patch(
        "core.bootstrap_download.bundled_whisper_dir", return_value=tmp_path / "stt"
    ), patch("core.stt_models.bundled_whisper_present", return_value=True):
        errors = download_bootstrap_models({gguf, whisper}, lambda *_a: None, on_overall=seen.append)

    assert errors == []
    assert _non_decreasing(seen)
    assert seen[-1] == 1.0
    first_share = weights[gguf] / total
    assert any(v == pytest.approx(first_share) for v in seen)
    assert any(first_share < v < 1.0 for v in seen), "Whisper's files moved the bar on"
    assert any(0 < v < first_share for v in seen), "the first model moved the bar while it downloaded"


def test_without_on_overall_the_run_reports_nothing_extra(tmp_path: Path) -> None:
    gguf = BootstrapModelId.SIDECAR_QWEN05
    with patch.object(
        bootstrap_download.requests, "get", side_effect=lambda *_a, **_k: _FakeResponse(300)
    ), patch(
        "core.bootstrap_download.resolve_model_destination",
        return_value=tmp_path / BOOTSTRAP_MODELS[gguf].hf_filename,
    ), patch("core.bootstrap_download.estimated_download_bytes") as estimate:
        assert download_bootstrap_models({gguf}, lambda *_a: None) == []
    estimate.assert_not_called()
    assert bootstrap_download._byte_meter.get() is None


def test_mock_run_is_weighted_by_catalogue_size() -> None:
    small = BootstrapModelId.KOKORO_TTS
    large = BootstrapModelId.SIDECAR_QWEN17
    sizes = {mid: BOOTSTRAP_MODELS[mid].size_bytes for mid in (small, large)}
    seen: list[float] = []
    with patch("core.bootstrap_download.time.sleep"):
        simulate_bootstrap_downloads(
            {small, large},
            lambda *_a: None,
            speed_multiplier=10.0,
            on_overall=seen.append,
        )
    assert _non_decreasing(seen)
    assert seen[-1] == 1.0
    # Catalogue order puts the 1.4 GB sidecar first; Kokoro then adds its own share.
    first_share = sizes[large] / sum(sizes.values())
    assert any(v == pytest.approx(first_share) for v in seen)
    assert any(first_share < v < 1.0 for v in seen)
