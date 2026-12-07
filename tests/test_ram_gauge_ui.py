"""Sidebar and Telemetry RAM figures count model weights held in the file cache."""

from __future__ import annotations

from collections import namedtuple
from unittest.mock import patch

GIB = 1024**3
_VM = namedtuple("_VM", "total available")


def test_sidebar_ram_counts_model_weights(main_window) -> None:
    vm = _VM(total=28_490_496 * 1024, available=int(3.3 * GIB))
    with patch("psutil.virtual_memory", return_value=vm), patch(
        "core.model_memory_fit.file_cache_counts_as_available", return_value=True
    ), patch.object(
        main_window._native_engine, "file_backed_weight_bytes", return_value=int(4.34 * GIB)
    ), patch.object(main_window, "_sidecar_worker", None):
        main_window._update_mini_telemetry()
    assert main_window.side_ram_lbl.text() == "RAM 100%"
    tip = main_window.side_ram_lbl.toolTip()
    assert "Includes 4.3 GB of model weights" in tip
    assert "system monitors show 88%" in tip
    if main_window._telemetry_view is not None:
        assert main_window._telemetry_view.live_ram_lbl.text() == "RAM: 100%"
        assert "Includes 4.3 GB" in main_window._telemetry_view.live_ram_lbl.toolTip()


def test_sidebar_ram_matches_system_without_file_backed_weights(main_window) -> None:
    vm = _VM(total=28_490_496 * 1024, available=28_490_496 * 1024 // 2)
    with patch("psutil.virtual_memory", return_value=vm), patch.object(
        main_window._native_engine, "file_backed_weight_bytes", return_value=0
    ), patch.object(main_window, "_sidecar_worker", None):
        main_window._update_mini_telemetry()
    assert main_window.side_ram_lbl.text() == "RAM 50%"
    assert main_window.side_ram_lbl.toolTip() == ""


class _Engine:
    def file_backed_weight_bytes(self) -> int:
        return int(4.34 * GIB)


def test_telemetry_view_ram_counts_model_weights(main_window) -> None:
    from ui.views.telemetry_view import TelemetryView

    workers = dict(main_window.workers)
    workers["sidecar_worker"] = None
    view = TelemetryView(workers, None, native_engine=_Engine())
    vm = _VM(total=28_490_496 * 1024, available=int(3.3 * GIB))
    try:
        with patch("psutil.virtual_memory", return_value=vm), patch(
            "core.model_memory_fit.file_cache_counts_as_available", return_value=True
        ):
            view._refresh_hardware()
        assert view.live_ram_lbl.text() == "RAM: 100%"
        assert view.ram_data[-1] == 100
        tip = view.live_ram_lbl.toolTip()
        assert tip.startswith("System memory currently in use, including loaded models' weights.")
        assert "system monitors show 88%" in tip
        view.set_ram_tooltip_detail("")
        assert view.live_ram_lbl.toolTip() == (
            "System memory currently in use, including loaded models' weights."
        )
    finally:
        view.deleteLater()
