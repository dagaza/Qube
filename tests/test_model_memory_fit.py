"""Memory-fit warnings: model weights that don't fit in free memory are read from disk."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import pytest

from core.model_memory_fit import (
    GIB,
    ModelMemoryPressure,
    _parse_proc_io_read_bytes,
    estimate_file_backed_weight_bytes,
    job_reads_show_paging,
    RamGauge,
    load_fit_at_risk,
    loaded_models_file_backed_bytes,
    process_disk_read_bytes,
    ram_gauge,
    ram_gauge_tooltip,
)
from core.notification_types import NotificationSeverity, native_model_memory_pressure_event


def _load_engine_module():
    """Load the engine file on its own, as tests/test_native_prompt_contract_runtime.py does.

    Importing ``workers`` runs ``workers/__init__``, which pulls in pyarrow (through
    openwakeword); several test modules put a mock pyarrow in ``sys.modules`` when the
    real one isn't loaded yet, so the package import fails in some test orders.
    """
    name = "native_llama_engine_memory_fit_test"
    if name in sys.modules:
        return sys.modules[name]
    path = pathlib.Path(__file__).resolve().parents[1] / "workers" / "native_llama_engine.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_ENGINE_MOD = _load_engine_module()

# A Qwen3.5-9B Q6_K file: 7.46 GB, 32 layers.
MODEL_BYTES = 7_458_301_152


# --- estimate_file_backed_weight_bytes -------------------------------------------------


def test_partial_offload_keeps_cpu_layers_in_file_cache() -> None:
    got = estimate_file_backed_weight_bytes(
        model_file_bytes=MODEL_BYTES, n_layers=32, n_gpu_layers=12
    )
    assert got == int(MODEL_BYTES * 20 / 32)
    assert 4.3 * GIB < got < 4.4 * GIB


def test_cpu_only_keeps_whole_file() -> None:
    assert (
        estimate_file_backed_weight_bytes(model_file_bytes=MODEL_BYTES, n_layers=32, n_gpu_layers=0)
        == MODEL_BYTES
    )


@pytest.mark.parametrize("gpu_layers", [32, 54, 99, -1])
def test_full_offload_keeps_nothing_in_file_cache(gpu_layers: int) -> None:
    assert (
        estimate_file_backed_weight_bytes(
            model_file_bytes=MODEL_BYTES, n_layers=32, n_gpu_layers=gpu_layers
        )
        == 0
    )


def test_unknown_layer_count_with_gpu_layers_skips_the_check() -> None:
    assert (
        estimate_file_backed_weight_bytes(model_file_bytes=MODEL_BYTES, n_layers=None, n_gpu_layers=12)
        == 0
    )


def test_apple_silicon_keeps_whole_file_mapped_even_on_gpu() -> None:
    assert (
        estimate_file_backed_weight_bytes(
            model_file_bytes=MODEL_BYTES,
            n_layers=32,
            n_gpu_layers=99,
            weights_stay_mapped=True,
        )
        == MODEL_BYTES
    )


# --- load_fit_at_risk ------------------------------------------------------------------


def test_load_fit_flags_weights_larger_than_available() -> None:
    # 2026-12-07 report: 20 of 32 layers on the CPU, 3.2 GB available after load.
    weights = int(MODEL_BYTES * 20 / 32)
    assert load_fit_at_risk(file_backed_bytes=weights, available_bytes=int(3.2 * GIB))


def test_load_fit_flags_a_margin_below_one_gib() -> None:
    weights = 4 * GIB
    assert load_fit_at_risk(file_backed_bytes=weights, available_bytes=weights + GIB // 2)
    assert not load_fit_at_risk(file_backed_bytes=weights, available_bytes=weights + 2 * GIB)


def test_load_fit_ignores_full_offload() -> None:
    assert not load_fit_at_risk(file_backed_bytes=0, available_bytes=GIB // 4)


# --- job_reads_show_paging -------------------------------------------------------------


def test_reading_weights_many_times_over_is_paging() -> None:
    weights = int(MODEL_BYTES * 20 / 32)
    assert job_reads_show_paging(disk_read_bytes=40 * GIB, file_backed_bytes=weights)


def test_one_cold_pass_over_weights_is_not_paging() -> None:
    weights = int(MODEL_BYTES * 20 / 32)
    assert not job_reads_show_paging(disk_read_bytes=weights, file_backed_bytes=weights)


def test_small_file_backed_part_needs_the_floor() -> None:
    weights = GIB // 2
    assert not job_reads_show_paging(disk_read_bytes=int(1.5 * GIB), file_backed_bytes=weights)
    assert job_reads_show_paging(disk_read_bytes=3 * GIB, file_backed_bytes=weights)


def test_no_file_backed_weights_never_flags() -> None:
    assert not job_reads_show_paging(disk_read_bytes=100 * GIB, file_backed_bytes=0)


# --- disk read probe -------------------------------------------------------------------


def test_parse_proc_io_read_bytes() -> None:
    text = (
        "rchar: 123\nwchar: 45\nsyscr: 6\nsyscw: 7\n"
        "read_bytes: 4314955776\nwrite_bytes: 8192\ncancelled_write_bytes: 0\n"
    )
    assert _parse_proc_io_read_bytes(text) == 4_314_955_776
    assert _parse_proc_io_read_bytes("rchar: 1\n") is None


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc/self/io is Linux-only")
def test_process_disk_read_bytes_on_linux() -> None:
    got = process_disk_read_bytes()
    assert isinstance(got, int) and got >= 0


@pytest.mark.skipif(sys.platform != "win32", reason="Windows-only behaviour")
def test_process_disk_read_bytes_unsupported_on_windows() -> None:
    assert process_disk_read_bytes() is None


# --- toast -----------------------------------------------------------------------------


def _pressure(**overrides) -> ModelMemoryPressure:
    base = dict(
        kind="predicted",
        model_name="Qwen3.5-9B-Q6_K.gguf",
        file_backed_bytes=int(4.66 * GIB),
        available_bytes=int(3.2 * GIB),
        n_layers=32,
        n_gpu_layers=12,
    )
    base.update(overrides)
    return ModelMemoryPressure(**base)


def test_predicted_toast_names_weights_layers_and_free_memory() -> None:
    event = native_model_memory_pressure_event(_pressure())
    assert event.title == "Model may not fit in memory"
    assert "about 4.7 GB of its weights in system memory (20 of 32 layers on the CPU)" in event.body
    assert "only 3.2 GB is free" in event.body
    assert "raise GPU offload layers" not in event.body
    assert event.severity == NotificationSeverity.WARNING
    assert event.action_id == "open_settings_section:ai.models"
    assert event.rate_limit_key == "native_model_memory_pressure:predicted"


def test_observed_toast_reports_disk_reads_and_time() -> None:
    event = native_model_memory_pressure_event(
        _pressure(kind="observed", disk_read_bytes=int(41.2 * GIB), elapsed_s=302.0)
    )
    assert event.title == "Model is being read from disk"
    assert "Qube read 41.2 GB from disk in 5 min 2 s" in event.body
    assert event.rate_limit_key == "native_model_memory_pressure:observed"
    assert event.rate_limit_sec >= 600


def test_discrete_gpu_toast_suggests_more_gpu_layers() -> None:
    event = native_model_memory_pressure_event(_pressure(discrete_gpu=True))
    assert "raise GPU offload layers in Settings → AI & Models" in event.body


def test_apple_toast_omits_layer_split() -> None:
    event = native_model_memory_pressure_event(
        _pressure(weights_stay_mapped=True, n_gpu_layers=99, file_backed_bytes=MODEL_BYTES)
    )
    assert "layers on the CPU" not in event.body


# --- RAM gauge -------------------------------------------------------------------------

TOTAL_RAM = 28_490_496 * 1024  # 27.2 GiB usable


def test_gauge_adds_file_backed_weights_on_linux() -> None:
    # 2026-12-07: psutil said 88% while 4.3 GiB of weights sat in the file cache.
    g = ram_gauge(
        total_bytes=TOTAL_RAM,
        available_bytes=int(3.3 * GIB),
        model_file_backed_bytes=int(4.34 * GIB),
        counts_file_cache_as_available=True,
    )
    assert g.system_percent == 88
    assert g.needed_percent == 104
    assert g.percent == 100
    assert g.model_weights_bytes == int(4.34 * GIB)


def test_gauge_unchanged_where_os_counts_mapped_pages_as_used() -> None:
    g = ram_gauge(
        total_bytes=TOTAL_RAM,
        available_bytes=int(3.3 * GIB),
        model_file_backed_bytes=int(4.34 * GIB),
        counts_file_cache_as_available=False,
    )
    assert g.percent == g.system_percent == g.needed_percent == 88
    assert g.model_weights_bytes == 0
    assert ram_gauge_tooltip(g) == ""


def test_gauge_unchanged_without_file_backed_weights() -> None:
    g = ram_gauge(
        total_bytes=TOTAL_RAM,
        available_bytes=TOTAL_RAM // 2,
        model_file_backed_bytes=0,
        counts_file_cache_as_available=True,
    )
    assert g.percent == g.system_percent == 50
    assert ram_gauge_tooltip(g) == ""


def test_gauge_with_no_total_is_zero() -> None:
    assert ram_gauge(
        total_bytes=0,
        available_bytes=0,
        model_file_backed_bytes=GIB,
        counts_file_cache_as_available=True,
    ) == RamGauge(0, 0, 0, 0)


def test_tooltip_explains_the_difference_and_overcommit() -> None:
    over = RamGauge(percent=100, system_percent=88, model_weights_bytes=int(4.34 * GIB), needed_percent=104)
    tip = ram_gauge_tooltip(over)
    assert "Includes 4.3 GB of model weights" in tip
    assert "system monitors show 88%" in tip
    assert "need 104% of RAM" in tip
    fits = RamGauge(percent=70, system_percent=55, model_weights_bytes=4 * GIB, needed_percent=70)
    assert "need" not in ram_gauge_tooltip(fits)


class _FakeEngine:
    def __init__(self, n: int) -> None:
        self._n = n

    def file_backed_weight_bytes(self) -> int:
        return self._n


class _FakeSidecar:
    def __init__(self, path: str, loaded: bool) -> None:
        self.active_model_path = path
        self.model_loaded = loaded


def test_loaded_models_counts_native_and_loaded_sidecar(tmp_path) -> None:
    sidecar_file = tmp_path / "Qwen3-1.7B-Q6_K.gguf"
    with open(sidecar_file, "wb") as f:
        f.truncate(1_417_755_200)
    engine = _FakeEngine(4 * GIB)
    assert (
        loaded_models_file_backed_bytes(engine, _FakeSidecar(str(sidecar_file), True))
        == 4 * GIB + 1_417_755_200
    )
    assert loaded_models_file_backed_bytes(engine, _FakeSidecar(str(sidecar_file), False)) == 4 * GIB
    assert loaded_models_file_backed_bytes(engine, _FakeSidecar(str(tmp_path / "gone.gguf"), True)) == 4 * GIB
    assert loaded_models_file_backed_bytes(None, None) == 0


# --- engine hooks ----------------------------------------------------------------------


def _engine():
    engine = _ENGINE_MOD.NativeLlamaEngine()
    seen: list[ModelMemoryPressure] = []
    engine.memory_pressure_warning.connect(seen.append)
    return engine, seen


@contextmanager
def _probes(*, available: int, reads: list[int] | None = None):
    with ExitStack() as stack:
        stack.enter_context(
            patch.object(_ENGINE_MOD, "available_memory_bytes", return_value=available)
        )
        stack.enter_context(
            patch.object(_ENGINE_MOD, "discrete_gpu_detected", return_value=False)
        )
        stack.enter_context(patch.object(_ENGINE_MOD, "weights_stay_mapped", return_value=False))
        if reads is not None:
            stack.enter_context(
                patch.object(_ENGINE_MOD, "process_disk_read_bytes", side_effect=reads)
            )
        yield


def _sparse_file(path, size: int) -> str:
    with open(path, "wb") as f:
        f.truncate(size)  # no real bytes written
    return str(path)


def test_engine_load_check_predicts_paging(tmp_path) -> None:
    model = _sparse_file(tmp_path / "Qwen3.5-9B-Q6_K.gguf", MODEL_BYTES)
    engine, _seen = _engine()
    engine._inference_transparency_native = {"model_n_layers": 32}
    with _probes(available=int(3.2 * GIB)):
        pressure = engine._memory_fit_after_load(model, 12)
    assert pressure is not None
    assert pressure.kind == "predicted"
    assert pressure.file_backed_bytes == int(MODEL_BYTES * 20 / 32)
    assert pressure.n_gpu_layers == 12
    assert engine._file_backed_weight_bytes == pressure.file_backed_bytes


def test_engine_load_check_counts_inactive_offload_as_cpu(tmp_path) -> None:
    model = _sparse_file(tmp_path / "m.gguf", 4 * GIB)
    engine, _seen = _engine()
    engine._inference_transparency_native = {"model_n_layers": 32}
    engine._gpu_offload_inactive_reason = "vulkan_runtime_unavailable"
    with _probes(available=20 * GIB):
        pressure = engine._memory_fit_after_load(model, 32)
    assert pressure is None  # fits
    assert engine._file_backed_weight_bytes == 4 * GIB


def _run_job(engine, reads: list[int], *, op: str = "generate") -> None:
    cmd = {"op": op, "debug_caller": "chat", "_timing_meta": {}}
    with _probes(available=int(3 * GIB), reads=reads):
        engine._begin_active_job(cmd)
        engine._end_active_job(cmd)


def _loaded(engine) -> None:
    engine._file_backed_weight_bytes = int(4.66 * GIB)
    engine._memory_fit_context = {
        "model_name": "Qwen3.5-9B-Q6_K.gguf",
        "n_layers": 32,
        "n_gpu_layers": 12,
        "weights_stay_mapped": False,
        "discrete_gpu": False,
    }


def test_engine_job_warns_when_weights_are_read_again() -> None:
    engine, seen = _engine()
    _loaded(engine)
    _run_job(engine, [10 * GIB, 50 * GIB])
    assert len(seen) == 1
    assert seen[0].kind == "observed"
    assert seen[0].disk_read_bytes == 40 * GIB
    assert seen[0].available_bytes == int(3 * GIB)


def test_engine_job_quiet_when_reads_are_small() -> None:
    engine, seen = _engine()
    _loaded(engine)
    _run_job(engine, [10 * GIB, 10 * GIB + 200 * 1024**2])
    assert seen == []


def test_engine_job_not_tracked_with_full_offload() -> None:
    engine, seen = _engine()
    _loaded(engine)
    engine._file_backed_weight_bytes = 0
    _run_job(engine, [0, 100 * GIB])
    assert seen == []
    assert engine._job_disk_read_start is None


def test_engine_job_not_tracked_for_load_ops() -> None:
    engine, seen = _engine()
    _loaded(engine)
    _run_job(engine, [0, 100 * GIB], op="load")
    assert seen == []


def test_engine_exposes_file_backed_weight_bytes() -> None:
    engine, _seen = _engine()
    assert engine.file_backed_weight_bytes() == 0
    _loaded(engine)
    assert engine.file_backed_weight_bytes() == int(4.66 * GIB)
