"""GPU layers are lowered before a load when the model doesn't fit in GPU memory."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import struct
import sys
from unittest.mock import patch

import pytest

from core import gpu_layers_cap, gpu_offload_fit, llama_device_memory
from core.gguf_memory_shape import GgufMemoryShape, gguf_total_bytes, read_gguf_memory_shape
from core.gpu_offload_fit import (
    GIB,
    GpuMemoryFree,
    GpuLoadFit,
    GpuOffloadReduction,
    cpu_ctx_that_fits,
    fit_gpu_load,
    plan_gpu_layers,
)
from core.notification_types import NotificationSeverity, native_gpu_offload_reduced_event


def _load_engine_module():
    """Load the engine file on its own; tests/test_model_memory_fit.py says why."""
    name = "native_llama_engine_gpu_offload_fit_test"
    if name in sys.modules:
        return sys.modules[name]
    path = pathlib.Path(__file__).resolve().parents[1] / "workers" / "native_llama_engine.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


engine_mod = _load_engine_module()

GEMMA_26B_BYTES = 16_947_541_728
GEMMA_26B = GgufMemoryShape(n_layers=30, kv_bytes_per_token=225_280)
QWEN_9B_BYTES = 7_458_301_152
QWEN_9B = GgufMemoryShape(n_layers=32, kv_bytes_per_token=32_768)


# Sizes the test files report. Files that large would fill the disk: Windows allocates what Linux leaves sparse.
_REPORTED_SIZES: dict[str, int] = {}


@pytest.fixture(autouse=True)
def _reported_sizes(monkeypatch):
    real = os.path.getsize
    monkeypatch.setattr(os.path, "getsize", lambda path: _REPORTED_SIZES.get(str(path)) or real(path))
    yield
    _REPORTED_SIZES.clear()


def _string(text: str) -> bytes:
    raw = text.encode()
    return struct.pack("<Q", len(raw)) + raw


def _value(value) -> bytes:
    if isinstance(value, str):
        return struct.pack("<I", 8) + _string(value)
    if isinstance(value, list):
        if isinstance(value[0], bool):
            return struct.pack("<IIQ", 9, 7, len(value)) + bytes(value)
        return struct.pack("<IIQ", 9, 4, len(value)) + struct.pack(f"<{len(value)}I", *value)
    return struct.pack("<II", 4, value)


def _gguf(path, keys: dict, *, size: int = 0) -> str:
    body = b"GGUF" + struct.pack("<IQQ", 3, 0, len(keys))
    for key, value in keys.items():
        body += _string(key) + _value(value)
    with open(path, "wb") as f:
        f.write(body)
    if size:
        _REPORTED_SIZES[str(path)] = size
    return str(path)


def _gemma_file(tmp_path) -> str:
    return _gguf(
        tmp_path / "gemma.gguf",
        {
            "general.architecture": "gemma4",
            "gemma4.block_count": 30,
            "gemma4.embedding_length": 2816,
            "gemma4.attention.head_count": 16,
            "gemma4.attention.head_count_kv": [8, 8, 8, 8, 8, 2] * 5,
            "gemma4.attention.key_length": 512,
            "gemma4.attention.value_length": 512,
            "gemma4.attention.sliding_window_pattern": [True] * 5 + [False]
            + ([True] * 5 + [False]) * 4,
            "gemma4.attention.key_length_swa": 256,
            "gemma4.attention.value_length_swa": 256,
            "tokenizer.ggml.model": "gemma4",
        },
        size=GEMMA_26B_BYTES,
    )


# --- GGUF header -----------------------------------------------------------------------


def test_shape_counts_sliding_window_layers_with_their_own_heads(tmp_path) -> None:
    assert read_gguf_memory_shape(_gemma_file(tmp_path)) == GEMMA_26B


def test_shape_derives_head_size_from_the_embedding(tmp_path) -> None:
    path = _gguf(
        tmp_path / "phi.gguf",
        {
            "general.architecture": "phi3",
            "phi3.embedding_length": 3072,
            "phi3.block_count": 32,
            "phi3.attention.head_count": 24,
            "phi3.attention.head_count_kv": 8,
        },
    )
    assert read_gguf_memory_shape(path) == GgufMemoryShape(32, 131_072)


@pytest.mark.parametrize(
    ("extra", "cached_layers"),
    [({"m.full_attention_interval": 4}, 8), ({"m.attention.shared_kv_layers": 12}, 20)],
)
def test_shape_counts_only_layers_with_a_cache(tmp_path, extra, cached_layers) -> None:
    path = _gguf(
        tmp_path / "m.gguf",
        {
            "general.architecture": "m",
            "m.block_count": 32,
            "m.attention.head_count": 16,
            "m.attention.head_count_kv": 4,
            "m.attention.key_length": 256,
            "m.attention.value_length": 256,
            **extra,
        },
    )
    shape = read_gguf_memory_shape(path)
    assert shape is not None
    assert shape.kv_bytes_per_token == cached_layers * 4 * 512 * 2


@pytest.mark.parametrize(
    "content",
    [b"", b"not a model", b"GGUF", b"GGUF" + struct.pack("<IQQ", 3, 0, 5) + b"\xff" * 64],
)
def test_unreadable_header_gives_no_shape(tmp_path, content) -> None:
    path = tmp_path / "bad.gguf"
    path.write_bytes(content)
    assert read_gguf_memory_shape(str(path)) is None


def test_total_size_adds_up_shards(tmp_path) -> None:
    for i, size in ((1, 100), (2, 40)):
        (tmp_path / f"big-0000{i}-of-00002.gguf").write_bytes(b"x" * size)
    first = str(tmp_path / "big-00001-of-00002.gguf")
    assert gguf_total_bytes(first) == 140
    (tmp_path / "big-00002-of-00002.gguf").unlink()
    assert gguf_total_bytes(first) == 0


# --- plan ------------------------------------------------------------------------------


def _plan(memory: GpuMemoryFree, *, requested=54, n_ctx=2048, big=True) -> int:
    layers, _needed = plan_gpu_layers(
        requested=requested,
        n_ctx=n_ctx,
        model_bytes=GEMMA_26B_BYTES if big else QWEN_9B_BYTES,
        shape=GEMMA_26B if big else QWEN_9B,
        memory=memory,
    )
    return layers


def test_the_crash_of_2026_12_23_goes_to_the_cpu() -> None:
    # 4 GB of its own + 13.6 GB shared, 0.7 GB of it used by the desktop.
    assert _plan(GpuMemoryFree(int(16.85 * GIB), unified=True)) == 0


def test_a_model_that_fits_shared_memory_keeps_its_layers() -> None:
    assert _plan(GpuMemoryFree(int(16.85 * GIB), unified=True), n_ctx=10_235, big=False) == 54


def test_a_chosen_split_that_fits_is_kept() -> None:
    assert _plan(GpuMemoryFree(int(16.85 * GIB), unified=True), requested=16) == 16


def test_dedicated_gpu_gets_as_many_layers_as_fit() -> None:
    layers = _plan(GpuMemoryFree(12 * GIB, unified=False))
    assert 0 < layers < 30
    per_layer = (GEMMA_26B_BYTES + GEMMA_26B.kv_bytes_per_token * 2048) / 30
    assert layers * per_layer + gpu_offload_fit.COMPUTE_BUFFER_BYTES < 12 * GIB


def test_dedicated_gpu_leaves_a_large_context_to_the_load_retries() -> None:
    # Weights fit, the full context doesn't: the load itself retries with a smaller one.
    assert _plan(GpuMemoryFree(8 * GIB, unified=False), n_ctx=131_072, big=False) == 54


def test_dedicated_gpu_without_room_uses_the_cpu() -> None:
    assert _plan(GpuMemoryFree(GIB // 4, unified=False)) == 0


# --- free memory -----------------------------------------------------------------------


def _read_with(kind: str, gpu, *, platform: str = "win32", own=None, available=64 * GIB):
    with patch.object(gpu_layers_cap, "detect_gpu_vram_bytes"), patch.object(
        gpu_layers_cap, "gpu_memory_kind", return_value=kind
    ), patch.object(
        gpu_layers_cap, "nvidia_free_vram_bytes", return_value=None
    ), patch.object(llama_device_memory, "read_llama_gpu_memory", return_value=gpu), patch.object(
        llama_device_memory, "ram_set_aside_for_gpu_bytes", return_value=own
    ), patch.object(gpu_offload_fit.sys, "platform", platform), patch(
        "core.model_memory_fit.available_memory_bytes", return_value=available
    ):
        return gpu_offload_fit.read_free_gpu_memory()


def _llama_gpu(free: int, *, integrated: bool):
    return llama_device_memory.LlamaGpuMemory(free * GIB, 64 * GIB, integrated)


def test_loads_as_requested_where_nothing_reports_free_memory(tmp_path) -> None:
    assert _read_with("none", None) is None
    with patch.object(gpu_offload_fit, "read_free_gpu_memory", return_value=None):
        fit = fit_gpu_load(_gemma_file(tmp_path), requested=54, n_ctx=2048)
    assert fit == GpuLoadFit(54, 2048)


@pytest.mark.parametrize("kind", ["none", "nvidia"])
def test_llama_cpp_reports_cards_qube_cannot_read_itself(kind) -> None:
    card = _llama_gpu(10, integrated=False)
    assert _read_with(kind, card) == GpuMemoryFree(10 * GIB, unified=False)


def test_integrated_gpu_on_linux_is_limited_by_free_ram() -> None:
    got = _read_with("none", _llama_gpu(12, integrated=True), platform="linux", available=9 * GIB)
    assert got == GpuMemoryFree(8 * GIB, unified=True)


def test_integrated_gpu_on_windows_counts_memory_set_aside_for_it() -> None:
    gpu = _llama_gpu(80, integrated=True)  # 96 GB set aside, little RAM left for Windows
    assert _read_with("none", gpu, own=96 * GIB, available=9 * GIB).free_bytes == 80 * GIB
    assert _read_with("none", gpu, own=GIB, available=9 * GIB).free_bytes == 9 * GIB
    assert _read_with("none", gpu, own=None, available=9 * GIB).free_bytes == 80 * GIB


def test_apple_is_logged_but_loads_as_requested(tmp_path, caplog) -> None:
    memory = _read_with("apple_unified", _llama_gpu(10, integrated=False))
    assert memory == GpuMemoryFree(10 * GIB, unified=True, enforced=False)
    naps: list[float] = []
    with patch.object(gpu_offload_fit, "read_free_gpu_memory", return_value=memory):
        with caplog.at_level("INFO", logger="Qube.GpuOffloadFit"):
            fit = fit_gpu_load(
                _gemma_file(tmp_path), requested=54, n_ctx=8192, after_unload=True, sleep=naps.append
            )
    assert fit == GpuLoadFit(54, 8192) and naps == []
    assert "not applied on this system" in caplog.text


def test_shared_memory_gets_a_smaller_context_before_the_cpu(tmp_path) -> None:
    path = _gemma_file(tmp_path)
    with patch.object(
        gpu_offload_fit, "read_free_gpu_memory", return_value=GpuMemoryFree(int(18.5 * GIB), True)
    ):
        assert fit_gpu_load(path, requested=54, n_ctx=32_000) == GpuLoadFit(54, 4096)
        assert fit_gpu_load(path, requested=54, n_ctx=3000) == GpuLoadFit(54, 3000)


# --- llama.cpp's figures ---------------------------------------------------------------


class _Fn:
    def __init__(self, call) -> None:
        self._call = call

    def __call__(self, *args):
        return self._call(*args)


def _fake_libraries(devices):
    """``devices``: (type, free, total) as ggml reports them."""

    class Registry:
        ggml_backend_dev_count = _Fn(lambda: len(devices))
        ggml_backend_dev_get = _Fn(lambda i: i)

    def memory(i, free, total) -> None:
        free._obj.value, total._obj.value = devices[i][1:]

    class Base:
        ggml_backend_dev_type = _Fn(lambda i: devices[i][0])
        ggml_backend_dev_memory = _Fn(memory)

    return patch.object(llama_device_memory, "_load_libraries", return_value=(Registry, Base))


@pytest.mark.parametrize(
    ("devices", "expected"),
    [
        ([(2, 5, 16), (0, 32, 32)], (5, 16, True)),
        ([(1, 7, 8), (1, 10, 12), (2, 5, 16), (0, 32, 32)], (17, 20, False)),
        ([(1, 2**64 - 100, 8)], (0, 8, False)),
        ([(1, 1, 1), (0, 32, 32), (3, 32, 32)], None),
        ([], None),
    ],
)
def test_uses_the_gpus_llama_cpp_would_use(devices, expected) -> None:
    with _fake_libraries(devices):
        got = llama_device_memory.read_llama_gpu_memory()
    assert (got and (got.free_bytes, got.total_bytes, got.integrated)) == expected


def test_no_figures_when_the_library_has_no_such_function() -> None:
    with patch.object(llama_device_memory, "_load_libraries", side_effect=AttributeError("gone")):
        assert llama_device_memory.read_llama_gpu_memory() is None


def test_installed_llama_cpp_still_has_the_functions() -> None:
    pytest.importorskip("llama_cpp")
    try:
        registry, _base = llama_device_memory._load_libraries()
    except RuntimeError:
        pytest.skip("llama_cpp not usable here")
    assert registry.ggml_backend_dev_count() >= 1  # the CPU is a device too
    llama_device_memory.read_llama_gpu_memory()


def test_shared_memory_is_limited_by_free_ram() -> None:
    with patch.object(gpu_layers_cap, "detect_gpu_vram_bytes"), patch.object(
        gpu_layers_cap, "gpu_memory_kind", return_value="amd_unified"
    ), patch.object(
        gpu_layers_cap, "amdgpu_free_bytes", return_value=(3 * GIB, 13 * GIB)
    ), patch("core.model_memory_fit.available_memory_bytes", return_value=6 * GIB):
        assert gpu_offload_fit.read_free_gpu_memory() == GpuMemoryFree(8 * GIB, unified=True)


def test_amdgpu_free_memory_from_sysfs(tmp_path, monkeypatch) -> None:
    def card(name: str, *values: int) -> str:
        folder = tmp_path / name
        folder.mkdir()
        for key, value in zip(("vram_total", "vram_used", "gtt_total", "gtt_used"), values):
            (folder / f"mem_info_{key}").write_text(f"{value * GIB}\n")
        return str(folder / "mem_info_vram_total")

    apu = card("apu", 4, 1, 14, 2)
    monkeypatch.setattr(gpu_layers_cap.sys, "platform", "linux")
    monkeypatch.setattr(gpu_layers_cap.glob, "glob", lambda _p: [apu])
    assert gpu_layers_cap.amdgpu_free_bytes(unified=True) == (3 * GIB, 12 * GIB)
    cards = [apu, card("a", 16, 1, 8, 0), card("b", 16, 2, 8, 0)]
    monkeypatch.setattr(gpu_layers_cap.glob, "glob", lambda _p: cards)
    assert gpu_layers_cap.amdgpu_free_bytes(unified=False) == (29 * GIB, 0)
    monkeypatch.setattr(gpu_layers_cap.glob, "glob", lambda _p: [])
    assert gpu_layers_cap.amdgpu_free_bytes(unified=True) is None


def test_waits_for_the_previous_model_to_be_freed(tmp_path) -> None:
    path = _gemma_file(tmp_path)
    low, high = GpuMemoryFree(9 * GIB, True), GpuMemoryFree(24 * GIB, True)
    naps: list[float] = []
    with patch.object(gpu_offload_fit, "read_free_gpu_memory", side_effect=[low, low, high]):
        fit = fit_gpu_load(path, requested=54, n_ctx=2048, after_unload=True, sleep=naps.append)
    assert fit == GpuLoadFit(54, 2048)
    assert len(naps) == 2
    with patch.object(gpu_offload_fit, "read_free_gpu_memory", return_value=low):
        reduced = fit_gpu_load(path, requested=54, n_ctx=2048, sleep=naps.append).reduction
    assert len(naps) == 2  # nothing was unloaded, so no wait
    assert reduced is not None and reduced.n_gpu_layers == 0


def test_a_failing_check_loads_as_requested(tmp_path) -> None:
    with patch.object(gpu_offload_fit, "read_free_gpu_memory", side_effect=OSError("gone")):
        fit = fit_gpu_load(_gemma_file(tmp_path), requested=54, n_ctx=2048)
    assert fit == GpuLoadFit(54, 2048)


def test_cpu_context_fits_next_to_the_weights(tmp_path) -> None:
    path = _gemma_file(tmp_path)
    for available, expected in ((64, 32_000), (10, 2048)):
        with patch(
            "core.model_memory_fit.available_memory_bytes", return_value=available * GIB
        ):
            assert cpu_ctx_that_fits(path, requested=32_000) == expected
    with patch("core.model_memory_fit.available_memory_bytes", return_value=20 * GIB):
        ctx = cpu_ctx_that_fits(path, requested=32_000)
    assert 2048 < ctx < 32_000
    assert GEMMA_26B_BYTES + ctx * GEMMA_26B.kv_bytes_per_token < 19 * GIB


# --- toast -----------------------------------------------------------------------------


def _reduction(n_gpu_layers: int = 0, *, unified: bool = True) -> GpuOffloadReduction:
    return GpuOffloadReduction(
        model_name="gemma.gguf",
        n_layers=30,
        requested_gpu_layers=30,
        n_gpu_layers=n_gpu_layers,
        needed_bytes=int(17.7 * GIB),
        free_bytes=int(16.9 * GIB),
        unified=unified,
    )


def test_toast_says_what_happened_and_what_helps() -> None:
    event = native_gpu_offload_reduced_event(_reduction())
    assert event.title == "Model loaded on the CPU"
    assert "needs about 17.7 GB" in event.body and "only 16.9 GB is free" in event.body
    assert event.severity == NotificationSeverity.WARNING
    assert event.action_id == "open_settings_section:ai.models"
    partial = native_gpu_offload_reduced_event(_reduction(20, unified=False))
    assert partial.title == "Model loaded partly on the GPU"
    assert "20 of its 30 layers" in partial.body


# --- engine ----------------------------------------------------------------------------


class _Llama:
    """Stand-in model. No ``model`` handle, so nothing is asked of the real llama.cpp."""

    loaded_with: dict = {}

    def __init__(self, **kwargs) -> None:
        type(self).loaded_with = kwargs

    def n_ctx(self) -> int:
        return int(self.loaded_with["n_ctx"])


def _load(path: str, reduction, *, gpu_build: bool = True, n_ctx: int = 32_000):
    engine = engine_mod.NativeLlamaEngine()
    fit = GpuLoadFit(reduction.n_gpu_layers if reduction else 54, n_ctx, reduction)
    seen, finished = [], []
    engine.gpu_offload_reduced.connect(seen.append)
    engine.load_finished.connect(lambda ok, msg: finished.append(ok))
    with patch.object(engine_mod, "get_llama_class", return_value=_Llama), patch.object(
        engine_mod, "get_build_snapshot", return_value={"supports_gpu_offload": gpu_build}
    ), patch.object(
        engine_mod, "fit_gpu_load", return_value=fit
    ) as check, patch.object(
        engine_mod, "cpu_ctx_that_fits", return_value=11_264
    ), patch.object(engine_mod, "upsert_profile_from_loaded_model"), patch(
        "core.native_context_cap.is_unified_gpu_memory", return_value=False
    ):
        engine._do_load({"path": path, "n_gpu_layers": 54, "n_ctx": 32_000, "n_threads": 2})
    return engine, _Llama.loaded_with, seen, finished, check


def test_engine_loads_on_the_cpu_when_the_gpu_has_no_room(tmp_path) -> None:
    engine, kwargs, seen, finished, _check = _load(_gemma_file(tmp_path), _reduction())
    assert (kwargs["n_gpu_layers"], kwargs["n_ctx"]) == (0, 11_264)
    assert finished == [True]
    assert seen == [_reduction()]
    assert engine._n_gpu_layers == 0
    assert engine._gpu_offload_inactive_reason is None  # not reported as a broken GPU setup


def test_engine_reports_the_cpu_fallback_when_lowered_layers_fail_too(tmp_path) -> None:
    def refuse_gpu(self, **kwargs) -> None:
        if kwargs["n_gpu_layers"]:
            raise RuntimeError("failed to allocate")
        _Llama.loaded_with = kwargs

    with patch.object(_Llama, "__init__", refuse_gpu):
        engine, kwargs, seen, finished, _check = _load(
            _gemma_file(tmp_path), _reduction(20, unified=False)
        )
    assert kwargs["n_gpu_layers"] == 0
    assert finished == [True] and seen == []
    assert engine._load_fallback_label.startswith("cpu")


def test_engine_loads_as_requested_when_it_fits(tmp_path) -> None:
    _engine, kwargs, seen, finished, _check = _load(_gemma_file(tmp_path), None)
    assert (kwargs["n_gpu_layers"], kwargs["n_ctx"]) == (54, 32_000)
    assert finished == [True] and seen == []


def test_engine_uses_the_smaller_context(tmp_path) -> None:
    _engine, kwargs, seen, _finished, _check = _load(_gemma_file(tmp_path), None, n_ctx=8192)
    assert (kwargs["n_gpu_layers"], kwargs["n_ctx"]) == (54, 8192)
    assert seen == []


def test_engine_skips_the_check_without_gpu_support(tmp_path) -> None:
    _engine, kwargs, _seen, _finished, check = _load(
        _gemma_file(tmp_path), _reduction(), gpu_build=False
    )
    check.assert_not_called()
    assert kwargs["n_gpu_layers"] == 54
