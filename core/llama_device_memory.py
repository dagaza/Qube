"""GPU memory as llama.cpp reports it, whatever the GPU's brand or operating system.

llama-cpp-python has no function for this, but the llama.cpp libraries it ships do
(``ggml_backend_dev_memory``). With Vulkan the figure comes from the driver's memory
budget, so it counts what other apps use; a driver without one reports all memory as free.
Checked on 2026-12-23 against Linux's own figures for an AMD APU: equal, idle and loaded.
"""

from __future__ import annotations

import ctypes
import logging
import sys
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger("Qube.LlamaDeviceMemory")

# enum ggml_backend_dev_type
_TYPE_GPU = 1
_TYPE_INTEGRATED_GPU = 2
_MAX_DEVICES = 64


@dataclass(frozen=True)
class LlamaGpuMemory:
    free_bytes: int
    total_bytes: int
    integrated: bool


def _load_libraries() -> tuple[Any, Any]:
    """llama.cpp's device list and device functions (already loaded by ``llama_cpp``)."""
    from core.llama_cpp_import import get_llama_class, llama_cpp_lib_dir

    lib_dir = llama_cpp_lib_dir()
    if get_llama_class() is None or lib_dir is None:
        raise RuntimeError("llama_cpp is not available")
    from llama_cpp._ctypes_extensions import load_shared_library

    registry = load_shared_library("ggml", lib_dir)
    base = load_shared_library("ggml-base", lib_dir)
    size_p = ctypes.POINTER(ctypes.c_size_t)
    registry.ggml_backend_dev_count.restype = ctypes.c_size_t
    registry.ggml_backend_dev_count.argtypes = []
    registry.ggml_backend_dev_get.restype = ctypes.c_void_p
    registry.ggml_backend_dev_get.argtypes = [ctypes.c_size_t]
    base.ggml_backend_dev_type.restype = ctypes.c_int
    base.ggml_backend_dev_type.argtypes = [ctypes.c_void_p]
    base.ggml_backend_dev_memory.restype = None
    base.ggml_backend_dev_memory.argtypes = [ctypes.c_void_p, size_p, size_p]
    return registry, base


def read_llama_gpu_memory() -> Optional[LlamaGpuMemory]:
    """Memory of the GPU(s) llama.cpp would use, or None when it reports none.

    As llama.cpp does by default: every graphics card, or else the integrated GPU.
    """
    try:
        registry, base = _load_libraries()
        cards: list[tuple[int, int]] = []
        integrated: list[tuple[int, int]] = []
        for i in range(min(int(registry.ggml_backend_dev_count()), _MAX_DEVICES)):
            device = registry.ggml_backend_dev_get(i)
            kind = int(base.ggml_backend_dev_type(device))
            if kind not in (_TYPE_GPU, _TYPE_INTEGRATED_GPU):
                continue
            free, total = ctypes.c_size_t(0), ctypes.c_size_t(0)
            base.ggml_backend_dev_memory(device, ctypes.byref(free), ctypes.byref(total))
            if total.value <= 1:  # not reported
                continue
            found = cards if kind == _TYPE_GPU else integrated
            # A budget below current use can wrap around to a huge number.
            found.append((free.value if free.value <= total.value else 0, total.value))
    except Exception as e:
        logger.debug("llama.cpp GPU memory unavailable: %s", e)
        return None
    if cards:
        return LlamaGpuMemory(sum(c[0] for c in cards), sum(c[1] for c in cards), False)
    if integrated:
        return LlamaGpuMemory(integrated[0][0], integrated[0][1], True)
    return None


def ram_set_aside_for_gpu_bytes() -> Optional[int]:
    """RAM the firmware keeps for an integrated GPU, which the system doesn't count as RAM.

    None when unknown. Windows only: installed memory minus the memory Windows can use.
    """
    if sys.platform != "win32":
        return None
    try:
        import psutil

        installed_kb = ctypes.c_ulonglong(0)
        ok = ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(  # type: ignore[attr-defined]
            ctypes.byref(installed_kb)
        )
        if not ok:
            return None
        return max(0, int(installed_kb.value) * 1024 - int(psutil.virtual_memory().total))
    except Exception as e:
        logger.debug("installed memory unavailable: %s", e)
        return None
