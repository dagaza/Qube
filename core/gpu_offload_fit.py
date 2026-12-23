"""Check, before a load, that the GPU has room for the layers Settings asks for.

``max_safe_n_gpu_layers`` caps the slider without knowing the model, so for a large model
it can allow every layer when they don't fit. A load that doesn't fit can still succeed:
the AMD driver hands out memory it can't back until the GPU runs a job. The first reply
then fails inside llama.cpp with a C++ exception that Python can't catch, and Qube aborts
(2026-12-23: a 15.8 GB model on an APU whose GPU can reach 17.6 GB, desktop included).

So the engine compares the model with the GPU memory that is free now, and lowers the GPU
layers for this load when it doesn't fit. The setting itself isn't changed.

* Dedicated GPU memory (NVIDIA, AMD cards): as many layers as fit; the rest on the CPU.
* Memory shared with the system (AMD APUs): none. The layers would use the same RAM
  either way, and a GPU that runs out takes the desktop down with it.
* Apple Silicon, and GPUs whose free memory Qube can't read (AMD and Intel on Windows,
  Intel on Linux): not checked; the load goes ahead as before.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Callable, Optional

from core.gguf_memory_shape import GgufMemoryShape, gguf_total_bytes, read_gguf_memory_shape

logger = logging.getLogger("Qube.GpuOffloadFit")

GIB = 1024**3

# llama.cpp's working buffers on the GPU, about 0.5 GB with a 262k-token vocabulary.
COMPUTE_BUFFER_BYTES = GIB // 2
# Left free on a shared-memory GPU: the desktop and other apps draw from the same pool.
UNIFIED_RESERVE_BYTES = 1 * GIB
# Left free on a dedicated GPU, once layers have to be lowered anyway.
DISCRETE_RESERVE_BYTES = GIB // 4
# On a dedicated GPU a context that doesn't fit fails cleanly and the load retries with a
# smaller one, so lower layers only when they don't fit even with the smallest.
SMALLEST_RETRY_CTX = 2048
# Context cache per token when the header doesn't tell (as core.native_context_cap).
UNKNOWN_KV_BYTES_PER_TOKEN = 512 * 1024
MIN_CPU_CTX = 2048

# The driver may take a moment to free the previous model's memory.
_RECHECK_INTERVAL_S = 0.25
_RECHECKS_AFTER_UNLOAD = 8


@dataclass(frozen=True)
class GpuMemoryFree:
    free_bytes: int
    unified: bool


@dataclass(frozen=True)
class GpuOffloadReduction:
    """Fewer GPU layers than Settings asks for, and why (also the toast's payload)."""

    model_name: str
    n_layers: int
    requested_gpu_layers: int
    n_gpu_layers: int
    needed_bytes: int
    free_bytes: int
    unified: bool


def _needed_bytes(
    *, model_bytes: int, shape: GgufMemoryShape, gpu_layers: int, n_ctx: int
) -> int:
    layers = min(max(0, gpu_layers), shape.n_layers)
    share = (model_bytes + shape.kv_bytes_per_token * n_ctx) * layers // shape.n_layers
    return share + COMPUTE_BUFFER_BYTES


def plan_gpu_layers(
    *,
    requested: int,
    n_ctx: int,
    model_bytes: int,
    shape: GgufMemoryShape,
    memory: GpuMemoryFree,
) -> tuple[int, int]:
    """``(gpu_layers, needed_bytes)``: ``requested`` when it fits, else fewer layers."""
    check_ctx = n_ctx if memory.unified else min(n_ctx, SMALLEST_RETRY_CTX)
    needed = _needed_bytes(
        model_bytes=model_bytes, shape=shape, gpu_layers=requested, n_ctx=check_ctx
    )
    if memory.unified:
        needed += UNIFIED_RESERVE_BYTES
    if needed <= memory.free_bytes:
        return requested, needed
    if memory.unified:
        return 0, needed
    room = memory.free_bytes - COMPUTE_BUFFER_BYTES - DISCRETE_RESERVE_BYTES
    whole_model = model_bytes + shape.kv_bytes_per_token * n_ctx
    fitting = max(0, room) * shape.n_layers // max(1, whole_model)
    # Never the whole model here: it was just found not to fit.
    return min(fitting, shape.n_layers - 1, max(0, requested - 1)), needed


def read_free_gpu_memory() -> Optional[GpuMemoryFree]:
    """GPU memory free now, or None when this machine doesn't report it."""
    from core.gpu_layers_cap import (
        amdgpu_free_bytes,
        detect_gpu_vram_bytes,
        gpu_memory_kind,
        nvidia_free_vram_bytes,
    )
    from core.model_memory_fit import LOAD_FIT_MARGIN_BYTES, available_memory_bytes

    detect_gpu_vram_bytes()
    kind = gpu_memory_kind()
    if kind == "nvidia":
        free = nvidia_free_vram_bytes()
        return None if free is None else GpuMemoryFree(free, unified=False)
    if kind not in ("amd_discrete", "amd_unified"):
        return None
    unified = kind == "amd_unified"
    amd = amdgpu_free_bytes(unified=unified)
    if amd is None:
        return None
    vram, shared = amd
    if not unified:
        return GpuMemoryFree(vram, unified=False)
    # The shared part is ordinary RAM, so it can't be more than the system has left.
    available = available_memory_bytes()
    if available is not None:
        shared = min(shared, max(0, available - LOAD_FIT_MARGIN_BYTES))
    return GpuMemoryFree(vram + shared, unified=True)


def reduce_gpu_layers_to_fit(
    path: str,
    *,
    requested: int,
    n_ctx: int,
    after_unload: bool = False,
    sleep: Callable[[float], None] = time.sleep,
) -> Optional[GpuOffloadReduction]:
    """The lower layer count to load ``path`` with, or None to load as requested.

    ``after_unload``: a model was just freed; look again for up to 2 s before lowering.
    """
    if int(requested) <= 0:
        return None
    try:
        memory = read_free_gpu_memory()
        if memory is None:
            return None
        shape = read_gguf_memory_shape(path)
        model_bytes = gguf_total_bytes(path)
        if shape is None or model_bytes <= 0:
            return None

        def plan(mem: GpuMemoryFree) -> tuple[int, int]:
            return plan_gpu_layers(
                requested=int(requested),
                n_ctx=int(n_ctx),
                model_bytes=model_bytes,
                shape=shape,
                memory=mem,
            )

        layers, needed = plan(memory)
        rechecks = _RECHECKS_AFTER_UNLOAD if after_unload else 0
        while layers < requested and rechecks > 0:
            rechecks -= 1
            sleep(_RECHECK_INTERVAL_S)
            memory = read_free_gpu_memory() or memory
            layers, needed = plan(memory)
    except Exception as e:
        logger.warning("[GpuOffloadFit] check failed, loading as requested: %s", e)
        return None

    reduced = layers < requested
    logger.log(
        logging.WARNING if reduced else logging.INFO,
        "[GpuOffloadFit] requested=%s of %s layers, using %s "
        "(needs %.2f GB, free %.2f GB, shared_memory=%s, n_ctx=%s)",
        requested,
        shape.n_layers,
        layers,
        needed / GIB,
        memory.free_bytes / GIB,
        memory.unified,
        n_ctx,
    )
    if not reduced:
        return None
    return GpuOffloadReduction(
        model_name=os.path.basename(path),
        n_layers=shape.n_layers,
        requested_gpu_layers=min(int(requested), shape.n_layers),
        n_gpu_layers=layers,
        needed_bytes=needed,
        free_bytes=memory.free_bytes,
        unified=memory.unified,
    )


def cpu_ctx_that_fits(path: str, *, requested: int) -> int:
    """Context for a load moved to the CPU: what fits in RAM next to the weights."""
    from core.model_memory_fit import LOAD_FIT_MARGIN_BYTES, available_memory_bytes

    available = available_memory_bytes()
    if available is None:
        return requested
    shape = read_gguf_memory_shape(path)
    per_token = (shape.kv_bytes_per_token if shape else 0) or UNKNOWN_KV_BYTES_PER_TOKEN
    room = available - gguf_total_bytes(path) - COMPUTE_BUFFER_BYTES - LOAD_FIT_MARGIN_BYTES
    fitting = max(0, room) // per_token // 1024 * 1024
    return min(requested, max(MIN_CPU_CTX, int(fitting)))
