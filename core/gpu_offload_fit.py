"""Check, before a load, that the GPU has room for the layers Settings asks for.

``max_safe_n_gpu_layers`` caps the slider without knowing the model, so for a large model
it can allow every layer when they don't fit. A load that doesn't fit can still succeed:
the AMD driver hands out memory it can't back until the GPU runs a job. The first reply
then fails inside llama.cpp with a C++ exception that Python can't catch, and Qube aborts
(2026-12-23: a 15.8 GB model on an APU whose GPU can reach 17.6 GB, desktop included).

So the engine compares the model with the GPU memory that is free now, and lowers the GPU
layers for this load when it doesn't fit. The setting itself isn't changed.

* Dedicated GPU memory (NVIDIA, AMD cards): as many layers as fit; the rest on the CPU.
* Memory shared with the system (integrated GPUs): a smaller context first, as the load
  retries do, then no GPU layers. They would use the same RAM either way, and a GPU that
  runs out takes the desktop down with it.
* Apple Silicon: only logged. The figure is Apple's recommended limit, not a hard one, and
  a load over it hasn't been tested, so the load goes ahead as before.

Free memory comes from NVIDIA's library or Linux's amdgpu driver, and from llama.cpp for
every other GPU (AMD and Intel on Windows, Intel on Linux).
"""

from __future__ import annotations

import logging
import os
import sys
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
# Contexts to try on a shared-memory GPU before giving it up (as core.native_llama_load).
SMALLER_CTX_STEPS = (8192, 4096, 2048)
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
    enforced: bool = True  # False: log the result, but load as requested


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


@dataclass(frozen=True)
class GpuLoadFit:
    """What to load with. ``reduction`` is set when GPU layers were lowered."""

    n_gpu_layers: int
    n_ctx: int
    reduction: Optional[GpuOffloadReduction] = None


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


def _shared_with_system(free_bytes: int, *, own_bytes: Optional[int]) -> int:
    """Cap an integrated GPU's free memory at what the system has left.

    Its shared part is ordinary RAM. ``own_bytes`` is what the GPU has besides; when
    that's unknown the driver's figure is used as it is.
    """
    from core.model_memory_fit import LOAD_FIT_MARGIN_BYTES, available_memory_bytes

    available = available_memory_bytes()
    if available is None or own_bytes is None:
        return free_bytes
    return min(free_bytes, own_bytes + max(0, available - LOAD_FIT_MARGIN_BYTES))


def _free_memory_from_llama(kind: str) -> Optional[GpuMemoryFree]:
    from core.llama_device_memory import ram_set_aside_for_gpu_bytes, read_llama_gpu_memory

    gpu = read_llama_gpu_memory()
    if gpu is None:
        return None
    if kind == "apple_unified":
        return GpuMemoryFree(gpu.free_bytes, unified=True, enforced=False)
    if not gpu.integrated:
        return GpuMemoryFree(gpu.free_bytes, unified=False)
    own = 0 if sys.platform.startswith("linux") else ram_set_aside_for_gpu_bytes()
    return GpuMemoryFree(_shared_with_system(gpu.free_bytes, own_bytes=own), unified=True)


def read_free_gpu_memory() -> Optional[GpuMemoryFree]:
    """GPU memory free now, or None when nothing on this machine reports it."""
    from core.gpu_layers_cap import (
        amdgpu_free_bytes,
        detect_gpu_vram_bytes,
        gpu_memory_kind,
        nvidia_free_vram_bytes,
    )

    detect_gpu_vram_bytes()
    kind = gpu_memory_kind()
    if kind == "nvidia":
        free = nvidia_free_vram_bytes()
        if free is not None:
            return GpuMemoryFree(free, unified=False)
    elif kind in ("amd_discrete", "amd_unified"):
        unified = kind == "amd_unified"
        amd = amdgpu_free_bytes(unified=unified)
        if amd is not None:
            own, shared = amd
            if not unified:
                return GpuMemoryFree(own, unified=False)
            return GpuMemoryFree(
                _shared_with_system(own + shared, own_bytes=own), unified=True
            )
    return _free_memory_from_llama(kind)


def fit_gpu_load(
    path: str,
    *,
    requested: int,
    n_ctx: int,
    after_unload: bool = False,
    sleep: Callable[[float], None] = time.sleep,
) -> GpuLoadFit:
    """GPU layers and context to load ``path`` with: as requested, or lower to fit.

    ``after_unload``: a model was just freed; look again for up to 2 s before lowering.
    """
    requested, n_ctx = int(requested), int(n_ctx)
    as_requested = GpuLoadFit(requested, n_ctx)
    if requested <= 0:
        return as_requested
    try:
        memory = read_free_gpu_memory()
        if memory is None:
            return as_requested
        shape = read_gguf_memory_shape(path)
        model_bytes = gguf_total_bytes(path)
        if shape is None or model_bytes <= 0:
            return as_requested

        def plan(mem: GpuMemoryFree) -> tuple[int, int, int]:
            """(gpu layers, context, bytes needed for that context)"""
            contexts = [n_ctx]
            if mem.unified:
                contexts += [c for c in SMALLER_CTX_STEPS if c < n_ctx]
            for ctx in contexts:
                layers, needed = plan_gpu_layers(
                    requested=requested,
                    n_ctx=ctx,
                    model_bytes=model_bytes,
                    shape=shape,
                    memory=mem,
                )
                if layers >= requested:
                    return layers, ctx, needed
            return layers, n_ctx, needed

        layers, ctx, needed = plan(memory)
        rechecks = _RECHECKS_AFTER_UNLOAD if after_unload and memory.enforced else 0
        while (layers, ctx) != (requested, n_ctx) and rechecks > 0:
            rechecks -= 1
            sleep(_RECHECK_INTERVAL_S)
            memory = read_free_gpu_memory() or memory
            layers, ctx, needed = plan(memory)
    except Exception as e:
        logger.warning("[GpuOffloadFit] check failed, loading as requested: %s", e)
        return as_requested

    lowered = (layers, ctx) != (requested, n_ctx)
    logger.log(
        logging.WARNING if lowered else logging.INFO,
        "[GpuOffloadFit] requested=%s of %s layers, using %s "
        "(needs %.2f GB, free %.2f GB, shared_memory=%s, n_ctx=%s of %s)%s",
        requested,
        shape.n_layers,
        layers,
        needed / GIB,
        memory.free_bytes / GIB,
        memory.unified,
        ctx,
        n_ctx,
        "" if memory.enforced else " not applied on this system, loading as requested",
    )
    if not memory.enforced:
        return as_requested
    if layers >= requested:
        return GpuLoadFit(requested, ctx)
    return GpuLoadFit(
        layers,
        ctx,
        GpuOffloadReduction(
            model_name=os.path.basename(path),
            n_layers=shape.n_layers,
            requested_gpu_layers=min(requested, shape.n_layers),
            n_gpu_layers=layers,
            needed_bytes=needed,
            free_bytes=memory.free_bytes,
            unified=memory.unified,
        ),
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
