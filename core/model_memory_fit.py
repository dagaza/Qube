"""Detect when the native model's weights no longer fit in memory and are read from disk.

llama.cpp memory-maps the ``.gguf`` file. Weights for layers that stay on the CPU (and,
on Apple Silicon, all weights, because Metal uses the mapping directly) live in the OS
file cache. The OS counts file cache as reclaimable, so RAM gauges ("88% used") never
show those weights. When other apps need the memory, the OS drops them and has to read
them back from disk for every token. Replies slow to a crawl, the CPU and GPU sit mostly
idle waiting for the disk, and the whole desktop stalls, because without enough free
memory the OS also drops other apps' code.

Two checks use this module:

* after a load (predicted): the memory the OS can hand out (``available``) must hold the
  model's file-backed weights plus a margin;
* after each generation (observed): if the process read more from disk during one job
  than the model's file-backed weights, weights were dropped and read again.

The RAM gauge (``read_ram_gauge``) adds the loaded models' file-backed weights to the
system's figure on Linux, so it shows what the models actually need.
"""

from __future__ import annotations

import logging
import os
import platform
import sys
from dataclasses import dataclass
from typing import Literal, Optional

logger = logging.getLogger("Qube.ModelMemoryFit")

GIB = 1024**3

# Free memory to leave for the OS and other apps' code once the model's file-backed
# weights are resident. Below this, the desktop starts stalling even before replies do.
LOAD_FIT_MARGIN_BYTES = 1 * GIB

# A cold first read of the weights is at most one pass over them. Anything above
# max(file-backed weights, this floor) in a single job means weights were read again.
# The floor keeps unrelated reads (e.g. Library indexing) from tripping the check
# when only a small part of the model is file-backed.
OBSERVED_READ_FLOOR_BYTES = 2 * GIB

PressureKind = Literal["predicted", "observed"]


@dataclass(frozen=True)
class ModelMemoryPressure:
    """Payload for the memory-pressure toast (built on the engine thread)."""

    kind: PressureKind
    model_name: str
    file_backed_bytes: int
    available_bytes: int
    n_layers: Optional[int]
    n_gpu_layers: int
    weights_stay_mapped: bool = False
    discrete_gpu: bool = False
    disk_read_bytes: int = 0
    elapsed_s: float = 0.0


def estimate_file_backed_weight_bytes(
    *,
    model_file_bytes: int,
    n_layers: Optional[int],
    n_gpu_layers: int,
    weights_stay_mapped: bool = False,
) -> int:
    """Bytes of model weights that live in the file cache rather than GPU memory.

    Proportional to the layers left on the CPU. ``weights_stay_mapped`` covers Apple
    Silicon, where Metal uses the mapped file itself, so every weight is file-backed.
    Returns 0 when the split is unknown, so callers skip the checks instead of guessing.
    """
    size = max(0, int(model_file_bytes or 0))
    if size == 0:
        return 0
    if weights_stay_mapped:
        return size
    gpu = int(n_gpu_layers or 0)
    if gpu < 0:  # llama.cpp: -1 means every layer on the GPU
        return 0
    if gpu == 0:
        return size
    if not n_layers or n_layers <= 0:
        return 0
    cpu_layers = max(0, int(n_layers) - gpu)
    return int(size * cpu_layers / int(n_layers))


def load_fit_at_risk(
    *,
    file_backed_bytes: int,
    available_bytes: int,
    margin_bytes: int = LOAD_FIT_MARGIN_BYTES,
) -> bool:
    """True when available memory cannot hold the file-backed weights plus a margin.

    ``available_bytes`` already counts the model's own cached pages as reclaimable, so
    the whole file-backed size is compared against it (not just the part not yet cached).
    """
    if file_backed_bytes <= 0 or available_bytes < 0:
        return False
    return available_bytes < file_backed_bytes + margin_bytes


def job_reads_show_paging(
    *,
    disk_read_bytes: int,
    file_backed_bytes: int,
    floor_bytes: int = OBSERVED_READ_FLOOR_BYTES,
) -> bool:
    """True when one generation read more from disk than a single pass over the weights."""
    if file_backed_bytes <= 0 or disk_read_bytes <= 0:
        return False
    return disk_read_bytes > max(file_backed_bytes, floor_bytes)


def _parse_proc_io_read_bytes(text: str) -> Optional[int]:
    for line in text.splitlines():
        key, _, value = line.partition(":")
        if key.strip() == "read_bytes":
            try:
                return int(value.strip())
            except ValueError:
                return None
    return None


def process_disk_read_bytes() -> Optional[int]:
    """Bytes this process has caused to be read from storage, or None if unsupported.

    Linux: ``read_bytes`` from ``/proc/self/io`` (counted at the block layer, so page
    faults on the mapped model are included). macOS: page-ins times the page size.
    Windows' process I/O counters do not include paging reads, so it returns None there
    and only the load-time check runs.
    """
    try:
        if sys.platform.startswith("linux"):
            with open("/proc/self/io", encoding="ascii") as f:
                return _parse_proc_io_read_bytes(f.read())
        if sys.platform == "darwin":
            import resource

            import psutil

            pageins = getattr(psutil.Process().memory_info(), "pageins", None)
            if pageins is None:
                return None
            return int(pageins) * int(resource.getpagesize())
    except Exception as e:
        logger.debug("process disk read probe failed: %s", e)
    return None


def weights_stay_mapped() -> bool:
    """Apple Silicon: Metal reads weights straight from the mapped file, even on the GPU."""
    return sys.platform == "darwin" and platform.machine().lower() in ("arm64", "aarch64")


def discrete_gpu_detected() -> bool:
    """True for a GPU with its own VRAM, where more GPU layers take weights out of RAM."""
    try:
        from core.gpu_layers_cap import detect_gpu_vram_bytes, gpu_memory_kind

        detect_gpu_vram_bytes()
        return gpu_memory_kind() in ("nvidia", "amd_discrete")
    except Exception as e:
        logger.debug("GPU kind probe failed: %s", e)
        return False


def file_cache_counts_as_available() -> bool:
    """Linux counts every file-cache page as available, including the model's mapped
    weights. macOS and Windows count pages a process is using as in use, so their
    figures already include the weights."""
    return sys.platform.startswith("linux")


@dataclass(frozen=True)
class RamGauge:
    """The RAM figure Qube shows: the system's, plus model weights it counts as free."""

    percent: int  # shown, capped at 100
    system_percent: int  # what the OS (and psutil) reports
    model_weights_bytes: int  # file-backed weights added to the system figure
    needed_percent: int  # uncapped; above 100 the models can't all stay in memory


def ram_gauge(
    *,
    total_bytes: int,
    available_bytes: int,
    model_file_backed_bytes: int,
    counts_file_cache_as_available: bool,
) -> RamGauge:
    """Memory in use, counting loaded models' file-backed weights as in use.

    Those weights are resident file cache (inside ``available``) or have already been
    dropped (nowhere): either way they are missing from ``total - available``, so adding
    their full size counts each byte once.
    """
    total = max(0, int(total_bytes))
    if total == 0:
        return RamGauge(0, 0, 0, 0)
    used = max(0, total - max(0, int(available_bytes)))
    system_pct = round(100.0 * used / total)
    weights = max(0, int(model_file_backed_bytes)) if counts_file_cache_as_available else 0
    needed_pct = round(100.0 * (used + weights) / total)
    return RamGauge(
        percent=min(100, needed_pct),
        system_percent=min(100, system_pct),
        model_weights_bytes=weights,
        needed_percent=needed_pct,
    )


def read_ram_gauge(model_file_backed_bytes: int) -> RamGauge:
    """``ram_gauge`` for this machine now."""
    import psutil

    vm = psutil.virtual_memory()
    return ram_gauge(
        total_bytes=int(vm.total),
        available_bytes=int(vm.available),
        model_file_backed_bytes=model_file_backed_bytes,
        counts_file_cache_as_available=file_cache_counts_as_available(),
    )


def loaded_models_file_backed_bytes(native_engine: object, sidecar_worker: object) -> int:
    """File-backed weights of the loaded native model and sidecar (CPU only: its whole file)."""
    total = 0
    getter = getattr(native_engine, "file_backed_weight_bytes", None)
    if callable(getter):
        try:
            total += max(0, int(getter() or 0))
        except Exception as e:
            logger.debug("native file-backed size unavailable: %s", e)
    if sidecar_worker is not None and getattr(sidecar_worker, "model_loaded", False):
        path = str(getattr(sidecar_worker, "active_model_path", "") or "")
        try:
            total += os.path.getsize(path)
        except OSError:
            pass
    return total


def ram_gauge_tooltip(gauge: RamGauge) -> str:
    """Explain why Qube's RAM figure is higher than system monitors' (empty when equal)."""
    if gauge.model_weights_bytes <= 0:
        return ""
    text = (
        f"Includes {gauge.model_weights_bytes / GIB:.1f} GB of model weights that the "
        "system keeps in its file cache and reports as free, so system monitors show "
        f"{gauge.system_percent}%."
    )
    if gauge.needed_percent > 100:
        text += (
            f" The loaded models need {gauge.needed_percent}% of RAM: parts of them are "
            "read from disk, which slows replies."
        )
    return text


def available_memory_bytes() -> Optional[int]:
    """Memory the OS can hand out without swapping (file cache counts as available)."""
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except Exception as e:
        logger.debug("available memory probe failed: %s", e)
        return None
