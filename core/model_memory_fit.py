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
"""

from __future__ import annotations

import logging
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


def available_memory_bytes() -> Optional[int]:
    """Memory the OS can hand out without swapping (file cache counts as available)."""
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except Exception as e:
        logger.debug("available memory probe failed: %s", e)
        return None
