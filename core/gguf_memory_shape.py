"""Read from a ``.gguf`` header what decides its memory use: layers and context cache size.

Only the header is read, and only up to the tokenizer (the model's own keys come before
it), so this takes a few milliseconds and doesn't touch the weights.
"""

from __future__ import annotations

import logging
import os
import struct
from dataclasses import dataclass
from typing import Any, BinaryIO, Mapping, Optional

logger = logging.getLogger("Qube.GGUFMemoryShape")

_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_STRING, _ARRAY = 8, 9
# A damaged file must not make us allocate or loop without end.
_MAX_KEYS = 10_000
_MAX_STRING_BYTES = 16 * 1024 * 1024
_MAX_ARRAY_ITEMS = 100_000
# llama.cpp's default cache type: 16-bit floats.
_KV_BYTES_PER_VALUE = 2


@dataclass(frozen=True)
class GgufMemoryShape:
    n_layers: int
    kv_bytes_per_token: int  # context cache for the whole model; 0 when unknown


def _unpack(f: BinaryIO, fmt: str) -> Any:
    raw = f.read(struct.calcsize(fmt))
    return struct.unpack(fmt, raw)[0]


def _read_string(f: BinaryIO) -> str:
    n = _unpack(f, "<Q")
    if n > _MAX_STRING_BYTES:
        raise ValueError(f"string of {n} bytes")
    raw = f.read(n)
    if len(raw) != n:
        raise ValueError("file ends inside a string")
    return raw.decode("utf-8", errors="replace")


def _read_value(f: BinaryIO, kind: int) -> Any:
    if kind == _STRING:
        return _read_string(f)
    if kind == _ARRAY:
        item_kind = _unpack(f, "<I")
        n = _unpack(f, "<Q")
        if n > _MAX_ARRAY_ITEMS or item_kind == _ARRAY:
            raise ValueError(f"array of {n} items of type {item_kind}")
        return [_read_value(f, item_kind) for _ in range(n)]
    return _unpack(f, "<" + _SCALARS[kind])


def _read_model_keys(path: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        if _unpack(f, "<I") < 2:
            raise ValueError("GGUF version 1")
        _unpack(f, "<Q")  # tensor count
        for _ in range(min(_unpack(f, "<Q"), _MAX_KEYS)):
            key = _read_string(f)
            if key.startswith("tokenizer."):
                break
            out[key] = _read_value(f, _unpack(f, "<I"))
    return out


def _per_layer(value: Any, n_layers: int, default: int) -> list[int]:
    if isinstance(value, list):
        items = [int(v) for v in value[:n_layers]]
        return items + [default] * (n_layers - len(items))
    return [int(value) if value is not None else default] * n_layers


def _kv_bytes_per_token(keys: Mapping[str, Any], arch: str, n_layers: int) -> int:
    def get(name: str) -> Any:
        return keys.get(f"{arch}.{name}")

    heads = _per_layer(get("attention.head_count"), n_layers, 0)
    kv_heads = _per_layer(get("attention.head_count_kv"), n_layers, 0)
    if get("attention.head_count_kv") is None:
        kv_heads = heads
    embedding = int(get("embedding_length") or 0)
    key_len, value_len = get("attention.key_length"), get("attention.value_length")
    # Sliding-window layers can have smaller heads. They still get the full context:
    # llama-cpp-python keeps llama.cpp's default, swa_full.
    pattern = get("attention.sliding_window_pattern")
    swa_key, swa_value = get("attention.key_length_swa"), get("attention.value_length_swa")
    # The last layers reuse earlier layers' cache (Gemma E models).
    own_cache = max(0, n_layers - int(get("attention.shared_kv_layers") or 0))
    # Hybrid models keep a cache only in every n-th layer (Qwen3.5).
    interval = max(1, int(get("full_attention_interval") or 1))

    total = 0
    for i in range(own_cache):
        if (i + 1) % interval:
            continue
        per_head = embedding // heads[i] if heads[i] > 0 else 0
        k = int(key_len) if key_len is not None else per_head
        v = int(value_len) if value_len is not None else per_head
        if isinstance(pattern, list) and i < len(pattern) and pattern[i]:
            k = int(swa_key) if swa_key is not None else k
            v = int(swa_value) if swa_value is not None else v
        total += kv_heads[i] * (k + v) * _KV_BYTES_PER_VALUE
    return max(0, total)


def read_gguf_memory_shape(path: str) -> Optional[GgufMemoryShape]:
    """Layers and context cache size, or None when the header can't be read."""
    try:
        keys = _read_model_keys(path)
        arch = str(keys.get("general.architecture") or "")
        n_layers = int(keys.get(f"{arch}.block_count") or 0)
        if not 0 < n_layers <= _MAX_KEYS:
            return None
    except Exception as e:
        logger.debug("GGUF header of %s not readable: %s", os.path.basename(path), e)
        return None
    try:
        kv = _kv_bytes_per_token(keys, arch, n_layers)
    except Exception as e:
        logger.debug("context cache size of %s unknown: %s", os.path.basename(path), e)
        kv = 0
    return GgufMemoryShape(n_layers=n_layers, kv_bytes_per_token=kv)


def gguf_total_bytes(path: str) -> int:
    """Size of the model, all shards included. 0 when a file is missing."""
    from core.app_settings import expected_gguf_shard_filenames

    folder = os.path.dirname(path)
    try:
        return sum(
            os.path.getsize(os.path.join(folder, name))
            for name in expected_gguf_shard_filenames(path)
        )
    except OSError:
        return 0
