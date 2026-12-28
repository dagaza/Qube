"""Resolve bootstrap download sizes from Hugging Face (source of truth when online)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

import requests
from huggingface_hub import hf_hub_url

from core import bootstrap_model_folder
from core.bootstrap_manifest import BOOTSTRAP_MODELS, BootstrapModelId

logger = logging.getLogger("Qube.Bootstrap.HFMetadata")


class BootstrapSizeSource(StrEnum):
    HUGGINGFACE = "huggingface"
    ESTIMATE = "estimate"
    FOLDER = "folder"  # measured in the folder that QUBE_MODEL_SOURCE_DIR names


@dataclass(frozen=True)
class ResolvedBootstrapSize:
    model_id: BootstrapModelId
    size_bytes: int
    source: BootstrapSizeSource
    detail: str = ""


def _fetch_hf_file_size_bytes(repo_id: str, filename: str) -> int | None:
    try:
        from huggingface_hub import get_hf_file_metadata

        meta = get_hf_file_metadata(
            repo_id=repo_id,
            filename=filename,
            repo_type="model",
        )
        if meta.size is not None and int(meta.size) > 0:
            return int(meta.size)
    except Exception as exc:
        logger.debug("get_hf_file_metadata failed for %s/%s: %s", repo_id, filename, exc)

    try:
        url = hf_hub_url(repo_id=repo_id, filename=filename, repo_type="model")
        with requests.head(url, timeout=(10, 30), allow_redirects=True) as resp:
            if resp.status_code == 200:
                raw = resp.headers.get("content-length")
                if raw:
                    return int(raw)
    except Exception as exc:
        logger.debug("HEAD size probe failed for %s/%s: %s", repo_id, filename, exc)
    return None


def _fetch_url_content_length(url: str) -> int | None:
    try:
        with requests.head(url, timeout=(10, 30), allow_redirects=True) as resp:
            if resp.status_code == 200:
                raw = resp.headers.get("content-length")
                if raw:
                    return int(raw)
    except Exception as exc:
        logger.debug("HEAD size probe failed for %s: %s", url, exc)
    return None


def _size_in_folder(model_id: BootstrapModelId) -> int | None:
    """For the models whose size is asked online otherwise. None: not every file is in the folder, or there is no folder."""
    if bootstrap_model_folder.folder() is None:
        return None
    from core.bootstrap_download import resolve_model_destination

    dest = resolve_model_destination(model_id)
    if dest is None:
        return None
    if model_id == BootstrapModelId.KOKORO_TTS:
        from core.tts_models import KOKORO_BUNDLED_ASSETS

        return bootstrap_model_folder.size_of(*(dest.with_name(name) for name, _url in KOKORO_BUNDLED_ASSETS))
    return bootstrap_model_folder.size_of(dest)


def resolve_bootstrap_size(model_id: BootstrapModelId) -> ResolvedBootstrapSize:
    spec = BOOTSTRAP_MODELS[model_id]
    fallback = int(spec.size_bytes)

    copied = _size_in_folder(model_id)
    if copied is not None:
        return ResolvedBootstrapSize(
            model_id=model_id, size_bytes=copied, source=BootstrapSizeSource.FOLDER, detail=bootstrap_model_folder.SHOWN_AS
        )

    if model_id == BootstrapModelId.KOKORO_TTS:
        from core.tts_models import KOKORO_BUNDLED_ASSETS, KOKORO_DOWNLOAD_SOURCE_DISPLAY

        total = 0
        found = 0
        for _filename, url in KOKORO_BUNDLED_ASSETS:
            sz = _fetch_url_content_length(url)
            if sz is not None:
                total += sz
                found += 1
        if found == len(KOKORO_BUNDLED_ASSETS):
            return ResolvedBootstrapSize(
                model_id=model_id,
                size_bytes=total,
                source=BootstrapSizeSource.ESTIMATE,
                detail=f"{KOKORO_DOWNLOAD_SOURCE_DISPLAY} release (onnx + voices)",
            )
        return ResolvedBootstrapSize(
            model_id=model_id,
            size_bytes=fallback,
            source=BootstrapSizeSource.ESTIMATE,
            detail="Kokoro bundle (offline estimate)",
        )

    if model_id == BootstrapModelId.WHISPER_SMALL:
        # faster-whisper pulls a CTranslate2 tree; published footprint is approximate.
        return ResolvedBootstrapSize(
            model_id=model_id,
            size_bytes=fallback,
            source=BootstrapSizeSource.ESTIMATE,
            detail="Systran/faster-whisper-small cache footprint (approximate)",
        )

    if model_id == BootstrapModelId.SEARCH_PRESET_BALANCED:
        from core.embedding_modes import DEFAULT_MODE, get_mode_spec

        mode_spec = get_mode_spec(DEFAULT_MODE)
        return ResolvedBootstrapSize(
            model_id=model_id,
            size_bytes=fallback,
            source=BootstrapSizeSource.ESTIMATE,
            detail=(
                f"fastembed ONNX preset ({mode_spec.fastembed_model}) + relevance reranker "
                "(Xenova/ms-marco-MiniLM-L-6-v2)"
            ),
        )

    if not spec.hf_repo or not spec.hf_filename:
        return ResolvedBootstrapSize(
            model_id=model_id,
            size_bytes=fallback,
            source=BootstrapSizeSource.ESTIMATE,
            detail="No Hugging Face GGUF mapping",
        )

    live = _fetch_hf_file_size_bytes(spec.hf_repo, spec.hf_filename)
    if live is not None and live > 0:
        return ResolvedBootstrapSize(
            model_id=model_id,
            size_bytes=live,
            source=BootstrapSizeSource.HUGGINGFACE,
            detail=f"{spec.hf_repo}/{spec.hf_filename}",
        )

    return ResolvedBootstrapSize(
        model_id=model_id,
        size_bytes=fallback,
        source=BootstrapSizeSource.ESTIMATE,
        detail=f"Offline estimate for {spec.hf_filename}",
    )


def resolve_all_bootstrap_sizes(go_on: Callable[[], bool] = lambda: True) -> dict[BootstrapModelId, ResolvedBootstrapSize]:
    """``go_on`` is asked before each model; the rest is left out once it says no."""
    return {model_id: resolve_bootstrap_size(model_id) for model_id in BootstrapModelId if go_on()}


def size_map(resolved: dict[BootstrapModelId, ResolvedBootstrapSize]) -> dict[BootstrapModelId, int]:
    return {mid: entry.size_bytes for mid, entry in resolved.items()}


def format_bootstrap_size_tag_tooltip(entry: ResolvedBootstrapSize) -> str:
    """Hover text for Verified / Estimated chips in the bootstrap consent UI."""
    detail = entry.detail.strip() or "catalogue entry"
    if entry.source is BootstrapSizeSource.HUGGINGFACE:
        return (
            "Verified — exact download size\n"
            "We checked this file on Hugging Face, so the size shown should match "
            "what you download.\n\n"
            f"Technical: confirmed via Hugging Face file metadata ({detail}). "
            "Disk totals and feasibility use this byte count."
        )
    if entry.source is BootstrapSizeSource.FOLDER:
        return "Exact size — copied, not downloaded\nQube takes this model from your folder with models."
    if detail.lower().startswith("loading"):
        return (
            "Estimated — checking online\n"
            "We're still contacting Hugging Face for exact file sizes. Totals use "
            "built-in estimates until verification finishes.\n\n"
            "Technical: offline catalogue sizes are shown while metadata loads."
        )
    return (
        "Estimated — approximate size\n"
        "We couldn't verify this file online (no connection, blocked access, or no "
        "direct file mapping). The size is a planning estimate and may differ slightly "
        "from the real download.\n\n"
        f"Technical: offline estimate ({detail}). Voice models (Whisper/Kokoro) use "
        "approximate cache footprints. Connect to the internet for live Hugging Face sizes."
    )
