"""Streamed downloads for Fast/Balanced/Power fastembed ONNX presets."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

from pathlib import Path

from core.embedding_modes import ModeId, get_mode_spec, normalize_mode_id
from core.paths import configure_user_model_paths, search_models_cache_dir

logger = logging.getLogger("Qube.Bootstrap.SearchDownload")

DownloadProgressCallback = Callable[[str, str, int, str], None]

_STANDARD_TOKENIZER_FILES: tuple[str, ...] = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
)


@dataclass(frozen=True)
class FastembedPresetDownloadSpec:
    hf_repo: str
    files: tuple[str, ...]
    model_marker: str


_PRESET_DOWNLOAD_SPECS: dict[ModeId, FastembedPresetDownloadSpec] = {
    "fast": FastembedPresetDownloadSpec(
        hf_repo="qdrant/bge-small-en-v1.5-onnx-q",
        files=_STANDARD_TOKENIZER_FILES + ("model_optimized.onnx",),
        model_marker="model_optimized.onnx",
    ),
    "balanced": FastembedPresetDownloadSpec(
        hf_repo="Xenova/jina-embeddings-v2-small-en",
        files=_STANDARD_TOKENIZER_FILES + ("onnx/model.onnx",),
        model_marker="onnx/model.onnx",
    ),
    "power": FastembedPresetDownloadSpec(
        hf_repo="qdrant/bge-large-en-v1.5-onnx",
        files=_STANDARD_TOKENIZER_FILES + ("model.onnx",),
        model_marker="model.onnx",
    ),
}


def _dedupe_files(*groups: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(path for group in groups for path in group))


def _canonical_hf_repo(mode_id: ModeId, hf_repo: str) -> str:
    """Prefer the canonical repo casing when fastembed reports the same repo.

    fastembed 0.8 lists e.g. ``xenova/jina-embeddings-v2-small-en`` (lowercase
    owner). The Hub resolves it, but the casing then depends on the installed
    fastembed version; keep Qube's known canonical id (``Xenova/...``) stable.
    """
    known = _PRESET_DOWNLOAD_SPECS.get(mode_id)
    if known is not None and known.hf_repo.lower() == hf_repo.lower():
        return known.hf_repo
    return hf_repo


def _try_fastembed_download_spec(mode_id: ModeId) -> FastembedPresetDownloadSpec | None:
    """Resolve preset files from fastembed when installed (keeps us aligned with library)."""
    try:
        from fastembed import TextEmbedding

        model_name = get_mode_spec(mode_id).fastembed_model
        for entry in TextEmbedding.list_supported_models():
            if entry.get("model") != model_name:
                continue
            sources = entry.get("sources") or {}
            hf_repo = sources.get("hf")
            if not hf_repo:
                return None
            model_file = str(entry.get("model_file") or "onnx/model.onnx")
            additional = tuple(str(path) for path in (entry.get("additional_files") or ()))
            files = _dedupe_files(_STANDARD_TOKENIZER_FILES, (model_file,), additional)
            return FastembedPresetDownloadSpec(
                hf_repo=_canonical_hf_repo(mode_id, str(hf_repo)),
                files=files,
                model_marker=model_file,
            )
    except Exception as exc:
        logger.debug("Could not resolve fastembed download spec for %s: %s", mode_id, exc)
    return None


def resolve_preset_download_spec(mode_id: str | None = None) -> FastembedPresetDownloadSpec:
    mode = normalize_mode_id(mode_id)
    dynamic = _try_fastembed_download_spec(mode)
    if dynamic is not None:
        return dynamic
    return _PRESET_DOWNLOAD_SPECS[mode]


def qube_preset_dir(mode_id: str | None = None) -> Path:
    configure_user_model_paths()
    return search_models_cache_dir() / "presets" / normalize_mode_id(mode_id)


def qube_preset_complete(mode_id: str | None = None) -> bool:
    spec = resolve_preset_download_spec(mode_id)
    base = qube_preset_dir(mode_id)
    marker = base / spec.model_marker
    if not marker.is_file():
        return False
    return all((base / rel_path).is_file() for rel_path in spec.files)


def resolve_qube_preset_path(mode_id: str | None = None) -> str | None:
    """Return the on-disk preset directory when a streamed download is complete."""
    if qube_preset_complete(mode_id):
        return str(qube_preset_dir(mode_id))
    return None


def download_embedding_preset(
    mode_id: str | None,
    on_progress: DownloadProgressCallback,
    *,
    step_label: str | None = None,
    source_display: str = "Hugging Face",
) -> None:
    """Download ONNX + tokenizer assets with streamed HTTP progress."""
    from core.bootstrap_download import _download_hf_hub_file

    mode = normalize_mode_id(mode_id)
    mode_spec = get_mode_spec(mode)
    dl_spec = resolve_preset_download_spec(mode)
    filename = mode_spec.fastembed_model
    label = step_label or f"Downloading {mode_spec.label} search preset"

    if qube_preset_complete(mode):
        on_progress(label, filename, 100, source_display)
        return

    from core.bootstrap_search_models import clear_search_preset_incomplete_cache

    clear_search_preset_incomplete_cache(mode)

    base = qube_preset_dir(mode)
    base.mkdir(parents=True, exist_ok=True)
    logger.info(
        "Downloading search preset mode=%s model=%s repo=%s into %s",
        mode,
        filename,
        dl_spec.hf_repo,
        base,
    )
    on_progress(label, filename, 0, source_display)

    def _report(_step: str, _file: str, percent: int, src: str) -> None:
        on_progress(label, filename, percent, src)

    try:
        for repo_file in dl_spec.files:
            dest = base / repo_file
            from core.bootstrap_trace import record_bootstrap_trace

            record_bootstrap_trace(
                "preset_file_start",
                mode=mode,
                repo=dl_spec.hf_repo,
                repo_file=repo_file,
                dest=str(dest),
                already_present=dest.is_file(),
            )
            if dest.is_file():
                continue
            _download_hf_hub_file(
                repo_id=dl_spec.hf_repo,
                filename=repo_file,
                dest_path=dest,
                on_progress=_report,
                step_label=label,
                source_display=source_display,
                progress_label=Path(repo_file).name,
            )
            record_bootstrap_trace(
                "preset_file_done",
                mode=mode,
                repo_file=repo_file,
                bytes=dest.stat().st_size if dest.is_file() else 0,
            )
    except Exception as exc:
        from core.bootstrap_trace import record_bootstrap_trace

        record_bootstrap_trace(
            "preset_download_failed",
            mode=mode,
            repo=dl_spec.hf_repo,
            error=str(exc),
        )
        from core.bootstrap_search_models import format_search_preset_download_failure

        raise RuntimeError(format_search_preset_download_failure(mode)) from exc

    if not qube_preset_complete(mode):
        from core.bootstrap_search_models import format_search_preset_download_failure

        raise RuntimeError(format_search_preset_download_failure(mode))

    on_progress(label, filename, 100, source_display)


def download_embedding_preset_no_progress(mode_id: str | None) -> None:
    """Settings/background downloads without a splash progress callback."""

    def _noop(*_args: object) -> None:
        return None

    download_embedding_preset(mode_id, _noop)


# ---------------------------------------------------------------------------
# Cross-encoder reranker (knowledge retrieval relevance; plan S3, decision D1)
# ---------------------------------------------------------------------------

RERANKER_MODEL_ID = "Xenova/ms-marco-MiniLM-L-6-v2"
RERANKER_SUBDIR = "reranker"
RERANKER_DOWNLOAD_SPEC = FastembedPresetDownloadSpec(
    hf_repo=RERANKER_MODEL_ID,
    files=_STANDARD_TOKENIZER_FILES + ("onnx/model.onnx",),
    model_marker="onnx/model.onnx",
)
RERANKER_LABEL = "Relevance reranker"


def reranker_dir() -> Path:
    """``~/.qube/models/search/reranker`` (streamed download target)."""
    configure_user_model_paths()
    return search_models_cache_dir() / RERANKER_SUBDIR


def reranker_complete() -> bool:
    base = reranker_dir()
    spec = RERANKER_DOWNLOAD_SPEC
    if not (base / spec.model_marker).is_file():
        return False
    return all((base / rel_path).is_file() for rel_path in spec.files)


def resolve_reranker_path() -> str | None:
    """On-disk reranker directory when the download is complete, else ``None``."""
    return str(reranker_dir()) if reranker_complete() else None


def download_reranker(
    on_progress: DownloadProgressCallback,
    *,
    step_label: str | None = None,
    source_display: str = "Hugging Face",
) -> None:
    """Download the cross-encoder ONNX + tokenizer files with streamed progress.

    Same transport and per-file completeness rule as the embedding presets;
    partial files are written by ``_download_hf_hub_file`` via a temp path, so
    an interrupted download leaves ``reranker_complete()`` False.
    """
    from core.bootstrap_download import _download_hf_hub_file
    from core.bootstrap_trace import record_bootstrap_trace

    spec = RERANKER_DOWNLOAD_SPEC
    label = step_label or f"Downloading {RERANKER_LABEL.lower()}"
    if reranker_complete():
        on_progress(label, RERANKER_MODEL_ID, 100, source_display)
        return
    base = reranker_dir()
    base.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading reranker repo=%s into %s", spec.hf_repo, base)
    on_progress(label, RERANKER_MODEL_ID, 0, source_display)

    def _report(_step: str, _file: str, percent: int, src: str) -> None:
        on_progress(label, RERANKER_MODEL_ID, percent, src)

    try:
        for repo_file in spec.files:
            dest = base / repo_file
            if dest.is_file():
                continue
            _download_hf_hub_file(
                repo_id=spec.hf_repo,
                filename=repo_file,
                dest_path=dest,
                on_progress=_report,
                step_label=label,
                source_display=source_display,
                progress_label=Path(repo_file).name,
            )
    except Exception as exc:
        record_bootstrap_trace("reranker_download_failed", repo=spec.hf_repo, error=str(exc))
        raise RuntimeError(
            f"{RERANKER_LABEL} download failed. Retrieval keeps working without it; "
            "retry from Settings → Knowledge."
        ) from exc
    if not reranker_complete():
        raise RuntimeError(f"{RERANKER_LABEL} download incomplete.")
    on_progress(label, RERANKER_MODEL_ID, 100, source_display)


def download_reranker_no_progress() -> None:
    def _noop(*_args: object) -> None:
        return None

    download_reranker(_noop)


# ---------------------------------------------------------------------------
# Multilingual cross-encoder (plan S39, decisions D84, D85)
# ---------------------------------------------------------------------------
#
# ``cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`` (Apache-2.0) scores questions the
# language check calls non-English; MiniLM-L-6 keeps English. Downloaded on
# demand, the first time such a question reaches a gate (D85). The repo holds
# 15 ONNX exports, so only the tokenizer files and the int8 export for this
# machine are fetched: arm64 on Apple Silicon and other ARM machines, AVX2
# elsewhere (S39 V-rows: both exports give the same scores within quantisation
# noise). The revision is pinned: S39's calibration maps were measured on it.

MULTILINGUAL_RERANKER_REPO = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
MULTILINGUAL_RERANKER_REVISION = "1427fd652930e4ba29e8149678df786c240d8825"
MULTILINGUAL_RERANKER_SUBDIR = "reranker-multilingual"
MULTILINGUAL_RERANKER_LABEL = "Multilingual relevance reranker"
_MULTILINGUAL_ONNX_ARM64 = "onnx/model_qint8_arm64.onnx"
_MULTILINGUAL_ONNX_X86 = "onnx/model_quint8_avx2.onnx"


def multilingual_reranker_onnx_file(machine: str | None = None) -> str:
    """The int8 export for this machine (``platform.machine()`` unless given)."""
    import platform

    arch = (machine if machine is not None else platform.machine()).strip().lower()
    return _MULTILINGUAL_ONNX_ARM64 if arch in ("arm64", "aarch64", "armv8", "armv8l") else _MULTILINGUAL_ONNX_X86


def multilingual_reranker_download_spec(machine: str | None = None) -> FastembedPresetDownloadSpec:
    onnx_file = multilingual_reranker_onnx_file(machine)
    return FastembedPresetDownloadSpec(
        hf_repo=MULTILINGUAL_RERANKER_REPO,
        files=_STANDARD_TOKENIZER_FILES + (onnx_file,),
        model_marker=onnx_file,
    )


def multilingual_reranker_dir() -> Path:
    """``~/.qube/models/search/reranker-multilingual`` (streamed download target)."""
    configure_user_model_paths()
    return search_models_cache_dir() / MULTILINGUAL_RERANKER_SUBDIR


def multilingual_reranker_complete() -> bool:
    base = multilingual_reranker_dir()
    spec = multilingual_reranker_download_spec()
    if not (base / spec.model_marker).is_file():
        return False
    return all((base / rel_path).is_file() for rel_path in spec.files)


def resolve_multilingual_reranker_path() -> str | None:
    """On-disk multilingual reranker directory when complete, else ``None``."""
    return str(multilingual_reranker_dir()) if multilingual_reranker_complete() else None


def download_multilingual_reranker(
    on_progress: DownloadProgressCallback,
    *,
    step_label: str | None = None,
    source_display: str = "Hugging Face",
) -> None:
    """Download the multilingual cross-encoder (tokenizer + this machine's int8 export).

    Same transport and completeness rule as ``download_reranker``.
    """
    from core.bootstrap_download import _download_hf_hub_file
    from core.bootstrap_trace import record_bootstrap_trace

    spec = multilingual_reranker_download_spec()
    label = step_label or f"Downloading {MULTILINGUAL_RERANKER_LABEL.lower()}"
    if multilingual_reranker_complete():
        on_progress(label, MULTILINGUAL_RERANKER_REPO, 100, source_display)
        return
    base = multilingual_reranker_dir()
    base.mkdir(parents=True, exist_ok=True)
    logger.info(
        "Downloading multilingual reranker repo=%s file=%s into %s",
        spec.hf_repo,
        spec.model_marker,
        base,
    )
    on_progress(label, MULTILINGUAL_RERANKER_REPO, 0, source_display)

    def _report(_step: str, _file: str, percent: int, src: str) -> None:
        on_progress(label, MULTILINGUAL_RERANKER_REPO, percent, src)

    try:
        for repo_file in spec.files:
            dest = base / repo_file
            if dest.is_file():
                continue
            _download_hf_hub_file(
                repo_id=spec.hf_repo,
                filename=repo_file,
                dest_path=dest,
                on_progress=_report,
                step_label=label,
                source_display=source_display,
                progress_label=Path(repo_file).name,
                revision=MULTILINGUAL_RERANKER_REVISION,
            )
    except Exception as exc:
        record_bootstrap_trace("multilingual_reranker_download_failed", repo=spec.hf_repo, error=str(exc))
        raise RuntimeError(
            f"{MULTILINGUAL_RERANKER_LABEL} download failed. Questions in other languages "
            "keep the standard ranking; retry from Settings → Knowledge."
        ) from exc
    if not multilingual_reranker_complete():
        raise RuntimeError(f"{MULTILINGUAL_RERANKER_LABEL} download incomplete.")
    on_progress(label, MULTILINGUAL_RERANKER_REPO, 100, source_display)


def download_multilingual_reranker_no_progress() -> None:
    def _noop(*_args: object) -> None:
        return None

    download_multilingual_reranker(_noop)
