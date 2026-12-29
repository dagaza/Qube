"""First-run models from a folder (external inference plan, C15e; CV28, CD63). Made-up files; nothing goes to the internet."""
from __future__ import annotations

import errno
import io
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from core import app_settings, bootstrap_download, bootstrap_model_folder, paths
from core import bootstrap_hf_metadata as sizes
from core.bootstrap_download import download_bootstrap_models, model_is_present, resolve_model_destination, search_reranker_missing
from core.bootstrap_feasibility import build_session_assessment
from core.bootstrap_manifest import BOOTSTRAP_MODELS, BootstrapModelId
from core.bootstrap_search_download import RERANKER_DOWNLOAD_SPEC, resolve_preset_download_spec
from core.settings_store import get_settings_store
from core.stt_models import BUNDLED_STT_MODEL_ID, BUNDLED_WHISPER_WEIGHT_FILES
from core.tts_models import KOKORO_BUNDLED_ASSETS
from tests.fixtures.made_up_policy import use_policy

SIDECAR, LLM, VOICE, WHISPER = (BootstrapModelId.SIDECAR_QWEN17, BootstrapModelId.LLM_QWEN35_9B, BootstrapModelId.KOKORO_TTS, BootstrapModelId.WHISPER_SMALL)
SEARCH = BootstrapModelId.SEARCH_PRESET_BALANCED
FIRST = {SIDECAR, LLM, VOICE, WHISPER, SEARCH}
FILES = [
    f"cognition/{BOOTSTRAP_MODELS[SIDECAR].hf_filename}", f"llm/{BOOTSTRAP_MODELS[LLM].hf_filename}", *(f"tts/{name}" for name, _ in KOKORO_BUNDLED_ASSETS),
    *(f"stt/{BUNDLED_STT_MODEL_ID}/{name}" for name in BUNDLED_WHISPER_WEIGHT_FILES), *(f"search/presets/balanced/{name}" for name in resolve_preset_download_spec("balanced").files),
    *(f"search/reranker/{name}" for name in RERANKER_DOWNLOAD_SPEC.files),
]


@pytest.fixture
def home(_qube_app, tmp_path, monkeypatch):
    """An empty installation. Asking the internet for anything is an error that the test sees."""
    root, asked = tmp_path / "data", []
    monkeypatch.setattr(paths, "user_data_root", lambda: (root.mkdir(exist_ok=True), root)[1])
    for name in (bootstrap_model_folder.VARIABLE, "FASTEMBED_CACHE_PATH", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(root / "models" / "search"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    before = app_settings.get_llm_models_dir()
    get_settings_store().remove(app_settings.KEY_MODELS_DIRECTORY)

    def internet(url, **_options):
        asked.append(url)
        raise ConnectionError("no internet")

    monkeypatch.setattr(bootstrap_download.requests, "get", internet)
    monkeypatch.setattr(sizes.requests, "head", internet)
    monkeypatch.setattr("huggingface_hub.get_hf_file_metadata", lambda **options: internet(str(options)))
    yield SimpleNamespace(models=root / "models", asked=asked)
    if before != app_settings.get_llm_models_dir():
        get_settings_store().remove(app_settings.KEY_MODELS_DIRECTORY)


@pytest.fixture
def share(home, tmp_path, monkeypatch) -> Path:
    """The ``models`` folder of a finished installation."""
    folder = tmp_path / "a share" / "models"
    for name in FILES:
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(f"made up: {name}".encode() * 3)
    monkeypatch.setenv(bootstrap_model_folder.VARIABLE, str(folder))
    return folder


def _load(selected=frozenset(FIRST)) -> tuple[list[str], list[tuple], list[float]]:
    said, overall = [], []
    return download_bootstrap_models(set(selected), lambda *a: said.append(a), on_overall=overall.append), said, overall


def _files(folder: Path) -> dict[str, bytes]:
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_a_whole_first_start_without_internet(home, share) -> None:
    errors, said, overall = _load()
    assert errors == [] and home.asked == []
    assert all(map(model_is_present, FIRST)) and not search_reranker_missing()
    assert _files(home.models) == _files(share) and set(_files(share)) == set(FILES)
    assert overall == sorted(overall) and overall[-1] == 1.0
    assert "your folder with models" in {source for *_, source in said} and any(percent == 100 for _, _, percent, _ in said)


def test_the_sizes_are_measured_there(home, share) -> None:
    found = {mid: sizes.resolve_bootstrap_size(mid) for mid in FIRST}
    assert home.asked == []
    assert (found[LLM].size_bytes, found[LLM].source) == ((share / FILES[1]).stat().st_size, "folder")
    assert found[VOICE].size_bytes == sum((share / name).stat().st_size for name in FILES[2:4]) and "copied" in sizes.format_bootstrap_size_tag_tooltip(found[VOICE])
    assert found[SEARCH].source == found[WHISPER].source == "estimate"
    summary = build_session_assessment(resolved=found, profile=SimpleNamespace()).size_source_summary()
    assert summary == "3 of 5 models are in your folder with models and are copied from there."


def test_without_the_variable_nothing_changes(home, share, monkeypatch) -> None:
    monkeypatch.setenv(bootstrap_model_folder.VARIABLE, " ")
    errors, _said, _overall = _load({LLM})
    assert len(home.asked) == 1 and errors == [f"{BOOTSTRAP_MODELS[LLM].label}: no internet"]
    assert sizes.resolve_bootstrap_size(LLM).source == "estimate" and len(home.asked) == 3


def test_a_first_start_with_an_organisations_folder(home, share, monkeypatch) -> None:
    """Its server does the chatting, so only the search models are needed (C21d)."""
    monkeypatch.delenv(bootstrap_model_folder.VARIABLE)
    use_policy(monkeypatch, parts={"bootstrap": {"model_source_dir": str(share)}})
    errors, _said, _overall = _load({SEARCH})
    assert errors == [] == home.asked and set(_files(home.models)) == {name for name in FILES if name.startswith("search/")}
    (share / FILES[1]).unlink()
    assert _load({LLM})[0][0].endswith(f"(not in your organisation's folder with models, or not readable there: {FILES[1]})")


def test_what_is_missing_is_downloaded_and_named(home, share) -> None:
    (share / FILES[3]).unlink()
    (share / FILES[0]).write_bytes(b"")
    errors, _said, _overall = _load({VOICE, LLM, SIDECAR})
    assert home.asked == [home.asked[0], KOKORO_BUNDLED_ASSETS[1][1]] and FILES[0].split("/")[1] in home.asked[0]
    assert model_is_present(LLM) and not model_is_present(VOICE) and (home.models / FILES[2]).is_file()
    assert errors == [
        f"{BOOTSTRAP_MODELS[mid].label}: no internet (not in the folder that QUBE_MODEL_SOURCE_DIR names, or not readable there: {name})"
        for mid, name in ((SIDECAR, FILES[0]), (VOICE, FILES[3]))
    ]
    assert sizes.resolve_bootstrap_size(VOICE).source == "estimate", "one file alone says nothing about both"


def test_a_folder_that_isnt_there(home, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv(bootstrap_model_folder.VARIABLE, str(tmp_path / "gone"))
    errors, _said, _overall = _load({LLM})
    assert len(home.asked) == 1 and FILES[1] in errors[0]


@pytest.mark.parametrize("written", ['"{}"', " {} ", "~/a share/models"])
def test_how_the_folder_is_written(home, share, monkeypatch, written) -> None:
    monkeypatch.setenv(bootstrap_model_folder.VARIABLE, written.format(share))
    assert bootstrap_model_folder.folder() == share


def test_language_models_that_are_kept_elsewhere(home, share, tmp_path) -> None:
    app_settings.set_llm_models_dir(str(tmp_path / "big disk"))
    try:
        (tmp_path / "big disk").mkdir()
        assert _load({LLM})[0] == [] and home.asked == []
        assert resolve_model_destination(LLM) == tmp_path / "big disk" / BOOTSTRAP_MODELS[LLM].hf_filename and model_is_present(LLM)
    finally:
        get_settings_store().remove(app_settings.KEY_MODELS_DIRECTORY)


def test_what_is_there_already_isnt_copied_again(home, share) -> None:
    dest = home.models / FILES[1]
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(b"mine")
    assert _load({LLM})[0] == [] and dest.read_bytes() == b"mine"


class _Reader(io.BytesIO):
    """A file on a share: its pieces, then what happens."""

    def __init__(self, pieces: list) -> None:
        super().__init__()
        self._pieces = pieces

    def read(self, _size=-1):
        piece = self._pieces.pop(0) if self._pieces else b""
        if isinstance(piece, Exception):
            raise piece
        return piece


@pytest.mark.parametrize("pieces", [[b"made", OSError(errno.EIO, "gone")], [b"made"]], ids=["the share goes away", "it is still being copied there"])
def test_half_a_file_never_counts(home, share, monkeypatch, pieces) -> None:
    source, real, seen = share / FILES[1], open, []
    monkeypatch.setattr(bootstrap_model_folder, "open", lambda path, mode: _Reader(list(pieces)) if Path(path) == source else real(path, mode), raising=False)

    def internet(url, **_options):
        seen.append(sorted(p.name for p in (home.models / "llm").iterdir()))
        return _Download(b"downloaded")

    monkeypatch.setattr(bootstrap_download.requests, "get", internet)
    errors, said, overall = _load({LLM})
    assert errors == [] and seen == [[]] and _files(home.models) == {FILES[1]: b"downloaded"}
    assert said[-1][3] == BOOTSTRAP_MODELS[LLM].source_display and overall == sorted(overall)


class _Download:
    def __init__(self, data: bytes) -> None:
        self.data, self.headers = data, {"content-length": str(len(data))}

    def __enter__(self):
        return self

    def __exit__(self, *_a) -> None:
        pass

    def raise_for_status(self) -> None:
        pass

    def iter_content(self, chunk_size: int):
        yield self.data


def test_the_bar_follows_the_copy(home, share, monkeypatch) -> None:
    (share / FILES[1]).write_bytes(b"x" * 100)
    monkeypatch.setattr(bootstrap_model_folder, "_PIECE", 25)
    monkeypatch.setattr(bootstrap_download, "estimated_download_bytes", lambda _mid: 50)  # the file is larger than the catalogue says
    errors, said, overall = _load({LLM})
    assert errors == [] and overall == [0.25, 0.5, 0.75, 0.99, 1.0]
    assert [percent for _, _, percent, _ in said] == [0, 25, 50, 75, 99, 100] and {source for *_, source in said} == {"your folder with models"}


def test_a_copy_that_is_given_up_doesnt_move_the_bar_twice(home, share, monkeypatch) -> None:
    source, real = share / FILES[1], open
    source.write_bytes(b"x" * 100)
    monkeypatch.setattr(bootstrap_model_folder, "open", lambda path, mode: _Reader([b"x" * 40, OSError()]) if Path(path) == source else real(path, mode), raising=False)
    monkeypatch.setattr(bootstrap_download, "estimated_download_bytes", lambda _mid: 100)
    download = _Download(b"y" * 100)
    download.iter_content = lambda chunk_size: iter([b"y" * 50, b"y" * 50])
    monkeypatch.setattr(bootstrap_download.requests, "get", lambda *_a, **_k: download)
    assert _load({LLM})[2] == [0.4, 0.5, 0.99, 1.0]


def test_a_share_that_doesnt_answer(home, share, monkeypatch) -> None:
    real = Path.is_file

    def silent(path):
        if share in path.parents:
            raise OSError(errno.EHOSTUNREACH, "no answer")
        return real(path)

    monkeypatch.setattr(Path, "is_file", silent)
    assert sizes.resolve_bootstrap_size(LLM).source == "estimate"
    errors, _said, _overall = _load({LLM})
    assert FILES[1] in errors[0] and len(home.asked) == 3


def test_a_file_that_may_not_be_read(home, share, monkeypatch) -> None:
    source, real = share / FILES[1], open

    def refuse(path, mode):
        if Path(path) == source:
            raise PermissionError
        return real(path, mode)

    monkeypatch.setattr(bootstrap_model_folder, "open", refuse, raising=False)
    errors, _said, _overall = _load({LLM})
    assert len(home.asked) == 1 and FILES[1] in errors[0]


def test_not_enough_room(home, share, monkeypatch) -> None:
    """A download would need the same room, so there is none."""
    class Full(io.BytesIO):
        def write(self, _data):
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    real = open

    def opened(path, mode):
        if mode == "wb":
            real(path, mode).close()
            return Full()
        return real(path, mode)

    monkeypatch.setattr(bootstrap_model_folder, "open", opened, raising=False)
    bootstrap_model_folder._miss(home.models / "llm" / "earlier.gguf", "a download from Settings")
    errors, _said, _overall = _load({LLM})
    assert home.asked == [] and len(errors) == 1 and os.strerror(errno.ENOSPC) in errors[0] and "not in the folder" not in errors[0]
    assert _files(home.models) == {}


def test_bytes_that_are_given_up_dont_count() -> None:
    from core.bootstrap_download_progress import BootstrapDownloadProgress

    seen = []
    progress = BootstrapDownloadProgress({"m": 100}, seen.append)
    progress.begin_model("m")
    progress.file_started(100)
    progress.add_bytes(40)
    progress.file_given_up()
    progress.file_started(100)
    progress.add_bytes(50)
    assert seen == [0.4, 0.5]
