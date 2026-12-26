"""Windows: Qube's files are in two folders, and a backup must hold and restore both.

The settings and several support files are in ``~/.qube``, the rest in ``%LOCALAPPDATA%\\Qube``. Backups looked only in
the second one. These tests give Qube the two folders on every platform.
"""

from __future__ import annotations

import json
import sqlite3
import types
import zipfile
from pathlib import Path

import pytest

import core.paths
from core import app_settings
from core.state_backup.export import export_state_backup
from core.state_backup.import_backup import restore_state_backup
from core.state_backup.manifest import BACKUP_MANIFEST_NAME
from core.state_backup.paths import ESSENTIAL_DIRECTORIES, ESSENTIAL_ROOT_FILES, live_path
from core.state_backup.scheduler import run_auto_backup_if_due
from core.state_backup.storage_summary import estimate_backup_uncompressed_bytes

IN_HOME = (
    "settings.json", "model_overrides.json", "prompt_layout_overrides.json", "user_profile.json", "memory_negatives.json",
    "notification_history.json", "system_data/runtime.json", "companion/mood_state.json",
)
IN_DATA_ROOT = (
    "instruction_profiles.json", "composer_recent_tokens.json", "help_corpus_state.json", "data/lancedb/part",
    "knowledge/presets/mine.json", "integrations/one/state.json", "themes/mine.json",
)


@pytest.fixture
def folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    home, local = tmp_path / "home", tmp_path / "home" / "AppData" / "Local"
    for variable in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(variable, str(home))
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    monkeypatch.setattr(core.paths, "sys", types.SimpleNamespace(platform="win32"))
    (home / ".qube").mkdir(parents=True)
    assert core.paths.user_data_root() == local / "Qube" and core.paths.home_data_root() == home / ".qube"
    return types.SimpleNamespace(home=home / ".qube", data=local / "Qube")


def _fill(folders, text: str) -> None:
    for folder, names in ((folders.home, IN_HOME), (folders.data, IN_DATA_ROOT)):
        for name in names:
            path = folder / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"from": text}), encoding="utf-8")
    with sqlite3.connect(folders.data / "qube_data.db") as db:
        db.execute("CREATE TABLE IF NOT EXISTS chats (title TEXT)")
        db.execute("DELETE FROM chats")
        db.execute("INSERT INTO chats VALUES (?)", (text,))
    db.close()


def _found(folders) -> dict[str, str]:
    """What each file says, at the place where Qube reads it."""
    places = {**{n: folders.home / n for n in IN_HOME}, **{n: folders.data / n for n in IN_DATA_ROOT}}
    return {n: json.loads(p.read_text(encoding="utf-8"))["from"] if p.is_file() else "missing" for n, p in places.items()}


def _all(text: str) -> dict[str, str]:
    return dict.fromkeys((*IN_HOME, *IN_DATA_ROOT), text)


def test_a_backup_holds_both_folders_and_restores_each_file_to_its_place(folders, tmp_path) -> None:
    _fill(folders, "before")
    backup = tmp_path / "state.qube-backup.zip"
    assert export_state_backup(backup).ok
    with zipfile.ZipFile(backup) as archive:
        assert set(archive.namelist()) == {*IN_HOME, *IN_DATA_ROOT, "qube_data.db", BACKUP_MANIFEST_NAME}
    _fill(folders, "after")
    result = restore_state_backup(backup)
    assert result.ok and _found(folders) == _all("before")
    assert not [n for n in IN_HOME if (folders.data / n).exists()]
    # The safety copy holds both folders, too: restoring it undoes the restore.
    assert result.pre_restore_backup.parent == folders.data / "backups"
    assert restore_state_backup(result.pre_restore_backup, create_pre_restore_snapshot=False).ok
    assert _found(folders) == _all("after")


def test_an_automatic_backup_holds_both_folders(folders, monkeypatch) -> None:
    _fill(folders, "before")
    kept: dict[str, str] = {}
    monkeypatch.setattr(app_settings, "get_backup_auto_enabled", lambda: True)
    monkeypatch.setattr(app_settings, "get_backup_last_run_at", lambda: "")
    for name in ("at", "status", "path"):
        monkeypatch.setattr(app_settings, f"set_backup_last_run_{name}", lambda value, n=name: kept.update({n: value}))
    result = run_auto_backup_if_due()
    assert result.ok and result.ran and kept["status"] == "success"
    with zipfile.ZipFile(result.destination) as archive:
        assert set(IN_HOME) <= set(archive.namelist())


def test_a_backup_from_linux_goes_to_both_folders(folders, tmp_path) -> None:
    linux = tmp_path / "linux"
    _fill(types.SimpleNamespace(home=linux, data=linux), "linux")
    backup = tmp_path / "linux.qube-backup.zip"
    assert export_state_backup(backup, user_data_root=linux).ok
    _fill(folders, "windows")
    assert restore_state_backup(backup, create_pre_restore_snapshot=False).ok
    assert _found(folders) == _all("linux")


def test_an_older_windows_backup_leaves_the_missing_files_as_they_are(folders, tmp_path) -> None:
    old = tmp_path / "old"
    _fill(types.SimpleNamespace(home=tmp_path / "elsewhere", data=old), "old")
    backup = tmp_path / "old.qube-backup.zip"
    assert export_state_backup(backup, user_data_root=old).ok
    _fill(folders, "now")
    assert restore_state_backup(backup, create_pre_restore_snapshot=False).ok
    assert _found(folders) == {**dict.fromkeys(IN_HOME, "now"), **dict.fromkeys(IN_DATA_ROOT, "old")}


def test_files_left_by_an_earlier_restore_are_not_taken_for_the_settings(folders, tmp_path) -> None:
    _fill(folders, "in use")
    (folders.data / "settings.json").write_text('{"from": "left over"}', encoding="utf-8")
    backup = tmp_path / "state.qube-backup.zip"
    assert export_state_backup(backup).ok
    with zipfile.ZipFile(backup) as archive:
        assert json.loads(archive.read("settings.json")) == {"from": "in use"}


def test_settings_alone_are_worth_a_backup(folders, tmp_path) -> None:
    (folders.home / "settings.json").write_text("{}", encoding="utf-8")
    assert export_state_backup(tmp_path / "state.qube-backup.zip").ok


def test_the_estimate_counts_both_folders(folders) -> None:
    _fill(folders, "x")
    before = estimate_backup_uncompressed_bytes()
    (folders.home / "user_profile.json").write_bytes(b"x" * 5000)
    assert estimate_backup_uncompressed_bytes() > before + 4900


def test_the_folders_are_the_ones_the_rest_of_qube_uses(folders) -> None:
    """Fails when a file moves to the other folder and the backup isn't told."""
    from core import memory_negative_list, model_override_store, notification_history, prompt_layout_store
    from core.companion_cognition import message_library, variety
    from core.help_corpus_seed import user_help_corpus_state_path
    from core.settings_store import default_user_settings_path
    from core.system_capabilities_store import default_system_data_dir
    from core.user_instructions.store import InstructionStore
    from core.user_profile import default_user_profile_path

    for name, path in {
        "settings.json": default_user_settings_path(),
        "memory_negatives.json": memory_negative_list._default_path(),
        "user_profile.json": default_user_profile_path(),
        "system_data": default_system_data_dir(),
        "companion/messages.json": message_library.default_user_messages_path(),
        "companion/variety_state.json": variety._default_state_path(),
        "help_corpus_state.json": user_help_corpus_state_path(),
        "instruction_profiles.json": InstructionStore().path,
    }.items():
        assert live_path(name) == Path(path), name
    # These three are worked out once, when Qube starts.
    for path in (model_override_store.OVERRIDE_PATH, prompt_layout_store.OVERRIDE_PATH, notification_history._HISTORY_PATH):
        assert Path(path).parent.name == ".qube" and live_path(Path(path).name).parent == folders.home


def test_on_linux_and_macos_there_is_one_folder(folders, monkeypatch) -> None:
    monkeypatch.setattr(core.paths, "sys", types.SimpleNamespace(platform="linux"))
    for name in (*ESSENTIAL_ROOT_FILES, *ESSENTIAL_DIRECTORIES):
        assert live_path(name) == folders.home / name
