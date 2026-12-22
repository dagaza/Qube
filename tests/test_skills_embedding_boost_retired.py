"""The skill embedding boost is retired (U20; UD15, UD89): its module is gone, and an older settings file that still
holds the key loads without a notice, the key ignored."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from unittest.mock import patch

from core.app_settings import get_skill_settings
from core.settings_store import SettingsStore, bundled_settings_schema_path

_KEY = "qube.skills.embedding_boost_enabled"


def _store(tmp_path: Path, payload: dict) -> SettingsStore:
    user_path = tmp_path / "settings.json"
    user_path.write_text(json.dumps(payload), encoding="utf-8")
    with patch.object(SettingsStore, "_migrate_from_qsettings", return_value=False):
        return SettingsStore(user_path=user_path, schema_path=bundled_settings_schema_path())


def test_an_older_settings_file_with_the_key_loads_without_a_notice(tmp_path: Path) -> None:
    store = _store(tmp_path, {_KEY: False, "qube.skills.max_active_skills": 2})
    result = store.reload_from_disk()
    assert result.ok
    assert result.skipped_keys == [] and result.invalid_values == []
    assert store.get("qube.skills.max_active_skills") == 2


def test_the_settings_editor_accepts_the_key(tmp_path: Path) -> None:
    check = _store(tmp_path, {}).validate_json_text(json.dumps({_KEY: True}))
    assert check.ok and check.skipped_keys == [] and check.invalid_values == []


def test_the_schema_says_the_key_is_retired() -> None:
    entry = json.loads(bundled_settings_schema_path().read_text(encoding="utf-8"))[_KEY]
    assert entry["description"].startswith("Retired and ignored.")


def test_skill_settings_no_longer_carry_it() -> None:
    assert not hasattr(get_skill_settings(), "embedding_boost_enabled")
    assert importlib.util.find_spec("core.skills.centroids") is None
