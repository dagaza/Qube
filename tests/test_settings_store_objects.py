"""Settings that are JSON objects survive a save and a restart, with the real store and schema.

The store used to turn every value inside an object into a number and drop what wasn't one. That is right for the
wake-word thresholds, but it lost the API keys of the knowledge providers, and no test saw it: theirs used a fake store.
"""
from __future__ import annotations

import json

import pytest

from core import app_settings
from core.knowledge.connectors.rest_json import _auth_headers
from core.knowledge.credentials import CredentialMode, clear_provider_api_key, resolve_credential, set_provider_api_key
from core.settings_store import SettingsStore, bundled_settings_schema_path

SAMPLES = {
    "qube.inference.connections": {"builtin:ollama": {"model": "qwen3:0.6b"}},
    "qube.inference.consents": {"my-server": {"address": "0" * 64, "place": "private"}},
    "qube.knowledge.source_preferences": {"scientific_evidence": ["pubmed"]},
    "qube.knowledge.provider_credentials": {"openalex": {"api_key": "made-up"}},
    "qube.wakeword.thresholds": {"hey_qube": 0.4},
}


@pytest.fixture
def new_store(tmp_path):
    """Opens the same settings file again, as a restart does."""
    return lambda: SettingsStore(user_path=tmp_path / "settings.json")


@pytest.fixture
def store(new_store, monkeypatch):
    for name in ("QUBE_OPENALEX_API_KEY", "QUBE_KNOWLEDGE_FIXTURES", "QUBE_KNOWLEDGE_USE_KEYRING"):
        monkeypatch.delenv(name, raising=False)
    opened = [new_store()]
    monkeypatch.setattr(app_settings, "_store", lambda: opened[0])
    return opened


def test_every_object_setting_has_a_sample() -> None:
    schema = json.loads(bundled_settings_schema_path().read_text(encoding="utf-8"))
    assert {k for k, entry in schema.items() if entry.get("type") == "object"} == set(SAMPLES)


@pytest.mark.parametrize("key", SAMPLES)
def test_an_object_setting_survives_a_restart(new_store, key) -> None:
    first = new_store()
    first.set(key, SAMPLES[key])
    assert first.get(key) == SAMPLES[key]
    second = new_store()
    assert second.get(key) == SAMPLES[key]
    second.set("qube.ui.language", "american")
    assert new_store().get(key) == SAMPLES[key], "saving another setting keeps it"


@pytest.mark.parametrize("provider", ["openalex", "configured:my-source"])
def test_a_provider_s_key_is_there_after_a_restart(store, new_store, provider) -> None:
    set_provider_api_key(provider, "made-up")
    store[0] = new_store()
    credential = resolve_credential(provider)
    assert (credential.mode, credential.secret) == (CredentialMode.USER_KEY, "made-up")
    clear_provider_api_key(provider)
    store[0] = new_store()
    assert resolve_credential(provider).secret is None
    assert "made-up" not in store[0].user_path.read_text(encoding="utf-8")


def test_a_custom_source_sends_its_key(store) -> None:
    """Looking the key up ended in a NameError, so a custom source with a key could never answer."""
    auth = {"type": "bearer", "credential_ref": "my-source"}
    assert _auth_headers(auth) == {}
    set_provider_api_key("configured:my-source", "made-up")
    assert _auth_headers(auth) == {"Authorization": "Bearer made-up"}


def test_a_spoiled_entry_is_dropped_alone(new_store) -> None:
    new_store().user_path.write_text(
        json.dumps({"qube.knowledge.provider_credentials": {"openalex": "text", "ncbi": {"api_key": "made-up"}, "x": 5}}), encoding="utf-8"
    )
    assert new_store().get("qube.knowledge.provider_credentials") == {"ncbi": {"api_key": "made-up"}}
