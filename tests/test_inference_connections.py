"""Inference connections, their settings, and what every request carries (external inference plan, C2a)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from core import app_settings
from core.inference.capabilities import defaults_for, request_fields, uses_prompt_cache
from core.inference.connections import BUILTINS, LMSTUDIO_ID, NO_CONNECTION, OLLAMA_ID, ConnectionStore, InferenceConnection
from core.settings_section_reset import reset_settings_section
from core.settings_store import get_settings_store

LMSTUDIO, OLLAMA = BUILTINS[LMSTUDIO_ID], BUILTINS[OLLAMA_ID]


@pytest.fixture
def store():
    def clear():
        for key in (app_settings.KEY_INFERENCE_CONNECTIONS, app_settings.KEY_INFERENCE_ACTIVE_CONNECTION_ID):
            get_settings_store().remove(key)

    clear()
    yield ConnectionStore()
    clear()


def test_without_a_choice_requests_go_where_they_always_went(store) -> None:
    assert store.active() == LMSTUDIO and LMSTUDIO.chat_url == "http://127.0.0.1:1234/v1/chat/completions"
    assert OLLAMA.chat_url == "http://127.0.0.1:11434/v1/chat/completions" and OLLAMA.server_url == "http://127.0.0.1:11434"


def test_a_choice_is_saved(store) -> None:
    assert store.set_active(OLLAMA_ID) == OLLAMA
    assert store.set_model(OLLAMA_ID, " qwen3:0.6b ").model == "qwen3:0.6b"
    saved = json.loads(get_settings_store().user_path.read_text(encoding="utf-8"))
    assert saved[app_settings.KEY_INFERENCE_ACTIVE_CONNECTION_ID] == OLLAMA_ID
    assert saved[app_settings.KEY_INFERENCE_CONNECTIONS] == {OLLAMA_ID: {"model": "qwen3:0.6b"}}
    assert store.active().model == "qwen3:0.6b" and store.get(LMSTUDIO_ID) == LMSTUDIO
    assert store.set_model(OLLAMA_ID, "") == OLLAMA and app_settings.get_inference_connections() == {}


def test_what_this_version_does_not_know_is_kept(store) -> None:
    newer = {"my-server": {"base_url": "https://llm.example.com/v1"}, OLLAMA_ID: {"model": "a", "sampling_mode": "auto"}}
    app_settings.set_inference_connections(newer)
    store.set_model(OLLAMA_ID, "b")
    assert app_settings.get_inference_connections() == {**newer, OLLAMA_ID: {"model": "b", "sampling_mode": "auto"}}
    store.set_model(OLLAMA_ID, "")
    assert app_settings.get_inference_connections()[OLLAMA_ID] == {"sampling_mode": "auto"}


@pytest.mark.parametrize("entry", ["text", None, [], {"model": 5}, {"model": None}, {"model": "  "}])
def test_a_spoiled_settings_file_gives_the_built_in(store, entry) -> None:
    app_settings.set_inference_connections({OLLAMA_ID: entry})
    assert store.get(OLLAMA_ID) == OLLAMA
    assert store.set_model(OLLAMA_ID, "x").model == "x"


def test_an_unknown_connection(store) -> None:
    app_settings.set_inference_active_connection_id("my-server")
    assert store.active() == NO_CONNECTION and "isn't available any more" in store.why_none(), "no other server gets the chats unasked"
    assert not NO_CONNECTION.own and not NO_CONNECTION.managed and store.find(NO_CONNECTION.id) is None
    for change in (lambda: store.set_active("my-server"), lambda: store.set_model("my-server", "x")):
        with pytest.raises(KeyError):
            change()


def test_resetting_the_page_resets_the_connection(store) -> None:
    store.set_active(OLLAMA_ID)
    store.set_model(OLLAMA_ID, "x")
    reset_settings_section("ai.models")
    assert store.active() == LMSTUDIO and store.get(OLLAMA_ID) == OLLAMA


def test_what_every_request_carries() -> None:
    assert request_fields(LMSTUDIO) == {"cache_prompt": False}
    assert request_fields(InferenceConnection("x", "x", "lmstudio", LMSTUDIO.base_url, "m")) == {"cache_prompt": False, "model": "m"}
    assert request_fields(InferenceConnection("x", "x", "ollama", OLLAMA.base_url, "m")) == {"model": "m"}
    assert request_fields(InferenceConnection("x", "x", "llamacpp", "http://192.0.2.7:8080/v1", "m")) == {"model": "m"}
    assert request_fields(InferenceConnection("x", "x", "something new", LMSTUDIO.base_url)) == {}


def test_the_prompt_cache_is_llama_cpp_s_on_this_computer() -> None:
    assert uses_prompt_cache(LMSTUDIO) and not uses_prompt_cache(OLLAMA)
    assert not uses_prompt_cache(InferenceConnection("x", "x", "lmstudio", "http://192.0.2.7:1234/v1"))
    assert defaults_for("ollama").model_required and not defaults_for("lmstudio").model_required


def test_the_package_needs_no_qt() -> None:
    code = ("import importlib, pkgutil, sys, core.inference as package; "
            "[importlib.import_module(f'core.inference.{m.name}') for m in pkgutil.iter_modules(package.__path__)]; "
            "sys.exit('core.inference.client' not in sys.modules or any(m.startswith('PyQt6') for m in sys.modules))")
    assert subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parent.parent, timeout=60).returncode == 0
