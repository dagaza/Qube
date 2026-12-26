"""The user's own connections to servers (external inference plan, C8a; CD7, CD23, CD50)."""
from __future__ import annotations

import json
import logging
import threading
import time
import uuid

import pytest

import workers.llm_worker as llm_worker
from core import app_settings
from core.inference.connections import BUILTINS, LMSTUDIO_ID, OLLAMA_ID, AddressRefused, ConnectionStore, InferenceConnection, clean_address
from core.settings_section_reset import reset_settings_section
from core.settings_store import SettingsStore, get_settings_store
from tests.external_engine_bench import ExternalBench, worker_log
from tests.fixtures.fake_inference_server import FakeInferenceServer, Pause, finish, stream, text
from ui.views.settings.handlers.ai_models import provider_label

LMSTUDIO, OLLAMA = BUILTINS[LMSTUDIO_ID], BUILTINS[OLLAMA_ID]
KEYS = (app_settings.KEY_INFERENCE_CONNECTIONS, app_settings.KEY_INFERENCE_ACTIVE_CONNECTION_ID)
URL = "https://models.example.com/v1"


@pytest.fixture
def store():
    def clear():
        for key in KEYS:
            get_settings_store().remove(key)

    clear()
    yield ConnectionStore()
    clear()


def _saved() -> dict:
    """What the settings file holds."""
    return json.loads(get_settings_store().user_path.read_text(encoding="utf-8")).get(app_settings.KEY_INFERENCE_CONNECTIONS, {})


def _write(entries: dict) -> None:
    """As if the user had edited the settings file."""
    path = get_settings_store().user_path
    path.write_text(json.dumps({app_settings.KEY_INFERENCE_CONNECTIONS: entries}), encoding="utf-8")
    assert get_settings_store().reload_from_disk().ok


# ---------------------------------------------------------------- addresses


@pytest.mark.parametrize(("typed", "saved"), [
    ("https://models.example.com", "https://models.example.com/v1"),
    ("  https://Models.Example.com/  ", "https://models.example.com/v1"),
    ("HTTP://192.0.2.7:8000", "http://192.0.2.7:8000/v1"),
    ("http://192.0.2.7:8000/v1/", "http://192.0.2.7:8000/v1"),
    ("http://192.0.2.7:8000/v1/chat/completions", "http://192.0.2.7:8000/v1"),
    ("https://example.com/Team-A/openai", "https://example.com/Team-A/openai"),
    ("https://example.com/openai/v1/", "https://example.com/openai/v1"),
    ("http://[2001:DB8::1]:8000", "http://[2001:db8::1]:8000/v1"),
    ("http://localhost:1234", "http://localhost:1234/v1"),
])
def test_an_address_as_it_is_saved(typed, saved) -> None:
    assert clean_address(typed) == saved == clean_address(saved)


@pytest.mark.parametrize("typed", [
    "https://name:hidden@example.com/v1", "https://hidden@example.com", "https://:hidden@example.com", "https://example.com/v1?key=hidden",
    "https://example.com/v1#hidden", "https://example.com?hidden",
])
def test_an_address_with_a_secret_is_refused(store, typed) -> None:
    with pytest.raises(AddressRefused) as refused:
        store.add(typed)
    assert "sign-in" in str(refused.value) and "hidden" not in str(refused.value)
    own = store.add(URL)
    with pytest.raises(AddressRefused):
        store.update(own.id, base_url=typed)
    assert _saved() == {own.id: {"base_url": URL}}


@pytest.mark.parametrize("typed", ["", "   ", "models.example.com", "192.0.2.7:8000", "ftp://example.com", "https://", "http://[::1", "http://example.com:99999",
                                   "http://example.com:0", "http://example.com:port", "https://exa mple.com", "https://example.com/v1\nHost: x",
                                   "https://example.com\\v1", None])
def test_what_is_no_address(store, typed) -> None:
    with pytest.raises(AddressRefused, match="isn't a server's address"):
        store.add(typed)
    assert app_settings.get_inference_connections() == {}


# ---------------------------------------------------------------- add, edit, delete


def test_a_round_trip(store) -> None:
    own = store.add("https://models.example.com/", label=" Company ", server_type="vllm", model="big", sampling_mode="model_defaults", context_tokens=16384,
                    connect_timeout_s=5, stall_timeout_s=60.5, wall_timeout_s=300)
    assert own == InferenceConnection(own.id, "Company", "vllm", URL, "big", "model_defaults", 16384, 5, 60.5, 300) and uuid.UUID(own.id)
    again = SettingsStore(user_path=get_settings_store().user_path)  # after a restart
    assert again.get(app_settings.KEY_INFERENCE_CONNECTIONS) == _saved() == {own.id: {
        "label": "Company", "server_type": "vllm", "base_url": URL, "model": "big", "sampling_mode": "model_defaults", "context_tokens": 16384,
        "connect_timeout_s": 5, "stall_timeout_s": 60.5, "wall_timeout_s": 300}}
    assert store.all() == [LMSTUDIO, OLLAMA, own] and store.find(own.id) == own


def test_an_address_is_enough(store) -> None:
    own = store.add("https://models.example.com:8443")
    assert (own.label, own.server_type, own.model, own.sampling_mode) == ("models.example.com", "auto", "", "auto")
    assert _saved() == {own.id: {"base_url": "https://models.example.com:8443/v1"}}


def test_an_edit(store) -> None:
    own, other = store.add(URL, label="B", model="m"), store.add(URL, label="a")
    assert [c.label for c in store.all()] == ["LM Studio", "Ollama", "a", "B"]
    assert store.update(own.id, label="C", context_tokens=8192, model=None) == InferenceConnection(own.id, "C", "auto", URL, context_tokens=8192)
    assert store.update(own.id, context_tokens=None) == InferenceConnection(own.id, "C", "auto", URL) and store.find(other.id) == other
    assert store.set_model(own.id, " x ").model == "x" and store.set_model(own.id, "").model == ""
    assert _saved()[own.id] == {"label": "C", "base_url": URL}


@pytest.mark.parametrize("values", [{"context_tokens": 0}, {"context_tokens": 1.5}, {"context_tokens": True}, {"context_tokens": "8192"}, {"stall_timeout_s": -1},
                                    {"wall_timeout_s": float("inf")}, {"connect_timeout_s": float("nan")}, {"sampling_mode": "other"}, {"label": 5}])
def test_a_value_that_can_not_be_used(store, values) -> None:
    own = store.add(URL)
    for change in (lambda: store.update(own.id, **values), lambda: store.add(URL, **values)):
        with pytest.raises(ValueError):
            change()
    assert _saved() == {own.id: {"base_url": URL}}


def test_a_field_that_does_not_exist(store) -> None:
    with pytest.raises(TypeError, match="api_key"):
        store.add(URL, api_key="made-up")
    assert app_settings.get_inference_connections() == {}, "a key can't get in by mistake"


def test_the_built_in_ones_can_not_be_edited_or_deleted(store) -> None:
    for change in (lambda i: store.update(i, label="x"), store.remove):
        for unknown in (LMSTUDIO_ID, "builtin:other", "nothing"):
            with pytest.raises(KeyError):
                change(unknown)


def test_deleting_the_one_in_use(store) -> None:
    own, other = store.add(URL), store.add(URL)
    assert store.set_active(own.id) == store.active() == own
    store.remove(other.id)
    assert store.active() == own
    store.remove(own.id)
    assert store.active() == LMSTUDIO and app_settings.get_inference_active_connection_id() == "" and app_settings.get_inference_connections() == {}


# ---------------------------------------------------------------- the settings file


def test_what_can_not_be_read_is_skipped_and_kept(store) -> None:
    damaged = {"a": "https://models.example.com/v1", "b": None, "c": [1], "d": {}, "e": {"base_url": 5}, "f": {"base_url": "https://name:made-up@example.com/v1"},
               "builtin:later": {"base_url": URL}, OLLAMA_ID: 7}
    _write({**damaged, "good": {"base_url": URL, "label": "Good"}})
    assert [c.label for c in store.all()] == ["LM Studio", "Ollama", "Good"]
    for name in damaged.keys() - {OLLAMA_ID}:
        assert store.find(name) is None
        with pytest.raises(KeyError):
            store.set_active(name)
    store.set_model("good", "m")
    assert _saved() == {**damaged, "good": {"base_url": URL, "label": "Good", "model": "m"}}


def test_a_field_that_can_not_be_read_counts_as_not_there(store) -> None:
    entry = {"base_url": "https://models.example.com", "label": 5, "server_type": None, "sampling_mode": "newer", "context_tokens": "many", "stall_timeout_s": -1,
             "tls": {"ca": "file"}}
    _write({"mine": entry})
    assert store.find("mine") == InferenceConnection("mine", "models.example.com", "auto", URL)
    store.update("mine", model="m")
    assert _saved()["mine"] == {**entry, "model": "m"}, "a newer version's fields stay"


def test_the_settings_of_an_older_version(store) -> None:
    _write({OLLAMA_ID: {"model": "qwen3:0.6b"}})
    assert [c.model for c in store.all()] == ["", "qwen3:0.6b"]


def test_a_copy_is_handed_out(store) -> None:
    store.learn(OLLAMA, "m", context_tokens=4096)
    app_settings.get_inference_connections()[OLLAMA_ID]["learned"]["models"]["m"]["context_tokens"] = 1
    store.capabilities(OLLAMA, "m")["context_tokens"] = 1
    assert store.capabilities(OLLAMA, "m") == {"context_tokens": 4096}


def test_resetting_the_page_keeps_the_users_own(store) -> None:
    own = store.add(URL, label="Mine", model="big", context_tokens=8192)
    store.learn(own, "big", system_ok=False)
    store.learn(OLLAMA, "x", context_tokens=4096)
    store.set_model(OLLAMA_ID, "x")
    store.set_active(own.id)
    changed = reset_settings_section("ai.models")
    assert set(KEYS) <= changed and store.active() == LMSTUDIO and store.all() == [LMSTUDIO, OLLAMA, own]
    assert store.capabilities(own, "big") == {"system_ok": False} and store.capabilities(OLLAMA, "x") == {}


# ---------------------------------------------------------------- what was learned


def test_what_was_learned_is_the_models_own(store) -> None:
    own, other = store.add(URL), store.add(URL)
    store.learn(own, "a", context_tokens=4096, system_ok=False)
    store.learn(own, "b", context_tokens=32768)
    store.learn(own, "a", context_tokens=8192, token_param="max_tokens", system_ok=None)
    assert store.capabilities(own, "a") == {"context_tokens": 8192, "token_param": "max_tokens"}
    assert store.capabilities(own, "b") == {"context_tokens": 32768}
    assert store.capabilities(own, "c") == store.capabilities(other, "a") == {}
    assert store.find(own.id) == own, "the connection itself is the same, so nothing is asked or opened again"


def test_a_new_address_is_a_new_server(store) -> None:
    own = store.add(URL)
    store.learn(own, "a", context_tokens=4096)
    store.update(own.id, label="Renamed", base_url="https://MODELS.example.com/v1/")
    assert store.capabilities(own, "a") == {"context_tokens": 4096}
    moved = store.update(own.id, base_url="https://other.example.com")
    assert store.capabilities(moved, "a") == {}
    store.learn(own, "a", context_tokens=4096)  # a turn that began before the edit
    assert store.capabilities(moved, "a") == {}


def test_nothing_is_learned_about_what_is_gone_or_has_no_name(store) -> None:
    own = store.add(URL)
    store.learn(own, "", context_tokens=4096)
    assert _saved() == {own.id: {"base_url": URL}}
    store.remove(own.id)
    store.learn(own, "a", context_tokens=4096)
    assert app_settings.get_inference_connections() == {}


def test_what_is_known_already_is_not_written_again(store, monkeypatch) -> None:
    store.learn(OLLAMA, "m", context_tokens=4096)
    monkeypatch.setattr(app_settings, "set_inference_connections", lambda _c: pytest.fail("written again"))
    store.learn(OLLAMA, "m", context_tokens=4096)


def test_a_turn_and_the_user_write_at_the_same_time(store, monkeypatch) -> None:
    own, write = store.add(URL), app_settings.set_inference_connections
    monkeypatch.setattr(app_settings, "set_inference_connections", lambda c: (time.sleep(0.002), write(c)))  # time for the others to read
    threads = [threading.Thread(target=lambda n=n: [store.learn(own, f"{n}-{i}", x=i) for i in range(15)]) for n in range(3)]
    threads.append(threading.Thread(target=lambda: [store.update(own.id, context_tokens=i + 1) for i in range(15)]))
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)
    assert store.find(own.id).context_tokens == 15 and len(_saved()[own.id]["learned"]["models"]) == 45


# ---------------------------------------------------------------- in use


def test_what_tells_connections_apart() -> None:
    assert [provider_label(c) for c in BUILTINS.values()] == ["LM Studio (Port 1234)", "Ollama (Port 11434)"]
    assert provider_label(InferenceConnection("x", "Mine", "auto", URL)) == "Mine (models.example.com)"
    assert provider_label(InferenceConnection("x", "Mine", "auto", "http://localhost/v1")) == "Mine (localhost)"


@pytest.fixture
def bench(_qube_app, store, tmp_path):
    with FakeInferenceServer() as server:
        bench = ExternalBench(server, tmp_path)
        bench.reset()
        yield bench


def test_a_connection_from_the_settings_answers(bench, store, caplog) -> None:
    caplog.set_level(logging.INFO, llm_worker.logger.name)
    _write({"mine": {"label": "My server", "base_url": bench.server.base_url.removesuffix("/v1"), "model": "m"}})
    said: list[str] = []
    bench.worker.status_update.connect(said.append)
    with worker_log() as log:
        bench.worker.set_active_connection("mine")
        turn = bench.ask()
    assert turn.saved_reply == "Hello there." and bench.server.requests[-1].body["model"] == "m"
    assert "cache_prompt" not in bench.server.requests[-1].body, "that is for LM Studio and llama-server"
    assert said == [f"Switched LLM Provider: My server (Port {bench.worker.connection.port})"] and not any(bench.server.base_url in m for m in log)


def test_an_address_never_gets_into_the_log(bench, store, caplog) -> None:
    caplog.set_level(logging.INFO, llm_worker.logger.name)
    own = store.add("https://models.example.com/secret-path/v1", label="Mine")
    with worker_log() as log:
        bench.worker.set_active_connection(own.id)
        assert bench.worker.connection == own
        _write({own.id: {"base_url": "https://name:made-up@models.example.com"}})
        app_settings.set_inference_active_connection_id(own.id)
        bench.worker.reload_connection()
    assert bench.worker.connection == LMSTUDIO and any("can't be used" in m for m in log) and any("go to Mine" in m for m in log)
    assert not any("example.com" in m or "made-up" in m for m in log)


def test_the_connections_own_time_limits(bench, store) -> None:
    bench.server.reply = stream(text("Half. "), Pause(4), text("Whole."), finish())
    own = store.add(bench.server.base_url, stall_timeout_s=0.3)
    bench.worker.set_active_connection(own.id)
    assert bench.ask().seconds < 2
    store.update(own.id, stall_timeout_s=None, wall_timeout_s=0.3)
    bench.server.reply = stream(*[text("word ")] * 3, Pause(0.6), text("late"), Pause(0.2), text("later"), finish())
    bench.worker.reload_connection()
    assert "later" not in bench.ask().shown
    assert bench.worker._turn_timeouts(own) == (bench.worker._STREAM_CONNECT_TIMEOUT, 0.3)
    assert bench.worker._turn_timeouts(store.update(own.id, connect_timeout_s=7)) == (7, bench.worker._STREAM_READ_TIMEOUT)
    assert bench.worker._turn_timeouts(LMSTUDIO) == (bench.worker._STREAM_CONNECT_TIMEOUT, bench.worker._STREAM_READ_TIMEOUT)
