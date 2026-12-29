"""Signing in to a server with a key (external inference plan, C8b; CV4)."""
from __future__ import annotations

import json
import logging
import sys
import threading
import types

import pytest

from core import app_settings
from core.inference import secrets
from core.inference.client import inference_client
from core.inference.connections import LMSTUDIO_ID, AuthSpec, ConnectionStore, InferenceConnection
from core.inference.discovery import list_models, load_model, what_is_loaded
from core.inference.errors import RequestFailed
from core.llm_execution_contract import PrimaryEngineTask
from core.paths import user_data_root
from core.settings_store import get_settings_store
from tests.external_engine_bench import ExternalBench
from tests.fixtures.fake_inference_server import FakeInferenceServer, completion, error, finish, stream, text
from tests.test_external_server_switch import _research
from workers.llm_worker import _unless, one_server

KEY, OTHER = "made-up-key-1234567890", "another-made-up-key-0987"
BEARER, HEADER = AuthSpec("bearer"), AuthSpec("header", "X-API-Key")
JOB = {"task": PrimaryEngineTask.memory_extraction, "system": "s", "user": "u"}


@pytest.fixture
def bench(_qube_app, tmp_path):
    """A server that asks for a key, and a connection of the user's own to it, without one."""
    with FakeInferenceServer() as server:
        bench = ExternalBench(server, tmp_path)
        bench.reset()
        server.api_key = KEY
        yield bench
    for name in (app_settings.KEY_INFERENCE_CONNECTIONS, app_settings.KEY_INFERENCE_ACTIVE_CONNECTION_ID):
        get_settings_store().remove(name)
    (user_data_root() / "secrets" / "inference.json").unlink(missing_ok=True)
    secrets._from_keychain.clear()
    secrets._seen.clear()


def _use(bench: ExternalBench, auth: AuthSpec, *, key: str = KEY, **values) -> InferenceConnection:
    own = ConnectionStore().add(bench.server.base_url, label="My server", auth=auth, **values)
    if key:
        secrets.store(own.id, key)
    bench.server.key_header = auth.header or "Authorization"
    bench.worker.set_active_connection(own.id)
    return own


def _signed(bench: ExternalBench) -> set[str | None]:
    """What came in the header for the key, over all requests of every kind."""
    return {r.headers.get(bench.server.key_header) for r in bench.server._requests}


# ---------------------------------------------------------------- every request


@pytest.mark.parametrize(("auth", "sent"), [(BEARER, f"Bearer {KEY}"), (HEADER, KEY)], ids=["bearer", "header"])
def test_every_kind_of_request(bench, monkeypatch, auth, sent) -> None:
    own = _use(bench, auth, model="m")
    assert bench.ask().saved_reply == "Hello there."
    whole, streamed = completion("Fine."), stream(text("Fine."), finish())
    bench.server.reply = lambda handler, body: (streamed if body.get("stream") else whole)(handler, body)
    assert bench.worker.generate(**JOB) == "Fine."
    assert bench.worker.generate_with_progress(**JOB).text == "Fine."
    asked = len(bench.server.requests)
    result = _research(bench, monkeypatch, lambda: None)[0]
    assert len(bench.server.requests) > asked + 1 and (result["diagnostics"]["synthesis_applied"] or result["synthesis_status"])
    assert [m.id for m in list_models(own)] == ["test-model"]
    assert _signed(bench) == {sent}
    assert KEY not in get_settings_store().user_path.read_text(encoding="utf-8")


@pytest.mark.parametrize("server_type", ["lmstudio", "ollama"])
def test_the_servers_own_pages(bench, server_type) -> None:
    own = _use(bench, BEARER, server_type=server_type, model="m")
    bench.server.pages.update({"/api/v0/models": {"data": [{"id": "m", "type": "llm", "state": "loaded", "loaded_context_length": 4096}]},
                               "/api/ps": {"models": [{"name": "m:latest", "context_length": 4096}]}, "/api/generate": lambda h, _b: h.send_json(200, {})})
    assert what_is_loaded(own).window == 4096 and list_models(own)
    if server_type == "ollama":
        load_model(own, timeouts=(2, 2))
    assert _signed(bench) == {f"Bearer {KEY}"} and len({r.path for r in bench.server._requests}) > 1


def test_without_a_sign_in_nothing_is_added(bench) -> None:
    own = _use(bench, AuthSpec())  # a key is stored, but the connection doesn't sign in
    turn = bench.ask()
    assert _signed(bench) == {None} and turn.saved_reply is None and turn.notices[-1]["message"] == "My server rejected the credentials (401)."
    assert "auth" not in app_settings.get_inference_connections()[own.id]


def test_a_new_key_counts_from_the_next_request_on(bench) -> None:
    own = _use(bench, BEARER, key=OTHER)
    turn = bench.ask()
    assert turn.notices[-1]["error_kind"] == "AuthRejected" and OTHER not in str(turn.notices)
    secrets.store(own.id, KEY)
    assert bench.ask().saved_reply == "Hello there."


def test_a_key_from_the_environment(bench, monkeypatch) -> None:
    monkeypatch.setenv("MY_SERVER_KEY", KEY)
    _use(bench, AuthSpec("bearer", env_var="MY_SERVER_KEY"), key=OTHER)
    assert bench.ask().saved_reply == "Hello there." and _signed(bench) == {f"Bearer {KEY}"}


# ---------------------------------------------------------------- no key


@pytest.mark.parametrize(("auth", "words"), [
    (BEARER, "My server needs a key, but none is stored. Enter it in Settings → AI & Models: click the cogwheel next to Connection."),
    (AuthSpec("header", "X-API-Key", "NOT_SET_HERE"), "My server needs a key, but NOT_SET_HERE isn't set, and none is stored. "
     "Enter it in Settings → AI & Models: click the cogwheel next to Connection."),
])
def test_a_missing_key_is_said_before_anything_is_sent(bench, auth, words) -> None:
    own = _use(bench, auth, key="", server_type="ollama")
    turn = bench.ask()
    assert turn.notices[-1]["message"] == words and turn.notices[-1]["error_kind"] == "NoKey" and turn.saved_reply is None
    assert bench.worker.generate(**JOB) == bench.worker.generate_with_progress(**JOB).text == ""
    for ask in (lambda: list_models(own), lambda: inference_client.complete(own, {}, timeouts=(1, 1))):
        with pytest.raises(RequestFailed):
            ask()
    assert bench.server._requests == [] and bench.server.connections == 0


class _LockedKeychain:
    """Its prompt is open until ``answered`` is set. Then the user has dismissed it, or unlocked the keychain."""

    def __init__(self, key: str = "") -> None:
        self.key, self.prompts, self.answered = key, 0, threading.Event()

    def get_password(self, _service: str, _user: str) -> str:
        self.prompts += 1
        self.answered.wait(10)
        if not self.key:
            raise RuntimeError("Failed to unlock the collection!")
        return self.key


@pytest.fixture
def locked(bench, monkeypatch) -> _LockedKeychain:
    own = _use(bench, BEARER, key="")
    keychain = _LockedKeychain()
    monkeypatch.setitem(sys.modules, "keyring", types.SimpleNamespace(get_keyring=lambda: keychain))
    secrets._write({own.id: {"stored": secrets.KEYCHAIN}})
    yield keychain
    keychain.answered.set()


def test_a_dismissed_prompt_does_not_come_back_in_the_same_turn(bench, locked) -> None:
    locked.answered.set()
    turn = bench.ask()
    assert locked.prompts == 1 and turn.notices[-1]["message"].startswith("My server: The key couldn't be read: the system's keychain is locked")
    bench.ask()
    assert locked.prompts == 2, "but in the next"
    bench.worker.generate(**JOB)
    assert locked.prompts == 3 and bench.server._requests == []


def test_a_research_run_asks_once(bench, locked) -> None:
    locked.answered.set()
    with one_server(bench.worker):
        assert [bench.worker.generate(**JOB), bench.worker.generate_with_progress(**JOB).text, bench.worker.generate(**JOB)] == ["", "", ""]
    assert locked.prompts == 1


def test_stop_while_the_keychain_waits_for_the_user(bench, locked) -> None:
    timer = threading.Timer(0.4, bench.worker.cancel_generation)
    timer.start()
    turn = bench.ask()
    assert turn.seconds < 2 and locked.prompts == 1 and not turn.notices and bench.server._requests == []


def test_the_turn_goes_on_when_the_user_unlocks_it(bench, locked) -> None:
    locked.key = KEY
    threading.Timer(0.3, locked.answered.set).start()
    assert bench.ask().saved_reply == bench.ask().saved_reply == "Hello there." and locked.prompts == 1


def test_waiting_unless_stopped() -> None:
    def fail() -> None:
        raise ValueError("made up")

    with pytest.raises(ValueError, match="made up"):
        _unless(lambda: False, fail)
    assert _unless(lambda: True, lambda: 5) == 5, "what is there at once counts"
    waiting = threading.Event()
    assert _unless(lambda: True, lambda: waiting.wait(10)) is None
    waiting.set()


# ---------------------------------------------------------------- where a key must not go


def test_no_other_server_gets_the_key(bench) -> None:
    own = _use(bench, BEARER)
    with FakeInferenceServer() as other:
        bench.server.reply = lambda h, _b: (h.send_response(307), h.send_header("Location", other.chat_url), h.send_header("Content-Length", "0"), h.end_headers())
        assert bench.ask().notices[-1]["error_kind"] == "Redirected" and other._requests == []
        inference_client.get_json(own, f"{other.base_url}/models", timeouts=(2, 2))
        assert other._requests[0].headers.get("Authorization") is None


def test_an_open_address_on_the_internet_is_refused_before_the_key_is_fetched(bench, monkeypatch) -> None:
    monkeypatch.setattr(secrets, "resolve", lambda *_a, **_o: pytest.fail("fetched"))
    with pytest.raises(RequestFailed) as failed:
        inference_client.complete(InferenceConnection("x", "X", "openai", "http://8.8.8.8/v1", auth=BEARER), {}, timeouts=(1, 1))
    assert failed.value.failure.kind == "NotEncrypted"


@pytest.mark.parametrize("reply", [
    error(400, f"Bad header: Bearer {KEY}"), error(500, f"crashed with {KEY}"), error(429, f"{KEY} has no quota"), error(401, f"Incorrect API key: {KEY}"),
    stream(text("Half."), {"error": {"message": f"the key {KEY} was revoked"}}), error(400, f"maximum context length, {KEY}"),
])
def test_a_server_that_repeats_the_key(bench, monkeypatch, caplog, reply) -> None:
    monkeypatch.setattr("core.inference.client._WAITS_S", (0.0, 0.0))
    caplog.set_level(logging.DEBUG)
    _use(bench, BEARER)
    bench.server.reply = reply
    turn = bench.ask()
    assert turn.notices and KEY not in json.dumps(turn.notices) + str(turn.saved) + turn.shown + caplog.text


def test_a_whole_session_leaves_no_key_behind(bench, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    own = _use(bench, HEADER, model="m")
    session = bench.ask().session
    bench.ask("And water?", session)
    bench.worker.generate(**JOB)
    list_models(own)
    assert "External requests go to My server" in caplog.text and KEY not in caplog.text
    kept = user_data_root() / "secrets" / "inference.json"
    holding = [p for root in (user_data_root(), bench._folder) for p in root.rglob("*") if p.is_file() and KEY.encode() in p.read_bytes()]
    assert holding == [kept]


# ---------------------------------------------------------------- what is saved


def test_what_the_settings_hold(bench) -> None:
    store = ConnectionStore()
    own = store.add("https://models.example.com", auth=AuthSpec("header", " X-API-Key ", " MY_KEY "))
    saved = app_settings.get_inference_connections()[own.id]
    assert saved == {"base_url": "https://models.example.com/v1", "auth": {"type": "header", "header": "X-API-Key", "env_var": "MY_KEY"}}
    assert store.find(own.id).auth == AuthSpec("header", "X-API-Key", "MY_KEY")
    assert store.update(own.id, auth=AuthSpec("bearer", "X-API-Key")).auth == BEARER and app_settings.get_inference_connections()[own.id]["auth"] == {"type": "bearer"}
    assert store.update(own.id, auth={"type": "bearer", "env_var": "K"}).auth == AuthSpec("bearer", env_var="K")
    assert store.update(own.id, auth=None).auth == AuthSpec() and "auth" not in app_settings.get_inference_connections()[own.id]
    assert store.find(LMSTUDIO_ID).auth == AuthSpec()


@pytest.mark.parametrize("auth", [
    *[AuthSpec("header", name) for name in ("", "Host", "content-LENGTH", "Transfer-Encoding", "Connection", "Content-Type", "X Key", "X-Key:", "X-Key\r\nHost", "Schl\u00fcssel")],
    AuthSpec("bearer", env_var="sk-made-up-key"), AuthSpec("bearer", env_var="A B"), AuthSpec("other"), {"type": 5}, {"type": "header", "header": 5}, "bearer", 7,
])
def test_a_sign_in_that_can_not_be_used(bench, auth) -> None:
    own = ConnectionStore().add("https://models.example.com")
    with pytest.raises(ValueError) as refused:
        ConnectionStore().update(own.id, auth=auth)
    assert "sk-made-up" not in str(refused.value) and app_settings.get_inference_connections()[own.id] == {"base_url": "https://models.example.com/v1"}


def test_a_newer_versions_sign_in_stays_in_the_settings(bench) -> None:
    entry = {"base_url": "https://models.example.com/v1", "auth": {"type": "company_account", "issuer": "x"}}
    app_settings.set_inference_connections({"mine": entry})
    assert ConnectionStore().find("mine").auth == AuthSpec()
    ConnectionStore().update("mine", label="Mine")
    assert app_settings.get_inference_connections()["mine"] == {**entry, "label": "Mine"}
