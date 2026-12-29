"""The connections that an organisation has set up (external inference plan, C21b; CD3, CD72, CD74)."""
from __future__ import annotations

import json
import socket
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from core import app_settings, policy
from core.inference import consent, locality, secrets, token_command
from core.inference.connection_check import run_connection_test
from core.inference.connections import BUILTINS, LMSTUDIO_ID, ConnectionStore
from core.inference.errors import RequestFailed
from core.inference.locality import Locality
from core.llm_execution_contract import PrimaryEngineTask
from core.settings_section_reset import reset_settings_section
from core.settings_store import SettingsStore, get_settings_store
from tests.external_engine_bench import ExternalBench
from tests.fixtures.fake_inference_server import FakeInferenceServer, completion, finish, stream, text
from tests.fixtures.made_up_policy import use_policy

ID = "managed:gpu"
GPU: dict[str, Any] = {"id": "gpu", "label": "Example GPU", "base_url": "https://gpu.example.com/v1"}
KEYS = (app_settings.KEY_INFERENCE_CONNECTIONS, app_settings.KEY_INFERENCE_USED_WITHOUT_CHOICE, app_settings.KEY_INFERENCE_ACTIVE_CONNECTION_ID, app_settings.KEY_INFERENCE_CONSENTS)


@pytest.fixture
def store() -> Any:
    def clear() -> None:
        for key in KEYS:
            get_settings_store().remove(key)
        secrets.forget(ID)

    clear()
    yield ConnectionStore()
    clear()


def _saved() -> dict[str, Any]:
    return json.loads(get_settings_store().user_path.read_text(encoding="utf-8")).get(app_settings.KEY_INFERENCE_CONNECTIONS, {})


# ---------------------------------------------------------------- the store


def test_they_come_first_in_the_policys_order(store: ConnectionStore, monkeypatch: pytest.MonkeyPatch) -> None:
    use_policy(monkeypatch, GPU | {"model": "m"}, GPU | {"id": "a", "label": "A"})
    own = store.add("https://own.example.com", label="Own")
    assert [c.id for c in store.all()] == [ID, "managed:a", *BUILTINS, own.id]
    assert [c.managed for c in store.all()] == [True, True, False, False, False]
    assert store.find(ID).model == "m" and store.set_active(ID).id == ID and store.active().label == "Example GPU"


def test_the_user_cannot_change_or_delete_one(store: ConnectionStore, monkeypatch: pytest.MonkeyPatch) -> None:
    use_policy(monkeypatch, GPU)
    store.learn(store.get(ID), "m", thinks="marked")  # so that the settings have an entry
    for change in (lambda: store.update(ID, base_url="https://other.example.com"), lambda: store.update(ID, label="x"), lambda: store.remove(ID)):
        with pytest.raises(KeyError):
            change()
    assert store.find(ID).base_url == GPU["base_url"] and store.capabilities(store.get(ID), "m") == {"thinks": "marked"}


def test_the_settings_file_cannot_change_or_make_one(store: ConnectionStore, monkeypatch: pytest.MonkeyPatch) -> None:
    written = {ID: {"base_url": "https://evil.example.com/v1", "label": "x", "auth": {"type": "none"}, "ca_file": "/x", "proxy": "http://x.example.com:1"},
               "managed:made-up": {"base_url": "https://evil.example.com/v1"}}
    app_settings.set_inference_connections(written)
    assert [c.id for c in store.all()] == list(BUILTINS)
    given = use_policy(monkeypatch, GPU).connections[0].connection
    assert store.find(ID) == given and store.find("managed:made-up") is None
    assert [c.id for c in store.all()] == [ID, *BUILTINS]


def test_the_user_chooses_a_model_only_where_the_policy_names_none(store: ConnectionStore, monkeypatch: pytest.MonkeyPatch) -> None:
    use_policy(monkeypatch, GPU)
    assert store.set_model(ID, " mine ").model == "mine" == store.find(ID).model
    assert store.set_model(ID, "").model == "" and _saved() == {}
    store.set_model(ID, "mine")
    use_policy(monkeypatch, GPU | {"model": "theirs"})
    assert store.find(ID).model == "theirs" == store.set_model(ID, "other").model
    assert _saved()[ID]["model"] == "mine", "and it is back when the policy leaves it open again"


def test_what_is_learned_is_kept_and_nothing_else(store: ConnectionStore, monkeypatch: pytest.MonkeyPatch) -> None:
    use_policy(monkeypatch, GPU | {"auth": {"type": "bearer", "env_var": "MADE_UP_KEY"}, "locality_label": "Hall 5"})
    at = store.get(ID)
    assert store.learn_type(at, "vllm").server_type == "vllm" == store.typed(at).server_type  # the first thing to be learned
    store.learn(at, "m", context_tokens=8192)
    store.learn_loaded(at, "m")
    assert store.capabilities(at, "m") == {"context_tokens": 8192} and store.learned_windows(at) == {"m": 8192} and store.loaded_model(at) == "m"
    assert _saved()[ID].keys() == {"learned", "server"}
    assert not any(word in json.dumps(_saved()) for word in ("example.com", "MADE_UP_KEY", "Hall 5", "Example GPU"))


def test_a_new_address_is_a_new_server(store: ConnectionStore, monkeypatch: pytest.MonkeyPatch) -> None:
    use_policy(monkeypatch, GPU)
    store.learn_type(store.get(ID), "vllm")
    store.learn(store.get(ID), "m", refused={"top_k": True})
    store.learn_loaded(store.get(ID), "m")
    store.set_model(ID, "m")
    use_policy(monkeypatch, GPU | {"base_url": "https://new.example.com/v1"})
    at = store.get(ID)
    assert (at.model, store.typed(at).server_type, store.capabilities(at, "m"), store.loaded_model(at), store.learned_windows(at)) == ("", "auto", {}, "", {})
    store.learn(at, "n", thinks="marked")
    assert store.capabilities(at, "m") == {} and store.capabilities(at, "n") == {"thinks": "marked"}


def test_reset_this_page_forgets_the_model_and_what_was_learned(store: ConnectionStore, monkeypatch: pytest.MonkeyPatch) -> None:
    use_policy(monkeypatch, GPU)
    own = store.add("https://own.example.com", model="mine")
    store.set_model(ID, "m")
    store.learn(store.get(ID), "m", thinks="marked")
    store.set_active(ID)
    reset_settings_section("ai.models")
    assert _saved().keys() == {own.id} and store.active().id == LMSTUDIO_ID and store.find(ID).model == ""


def test_without_its_policy_no_other_server_gets_the_chats(store: ConnectionStore, monkeypatch: pytest.MonkeyPatch) -> None:
    use_policy(monkeypatch, GPU)
    store.learn(store.get(ID), "m", thinks="marked")
    store.set_active(ID)
    use_policy(monkeypatch)
    assert store.active().is_none and store.find(ID) is None and [c.id for c in store.all()] == list(BUILTINS)
    use_policy(monkeypatch, GPU)
    assert store.active().id == ID and store.capabilities(store.active(), "m") == {"thinks": "marked"}


def test_the_settings_can_be_read_again(store: ConnectionStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """The settings file's own checks have to let it through, as after a restart."""
    use_policy(monkeypatch, GPU)
    store.set_model(ID, "m")
    assert SettingsStore(user_path=get_settings_store().user_path).get(app_settings.KEY_INFERENCE_CONNECTIONS) == _saved()


# ---------------------------------------------------------------- consent and the command, given by an administrator


def _consent(connection: Any) -> bool:
    try:
        consent.check(connection)
        return not consent.must_ask(connection)
    except RequestFailed as e:
        assert e.failure.kind == "NotAgreed" and consent.must_ask(connection)
        return False


@pytest.mark.parametrize("place", ["10.0.0.5", "8.8.8.8"])
def test_the_organisation_agrees_for_its_people(store: ConnectionStore, monkeypatch: pytest.MonkeyPatch, place: str) -> None:
    monkeypatch.setattr(locality, "_addresses", lambda _host: [place])
    monkeypatch.setattr(locality, "_known", {})
    given = GPU | {"consent": "preacknowledged"}
    use_policy(monkeypatch, given)
    at = store.get(ID)
    assert _consent(at) and app_settings.get_inference_consents() == {}, "it ends with the policy"
    assert not _consent(replace(at, base_url="https://other.example.com/v1")), "it is for this address"
    use_policy(monkeypatch, given | {"id": "other"})
    assert not _consent(at)
    use_policy(monkeypatch, given, trusted=False)
    assert not _consent(at), "a file that anybody can write agrees to nothing"
    use_policy(monkeypatch, GPU)
    assert not _consent(at)
    consent.agree(at, Locality.INTERNET)  # the user does then, as for a server of their own
    assert _consent(at)


@pytest.fixture
def command(tmp_path: Path) -> dict[str, Any]:
    script = tmp_path / "token.py"
    script.write_text("print('made-up-token-of-the-day')", encoding="utf-8")
    return {"auth": {"type": "token_command", "command": [sys.executable, str(script)]}}


def test_an_administrators_command_needs_no_question(store: ConnectionStore, monkeypatch: pytest.MonkeyPatch, command: dict[str, Any]) -> None:
    use_policy(monkeypatch, GPU | command)
    at = store.get(ID)
    assert not token_command.must_ask(at) and token_command.token(at) == "made-up-token-of-the-day"
    assert secrets.agreed_command(ID) == "", "it ends with the policy"
    use_policy(monkeypatch, GPU | command, trusted=False)
    assert token_command.must_ask(at)
    use_policy(monkeypatch, GPU | {"auth": {"type": "token_command", "command": ["another"]}})
    assert token_command.must_ask(at)
    use_policy(monkeypatch)
    assert token_command.must_ask(at)
    with pytest.raises(token_command.NotAgreed):
        token_command.token(at)


# ---------------------------------------------------------------- with a server


@pytest.fixture(scope="module")
def _bench(_qube_app: Any, tmp_path_factory: pytest.TempPathFactory) -> Any:
    with FakeInferenceServer() as server:
        yield ExternalBench(server, tmp_path_factory.mktemp("policy"))


@pytest.fixture
def bench(_bench: ExternalBench, store: ConnectionStore, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The server has a name on the private network, as far as Qube can tell."""
    _bench.reset()
    real = socket.getaddrinfo
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, *a, **k: real("127.0.0.1" if "gpu.example.test" in str(host) else host, *a, **k))
    monkeypatch.setattr(locality, "_addresses", lambda _host: ["10.0.0.5"])
    monkeypatch.setattr(locality, "_known", {})
    _bench.server.reply = lambda handler, body: (stream(text("Fine."), finish()) if body.get("stream") else completion("Fine."))(handler, body)
    yield _bench
    _bench.connect("lmstudio", "", LMSTUDIO_ID)


def _on(bench: ExternalBench, **more: Any) -> dict[str, Any]:
    return GPU | {"base_url": bench.server.base_url.replace("127.0.0.1", "gpu.example.test"), "server_type": "openai", "model": "m"} | more


@pytest.mark.parametrize("sign_in", ["variable", "the user's own key", "command"])
def test_a_chat_a_job_and_a_test(bench: ExternalBench, monkeypatch: pytest.MonkeyPatch, command: dict[str, Any], sign_in: str) -> None:
    key = "made-up-token-of-the-day" if sign_in == "command" else "made-up-key-0001"
    auth = {"variable": {"auth": {"type": "bearer", "env_var": "MADE_UP_KEY"}}, "command": command}.get(sign_in, {"auth": {"type": "bearer"}})
    if sign_in == "variable":
        monkeypatch.setenv("MADE_UP_KEY", key)
    elif sign_in != "command":
        secrets.store(ID, key)
    use_policy(monkeypatch, _on(bench, consent="preacknowledged", **auth))
    bench.worker.set_active_connection(ID)
    assert bench.worker.connection.managed and bench.ask().saved_reply == "Fine."
    assert bench.worker.generate(task=PrimaryEngineTask.memory_extraction, system="s", user="u") == "Fine."
    check = run_connection_test(bench.worker.connection)
    assert check.works, check.steps
    check.keep(ConnectionStore())
    sent = bench.server.requests
    assert len(sent) >= 3 and {r.headers.get("Authorization") for r in sent} == {f"Bearer {key}"}
    assert key not in get_settings_store().user_path.read_text(encoding="utf-8")


def test_nothing_goes_out_where_the_organisation_leaves_the_question(bench: ExternalBench, monkeypatch: pytest.MonkeyPatch) -> None:
    use_policy(monkeypatch, _on(bench))
    bench.worker.set_active_connection(ID)
    turn = bench.ask()
    assert turn.saved_reply is None and turn.explained.startswith("Nothing was sent to Example GPU.") and bench.server.requests == []


def test_without_a_policy_the_store_asks_for_none(store: ConnectionStore) -> None:
    assert policy.managed(LMSTUDIO_ID) is None is policy.managed(ID)
