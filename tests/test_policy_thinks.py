"""An organisation says that its model thinks, so nobody's first reply takes long to find it out (external inference plan, C21e; CV108, CD81)."""
from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from core import app_settings, policy
from core.inference import locality
from core.inference.connections import ConnectionStore
from core.inference.report import connection_report
from core.policy.document import check
from core.settings_store import get_settings_store
from tests.external_engine_bench import ExternalBench
from tests.fixtures.fake_inference_server import FakeInferenceServer, error, finish, reasoning, stream, text
from tests.fixtures.made_up_policy import use_policy

ID = "managed:gpu"
FINE = stream(text("Fine."), finish())
THINKS = stream(reasoning("Hm. "), reasoning("Well."), text("Thought through."), finish())


@pytest.fixture(scope="module")
def _bench(_qube_app: Any, tmp_path_factory: pytest.TempPathFactory) -> Any:
    with FakeInferenceServer() as server:
        yield ExternalBench(server, tmp_path_factory.mktemp("thinks"))


@pytest.fixture
def bench(_bench: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    _bench.reset()
    monkeypatch.setattr(locality, "_known", {})
    monkeypatch.setattr(_bench.worker, "context_window", 32_000)
    _bench.worker._always_thinks.clear()
    yield _bench
    _bench.worker._always_thinks.clear()
    for name in (app_settings.KEY_INFERENCE_CONNECTIONS, app_settings.KEY_INFERENCE_USED_WITHOUT_CHOICE, app_settings.KEY_INFERENCE_ACTIVE_CONNECTION_ID):
        get_settings_store().remove(name)


def _use(bench: Any, monkeypatch: pytest.MonkeyPatch, trusted: bool = True, **more: Any) -> None:
    gpu = {"id": "gpu", "label": "Example GPU", "base_url": bench.server.base_url, "server_type": "openai", "model": "m"} | more
    use_policy(monkeypatch, gpu, trusted=trusted, default_connection="gpu")
    bench.worker.set_active_connection(ID)


def _facts(model: str = "m") -> dict[str, Any]:
    store = ConnectionStore()
    return store.capabilities(store.find(ID), model)


def _by_wish(handler: Any, body: dict[str, Any]) -> None:
    """A model that thinks unless it is asked not to."""
    (FINE if body.get("reasoning_effort") == "none" else THINKS)(handler, body)


def _asked(bench: Any) -> list[str | None]:
    return [r.body.get("reasoning_effort") for r in bench.server.requests]


@pytest.mark.parametrize("trusted", [True, False])
def test_the_first_reply_comes_without_thinking(bench: Any, monkeypatch: pytest.MonkeyPatch, trusted: bool) -> None:
    _use(bench, monkeypatch, trusted, thinks=True)
    bench.server.reply = _by_wish
    turn = bench.ask(think=False)
    assert turn.saved_reply == "Fine." and _asked(bench) == ["none"]
    assert _facts() == {"thinks": "marked", "thinking_off": "effort"}


def test_without_the_key_the_first_thought_finds_it_out(bench: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _use(bench, monkeypatch)
    bench.server.reply = _by_wish
    assert _facts() == {} and not bench.worker.may_choose_to_think()
    assert bench.ask(think=False).saved_reply == "Fine." and _asked(bench) == [None, "none"]


def test_with_think_on_the_first_reply_has_room_for_it(bench: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    rooms = []
    for thinks in (False, True):
        bench.reset()
        get_settings_store().remove(app_settings.KEY_INFERENCE_CONNECTIONS)
        _use(bench, monkeypatch, thinks=thinks)
        bench.server.reply = THINKS
        assert bench.ask(think=True).saved_reply == "Thought through." and _asked(bench) == [None]
        rooms.append(bench.server.requests[-1].body["max_tokens"])
    assert rooms[1] == rooms[0] + 4096


def test_the_button_and_the_report_know_it_before_the_first_reply(bench: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _use(bench, monkeypatch, thinks=True)
    assert bench.worker.may_choose_to_think() and "hink" in connection_report(bench.worker.connection) and bench.server.requests == []


def test_a_model_that_doesnt_think_or_refuses_the_switch_still_answers(bench: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _use(bench, monkeypatch, thinks=True)
    bench.server.reply = FINE
    assert bench.ask(think=False).saved_reply == "Fine."
    get_settings_store().remove(app_settings.KEY_INFERENCE_CONNECTIONS)
    bench.reset()
    _use(bench, monkeypatch, thinks=True)
    bench.server.reply = lambda handler, body: (error(400, "Unknown parameter") if {"reasoning_effort", "chat_template_kwargs"} & set(body) else FINE)(handler, body)
    assert bench.ask(think=False).saved_reply == "Fine." and len(bench.server.requests) == 3


def test_what_was_learned_counts_more_and_the_policys_word_isnt_saved(bench: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _use(bench, monkeypatch, thinks=True)
    store = ConnectionStore()
    store.learn(store.find(ID), "m", token_ratio=1.5)
    assert _facts() == {"thinks": "marked", "token_ratio": 1.5}
    _use(bench, monkeypatch)
    assert _facts() == {"token_ratio": 1.5}, "the policy no longer says so"
    _use(bench, monkeypatch, thinks=True)
    store.learn(store.find(ID), "m", thinks="unmarked")
    assert _facts()["thinks"] == "unmarked"


def test_it_is_about_this_model_at_this_address(bench: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _use(bench, monkeypatch, thinks=True, helper_model="small", model="/models/a/m.gguf")
    assert _facts("m.gguf") == {"thinks": "marked"} and _facts("small") == {} == _facts("m")
    store = ConnectionStore()
    assert store.capabilities(replace(store.find(ID), base_url="https://other.example.com/v1"), "m.gguf") == {}
    assert store.capabilities(replace(store.find(ID), id="mine"), "m.gguf") == {}


def test_without_a_model_the_key_is_named_as_unused() -> None:
    def of(**more: Any) -> Any:
        return check({"schema": policy.document.SCHEMA, "inference": {"connections": [{"id": "a", "label": "A", "base_url": "https://a.example.com"} | more]}})

    unused = of(thinks=True)
    assert unused.problems == () and unused.ignored == ("inference.connections[0].thinks",) and not unused.policy.connections[0].thinks
    assert of(thinks=False).ignored == () and of(thinks=True, model="m").policy.connections[0].thinks
    assert of(thinks="yes", model="m").problems == ("inference.connections[0].thinks: true or false is needed",)
