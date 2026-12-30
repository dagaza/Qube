"""A model that was seen to think in circles is asked not to repeat itself (external inference plan, CD83)."""
from __future__ import annotations

import pytest

from core import app_settings
from core.inference.capabilities import AGAINST_CIRCLES
from core.inference.connections import LMSTUDIO_ID, ConnectionStore
from core.settings_store import get_settings_store
from tests.external_engine_bench import ExternalBench
from tests.fixtures.fake_inference_server import FakeInferenceServer, error, finish, reasoning, stream, text

LOOP = [reasoning("Wait, I'll go with the fact about the Fresnel lens.\n")] * 60
CIRCLES, THOUGHT = stream(*LOOP, finish("length")), stream(reasoning("Hm."), text("Thought through."), finish())
FINE = stream(text("Fine."), finish())


@pytest.fixture(scope="module")
def _bench(_qube_app, tmp_path_factory):
    with FakeInferenceServer() as server:
        yield ExternalBench(server, tmp_path_factory.mktemp("against"))


@pytest.fixture
def bench(_bench, monkeypatch):
    _bench.reset()
    monkeypatch.setattr(_bench.worker, "context_window", 32_000)
    _bench.worker._always_thinks.clear()
    _bench.server.reply = until_told
    yield _bench
    _bench.worker._always_thinks.clear()
    for name in (app_settings.KEY_INFERENCE_CONNECTIONS, app_settings.KEY_INFERENCE_ACTIVE_CONNECTION_ID):
        get_settings_store().remove(name)
    _bench.connect("lmstudio", "", LMSTUDIO_ID)


def until_told(handler, body) -> None:
    """Thinks in circles until a request asks it not to repeat itself."""
    (FINE if "reasoning_effort" in body else THOUGHT if body.get("presence_penalty") else CIRCLES)(handler, body)


def connect(bench, server_type: str = "llamacpp", sampling: str = "model_defaults", **facts):
    own = ConnectionStore().add(bench.server.base_url, label="My server", server_type=server_type, model="m", sampling_mode=sampling)
    bench.worker.set_active_connection(own.id)
    ConnectionStore().learn(own, "m", **{"thinks": "marked", "thinking_off": "effort", **facts})
    return own


def penalties(bench) -> list[float | None]:
    return [r.body.get("presence_penalty") for r in bench.server.requests]


def facts(bench) -> dict:
    return ConnectionStore().capabilities(bench.worker.connection, "m")


@pytest.mark.parametrize("server_type", ["llamacpp", "vllm", "lmstudio", "ollama"])
def test_from_the_next_question_on(bench, server_type) -> None:
    connect(bench, server_type)
    assert "circles" not in facts(bench)
    assert bench.ask(think=True).saved_reply == "Fine." and facts(bench)["circles"] is True
    assert bench.ask(think=True).saved_reply == "Thought through."
    assert penalties(bench) == [None, None, 1.5], "not in the request without thinking"


def test_a_model_that_thinks_only_when_asked(bench) -> None:
    connect(bench, thinks=None, thinking_off=None, thinks_when_asked=True, circles=True)
    assert bench.ask(think=True).saved_reply == "Thought through."
    bench.server.reply = FINE
    bench.ask(think=False)
    assert penalties(bench) == [1.5, None]


def test_other_models_stay_as_they_are(bench) -> None:
    connect(bench)
    bench.server.reply = THOUGHT
    bench.ask(think=True), bench.ask(think=True)
    assert penalties(bench) == [None, None] and "circles" not in facts(bench)


def test_not_for_an_answer_without_thinking(bench) -> None:
    connect(bench, circles=True)
    assert bench.ask(think=False).saved_reply == "Fine." and penalties(bench) == [None]


@pytest.mark.parametrize("server_type", ["openai", "auto"])
def test_not_for_a_service_that_may_not_know_it(bench, server_type) -> None:
    connect(bench, server_type, circles=True)
    bench.ask(think=True)
    assert not any(penalties(bench))


@pytest.mark.parametrize(("own", "sent"), [(0.0, 1.5), (0.4, 0.4), (1.9, 1.9)])
def test_a_value_of_the_users_own_stays(bench, monkeypatch, own, sent) -> None:
    monkeypatch.setattr(bench.worker, "presence_penalty", own)
    connect(bench, sampling="qube_settings", circles=True)
    bench.ask(think=True)
    assert penalties(bench)[0] == sent


def test_still_in_circles_then_the_answer_comes_without_thinking(bench) -> None:
    connect(bench, circles=True)
    bench.server.reply = lambda h, body: (FINE if "reasoning_effort" in body else CIRCLES)(h, body)
    turn = bench.ask(think=True)
    assert turn.saved_reply == "Fine." and penalties(bench) == [1.5, None]


def test_a_server_that_refuses_it(bench) -> None:
    connect(bench, circles=True)
    bench.server.reply = lambda h, body: (error(400, "Unsupported parameter: presence_penalty") if "presence_penalty" in body else THOUGHT)(h, body)
    assert bench.ask(think=True).saved_reply == bench.ask(think=True).saved_reply == "Thought through."
    assert penalties(bench) == [1.5, None, None]


def test_what_is_recommended() -> None:
    assert AGAINST_CIRCLES == {"presence_penalty": 1.5}
