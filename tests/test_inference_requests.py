"""The worker's requests to the active inference connection (external inference plan, C2a). Whole turns, no model."""
from __future__ import annotations

import time
from dataclasses import replace

import pytest

from core.app_settings import set_inference_active_connection_id
from core.inference.connections import BUILTINS, LMSTUDIO_ID, OLLAMA_ID, ConnectionStore
from core.llm_execution_contract import PrimaryEngineTask
from tests.external_engine_bench import QUESTION, ExternalBench, worker_log
from tests.fixtures.fake_inference_server import FakeInferenceServer, completion, finish, model_list, stream, text

HELLO = "Hello there."


@pytest.fixture(scope="module")
def _bench(_qube_app, tmp_path_factory):
    with FakeInferenceServer() as server:
        yield ExternalBench(server, tmp_path_factory.mktemp("requests"))


@pytest.fixture
def bench(_bench):
    _bench.reset()
    yield _bench
    for connection_id in BUILTINS:
        ConnectionStore().set_model(connection_id, "")
    set_inference_active_connection_id("")


@pytest.fixture
def server(bench):
    return bench.server


def _ollama(bench, **models: list[str]) -> None:
    bench.server.model_required = True
    bench.server.pages["/v1/models"] = model_list(*models)
    bench.server.show = {name: {"capabilities": can} for name, can in models.items()}
    bench.connect("ollama", connection_id=OLLAMA_ID)


def _wait_for_hint(server) -> dict:
    deadline = time.monotonic() + 5
    while not server.hints:
        assert time.monotonic() < deadline, "no hint came"
        time.sleep(0.005)
    return server.hints[0].body


def test_a_chosen_model_is_in_every_request(bench, server) -> None:
    bench.connect(model="some-model")
    bench.ask()
    server.reply = completion(HELLO)
    bench.worker.generate(task=PrimaryEngineTask.memory_extraction, system="s", user="u")
    server.reply = stream(text(HELLO), finish())
    bench.worker.generate_with_progress(task=PrimaryEngineTask.deep_research_synthesis, system="s", user="u")
    bench.worker.notify_active_session_changed("another chat")
    assert _wait_for_hint(server)["model"] == "some-model"
    assert [r.body["model"] for r in server.requests] == ["some-model"] * 3


def test_ollama_s_only_model_is_chosen(bench, server) -> None:
    _ollama(bench, qwen=["completion"], words=["embedding"])
    turn = bench.ask()
    bench.ask("And in winter?", turn.session)
    assert turn.saved == [("user", QUESTION), ("assistant", HELLO)]
    assert [r.body["model"] for r in server.requests] == ["qwen", "qwen"] and "cache_prompt" not in server.requests[0].body
    assert [r.path for r in server.page_requests].count("/v1/models") == 1, "the choice is kept"
    assert ConnectionStore().get(OLLAMA_ID).model == "qwen"


@pytest.mark.parametrize(
    ("models", "words"),
    [({}, "The server has no chat model yet."), ({"a": ["completion"], "b": ["completion"]}, "Choose a model for The server")],
)
def test_without_a_model_nothing_is_sent_and_the_user_is_told(bench, server, models, words) -> None:
    _ollama(bench, **models)
    turn = bench.ask()
    assert server.requests == [] and turn.shown == turn.final == "" and turn.explained.startswith(words)
    assert turn.saved == [("user", QUESTION)] and turn.spoken == []
    assert bench.worker.generate(task=PrimaryEngineTask.memory_extraction, system="s", user="u") == ""
    result = bench.worker.generate_with_progress(task=PrimaryEngineTask.deep_research_synthesis, system="s", user="u")
    assert (result.text, result.status) == ("", "failed") and server.requests == []


def test_opening_a_chat_never_makes_ollama_load_a_model(bench, server) -> None:
    bench.connect("ollama", "some-model", OLLAMA_ID)
    bench.ask()
    bench.worker.notify_active_session_changed("another chat")
    bench.ask()
    time.sleep(0.1)
    assert server.hints == [] and len(server.requests) == 2


def test_a_turn_does_not_wait_for_the_hint(bench, server) -> None:
    bench.ask()
    server.hint_delay = 3.0
    turn = bench.ask()
    assert turn.saved_reply == HELLO and turn.seconds < 2 and len(server.hints) == 1


def test_a_choice_made_during_the_request_stays(bench, monkeypatch) -> None:
    other = BUILTINS[LMSTUDIO_ID]

    def choose_meanwhile(connection, _store):
        bench.worker.connection = other
        return replace(connection, model="late")

    monkeypatch.setattr("workers.llm_worker.with_model", choose_meanwhile)
    assert bench.worker._connection_for_request().model == "late" and bench.worker.connection is other


@pytest.mark.parametrize(("chosen", "told"), [("some-model", True), ("test-model", False), ("", False)])
def test_a_reply_by_another_model_is_logged(bench, chosen, told) -> None:
    """LM Studio answers with the loaded model when it doesn't know the name (CV41)."""
    bench.connect(model=chosen)
    with worker_log() as messages:
        assert bench.ask().saved_reply == HELLO
    assert any("answers with the model test-model, not the chosen some-model" in m for m in messages) is told


@pytest.mark.parametrize("connection_id", [OLLAMA_ID, LMSTUDIO_ID])
def test_a_provider_comes_with_its_model(bench, connection_id) -> None:
    ConnectionStore().set_model(connection_id, "saved-model")
    bench.worker.set_active_connection(connection_id)
    assert bench.worker.connection == replace(BUILTINS[connection_id], model="saved-model")
