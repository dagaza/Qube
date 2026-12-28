"""The model for background jobs: which requests name it, and that it has its own window and switches (external inference plan, C18; CD31)."""
from __future__ import annotations

import logging

import pytest

from core import app_settings
from core.inference.connection_check import run_connection_test
from core.inference.connections import ConnectionStore, InferenceConnection
from core.inference.report import connection_report
from core.llm_execution_contract import PrimaryEngineTask as Task
from core.settings_store import get_settings_store
from tests.external_engine_bench import ExternalBench
from tests.fixtures.fake_inference_server import FakeInferenceServer, completion, error, finish, model_list, stream, text

CHAT, HELPER = "llama-big", "small-one"
FOR_THE_HELPER = [Task.memory_extraction, Task.deep_research_decompose]


@pytest.fixture(scope="module")
def _bench(_qube_app, tmp_path_factory):
    with FakeInferenceServer() as server:
        yield ExternalBench(server, tmp_path_factory.mktemp("helper"))


@pytest.fixture
def bench(_bench, monkeypatch):
    monkeypatch.setattr("core.inference.client._WAITS_S", (0.0, 0.0))
    _bench.reset()
    _bench.worker.context_window = 128_000
    windows(_bench.server, {CHAT: 32768, HELPER: 2048})
    _bench.server.reply = lambda handler, body: (stream(text("Fine."), finish()) if body.get("stream") else completion("Fine."))(handler, body)
    yield _bench
    get_settings_store().remove(app_settings.KEY_INFERENCE_CONNECTIONS)
    _bench.worker._server_window = _bench.worker._server_model = None
    _bench.connect("lmstudio", "")


def windows(server: FakeInferenceServer, tokens: dict[str, int]) -> None:
    """What vLLM's list says about each model."""
    server.pages["/v1/models"] = {"data": [{"id": m, "owned_by": "vllm", "max_model_len": w} for m, w in tokens.items()]}


def connect(bench, server_type: str = "vllm", model: str = CHAT, **values) -> InferenceConnection:
    own = ConnectionStore().add(bench.server.base_url, label="My server", server_type=server_type, model=model, **{"helper_model": HELPER} | values)
    bench.worker.connection = own
    return own


def job(bench, task: Task = Task.memory_extraction, user: str = "u", **options) -> str:
    return bench.worker.generate(task=task, system="s", user=user, **options)


def asked(bench) -> list[str | None]:
    """The model that each request names."""
    return [r.body.get("model") for r in bench.server.requests]


# ---------------------------------------------------------------- which model


@pytest.mark.parametrize("task", list(Task))
def test_each_job_names_the_right_model(bench, task) -> None:
    connect(bench)
    assert job(bench, task) == "Fine." and asked(bench) == [HELPER if task in FOR_THE_HELPER else CHAT]


def test_the_report_and_the_chat_stay_with_the_chat_s_model(bench) -> None:
    own = connect(bench)
    assert bench.worker.generate_with_progress(task=Task.deep_research_synthesis, system="s", user="u").text == "Fine."
    assert bench.ask().saved_reply == "Fine."
    job(bench)
    assert bench.ask().saved_reply == "Fine."
    assert asked(bench) == [CHAT, CHAT, HELPER, CHAT]
    assert bench.worker.connection.model == CHAT and ConnectionStore().find(own.id).model == CHAT


@pytest.mark.parametrize("helper", ["", CHAT])
def test_without_a_helper_model_nothing_changes(bench, helper) -> None:
    connect(bench, helper_model=helper, context_tokens=1500)
    bench.ask()
    before = len(bench.server.page_requests)
    for task in FOR_THE_HELPER:
        job(bench, task, max_tokens=4000)
    assert asked(bench) == [CHAT] * 3 and len(bench.server.page_requests) == before, "nothing more is asked"
    assert bench.server.requests[-1].body["max_tokens"] < 1500


def test_when_the_server_picks_the_chat_s_model(bench) -> None:
    connect(bench, "llamacpp", model="")
    job(bench)
    bench.ask()
    assert asked(bench) == [HELPER, None]


# ---------------------------------------------------------------- its own window and switches


def test_its_own_window(bench) -> None:
    connect(bench, context_tokens=20_000)
    bench.ask()
    assert bench.worker._server_window[1] == 32768
    job(bench, max_tokens=4000)
    assert 1500 < bench.server.requests[-1].body["max_tokens"] < 2048
    windows(bench.server, {CHAT: 2048, HELPER: 32768})
    job(bench, max_tokens=4000)
    assert bench.server.requests[-1].body["max_tokens"] == 4000, "neither the chat's window nor the user's number for it"
    assert bench.worker._server_window[1] == 32768, "a job doesn't touch what the chats know"


def test_its_own_window_where_the_server_tells_none(bench) -> None:
    own = connect(bench, "openai", context_tokens=1500)
    job(bench, max_tokens=4000)
    assert bench.server.requests[-1].body["max_tokens"] == 4000
    ConnectionStore().learn(own, CHAT, context_tokens=1200)
    ConnectionStore().learn(own, HELPER, context_tokens=3000)
    job(bench, max_tokens=4000)
    assert 2500 < bench.server.requests[-1].body["max_tokens"] < 3000


def test_its_own_switch(bench) -> None:
    """The helper thinks until it is told not to; the chat's model is known to need another switch."""
    own = connect(bench)
    ConnectionStore().learn(own, CHAT, thinks="marked", thinking_off="template")

    def reply(handler, body) -> None:
        thinks = body["model"] == HELPER and "reasoning_effort" not in body
        (completion("", finish_reason="length", reasoning_content="Hm.") if thinks else completion("Fine."))(handler, body)

    bench.server.reply = reply
    assert job(bench) == "Fine."
    store = ConnectionStore()
    assert store.capabilities(own, HELPER)["thinking_off"] == "effort" and store.capabilities(own, CHAT) == {"thinks": "marked", "thinking_off": "template"}
    assert not store.capabilities(own, CHAT).get("jobs_without_thinking") and store.capabilities(own, HELPER)["jobs_without_thinking"] == ["memory_extraction"]
    assert set(asked(bench)) == {HELPER}


def test_its_own_system_message(bench) -> None:
    """Mistral's template refuses one (CV52), whatever the chat's model takes."""
    connect(bench, helper_model="mistral-7b-instruct-v0.3")
    job(bench)
    assert [m["role"] for m in bench.server.requests[-1].body["messages"]] == ["user"]
    connect(bench, model="mistral-7b-instruct-v0.3")
    job(bench)
    assert [m["role"] for m in bench.server.requests[-1].body["messages"]] == ["system", "user"]


# ---------------------------------------------------------------- when it is gone


def test_a_helper_that_is_gone_says_so_once_and_the_chat_goes_on(bench, caplog) -> None:
    connect(bench)
    fine = bench.server.reply
    bench.server.reply = lambda handler, body: (error(404, "The model does not exist.", type="NotFoundError") if body["model"] == HELPER else fine)(handler, body)
    caplog.set_level(logging.INFO, logger="Qube")
    assert job(bench, debug_caller="memory_extraction") == ""
    (warning,) = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert f"(memory_extraction, model: {HELPER}): My server: ModelMissing" in warning
    assert any(f"model={HELPER} status=ModelMissing" in r.getMessage() for r in caplog.records)
    turn = bench.ask()
    assert turn.saved_reply == "Fine." and turn.explained == "" and asked(bench) == [HELPER, CHAT]


@pytest.mark.parametrize(("listed", "state"), [([CHAT, HELPER], "ok"), ([CHAT], "note")])
def test_the_connection_test_says_when_the_server_does_not_list_it(bench, listed, state) -> None:
    bench.server.pages["/v1/models"] = model_list(*listed, owned_by="vllm")
    check = run_connection_test(connect(bench))
    step = check.steps["model"]
    assert check.works and step.state == state and step.text.startswith(f"{CHAT}.")
    assert (f"The server doesn't list {HELPER}, the model for background jobs." in step.text) == (state == "note") and set(asked(bench)) == {CHAT}


def test_the_connection_test_names_the_chat_s_model_first(bench) -> None:
    bench.server.pages["/v1/models"] = model_list("other", owned_by="vllm")
    step = run_connection_test(connect(bench)).steps["model"]
    assert step.state == "note" and CHAT in step.text and step.reason == "not_listed"


# ---------------------------------------------------------------- the report


def test_the_report(bench) -> None:
    line = f"Model for background jobs: {HELPER}"
    assert line in connection_report(connect(bench)) and "background jobs" not in connection_report(connect(bench, helper_model=""))
    assert line in connection_report(connect(bench, helper_model=f"/srv/someone/models/{HELPER}")), "a path can hold a name (CV66)"
