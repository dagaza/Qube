"""A turn or a job stays with the server it began with, whatever the user picks meanwhile (external inference plan, C7d; CV54)."""
from __future__ import annotations

import threading

import pytest
from PyQt6.QtCore import Qt

import workers.deep_research_worker as deep_research_worker
from core.inference.connections import InferenceConnection
from core.knowledge.deep_research import DeepResearchResult
from core.llm_execution_contract import PrimaryEngineTask
from tests.external_engine_bench import QUESTION, ExternalBench
from tests.fixtures.fake_inference_server import FakeInferenceServer, Pause, completion, error, finish, stream, text
from tests.test_deep_research_synthesis import _bundle, _source
from workers.deep_research_worker import DeepResearchWorker

MISTRAL, LLAMA = "mistral-7b-instruct-v0.3", "llama-3.2-3b-instruct"  # Mistral gets no system message of its own
SETTING, SMALL, OTHER = 16_000, 4096, 8192


def _connection(name: str, server: FakeInferenceServer, model: str) -> InferenceConnection:
    return InferenceConnection(f"test:{name}", f"Server {name}", "lmstudio", server.base_url, model)


class _Two:
    """Server A, which the user chose, and server B, which they pick while Qube is at work."""

    def __init__(self, a: FakeInferenceServer, b: FakeInferenceServer, bench: ExternalBench) -> None:
        self.a, self.b, self.bench, self.worker = a, b, bench, bench.worker
        self.to_a, self.to_b = _connection("A", a, MISTRAL), _connection("B", b, LLAMA)

    def reset(self) -> None:
        self.b.reset()
        self.bench.reset()
        self.worker.context_window = SETTING
        self.worker._server_window = self.worker._server_model = None
        self.worker.connection = self.to_a
        for server, model, window in ((self.a, MISTRAL, SMALL), (self.b, LLAMA, OTHER)):
            server.pages["/api/v0/models"] = {"data": [{"id": model, "type": "llm", "state": "loaded", "loaded_context_length": window}]}
            server.reply = lambda handler, body: (stream(text("Fine."), finish()) if body.get("stream") else completion("Fine."))(handler, body)

    def switch(self) -> None:
        self.worker.connection = self.to_b

    @property
    def asked(self) -> list[str]:
        """Which server got each request, hints aside."""
        return ["A"] * len(self.a.requests) + ["B"] * len(self.b.requests)


@pytest.fixture(scope="module")
def _two(_qube_app, tmp_path_factory):
    with FakeInferenceServer() as a, FakeInferenceServer() as b:
        yield _Two(a, b, ExternalBench(a, tmp_path_factory.mktemp("switch")))


@pytest.fixture
def two(_two):
    _two.reset()
    return _two


def _roles(server: FakeInferenceServer) -> list[str]:
    return [m["role"] for m in server.requests[-1].body["messages"]]


# ---------------------------------------------------------------- a chat turn

STEPS = ["_bound_session_history", "_resolve_turn_prompt_layout", "_max_tokens_completion", "_connection_for_request", "_safe_truth_diff_l1_engine_request"]


@pytest.mark.parametrize("step", STEPS)
def test_a_server_picked_during_a_turn_gets_the_next_one(two, monkeypatch, step) -> None:
    worker, windows = two.worker, []
    layout, asked_window = worker._resolve_turn_prompt_layout, threading.Event()
    monkeypatch.setattr(worker, "_resolve_turn_prompt_layout", lambda: windows.append(worker._active_context_window()) or layout())
    real = getattr(worker, step)

    def step_with_a_switch(*args, **options):
        if step != "_connection_for_request" or asked_window.is_set():  # its first call belongs to the window
            two.switch()
        asked_window.set()
        return real(*args, **options)

    monkeypatch.setattr(worker, step, step_with_a_switch)
    turn = two.bench.ask()
    assert two.asked == ["A"] and turn.saved_reply == "Fine."
    assert two.a.requests[-1].body["model"] == MISTRAL and _roles(two.a) == ["user"], "in the layout of its own model"
    assert windows == [SMALL], "fitted to its own window"
    monkeypatch.undo()
    assert worker.connection == two.to_b
    two.bench.ask("And water?", turn.session)
    assert two.asked == ["A", "B"] and two.b.requests[-1].body["model"] == LLAMA and _roles(two.b)[0] == "system"


def test_a_failure_names_the_server_that_failed(two, monkeypatch) -> None:
    def fails(handler, body) -> None:
        two.switch()
        error(500, "out of memory")(handler, body)

    two.a.reply = fails
    turn = two.bench.ask()
    assert "Server A" in turn.explained and "Server B" not in turn.explained and two.asked == ["A"]


def test_a_switch_during_the_reply(two) -> None:
    def replies(handler, body) -> None:
        stream(text("One."), Pause(0.1), text(" Two."), finish())(handler, body)

    two.a.reply = replies
    two.worker.token_streamed.connect(switch := (lambda *_: two.switch()), Qt.ConnectionType.DirectConnection)
    try:
        assert two.bench.ask().saved_reply == "One. Two." and two.asked == ["A"]
    finally:
        two.worker.token_streamed.disconnect(switch)


def test_a_stopped_turn_lets_go_of_its_server(two) -> None:
    two.a.reply = stream(text("Half."), Pause(5), text(" never"))
    session = two.bench.ask(stop_after=0.2).session
    two.switch()
    two.bench.ask(QUESTION, session)
    assert two.asked == ["A", "B"]


# ---------------------------------------------------------------- jobs without a chat


@pytest.mark.parametrize("job", ["generate", "generate_with_progress"])
def test_a_helper_job(two, monkeypatch, job) -> None:
    """The user switches after the job began and before it is sent."""
    real = two.worker._connection_for_request
    monkeypatch.setattr(two.worker, "_connection_for_request", lambda: two.switch() or real())
    getattr(two.worker, job)(task=PrimaryEngineTask.memory_extraction, system="s", user="u")
    assert two.asked == ["A"]
    monkeypatch.undo()
    getattr(two.worker, job)(task=PrimaryEngineTask.memory_extraction, system="s", user="u")
    assert two.asked == ["A", "B"]


def _research(two, monkeypatch, while_searching) -> list[dict]:
    """A whole Deep Research job; the search itself is made up."""
    windows: list[int | None] = []

    def search(query, *, decompose_generate_fn, **_options):
        assert decompose_generate_fn("s", "u") == "Fine."
        while_searching()
        return DeepResearchResult(query=query, sub_queries=(query,), merged_bundle=_bundle(sources=(_source(sid="1", title="Soil"), _source(sid="2", title="Sun"))))

    monkeypatch.setattr(deep_research_worker, "run_deep_research", search)
    job = DeepResearchWorker(synthesis_llm=two.worker)
    job.set_enabled(True)
    n_ctx = job._synthesis_n_ctx
    monkeypatch.setattr(job, "_synthesis_n_ctx", lambda: windows.append(n_ctx()) or windows[-1])
    ended: list[dict] = []

    def finished(result: dict) -> None:
        ended.append(result)
        job.is_running = False

    job.finished.connect(finished, Qt.ConnectionType.DirectConnection)
    job.enqueue({"request_id": "r", "session_id": "", "query": "What do tomatoes need?"})
    job.run()
    return [*ended, {"windows": windows}]


def test_a_research_run(two, monkeypatch) -> None:
    result, seen = _research(two, monkeypatch, two.switch)
    assert set(two.asked) == {"A"} and len(two.asked) > 1, "the search terms and the findings"
    assert result["diagnostics"]["synthesis_applied"] or result["synthesis_status"], result
    assert seen["windows"] == [SMALL]
    before = len(two.b.requests)
    _research(two, monkeypatch, lambda: None)
    assert len(two.b.requests) > before


class _BuiltIn:
    """As much of the built-in engine as a research run needs."""

    def __init__(self) -> None:
        self.asked = 0

    def enqueue_simple_completion(self, _messages, _temperature, _max_tokens, out, done, **_options) -> None:
        self.asked += 1
        out.append("Fine.")
        done.set()

    def consume_last_job_cancelled(self) -> bool:
        return False


@pytest.mark.parametrize("switched", [False, True])
def test_a_research_run_that_began_on_the_built_in_engine(two, monkeypatch, switched) -> None:
    """CD52, CV67: it never goes to a server that the user switches to meanwhile."""
    engine = _BuiltIn()
    monkeypatch.setattr(two.worker, "_native_engine", engine)
    monkeypatch.setattr(two.worker, "engine_mode", "internal")
    result, _seen = _research(two, monkeypatch, lambda: switched and monkeypatch.setattr(two.worker, "engine_mode", "external"))
    assert two.asked == [] and engine.asked == (1 if switched else 2)
    assert "Soil" in result["report_markdown"] and result["synthesis_applied"] is not switched
    assert ("you switched to an external server while this was running" in result["report_markdown"]) is switched
    monkeypatch.setattr(two.worker, "engine_mode", "external")
    two.worker.generate(task=PrimaryEngineTask.memory_extraction, system="s", user="u")
    assert two.asked == ["A"], "only that run is held back"


def test_a_chat_beside_a_research_run(two, monkeypatch) -> None:
    """The run on A and a chat on B at the same time: each keeps its own server and its own window."""
    def chat_on_b() -> None:
        two.switch()
        asked = threading.Thread(target=two.bench.ask)
        asked.start()
        asked.join(20)

    _result, seen = _research(two, monkeypatch, chat_on_b)
    assert len(two.b.requests) == 1 and set(two.asked[:-1]) == {"A"} and seen["windows"] == [SMALL]
    assert two.worker.active_context_window() == OTHER, "Settings shows the server chosen now"
