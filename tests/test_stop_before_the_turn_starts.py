"""Stop pressed after a message is sent, but before the turn's thread has started (external inference plan, CV69)."""
from __future__ import annotations

import threading
import time

import pytest

import workers.llm_worker as llm_worker
from tests.external_engine_bench import QUESTION, ExternalBench
from tests.fixtures.fake_inference_server import FakeInferenceServer
from tools.eval_instructions.runner import StubEngine

WORDS = 60


class _SlowEngine(StubEngine):
    """Writes a word every 50 ms until it is stopped. Like the real one, it forgets an earlier Stop when it is asked."""

    def enqueue_generation(self, messages, temperature, max_tokens, token_queue, done_event, **options) -> None:
        self.requests.append({"messages": messages})
        self._cancel_generation = False

        def write() -> None:
            said = ""
            for n in range(WORDS):
                if self._cancel_generation:
                    break
                said += f"word{n} "
                token_queue.put(("delta", f"word{n} "))
                time.sleep(0.05)
            token_queue.put(("end", said))
            done_event.set()

        threading.Thread(target=write, daemon=True).start()


@pytest.fixture(params=["external", "internal"])
def bench(request, _qube_app, tmp_path):
    with FakeInferenceServer() as server:
        bench = ExternalBench(server, tmp_path)
        bench.reset()
        bench.worker.engine_mode = request.param
        if request.param == "internal":
            bench.worker._native_engine = _SlowEngine()
        yield bench


@pytest.fixture
def late(monkeypatch):
    """The turn's thread starts, but gets to run only after ``go``: a busy computer."""
    go, run = threading.Event(), llm_worker.LLMWorker.run
    monkeypatch.setattr(llm_worker.LLMWorker, "run", lambda self: (go.wait(10), run(self))[1])
    return go


def test_the_turn_is_stopped(bench, late) -> None:
    worker, session = bench.worker, bench.new_session()
    worker.generate_response(QUESTION, session)
    assert worker.isRunning(), "so the app passes Stop on"
    worker.cancel_generation()
    late.set()
    assert worker.wait(20_000)
    assert not bench.server.requests, "nothing is sent after Stop"
    assert bench._turn.shown.count("word") < WORDS / 4, "the built-in engine stops at once"
    assert "Hello" not in bench._turn.shown


def test_the_next_message_is_answered(bench, late) -> None:
    late.set()
    worker, session = bench.worker, bench.new_session()
    worker.cancel_generation()  # with no turn at all
    turn = bench.ask(session=session)
    assert turn.shown == "Hello there." if worker.engine_mode == "external" else turn.shown.count("word") == WORDS, "the whole reply"


def test_a_second_message_does_not_take_stop_back(bench, late) -> None:
    """It is refused while the first turn runs."""
    worker, session = bench.worker, bench.new_session()
    worker.generate_response(QUESTION, session)
    worker.cancel_generation()
    worker.generate_response("And cucumbers?", session)
    late.set()
    assert worker.wait(20_000)
    assert not bench.server.requests and bench._turn.shown.count("word") < WORDS / 4 and "Hello" not in bench._turn.shown
