"""Retries before the first token, token counts, and connections that stay open (external inference plan, C7e; CD10, CD43, CD51, CV56)."""
from __future__ import annotations

import ssl
import threading
import time
from email.utils import formatdate

import httpx
import pytest
from PyQt6.QtCore import Qt

import core.inference.client as client_module
import core.inference.stream_reader as stream_reader
import core.inference.transport as transport
from core.inference.client import InferenceClient
from core.inference.connections import InferenceConnection
from core.inference.errors import RequestFailed
from core.inference.sse import Content, Usage
from core.inference.stream_reader import Retrying, StreamReader
from core.llm_execution_contract import PrimaryEngineTask
from tests.external_engine_bench import ExternalBench
from tests.fixtures.fake_inference_server import (
    FakeInferenceServer, Pause, completion, error, error_event, finish, reasoning, stream, text, usage,
)
from tests.test_inference_client import _closed_port, _read, _to

PAYLOAD = {"messages": [{"role": "user", "content": "Hello"}], "stream": True}


@pytest.fixture
def server():
    with FakeInferenceServer() as fake:
        yield fake


@pytest.fixture
def waits(monkeypatch) -> list[float]:
    """The waits, without waiting."""
    waited: list[float] = []
    monkeypatch.setattr(StreamReader, "_pause", lambda _self, seconds, _failure: waited.append(seconds) or True)
    monkeypatch.setattr(client_module, "_wait", lambda seconds, _failure: waited.append(seconds) or True)
    return waited


@pytest.fixture
def elsewhere(monkeypatch) -> None:
    """The fake server counts as one on another computer."""
    monkeypatch.setattr(InferenceConnection, "on_this_computer", False)


def _breaks(handler, _body) -> None:
    """Gone before a word."""
    handler.connection.shutdown(2)
    handler.close_connection = True


def _fails(connection: InferenceConnection, **options) -> RequestFailed:
    with pytest.raises(RequestFailed) as failed:
        _read(InferenceClient(), connection, **options)
    return failed.value


# ---------------------------------------------------------------- what is tried again


@pytest.mark.parametrize("trouble", [error(429), error(502, shape="html"), error(503), error(504), _breaks],
                         ids=["429", "502", "503", "504", "the connection breaks"])
def test_two_failures_and_then_a_reply(server, waits, trouble) -> None:
    server.replies.extend([trouble, trouble])
    assert _read(InferenceClient(), _to(server.base_url)) == "Hello there."
    assert waits == [1.0, 2.0] and [r.body for r in server.requests] == [server.requests[0].body] * 3


def test_a_job_in_one_piece_too(server, waits) -> None:
    server.replies.extend([error(503), completion("Fine.")])
    assert InferenceClient().complete(_to(server.base_url), {"messages": []}, timeouts=(2, 2)).text == "Fine." and waits == [1.0]


def test_the_third_failure_is_told(server, waits) -> None:
    server.reply = error(429, retry_after=3)
    failure = _fails(_to(server.base_url)).failure
    assert failure.message == "The server is busy. Try again in 3 s." and waits == [3.0, 3.0] and len(server.requests) == 3


@pytest.mark.parametrize(("said", "waited"), [("7", [7.0]), ("20", [20.0]), ("0", [1.0]), ("soon", [1.0]), ("-5", [1.0]), ("21", []), ("9" * 400, [])])
def test_the_wait_the_server_asks_for(server, waits, said, waited) -> None:
    server.replies.append(lambda handler, _body: handler.send_json(429, {}, {"Retry-After": said}))
    if waited:
        assert _read(InferenceClient(), _to(server.base_url)) == "Hello there."
    else:
        assert _fails(_to(server.base_url)).failure.kind == "RateLimited" and len(server.requests) == 1, "nobody waits so long"
    assert waits == waited


def test_the_wait_as_a_date(server, waits) -> None:
    server.replies.append(lambda handler, _body: handler.send_json(503, {}, {"Retry-After": formatdate(time.time() + 9, usegmt=True)}))
    _read(InferenceClient(), _to(server.base_url))
    assert 7 < waits[0] <= 9


# ---------------------------------------------------------------- what is not


@pytest.mark.parametrize("reply", [error(400), error(401), error(404), error(500), stream(text("a"), first_token_after=2),
                                   stream(text("a"), end="dropped"), stream(text("a"), Pause(2)), stream(error_event("busy", 503))],
                         ids=["400", "401", "404", "500", "no answer", "breaks off", "falls silent", "an error in the stream"])
def test_asked_once(server, waits, reply) -> None:
    server.reply = reply
    try:
        _read(InferenceClient(), _to(server.base_url), timeouts=(2.0, 0.3))
    except RequestFailed:
        pass
    assert waits == [] and len(server.requests) == 1


def test_nothing_listens_on_this_computer(waits) -> None:
    assert _fails(_to(f"http://127.0.0.1:{_closed_port()}/v1"), timeouts=(20.0, 2.0)).failure.kind == "Unreachable" and waits == []


def test_nothing_listens_elsewhere(waits, elsewhere) -> None:
    assert _fails(_to(f"http://127.0.0.1:{_closed_port()}/v1"), timeouts=(20.0, 2.0)).failure.kind == "Unreachable" and waits == [1.0, 2.0]


def test_what_may_pass(elsewhere) -> None:
    def because(cause: Exception) -> httpx.ConnectError:
        try:
            raise httpx.ConnectError("x") from cause
        except httpx.ConnectError as e:
            return e

    connection = _to("https://example.org/v1")
    assert client_module._may_pass(because(OSError("reset")), connection)
    assert not client_module._may_pass(because(ssl.SSLCertVerificationError("self-signed")), connection)
    assert not client_module._may_pass(httpx.ConnectTimeout("x"), connection), "it has cost 20 s already"
    assert not client_module._may_pass(httpx.InvalidURL("x"), connection)


def test_a_page_and_a_hint_are_asked_once(server, waits) -> None:
    server.pages["/v1/models"] = server.reply = error(503)
    client = InferenceClient()
    for ask in (lambda: client.get_json(_to(server.base_url), f"{server.base_url}/models", timeouts=(2, 2)),
                lambda: client.complete(_to(server.base_url), {}, timeouts=(2, 2), retry=False)):
        with pytest.raises(RequestFailed):
            ask()
    assert waits == [] and len(server.requests) == len(server.page_requests) == 1


def test_leaving_during_a_wait_sends_nothing_more(server) -> None:
    server.reply = error(503, retry_after=1)
    reader = InferenceClient().stream_chat(_to(server.base_url), PAYLOAD, timeouts=(2.0, 2.0))
    event = next(reader.events(lambda: False))
    assert isinstance(event, Retrying) and (event.seconds, event.failure.kind) == (1.0, "ServerError")
    reader.close()
    time.sleep(1.2)
    assert len(server.requests) == 1 and not [t for t in threading.enumerate() if t.name == "external-stream"]


# ---------------------------------------------------------------- token counts


def _counts(client: InferenceClient, connection: InferenceConnection) -> list[Usage]:
    return [e for e in client.stream_chat(connection, PAYLOAD, timeouts=(2.0, 2.0)).events(lambda: False) if isinstance(e, Usage)]


def test_a_server_that_refuses_to_count_is_asked_without(server, waits) -> None:
    server.rejected_params = ("stream_options",)
    client = InferenceClient()
    for _ in range(2):
        assert _read(client, _to(server.base_url)) == "Hello there."
    assert ["stream_options" in r.body for r in server.requests] == [True, False, False] and waits == []
    assert _read(client, _to(server.base_url, "another")) == "Hello there." and len(server.requests) == 5, "each server for itself"


@pytest.mark.parametrize(("status", "asked"), [(400, 2), (422, 2), (500, 1)])
def test_which_refusal_counts(server, status, asked) -> None:
    server.replies.append(lambda h, _b: h.send_json(status, {"detail": [{"loc": ["body", "stream_options"], "msg": "Extra inputs are not permitted"}]}))
    try:
        _read(InferenceClient(), _to(server.base_url))
    except RequestFailed:
        pass
    assert len(server.requests) == asked


def test_another_refusal_stays_one(server) -> None:
    server.rejected_params = ("messages",)
    assert _fails(_to(server.base_url)).failure.kind == "Refused" and len(server.requests) == 1


def test_a_job_in_one_piece_doesn_t_ask_for_counts(server) -> None:
    server.reply = completion("x")
    InferenceClient().complete(_to(server.base_url), {"messages": []}, timeouts=(2, 2))
    assert "stream_options" not in server.requests[0].body


def test_counts_at_the_end(server) -> None:
    server.reply = stream(text("Hi."), finish(), usage(12, 3))
    assert _counts(InferenceClient(), _to(server.base_url)) == [Usage(12, 3)]


# ---------------------------------------------------------------- after the last word


@pytest.mark.parametrize("silent", [Pause(9), b": ping\n\n"], ids=["silence", "it breaks"])
def test_a_whole_reply_is_whole(server, monkeypatch, silent) -> None:
    """Some servers never close. Others break the connection after the last word."""
    monkeypatch.setattr(stream_reader, "_AFTER_FINISH_S", 0.2)
    server.reply = stream(text("Whole."), finish(), silent, end="dropped")
    started = time.monotonic()
    assert _read(InferenceClient(), _to(server.base_url), timeouts=(2.0, 5.0)) == "Whole." and time.monotonic() - started < 2


# ---------------------------------------------------------------- connections


def test_a_connection_elsewhere_is_used_again(server, elsewhere) -> None:
    server.idle_s = 5.0
    client = InferenceClient()
    for _ in range(3):
        assert _read(client, _to(server.base_url)) == "Hello there."
        time.sleep(0.05)  # its thread reads what follows [DONE]
    client.get_json(_to(server.base_url), f"{server.base_url}/models", timeouts=(2, 2))
    assert server.connections == 1 and "close" not in {r.headers["Connection"] for r in server.requests}


def test_one_on_this_computer_is_not(server) -> None:
    server.idle_s = 5.0
    client = InferenceClient()
    for _ in range(2):
        _read(client, _to(server.base_url))
    assert server.connections == 2


def test_a_reply_that_was_left_takes_its_connection_along(server, elsewhere) -> None:
    server.idle_s = 5.0
    left = threading.Event()

    def long(handler, _body) -> None:
        try:
            stream(*[text("word ")] * 400, gap=0.01)(handler, _body)
        except OSError:
            left.set()
            raise

    server.replies.append(long)
    client = InferenceClient()
    reader = client.stream_chat(_to(server.base_url), PAYLOAD, timeouts=(2.0, 2.0))
    next(e for e in reader.events(lambda: False) if isinstance(e, Content))
    reader.close()
    assert left.wait(2), "the server notices"
    assert _read(client, _to(server.base_url)) == "Hello there." and server.connections == 2


@pytest.mark.parametrize(("gap", "connections"), [(0.05, 1), (0.45, 2)])
def test_a_connection_is_given_up_before_the_server_does(server, elsewhere, monkeypatch, gap, connections) -> None:
    monkeypatch.setattr(transport, "_KEPT_S", 0.3)
    server.idle_s = 5.0
    client = InferenceClient()
    for _ in range(2):
        _read(client, _to(server.base_url))
        time.sleep(gap)
    assert server.connections == connections


def test_how_long_a_connection_is_kept() -> None:
    assert transport._KEPT_S <= 3.0, "vLLM and llama-server close one after 5 s (CV56)"


def test_a_server_that_goes_on_after_its_last_word_is_left(server, elsewhere) -> None:
    server.reply = stream(text("Hi."), finish(), "[DONE]", *[b": ping\n\n"] * 500, gap=0.0, end="clean")
    slow = server.reply
    server.reply = lambda handler, body: (setattr(handler, "send_chunk", lambda data, send=handler.send_chunk: (send(data), time.sleep(0.01))), slow(handler, body))
    reader = InferenceClient().stream_chat(_to(server.base_url), PAYLOAD, timeouts=(2.0, 2.0))
    assert [e.text for e in reader.events(lambda: False) if isinstance(e, Content)] == ["Hi."]
    reader.close()
    time.sleep(0.3)
    assert not [t for t in threading.enumerate() if t.name == "external-stream"]


# ---------------------------------------------------------------- a whole turn, and a job


@pytest.fixture(scope="module")
def _bench(_qube_app, tmp_path_factory):
    with FakeInferenceServer() as fake:
        yield ExternalBench(fake, tmp_path_factory.mktemp("retries"))


@pytest.fixture
def bench(_bench):
    _bench.reset()
    return _bench


@pytest.fixture
def status(bench):
    said: list[str] = []
    bench.worker.status_update.connect(said.append, Qt.ConnectionType.DirectConnection)
    yield said
    bench.worker.status_update.disconnect(said.append)


def test_a_turn_on_a_busy_server(bench, status, monkeypatch) -> None:
    monkeypatch.setattr(StreamReader, "_pause", lambda self, seconds, failure: self._items.put(Retrying(seconds, failure)) or True)
    bench.server.replies.extend([error(429), error(429)])
    turn = bench.ask()
    assert turn.saved_reply == "Hello there." and turn.notices == [] and len(bench.server.requests) == 3
    at = status.index("Synthesizing...")
    assert status[at + 1 : at + 4] == [
        "The server is busy. Trying again in 1 s...", "The server is busy. Trying again in 2 s...", "Synthesizing..."]


def test_stop_during_a_wait(bench) -> None:
    bench.server.reply = error(503, retry_after=15)
    turn = bench.ask(stop_after=0.3)
    assert turn.seconds < 0.5 and turn.explained == "" and turn.saved_reply is None and len(bench.server.requests) == 1


def test_a_turn_s_time_starts_with_the_try_that_works(bench, monkeypatch) -> None:
    monkeypatch.setattr(client_module, "_WAITS_S", (0.5,))
    monkeypatch.setattr(bench.worker, "_MAX_STREAM_WALL_SECONDS", 0.3)
    bench.server.replies.append(error(503))
    assert bench.ask().explained == ""


def test_the_cache_hint_is_sent_once(bench) -> None:
    first = bench.ask()
    bench.server.pages["/v1/chat/completions"] = error(503)
    bench.worker.notify_active_session_changed("another")
    time.sleep(1.4)
    assert first.saved_reply and len(bench.server.hints) == 1


@pytest.mark.parametrize(("after", "longest"), [([usage(12, 3)], 5.0), ([usage(12, 3), Pause(9)], 5.0), ([Pause(9)], 0.2), ([], 5.0)],
                         ids=["counts", "counts, and it stays", "nothing, and it stays", "the end"])
def test_a_streamed_job_reads_the_counts(bench, monkeypatch, after, longest) -> None:
    monkeypatch.setattr(stream_reader, "_AFTER_FINISH_S", longest)
    bench.server.reply = stream(reasoning("Hm."), text("Fine."), finish(), *after)
    seen: list[dict] = []
    real = bench.worker._stream_helper_over_http
    monkeypatch.setattr(bench.worker, "_stream_helper_over_http", lambda *args, **options: seen.append(args[5]) or real(*args, **options))
    result = bench.worker.generate_with_progress(task=PrimaryEngineTask.deep_research_synthesis, system="s", user="u")
    assert (result.text, result.status) == ("Fine.", "ok") and result.seconds < 2
    assert seen[0].get("usage") == (Usage(12, 3) if usage(12, 3) in after else None)


def test_the_turn_knows_the_counts(bench, monkeypatch) -> None:
    import workers.llm_worker as llm_worker

    results: list = []

    class _Consumer(llm_worker.TurnStreamConsumer):
        def __init__(self, *args, **options) -> None:
            super().__init__(*args, **options)
            results.append(self.result)

    monkeypatch.setattr(llm_worker, "TurnStreamConsumer", _Consumer)
    bench.server.reply = stream({**text("Hi."), "usage": {"prompt_tokens": 12, "completion_tokens": 1}}, finish(), usage(12, 3))
    bench.ask()
    assert results[0].usage == Usage(12, 3), "the last ones"
