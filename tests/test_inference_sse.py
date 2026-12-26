"""The parser of streamed replies, and the reader that Stop doesn't wait for (external inference plan, C4a; §5.6, CD33)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from core import helper_progress_wait as hpw
from core.inference.client import InferenceClient
from core.inference.connections import InferenceConnection
from core.inference.errors import RequestFailed
from core.inference.reasoning import separate
from core.inference.sse import AnsweredBy, Content, Finish, Reasoning, StreamError, Usage, parse
from core.inference.stream_reader import Opened, StreamReader
from core.llm_execution_contract import PrimaryEngineTask
from tests.external_engine_bench import ExternalBench
from tests.fixtures.fake_inference_server import FakeInferenceServer, Pause, error, error_event, finish, stream, text

CAPTURES = sorted(Path(__file__).parent.glob("fixtures/**/*.sse"))


def _events(*lines: bytes | str | dict) -> list:
    return list(parse(b"data: " + json.dumps(x).encode() if isinstance(x, dict) else x for x in lines))


def _chunk(finish_reason=None, **delta) -> dict:
    return {"choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}


# ---------------------------------------------------------------- the parser


@pytest.mark.parametrize(
    ("lines", "events"),
    [
        ([b'data:{"choices":[{"delta":{"content":"a"}}]}'], [Content("a")]),
        ([b": ping", b"event: message", b"id: 5", b"retry: 10", b"", _chunk(content="a")], [Content("a")]),
        ([_chunk(content="a"), b"data: [DONE]", _chunk(content="b")], [Content("a"), Finish("")]),
        ([_chunk("stop"), b"data: [DONE]"], [Finish("stop")]),
        ([{"choices": [], "prompt_filter_results": []}, {"choices": None}, {}, _chunk(content="a")], [Content("a")]),
        ([_chunk(role="assistant"), _chunk(content=None), {"choices": [{"delta": None}]}], [Content("")] * 3),
        ([_chunk("stop", content="a")], [Content("a"), Finish("stop")]),
        ([_chunk("length")], [Finish("length")]),
        ([_chunk(reasoning_content="r"), _chunk(reasoning="s", content="")], [Reasoning("r"), Reasoning("s")]),
        ([_chunk(reasoning="r", content="a")], [Reasoning("r"), Content("a")]),
        ([{"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 2}}], [Usage(9, 2)]),
        ([{"usage": {"prompt_tokens": None}}, {"usage": None}], [Usage(None, None)]),
        ([{"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 8},
                                    "completion_tokens_details": {"reasoning_tokens": 3}}}], [Usage(9, 5, 8, 3)]),
        ([{"usage": {"prompt_tokens": 9, "completion_tokens": 5, "prompt_tokens_details": None}}], [Usage(9, 5)]),
        ([_chunk(content="a") | {"model": "m"}, _chunk(content="b") | {"model": "m"}], [AnsweredBy("m"), Content("a"), Content("b")]),
        ([{"error": {"message": "full", "code": 500, "param": "p"}}, _chunk(content="a")], [StreamError("full", 500, "p")]),
        ([{"error": "full"}], [StreamError("full")]),
        ([_chunk(content="a") | {"error": None}], [Content("a")]),
        ([b"data: {broken", b"data: 5", _chunk(content="a")], [Content("a")]),
        ([b"data: {broken"] * 20 + [_chunk(content="a")] + [b"data: {broken"] * 20, [Content("a")]),
        ([b"data: {broken"] * 21, [StreamError("The server's reply can't be read.")]),
        (['data: {"choices":[{"delta":{"content":"é"}}]}'], [Content("é")]),
        ([b'data: {"choices":[{"delta":{"content":"\xff"}}]}'], [Content("\ufffd")]),
        ([{"choices": [{"delta": {"content": ["a"]}}]}], [Content("")]),
    ],
)
def test_what_a_line_means(lines, events) -> None:
    assert _events(*lines) == events


@pytest.mark.parametrize("capture", CAPTURES, ids=lambda p: p.stem)
def test_recorded_replies(capture) -> None:
    events = _events(*capture.read_bytes().split(b"\n"))
    kinds = [type(e) for e in events]
    assert kinds[0] is AnsweredBy and kinds.count(AnsweredBy) == kinds.count(Finish) == 1
    assert StreamError not in kinds
    assert (Reasoning in kinds) == ("no-reasoning" not in capture.stem)


# ---------------------------------------------------------------- the reader


@pytest.fixture(scope="module")
def _bench(_qube_app, tmp_path_factory):
    with FakeInferenceServer() as server:
        yield ExternalBench(server, tmp_path_factory.mktemp("reader"))


@pytest.fixture
def bench(_bench):
    _bench.reset()
    return _bench


def _reader(server) -> StreamReader:
    return InferenceClient().stream_chat(InferenceConnection("x", "The server", "lmstudio", server.base_url), {"messages": []}, timeouts=(2, 2))


def _read(server, cancelled=lambda: False) -> list:
    return list(_reader(server).events(cancelled))


def test_events_come_in_order_and_errors_come_through(bench) -> None:
    server = bench.server
    server.reply = stream(*[text(str(i)) for i in range(200)], finish())
    opened, *events = _read(server)
    assert isinstance(opened, Opened)
    assert "".join(e.text for e in events if isinstance(e, Content)) == "".join(map(str, range(200)))
    server.reply = error(503)
    with pytest.raises(RequestFailed) as failed:
        _read(server)
    assert (failed.value.failure.kind, failed.value.failure.status) == ("ServerError", 503)


def test_nothing_is_given_after_stop(bench) -> None:
    bench.server.reply = stream(*[text("a")] * 5, finish())
    seen: list = []
    reader = _reader(bench.server)
    for event in reader.events(lambda: len(seen) >= 2):
        seen.append(event)
        time.sleep(0.05)
    assert len(seen) == 2


@pytest.mark.parametrize("first", [stream(text("Old. "), Pause(0.6), text("Old again."), finish()), stream(text("Old."), first_token_after=0.6)],
                         ids=["in a silence", "before the first token"])
def test_the_next_message_right_after_stop(bench, first) -> None:
    bench.server.replies.append(first)
    stopped = bench.ask(stop_after=0.2)
    following = bench.ask("And in winter?", stopped.session)
    time.sleep(0.6)  # the old reply goes on meanwhile, and nobody hears it
    assert following.shown == following.saved_reply == "Hello there."
    assert "Old again" not in str(stopped.saved) + following.shown + str(bench.db.get_session_history(stopped.session))


def test_a_stopped_reply_is_left_to_the_server_no_longer(bench) -> None:
    """While text flows, the connection closes with the next piece, so the server can stop writing."""
    sent: list[int] = []

    def endless(handler, _body) -> None:
        handler.start_stream("text/event-stream")
        for i in range(200):
            handler.send_chunk(b"data: " + json.dumps(text("word ")).encode() + b"\n\n")
            sent.append(i)
            handler.pause(0.02)

    bench.server.reply = endless
    bench.ask(stop_after=0.2)
    time.sleep(0.3)
    count = len(sent)
    time.sleep(0.2)
    assert len(sent) == count < 60


# ---------------------------------------------------------------- what the turn and Deep Research make of it


def test_a_reply_that_hit_its_limit_is_announced(bench) -> None:
    bench.server.reply = stream(text("Tomatoes like"), finish("length"))
    turn = bench.ask()
    assert turn.saved_reply == "Tomatoes like"
    assert [(n["kind"], n["reason"]) for n in turn.notices] == [("max_tokens", "finish_reason_length")]


def test_deep_research_never_takes_half_a_report_for_a_whole_one(bench) -> None:
    bench.server.reply = stream(text("Half a report"), error_event("out of memory", 500))
    result = bench.worker.generate_with_progress(task=PrimaryEngineTask.deep_research_synthesis, system="s", user="u")
    assert (result.status, result.text) == (hpw.STATUS_FAILED, "")


@pytest.mark.parametrize("capture", CAPTURES, ids=lambda p: p.stem)
def test_separating_changes_no_recorded_reply(capture) -> None:
    def joined(events, kind) -> str:
        return "".join(e.text for e in events if isinstance(e, kind))

    events = _events(*capture.read_bytes().split(b"\n"))
    after = list(separate(events))
    assert joined(after, Reasoning) == joined(events, Reasoning)
    assert joined(after, Content) == joined(events, Content).lstrip() and len(after) == len(events)
