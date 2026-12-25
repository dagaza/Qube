"""What an external server gets, and what the user gets when it misbehaves (external inference plan, C1a).

Each ``xfail`` shows one finding of the plan's §3. They are strict: the stage that fixes a finding makes its test pass,
which fails the suite until the marker goes, so no fix is silent. The tests without a marker hold today and must go on
holding.
"""
from __future__ import annotations

import time

import pytest

from core.llm_execution_contract import PrimaryEngineTask
from tests.external_engine_bench import QUESTION, ExternalBench, worker_log
from tests.fixtures.fake_inference_server import (
    FakeInferenceServer,
    Pause,
    completion,
    error,
    error_event,
    finish,
    reasoning,
    stream,
    text,
    usage,
)

HELLO = "Hello there."
THOUGHT = "The user wants plants."
ANSWER = "Tomatoes like sun."
CHAT_KEYS = {"messages", "temperature", "max_tokens", "stream", "top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty",
             "cache_prompt"}
HELPER_KEYS = {"messages", "temperature", "max_tokens", "stream", "cache_prompt"}


def shows(finding: str, why: str):
    return pytest.mark.xfail(strict=True, raises=AssertionError, reason=f"{finding}: {why}")


@pytest.fixture(scope="module")
def _bench(_qube_app, tmp_path_factory):
    with FakeInferenceServer() as server:
        yield ExternalBench(server, tmp_path_factory.mktemp("external"))


@pytest.fixture
def bench(_bench):
    _bench.reset()
    return _bench


@pytest.fixture
def server(bench):
    return bench.server


def _generate(bench) -> str:
    return bench.worker.generate(task=PrimaryEngineTask.memory_extraction, system="s", user="u")


def _helper(bench):
    return bench.worker.generate_with_progress(task=PrimaryEngineTask.deep_research_synthesis, system="s", user="u")


# ---------------------------------------------------------------- what works today


def test_a_plain_turn(bench) -> None:
    turn = bench.ask()
    assert (turn.shown, turn.spoken, turn.final) == (HELLO, [HELLO], HELLO)
    assert turn.saved == [("user", QUESTION), ("assistant", HELLO)] and turn.notices == []


def test_what_each_request_carries(bench, server) -> None:
    """LM Studio's users have no model chosen; the bodies they send must not change (C2a)."""
    bench.ask()
    server.reply = completion("x")
    _generate(bench)
    server.reply = stream(text("x"), finish())
    _helper(bench)
    chat, extraction, synthesis = (r.body for r in server.requests)
    assert set(chat) == CHAT_KEYS and set(extraction) == set(synthesis) == HELPER_KEYS
    assert (chat["stream"], extraction["stream"], synthesis["stream"]) == (True, False, True)
    assert [m["role"] for m in chat["messages"]] == ["system", "user"] and chat["messages"][-1]["content"] == QUESTION
    assert all(r.headers["Connection"] == "close" and "Authorization" not in r.headers for r in server.requests)


def test_a_new_chat_clears_the_server_s_cache_first(bench, server) -> None:
    bench.ask()
    bench.ask()
    (hint,) = server.hints
    assert hint.body["max_tokens"] == 1 and hint.body["cache_prompt"] is False and len(server.requests) == 2


def test_the_chat_goes_with_the_next_question(bench, server) -> None:
    turn = bench.ask("First line.\nSecond line.")
    bench.ask("And in winter?", turn.session)
    roles = [(m["role"], m["content"]) for m in server.requests[-1].body["messages"][1:]]
    assert roles[:2] == [("user", "First line.\nSecond line."), ("assistant", HELLO)] and roles[2][0] == "user"


@pytest.mark.parametrize(
    "reply",
    [
        stream(text(None), text(HELLO), finish()),
        stream(b": ping\n\n", b"event: message\n", text(HELLO), finish()),
        stream(text(HELLO), "{not json", finish()),
        stream(reasoning(THOUGHT), text(HELLO), finish()),  # the reasoning is dropped, not shown (CV11, C4b)
    ],
    ids=["null content first", "comments and event names", "a broken line", "a reasoning field"],
)
def test_streams_that_are_read_well(bench, server, reply) -> None:
    server.reply = reply
    turn = bench.ask()
    assert (turn.shown, turn.saved_reply, turn.spoken) == (HELLO, HELLO, [HELLO])


def test_accents_in_the_chat(bench, server) -> None:
    server.reply = stream(text("Café in Zürich – 東京"), finish())
    assert bench.ask().saved_reply == "Café in Zürich – 東京"


# ---------------------------------------------------------------- C2a


@shows("CV3", "no request carries a model")
@pytest.mark.parametrize("job", ["chat", "generate", "helper"])
def test_a_server_that_requires_a_model(bench, server, job) -> None:
    server.model_required = True
    if job == "chat":
        assert bench.ask().saved_reply == HELLO
    elif job == "generate":
        server.reply = completion(HELLO)
        assert _generate(bench) == HELLO
    else:
        assert _helper(bench).text == HELLO


@shows("CV35", "opening another chat waits for the server")
def test_opening_another_chat_does_not_wait(bench, server) -> None:
    server.hint_delay = 1.0
    bench.worker._last_completed_llm_session_id = "another chat"
    started = time.monotonic()
    bench.worker.notify_active_session_changed("this chat")
    assert time.monotonic() - started < 0.5


# ---------------------------------------------------------------- C4a


@shows("CV5", "the main stream's parser is too strict")
@pytest.mark.parametrize(
    "reply",
    [
        stream(text(HELLO), finish(), prefix="data:"),
        stream({"choices": [], "prompt_filter_results": []}, text(HELLO), finish()),
        stream(text(HELLO), finish(), usage(9)),
    ],
    ids=["no space after data:", "no choices in the first chunk", "a usage chunk at the end"],
)
def test_streams_from_other_servers(bench, server, reply) -> None:
    server.reply = reply
    turn = bench.ask()
    assert (turn.shown, turn.saved_reply) == (HELLO, HELLO)


@shows("CV31", "Stop loses the reply, or does nothing until the read times out")
@pytest.mark.parametrize(
    ("reply", "kept"),
    [
        (stream(*[text("word ")] * 50, gap=0.2), "word"),
        (stream(text(HELLO), Pause(30)), HELLO),
        (stream(text(HELLO), first_token_after=30), None),
    ],
    ids=["while text flows", "in a silence", "before the first token"],
)
def test_stop(bench, server, reply, kept) -> None:
    server.reply = reply
    bench.worker._STREAM_READ_TIMEOUT = 1.5
    turn = bench.ask(stop_after=0.3)  # between two words, never as one arrives
    assert turn.seconds < 0.5, f"it took {turn.seconds:.1f} s"
    assert "Error" not in turn.shown and "Timeout" not in turn.shown and "Sorry" not in turn.final
    assert turn.saved_reply is None if kept is None else str(turn.saved_reply).startswith(kept)


@shows("CV34", "deep research decodes the stream by its headers, and splits lines at more than line breaks")
@pytest.mark.parametrize("words", ["Café in Zürich – 東京", "One\u2028line", "One\u0085line"], ids=["accents", "U+2028", "U+0085"])
def test_deep_research_text(bench, server, words) -> None:
    server.reply = stream(text(words), finish())
    assert _helper(bench).text == words


# ---------------------------------------------------------------- C4b


@pytest.mark.parametrize(
    "pieces",
    [
        pytest.param(("<think>\n", THOUGHT, "\n</think>\n\n", ANSWER), id="tags",
                     marks=shows("CV18", "inline reasoning is part of the answer")),
        pytest.param((THOUGHT, "\n</think>\n\n", ANSWER), id="only the closing tag",
                     marks=shows("CV33", "reasoning whose opening tag was in the prompt is part of the answer")),
    ],
)
def test_inline_reasoning_is_not_saved(bench, server, pieces) -> None:
    server.reply = stream(*map(text, pieces), finish())
    turn = bench.ask()
    assert turn.saved_reply == turn.final == ANSWER and THOUGHT in turn.reasoning


@shows("CV18", "inline reasoning is shown and spoken")
def test_inline_reasoning_is_not_shown_or_spoken(bench, server) -> None:
    server.reply = stream(*map(text, ("<think>\n", THOUGHT, "\n</think>\n\n", ANSWER)), finish())
    turn = bench.ask()
    assert (turn.shown, turn.spoken) == (ANSWER, [ANSWER])


# ---------------------------------------------------------------- C5a


@shows("CV6", "a failed helper request leaves no trace")
def test_a_failed_helper_request_is_logged(bench, server) -> None:
    server.reply = error(500, "out of memory")
    with worker_log() as messages:
        assert _generate(bench) == ""
    assert any("500" in m for m in messages), messages


@shows("CV19", "a reasoning model that ran out of budget gives None, and nothing is logged")
def test_a_helper_reply_with_no_text(bench, server) -> None:
    server.reply = completion(None, finish_reason="length", reasoning_content=THOUGHT)
    with worker_log() as messages:
        assert _generate(bench) == ""
    assert messages


@shows("CV24", "a stall is reported as a connection error, and the text is lost")
def test_a_stall_keeps_the_text(bench, server) -> None:
    server.reply = stream(text(HELLO), Pause(30))
    bench.worker._STREAM_READ_TIMEOUT = 0.3
    turn = bench.ask()
    assert "Connection Error" not in turn.shown and turn.saved_reply == HELLO


@shows("CV32", "a reply that was cut short looks finished")
@pytest.mark.parametrize(
    "reply",
    [stream(text(HELLO), end="clean"), stream(text(HELLO), finish("content_filter"))],
    ids=["no finish reason, no [DONE]", "content filter"],
)
def test_a_cut_reply_is_announced(bench, server, reply) -> None:
    server.reply = reply
    turn = bench.ask()
    assert turn.saved_reply == HELLO
    assert [n["kind"] for n in turn.notices] == ["connection_error"]


@shows("CV10", "every failure gives the same text, and what had arrived is lost")
@pytest.mark.parametrize(
    "reply",
    [stream(text(HELLO), error_event("out of memory", 500)), stream(text(HELLO), end="dropped")],
    ids=["an error in the stream", "a dropped connection"],
)
def test_a_failure_keeps_the_text(bench, server, reply) -> None:
    server.reply = reply
    assert bench.ask().saved_reply == HELLO


# ---------------------------------------------------------------- C5b


@shows("CV17", "a failed turn leaves two user messages in a row")
def test_the_question_after_a_failed_turn(bench, server) -> None:
    server.strict_alternation = True
    first = bench.ask()
    assert first.saved_reply == HELLO, "the first turn is fine"
    server.replies.append(error(503))
    bench.ask("How often should I water them?", first.session)
    assert len(server.requests) == 2
    assert bench.ask("And in winter?", first.session).saved_reply == HELLO
