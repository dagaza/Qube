"""Errors that say what happened (external inference plan, C5a; §5.8, CD34)."""
from __future__ import annotations

import logging
import types

import httpx
import pytest
from PyQt6.QtCore import Qt

import workers.llm_worker as llm_worker
from core.inference.connections import InferenceConnection
from core.inference.errors import from_end, from_exception, from_stream
from core.inference.sse import StreamError
from core.inference.stream_reader import StreamReader
from core.llm_execution_contract import PrimaryEngineTask
from core.notification_types import NotificationSeverity
from tests.external_engine_bench import ExternalBench, worker_log
from tests.fixtures.fake_inference_server import FakeInferenceServer, Pause, completion, error, error_event, finish, reasoning, stream, text
from ui.views.conversations_view import MessageWrapper, TurnErrorLabel

HALF = "Tomatoes like"
SECRET = "sk-made-up"


@pytest.fixture(autouse=True)
def _no_waits(monkeypatch) -> None:
    """A busy server is asked three times (C7e); only the last answer counts here."""
    monkeypatch.setattr(StreamReader, "_pause", lambda *_args: True)


@pytest.fixture(scope="module")
def _bench(_qube_app, tmp_path_factory):
    with FakeInferenceServer() as server:
        yield ExternalBench(server, tmp_path_factory.mktemp("errors"))


@pytest.fixture
def bench(_bench):
    _bench.reset()
    return _bench


def _kinds(turn) -> list[str]:
    return [n["error_kind"] for n in turn.notices if n["kind"] == "connection_error"]


# ---------------------------------------------------------------- nothing arrived

LM_STUDIO_TOO_LONG = ("The number of tokens to keep from the initial prompt is greater than the context length (n_keep: 7520>= n_ctx: 4096). "
                      "Try to load the model with a larger context length, or provide a shorter input.")

REFUSALS = {
    "a wrong key": (error(401, f"Incorrect API key provided: {SECRET}"), "AuthRejected", "The server rejected the credentials (401)."),
    "Ollama, no name": (error(400, "model is required"), "ModelMissing", "The server has no model named “m”. Pick another in"),
    "Ollama, a wrong name": (error(404, "model 'm' not found", type="not_found_error"), "ModelMissing", "The server has no model named “m”."),
    "another page": (error(404, "Not here", shape="html"), "Refused", "The server refused the request (404)."),
    "busy": (error(429, "slow down", retry_after=7), "RateLimited", "The server is busy. Try again in 7 s."),
    "busy, no time": (error(429, "slow down"), "RateLimited", "The server is busy. Try again in a moment."),
    "out of memory": (error(500, "model requires more system memory"), "ServerError", "The server returned an error (500): model requires more system memory"),
    "a proxy's page": (error(502, "Bad gateway", shape="html"), "ServerError", "The server returned an error (502)."),
    "LM Studio, too long": (error(400, LM_STUDIO_TOO_LONG, shape="ollama"), "ContextOverflow", "This question, with what Qube added to answer it, is longer than the model's context window."),
    "vLLM, too long": (error(400, "This model's maximum context length is 4096 tokens.", shape="vllm"), "ContextOverflow", "This question, with what Qube added to answer it, is longer than the model's context window."),
    "OpenAI, too long": (error(400, "Please reduce it.", code="context_length_exceeded"), "ContextOverflow", "This question, with what Qube added to answer it, is longer than the model's context window."),
    "Azure's filter": (error(400, "Filtered.", code="content_filter"), "ContentFiltered", "The server's content filter blocked this request."),
    "a parameter": (error(400, "Unknown field: top_k", param="top_k"), "Refused", "The server refused the request (400): Unknown field: top_k"),
}


@pytest.mark.parametrize(("reply", "kind", "words"), REFUSALS.values(), ids=REFUSALS)
def test_a_request_that_is_refused(bench, reply, kind, words) -> None:
    bench.connect(model="m")
    bench.server.reply = reply
    with worker_log() as log:
        turn = bench.ask()
    assert _kinds(turn) == [kind] and turn.explained.startswith(words), turn.explained
    assert turn.shown == turn.final == "" and turn.spoken == [] and turn.saved_reply is None
    line = next(m for m in log if "The reply failed" in m)
    assert kind in line and "http" not in line.lower() and SECRET not in "".join(log) + str(turn.notices)


def test_no_server(bench, monkeypatch) -> None:
    monkeypatch.setattr(bench.worker, "_STREAM_CONNECT_TIMEOUT", 20)  # as in Qube: Windows needs 2 s to refuse a closed port
    bench.worker.connection = InferenceConnection("builtin:lmstudio", "LM Studio", "lmstudio", "http://127.0.0.1:9/v1")
    turn = bench.ask()
    assert _kinds(turn) == ["Unreachable"] and turn.explained == "Can't reach LM Studio (127.0.0.1:9). Check that it is running."


def test_no_answer_in_time(bench) -> None:
    bench.worker._STREAM_READ_TIMEOUT = 0.3
    bench.server.reply = stream(text(HALF), first_token_after=5)
    turn = bench.ask()
    assert _kinds(turn) == ["Timeout"] and turn.explained.startswith("The server didn't answer in time.")


@pytest.mark.parametrize("reply", [stream(finish()), stream(reasoning("Hm."), finish()), stream(reasoning("Hm."), finish("length"))],
                         ids=["empty", "stopped after thinking", "thought to the limit"])
def test_a_reply_with_no_answer(bench, reply, request) -> None:
    bench.connect(model="m")
    bench.server.reply = reply
    turn = bench.ask()
    words = {"empty": "The server returned an empty reply.", "stopped": "m stopped after thinking", "thought": "m spent the whole reply on thinking"}
    assert _kinds(turn) == ["EmptyAnswer"] and turn.explained.startswith(words[request.node.callspec.id.split()[0]])
    assert ("may be in the thinking above" in turn.explained) == (request.node.callspec.id == "stopped after thinking"), "CV53"
    assert turn.saved_reply is None


# ---------------------------------------------------------------- a part arrived

BROKEN = {
    "an error in the stream": (stream(text(HALF), error_event("out of memory", 500)), "StreamError", "The server stopped the reply: out of memory"),
    "too long, in the stream": (stream(text(HALF), error_event("the context window is full")), "ContextOverflow", "This is longer"),
    "a stall": (stream(text(HALF), Pause(5)), "Stall", "The server stopped sending for 0 s; the reply may be incomplete."),
    "a dropped connection": (stream(text(HALF), end="dropped"), "Incomplete", "The connection to The server broke; the reply may be incomplete."),
    "no end": (stream(text(HALF), end="clean"), "Incomplete", "The reply may be incomplete."),
    "a content filter": (stream(text(HALF), finish("content_filter")), "ContentFiltered", "The server's content filter stopped this reply."),
}


@pytest.mark.parametrize(("reply", "kind", "words"), BROKEN.values(), ids=BROKEN)
def test_what_arrived_is_kept(bench, reply, kind, words) -> None:
    bench.worker._STREAM_READ_TIMEOUT = 0.3
    enrichment: list[dict] = []
    bench.worker.enrichment_context_ready.connect(enrichment.append)
    bench.server.reply = reply
    try:
        turn = bench.ask()
    finally:
        bench.worker.enrichment_context_ready.disconnect(enrichment.append)
    assert _kinds(turn) == [kind] and turn.explained.startswith(words), turn.explained
    assert turn.shown == turn.saved_reply == turn.final == HALF
    assert bench.worker._turn_enrichment_mode == "skip", "the memory learns nothing from half a reply"
    assert not bench.worker._successfully_finished


def test_a_broken_reply_is_not_said_to_have_hit_the_limit(bench, monkeypatch) -> None:
    monkeypatch.setattr(llm_worker, "probable_max_tokens_truncation", lambda *_a, **_k: "looks cut")
    bench.server.reply = stream(text(HALF), end="dropped")
    assert [n["kind"] for n in bench.ask().notices] == ["connection_error"]


@pytest.mark.parametrize("reply", [stream(text(HALF), finish()), stream(text(HALF)), stream(text(HALF), finish(), end="clean"), stream(text(HALF), finish("length"))],
                         ids=["whole", "only [DONE]", "no [DONE]", "its limit"])
def test_a_whole_reply_gets_no_explanation(bench, reply) -> None:
    bench.server.reply = reply
    turn = bench.ask()
    assert turn.saved_reply == HALF and _kinds(turn) == [] and bench.worker._successfully_finished


@pytest.mark.parametrize("reply", [stream(text(HALF), Pause(5)), stream(text(HALF), first_token_after=5)], ids=["with text", "with none"])
def test_stop_is_no_failure(bench, reply) -> None:
    bench.server.reply = reply
    assert _kinds(bench.ask(stop_after=0.2)) == []


def test_a_loop_that_qube_ended_is_no_failure(bench) -> None:
    bench.server.reply = stream(text("Sure.\n"), *[text("spam ")] * 400, finish())
    turn = bench.ask()
    assert bench.worker._turn_stream_degeneration_cancelled and _kinds(turn) == []


# ---------------------------------------------------------------- jobs without a chat


@pytest.mark.parametrize(
    ("reply", "answer", "logged"),
    [
        (completion("Fine."), "Fine.", ""),
        (completion("<think>\nHm.\n</think>\n\nFine."), "Fine.", ""),
        (completion("Hm.\n</think>\n\nFine."), "Fine.", ""),
        (completion(None, finish_reason="length"), "", "gave no text (finish reason: length)"),
        (error(500, "out of memory"), "", "ServerError (500): out of memory"),
        (error(200, "a page", shape="html"), "", "Unreadable"),
        (lambda handler, _body: handler.send_json(200, {"choices": []}), "", "Unreadable"),
        (lambda handler, _body: handler.send_json(200, {"choices": ["Fine."]}), "", "Unreadable"),
    ],
)
def test_a_helper_job(bench, reply, answer, logged) -> None:
    bench.server.reply = reply
    with worker_log() as everything, worker_log(logging.WARNING) as problems:
        assert bench.worker.generate(task=PrimaryEngineTask.memory_extraction, system="s", user="u") == answer
    assert (logged in "".join(problems)) if logged else not problems
    assert "http" not in "".join(everything)


def test_a_failed_report_is_logged_without_an_address(bench) -> None:
    bench.server.reply = error(503, "loading")
    with worker_log() as log:
        result = bench.worker.generate_with_progress(task=PrimaryEngineTask.deep_research_synthesis, system="s", user="u")
    assert result.status == "failed" and any("ServerError (503): loading" in m for m in log) and "http" not in "".join(log)


# ---------------------------------------------------------------- the classification alone

SERVER = InferenceConnection("x", "vLLM", "vllm", f"http://me:{SECRET}@10.0.0.5:8000/v1", "m")


def test_a_key_in_the_address_is_never_shown() -> None:
    failure = from_exception(httpx.ConnectError(f"Max retries: {SERVER.base_url}"), SERVER)
    assert "(10.0.0.5:8000)" in failure.message and SECRET not in str(failure.notice(SERVER)) + failure.for_log(SERVER)


def test_what_a_server_says_is_short_and_on_one_line() -> None:
    failure = from_stream(StreamError("bad\n\nthing, see https://example.com/x?key=1 " + "x" * 1000), SERVER)
    assert failure.detail.startswith("bad thing, see … xxx") and len(failure.detail) <= 301


def test_no_model_loaded() -> None:
    lm_studio = InferenceConnection("builtin:lmstudio", "LM Studio", "lmstudio", "http://127.0.0.1:1234/v1")
    failure = from_stream(StreamError("No models loaded. Please load a model in the developer page."), lm_studio)
    assert (failure.kind, failure.message) == ("ModelMissing", "LM Studio has no model loaded. Load one there, or pick one in Settings → AI & Models.")


def test_the_model_without_a_name() -> None:
    lm_studio = InferenceConnection("builtin:lmstudio", "LM Studio", "lmstudio", "http://127.0.0.1:1234/v1")
    assert from_end(lm_studio, text="", reasoned=True, finish="stop").message.startswith("The model stopped after thinking")


# ---------------------------------------------------------------- the chat and the notification


def _errors_shown(view) -> list[str]:
    layout = view.transcript_layout
    rows = [layout.itemAt(i).widget() for i in range(layout.count())]
    return [w.bubble.text() for w in rows if isinstance(w, MessageWrapper) and isinstance(w.bubble, TurnErrorLabel)]


@pytest.fixture
def view(main_window, monkeypatch):
    view = main_window.conversations_view
    chats = {"one": [{"role": "user", "content": "Hi"}], "two": [{"role": "user", "content": "Hello"}]}
    monkeypatch.setattr(view, "db", types.SimpleNamespace(get_session_history=lambda sid: chats.get(sid, []), chats=chats))
    before = view.active_session_id
    view._clear_transcript()
    view.active_session_id = "one"
    yield view
    view._turn_errors_by_session.clear()
    view._clear_transcript()
    view.active_session_id = before


def test_the_chat_explains_until_it_goes_on(view, monkeypatch) -> None:
    for name in ("_sync_telemetry_session_egress", "_restore_session_sticky_file_chip"):
        monkeypatch.setattr(view, name, lambda *_a: None)
    view.log_user_message("Hi", pending_assistant=True)
    view.show_turn_error("one", "The server is <b>busy</b>.")
    assert view._agent_typing_wrapper is None, "the dots make room for the line"
    assert view.findChild(TurnErrorLabel).textFormat() == Qt.TextFormat.PlainText
    view.on_llm_response_finished("one", "")
    assert _errors_shown(view) == ["The server is <b>busy</b>."]
    view._open_session("two")
    assert _errors_shown(view) == []
    view._open_session("one")
    assert _errors_shown(view) == ["The server is <b>busy</b>."], "it is still there after another chat"
    view.db.chats["one"] += [{"role": "user", "content": "Again?"}]
    view._open_session("one")
    assert _errors_shown(view) == [], "the chat went on"


def test_a_failure_in_another_chat_waits_there(view) -> None:
    view.show_turn_error("two", "Busy.")
    assert _errors_shown(view) == [] and view._turn_errors_by_session["two"] == ("Busy.", 1)


def test_the_line_follows_the_theme(view) -> None:
    view.show_turn_error("one", "Busy.")
    label = view.findChild(TurnErrorLabel)
    label.setStyleSheet("")
    view._refresh_transcript_theme()
    assert view._theme(True).warning in label.styleSheet() or view._theme(False).warning in label.styleSheet()


@pytest.mark.parametrize(("in_front", "on_screen", "chat", "told", "button"), [
    (True, True, "one", False, None),  # the line in the chat is enough
    (True, True, "two", True, None), (True, False, "one", True, None),  # another chat, or Settings
    (False, True, "one", True, "Open Qube"),
])
def test_a_failed_reply_is_not_told_twice(monkeypatch, in_front, on_screen, chat, told, button) -> None:
    import main

    events = []
    window = types.SimpleNamespace(isActiveWindow=lambda: in_front, notification_service=types.SimpleNamespace(emit=events.append),
                                   conversations_view=types.SimpleNamespace(isVisible=lambda: on_screen, active_session_id=chat))
    app = types.SimpleNamespace(window=window, tts_worker=types.SimpleNamespace(is_muted=True))
    main.Qube._notify_turn_complete_if_hidden(app, "one", "", "Busy.")
    assert [(e.title, e.action_label) for e in events] == ([("The reply failed", button)] if told else [])
    main.Qube._notify_turn_complete_if_hidden(app, "one", "Fine.")
    assert events[-1].title == "Reply ready"


def test_a_hidden_window_is_not_told_that_the_reply_is_ready(monkeypatch) -> None:
    """The line is in the chat whether or not notifications are on; this one replaces "Reply ready"."""
    import main

    shown, events = [], []
    window = types.SimpleNamespace(
        isActiveWindow=lambda: False,
        conversations_view=types.SimpleNamespace(show_turn_error=lambda *a: shown.append(a), on_llm_response_finished=lambda *a: None),
        notification_service=types.SimpleNamespace(emit=events.append), update_status=lambda *a, **k: None)
    app = types.SimpleNamespace(window=window, tts_worker=types.SimpleNamespace(is_muted=True, enqueue_turn_complete=lambda _s: None))
    app._notify_turn_complete_if_hidden = lambda *a: main.Qube._notify_turn_complete_if_hidden(app, *a)
    monkeypatch.setattr(main, "get_notifications_show_preview", lambda: True)
    main.Qube._on_llm_turn_notice(app, "one", {"kind": "connection_error", "message": "Busy."})
    for _turn in range(2):
        main.Qube._on_llm_response_finished(app, "one", "")
    assert shown == [("one", "Busy.")]
    assert [(e.title, e.body, e.severity) for e in events][0] == ("The reply failed", "Busy.", NotificationSeverity.WARNING)
    assert events[1].title == "Reply ready", "the next turn starts afresh"
