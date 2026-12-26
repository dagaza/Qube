"""Too long for the server: counting, learning, and one more try (external inference plan, C10d; CD21, CD49, CD55)."""
from __future__ import annotations

import httpx
import pytest

from core import app_settings
from core.inference.connections import LMSTUDIO_ID, ConnectionStore, InferenceConnection
from core.inference.errors import from_response, from_stream
from core.inference.request_builder import prompt_tokens, without_oldest
from core.inference.sse import StreamError, error_of
from core.inference.token_count import TokenEstimate, next_ratio, valid_ratio
from core.llm_execution_contract import PrimaryEngineTask
from core.settings_store import get_settings_store
from tests.external_engine_bench import ExternalBench
from tests.fixtures.fake_inference_server import FakeInferenceServer, completion, error, error_event, finish, stream, text, usage

AT = InferenceConnection("x", "My server", "vllm", "http://127.0.0.1:9/v1", "m")
FINE = stream(text("Fine."), finish())
PLAIN = TokenEstimate()


# ---------------------------------------------------------------- counting


@pytest.mark.parametrize(("said", "tokens"), [
    ("", 0), ("tree", 1), ("a an tree", 3), ("gardener", 2), ("2026", 4), ("a;b", 3), ("one two", 2), ("one\ntwo", 3), ("if x:\n    y", 6),
    ("園丁" * 7, 14), ("é" * 14, 10), ("🍅", 2), ("٣", 1), ("snake_case", 4), (" ", 0),
])
def test_tokens_by_kind_of_character(said, tokens) -> None:
    assert PLAIN(said) == tokens


def test_figures_no_longer_pass_for_prose() -> None:
    assert PLAIN("1024.75;" * 100) == 800, "characters / 4 would say 200"
    assert TokenEstimate(1.5)("tree " * 100) == 150


def test_the_ratio_goes_up_at_once_and_down_slowly() -> None:
    assert next_ratio(1.0, estimated=1000, counted=1400) == 1.4
    assert next_ratio(1.4, estimated=1000, counted=1000) == 1.32
    assert next_ratio(1.0, estimated=1000, counted=500) == 1.0 and next_ratio(1.0, estimated=1000, counted=9000) == 2.0
    assert next_ratio(1.0, estimated=199, counted=900) == 1.0, "too short to tell"
    ratio = 2.0
    for _ in range(40):
        ratio = next_ratio(ratio, estimated=1000, counted=800)
    assert ratio < 1.05


@pytest.mark.parametrize(("saved", "used"), [(1.3, 1.3), (None, 1.0), ("1.5", 1.0), (0.2, 1.0), (50, 2.0), (float("nan"), 1.0), ([], 1.0)])
def test_a_ratio_from_the_settings_file(saved, used) -> None:
    assert valid_ratio(saved) == used


# ---------------------------------------------------------------- what the server says


@pytest.mark.parametrize(("said", "window", "prompt"), [
    ("This model's maximum context length is 32768 tokens. However, your prompt contains at least 32769 input tokens, which exceeds this limit",
     32768, 32769),
    ("This model's maximum context length is 8192 tokens. However, you requested 9000 tokens (8000 in the messages, 1000 in the completion).",
     8192, 8000),
    ("This model's maximum context length is 128000 tokens. However, your messages resulted in 130500 tokens.", 128000, 130500),
    ("The number of tokens to keep from the initial prompt is greater than the context length (n_keep: 7520>= n_ctx: 4096). ", 4096, 7520),
    ("request (43693 tokens) exceeds the available context size (32768 tokens), try increasing it", 32768, 43693),
    ("prompt is too long: 210000 tokens > 200000 maximum", 200000, 210000),
    ("max_tokens=32769 cannot be greater than max_model_len=32768. Please request fewer output tokens.", 32768, None),
    ("The context window is full.", None, None),
])
def test_the_numbers_in_a_refusal(said, window, prompt) -> None:
    refused = from_response(httpx.Response(400, json={"error": {"message": said}}), AT)
    assert (refused.kind, refused.window, refused.prompt_tokens) == ("ContextOverflow", window, prompt)


def test_fields_go_before_words() -> None:
    told = error_of({"message": "exceeds the available context size", "n_ctx": 4096, "n_prompt_tokens": 5000})
    assert told == StreamError("exceeds the available context size", None, None, 4096, 5000)
    failure = from_stream(told, AT)
    assert (failure.window, failure.prompt_tokens) == (4096, 5000)


# ---------------------------------------------------------------- what leaves


def _chat(exchanges: int, *, system: bool = True, size: int = 100) -> list[dict]:
    chat = [{"role": "system", "content": "Rules."}] if system else []
    for i in range(exchanges):
        chat += [{"role": "user", "content": f"q{i} " + "tree " * size}, {"role": "assistant", "content": f"a{i} " + "tree " * size}]
    return [*chat, {"role": "user", "content": "The question."}]


@pytest.mark.parametrize("system", [True, False])
@pytest.mark.parametrize("window", [None, 1100, 1600, 2400])
def test_whole_exchanges_leave_the_oldest_first(system, window) -> None:
    chat = _chat(10, system=system)
    kept = without_oldest(chat, window=window, max_tokens=4096, count=PLAIN)
    head = kept[:1] if system else []
    turns = kept[len(head):]
    assert head == chat[: len(head)] and turns == chat[len(chat) - len(turns):], "the newest stay as they were"
    assert [m["role"] for m in turns] == ["user", "assistant"] * (len(turns) // 2) + ["user"] and 1 < len(turns) < 21
    room = window - max(512, window // 4) - 64 if window else prompt_tokens(chat) // 2
    one_more = chat[: len(head)] + chat[len(chat) - len(turns) - 2:]
    assert prompt_tokens(kept) <= room < prompt_tokens(one_more), "no more than it takes"


def test_the_question_is_never_cut() -> None:
    alone = _chat(0, size=0)
    assert without_oldest(alone, window=300, max_tokens=4096, count=PLAIN) == alone
    assert without_oldest(_chat(3), window=10, max_tokens=4096, count=PLAIN) == alone


# ---------------------------------------------------------------- a turn


@pytest.fixture(scope="module")
def _bench(_qube_app, tmp_path_factory):
    with FakeInferenceServer() as server:
        yield ExternalBench(server, tmp_path_factory.mktemp("overflow"))


@pytest.fixture
def bench(_bench):
    _bench.reset()
    worker = _bench.worker
    worker.context_window, worker.max_history_messages = 32_000, 40
    worker._server_window = worker._server_model = None
    worker._cut_windows.clear()
    own = ConnectionStore().add(_bench.server.base_url, label="My server", server_type="openai", model="m")
    worker.set_active_connection(own.id)
    yield _bench
    worker.max_history_messages = 10
    worker._cut_windows.clear()
    for name in (app_settings.KEY_INFERENCE_CONNECTIONS, app_settings.KEY_INFERENCE_ACTIVE_CONNECTION_ID):
        get_settings_store().remove(name)
    _bench.connect("lmstudio", "", LMSTUDIO_ID)


def _long_chat(bench, exchanges: int = 8, piece: str = "tree ", size: int = 400) -> str:
    session = bench.new_session()
    for i in range(exchanges):
        bench.db.add_message(session, "user", f"q{i} " + piece * size)
        bench.db.add_message(session, "assistant", f"a{i} " + piece * size)
    return session


def _learned(bench) -> dict:
    return ConnectionStore().capabilities(bench.worker.connection, "m")


def _record(bench) -> dict:
    return bench.worker.routing_debug_buffer.latest().trace["inference"]


def test_the_oldest_leave_and_the_next_turn_fits_at_once(bench) -> None:
    bench.server.context_tokens = 6000
    session = _long_chat(bench)
    turn = bench.ask("What is left?", session)
    first, second = bench.server.requests
    assert turn.saved[-1] == ("assistant", "Hello there.") and turn.notices == []
    sent, again = first.body["messages"], second.body["messages"]
    assert again[0] == sent[0] and again[1:] == sent[len(sent) - len(again) + 1:] and 3 <= len(again) < len(sent)
    assert again[1]["role"] == "user" and second.body["max_tokens"] <= first.body["max_tokens"]
    assert _learned(bench)["context_tokens"] == 6000 and _learned(bench)["token_ratio"] > 1, "it counts more than Qube"
    record = _record(bench)
    assert record["retries"] == ["ContextOverflow"] and record["messages_dropped"] == len(sent) - len(again) and record["outcome"] == "ok"
    bench.ask("And now?", session)
    assert len(bench.server.requests) == 3 and _record(bench)["retries"] == [], "the window is known now"


def test_only_the_reply_was_too_long(bench) -> None:
    bench.server.context_tokens = 3000
    turn = bench.ask("Hi.")
    first, second = bench.server.requests
    assert first.body["max_tokens"] == 4096 and second.body["max_tokens"] < 3000 and second.body["messages"] == first.body["messages"]
    assert turn.notices == [] and _record(bench)["messages_dropped"] == 0


def test_nothing_can_leave(bench) -> None:
    refused = error(400, "This model's maximum context length is 400 tokens. However, your prompt contains at least 401 input tokens.")
    bench.server.reply = refused
    turn = bench.ask("What is left?")
    assert len(bench.server.requests) == 2, "once more, with a shorter reply"
    assert turn.notices[-1]["message"].startswith("This question, with what Qube added to answer it, is longer") and "My server" in turn.notices[-1]["message"]
    turn = bench.ask("What is left?")
    assert len(bench.server.requests) == 3, "nothing would change this time"
    assert turn.notices[-1]["error_kind"] == "ContextOverflow"


def test_a_second_overflow_is_shown(bench) -> None:
    bench.server.reply = error(400, "This model's maximum context length is 6000 tokens.")
    turn = bench.ask("What is left?", _long_chat(bench))
    assert len(bench.server.requests) == 2 and turn.notices[-1]["message"].startswith("This is longer than the model's context window.")
    assert turn.saved[-1][0] == "user"


def test_a_refusal_without_a_number(bench) -> None:
    bench.server.replies.extend([error(400, "The context window is full."), FINE])
    turn = bench.ask("What is left?", _long_chat(bench))
    first, second = (prompt_tokens(r.body["messages"]) for r in bench.server.requests)
    assert turn.saved[-1][1] == "Fine." and second <= first / 2 and "context_tokens" not in _learned(bench)


def test_never_a_third_try(bench) -> None:
    bench.server.reply = error(400, "The context window is full.")
    turn = bench.ask("What is left?", _long_chat(bench))
    assert len(bench.server.requests) == 2 and turn.notices[-1]["error_kind"] == "ContextOverflow", "more could have left"


def test_a_chat_full_of_figures_fits_from_the_start(bench) -> None:
    ConnectionStore().learn(bench.worker.connection, "m", context_tokens=8000)
    bench.ask("What is left?", _long_chat(bench, 8, "1024.75;", 60))
    body = bench.server.requests[0].body
    assert len(body["messages"]) > 3 and prompt_tokens(body["messages"]) + body["max_tokens"] <= 8000 and body["max_tokens"] >= 1000


def test_the_servers_count_decides_how_much_leaves(bench) -> None:
    refused = error(400, "This model's maximum context length is 7000 tokens. However, you requested 20000 tokens (16000 in the messages).")
    bench.server.replies.extend([refused, FINE])
    bench.ask("What is left?", _long_chat(bench))
    first, second = (prompt_tokens(r.body["messages"]) for r in bench.server.requests)
    assert second * 16000 / first <= 7000 - 1750, "Qube's own count alone would have left too much"


def test_an_overflow_in_the_stream(bench) -> None:
    bench.server.replies.extend([stream(error_event("the context window is full")), FINE])
    assert bench.ask("What is left?", _long_chat(bench)).saved[-1][1] == "Fine."
    bench.server.replies.extend([stream(text("Half a "), error_event("the context window is full")), FINE])
    turn = bench.ask("What is left?", _long_chat(bench))
    assert turn.saved[-1][1].strip() == "Half a" and len(bench.server.requests) == 3, "never after the first words"


def test_the_chat_keeps_all_messages(bench) -> None:
    bench.server.context_tokens = 6000
    session = _long_chat(bench)
    assert len(bench.ask("What is left?", session).saved) == 18


# ---------------------------------------------------------------- what the server counts


def test_the_servers_count_corrects_the_next_turn(bench) -> None:
    session = _long_chat(bench, 3)
    bench.ask("Hi.", session)
    plain = prompt_tokens(bench.server.requests[-1].body["messages"])
    bench.server.reply = stream(text("Fine."), finish(), usage(prompt_tokens=int(plain * 1.5), completion_tokens=2))
    bench.ask("Hi.", session)
    ratio = _learned(bench)["token_ratio"]
    assert 1.4 < ratio < 1.6
    bench.ask("Hi.", session)
    assert _record(bench)["estimated_prompt_tokens"] == prompt_tokens(bench.server.requests[-1].body["messages"], TokenEstimate(ratio))
    ConnectionStore().learn(bench.worker.connection, "m", context_tokens=5000)
    bench.ask("Hi.", session)
    assert prompt_tokens(bench.server.requests[-1].body["messages"], TokenEstimate(ratio)) < 5000
    assert bench.server.requests[-1].body["max_tokens"] <= 5000 - prompt_tokens(bench.server.requests[-1].body["messages"], TokenEstimate(ratio)) - 64


def _counts(tokens: int):
    return stream(text("Fine."), finish(), usage(prompt_tokens=tokens, completion_tokens=2))


def test_a_prompt_that_was_cut_without_a_word(bench) -> None:
    session = _long_chat(bench, 12)
    bench.server.reply = _counts(2048)
    turn = bench.ask("What is left?", session)
    note = turn.notices[-1]
    assert note["kind"] == "prompt_cut" and "2,048 tokens" in note["message"] and "My server" in note["message"]
    assert note["message_id"] == str(bench.db.get_session_history(session)[-2]["id"]) and _record(bench)["prompt_cut"] is True
    assert "context_tokens" not in _learned(bench), "a suspicion isn't saved"
    turn = bench.ask("What is left?", session)
    assert turn.notices == [] and prompt_tokens(bench.server.requests[-1].body["messages"]) < 2048, "it fits now"


def test_no_false_alarm(bench) -> None:
    session = _long_chat(bench, 12)
    bench.ask("Hi.", session)
    plain = prompt_tokens(bench.server.requests[-1].body["messages"])
    bench.server.reply = _counts(int(plain * 0.55))
    assert bench.ask("Hi.", session).notices == [], "Qube counts some texts too high"
    bench.server.reply = _counts(300)
    assert bench.ask("Hi.", _long_chat(bench, 1)).notices == [], "a short prompt"
    bench.server.pages["/v1/models"] = {"data": [{"id": "m", "max_model_len": 32768}]}
    own = ConnectionStore().add(bench.server.base_url, label="Second", server_type="vllm", model="m")
    bench.worker.set_active_connection(own.id)
    bench.server.reply = _counts(2048)
    assert bench.ask("Hi.", session).notices == [], "the server has far more room than that"


def test_the_window_the_server_reports_goes_before_a_learned_one(bench) -> None:
    ConnectionStore().learn(bench.worker.connection, "m", context_tokens=4096)
    bench.worker.refresh_server_window()
    assert bench.worker.active_context_window() == 4096
    bench.server.pages["/v1/models"] = {"data": [{"id": "m", "max_model_len": 16384}]}
    own = ConnectionStore().add(bench.server.base_url, label="Second", server_type="vllm", model="m")
    ConnectionStore().learn(own, "m", context_tokens=4096)
    bench.worker.set_active_connection(own.id)
    bench.worker.refresh_server_window()
    assert bench.worker.active_context_window() == 16384, "it may have been started anew with more"


def test_a_helper_job_counts_the_same_way(bench) -> None:
    ConnectionStore().learn(bench.worker.connection, "m", context_tokens=4000, token_ratio=1.5)
    bench.worker.refresh_server_window()
    bench.server.reply = completion("Fine.")
    bench.worker.generate(task=PrimaryEngineTask.memory_extraction, system="s", user="tree " * 1000, max_tokens=4000)
    body = bench.server.requests[-1].body
    assert body["max_tokens"] == 4000 - prompt_tokens(body["messages"], TokenEstimate(1.5)) - 64
