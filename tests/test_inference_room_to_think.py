"""Room to think in chat, on top of the answer's limit (external inference plan, C11b; CV20, CD18)."""
from __future__ import annotations

import pytest

from core import app_settings
from core.inference.connections import LMSTUDIO_ID, ConnectionStore
from core.llm_execution_contract import PrimaryEngineTask
from core.settings_store import get_settings_store
from tests.external_engine_bench import ExternalBench
from tests.fixtures.fake_inference_server import FakeInferenceServer, completion, error, finish, reasoning, stream, text

ANSWER = stream(reasoning("Hm."), text("Fine."), finish())
OUT_OF_ROOM = stream(reasoning("Hm."), finish("length"))
HIDDEN = {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 50, "completion_tokens_details": {"reasoning_tokens": 40}}}


@pytest.fixture(scope="module")
def _bench(_qube_app, tmp_path_factory):
    with FakeInferenceServer() as server:
        yield ExternalBench(server, tmp_path_factory.mktemp("room"))


@pytest.fixture
def bench(_bench, monkeypatch):
    _bench.reset()
    worker = _bench.worker
    for name, value in (("context_window", 32_000), ("output_token_limit", 4096), ("output_token_limit_enabled", True), ("max_history_messages", 40)):
        monkeypatch.setattr(worker, name, value)
    worker._always_thinks.clear()
    yield _bench
    for name in (app_settings.KEY_INFERENCE_CONNECTIONS, app_settings.KEY_INFERENCE_ACTIVE_CONNECTION_ID):
        get_settings_store().remove(name)
    _bench.connect("lmstudio", "", LMSTUDIO_ID)


def connect(bench, window: int = 32_768, **learned) -> None:
    own = ConnectionStore().add(bench.server.base_url, label="My server", server_type="openai", model="m", context_tokens=window or None)
    bench.worker.set_active_connection(own.id)
    if learned:
        ConnectionStore().learn(own, "m", **learned)


def thinks(bench) -> str | None:
    return ConnectionStore().capabilities(bench.worker.connection, "m").get("thinks")


def limit(bench) -> int:
    return bench.server.requests[-1].body["max_tokens"]


def words(n: int) -> list:
    return [text(f"word{i} ") for i in range(n)]


def notices(turn) -> list[str]:
    return [n["kind"] for n in turn.notices]


# ---------------------------------------------------------------- who gets it


@pytest.mark.parametrize(("reply", "seen"), [
    (ANSWER, "marked"), (OUT_OF_ROOM, "marked"), (stream(text("<think>Hm.</think>Fine."), finish()), "marked"),
    (stream(text("Hm.\n</think>\nFine."), finish()), "unmarked"),
    (stream(text("Fine."), finish(), HIDDEN), "marked"),
])
def test_a_model_that_was_seen_to_think_gets_more_room(bench, reply, seen) -> None:
    connect(bench)
    bench.server.reply = reply
    bench.ask()
    assert limit(bench) == 4096 and thinks(bench) == seen, "nobody knew before the first reply"
    bench.ask()
    assert limit(bench) == 8192


def test_a_model_that_does_not_think_keeps_its_limit(bench) -> None:
    connect(bench)
    for _ in range(2):
        assert bench.ask().saved_reply and limit(bench) == 4096 and thinks(bench) is None


def test_a_background_job_shows_it_too(bench) -> None:
    connect(bench)
    bench.server.reply = completion("Fine.", reasoning_content="Hm.")
    bench.worker.generate(task=PrimaryEngineTask.memory_extraction, system="s", user="u")
    assert thinks(bench) == "marked"


def test_after_a_reply_without_an_answer_the_next_one_works(bench) -> None:
    connect(bench)
    bench.server.reply = lambda handler, body: (ANSWER if body["max_tokens"] > 4096 else OUT_OF_ROOM)(handler, body)
    first = bench.ask()
    assert "spent the whole reply on thinking" in first.explained and first.saved_reply is None
    assert bench.ask(session=first.session).saved_reply == "Fine."


# ---------------------------------------------------------------- within the windows


@pytest.mark.parametrize(("window", "least", "most"), [(4096, 3400, 4096), (8192, 7500, 8192), (16384, 8192, 8192)])
def test_the_servers_window(bench, window, least, most) -> None:
    connect(bench, window, thinks="marked")
    bench.ask()
    assert least <= limit(bench) <= most


def test_the_users_context_limit(bench) -> None:
    connect(bench, thinks="marked")
    bench.worker.context_window = 6144
    bench.ask()
    assert 4096 < limit(bench) < 6144
    bench.server.reply = OUT_OF_ROOM
    assert "The context window had no room for more" in bench.ask().explained, "raising Max reply tokens wouldn't help"


def test_no_message_leaves_to_make_room_for_thinking(bench) -> None:
    sent, bench.worker.context_window = [], 128_000
    for learned in ({}, {"thinks": "marked"}):
        connect(bench, 0, **learned)
        session = bench.new_session()
        for i in range(19):
            bench.db.add_message(session, "user", f"Note {i}: " + "tree " * 2000)
            bench.db.add_message(session, "assistant", "Noted.")
        bench.server.replies.append(error(400, "This model's maximum context length is 32000 tokens."))
        assert bench.ask(session=session).saved_reply
        sent.append(len(bench.server.requests[-1].body["messages"]))
    assert sent[0] == sent[1] > 3


# ---------------------------------------------------------------- the answer keeps its own limit


def test_the_answer_ends_at_the_users_limit(bench) -> None:
    connect(bench, thinks="marked")
    bench.worker.output_token_limit = 300
    bench.server.reply = stream(*(reasoning(f"Thought {i}. ") for i in range(500)), *words(400), finish())
    turn = bench.ask()
    assert limit(bench) == 300 + 4096
    assert turn.saved_reply.split() == [f"word{i}" for i in range(300)] and "max_tokens" in notices(turn)


def test_an_answer_as_long_as_the_limit_is_whole(bench) -> None:
    connect(bench, thinks="marked")
    bench.worker.output_token_limit = 300
    bench.server.reply = stream(reasoning("Hm."), *words(299), text("end."), finish())
    turn = bench.ask()
    assert turn.saved_reply.endswith("word298 end.") and "max_tokens" not in notices(turn)


def test_thinking_that_looks_like_the_answer_is_not_cut(bench) -> None:
    """Without a reasoning parser on the server, only the closing tag tells (CV18)."""
    connect(bench, thinks="unmarked")
    bench.worker.output_token_limit = 300
    bench.server.reply = stream(*words(400), text("\n</think>\n"), *[text(f"answer{i} ") for i in range(400)], finish())
    turn = bench.ask()
    assert turn.saved_reply.split() == [f"answer{i}" for i in range(300)]


def test_a_model_first_seen_with_its_thinking_marked(bench) -> None:
    connect(bench, thinks="marked")
    bench.server.reply = stream(text("Hm.\n</think>\nFine."), finish())
    assert bench.ask().saved_reply == "Fine." and thinks(bench) == "unmarked"
    connect(bench, thinks="marked")
    bench.worker.output_token_limit = 300
    bench.server.reply = stream(*words(200), text("\n</think>\n"), *words(250), finish())
    assert len(bench.ask().saved_reply.split()) == 250, "the thinking doesn't count"
    bench.server.reply = ANSWER
    bench.ask()
    assert thinks(bench) == "unmarked", "what is known stays"
