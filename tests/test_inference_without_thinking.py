"""A chat reply that is nothing but thinking is asked for again without it (external inference plan, C11c; CD57)."""
from __future__ import annotations

import pytest

from core import app_settings
from core.inference.connections import LMSTUDIO_ID, ConnectionStore
from core.settings_store import get_settings_store
from tests.external_engine_bench import ExternalBench
from tests.fixtures.fake_inference_server import FakeInferenceServer, Pause, error, finish, reasoning, stream, text

EFFORT, TEMPLATE = {"reasoning_effort": "none"}, {"chat_template_kwargs": {"enable_thinking": False}}
IN_CIRCLES = stream(*[reasoning("Wait, I'll go with the fact about the Fresnel lens.\n")] * 60, finish("length"))
FINE = stream(text("Fine."), finish())
ALL_THOUGHT = stream(reasoning("Hm."), finish("length"))


@pytest.fixture(scope="module")
def _bench(_qube_app, tmp_path_factory):
    with FakeInferenceServer() as server:
        yield ExternalBench(server, tmp_path_factory.mktemp("without"))


@pytest.fixture
def bench(_bench, monkeypatch):
    _bench.reset()
    worker = _bench.worker
    monkeypatch.setattr(worker, "context_window", 32_000)
    worker._always_thinks.clear()
    own = ConnectionStore().add(_bench.server.base_url, label="My server", server_type="openai", model="m")
    worker.set_active_connection(own.id)
    yield _bench
    worker._always_thinks.clear()
    for name in (app_settings.KEY_INFERENCE_CONNECTIONS, app_settings.KEY_INFERENCE_ACTIVE_CONNECTION_ID):
        get_settings_store().remove(name)
    _bench.connect("lmstudio", "", LMSTUDIO_ID)


def thinker(*honours: str, first=ALL_THOUGHT, otherwise=ALL_THOUGHT):
    """Thinks without end, unless it gets a switch that it honours. ``otherwise``: its reply to the other switch."""

    def reply(handler, body) -> None:
        switched = [name for name in (*EFFORT, *TEMPLATE) if name in body]
        (FINE if set(switched) & set(honours) else otherwise if switched else first)(handler, body)

    return reply


def switches(bench, before: int = 0) -> list[dict]:
    return [{k: r.body[k] for k in (*EFFORT, *TEMPLATE) if k in r.body} for r in bench.server.requests[before:]]


def known(bench) -> str | None:
    return ConnectionStore().capabilities(bench.worker.connection, "m").get("thinking_off")


def told(turn) -> list[str]:
    return [n["message"] for n in turn.notices if n["kind"] == "answered_without_thinking"]


# ---------------------------------------------------------------- the answer


def test_the_user_gets_an_answer_and_is_told(bench) -> None:
    bench.server.reply = thinker("reasoning_effort")
    turn = bench.ask()
    assert switches(bench) == [{}, EFFORT] and known(bench) == "effort"
    assert turn.saved_reply == turn.shown == "Fine." and turn.spoken == ["Fine."] and not turn.explained
    (note,) = told(turn)
    assert "Check this reply carefully" in note
    assert turn.notices[-1]["message_id"] == str(bench.db.get_session_history(turn.session)[0]["id"])


def test_the_request_is_the_same_but_for_the_switch(bench) -> None:
    bench.server.reply = thinker("reasoning_effort")
    bench.ask()
    bench.ask()
    first, second = (r.body for r in bench.server.requests[-2:])
    assert first["max_tokens"] == 8192 and second["max_tokens"] == 4096, "no room for thinking is needed"
    assert {**first, "max_tokens": 0} == {k: v for k, v in {**second, "max_tokens": 0}.items() if k != "reasoning_effort"}


def test_the_thinking_stays_above_the_answer_as_cut_short(bench) -> None:
    bench.server.reply = thinker("reasoning_effort")
    turn = bench.ask()
    assert turn.reasoning == "Hm." and [end["cut_short"] for end in turn.reasoning_ends] == ["", "tokens"]
    saved = bench.worker._turn_reasoning_payload()
    assert (saved["text"], saved["cut_short"]) == ("Hm.", "tokens")


def test_thinking_that_ended_by_itself(bench) -> None:
    bench.server.reply = thinker("reasoning_effort", first=stream(reasoning("Hm."), finish()))
    turn = bench.ask()
    assert turn.saved_reply == "Fine." and turn.reasoning_ends[-1]["cut_short"] == "ended"


@pytest.mark.parametrize("think", [True, None])
def test_thinking_in_circles(bench, think) -> None:
    bench.server.reply = thinker("reasoning_effort", first=IN_CIRCLES)
    turn = bench.ask(think=think)
    assert switches(bench) == [{}, EFFORT] and turn.saved_reply == turn.shown == "Fine." and not turn.explained
    assert [end["cut_short"] for end in turn.reasoning_ends] == ["loop", "loop"]
    assert turn.reasoning.count("Fresnel") < 40, "not all 60"
    (note,) = told(turn)
    assert "in circles" in note and "Check this reply carefully" in note
    assert ("Think is best left off" in note) == (think is True), "only who switched it on can switch it off"


def test_thinking_in_circles_that_no_switch_stops(bench) -> None:
    bench.server.reply = IN_CIRCLES
    turn = bench.ask()
    assert len(switches(bench)) == 3 and not turn.saved_reply and not told(turn)
    assert "in circles" in turn.explained and [end["cut_short"] for end in turn.reasoning_ends] == ["loop"]


def test_the_record_shows_the_first_try(bench) -> None:
    bench.server.reply = thinker("reasoning_effort", first=stream(reasoning("Hm."), Pause(0.4), finish("length")))
    bench.ask()
    record = bench.worker.routing_debug_buffer.latest().trace["inference"]
    assert (record["outcome"], record["retries"], record["reasoned"]) == ("ok", ["EmptyAnswer"], True)
    # The server waits 400 ms, and a busy computer may read the first words a little late.
    assert record["reasoning_ttft_ms"] + 350 <= record["ttft_ms"], "both from the beginning of the turn"


# ---------------------------------------------------------------- which switch


@pytest.mark.parametrize("otherwise", [ALL_THOUGHT, error(400, "Unknown parameter"), error(500, "Unsupported"),
                                       stream(text("<think>Hm.</think>"), finish("length"))])
def test_the_second_switch(bench, otherwise) -> None:
    bench.server.reply = thinker("chat_template_kwargs", otherwise=otherwise)
    turn = bench.ask()
    assert turn.saved_reply == "Fine." and switches(bench) == [{}, EFFORT, TEMPLATE] and known(bench) == "template"
    assert turn.reasoning == "Hm.", "nothing of the thoughts in between"
    before = len(bench.server.requests)
    bench.ask()
    assert switches(bench, before) == [{}, TEMPLATE], "the one that works goes first"


def test_an_empty_block_is_no_thinking(bench) -> None:
    bench.server.reply = thinker("nothing", otherwise=stream(text("<think>\n\n</think>\n\nFine."), finish()))
    assert bench.ask().saved_reply == "Fine." and switches(bench) == [{}, EFFORT]


def test_a_model_that_goes_on_thinking_is_left_at_once(bench) -> None:
    bench.server.reply = thinker("nothing", otherwise=stream(reasoning("Hm."), Pause(15), finish("length")))
    turn = bench.ask()
    assert turn.seconds < 5 and "spent the whole reply on thinking" in turn.explained and not told(turn)
    assert turn.saved_reply is None and turn.reasoning == "Hm." and switches(bench) == [{}, EFFORT, TEMPLATE]
    before = len(bench.server.requests)
    bench.ask()
    assert switches(bench, before) == [{}], "not tried again until Qube is restarted"


UNMARKED = stream(text("Hm, plants."), text("</think>"), finish())  # as from a server without a reasoning parser (CV18)


def test_thinking_that_looked_like_an_answer_is_replaced(bench) -> None:
    bench.server.reply = thinker("reasoning_effort", first=UNMARKED)
    turn = bench.ask()
    assert turn.shown == turn.saved_reply == "Fine." and turn.reasoning.strip() == "Hm, plants." and len(told(turn)) == 1


def test_it_is_not_shown_again_when_the_switch_does_nothing(bench) -> None:
    bench.server.reply = thinker("nothing", first=UNMARKED, otherwise=UNMARKED)
    turn = bench.ask()
    assert switches(bench) == [{}, EFFORT, TEMPLATE] and turn.log.count("text") == 2 and turn.reasoning.strip() == "Hm, plants."
    assert "stopped after thinking" in turn.explained and turn.saved_reply is None and not told(turn)


# ---------------------------------------------------------------- when not


@pytest.mark.parametrize("reply", [
    stream(reasoning("Hm."), text("Fine."), finish()), stream(text(""), finish()), stream(reasoning("Hm."), finish("content_filter")),
    stream(reasoning("Hm."), end="dropped"),
])
def test_only_after_nothing_but_thinking(bench, reply) -> None:
    bench.server.reply = reply
    bench.ask()
    assert not any(switches(bench))


def test_a_server_that_fails_meanwhile_teaches_nothing(bench) -> None:
    bench.server.reply = thinker("nothing", otherwise=error(401, "No."))
    turn = bench.ask()
    assert "spent the whole reply on thinking" in turn.explained and switches(bench) == [{}, EFFORT] and known(bench) is None
    assert not bench.worker._always_thinks


def test_stop_while_it_is_asked_again(bench) -> None:
    bench.server.replies.extend([ALL_THOUGHT, stream(Pause(15), text("Fine."), finish())])
    turn = bench.ask(stop_after=1.0)
    assert turn.seconds < 3 and len(bench.server.requests) == 2 and not turn.explained and not told(turn)
    assert not bench.worker._always_thinks
