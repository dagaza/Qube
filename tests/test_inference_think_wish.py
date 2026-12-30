"""The user's wish for a turn, to think first or not, on an external server (external inference plan, C17a; CD60)."""
from __future__ import annotations

import threading

import pytest

from core import app_settings
from core.inference.connections import LMSTUDIO_ID, ConnectionStore
from core.llm_execution_contract import PrimaryEngineTask
from core.settings_store import get_settings_store
from tests.external_engine_bench import ExternalBench
from tests.fixtures.fake_inference_server import FakeInferenceServer, Pause, completion, error, finish, reasoning, stream, text, usage

EFFORT, TEMPLATE = {"reasoning_effort": "none"}, {"chat_template_kwargs": {"enable_thinking": False}}
FINE = stream(text("Fine."), finish())
THINKS = stream(reasoning("Hm. "), reasoning("Well."), text("Thought through."), finish())
ALL_THOUGHT = stream(reasoning("Hm."), finish("length"))
REFUSED = error(400, "Unknown parameter")


@pytest.fixture(scope="module")
def _bench(_qube_app, tmp_path_factory):
    with FakeInferenceServer() as server:
        yield ExternalBench(server, tmp_path_factory.mktemp("wish"))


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


def learn(bench, **facts) -> None:
    ConnectionStore().learn(bench.worker.connection, "m", **facts)


def fact(bench, name: str = "thinking_off"):
    return ConnectionStore().capabilities(bench.worker.connection, "m").get(name)


def thinker(*honours: str, fine=FINE, otherwise=THINKS):
    """Thinks, unless it gets a switch that it honours. ``otherwise``: its reply to the other one."""

    def reply(handler, body) -> None:
        sent = {name for name in (*EFFORT, *TEMPLATE) if name in body}
        (fine if sent & set(honours) else otherwise if sent else THINKS)(handler, body)

    return reply


def switches(bench, before: int = 0) -> list[dict]:
    return [{k: r.body[k] for k in (*EFFORT, *TEMPLATE) if k in r.body} for r in bench.server.requests[before:]]


def record(bench) -> dict:
    return bench.worker.routing_debug_buffer.latest().trace["inference"]


# ---------------------------------------------------------------- when nothing changes


@pytest.mark.parametrize("wish", [None, True])
def test_without_the_wish_for_none_nothing_is_sent(bench, wish) -> None:
    """A model that thinks by itself needs no switch for "on"; some servers refuse one (CV82)."""
    learn(bench, thinks="marked", thinking_off="effort")
    bench.server.reply = thinker("reasoning_effort")
    turn = bench.ask(think=wish)
    assert switches(bench) == [{}] and bench.server.requests[0].body["max_tokens"] == 8192
    assert turn.reasoning == "Hm. Well." and turn.saved_reply == "Thought through."


def test_a_model_that_was_never_seen_to_think_gets_no_switch(bench) -> None:
    bench.server.reply = FINE
    bench.ask(think=False)
    assert switches(bench) == [{}]


@pytest.mark.parametrize(("honours", "asked"), [("reasoning_effort", [EFFORT]), ("chat_template_kwargs", [EFFORT, TEMPLATE])])
def test_the_first_thought_shows_that_a_model_thinks(bench, honours, asked) -> None:
    """Think is off, and Qube doesn't know the model: it stops at the first thought and asks again without."""
    bench.server.reply = thinker(honours)
    turn = bench.ask(think=False)
    assert (turn.reasoning, turn.saved_reply) == ("", "Fine.") and switches(bench) == [{}, *asked]
    assert fact(bench, "thinks") == "marked" and fact(bench) == next(iter({"reasoning_effort": "effort", "chat_template_kwargs": "template"}[k] for k in [honours]))
    before = len(bench.server.requests)
    assert bench.ask(think=False).saved_reply == "Fine." and switches(bench, before) == asked[-1:], "it is known from now on"


def test_a_model_that_nothing_stops_thinks_with_room_for_it(bench) -> None:
    bench.server.reply = THINKS
    turn = bench.ask(think=False)
    assert (turn.reasoning, turn.saved_reply) == ("Hm. Well.", "Thought through.") and switches(bench) == [{}, EFFORT, TEMPLATE, {}]
    assert [r.body["max_tokens"] for r in bench.server.requests][-1] == 8192
    before = len(bench.server.requests)
    bench.ask(think=False)
    assert switches(bench, before) == [{}]


def test_an_empty_thought_or_one_after_the_answer_began_stops_nothing(bench) -> None:
    for pieces, reply in (((reasoning("\n"), text("Fine.")), "Fine."), ((text("Half. "), reasoning("Hm."), text("Whole.")), "Half. Whole.")):
        ConnectionStore().learn(bench.worker.connection, "m", thinks="")
        before = len(bench.server.requests)
        bench.server.reply = stream(*pieces, finish())
        assert bench.ask(think=False).saved_reply == reply and switches(bench, before) == [{}]


def test_the_wish_is_the_turn_s_own(bench) -> None:
    learn(bench, thinks="marked", thinking_off="effort")
    bench.server.reply = thinker("reasoning_effort")
    bench.ask(think=False)
    bench.ask()
    assert switches(bench) == [EFFORT, {}]


def test_the_record_tells_of_the_wish_only_when_there_was_one(bench) -> None:
    learn(bench, thinks="marked", thinking_off="template")
    bench.server.reply = thinker("chat_template_kwargs")
    bench.ask()
    assert not {"think", "thinking_off"} & record(bench).keys()
    bench.ask(think=True)
    assert (record(bench)["think"], record(bench)["thinking_off"], record(bench)["reasoned"]) == (True, None, True)
    bench.ask(think=False)
    assert (record(bench)["think"], record(bench)["thinking_off"], record(bench)["reasoned"]) == (False, "template", False)


# ---------------------------------------------------------------- finding the switch


def test_the_first_switch_works(bench) -> None:
    learn(bench, thinks="marked")
    bench.server.reply = thinker("reasoning_effort")
    turn = bench.ask(think=False)
    assert switches(bench) == [EFFORT] and fact(bench) == "effort"
    assert turn.saved_reply == turn.shown == "Fine." and turn.spoken == ["Fine."] and turn.reasoning == "" and not turn.notices
    assert bench.server.requests[0].body["max_tokens"] == 4096, "no room for thinking is needed"
    assert "think" not in bench.server.requests[0].body


@pytest.mark.parametrize("otherwise, why", [(THINKS, "StillThinks"), (ALL_THOUGHT, "StillThinks"), (REFUSED, "Refused"), (error(500, "Unsupported"), "ServerError"),
                                            (stream(text("<think>Hm.</think>Thought through."), finish()), "StillThinks")])
def test_the_second_switch(bench, otherwise, why) -> None:
    learn(bench, thinks="marked")
    bench.server.reply = thinker("chat_template_kwargs", otherwise=otherwise)
    turn = bench.ask(think=False)
    assert switches(bench) == [EFFORT, TEMPLATE] and fact(bench) == "template"
    assert (turn.shown, turn.reasoning, turn.spoken) == ("Fine.", "", ["Fine."]), "nothing of the first try"
    assert record(bench)["retries"] == [why] and record(bench)["outcome"] == "ok"
    bench.ask(think=False)
    assert switches(bench, 2) == [TEMPLATE], "the one that works goes first"


@pytest.mark.parametrize("otherwise", [THINKS, REFUSED])
def test_a_model_that_always_thinks(bench, otherwise) -> None:
    """It answers as if there had been no wish, with room for its thinking, and isn't asked with switches again."""
    learn(bench, thinks="marked")
    bench.server.reply = thinker("nothing", otherwise=otherwise)
    turn = bench.ask(think=False)
    assert switches(bench) == [EFFORT, TEMPLATE, {}] and bench.server.requests[-1].body["max_tokens"] == 8192
    assert turn.shown == "Thought through." and turn.reasoning == "Hm. Well." and not turn.explained
    bench.ask(think=False)
    assert switches(bench, 3) == [{}] and fact(bench) is None


def test_trouble_on_the_server_teaches_nothing(bench) -> None:
    learn(bench, thinks="marked")
    bench.server.reply = error(500, "model requires more system memory")
    turn = bench.ask(think=False)
    assert "more system memory" in turn.explained and not bench.worker._always_thinks and fact(bench) is None
    bench.server.reply = thinker("reasoning_effort")
    assert bench.ask(think=False).saved_reply == "Fine."


def test_a_failure_that_no_switch_explains_is_not_tried_again(bench) -> None:
    learn(bench, thinks="marked")
    bench.server.reply = error(404, "model 'm' not found")
    assert bench.ask(think=False).explained and switches(bench) == [EFFORT]


def test_what_a_helper_job_found_out_is_used(bench) -> None:
    """A switch that a background job has learned, or that none works, holds for chats as well."""
    learn(bench, thinks="marked")
    bench.server.reply = completion(None, reasoning="Hm.", finish_reason="length")
    bench.worker.generate(task=PrimaryEngineTask.deep_research_decompose, system="s", user="u", max_tokens=180)
    before = len(bench.server.requests)
    bench.server.reply = THINKS
    bench.ask(think=False)
    assert switches(bench, before) == [{}]


# ---------------------------------------------------------------- thinking that looks like the answer


def test_unmarked_thinking_is_not_shown_while_a_switch_is_tried(bench) -> None:
    learn(bench, thinks="unmarked")
    lone_tag = stream(text("The user wants plants.\n"), text("</think>\n\n"), text("Thought through."), finish())
    bench.server.reply = thinker("chat_template_kwargs", otherwise=lone_tag)
    turn = bench.ask(think=False)
    assert switches(bench) == [EFFORT, TEMPLATE] and turn.shown == "Fine." and turn.spoken == ["Fine."]


def test_a_known_switch_streams_as_usual(bench) -> None:
    """Only the first try has to wait for its end."""
    learn(bench, thinks="unmarked", thinking_off="effort")
    seen = []
    bench.server.reply = stream(text("One."), Pause(0.5), text(" Two."), finish())
    bench.worker.token_streamed.connect(lambda _s, piece: seen.append((piece, bench.server.reply is not None)))
    turn = bench.ask(think=False)
    assert turn.shown == "One. Two." and record(bench)["ttft_ms"] < 450


# ---------------------------------------------------------------- a switch that worked before


@pytest.mark.parametrize("empty", ["<think>\n\n</think>\n\nFine.", "<think></think>Fine."])
@pytest.mark.parametrize("known", [None, "effort"])
def test_an_empty_block_is_no_thinking(bench, known, empty) -> None:
    learn(bench, thinks="marked", thinking_off=known)
    bench.server.reply = thinker("reasoning_effort", fine=stream(text(empty), finish()))
    turn = bench.ask(think=False)
    assert turn.shown.strip() == "Fine." and fact(bench) == "effort" and not turn.reasoning.strip() and not bench.worker._always_thinks


def test_a_blank_field_is_no_thinking(bench) -> None:
    learn(bench, thinks="marked", thinking_off="effort")
    bench.server.reply = stream(reasoning("\n"), text("Fine."), finish())
    turn = bench.ask(think=False)
    assert turn.shown == "Fine." and turn.reasoning == "" and not record(bench)["reasoned"] and not bench.worker._always_thinks


def test_an_answer_in_the_field_for_reasoning(bench) -> None:
    """Some servers put it there when the model didn't think (CV53): nobody asked for thinking, so it is the answer."""
    learn(bench, thinks="marked", thinking_off="effort")
    bench.server.reply = stream(reasoning("Tomatoes "), reasoning("like sun."), finish())
    turn = bench.ask(think=False)
    assert turn.saved_reply == turn.shown == "Tomatoes like sun." and turn.spoken == ["Tomatoes like sun."] and not turn.explained
    assert switches(bench) == [EFFORT] and fact(bench) == "effort" and not bench.worker._always_thinks
    assert bench.worker._turn_reasoning_payload() is None and not record(bench)["reasoned"] and not record(bench)["empty_answer"]


@pytest.mark.parametrize("wish", [None, True])
def test_with_thinking_on_that_field_is_not_the_answer(bench, wish) -> None:
    learn(bench, thinks="marked", thinking_off="effort")
    bench.server.reply = lambda h, body: (FINE if "reasoning_effort" in body else stream(reasoning("Tomatoes like sun."), finish()))(h, body)
    assert bench.ask(think=wish).shown == "Fine.", "asked for once more (CD57)"


@pytest.mark.parametrize("otherwise", [ALL_THOUGHT, stream(text("<think>Hm.</think>"), finish())])
def test_thinking_alone_is_not_the_answer(bench, otherwise) -> None:
    """Cut short, or between tags."""
    learn(bench, thinks="marked", thinking_off="effort")
    bench.server.reply = thinker("chat_template_kwargs", otherwise=otherwise)
    turn = bench.ask(think=False)
    assert switches(bench) == [EFFORT, TEMPLATE], "each switch alone"
    assert turn.saved_reply == "Fine." and fact(bench) == "template" and not turn.notices, "the user wanted no thinking"
    assert bench.worker._turn_reasoning_payload() is None


def test_an_answer_comes_even_when_the_known_switch_leaves_no_room(bench) -> None:
    learn(bench, thinks="marked", thinking_off="effort")
    bench.server.reply = thinker("nothing", otherwise=ALL_THOUGHT)
    turn = bench.ask(think=False)
    assert switches(bench) == [EFFORT, TEMPLATE, {}] and turn.saved_reply == "Thought through." and not turn.explained
    assert bench.worker._turn_reasoning_payload()["text"] == "Hm. Well.", "not that of the first try"


def test_a_known_switch_that_stopped_working(bench) -> None:
    """The reply is shown as it comes. From the next one on, the model has room for its thinking."""
    learn(bench, thinks="marked", thinking_off="effort")
    bench.server.reply = THINKS
    turn = bench.ask(think=False)
    assert (turn.reasoning, turn.shown) == ("Hm. Well.", "Thought through.") and switches(bench) == [EFFORT]
    bench.ask(think=False)
    assert switches(bench, 1) == [{}] and bench.server.requests[-1].body["max_tokens"] == 8192


def test_a_known_switch_that_is_refused(bench) -> None:
    learn(bench, thinks="marked", thinking_off="effort")
    bench.server.reply = thinker("chat_template_kwargs", otherwise=REFUSED)
    assert bench.ask(think=False).shown == "Fine." and switches(bench) == [EFFORT, TEMPLATE] and fact(bench) == "template"


def test_thinking_that_the_server_only_counts(bench) -> None:
    """The user sees the answer. The switch isn't taken for one that works."""
    learn(bench, thinks="marked")
    counts = usage(12, 300)
    counts["usage"]["completion_tokens_details"] = {"reasoning_tokens": 290}
    bench.server.reply = stream(text("Fine."), finish(), counts)
    assert bench.ask(think=False).shown == "Fine." and fact(bench) is None and bench.worker._always_thinks


# ---------------------------------------------------------------- with everything else


def test_a_chat_that_is_too_long(bench) -> None:
    """The oldest messages leave (CD49), and the switch stays."""
    session = bench.new_session()
    for n in range(4):
        bench.db.add_message(session, "user", f"Question {n}")
        bench.db.add_message(session, "assistant", f"Answer {n}")
    learn(bench, thinks="marked", thinking_off="effort")
    bench.server.replies.append(error(400, "This model's maximum context length is 600 tokens. However, you requested 700 tokens (650 in the messages, "
                                           "50 in the completion).", code="context_length_exceeded"))
    bench.server.reply = thinker("reasoning_effort")
    turn = bench.ask(session=session, think=False)
    assert turn.shown == "Fine." and switches(bench) == [EFFORT, EFFORT]


def test_stop_while_a_switch_is_tried(bench) -> None:
    learn(bench, thinks="marked")
    bench.server.reply = stream(Pause(5), text("never"))
    turn = bench.ask(think=False, stop_after=0.2)
    assert turn.seconds < 2 and switches(bench) == [EFFORT] and fact(bench) is None and not bench.worker._always_thinks


def test_stop_while_the_known_switch_fails(bench) -> None:
    learn(bench, thinks="marked", thinking_off="effort")
    bench.server.reply = stream(reasoning("Hm."), Pause(5), text("never"))
    assert bench.ask(think=False, stop_after=0.3).seconds < 2
    assert switches(bench) == [EFFORT], "nothing is asked after Stop"
    assert not bench.worker._always_thinks, "the other switch wasn't tried"


def test_the_time_counts_from_the_first_try(bench) -> None:
    learn(bench, thinks="marked")
    bench.server.reply = thinker("chat_template_kwargs", otherwise=stream(Pause(0.4), reasoning("Hm."), finish()))
    bench.ask(think=False)
    assert record(bench)["ttft_ms"] >= 400


def test_a_long_answer_ends_at_the_user_s_limit(bench) -> None:
    learn(bench, thinks="marked", thinking_off="effort")
    bench.server.reply = stream(text("Half. A"), finish("length"))
    turn = bench.ask(think=False)
    assert [n["kind"] for n in turn.notices] == ["max_tokens"] and turn.saved_reply == "Half. A"


# ---------------------------------------------------------------- Deep Research's report (C17b)


REPORT = {"task": PrimaryEngineTask.deep_research_synthesis, "system": "s", "user": "u", "max_tokens": 1000}
ROOM = 4096  # for thinking


def report(bench, think: bool, **options):
    return bench.worker.generate_with_progress(**REPORT, think=think, **options)


def limits(bench) -> list[int]:
    return [r.body["max_tokens"] for r in bench.server.requests]


def test_a_report_with_thinking_brings_it_along(bench) -> None:
    learn(bench, thinks="marked", thinking_off="effort")
    bench.server.reply = stream(reasoning("Hm. "), Pause(0.3), reasoning("Well."), text("Findings [1]."), finish())
    result = report(bench, True)
    assert switches(bench) == [{}] and limits(bench) == [1000 + ROOM], "the limit is for the report itself"
    assert result.text == "Findings [1]." and result.reasoning_skipped == ""
    seconds = result.reasoning.pop("seconds")
    assert result.reasoning == {"text": "Hm. Well.", "tokens": 2, "cut_short": ""} and 0.25 < seconds < 3


@pytest.mark.parametrize("pieces", [("<think>\nHm.\n</think>\n\n", "Findings [1]."), ("Hm.\n", "</think>\n\n", "Findings [1].")])
def test_thinking_in_the_text_comes_along_too(bench, pieces) -> None:
    bench.server.reply = stream(*map(text, pieces), finish())
    result = report(bench, True)
    assert result.text == "Findings [1]." and result.reasoning["text"] == "Hm."


def test_a_report_without_thinking(bench) -> None:
    learn(bench, thinks="marked", thinking_off="effort")
    bench.server.reply = thinker("reasoning_effort")
    result = report(bench, False)
    assert switches(bench) == [EFFORT] and limits(bench) == [1000] and result.text == "Fine."
    assert result.reasoning is None and result.reasoning_skipped == ""


@pytest.mark.parametrize("otherwise", [ALL_THOUGHT, REFUSED])
def test_a_report_finds_the_switch(bench, otherwise) -> None:
    learn(bench, thinks="marked")
    bench.server.reply = thinker("chat_template_kwargs", otherwise=otherwise)
    assert report(bench, False).text == "Fine." and switches(bench) == [EFFORT, TEMPLATE] and fact(bench) == "template"


def test_a_report_that_was_thought_about_all_the_same_is_kept(bench) -> None:
    """It took minutes. The next one gets room for thinking at once."""
    learn(bench, thinks="marked", thinking_off="effort")
    bench.server.reply = THINKS
    result = report(bench, False)
    assert result.text == "Thought through." and result.reasoning is None and switches(bench) == [EFFORT]
    assert fact(bench) is None and bench.worker._always_thinks
    report(bench, False)
    assert switches(bench, 1) == [{}] and limits(bench)[-1] == 1000 + ROOM


def test_a_report_of_a_model_that_always_thinks(bench) -> None:
    learn(bench, thinks="marked")
    bench.server.reply = thinker("nothing", otherwise=ALL_THOUGHT)
    assert report(bench, False).text == "Thought through."
    assert switches(bench) == [EFFORT, TEMPLATE, {}] and bench.worker._always_thinks


def test_a_report_on_a_server_in_trouble(bench) -> None:
    learn(bench, thinks="marked", thinking_off="effort")
    bench.server.reply = error(500, "model requires more system memory")
    assert report(bench, False).status == "failed" and fact(bench) == "effort" and not bench.worker._always_thinks


@pytest.mark.parametrize("end, cut", [("length", "tokens"), ("stop", "ended")])
def test_only_thinking_then_the_report_without(bench, end, cut) -> None:
    """What the model thought stays, as in a chat (CD57)."""
    learn(bench, thinks="marked", thinking_off="effort")
    bench.server.reply = lambda h, body: (FINE if "reasoning_effort" in body else stream(reasoning("Hm."), finish(end)))(h, body)
    result = report(bench, True)
    assert result.text == "Fine." and switches(bench) == [{}, EFFORT]
    assert (result.reasoning["text"], result.reasoning["cut_short"]) == ("Hm.", cut)


def test_a_report_that_is_thought_about_in_circles(bench) -> None:
    """Qube doesn't wait until the model has used up its room (CV123)."""
    learn(bench, thinks="marked", thinking_off="effort")
    circles = [reasoning("Wait, I'll begin with the findings of the first source.\n")] * 60
    bench.server.reply = lambda h, body: (FINE if "reasoning_effort" in body else stream(*circles, finish("length")))(h, body)
    result = report(bench, True)
    assert result.text == "Fine." and switches(bench) == [{}, EFFORT]
    assert result.reasoning["cut_short"] == "loop" and result.reasoning["text"].count("first source") < 40
    report(bench, True)
    assert fact(bench, "circles") is True and "presence_penalty" not in bench.server.requests[-1].body, "a service that may not know it"


def test_the_next_report_is_asked_not_to_repeat_itself(bench) -> None:
    learn(bench, thinks="marked", thinking_off="effort", circles=True)
    own = ConnectionStore().add(bench.server.base_url, label="V", server_type="vllm", model="m")
    ConnectionStore().learn(own, "m", thinks="marked", thinking_off="effort", circles=True)
    bench.worker.set_active_connection(own.id)
    bench.server.reply = lambda h, body: (FINE if "reasoning_effort" in body else ALL_THOUGHT)(h, body)
    assert report(bench, True).text == "Fine."
    assert [r.body.get("presence_penalty") for r in bench.server.requests] == [1.5, None]


def test_an_answer_in_the_field_for_reasoning_is_the_report(bench) -> None:
    learn(bench, thinks="marked", thinking_off="effort")
    bench.server.reply = stream(reasoning("Findings [1]."), finish())
    assert report(bench, False).text == "Findings [1]." and switches(bench) == [EFFORT] and fact(bench) == "effort"


@pytest.mark.parametrize("think", [True, False])
def test_a_report_of_a_model_that_does_not_think(bench, think) -> None:
    bench.server.reply = FINE
    result = report(bench, think)
    assert switches(bench) == [{}] and limits(bench) == [1000] and result.reasoning is None
    assert result.reasoning_skipped == ("model" if think else "")


def test_nothing_is_tried_twice(bench) -> None:
    learn(bench, thinks="marked", thinking_off="effort")
    bench.server.reply = ALL_THOUGHT
    assert report(bench, False).text == ""
    assert switches(bench) == [EFFORT, TEMPLATE, {}, {}] and limits(bench)[2:] == [1000 + ROOM, 2000 + ROOM]


def test_both_switches_refused_by_a_model_that_did_not_think_this_time(bench) -> None:
    learn(bench, thinks="marked")
    bench.server.reply = lambda h, body: (REFUSED if {*EFFORT, *TEMPLATE} & body.keys() else FINE)(h, body)
    assert report(bench, False).text == "Fine." and not bench.worker._always_thinks


def test_thinking_that_nobody_wanted_is_not_brought_along(bench) -> None:
    learn(bench, thinks="marked", thinking_off="stays")
    bench.worker._always_thinks.add((bench.worker.connection.id, bench.worker.connection.base_url, "m"))
    bench.server.reply = THINKS
    result = report(bench, False)
    assert result.text == "Thought through." and result.reasoning is None


def test_the_report_is_not_shown_as_thinking_too(bench) -> None:
    learn(bench, thinks="marked", thinking_off="effort")
    bench.server.reply = lambda h, body: stream(reasoning("Findings [1]." if "reasoning_effort" in body else "Hm."), finish())(h, body)
    result = report(bench, True)
    assert result.text == "Findings [1]." and result.reasoning["text"] == "Hm."


def test_stop_while_a_switch_is_tried_for_a_report(bench) -> None:
    learn(bench, thinks="marked")
    bench.server.reply = stream(reasoning("Hm."), Pause(20), finish("length"))
    stop = threading.Event()
    result = report(bench, False, should_stop=stop.is_set, on_progress=lambda p: p.phase == "thinking" and stop.set())
    for thread in threading.enumerate():
        if thread.name == "helper-http-stream":  # it goes on for a moment after the job was given up
            thread.join(10)
    assert result.status == "stopped" and switches(bench) == [EFFORT] and not bench.worker._always_thinks


def test_other_background_jobs_do_not_follow_the_button(bench) -> None:
    learn(bench, thinks="marked", thinking_off="effort")
    app_settings.set_native_reasoning_display_enabled(False)
    try:
        bench.server.reply = lambda h, _body: completion("[]", reasoning="Hm.")(h, _body)
        bench.worker.generate(task=PrimaryEngineTask.memory_extraction, system="s", user="u", max_tokens=1000)
    finally:
        get_settings_store().remove(app_settings.KEY_NATIVE_REASONING_DISPLAY)
    assert switches(bench) == [{}] and limits(bench) == [1000]


# ---------------------------------------------------------------- models that think only when asked (C17c)


ON = {"chat_template_kwargs": {"enable_thinking": True, "thinking": True}}


def shy(name: str = "enable_thinking", fine=FINE, thinks=THINKS):
    """Thinks only when asked to, by the name its template knows."""
    return lambda h, body: (thinks if body.get("chat_template_kwargs", {}).get(name) is True else fine)(h, body)


@pytest.mark.parametrize("name", ["enable_thinking", "thinking"])
def test_it_is_asked_to_think(bench, name) -> None:
    """Gemma 4 knows the first name, Granite 3.2 and DeepSeek-V3.1 the second (CV87)."""
    learn(bench, thinks_when_asked=True)
    bench.server.reply = shy(name)
    turn = bench.ask(think=True)
    assert switches(bench) == [ON] and limits(bench) == [4096 + ROOM]
    assert (turn.reasoning, turn.saved_reply) == ("Hm. Well.", "Thought through.") and record(bench)["think"] is True
    bench.ask(think=True)
    assert switches(bench, 1) == [ON] and limits(bench)[-1] == 4096 + ROOM


@pytest.mark.parametrize("thinks", [None, "marked"])
@pytest.mark.parametrize("wish", [False, None])
def test_otherwise_nothing_is_sent_to_it(bench, wish, thinks) -> None:
    learn(bench, thinks_when_asked=True, thinks=thinks)
    bench.server.reply = shy()
    assert bench.ask(think=wish).saved_reply == "Fine." and switches(bench) == [{}] and limits(bench) == [4096]
    assert fact(bench, "thinks_when_asked") is True


def test_a_server_that_does_not_take_the_question_any_more(bench) -> None:
    learn(bench, thinks_when_asked=True)
    bench.server.reply = lambda h, body: (REFUSED if "chat_template_kwargs" in body else FINE)(h, body)
    turn = bench.ask(think=True)
    assert switches(bench) == [ON, {}] and turn.shown == "Fine." and not turn.explained
    assert fact(bench, "thinks_when_asked") is None and record(bench)["retries"] == ["Refused"]


def test_trouble_does_not_make_qube_forget_it(bench) -> None:
    learn(bench, thinks_when_asked=True)
    bench.server.reply = error(500, "model requires more system memory")
    assert "more system memory" in bench.ask(think=True).explained and fact(bench, "thinks_when_asked") is True
    assert report(bench, True).status == "failed" and fact(bench, "thinks_when_asked") is True


def test_a_question_it_did_not_think_about(bench) -> None:
    """Such a model may answer an easy one at once. It is asked again the next time."""
    learn(bench, thinks_when_asked=True)
    bench.server.reply = FINE
    assert bench.ask(think=True).saved_reply == "Fine." and fact(bench, "thinks_when_asked") is True


def test_a_server_that_was_started_with_thinking_on(bench) -> None:
    """The model thinks by itself now, so "off" needs a switch from the next reply on."""
    learn(bench, thinks_when_asked=True)
    bench.server.reply = thinker("reasoning_effort")
    assert bench.ask(think=False).reasoning and fact(bench, "thinks_when_asked") is None and fact(bench, "thinks") == "marked"
    assert bench.ask(think=False).saved_reply == "Fine." and switches(bench) == [{}, EFFORT]


@pytest.mark.parametrize("end", ["length", "stop"])
def test_only_thinking_then_it_is_not_asked_again(bench, end) -> None:
    learn(bench, thinks_when_asked=True)
    bench.server.reply = shy(thinks=stream(reasoning("Hm."), finish(end)))
    turn = bench.ask(think=True)
    assert switches(bench) == [ON, {}] and turn.saved_reply == "Fine." and fact(bench) is None and not bench.worker._always_thinks
    assert [n["kind"] for n in turn.notices] == ["answered_without_thinking"]


@pytest.mark.parametrize("think", [True, False])
def test_a_report_of_such_a_model(bench, think) -> None:
    learn(bench, thinks_when_asked=True)
    bench.server.reply = shy()
    result = report(bench, think)
    assert switches(bench) == [ON if think else {}] and limits(bench) == [1000 + ROOM if think else 1000]
    assert result.text == ("Thought through." if think else "Fine.") and bool(result.reasoning) is think


def test_a_report_that_was_only_thinking_is_not_asked_to_think_again(bench) -> None:
    learn(bench, thinks_when_asked=True)
    bench.server.reply = shy(thinks=ALL_THOUGHT)
    result = report(bench, True)
    assert switches(bench) == [ON, EFFORT] and result.text == "Fine." and result.reasoning["text"] == "Hm."


def test_a_report_when_the_question_is_refused(bench) -> None:
    learn(bench, thinks_when_asked=True)
    bench.server.reply = lambda h, body: (REFUSED if "chat_template_kwargs" in body else FINE)(h, body)
    result = report(bench, True)
    assert result.text == "Fine." and switches(bench) == [ON, {}] and fact(bench, "thinks_when_asked") is None


def test_background_jobs_never_ask_it_to_think(bench) -> None:
    learn(bench, thinks_when_asked=True)
    bench.server.reply = lambda h, body: completion("[]")(h, body)
    bench.worker.generate(task=PrimaryEngineTask.memory_extraction, system="s", user="u", max_tokens=1000)
    assert switches(bench) == [{}]
