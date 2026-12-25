"""Reasoning apart from the answer on an external server (external inference plan, C4b; §5.10, CV18, CV33, CV11)."""
from __future__ import annotations

import pytest
from PyQt6.QtCore import Qt

import workers.llm_worker as llm_worker
from core.inference.reasoning import WasReasoning, separate
from core.inference.sse import Content, Finish, Reasoning
from tests.external_engine_bench import ExternalBench
from tests.fixtures.fake_inference_server import FakeInferenceServer, Pause, error_event, finish, reasoning, stream, text

THOUGHT = "The user wants plants. Keep it short."
ANSWER = "Tomatoes like sun. Water them."
QUOTED = "Write it so:\n```\n<think>\nplan\n</think>\nanswer\n```\nThat is all."
ONLY_CLOSED = "In a file:\n```\nplan\n</think>\nanswer\n```\nThat is all."


def _sorted_out(*pieces: str, field: str = "") -> tuple[str, str]:
    """The reasoning and the answer, as a consumer ends up with them."""
    events = [*([Reasoning(field)] if field else []), *map(Content, pieces), Finish("stop")]
    thought = answer = ""
    for event in separate(events):
        if isinstance(event, Reasoning):
            thought += event.text
        elif isinstance(event, WasReasoning):
            thought, answer = event.text, ""
        elif isinstance(event, Content):
            answer += event.text
    return thought.strip(), answer


# ---------------------------------------------------------------- what is reasoning


@pytest.mark.parametrize("size", [1, 3, 7, 1000])
@pytest.mark.parametrize(
    ("reply", "thought", "answer"),
    [
        (f"<think>\n{THOUGHT}\n</think>\n\n{ANSWER}", THOUGHT, ANSWER),
        (f"\n<thinking>{THOUGHT}</thinking>\n{ANSWER}", THOUGHT, ANSWER),
        (f"<think>\n\n</think>\n\n{ANSWER}", "", ANSWER),
        (f"<think>\n{THOUGHT}\n</think>\n\nClose it with\n</think>\nthen.", THOUGHT, "Close it with\n</think>\nthen."),
        (f"<think>\n{THOUGHT}", THOUGHT, ""),
        (f"{THOUGHT}\n</think>\n\n{ANSWER}", THOUGHT, ANSWER),
        (f"{THOUGHT}</think>\n\n{ANSWER}", THOUGHT, ANSWER),
        (f"{THOUGHT}\n</think>{ANSWER}", THOUGHT, ANSWER),
        (f"{THOUGHT}</think>", THOUGHT, ""),
        (f"</think>\n\n{ANSWER}", "", ANSWER),
        (f"{THOUGHT}\n</think>\n\nClose it with\n</think>\nthen.", THOUGHT, "Close it with\n</think>\nthen."),
        (ANSWER, "", ANSWER),
        ("Models close it with `</think>`, and <think> opens it.", "", "Models close it with `</think>`, and <think> opens it."),
        ("Type <think>, a plan,\n</think>\nand the answer.", "", "Type <think>, a plan,\n</think>\nand the answer."),
        (QUOTED, "", QUOTED),
        (ONLY_CLOSED, "", ONLY_CLOSED),
        ("Is 2 < 3? Yes <", "", "Is 2 < 3? Yes <"),
    ],
)
def test_inline(reply, thought, answer, size) -> None:
    assert _sorted_out(*[reply[i : i + size] for i in range(0, len(reply), size)]) == (thought, answer)


def test_after_reasoning_in_a_field_a_closing_tag_is_text() -> None:
    assert _sorted_out("\n\n", "End with\n</think>\nplease.", field=THOUGHT) == (THOUGHT, "End with\n</think>\nplease.")


def test_every_chunk_stays_a_sign_of_life() -> None:
    assert list(separate([Content(""), Content("<th"), Content("ink>")])) == [Content("")] * 3


# ---------------------------------------------------------------- a whole turn


@pytest.fixture(scope="module")
def _bench(_qube_app, tmp_path_factory):
    with FakeInferenceServer() as server:
        yield ExternalBench(server, tmp_path_factory.mktemp("reasoning"))


@pytest.fixture
def bench(_bench):
    _bench.reset()
    return _bench


VARIANTS = {
    "a field": [reasoning("The user wants plants. "), reasoning("Keep it short."), text("\n\nTomatoes like sun."), text(" Water them.")],
    "Ollama's field": [reasoning(THOUGHT, name="reasoning"), text("Tomatoes like sun."), text(" Water them.")],
    "tags": [*map(text, ("<think>\n", THOUGHT, "\n</think>\n\n", "Tomatoes like sun.", " Water them."))],
    "split tags": [*map(text, ("<th", "ink>\n", THOUGHT, "\n</th", "ink>\n", "\nTomatoes like sun.", " Water them."))],
}


@pytest.mark.parametrize("pieces", VARIANTS.values(), ids=VARIANTS)
def test_shown_spoken_and_saved(bench, pieces) -> None:
    bench.server.reply = stream(*pieces, finish())
    turn = bench.ask()
    assert turn.shown == turn.final == turn.saved_reply == ANSWER
    assert " ".join(turn.spoken).split() == ANSWER.split()
    assert turn.reasoning.strip() == THOUGHT
    assert turn.log.index("reasoning ends") == turn.log.index("text") - 1 == turn.log.count("reasoning"), turn.log
    (end,) = turn.reasoning_ends
    assert end["tokens"] > 0 and end["cut_short"] == ""
    # The block is saved apart from the reply. Memory extraction and the next turn read the reply.
    row = bench.db.get_session_history(turn.session)[-1]
    assert row["content"] == ANSWER and row["reasoning"]["text"] == THOUGHT
    bench.server.reply = stream(text("Often."), finish())
    bench.ask("And water?", turn.session)
    assert THOUGHT not in str(bench.server.requests[-1].body)


def test_a_lone_closing_tag(bench) -> None:
    bench.server.reply = stream(*map(text, ("The user wants plants.", " Keep it short.", "\n</think>\n\n", "Tomatoes like sun.", " Water them.")), finish())
    turn = bench.ask()
    assert turn.shown == turn.final == turn.saved_reply == ANSWER and turn.reasoning == THOUGHT
    at = turn.log.index("reasoning")
    assert turn.log[at:] == ["reasoning", "reasoning ends", "speech dropped", "replaced", "text"], "speech that waits is dropped"
    assert " ".join(turn.spoken[-2:]).split() == ANSWER.split()
    assert bench.db.get_session_history(turn.session)[-1]["reasoning"]["text"] == THOUGHT


@pytest.mark.parametrize("pieces", [(reasoning(THOUGHT), Pause(0.4), text(ANSWER)), (text(THOUGHT), Pause(0.4), text("\n</think>\n"), text(ANSWER))],
                         ids=["a field", "only the closing tag"])
def test_how_long_it_thought(bench, pieces) -> None:
    bench.server.reply = stream(*pieces, finish())
    (end,) = bench.ask().reasoning_ends
    assert 0.4 <= end["seconds"] < 2


def test_a_closing_tag_and_no_reasoning(bench) -> None:
    bench.server.reply = stream(text("</think>\n\n"), text(ANSWER), finish())
    turn = bench.ask()
    assert (turn.shown.strip(), turn.saved_reply, turn.reasoning, turn.reasoning_ends) == (ANSWER, ANSWER, "", [])
    assert "replaced" not in turn.log, "there is no text in the chat to replace"


def test_nothing_of_a_thought_sticks_to_the_answer(bench, monkeypatch) -> None:
    """The voice keeps no half sentence of it and still says a sentence that was in it; the loop guard starts afresh."""
    guards: list[list[str]] = []

    class _Guard:
        trip_reason = ""

        def __init__(self) -> None:
            self.seen: list[str] = []
            guards.append(self.seen)

        def observe(self, piece: str) -> bool:
            self.seen.append(piece)
            return False

    monkeypatch.setattr(llm_worker, "create_stream_repetition_guard", lambda _risk: _Guard())
    bench.server.reply = stream(*map(text, ("Tomatoes like sun.", " I say that", "\n</think>\n\n", "Tomatoes like sun.", " Water them.")), finish())
    turn = bench.ask()
    assert "I say that" not in " ".join(turn.spoken)
    assert " ".join(turn.spoken).split() == ["Tomatoes", "like", "sun."] + ANSWER.split()
    assert guards[-1] == ["Tomatoes like sun.", " Water them."]


@pytest.mark.parametrize("answer", [QUOTED, "Models close it with `</think>`."], ids=["a code block", "in a line"])
def test_an_answer_about_the_tags_is_whole(bench, answer) -> None:
    bench.server.reply = stream(*[text(answer[i : i + 5]) for i in range(0, len(answer), 5)], finish())
    turn = bench.ask()
    assert turn.shown == turn.saved_reply == answer and turn.reasoning == ""


@pytest.mark.parametrize(
    ("reply", "options"),
    [
        (stream(reasoning(THOUGHT), finish("length")), {}),
        (stream(text("<think>\n"), text(THOUGHT), finish("length")), {}),
        (stream(reasoning(THOUGHT), Pause(5)), {"stop_after": 0.3}),
        (stream(reasoning(THOUGHT), error_event("out of memory", 500)), {}),
    ],
    ids=["the limit came first", "the limit came first, tags", "Stop", "an error"],
)
def test_reasoning_and_no_answer(bench, reply, options) -> None:
    bench.server.reply = reply
    turn = bench.ask(**options)
    assert turn.reasoning.strip() == THOUGHT and turn.saved_reply is None and turn.spoken == []
    assert len(turn.reasoning_ends) == 1, "the block closes"


def test_reasoning_gets_the_extra_time_it_has_on_the_built_in_engine(bench, monkeypatch) -> None:
    monkeypatch.setattr(bench.worker, "_MAX_STREAM_WALL_SECONDS", 0.2)
    bench.server.reply = stream(reasoning(THOUGHT), Pause(0.5), text(ANSWER), finish())
    assert bench.ask().saved_reply == ANSWER


def test_the_next_turn_starts_with_no_reasoning(bench) -> None:
    bench.server.reply = stream(reasoning(THOUGHT), text(ANSWER), finish())
    first = bench.ask()
    bench.server.reply = stream(text("Often."), finish())
    bench.ask("And water?", first.session)
    assert not bench.db.get_session_history(first.session)[-1].get("reasoning")


@pytest.mark.parametrize("pieces", [("<think>\n", THOUGHT, "\n</think>\n\n", ANSWER), (THOUGHT, "\n</think>\n\n", ANSWER)], ids=["tags", "only the closing tag"])
def test_a_deep_research_report_has_no_reasoning(bench, pieces) -> None:
    from core.llm_execution_contract import PrimaryEngineTask

    bench.server.reply = stream(*map(text, pieces), finish())
    result = bench.worker.generate_with_progress(task=PrimaryEngineTask.deep_research_synthesis, system="s", user="u")
    assert result.text == ANSWER


# ---------------------------------------------------------------- the chat view


@pytest.mark.parametrize("pieces", [*VARIANTS.values(), [text(THOUGHT), text("\n</think>\n\n"), text("Tomatoes like sun."), text(" Water them.")]],
                         ids=[*VARIANTS, "only the closing tag"])
def test_the_chat_shows_a_block_and_the_answer(bench, main_window, pieces) -> None:
    """The worker's signals, replayed into the real view."""
    view, worker = main_window.conversations_view, bench.worker
    signals = {
        worker.token_streamed: view.on_llm_token_streamed,
        worker.stream_replaced: view.on_llm_stream_replaced,
        worker.reasoning_streamed: view.on_llm_reasoning_streamed,
        worker.reasoning_finished: view.on_llm_reasoning_finished,
    }
    calls: list = []
    recorders = [(signal, lambda *args, slot=slot: calls.append((slot, args))) for signal, slot in signals.items()]
    for signal, record in recorders:
        signal.connect(record, Qt.ConnectionType.DirectConnection)
    bench.server.reply = stream(*pieces, finish())
    before = view.active_session_id
    try:
        turn = bench.ask()
        view.active_session_id = turn.session
        view.log_user_message("Tell me about tomato plants.")  # starts a new bubble, as in the app
        for slot, args in calls:
            slot(*args)
        block = view.agent_msg_container.reasoning_block()
        assert block.is_finished() and THOUGHT in block.text()
        assert view._agent_text_buffer == ANSWER, "before the finished reply replaces it"
        assert not view.think_btn.isVisible()
        view.on_llm_response_finished(turn.session, turn.final)
        assert view._agent_text_buffer == ANSWER
    finally:
        for signal, record in recorders:
            signal.disconnect(record)
        view.clear_stale_agent_pointer()
        view.active_session_id = before
