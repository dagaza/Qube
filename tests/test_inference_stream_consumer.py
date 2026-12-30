"""What a turn makes of a streamed reply (external inference plan, C7c; §5.7, CD22). All but the last tests need no worker, no server and no Qt."""
from __future__ import annotations

from collections.abc import Callable, Iterable

import pytest

import core.inference.stream_consumer as stream_consumer
import workers.llm_worker as llm_worker
from core.inference.connections import InferenceConnection
from core.inference.errors import Failure, RequestFailed
from core.inference.sse import AnsweredBy, Content, Finish, Reasoning, StreamError, Usage, lines, parse
from core.inference.stream_consumer import StreamCallbacks, TurnResult, TurnStreamConsumer
from core.inference.stream_reader import Opened
from core.reasoning_channel import REASONING_STREAM_EXTRA_S
from tests.external_engine_bench import ExternalBench, worker_log
from tests.fixtures.fake_inference_server import FakeInferenceServer, finish, stream, text
from tools.capture_inference_stream import FOLDER, read_capture

SERVER = InferenceConnection("x", "The server", "llamacpp", "http://127.0.0.1:9/v1", "m")
THOUGHT, ANSWER = "The user wants plants. Keep it short.", "Tomatoes like sun. Water them."


class _Guard:
    """Trips at its ``at``-th piece."""

    trip_reason = "again and again"

    def __init__(self, at: int = 0) -> None:
        self.at, self.seen = at, []

    def observe(self, piece: str) -> bool:
        self.seen.append(piece)
        return len(self.seen) == self.at


class _Run:
    """One reply, and what the chat and the voice were told, in order."""

    def __init__(self, events: Iterable, *, repetition: int = 0, degeneration: int = 0, limit: float = 900) -> None:
        self.log: list[tuple] = []
        self.guards: list[tuple[_Guard, _Guard]] = []

        def note(name: str) -> Callable[..., None]:
            return lambda *args: self.log.append((name, *args))

        def guards() -> tuple[_Guard, _Guard]:
            self.guards.append((_Guard(repetition), _Guard(degeneration)))
            return self.guards[-1]

        self.consumer = TurnStreamConsumer(
            StreamCallbacks(**{name: note(name) for name in StreamCallbacks.__dataclass_fields__}), guards=guards, time_limit_s=limit
        )
        self.result: TurnResult = self.consumer.run(events, SERVER)

    @property
    def names(self) -> list[str]:
        return [name for name, *_args in self.log]

    def said(self, name: str) -> list:
        return [args[0] for n, *args in self.log if n == name]

    @property
    def shown(self) -> str:
        """What the chat ends up with."""
        shown = ""
        for name, *args in self.log:
            shown = args[0] if name == "replaced" else shown + args[0] if name == "text" else shown
        return shown


@pytest.fixture
def clock(monkeypatch):
    """A clock that only moves when a stream says so."""

    class _Clock:
        now = 1000.0

        def time(self) -> float:
            return self.now

        def after(self, seconds: float, event):
            self.now += seconds
            return event

    clock = _Clock()
    monkeypatch.setattr(stream_consumer, "time", clock)
    return clock


# ---------------------------------------------------------------- the answer


def test_a_plain_reply() -> None:
    run = _Run([Opened(), AnsweredBy("m"), Content(""), Content("Hello"), Content(" there."), Content(" Fine"), Finish("stop"), Usage(9, 3)])
    assert run.names == ["first_text", "text", "text", "sentence", "text"]
    assert run.said("sentence") == ["Hello there."] and run.result.unspoken == " Fine", "the worker speaks the rest"
    result = run.result
    assert (result.text, result.raw_text, result.finish, result.failure, result.guard) == ("Hello there. Fine",) * 2 + ("stop", None, "")
    assert result.tokens == 3 and result.first_text_at and not result.reasoned


@pytest.mark.parametrize("path", sorted(FOLDER.glob("*.sse")), ids=lambda p: p.stem)
def test_a_recorded_reply(path) -> None:
    meta, raw = read_capture(path)
    events = list(parse(lines([raw])))
    run = _Run([Opened(), *events])
    result = run.result
    cut = meta["case"] == "cut"
    assert result.finish == ("length" if cut else "stop") and not result.guard
    assert run.shown == result.raw_text and "".join(run.said("sentence")) + result.unspoken == result.raw_text
    assert "<think>" not in run.shown and "</think>" not in run.shown
    assert result.reasoned == bool(run.said("reasoning")) == (len(run.said("reasoning_ended")) == 1)
    if result.failure is not None:
        assert cut and result.reasoned and result.failure.kind == "EmptyAnswer" and not run.shown
    else:
        assert run.names.count("first_text") == 1
        if result.reasoned:
            assert run.names.index("reasoning_ended") == run.names.index("first_text") - 1


# ---------------------------------------------------------------- reasoning


def test_reasoning_is_neither_spoken_nor_checked(clock) -> None:
    run = _Run(clock.after(s, e) for s, e in [(0, Opened()), (1, Reasoning("Hm. ")), (2, Reasoning("Yes.")), (3, Content(ANSWER)), (0, Finish("stop"))])
    assert run.names == ["reasoning", "reasoning", "reasoning_ended", "first_text", "text", "sentence"]
    assert run.said("reasoning_ended") == [{"seconds": 5.0, "tokens": 2, "cut_short": ""}] and run.said("first_text") == [6000.0]
    assert run.guards[0][0].seen == run.guards[0][1].seen == [ANSWER] and run.result.text == ANSWER


def test_a_lone_closing_tag(clock) -> None:
    pieces = [(1, Content("The user wants plants.")), (2, Content(" Keep it short")), (3, Content("\n</think>\n\n")), (0, Content(ANSWER)), (0, Finish("stop"))]
    run = _Run((clock.after(s, e) for s, e in pieces), repetition=3)
    assert run.names == ["first_text", "text", "sentence", "text", "reasoning", "reasoning_ended", "speech_dropped", "replaced", "sentence"]
    assert run.shown == run.result.text == ANSWER and run.said("sentence")[-1] == ANSWER, "no half sentence of the thought"
    assert run.said("reasoning_ended")[0]["seconds"] == 5.0, "since its first text"
    assert run.names.count("first_text") == 1
    assert len(run.guards) == 2 and run.guards[1][0].seen == [ANSWER], "the guards start afresh"


def test_a_closing_tag_before_any_text_replaces_nothing() -> None:
    run = _Run([Content("</think>\n\n"), Content(ANSWER), Finish("stop")])
    assert run.names == ["speech_dropped", "first_text", "text", "sentence"] and not run.result.reasoned


def circles(times: int = 60) -> list[Reasoning]:
    """A model that can't decide, piece by piece."""
    return [Reasoning(p) for _ in range(times) for p in ("Wait, I'll go with ", "the fact about the ", "Fresnel lens.\n")]


@pytest.mark.parametrize("marked", [False, True], ids=["in a field of its own", "between tags"])
def test_thinking_in_circles_is_left(marked) -> None:
    """As a recorded reply of Qwen3.5 4B did for two and a half minutes (CV123)."""
    thought = circles()
    left = iter([Content("<think>"), *(Content(e.text) for e in thought)] if marked else thought)
    run = _Run(left)
    result = run.result
    assert result.in_circles and result.reasoned and not result.text and not result.guard and next(left, None) is not None
    assert run.names[-1] == "reasoning_ended" and run.said("reasoning_ended")[0]["cut_short"] == "loop"
    assert result.failure.kind == "EmptyAnswer" and "thinking in circles" in result.failure.message


@pytest.mark.parametrize("again", ['* "Zort" (no)\n', "check if I should ", "* Okay.\n* Ready.\n", "我应该检查一下吗？"], ids=["short lines", "a line without an end", "two short lines", "without spaces"])
def test_circles_that_the_built_in_check_passes_over(again) -> None:
    """As recorded from Qwen3.5 4B on llama-server: it filled the whole reply."""
    start = [Reasoning(f"Idea {n}: {n * 7919} is a candidate.\n") for n in range(20)]
    left = iter([*start, *(Reasoning(p) for _ in range(2000) for p in (again[:4], again[4:]))])
    run = _Run(left)
    assert run.result.in_circles and run.said("reasoning_ended")[0]["cut_short"] == "loop"
    assert next(left, None) is not None and not run.result.text


def test_a_long_block_that_comes_back() -> None:
    """The built-in engine's check knows its lines; the last characters alone don't show the loop."""
    block = [Reasoning(f"Candidate {n * 7919}: a fact about {n * 104729} lamps, {n * 1299709} towers and {n * 15485863} ships.\n") for n in range(1, 41)]
    left = iter(block * 20)
    assert _Run(left).result.in_circles and next(left, None) is not None


@pytest.mark.parametrize("lines", [
    [f'* "{a}{b}{c}" (no)\n' for a in "bcdfghlmnprst" for b in "aeiou" for c in ("nd", "ll", "rt", "ck", "sh")],
    [f"Row {n}: the value is below the limit that the user gave me, so I keep this row and go on with the next one.\n" for n in range(200)],
    [f"{year} is {'a' if year % 4 == 0 else 'not a'} leap year.\n" for year in range(1801, 2100)],
], ids=["candidates", "a table row by row", "years"])
def test_one_step_after_another_is_no_circle(lines) -> None:
    run = _Run([*map(Reasoning, lines), Content(ANSWER), Finish("stop")])
    assert not run.result.in_circles and run.result.text == ANSWER


def test_a_thought_that_comes_back_now_and_then_is_no_circle() -> None:
    thought = [e for n in range(60) for e in (*circles(2), Reasoning(f"But line {n} of the table says something else.\n"))]
    run = _Run([*thought, Content(ANSWER), Finish("stop")])
    assert not run.result.in_circles and run.result.text == ANSWER and run.said("reasoning_ended")[0]["cut_short"] == ""


# ---------------------------------------------------------------- how a reply ends


@pytest.mark.parametrize(("guards", "reason"), [({"repetition": 2}, "stream_repetition_cancelled"), ({"degeneration": 2}, "output_degeneration_stream_cancelled")])
def test_a_guard_ends_the_reply(guards, reason) -> None:
    with worker_log() as log:
        run = _Run([Content("Again."), Content(" Again."), Content(" Never."), Finish("stop")], **guards)
    assert run.result.guard == reason and run.shown == run.result.text == "Again. Again."
    assert run.result.failure is None and run.result.finish is None, "a guard isn't a failure of the server"
    assert any("again and again" in line for line in log)


def test_the_time_limit(clock) -> None:
    waits = [(0, Opened()), (5, Content("One.")), (6, Content(" Two.")), (0, Finish("stop"))]
    run = _Run((clock.after(s, e) for s, e in waits), limit=10)
    assert run.result.text == "One." and run.result.failure.kind == "Incomplete"


def test_the_time_limit_starts_when_the_server_accepts(clock) -> None:
    waits = [(60, Opened()), (5, Content(ANSWER)), (0, Finish("stop"))]
    assert _Run((clock.after(s, e) for s, e in waits), limit=10).result.failure is None


def test_reasoning_gets_more_time_once(clock) -> None:
    more = REASONING_STREAM_EXTRA_S
    in_time = [(0, Reasoning("Hm.")), (0, Reasoning(" Hm.")), (9 + more, Content(ANSWER)), (0, Finish("stop"))]
    assert _Run((clock.after(s, e) for s, e in in_time), limit=10).result.text == ANSWER
    late = [(0, Reasoning("Hm.")), (0, Reasoning(" Hm.")), (11 + more, Content(ANSWER)), (0, Finish("stop"))]
    assert _Run((clock.after(s, e) for s, e in late), limit=10).result.text == ""


def test_stop_keeps_what_came() -> None:
    """The reader's events just end; the worker knows that it was the user."""
    run = _Run([Content("Half. A"), Content(" reply")])
    assert run.result.text == "Half. A reply" and run.result.unspoken == " reply" and run.said("sentence") == ["Half. A"]


@pytest.mark.parametrize("last", [StreamError("out of memory", 500), RequestFailed(Failure("Stall", "stopped"))], ids=["the server says so", "the connection"])
def test_a_failure_keeps_what_came(last) -> None:
    def events():
        yield Reasoning("Hm.")
        yield Content("Half")
        if isinstance(last, Exception):
            raise last
        yield last
        yield Content(" never")

    result = _Run(events()).result
    assert result.text == "Half" and result.failure.kind == ("Stall" if isinstance(last, Exception) else "StreamError")


def test_a_failure_ends_the_reasoning_block() -> None:
    run = _Run([Reasoning(THOUGHT), StreamError("out of memory", 500)])
    assert run.names == ["reasoning", "reasoning_ended"] and run.result.failure.kind == "StreamError"


def test_an_exception_of_our_own_is_not_hidden() -> None:
    def events():
        yield Reasoning("Hm.")
        raise KeyError("a bug")

    with pytest.raises(KeyError):
        _Run(events())


def test_another_model_answers() -> None:
    with worker_log() as log:
        _Run([AnsweredBy("other"), Content("Hi."), Finish("stop")])
    assert log == ["[LLM] The server answers with the model other, not the chosen m"]


# ---------------------------------------------------------------- what the worker does with it


@pytest.fixture
def bench(_qube_app, tmp_path):
    with FakeInferenceServer() as server:
        bench = ExternalBench(server, tmp_path)
        bench.reset()
        yield bench


def test_a_last_sentence_without_an_end_is_spoken(bench) -> None:
    bench.server.reply = stream(text("Hello there."), text(" And more"), finish())
    assert [" ".join(s.split()) for s in bench.ask().spoken] == ["Hello there.", "And more"]


@pytest.mark.parametrize(("guard", "reason"), [("create_stream_repetition_guard", "stream_repetition_cancelled"),
                                               ("OutputDegenerationStreamObserver", "output_degeneration_stream_cancelled")])
def test_a_reply_a_guard_ended_teaches_the_memory_nothing(bench, monkeypatch, guard, reason) -> None:
    monkeypatch.setattr(llm_worker, guard, lambda *_args, **_options: _Guard(2))
    bench.server.reply = stream(text("Again."), text(" Again."), text(" Never."), finish())
    turn = bench.ask()
    assert turn.saved_reply == "Again. Again." and turn.explained == ""
    assert (bench.worker._turn_enrichment_mode, bench.worker._turn_skip_enrichment_reason) == ("skip", reason)
    assert bench.worker._turn_stream_degeneration_cancelled
