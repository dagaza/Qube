"""How external replies went, in numbers (external inference plan, §5.15, C14)."""
from __future__ import annotations

import dataclasses
import json
import logging

import pytest

import workers.llm_worker as llm_worker
from core.inference import locality, telemetry
from core.inference.connections import InferenceConnection
from core.inference.errors import Failure
from core.inference.request_builder import prompt_tokens
from core.inference.sse import Usage
from core.inference.stream_consumer import TurnResult
from core.llm_execution_contract import PrimaryEngineTask
from core.turn_diagnostics_bundle import _compact_routing_record
from mcp.routing_debug import RoutingDebugBuffer, build_record, serialize_record_for_log
from tests.external_engine_bench import ExternalBench, worker_log
from tests.fixtures.fake_inference_server import (
    FakeInferenceServer, Pause, completion, error, error_event, finish, reasoning, stream, text,
)

MARK = "zanzibar"  # in everything the user and the server say
COUNTS = {"choices": [], "usage": {"prompt_tokens": 200, "completion_tokens": 30, "prompt_tokens_details": {"cached_tokens": 150},
                                   "completion_tokens_details": {"reasoning_tokens": 20}}}
JOB = {"task": PrimaryEngineTask.memory_extraction, "system": f"s {MARK}", "user": f"u {MARK}"}


@pytest.fixture(scope="module")
def _bench(_qube_app, tmp_path_factory):
    with FakeInferenceServer() as server:
        yield ExternalBench(server, tmp_path_factory.mktemp("telemetry"))


@pytest.fixture
def bench(_bench, monkeypatch, caplog):
    _bench.reset()
    caplog.set_level(logging.INFO, logger="Qube.LLM")  # the helper's line is no warning
    monkeypatch.setattr("core.inference.client._WAITS_S", (0.0, 0.0))
    monkeypatch.setattr(telemetry, "_turns", {})
    return _bench


@pytest.fixture
def written(monkeypatch) -> list[dict]:
    """What ``routing_debug.log`` gets."""
    lines: list[dict] = []
    monkeypatch.setenv("QUBE_ROUTING_DEBUG_LOG", "1")
    monkeypatch.setattr(llm_worker.routing_persist_logger, "info", lambda line: lines.append(json.loads(line)))
    return lines


def _block(bench: ExternalBench) -> dict:
    return bench.worker.routing_debug_buffer.latest().trace["inference"]


# ---------------------------------------------------------------- a turn's block


def test_a_reply_with_everything(bench, written) -> None:
    bench.connect("vllm", "test-model")
    bench.server.reply = stream(reasoning("Hm."), Pause(0.15), text("Hello there."), finish(), COUNTS)
    bench.ask()
    block = dict(_block(bench))
    waits = block.pop("reasoning_ttft_ms"), block.pop("ttft_ms"), block.pop("seconds") * 1000
    assert 0 <= waits[0] and waits[0] + 100 < waits[1] <= waits[2] + 10
    assert block == {
        "connection": bench.worker.connection.id, "server_type": "vllm", "model": "test-model", "locality": "this_computer",
        "sampling_mode": "qube_settings", "outcome": "ok", "error_kind": "", "status": None, "retries": [],
        "finish": "stop", "guard": "", "estimated_prompt_tokens": prompt_tokens(bench.server.requests[-1].body["messages"]),
        "prompt_tokens": 200, "completion_tokens": 30, "reasoning_tokens": 20, "cached_tokens": 150, "reasoned": True, "empty_answer": False,
        "messages_dropped": 0, "prompt_cut": False,
    }
    assert len(written) == 1 and written[0]["inference"] == _block(bench), "once, with the end of the turn"


def test_what_a_server_does_not_report_is_none(bench) -> None:
    bench.ask()
    block = _block(bench)
    assert [block[k] for k in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "cached_tokens", "reasoning_ttft_ms")] == [None] * 5
    assert block["outcome"] == "ok" and block["ttft_ms"] is not None and not block["reasoned"]


@pytest.mark.parametrize(("reply", "kind", "status", "finish_reason", "empty"), [
    (error(400, "no"), "Refused", 400, None, True),
    (error(401), "AuthRejected", 401, None, True),
    (stream(text("Half."), error_event("broke")), "StreamError", None, None, False),
    (stream(text("Half."), end="clean"), "Incomplete", None, None, False),
    (stream(reasoning("Hm."), finish("length")), "EmptyAnswer", None, "length", True),
])
def test_a_reply_that_failed(bench, written, reply, kind, status, finish_reason, empty) -> None:
    bench.server.reply = reply
    bench.ask()
    block = written[-1]["inference"]
    assert [block[k] for k in ("outcome", "error_kind", "status", "finish", "empty_answer")] == ["failed", kind, status, finish_reason, empty]


def test_retries_are_named(bench) -> None:
    bench.server.replies.extend([error(429, "busy"), error(503, "loading")])
    bench.ask()
    assert _block(bench)["retries"] == ["RateLimited", "ServerError"] and _block(bench)["outcome"] == "ok"
    bench.server.reply = error(429, "busy")
    bench.ask()
    assert _block(bench)["retries"] == ["RateLimited"] * 2 and (_block(bench)["error_kind"], _block(bench)["status"]) == ("RateLimited", 429)


def test_a_stopped_turn_is_written_too(bench, written) -> None:
    bench.server.reply = stream(text("Half."), Pause(10), text("more"), finish())
    bench.ask(stop_after=0.3)
    assert [written[-1]["inference"][k] for k in ("outcome", "error_kind", "empty_answer")] == ["stopped", "", False]
    bench.server.reply = stream(Pause(10), text("late"), finish())
    bench.ask(stop_after=0.2)
    assert [written[-1]["inference"][k] for k in ("outcome", "error_kind", "empty_answer", "ttft_ms")] == ["stopped", "", False, None]


def test_nothing_was_sent(bench, written) -> None:
    bench.connect("ollama")
    bench.server.pages["/v1/models"] = {"data": None}
    bench.ask()
    assert written[-1]["inference"]["error_kind"] == "ModelNotChosen" and bench.server.requests == []


def test_a_guard_ends_the_reply(bench) -> None:
    bench.server.reply = stream(*[text("[W] ")] * 400, finish())
    bench.ask()
    assert _block(bench)["outcome"] == "cut_by_guard" and _block(bench)["guard"] in ("stream_repetition_cancelled", "output_degeneration_stream_cancelled")


def test_the_first_answer_is_not_the_reasoning_before_it(bench) -> None:
    """The template opened the reasoning in the prompt, so the text is an answer until its closing tag comes."""
    bench.server.reply = stream(text("Let me think.\n"), Pause(0.3), text("</think>\n\nHello there."), finish())
    turn = bench.ask()
    block = _block(bench)
    assert turn.saved_reply == "Hello there." and block["reasoned"] and block["ttft_ms"] - block["reasoning_ttft_ms"] >= 250


def test_an_error_in_the_record_costs_no_reply(bench, monkeypatch) -> None:
    monkeypatch.setattr(telemetry, "turn_record", lambda *_a, **_o: 1 / 0)
    turn = bench.ask()
    assert turn.saved_reply == "Hello there." and not turn.notices and "inference" not in bench.worker.routing_debug_buffer.latest().trace


# ---------------------------------------------------------------- nothing of what was said


@pytest.mark.parametrize("reply", [
    stream(reasoning(f"Hm, {MARK}."), text(f"It is {MARK}."), finish(MARK), COUNTS), error(400, f"bad: {MARK}", code=MARK, param=MARK),
    error(429, MARK), error(500, MARK, shape="html"), stream(text(MARK), error_event(MARK, MARK)), error(400, f"maximum context length {MARK}"),
])
def test_no_content(bench, written, reply) -> None:
    bench.connect("vllm", f"/srv/{MARK}/models/small.gguf")
    bench.server.reply = reply
    with worker_log() as log:
        bench.ask(f"What is {MARK}?")
        bench.server.reply = completion(f"It is {MARK}.", finish_reason=MARK)
        bench.worker.generate(**JOB)
        bench.server.reply = reply
        bench.worker.generate(**JOB)
        bench.worker.generate_with_progress(**JOB)
    block = json.dumps(written[-1]["inference"])
    lines = [line for line in log if line.startswith("[Inference]")]
    assert MARK not in block and "127.0.0.1" not in block and '"model": "small.gguf"' in block
    assert len(lines) == 3 and MARK not in str(lines) and "model=small.gguf" in lines[0]


@pytest.mark.parametrize(("name", "shown"), [
    ("Qwen/Qwen3-8B-AWQ", "Qwen/Qwen3-8B-AWQ"), ("qwen3:0.6b", "qwen3:0.6b"), ("", ""), ("/srv/ann/m.gguf", "m.gguf"), ("~/m/x.gguf", "x.gguf"),
    ("D:\\ann\\m.gguf", "m.gguf"), ("D:/ann/m.gguf", "m.gguf"), ("\\\\nas\\ann\\m.gguf", "m.gguf"), ("./ann/m.gguf", "m.gguf"), ("../ann/m/", "m"),
])
def test_a_models_name_without_its_folder(name, shown) -> None:
    assert telemetry.model_name(name) == shown


def test_a_servers_place_is_not_looked_up(monkeypatch) -> None:
    monkeypatch.setattr(locality, "_addresses", lambda _host: pytest.fail("looked up"))
    monkeypatch.setattr(locality, "_known", {"known.example.com": locality.Locality.PRIVATE})

    def place(url: str) -> str | None:
        return telemetry.turn_record(InferenceConnection("x", "X", "openai", url), TurnResult(), model="", messages=[], stopped=False, seconds=0)["locality"]

    assert [place(f"https://{h}/v1") for h in ("Known.example.com.", "new.example.com", "localhost", "10.0.0.5", "8.8.8.8")] == [
        "private", None, "this_computer", "private", "internet"]


# ---------------------------------------------------------------- helper jobs


def _line(bench: ExternalBench, job) -> str:
    with worker_log() as log:
        job(**JOB)
    (line,) = [entry for entry in log if entry.startswith("[Inference] helper")]
    return line


def test_one_line_for_a_helper_job(bench) -> None:
    bench.connect("vllm", "m")
    bench.server.reply = completion("Fine.", prompt_tokens=12)
    line = _line(bench, bench.worker.generate)
    assert f"task=memory_extraction connection={bench.worker.connection.id} model=m status=ok seconds=0." in line
    assert "prompt_tokens=12 completion_tokens=1 reasoning_tokens=None cached_tokens=None empty_after_reasoning=False" in line
    bench.server.reply = stream(text("Fine."), finish(), COUNTS)
    line = _line(bench, bench.worker.generate_with_progress)
    assert "status=ok" in line and "prompt_tokens=200 completion_tokens=30 reasoning_tokens=20 cached_tokens=150 empty_after_reasoning=False" in line


@pytest.mark.parametrize(("whole", "streamed", "status", "after_reasoning"), [
    (completion(None, reasoning_content="Hm."), stream(reasoning("Hm."), finish("length")), "empty", True),
    (completion(None, reasoning="Hm."), stream(reasoning("Hm.", name="reasoning"), finish()), "empty", True),
    (completion("<think>Hm.</think>"), stream(text("<think>Hm.</think>"), finish()), "empty", True),
    (completion("Hm.</think>\n"), stream(text("Hm.</think>\n"), finish()), "empty", True),
    (completion(""), stream(text(""), finish()), "empty", False),
    (completion("<think>Hm.</think>\nYes."), stream(text("<think>Hm.</think>\nYes."), finish()), "ok", False),
    (error(400, "no"), error(400, "no"), "Refused", False),
])
def test_how_a_helper_job_ended(bench, whole, streamed, status, after_reasoning) -> None:
    for reply, job in ((whole, bench.worker.generate), (streamed, bench.worker.generate_with_progress)):
        bench.server.reply = reply
        line = _line(bench, job)
        assert f" status={status} " in line and line.endswith(f"empty_after_reasoning={after_reasoning}")


# ---------------------------------------------------------------- the record


def _record(turn_id: int):
    return build_record(query="q", decision={"route": "none"}, session_id="s", turn_id=turn_id, effective_route="none")


def test_only_this_turns_record_gets_the_block() -> None:
    records = RoutingDebugBuffer()
    assert records.merge_inference_into_latest({"a": 1}, turn_id=1) is None
    records.append(_record(1))
    assert records.merge_inference_into_latest({"a": 1}, turn_id=2) is None and records.merge_inference_into_latest({}, turn_id=1) is None
    before = records.latest()
    assert "inference" not in before.trace and "inference" not in serialize_record_for_log(before)
    after = records.merge_inference_into_latest({"a": 1}, turn_id=1)
    assert records.latest() is after and serialize_record_for_log(after) == {**serialize_record_for_log(before), "inference": {"a": 1}}
    assert dataclasses.replace(after, trace=before.trace) == before and _compact_routing_record(after) == _compact_routing_record(before)


# ---------------------------------------------------------------- the last turns of a server


def _turn(at: InferenceConnection, *, stopped: bool = False, ttft_ms: int | None = None, usage: Usage | None = None, failure: str = "", **reply) -> None:
    result = TurnResult(**{"text": "Yes.", "finish": "stop", **reply}, usage=usage, failure=Failure(failure, "") if failure else None, started_at=0.0)
    result.first_answer_at = None if ttft_ms is None else ttft_ms / 1000
    telemetry.remember(at, telemetry.turn_record(at, result, model="", messages=[], stopped=stopped, seconds=1))


def test_the_summary(monkeypatch) -> None:
    monkeypatch.setattr(telemetry, "_turns", {})
    here, moved = InferenceConnection("x", "X", "openai", "https://a.example.com/v1"), InferenceConnection("x", "X", "openai", "https://b.example.com/v1")
    assert telemetry.summary(here) == {"turns": 0, "stopped": 0, "success_rate": None, "ttft_ms_p50": None, "ttft_ms_p95": None,
                                       "errors": {}, "cached_share": None, "empty_answer_rate": None}
    for i in range(1, 17):
        _turn(here, ttft_ms=i * 100, usage=Usage(100, 5, cached_tokens=25) if i <= 2 else Usage(1000, 5))
    _turn(here, failure="RateLimited", text="", finish=None)
    _turn(here, failure="RateLimited", text="", finish=None)
    _turn(here, failure="EmptyAnswer", text="")
    _turn(here, guard="stream_repetition_cancelled", finish=None)
    _turn(here, stopped=True, text="", finish=None, failure="Incomplete")
    assert telemetry.summary(here) == {"turns": 21, "stopped": 1, "success_rate": 0.8, "ttft_ms_p50": 800, "ttft_ms_p95": 1600,
                                       "errors": {"RateLimited": 2, "EmptyAnswer": 1}, "cached_share": 0.25, "empty_answer_rate": 0.15}
    assert telemetry.summary(moved)["turns"] == 0, "a new address is another server"
    for _ in range(100):
        _turn(here)
    assert telemetry.summary(here)["turns"] == 100 and telemetry.summary(here)["success_rate"] == 1.0


def test_stop_after_the_last_word_and_an_error_of_qubes_own() -> None:
    at = InferenceConnection("x", "X", "openai", "https://a.example.com/v1")

    def outcome(stopped: bool, reply: TurnResult) -> tuple[str, str]:
        record = telemetry.turn_record(at, reply, model="", messages=[], stopped=stopped, seconds=1)
        return record["outcome"], record["error_kind"]

    assert outcome(True, TurnResult("Yes.", finish="stop")) == ("ok", "") and outcome(True, TurnResult("Yes")) == ("stopped", "")
    assert outcome(False, TurnResult("Yes")) == ("failed", "Internal")


def test_turns_reach_the_summary(bench) -> None:
    bench.ask()
    bench.server.reply = error(401)
    bench.ask()
    found = telemetry.summary(bench.worker.connection)
    assert (found["turns"], found["success_rate"], found["errors"]) == (2, 0.5, {"AuthRejected": 1}) and logging.getLogger("Qube.LLM") is telemetry.logger
