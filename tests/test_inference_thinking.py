"""Helper jobs on models that think before they answer (external inference plan, C11a; CV19, CV60, CD18, CD48)."""
from __future__ import annotations

import logging
import threading
from types import SimpleNamespace

import pytest

from core import app_settings
from core.inference.connections import LMSTUDIO_ID, ConnectionStore
from core.inference.thinking import CHAT_ALLOWANCE_TOKENS
from core.llm_execution_contract import PrimaryEngineTask
from core.settings_store import get_settings_store
from tests.external_engine_bench import ExternalBench, worker_log
from tests.fixtures.fake_inference_server import FakeInferenceServer, Pause, completion, error, finish, reasoning, stream, text
from workers.deep_research_worker import DeepResearchWorker

JOB = {"task": PrimaryEngineTask.memory_extraction, "system": "s", "user": "u", "max_tokens": 180}
EFFORT, TEMPLATE = {"reasoning_effort": "none"}, {"chat_template_kwargs": {"enable_thinking": False}}
ROOM = CHAT_ALLOWANCE_TOKENS  # for the thinking of a report
BOTH = pytest.mark.parametrize("job", ["generate", "generate_with_progress"])


@pytest.fixture(scope="module")
def _bench(_qube_app, tmp_path_factory):
    with FakeInferenceServer() as server:
        yield ExternalBench(server, tmp_path_factory.mktemp("thinking"))


@pytest.fixture
def bench(_bench):
    _bench.reset()
    _bench.worker._always_thinks.clear()
    own = ConnectionStore().add(_bench.server.base_url, label="My server", server_type="openai", model="m")
    _bench.worker.set_active_connection(own.id)
    yield _bench
    _bench.worker._always_thinks.clear()
    for name in (app_settings.KEY_INFERENCE_CONNECTIONS, app_settings.KEY_INFERENCE_ACTIVE_CONNECTION_ID):
        get_settings_store().remove(name)
    _bench.connect("lmstudio", "", LMSTUDIO_ID)


def said(body, answer: str | None, thoughts: str = "", end: str = "stop"):
    """The same reply for a job that streams and one that doesn't."""
    if not body["stream"]:
        return completion(answer, finish_reason=end, **({"reasoning_content": thoughts} if thoughts else {}))
    return stream(*([reasoning(thoughts)] if thoughts else []), *([text(answer)] if answer else []), finish(end))


def thinker(*honours: str, refuses: str = "", status: int = 400, needs: int = 10_000):
    """A model that thinks for ``needs`` tokens first, unless it gets a switch that it honours."""

    def reply(handler, body) -> None:
        if refuses and refuses in body:
            error(status, f"Unknown parameter: {refuses}")(handler, body)
        elif any(name in body for name in honours):
            said(body, "Fine.")(handler, body)
        elif body["max_tokens"] >= needs:
            said(body, "Fine.", "Hm.")(handler, body)
        else:
            said(body, None, "Hm.", "length")(handler, body)

    return reply


def run(bench, job: str = "generate", **options) -> str:
    """The report runs with Think on, unless told otherwise: with it off, a known switch goes first (C17b)."""
    bench.before = len(bench.server.requests)
    options = options if job == "generate" else {"think": True, **options}
    result = getattr(bench.worker, job)(**{**JOB, **options})
    return result if job == "generate" else result.text


def sent(bench) -> list[tuple[dict, int]]:
    """The switch and the limit of each request of the last job."""
    return [({k: r.body[k] for k in (*EFFORT, *TEMPLATE) if k in r.body}, r.body["max_tokens"]) for r in bench.server.requests[bench.before:]]


def known(bench) -> str | None:
    return ConnectionStore().capabilities(bench.worker.connection, "m").get("thinking_off")


# ---------------------------------------------------------------- finding the switch


@BOTH
def test_a_model_that_does_not_think_gets_no_new_field(bench, job) -> None:
    bench.server.reply = lambda handler, body: said(body, "Fine.")(handler, body)
    assert run(bench, job) == "Fine." and sent(bench) == [({}, 180)] and known(bench) is None


@BOTH
@pytest.mark.parametrize(("model", "tried", "learned"), [
    (thinker("reasoning_effort"), [EFFORT], "effort"),
    (thinker("chat_template_kwargs"), [EFFORT, TEMPLATE], "template"),
    (thinker("chat_template_kwargs", refuses="reasoning_effort"), [EFFORT, TEMPLATE], "template"),
    (thinker("chat_template_kwargs", refuses="reasoning_effort", status=500), [EFFORT, TEMPLATE], "template"),
])
def test_the_switch_that_works_is_found_and_kept(bench, job, model, tried, learned) -> None:
    bench.server.reply = model
    assert run(bench, job) == "Fine." and sent(bench) == [({}, 180), *((switch, 180) for switch in tried)]
    assert known(bench) == learned
    if job == "generate_with_progress":  # the report's limit says nothing about this kind of job
        assert run(bench) == "Fine." and sent(bench) == [({}, 180), (tried[-1], 180)], "the switch is known, so no other is tried"
    assert run(bench) == "Fine." and sent(bench) == [(tried[-1], 180)], "from then on it goes with the first request"
    assert run(bench, "generate_with_progress") == "Fine."
    assert sent(bench) == [({}, 180 + ROOM), (tried[-1], 180)], "the report may think first, and then goes straight to the switch"


@BOTH
def test_where_no_switch_works_the_limit_is_doubled(bench, job) -> None:
    bench.server.reply = thinker(needs=300)
    assert run(bench, job) == "Fine." and sent(bench) == [({}, 180), (EFFORT, 180), (TEMPLATE, 180), ({}, 360)]
    assert known(bench) is None, "the server's next version may learn it"
    if job == "generate_with_progress":
        assert run(bench) == "Fine." and sent(bench) == [({}, 180), ({}, 360)]
    assert run(bench) == "Fine." and sent(bench) == [({}, 360)]
    assert run(bench, "generate_with_progress") == "Fine." and sent(bench) == [({}, 180 + ROOM)], "it was seen to think, so it has room"


@BOTH
def test_it_ends_even_when_nothing_helps(bench, job) -> None:
    bench.server.reply = thinker()
    assert run(bench, job) == "" and len(sent(bench)) == 4


def test_thinking_between_tags_counts_too(bench) -> None:
    bench.server.replies.extend([completion("<think>Hm.</think>"), completion("Fine.")])
    assert run(bench) == "Fine." and known(bench) == "effort"


def test_a_shorter_thought_is_an_answer_but_no_working_switch(bench) -> None:
    bench.server.replies.extend([completion(None, reasoning_content="Hm.", finish_reason="length"), completion("Fine.", reasoning_content="Hm.")])
    assert run(bench) == "Fine." and len(sent(bench)) == 2 and known(bench) is None


def test_an_empty_reply_without_thinking_is_not_asked_again(bench) -> None:
    bench.server.reply = completion("")
    assert run(bench) == "" and len(sent(bench)) == 1


@BOTH
def test_a_refused_key_is_not_taken_for_a_refused_switch(bench, job) -> None:
    bench.server.reply = lambda handler, body: (error(401, "No.") if "reasoning_effort" in body else said(body, None, "Hm.", "length"))(handler, body)
    assert run(bench, job) == "" and [switch for switch, _limit in sent(bench)] == [{}, EFFORT]


def test_only_the_kind_of_job_that_ran_out_goes_without_thinking(bench) -> None:
    """CV73, CD56: a small model found nothing to remember without its thinking, and had room for it there."""
    plan, memory = PrimaryEngineTask.deep_research_decompose, PrimaryEngineTask.memory_extraction
    bench.server.reply = thinker("reasoning_effort", needs=500)
    assert run(bench, task=plan) == "Fine." and sent(bench) == [({}, 180), (EFFORT, 180)]
    assert run(bench, task=memory, max_tokens=1000) == "Fine." and sent(bench) == [({}, 1000)]
    assert run(bench, task=plan) == "Fine." and sent(bench) == [(EFFORT, 180)]
    assert run(bench, task=memory) == "Fine." and sent(bench) == [({}, 180), (EFFORT, 180)], "it ran out, too"
    assert run(bench, task=memory) == "Fine." and sent(bench) == [(EFFORT, 180)]
    assert run(bench, task=plan) == "Fine." and sent(bench) == [(EFFORT, 180)]


def test_a_reply_that_ended_by_itself_did_not_run_out(bench) -> None:
    """CV53 happens now and then: it is no reason to take the thinking from every later job."""
    bench.server.replies.append(completion(None, reasoning_content="An answer."))
    bench.server.reply = thinker("reasoning_effort", needs=100)
    assert run(bench) == "Fine." and sent(bench) == [({}, 180), (EFFORT, 180)]
    assert run(bench) == "Fine." and sent(bench) == [({}, 180)]


@pytest.mark.parametrize("saved", ["memory_extraction", 5, [3, None], {}])
def test_a_damaged_settings_file(bench, saved) -> None:
    ConnectionStore().learn(bench.worker.connection, "m", thinking_off="effort", jobs_without_thinking=saved)
    bench.server.reply = thinker("reasoning_effort", needs=100)
    assert run(bench) == "Fine." and sent(bench) == [({}, 180)]


# ---------------------------------------------------------------- a switch that is known


def _learn_effort(bench) -> None:
    bench.server.reply = thinker("reasoning_effort")
    run(bench)
    assert known(bench) == "effort"


def test_an_answer_in_the_field_for_reasoning(bench) -> None:
    """CV53: some servers put a whole answer there when the model didn't think."""
    _learn_effort(bench)
    bench.server.reply = lambda handler, body: said(body, None, "An answer.")(handler, body)
    assert run(bench) == "An answer." and len(sent(bench)) == 1
    assert run(bench, "generate_with_progress") == "An answer.", "once it was asked for without thinking"
    assert sent(bench) == [({}, 180 + ROOM), (EFFORT, 180)]
    assert run(bench, "generate_with_progress", think=False) == "An answer." and sent(bench) == [(EFFORT, 180)]


@BOTH
def test_no_answer_there_while_the_switch_is_new_or_the_text_was_cut(bench, job) -> None:
    bench.server.reply = lambda handler, body: said(body, None, "Hm.")(handler, body)
    assert run(bench, job) == "" and len(sent(bench)) == 4
    bench.worker._always_thinks.clear()
    _learn_effort(bench)
    bench.server.reply = lambda handler, body: said(body, None, "Hm.", "length")(handler, body)
    assert run(bench, job) == ""
    assert known(bench) is None, "it doesn't work any more"


def test_a_switch_refused_later_is_forgotten(bench) -> None:
    _learn_effort(bench)
    bench.server.reply = lambda handler, body: (error(400, "Unknown") if "reasoning_effort" in body else said(body, "Fine."))(handler, body)
    assert run(bench) == "Fine." and [switch for switch, _limit in sent(bench)] == [EFFORT, {}] and known(bench) is None
    assert run(bench) == "Fine." and sent(bench) == [({}, 180)]


def test_a_server_in_trouble_forgets_nothing(bench) -> None:
    _learn_effort(bench)
    bench.server.reply = error(500, "Out of order")
    assert run(bench) == "" and known(bench) == "effort"


def test_each_model_has_its_own(bench) -> None:
    _learn_effort(bench)
    ConnectionStore().update(bench.worker.connection.id, model="other")
    bench.worker.set_active_connection(bench.worker.connection.id)
    bench.server.reply = lambda handler, body: said(body, "Fine.")(handler, body)
    assert run(bench) == "Fine." and sent(bench) == [({}, 180)]


# ---------------------------------------------------------------- the jobs themselves


def test_a_research_plan_of_180_tokens(bench) -> None:
    """CV19: Deep Research planned nothing on such a model, and searched for the question as typed."""
    bench.server.reply = thinker("reasoning_effort")
    bench.before = len(bench.server.requests)
    assert DeepResearchWorker._decompose_generate(SimpleNamespace(_synthesis_llm=bench.worker), "s", "u") == "Fine."
    assert sent(bench) == [({}, 180), (EFFORT, 180)]


def test_stop_ends_the_report_without_another_try(bench) -> None:
    bench.server.reply = stream(reasoning("Hm."), Pause(20), finish("length"))
    stop = threading.Event()
    bench.before = len(bench.server.requests)
    result = bench.worker.generate_with_progress(**JOB, should_stop=stop.is_set, on_progress=lambda p: p.phase == "thinking" and stop.set())
    for thread in threading.enumerate():
        if thread.name == "helper-http-stream":  # it goes on for a moment after the job was given up
            thread.join(10)
            assert not thread.is_alive()
    assert result.status == "stopped" and len(sent(bench)) == 1


def test_another_try_is_not_taken_for_a_stall(bench) -> None:
    """Its prompt is read again, which can take far longer than a pause between two words."""
    bench.server.replies.extend([stream(reasoning("Hm."), finish("length")), stream(text("Fine."), finish(), first_token_after=0.8)])
    assert run(bench, "generate_with_progress", stall_after_s=0.3, quiet_phase_s=5) == "Fine."


@BOTH
def test_the_log_line_says_how_many_tries(bench, job, caplog) -> None:
    caplog.set_level(logging.INFO, logger="Qube.LLM")  # it is no warning
    bench.server.reply = thinker("reasoning_effort")
    with worker_log() as log:
        run(bench, job)
    (line,) = [entry for entry in log if entry.startswith("[Inference] helper")]
    assert " status=ok " in line and " tries=2 thinking_off=reasoning_effort " in line and line.endswith("empty_after_reasoning=False")
