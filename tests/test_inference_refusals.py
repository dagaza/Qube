"""A server that refuses a field, or the system message, is asked again without it (external inference plan, C10c; CD11, CD47)."""
from __future__ import annotations

import logging

import pytest
from PyQt6.QtCore import Qt

from core import app_settings
from core.inference import client as client_module
from core.inference import telemetry
from core.inference.connections import LMSTUDIO_ID, ConnectionStore
from core.inference.refusals import adapt, lesson
from core.inference.sse import StreamError
from core.llm_execution_contract import PrimaryEngineTask
from core.settings_store import get_settings_store
from tests.external_engine_bench import QUESTION, ExternalBench, worker_log
from tests.fixtures.fake_inference_server import FakeInferenceServer, completion, error, finish, reasoning, stream, text

JOB = {"task": PrimaryEngineTask.memory_extraction, "system": "s", "user": "u"}
BODY = {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi."}], "temperature": 0.7, "max_tokens": 50,
        "stream": True, "top_p": 0.9, "top_k": 40, "model": "m"}
ROLES = "Only user and assistant roles are supported!"
AS_NAMED = "litellm.BadRequestError: Hosted_vllmException - top_p must be in (0, 1], got 5.0. (parameter=top_p, value=5.0)"


# ---------------------------------------------------------------- what a refusal says


@pytest.mark.parametrize(("refusal", "refused"), [
    (StreamError(AS_NAMED, "400", "top_p"), {"top_p": [0.9]}),  # LiteLLM in front of vLLM, live
    (StreamError("1 validation error: Input should be a valid number", 400, "body.temperature"), {"temperature": [0.7]}),  # vLLM's form, live
    (StreamError("Unsupported parameter: 'top_k' is not supported with this model.", "unsupported_parameter", "top_k"), {"top_k": True}),
    (StreamError("Unsupported value: 'temperature' does not support 0.7 with this model. Only the default (1) value is supported.",
                 "unsupported_value", "temperature"), {"temperature": [0.7]}),
    (StreamError("Unknown name \"top_k\": Cannot find field."), {"top_k": True}),
    (StreamError("openai does not support parameters: ['top_k', 'top_p'], for model=x.", "500"), {"top_p": True, "top_k": True}),
    (StreamError("[{'type': 'extra_forbidden', 'loc': ['body', 'top_k'], 'msg': 'Extra inputs are not permitted'}]"), {"top_k": True}),
    (StreamError("`temperature` and `top_p` cannot both be specified for this model. Please use only one."), {"top_p": True}),
    (StreamError("Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead.",
                 "unsupported_parameter", "max_tokens"), {"max_tokens": True}),
    (StreamError("Use max_completion_tokens, and no max_tokens."), {"max_tokens": True}),
])
def test_what_is_learned(refusal, refused) -> None:
    assert lesson(refusal, BODY, {}) == {"refused": refused}


@pytest.mark.parametrize("refusal", [
    StreamError("Something is wrong."),
    StreamError("Unsupported parameter: 'reasoning_effort'. top_p is fine.", None, "body.reasoning_effort"),  # its own field goes first
    StreamError("Unsupported parameter", None, "messages"), StreamError("Unsupported parameter", None, "model"),
    StreamError("Unsupported parameter: 'min_p'"),  # not sent
    StreamError("my_top_k_thing is unknown"),
    StreamError("max_tokens is too large: 50. This model supports at most 20 completion tokens.", "invalid_value", "max_tokens"),
    StreamError("System message must be at the beginning."),
])
def test_what_is_about_something_else(refusal) -> None:
    assert lesson(refusal, BODY, {}) is None


@pytest.mark.parametrize("said", [ROLES, "System role not supported", "system messages are not supported by this model", "The system role is not allowed."])
def test_a_refused_system_message(said) -> None:
    assert lesson(StreamError(said), BODY, {}) == {"no_system": True}
    assert lesson(StreamError(said), {**BODY, "messages": BODY["messages"][1:]}, {}) is None, "there was none"


def test_a_template_that_takes_one_system_message() -> None:
    said = "Only user and assistant roles are supported, with the exception of an initial optional system message!"
    assert lesson(StreamError(said), BODY, {}) is None


def test_lessons_add_up() -> None:
    known = {"refused": {"top_k": True, "temperature": [0.1]}}
    assert lesson(StreamError("bad", None, "temperature"), BODY, known) == {"refused": {"top_k": True, "temperature": [0.1, 0.7]}}
    assert known == {"refused": {"top_k": True, "temperature": [0.1]}}


# ---------------------------------------------------------------- the request after it


def test_only_the_refused_value_is_left_out() -> None:
    known = {"refused": {"temperature": [0.7], "top_k": True}}
    assert set(BODY) - set(adapt(BODY, known)) == {"temperature", "top_k"}
    assert adapt({**BODY, "temperature": 0.2}, known)["temperature"] == 0.2


def test_the_newer_name_for_the_limit() -> None:
    sent = adapt(BODY, {"refused": {"max_tokens": True}})
    assert sent["max_completion_tokens"] == 50 and "max_tokens" not in sent


def test_the_system_text_leads_the_last_question() -> None:
    messages = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "One?"}, {"role": "assistant", "content": "1."},
                {"role": "user", "content": "Two?"}]
    sent = adapt({"messages": messages}, {"no_system": True})["messages"]
    assert sent == [messages[1], messages[2], {"role": "user", "content": "Be brief.\n\nTwo?"}] and messages[3]["content"] == "Two?"
    assert adapt({"messages": messages[:1]}, {"no_system": True})["messages"] == [{"role": "user", "content": "Be brief."}]
    assert adapt({"messages": messages[1:]}, {"no_system": True})["messages"] == messages[1:]


@pytest.mark.parametrize("known", [{}, {"refused": None}, {"refused": ["top_k"]}, {"refused": {"top_k": "yes", "messages": True, "model": True}}, {"no_system": "yes"}])
def test_nothing_known_or_a_damaged_setting_changes_nothing(known) -> None:
    assert adapt(BODY, known) == BODY and list(adapt(BODY, known)) == list(BODY)


# ---------------------------------------------------------------- whole turns and jobs


@pytest.fixture(scope="module")
def _bench(_qube_app, tmp_path_factory):
    with FakeInferenceServer() as server:
        yield ExternalBench(server, tmp_path_factory.mktemp("refusals"))


@pytest.fixture
def bench(_bench, monkeypatch):
    _bench.reset()
    monkeypatch.setattr(client_module, "_WAITS_S", (0.0, 0.0))
    _bench.server.reply = answer
    own = ConnectionStore().add(_bench.server.base_url, label="My server", server_type="vllm", model="plain-name", sampling_mode="qube_settings")
    _bench.worker.set_active_connection(own.id)
    yield _bench
    for name in (app_settings.KEY_INFERENCE_CONNECTIONS, app_settings.KEY_INFERENCE_ACTIVE_CONNECTION_ID):
        get_settings_store().remove(name)
    _bench.connect("lmstudio", "", LMSTUDIO_ID)


def answer(handler, body) -> None:
    (stream(text("Fine."), finish()) if body.get("stream") else completion("Fine."))(handler, body)


def refuses(when, reply):
    return lambda handler, body: (reply if when(body) else answer)(handler, body)


def learned(bench, model: str = "plain-name") -> dict:
    return {k: v for k, v in ConnectionStore().capabilities(bench.worker.connection, model).items() if k in ("refused", "no_system")}


def roles(request) -> list[str]:
    return [m["role"] for m in request.body["messages"]]


@pytest.mark.parametrize("reply", [error(400, "bad", param="top_k"), error(422, "Unknown field: top_k"), error(500, "does not support parameters: ['top_k']")])
def test_a_chat_goes_on_without_the_field(bench, reply) -> None:
    bench.server.reply = refuses(lambda body: "top_k" in body, reply)
    turn = bench.ask()
    first, second = bench.server.requests
    assert turn.saved_reply == "Fine." and turn.notices == []
    assert set(first.body) - set(second.body) == {"top_k"} and first.body["messages"] == second.body["messages"]
    at = bench.worker.connection
    assert telemetry._turns[(at.id, at.base_url)][-1]["retries"] == ["UnsupportedParam"]
    bench.ask("And how often do they need water?", turn.session)
    assert len(bench.server.requests) == 3 and "refused" in learned(bench), "asked once"


def test_the_user_reads_no_waiting_line(bench) -> None:
    bench.server.reply = refuses(lambda body: "top_k" in body, error(400, "bad", param="top_k"))
    said: list[str] = []
    bench.worker.status_update.connect(said.append, Qt.ConnectionType.DirectConnection)
    try:
        bench.ask()
    finally:
        bench.worker.status_update.disconnect(said.append)
    assert said and not [s for s in said if "again" in s]


def test_two_causes_in_one_turn_and_no_third(bench) -> None:
    refused = ["top_k", "temperature", "top_p"]
    bench.server.reply = lambda handler, body: next((error(400, "Unknown field", param=n) for n in refused[:2] if n in body), answer)(handler, body)
    assert bench.ask().saved_reply == "Fine." and len(bench.server.requests) == 3
    assert learned(bench) == {"refused": {"top_k": True, "temperature": True}}
    ConnectionStore().learn(bench.worker.connection, "plain-name", refused=None)
    bench.server.reset()
    bench.server.reply = lambda handler, body: next((error(400, "Unknown field", param=n) for n in refused if n in body), answer)(handler, body)
    turn = bench.ask()
    assert "refused the request (400): Unknown field" in turn.explained and len(bench.server.requests) == 3
    assert learned(bench) == {}, "nothing worked"


@pytest.mark.parametrize("reply", [error(400, "Something is wrong."), error(500), error(400, "bad", param="messages"), error(403, "top_k is unknown")])
def test_another_reason_is_told_at_once(bench, reply) -> None:
    bench.server.reply = reply
    assert bench.ask().explained and len(bench.server.requests) == 1 and learned(bench) == {}


def test_a_wrong_guess_is_not_kept(bench) -> None:
    bench.server.reply = error(400, "The value of temperature or something else is wrong.")
    assert bench.ask().explained and len(bench.server.requests) == 2 and learned(bench) == {}


def test_a_busy_gateway_after_the_refusal(bench) -> None:
    """LiteLLM shuts a route for a moment after some failures."""
    bench.server.replies.extend([error(500, "does not support parameters: ['top_k']"), error(429)])
    assert bench.ask().saved_reply == "Fine." and "top_k" not in bench.server.requests[-1].body


def test_the_limit_under_its_newer_name(bench) -> None:
    said = error(400, "Unsupported parameter: 'max_tokens' is not supported with this model. Use 'max_completion_tokens' instead.",
                 param="max_tokens", code="unsupported_parameter")
    bench.server.reply = refuses(lambda body: "max_tokens" in body, said)
    assert bench.ask().saved_reply == "Fine."
    first, second = bench.server.requests
    assert second.body["max_completion_tokens"] == first.body["max_tokens"]


@pytest.mark.parametrize("job", ["generate", "generate_with_progress"])
def test_a_job(bench, job) -> None:
    said = error(400, "Only the default (1) value is supported.", param="temperature", code="unsupported_value")
    bench.server.reply = refuses(lambda body: "temperature" in body, said)
    for asked in (2, 3):
        getattr(bench.worker, job)(**JOB)
        assert len(bench.server.requests) == asked
    assert learned(bench) == {"refused": {"temperature": [0.1]}}, "a chat's temperature is another value"


def test_a_switch_for_thinking_is_not_blamed_on_a_field(bench) -> None:
    """Refused switches have their own way out (C11a)."""
    said = error(500, "does not support parameters: ['reasoning_effort'], for model=x")
    thought = completion(None, finish_reason="length", reasoning_content="Hmm.")
    bench.server.reply = lambda handler, body: (said if "reasoning_effort" in body else answer if "chat_template_kwargs" in body else thought)(handler, body)
    assert bench.worker.generate(**JOB) == "Fine." and learned(bench) == {}


def test_the_answer_without_thinking_knows_it_too(bench) -> None:
    thought = stream(reasoning("Hmm."), finish("length"))
    said = error(400, "bad", param="top_k")
    bench.server.reply = lambda handler, body: (said if "top_k" in body else answer if "reasoning_effort" in body else thought)(handler, body)
    assert bench.ask().saved_reply == "Fine." and len(bench.server.requests) == 3


# ---------------------------------------------------------------- the system message


def _no_system(bench) -> None:
    bench.server.reply = refuses(lambda body: body["messages"][0]["role"] == "system", error(400, ROLES, shape="ollama"))


def test_a_model_that_takes_no_system_message(bench) -> None:
    _no_system(bench)
    turn = bench.ask()
    first, second = bench.server.requests
    assert turn.saved_reply == "Fine." and roles(first) == ["system", "user"] and roles(second) == ["user"]
    assert second.body["messages"][0]["content"] == "\n\n".join(m["content"] for m in first.body["messages"])
    assert learned(bench) == {"no_system": True}
    bench.ask("How often do tomato plants need water?", turn.session)
    third = bench.server.requests[2]
    assert len(bench.server.requests) == 3 and roles(third) == ["user", "assistant", "user"]
    assert QUESTION in third.body["messages"][0]["content"] and "[USER QUESTION]\n" in third.body["messages"][-1]["content"], "Qube's own layout"


@pytest.mark.parametrize("job", ["generate", "generate_with_progress"])
def test_a_job_for_such_a_model(bench, job) -> None:
    _no_system(bench)
    for asked in (2, 3):
        getattr(bench.worker, job)(**JOB)
        assert len(bench.server.requests) == asked and bench.server.requests[-1].body["messages"] == [{"role": "user", "content": "s\n\nu"}]


def test_it_is_known_by_the_loaded_models_name(bench) -> None:
    """LM Studio answers with the model it has loaded, and none is chosen in Qube."""
    own = ConnectionStore().add(bench.server.base_url, label="LM Studio", server_type="lmstudio")
    bench.worker.set_active_connection(own.id)
    bench.server.pages["/api/v0/models"] = {"data": [{"id": "odd-name", "type": "llm", "state": "loaded", "loaded_context_length": 8192}]}
    _no_system(bench)
    session = bench.ask().session
    bench.ask("And how often do they need water?", session)
    assert len(bench.server.requests) == 3


def test_what_is_logged(bench, caplog) -> None:
    caplog.set_level(logging.INFO, logger="Qube.LLM")
    bench.server.reply = refuses(lambda body: "top_k" in body, error(400, "bad", param="top_k"))
    with worker_log() as lines:
        bench.ask()
    assert [line for line in lines if "My server: Refused (400): bad; trying again without it" in line]
