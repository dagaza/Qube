"""The fake inference server does what its scripts say (external inference plan, C1a). Read with plain ``http.client``, so
that these tests don't depend on how ``requests`` or Qube read a stream."""
from __future__ import annotations

import http.client
import json
import time

import pytest

from tests.fixtures.fake_inference_server import (
    FakeInferenceServer,
    Pause,
    completion,
    error,
    error_event,
    finish,
    model_list,
    reasoning,
    stream,
    text,
    usage,
)

ASK = {"messages": [{"role": "user", "content": "Hi"}]}


@pytest.fixture
def server():
    with FakeInferenceServer() as fake:
        yield fake


def _send(server, method="POST", path="/v1/chat/completions", body=None, headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
    connection.request(method, path, json.dumps(ASK if body is None else body) if method == "POST" else None, headers or {})
    return connection.getresponse()


def _events(response) -> list:
    raw = response.read().decode("utf-8")
    data = [line.split(":", 1)[1].strip() for line in raw.split("\n") if line.startswith("data:")]
    return [d if d == "[DONE]" else json.loads(d) for d in data]


def _roles(*roles):
    return {"messages": [{"role": role, "content": "x"} for role in roles]}


def test_a_stream_arrives_chunk_by_chunk(server) -> None:
    server.reply = stream(text("Hel"), Pause(0.4), text("lo"), finish())
    response = _send(server)
    started = time.monotonic()
    first = response.fp.readline() + response.fp.readline()  # the chunk's size, then its first line
    assert b"Hel" in first and time.monotonic() - started < 0.3
    assert response.headers["Content-Type"] == "text/event-stream" and response.headers["Transfer-Encoding"] == "chunked"


def test_the_events_are_the_script_s(server) -> None:
    script = [text(None), reasoning("Hm."), reasoning("Hm.", name="reasoning"), text("Café 東京"), finish("length"), usage(9),
              error_event("out of memory", 500)]
    server.reply = stream(*script)
    assert _events(_send(server)) == [*script, "[DONE]"]


def test_other_line_shapes(server) -> None:
    server.reply = stream(b": ping\n\n", b"event: message\nid: 1\n", text("Hi"), "{not json", prefix="data:")
    raw = _send(server).read().decode()
    assert raw.startswith(": ping\n\nevent: message\nid: 1\ndata:{") and "data:{not json\n\n" in raw and raw.endswith("data:[DONE]\n\n")


def test_how_a_stream_can_end(server) -> None:
    server.reply = stream(text("Hi"), end="clean")
    assert _events(_send(server)) == [text("Hi")]
    server.reply = stream(text("Hi"), end="dropped")
    with pytest.raises(http.client.IncompleteRead):
        _send(server).read()
    with pytest.raises(ValueError):
        stream(end="exploded")


def test_a_slow_first_token_holds_the_headers_back(server) -> None:
    server.reply = stream(text("Hi"), first_token_after=0.3)
    started = time.monotonic()
    _send(server)
    assert time.monotonic() - started >= 0.3


def test_closing_the_server_doesn_t_wait_for_a_pause() -> None:
    with FakeInferenceServer() as server:
        server.reply = stream(Pause(60))
        _send(server)
        started = time.monotonic()
    assert time.monotonic() - started < 1


def test_a_reply_that_is_not_streamed(server) -> None:
    server.reply = completion(None, finish_reason="length", reasoning_content="Hm.")
    choice = json.loads(_send(server).read())["choices"][0]
    assert choice["message"] == {"role": "assistant", "content": None, "reasoning_content": "Hm."}
    assert choice["finish_reason"] == "length"


@pytest.mark.parametrize(
    ("shape", "where"),
    [("openai", lambda b: b["error"]["message"]), ("vllm", lambda b: b["message"]), ("ollama", lambda b: b["error"])],
)
def test_error_shapes(server, shape, where) -> None:
    server.reply = error(429, "Busy.", shape=shape, retry_after=3)
    response = _send(server)
    assert (response.status, response.headers["Retry-After"], where(json.loads(response.read()))) == (429, "3", "Busy.")


def test_the_end_of_a_connection_is_told(server) -> None:
    for reply in (stream(text("Hi")), completion("Hi"), error(500)):
        server.reply = reply
        assert _send(server).headers["Connection"] == "close"


def test_a_proxy_s_error_is_html(server) -> None:
    server.reply = error(502, "Bad gateway", shape="html")
    response = _send(server)
    assert (response.status, response.headers["Content-Type"]) == (502, "text/html") and b"Bad gateway" in response.read()


def test_replies_go_first_then_the_usual_one(server) -> None:
    server.replies.extend([error(503), error(500)])
    assert [_send(server).status for _ in range(4)] == [503, 500, 200, 200]


def test_the_key(server) -> None:
    server.api_key = "test-key"
    assert _send(server).status == 401 and _send(server, "GET", "/v1/models").status == 401
    assert _send(server, headers={"Authorization": "Bearer test-key"}).status == 200


def test_a_model_can_be_required(server) -> None:
    server.model_required = True
    refused = _send(server)
    assert refused.status == 400 and json.loads(refused.read())["error"]["message"] == "model is required"
    assert _send(server, body={**ASK, "model": "m"}).status == 200


def test_strict_alternation(server) -> None:
    server.strict_alternation = True
    good = [("user",), ("system", "user"), ("system", "user", "assistant", "user")]
    bad = [("user", "user"), ("assistant", "user"), ("system", "system", "user"), ("system",), ("user", "system", "user")]
    assert [_send(server, body=_roles(*r)).status for r in good] == [200] * 3
    assert [_send(server, body=_roles(*r)).status for r in bad] == [400] * 5


def test_an_overflow_names_the_limit(server) -> None:
    server.context_tokens = 100
    body = {"messages": [{"role": "user", "content": "word" * 60}], "max_tokens": 40}
    assert _send(server, body=body).status == 200
    refused = json.loads(_send(server, body={**body, "max_tokens": 41}).read())["error"]
    assert refused["code"] == "context_length_exceeded" and "maximum context length is 100 tokens" in refused["message"]


def test_a_rejected_parameter_is_named(server) -> None:
    server.rejected_params = ("top_k",)
    refused = json.loads(_send(server, body={**ASK, "top_k": 40}).read())["error"]
    assert (refused["param"], refused["code"]) == ("top_k", "unsupported_parameter") and _send(server).status == 200


def test_pages(server) -> None:
    server.pages = {"/v1/models": model_list(), "/api/tags": error(500)}
    assert json.loads(_send(server, "GET", "/v1/models").read()) == {"object": "list", "data": None}
    assert _send(server, "GET", "/api/tags").status == 500 and _send(server, "GET", "/props").status == 404
    assert [r.path for r in server.page_requests] == ["/v1/models", "/api/tags", "/props"] and server.requests == []
    assert model_list("a", owned_by="library")["data"] == [{"id": "a", "object": "model", "owned_by": "library"}]


def test_ollama_s_model_details(server) -> None:
    server.show = {"m": {"capabilities": ["completion"]}}
    assert json.loads(_send(server, path="/api/show", body={"model": "m"}).read()) == {"capabilities": ["completion"]}
    assert _send(server, path="/api/show", body={"model": "x"}).status == 404
    assert server.shown == ["m", "x"] and server.requests == []


def test_qube_s_cache_hints_are_kept_apart(server) -> None:
    server.replies.append(error(503))
    hint = {"messages": [{"role": "user", "content": "[qube:ctx:0123456789]"}], "max_tokens": 1}
    assert _send(server, body=hint).status == 200 and _send(server).status == 503
    assert [r.body for r in server.hints] == [hint] and [r.body for r in server.requests] == [ASK]


def test_reset(server) -> None:
    server.api_key, server.model_required, server.hint_delay = "k", True, 1.0
    server.replies.append(error(500))
    _send(server)
    server.reset()
    assert server.requests == [] and _send(server).status == 200 and server.hint_delay == 0
