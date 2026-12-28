"""The client for external servers: one ``httpx`` client per connection (external inference plan, C7a; §5.4, CD9, CD16)."""
from __future__ import annotations

import ast
import logging
import random
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import requests

from core.inference.client import Completion, InferenceClient, encode
from core.inference.connections import InferenceConnection
from core.inference.errors import Failure, RequestFailed
from core.inference.sse import Content, Usage, lines
from tests.fixtures.fake_inference_server import FakeInferenceServer, Pause, completion, finish, stream, text

CAPTURES = sorted(Path(__file__).parent.glob("fixtures/**/*.sse"))
ODD = "one\u2028two\u0085three\x0bfour\x0c 🌱"  # str.splitlines, and so httpx, would split at each of the first four


@pytest.fixture
def server():
    with FakeInferenceServer() as fake:
        yield fake


def _to(url: str, id_: str = "x") -> InferenceConnection:
    return InferenceConnection(id_, "The server", "openai", url, "m")


def _read(client: InferenceClient, connection: InferenceConnection, question: str = "Hello", timeouts=(2.0, 2.0)) -> str:
    payload = {"messages": [{"role": "user", "content": question}], "stream": True}
    events = client.stream_chat(connection, payload, timeouts=timeouts).events(lambda: False)
    return "".join(e.text for e in events if isinstance(e, Content))


def _failure(connection: InferenceConnection, **options) -> Failure:
    with pytest.raises(RequestFailed) as failed:
        _read(InferenceClient(), connection, **options)
    return failed.value.failure


def _closed_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ---------------------------------------------------------------- what is sent


@pytest.mark.parametrize("payload", [
    {"messages": [{"role": "user", "content": "Grüße, “Tomaten” 🌱\n\t\\ \u2028"}], "temperature": 0.7, "stream": True},
    {"messages": [{"role": "user", "content": "half an emoji: \ud83c"}], "max_tokens": 4096, "cache_prompt": False},
], ids=["text", "a lone surrogate"])
def test_the_body_is_what_requests_sent(payload) -> None:
    assert encode(payload) == requests.Request("POST", "http://127.0.0.1/v1", json=payload).prepare().body


def test_the_headers(server) -> None:
    _read(InferenceClient(), _to(server.base_url))
    headers = {k.lower(): v for k, v in server.requests[0].headers.items()}
    assert headers["user-agent"].startswith("Qube/") and headers["connection"] == "close"
    assert headers["content-type"] == "application/json" and "authorization" not in headers


@pytest.mark.parametrize("name", ["HTTP_PROXY", "http_proxy", "ALL_PROXY"])
def test_a_server_on_this_computer_is_never_asked_through_a_proxy(server, monkeypatch, name) -> None:
    for other in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(other, raising=False)
    monkeypatch.setenv(name, f"http://127.0.0.1:{_closed_port()}")
    assert _read(InferenceClient(), _to(server.base_url)) == "Hello there."


def test_no_address_in_the_log(server, caplog) -> None:
    with caplog.at_level(logging.DEBUG):
        _read(InferenceClient(), _to(server.base_url))
    assert str(server.port) not in caplog.text


# ---------------------------------------------------------------- what comes back


def test_a_text_with_other_line_ends_stays_whole(server) -> None:
    server.reply = stream(text(ODD), text(" end"), finish())
    assert _read(InferenceClient(), _to(server.base_url)) == ODD + " end"


@pytest.mark.parametrize("capture", CAPTURES, ids=lambda p: p.stem)
def test_lines_however_the_network_cuts_them(capture) -> None:
    whole = capture.read_bytes()
    for data in (whole, whole.replace(b"\n", b"\r\n")):
        cuts = random.Random(7)
        pieces, rest = [], data
        while rest:
            n = cuts.randint(1, 40)
            pieces.append(rest[:n])
            rest = rest[n:]
        assert b"".join(lines(pieces)) == data
        assert [x.rstrip(b"\r\n") for x in lines(pieces)] == data.splitlines()


def test_a_line_is_given_as_soon_as_it_is_whole() -> None:
    def pieces():
        yield b"data: 1\nda"
        raise AssertionError("asked for more before the first line was given")

    assert next(lines(pieces())) == b"data: 1\n"


def test_a_reply_in_one_piece(server) -> None:
    server.reply = completion("Fine.", finish_reason="length")
    assert InferenceClient().complete(_to(server.base_url), {"messages": []}, timeouts=(2, 2)) == Completion("Fine.", "length", Usage(10, 1))
    assert InferenceClient().get_json(_to(server.base_url), f"{server.base_url}/models", timeouts=(2, 2))["data"][0]["id"] == "test-model"


# ---------------------------------------------------------------- one client for all threads


def test_eight_threads_at_once(server) -> None:
    def echo(handler, body) -> None:
        said = body["messages"][0]["content"]
        stream(*[text(f"{said}-{i} ") for i in range(40)], finish(), gap=0.002)(handler, body)

    server.reply = echo
    client = InferenceClient()
    with ThreadPoolExecutor(8) as pool:
        replies = list(pool.map(lambda n: _read(client, _to(server.base_url), str(n)), range(8)))
    assert replies == ["".join(f"{n}-{i} " for i in range(40)) for n in range(8)]


def test_an_address_changed_during_a_reply(server) -> None:
    """The reply goes on to its end; only then is the old client closed."""
    client = InferenceClient()
    server.reply = stream(text("Old "), Pause(0.4), text("server."), finish())
    old: list[str] = []
    reading = threading.Thread(target=lambda: old.append(_read(client, _to(server.base_url))))
    reading.start()
    assert server.wait_for_requests(1)
    with client._transport.client(_to(server.base_url), None) as before:
        pass
    with FakeInferenceServer() as other:
        assert _read(client, _to(other.base_url)) == "Hello there."
        assert not before.is_closed
        reading.join(5)
        assert old == ["Old server."]
        deadline = time.monotonic() + 2
        while not before.is_closed and time.monotonic() < deadline:
            time.sleep(0.01)
        assert before.is_closed and len(server.requests) == len(other.requests) == 1


# ---------------------------------------------------------------- what goes wrong


@pytest.mark.parametrize("status", [301, 302, 307, 308])
def test_a_redirect_is_not_followed(server, status) -> None:
    with FakeInferenceServer() as other:
        target = f"http://me:sk-made-up@127.0.0.1:{other.port}/login?token=made-up"
        server.reply = lambda handler, _body: handler.send_json(status, {}, {"Location": target})
        failure = _failure(_to(server.base_url))
        assert (failure.kind, failure.status) == ("Redirected", status)
        assert f"(127.0.0.1:{other.port})" in failure.message
        assert "made-up" not in str(failure) and "login" not in str(failure)
        assert not other.requests and not other.page_requests


def test_a_redirect_to_another_page_of_the_same_server(server) -> None:
    server.reply = lambda handler, _body: handler.send_json(302, {}, {"Location": "/login"})
    assert _failure(_to(server.base_url)).message == "The server points Qube to another page instead of answering (302)."


@pytest.mark.parametrize(("reply", "kind"), [
    (stream(text("a"), first_token_after=2), "Timeout"),
    (stream(text("a"), Pause(2), finish()), "Stall"),
    (stream(text("a"), end="dropped"), "Incomplete"),
], ids=["never answers", "falls silent", "breaks off"])
def test_a_reply_that_fails(server, reply, kind) -> None:
    server.reply = reply
    assert _failure(_to(server.base_url), timeouts=(2.0, 0.3)).kind == kind


@pytest.mark.parametrize("page", ["<html>Welcome</html>", {}, {"choices": []}, {"choices": ["Fine."]}, []], ids=str)
def test_a_reply_in_one_piece_that_is_none(server, page) -> None:
    server.reply = lambda handler, _body: handler.send_json(200, page)
    with pytest.raises(RequestFailed) as failed:
        InferenceClient().complete(_to(server.base_url), {}, timeouts=(2, 2))
    assert failed.value.failure == Failure("Unreadable", "The server sent a reply that can't be read.")


def test_no_server_and_no_address() -> None:
    assert _failure(_to(f"http://127.0.0.1:{_closed_port()}/v1"), timeouts=(20.0, 2.0)).kind == "Unreachable"
    assert _failure(_to("http://127.0.0.1:port/v1")).kind == "Unreachable"


def test_the_client_goes_on_after_a_failure(server) -> None:
    client = InferenceClient()
    server.replies.extend([stream(text("a"), end="dropped"), stream(text("b"), finish())])
    with pytest.raises(RequestFailed):
        _read(client, _to(server.base_url))
    assert _read(client, _to(server.base_url)) == "b"


# ---------------------------------------------------------------- the only way out

ROOT = Path(__file__).parent.parent
SENDS_NOTHING_ITSELF = [
    "workers/llm_worker.py", "workers/enrichment_worker.py", "workers/deep_research_worker.py",
    "ui/views/settings/external_model_row.py", "core/conversation_replay.py", "core/scenario_workflow.py",
    *(f"core/inference/{p.name}" for p in (ROOT / "core/inference").glob("*.py") if p.name not in ("client.py", "transport.py", "errors.py")),
]


@pytest.mark.parametrize("file", SENDS_NOTHING_ITSELF)
def test_requests_to_a_server_go_through_the_client(file) -> None:
    """So that sign-in, consent and retries can't be forgotten in one place (C7b)."""
    tree = ast.parse((ROOT / file).read_text(encoding="utf-8"))
    if file == "core/inference/network.py":  # these two read the system's settings and send nothing
        from_urllib = [n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module == "urllib.request"]
        assert [[a.name for a in n.names] for n in from_urllib] == [["getproxies", "proxy_bypass"]]
        tree.body = [n for n in tree.body if n not in from_urllib]
    imported = {a.name for node in ast.walk(tree) if isinstance(node, ast.Import) for a in node.names}
    imported |= {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    assert not {name for name in imported if name.split(".")[0] in ("requests", "httpx", "aiohttp", "urllib3") or name in ("urllib.request", "http.client")}
