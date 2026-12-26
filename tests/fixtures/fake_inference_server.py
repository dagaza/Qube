"""A scripted OpenAI-compatible server for tests of external inference (external inference plan, C1a).

    with FakeInferenceServer() as server:
        server.reply = stream(text("Hello"), finish())
        ...  # point the client at server.chat_url
        server.requests[-1].body  # what the client sent

A reply is a function of the handler and the request's body; ``stream``, ``completion`` and ``error`` make them.
``server.replies`` are used first, one each, then ``server.reply`` answers everything. The server's own checks (key,
model, alternation, context, parameters) come before either. Streams go out chunked, as real servers send them:
``requests`` holds back unchunked text until 512 bytes have come, which looks like a client that shows nothing.
"""
from __future__ import annotations

import json
import socket
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

HINT_PREFIX = "[qube:ctx:"  # Qube's one-token request that makes a local server drop another chat's cache
EVENT_STREAM = "text/event-stream"  # without a charset, as Ollama and llama-server send it


@dataclass(frozen=True)
class Request:
    method: str
    path: str
    headers: dict[str, str]
    body: dict[str, Any] = field(default_factory=dict)

    @property
    def is_hint(self) -> bool:
        messages = self.body.get("messages") or [{}]
        return str(messages[-1].get("content") or "").startswith(HINT_PREFIX)


# ---------------------------------------------------------------- what a stream is made of


@dataclass(frozen=True)
class Pause:
    """The server says nothing for a while. It ends early when the server closes, so no test waits for it."""

    seconds: float


def chunk(finish_reason: str | None = None, **delta: Any) -> dict[str, Any]:
    return {
        "id": "chatcmpl-test", "object": "chat.completion.chunk", "created": 0, "model": "test-model",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    }


def text(content: str | None) -> dict[str, Any]:
    return chunk(content=content)


def reasoning(content: str, *, name: str = "reasoning_content") -> dict[str, Any]:
    """Reasoning in a field of its own: ``reasoning_content`` (vLLM, llama-server), ``reasoning`` (Ollama)."""
    return chunk(**{name: content})


def finish(reason: str = "stop") -> dict[str, Any]:
    return chunk(finish_reason=reason)


def usage(prompt_tokens: int, completion_tokens: int = 1) -> dict[str, Any]:
    """The last chunk with ``stream_options.include_usage``: no choices."""
    return {"choices": [], "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                                     "total_tokens": prompt_tokens + completion_tokens}}


def error_event(message: str, code: Any = None) -> dict[str, Any]:
    """An error after the stream began: the status was already 200."""
    return {"error": {"message": message, "type": "server_error", "param": None, "code": code}}


# ---------------------------------------------------------------- replies

Reply = Callable[["_Handler", dict[str, Any]], None]


def stream(*items: Any, prefix: str = "data: ", content_type: str = EVENT_STREAM, end: str = "done",
           first_token_after: float = 0.0, gap: float = 0.0) -> Reply:
    """A streamed reply. ``items`` are chunks, raw data (``str``), whole raw lines (``bytes``) and ``Pause``s.

    ``end``: ``done`` sends ``[DONE]``; ``clean`` closes properly without it; ``dropped`` breaks the connection.
    ``first_token_after`` is a wait before even the headers, as while a server reads a long prompt.
    """
    if end not in ("done", "clean", "dropped"):
        raise ValueError(f"unknown end: {end!r}")

    def reply(handler: _Handler, _body: dict[str, Any]) -> None:
        handler.pause(first_token_after)
        handler.start_stream(content_type)
        for item in items:
            if isinstance(item, Pause):
                handler.pause(item.seconds)
            elif isinstance(item, bytes):
                handler.send_chunk(item)
            else:
                data = item if isinstance(item, str) else json.dumps(item, ensure_ascii=False)
                handler.send_chunk(f"{prefix}{data}\n\n".encode())
                handler.pause(gap)
        if end == "done":
            handler.send_chunk(f"{prefix}[DONE]\n\n".encode())
        if end == "dropped":
            handler.connection.shutdown(socket.SHUT_RDWR)
        else:
            handler.end_stream()

    return reply


def completion(content: str | None, *, finish_reason: str = "stop", prompt_tokens: int = 10, **message: Any) -> Reply:
    """A reply that isn't streamed. A reasoning model that ran out of budget sends ``content=None``."""

    def reply(handler: _Handler, _body: dict[str, Any]) -> None:
        handler.send_json(200, {
            "id": "chatcmpl-test", "object": "chat.completion", "created": 0, "model": "test-model",
            "choices": [{"index": 0, "finish_reason": finish_reason,
                         "message": {"role": "assistant", "content": content, **message}}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 1, "total_tokens": prompt_tokens + 1},
        })

    return reply


def error(status: int, message: str = "Something went wrong.", *, shape: str = "openai", type: str = "invalid_request_error",
          param: str | None = None, code: Any = None, retry_after: int | None = None) -> Reply:
    """An HTTP error. ``shape``: ``openai`` (also Ollama's ``/v1``), ``vllm`` (flat), ``ollama`` (a bare string), ``html``."""
    bodies: dict[str, Any] = {
        "openai": {"error": {"message": message, "type": type, "param": param, "code": code}},
        "vllm": {"object": "error", "message": message, "type": type, "param": param, "code": status},
        "ollama": {"error": message},
        "html": f"<html><body><h1>{status}</h1>{message}</body></html>",  # a proxy in front of the server
    }
    body = bodies[shape]
    headers = {} if retry_after is None else {"Retry-After": str(retry_after)}
    return lambda handler, _body: handler.send_json(status, body, headers)


def model_list(*ids: str, **fields: Any) -> dict[str, Any]:
    """``/v1/models``. Without ids it is Ollama's ``data: null``."""
    return {"object": "list", "data": [{"id": i, "object": "model", **fields} for i in ids] or None}


# ---------------------------------------------------------------- the server


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    fake: FakeInferenceServer

    def setup(self) -> None:
        self.timeout = self.fake.idle_s
        with self.fake._lock:
            self.fake.connections += 1
        super().setup()

    def log_message(self, *_args: Any) -> None:
        pass

    def do_GET(self) -> None:
        self.fake._record(Request("GET", self.path, dict(self.headers)))
        if not self._authorised():
            return
        found = self.fake.pages.get(self.path)
        if found is None:
            self.send_json(404, {"error": {"message": f"no page {self.path}"}})
        elif callable(found):
            self._run(found, {})
        else:
            self.send_json(200, found)

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        request = Request("POST", self.path, dict(self.headers), body)
        self.fake._record(request)
        if not self._authorised():
            return
        if self.path == "/api/show":
            found = self.fake.show.get(body.get("model"))
            self._run(error(404, "model not found") if found is None else lambda h, _b: h.send_json(200, found), body)
            return
        if callable(self.fake.pages.get(self.path)):
            self._run(self.fake.pages[self.path], body)
            return
        refusal = self.fake._refusal(body)
        if refusal is not None:
            self._run(refusal, body)
        elif request.is_hint:
            self.pause(self.fake.hint_delay)
            self._run(completion("ok"), body)
        else:
            self._run(self.fake._next_reply(), body)

    def _authorised(self) -> bool:
        key = self.fake.api_key
        name = self.fake.key_header
        if key is None or self.headers.get(name) == (f"Bearer {key}" if name == "Authorization" else key):
            return True
        self._run(error(401, "Incorrect API key provided.", code="invalid_api_key"), {})
        return False

    def _run(self, reply: Reply, body: dict[str, Any]) -> None:
        self.close_connection = self.fake.idle_s is None
        try:
            reply(self, body)
        except OSError:
            self.close_connection = True  # the client left

    def pause(self, seconds: float) -> None:
        if seconds > 0:
            self.fake._closing.wait(seconds)

    def send_json(self, status: int, body: Any, headers: dict[str, str] | None = None) -> None:
        html = isinstance(body, str)
        data = body.encode() if html else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/html" if html else "application/json")
        self.send_header("Content-Length", str(len(data)))
        self._say_when_closing()
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(data)

    def start_stream(self, content_type: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Transfer-Encoding", "chunked")
        self._say_when_closing()
        self.end_headers()
        self.wfile.flush()

    def _say_when_closing(self) -> None:
        if self.fake.idle_s is None:
            self.send_header("Connection", "close")  # told, or a client reuses a dying connection

    def send_chunk(self, data: bytes) -> None:
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
        self.wfile.flush()

    def end_stream(self) -> None:
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()


class FakeInferenceServer:
    """One server on a free port of this computer, in threads of its own."""

    def __init__(self) -> None:
        self._closing = threading.Event()
        self._lock = threading.Lock()
        self.reset()
        handler = type("Handler", (_Handler,), {"fake": self})
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self._server.daemon_threads = True
        self._server.block_on_close = False
        self.port = int(self._server.server_port)
        self.base_url = f"http://127.0.0.1:{self.port}/v1"
        self.chat_url = f"{self.base_url}/chat/completions"

    def reset(self) -> None:
        """Back to a server that answers anything with one sentence, and has seen nothing."""
        self.reply: Reply = stream(text("Hello there."), finish())
        self.replies: deque[Reply] = deque()
        self.pages: dict[str, Any] = {"/v1/models": model_list("test-model")}  # path -> JSON, or a reply
        self.show: dict[Any, Any] = {}  # model -> what Ollama's /api/show says about it
        self.api_key: str | None = None  # refuse a request without it
        self.key_header = "Authorization"  # there as a bearer token, in any other header alone
        self.model_required = False
        self.strict_alternation = False
        self.context_tokens: int | None = None  # refuse a prompt (4 characters a token) plus max_tokens above it
        self.rejected_params: tuple[str, ...] = ()
        self.hint_delay = 0.0
        self.idle_s: float | None = None  # keep a connection open, and close it after so long without a request
        self.connections = 0
        self._requests: list[Request] = []

    def __enter__(self) -> FakeInferenceServer:
        threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self._closing.set()
        self._server.shutdown()
        self._server.server_close()

    def _record(self, request: Request) -> None:
        with self._lock:
            self._requests.append(request)

    @property
    def requests(self) -> list[Request]:
        """The chat requests so far, without Qube's cache hints."""
        with self._lock:
            return [r for r in self._requests if r.path.endswith("/chat/completions") and not r.is_hint]

    @property
    def hints(self) -> list[Request]:
        with self._lock:
            return [r for r in self._requests if r.is_hint]

    @property
    def shown(self) -> list[Any]:
        """The models that Ollama's /api/show was asked about."""
        with self._lock:
            return [r.body.get("model") for r in self._requests if r.path == "/api/show"]

    @property
    def page_requests(self) -> list[Request]:
        with self._lock:
            return [r for r in self._requests if r.method == "GET"]

    def wait_for_requests(self, count: int, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout
        while len(self.requests) < count:
            if time.monotonic() > deadline:
                return False
            time.sleep(0.005)
        return True

    def _next_reply(self) -> Reply:
        with self._lock:
            return self.replies.popleft() if self.replies else self.reply

    def _refusal(self, body: dict[str, Any]) -> Reply | None:
        if self.model_required and not body.get("model"):
            return error(400, "model is required")  # Ollama 0.20.2's words
        for name in self.rejected_params:
            if name in body:
                return error(400, f"Unsupported parameter: '{name}'.", param=name, code="unsupported_parameter")
        messages = body.get("messages") or []
        if self.strict_alternation and not _alternates(messages):
            return error(400, "Conversation roles must alternate user/assistant/user/assistant/...", type="BadRequestError")
        if self.context_tokens is not None:
            prompt = sum(len(str(m.get("content") or "")) for m in messages) // 4
            asked = prompt + int(body.get("max_tokens") or 0)
            if asked > self.context_tokens:
                return error(400, f"This model's maximum context length is {self.context_tokens} tokens. However, you requested "
                                  f"{asked} tokens ({prompt} in the messages).", param="messages", code="context_length_exceeded")
        return None


def _alternates(messages: list[dict[str, Any]]) -> bool:
    """What strict templates (Mistral, Gemma) ask for: at most one leading system message, then user first, in turns."""
    roles = [m.get("role") for m in messages]
    if roles[:1] == ["system"]:
        roles = roles[1:]
    return bool(roles) and all(role == ("user", "assistant")[i % 2] for i, role in enumerate(roles))
