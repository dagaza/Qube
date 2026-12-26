"""The client for OpenAI-compatible servers (external inference plan, §5.4, C7a). Its callers see no ``httpx``."""
from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import httpx

from core.inference.connections import InferenceConnection
from core.inference.errors import RequestFailed, from_exception, from_response, unreadable
from core.inference.stream_reader import StreamReader
from core.inference.transport import Transport

Timeouts = tuple[float, float]  # to connect, and until the next piece arrives, in seconds
_WRITE_S, _POOL_S = 30.0, 10.0


@dataclass(frozen=True)
class Completion:
    text: str
    finish: str  # the server's reason, if it gave one


class InferenceClient:
    def __init__(self) -> None:
        self._transport = Transport()

    def stream_chat(self, connection: InferenceConnection, payload: dict[str, Any], *, timeouts: Timeouts) -> StreamReader:
        """Send a chat request now, and read its reply on a thread of its own."""

        @contextmanager
        def send() -> Iterator[Iterator[bytes]]:
            with self._reply(connection, connection.chat_url, payload, timeouts, streamed=True) as reply:
                yield reply.iter_bytes()

        return StreamReader(send)

    def complete(self, connection: InferenceConnection, payload: dict[str, Any], *, timeouts: Timeouts) -> Completion:
        """A chat request whose reply comes in one piece."""
        body = self.get_json(connection, connection.chat_url, payload, timeouts=timeouts)
        try:
            choice = body["choices"][0]
            return Completion(str(choice["message"].get("content") or ""), str(choice.get("finish_reason") or ""))
        except (LookupError, TypeError, AttributeError) as e:
            raise RequestFailed(unreadable(connection)) from e

    def get_json(self, connection: InferenceConnection, url: str, body: dict[str, Any] | None = None, *, timeouts: Timeouts) -> Any:
        """What one of the server's pages says. With a ``body`` it is a POST."""
        with self._reply(connection, url, body, timeouts) as reply:
            text = reply.read()
        try:
            return json.loads(text)
        except ValueError as e:
            raise RequestFailed(unreadable(connection)) from e

    @contextmanager
    def _reply(
        self, connection: InferenceConnection, url: str, body: dict[str, Any] | None, timeouts: Timeouts, *, streamed: bool = False
    ) -> Iterator[httpx.Response]:
        """An accepted reply. Whatever goes wrong, now or while it is read, is a ``RequestFailed``."""
        connect_s, silence_s = timeouts
        opened = False
        sent = {} if body is None else {"content": encode(body), "headers": {"Content-Type": "application/json"}}
        try:
            with (
                self._transport.client(connection) as http,
                http.stream(
                    "GET" if body is None else "POST", url, **sent,
                    timeout=httpx.Timeout(silence_s, connect=connect_s, write=_WRITE_S, pool=_POOL_S),
                ) as reply,
            ):
                if not reply.is_success:
                    reply.read()  # what the server says, before the connection closes
                    raise RequestFailed(from_response(reply, connection))
                opened = streamed
                yield reply
        except (httpx.HTTPError, httpx.InvalidURL) as e:
            raise RequestFailed(from_exception(e, connection, opened=opened, silence_s=silence_s)) from e


def encode(payload: dict[str, Any]) -> bytes:
    """As ``requests`` does it. ``httpx`` can't send half an emoji, which a cut text can end in (CV55)."""
    return json.dumps(payload).encode()


inference_client = InferenceClient()  # one for all threads
