"""The client for OpenAI-compatible servers (external inference plan, §5.4, C7a). Its callers see no ``httpx``."""
from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import httpx

from core.inference.connections import InferenceConnection
from core.inference.errors import RequestFailed, from_exception, from_response
from core.inference.stream_reader import StreamReader
from core.inference.transport import Transport

_WRITE_S, _POOL_S = 30.0, 10.0


class InferenceClient:
    def __init__(self) -> None:
        self._transport = Transport()

    def stream_chat(self, connection: InferenceConnection, payload: dict[str, Any], *, timeouts: tuple[float, float]) -> StreamReader:
        """Send a chat request now, and read its reply. ``timeouts``: to connect, and between two pieces, in seconds."""
        return StreamReader(lambda: self._reply(connection, payload, timeouts))

    @contextmanager
    def _reply(self, connection: InferenceConnection, payload: dict[str, Any], timeouts: tuple[float, float]) -> Iterator[Iterator[bytes]]:
        """The pieces of an accepted reply. Whatever goes wrong, now or while they are read, is a ``RequestFailed``."""
        connect_s, silence_s = timeouts
        opened = False
        try:
            with (
                self._transport.client(connection) as http,
                http.stream(
                    "POST", connection.chat_url, content=encode(payload), headers={"Content-Type": "application/json"},
                    timeout=httpx.Timeout(silence_s, connect=connect_s, write=_WRITE_S, pool=_POOL_S),
                ) as reply,
            ):
                if not reply.is_success:
                    reply.read()  # what the server says, before the connection closes
                    raise RequestFailed(from_response(reply, connection))
                opened = True
                yield reply.iter_bytes()
        except (httpx.HTTPError, httpx.InvalidURL) as e:
            raise RequestFailed(from_exception(e, connection, opened=opened, silence_s=silence_s)) from e


def encode(payload: dict[str, Any]) -> bytes:
    """As ``requests`` does it. ``httpx`` can't send half an emoji, which a cut text can end in (CV55)."""
    return json.dumps(payload).encode()


inference_client = InferenceClient()  # one for all threads
