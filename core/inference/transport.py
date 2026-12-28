"""One ``httpx.Client`` per connection, shared by all threads (external inference plan, §5.4, CD9, C7a)."""
from __future__ import annotations

import logging
import ssl
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import httpx

from core.__version__ import __version__
from core.inference import certificates
from core.inference.connections import InferenceConnection

# httpx writes every request's whole address into the log, and an address can hold more than a host.
for _name in ("httpx", "httpcore"):
    logging.getLogger(_name).setLevel(logging.WARNING)

_KEPT_S = 3.0  # without use; vLLM and llama-server close after 5 s, and a request must not meet that (CV56)


@dataclass
class _Shared:
    made_for: tuple[object, ...] = field(repr=False)  # with the proxy, which can hold a password
    client: httpx.Client
    users: int = 0
    replaced: bool = False


@dataclass
class Transport:
    _clients: dict[str, _Shared] = field(default_factory=dict)  # by the connection's id
    _lock: threading.Lock = field(default_factory=threading.Lock)

    @contextmanager
    def client(self, connection: InferenceConnection, proxy: str | None) -> Iterator[httpx.Client]:
        """The connection's client, which goes through ``proxy``. One that was replaced meanwhile closes when its last user is done.

        Raises ``certificates.FileUnusable``."""
        files = connection.ca_file, connection.client_cert_file, connection.client_key_file
        made_for = (connection.base_url, proxy, *((file, certificates.version_of(file)) for file in files))
        with self._lock:
            shared = self._clients.get(connection.id)
            if shared is None or shared.made_for != made_for:
                new = _Shared(made_for, _new_client(connection, proxy))
                if shared is not None:
                    shared.replaced = True
                    self._close_if_done(shared)
                shared = self._clients[connection.id] = new
            shared.users += 1
        try:
            yield shared.client
        finally:
            with self._lock:
                shared.users -= 1
                self._close_if_done(shared)

    @staticmethod
    def _close_if_done(shared: _Shared) -> None:
        if shared.replaced and not shared.users:
            shared.client.close()


def keeps_open(connection: InferenceConnection) -> bool:
    """A server elsewhere costs a handshake for each connection. On this computer nothing is gained (CD9)."""
    return not connection.on_this_computer


def _new_client(connection: InferenceConnection, proxy: str | None) -> httpx.Client:
    if connection.base_url.lower().startswith("https://"):
        checks = certificates.context(connection.ca_file)
        if connection.client_cert_file:
            certificates.show_client(checks, connection.client_cert_file, connection.client_key_file)
    else:  # there is nothing to check; an empty context trusts no one
        checks = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    through = None
    if proxy:  # one with encryption has a context of its own: the client certificate is for the server
        encrypted = proxy.lower().startswith("https://")
        through = httpx.Proxy(proxy, ssl_context=certificates.context(connection.ca_file) if encrypted else None)
    return httpx.Client(
        trust_env=False,  # which proxy it is, if any, was decided before (CV77)
        proxy=through,
        verify=checks,
        headers={"User-Agent": f"Qube/{__version__}"} | ({} if keeps_open(connection) else {"Connection": "close"}),
        limits=httpx.Limits(keepalive_expiry=_KEPT_S),
        follow_redirects=False,  # a question must not go on to another address (CV57)
    )
