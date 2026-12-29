"""The client for OpenAI-compatible servers (external inference plan, §5.4, C7a). Its callers see no ``httpx``."""
from __future__ import annotations

import json
import logging
import re
import ssl
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from typing import Any
from urllib.parse import urlsplit

import httpx

from core.inference import certificates, consent, egress, secrets, token_command
from core.inference.connections import ConnectionStore, InferenceConnection
from core.inference.errors import (
    PROXY_MAY_PASS, Failure, RequestFailed, from_exception, from_problem, from_response, no_key, refusal_of, retry_after, unreadable,
    unusable_file, unusable_proxy,
)
from core.inference.locality import check_url, forget, host_of
from core.inference.network import ProxyUnusable, place_of, proxy_for
from core.inference.refusals import adapt, lesson
from core.inference.sse import Usage, usage_of
from core.inference.stream_reader import Pause, StreamReader
from core.inference.transport import Transport, keeps_open
from core.policy import restrictions

logger = logging.getLogger("Qube.LLM")

Timeouts = tuple[float, float]  # to connect, and until the next piece arrives, in seconds
_WRITE_S, _POOL_S = 30.0, 10.0
_WAITS_S = (1.0, 2.0)  # before the second and the third try, unless the server asks for more
_LONGEST_WAIT_S = 20.0
_BUSY = (429, 502, 503, 504)
_COUNTS = {"stream_options": {"include_usage": True}}  # the only field the client adds (CD51)
_MOST_LESSONS = 2  # in one request, each worth another try (CD11)
_MOST_LESSONS_IN_A_TRIAL = 8
_NAMES_COUNTS = re.compile(rb"stream_options|include_usage")


@dataclass(frozen=True)
class Completion:
    text: str
    finish: str  # the server's reason, if it gave one
    usage: Usage | None = None
    reasoning: str = ""  # what came in a field of its own


class InferenceClient:
    """Every request counts as one that carries something of the user's, and needs their consent when the server isn't on
    this computer, unless the caller says ``user_data=False`` (CD13)."""

    def __init__(self) -> None:
        self._transport = Transport()
        self._no_counts: set[InferenceConnection] = set()  # they refuse to count tokens in a stream

    def may_ask(self, connection: InferenceConnection) -> None:
        """Raise when something of the user's may not go to this server: before the keychain and the server are asked."""
        _refuse(connection, connection.base_url)
        consent.check(connection)

    def sign_in(self, connection: InferenceConnection) -> None:
        """Have the connection's key ready, if it needs one. A locked keychain asks the user first, and this waits."""
        _signature(connection, connection.base_url)

    def stream_chat(self, connection: InferenceConnection, payload: dict[str, Any], *, timeouts: Timeouts, model: str = "",
                    user_data: bool = True, trial: dict[str, Any] | None = None, task: str = egress.OTHER) -> StreamReader:
        """Send a chat request now, and read its reply on a thread of its own. ``model``: the name of the one that answers,
        if it is known, for what the server refuses is remembered by it. ``trial``: Test connection's, which begins without
        what is known and gets what is learned. ``task``: what the request is for, for the organisation's record (CD79)."""

        record = egress.Record(connection, task)

        @contextmanager
        def send(pause: Pause) -> Iterator[Iterator[bytes]]:
            with self._reply(connection, connection.chat_url, payload, timeouts, record, pause=pause, streamed=True, user_data=user_data, model=model,
                             trial=trial) as reply:
                yield record.pieces(reply) if record.on else reply.iter_bytes()

        return StreamReader(send, to_the_end=keeps_open(connection), note=record.note if record.on else None)

    def complete(self, connection: InferenceConnection, payload: dict[str, Any], *, timeouts: Timeouts, retry: bool = True,
                 user_data: bool = True, model: str = "", task: str = egress.OTHER) -> Completion:
        """A chat request whose reply comes in one piece."""
        body = self._json(connection, connection.chat_url, payload, timeouts, egress.Record(connection, task), _wait if retry else None, user_data, model)
        try:
            choice = body["choices"][0]
            message, usage = choice["message"], body.get("usage")
            return Completion(str(message.get("content") or ""), str(choice.get("finish_reason") or ""),
                              usage_of(usage) if isinstance(usage, dict) else None,
                              str(message.get("reasoning_content") or message.get("reasoning") or ""))
        except (LookupError, TypeError, AttributeError) as e:
            raise RequestFailed(unreadable(connection)) from e

    def get_json(self, connection: InferenceConnection, url: str, body: dict[str, Any] | None = None, *, timeouts: Timeouts,
                 user_data: bool = True, task: str = egress.SERVER_INFO) -> Any:
        """What one of the server's pages says. With a ``body`` it is a POST. Asked once: somebody waits for it."""
        return self._json(connection, url, body, timeouts, egress.Record(connection, task), None, user_data)

    def _json(self, connection: InferenceConnection, url: str, body: dict[str, Any] | None, timeouts: Timeouts, record: egress.Record,
              pause: Pause | None, user_data: bool, model: str | None = None) -> Any:
        with self._reply(connection, url, body, timeouts, record, pause=pause, user_data=user_data, model=model) as reply:
            text = b"".join(record.pieces(reply))
            try:
                found = json.loads(text)
            except ValueError as e:
                raise RequestFailed(unreadable(connection)) from e
            if record.on and isinstance(found, dict) and isinstance(found.get("usage"), dict):
                record.note(usage_of(found["usage"]))
            return found

    @contextmanager
    def _reply(
        self, connection: InferenceConnection, url: str, body: dict[str, Any] | None, timeouts: Timeouts, record: egress.Record,
        *, pause: Pause | None, user_data: bool, model: str | None = None, streamed: bool = False,
        trial: dict[str, Any] | None = None,
    ) -> Iterator[httpx.Response]:
        """An accepted reply, after more than one try if need be and there is a ``pause`` (CD10). Whatever goes wrong,
        now or while it is read, is a ``RequestFailed``.

        ``model`` is None for the server's pages. A chat request leaves out what the server refused before, and a field
        that it refuses now, or the system message, costs one more try (CD11, CD47)."""
        waits = iter(_WAITS_S if pause else ())
        known = dict(trial) if trial is not None else ConnectionStore().capabilities(connection, model) if model else {}
        most = _MOST_LESSONS if trial is None else _MOST_LESSONS_IN_A_TRIAL
        learned: dict[str, Any] = {}
        lessons = 0
        renewed, asked = False, time.time()
        whole = body
        while True:
            if model is not None:
                body = adapt(whole, {**known, **learned})
            count = streamed and connection not in self._no_counts
            accepted = False
            try:
                with record.kept(), self._one_try(connection, url, {**body, **_COUNTS} if count else body, timeouts, record, streamed, user_data) as reply:
                    accepted = True
                    if learned and trial is not None:
                        trial.update(learned)
                    elif learned:
                        ConnectionStore().learn(connection, model, **learned)
                    yield reply
                    return
            except _CountsRefused:
                self._no_counts.add(connection)
            except _TokenRefused as e:
                if renewed or not token_command.refused(connection, e.token, since=asked):
                    raise e.failed from None
                renewed = True
                logger.info("[LLM] %s; trying again with a new token", e.failed.failure.for_log(connection))
            except RequestFailed as e:
                more = None
                if model is not None and e.refusal and not accepted and lessons < most:
                    more = lesson(e.refusal, body, {**known, **learned})
                if more:
                    logger.info("[LLM] %s; trying again without it", e.failure.for_log(connection))
                    if pause and not pause(0.0, replace(e.failure, kind="UnsupportedParam")):
                        raise
                    learned.update(more)
                    lessons += 1
                    continue
                wait = None if accepted or not e.again else next(waits, None)
                if wait is None:
                    raise
                wait = max(wait, e.retry_after_s or 0.0)
                if wait > _LONGEST_WAIT_S:
                    raise
                logger.info("[LLM] %s; trying again in %.0f s", e.failure.for_log(connection), wait)
                if not pause(wait, e.failure):
                    raise

    @contextmanager
    def _one_try(
        self, connection: InferenceConnection, url: str, body: dict[str, Any] | None, timeouts: Timeouts, record: egress.Record, streamed: bool,
        user_data: bool,
    ) -> Iterator[httpx.Response]:
        _refuse(connection, url)  # before each request: a name can lead elsewhere meanwhile
        if user_data:
            consent.check(connection)
        proxy = _proxy(connection)
        through = place_of(proxy) if proxy else ""
        connect_s, silence_s = timeouts
        opened = False
        headers = _signature(connection, url)
        sent: dict[str, Any] = {"headers": headers}
        if body is not None:
            sent = {"content": encode(body), "headers": {"Content-Type": "application/json", **headers}}
        try:
            with (
                self._transport.client(connection, proxy) as http,
                nullcontext(record.begin(body, sent.get("content", b""), streamed=streamed)),  # the next line sends it
                http.stream(
                    "GET" if body is None else "POST", url, **sent,
                    timeout=httpx.Timeout(silence_s, connect=connect_s, write=_WRITE_S, pool=_POOL_S),
                ) as reply,
            ):
                record.answered(reply)
                if not reply.is_success:
                    said = reply.read()  # what the server says, before the connection closes
                    if reply.status_code in (400, 422) and body and "stream_options" in body and _NAMES_COUNTS.search(said):
                        raise _CountsRefused
                    failure = from_response(reply, connection, proxy=through)
                    failed = RequestFailed(
                        failure, again=reply.status_code in _BUSY, retry_after_s=retry_after(reply), refusal=refusal_of(reply, failure)
                    )
                    if failure.kind == "AuthRejected" and reply.status_code == 401 and connection.auth.type == "token_command" and headers:
                        raise _TokenRefused(failed, headers["Authorization"].removeprefix("Bearer "))
                    raise failed
                opened = streamed
                yield reply
        except certificates.FileUnusable as e:  # nothing was sent
            raise RequestFailed(unusable_file(connection, e)) from None
        except (httpx.HTTPError, httpx.InvalidURL) as e:
            forget(host_of(url))
            failure = from_exception(e, connection, opened=opened, silence_s=silence_s, tls=_tls_error(e), proxy=through)
            raise RequestFailed(failure, again=_may_pass(e, connection)) from e


def _refuse(connection: InferenceConnection, url: str) -> None:
    if connection.is_none:
        raise RequestFailed(Failure("NotAllowed", f"Nothing was sent. {ConnectionStore().why_none()}"))
    not_allowed = restrictions.why_not(own=connection.own, url=connection.base_url)
    if not_allowed:
        raise RequestFailed(Failure("NotAllowed", f"Nothing was sent to {connection.label}. {not_allowed}"))
    problem = check_url(url)
    if problem and problem.refused:
        raise RequestFailed(from_problem(problem, connection), again=problem.kind == "not_found")


def _proxy(connection: InferenceConnection) -> str | None:
    """The one on the way to the server. Never to this computer, whatever the environment or the connection says (Q8)."""
    if connection.on_this_computer:
        return None
    try:
        return proxy_for(connection.base_url, connection.proxy)
    except ProxyUnusable as e:
        raise RequestFailed(unusable_proxy(connection, e.socks_at)) from None


def _signature(connection: InferenceConnection, url: str) -> dict[str, str]:
    """The header that signs a request in. The key is for the connection's own server and no other."""
    auth = connection.auth
    if auth.type == "none" or urlsplit(url)[:2] != urlsplit(connection.base_url)[:2]:
        return {}
    if auth.type == "token_command":
        try:
            return {"Authorization": f"Bearer {token_command.token(connection)}"}
        except token_command.CommandProblem as e:
            raise RequestFailed(no_key(connection, str(e))) from None
    try:
        key = secrets.resolve(connection.id, env_var=auth.env_var)
    except secrets.KeyProblem as e:
        raise RequestFailed(no_key(connection, str(e))) from None
    if not key:
        raise RequestFailed(no_key(connection))
    return {"Authorization": f"Bearer {key}"} if auth.type == "bearer" else {auth.header: key}


class _TokenRefused(Exception):
    """The server doesn't take a token that a command printed earlier. Another one may do (CD24)."""

    def __init__(self, failed: RequestFailed, token: str) -> None:
        super().__init__()
        self.failed, self.token = failed, token


class _CountsRefused(Exception):
    """The server doesn't know ``stream_options``."""

    failure = Failure("UnsupportedParam", "")


def _may_pass(exc: Exception, connection: InferenceConnection) -> bool:
    """Whether a failed connection may work a moment later.

    Not when nothing listens on this computer (CD43), when the server is at work or can't be reached at all (both have
    taken their time already), when its certificate isn't trusted, or when it wants one from Qube.
    """
    if isinstance(exc, httpx.ProxyError):
        return str(exc)[:3] in PROXY_MAY_PASS
    if isinstance(exc, httpx.ConnectError):
        return not connection.on_this_computer and _tls_error(exc) is None
    if certificates.wants_client(_tls_error(exc)):  # with TLS 1.3 it says so only when the reply is read
        return False
    return isinstance(exc, (httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError))


def _tls_error(exc: BaseException | None) -> ssl.SSLError | None:
    """The trouble with the encryption behind an error, if that is what it is about."""
    while exc is not None and not isinstance(exc, ssl.SSLError):
        exc = exc.__cause__ or exc.__context__
    return exc


def _wait(seconds: float, _failure: Failure) -> bool:
    time.sleep(seconds)
    return True


def encode(payload: dict[str, Any]) -> bytes:
    """As ``requests`` does it. ``httpx`` can't send half an emoji, which a cut text can end in (CV55)."""
    return json.dumps(payload).encode()


inference_client = InferenceClient()  # one for all threads
