"""What went wrong with a request to an external server, in words for the user (external inference plan, §5.8, C5a).

The server's own fields decide first, then the status, then the words of its message.
"""
from __future__ import annotations

import re
import ssl
import time
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import urlsplit

import httpx

from core.inference.connections import InferenceConnection, model_name
from core.inference.locality import Problem
from core.inference.secrets import redact
from core.inference.sse import StreamError, error_of

_LONGEST_DETAIL = 300
_PICK = "Settings → AI & Models"
_TOO_LONG = re.compile(r"context.{0,20}(length|window|size)|n_ctx|max_model_len|prompt is too long|too many tokens", re.IGNORECASE)
# The two numbers in it: vLLM and OpenAI, llama-server, LM Studio, vLLM for ``max_tokens``, Anthropic's models behind a gateway.
_WINDOW = re.compile(r"maximum context length is (\d+)|context size \((\d+) tokens|n_ctx: ?(\d+)|max_model_len=(\d+)|tokens > (\d+) maximum",
                     re.IGNORECASE)
_PROMPT = re.compile(r"\((\d+) in the messages|resulted in (\d+) tokens|at least (\d+) input tokens|request \((\d+) tokens|n_keep: ?(\d+)"
                     r"|(\d+) tokens > ", re.IGNORECASE)
_NO_MODEL = re.compile(r"model.{0,100}(not found|does not exist|is required|not loaded)|no models? (is |are )?loaded|model_not_found|invalid model name",
                       re.IGNORECASE)

_ALL_THOUGHT = {  # what helps when the whole reply was reasoning, by what limited it (CD46)
    "setting": f"Try again, or raise Max reply tokens in {_PICK}.",
    "chat": "Qube keeps replies shorter in a chat like this one. Try again, or ask in a new chat.",
    "window": f"The context window had no room for more. Give the model a larger one in {{label}}, check Context limit in {_PICK}, "
              "or start a new chat.",
}


@dataclass(frozen=True)
class Failure:
    kind: str
    message: str  # for the user
    status: int | None = None
    detail: str = ""  # what the server said
    window: int | None = None  # of a ``ContextOverflow``, when the server names it
    prompt_tokens: int | None = None  # likewise; vLLM only says "at least" one more than its window

    def notice(self, connection: InferenceConnection) -> dict[str, Any]:
        """The ``turn_notice`` payload."""
        return {"kind": "connection_error", "error_kind": self.kind, "status": self.status, "label": connection.label,
                "host": _host(connection), "detail": self.detail, "message": self.message}

    def for_log(self, connection: InferenceConnection) -> str:
        """No URL and no key: neither belongs in a log."""
        status = f" ({self.status})" if self.status else ""
        return f"{connection.label}: {self.kind}{status}{': ' if self.detail else ''}{self.detail}"


class RequestFailed(Exception):
    """A request to a server failed. The only exception that leaves the client."""

    def __init__(self, failure: Failure, *, again: bool = False, retry_after_s: float | None = None,
                 refusal: StreamError | None = None) -> None:
        super().__init__(failure.message)
        self.failure = failure
        self.again = again  # the same request may work a moment later
        self.retry_after_s = retry_after_s  # when the server says so
        self.refusal = refusal  # what the server said, when a field of the request may be why it refused


class ModelNotChosen(RequestFailed):
    """The server needs a model's name, and Qube can't tell which one the user wants. Nothing was sent."""

    def __init__(self, connection: InferenceConnection, choices: int) -> None:
        if choices or connection.server_type != "ollama":  # not every gateway lists its models
            text = f"Choose a model for {connection.label} in {_PICK}, then ask again."
        else:
            text = f"{connection.label} has no chat model yet. Download one in {connection.label}, then ask again."
        super().__init__(Failure("ModelNotChosen", text))


def from_exception(exc: Exception, connection: InferenceConnection, *, opened: bool = False, silence_s: float = 0,
                   tls: ssl.SSLError | None = None) -> Failure:
    """Why a request failed. ``opened``: the server had accepted it. ``silence_s``: how long Qube waits between two pieces.
    ``tls``: the encryption is the reason."""
    label = connection.label
    timed_out = isinstance(exc, httpx.TimeoutException)
    if isinstance(tls, ssl.SSLCertVerificationError):
        return Failure("TlsUntrusted", f"Qube doesn't trust the certificate of {label} ({_host(connection)}). Check the address, or ask "
                                       "whoever runs the server.", detail=type(exc).__name__)
    if tls is not None and not opened:
        return Failure("Unreachable", f"{label} ({_host(connection)}) doesn't answer over https://. Check the address and the port; some servers "
                                      "only take http://.", detail=type(tls).__name__)
    if opened and timed_out:
        return Failure("Stall", f"{label} stopped sending for {silence_s:.0f} s; the reply may be incomplete.")
    if opened:
        return Failure("Incomplete", f"The connection to {label} broke; the reply may be incomplete.", detail=type(exc).__name__)
    if timed_out:
        return Failure("Timeout", f"{label} didn't answer in time. It may be busy, or still loading its model.")
    return Failure("Unreachable", f"Can't reach {label} ({_host(connection)}). Check that it is running.", detail=type(exc).__name__)


def from_problem(problem: Problem, connection: InferenceConnection) -> Failure:
    """Nothing was sent: the address itself is the reason."""
    kind = "NotEncrypted" if problem.kind == "not_encrypted" else "Unreachable"
    return Failure(kind, f"{connection.label}: {problem.message}", detail=problem.kind)


WHERE_KEYS_GO = " Enter it in Settings → AI & Models, under Manage connections."


def no_key(connection: InferenceConnection, problem: str = "") -> Failure:
    """The connection signs in with a key, and there is none, or it can't be read. Nothing was sent."""
    if problem:
        return Failure("NoKey", f"{connection.label}: {problem}")
    missing = f"{connection.auth.env_var} isn't set, and none is stored" if connection.auth.env_var else "none is stored"
    return Failure("NoKey", f"{connection.label} needs a key, but {missing}.{WHERE_KEYS_GO}")


def too_long_alone(connection: InferenceConnection) -> str:
    """For a question that doesn't fit even without the earlier messages. Its sources are never cut then (CD49)."""
    return (f"This question, with what Qube added to answer it, is longer than the model's context window. Give the model a larger one in "
            f"{connection.label}, or ask with less text.")


def may_be_cut(connection: InferenceConnection, tokens: int) -> str:
    return (f"{connection.label} may have cut this prompt to {tokens:,} tokens, so the reply may miss some of it. Give the model a larger "
            f"context window in {connection.label}, or lower Chat history in {_PICK}.")


def other_model(connection: InferenceConnection, answered: str) -> str:
    return (f"{connection.label} answered with {model_name(answered)}, not with {model_name(connection.model)}, which it doesn't seem to have. "
            f"You can choose another model in {_PICK}.")


def unreadable(connection: InferenceConnection) -> Failure:
    return Failure("Unreadable", f"{connection.label} sent a reply that can't be read.")


def from_stream(error: StreamError, connection: InferenceConnection) -> Failure:
    """An error the server sent in place of the rest of the reply."""
    detail = _tidy(error.message)
    return _known(error, None, connection) or Failure("StreamError", f"{connection.label} stopped the reply: {detail}", detail=detail)


def from_end(connection: InferenceConnection, *, text: str, reasoned: bool, finish: str | None, bound: str = "setting") -> Failure | None:
    """What is wrong with a reply that ended by itself, if anything. ``finish``: the server's reason, None without an end.
    ``bound``: what limited the reply's length, one of ``_ALL_THOUGHT``."""
    if finish == "content_filter":
        return Failure("ContentFiltered", f"{connection.label}'s content filter stopped this reply.")
    if not text.strip():
        model = model_name(connection.model) or "The model"
        if reasoned and finish == "length":
            advice = _ALL_THOUGHT[bound].format(label=connection.label)
            return Failure("EmptyAnswer", f"{model} spent the whole reply on thinking and gave no answer. {advice}")
        if reasoned:
            return Failure("EmptyAnswer", f"{model} stopped after thinking and gave no separate answer. The answer may be "
                                          "in the thinking above; if it isn't, try again.")  # CV53
        return Failure("EmptyAnswer", f"{connection.label} returned an empty reply. Try again.")
    if finish is None:  # neither a finish reason nor [DONE] (CV32)
        return Failure("Incomplete", "The reply may be incomplete.")
    return None


def from_response(response: httpx.Response, connection: InferenceConnection) -> Failure:
    """Why the server didn't accept a request."""
    label, status = connection.label, response.status_code
    if 300 <= status < 400:  # not followed: the question would go to an address nobody chose (CV57)
        host = urlsplit(response.headers.get("Location") or "").netloc.rpartition("@")[2]
        where = f"another address ({host})" if host else "another page"
        return Failure("Redirected", f"{label} points Qube to {where} instead of answering ({status}).", status)
    error = _body_error(response)
    detail = _tidy(error.message)
    if status in (401, 403):  # its text can quote a part of the key
        return Failure("AuthRejected", f"{label} rejected the credentials ({status}).", status)
    if status == 429:
        wait = str(response.headers.get("Retry-After") or "")
        when = f"in {wait} s" if wait.isdigit() else "in a moment"
        return Failure("RateLimited", f"{label} is busy. Try again {when}.", status, detail)
    known = _known(error, status, connection)
    if known:
        return known
    said = f": {detail}" if detail else "."
    if status >= 500:
        return Failure("ServerError", f"{label} returned an error ({status}){said}", status, detail)
    return Failure("Refused", f"{label} refused the request ({status}){said}", status, detail)


def refusal_of(response: httpx.Response, failure: Failure) -> StreamError | None:
    """The server's words when a field of the request can be why it refused. LiteLLM may say so with a 500 (CV60)."""
    return _body_error(response) if response.status_code in (400, 422, 500) and failure.kind in ("Refused", "ServerError") else None


def retry_after(response: httpx.Response) -> float | None:
    """The seconds the server asks to wait. It may give a number or a date."""
    said = str(response.headers.get("Retry-After") or "").strip()
    try:
        return float(said) if said.isdigit() else max(0.0, parsedate_to_datetime(said).timestamp() - time.time())
    except (ValueError, OverflowError):
        return None


def _known(error: StreamError, status: int | None, connection: InferenceConnection) -> Failure | None:
    label, detail = connection.label, _tidy(error.message)
    said = f"{error.code} {error.message}"
    if error.code == "content_filter":
        return Failure("ContentFiltered", f"{label}'s content filter blocked this request.", status, detail)
    if _TOO_LONG.search(said):
        return Failure("ContextOverflow", "This is longer than the model's context window. Give the model a larger one in "
                                          f"{label}, lower Context limit in {_PICK}, or start a new chat.", status, detail,
                       error.window or _number(_WINDOW, error.message), error.prompt_tokens or _number(_PROMPT, error.message))
    if _NO_MODEL.search(said):
        what = f"no model named “{model_name(connection.model)}”. Pick another" if connection.model else "no model loaded. Load one there, or pick one"
        return Failure("ModelMissing", f"{label} has {what} in {_PICK}.", status, detail)
    return None


def _number(pattern: re.Pattern[str], message: str) -> int | None:
    found = pattern.search(message)
    return next(int(n) for n in found.groups() if n) if found else None


def _body_error(response: httpx.Response) -> StreamError:
    """OpenAI's shape, vLLM's flat one, or a bare string. A page of a proxy says nothing worth showing."""
    try:
        body = response.json()
    except ValueError:
        return StreamError("")
    if not isinstance(body, dict):
        return StreamError("")
    error = body.get("error") or body
    return error_of(error) if isinstance(error, str) or "message" in error else StreamError(str(body.get("detail") or ""))


def _tidy(message: str) -> str:
    """One line, not too long, with no web address and no key in it."""
    line = re.sub(r"https?://\S+", "…", " ".join(redact(message).split()))
    return line if len(line) <= _LONGEST_DETAIL else line[:_LONGEST_DETAIL].rstrip() + "…"


def _host(connection: InferenceConnection) -> str:
    return urlsplit(connection.base_url).netloc.rpartition("@")[2]
