"""The connection report: what somebody who helps the user needs to know (external inference plan, §5.14, C12d).

The user copies it and decides who gets it. It names the server and the model. It never has a key, the header or the
variable for one, the connection's own name, anything the user or the model wrote, or anything the server said in words
of its own, for those can quote the others. So it has only numbers, and kinds that Qube has a name for.
"""
from __future__ import annotations

import os
import platform
import time
from collections.abc import Iterator
from typing import Any
from urllib.parse import urlsplit

from core import policy
from core.__version__ import __version__
from core.inference import secrets, telemetry
from core.inference.capabilities import follows_model_defaults
from core.inference.connection_check import STEPS, TYPES, ConnectionCheck, reason_of
from core.inference.connections import ConnectionStore, InferenceConnection, model_name
from core.inference.errors import Failure
from core.inference.locality import Locality, host_of, known
from core.inference.network import NO_PROXY
from core.inference.refusals import FIELDS
from core.inference.thinking import STAYS, SWITCHES, thinks_by_itself
from core.policy import restrictions, sources

_ERRORS = 10
_LONGEST_NAME = 120
_PLACES = {Locality.THIS_COMPUTER: "this computer", Locality.PRIVATE: "a private network", Locality.INTERNET: "the internet", Locality.UNKNOWN: "its name isn't found"}


def connection_report(connection: InferenceConnection, *, check: ConnectionCheck | None = None, window: int | None = None,
                      failure: Failure | None = None) -> str:
    """The report, from what is known already: it asks neither the server nor the keychain, nor looks a name up.

    ``check``: a test of this connection. ``window``: what the server said since. ``failure``: why it can't be asked now.
    """
    store = ConnectionStore()
    turns = telemetry.turns(connection)
    model = connection.model or (check.model if check else "") or (turns[-1]["model"] if turns else "")
    saved = store.find(connection.id)
    same = saved is not None and saved.base_url == connection.base_url
    facts = store.capabilities(connection, model_name(model)) if same else {}
    if check and check.model == model_name(model):
        facts, window = facts | check.facts, window or check.told
    lines = [f"Qube connection report, {_when(time.time())}", f"Qube {__version__} on {platform.system() or 'an unknown system'}", *_policy(), ""]
    for title, part in (
        ("Server", _server(store.typed(connection), connection, check, failure)), ("Model", _model(connection, model, facts, window)),
        ("Last test", _test(check, model)), ("Chats since Qube started", _chats(connection)), ("Last errors in chats", _errors(turns)),
    ):
        lines += [title, *(f"  {line}" for line in part), ""]
    return secrets.redact("\n".join(lines).rstrip() + "\n")


def _policy() -> Iterator[str]:
    """Whether an organisation's policy counts. Its problems name a key, never what it holds; nor is the organisation named."""
    now = policy.state()
    if now.channel:
        said = "; ".join(now.problems[:_ERRORS])
        yield f"Policy: from the {sources.CHANNELS.get(now.channel, 'computer')}, {f'not used. {said}' if said else 'used'}"
    if restrictions.wanted():
        yield f"Restrictions of the policy: {'not enforced without a Team license' if restrictions.lacks_license() else 'enforced'}"
    if now.ignored:
        yield f"Keys of the policy that this version doesn't know: {', '.join(now.ignored[:_ERRORS])}"


def _by(connection: InferenceConnection) -> str:
    return "the policy" if connection.managed else "the user"


def _server(typed: InferenceConnection, connection: InferenceConnection, check: ConnectionCheck | None, failure: Failure | None) -> Iterator[str]:
    kind = check.connection.server_type if check and typed.server_type == "auto" else typed.server_type
    if connection.managed:
        yield "Set up by: the policy"
    yield f"Type: {TYPES.get(kind, 'not known yet')}{' (detected)' if connection.server_type == 'auto' and kind in TYPES else ''}"
    if check and check.version:
        yield f"Version: {check.version}"
    parts = urlsplit(connection.base_url)
    yield (f"Address: {parts.scheme}, {_name(host_of(connection.base_url))}, port {parts.port or {'https': 443}.get(parts.scheme, 80)}, "
           f"{'path /v1' if parts.path == '/v1' else 'a path of its own'}")  # a path can hold an account's id
    place = known(host_of(connection.base_url))
    yield f"Place: {_PLACES.get(place, 'not known yet')}"
    auth = connection.auth
    if auth.type == "none":
        yield "Sign-in: none"
    elif auth.type == "token_command":
        yield "Sign-in: a token from a command"  # its words can name an account
    else:
        where = [f"environment variable ({'set' if os.environ.get(auth.env_var) else 'not set'})"] if auth.env_var else []
        where += [f"stored ({at})"] if (at := secrets.where(connection.id)) else []
        yield f"Sign-in: API key{' in a custom header' if auth.type == 'header' else ''}, {', '.join(where) or 'not stored'}"
    if connection.ca_file:
        yield "Certificates: the system's, and a file"  # its path can hold a name
    if connection.client_cert_file:
        yield f"Client certificate: {'with a key file' if connection.client_key_file else 'one file'}"
    if connection.proxy:
        yield f"Proxy: {'none' if connection.proxy == NO_PROXY else f'one that {_by(connection)} chose'}"
    if failure:
        yield f"Now: {reason_of(failure)}"


def _model(connection: InferenceConnection, model: str, facts: dict[str, Any], window: int | None) -> Iterator[str]:
    name = _name(model_name(model)) or "not known"
    yield f"Model: {name}{'' if connection.model else ' (the user chose none)'}"
    if connection.helper_model:
        yield f"Model for background jobs: {_name(model_name(connection.helper_model))}"
    windows = (("from the server", window), (f"set by {_by(connection)}", connection.context_tokens),
               ("learned when a chat got too long", facts.get("context_tokens")))
    yield f"Context window: {', '.join(f'{_whole(w)} tokens ({source})' for source, w in windows if _whole(w)) or 'not known'}"
    yield f"Sampling: {'the settings of the model' if follows_model_defaults(connection) else 'the settings in Qube'} ({connection.sampling_mode})"
    limits = [f"{name} {value:g} s" for name, value in (("connection", connection.connect_timeout_s), ("silence", connection.stall_timeout_s),
                                                       ("whole reply", connection.wall_timeout_s)) if value]
    if limits:
        yield f"Longest waits set by {_by(connection)}: {', '.join(limits)}"
    if thinks_by_itself(facts) in ("marked", "unmarked"):
        off = facts.get("thinking_off")
        yield (f"Thinks before it answers: yes, {facts['thinks']}"
               + (f"; switched off with {off}" if off in tuple(SWITCHES) else "; can't be switched off" if off == STAYS else ""))
    if facts.get("thinks_when_asked") is True:
        yield "Thinks before it answers: only when asked"
    if facts.get("circles") is True:
        yield "Was seen to think in circles: yes"
    refused = facts.get("refused")
    if isinstance(refused, dict) and (fields := [_refused(n, refused[n]) for n in FIELDS if refused.get(n)]):
        yield f"Refuses: {', '.join(fields)}"
    if facts.get("no_system") is True:
        yield "Refuses: a system message"


def _refused(name: str, values: Any) -> str:
    numbers = [f"{v:g}" for v in values if type(v) in (int, float)] if isinstance(values, list) else []
    return f"{name} ({' and '.join(numbers)})" if numbers else name


def _test(check: ConnectionCheck | None, model: str) -> Iterator[str]:
    if check is None:
        yield "None since Qube started, or the connection was changed since."
        return
    yield f"{_when(check.at)}: {'passed' if check.works else 'failed'}"
    if check.model and check.model != model_name(model):
        yield f"With another model: {_name(check.model)}"
    for name in STEPS:
        if step := check.steps.get(name):
            yield f"{name}: {step.state}{f' ({step.reason})' if step.reason else ''}"
    if check.first_word_s is not None:
        yield f"First word after: {check.first_word_s:.1f} s"
    if check.models is not None:
        yield f"Models listed: {len(check.models)}, of which {sum(m.is_chat for m in check.models)} for chats"


def _chats(connection: InferenceConnection) -> Iterator[str]:
    so_far = telemetry.summary(connection)
    if not so_far["turns"]:
        yield "None."
        return
    yield f"Turns counted: {so_far['turns']}, of which {so_far['stopped']} stopped by the user"
    for text, share in (("Answered", so_far["success_rate"]), ("Without an answer", so_far["empty_answer_rate"]), ("Prompt from the server's cache", so_far["cached_share"])):
        if share is not None:
            yield f"{text}: {share:.0%}"
    if so_far["ttft_ms_p50"] is not None:
        yield f"First word after: {so_far['ttft_ms_p50'] / 1000:.1f} s for half of them, {so_far['ttft_ms_p95'] / 1000:.1f} s for 95%"
    if so_far["errors"]:
        yield f"Errors: {', '.join(f'{kind} {count}' for kind, count in so_far['errors'].items())}"


def _errors(turns: list[dict[str, Any]]) -> Iterator[str]:
    failed = [t for t in turns if t["error_kind"]][-_ERRORS:]
    for turn in reversed(failed):
        yield f"{_when(turn['at'])}  {turn['error_kind']}{f' {status}' if (status := turn['status']) else ''}"
    if not failed:
        yield "None."


def _when(at: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(at))


def _whole(value: Any) -> str:
    return f"{value:,}" if type(value) is int and value > 0 else ""


def _name(text: str) -> str:
    """A name on one line: the settings file can hold anything."""
    text = " ".join("".join(c if c.isprintable() else " " for c in text).split())
    return text if len(text) <= _LONGEST_NAME else f"{text[:_LONGEST_NAME]}…"
