"""Test connection: what works between Qube and a server, step by step (external inference plan, §5.14, C12a).

It sends fixed text and nothing of the user's, so it needs no consent (CD13). The connection needn't be saved: what the
test finds out is in its result, and ``keep`` saves it. It can take minutes when a server has to load its model first, so
never on the UI thread.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

from core import app_settings
from core.inference import egress
from core.inference.capabilities import defaults_for, follows_model_defaults
from core.inference.client import inference_client
from core.inference.connections import ConnectionStore, InferenceConnection, model_name
from core.inference.discovery import NO_LIST, ListedModel, Loaded, identify, list_models, only_choice, version_of, what_is_loaded
from core.inference.errors import WHERE_KEYS_GO, Failure, RequestFailed, from_end, from_stream
from core.inference.locality import Locality, check_url, classify, host_of
from core.inference.reasoning import WasReasoning, separate
from core.inference.request_builder import chat_request
from core.inference.sse import Content, Finish, Reasoning, StreamError, Usage
from core.inference.thinking import SWITCHES, WHEN_ASKED, not_known_to
from core.inference.waiting import unless
from core.policy import restrictions

STEPS = ("address", "place", "reach", "sign_in", "server", "model", "reply", "window", "thinking")
MESSAGES = [{"role": "system", "content": "This is a connection test."}, {"role": "user", "content": "Reply with the word OK."}]
A_SUM = [MESSAGES[0], {"role": "user", "content": "What is 17 times 24, minus 9?"}]  # nothing to think about in the other (CV88)
_REPLY_TOKENS = 64  # some services refuse a limit that leaves a thinking model no room at all
_PAGES = (10.0, 20.0)  # to connect, and to answer: a gateway far away may be slow
_CONNECT_S, _SILENCE_S = 20.0, 180.0  # as in a chat
_NO_ANSWER = ("Unreachable", "ProxyFailed", "ProxyUnusable", "TlsUntrusted", "CaFileUnusable", "ClientFileUnusable", "ClientCertificate", "NotEncrypted", "Incomplete")
_WHERE = {Locality.THIS_COMPUTER: "On this computer.", Locality.PRIVATE: "On your private network.", Locality.INTERNET: "On the internet."}
TYPES = {"lmstudio": "LM Studio", "ollama": "Ollama", "llamacpp": "llama.cpp server", "vllm": "vLLM or SGLang", "openai": "OpenAI-compatible"}


@dataclass(frozen=True)
class Step:
    name: str  # one of ``STEPS``
    state: str  # running, ok, note (it works, but the user should know), failed, or skipped
    text: str = ""  # for the user
    reason: str = ""  # of a note or a failure, in a word of Qube's own: for the report, which can't have the text


def reason_of(failure: Failure) -> str:
    return f"{failure.kind} {failure.status}" if failure.status else failure.kind


@dataclass
class ConnectionCheck:
    """How the test went. ``connection`` has the type and the model that it found."""

    connection: InferenceConnection
    steps: dict[str, Step] = field(default_factory=dict)
    models: list[ListedModel] | None = None  # None: the server has no list, or wasn't asked
    model: str = ""  # the one that answers, if its name is known
    version: str = ""  # the server's, when it tells
    told: int | None = None  # the context window, as the server says
    window: int | None = None  # the one Qube uses
    first_word_s: float | None = None
    facts: dict[str, Any] = field(default_factory=dict)  # for ``ConnectionStore.learn``
    cancelled: bool = False
    at: float = field(default_factory=time.time)

    @property
    def works(self) -> bool:
        return not self.cancelled and "reply" in self.steps and all(s.state != "failed" for s in self.steps.values())

    def keep(self, store: ConnectionStore) -> None:
        """Save what was found out, for the saved connection. What an earlier refusal taught is replaced, when the server
        has answered now; what else is known about the model stays."""
        now = store.find(self.connection.id)
        if now is None or now.base_url != self.connection.base_url:
            return
        _last[now.id] = self
        if self.connection.server_type != "auto":
            store.learn_type(now, self.connection.server_type)
        if self.connection.model and not now.model:
            store.set_model(now.id, self.connection.model)
        elif not self.connection.model:
            store.learn_loaded(now, self.model)
        if "reply" in self.steps and self.steps["reply"].state in ("ok", "note"):
            store.learn(now, self.model, **{"refused": None, "no_system": None, "thinks_when_asked": None, "circles": None, **self.facts})


_last: dict[str, ConnectionCheck] = {}  # by the connection's id, until Qube closes


def last_check(connection: InferenceConnection) -> ConnectionCheck | None:
    """The last test of this saved connection, as long as its address and its sign-in are the same."""
    check = _last.get(connection.id)
    same = check is not None and (check.connection.base_url, check.connection.auth) == (connection.base_url, connection.auth)
    return check if same else None


class _Failed(Exception):
    """The step can't be passed, and nor can the next ones."""


class _Cancelled(Exception):
    pass


def run_connection_test(connection: InferenceConnection, on_step: Callable[[Step], None] = lambda _step: None,
                        cancelled: Callable[[], bool] = lambda: False, *, only_models: bool = False) -> ConnectionCheck:
    """Test the connection. ``on_step`` hears of each step when it begins and when it ends, on this thread.
    ``only_models``: just what the server lists, which costs no model any work."""
    check = ConnectionCheck(connection)
    run = _Run(check, on_step, cancelled)
    try:
        for step in (run.address, run.pages, *(() if only_models else (run.which_model, run.reply, run.window, run.thinking))):
            step()
    except _Failed:
        for name in STEPS:
            if name not in check.steps:
                run.say(name, "skipped")
    except _Cancelled:
        check.cancelled = True
    return check


class _Run:
    def __init__(self, check: ConnectionCheck, on_step: Callable[[Step], None], cancelled: Callable[[], bool]) -> None:
        self._check, self._on_step, self._cancelled = check, on_step, cancelled
        self._reasoned = False

    def say(self, name: str, state: str, text: str = "", reason: str = "") -> None:
        step = Step(name, state, text, reason)
        if state != "running":
            self._check.steps[name] = step
        self._on_step(step)

    def _fail(self, name: str, text: str, why: Failure | str) -> None:
        self.say(name, "failed", text, reason_of(why) if isinstance(why, Failure) else why)
        raise _Failed

    def _wait_for(self, action: Callable[[], Any]) -> Any:
        """Each action gives something, so None means that the user has ended the test."""
        found = None if self._cancelled() else unless(self._cancelled, action)
        if found is None:
            raise _Cancelled
        return found

    # ------------------------------------------------

    def address(self) -> None:
        url = self._check.connection.base_url
        self.say("address", "running")
        not_allowed = restrictions.why_not(own=self._check.connection.own, url=url)
        if not_allowed:
            self._fail("address", not_allowed, "not_allowed")
        place, problem = self._wait_for(lambda: (classify(host_of(url), fresh=True), check_url(url)))
        if problem and problem.kind == "not_found":
            self.say("address", "ok", "The address can be used.")
            self._fail("place", problem.message, problem.kind)
        if problem and problem.refused:
            self._fail("address", problem.message, problem.kind)
        self.say("address", "note" if problem else "ok", problem.message if problem else "The address can be used.", problem.kind if problem else "")
        if place is Locality.UNKNOWN:  # a proxy may know the way
            self.say("place", "note", f"Can't find “{host_of(url)}”. Check the address, and that this computer is online.", "not_found")
        else:
            self.say("place", "ok", _WHERE[place])

    def pages(self) -> None:
        """The first three questions are one request: whether the server answers, takes the key, and what it is."""
        check, before = self._check, self._check.connection
        self.say("reach", "running")

        def ask() -> tuple[InferenceConnection, list[ListedModel] | None]:
            now = replace(before, server_type=identify(before, timeouts=_PAGES)) if before.server_type == "auto" else before
            try:
                return now, list_models(now, timeouts=_PAGES)
            except RequestFailed as e:
                if e.failure.status in NO_LIST:
                    return now, None
                raise

        try:
            check.connection, check.models = self._wait_for(ask)
        except RequestFailed as e:
            failure = e.failure
            if failure.kind == "Timeout":
                self._fail("reach", f"{before.label} didn't answer in time. Check the address and the port, and whether a firewall is in the way.", failure)
            if failure.kind in _NO_ANSWER:
                self._fail("reach", failure.message, failure)
            if failure.kind == "NoKey":  # nothing was sent
                self.say("reach", "skipped")
                self._fail("sign_in", failure.message.removesuffix(WHERE_KEYS_GO), failure)  # the user is there
            self.say("reach", "ok", "The server answers.")
            if failure.kind == "AuthRejected":
                hint = {"none": "It needs a key.", "token_command": "Check that the command's account may use this server."}.get(before.auth.type, "Check the key.")
                self._fail("sign_in", f"{failure.message} {hint}", failure)
            self.say("sign_in", "ok", self._signed_in())
            if failure.kind == "Unreadable":
                self._fail("server", "Something else answers at this address: its list of models can't be read. Check the address and the port.", failure)
            if failure.status == 503:
                self._fail("server", f"{failure.message.rstrip('.')}. It may still be loading its model. Try again in a moment.", failure)
            self._fail("server", failure.message, failure)
        self.say("reach", "ok", "The server answers.")
        self.say("sign_in", "ok", self._signed_in())
        kind = TYPES.get(check.connection.server_type, check.connection.server_type)
        check.version = self._wait_for(lambda: (version_of(check.connection),))[0]
        if check.models is None:
            self.say("server", "note", f"{kind}. It has no list of models at this address.", "no_list")
        else:
            chat = sum(m.is_chat for m in check.models)
            self.say("server", "ok", f"{kind}, with {chat} chat model{'' if chat == 1 else 's'}.")

    def _signed_in(self) -> str:
        return {"none": "No key is used.", "token_command": "The server answers with the command's token."}.get(
            self._check.connection.auth.type, "The server answers with this key.")

    def which_model(self) -> None:
        check, connection = self._check, self._check.connection
        self.say("model", "running")
        chat = [m.id for m in check.models or () if m.is_chat]
        name = connection.model
        if not name and defaults_for(connection.server_type).model_required:
            name = only_choice(connection, check.models or [])
            if not name and connection.on_azure:
                self._fail("model", "Enter the name of your deployment.", "not_chosen")
            if not name:
                self._fail("model", f"The server has {len(chat)} chat models. Choose one." if chat
                           else "Ollama has no chat model yet. Download one in Ollama." if connection.server_type == "ollama"
                           else "The server names no chat model. Type the model's name.", "not_chosen" if chat else "no_chat_model")
            check.connection = replace(connection, model=name)
        if not name:
            loaded: Loaded = self._wait_for(lambda: what_is_loaded(connection, timeouts=_PAGES))
            check.model = model_name(loaded.model)
            self.say("model", "ok", f"The one the server has loaded{f': {check.model}' if check.model else ''}.")
            return
        check.model = model_name(name)
        helper = connection.helper_model
        if self._listed(name) and helper and not self._listed(helper):  # a job that fails says so only in the log
            self.say("model", "note", f"{check.model}. The server doesn't list {model_name(helper)}, the model for background jobs.", "helper_not_listed")
        elif self._listed(name):
            self.say("model", "ok", f"{check.model}.")
        elif connection.server_type in ("lmstudio", "llamacpp"):
            self.say("model", "note", f"The server doesn't list {check.model}. It may answer with the model it has loaded.", "not_listed")
        else:
            self.say("model", "note", f"The server doesn't list {check.model}. Qube tries it all the same.", "not_listed")

    def _listed(self, name: str) -> bool:
        """Whether the server lists the model, or can't be asked: on Azure the list isn't about what is deployed."""
        check = self._check
        return check.models is None or check.connection.on_azure or any(name.lower() in (m.id.lower(), m.id.lower().removesuffix(":latest")) for m in check.models)

    # ------------------------------------------------ what costs the model work

    def reply(self) -> None:
        check, connection = self._check, self._check.connection
        self.say("reply", "running", "Waiting for a short reply. This takes longer when the server has to load its model first.")
        try:
            text, finish = self._ask({}, check.facts)
        except RequestFailed as e:
            address = " Check that the address is right: most end in /v1." if e.failure.status == 404 and check.models is None else ""
            self._fail("reply", e.failure.message + address, e.failure)
        wrong = None if self._reasoned else from_end(connection, text=text, reasoned=False, finish=finish)
        if wrong is not None and wrong.kind != "Incomplete":
            self._fail("reply", wrong.message, wrong)
        refused = "refused" in check.facts or "no_system" in check.facts
        self.say("reply", "ok", f"It answered after {check.first_word_s or 0:.1f} s."
                 + (" Qube leaves out what this model refuses." if refused else ""))

    def _ask(self, extra: dict[str, Any], facts: dict[str, Any], messages: list[dict[str, str]] = MESSAGES) -> tuple[str, str | None]:
        """The reply's text and why it ended. The request is one that Qube really sends, for the server may refuse a part of it."""
        connection = self._check.connection
        payload = chat_request(connection, messages, max_tokens=_REPLY_TOKENS, sampling=_sampling(connection), window=None, stream=True, job=True)
        timeouts = connection.connect_timeout_s or _CONNECT_S, connection.stall_timeout_s or _SILENCE_S
        self._reasoned, started, text, finish = False, time.monotonic(), "", None
        first: float | None = None
        if self._cancelled():
            raise _Cancelled
        reader = inference_client.stream_chat(connection, payload | extra, timeouts=timeouts, user_data=False, trial=facts, task=egress.TEST)
        try:
            for event in separate(reader.events(self._cancelled)):
                if isinstance(event, StreamError):
                    raise RequestFailed(from_stream(event, connection))
                if isinstance(event, (Content, Reasoning)) and event.text and first is None:
                    first = time.monotonic() - started
                if isinstance(event, Content):
                    text += event.text
                elif isinstance(event, Finish):
                    finish = event.reason
                elif isinstance(event, WasReasoning):
                    text, self._reasoned, facts["thinks"] = "", True, "unmarked"
                elif isinstance(event, Reasoning) or (isinstance(event, Usage) and event.reasoning_tokens):
                    self._reasoned = True
                    facts.setdefault("thinks", "marked")
        finally:
            reader.close()
        if self._cancelled():
            raise _Cancelled
        if not extra:
            self._check.first_word_s = first
        return text, finish

    def window(self) -> None:
        """After the reply: Ollama tells only once the model is loaded."""
        check, connection = self._check, self._check.connection
        self.say("window", "running")
        loaded: Loaded = self._wait_for(lambda: what_is_loaded(connection, timeouts=_PAGES))
        told, own = loaded.window or None, connection.context_tokens
        check.told = told
        check.window = min((w for w in (told, own) if w), default=None)
        if loaded.server_type == "auto":
            self.say("window", "note", f"This server doesn't answer like {TYPES.get(connection.server_type)}. Choose Auto-detect as its type.", "other_type")
        elif told and own and own > told:
            self.say("window", "note", f"The server runs its model with {told:,} tokens, less than the {own:,} set here. Qube uses {told:,}.", "less_than_set")
        elif check.window:
            self.say("window", "ok", f"{check.window:,} tokens{'' if told and (not own or own == told) else ', as set here'}.")
        else:
            self.say("window", "note", "The server doesn't say how large the model's context window is. Enter it here if you know it. "
                                       "Otherwise Qube finds out when a chat gets too long.", "not_told")

    def thinking(self) -> None:
        check = self._check
        if not self._reasoned:
            if self._thinks_when_asked():
                check.facts["thinks_when_asked"] = True
                self.say("thinking", "ok", "The model thinks only when asked to. The Think button decides that for your chats.")
            else:
                self.say("thinking", "ok", "The model answers without thinking first.")
            return
        self.say("thinking", "running", "The model thinks before it answers. Trying to switch that off.")
        check.facts["thinking_off"] = None
        for name in SWITCHES:
            try:
                text, _finish = self._ask(SWITCHES[name], dict(check.facts))
            except RequestFailed as e:
                if not_known_to(e.failure):
                    continue
                self.say("thinking", "note", f"The model thinks before it answers. Whether that can be switched off isn't known: {e.failure.message}", reason_of(e.failure))
                return
            if text.strip() and not self._reasoned:
                check.facts["thinking_off"] = name
                self.say("thinking", "ok", "The model thinks before it answers. Qube can switch that off: for chats with the Think button, for background jobs by itself.")
                return
        self.say("thinking", "note", "The model thinks before it answers, and that can't be switched off. Background jobs take longer.", "stays")

    def _thinks_when_asked(self) -> bool:
        """One more short request (C17c). Ollama's and LM Studio's models think by themselves, or can't be asked this way."""
        if self._check.connection.server_type in ("ollama", "lmstudio"):
            return False
        self.say("thinking", "running", "Trying whether the model can think before it answers.")
        try:
            self._ask(WHEN_ASKED, dict(self._check.facts), A_SUM)
        except RequestFailed:
            return False  # a server that refuses the field; the model has just answered without it
        return self._reasoned


def _sampling(connection: InferenceConnection) -> dict[str, Any]:
    """What a chat or a job of Qube's sends to this connection."""
    temperature = {"temperature": app_settings.get_llm_temperature()}
    if follows_model_defaults(connection):
        return temperature
    more = {"top_p": app_settings.get_llm_top_p(), "repeat_penalty": app_settings.get_llm_repeat_penalty(),
            "presence_penalty": app_settings.get_llm_presence_penalty()}
    some = {"top_k": app_settings.get_llm_top_k(), "min_p": app_settings.get_llm_min_p()}
    return temperature | more | {name: value for name, value in some.items() if value > 0}
