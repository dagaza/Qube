"""The servers Qube can send its requests to, and which one is in use (external inference plan, C2a, C8a).

What the user chose is kept in the settings: ``qube.inference.activeConnectionId``, and ``qube.inference.connections``,
an object keyed by the connection's id. For the two built-in connections it holds only what differs from them, for the
user's own the whole connection, and for both what Qube learned about the server's models (``learned``). Entries and
fields this version can't read are left as they are. Keys never go in there.

An organisation's own come from its policy (C21b; CD72). For them the settings hold only what Qube learned and, where the
policy names no model, the user's.
"""
from __future__ import annotations

import hashlib
import math
import re
import threading
import uuid
from dataclasses import asdict, dataclass, fields, replace
from typing import Any
from urllib.parse import urlsplit

from core import app_settings, policy
from core.inference import secrets
from core.inference.locality import NOT_AN_ADDRESS, host_of, says_this_computer
from core.inference.network import checked_choice
from core.network import is_port_open
from core.policy import restrictions
from core.policy.addresses import has_dots

LMSTUDIO_ID = "builtin:lmstudio"
OLLAMA_ID = "builtin:ollama"
_BUILTIN = "builtin:"
NO_CONNECTION_ID = "none:"
TRIAL = "test:"  # begins the id that a test has when its key isn't saved yet
SAMPLING_MODES = ("auto", "model_defaults", "qube_settings")  # CD20

_LONGEST_COMMAND = 1_000


@dataclass(frozen=True)
class AuthSpec:
    """How Qube signs in. The key itself is never in here: see ``core.inference.secrets``."""

    # none; bearer: "Authorization: Bearer <key>"; header: the key alone, in the header named here;
    # token_command: as bearer, with what the command prints (core.inference.token_command)
    type: str = "none"
    header: str = ""
    env_var: str = ""  # an environment variable that holds the key; it comes before a stored one
    command: tuple[str, ...] = ()  # the program and its arguments, run without a shell


@dataclass(frozen=True)
class InferenceConnection:
    id: str
    label: str
    server_type: str  # see core.inference.capabilities; "auto": not known yet
    base_url: str  # up to and including /v1
    model: str = ""  # empty: the server answers with the model it has loaded
    sampling_mode: str = "auto"  # one of SAMPLING_MODES
    context_tokens: int | None = None  # the server's window, as the user gives it
    connect_timeout_s: float | None = None  # these three: None for Qube's own limits
    stall_timeout_s: float | None = None
    wall_timeout_s: float | None = None
    auth: AuthSpec = AuthSpec()
    ca_file: str = ""  # certificates that count beside the system's own; see core.inference.certificates
    client_cert_file: str = ""  # what shows the server who asks, for one that wants it
    client_key_file: str = ""  # empty: the key is in the certificate's file
    proxy: str = ""  # empty: the system's; else see core.inference.network.checked_choice
    helper_model: str = ""  # for memory extraction and the steps of Deep Research; empty: the chat's (CD31)

    @property
    def chat_url(self) -> str:
        return f"{self.base_url}/chat/completions"

    @property
    def server_url(self) -> str:
        """Where the server's own pages start, beside the OpenAI-compatible ones."""
        return self.base_url.removesuffix("/v1")

    @property
    def port(self) -> int | None:
        return urlsplit(self.base_url).port

    @property
    def place(self) -> str:
        """What tells it from others, beside its label: the port on this computer, else the host."""
        return f"Port {self.port}" if self.on_this_computer and self.port else host_of(self.base_url)

    @property
    def managed(self) -> bool:
        """An organisation has set it up: the user can't change it."""
        return self.id.startswith(policy.MANAGED)

    @property
    def is_none(self) -> bool:
        """There is no server to ask: see ``NO_CONNECTION``."""
        return self.id == NO_CONNECTION_ID

    @property
    def own(self) -> bool:
        """The user has added it. Neither LM Studio nor Ollama, which come with Qube, nor an organisation's."""
        return _is_own(self.id)

    @property
    def model_given(self) -> bool:
        """The organisation chose the model, so the user can't (CD72)."""
        given = policy.managed(self.id)
        return bool(given and given.connection.model)

    @property
    def place_given(self) -> str:
        """What the organisation calls the server's place, for this address. Only an administrator's word counts: it stands where
        Qube would say "on the internet"."""
        given = policy.managed(self.id)
        return given.locality_label if given and policy.current().trusted and given.connection.base_url == self.base_url else ""

    @property
    def on_azure(self) -> bool:
        return is_azure(self.base_url)

    @property
    def on_this_computer(self) -> bool:
        """By the address alone, so the UI thread may ask. A name that leads here isn't looked up."""
        return says_this_computer(host_of(self.base_url))


# In use when the server that was used is gone, or none is allowed. Nothing is sent then: another server that the user didn't
# choose, such as LM Studio, would get their messages.
NO_CONNECTION = InferenceConnection(NO_CONNECTION_ID, "No connection", "openai", "")

# 127.0.0.1, because "localhost" can mean ::1, where these servers don't listen.
BUILTINS = {
    c.id: c
    for c in (
        InferenceConnection(LMSTUDIO_ID, "LM Studio", "lmstudio", "http://127.0.0.1:1234/v1"),
        InferenceConnection(OLLAMA_ID, "Ollama", "ollama", "http://127.0.0.1:11434/v1"),
    )
}


_ON_A_DISK = re.compile(r"[/~\\]|\.{1,2}[/\\]|[A-Za-z]:[/\\]")


def model_name(model: str) -> str:
    """A model's name for the user, the log and Qube's own decisions; the server gets it whole. Some servers name a model
    by its file's path, which is long and can hold a user's name (CV66)."""
    return re.split(r"[/\\]", model.rstrip("/\\"))[-1] if _ON_A_DISK.match(model) else model


class AddressRefused(ValueError):
    """Qube can't use this address. The text is for the user, and doesn't repeat the address."""


# Azure's own hosts. The last one is for the government of the United States. Another company's gateway has paths of its own.
_AZURE = (".openai.azure.com", ".services.ai.azure.com", ".cognitiveservices.azure.com", ".openai.azure.us")
_AZURE_V1 = "/openai/v1"
_OLD_AZURE = ("Qube can't use this kind of Azure address. Enter only its beginning, such as https://my-resource.openai.azure.com: Qube adds the "
              "rest. The deployment's name goes into the field for the model.")


def is_azure(url: str) -> bool:
    return host_of(url).endswith(_AZURE)


def _azure_path(path: str) -> str:
    """Where Azure has its OpenAI-compatible pages (CV83, CD65). Raises ``AddressRefused`` for a path of the older kind."""
    path = path.removesuffix("/chat/completions").removesuffix("/responses")
    if path.endswith(_AZURE_V1):  # a project's address has more in front
        return path
    if path not in ("", "/openai", "/v1"):
        raise AddressRefused(_OLD_AZURE)
    return _AZURE_V1


def clean_address(text: str) -> str:
    """The address as it is saved: it ends where ``/chat/completions`` goes on. Raises ``AddressRefused``.

    One that holds a password or a key is refused: it would end up in the settings file, in backups and in logs.
    """
    text = text.strip()
    try:
        parts = urlsplit(text)
        host, port = parts.hostname, parts.port
    except ValueError:
        raise AddressRefused(NOT_AN_ADDRESS) from None
    if "@" in parts.netloc:
        raise AddressRefused("Leave the name and the password out of the address. A key goes into the sign-in fields.")
    if parts.scheme not in ("http", "https") or not host or port == 0 or "\\" in text or any(c.isspace() or not c.isprintable() for c in text):
        raise AddressRefused(NOT_AN_ADDRESS)
    if has_dots(parts.path):  # it isn't the path that is asked for (CV104)
        raise AddressRefused("No part of the address's path can be “.” or “..”.")
    azure = is_azure(text)
    if "?" in text or "#" in text:
        if azure:  # "?api-version=…"
            raise AddressRefused(_OLD_AZURE)
        raise AddressRefused("The address has to end before “?” or “#”. A key goes into the sign-in fields.")
    path = parts.path.rstrip("/")
    path = _azure_path(path) if azure else path.removesuffix("/chat/completions") or "/v1"
    return f"{parts.scheme}://{f'[{host}]' if ':' in host else host}{f':{port}' if port else ''}{path}"


ADDRESS_NOT_ALLOWED = "{who} doesn't allow this address."

_HEADER = re.compile(r"[A-Za-z0-9!#$%&'*+.^_`|~-]+")
_NOT_FOR_KEYS = {"host", "content-length", "content-type", "transfer-encoding", "connection", "keep-alive", "te", "trailer", "upgrade", "expect",
                 "accept", "accept-encoding", "user-agent"}  # the request itself needs them
_VARIABLE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

# What the settings hold for a connection of the user's own, with the value that needn't be written.
FIELD_DEFAULTS: dict[str, Any] = {"label": "", "server_type": "auto", "base_url": ""} | {
    f.name: f.default for f in fields(InferenceConnection) if f.name not in ("id", "label", "server_type", "base_url")
}


def _checked_command(words: Any) -> tuple[str, ...]:
    """Qube shows a command before it runs one, so nothing in it may be invisible or push the rest out of sight."""
    if not isinstance(words, (list, tuple)) or not all(isinstance(w, str) for w in words) or not words or not words[0].strip():
        raise ValueError("Enter the command that prints the token.")
    if not all(w.isprintable() for w in words) or sum(map(len, words)) + len(words) > _LONGEST_COMMAND:
        raise ValueError("The command is too long, or has a line break or an invisible character. Put it into a script, and enter that.")
    return tuple(words)


def checked_auth(value: Any) -> AuthSpec:
    """The sign-in as it is kept. The text of its ``ValueError`` is for the user."""
    if isinstance(value, dict):
        value = AuthSpec(**{f.name: value.get(f.name) or f.default for f in fields(AuthSpec)})
    if not isinstance(value, AuthSpec) or value.type not in ("none", "bearer", "header", "token_command") or not isinstance(value.header, str) or not isinstance(value.env_var, str):
        raise ValueError("auth: none, bearer, header or token_command is needed")
    if value.type == "none":
        return AuthSpec()
    if value.type == "token_command":
        return AuthSpec(value.type, command=_checked_command(value.command))
    header, env_var = value.header.strip() if value.type == "header" else "", value.env_var.strip()
    if value.type == "header" and (not _HEADER.fullmatch(header) or header.lower() in _NOT_FOR_KEYS):
        raise ValueError("This can't be the name of the header for a key. It looks like X-API-Key.")
    if env_var and not _VARIABLE.fullmatch(env_var):  # nor the key itself, which would end up in the settings
        raise ValueError("This isn't the name of an environment variable. It looks like MY_SERVER_KEY.")
    return AuthSpec(value.type, header, env_var)


def checked_field(name: str, value: Any) -> Any:
    """One field of a connection as it is kept. Raises ``ValueError``, whose text never repeats the value."""
    if value is None:
        return FIELD_DEFAULTS[name]
    if name == "auth":
        return checked_auth(value)
    if name == "context_tokens" or name.endswith("_timeout_s"):
        whole = name == "context_tokens"
        if type(value) not in ((int,) if whole else (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name}: a number above 0 is needed")
        return value
    if not isinstance(value, str):
        raise ValueError(f"{name}: text is needed")
    value = value.strip()
    if name == "base_url":
        return clean_address(value)
    if name == "proxy":
        return checked_choice(value)
    if name == "sampling_mode" and value not in SAMPLING_MODES:
        raise ValueError(f"sampling_mode: one of {', '.join(SAMPLING_MODES)}")
    return value or FIELD_DEFAULTS[name]


def _is_own(connection_id: str) -> bool:
    return not connection_id.startswith((_BUILTIN, policy.MANAGED, TRIAL, NO_CONNECTION_ID))


def _read(connection_id: str, saved: Any) -> InferenceConnection | None:
    """The user's own connection, or None when it can't be used. A field that can't be read counts as not there."""
    if connection_id.startswith((_BUILTIN, policy.MANAGED)) or not isinstance(saved, dict):
        return None
    found = dict(FIELD_DEFAULTS)
    for name in FIELD_DEFAULTS:
        try:
            found[name] = checked_field(name, saved.get(name))
        except ValueError:
            pass
    if not found["base_url"]:
        return None
    found["label"] = found["label"] or host_of(found["base_url"])
    return InferenceConnection(id=connection_id, **found)


_writing = threading.RLock()  # a turn saves what it learned while the user may be editing


class ConnectionStore:
    """The connections in the settings. It keeps no copy, so an edit of the settings file is seen at the next call."""

    def all(self) -> list[InferenceConnection]:
        """The organisation's, the built-in ones, then the user's own by their labels: those that may be used."""
        own = [c for i in app_settings.get_inference_connections() if _is_own(i) and (c := self.find(i))]
        fixed = [c for i in (*(m.connection.id for m in policy.current().connections), *BUILTINS) if (c := self.find(i))]
        return fixed + sorted(own, key=lambda c: (c.label.lower(), c.id))

    def find(self, connection_id: str) -> InferenceConnection | None:
        """None as well for one that the organisation doesn't allow. One of the user's own stays in the settings (C22b, C22c)."""
        found = self._saved(connection_id)
        return found if found and restrictions.allows_address(found.base_url) else None

    def _saved(self, connection_id: str) -> InferenceConnection | None:
        given = policy.managed(connection_id)
        fixed = given.connection if given else BUILTINS.get(connection_id)
        if fixed is None:
            return _read(connection_id, app_settings.get_inference_connections().get(connection_id)) if restrictions.own_connections() else None
        model = _entry(connection_id).get("model")
        return replace(fixed, model=model.strip()) if isinstance(model, str) and not fixed.model else fixed

    def get(self, connection_id: str) -> InferenceConnection:
        """The connection, or ``NO_CONNECTION``."""
        return self.find(connection_id) or NO_CONNECTION

    def active(self) -> InferenceConnection:
        """The one in use. Without a saved choice it is ``fallback``. When the chosen one can't be used any more, it is the
        organisation's, or none: ``why_none`` says so then."""
        chosen = app_settings.get_inference_active_connection_id()
        if found := self.find(chosen):
            return found
        lost = chosen and not chosen.startswith(policy.MANAGED) and restrictions.own_connections()  # its address isn't valid, for example
        if policy.default() and not lost:
            return self.fallback()
        return NO_CONNECTION if chosen or app_settings.get_inference_used_without_choice() else self.fallback()

    def why_none(self) -> str:
        """For the user, while ``active`` is ``NO_CONNECTION``."""
        if not self.all():
            return f"{policy.organisation(first=True)} doesn't allow any of the connections here. Ask whoever looks after your computer."
        return "The connection that Qube used isn't available any more. Choose another one under Connection in Settings → AI & Models."

    def fallback(self) -> InferenceConnection:
        """For whoever chose no server: the organisation's (CD73), else LM Studio's, where requests always went (CD36). It isn't
        saved as a choice, so it follows the policy."""
        given = policy.default()
        return self.get(given.connection.id if given else LMSTUDIO_ID)

    def set_active(self, connection_id: str) -> InferenceConnection:
        if self.find(connection_id) is None:
            raise KeyError(connection_id)
        app_settings.set_inference_active_connection_id(connection_id)
        app_settings.set_inference_used_without_choice("")
        return self.active()

    def choose_if_none(self) -> InferenceConnection:
        """For a user's first switch to the external engine: the server that answers, LM Studio before Ollama (CD36).
        Nothing to choose with an organisation's server: ``fallback`` has it."""
        if not policy.default() and not app_settings.get_inference_active_connection_id() and not app_settings.get_inference_used_without_choice():
            allowed = [c for c in BUILTINS.values() if self.find(c.id)]
            answering = (c.id for c in allowed if c.port and is_port_open(c.port))
            if chosen := next(answering, allowed[0].id if allowed else ""):
                self.set_active(chosen)
        return self.active()

    def add(self, base_url: str, **values: Any) -> InferenceConnection:
        """Save a connection of the user's own. ``values`` are fields of ``InferenceConnection``.

        Raises ``AddressRefused``, also when the organisation allows none. Whether an ``http://`` address may be used
        (``locality.check_url``) is not asked here, as that can take seconds: the client asks before it sends anything.
        """
        if not restrictions.own_connections():
            raise AddressRefused(f"{policy.organisation(first=True)} has switched off connections of your own.")
        return self._save(str(uuid.uuid4()), {}, {"base_url": base_url or "", **values})

    def update(self, connection_id: str, **values: Any) -> InferenceConnection:
        """Change fields of a connection of the user's own; None takes one back. A new address is a new server, so what
        was learned about the old one goes."""
        with _writing:
            before = None if connection_id in BUILTINS else self.find(connection_id)
            if before is None or before.managed:
                raise KeyError(connection_id)
            entry = app_settings.get_inference_connections()[connection_id]
            if "base_url" in values and checked_field("base_url", values["base_url"] or "") != before.base_url:
                entry.pop("learned", None)
            return self._save(connection_id, entry, values)

    def remove(self, connection_id: str, *, with_key: bool = True) -> None:
        """Delete a connection of the user's own, and its key. When it was in use, ``fallback`` is used.

        For the key it asks the keychain, which can take long: not on the UI thread. That one calls it without
        ``with_key``, and then ``secrets.forget`` on another thread.
        """
        with _writing:
            connections = app_settings.get_inference_connections()
            if connection_id.startswith((_BUILTIN, policy.MANAGED)) or connection_id not in connections:
                raise KeyError(connection_id)
            del connections[connection_id]
            app_settings.set_inference_connections(connections)
            if app_settings.get_inference_active_connection_id() == connection_id:
                app_settings.set_inference_active_connection_id("")
        consents = app_settings.get_inference_consents()
        if consents.pop(connection_id, None) is not None:
            app_settings.set_inference_consents(consents)
        if with_key:
            secrets.forget(connection_id)

    def set_model(self, connection_id: str, model: str) -> InferenceConnection:
        """Save the model for a connection. An empty name goes back to the server's loaded model. A model that the organisation
        chose stays."""
        if self._saved(connection_id) is None:
            raise KeyError(connection_id)
        given = policy.managed(connection_id)
        if not (given and given.connection.model):
            self._change(connection_id, "model", model.strip())
        return self.get(connection_id)

    def reset(self) -> None:
        """Back to ``fallback``, and the connections that the user can't change as they were. Their own stay, with their models (CD50)."""
        with _writing:
            connections = app_settings.get_inference_connections()
            app_settings.set_inference_connections({i: saved for i, saved in connections.items() if not i.startswith((_BUILTIN, policy.MANAGED))})
            app_settings.set_inference_active_connection_id("")

    # ------------------------------------------------ what was learned about a server's models (CD7, CD23)

    def capabilities(self, connection: InferenceConnection, model: str) -> dict[str, Any]:
        """What was learned about this model on this server: one gateway serves models that differ. That a model thinks can
        come from the organisation, so that nobody's first reply takes long to find it out (CD81)."""
        given = policy.managed(connection.id)
        said = bool(given and given.thinks and model_name(given.connection.model) == model and given.connection.base_url == connection.base_url)
        return ({"thinks": "marked"} if said else {}) | self._learned(connection, model)

    def _learned(self, connection: InferenceConnection, model: str) -> dict[str, Any]:
        found = _models(_entry(connection.id)).get(model)
        return found if isinstance(found, dict) else {}

    def learned_windows(self, connection: InferenceConnection) -> dict[str, int]:
        """The context windows that were learned when a chat got too long, by model."""
        models = _models(_entry(connection.id))
        return {m: w for m, facts in models.items() if isinstance(facts, dict) and isinstance(w := facts.get("context_tokens"), int)}

    def learn(self, connection: InferenceConnection, model: str, **facts: Any) -> None:
        """Keep facts about the model; None forgets one. Nothing is kept without a model's name, for the server can load
        another, nor when the connection was deleted or given another address since the turn began."""
        with _writing:
            now = self.find(connection.id)
            if not model or now is None or now.base_url != connection.base_url:
                return
            entry = _entry(connection.id)
            learned = entry.get("learned")
            known = self._learned(connection, model)
            after = {k: v for k, v in {**known, **facts}.items() if v is not None}
            if after != known:
                models = {**_models(entry), model: after}
                self._change(connection.id, "learned", {**(learned if isinstance(learned, dict) else {}), "models": models})

    def loaded_model(self, connection: InferenceConnection) -> str:
        """The model that the server had loaded when a turn or a test last asked, or nothing. It can have another one now,
        so this is only for what may be wrong until the next reply (C17d)."""
        learned = _entry(connection.id).get("learned")
        found = learned.get("loaded_model") if isinstance(learned, dict) else None
        return found if isinstance(found, str) else ""

    def learn_loaded(self, connection: InferenceConnection, model: str) -> None:
        """Keep the loaded model's name for a connection that chooses none."""
        with _writing:
            now = self.find(connection.id)
            if not model or now is None or now.model or now.base_url != connection.base_url or self.loaded_model(now) == model:
                return
            entry = _entry(connection.id)
            learned = entry.get("learned")
            self._change(connection.id, "learned", {**(learned if isinstance(learned, dict) else {}), "loaded_model": model})

    # ------------------------------------------------

    def typed(self, connection: InferenceConnection) -> InferenceConnection:
        """The same connection; when the user left its type open, with the type the server showed, if it has."""
        if connection.server_type != "auto":
            return connection
        now = self.find(connection.id)
        same = now is not None and now.base_url == connection.base_url
        learned = _entry(connection.id).get("learned") if same else None
        found = learned.get("server_type") if isinstance(learned, dict) else None
        return replace(connection, server_type=found) if isinstance(found, str) and found else connection

    def learn_type(self, connection: InferenceConnection, server_type: str) -> InferenceConnection:
        """Keep the type a server showed; "auto" forgets it. Gives the connection with it, or the same one when there is
        nothing to change: the user chose the type, or changed the connection since."""
        with _writing:
            now = self.find(connection.id)
            if now is None or now.server_type != "auto" or now.base_url != connection.base_url or connection.server_type == server_type:
                return connection
            learned = _entry(connection.id).get("learned")
            kept = {k: v for k, v in (learned if isinstance(learned, dict) else {}).items() if k != "server_type"}
            self._change(connection.id, "learned", kept if server_type == "auto" else {**kept, "server_type": server_type})
        return replace(connection, server_type=server_type)

    def first_message(self, connection: InferenceConnection) -> bool:
        """True once for each managed connection and address: the user is told then who agreed for them (CD74)."""
        with _writing:
            if not policy.managed(connection.id) or _entry(connection.id).get("told"):
                return False
            self._change(connection.id, "told", True)
        return True

    def _save(self, connection_id: str, entry: dict[str, Any], values: dict[str, Any]) -> InferenceConnection:
        unknown = set(values) - set(FIELD_DEFAULTS)
        if unknown:
            raise TypeError(f"no such field: {', '.join(sorted(unknown))}")
        entry = entry | {name: checked_field(name, value) for name, value in values.items()}
        if not restrictions.allows_address(entry["base_url"]):
            raise AddressRefused(ADDRESS_NOT_ALLOWED.format(who=policy.organisation(first=True)))
        entry = {k: v for k, v in entry.items() if k == "base_url" or k not in FIELD_DEFAULTS or v != FIELD_DEFAULTS[k]}
        if isinstance(entry.get("auth"), AuthSpec):
            entry["auth"] = {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(entry["auth"]).items() if v}
        with _writing:
            app_settings.set_inference_connections({**app_settings.get_inference_connections(), connection_id: entry})
        return self.get(connection_id)

    @staticmethod
    def _change(connection_id: str, name: str, value: Any) -> None:
        """Write one field of an entry, or take it out when it is empty."""
        with _writing:
            connections = app_settings.get_inference_connections()
            entry = {k: v for k, v in _entry(connection_id).items() if k != name}
            if value:
                entry[name] = value
            if entry and (given := policy.managed(connection_id)):
                entry["server"] = _server_mark(given.connection)
            connections[connection_id] = entry
            if not entry or entry.keys() == {"server"}:
                del connections[connection_id]
            app_settings.set_inference_connections(connections)


def _entry(connection_id: str) -> dict[str, Any]:
    """What the settings hold for a connection. For an organisation's, nothing once its policy names another address: that is
    another server, and what was learned and chosen was about the old one."""
    entry = app_settings.get_inference_connections().get(connection_id)
    if not isinstance(entry, dict):
        return {}
    given = policy.managed(connection_id)
    return {} if given and entry.get("server") != _server_mark(given.connection) else entry


def _server_mark(connection: InferenceConnection) -> str:
    return hashlib.sha256(connection.base_url.encode()).hexdigest()


def _models(entry: Any) -> dict[str, Any]:
    learned = entry.get("learned") if isinstance(entry, dict) else None
    models = learned.get("models") if isinstance(learned, dict) else None
    return models if isinstance(models, dict) else {}
