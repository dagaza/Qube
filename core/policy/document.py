"""Whether a policy can be used, and what it says (external inference plan, §5.16, C21a; CD71).

One wrong value and none of it counts: half a policy would be another one than the organisation wanted. A key that this version
doesn't know is only named, so that one policy serves older versions too. What is wrong is said with the key's name and
never with its value, which can hold an account or, by mistake, a secret.
"""
from __future__ import annotations

import json
import plistlib
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, Any
from xml.parsers.expat import ExpatError

from core.policy.addresses import checked_rule

if TYPE_CHECKING:
    from core.inference.connections import AuthSpec, InferenceConnection

SCHEMA = "qube.policy/1"
ENGINES = ("any", "external", "internal")  # CD76
MANAGED = "managed:"  # begins the id of an organisation's connection

_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_HOST = re.compile(r"[a-z0-9]([a-z0-9.-]*[a-z0-9])?|[0-9a-f:]*:[0-9a-f:.]*")
_LONGEST_NAME = 80
_PATHS = ("ca_file", "client_cert_file", "client_key_file")


@dataclass(frozen=True)
class ManagedConnection:
    connection: InferenceConnection
    locality_label: str = ""  # what the organisation calls the server's place
    consent_given: bool = False  # by the organisation, for its people (CD13)
    thinks: bool = False  # its model does so before it answers, unless a request switches that off (CD81)


@dataclass(frozen=True)
class Policy:
    """Without anything set it changes nothing."""

    organisation: str = ""
    license: str = field(default="", repr=False)
    connections: tuple[ManagedConnection, ...] = ()
    default_connection: str = ""  # with ``MANAGED`` in front
    allow_http_hosts: tuple[str, ...] = ()
    engine: str = "any"
    allow_user_connections: bool = True
    allowed_base_urls: tuple[str, ...] | None = None  # None: all; empty: none
    require_tls: bool = False
    egress_record: bool = False
    use_system_certificates: bool | None = None  # None: as the user has it
    model_source_dir: str = ""
    trusted: bool = False  # only an administrator can have written it (CD70); not a key


@dataclass(frozen=True)
class Checked:
    policy: Policy
    problems: tuple[str, ...]
    ignored: tuple[str, ...]


@dataclass(frozen=True)
class Broken:
    """In place of a document: it can't even be taken apart."""

    why: str


def read(raw: bytes) -> Any:
    """A JSON document, in any of Unicode's encodings, or a property list. ``Broken`` when it is neither."""
    if raw.lstrip()[:5] in (b"<?xml", b"<!DOC", b"<plis") or raw.startswith(b"bplist"):
        try:
            return plistlib.loads(raw)
        except (plistlib.InvalidFileException, ExpatError, ValueError, LookupError, TypeError, OverflowError, RecursionError):
            return Broken("It isn't a valid property list")
    if not raw.strip(b"\0 \t\r\n"):
        return Broken("It is empty")
    try:
        return json.loads(raw, object_pairs_hook=_once)
    except json.JSONDecodeError as e:
        return Broken(f"It isn't valid JSON: line {e.lineno}, column {e.colno}")
    except _Twice as e:
        return Broken(f"The key “{e}” is there twice")
    except (ValueError, RecursionError):
        return Broken("It isn't valid JSON")


class _Twice(Exception):
    pass


def _once(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Python would take the last of two keys that are the same, without a word."""
    found: dict[str, Any] = {}
    for key, value in pairs:
        if key in found:
            raise _Twice(_shown(key))
        found[key] = value
    return found


def check(document: Any) -> Checked:
    if isinstance(document, Broken):
        return Checked(Policy(), (document.why,), ())
    return _Checker().run(document)


class _Checker:
    def __init__(self) -> None:
        self.problems: list[str] = []
        self.ignored: list[str] = []

    def run(self, document: Any) -> Checked:
        top = self._part(document, "", "schema", "organisation", "license", "inference", "network", "bootstrap")
        if not isinstance(document, Mapping):
            return self._done(Policy())
        if top.get("schema") != SCHEMA:
            self._wrong("schema", f"“{SCHEMA}” is needed")
            return self._done(Policy())  # another version may mean something else with the same keys
        inference = self._part(top.get("inference", {}), "inference", "connections", "default_connection", "allow_http_hosts", "engine",
                               "allow_user_connections", "allowed_base_urls", "require_tls", "egress_record")
        network = self._part(top.get("network", {}), "network", "use_system_certificates")
        bootstrap = self._part(top.get("bootstrap", {}), "bootstrap", "model_source_dir")
        connections = self._connections(inference.get("connections", []))
        return self._done(Policy(
            organisation=self._value(top, "", "organisation", _name, ""),
            license=self._value(top, "", "license", _text, ""),
            connections=connections,
            default_connection=self._default(inference, [m.connection.id for m in connections]),
            allow_http_hosts=self._list(inference, "allow_http_hosts", _host) or (),
            engine=self._value(inference, "inference", "engine", _engine, "any"),
            allow_user_connections=self._value(inference, "inference", "allow_user_connections", _yes_or_no, True),
            allowed_base_urls=self._list(inference, "allowed_base_urls", lambda value: checked_rule(_text(value))),
            require_tls=self._value(inference, "inference", "require_tls", _yes_or_no, False),
            egress_record=self._value(inference, "inference", "egress_record", _yes_or_no, False),
            use_system_certificates=self._value(network, "network", "use_system_certificates", _yes_or_no, None),
            model_source_dir=self._value(bootstrap, "bootstrap", "model_source_dir", _path, ""),
        ))

    def _done(self, policy: Policy) -> Checked:
        return Checked(Policy() if self.problems else policy, tuple(self.problems), tuple(self.ignored))

    def _wrong(self, where: str, why: str) -> None:
        self.problems.append(f"{where}: {why}" if where else why)

    def _part(self, value: Any, where: str, *known: str) -> Mapping[str, Any]:
        """An object. The keys that aren't known are noted."""
        if not isinstance(value, Mapping):
            self._wrong(where, "an object with keys is needed")
            return {}
        self.ignored += [_join(where, _shown(key)) for key in value if key not in known]
        return value

    def _value(self, part: Mapping[str, Any], where: str, key: str, checked: Callable[[Any], Any], default: Any) -> Any:
        if key not in part:
            return default
        try:
            return checked(part[key])
        except ValueError as e:
            self._wrong(_join(where, key), str(e))
            return default

    def _list(self, inference: Mapping[str, Any], key: str, checked: Callable[[Any], str]) -> tuple[str, ...] | None:
        if key not in inference:
            return None
        where, values = f"inference.{key}", inference[key]
        if not isinstance(values, list):
            self._wrong(where, "a list is needed")
            return None
        found = []
        for number, value in enumerate(values):
            try:
                found.append(checked(value))
            except ValueError as e:
                self._wrong(f"{where}[{number}]", str(e))
        return tuple(found)

    def _default(self, inference: Mapping[str, Any], ids: list[str]) -> str:
        chosen = self._value(inference, "inference", "default_connection", _text, "")
        if chosen and MANAGED + chosen not in ids:
            self._wrong("inference.default_connection", "no usable connection has this id")
        return MANAGED + chosen if chosen else ""

    # ---------------------------------------------------------------- connections

    def _connections(self, values: Any) -> tuple[ManagedConnection, ...]:
        if not isinstance(values, list):
            self._wrong("inference.connections", "a list is needed")
            return ()
        found: list[ManagedConnection] = []
        for number, value in enumerate(values):
            where = f"inference.connections[{number}]"
            one = self._connection(value, where)
            if one and any(one.connection.id == other.connection.id for other in found):
                self._wrong(f"{where}.id", "another connection has this id")
            elif one:
                found.append(one)
        return tuple(found)

    def _connection(self, value: Any, where: str) -> ManagedConnection | None:
        from core.inference.connections import FIELD_DEFAULTS, InferenceConnection

        before = len(self.problems)
        part = self._part(value, where, "id", "locality_label", "consent", "thinks", *FIELD_DEFAULTS)
        if not isinstance(value, Mapping):
            return None
        for needed in ("id", "label", "base_url"):
            if needed not in part:
                self._wrong(f"{where}.{needed}", "it is needed")
        name = self._value(part, where, "id", _id, "")
        fields = {key: self._value(part, where, key, _field(key), default) for key, default in FIELD_DEFAULTS.items()}
        if fields["client_key_file"] and not fields["client_cert_file"]:
            self._wrong(f"{where}.client_cert_file", "it is needed with client_key_file")
        label = self._value(part, where, "locality_label", _name, "")
        consent = self._value(part, where, "consent", _consent, False)
        thinks = self._value(part, where, "thinks", _yes_or_no, False)
        if len(self.problems) > before:
            return None
        self._unused_in(part.get("auth", {}), fields["auth"], f"{where}.auth")
        if thinks and not fields["model"]:
            self.ignored.append(f"{where}.thinks")  # of which model?
            thinks = False
        return ManagedConnection(InferenceConnection(id=MANAGED + name, **fields), label, consent, thinks)

    def _unused_in(self, auth: Mapping[str, Any], kept: AuthSpec, where: str) -> None:
        """Note what the sign-in doesn't use, such as a key: a policy is no place for one."""
        self.ignored += [f"{where}.{_shown(key)}" for key in auth if key != "type" and not vars(kept).get(key)]


# ---------------------------------------------------------------- one value; the text of a ``ValueError`` doesn't repeat it


def _field(name: str) -> Callable[[Any], Any]:
    from core.inference.capabilities import SERVER_TYPES
    from core.inference.connections import checked_field

    def checked(value: Any) -> Any:
        if value is None:  # which would be the default, for one of the user's own
            raise ValueError("it has no value; leave the key out instead")
        if name in ("label", "base_url", "model", "helper_model"):
            _name(value, longest=_LONGEST_NAME if name == "label" else 1_000)
        elif name in _PATHS:
            return _path(value)
        elif name == "server_type" and value not in ("auto", *SERVER_TYPES):
            raise ValueError(f"one of auto, {', '.join(SERVER_TYPES)} is needed")
        try:
            return checked_field(name, value)
        except ValueError as e:
            raise ValueError(str(e).removeprefix(f"{name}: ")) from None

    return checked


def _text(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("text is needed")
    return value.strip()


def _name(value: Any, *, longest: int = _LONGEST_NAME) -> str:
    """It is shown to the user, on one line."""
    text = _text(value)
    if len(text) > longest or not text.isprintable():
        raise ValueError(f"one line with at most {longest} characters is needed")
    return text


def _id(value: Any) -> str:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError("up to 64 letters, digits, dots, hyphens and underscores are needed")
    return value


def _yes_or_no(value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError("true or false is needed")
    return value


def _engine(value: Any) -> str:
    if value not in ENGINES:
        raise ValueError(f"one of {', '.join(ENGINES)} is needed")
    return value


def _consent(value: Any) -> bool:
    if value not in ("ask", "preacknowledged"):
        raise ValueError("ask or preacknowledged is needed")
    return value == "preacknowledged"


def _host(value: Any) -> str:
    host = _text(value).lower().removesuffix(".")
    if not _HOST.fullmatch(host) or ".." in host:
        raise ValueError("the name or the address of a computer is needed, without http:// and without a port")
    return host


def _path(value: Any) -> str:
    """The whole path. The check may run on another system than the one that the policy is for."""
    text = _name(value, longest=1_000)
    if not (text.startswith("~") or PurePosixPath(text).is_absolute() or PureWindowsPath(text).is_absolute()):
        raise ValueError("the whole path is needed")
    return text


def _join(where: str, key: str) -> str:
    return f"{where}.{key}" if where else key


def _shown(key: Any) -> str:
    """A key's name for a message: somebody may have put anything there."""
    text = "".join(c for c in str(key) if c.isprintable())
    return text if len(text) <= 40 else f"{text[:40]}…"
