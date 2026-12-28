"""Rules for the addresses of servers (external inference plan, §5.16, C22c; CD80).

    https://llm.example.com/v1      this scheme, host and port, and paths that begin with the part ``v1``
    https://*.example.com           every host below example.com, but not example.com itself
    http://127.0.0.1:*              any port

What can't be read exactly is no rule: one that looks right and allows more would be worse than none.
"""
from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass
from functools import lru_cache
from urllib.parse import unquote, urlsplit

_RULE = re.compile(r"(https?)://(\*\.)?(\[[0-9a-f:.]+\]|[a-z0-9._-]+)(?::(\*|[0-9]{1,5}))?(/[^\s?#\\*]*)?", re.ASCII | re.IGNORECASE)
_NAME = re.compile(r"[a-z0-9_]([a-z0-9_-]*[a-z0-9_])?(\.[a-z0-9_]([a-z0-9_-]*[a-z0-9_])?)*")
_OWN_PORT = {"http": 80, "https": 443}
_LOOKS_LIKE = "a web address is needed, such as https://llm.example.com/v1. “*” can only stand for the port, or in front of the host as “*.”"


@dataclass(frozen=True)
class _Rule:
    scheme: str
    host: str
    below: bool  # only the hosts below this one
    port: int | None  # None: any
    path: tuple[str, ...]


def plain_host(host: str) -> str:
    """A host as it is asked for, to compare it: small letters, without a dot at the end, an IPv6 address in its short form, and
    other scripts as the network has them. Empty when it is none."""
    host = host.lower().removesuffix(".")
    try:
        return str(ipaddress.ip_address(host))
    except ValueError:
        pass
    if not host.isascii():
        import idna  # as httpx does it

        try:
            host = idna.encode(host).decode("ascii")
        except idna.IDNAError:
            return ""
    return host if _NAME.fullmatch(host) else ""


def has_dots(path: str) -> bool:
    """Whether a part of the path is “.” or “..”, however it is written. It would lead elsewhere than it says: some servers and
    ``httpx`` follow it (CV104)."""
    while (once := unquote(path)) != path:  # %252e
        path = once
    return any(part.partition(";")[0].strip() in (".", "..") for part in re.split(r"[/\\]", path))


@lru_cache(maxsize=256)
def _read(text: str) -> _Rule:
    found = _RULE.fullmatch(text)
    if not found:
        raise ValueError(_LOOKS_LIKE)
    scheme, below, host, port, path = found.groups(default="")
    in_brackets = host.startswith("[")
    scheme, host, path = scheme.lower(), plain_host(host.strip("[]")), path.rstrip("/")
    if not host or in_brackets is not (":" in host) or (below and (in_brackets or host.rpartition(".")[2].isdigit())):
        raise ValueError(_LOOKS_LIKE)
    if has_dots(path):
        raise ValueError("no part of the path can be “.” or “..”")
    number = None if port == "*" else int(port) if port else _OWN_PORT[scheme]
    if number is not None and not 0 < number < 65536:
        raise ValueError("a port is a number from 1 to 65535")
    return _Rule(scheme, host, bool(below), number, tuple(path.split("/")[1:]))


def checked_rule(text: str) -> str:
    """The rule as it was written. The text of a ``ValueError`` doesn't repeat it."""
    _read(text)
    return text


def fits(rule: str, url: str) -> bool:
    """Whether a connection's address is one of those that the rule allows. An address that can't be read is none."""
    one = _read(rule)
    try:
        parts = urlsplit(url)
        host, port = plain_host(parts.hostname or ""), parts.port or _OWN_PORT.get(parts.scheme)
    except ValueError:
        return False
    if not host or "@" in parts.netloc or parts.query or parts.fragment or has_dots(parts.path):
        return False
    path = tuple(parts.path.split("/")[1:])
    return (
        parts.scheme == one.scheme and (host.endswith(f".{one.host}") if one.below else host == one.host)
        and one.port in (None, port) and path[:len(one.path)] == one.path
    )
