"""Which proxy leads to a server, if any: as this computer has it set up, or as the user chose (external inference plan, C15a, C15g, CV77).

``httpx`` could choose one itself, but it misses the exceptions that Windows and macOS keep, and ranges of addresses.
"""
from __future__ import annotations

import ipaddress
import re
from urllib.parse import urlsplit
from urllib.request import getproxies, proxy_bypass


class ProxyUnusable(Exception):
    """The system sends this server through a proxy that Qube can't use."""

    def __init__(self, socks_at: str = "") -> None:
        super().__init__()
        self.socks_at = socks_at  # where the SOCKS proxy is; empty: the proxy's address isn't valid


NO_PROXY = "none"
_HOST = re.compile(r"[\w.-]+|[0-9a-f:.]+(%\w+)?")


def checked_choice(value: str) -> str:
    """A connection's proxy as it is saved: "" for the system's, ``NO_PROXY``, or an address. Raises like ``checked_address``."""
    mode = value.strip().lower()
    return mode if mode in ("", NO_PROXY) else checked_address(value)


def checked_address(value: str) -> str:
    """A proxy's address. The text of the ``ValueError`` is for the user.

    One that holds a password is refused: it would end up in the settings file and in backups.
    """
    value = value.strip()
    if "@" in value:
        raise ValueError("Leave the name and the password out of the proxy's address. A proxy that wants a sign-in works only as your system's proxy.")
    try:
        parts = urlsplit(_checked(value))
    except ProxyUnusable as e:
        if e.socks_at:
            raise ValueError("Qube can't use a SOCKS proxy. Ask whoever runs your network for an HTTP proxy.") from None
        raise ValueError(_NOT_A_PROXY) from None
    if parts.path not in ("", "/") or parts.query or parts.fragment or not _HOST.fullmatch(parts.hostname or ""):
        raise ValueError(_NOT_A_PROXY)
    return f"{parts.scheme}://{parts.netloc}"


_NOT_A_PROXY = "This isn't a proxy's address. It looks like http://proxy.example.com:3128."


def proxy_for(url: str, chosen: str = "") -> str | None:
    """The proxy's address, None when the server is asked directly. Raises ``ProxyUnusable``.

    The address can hold a password: only ``place_of`` may be shown or logged. Ask before each request, for the answer
    changes with the network. Never for a server on this computer. ``chosen`` is the connection's own choice, which comes
    before the system's proxy and its exceptions.
    """
    if chosen:
        return None if chosen == NO_PROXY else chosen
    try:
        parts = urlsplit(url)
        host, port = (parts.hostname or "").removesuffix("."), parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError:  # no request can be sent there anyway
        return None
    proxies = getproxies()
    proxy = proxies.get(parts.scheme) or proxies.get("all")
    if not proxy or _excepted(parts.scheme, host, port, proxies.get("no") or "") or _system_excepts(host):
        return None
    return _checked(proxy)


def place_of(proxy: str) -> str:
    """The proxy's host and port, without a name and a password."""
    return urlsplit(proxy).netloc.rpartition("@")[2]


def _checked(proxy: str) -> str:
    if "://" not in proxy:
        proxy = f"http://{proxy}"
    try:
        parts = urlsplit(proxy)
        valid = bool(parts.hostname) and parts.port != 0
    except ValueError:
        raise ProxyUnusable from None
    if not valid or "@" in parts.path + parts.query + parts.fragment:  # a password with a "/" ends the host too early
        raise ProxyUnusable
    if parts.scheme.startswith("socks"):
        raise ProxyUnusable(place_of(proxy))
    if parts.scheme not in ("http", "https"):
        raise ProxyUnusable
    return proxy


def _system_excepts(host: str) -> bool:
    try:
        return bool(proxy_bypass(f"[{host}]" if ":" in host else host))
    except (OSError, ValueError):
        return False


def _excepted(scheme: str, host: str, port: int, listed: str) -> bool:
    """Whether ``NO_PROXY`` names the server: by its name, a domain, an address or a range, each also with a port."""
    for entry in re.split(r"[,\s]+", listed.lower()):
        only_for, _, entry = entry.rpartition("://")
        if only_for and only_for != scheme:
            continue
        if entry == "*" or _in_range(host, entry):
            return True
        name, colon, only_port = entry.rpartition(":")
        if colon and only_port.isdigit() and (":" not in name or name.endswith("]")):
            if int(only_port) != port:
                continue
            entry = name
        domain = entry.strip("[]").lstrip("*").lstrip(".")
        if domain and (host == domain or host.endswith(f".{domain}")):
            return True
    return False


def _in_range(host: str, entry: str) -> bool:
    try:
        return ipaddress.ip_address(host) in ipaddress.ip_network(entry, strict=False)
    except ValueError:  # one of them is a name
        return False
