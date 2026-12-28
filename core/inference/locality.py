"""Where a server is, and whether an address may be used without encryption (external inference plan, CD8, CD12, CD44, C13a)."""
from __future__ import annotations

import ipaddress
import socket
from dataclasses import dataclass
from enum import Enum
from urllib.parse import urlsplit

from core import policy
from core.policy import restrictions


class Locality(Enum):
    THIS_COMPUTER = "this_computer"
    PRIVATE = "private"
    INTERNET = "internet"
    UNKNOWN = "unknown"  # its name wasn't found; to be treated as the internet


# Python's own ``is_private`` leaves out 100.64/10 and takes in networks that nobody has at home.
_PRIVATE = [ipaddress.ip_network(n) for n in (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16",
    "169.254.0.0/16", "fe80::/10",  # link-local
    "100.64.0.0/10",  # shared by providers, and by Tailscale
    "fc00::/7",
)]
NOT_AN_ADDRESS = "This isn't a server's address. It looks like https://models.example.com/v1."
_FARTHEST_LAST = [Locality.THIS_COMPUTER, Locality.PRIVATE, Locality.INTERNET]
_known: dict[str, Locality] = {}  # for the session; a name can mean another server on another network


@dataclass(frozen=True)
class Problem:
    """What is wrong with an address, in words for the user."""

    kind: str  # not_encrypted, not_found, not_valid
    message: str
    refused: bool  # else it is a warning


def host_of(url: str) -> str:
    try:
        return (urlsplit(url).hostname or "").removesuffix(".")
    except ValueError:  # half an IPv6 address, for one
        return ""


def says_this_computer(host: str) -> bool:
    """Whether the address alone says so. It looks nothing up, so the UI thread may ask."""
    return host.lower().removesuffix(".") == "localhost" or _of_address(host) is Locality.THIS_COMPUTER


def classify(host: str, *, fresh: bool = False) -> Locality:
    """Where the host is. Looking up a name can take seconds: never on the UI thread. The answer is kept until
    ``forget``; ``fresh`` asks again."""
    host = host.lower().removesuffix(".")
    if says_this_computer(host):
        return Locality.THIS_COMPUTER
    place = _of_address(host) or (None if fresh else _known.get(host)) or _look_up(host)
    if place is Locality.UNKNOWN:
        _known.pop(host, None)
    else:
        _known[host] = place
    return place


def known(host: str) -> Locality | None:
    """Where the host is, if that is known without looking its name up."""
    host = host.lower().removesuffix(".")
    return Locality.THIS_COMPUTER if says_this_computer(host) else _of_address(host) or _known.get(host)


def forget(host: str) -> None:
    """After a failed connection: this computer may be on another network now."""
    _known.pop(host.lower().removesuffix("."), None)


def check_url(url: str) -> Problem | None:
    """What stands against sending chats and keys to this address, if anything (CD8). It looks the name up each time."""
    host = host_of(url)
    if not host:
        return Problem("not_valid", NOT_AN_ADDRESS, refused=True)
    if urlsplit(url).scheme == "https":
        return None
    place = classify(host, fresh=True)
    if place is Locality.THIS_COMPUTER:
        return None
    if place is Locality.UNKNOWN:
        return Problem("not_found", f"Can't find “{host}”. Check the address, and that this computer is online.", refused=True)
    who = policy.organisation(first=True)
    if restrictions.requires_tls():
        return Problem("not_encrypted", f"This address isn't encrypted (http://). {who} allows only addresses that start with https://.", refused=True)
    if place is Locality.PRIVATE:
        return Problem("not_encrypted", "This address isn't encrypted (http://). Others on the same network could read your chats "
                                        "and your key.", refused=False)
    if restrictions.allows_http(host):
        return Problem("not_encrypted", f"This address isn't encrypted (http://). {who} allows that for this server.", refused=False)
    return Problem("not_encrypted", "This address isn't encrypted (http://), and the server is on the internet. Use an address that "
                                    "starts with https://.", refused=True)


def _of_address(host: str) -> Locality | None:
    """Where an IP address is; None for a name."""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return None
    address = getattr(address, "ipv4_mapped", None) or address
    if address.is_loopback or address.is_unspecified:  # a connection to 0.0.0.0 stays here, too
        return Locality.THIS_COMPUTER
    return Locality.PRIVATE if any(address in network for network in _PRIVATE) else Locality.INTERNET


def _look_up(host: str) -> Locality:
    places = [_of_address(a) or Locality.INTERNET for a in _addresses(host)]
    return max(places, key=_FARTHEST_LAST.index, default=Locality.UNKNOWN)  # any of them may be used


def _addresses(host: str) -> list[str]:
    if not host:
        return []
    try:
        return [str(found[4][0]) for found in socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)]
    except (OSError, UnicodeError):
        return []
