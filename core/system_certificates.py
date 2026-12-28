"""The certificates that the system trusts, for all of Qube and not only for its connections (external inference plan, C15d; CD30, CD64).

For company networks whose proxy opens encrypted connections and signs them with a certificate of the company's own. Off by
default, and nothing is changed then. ``apply`` has to run before anything opens a connection, so a change needs a restart.

Python's ``ssl`` covers downloads and knowledge sources. Web search uses ``curl_cffi``, which has an encryption of its own and
takes only a file (CV79): ``web_search_list`` writes one. It has none for macOS yet, where a program can't simply list what is trusted.
"""
from __future__ import annotations

import logging
import os
import re
import ssl
import sys
import tempfile
import threading
from collections.abc import Iterable, Iterator
from pathlib import Path

from core.paths import user_data_root

logger = logging.getLogger("Qube.Certificates")

COVERS_WEB_SEARCH = sys.platform != "darwin"
_ONE = re.compile(rb"-----BEGIN CERTIFICATE-----.+?-----END CERTIFICATE-----", re.DOTALL)
_FOR_SERVERS = "1.3.6.1.5.5.7.3.1"  # the use "server authentication", as Windows writes it
_NAMED_FILES = ("CURL_CA_BUNDLE", "REQUESTS_CA_BUNDLE")  # with SSL_CERT_FILE and SSL_CERT_DIR: what curl_cffi would take by itself

active = False  # whether this run of Qube uses them
_lock = threading.Lock()
_written: Path | None = None


def apply() -> None:
    """At the start of Qube, once. Without the setting it does nothing."""
    global active
    try:
        from core.app_settings import get_use_system_certificates

        if not get_use_system_certificates():
            return
        import truststore

        truststore.inject_into_ssl()
        active = True
    except Exception as e:  # Qube has to start whatever happens
        logger.warning("[Certificates] the system's certificates can't be used: %s", type(e).__name__)


def web_search_list() -> str:
    """The path of a file with the certificates for web search. Empty: it uses what it brings."""
    global _written
    if not active or not COVERS_WEB_SEARCH:
        return ""
    with _lock:
        if _written is None or not _written.is_file():
            try:
                _written = _write(_for_windows() if sys.platform == "win32" else _for_linux())
            except Exception as e:
                logger.warning("[Certificates] web search goes on without the system's certificates: %s", type(e).__name__)
                return ""
        return str(_written)


def _write(certificates: Iterable[bytes]) -> Path:
    found = list(dict.fromkeys(certificates))
    if not found:
        raise LookupError("no certificates")
    path = user_data_root() / "tmp" / "web_search_certificates.pem"
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, new = tempfile.mkstemp(dir=path.parent, prefix="certificates-")
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(b"\n".join(found) + b"\n")
        os.replace(new, path)
    finally:
        Path(new).unlink(missing_ok=True)
    logger.info("[Certificates] web search uses %d of the system's certificates", len(found))
    return path


def _for_linux() -> Iterator[bytes]:
    from core.inference.certificates import _certificates_in, _system_list

    for place in _system_list():
        for path in [place["cafile"]] if "cafile" in place else _certificates_in(place["capath"]):
            yield from _in_file(path)
    yield from _named()


def _for_windows() -> Iterator[bytes]:
    """The system's, and the usual public ones: Windows fetches those only when it needs them. Without what it distrusts."""
    import certifi

    distrusted = {der for der, *_ in ssl.enum_certificates("Disallowed")}
    for der, kind, uses in ssl.enum_certificates("ROOT"):
        if kind == "x509_asn" and (uses is True or _FOR_SERVERS in uses) and der not in distrusted:
            yield ssl.DER_cert_to_PEM_cert(der).strip().encode()
    for pem in _in_file(certifi.where()):
        if ssl.PEM_cert_to_DER_cert(pem.decode()) not in distrusted:
            yield pem
    yield from _named()


def _named() -> Iterator[bytes]:
    from core.inference.certificates import _from_the_environment

    for path in [*_from_the_environment(), *filter(None, map(os.environ.get, _NAMED_FILES))]:
        yield from _in_file(path)


def _in_file(path: str) -> list[bytes]:
    try:
        return [pem.replace(b"\r\n", b"\n") for pem in _ONE.findall(Path(path).read_bytes())]
    except OSError:
        return []
