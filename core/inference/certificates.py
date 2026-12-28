"""Whose word counts for a server's certificate (external inference plan, C15b and C15c, CD61).

The system's own list, with what a company's IT installed there. Beside it: the connection's file, and what ``SSL_CERT_FILE``
and ``SSL_CERT_DIR`` name. And the client certificate, for a server that wants to know who asks.
"""
from __future__ import annotations

import logging
import os
import re
import ssl
import sys
from pathlib import Path

import truststore

logger = logging.getLogger("Qube.LLM")

_BY_THE_SYSTEM = sys.platform in ("win32", "darwin")  # it checks a certificate itself; elsewhere OpenSSL does, with the system's list
_LONGEST_FILE = 10_000_000  # bytes; the lists of whole systems have a few 100,000
_IN_A_FOLDER = re.compile(r"[0-9a-fA-F]{8}\.\d")  # OpenSSL finds a certificate in a folder by such a name
_LISTS = (  # where systems keep theirs; as in truststore
    "/etc/ssl/cert.pem", "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem", "/etc/pki/tls/cert.pem", "/etc/ssl/certs/ca-certificates.crt",
    "/etc/ssl/ca-bundle.pem",
)
_REASONS = {  # OpenSSL's numbers, then those of Windows and of macOS
    "issuer": {2, 18, 19, 20, 21, 27} | {0x800B0109, 0x800B010A, 0x800B0112} | {-67843, -25318},
    "name": {62, 64} | {0x800B010F} | {-67602},
    "date": {9, 10} | {0x800B0101} | {-67818, -67819},
}

_ALERT = re.compile(r"alert (handshake failure|certificate required|no certificate|bad certificate|unsupported certificate|certificate revoked"
                    r"|certificate expired|certificate unknown|unknown ca|access denied)")


class FileUnusable(Exception):
    """A connection's file can't be used. The text is for the user, and doesn't repeat the path."""

    def __init__(self, text: str, about: str = "ca") -> None:
        super().__init__(text)
        self.about = about  # one of ``_FILES``


_FILES = {"ca": "certificate file", "cert": "client certificate file", "key": "key file"}


def checked(path: str) -> str:
    """The path as it is saved. Raises ``FileUnusable``. It reads the file."""
    path = _typed(path)
    if path:
        _load(ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT), path)
    return path


def checked_client(cert_file: str, key_file: str) -> tuple[str, str]:
    """The same for a client certificate and its key."""
    cert_file, key_file = _typed(cert_file), _typed(key_file)
    if key_file and not cert_file:
        raise FileUnusable("Choose the client certificate, too, or leave both empty.", "cert")
    if cert_file:
        show_client(ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT), cert_file, key_file)
    return cert_file, key_file


def _typed(path: str) -> str:
    return path.strip().strip('"').strip()  # Windows copies a path with quotes


def context(ca_file: str = "") -> ssl.SSLContext:
    """What checks the server's certificate. Raises ``FileUnusable``."""
    found = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    named = _from_the_environment()
    if named and not _BY_THE_SYSTEM:  # OpenSSL takes them in place of the system's list
        for place in _system_list():
            found.load_verify_locations(**place)
    for path in named:
        try:
            _load(found, path)
        except FileUnusable as e:  # it may have nothing to do with this server
            logger.warning("[LLM] a file that SSL_CERT_FILE or SSL_CERT_DIR names is left out: %s", e)
    if ca_file:
        _load(found, ca_file)
    return found


def show_client(to: ssl.SSLContext, cert_file: str, key_file: str = "") -> None:
    """Let a server that asks see the client certificate. Raises ``FileUnusable``."""
    cert_path, held = _read(cert_file, "cert")
    key_path = None
    if key_file:
        key_path, held = _read(key_file, "key")
    if b"PRIVATE KEY-----" not in held:
        raise FileUnusable("There is no key in the key file. It has a line with “PRIVATE KEY”." if key_file
                           else "There is no key in the client certificate file. Choose the key file, too.", "key")

    def locked() -> str:  # without this, OpenSSL asks for the password on the terminal, and waits
        raise FileUnusable("The key is protected with a password, which Qube can't use. Choose a copy of the key without one that only your "
                           "account can read.", "key" if key_file else "cert")

    try:
        to.load_cert_chain(cert_path, key_path, password=locked)
    except (OSError, ValueError) as e:  # ssl.SSLError is an OSError
        reason = getattr(e, "reason", None)
        logger.info("[LLM] a client certificate can't be used: %s", reason or type(e).__name__)
        if reason == "KEY_VALUES_MISMATCH":
            raise FileUnusable("The key doesn't belong to the client certificate.", "key" if key_file else "cert") from None
        raise FileUnusable("Qube can't use the client certificate and its key. One of the files may be damaged, or the key too weak.", "cert") from None


def version_of(path: str) -> tuple[int, int] | None:
    """Another one when the file has changed: a certificate is renewed while Qube runs."""
    try:
        now = os.stat(os.path.expanduser(path)) if path else None
    except (OSError, ValueError):
        return None
    return (now.st_mtime_ns, now.st_size) if now else None


def why_refused(error: ssl.SSLCertVerificationError, ca_file: str) -> str:
    """"issuer", "name", "date", "no_list" when this computer has no list at all, or "" when it isn't clear."""
    reason = next((r for r, codes in _REASONS.items() if getattr(error, "verify_code", None) in codes), "")
    if reason == "issuer" and not _BY_THE_SYSTEM and not _system_list():
        return "no_list"
    if reason == "issuer" and sys.platform == "win32" and (ca_file or _from_the_environment()):
        return ""  # truststore tells what the system's list says, not what was wrong with the file's
    return reason


def _read(path: str, about: str) -> tuple[str, bytes]:
    """The whole path of a PEM file, and what is in it."""
    what = _FILES[about]
    path = os.path.expanduser(path)
    if not os.path.isabs(path):
        raise FileUnusable(f"Enter the whole path of the {what}.", about)
    try:
        if os.path.isdir(path):
            raise FileUnusable(f"This is a folder. Choose the {what} itself.", about)
        with open(path, "rb") as file:
            data = file.read(_LONGEST_FILE)
    except FileNotFoundError:
        raise FileUnusable(f"The {what} isn't there any more, or its path is wrong.", about) from None
    except (OSError, ValueError) as e:
        raise FileUnusable(f"Qube can't read the {what} ({type(e).__name__}).", about) from None
    if b"-----BEGIN" in data:
        return path, data
    if data[:1] == b"\x30":  # how the binary formats begin
        raise FileUnusable(f"The {what} is in a binary format (DER, .p12 or .pfx). Qube needs a text file (PEM, in Windows “Base-64 encoded "
                           "X.509”), which begins with “-----BEGIN”.", about)
    raise FileUnusable(f"There is nothing in the {what} that Qube can use. It has to be a PEM file, which begins with “-----BEGIN”.", about)


def wants_client(error: ssl.SSLError | None) -> str:
    """"yes": the server refused for want of a client certificate, or refused the one it got. "maybe": it broke off without a
    reason, as with TLS 1.2. "": something else. Only a server that checks clients complains about a certificate."""
    said = _ALERT.search(re.sub(r"[ _]+", " ", f"{getattr(error, 'reason', '')} {error}").lower())
    return "" if not said else "maybe" if said[1] == "handshake failure" else "yes"


def _load(into: ssl.SSLContext, path: str) -> None:
    path, _data = _read(path, "ca")
    try:
        into.load_verify_locations(cafile=path)
    except (OSError, ValueError) as e:
        logger.info("[LLM] a certificate file can't be used: %s", getattr(e, "reason", None) or type(e).__name__)
        raise FileUnusable("Qube can't read a certificate in the certificate file. It may be damaged, or hold only a key.") from None


def _from_the_environment() -> list[str]:
    """Files. Those in a folder count one by one, for Windows and macOS don't look into it."""
    named = [f] if (f := os.environ.get("SSL_CERT_FILE")) else []
    for folder in filter(None, os.environ.get("SSL_CERT_DIR", "").split(os.pathsep)):
        named += _certificates_in(folder)
    return named


def _certificates_in(folder: str) -> list[str]:
    try:
        return sorted(str(p) for p in Path(folder).iterdir() if _IN_A_FOLDER.fullmatch(p.name))
    except OSError:
        return []


def _system_list() -> list[dict[str, str]]:
    """Where OpenSSL's systems keep the list, whatever the environment says. Empty: there is none."""
    own = ssl.get_default_verify_paths()
    found = [{"cafile": own.openssl_cafile}] if os.path.isfile(own.openssl_cafile) else []
    if _certificates_in(own.openssl_capath):
        found.append({"capath": own.openssl_capath})
    return found or [{"cafile": f} for f in _LISTS if os.path.isfile(f)][:1]
