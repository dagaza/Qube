"""The keys for the user's inference connections (external inference plan, §5.12, CD4, CD6, C9).

A key is kept in the system's keychain. Where there is none, or it refuses, it goes into
``~/.qube/secrets/inference.json``, which only the user may read and no backup takes. That file also says for each
connection where its key is. A key never gets into the settings, a log or a message.

A locked keychain can ask the user for a password and wait for the answer. So ``resolve``, ``store`` and ``forget`` may
take ``_WAIT_S``: never call them on the UI thread.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from core.paths import user_data_root

logger = logging.getLogger("Qube.Inference.Secrets")

KEYCHAIN, FILE = "keychain", "file"
_SERVICE = "Qube.Inference"  # and the connection's id as the user's name
_WAIT_S = 30.0
_COMMANDS = "agreed commands"  # beside the connections' ids: the token commands that may run on this computer (C16b)
_SHORTEST_REDACTED = 8  # a shorter key is a word like "none", and would tear holes in every text

_file = threading.RLock()
_keychain = threading.Lock()  # one question to the user at a time
_from_keychain: dict[str, str] = {}  # for the session: the keychain may ask the user each time
_seen: set[str] = set()
_lent: dict[str, str] = {}


class KeyProblem(Exception):
    """A key can't be used, read or kept. The text is for the user, and holds nothing of the key."""


def checked(key: str) -> str:
    """The key without spaces around it, as copying adds them. It has to fit into one header line."""
    key = key.strip()
    if not (key.isascii() and key.isprintable()):
        raise KeyProblem("The key has a line break or a character that no key has. Copy it again.")
    return key


def resolve(connection_id: str, *, env_var: str = "") -> str:
    """The connection's key: from the environment variable, else from where it was stored. Empty when there is none.

    Raises ``KeyProblem`` when there is one that can't be read.
    """
    key = (checked(os.environ.get(env_var, "")) if env_var else "") or _lent.get(connection_id, "")
    if not key:
        entry = _entry(connection_id)
        key = str(entry.get("key") or "") if entry.get("stored") == FILE else _keychain_key(connection_id, entry)
    remember(key)
    return key


@contextmanager
def lent(connection_id: str, key: str) -> Iterator[None]:
    """The connection has this key for a while, and nothing is kept: to test one that was typed and isn't saved."""
    _lent[connection_id] = checked(key)
    try:
        yield
    finally:
        del _lent[connection_id]


def store(connection_id: str, key: str) -> str:
    """Keep the key, and say where: ``KEYCHAIN`` or ``FILE``. Raises ``KeyProblem`` when it could be kept nowhere."""
    key = checked(key)
    if not key:
        raise KeyProblem("There is no key to keep.")
    remember(key)
    place = KEYCHAIN if _keychain_keeps(connection_id, key) else FILE
    try:
        with _file:
            _write({**_read(), connection_id: {"stored": place} | ({"key": key} if place == FILE else {})})
    except OSError as e:
        logger.warning("[Secrets] a key couldn't be kept: %s", type(e).__name__)
        raise KeyProblem("The key couldn't be saved: Qube can't write to its folder.") from None
    if place == KEYCHAIN:
        _from_keychain[connection_id] = key
    else:
        _from_keychain.pop(connection_id, None)
    return place


def where(connection_id: str) -> str:
    """``KEYCHAIN``, ``FILE``, or empty without a stored key. It asks no keychain, so the UI thread may call it."""
    place = _entry(connection_id).get("stored")
    return place if place in (KEYCHAIN, FILE) else ""


def forget(connection_id: str) -> bool:
    """Delete the key wherever it is, and the yes to a token command. False when a key may still be somewhere."""
    if agreed_command(connection_id):
        try:
            agree_to_command(connection_id, "")
        except OSError:
            pass
    if not _entry(connection_id):
        return True
    gone = _keychain_forgets(connection_id) or where(connection_id) == FILE  # an older one may be in the keychain, too
    _from_keychain.pop(connection_id, None)
    try:
        with _file:
            _write({i: e for i, e in _read().items() if i != connection_id})
    except OSError:
        gone = False
    if not gone:
        logger.warning("[Secrets] a key may not be deleted")
    return gone


def agreed_command(connection_id: str) -> str:
    """The fingerprint of the token command that the user agreed to, or empty. No backup has it, so a restored command asks again."""
    with _file:
        agreed = _read().get(_COMMANDS)
    return str(agreed.get(connection_id) or "") if isinstance(agreed, dict) else ""


def agree_to_command(connection_id: str, fingerprint: str) -> None:
    """Keep the user's yes, or with an empty fingerprint forget it."""
    with _file:
        entries = _read()
        agreed = entries.pop(_COMMANDS, None)
        agreed = {i: f for i, f in agreed.items() if i != connection_id} if isinstance(agreed, dict) else {}
        if fingerprint:
            agreed[connection_id] = fingerprint
        _write(entries | ({_COMMANDS: agreed} if agreed else {}))


def redact(text: str) -> str:
    """The text without any key that was used or stored in this session."""
    for key in sorted(_seen, key=len, reverse=True):
        text = text.replace(key, "[redacted credential]")
    return text


def remember(key: str) -> None:
    """Take this key, or token, out of every text from now on."""
    if len(key) >= _SHORTEST_REDACTED:
        _seen.add(key)


# ---------------------------------------------------------------- the keychain


def _backend() -> Any:
    import keyring  # slow, and missing in a source checkout that wasn't updated

    found = keyring.get_keyring()
    for one in (found, *getattr(found, "backends", ())):
        if hasattr(type(one), "persist"):
            one.persist = "local machine"  # Windows: else a company's account takes the key to other computers
    return found


def _ask(action: Callable[[Any], Any]) -> Any:
    """What the keychain answers. A keychain that is waiting for the user can't be interrupted, so it has its own thread."""
    answer: list[tuple[bool, Any]] = []
    done = threading.Event()

    def work() -> None:
        try:
            with _keychain:
                answer.append((True, action(_backend())))
        except Exception as e:  # each system has its own
            answer.append((False, e))
        finally:
            done.set()

    threading.Thread(target=work, name="qube-keychain", daemon=True).start()
    if not done.wait(_WAIT_S):
        raise TimeoutError
    ok, value = answer[0]
    if not ok:
        raise value
    return value


def _keychain_key(connection_id: str, entry: dict[str, Any]) -> str:
    if connection_id in _from_keychain:
        return _from_keychain[connection_id]

    def read(keychain: Any) -> str:
        key = _from_keychain.get(connection_id) or keychain.get_password(_SERVICE, connection_id) or ""
        if key:
            _from_keychain[connection_id] = key  # here, so that an answer that comes too late serves the next turn
        return key

    try:
        key = _ask(read)
    except Exception as e:
        logger.warning("[Secrets] the keychain gave no key: %s", type(e).__name__)
        if not entry and not isinstance(e, TimeoutError):
            return ""  # nothing says that there is one
        raise KeyProblem("The key couldn't be read: the system's keychain is locked or doesn't answer. Unlock it, then ask again.") from None
    if key and not entry:  # the file was lost, the keychain wasn't
        try:
            with _file:
                _write({**_read(), connection_id: {"stored": KEYCHAIN}})
        except OSError:
            pass
    return key


def _keychain_keeps(connection_id: str, key: str) -> bool:
    """Whether the key is in the keychain now. It is read back: some keychains take a key and keep nothing."""

    def write(keychain: Any) -> bool:
        keychain.set_password(_SERVICE, connection_id, key)
        return keychain.get_password(_SERVICE, connection_id) == key

    try:
        return bool(_ask(write))
    except Exception as e:  # none there, locked, or the key is too long for it (Windows: 1,280 characters)
        logger.info("[Secrets] no use of the keychain: %s", type(e).__name__)
        return False


def _keychain_forgets(connection_id: str) -> bool:
    def delete(keychain: Any) -> bool:
        if keychain.get_password(_SERVICE, connection_id) is not None:
            keychain.delete_password(_SERVICE, connection_id)
        return True

    try:
        return bool(_ask(delete))
    except Exception as e:
        logger.info("[Secrets] the keychain didn't delete: %s", type(e).__name__)
        return False


# ---------------------------------------------------------------- the file


def _path() -> Path:
    return user_data_root() / "secrets" / "inference.json"


def _entry(connection_id: str) -> dict[str, Any]:
    with _file:
        entry = _read().get(connection_id)
    return entry if isinstance(entry, dict) else {}


def _read() -> dict[str, Any]:
    try:
        found = json.loads(_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def _write(entries: dict[str, Any]) -> None:
    """Whole or not at all, and never readable by others, not even for a moment."""
    path = _path()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.exists() and not _read() and path.stat().st_size > 2:
        os.replace(path, path.with_suffix(".damaged"))  # it may hold keys that the user can still save
    new = path.with_suffix(".new")
    new.unlink(missing_ok=True)
    try:
        with open(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(new, path)
    finally:
        new.unlink(missing_ok=True)
