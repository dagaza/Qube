"""A token that a program of the user's prints, for services whose tokens last an hour (external inference plan, §5.12, C16b; CD24).

The command is a list of words, run without a shell. It comes from the settings, so it runs only after the user agreed to it on
this computer: what they type counts as that, a command from a restored backup doesn't (CD68). An organisation's needs no question
(CD74). The token stays in memory.

``token`` can take ``_LONGEST_S``: never call it on the UI thread.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import psutil

from core import policy
from core.inference import secrets
from core.inference.connections import InferenceConnection

logger = logging.getLogger("Qube.Inference.Secrets")

_LONGEST_S = 30.0
_KEPT_S = 50 * 60  # when the command names no end
_EARLY_S = 60  # before the end
_LONGEST_TOKEN = 32_000
_LONGEST_COMPLAINT = 300
# Programs are often here, and an app that wasn't started from a terminal doesn't know these places.
_ALSO = ("/opt/homebrew/bin", "/usr/local/bin", "/snap/bin", "~/.local/bin", "~/bin", "~/google-cloud-sdk/bin")
_LOOKS_SECRET = re.compile(r"eyJ[\w-]+\.[\w-]+(\.[\w-]*)?|(?<=bearer )\S+|[\w+=~-]{40,}", re.IGNORECASE)


class CommandProblem(Exception):
    """There is no token. The text is for the user, without a token in it."""


class NotAgreed(CommandProblem):
    """The user hasn't agreed to this command on this computer. It didn't run."""


@dataclass(frozen=True)
class _Token:
    text: str = field(repr=False)
    until: float
    made: float


@dataclass
class _Run:
    """One run, for everybody who waits for it."""

    done: threading.Event = field(default_factory=threading.Event)
    token: _Token | None = None
    problem: str = "The command for the token takes too long."


_lock = threading.Lock()
_kept: dict[str, _Token] = {}  # by the fingerprint
_running: dict[str, _Run] = {}
_for_now: set[tuple[str, str]] = set()


# ---------------------------------------------------------------- whether it may run


def _fingerprint(connection: InferenceConnection) -> str:
    """The command, and what decides who gets the token."""
    what = [*urlsplit(connection.base_url)[:2], list(connection.auth.command), connection.proxy, connection.ca_file]
    return hashlib.sha256(json.dumps(what).encode()).hexdigest()


def given_by_administrator(connection: InferenceConnection) -> bool:
    """Whether the connection's command is in a policy that only an administrator can have written (CD74)."""
    given = policy.managed(connection.id)
    return bool(connection.auth.type == "token_command" and given and policy.current().trusted and _fingerprint(given.connection) == _fingerprint(connection))


def must_ask(connection: InferenceConnection) -> bool:
    """Whether the user has to agree to the connection's command first. The UI thread may ask."""
    if connection.auth.type != "token_command":
        return False
    if given_by_administrator(connection):
        return False
    mark = _fingerprint(connection)
    return (connection.id, mark) not in _for_now and secrets.agreed_command(connection.id) != mark


def agree(connection: InferenceConnection) -> None:
    """Keep the user's yes. Without a place for it, it counts until Qube closes."""
    mark = _fingerprint(connection)
    try:
        secrets.agree_to_command(connection.id, mark)
    except OSError as e:
        logger.warning("[Secrets] a yes to a token command couldn't be kept: %s", type(e).__name__)
        _for_now.add((connection.id, mark))


@contextmanager
def allowed(connection: InferenceConnection) -> Iterator[None]:
    """The command may run for a while, and nothing is kept: to test what was typed and isn't saved."""
    mark = (connection.id, _fingerprint(connection))
    _for_now.add(mark)
    try:
        yield
    finally:
        _for_now.discard(mark)


# ---------------------------------------------------------------- the token


def token(connection: InferenceConnection) -> str:
    """The token, from memory or from the command. Raises ``CommandProblem``."""
    if must_ask(connection):
        raise NotAgreed("Qube hasn't run the command for the token on this computer yet. Send a message, and it asks you first.")
    mark, command = _fingerprint(connection), connection.auth.command
    with _lock:
        kept = _kept.get(mark)
        if kept and time.time() < kept.until:
            return kept.text
        run = _running.get(mark)
        if run is None:
            run = _running[mark] = _Run()
            threading.Thread(target=_work, args=(run, mark, command), name="qube-token-command", daemon=True).start()
    run.done.wait(_LONGEST_S + 10)
    if run.token is None:
        raise CommandProblem(run.problem)
    return run.token.text


def refused(connection: InferenceConnection, text: str, *, since: float) -> bool:
    """The server doesn't take this token. Whether another try can help: not when the command has only just printed it."""
    with _lock:
        kept = _kept.get(_fingerprint(connection))
        if kept is None or kept.text != text:
            return True
        del _kept[_fingerprint(connection)]
        return kept.made < since


def _work(run: _Run, mark: str, command: Sequence[str]) -> None:
    try:
        found = _read(_execute(command))
        run.token = found
        if found.until > time.time():
            with _lock:
                _kept[mark] = found
    except CommandProblem as e:
        run.problem = str(e)
    except Exception as e:  # whoever waits has to hear of it
        logger.warning("[Secrets] the token command broke down: %s", type(e).__name__)
        run.problem = f"The command for the token couldn't be run ({type(e).__name__})."
    finally:
        with _lock:
            _running.pop(mark, None)
        run.done.set()


def _read(printed: str) -> _Token:
    """The token alone, or JSON: ``token`` and ``expires_at``, or what ``az account get-access-token`` prints."""
    text, end = printed.strip(), None
    if text.startswith("{"):
        try:
            found: Any = json.loads(text)
        except ValueError:
            raise CommandProblem("The command for the token printed something that Qube can't read.") from None
        text = next((v for name in ("token", "accessToken", "access_token") if isinstance(v := found.get(name), str)), "").strip()
        end = _end(found)
    secrets.remember(text)
    if not text:
        raise CommandProblem("The command for the token printed no token.")
    if len(text) > _LONGEST_TOKEN or not text.isascii() or not text.isprintable() or " " in text:
        raise CommandProblem("The command for the token printed more than a token. It has to print the token alone, or JSON with “token”.")
    now = time.time()
    return _Token(text, now + _KEPT_S if end is None else end - _EARLY_S, now)


def _end(found: Mapping[str, Any]) -> float | None:
    end = found.get("expires_at", found.get("expires_on"))
    if isinstance(end, (int, float)) and not isinstance(end, bool):
        return float(end)
    if isinstance(end, str) and end.isdecimal():
        return float(end)
    try:
        when = datetime.fromisoformat(str(end))
    except ValueError:
        return None
    return (when if when.tzinfo else when.replace(tzinfo=timezone.utc)).timestamp()


# ---------------------------------------------------------------- the command


def _execute(command: Sequence[str]) -> str:
    """What the command prints."""
    environment = _environment()
    program = shutil.which(os.path.expanduser(command[0]), path=environment.get("PATH"))
    name = re.split(r"[/\\]", command[0])[-1]
    if program is None:
        raise CommandProblem(f"Qube can't find the program “{name}” for the token. Enter its whole path in the command.")
    logger.info("[Secrets] running %s for a token", name)
    try:
        process = subprocess.Popen(
            [program, *command[1:]], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=Path.home(), env=environment,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, ValueError) as e:
        raise CommandProblem(f"Qube can't start the program “{name}” for the token ({type(e).__name__}).") from None
    try:
        out, complaint = process.communicate(timeout=_LONGEST_S)
    except subprocess.TimeoutExpired:
        _end_all(process)
        raise CommandProblem(f"The command for the token didn't finish within {_LONGEST_S:.0f} s. It may be waiting for you to sign in: run it in a "
                             "terminal once.") from None
    printed = out.decode("utf-8", "replace")
    if process.returncode:
        for word in printed.split():
            if len(word) >= 20:
                secrets.remember(word.strip("\"',"))
        said = masked(complaint.decode("utf-8", "replace"))
        logger.warning("[Secrets] %s gave no token: exit code %s", name, process.returncode)
        raise CommandProblem(f"The command for the token failed{f': {said}' if said else f' (exit code {process.returncode}).'}")
    return printed


def _end_all(process: subprocess.Popen[bytes]) -> None:
    """With the programs that it started: ``az`` is a script that starts Python."""
    try:
        family = [*psutil.Process(process.pid).children(recursive=True), psutil.Process(process.pid)]
    except psutil.Error:
        family = []
    for one in family:
        try:
            one.kill()
        except psutil.Error:
            pass
    try:
        process.communicate(timeout=2)
    except (subprocess.TimeoutExpired, OSError, ValueError):
        pass


def _environment() -> dict[str, str]:
    """The user's own, without the libraries that Qube's bundle and llama.cpp put in front, and with a few more places for programs."""
    found = dict(os.environ)
    bundle = getattr(sys, "_MEIPASS", None)

    def not_ours(places: str) -> list[str]:
        return [p for p in places.split(os.pathsep) if p and "llama_cpp" not in Path(p).parts and not (bundle and Path(p).is_relative_to(bundle))]

    for name in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):
        places = not_ours(found.pop(f"{name}_ORIG", found.get(name, "")))
        found.pop(name, None)
        if places:
            found[name] = os.pathsep.join(places)
    path = not_ours(found.get("PATH", ""))
    if sys.platform != "win32":
        path += [p for p in map(os.path.expanduser, _ALSO) if p not in path and os.path.isdir(p)]
    found["PATH"] = os.pathsep.join(path)
    return found


def masked(text: str) -> str:
    """One line of a program's complaint, without anything that looks like a token."""
    line = _LOOKS_SECRET.sub("…", " ".join(secrets.redact(text).split()))
    return line if len(line) <= _LONGEST_COMPLAINT else line[:_LONGEST_COMPLAINT].rstrip() + "…"


# ---------------------------------------------------------------- as the user types it


_FOR_A_SHELL = {"|", "||", "&", "&&", ";", ">", ">>", "<"}


def split(line: str) -> tuple[str, ...]:
    """The words of a command line. The text of its ``ValueError`` is for the user.

    Quotes hold words together. A backslash is a backslash, as Windows' paths need it.
    """
    reader = shlex.shlex(line.strip(), posix=True, punctuation_chars=False)
    reader.whitespace_split, reader.escape, reader.commenters = True, "", ""
    try:
        words = tuple(reader)
    except ValueError:
        raise ValueError("A quotation mark is missing in the command.") from None
    if _FOR_A_SHELL & set(words):
        raise ValueError("Qube runs one program, without a shell: “|”, “>”, “;” and “&” don't work. Put them into a script, and enter that.")
    return words


def join(words: Sequence[str]) -> str:
    """The line that ``split`` takes apart again."""
    def quoted(word: str) -> str:
        if word and not re.search(r"[\s\"']", word) and word not in _FOR_A_SHELL:
            return word
        return "\"" + word.replace("\"", "\"'\"'\"") + "\""

    return " ".join(map(quoted, words))
