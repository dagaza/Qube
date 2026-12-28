"""Where an organisation's policy can be (external inference plan, §5.16, C21a; CD14, CD70).

The first one found is the policy, also when it can't be used: else a second one, or none, would quietly take its place. What
counts as an organisation's is only what an administrator must have written. ``QUBE_POLICY_FILE`` is for trying a policy
out, so it comes last and is never trusted.
"""
from __future__ import annotations

import os
import stat
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.policy.document import read

VARIABLE = "QUBE_POLICY_FILE"
CHANNELS = {"registry": "Windows registry", "profile": "configuration profile", "file": "policy file of this computer", "variable": f"file that {VARIABLE} names"}

REGISTRY_KEY = r"SOFTWARE\Policies\dagaza\Qube"
REGISTRY_VALUE = "Policy"
# In the order in which they are looked for.
FILES: dict[str, tuple[tuple[str, str], ...]] = {
    "darwin": (("profile", "/Library/Managed Preferences/com.dagaza.Qube.plist"), ("file", "/Library/Application Support/Qube/policy.json")),
    "linux": (("file", "/etc/qube/policy.json"),),
}

_LARGEST = 1024 * 1024
_LONGEST_S = 5.0  # for a share that doesn't answer
_NOT_ADMINS = "Somebody who isn't an administrator could have written it: the file and all its folders have to belong to root, and only root may write them"


@dataclass(frozen=True)
class Found:
    channel: str  # one of ``CHANNELS``
    content: Any = None  # what ``document.check`` takes
    trusted: bool = False
    problem: str = ""  # why it can't be used, for the user and the log


def find() -> Found | None:
    return _of_the_computer() or _named_by_the_variable()


def _of_the_computer() -> Found | None:
    if sys.platform == "win32":
        return _from_registry()
    for channel, path in FILES.get(sys.platform, ()):
        found = _from_file(channel, path)
        if found:
            return found
    return None


# ---------------------------------------------------------------- Windows


def _from_registry(root: int | None = None, key: str | None = None) -> Found | None:
    """Only administrators can write there. A file in %ProgramData% isn't looked at: anybody can put one there (CV99)."""
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE if root is None else root, key or REGISTRY_KEY) as opened:
            value, kind = winreg.QueryValueEx(opened, REGISTRY_VALUE)
    except FileNotFoundError:
        return None
    except OSError as e:
        return Found("registry", problem=f"It can't be read ({type(e).__name__})")
    if kind != winreg.REG_SZ or not isinstance(value, str):
        return Found("registry", problem=f"The value {REGISTRY_VALUE} has to be of the type REG_SZ")
    return Found("registry", read(value.encode("utf-8", "surrogatepass")), trusted=True)


# ---------------------------------------------------------------- macOS and Linux


def _from_file(channel: str, path: str) -> Found | None:
    try:
        if not os.path.lexists(path):
            return None
        real = os.path.realpath(path)
        with open(os.open(real, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)), "rb") as file:
            status = os.fstat(file.fileno())  # of what is read, whatever happens to the path meanwhile
            if not stat.S_ISREG(status.st_mode):
                return Found(channel, problem="It isn't a file")
            folders = {folder for start in (path, real) for folder in Path(start).parents}  # whoever can write one can replace the file
            if not all(map(_only_admins_write, (status, *map(os.stat, folders)))):
                return Found(channel, problem=_NOT_ADMINS)
            raw = file.read(_LARGEST + 1)
    except OSError as e:
        return Found(channel, problem=f"It can't be read ({type(e).__name__})")
    return _with_content(channel, raw, trusted=True)


def _only_admins_write(status: os.stat_result) -> bool:
    # On macOS the group of the administrators can write some folders of the system.
    admins = (0, 80) if sys.platform == "darwin" else ()
    return status.st_uid == 0 and not status.st_mode & stat.S_IWOTH and (not status.st_mode & stat.S_IWGRP or status.st_gid in admins)


# ---------------------------------------------------------------- the variable


def _named_by_the_variable() -> Found | None:
    named = os.environ.get(VARIABLE, "").strip().strip('"').strip()
    if not named:
        return None
    answer: list[Found] = []

    def work() -> None:
        try:
            with open(os.path.expanduser(named), "rb") as file:
                answer.append(_with_content("variable", file.read(_LARGEST + 1), trusted=False))
        except (OSError, ValueError) as e:
            answer.append(Found("variable", problem=f"It can't be read ({type(e).__name__})"))

    reader = threading.Thread(target=work, name="qube-policy", daemon=True)
    reader.start()
    reader.join(_LONGEST_S)
    return answer[0] if answer else Found("variable", problem=f"It can't be read within {_LONGEST_S:.0f} s")


def _with_content(channel: str, raw: bytes, *, trusted: bool) -> Found:
    if len(raw) > _LARGEST:
        return Found(channel, problem="It is larger than 1 MB")
    return Found(channel, read(raw), trusted)
