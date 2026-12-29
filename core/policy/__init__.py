"""What an organisation has set up for Qube on this computer (external inference plan, §5.16, C21a; CD70, CD71).

It is read once, before anything else, for certificates and the first models depend on it. So nothing here may need the
settings or Qt. Qube never writes a policy.
"""
from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from core.policy import sources
from core.policy.document import MANAGED, ManagedConnection, Policy, check, read

__all__ = ["MANAGED", "ManagedConnection", "Policy", "State", "check_file", "check_requested", "current", "default", "log_state", "managed", "organisation", "state"]

logger = logging.getLogger("Qube.Policy")

CHECK_FLAG = "--check-policy"

@dataclass(frozen=True)
class State:
    """What became of the policy. ``policy`` is empty when there is none, and when ``problems`` say why it isn't used."""

    policy: Policy = Policy()
    channel: str = ""  # one of ``sources.CHANNELS``; empty: there is no policy
    problems: tuple[str, ...] = ()  # each names a key, never what it holds
    ignored: tuple[str, ...] = field(default=())  # keys that this version doesn't know


_lock = threading.Lock()
_kept: State | None = None


def state() -> State:
    """The policy as it was when Qube started: a change needs a restart (CD71)."""
    global _kept
    with _lock:
        if _kept is None:
            try:
                _kept = _read()
            except Exception as e:  # Qube has to start whatever happens
                _kept = State(channel="unknown", problems=(f"Looking for it failed ({type(e).__name__})",))
        return _kept


def current() -> Policy:
    """What counts now. Empty without a policy, and when it can't be used."""
    return state().policy


def managed(connection_id: str) -> ManagedConnection | None:
    """The organisation's connection with this id."""
    if not connection_id.startswith(MANAGED):
        return None
    return next((m for m in current().connections if m.connection.id == connection_id), None)


def default() -> ManagedConnection | None:
    """The connection for whoever has not chosen one (CD73)."""
    return managed(current().default_connection)


def organisation(*, first: bool = False) -> str:
    """How a text names it. ``first``: at the beginning of a sentence."""
    return current().organisation or ("Your organisation" if first else "your organisation")


def _read() -> State:
    found = sources.find()
    if found is None:
        return State()
    if found.problem:
        return State(channel=found.channel, problems=(found.problem,))
    checked = check(found.content)
    if checked.problems:
        return State(channel=found.channel, problems=checked.problems, ignored=checked.ignored)
    return State(replace(checked.policy, trusted=found.trusted), found.channel, ignored=checked.ignored)


def log_state() -> None:
    """One line, once the log is open. Not the organisation's name, nor a path: that can hold the user's."""
    now = state()
    if not now.channel:
        return
    if now.problems:
        logger.warning("[Policy] the one from the %s isn't used: %s", sources.CHANNELS.get(now.channel, now.channel), "; ".join(now.problems))
    else:
        logger.info("[Policy] from the %s, with %d connections", sources.CHANNELS[now.channel], len(now.policy.connections))
    from core.policy import restrictions  # it needs the licence, and so more of Qube than ``state``

    if restrictions.lacks_license():
        logger.warning("[Policy] its restrictions need a Team license, so they aren't enforced")
    elif restrictions.shut_out(now.policy):
        logger.warning("[Policy] its restrictions don't allow %d of its own connections", len(restrictions.shut_out(now.policy)))
    if now.ignored:
        logger.warning("[Policy] keys that this version doesn't know: %s", ", ".join(now.ignored))


# ---------------------------------------------------------------- for administrators, before they roll it out


def check_requested(argv: Sequence[str]) -> bool:
    return CHECK_FLAG in argv


def check_file(argv: Sequence[str]) -> int:
    """``Qube --check-policy <file> [<result.txt>]``. 0: Qube could use the file. A Windows program has nowhere to print, so there
    is the second file."""
    args = list(argv)[list(argv).index(CHECK_FLAG) + 1:]
    lines, ok = _verdict(args[0]) if args else ([f"Name a file: {CHECK_FLAG} policy.json result.txt"], False)
    text = "\n".join(lines) + "\n"
    try:
        print(text, end="")
    except Exception:  # noqa: BLE001 - no console, or one that can't show a character
        pass
    if len(args) > 1:
        Path(args[1]).write_text(text, encoding="utf-8")
    return 0 if ok else 1


def _verdict(path: str) -> tuple[list[str], bool]:
    try:
        content = read(Path(path).read_bytes())
    except OSError as e:
        return [f"The file can't be read ({type(e).__name__})."], False
    checked = check(content)
    lines = [f"Not known in this version, ignored: {key}" for key in checked.ignored]
    if checked.problems:
        return [f"Qube can't use this policy. Problems: {len(checked.problems)}", *(f"- {p}" for p in checked.problems), *lines], False
    names = [managed.connection.id.partition(":")[2] for managed in checked.policy.connections]
    return ["Qube can use this policy.", f"Connections: {', '.join(names) or 'none'}", *_shut_out(checked.policy), *_about_its_license(checked.policy), *lines], True


def _shut_out(found: Policy) -> list[str]:
    from core.policy.restrictions import shut_out

    return [f"Connection {one}: allowed_base_urls or require_tls doesn't allow its address, so nobody can use it." for one in shut_out(found)]


def _about_its_license(found: Policy) -> list[str]:
    """Whether the licence counts, and whether the restrictions do: an error there shows only after the roll-out."""
    from core.licensing.store import check_serial
    from core.policy.restrictions import covered

    document, problem = check_serial(found.license) if found.license else (None, "")
    lines = []
    if document:
        lines.append(f"License: {document.tier.value.title()}, {f'valid until {document.expires.date().isoformat()}' if document.expires else 'without an end'}")
    elif problem:
        lines.append(f"License: it doesn't count. {problem}")
    if not covered(found, document):
        lines.append("Restrictions: they need a Qube Team license, which this policy doesn't bring. They count only for users who have one.")
    return lines
