"""What people type, say and read stays out of ``qube.log``: people attach it to feedback, and it is on by default.

A log call names the size of such a text (``size``). An error of a web request holds the whole address, with the question and
sometimes an API key in it: ``without_questions`` takes that out of every line of the file. The debug logs with files of their
own (``core.app_log_sink``) aren't covered: they say in Settings what they hold. Nor is the line about an @help question, which
``core.help_query_export`` reads.
"""
from __future__ import annotations

import re

_AFTER_THE_PATH = re.compile(r"(\burl: |https?://)([^\s?'\"<>]*)\?[^\s'\"<>]*", re.IGNORECASE)
_PATH = re.compile(r"(\burl: (?!https?://)|https?://[^\s/?'\"<>]+)/[^\s'\"<>]*", re.IGNORECASE)
_WEB_SOURCES = ("Qube.Knowledge", "Qube.Entity", "Qube.MCP")


def size(text: object) -> str:
    """How long a text is, to stand in a log in its place."""
    n = len(str(text or ""))
    return f"{n} character{'' if n == 1 else 's'}"


def without_questions(line: str, logger_name: str = "") -> str:
    """The line with each address cut at its "?". From a web source only the host stays, as some put the question in the path."""
    if logger_name.startswith(_WEB_SOURCES):
        line = _PATH.sub(r"\1/…", line)
    return _AFTER_THE_PATH.sub(r"\1\2?…", line)
