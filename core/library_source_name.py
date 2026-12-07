"""The Library name a document file is stored under."""

from __future__ import annotations

import re
from pathlib import Path

# A run of control characters (line breaks, tabs, …) or Unicode line and
# paragraph separators, with the whitespace around it.
_BREAK_RUN_RE = re.compile(r"\s*[\x00-\x1f\x7f-\x9f  ]+\s*")


def library_source_name(path: Path | str) -> str:
    """``path``'s file name, each run of line breaks or control characters made one space.

    Such names come from saving a document under its multi-line title. Kept as
    they are, they show broken in the Library and are easy to mangle on the way
    back: a chat attachment whose whitespace was collapsed found none of its
    document's rows. A run at either end of the name, or next to its extension,
    is dropped. Every place that matches a file against the Library (ingest,
    the duplicate check, the chat attachment) must use this name.
    """
    p = Path(path)
    name = p.name
    suffix = p.suffix
    stem = name[: len(name) - len(suffix)]
    clean_stem = _clean_part(stem)
    if not clean_stem:
        return name
    return clean_stem + _clean_part(suffix)


def _clean_part(text: str) -> str:
    def _replace(match: re.Match[str]) -> str:
        at_edge = match.start() == 0 or match.end() == len(text)
        return "" if at_edge else " "

    return _BREAK_RUN_RE.sub(_replace, text)
