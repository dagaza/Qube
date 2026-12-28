"""The first models from a folder instead of the internet (external inference plan, C15e; CV28, CD29, CD63).

``QUBE_MODEL_SOURCE_DIR`` names a folder or a share that is laid out like the ``models`` folder of a finished installation. What is
there is copied, what isn't is downloaded as without the variable. An organisation's policy can name one, too; the variable comes first. A share can take long to answer: not on the UI thread.
"""
from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable
from pathlib import Path

from core import policy
from core.app_settings import get_llm_models_dir
from core.paths import models_root

logger = logging.getLogger("Qube.Bootstrap.ModelFolder")

VARIABLE = "QUBE_MODEL_SOURCE_DIR"
SHOWN_AS = "your folder with models"
_PIECE = 4 * 1024 * 1024

_lock = threading.Lock()
_missed: dict[str, None] = {}  # what was looked for in vain; in order


def folder() -> Path | None:
    named = _by_the_variable() or policy.current().model_source_dir
    return Path(os.path.expanduser(named)) if named else None


def _by_the_variable() -> str:
    return os.environ.get(VARIABLE, "").strip().strip('"').strip()


def described() -> str:
    """Who named the folder, for an error."""
    return f"the folder that {VARIABLE} names" if _by_the_variable() else "your organisation's folder with models"


def _names(dest: Path) -> list[Path]:
    """Where a file of this installation is in the folder. The user may keep the language models elsewhere: there they are in ``llm``."""
    found = []
    for root, name in ((models_root(), ""), (Path(get_llm_models_dir()), "llm")):
        try:
            found.append(Path(name) / dest.relative_to(root))
        except ValueError:
            pass
    return found


def _find(dest: Path) -> tuple[Path, int] | None:
    """The file in the folder, and its size. An empty one isn't there."""
    source = folder()
    for name in _names(dest) if source else ():
        try:
            size = (source / name).stat().st_size if (source / name).is_file() else 0
        except OSError as e:
            logger.warning("[Models] %s can't be read in the folder with models: %s", name.as_posix(), type(e).__name__)
            continue
        if size:
            return source / name, size
    return None


def size_of(*files: Path) -> int | None:
    """The size of all these files together, or None unless the folder has every one."""
    found = [_find(dest) for dest in files]
    return sum(size for _, size in found) if found and all(found) else None


def copy(dest: Path, on_start: Callable[[int], None], on_bytes: Callable[[int], None]) -> bool:
    """Whether ``dest`` is there now, whole, from the folder. False when it has to be downloaded.

    Raises ``OSError`` when it can't be written: a download couldn't be, either.
    """
    if folder() is None:
        return False
    found = _find(dest)
    if found is None:
        _miss(dest, "isn't there")
        return False
    source, size = found
    part = dest.with_suffix(dest.suffix + ".part")
    done = 0
    try:
        try:
            reader = open(source, "rb")
        except OSError as e:
            _miss(dest, type(e).__name__)
            return False
        with reader, open(part, "wb") as writer:
            on_start(size)
            while True:
                try:
                    piece = reader.read(_PIECE)
                except OSError as e:  # the share has gone
                    _miss(dest, type(e).__name__)
                    return False
                if not piece:
                    break
                writer.write(piece)
                done += len(piece)
                on_bytes(len(piece))
        if done != size:  # somebody is still copying it there
            _miss(dest, "changed while it was read")
            return False
        os.replace(part, dest)
    finally:
        part.unlink(missing_ok=True)
    logger.info("[Models] %s copied from the folder with models", dest.name)
    return True


def _miss(dest: Path, why: str) -> None:
    name = next((n.as_posix() for n in reversed(_names(dest))), dest.name)
    logger.warning("[Models] %s isn't taken from the folder with models (%s); downloading it", name, why)
    with _lock:
        _missed[name] = None


def missed() -> list[str]:
    """What wasn't in the folder since the last time this was asked."""
    with _lock:
        names = list(_missed)
        _missed.clear()
    return names
