"""
The user's instruction profiles and own skills, in ``instruction_profiles.json`` at the user data root.

This is text people wrote themselves, so nothing here loses it silently:

- a write replaces the file in one step, and the state in memory changes only once it has worked;
- a file that can't be used as it is gets kept, never overwritten (``LoadProblem``);
- keys this version doesn't know are written back unchanged.

Text is tidied on save, but never reworded. Anything that depends on how a prompt is built, such as
chat-template markers, is dealt with when the text is rendered. See docs/user_instructions_plan.md §5.2.
"""
from __future__ import annotations

import copy
import json
import logging
import os
import re
import secrets
import shutil
import threading
import unicodedata
from collections.abc import Callable
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from core.paths import user_data_root
from core.user_instructions.types import (
    MAX_BODY_CHARS,
    MAX_NAME_CHARS,
    MAX_PROFILES,
    MAX_SKILL_BODY_CHARS,
    MAX_SKILL_DESCRIPTION_CHARS,
    MAX_SKILLS,
    USER_SKILL_ID_PREFIX,
    ActiveInstructions,
    InstructionProfile,
    SavedSkill,
)

logger = logging.getLogger("Qube.UserInstructions")

STORE_FILE_NAME = "instruction_profiles.json"
SCHEMA_VERSION = 1

# Lower-case, as ``core.composer_skills.strip_skill_tokens`` reads a token's id.
_SKILL_ID = re.compile(re.escape(USER_SKILL_ID_PREFIX) + "[0-9a-f]{8}")

_LINE_ENDS = re.compile("\r\n|[\r\x85  ]")


class LoadProblem(str, Enum):
    """Why the file couldn't be used as it is."""

    DAMAGED = "damaged"  # not our JSON: moved aside, and the store starts empty
    PARTLY_DAMAGED = "partly_damaged"  # some entries are unusable: the file is copied aside before the next write
    UNREADABLE = "unreadable"  # locked, or no permission: left in place, and tried again on the next use
    NEWER = "newer"  # from a newer Qube: what is usable loads, and nothing is written


class InvalidProfileError(ValueError):
    """The store can't accept this name or text. ``code`` says why."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class StoreWriteError(Exception):
    """The change wasn't saved. The file and the state in memory are as they were."""


def normalize_body(text: str) -> str:
    """One kind of line end, no trailing whitespace, and no control characters. Nothing else changes."""
    unified = _LINE_ENDS.sub("\n", str(text or ""))
    kept = "".join(c for c in unified if c in "\n\t" or unicodedata.category(c) not in ("Cc", "Cs"))
    return "\n".join(line.rstrip() for line in kept.split("\n")).rstrip()


def normalize_name(name: str) -> str:
    """The name on one line, with single spaces."""
    return " ".join(normalize_body(name).split())


def _name_key(name: str) -> str:
    return unicodedata.normalize("NFC", name).casefold()


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _empty_document() -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "active_profile_id": None, "profiles": [], "skills": []}


def _is_text(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:  # half of a surrogate pair, which no prompt can carry
        return False
    return True


def _is_usable(entry: Any) -> bool:
    return (
        isinstance(entry, dict)
        and all(_is_text(entry.get(key)) for key in ("id", "name", "body"))
        and bool(entry["id"].strip() and entry["name"].strip())
    )


def _is_usable_skill(entry: Any) -> bool:
    return _is_usable(entry) and bool(_SKILL_ID.fullmatch(entry["id"]) and entry["body"].strip())


def _to_skill(entry: dict[str, Any]) -> SavedSkill:
    texts = {key: entry[key] if _is_text(entry.get(key)) else "" for key in ("description", "created_at", "updated_at")}
    return SavedSkill(id=entry["id"], name=entry["name"], body=entry["body"], **texts)


def _to_profile(entry: dict[str, Any]) -> InstructionProfile:
    return InstructionProfile(
        id=entry["id"],
        name=entry["name"],
        body=entry["body"],
        created_at=entry["created_at"] if _is_text(entry.get("created_at")) else "",
        updated_at=entry["updated_at"] if _is_text(entry.get("updated_at")) else "",
    )


class InstructionStore:
    """
    Profiles, the active choice, and the user's own skills. Safe to use from several threads; loads on first use.

    A change raises ``InvalidProfileError``, ``StoreWriteError``, or ``KeyError`` for an unknown id.
    """

    def __init__(self, path: str | os.PathLike[str] | None = None) -> None:
        self._path = Path(path) if path is not None else None
        self._lock = threading.RLock()
        self._document = _empty_document()
        self._loaded = False
        self._load_problem: LoadProblem | None = None
        self._copy_aside_first = False

    # -- reading ----------------------------------------------------------

    @property
    def path(self) -> Path:
        with self._lock:
            if self._path is None:
                self._path = user_data_root() / STORE_FILE_NAME
            return self._path

    @property
    def load_problem(self) -> LoadProblem | None:
        with self._lock:
            self._ensure_loaded()
            return self._load_problem

    @property
    def active_profile_id(self) -> str | None:
        """The active profile's id, or None. An id that names no profile counts as none."""
        with self._lock:
            self._ensure_loaded()
            return self._valid_active_id(self._document)

    def list_profiles(self) -> tuple[InstructionProfile, ...]:
        with self._lock:
            self._ensure_loaded()
            return tuple(_to_profile(entry) for entry in self._document["profiles"])

    def active_instructions(self) -> ActiveInstructions | None:
        """The active profile's text, or None when there is none or it is blank."""
        with self._lock:
            active = self.active_profile_id
            if active is None:
                return None
            body = self._entry(self._document, active)["body"]
            return ActiveInstructions(profile_id=active, body=body) if body.strip() else None

    def list_skills(self) -> tuple[SavedSkill, ...]:
        with self._lock:
            self._ensure_loaded()
            return tuple(_to_skill(entry) for entry in self._document["skills"])

    def get_skill(self, skill_id: str) -> SavedSkill | None:
        with self._lock:
            self._ensure_loaded()
            return next((_to_skill(e) for e in self._document["skills"] if e["id"] == skill_id), None)

    # -- changing ---------------------------------------------------------

    def create_profile(self, name: str, body: str = "") -> InstructionProfile:
        """Add a profile. It doesn't become the active one."""
        with self._lock:
            draft = self._draft()
            return self._add(draft, self._checked_name(draft, name), self._checked_body(body))

    def duplicate_profile(self, profile_id: str) -> InstructionProfile:
        """Copy a profile under a free name. The text is copied as it is, whatever its length."""
        with self._lock:
            draft = self._draft()
            source = self._entry(draft, profile_id)
            return self._add(draft, self._copy_name(draft, source["name"]), source["body"])

    def rename_profile(self, profile_id: str, name: str) -> None:
        with self._lock:
            draft = self._draft()
            entry = self._entry(draft, profile_id)
            self._update(draft, entry, "name", self._checked_name(draft, name, own_id=profile_id))

    def update_body(self, profile_id: str, body: str) -> None:
        with self._lock:
            draft = self._draft()
            entry = self._entry(draft, profile_id)
            self._update(draft, entry, "body", self._checked_body(body))

    def delete_profile(self, profile_id: str) -> None:
        """Delete a profile. If it was the active one, none is active afterwards."""
        with self._lock:
            draft = self._draft()
            draft["profiles"].remove(self._entry(draft, profile_id))
            self._commit(draft)

    def set_active(self, profile_id: str | None) -> None:
        with self._lock:
            draft = self._draft()
            if profile_id is not None:
                self._entry(draft, profile_id)
            if profile_id != self.active_profile_id:
                draft["active_profile_id"] = profile_id
                self._commit(draft)

    def create_skill(self, name: str, body: str, description: str = "") -> SavedSkill:
        with self._lock:
            draft = self._draft()
            texts = {
                "name": self._checked_name(draft, name, among="skills"),
                "description": self._checked_description(description),
                "body": self._checked_skill_body(body),
            }
            if len(draft["skills"]) >= MAX_SKILLS:
                raise InvalidProfileError("too_many_skills")
            now = _now()
            new_id = self._free_id(draft["skills"], USER_SKILL_ID_PREFIX)
            entry = {"id": new_id, **texts, "created_at": now, "updated_at": now}
            draft["skills"].append(entry)
            self._commit(draft)
            return _to_skill(entry)

    def update_skill(self, skill_id: str, *, name: str, body: str, description: str) -> None:
        """Save the skill's three texts in one write. Its id stays, so messages that ask for it still find it."""
        with self._lock:
            draft = self._draft()
            entry = self._entry(draft, skill_id, among="skills")
            texts = {
                "name": self._checked_name(draft, name, own_id=skill_id, among="skills"),
                "description": self._checked_description(description),
                "body": self._checked_skill_body(body),
            }
            if any(entry.get(key) != value for key, value in texts.items()):
                entry.update(texts, updated_at=_now())
                self._commit(draft)

    def delete_skill(self, skill_id: str) -> None:
        with self._lock:
            draft = self._draft()
            draft["skills"].remove(self._entry(draft, skill_id, among="skills"))
            self._commit(draft)

    # -- helpers; the caller holds the lock -------------------------------

    @staticmethod
    def _valid_active_id(document: dict[str, Any]) -> str | None:
        active = document.get("active_profile_id")
        return active if any(entry["id"] == active for entry in document["profiles"]) else None

    @staticmethod
    def _entry(document: dict[str, Any], entry_id: str, *, among: str = "profiles") -> dict[str, Any]:
        for entry in document[among]:
            if entry["id"] == entry_id:
                return entry
        raise KeyError(entry_id)

    @staticmethod
    def _free_id(entries: list[dict[str, Any]], prefix: str) -> str:
        taken = {e["id"] for e in entries}
        while (new_id := f"{prefix}{secrets.token_hex(4)}") in taken:
            pass
        return new_id

    @staticmethod
    def _checked_body(body: str) -> str:
        clean = normalize_body(body)
        if len(clean) > MAX_BODY_CHARS:
            raise InvalidProfileError("body_too_long")
        return clean

    @staticmethod
    def _checked_skill_body(body: str) -> str:
        clean = normalize_body(body)
        if not clean.strip():
            raise InvalidProfileError("body_empty")
        if len(clean) > MAX_SKILL_BODY_CHARS:
            raise InvalidProfileError("body_too_long")
        return clean

    @staticmethod
    def _checked_description(description: str) -> str:
        clean = normalize_name(description)
        if len(clean) > MAX_SKILL_DESCRIPTION_CHARS:
            raise InvalidProfileError("description_too_long")
        return clean

    @staticmethod
    def _checked_name(
        document: dict[str, Any], name: str, *, own_id: str | None = None, among: str = "profiles"
    ) -> str:
        clean = normalize_name(name)
        if not clean:
            raise InvalidProfileError("name_empty")
        if len(clean) > MAX_NAME_CHARS:
            raise InvalidProfileError("name_too_long")
        if any(_name_key(e["name"]) == _name_key(clean) for e in document[among] if e["id"] != own_id):
            raise InvalidProfileError("name_taken")
        return clean

    @staticmethod
    def _copy_name(document: dict[str, Any], name: str) -> str:
        taken = {_name_key(e["name"]) for e in document["profiles"]}
        number = 1
        while True:
            ending = " copy" if number == 1 else f" copy {number}"
            candidate = normalize_name(name)[: MAX_NAME_CHARS - len(ending)].rstrip() + ending
            if _name_key(candidate) not in taken:
                return candidate
            number += 1

    def _add(self, draft: dict[str, Any], name: str, body: str) -> InstructionProfile:
        if len(draft["profiles"]) >= MAX_PROFILES:
            raise InvalidProfileError("too_many_profiles")
        now = _now()
        entry = {"id": self._free_id(draft["profiles"], "p-"), "name": name, "body": body, "created_at": now, "updated_at": now}
        draft["profiles"].append(entry)
        self._commit(draft)
        return _to_profile(entry)

    def _update(self, draft: dict[str, Any], entry: dict[str, Any], key: str, value: str) -> None:
        if entry[key] != value:
            entry[key] = value
            entry["updated_at"] = _now()
            self._commit(draft)

    def _draft(self) -> dict[str, Any]:
        """A copy to change and then commit, so a failed write leaves nothing half done."""
        self._ensure_loaded()
        if not self._loaded or self._load_problem is LoadProblem.NEWER:
            problem = self._load_problem.value if self._load_problem else "not loaded"
            raise StoreWriteError(f"{STORE_FILE_NAME} can't be written: {problem}")
        return copy.deepcopy(self._document)

    def _commit(self, draft: dict[str, Any]) -> None:
        draft["active_profile_id"] = self._valid_active_id(draft)
        draft["schema_version"] = SCHEMA_VERSION
        tmp = self.path.with_name(self.path.name + ".tmp")
        try:
            if self._copy_aside_first and self.path.exists():
                shutil.copy2(self.path, self._aside_path())
            self._copy_aside_first = False  # one copy is enough, even if this write then fails
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
                json.dump(draft, fh, indent=2)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.path)
        except OSError as exc:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            logger.warning("[UserInstructions] save failed: %s", type(exc).__name__)
            raise StoreWriteError(f"{STORE_FILE_NAME} can't be written") from exc
        self._document = draft
        self._load_problem = None

    def _aside_path(self) -> Path:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        base = self.path.name + f".corrupt-{stamp}"
        candidate, number = self.path.with_name(base), 1
        while candidate.exists():
            number += 1
            candidate = self.path.with_name(f"{base}-{number}")
        return candidate

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self._load()

    def _load(self) -> None:
        try:
            raw = self.path.read_bytes()
        except FileNotFoundError:
            self._loaded, self._load_problem = True, None
            return
        except OSError as exc:
            self._report(LoadProblem.UNREADABLE, type(exc).__name__)
            return

        try:
            document = json.loads(raw.decode("utf-8-sig"))
        except (ValueError, RecursionError):
            document = None
        version = document.get("schema_version") if isinstance(document, dict) else None
        newer = isinstance(version, int) and version > SCHEMA_VERSION
        entries = document.get("profiles") if isinstance(document, dict) else None
        if not isinstance(entries, list):
            if newer:
                self._loaded = True
                self._report(LoadProblem.NEWER, f"schema_version {version}")
            else:
                self._move_aside()
            return

        saved_skills = document.get("skills", [])
        if not isinstance(saved_skills, list):
            saved_skills = [saved_skills]  # one unusable entry: the profiles still load
        usable = self._usable(entries, _is_usable)
        usable_skills = self._usable(saved_skills, _is_usable_skill)
        unusable = len(entries) - len(usable) + len(saved_skills) - len(usable_skills)
        self._document = {**_empty_document(), **document, "profiles": usable, "skills": usable_skills}
        self._loaded, self._load_problem = True, None
        if newer:
            self._report(LoadProblem.NEWER, f"schema_version {version}")
        elif unusable:
            self._copy_aside_first = True
            self._report(LoadProblem.PARTLY_DAMAGED, f"{unusable} unusable entries")

    @staticmethod
    def _usable(entries: list[Any], is_usable: Callable[[Any], bool]) -> list[dict[str, Any]]:
        """The entries that can be used, the first one of each id."""
        found: dict[str, dict[str, Any]] = {}
        for entry in entries:
            if is_usable(entry):
                found.setdefault(entry["id"], entry)
        return list(found.values())

    def _move_aside(self) -> None:
        try:
            self.path.rename(self._aside_path())
        except OSError as exc:
            self._report(LoadProblem.UNREADABLE, type(exc).__name__)
            return
        self._loaded = True
        self._report(LoadProblem.DAMAGED, "moved aside")

    def _report(self, problem: LoadProblem, detail: str) -> None:
        if self._load_problem is not problem:
            logger.warning("[UserInstructions] %s: %s (%s)", STORE_FILE_NAME, problem.value, detail)
        self._load_problem = problem


_store: InstructionStore | None = None
_store_lock = threading.Lock()


def get_instruction_store() -> InstructionStore:
    """The app's one store."""
    global _store
    with _store_lock:
        if _store is None:
            _store = InstructionStore()
        return _store
