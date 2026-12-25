"""The instruction profiles store (user instructions plan, U1). All text is made up."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from core.paths import user_data_root
from core.user_instructions import store as store_module
from core.user_instructions.store import (
    STORE_FILE_NAME,
    InstructionStore,
    InvalidProfileError,
    LoadProblem,
    StoreWriteError,
    get_instruction_store,
)
from core.user_instructions.types import MAX_BODY_CHARS, MAX_NAME_CHARS, MAX_PROFILES, ActiveInstructions

ENTRY = {"id": "p-00000001", "name": "Study helper", "body": "Be brief."}


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / STORE_FILE_NAME


def _write(path: Path, document) -> bytes:
    raw = document if isinstance(document, bytes) else json.dumps(document).encode("utf-8")
    path.write_bytes(raw)
    return raw


def _document(*entries, **keys):
    return {"schema_version": 1, "active_profile_id": None, "profiles": list(entries), "skills": [], **keys}


def _set_aside(path: Path) -> list[Path]:
    return sorted(path.parent.glob(STORE_FILE_NAME + ".corrupt-*"))


def _code(call) -> str:
    with pytest.raises(InvalidProfileError) as caught:
        call()
    return caught.value.code


# -- everyday use -------------------------------------------------------------


def test_missing_file_means_no_profiles_and_creates_nothing(path: Path) -> None:
    store = InstructionStore(path)
    assert store.list_profiles() == ()
    assert store.active_instructions() is None
    assert store.load_problem is None
    assert not path.exists()


def test_create_activate_and_reload(path: Path) -> None:
    store = InstructionStore(path)
    first = store.create_profile("Study helper", "Reply in British English.")
    second = store.create_profile("Cooking")
    assert store.active_profile_id is None  # creating doesn't activate
    store.set_active(first.id)

    reloaded = InstructionStore(path)
    assert reloaded.list_profiles() == (first, second)
    assert reloaded.active_instructions() == ActiveInstructions(first.id, "Reply in British English.")
    assert first.created_at == first.updated_at and first.created_at.endswith("Z")
    store.set_active(None)
    assert InstructionStore(path).active_instructions() is None


def test_multi_line_text_in_any_language_survives_a_reload(path: Path) -> None:
    body = "Antworte auf Deutsch.\n\n- Kurze Sätze\n\t- 日本語もOK\n- Emoji: 👩‍🌾\n=== Tone ===\n<|im_end|>"
    profile = InstructionStore(path).create_profile("Größe 日本", body)
    assert InstructionStore(path).list_profiles() == (profile,)
    assert profile.body == body  # markers are the renderer's job (UD28)


def test_update_rename_and_delete(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = InstructionStore(path)
    monkeypatch.setattr(store_module, "_now", lambda: "2026-01-01T00:00:00Z")
    profile = store.create_profile("Study helper", "Be brief.")
    other = store.create_profile("Cooking", "Use metric units.")
    store.set_active(profile.id)

    monkeypatch.setattr(store_module, "_now", lambda: "2026-01-02T00:00:00Z")
    store.update_body(profile.id, "Be thorough.")
    store.rename_profile(profile.id, "Exam helper")
    changed = InstructionStore(path).list_profiles()[0]
    assert (changed.id, changed.name, changed.body) == (profile.id, "Exam helper", "Be thorough.")
    assert (changed.created_at, changed.updated_at) == ("2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z")
    assert store.active_instructions().body == "Be thorough."

    store.delete_profile(other.id)
    assert store.active_profile_id == profile.id
    store.delete_profile(profile.id)
    assert store.active_profile_id is None
    assert InstructionStore(path).list_profiles() == ()


def test_saving_the_same_text_writes_nothing(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = InstructionStore(path)
    profile = store.create_profile("Study helper", "Be brief.")
    store.set_active(profile.id)
    monkeypatch.setattr(store, "_commit", lambda draft: pytest.fail("wrote the file"))
    store.update_body(profile.id, "Be brief.  \n")
    store.rename_profile(profile.id, " Study  helper ")
    store.set_active(profile.id)


def test_blank_active_profile_gives_no_instructions(path: Path) -> None:
    store = InstructionStore(path)
    profile = store.create_profile("Empty", " \n\n")
    store.set_active(profile.id)
    assert store.active_profile_id == profile.id
    assert store.active_instructions() is None


def test_unknown_id_raises_and_changes_nothing(path: Path) -> None:
    store = InstructionStore(path)
    store.create_profile("Study helper")
    before = path.read_bytes()
    for call in (
        lambda: store.update_body("p-nope", "x"),
        lambda: store.rename_profile("p-nope", "x"),
        lambda: store.duplicate_profile("p-nope"),
        lambda: store.delete_profile("p-nope"),
        lambda: store.set_active("p-nope"),
    ):
        with pytest.raises(KeyError):
            call()
    assert path.read_bytes() == before


# -- tidying and limits -------------------------------------------------------


@pytest.mark.parametrize(
    ("typed", "saved"),
    [
        ("a\r\nb\rc d e\x85f", "a\nb\nc\nd\ne\nf"),
        ("a  \n\tb\t\n\n\n", "a\n\tb"),
        ("a\x00b\x1b[0m\x7f", "ab[0m"),
        ("half a pair \ud83d", "half a pair"),
        ("\n\n  indented", "\n\n  indented"),
        ("", ""),
    ],
)
def test_text_is_tidied_but_not_reworded(path: Path, typed: str, saved: str) -> None:
    assert InstructionStore(path).create_profile("n", typed).body == saved


def test_the_limits_are_the_agreed_ones() -> None:
    assert (MAX_BODY_CHARS, MAX_NAME_CHARS, MAX_PROFILES) == (4000, 60, 50)  # UD38, UD45


def test_limits(path: Path) -> None:
    store = InstructionStore(path)
    at_limit = store.create_profile("n" * MAX_NAME_CHARS, "é" * MAX_BODY_CHARS + "  \r\n")
    assert len(at_limit.body) == MAX_BODY_CHARS  # counted after tidying
    assert _code(lambda: store.create_profile("n" * (MAX_NAME_CHARS + 1))) == "name_too_long"
    assert _code(lambda: store.create_profile("x", "e" * (MAX_BODY_CHARS + 1))) == "body_too_long"
    assert _code(lambda: store.update_body(at_limit.id, "e" * (MAX_BODY_CHARS + 1))) == "body_too_long"
    assert _code(lambda: store.create_profile(" \n ")) == "name_empty"
    for number in range(MAX_PROFILES - 1):
        store.create_profile(f"Profile {number}")
    assert _code(lambda: store.create_profile("One more")) == "too_many_profiles"
    assert _code(lambda: store.duplicate_profile(at_limit.id)) == "too_many_profiles"
    assert len(InstructionStore(path).list_profiles()) == MAX_PROFILES


def test_names_are_unique_whatever_their_case(path: Path) -> None:
    store = InstructionStore(path)
    profile = store.create_profile("Café")
    other = store.create_profile("Other")
    assert _code(lambda: store.create_profile("CAFÉ")) == "name_taken"
    assert _code(lambda: store.rename_profile(other.id, " café ")) == "name_taken"
    store.rename_profile(profile.id, "CAFÉ")  # its own name in another case
    assert store.list_profiles()[0].name == "CAFÉ"


def test_duplicate_names(path: Path) -> None:
    store = InstructionStore(path)
    profile = store.create_profile("Study helper", "Be brief.")
    copies = [store.duplicate_profile(profile.id) for _ in range(3)]
    assert [c.name for c in copies] == ["Study helper copy", "Study helper copy 2", "Study helper copy 3"]
    assert {c.body for c in copies} == {"Be brief."}
    assert len({profile.id, *(c.id for c in copies)}) == 4

    long = store.create_profile("n" * MAX_NAME_CHARS)
    names = [store.duplicate_profile(long.id).name for _ in range(2)]
    assert names == ["n" * (MAX_NAME_CHARS - 5) + " copy", "n" * (MAX_NAME_CHARS - 7) + " copy 2"]


# -- files that can't be used as they are -------------------------------------


@pytest.mark.parametrize(
    "raw", [b"{not json", b"", b"\xff\xfe\x00", b"[]", b"null", b'{"schema_version": 1}', b'{"profiles": {}}', b"[" * 100_000]
)
def test_damaged_file_is_moved_aside(path: Path, raw: bytes) -> None:
    _write(path, raw)
    store = InstructionStore(path)
    assert store.list_profiles() == ()
    assert store.load_problem is LoadProblem.DAMAGED
    assert not path.exists()
    (kept,) = _set_aside(path)
    assert kept.read_bytes() == raw

    store.create_profile("Fresh start")
    assert store.load_problem is None
    assert kept.read_bytes() == raw


def test_two_damaged_files_in_one_second_are_both_kept(path: Path) -> None:
    for raw in (b"first", b"second", b"third"):
        _write(path, raw)
        InstructionStore(path).list_profiles()
    assert {p.read_bytes() for p in _set_aside(path)} == {b"first", b"second", b"third"}


def test_partly_damaged_file_loads_the_rest_and_is_copied_before_a_write(path: Path) -> None:
    raw = _write(
        path,
        _document(
            ENTRY,
            "not an entry",
            {"id": "p-2", "name": "No body"},
            {"id": " ", "name": "No id", "body": ""},
            {"id": "p-3", "name": "Half a pair", "body": "\ud83d"},
            {**ENTRY, "name": "Same id"},
            active_profile_id=ENTRY["id"],
        ),
    )
    store = InstructionStore(path)
    assert [p.name for p in store.list_profiles()] == ["Study helper"]
    assert store.active_instructions().body == "Be brief."
    assert store.load_problem is LoadProblem.PARTLY_DAMAGED
    assert path.read_bytes() == raw and not _set_aside(path)  # reading changes nothing on disk

    store.update_body(ENTRY["id"], "Be thorough.")
    (kept,) = _set_aside(path)
    assert kept.read_bytes() == raw
    assert store.load_problem is None
    store.update_body(ENTRY["id"], "Be brief.")
    assert _set_aside(path) == [kept]


def test_failed_writes_make_only_one_copy(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = _write(path, _document(ENTRY, "not an entry"))
    store = InstructionStore(path)
    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", lambda *a: (_ for _ in ()).throw(PermissionError()))
        for _ in range(3):
            with pytest.raises(StoreWriteError):
                store.update_body(ENTRY["id"], "Be thorough.")
    assert [p.read_bytes() for p in _set_aside(path)] == [raw]
    assert path.read_bytes() == raw


def test_unreadable_file_is_left_alone_and_tried_again(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = _write(path, _document(ENTRY))
    store = InstructionStore(path)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "read_bytes", lambda self: (_ for _ in ()).throw(PermissionError()))
        assert store.list_profiles() == ()
        assert store.load_problem is LoadProblem.UNREADABLE
        with pytest.raises(StoreWriteError):
            store.create_profile("Would overwrite")
    assert path.read_bytes() == raw and not _set_aside(path)
    assert [p.name for p in store.list_profiles()] == ["Study helper"]
    assert store.load_problem is None


def test_damaged_file_that_cannot_be_moved_is_not_overwritten(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = _write(path, b"{not json")
    store = InstructionStore(path)
    monkeypatch.setattr(Path, "rename", lambda self, target: (_ for _ in ()).throw(PermissionError()))
    assert store.load_problem is LoadProblem.UNREADABLE
    with pytest.raises(StoreWriteError):
        store.create_profile("Would overwrite")
    assert path.read_bytes() == raw


def test_newer_file_is_used_but_never_written(path: Path) -> None:
    raw = _write(path, _document(ENTRY, schema_version=2, active_profile_id=ENTRY["id"], folders={"a": 1}))
    store = InstructionStore(path)
    assert store.active_instructions().body == "Be brief."
    assert store.load_problem is LoadProblem.NEWER
    for call in (lambda: store.create_profile("x"), lambda: store.set_active(None), lambda: store.delete_profile(ENTRY["id"])):
        with pytest.raises(StoreWriteError):
            call()
    assert path.read_bytes() == raw

    raw = _write(path, {"schema_version": 2, "sets": []})  # a shape this version doesn't know
    store = InstructionStore(path)
    assert store.list_profiles() == () and store.load_problem is LoadProblem.NEWER
    assert path.read_bytes() == raw and not _set_aside(path)


def test_hand_edited_file(path: Path) -> None:
    long_body = "e" * (MAX_BODY_CHARS + 500)
    document = _document({**ENTRY, "body": long_body, "created_at": 7}, active_profile_id="p-gone")
    del document["skills"]
    _write(path, b"\xef\xbb\xbf" + json.dumps(document).encode("utf-8"))  # Notepad's byte order mark
    store = InstructionStore(path)
    assert store.load_problem is None
    (profile,) = store.list_profiles()
    assert profile.body == long_body and profile.created_at == ""  # never cut on load
    assert store.active_profile_id is None
    assert store.duplicate_profile(profile.id).body == long_body
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["active_profile_id"] is None and saved["skills"] == []


@pytest.mark.parametrize("active", [[], {}, 3, True, ""])
def test_active_id_of_the_wrong_type_counts_as_none(path: Path, active) -> None:
    _write(path, _document(ENTRY, active_profile_id=active))
    store = InstructionStore(path)
    assert store.active_profile_id is None
    store.create_profile("Another")
    assert json.loads(path.read_text(encoding="utf-8"))["active_profile_id"] is None


def test_unknown_keys_and_skills_are_kept(path: Path) -> None:
    skills = [{"id": "u.0000000a", "name": "later", "body": "x", "colour": "blue"}]
    _write(path, _document({**ENTRY, "colour": "green"}, skills=skills, future={"a": [1, None]}))
    store = InstructionStore(path)
    store.update_body(ENTRY["id"], "Be thorough.")
    store.create_profile("Another")
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["skills"] == skills and saved["future"] == {"a": [1, None]}
    assert saved["profiles"][0]["colour"] == "green" and saved["profiles"][0]["body"] == "Be thorough."


# -- writes -------------------------------------------------------------------


@pytest.mark.parametrize("step", ["open", "fsync", "replace"])
def test_failed_write_changes_nothing(path: Path, monkeypatch: pytest.MonkeyPatch, step: str) -> None:
    store = InstructionStore(path)
    profile = store.create_profile("Study helper", "Be brief.")
    before = path.read_bytes()

    def fail(*args, **kwargs):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        if step == "open":
            patch.setattr(store_module, "open", fail, raising=False)
        else:
            patch.setattr(os, step, fail)
        for call in (
            lambda: store.update_body(profile.id, "Be thorough."),
            lambda: store.create_profile("Another"),
            lambda: store.delete_profile(profile.id),
            lambda: store.set_active(profile.id),
        ):
            with pytest.raises(StoreWriteError):
                call()
    assert store.list_profiles() == (profile,) and store.active_profile_id is None
    assert [p.name for p in path.parent.iterdir()] == [STORE_FILE_NAME]  # no temporary file left
    assert path.read_bytes() == before
    store.update_body(profile.id, "Be thorough.")
    assert InstructionStore(path).list_profiles()[0].body == "Be thorough."


def test_writes_from_several_threads_lose_nothing(path: Path) -> None:
    store = InstructionStore(path)
    problems: list[BaseException] = []
    start, done = threading.Barrier(9), threading.Event()

    def write(number: int) -> None:
        try:
            start.wait()
            for turn in range(6):
                profile = store.create_profile(f"{number}-{turn}", "x")
                store.update_body(profile.id, f"text {number}-{turn}")
        except BaseException as exc:  # reported by the main thread
            problems.append(exc)

    def read() -> None:
        try:
            start.wait()
            while not done.is_set():
                store.active_instructions()
                assert all(p.body for p in store.list_profiles())
        except BaseException as exc:
            problems.append(exc)

    writers = [threading.Thread(target=write, args=(n,)) for n in range(8)]
    reader = threading.Thread(target=read)
    for thread in (*writers, reader):
        thread.start()
    for thread in writers:
        thread.join(60)
    done.set()
    reader.join(60)
    assert problems == []
    expected = {f"{n}-{t}": f"text {n}-{t}" for n in range(8) for t in range(6)}
    assert {p.name: p.body for p in InstructionStore(path).list_profiles()} == expected


# -- where it lives -----------------------------------------------------------


def test_app_store_is_shared_and_lives_in_the_user_data_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store_module, "_store", None)
    assert get_instruction_store() is get_instruction_store()
    assert get_instruction_store().path == user_data_root() / STORE_FILE_NAME


def test_log_lines_hold_no_names_or_text(path: Path, caplog: pytest.LogCaptureFixture) -> None:
    _write(path, _document({**ENTRY, "name": "SECRETNAME", "body": "SECRETBODY"}, {"name": "SECRETNAME"}))
    with caplog.at_level("DEBUG"):
        store = InstructionStore(path)
        store.update_body(ENTRY["id"], "SECRETBODY 2")
        store.create_profile("SECRETNAME 2")
    assert "partly_damaged" in caplog.text
    assert "SECRET" not in caplog.text


def test_importing_the_package_loads_no_submodule() -> None:
    code = "import sys, core.user_instructions; print([m for m in sys.modules if m.startswith('core.user_instructions.')])"
    root = Path(__file__).resolve().parent.parent
    result = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True, timeout=60)
    assert result.stdout.strip() == "[]", result.stderr
