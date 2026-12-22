"""The user's own skills in the instruction store (user instructions plan, U10a; UD99, UD101, UD106). Made-up text."""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path

import pytest

from core.user_instructions import store as store_module
from core.user_instructions.store import (
    STORE_FILE_NAME,
    InstructionStore,
    InvalidProfileError,
    LoadProblem,
    StoreWriteError,
)
from core.user_instructions.types import (
    MAX_NAME_CHARS,
    MAX_SKILL_BODY_CHARS,
    MAX_SKILL_DESCRIPTION_CHARS,
    MAX_SKILLS,
)

ENTRY = {"id": "u.0000000a", "name": "Weekly report", "body": "Start with the result.", "description": "For the team"}
PROFILE = {"id": "p-00000001", "name": "Study helper", "body": "Be brief."}


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / STORE_FILE_NAME


def _write(path: Path, skills, **keys) -> bytes:
    document = {"schema_version": 1, "active_profile_id": PROFILE["id"], "profiles": [PROFILE], "skills": skills, **keys}
    raw = json.dumps(document).encode("utf-8")
    path.write_bytes(raw)
    return raw


def _set_aside(path: Path) -> list[Path]:
    return sorted(path.parent.glob(STORE_FILE_NAME + ".corrupt-*"))


def _code(call) -> str:
    with pytest.raises(InvalidProfileError) as caught:
        call()
    return caught.value.code


def test_create_edit_delete_and_reload(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = InstructionStore(path)
    assert store.list_skills() == () and store.get_skill("u.0000000a") is None
    monkeypatch.setattr(store_module, "_now", lambda: "2026-01-01T00:00:00Z")
    report = store.create_skill("Weekly report", "Start with the result.\n- Then the risks.", "For the team")
    recipe = store.create_skill("Recipe", "List the ingredients first.")
    assert recipe.description == ""
    assert InstructionStore(path).list_skills() == (report, recipe)
    assert InstructionStore(path).get_skill(report.id) == report

    monkeypatch.setattr(store_module, "_now", lambda: "2026-01-02T00:00:00Z")
    store.update_skill(report.id, name="Monthly report", body="Start with the numbers.", description="")
    edited = InstructionStore(path).get_skill(report.id)
    assert (edited.id, edited.name, edited.body, edited.description) == (
        report.id, "Monthly report", "Start with the numbers.", ""
    )
    assert (edited.created_at, edited.updated_at) == ("2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z")

    store.delete_skill(report.id)
    assert InstructionStore(path).list_skills() == (recipe,)
    with pytest.raises(KeyError):
        store.delete_skill(report.id)
    with pytest.raises(KeyError):
        store.update_skill(report.id, name="x", body="y", description="")


def test_the_id_says_nothing_about_the_name(path: Path) -> None:
    store = InstructionStore(path)
    for name in ("Weekly report", "週報", "Εβδομαδιαία αναφορά"):
        assert re.fullmatch(r"u\.[0-9a-f]{8}", store.create_skill(name, "Be brief.").id)


def test_the_limits(path: Path) -> None:
    assert (MAX_SKILL_BODY_CHARS, MAX_NAME_CHARS, MAX_SKILL_DESCRIPTION_CHARS, MAX_SKILLS) == (1000, 60, 120, 50)
    store = InstructionStore(path)
    full = store.create_skill("n" * 60, "é" * 1000 + "  \r\n", "d" * 120)
    assert len(full.body) == 1000  # counted after tidying
    assert _code(lambda: store.create_skill("n" * 61, "x")) == "name_too_long"
    assert _code(lambda: store.create_skill(" \n", "x")) == "name_empty"
    assert _code(lambda: store.create_skill("a", "e" * 1001)) == "body_too_long"
    assert _code(lambda: store.create_skill("a", " \n ")) == "body_empty"
    assert _code(lambda: store.create_skill("a", "x", "d" * 121)) == "description_too_long"
    for changed, code in (({"body": "e" * 1001}, "body_too_long"), ({"body": ""}, "body_empty"),
                          ({"name": ""}, "name_empty"), ({"description": "d" * 121}, "description_too_long")):
        texts = {"name": full.name, "body": full.body, "description": full.description, **changed}
        assert _code(lambda: store.update_skill(full.id, **texts)) == code
    for number in range(MAX_SKILLS - 1):
        store.create_skill(f"Skill {number}", "x")
    assert _code(lambda: store.create_skill("One more", "x")) == "too_many_skills"
    assert store.list_skills()[0] == full and len(InstructionStore(path).list_skills()) == MAX_SKILLS


def test_names_are_unique_among_the_skills_only(path: Path) -> None:
    store = InstructionStore(path)
    store.create_profile("Recipe")
    recipe = store.create_skill("Recipe", "x")  # a profile's name is free
    store.create_skill("Decision analysis", "x")  # and so is a built-in skill's
    assert _code(lambda: store.create_skill(" RECIPE ", "x")) == "name_taken"
    assert _code(lambda: store.update_skill(recipe.id, name="decision analysis", body="x", description="")) == "name_taken"
    store.update_skill(recipe.id, name="RECIPE", body="x", description="")  # its own name in another case
    assert store.get_skill(recipe.id).name == "RECIPE"
    store.create_profile("Decision analysis")


def test_text_is_tidied_and_the_description_is_one_line(path: Path) -> None:
    skill = InstructionStore(path).create_skill("  Weekly \n report ", "One  \r\nTwo\x07\n\n", " For\nthe  team ")
    assert (skill.name, skill.body, skill.description) == ("Weekly report", "One\nTwo", "For the team")


def test_saving_the_same_text_writes_nothing(path: Path) -> None:
    _write(path, [{k: v for k, v in ENTRY.items() if k != "description"}])
    store = InstructionStore(path)
    before = path.stat().st_mtime_ns, path.read_bytes()
    store.update_skill(ENTRY["id"], name=ENTRY["name"], body=ENTRY["body"], description="For the team")
    assert path.read_bytes() != before[1]
    written = path.stat().st_ino
    store.update_skill(ENTRY["id"], name=ENTRY["name"], body=ENTRY["body"] + "  ", description="For the team")
    assert path.stat().st_ino == written  # a write replaces the file


def test_unusable_skills_are_kept_aside_and_the_rest_loads(path: Path) -> None:
    raw = _write(path, [
        "not an entry",
        {**ENTRY, "id": "decision_analysis"},  # can't stand in for a built-in skill
        {**ENTRY, "id": "u.0000000A"},  # a token's id is read in lower case, so nothing could ask for it
        {**ENTRY, "id": "u.0000000b", "body": "  "},
        {**ENTRY, "colour": "green"},
        {**ENTRY, "name": "Same id"},
    ])
    store = InstructionStore(path)
    assert [s.name for s in store.list_skills()] == ["Weekly report"]
    assert store.active_instructions().body == "Be brief."
    assert store.load_problem is LoadProblem.PARTLY_DAMAGED
    assert path.read_bytes() == raw and not _set_aside(path)
    store.create_skill("Recipe", "x")
    (kept,) = _set_aside(path)
    assert kept.read_bytes() == raw and store.load_problem is None
    saved = json.loads(path.read_text(encoding="utf-8"))["skills"]
    assert [s["name"] for s in saved] == ["Weekly report", "Recipe"] and saved[0]["colour"] == "green"


@pytest.mark.parametrize("skills", [None, {}, "x", 3])
def test_a_list_of_the_wrong_type_keeps_the_profiles(path: Path, skills) -> None:
    raw = _write(path, skills)
    store = InstructionStore(path)
    assert store.list_skills() == () and store.active_instructions().body == "Be brief."
    assert store.load_problem is LoadProblem.PARTLY_DAMAGED
    store.create_skill("Recipe", "x")
    assert [p.read_bytes() for p in _set_aside(path)] == [raw]


def test_a_hand_edited_skill_is_never_cut(path: Path) -> None:
    _write(path, [{**ENTRY, "body": "e" * 1500, "description": 7}])
    store = InstructionStore(path)
    assert store.load_problem is None
    assert len(store.get_skill(ENTRY["id"]).body) == 1500 and store.get_skill(ENTRY["id"]).description == ""


def test_a_newer_file_is_used_but_never_written(path: Path) -> None:
    raw = _write(path, [ENTRY], schema_version=2)
    store = InstructionStore(path)
    assert [s.id for s in store.list_skills()] == [ENTRY["id"]]
    for change in (lambda: store.create_skill("a", "x"), lambda: store.delete_skill(ENTRY["id"])):
        with pytest.raises(StoreWriteError):
            change()
    assert path.read_bytes() == raw


def test_a_failed_write_changes_nothing(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw = _write(path, [ENTRY])
    store = InstructionStore(path)

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(store_module.os, "replace", fail)
    before = store.list_skills()
    for change in (
        lambda: store.create_skill("a", "x"),
        lambda: store.update_skill(ENTRY["id"], name="b", body="y", description=""),
        lambda: store.delete_skill(ENTRY["id"]),
    ):
        with pytest.raises(StoreWriteError):
            change()
        assert store.list_skills() == before and path.read_bytes() == raw


def test_changing_a_profile_keeps_the_skills_and_the_other_way_round(path: Path) -> None:
    _write(path, [ENTRY])
    store = InstructionStore(path)
    store.update_body(PROFILE["id"], "Be thorough.")
    store.create_skill("Recipe", "x")
    reloaded = InstructionStore(path)
    assert [s.name for s in reloaded.list_skills()] == ["Weekly report", "Recipe"]
    assert reloaded.active_instructions().body == "Be thorough."


def test_writes_from_several_threads_lose_nothing(path: Path) -> None:
    store = InstructionStore(path)
    threads = [threading.Thread(target=lambda n=n: store.create_skill(f"Skill {n}", "x")) for n in range(12)]
    threads += [threading.Thread(target=lambda n=n: store.create_profile(f"Profile {n}")) for n in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    reloaded = InstructionStore(path)
    assert len(reloaded.list_skills()) == len(reloaded.list_profiles()) == 12


def test_log_lines_hold_no_names_or_text(path: Path, caplog: pytest.LogCaptureFixture) -> None:
    _write(path, [ENTRY, "broken"])
    with caplog.at_level("DEBUG"):
        store = InstructionStore(path)
        store.update_skill(ENTRY["id"], name="Secret name", body="Secret text", description="Secret note")
    assert caplog.text and "Weekly" not in caplog.text and "Secret" not in caplog.text
