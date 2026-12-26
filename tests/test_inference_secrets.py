"""Keys for the user's inference connections (external inference plan, C9; CD4, CD6)."""
from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import threading
import time
import types
import zipfile

import pytest

from core import app_settings
from core.database import DatabaseManager
from core.inference import secrets
from core.inference.connections import ConnectionStore
from core.inference.secrets import FILE, KEYCHAIN, KeyProblem, forget, redact, resolve, store, where
from core.paths import user_data_root
from core.settings_store import get_settings_store
from core.state_backup.export import export_state_backup
from core.state_backup.paths import is_safe_archive_path
from core.turn_diagnostics_bundle import build_turn_diagnostics_bundle

KEY, OTHER = "made-up-key-1234567890", "another-made-up-key-0987"


class _Keychain:
    """A keychain that works, unless told otherwise."""

    def __init__(self) -> None:
        self.kept: dict[tuple[str, str], str] = {}
        self.asked: list[str] = []
        self.refuses: Exception | None = None
        self.waits: threading.Event | None = None  # its prompt is open until this is set
        self.forgets_at_once = False
        self.longest = 10_000

    def _use(self, what: str, user: str) -> None:
        self.asked.append(f"{what} {user}")
        if self.waits is not None:
            self.waits.wait(10)
        if self.refuses is not None:
            raise self.refuses

    def get_password(self, service: str, user: str) -> str | None:
        self._use("get", user)
        return self.kept.get((service, user))

    def set_password(self, service: str, user: str, key: str) -> None:
        self._use("set", user)
        if len(key) > self.longest:
            raise OSError("the stub received bad data")
        if not self.forgets_at_once:
            self.kept[service, user] = key

    def delete_password(self, service: str, user: str) -> None:
        self._use("delete", user)
        del self.kept[service, user]


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    def restart() -> None:
        secrets._from_keychain.clear()
        secrets._seen.clear()

    restart()
    shutil.rmtree(_folder(), ignore_errors=True)
    yield restart
    restart()
    shutil.rmtree(_folder(), ignore_errors=True)


@pytest.fixture
def keychain(monkeypatch) -> _Keychain:
    found = _Keychain()
    monkeypatch.setitem(sys.modules, "keyring", types.SimpleNamespace(get_keyring=lambda: found))
    return found


@pytest.fixture
def no_keychain(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "keyring", None)  # the import fails


def _folder():
    return user_data_root() / "secrets"


def _file() -> dict:
    return json.loads((_folder() / "inference.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------- in the keychain


def test_a_key_in_the_keychain(keychain, _clean) -> None:
    assert where("a") == resolve("a") == ""
    assert store("a", f"  {KEY}\n") == where("a") == KEYCHAIN
    assert keychain.kept == {("Qube.Inference", "a"): KEY} and _file() == {"a": {"stored": KEYCHAIN}}
    keychain.asked.clear()
    assert resolve("a") == KEY and keychain.asked == []
    _clean()  # Qube starts again
    assert resolve("a") == KEY and resolve("b") == ""
    keychain.asked.clear()
    assert resolve("a") == KEY and where("a") == KEYCHAIN and keychain.asked == [], "asked once in a session"
    assert forget("a") and keychain.kept == {} and where("a") == resolve("a") == "" and _file() == {}


def test_a_new_key_takes_the_old_ones_place(keychain, _clean) -> None:
    store("a", KEY)
    store("b", KEY)
    store("a", OTHER)
    assert (resolve("a"), resolve("b")) == (OTHER, KEY)
    _clean()
    assert (resolve("a"), resolve("b")) == (OTHER, KEY)


def test_the_file_was_lost(keychain, _clean) -> None:
    """As after a backup was restored: keys aren't in it."""
    store("a", KEY)
    _clean()
    shutil.rmtree(_folder())
    assert where("a") == "" and resolve("a") == KEY and where("a") == KEYCHAIN
    assert forget("a") and keychain.kept == {}


def test_windows_keeps_the_key_on_this_computer(keychain) -> None:
    class WindowsLike(_Keychain):
        persist = "enterprise"

    chained = WindowsLike()
    keychain.backends = [chained]
    store("a", KEY)
    assert chained.persist == "local machine" and not hasattr(keychain, "persist")


# ---------------------------------------------------------------- in the file


def _refuse(keychain) -> None:
    keychain.refuses = RuntimeError(f"no keychain for {KEY}")


def _keep_nothing(keychain) -> None:
    keychain.forgets_at_once = True


def _too_long(keychain) -> None:
    keychain.longest = 10


@pytest.mark.parametrize("trouble", [_refuse, _keep_nothing, _too_long])
def test_a_keychain_that_does_not_keep_it(keychain, _clean, trouble) -> None:
    trouble(keychain)
    assert store("a", KEY) == where("a") == FILE
    _clean()
    assert resolve("a") == KEY and _file() == {"a": {"stored": FILE, "key": KEY}}
    assert forget("a") and resolve("a") == "" and KEY not in (_folder() / "inference.json").read_text(encoding="utf-8")


def test_no_keychain(no_keychain, _clean) -> None:
    assert resolve("a") == "", "and no error"
    assert store("a", KEY) == FILE and store("b", OTHER) == FILE
    _clean()
    assert (resolve("a"), resolve("b")) == (KEY, OTHER)
    assert forget("a") and (resolve("a"), resolve("b")) == ("", OTHER)


def test_the_keychain_is_back(keychain, _clean) -> None:
    _refuse(keychain)
    store("a", KEY)
    keychain.refuses = None
    assert store("a", OTHER) == KEYCHAIN and _file() == {"a": {"stored": KEYCHAIN}}, "no old key is left in the file"
    _refuse(keychain)
    assert store("a", KEY) == FILE and resolve("a") == KEY, "the newest counts, not the one in the keychain"
    keychain.refuses = None
    assert forget("a") and keychain.kept == {}, "both are deleted"


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has other rights")
def test_only_the_user_may_read_the_file(no_keychain) -> None:
    before = os.umask(0)
    try:
        store("a", KEY)
        assert (_folder() / "inference.json").stat().st_mode & 0o777 == 0o600 and _folder().stat().st_mode & 0o777 == 0o700
        (_folder() / "inference.json").chmod(0o644)
        store("b", KEY)
        assert (_folder() / "inference.json").stat().st_mode & 0o777 == 0o600
    finally:
        os.umask(before)


@pytest.mark.parametrize("content", ["{ half", "[1, 2]", '"text"'])
def test_a_damaged_file_is_put_aside(no_keychain, content) -> None:
    _folder().mkdir()
    (_folder() / "inference.json").write_text(content, encoding="utf-8")
    assert where("a") == resolve("a") == ""
    store("a", KEY)
    assert resolve("a") == KEY and (_folder() / "inference.damaged").read_text(encoding="utf-8") == content


def test_a_damaged_entry(no_keychain) -> None:
    store("a", KEY)
    (_folder() / "inference.json").write_text(json.dumps({**_file(), "b": 5, "c": {"stored": "elsewhere"}, "d": {"stored": FILE}}), encoding="utf-8")
    assert [where(i) for i in "abcd"] == [FILE, "", "", FILE]
    assert resolve("a") == KEY and resolve("b") == resolve("d") == ""
    store("e", OTHER)
    assert _file()["b"] == 5


# ---------------------------------------------------------------- what goes wrong


@pytest.mark.parametrize("trouble", ["the disk", "the folder"])
def test_a_key_that_could_not_be_kept_never_looks_kept(no_keychain, monkeypatch, trouble) -> None:
    store("a", KEY)

    def fail(*_args, **_options):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "replace" if trouble == "the disk" else "open", fail)
    with pytest.raises(KeyProblem, match="couldn't be saved"):
        store("a", OTHER)
    with pytest.raises(KeyProblem):
        store("b", OTHER)
    assert not forget("a")
    monkeypatch.undo()
    assert resolve("a") == KEY and where("b") == "" and [p.name for p in _folder().iterdir()] == ["inference.json"]


def test_a_keychain_that_is_locked(keychain, _clean) -> None:
    store("a", KEY)
    _clean()
    keychain.refuses = RuntimeError("Failed to unlock the collection!")
    with pytest.raises(KeyProblem, match="locked or doesn't answer"):
        resolve("a")
    assert not forget("a"), "it is still in there"
    keychain.refuses = None
    assert where("a") == "" and resolve("b") == ""


def test_a_prompt_nobody_answers(keychain, _clean, monkeypatch) -> None:
    store("a", KEY)
    store("c", KEY)
    _clean()
    assert resolve("c") == KEY
    monkeypatch.setattr(secrets, "_WAIT_S", 0.2)
    keychain.asked.clear()
    keychain.waits = threading.Event()
    for _ in range(2):
        started = time.monotonic()
        with pytest.raises(KeyProblem):
            resolve("a")
        assert time.monotonic() - started < 2
        assert resolve("c") == KEY, "a key that is known needs no answer"
    assert store("b", OTHER) == FILE and resolve("b") == OTHER
    assert keychain.asked == ["get a"], "the user sees one prompt, not three"
    keychain.waits.set()  # at last
    monkeypatch.setattr(secrets, "_WAIT_S", 10)
    assert resolve("a") == KEY and keychain.asked.count("get a") == 1, "the late answer serves the next turn"
    assert resolve("b") == OTHER


def test_a_late_answer_does_not_bring_an_old_key_back(keychain, _clean, monkeypatch) -> None:
    store("a", KEY)
    _clean()
    monkeypatch.setattr(secrets, "_WAIT_S", 0.2)
    keychain.waits = threading.Event()
    with pytest.raises(KeyProblem):
        resolve("a")
    assert store("a", OTHER) == FILE
    keychain.waits.set()
    with secrets._keychain:
        pass
    time.sleep(0.1)
    assert resolve("a") == OTHER


@pytest.mark.parametrize("key", ["two\nlines", "a\r\nHost: x", "sch\u00f6n", "nul\0", "\u200bkey"])
def test_what_is_no_key(keychain, key) -> None:
    with pytest.raises(KeyProblem) as refused:
        store("a", key)
    assert "Copy it again" in str(refused.value) and key not in str(refused.value) and keychain.asked == [] and not _folder().exists()


def test_an_empty_key(keychain) -> None:
    with pytest.raises(KeyProblem):
        store("a", "  ")
    assert where("a") == ""


# ---------------------------------------------------------------- from the environment


def test_the_environment_comes_first(keychain, monkeypatch) -> None:
    store("a", KEY)
    monkeypatch.setenv("SOME_KEY", f" {OTHER} ")
    assert resolve("a", env_var="SOME_KEY") == OTHER and resolve("a") == KEY
    monkeypatch.setenv("SOME_KEY", "")
    assert resolve("a", env_var="SOME_KEY") == resolve("a", env_var="NOT_SET") == KEY
    monkeypatch.setenv("SOME_KEY", "two\nlines")
    with pytest.raises(KeyProblem):
        resolve("a", env_var="SOME_KEY")
    assert where("a") == KEYCHAIN and OTHER not in keychain.kept.values()


# ---------------------------------------------------------------- where a key must not get


@pytest.fixture
def connections():
    yield ConnectionStore()
    for name in (app_settings.KEY_INFERENCE_CONNECTIONS, app_settings.KEY_INFERENCE_ACTIVE_CONNECTION_ID):
        get_settings_store().remove(name)


def test_deleting_a_connection_deletes_its_key(keychain, connections) -> None:
    own, other = connections.add("https://a.example.com"), connections.add("https://b.example.com")
    keychain.asked.clear()
    connections.remove(other.id)
    assert keychain.asked == [], "without a key no keychain is asked"
    store(own.id, KEY)
    assert KEY not in get_settings_store().user_path.read_text(encoding="utf-8")
    connections.remove(own.id)
    assert keychain.kept == {} and where(own.id) == ""


def test_a_backup_holds_no_key(no_keychain, connections, tmp_path) -> None:
    store(connections.add("https://a.example.com").id, KEY)
    DatabaseManager(str(user_data_root() / "qube_data.db"))
    held = set()
    # On Windows the settings aren't in the data root: the folder they are in is backed up, too.
    for i, root in enumerate({user_data_root(), get_settings_store().user_path.parent}):
        assert export_state_backup(tmp_path / f"{i}.zip", user_data_root=root).ok
        with zipfile.ZipFile(tmp_path / f"{i}.zip") as archive:
            held.update(archive.namelist())
            assert not any(KEY.encode() in archive.read(n) for n in archive.namelist())
    assert {"settings.json", "qube_data.db"} <= held and not any("secrets" in n for n in held)
    assert not is_safe_archive_path("secrets/inference.json"), "nor is one restored from somebody's archive"


def test_a_diagnostics_bundle_holds_no_key(no_keychain, tmp_path) -> None:
    store("a", KEY)
    db = DatabaseManager(str(tmp_path / "chats.db"))
    session = db.create_session("Keys")
    db.add_message(session, "user", f"My server says x-secret {KEY}, what now?")
    db.add_message(session, "assistant", f'Send "api-key": "{OTHER}", or Authorization: Basic bWFkZS11cDp1cA==, or Bearer made+up/key~1234==, to it.')
    bundle = json.dumps(build_turn_diagnostics_bundle(db, session_id=session))
    assert "My server says x-secret [redacted credential], what now?" in bundle and "to it." in bundle
    for hidden in (KEY, OTHER, "bWFkZS11cDp1cA", "made+up", "key~1234"):
        assert hidden not in bundle


def test_redacting_leaves_words_alone(no_keychain) -> None:
    store("a", "none")
    store("b", KEY)
    store("c", KEY + "-longer")
    assert redact(f"none of {KEY}-longer or {KEY}") == "none of [redacted credential] or [redacted credential]"


def test_no_log_holds_a_key(keychain, _clean, caplog, monkeypatch) -> None:
    caplog.set_level(logging.DEBUG)
    store("a", KEY)
    _clean()
    keychain.refuses = RuntimeError(f"can't use {KEY}")
    with pytest.raises(KeyProblem) as problem:
        resolve("a")
    store("b", KEY)
    forget("a")
    monkeypatch.setattr(os, "replace", lambda *_a: (_ for _ in ()).throw(OSError(f"can't write {KEY}")))
    with pytest.raises(KeyProblem) as unkept:
        store("c", KEY)
    assert "Qube.Inference.Secrets" in caplog.text and KEY not in caplog.text and KEY not in str(problem.value) + str(unkept.value)


# ---------------------------------------------------------------- the real library


def test_with_the_real_library(_clean) -> None:
    """With a keychain made for the test: the developer's own is never asked (tests/conftest.py)."""
    keyring = pytest.importorskip("keyring")
    from keyring.backend import KeyringBackend

    assert os.environ["PYTHON_KEYRING_BACKEND"] == "keyring.backends.null.Keyring"
    assert store("a", KEY) == FILE, "that one takes everything and keeps nothing"

    class InMemory(_Keychain, KeyringBackend):
        priority = 1

    before, mine = keyring.get_keyring(), InMemory()
    keyring.set_keyring(mine)
    try:
        assert store("a", KEY) == KEYCHAIN and mine.kept == {("Qube.Inference", "a"): KEY}
        _clean()
        assert resolve("a") == KEY and forget("a") and mine.kept == {}
    finally:
        keyring.set_keyring(before)
