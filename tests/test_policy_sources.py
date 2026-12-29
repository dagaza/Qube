"""Where a policy comes from, and who can have written it (external inference plan, C21a; CD14, CD70, CD71, CV99, CV100)."""
from __future__ import annotations

import io
import json
import logging
import os
import plistlib
import stat
import subprocess
import sys
import threading
import types
from pathlib import Path
from typing import Any

import pytest

from core import policy
from core.policy import sources

ROOT = Path(__file__).resolve().parents[1]
GOOD = {"schema": "qube.policy/1", "organisation": "Example Ltd"}
posix = pytest.mark.skipif(sys.platform == "win32", reason="Windows has no such files: its policy is in the registry")


@pytest.fixture
def fresh(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Nothing read yet, and a computer without a policy."""
    monkeypatch.setattr(policy, "_kept", None)
    monkeypatch.setattr(sources, "FILES", {"darwin": (), "linux": ()})
    monkeypatch.setattr(sources, "REGISTRY_KEY", r"SOFTWARE\Policies\dagaza\Qube-not-there")
    return tmp_path


def _file(path: Path, content: Any = GOOD) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
    return path


def _on(monkeypatch: pytest.MonkeyPatch, system: str, *places: tuple[str, Path]) -> None:
    monkeypatch.setattr(sources.sys, "platform", system)
    monkeypatch.setattr(sources, "FILES", {system: tuple((channel, str(path)) for channel, path in places)})


def _by_root(monkeypatch: pytest.MonkeyPatch, *others: Path, uid: int = 1000, mode: int = 0o755, gid: int = 0) -> None:
    """Everything belongs to root and only root writes it, but for ``others``."""
    odd = {(s.st_dev, s.st_ino) for s in map(os.stat, others)}
    real = sources._only_admins_write

    def asked(status: os.stat_result) -> bool:
        is_odd = (status.st_dev, status.st_ino) in odd
        return real(types.SimpleNamespace(st_uid=uid if is_odd else 0, st_gid=gid, st_mode=stat.S_IFREG | (mode if is_odd else 0o755)))

    monkeypatch.setattr(sources, "_only_admins_write", asked)


def test_without_a_policy_nothing_is_set(fresh: Path) -> None:
    assert policy.state() == policy.State()
    assert policy.current() == policy.Policy()


# ---------------------------------------------------------------- files


@posix
def test_the_file_of_the_computer(fresh: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _on(monkeypatch, "linux", ("file", _file(fresh / "etc" / "policy.json")))
    _by_root(monkeypatch)
    now = policy.state()
    assert (now.channel, now.problems, now.policy.organisation, now.policy.trusted) == ("file", (), "Example Ltd", True)


@posix
@pytest.mark.parametrize("which", ["the file", "its folder", "a folder above", "the link's folder"])
@pytest.mark.parametrize(("uid", "mode"), [(1000, 0o755), (0, 0o757), (0, 0o775)], ids=["another owner", "all can write", "a group can write"])
def test_what_somebody_else_could_have_written_isnt_used(fresh: Path, monkeypatch: pytest.MonkeyPatch, which: str, uid: int, mode: int) -> None:
    real = _file(fresh / "store" / "deep" / "policy.json")
    link = fresh / "links" / "policy.json"
    link.parent.mkdir()
    link.symlink_to(real)
    _on(monkeypatch, "linux", ("file", link))
    _by_root(monkeypatch, {"the file": real, "its folder": real.parent, "a folder above": real.parent.parent, "the link's folder": link.parent}[which],
             uid=uid, mode=mode)
    now = policy.state()
    assert now.policy == policy.Policy() and "isn't an administrator" in now.problems[0]


@posix
def test_a_link_that_only_root_can_have_made_is_fine(fresh: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    link = fresh / "policy.json"
    link.symlink_to(_file(fresh / "store" / "policy.json"))
    _on(monkeypatch, "linux", ("file", link))
    _by_root(monkeypatch)
    assert policy.current().organisation == "Example Ltd"


@posix
def test_on_a_mac_the_group_of_the_administrators_may_write(fresh: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _file(fresh / "Support" / "policy.json")
    _by_root(monkeypatch, path.parent, uid=0, mode=0o775, gid=80)
    _on(monkeypatch, "darwin", ("file", path))
    assert sources.find().trusted
    _on(monkeypatch, "linux", ("file", path))
    assert "isn't an administrator" in sources.find().problem


@posix
def test_my_own_file_isnt_used(fresh: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without anything made up: it belongs to whoever runs this test."""
    if os.getuid() == 0:
        pytest.skip("root's file is a policy")
    _on(monkeypatch, "linux", ("file", _file(fresh / "policy.json")))
    assert "isn't an administrator" in policy.state().problems[0]


@posix
def test_a_mac_looks_for_the_profile_first(fresh: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    profile, file = fresh / "com.dagaza.Qube.plist", _file(fresh / "policy.json", GOOD | {"organisation": "File"})
    _on(monkeypatch, "darwin", ("profile", profile), ("file", file))
    _by_root(monkeypatch)
    assert sources.find().channel == "file"
    profile.write_bytes(plistlib.dumps(GOOD | {"organisation": "Profile"}, fmt=plistlib.FMT_BINARY))
    now = policy.state()
    assert (now.channel, now.policy.organisation) == ("profile", "Profile")


@posix
@pytest.mark.parametrize(("kind", "says"), [("folder", "IsADirectoryError"), ("pipe", "It isn't a file"), ("link to nothing", "FileNotFoundError"),
                                            ("too large", "larger than 1 MB"), ("no rights", "PermissionError")])
def test_a_file_that_cannot_be_read_is_a_problem_and_never_a_wait(fresh: Path, monkeypatch: pytest.MonkeyPatch, kind: str, says: str) -> None:
    path = fresh / "policy.json"
    if kind == "folder":
        path.mkdir()
    elif kind == "pipe":
        os.mkfifo(path)
    elif kind == "link to nothing":
        path.symlink_to(fresh / "gone")
    elif kind == "too large":
        _file(path, " " * (sources._LARGEST + 1))
    else:
        if os.getuid() == 0:
            pytest.skip("root can read everything")
        _file(path).chmod(0)
    _on(monkeypatch, "linux", ("file", path))
    _by_root(monkeypatch)
    done: list[policy.State] = []
    reader = threading.Thread(target=lambda: done.append(policy.state()), daemon=True)
    reader.start()
    reader.join(5)
    assert done and says in done[0].problems[0] and done[0].policy == policy.Policy()


# ---------------------------------------------------------------- the registry


class _Registry(types.ModuleType):
    HKEY_LOCAL_MACHINE, REG_SZ, REG_DWORD = 1, 1, 4

    def __init__(self, value: Any = None, kind: int = 1, error: OSError | None = None) -> None:
        super().__init__("winreg")
        self.value, self.kind, self.error, self.asked = value, kind, error, []

    def OpenKey(self, root: int, key: str) -> Any:  # noqa: N802 (Windows)
        self.asked.append((root, key))
        if self.error:
            raise self.error
        return memoryview(b"")  # something for ``with``

    def QueryValueEx(self, _opened: Any, name: str) -> tuple[Any, int]:  # noqa: N802 (Windows)
        assert name == "Policy"
        if self.value is None:
            raise FileNotFoundError
        return self.value, self.kind


@pytest.mark.parametrize(("registry", "channel", "says"), [
    (_Registry(json.dumps(GOOD)), "registry", ""), (_Registry(), "", ""), (_Registry(error=FileNotFoundError()), "", ""),
    (_Registry(5, _Registry.REG_DWORD), "registry", "REG_SZ"), (_Registry(error=PermissionError()), "registry", "PermissionError"),
    (_Registry(""), "registry", "It is empty"), (_Registry(json.dumps(GOOD), 2), "registry", "REG_SZ"),
])
def test_the_registry_of_windows(fresh: Path, monkeypatch: pytest.MonkeyPatch, registry: _Registry, channel: str, says: str) -> None:
    monkeypatch.setattr(sources, "REGISTRY_KEY", r"SOFTWARE\Policies\dagaza\Qube")
    monkeypatch.setitem(sys.modules, "winreg", registry)
    monkeypatch.setattr(sources.sys, "platform", "win32")
    now = policy.state()
    assert now.channel == channel and says in "".join(now.problems) and bool(now.problems) == bool(says)
    assert now.policy.trusted == (channel == "registry" and not says)
    assert registry.asked == [(1, r"SOFTWARE\Policies\dagaza\Qube")]


def test_the_places_are_what_the_guide_says() -> None:
    """None on Windows: anybody can put a file into %ProgramData% (CV99)."""
    assert sources.REGISTRY_KEY == r"SOFTWARE\Policies\dagaza\Qube"
    assert sources.FILES == {
        "darwin": (("profile", "/Library/Managed Preferences/com.dagaza.Qube.plist"), ("file", "/Library/Application Support/Qube/policy.json")),
        "linux": (("file", "/etc/qube/policy.json"),),
    }


@pytest.mark.skipif(sys.platform != "win32", reason="needs a real registry")
def test_a_real_registry(fresh: Path) -> None:
    import winreg

    key = r"SOFTWARE\dagaza-qube-test"
    text = json.dumps(GOOD | {"organisation": "Müller"}, ensure_ascii=False)
    assert sources._from_registry(winreg.HKEY_CURRENT_USER, key) is None
    try:
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, key) as made:
            assert sources._from_registry(winreg.HKEY_CURRENT_USER, key) is None
            winreg.SetValueEx(made, "Policy", 0, winreg.REG_SZ, text)
        found = sources._from_registry(winreg.HKEY_CURRENT_USER, key)
        assert found.trusted and policy.check(found.content).policy.organisation == "Müller"
    finally:
        winreg.DeleteKey(winreg.HKEY_CURRENT_USER, key)
    assert sources._from_registry() is None  # as an ordinary user may ask; no policy on CI


# ---------------------------------------------------------------- the variable


def test_the_variable_is_for_trying_out(fresh: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUBE_POLICY_FILE", f'"{_file(fresh / "mine.json")}" ')
    now = policy.state()
    assert (now.channel, now.policy.organisation, now.policy.trusted) == ("variable", "Example Ltd", False)


@posix
@pytest.mark.parametrize("content", [GOOD, "{", GOOD | {"schema": "x"}], ids=["good", "broken", "wrong"])
def test_the_variable_never_replaces_the_computers_policy(fresh: Path, monkeypatch: pytest.MonkeyPatch, content: Any) -> None:
    _on(monkeypatch, "linux", ("file", _file(fresh / "policy.json", content)))
    _by_root(monkeypatch)
    monkeypatch.setenv("QUBE_POLICY_FILE", str(_file(fresh / "mine.json", GOOD | {"organisation": "Mine"})))
    now = policy.state()
    assert now.channel == "file" and now.policy.organisation != "Mine"


def test_a_file_that_isnt_there_is_a_problem(fresh: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUBE_POLICY_FILE", str(fresh / "gone.json"))
    now = policy.state()
    assert now.channel == "variable" and "FileNotFoundError" in now.problems[0] and "gone" not in now.problems[0]


def test_a_share_that_doesnt_answer_doesnt_hold_up_the_start(fresh: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    answers = threading.Event()

    def waits(*_args: Any) -> None:
        answers.wait(20)
        raise TimeoutError

    monkeypatch.setattr(sources, "_LONGEST_S", 0.05)
    monkeypatch.setattr(sources, "open", waits, raising=False)
    monkeypatch.setenv("QUBE_POLICY_FILE", "//share.example.com/policy.json")
    try:
        assert "can't be read within" in policy.state().problems[0]
    finally:
        answers.set()


# ---------------------------------------------------------------- read once, said once


def test_it_is_read_once(fresh: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _file(fresh / "mine.json")
    monkeypatch.setenv("QUBE_POLICY_FILE", str(path))
    before = policy.state()
    _file(path, "{")
    assert policy.state() is before


def test_nothing_stops_the_start(fresh: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def breaks() -> None:
        raise RuntimeError("made-up path")

    monkeypatch.setattr(sources, "find", breaks)
    now = policy.state()
    assert now.policy == policy.Policy() and now.problems == ("Looking for it failed (RuntimeError)",)
    policy.log_state()


def test_the_log_says_what_became_of_it(fresh: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, "Qube.Policy")
    monkeypatch.setattr(policy, "_kept", policy.State())
    policy.log_state()
    assert not caplog.records
    path = _file(fresh / "somebody" / "mine.json", GOOD | {"later": 1})
    monkeypatch.setenv("QUBE_POLICY_FILE", str(path))
    for content, says in ((GOOD | {"later": 1}, "with 0 connections"), (GOOD | {"license": 5}, "isn't used: license: text is needed")):
        _file(path, content)
        monkeypatch.setattr(policy, "_kept", None)
        caplog.clear()
        policy.log_state()
        assert says in caplog.text and "Example Ltd" not in caplog.text and "somebody" not in caplog.text
        assert ("doesn't know: later" in caplog.text) == ("later" in content)


# ---------------------------------------------------------------- before the roll-out


@pytest.mark.parametrize(("content", "code", "says"), [
    (GOOD, 0, "Qube can use this policy.\nConnections: none\n"),
    (GOOD | {"license": 5, "later": 1}, 1, "Qube can't use this policy. Problems: 1\n- license: text is needed\nNot known in this version, ignored: later\n"),
])
def test_an_administrator_checks_a_file(tmp_path: Path, content: Any, code: int, says: str, capsys: pytest.CaptureFixture[str]) -> None:
    result = tmp_path / "result.txt"
    argv = ["Qube", "--check-policy", str(_file(tmp_path / "policy.json", content)), str(result)]
    assert policy.check_requested(argv) and policy.check_file(argv) == code
    assert result.read_text(encoding="utf-8") == says == capsys.readouterr().out


def test_the_check_without_a_file_or_a_console(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    odd = _file(tmp_path / "odd.json", GOOD | {"später": 1})
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(io.BytesIO(), encoding="ascii"))
    assert policy.check_file(["Qube", "--check-policy", str(odd), str(tmp_path / "result.txt")]) == 0
    assert "später" in (tmp_path / "result.txt").read_text(encoding="utf-8")
    monkeypatch.setattr(sys, "stdout", None)
    assert policy.check_file(["Qube", "--check-policy"]) == 1
    assert policy.check_file(["Qube", "--check-policy", str(tmp_path / "gone.json")]) == 1
    assert not policy.check_requested(["Qube", "--check-policies"])


def test_the_program_checks_a_file_without_starting(tmp_path: Path) -> None:
    done = subprocess.run([sys.executable, str(ROOT / "qube_entry.py"), "--check-policy", str(_file(tmp_path / "policy.json"))],
                          capture_output=True, text=True, timeout=60, cwd=ROOT, check=False)
    assert (done.returncode, done.stdout) == (0, "Qube can use this policy.\nConnections: none\n"), done.stderr


def test_it_comes_before_certificates_and_without_qt() -> None:
    entry = (ROOT / "qube_entry.py").read_text(encoding="utf-8")
    assert 0 < entry.index("policy.state()") < entry.index("system_certificates.apply()") < entry.index("from PyQt6")
    code = "import sys; from core import policy; policy.state(); print(any(m.startswith('PyQt6') for m in sys.modules), 'core.app_settings' in sys.modules)"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60, cwd=ROOT, check=True)
    assert done.stdout.split() == ["False", "False"]
