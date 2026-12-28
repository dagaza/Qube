"""A token from a command (external inference plan, §5.12, C16b; CD24, CD68). The command is a made-up script."""
from __future__ import annotations

import json
import logging
import os
import sys
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import psutil
import pytest
from PyQt6.QtCore import Qt

import ui.components.inference_consent_dialog as consent_dialog
import ui.views.settings.connection_dialog as mod
from core import app_settings
from core.inference import secrets, token_command
from core.inference.client import InferenceClient
from core.inference.connection_check import run_connection_test
from core.inference.connections import AuthSpec, ConnectionStore, InferenceConnection
from core.inference.discovery import list_models
from core.inference.errors import RequestFailed
from core.inference.report import connection_report
from core.paths import user_data_root
from core.settings_store import get_settings_store
from tests.fixtures.fake_inference_server import FakeInferenceServer, error, finish, model_list, stream, text
from ui.views.settings.connection_dialog import ConnectionDialog

SCRIPT = """import json, pathlib, sys, time
runs = pathlib.Path(__file__).with_suffix(".runs")
n = len(runs.read_text()) + 1 if runs.exists() else 1
runs.write_text("x" * n)
plan = json.loads(pathlib.Path(__file__).with_suffix(".json").read_text())
time.sleep(plan["sleep"])
sys.stderr.write(plan["err"])
sys.stdout.write(plan["out"].replace("{n}", str(n)))
sys.exit(plan["code"])
"""
TOKEN = "made-up-token-{n}"


@pytest.fixture
def clean(_qube_app, monkeypatch):
    def clear() -> None:
        for name in (app_settings.KEY_INFERENCE_CONNECTIONS, app_settings.KEY_INFERENCE_ACTIVE_CONNECTION_ID, app_settings.KEY_INFERENCE_CONSENTS):
            get_settings_store().remove(name)
        (user_data_root() / "secrets" / "inference.json").unlink(missing_ok=True)
        for kept in (secrets._seen, secrets._from_keychain, token_command._kept, token_command._running, token_command._for_now):
            kept.clear()

    clear()
    monkeypatch.setattr("core.inference.client._WAITS_S", (0.0, 0.0))
    yield
    clear()


@pytest.fixture
def script(tmp_path, clean):
    """A command, and what it does."""
    path = tmp_path / "print token.py"  # with a space
    path.write_text(SCRIPT, encoding="utf-8")
    made = SimpleNamespace(command=(sys.executable, str(path)), runs=lambda: len(r.read_text()) if (r := path.with_suffix(".runs")).exists() else 0)

    def does(out: str = TOKEN, *, err: str = "", code: int = 0, sleep: float = 0) -> None:
        path.with_suffix(".json").write_text(json.dumps({"out": out, "err": err, "code": code, "sleep": sleep}), encoding="utf-8")

    made.does = does
    does()
    return made


@pytest.fixture
def server():
    with FakeInferenceServer() as fake:
        fake.api_key = "made-up-token-1"
        fake.pages["/v1/models"] = model_list("m", owned_by="vllm")
        fake.reply = stream(text("OK"), finish())
        yield fake


def _own(command, url: str = "https://models.example.com/v1", *, agreed: bool = True, **values) -> InferenceConnection:
    own = ConnectionStore().add(url, label="Lab", model="m", auth=AuthSpec("token_command", command=tuple(command)), **values)
    if agreed:
        token_command.agree(own)
    return own


def _ask(connection: InferenceConnection, cancelled=lambda: False) -> list:
    return list(InferenceClient().stream_chat(connection, {"model": "m", "messages": [], "stream": True}, timeouts=(5.0, 5.0)).events(cancelled))


# ---------------------------------------------------------------- what it prints


def test_the_token_is_kept_in_memory_only(script) -> None:
    own = _own(script.command)
    assert [token_command.token(own) for _ in range(3)] == ["made-up-token-1"] * 3 and script.runs() == 1
    kept = next(iter(token_command._kept.values()))
    assert secrets.redact("It says made-up-token-1.") == "It says [redacted credential]."
    assert 49 * 60 < kept.until - time.time() <= 50 * 60 and "made-up" not in repr(kept)
    for file in user_data_root().rglob("*"):
        assert not file.is_file() or b"made-up-token" not in file.read_bytes()


@pytest.mark.parametrize("printed", [
    '{"token": "%s", "expires_at": "%s"}', '{"accessToken": "%s", "expiresOn": "2020-01-01 00:00:00.000000", "expires_on": %s}',
    '{"access_token": "%s", "expires_on": "%s"}',
])
def test_json_with_an_end(script, printed) -> None:
    end = int(time.time()) + 600
    as_text = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(end)) if "expires_at" in printed else end
    script.does(printed % ("made-up-token-9", as_text))
    own = _own(script.command)
    assert token_command.token(own) == "made-up-token-9" == token_command.token(own) and script.runs() == 1
    assert next(iter(token_command._kept.values())).until == end - 60


def test_a_new_one_a_minute_before_the_end(script, monkeypatch) -> None:
    own = _own(script.command)
    now = time.time()
    script.does('{"token": "%s", "expires_at": %s}' % (TOKEN, now + 600))
    assert token_command.token(own) == "made-up-token-1"
    monkeypatch.setattr(time, "time", lambda: now + 539)
    assert token_command.token(own) == "made-up-token-1"
    monkeypatch.setattr(time, "time", lambda: now + 541)
    assert token_command.token(own) == "made-up-token-2"


@pytest.mark.parametrize(("printed", "says"), [
    ("", "printed no token"), (" \n", "printed no token"), ("{}", "printed no token"), ('{"token": 5}', "printed no token"),
    ("{not json", "Qube can't read"), ("Your token:\nhidden-1234", "more than a token"), ("hidden token", "more than a token"), ("tokén-hidden", "more than a token"),
    ("x" * 40_000, "more than a token"),
])
def test_something_else_is_printed(script, printed, says) -> None:
    script.does(printed)
    with pytest.raises(token_command.CommandProblem, match=says) as problem:
        token_command.token(_own(script.command))
    assert "hidden" not in str(problem.value) and not token_command._kept


# ---------------------------------------------------------------- when it fails


def test_its_complaint_is_shown_without_tokens(script, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    script.does("made-up-token-in-output-123", code=3, err="ERROR: Please run 'az login'.\n  old made-up-token-in-output-123, "
                "Bearer abc123, eyJhbGciOi.eyJzdWIiOi.c2lnbmF0dXJl " + "k" * 44)
    own = _own(script.command, "http://127.0.0.1:9/v1")
    with pytest.raises(RequestFailed) as failed:
        _ask(own)
    failure = failed.value.failure
    assert failure.kind == "NoKey" and failure.message == (
        "Lab: The command for the token failed: ERROR: Please run 'az login'. old [redacted credential], Bearer … … …")
    assert "az login" not in caplog.text and "made-up-token" not in caplog.text and script.runs() == 1


def test_a_failure_without_words_and_a_long_one(script) -> None:
    script.does("", code=7)
    own = _own(script.command)
    with pytest.raises(token_command.CommandProblem, match=r"failed \(exit code 7\)\.$"):
        token_command.token(own)
    script.does("", code=1, err="word " * 500)
    with pytest.raises(token_command.CommandProblem) as problem:
        token_command.token(own)
    assert len(str(problem.value)) < 360 and str(problem.value).endswith("…")
    script.does()
    assert token_command.token(own) == "made-up-token-3", "a failure isn't kept"


def test_a_program_that_isnt_there(clean) -> None:
    with pytest.raises(token_command.CommandProblem, match="can't find the program “no-such-program”"):
        token_command.token(_own(["/hidden/no-such-program"]))


def _runs(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def test_it_is_ended_with_what_it_started(tmp_path, clean, monkeypatch) -> None:
    monkeypatch.setattr(token_command, "_LONGEST_S", 3.0)
    pids = tmp_path / "pids"
    code = (f"import os,subprocess,sys,time; p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
            f"open({str(pids)!r},'w').write(f'{{os.getpid()}} {{p.pid}}'); time.sleep(60)")
    began = time.monotonic()
    with pytest.raises(token_command.CommandProblem, match="didn't finish within 3 s"):
        token_command.token(_own([sys.executable, "-c", code]))
    assert time.monotonic() - began < 15
    left = [int(p) for p in pids.read_text().split()]
    end = time.monotonic() + 5
    while any(map(_runs, left)):
        assert time.monotonic() < end
        time.sleep(0.05)


def test_stop_doesnt_wait_for_it(script, monkeypatch) -> None:
    monkeypatch.setattr(token_command, "_LONGEST_S", 2.0)
    script.does(sleep=30)
    own, began = _own(script.command, "http://127.0.0.1:9/v1"), time.monotonic()
    _ask(own, lambda: time.monotonic() - began > 0.3)
    assert time.monotonic() - began < 1.8


def test_two_at_once_share_one_run(script) -> None:
    script.does(sleep=0.5)
    own, got = _own(script.command), []
    threads = [threading.Thread(target=lambda: got.append(token_command.token(own))) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(20)
    assert got == ["made-up-token-1"] * 5 and script.runs() == 1


# ---------------------------------------------------------------- how it runs


def test_the_programs_surroundings(clean, monkeypatch, tmp_path) -> None:
    """Not Qube's own libraries, and places that an app without a terminal doesn't know."""
    ours, theirs, extra = tmp_path / "bundle", tmp_path / "theirs", tmp_path / "extra"
    for folder in (ours, theirs, extra):
        folder.mkdir()
    llama = str(tmp_path / "llama_cpp" / "lib")
    monkeypatch.setattr(sys, "_MEIPASS", str(ours), raising=False)
    monkeypatch.setattr(token_command, "_ALSO", (str(extra), str(tmp_path / "missing")))
    monkeypatch.setenv("PATH", os.pathsep.join([str(ours / "bin"), llama, str(theirs)]))
    monkeypatch.setenv("LD_LIBRARY_PATH", os.pathsep.join([llama, str(theirs)]))
    monkeypatch.setenv("DYLD_LIBRARY_PATH", str(ours))
    found = token_command._environment()
    assert found["PATH"].split(os.pathsep) == [str(theirs)] + ([] if sys.platform == "win32" else [str(extra)])
    assert found["LD_LIBRARY_PATH"] == str(theirs) and "DYLD_LIBRARY_PATH" not in found
    monkeypatch.setenv("LD_LIBRARY_PATH_ORIG", str(extra))
    assert token_command._environment()["LD_LIBRARY_PATH"] == str(extra) and "LD_LIBRARY_PATH_ORIG" not in token_command._environment()


def test_no_shell_reads_the_words(clean) -> None:
    code = "import sys; print('-'.join(sys.argv[1:]))"
    assert token_command.token(_own([sys.executable, "-c", code, "$HOME", "a;b", "*"])) == "$HOME-a;b-*"


@pytest.mark.parametrize(("line", "words"), [
    ("gcloud auth print-access-token", ("gcloud", "auth", "print-access-token")), (r'"C:\Program Files\x\az.cmd" login', (r"C:\Program Files\x\az.cmd", "login")),
    ("az --query 'a b'  -o tsv ", ("az", "--query", "a b", "-o", "tsv")), ("op read op://vault/#1", ("op", "read", "op://vault/#1")), ("", ()),
])
def test_a_line_as_words(line, words) -> None:
    assert token_command.split(line) == words == token_command.split(token_command.join(words))


def test_every_word_comes_back(clean) -> None:
    words = ("a", "", "b c", 'd"e', "f'g", "h\\", "#i", "\"'\" j")
    assert token_command.split(token_command.join(words)) == words


@pytest.mark.parametrize(("line", "says"), [('az "x', "quotation mark is missing"), ("az | head", "without a shell"), ("a && b", "without a shell")])
def test_a_line_that_cant_be_used(line, says) -> None:
    with pytest.raises(ValueError, match=says):
        token_command.split(line)


# ---------------------------------------------------------------- the settings


def test_it_is_saved_as_a_list(clean) -> None:
    own = _own(["az", "a b"])
    assert app_settings.get_inference_connections()[own.id]["auth"] == {"type": "token_command", "command": ["az", "a b"]}
    assert ConnectionStore().find(own.id).auth == AuthSpec("token_command", command=("az", "a b"))
    assert ConnectionStore().update(own.id, auth=AuthSpec("bearer", command=("az",))).auth == AuthSpec("bearer")


@pytest.mark.parametrize("command", [None, [], [""], [" "], "az login", ["az", 5], ["az", "a\nb"], ["az", "\u202eb"], ["az", " " * 1_000]])
def test_a_command_that_cant_be_shown_isnt_used(clean, command) -> None:
    app_settings.set_inference_connections({"x": {"base_url": "https://models.example.com/v1", "auth": {"type": "token_command", "command": command}}})
    assert ConnectionStore().find("x").auth == AuthSpec()


# ---------------------------------------------------------------- the user's yes


def test_a_restored_command_doesnt_run(script, server) -> None:
    own = _own(script.command, server.base_url, agreed=False)
    with pytest.raises(RequestFailed, match="hasn't run the command for the token on this computer yet") as failed:
        _ask(own)
    assert failed.value.failure.kind == "NoKey" and script.runs() == 0 and not server._requests
    with pytest.raises(RequestFailed):
        list_models(own)
    assert script.runs() == 0
    token_command.agree(own)
    assert _ask(own) and script.runs() == 1


@pytest.mark.parametrize("change", [
    {"auth": AuthSpec("token_command", command=("other",))}, {"base_url": "https://other.example.com/v1"}, {"base_url": "https://models.example.com:444/v1"},
    {"proxy": "http://proxy.example.com:3128"}, {"ca_file": "/tmp/ca.pem"}, {"id": "another"},
])
def test_the_yes_is_for_this_command_and_server(clean, change) -> None:
    own = _own(["az"])
    assert not token_command.must_ask(own) and not token_command.must_ask(replace(own, label="Other", model="n", base_url="https://models.example.com/x/v1"))
    assert token_command.must_ask(replace(own, **change))


def test_the_yes_stays_out_of_the_settings_and_leaves_keys_alone(clean) -> None:
    keep = secrets._path()
    keep.parent.mkdir(parents=True, exist_ok=True)
    keep.write_text(json.dumps({"other": {"stored": "file", "key": "a-made-up-key"}}), encoding="utf-8")
    first, second = _own(["az"]), _own(["gcloud"])
    assert secrets.resolve("other") == "a-made-up-key" and "agreed" not in json.dumps(app_settings.get_inference_connections())
    assert not token_command.must_ask(first) and not token_command.must_ask(second)
    assert secrets.forget(first.id) and token_command.must_ask(first) and not token_command.must_ask(second)
    ConnectionStore().remove(second.id)
    assert json.loads(keep.read_text(encoding="utf-8")) == {"other": {"stored": "file", "key": "a-made-up-key"}}


def test_a_yes_that_cant_be_kept_counts_for_now(clean, monkeypatch) -> None:
    def full(*_a) -> None:
        raise OSError

    monkeypatch.setattr(secrets, "_write", full)
    own = _own(["az"])
    assert not token_command.must_ask(own)
    token_command._for_now.clear()
    assert token_command.must_ask(own)


def test_other_sign_ins_ask_nothing(clean) -> None:
    assert not any(token_command.must_ask(InferenceConnection("x", "X", "auto", "https://a.example.com/v1", auth=AuthSpec(t, "X-A"))) for t in ("none", "bearer", "header"))


# ---------------------------------------------------------------- the request


def test_the_token_signs_a_request(script, server) -> None:
    own = _own(script.command, server.base_url)
    assert _ask(own) and [m.id for m in list_models(own)] == ["m"]
    assert {r.headers.get("Authorization") for r in server._requests} == {"Bearer made-up-token-1"} and script.runs() == 1


def test_a_refused_token_is_renewed_once(script, server) -> None:
    own = _own(script.command, server.base_url)
    assert _ask(own)
    server.api_key = "made-up-token-2"  # the first has run out
    assert _ask(own) and script.runs() == 2
    server.api_key = "nothing-fits"
    before = len(server._requests)
    with pytest.raises(RequestFailed) as failed:
        _ask(own)
    assert failed.value.failure.kind == "AuthRejected" and script.runs() == 3 and len(server._requests) - before <= 2


def test_a_fresh_token_that_is_refused_isnt_renewed(script, server) -> None:
    server.api_key = "nothing-fits"
    with pytest.raises(RequestFailed, match="rejected the credentials"):
        _ask(_own(script.command, server.base_url))
    assert script.runs() == 1


def test_a_token_that_has_run_out_already_is_tried_twice_at_most(script, server) -> None:
    """Such a token isn't kept, so nothing else would end this."""
    script.does('{"token": "%s", "expires_at": 1000}' % TOKEN)
    server.api_key = "nothing-fits"
    with pytest.raises(RequestFailed, match="rejected the credentials"):
        _ask(_own(script.command, server.base_url))
    assert script.runs() == 2 == len(server._requests)


def test_not_allowed_isnt_a_token_that_ran_out(script, server) -> None:
    own = _own(script.command, server.base_url)
    assert _ask(own)
    server.reply = error(403, "No access.")
    with pytest.raises(RequestFailed):
        _ask(own)
    assert script.runs() == 1


def test_the_connection_test_and_the_report(script, server) -> None:
    own = _own(script.command, server.base_url)
    check = run_connection_test(own)
    assert check.works and check.steps["sign_in"].text == "The server answers with the command's token."
    report = connection_report(own)
    assert "Sign-in: a token from a command" in report and "print token" not in report and "made-up-token" not in report
    server.api_key = "nothing-fits"
    assert run_connection_test(own).steps["sign_in"].text.endswith("(401). Check that the command's account may use this server.")
    script.does("", code=1, err="Please sign in.")
    step = run_connection_test(own).steps["sign_in"]
    assert step.state == "failed" and step.text == "Lab: The command for the token failed: Please sign in."


# ---------------------------------------------------------------- on screen


@pytest.fixture
def answers(monkeypatch) -> SimpleNamespace:
    """What the question said, and its answer."""
    seen = SimpleNamespace(said=[], yes=True)

    def run(dialog) -> int:
        assert dialog.message_label.textFormat() == Qt.TextFormat.PlainText, "nothing in the command may change how it looks"
        seen.said.append(dialog.message_label.text())
        (dialog.accept if seen.yes else dialog.reject)()
        return dialog.result()

    monkeypatch.setattr(consent_dialog.CommandConsentDialog, "exec", run)
    return seen


def test_the_question_before_a_message(clean, answers) -> None:
    own = _own(["az", "<b>x</b> y"], "http://127.0.0.1:9/v1", agreed=False)
    answers.yes = False
    assert not consent_dialog.may_use_server(None, own) and token_command.must_ask(own)
    answers.yes = True
    assert consent_dialog.may_use_server(None, own) and consent_dialog.may_use_server(None, own) and len(answers.said) == 2
    assert 'Lab signs in with a token. To get one, Qube runs this command on your computer:\n\naz "<b>x</b> y"\n\n' in answers.said[0]


def test_who_refuses_the_server_isnt_asked_about_the_command(clean, answers, monkeypatch) -> None:
    monkeypatch.setattr(consent_dialog, "_may_send_to", lambda *_a: False)
    assert not consent_dialog.may_use_server(None, _own(["az"], agreed=False)) and answers.said == []


@pytest.fixture
def dialog(clean, monkeypatch):
    made = ConnectionDialog(None, is_dark=True)
    made.show()
    yield made
    made._end_test()
    _wait(lambda: not made._busy)
    made._baseline = made._fields()
    made.close()
    made.deleteLater()


def _wait(ready) -> None:
    from PyQt6.QtWidgets import QApplication

    end = time.monotonic() + 15
    while not ready():
        assert time.monotonic() < end, "it never came"
        QApplication.processEvents()
        time.sleep(0.005)


def _pick_command(dialog) -> None:
    menu = dialog.auth_btn.menu()
    menu.aboutToShow.emit()
    entries = menu.actions()[0].defaultWidget()
    entries.itemClicked.emit(next(entries.item(i) for i in range(entries.count()) if entries.item(i).text() == "Token from a command"))


def _test(dialog) -> None:
    dialog.test_btn.click()
    _wait(lambda: dialog._stop is None)


def _save(dialog) -> None:
    dialog.save_btn.click()
    _wait(lambda: not dialog._busy)


@pytest.mark.ui
def test_what_the_user_types_needs_no_question(dialog, script, server, answers) -> None:
    dialog.new_btn.click()
    dialog.address_edit.setText(server.base_url)
    assert not dialog.command_edit.isVisible()
    _pick_command(dialog)
    assert dialog.command_edit.isVisible() and not dialog.key_edit.isVisible() and dialog._rows["env"].isHidden()
    dialog.save_btn.click()
    assert dialog._errors["command"].text() == "Enter the command that prints the token."
    dialog.command_edit.setText("az | head")
    dialog.save_btn.click()
    assert "without a shell" in dialog._errors["command"].text() and len(ConnectionStore().all()) == 2
    dialog.command_edit.setText(token_command.join(script.command))
    _test(dialog)
    assert dialog.status.text() == "The connection works. Save it to use it." and script.runs() == 1
    assert not token_command._for_now and not secrets._path().exists(), "a test keeps nothing"
    _save(dialog)
    own = ConnectionStore().all()[-1]
    assert own.auth == AuthSpec("token_command", command=script.command) and not token_command.must_ask(own) and answers.said == []
    assert dialog.command_edit.text() == token_command.join(script.command) and not dialog.has_unsaved_changes()
    dialog.address_edit.setText(server.base_url.replace("127.0.0.1", "localhost"))
    _save(dialog)
    assert not token_command.must_ask(ConnectionStore().find(own.id)) and answers.said == []


@pytest.mark.ui
def test_a_restored_command_asks_before_a_test(dialog, script, server, answers) -> None:
    own = _own(script.command, server.base_url, agreed=False)
    dialog._reload()
    dialog._show(own)
    dialog.name_edit.setText("Renamed")
    _save(dialog)
    assert token_command.must_ask(ConnectionStore().find(own.id)), "to save it isn't a yes"
    answers.yes = False
    dialog.test_btn.click()
    assert len(answers.said) == 1 and script.runs() == 0 and dialog._stop is None
    answers.yes = True
    dialog.name_edit.setText("Again")
    _test(dialog)
    assert script.runs() == 1 and "works" in dialog.status.text()
    _save(dialog)
    assert not token_command.must_ask(ConnectionStore().find(own.id)) and len(answers.said) == 2


@pytest.mark.ui
def test_a_yes_during_a_test_and_a_command_typed_anew_need_no_second_question(dialog, script, server, answers) -> None:
    tested, typed = _own(script.command, "https://models.example.com/v1", agreed=False), _own(["restored"], agreed=False)
    dialog._reload()
    dialog._show(tested)
    dialog.address_edit.setText(server.base_url)
    _test(dialog)
    _save(dialog)
    assert not token_command.must_ask(ConnectionStore().find(tested.id)) and len(answers.said) == 1
    dialog._show(typed)
    dialog.command_edit.setText("az login")
    _save(dialog)
    assert not token_command.must_ask(ConnectionStore().find(typed.id)) and len(answers.said) == 1


@pytest.mark.ui
def test_the_old_key_goes_and_so_does_the_yes(dialog, script, answers, monkeypatch) -> None:
    monkeypatch.setattr(secrets, "_keychain_keeps", lambda *_a: False)
    monkeypatch.setattr(secrets, "_keychain_forgets", lambda *_a: True)
    own = ConnectionStore().add("https://models.example.com/v1", label="Lab", auth=AuthSpec("bearer"))
    secrets.store(own.id, "a-made-up-key-1234")
    dialog._reload()
    dialog._show(own)
    _pick_command(dialog)
    dialog.command_edit.setText("az")
    _save(dialog)
    saved = ConnectionStore().find(own.id)
    assert secrets.where(own.id) == "" and not token_command.must_ask(saved)
    monkeypatch.setattr(mod, "PrestigeDialog", lambda *_a, **_k: SimpleNamespace(exec=lambda: True))
    dialog.delete_btn.click()
    _wait(lambda: not dialog._busy)
    assert ConnectionStore().find(own.id) is None and secrets.agreed_command(own.id) == ""
