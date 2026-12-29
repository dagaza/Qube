"""Settings → Manage connections (external inference plan, §5.14, C12b). Made-up servers and keys."""
from __future__ import annotations

import shutil
import sys
import threading
import time
import types
from types import SimpleNamespace

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QLineEdit, QWidget

import ui.views.settings.connection_dialog as mod
from core import app_settings
from core.inference import locality, secrets
from core.inference.connection_check import last_check
from core.inference.connections import BUILTINS, LMSTUDIO_ID, OLLAMA_ID, AuthSpec, ConnectionStore
from core.paths import user_data_root
from core.settings_store import get_settings_store
from tests.fixtures.fake_inference_server import FakeInferenceServer, error, finish, model_list, stream, text
from tests.fixtures.made_up_ca import MadeUpCa
from ui.views.settings.connection_dialog import ConnectionDialog
from ui.views.settings.handlers.ai_models import AiModelsHandlersMixin, provider_choices

pytestmark = pytest.mark.ui

KEYS = (app_settings.KEY_INFERENCE_CONNECTIONS, app_settings.KEY_INFERENCE_ACTIVE_CONNECTION_ID, app_settings.KEY_INFERENCE_CONSENTS)
KEY = "a-made-up-key-1234"
FINE = stream(text("OK"), finish())


class _Keychain:
    def __init__(self) -> None:
        self.kept: dict[str, str] = {}
        self.locked = False
        self.threads: set[str] = set()

    def _use(self) -> None:
        self.threads.add(threading.current_thread().name)
        if self.locked:
            raise RuntimeError("locked")

    def get_password(self, _service, user):
        self._use()
        return self.kept.get(user)

    def set_password(self, _service, user, key) -> None:
        self._use()
        self.kept[user] = key

    def delete_password(self, _service, user) -> None:
        self._use()
        del self.kept[user]


@pytest.fixture
def keychain(monkeypatch) -> _Keychain:
    found = _Keychain()
    monkeypatch.setitem(sys.modules, "keyring", types.SimpleNamespace(get_keyring=lambda: found))
    return found


@pytest.fixture
def store(_qube_app, keychain, monkeypatch):
    def clear() -> None:
        for name in KEYS:
            get_settings_store().remove(name)
        secrets._from_keychain.clear()
        secrets._seen.clear()
        shutil.rmtree(user_data_root() / "secrets", ignore_errors=True)

    clear()
    monkeypatch.setattr("core.inference.client._WAITS_S", (0.0, 0.0))
    yield ConnectionStore()
    clear()


@pytest.fixture
def server():
    with FakeInferenceServer() as fake:
        fake.pages["/v1/models"] = model_list("m", owned_by="vllm")
        fake.reply = FINE
        yield fake


@pytest.fixture
def asked(monkeypatch) -> SimpleNamespace:
    """The questions asked, and the answer they get."""
    seen = SimpleNamespace(messages=[], answer=True)

    def dialog(_parent, _title, message, **_options):
        seen.messages.append(message)
        return SimpleNamespace(exec=lambda: seen.answer or None)

    monkeypatch.setattr(mod, "PrestigeDialog", dialog)
    return seen


@pytest.fixture
def open_dialog(store, asked):
    dialogs = []

    def make(*, dark: bool = True) -> ConnectionDialog:
        dialog = ConnectionDialog(None, is_dark=dark)
        dialog.show()
        QApplication.processEvents()
        dialogs.append(dialog)
        return dialog

    yield make
    for dialog in dialogs:
        dialog._end_test()
        _wait(lambda dialog=dialog: not dialog._busy)
        dialog._baseline = dialog._fields()
        dialog.close()
        dialog.deleteLater()
    QApplication.processEvents()


def _wait(ready, timeout: float = 10.0) -> None:
    end = time.monotonic() + timeout
    while not ready():
        assert time.monotonic() < end, "it never came"
        QApplication.processEvents()
        time.sleep(0.005)


def _rows(dialog) -> list[str]:
    return [dialog.connection_list.item(i).text() for i in range(dialog.connection_list.count())]


def _choose(dialog, label: str) -> None:
    dialog.connection_list.setCurrentRow(next(i for i, row in enumerate(_rows(dialog)) if row.startswith(label)))


def _pick(button, label: str) -> None:
    """Click an entry of a menu."""
    button.menu().aboutToShow.emit()
    entries = button.menu().actions()[0].defaultWidget()
    entries.itemClicked.emit(next(entries.item(i) for i in range(entries.count()) if entries.item(i).text() == label))


def _menu_closes(button) -> list[str]:
    """The entries of a menu that is open. It is closed again."""
    menu = button.menu()
    assert menu.isVisible()
    entries = menu.actions()[0].defaultWidget()
    menu.hide()
    return [entries.item(i).text() for i in range(entries.count())]


def _save(dialog) -> None:
    dialog.save_btn.click()
    _wait(lambda: not dialog._busy)


def _test(dialog) -> None:
    dialog.test_btn.click()
    _wait(lambda: dialog._stop is None)


def _steps(dialog) -> dict[str, str]:
    return {name: label.text() for name, label in dialog.step_labels.items() if label.isVisible()}


def _error(dialog) -> tuple[str, str]:
    """The one field that is refused, and what it says."""
    (found,) = [(name, label.text()) for name, label in dialog._errors.items() if not label.isHidden()]
    return found


# ---------------------------------------------------------------- the plan's acceptance


def test_with_the_address_and_the_key_only(open_dialog, store, server, keychain) -> None:
    """Without typing /v1 or a model."""
    server.api_key = KEY
    dialog = open_dialog()
    dialog.new_btn.click()
    dialog.address_edit.setText(server.base_url.removesuffix("/v1"))
    _pick(dialog.auth_btn, "API key")
    dialog.key_edit.setText(f" {KEY}\n")
    _test(dialog)
    assert dialog.status.text() == "The connection works. Save it to use it." and dialog.model_edit.text() == "m"
    assert set(_steps(dialog)) == set(mod.STEP_NAMES) and _steps(dialog)["sign_in"] == "✓  Sign-in: The server answers with this key."
    assert len(store.all()) == 2 and keychain.kept == {}, "a test keeps nothing"
    _save(dialog)
    own = store.all()[-1]
    assert (own.label, own.base_url, own.model, own.auth) == ("127.0.0.1", server.base_url, "m", AuthSpec("bearer"))
    assert store.typed(own).server_type == "vllm" and own.server_type == "auto" and keychain.kept == {own.id: KEY}
    assert dialog.status.text() == "Saved. The key is in your system's keychain." and dialog.key_edit.text() == "" and not dialog.save_btn.isEnabled()
    assert len(_steps(dialog)) == 9, "what the test said can still be read"
    assert store.active().id == LMSTUDIO_ID and dialog.use_btn.isEnabled()
    dialog.use_btn.click()
    assert store.active() == own and not dialog.use_btn.isEnabled() and _rows(dialog) == ["LM Studio", "Ollama", "127.0.0.1  ·  in use"]


# ---------------------------------------------------------------- adding and changing


def test_every_field_is_saved_and_shown_again(open_dialog, store, tmp_path) -> None:
    ca = MadeUpCa(tmp_path)
    cert, key = ca.client()
    dialog = open_dialog()
    dialog.new_btn.click()
    typed = {"name": "Lab", "address": "http://127.0.0.1:9/v1", "header": "X-API-Key", "key": KEY, "command": "", "model": "gemma", "helper": "gemma-small", "window": "32,768",
             "env": "LAB_KEY", "ca": ca.file, "cert": cert, "cert_key": key, "proxy_address": "http://proxy.example.com:3128", "connect": "5", "stall": "60", "wall": "1200"}
    for name, value in typed.items():
        dialog._edits[name].setText(value)
    _pick(dialog.type_btn, "OpenAI-compatible")
    _pick(dialog.auth_btn, "API key in a custom header")
    _pick(dialog.sampling_btn, "Qube's settings")
    _pick(dialog.proxy_btn, "Another proxy")
    _save(dialog)
    own = store.all()[-1]
    assert own.proxy == typed["proxy_address"] and own.helper_model == "gemma-small"
    assert (own.label, own.server_type, own.model, own.sampling_mode, own.context_tokens) == ("Lab", "openai", "gemma", "qube_settings", 32768)
    assert (own.connect_timeout_s, own.stall_timeout_s, own.wall_timeout_s, own.auth) == (5, 60, 1200, AuthSpec("header", "X-API-Key", "LAB_KEY"))
    assert (own.ca_file, own.client_cert_file, own.client_key_file) == (ca.file, cert, key)
    _choose(dialog, "LM Studio")
    _choose(dialog, "Lab")
    assert {n: e.text() for n, e in dialog._edits.items()} == typed | {"key": "", "window": "32768"}
    assert (dialog.type_btn.text(), dialog.auth_btn.text(), dialog.sampling_btn.text()) == ("OpenAI-compatible", "API key in a custom header", "Qube's settings")
    assert dialog.proxy_btn.text() == "Another proxy"
    assert dialog._more.isVisible() and not dialog.has_unsaved_changes()
    dialog.window_edit.clear()
    dialog.wall_edit.clear()
    dialog.name_edit.clear()
    _save(dialog)
    assert store.find(own.id).context_tokens is None and store.find(own.id).wall_timeout_s is None and store.find(own.id).label == "127.0.0.1"
    assert len(store.all()) == 3


@pytest.mark.parametrize(("field", "value", "says"), [
    ("address", "", "This isn't a server's address"), ("address", "http://me:pw@127.0.0.1", "Leave the name and the password out"),
    ("header", "Host", "This can't be the name of the header"), ("key", "schlüssel", "a character that no key has"), ("window", "lots", "such as 32768"),
    ("window", "32", "such as 32768"), ("window", "nan", "such as 32768"), ("env", "not a name", "isn't the name of an environment variable"),
    ("connect", "0", "a number of seconds"), ("stall", "-3", "a number of seconds"), ("wall", "inf", "a number of seconds"),
    ("ca", "ca.pem", "Enter the whole path of the certificate file"), ("cert", "me.pem", "Enter the whole path of the client certificate file"),
])
@pytest.mark.parametrize("button", ["save_btn", "test_btn"])
def test_what_can_t_be_used_is_said_beside_its_field(open_dialog, store, field, value, says, button) -> None:
    dialog = open_dialog()
    dialog.new_btn.click()
    dialog.address_edit.setText("http://127.0.0.1:9")
    _pick(dialog.auth_btn, "API key in a custom header")
    dialog.header_edit.setText("X-API-Key")
    dialog._edits[field].setText(value)
    getattr(dialog, button).click()
    assert _error(dialog)[0] == field and says in _error(dialog)[1] and dialog._errors[field].isVisible()
    assert len(store.all()) == 2 and dialog._stop is None and not dialog._busy
    dialog.name_edit.setText("x")
    assert all(label.isHidden() for label in dialog._errors.values())


def test_a_hidden_field_stops_nothing(open_dialog, store) -> None:
    """A header's name or a key that was typed before signing in was switched off."""
    dialog = open_dialog()
    dialog.new_btn.click()
    dialog.address_edit.setText("http://127.0.0.1:9")
    dialog.header_edit.setText("Host")
    dialog.key_edit.setText(KEY)
    dialog.env_edit.setText("not a name")
    assert not any(dialog._rows[n].isVisible() for n in ("header", "key", "env"))
    _save(dialog)
    assert store.all()[-1].auth == AuthSpec() and not secrets.where(store.all()[-1].id)


def test_enter_saves(open_dialog, store) -> None:
    dialog = open_dialog()
    dialog.new_btn.click()
    QTest.keyClicks(dialog.address_edit, "http://127.0.0.1:9")
    QTest.keyClick(dialog.address_edit, Qt.Key.Key_Return)
    _wait(lambda: not dialog._busy)
    assert store.all()[-1].base_url == "http://127.0.0.1:9/v1" and dialog.isVisible()


def test_one_that_went_from_the_settings_file_meanwhile(open_dialog, store) -> None:
    own = store.add("http://127.0.0.1:9", label="Lab")
    dialog = open_dialog()
    _choose(dialog, "Lab")
    store.remove(own.id)
    dialog.model_edit.setText("m")
    _save(dialog)
    assert [c.label for c in store.all()][2:] == ["Lab"] and store.all()[-1].model == "m"


# ---------------------------------------------------------------- the key


def test_a_stored_key_is_never_shown(open_dialog, store) -> None:
    own = store.add("http://127.0.0.1:9", label="Lab", auth=AuthSpec("bearer"))
    secrets.store(own.id, KEY)
    dialog = open_dialog()
    _choose(dialog, "Lab")
    assert dialog.key_edit.echoMode() is QLineEdit.EchoMode.Password and dialog.key_edit.text() == ""
    assert dialog.key_edit.placeholderText() == "Stored in your system's keychain. Type here to replace it."
    assert not any(KEY in w.text() + w.placeholderText() + w.toolTip() for w in dialog.findChildren(QLineEdit))
    dialog.name_edit.setText("Lab 2")
    _save(dialog)
    assert secrets.resolve(own.id) == KEY, "an empty field keeps it"
    dialog.key_edit.setText("another-made-up-key")
    _save(dialog)
    assert secrets.resolve(own.id) == "another-made-up-key"


def test_without_a_keychain(open_dialog, store, keychain) -> None:
    keychain.locked = True
    own = store.add("http://127.0.0.1:9", label="Lab", auth=AuthSpec("bearer"))
    dialog = open_dialog()
    _choose(dialog, "Lab")
    dialog.key_edit.setText(KEY)
    _save(dialog)
    assert "The key is in a file that only you can read" in dialog.status.text() and secrets.where(own.id) == secrets.FILE
    assert dialog.key_edit.placeholderText() == "Stored in a file that only you can read. Type here to replace it."


def test_a_key_that_can_t_be_kept(open_dialog, store, monkeypatch) -> None:
    def fails(_id, _key):
        raise secrets.KeyProblem("The key couldn't be saved.")

    monkeypatch.setattr(secrets, "store", fails)
    store.add("http://127.0.0.1:9", label="Lab", auth=AuthSpec("bearer"))
    dialog = open_dialog()
    _choose(dialog, "Lab")
    dialog.key_edit.setText(KEY)
    _save(dialog)
    assert dialog.status.text() == "The connection is saved, but its key isn't. The key couldn't be saved."
    assert dialog.status.styleSheet() == dialog._warning_style


def test_switching_sign_in_off_forgets_the_key(open_dialog, store, keychain) -> None:
    own = store.add("http://127.0.0.1:9", label="Lab", auth=AuthSpec("bearer"))
    secrets.store(own.id, KEY)
    dialog = open_dialog()
    _choose(dialog, "Lab")
    _pick(dialog.auth_btn, "API key in a custom header")
    dialog.header_edit.setText("X-API-Key")
    _save(dialog)
    assert keychain.kept == {own.id: KEY}, "still needed"
    _pick(dialog.auth_btn, "None")
    keychain.locked = True
    _save(dialog)
    assert dialog.status.text() == "Saved. The old key may still be in your system's keychain."
    keychain.locked = False
    secrets.store(own.id, KEY)
    dialog.name_edit.setText("Lab 2")
    _save(dialog)
    assert keychain.kept == {} and not secrets.where(own.id) and dialog.status.text() == "Saved."


def test_the_window_never_waits_for_the_keychain(open_dialog, store, keychain, monkeypatch) -> None:
    held, answer = threading.Event(), keychain._use
    monkeypatch.setattr(keychain, "_use", lambda: (answer(), held.wait(10)))
    own = store.add("http://127.0.0.1:9", label="Lab", auth=AuthSpec("bearer"))
    dialog = open_dialog()
    _choose(dialog, "Lab")
    dialog.key_edit.setText(KEY)
    begun = time.monotonic()
    dialog.save_btn.click()
    assert time.monotonic() - begun < 2 and dialog.status.text() == "Saving the key in your system's keychain…"
    assert not any(w.isEnabled() for w in (dialog.save_btn, dialog.test_btn, dialog.new_btn, dialog.delete_btn, dialog.use_btn, dialog.connection_list))
    assert dialog.close_btn.isEnabled() and dialog.name_edit.isReadOnly()
    held.set()
    _wait(lambda: not dialog._busy)
    assert keychain.kept == {own.id: KEY} and keychain.threads == {"qube-keychain"} and dialog.test_btn.isEnabled()


def test_a_background_step_that_breaks_down_frees_the_window(open_dialog, store, monkeypatch) -> None:
    monkeypatch.setattr(mod, "check_url", lambda _url: 1 / 0)
    dialog = open_dialog()
    dialog.new_btn.click()
    dialog.address_edit.setText("http://127.0.0.1:9")
    _save(dialog)
    assert dialog.status.text() == "Qube couldn't finish this. The details are in its log." and dialog.new_btn.isEnabled()


def test_a_lent_key_reaches_its_own_connection_only(store) -> None:
    with secrets.lent("a", KEY):
        assert secrets.resolve("a") == KEY and secrets.resolve("b") == "" and secrets.redact(f"<{KEY}>") == "<[redacted credential]>"
    assert secrets.resolve("a") == "" and secrets.where("a") == ""


# ---------------------------------------------------------------- testing


def test_a_failed_test_can_be_saved_anyway(open_dialog, store, server) -> None:
    server.reply = error(500, "Out of memory")
    dialog = open_dialog()
    dialog.new_btn.click()
    dialog.address_edit.setText(server.base_url)
    _test(dialog)
    assert dialog.status.text() == "The connection doesn't work yet. You can save it all the same."
    assert _steps(dialog)["reply"].startswith("✗  Reply: ") and "Out of memory" in _steps(dialog)["reply"] and "window" not in _steps(dialog)
    assert dialog.step_labels["reply"].accessibleName().startswith("Failed: Reply")
    _save(dialog)
    assert dialog.status.text() == "Saved, although the test failed." and dialog.status.styleSheet() == dialog._warning_style and len(store.all()) == 3


def test_several_models_to_choose_from(open_dialog, store, server) -> None:
    server.pages["/v1/models"] = model_list("a", "b", "bge-m3", owned_by="vllm")
    dialog = open_dialog()
    dialog.new_btn.click()
    dialog.address_edit.setText(server.base_url)
    _test(dialog)
    assert _steps(dialog)["model"] == "✗  Model: The server has 2 chat models. Choose one." and dialog.model_btn.isVisible()
    assert dialog._models == ["a", "b"], "one that only embeds can't chat"
    _pick(dialog.model_btn, "b")
    assert dialog.model_edit.text() == "b" and dialog.model_btn.text() == "Choose…" and _steps(dialog) == {}, "that was about no model"
    _test(dialog)
    assert "works" in dialog.status.text()


def test_the_models_without_a_test(open_dialog, store, server) -> None:
    """The button asks the server for them when Qube doesn't know them yet, and no model has to work for that."""
    server.pages["/v1/models"] = model_list("a", "b", "bge-m3", owned_by="vllm")
    own = store.add(server.base_url, label="Mine", model="a")
    dialog = open_dialog()
    _choose(dialog, "Mine")
    assert dialog.model_btn.isVisible() and dialog.model_btn.menu() is None
    dialog.model_btn.click()
    assert dialog.status.text() == "Asking the server for its models…" and dialog.test_btn.text() == "Cancel" and not dialog.model_btn.isEnabled()
    _wait(lambda: dialog._stop is None)
    assert _menu_closes(dialog.model_btn) == ["a", "b"] and dialog.status.text() == "" and _steps(dialog) == {} and dialog.model_btn.isEnabled()
    assert server.requests == [] and dialog._check is None and last_check(store.find(own.id)) is None, "that was no test"
    _pick(dialog.model_btn, "b")
    assert dialog.model_edit.text() == "b" and dialog.model_btn.menu() is not None, "they are known now"
    dialog.address_edit.setText("http://127.0.0.1:9")
    assert dialog.model_btn.menu() is None, "another server has others"


@pytest.mark.parametrize(("page", "says", "steps"), [
    (error(500, "Out of memory"), "Qube couldn't get the list of models. You can type the model's name.", ["server"]),
    (error(404, "Not here"), "The server lists no chat model. Type the model's name.", []),
    (model_list("bge-m3", owned_by="vllm"), "The server lists no chat model. Type the model's name.", []),
])
def test_no_models_to_choose_from(open_dialog, server, page, says, steps) -> None:
    server.pages["/v1/models"] = page
    dialog = open_dialog()
    dialog.new_btn.click()
    dialog.model_btn.click()
    assert _error(dialog)[0] == "address" and dialog._stop is None, "there is nobody to ask yet"
    dialog.address_edit.setText(server.base_url)
    dialog.model_btn.click()
    _wait(lambda: dialog._stop is None)
    assert dialog.status.text() == says and list(_steps(dialog)) == steps and dialog.model_btn.menu() is None and dialog.model_btn.isEnabled()


def test_asking_for_the_models_can_be_cancelled(open_dialog, server) -> None:
    held = threading.Event()
    server.pages["/v1/models"] = lambda *_a: held.wait(10)
    dialog = open_dialog()
    dialog.new_btn.click()
    dialog.address_edit.setText(server.base_url)
    dialog.model_btn.click()
    dialog.test_btn.click()
    held.set()
    assert dialog._stop is None and dialog.status.text() == "Cancelled." and dialog.test_btn.text() == "Test connection"


def test_an_edit_ends_the_test_and_its_results(open_dialog, server) -> None:
    dialog = open_dialog()
    dialog.new_btn.click()
    dialog.address_edit.setText(server.base_url)
    _test(dialog)
    dialog.name_edit.setText("Lab")
    assert dialog._result and len(_steps(dialog)) == 9, "a name changes nothing"
    dialog.address_edit.setText("http://127.0.0.1:9")
    assert dialog._result is None and _steps(dialog) == {}


@pytest.mark.parametrize("way", ["the button", "an edit", "another one", "closing"])
def test_a_test_can_be_ended(open_dialog, store, server, way) -> None:
    asked_it, held = threading.Event(), threading.Event()
    server.reply = lambda _handler, _body: (asked_it.set(), held.wait(10))
    store.add(server.base_url, label="Lab", model="m")
    dialog = open_dialog()
    _choose(dialog, "Lab")
    dialog.test_btn.click()
    assert dialog.test_btn.text() == "Cancel the test" and not dialog.has_unsaved_changes()
    _wait(asked_it.is_set)
    stop = dialog._stop
    {"the button": dialog.test_btn.click, "an edit": lambda: dialog.model_edit.setText("n"), "another one": lambda: _choose(dialog, "Ollama"),
     "closing": dialog.close_btn.click}[way]()
    assert stop.is_set() and dialog._stop is None
    _wait(lambda: not any(t.name == "connection-test" for t in threading.enumerate()))
    QApplication.processEvents()
    held.set()
    assert _steps(dialog) == {} and dialog._result is None and dialog.isVisible() == (way != "closing")
    if way != "closing":
        assert dialog.test_btn.text() == "Test connection" and (dialog.status.text() == "The test was cancelled.") == (way == "the button")


def test_a_typed_key_is_tested_without_touching_the_stored_one(open_dialog, store, server, keychain) -> None:
    own = store.add(server.base_url, label="Lab", auth=AuthSpec("bearer"), model="m")
    secrets.store(own.id, "the-old-made-up-key")
    server.api_key = KEY
    dialog = open_dialog()
    _choose(dialog, "Lab")
    _test(dialog)
    assert _steps(dialog)["sign_in"].startswith("✗")
    dialog.key_edit.setText(KEY)
    meanwhile = []
    server.reply = lambda handler, body: (meanwhile.append(secrets.resolve(own.id)), FINE(handler, body))
    _test(dialog)
    assert meanwhile == ["the-old-made-up-key"] * 2, "a chat goes on with the stored key, during the reply and the question whether it can think"
    assert "works" in dialog.status.text() and keychain.kept == {own.id: "the-old-made-up-key"} and secrets._lent == {}


def test_a_missing_key_doesn_t_send_the_user_where_they_are(open_dialog, server) -> None:
    dialog = open_dialog()
    dialog.new_btn.click()
    dialog.address_edit.setText(server.base_url)
    _pick(dialog.auth_btn, "API key")
    _test(dialog)
    assert _steps(dialog)["sign_in"].endswith("needs a key, but none is stored.")


def test_testing_a_saved_connection_keeps_what_it_found(open_dialog, store, server) -> None:
    own = store.add(server.base_url, label="Lab")
    dialog = open_dialog()
    _choose(dialog, "Lab")
    _test(dialog)
    assert store.find(own.id).model == "m" == dialog.model_edit.text() and store.typed(own).server_type == "vllm"
    assert not dialog.has_unsaved_changes() and dialog.status.text() == "The connection works."


def test_a_test_that_breaks_down(open_dialog, monkeypatch, store) -> None:
    monkeypatch.setattr(mod, "run_connection_test", lambda *_a, **_k: 1 / 0)
    dialog = open_dialog()
    _test(dialog)
    assert dialog.status.text() == "The test couldn't be finished." and dialog.test_btn.text() == "Test connection"


# ---------------------------------------------------------------- addresses without encryption


@pytest.mark.parametrize(("address", "says"), [("8.8.8.8", "and the server is on the internet"), ("192.168.1.2", "Others on the same network could read")])
def test_a_key_over_http(open_dialog, store, monkeypatch, address, says) -> None:
    monkeypatch.setattr(locality, "_addresses", lambda _host: [address])
    dialog = open_dialog()
    dialog.new_btn.click()
    dialog.address_edit.setText("http://models.example.test/v1")
    _pick(dialog.auth_btn, "API key")
    dialog.key_edit.setText(KEY)
    _save(dialog)
    assert says in dialog.status.text() and dialog.status.styleSheet() == dialog._warning_style and len(store.all()) == 3


# ---------------------------------------------------------------- the ones that come with Qube, and deleting


@pytest.mark.parametrize("label", ["LM Studio", "Ollama"])
def test_the_built_in_ones_can_only_be_tested(open_dialog, label) -> None:
    dialog = open_dialog()
    _choose(dialog, label)
    assert dialog._builtin_note.text().startswith(f"{label} comes with Qube") and dialog._builtin_note.isVisible()
    assert all(edit.isReadOnly() for edit in dialog._edits.values()) and not any(c.isEnabled() for c in dialog._choices.values())
    assert not any(b.isVisible() for b in (dialog.save_btn, dialog.delete_btn, dialog.delete_key_btn)) and dialog.test_btn.isEnabled()
    assert dialog.use_btn.isEnabled() == (label == "Ollama")


def test_deleting_the_one_in_use(open_dialog, store, asked, keychain) -> None:
    own = store.add("http://127.0.0.1:9", label="Lab", auth=AuthSpec("bearer"))
    secrets.store(own.id, KEY)
    store.set_active(own.id)
    dialog = open_dialog()
    assert dialog.address_edit.text() == own.base_url, "it opens with the one in use"
    asked.answer = False
    dialog.delete_btn.click()
    assert asked.messages == ['Delete "Lab"? Its key is deleted, too. It\'s in use: Qube goes back to LM Studio.'] and store.find(own.id)
    asked.answer = True
    dialog.delete_btn.click()
    _wait(lambda: not dialog._busy)
    assert store.find(own.id) is None and store.active().id == LMSTUDIO_ID and keychain.kept == {} and dialog.status.text() == "Deleted."
    assert _rows(dialog) == ["LM Studio  ·  in use", "Ollama"] and keychain.threads == {"qube-keychain"}


def test_deleting_one_whose_key_can_t_be_reached(open_dialog, store, asked, keychain) -> None:
    own = store.add("http://127.0.0.1:9", label="Lab", auth=AuthSpec("bearer"))
    secrets.store(own.id, KEY)
    keychain.locked = True
    dialog = open_dialog()
    _choose(dialog, "Lab")
    dialog.delete_btn.click()
    _wait(lambda: not dialog._busy)
    assert asked.messages == ['Delete "Lab"? Its key is deleted, too.'] and "may still be in your system's keychain" in dialog.status.text()


# ---------------------------------------------------------------- what Qube found out


def test_learned_windows_are_shown_and_can_be_forgotten(open_dialog, store) -> None:
    own = store.add("http://127.0.0.1:9", label="Lab", server_type="vllm", model="a")
    store.learn(own, "a", context_tokens=8192, thinks="marked")
    store.learn(own, "b", context_tokens=4096)
    dialog = open_dialog()
    assert not dialog._learned.isVisible()
    _choose(dialog, "Lab")
    assert dialog._learned.isVisible() and dialog.learned_label.text().endswith("8,192 tokens for a, 4,096 tokens for b.")
    dialog.forget_btn.click()
    assert store.learned_windows(own) == {} and store.capabilities(own, "a") == {"thinks": "marked"} and not dialog._learned.isVisible()


# ---------------------------------------------------------------- unsaved changes


@pytest.mark.parametrize("way", ["Close", "Escape", "the window", "another one", "New"])
def test_every_way_out_asks_first(open_dialog, store, asked, way) -> None:
    store.add("http://127.0.0.1:9", label="Lab")
    dialog = open_dialog()
    _choose(dialog, "Lab")
    dialog.model_edit.setText("half")
    asked.answer = False
    leave = {"Close": dialog.close_btn.click, "Escape": lambda: QTest.keyClick(dialog, Qt.Key.Key_Escape), "the window": dialog.close,
             "another one": lambda: _choose(dialog, "Ollama"), "New": dialog.new_btn.click}[way]
    leave()
    QApplication.processEvents()
    assert set(asked.messages) == {'Discard your changes to "Lab"?'} and dialog.isVisible() and dialog.model_edit.text() == "half"
    assert dialog.connection_list.currentItem().text() == "Lab"
    asked.answer = True
    leave()
    assert dialog.model_edit.text() == "" or not dialog.isVisible()


def test_a_new_one_is_asked_about_too(open_dialog, asked) -> None:
    dialog = open_dialog()
    dialog.new_btn.click()
    dialog.close_btn.click()
    assert asked.messages == [] and not dialog.isVisible()
    dialog = open_dialog()
    dialog.new_btn.click()
    dialog.address_edit.setText("h")
    dialog.close_btn.click()
    assert asked.messages == ["Discard your new connection?"]


# ---------------------------------------------------------------- how it looks, and in Settings


def test_the_report_of_an_unsaved_connection(open_dialog, store, server) -> None:
    server.api_key = KEY
    dialog = open_dialog()
    dialog.new_btn.click()
    dialog.report_btn.click()
    assert _error(dialog)[0] == "address" and dialog.status.text() == ""
    dialog.address_edit.setText(server.base_url)
    _pick(dialog.auth_btn, "API key")
    dialog.key_edit.setText("a-wrong-key-1234")
    _test(dialog)
    dialog.report_btn.click()
    found = QApplication.clipboard().text()
    assert "sign_in: failed (AuthRejected 401)" in found and f"port {server.port}" in found and dialog.status.text() == mod.REPORT_COPIED
    assert "wrong-key" not in found and store.all() == [store.get(i) for i in BUILTINS]
    dialog.address_edit.setText(server.base_url + "/other")
    dialog.report_btn.click()
    assert "sign_in: failed" not in QApplication.clipboard().text(), "that test was of another address"


def test_the_report_has_the_last_test(open_dialog, store, server) -> None:
    connection = store.add(server.base_url, label="Mine", server_type="vllm", model="m")
    dialog = open_dialog()
    _choose(dialog, "Mine")
    _test(dialog)
    _choose(dialog, "LM Studio")
    dialog.report_btn.click()
    assert "None since Qube started" in QApplication.clipboard().text()
    _choose(dialog, "Mine")
    dialog.report_btn.click()
    assert "reply: ok" in QApplication.clipboard().text() and "Mine" not in QApplication.clipboard().text()
    dialog.address_edit.setText("https://models.example.com/v1")
    dialog.report_btn.click()
    assert "None since Qube started" in QApplication.clipboard().text() and store.find(connection.id).base_url == server.base_url


def test_a_new_key_has_not_been_tested(open_dialog, store, server) -> None:
    store.add(server.base_url, label="Mine", server_type="vllm", model="m", auth=AuthSpec("bearer", "", "MADE_UP_VARIABLE"))
    dialog = open_dialog()
    _choose(dialog, "Mine")
    _test(dialog)
    dialog.report_btn.click()
    assert "None since Qube started" not in QApplication.clipboard().text()
    dialog.key_edit.setText(KEY)
    dialog.report_btn.click()
    assert "None since Qube started" in QApplication.clipboard().text() and KEY not in QApplication.clipboard().text()


def test_a_test_before_saving_is_in_the_report_after_it(open_dialog, server) -> None:
    dialog = open_dialog()
    dialog.new_btn.click()
    dialog.address_edit.setText(server.base_url)
    _test(dialog)
    _save(dialog)
    dialog.report_btn.click()
    assert "reply: ok" in QApplication.clipboard().text()


def test_no_report_while_a_test_runs(open_dialog, store, server) -> None:
    store.add(server.base_url, label="Mine", server_type="vllm", model="m")
    dialog = open_dialog()
    _choose(dialog, "Mine")
    dialog.test_btn.click()
    assert not dialog.report_btn.isEnabled()
    _wait(lambda: dialog._stop is None)
    assert dialog.report_btn.isEnabled()


def test_the_button_for_the_models_shows_its_whole_label(main_window, open_dialog, store, server) -> None:
    """In the font of the app's own style, which the window brings."""
    store.add(server.base_url, label="Mine", server_type="vllm", model="m")
    dialog = open_dialog()
    _choose(dialog, "Mine")
    _test(dialog)
    QApplication.processEvents()
    button = dialog.model_btn
    room = button.width() - button.PADDING_LEFT - button.PADDING_RIGHT
    assert button.isVisible() and button.fontMetrics().elidedText(button.text(), Qt.TextElideMode.ElideRight, room) == "Choose…"


@pytest.mark.parametrize("dark", [True, False])
def test_both_themes(open_dialog, dark) -> None:
    dialog = open_dialog(dark=dark)
    pixel = dialog.grab().toImage().pixelColor(dialog.width() // 2, 40)
    assert (pixel.lightness() < 128) is dark


def test_names_for_screen_readers(open_dialog) -> None:
    dialog = open_dialog()
    fields = [*dialog._edits.values(), *dialog._choices.values()]
    assert all(f.accessibleName() for f in fields) and len({f.accessibleName() for f in fields}) == len(fields)


def test_it_opens_with_the_connection_in_use(open_dialog, store) -> None:
    own = store.add("https://models.example.test", label="Mine")
    store.set_active(own.id)
    dialog = open_dialog()
    assert dialog.name_edit.text() == "Mine" and dialog.connection_list.currentItem().text().startswith("Mine")
    assert dialog.save_btn.isVisible() and dialog.delete_btn.isVisible() and not dialog.delete_key_btn.isVisible()
    dialog.new_btn.click()
    assert dialog.save_btn.isVisible() and not dialog.delete_btn.isVisible()


def test_it_opens_with_the_first_one_when_the_one_in_use_is_gone(open_dialog, store) -> None:
    app_settings.set_inference_active_connection_id("gone")
    dialog = open_dialog()
    assert dialog._shown_id == LMSTUDIO_ID and dialog.use_btn.isEnabled()
    dialog.use_btn.click()
    assert store.active().id == LMSTUDIO_ID


def test_the_menu_lists_every_connection_once(store) -> None:
    for _ in range(3):
        store.add("https://models.example.test", label="Gateway")
    entries = provider_choices()
    assert [label for label, _id in entries] == ["LM Studio (Port 1234)", "Ollama (Port 11434)", "Gateway (models.example.test)",
                                                 "Gateway (models.example.test) 2", "Gateway (models.example.test) 3"]
    assert len({i for _label, i in entries}) == 5


def test_the_cogwheel_opens_it_and_the_worker_follows(store, monkeypatch) -> None:
    opened, happened = [], []

    class _Host(QWidget, AiModelsHandlersMixin):
        _is_dark_theme = False
        llm_worker = SimpleNamespace(reload_connection=lambda: happened.append("reload"), set_active_connection=happened.append)

        def _sync_provider_label(self) -> None:
            happened.append("label")

    host = _Host()
    monkeypatch.setattr(mod, "show_connections", lambda parent, is_dark: opened.append((parent, is_dark)))
    host._manage_connections()
    assert opened == [(host, False)] and happened == ["reload", "label"] and set(BUILTINS) == {LMSTUDIO_ID, OLLAMA_ID}


# ---------------------------------------------------------------- a certificate file (C15b)


def test_choosing_a_certificate_file(open_dialog, store, monkeypatch, tmp_path) -> None:
    file = MadeUpCa(tmp_path).file
    answers = iter([(file, ""), ("", "")])
    monkeypatch.setattr(mod.QFileDialog, "getOpenFileName", lambda *_a, **_kw: next(answers))
    dialog = open_dialog()
    dialog.new_btn.click()
    dialog.address_edit.setText("https://127.0.0.1:9/v1")
    dialog.more_btn.setChecked(True)
    dialog._file_btns[0].click()
    assert dialog.ca_edit.text() == file
    dialog._file_btns[0].click()  # cancelled
    _save(dialog)
    assert store.all()[-1].ca_file == file
    _choose(dialog, "LM Studio")
    assert not dialog._file_btns[0].isEnabled() and dialog.ca_edit.text() == ""
    _choose(dialog, "127.0.0.1")
    assert dialog._file_btns[0].isEnabled() and dialog._file_btns[0].isVisible() and dialog.ca_edit.text() == file  # "More options" is open for it


def test_a_report_when_the_certificate_file_has_gone(open_dialog, store, tmp_path) -> None:
    store.add("https://127.0.0.1:9/v1", label="Lab", ca_file=str(tmp_path / "gone.pem"))
    dialog = open_dialog()
    _choose(dialog, "Lab")
    dialog.test_btn.click()
    assert _error(dialog)[0] == "ca" and "isn't there any more" in _error(dialog)[1] and dialog._stop is None
    QApplication.clipboard().clear()
    dialog.report_btn.click()
    said = QApplication.clipboard().text()
    assert "Certificates: the system's, and a file" in said and "gone.pem" not in said


def test_a_client_certificate_without_its_key(open_dialog, store, monkeypatch, tmp_path) -> None:
    """Each trouble is said beside the field that it is about."""
    cert, key = MadeUpCa(tmp_path).client()
    titles = []
    monkeypatch.setattr(mod.QFileDialog, "getOpenFileName", lambda _self, title, *_a: titles.append(title) or (key if "key" in title else cert, ""))
    dialog = open_dialog()
    dialog.new_btn.click()
    dialog.address_edit.setText("https://127.0.0.1:9/v1")
    dialog.cert_key_edit.setText(key)
    dialog.save_btn.click()
    assert _error(dialog) == ("cert", "Choose the client certificate, too, or leave both empty.") and dialog.cert_edit.isVisible()  # it opened "More options"
    dialog.cert_key_edit.clear()
    dialog._file_btns[1].click()
    dialog.save_btn.click()
    assert _error(dialog) == ("cert_key", "There is no key in the client certificate file. Choose the key file, too.")
    dialog._file_btns[2].click()
    _save(dialog)
    own = store.all()[-1]
    assert (own.client_cert_file, own.client_key_file) == (cert, key) and titles == ["Choose a client certificate file", "Choose a key file"]
    _choose(dialog, "LM Studio")
    _choose(dialog, "127.0.0.1")
    assert dialog.cert_edit.isVisible()


def test_choosing_the_proxy(open_dialog, store) -> None:
    """C15g. The address is asked for only when it is needed."""
    dialog = open_dialog()
    dialog.new_btn.click()
    dialog.address_edit.setText("https://127.0.0.1:9/v1")
    dialog.more_btn.setChecked(True)
    assert dialog.proxy_btn.text() == "The system's proxy" and not dialog.proxy_edit.isVisible()
    _pick(dialog.proxy_btn, "Another proxy")
    assert dialog.proxy_edit.isVisible()
    dialog.more_btn.setChecked(False)
    dialog.save_btn.click()
    assert _error(dialog)[0] == "proxy_address" and "It looks like http://proxy.example.com:3128" in _error(dialog)[1] and dialog.proxy_edit.isVisible()
    dialog.proxy_edit.setText("none")  # an address here, never a choice
    _save(dialog)
    assert store.all()[-1].proxy == "http://none"
    _pick(dialog.proxy_btn, "No proxy")
    assert not dialog.proxy_edit.isVisible() and dialog.has_unsaved_changes()
    _save(dialog)
    assert store.all()[-1].proxy == "none" and dialog.proxy_edit.text() == ""
    _choose(dialog, "LM Studio")
    assert not dialog.proxy_btn.isVisible()
    _choose(dialog, "127.0.0.1")
    assert dialog.proxy_btn.isVisible() and dialog.proxy_btn.text() == "No proxy"  # "More options" is open for it
    _pick(dialog.proxy_btn, "The system's proxy")
    _save(dialog)
    assert store.all()[-1].proxy == ""


def test_an_azure_address_suggests_its_sign_in(open_dialog, store) -> None:
    """C16a. A suggestion, once: what the user chooses stays."""
    dialog = open_dialog()
    dialog.new_btn.click()
    dialog.address_edit.setText("https://models.example.com")
    assert dialog.auth_btn.value == "none"
    dialog.address_edit.setText("https://my-resource.openai.azure.com")
    assert (dialog.auth_btn.value, dialog.auth_btn.text(), dialog.header_edit.text()) == ("header", "API key in a custom header", "api-key")
    assert dialog.header_edit.isVisible() and dialog.key_edit.isVisible() and dialog.model_edit.placeholderText() == "The name of your deployment"
    _pick(dialog.auth_btn, "None")
    dialog.address_edit.setText("https://my-resource.openai.azure.com/openai/v1")
    assert dialog.auth_btn.value == "none"
    _save(dialog)
    own = store.all()[-1]
    assert (own.base_url, own.auth) == ("https://my-resource.openai.azure.com/openai/v1", AuthSpec())
    _choose(dialog, "LM Studio")
    assert dialog.model_edit.placeholderText() != "The name of your deployment"
    _choose(dialog, "my-resource")
    assert dialog.auth_btn.value == "none" and not dialog.has_unsaved_changes() and dialog.model_edit.placeholderText() == "The name of your deployment"
    dialog.address_edit.setText("https://my-resource.openai.azure.com/openai")
    assert dialog.auth_btn.value == "none"  # it was one of Azure's before


def test_an_azure_address_leaves_a_chosen_sign_in(open_dialog, store) -> None:
    dialog = open_dialog()
    dialog.new_btn.click()
    _pick(dialog.auth_btn, "API key")
    dialog.address_edit.setText("https://my-resource.openai.azure.com")
    assert dialog.auth_btn.value == "bearer" and dialog.header_edit.text() == ""


# ---------------------------------------------------------------- the model for background jobs (C18)


def test_choosing_the_model_for_background_jobs(open_dialog, store, server) -> None:
    server.pages["/v1/models"] = model_list("big", "small", owned_by="vllm")
    own = store.add(server.base_url, label="Mine", model="big")
    dialog = open_dialog()
    _choose(dialog, "Mine")
    assert not dialog.helper_edit.isVisible() and not dialog.helper_btn.isVisible()
    dialog.more_btn.click()
    assert dialog.helper_edit.placeholderText() == "The same as for chats"
    dialog.helper_btn.click()
    _wait(lambda: dialog._stop is None)
    assert _menu_closes(dialog.helper_btn) == ["big", "small"]
    _pick(dialog.helper_btn, "small")
    assert (dialog.model_edit.text(), dialog.helper_edit.text()) == ("big", "small")
    _save(dialog)
    assert (store.find(own.id).model, store.find(own.id).helper_model) == ("big", "small")
    _choose(dialog, "LM Studio")
    _choose(dialog, "Mine")
    assert dialog._more.isVisible() and dialog.helper_edit.text() == "small", "\"More options\" is open for it"
    dialog.helper_edit.clear()
    _save(dialog)
    assert store.find(own.id).helper_model == "" and "helper_model" not in app_settings.get_inference_connections()[own.id]


def test_a_server_that_may_unload_the_chat_s_model(open_dialog, store) -> None:
    found = store.add("http://127.0.0.1:9/v1", label="Found")
    store.learn_type(found, "ollama")
    dialog = open_dialog()
    dialog.new_btn.click()
    dialog.more_btn.click()
    said = {}
    for label in ("Auto-detect", "LM Studio", "Ollama", "llama.cpp server", "vLLM or SGLang", "OpenAI-compatible"):
        _pick(dialog.type_btn, label)
        said[label] = dialog.unloads_label.text().split(" may unload")[0] if dialog.unloads_label.isVisible() else ""
    assert {k: v for k, v in said.items() if v} == {"LM Studio": "LM Studio", "Ollama": "Ollama"}
    dialog._baseline = dialog._fields()
    _choose(dialog, "Found")
    dialog.more_btn.setChecked(True)
    assert dialog.unloads_label.isVisible() and dialog.unloads_label.text().startswith("Ollama may unload")
    dialog.address_edit.setText("http://127.0.0.1:10/v1")
    assert not dialog.unloads_label.isVisible(), "another server"


def test_a_test_finds_out_that_the_server_may_unload(open_dialog, server) -> None:
    server.pages["/v1/models"] = model_list("m")
    server.pages["/api/v0/models"] = {"data": [{"id": "m", "type": "llm", "state": "loaded", "loaded_context_length": 4096}]}
    dialog = open_dialog()
    dialog.new_btn.click()
    dialog.more_btn.click()
    dialog.address_edit.setText(server.base_url)
    assert not dialog.unloads_label.isVisible()
    _test(dialog)
    assert dialog.unloads_label.isVisible() and dialog.unloads_label.text().startswith("LM Studio may unload")


def test_the_menus_show_their_entries(store, asked) -> None:
    """In a window over Qube's, as in the app. While it is built it is 30 pixels high, and the menus must not keep that."""
    host = QWidget()
    host.resize(1200, 800)
    dialog = ConnectionDialog(host, is_dark=True)
    dialog.show()
    QApplication.processEvents()
    for name, choice in dialog._choices.items():
        choice.menu().aboutToShow.emit()
        entries = choice.menu().actions()[0].defaultWidget()
        assert entries.count() >= 3 and entries.height() >= entries.sizeHintForRow(0) * entries.count(), name
    dialog.close()
    host.deleteLater()
