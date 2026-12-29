"""What the user sees of an organisation's policy (external inference plan, C21c; CD13, CD71, CD72, CD74)."""
from __future__ import annotations

import sys
import threading
import time
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication, QVBoxLayout, QWidget

import ui.views.settings.connection_dialog as dialog_module
from core import app_settings, policy
from core.inference import consent, locality, secrets, token_command
from core.inference.connections import OLLAMA_ID, ConnectionStore
from core.inference.errors import from_stream, other_model
from core.inference.locality import Locality
from core.inference.report import connection_report
from core.inference.sse import StreamError
from core.knowledge.discovery.privacy_policy import ai_model_line
from core.policy.sources import NOT_ADMINS
from core.settings_store import get_settings_store
from ui.components.instructions_editor import NoticeLabel
from ui.views.settings.settings_theme import resolve_settings_theme
from tests.external_engine_bench import ExternalBench
from tests.fixtures.fake_inference_server import FakeInferenceServer, finish, model_list, stream, text
from tests.fixtures.made_up_policy import use_policy
from ui.external_model_menu import ExternalModelMenu
from ui.views.settings.connection_dialog import ConnectionDialog
from ui.views.settings.external_model_row import ExternalModelRow, describe, model_tooltip
from ui.views.settings.handlers.ai_models import provider_choices
from ui.views.settings.handlers.prestige_menu import PrestigeMenuMixin
from ui.views.settings.policy_notice import policy_notice, policy_text

ID, KEY = "managed:gpu", "a-made-up-key-1234"
GPU: dict[str, Any] = {"id": "gpu", "label": "Example GPU", "base_url": "https://gpu.example.com/v1"}
WITH_KEY = {"auth": {"type": "bearer"}}
COMMAND = {"auth": {"type": "token_command", "command": [sys.executable, "-c", "print('made-up-token')"]}}
KEYS = (app_settings.KEY_INFERENCE_CONNECTIONS, app_settings.KEY_INFERENCE_USED_WITHOUT_CHOICE, app_settings.KEY_INFERENCE_ACTIVE_CONNECTION_ID, app_settings.KEY_INFERENCE_CONSENTS, app_settings.KEY_ENGINE_MODE)


@pytest.fixture
def store(_qube_app: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    def clear() -> None:
        for name in KEYS:
            get_settings_store().remove(name)
        secrets.forget(ID)

    clear()
    monkeypatch.setitem(sys.modules, "keyring", None)  # keys go to the file then
    monkeypatch.setattr(locality, "_addresses", lambda _host: ["8.8.8.8"])
    monkeypatch.setattr(locality, "_known", {})
    yield ConnectionStore()
    clear()


@pytest.fixture
def open_dialog(store: ConnectionStore) -> Any:
    made = []

    def make(connection_id: str = ID, *, dark: bool = True) -> ConnectionDialog:
        dialog = ConnectionDialog(None, is_dark=dark)
        made.append(dialog)
        dialog.show()
        dialog._show(store.find(connection_id))
        QApplication.processEvents()
        return dialog

    yield make
    for dialog in made:
        dialog._end_test()
        _wait(lambda dialog=dialog: not dialog._busy)
        dialog._baseline = dialog._fields()
        dialog.close()
        dialog.deleteLater()
    QApplication.processEvents()


def _wait(ready: Any, timeout: float = 10.0) -> None:
    end = time.monotonic() + timeout
    while not ready():
        assert time.monotonic() < end, "it never came"
        QApplication.processEvents()
        time.sleep(0.005)


# ---------------------------------------------------------------- the connection window


@pytest.mark.parametrize("dark", [True, False])
@pytest.mark.parametrize(("more", "may_change", "said"), [
    (WITH_KEY, {"key", "model"}, "You can enter your key and choose the model."),
    (WITH_KEY | {"model": "m"}, {"key"}, "You can only enter your key."),
    ({}, {"model"}, "You can only choose the model."),
    ({"model": "m"}, set(), "You can use and test it, but not change it."),
    ({"auth": {"type": "bearer", "env_var": "MADE_UP"}, "model": "m"}, set(), "The key comes from the environment variable MADE_UP of this computer."),
    (COMMAND, {"model"}, "You can only choose the model."),
])
def test_only_the_key_and_the_model_can_be_the_users(open_dialog: Any, monkeypatch: pytest.MonkeyPatch, dark: bool, more: dict, may_change: set, said: str) -> None:
    use_policy(monkeypatch, GPU | more)
    dialog = open_dialog(dark=dark)
    assert {name for name, edit in dialog._edits.items() if not edit.isReadOnly()} == may_change
    assert not any(choice.isEnabled() for choice in dialog._choices.values()) and not any(b.isEnabled() for b in dialog._file_btns)
    assert dialog._builtin_note.isVisible() and dialog._builtin_note.text().startswith("Example Ltd set up this connection. ") and said in dialog._builtin_note.text()
    assert dialog._rows["key"].isVisible() == ("key" in may_change)
    assert dialog.save_btn.isVisible() is bool(may_change) and dialog.delete_btn.isHidden() and dialog.delete_key_btn.isHidden()
    assert dialog.new_btn.isEnabled() and dialog.test_btn.isEnabled() and dialog.use_btn.isEnabled()
    dialog._models = ["m", "n"]
    dialog.more_btn.setChecked(True)
    dialog._sync()
    assert dialog.model_btn.isVisible() == ("model" in may_change) and not dialog.helper_btn.isVisible()


def test_everything_else_can_be_changed_as_before(open_dialog: Any, store: ConnectionStore, monkeypatch: pytest.MonkeyPatch) -> None:
    use_policy(monkeypatch, GPU)
    dialog = open_dialog(store.add("https://own.example.com", label="Own").id)
    assert not any(edit.isReadOnly() for edit in dialog._edits.values()) and all(c.isEnabled() for c in dialog._choices.values())
    assert dialog.delete_btn.isEnabled() and not dialog._builtin_note.isVisible()
    dialog._show(store.find(OLLAMA_ID))
    assert all(edit.isReadOnly() for edit in dialog._edits.values()) and dialog._builtin_note.text().startswith("Ollama comes with Qube")


def test_the_users_key_and_model_are_saved(open_dialog: Any, store: ConnectionStore, monkeypatch: pytest.MonkeyPatch) -> None:
    given = use_policy(monkeypatch, GPU | WITH_KEY | {"ca_file": "/gone/ca.pem"}).connections[0].connection
    dialog = open_dialog()
    dialog.key_edit.setText(KEY)
    dialog.model_edit.setText("mine")
    assert dialog.save_btn.isEnabled()
    dialog._on_save()
    _wait(lambda: not dialog._busy)
    assert dialog.status.text().startswith("Saved.") and store.find(ID) == replace(given, model="mine")
    assert secrets.where(ID) == secrets.FILE and dialog.key_edit.text() == "" and not dialog.has_unsaved_changes()
    assert app_settings.get_inference_connections()[ID].keys() == {"model", "server"}
    dialog.key_edit.setText("not a key\n")
    dialog.key_edit.setText("ключ")
    dialog._on_save()
    assert dialog._errors["key"].isVisible()


def test_a_yes_to_an_administrators_command_is_not_written(open_dialog: Any, store: ConnectionStore, monkeypatch: pytest.MonkeyPatch) -> None:
    use_policy(monkeypatch, GPU | COMMAND)
    dialog = open_dialog()
    dialog.model_edit.setText("mine")
    dialog._on_save()
    _wait(lambda: not dialog._busy)
    assert secrets.agreed_command(ID) == "" and store.find(ID).model == "mine"


def test_a_test_keeps_what_it_finds(open_dialog: Any, store: ConnectionStore, monkeypatch: pytest.MonkeyPatch) -> None:
    with FakeInferenceServer() as server:
        server.pages["/v1/models"] = model_list("m", owned_by="vllm")
        server.reply = stream(text("OK"), finish())
        use_policy(monkeypatch, GPU | WITH_KEY | {"base_url": server.base_url, "model": "m"})
        dialog = open_dialog()
        dialog.key_edit.setText(KEY)
        dialog._on_test()
        _wait(lambda: dialog._stop is None)
        assert dialog.status.text() == "The connection works. Save it to use it." and server.requests[-1].headers["Authorization"] == f"Bearer {KEY}"
        dialog._on_save()
        _wait(lambda: not dialog._busy)
        assert store.typed(store.find(ID)).server_type == "vllm"


def test_the_menu_names_them_first(store: ConnectionStore, monkeypatch: pytest.MonkeyPatch) -> None:
    before = provider_choices()
    use_policy(monkeypatch, GPU)
    assert provider_choices() == [("Example GPU (gpu.example.com)", ID), *before]


# ---------------------------------------------------------------- the model


class _Host(QWidget, PrestigeMenuMixin):
    llm_worker = None


@pytest.mark.parametrize("given", [True, False])
def test_a_model_that_the_organisation_chose(store: ConnectionStore, monkeypatch: pytest.MonkeyPatch, given: bool) -> None:
    use_policy(monkeypatch, GPU | ({"model": "org/theirs"} if given else {}))
    app_settings.set_engine_mode("external")
    store.set_active(ID)
    host = _Host()
    monkeypatch.setattr(ExternalModelRow, "_ask", lambda *_a: None)
    row = ExternalModelRow(host, is_dark=True)
    QVBoxLayout(host).addWidget(row)
    try:
        assert row.selector.isEnabled() is not given
        assert [label for label, _ in row._entries()] == (["org/theirs"] if given else ["Loaded model", "Type a name…"])
        assert (row.selector.toolTip() == "org/theirs. Example Ltd chose this model.") is given
    finally:
        host.deleteLater()


def test_the_toolbars_menu(store: ConnectionStore, main_window: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    use_policy(monkeypatch, GPU | {"model": "org/theirs"})
    app_settings.set_engine_mode("external")
    store.set_active(ID)
    asked: list[int] = []
    monkeypatch.setattr(ExternalModelMenu, "_ask", lambda _self, question, _connection: asked.append(question))  # on a thread of its own
    try:
        main_window.refresh_toolbar_native_model_dropdown()
        button = main_window.toolbar_native_model_selector
        button.menu().aboutToShow.emit()
        entries = button.menu().actions()[0].defaultWidget()
        items = [entries.item(i) for i in range(entries.count())]
        assert [i.text() for i in items] == ["org/theirs", "Example Ltd chose this model."] and items[1].flags() == Qt.ItemFlag.NoItemFlags
        assert "Example Ltd chose this model." in button.toolTip()
        assert not any(t.name == "external-models" for t in threading.enumerate()) and asked == [], "there is nothing to choose"
    finally:
        app_settings.set_engine_mode("internal")
        monkeypatch.undo()
        main_window.refresh_toolbar_native_model_dropdown("internal")


def test_a_failure_names_who_can_change_the_model(store: ConnectionStore, monkeypatch: pytest.MonkeyPatch) -> None:
    use_policy(monkeypatch, GPU | {"model": "theirs"})
    at, theirs = store.find(ID), "Example Ltd chose this model, so only they can change it."
    assert other_model(at, "n").endswith(theirs)
    failure = from_stream(StreamError("The model `theirs` does not exist."), at)
    assert failure.kind == "ModelMissing" and failure.message == f"Example GPU has no model named “theirs”. {theirs}"
    use_policy(monkeypatch, GPU)
    store.set_model(ID, "mine")
    assert other_model(store.find(ID), "n").endswith("You can choose another model in Settings → AI & Models.")


# ---------------------------------------------------------------- the notice and the switch


def _state(*problems: str, channel: str = "file") -> policy.State:
    return policy.State(channel=channel, problems=problems)


def test_each_state_has_its_text(store: ConnectionStore, monkeypatch: pytest.MonkeyPatch) -> None:
    assert policy_text(policy.State()) == ""
    used = use_policy(monkeypatch, GPU)
    assert policy_text(policy.state()) == "Example Ltd has set up parts of Qube on this computer. You can use them, but not change them."
    assert policy_text(policy.State(replace(used, organisation=""), "file")).startswith("Your organisation has set up")
    use_policy(monkeypatch, GPU, trusted=False)
    assert policy_text(policy.state()).endswith("the file that QUBE_POLICY_FILE names, for trying them out.")
    broken = policy_text(_state("a", "b", "c", "d", "e"))
    assert "none of them counts" in broken and broken.endswith("•  a\n•  b\n•  c\nAnd 2 more. Copy report, below, lists them.")
    assert policy_text(_state("a", "b", "c")).endswith("•  c")
    assert "somebody who isn't an administrator could have written them" in policy_text(_state(NOT_ADMINS))


def test_the_notice_on_the_page(store: ConnectionStore, monkeypatch: pytest.MonkeyPatch) -> None:
    host = SimpleNamespace()
    assert policy_notice(host, is_dark=True) is None and vars(host) == {}
    use_policy(monkeypatch, GPU, parts={"organisation": "<b>Example</b>"})
    note = policy_notice(host, is_dark=True)
    assert note.findChild(NoticeLabel).textFormat() == Qt.TextFormat.PlainText and note.text().startswith("<b>Example</b> has") and not note.warns
    monkeypatch.setattr(policy, "_kept", _state("a"))
    warning = policy_notice(host, is_dark=True)
    assert warning.warns and warning.styleSheet() != note.styleSheet() and host._policy_notices == [note, warning]
    label = note.findChild(NoticeLabel)
    before = label.styleSheet()
    note.apply_theme(resolve_settings_theme(is_dark=False))
    assert label.styleSheet() != before


def test_the_users_own_key_can_be_deleted(open_dialog: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    use_policy(monkeypatch, GPU | WITH_KEY | {"model": "m"})
    secrets.store(ID, KEY)
    dialog, answers = open_dialog(), [False, True]
    asked: list[str] = []
    monkeypatch.setattr(dialog_module, "PrestigeDialog", lambda _parent, _title, message, **_k: asked.append(message) or SimpleNamespace(exec=lambda: answers.pop(0)))
    assert dialog.delete_key_btn.isVisible() and dialog.key_edit.placeholderText()
    dialog.delete_key_btn.click()
    assert secrets.where(ID), "the user said no"
    dialog.delete_key_btn.click()
    _wait(lambda: not dialog._busy)
    assert not secrets.where(ID) and dialog.delete_key_btn.isHidden() and dialog.key_edit.placeholderText() == "" and dialog.status.text() == "Your key is deleted."
    assert "Example GPU" in asked[0] and dialog.address_edit.text()


@pytest.mark.parametrize("wanted", [True, False])
def test_the_certificates_switch(store: ConnectionStore, monkeypatch: pytest.MonkeyPatch, wanted: bool) -> None:
    from ui.views.settings.sections import advanced

    host = SimpleNamespace(_on_open_settings_json_clicked=lambda: None, _on_system_certificates_toggled=lambda _on: None, _on_restart_clicked=lambda: None)
    page = advanced.build_section(host, is_dark=True)
    assert host.system_certificates_toggle.isEnabled() and "Example Ltd" not in host.system_certificates_hint.text()
    app_settings.set_use_system_certificates(not wanted)
    use_policy(monkeypatch, parts={"network": {"use_system_certificates": wanted}})
    try:
        advanced.sync_system_certificates(host)
        assert app_settings.get_use_system_certificates() is wanted is host.system_certificates_toggle.isChecked()
        assert not host.system_certificates_toggle.isEnabled() and host.system_certificates_hint.text().startswith("Example Ltd has set this.\n\n")
    finally:
        get_settings_store().remove(app_settings.KEY_USE_SYSTEM_CERTIFICATES)
        page.deleteLater()


# ---------------------------------------------------------------- what leaves the computer, and the report


def test_the_place_has_the_organisations_name(store: ConnectionStore, monkeypatch: pytest.MonkeyPatch) -> None:
    app_settings.set_engine_mode("external")
    label = {"locality_label": "Example Ltd network"}
    use_policy(monkeypatch, GPU | label | {"consent": "preacknowledged"})
    store.set_active(ID)
    loaded = SimpleNamespace(model="m", window=None)
    assert describe(store.find(ID), loaded).startswith("Connected · Example Ltd network · ")
    assert ai_model_line().endswith("to Example GPU (gpu.example.com), Example Ltd network. Example Ltd has approved this server, so Qube doesn't ask you first.")
    assert replace(store.find(ID), base_url="https://other.example.com/v1").place_given == ""
    use_policy(monkeypatch, GPU | label, trusted=False)
    assert describe(store.find(ID), loaded).startswith("Connected · on the internet · ")
    assert ai_model_line().endswith(", on the internet. It asks you before the first message goes there.")


def test_the_report(store: ConnectionStore, monkeypatch: pytest.MonkeyPatch) -> None:
    own = store.add("https://own.example.com", context_tokens=9000)
    assert "olicy" not in connection_report(own)
    use_policy(monkeypatch, GPU | {"context_tokens": 8000, "stall_timeout_s": 50, "proxy": "http://proxy.example.com:3128"})
    text_ = connection_report(store.find(ID))
    for line in ("Policy: from the policy file of this computer, used", "Set up by: the policy", "8,000 tokens (set by the policy)",
                 "Longest waits set by the policy: silence 50 s", "Proxy: one that the policy chose"):
        assert line in text_
    assert "Example" not in text_
    text_ = connection_report(own)
    assert "9,000 tokens (set by the user)" in text_ and "Set up by" not in text_
    monkeypatch.setattr(policy, "_kept", replace(_state("inference: wrong", "x: wrong"), ignored=("new_key",)))
    text_ = connection_report(own)
    assert "Policy: from the policy file of this computer, not used. inference: wrong; x: wrong" in text_
    assert "Keys of the policy that this version doesn't know: new_key" in text_


# ---------------------------------------------------------------- the line in the chat


def test_what_the_line_says(store: ConnectionStore, monkeypatch: pytest.MonkeyPatch) -> None:
    yes = {"consent": "preacknowledged"}
    use_policy(monkeypatch, GPU | yes | COMMAND | {"locality_label": "Hall 5"})
    assert consent.what_was_not_asked(store.find(ID)) == (
        "Qube sends your messages, and what a reply needs, to Example GPU (gpu.example.com, Hall 5). Example Ltd has approved this server, so Qube "
        "didn't ask you first. To sign in, Qube runs a command that Example Ltd set up.")
    use_policy(monkeypatch, GPU | COMMAND)
    assert consent.what_was_not_asked(store.find(ID)) == "To sign in to Example GPU, Qube runs a command that Example Ltd set up, so Qube didn't ask you first."
    use_policy(monkeypatch, GPU | yes)
    assert consent.what_was_not_asked(store.find(ID)).endswith("(gpu.example.com). Example Ltd has approved this server, so Qube didn't ask you first.")
    for connection, trusted in ((GPU, True), (GPU | yes | COMMAND, False), (GPU | yes | {"base_url": "http://127.0.0.1:9/v1"}, True)):
        use_policy(monkeypatch, connection, trusted=trusted)
        assert consent.what_was_not_asked(store.find(ID)) == ""
    assert consent.what_was_not_asked(store.add("https://own.example.com")) == ""


def test_it_comes_once_for_each_server_and_address(store: ConnectionStore, monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    with FakeInferenceServer() as server, FakeInferenceServer() as moved:
        bench = ExternalBench(server, tmp_path)
        monkeypatch.setattr(consent, "given_by_organisation", lambda c: c.managed)
        monkeypatch.setattr(type(store.find(OLLAMA_ID)), "on_this_computer", property(lambda _self: False))
        monkeypatch.setattr(consent, "known", lambda _host: Locality.INTERNET)
        use_policy(monkeypatch, GPU | {"base_url": server.base_url, "server_type": "openai", "model": "m"})
        for fake in (server, moved):
            fake.reply = stream(text("Fine."), finish())
        bench.worker.set_active_connection(ID)
        first = bench.ask()
        assert [n["kind"] for n in first.notices] == ["managed_server"] and first.notices[0]["message_id"] and first.saved_reply == "Fine."
        bench.start_worker()  # as after a restart
        assert bench.ask().notices == []
        use_policy(monkeypatch, GPU | {"base_url": moved.base_url, "server_type": "openai", "model": "m"})
        bench.worker.reload_connection()
        assert [n["kind"] for n in bench.ask().notices] == ["managed_server"] and len(moved.requests) == 1


def test_the_chat_shows_it(monkeypatch: pytest.MonkeyPatch) -> None:
    from main import Qube

    seen: list[tuple] = []
    app = SimpleNamespace(window=SimpleNamespace(conversations_view=SimpleNamespace(show_message_note=lambda *a: seen.append(a))))
    Qube._on_llm_turn_notice(app, "s", {"kind": "managed_server", "message_id": "7", "message": "Told."})
    assert seen == [("s", "7", "Told.")]


def test_the_administrators_command_is_the_policys(store: ConnectionStore, monkeypatch: pytest.MonkeyPatch) -> None:
    use_policy(monkeypatch, GPU | WITH_KEY)
    assert not token_command.given_by_administrator(store.find(ID))


def test_the_window_has_its_module() -> None:
    assert dialog_module.MANAGED_REST.keys() == {(k, m) for k in (True, False) for m in (True, False)}
