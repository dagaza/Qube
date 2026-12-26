"""Nothing of the user's goes to another computer before they agreed (external inference plan, C13b; CD13)."""
from __future__ import annotations

import socket
import types
from unittest.mock import MagicMock

import pytest
from PyQt6.QtCore import QEventLoop, QTimer
from PyQt6.QtWidgets import QWidget

import main
import ui.components.inference_consent_dialog as consent_dialog
from core import app_settings
from core.inference import consent, locality
from core.inference.client import inference_client
from core.inference.connections import LMSTUDIO_ID, ConnectionStore, InferenceConnection
from core.inference.discovery import list_models
from core.inference.errors import RequestFailed
from core.inference.locality import Locality
from core.llm_execution_contract import PrimaryEngineTask
from core.settings_store import get_settings_store
from tests.external_engine_bench import ExternalBench
from tests.fixtures.fake_inference_server import FakeInferenceServer, completion, finish, stream, text

HOST = "models.example.test"
JOB = {"task": PrimaryEngineTask.memory_extraction, "system": "s", "user": "u"}
PRIVATE, INTERNET, HERE = "192.168.1.20", "8.8.8.8", "127.0.0.1"
T = (2, 2)


@pytest.fixture(scope="module")
def _bench(_qube_app, tmp_path_factory):
    with FakeInferenceServer() as server:
        yield ExternalBench(server, tmp_path_factory.mktemp("consent"))


@pytest.fixture
def leads_to(monkeypatch):
    """Where the made-up name leads, as far as Qube can tell. Its requests still end at the fake server."""
    place = {"address": PRIVATE}
    real = socket.getaddrinfo
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, *a, **k: real(HERE if host in (HOST, HOST.encode()) else host, *a, **k))
    monkeypatch.setattr(locality, "_addresses", lambda _host: [place["address"]] if place["address"] else [])
    monkeypatch.setattr(locality, "_known", {})
    return lambda address: place.update(address=address)


@pytest.fixture
def bench(_bench, leads_to):
    _bench.reset()
    _bench.server.reply = lambda handler, body: (stream(text("Fine."), finish()) if body.get("stream") else completion("Fine."))(handler, body)
    own = ConnectionStore().add(_bench.server.base_url.replace(HERE, HOST), label="My server", server_type="openai", model="m")
    _bench.worker.set_active_connection(own.id)
    yield _bench
    for name in (app_settings.KEY_INFERENCE_CONNECTIONS, app_settings.KEY_INFERENCE_ACTIVE_CONNECTION_ID, app_settings.KEY_INFERENCE_CONSENTS):
        get_settings_store().remove(name)
    _bench.connect("lmstudio", "", LMSTUDIO_ID)


def server_at(url: str, connection_id: str = "x") -> InferenceConnection:
    return InferenceConnection(connection_id, "My server", "openai", url, "m")


def allowed(connection: InferenceConnection) -> bool:
    try:
        consent.check(connection)
        return True
    except RequestFailed as e:
        assert e.failure.kind == "NotAgreed" and not e.again
        return False


# ---------------------------------------------------------------- what is held back


def test_no_chat_and_no_job_before_the_user_agreed(bench) -> None:
    turn = bench.ask()
    assert turn.saved_reply is None and turn.explained.startswith("Nothing was sent to My server.")
    assert bench.worker.generate(**JOB) == "" and bench.worker.generate_with_progress(**JOB).text == ""
    assert bench.server._requests == [], "not even a question about its models"
    consent.agree(bench.worker.connection, Locality.PRIVATE)
    assert bench.ask().saved_reply == "Fine." and bench.worker.generate(**JOB) == "Fine." and bench.worker.generate_with_progress(**JOB).text == "Fine."


def test_the_keychain_is_not_opened_either(bench, monkeypatch) -> None:
    monkeypatch.setattr(inference_client, "sign_in", lambda _connection: pytest.fail("asked for the key"))
    bench.ask()


def test_what_carries_nothing_of_the_users_works_before(bench) -> None:
    assert list_models(bench.worker.connection) and bench.server._requests


@pytest.mark.parametrize("send", [
    lambda at: inference_client.complete(at, {"messages": []}, timeouts=T),
    lambda at: list(inference_client.stream_chat(at, {"messages": []}, timeouts=T).events(lambda: False)),
    lambda at: inference_client.get_json(at, f"{at.base_url}/models", timeouts=T),
])
def test_a_request_without_a_mark_is_the_users(bench, send) -> None:
    with pytest.raises(RequestFailed) as e:
        send(bench.worker.connection)
    assert e.value.failure.kind == "NotAgreed" and bench.server._requests == []


def test_an_address_that_is_refused_anyway_says_why(bench, leads_to) -> None:
    """The window doesn't ask then: the chat must not say that it will."""
    leads_to(INTERNET)
    turn = bench.ask()
    assert "isn't encrypted (http://), and the server is on the internet" in turn.explained and bench.server._requests == []


def test_a_server_on_this_computer_never_asks(monkeypatch) -> None:
    monkeypatch.setattr(locality, "_addresses", lambda _host: pytest.fail("looked up"))
    for host in ("localhost", HERE, "[::1]"):
        at = server_at(f"http://{host}:1234/v1")
        assert allowed(at) and not consent.must_ask(at)


# ---------------------------------------------------------------- how long a yes holds


@pytest.fixture
def clean(_qube_app, leads_to):
    yield leads_to
    get_settings_store().remove(app_settings.KEY_INFERENCE_CONSENTS)


def test_it_belongs_to_the_connection_and_its_address(clean) -> None:
    at = server_at(f"https://{HOST}/v1")
    consent.agree(at, Locality.PRIVATE)
    assert allowed(at) and not consent.must_ask(at)
    for other in (server_at(f"https://{HOST}/v2"), server_at(f"https://{HOST}/v1", "y")):
        assert not allowed(other) and consent.must_ask(other)
    consent.agree(server_at(f"https://{HOST}/v1", "y"), Locality.PRIVATE)
    assert allowed(at) and allowed(server_at(f"https://{HOST}/v1", "y")), "each keeps its own"


def test_a_server_that_moves_to_the_internet_asks_again(clean) -> None:
    at = server_at(f"https://{HOST}/v1")
    consent.agree(at, Locality.PRIVATE)
    clean("")
    assert allowed(at), "offline: the connection itself will fail"
    clean(INTERNET)
    with pytest.raises(RequestFailed, match="") as e:
        consent.check(at)
    assert "on the internet now" in e.value.failure.message and consent.must_ask(at)
    consent.agree(at, Locality.INTERNET)
    clean(PRIVATE)
    assert allowed(at) and not consent.must_ask(at), "a yes to the internet holds everywhere"


def test_an_unknown_place_counts_as_the_internet(clean) -> None:
    at = server_at(f"https://{HOST}/v1")
    consent.agree(at, Locality.UNKNOWN)
    clean(INTERNET)
    assert allowed(at)


def test_a_name_that_leads_here(clean) -> None:
    clean(HERE)
    at = server_at(f"https://{HOST}/v1")
    assert allowed(at) and not consent.must_ask(at)
    clean(INTERNET)
    assert not allowed(at)


@pytest.mark.parametrize("saved", ["yes", {"x": "yes"}, {"x": {"address": 5}}, {"x": {"place": "internet"}}, []])
def test_a_damaged_setting_is_no_yes(clean, monkeypatch, saved) -> None:
    monkeypatch.setattr(app_settings._store(), "get", lambda *_a: saved)
    assert not allowed(server_at(f"https://{HOST}/v1"))


def test_removing_or_moving_a_connection(bench) -> None:
    store, own = ConnectionStore(), bench.worker.connection
    consent.agree(own, Locality.PRIVATE)
    assert consent.must_ask(store.update(own.id, base_url=f"https://{HOST}/other/v1"))
    store.remove(own.id)
    assert app_settings.get_inference_consents() == {}


# ---------------------------------------------------------------- the question


@pytest.fixture
def window(_qube_app):
    window = QWidget()
    yield window
    window.deleteLater()


def answer(monkeypatch, press: str | None) -> list[str]:
    """Press a button once Qube knows where the server is. Gives what the dialog said by then."""
    said: list[str] = []

    def run(dialog) -> int:
        loop, asked = QEventLoop(), QTimer()
        dialog.finished.connect(loop.quit)

        def look() -> None:
            if dialog.confirm_button.isEnabled():
                asked.stop()
                said.append(dialog.message_label.text())
                (dialog.accept if press == "agree" else dialog.reject)()

        asked.timeout.connect(look)
        asked.start(5)
        QTimer.singleShot(5000, loop.quit)
        if not dialog.result():
            loop.exec()
        asked.stop()  # the dialog may have closed by itself
        return dialog.result()

    monkeypatch.setattr(consent_dialog.InferenceConsentDialog, "exec", run)
    return said


@pytest.mark.parametrize(("address", "says"), [(PRIVATE, "is on your private network"), (INTERNET, "is on the internet."), ("", "can't find out where")])
def test_agreeing(clean, window, monkeypatch, address, says) -> None:
    clean(address)
    at = server_at(f"https://{HOST}/v1")
    said = answer(monkeypatch, "agree")
    assert consent_dialog.may_use_server(window, at) and allowed(at)
    assert HOST in said[0] and says in said[0] and "your messages and the chat so far" in said[0] and "encrypted" not in said[0]
    assert consent_dialog.may_use_server(window, at) and len(said) == 1, "asked once"


def test_cancel_is_asked_again(clean, window, monkeypatch) -> None:
    at = server_at(f"https://{HOST}/v1")
    said = answer(monkeypatch, "cancel")
    assert not consent_dialog.may_use_server(window, at) and not consent_dialog.may_use_server(window, at)
    assert len(said) == 2 and not allowed(at) and app_settings.get_inference_consents() == {}


def test_an_address_without_encryption_says_so(clean, window, monkeypatch) -> None:
    said = answer(monkeypatch, "agree")
    assert consent_dialog.may_use_server(window, server_at(f"http://{HOST}/v1")) and "isn't encrypted (http://)" in said[0]


@pytest.mark.parametrize(("url", "address"), [(f"https://{HOST}/v1", HERE), (f"http://{HOST}/v1", INTERNET)])
def test_nothing_to_ask(clean, window, monkeypatch, url, address) -> None:
    """It is on this computer after all, or it is refused anyway and the chat says why."""
    clean(address)
    said = answer(monkeypatch, "agree")
    assert consent_dialog.may_use_server(window, server_at(url)) and said == [] and app_settings.get_inference_consents() == {}


def test_nobody_agrees_before_the_place_is_known(clean, window) -> None:
    dialog = consent_dialog.InferenceConsentDialog(window, server_at(f"https://{HOST}/v1"))
    assert not dialog.confirm_button.isEnabled() and not dialog.confirm_button.isDefault()
    dialog.reject()


# ---------------------------------------------------------------- where it is asked


def _app(connection: InferenceConnection, mode: str = "external"):
    app = types.SimpleNamespace(window=types.SimpleNamespace(_is_dark_theme=True), llm_worker=types.SimpleNamespace(engine_mode=mode, connection=connection))
    app._may_use_server = lambda: main.Qube._may_use_server(app)
    return app


@pytest.mark.parametrize("answered", [True, False])
def test_before_a_typed_message(clean, monkeypatch, answered) -> None:
    monkeypatch.setattr("ui.bootstrap_feature_prompts.main_llm_model_available", lambda: True)
    monkeypatch.setattr(consent_dialog, "may_use_server", lambda _window, _connection: answered)
    assert main.Qube._before_chat_send(_app(server_at(f"https://{HOST}/v1"))) is answered


def test_the_built_in_engine_asks_nothing(clean, monkeypatch) -> None:
    monkeypatch.setattr(consent_dialog, "may_use_server", lambda *_a: pytest.fail("asked"))
    assert main.Qube._may_use_server(_app(server_at(f"https://{HOST}/v1"), "internal"))


def test_before_a_spoken_message() -> None:
    app = MagicMock(_voice_stt_epoch=1)
    app._before_chat_send.return_value = False
    main.Qube._handle_voice_prompt(app, "Hello there, how are you?", 1)
    app._before_chat_send.assert_called_once()
    app.llm_worker.generate_response.assert_not_called()
    app.window.update_status.assert_called_with("Idle", force=True)
