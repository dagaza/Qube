"""Test connection: each step says what is wrong by itself (external inference plan, §5.14, C12a)."""
from __future__ import annotations

import datetime
import re
import ssl
import threading
from dataclasses import replace

import pytest

from core import app_settings
from core.inference import connection_check, locality
from core.inference.connection_check import A_SUM, MESSAGES, STEPS, run_connection_test
from core.inference.connections import AuthSpec, ConnectionStore, InferenceConnection
from core.settings_store import get_settings_store
from tests.fixtures.fake_inference_server import (
    FakeInferenceServer, error, error_event, finish, model_list, reasoning, stream, text,
)

FINE = stream(text("OK"), finish())
THOUGHT = stream(reasoning("Let me see."), finish("length"))


@pytest.fixture
def server(_qube_app, monkeypatch):
    monkeypatch.setattr("core.inference.client._WAITS_S", (0.0, 0.0))
    with FakeInferenceServer() as fake:
        fake.pages["/v1/models"] = model_list("m", owned_by="vllm")
        fake.reply = FINE
        yield fake
    get_settings_store().remove(app_settings.KEY_INFERENCE_CONNECTIONS)


@pytest.fixture(autouse=True)
def _reasons(monkeypatch):
    """Whatever a test here brings out: a step that isn't all right has a word for the report, one that is has none."""
    real = connection_check._Run.say

    def say(run, name, state, text="", reason="") -> None:
        assert bool(reason) == (state in ("failed", "note")), (name, state, text, reason)
        assert re.fullmatch(r"(\w+( \d+)?)?", reason)
        real(run, name, state, text, reason)

    monkeypatch.setattr(connection_check._Run, "say", say)


def at(server, server_type: str = "vllm", model: str = "m", **more) -> InferenceConnection:
    """A connection that isn't saved."""
    return InferenceConnection("draft", "My server", server_type, server.base_url, model, **more)


def states(check) -> dict[str, str]:
    return {name: step.state for name, step in check.steps.items()}


def fails(connection, step: str) -> str:
    """The test ends at ``step``; what it says there."""
    check = run_connection_test(connection)
    assert [n for n, s in states(check).items() if s == "failed"] == [step] and not check.works
    assert set(check.steps) == set(STEPS) and all(check.steps[n].state == "skipped" for n in STEPS[STEPS.index(step) + 1:])
    return check.steps[step].text


# ---------------------------------------------------------------- all is well


def test_a_server_that_works(server) -> None:
    server.pages["/v1/models"] = {"data": [{"id": "m", "owned_by": "vllm", "max_model_len": 8192}, {"id": "bge-m3"}]}
    heard = []
    check = run_connection_test(at(server, "auto", ""), heard.append)
    assert check.works and states(check) == dict.fromkeys(STEPS, "ok")
    assert (check.connection.server_type, check.connection.model, check.window) == ("vllm", "m", 8192) and check.first_word_s is not None
    assert {n: s.text for n, s in check.steps.items() if n in ("place", "sign_in", "server", "model", "window")} == {
        "place": "On this computer.", "sign_in": "No key is used.", "server": "vLLM or SGLang, with 1 chat model.", "model": "m.", "window": "8,192 tokens."}
    ended = [s.name for s in heard if s.state != "running"]
    assert ended == list(STEPS) and [s.name for s in heard if s.state == "running"] == ["address", "reach", "model", "reply", "window", "thinking"]


def test_only_fixed_words_are_sent(server, monkeypatch) -> None:
    """Nothing of the user's, so it needs no consent (CD13)."""
    monkeypatch.setattr("core.inference.consent.check", lambda _connection: pytest.fail("asked for consent"))
    server.reply = THOUGHT
    run_connection_test(at(server))
    assert len(server.requests) == 3 and all(r.body["messages"] == MESSAGES for r in server.requests)
    assert [m["content"] for m in MESSAGES] == ["This is a connection test.", "Reply with the word OK."]
    server.reset()
    server.reply = FINE
    run_connection_test(at(server))
    assert [r.body["messages"] for r in server.requests] == [MESSAGES, A_SUM]
    assert [m["content"] for m in A_SUM] == ["This is a connection test.", "What is 17 times 24, minus 9?"]


def test_it_sends_what_qube_sends(server) -> None:
    run_connection_test(at(server, sampling_mode="qube_settings"))
    assert {"temperature", "top_p", "top_k", "min_p", "presence_penalty"} <= set(server.requests[0].body)
    server.reset()
    run_connection_test(at(server, sampling_mode="model_defaults"))
    assert "temperature" in server.requests[0].body and "top_p" not in server.requests[0].body, "the jobs' temperature"


# ---------------------------------------------------------------- each step by itself


@pytest.fixture
def leads_to(monkeypatch):
    place = []
    monkeypatch.setattr(locality, "_addresses", lambda _host: place)
    monkeypatch.setattr(locality, "_known", {})
    return place


def test_address_refused(server, leads_to) -> None:
    leads_to.append("8.8.8.8")
    assert "on the internet. Use an address that starts with https://" in fails(replace(at(server), base_url="http://models.example.test/v1"), "address")


def test_address_that_is_not_encrypted(server, monkeypatch) -> None:
    monkeypatch.setattr(connection_check, "check_url", lambda _url: locality.Problem("not_encrypted", "It isn't encrypted.", refused=False))
    check = run_connection_test(at(server))
    assert check.works and check.steps["address"] == connection_check.Step("address", "note", "It isn't encrypted.", "not_encrypted")


def test_place_not_found(server, leads_to) -> None:
    assert "Can't find “models.example.test”" in fails(replace(at(server), base_url="http://models.example.test/v1"), "place")


def test_place_unknown_with_encryption_is_tried(server, leads_to) -> None:
    check = run_connection_test(replace(at(server), base_url="https://models.example.invalid/v1"))
    assert states(check)["place"] == "note" and states(check)["reach"] == "failed"


def test_reach(server) -> None:
    assert fails(replace(at(server), base_url="http://127.0.0.1:9/v1"), "reach").startswith("Can't reach My server")


def test_reach_without_an_answer(server, monkeypatch) -> None:
    monkeypatch.setattr(connection_check, "_PAGES", (1.0, 0.2))
    server.pages["/v1/models"] = lambda handler, _body: handler.pause(5)
    assert fails(at(server), "reach").endswith("whether a firewall is in the way.")


@pytest.fixture
def encrypted(server, tmp_path):
    """The server with a certificate that it signed itself."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    key, name = ec.generate_private_key(ec.SECP256R1()), x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "127.0.0.1")])
    now = datetime.datetime.now(datetime.timezone.utc)
    certificate = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key()).serial_number(1)
                   .not_valid_before(now - datetime.timedelta(1)).not_valid_after(now + datetime.timedelta(1)).sign(key, hashes.SHA256()))
    pem = tmp_path / "server.pem"
    pem.write_bytes(certificate.public_bytes(serialization.Encoding.PEM) + key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(pem)
    return context


def test_a_certificate_nobody_vouches_for(server, encrypted) -> None:
    with FakeInferenceServer() as other:
        other._server.socket = encrypted.wrap_socket(other._server.socket, server_side=True)
        assert "doesn't trust the certificate of My server" in fails(replace(at(other), base_url=other.base_url.replace("http:", "https:")), "reach")


def test_https_for_a_server_without_it(server) -> None:
    said = fails(replace(at(server), base_url=server.base_url.replace("http:", "https:")), "reach")
    assert "doesn't answer over https://" in said and "certificate" not in said


def test_sign_in(server) -> None:
    server.pages["/v1/models"] = error(401)
    assert fails(at(server), "sign_in") == "My server rejected the credentials (401). It needs a key."


def test_sign_in_with_a_wrong_key(server, monkeypatch) -> None:
    monkeypatch.setenv("QUBE_TEST_KEY", "a-made-up-key")
    server.pages["/v1/models"] = error(403)
    assert fails(at(server, auth=AuthSpec("bearer", "", "QUBE_TEST_KEY")), "sign_in").endswith("Check the key.")
    server.pages["/v1/models"] = model_list("m")
    assert run_connection_test(at(server, auth=AuthSpec("bearer", "", "QUBE_TEST_KEY"))).steps["sign_in"].text == "The server answers with this key."


def test_sign_in_without_a_key(server) -> None:
    connection = at(server, auth=AuthSpec("bearer", "", "QUBE_TEST_KEY_THAT_ISNT_SET"))
    assert "needs a key, but QUBE_TEST_KEY_THAT_ISNT_SET isn't set" in fails(connection, "sign_in")
    assert run_connection_test(connection).steps["reach"].state == "skipped"


def test_a_server_that_is_still_loading(server) -> None:
    server.pages["/v1/models"] = error(503, "Loading model")
    assert fails(at(server, "llamacpp"), "server") == (
        "My server returned an error (503): Loading model. It may still be loading its model. Try again in a moment.")


def test_something_else_at_the_address(server) -> None:
    server.pages["/v1/models"] = lambda handler, _body: handler.send_json(200, "<html>Hello</html>")
    assert fails(at(server), "server").startswith("Something else answers at this address")


@pytest.mark.parametrize(("server_type", "names", "says"), [
    ("vllm", ["a", "b", "bge-m3"], "The server has 2 chat models. Choose one."), ("openai", [], "Type the model's name."),
    ("ollama", [], "Download one in Ollama."),
])
def test_model_not_chosen(server, server_type, names, says) -> None:
    server.pages["/v1/models"] = model_list(*names)
    assert says in fails(at(server, server_type, ""), "model") and server.requests == []


def test_the_loaded_model(server) -> None:
    server.pages["/v1/models"] = model_list("a", "b")
    server.pages["/api/v0/models"] = {"data": [{"id": "a", "type": "llm", "state": "loaded", "loaded_context_length": 4096}]}
    check = run_connection_test(at(server, "lmstudio", ""))
    assert check.works and check.model == "a" and check.steps["model"].text == "The one the server has loaded: a." and check.connection.model == ""


@pytest.mark.parametrize(("server_type", "says"), [("vllm", "tries it all the same"), ("llamacpp", "may answer with the model it has loaded")])
def test_a_model_that_is_not_listed(server, server_type, says) -> None:
    step = run_connection_test(at(server, server_type, "other")).steps["model"]
    assert step.state == "note" and says in step.text


def test_ollamas_name_without_its_tag(server) -> None:
    server.pages["/v1/models"] = model_list("qwen3:latest")
    assert run_connection_test(at(server, "ollama", "qwen3")).steps["model"].state == "ok"


@pytest.mark.parametrize(("reply", "says"), [
    (error(500, "Out of memory"), "returned an error (500): Out of memory"), (stream(finish()), "returned an empty reply"),
    (error(404, "The model `m` does not exist."), "no model named “m”"), (error(400, "/chat/completions: Invalid model name passed in model=m. Call `/v1/models`"), "no model named “m”"),
    (error(429), "is busy"), (stream(error_event("Out of memory")), "stopped the reply: Out of memory"),
])
def test_reply(server, reply, says) -> None:
    server.reply = reply
    assert says in fails(at(server), "reply")


def test_an_address_without_v1(server) -> None:
    server.pages.pop("/v1/models")
    server.reply = error(404, "Not Found")
    check = run_connection_test(at(server))
    assert check.steps["server"].state == "note" and "most end in /v1" in check.steps["reply"].text


@pytest.mark.parametrize(("told", "own", "window", "state", "says"), [
    (None, None, None, "note", "doesn't say"), (None, 4096, 4096, "ok", "4,096 tokens, as set here."), (8192, 4096, 4096, "ok", "as set here"),
    (4096, 8192, 4096, "note", "less than the 8,192 set here"), (8192, 8192, 8192, "ok", "8,192 tokens."),
])
def test_window(server, told, own, window, state, says) -> None:
    server.pages["/v1/models"] = {"data": [{"id": "m", "owned_by": "vllm", **({"max_model_len": told} if told else {})}]}
    check = run_connection_test(at(server, context_tokens=own))
    assert check.window == window and check.steps["window"].state == state and says in check.steps["window"].text


def test_another_kind_of_server_than_chosen(server) -> None:
    server.pages["/v1/models"] = model_list("m")
    check = run_connection_test(at(server, "ollama"))
    assert check.works and "Choose Auto-detect" in check.steps["window"].text


# ---------------------------------------------------------------- what it teaches


def switched_off_by(field: str | None, thought=THOUGHT):
    return lambda handler, body: (FINE if field and field in body else thought)(handler, body)


@pytest.mark.parametrize(("field", "learned", "state"), [("reasoning_effort", "effort", "ok"), ("chat_template_kwargs", "template", "ok"), (None, None, "note")])
def test_thinking(server, field, learned, state) -> None:
    server.reply = switched_off_by(field)
    check = run_connection_test(at(server))
    assert check.works and check.steps["thinking"].state == state and check.facts == {"thinks": "marked", "thinking_off": learned}


def test_a_switch_the_server_refuses(server) -> None:
    server.reply = lambda handler, body: (error(400, "bad") if "reasoning_effort" in body else switched_off_by("chat_template_kwargs"))(handler, body)
    assert run_connection_test(at(server)).facts["thinking_off"] == "template"


def shy(name: str):
    """As Gemma 4 E2B: asked to think, it still answers the simplest question at once (CV88)."""
    return lambda handler, body: (THOUGHT if body.get("chat_template_kwargs", {}).get(name) is True
                                  and "OK" not in body["messages"][-1]["content"] else FINE)(handler, body)


@pytest.mark.parametrize("name", ["enable_thinking", "thinking"])
def test_a_model_that_thinks_only_when_asked(server, name) -> None:
    """One more request finds that out, whichever name its template knows (CV87)."""
    server.reply = shy(name)
    check = run_connection_test(at(server))
    assert check.works and check.facts == {"thinks_when_asked": True} and "only when asked" in check.steps["thinking"].text
    assert [r.body.get("chat_template_kwargs") for r in server.requests] == [None, {"enable_thinking": True, "thinking": True}]


@pytest.mark.parametrize("reply", [FINE, error(400, "Unknown field"), error(500, "Out of order")])
def test_a_model_that_never_thinks(server, reply) -> None:
    """The answer without the field stands, whatever the server says to the other one."""
    server.reply = lambda handler, body: (reply if "chat_template_kwargs" in body else FINE)(handler, body)
    check = run_connection_test(at(server))
    assert check.works and check.facts == {} and check.steps["thinking"].text == "The model answers without thinking first."
    assert len(server.requests) == 2


@pytest.mark.parametrize("kind", ["ollama", "lmstudio"])
def test_programs_whose_models_are_not_asked(server, kind) -> None:
    server.reply = shy("enable_thinking")
    assert "thinks_when_asked" not in run_connection_test(at(server, server_type=kind)).facts and len(server.requests) == 1


def test_a_later_test_forgets_it(server) -> None:
    store = ConnectionStore()
    saved = store.add(server.base_url, label="Mine", server_type="openai", model="m")
    for reply, kept in ((shy("thinking"), True), (FINE, None)):
        server.reply = reply
        run_connection_test(saved).keep(store)
        assert store.capabilities(saved, "m").get("thinks_when_asked") is kept


def test_a_test_forgets_the_circles(server) -> None:
    """The way back for the user, and for a server with a new version or model behind the same name (CD83)."""
    store = ConnectionStore()
    saved = store.add(server.base_url, label="Mine", server_type="vllm", model="m")
    store.learn(saved, "m", circles=True)
    server.reply = FINE
    run_connection_test(saved).keep(store)
    assert "circles" not in store.capabilities(saved, "m")


def test_thinking_that_only_shows_in_the_numbers(server) -> None:
    server.reply = switched_off_by("reasoning_effort", stream(finish("length"), {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 64, "completion_tokens_details": {"reasoning_tokens": 64}}}))
    check = run_connection_test(at(server))
    assert check.works and check.facts["thinking_off"] == "effort"


def test_thinking_that_only_its_end_marks(server) -> None:
    server.reply = stream(text("Let me see.\n</think>\nOK"), finish())
    assert run_connection_test(at(server)).facts["thinks"] == "unmarked"


def test_everything_that_is_refused(server) -> None:
    """More than a chat would put up with (CD11), and before the first chat."""
    refused = ["temperature", "top_p", "top_k", "min_p", "presence_penalty"]

    def reply(handler, body) -> None:
        if body["messages"][0]["role"] == "system":
            error(400, "System role not supported")(handler, body)
        else:
            next((error(400, "Unknown field", param=n) for n in refused if n in body), FINE)(handler, body)

    server.reply = reply
    check = run_connection_test(at(server, sampling_mode="qube_settings"))
    assert check.works and check.facts == {"no_system": True, "refused": dict.fromkeys(refused, True)}
    assert "leaves out what this model refuses" in check.steps["reply"].text


def test_what_is_kept(server) -> None:
    store = ConnectionStore()
    saved = store.add(server.base_url, label="My server")
    check = run_connection_test(saved)
    assert store.capabilities(saved, "m") == {} and store.find(saved.id) == saved, "nothing by itself"
    store.learn(saved, "m", refused={"top_k": True}, no_system=True, context_tokens=4096, token_ratio=1.2)
    check.keep(store)
    assert store.capabilities(saved, "m") == {"context_tokens": 4096, "token_ratio": 1.2}, "learned anew"
    assert store.typed(saved).server_type == "vllm" and store.find(saved.id).model == "m"


def test_a_failed_test_forgets_nothing(server) -> None:
    store = ConnectionStore()
    saved = store.add(server.base_url, label="My server", server_type="vllm", model="m")
    store.learn(saved, "m", refused={"top_k": True})
    server.reply = error(500)
    run_connection_test(saved).keep(store)
    assert store.capabilities(saved, "m") == {"refused": {"top_k": True}}


def test_nothing_is_kept_for_another_address(server) -> None:
    store = ConnectionStore()
    saved = store.add(server.base_url, label="My server")
    check = run_connection_test(saved)
    now = store.update(saved.id, base_url="http://127.0.0.1:9/v1")
    check.keep(store)
    assert store.find(saved.id) == now
    store.remove(saved.id)
    check.keep(store)
    assert store.find(saved.id) is None


# ---------------------------------------------------------------- the user ends it


@pytest.mark.parametrize("step", ["reach", "model", "reply", "window", "thinking"])
def test_cancel(server, step) -> None:
    """While the server doesn't answer: the test ends within a moment, whatever it waits for."""
    waiting, ended = threading.Event(), threading.Event()
    slow = lambda handler, body: (waiting.set(), ended.wait(10))  # noqa: E731
    connection = at(server, "lmstudio", "") if step == "model" else at(server)
    if step == "reach":
        server.pages["/v1/models"] = slow
    elif step == "model":
        server.pages["/api/v0/models"] = slow
    elif step == "window":
        server.reply = lambda handler, body: (server.pages.update({"/v1/models": slow}), FINE(handler, body))
    else:
        server.reply = slow if step == "reply" else lambda handler, body: (slow if "reasoning_effort" in body else THOUGHT)(handler, body)
    found = []
    thread = threading.Thread(target=lambda: found.append(run_connection_test(connection, cancelled=waiting.is_set)))
    thread.start()
    thread.join(5)
    ended.set()
    assert found and found[0].cancelled and not found[0].works and step not in found[0].steps


def test_cancelled_before_it_began(server) -> None:
    check = run_connection_test(at(server), cancelled=lambda: True)
    assert check.cancelled and check.steps == {} and server._requests == []
