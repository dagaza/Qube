"""The connection report helps whoever gets it, and tells nothing it shouldn't (external inference plan, §5.14, C12d)."""
from __future__ import annotations

import re
import socket
import sys
import types
from dataclasses import replace

import pytest

from core.__version__ import __version__
from core.inference import connection_check, locality, secrets, telemetry
from core.inference.connection_check import ConnectionCheck, Step, last_check, run_connection_test
from core.inference.connections import AuthSpec, ConnectionStore, InferenceConnection
from core.inference.errors import Failure
from core.inference.report import connection_report
from tests.external_engine_bench import ExternalBench
from tests.fixtures.fake_inference_server import (
    FakeInferenceServer, error, error_event, finish, model_list, reasoning, stream, text,
)

KEY, HEADER, VARIABLE, LABEL = "made-up-key-98765", "X-Made-Up-Header", "MADE_UP_VARIABLE", "Label of mine"
QUESTION, ANSWER = "zanzibar question", "zanzibar answer"
SECRET = (KEY, HEADER, VARIABLE, LABEL, "zanzibar", "account-4711")
QUOTES = f"No: {KEY} {HEADER} {QUESTION} {ANSWER}"  # a server can send anything back


@pytest.fixture(scope="module")
def _bench(_qube_app, tmp_path_factory):
    with FakeInferenceServer() as server:
        yield ExternalBench(server, tmp_path_factory.mktemp("report"))


@pytest.fixture
def bench(_bench, monkeypatch):
    _bench.reset()
    monkeypatch.setattr("core.inference.client._WAITS_S", (0.0, 0.0))
    monkeypatch.setattr(telemetry, "_turns", {})
    monkeypatch.setattr(connection_check, "_last", {})
    monkeypatch.setattr(secrets, "_seen", set())
    monkeypatch.setenv(VARIABLE, KEY)
    store, made = ConnectionStore(), []

    def add(**values) -> InferenceConnection:
        fields = {"label": LABEL, "server_type": "openai", "model": "m", "auth": AuthSpec("header", HEADER, VARIABLE)} | values
        made.append(store.add(fields.pop("base_url", _bench.server.base_url), **fields))
        _bench.worker.set_active_connection(made[-1].id)
        return made[-1]

    _bench.add = add
    yield _bench
    for connection in made:
        store.remove(connection.id, with_key=False)
    _bench.connect("lmstudio", "")


def lines_of(text: str, title: str) -> list[str]:
    """The lines under a title."""
    return [line.strip() for line in re.search(rf"^{title}\n((?:  .*\n)+)", text, re.MULTILINE).group(1).splitlines()]


def says_nothing_it_should_not(text: str) -> None:
    assert not [s for s in SECRET if s.lower() in text.lower()], text


# ---------------------------------------------------------------- what is in it


def test_a_model_that_thinks_only_when_asked(bench) -> None:
    at = bench.add(server_type="vllm")
    ConnectionStore().learn(at, "m", thinks="marked", thinks_when_asked=True)
    model = lines_of(connection_report(at), "Model")
    assert "Thinks before it answers: only when asked" in model and sum("Thinks" in line for line in model) == 1


def test_a_model_that_was_seen_to_think_in_circles(bench) -> None:
    at = bench.add(server_type="vllm")
    ConnectionStore().learn(at, "m", circles=True)
    assert "Was seen to think in circles: yes" in lines_of(connection_report(at), "Model")


def test_everything_there_is_to_say(bench) -> None:
    server = bench.server
    server.pages |= {"/v1/models": {"data": [{"id": "m", "owned_by": "vllm", "max_model_len": 8192}, {"id": "bge-m3"}]}, "/version": {"version": "0.36.0"}}
    server.reply = stream(text(ANSWER), finish())
    at = bench.add(server_type="auto", context_tokens=4096, stall_timeout_s=90)
    check = run_connection_test(at)
    check.keep(ConnectionStore())
    bench.ask(QUESTION)
    server.reply = error(429, QUOTES)
    bench.ask(QUESTION)
    ConnectionStore().learn(at, "m", context_tokens=6000, refused={"top_k": True, "temperature": [0.7]}, no_system=True, thinks="marked", thinking_off="effort")
    found = connection_report(at, check=last_check(at))
    now = r"\d{4}-\d\d-\d\d \d\d:\d\d"
    assert re.match(rf"Qube connection report, {now}\nQube {re.escape(__version__)} on \w+\n\nServer\n", found)
    assert lines_of(found, "Server") == ["Type: vLLM or SGLang (detected)", "Version: 0.36.0", f"Address: http, 127.0.0.1, port {server.port}, path /v1",
                                         "Place: this computer", "Sign-in: API key in a custom header, environment variable (set)"]
    assert lines_of(found, "Model") == [
        "Model: m", "Context window: 8,192 tokens (from the server), 4,096 tokens (set by the user), 6,000 tokens (learned when a chat got too long)",
        "Sampling: the settings in Qube (auto)", "Longest waits set by the user: silence 90 s", "Thinks before it answers: yes, marked; switched off with effort",
        "Refuses: temperature (0.7), top_k", "Refuses: a system message"]
    test = lines_of(found, "Last test")
    assert re.fullmatch(rf"{now}: passed", test[0]) and test[1:10] == [
        "address: ok", "place: ok", "reach: ok", "sign_in: ok", "server: ok", "model: ok", "reply: ok", "window: ok", "thinking: ok"]
    assert re.fullmatch(r"First word after: \d+\.\d s", test[10]) and test[11:] == ["Models listed: 2, of which 1 for chats"]
    chats = lines_of(found, "Chats since Qube started")
    assert chats[:3] == ["Turns counted: 2, of which 0 stopped by the user", "Answered: 50%", "Without an answer: 50%"] and chats[-1] == "Errors: RateLimited 1"
    assert re.fullmatch(rf"{now}  RateLimited 429", lines_of(found, "Last errors in chats")[0])
    says_nothing_it_should_not(found)


def test_when_nothing_is_known(bench) -> None:
    found = connection_report(InferenceConnection("", "", "auto", "https://models.example.com/account-4711/v1"))
    assert lines_of(found, "Server") == ["Type: not known yet", "Address: https, models.example.com, port 443, a path of its own", "Place: not known yet", "Sign-in: none"]
    assert lines_of(found, "Model")[:2] == ["Model: not known (the user chose none)", "Context window: not known"]
    assert lines_of(found, "Last test")[0].startswith("None") and lines_of(found, "Chats since Qube started") == lines_of(found, "Last errors in chats") == ["None."]
    says_nothing_it_should_not(found)


def test_nobody_is_asked(bench, monkeypatch) -> None:
    """It is made on the UI thread: no server, no keychain, no name looked up."""
    at = bench.add(base_url="https://models.example.com/v1")
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_k: pytest.fail("looked a name up"))
    monkeypatch.setattr("core.inference.client.inference_client.get_json", lambda *_a, **_k: pytest.fail("asked the server"))
    monkeypatch.setitem(sys.modules, "keyring", types.SimpleNamespace(get_keyring=lambda: pytest.fail("asked the keychain")))
    assert "models.example.com" in connection_report(at)


def test_the_newest_ten_errors(bench) -> None:
    at = bench.add()
    for status in (401, *[500 + i for i in range(9)], 429):
        telemetry.remember(at, {"outcome": "failed", "error_kind": "Kind", "status": status, "ttft_ms": None, "prompt_tokens": None, "cached_tokens": None,
                                "empty_answer": True, "model": "m"})
    errors = [line.split()[-1] for line in lines_of(connection_report(at), "Last errors in chats")]
    assert errors == ["429", *[str(508 - i) for i in range(9)]]


def test_why_it_can_not_be_asked_now(bench) -> None:
    at = bench.add()
    found = connection_report(at, failure=Failure("AuthRejected", QUOTES, 401, QUOTES), window=2048)
    assert lines_of(found, "Server")[-1] == "Now: AuthRejected 401" and "2,048 tokens (from the server)" in found
    says_nothing_it_should_not(found)


@pytest.mark.parametrize(("address", "place"), [("http://192.168.1.20:8000/v1", "a private network"), ("https://8.8.8.8/v1", "the internet"),
                                                ("https://gone.example.com/v1", "its name isn't found"), ("https://new.example.com/v1", "not known yet")])
def test_the_place(bench, monkeypatch, address, place) -> None:
    monkeypatch.setattr(locality, "_known", {"gone.example.com": locality.Locality.UNKNOWN})
    assert f"  Place: {place}\n" in connection_report(InferenceConnection("", "", "auto", address))


@pytest.mark.parametrize(("auth", "stored", "line"), [
    (AuthSpec("bearer"), "", "API key, not stored"), (AuthSpec("bearer"), "keychain", "API key, stored (keychain)"),
    (AuthSpec("bearer", "", VARIABLE), "file", "API key, environment variable (not set), stored (file)"),
])
def test_where_the_key_is(bench, monkeypatch, auth, stored, line) -> None:
    monkeypatch.delenv(VARIABLE)
    monkeypatch.setattr(secrets, "where", lambda _id: stored)
    assert f"Sign-in: {line}\n" in connection_report(bench.add(auth=auth))


# ---------------------------------------------------------------- what is not in it


@pytest.mark.parametrize(("reply", "kind"), [
    (error(400, QUOTES), "Refused 400"), (error(401, QUOTES), "AuthRejected 401"), (error(403, QUOTES), None), (error(404, QUOTES), None),
    (error(404, f"model {QUOTES} not found"), "ModelMissing 404"), (error(429, QUOTES), "RateLimited 429"), (error(500, QUOTES), None), (error(503, QUOTES, shape="html"), None),
    (error(400, f"maximum context length is 100 tokens. {QUOTES}", code="context_length_exceeded"), "ContextOverflow 400"),
    (stream(text(ANSWER), error_event(QUOTES, code=QUOTES)), None), (stream(error_event(QUOTES)), None), (stream(text(ANSWER), end="dropped"), "Incomplete"),
    (stream(finish()), "EmptyAnswer"), (stream(reasoning(ANSWER), finish("length")), None), (stream(text(ANSWER), finish(QUOTES)), ""), (stream(f"not json {QUOTES}"), None),
])
def test_after_every_kind_of_error(bench, reply, kind) -> None:
    """In a chat, and in a test. ``kind``: None when any will do, empty for none."""
    bench.server.reply = reply
    at = bench.add()
    turn = bench.ask(QUESTION)
    bench.server.pages["/v1/models"] = model_list("m")
    check = run_connection_test(at)
    found = connection_report(at, check=check, failure=Failure("BadRequest", QUOTES, 400, QUOTES))
    says_nothing_it_should_not(found)
    errors = lines_of(found, "Last errors in chats")
    if kind == "":
        assert errors == ["None."]
    else:
        assert errors != ["None."] and (kind is None or errors[0].endswith(f"  {kind}")), (errors, turn.notices)
        assert re.search(r"^  (reply|thinking): (failed|note) \(\w+( \d+)?\)$", found, re.MULTILINE), found


@pytest.mark.parametrize("page", [error(401, QUOTES), error(500, QUOTES), error(503, QUOTES), error(200, QUOTES, shape="html"), error(404, QUOTES)])
def test_after_a_test_that_ends_early(bench, page) -> None:
    bench.server.pages["/v1/models"] = page
    at = bench.add(model="")
    check = run_connection_test(at)
    bad = [s for s in check.steps.values() if s.state in ("failed", "note")]
    assert bad and all(re.fullmatch(r"\w+( \d+)?", s.reason) for s in bad)
    says_nothing_it_should_not(connection_report(at, check=check))


def test_a_key_in_a_models_name(bench) -> None:
    """The last line of defence: a key that Qube has used is masked wherever it turns up."""
    at = bench.add(model=f"m-{KEY}")
    bench.ask(QUESTION)
    assert KEY not in connection_report(at)


@pytest.mark.parametrize("version", [QUOTES, "0.36.0\nzanzibar", "", 7, None, "v" * 41])
def test_a_version_that_is_none(bench, version) -> None:
    bench.server.pages |= {"/v1/models": model_list("m", owned_by="vllm"), "/version": {"version": version}}
    check = run_connection_test(bench.add(server_type="vllm"))
    assert check.works and check.version == "" and "Version" not in connection_report(check.connection, check=check)


@pytest.mark.parametrize(("server_type", "path", "page", "version"), [
    ("ollama", "/api/version", {"version": "0.20.2"}, "0.20.2"), ("llamacpp", "/props", {"build_info": "b13368-a1b2c3d"}, "b13368-a1b2c3d"),
    ("vllm", "/version", {"version": "0.36.0+cu128"}, "0.36.0+cu128"), ("openai", "/version", {"version": "1.0"}, ""), ("lmstudio", "/version", {"version": "1.0"}, ""),
])
def test_the_servers_version(bench, server_type, path, page, version) -> None:
    bench.server.pages[path] = page
    assert run_connection_test(bench.add(server_type=server_type, model="test-model")).version == version


def test_only_a_server_nearby_is_asked_for_its_version(bench, monkeypatch) -> None:
    bench.server.pages["/version"] = {"version": "0.36.0"}
    at = bench.add(server_type="vllm", model="test-model")
    monkeypatch.setattr("core.inference.discovery.classify", lambda _host: locality.Locality.INTERNET)
    assert run_connection_test(at).version == "" and not any(r.path == "/version" for r in bench.server.page_requests)


def test_what_the_settings_file_was_made_to_hold(bench) -> None:
    at = bench.add(model="m\n\x1b[31mzanz" + "x" * 500)
    ConnectionStore().learn(at, at.model, refused={QUOTES: True, "top_k": [QUOTES, 5], "min_p": QUOTES}, thinks=QUOTES, context_tokens=QUOTES, thinking_off=QUOTES)
    found = connection_report(at)
    says_nothing_it_should_not(found)
    assert "\x1b" not in found and max(map(len, found.splitlines())) < 200 and "Refuses: top_k (5), min_p" in found and "Context window: not known" in found
    ConnectionStore().learn(at, at.model, refused=QUOTES, thinks="marked")
    says_nothing_it_should_not(connection_report(at))


# ---------------------------------------------------------------- which test counts


def test_a_test_of_another_model(bench) -> None:
    at = bench.add(model="new")
    check = ConnectionCheck(at, {"reply": Step("reply", "ok")}, model="old", told=8192, facts={"thinks": "marked"})
    found = connection_report(at, check=check)
    assert "With another model: old" in found and "8,192" not in found and "Thinks" not in found


def test_the_last_test_belongs_to_an_address_and_a_sign_in(bench) -> None:
    at = bench.add()
    check = run_connection_test(at)
    assert last_check(at) is None, "not kept"
    check.keep(ConnectionStore())
    assert last_check(at) is check and last_check(replace(at, model="other")) is check
    assert last_check(replace(at, base_url="https://models.example.com/v1")) is None and last_check(replace(at, auth=AuthSpec())) is None


def test_the_type_that_a_test_found_before_saving(bench) -> None:
    bench.server.pages["/v1/models"] = model_list("m", owned_by="vllm")
    at = InferenceConnection("test:x", "", "auto", bench.server.base_url, "m")
    assert "Type: not known yet" in connection_report(at) and "Type: vLLM or SGLang (detected)" in connection_report(at, check=run_connection_test(at))


def test_another_address_has_learned_nothing(bench) -> None:
    at = bench.add()
    ConnectionStore().learn(at, "m", context_tokens=6000)
    assert "6,000" in connection_report(at) and "6,000" not in connection_report(replace(at, base_url="https://models.example.com/v1"))
