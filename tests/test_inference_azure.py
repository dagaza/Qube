"""Azure OpenAI through what Qube has for any OpenAI-compatible server (external inference plan, C16a, CV83, CD65).

The server here is made up: it behaves as Microsoft's pages say (read 2026-12-28). Nobody has tried a real resource yet.
"""
from __future__ import annotations

import socket
from dataclasses import replace

import pytest

from core import app_settings
from core.inference import locality
from core.inference.client import InferenceClient
from core.inference.connection_check import run_connection_test
from core.inference.connections import AddressRefused, AuthSpec, ConnectionStore, InferenceConnection, clean_address, is_azure
from core.inference.discovery import ListedModel, only_choice
from core.inference.errors import RequestFailed, from_end
from core.inference.sse import Content, Finish
from tests.fixtures.fake_inference_server import FakeInferenceServer, chunk, error, finish, model_list, stream, text
from tests.fixtures.made_up_ca import MadeUpCa

HOST = "my-resource.openai.azure.com"
V1 = f"https://{HOST}/openai/v1"
KEY = "a-made-up-key-1234"
FIRST = {"choices": [], "model": "", "prompt_filter_results": [{"prompt_index": 0, "content_filter_results": {"hate": {"filtered": False, "severity": "safe"}}}]}
NOT_DEPLOYED = error(404, "The API deployment for this resource does not exist. If you created the deployment within the last 5 minutes, please wait a "
                          "moment and try again.", code="DeploymentNotFound")


# ---------------------------------------------------------------- the address


@pytest.mark.parametrize("typed, saved", [
    (f"https://{HOST}", V1), (f"https://{HOST}/", V1), (f"https://{HOST}/openai", V1), (f"https://{HOST}/openai/v1/", V1), (f"https://{HOST}/v1", V1),
    (f"{V1}/chat/completions", V1), (f"{V1}/responses", V1), (f"  HTTPS://{HOST.upper()}/ ", V1),
    ("https://my-resource.services.ai.azure.com", "https://my-resource.services.ai.azure.com/openai/v1"),
    ("https://my-resource.cognitiveservices.azure.com/", "https://my-resource.cognitiveservices.azure.com/openai/v1"),
    ("https://my-resource.openai.azure.us", "https://my-resource.openai.azure.us/openai/v1"),
    ("https://my-resource.services.ai.azure.com/api/projects/p/openai/v1", "https://my-resource.services.ai.azure.com/api/projects/p/openai/v1"),
])
def test_azures_own_addresses(typed, saved) -> None:
    assert is_azure(saved) and clean_address(typed) == saved == clean_address(saved)


def test_a_dot_at_the_end_of_the_host() -> None:
    assert clean_address(f"https://{HOST}.") == f"https://{HOST}./openai/v1"


@pytest.mark.parametrize("typed", [
    f"https://{HOST}/openai/deployments/hidden/chat/completions?api-version=2025-01-01-preview", f"https://{HOST}/openai/deployments/hidden",
    f"{V1}?api-version=preview", f"https://{HOST}/openai/responses?api-version=hidden", "https://my-resource.services.ai.azure.com/models/chat/completions",
    "https://my-resource.services.ai.azure.com/api/projects/hidden", f"https://{HOST}#hidden",
])
def test_azures_older_addresses_are_refused_with_advice(typed) -> None:
    with pytest.raises(AddressRefused, match="Enter only its beginning, such as https://my-resource.openai.azure.com") as refused:
        clean_address(typed)
    assert "deployment's name" in str(refused.value) and "hidden" not in str(refused.value)


@pytest.mark.parametrize("url", [
    "https://gateway.example.com", "https://openai.azure.com", "https://openai.azure.com.example.com", "https://my-resource.openai.azure.com.example.com",
    "https://company.azure-api.net", "http://127.0.0.1:8000",
])
def test_other_hosts_stay_as_they_are(url) -> None:
    assert not is_azure(url) and clean_address(url) == f"{url}/v1" and clean_address(f"{url}/openai") == f"{url}/openai"


@pytest.mark.parametrize("url", ["", "https://", "https://[::1", HOST])
def test_half_an_address(url) -> None:
    assert not is_azure(url)


def test_a_password_is_still_what_is_said_first() -> None:
    with pytest.raises(AddressRefused, match="Leave the name and the password out"):
        clean_address(f"https://me:hidden@{HOST}")


# ---------------------------------------------------------------- a server that behaves like Azure


@pytest.fixture
def azure(tmp_path, monkeypatch):
    """Azure's v1 path on a made-up resource; gives the server and a connection to it."""
    for name in ("SSL_CERT_FILE", "SSL_CERT_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("core.inference.network.getproxies", dict)
    monkeypatch.setattr("core.inference.client._WAITS_S", (0.0, 0.0))
    monkeypatch.setattr(locality, "_known", {})
    real = socket.getaddrinfo
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, *a, **kw: real("127.0.0.1" if str(host).endswith(".azure.com") else host, *a, **kw))
    monkeypatch.setenv("MADE_UP_KEY", KEY)
    ca = MadeUpCa(tmp_path)
    fake = FakeInferenceServer()
    fake._server.socket = ca.server(HOST).wrap_socket(fake._server.socket, server_side=True)
    with fake:
        fake.api_key, fake.key_header = KEY, "api-key"
        fake.pages = {"/openai/v1/models": model_list("gpt-made-up", "gpt-made-up-mini", owned_by="system")}
        fake.rejected_params = ("max_tokens", "temperature")
        fake.reply = stream(FIRST, text("OK"), finish())
        yield fake, InferenceConnection("x", "Azure", "auto", clean_address(f"https://{HOST}:{fake.port}"), "my-deployment",
                                        auth=AuthSpec("header", "api-key", "MADE_UP_KEY"), ca_file=ca.file)


def _ask(connection: InferenceConnection) -> list:
    return list(InferenceClient().stream_chat(connection, {"model": connection.model, "messages": [], "stream": True}, timeouts=(5.0, 5.0)).events(lambda: False))


def test_the_connection_test(azure) -> None:
    """With the key in its header, a deployment that the list doesn't name, and a model that refuses two fields."""
    server, connection = azure
    check = run_connection_test(connection)
    assert check.works and check.connection.server_type == "openai"
    assert (check.steps["model"].state, check.steps["model"].text) == ("ok", "my-deployment.")
    assert {r.path for r in server.requests} == {"/openai/v1/chat/completions"}
    last = server.requests[-1]
    assert last.body["model"] == "my-deployment" and "max_completion_tokens" in last.body and not {"max_tokens", "temperature"} & set(last.body)
    assert all("authorization" not in {name.lower() for name in r.headers} for r in server.requests)


@pytest.mark.parametrize("listed", [("gpt-made-up",), ("gpt-made-up", "gpt-made-up-mini")])
def test_the_deployment_is_never_guessed(azure, listed) -> None:
    server, connection = azure
    server.pages["/openai/v1/models"] = model_list(*listed)
    step = run_connection_test(replace(connection, model="")).steps["model"]
    assert (step.state, step.text, step.reason) == ("failed", "Enter the name of your deployment.", "not_chosen") and not server.requests


def test_only_azures_single_model_isnt_taken() -> None:
    models = [ListedModel("gpt-made-up")]
    assert only_choice(InferenceConnection("x", "Azure", "openai", V1), models) == ""
    assert only_choice(InferenceConnection("x", "Another", "openai", "https://example.com/v1"), models) == "gpt-made-up"


@pytest.mark.parametrize("reply", [NOT_DEPLOYED, error(404, "It failed.", code="DeploymentNotFound")])
def test_a_name_that_isnt_deployed(azure, reply) -> None:
    server, connection = azure
    server.rejected_params, server.reply = (), reply
    with pytest.raises(RequestFailed) as failed:
        _ask(connection)
    failure = failed.value.failure
    assert (failure.kind, failure.status) == ("ModelMissing", 404)
    assert failure.message.startswith("Azure has no deployment named “my-deployment”. Enter the deployment's name, not the model's")


def test_the_filter_stops_a_question(azure) -> None:
    server, connection = azure
    server.reply = lambda handler, _body: handler.send_json(400, {"error": {
        "message": "The response was filtered due to the prompt triggering a content management policy.", "type": None, "param": "prompt",
        "code": "content_filter", "status": 400, "innererror": {"code": "ResponsibleAIPolicyViolation", "content_filter_result": {}}}})
    with pytest.raises(RequestFailed) as failed:
        _ask(connection)
    assert failed.value.failure.kind == "ContentFiltered" and len(server.requests) == 1


def test_the_filter_stops_a_reply(azure) -> None:
    server, connection = azure
    note = {"choices": [{"index": 0, "finish_reason": None, "content_filter_results": {}, "content_filter_offsets": {"check_offset": 1}}]}
    server.reply = stream(FIRST, text("The beginning"), note, chunk(finish_reason="content_filter"))
    events = _ask(connection)
    said = "".join(e.text for e in events if isinstance(e, Content))
    ends = [e.reason for e in events if isinstance(e, Finish)]
    assert said == "The beginning" and ends == ["content_filter"]
    assert from_end(connection, text=said, reasoned=False, finish=ends[0]).kind == "ContentFiltered"


def test_a_wrong_key(azure, monkeypatch) -> None:
    _server, connection = azure
    monkeypatch.setenv("MADE_UP_KEY", "another-made-up-key")
    assert run_connection_test(connection).steps["sign_in"].state == "failed"


def test_an_address_saved_before(_qube_app) -> None:
    """Qube used to add /v1, which Azure doesn't have."""
    before = app_settings.get_inference_connections()
    try:
        app_settings.set_inference_connections({"old": {"base_url": f"https://{HOST}/v1", "model": "my-deployment"}})
        assert ConnectionStore().find("old").base_url == V1
    finally:
        app_settings.set_inference_connections(before)
