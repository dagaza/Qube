"""Where a server is, and the rule for addresses without encryption (external inference plan, C13a; CD8, CD12, CD44)."""
from __future__ import annotations

import pytest

import core.inference.locality as locality
from core.inference.client import InferenceClient
from core.inference.connections import BUILTINS, InferenceConnection
from core.inference.errors import RequestFailed
from core.inference.locality import Locality, check_url, classify, forget, host_of
from core.inference.transport import Transport
from tests.fixtures.fake_inference_server import FakeInferenceServer
from tests.test_inference_client import _read, _to

HERE, PRIVATE, INTERNET, UNKNOWN = Locality.THIS_COMPUTER, Locality.PRIVATE, Locality.INTERNET, Locality.UNKNOWN


@pytest.fixture
def names(monkeypatch) -> dict[str, list[str]]:
    """The names there are, and the lookups under ``asked``. No test asks a real DNS server."""
    known: dict[str, list[str]] = {"asked": []}
    monkeypatch.setattr(locality, "_known", {})
    monkeypatch.setattr(locality, "_addresses", lambda host: known["asked"].append(host) or known.get(host, []))
    return known


@pytest.fixture
def no_connection(monkeypatch) -> None:
    def client(*_args):
        raise AssertionError("a connection was opened")

    monkeypatch.setattr(Transport, "client", client)


# ---------------------------------------------------------------- where


@pytest.mark.parametrize(("host", "place"), [
    ("localhost", HERE), ("LocalHost", HERE), ("localhost.", HERE), ("127.0.0.1", HERE), ("127.8.9.1", HERE), ("::1", HERE), ("0.0.0.0", HERE),
    ("::ffff:127.0.0.1", HERE),
    ("10.0.0.1", PRIVATE), ("10.255.255.255", PRIVATE), ("172.16.0.1", PRIVATE), ("172.31.255.255", PRIVATE), ("192.168.1.5", PRIVATE),
    ("169.254.7.7", PRIVATE), ("100.64.0.1", PRIVATE), ("100.127.255.255", PRIVATE), ("fd12:3456::1", PRIVATE), ("fc00::1", PRIVATE),
    ("fe80::1", PRIVATE), ("fe80::1%eth0", PRIVATE), ("::ffff:192.168.1.5", PRIVATE),
    ("8.8.8.8", INTERNET), ("172.15.0.1", INTERNET), ("172.32.0.1", INTERNET), ("192.169.0.1", INTERNET), ("100.63.255.255", INTERNET),
    ("100.128.0.1", INTERNET), ("2606:4700::1111", INTERNET), ("::ffff:8.8.8.8", INTERNET), ("192.0.2.1", INTERNET),
])
def test_an_address(names, host, place) -> None:
    assert classify(host) is place and names["asked"] == []


@pytest.mark.parametrize(("addresses", "place"), [
    (["127.0.1.1"], HERE), (["192.168.1.5"], PRIVATE), (["8.8.8.8"], INTERNET), ([], UNKNOWN),
    (["192.168.1.5", "2606:4700::1111"], INTERNET), (["127.0.0.1", "10.0.0.5"], PRIVATE), (["fe80::1%2"], PRIVATE),
])
def test_a_name_is_where_its_farthest_address_is(names, addresses, place) -> None:
    names["models.example"] = addresses
    assert classify("Models.Example.") is place and names["asked"] == ["models.example"]


def test_an_answer_is_kept_until_it_is_forgotten(names) -> None:
    names["models.example"] = ["10.0.0.5"]
    assert classify("models.example") is classify("MODELS.example.") is PRIVATE and len(names["asked"]) == 1
    names["models.example"] = ["8.8.8.8"]  # the VPN is off
    assert classify("models.example") is PRIVATE
    forget("Models.example")
    assert classify("models.example") is INTERNET
    names["models.example"] = ["10.0.0.5"]
    assert classify("models.example", fresh=True) is classify("models.example") is PRIVATE and len(names["asked"]) == 3


def test_a_name_that_was_not_found_is_asked_again(names) -> None:
    assert classify("models.example") is UNKNOWN
    names["models.example"] = ["10.0.0.5"]
    assert classify("models.example") is PRIVATE


@pytest.mark.parametrize("host", ["", "a..b", "x" * 70, "half an address: ["])
def test_a_name_that_is_none(host) -> None:
    assert classify(host) is UNKNOWN


@pytest.mark.parametrize("url", ["http://[::1", "nonsense", ""])
def test_an_address_that_is_none(url) -> None:
    assert host_of(url) == "" and not InferenceConnection("x", "X", "openai", url).on_this_computer


def test_on_this_computer_looks_nothing_up(names) -> None:
    def here(url: str) -> bool:
        return InferenceConnection("x", "X", "openai", url).on_this_computer

    assert all(c.on_this_computer for c in BUILTINS.values())
    assert here("http://LOCALHOST:1/v1") and here("https://[::1]:1/v1") and here("http://127.0.0.2/v1") and here("http://me:key@localhost./v1")
    assert not here("http://localhost.example/v1") and not here("http://localhost@8.8.8.8/v1") and not here("http://my-computer/v1")
    assert names["asked"] == []


# ---------------------------------------------------------------- without encryption


@pytest.mark.parametrize(("host", "http"), [("127.0.0.1", "fine"), ("localhost", "fine"), ("here", "fine"), ("192.168.1.5", "a warning"), ("lan", "a warning"),
                                            ("100.64.0.1", "a warning"), ("8.8.8.8", "refused"), ("web", "refused"), ("both", "refused"), ("nowhere", "refused")])
def test_http_and_https(names, host, http) -> None:
    names.update(here=["127.0.1.1"], lan=["10.0.0.5"], web=["8.8.8.8"], both=["10.0.0.5", "8.8.8.8"])
    problem = check_url(f"HTTP://{host}:8000/v1")
    assert ("fine" if problem is None else "refused" if problem.refused else "a warning") == http
    asked = len(names["asked"])
    assert check_url(f"https://{host}:8000/v1") is None and len(names["asked"]) == asked


@pytest.mark.parametrize("url", ["", "nonsense", "http:/8.8.8.8/v1", "https://", "http://[::1", "8.8.8.8:8000/v1"])
def test_no_address_at_all(names, no_connection, url) -> None:
    assert check_url(url).kind == "not_valid"
    with pytest.raises(RequestFailed) as failed:
        InferenceClient().get_json(_to(url), url, timeouts=(1, 1))
    assert "This isn't a server's address" in failed.value.failure.message and not failed.value.again


@pytest.mark.parametrize("url", [" http://8.8.8.8/v1", "hTTp://8.8.8.8/v1", "ftp://8.8.8.8/v1", "http://me:key@8.8.8.8/v1", "http://localhost@8.8.8.8/v1"])
def test_only_https_is_let_through(names, url) -> None:
    assert check_url(url).kind == "not_encrypted" and check_url(url).refused


def test_the_words(names) -> None:
    assert "https://" in check_url("http://8.8.8.8/v1").message and "Can't find “nowhere”" in check_url("http://nowhere/v1").message


# ---------------------------------------------------------------- nothing is sent


@pytest.mark.parametrize("host", ["8.8.8.8", "web"])
def test_nothing_goes_unencrypted_over_the_internet(names, no_connection, host) -> None:
    names["web"] = ["10.0.0.5", "8.8.8.8"]
    client, connection = InferenceClient(), _to(f"http://{host}:8000/v1")
    for ask in (lambda: _read(client, connection), lambda: client.complete(connection, {}, timeouts=(1, 1)),
                lambda: client.get_json(connection, f"{connection.base_url}/models", timeouts=(1, 1))):
        with pytest.raises(RequestFailed) as failed:
            ask()
        assert failed.value.failure.kind == "NotEncrypted" and failed.value.failure.message.startswith("The server: This address isn't encrypted")
        assert not failed.value.again


def test_a_warning_stops_nothing(monkeypatch) -> None:
    monkeypatch.setattr(locality, "classify", lambda *_args, **_options: PRIVATE)
    with FakeInferenceServer() as server:
        assert not check_url(server.base_url).refused and _read(InferenceClient(), _to(server.base_url)) == "Hello there."


def test_a_name_is_looked_up_before_each_request(names) -> None:
    """It can lead elsewhere from one question to the next."""
    names["models.example"] = ["8.8.8.8"]
    with FakeInferenceServer() as server:
        connection = _to(server.base_url.replace("127.0.0.1", "localhost"))
        assert _read(InferenceClient(), connection) == "Hello there." and names["asked"] == []
    client, connection = InferenceClient(), _to("http://models.example/v1")
    for _ in range(2):
        with pytest.raises(RequestFailed):
            _read(client, connection)
    assert names["asked"] == ["models.example"] * 2


def test_a_name_that_is_not_found(names, no_connection) -> None:
    with pytest.raises(RequestFailed) as failed:
        InferenceClient().get_json(_to("http://nowhere/v1"), "http://nowhere/v1/models", timeouts=(1, 1))
    assert failed.value.failure.message == "The server: Can't find “nowhere”. Check the address, and that this computer is online."
    assert failed.value.failure.kind == "Unreachable" and failed.value.again, "the network may be back in a moment"


def test_a_failed_connection_forgets_where_the_server_was(names, monkeypatch) -> None:
    names["models.example"] = ["10.0.0.5"]
    assert classify("models.example") is PRIVATE
    with pytest.raises(RequestFailed):
        InferenceClient().get_json(_to("https://models.example:bad/v1"), "https://models.example:bad/v1", timeouts=(1, 1))
    classify("models.example")
    assert len(names["asked"]) == 2
