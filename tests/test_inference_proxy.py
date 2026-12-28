"""The way past a proxy: whose exceptions count, and what the user reads when it fails (external inference plan, C15a, C15g, CV77)."""
from __future__ import annotations

import logging
import os
import socket
import threading
import urllib.request
from contextlib import contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from core import app_settings
from core.inference import consent, network
from core.inference.client import InferenceClient
from core.inference.connection_check import run_connection_test
from core.inference.connections import ConnectionStore, InferenceConnection
from core.inference.errors import RequestFailed, from_exception
from core.inference.network import ProxyUnusable, proxy_for
from core.inference.report import connection_report
from tests.fixtures.fake_inference_server import FakeInferenceServer, error, model_list

PASSWORD = "made-up-password"
FAR = "https://llm.example.com/v1"  # only the proxy is asked for it: the name is never looked up


class FakeProxy(ThreadingHTTPServer):
    """Passes requests on, or answers with ``status``. ``asked`` holds what it was asked for."""

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.status = 0
        self.body = b"<html>No.</html>"
        self.asked: list[tuple[str, str]] = []
        self.signed_in: list[str | None] = []

    @property
    def place(self) -> str:
        return f"127.0.0.1:{self.server_address[1]}"


class _Handler(BaseHTTPRequestHandler):
    server: FakeProxy

    def log_message(self, *_args) -> None:
        pass

    def _any(self) -> None:
        self.server.asked.append((self.command, self.path))
        self.server.signed_in.append(self.headers.get("Proxy-Authorization"))
        data = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        status, body, kind = self.server.status, self.server.body, "text/html"
        if not status and self.command == "CONNECT":
            self._tunnel()
            return
        if not status:
            with httpx.Client(trust_env=False) as http:
                got = http.request(self.command, self.path, content=data)
            status, body, kind = got.status_code, got.content, got.headers["Content-Type"]
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _tunnel(self) -> None:
        """Whatever the client asks for, the other end is one that doesn't speak TLS."""
        self.send_response(200)
        self.end_headers()
        self.rfile.read1(100)
        self.wfile.write(b"HTTP/1.1 400 Bad Request\r\n\r\n")
        self.close_connection = True

    do_GET = do_POST = do_CONNECT = _any


@pytest.fixture
def proxy():
    with FakeProxy() as fake:
        threading.Thread(target=fake.serve_forever, args=(0.01,), daemon=True).start()
        yield fake
        fake.shutdown()


@pytest.fixture
def server():
    with FakeInferenceServer() as fake:
        fake.pages["/v1/models"] = model_list("m", owned_by="vllm")
        yield fake


@pytest.fixture(autouse=True)
def _elsewhere(monkeypatch):
    """The fake server counts as one that isn't on this computer, and this computer has no proxy of its own."""
    monkeypatch.setattr(InferenceConnection, "on_this_computer", False)
    monkeypatch.setattr(consent, "check", lambda _connection: None)
    monkeypatch.setattr("core.inference.client._WAITS_S", (0.0, 0.0))
    for name in list(os.environ):
        if name.lower().endswith("_proxy"):
            monkeypatch.delenv(name)
    monkeypatch.setattr(network, "getproxies", urllib.request.getproxies_environment)
    monkeypatch.setattr(network, "proxy_bypass", lambda _host: False)


def _to(url: str) -> InferenceConnection:
    return InferenceConnection("x", "The server", "openai", url, "m")


def _ask(url: str, client: InferenceClient | None = None) -> None:
    (client or InferenceClient()).get_json(_to(url), f"{url}/models", timeouts=(2, 2))


def _failure(url: str, **options):
    with pytest.raises(RequestFailed) as failed:
        InferenceClient().complete(_to(url), {"messages": []}, timeouts=(2, 2), **options)
    return failed.value.failure


def _closed_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextmanager
def _system(monkeypatch, proxies: dict[str, str], bypass):
    """As on Windows and macOS: the proxies come without their exceptions, which only ``proxy_bypass`` knows."""
    monkeypatch.setattr(network, "getproxies", lambda: dict(proxies))
    monkeypatch.setattr(network, "proxy_bypass", bypass)
    yield


# ---------------------------------------------------------------- whose way it is


@pytest.mark.parametrize("name", ["http_proxy", "HTTP_PROXY", "all_proxy"])
def test_the_proxy_is_used(server, proxy, monkeypatch, name) -> None:
    monkeypatch.setenv(name, f"http://{proxy.place}")
    _ask(server.base_url)
    assert proxy.asked == [("GET", f"{server.base_url}/models")] and len(server.page_requests) == 1


@pytest.mark.parametrize("exception", ["127.0.0.1", "127.0.0.0/8", "10.0.0.0/8, 127.0.0.0/16", "127.0.0.1:{port}", "*", "example.com,*"])
def test_an_exception_in_the_environment(server, proxy, monkeypatch, exception) -> None:
    monkeypatch.setenv("http_proxy", f"http://{proxy.place}")
    monkeypatch.setenv("no_proxy", exception.format(port=server.port))
    _ask(server.base_url)
    assert proxy.asked == [] and len(server.page_requests) == 1


@pytest.mark.parametrize("listed", ["127.*", "<local>;127.0.0.1", "example.com; 127.0.0.1"])
def test_an_exception_in_windows(server, proxy, monkeypatch, listed) -> None:
    with _system(monkeypatch, {"http": f"http://{proxy.place}"}, lambda host: urllib.request._proxy_bypass_winreg_override(host, listed)):
        _ask(server.base_url)
    assert proxy.asked == [] and len(server.page_requests) == 1


@pytest.mark.parametrize("listed", ["127.0.0.1", "127/8", "127.0/16"])
def test_an_exception_in_macos(server, proxy, monkeypatch, listed) -> None:
    settings = {"exclude_simple": False, "exceptions": ["*.local", listed]}
    with _system(monkeypatch, {"http": f"http://{proxy.place}"}, lambda host: urllib.request._proxy_bypass_macosx_sysconf(host, settings)):
        _ask(server.base_url)
    assert proxy.asked == [] and len(server.page_requests) == 1


PROXY = "http://proxy.example.com:3128"


@pytest.mark.parametrize("listed, url, direct", [
    ("Example.COM", "https://example.com/v1", True),
    ("example.com", "https://llm.example.com/v1", True),
    (".example.com", "https://llm.example.com/v1", True),
    ("*.example.com", "https://LLM.Example.com./v1", True),
    ("example.com", "https://notexample.com/v1", False),
    ("example.com", "https://example.com.org/v1", False),
    ("example.com:8000", "https://llm.example.com:8000/v1", True),
    ("example.com:8000", "https://llm.example.com/v1", False),
    ("example.com:443", "https://llm.example.com/v1", True),
    ("https://example.com", "https://example.com/v1", True),
    ("http://example.com", "https://example.com/v1", False),
    ("10.1.0.0/16", "http://10.1.2.3:8000/v1", True),
    ("10.1.2.3/16", "http://10.1.9.9:8000/v1", True),  # written with an address that isn't the range's first
    ("10.1.0.0/16", "http://10.2.2.3:8000/v1", False),
    ("10.1.0.0/16", "https://llm.example.com/v1", False),
    ("fd00::/8", "http://[fd00::1]:8000/v1", True),
    ("fd00::1", "http://[fd00::1]:8000/v1", True),
    ("[fd00::1]:8000", "http://[fd00::1]:8000/v1", True),
    ("[fd00::1]:8001", "http://[fd00::1]:8000/v1", False),
    ("localhost 127.0.0.1", "https://llm.example.com/v1", False),
    (" , ,.", "https://llm.example.com/v1", False),
    ("nonsense/99", "https://llm.example.com/v1", False),
    ("", "https://llm.example.com/v1", False),
])
def test_what_an_exception_means(monkeypatch, listed, url, direct) -> None:
    monkeypatch.setenv("all_proxy", PROXY)
    monkeypatch.setenv("no_proxy", listed)
    assert proxy_for(url) == (None if direct else PROXY)


def test_which_proxy(monkeypatch) -> None:
    assert proxy_for(FAR) is None
    monkeypatch.setenv("all_proxy", "http://all.example.com")
    monkeypatch.setenv("http_proxy", "plain.example.com:3128")
    assert proxy_for("http://10.0.0.1/v1") == "http://plain.example.com:3128"
    assert proxy_for(FAR) == "http://all.example.com"


def test_an_ipv6_address_reaches_the_system_in_one_piece(monkeypatch) -> None:
    hosts = []
    with _system(monkeypatch, {"http": PROXY}, lambda host: hosts.append(host)):
        proxy_for("http://[fd00::1]:8000/v1")
        proxy_for("http://10.0.0.1:8000/v1")
    assert hosts == ["[fd00::1]", "10.0.0.1"]


def test_a_system_that_cannot_tell_its_exceptions(monkeypatch) -> None:
    def broken(_host):
        raise OSError

    with _system(monkeypatch, {"https": PROXY}, broken):
        assert proxy_for(FAR) == PROXY


def test_the_system_is_not_asked_for_this_computer(server, monkeypatch) -> None:
    monkeypatch.undo()

    def asked():
        raise AssertionError

    monkeypatch.setattr(network, "getproxies", asked)
    _ask(server.base_url)


def test_a_proxy_that_comes_and_goes(server, proxy, monkeypatch) -> None:
    """A laptop leaves the office, or a VPN starts, while Qube runs."""
    client = InferenceClient()
    _ask(server.base_url, client)
    monkeypatch.setenv("http_proxy", f"http://{proxy.place}")
    _ask(server.base_url, client)
    assert len(proxy.asked) == 1
    monkeypatch.delenv("http_proxy")
    _ask(server.base_url, client)
    assert len(proxy.asked) == 1 and len(server.page_requests) == 3


def test_the_same_proxy_keeps_the_client(server, proxy, monkeypatch) -> None:
    monkeypatch.setenv("http_proxy", f"http://{proxy.place}")
    client = InferenceClient()
    _ask(server.base_url, client)
    first = client._transport._clients["x"]
    _ask(server.base_url, client)
    assert client._transport._clients["x"] is first


# ---------------------------------------------------------------- what the user reads


@pytest.mark.parametrize("status, says, tries", [
    (407, "The proxy {p} wants a sign-in before it lets Qube through to The server.", 1),
    (403, "The proxy {p} doesn't let Qube through to The server (403).", 1),
    (405, "The proxy {p} doesn't let Qube through to The server (405).", 1),
    (502, "The proxy {p} can't reach The server (502).", 3),
    (503, "The proxy {p} can't reach The server (503).", 3),
    (504, "The proxy {p} can't reach The server (504).", 3),
])
def test_a_proxy_that_refuses_the_way(proxy, monkeypatch, status, says, tries) -> None:
    monkeypatch.setenv("https_proxy", f"http://{proxy.place}")
    proxy.status = status
    failure = _failure(FAR)
    assert failure.kind == "ProxyFailed" and failure.message.startswith(says.format(p=proxy.place))
    assert failure.status is None and failure.detail == str(status)  # a status is what the server itself said
    assert proxy.asked == [("CONNECT", "llm.example.com:443")] * tries


@pytest.mark.parametrize("status, says, tries", [
    (407, "The proxy {p} wants a sign-in before it lets Qube through to The server.", 1),
    (403, "The proxy {p}, or something in front of The server, refused the request (403).", 1),
    (502, "The server didn't answer through the proxy {p} (502).", 3),
    (503, "The server didn't answer through the proxy {p} (503).", 3),
])
def test_a_proxy_s_page_in_place_of_a_reply(proxy, monkeypatch, status, says, tries) -> None:
    """For http:// the proxy answers itself, and only its page tells that it isn't the server."""
    monkeypatch.setenv("http_proxy", f"http://{proxy.place}")
    proxy.status = status
    failure = _failure("http://10.0.0.1:8000/v1")
    assert failure.kind == "ProxyFailed" and failure.message.startswith(says.format(p=proxy.place))
    assert len(proxy.asked) == tries


@pytest.mark.parametrize("status, kind", [(403, "AuthRejected"), (503, "ServerError"), (401, "AuthRejected"), (404, "Refused")])
def test_the_server_s_own_words_come_through_a_proxy(server, proxy, monkeypatch, status, kind) -> None:
    monkeypatch.setenv("http_proxy", f"http://{proxy.place}")
    server.reply = error(status, "said by the server")
    failure = _failure(server.base_url)
    assert (failure.kind, failure.status) == (kind, status) and "proxy" not in failure.message


def test_without_a_proxy_a_page_is_the_server_s(server) -> None:
    server.reply = error(403, "No.", shape="html")
    assert _failure(server.base_url).message == "The server rejected the credentials (403)."


@pytest.mark.parametrize("url, name", [(FAR, "https_proxy"), ("http://10.0.0.1:8000/v1", "http_proxy")])
def test_a_proxy_that_is_not_there(monkeypatch, url, name) -> None:
    place = f"127.0.0.1:{_closed_port()}"
    monkeypatch.setenv(name, f"http://{place}")
    failure = _failure(url)
    assert failure.kind == "ProxyFailed" and failure.message.startswith(f"Can't reach the proxy {place}, which your system uses for The server.")


@pytest.mark.parametrize("exc, proxy, kind", [
    (httpx.ConnectTimeout("made up"), "proxy.example.com:3128", "ProxyFailed"),  # it is the proxy Qube connects to
    (httpx.ReadTimeout("made up"), "proxy.example.com:3128", "Timeout"),  # the way is open, and the server is at work
    (httpx.ConnectTimeout("made up"), "", "Timeout"),
])
def test_who_didn_t_answer_in_time(exc, proxy, kind) -> None:
    failure = from_exception(exc, _to(FAR), proxy=proxy)
    assert failure.kind == kind and ("the proxy proxy.example.com:3128" in failure.message) == (kind == "ProxyFailed")


def test_a_proxy_that_breaks_off(monkeypatch) -> None:
    with socket.create_server(("127.0.0.1", 0)) as listener:
        def hang_up() -> None:
            for _ in range(3):
                try:
                    listener.accept()[0].close()
                except OSError:
                    return

        threading.Thread(target=hang_up, daemon=True).start()
        place = f"127.0.0.1:{listener.getsockname()[1]}"
        monkeypatch.setenv("http_proxy", f"http://{place}")
        failure = _failure("http://10.0.0.1:8000/v1")
    assert failure.kind == "Unreachable" and f"through the proxy {place}" in failure.message


def test_trouble_behind_the_proxy_is_not_the_proxy_s(proxy, monkeypatch) -> None:
    monkeypatch.setenv("https_proxy", f"http://{proxy.place}")
    failure = _failure(FAR)
    assert failure.kind == "Unreachable" and "doesn't answer over https://" in failure.message


@pytest.mark.parametrize("name, value, says", [
    ("all_proxy", "socks5://127.0.0.1:9", "a SOCKS proxy (127.0.0.1:9), which Qube can't use"),
    ("all_proxy", "socks://127.0.0.1:9/", "a SOCKS proxy (127.0.0.1:9), which Qube can't use"),  # GNOME
    ("https_proxy", "socks4://127.0.0.1:9", "a SOCKS proxy (127.0.0.1:9), which Qube can't use"),  # Windows
    ("https_proxy", "ftp://127.0.0.1:9", "isn't a valid address"),
    ("https_proxy", "http://", "isn't a valid address"),
    ("https_proxy", "http://127.0.0.1:port", "isn't a valid address"),
    ("https_proxy", "http://me:made/up@127.0.0.1:9", "isn't a valid address"),
    ("https_proxy", "http://me:98/76@127.0.0.1:9", "isn't a valid address"),
    ("https_proxy", "http://[::1", "isn't a valid address"),
])
def test_a_proxy_qube_cannot_use(monkeypatch, name, value, says) -> None:
    """It says so, and never goes round the proxy."""
    monkeypatch.setenv(name, value)
    failure = _failure(FAR)
    assert failure.kind == "ProxyUnusable" and says in failure.message
    assert "me" not in failure.message.split() and "98" not in failure.message


@pytest.mark.parametrize("url", ["http://10.0.0.1:port/v1", "https://llm.example.com:99999/v1", "https://[::1/v1"])
def test_an_address_that_is_not_one(monkeypatch, url) -> None:
    """The settings file can hold anything."""
    monkeypatch.setenv("all_proxy", PROXY)
    assert proxy_for(url) is None and _failure(url).kind in ("Unreachable", "NotEncrypted")


def test_a_socks_proxy_that_is_not_for_this_server(server, monkeypatch) -> None:
    monkeypatch.setenv("all_proxy", "socks5://127.0.0.1:9")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    _ask(server.base_url)


def test_the_connection_test_names_the_proxy(server, proxy, monkeypatch, _qube_app) -> None:
    monkeypatch.setenv("http_proxy", f"http://{proxy.place}")
    proxy.status = 407
    for value in (f"http://{proxy.place}", "socks5://127.0.0.1:9"):
        monkeypatch.setenv("http_proxy", value)
        check = run_connection_test(_to(server.base_url))
        failed = [s for s in check.steps.values() if s.state == "failed"]
        assert [s.name for s in failed] == ["reach"] and "proxy" in failed[0].text
        assert failed[0].reason in ("ProxyFailed", "ProxyUnusable")


# ---------------------------------------------------------------- its password


def test_the_proxy_s_password_goes_to_the_proxy_alone(server, proxy, monkeypatch, caplog) -> None:
    monkeypatch.setenv("http_proxy", f"http://me:{PASSWORD}@{proxy.place}")
    with caplog.at_level(logging.DEBUG):
        client = InferenceClient()
        _ask(server.base_url, client)
        assert proxy.signed_in[0] and proxy.signed_in[0].startswith("Basic ")
        assert server.page_requests and not any("proxy-authorization" in (k.lower() for k in r.headers) for r in server.page_requests)
        assert PASSWORD not in repr(client._transport)
        said = []
        for proxy.status in (407, 403, 502):
            said.append(_failure(server.base_url))
        monkeypatch.setenv("http_proxy", f"socks5://me:{PASSWORD}@{proxy.place}")
        said.append(_failure(server.base_url))
    for failure in said:
        assert PASSWORD not in f"{failure} {failure.for_log(_to(server.base_url))}" and "me:" not in failure.message
    assert PASSWORD not in caplog.text


def test_no_error_carries_the_password(monkeypatch) -> None:
    import traceback

    for value in (f"socks5://me:{PASSWORD}@127.0.0.1:9", f"http://me:{PASSWORD}@127.0.0.1:port", f"http://me:{PASSWORD}@127.0.0.1:{_closed_port()}"):
        monkeypatch.setenv("https_proxy", value)
        with pytest.raises(RequestFailed) as failed:
            _ask(FAR)
        assert PASSWORD not in "".join(traceback.format_exception(failed.value))
    monkeypatch.setenv("https_proxy", f"socks5://me:{PASSWORD}@127.0.0.1:9")
    with pytest.raises(ProxyUnusable) as unusable:
        proxy_for(FAR)
    assert PASSWORD not in repr(unusable.value)


# ---------------------------------------------------------------- the user's own choice (C15g)


def _chosen(url: str, choice: str) -> InferenceConnection:
    return replace(_to(url), proxy=choice)


def _models(connection: InferenceConnection) -> None:
    InferenceClient().get_json(connection, f"{connection.base_url}/models", timeouts=(2, 2))


@pytest.mark.parametrize("system", ["http://127.0.0.1:9", "socks5://127.0.0.1:9", "http://127.0.0.1:port"])
def test_no_proxy_whatever_the_system_says(server, monkeypatch, system) -> None:
    monkeypatch.setenv("http_proxy", system)
    _models(_chosen(server.base_url, "none"))
    assert len(server.page_requests) == 1


@pytest.mark.parametrize("exceptions", ["", "*"])
def test_a_proxy_of_the_users_choice(server, proxy, monkeypatch, exceptions) -> None:
    """It comes before the system's, and the system's exceptions are not for it."""
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.setenv("no_proxy", exceptions)
    monkeypatch.setattr(network, "proxy_bypass", lambda _host: True)
    _models(_chosen(server.base_url, f"http://{proxy.place}"))
    assert proxy.asked == [("GET", f"{server.base_url}/models")] and len(server.page_requests) == 1


def test_a_chosen_proxy_leads_to_an_encrypted_server(proxy) -> None:
    with pytest.raises(RequestFailed):
        _models(_chosen(FAR, f"http://{proxy.place}"))
    assert proxy.asked == [("CONNECT", "llm.example.com:443")]


@pytest.mark.parametrize("choice", ["", "none", "http://127.0.0.1:9"])
def test_this_computer_is_always_asked_directly(server, monkeypatch, choice) -> None:
    monkeypatch.setattr(InferenceConnection, "on_this_computer", True)
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    _models(_chosen(server.base_url, choice))
    assert len(server.page_requests) == 1


def test_another_choice_counts_from_the_next_request(server, proxy) -> None:
    client = InferenceClient()
    for choice, through in (("none", 0), (f"http://{proxy.place}", 1), ("none", 1)):
        client.get_json(_chosen(server.base_url, choice), f"{server.base_url}/models", timeouts=(2, 2))
        assert len(proxy.asked) == through


@pytest.mark.parametrize("typed, saved", [
    ("", ""), ("  ", ""), ("none", "none"), (" None ", "none"), ("http://proxy.example.com:3128", "http://proxy.example.com:3128"),
    (" proxy.example.com:3128/ ", "http://proxy.example.com:3128"), ("https://10.0.0.1:3128", "https://10.0.0.1:3128"),
    ("HTTP://proxy:8080", "http://proxy:8080"), ("http://[fd00::1]:3128", "http://[fd00::1]:3128"),
])
def test_what_is_saved(typed, saved) -> None:
    assert network.checked_choice(typed) == saved and network.checked_choice(saved) == saved


@pytest.mark.parametrize("typed, says", [
    (f"http://me:{PASSWORD}@proxy.example.com:3128", "Leave the name and the password out"), ("me@proxy.example.com", "Leave the name and the password out"),
    ("socks5://127.0.0.1:1080", "can't use a SOCKS proxy"), ("ftp://127.0.0.1:9", "isn't a proxy's address"), ("http://", "isn't a proxy's address"),
    ("http://127.0.0.1:port", "isn't a proxy's address"), ("http://proxy.example.com/proxy.pac", "isn't a proxy's address"),
    ("http://proxy.example.com?x=1", "isn't a proxy's address"), ("http=10.0.0.1:80;https=10.0.0.1:81", "isn't a proxy's address"),
    ("a proxy", "isn't a proxy's address"),
])
def test_what_is_refused(typed, says) -> None:
    with pytest.raises(ValueError, match=says) as refused:
        network.checked_choice(typed)
    assert PASSWORD not in str(refused.value)


def test_an_address_is_needed() -> None:
    with pytest.raises(ValueError, match="isn't a proxy's address"):
        network.checked_address(" ")


@pytest.mark.parametrize("url, status", [(FAR, 407), (FAR, 502), (FAR, 403), ("http://10.0.0.1:8000/v1", 403), ("http://10.0.0.1:8000/v1", 502)])
def test_whose_proxy_it_is(proxy, monkeypatch, url, status) -> None:
    """The advice is about the system's proxy, or about the user's choice."""
    proxy.status = status
    chosen = _failed(_chosen(url, f"http://{proxy.place}"))
    assert chosen.kind == "ProxyFailed" and "You chose this proxy in Manage connections → More options." in chosen.message
    monkeypatch.setenv("all_proxy", f"http://{proxy.place}")
    system = _failed(_to(url))
    assert "choose “No proxy” in Manage connections → More options" in system.message and "You chose" not in system.message


def test_a_chosen_proxy_that_is_not_there() -> None:
    place = f"127.0.0.1:{_closed_port()}"
    message = _failed(_chosen(FAR, f"http://{place}")).message
    assert message.startswith(f"Can't reach the proxy {place}, which you chose for The server.") and message.endswith("Manage connections → More options.")


def _failed(connection: InferenceConnection):
    with pytest.raises(RequestFailed) as failed:
        InferenceClient().complete(connection, {"messages": []}, timeouts=(2, 2))
    return failed.value.failure


def test_the_settings_and_the_report(_qube_app) -> None:
    store = ConnectionStore()
    before = app_settings.get_inference_connections()
    try:
        saved = store.add(FAR, proxy=" proxy.example.com:3128 ")
        assert store.find(saved.id).proxy == "http://proxy.example.com:3128"
        report = connection_report(saved)
        assert "Proxy: one that the user chose" in report and "proxy.example.com" not in report
        assert "Proxy: none" in connection_report(store.update(saved.id, proxy="none"))
        with pytest.raises(ValueError, match="SOCKS"):
            store.update(saved.id, proxy="socks5://127.0.0.1:1080")
        assert "Proxy" not in connection_report(store.update(saved.id, proxy=""))
        assert "proxy" not in app_settings.get_inference_connections()[saved.id]
    finally:
        app_settings.set_inference_connections(before)
