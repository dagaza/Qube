"""Whose word counts for a server's certificate (external inference plan, C15b, CD61). All certificates are made up."""
from __future__ import annotations

import os
import shutil
import socket
import ssl
import sys
from dataclasses import replace

import httpx
import pytest
import truststore

from core import app_settings
from core.inference import certificates, locality
from core.inference.client import InferenceClient
from core.inference.connection_check import run_connection_test
from core.inference.connections import ConnectionStore, InferenceConnection
from core.inference.errors import RequestFailed
from core.inference.report import connection_report
from core.inference.sse import Content
from core.inference.transport import _new_client
from core.settings_store import get_settings_store
from tests.fixtures.fake_inference_server import FakeInferenceServer, finish, model_list, stream, text
from tests.fixtures.made_up_ca import NAME, MadeUpCa

BY_THE_SYSTEM = sys.platform in ("win32", "darwin")
only_openssl = pytest.mark.skipif(BY_THE_SYSTEM, reason="the system has the list, not OpenSSL")


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    for name in ("SSL_CERT_FILE", "SSL_CERT_DIR", *(f"{p}_proxy" for p in ("http", "https", "all", "no"))):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setattr("core.inference.network.getproxies", dict)
    monkeypatch.setattr("core.inference.client._WAITS_S", (0.0, 0.0))
    monkeypatch.setattr(locality, "_known", {})
    real = socket.getaddrinfo  # the made-up names are this computer
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, *a, **kw: real("127.0.0.1" if str(host).endswith(".test") else host, *a, **kw))


@pytest.fixture
def ca(tmp_path) -> MadeUpCa:
    return MadeUpCa(tmp_path / "ca")


@pytest.fixture
def served():
    """Start a server that speaks https:// with the given certificate; gives the server."""
    running = []

    def start(certificate: ssl.SSLContext) -> FakeInferenceServer:
        fake = FakeInferenceServer()
        fake._server.handle_error = lambda *_: None  # a refused handshake is what the test is about
        fake._server.socket = certificate.wrap_socket(fake._server.socket, server_side=True)
        fake.__enter__()
        running.append(fake)
        fake.pages["/v1/models"] = model_list("m", owned_by="vllm")
        fake.reply = stream(text("OK"), finish())
        return fake

    yield start
    for fake in running:
        fake.__exit__(None, None, None)


def _to(server: FakeInferenceServer, ca_file: str = "", name: str = NAME, id_: str = "x") -> InferenceConnection:
    port = server.base_url.rsplit(":", 1)[1]
    return InferenceConnection(id_, "My server", "openai", f"https://{name}:{port}", "m", ca_file=ca_file)


def _ask(connection: InferenceConnection, client: InferenceClient | None = None) -> str:
    events = (client or InferenceClient()).stream_chat(connection, {"messages": [], "stream": True}, timeouts=(5.0, 5.0)).events(lambda: False)
    return "".join(e.text for e in events if isinstance(e, Content))


def _refused(connection: InferenceConnection, client: InferenceClient | None = None):
    with pytest.raises(RequestFailed) as failed:
        _ask(connection, client)
    return failed.value.failure


# ---------------------------------------------------------------- who is trusted


def test_nobody_vouches_for_it(ca, served) -> None:
    server = served(ca.server())
    failure = _refused(_to(server))
    assert failure.kind == "TlsUntrusted" and not server.requests
    assert "its issuer isn't among those that this computer trusts. If" in failure.message and "root certificate" in failure.message


def test_the_connections_file_counts(ca, served) -> None:
    assert _ask(_to(served(ca.server()), ca.file)) == "OK"


def test_a_file_counts_for_its_own_connection_only(ca, served) -> None:
    server, client = served(ca.server()), InferenceClient()
    assert _ask(_to(server, ca.file), client) == "OK"
    assert _refused(_to(server, id_="y"), client).kind == "TlsUntrusted"
    assert _ask(_to(server, ca.file), client) == "OK"


def test_a_file_of_another_authority(ca, served, tmp_path) -> None:
    failure = _refused(_to(served(ca.server()), MadeUpCa(tmp_path / "other", "Another made-up authority").file))
    assert failure.kind == "TlsUntrusted"
    assert ("Its issuer may be unknown here" if sys.platform == "win32" else "trusts, nor in the certificate file.") in failure.message


@pytest.mark.parametrize("bundle", ["two in one file", "text around it"])
def test_what_a_file_may_hold(ca, served, tmp_path, bundle) -> None:
    file = tmp_path / "Grüße an alle.pem"
    other = MadeUpCa(tmp_path / "other", "Another made-up authority").pem
    file.write_bytes(other + ca.pem if bundle == "two in one file" else "Für alle Server\r\n".encode() + ca.pem.replace(b"\n", b"\r\n"))
    assert _ask(_to(served(ca.server()), str(file))) == "OK"


@pytest.mark.parametrize("variable", ["SSL_CERT_FILE", "SSL_CERT_DIR"])
def test_the_environment_counts(ca, served, tmp_path, monkeypatch, variable) -> None:
    server = served(ca.server())
    folder = tmp_path / "certs"
    folder.mkdir()
    shutil.copy(ca.file, folder / "0123abcd.0")
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv(variable, ca.file if variable == "SSL_CERT_FILE" else os.pathsep.join((str(empty), str(folder))))
    assert _ask(_to(server)) == "OK"


@pytest.mark.parametrize("variable", ["SSL_CERT_FILE", "SSL_CERT_DIR"])
@only_openssl
def test_the_environment_counts_beside_the_systems_list(ca, served, tmp_path, monkeypatch, variable) -> None:
    server = served(ca.server())
    monkeypatch.setattr(certificates, "_system_list", lambda: [{"cafile": ca.file}])
    other = MadeUpCa(tmp_path / "other", "Another made-up authority").file
    shutil.copy(other, tmp_path / "other" / "0123abcd.0")
    monkeypatch.setenv(variable, other if variable == "SSL_CERT_FILE" else str(tmp_path / "other"))
    assert _ask(_to(server)) == "OK"


@pytest.mark.parametrize("named", ["nowhere.pem", "text.pem"])
def test_a_variable_that_leads_nowhere_is_left_out(ca, served, tmp_path, monkeypatch, caplog, named) -> None:
    """It was an error that nobody caught. Another program may need the variable."""
    (tmp_path / "text.pem").write_text("hello")
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / named))
    assert _ask(_to(served(ca.server()), ca.file)) == "OK"
    assert "SSL_CERT_FILE" in caplog.text and str(tmp_path) not in caplog.text


def test_the_system_is_asked() -> None:
    assert type(certificates.context()) is truststore.SSLContext


@only_openssl
def test_where_the_systems_list_is(monkeypatch, tmp_path, ca) -> None:
    def openssl_looks_in(file, folder) -> None:
        paths = ssl.DefaultVerifyPaths(None, None, "SSL_CERT_FILE", str(file), "SSL_CERT_DIR", str(folder))
        monkeypatch.setattr(ssl, "get_default_verify_paths", lambda: paths)

    folder = tmp_path / "certs"
    folder.mkdir()
    monkeypatch.setattr(certificates, "_LISTS", (str(tmp_path / "none"), ca.file, "/etc/hosts"))
    openssl_looks_in(tmp_path / "none", folder)  # an empty folder is no list
    assert certificates._system_list() == [{"cafile": ca.file}]
    shutil.copy(ca.file, folder / "0123abcd.0")
    assert certificates._system_list() == [{"capath": str(folder)}]
    openssl_looks_in(ca.file, folder)
    assert certificates._system_list() == [{"cafile": ca.file}, {"capath": str(folder)}]


# ---------------------------------------------------------------- when nothing has to be checked


@pytest.mark.parametrize("url, proxy, checks", [
    ("http://127.0.0.1:8080/v1", None, False), ("http://models.example.test/v1", None, False), ("http://models.example.test/v1", "http://10.0.0.1:3128", False),
    ("https://models.example.test/v1", None, True), ("HTTPS://models.example.test/v1", None, True), ("https://127.0.0.1:8080/v1", None, True),
    ("http://models.example.test/v1", "https://10.0.0.1:3128", True),
])
def test_the_list_is_only_there_for_encryption(monkeypatch, url, proxy, checks) -> None:
    made, real = [], certificates.context
    monkeypatch.setattr(certificates, "context", lambda *a: made.append(a) or real(*a))
    _new_client(InferenceConnection("x", "My server", "openai", url), proxy).close()
    assert made == ([("",)] if checks else [])


def test_a_proxy_with_encryption_is_checked_like_the_server(ca, served) -> None:
    """``httpx`` would take certifi's list for it."""
    port = served(ca.server()).base_url.split(":")[2].split("/")[0]
    connection = InferenceConnection("x", "My server", "openai", "http://elsewhere.example.test/v1", ca_file=ca.file)
    with _new_client(connection, f"https://{NAME}:{port}") as http:
        assert http.get(connection.base_url).status_code == 404  # it is no proxy, but it was trusted and has answered
    with _new_client(replace(connection, ca_file=""), f"https://{NAME}:{port}") as http, pytest.raises(httpx.ConnectError, match="(?i)certificate"):
        http.get(connection.base_url)


# ---------------------------------------------------------------- why one is refused


@pytest.mark.parametrize("certificate, says", [
    ({"name": "another.example.test"}, "it was issued for another address"), ({"days": (-30, -2)}, "it has expired, or isn't valid yet"),
    ({"days": (2, 30)}, "it has expired, or isn't valid yet"),
])
def test_why(ca, served, certificate, says) -> None:
    failure = _refused(_to(served(ca.server(**certificate)), ca.file))
    assert failure.kind == "TlsUntrusted" and f"({NAME}:" in failure.message
    assert ("Its issuer may be unknown here" if sys.platform == "win32" else says) in failure.message


@pytest.mark.parametrize("code, reason", [
    (18, "issuer"), (19, "issuer"), (20, "issuer"), (62, "name"), (64, "name"), (9, "date"), (10, "date"), (23, ""), (None, ""),
    (0x800B0109, "issuer"), (0x800B010A, "issuer"), (0x800B0112, "issuer"), (0x800B010F, "name"), (0x800B0101, "date"), (0x800B010C, ""),
    (-67843, "issuer"), (-25318, "issuer"), (-67602, "name"), (-67818, "date"), (-67819, "date"), (-67820, ""),
])
def test_every_systems_numbers(monkeypatch, code, reason) -> None:
    monkeypatch.setattr(certificates, "_system_list", lambda: [{"cafile": "there"}])
    error = ssl.SSLCertVerificationError("no")
    if code is not None:
        error.verify_code = code
    assert certificates.why_refused(error, "") == reason


def test_windows_doesnt_say_what_was_wrong_with_the_files(monkeypatch) -> None:
    """truststore raises what the system's list said, also for a certificate of the file's authority that has expired."""
    monkeypatch.setattr(certificates.sys, "platform", "win32")
    monkeypatch.setattr(certificates, "_BY_THE_SYSTEM", True)
    issuer, date = ssl.SSLCertVerificationError("no"), ssl.SSLCertVerificationError("no")
    issuer.verify_code, date.verify_code = 0x800B0109, 0x800B0101
    assert certificates.why_refused(issuer, "") == "issuer" and certificates.why_refused(issuer, "C:/ca.pem") == ""
    assert certificates.why_refused(date, "C:/ca.pem") == "date"
    monkeypatch.setattr(certificates, "_from_the_environment", lambda: ["C:/ca.pem"])
    assert certificates.why_refused(issuer, "") == ""


@only_openssl
def test_a_system_without_a_list(ca, served, monkeypatch) -> None:
    server = served(ca.server())
    monkeypatch.setattr(certificates, "_system_list", list)
    assert "no list of trusted authorities" in _refused(_to(server)).message


# ---------------------------------------------------------------- a file that can't be used


BAD = {
    "gone": (None, "isn't there any more"), "text": (b"hello", "There is no certificate"), "empty": (b"", "There is no certificate"),
    "binary": ("der", "binary format (DER or PKCS)"), "damaged": (b"-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n", "can't read a certificate"),
    "a folder": ("dir", "This is a folder"),
}


def _bad_file(kind: str, ca: MadeUpCa, folder) -> str:
    path, data = folder / "bad.pem", BAD[kind][0]
    if data == "dir":
        path.mkdir()
    elif data is not None:
        path.write_bytes(ca.der if data == "der" else data)
    return str(path)


@pytest.mark.parametrize("kind", BAD)
def test_a_bad_file_is_said_before_anything_is_sent(ca, served, tmp_path, kind) -> None:
    server, path = served(ca.server()), _bad_file(kind, ca, tmp_path)
    with pytest.raises(certificates.FileUnusable, match=BAD[kind][1].replace("(", r"\(").replace(")", r"\)")):
        certificates.checked(path)
    failure = _refused(_to(server, path))
    assert failure.kind == "CaFileUnusable" and not server.requests and not server.page_requests
    assert BAD[kind][1] in failure.message and "My server" in failure.message and str(tmp_path) not in failure.message


def test_a_key_is_no_certificate(tmp_path, ca) -> None:
    ca.server()
    data = (tmp_path / "ca" / "server.pem").read_bytes()
    key = tmp_path / "key.pem"
    key.write_bytes(data[data.index(b"-----BEGIN PRIVATE KEY"):])
    with pytest.raises(certificates.FileUnusable, match="only a key"):
        certificates.checked(str(key))


def test_the_path_as_it_is_typed(ca, monkeypatch, tmp_path) -> None:
    assert certificates.checked("  ") == "" and certificates.checked(f' "{ca.file}" ') == ca.file
    with pytest.raises(certificates.FileUnusable, match="whole path"):
        certificates.checked("ca.pem")
    monkeypatch.setenv("HOME", str(tmp_path / "ca"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "ca"))
    assert certificates.checked("~/ca.pem") == "~/ca.pem"


def test_a_renewed_file_counts_at_once(ca, served, tmp_path) -> None:
    file, client = tmp_path / "file.pem", InferenceClient()
    file.write_bytes(MadeUpCa(tmp_path / "other", "The authority before this one").pem)
    connection = _to(served(ca.server()), str(file))
    assert _refused(connection, client).kind == "TlsUntrusted"
    file.write_bytes(ca.pem)
    assert _ask(connection, client) == "OK"
    first = client._transport._clients["x"]
    assert _ask(connection, client) == "OK" and client._transport._clients["x"] is first
    file.unlink()
    assert _refused(connection, client).kind == "CaFileUnusable"
    file.write_bytes(ca.pem)
    assert _ask(connection, client) == "OK"


# ---------------------------------------------------------------- settings, test and report


@pytest.fixture
def store():
    keys = (app_settings.KEY_INFERENCE_CONNECTIONS, app_settings.KEY_INFERENCE_ACTIVE_CONNECTION_ID, app_settings.KEY_INFERENCE_CONSENTS)
    for name in keys:
        get_settings_store().remove(name)
    yield ConnectionStore()
    for name in keys:
        get_settings_store().remove(name)


def test_the_settings_keep_the_file(store) -> None:
    saved = store.add("https://models.example.test/v1", ca_file=" /somewhere/ca.pem ")
    assert store.find(saved.id).ca_file == "/somewhere/ca.pem"  # also when it isn't there now
    assert store.update(saved.id, label="Another name").ca_file == "/somewhere/ca.pem"
    assert store.update(saved.id, ca_file="").ca_file == ""
    assert "ca_file" not in app_settings.get_inference_connections()[saved.id]


def test_the_connection_test(ca, served, tmp_path) -> None:
    server = served(ca.server())
    assert run_connection_test(_to(server, ca.file)).works
    for connection, kind in ((_to(server), "TlsUntrusted"), (_to(server, str(tmp_path / "none.pem")), "CaFileUnusable")):
        step = run_connection_test(connection).steps["reach"]
        assert step.state == "failed" and step.reason.startswith(kind)


def test_the_report_doesnt_name_the_file(ca, store) -> None:
    connection = InferenceConnection("x", "My server", "openai", "https://models.example.test/v1", ca_file=ca.file)
    report = connection_report(connection)
    assert "Certificates: the system's, and a file" in report and ca.file not in report
    assert "Certificates" not in connection_report(InferenceConnection("x", "My server", "openai", "https://models.example.test/v1"))
