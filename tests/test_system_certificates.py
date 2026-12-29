"""The system's certificates for all of Qube (external inference plan, C15d; CV79, CD30, CD64).

``inject_into_ssl`` changes the whole process, so what needs it runs in one of its own.
"""
from __future__ import annotations

import json
import os
import ssl
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import certifi
import pytest

from core import app_settings, system_certificates
from core.inference import certificates
from core.knowledge.discovery import ddg_http
from core.paths import user_data_root
from core.settings_store import get_settings_store
from tests.fixtures.made_up_ca import MadeUpCa

ROOT = Path(__file__).resolve().parents[1]
_NAMES = ("SSL_CERT_FILE", "SSL_CERT_DIR", "CURL_CA_BUNDLE", "REQUESTS_CA_BUNDLE")
CHILD = """
import json, os, ssl, sys
from core import app_settings, system_certificates
url, ca, wanted = sys.argv[1], sys.argv[2], sys.argv[3] == "on"
app_settings.get_use_system_certificates = lambda: wanted
before = ssl.SSLContext
system_certificates.apply()
from core.inference import certificates
certificates._system_list = lambda: [{"cafile": ca}]
import httpx, requests, urllib.request
from core.knowledge.discovery.ddg_http import _DdgBrowserSession
def by_curl():
    session = _DdgBrowserSession()
    session._ensure_session_locked()
    assert session._transport.startswith("curl_cffi:")
    return session._session.get(url, timeout=5)
found = {"changed": ssl.SSLContext is not before, "active": system_certificates.active}
def tries(name, ask):
    try:
        ask()
        found[name] = True
    except Exception as e:
        found[name] = False
        assert "ertificate" in str(e) + type(e).__name__, repr(e)
tries("web search", by_curl)
os.environ["SSL_CERT_FILE"] = ca  # what OpenSSL then takes for the system's list; web search would take it in any case
tries("requests", lambda: requests.get(url, timeout=5))
tries("httpx", lambda: httpx.get(url, timeout=5, verify=ssl.create_default_context(cafile=__import__("certifi").where())))
print(json.dumps(found))
"""


@pytest.fixture
def clean(monkeypatch):
    for name in _NAMES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(system_certificates, "active", False)
    monkeypatch.setattr(system_certificates, "_written", None)
    yield
    (user_data_root() / "tmp" / "web_search_certificates.pem").unlink(missing_ok=True)


@pytest.fixture
def ca(tmp_path) -> MadeUpCa:
    return MadeUpCa(tmp_path)


def _pem(ca: MadeUpCa) -> bytes:
    return system_certificates._in_file(ca.file)[0]


class _Page(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *_a) -> None:
        pass


@pytest.fixture
def url(ca):
    server = HTTPServer(("127.0.0.1", 0), _Page)
    server.socket = ca.server("localhost").wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"https://localhost:{server.server_port}/"
    server.shutdown()
    server.server_close()


def _child(code: str, *args: str) -> str:
    environment = {k: v for k, v in os.environ.items() if k not in _NAMES and not k.lower().endswith("_proxy")}
    ran = subprocess.run([sys.executable, "-c", code, *args], cwd=ROOT, env=environment, capture_output=True, text=True, timeout=60)
    assert ran.returncode == 0, ran.stderr[-2000:]
    return ran.stdout.strip().splitlines()[-1]


# ---------------------------------------------------------------- what trusts what


@pytest.mark.skipif(sys.platform != "linux", reason="Windows and macOS ask their own list, which a test must not change")
@pytest.mark.parametrize("wanted", [True, False])
def test_every_library_with_a_company_certificate(clean, ca, url, wanted) -> None:
    found = json.loads(_child(CHILD, url, ca.file, "on" if wanted else "off"))
    assert found == {"changed": wanted, "active": wanted, "web search": wanted, "requests": wanted, "httpx": wanted}


@pytest.mark.parametrize("wanted", ["on", "off"])
def test_nothing_is_changed_while_it_is_off(clean, wanted) -> None:
    code = ('import ssl, sys; from core import app_settings, system_certificates as s; app_settings.get_use_system_certificates = lambda: sys.argv[1] == "on"; '
            'before = ssl.SSLContext; s.apply(); print(ssl.SSLContext is not before, s.active, bool(s.web_search_list()))')
    assert _child(code, wanted) == ("False False False" if wanted == "off" else f"True True {system_certificates.COVERS_WEB_SEARCH}")


def test_it_comes_before_anything_opens_a_connection(clean) -> None:
    """``requests`` may make its context when it is imported."""
    code = ("import sys, qube_entry; from core import system_certificates as s\n"
            "def apply(): print(sorted({'requests', 'urllib3', 'httpx', 'curl_cffi', 'huggingface_hub'} & set(sys.modules))); sys.exit(0)\n"
            "def too_late(): print('too late'); sys.exit(0)  # and Qube itself must not start here\n"
            "import core.winget_validation as next_step; next_step.record_validation_entry = too_late\n"
            "s.apply = apply; qube_entry.run()")
    assert _child(code) == "[]"


def test_qube_starts_whatever_happens(clean, monkeypatch) -> None:
    def broken() -> bool:
        raise RuntimeError

    monkeypatch.setattr(app_settings, "get_use_system_certificates", broken)
    system_certificates.apply()
    assert not system_certificates.active


# ---------------------------------------------------------------- the file for web search


def test_the_file_has_the_systems_list_and_what_the_environment_names(clean, ca, tmp_path, monkeypatch) -> None:
    others = [MadeUpCa(folder) for folder in (tmp_path / "a", tmp_path / "b") if folder.mkdir() is None]
    listed = tmp_path / "list.pem"
    listed.write_bytes(b"# a remark: \xfcber\r\n" + _pem(ca).replace(b"\n", b"\r\n") + b"\r\n" + _pem(ca))
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(system_certificates, "COVERS_WEB_SEARCH", True)
    monkeypatch.setattr(system_certificates, "active", True)
    monkeypatch.setattr(certificates, "_system_list", lambda: [{"cafile": str(listed)}])
    monkeypatch.setenv("SSL_CERT_FILE", others[0].file)
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", others[1].file)
    path = Path(system_certificates.web_search_list())
    assert path.parent == user_data_root() / "tmp"  # no backup takes this folder
    assert path.read_bytes() == b"\n".join([_pem(ca), *map(_pem, others)]) + b"\n" and len(list(path.parent.glob("certificates-*"))) == 0
    monkeypatch.setattr(certificates, "_system_list", lambda: pytest.fail("read again"))
    assert system_certificates.web_search_list() == str(path)
    path.unlink()  # somebody tidied up
    monkeypatch.setattr(certificates, "_system_list", lambda: [{"cafile": ca.file}])
    assert system_certificates.web_search_list() == str(path) and path.is_file()


def test_a_folder_of_certificates(clean, ca, tmp_path, monkeypatch) -> None:
    folder = tmp_path / "certs"
    folder.mkdir()
    (folder / "0a1b2c3d.0").write_bytes(_pem(ca))
    monkeypatch.setattr(certificates, "_system_list", lambda: [{"capath": str(folder)}])
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "gone.pem"))  # and one that isn't there stops nothing
    assert list(system_certificates._for_linux()) == [_pem(ca)]


def test_without_a_list_web_search_goes_on_as_before(clean, monkeypatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(system_certificates, "COVERS_WEB_SEARCH", True)
    monkeypatch.setattr(certificates, "_system_list", lambda: [])
    assert system_certificates.web_search_list() == "", "off"
    monkeypatch.setattr(system_certificates, "active", True)
    assert system_certificates.web_search_list() == "" and system_certificates._written is None
    monkeypatch.setattr(system_certificates, "COVERS_WEB_SEARCH", False)
    monkeypatch.setattr(system_certificates, "_for_linux", lambda: pytest.fail("macOS has none"))
    assert system_certificates.web_search_list() == ""


def test_what_windows_trusts(clean, tmp_path, monkeypatch) -> None:
    ders = []
    for name in "abcde":
        (tmp_path / name).mkdir()
        ders.append(ssl.PEM_cert_to_DER_cert(_pem(MadeUpCa(tmp_path / name)).decode()))
    every, servers, mail, bad, other = ders
    public = [ssl.PEM_cert_to_DER_cert(p.decode()) for p in system_certificates._in_file(certifi.where())]
    stores = {
        "ROOT": [(every, "x509_asn", True), (servers, "x509_asn", {"1.3.6.1.5.5.7.3.1"}), (mail, "x509_asn", {"1.3.6.1.5.5.7.3.4"}), (bad, "x509_asn", True),
                 (other, "pkcs_7_asn", True)],
        "Disallowed": [(bad, "x509_asn", True), (public[0], "x509_asn", True)],
    }
    monkeypatch.setattr(ssl, "enum_certificates", stores.__getitem__, raising=False)
    found = [ssl.PEM_cert_to_DER_cert(p.decode()) for p in system_certificates._for_windows()]
    assert found == [every, servers, *public[1:]]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows' own list")
def test_the_real_windows_list(clean, monkeypatch) -> None:
    monkeypatch.setattr(system_certificates, "active", True)
    path = system_certificates.web_search_list()
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.load_verify_locations(cafile=path)
    assert len(context.get_ca_certs()) > 100


@pytest.mark.parametrize("listed", ["", "/a/list.pem"])
def test_web_search_gets_the_file(clean, monkeypatch, listed) -> None:
    requests = pytest.importorskip("curl_cffi.requests")
    made = []
    monkeypatch.setattr(requests, "Session", lambda **options: made.append(options))
    monkeypatch.setattr(ddg_http, "web_search_list", lambda: listed)
    ddg_http._DdgBrowserSession()._ensure_session_locked()
    assert made == [{"impersonate": ddg_http._impersonate_target()} | ({"verify": listed} if listed else {})]


# ---------------------------------------------------------------- the setting


@pytest.mark.parametrize(("saved", "wanted"), [(None, False), (True, True), (False, False), ("yes", False), (1, False)])
def test_only_a_clear_yes_counts(clean, monkeypatch, saved, wanted) -> None:
    monkeypatch.setattr(app_settings, "_store", lambda: type("S", (), {"get": staticmethod(lambda _k, d: d if saved is None else saved)}))
    assert app_settings.get_use_system_certificates() is wanted


@pytest.mark.ui
def test_the_switch_and_its_text(_qube_app, clean, monkeypatch) -> None:
    from types import SimpleNamespace

    from PyQt6.QtWidgets import QWidget

    from ui.views.settings.handlers.persistence import PersistenceHandlersMixin
    from ui.views.settings.sections import advanced

    monkeypatch.setattr(system_certificates, "COVERS_WEB_SEARCH", True)
    asked, answers, restarts = [], [False, True], []

    def ask(_window, _title, message, *_a, **texts):
        asked.append(message)
        assert (texts["confirm_text"], texts["cancel_text"]) == ("RESTART NOW", "LATER")
        return SimpleNamespace(exec=lambda: answers.pop(0))

    monkeypatch.setattr("ui.views.settings.handlers.persistence.PrestigeDialog", ask)
    window = SimpleNamespace(request_application_restart=lambda: restarts.append(1))
    host = SimpleNamespace(_on_open_settings_json_clicked=lambda: None, window=lambda: window)
    host._on_restart_clicked = lambda: PersistenceHandlersMixin._on_restart_clicked(host)
    host._on_system_certificates_toggled = lambda on: PersistenceHandlersMixin._on_system_certificates_toggled(host, on)
    try:
        page = advanced.build_section(host, is_dark=True)
        assert isinstance(page, QWidget) and not host.system_certificates_toggle.isChecked()
        assert "web search then trust" in host.system_certificates_hint.text() and host.system_certificates_restart.isHidden()
        host.system_certificates_toggle.setChecked(True)
        card = host.system_certificates_restart
        assert app_settings.get_use_system_certificates() and not card.isHidden() and card.text() == "This is still off. Restart Qube to turn it on."
        assert len(asked) == 1 and "after a restart" in asked[0] and restarts == [], "later"
        host.system_certificates_restart_btn.click()
        assert restarts == [1]
        host.system_certificates_toggle.setChecked(False)
        assert card.isHidden() and len(asked) == 1, "as it was: nothing to restart for"
        host.system_certificates_toggle.setChecked(True)
        assert len(asked) == 2 and restarts == [1, 1]
        answers.append(False)
        monkeypatch.setattr(system_certificates, "active", True)
        advanced.sync_system_certificates(host)
        assert card.isHidden()
        host.system_certificates_toggle.setChecked(False)
        assert card.text() == "This is still on. Restart Qube to turn it off." and not card.isHidden() and "until a restart" in asked[2]
        app_settings.set_use_system_certificates(True)  # in the settings file, for example
        advanced.sync_system_certificates(host)
        assert host.system_certificates_toggle.isChecked() and card.isHidden() and len(asked) == 3
        monkeypatch.setattr(system_certificates, "COVERS_WEB_SEARCH", False)
        assert "On macOS, web search isn't covered." in advanced.system_certificates_text()
    finally:
        get_settings_store().remove(app_settings.KEY_USE_SYSTEM_CERTIFICATES)
