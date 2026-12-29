"""Which addresses an organisation allows (external inference plan, C22c; CD75, CD80, CV103, CV104)."""
from __future__ import annotations

import logging
import threading
from typing import Any

import httpx
import pytest

import ui.views.settings.connection_dialog as dialog_module
from core import app_settings, policy
from core.inference import connections, consent, discovery, locality
from core.inference.client import InferenceClient
from core.inference.connection_check import run_connection_test
from core.inference.connections import LMSTUDIO_ID, OLLAMA_ID, AddressRefused, ConnectionStore, InferenceConnection, clean_address
from core.inference.errors import RequestFailed
from core.inference.locality import Locality, check_url
from core.inference.report import connection_report
from core.policy import restrictions
from core.policy.addresses import checked_rule, fits, has_dots, plain_host
from core.policy.document import check
from tests.fixtures.fake_inference_server import FakeInferenceServer
from tests.fixtures.made_up_policy import use_policy
from tests.test_inference_provider_choice import _bench, _start, app, bench, open_ports  # noqa: F401 - fixtures
from tests.test_policy_restrictions import GPU, ID, NOT_ENFORCED, open_panel, saved, team  # noqa: F401 - fixtures
from ui.views.settings.connection_dialog import ConnectionDialog
from ui.views.settings.external_model_row import NO_SERVER
from ui.views.settings.handlers.ai_models import NONE_ALLOWED, provider_choices
from ui.views.settings.policy_notice import policy_text

TIMEOUTS = (5.0, 5.0)
NONE = "None of the connections here is allowed. Ask whoever looks after your computer."
RULE = "https://llm.example.com/v1"


# ---------------------------------------------------------------- rules


FITS = [
    (RULE, "https://llm.example.com/v1"), (RULE, "https://LLM.Example.com/v1"), (RULE, "https://llm.example.com:443/v1"), (RULE, "https://llm.example.com./v1"),
    (RULE, "https://llm.example.com/v1/team-a"), (RULE + "/", "https://llm.example.com/v1"), ("HTTPS://LLM.EXAMPLE.COM.:443/v1", "https://llm.example.com/v1"),
    ("https://llm.example.com", "https://llm.example.com/v1"), ("https://llm.example.com/", "https://llm.example.com/any/v1"),
    ("https://llm.example.com:8443", "https://llm.example.com:8443/v1"), ("https://llm.example.com:*", "https://llm.example.com:8443/v1"),
    ("https://llm.example.com:*", "https://llm.example.com/v1"), ("http://127.0.0.1:*", "http://127.0.0.1:1234/v1"), ("http://a.example.com:80", "http://a.example.com/v1"),
    ("https://*.example.com", "https://llm.example.com/v1"), ("https://*.example.com", "https://a.b.example.com/v1"), ("https://*.example.com:*/v1", "https://a.example.com:1/v1/x"),
    ("https://[2001:db8::1]:8000/v1", "https://[2001:0db8:0:0::1]:8000/v1"), ("https://[2001:DB8:0::1]", "https://[2001:db8::1]/v1"),
    ("https://xn--bcher-kva.example", "https://bücher.example/v1"), ("https://gpu_1", "https://gpu_1/v1"),
]
NOT = [
    (RULE, "http://llm.example.com/v1"), (RULE, "https://llm.example.com:8443/v1"), (RULE, "https://llm.example.com/v2"), (RULE, "https://llm.example.com/v10"),
    (RULE, "https://llm.example.com"), (RULE, "https://llm.example.com//v1"), (RULE, "https://llm.example.com/V1"), (RULE, "https://llm.example.com/x/v1"),
    (RULE, "https://llm.example.com.evil.example/v1"), (RULE, "https://notllm.example.com/v1"), (RULE, "https://evil.example/llm.example.com/v1"),
    (RULE, "https://llm.example.com@evil.example/v1"), (RULE, "https://a@llm.example.com/v1"), (RULE, "https://llm.example.com/v1?x=1"), (RULE, "https://llm.example.com/v1#x"),
    (RULE, "https://llm.example.com/v1/../v2"), (RULE, "https://llm.example.com/v1/%2e%2e/v2"), (RULE, "https://llm.example.com/v1%2f..%2fv2"),
    (RULE, "https://llm.example.com:99999/v1"), (RULE, "https://[::1/v1"), (RULE, "ftp://llm.example.com/v1"), (RULE, "nonsense"), (RULE, ""),
    ("https://*.example.com", "https://example.com/v1"), ("https://*.example.com", "https://notexample.com/v1"), ("https://*.example.com", "https://example.com.evil.example/v1"),
    ("https://*.example.com", "https://evil.example%2f.example.com/v1"), ("https://*.example.com", "https://.example.com/v1"), ("https://*.example.com", "https://a..example.com/v1"),
    ("http://127.0.0.1:*", "http://127.0.0.1.evil.example/v1"), ("http://127.0.0.1:*", "http://127.0.0.2:1234/v1"), ("http://localhost:*", "http://127.0.0.1:1234/v1"),
    ("https://llm.example.com/team-a", "https://llm.example.com/team-ab/v1"), ("https://llm.example.com/team-a", "https://llm.example.com/team%2da/v1"),
    ("https://example.com", "https://ex\u00adample.com/v1/x\u2024"), ("https://xn--bcher-kva.example", "https://b\u0000cher.example/v1"),
]


@pytest.mark.parametrize(("rule", "url"), FITS)
def test_an_address_that_fits(rule: str, url: str) -> None:
    assert checked_rule(rule) == rule and fits(rule, url)


@pytest.mark.parametrize(("rule", "url"), NOT)
def test_an_address_that_does_not(rule: str, url: str) -> None:
    assert checked_rule(rule) == rule and not fits(rule, url)


@pytest.mark.parametrize(("rule", "url"), FITS)
def test_the_request_goes_where_the_rule_was_asked_about(rule: str, url: str) -> None:
    """What ``httpx`` makes of the address is what was compared."""
    asked = httpx.URL(clean_address(url))
    assert plain_host(asked.raw_host.decode()) and fits(rule, f"{asked.scheme}://{asked.netloc.decode()}{asked.raw_path.decode()}")


@pytest.mark.parametrize("rule", [
    "llm.example.com", "https://", "https:///v1", "ftp://llm.example.com", "*://llm.example.com", "https://*", "https://*/v1", "https://*:443", "https://llm.*.com",
    "https://llm*.example.com", "https://*llm.example.com", "https://*.*.example.com", "https://llm.example.com:80*", "https://llm.example.com:", "https://llm.example.com:0",
    "https://llm.example.com:65536", "https://llm.example.com/v1/*", "https://me@llm.example.com", "https://me:x@llm.example.com", "https://llm.example.com/v1?a=b",
    "https://llm.example.com/v1#a", "https://llm.example.com/a/../b", "https://llm.example.com/%2E%2e/b", "https://llm.example.com/a b", "https://llm.example.com\\v1",
    "https://a..example.com", "https://-.example.com", "https://*.10.0.0.1", "https://*.[::1]", "https://[::1", "https://[1.2.3.4.5]", "https://bücher.example",
    "https://llm.example.com\n", " https://llm.example.com",
])
def test_what_can_not_be_read_exactly_makes_the_policy_unusable(rule: str) -> None:
    with pytest.raises(ValueError) as wrong:
        checked_rule(rule)
    assert rule.strip() not in str(wrong.value).replace("https://llm.example.com/v1", "")
    if rule == rule.strip():  # around a value of the document it doesn't matter
        found = check({"schema": "qube.policy/1", "inference": {"allowed_base_urls": [RULE, rule]}})
        assert found.policy.allowed_base_urls is None and found.problems[0].startswith("inference.allowed_base_urls[1]: ")


@pytest.mark.parametrize(("path", "dots"), [
    ("/a/../b", True), ("/..", True), ("/a/.", True), ("/a/%2e%2e/b", True), ("/a/.%2E/b", True), ("/%252e%252e/b", True), ("/a%2f..%2fb", True), ("/a/..;x/b", True),
    ("/a%5c..%5cb", True), ("/a/.. /b", True), ("/v1", False), ("", False), ("/v1.5/a..b/.x/x.", False), ("/...", False), ("/%", False),
])
def test_dots_in_a_path(path: str, dots: bool) -> None:
    assert has_dots(path) is dots


@pytest.mark.parametrize("url", ["https://gw.example.com/team-a/../team-b/v1", "https://gw.example.com/a/%2e%2E/v1", "https://gw.example.com/./v1", "http://127.0.0.1:1/.."])
def test_nobody_can_save_an_address_with_dots(url: str) -> None:
    with pytest.raises(AddressRefused, match="No part of the address's path"):
        clean_address(url)


# ---------------------------------------------------------------- what may be used


@pytest.fixture
def places(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    """Names and where they lead. No test looks one up."""
    names = {"near.example.com": "10.0.0.5", "far.example.com": "8.8.8.8", "here.example.com": "127.0.0.1"}
    monkeypatch.setattr(locality, "_addresses", lambda host: [names[host]] if host in names else [])
    monkeypatch.setattr(locality, "_known", {})
    return names


def _ids() -> list[str]:
    return [c.id for c in ConnectionStore().all()]


def test_only_what_fits_can_be_chosen(saved: Any, team: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    store = ConnectionStore()
    good, bad = store.add("https://a.example.net/v1", label="A"), store.add("https://b.example.net/v1", label="B")
    store.set_active(bad.id)
    kept = app_settings.get_inference_connections()
    use_policy(monkeypatch, GPU, allowed_base_urls=["https://gpu.example.com", "https://a.example.net", "http://127.0.0.1:11434"])
    assert _ids() == [ID, OLLAMA_ID, good.id] and [i for _label, i in provider_choices()] == _ids()
    assert store.active().is_none, "no other one gets the chats unasked"
    with pytest.raises(KeyError):
        store.set_active(bad.id)
    for change in (lambda: store.add("https://c.example.net"), lambda: store.update(good.id, base_url="https://c.example.net")):
        with pytest.raises(AddressRefused, match="Example Ltd doesn't allow this address."):
            change()
    assert store.update(good.id, label="A2").label == "A2" and app_settings.get_inference_connections().keys() == kept.keys()
    team(False)
    assert store.active().id == bad.id and _ids() == [ID, LMSTUDIO_ID, OLLAMA_ID, good.id, bad.id]


def test_the_default_has_to_fit_too(saved: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    use_policy(monkeypatch, GPU, default_connection="gpu", allowed_base_urls=[RULE])
    assert ConnectionStore().active().is_none and _ids() == []
    assert restrictions.why_not(own=False, url=GPU["base_url"]) == f"Example Ltd doesn't allow this server's address. {NONE}"


@pytest.mark.parametrize(("rules", "answering", "chosen"), [
    (["http://127.0.0.1:11434"], {1234, 11434}, OLLAMA_ID), (["http://127.0.0.1:11434"], set(), OLLAMA_ID), (["http://127.0.0.1:*"], {11434}, OLLAMA_ID), ([], {1234}, ""),
])
def test_the_first_switch_to_a_server(saved: Any, monkeypatch: pytest.MonkeyPatch, rules: list, answering: set, chosen: str) -> None:  # noqa: F811
    monkeypatch.setattr(connections, "is_port_open", answering.__contains__)
    use_policy(monkeypatch, allowed_base_urls=rules)
    ConnectionStore().choose_if_none()
    assert app_settings.get_inference_active_connection_id() == chosen


# ---------------------------------------------------------------- every kind of request


def _asks(connection: InferenceConnection) -> list[Any]:
    client, body = InferenceClient(), {"messages": [], "stream": True}
    return [
        lambda: client.may_ask(connection), lambda: list(client.stream_chat(connection, body, timeouts=TIMEOUTS).events(lambda: False)),
        lambda: client.complete(connection, {"messages": []}, timeouts=TIMEOUTS), lambda: client.complete(connection, {"messages": []}, timeouts=TIMEOUTS, user_data=False),
        lambda: client.get_json(connection, connection.server_url + "/props", timeouts=TIMEOUTS, user_data=False),
        lambda: discovery.list_models(connection), lambda: discovery.identify(connection),
    ]


@pytest.mark.parametrize("connection_id", ["managed:x", LMSTUDIO_ID, "somebody's-own", "test:x"])
def test_no_request_reaches_a_server_that_is_not_allowed(saved: Any, team: Any, monkeypatch: pytest.MonkeyPatch, connection_id: str) -> None:  # noqa: F811
    with FakeInferenceServer() as server:
        held = InferenceConnection(connection_id, "Held", "lmstudio", server.base_url, "m")
        use_policy(monkeypatch, allowed_base_urls=["http://127.0.0.1:1", "http://localhost:*", "https://127.0.0.1:*"])
        for ask in _asks(held):
            with pytest.raises(RequestFailed) as failed:
                ask()
            assert failed.value.failure.kind == "NotAllowed" and failed.value.failure.message == f"Nothing was sent to Held. Example Ltd doesn't allow this server's address. {NONE}"
        discovery.what_is_loaded(held)
        steps: list[Any] = []
        assert not run_connection_test(held, steps.append, lambda: False).works
        assert [(s.name, s.text) for s in steps if s.state == "failed"] == [("address", f"Example Ltd doesn't allow this server's address. {NONE}")]
        assert server.connections == 0, "not even a page was asked for"
        use_policy(monkeypatch, allowed_base_urls=[server.base_url])  # its pages beside /v1 are the same server
        InferenceClient().may_ask(held)
        discovery.list_models(held)
        discovery.what_is_loaded(held)
        assert len(server.page_requests) >= 2
        team(False)
        use_policy(monkeypatch, allowed_base_urls=[])
        InferenceClient().may_ask(held)


# ---------------------------------------------------------------- encryption


@pytest.mark.parametrize(("host", "plain", "strict"), [
    ("far.example.com", True, True), ("near.example.com", False, True), ("here.example.com", None, None), ("127.0.0.1", None, None), ("10.0.0.5", False, True),
])
def test_every_other_computer_needs_encryption(
    saved: Any, team: Any, places: dict, monkeypatch: pytest.MonkeyPatch, host: str, plain: Any, strict: Any,  # noqa: F811
) -> None:
    """None: nothing against it. False: a warning. True: refused."""
    def says() -> Any:
        assert check_url(f"https://{host}/v1") is None
        problem = check_url(f"http://{host}:8000/v1")
        return problem and problem.refused

    assert says() is plain
    use_policy(monkeypatch, require_tls=True, allow_http_hosts=[host])
    assert says() is strict
    if strict:
        assert "Example Ltd allows only addresses that start with https://." in check_url(f"http://{host}/v1").message
        with pytest.raises(RequestFailed) as failed:
            InferenceClient().may_ask(InferenceConnection("x", "X", "auto", f"http://{host}/v1"))
        assert failed.value.failure.kind == "NotEncrypted"
    team(False)
    use_policy(monkeypatch, require_tls=True)
    assert says() is plain


@pytest.mark.parametrize(("listed", "asked", "allowed"), [
    ("far.example.com", "FAR.example.com.", True), ("far.example.com", "sub.far.example.com", False), ("8.8.8.8", "8.8.8.8", True), ("8.8.8.8", "8.8.8.80", False),
    ("2001:4860:0::8888", "[2001:4860::8888]", True), ("other.example.com", "far.example.com", False),
])
def test_a_public_address_inside_a_company(saved: Any, team: Any, places: dict, monkeypatch: pytest.MonkeyPatch, listed: str, asked: str, allowed: bool) -> None:  # noqa: F811
    places["sub.far.example.com"] = "8.8.4.4"
    team(False)  # it permits something, so it needs no licence
    use_policy(monkeypatch, allow_http_hosts=[listed])
    problem = check_url(f"http://{asked}/v1")
    assert problem.kind == "not_encrypted" and problem.refused is not allowed and ("Example Ltd allows that" in problem.message) is allowed
    if allowed:
        connection = InferenceConnection("x", "X", "auto", f"http://{asked}/v1")
        with pytest.raises(RequestFailed) as failed:
            InferenceClient().may_ask(connection)
        assert failed.value.failure.kind == "NotAgreed" or "agree" in failed.value.failure.message.lower(), "the user is still asked"
        consent.agree(connection, Locality.INTERNET)
        InferenceClient().may_ask(connection)
    use_policy(monkeypatch, allow_http_hosts=[listed], trusted=False)
    assert check_url(f"http://{asked}/v1").refused, "anybody could have written that one"


# ---------------------------------------------------------------- what the user and the administrator see


@pytest.mark.parametrize(("inference", "line"), [
    ({"allowed_base_urls": ["http://127.0.0.1:*"]}, "Only servers with certain addresses can be used."),
    ({"allowed_base_urls": []}, f"Only servers with certain addresses can be used. {NONE}"),
    ({"require_tls": True}, "Servers that aren't on this computer need an address that starts with https://."),
    ({"engine": "internal", "require_tls": True, "allowed_base_urls": []}, "Chats stay on this computer, with the built-in engine. Servers are switched off."),
])
def test_the_notice(saved: Any, team: Any, monkeypatch: pytest.MonkeyPatch, inference: dict, line: str) -> None:  # noqa: F811
    use_policy(monkeypatch, **inference)
    assert policy_text(policy.state()).split("\n")[1:] == [f"•  {line}"]
    team(False)
    assert policy_text(policy.state()).split("\n")[1:] == [f"•  {NOT_ENFORCED}"]


NOT_ONE = "Example Ltd doesn't allow any of the connections here. Ask whoever looks after your computer."


def test_settings_when_none_is_allowed(app: Any, team: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    use_policy(monkeypatch, engine="external", allowed_base_urls=[])
    app.settings._sync_pro_features_after_license_change()
    assert app.settings.provider_selector.text() == NONE_ALLOWED and app.llm_worker.engine_mode == "external"
    row = app.settings.external_model_row
    assert not row.selector.isEnabled() and row.selector.text() == NO_SERVER and row.notice.text() == NOT_ONE and app.settings.connections_btn.isEnabled()
    with pytest.raises(RequestFailed) as failed:
        app.llm_worker._connection_for_request()
    assert failed.value.failure.message == f"Nothing was sent. {NOT_ONE}"
    assert connection_report(app.llm_worker.connection)
    team(False)
    app.settings._sync_pro_features_after_license_change()
    assert app.settings.provider_selector.text() != NONE_ALLOWED


@pytest.fixture
def open_dialog(saved: Any, places: dict, qtbot: Any) -> Any:  # noqa: F811
    def make(connection_id: str | None = None) -> ConnectionDialog:
        dialog = ConnectionDialog(None, is_dark=True)
        qtbot.addWidget(dialog)
        if connection_id:
            dialog._show(ConnectionStore().find(connection_id))
        return dialog

    return make


def test_the_window_refuses_an_address_before_anything_is_sent(open_dialog: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    use_policy(monkeypatch, allowed_base_urls=["https://far.example.com"])
    monkeypatch.setattr(dialog_module, "run_connection_test", lambda *_a, **_k: pytest.fail("tested"))
    dialog = open_dialog()
    assert dialog._shown_id is None and dialog.connection_list.count() == 0 and dialog.new_btn.isEnabled()
    dialog.address_edit.setText("https://near.example.com/v1")
    for act in (dialog._on_test, dialog._on_save):
        dialog._clear_errors()
        act()
        assert dialog._errors["address"].text() == "Example Ltd doesn't allow this address." and ConnectionStore().all() == []
    assert dialog._typed(for_a_report=True) is not None
    dialog.address_edit.setText("https://far.example.com/v1")
    assert dialog._typed()[0].base_url == "https://far.example.com/v1"


def test_the_window_when_none_is_allowed_or_can_be_added(open_dialog: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    use_policy(monkeypatch, allowed_base_urls=[], allow_user_connections=False)
    dialog = open_dialog()
    dialog.address_edit.setText("https://far.example.com/v1")
    dialog._sync()
    assert dialog.address_edit.isReadOnly() and not any(b.isEnabled() for b in (dialog.new_btn, dialog.save_btn, dialog.test_btn, dialog.use_btn)) and dialog.delete_btn.isHidden()


def test_a_typed_key_can_be_tested_where_own_servers_are_switched_off(open_dialog: Any, qtbot: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """The test has an id of its own then, which isn't one of the user's servers."""
    use_policy(monkeypatch, GPU | {"auth": {"type": "bearer"}}, allow_user_connections=False)
    tested: list[InferenceConnection] = []
    done = threading.Event()

    def run(connection: InferenceConnection, *_a: Any, **_more: Any) -> None:
        tested.append(connection)
        done.set()

    monkeypatch.setattr(dialog_module, "run_connection_test", run)
    dialog = open_dialog(ID)
    dialog.key_edit.setText("a-made-up-key-1234")
    dialog._on_test()
    assert done.wait(5) and tested[0].id.startswith("test:") and restrictions.why_not(own=tested[0].own, url=tested[0].base_url) == ""
    qtbot.waitUntil(lambda: dialog._stop is None or not dialog._busy)
    dialog._end_test()


def test_the_first_start_suggests_only_what_is_allowed(open_panel: Any, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    use_policy(monkeypatch, GPU, default_connection="gpu", allowed_base_urls=[RULE])
    assert open_panel()._own_server_btn.text() == "I use my own server"
    use_policy(monkeypatch, GPU, default_connection="gpu", allowed_base_urls=["https://gpu.example.com"])
    assert open_panel()._own_server_btn.text() == "Use Example GPU"


@pytest.mark.parametrize(("inference", "shut"), [
    ({"allowed_base_urls": [RULE]}, ["gpu", "old", "here"]), ({"allowed_base_urls": ["https://gpu.example.com", "http://old.example.com:*"]}, ["here"]),
    ({"require_tls": True}, ["old"]), ({"allowed_base_urls": ["http://old.example.com:*"], "require_tls": True}, ["gpu", "old", "here"]), ({}, []),
])
def test_the_administrator_hears_of_a_connection_that_the_rules_shut_out(
    saved: Any, team: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Any, caplog: pytest.LogCaptureFixture, inference: dict, shut: list,  # noqa: F811
) -> None:
    import json

    given = [GPU, {"id": "old", "label": "Old", "base_url": "http://old.example.com:8000/v1"}, {"id": "here", "label": "Here", "base_url": "http://127.0.0.1:8000/v1"}]
    use_policy(monkeypatch, *given, **inference)
    caplog.set_level(logging.INFO)
    policy.log_state()
    assert (f"don't allow {len(shut)} of its own connections" in caplog.text) is bool(shut)
    (tmp_path / "policy.json").write_text(json.dumps({"schema": "qube.policy/1", "inference": {"connections": given, **inference}}), encoding="utf-8")
    assert policy.check_file(["Qube", policy.CHECK_FLAG, str(tmp_path / "policy.json"), str(tmp_path / "out.txt")]) == 0
    said = (tmp_path / "out.txt").read_text(encoding="utf-8")
    assert [line.split()[1][:-1] for line in said.splitlines() if line.startswith("Connection ")] == shut
