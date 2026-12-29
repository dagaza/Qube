"""The license that an organisation's policy brings (external inference plan, C22a; CD77). A key made for these tests."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QWidget

from core import capabilities, policy
from core.capabilities import EditionTier, has_feature, invalidate_capabilities_cache
from core.licensing import store
from core.licensing.license_schema import LICENSE_SCHEMA_VERSION, license_signing_payload
from core.licensing.schema import PackSignatureError
from core.licensing.serial_key import encode_license_serial
from core.licensing.sign import attach_signing_block
from core.policy.restrictions import NOT_ENFORCED
from tests.fixtures.made_up_policy import use_policy
from ui.views.settings.handlers.licensing import LicenseHandlersMixin
from ui.views.settings.sections import license_section

KEY_ID = "qube-test-1"
ENFORCES = ("policy.org_profile_enforce", "policy.external_server_allowlist")
NOW = datetime.now(timezone.utc)


@pytest.fixture
def issue(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Makes license documents. The user's own license is in a folder of the test."""
    private = Ed25519PrivateKey.generate()

    def public(key_id: str) -> Any:
        if key_id != KEY_ID:
            raise PackSignatureError(f"Unknown signing key id: {key_id!r}")
        return private.public_key()

    monkeypatch.setattr("core.licensing.verify.load_public_key", public)
    monkeypatch.setattr("core.licensing.verify.public_key_label", lambda _id: "test key")
    monkeypatch.setattr(capabilities, "_GRANT_ALL_CAPABILITIES_OVERRIDE", False)
    store.set_license_cache_path(tmp_path / "license.json")

    def make(**values: Any) -> dict[str, Any]:
        document = {"license_schema": LICENSE_SCHEMA_VERSION, "tier": "team", "org_id": "example", "seats": 25, "entitlements": [],
                    "issued": (NOW - timedelta(days=30)).isoformat(), **values}
        return attach_signing_block(document, private_key=private, key_id=KEY_ID, payload=license_signing_payload(document))

    yield make
    store.set_license_cache_path(None)


def _bring(monkeypatch: pytest.MonkeyPatch, license_: Any, *, trusted: bool = True, engine: str = "any", **parts: Any) -> None:
    serial = license_ if isinstance(license_, str) else encode_license_serial(license_)
    use_policy(monkeypatch, trusted=trusted, parts={"license": serial, **parts}, engine=engine)
    invalidate_capabilities_cache()


def test_with_only_a_policy_the_team_features_are_on(issue: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    assert not any(map(has_feature, ENFORCES))
    _bring(monkeypatch, issue())
    assert all(map(has_feature, ENFORCES)) and has_feature("theme_pack.import_official")
    assert store.get_active_license().tier is EditionTier.TEAM
    summary = store.license_summary()
    assert summary["active"] and summary["given_by"] == "Example Ltd" and summary["seats"] == 25 and "given_problem" not in summary
    assert not store.license_cache_path().exists(), "nothing of it is written"


def _changed(license_: dict[str, Any]) -> dict[str, Any]:
    return license_ | {"seats": 9999}


@pytest.mark.parametrize(("spoil", "why"), [
    (lambda make: make(expires=(NOW - timedelta(days=1)).isoformat()), "expired"), (lambda make: _changed(make()), ""), (lambda _make: "QUBE1-MADE-UP", ""),
    (lambda _make: "something else", "expected prefix QUBE1"), (lambda make: make(org_id=""), "org_id"), (lambda make: make(license_schema="x"), ""),
])
def test_a_wrong_or_expired_one_counts_as_none(issue: Any, monkeypatch: pytest.MonkeyPatch, spoil: Any, why: str) -> None:
    _bring(monkeypatch, spoil(issue))
    assert store.get_active_license() is None and not any(map(has_feature, ENFORCES))
    summary = store.license_summary()
    assert not summary["active"] and "given_by" not in summary and summary["given_problem"] and why in summary["given_problem"]
    assert store.format_license_status_text(summary).count("Your organisation's license " + ("has expired. Tell" if why == "expired" else "can't be used: ")) == 1


def test_one_for_trying_out_counts_for_nothing(issue: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _bring(monkeypatch, issue(), trusted=False)
    assert store.get_active_license() is None and "Only a policy that an administrator has set up" in store.license_summary()["given_problem"]


def test_the_users_own_stays_and_counts_without_it(issue: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    own = issue(tier="pro", seats=1)
    assert store.import_license_document(own).ok
    _bring(monkeypatch, issue())
    assert store.get_active_license().tier is EditionTier.TEAM and store.license_cache_path().exists()
    for gone in (issue(expires=(NOW - timedelta(days=1)).isoformat()), None):
        _bring(monkeypatch, gone) if gone else use_policy(monkeypatch)
        invalidate_capabilities_cache()
        assert store.get_active_license().tier is EditionTier.PRO and not any(map(has_feature, ENFORCES))
        summary = store.license_summary()
        assert summary["active"] and summary["tier"] == "pro" and ("given_problem" in summary) is bool(gone)
    text = store.format_license_status_text({**summary, "given_problem": "License has expired"})
    assert "Qube Pro active" in text and "Your organisation's license has expired. Tell whoever" in text and "Edition tier: Pro" in text


def test_the_users_own_cannot_end_it(issue: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    _bring(monkeypatch, issue())
    assert store.import_license_document(issue(tier="pro", seats=1)).ok and store.remove_license()
    assert all(map(has_feature, ENFORCES))


class _Page(QWidget, LicenseHandlersMixin):
    pass


@pytest.mark.parametrize("dark", [True, False])
def test_the_page(_qube_app: Any, issue: Any, monkeypatch: pytest.MonkeyPatch, dark: bool) -> None:
    asked: list[str] = []
    monkeypatch.setattr("ui.views.settings.handlers.licensing.PrestigeDialog", lambda _w, title, *_a, **_k: SimpleNamespace(exec=lambda: asked.append(title)))
    host = _Page()
    page = license_section.build_section(host, is_dark=dark)
    changes = (host.license_key_input, host.activate_license_key_btn, host.import_license_btn)
    try:
        assert all(w.isEnabled() for w in changes) and not host.remove_license_btn.isEnabled()
        store.import_license_document(issue(tier="pro", seats=1))
        host._refresh_license_status_ui()
        assert all(w.isEnabled() for w in changes) and host.remove_license_btn.isEnabled()
        _bring(monkeypatch, issue(), organisation="<b>Example</b>")
        host._refresh_license_status_ui()
        assert not any(w.isEnabled() for w in (*changes, host.remove_license_btn))
        assert host.license_status_banner_title.text() == "Qube Team active" and host.license_status_banner_body.textFormat() == Qt.TextFormat.PlainText
        assert host.license_status_banner_body.text() == (
            "<b>Example</b> has set up this Team license on this computer, so it can't be changed or removed here. "
            "A license of your own stays saved, and counts again without it.")
        assert "Seats: 25" in host.license_status_lbl.text() and "Imported from" not in host.license_status_lbl.text()
        host._on_remove_license_clicked()
        assert asked == [] and store.license_cache_path().exists()
        use_policy(monkeypatch)
        host._refresh_license_status_ui()
        assert all(w.isEnabled() for w in (*changes, host.remove_license_btn))
    finally:
        page.deleteLater()
        host.deleteLater()


def test_one_red_card_says_that_the_organisations_has_expired(_qube_app: Any, issue: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """The reason and what follows from it are in the same card, and nowhere else on the page."""
    late = issue(expires=(NOW - timedelta(days=1)).isoformat())
    expired = "Your organisation's license has expired. Tell whoever looks after your computer."
    _bring(monkeypatch, late, engine="external")
    host = _Page()
    page = license_section.build_section(host, is_dark=True)
    try:
        card = host.policy_license_notice_box
        assert card.fails and not card.isHidden() and card.text() == f"{expired}\n{NOT_ENFORCED}"
        assert "organisation" not in host.license_status_lbl.text()
        red = card.styleSheet()
        store.import_license_document(issue(seats=1))  # the user's own Team licence: the restrictions count again
        host._refresh_license_status_ui()
        assert card.fails and card.text() == expired
        store.remove_license()
        use_policy(monkeypatch, engine="external")
        invalidate_capabilities_cache()  # none at all is a warning
        host._refresh_license_status_ui()
        assert card.text() == NOT_ENFORCED and card.warns and not card.fails and card.styleSheet() != red
        _bring(monkeypatch, issue(), engine="external")
        host._refresh_license_status_ui()
        assert card.isHidden()
    finally:
        page.deleteLater()
        host.deleteLater()


# ---------------------------------------------------------------- before the roll-out: Qube --check-policy


NEEDS_ONE = "Restrictions: they need a Qube Team license, which this policy doesn't bring. They count only for users who have one."
END = NOW + timedelta(days=400)


@pytest.mark.parametrize(("values", "restricts", "lines"), [
    (None, False, []),
    (None, True, [NEEDS_ONE]),
    ({"expires": END.isoformat()}, True, [f"License: Team, valid until {END.date().isoformat()}"]),
    ({}, True, ["License: Team, without an end"]),
    ({"tier": "pro"}, True, ["License: Pro, without an end", NEEDS_ONE]),
    ({"tier": "pro"}, False, ["License: Pro, without an end"]),
    ({"tier": "pro", "entitlements": ["team.policy"]}, True, None),
    ({"expires": (NOW - timedelta(days=1)).isoformat()}, True, ["License: it doesn't count. ", NEEDS_ONE]),
])
def test_the_check_of_a_file_says_whether_its_license_counts(
    issue: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Any, values: Any, restricts: bool, lines: Any,
) -> None:
    content: dict[str, Any] = {"schema": "qube.policy/1", "inference": {"engine": "internal"} if restricts else {}}
    if values is not None:
        content["license"] = encode_license_serial(issue(**values))
    (tmp_path / "policy.json").write_text(json.dumps(content), encoding="utf-8")
    assert policy.check_file(["Qube", policy.CHECK_FLAG, str(tmp_path / "policy.json"), str(tmp_path / "result.txt")]) == 0
    said = (tmp_path / "result.txt").read_text(encoding="utf-8").splitlines()
    assert said[:2] == ["Qube can use this policy.", "Connections: none"]
    if lines is None:  # a capability that the license adds is enough as well
        assert NEEDS_ONE not in said
        return
    assert len(said[2:]) == len(lines) and all(got.startswith(line) for got, line in zip(said[2:], lines, strict=True))
    assert content.get("license", "QUBE1") not in "\n".join(said) and not store.license_cache_path().exists()
