"""What a policy may say (external inference plan, C21a; §5.16, CD71)."""
from __future__ import annotations

import copy
import json
import plistlib
import re
from pathlib import Path
from typing import Any

import pytest

from core.inference.connections import FIELD_DEFAULTS, AuthSpec
from core.policy.document import Policy, check, read

FULL: dict[str, Any] = {
    "schema": "qube.policy/1",
    "organisation": "Example Ltd",
    "license": "QUBE1-MADE-UP",
    "inference": {
        "connections": [
            {
                "id": "example-gpu", "label": "Example GPU cluster", "server_type": "vllm", "base_url": "https://llm.example.com/v1/",
                "model": "llama-3.3-70b-instruct", "sampling_mode": "model_defaults", "context_tokens": 32768, "connect_timeout_s": 5,
                "stall_timeout_s": 90.5, "wall_timeout_s": 600, "auth": {"type": "bearer", "env_var": "EXAMPLE_LLM_KEY"},
                "ca_file": "/etc/ssl/example-ca.pem", "client_cert_file": "C:\\certs\\me.pem", "client_key_file": "~/me.key",
                "proxy": "http://proxy.example.com:3128", "helper_model": "llama-3.1-8b-instruct",
                "locality_label": "Example Ltd network", "consent": "preacknowledged", "thinks": True,
            },
            {"id": "gateway", "label": "Gateway", "base_url": "https://gw.example.com", "consent": "ask",
             "auth": {"type": "token_command", "command": ["az", "account", "get-access-token"]}},
        ],
        "default_connection": "example-gpu",
        "allow_http_hosts": ["Old.Example.com.", "203.0.113.7", "2001:db8::1"],
        "engine": "external",
        "allow_user_connections": False,
        "allowed_base_urls": ["https://llm.example.com/v1"],
        "require_tls": True,
        "egress_record": True,
    },
    "network": {"use_system_certificates": True},
    "bootstrap": {"model_source_dir": "\\\\fileserver.example.com\\qube-models"},
}
SMALLEST = {"id": "a", "label": "A", "base_url": "https://a.example.com"}


def _with(path: str, value: Any) -> dict[str, Any]:
    """The full policy with one value changed. A number in the path is a place in a list."""
    document = copy.deepcopy(FULL)
    *way, last = [int(p) if p.isdigit() else p for p in path.split(".")]
    part: Any = document
    for step in way:
        part = part[step]
    part[last] = value
    return document


def test_every_key_is_read() -> None:
    found = check(FULL)
    assert (found.problems, found.ignored) == ((), ())
    p = found.policy
    assert (p.organisation, p.license, p.default_connection, p.engine) == ("Example Ltd", "QUBE1-MADE-UP", "managed:example-gpu", "external")
    assert p.allow_http_hosts == ("old.example.com", "203.0.113.7", "2001:db8::1")
    assert (p.allow_user_connections, p.allowed_base_urls, p.require_tls, p.egress_record) == (False, ("https://llm.example.com/v1",), True, True)
    assert (p.use_system_certificates, p.model_source_dir) == (True, "\\\\fileserver.example.com\\qube-models")
    first, second = p.connections
    given = FULL["inference"]["connections"][0]
    assert set(FIELD_DEFAULTS) <= set(given), "a new field of a connection needs its place in this test, in §5.16 and in the guide"
    for name in set(FIELD_DEFAULTS) - {"base_url", "auth"}:
        assert getattr(first.connection, name) == given[name], name
    assert (first.connection.id, first.connection.base_url) == ("managed:example-gpu", "https://llm.example.com/v1")
    assert first.connection.auth == AuthSpec("bearer", env_var="EXAMPLE_LLM_KEY")
    assert (first.locality_label, first.consent_given, first.thinks) == ("Example Ltd network", True, True)
    assert second.connection.auth == AuthSpec("token_command", command=("az", "account", "get-access-token"))
    assert (second.locality_label, second.consent_given, second.thinks) == ("", False, False)
    assert p.trusted is False  # that is for whoever found it to say
    assert "MADE-UP" not in repr(p)


def test_a_policy_that_says_nothing_changes_nothing() -> None:
    assert check({"schema": "qube.policy/1"}).policy == Policy()
    assert Policy().allowed_base_urls is None and check(_with("inference.allowed_base_urls", [])).policy.allowed_base_urls == ()


WRONG = [
    ("schema", "qube.policy/2"), ("schema", 1), ("organisation", 5), ("organisation", "two\nlines"), ("organisation", "x" * 81), ("license", ""),
    ("inference", []), ("network", None), ("bootstrap", "x"),
    ("inference.connections", {}), ("inference.connections.0", "x"),
    ("inference.connections.0.id", ""), ("inference.connections.0.id", "a:b"), ("inference.connections.0.id", 7), ("inference.connections.0.id", "x" * 65),
    ("inference.connections.0.label", ""), ("inference.connections.0.label", "\u202egnp"), ("inference.connections.0.label", "x" * 81),
    ("inference.connections.0.server_type", "vlllm"), ("inference.connections.0.server_type", ["vllm"]),
    ("inference.connections.0.base_url", "llm.example.com"), ("inference.connections.0.base_url", "https://name:word@llm.example.com"),
    ("inference.connections.0.base_url", None), ("inference.connections.0.model", None), ("inference.connections.0.model", 3),
    ("inference.connections.0.sampling_mode", "best"), ("inference.connections.0.context_tokens", "32768"),
    ("inference.connections.0.context_tokens", 0), ("inference.connections.0.context_tokens", True), ("inference.connections.0.connect_timeout_s", -1),
    ("inference.connections.0.stall_timeout_s", "5"), ("inference.connections.0.wall_timeout_s", None),
    ("inference.connections.0.auth", "bearer"), ("inference.connections.0.auth.type", "oidc"), ("inference.connections.0.auth.env_var", "not a name"),
    ("inference.connections.1.auth.command", "az account"), ("inference.connections.1.auth.command", []),
    ("inference.connections.0.ca_file", "ca.pem"), ("inference.connections.0.client_cert_file", "certs/me.pem"), ("inference.connections.0.client_key_file", 1),
    ("inference.connections.0.proxy", "socks5://p.example.com"), ("inference.connections.0.helper_model", ""),
    ("inference.connections.0.locality_label", 3), ("inference.connections.0.consent", True), ("inference.connections.0.thinks", "yes"),
    ("inference.default_connection", "somebody-else"), ("inference.default_connection", 1),
    ("inference.allow_http_hosts", "old.example.com"), ("inference.allow_http_hosts.0", "http://old.example.com"), ("inference.allow_http_hosts.0", "a..b"),
    ("inference.allow_http_hosts.0", "old.example.com:80"), ("inference.allow_http_hosts.0", "*"),
    ("inference.engine", "remote"), ("inference.engine", None), ("inference.allow_user_connections", 0), ("inference.allow_user_connections", "false"),
    ("inference.allowed_base_urls", "https://llm.example.com"), ("inference.allowed_base_urls.0", 5), ("inference.require_tls", "yes"),
    ("inference.egress_record", 1), ("network.use_system_certificates", "true"), ("bootstrap.model_source_dir", "models"),
]


@pytest.mark.parametrize(("path", "value"), WRONG, ids=[f"{p}={v!r}"[:60] for p, v in WRONG])
def test_one_wrong_value_and_nothing_counts(path: str, value: Any) -> None:
    found = check(_with(path, value))
    key = re.sub(r"\.(\d+)", r"[\1]", path)
    if path == "inference.connections.0.id":  # nothing else has that id then
        assert len(found.problems) == 2 and "default_connection" in found.problems[1]
    assert found.policy == Policy()
    assert any(p.startswith(f"{key}: ") or p.startswith(f"{key.rpartition('.')[0]}: ") for p in found.problems), found.problems
    assert not re.search(r"(\w+): \1: ", "\n".join(found.problems)), "the key is named once"
    if isinstance(value, str) and len(value) > 5 and value != "bearer":  # this one is in the list of what is possible
        assert not any(value in p for p in found.problems), "a value could be a secret"


def test_every_key_has_a_wrong_value_above() -> None:
    def keys(part: Any, where: str = "") -> set[str]:
        if isinstance(part, dict):
            return {k for name, value in part.items() for k in ({f"{where}{name}"} | keys(value, f"{where}{name}."))}
        return keys(part[0], f"{where}0.") if isinstance(part, list) and part and isinstance(part[0], dict) else set()

    assert keys(FULL) - {path for path, _ in WRONG} == set()


@pytest.mark.parametrize("missing", ["id", "label", "base_url"])
def test_what_a_connection_needs(missing: str) -> None:
    found = check({"schema": "qube.policy/1", "inference": {"connections": [{k: v for k, v in SMALLEST.items() if k != missing}]}})
    assert f"inference.connections[0].{missing}: it is needed" in found.problems


def test_a_key_file_needs_its_certificate_and_an_id_is_used_once() -> None:
    found = check({"schema": "qube.policy/1", "inference": {"connections": [SMALLEST, SMALLEST, SMALLEST | {"id": "b", "client_key_file": "/k"}]}})
    assert found.problems == ("inference.connections[1].id: another connection has this id",
                              "inference.connections[2].client_cert_file: it is needed with client_key_file")


def test_all_problems_are_named_at_once() -> None:
    document = _with("inference.engine", "x")
    document["network"]["use_system_certificates"] = 1
    assert [p.partition(":")[0] for p in check(document).problems] == ["inference.engine", "network.use_system_certificates"]


def test_a_key_of_a_later_version_is_named_and_the_rest_counts() -> None:
    document = _with("inference.quota", 5)
    document["later"] = {"x": 1}
    document["inference"]["connections"][0]["voice"] = "y"
    found = check(document)
    assert found.problems == () and len(found.policy.connections) == 2
    assert found.ignored == ("later", "inference.quota", "inference.connections[0].voice")


def test_a_secret_in_a_policy_is_neither_used_nor_repeated() -> None:
    found = check(_with("inference.connections.0.auth", {"type": "bearer", "key": "made-up-secret", "header": "X-Key"}))
    assert found.ignored == ("inference.connections[0].auth.key", "inference.connections[0].auth.header")
    assert "made-up-secret" not in repr(found)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "utf-16-le"])
def test_json_as_windows_tools_write_it(encoding: str) -> None:
    text = json.dumps(FULL | {"organisation": "Müller"}, ensure_ascii=False)
    assert check(read(text.encode(encoding))).policy.organisation == "Müller"


@pytest.mark.parametrize("kind", [plistlib.FMT_XML, plistlib.FMT_BINARY])
def test_a_property_list_has_the_same_keys(kind: Any) -> None:
    assert check(read(plistlib.dumps(FULL, fmt=kind))) == check(FULL)


@pytest.mark.parametrize(("raw", "says"), [
    (b"", "It is empty"), (b"\0\0 \r\n", "It is empty"), (b'{"schema": \n "a",}', "It isn't valid JSON: line 2"), (b"\xff\xfe\xff", "It isn't valid JSON"),
    (b'{"schema": "qube.policy/1", "schema": "x"}', "The key “schema” is there twice"), (b"[" * 200_000, "It isn't valid JSON"),
    (b"<?xml version='1.0'?><plist><dict><key>a</key>", "It isn't a valid property list"), (b"bplist00junk", "It isn't a valid property list"),
    (b"[]", "an object with keys is needed"), (b"5", "an object with keys is needed"),
])
def test_what_cannot_be_taken_apart(raw: bytes, says: str) -> None:
    found = check(read(raw))
    assert len(found.problems) == 1 and found.problems[0].startswith(says), found.problems


def test_the_plans_example_can_be_used() -> None:
    plan = (Path(__file__).resolve().parents[1] / "docs" / "external_inference_connections_plan.md").read_text(encoding="utf-8")
    example = re.search(r"```json\n(\{\n  \"schema\": \"qube\.policy/1\".*?)```", plan, re.DOTALL)
    assert example
    found = check(read(example[1].encode()))
    assert (found.problems, found.ignored) == ((), ())
