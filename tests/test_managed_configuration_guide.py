"""The administrators' guide says what Qube does (external inference plan, C23b): its examples are run, its tables compared with the code."""
from __future__ import annotations

import json
import plistlib
import re
from dataclasses import fields
from pathlib import Path
from typing import Any

import pytest

from core import policy
from core.inference import connections, egress
from core.inference.connections import BUILTINS, FIELD_DEFAULTS, LMSTUDIO_ID, SAMPLING_MODES
from core.inference.capabilities import SERVER_TYPES
from core.llm_execution_contract import PrimaryEngineTask
from core.licensing import display
from core.policy import restrictions, sources
from core.policy.addresses import fits
from core.policy.document import ENGINES, check
from tests.test_policy_document import FULL
from ui.views.settings import policy_notice

ROOT = Path(__file__).resolve().parents[1]
GUIDE = (ROOT / "docs/managed-configuration.md").read_text(encoding="utf-8")
HELP = (ROOT / "assets/help/en/source/faq/managed-by-your-organisation.md").read_text(encoding="utf-8")
BLOCKS = [(language, re.sub(rf"(?m)^{pad}", "", text)) for pad, language, text in re.findall(r"(?ms)^( *)```(\w+)\n(.*?)^\1```", GUIDE)]
EXAMPLES = [text for language, text in BLOCKS if language == "json"]


def _section(title: str) -> str:
    """Up to the next heading, of whatever level."""
    return re.split(r"(?m)^#{2,3} ", GUIDE.split(f"# {title}\n", 1)[1])[0]


def _rows(title: str) -> list[list[str]]:
    lines = [line for line in _section(title).splitlines() if line.startswith("|")]
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines if not line.startswith("|---")][1:]


def _in_ticks(text: str) -> list[str]:
    return re.findall(r"`([^`]+)`", text)


def _paths(value: Any, where: str = "") -> set[str]:
    found = set()
    for key, inner in value.items():
        path = f"{where}.{key}" if where else key
        found |= _paths(inner, path) if isinstance(inner, dict) else {path}
    return found


@pytest.mark.parametrize("text", EXAMPLES, ids=range(len(EXAMPLES)))
def test_each_example_works_as_printed(text: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    found = check(json.loads(text))
    assert (found.problems, found.ignored) == ((), ()) and restrictions.shut_out(found.policy) == []
    (tmp_path / "policy.json").write_text(text, encoding="utf-8")
    assert policy.check_file(["Qube", "--check-policy", str(tmp_path / "policy.json")]) == 0
    assert "Qube can use this policy." in capsys.readouterr().out


def test_there_are_examples() -> None:
    assert len(EXAMPLES) == 5


def test_the_profile_works_as_printed() -> None:
    (text,) = [text for language, text in BLOCKS if language == "xml"]
    profile = plistlib.loads(text.encode())
    (payload,) = profile["PayloadContent"]
    assert profile["PayloadScope"] == "System" and f"/{payload['PayloadType']}.plist" in sources.FILES["darwin"][0][1]
    found = check({key: value for key, value in payload.items() if not key.startswith("Payload")})
    assert (found.problems, found.ignored) == ((), ()) and found.policy.default_connection == "managed:gpu"
    alike = check(payload)  # should the system leave them in
    assert alike.problems == () and alike.policy == found.policy


def test_every_key_is_in_the_table_and_in_the_full_example() -> None:
    wanted = _paths(FULL)
    assert {_in_ticks(row[0])[0] for row in _rows("Every key")} == wanted
    whole = next(json.loads(text) for text in EXAMPLES if "wall_timeout_s" in text)
    assert _paths(whole) == wanted
    assert set(whole["inference"]["connections"][0]) == {"id", "locality_label", "consent", "thinks", *FIELD_DEFAULTS}


def test_a_new_key_needs_its_place_in_the_guide() -> None:
    assert {path.rpartition(".")[2] for path in _paths(FULL)} - {"schema"} == {f.name for f in fields(policy.Policy)} - {"trusted"}


def test_every_key_of_a_connection_is_explained() -> None:
    assert {key for row in _rows("Connections") for key in _in_ticks(row[0])} == {"id", "locality_label", "consent", "thinks", *FIELD_DEFAULTS}
    table = _section("Connections")
    for value in (*SERVER_TYPES, *SAMPLING_MODES):
        assert f"`{value}`" in table


def test_which_keys_need_a_licence() -> None:
    one = {"inference.engine": "external", "inference.allow_user_connections": False, "inference.allowed_base_urls": [], "inference.require_tls": True, "inference.egress_record": True}
    for key, _what, edition in _rows("Every key"):
        path = _in_ticks(key)[0]
        assert edition == ("Team" if path in one else "—" if path == "license" else "Free"), path
        if path in one:
            document = {"schema": "qube.policy/1", "inference": {path.partition(".")[2]: one[path]}}
            assert restrictions._needed(check(document).policy), path
    free = json.loads(json.dumps(FULL))
    for path in one:
        del free["inference"][path.partition(".")[2]]
    assert not restrictions._needed(check(free).policy)
    assert all(f"`{engine}`" in GUIDE for engine in ENGINES)


def test_each_sign_in_works() -> None:
    rows = [_in_ticks(row[0])[0] for row in _rows("Sign-in")]
    assert {json.loads(row)["type"] for row in rows} == {"bearer", "header", "token_command"}
    for row in rows:
        document = {"schema": "qube.policy/1", "inference": {"connections": [{"id": "a", "label": "A", "base_url": "https://a.example.com", "auth": json.loads(row)}]}}
        found = check(document)
        assert (found.problems, found.ignored) == ((), ())


def test_the_rules_for_addresses_do_what_the_table_says() -> None:
    rows = [[_in_ticks(cell)[0] for cell in row] for row in _rows("Which addresses may be used")]
    assert len(rows) == 5
    for rule, allowed, refused in rows:
        assert fits(rule, allowed) and not fits(rule, refused), rule


def test_the_servers_of_this_computer() -> None:
    for one in BUILTINS.values():
        assert f"`{one.base_url}`" in _section("Restrictions (Team)") and fits("http://127.0.0.1:*", one.base_url)


def test_the_places() -> None:
    table = GUIDE.split("## Where Qube looks for the policy")[1].split("\n- ")[0]
    assert "HKEY_LOCAL_MACHINE\\" + sources.REGISTRY_KEY in table and f"value `{sources.REGISTRY_VALUE}`" in table and f"`{sources.VARIABLE}`" in table
    for channel, path in (*sources.FILES["darwin"], *sources.FILES["linux"]):
        assert (f"`{path}`" if channel == "file" else "`com.dagaza.Qube`") in table
        assert channel != "file" or path in "".join(text for language, text in BLOCKS if language == "bash")


def test_the_record_s_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    written: list[dict[str, Any]] = []
    monkeypatch.setattr(restrictions, "records_egress", lambda: True)
    monkeypatch.setattr(egress, "_write", written.append)
    record = egress.Record(BUILTINS[LMSTUDIO_ID], egress.TEST)
    with record.kept():
        record.begin({}, b"", streamed=False)
    rows = _rows("The record of requests (Team)")
    assert [field for row in rows for field in _in_ticks(row[0])] == list(written[0])
    tasks = next(row[1] for row in rows if row[0] == "`task`")
    assert set(_in_ticks(tasks)) == {egress.CHAT, egress.HINT, egress.TEST, egress.SERVER_INFO, egress.REPLAY, *(task.value for task in PrimaryEngineTask)}


@pytest.mark.parametrize("page", [GUIDE, HELP], ids=["guide", "help"])
def test_what_qube_says_is_quoted_as_it_is(page: str) -> None:
    said = " ".join(re.sub(r'"\s*\n\s*"', "", Path(file).read_text(encoding="utf-8")) for file in (policy_notice.__file__, display.__file__, restrictions.__file__, connections.__file__)).lower()
    quoted = [row.strip('"*') for row in re.findall(r'(?m)^\| (?:"|\*\*)([^|]+?)(?:"|\*\*) \|', page.split("# When something")[1])]
    assert len(quoted) >= 3
    for text in quoted:
        assert text.lower() in said, text


def test_links_lead_somewhere() -> None:
    titles = re.findall(r"(?m)^#{2,3} (.+)$", re.sub(r"(?ms)^ *```.*?^ *```", "", GUIDE))
    anchors = {re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-") for title in titles}
    linked = set(re.findall(r"\]\(#([^)]+)\)", GUIDE))
    assert linked and linked <= anchors, linked - anchors
    assert "blob/main/docs/managed-configuration.md" in HELP and "docs/managed-configuration.md" in (ROOT / "README.md").read_text(encoding="utf-8")
