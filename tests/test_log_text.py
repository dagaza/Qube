"""What people type, say and read stays out of ``qube.log`` (external inference plan, CV107)."""
from __future__ import annotations

import ast
import logging
import re
import traceback
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
import requests

from core.app_log_sink import QubeAppLogFilter, _make_formatter
from core.log_text import size, without_questions

ROOT = Path(__file__).resolve().parents[1]
QUESTION = "My neighbour Quillfeather repairs accordions, and I water her marigolds."
WORDS = ("quillfeather", "accordion", "marigold")


@pytest.fixture
def log(caplog: pytest.LogCaptureFixture) -> Any:
    """Every line of ``qube.log``, also those that it gets only with QUBE_APP_LOG_LEVEL=DEBUG."""
    caplog.set_level(logging.DEBUG)
    wanted, formatter = QubeAppLogFilter(), _make_formatter()
    return lambda: [formatter.format(record) for record in caplog.records if wanted.filter(record)]


def _with_words(lines: list[str]) -> list[str]:
    return [line for line in lines if any(word in line.casefold() for word in WORDS)]


def test_the_size_stands_for_the_text() -> None:
    assert (size("made up"), size("a"), size(""), size(None)) == ("7 characters", "1 character", "0 characters", "0 characters")


# ---------------------------------------------------------------- chats, memories, voice, titles, searches


def test_a_chat_turn(log: Any, tmp_path: Path) -> None:
    from tests.external_engine_bench import ExternalBench
    from tests.fixtures.fake_inference_server import FakeInferenceServer, finish, stream, text

    with FakeInferenceServer() as server:
        server.reply = stream(text("Quillfeather's accordions need marigolds."), finish())
        bench = ExternalBench(server, tmp_path)
        bench.ask(QUESTION)
        bench.ask("What did Quillfeather do with the accordions?")
        bench.ask("Try again.")
    lines = log()
    assert any("generate_response accepted" in line and f"prompt_len={len(QUESTION)}" in line for line in lines), "it still says how long"
    assert _with_words(lines) == []


def test_a_search_in_memories_and_in_the_library(log: Any) -> None:
    from mcp.memory_tool import memory_search
    from mcp.rag_tool import rag_search

    store = MagicMock()
    for search in (memory_search, rag_search):
        try:
            search(QUESTION, [0.0] * 4, store)
        except Exception:
            pass  # only the line before the search counts here
    assert sum(size(QUESTION) in line for line in log()) == 2 and _with_words(log()) == []


@pytest.mark.parametrize(("wanted", "lines"), [(None, 0), ("0", 0), ("1", 1)])
def test_a_title_leaves_no_file_unless_a_developer_wants_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, wanted: str | None, lines: int) -> None:
    from core import title_generation_experiment as titles

    path = tmp_path / "title_experiment.jsonl"
    monkeypatch.setattr(titles, "_experiment_log_path", lambda: path)
    monkeypatch.delenv("QUBE_TITLE_EVAL_MODE", raising=False)
    monkeypatch.setenv("QUBE_TITLE_EXPERIMENT_LOG", wanted) if wanted else monkeypatch.delenv("QUBE_TITLE_EXPERIMENT_LOG", raising=False)
    titles.log_title_experiment_run(titles.TitleExperimentRun(user_prompt=QUESTION, assistant_reply="Fine.", final_title="Accordions"))
    assert (path.read_text(encoding="utf-8").count("Quillfeather") if path.exists() else 0) == lines


@pytest.mark.parametrize(("name", "value"), [("", ""), ("QUBE_TITLE_EXPERIMENT_LOG", "1"), ("QUBE_TITLE_EVAL_MODE", "1"), ("QUBE_TITLE_EVAL_TOOL", "1")])
def test_the_old_file_of_titles_is_deleted_unless_a_developer_wants_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, log: Any, name: str, value: str) -> None:
    from core.title_generation_experiment import remove_old_experiment_log

    for variable in ("QUBE_TITLE_EXPERIMENT_LOG", "QUBE_TITLE_EVAL_MODE", "QUBE_TITLE_EVAL_TOOL"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setattr("os.path.expanduser", lambda path: path.replace("~", str(tmp_path)))
    remove_old_experiment_log()
    assert not (tmp_path / ".qube").exists(), "nothing there, nothing made"
    logs = tmp_path / ".qube" / "logs"
    logs.mkdir(parents=True)
    old, other = logs / "title_experiment.jsonl", logs / "qube.log"
    old.write_text(QUESTION, encoding="utf-8")
    other.write_text("kept", encoding="utf-8")
    if name:
        monkeypatch.setenv(name, value)
    remove_old_experiment_log()
    assert old.exists() == bool(name) and other.read_text(encoding="utf-8") == "kept"
    assert any("deleted title_experiment.jsonl" in line for line in log()) != bool(name)


def test_a_file_that_is_in_use_doesnt_stop_the_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, log: Any) -> None:
    from core.title_generation_experiment import remove_old_experiment_log

    for variable in ("QUBE_TITLE_EXPERIMENT_LOG", "QUBE_TITLE_EVAL_MODE", "QUBE_TITLE_EVAL_TOOL"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setattr("os.path.expanduser", lambda path: path.replace("~", str(tmp_path)))
    logs = tmp_path / ".qube" / "logs"
    logs.mkdir(parents=True)
    (logs / "title_experiment.jsonl").write_text(QUESTION, encoding="utf-8")
    monkeypatch.setattr(Path, "unlink", MagicMock(side_effect=PermissionError))
    remove_old_experiment_log()
    assert any("can't be deleted: PermissionError" in line for line in log()) and _with_words(log()) == []


def test_only_a_real_start_deletes_it() -> None:
    tree = ast.parse((ROOT / "main.py").read_text(encoding="utf-8"))
    users = [node.name for node in tree.body if isinstance(node, ast.FunctionDef) and "remove_old_experiment_log()" in ast.unparse(node)]
    assert users == ["run_application"]


def test_no_log_with_text_from_chats_is_on_by_default() -> None:
    """The schema decides, not the default in ``core.app_settings``."""
    import json

    from core import app_settings

    schema = json.loads((ROOT / "assets/config/settings.schema.json").read_text(encoding="utf-8"))
    keys = (app_settings.KEY_LLM_DEBUG_LOG_FILE_ENABLED, app_settings.KEY_ROUTING_DEBUG_LOG_ENABLED, app_settings.KEY_WEB_SEARCH_AUDIT_LOG_ENABLED)
    assert [schema[key]["default"] for key in keys] == [False] * 3


def test_the_routing_log_stays_off_when_the_setting_cant_be_read(monkeypatch: pytest.MonkeyPatch) -> None:
    from core import app_settings
    from mcp.routing_debug import routing_debug_log_enabled

    monkeypatch.delenv("QUBE_ROUTING_DEBUG_LOG", raising=False)
    monkeypatch.setattr(app_settings, "get_routing_debug_log_enabled", MagicMock(side_effect=OSError))
    assert not routing_debug_log_enabled()


def test_speaking_and_a_title(log: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("QUBE_TITLE_EXPERIMENT_LOG", raising=False)  # else it writes a file of its own
    from core.title_generation_experiment import TitleExperimentRun, log_title_experiment_run
    from workers.stt_worker import STTWorker

    worker = MagicMock(audio_data=b"\0\0" * 160)
    worker.isInterruptionRequested.return_value = False
    worker.stt_model.transcribe.return_value = ([SimpleNamespace(text=QUESTION)], None)
    STTWorker.run(worker)
    assert QUESTION in worker.transcription_ready.emit.call_args.args
    log_title_experiment_run(TitleExperimentRun(final_title="Accordions", raw_model_output="Quillfeather's accordions"))
    lines = log()
    assert any(f"chars={len(QUESTION)}" in line for line in lines) and any("final=10 characters" in line for line in lines) and _with_words(lines) == []


def test_a_web_search(log: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from core.knowledge.adapters import openalex

    answer = requests.Response()
    answer.status_code, answer.url = 500, f"https://api.openalex.org/works?search={QUESTION.replace(' ', '+')}&api_key=made-up-key"
    monkeypatch.setattr(openalex, "knowledge_get", lambda *_a, **_k: answer)
    assert openalex.search_openalex(QUESTION) == []
    (line,) = [line for line in log() if "search failed" in line]
    assert "500 Server Error" in line and "https://api.openalex.org/…" in line
    assert _with_words([line]) == [] and "made-up-key" not in line


# ---------------------------------------------------------------- addresses


@pytest.mark.parametrize(("line", "name", "after"), [
    ("404 for url: https://example.com/a/model.gguf?token=x&q=y", "Qube.Bootstrap", "404 for url: https://example.com/a/model.gguf?…"),
    ("Max retries exceeded with url: /data?api_key=x&q=y (Caused by NewConnectionError)", "Qube.LLM",
     "Max retries exceeded with url: /data?… (Caused by NewConnectionError)"),
    ("Max retries exceeded with url: /compound/name/x/JSON (Caused by y)", "Qube.Knowledge.PubChem", "Max retries exceeded with url: /… (Caused by y)"),
    ("500 for url: https://rxnav.example.com/drugs/x?a=b", "Qube.EntityRxNorm", "500 for url: https://rxnav.example.com/…"),
    ("asked 'https://example.com/x?q=y', then (https://example.com/z)", "Qube.UI", "asked 'https://example.com/x?…', then (https://example.com/z)"),
    ("Really? Yes: /a/path, 1/2 and https://example.com", "Qube.MCP.Internet", "Really? Yes: /a/path, 1/2 and https://example.com"),
])
def test_an_address_is_cut(line: str, name: str, after: str) -> None:
    assert without_questions(line, name) == after


def test_a_traceback_is_cut_too() -> None:
    try:
        raise requests.HTTPError("500 for url: https://example.com/x?q=Quillfeather")
    except requests.HTTPError as e:
        info = (type(e), e, e.__traceback__)
        assert "Quillfeather" in "".join(traceback.format_exception(*info))
    record = logging.LogRecord("Qube.UI", logging.ERROR, __file__, 1, "failed", None, info)
    line = _make_formatter().format(record)
    assert "HTTPError: 500 for url: https://example.com/x?…" in line and "=Quillfeather" not in line.splitlines()[-1]


# ---------------------------------------------------------------- the code

OWN_FILES = ("Qube.NativeLLM.Debug", "Qube.RoutingDebug", "Qube.SkillsDebug", "Qube.WebSearchAudit")
TEXTS = re.compile(r"(^|_)(query|prompt|question|transcript|snippet|preview|title|summary|topic|referent|subject|utterance|phrase|content|text|body|answer|reply)"
                   r"(_clean|_raw)?$")
HARMLESS = {("core/knowledge/discovery/registry.py", "summary")}  # how long a search provider is left alone


def _texts_in(call: ast.Call) -> list[str]:
    """What a log call writes that is named like a text: whole, cut to a length, or with a default."""
    parts: list[ast.expr] = []
    for argument in call.args:
        parts += [v.value for v in argument.values if isinstance(v, ast.FormattedValue)] if isinstance(argument, ast.JoinedStr) else [argument]
    found = []
    for part in parts:
        while True:
            if isinstance(part, ast.Subscript) and isinstance(part.slice, ast.Slice):
                part = part.value
            elif isinstance(part, ast.BoolOp):
                part = part.values[0]
            elif isinstance(part, ast.IfExp):
                part = part.body
            elif isinstance(part, ast.Call) and isinstance(part.func, ast.Attribute) and part.func.attr in ("strip", "replace", "lower"):
                part = part.func.value
            elif isinstance(part, ast.Call) and isinstance(part.func, ast.Name) and part.func.id in ("str", "repr") and part.args:
                part = part.args[0]
            else:
                break
        name = part.attr if isinstance(part, ast.Attribute) else part.id if isinstance(part, ast.Name) else ""
        if isinstance(part, ast.Call) and isinstance(part.func, ast.Attribute) and part.func.attr == "get" and part.args and isinstance(part.args[0], ast.Constant):
            name = str(part.args[0].value)
        if TEXTS.search(name):
            found.append(ast.unparse(part))
    return found


def test_no_log_call_writes_a_text() -> None:
    """Write ``size(text)`` instead. A text that nobody typed, said or read goes into HARMLESS."""
    found, seen = [], 0
    for path in [ROOT / "main.py", *(p for folder in ("core", "mcp", "rag", "ui", "workers") for p in sorted((ROOT / folder).rglob("*.py")))]:
        source = path.read_text(encoding="utf-8")
        name = re.search(r"^_?logger = logging\.getLogger\(\"([^\"]+)", source, re.MULTILINE)
        if "log" not in source or (name and name[1] in OWN_FILES):
            continue
        where = path.relative_to(ROOT).as_posix()
        for call in ast.walk(ast.parse(source)):
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name) \
                    and call.func.value.id in ("logger", "log", "_logger", "logging") and call.func.attr in ("debug", "info", "warning", "error", "exception"):
                seen += 1
                found += [f"{where}:{call.lineno} {text}" for text in _texts_in(call) if (where, text) not in HARMLESS]
    assert seen > 500 and found == []
