"""The record of what was sent to which server (external inference plan, §5.17, C23a; CD25, CD79)."""
from __future__ import annotations

import ast
import json
import logging
import socket
import subprocess
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

import core.inference.client as client_module
from core import capabilities, policy
from core.inference import certificates, consent, egress, secrets
from core.inference.client import InferenceClient
from core.inference.connection_check import run_connection_test
from core.inference.connections import AuthSpec, InferenceConnection
from core.inference.discovery import list_models
from core.inference.errors import RequestFailed
from core.inference.stream_reader import StreamReader
from core.llm_execution_contract import PrimaryEngineTask
from core.policy import restrictions
from tests.external_engine_bench import ExternalBench
from tests.fixtures.fake_inference_server import FakeInferenceServer, Pause, completion, error, error_event, finish, reasoning, stream, text, usage
from tests.fixtures.made_up_policy import use_policy
from ui.views.settings.policy_notice import policy_text

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["ts", "try", "connection_id", "host", "locality", "model", "task", "request_bytes", "response_bytes", "prompt_tokens", "completion_tokens",
        "cached_tokens", "status", "error_kind", "duration_ms", "first_byte_ms"]
SECRET, WORDS, ANSWER = "a-made-up-key-9876", "zebra crossing tonight", "a purple umbrella"
PAYLOAD = {"model": "org/m", "messages": [{"role": "user", "content": WORDS}]}
TIMEOUTS = (2.0, 2.0)


@pytest.fixture
def server() -> Any:
    with FakeInferenceServer() as fake:
        yield fake


@pytest.fixture
def folder(_qube_app: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Any:
    """Logs in a folder of the test, and no waits."""
    monkeypatch.setattr(egress, "logs_dir", lambda: tmp_path)
    monkeypatch.setattr(egress._File, "told", False)
    monkeypatch.setattr(egress, "_file", None)
    monkeypatch.setattr(StreamReader, "_pause", lambda *_a: True)
    monkeypatch.setattr(client_module, "_wait", lambda *_a: True)
    yield tmp_path
    if egress._file:
        egress._file.close()


@pytest.fixture
def record(folder: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Switched on. Gives the lines, once there are so many."""
    monkeypatch.setattr(capabilities, "has_feature", lambda _feature: True)
    use_policy(monkeypatch, egress_record=True)

    def lines(count: int) -> list[dict[str, Any]]:
        until = time.monotonic() + 5
        while time.monotonic() < until:
            found = [json.loads(line) for line in egress.path().read_text(encoding="utf-8").splitlines()] if egress.path().exists() else []
            if len(found) >= count and not egress._open:
                break
            time.sleep(0.005)
        assert len(found) == count, found
        return found

    return lines


def _to(server: FakeInferenceServer, **values: Any) -> InferenceConnection:
    return InferenceConnection("made-up", "Made up", "auto", server.base_url, **values)


def _read(connection: InferenceConnection, payload: Any = PAYLOAD, **options: Any) -> None:
    reader = InferenceClient().stream_chat(connection, payload | {"stream": True}, timeouts=TIMEOUTS, **options)
    try:
        list(reader.events(lambda: False))
    finally:
        reader.close()


# ---------------------------------------------------------------- one line


def test_a_line_and_all_that_is_in_it(server: FakeInferenceServer, record: Any) -> None:
    server.reply = stream(Pause(0.05), text(ANSWER), finish(), {**usage(12, 3), "usage": {**usage(12, 3)["usage"], "prompt_tokens_details": {"cached_tokens": 5}}})
    _read(_to(server), task=egress.CHAT)
    (line,) = record(1)
    assert list(line) == KEYS
    assert datetime.fromisoformat(line["ts"]).utcoffset().total_seconds() == 0
    assert {k: line[k] for k in ("try", "connection_id", "host", "locality", "model", "task", "prompt_tokens", "completion_tokens", "cached_tokens", "status", "error_kind")} == {
        "try": 1, "connection_id": "made-up", "host": "127.0.0.1", "locality": "this_computer", "model": "org/m", "task": "chat",
        "prompt_tokens": 12, "completion_tokens": 3, "cached_tokens": 5, "status": 200, "error_kind": None}
    assert line["request_bytes"] == len(client_module.encode(server.requests[0].body)) and line["response_bytes"] > len(ANSWER)
    assert 40 <= line["first_byte_ms"] <= line["duration_ms"] < 2000


def test_the_first_piece_is_not_the_last(server: FakeInferenceServer, record: Any) -> None:
    server.reply = stream(text(ANSWER), Pause(0.2), text("more"), finish())
    _read(_to(server))
    (line,) = record(1)
    assert line["first_byte_ms"] < 150 and line["duration_ms"] >= 190


def test_a_reply_in_one_piece_and_a_page(server: FakeInferenceServer, record: Any) -> None:
    server.reply = completion(ANSWER, prompt_tokens=10)
    client = InferenceClient()
    client.complete(_to(server), PAYLOAD, timeouts=TIMEOUTS, task=PrimaryEngineTask.memory_extraction)
    client.get_json(_to(server), server.base_url + "/models", timeouts=TIMEOUTS)
    job, page = record(2)
    assert (job["task"], job["prompt_tokens"], job["status"], job["error_kind"]) == ("memory_extraction", 10, 200, None) and job["first_byte_ms"] is not None
    assert (page["task"], page["request_bytes"], page["model"], page["prompt_tokens"], page["status"]) == ("server_info", 0, None, None, 200) and page["response_bytes"] > 0


def test_a_model_without_the_path_of_its_file(server: FakeInferenceServer, record: Any) -> None:
    _read(_to(server), PAYLOAD | {"model": "/srv/somebody/models/m.gguf"})
    assert record(1)[0]["model"] == "m.gguf" and "somebody" not in egress.path().read_text()


# ---------------------------------------------------------------- each try, however it ends


def test_each_try_has_a_line(server: FakeInferenceServer, record: Any) -> None:
    server.replies.extend([error(503), error(429)])
    _read(_to(server))
    assert [(line["try"], line["status"], line["error_kind"]) for line in record(3)] == [(1, 503, "ServerError"), (2, 429, "RateLimited"), (3, 200, None)]


def test_a_field_that_was_refused_is_a_try_too(server: FakeInferenceServer, record: Any) -> None:
    server.rejected_params = ("stream_options", "top_k")
    _read(_to(server), PAYLOAD | {"top_k": 5}, model="org/m", trial={})
    found = record(3)
    assert [line["status"] for line in found] == [400, 400, 200] and found[-1]["error_kind"] is None and all(line["error_kind"] for line in found[:2])
    assert found[0]["error_kind"] == "UnsupportedParam"


def test_a_token_that_was_refused(server: FakeInferenceServer, record: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    tokens = iter(["made-up-old", "made-up-new"])
    monkeypatch.setattr(client_module, "_signature", lambda *_a: {"Authorization": f"Bearer {next(tokens)}"})
    server.replies.append(error(401))
    _read(_to(server, auth=AuthSpec("token_command", command=("made-up",))))
    assert [(line["status"], line["error_kind"]) for line in record(2)] == [(401, "AuthRejected"), (200, None)]
    assert "made-up-old" not in egress.path().read_text(encoding="utf-8")


@pytest.mark.parametrize(("reply", "kind", "status"), [
    (stream(text(ANSWER), end="dropped"), "Incomplete", 200), (stream(text(ANSWER), end="clean"), "Incomplete", 200), (stream(text(ANSWER), error_event(f"{WORDS} is too rude")), "StreamError", 200),
    (error(401, f"{SECRET} is wrong"), "AuthRejected", 401), (error(400, WORDS), "Refused", 400), (stream(text(ANSWER), finish("length")), None, 200),
])
def test_how_a_try_ended(server: FakeInferenceServer, record: Any, reply: Any, kind: Any, status: int) -> None:
    server.reply = reply
    try:
        _read(_to(server))
    except RequestFailed:
        pass
    (line,) = record(1)
    assert (line["error_kind"], line["status"]) == (kind, status)


def test_an_answer_that_is_no_json(server: FakeInferenceServer, record: Any) -> None:
    server.reply = error(200, shape="html")
    with pytest.raises(RequestFailed):
        InferenceClient().complete(_to(server), PAYLOAD, timeouts=TIMEOUTS)
    assert (record(1)[0]["error_kind"], record(1)[0]["status"]) == ("Unreadable", 200)


def test_nobody_answers(record: Any) -> None:
    with socket.socket() as taken:  # bound, and nobody listens
        taken.bind(("127.0.0.1", 0))
        gone = InferenceConnection("gone", "Gone", "auto", f"http://127.0.0.1:{taken.getsockname()[1]}/v1")
        with pytest.raises(RequestFailed):
            InferenceClient().get_json(gone, gone.base_url + "/models", timeouts=(20.0, 2.0))  # Windows takes 2 s to say so
    (line,) = record(1)
    assert (line["error_kind"], line["status"], line["response_bytes"], line["first_byte_ms"]) == ("Unreachable", None, 0, None)


@pytest.mark.parametrize("finished", [False, True])
def test_stop(server: FakeInferenceServer, record: Any, finished: bool) -> None:
    server.reply = stream(text(ANSWER), *([finish()] if finished else []), Pause(0.1), text("more"), text("more"), gap=0.02)
    reader = InferenceClient().stream_chat(_to(server), PAYLOAD | {"stream": True}, timeouts=TIMEOUTS)
    for event in reader.events(lambda: False):
        if type(event).__name__ == ("Finish" if finished else "Content"):
            break
    reader.close()
    assert record(1)[0]["error_kind"] == (None if finished else "Stopped")


def test_what_never_left_has_no_line(server: FakeInferenceServer, record: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    client, chat = InferenceClient(), {"messages": []}
    monkeypatch.setattr(consent, "check", lambda _c: (_ for _ in ()).throw(RequestFailed(client_module.Failure("NotAgreed", "no"))))
    for connection in (_to(server), _to(server, auth=AuthSpec("bearer")), replace(_to(server), base_url="http://8.8.8.8/v1")):
        with pytest.raises(RequestFailed):
            client.complete(connection, chat, timeouts=TIMEOUTS)
    monkeypatch.undo()
    assert server.connections == 0


def test_a_certificate_file_that_is_gone(record: Any, monkeypatch: pytest.MonkeyPatch, folder: Path) -> None:
    monkeypatch.setattr(consent, "check", lambda _c: None)
    connection = InferenceConnection("x", "X", "auto", "https://127.0.0.1:1/v1", ca_file=str(folder / "gone.pem"))
    with pytest.raises(RequestFailed) as failed:
        InferenceClient().complete(connection, PAYLOAD, timeouts=TIMEOUTS)
    assert failed.value.failure.kind == "CaFileUnusable" and not egress.path().exists() and not egress._open


# ---------------------------------------------------------------- nothing that doesn't belong there


def test_nothing_of_the_users_nor_of_the_servers_words(server: FakeInferenceServer, record: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(secrets, "resolve", lambda *_a, **_k: SECRET)
    connection = _to(server, auth=AuthSpec("bearer"))
    server.replies.extend([
        stream(reasoning(f"{ANSWER}?"), text(ANSWER), finish()), error(400, f"You said: {WORDS}", code=SECRET, param=WORDS), stream(text(ANSWER), error_event(WORDS, code=SECRET)),
        stream({**text(ANSWER), "model": WORDS}, finish(WORDS)),
    ])
    for _ in range(4):
        try:
            _read(connection)
        except RequestFailed:
            pass
    record(4)
    raw = egress.path().read_text(encoding="utf-8")
    assert server.requests[0].headers["Authorization"] == f"Bearer {SECRET}"
    for hidden in (SECRET, *WORDS.split(), *ANSWER.split()[1:], "Bearer", str(server.port)):
        assert hidden not in raw


# ---------------------------------------------------------------- who asks for it


@pytest.mark.parametrize(("wanted", "licensed", "written"), [(True, True, True), (True, False, False), (False, True, False)])
def test_only_a_policy_with_a_licence_has_it(
    server: FakeInferenceServer, folder: Path, monkeypatch: pytest.MonkeyPatch, wanted: bool, licensed: bool, written: bool,
) -> None:
    monkeypatch.setattr(capabilities, "has_feature", lambda _feature: licensed)
    use_policy(monkeypatch, egress_record=wanted)
    InferenceClient().get_json(_to(server), server.base_url + "/models", timeouts=TIMEOUTS)
    assert egress.path().exists() is written is restrictions.records_egress()
    assert ("in the file logs/inference_egress.jsonl in Qube's folder, and Qube doesn't send it anywhere." in policy_text(policy.state())) is written, "the user is told"


def test_the_place_in_the_notice_is_the_right_one() -> None:
    from core.paths import logs_dir, user_data_root

    assert (logs_dir() / egress.FILE_NAME).relative_to(user_data_root()).as_posix() == "logs/inference_egress.jsonl"


def test_every_caller_says_what_its_request_is_for() -> None:
    calls = 0
    for path in (p for part in ("core", "workers", "ui") for p in (ROOT / part).rglob("*.py")):
        if "inference_client" not in (source := path.read_text(encoding="utf-8")):
            continue
        for call in (n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)):
            if call.func.attr in ("stream_chat", "complete") and ast.unparse(call.func.value) == "inference_client":
                calls += 1
                assert "task" in [k.arg for k in call.keywords], f"{path.name}:{call.lineno}"
    assert calls == 7


@pytest.fixture(scope="module")
def _bench(_qube_app: Any, tmp_path_factory: pytest.TempPathFactory) -> Any:
    with FakeInferenceServer() as fake:
        yield ExternalBench(fake, tmp_path_factory.mktemp("egress"))


def test_what_qube_asks_for(_bench: ExternalBench, record: Any) -> None:
    _bench.reset()
    worker = _bench.worker

    def tasks() -> set[str]:
        return {json.loads(line)["task"] for line in egress.path().read_text().splitlines()} if egress.path().exists() else set()

    assert _bench.ask().saved_reply == "Hello there."
    assert "chat" in tasks() and tasks() <= {"chat", "server_info"}
    worker.notify_active_session_changed("another")
    until = time.monotonic() + 5
    while "kv_hint" not in tasks() and time.monotonic() < until:
        time.sleep(0.01)
    worker.generate_with_progress(task=PrimaryEngineTask.deep_research_synthesis, system="s", user="u")
    _bench.server.reply = completion("Fine.")
    for task in (PrimaryEngineTask.memory_extraction, PrimaryEngineTask.deep_research_decompose):
        worker.generate(task=task, system="s", user="u")
    _bench.server.reply = stream(text("OK"), finish())
    run_connection_test(replace(worker.connection, model="test-model"))
    list_models(worker.connection)
    assert tasks() == {"chat", "kv_hint", "deep_research_synthesis", "deep_research_decompose", "memory_extraction", "test", "server_info"}


# ---------------------------------------------------------------- the file


def test_a_record_that_can_not_be_written_stops_nothing(server: FakeInferenceServer, record: Any, folder: Path, caplog: pytest.LogCaptureFixture) -> None:
    egress.path().mkdir()  # something else has its name
    for _ in range(3):
        _read(_to(server))
    until = time.monotonic() + 5
    while egress._open and time.monotonic() < until:
        time.sleep(0.005)
    assert len(server.requests) == 3 and caplog.text.count("can't be written") == 1 and str(folder) not in caplog.text


def test_no_folder_for_it(server: FakeInferenceServer, record: Any, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    def refused() -> Path:
        raise PermissionError("no")

    monkeypatch.setattr(egress, "logs_dir", refused)
    InferenceClient().get_json(_to(server), server.base_url + "/models", timeouts=TIMEOUTS)
    assert caplog.text.count("can't be written") == 1


def _lines(server: FakeInferenceServer, count: int) -> None:
    for _ in range(count):
        InferenceClient().get_json(_to(server), server.base_url + "/models", timeouts=TIMEOUTS)


def test_it_doesn_t_grow_without_end(server: FakeInferenceServer, record: Any, folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(egress, "_LARGEST", 1000)
    monkeypatch.setattr(egress, "_KEPT", 2)
    _lines(server, 12)
    assert sorted(p.name for p in folder.iterdir()) == ["inference_egress.jsonl", "inference_egress.jsonl.1", "inference_egress.jsonl.2"]
    assert all(p.stat().st_size <= 1000 for p in folder.iterdir())


def test_a_file_that_somebody_has_open_goes_on(server: FakeInferenceServer, record: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows doesn't rename one then."""
    def busy(self: Any) -> None:
        self.stream.close()
        self.stream = None
        raise PermissionError("in use")

    monkeypatch.setattr(egress, "_LARGEST", 1000)
    monkeypatch.setattr(logging.handlers.RotatingFileHandler, "doRollover", busy)
    _lines(server, 6)
    record(6)


def test_the_user_deletes_it(server: FakeInferenceServer, record: Any) -> None:
    _lines(server, 2)
    record(2)
    if sys.platform == "win32":  # which only deletes a file that is closed
        egress._file.close()
    egress.path().unlink()
    _lines(server, 1)
    record(1)


def test_what_is_on_its_way_when_qube_closes(folder: Path) -> None:
    program = f"""
import sys, time; sys.path.insert(0, {str(ROOT)!r})
from pathlib import Path
from core import capabilities
from core.inference import egress
from core.inference.client import InferenceClient
from core.inference.connections import InferenceConnection
from core.policy import restrictions
from tests.fixtures.fake_inference_server import FakeInferenceServer, Pause, stream, text
restrictions.records_egress = lambda: True
egress.logs_dir = lambda: Path({str(folder)!r})
server = FakeInferenceServer().__enter__()
server.reply = stream(text("a"), Pause(60))
reader = InferenceClient().stream_chat(InferenceConnection("x", "X", "auto", server.base_url), {{"messages": []}}, timeouts=(5, 60), task="chat")
for event in reader.events(lambda: False):
    if type(event).__name__ == "Content": break
"""
    subprocess.run([sys.executable, "-c", program], cwd=ROOT, timeout=60, check=True)
    (line,) = [json.loads(line) for line in egress.path().read_text().splitlines()]
    assert (line["task"], line["error_kind"], line["status"]) == ("chat", "QubeClosed", 200) and line["response_bytes"] > 0
