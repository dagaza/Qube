"""Recorded replies of real servers, and the tool that records them (external inference plan, C1b)."""
from __future__ import annotations

import json

import pytest

from tests.fixtures.fake_inference_server import FakeInferenceServer, error, finish, stream, text
from tools.capture_inference_stream import CASES, FOLDER, main, read_capture, short_model_name

CAPTURES = sorted(FOLDER.glob("*.sse"))


def _events(raw: bytes) -> list:
    data = [line[len(b"data:"):].strip() for line in raw.split(b"\n") if line.startswith(b"data:")]
    return [d.decode() if d == b"[DONE]" else json.loads(d) for d in data]


def test_there_are_captures() -> None:
    assert CAPTURES


@pytest.mark.parametrize("path", CAPTURES, ids=lambda p: p.stem)
def test_a_capture_is_whole(path) -> None:
    meta, raw = read_capture(path)
    assert path.name.startswith("-".join((meta["server"], meta["version"], meta["model"], meta["case"])))
    assert meta["content_type"].startswith("text/event-stream") and b"\r" not in raw
    *events, last = _events(raw)
    assert last == "[DONE]"
    reasons = [c["finish_reason"] for e in events for c in e["choices"] if c.get("finish_reason")]
    assert reasons == ["length" if meta["case"] == "cut" else "stop"]


def _capture(server, folder, *more: str, model: str = "publisher/some-model") -> int:
    return main(["--server", "fake", "--version", "1.0", "--model", model, "--base-url", server.base_url, "--out", str(folder), *more])


def test_the_tool_keeps_the_bytes_as_they_came(tmp_path) -> None:
    with FakeInferenceServer() as server:
        server.reply = stream(b": ping\n\n", text("Café"), finish(), prefix="data:")
        assert _capture(server, tmp_path, "--cases", "plain", "--extra", '{"reasoning_effort": "none"}', "--tag", "off") == 0
        (request,) = server.requests
    meta, raw = read_capture(tmp_path / "fake-1.0-some-model-plain-off.sse")
    assert raw.startswith(b": ping\n\ndata:{") and "Café".encode() in raw and raw.endswith(b"data:[DONE]\n\n")
    assert request.body == {"model": "publisher/some-model", "stream": True, "temperature": 0, **CASES["plain"], "reasoning_effort": "none"}
    assert meta["request"] == {**request.body, "model": "some-model"} and meta["content_type"] == "text/event-stream"


@pytest.mark.parametrize("model", ["/home/someone/models/some-model.gguf", "C:\\Users\\someone\\some-model.gguf"])
def test_a_model_s_path_is_not_kept(tmp_path, model) -> None:
    with FakeInferenceServer() as server:
        server.reply = stream({**text("Hi"), "model": model}, finish())
        assert _capture(server, tmp_path, "--cases", "sum", model=model) == 0
    (path,) = tmp_path.iterdir()
    assert short_model_name(model) == "some-model.gguf" and b"someone" not in path.read_bytes()


def test_a_private_reply_is_not_written(tmp_path) -> None:
    with FakeInferenceServer() as server:
        server.reply = stream(text("I read /home/someone/notes"), finish())
        with pytest.raises(ValueError, match="private"):
            _capture(server, tmp_path, "--cases", "sum")
    assert list(tmp_path.iterdir()) == []


def test_an_error_is_told_and_not_written(tmp_path, capsys) -> None:
    with FakeInferenceServer() as server:
        server.reply = error(404, "no such model")
        assert _capture(server, tmp_path) == 1
    assert "no such model" in capsys.readouterr().err and list(tmp_path.iterdir()) == []
