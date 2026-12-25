"""The window an external server reports for its loaded model bounds the prompt (external inference plan, C2c; CV37, CD35)."""
from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from core.composer_attachments import ComposerAttachment
from core.inference.connections import LMSTUDIO_ID, OLLAMA_ID, InferenceConnection
from core.inference.discovery import loaded_window
from tests.external_engine_bench import ExternalBench
from tests.fixtures.fake_inference_server import FakeInferenceServer, error
from workers.deep_research_worker import DeepResearchWorker

SETTING = 32_000
DOCUMENT = "contract.md"
TASK = "Summarise this document."


def _ps(*rows: tuple[str, object]) -> dict:
    return {"/api/ps": {"models": [{"name": name, "model": name, "context_length": window} for name, window in rows]}}


def _lms(*rows: tuple[str, str, object]) -> dict:
    """LM Studio 0.4.9's list: ``loaded_context_length`` is there only while a model is loaded."""
    return {"/api/v0/models": {"data": [
        {"id": name, "type": kind, "state": "loaded" if window else "not-loaded", "max_context_length": 131_072}
        | ({"loaded_context_length": window} if window else {})
        for name, kind, window in rows
    ]}}


@pytest.fixture(scope="module")
def _bench(_qube_app, tmp_path_factory):
    with FakeInferenceServer() as server:
        bench = ExternalBench(server, tmp_path_factory.mktemp("window"))
        text = "The rent and the garden are described in this note. " * 10
        bench.worker.store.add_chunks(
            [{"vector": [0.35] * 8, "text": f"Passage-{i:03d}. {text}", "source": DOCUMENT, "chunk_id": i} for i in range(150)]
        )
        yield bench


@pytest.fixture
def bench(_bench):
    _bench.reset()
    _bench.worker.context_window = SETTING
    _bench.worker._server_window = None
    _bench.connect("ollama", "qwen3:0.6b", OLLAMA_ID)
    return _bench


def _tokens(request) -> int:
    return sum(len(str(m["content"])) for m in request.body["messages"]) // 4


def _summarise(bench):
    turn = bench.ask(TASK, attachments=[ComposerAttachment(kind="file", id=DOCUMENT, label=DOCUMENT)])
    return bench.server.requests[-1], [n["kind"] for n in turn.notices]


# ---------------------------------------------------------------- what the servers tell


@pytest.mark.parametrize(
    ("server_type", "model", "pages", "window"),
    [
        ("ollama", "qwen3:0.6b", _ps(("gemma3:4b", 8192), ("qwen3:0.6b", 4096)), 4096),
        ("ollama", "mine", _ps(("mine:latest", 4096)), 4096),
        ("ollama", "hf.co/a/b", _ps(("hf.co/a/b:latest", 4096)), 4096),
        ("ollama", "qwen3:0.6b", _ps(("gemma3:4b", 8192)), None),
        ("ollama", "", _ps(("gemma3:4b", 8192)), None),
        ("ollama", "a", _ps(), None),
        ("lmstudio", "", _lms(("a", "llm", None), ("b", "vlm", 8192), ("c", "embeddings", 512)), 8192),
        ("lmstudio", "", _lms(("a", "llm", 4096), ("b", "llm", 8192)), 4096),
        ("lmstudio", "b", _lms(("a", "llm", 4096), ("b", "llm", 8192)), 8192),
        ("lmstudio", "a", _lms(("a", "llm", None), ("b", "llm", 8192)), None),
        ("lmstudio", "gone", _lms(("a", "llm", 4096)), 4096),
        ("llamacpp", "a", _ps(("a", 4096)) | _lms(("a", "llm", 4096)), None),
    ],
)
def test_which_window_counts(server_type, model, pages, window) -> None:
    with FakeInferenceServer() as server:
        server.pages.update(pages)
        assert loaded_window(InferenceConnection("x", "X", server_type, server.base_url, model)) == window


@pytest.mark.parametrize("window", [0, -1, "4096", 4096.0, True, None, [4096]])
def test_a_strange_window_is_none(window) -> None:
    with FakeInferenceServer() as server:
        server.pages.update(_ps(("a:latest", window)))
        assert loaded_window(InferenceConnection("x", "X", "ollama", server.base_url, "a")) is None


@pytest.mark.parametrize("page", [error(500), [], {"models": "a"}, {"models": [None, 5]}, {"models": None}])
def test_a_strange_answer_is_none(page) -> None:
    with FakeInferenceServer() as server:
        server.pages["/api/ps"] = page
        assert loaded_window(InferenceConnection("x", "X", "ollama", server.base_url, "a")) is None
    assert loaded_window(InferenceConnection("x", "X", "ollama", server.base_url, "a")) is None  # and with nobody there


# ---------------------------------------------------------------- what reaches the model


def test_a_small_window_gets_passages_and_the_notice(bench) -> None:
    bench.server.pages.update(_ps(("qwen3:0.6b", 4096)))
    request, notices = _summarise(bench)
    assert _tokens(request) <= 4096
    assert "document_partial" in notices


def test_a_long_chat_fits_a_small_window(bench) -> None:
    session = bench.new_session()
    for i in range(4):
        bench.db.add_message(session, "user", f"Question {i}. " + "Some words about plants. " * 150)
        bench.db.add_message(session, "assistant", f"Answer {i}. " + "Some words about soil. " * 150)
    bench.ask("And the last thing?", session)
    assert _tokens(bench.server.requests[-1]) > 4096
    bench.server.pages.update(_ps(("qwen3:0.6b", 4096)))
    bench.ask("And the last thing?", session)
    assert _tokens(bench.server.requests[-1]) <= 4096


@pytest.mark.parametrize("pages", [{}, _ps(), _ps(("qwen3:0.6b", 131_072)), {"/api/ps": error(500)}], ids=["no page", "not loaded", "larger", "error"])
def test_otherwise_the_setting_counts_as_before(bench, monkeypatch, pages) -> None:
    bench.server.pages.update(pages)
    request, notices = _summarise(bench)
    monkeypatch.setattr(bench.worker, "refresh_server_window", lambda: None)
    before, _ = _summarise(bench)
    assert request.body == before.body and "Passage-149" in str(request.body)
    assert "document_partial" not in notices


def test_a_smaller_setting_stays(bench) -> None:
    bench.worker.context_window = 2048
    bench.server.pages.update(_ps(("qwen3:0.6b", 4096)))
    bench.worker.refresh_server_window()
    assert bench.worker._active_context_window() == bench.worker.active_context_window() == 2048


def test_a_slow_answer_costs_half_a_second_at_most(bench) -> None:
    def slow(handler, _body) -> None:
        handler.pause(3)

    bench.server.pages["/api/ps"] = slow
    started = time.monotonic()
    bench.worker.refresh_server_window()
    assert time.monotonic() - started < 0.8  # 0.5, and room for a busy computer
    assert bench.worker._active_context_window() == SETTING


def test_a_window_that_is_no_longer_reported_stops_counting(bench) -> None:
    bench.server.pages.update(_ps(("qwen3:0.6b", 4096)))
    bench.worker.refresh_server_window()
    bench.server.pages.update(_ps())  # unloaded: it may come back with another window
    bench.worker.refresh_server_window()
    assert bench.worker._active_context_window() == SETTING


def test_the_window_belongs_to_one_server_and_model(bench) -> None:
    bench.server.pages.update(_ps(("qwen3:0.6b", 4096)))
    bench.worker.refresh_server_window()
    assert bench.worker._active_context_window() == bench.worker.active_context_window() == 4096
    bench.connect("ollama", "gemma3:4b", OLLAMA_ID)
    assert bench.worker._active_context_window() == bench.worker.active_context_window() == SETTING
    bench.connect("lmstudio", "", LMSTUDIO_ID)
    assert bench.worker._active_context_window() == SETTING


def test_the_built_in_engine_asks_nobody_and_ignores_it(bench, monkeypatch) -> None:
    bench.server.pages.update(_ps(("qwen3:0.6b", 4096)))
    bench.worker.refresh_server_window()
    asked = len(bench.server.page_requests)
    monkeypatch.setattr(bench.worker, "engine_mode", "internal")
    bench.worker.refresh_server_window()
    assert len(bench.server.page_requests) == asked
    assert bench.worker._active_context_window() == bench.worker.active_context_window() == SETTING


def test_deep_research_asks_for_itself(bench) -> None:
    bench.server.pages.update(_ps(("qwen3:0.6b", 4096)))
    assert DeepResearchWorker._synthesis_n_ctx(SimpleNamespace(_synthesis_llm=bench.worker)) == 4096
