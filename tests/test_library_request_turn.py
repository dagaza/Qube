"""With library search on, a clear request for the user's documents searches them (user instructions plan, U27b)."""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import workers.llm_worker as llm_worker  # noqa: E402
from core.composer_attachments import ComposerAttachment  # noqa: E402
from core.database import DatabaseManager  # noqa: E402
from core.memory_filters import (  # noqa: E402
    LIBRARY_INSUFFICIENT_SUFFIX,
    MEMORY_INSUFFICIENT_SUFFIX,
    RAG_CAPABILITY_DISABLED_SUFFIX,
)
from rag.store import DocumentStore  # noqa: E402
from tests.test_search_requests import CONTRACT, PASTED  # noqa: E402
from tools.eval_instructions.runner import Bench, StubEngine  # noqa: E402

REQUEST = "What does the lease say about pets?"
PASSAGE = "One cat is allowed. Dogs need the landlord's consent."


class _Embedder:
    vector_dim = expected_vector_dim = 8
    active_mode_id = "balanced"

    def embed(self, texts):
        return np.ones((len(texts), 8), dtype=np.float32)

    embed_queries = embed

    def embed_query(self, _text):
        return np.ones(8, dtype=np.float32)


@pytest.fixture(scope="module")
def _app():
    from PyQt6.QtCore import QCoreApplication

    yield QCoreApplication.instance() or QCoreApplication([])


@pytest.fixture
def turn(_app, tmp_path, monkeypatch):
    bench = Bench(StubEngine("system_ok"), embedder=_Embedder(),
                  store=DocumentStore(tmp_path / "l", expected_vector_dim=8, quiet=True),
                  db=DatabaseManager(str(tmp_path / "chats.db")), prompt_date=None)
    worker = bench.worker
    worker.USE_COGNITIVE_ROUTER = True
    worker.mcp_auto_enabled = worker.mcp_internet_enabled = False
    searches: list[str] = []

    def rag_search(query, *_args, **_options):
        searches.append(query)
        if turn.found:
            source = {"id": 1, "type": "rag", "filename": "lease.md", "content": PASSAGE, "chunk_id": "c1"}
            context = f"--- [1]: lease.md ---\n{PASSAGE}\n"
            return {"llm_context": context, "sources": [source], "sufficiency": "sufficient"}
        return {"llm_context": "", "sources": [], "sufficiency": "insufficient"}

    monkeypatch.setattr(llm_worker, "rag_search", rag_search)

    def turn(text, *, route="none", library=True, history=(), attachments=None, prior=None):
        worker.mcp_rag_enabled = library
        session = bench.db.create_session(title="u27b")
        for role, content in history:
            bench.db.add_message(session, role, content)
        if prior:
            worker._prior_execution_route_by_session[str(session)] = prior
        searches.clear()
        with patch.object(worker.cognitive_router, "route", lambda *_a, **_k: {"route": route, "strategy": "test"}):
            worker.generate_response(text, session, **({"attachments": attachments} if attachments else {}))
        return "\n".join(str(m["content"]) for m in bench.engine.requests[-1]["messages"]), list(searches)

    turn.found = True
    return turn


@pytest.mark.parametrize("route", ["none", "memory", "rag", "hybrid"])
def test_a_clear_request_searches_the_library(turn, route) -> None:
    prompt, searches = turn(REQUEST, route=route)
    assert searches and PASSAGE in prompt


def test_memory_is_kept_when_the_router_chose_it(turn) -> None:
    with patch.object(llm_worker, "memory_search", wraps=llm_worker.memory_search) as memory:
        turn(REQUEST, route="memory")
    assert any(call.kwargs.get("include_knowledge", True) for call in memory.call_args_list)


@pytest.mark.parametrize("text", [
    "How do I make a PDF smaller?", "Tell me a joke.", "Remember that the lease says no dogs.",
])
def test_other_messages_do_not(turn, text) -> None:
    assert turn(text)[1] == []


def test_the_library_switch_is_respected(turn) -> None:
    prompt, searches = turn(REQUEST, library=False)
    assert searches == [] and RAG_CAPABILITY_DISABLED_SUFFIX.strip() in prompt


def test_an_attached_chat_comes_first(turn) -> None:
    chat = ComposerAttachment(kind="conversation", id="missing", label="cats")
    assert turn(REQUEST, attachments=[chat])[1] == []


def test_when_nothing_is_found_the_model_is_told(turn) -> None:
    turn.found = False
    prompt, searches = turn(REQUEST)
    assert searches and LIBRARY_INSUFFICIENT_SUFFIX.strip() in prompt


@pytest.mark.parametrize("library", [True, False])
@pytest.mark.parametrize(("history", "text"), [
    (PASTED, "What does the contract say about notice?"),
    ((), "What does the contract say about notice?\n\n" + CONTRACT),
])
def test_a_text_in_the_chat_is_answered_from_the_chat(turn, library, history, text) -> None:
    prompt, searches = turn(text, library=library, history=history)
    assert searches == []
    assert LIBRARY_INSUFFICIENT_SUFFIX.strip() not in prompt and RAG_CAPABILITY_DISABLED_SUFFIX.strip() not in prompt


def test_the_routers_own_search_does_not_deny_a_text_in_the_chat(turn, monkeypatch) -> None:
    turn.found = False
    monkeypatch.setattr(llm_worker, "memory_search", lambda *_a, **_k: {
        "memory_context": "", "memory_sources": [], "sufficiency": "insufficient"})
    prompt, searches = turn("What does the contract say about notice?", route="hybrid", history=PASTED)
    assert searches
    assert LIBRARY_INSUFFICIENT_SUFFIX.strip() not in prompt and MEMORY_INSUFFICIENT_SUFFIX.strip() not in prompt


def test_a_second_question_about_the_same_document_searches_again(turn) -> None:
    history = [("user", REQUEST), ("assistant", "The lease allows one cat. " * 20)]
    text = "What does the lease say about heating?"
    assert turn(text, history=history, prior="RAG")[1]
    assert turn(text, history=history)[1] == []
