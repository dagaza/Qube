"""
U26c: on a chat's first plain message, the model is told to say when a fact about the user isn't saved.

Later messages must not get the line: in them, models denied what the user had said earlier in the chat (UD118).
"""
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
from core.memory_filters import FIRST_MESSAGE_NOT_SAVED_SUFFIX  # noqa: E402
from core.prompt_blocks import build_prompt_blocks  # noqa: E402
from core.prompt_renderers import render_messages  # noqa: E402
from core.prompt_tiers import Dimension  # noqa: E402
from rag.store import DocumentStore  # noqa: E402
from tools.eval_instructions.runner import Bench, StubEngine  # noqa: E402

LINE = FIRST_MESSAGE_NOT_SAVED_SUFFIX.strip()
QUESTION = "What's my cat called?"


def _text(layout: str = "system_ok", **arguments) -> str:
    built = build_prompt_blocks(**{
        "execution_route": "NONE", "explicit_remember_active": False, "first_message": True, "current_date": "",
        "conversation_history": [{"role": "user", "content": QUESTION}], **arguments})
    return "\n".join(m["content"] for m in render_messages(built, layout))


@pytest.mark.parametrize("layout", ["system_ok", "short_system", "flatten_user"])
def test_a_first_message_gets_the_line_once_in_every_layout(layout) -> None:
    assert _text(layout).count(LINE) == 1
    assert LINE not in _text(layout, first_message=False)


def test_the_measured_wording() -> None:
    # Chosen by measurement (UD118); a change needs a new one.
    assert LINE == ("If the user asks for a fact about themselves that you haven't been given, "
                    "say you don't have it saved. Never guess it.")


def test_the_line_comes_last_in_the_system_message() -> None:
    assert _text().split("\n" + QUESTION)[0].endswith(LINE)


def test_it_is_off_unless_the_turn_asks_for_it() -> None:
    built = build_prompt_blocks(execution_route="NONE", explicit_remember_active=False, current_date="")
    assert FIRST_MESSAGE_NOT_SAVED_SUFFIX not in built.system_suffixes


def test_the_users_instructions_never_drop_it() -> None:
    assert LINE in _text(user_instructions="Be brief.", governed_dimensions=frozenset(Dimension))


def test_a_saved_fact_in_the_background_keeps_it() -> None:
    # Measured with facts attached: they are still used, and a near miss needs the line.
    assert LINE in _text(has_retrieval_sources=True, retrieval_wrapper_mode="background",
                         retrieval_context="--- [1]: memory ---\nmy dog is called Biscuit\n")


@pytest.mark.parametrize("arguments", [
    {"execution_route": "MEMORY"},
    {"execution_route": "MEMORY", "has_retrieval_sources": True, "retrieval_context": "--- [1]: a ---\nb\n"},
    {"execution_route": "RAG"},
    {"execution_route": "RAG", "has_retrieval_sources": True, "retrieval_context": "--- [1]: a ---\nb\n"},
    {"execution_route": "WEB"},
    {"execution_route": "WEB", "has_retrieval_sources": True, "retrieval_context": "--- [1]: a ---\nb\n"},
    {"explicit_remember_active": True},
    {"composer_conversation_ref": True},
    {"composer_diagnostics_attached": True},
    {"web_capability_blocked": True},
    {"rag_capability_blocked": True},
    {"file_search_active": True},
    {"narrative_active": True},
    {"explicit_web_empty_results": True},
    {"attached_document_missing": True},
], ids=lambda a: "_".join([next(iter(a)), str(next(iter(a.values()))), *(["sources"] if len(a) > 1 else [])]))
def test_only_plain_chat_gets_it(arguments) -> None:
    assert LINE not in _text(**arguments)


# ------------------------------------------------------------------ the turn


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
def bench(_app, tmp_path):
    return Bench(StubEngine("system_ok"), embedder=_Embedder(), store=DocumentStore(tmp_path / "l", expected_vector_dim=8, quiet=True),
                 db=DatabaseManager(str(tmp_path / "chats.db")), prompt_date=None)


def _turn(bench, session, text: str = QUESTION, **options) -> str:
    with patch.object(bench.worker.cognitive_router, "route", lambda *_a, **_k: {"route": "none", "strategy": "test"}):
        bench.worker.generate_response(text, session, **options)
    return "\n".join(str(m["content"]) for m in bench.engine.requests[-1]["messages"])


def test_the_first_message_of_a_chat_gets_it_and_the_next_does_not(bench) -> None:
    session = bench.db.create_session(title="u26c")
    assert LINE in _turn(bench, session)
    assert LINE not in _turn(bench, session, "And what's my dog called?")
    assert LINE in _turn(bench, bench.db.create_session(title="another"))


def test_a_long_chat_cut_to_one_message_is_not_a_new_one(bench) -> None:
    session = bench.db.create_session(title="u26c")
    for role, content in (("user", "My cat Pepper is ill."), ("assistant", "Call your vet.")):
        bench.db.add_message(session, role, content)
    with patch.object(bench.worker, "_bound_session_history", lambda history: history[-1:]):
        prompt = _turn(bench, session)
    assert "Pepper" not in prompt and LINE not in prompt


def test_a_first_message_with_a_chat_attached_does_not_get_it(bench) -> None:
    other = bench.db.create_session(title="cats")
    bench.db.add_message(other, "user", "My cat Pepper is ill.")
    chat = ComposerAttachment(kind="conversation", id=str(other), label="cats")
    with patch.object(llm_worker, "build_prompt_blocks", wraps=build_prompt_blocks) as built:
        prompt = _turn(bench, bench.db.create_session(title="u26c"), attachments=[chat])
    assert "Pepper" in prompt and LINE not in prompt
    assert built.call_args.kwargs["first_message"] is False
