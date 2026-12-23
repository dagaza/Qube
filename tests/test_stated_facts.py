"""U26b (UV135, UD116): facts the user asked Qube to remember reach a plain chat turn when they bear on the question.

A store of its own, vectors and relevance scores set by hand, and worker turns with a stub engine. The facts are made up.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import core.reindex_state as reindex_state  # noqa: E402
import core.stated_facts as stated_facts  # noqa: E402
from core.database import DatabaseManager  # noqa: E402
from core.explicit_memory import explicit_fact, new_fact_payload  # noqa: E402
from core.knowledge.ranking import library_memory_gate, rerank  # noqa: E402
from core.knowledge.ranking.sufficiency import assess_sufficiency  # noqa: E402
from core.stated_facts import KEEP_SCORE, MAX_FACTS, SIMILARITY_CUTS, add_stated_facts, find_stated_facts  # noqa: E402
from rag.store import DocumentStore  # noqa: E402
from tools.eval_instructions.runner import Bench, StubEngine  # noqa: E402

_DIM = 16
QUESTION = "Where is my dentist?"
KNOWLEDGE = "qube_memory::knowledge::knowledge"


def _at(similarity: float) -> np.ndarray:
    """A unit vector with this similarity to the question's."""
    v = np.zeros(_DIM, dtype=np.float32)
    v[0], v[1] = similarity, np.sqrt(max(0.0, 1 - similarity**2))
    return v


class _Embedder:
    vector_dim = expected_vector_dim = _DIM
    active_mode_id = "balanced"

    def embed(self, texts):
        return np.stack([_at(1.0) for _ in texts])

    embed_queries = embed

    def embed_query(self, _text):
        return _at(1.0)


@pytest.fixture
def store(tmp_path):
    return DocumentStore(tmp_path / "lance", expected_vector_dim=_DIM, quiet=True)


def _add(store, fact: str, similarity: float = 0.9, *, source: str = KNOWLEDGE, **changes) -> None:
    payload = new_fact_payload(explicit_fact(fact, f"Remember that {fact}"), origin="user_stated", cluster="c",
                               session_id="s", source_message_ids=[], links_to_document_ids=[], now_ts=1)
    payload.update(changes)
    store.table.add([{"text": json.dumps(payload), "vector": _at(similarity), "source": source, "chunk_id": 0}])


@pytest.fixture
def scores():
    """Relevance by a word in the fact; everything else scores -11."""
    given: dict[str, float] = {}

    def gate(_question, passages, thresholds, *, calibration):
        assert calibration == "memory"
        values = tuple(next((s for word, s in given.items() if word in p), -11.0) for p in passages)
        result = assess_sufficiency(values, thresholds)
        return library_memory_gate.GateResult(values, result.kept_indices, result, thresholds, 0.0)

    with (patch.object(library_memory_gate, "gate_passages", gate),
          patch.object(rerank, "unavailable_reason", lambda _q=None: None)):
        yield given


@pytest.fixture
def no_relevance_model():
    with (patch.object(library_memory_gate, "gate_passages", lambda *_a, **_k: None),
          patch.object(rerank, "unavailable_reason", lambda _q=None: rerank.SKIP_MODEL_MISSING)):
        yield


def _found(store, *, mode="balanced", question=QUESTION) -> list[str]:
    return [s["content"] for s in find_stated_facts(question, _at(1.0), store, mode_id=mode)]


# ------------------------------------------------------------------ which facts


def test_the_measured_cut_offs() -> None:
    # Chosen by measurement (UD116); a change needs a new one.
    assert KEEP_SCORE == -2.0
    assert SIMILARITY_CUTS == {"fast": 0.70, "balanced": 0.84, "power": 0.66}


def test_facts_from_documents_do_not_crowd_out_the_users(store, scores) -> None:
    scores["dentist"] = 6.0
    for i in range(stated_facts.CANDIDATES + 2):
        _add(store, f"the brochure lists clinic {i}", 0.99, origin="document_derived")
    _add(store, "my dentist is on Mill Street", 0.5)
    assert _found(store) == ["my dentist is on Mill Street"]


def test_the_cut_off_and_the_order(store, scores) -> None:
    for word, score in (("ferry", KEEP_SCORE), ("dentist", 6.0), ("kite", KEEP_SCORE - 0.01), ("piano", 1.0)):
        _add(store, f"my {word} is on Mill Street")
        scores[word] = score
    assert _found(store) == [f"my {w} is on Mill Street" for w in ("dentist", "piano", "ferry")]


def test_at_most_three(store, scores) -> None:
    scores["dentist"] = 5.0
    for i in range(5):
        _add(store, f"my dentist number {i} is on Mill Street")
    assert len(_found(store)) == MAX_FACTS == 3


@pytest.mark.parametrize("row", [
    {"origin": "document_derived"},
    {"origin": "system_derived"},
    {"source": "qube_memory::context::context"},
    {"source": "qube_memory::episode::s1"},
    {"source": "notes.pdf"},
    {"expires_at": 5},
    {"preference_kind": "presentation"},
])
def test_what_stays_out(store, scores, row) -> None:
    scores["dentist"] = 9.0
    _add(store, "my dentist is on Mill Street", **row)
    assert _found(store) == []


def test_a_document_that_quotes_the_mark_stays_out(store, scores) -> None:
    scores["dentist"] = 9.0
    _add(store, 'my dentist wrote "origin": "user_stated" on the form', origin="document_derived")
    assert _found(store) == []


def test_a_requested_fact_that_was_promoted_is_still_found(store, scores) -> None:
    scores["dentist"] = 9.0
    _add(store, "my dentist is on Mill Street", source="qube_memory::preference::knowledge")
    assert _found(store) == ["my dentist is on Mill Street"]


@pytest.mark.parametrize("mode", sorted(SIMILARITY_CUTS))
def test_without_the_relevance_model_each_search_model_has_its_own_cut(store, no_relevance_model, mode) -> None:
    _add(store, "just above", SIMILARITY_CUTS[mode] + 0.01)
    _add(store, "just below", SIMILARITY_CUTS[mode] - 0.01)
    assert _found(store, mode=mode) == ["just above"]


def test_a_custom_search_model_without_the_relevance_model_adds_nothing(store, no_relevance_model) -> None:
    _add(store, "my dentist is on Mill Street", 0.99)
    assert _found(store, mode=None) == []


def test_a_message_without_a_question_adds_nothing(store) -> None:
    _add(store, "my dentist is on Mill Street", 0.99)
    with patch.object(rerank, "unavailable_reason", lambda _q=None: rerank.SKIP_NO_CONTENT):
        assert _found(store, question="Thanks!") == []


def test_nothing_is_searched_while_the_library_is_reprocessed(store, scores) -> None:
    scores["dentist"] = 9.0
    _add(store, "my dentist is on Mill Street")
    reindex_state.set_reindex_in_progress(True)
    try:
        assert _found(store) == []
    finally:
        reindex_state.set_reindex_in_progress(False)


def test_a_failing_search_adds_nothing() -> None:
    assert find_stated_facts(QUESTION, _at(1.0), object(), mode_id="balanced") == []


def test_facts_come_first_and_each_memory_once() -> None:
    facts = [{"id": 1, "content": "a", "type": "memory"}]
    other = {"memory_context": "- b\n- a", "memory_sources": [{"id": 1, "content": "b"}, {"id": 2, "content": "a"}]}
    merged = add_stated_facts(facts, other)
    assert [(s["id"], s["content"]) for s in merged["memory_sources"]] == [(1, "a"), (2, "b")]
    assert merged["memory_context"] == "- a\n- b"
    assert add_stated_facts([], other) is other


# ------------------------------------------------------------------ the turn


@pytest.fixture(scope="module")
def _app():
    from PyQt6.QtCore import QCoreApplication

    yield QCoreApplication.instance() or QCoreApplication([])


@pytest.fixture
def bench(_app, tmp_path, store):
    return Bench(StubEngine("system_ok"), embedder=_Embedder(), store=store,
                 db=DatabaseManager(str(tmp_path / "chats.db")), prompt_date=None)


def _turn(bench, text: str, history=()) -> tuple[str, list]:
    session = bench.db.create_session(title="u26b")
    for role, content in history:
        bench.db.add_message(session, role, content)
    with patch.object(bench.worker.cognitive_router, "route", lambda *_a, **_k: {"route": "none", "strategy": "test"}):
        bench.worker.generate_response(text, session)
    prompt = "\n".join(str(m["content"]) for m in bench.engine.requests[-1]["messages"])
    reply = bench.db.get_session_history(session)[-1]
    return prompt, list(reply.get("sources") or [])


def test_a_plain_chat_turn_gets_the_fact_and_shows_its_source(bench, store, scores) -> None:
    scores["dentist"] = 6.0
    _add(store, "my dentist is on Mill Street")
    _add(store, "my kite is called Marigold")
    prompt, _sources = _turn(bench, QUESTION)
    assert prompt.count("my dentist is on Mill Street") == 1 and "Marigold" not in prompt
    assert [s["content"] for s in bench.worker._turn_all_ui_sources] == ["my dentist is on Mill Street"]


def test_a_follow_up_gets_it_too(bench, store, scores) -> None:
    scores["flight"] = 6.0
    _add(store, "my flight to Lisbon leaves on 14 March")
    prompt, _ = _turn(bench, "Good. And when does my flight leave?",
                      [("user", "What's the weather like in Lisbon in March?"), ("assistant", "Mild, about 17 degrees.")])
    assert "my flight to Lisbon leaves on 14 March" in prompt


def test_a_question_no_fact_answers_has_the_same_prompt_as_with_an_empty_memory(bench, store, scores) -> None:
    before, _ = _turn(bench, "Why is the sky blue?")
    _add(store, "my dentist is on Mill Street")
    assert _turn(bench, "Why is the sky blue?")[0] == before


def test_a_request_to_remember_searches_nothing(bench, store, scores) -> None:
    with patch.object(stated_facts, "_candidates", return_value=[]) as searched:
        _turn(bench, "Remember that my dentist moved to Oak Lane.")
        assert not searched.called
        _turn(bench, QUESTION)
        assert searched.called
