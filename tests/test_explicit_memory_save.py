"""U26a (UD114): what the user asks Qube to remember is saved before the reply, and confirmed only when it was.

Worker turns run on Phase 2's bench with a stub engine and a LanceDB store of their own. The facts are made up.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import core.explicit_memory as explicit_memory  # noqa: E402
import core.reindex_state as reindex_state  # noqa: E402
import workers.enrichment_worker as enrichment_module  # noqa: E402
from core.database import DatabaseManager  # noqa: E402
from core.explicit_memory import MAX_FACT_CHARS, not_saved_reply, save_explicit_fact  # noqa: E402
from core.memory_filters import is_assistant_failure_message  # noqa: E402
from rag.store import DocumentStore  # noqa: E402
from tools.eval_instructions.runner import Bench, StubEngine  # noqa: E402
from workers.enrichment_worker import EnrichmentWorker  # noqa: E402

_DIM = 768
FACT = "my test kite is called Marigold"
REQUEST = f"Remember that {FACT}."


class _Embedder:
    """A fixed unit vector per text, so only the same text is near."""

    def embed_query(self, text: str) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(text.lower().encode()).digest()[:4], "big")
        v = np.random.default_rng(seed).normal(size=_DIM).astype(np.float32)
        return v / np.linalg.norm(v)

    def embed_one(self, text: str) -> np.ndarray:
        return self.embed_query(text)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.stack([self.embed_query(t) for t in texts])


class _SameVector(_Embedder):
    def embed_query(self, text: str) -> np.ndarray:
        return super().embed_query("same")


class _FailingTable:
    """The store's table, with writes that fail."""

    def __init__(self, table) -> None:
        self._table = table

    def __getattr__(self, name):
        return getattr(self._table, name)

    def add(self, *_a, **_k):
        raise OSError("disk full")


@pytest.fixture(scope="module")
def _app():
    from PyQt6.QtCore import QCoreApplication

    yield QCoreApplication.instance() or QCoreApplication([])


@pytest.fixture
def store(tmp_path):
    return DocumentStore(tmp_path / "lance", expected_vector_dim=_DIM, quiet=True)


@pytest.fixture
def bench(_app, tmp_path, store):
    return Bench(StubEngine("system_ok"), embedder=_Embedder(), store=store,
                 db=DatabaseManager(str(tmp_path / "chats.db")), prompt_date=None)


@pytest.fixture(autouse=True)
def _own_profile_and_no_reindex():
    with patch.object(explicit_memory, "apply_inferred_to_profile") as applied:
        reindex_state.set_reindex_in_progress(False)
        yield applied
        reindex_state.set_reindex_in_progress(False)


def _memories(store) -> list[dict]:
    rows = store.table.search().where("source LIKE 'qube_memory::%'").limit(100).to_list()
    return [{**json.loads(r["text"]), "source": r["source"]} for r in rows]


def _save(store, body: str = FACT, embedder=None):
    return save_explicit_fact(body, user_text=f"Remember that {body}.", embedder=embedder or _Embedder(), store=store,
                              session_id="s1", message_id=7)


def _turn(bench: Bench, text: str = REQUEST) -> dict:
    """One worker turn: the engine requests it made, the reply, the stored messages and the hand-over payload."""
    payloads, streamed, spoken, finished = [], [], [], []
    w = bench.worker
    links = [
        (w.enrichment_context_ready, payloads.append),
        (w.token_streamed, lambda _s, t: streamed.append(t)),
        (w.sentence_ready, lambda t, _s: spoken.append(t)),
        (w.response_finished, lambda _s, t: finished.append(t)),
    ]
    for signal, slot in links:
        signal.connect(slot)
    session = bench.db.create_session(title="u26a")
    before = len(bench.engine.requests)
    try:
        w.generate_response(text, session)
    finally:
        for signal, slot in links:
            signal.disconnect(slot)
    return {"requests": bench.engine.requests[before:], "payload": payloads[-1], "streamed": "".join(streamed),
            "spoken": spoken, "finished": finished, "history": bench.db.get_session_history(session)}


# ------------------------------------------------------------------ the save


def test_a_request_is_saved_as_a_fact_the_user_stated(store) -> None:
    assert _save(store).saved
    (row,) = _memories(store)
    assert row["content"] == FACT
    assert row["source"] == "qube_memory::knowledge::knowledge"
    assert row["origin"] == "user_stated" and row["_explicit_remember"] is True
    assert row["source_session_id"] == "s1" and row["source_message_ids"] == [7]
    assert row["provenance_quote"] == REQUEST


def test_asking_twice_keeps_one_row_and_its_counters(store) -> None:
    _save(store)
    assert _save(store, FACT.upper() + "!").saved
    (row,) = _memories(store)
    assert row["strength"] == 2


def test_a_different_fact_never_replaces_one_already_saved(store) -> None:
    # The nearest row, at distance 0: without a model to judge it, only the same text counts as the same fact.
    for size in ("43", "44"):
        assert _save(store, f"my kite line is {size} metres long", _SameVector()).saved
    assert sorted(r["content"] for r in _memories(store)) == [
        "my kite line is 43 metres long", "my kite line is 44 metres long"]


def test_a_failed_write_keeps_the_earlier_copy(store) -> None:
    _save(store)
    table = store.table
    with patch.object(store, "table", _FailingTable(table)):
        result = _save(store)
    assert (result.saved, result.reason) == (False, "write_failed")
    assert [r["content"] for r in _memories(store)] == [FACT]


def test_an_earlier_deletion_does_not_block_a_request(store) -> None:
    class _Negatives:
        def is_negative(self, *_a, **_k):
            return True

    with patch.object(enrichment_module, "get_memory_negative_list", lambda: _Negatives()):
        assert _save(store).saved
    assert len(_memories(store)) == 1


@pytest.mark.parametrize("body", ["I don't have internet access at the cabin", "the shop on Mill Lane is offline on Mondays"])
def test_a_fact_that_reads_like_an_assistants_excuse_is_saved(store, body) -> None:
    assert is_assistant_failure_message(body)
    assert _save(store, body).saved


def test_the_length_limit(store) -> None:
    longest = ("the attic key is under the blue pot " * 20)[:MAX_FACT_CHARS].strip().ljust(MAX_FACT_CHARS, "x")
    assert _save(store, longest).saved
    result = _save(store, longest + "y")
    assert (result.saved, result.reason, result.chars) == (False, "too_long", MAX_FACT_CHARS + 1)
    assert str(MAX_FACT_CHARS + 1) in not_saved_reply(result)


def test_a_preference_for_how_replies_look_reaches_the_profile_only_once_saved(store, _own_profile_and_no_reindex) -> None:
    body = "I prefer metric units"
    with patch.object(store, "table", _FailingTable(store.table)):
        assert not _save(store, body).saved
    _own_profile_and_no_reindex.assert_not_called()
    assert _save(store, body).saved
    _own_profile_and_no_reindex.assert_called_once()


# ------------------------------------------------------------------ the turn


def test_the_fact_is_in_memory_before_the_model_is_asked(bench, store) -> None:
    seen = []
    original = explicit_memory.new_fact_payload

    def spy(*a, **k):
        seen.append(len(bench.engine.requests))
        return original(*a, **k)

    with patch.object(explicit_memory, "new_fact_payload", spy):
        turn = _turn(bench)
    assert seen == [0] and len(turn["requests"]) == 1
    assert [r["content"] for r in _memories(store)] == [FACT]
    assert turn["payload"]["explicit_remember_saved"] is True
    assert turn["payload"]["enrichment_mode"] == "explicit_only"


def test_the_memory_worker_is_not_needed(bench, store) -> None:
    # With **Enable Memory Enrichment & Reflection** off, nothing is handed to the memory worker (main.py).
    with patch.object(EnrichmentWorker, "__init__", side_effect=AssertionError("the memory worker was built")):
        _turn(bench)
    assert len(_memories(store)) == 1


@pytest.mark.parametrize("why", ["reprocessing", "no_search_model", "write_failed", "too_long"])
def test_a_failed_save_is_said_by_qube_and_no_model_runs(bench, store, why) -> None:
    text = REQUEST
    if why == "reprocessing":
        reindex_state.set_reindex_in_progress(True)
    elif why == "no_search_model":
        bench.worker.embedder = None
    elif why == "too_long":
        text = "Remember that " + "the attic key is under the blue pot, " * 12
    table = store.table
    with patch.object(store, "table", _FailingTable(table) if why == "write_failed" else table):
        turn = _turn(bench, text)
    assert turn["requests"] == []
    assert turn["streamed"].startswith("I couldn't save that to memory")
    reason = {"reprocessing": "library is being reprocessed", "no_search_model": "search model, which isn't loaded",
              "write_failed": "writing it failed", "too_long": f"at most {MAX_FACT_CHARS}"}[why]
    assert reason in turn["streamed"]
    assert turn["finished"] == [turn["streamed"]]
    assert turn["spoken"]
    assert [(m["role"], m["content"]) for m in turn["history"]] == [("user", text.strip()), ("assistant", turn["streamed"])]
    assert turn["payload"]["explicit_remember_saved"] is False
    assert _memories(store) == []
    # The next turn is an ordinary one.
    reindex_state.set_reindex_in_progress(False)
    bench.worker.embedder = _Embedder()
    after = _turn(bench, "What is a kite?")
    assert len(after["requests"]) == 1 and after["payload"]["explicit_remember_saved"] is None


def test_each_failure_has_a_reply_of_its_own() -> None:
    replies = {not_saved_reply(explicit_memory.ExplicitSaveResult(False, r, 301))
               for r in ("reprocessing", "no_search_model", "too_long", "write_failed")}
    assert len(replies) == 4


# ------------------------------------------------------------------ the memory worker afterwards


class _NoModel:
    def __getattr__(self, name):
        raise AssertionError(f"a model was asked: {name}")


@pytest.mark.parametrize("saved", [True, False])
def test_the_memory_worker_does_not_save_the_request_again(_app, bench, store, saved) -> None:
    worker = EnrichmentWorker(_Embedder(), store, bench.db, extraction_llm=_NoModel(), cognition_llm=_NoModel())
    reported = []
    worker.extraction_finished.connect(lambda _s, n: reported.append(n))
    if not saved:
        reindex_state.set_reindex_in_progress(True)
    payload = _turn(bench)["payload"]
    reindex_state.set_reindex_in_progress(False)
    with patch.object(worker, "_maybe_summarise_session") as episodes:
        worker._process_turn(payload)
    rows = _memories(store)
    assert [r["strength"] for r in rows] == ([1] if saved else [])
    assert reported == ([1] if saved else [])
    assert episodes.call_count == int(saved)


# ------------------------------------------------------------------ it stays until the user deletes it (UV140)


def _days_of_clean_up(worker, days: int) -> None:
    now = enrichment_module.time.time()
    for day in range(1, days + 1):
        with patch.object(enrichment_module.time, "time", lambda day=day: now + day * 86400):
            worker._last_decay_sweep = 0
            worker._maybe_run_decay_sweep()


def _learned(content: str) -> dict:
    return {"subject": "third_party", "source_role": "user", "durability": "long_term", "category": "knowledge",
            "content": content, "provenance_quote": content, "confidence": 0.9}


def _worker(store) -> EnrichmentWorker:
    return EnrichmentWorker(_Embedder(), store, None, extraction_llm=_NoModel(), cognition_llm=_NoModel())


@pytest.mark.parametrize("marked", [True, False], ids=["saved now", "saved before U26a"])
def test_the_daily_clean_up_keeps_a_requested_fact(_app, store, marked) -> None:
    worker = _worker(store)
    _save(store)
    worker._store_facts([_learned("the harbour ferry leaves at noon")], {"session_id": "s"})
    for row in store.table.search().select(["_rowid", "text", "source", "chunk_id", "vector"]).limit(10).to_list():
        payload = json.loads(row["text"])
        payload["times_retrieved"] = 5
        if not marked:
            payload.pop("_explicit_remember", None)
        assert worker._rewrite_memory_row(row, payload)
    _days_of_clean_up(worker, 30)
    # The fact Qube learned by itself still fades.
    assert [r["content"] for r in _memories(store)] == [FACT]


def test_a_learned_copy_does_not_take_the_place_of_a_requested_fact(_app, store) -> None:
    _save(store)
    with patch.object(enrichment_module, "get_memory_negative_list") as negatives:
        negatives.return_value.is_negative.return_value = False
        _worker(store)._store_facts([_learned(FACT)], {"session_id": "s"})
    (row,) = _memories(store)
    assert row["_explicit_remember"] is True and row["strength"] == 1


@pytest.mark.parametrize("changed", [
    {"origin": "document_derived"},
    {"content": "the user has a kite"},
    {"provenance_quote": FACT},
    {"category": "context"},
])
def test_a_learned_fact_is_not_taken_for_a_request(changed) -> None:
    asked = {"origin": "user_stated", "category": "knowledge", "content": FACT, "provenance_quote": REQUEST}
    assert explicit_memory.is_requested_memory(asked)
    assert not explicit_memory.is_requested_memory({**asked, **changed})
