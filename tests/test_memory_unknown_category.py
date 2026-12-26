"""A right fact is stored even when the model made up its category, and every other check still applies.

The facts are made up. The replies are written the way Mistral 7B wrote them.
"""

import hashlib
import json
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import core.reindex_state as reindex_state
import workers.enrichment_worker as enrichment_module
from rag.store import DocumentStore
from workers.enrichment_worker import EnrichmentWorker

_DIM = 768


class _Embedder:
    """A fixed unit vector per text, so only the same text is near."""

    def embed_query(self, text: str) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(text.lower().encode()).digest()[:4], "big")
        v = np.random.default_rng(seed).normal(size=_DIM).astype(np.float32)
        return v / np.linalg.norm(v)


@pytest.fixture
def stored(tmp_path):
    """Store the facts of one model reply and return the memories there are then."""
    store = DocumentStore(tmp_path / "lance", expected_vector_dim=_DIM, quiet=True)
    worker = EnrichmentWorker(_Embedder(), store, MagicMock(), extraction_llm=MagicMock())
    reindex_state.set_reindex_in_progress(False)

    def run(said: str, *facts: dict) -> list[dict]:
        read = worker._extract_json_facts(json.dumps(list(facts)))
        with patch.object(enrichment_module, "get_memory_negative_list") as negatives:
            negatives.return_value.is_negative.return_value = False
            worker._store_facts(read, {"session_id": "s", "conversation_text": said})
        rows = store.table.search().where("source LIKE 'qube_memory::%'").limit(100).to_list()
        return [{**json.loads(r["text"]), "source": r["source"]} for r in rows]

    return run


def _fact(said: str, content: str, category) -> dict:
    return {
        "subject": "user", "source_role": "user", "durability": "long_term", "category": category,
        "content": content, "provenance_quote": said, "confidence": 0.95,
    }


@pytest.mark.parametrize("said, content, category", [
    ("My dog is called Pip.", "The user's pet dog is called Pip.", "pet"),
    ("I have asthma.", "The user has asthma.", "Health"),
    ("I collect old postage stamps.", "The user collects old postage stamps.", "hobby"),
    ("I go running every morning.", "The user goes running every morning.", ["routine"]),
    # Qube's own label for summaries of a chat: a model may not file a fact there.
    ("I live on a houseboat.", "The user lives on a houseboat.", "episode"),
])
def test_a_made_up_category_is_stored_as_context(stored, said, content, category):
    (row,) = stored(said, _fact(said, content, category))
    assert row["content"] == content
    assert row["category"] == "context"
    # Found like any other fact the user states about themselves.
    assert row["source"] == "qube_memory::preference::context"


@pytest.mark.parametrize("category", ["preference", "identity", "project", "knowledge", "context", " Identity "])
def test_a_known_category_stays(stored, category):
    said = "I work as a bookbinder."
    (row,) = stored(said, _fact(said, "The user works as a bookbinder.", category))
    assert row["category"] == category.strip().lower()


@pytest.mark.parametrize("changes", [
    {"provenance_quote": "My cat is called Miso."},
    {"durability": "session"},
    {"durability": "transient"},
    {"confidence": 0.3},
    {"subject": "system"},
    {"subject": "third_party"},
    {"subject": "pet"},
    {"source_role": "assistant"},
    {"content": "Pip"},
], ids=lambda c: "-".join(f"{k}={v}" for k, v in c.items()))
def test_the_other_checks_still_apply(stored, changes):
    said = "My dog is called Pip."
    fact = _fact(said, "The user's pet dog is called Pip.", "pet")
    assert stored(said, {**fact, **changes}) == []


def test_one_bad_entry_does_not_cost_the_others(stored):
    said = "My dog is called Pip."
    (row,) = stored(said, ["pet"], _fact(said, "The user's pet dog is called Pip.", "pet"))
    assert row["category"] == "context"
