"""A document attached to a chat is found under the name it was indexed under.

The bug: a PDF whose file name held two line breaks was indexed under that exact
name, but sending the message collapsed the whitespace inside its ``@[file:…]``
token, so the file-scoped search matched no rows. The full-document fallback then
gave the model the Library preview's "Document contents not found in vector
store." as SOURCE 1, and the reply described the document from its file name.

Covered here: the token keeps its name (1); a document with no indexed text
reaches the model as "couldn't read the attached document", never as placeholder
text (2); new documents are indexed under a name without line breaks (3); names
with an apostrophe or a double quote work in every store query (4).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from core.composer_attachments import (
    ComposerAttachment,
    collapse_whitespace_outside_tokens,
    resolve_attachment_routing,
    strip_tokens_for_display,
)
from core.composer_draft import ComposerDraft, add_routing_attachment, draft_from_text, serialize_draft
from core.composer_skills import parse_composer_input, strip_skill_tokens
from core.dual_query_retrieval import merge_rag_search_results
from core.library_ingest_ui_flow import (
    build_conversation_ingest_attach_plan,
    filter_library_ingest_paths,
    filter_paths_after_duplicate_prompt,
    ingestion_file_done_triggers_attach,
)
from core.library_source_name import library_source_name
from core.memory_filters import (
    ATTACHED_DOCUMENT_MISSING_SUFFIX,
    NO_SOURCES_SYSTEM_SUFFIX,
    RAG_CAPABILITY_DISABLED_SUFFIX,
)
from core.prompt_blocks import build_prompt_blocks, compose_system_prompt
from mcp.rag_tool import SCOPED_SOURCE_MISSING_KEY, rag_search
from rag.store import DocumentStore, source_equals_clause

ROOT = Path(__file__).resolve().parents[1]

# Shaped like the reported name (invented): diacritics, a comma, two line breaks.
BROKEN_NAME = (
    "Ghid Practic de Grădinărit, Ediția și\n"
    "Sfaturi pentru Grădinile Mici din\n"
    "Brașov.pdf"
)
CLEAN_NAME = (
    "Ghid Practic de Grădinărit, Ediția și "
    "Sfaturi pentru Grădinile Mici din "
    "Brașov.pdf"
)
PREVIEW_NOT_FOUND = "Document contents not found in vector store."
DIM = 8


def _vec(seed: int = 0) -> list[float]:
    v = np.zeros(DIM, dtype=np.float32)
    v[seed % DIM] = 1.0
    return v.tolist()


@pytest.fixture
def store(tmp_path):
    return DocumentStore(db_path=tmp_path / "lance", expected_vector_dim=DIM, quiet=True)


def _index(store: DocumentStore, source: str, texts: list[str]) -> None:
    store.add_chunks(
        [
            {"vector": _vec(0), "text": text, "source": source, "chunk_id": i}
            for i, text in enumerate(texts)
        ]
    )


def _routing_for(name: str, body: str = "What is this document about?") -> dict:
    draft, added, _reason = add_routing_attachment(
        ComposerDraft(body=body),
        ComposerAttachment(kind="file", id=name, label=name),
    )
    assert added
    _clean, attachments, _skills = parse_composer_input(serialize_draft(draft))
    routing = resolve_attachment_routing(attachments)
    assert routing is not None
    return routing


# --- 1. The attachment token keeps its file name -----------------------------


def test_sending_keeps_line_breaks_in_the_attached_file_name():
    routing = _routing_for(BROKEN_NAME)
    assert routing["source_filter"] == BROKEN_NAME


def test_a_skill_token_beside_the_file_keeps_the_name_too():
    draft = ComposerDraft(body="Summarize  it\n\nplease")
    draft, _added, _reason = add_routing_attachment(
        draft, ComposerAttachment(kind="file", id=BROKEN_NAME, label=BROKEN_NAME)
    )
    raw = "@[skill:compare] " + serialize_draft(draft)
    clean, attachments, _skills = parse_composer_input(raw)
    assert attachments[0].id == BROKEN_NAME
    # Whitespace outside tokens is still collapsed, as before.
    assert clean == "Summarize it please"


def test_strip_skill_tokens_collapses_only_outside_routing_tokens():
    _skills, remainder = strip_skill_tokens(f"@[file:{BROKEN_NAME}]  What\n is  it?")
    assert remainder == f"@[file:{BROKEN_NAME}] What is it?"


def test_collapse_whitespace_outside_tokens():
    text = "  a \n b @[file:x\ny.pdf]\t c  "
    assert collapse_whitespace_outside_tokens(text) == "a b @[file:x\ny.pdf] c"
    assert collapse_whitespace_outside_tokens("") == ""


def test_history_reparse_keeps_the_name():
    raw = serialize_draft(
        ComposerDraft(
            body="Q",
            routing=[ComposerAttachment(kind="file", id=BROKEN_NAME, label=BROKEN_NAME)],
        )
    )
    assert draft_from_text(raw).routing[0].id == BROKEN_NAME


def test_display_text_is_unchanged():
    assert strip_tokens_for_display(f"@[file:{BROKEN_NAME}] What\n is it?") == "What is it?"


def test_the_sent_name_finds_the_documents_rows(store):
    # The reported failure end to end: index under the raw name, send, search.
    _index(store, BROKEN_NAME, ["Tomatoes need six hours of sun.", "Water early in the day."])
    routing = _routing_for(BROKEN_NAME)
    result = rag_search(
        "What is this document about?",
        np.array(_vec(0)),
        store,
        top_k=3,
        source_filter=routing["source_filter"],
    )
    assert result["sources"], result
    assert all(s["filename"] == BROKEN_NAME for s in result["sources"])
    assert "six hours of sun" in result["llm_context"]
    assert PREVIEW_NOT_FOUND not in result["llm_context"]
    assert not result.get(SCOPED_SOURCE_MISSING_KEY)


# --- 2. A document with no indexed text is said to be unreadable -------------


def test_reconstruct_document_has_no_placeholder_text(store):
    _index(store, "present.pdf", ["Body text."])
    assert store.reconstruct_document("absent.pdf") == ""
    assert store.reconstruct_document("present.pdf") == "Body text."


def test_reconstruct_document_failure_is_empty(store, monkeypatch):
    def _boom(_source):
        raise RuntimeError("lance error")

    monkeypatch.setattr(store, "_fetch_document_chunks", _boom)
    assert store.reconstruct_document("x.pdf") == ""


def test_a_scoped_search_for_a_missing_document_says_so(store):
    _index(store, "other.pdf", ["Unrelated text."])
    result = rag_search(
        "What is this document about?",
        np.array(_vec(0)),
        store,
        top_k=3,
        source_filter="spaced name that was never indexed.pdf",
    )
    assert result["llm_context"] == ""
    assert result["sources"] == []
    assert result[SCOPED_SOURCE_MISSING_KEY] is True


def test_the_full_document_fallback_still_serves_text():
    from unittest.mock import MagicMock

    store = MagicMock()
    store.table.search.return_value.where.return_value.limit.return_value.to_list.return_value = []
    store.reconstruct_document.return_value = "Full document body text."
    result = rag_search("summary", np.zeros(DIM), store, top_k=3, source_filter="scoped.pdf")
    assert "Full document body text." in result["llm_context"]
    assert not result.get(SCOPED_SOURCE_MISSING_KEY)


def test_merge_carries_the_missing_flag_only_without_sources():
    missing = {"llm_context": "", "sources": [], SCOPED_SOURCE_MISSING_KEY: True}
    empty = {"llm_context": "", "sources": []}
    assert merge_rag_search_results(missing, empty)[SCOPED_SOURCE_MISSING_KEY] is True
    assert merge_rag_search_results(empty, missing)[SCOPED_SOURCE_MISSING_KEY] is True
    found = {
        "llm_context": "--- SOURCE 1: a.pdf ---\nx",
        "sources": [{"id": 1, "filename": "a.pdf", "content": "x", "chunk_id": "a.pdf::0"}],
    }
    assert SCOPED_SOURCE_MISSING_KEY not in merge_rag_search_results(found, missing)
    assert SCOPED_SOURCE_MISSING_KEY not in merge_rag_search_results(empty, empty)


def _system(**kw):
    base = dict(
        execution_route="NONE",
        explicit_remember_active=False,
        has_retrieval_sources=False,
        current_date="",
    )
    base.update(kw)
    blocks = build_prompt_blocks(**base)
    return blocks, compose_system_prompt(blocks)


@pytest.mark.parametrize("route", ["NONE", "RAG"])
def test_the_prompt_says_the_attached_document_could_not_be_read(route):
    blocks, sys_p = _system(execution_route=route, attached_document_missing=True)
    assert blocks.no_sources_mode
    assert ATTACHED_DOCUMENT_MISSING_SUFFIX.strip() in sys_p
    assert NO_SOURCES_SYSTEM_SUFFIX.strip() not in sys_p


def test_the_missing_line_forbids_guessing_from_the_file_name():
    assert "couldn't read the attached document" in ATTACHED_DOCUMENT_MISSING_SUFFIX
    assert "not even from its file name" in ATTACHED_DOCUMENT_MISSING_SUFFIX
    assert "[1]" in ATTACHED_DOCUMENT_MISSING_SUFFIX  # ... must not be emitted


def test_library_search_turned_off_keeps_its_own_line():
    _, sys_p = _system(
        execution_route="RAG", rag_capability_blocked=True, attached_document_missing=True
    )
    assert RAG_CAPABILITY_DISABLED_SUFFIX.strip() in sys_p
    assert ATTACHED_DOCUMENT_MISSING_SUFFIX.strip() not in sys_p


def test_the_worker_passes_the_flag_from_the_scoped_search():
    src = (ROOT / "workers" / "llm_worker.py").read_text(encoding="utf-8")
    assert "attachment_file_active\n            and not all_ui_sources\n" in src
    assert "(rag_result or {}).get(SCOPED_SOURCE_MISSING_KEY)" in src
    assert "attached_document_missing=attached_document_missing," in src


# --- 3. New documents are indexed under a name without line breaks -----------


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        (BROKEN_NAME, CLEAN_NAME),
        ("a \n b.pdf", "a b.pdf"),
        ("x\r\n\r\ny.pdf", "x y.pdf"),
        ("tab\there.md", "tab here.md"),
        ("line sep.txt", "line sep.txt"),
        ("\nlead.pdf", "lead.pdf"),
        ("trail\n.pdf", "trail.pdf"),
        ("v1.2\nnotes.md", "v1.2 notes.md"),
        ("noext\nname", "noext name"),
        # Names without control characters are left exactly as they are.
        ("plain.pdf", "plain.pdf"),
        ("two  spaces.pdf", "two  spaces.pdf"),
        (" leading space.pdf", " leading space.pdf"),
        ("Investor's Guide.pdf", "Investor's Guide.pdf"),
    ],
)
def test_library_source_name(raw, clean):
    assert library_source_name(Path("/some/dir") / raw) == clean
    assert library_source_name(raw) == clean


# The path-only tests below create no files: Windows (where CI runs) does not
# allow a line break in a file name, and these helpers only read the name.


def test_the_chat_attach_plan_uses_the_library_name(tmp_path):
    a = tmp_path / BROKEN_NAME
    b = tmp_path / "second\nfile.md"
    plan = build_conversation_ingest_attach_plan("sid", [a, b])
    assert plan.attach_basename == CLEAN_NAME
    assert plan.also_ingested == ["second file.md"]
    assert ingestion_file_done_triggers_attach(f"Indexed: {CLEAN_NAME}", plan)
    assert not ingestion_file_done_triggers_attach(f"Indexed: {BROKEN_NAME}", plan)


def test_two_files_with_the_same_library_name_are_one(tmp_path):
    a = tmp_path / "d1" / "a\nb.pdf"
    b = tmp_path / "d2" / "a b.pdf"
    assert filter_library_ingest_paths([a, b]) == [a]


def test_declining_overwrite_skips_a_file_stored_under_its_raw_name(tmp_path):
    # A document added before names were cleaned keeps its line breaks.
    path = tmp_path / BROKEN_NAME
    kept = filter_paths_after_duplicate_prompt(
        [path, tmp_path / "new.pdf"], {BROKEN_NAME}, user_confirmed_overwrite=False
    )
    assert kept == [tmp_path / "new.pdf"]
    kept = filter_paths_after_duplicate_prompt(
        [path], {CLEAN_NAME}, user_confirmed_overwrite=False
    )
    assert kept == []


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows file names cannot contain line breaks, so there is no such file to ingest",
)
def test_the_ingestion_worker_indexes_under_the_library_name(tmp_path):
    from unittest.mock import MagicMock

    from workers.ingestion_worker import IngestionWorker

    path = tmp_path / "Report on\nthings.txt"
    path.write_text("A paragraph about things.\n\nAnother paragraph about more things.\n", encoding="utf-8")

    embedder = MagicMock()
    embedder.embed.side_effect = lambda batch: [np.array(_vec(0)) for _ in batch]
    store = MagicMock()
    store.source_exists.return_value = False
    db = MagicMock()

    worker = IngestionWorker([path], embedder, store, db, folder_id="main")
    done: list[str] = []
    worker.file_done.connect(done.append)
    worker.run()

    store.source_exists.assert_called_once_with("Report on things.txt")
    records = store.add_chunks.call_args.args[0]
    assert records and {r["source"] for r in records} == {"Report on things.txt"}
    assert db.add_document_metadata.call_args.args[0] == "Report on things.txt"
    assert "Indexed: Report on things.txt" in done


# --- 4. Names with quotes work in every store query --------------------------


@pytest.mark.parametrize("name", ["Investor's Guide.pdf", 'say "hi".pdf', BROKEN_NAME])
def test_store_queries_handle_quotes(store, name):
    _index(store, name, ["First chunk.", "Second chunk."])
    _index(store, "neighbour.pdf", ["Other."])

    assert store.source_exists(name)
    assert store.reconstruct_document(name) == "First chunk.\n\nSecond chunk."

    result = rag_search("chunk", np.array(_vec(0)), store, top_k=3, source_filter=name)
    assert {s["filename"] for s in result["sources"]} == {name}

    assert store.rename_document(name, name + ".renamed")
    assert not store.source_exists(name)
    assert store.source_exists(name + ".renamed")

    store.delete_document(name + ".renamed")
    assert not store.source_exists(name + ".renamed")
    assert store.source_exists("neighbour.pdf")


def test_source_equals_clause_doubles_apostrophes():
    assert source_equals_clause("Investor's.pdf") == "source = 'Investor''s.pdf'"
    assert source_equals_clause("") == "source = ''"
