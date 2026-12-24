"""An attached document goes in whole when it is small or the message is a task on it (user instructions plan, U25)."""
from __future__ import annotations

import re
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import workers.llm_worker as llm_worker  # noqa: E402
from core.attached_document import (  # noqa: E402
    attached_document_line,
    is_whole_document_task,
    reworks_last_reply,
    sources_from_chunks,
    spread_evenly,
    without_citations,
)
from core.composer_attachments import ComposerAttachment  # noqa: E402
from core.composer_draft import (  # noqa: E402
    APPLY_SKILL_TO_DOCUMENT,
    APPLY_SKILLS_TO_DOCUMENT,
    ComposerDraft,
    draft_from_text,
    serialize_draft,
)
from core.composer_skills import ComposerSkillMention  # noqa: E402
from core.database import DatabaseManager  # noqa: E402
from core.notification_types import NotificationSeverity, document_partial_event  # noqa: E402
from rag.store import DocumentStore  # noqa: E402
from tools.eval_instructions.runner import Bench, StubEngine  # noqa: E402

DIM = 8
TASK = "Summarise this document."
QUESTION = "When is the rent due?"
FIRST_LINE = 'When they say "this", "the document" or "the text", they mean it.'
LATER_LINE = 'When they say "the document" or "the text", they mean it.'
WHOLE = "The numbered sources below are its whole text, in order."
SPREAD = "The numbered sources below are passages from all over it, in order, not its whole text."


def _passages(count: int) -> list[str]:
    """Passages of about 500 characters, each with a mark of its own."""
    return [f"Passage-{i:03d}. " + f"The rent and the garden, note {i}. " * 14 for i in range(count)]


class _Embedder:
    vector_dim = expected_vector_dim = DIM
    active_mode_id = "balanced"

    def embed(self, texts):
        return np.ones((len(texts), DIM), dtype=np.float32) / np.sqrt(DIM)

    embed_queries = embed

    def embed_query(self, _text):
        return np.ones(DIM, dtype=np.float32) / np.sqrt(DIM)


@pytest.fixture(scope="module")
def _app():
    from PyQt6.QtCore import QCoreApplication

    yield QCoreApplication.instance() or QCoreApplication([])


@pytest.fixture
def turn(_app, tmp_path):
    store = DocumentStore(tmp_path / "l", expected_vector_dim=DIM, quiet=True)
    for name, count in (("small.md", 8), ("large.md", 30), ("huge.md", 200)):
        vector = (np.ones(DIM, dtype=np.float32) / np.sqrt(DIM)).tolist()
        store.add_chunks([{"vector": vector, "text": text, "source": name, "chunk_id": i}
                          for i, text in enumerate(_passages(count))])
    bench = Bench(StubEngine("system_ok"), embedder=_Embedder(), store=store,
                  db=DatabaseManager(str(tmp_path / "chats.db")), prompt_date=None)
    notices: list[dict] = []
    bench.worker.turn_notice.connect(lambda _session, notice: notices.append(dict(notice)))
    shown: list[list[dict]] = []  # all of them before the reply, then those it cites
    bench.worker.sources_found.connect(lambda _session, sources: shown.append(sources))

    def turn(text, document="small.md", *, n_ctx=8192, history=(), skills=()):
        session = bench.db.create_session(title="u25")
        for role, content in history:
            bench.db.add_message(session, role, content)
        notices.clear()
        shown.clear()
        attachments = [ComposerAttachment(kind="file", id=document, label=document)] if document else []
        with patch.object(bench.worker, "_active_context_window", lambda: n_ctx):
            bench.worker.generate_response(text, session, attachments=attachments, enforced_skills=skills)
        prompt = "\n".join(str(m["content"]) for m in bench.engine.requests[-1]["messages"])
        found = [int(n) for n in re.findall(r"Passage-(\d+)", prompt)]
        return SimpleNamespace(prompt=prompt, passages=found, notices=list(notices), sources=shown[0] if shown else [])

    turn.worker, turn.store = bench.worker, store
    return turn


# --- What reaches the model -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("text", [TASK, QUESTION, "Thanks!"])
def test_a_small_document_goes_in_whole_with_every_message(turn, text) -> None:
    reply = turn(text)
    assert reply.passages == list(range(8))
    assert 'The user attached the document "small.md" to this message.' in reply.prompt
    assert FIRST_LINE in reply.prompt and WHOLE in reply.prompt
    assert [s["id"] for s in reply.sources] == list(range(1, 9)) and reply.notices == []


def test_a_larger_document_goes_in_whole_for_a_task(turn) -> None:
    reply = turn(TASK, "large.md", n_ctx=16384)
    assert reply.passages == list(range(30)) and WHOLE in reply.prompt and reply.notices == []


def test_a_question_about_a_larger_document_is_searched_as_before(turn) -> None:
    with patch.object(turn.worker, "_attached_document_text", lambda *_: None):
        before = turn(QUESTION, "large.md", n_ctx=16384)
    reply = turn(QUESTION, "large.md", n_ctx=16384)
    assert reply.prompt == before.prompt and 0 < len(reply.passages) <= 5
    assert "The user attached" not in reply.prompt and reply.notices == []


@pytest.mark.parametrize("n_ctx", [4096, 8192, 16384])
def test_a_document_too_large_goes_in_as_passages_from_all_over_it(turn, n_ctx) -> None:
    with patch.object(turn.worker, "_rag_search_hybrid", lambda *_a, **_k: {"sources": []}):
        reply = turn(TASK, "huge.md", n_ctx=n_ctx)
    assert reply.passages[0] == 0 and reply.passages[-1] == 199 and reply.passages == sorted(set(reply.passages))
    gaps = [b - a for a, b in zip(reply.passages, reply.passages[1:])]
    assert len(reply.passages) > 5 and max(gaps) - min(gaps) <= 1
    assert SPREAD in reply.prompt and WHOLE not in reply.prompt
    (notice,) = reply.notices
    assert notice["kind"] == "document_partial" and notice["name"] == "huge.md"
    assert notice["share"] == pytest.approx(len(reply.passages) / 200, abs=0.01)


def test_the_passages_that_match_the_message_go_in_too(turn) -> None:
    """An even spread alone stepped over the costs when asked to "List every amount of money"."""
    found = {"sources": [{"chunk_id": f"huge.md::{i}"} for i in (57, 58, 59)]}
    with patch.object(turn.worker, "_rag_search_hybrid", lambda *_a, **_k: found):
        reply = turn("List every amount of money in this document.", "huge.md")
    assert {0, 57, 58, 59, 199} <= set(reply.passages) and reply.passages == sorted(set(reply.passages))
    assert len(reply.passages) > 8 and SPREAD in reply.prompt


@pytest.mark.parametrize("document", ["small.md", "large.md", "huge.md"])
@pytest.mark.parametrize("n_ctx", [2048, 4096, 8192, 16384, 32768])
def test_the_prompt_leaves_room_for_the_answer(turn, document, n_ctx) -> None:
    reply = turn(TASK, document, n_ctx=n_ctx)
    assert llm_worker.estimate_tokens(reply.prompt) <= n_ctx - min(2048, max(512, n_ctx // 4))
    if WHOLE in reply.prompt or SPREAD in reply.prompt:  # passages are never cut
        assert all(_passages(200)[number].strip() in reply.prompt for number in reply.passages)


def test_earlier_messages_keep_their_half_of_the_room(turn) -> None:
    talk = [(role, f"Turn-{i:02d} " + "about the lease and the garden. " * 20)
            for i in range(20) for role in ("user", "assistant")]
    with patch.object(turn.worker, "_attached_document_text", lambda *_: None):
        before = turn(TASK, "large.md", n_ctx=8192, history=talk)
    reply = turn(TASK, "large.md", n_ctx=8192, history=talk)
    kept = len(set(re.findall(r"Turn-\d+", reply.prompt)))
    assert kept >= 3 and kept >= len(set(re.findall(r"Turn-\d+", before.prompt))) // 2


def test_after_a_reply_this_may_mean_the_reply(turn) -> None:
    reply = turn("Turn this into a checklist.", history=(("user", TASK), ("assistant", "It is about the rent.")))
    assert LATER_LINE in reply.prompt and FIRST_LINE not in reply.prompt and "to this chat." in reply.prompt


@pytest.mark.parametrize("request_text", [APPLY_SKILL_TO_DOCUMENT, APPLY_SKILLS_TO_DOCUMENT])
def test_the_request_the_composer_writes_is_not_the_subject(turn, request_text) -> None:
    """As the chat's subject, it told the model that "this" meant "Apply the skill"."""
    talk = (("user", f"@[skill:compare] @[file:small.md] {request_text}"), ("assistant", "It is about the rent."))
    reply = turn("Turn this into a checklist.", history=talk)
    assert LATER_LINE in reply.prompt
    assert "onversation subject" not in reply.prompt and "onversation topic" not in reply.prompt


SUMMARY = "Summary-1. The rent is due on the first day of the month [1]. " * 5


@pytest.mark.parametrize("document", ["small.md", "large.md"])
@pytest.mark.parametrize("text", ["Make this shorter please.", "Translate that into Spanish."])
def test_reworking_the_last_reply_needs_no_document(turn, document, text) -> None:
    """U25.7: with the document in the prompt, the models summarised it again."""
    talk = (("user", f"@[skill:compare] @[file:{document}] {APPLY_SKILL_TO_DOCUMENT}"), ("assistant", SUMMARY))
    nothing_else = patch.object(turn.worker, "_memory_search_hybrid", side_effect=AssertionError)
    with nothing_else, patch.object(turn.worker, "_rag_search_hybrid", side_effect=AssertionError), \
            patch.object(llm_worker, "run_web_retrieval", side_effect=AssertionError), \
            patch.object(llm_worker, "find_stated_facts", side_effect=AssertionError):
        reply = turn(text, document, history=talk)
    assert reply.passages == [] and "The user attached" not in reply.prompt and "could not be read" not in reply.prompt
    assert "Summary-1" in reply.prompt and text in reply.prompt and "Apply the skill (" not in reply.prompt
    assert "month [1]" not in reply.prompt and "month." in reply.prompt  # the numbers have no sources on this turn
    assert reply.sources == [] and reply.notices == []
    assert "month [1]" in turn(TASK, document, history=talk).prompt


def test_source_numbers_leave_replies_but_not_code_or_messages() -> None:
    reply = "Costs 5,900 [1] [2].\n\n* 26 plots [W].\n`a [1]` x[0] [3](http://a)\n```\nb = [1]\n```\nEnd [4]"
    chat = [{"role": "user", "content": "See [1]"}, {"role": "assistant", "content": reply}]
    assert without_citations(chat) == [chat[0], {"role": "assistant", "content":
        "Costs 5,900.\n\n* 26 plots.\n`a [1]` x[0] [3](http://a)\n```\nb = [1]\n```\nEnd"}]
    assert chat[1]["content"] == reply


@pytest.mark.parametrize(("text", "applied", "goes_in"), [
    ("Make this shorter please.", "meeting_processor", False),  # the last reply already follows it
    ("Make this shorter please.", "creative_writing", True),  # added since
    ("Now summarise this for me.", "meeting_processor", True),  # works on the document again
])
def test_a_skill_the_last_reply_follows_is_not_applied_to_it_again(turn, text, applied, goes_in) -> None:
    """The composer keeps the skill on. Asked to shorten its reply, the model then asked for a text to summarise."""
    talk = (("user", "@[skill:creative_writing] Hello"), ("assistant", "Hello."),
            ("user", f"@[skill:{applied}] @[file:small.md] {APPLY_SKILL_TO_DOCUMENT}"), ("assistant", SUMMARY))
    if applied == "creative_writing":
        talk = talk[2:]
    assert ("[REQUESTED APPROACH]" in turn(text, history=talk, skills=("meeting_processor",)).prompt) is goes_in


@pytest.mark.parametrize(("text", "talk"), [
    ("Now summarise this for me.", (("user", f"@[file:small.md] {TASK}"), ("assistant", SUMMARY))),
    ("Make this shorter please.", ()),
    ("Make this shorter please.", (("user", "Hello"), ("assistant", SUMMARY))),  # attached to this message only
])
def test_the_document_stays_when_it_may_be_meant(turn, text, talk) -> None:
    assert turn(text, history=talk).passages == list(range(8))


@pytest.mark.parametrize(("text", "topic"), [
    ("Please use the skill on this file", None), ("Apply my skills.", None),
    ("What is a skill tree?", "a skill tree"), ("What does the lease say about pets?", "pets"),
])
def test_only_a_request_to_use_a_skill_names_no_topic(text, topic) -> None:
    from core.discourse_state import _extract_topic_from_text

    assert _extract_topic_from_text(text)[0] == topic


def test_nothing_changes_without_an_attached_document(turn) -> None:
    turn.worker.mcp_rag_enabled = True
    with patch.object(turn.worker, "_attached_document_text", side_effect=AssertionError):
        assert "The user attached" not in turn(TASK, None).prompt


def test_the_document_does_not_stay_for_the_next_turn(turn) -> None:
    turn(TASK)
    turn.worker.mcp_rag_enabled = True
    reply = turn("Search my documents: when is the rent due?", None)
    assert reply.passages and "The user attached" not in reply.prompt


def test_passages_with_more_tokens_than_the_average_still_fit(turn) -> None:
    """The first estimate takes the document's average; the passages picked can need more."""
    vector = (np.ones(DIM, dtype=np.float32) / np.sqrt(DIM)).tolist()
    dense = "7" * 480
    turn.store.add_chunks([{"vector": vector, "source": "mixed.md", "chunk_id": i,
                            "text": f"Passage-{i:03d}. " + (dense if i in (0, 199) else "The rent and the garden. " * 19)}
                           for i in range(200)])

    def count(text: str) -> int:
        return len(text) // 4 + text.count("7")

    with patch.object(llm_worker, "_turn_token_counter", lambda _worker: count):
        reply = turn(TASK, "mixed.md", n_ctx=8192)
    assert SPREAD in reply.prompt and reply.passages[0] == 0 and reply.passages[-1] == 199
    assert reply.prompt.count(dense) == 2 and count(reply.prompt) <= 8192 - 2048


def test_a_library_being_reprocessed_is_not_read(turn) -> None:
    with patch.object(llm_worker, "is_reindex_in_progress", lambda: True):
        assert WHOLE not in turn(TASK).prompt


def test_a_document_that_cannot_be_read_falls_back_to_the_search(turn) -> None:
    with patch.object(turn.store, "document_chunks", side_effect=OSError("disk")):
        reply = turn(TASK)
    assert reply.passages and "The user attached" not in reply.prompt


def test_a_file_name_cannot_break_the_line() -> None:
    assert '"a b.pdf" to this message' in attached_document_line("a\nb.pdf", whole=True, first_message=True)


# --- Parts ------------------------------------------------------------------------------------------------------------


def test_sources_keep_the_interface_shape_and_skip_empty_rows() -> None:
    rows = [{"text": " One ", "chunk_id": 4}, {"text": " ", "chunk_id": 5}, {"text": "Two", "chunk_id": 6}]
    assert sources_from_chunks("a.md", rows) == [
        {"id": 1, "filename": "a.md", "content": "One", "type": "rag", "chunk_id": "a.md::4"},
        {"id": 2, "filename": "a.md", "content": "Two", "type": "rag", "chunk_id": "a.md::6"},
    ]


@pytest.mark.parametrize("costs", [[100] * 50, [10, 900] * 20, [5000] + [10] * 40, [100]])
@pytest.mark.parametrize("budget", [0, 50, 99, 100, 250, 1000, 10**6])
@pytest.mark.parametrize("best", [(), (3, 1), (0, 0, 2, 99)])
def test_spreading_fits_the_budget_and_keeps_the_order(costs, budget, best) -> None:
    chosen = spread_evenly(costs, budget, best)
    assert sum(costs[i] for i in chosen) <= budget and chosen == sorted(set(chosen))
    if len(chosen) > 1 and not best:
        assert chosen[0] == 0 and chosen[-1] == len(costs) - 1


def test_the_best_passages_take_up_to_half_of_the_room() -> None:
    assert spread_evenly([100] * 50, 1000, best=(20, 21, 22, 23, 24, 25, 26)) == [0, 10, 20, 21, 22, 23, 24, 29, 39, 49]
    chosen = spread_evenly([10] * 3 + [900] + [10] * 6, 200, best=(3, 5))
    assert 5 in chosen and 3 not in chosen  # one too long for the room is left out, the next one still goes in
    # The even steps go round the best ones, which leaves room over: it is used.
    costs = [100, 300] * 15
    assert sum(costs[i] for i in spread_evenly(costs, 1900, best=(7, 8, 20, 21))) == 1900


@pytest.mark.parametrize("text", [
    "Summarize using the skill provided", "Summarise this.", "tl;dr", "What is this document about?",
    "What are the key points?", "Give me an overview.", "Translate this into Spanish.", "Make this shorter.",
    "Proofread this and list the mistakes.", "Turn this into a checklist.", "List every step in this guide.",
    "Extract all names and amounts.", "Write ten quiz questions about this.", "Critique this essay.",
    "Any mistakes in this?", "Can you translate it to French?", "Write a blog post based on this.",
    "Fasse das Dokument zusammen.", "Resume este documento.", "What are the main takeaways?",
    "Boil this down to the essentials", "Could you tidy up my notes?", "Sort everything in here by date",
    "Tag every paragraph with a topic", "How would you improve this?", "Do a SWOT analysis of this plan",
    "Is there anything I should worry about in this contract?", "I need a one-page summary for my boss",
    APPLY_SKILL_TO_DOCUMENT, APPLY_SKILLS_TO_DOCUMENT,
])
def test_tasks_on_the_whole_document(text) -> None:
    assert is_whole_document_task(text)


@pytest.mark.parametrize("text", [
    "", "When is the rent due?", "What does it say about backups?", "Does it mention a warranty?",
    "Explain the section on privacy.", "Summarise the section about pricing.", "Translate the second paragraph.",
    "Translate the second paragraph of this letter.",
    "How do I reset the settings?", "Compare options A and B.", "List the ingredients for the sauce.",
    "What does section 4 say?", "Can the landlord raise the rent?", "Rewrite the first sentence.", "Thanks!",
    "Thanks, that helps!", "That's wrong.", "Is there anything about noise in here?", "Who is the landlord in this contract?",
    "Tell me who looks after the water", "Remind me when the open day is", "Quote the sentence about late fees.",
    "Check whether this covers water damage", "Can you see if this mentions parking?",
    "Was kostet die Reparatur?",
])
def test_questions_and_tasks_on_a_part(text) -> None:
    assert not is_whole_document_task(text)


def _chat(message: str, reply: str = SUMMARY, file: str = "a.md") -> list[dict]:
    return [{"role": "user", "content": f"@[skill:compare] @[file:{file}] {TASK}"}, {"role": "assistant", "content": reply},
            {"role": "user", "content": message}]


@pytest.mark.parametrize("text", [
    "Make this shorter please.", "Make that shorter", "Can you make it a bit shorter?", "Even shorter.", "Shorten this",
    "Translate that into Spanish.", "Please translate it into German", "Now in French", "In Spanish please",
    "Shorten it to 100 words", "Cut that down to two sentences", "Condense this into three bullet points",
    "Rephrase that", "Say that in simpler terms", "That’s too long", "Make this more formal", "Simplify the summary",
    "Can you shorten the summary to one paragraph?", "Thanks! Now make it shorter", "Make this shorter for my boss",
    "Your answer is too long, shorten it", "A shorter version please", "Make this half the length",
])
def test_messages_that_only_rework_the_last_reply(text) -> None:
    assert reworks_last_reply(text, _chat(text), "a.md")


@pytest.mark.parametrize("text", [
    "", "Now summarise this for me.", "Summarise it in two sentences", "Make the document shorter",
    "Make this letter shorter", "Translate the document into Spanish", "Translate this", "Make this longer",
    "Make this shorter and add the deadlines", "Shorten the second section", "Rewrite the first line",
    "Shorten the last sentence", "Translate page 2 into French", "Turn this into a checklist", "Is this too long?",
    "What does this say?", "When is it due?", "In March", "Write a short summary", "Give me a brief summary in French",
    "A one-page summary please", "Make this shorter for my letter", "Explain it in Spanish", "Thanks!", "Repeat that",
])
def test_other_messages_keep_the_document(text) -> None:
    assert not reworks_last_reply(text, _chat(text), "a.md")


@pytest.mark.parametrize(("text", "chat", "expected"), [
    ("Make this shorter", _chat("", file="b.md"), False),  # another document since
    ("Translate this into Spanish", _chat("", "On 14 February."), False),  # the document, more likely
    ("Translate that into Spanish", _chat("", "On 14 February."), True),
    ("Make that shorter", _chat("", "I can't access the document."), False),
    ("Make that shorter", _chat("", ""), False),
    ("Make that shorter", [{"role": "user", "content": "@[file:a.md] " + SUMMARY}, {"role": "user", "content": ""}], False),
    ("Make this shorter", _chat("")[2:], False), ("Make this shorter", [], False),
])
def test_the_chat_decides_what_this_can_mean(text, chat, expected) -> None:
    assert reworks_last_reply(text, chat, "a.md") is expected


# --- A skill and a document without a message -------------------------------------------------------------------------


def _draft(*, skills: int, kind: str = "file", body: str = "") -> ComposerDraft:
    names = ("compare", "planning")[:skills]
    return ComposerDraft(body=body, routing=[ComposerAttachment(kind=kind, id="library" if kind == "tool" else "a.md", label="a")],
                         skills=[ComposerSkillMention(id=n, label=n) for n in names])


@pytest.mark.parametrize(("skills", "words"), [(1, APPLY_SKILL_TO_DOCUMENT), (2, APPLY_SKILLS_TO_DOCUMENT)])
def test_a_document_and_a_skill_need_no_message(skills, words) -> None:
    draft = _draft(skills=skills)
    assert not draft.routing_requires_body()
    draft.fill_skill_request()
    assert draft.body == words and draft_from_text(serialize_draft(draft)).body == words


def test_a_message_is_never_replaced() -> None:
    draft = _draft(skills=1, body="Only the dates, please.")
    draft.fill_skill_request()
    assert draft.body == "Only the dates, please."


def test_the_composer_sends_the_request_in_words_the_user_sees() -> None:
    from ui.views import conversations_view as view

    class Sent(Exception):
        pass

    sent: list[str] = []

    def parse(raw):
        sent.append(raw)
        raise Sent

    composer = SimpleNamespace(
        _is_stop_mode=lambda: False, _composer_draft=_draft(skills=1), text_input=SimpleNamespace(toPlainText=lambda: ""),
        conversation_ingest_blocks_send=lambda: False, _prune_missing_composer_library_files_before_send=lambda: True,
        _before_send_callback=None)
    with patch.object(view, "parse_composer_input", parse), patch.object(view, "record_recent_attachment"), \
            patch.object(view, "record_recent_skill"), pytest.raises(Sent):
        view.ConversationsView._handle_text_submit(composer)
    assert APPLY_SKILL_TO_DOCUMENT in sent[0]


@pytest.mark.parametrize(("skills", "kind"), [(0, "file"), (1, "tool")])
def test_a_document_alone_or_a_search_still_needs_one(skills, kind) -> None:
    draft = _draft(skills=skills, kind=kind)
    assert draft.routing_requires_body()
    draft.fill_skill_request()
    assert draft.body == ""


# --- The notice -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("share", "percent"), [(0.374, "37%"), (0.001, "1%"), (0.999, "99%")])
def test_the_notice_says_how_much_was_used(share, percent) -> None:
    event = document_partial_event(session_id="s", name="Trip\nplan.pdf", share=share)
    assert percent in event.body and "“Trip plan.pdf”" in event.body
    assert event.severity == NotificationSeverity.WARNING  # information-level notices aren't shown in focus


def test_main_shows_the_notice() -> None:
    from main import Qube

    shown = []
    app = SimpleNamespace(window=SimpleNamespace(emit_notification=shown.append))
    Qube._on_llm_turn_notice(app, "s1", {"kind": "document_partial", "name": "a.pdf", "share": 0.4})
    assert "40%" in shown[0].body
