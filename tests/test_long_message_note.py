"""A message too long to go in whole says so in the chat (external inference plan, C10e; CD45)."""
from __future__ import annotations

import types

import pytest
from PyQt6.QtCore import Qt

import main
from core.database import DatabaseManager
from core.theme.view_theme import theme_for
from tests.external_engine_bench import ExternalBench
from tests.fixtures.fake_inference_server import FakeInferenceServer
from tools.eval_instructions.runner import Bench, StubEngine
from ui.views.conversations_view import MessageWrapper, TurnErrorLabel
from workers.llm_worker import LLMWorker

LIMIT = LLMWorker.CHAT_HISTORY_SINGLE_MESSAGE_MAX_CHARS
MARK = "[…message truncated for context window]"
NOTE = "Only the first 13,959 of this message's {} characters were used. Attach the text as a document to work on all of it."


def _message(length: int) -> str:
    return ("The garden is quiet and dry. " * 3000)[: length - 1] + "."


class _Turns:
    """Turns on either engine: the last message of each prompt, and the notes."""

    def __init__(self, worker, db, prompts) -> None:
        self.worker, self.db, self._prompts, self.notes = worker, db, prompts, []
        worker.turn_notice.connect(self._note, Qt.ConnectionType.DirectConnection)
        self.session = db.create_session(title="long")

    def _note(self, session: str, notice: dict) -> None:
        if notice["kind"] == "message_shortened":
            assert session == self.session
            self.notes.append(notice)

    def ask(self, text: str) -> str:
        self.notes.clear()
        self.worker.generate_response(text, self.session)
        assert self.worker.wait(20_000)
        return str(self._prompts()[-1]["content"])


@pytest.fixture(params=["built-in", "external"])
def turns(request, _qube_app, tmp_path):
    if request.param == "built-in":
        bench = Bench(StubEngine("system_ok"), embedder=None, store=None, db=DatabaseManager(str(tmp_path / "chats.db")), prompt_date=None)
        yield _Turns(bench.worker, bench.db, lambda: bench.engine.requests[-1]["messages"])
        return
    with FakeInferenceServer() as server:
        bench = ExternalBench(server, tmp_path)
        bench.reset()
        yield _Turns(bench.worker, bench.db, lambda: server.requests[-1].body["messages"])


# ---------------------------------------------------------------- when


@pytest.mark.parametrize(("length", "cut"), [(LIMIT - 1, False), (LIMIT, False), (LIMIT + 1, True), (63_389, True)])
def test_only_a_message_that_was_cut_has_a_note(turns, length, cut) -> None:
    prompt = turns.ask(_message(length))
    assert (MARK in prompt) is cut
    assert [n["message"] for n in turns.notes] == ([NOTE.format(f"{length:,}")] if cut else [])
    if cut:
        assert _message(length)[:13_959] + "\n\n" + MARK in prompt, "the number is the number"
        assert turns.notes[0]["message_id"] == str(turns.db.get_session_history(turns.session)[0]["id"])


def test_an_older_long_message_has_no_second_note(turns) -> None:
    turns.ask(_message(20_000))
    assert len(turns.notes) == 1
    turns.ask("Thanks!")
    assert turns.notes == []


def test_a_long_reply_has_none(turns) -> None:
    turns.db.add_message(turns.session, "user", "Write a long story.")
    turns.db.add_message(turns.session, "assistant", _message(20_000))
    turns.ask("Thanks!")
    assert turns.notes == []


def test_no_history_no_note() -> None:
    LLMWorker._tell_if_shortened(types.SimpleNamespace(CHAT_HISTORY_SINGLE_MESSAGE_MAX_CHARS=LIMIT), [])


# ---------------------------------------------------------------- the chat


def _rows(view) -> list[str]:
    """The transcript, from top to bottom."""
    rows = [view.transcript_layout.itemAt(i).widget() for i in range(view.transcript_layout.count())]
    names = []
    for row in rows:
        if row is view._agent_typing_wrapper:
            names.append("dots")
        elif isinstance(row, MessageWrapper):
            names.append(row.bubble.text() if isinstance(row.bubble, TurnErrorLabel) else "user" if row.is_user else "reply")
    return names


@pytest.fixture
def view(main_window, monkeypatch):
    view = main_window.conversations_view
    chats = {"one": [{"id": "m1", "role": "user", "content": "Long"}], "two": [{"id": "m2", "role": "user", "content": "Hello"}]}
    monkeypatch.setattr(view, "db", types.SimpleNamespace(get_session_history=lambda sid: chats.get(sid, []), chats=chats))
    for name in ("_sync_telemetry_session_egress", "_restore_session_sticky_file_chip"):
        monkeypatch.setattr(view, name, lambda *_a: None)
    before = view.active_session_id
    view._clear_transcript()
    view.active_session_id = "one"
    yield view
    view._message_notes.clear()
    view._clear_transcript()
    view.active_session_id = before


def _tell(view, session: str = "one", message_id: str = "m1", note: str = "Only the <b>first</b>.") -> None:
    """As the worker's notice arrives. ``window`` has no ``emit_notification``: the note is in the chat, whatever the settings."""
    app = types.SimpleNamespace(window=types.SimpleNamespace(conversations_view=view))
    main.Qube._on_llm_turn_notice(app, session, {"kind": "message_shortened", "message_id": message_id, "message": note})


def test_the_note_stays_under_its_message(view) -> None:
    note = "Only the <b>first</b>."
    view.log_user_message("Long", pending_assistant=True)
    _tell(view)
    assert _rows(view) == ["user", note, "dots"], "the reply is still on its way"
    assert view.findChild(TurnErrorLabel).textFormat() == Qt.TextFormat.PlainText
    view.log_agent_token("Fine.")
    assert _rows(view) == ["user", note, "reply"]
    view.db.chats["one"] += [{"id": "m3", "role": "assistant", "content": "Fine."}, {"id": "m4", "role": "user", "content": "Thanks"}]
    view._open_session("two")
    assert _rows(view) == ["user"]
    view._open_session("one")
    assert _rows(view) == ["user", note, "reply", "user"]


@pytest.mark.parametrize("kind", ["prompt_cut", "answered_without_thinking"])
def test_a_note_after_the_reply_joins_the_first(view, kind) -> None:
    view.log_user_message("Earlier")
    view.log_agent_token("Yes.")
    view._is_agent_typing = False
    view.log_user_message("Long", pending_assistant=True)
    _tell(view, note="Shortened.")
    view.log_agent_token("Fine.")
    app = types.SimpleNamespace(window=types.SimpleNamespace(conversations_view=view))
    main.Qube._on_llm_turn_notice(app, "one", {"kind": kind, "message_id": "m1", "message": "Cut."})
    assert _rows(view) == ["user", "reply", "user", "Shortened.", "Cut.", "reply"]
    view._open_session("one")
    assert _rows(view) == ["user", "Shortened.", "Cut."]


def test_a_note_for_another_chat_waits_there(view) -> None:
    view.log_user_message("Long")
    _tell(view, "two", "m2", "Cut.")
    assert _rows(view) == ["user"]
    view._open_session("two")
    assert _rows(view) == ["user", "Cut."]


def test_the_note_follows_the_theme(view, monkeypatch) -> None:
    _tell(view)
    label, sheets = view.findChild(TurnErrorLabel), []
    for dark in (True, False):
        theme = theme_for(is_dark=dark)
        monkeypatch.setattr(view, "_theme", lambda *_a, _theme=theme, **_k: _theme)
        view._refresh_transcript_theme()
        sheets.append(label.styleSheet())
        assert str(theme.warning) in sheets[-1] and str(theme.text_secondary) in sheets[-1]
    assert sheets[0] != sheets[1]
