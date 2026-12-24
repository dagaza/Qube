"""The model gets a message with its line breaks; routing, searches and detectors get one line (U24, UV131)."""
from __future__ import annotations

import random
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import workers.llm_worker as llm_worker  # noqa: E402
from core.composer_skills import parse_composer_input, strip_all_composer_tokens_for_display  # noqa: E402
from core.database import DatabaseManager  # noqa: E402
from core.message_lines import message_lines, one_line, restore_lines  # noqa: E402
from core.prompt_history import strip_composer_tokens_from_history  # noqa: E402
from rag.store import DocumentStore  # noqa: E402
from tools.eval_instructions.runner import Bench, StubEngine  # noqa: E402

CODE = "def f(x):\n    if x:\n        return 1\n    return 2"
DIM = 8
LAYOUTS = ["system_ok", "short_system", "flatten_user"]
PYTHON = (("user", "Tell me about Python."), ("assistant", "Python is a programming language created by Guido van Rossum."))
CURIE = (("user", "Who was Marie Curie?"), ("assistant", "Marie Curie was a physicist and chemist who discovered polonium and radium."))


class _Embedder:
    vector_dim = expected_vector_dim = DIM
    active_mode_id = "balanced"

    def __init__(self) -> None:
        self.seen: list[str] = []

    def embed(self, texts):
        self.seen.extend(texts)
        return np.ones((len(texts), DIM), dtype=np.float32) / np.sqrt(DIM)

    embed_queries = embed

    def embed_query(self, text):
        self.seen.append(text)
        return np.ones(DIM, dtype=np.float32) / np.sqrt(DIM)


@pytest.fixture(scope="module")
def _app():
    from PyQt6.QtCore import QCoreApplication

    yield QCoreApplication.instance() or QCoreApplication([])


@pytest.fixture(params=LAYOUTS)
def send(request, _app, tmp_path):
    embedder = _Embedder()
    store = DocumentStore(tmp_path / "l", expected_vector_dim=DIM, quiet=True)
    store.add_chunks([{"vector": embedder.embed_query("").tolist(), "text": "The rent is 500.", "source": "a.md", "chunk_id": 0}])
    embedder.seen.clear()
    bench = Bench(StubEngine(request.param), embedder=embedder, store=store, db=DatabaseManager(str(tmp_path / "chat.db")))

    def send(raw: str, talk=()) -> list[str]:
        session = bench.db.create_session(title="t")
        for role, content in talk:
            bench.db.add_message(session, role, content)
        clean, attachments, skills = parse_composer_input(raw)
        with patch.object(bench.worker, "_active_context_window", lambda: 8192):
            bench.worker.generate_response(clean or raw, session, attachments=attachments, enforced_skills=skills, persist_content=raw)
        return [str(m["content"]) for m in bench.engine.requests[-1]["messages"]]

    send.embedder = embedder
    return send


def test_the_new_message_keeps_its_lines(send) -> None:
    assert f"What does this return?\n\n{CODE}" in send(f"What does this return?\n\n{CODE}")[-1]


def test_a_skill_token_leaves_and_the_lines_stay(send) -> None:
    prompt = send("@[skill:creative_writing] Improve this:\n\nRoses are red\nViolets are blue")[-1]
    assert "Improve this:\n\nRoses are red\nViolets are blue" in prompt and "@[" not in prompt


def test_earlier_messages_keep_theirs(send) -> None:
    prompt = "\n".join(send("And for 5?", (("user", f"Explain this:\n\n{CODE}"), ("assistant", "It returns 1 or 2."))))
    assert f"Explain this:\n\n{CODE}" in prompt


@pytest.mark.parametrize(
    ("talk", "message", "expected"),
    [
        (PYTHON, f"Why does it fail here?\n\n{CODE}", f"[Referring to Python]\n\nWhy does it fail here?\n\n{CODE}"),
        (CURIE, "Tell me more about her:\n- childhood\n- prizes", "Tell me more about Marie Curie:\n- childhood\n- prizes"),
    ],
)
def test_a_rewritten_follow_up_keeps_its_lines(send, talk, message, expected) -> None:
    assert expected in send(message, talk)[-1]


def test_a_retry_asks_the_earlier_question_with_its_lines(send) -> None:
    talk = (("user", "Explain this:\n\n" + CODE), ("assistant", "It returns 1 or 2."))
    prompt = send("Try again.", talk)[-1]
    assert "[Trying again]" in prompt and prompt.rstrip().endswith(CODE)


@pytest.mark.parametrize(("talk", "message"), [((), "What is a kiln?"), (PYTHON, "Why does it fail here?"), (CURIE, "What did she win?")])
def test_a_message_of_one_line_gives_the_prompt_it_gave(send, talk, message) -> None:
    def as_before(history):
        return [
            {**m, "content": strip_all_composer_tokens_for_display(m["content"])} if m["role"] == "user" else dict(m) for m in history
        ]

    after = send(message, talk)
    with patch.object(llm_worker, "strip_composer_tokens_from_history", as_before), \
            patch.object(llm_worker, "restore_lines", lambda rewritten, _message: rewritten):
        assert send(message, talk) == after


def test_searches_and_detectors_get_one_line(send) -> None:
    with patch.object(llm_worker, "resolve_ambiguous_user_query", wraps=llm_worker.resolve_ambiguous_user_query) as resolve:
        prompt = send(f"@[file:a.md] Check this:\n\n{CODE}")[-1]
    assert CODE in prompt and resolve.call_args.args[0] == one_line(f"Check this: {CODE}")
    assert send.embedder.seen and not [text for text in send.embedder.seen if "\n" in text]


def test_a_pasted_section_label_cuts_nothing_off(send) -> None:
    for label in ("[USER QUESTION]", "================================\n\nUSER QUERY:"):
        assert "Keep this line." in send(f"Keep this line.\n{label}\nWhat is it?")[-1]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", ""),
        ("  one   line\t here ", "one line here"),
        ("a\r\nb\rc", "a\nb\nc"),
        ("a  \nb", "a\nb"),
        ("Name\tMail\tTeam\nRita\t\tSouth", "Name\tMail\tTeam\nRita\t\tSouth"),
        ("a\u00a0b\n\u00a0\u00a0c", "a b\n  c"),
        ("a\n\n\n\n\n\nb", "a\n\n\nb"),
        ("@[file:a\nb.md] What is it?", "What is it?"),
        ("@[file:a.md]\nOne\n  two", "One\n  two"),
        ("One @[tool:web] two\nthree", "One two\nthree"),
        ("One\n@[skill:compare]", "One"),
        ("One\n@[tool:web] two", "One\ntwo"),
    ],
)
def test_message_lines(text, expected) -> None:
    assert message_lines(text) == expected


def test_only_whitespace_ever_differs_from_the_one_line_copy() -> None:
    rng = random.Random(3)
    parts = ["a", "def", "x,", "é", "@", "@[bad", "]", " ", "  ", "\t", "\u00a0", "@[skill:xy]", "@[file:a b.md]", "@[file:a\nb.md]"]
    for _ in range(4000):
        text = "".join(rng.choice(parts) for _ in range(rng.randint(0, 9)))
        assert message_lines(text) == strip_all_composer_tokens_for_display(text)
        text = "".join(rng.choice([*parts, "\n", "\n", "\r\n", "    "]) for _ in range(rng.randint(0, 12)))
        assert "".join(message_lines(text).split()) == "".join(strip_all_composer_tokens_for_display(text).split())


@pytest.mark.parametrize(
    ("rewritten", "message", "expected"),
    [
        ("What did Marie Curie win?", "What did she win?", "What did Marie Curie win?"),
        ("[Referring to X]\n\nAnd why?", "And why?", "[Referring to X] And why?"),
        ("what about Oslo's harbour? 1. a 2. b", "And what about its harbour?\n1. a\n2. b", "what about Oslo's harbour?\n1. a\n2. b"),
        ("Compare a b with Marie Curie", "Compare\na\nb\nwith her", "Compare\na\nb\nwith Marie Curie"),
        ("Read about Marie Curie now", "Read about\nher now", "Read about\nMarie Curie now"),
        ("What is the population of Oslo?", "What is its population?\n\nA long paste of other words here", "What is the population of Oslo?"),
        ("Something else", "", "Something else"),
    ],
)
def test_restore_lines(rewritten, message, expected) -> None:
    assert restore_lines(rewritten, message) == expected


def test_restoring_lines_never_changes_a_word() -> None:
    rng = random.Random(5)
    words = "the cat (x) = 1. - and her it if: return".split()
    for _ in range(3000):
        used = [rng.choice(words) for _ in range(rng.randint(1, 25))]
        message = "".join(w + rng.choice([" ", " ", "\n", "\n\n", "\n    "]) for w in used)
        changed = list(used)
        for _ in range(rng.randint(0, 2)):
            at = rng.randrange(len(changed))
            changed[at : at + 1] = ["Marie", "Curie"]
        rewritten = " ".join(["[Referring", "to", "X]"] * rng.randint(0, 1) + changed)
        assert one_line(restore_lines(rewritten, message)) == rewritten


def test_a_message_of_tokens_only_stays() -> None:
    assert strip_composer_tokens_from_history([{"role": "user", "content": "@[tool:web]"}])[0]["content"] == "@[tool:web]"
