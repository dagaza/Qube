"""The help on the user's own skills says what the app says and does (user instructions plan, U11b)."""
from __future__ import annotations

from pathlib import Path

import pytest

from core.help_corpus_retrieval import match_canonical_answer
from core.notification_types import skill_dropped_event
from core.user_instructions import types
from core.user_instructions.store import STORE_FILE_NAME

ROOT = Path(__file__).resolve().parents[1]
ARTICLE = (ROOT / "assets/help/en/source/features/your-own-skills.md").read_text(encoding="utf-8")
SKILL = "features.your_own_skills."


def _notice(reason: str) -> str:
    return skill_dropped_event(session_id="s", skills=[{"name": "X", "reason": reason, "with": ""}]).body


def test_the_limits() -> None:
    assert f"up to {types.MAX_SKILL_BODY_CHARS:,} characters long, and you can keep up to {types.MAX_SKILLS} skills" in ARTICLE
    assert (
        f"up to {types.MAX_NAME_CHARS} characters and a description up to {types.MAX_SKILL_DESCRIPTION_CHARS}." in ARTICLE
    )
    assert f"`{STORE_FILE_NAME}`" in ARTICLE


def test_the_names_on_screen() -> None:
    dialog = (ROOT / "ui/components/your_skills_dialog.py").read_text(encoding="utf-8")
    card = (ROOT / "ui/views/settings/sections/ai_models.py").read_text(encoding="utf-8")
    for name in ("New", "Save", "Delete"):
        assert f"**{name}**" in ARTICLE and f'QPushButton("{name}")' in dialog
    for name in ("Name", "What Qube should do"):
        assert f"**{name}**" in ARTICLE and f'"{name}", self.' in dialog
    for name in ("Your skills…", "Enable compositional reasoning skills"):
        assert f"**{name}**" in ARTICLE and f'"{name}"' in card


@pytest.mark.parametrize("reason", ["limit", "window", "missing"])
def test_the_notices(reason: str) -> None:
    text = _notice(reason).rsplit(": ", 1)[-1]
    assert f"{text}**" in ARTICLE.replace("**…", "**")


@pytest.mark.parametrize("reason", ["web_capability_blocked", "rag_capability_blocked"])
def test_the_notices_about_a_source_that_is_off(reason: str) -> None:
    source = "web search is off" if reason.startswith("web") else "library search is off"
    assert source in _notice(reason) and source in ARTICLE


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        ("How do I create a custom skill?", "where"),
        ("How long is a skill?", "limits"),
        ("Where are my skills stored?", "storage"),
        ("Can my skill search the web?", "cannot"),
        ("Why was my skill left out?", "left_out"),
        ("How long can a reply be?", ""),
        ("How do I write my own MCP server config?", ""),
        ("Where are my chats stored?", ""),
        ("What skills does Qube have?", ""),
    ],
)
def test_the_ready_answers(question: str, answer: str) -> None:
    found = (match_canonical_answer(question) or {}).get("id", "")
    assert found == SKILL + answer if answer else not found.startswith(SKILL)
