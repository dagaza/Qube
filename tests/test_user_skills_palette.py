"""The user's own skills in the composer: marked "Yours", found beside Qube's, and never shown by their id (user
instructions plan, U10b; UD106, UD109; UV128). Made-up text."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from core import composer_discoverability as recent
from core.composer_draft import draft_from_text, serialize_draft, skill_chip_tooltip
from core.composer_mention_search import _score_skill, search_composer_mentions
from core.composer_skills import ComposerSkillMention, skill_mention_from_id, skill_row_detail
from core.skills import registry
from core.skills.registry import iter_builtin_skills, iter_skills
from core.user_instructions.store import STORE_FILE_NAME, InstructionStore
from ui.components.composer_mention_popup import ComposerMentionPopup


@pytest.fixture
def store(tmp_path, monkeypatch: pytest.MonkeyPatch) -> InstructionStore:
    own = InstructionStore(tmp_path / STORE_FILE_NAME)
    monkeypatch.setattr(registry, "get_instruction_store", lambda: own)
    monkeypatch.setattr(recent, "user_data_root", lambda: tmp_path)
    return own


def _skills(query: str) -> list:
    return [hit for hit in search_composer_mentions(query, db=None) if hit.section == "skills"]


def _ids(query: str) -> list[str]:
    return [hit.payload.id for hit in _skills(query)]


# ---------------------------------------------------------------- the search


def test_many_skills_do_not_hide_a_better_match_of_qube_s(store: InstructionStore) -> None:
    alone = _ids("research")
    assert alone == ["research_synthesis", "scientific_research"]
    for n in range(50):
        store.create_skill(f"Report {n}", "Start with the result.", "A research plan")
    found = _ids("research")
    assert found[:2] == alone and len(found) == 8 and all(i.startswith("u.") for i in found[2:])


def test_the_best_eight_are_shown(store: InstructionStore) -> None:
    for n in range(20):
        store.create_skill(f"Report {n}", "x", "planning, research and writing")
    for query in ("p", "re", "plan", "research", "writing", "a"):
        scores = sorted(
            (_score_skill(query, ComposerSkillMention(s.id, s.name), s.description) for s in iter_skills()), reverse=True
        )
        assert [hit.score for hit in _skills(query)] == [s for s in scores if s > 0][:8], query


def test_among_equal_matches_the_user_s_come_first(store: InstructionStore) -> None:
    assert _ids("socratic") == ["socratic_tutor"]
    ids = {store.create_skill(f"Socratic {n}", "x").id for n in range(8)}
    assert set(_ids("socratic")) == ids  # every name begins with it, Qube's too (UD106)


def test_the_hidden_id_is_not_scored(store: InstructionStore) -> None:
    own = store.create_skill("Weekly summary", "x")
    (hit,) = [h for h in _skills("u") if h.payload.id == own.id]
    assert hit.score == 50  # inside the name, not at its start
    assert _score_skill("socratic_tutor", ComposerSkillMention("socratic_tutor", "Socratic tutor")) == 100


# ---------------------------------------------------------------- "Yours"


def test_the_user_s_rows_say_yours(store: InstructionStore) -> None:
    plain = store.create_skill("Weekly report", "x")
    described = store.create_skill("Weekly plan", "x", "For the team")
    assert {h.label: h.subtitle for h in _skills("weekly") if h.payload.id.startswith("u.")} == {
        "Weekly report": "Yours", "Weekly plan": "Yours · For the team",
    }
    assert skill_chip_tooltip(skill_mention_from_id(plain.id)) == "Weekly report — Yours"
    assert skill_chip_tooltip(skill_mention_from_id(described.id)) == "Weekly plan — Yours · For the team"
    for skill in iter_builtin_skills():
        assert skill_row_detail(skill.id) == skill.description.strip()
        assert skill_chip_tooltip(ComposerSkillMention(skill.id, skill.name)) == f"{skill.name} — {skill.description}"


def test_the_list_opened_on_skills_says_it_too(store: InstructionStore) -> None:
    twin = next(iter(iter_builtin_skills()))
    own = store.create_skill(twin.name, "x", "For the team")  # a name may equal one of Qube's
    rows: list = []
    popup = SimpleNamespace(
        _search_query=lambda: twin.name, _list=SimpleNamespace(addItem=rows.append, count=lambda: len(rows)),
        _apply_row_tooltip=lambda row, tip: row.setToolTip(tip),
    )
    ComposerMentionPopup._populate_skills(popup)
    assert rows[0].text() == f"{twin.name} — Yours · For the team"
    assert rows[0].toolTip() == f"{twin.name} — Yours · For the team. Added to your message as prompt guidance."
    assert rows[1].text() == f"{twin.name} — {twin.description}"
    assert rows[1].toolTip() == f"{twin.name}. {twin.description} Inserts @[skill:{twin.id}] as prompt guidance."
    assert not any(own.id in text for row in rows for text in (row.text(), row.toolTip()))


# ---------------------------------------------------------------- recently used


def test_a_deleted_skill_leaves_the_recent_list_and_the_file(store: InstructionStore) -> None:
    own = store.create_skill("Weekly report", "x")
    recent.record_recent_mention(kind="tool", mention_id="library", label="Library")
    recent.record_recent_skill(skill_mention_from_id(own.id))
    assert [m.label for m in recent.list_recent_mentions()] == ["Weekly report", "Library"]
    store.update_skill(own.id, name="Monthly report", body="x", description="")
    assert recent.composer_hint_entries()[0][0].label == "Monthly report"
    store.delete_skill(own.id)
    assert [m.id for m in recent.list_recent_mentions(limit=1)] == ["library"]
    recent.record_recent_mention(kind="tool", mention_id="internet", label="Internet")
    saved = json.loads(recent.recent_tokens_path().read_text(encoding="utf-8"))["tokens"]
    assert [t["id"] for t in saved] == ["internet", "library"]


def test_sending_a_deleted_skill_s_chip_does_not_bring_it_back(store: InstructionStore) -> None:
    recent.record_recent_skill(ComposerSkillMention("u.0000dead", "Weekly report"))
    assert recent.list_recent_mentions() == [] and recent.composer_hint_entries()[1] is True
    recent.record_recent_skill(ComposerSkillMention("unknown_skill", "Unknown"))  # not one of the user's: as before
    assert [m.id for m in recent.list_recent_mentions()] == ["unknown_skill"]


# ---------------------------------------------------------------- the chip


def test_a_deleted_skill_s_chip_shows_words(store: InstructionStore) -> None:
    text = "@[skill:u.0000dead] @[skill:socratic_tutor] @[skill:unknown_skill] Hello"
    draft = draft_from_text(text)
    assert [s.label for s in draft.skills] == ["Deleted skill", "Socratic tutor", "unknown_skill"]
    assert skill_chip_tooltip(draft.skills[0]) == "This skill no longer exists, so it isn't used."
    assert skill_chip_tooltip(draft.skills[2]) == "Skill guidance: unknown_skill"
    assert "@[skill:u.0000dead]" in serialize_draft(draft)  # the token stays, so the turn can say what it left out
