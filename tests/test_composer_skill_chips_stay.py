"""Skill chips stay in the composer after send, whatever the document setting says, until the user removes them or
opens another chat (U19; UD13d, UD88; UV37). The view's methods run on a stand-in host: no window is built."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from core.composer_attachments import ComposerAttachment
from core.composer_draft import ComposerDraft, remove_skill_at, serialize_draft
from core.composer_skills import ComposerSkillMention, parse_composer_input
from ui.views.conversations_view import ConversationsView

_SKILL = ComposerSkillMention(id="socratic_tutor", label="Socratic tutor")
_FILE = ComposerAttachment(kind="file", id="notes.pdf", label="notes.pdf")
_TOOL = ComposerAttachment(kind="tool", id="internet", label="Internet")


def _host(draft: ComposerDraft) -> SimpleNamespace:
    return SimpleNamespace(
        _composer_draft=draft,
        text_input=MagicMock(),
        _refresh_composer_chip_strip=MagicMock(),
        _sync_session_sticky_file_from_draft=MagicMock(),
    )


def _sent(keep_file: bool) -> SimpleNamespace:
    host = _host(ComposerDraft(body="Why is the sky blue?", routing=[_FILE, _TOOL], skills=[_SKILL]))
    with patch("core.app_settings.get_composer_keep_document_attached_for_chat", return_value=keep_file):
        ConversationsView._reset_composer_after_send(host)
    return host


def test_the_skill_chip_stays_after_send_and_is_shown() -> None:
    host = _sent(keep_file=True)
    assert [s.id for s in host._composer_draft.skills] == ["socratic_tutor"]
    assert [a.id for a in host._composer_draft.routing] == ["notes.pdf"]  # the tool chip clears, as before
    assert host._composer_draft.body == ""
    host._refresh_composer_chip_strip.assert_called_once_with()
    host.text_input.clear.assert_called_once_with()


def test_the_skill_chip_stays_with_the_document_setting_off() -> None:
    host = _sent(keep_file=False)
    assert [s.id for s in host._composer_draft.skills] == ["socratic_tutor"]
    assert host._composer_draft.routing == []


def test_the_next_message_carries_the_skill_again() -> None:
    host = _sent(keep_file=False)
    host._composer_draft.body = "And why are sunsets red?"
    _clean, _attachments, skills = parse_composer_input(serialize_draft(host._composer_draft))
    assert skills == ("socratic_tutor",)


def test_the_close_button_removes_it() -> None:
    host = _sent(keep_file=False)
    assert remove_skill_at(host._composer_draft, 0).skills == []


def test_opening_another_chat_clears_it() -> None:
    host = _sent(keep_file=False)
    ConversationsView._reset_composer_draft(host)
    assert host._composer_draft.skills == []
