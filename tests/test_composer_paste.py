"""Pasted text stays text: a page about Qube names tokens such as ``@[tool:help]`` as examples."""
from __future__ import annotations

import pytest
from PyQt6.QtCore import QMimeData

from core.composer_attachments import pasted_as_text
from core.composer_skills import parse_composer_input
from ui.views.conversations_view import ChatComposerEdit

PAGE = "Type @[tool:help] or @[skill:builtin.star] and @[FILE:a.pdf], @[cap:x], @[chat:1::A]."


def _seen(text: str) -> str:
    return text.replace("\u2060", "")


@pytest.mark.parametrize("text", [PAGE, "@[tool:internet] What is new?", "@internet What is new?", "  @under the hood why?"])
def test_no_pasted_text_becomes_a_chip(text) -> None:
    pasted = pasted_as_text(text)
    clean, attachments, skills = parse_composer_input(pasted, lift_bare_mentions=True)
    assert not attachments and not skills and _seen(clean) == text.strip() and _seen(pasted) == text


@pytest.mark.parametrize("text", ["", "Hello", "mail me@example.com", "@somebody hello", "a[0] @[other:1] @[tool:]"])
def test_other_text_is_left_alone(text) -> None:
    assert pasted_as_text(text) == text


@pytest.fixture
def box(_qube_app):
    edit = ChatComposerEdit()
    yield edit
    edit.deleteLater()


def test_the_box_takes_foreign_tokens_as_text(box) -> None:
    mime = QMimeData()
    mime.setText(PAGE)
    box.insertFromMimeData(mime)
    text = box.toPlainText()
    assert _seen(text) == PAGE and not any(parse_composer_input(text)[1:])


def test_the_box_keeps_the_tokens_of_its_own_text(box) -> None:
    box.setPlainText(PAGE)
    box.selectAll()
    own = box.createMimeDataFromSelection()
    assert own.text() == PAGE
    box.clear()
    box.insertFromMimeData(own)
    assert box.toPlainText() == PAGE
