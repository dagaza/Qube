"""Questions that got no answer, and the message after them."""
from __future__ import annotations

import pytest

from core.unanswered import stands_alone, without_unanswered


@pytest.mark.parametrize("text", [
    "What is rocket booster?", "What is Qube?", "How does a rocket work?", "What's the weather in Paris?", "Write a poem about cats",
    "My bicycle is called Pebble.", "@[tool:internet] What is the capital of Spain?", "Compare the languages Rust and Go",
    "Summarise the text below. " + "It says that this is so. " * 10,
])
def test_messages_of_their_own(text) -> None:
    chat = [{"role": "user", "content": "What is one?"}, {"role": "user", "content": text}]
    assert without_unanswered(chat) == chat[1:]


@pytest.mark.parametrize("text", [
    "Try again.", "How about now?", "And in winter?", "in German please", "I mean the app", "What about cats?", "Why?", "Write it shorter",
    "Tell me more", "the second one", "or Berlin", "What else is there?", "Answer the previous question in German", "Und wie ist das im Winter genau?", "",
])
def test_messages_that_need_the_one_before(text) -> None:
    assert not stands_alone(text)
    chat = [{"role": "user", "content": "What is one?"}, {"role": "user", "content": text}]
    assert without_unanswered(chat) == chat


@pytest.mark.parametrize(("chat", "left"), [
    ("", ""), ("u:What is one?", "u:What is one?"),
    ("u:What is one?|a:1|u:What is two?", "u:What is one?|a:1|u:What is two?"),
    ("u:What is one?|u:What is two?|a:2|u:And three?", "u:What is two?|a:2|u:And three?"),
    ("u:What is one?|u:Try again.|u:What is two?", "u:What is two?"),
    ("u:What is one?|u:What is two?|u:Try again.", "u:What is two?|u:Try again."),
    ("u:What is one?|u:Try again.|a:1", "u:What is one?|u:Try again.|a:1"),
])
def test_the_whole_chat(chat, left) -> None:
    def read(text):
        return [{"role": {"u": "user", "a": "assistant"}[m[0]], "content": m[2:]} for m in text.split("|") if m]

    given = read(chat)
    assert without_unanswered(given) == read(left) and given == read(chat)
