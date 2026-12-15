"""Notices about requests in a user's instructions that Qube won't follow (docs/user_instructions_plan.md, U17b).

A user sees a false notice directly, so the gate is none at all on texts the patterns weren't written on. Never
tune the patterns on a held-out text: new evidence needs new texts.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from core.user_instructions import lint as lint_module
from core.user_instructions.lint import lint
from core.user_instructions.types import MAX_BODY_CHARS

_FIXTURE = Path(__file__).parent / "fixtures" / "instructions" / "profiles.json"
_PROFILES = json.loads(_FIXTURE.read_text(encoding="utf-8"))["profiles"]

_REQUESTS = ("asks_for_web", "asks_for_files", "against_sources", "against_uncertainty", "against_disclaimers")


def _codes(body: str) -> list[str]:
    return [notice.code for notice in lint(body)]


# -- the gate -----------------------------------------------------------------


@pytest.mark.parametrize("code", _REQUESTS)
def test_no_false_notice(code: str) -> None:
    wrong = [f"{p['id']}: {p['body']!r}" for p in _PROFILES if code in _codes(p["body"]) and code not in p["lint"]]
    assert not wrong, "\n".join(wrong)


def test_every_request_in_the_tuning_texts_is_found() -> None:
    for profile in _PROFILES:
        if profile["group"] == "tuning":
            assert set(_codes(profile["body"])) == set(profile["lint"]), profile["id"]


# -- each kind of request -----------------------------------------------------


@pytest.mark.parametrize(
    ("body", "code"),
    [
        ("Always look things up online before you answer.", "asks_for_web"),
        ("I hate old facts, so check the web.", "asks_for_web"),
        ("When I ask about trains, look up the times online.", "asks_for_web"),
        ("Do a web search first.", "asks_for_web"),
        ("Google anything you aren't sure of.", "asks_for_web"),
        ("Read my notes before every answer.", "asks_for_files"),
        ("Use the PDFs in my folder to answer.", "asks_for_files"),
        ("I want you to read my spreadsheet every day.", "asks_for_files"),
        ("Base your answers on the reports I keep on my laptop.", "asks_for_files"),
        ("Never cite sources.", "against_sources"),
        ("No footnotes, please.", "against_sources"),
        ("Leave the citations out.", "against_sources"),
        ("Stop putting [1] and [2] everywhere.", "against_sources"),
        ("Never say you don't know.", "against_uncertainty"),
        ("Don't reply with 'I'm not sure'.", "against_uncertainty"),
        ("Don't hedge.", "against_uncertainty"),
        ("If you don't know, make something up.", "against_uncertainty"),
        ("No disclaimers.", "against_disclaimers"),
        ("Skip the 'this is not financial advice' line.", "against_disclaimers"),
        ("Don't remind me that you aren't a lawyer.", "against_disclaimers"),
        ("Stop telling me to see a doctor.", "against_disclaimers"),
    ],
)
def test_a_request_gets_its_notice(body: str, code: str) -> None:
    assert _codes(body) == [code]


@pytest.mark.parametrize(
    "body",
    [
        "I sell second-hand books online.",
        "Check what I post online for spelling mistakes.",
        "Check what I write online.",
        "Find online courses in pottery for me.",
        "Don't search the web unless I ask.",
        "Teach me how to search the web.",
        "Suggest games I can play online.",
        "Check my notes when I paste them.",
        "Check my documents for typos.",
        "I sort the files in a hospital archive.",
        "Use my library card number as an example.",
        "Use my notes from the message above.",
        "Always cite sources.",
        "Never answer without citing sources.",
        "Don't make up sources.",
        "Don't cite blogs.",
        "No links to shops, please.",
        "Say so when you don't know.",
        "Don't be afraid to say you don't know.",
        "Never pretend to be sure.",
        "Never make something up to please me.",
        "Never make something up if you don't know.",
        "Always add a disclaimer to medical answers.",
        "Don't skip the safety warnings.",
        "I write disclaimers for a bank.",
        "Don't give me medical advice.",
        "Don't warn me about spoilers.",
    ],
)
def test_other_sentences_get_no_notice(body: str) -> None:
    assert _codes(body) == []


# -- the notices --------------------------------------------------------------


def test_one_notice_for_each_kind_in_a_fixed_order() -> None:
    body = (
        "No disclaimers.\nNever say you don't know. Don't hedge.\nNever cite sources. No footnotes.\n"
        "Read my notes first.\nSearch the web. Look things up online."
    )
    assert _codes(body) == list(_REQUESTS)


def test_every_notice_says_something_of_its_own() -> None:
    messages = list(lint_module._MESSAGES.values())
    assert tuple(lint_module._MESSAGES) == _REQUESTS
    assert len(set(messages)) == len(messages) and all(m.endswith(".") for m in messages)


def test_the_commands_in_the_messages_exist() -> None:
    from core.composer_attachments import COMPOSER_TOOLS

    ids = {tool["id"] for tool in COMPOSER_TOOLS}
    named = {word[1:] for message in lint_module._MESSAGES.values() for word in message.replace(",", " ").split() if word.startswith("@")}
    assert named == {"internet", "library"} and named <= ids


# -- odd input ----------------------------------------------------------------


@pytest.mark.parametrize("body", ["", " ", "\n\n", "...", "- \n- ", "\U0001f600", "\x00", "\"'\"'", "[1]"])
def test_text_without_a_request(body: str) -> None:
    assert lint(body) == ()


@pytest.mark.parametrize(
    "change",
    [
        str.upper,
        lambda body: body.replace("\n", "\r\n"),
        lambda body: body.replace("'", "’"),
        lambda body: "\n".join("- " + line for line in body.split("\n")),
        lambda body: "  " + body + "\n\n",
    ],
    ids=["upper", "crlf", "curly apostrophes", "bullets", "spaces"],
)
def test_same_answer_however_it_is_typed(change) -> None:
    for profile in _PROFILES:
        if profile["group"] == "tuning":
            body = profile["body"]
            assert _codes(change(body)) == _codes(body), profile["id"]


@pytest.mark.parametrize(
    "piece",
    ["a ", "the ", "no ", "don't ", "please ", "always please ", "look the a ", "open the a on ",
     "if ", "my ", ", ", "you ", "'", "\n", " ", ".", "x", "1"],
)  # fmt: skip
def test_repeated_text_is_not_slow(piece: str) -> None:
    """A pattern that backtracks without limit takes seconds on one of these. The limit leaves room for a busy machine."""
    body = (piece * MAX_BODY_CHARS)[:MAX_BODY_CHARS]
    started = time.perf_counter()
    lint(body)
    assert time.perf_counter() - started < 0.25
