"""When a message counts as "remember this" (user instructions plan, U23)."""
from __future__ import annotations

import pytest

from core.memory_filters import EXPLICIT_REMEMBER_SHORT_MESSAGE_CHARS, detect_explicit_remember

LONG = " The harbour office published its yearly figures and compared them with the plan from spring." * 4


@pytest.mark.parametrize(
    ("message", "body"),
    [
        ("Remember that my sister is called Alice.", "my sister is called Alice"),
        ("please note that the project deadline is March", "the project deadline is March"),
        ("don't forget my wifi password is tulip", "my wifi password is tulip"),
        ("Please don’t forget my badge number is 9921", "my badge number is 9921"),
        ("don't forget I work nights this month", "I work nights this month"),
        ("Don't forget that my flight leaves on Friday", "my flight leaves on Friday"),
        ("keep in mind that I prefer dark mode", "I prefer dark mode"),
        ("make a note: I work part-time on Fridays", "I work part-time on Fridays"),
        ("Remember this: my car is a blue Skoda", "my car is a blue Skoda"),
        ("Store this in memory: my blood type is O negative", "my blood type is O negative"),
        ("Hey Qube, can you remember that my dentist is Dr Moss?", "my dentist is Dr Moss"),
        ("I moved last week. Remember that my new city is Leeds.", "my new city is Leeds"),
        ("Remember that my list is" + LONG, None),
        ("Remember that:\n- I like tea\n- I dislike coffee", None),
        ("@[skill:u.12345678] Remember that my lesson is on Tuesdays", "my lesson is on Tuesdays"),
    ],
)
def test_a_request_to_remember(message: str, body: str | None) -> None:
    found = detect_explicit_remember(message)
    assert found and (body is None or found == body)


@pytest.mark.parametrize(
    "message",
    [
        # The owner's case: a pasted text, with nothing but a skill to say what to do with it.
        "A project is temporary." + LONG + "\nAlso note that the definition mentions a business case." + LONG,
        LONG + " Remember that the figures are provisional.",
        "Fix this email: Hi Sam, please remember that the invoice is due on Friday. Thanks, Jo",
        "Translate into French: Keep in mind that the shop closes early",
        "I can't remember that film with the blue door, what was it?",
        "Do you remember that article about bees we discussed?",
        "My teacher told us to remember that water expands. Why does it?",
        "Don't forget to add a table at the end",
        "Don't forget my points when you rewrite it",
        "Remember that",
        "Remember that Alice",
        "",
    ],
)
def test_not_a_request_to_remember(message: str) -> None:
    assert detect_explicit_remember(message) is None


def test_a_later_sentence_counts_only_in_a_short_message() -> None:
    tail = " Remember that my cat is called Pixel."
    fits = "x" * (EXPLICIT_REMEMBER_SHORT_MESSAGE_CHARS - len(tail) - 1) + "." + tail
    assert len(fits) == EXPLICIT_REMEMBER_SHORT_MESSAGE_CHARS
    assert detect_explicit_remember(fits) and detect_explicit_remember("x" + fits) is None


def test_the_saved_message_reads_like_the_sent_one() -> None:
    """The reply is decided on one line without tokens, the memory on the message as saved."""
    from core.composer_skills import parse_composer_input

    for saved in (
        "@[skill:u.12345678] Remember that:\n- I like tea\n- I dislike coffee",
        "@[skill:u.12345678] A project is temporary.\nAlso note that it has a business case." + LONG,
    ):
        assert detect_explicit_remember(saved) == detect_explicit_remember(parse_composer_input(saved)[0])
