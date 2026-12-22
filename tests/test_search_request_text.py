"""A pasted text isn't a request to search the library or the web (user instructions plan, U23b)."""
from __future__ import annotations

import pytest

from core.memory_filters import (
    SEARCH_REQUEST_SHORT_MESSAGE_CHARS,
    detect_file_search_intent,
    detect_hard_explicit_web_request,
    query_explicitly_requests_library_search,
    query_has_lexical_library_signal,
    query_implies_live_web_intent,
    search_request_text,
)

CLUB = (
    " The rowing club was founded by six friends with no boat. They trained at dawn, argued about colours and lost every"
    " race that season. In the third year the town came to watch, and a baker sold rolls on the bank. The friends still row."
)
# As the router reports a word it matched itself.
BY_WORD = {
    "rag_score_source": "substring", "rag_score_final": 0.5, "web_score_source": "substring", "web_score_final": 0.5,
}


def _library(text: str) -> bool:
    return query_explicitly_requests_library_search(text, decision=BY_WORD) or query_has_lexical_library_signal(text)


def _web(text: str) -> bool:
    return detect_hard_explicit_web_request(text) or query_implies_live_web_intent(text, decision=BY_WORD)


@pytest.mark.parametrize(
    "sentence",
    [
        "The prizes were given out according to an agreed plan.",
        "Every member signs a document in January.",
        "Old photos are kept in the library of the school.",
        "Is there a mention of the flood? Nobody knows.",
        "Someone found the first trophy online for a small sum.",
        "The race was shown on the internet for the first time.",
        "People ask what the weather in April is like.",
        "It made the latest news in two towns.",
        "Then came news from the river.",
    ],
)
def test_words_inside_a_pasted_text_are_no_request(sentence: str) -> None:
    text = f"{CLUB} {sentence}{CLUB}"
    assert not _library(text) and not detect_file_search_intent(text) and not _web(text)
    assert _library(sentence) or _web(sentence)  # The same words count in a short message, as before.


@pytest.mark.parametrize(
    ("message", "library"),
    [
        ("Search my notes for anything like this:" + CLUB + CLUB, True),
        ("What do my files say about this?" + CLUB + CLUB, True),
        ("Hello. Please check my documents for this text." + CLUB + CLUB, True),
        (CLUB + CLUB + " Is there any mention of this in my documents? Thanks!", True),
        ("Hi Qube! Search the web for this club." + CLUB + CLUB, False),
        (CLUB + CLUB + "\n\nWhat's the latest news about this club?", False),
        ("Find the club online:\n" + CLUB + CLUB, False),
    ],
)
def test_a_request_before_or_after_a_pasted_text_counts(message: str, library: bool) -> None:
    assert _library(message) if library else _web(message)


def test_a_short_message_is_read_whole() -> None:
    limit = SEARCH_REQUEST_SHORT_MESSAGE_CHARS
    start, middle, end = "The first sentence is long enough. ", "The pdf is here. ", "The last sentence is long enough."
    fits = start + middle + "z" * (limit - len(start + middle + end) - 2) + ". " + end
    assert len(fits) == limit
    assert search_request_text(fits) == fits and _library(fits)
    assert not _library(fits.replace("z", "zz", 1))


def test_a_long_text_without_sentences_is_cut() -> None:
    limit = SEARCH_REQUEST_SHORT_MESSAGE_CHARS
    text = "a" * limit + " pdf " + "b" * limit
    assert search_request_text(text) == "a" * limit + "\n" + "b" * limit
    assert search_request_text("") == "" and search_request_text(None) == ""
