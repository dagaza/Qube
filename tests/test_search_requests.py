"""Naming a document or the web is no request to search it (user instructions plan, U27a)."""
from __future__ import annotations

import pytest

from core.memory_filters import (
    compute_web_capability_blocked,
    detect_file_search_intent,
    detect_hard_explicit_web_request,
    query_explicitly_requests_library_search,
    query_has_lexical_library_signal,
    query_implies_live_web_intent,
)

from core.search_requests import is_about_a_text_in_the_chat

# As the router reports a word it matched itself.
BY_WORD = {
    "rag_score_source": "substring", "rag_score_final": 0.5, "web_score_source": "substring", "web_score_final": 0.5,
}


def _library(text: str) -> bool:
    return query_explicitly_requests_library_search(text, decision=BY_WORD)


def _web(text: str) -> bool:
    return detect_hard_explicit_web_request(text) or query_implies_live_web_intent(text, decision=BY_WORD)


@pytest.mark.parametrize("text", [
    "Write a one-page document about bees.",
    "How do I make a PDF smaller?",
    "Explain what a citation is.",
    "Sort these according to size: whale, ant, dog.",
    "Which documents do I need to rent a flat?",
    "What should a readme contain?",
    "Explain what a spec is in software projects.",
    "What is a knowledge base in customer support?",
    "I uploaded a video yesterday and it has 12 views. Is that normal?",
    "My printer won't print a PDF. What can I try?",
    'Translate "please sign the document" into Spanish.',
    "Tell me about a good documentary on whales.",
    "How should I name my files so I can find them again?",
    "What does the letter Q look like in cursive?",
    "Which file format is best for photos?",
    "Wie kann ich ein PDF verkleinern?",
    "¿Cómo puedo firmar un documento?",
    "Is there a record for the longest hiccups?",
    # A text in the message itself, or a document in a story: not one to search for.
    "Check this letter for typos: Dear Ms Holm, thank you for yor visit.",
    "Is this contract clause fair? The tenant pays for all repairs.",
    "The letter says I owe 200 euros. What are my options?",
    "Review the report below and make it shorter: Sales rose in May.",
    'Find the error in this file: print("hello"',
    "My boss read my report and sighed. What could that mean?",
    "Is a pdf better than a photo for a scanned receipt?",
    'In the notes of a perfume, what does "base" mean?',
    "Write a story that starts in the library of an old school.",
    "How do I change the contents of the pdf?",
    "Write the contents of the readme for my app.",
    "Explain the file formats Word can open.",
    "Who won the battle of Hastings?",
    "How do I stop reading the latest news?",
    "Find a name for my online bakery.",
    "Google Maps won't load. What can I try?",
    "Who won more grand slams, Borg or Connors?",
    "Write a poem about the weather in April.",
    "Describe the weather on Mars.",
    "What is the weather symbol for fog?",
    "How do I write a cover letter for Google?",
    "How do I add a Google Calendar event with the keyboard?",
    "Explain how a search engine like Google ranks pages.",
    "How did people live before we had everything on the web?",
    "How do I check if an online shop is real?",
    "Is it rude to look at my phone while talking to people online?",
    'Look at this sentence: "She works online." Is it correct?',
    "Find a better word for \"online\".",
    "Write a news article about a village that found a treasure.",
    "What does it mean to browse the web in private mode?",
])
def test_naming_a_document_or_the_web_is_no_request(text: str) -> None:
    assert not _library(text) and not detect_file_search_intent(text) and not _web(text)
    assert not compute_web_capability_blocked(
        explicit_web_request=_web(text), mcp_internet_enabled=False, web_vetoed=True, query=text, decision=BY_WORD
    )


@pytest.mark.parametrize("text", [
    "What does the onboarding pdf say about holidays?",
    "Summarise the document about the roof repair.",
    "What does the manual say about descaling?",
    "Which of my documents mentions the boiler?",
    "Which pdf talks about solar panels?",
    "How many of my documents are about tax?",
    "I uploaded a report on otters. What are its main points?",
    "What did the uploaded letter ask me to do?",
    "What does the contract I uploaded say about notice?",
    "According to the lease document, who pays for the heating?",
    "Give me the key points of the pdf on composting.",
    "Does the pdf mention a deposit?",
    "Tell me what's in the document called budget 2026.",
    "What does my knowledge base say about onboarding?",
    "Is there any reference for lime mortar in my notes?",
    "What does lease.pdf say about pets?",
    "What does the letter from the council say?",
    'Summarise the "Boiler manual" document.',
    'According to "Garden plan.pdf", where do the beans go?',
    "Can you check what the boiler manual says about pressure?",
    "In the handbook, how many days off do I get?",
    "Is there a mention of asbestos?",
    # Writing and how-to questions that point at the user's own documents.
    "Draft an email to my landlord based on my notes about the leak.",
    "Write a summary of my notes on composting.",
    "How do my notes describe the old valve?",
    "Why does the report I uploaded say the bridge is unsafe?",
    "Translate the document into Spanish.",
    "Explain the clause on pets in the lease document.",
    "Who is named as executor in the document?",
    "Was steht in der PDF über den Mietvertrag?",
    "¿Qué dicen mis documentos sobre el alquiler?",
    "Résume le document sur le toit.",
])
def test_a_request_for_the_users_documents_counts(text: str) -> None:
    assert _library(text) and not _web(text)
    assert _library(text.upper()) and _library(f"Hi Qube! {text} Thanks.")


@pytest.mark.parametrize("text", [
    "Search the web for a good ramen recipe.",
    "Search the internet for the manual of a Bosch drill.",
    "Google the opening hours of the Louvre.",
    "Can you google that for me?",
    "Can you look it up online?",
    "Check online whether the museum is open on Monday.",
    "Do a web search for second-hand kayaks.",
    "Is there anything on the web about the old mill in Hallstatt?",
    "What do people on the internet say about the new tram line?",
    "Explain how kites work, and search the web for a good kit.",
    "How do I fix a tap? Look it up online.",
    "Go online and find a recipe for borscht.",
    "Is there anything online about the new bus line?",
    "Suche im Internet nach einem Rezept für Ramen.",
])
def test_a_request_for_the_web_counts(text: str) -> None:
    assert detect_hard_explicit_web_request(text) and not _library(text)


@pytest.mark.parametrize("text", [
    "What's the weather in Oslo today?",
    "Weather tomorrow in Lyon?",
    "Any news on the election?",
    "Give me today's news.",
    "Who won the match last night?",
    "Who won the Nobel Prize in Physics this year?",
    "What's the euro to dollar exchange rate right now?",
    "Write a short summary of the latest news about Iceland.",
])
def test_a_question_about_live_things_counts(text: str) -> None:
    assert query_implies_live_web_intent(text) and not _library(text)


def test_managing_the_library_is_no_request() -> None:
    text = "How can I remove entries from my library?"
    assert not _library(text) and not query_has_lexical_library_signal(text)


def test_a_record_in_a_document_is_searched_for() -> None:
    assert detect_file_search_intent("Is there any record of the repair in the reports?")


def test_a_long_message_without_an_end_is_read_quickly() -> None:
    import time

    start = time.perf_counter()
    for text in ("the " * 75, "my a " * 60, "look " * 60, "uploaded a " * 27):
        _library(text), _web(text)
    assert time.perf_counter() - start < 1.0


# ------------------------------------------------------------------ a text in the chat (U27b)

CONTRACT = (
    "Here is the contract I was sent. The work starts on 4 March and the fee is 900 euros, paid in two parts. Either side"
    " may end the agreement with three weeks' notice in writing. The painter brings the ladders and the paint; the owner"
    " clears the rooms beforehand. Damage to the floor is paid for by the painter. Extra rooms cost 150 euros each."
)
LETTER = (
    "Dear Ms Holm,\n\nI am writing about the noise from the pump in the yard. It has run every night this week from eleven"
    " until about four, and none of us can sleep. Could you please have it looked at, or switch it off at night until it is"
    " repaired? I would be glad to be there when the technician comes. Thank you for your help.\n\nKind regards"
)
BEES = "Bees collect nectar from flowers and dry it in the hive until it is thick enough to keep. " * 5
PASTED = [("user", CONTRACT), ("assistant", "Thanks. What would you like to know?")]
WROTE = [("user", "Write a letter to my neighbour about the noisy pump."), ("assistant", LETTER)]
TALKED = [("user", "How do bees make honey?"), ("assistant", BEES)]
ANSWERED = [("user", "What does the lease say about pets?"), ("assistant", "The lease allows one cat. [1] " + BEES)]


@pytest.mark.parametrize(("earlier", "text"), [
    (PASTED, "What does the contract say about notice?"),
    (PASTED, "Summarise the document."),
    (PASTED + TALKED, "According to the contract, who brings the ladders?"),
    (WROTE, "Translate the letter into Spanish."),
    (WROTE, "Read the letter about the pump again and make it friendlier."),
    ([], "What does the contract say about notice?\n\n" + CONTRACT),
    ([], CONTRACT + "\n\nSummarise the document."),
    ([], "Compare the letter with the reply below.\n\n" + LETTER),
])
def test_a_text_in_the_chat_is_no_library_request(earlier, text) -> None:
    assert _library(text) and is_about_a_text_in_the_chat(text, earlier)


@pytest.mark.parametrize(("earlier", "text"), [
    ([], "What does the contract say about notice?"),
    ([("user", "I got a contract."), ("assistant", "Congratulations!")], "What does the contract say about notice?"),
    (PASTED, "What do my files say about the boiler pressure?"),
    (PASTED, "What does lease.pdf say about pets?"),
    (PASTED, "What does the van contract say about mileage?"),
    (PASTED, "What does the contract I uploaded say about notice?"),
    (WROTE, "What does the letter from the council say?"),
    (WROTE, "What does the onboarding pdf say about holidays?"),
    (TALKED, "What does the lease say about subletting?"),
    ([], "What does the insurance pdf I uploaded say about this? " + CONTRACT),
])
def test_another_document_is_still_a_library_request(earlier, text) -> None:
    assert _library(text) and not is_about_a_text_in_the_chat(text, earlier)


def test_a_second_question_about_a_library_document_is_one_too() -> None:
    text = "What does the lease say about heating?"
    assert is_about_a_text_in_the_chat(text, ANSWERED)
    assert not is_about_a_text_in_the_chat(text, ANSWERED, follows_library_answer=True)
    # A text in the message itself comes first.
    assert is_about_a_text_in_the_chat("Summarise the document.\n\n" + CONTRACT, ANSWERED, follows_library_answer=True)
