"""
Does a message ask Qube to search the user's documents or the web? (User instructions plan, U27a.)

Naming a document or the web isn't enough: "How do I make a PDF smaller?" and
"Write a poem about the weather" ask for neither. Each sentence is read by
itself, and how-to, word and writing questions only count when they point at
the user's own documents or carry a search command of their own.

Text only, English first, with the plainest German, Spanish, French, Italian,
Portuguese and Dutch forms. ``core.memory_filters`` decides which part of a
long message is read, and holds the older "look into my files" patterns.
"""
from __future__ import annotations

import re

# Words between "the" and "document", never a new "in this …".
_WORDS = r"(?:(?!(?:in|on|at|to|for|of|from|with|and|or|is|was|a|an|the|this|that|these|those)\s)[\w'’-]+\s+)"
_DOC = (
    r"(?:pdfs?|documents?|docs?|files?|notes?|manuals?|handbooks?|specs?|specifications?|readmes?|reports?"
    r"|contracts?|letters?|surveys?|scans?|leases?)"
)
# "my garden notes", "our library"
_OWN = (
    rf"(?:my|our)\s+{_WORDS}{{0,2}}?(?:pdfs?|documents?|docs?|files?|notes?|library|knowledge\s*base|manuals?"
    r"|handbooks?|reports?|contracts?|papers?)"
)
# "the lease document", "which pdf"; but "this letter" is most often one in the message itself.
_THE = (
    rf"(?:(?:the|which|my|our)\s+{_WORDS}{{0,3}}?{_DOC}(?!\s+(?:below|above|card)\b)"
    rf"|(?:this|that|these|those)\s+{_WORDS}{{0,3}}?(?:pdfs?|documents?|docs|readme))"
)
# "lease.pdf"
_FILE_NAME = r"[\w-]+\.(?:pdf|docx?|odt|rtf|txt|md|epub)\b"
_SAYS = (
    r"(?:says?|said|states?|stated|mentions?|mentioned|contains?|covers?|talks?\s+about|asks?|includes?|lists?"
    r"|describes?|explains?|shows?)"
)
# "What does the letter say?", but not "The letter says I owe money."
_ASKING = r"\b(?:what|which|where|who|when|why|how|do|does|did|if|whether)\b"
_READ = (
    r"(?:summari[sz]e|quote|read|open|find|show|search|check|scan|compare|review|go\s+through"
    r"|look\s+(?:in|into|through|at)|list|extract|use|explain|translate)"
)

_START = r"^(?:(?:hi|hello|hey|please|ok(?:ay)?|so|and|but|qube)[\s,!]+)*"
_HOW_TO = re.compile(
    _START
    + r"(?:how\s+(?:do|does|did|can|could|should|would|to)\b(?!\s+(?:my|our)\b)|why\b|what\s+should\b"
    r"|what(?:'s|\s+is)\s+(?:an?|the\s+(?:plural|meaning|difference|best\s+way))\b|what\s+does\s+.{0,50}\bmean\b"
    r"|(?:can|could|should|may)\s+i\b|wie\s+(?!wird\b|ist\s+das\s+wetter)|cómo\b|comment\b|come\b|como\b|hoe\b)",
    re.I,
)
_YOU = r"(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?)?"
_WORDING = re.compile(_START + _YOU + r"(?:translate|explain|define|describe)\b", re.I)
_WRITING = re.compile(
    _START
    + _YOU
    + r"(?:write|draft|make|create|compose|invent|suggest|plan|fix|proofread|tips|ideas"
    r"|give\s+me\s+(?:\w+\s+)?(?:ideas|tips|names?|titles?)"
    r"|help\s+me\s+(?!find\b|search\b|look\b))\b",
    re.I,
)


# Where a command starts; "My boss read my report" isn't one.
_COMMAND = r"(?:^|\b(?:please|you|and|then|also|now|to|let's|just|or|qube),?\s+)"


def _compiled(*patterns: str) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(p, re.I) for p in patterns)


# These point at the user's own documents, whatever the sentence asks to do with them.
_OWN_DOCUMENT = _compiled(
    rf"\b(?:from|in|of|on|based\s+on|according\s+to|using)\s+{_OWN}\b",
    rf"\b(?:i|we)(?:'ve|\s+have)?\s+(?:just\s+)?(?:uploaded|imported)\s+"
    rf"(?:(?:an?|the|my|some)\s+)?{_WORDS}{{0,3}}?{_DOC}\b",
    rf"\b{_DOC}\s+(?:i|we)(?:'ve|\s+have)?\s+(?:just\s+)?(?:uploaded|imported)\b",
    rf"\b(?:the|this|that|my|our)\s+uploaded\s+{_WORDS}{{0,2}}?{_DOC}\b",
)
_DOCUMENT = _OWN_DOCUMENT + _compiled(
    rf"{_ASKING}.*\b{_THE}\s(?:.{{0,40}}?\s)?{_SAYS}\b",
    rf"\b(?:which|what)\s+{_WORDS}{{0,3}}?{_DOC}\s+{_WORDS}{{0,3}}?{_SAYS}\b",
    rf"\b{_FILE_NAME}",
    rf"{_COMMAND}{_READ}\b.{{0,40}}?\b{_THE}\b",
    rf"\b(?:with|use|using)\s+{_OWN}\b",
    r"\b(?:which|how\s+many)\s+(?:of\s+(?:my|our)\s+)?(?:documents|pdfs?)\s+(?:talk|mention|say|are|cover|contain)",
    rf"\b(?:based\s+on|according\s+to)\s+{_THE}\b",
    rf"\b(?:part|points?|gist|summary|contents?|section|clause)\b.{{0,30}}?\b(?:of|from|in|on)\s+{_THE}\b",
    rf"\b(?:in|from)\s+the\s+{_WORDS}{{0,3}}?(?:documents?|pdfs?|contracts?|leases?|handbooks?)\s*[?.!]*$",
    rf"\bwhat(?:'s|\s+is|\s+was|\s+are|\s+were)\s+in\s+{_THE}\b",
    rf"^(?:is|does|are|do)\s+{_THE}\b",
    rf"^tell\s+me\s+about\s+{_THE}\b",
    r"^in\s+the\s+(?:handbook|manual|contract|lease|document|pdf)\b",
    r"\bmy\s+knowledge\s*base\b",
    r"\b(?:in|aus|laut)\s+(?:der|dem|den|meine[nmr]?|unsere[nmr]?)\s+(?:[\w-]+\s+)?"
    r"(?:pdfs?|dokument\w*|datei\w*|notizen|unterlagen)\b",
    r"\b(?:el|mis?|del|los|le|mon|mes|du|il|mio|miei|meus?|o|het|mijn)\s+"
    r"(?:pdfs?|documentos?|archivos?|notas|documents?|fichiers?|document[oi]|documenten|bestanden)\b",
)
# Kinds of document, and things that only sound like one.
_NOT_A_DOCUMENT = re.compile(
    r"\b(?:legal|official|an?)\s+documents?\b|\bdocumentar(?:y|ies)\b|\bfile\s+formats?\b"
    r"|\bletters?\s+[a-z]\b|\bpaper\s+size\b",
    re.I,
)

_NET = r"(?:(?:on|in|from|through|across)\s+)?(?:the\s+)?(?:web|internet)"
# "look it up online", but not "an online shop"
_ONLINE = (
    r"online(?=\s*(?:$|[?.!,;:)]|for\b|if\b|whether\b|how\b|who\b|what\b|when\b|where\b|and\b|about\b|to\b|please\b))"
)
_WEB = _compiled(
    rf"{_COMMAND}(?:search|look(?!\s+at\b)|check|find|browse|get|see|use)\b[^:.?!]{{0,60}}?\b(?:{_NET}|{_ONLINE})",
    r"\b(?:do|run|try)\s+(?:an?\s+)?(?:quick\s+)?(?:web|online|internet)\s+search\b",
    r"^(?:web|online)\s+search\b",
    rf"{_COMMAND}google\s+(?!maps\b|calendar\b|docs\b|drive\b|sheets\b|translate\b|chrome\b|account\b|play\b|pay\b)\w",
    r"\b(?:anything|something|people|reviews|results|information|info|posts?)\b[^:.?!]{0,40}"
    r"\b(?:on|from)\s+the\s+(?:web|internet)\b",
    r"\bpeople\s+(?:are\s+)?(?:say|saying|think|thinking)\s+online\b",
    r"^online\s+for\b|\bgo\s+online\s+and\b|\bis\s+there\s+anything\s+online\b",
    r"\b(?:suche?|such|schau|finde)\b[^:.?!]{0,40}\b(?:im\s+(?:internet|netz|web)|online)\b",
    r"\bbusca\b[^:.?!]{0,40}\ben\s+(?:internet|línea|la\s+web)\b",
    r"\bcherche\b[^:.?!]{0,40}\b(?:sur\s+(?:internet|le\s+web)|en\s+ligne)\b",
)

# Settled long ago, or made up: nothing live to look up.
_NOT_LIVE = re.compile(
    r"\b(?:battles?|wars?|siege|duel|tale|story|fable|novel|book|film|movie|myth|ice\s+age|middle\s+ages|described"
    r"|weather\s+(?:symbols?|icons?)|in\s+1\d{3})\b",
    re.I,
)
_LIVE_NOW = re.compile(r"\b(?:latest|current|recent|today'?s)\s+(?:\w+\s+)?(?:news|weather|forecast|score)\b", re.I)


def _about_the_words(sentence: str) -> bool:
    return bool(_HOW_TO.match(sentence) or _WRITING.match(sentence) or _WORDING.match(sentence))


_QUOTED = re.compile(r"[\"“„«][^\"”“»]*[\"”“»]")
# A name rather than a quotation: the "House rules" pdf, "Garden plan.pdf".
_QUOTED_NAME = re.compile(
    rf"(?:(?<=\bthe\s)|(?<=\bmy\s)|(?=.[^\"”“»]{{0,80}}{_FILE_NAME}.))"
    r"[\"“„«]([^\"”“»]{1,80})[\"”“»]",
    re.I,
)
# A command after a comma or "and" stands on its own: "Explain kites, and search the web for a kit."
_SENTENCES = re.compile(
    r"(?<=[.!?])\s+|\n+|(?:,|\band|\bthen)\s+(?=(?:(?:and|then|please)\s+)*(?:search|look|check|google|browse)\b)", re.I
)


def _sentences(text: str) -> list[str]:
    parts = _SENTENCES.split(_QUOTED.sub('""', _QUOTED_NAME.sub(r"\1", text or "")))
    return [re.sub(r"^(?:(?:and|then)\s+)+", "", part.strip(), flags=re.I) for part in parts if part and part.strip()]


def asks_for_documents(text: str) -> bool:
    """True for "What does the lease say about pets?", not for "How do I sign a PDF?"."""
    for sentence in _sentences(text):
        # "Search the web for the manual of my drill" is about the web.
        only_own = _HOW_TO.match(sentence) or _WRITING.match(sentence) or any(p.search(sentence) for p in _WEB)
        sentence = _NOT_A_DOCUMENT.sub(" ", sentence)
        if any(p.search(sentence) for p in (_OWN_DOCUMENT if only_own else _DOCUMENT)):
            return True
    return False


def asks_for_the_web(text: str) -> bool:
    """True for "Look it up online.", not for "Is this online shop real?"."""
    return any(
        p.search(sentence)
        for sentence in _sentences(text)
        if not _about_the_words(sentence)
        for p in _WEB
    )


def live_question_text(text: str) -> str:
    """The sentences that can ask for live information (news, weather, results)."""
    return " ".join(
        s
        for s in _sentences(text)
        if not _NOT_LIVE.search(s) and not _HOW_TO.match(s) and (not _about_the_words(s) or _LIVE_NOW.search(s))
    )


# ---------------------------------------------------------------- a text in the chat (U27b)

# A pasted text, or something Qube wrote, is at least this long.
_A_TEXT_CHARS = 300
_PHRASE = re.compile(
    rf"\b(?:the|this|that|which|my|our)\s+(?P<which>{_WORDS}{{0,3}}?)(?P<noun>{_DOC})\b"
    r"(?:\s+(?:about|on|called|named|titled|from|of)\b(?P<more>(?:\s+[\w'’-]+){1,4}))?",
    re.I,
)
_IN_THE_LIBRARY = _compiled(
    rf"\b{_FILE_NAME}",
    rf"\b(?:my|our)\s+{_WORDS}{{0,2}}?(?:documents|docs|files|notes|library|knowledge\s*base|pdfs)\b",
    r"\b(?:uploaded|imported|library|knowledge\s*base)\b",
)
_SMALL = frozenset({"the", "this", "that", "our", "your", "and", "for", "from", "with", "into", "whole", "last"})
_ANY_TEXT = ("doc", "document", "file")


def _mentions(text: str, word: str) -> bool:
    stem = word.lower().rstrip("s")
    return re.search(rf"\b{re.escape(stem[:5] if len(stem) > 5 else stem)}", text) is not None


def is_about_a_text_in_the_chat(
    message: str, earlier: list[tuple[str, str]], *, follows_library_answer: bool = False
) -> bool:
    """
    True when the document a message asks about is most likely in the chat itself.

    "What does the contract say about notice?" after pasting one, or "Translate the letter" after Qube wrote it.
    ``earlier`` holds the chat's (role, content) pairs before this message. Only for a message that
    :func:`asks_for_documents`.
    """
    asking = [s for s in _sentences(message) if len(s) <= _A_TEXT_CHARS and asks_for_documents(s)]
    question = " ".join(asking)
    if not question or any(p.search(question) for p in _IN_THE_LIBRARY):
        return False
    rest = message
    for sentence in asking:
        rest = rest.replace(sentence, " ")
    pasted_here = len(rest.strip()) >= _A_TEXT_CHARS
    texts = [(role, content) for role, content in earlier if len(content or "") >= _A_TEXT_CHARS]
    if not pasted_here and (not texts or follows_library_answer):
        return False
    chat = " ".join([rest, *(content or "" for _role, content in earlier)]).lower()
    phrase = _PHRASE.search(question)
    if phrase is None:
        return False
    noun = phrase["noun"].lower()
    which, more = (
        [word for word in (part or "").split() if len(word) > 2 and word.lower() not in _SMALL]
        for part in (phrase["which"], phrase["more"])
    )
    which += more[:1]  # "about the pump again": the pump says which one
    if any(not _mentions(chat, word) for word in which):
        return False  # "the van contract" or "the letter from the council", in a chat that mentions neither
    if not which and (pasted_here or noun.rstrip("s") in _ANY_TEXT):
        return True
    return _mentions(chat, noun)
