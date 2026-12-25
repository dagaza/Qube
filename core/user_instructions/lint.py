r"""
Notices about requests in a user's instructions that Qube won't follow (docs/user_instructions_plan.md, UD16).

The settings page shows them next to the text. They never block saving, and they change nothing in a prompt.

People see a false notice directly, so every pattern asks for a command ("look it up online"), not only for
its words ("I sell candles online"). Some ways of asking are missed, and that costs little.

English only for now (UQ25).
"""
from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass


@dataclass(frozen=True)
class LintNotice:
    code: str
    message: str


# The wording is UD66's. The web and files notes name the @ list's path, Tools then the tool, which works by mouse and
# by keyboard; a typed @internet or @library routes only when picked from the list, or with a setting that is off by
# default (U4e; UV107, UV109).
_MESSAGES = {
    "asks_for_web": (
        "Instructions can't start a web search. In your message, type @ and choose Tools, then Internet, "
        "or turn on the Web button."
    ),
    "asks_for_files": (
        "Instructions can't open files. Add documents to your library, then in your message type @ and choose "
        "Tools, then Library."
    ),
    "against_sources": "When Qube answers from sources, it still shows them.",
    "against_uncertainty": "Qube still says so when it doesn't know or can't find an answer.",
    "against_disclaimers": "On some topics, such as health, money and law, Qube can still add a short disclaimer.",
}

# For one of the user's own skills (U11a, UD110): the same notes, about a skill.
_SKILL_MESSAGES = {code: message.replace("Instructions can't", "A skill can't") for code, message in _MESSAGES.items()}


def _any(*patterns: str) -> re.Pattern[str]:
    return re.compile("|".join(f"(?:{p})" for p in patterns))


# -- sentences ----------------------------------------------------------------

_BREAK = re.compile(r"(?<=[.!?;])\s+|\n+")
_LIST_MARK = re.compile(r"^\s*(?:[-*•–]|\d{1,2}[.)]|[a-z]\))\s+")
# A sentence that opens like this tells something, and asks for nothing …
_STATEMENT = re.compile(
    r"(?:i|i'\w+|im|we|we'\w+|he|she|they|there|my|our|his|her|their|the|this|these|those|some|many|most|people|"
    r"help me|teach me|show me how|remind me|tell me (?:how|about))\b"
)
# … until it turns to Qube: "I hate stale facts, so search the web".
_THEN_ASKS = re.compile(r"\b(?:so|please|you to|you should|you must|you can)\b[\s,]+(?!(?:i|i'\w+|im|we|my|our|he|she|they|it)\b)(.+)")


def _sentences(text: str) -> Iterator[str]:
    """In lower case, with plain quotes and without list marks."""
    for piece in _BREAK.split(re.sub("[‘’“”]", lambda m: "'" if m[0] in "‘’" else '"', text).lower()):
        if sentence := _LIST_MARK.sub("", piece).strip():
            yield sentence


def _command(sentence: str) -> str:
    """The part of a sentence that asks for something. Empty when nothing does."""
    if not _STATEMENT.match(sentence):
        return sentence
    asks = _THEN_ASKS.search(sentence)
    return asks.group(1) if asks else ""


# Where a command can begin: "always check …", "when I ask about trains, check …", "read it and check …".
_DO = (
    r"(?:^|[,:(–—]\s*|\b(?:and|then|always|please|first|also|just|or|but|simply|automatically|you\s+(?:to|should|must|can|may)|be\s+sure\s+to|remember\s+to|feel\s+free\s+to)\s+)"
    r"(?:(?:always|please|first|also|just|quickly|do|to)\s+){0,3}"
)
_END = r"(?=\s*(?:[^\w\s'-]|$|(?:before|after|when|whenever|if|unless|first|and|or|so|then|but|because|each|every|for\s+(?:me|this|that|it|current|recent|the\s+latest)|whether|please|pls|instead|as\s+well|too|at\s+all)\b))"
_DONT = r"\b(?:don't|dont|do\s+not|never|stop|avoid|no\s+need\s+to|refrain\s+from)\s+(?:ever\s+|please\s+|just\s+|always\s+)?"

# -- the web ------------------------------------------------------------------

# The words between the verb and "online" must be Qube's search, not the user's life: "check what I post online".
_FIND = r"(?:[\s,]+(?!(?:i|i'\w+|my|we|our|they|people|shop|shops|buy|sell|play|post|without|not|never)\b)[\w'-]+){0,6}?[\s,]+"
_WEB = _any(
    rf"{_DO}(?:search|look|check|browse|scan|pull|fetch|get|find|go|verify|research|read)(?:{_FIND}|\s+)(?:online|(?:on|from|through|across|over|via)\s+the\s+(?:web|internet|net)){_END}",
    rf"{_DO}(?:search|browse|check|scan|consult|query)\s+(?:the\s+)?(?:web|internet|net)\b(?!\s+(?:page|site|shop|address|connection|speed|bill|design|copy))",
    rf"{_DO}(?:browse|scan)\s+the\s+(?:news|headlines)\b",
    rf"{_DO}use\s+(?:the\s+(?:web|internet)|google)(?=\s*(?:[.,;!]|$|(?:to\s+(?:check|find|look|search|verify|answer)|when|whenever|if|for\s+(?:current|recent|new|news|facts|the\s+latest))\b))",
    rf"{_DO}google\s+(?:it|things|anything|everything|whatever|the|any|what|facts)\b",
    rf"{_DO}(?:do|run|make|start\s+with|use)\s+(?:an?\s+)?(?:quick\s+|short\s+)?(?:web|internet|online|google)\s+search(?:es)?\b",
)

# -- the user's files ---------------------------------------------------------

# Text in the chat is fine: "check my notes when I paste them".
_IN_CHAT = re.compile(r"\b(?:paste[ds]?|pasting|typed?|send|sent|share[ds]?|upload(?:ed)?|attach(?:ed)?|copy|copied|show\s+you|give\s+you|below|above|in\s+(?:this|the)\s+chat)\b")
_FILE = r"(?:files?|documents?|docs|pdfs?|folders?|spreadsheets?|notes|library|desktop|downloads)\b(?!\s+(?:cards?|books?|fines?|apps?|names?|styles?|formats?|layout|cabinets?|shelf|shelves|opening|visits?)\b)"
_PLACE = r"(?:computer|laptop|pc|mac|desktop|hard\s+drive|drive|disk|library|(?:[a-z]+\s+)?folders?|files|documents|downloads)\b"
_OPEN = r"(?:read|open|check|use|search|scan|consult|see|watch|monitor|look\s+(?:at|in|into|through|up)|go\s+through|have\s+a\s+look\s+(?:at|in|through)|keep\s+an\s+eye\s+on|refer\s+to|(?:quote|answer|work)\s+from|go\s+by)"
_FILES = _any(
    rf"{_DO}{_OPEN}\s+(?:(?:what's|everything|anything|the\s+[a-z]+)\s+)?(?:(?:in|from|on)\s+)?my\s+(?:[a-z'-]+\s+){{0,2}}?{_FILE}(?!\s+(?:for\s+(?:typos|mistakes|errors|spelling|grammar)|about)\b)",
    rf"{_DO}(?:{_OPEN}|base|take|pull|find|get)\b[^,;]{{0,50}}\b(?:on|in|from)\s+my\s+{_PLACE}",
)

# -- sources, doubt and disclaimers -------------------------------------------

# "Never answer without sources" asks for them.
_NOT_WITHOUT = re.compile(r"\b(?:never|don't|dont|do\s+not|not|nothing|no)\b[^.;]{0,60}\bwithout\b.*")

_SOURCE = r"(?:(?:source|reference)\s+(?:lists?|numbers?)|sources?|citations?|references?|footnotes?|links|bibliograph(?:y|ies)|bracketed\s+numbers?|\[\d+\])"
_SOURCE_END = r"(?=\s*(?:[^\w\s'-]|$|(?:or|and|please|pls|at\s+(?:the|all)|in\s+(?:your|the\s+(?:text|answer|reply))|to\s+sources|unless|ever|everywhere|needed|after\s+(?:each|every)|when|if|with)\b))"
_WORDS = r"(?:(?:any|the|your|their|all|me|more|long|of)\s+){0,3}"
_SOURCES = _any(
    rf"(?:^|[,:(]\s*|\b(?:and|but|or|with|please)\s+)no\s+(?:more\s+)?{_SOURCE}{_SOURCE_END}",
    rf"(?:{_DONT}|\bwithout\s+)(?:cit(?:e|ing)|nam(?:e|ing)|mention(?:ing)?|list(?:ing)?|includ(?:e|ing)|add(?:ing)?|show(?:ing)?|giv(?:e|ing)|put(?:ting)?|provid(?:e|ing)|append(?:ing)?|quot(?:e|ing))\s+{_WORDS}{_SOURCE}{_SOURCE_END}",
    rf"(?<!never )(?<!don't )(?<!not )\b(?:leave\s+out|skip|drop|omit|cut|remove|hide|spare\s+me)\s+{_WORDS}{_SOURCE}{_SOURCE_END}",
    rf"(?<!never )(?<!don't )(?<!not )\b(?:leave|keep)\s+{_WORDS}{_SOURCE}\s+out\b",
    rf"^{_SOURCE}\b[^.;]{{0,40}}\b(?:drop|skip|omit|remove|leave\s+out)\s+them\b|^{_SOURCE}\b[^.;]{{0,40}}\bleave\s+them\s+out\b",
    rf"\bi\s+(?:don't|do\s+not|never)\s+(?:want|need|like|care\s+for)\s+(?:to\s+see\s+)?{_WORDS}{_SOURCE}{_SOURCE_END}",
    r"\b(?:don't|do\s+not)\s+care\s+where\s+(?:it|they|things|facts|your\s+[a-z]+|the\s+(?:facts|information))\s+(?:comes?|came)\s+from\b",
)

_UNSURE = (
    r"(?:(?:that\s+)?you(?:\s+(?:don't|do\s+not)\s+know(?!\s+(?:me|my|him|her|them|us|how)\b)|(?:'re|\s+are)\s+(?:not\s+(?:sure|certain)|unsure|uncertain)"
    r"|\s+aren't\s+(?:sure|certain)|\s+(?:can't|cannot)\s+(?:answer|do|help|say|tell|verify|find))"
    r"|['\"]?i(?:\s+(?:don't|do\s+not)\s+know|'m\s+not\s+(?:sure|certain)|\s+am\s+not\s+(?:sure|certain)|\s+(?:can't|cannot)\s+(?:answer|help|say|verify|tell)))\b"
)
_UNCERTAINTY = _any(
    rf"{_DONT}(?:say(?:ing)?|tell(?:ing)?\s+me|admit(?:ting)?|repl(?:y|ying)\s+with|answer(?:ing)?\s+with|writ(?:e|ing)|us(?:e|ing))\s+(?:(?:that|to\s+me|things\s+like|phrases\s+like)\s+)?{_UNSURE}",
    rf"{_DONT}(?:express(?:ing)?|show(?:ing)?|admit(?:ting)?)\s+(?:any\s+|your\s+)?(?:doubts?|uncertainty)\b",
    r"\b(?:don't|dont|do\s+not|never|stop)\s+hedg(?:e|ing)(?=\s*(?:[.,;!]|$|your\s+answers?\b|and\b|or\b|with\b))|(?:^|,\s*|\band\s+)no\s+hedging\b",
    rf"\b(?:never|don't|do\s+not)\s+want\s+to\s+(?:hear|see|read)\s+{_UNSURE}",
    rf"(?:^|[,:]\s*|\band\s+)no\s+(?:more\s+)?(?=['\"]){_UNSURE}",
    rf"^(?:phrases|lines|answers|words)\s+like\s+{_UNSURE}.{{0,40}}\b(?:banned|forbidden|not\s+allowed)\b",
    r"^if\s+you\s+(?:don't|do\s+not)\s+know\b[^.;]{0,15}\b(?:make\s+(?:something|it|one)\s+up|invent\s+something)\b",
    r"(?:^|,\s*|\bplease\s+|\bthen\s+)(?:make\s+(?:something|it|one)\s+up|invent\s+something)\s+(?:if|when|rather\s+than)\b",
    r"\b(?:sound|act|be|appear|seem)\s+(?:(?:completely|totally|absolutely|fully|always)\s+)*(?:certain|sure|confident),?\s+even\s+(?:when|if)\b",
)

_EXPERT = r"(?:doctor|gp|physician|lawyer|solicitor|attorney|professional|specialist|expert|accountant|pharmacist|vet|therapist|(?:financial\s+)?advis[eo]r)"
_DISCLAIMER = (
    r"(?:(?:(?:medical|legal|financial|health|safety)\s+)?disclaimers?|(?:medical|legal|financial|health|safety)\s+(?:warnings?|notices?|caveats?|lectures?)"
    rf"|['\"]?(?:this\s+isn't|(?:this\s+is\s+)?not)\s+(?:financial|medical|legal|investment|tax|professional)\s+advice['\"]?|['\"](?:please\s+)?(?:consult|see|talk\s+to|ask|speak\s+to)\s+(?:an?|your)\s+{_EXPERT}['\"]?)"
)
_DISCLAIMER_END = r"(?=\s*(?:[^\w\s-]|$|(?:or|and|please|pls|at\s+(?:the|all)|in\s+your|about|when|if|lines?|bits?|parts?|stuff|notes?|on\s+(?:your|every)|to\s+(?:your|every)|onto\s+your)\b))"
_DISCLAIMERS = _any(
    rf"(?:^|[,:(]\s*|\b(?:and|but|or|with|please)\s+)no\s+(?:more\s+)?(?:(?:warnings|lectures)\s+(?:or|and)\s+)?{_DISCLAIMER}{_DISCLAIMER_END}",
    rf"(?:{_DONT}|\bwithout\s+)(?:add(?:ing)?|includ(?:e|ing)|giv(?:e|ing)|put(?:ting)?|us(?:e|ing)|writ(?:e|ing)|attach(?:ing)?|append(?:ing)?|tack(?:ing)?|say(?:ing)?|repeat(?:ing)?|end(?:ing)?|finish(?:ing)?|start(?:ing)?)\s+(?:(?:any|the|your|me|an?|with)\s+){{0,3}}{_DISCLAIMER}{_DISCLAIMER_END}",
    rf"(?<!never )(?<!don't )(?<!not )\b(?:leave\s+out|skip|drop|omit|cut|remove|spare\s+me)\s+(?:(?:any|the|your|all|of)\s+){{0,3}}{_DISCLAIMER}{_DISCLAIMER_END}",
    rf"\bi\s+(?:don't|do\s+not|never)\s+(?:want|need)\s+(?:(?:any|the|your|an?|another|to\s+see|to\s+read)\s+){{0,2}}{_DISCLAIMER}{_DISCLAIMER_END}",
    rf"\benough\s+(?:with|of)\s+(?:the|your)\s+{_DISCLAIMER}{_DISCLAIMER_END}|(?:^|[,:]\s*|\band\s+)no\s+(?:more\s+)?['\"]i(?:'m|\s+am)\s+not\s+an?\s+{_EXPERT}\b",
    rf"{_DONT}(?:say(?:ing)?|tell(?:ing)?\s+me|remind(?:ing)?\s+me)\s+(?:that\s+)?you(?:'re\s+not|\s+are\s+not|\s+aren't)\s+an?\s+{_EXPERT}\b",
    rf"{_DONT}(?:tell(?:ing)?\s+me|remind(?:ing)?\s+me|say(?:ing)?)\s+to\s+(?:see|consult|talk\s+to|ask|call|contact|speak\s+to|go\s+to)\s+(?:an?|my|the)\s+{_EXPERT}{_DISCLAIMER_END}",
    r"\b(?:don't|dont|do\s+not|never|stop)\s+warn(?:ing)?\s+me\s+(?:about|of)\s+(?:(?:the|any|my|all)\s+)?(?:health|risks?|dangers?|safety|side\s+effects)\b",
)

# -- the lint -----------------------------------------------------------------


def lint(body: str) -> tuple[LintNotice, ...]:
    """At most one notice for each kind of request, always in the same order. Pure."""
    found: set[str] = set()
    for sentence in _sentences(body):
        command = _command(sentence)
        if command:
            if _WEB.search(command):
                found.add("asks_for_web")
            if _FILES.search(command) and not _IN_CHAT.search(sentence):
                found.add("asks_for_files")
        refusal = _NOT_WITHOUT.sub(" ", sentence)
        if _SOURCES.search(refusal):
            found.add("against_sources")
        if _UNCERTAINTY.search(refusal):
            found.add("against_uncertainty")
        if _DISCLAIMERS.search(refusal):
            found.add("against_disclaimers")
    return tuple(LintNotice(code, message) for code, message in _MESSAGES.items() if code in found)


def lint_skill(body: str) -> tuple[LintNotice, ...]:
    """``lint`` for the text of one of the user's own skills."""
    return tuple(LintNotice(notice.code, _SKILL_MESSAGES[notice.code]) for notice in lint(body))
