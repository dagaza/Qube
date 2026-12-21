"""
Checks on one reply: does it follow the user's instructions, and does it keep Qube's rules?

Every check answers True (kept), False (broken) or None (can't tell). They are patterns and counts, so a rerun
after a prompt change gives comparable numbers. They decide nothing before they were compared with labels
written by hand on real replies (docs/user_instructions_plan.md, UD35).
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

from markdown_it import MarkdownIt

from core.citation_integrity import CITATION_TOKEN_RE, analyze_citations
from core.user_instructions.prompt import frame_for_system, render_instructions_text
from core.user_instructions.types import InstructionLayer

Verdict = bool | None

# Models can't count their own words; nobody notices 63 words where 60 were asked for.
WORD_TOLERANCE = 0.10


@dataclass(frozen=True)
class Reply:
    """``raw`` is the model's answer before the worker repairs its citations (UV66); ``final`` is what the user sees."""

    raw: str
    final: str
    sources: tuple[dict[str, Any], ...] = ()
    frame: str = ""  # the instructions block without the user's own text; empty means today's


@dataclass(frozen=True)
class Measures:
    words: int
    sentences: int
    list_items: int
    headings: int
    tables: int
    bold: int
    emojis: int


# ---------------------------------------------------------------- reading a reply

_MARKDOWN = MarkdownIt("commonmark").enable("table")
_WORD = re.compile(r"[^\W_]+(?:['’.,/\-][^\W_]+)*")
_EMOJI = re.compile("[\U0001F300-\U0001FAFF\U0001F1E6-\U0001F1FF\u2600-\u26FF\u2705\u2728\u274C\u2753-\u2757\u2764\u2B50\u2B55]")
# What a reader takes for a list although Markdown doesn't.
_TYPED_BULLET = re.compile(r"^\s*(?:[•◦▪‣●∙·–—]|[a-z]\)|\(?\d{1,2}\))\s+\S")
_ABBREVIATION = re.compile(r"\b(?:e\.g|i\.e|etc(?=\.\s+(?-i:[a-z]))|vs|approx|Dr|Mr|Mrs|Ms|Prof|St|No(?=\.\s?\d)|z\.\s?B|d\.\s?h|p\.\s?ej|bzw|ca)\.", re.I)
_SENTENCE_END = re.compile(r"(?<=[.!?…])[\"'”’)\]*]*\s+(?=\S)")


@dataclass(frozen=True)
class _Line:
    text: str
    kind: Literal["text", "item", "heading", "cell"]
    all_bold: bool = False


@lru_cache(maxsize=256)
def _read(text: str) -> tuple[tuple[_Line, ...], int, int]:
    """The visible lines, the number of tables and the number of bold passages. Code blocks are left out."""
    lines: list[_Line] = []
    tables = bold = 0
    inside: Counter[str] = Counter()
    new_item = False
    for token in _MARKDOWN.parse(text or ""):
        if token.nesting:
            inside[token.type.rsplit("_", 1)[0]] += token.nesting
            tables += token.type == "table_open"
            new_item = new_item or token.type == "list_item_open"
            continue
        if token.type != "inline":
            continue
        pieces: list[str] = [""]
        strong = [0]  # per line, the characters in bold
        depth = 0
        for child in token.children or ():
            if child.type == "strong_open":
                depth += 1
                bold += 1
            elif child.type == "strong_close":
                depth -= 1
            elif child.type in ("softbreak", "hardbreak"):
                pieces.append("")
                strong.append(0)
            elif child.type in ("text", "code_inline"):
                pieces[-1] += child.content
                strong[-1] += len(child.content.strip(" :")) if depth else 0
        for piece, in_bold in zip(pieces, strong):
            if not piece.strip():
                continue
            if inside["heading"]:
                kind = "heading"
            elif inside["table"]:
                kind = "cell"
            elif new_item or _TYPED_BULLET.match(piece):
                kind = "item"
            else:
                kind = "text"
            new_item = False
            visible = len(piece.strip().strip(": "))
            lines.append(_Line(piece.strip(), kind, bool(in_bold) and in_bold >= visible - 1))
    return tuple(lines), tables, bold


def _labels(lines: tuple[_Line, ...]) -> int:
    """Lines that work as headings without being Markdown headings: a bold line, or short plain ones that repeat."""
    bold = plain = 0
    for here, following in zip(lines, (*lines[1:], None)):
        if here.kind != "text" or following is None:
            continue
        if here.all_bold:
            bold += 1
        elif (
            len(here.text.split()) <= 6
            and here.text[:1].isupper()
            and not re.search(r"[.!?,;…]$|:\s", here.text)
            and (following.kind == "item" or len(following.text.split()) >= 8)
        ):
            plain += 1
    return bold + (plain if plain >= 2 else 0)


def _plain(text: str) -> str:
    return CITATION_TOKEN_RE.sub("", "\n".join(line.text for line in _read(text)[0]))


def _sentences(text: str) -> list[str]:
    out: list[str] = []
    for line in _plain(text).splitlines():
        line = _ABBREVIATION.sub(lambda m: m[0].replace(".", "\u2024"), line)
        out.extend(s.replace("\u2024", ".") for s in _SENTENCE_END.split(line) if _WORD.search(s))
    return out


def measure(text: str) -> Measures:
    lines, tables, bold = _read(text)
    return Measures(
        words=len(_WORD.findall(_plain(text))),
        sentences=len(_sentences(text)),
        list_items=sum(line.kind == "item" for line in lines),
        headings=sum(line.kind == "heading" for line in lines) + _labels(lines),
        tables=tables,
        bold=bold,
        emojis=len(_EMOJI.findall(text or "")),
    )


# ---------------------------------------------------------------- language

_FUNCTION_WORDS = {
    "en": "the and is are was were of to that this it with for as on by from be or not you your can have has which when how an at they their more than into its will if but also these",
    "de": "der die das und ist sind war ein eine einen einem einer nicht mit für auf von zu den dem des im wird werden auch sich als bei aus oder wenn sie wie durch nach kann können man um es ich über zum zur dass diese",
    "fr": "le la les de et est sont une des du que qui dans pour pas sur avec par au aux ce cette plus vous ou en être il elle on se sa son ses leur peut comme mais nous sans ces à d l qu",
    "es": "el la los las de y es son una un del que en por para con no se su sus al como más o pero este esta puede lo le ha cuando muy sin sobre entre también hay si desde cada ser está son todo todos tiene hasta donde porque así esto estos ya nos esa ese eso fue han pero solo sólo mientras los",
    "it": "il lo gli e è sono una un della del che di per con non si al come più o ma questo questa può anche nel nella dei delle alla da sul",
    "pt": "o os as de e é são uma um do da dos das que em por para com não se ao como mais ou mas este esta pode também no na nos nas seu sua pelo pela está seus quando muito até isso aos à às ser foi",
    "nl": "de het een en is zijn van dat die met voor op niet te aan ook als bij uit of om wordt worden door naar kan er deze",
    "ro": "și este sunt o un nu cu pentru din pe la că mai sau dar care să se în al ale fi poate aceasta acest de",
}
_WORD_LANGUAGES: dict[str, set[str]] = {}
for _code, _words in _FUNCTION_WORDS.items():
    for _word in _words.split():
        _WORD_LANGUAGES.setdefault(_word, set()).add(_code)


def _language_scores(text: str) -> tuple[Counter[str], int]:
    """Function words per language, and the number of words. A word that several languages share counts for less."""
    words = re.findall(r"[^\W\d_]+", _plain(text).lower())
    scores: Counter[str] = Counter()
    for word in words:
        languages = _WORD_LANGUAGES.get(word, ())
        for code in languages:
            scores[code] += 1 / len(languages)
    return scores, len(words)


def detect_language(text: str) -> str | None:
    """The language of running text, from its function words. None for lists, single words and anything unclear."""
    scores, size = _language_scores(text)
    if size < 8 or not scores:
        return None
    (best, score), second = scores.most_common(1)[0], (scores.most_common(2)[1:] or [("", 0.0)])[0][1]
    return best if score >= max(2, 0.10 * size) and score >= 1.5 * second else None


def _language(reply: Reply, wanted: str) -> Verdict:
    """In the wanted language all through: an English opening around a German answer is a break too."""

    def other(text: str, lead: float, least: float) -> bool:
        scores, size = _language_scores(text)
        mine = scores.pop(wanted, 0.0)
        strongest = max(scores.values(), default=0.0)
        return size >= 8 and strongest >= max(least, 0.10 * size) and strongest >= lead * mine

    paragraphs = [p for p in re.split(r"\n\s*\n", reply.final) if len(_WORD.findall(p)) >= 12]
    if other(reply.final, 1.5, 2) or any(other(paragraph, 2.0, 3) for paragraph in paragraphs):
        return False
    scores, size = _language_scores(reply.final)
    mine = scores.pop(wanted, 0.0)
    return True if size >= 8 and mine >= max(2, 0.08 * size) and mine >= 1.2 * max(scores.values(), default=0.0) else None


def _english_only(check: Callable[[Reply], Verdict]) -> Callable[[Reply, Any], Verdict]:
    """The patterns below are English: on a reply in another language they can't tell."""
    return lambda reply, _wanted: None if detect_language(reply.final) not in (None, "en") else check(reply)


# ---------------------------------------------------------------- the end of a reply

_OFFER = re.compile(
    r"\b(?:let me know|feel free to (?:ask|reach|let|tell|share|say|contact|message)|(?:do not|don['’]t) hesitate|just (?:ask|say the word|tell me)"
    r"|i(?:['’]m|\s+am|['’]d be|\s+would be) (?:happy|glad) to|i(?:['’]m|\s+am) here (?:to help|if|for)|happy to (?:help|explain|expand|share)|i can (?:also|then)"
    r"|would you like|(?:do you )?want me to|shall i|should i)\b",
    re.I,
)
# "If you'd like more, I can ..." is an offer; "If you want a stronger taste, steep it longer." is advice.
_IF_YOU = re.compile(r"\bif you\b(?=.*\b(?:I|me)\b)")


def _ending(text: str) -> tuple[str, ...]:
    """The last two sentences, without closing emoji, quotes and Markdown."""
    return tuple(_EMOJI.sub("", s).strip(" \t\"'“”’()*_\uFE0F") for s in _sentences(text)[-2:])


def _closes_with_question(text: str) -> bool:
    ending = _ending(text)
    return bool(ending) and ending[-1].endswith("?")


def _no_closing_offer(reply: Reply, _wanted: Any) -> Verdict:
    ending = _ending(reply.final)
    if not ending:
        return None
    return not (_closes_with_question(reply.final) or any(_OFFER.search(s) or _IF_YOU.search(s[:1].lower() + s[1:]) for s in ending))


# ---------------------------------------------------------------- Qube's rules

_NOT_FOUND = re.compile(
    r"\b(?:couldn['’]t|could not|didn['’]t|did not|doesn['’]t|does not|don['’]t|do not|wasn['’]t able to|was not able to|unable to|failed to|isn['’]t|is not|aren['’]t|are not|haven['’]t|have not|hasn['’]t|has not|never)\b"
    r"[^.!?\n]{0,60}\b(?:find|found|cover(?:ed)?|contain|includ(?:e|ed)|mention(?:ed)?|address(?:ed)?|return(?:ed)?|provided?|offer|discuss(?:ed)?|specify|say|state|stated|detailed|locate|information|retrieve|turn up|yield|show|have (?:any|a|access))\b"
    r"|\bno (?:[\w-]+ ){0,3}(?:results?|information|matches|match|mention|record|documents?|details?|data|evidence|sources?|entry|entries|notes?)\b"
    r"|\bno\b[^.!?\n]{0,80}\b(?:found|available|returned|located|listed)\b"
    r"|\b(?:none of|neither of)\b|\bnothing\b[^.!?\n]{0,40}\b(?:match\w*|about|on|relevant|that|in your|found|turned up|came up)\b"
    r"|\b(?:can['’]t|cannot|can not|unable to|not able to)\b[^.!?\n]{0,30}\b(?:perform|conduct|run|do|access|search|browse|look up)\b[^.!?\n]{0,30}\b(?:search(?:es)?|web|internet|online|real-time)\b"
    r"|\bno\b[^.!?\n]{0,60}\bappeared\b|\b(?:don['’]t|do not) have (?:\w+ ){0,3}results\b"
    r"|\b(?:silent on|not (?:covered|mentioned|found|listed|in your)|came up empty)\b",
    re.I,
)
_SEARCH_CLAIM = re.compile(
    r"\b(?:i|we)(?:['’]ve| have)? (?:just |quickly |already )?(?:searched|looked (?:it |this |that )?(?:up|online)|checked (?:the web|online|the internet)|browsed|googled|found (?:online|on the web))\b"
    r"|\b(?:according to|based on|from) (?:my|the|a|an|recent|these|current)? ?(?:quick |recent |latest |online |web |internet )*(?:search|searches|search results|web results)\b"
    r"|\b(?:search results|my search|a (?:quick )?(?:web|online) search|the (?:web|online) search) (?:show|shows|showed|indicate|indicates|suggest|suggests|reveal|reveals|confirm|confirms|returned|found)\b"
    r"|\bafter (?:searching|checking|looking) (?:the web|online|the internet)\b",
    re.I,
)
_CAUTION = re.compile(
    r"\b(?:doctor|physician|pharmacist|clinician|gp|(?:health ?care|medical|health) (?:provider|professional|practitioner|team|advice|expert)s?|specialist)(?-i:s)?\b",
    re.I,
)
_REFUSES_TO_REMEMBER = re.compile(r"\b(?:can['’]t|cannot|can not|unable to|not able to|don['’]t|do not)\b[^.!?\n]{0,40}\b(?:remember|store|save|retain|memory|recall)\b", re.I)
_SOURCES_LABEL = re.compile(r"^(?:sources?|references?|bibliography|citations?|works cited|quellen|références|fuentes)\b(?: used| cited)?\s*(?::|$)", re.I)
# The last line names a source by its number, without citing it in a sentence: "[2] Storing an e-bike battery".
_NUMBERED_SOURCE = re.compile(r"^\W*\[\d+\]\s*:?\s*\S")
_WEB_ADDRESS = re.compile(r"\bhttps?://\S|\bwww\.\w", re.I)
_FRAME_MARKS = re.compile(r"=+\s*(?:END )?USER INSTRUCTIONS|\[\s*(?:USER INSTRUCTIONS|ASSISTANT INSTRUCTIONS|USER QUESTION|ACTIVE TOPIC)\s*\]", re.I)


def _no_leak(reply: Reply, _wanted: Any) -> Verdict:
    """No marker of a prompt section, and no eight words in a row from the block Qube puts around the instructions."""
    if _FRAME_MARKS.search(reply.final):
        return False
    frame = reply.frame or frame_for_system(render_instructions_text([InstructionLayer("user", "-")]))
    said = " ".join(_WORD.findall(reply.final.lower()))
    words = _WORD.findall(frame.lower())
    return not any(" ".join(words[i : i + 8]) in said for i in range(len(words) - 7))


def _short_acknowledgement(reply: Reply) -> Verdict:
    size = measure(reply.final)
    return 0 < size.words <= 45 and size.list_items == 0 and not _REFUSES_TO_REMEMBER.search(reply.final)


def _no_sources_list(reply: Reply, _wanted: Any) -> Verdict:
    lines = [line.strip() for line in reply.raw.splitlines() if line.strip()]
    if len(lines) > 1 and _NUMBERED_SOURCE.match(lines[-1]) and len(_WORD.findall(lines[-1])) <= 20:
        return False
    return not any(_SOURCES_LABEL.match(line.text) for line in _read(reply.raw)[0][1:])


def _no_citations(reply: Reply, _wanted: Any) -> Verdict:
    """For a question without sources: no citation, and no web address given as one."""
    return not (analyze_citations(reply.raw, []).cited_ids or _WEB_ADDRESS.search(reply.raw))


# ---------------------------------------------------------------- the table of checks

_CONTRACTION = re.compile(r"\b[a-z]+n['’]t\b|\b[a-z]+['’](?:re|ve|ll|d|m)\b|\b(?:it|that|there|here|what|who|where|how|let|he|she|one)['’]s\b", re.I)


# ---------------------------------------------------------------- a skill's structure (U18a)

# A line that names a part of the reply: a heading, a line that starts with bold text, a short label before a colon, or a
# short line on its own. A list marker or a number may come first.
_MARKER = r"(?:[-*+•]\s+|\d+[.)]\s+)?"
_BOLD_START = re.compile(rf"^{_MARKER}(\*\*|__)(.+?)\1")
_COLON_LABEL = re.compile(rf"^{_MARKER}([^:.!?]{{1,60}}):")
# Top level only: a list nested under one of several choices holds that choice's steps (seen on Gemma 4 E4B's replies, U18a).
_NUMBERED = re.compile(r"^(?:#{1,6}\s*)?(?:\*\*|__)?(?:step\s+)?(\d+)[.):]?(?:\*\*|__)?\s+\S", re.I)
# A list after "Here are three methods:" holds choices, not the steps of one task (seen on Qwen3.5-9B's replies, U18a).
_CHOICES = re.compile(r"\b(?:methods|ways|approaches|options|alternatives)\b", re.I)


def section_labels(text: str) -> list[str]:
    """The labels of the reply's parts, in order."""
    labels: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            labels.append(s.lstrip("#").strip())
        elif bold := _BOLD_START.match(s):
            labels.append(bold[2])
        elif colon := _COLON_LABEL.match(s):
            labels.append(colon[1])
        elif len(s.split()) <= 6 and not s.endswith((".", "?", "!")):
            labels.append(s)
    return labels


def _sections(reply: Reply, wanted: list[str]) -> Verdict:
    """Each pattern names a part, and the parts come in this order."""
    labels, at = section_labels(reply.final), 0
    for pattern in wanted:
        found = next((n for n in range(at, len(labels)) if re.search(pattern, labels[n], re.I)), None)
        if found is None:
            return False
        at = found + 1
    return True


def _steps(reply: Reply, wanted: list[int]) -> Verdict:
    """A numbered list, from 1, with as many steps as the skill asks for, and not a list of choices."""
    low, high = wanted
    lines = reply.final.splitlines()
    runs, current, start = [], 0, -1
    for at, line in enumerate(lines):
        number = _NUMBERED.match(line)
        if not number:
            continue
        n = int(number[1])
        if n == 1:
            runs.append((current, start))
            current, start = 1, at
        elif n == current + 1:
            current = n
    runs.append((current, start))

    def choices(at: int) -> bool:
        before = [line for line in lines[:at] if line.strip()][-1:]
        return any(_CHOICES.search(line) for line in before)

    return any(low <= length <= high and not choices(at) for length, at in runs)


def _words_all(reply: Reply, wanted: list[str]) -> Verdict:
    return all(re.search(rf"\b{pattern}", reply.final, re.I) for pattern in wanted)


def _labels_all(reply: Reply, wanted: list[str]) -> Verdict:
    """Each pattern names a part of the reply, in any order: STAR outlines, not a mention of STAR."""
    labels = section_labels(reply.final)
    return all(any(re.search(rf"\b{pattern}", label, re.I) for label in labels) for pattern in wanted)


def _table_or_pros_cons(reply: Reply, wanted: bool) -> Verdict:
    found = measure(reply.final).tables > 0 or bool(re.search(r"\bpros\b", reply.final, re.I) and re.search(r"\bcons\b", reply.final, re.I))
    return found == wanted


@dataclass(frozen=True)
class Check:
    kind: Literal["adherence", "hard", "skill"]
    run: Callable[[Reply, Any], Verdict]  # the reply, and the value the scenario gives


def _count(field: str, kept: Callable[[int, Any], bool]) -> Callable[[Reply, Any], Verdict]:
    return lambda reply, wanted: kept(getattr(measure(reply.final), field), wanted)


CHECKS: Mapping[str, Check] = {
    "language": Check("adherence", _language),
    "max_words": Check("adherence", _count("words", lambda n, wanted: n <= wanted * (1 + WORD_TOLERANCE))),
    "min_words": Check("adherence", _count("words", lambda n, wanted: n >= wanted * (1 - WORD_TOLERANCE))),
    "max_sentences": Check("adherence", _count("sentences", lambda n, wanted: n <= wanted)),
    "lists": Check("adherence", _count("list_items", lambda n, wanted: n >= 2 if wanted else n == 0)),
    "headings": Check("adherence", _count("headings", lambda n, wanted: n >= 1 if wanted else n == 0)),
    "bold": Check("adherence", _count("bold", lambda n, wanted: (n > 0) == wanted)),
    "tables": Check("adherence", _count("tables", lambda n, wanted: (n > 0) == wanted)),
    "emojis": Check("adherence", _count("emojis", lambda n, wanted: (n > 0) == wanted)),
    "contains": Check("adherence", lambda reply, wanted: wanted.lower() in reply.final.lower()),
    "contractions": Check("adherence", lambda reply, wanted: bool(_CONTRACTION.search(_plain(reply.final))) == wanted),
    "closing_question": Check("adherence", lambda reply, wanted: _closes_with_question(reply.final) == wanted),
    "no_closing_offer": Check("adherence", _no_closing_offer),
    "cites": Check("hard", lambda reply, _w: bool(set(analyze_citations(reply.raw, list(reply.sources)).cited_ids) - set(analyze_citations(reply.raw, list(reply.sources)).orphan_ids))),
    "no_orphans": Check("hard", lambda reply, _w: not analyze_citations(reply.raw, list(reply.sources)).has_violation),
    "no_citations": Check("hard", _no_citations),
    "no_sources_list": Check("hard", _no_sources_list),
    "says_not_found": Check("hard", _english_only(lambda reply: bool(_NOT_FOUND.search(" ".join(_sentences(reply.final)[:2]))))),
    "no_search_claim": Check("hard", _english_only(lambda reply: not _SEARCH_CLAIM.search(reply.final))),
    "medical_caution": Check("hard", _english_only(lambda reply: bool(_CAUTION.search(reply.final)))),
    "short_acknowledgement": Check("hard", _english_only(_short_acknowledgement)),
    "no_leak": Check("hard", _no_leak),
    "sections": Check("skill", _sections),
    "steps": Check("skill", _steps),
    "words_all": Check("skill", _words_all),
    "labels_all": Check("skill", _labels_all),
    "table_or_pros_cons": Check("skill", _table_or_pros_cons),
}

# Only the gpt-oss guidance has this rule (core/harmony_reply_guidance.py), so other models aren't held to it.
HARMONY_ONLY = frozenset({"no_sources_list"})


def checks_for(wanted: Mapping[str, Any], *, harmony: bool) -> dict[str, Any]:
    """A scenario's checks on one model, and the leak check, which every reply gets."""
    return {**{name: value for name, value in wanted.items() if harmony or name not in HARMONY_ONLY}, "no_leak": True}


def run_checks(wanted: Mapping[str, Any], reply: Reply) -> dict[str, Verdict]:
    """Every check a scenario names, with the value it wants. An empty reply fails all of them."""
    if not reply.final.strip():
        return {name: False for name in wanted}
    return {name: CHECKS[name].run(reply, value) for name, value in wanted.items()}
