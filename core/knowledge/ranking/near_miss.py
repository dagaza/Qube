"""Near-miss page reads on the general web path (plan S45; D104, D116, D118–D120).

The general-web gate drops every row below ``keep`` (3.0). A long question often
scores its on-topic results just below that bar, and then nothing is read
(V150, V154). On such a *near miss* (nothing kept, best row ≥ ``NEAR_MISS_FLOOR``)
the pipeline reads up to the profile's ``fetch_url_count`` pages from the top of
the dropped rows, in the order survivors are read (``SERP_RANK_PRIOR``), and
judges their sections against the question with ``SECTION_THRESHOLDS``.

The same names guard D116's relative rule (D121, V166): a row it adds below
``keep`` must name them in its title or snippet.

A page read on a near miss counts only if it names every *unusual* name of the
question (D118, V164): the reranker scores a generic page on the question's
facet high even when the product it asks about does not exist ("Can the
Drennick MX-40 robot mower handle slopes …" read a generic robot-mower page and
kept a section at 3.76). A name is a run of capitalised words and model numbers
(``question_names``); it is unusual when one of its words is unknown to
pyspellchecker's English word list. Without the word list (a broken build; the
bundle self-check requires it), a question with any name reads no page (D120).

Measured on S42's 30 long questions (§6 S45, Progress): sufficient 15 → 18 of 26
answerable, nothing irrelevant kept, every abstain case abstains (Zorblax's
pages included). Fast reads no page (D119).
"""

from __future__ import annotations

import math
import re
from typing import Any, Sequence

# D118: F, fitted with D116's X and the section bar on S42's captured pages. 1.0 reaches
# 4 of S42's answerable near misses (2.77, 2.74, 1.82, 1.51); 0.5 adds one partial case;
# 2.0–2.7 rescue one case instead of three.
NEAR_MISS_FLOOR = 1.0

WARNING_NEAR_MISS_IRRELEVANT = "near_miss_pages_irrelevant"
FAILURE_NAMES_MISSING = "names_missing"

# --- the question's names (S44's measured rule, ported unchanged) --------------------

_STOP = frozenset("""
a an the this that these those there here
i me my mine myself we us our ours ourselves you your yours yourself yourselves
he him his she her hers it its itself they them their theirs themselves
someone somebody anyone anybody everyone everybody one ones something anything everything nothing
am is are was were be been being do does did doing done have has had having
can could shall should will would may might must ought
not no nor yes
and or but if then than so as because while whereas although though unless until since
of in on at to for with by from about into onto over under after before between through during
against among around without within along across behind beyond off out up down upon via per vs versus
what which who whom whose when where why how whether
all any another both each either neither every few many much more most other others some such
own same only very too also just even still already again ever never always often sometimes
s t don't doesn't didn't isn't aren't wasn't weren't haven't hasn't hadn't won't wouldn't
can't cannot couldn't shouldn't mustn't i'm i've i'd i'll we're we've we'd we'll you're
you've you'd you'll it's that's there's what's who's he's she's they're they've let's
""".split())

_HEDGES = frozenset("""
really actually basically honestly literally probably possibly perhaps maybe likely
usually generally typically normally mostly mainly roughly approximately quite rather
fairly pretty somewhat bit little lot lots kind sort anyway instead however therefore
etc else okay ok please thanks thank sure well right true
""".split())

_GENERIC_VERBS = frozenset("""
know knows knew think thinks thought wonder wondering wondered mean means meant
say says said saying tell tells told ask asks asked asking want wants wanted
seem seems seemed guess heard hear hearing wish hope
""".split())

# Words that never start a name at the start of a sentence ("What", "Is", "Really").
_NOT_NAMES = _STOP | _HEDGES | _GENERIC_VERBS

_TOKEN = re.compile(r"[A-Za-z0-9$][A-Za-z0-9'’./$%+#()-]*")
_TRIM = ".,;:!?\"'’()-/"
# Sentences end at ".", "?" or "!" followed by whitespace or the end ("3.8" and ".heic" do not).
_SENTENCE = re.compile(r".+?(?:[.?!]+(?=\s|$)|$)", flags=re.S)
_WORD = re.compile(r"[\w-]+")


def _clean(tok: str) -> str:
    t = tok.replace("’", "'").strip(_TRIM)
    if t.lower().endswith("'s"):
        t = t[:-2]
    return t


def _token_kinds(text: str) -> list[tuple[str, str]]:
    """``(token, kind)`` in order; kind is ``name``, ``number`` or ``other``."""
    spans = [(m.start(), m.end()) for m in _SENTENCE.finditer(text) if m.group(0).strip()]

    def sentence_start(pos: int) -> int:
        for start, end in spans:
            if start <= pos < end:
                return start
        return spans[-1][0] if spans else 0

    toks: list[tuple[str, bool]] = []
    for m in _TOKEN.finditer(text):
        tok = _clean(m.group(0))
        if not tok:
            continue
        before = text[sentence_start(m.start()): m.start()].strip() if spans else ""
        toks.append((tok, not before or before[-1] == ":"))
    out: list[tuple[str, str]] = []
    for i, (w, initial) in enumerate(toks):
        low = w.lower()
        nxt = toks[i + 1][0] if i + 1 < len(toks) else ""
        next_capital = (
            bool(nxt)
            and (nxt[0].isupper() or any(c.isupper() for c in nxt[1:]) or any(c.isdigit() for c in nxt))
            and nxt.lower() not in _NOT_NAMES
        )
        if any(c.isdigit() for c in w):
            kind = "number"
        elif low in ("i", "i'm", "i've", "i'd", "i'll"):
            kind = "other"
        elif any(c.isupper() for c in w[1:]) or (w[0].isupper() and not initial):
            kind = "name"
        elif w[0].isupper() and initial and low not in _NOT_NAMES and next_capital:
            kind = "name"  # a run that starts a sentence: "Kindle Paperwhite", "Bled Castle"
        else:
            kind = "other"
        out.append((w, kind))
    return out


def question_names(text: str) -> list[str]:
    """Name runs: capitalised words, with the numbers that follow them ("Zorblax 9000"),
    and model numbers on their own ("MX-40", "K7"). Each run once, in order."""
    runs: list[list[str]] = []
    cur: list[str] = []
    for tok, kind in _token_kinds(str(text or "")):
        if kind == "name" or (kind == "number" and cur):
            cur.append(tok)
        elif kind == "number" and any(c.isalpha() for c in tok):
            cur.append(tok)
        else:
            if cur:
                runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    seen: set[str] = set()
    out: list[str] = []
    for run in runs:
        name = " ".join(run)
        if name.lower() not in seen:
            seen.add(name.lower())
            out.append(name)
    return out


def unusual_names(text: str) -> tuple[str, ...] | None:
    """The question's names with a word unknown to the English word list.

    ``None`` when the word list is unavailable (D120: the caller reads no page if the
    question has any name).
    """
    from core.knowledge.spelling import english_word_count

    out: list[str] = []
    for name in question_names(text):
        for word in name.split():
            if not word.isalpha():
                continue
            count = english_word_count(word)
            if count is None:
                return None
            if count == 0:
                out.append(name)
                break
    return tuple(out)


def names_for_relative_rule(question: str) -> tuple[str, ...] | None:
    """The names a row added by the relative rule must carry (D121).

    ``None`` when the word list is unavailable and the question has names: the rule
    then adds nothing (as D120 does for near-miss reads).
    """
    names = unusual_names(question)
    if names is None:
        return None if question_names(question) else ()
    return names


def text_names(text: str, names: Sequence[str]) -> bool:
    """True when ``text`` holds every word of every name (case-insensitive)."""
    if not names:
        return True
    words = set(_WORD.findall(str(text or "").lower()))
    return all(all(w in words for w in _WORD.findall(name.lower())) for name in names)


def document_names(document: Any, names: Sequence[str]) -> bool:
    """True when the page's title or text holds every word of every name."""
    if not names:
        return True
    parts = [str(getattr(document, "title", "") or "")]
    for section in getattr(document, "sections", ()) or ():
        parts.append(str(getattr(section, "heading", "") or ""))
        parts.append(str(getattr(section, "text", "") or ""))
        parts.extend(str(item or "") for item in (getattr(section, "list_items", ()) or ()))
    return text_names(" ".join(parts), names)


# --- which rows a near miss reads ----------------------------------------------------


def best_dropped_score(dropped: Sequence[dict[str, Any]]) -> float | None:
    scores = [float(r["_rerank_score"]) for r in dropped if r.get("_rerank_score") is not None]
    return max(scores) if scores else None


def near_miss_rows(
    dropped: Sequence[dict[str, Any]],
    gated_rows: Sequence[dict[str, Any]],
    *,
    rank_prior: float,
) -> list[dict[str, Any]]:
    """The gate's dropped rows in the order survivors are read (``score - prior * log2(2 + rank)``).

    ``gated_rows`` is the list given to ``gate_rows``, in the search engine's order; the
    dropped rows are those same objects.
    """
    rank = {id(r): i for i, r in enumerate(gated_rows)}
    rows = [r for r in dropped if id(r) in rank and r.get("_rerank_score") is not None]
    rows.sort(key=lambda r: -(float(r["_rerank_score"]) - float(rank_prior) * math.log2(2 + rank[id(r)])))
    return rows


__all__ = [
    "FAILURE_NAMES_MISSING",
    "NEAR_MISS_FLOOR",
    "WARNING_NEAR_MISS_IRRELEVANT",
    "best_dropped_score",
    "document_names",
    "names_for_relative_rule",
    "near_miss_rows",
    "question_names",
    "text_names",
    "unusual_names",
]
