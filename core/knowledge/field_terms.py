"""Plan S51 (D130): the field's words for a second scientific search, from the first results.

A long question names its subject in the user's words ("lazy eye"), and the
first search's rows often carry the field's own ("amblyopia"): OpenAlex and
Europe PMC rows hold ``subject_terms`` (S49), PubMed rows ``mesh_terms``, and
abstracts define acronyms ("ranked choice voting (RCV)"). This module builds
the one second search D130 chose from those rows:

* the expanded acronym, when the first pool defines one: spelling variants are
  folded (case, hyphens, plurals, s and z) and a split keeps the majority form;
* else the candidate field term the reranker scores highest against the
  question. A candidate adds a word the question lacks and is shared by at
  least 2 pool rows, or carried by a row that names the question's rarest
  topic words;
* plus the topic's facet words (``core.retrieval_question_topic``).

No term means no second search, and so does a subject word the word list does
not know that no first-pool row names (D132, V198): an invented drug's pool
shares broad terms ("Migraine Disorders") without ever naming the drug.
Nothing is wired into retrieval:
``tools/capture_knowledge_fixture.py --second-arm`` captures the search, and
the trigger (the gate's state on the first pool) is replayed offline.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

from core.discourse_acronyms import acronym_definitions_in, is_acronym_token

# (question, texts) -> one score per text, or None when no model can score them.
TermScorer = Callable[[str, Sequence[str]], Sequence[float] | None]

_WORD = re.compile(r"[A-Za-z0-9]+")
_ACRONYM_TOKEN = re.compile(r"(?<![\w-])([A-Za-z][A-Za-z0-9&-]{1,9})(?![\w-])")
MIN_SHARED_ROWS = 2

SOURCE_ACRONYM = "acronym"
SOURCE_TERM = "term"


def _stem(word: str) -> str:
    w = word.lower()
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def stems(text: str) -> set[str]:
    """Lower-cased word stems (plural ``s``/``ies`` off), single characters left out."""
    return {_stem(w) for w in _WORD.findall(text or "") if len(w) > 1}


def fold_long_form(text: str) -> str:
    """One key for a long form's spellings: case, hyphens, plurals, ``s``/``z``."""
    words = re.findall(r"[a-z0-9]+", str(text or "").lower().replace("-", " "))
    return " ".join(_stem(w.replace("z", "s")) for w in words)


def row_text(row: dict[str, Any]) -> str:
    return " ".join(str(row.get(k) or "") for k in ("title", "snippet", "full_text"))


def row_terms(row: dict[str, Any]) -> list[str]:
    """A row's vocabulary: ``subject_terms`` then ``mesh_terms``, each once (case ignored)."""
    seen: set[str] = set()
    out: list[str] = []
    for term in list(row.get("subject_terms") or []) + list(row.get("mesh_terms") or []):
        text = " ".join(str(term).split())
        key = text.casefold()
        if key and key not in seen:
            seen.add(key)
            out.append(text)
    return out


def question_acronyms(question: str) -> list[str]:
    """Acronyms the question uses ("GLP-1", "PTSD"), each once, in order."""
    out: list[str] = []
    for m in _ACRONYM_TOKEN.finditer(question or ""):
        token = m.group(1).rstrip("-")
        if is_acronym_token(token) and token not in out:
            out.append(token)
    return out


def acronym_long_forms(rows: Iterable[dict[str, Any]], acronyms: Sequence[str]) -> dict[str, str]:
    """``{acronym: long form}`` for the acronyms the rows define (D130).

    Definitions are compared folded; on a split the form most rows use wins
    (the first seen on a tie), spelled as the first row that used it.
    """
    wanted = set(acronyms)
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    spelled: dict[str, dict[str, str]] = defaultdict(dict)
    for row in rows:
        for acronym, long_form in acronym_definitions_in(row_text(row)):
            if acronym not in wanted:
                continue
            key = fold_long_form(long_form)
            counts[acronym][key] += 1
            spelled[acronym].setdefault(key, " ".join(long_form.split()))
    return {a: spelled[a][counts[a].most_common(1)[0][0]] for a in acronyms if counts.get(a)}


def rare_topic_words(topic: Any) -> list[str]:
    """The topic's rarest words: every word counted 0 (acronyms, digits, unknown words),
    else the rarest one under ``SUBJECT_MAX_COUNT``."""
    from core.retrieval_question_topic import SUBJECT_MAX_COUNT, word_rarity_count

    counts = [(word_rarity_count(w) or 0, w) for w in topic.words]
    zero = [w for n, w in counts if n == 0]
    if zero:
        return zero
    if not counts:
        return []
    n, w = min(counts)
    return [w] if n < SUBJECT_MAX_COUNT else []


def unnamed_unknown_words(rows: Sequence[dict[str, Any]], topic: Any) -> list[str]:
    """The topic's subject words the word list counts 0 that no row names (D132).

    A row names a word when its title or text holds each of the word's parts
    (case ignored; D121's check). An acronym the pool defines is named by the
    defining row itself, so its long form needs no separate check.
    """
    from core.knowledge.ranking.near_miss import text_names
    from core.retrieval_question_topic import word_rarity_count

    texts = [row_text(r) for r in rows]
    return [w for w in topic.subject
            if word_rarity_count(w) == 0 and not any(text_names(t, [w]) for t in texts)]


@dataclass(frozen=True)
class FieldTerm:
    term: str
    rows: int  # pool rows carrying it
    named: int  # of which name the question's rarest topic words
    rule: str  # "shared" or "named"


def field_term_candidates(rows: Sequence[dict[str, Any]], question: str, topic: Any) -> list[FieldTerm]:
    """Terms of the first pool that add a word the question lacks, shared by at least
    2 rows or carried by a row naming the question's rarest topic words (S51)."""
    question_stems = stems(question)
    rare_stems = [_stem(w) for r in rare_topic_words(topic) for w in _WORD.findall(r)]
    support: Counter[str] = Counter()
    named: Counter[str] = Counter()
    spelling: dict[str, str] = {}
    for row in rows:
        text_stems = stems(row_text(row))
        names_rare = bool(rare_stems) and all(s in text_stems for s in rare_stems)
        for term in row_terms(row):
            key = term.casefold()
            spelling.setdefault(key, term)
            support[key] += 1
            if names_rare:
                named[key] += 1
    out: list[FieldTerm] = []
    for key, n in support.items():
        if not stems(key) - question_stems:
            continue  # says nothing the question does not
        rule = "shared" if n >= MIN_SHARED_ROWS else ("named" if named[key] else None)
        if rule is not None:
            out.append(FieldTerm(spelling[key], n, named[key], rule))
    out.sort(key=lambda t: (-t.rows, -t.named, t.term.lower()))
    return out


def _rerank_terms(question: str, terms: Sequence[str]) -> Sequence[float] | None:
    from core.knowledge.ranking import rerank

    result = rerank.rerank_texts(question, list(terms), calibration=rerank.CALIBRATION_SCIENTIFIC)
    return None if result is None else result.scores


@dataclass(frozen=True)
class SecondSearch:
    """The second search's query and where its words came from."""

    query: str
    head: str
    source: str  # SOURCE_ACRONYM or SOURCE_TERM
    facet: tuple[str, ...]
    long_forms: dict[str, str] = field(default_factory=dict)
    term: str | None = None
    candidates: tuple[str, ...] = ()

    def diag(self) -> dict[str, object]:
        return {
            "query": self.query,
            "head": self.head,
            "source": self.source,
            "facet": list(self.facet),
            "long_forms": dict(self.long_forms),
            "term": self.term,
            "candidates": list(self.candidates),
        }


def second_search(
    question: str,
    first_rows: Sequence[dict[str, Any]],
    *,
    score_terms: TermScorer | None = None,
) -> SecondSearch | None:
    """D130's second search for ``question`` from the first pool's rows, or None.

    None when the question has no topic (no word list); when a subject word the
    word list does not know is named by no row (D132); or when the rows define
    none of its acronyms and offer no candidate term the reranker can score.
    """
    from core.retrieval_question_topic import question_topic

    topic = question_topic(question)
    if topic is None:
        return None
    rows = [r for r in first_rows if isinstance(r, dict)]
    acronyms = question_acronyms(question)
    long_forms = acronym_long_forms(rows, acronyms) if acronyms else {}
    if unnamed_unknown_words(rows, topic):
        return None  # D132: the pool never names the subject (an invented one, say)
    candidates = field_term_candidates(rows, question, topic)
    term: str | None = None
    if long_forms:
        head = " ".join(long_forms[a] for a in acronyms if a in long_forms)
        source = SOURCE_ACRONYM
    else:
        if not candidates:
            return None
        texts = [c.term for c in candidates]
        scores = (score_terms or _rerank_terms)(question, texts)
        if scores is None or len(scores) != len(texts):
            return None
        best = max(range(len(texts)), key=lambda i: (float(scores[i]), -i))
        term = head = texts[best]
        source = SOURCE_TERM
    head_stems = stems(head)
    facet = tuple(w for w in topic.facet if _stem(w) not in head_stems)
    query = " ".join([head, *facet])
    return SecondSearch(
        query=query,
        head=head,
        source=source,
        facet=facet,
        long_forms=long_forms,
        term=term,
        candidates=tuple(c.term for c in candidates),
    )
