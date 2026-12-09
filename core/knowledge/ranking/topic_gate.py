"""Plan S52 (D131, D133): the scientific gate judges the question's topic as well as the sentence.

A long question costs a relevant row several points under MiniLM-L-6 (V150,
V175): "Do the latest treatments for a lazy eye still work in older children
and adults, or only in toddlers?" scores an amblyopia trial below the keep bar.
The gate therefore scores each row twice, under the whole question and under
the question's topic (``core.retrieval_question_topic``), and keeps the higher
score (S52's variant A):

* the topic is its words in order, with each acronym the pool defines followed
  by its long form in brackets ("RCV (ranked-choice voting)"; D130's majority
  form, ``core.knowledge.field_terms.acronym_long_forms``);
* a row that passes the keep bar only under the topic must name every subject
  word the word list counts 0 (acronyms, digits, unknown words) and the
  question's unusual names (D121), each in its title or snippet or through an
  acronym's long form; otherwise it keeps its whole-question score (V194);
* the topic is scored with the model the whole question chose (V195), and only
  for English questions MiniLM-L-6 scores: S52 was measured on English
  questions alone, so a Danish question MiniLM-L-6 scores while the
  multilingual model is missing (D88) keeps today's gate.

Without the word list there is no topic, and the gate is today's.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence


@dataclass(frozen=True)
class TopicWording:
    """The topic wording one question's gate scores, and the words its guard asks for."""

    wording: str
    long_forms: dict[str, str] = field(default_factory=dict)
    guard_words: tuple[str, ...] = ()

    def diag(self) -> dict[str, Any]:
        return {
            "wording": self.wording[:300],
            "long_forms": dict(self.long_forms),
            "guard_words": list(self.guard_words),
        }


def topic_wording(question: str, rows: Sequence[dict[str, Any]]) -> TopicWording | None:
    """The topic wording for ``question``, with acronyms expanded from ``rows``.

    ``None`` when the word list is unavailable or the question has no topic.
    """
    from core.knowledge.field_terms import acronym_long_forms, question_acronyms
    from core.knowledge.ranking.near_miss import names_for_relative_rule
    from core.retrieval_question_topic import question_topic, word_rarity_count

    topic = question_topic(question)
    if topic is None or not topic.words:
        return None
    acronyms = question_acronyms(question)
    long_forms = acronym_long_forms(rows, acronyms) if acronyms else {}
    parts: list[str] = []
    for word in topic.words:
        parts.append(word)
        if word in long_forms:
            parts.append(f"({long_forms[word]})")
    unknown = [w for w in topic.subject if word_rarity_count(w) == 0]
    names = names_for_relative_rule(question) or ()
    guard = tuple(dict.fromkeys([*unknown, *names]))
    return TopicWording(wording=" ".join(parts), long_forms=long_forms, guard_words=guard)


def row_names_guard_words(row: dict[str, Any], wording: TopicWording) -> bool:
    """True when the row's title or snippet names every guard word, or its acronym's long form."""
    from core.knowledge.field_terms import fold_long_form
    from core.knowledge.ranking.near_miss import text_names

    text = f"{row.get('title') or ''} {row.get('snippet') or row.get('abstract') or ''}"
    folded = fold_long_form(text)
    for word in wording.guard_words:
        if text_names(text, [word]):
            continue
        long_form = wording.long_forms.get(word)
        if long_form and fold_long_form(long_form) in folded:
            continue
        return False
    return True


@dataclass(frozen=True)
class TopicScores:
    scores: tuple[float, ...]
    # Rows that pass the keep bar only under the topic and name the guard words.
    passed_by_topic: int
    # Rows that would pass only under the topic but miss a guard word.
    guarded: int


def combine_scores(
    rows: Sequence[dict[str, Any]],
    question_scores: Sequence[float],
    topic_scores: Sequence[float],
    wording: TopicWording,
    *,
    keep: float,
) -> TopicScores:
    """Per row, the higher of the two scores, behind the guard (module doc)."""
    out: list[float] = []
    passed = guarded = 0
    for row, whole, topic in zip(rows, question_scores, topic_scores):
        whole, topic = float(whole), float(topic)
        if topic > whole and topic >= keep and whole < keep:
            if not row_names_guard_words(row, wording):
                out.append(whole)
                guarded += 1
                continue
            passed += 1
        out.append(max(whole, topic))
    return TopicScores(scores=tuple(out), passed_by_topic=passed, guarded=guarded)
