"""What a question is about, without how it is asked (plan S50, D125).

A long question such as "Which of the newest methods for breaking down PFAS in
drinking water have been proven at treatment-plant scale?" searches badly as a
sentence: keyword sources AND every word, and the relevance search of a broad
index drifts towards the question's frame. ``question_topic`` removes how the
question is asked and keeps what it is about:

* request and claim frames (``strip_request_frames``, plans S5 and S43);
* English function words and question words;
* qualifiers ("latest", "most modern", "proven", "effective", "actually");
* research nouns and verbs ("approaches", "evidence", "studies", "researchers",
  "shown", "found");
* hedges and filler ("people", "get", "kinds of", "nowadays", "usually").

Each list is one closed list of how questions are asked in English. None holds
a discipline's words (D125): a word that names what is studied in any field
("treatment", "trial", "experiment", "survey", "therapy", "efficacy") stays in
the topic.

The English word list's counts (``spelling.english_word_count``) then split the
topic. A **subject** run is a stretch of adjacent topic words (nothing removed
between them) that holds a rare word: an acronym, a word with a digit, a word
the list does not know, or one it counts below ``SUBJECT_MAX_COUNT``. The other
topic words are the **facet**. Without the word list there is no split, and
callers keep today's query (D120's precedent): ``question_topic`` returns None.

Nothing here is wired into retrieval yet: S50 measures the topic offline and
live before any caller uses it. Not user-visible.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from core.retrieval_query_cleanup import strip_request_frames

# Fitted on S49 (§6 S50): the gold subjects' rarest words count below it, and
# the common content words of the facets above it.
SUBJECT_MAX_COUNT = 20_000

# --- The closed list: how questions are asked (no discipline's words) --------

FUNCTION_WORDS = frozenset(
    """
    a an the this that these those there here it its they them their theirs he she him her his
    we us our ours you your yours i me my mine itself themselves himself herself ourselves yourself
    of in on at to for from by with without about into onto over under between among through
    across after before during since until than then as per via against toward towards upon
    within around near off out up down along beyond behind beside besides despite throughout
    and or but nor so yet if whether because while although though unless whereas
    is are was were be been being am do does did done doing has have had having
    can could would should will shall may might must ought
    not no any some all each every both either neither more most less least much many few
    several other others another such same own enough
    very too also just only even still ever already again quite rather pretty fairly almost
    one ones
    """.split()
)

QUESTION_WORDS = frozenset("what which who whom whose why how when where".split())

# "most modern", "proven", "effective" (S50's list): how good or new the asker
# wants the answer to be, not what it is about.
QUALIFIERS = frozenset(
    """
    latest newest newer new modern recent recently current currently nowadays lately today
    best better biggest largest main top leading
    proven proved effective successful actually really truly genuinely
    solid good strong reliable reliably convincing robust
    """.split()
)

# Research nouns and verbs: how the asker refers to the literature.
RESEARCH_WORDS = frozenset(
    """
    approach approaches method methods option options evidence study studies research
    researcher researchers scientist scientists expert experts historian historians
    finding findings result results data paper papers literature review reviews
    technique techniques way ways
    show shows shown showed showing find finds found know knows known
    think thinks say says said talk talks claim claims suggest suggests suggested
    """.split()
)

# Hedges and filler: who asks, light verbs, frequency and vagueness.
HEDGES = frozenset(
    """
    people person someone somebody anyone anybody everyone everybody
    get gets getting got make makes making made take takes taking took give gives giving given
    like kind kinds sort sorts type types thing things lot lots stuff
    well now instead according nothing anything something everything
    always never often sometimes usually typically generally normally probably possibly
    mostly maybe perhaps basically simply
    """.split()
)

SHAPE_WORDS = FUNCTION_WORDS | QUESTION_WORDS | QUALIFIERS | RESEARCH_WORDS | HEDGES

# "how long / how much / how far …": the question's shape, not its topic.
_HOW_PHRASE = re.compile(r"\bhow\s+(?:long|much|many|far|well|often|quickly|soon)\b", re.IGNORECASE)
_WORD = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9'’.\-]*[A-Za-z0-9])?")
_POSSESSIVE = re.compile(r"(?:'|’)s$", re.IGNORECASE)


@dataclass(frozen=True)
class QuestionTopic:
    """The topic of a question, split into subject runs and facet words."""

    words: tuple[str, ...]
    subject: tuple[str, ...]
    facet: tuple[str, ...]
    runs: tuple[tuple[str, ...], ...]

    @property
    def text(self) -> str:
        return " ".join(self.words)

    def diag(self) -> dict[str, object]:
        return {"topic": self.text, "subject": list(self.subject), "facet": list(self.facet)}


def _is_shape_word(word: str) -> bool:
    w = word.lower().replace("’", "'")
    return w in SHAPE_WORDS or _POSSESSIVE.sub("", w) in SHAPE_WORDS


def word_rarity_count(word: str) -> int | None:
    """The word list's count for ``word``: 0 for acronyms, digits and unknown words.

    Hyphenated words count as their rarest part ("lithium-sulfur"), possessives as
    their stem ("Rubik's"). ``None`` when the word list is unavailable.
    """
    from core.knowledge.spelling import english_word_count

    if english_word_count("the") is None:
        return None
    w = _POSSESSIVE.sub("", word.replace("’", "'"))
    if any(ch.isdigit() for ch in w):
        return 0
    letters = re.sub(r"[^A-Za-z]", "", w)
    if len(letters) > 1 and letters.isupper():
        return 0
    parts = [p for p in re.split(r"[-'.]", w) if p]
    if not parts:
        return 0
    counts = [english_word_count(p) or 0 for p in parts]
    return min(counts)


def question_topic(text: str) -> QuestionTopic | None:
    """The question's topic words, subject runs and facet (see module doc).

    None when the word list is unavailable or nothing but the question's shape is left.
    """
    if word_rarity_count("the") is None:
        return None
    stripped = _HOW_PHRASE.sub(" ", strip_request_frames(text or ""))
    runs: list[list[str]] = []
    current: list[str] = []
    seen: set[str] = set()
    for token in _WORD.findall(stripped):
        token = token.rstrip(".")
        if not token or _is_shape_word(token):
            if current:
                runs.append(current)
                current = []
            continue
        key = token.lower().replace("’", "'")
        if key in seen:
            if current:
                runs.append(current)
                current = []
            continue
        seen.add(key)
        current.append(token)
    if current:
        runs.append(current)
    words = tuple(w for run in runs for w in run)
    if not words:
        return None
    subject_runs = [run for run in runs if any((word_rarity_count(w) or 0) < SUBJECT_MAX_COUNT for w in run)]
    subject = tuple(w for run in subject_runs for w in run)
    facet = tuple(w for w in words if w not in subject)
    return QuestionTopic(
        words=words,
        subject=subject,
        facet=facet,
        runs=tuple(tuple(run) for run in runs),
    )
