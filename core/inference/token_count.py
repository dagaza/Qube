"""How many tokens a text takes on an external server, whose tokenizer Qube doesn't have (external inference plan, §5.9, CD55).

Characters / 4 is right for English prose, but finds a quarter to a half of the tokens in figures, tables, JSON or logs.
Counted by kind of character, 27 of 28 kinds of text came out between 80 % and 188 % of what Qwen2.5 counts.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

_WORDS = re.compile(r"[a-zA-Z]+|[^\W\d_]+")  # an accent begins a new piece, as it often does for a tokenizer
_ONE_EACH = re.compile(r"\d|[!-/:-@\[-`{-~]|\n|[ \t]{2,}")
_OTHER_SIGNS = re.compile(r"[^\x00-\x7f\w\s]")
_FIRST_CJK = "\u2e80"
_OTHER_LETTER = 1 / 1.4
_MOST = 2.0
_TOO_FEW_TO_LEARN_FROM = 200


@dataclass(frozen=True)
class TokenEstimate:
    """A counter for ``core/retrieval_budget.py``. ``ratio``: how much higher the server counts for this model."""

    ratio: float = 1.0

    def __call__(self, text: str) -> int:
        tokens = sum(map(_word, _WORDS.findall(text))) + len(_ONE_EACH.findall(text))
        if not text.isascii():
            tokens += 2 * len(_OTHER_SIGNS.findall(text))
        return math.ceil(tokens * self.ratio)


def _word(word: str) -> float:
    if word.isascii():
        return max(1.0, len(word) / 4)
    return sum(1.0 if c >= _FIRST_CJK else _OTHER_LETTER for c in word)


def next_ratio(ratio: float, *, estimated: int, counted: int) -> float:
    """The ratio after a server counted ``counted`` tokens where the plain estimate, without a ratio, said ``estimated``.

    Up at once, since too low a count makes the server refuse; down slowly, since the next text may be like the last.
    Never below 1: an estimate that is too high only leaves a little of a long chat out.
    """
    if estimated < _TOO_FEW_TO_LEARN_FROM:
        return ratio
    seen = min(_MOST, max(1.0, counted / estimated))
    return round(seen if seen > ratio else ratio + (seen - ratio) / 5, 2)


def valid_ratio(value: object) -> float:
    """A ratio from the settings file, which anything can have edited."""
    return min(_MOST, max(1.0, float(value))) if isinstance(value, (int, float)) and value == value else 1.0
