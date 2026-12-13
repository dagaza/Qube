"""
Detect degenerated assistant completions before they poison future session history.

Delegates scoring to ``core.output_degeneration``; preserves legacy trace field names.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from core.output_degeneration import (
    HIGH_THRESHOLD,
    HISTORY_SUPPRESSION_PLACEHOLDER,
    OutputDegenerationResult,
    detect_output_degeneration,
    should_suppress_history,
)

HISTORY_DEGENERATION_THRESHOLD = 0.55

DegenerationFlag = Literal[
    "repeated_punctuation",
    "harmony_degeneration",
    "unfinished_markdown_list",
    "unfinished_numbering",
    "meta_commentary",
    "abrupt_cutoff",
]


@dataclass(frozen=True)
class HistoryDegenerationResult:
    score: float
    flags: tuple[str, ...]
    suspect: bool
    output_degeneration: OutputDegenerationResult | None = None
    natural_end: bool = False

    @property
    def should_suppress(self) -> bool:
        return self.suspect

    @property
    def kept_after_natural_end(self) -> bool:
        """HIGH only for how a reply the model ended itself ends (S65): kept, not an anomaly."""
        od = self.output_degeneration
        return bool(
            self.natural_end
            and not self.suspect
            and od is not None
            and od.risk == "HIGH"
        )

    def trace_fields(self) -> dict[str, object]:
        fields: dict[str, object] = {
            "history_degeneration_score": round(self.score, 3),
            "history_degeneration_flags": list(self.flags),
            "history_degeneration_suspect": self.suspect,
            "history_degeneration_suppressed": self.should_suppress,
            "history_degeneration_natural_end": self.natural_end,
        }
        if self.output_degeneration is not None:
            fields.update(self.output_degeneration.trace_fields())
        return fields


def _legacy_flags(result: OutputDegenerationResult) -> tuple[str, ...]:
    """Map unified detector flags to legacy history-degeneration names."""
    mapping = {
        "repetition": "repeated_punctuation",
        "malformed_list": "harmony_degeneration",
        "unfinished_bullet": "unfinished_numbering",
        "markdown_explosion": "unfinished_markdown_list",
        "meta_commentary": "meta_commentary",
        "self_correction": "meta_commentary",
        "truncation": "abrupt_cutoff",
        "punctuation_loop": "repeated_punctuation",
        "entropy_collapse": "repeated_punctuation",
    }
    out: list[str] = []
    for flag in result.flags:
        legacy = mapping.get(flag, flag)
        if legacy not in out:
            out.append(legacy)
    if not out and result.risk == "HIGH":
        out.append("harmony_degeneration")
    return tuple(out)


# A reply that stops on a bare list marker ("1." or "-") is unfinished even when
# the model ended it: it keeps today's rule.
_BARE_LIST_MARKER_END = re.compile(r"(?:^|\n)\s*(?:\d+\.|[-*])\s*$")


def score_history_degeneration(
    text: str,
    *,
    stream_cancelled: bool = False,
    natural_end: bool = False,
) -> HistoryDegenerationResult:
    """Score assistant text for history-poisoning degeneration markers.

    ``natural_end``: the model ended the reply itself (its own stop; no cancel, no
    length cut, no Stop from the user). Then only loop markers suppress it, as
    after a cancel (S65), unless it stops on a bare list marker.
    """
    natural = bool(natural_end) and not stream_cancelled
    detected = detect_output_degeneration(text)
    suspect = should_suppress_history(
        detected, stream_cancelled=stream_cancelled, natural_end=natural
    )
    if (
        natural
        and not suspect
        and detected.risk == "HIGH"
        and _BARE_LIST_MARKER_END.search((text or "").rstrip() + "\n")
    ):
        suspect = True
    score = detected.composite_score
    if suspect and score < HIGH_THRESHOLD:
        score = HIGH_THRESHOLD
    return HistoryDegenerationResult(
        score=score,
        flags=_legacy_flags(detected),
        suspect=suspect,
        output_degeneration=detected,
        natural_end=natural,
    )


def resolve_assistant_history_content(
    text: str,
    *,
    stream_cancelled: bool = False,
    natural_end: bool = False,
) -> tuple[str, HistoryDegenerationResult]:
    """Return the assistant content to store in session history."""
    result = score_history_degeneration(
        text, stream_cancelled=stream_cancelled, natural_end=natural_end
    )
    if result.should_suppress:
        return HISTORY_SUPPRESSION_PLACEHOLDER, result
    return (text or "").strip(), result


def history_suppression_reason(
    result: HistoryDegenerationResult,
    *,
    stream_cancelled: bool = False,
) -> str:
    """Telemetry label for why history was or was not suppressed."""
    if not result.should_suppress:
        if result.kept_after_natural_end:
            return "natural_end_class_b_kept"
        if stream_cancelled and result.output_degeneration is not None:
            od = result.output_degeneration
            if od.risk == "HIGH":
                return "self_inflicted_class_b_skipped"
        return "not_suppressed"
    if stream_cancelled:
        return "pathology"
    return "natural_incomplete"


def degeneration_risk_for_health(result: HistoryDegenerationResult) -> str:
    """The turn's degeneration risk as conversation health counts it.

    A reply the model ended itself, kept because only its ending looked
    unfinished, is not an anomaly (S65): it must not move the chat to the
    warning or recovery mode.
    """
    if result.kept_after_natural_end:
        return "LOW"
    od = result.output_degeneration
    if od is not None:
        return str(od.risk)
    if result.score >= HIGH_THRESHOLD:
        return "HIGH"
    if result.score >= 0.35:
        return "MEDIUM"
    return "LOW"
