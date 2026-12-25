"""
The notes under the instructions editor (docs/user_instructions_plan.md, U8c and U4b; UD45, UD50, UD66, UD67):
the note when a long profile crowds a small context window, and the note on sources.

The settings page shows at most one window note, next to the lint's notices. The notes never block saving, and they
change nothing in a prompt. The window is the one the budget uses: the loaded window on the native engine, else the
setting (``LLMWorker.active_context_window``, UD73). The profile is counted in characters (UD67).
"""
from __future__ import annotations

from core.user_instructions.lint import LintNotice
from core.user_instructions.prompt import speaks_of_sources

SMALL_WINDOW_TOKENS = 4096  # UD45: Qube gives machines with up to 16 GB of shared memory this window
VERY_SMALL_WINDOW_TOKENS = 2048  # UD45: here a long profile leaves earlier messages almost no room (UV84)
LONG_BODY_CHARS = 1000  # UD45, UD54: both notes, counted on the saved text

_MESSAGES = {
    # Agreed with UQ1.
    "small_window": "Long instructions leave less room for your documents and chat history with this model.",
    # UD66: says what the budget does on these windows (UV104).
    "very_small_window": (
        "This model's context window is very small. With instructions this long, Qube keeps little of the earlier "
        "conversation, and may leave your instructions out of replies that use your documents or the web."
    ),
}
# UD50, UD66: shown when the instructions speak of sources (UD51's word list, the one the prompt uses).
SOURCES_NOTE = LintNotice(
    "sources",
    "Qube can only name sources it was given, such as your documents or a web search. Without any, it doesn't "
    "name sources.",
)


def window_note(context_tokens: int | None, body_chars: int) -> LintNotice | None:
    """The note for a profile of ``body_chars`` characters, or ``None``. An unknown window (``None`` or 0) gets none."""
    if not context_tokens or context_tokens <= 0 or body_chars <= LONG_BODY_CHARS:
        return None
    if context_tokens <= VERY_SMALL_WINDOW_TOKENS:
        return LintNotice("very_small_window", _MESSAGES["very_small_window"])
    if context_tokens <= SMALL_WINDOW_TOKENS:
        return LintNotice("small_window", _MESSAGES["small_window"])
    return None


def sources_note(body: str) -> LintNotice | None:
    """The sources note when the instructions speak of sources, else ``None``."""
    return SOURCES_NOTE if speaks_of_sources(body) else None
