"""
The note under the instructions editor when a long profile crowds a small context window
(docs/user_instructions_plan.md, U8c; UD45, UD54).

The settings page shows at most one note, next to the lint's notices. It never blocks saving, and it changes
nothing in a prompt. The window is the one the budget uses: the loaded window on the native engine, else the
setting (``LLMWorker._active_context_window``).
"""
from __future__ import annotations

from core.user_instructions.lint import LintNotice

SMALL_WINDOW_TOKENS = 4096  # UD45: Qube gives machines with up to 16 GB of shared memory this window
VERY_SMALL_WINDOW_TOKENS = 2048  # UD45: here a long profile leaves earlier messages almost no room (UV84)
LONG_BODY_CHARS = 1000  # UD45, UD54: both notes, counted on the saved text

_MESSAGES = {
    # Agreed with UQ1.
    "small_window": "Long instructions leave less room for your documents and chat history with this model.",
    # Draft (UD54): Phase 4's kick-off settles it with the lint's notices, after U3b decides what gives way.
    "very_small_window": (
        "This model's context window is very small. Instructions this long leave little or no room for "
        "earlier messages, especially when Qube answers from your documents or the web."
    ),
}


def window_note(context_tokens: int | None, body_chars: int) -> LintNotice | None:
    """The note for a profile of ``body_chars`` characters, or ``None``. An unknown window (``None`` or 0) gets none."""
    if not context_tokens or context_tokens <= 0 or body_chars <= LONG_BODY_CHARS:
        return None
    if context_tokens <= VERY_SMALL_WINDOW_TOKENS:
        return LintNotice("very_small_window", _MESSAGES["very_small_window"])
    if context_tokens <= SMALL_WINDOW_TOKENS:
        return LintNotice("small_window", _MESSAGES["small_window"])
    return None
