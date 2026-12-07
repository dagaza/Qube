"""
When a chat gets its automatic sidebar title.

The sidecar titles a chat from its latest exchange once that exchange has a real
reply, while the chat still has a placeholder title. Before this, titling ran
only when the history held exactly two messages, which meant:

- a chat whose first reply failed (nothing saved) was never titled, because the
  retry made the history three messages long;
- a saved error reply ("Native model not loaded ...") was titled from the error
  text ("Native Model Not Loaded Load");
- an empty title result was never retried;
- a manual rename made before the first reply finished was overwritten.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from core.output_degeneration import HISTORY_SUPPRESSION_PLACEHOLDER

# Titles a chat is created with (conversations_view: "New Conversation" and
# "Text Conversation"; main.py voice turns: "Voice Chat"; DatabaseManager default:
# "New Chat"). Any other title was set by the user, a branch or a replay, and is
# never replaced automatically.
PLACEHOLDER_SESSION_TITLES: frozenset[str] = frozenset(
    {"", "New Conversation", "Text Conversation", "Voice Chat", "New Chat"}
)

# Titling is retried after each real reply until the chat has a title, but only
# while the chat is this young (counted in user messages): later turns are often
# follow-ups ("tell me more") that make poor titles.
MAX_TITLING_USER_TURNS = 3

# Saved assistant turns that are not answers. The native engine's load error is
# persisted as the assistant turn on purpose (workers/llm_worker.py) so history
# keeps alternating roles.
_NATIVE_MODEL_NOT_LOADED = "native model not loaded"


@dataclass(frozen=True)
class TitleRequest:
    """The exchange the sidecar should title."""

    user_prompt: str
    assistant_reply: str


def is_placeholder_title(title: str | None) -> bool:
    return (title or "").strip() in PLACEHOLDER_SESSION_TITLES


def is_titleable_reply(text: str | None) -> bool:
    """False for empty replies and for saved errors / suppression placeholders."""
    reply = (text or "").strip()
    if not reply:
        return False
    if _NATIVE_MODEL_NOT_LOADED in reply.lower():
        return False
    if reply == HISTORY_SUPPRESSION_PLACEHOLDER:
        return False
    return True


def title_request_for_session(
    history: Iterable[dict[str, Any]],
    current_title: str | None,
) -> TitleRequest | None:
    """The exchange to title now, or None to leave the chat's title alone.

    ``history`` is the saved session history (oldest first), read after the
    reply was persisted.
    """
    if not is_placeholder_title(current_title):
        return None
    turns = [m for m in history if m.get("role") in ("user", "assistant")]
    if not turns or turns[-1].get("role") != "assistant":
        return None  # this turn's reply was not saved (error, cancel, empty output)
    reply = str(turns[-1].get("content") or "")
    if not is_titleable_reply(reply):
        return None
    user_turns = sum(1 for m in turns if m.get("role") == "user")
    if not 1 <= user_turns <= MAX_TITLING_USER_TURNS:
        return None
    prompt = next(
        (str(m.get("content") or "") for m in reversed(turns[:-1]) if m.get("role") == "user"),
        "",
    )
    if not prompt.strip():
        return None
    return TitleRequest(user_prompt=prompt, assistant_reply=reply)


__all__ = [
    "MAX_TITLING_USER_TURNS",
    "PLACEHOLDER_SESSION_TITLES",
    "TitleRequest",
    "is_placeholder_title",
    "is_titleable_reply",
    "title_request_for_session",
]
