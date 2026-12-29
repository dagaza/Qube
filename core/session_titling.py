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

from core.knowledge.deep_research_export import DEEP_RESEARCH_REPORT_HEADING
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

# Without the helper model, the question itself makes the title (CV81).
MIN_QUESTION_TITLE_CHARS = 8
MAX_QUESTION_TITLE_CHARS = 50

# Saved assistant turns that are not answers. The native engine's load error is
# persisted as the assistant turn on purpose (workers/llm_worker.py) so history
# keeps alternating roles.
_NATIVE_MODEL_NOT_LOADED = "native model not loaded"


@dataclass(frozen=True)
class TitleRequest:
    """The exchange the sidecar should title. Without the reply, the question alone makes the title."""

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


def title_from_question(question: str) -> str:
    """A title without a model: the start of the question's first line. "" when that says nothing ("Hi")."""
    from core.sidecar_prompts import clean_title_line, normalize_title_user_prompt

    lines = (clean_title_line(normalize_title_user_prompt(line)) for line in (question or "").splitlines())
    title = next((line for line in lines if any(c.isalnum() for c in line)), "")
    # One short word is mostly a greeting. Scripts without spaces (Chinese, Japanese) say more in fewer characters.
    if len(title) < MIN_QUESTION_TITLE_CHARS and " " not in title and title < "\u2e80":
        return ""
    if len(title) > MAX_QUESTION_TITLE_CHARS:
        cut = title[: MAX_QUESTION_TITLE_CHARS - 1]
        head, _, _ = cut.rpartition(" ")
        title = (head if len(head) > MAX_QUESTION_TITLE_CHARS // 2 else cut).rstrip(" ,;:.-") + "…"
    return title[:1].upper() + title[1:]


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
    if reply.lstrip().startswith(DEEP_RESEARCH_REPORT_HEADING):
        reply = ""  # it begins with headings that every report has; the question says what it is about
    return TitleRequest(user_prompt=prompt, assistant_reply=reply)


__all__ = [
    "MAX_TITLING_USER_TURNS",
    "PLACEHOLDER_SESSION_TITLES",
    "TitleRequest",
    "is_placeholder_title",
    "is_titleable_reply",
    "title_from_question",
    "title_request_for_session",
]
