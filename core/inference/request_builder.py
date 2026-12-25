"""What goes into a request to an external server (external inference plan, §5.5)."""
from __future__ import annotations

from collections.abc import Sequence


def normalize_roles(messages: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    """The messages in the order that strict servers ask for: one system message at most, then user and reply in turns.

    A failed turn leaves its question without a reply, and the templates of Mistral or Gemma refuse two in a row (CD19).
    Neighbours of one role become one message, the earlier text first, so the current question stays last. A valid list
    comes back equal; the given one is never changed.
    """
    turns: list[dict[str, str]] = []
    for i, message in enumerate(messages):
        role, text = message["role"], message["content"]
        if role == "system" and turns:
            role = "user"  # only the first message can be the system's
        if not text.strip() and i < len(messages) - 1:
            continue
        if role == "assistant" and (not turns or turns[-1]["role"] == "system"):
            continue  # a reply to something that is no longer in the window
        if turns and turns[-1]["role"] == role:
            earlier = turns[-1]["content"]
            asked_again = text == earlier or text.endswith(f"\n{earlier}")  # the user sent it again after the failure
            turns[-1]["content"] = text if asked_again else f"{earlier}\n\n{text}"
        else:
            turns.append({"role": role, "content": text})
    return turns
