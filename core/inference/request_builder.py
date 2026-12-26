"""What goes into a request to an external server (external inference plan, §5.5)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from core.inference.capabilities import defaults_for, follows_model_defaults, request_fields
from core.inference.connections import InferenceConnection
from core.output_token_budget import ABSOLUTE_MIN_OUTPUT_TOKENS, PROMPT_MARGIN_WHEN_KNOWN
from core.retrieval_budget import message_tokens


def chat_request(connection: InferenceConnection, messages: list[dict[str, str]], *, max_tokens: int, sampling: Mapping[str, Any],
                 window: int | None, stream: bool, job: bool = False) -> dict[str, Any]:
    """The body of a chat request, for a reply that fits in the server's ``window``, if that is known.

    ``sampling`` is what Qube's settings say, or a job's own temperature. The model's own sampling goes before the
    settings on some connections (CD20), but not before a job's: it needs a steady answer.
    """
    accepted = defaults_for(connection.server_type).sampling if job or not follows_model_defaults(connection) else ()
    sampling = {name: value for name, value in sampling.items() if name in accepted}
    return {
        "messages": messages,
        **{name: sampling.pop(name) for name in ("temperature",) if name in sampling},
        "max_tokens": _that_fits(max_tokens, messages, window),
        "stream": stream,
        **sampling,
        **request_fields(connection),
    }


def _that_fits(max_tokens: int, messages: Sequence[Mapping[str, str]], window: int | None) -> int:
    """Prompt and reply share the window, and some servers refuse a request that could exceed it (CD21, CV22)."""
    if window is None:
        return max_tokens
    room = window - sum(message_tokens(m) for m in messages) - PROMPT_MARGIN_WHEN_KNOWN
    return min(max_tokens, max(ABSOLUTE_MIN_OUTPUT_TOKENS, room))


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
