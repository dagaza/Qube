"""How replies of external servers went, in numbers (external inference plan, §5.15, C14).

Never what was asked or answered, nor anything a server says in words of its own: those can quote the user. A server is
named by its connection's id. A turn's block is saved with its routing record; the last turns of each server are kept
until Qube closes.
"""
from __future__ import annotations

import logging
import math
import threading
import time
from collections import Counter, deque
from collections.abc import Iterable, Mapping
from typing import Any

from core.inference.capabilities import follows_model_defaults
from core.inference.connections import InferenceConnection, model_name
from core.inference.locality import host_of, known
from core.inference.request_builder import prompt_tokens
from core.inference.sse import Usage
from core.inference.stream_consumer import TurnResult
from core.retrieval_budget import TokenCounter

logger = logging.getLogger("Qube.LLM")

_LAST_TURNS = 100
_FINISHES = ("stop", "length", "content_filter", "tool_calls", "function_call")

_turns: dict[tuple[str, str], deque[dict[str, Any]]] = {}  # by connection and address: a new address is another server
_lock = threading.Lock()


def turn_record(connection: InferenceConnection, reply: TurnResult, *, model: str, messages: Iterable[Mapping[str, Any]],
                stopped: bool, seconds: float, count: TokenCounter | None = None, dropped: int = 0, cut: bool = False,
                think: bool | None = None, thinking_off: str = "") -> dict[str, Any]:
    """The ``inference`` block of one turn. What the server didn't report is None. ``dropped``: messages left out after an
    overflow; ``cut``: the server seems to have cut the prompt without a word (CD21). ``think``: whether the user
    wants this model to think, None when nobody asked them; ``thinking_off``: the switch the reply was asked for with."""
    usage, failure = reply.usage or Usage(None, None), reply.failure
    stopped = stopped and (failure is not None or reply.finish is None)  # Stop after the last word changes nothing
    if stopped:
        outcome, error = "stopped", ""
    elif reply.guard:
        outcome, error = "cut_by_guard", ""
    elif failure is None and reply.finish is not None:
        outcome, error = "ok", ""
    else:
        outcome, error = "failed", failure.kind if failure else "Internal"
    place = known(host_of(connection.base_url))
    return {
        "connection": connection.id,
        "server_type": connection.server_type,
        "model": model_name(model),
        "locality": place.value if place else None,
        "sampling_mode": "model_defaults" if follows_model_defaults(connection) else "qube_settings",
        "outcome": outcome,
        "error_kind": error,
        "status": failure.status if failure and error else None,
        "retries": list(reply.retries),
        "finish": _finish(reply.finish),
        "guard": reply.guard,
        "seconds": round(seconds, 2),
        "ttft_ms": _ms(reply.first_answer_at, reply.started_at),
        "reasoning_ttft_ms": _ms(reply.first_reasoning_at, reply.started_at),
        "estimated_prompt_tokens": prompt_tokens(messages, count),
        "messages_dropped": dropped,
        "prompt_cut": cut,
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "reasoning_tokens": usage.reasoning_tokens,
        "cached_tokens": usage.cached_tokens,
        "reasoned": reply.reasoned,
        "empty_answer": outcome != "stopped" and not reply.text.strip(),
        **({} if think is None else {"think": think, "thinking_off": thinking_off or None}),
    }


def remember(connection: InferenceConnection, record: dict[str, Any]) -> None:
    with _lock:
        _turns.setdefault((connection.id, connection.base_url), deque(maxlen=_LAST_TURNS)).append({**record, "at": time.time()})


def turns(connection: InferenceConnection) -> list[dict[str, Any]]:
    """The server's last turns, the newest at the end. ``at`` is when each ended."""
    with _lock:
        return list(_turns.get((connection.id, connection.base_url), ()))


def summary(connection: InferenceConnection) -> dict[str, Any]:
    """The server's last turns, up to 100, since Qube started. Rates are None while there is nothing to count; turns
    that the user stopped count for neither success nor failure."""
    last = turns(connection)
    ended = [t for t in last if t["outcome"] != "stopped"]
    waits = sorted(t["ttft_ms"] for t in last if t["ttft_ms"] is not None)
    counted = [t for t in last if t["prompt_tokens"] and t["cached_tokens"] is not None]
    return {
        "turns": len(last),
        "stopped": len(last) - len(ended),
        "success_rate": _share(sum(t["outcome"] == "ok" for t in ended), len(ended)),
        "ttft_ms_p50": _percentile(waits, 50),
        "ttft_ms_p95": _percentile(waits, 95),
        "errors": dict(Counter(t["error_kind"] for t in ended if t["error_kind"]).most_common()),
        "cached_share": _share(sum(t["cached_tokens"] for t in counted), sum(t["prompt_tokens"] for t in counted)),
        "empty_answer_rate": _share(sum(t["empty_answer"] for t in ended), len(ended)),
    }


def log_helper(connection: InferenceConnection, *, task: str, model: str, status: str, seconds: float,
               usage: Usage | None = None, empty_after_reasoning: bool = False, tries: int = 1, thinking_off: str = "") -> None:
    """One line for a helper job, such as memory extraction. ``thinking_off``: the switch its last try was sent with."""
    usage = usage or Usage(None, None)
    logger.info(
        "[Inference] helper task=%s connection=%s model=%s status=%s seconds=%.1f tries=%d thinking_off=%s prompt_tokens=%s completion_tokens=%s "
        "reasoning_tokens=%s cached_tokens=%s empty_after_reasoning=%s",
        task, connection.id, model_name(model) or None, status, seconds, tries, thinking_off or None, usage.prompt_tokens, usage.completion_tokens,
        usage.reasoning_tokens, usage.cached_tokens, empty_after_reasoning,
    )


def _finish(reason: str | None) -> str | None:
    return reason if not reason or reason in _FINISHES else "other"


def _ms(at: float | None, since: float) -> int | None:
    return None if at is None else max(0, round((at - since) * 1000))


def _share(part: float, whole: float) -> float | None:
    return round(part / whole, 3) if whole else None


def _percentile(values: list[int], percent: int) -> int | None:
    """The smallest value that so many percent of the values don't exceed. ``values`` are sorted."""
    return values[math.ceil(len(values) * percent / 100) - 1] if values else None
