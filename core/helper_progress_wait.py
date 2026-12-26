"""Wait for a long helper job while it makes progress (S62, D148).

``LLMWorker.generate`` waits 120 s for a helper job and then returns an empty
string, while the engine goes on writing the text it dropped (V223, V231).
Deep research's synthesis can take longer than that on a slower machine or with
a larger model, so it waits by this rule instead: for as long as the job makes
progress, with no fixed limit.

The job reports its progress in a shared dict (written by the engine thread,
read here). Its ``phase`` moves through:

* missing: still queued behind other engine jobs;
* ``"reading"``: the engine started the job and is reading the prompt;
* ``"thinking"`` (S63): the model reasons; its tokens arrive (``tokens``,
  ``last_token_at``) but add no text;
* ``"rereading"`` (S63): the reasoning was closed early, and the model reads the
  prompt and its reasoning again before answering;
* ``"writing"``: tokens are arriving (``tokens``, ``text``, ``last_token_at``);
* ``"checking"``: the stream ended and output validation runs, which may
  retry without streaming.

The wait gives up only when no new token arrives for ``stall_after_s`` once
the model is thinking or writing, when any other phase (queued, reading,
rereading, checking) lasts longer than ``quiet_phase_s``, or when
``should_stop`` says the user stopped the work. Everything else keeps waiting.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

# D148: 5 minutes without a new token once writing has begun; 15 minutes for a
# phase that produces no tokens (queued, reading a long prompt on a slow CPU,
# a validation retry).
STALL_AFTER_WRITING_S = 300.0
QUIET_PHASE_S = 900.0
POLL_S = 0.25

# Phases whose tokens are progress: a gap without one is a stall (S63: reasoning counts).
TOKEN_PHASES = frozenset({"thinking", "writing"})

# The job's outcome, as the caller reports it (``HelperCallResult.status``).
STATUS_OK = "ok"
STATUS_CUT_OFF = "cut_off"  # writing stalled; the text written so far is kept
STATUS_STALLED = "stalled"  # writing stalled before any visible text
STATUS_NO_FIRST_TOKEN = "no_first_token"  # queued, reading or checking for too long
STATUS_EMPTY = "empty"  # the job finished with no text
STATUS_CANCELLED = "cancelled"  # the engine cancelled the job (another request)
STATUS_FAILED = "failed"  # the call raised
STATUS_ENGINE_SWITCHED = "engine_switched"  # begun on the built-in engine, and the user switched to a server (CD52)
STATUS_STOPPED = "stopped"  # the user stopped the work

# Outcomes that leave the report without findings.
NO_FINDINGS_STATUSES = frozenset(
    {
        STATUS_STALLED,
        STATUS_NO_FIRST_TOKEN,
        STATUS_EMPTY,
        STATUS_CANCELLED,
        STATUS_FAILED,
        STATUS_ENGINE_SWITCHED,
    }
)

# What ``wait_for_helper_job`` returns.
WAIT_DONE = "done"
WAIT_STOPPED = "stopped"
WAIT_STALLED = "stalled"
WAIT_NO_FIRST_TOKEN = "no_first_token"


@dataclass(frozen=True)
class HelperCallResult:
    """A helper call's text and how it ended.

    S63: ``reasoning`` is the call's reasoning when it reasoned (``text``, ``seconds``,
    ``tokens``, ``cut_short``), shown folded above the report and never part of its text;
    ``reasoning_skipped`` says why a call asked to reason did not (``"model"``,
    ``"context"``, ``"external"``).
    """

    text: str
    status: str
    seconds: float = 0.0
    tokens: int = 0
    reasoning: dict | None = None
    reasoning_skipped: str = ""


@dataclass(frozen=True)
class HelperProgress:
    """A snapshot for the UI: the job's phase, time since it started, words so far."""

    phase: str
    elapsed_s: float
    words: int
    tokens: int


def new_progress(*, enqueued_at: float | None = None) -> dict:
    """The shared progress dict for one job (the engine fills in the rest)."""
    return {"enqueued_at": time.monotonic() if enqueued_at is None else enqueued_at}


def _snapshot(progress: dict, now: float) -> HelperProgress:
    phase = str(progress.get("phase") or "queued")
    started = progress.get("started_at")
    elapsed = max(0.0, now - float(started)) if started is not None else 0.0
    text = str(progress.get("text") or "")
    return HelperProgress(
        phase=phase,
        elapsed_s=elapsed,
        words=len(text.split()),
        tokens=int(progress.get("tokens") or 0),
    )


def wait_for_helper_job(
    done_event: threading.Event,
    progress: dict,
    *,
    should_stop: Callable[[], bool] | None = None,
    on_progress: Callable[[HelperProgress], None] | None = None,
    stall_after_s: float = STALL_AFTER_WRITING_S,
    quiet_phase_s: float = QUIET_PHASE_S,
    poll_s: float = POLL_S,
    clock: Callable[[], float] = time.monotonic,
) -> str:
    """Wait for the job by the progress rule; return one of the ``WAIT_*`` values."""
    phase_seen = None
    phase_since = float(progress.get("enqueued_at") or clock())
    while True:
        if done_event.wait(poll_s):
            return WAIT_DONE
        if should_stop is not None and should_stop():
            return WAIT_STOPPED
        now = clock()
        phase = progress.get("phase")
        if phase != phase_seen:
            # A phase's clock starts when the wait sees it change: the engine thread writes the
            # phase and its timestamps one key at a time, so a timestamp read here can be the
            # previous phase's (a false stall at the first token after a long prompt read).
            phase_seen = phase
            phase_since = now if phase else phase_since
        if on_progress is not None:
            try:
                on_progress(_snapshot(progress, now))
            except Exception:
                pass
        if phase in TOKEN_PHASES:
            last = max(float(progress.get("last_token_at") or 0.0), phase_since)
            if now - last > stall_after_s:
                return WAIT_STALLED
        elif now - phase_since > quiet_phase_s:
            return WAIT_NO_FIRST_TOKEN


def format_elapsed(seconds: float) -> str:
    """``45 s``, ``1 min 20 s``, ``12 min``: the panel's time."""
    s = int(max(0, round(seconds)))
    if s < 60:
        return f"{s} s"
    m, s = divmod(s, 60)
    return f"{m} min {s} s" if s else f"{m} min"
