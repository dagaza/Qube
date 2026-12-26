"""U3a, U3d, U3b and U3c: the turn's snapshot of the user's instructions, and the prompt it reaches (docs/user_instructions_plan.md §5.5, §5.8).

The worker reads the active profile once, next to the preference policy, and every part of the turn uses that snapshot:
the block in the prompt, the governed dimensions in ``build_prompt_blocks`` and in the turn's ``ReplyShapePolicy``.
``@diagnostics`` turns go without it. While a profile is active, the "User prefs" hint carries only what the user set
(U3d, UD17); web queries keep the inferred units (UD5). The budget counts the block, and a turn whose window can't hold
it goes without it, exactly as a turn with no profile (U3b, UD57). Each turn's routing-debug record says whether the
profile applied, and why not, without its text or name; routing_debug.log gets the final record (U3c, UD9, UD19, UV97).
With no profile, nothing changes. The worker turns run on Phase 2's bench (UD58),
with a stub engine. The texts are made up.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import sys
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import workers.llm_worker as llm_worker  # noqa: E402
from core.composer_attachments import ComposerAttachment  # noqa: E402
from core.database import DatabaseManager  # noqa: E402
from core.harmony_reply_guidance import harmony_reply_guidance_for_policy, harmony_reply_guidance_parts  # noqa: E402
from core.inference.errors import Failure, RequestFailed  # noqa: E402
from core.knowledge.types import WebRetrievalOutcome  # noqa: E402
from core.llm_execution_contract import PrimaryEngineTask, check_task_prompt_policy  # noqa: E402
from core.memory_filters import PREFERENCE_APPLICATION_SUFFIX  # noqa: E402
from core.prompt_tiers import Dimension, split_governed  # noqa: E402
from core.reply_shape_policy import resolve_reply_shape_policy  # noqa: E402
from core.turn_context import resolve_turn_context  # noqa: E402
from core.turn_diagnostics_bundle import build_turn_diagnostics_bundle  # noqa: E402
from core.turn_diagnostics_prompts import _INSTRUCTIONS_FIELDS_SECTION, diagnostics_system_addendum  # noqa: E402
from core.user_instructions import store as store_module  # noqa: E402
from core.user_instructions.governs import governed_dimensions  # noqa: E402
from core.user_instructions.prompt import (  # noqa: E402
    prompt_chars,
    prompt_tokens,
    render_instructions_text,
    resolve_turn_instructions,
)
from core.user_instructions.store import InstructionStore  # noqa: E402
from core.user_instructions.types import InstructionLayer, TurnInstructions  # noqa: E402
from core.user_profile import UserProfileStore  # noqa: E402
from rag.store import DocumentStore  # noqa: E402
from tools.eval_instructions.runner import Bench, StubEngine  # noqa: E402

BODY = "Reply in British English.\nKeep every answer under 120 words.\nUse bullet points for steps."
OTHER_BODY = "Write every reply as a short poem about the sea."
QUESTION = "How do I repot a fern?"
SYSTEM_FRAME = "=== USER INSTRUCTIONS ==="
MESSAGE_FRAME = "[USER INSTRUCTIONS]"


def _store(folder: Path, body: str | None = BODY) -> InstructionStore:
    """A store of its own, with one profile active (or none, for ``body=None``)."""
    store = InstructionStore(folder / "instruction_profiles.json")
    if body is not None:
        profile = store.create_profile("Garden helper", body)
        store.set_active(profile.id)
    return store


# ------------------------------------------------------------------ the snapshot


def test_with_no_profile_the_snapshot_is_empty(tmp_path: Path) -> None:
    snapshot = resolve_turn_instructions(store=_store(tmp_path, body=None))
    assert snapshot == TurnInstructions(skipped_reason="none_active")
    assert not snapshot.active


def test_a_blank_profile_counts_as_none(tmp_path: Path) -> None:
    store = _store(tmp_path, body=None)
    store.set_active(store.create_profile("Empty", " \n\t").id)
    assert resolve_turn_instructions(store=store) == TurnInstructions(skipped_reason="none_active")


def test_an_active_profile_gives_its_block_and_what_it_governs(tmp_path: Path) -> None:
    store = _store(tmp_path)
    profile_id = store.active_profile_id
    snapshot = resolve_turn_instructions(store=store)
    layer = InstructionLayer("user", BODY, profile_id)
    block = render_instructions_text([layer])
    assert snapshot.active
    assert snapshot.layers == (layer,)
    assert snapshot.block == block
    assert snapshot.block_chars == len(block)
    assert snapshot.hash8 == hashlib.sha256(block.encode("utf-8")).hexdigest()[:8]
    assert snapshot.governs == governed_dimensions(BODY) == frozenset({Dimension.LENGTH, Dimension.FORMAT})
    assert snapshot.skipped_reason == ""


def test_an_excluded_turn_goes_without_the_profile(tmp_path: Path) -> None:
    snapshot = resolve_turn_instructions(excluded_reason="diagnostics", store=_store(tmp_path))
    assert snapshot == TurnInstructions(skipped_reason="diagnostics")
    # With nothing active there is nothing to leave out.
    assert resolve_turn_instructions(excluded_reason="diagnostics", store=_store(tmp_path / "none", body=None)) == (
        TurnInstructions(skipped_reason="none_active")
    )


def test_the_snapshot_keeps_its_text_when_the_profile_changes(tmp_path: Path) -> None:
    store = _store(tmp_path)
    snapshot = resolve_turn_instructions(store=store)
    store.update_body(store.active_profile_id, OTHER_BODY)
    assert BODY.splitlines()[0] in snapshot.block
    assert OTHER_BODY not in snapshot.block
    assert OTHER_BODY in resolve_turn_instructions(store=store).block


def test_a_later_stage_can_leave_the_block_out(tmp_path: Path) -> None:
    # U3b (UD57) replaces the snapshot when the window can't hold the block; the snapshot itself stays frozen.
    snapshot = resolve_turn_instructions(store=_store(tmp_path))
    skipped = replace(snapshot, block="", block_chars=0, governs=frozenset(), skipped_reason="window")
    assert not skipped.active
    with pytest.raises(AttributeError):
        snapshot.block = ""  # type: ignore[misc]


# ------------------------------------------------------------------ the turn context


def test_the_governed_set_reaches_the_reply_shape_policy() -> None:
    governs = frozenset({Dimension.LENGTH})
    assert resolve_reply_shape_policy(execution_route="NONE", user_query=QUESTION).governed_dimensions == frozenset()
    policy = resolve_reply_shape_policy(execution_route="NONE", user_query=QUESTION, governed_dimensions=governs)
    assert policy.governed_dimensions == governs
    context = resolve_turn_context(execution_route="NONE", user_query=QUESTION, governed_dimensions=governs)
    assert context.reply_shape.governed_dimensions == governs
    # Nothing else in the policy depends on it.
    assert replace(policy, governed_dimensions=frozenset()) == resolve_reply_shape_policy(
        execution_route="NONE", user_query=QUESTION
    )


# ------------------------------------------------------------------ the worker's turn

_DIM = 8


class _Embedder:
    vector_dim = expected_vector_dim = _DIM
    active_mode_id = None

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.tile(np.eye(1, _DIM, dtype=np.float32), (len(texts), 1))

    embed_queries = embed

    def embed_query(self, _text: str) -> np.ndarray:
        return np.eye(1, _DIM, dtype=np.float32)[0]


_BENCHES: dict[str, Bench] = {}


@pytest.fixture
def bench_for(_qube_app, tmp_path_factory):
    def make(kind: str) -> Bench:
        if kind not in _BENCHES:
            folder = tmp_path_factory.mktemp(f"u3a_{kind}")
            store = DocumentStore(folder / "lance", expected_vector_dim=_DIM, quiet=True)
            _BENCHES[kind] = Bench(StubEngine(kind), embedder=_Embedder(), store=store,
                                   db=DatabaseManager(str(folder / "chats.db")), prompt_date=None)
        return _BENCHES[kind]

    return make


def _turn(bench: Bench, store: InstructionStore, question: str = QUESTION, *, history: tuple[tuple[str, str], ...] = (),
          attachments: list | None = None, during_the_turn=None) -> dict:
    """One worker turn with ``store`` as the app's store. Returns the prompt's arguments, the policy and the request."""
    session = bench.db.create_session(title="u3a")
    for n, (role, content) in enumerate(history):
        bench.db.add_message(session, role, content, timestamp=f"2026-01-15 10:00:{n:02d}")
    seen: dict = {}
    real_blocks = llm_worker.build_prompt_blocks
    real_skills = llm_worker.build_skill_context

    def blocks(**arguments):
        seen["blocks"] = arguments
        seen["built"] = real_blocks(**arguments)
        return seen["built"]

    def skills(**arguments):
        # Between the snapshot and the prompt: a profile edited now must wait for the next turn.
        if during_the_turn is not None:
            during_the_turn()
        return real_skills(**arguments)

    before = len(bench.engine.requests)
    with (
        patch.object(store_module, "_store", store),
        patch.object(llm_worker, "build_prompt_blocks", blocks),
        patch.object(llm_worker, "build_skill_context", skills),
    ):
        bench.worker.generate_response(question, session, attachments=attachments)
    assert len(bench.engine.requests) == before + 1, "the turn didn't reach the engine"
    request = bench.engine.requests[-1]
    return {"blocks": seen["blocks"], "built": seen["built"], "messages": request["messages"],
            "policy": request["reply_shape_policy"], "snapshot": bench.worker._turn_instructions, "session": session,
            "record": bench.worker.routing_debug_buffer.latest()}


def _contents(messages: list[dict], role: str) -> list[str]:
    return [str(m.get("content") or "") for m in messages if m.get("role") == role]


def _assert_block_in_system(messages: list[dict]) -> None:
    (system,) = _contents(messages, "system")
    assert SYSTEM_FRAME in system and all(line in system for line in BODY.splitlines())
    assert not any(MESSAGE_FRAME in text for text in _contents(messages, "user"))


def _assert_block_before_the_question(messages: list[dict]) -> None:
    *_, last = _contents(messages, "user")
    assert last.startswith(MESSAGE_FRAME) and all(line in last for line in BODY.splitlines())
    assert last.rstrip().endswith(QUESTION)
    assert not any(SYSTEM_FRAME in text for text in _contents(messages, "system"))
    assert not any(MESSAGE_FRAME in text for text in _contents(messages, "user")[:-1])


HISTORY = (("user", "Which ferns like shade?"), ("assistant", "Most ferns, such as the lady fern, prefer shade."))


@pytest.mark.parametrize(
    ("kind", "history", "where"),
    [
        ("system_ok", (), "system"),
        ("short_system", (), "system"),
        ("harmony", (), "system"),
        ("flatten_user", (), "question"),
        ("system_ok", HISTORY, "question"),  # UD48: once there are earlier replies
        ("short_system", HISTORY, "question"),
        ("flatten_user", HISTORY, "question"),
        ("harmony", HISTORY, "system"),  # UD53: gpt-oss keeps it in the system message
    ],
)
def test_the_block_reaches_the_messages(bench_for, tmp_path: Path, kind: str, history, where: str) -> None:
    store = _store(tmp_path)
    turn = _turn(bench_for(kind), store, history=history)
    snapshot = turn["snapshot"]
    assert snapshot == resolve_turn_instructions(store=store)
    assert turn["blocks"]["user_instructions"] == snapshot.block
    assert turn["blocks"]["governed_dimensions"] == snapshot.governs == governed_dimensions(BODY)
    if where == "system":
        _assert_block_in_system(turn["messages"])
    else:
        _assert_block_before_the_question(turn["messages"])
    # The prompt contract's check finds nothing out of place.
    rendered = json.dumps(turn["messages"], ensure_ascii=False)
    assert check_task_prompt_policy(task=PrimaryEngineTask.chat, rendered_prompt=rendered) == []


@pytest.mark.parametrize("kind", ["system_ok", "short_system", "flatten_user", "harmony"])
def test_no_block_without_a_profile(bench_for, tmp_path: Path, kind: str) -> None:
    turn = _turn(bench_for(kind), _store(tmp_path, body=None))
    assert turn["snapshot"] == TurnInstructions(skipped_reason="none_active")
    assert turn["blocks"]["user_instructions"] == ""
    assert turn["blocks"]["governed_dimensions"] == frozenset()
    assert turn["policy"].governed_dimensions == frozenset()
    text = json.dumps(turn["messages"], ensure_ascii=False)
    assert "USER INSTRUCTIONS" not in text and "standing instructions" not in text


def test_no_block_on_diagnostics(bench_for, tmp_path: Path) -> None:
    diagnostics = ComposerAttachment(kind="tool", id="diagnostics", label="Under the hood")
    turn = _turn(bench_for("system_ok"), _store(tmp_path), "Why was the last reply short?", attachments=[diagnostics])
    assert turn["blocks"]["composer_diagnostics_attached"] is True
    assert turn["snapshot"] == TurnInstructions(skipped_reason="diagnostics")
    assert turn["blocks"]["user_instructions"] == ""
    assert turn["blocks"]["governed_dimensions"] == frozenset()
    assert "USER INSTRUCTIONS" not in json.dumps(turn["messages"], ensure_ascii=False)


@pytest.mark.parametrize("kind", ["system_ok", "harmony"])
def test_the_governed_set_reaches_the_prompt_and_the_policy(bench_for, tmp_path: Path, kind: str) -> None:
    turn = _turn(bench_for(kind), _store(tmp_path))
    governs = governed_dimensions(BODY)
    assert turn["blocks"]["governed_dimensions"] == governs
    assert turn["policy"].governed_dimensions == governs
    # gpt-oss's guidance, merged by the engine from this policy, leaves out what the profile governs.
    _kept, dropped = split_governed(harmony_reply_guidance_parts(turn["policy"]), governs)
    assert dropped
    guidance = harmony_reply_guidance_for_policy(turn["policy"])
    assert all(part.text.strip() not in guidance for part in dropped if part.text.strip())


def test_a_profile_changed_during_the_turn_waits_for_the_next_turn(bench_for, tmp_path: Path) -> None:
    bench, store = bench_for("system_ok"), _store(tmp_path)
    turn = _turn(bench, store, during_the_turn=lambda: store.update_body(store.active_profile_id, OTHER_BODY))
    (system,) = _contents(turn["messages"], "system")
    assert BODY.splitlines()[0] in system and OTHER_BODY not in system
    assert turn["blocks"]["governed_dimensions"] == governed_dimensions(BODY)
    following = _turn(bench, store, "And how often should I water it?")
    (system,) = _contents(following["messages"], "system")
    assert OTHER_BODY in system and BODY.splitlines()[0] not in system


def test_the_external_engine_gets_the_same_block(bench_for, tmp_path: Path) -> None:
    bench, store = bench_for("system_ok"), _store(tmp_path)
    sent: list[dict] = []

    def stream_chat(_connection, payload, **_options):
        sent.append(payload)
        raise RequestFailed(Failure("Unreachable", "no server in this test"))

    session = bench.db.create_session(title="u3a external")
    with patch("core.inference.connections.is_port_open", return_value=False):  # not this computer's own servers
        bench.worker.set_engine_mode("external")
    try:
        client = SimpleNamespace(stream_chat=stream_chat, sign_in=lambda _connection: None, may_ask=lambda _connection: None)  # and nothing else: no test asks a real server
        with patch.object(store_module, "_store", store), patch.object(llm_worker, "inference_client", client):
            bench.worker.generate_response(QUESTION, session)
    finally:
        bench.worker.set_engine_mode("internal")
    assert len(sent) == 1
    _assert_block_in_system(sent[0]["messages"])


# ------------------------------------------------------------------ U3d: the "User prefs" hint (UD17)


@contextmanager
def _preferences(folder: Path, *, units: str | None = None):
    """Inferred units and verbosity, as inference writes them, and ``units`` set in Settings (or not)."""
    profile = UserProfileStore(path=str(folder / "user_profile.json"))
    profile.set_inferred("units", "metric", confidence=0.9)
    profile.set_inferred("verbosity", "concise", confidence=0.9)
    with (
        patch("core.preference_policy.get_user_profile_store", return_value=profile),
        patch("core.preference_policy.get_profile_units", return_value=units),
        patch("core.preference_policy.get_profile_locale", return_value=None),
        patch("core.preference_policy.get_profile_display_name", return_value=None),
        patch("core.preference_policy.get_profile_verbosity", return_value=None),
    ):
        yield


def test_without_a_profile_the_hint_keeps_inferred_values(bench_for, tmp_path: Path) -> None:
    with _preferences(tmp_path):
        turn = _turn(bench_for("system_ok"), _store(tmp_path, body=None))
    assert turn["blocks"]["preference_context"] == "User prefs: metric units, concise tone. Apply silently."
    assert turn["blocks"]["apply_preference_suffix"] is True
    (system,) = _contents(turn["messages"], "system")
    assert "User prefs: metric units, concise tone." in system and PREFERENCE_APPLICATION_SUFFIX.strip() in system


def test_with_a_profile_inferred_values_leave_the_hint(bench_for, tmp_path: Path) -> None:
    with _preferences(tmp_path):
        turn = _turn(bench_for("system_ok"), _store(tmp_path))
    assert turn["blocks"]["preference_context"] == ""
    assert turn["blocks"]["apply_preference_suffix"] is False
    (system,) = _contents(turn["messages"], "system")
    assert "User prefs" not in system and PREFERENCE_APPLICATION_SUFFIX.strip() not in system
    assert SYSTEM_FRAME in system


def test_with_a_profile_values_set_in_settings_stay(bench_for, tmp_path: Path) -> None:
    with _preferences(tmp_path, units="imperial"):
        turn = _turn(bench_for("system_ok"), _store(tmp_path))
    assert turn["blocks"]["preference_context"] == "User prefs: imperial units. Apply silently."
    assert turn["blocks"]["apply_preference_suffix"] is True


@pytest.mark.parametrize("body", [BODY, None], ids=["profile", "no_profile"])
def test_web_weather_queries_keep_the_inferred_units(bench_for, tmp_path: Path, body: str | None) -> None:
    # UD5: a profile never changes the web query; units inferred from earlier chats still shape it.
    bench, sent = bench_for("system_ok"), []
    outcome = WebRetrievalOutcome(web_results=None, web_results_raw_for_audit=[], web_results_kept_for_audit=None,
                                  relevance_diag={}, skip_enrichment=True, bundle=None, latency_ms=0.0)

    def web(**arguments):
        sent.append(arguments["query"])
        return outcome

    bench.worker.set_sticky_knowledge_tool("internet")
    try:
        with (
            _preferences(tmp_path),
            patch.object(llm_worker, "run_web_retrieval", web),
            patch.object(bench.worker, "mcp_internet_enabled", True),
        ):
            _turn(bench, _store(tmp_path, body=body), "What's the weather in Leeds tomorrow?")
    finally:
        bench.worker.set_sticky_knowledge_tool(None)
    assert len(sent) == 1
    assert sent[0].endswith("celsius km/h metric")


# ------------------------------------------------------------------ U3b: the budget (UD57)

LONG_BODY = ("Answer in plain English and keep it short. " * 60)[:2000]
SOURCED_QUESTION = "What's the latest advice on repotting ferns?"


@contextmanager
def _window(bench: Bench, n_ctx: int, *, sources: bool):
    """The turn on an ``n_ctx``-token window; with ``sources``, a web search that finds one made-up page.

    Yields the turn's decision, with its budget traces, once the turn has run."""
    outcome = WebRetrievalOutcome(
        web_results=[{"title": "Repotting ferns", "url": "https://example.org/ferns",
                      "snippet": "Repot ferns in spring, one pot size up, with peat-free compost."}],
        web_results_raw_for_audit=[], web_results_kept_for_audit=None, relevance_diag={}, skip_enrichment=True,
        bundle=None, latency_ms=0.0)
    seen: dict = {}
    real_snapshot = llm_worker.build_retrieval_outcome_snapshot

    def snapshot(**arguments):
        seen["decision"] = arguments["decision"]
        return real_snapshot(**arguments)

    with ExitStack() as stack:
        stack.enter_context(patch.object(bench.worker, "_active_context_window", lambda: n_ctx))
        stack.enter_context(patch.object(llm_worker, "build_retrieval_outcome_snapshot", snapshot))
        if sources:
            bench.worker.set_sticky_knowledge_tool("internet")
            stack.callback(bench.worker.set_sticky_knowledge_tool, None)
            stack.enter_context(patch.object(llm_worker, "run_web_retrieval", lambda **_arguments: outcome))
            stack.enter_context(patch.object(bench.worker, "mcp_internet_enabled", True))
        yield seen


def test_a_window_too_small_leaves_the_profile_out(bench_for, tmp_path: Path) -> None:
    # 2,048 tokens with sources: a 2,000-character profile doesn't fit, with or without the skills reserve (UV96).
    bench = bench_for("system_ok")
    with _preferences(tmp_path), _window(bench, 2048, sources=True) as seen:
        turn = _turn(bench, _store(tmp_path / "long", body=LONG_BODY), SOURCED_QUESTION)
    with _preferences(tmp_path), _window(bench, 2048, sources=True) as seen_without:
        without = _turn(bench, _store(tmp_path / "none", body=None), SOURCED_QUESTION)
    block = render_instructions_text([InstructionLayer("user", LONG_BODY)])
    snapshot = turn["snapshot"]
    assert turn["blocks"]["has_retrieval_sources"] is True
    assert (snapshot.active, snapshot.block, snapshot.governs, snapshot.skipped_reason) == (False, "", frozenset(), "window")
    assert (snapshot.block_chars, snapshot.hash8) == (len(block), hashlib.sha256(block.encode("utf-8")).hexdigest()[:8])
    # Exactly a turn with no profile: no block, Qube's soft hints and the inferred "User prefs" back.
    assert turn["messages"] == without["messages"]
    assert turn["policy"] == without["policy"]
    for name in ("user_instructions", "governed_dimensions", "preference_context", "apply_preference_suffix"):
        assert turn["blocks"][name] == without["blocks"][name], name
    for decision in (seen["decision"], seen_without["decision"]):
        for trace in ("history_window", "retrieval_budget"):
            assert (decision[trace]["instructions_chars"], decision[trace]["instructions_tokens"]) == (0, 0)


@pytest.mark.parametrize(
    ("n_ctx", "body", "sources"),
    [(2048, LONG_BODY, False), (2048, BODY, True), (4096, LONG_BODY, True)],
    ids=["2048_plain_long", "2048_sources_short", "4096_sources_long"],
)
def test_a_window_that_holds_the_profile_keeps_it(bench_for, tmp_path: Path, n_ctx: int, body: str, sources: bool) -> None:
    bench, store = bench_for("system_ok"), _store(tmp_path, body=body)
    with _window(bench, n_ctx, sources=sources) as seen:
        turn = _turn(bench, store, SOURCED_QUESTION if sources else QUESTION)
    snapshot = turn["snapshot"]
    assert snapshot == resolve_turn_instructions(store=store)
    assert turn["blocks"]["has_retrieval_sources"] is sources
    assert turn["blocks"]["user_instructions"] == snapshot.block
    (system,) = _contents(turn["messages"], "system")
    assert SYSTEM_FRAME in system
    # The budget counted the block, frame included: in tokens, by the estimate here (the stub engine has no model).
    for trace in ("history_window", "retrieval_budget"):
        assert seen["decision"][trace]["instructions_chars"] == prompt_chars(snapshot.block)
        assert seen["decision"][trace]["instructions_tokens"] == prompt_tokens(snapshot.block)


# A made-up profile in another script (U3e, UV101).
GREEK_BODY = ("Απάντα στα ελληνικά, με σύντομες και καθαρές προτάσεις. Εξήγησε κάθε όρο με απλά λόγια. " * 30)[:2000]


def _byte_fallback(text: str) -> int:
    """A tokenizer with no pieces for the script: ASCII at 4 characters a token, every other character two."""
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    return -(-(len(text) - non_ascii) // 4) + 2 * non_ascii


def test_the_models_count_decides_whether_the_profile_fits(bench_for, tmp_path: Path) -> None:
    # 4,096 tokens, no sources. The estimate counts the Greek block 1,804 tokens and keeps it; a model whose tokenizer
    # counts it 3,419 can't hold it, so that turn goes without it, exactly as a turn with no profile.
    bench = bench_for("system_ok")
    dense = patch.object(llm_worker, "_turn_token_counter", lambda _worker: _byte_fallback)
    with _window(bench, 4096, sources=False) as seen_kept:
        kept = _turn(bench, _store(tmp_path / "estimate", body=GREEK_BODY))
    with _window(bench, 4096, sources=False) as seen_left, dense:
        left = _turn(bench, _store(tmp_path / "model", body=GREEK_BODY))
    with _window(bench, 4096, sources=False), dense:
        without = _turn(bench, _store(tmp_path / "none", body=None))
    block = render_instructions_text([InstructionLayer("user", GREEK_BODY)])
    assert (prompt_tokens(block), prompt_tokens(block, _byte_fallback)) == (1804, 3419)
    assert kept["snapshot"].active and kept["blocks"]["user_instructions"] == block
    assert seen_kept["decision"]["history_window"]["instructions_tokens"] == 1804
    assert (left["snapshot"].active, left["snapshot"].skipped_reason) == (False, "window")
    assert left["messages"] == without["messages"]
    assert seen_left["decision"]["history_window"]["instructions_tokens"] == 0


# ------------------------------------------------------------------ U3c: telemetry (UD9, UD19, §5.9)


def test_the_snapshot_says_what_applied_without_text_or_name(tmp_path: Path) -> None:
    store = _store(tmp_path)
    snapshot = resolve_turn_instructions(store=store)
    fields = snapshot.trace_fields(soft_hints_dropped=("align.soft_length",))
    assert fields == {
        "instructions_active": True,
        "instructions_profile_id": store.active_profile_id,
        "instructions_chars": len(BODY),  # the body, as the editor counts it (UD9)
        "instructions_hash8": snapshot.hash8,
        "instructions_governs": ["format", "length"],
        "soft_hints_dropped": ["align.soft_length"],
        "instructions_skipped_reason": "",
    }
    json.dumps(fields)
    assert resolve_turn_instructions(store=_store(tmp_path / "none", body=None)).trace_fields() == {
        "instructions_active": False, "instructions_profile_id": None, "instructions_chars": 0, "instructions_hash8": "",
        "instructions_governs": [], "soft_hints_dropped": [], "instructions_skipped_reason": "none_active",
    }
    excluded = resolve_turn_instructions(excluded_reason="diagnostics", store=store).trace_fields()
    assert (excluded["instructions_active"], excluded["instructions_profile_id"], excluded["instructions_skipped_reason"]) == (
        False, None, "diagnostics")
    # Left out for the window: what it was stays known, nothing was governed or dropped.
    assert snapshot.left_out("window").trace_fields() == {
        **fields, "instructions_active": False, "instructions_governs": [], "soft_hints_dropped": [],
        "instructions_skipped_reason": "window",
    }


@pytest.mark.parametrize("body", [BODY, None], ids=["profile", "no_profile"])
def test_each_turn_records_whether_the_profile_applied(bench_for, tmp_path: Path, body: str | None) -> None:
    turn = _turn(bench_for("system_ok"), _store(tmp_path, body=body))
    fields = turn["record"].trace["instructions"]
    assert fields == turn["snapshot"].trace_fields(soft_hints_dropped=turn["built"].dropped_soft)
    assert turn["record"].decision["instructions_active"] is (body is not None)
    if body is None:
        assert (fields["soft_hints_dropped"], fields["instructions_skipped_reason"]) == ([], "none_active")
    else:
        assert fields["soft_hints_dropped"] and fields["instructions_governs"] == ["format", "length"]


def test_a_left_out_turn_records_why(bench_for, tmp_path: Path) -> None:
    bench = bench_for("system_ok")
    with _window(bench, 2048, sources=True):
        turn = _turn(bench, _store(tmp_path, body=LONG_BODY), SOURCED_QUESTION)
    fields = turn["record"].trace["instructions"]
    assert (fields["instructions_active"], fields["instructions_skipped_reason"]) == (False, "window")
    assert (fields["instructions_chars"], fields["instructions_governs"], fields["soft_hints_dropped"]) == (len(LONG_BODY), [], [])


def test_diagnostics_show_the_fields(bench_for, tmp_path: Path) -> None:
    bench = bench_for("system_ok")
    turn = _turn(bench, _store(tmp_path))
    bundle = build_turn_diagnostics_bundle(bench.db, session_id=turn["session"],
                                           routing_debug_buffer=bench.worker.routing_debug_buffer)
    routing = bundle["orchestration"]["routing"]
    assert routing["source"] == "message_forensics"  # the copy stored with the reply
    assert routing["record"]["instructions"] == turn["record"].trace["instructions"]


@contextmanager
def _routing_log(*, verbose: bool = False):
    """routing_debug.log switched on; yields the lines the turn writes, as JSON."""
    lines: list[dict] = []

    class Catch(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            lines.append(json.loads(record.getMessage()))

    sink, handler = logging.getLogger("Qube.RoutingDebug"), Catch()
    level = sink.level
    sink.addHandler(handler)
    sink.setLevel(logging.INFO)
    try:
        with patch.dict(os.environ, {"QUBE_ROUTING_DEBUG_LOG": "1", "QUBE_ROUTING_DEBUG_LOG_VERBOSE": "1" if verbose else "0"}):
            yield lines
    finally:
        sink.removeHandler(handler)
        sink.setLevel(level)


def test_the_log_gets_one_line_per_turn_with_the_final_record(bench_for, tmp_path: Path) -> None:
    # UV97: the line used to be the record as it was at the retrieval-outcome merge, before the skills, the budget and
    # the prompt; the end-of-turn write was then skipped.
    bench = bench_for("system_ok")
    with _routing_log(verbose=True) as lines:
        turn = _turn(bench, _store(tmp_path))
    assert [line["turn_id"] for line in lines] == [turn["record"].turn_id]
    (line,) = lines
    assert line["instructions"] == turn["record"].trace["instructions"]
    assert line["instructions"]["soft_hints_dropped"]
    assert {"skills", "history_degeneration", "instructions"} <= set(line["trace"])


@pytest.mark.parametrize(("sources", "body"), [(False, BODY), (True, None)], ids=["plain_profile", "sources_no_profile"])
def test_every_copy_of_the_record_carries_the_budget(bench_for, tmp_path: Path, sources: bool, body: str | None) -> None:
    # U3f (UV98): the outcome was taken before the budget ran, so its two traces were always empty in the record, the
    # log line and the copy saved with the reply, which @diagnostics reads.
    bench = bench_for("system_ok")
    with _routing_log() as lines, _window(bench, 4096, sources=sources) as seen:
        turn = _turn(bench, _store(tmp_path, body=body), SOURCED_QUESTION if sources else QUESTION)
    decision = seen["decision"]
    traces = {key: decision[key] for key in ("retrieval_budget", "history_window")}
    assert traces["retrieval_budget"]["n_ctx"] == 4096 and traces["history_window"]["budget_tokens"] > 0
    assert (traces["retrieval_budget"]["used_chars"] > 0) is sources
    record = turn["record"]
    (line,) = lines
    bundle = build_turn_diagnostics_bundle(bench.db, session_id=turn["session"],
                                           routing_debug_buffer=bench.worker.routing_debug_buffer)
    routing = bundle["orchestration"]["routing"]
    assert routing["source"] == "message_forensics"
    for copy_of_it in (record.trace["retrieval_outcome"], record.decision, line["retrieval_outcome"],
                       routing["record"]["retrieval_outcome"]):
        assert {key: copy_of_it[key] for key in traces} == traces
    # The rest of the outcome is the snapshot's, as before.
    assert record.trace["retrieval_outcome"]["execution_route_final"] == record.route


def _diagnostics_system(bench: Bench, session: str, store: InstructionStore) -> str:
    """The system message of an @diagnostics turn about the last reply of ``session``."""
    diagnostics = ComposerAttachment(kind="tool", id="diagnostics", label="Under the hood")
    with patch.object(store_module, "_store", store):
        bench.worker.generate_response("Why was the last reply short?", session, attachments=[diagnostics])
    (system,) = _contents(bench.engine.requests[-1]["messages"], "system")
    return system


def test_diagnostics_explains_the_fields_after_a_turn_with_a_profile(bench_for, tmp_path: Path) -> None:
    # U3f (UV99): models read soft_hints_dropped as hints that applied; the section says what each field means. With
    # no profile behind the explained turn, the text is the one every @diagnostics turn sent before (UD6).
    bench = bench_for("system_ok")
    with_profile, without = _store(tmp_path / "profile"), _store(tmp_path / "none", body=None)
    turn = _turn(bench, with_profile)
    system = _diagnostics_system(bench, turn["session"], with_profile)
    assert diagnostics_system_addendum() in system and _INSTRUCTIONS_FIELDS_SECTION in system
    turn = _turn(bench, without)
    system = _diagnostics_system(bench, turn["session"], without)
    assert diagnostics_system_addendum() in system and _INSTRUCTIONS_FIELDS_SECTION not in system
    assert "soft_hints_dropped" not in system
    # A profile left out for the window is explained too.
    long = _store(tmp_path / "long", body=LONG_BODY)
    with _window(bench, 2048, sources=True):
        turn = _turn(bench, long, SOURCED_QUESTION)
    assert turn["snapshot"].skipped_reason == "window"
    assert _INSTRUCTIONS_FIELDS_SECTION in _diagnostics_system(bench, turn["session"], long)


def _broken(**_arguments):
    raise RuntimeError("a made-up failure")


def test_a_turn_that_fails_still_writes_its_line(bench_for, tmp_path: Path) -> None:
    bench = bench_for("system_ok")
    session = bench.db.create_session(title="u3c")
    before = len(bench.engine.requests)
    with (
        _routing_log() as lines,
        patch.object(store_module, "_store", _store(tmp_path)),
        patch.object(llm_worker, "build_prompt_blocks", _broken),
    ):
        bench.worker.generate_response(QUESTION, session)
    assert len(bench.engine.requests) == before  # the turn never reached the engine
    assert [line["turn_id"] for line in lines] == [bench.worker.routing_debug_buffer.latest().turn_id]


def test_a_turn_that_fails_before_its_record_writes_no_earlier_one(bench_for, tmp_path: Path) -> None:
    bench = bench_for("system_ok")
    with patch.dict(os.environ, {"QUBE_ROUTING_DEBUG_LOG": "0"}):
        _turn(bench, _store(tmp_path))  # an earlier turn, while the log was off: its record was never written
    session = bench.db.create_session(title="u3c")
    with _routing_log() as lines, patch.object(llm_worker, "resolve_turn_instructions", _broken):
        bench.worker.generate_response(QUESTION, session)
    assert lines == []


def test_no_record_holds_the_text_or_the_name(bench_for, tmp_path: Path) -> None:
    # The privacy guard (§5.9, UD9): a body and a name made of markers found nowhere else.
    body, name = "Sign every reply as Qzx7BodyMarker.\nKeep every answer short.", "Qzx7NameMarker"
    store = InstructionStore(tmp_path / "instruction_profiles.json")
    store.set_active(store.create_profile(name, body).id)
    bench = bench_for("system_ok")
    with _routing_log(verbose=True) as lines:
        turns = [_turn(bench, store), _turn(bench, store, history=HISTORY)]  # the system message, then the question
    assert all("Qzx7BodyMarker" in json.dumps(turn["messages"]) for turn in turns)  # the prompts did carry it
    assert len(lines) == 2 and all(line["instructions"]["instructions_active"] for line in lines)
    seen = [json.dumps(lines, default=str)]
    for turn in turns:
        seen.append(json.dumps(dataclasses.asdict(turn["record"]), default=str))
        seen.append(json.dumps(build_turn_diagnostics_bundle(
            bench.db, session_id=turn["session"], routing_debug_buffer=bench.worker.routing_debug_buffer), default=str))
        seen.extend(json.dumps(row, default=str) for row in bench.db.list_session_messages_raw(turn["session"]))
    everything = "\n".join(seen)
    assert "Qzx7BodyMarker" not in everything
    assert "Qzx7NameMarker" not in everything
