"""U3a and U3d: the turn's snapshot of the user's instructions, and the prompt it reaches (docs/user_instructions_plan.md §5.5, §5.8).

The worker reads the active profile once, next to the preference policy, and every part of the turn uses that snapshot:
the block in the prompt, the governed dimensions in ``build_prompt_blocks`` and in the turn's ``ReplyShapePolicy``.
``@diagnostics`` turns go without it. While a profile is active, the "User prefs" hint carries only what the user set
(U3d, UD17); web queries keep the inferred units (UD5). With no profile, nothing changes. The worker turns run on Phase 2's bench (UD58),
with a stub engine. The texts are made up.
"""
from __future__ import annotations

import hashlib
import json
import sys
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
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
from core.knowledge.types import WebRetrievalOutcome  # noqa: E402
from core.llm_execution_contract import PrimaryEngineTask, check_task_prompt_policy  # noqa: E402
from core.memory_filters import PREFERENCE_APPLICATION_SUFFIX  # noqa: E402
from core.prompt_tiers import Dimension, split_governed  # noqa: E402
from core.reply_shape_policy import resolve_reply_shape_policy  # noqa: E402
from core.turn_context import resolve_turn_context  # noqa: E402
from core.user_instructions import store as store_module  # noqa: E402
from core.user_instructions.governs import governed_dimensions  # noqa: E402
from core.user_instructions.prompt import render_instructions_text, resolve_turn_instructions  # noqa: E402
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
        return real_blocks(**arguments)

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
    return {"blocks": seen["blocks"], "messages": request["messages"], "policy": request["reply_shape_policy"],
            "snapshot": bench.worker._turn_instructions}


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

    def post(url, json=None, **_options):  # noqa: A002 - requests' own name
        if isinstance(json, dict) and json.get("stream") and "messages" in json:
            sent.append(json)
        raise llm_worker.requests.exceptions.ConnectionError("no server in this test")

    session = bench.db.create_session(title="u3a external")
    bench.worker.set_engine_mode("external")
    try:
        with patch.object(store_module, "_store", store), patch.object(llm_worker.requests, "post", post):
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
