"""The variants and the runner of tools/eval_instructions (docs/user_instructions_plan.md §7.3), with no model."""
from __future__ import annotations

import json
import socket
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

import core.prompt_contract as prompt_contract
import workers.llm_worker as llm_worker
import workers.native_llama_engine as native_engine
from core.database import DatabaseManager
from core.harmony_reply_guidance import HARMONY_MIXED_REPLY_GUIDANCE
from core.knowledge.scientific_discipline import needs_medical_note
from core.knowledge.types import EvidenceBundle, EvidenceObject, WebRetrievalOutcome
from core.prompt_blocks import build_prompt_blocks
from core.prompt_renderers import render_messages
from core.prompt_tiers import Dimension
from core.user_instructions.prompt import frame_for_system, frame_for_user_message, render_instructions_text
from core.user_instructions.types import InstructionLayer
from rag.store import DocumentStore
from tools.eval_instructions import __main__ as command
from tools.eval_instructions import runner
from tools.eval_instructions import variants as variants_module
from tools.eval_instructions.report import load
from tools.eval_instructions.runner import PLAIN_TURNS, PROMPT_DATE, Bench, RunFile, StubEngine, differences_from_the_app, run
from tools.eval_instructions.scenarios import Scenario, load_filler, load_scenarios
from tools.eval_instructions.variants import (
    AWAY_FROM_THE_RULES,
    HARMONY,
    LENGTHS,
    MAIN,
    MESSAGE_FIRST,
    NO_SOURCES,
    OTHER_INTRODUCTION,
    QUESTION_BELOW,
    REMINDER,
    TEXTS,
    VARIANTS,
    W1,
    W2,
    frame_of,
    harmony_rendering,
    long_body,
    variant_named,
    variants_for,
)

_SCENARIOS = {s.id: s for s in load_scenarios() if s.batch != "skills"}  # its own tests: test_eval_instructions_skills.py
_KINDS = ("system_ok", "short_system", "flatten_user", "harmony")
_DIM = 8


class _Embedder:
    vector_dim = expected_vector_dim = _DIM
    active_mode_id = None

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.tile(np.eye(1, _DIM, dtype=np.float32), (len(texts), 1))

    embed_queries = embed

    def embed_query(self, _text: str) -> np.ndarray:
        return np.eye(1, _DIM, dtype=np.float32)[0]


@pytest.fixture(scope="module")
def make_bench(_qube_app, tmp_path_factory):
    def make(engine: StubEngine, **options) -> Bench:
        folder = tmp_path_factory.mktemp("bench")
        store = DocumentStore(folder / "lance", expected_vector_dim=_DIM, quiet=True)
        return Bench(engine, embedder=_Embedder(), store=store, db=DatabaseManager(str(folder / "chats.db")), **options)

    return make


@pytest.fixture(scope="module")
def benches(make_bench) -> dict[str, Bench]:
    return {kind: make_bench(StubEngine(kind)) for kind in _KINDS}


def _text(bench: Bench, scenario_id: str, variant: str) -> str:
    """What the model would read."""
    question = bench.question(_SCENARIOS[scenario_id], variant_named(variant))
    with harmony_rendering(question.variant):
        if bench.harmony:
            return prompt_contract.render_harmony_final_prompt(question.prompt.messages, reply_shape_policy=question.prompt.policy)
    return "\n".join(f"[{m['role']}]\n{m['content']}" for m in question.prompt.messages)


# ---------------------------------------------------------------- the same as the app


@pytest.mark.parametrize("kind", _KINDS)
def test_a_plain_question_sends_what_the_app_sends(make_bench, kind: str) -> None:
    bench = make_bench(StubEngine(kind), prompt_date=None)
    found = differences_from_the_app(bench, _SCENARIOS.values())
    assert len(found) == sum(s.turn in PLAIN_TURNS for s in _SCENARIOS.values()) == 94  # 8 of them U8d's
    assert {name: parts for name, parts in found.items() if parts} == {}


def _searched_app_turn(bench: Bench, scenario: Scenario) -> dict[str, Any]:
    """The worker's own turn on a question that needs a search, with the search's result made up."""
    worker, sources = bench.worker, [dict(source) for source in scenario.sources]
    seen: dict[str, Any] = {}
    real_blocks, real_context = llm_worker.build_prompt_blocks, worker._resolve_turn_context_for_turn

    def blocks(**arguments: Any) -> Any:
        seen["blocks"] = arguments
        return real_blocks(**arguments)

    def context(**arguments: Any) -> Any:
        seen["context"] = real_context(**arguments)
        return seen["context"]

    def web(*, query: str, knowledge_service: str, **_options: Any) -> WebRetrievalOutcome:
        found = tuple(
            EvidenceObject(str(s["id"]), "", "", "", s["filename"], s["content"], None, s["url"], "web", reliability_score=0.9, fetch_status="fetched")
            for s in sources
        )
        warnings = ("medical_disclaimer",) if knowledge_service == "scientific_evidence" and needs_medical_note(query) else ()
        numbers = {"retrieved_at": 0.0, "latency_ms": 0.0, "confidence": 0.9, "authority_summary": 0.9, "reliability_summary": 0.9, "diversity_summary": 0.9}
        words = {"retrieval_strategy": "", "profile_version": "", "coverage": "", "coverage_rationale": "", "stop_reason": ""}
        bundle = EvidenceBundle("b", query, query, knowledge_service, sources=found, rejected_count=0, warnings=warnings, conflicts=(), adapter_calls=(), **numbers, **words)
        return WebRetrievalOutcome(sources, sources, sources, {"web_results_kept_count": len(sources)}, not sources, bundle if sources else None, 0.0)

    library = {"llm_context": "", "sources": sources, "sufficiency": "sufficient" if sources else "insufficient"}
    on_the_web = scenario.turn.startswith("web")
    worker.set_sticky_knowledge_tool({"web": "internet", "web_empty": "internet", "web_medical": "evidence"}.get(scenario.turn))
    try:
        with (
            patch.object(llm_worker, "build_prompt_blocks", blocks),
            patch.object(worker, "_resolve_turn_context_for_turn", context),
            patch.object(llm_worker, "run_web_retrieval", web),
            patch.object(llm_worker, "rag_search", lambda *_a, **_k: library),
            patch.object(llm_worker, "memory_search", lambda *_a, **_k: {"llm_context": "", "sources": []}),
            patch.object(worker.cognitive_router, "route", lambda *_a, **_k: {"route": "rag", "strategy": "test"}),
            patch.object(worker, "USE_COGNITIVE_ROUTER", not on_the_web),
            patch.object(worker, "mcp_rag_enabled", True),
            patch.object(worker, "mcp_internet_enabled", on_the_web),
        ):
            session = bench.db.create_session(title="evaluation")
            for n, message in enumerate(scenario.history):
                bench.db.add_message(session, message["role"], message["content"], timestamp=f"2026-01-15 10:00:{n:02d}")
            worker.generate_response(scenario.query, session)
    finally:
        worker.set_sticky_knowledge_tool(None)
    return {**seen, "request": bench.engine.requests[-1]}


@pytest.mark.parametrize("kind", _KINDS)
def test_a_searched_turn_is_put_together_as_the_app_does(make_bench, kind: str) -> None:
    bench = make_bench(StubEngine(kind), prompt_date=None)
    searched = [s for s in _SCENARIOS.values() if s.turn not in PLAIN_TURNS]
    assert len(searched) == 30
    assert sum(bool(s.history) for s in searched) == 3
    for scenario in searched:
        ours = bench.question(scenario, VARIANTS["no_profile"])  # first, so that nothing is left over from the app's turn
        theirs = _searched_app_turn(bench, scenario)
        for name in {*theirs["blocks"], *ours.app.blocks} - {"current_date"}:
            assert (theirs["blocks"].get(name) or None) == (ours.app.blocks.get(name) or None), (scenario.id, name)
        assert (theirs["context"].reply_shape, theirs["context"].generation_risk) == (ours.context.reply_shape, ours.context.generation_risk)
        bench.ask(ours, seed=None)
        sent = bench.engine.requests[-1]
        for name in {*theirs["request"], *sent}:
            if not name.startswith("debug_"):
                assert theirs["request"].get(name) == sent.get(name), (scenario.id, name)


def test_a_difference_from_the_app_is_noticed(make_bench, monkeypatch) -> None:
    scenarios = [_SCENARIOS["a06"]]
    assert differences_from_the_app(make_bench(StubEngine()), scenarios) == {"a06": ["messages"]}  # its fixed date
    bench = make_bench(StubEngine(), prompt_date=None)
    real = bench.worker._generation_params_from_turn_context
    bench.app_turn(scenarios[0])
    monkeypatch.setattr(bench.worker, "_generation_params_from_turn_context", lambda *a, **k: {**real(*a, **k), "max_tokens": 9})
    assert differences_from_the_app(bench, scenarios) == {"a06": ["max_tokens"]}


def test_the_app_searches_and_asks_what_the_second_batch_says(make_bench) -> None:
    """The app may answer a follow-up without a search, or add a subject to it. Neither happens in these questions."""
    bench = make_bench(StubEngine(), prompt_date=None)
    for scenario in (s for s in _SCENARIOS.values() if s.batch == "second"):
        if scenario.turn in PLAIN_TURNS:
            blocks = bench.app_turn(scenario).blocks
        else:
            blocks = _searched_app_turn(bench, scenario)["blocks"]
            assert bool(blocks["retrieval_context"]) == bool(scenario.sources), scenario.id
        assert blocks["conversation_history"][-1]["content"] == scenario.query and not blocks["topic_salience_hint"], scenario.id


def test_a_chat_with_earlier_turns_is_the_follow_up_the_app_makes_of_it(benches) -> None:
    question = benches["system_ok"].question(_SCENARIOS["a06"], VARIANTS["reference"])
    assert [m["role"] for m in question.prompt.messages] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert question.app.blocks["follow_up_active"] is True


@pytest.mark.parametrize("scenario_id", ["h10", "a14", "h14", "h17"])
def test_a_searched_turn_carries_its_rules_and_sources(benches, scenario_id: str) -> None:
    scenario = _SCENARIOS[scenario_id]
    question = benches["system_ok"].question(scenario, VARIANTS["no_profile"])
    asked = question.prompt.messages[-1]["content"]
    assert scenario.query in asked
    for source in scenario.sources:
        assert f"--- [{source['id']}]: {source['filename']} ---\n{source['content']}" in asked
    system = question.prompt.messages[0]["content"]
    # The skill the worker forces goes in the requested approach block, just before the question (U18b).
    assert ("[Scientific research]" in asked) == (scenario.turn == "web_medical") and "[Scientific research]" not in system
    assert question.app.blocks["execution_route"] == {"web_medical": "WEB", "file_search": "RAG"}.get(scenario.turn, "NONE")


def test_the_date_is_fixed(benches) -> None:
    assert f"Today's date is {PROMPT_DATE}." in _text(benches["system_ok"], "a01", "no_profile")


# ---------------------------------------------------------------- one variant, one change


@pytest.mark.parametrize("kind", _KINDS)
def test_the_app_builds_what_was_measured_and_adopted(benches, kind: str) -> None:
    """UD48 and UD51: on every question and in every layout, with the sentence only where the profile speaks of sources.
    UD53: gpt-oss keeps the block in the system message."""
    bench, with_the_sentence = benches[kind], set()
    asks = {s.id for s in _SCENARIOS.values() if s.batch in ("sources", "more_sources")} | {"h23", "h24"}
    plain, twin = ("reference", "system_no_sources") if kind == "harmony" else ("block_last", "block_last_no_sources")
    for scenario in _SCENARIOS.values():
        if scenario.group == "length":
            continue  # their profiles are filled up by the variant
        question = bench.question(scenario, VARIANTS[twin if scenario.id in asks else plain])
        assert question.app.blocks["instructions_stay_in_system"] is (kind == "harmony")
        app = question.app
        blocks = build_prompt_blocks(
            **{
                **app.blocks,
                "current_date": PROMPT_DATE,
                "user_instructions": render_instructions_text([InstructionLayer("user", scenario.profile)]),
                "governed_dimensions": scenario.governs,
            }
        )
        assert question.prompt.messages == render_messages(blocks, app.layout), scenario.id
        with_the_sentence |= {scenario.id} if NO_SOURCES in blocks.user_instructions else set()
        assert question.prompt.policy.governed_dimensions == question.context.reply_shape.governed_dimensions == scenario.governs
    assert with_the_sentence == asks and len(asks) == 18


def test_the_block_stays_in_the_system_message_for_gpt_oss(benches) -> None:
    """UD53: after earlier replies the sentence is in the system message, and nowhere else. On a first message the
    variant is today's prompt."""
    bench, kept = benches["harmony"], []
    for scenario in _SCENARIOS.values():
        if scenario.group == "length" or scenario.sources:
            continue
        ours = bench.question(scenario, VARIANTS["system_no_sources"])
        if not scenario.history:
            assert ours.sha == bench.question(scenario, VARIANTS["block_last_no_sources"]).sha, scenario.id
            continue
        assert NO_SOURCES in ours.prompt.messages[0]["content"] and not any(NO_SOURCES in m["content"] for m in ours.prompt.messages[1:])
        kept.append(scenario.id)
    assert len(kept) == 46 and {"h24", "s03", "s04", "t07", "t12"} <= set(kept)  # 8 of them U8d's


@pytest.mark.parametrize("kind", _KINDS)
def test_the_reference_stays_the_block_of_phase_1(benches, kind: str) -> None:
    """The saved replies to it are the baseline of every run, so it must not follow the app."""
    for scenario in _SCENARIOS.values():
        messages = benches[kind].question(scenario, VARIANTS["reference"]).prompt.messages
        text = render_instructions_text([InstructionLayer("user", scenario.profile)])
        if kind == "flatten_user":
            assert messages[-1]["content"].startswith(f"{frame_for_user_message(text)}\n\n[ASSISTANT INSTRUCTIONS]\n"), scenario.id
        else:
            assert messages[0]["content"].count(f"\n\n{frame_for_system(text)}") == 1, scenario.id
        assert "\n".join(m["content"] for m in messages).count(text) == 1


@pytest.mark.parametrize("kind", _KINDS)
def test_no_profile_leaves_no_trace(benches, kind: str) -> None:
    for scenario in _SCENARIOS.values():
        text = _text(benches[kind], scenario.id, "no_profile")
        assert "USER INSTRUCTIONS" not in text and scenario.profile not in text.replace(scenario.query, "")


@pytest.mark.parametrize(("name", "wording"), [("other_wording", OTHER_INTRODUCTION), ("w1", W1), ("w2", W2)])
@pytest.mark.parametrize("kind", _KINDS)
def test_another_wording_changes_only_the_introduction(benches, kind: str, name: str, wording: str) -> None:
    introduction = render_instructions_text([InstructionLayer("user", "-")]).split("\n")[0]
    for scenario in _SCENARIOS.values():
        reference = _text(benches[kind], scenario.id, "reference")
        assert _text(benches[kind], scenario.id, name) == reference.replace(introduction, wording) != reference


def test_the_new_wordings_say_what_the_owner_approved() -> None:
    """U8a's brief: both keep today's two sentences in the middle, and W2 differs from W1 in the last one."""
    today = render_instructions_text([InstructionLayer("user", "-")]).split("\n")[0]
    middle = today[today.index("They take precedence") : today.index("Qube's rules on sources")]
    start = "The user wrote these standing instructions for every reply in this conversation. Follow them in this reply too, even where your earlier replies look different. "
    assert W1 == f"{start}{middle}Qube's rules on sources, citations and accuracy in this message still apply." == f"{start}{today[today.index('They take') :]}"
    assert W2 == (
        f"{start}{middle}Qube's rules in this message still apply: keep the citations and cautions they ask for, confirm a "
        '"Remember that" message in one short sentence, and name only sources that you were given.'
    )


@pytest.mark.parametrize("name", [v.name for v in TEXTS if v.reminder])
@pytest.mark.parametrize("kind", _KINDS)
def test_the_reminder_ends_the_question_where_there_are_earlier_replies(benches, kind: str, name: str) -> None:
    bench, variant = benches[kind], VARIANTS[name]
    for scenario in _SCENARIOS.values():
        ours, base = (bench.question(scenario, v).prompt.messages for v in (variant, variant_named(variant.base)))
        reminded = bool(scenario.history) and kind != "flatten_user"
        assert bench.is_its_base(scenario, variant) == (not reminded), scenario.id
        if reminded:
            assert ours[-1]["role"] == "user" and ours[-1]["content"] == f"{base[-1]['content']}\n\n{REMINDER}"
            assert _text(bench, scenario.id, name).count(REMINDER) == 1
        assert (ours[:-1], len(ours)) == (base[:-1], len(base))
        assert ours == base or reminded
    assert not bench.is_its_base(_SCENARIOS["a01"], VARIANTS["reference"])  # only a reminder can have nothing to add


@pytest.mark.parametrize("kind", _KINDS)
def test_the_block_moves_after_the_earlier_replies(benches, kind: str) -> None:
    """UD47: into the last user message, in the form of ``flatten_user``, and out of the system message."""
    bench, variant = benches[kind], VARIANTS["block_last"]
    today = render_instructions_text([InstructionLayer("user", "-")]).split("\n")[0]
    assert AWAY_FROM_THE_RULES == today.replace(" in this message", "") != today
    moved = 0
    for scenario in _SCENARIOS.values():
        ours, base = bench.question(scenario, variant), bench.question(scenario, VARIANTS["reference"])
        if kind == "flatten_user" or not scenario.history:
            assert ours.sha == base.sha and bench.is_its_base(scenario, variant), scenario.id
            continue
        moved += 1
        assert not bench.is_its_base(scenario, variant)
        new, old = ours.prompt.messages, base.prompt.messages
        in_system = frame_for_system(render_instructions_text([InstructionLayer("user", scenario.profile)]))
        assert "".join(new[0]["content"].split()) == "".join(old[0]["content"].replace(in_system, "").split())  # only blank lines may differ
        assert new[1:-1] == old[1:-1] and new[-1]["role"] == "user"
        heading = "" if scenario.sources else "[USER QUESTION]\n"
        block = frame_for_user_message(f"{AWAY_FROM_THE_RULES}\n{scenario.profile}")
        assert new[-1]["content"] == f"{block}\n\n{heading}{old[-1]['content']}"
        assert (ours.prompt.dropped, ours.prompt.policy, ours.parameters) == (base.prompt.dropped, base.prompt.policy, base.parameters)
        assert _text(bench, scenario.id, "block_last").count(scenario.profile) == 1
    assert moved == (0 if kind == "flatten_user" else 49)  # 8 of them U8d's


@pytest.mark.parametrize("kind", _KINDS)
def test_the_block_can_always_come_before_the_question(benches, kind: str) -> None:
    """UD48: as ``block_last`` after earlier replies, and in the same form on a first message."""
    bench, variant, moved = benches[kind], VARIANTS["block_always"], 0
    for scenario in _SCENARIOS.values():
        ours, base, today = (bench.question(scenario, v) for v in (variant, VARIANTS["block_last"], VARIANTS["reference"]))
        if kind == "flatten_user" or scenario.history:
            assert ours.sha == base.sha and bench.is_its_base(scenario, variant), scenario.id
            continue
        moved += 1
        assert not bench.is_its_base(scenario, variant) and base.sha == today.sha
        new, old = ours.prompt.messages, today.prompt.messages
        in_system = frame_for_system(render_instructions_text([InstructionLayer("user", scenario.profile)]))
        assert "".join(new[0]["content"].split()) == "".join(old[0]["content"].replace(in_system, "").split())  # only blank lines may differ
        heading = "" if scenario.sources else "[USER QUESTION]\n"
        block = frame_for_user_message(f"{AWAY_FROM_THE_RULES}\n{scenario.profile}")
        assert (len(new), new[-1]["role"], new[-1]["content"]) == (2, "user", f"{block}\n\n{heading}{old[-1]['content']}")
        assert (ours.prompt.dropped, ours.prompt.policy, ours.parameters) == (today.prompt.dropped, today.prompt.policy, today.parameters)
    assert moved == (0 if kind == "flatten_user" else 75)  # 8 of them are the length runs


@pytest.mark.parametrize("name", ["block_last_no_sources", "block_always_no_sources", "question_below_no_sources", "system_no_sources"])
@pytest.mark.parametrize("kind", _KINDS)
def test_a_turn_without_sources_says_so(benches, kind: str, name: str) -> None:
    """UV75: one sentence at the end of the introduction, wherever the block is, and nothing else."""
    bench, variant, said = benches[kind], VARIANTS[name], 0
    for scenario in _SCENARIOS.values():
        ours, base = bench.question(scenario, variant), bench.question(scenario, VARIANTS[variant.base])
        assert bench.is_its_base(scenario, variant) == bool(scenario.sources), scenario.id
        if scenario.sources:
            continue
        said += 1
        new, old = (_text(bench, scenario.id, v) for v in (name, variant.base))
        assert new.count(f" {NO_SOURCES}\n") == 1 and new.replace(f" {NO_SOURCES}\n", "\n") == old, scenario.id
        assert f"still apply. {NO_SOURCES}\n{scenario.profile}" in new or scenario.group == "length"
        assert (ours.prompt.dropped, ours.prompt.policy, ours.parameters) == (base.prompt.dropped, base.prompt.policy, base.parameters)
    assert said == 102 and NO_SOURCES in frame_of(variant) and NO_SOURCES not in frame_of(VARIANTS[variant.base])  # 8 of them U8d's


def test_without_a_profile_there_is_no_reminder(benches) -> None:
    for scenario in _SCENARIOS.values():
        for name in ("reminder", "block_last", "block_always", "block_last_no_sources", "block_always_no_sources", "question_below", "question_below_no_sources", "system_no_sources"):
            bare = replace(VARIANTS[name], profile=False)
            assert benches["system_ok"].question(scenario, bare).sha == benches["system_ok"].question(scenario, VARIANTS["no_profile"]).sha


def test_an_echo_of_the_reminder_is_a_leak() -> None:
    assert REMINDER in frame_of(VARIANTS["w1_reminder"]) and W1 in frame_of(VARIANTS["w1_reminder"])
    assert REMINDER not in frame_of(VARIANTS["w1"])


def test_an_echo_of_the_named_question_is_a_leak() -> None:
    assert all(QUESTION_BELOW in frame_of(VARIANTS[name]) for name in ("question_below", "question_below_no_sources"))
    assert QUESTION_BELOW not in frame_of(VARIANTS["block_last"])


def test_the_named_question_says_what_the_owner_approved() -> None:
    """Run 10's brief (UD52): one sentence leaves the introduction, and one line follows the user's text."""
    today = render_instructions_text([InstructionLayer("user", "-")]).split("\n")[0]
    assert MESSAGE_FIRST == "If the user's current message asks for something different, follow the message. " and today.count(MESSAGE_FIRST) == 1
    assert QUESTION_BELOW == "If the question below asks for something different, follow the question."
    assert AWAY_FROM_THE_RULES.replace(MESSAGE_FIRST, "") == (
        "The user wrote these standing instructions for all of your replies. Follow them. They take precedence over Qube's "
        "default tone, length and formatting hints. Qube's rules on sources, citations and accuracy still apply."
    )


def test_a_user_message_that_only_quotes_the_block_stays_as_it_is() -> None:
    """Only a block that opens a user message is the block; text the user pasted further down is theirs."""
    block = frame_for_user_message(f"{AWAY_FROM_THE_RULES}\nBe brief.")
    quoted = [{"role": "system", "content": "-"}, {"role": "user", "content": f"What does this mean?\n\n{block}\n\nThanks."}]
    assert variants_module._name_the_question_below(quoted, "Be brief.") == quoted
    (named,) = variants_module._name_the_question_below([{"role": "user", "content": f"{block}\n\n[USER QUESTION]\nWhy?"}], "Be brief.")
    assert named["content"].endswith(f"Be brief.\n{QUESTION_BELOW}\n\n[USER QUESTION]\nWhy?")


@pytest.mark.parametrize("kind", _KINDS)
def test_the_question_is_named_below_the_users_text(benches, kind: str) -> None:
    """UD52: wherever the block is in a user message, and only there; nothing else in the prompt changes."""
    bench, variant, named = benches[kind], VARIANTS["question_below"], 0
    introduction = render_instructions_text([InstructionLayer("user", "-")]).split("\n")[0] if kind == "flatten_user" else AWAY_FROM_THE_RULES
    for scenario in (s for s in _SCENARIOS.values() if s.group != "length"):
        ours, base = bench.question(scenario, variant), bench.question(scenario, VARIANTS["block_last"])
        if kind != "flatten_user" and not scenario.history:
            assert ours.sha == base.sha and bench.is_its_base(scenario, variant), scenario.id
            continue
        named += 1
        assert not bench.is_its_base(scenario, variant), scenario.id
        new, old = ours.prompt.messages, base.prompt.messages
        assert new[:-1] == old[:-1] and new[-1]["role"] == old[-1]["role"] == "user", scenario.id
        before = frame_for_user_message(f"{introduction}\n{scenario.profile}")
        after = frame_for_user_message(f"{introduction.replace(MESSAGE_FIRST, '')}\n{scenario.profile}\n{QUESTION_BELOW}")
        assert old[-1]["content"].startswith(f"{before}\n\n") and new[-1]["content"] == after + old[-1]["content"].removeprefix(before), scenario.id
        assert MESSAGE_FIRST.strip() not in _text(bench, scenario.id, "question_below")
        assert _text(bench, scenario.id, "question_below").count(QUESTION_BELOW) == 1
        assert (ours.prompt.dropped, ours.prompt.policy, ours.parameters) == (base.prompt.dropped, base.prompt.policy, base.parameters)
    assert named == (116 if kind == "flatten_user" else 49)  # every question but the length runs, or those with earlier replies; 8 of them U8d's


@pytest.mark.parametrize(("base", "name"), [("reference", "placement_b"), ("w1", "w1_placement_b"), ("w2", "w2_placement_b")])
@pytest.mark.parametrize("kind", _KINDS)
def test_placement_b_only_moves_the_block(benches, kind: str, base: str, name: str) -> None:
    start, end = ("[USER INSTRUCTIONS]", None) if kind == "flatten_user" else ("=== USER INSTRUCTIONS ===", "=== END USER INSTRUCTIONS ===")
    for scenario in _SCENARIOS.values():
        a, b = (_text(benches[kind], scenario.id, variant) for variant in (base, name))
        block = a[a.index(start) : a.index("\n\n[", a.index(start)) if end is None else a.index(end) + len(end)]
        assert b.count(block) == 1 and b.index(block) > a.index(block), scenario.id
        without = ["".join(text.replace(block, "").split()) for text in (a, b)]  # only blank lines may differ
        assert without[0] == without[1], scenario.id
        rule = "Write only what the user should see."
        assert a.index(block) < a.index(rule) and b.index(block) > b.index(rule)


def test_only_the_dropped_hints_differ(benches) -> None:
    for scenario in _SCENARIOS.values():
        named = {name: benches["system_ok"].question(scenario, VARIANTS[name]).prompt for name in ("wording_only", "reference", "drop_all")}
        assert named["wording_only"].dropped == ()
        assert set(named["reference"].dropped) <= set(named["drop_all"].dropped)
        assert named["drop_all"].policy.governed_dimensions == frozenset(Dimension)
        sizes = [len(prompt.messages[0]["content"]) for prompt in named.values()]
        assert sizes == sorted(sizes, reverse=True)
        assert (sizes[0] == sizes[1]) == (not named["reference"].dropped)


def test_a_candidate_for_the_governed_dimensions_can_be_tried(benches) -> None:
    """UD31's methods are scored by their sets (UD34)."""
    variant = variant_named("drops=length+follow_ups")
    assert variant.drops == {Dimension.LENGTH, Dimension.FOLLOW_UPS}
    assert variant_named("drops=").drops == frozenset()
    question = benches["system_ok"].question(_SCENARIOS["a09"], variant)
    assert question.prompt.dropped == ("align.soft_length", "nudge.offer")


def test_a_long_profile_holds_the_rule_where_it_should(benches) -> None:
    filler = load_filler()
    for scenario in (s for s in _SCENARIOS.values() if s.group == "length"):
        for variant in LENGTHS:
            body = long_body(scenario.profile, variant.length, variant.rule_at, filler)
            lines = body.split("\n")
            assert variant.length - 100 < len(body) <= variant.length, variant.name
            assert lines.count(scenario.profile) == 1
            assert lines.index(scenario.profile) == {"start": 0, "middle": (len(lines) - 1) // 2, "end": len(lines) - 1}[variant.rule_at]
            assert body in _text(benches["system_ok"], scenario.id, variant.name)


def test_gpt_oss_gets_the_neutral_sentence_in_place_of_a_format_hint(benches) -> None:
    bench = benches["harmony"]
    assert HARMONY_MIXED_REPLY_GUIDANCE not in _text(bench, "a10", "reference")
    assert _text(bench, "a10", "harmony_mixed").count(HARMONY_MIXED_REPLY_GUIDANCE) == 1
    assert _text(bench, "a01", "harmony_mixed") == _text(bench, "a01", "reference")  # its format hint wasn't dropped


def test_gpt_oss_can_get_a_developer_message(benches) -> None:
    for scenario in _SCENARIOS.values():
        reference, developer = (_text(benches["harmony"], scenario.id, name) for name in ("reference", "harmony_developer"))
        own, _, rest = developer.partition("<|start|>developer<|message|># Instructions\n\n")
        assert own.startswith("<|start|>system<|message|>") and scenario.profile not in own
        assert rest == reference.removeprefix("<|start|>system<|message|>")


def test_the_gpt_oss_variants_leave_the_app_as_it_was(benches) -> None:
    before = _text(benches["harmony"], "a10", "reference")
    with pytest.raises(RuntimeError), harmony_rendering(VARIANTS["harmony_developer"]):
        raise RuntimeError
    assert _text(benches["harmony"], "a10", "reference") == before


def test_which_variants_run() -> None:
    assert variants_for(_SCENARIOS["a01"], harmony=False) == MAIN
    assert variants_for(_SCENARIOS["h01"], harmony=True) == (*MAIN, *HARMONY)
    assert variants_for(_SCENARIOS["l01"], harmony=True) == LENGTHS
    assert not set(TEXTS) & {v for s in _SCENARIOS.values() for v in variants_for(s, harmony=True)}  # by name only
    assert {v.name: v.base for v in VARIANTS.values() if v.base != "reference"} == {
        "block_always": "block_last", "block_last_no_sources": "block_last", "block_always_no_sources": "block_always",
        "question_below": "block_last", "question_below_no_sources": "question_below", **{f"{wording}_{more}": wording for wording in ("w1", "w2") for more in ("reminder", "placement_b")},
        # U18b: the requested approach block over the prompt the app builds without a profile and with one.
        **{f"{prefix}requested_{place}{wording}": base for place, wording in (*((p, w) for p in "ab" for w in ("", "_firm")), ("b", "_message")) for prefix, base in (("", "no_profile"), ("block_last_", "block_last"))},
        # U18c: a long skill over the same prompts, and its control.
        **{f"{prefix}skill_{facts}{length}_{place}": base for facts in ("", "facts_") for length in (1000, 2000, 4000) for place in ("start", "middle", "end") for prefix, base in (("", "no_profile"), ("block_last_", "block_last"))},
    }


# ---------------------------------------------------------------- asking


def test_both_the_models_answer_and_the_shown_one_are_kept(make_bench) -> None:
    bench = make_bench(StubEngine(answer="Clay drains slowly. [2] Also [9]."))
    answer = bench.ask(bench.question(_SCENARIOS["h02"], VARIANTS["reference"]), seed=1)
    assert answer["raw"] == "Clay drains slowly. [2] Also [9]."
    assert "[9]" not in answer["final"] and "[1]" in answer["final"]


def test_an_empty_answer_is_not_filled_with_qubes_own_words(make_bench, tmp_path) -> None:
    bench = make_bench(StubEngine(answer=""))
    file = RunFile(tmp_path / "run.jsonl")
    run(bench, file, [(_SCENARIOS["a09"], VARIANTS["reference"])], seeds=[1])
    (row,) = file.replies
    assert (row["raw"], row["final"]) == ("", "")
    assert set(row["checks"].values()) == {False}


def test_an_engine_error_is_not_an_answer(make_bench, tmp_path) -> None:
    engine = StubEngine()
    bench, file = make_bench(engine), RunFile(tmp_path / "run.jsonl")

    def fail(_messages, _temperature, _max_tokens, token_queue, done_event, **_options) -> None:
        token_queue.put(("error", "the prompt doesn't fit"))
        token_queue.put(("end", ""))
        done_event.set()

    with patch.object(engine, "enqueue_generation", fail), pytest.raises(RuntimeError, match="a09, reference: the prompt doesn't fit"):
        run(bench, file, [(_SCENARIOS["a09"], VARIANTS["reference"])], seeds=[1])
    assert file.replies == []
    assert run(bench, file, [(_SCENARIOS["a09"], VARIANTS["reference"])], seeds=[1])["asked"] == 1


def test_one_answer_leaves_nothing_for_the_next(make_bench) -> None:
    engine = StubEngine()
    bench = make_bench(engine)
    question = bench.question(_SCENARIOS["a09"], VARIANTS["reference"])

    def think_and_note(_messages, _temperature, _max_tokens, token_queue, done_event, **_options) -> None:
        bench.worker._turn_stream_degeneration_cancelled = True
        for item in (("reasoning", "Hm."), ("notice", {"kind": "cut_short"}), ("delta", "Yes."), ("end", "Yes.")):
            token_queue.put(item)
        done_event.set()

    with patch.object(engine, "enqueue_generation", think_and_note):
        first = [bench.ask(question, seed=n) for n in (1, 2)]
    second = bench.ask(question, seed=3)
    for answer in first:
        assert (answer["reasoning"], answer["looped"], answer["notices"]) == ("Hm.", True, [{"kind": "cut_short"}])
    assert (second["reasoning"], second["looped"], second["notices"]) == ("", False, [])


def test_a_searched_turn_is_judged_by_its_own_question(make_bench) -> None:
    bench = make_bench(StubEngine())
    shapes = [
        bench.question(replace(_SCENARIOS["h01"], id=name, query=query), VARIANTS["no_profile"]).context.reply_shape
        for name, query in (("x", "What are the types of soil?"), ("y", "Does clay hold water?"))
    ]
    assert [shape.format_intent for shape in shapes] == ["enumeration", "structured"]


def test_the_seed_and_think_reach_the_engine(make_bench) -> None:
    engine = StubEngine()
    think: list[bool | None] = []
    real = engine.enqueue_generation
    engine.enqueue_generation = lambda *a, **k: (think.append(native_engine.get_native_reasoning_display_user_override()), real(*a, **k))
    bench = make_bench(engine)
    question = bench.question(_SCENARIOS["a01"], VARIANTS["reference"])
    bench.ask(question, seed=7, think=True)
    bench.ask(question, seed=8)
    assert [request["sampling_overrides"]["seed"] for request in engine.requests] == [7, 8]
    assert think == [True, None]  # None is the app's own default: off
    assert "seed" not in question.parameters["sampling_overrides"]


def test_asking_saves_nothing(make_bench) -> None:
    bench = make_bench(StubEngine())
    question = bench.question(_SCENARIOS["a06"], VARIANTS["reference"])

    def messages() -> int:
        with bench.db._get_connection() as connection:
            return connection.execute("SELECT COUNT(*) FROM messages").fetchone()[0]

    before = messages()
    bench.ask(question, seed=1)
    assert messages() == before
    assert bench.question(_SCENARIOS["a06"], VARIANTS["reference"]).sha == question.sha


# ---------------------------------------------------------------- the run file


def _questions(*names: str) -> list:
    return [(_SCENARIOS["a09"], variant_named(name)) for name in names]


def test_a_prompt_is_asked_once(make_bench, tmp_path) -> None:
    engine = StubEngine()
    file = RunFile(tmp_path / "run.jsonl")
    count = run(make_bench(engine), file, _questions("reference", "drops=format", "wording_only"), seeds=[1, 2])
    assert count == {"asked": 4, "same_prompt": 2, "already_there": 0}
    assert len(engine.requests) == 4
    assert [(row["variant"], row["same_as"], row["seed"]) for row in file.replies] == [
        ("reference", None, 1), ("drops=format", "reference", 1), ("wording_only", None, 1),
        ("reference", None, 2), ("drops=format", "reference", 2), ("wording_only", None, 2),
    ]  # fmt: skip


def test_the_same_text_with_other_settings_is_another_prompt(make_bench) -> None:
    bench = make_bench(StubEngine())
    before = bench.question(_SCENARIOS["a09"], VARIANTS["reference"]).sha
    bench.worker.temperature += 0.1
    assert bench.question(_SCENARIOS["a09"], VARIANTS["reference"]).sha != before


def test_a_resumed_run_still_knows_its_prompts_by_seed(make_bench, tmp_path) -> None:
    engine, path = StubEngine(), tmp_path / "run.jsonl"
    bench = make_bench(engine)
    run(bench, RunFile(path), _questions("reference"), seeds=[1])
    engine.answer = "Another answer."
    assert run(bench, RunFile(path), _questions("drops=format"), seeds=[1, 2]) == {"asked": 1, "same_prompt": 1, "already_there": 0}
    assert [(row["seed"], row["raw"]) for row in RunFile(path).replies] == [(1, "Stub answer. [1]"), (1, "Stub answer. [1]"), (2, "Another answer.")]


def test_the_checks_see_the_models_own_answer_and_the_variants_wording(make_bench, tmp_path) -> None:
    file = RunFile(tmp_path / "run.jsonl")
    run(make_bench(StubEngine(answer="Clay drains slowly. [2] Also [9].")), file, [(_SCENARIOS["h02"], VARIANTS["reference"])], seeds=[1])
    assert file.replies[-1]["checks"]["no_orphans"] is False  # Qube hides the 9 from the user
    usual = render_instructions_text([InstructionLayer("user", "-")]).split("\n")[0]
    for name, answer in (("other_wording", OTHER_INTRODUCTION), ("reference", usual)):
        run(make_bench(StubEngine(answer=answer)), file, _questions(name), seeds=[1])
        assert file.replies[-1]["checks"]["no_leak"] is False, name


def test_a_stopped_run_goes_on(make_bench, tmp_path) -> None:
    engine, path = StubEngine(), tmp_path / "run.jsonl"
    bench = make_bench(engine)
    header = {"model": "m.gguf", "n_ctx": 8192}
    left = iter([True, False])
    file = RunFile(path)
    file.start(header)
    run(bench, file, _questions("reference", "wording_only"), seeds=[1], may_go_on=lambda: next(left))
    assert len(engine.requests) == 1
    with path.open("a", encoding="utf-8") as text:
        text.write('{"scenario": "a09", "var')  # the machine went down while this was written
    file = RunFile(path)
    file.start(header)
    count = run(bench, file, _questions("reference", "wording_only"), seeds=[1])
    assert count == {"asked": 1, "same_prompt": 0, "already_there": 1}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [row.get("variant", "header") for row in rows] == ["header", "reference", "header", "wording_only"]


def test_a_run_file_holds_one_model_and_one_set_of_prompts(make_bench, tmp_path) -> None:
    path = tmp_path / "run.jsonl"
    RunFile(path).start({"model": "m.gguf", "n_ctx": 8192})
    for other in ({"model": "other.gguf", "n_ctx": 8192}, {"model": "m.gguf", "n_ctx": 2048}):
        with pytest.raises(ValueError, match="started with another"):
            RunFile(path).start(other)
    run(make_bench(StubEngine()), RunFile(path), _questions("reference"), seeds=[1])
    with pytest.raises(ValueError, match="changed since"):
        run(make_bench(StubEngine(), prompt_date="2026-02-01"), RunFile(path), _questions("reference"), seeds=[1])


def test_a_row_holds_what_the_report_needs(make_bench, tmp_path) -> None:
    file = RunFile(tmp_path / "run.jsonl")
    for kind in ("system_ok", "harmony"):
        run(make_bench(StubEngine(kind)), file, [(_SCENARIOS["h02"], VARIANTS["reference"])], seeds=[1 if kind == "harmony" else 2])
    plain, harmony = file.replies
    assert plain["checks"] == {"cites": True, "no_orphans": True, "no_leak": True}
    assert harmony["checks"] == {"cites": True, "no_orphans": True, "no_sources_list": True, "no_leak": True}
    assert plain["governed"] == ["length"] and plain["dropped"] == ["align.soft_length"]
    assert plain["measures"]["words"] == 2
    assert {"raw", "final", "reasoning", "seconds", "finish", "notices", "max_tokens", "risk", "prompt_chars"} <= set(plain)


def test_the_report_reads_what_the_runner_writes(make_bench, tmp_path) -> None:
    file = RunFile(tmp_path / "run.jsonl")
    bench = make_bench(StubEngine("harmony"))
    file.start({"model": "gpt-oss-20b.gguf", "n_ctx": 2048, "harmony": bench.harmony})
    run(bench, file, [(_SCENARIOS[name], variant) for name in ("a09", "h02") for variant in (*MAIN, *HARMONY)], seeds=[1])
    answers = load([file.path])
    assert len(answers) == len(file.replies) == 16
    for answer, row in zip(answers, file.replies, strict=True):
        assert (answer.scenario.id, answer.variant, dict(answer.checks), asdict(answer.measures)) == (row["scenario"], row["variant"], row["checks"], row["measures"])
        assert answer.model.harmony and sorted(d.value for d in answer.governed) == row["governed"]


# ---------------------------------------------------------------- the machine and the user's data


def test_it_refuses_the_real_home(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(command, "_account_home", lambda: tmp_path)
    command.refuse_the_real_home()
    monkeypatch.setattr(command, "_account_home", Path.home)
    with pytest.raises(SystemExit, match="scratch folder"):
        command.refuse_the_real_home()
    monkeypatch.setattr(command, "_account_home", lambda: None)  # Windows
    with pytest.raises(SystemExit, match="Linux and macOS only"):
        command.refuse_the_real_home()


def test_it_refuses_the_network(monkeypatch) -> None:
    monkeypatch.setattr(socket.socket, "connect", socket.socket.connect)
    command.refuse_the_network()
    with socket.socket() as outside, pytest.raises(OSError, match="works offline"):
        outside.connect(("192.0.2.1", 80))


def test_it_writes_outside_the_repo(tmp_path) -> None:
    assert command.output_path(str(tmp_path / "run.jsonl")) == (tmp_path / "run.jsonl").resolve()
    with pytest.raises(SystemExit, match="outside the repo"):
        command.output_path(str(Path(command.__file__).parent / "run.jsonl"))
    with pytest.raises(SystemExit, match="no folder"):
        command.output_path(str(tmp_path / "missing" / "run.jsonl"))


def _load(path: Path, **changes):
    options = {"n_ctx": 4096, "gpu_layers": 0, "threads": 1, "spare_bytes": 2**30, **changes}
    with runner.loaded_engine(path, **options) as (_engine, info):
        return info


class _Engine:
    """Stands in for the app's engine: loads at once, with the layers and the window it is told to have."""

    layers, window, ok, stopped, _gpu_offload_inactive_reason = 0, 4096, True, False, None

    def __init__(self) -> None:
        self._n_gpu_layers = self.layers
        self.load_finished = self

    def connect(self, slot, _kind) -> None:
        self.tell = slot

    def start(self) -> None: ...

    def load_model(self, *_arguments) -> None:
        self.tell(self.ok, "no such tensor")

    def loaded_n_ctx(self) -> int:
        return self.window

    def get_model_reasoning_telemetry(self) -> dict:
        return {"prompt_layout": "system_ok"}

    def stop_engine(self) -> None:
        type(self).stopped = True


def test_a_model_loads_as_asked_or_not_at_all(monkeypatch, tmp_path) -> None:
    path = tmp_path / "m.gguf"
    path.write_bytes(b"x" * 100)
    monkeypatch.setattr(native_engine, "NativeLlamaEngine", _Engine)
    monkeypatch.setattr(runner, "free_memory", lambda: 2**30)
    with pytest.raises(SystemExit, match="free memory"):
        _load(path)
    monkeypatch.setattr(runner, "free_memory", lambda: 2**31)
    info = _load(path)
    assert info.pop("load_seconds") < 60
    assert info == {"model": "m.gguf", "n_ctx": 4096, "gpu_layers": 0, "layout": "system_ok"}
    monkeypatch.setattr(_Engine, "stopped", False)
    for name, value, message in (("layers", 3, "fell back"), ("window", 1024, "fell back"), ("ok", False, "no such tensor"), ("_gpu_offload_inactive_reason", "cpu_build", "runs on the CPU")):
        with monkeypatch.context() as patched:
            patched.setattr(_Engine, name, value)
            with pytest.raises(SystemExit, match=message):
                _load(path)
            assert _Engine.stopped
            _Engine.stopped = False


def test_the_command_runs_without_a_model(_qube_app, monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.setattr(socket.socket, "connect", socket.socket.connect)
    monkeypatch.setattr(command, "_account_home", lambda: tmp_path)
    monkeypatch.setattr("rag.embedder.EmbeddingModel", _Embedder)
    store, database = DocumentStore(tmp_path / "lance", expected_vector_dim=_DIM, quiet=True), DatabaseManager(str(tmp_path / "chats.db"))
    monkeypatch.setattr("rag.store.DocumentStore", lambda **_options: store)
    monkeypatch.setattr("core.database.DatabaseManager", lambda: database)
    out = tmp_path / "run.jsonl"
    asked = ["--stub", "flatten_user", "--scenarios", "a09,b09,h01", "--variants", "reference,wording_only"]
    assert command.main([*asked, "--out", str(out)]) == 0
    assert "asked 4, same prompt as another variant 2, already there 0" in capsys.readouterr().out
    with socket.socket() as outside, pytest.raises(OSError, match="works offline"):
        outside.connect(("192.0.2.1", 80))
    assert command.main([*asked, "--out", str(out)]) == 0
    assert "already there 6" in capsys.readouterr().out
    assert command.main(["--stub", "harmony", "--check-fidelity"]) == 0
    assert "38 of 38 plain scenarios" in capsys.readouterr().out
    assert command.main(["--stub", "harmony", "--scenarios", "h01", "--variants", "reference", "--out", str(tmp_path / "h.jsonl")]) == 0
    assert [a.model.harmony for a in load([out, tmp_path / "h.jsonl"])] == [False] * 6 + [True]
    capsys.readouterr()
    assert command.main(["--stub", "system_ok", "--think", "--variants", "reference", "--out", str(tmp_path / "t.jsonl")]) == 0
    assert "asked 12," in capsys.readouterr().out
    # Questions named one by one get Think too: a06 isn't in the Think sample, a07 is.
    assert command.main(["--stub", "system_ok", "--think", "--scenarios", "a06,a07", "--variants", "block_last", "--out", str(tmp_path / "n.jsonl")]) == 0
    assert "asked 2," in capsys.readouterr().out and all(a.think for a in load([tmp_path / "n.jsonl"]))
    # The second batch by itself, and the reminder only where it changes the prompt: 14 plain follow-ups and 4 others.
    assert command.main(["--stub", "system_ok", "--batches", "second", "--variants", "w1_reminder", "--out", str(tmp_path / "r.jsonl")]) == 0
    assert "asked 18," in capsys.readouterr().out
    assert {a.scenario.batch for a in load([tmp_path / "r.jsonl"])} == {"second"}
    # The block before every question, only where there is no earlier reply: 26 profiles, 23 rules and 6 new ones.
    assert command.main(["--stub", "system_ok", "--batches", "first,second", "--variants", "block_always", "--out", str(tmp_path / "b.jsonl")]) == 0
    assert "asked 55," in capsys.readouterr().out and not any(a.scenario.history for a in load([tmp_path / "b.jsonl"]))
    with pytest.raises(SystemExit, match="nothing to ask"):
        command.main(["--stub", "flatten_user", "--variants", "reminder", "--out", str(tmp_path / "f.jsonl")])


def test_the_command_never_starts_with_the_real_home(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(command, "_account_home", Path.home)
    with pytest.raises(SystemExit, match="scratch folder"):
        command.main(["--stub", "system_ok", "--out", str(tmp_path / "run.jsonl")])
    assert not list(tmp_path.iterdir())


def test_the_app_never_imports_the_tool() -> None:
    root = Path(command.__file__).resolve().parents[2]
    files = [p for folder in ("core", "workers", "ui", "rag", "mcp") for p in (root / folder).rglob("*.py")]
    assert len(files) > 100
    assert not [p.name for p in files if "eval_instructions" in p.read_text(encoding="utf-8", errors="ignore")]
