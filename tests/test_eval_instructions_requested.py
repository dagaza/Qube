"""U18b's measurement in tools/eval_instructions (docs/user_instructions_plan.md, UQ17): the skills asked for go in
§5.14's requested approach block, at the end of the system message (A) or just before the question (B), in each layout;
the command asks only the questions with a skill; the report holds each place against the wrapper the skills had before.
Since U18b the app puts the block at B in the first wording, and ``requested_b`` is the app's own prompt (A14). No model."""
from __future__ import annotations

import numpy as np
import pytest

from core.database import DatabaseManager
from core.skills.registry import get_skill
from rag.store import DocumentStore
from tools.eval_instructions.checks import CHECKS, measure, run_checks
from tools.eval_instructions.report import Answer, Model, Results, report
from tools.eval_instructions.runner import Bench, StubEngine
from tools.eval_instructions.checks import Reply
from tools.eval_instructions.scenarios import load_scenarios
from tools.eval_instructions.variants import (
    REQUESTED_INTRODUCTION,
    REQUESTED_INTRODUCTION_FIRM,
    REQUESTED_INTRODUCTION_MESSAGE,
    VARIANTS,
    requested_block,
    skill_lines,
    variants_for,
)

_SKILLS = {s.id: s for s in load_scenarios() if s.batch == "skills"}
_DIM = 8
_WRAPPER = "=== REASONING GUIDANCE (non-authoritative) ==="
_STEPS = get_skill("task_decomposition").prompt_fragment


class _Embedder:
    vector_dim = expected_vector_dim = _DIM
    active_mode_id = None

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.tile(np.eye(1, _DIM, dtype=np.float32), (len(texts), 1))

    embed_queries = embed

    def embed_query(self, _text: str) -> np.ndarray:
        return np.eye(1, _DIM, dtype=np.float32)[0]


@pytest.fixture(scope="module")
def benches(_qube_app, tmp_path_factory) -> dict[str, Bench]:
    def make(layout: str) -> Bench:
        folder = tmp_path_factory.mktemp(layout)
        store = DocumentStore(folder / "lance", expected_vector_dim=_DIM, quiet=True)
        return Bench(StubEngine(layout), embedder=_Embedder(), store=store, db=DatabaseManager(str(folder / "chats.db")))

    return {layout: make(layout) for layout in ("system_ok", "flatten_user", "harmony")}


def _messages(bench: Bench, scenario_id: str, variant: str) -> list[dict]:
    return bench.question(_SKILLS[scenario_id], VARIANTS[variant]).prompt.messages


def _everything(messages: list[dict]) -> str:
    return "\n".join(m["content"] for m in messages)


# ---------------------------------------------------------------- which variants run


def test_a_place_runs_only_the_questions_with_a_skill_over_the_app_s_own_profile_placement() -> None:
    assert [v.name for v in variants_for(_SKILLS["k01"], harmony=False, requested="a")] == ["requested_a"]
    assert variants_for(_SKILLS["k01_plain"], harmony=False, requested="a") == ()  # its prompt doesn't change
    assert [v.name for v in variants_for(_SKILLS["k33"], harmony=False, requested="b")] == ["block_last_requested_b"]
    assert [v.name for v in variants_for(_SKILLS["k33"], harmony=True, requested="a_firm")] == ["reference_requested_a_firm"]
    assert [v.name for v in variants_for(_SKILLS["k01"], harmony=False)] == ["no_profile"]  # today's prompt


# ---------------------------------------------------------------- the block and its places


def test_the_block_has_the_app_s_lines_and_one_of_its_wordings() -> None:
    app = f"[REQUESTED APPROACH]\n{REQUESTED_INTRODUCTION}\n[Task decomposition] Do it."
    lines = skill_lines({"requested_approach": app})
    assert lines == "[Task decomposition] Do it." and skill_lines({}) == ""
    assert requested_block(lines, in_system=True) == f"=== REQUESTED APPROACH ===\n{REQUESTED_INTRODUCTION}\n[Task decomposition] Do it.\n=== END REQUESTED APPROACH ==="
    assert requested_block(lines, in_system=False, introduction=REQUESTED_INTRODUCTION_FIRM) == f"[REQUESTED APPROACH]\n{REQUESTED_INTRODUCTION_FIRM}\n[Task decomposition] Do it."
    with pytest.raises(ValueError):
        skill_lines({"requested_approach": "[Task decomposition] Do it."})


@pytest.mark.parametrize("layout", ["system_ok", "flatten_user", "harmony"])
def test_b_in_the_first_wording_is_the_app_s_own_prompt(benches, layout) -> None:
    """A14: what U18b measured at B is what the app sends, with sources, with the user's instructions and without."""
    bench = benches[layout]
    for scenario_id in ("k01", "k22", "k33"):
        for app in variants_for(_SKILLS[scenario_id], harmony=bench.harmony):
            tool = VARIANTS["requested_b" if app.name == "no_profile" else f"{app.name}_requested_b"]
            assert bench.question(_SKILLS[scenario_id], app).sha == bench.question(_SKILLS[scenario_id], tool).sha, (scenario_id, app.name)
    assert "[REQUESTED APPROACH]" in _messages(bench, "k01", "no_profile")[-1]["content"]


def test_a_is_the_end_of_the_system_message(benches) -> None:
    messages = _messages(benches["system_ok"], "k01", "requested_a")
    assert messages[0]["content"].endswith(f"{_STEPS}\n=== END REQUESTED APPROACH ===")
    assert f"\n\n=== REQUESTED APPROACH ===\n{REQUESTED_INTRODUCTION}\n" in messages[0]["content"]
    assert _WRAPPER not in _everything(messages)
    assert messages[-1]["content"] == _SKILLS["k01"].query


def test_b_is_just_before_the_question(benches) -> None:
    messages = _messages(benches["system_ok"], "k01", "requested_b_firm")
    assert messages[-1]["content"] == f"[REQUESTED APPROACH]\n{REQUESTED_INTRODUCTION_FIRM}\n[Task decomposition] {_STEPS}\n\n[USER QUESTION]\n{_SKILLS['k01'].query}"
    assert _WRAPPER not in _everything(messages) and "REQUESTED APPROACH" not in messages[0]["content"]


def test_the_third_wording_is_b_s_own(benches) -> None:
    assert [v.name for v in variants_for(_SKILLS["k33"], harmony=False, requested="b_message")] == ["block_last_requested_b_message"]
    assert "requested_a_message" not in VARIANTS
    content = _messages(benches["system_ok"], "k33", "block_last_requested_b_message")[-1]["content"]
    assert f"[REQUESTED APPROACH]\n{REQUESTED_INTRODUCTION_MESSAGE}\n[Task decomposition] {_STEPS}\n\n[USER QUESTION]\n" in content


def test_b_comes_after_the_sources_and_after_the_user_s_instructions(benches) -> None:
    with_sources = _messages(benches["system_ok"], "k22", "requested_b")[-1]["content"]
    assert with_sources.index("=== SYSTEM RETRIEVED CONTEXT ===") < with_sources.index("[REQUESTED APPROACH]") < with_sources.index("USER QUERY:\n")
    assert with_sources.endswith(_SKILLS["k22"].query)
    moved = _messages(benches["system_ok"], "k33", "block_last_requested_b")[-1]["content"]
    assert moved.index("[USER INSTRUCTIONS]") < moved.index("[REQUESTED APPROACH]") < moved.index("[USER QUESTION]")


def test_without_a_system_message_a_follows_qube_s_rules_and_b_the_sources(benches) -> None:
    bench = benches["flatten_user"]
    a = _messages(bench, "k22", "requested_a")[-1]["content"]
    assert a.index("[ASSISTANT INSTRUCTIONS]") < a.index("[REQUESTED APPROACH]") < a.index("[RETRIEVED CONTEXT]") < a.index("[USER QUESTION]")
    b = _messages(bench, "k22", "requested_b")[-1]["content"]
    assert b.index("[RETRIEVED CONTEXT]") < b.index("[REQUESTED APPROACH]") < b.index("[USER QUESTION]")
    assert _WRAPPER not in a and _WRAPPER not in b  # nor as a bullet of Qube's rules


def test_on_gpt_oss_a_is_in_the_system_message(benches) -> None:
    bench = benches["harmony"]
    question = bench.question(_SKILLS["k33"], VARIANTS["reference_requested_a"])
    assert question.prompt.messages[0]["role"] == "system" and "=== REQUESTED APPROACH ===" in question.prompt.messages[0]["content"]
    assert question.sha != bench.question(_SKILLS["k33"], VARIANTS["reference"]).sha


def test_a_question_without_a_skill_keeps_today_s_prompt(benches) -> None:
    bench = benches["system_ok"]
    assert _messages(bench, "k01_plain", "requested_b") == _messages(bench, "k01_plain", "no_profile")


# ---------------------------------------------------------------- the questions and the report


def test_qube_s_rules_are_checked_on_the_ten_questions_with_sources() -> None:
    hard = [s.id for s in _SKILLS.values() if s.skills and not s.profile and any(CHECKS[c].kind == "hard" for c in s.checks)]
    assert hard == [f"k{n}" for n in range(19, 29)]
    assert all(_SKILLS[f"{i}_plain"].checks == _SKILLS[i].checks for i in hard)


def _answer(scenario_id: str, final: str, variant: str) -> Answer:
    scenario = _SKILLS[scenario_id]
    reply = Reply(final, final, scenario.sources, None)
    return Answer(Model("Qwen3.5-9B"), scenario, variant, 1, run_checks(scenario.checks, reply), measure(final), raw=final, final=final)


def test_the_report_holds_each_place_against_today_s_prompt() -> None:
    steps = "1. Copy.\n2. Check.\n3. Move."
    answers = [
        _answer("k01", "Copy them over.", "no_profile"), _answer("k01_plain", "Copy them over.", "no_profile"),
        _answer("k02", "Copy them over.", "no_profile"), _answer("k02_plain", "Copy them over.", "no_profile"),
        _answer("k01", steps, "requested_b"), _answer("k02", steps, "requested_b"),
        _answer("k01", steps, "requested_a"), _answer("k02", "Copy them over.", "requested_a"),
    ]
    text = report(Results(answers, batches=["skills"]))
    today, a, b = (text.index(label) for label in ("| All models | 0% (0–66, 2) | 0% (0–66, 2) |", "A, end of the system message:", "B, before the question:"))
    assert today < a < b
    assert "| All models | 100% (34–100, 2) | 0% (0–66, 2) | +100.0 points" in text[b:]
    assert "| All models | 50% (9–91, 2) | 0% (0–66, 2) | +50.0 points" in text[a:b]
    assert "|  | B, before the question | The app's prompt | Difference |" in text
    third = report(Results([*answers[:4], _answer("k01", steps, "requested_b_message"), _answer("k02", steps, "requested_b_message")], batches=["skills"]))
    assert "|  | B, third wording | The app's prompt | Difference |" in third


def test_qube_s_rules_count_the_questions_that_also_have_a_structure() -> None:
    cited = "Water in the morning. [1] Clay drains slowly. [2]"
    text = report(Results([_answer("k19", cited, "no_profile"), _answer("k19_plain", cited, "no_profile")], batches=["skills"]))
    rules = text[text.index("### Qube's rules, with a skill") :]
    assert rules.split("\n### ")[0].count("| All models | 100% (21–100, 1) | 100% (21–100, 1) |") == 1


def test_the_command_asks_a_place_only_where_there_is_a_skill(_qube_app, monkeypatch, tmp_path, capsys) -> None:
    import json
    import socket

    from tools.eval_instructions import __main__ as command

    monkeypatch.setattr(socket.socket, "connect", socket.socket.connect)
    monkeypatch.setattr(command, "_account_home", lambda: tmp_path)
    monkeypatch.setattr("rag.embedder.EmbeddingModel", _Embedder)
    store, database = DocumentStore(tmp_path / "lance", expected_vector_dim=_DIM, quiet=True), DatabaseManager(str(tmp_path / "chats.db"))
    monkeypatch.setattr("rag.store.DocumentStore", lambda **_options: store)
    monkeypatch.setattr("core.database.DatabaseManager", lambda: database)
    out = tmp_path / "run.jsonl"
    assert command.main(["--stub", "system_ok", "--batches", "skills", "--scenarios", "k01,k01_plain,k33", "--requested", "b_firm", "--out", str(out)]) == 0
    assert "asked 2," in capsys.readouterr().out
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()[1:]]
    assert {r["scenario"]: r["variant"] for r in rows} == {"k01": "requested_b_firm", "k33": "block_last_requested_b_firm"}
