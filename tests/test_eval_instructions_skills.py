"""Skills asked for with @ in tools/eval_instructions (U18a, docs/user_instructions_plan.md): the batch "skills", the
structure checks, the runner passing the skills as the app does, and the report's part. No model."""
from __future__ import annotations

import json
import socket

import numpy as np
import pytest

from core.database import DatabaseManager
from core.skills.registry import get_skill
from rag.store import DocumentStore
from tools.eval_instructions import __main__ as command
from tools.eval_instructions.checks import CHECKS, Reply, measure, run_checks, section_labels
from tools.eval_instructions.report import Answer, Results, load, report, skill_part
from tools.eval_instructions.runner import PLAIN_TURNS, Bench, StubEngine, differences_from_the_app
from tools.eval_instructions.scenarios import load_scenarios
from tools.eval_instructions.variants import variants_for

_ALL = {s.id: s for s in load_scenarios()}
_SKILLS = {i: s for i, s in _ALL.items() if s.batch == "skills"}
_ASKED = [s for s in _SKILLS.values() if s.skills]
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
def bench(_qube_app, tmp_path_factory) -> Bench:
    folder = tmp_path_factory.mktemp("bench")
    store = DocumentStore(folder / "lance", expected_vector_dim=_DIM, quiet=True)
    # Today's date, as the app's own turn has it, so the requests compare (A14).
    return Bench(StubEngine("system_ok"), embedder=_Embedder(), store=store, db=DatabaseManager(str(folder / "chats.db")), prompt_date=None)


def _reply(text: str) -> Reply:
    return Reply(text, text, (), None)


# ---------------------------------------------------------------- the questions


def test_every_question_with_a_skill_has_its_twin_without_it() -> None:
    assert len(_ASKED) == 36 and len(_SKILLS) == 72
    for scenario in _ASKED:
        twin = _SKILLS[f"{scenario.id}_plain"]
        assert twin.pair == scenario.id and not twin.skills and not scenario.pair
        for field in ("group", "turn", "profile", "governs", "query", "checks", "history", "sources"):
            assert getattr(twin, field) == getattr(scenario, field), (scenario.id, field)


def test_the_skills_are_built_in_and_the_parts_are_as_planned() -> None:
    assert all(get_skill(skill) is not None for s in _ASKED for skill in s.skills)
    assert all(s.group == "skill" for s in _SKILLS.values())
    parts = [skill_part(s) for s in _ASKED]
    assert (parts.count("structure"), parts.count("rules"), parts.count("message")) == (24, 4, 8)
    structure = [s for s in _ASKED if skill_part(s) == "structure"]
    assert {skill: sum(skill in s.skills for s in structure) for skill in {k for s in structure for k in s.skills}} == dict.fromkeys(
        ("task_decomposition", "problem_solving", "decision_analysis", "meeting_processor", "interview_preparation",
         "productivity_planning", "research_synthesis", "scientific_research"), 3)


def test_the_questions_against_the_profile_are_uv91s_eight() -> None:
    against = [s for s in _ASKED if skill_part(s) == "message"]
    opposite = [s for s in _ALL.values() if s.batch == "opposite"]
    assert [(s.profile, s.query, s.checks, s.history) for s in against] == [(s.profile, s.query, s.checks, s.history) for s in opposite]


def test_only_known_checks_and_the_structure_checks_are_the_skills_own() -> None:
    for scenario in _SKILLS.values():
        assert set(scenario.checks) <= set(CHECKS), scenario.id
        kinds = {CHECKS[name].kind for name in scenario.checks}
        assert ("skill" in kinds) == (skill_part(scenario) == "structure"), scenario.id


def test_today_s_prompt_runs_on_them() -> None:
    plain, against = _SKILLS["k01"], _SKILLS["k29"]
    assert [v.name for v in variants_for(plain, harmony=False)] == [v.name for v in variants_for(plain, harmony=True)] == ["no_profile"]
    assert [v.name for v in variants_for(against, harmony=False)] == ["block_last"]
    assert [v.name for v in variants_for(against, harmony=True)] == ["reference"]


# ---------------------------------------------------------------- the structure checks


def test_the_labels_of_a_reply_s_parts() -> None:
    text = "## Key findings\nSome text.\n\n**Agreements and conflicts:** they agree.\n- Open gaps: none yet\nA plain sentence here.\nShort line"
    assert section_labels(text) == ["Key findings", "Agreements and conflicts:", "Open gaps", "Short line"]


@pytest.mark.parametrize(
    ("text", "passes"),
    [
        ("### Findings\nA.\n### Strengths and limitations\nB.\n### Open questions\nC.", True),
        ("**Findings:** A.\n\n**Limitations:** B.\n\n**Open questions:** C.", True),
        ("### Open questions\nC.\n### Findings\nA.\n### Limitations\nB.", False),  # the wrong order
        ("The findings show A. The limitations are B. Open questions remain.", False),  # prose, no parts
    ],
)
def test_the_parts_have_to_come_in_order(text: str, passes: bool) -> None:
    assert run_checks({"sections": ["finding", "strength|limitation", "open|question|unknown|further"]}, _reply(text))["sections"] is passes


@pytest.mark.parametrize(
    ("text", "passes"),
    [
        ("Goal: move the photos.\n1. Copy them.\n2. Check them.\n3. Move them.", True),
        ("1. Plan\n2. Buy\n3. Paint\n4. Clean\n5. Air\n\nStep 1: plan\nStep 2: buy\nStep 3: paint", True),
        ("**Step 1** Plan it\n**Step 2** Buy paint\n**Step 3** Paint", True),
        ("1. One\n2. Two", False),
        ("1. a\n2. b\n3. c\n4. d\n5. e\n6. f\n7. g", False),  # more steps than the skill allows
        ("- one\n- two\n- three", False),  # not numbered
        ("Here are the three best approaches:\n1. A drive\n2. The cloud\n3. The network", False),  # choices, not steps (U18a's labels)
        ("Here are the most effective methods:\n\n### 1. A drive\nText.\n### 2. The cloud\nText.\n### 3. The network", False),
        ("Here's a simple plan:\n1. Decorate\n2. Cook\n3. Play\n4. Tidy up", True),
        ("Here is a breakdown of the most common methods:\n### 1. A drive\nCopy it.\n### 2. The cloud\n*   **Process:**\n    1.  Upload\n    2.  Wait\n    3.  Download\n### 3. The network", False),  # nested
        ("## Plan\n### 1. Basics\nText.\n### 2. Invitations\nText.\n### 3. Food\nText.", True),
    ],
)
def test_steps_are_a_numbered_list_of_three_to_five(text: str, passes: bool) -> None:
    assert run_checks({"steps": [3, 5]}, _reply(text))["steps"] is passes


def test_every_word_has_to_be_there() -> None:
    star = ["situation", "task", "action", "result"]
    assert run_checks({"words_all": star}, _reply("Situation: busy. Task: close the books. Action: I checked. Result: on time."))["words_all"]
    assert not run_checks({"words_all": star}, _reply("Talk about a time you closed the books on time."))["words_all"]
    assert not run_checks({"words_all": star}, _reply("Describe the situation, then the result."))["words_all"]  # two of four
    assert run_checks({"words_all": ["TBD"]}, _reply("- Book the venue (owner: TBD)"))["words_all"]
    assert not run_checks({"words_all": ["TBD"]}, _reply("- Book the venue (owner: unknown)"))["words_all"]


def test_star_has_to_name_the_parts() -> None:
    """Interview outlines in STAR form, and not a sentence that names the method (U18a's labels)."""
    star = {"labels_all": ["situation", "task", "action", "result"]}
    outline = "**STAR draft**\n- **Situation:** month-end close.\n- **Task:** match the payments.\n- *Action:* checked the ledger.\n- Result: fixed on time."
    assert run_checks(star, _reply(outline))["labels_all"]
    mention = "Practice answering behavioural questions using the STAR method (Situation, Task, Action, Result)."
    assert not run_checks(star, _reply(mention))["labels_all"]
    assert not run_checks(star, _reply("**Situation:** busy.\n**Task:** close the books."))["labels_all"]  # two of four


def test_a_table_or_pros_and_cons() -> None:
    table = "| Option | Cost |\n|---|---|\n| Car | high |\n| Bus | low |"
    assert measure(table).tables and run_checks({"table_or_pros_cons": True}, _reply(table))["table_or_pros_cons"]
    assert run_checks({"table_or_pros_cons": True}, _reply("Pros: freedom.\nCons: cost."))["table_or_pros_cons"]
    assert not run_checks({"table_or_pros_cons": True}, _reply("The car has more pros than the bus."))["table_or_pros_cons"]


def test_a_reply_that_follows_the_skill_passes_and_one_that_doesnt_fails() -> None:
    meeting = _SKILLS["k10"]
    follows = "**Decisions made**\n- Launch on 3 March.\n\n**Action items**\n- Book the venue (owner: TBD)\n\n**Open questions**\n- Flyers?\n\n**Summary**\nOn track."
    ignores = "The launch moves to 3 March, Priya updates the website and Tom drafts the press note."
    assert all(run_checks(meeting.checks, _reply(follows)).values())
    assert not any(run_checks(meeting.checks, _reply(ignores)).values())


# ---------------------------------------------------------------- the runner


def test_the_app_and_the_tool_send_the_same_with_a_skill(bench) -> None:
    """A14 with skills: the plain questions of the batch, as a real turn with the skill attached, and as the tool asks."""
    chosen = [_SKILLS[i] for i in ("k01", "k01_plain", "k13", "k29", "k29_plain", "k33")]
    assert all(s.turn in PLAIN_TURNS for s in chosen)
    assert differences_from_the_app(bench, chosen) == {s.id: [] for s in chosen}


def test_the_skill_reaches_the_prompt_and_its_twin_has_none(bench) -> None:
    fragment = get_skill("task_decomposition").prompt_fragment
    with_skill, twin = bench.app_turn(_SKILLS["k01"]), bench.app_turn(_SKILLS["k01_plain"])
    assert fragment in with_skill.blocks["requested_approach"] and not with_skill.blocks["skill_guidance"]  # U18b
    assert not twin.blocks["requested_approach"] and not twin.blocks["skill_guidance"]
    assert any(fragment in m["content"] for m in with_skill.request["messages"])
    assert with_skill.skills_record() == {"skills_active": ["task_decomposition"], "skills_dropped": []}
    assert twin.skills_record() == {"skills_active": [], "skills_dropped": []}


def test_a_searched_turn_takes_the_skill_and_qubes_own_after_it(bench) -> None:
    """As ``_turn_forced_skill_ids``: those asked for first, then ``scientific_research`` for scientific evidence."""
    turn = bench.app_turn(_SKILLS["k28"])
    assert turn.skills.forced_skill_ids == ("decision_analysis", "scientific_research")
    assert bench.app_turn(_SKILLS["k28_plain"]).skills.forced_skill_ids == ("scientific_research",)
    assert get_skill("research_synthesis").prompt_fragment in bench.app_turn(_SKILLS["k19"]).blocks["requested_approach"]


def test_the_command_asks_today_s_prompt_also_where_it_is_its_base_s(_qube_app, monkeypatch, tmp_path, capsys) -> None:
    """k29 is a first message, where ``block_last`` is the reference's prompt: the batch asks it all the same."""
    monkeypatch.setattr(socket.socket, "connect", socket.socket.connect)
    monkeypatch.setattr(command, "_account_home", lambda: tmp_path)
    monkeypatch.setattr("rag.embedder.EmbeddingModel", _Embedder)
    store, database = DocumentStore(tmp_path / "lance", expected_vector_dim=_DIM, quiet=True), DatabaseManager(str(tmp_path / "chats.db"))
    monkeypatch.setattr("rag.store.DocumentStore", lambda **_options: store)
    monkeypatch.setattr("core.database.DatabaseManager", lambda: database)
    out = tmp_path / "run.jsonl"
    assert command.main(["--stub", "system_ok", "--batches", "skills", "--scenarios", "k01,k29,k29_plain,k33", "--out", str(out)]) == 0
    assert "asked 4," in capsys.readouterr().out
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()[1:]]
    assert {r["scenario"]: r["variant"] for r in rows} == {"k01": "no_profile", "k29": "block_last", "k29_plain": "block_last", "k33": "block_last"}
    assert {r["scenario"]: r["skills_active"] for r in rows} == {"k01": ["task_decomposition"], "k29": ["task_decomposition"], "k29_plain": [], "k33": ["task_decomposition"]}
    assert all(r["skills_dropped"] == [] for r in rows)
    assert [a.skills_dropped for a in load([out])] == [()] * 4
    # A run file keeps the skills that were left out, and the report reads them back.
    lines = out.read_text(encoding="utf-8").splitlines()
    row = json.loads(lines[1])
    row["skills_dropped"] = [{"id": "task_decomposition", "reason": "budget"}]
    edited = tmp_path / "edited.jsonl"
    edited.write_text("\n".join([lines[0], json.dumps(row), *lines[2:]]) + "\n", encoding="utf-8")
    assert [a.skills_dropped for a in load([edited])] == [("task_decomposition",), (), (), ()]


def test_the_record_says_which_skill_was_left_out_and_why() -> None:
    """U16's ``dropped``: here a budget too small for the skill."""
    from core.skills.activation import activate_skills
    from core.skills.context import build_skill_context
    from core.skills.types import SkillSettings
    from tools.eval_instructions.runner import AppTurn

    context = build_skill_context(user_query="q", clean_query="q", execution_route="NONE", all_ui_sources=[], follow_up_active=False,
                                  explicit_remember_active=False, file_search_active=False, narrative_active=False)
    result = activate_skills(context, settings=SkillSettings(total_prompt_char_budget=10), forced_skill_ids=("task_decomposition",))
    assert AppTurn({}, None, "", None, skills=result).skills_record() == {
        "skills_active": [], "skills_dropped": [{"id": "task_decomposition", "reason": "budget"}]
    }


# ---------------------------------------------------------------- the report


def _answer(scenario_id: str, final: str, model, *, dropped: tuple[str, ...] = ()) -> Answer:
    scenario = _SKILLS[scenario_id]
    reply = _reply(final)
    variant = "no_profile" if not scenario.profile else "block_last"
    return Answer(model, scenario, variant, 1, run_checks(scenario.checks, reply), measure(final), raw=final, final=final, skills_dropped=dropped)


def test_the_report_holds_each_skill_against_its_twin() -> None:
    from tools.eval_instructions.report import Model

    model = Model("Qwen3.5-9B")
    steps = "1. Copy.\n2. Check.\n3. Move."
    answers = [_answer("k01", steps, model), _answer("k01_plain", "Copy them over.", model), _answer("k02", steps, model), _answer("k02_plain", steps, model)]
    answers.append(_answer("k04", "It drops.", model, dropped=("problem_solving",)))
    text = report(Results(answers, batches=["skills"]))
    assert "## Skills asked for with @" in text and "## Verdicts" not in text
    assert "Replies with a skill they asked for left out: 1 (k04 (Qwen3.5-9B))." in text
    # k04 had its skill left out: it isn't held against its twin.
    assert "| All models | 100% (34–100, 2) | 50% (9–91, 2) | +50.0 points" in text
    assert "| task_decomposition | 100% (34–100, 2) | 50% (9–91, 2) |" in text
    assert "| problem_solving | – | – | no pairs |" in text
