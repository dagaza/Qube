"""U18c's measurement in tools/eval_instructions (docs/user_instructions_plan.md, UD97): the skill a question asks for as
a body of 1,000 to 4,000 characters, its own text at the start, in the middle or at the end of harmless lines, in the
app's own requested approach block; its control, whose other lines only state facts; the command's grid; the report's places. No model."""
from __future__ import annotations

import json
import re
import socket

import numpy as np
import pytest

from core.database import DatabaseManager
from core.skills.registry import get_skill, iter_skills
from rag.store import DocumentStore
from tools.eval_instructions import __main__ as command
from tools.eval_instructions.checks import CHECKS, Reply, measure, run_checks
from tools.eval_instructions.report import PLACES, Answer, Model, Results, _place, report
from tools.eval_instructions.runner import Bench, StubEngine
from tools.eval_instructions.scenarios import load_filler, load_scenarios, load_skill_facts, load_skill_filler
from tools.eval_instructions.variants import SKILL_GRID, SKILL_LENGTHS, VARIANTS, long_body, variants_for, with_a_long_skill

_SKILLS = {s.id: s for s in load_scenarios() if s.batch == "skills"}
_ASKED = [s for s in _SKILLS.values() if s.skills]
_DIM = 8
_STEPS = get_skill("task_decomposition").prompt_fragment
_HEAD = "[REQUESTED APPROACH]\nFollow it."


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

    return {layout: make(layout) for layout in ("system_ok", "short_system", "flatten_user", "harmony")}


# ---------------------------------------------------------------- the filler


@pytest.mark.parametrize("load", [load_skill_filler, load_skill_facts])
def test_the_filler_fills_the_longest_skill_and_asks_for_nothing_the_checks_count(load) -> None:
    filler = load()
    others = {*load_filler(), *load_skill_filler(), *load_skill_facts()} - set(filler)
    assert len(set(filler)) == len(filler) and len(others) == sum(map(len, (load_filler(), load_skill_filler(), load_skill_facts()))) - len(filler)
    shortest = min(len(get_skill(s.skills[0]).prompt_fragment) for s in _ASKED)
    assert len("\n".join(filler)) + shortest + 1 >= max(v.skill_length for v in SKILL_LENGTHS)
    # Every word a skill's check looks for, from the questions themselves, and what the other checks count.
    wanted = {
        part
        for scenario in _ASKED
        for check, value in scenario.checks.items()
        if check in ("sections", "words_all", "labels_all")
        for words in value
        for part in words.split("|")
    }
    assert {"assumption", "recommend", "TBD", "situation", "priorit"} <= wanted
    counted = (
        r"steps?\b|\blists?\b|bullet|number|heading|section|table|bold|pros\b|cons\b|trade-off|summar|structur|outline|short|brief|long\b|length|"
        r"concise|detail|sentence|paragraph|source|cite|citation|reference|german|english|language|doctor|medical|not found|invent|repeat|twice"
    )
    asks = re.compile("|".join([counted, *map(re.escape, sorted(wanted))]), re.I)
    assert not [(line, asks.search(line).group()) for line in filler if asks.search(line)]


@pytest.mark.parametrize("load", [load_skill_filler, load_skill_facts])
def test_no_line_of_the_filler_passes_a_skill_s_check_by_itself(load) -> None:
    """A model that copies the filler gets no structure from it."""
    text = "\n".join(load())
    for scenario in _ASKED:
        for check, passed in run_checks(scenario.checks, Reply(text, text, scenario.sources, None)).items():
            assert not (passed and CHECKS[check].kind == "skill"), (scenario.id, check)


def test_the_facts_tell_the_model_nothing_to_do() -> None:
    """The control: no line speaks to the model, of the reader or the user, or starts as an instruction does."""
    speaks = re.compile(r"\b(?:you|your|user|reader|reply|answer|should|must|please|always|never|avoid|use|keep|write|say|when)\b", re.I)
    assert not [line for line in load_skill_facts() if speaks.search(line)]
    assert {line.split()[0] for line in load_skill_facts()} <= {"The", "A", "An", "Tram", "Car", "Tickets", "Each", "It", "Its", "They", "That", "Most", "One", "Only", "Grass"}


# ---------------------------------------------------------------- the long skill


@pytest.mark.parametrize("length", [1000, 2000, 4000])
@pytest.mark.parametrize("at", ["start", "middle", "end"])
def test_the_body_has_the_length_and_the_skill_s_text_once_at_its_place(length, at) -> None:
    filler = load_skill_filler()
    for skill in iter_skills():
        lines = long_body(skill.prompt_fragment, length, at, filler).split("\n")
        assert length - 100 < len("\n".join(lines)) <= length, skill.id
        assert lines.count(skill.prompt_fragment) == 1 and [x for x in lines if x != skill.prompt_fragment] == list(filler[: len(lines) - 1])
        where = lines.index(skill.prompt_fragment)
        assert where == {"start": 0, "middle": (len(lines) - 1) // 2, "end": len(lines) - 1}[at], skill.id


def test_only_the_first_skill_asked_for_gets_long_and_the_other_lines_stay() -> None:
    scenario = _SKILLS["k28"]  # decision_analysis, and Qube's own scientific_research after it
    first, second = (f"[{s.name}] {s.prompt_fragment}" for s in map(get_skill, ("decision_analysis", "scientific_research")))
    blocks = {"requested_approach": f"{_HEAD}\n{first}\n{second}", "persona": "You are Qube."}
    longer = with_a_long_skill(blocks, scenario, 1000, "start")
    text = longer["requested_approach"]
    assert text.startswith(f"{_HEAD}\n{first}\n") and text.endswith(f"\n{second}")
    assert text.removeprefix(f"{_HEAD}\n[Decision analysis] ").removesuffix(f"\n{second}") == long_body(get_skill("decision_analysis").prompt_fragment, 1000, "start", load_skill_filler())
    assert longer["persona"] == "You are Qube." and blocks["requested_approach"] == f"{_HEAD}\n{first}\n{second}"  # a copy


@pytest.mark.parametrize("block", ["", _HEAD, f"{_HEAD}\n[Scientific research] Weigh the papers.", f"{_HEAD}\n[Decision analysis] A.\n[Decision analysis] B."])
def test_a_block_without_the_skill_s_line_is_an_error(block) -> None:
    """A skill that was left out can't be measured as a long one."""
    with pytest.raises(ValueError, match="k28: the app's block has no line for Decision analysis"):
        with_a_long_skill({"requested_approach": block}, _SKILLS["k28"], 1000, "start")


@pytest.mark.parametrize("layout", ["system_ok", "short_system", "flatten_user", "harmony"])
def test_every_long_prompt_is_the_app_s_with_the_skill_s_line_replaced(benches, layout) -> None:
    """For each question of the batch, with sources, with the user's instructions and without, in the grid's five forms and the control's two."""
    bench = benches[layout]
    for scenario in _ASKED:
        app, *grid = variants_for(scenario, harmony=bench.harmony, requested="lengths")
        grid += variants_for(scenario, harmony=bench.harmony, requested="facts")[1:]
        messages = bench.question(scenario, app).prompt.messages
        skill = get_skill(scenario.skills[0])
        # The skill's whole line: with sources, research_synthesis adds a sentence to its text.
        (rule,) = re.findall(rf"^\[{re.escape(skill.name)}\] (.+)$", "\n".join(m["content"] for m in messages), re.M)
        assert rule.startswith(skill.prompt_fragment), scenario.id
        for variant in grid:
            body = long_body(rule, variant.skill_length, variant.rule_at, load_skill_facts() if "facts" in variant.name else load_skill_filler())
            expected = [{**m, "content": m["content"].replace(rule, body)} for m in messages]
            assert bench.question(scenario, variant).prompt.messages == expected, (scenario.id, variant.name)


# ---------------------------------------------------------------- what runs


def test_the_grid_is_each_length_in_the_middle_and_the_longest_at_both_ends() -> None:
    """UD97. The app's own prompt comes first: the baseline."""
    forms = ["skill_1000_middle", "skill_2000_middle", "skill_4000_start", "skill_4000_middle", "skill_4000_end"]
    assert [f"skill_{length}_{place}" for length, place in SKILL_GRID] == forms

    def names(scenario_id: str, *, harmony: bool) -> list[str]:
        return [v.name for v in variants_for(_SKILLS[scenario_id], harmony=harmony, requested="lengths")]

    assert names("k01", harmony=False) == names("k01", harmony=True) == ["no_profile", *forms]
    assert names("k33", harmony=False) == ["block_last", *(f"block_last_{form}" for form in forms)]
    assert names("k33", harmony=True) == ["reference", *(f"reference_{form}" for form in forms)]
    assert names("k01_plain", harmony=False) == []  # its prompt has no skill
    assert all((v.skill_length, v.rule_at) in SKILL_GRID for s in _ASKED for v in variants_for(s, harmony=False, requested="lengths")[1:])


def test_the_control_is_the_shortest_and_the_longest_with_facts() -> None:
    def names(scenario_id: str, *, harmony: bool) -> list[str]:
        return [v.name for v in variants_for(_SKILLS[scenario_id], harmony=harmony, requested="facts")]

    assert names("k01", harmony=False) == ["no_profile", "skill_facts_1000_middle", "skill_facts_4000_middle"]
    assert names("k33", harmony=False) == ["block_last", "block_last_skill_facts_1000_middle", "block_last_skill_facts_4000_middle"]
    assert names("k33", harmony=True)[1:] == ["reference_skill_facts_1000_middle", "reference_skill_facts_4000_middle"]
    assert names("k01_plain", harmony=False) == []


def test_the_command_asks_the_grid_and_reuses_the_baseline(_qube_app, monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.setattr(socket.socket, "connect", socket.socket.connect)
    monkeypatch.setattr(command, "_account_home", lambda: tmp_path)
    monkeypatch.setattr("rag.embedder.EmbeddingModel", _Embedder)
    store, database = DocumentStore(tmp_path / "lance", expected_vector_dim=_DIM, quiet=True), DatabaseManager(str(tmp_path / "chats.db"))
    monkeypatch.setattr("rag.store.DocumentStore", lambda **_options: store)
    monkeypatch.setattr("core.database.DatabaseManager", lambda: database)
    out = tmp_path / "run.jsonl"

    def run(scenarios: str, requested: str) -> str:
        assert command.main(["--stub", "system_ok", "--batches", "skills", "--scenarios", scenarios, "--requested", requested, "--out", str(out)]) == 0
        return capsys.readouterr().out

    assert "asked 1," in run("k01", "b")  # U18b's B is the app's prompt since
    assert "asked 11," in run("k01,k01_plain,k29", "lengths")  # k29 is a first message with a profile: its long forms run too
    rows = [row for row in map(json.loads, out.read_text(encoding="utf-8").splitlines()) if "variant" in row]  # each run adds a header
    assert len({r["sha"] for r in rows}) == 12
    assert {r["variant"] for r in rows if r["scenario"] == "k29"} == {"block_last", *(f"block_last_skill_{n}_{p}" for n, p in SKILL_GRID)}
    assert "asked 0," in run("k01,k01_plain,k29", "lengths")  # a stopped run goes on where it stopped
    assert "asked 4," in run("k01,k01_plain,k29", "facts")  # the control, in the same file: the baseline isn't asked again


# ---------------------------------------------------------------- the report


def test_each_long_skill_has_a_place_of_its_own_in_the_report() -> None:
    assert {_place(v.name) for v in SKILL_LENGTHS} == {f"skill_{facts}{n}_{p}" for facts in ("", "facts_") for n in (1000, 2000, 4000) for p in ("start", "middle", "end")} <= set(PLACES)
    assert _place("block_last_skill_4000_end") == _place("reference_skill_4000_end") == "skill_4000_end"
    assert _place("block_last") == "" and _place("requested_b_firm") == "b_firm"
    assert PLACES["skill_4000_middle"] == "A skill of 4,000 characters, its text in the middle"
    assert _place("block_last_skill_facts_4000_middle") == "skill_facts_4000_middle"
    assert PLACES["skill_facts_4000_middle"] == "A skill of 4,000 characters, the rest facts, its text in the middle"
    assert len(set(PLACES.values())) == len(PLACES)


def test_the_report_holds_each_long_skill_against_the_app_s_prompt() -> None:
    steps = "1. Copy.\n2. Check.\n3. Move."

    def answer(scenario_id: str, final: str, variant: str) -> Answer:
        scenario = _SKILLS[scenario_id]
        return Answer(Model("Qwen3.5-9B"), scenario, variant, 1, run_checks(scenario.checks, Reply(final, final, scenario.sources, None)), measure(final), raw=final, final=final)

    answers = [answer(i, steps, "no_profile") for i in ("k01", "k02")]
    answers += [answer("k01", steps, "skill_4000_middle"), answer("k02", "Copy them over.", "skill_4000_middle")]
    answers += [answer(i, steps, "skill_1000_middle") for i in ("k01", "k02")]
    text = report(Results(answers, batches=["skills"]))
    short, long = (text.index(f"A skill of {n} characters, its text in the middle:") for n in ("1,000", "4,000"))
    assert short < long
    assert "| All models | 100% (34–100, 2) | 100% (34–100, 2) | 0.0 points" in text[short:long].replace("+0.0", "0.0")
    assert "| All models | 50% (9–91, 2) | 100% (34–100, 2) | -50.0 points" in text[long:].replace("−", "-")
    assert "| A skill of 4,000 characters, its text in the middle | The app's prompt | Difference |" in text


def test_the_long_variants_are_only_for_the_skills_batch() -> None:
    names = {v.name for v in SKILL_LENGTHS}
    assert len(names) == 54 and names <= set(VARIANTS)
    ordinary = {v.name for s in load_scenarios() for harmony in (False, True) for v in variants_for(s, harmony=harmony)}
    assert not names & ordinary
