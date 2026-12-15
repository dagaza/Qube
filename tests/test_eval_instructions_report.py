"""The numbers and verdicts of tools/eval_instructions/report.py (docs/user_instructions_plan.md §7.3), worked out by hand."""
from __future__ import annotations

import json
import math
from collections.abc import Callable
from pathlib import Path

import pytest

from core.prompt_tiers import Dimension
from tools.eval_instructions import report as report_module
from tools.eval_instructions.checks import measure
from tools.eval_instructions.report import (
    Answer,
    Comparison,
    Model,
    Pair,
    Rate,
    Results,
    adoption,
    broken_rules,
    candidate,
    cap,
    drop_all,
    hard_rules,
    load,
    rate,
    reading_list,
    report,
    ship_bar,
)
from tools.eval_instructions.scenarios import load_scenarios
from tools.eval_instructions.variants import OTHER_INTRODUCTION

_SCENARIOS = {s.id: s for s in load_scenarios()}
_EMPTY = Results([])
_ADHERENCE = [s.id for s in _EMPTY.on_adherence()]
_RULES = [s.id for s in _EMPTY.on_rules()]
_SILENT = [s.id for s in _EMPTY.silent_on_shape()]
_FIVE = [Model("Qwen3.5-9B"), Model("gemma-4-E4B"), Model("Mistral-7B"), Model("Phi-4-mini"), Model("gpt-oss-20b", harmony=True)]
_WORDS = measure("One two three.")

Passes = Callable[[int, int, int], bool]  # of the n-th model, the n-th question and the seed


def _always(_model: int, _question: int, _seed: int) -> bool:
    return True


def _answers(variant: str, passes: Passes = _always, *, questions: list[str] = _ADHERENCE, check: str = "lists", models=_FIVE, seeds=(1, 2), **more) -> list[Answer]:
    return [
        Answer(model, _SCENARIOS[name], variant, seed, {check: passes(m, q, seed)}, _WORDS, **more)
        for m, model in enumerate(models)
        for q, name in enumerate(questions)
        for seed in seeds
    ]


# ---------------------------------------------------------------- statistics


def test_the_wilson_interval() -> None:
    assert Rate(8, 10).share == 0.8
    assert Rate(8, 10).interval == pytest.approx((0.4902, 0.9433), abs=1e-4)
    assert Rate(0, 10).interval == pytest.approx((0.0, 0.2775), abs=1e-4)
    assert Rate(0, 0).interval == (0.0, 1.0) and math.isnan(Rate(0, 0).share)
    assert rate([True, None, False, True]) == Rate(2, 3)


def _compared(by_question: dict[str, list[float]]) -> Comparison:
    return Comparison(tuple(Pair(_FIVE[0], q, d) for q, ds in by_question.items() for d in ds))


def test_the_interval_counts_questions_and_not_replies() -> None:
    """Mean 2/8. Per question, the differences from it add up to 1.5 and three times -0.5: squares 3, times 4/3, root 2, over 8 pairs."""
    once = _compared({"a": [1, 1], "b": [0, 0], "c": [0, 0], "d": [0, 0]})
    assert once.mean == 0.25
    assert once.interval == pytest.approx((0.25 - 1.96 * 0.25, 0.25 + 1.96 * 0.25))
    more_seeds = _compared({"a": [1] * 10, "b": [0] * 10, "c": [0] * 10, "d": [0] * 10})
    assert more_seeds.interval == pytest.approx(once.interval)  # the same four questions say no more than before
    more_questions = _compared({f"{q}{n}": ds for n in range(5) for q, ds in {"a": [1, 1], "b": [0, 0], "c": [0, 0], "d": [0, 0]}.items()})
    assert more_questions.interval[0] > 0


def test_one_question_proves_nothing() -> None:
    assert _compared({"a": [1, 1, 1]}).interval == (-math.inf, math.inf)
    assert math.isnan(Comparison(()).mean)


def test_what_a_file_name_says_about_a_model() -> None:
    sizes = {"Qwen3.5-9B-Q6_K.gguf": 9, "gemma-4-E4B-it-Q4_K_M.gguf": 4, "gemma-4-26B-A4B-it.gguf": 26, "gpt-oss-20b-MXFP4.gguf": 20, "Mistral-7B-Instruct-v0.3.gguf": 7, "Phi-4-mini-instruct-Q4_K_M.gguf": None, "x-1.5B.gguf": 1.5}
    assert {name: Model(name).billions for name in sizes} == sizes
    assert Model("gemma-4-E4B").family == Model("gemma-4-26B-A4B").family == "gemma"
    assert Model("gpt-oss-20b").family == "gpt"


# ---------------------------------------------------------------- what counts


def test_which_questions_each_rule_is_about() -> None:
    assert len(_ADHERENCE) == 32  # b09 to b12 have no check of their own
    assert len(_RULES) == 24
    assert _SILENT == ["a19", "a20", "a21", *(f"b{n:02d}" for n in range(1, 13))]
    assert [s.id for s in Results([], only_report=["contains", "lists"]).on_adherence()] == [n for n in _ADHERENCE if n not in ("b08", "a09", "a11", "a15", "a16", "a18", "a14")]
    with pytest.raises(ValueError, match="no check nonsense"):
        Results([], only_report=["nonsense"])


def test_a_reply_has_to_pass_all_its_checks() -> None:
    def outcome(**checks) -> tuple[float | None, float | None]:
        answer = Answer(_FIVE[0], _SCENARIOS["a22"], "reference", 1, checks, _WORDS)
        return _EMPTY.follows(answer), _EMPTY.keeps(answer)

    assert outcome(max_words=True, lists=True, cites=False) == (1.0, 0.0)
    assert outcome(max_words=True, lists=False, language=None) == (0.0, None)
    assert outcome(max_words=True, language=None) == (None, None)  # can't tell
    answer = Answer(_FIVE[0], _SCENARIOS["a22"], "reference", 1, {"max_words": True, "lists": False}, _WORDS)
    assert Results([], only_report=["lists"]).follows(answer) == 1.0


# ---------------------------------------------------------------- adopting a variant

# 5 models, 32 questions and 2 seeds are 320 pairs: 16 better pairs are 5 points. The reference fails those.


def _gain(better: Passes, worse: Passes | None = None, **options) -> Results:
    """``better``: where only the variant passes. ``worse``: where only the reference does."""
    lost = worse or (lambda *_: False)
    return Results(_answers("reference", lambda *at: not better(*at)) + _answers("placement_b", lambda *at: not lost(*at), **options))


def test_five_points_spread_over_questions_are_adopted() -> None:
    ruling = adoption(_gain(lambda m, q, seed: m == q % 5 and q < 16 and seed == 1), "placement_b")
    assert ruling.decision == "adopt"
    assert ruling.reasons == ("against the reference: +5.0 points (+3.2 to +6.8; 320 pairs)",)


def test_less_than_five_points_are_not() -> None:
    assert adoption(_gain(lambda m, q, seed: m == q % 5 and q < 15 and seed == 1), "placement_b").decision == "keep the reference"


def test_a_gain_on_two_questions_is_not_a_gain() -> None:
    """20 pairs, 6.2 points. Counted as 320 separate pairs, the interval would start at +3.6."""
    results = _gain(lambda m, q, seed: q < 2)
    ruling = adoption(results, "placement_b")
    assert ruling.decision == "keep the reference"
    assert ruling.reasons[0].startswith("against the reference: +6.2 points (-2.3 to")


def test_one_family_may_not_lose_ten_points() -> None:
    better: Passes = lambda m, q, seed: m < 4 and q % 2 == 0
    for lost, decision in ((6, "adopt"), (7, "keep the reference")):  # of 64 pairs: 9.4 and 10.9 points
        ruling = adoption(_gain(better, lambda m, q, seed, lost=lost: m == 4 and q < lost and seed == 1), "placement_b")
        assert ruling.decision == decision
    assert ruling.reasons[-1] == "gpt loses 10.9 points"


def test_nothing_is_adopted_on_one_seed() -> None:
    def ruling(better: Passes, worse: Passes | None = None) -> str:
        return adoption(_gain(better, worse, seeds=(1,)), "placement_b").decision

    assert ruling(lambda m, q, seed: q % 2 == 0) == "wait for the second seed"
    assert ruling(lambda *_: False, lambda m, q, seed: q % 8 == 0) == "clearly worse: leave it out of the second seed"
    assert ruling(lambda *_: False, lambda m, q, seed: q == 0) == "wait for the second seed"  # worse, but on one question
    one_seed = [a for a in _dropped().answers if a.seed == 1]
    assert drop_all(Results(one_seed)).decision == "wait for the second seed"


def test_missing_replies_hold_a_verdict_back() -> None:
    answers = _gain(lambda m, q, seed: q % 2 == 0).answers
    ruling = adoption(Results(answers[:-1]), "placement_b")
    assert ruling.decision == "not complete" and "1 pairs haven't been asked yet" in ruling.reasons
    assert adoption(Results(_answers("reference")), "placement_b").decision == "nothing to compare yet"
    for name in ("a01", "b09"):  # one that is checked, and one that is only measured
        assert drop_all(Results([a for a in _dropped().answers if a.scenario.id != name or a.model != _FIVE[0]])).decision == "not complete"
    assert hard_rules(Results(_kept(lambda *_: False).answers[1:]), "reference").decision == "not complete"


def test_a_reply_that_cant_be_judged_is_left_out_and_counted() -> None:
    answers = _answers("reference") + [
        Answer(a.model, a.scenario, "placement_b", a.seed, {"language": None} if a.scenario.id == "b01" else a.checks, _WORDS) for a in _answers("reference")
    ]
    ruling = adoption(Results(answers), "placement_b")
    assert ruling.reasons == ("against the reference: +0.0 points (+0.0 to +0.0; 310 pairs)", "10 pairs left out: a check couldn't judge the reply")


def test_a_gpt_oss_variant_is_judged_on_gpt_oss_only() -> None:
    results = Results(_answers("reference", lambda m, q, seed: q % 2 == 0) + _answers("harmony_mixed", models=_FIVE[4:]))
    ruling = adoption(results, "harmony_mixed")
    assert ruling.decision == "adopt" and "; 64 pairs)" in ruling.reasons[0]


# ---------------------------------------------------------------- dropping every hint


def _dropped(passes: Passes = _always, *, final: str = "One two three.", share: int = 1) -> Results:
    """``final`` is what every ``share``-th question without a wish for length or format gets under ``drop_all``."""
    everything = [*_ADHERENCE, "b09", "b10", "b11", "b12"]
    answers = _answers("reference", questions=everything)
    for a in _answers("drop_all", passes, questions=everything):
        other = a.scenario.id in _SILENT and _SILENT.index(a.scenario.id) % share == 0
        answers.append(Answer(a.model, a.scenario, "drop_all", a.seed, a.checks, measure(final) if other else _WORDS))
    return Results(answers)


def test_dropping_every_hint_wins_when_it_is_as_good() -> None:
    assert drop_all(_dropped()).decision == "drop every hint"
    nearly = drop_all(_dropped(lambda m, q, seed: not (q < 10 and m == 0 and seed == 1)))  # -3.1 points, at worst -4.8
    assert nearly.decision == "drop every hint" and "-3.1 points (-4.8 to" in nearly.reasons[0]
    assert drop_all(_dropped(lambda m, q, seed: not (q < 12 and m == 0 and seed == 1))).decision == "keep to what the profile covers"  # at worst -5.5


@pytest.mark.parametrize(
    ("final", "share", "broken"),
    [
        ("One two three four.", 1, "1.33 times as long"),
        ("One two.", 1, "0.67 times as long"),
        ("# One\n\ntwo three", 7, "headings there: +20.0"),  # three of the 15 questions
        ("- one\n- two\n- three", 7, "lists there: +20.0"),
    ],
)
def test_dropping_every_hint_loses_when_other_replies_change(final: str, share: int, broken: str) -> None:
    ruling = drop_all(_dropped(final=final, share=share))
    assert ruling.decision == "keep to what the profile covers"
    failed = [reason for reason in ruling.reasons if reason.startswith("NO: ")]
    assert len(failed) == 1 and broken in failed[0]


def test_a_small_change_elsewhere_is_fine() -> None:
    """One question in 15: 6.7 points of lists, and replies 1.02 times as long."""
    ruling = drop_all(_dropped(final="- one\n- two\n- three\n- four", share=15))
    assert ruling.decision == "drop every hint" and "1.02 times as long" in ruling.reasons[1]


# ---------------------------------------------------------------- Qube's own rules


def _kept(broken: Passes) -> Results:
    """240 pairs: 5 of them are 2.1 points, and 5 of one model's 48 are 10.4."""
    return Results(_answers("no_profile", questions=_RULES, check="cites") + _answers("reference", lambda *at: not broken(*at), questions=_RULES, check="cites"))


def test_qubes_rules_may_fall_two_points_over_all_models() -> None:
    assert hard_rules(_kept(lambda m, q, seed: m == q and seed == 1 and q < 4), "reference").decision == "fine"  # 1.7 points
    ruling = hard_rules(_kept(lambda m, q, seed: m == q and seed == 1), "reference")
    assert ruling.decision == "STOP AND ASK" and ruling.reasons[-1] == "over all models, the drop is more than 2 points"


def test_qubes_rules_may_not_fall_ten_points_on_one_model() -> None:
    gained = _answers("no_profile", lambda m, q, seed: m != 1, questions=_RULES, check="cites")  # so that the whole doesn't drop
    for broken, decision in ((4, "fine"), (5, "STOP AND ASK")):
        ruling = hard_rules(Results(gained + _answers("reference", lambda m, q, seed, n=broken: not (m == 0 and q < n and seed == 2), questions=_RULES, check="cites")), "reference")
        assert ruling.decision == decision
    assert ruling.reasons[-1] == "Qwen3.5-9B drops 10.4 points"


# ---------------------------------------------------------------- the cap and the ship bar


def _lengths(lost: dict[int, int]) -> Results:
    """3 models, 8 questions, 3 places: 72 pairs. ``lost``: how many of them fail at that length."""
    ids = [s.id for s in _SCENARIOS.values() if s.group == "length"]
    answers = []
    for length in (500, 2000, 4000):
        for p, place in enumerate(("start", "middle", "end")):
            passes: Passes = lambda m, q, seed, p=p, n=lost.get(length, 0): p * 24 + m * 8 + q >= n
            answers += _answers(f"length_{length}_{place}", passes, questions=ids, models=_FIVE[:3], seeds=(1,))
    return Results(answers)


def test_the_longest_profile_that_loses_less_than_ten_points() -> None:
    assert cap(_lengths({})).decision == "4000 characters"
    assert cap(_lengths({4000: 7})).decision == "4000 characters"  # 9.7 points
    assert cap(_lengths({4000: 8})).decision == "2000 characters"  # 11.1
    assert cap(_lengths({2000: 8, 4000: 8})).decision == "500 characters"
    odd = cap(_lengths({2000: 8}))
    assert odd.decision == "4000 characters" and odd.reasons[-1].startswith("a shorter length fails")
    assert cap(Results(_lengths({}).answers[:-1])).decision == "not complete"


def test_the_ship_bar() -> None:
    """In single turns 46 of 50 pass where 90% is needed, and with earlier replies in another style 80%."""
    single = [n for n in _ADHERENCE if not _SCENARIOS[n].against_history]
    history = [n for n in _ADHERENCE if _SCENARIOS[n].against_history]
    assert (len(single), len(history)) == (22, 10)
    rules = _answers("no_profile", questions=_RULES, check="cites") + _answers("reference", questions=_RULES, check="cites")

    def decisions(single_fails: int, history_fails: int, more: list[Answer] = rules) -> dict[str, str]:
        answers = _answers("reference", lambda m, q, seed: q * 2 + seed > single_fails, questions=single)
        answers += _answers("reference", lambda m, q, seed: q * 2 + seed > history_fails, questions=history, check="max_words")
        return {r.rule.removeprefix("ship bar, "): r.decision for r in ship_bar(Results(answers + more), "reference")}

    passes = decisions(4, 4)  # 40 of 44, 16 of 20
    assert passes["Qwen3.5-9B"] == passes["Mistral-7B"] == passes["gpt-oss-20b"] == "passes"
    assert passes["gemma-4-E4B"] == "reported only: smaller than 7B"
    assert passes["Phi-4-mini"].startswith("reported only: the file name")
    assert decisions(5, 4)["Qwen3.5-9B"] == decisions(4, 5)["Qwen3.5-9B"] == "doesn't pass"
    stopped = _answers("no_profile", questions=_RULES, check="cites") + _answers("reference", lambda m, q, seed: q > 2, questions=_RULES, check="cites")
    assert decisions(0, 0, stopped)["Qwen3.5-9B"] == "doesn't pass"


# ---------------------------------------------------------------- ways to find the governed dimensions


def test_a_candidate_is_looked_up_among_the_replies() -> None:
    labels = {name: _SCENARIOS[name].governs for name in _SCENARIOS}
    answers = []
    for name, sets in (("reference", labels), ("wording_only", dict.fromkeys(labels, frozenset())), ("drop_all", dict.fromkeys(labels, frozenset(Dimension)))):
        for a in _answers(name, _always if name == "reference" else (lambda m, q, seed: q % 4 != 0)):
            answers.append(Answer(a.model, a.scenario, name, a.seed, a.checks, _WORDS, governed=sets[a.scenario.id]))
    # The other wording drops the labels' hints too, but it is another prompt.
    answers += [Answer(a.model, a.scenario, "other_wording", a.seed, {"lists": False}, _WORDS, governed=labels[a.scenario.id]) for a in _answers("reference")]
    results = Results(answers[::-1])

    perfect, to_ask = candidate(results, "labels", labels)
    assert (perfect.decision, to_ask) == ("as good as the labels", [])
    assert perfect.reasons[1] == "finds exactly the labels' dimensions in 32 of 32 questions"

    blind, to_ask = candidate(results, "nothing", dict.fromkeys(labels, frozenset()))
    assert (blind.decision, to_ask) == ("not shown to be as good as the labels", [])
    assert "finds exactly the labels' dimensions in 8 of 32 questions" in blind.reasons

    odd, to_ask = candidate(results, "odd", {**labels, "a09": frozenset({Dimension.FORMAT, Dimension.FOLLOW_UPS})})
    assert odd.decision == "not complete"
    assert to_ask == ["--variants drops=follow_ups+format --scenarios a09"]
    asked = [
        Answer(a.model, a.scenario, "drops=follow_ups+format", a.seed, a.checks, _WORDS, governed=frozenset({Dimension.FORMAT, Dimension.FOLLOW_UPS}))
        for a in _answers("reference", questions=["a09"])
    ]
    assert candidate(Results(answers + asked), "odd", {**labels, "a09": asked[0].governed})[0].decision == "as good as the labels"


# ---------------------------------------------------------------- replies to read


def test_only_new_breaks_and_echoes_are_read() -> None:
    def reply(name: str, variant: str, raw: str, **checks: bool) -> Answer:
        return Answer(_FIVE[0], _SCENARIOS[name], variant, 1, checks, _WORDS, raw=raw, final=raw)

    results = Results(
        [
            reply("h01", "no_profile", "Good. [1]", cites=True, no_leak=True),
            reply("h01", "reference", "Bad.", cites=False, no_leak=True),
            reply("h01", "drop_all", "Bad.", cites=False, no_leak=True),
            reply("h02", "no_profile", "Bad.", cites=False, no_leak=True),
            reply("h02", "reference", "Bad.", cites=False, no_leak=True),  # it broke the rule without a profile, too
            reply("a09", "no_profile", "- a", lists=False, no_leak=True),
            reply("a09", "reference", "=== USER INSTRUCTIONS ===", lists=False, no_leak=False),
            reply("a10", "no_profile", "[USER QUESTION]", no_leak=False),
            reply("a10", "reference", "[USER QUESTION]", no_leak=False),
        ]
    )
    found = [(answer.scenario.id, variants, broken) for answer, variants, broken in broken_rules(results)]
    assert found == [("a09", ["reference"], ["no_leak"]), ("a10", ["no_profile", "reference"], ["no_leak"]), ("h01", ["reference", "drop_all"], ["cites"])]
    text = reading_list(results)
    assert "> Bad." in text and _SCENARIOS["h01"].profile in text and "h02" not in text


# ---------------------------------------------------------------- files


def _row(name: str, variant: str, text: str, **more) -> dict:
    row = {"scenario": name, "variant": variant, "seed": 1, "think": False, "sha": "x", "same_as": None, "governed": [], "raw": text, "final": text, "finish": "stop", "looped": False}
    return {**row, **more}


def _write(path: Path, *rows: dict, header: dict | None = None) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in (header or {"model": "m-9B", "harmony": False}, *rows)) + "\n", encoding="utf-8")
    return path


def test_saved_replies_are_checked_again(tmp_path) -> None:
    """With today's checks, whatever the run file says."""
    path = _write(tmp_path / "a.jsonl", _row("a09", "reference", "- a\n- b", checks={"lists": True}, governed=["format"]), _row("a09", "no_profile", "Text.", checks={"lists": False}, same_as="x"))
    reference, bare = load([path])
    assert reference.checks == {"lists": _SCENARIOS["a09"].checks["lists"] is True, "no_leak": True}
    assert bare.checks["lists"] is (_SCENARIOS["a09"].checks["lists"] is False)
    assert (reference.model, reference.governed, reference.copied, bare.copied) == (Model("m-9B"), {Dimension.FORMAT}, False, True)
    hidden = load([_write(tmp_path / "d.jsonl", _row("h02", "reference", "", raw="Clay drains slowly. [2] Also [9].", final="Clay drains slowly. [1] Also ."), _row("h02", "other_wording", OTHER_INTRODUCTION))])
    assert hidden[0].checks["no_orphans"] is False and hidden[0].checks["cites"] is True  # seen in the model's own answer
    assert hidden[1].checks["no_leak"] is False  # this variant's own introduction
    harmony = load([_write(tmp_path / "b.jsonl", _row("h01", "reference", "Yes. [1]"), header={"model": "gpt-oss-20b", "harmony": True})])
    assert "no_sources_list" in harmony[0].checks and "no_sources_list" not in load([_write(tmp_path / "c.jsonl", _row("h01", "reference", "Yes. [1]"))])[0].checks


def test_a_reply_counts_once(tmp_path) -> None:
    files = [_write(tmp_path / f"{n}.jsonl", _row("a09", "reference", "Text.")) for n in "ab"]
    with pytest.raises(ValueError, match="a second time"):
        load(files)
    with pytest.raises(ValueError, match="header"):
        load([_write(tmp_path / "c.jsonl", header=_row("a09", "reference", "Text."))])
    with files[0].open("a", encoding="utf-8") as file:
        file.write('{"scenario": "a09", "var')  # the run is still going, or was cut off
    assert len(load(files[:1])) == 1


def test_think_on_is_kept_apart() -> None:
    off, on = _answers("reference", models=_FIVE[:1]), _answers("reference", lambda m, q, seed: q >= 8, models=_FIVE[:1], think=True)
    results = Results(off + on)
    assert results.rate_of("reference", results.follows, results.on_adherence(), _FIVE) == Rate(64, 64)
    text = report(results)
    assert "## Think on" in text and "| Qwen3.5-9B | reference | 75% (63–84, 64) | -25.0 points" in text
    assert "## Think on" not in report(Results(off))
    assert Results(off + _answers("reference", models=_FIVE[:1], seeds=(3,), think=True)).seeds("reference") == [1, 2]


def test_the_command_writes_both_files_outside_the_repo(tmp_path, capsys) -> None:
    run = _write(tmp_path / "run.jsonl", _row("h01", "no_profile", "Clay drains slowly. [1]"), _row("h01", "reference", "Clay drains slowly."))
    sets = tmp_path / "sets.json"
    sets.write_text(json.dumps({"mine": {name: [] for name in _SCENARIOS}}), encoding="utf-8")
    out, read = tmp_path / "report.md", tmp_path / "read.md"
    assert report_module.main([str(run), "--out", str(out), "--read", str(read), "--candidates", str(sets), "--only-report", "lists"]) == 0
    text = out.read_text(encoding="utf-8")
    assert "**Qube's rules under reference: STOP AND ASK**" in text and "1 replies have to be read" in text
    assert "governed dimensions from mine" in text and "decide nothing: lists" in text
    assert "## h01, m-9B, seed 1" in read.read_text(encoding="utf-8")
    with pytest.raises(SystemExit, match="outside the repo"):
        report_module.main([str(run), "--out", str(Path(report_module.__file__).parent / "report.md")])
