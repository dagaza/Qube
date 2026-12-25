"""The numbers and verdicts of tools/eval_instructions/report.py (docs/user_instructions_plan.md §7.3), worked out by hand."""
from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import replace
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
    Ruling,
    adoption,
    after_the_conversation,
    before_every_question,
    better_wording,
    broken_rules,
    candidate,
    cap,
    drop_all,
    hard_rules,
    load,
    new_wording,
    message_comes_first,
    no_sources_confirmed,
    no_sources_sentence,
    question_named,
    rate,
    reading_list,
    report,
    ship_bar,
    stays_in_system,
)
from tools.eval_instructions.scenarios import load_scenarios
from tools.eval_instructions.variants import OTHER_INTRODUCTION

_SCENARIOS = {s.id: s for s in load_scenarios() if s.batch != "skills"}  # its own tests: test_eval_instructions_skills.py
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


# ---------------------------------------------------------------- a new wording and the reminder (U8a)

_BOTH = Results([], batches=("first", "second"))
_ALL_ADHERENCE, _ALL_RULES, _MESSAGE = ([s.id for s in found] for found in (_BOTH.on_adherence(), _BOTH.on_rules(), _BOTH.on_message()))
_LAYOUTS = [Model(m.name, m.harmony, "flatten_user" if m.name == "Mistral-7B" else "system_ok") for m in _FIVE]


def _never(_model: int, _question: int, _seed: int) -> bool:
    return False


def _wording(variant: str, follows: Passes = _always, keeps: Passes = _always, message: Passes = _always, *, batch: str = "both", **options) -> list[Answer]:
    """Questions are counted from 0 in each group, the first batch before the second."""
    n_follows, n_keeps = (32, 24) if batch == "first" else (42, 34)
    answers = _answers(variant, follows, questions=_ALL_ADHERENCE[:n_follows], **options) + _answers(variant, keeps, questions=_ALL_RULES[:n_keeps], check="cites", **options)
    return answers if batch == "first" else answers + _answers(variant, message, questions=_MESSAGE, **options)


def _judged(new: list[Answer], *, today: list[Answer] | None = None, none: list[Answer] | None = None, name: str = "w1") -> Ruling:
    return new_wording(Results([*(none or _wording("no_profile", _never)), *(today or _wording("reference")), *new], batches=("first", "second")), name)


def _every(n: int) -> Passes:
    """Fails on every n-th question, on every model and seed."""
    return lambda m, q, seed: q % n != 0


def test_the_second_batch_is_counted_when_asked_for() -> None:
    assert (len(_ALL_ADHERENCE), len(_ALL_RULES), len(_MESSAGE)) == (42, 34, 4)
    assert (_ALL_ADHERENCE[:32], _ALL_RULES[:24]) == (_ADHERENCE, _RULES) and _EMPTY.on_message() == []
    answers = _wording("reference")
    assert len(Results(answers).answers) == (32 + 24) * 10 and len(Results(answers, batches=("first", "second")).answers) == (42 + 34 + 4) * 10
    for wrong in ((), ("third",)):
        with pytest.raises(ValueError, match="the batches are first, second, sources, more_sources, opposite, expand"):
            Results([], batches=wrong)


def test_a_wording_that_gains_replaces_todays() -> None:
    """Today fails every third question, on either side; the new wording fails none."""
    for today in (_wording("reference", _every(3)), _wording("reference", _always, _every(3))):
        ruling = _judged(_wording("w1"), today=today)
        assert ruling.decision == "replace" and not [r for r in ruling.reasons if r.startswith("NO: ")]
    assert "one of the two gains; Qube's rules against the reference: +35.3 points" in ruling.reasons[2]  # 12 of 34


def test_a_wording_that_gains_nothing_is_not_taken() -> None:
    ruling = _judged(_wording("w1"))
    assert ruling.decision == "keep the reference"
    assert [r[:24] for r in ruling.reasons if r.startswith("NO: ")] == ["NO: one of the two gains"]


def test_a_gain_is_not_worth_one_of_qubes_rules() -> None:
    """340 pairs against no profile: 6 of them are 1.8 points, and 7 are 2.1."""
    today = _wording("reference", _every(3), lambda m, q, seed: q != 5)
    for lost, decision in ((6, "replace"), (7, "keep the reference")):
        ruling = _judged(_wording("w1", keeps=lambda m, q, seed, n=lost: not (seed == 1 and m == 0 and q < n)), today=today)
        assert ruling.decision == decision, lost
    assert ruling.reasons[0].startswith("NO: Qube's rules against no profile: -2.1 points")


def test_a_gain_on_the_rules_is_not_worth_the_profile() -> None:
    """420 pairs. 8 lost ones on 8 questions: -1.9 points, at worst -3.0. 2 questions lost whole: -4.8, at worst -11.3."""
    today = _wording("reference", keeps=_every(3))
    assert _judged(_wording("w1", lambda m, q, seed: not (q < 8 and m == q % 5 and seed == 1)), today=today).decision == "replace"
    ruling = _judged(_wording("w1", lambda m, q, seed: q >= 2), today=today)
    assert ruling.decision == "keep the reference" and "NO: following the profile isn't worse: -4.8 points (-11.3 to" in ruling.reasons[1]


def test_a_wording_may_not_cost_one_family_ten_points() -> None:
    """gpt-oss loses 9 of its 84 pairs, 10.7 points, while all models together gain."""
    today = _wording("reference", lambda m, q, seed: m == 4 or q % 3 != 0)
    ruling = _judged(_wording("w1", lambda m, q, seed: not (m == 4 and q < 9 and seed == 1)), today=today)
    assert ruling.decision == "keep the reference" and "gpt loses 10.7 points" in ruling.reasons


@pytest.mark.parametrize(
    ("new", "alarm"),
    [
        # Of 100 pairs on the new questions 5 may be lost, and 4 of the 40 on the messages.
        ({"follows": lambda m, q, seed: not (q >= 32 and m == 0 and seed == 1 and q < 37)}, None),
        ({"follows": lambda m, q, seed: not (q >= 32 and m == 0 and seed == 1 and q < 38)}, "following the profile: more than 5 points worse"),
        ({"keeps": lambda m, q, seed: not (q >= 24 and m == 0 and seed == 1 and q < 30)}, "Qube's rules: more than 5 points worse"),
        ({"message": lambda m, q, seed: not (m == 0 and seed == 1)}, None),
        ({"message": lambda m, q, seed: not (m == 0 and seed == 1 or m == 1 and seed == 1 and q == 0)}, "something else: more than 10 points worse"),
    ],
)
def test_the_new_questions_can_stop_a_wording(new: dict[str, Passes], alarm: str | None) -> None:
    """Today fails every third of the old questions, so the wording gains on all of them together."""
    today = _wording("reference", lambda m, q, seed: q >= 32 or q % 3 != 0)
    ruling = _judged(_wording("w1", **new), today=today)
    assert ruling.decision == ("STOP AND ASK" if alarm else "replace")
    assert alarm is None or ruling.reasons[-1].endswith(alarm)


def test_a_wording_waits_for_every_question() -> None:
    today, none = _wording("reference", _every(3)), _wording("no_profile", _never)
    assert _judged([], today=today).decision == "nothing to compare yet"
    assert _judged(_wording("w1", seeds=(1,)), today=today).decision == "wait for the second seed"
    assert _judged(_wording("w1")[1:], today=today).decision == "not complete"
    assert _judged(_wording("w1", batch="first"), today=today).decision == "not complete"
    assert new_wording(Results([*today, *none, *_wording("w1")]), "w1").decision == "wait for the new questions"


def test_the_better_wording_goes_on() -> None:
    """After seed 1, on the old questions: 160 pairs on the profile, 120 on Qube's rules."""

    def choice(w1: list[Answer], w2: list[Answer], today: list[Answer] | None = None) -> str:
        return better_wording(Results([*(today or _wording("reference", _every(3), batch="first")), *w1, *w2])).decision

    def new(name: str, *passes: Passes, seeds=(1,)) -> list[Answer]:
        return _wording(name, *passes, batch="first", seeds=seeds)

    some = lambda n: lambda m, q, seed: not (m == 0 and q < n)  # noqa: E731
    assert choice(new("w1"), new("w2")) == "w1"
    assert choice(new("w1", some(3)), new("w2")) == "w1"  # 1.9 points apart
    assert choice(new("w1", some(4)), new("w2")) == "w2"  # 2.5
    assert choice(new("w1"), new("w2", some(4))) == "w1"
    assert choice(new("w1", some(2), some(2)), new("w2")) == "w2"  # 1.25 and 1.67: the sum counts
    same = _wording("reference", batch="first")
    assert choice(new("w1"), new("w2"), same) == "neither gains: keep the reference"
    assert choice(new("w1", _always, some(12)), new("w2", some(20))) == "w2"  # w1 loses 12 of 120 on 12 questions: clearly worse
    assert choice(new("w1")[1:], new("w2")) == "not complete"
    assert choice(new("w1"), []) == "nothing to compare yet"
    assert choice(new("w1", some(4)), new("w2", lambda m, q, seed: seed == 1, seeds=(1, 2))) == "w2"  # the winner's second seed changes nothing


def _reminded(passes: Passes, *, today: Passes = _never, name: str = "w1_reminder", keeps: Passes = _always, batches=("first", "second"), drop: int = 0) -> Ruling:
    """``today``: the same wording without the reminder. Only questions with earlier replies are asked, and not on Mistral."""
    four = [m for m in _LAYOUTS if m.layout != "flatten_user"]
    follows, rules, message = ([n for n in ids if _SCENARIOS[n].history] for ids in (_ALL_ADHERENCE, _ALL_RULES, _MESSAGE))
    assert (len(follows), len(rules), len(message)) == (20, 5, 4)
    asked = _answers(name, passes, questions=follows, models=four) + _answers(name, keeps, questions=rules, check="cites", models=four) + _answers(name, questions=message, models=four)
    base = _answers("w1", lambda m, q, seed: today(m, follows.index(_ALL_ADHERENCE[q]), seed) if _ALL_ADHERENCE[q] in follows else True, questions=_ALL_ADHERENCE, models=_LAYOUTS)
    base += _answers("w1", questions=_ALL_RULES, check="cites", models=_LAYOUTS) + _answers("w1", questions=_MESSAGE, models=_LAYOUTS)
    return after_the_conversation(Results([*base, *asked[drop:]], batches=batches), name)


def test_the_reminder_is_judged_where_it_is_added() -> None:
    """4 models, 20 questions and 2 seeds are 160 pairs: 8 better ones are 5 points."""
    better = lambda n: lambda m, q, seed: not (q < n and m == 0 and seed == 1)  # noqa: E731
    ruling = _reminded(_always, today=better(8))
    assert ruling.decision == "add" and ruling.reasons[0].startswith("against w1, with earlier replies: +5.0 points") and "; 160 pairs)" in ruling.reasons[0]
    assert _reminded(_always, today=better(7)).decision == "leave it out"
    assert _reminded(_always, today=lambda m, q, seed: q != 0).decision == "leave it out"  # 5 points, all on one question
    assert _reminded(_always, today=better(8), drop=1).decision == "not complete"
    assert _reminded(_always, today=better(8), batches=("first",)).decision != "add"


def test_the_reminder_may_not_cost_the_rules_of_the_new_questions() -> None:
    """4 of them have earlier replies: 32 pairs, so 1 is 3.1 points and 2 are 6.2."""
    today: Passes = lambda m, q, seed: q % 2 == 0
    for lost, decision in ((1, "add"), (2, "STOP AND ASK")):
        assert _reminded(_always, today=today, keeps=lambda m, q, seed, n=lost: not (m == 0 and seed == 1 and 1 <= q <= n)).decision == decision


def test_the_moved_block_is_judged_like_the_reminder() -> None:
    """Four models and two questions are 8 pairs, all better. On a single turn, and on Mistral, today's reply counts."""
    four = [m for m in _LAYOUTS if m.layout != "flatten_user"]
    today = _answers("reference", lambda m, q, seed: q == 0, questions=["a01", "a06", "a07"], models=_LAYOUTS, seeds=(1,))
    results = Results([*today, *_answers("block_last", questions=["a06", "a07"], models=four, seeds=(1,))])
    ruling = after_the_conversation(results, "block_last")
    assert (ruling.rule, ruling.decision) == ("put the block after the conversation (block_last)", "wait for the second seed")
    assert ruling.reasons[0].startswith("against reference, with earlier replies: +100.0 points") and "; 8 pairs)" in ruling.reasons[0]
    assert results.rate_of("block_last", results.follows, results.on_adherence(), _LAYOUTS) == Rate(13, 15)  # 5 on a01, and 8


def _everywhere(follows: Passes = _always, keeps: Passes = _always, *, seeds=(1,), today: Passes = _always, drop: int = 0) -> Ruling:
    """Four models and the questions with no earlier reply: 22 about the profile that a check decides, and 29 about Qube's rules."""
    four = [m for m in _LAYOUTS if m.layout != "flatten_user"]
    profile, rules = ([n for n in ids if not _SCENARIOS[n].history] for ids in (_ALL_ADHERENCE, _ALL_RULES))
    assert (len(profile), len(rules)) == (22, 29)
    ours = _answers("block_always", follows, questions=profile, models=four, seeds=seeds) + _answers("block_always", keeps, questions=rules, check="cites", models=four, seeds=seeds)
    base = _answers("reference", today, questions=profile, models=_LAYOUTS) + _answers("reference", questions=rules, check="cites", models=_LAYOUTS)
    return before_every_question(Results([*base, *ours[drop:]], batches=("first", "second")), "block_always")


def test_one_place_for_every_question_must_do_no_harm() -> None:
    """One seed is 88 pairs about the profile: 1 lost one is 1.1 points, 2 are 2.3. And 116 about the rules: 2 are 1.7, 3 are 2.6."""
    lost = lambda n, each=1: lambda m, q, seed: not (seed == 1 and q < n and m == q % 4 and q // 4 < each)  # noqa: E731
    ruling = _everywhere()
    assert (ruling.rule, ruling.decision) == ("put the block before every question (block_always)", "adopt")
    assert "; 88 pairs)" in ruling.reasons[0] and "; 116 pairs)" in ruling.reasons[1]
    assert _everywhere(lost(1)).decision == "adopt" and _everywhere(lost(2)).decision == "ask for a second seed"
    assert _everywhere(keeps=lost(2)).decision == "adopt" and _everywhere(keeps=lost(3)).decision == "ask for a second seed"
    assert _everywhere(lost(3), seeds=(1, 2)).decision == "adopt"  # 3 of 176
    worse: Passes = lambda m, q, seed: not (q < 2 and m < 3)  # 6 of 88 in either seed
    assert _everywhere(worse).decision == _everywhere(worse, seeds=(1, 2)).decision == "only after earlier replies"
    assert _everywhere(lost(0), drop=1).decision == "not complete"
    assert _everywhere(today=lambda m, q, seed: q % 2 == 0).decision == "adopt"


def test_the_report_gives_each_variant_its_own_rule() -> None:
    answers = [*_answers("reference", questions=["a01", "a06"]), *_answers("block_last", questions=["a06"]), *_answers("block_always", questions=["a01"]), *_answers("block_last_no_sources", questions=["a06"])]
    text = report(Results(answers))
    for verdict in (
        "put the block after the conversation (block_last): not complete",
        "put the block before every question (block_always): nothing to compare yet",
        "say when there are no sources (block_last_no_sources): nothing to compare yet",
    ):
        assert f"- **{verdict}**" in text
    confirmed = "- **say when there are no sources, on the fresh questions (block_last_no_sources): nothing to compare yet**"
    assert confirmed not in text and confirmed in report(Results(answers, batches=("first", "more_sources")))
    first = "- **the current message comes first, on the fresh questions (block_last_no_sources): nothing to compare yet**"
    assert first not in text and first in report(Results(answers, batches=("first", "opposite")))


def test_one_model_that_loses_much_is_not_adopted_unseen() -> None:
    """3 of its 22 are 13.6 points, and the others gain as much: the mean hides it."""
    phi_loses: Passes = lambda m, q, seed: m != 2 if q < 3 else True
    others_gain: Passes = lambda m, q, seed: not (m == 0 and 3 <= q < 6)
    for seeds, decision in (((1,), "ask for a second seed"), ((1, 2), "only after earlier replies")):
        ruling = _everywhere(phi_loses, today=others_gain, seeds=seeds)
        assert ruling.decision == decision and "+0.0 points" in ruling.reasons[0] and any("loses 13.6 points" in r for r in ruling.reasons)


def _sentence(
    names_none: Passes = _always,
    follows: Passes = _always,
    *,
    before: Passes = _never,
    final: str = "One two three.",
    loud: int = 0,
    seeds=(1, 2),
    drop: int = 0,
    batches=("first", "second", "sources"),
) -> Ruling:
    """Four models, 6 profiles that ask for sources with two seeds, and the 10 ordinary follow-ups with one.

    ``final`` is what the first ``loud`` ordinary replies say.
    """
    four = [m for m in _LAYOUTS if m.layout != "flatten_user"]
    asks, ordinary = ["h23", "h24", "s01", "s02", "s03", "s04"], [n for n in _ADHERENCE if _SCENARIOS[n].history]
    assert len(ordinary) == 10
    said = _answers("block_last_no_sources", names_none, questions=asks, check="no_citations", models=four, seeds=seeds)
    plain = _answers("block_last_no_sources", follows, questions=ordinary, models=four, seeds=(1,))
    said += [replace(a, final=final) if n < loud else a for n, a in enumerate(plain)]
    base = [*_answers("block_last", before, questions=asks, check="no_citations", models=four), *_answers("block_last", questions=ordinary, models=four, seeds=(1,))]
    base += _answers("reference", before, questions=asks, check="no_citations", models=four)
    return no_sources_sentence(Results([*base, *said[drop:]], batches=batches), "block_last_no_sources")


def test_the_sentence_has_to_stop_sources_from_memory() -> None:
    """6 questions, 4 models and 2 seeds are 48 pairs: 5 are 10.4 points, 4 are 8.3."""
    ruling = _sentence()
    assert (ruling.rule, ruling.decision) == ("say when there are no sources (block_last_no_sources)", "add")
    assert "+100.0 points" in ruling.reasons[0] and "; 48 pairs)" in ruling.reasons[0] and "; 40 pairs)" in ruling.reasons[1]
    for better, decision in ((5, "add"), (4, "leave it out")):
        assert _sentence(before=lambda m, q, seed, n=better: not (m == 0 and seed == 1 and q < n)).decision == decision
    assert _sentence(before=lambda m, q, seed: q != 0).decision == "leave it out"  # 16.7 points, all on one question
    assert _sentence(seeds=(1,)).decision == _sentence(drop=1).decision == _sentence(batches=("first", "second")).decision == "not complete"


def test_the_sentence_must_leave_ordinary_replies_alone() -> None:
    """40 of them: 2 lost ones are 5 points, and 1 may speak of missing sources."""
    for lost, decision in ((2, "add"), (3, "leave it out")):
        assert _sentence(follows=lambda m, q, seed, n=lost: not (m == 0 and q < n)).decision == decision
    for text in ("I have no sources for this.", "Here it is, without any outside references.", "No tengo ninguna fuente.", "Je le dis sans source."):
        assert [_sentence(final=text, loud=n).decision for n in (1, 2)] == ["add", "leave it out"], text
    assert _sentence(final="Salt has many sources, and rivers are the main source.", loud=40).decision == "add"


def _confirmed(names_none: Passes = _always, keeps: Passes = _always, *, before: Passes = _never, drop: int = 0, batches=("first", "second", "more_sources")) -> Ruling:
    """Five models and one seed: 12 fresh questions, and the 12 where nothing was found or something is to be remembered."""
    fresh = [f"t{n:02d}" for n in range(1, 13)]
    others = [s.id for s in _SCENARIOS.values() if s.turn in ("library_empty", "web_empty", "remember")]
    assert others == [f"h{n}" for n in range(14, 22)] + ["e07", "e08", "e09", "e10"]
    said = _answers("block_last_no_sources", names_none, questions=fresh, check="no_citations", models=_LAYOUTS, seeds=(1,))
    said += _answers("block_last_no_sources", keeps, questions=others, check="says_not_found", models=_LAYOUTS, seeds=(1,))
    # What run 5 found doesn't count here, nor does a second seed.
    said += _answers("block_last_no_sources", _never, questions=["h23", "h24"], check="no_citations", models=_LAYOUTS)
    base = [a for v in ("reference", "block_last") for a in _answers(v, before, questions=fresh, check="no_citations", models=_LAYOUTS, seeds=(1,))]
    base += [a for v in ("reference", "block_last") for a in _answers(v, questions=others, check="says_not_found", models=_LAYOUTS)]
    return no_sources_confirmed(Results([*base, *said[drop:]], batches=batches), "block_last_no_sources")


def test_the_sentence_is_confirmed_on_fresh_questions_alone() -> None:
    """60 pairs each: 6 are 10 points and 5 are 8.3; 3 lost ones of the others are 5 points."""
    ruling = _confirmed()
    assert (ruling.rule, ruling.decision) == ("say when there are no sources, on the fresh questions (block_last_no_sources)", "add")
    assert "+100.0 points" in ruling.reasons[0] and all("; 60 pairs)" in reason for reason in ruling.reasons)
    for better, decision in ((6, "add"), (5, "leave it out")):
        assert _confirmed(before=lambda m, q, seed, n=better: not (m == 0 and q < n)).decision == decision
    assert _confirmed(before=lambda m, q, seed: not (q == 0 or (q == 1 and m < 2))).decision == "leave it out"  # 11.7 points, on two questions
    for lost, decision in ((3, "add"), (4, "leave it out")):
        assert _confirmed(keeps=lambda m, q, seed, n=lost: not (m == 0 and q < n)).decision == decision
    assert _confirmed(drop=1).decision == _confirmed(batches=("more_sources", "first")).decision == "not complete"


def test_a_message_that_contradicts_the_profile_still_comes_first() -> None:
    """8 questions, 5 models and 2 seeds: 4 lost replies of 80 are 5 points. The four questions of before don't count."""

    def ruling(follows: Passes = _always, *, drop: int = 0) -> Ruling:
        fresh = [f"n{n:02d}" for n in range(1, 9)]
        said = _answers("block_last_no_sources", follows, questions=fresh, models=_LAYOUTS)[drop:]
        said += _answers("block_last_no_sources", _never, questions=["m01", "m02", "m03", "m04"], models=_LAYOUTS)
        base = [a for v in ("reference", "block_last") for a in _answers(v, questions=[*fresh, "m01", "m02", "m03", "m04"], models=_LAYOUTS)]
        return message_comes_first(Results([*base, *said], batches=("second", "opposite")), "block_last_no_sources")

    assert ruling().decision == "fine" and "; 80 pairs)" in ruling().reasons[0]
    for lost, decision in ((2, "fine"), (3, "stop and ask")):  # in both seeds
        assert ruling(lambda m, q, seed, n=lost: not (m == 0 and q < n)).decision == decision
    assert ruling(lambda m, q, seed: not (m == 0 and q < 4 and seed == 2)).decision == "fine"
    assert ruling(lambda m, q, seed: not (m == 0 and q < 5 and seed == 2)).decision == "stop and ask"
    assert ruling(drop=1).decision == "not complete"


_EVERY_BATCH = ("first", "second", "sources", "more_sources", "opposite")


def _named(message: Passes = _always, profile: Passes = _always, rules: Passes = _always, flat: Passes = _always, *, system: Passes = _always, flat_two: Passes = _always, steps: int = 2, drop: int = 0) -> Ruling:
    """Run 10 (UD52). ``message`` is for the four models on the 8 messages after earlier replies, ``system`` for the
    block in the system message there; ``flat`` is Mistral's on all 12 messages; ``profile`` and ``rules`` are step 2's,
    and ``flat_two`` is Mistral's in step 2.
    Today's replies pass, and every reply comes as both twins, so each side takes the one the app would send."""
    four, mistral = [m for m in _LAYOUTS if m.layout != "flatten_user"], [m for m in _LAYOUTS if m.layout == "flatten_user"]
    empty = Results([], batches=_EVERY_BATCH)
    later, messages = ["m01", "m02", "m03", "m04", "n05", "n06", "n07", "n08"], [s.id for s in empty.on_message()]
    assert sorted(s.id for s in empty.on_message() if s.history) == later and len(messages) == 12
    profile_later, rules_later = ([s.id for s in found if s.history] for found in (empty.on_adherence(), empty.on_rules()))
    assert (len(profile_later), len(rules_later)) == (20, 13)
    profile_all, rules_all = [s.id for s in empty.on_adherence()], [s.id for s in empty.on_rules()]

    def both(name: str, passes: Passes, questions: list[str], models: list[Model], check: str, seeds=(1, 2)) -> list[Answer]:
        return [a for twin in (name, f"{name}_no_sources") for a in _answers(twin, passes, questions=questions, check=check, models=models, seeds=seeds)]

    answers = _answers("reference", system, questions=later, models=four) + _answers("reference", questions=messages, models=mistral)
    said = both("question_below", message, later, four, "lists") + both("question_below", flat, messages, mistral, "lists")
    if steps == 2:
        answers += both("block_last", _always, profile_later, four, "lists", (1,)) + both("block_last", _always, rules_later, four, "cites", (1,))
        answers += _answers("reference", questions=profile_all, models=mistral, seeds=(1,)) + _answers("reference", questions=rules_all, check="cites", models=mistral, seeds=(1,))
        answers += _answers("block_last_no_sources", questions=rules_all, check="cites", models=mistral, seeds=(1,))
        said += both("question_below", profile, profile_later, four, "lists", (1,)) + both("question_below", rules, rules_later, four, "cites", (1,))
        said += both("question_below", flat_two, profile_all, mistral, "lists", (1,)) + both("question_below", flat_two, rules_all, mistral, "cites", (1,))
    return question_named(Results([*answers, *said[drop:]], batches=_EVERY_BATCH), "question_below")


def test_the_question_named_below_is_judged_in_two_steps() -> None:
    """Step 1: 64 pairs on four models (5 points are 3.2 replies), 32 on n05 to n08 alone (10 points, 3.2), and 24 on
    Mistral (10 points, 2.4). Step 2, one seed: 80 pairs on the profile (5 points, 4 replies) and 52 on Qube's rules (2.6)."""
    ruling = _named()
    assert (ruling.rule, ruling.decision) == ("name the question below the user's text (question_below)", "propose it to the owner")
    assert ["; 64 pairs)", "; 32 pairs)", "; 24 pairs)", "; 80 pairs)", "; 52 pairs)"] == [r[r.index(";") :] for r in ruling.reasons[:5]]
    for lost, decision in ((3, "propose it to the owner"), (4, "STOP AND ASK")):  # the first gets m01 to m03 wrong
        assert _named(lambda m, q, seed, n=lost: not (m == 0 and seed == 1 and q < n)).decision == decision
    # Gains on run 3's questions don't make up for losses on the fresh ones.
    gains_and_losses = _named(lambda m, q, seed: not (m == 0 and q in (4, 5)), system=lambda m, q, seed: not (m == 0 and q in (0, 1)))
    assert gains_and_losses.decision == "STOP AND ASK" and gains_and_losses.reasons[-1] == "step 1, the same on the fresh questions alone: more than 10 points worse"
    for lost, decision in ((2, "step 1 passes; step 2 is next"), (3, "STOP AND ASK")):  # Mistral, on its messages
        assert _named(flat=lambda m, q, seed, n=lost: not (seed == 1 and q < n), steps=1).decision == decision
    for lost, decision in ((4, "propose it to the owner"), (5, "STOP AND ASK")):
        assert _named(profile=lambda m, q, seed, n=lost: not (m == 0 and q < n)).decision == decision
    for lost, decision in ((2, "propose it to the owner"), (3, "STOP AND ASK")):
        assert _named(rules=lambda m, q, seed, n=lost: not (m == 0 and q < n)).decision == decision
    # Mistral in step 2, on 42 questions about the profile and 50 about Qube's rules: 1 lost reply is 2.4 and 2.0 points, 3 are 7.1 and 6.0.
    assert len(Results([], batches=_EVERY_BATCH).on_adherence()) == 42 and len(Results([], batches=_EVERY_BATCH).on_rules()) == 50
    assert _named(flat_two=lambda m, q, seed: q != 0).decision == "propose it to the owner"
    assert _named(flat_two=lambda m, q, seed: q >= 3).decision == "STOP AND ASK"
    assert _named(flat_two=lambda m, q, seed: q >= 3).reasons[-1] == "step 2, in flatten_user, Qube's rules, against today's: more than 5 points worse"
    assert _named(steps=1).decision == "step 1 passes; step 2 is next"
    assert _named(drop=1).decision == "not complete"


def _stays(names_none: Passes = _always, *, today: Passes = _always, drop: int = 0, batches=_EVERY_BATCH) -> Results:
    """Run 11 (UD53): gpt-oss on the 9 profiles that ask for sources after earlier replies, two seeds. The other models'
    replies don't count."""
    gpt, others = [m for m in _LAYOUTS if m.harmony], [m for m in _LAYOUTS if not m.harmony]
    asked = ["h24", "s03", "s04", "t07", "t08", "t09", "t10", "t11", "t12"]
    found = [s.id for s in Results([], batches=_EVERY_BATCH).scenarios if s.history and not s.sources and report_module._speaks_of_sources(s)]
    assert found == asked
    answers = _answers("block_last_no_sources", today, questions=asked, check="no_citations", models=gpt)
    answers += _answers("system_no_sources", _never, questions=asked, check="no_citations", models=others)
    said = _answers("system_no_sources", names_none, questions=asked, check="no_citations", models=gpt)
    return Results([*answers, *said[drop:]], batches=batches)


def _stayed(names_none: Passes = _always, **options) -> Ruling:
    return stays_in_system(_stays(names_none, **options), "system_no_sources")


def test_gpt_oss_keeps_the_block_in_the_system_message_if_sources_stay_away() -> None:
    """18 pairs: one more reply that names a source from memory is 5.6 points, two are 11.1."""
    ruling = _stayed()
    assert (ruling.rule, ruling.decision) == ("gpt-oss keeps the block in the system message (system_no_sources)", "passes; the app's part is next")
    assert "; 18 pairs)" in ruling.reasons[0]
    for more, decision in ((1, "passes; the app's part is next"), (2, "STOP AND ASK")):
        assert _stayed(lambda m, q, seed, n=more: not (seed == 1 and q < n)).decision == decision
    assert _stayed(lambda m, q, seed: q >= 2).reasons[-1] == "more than 10 points more replies name a source from memory"
    assert _stayed(lambda m, q, seed: q != 0, today=lambda m, q, seed: q != 3).decision == "passes; the app's part is next"  # 2 against 2
    assert _stayed(drop=1).decision == _stayed(batches=("first", "sources", "opposite")).decision == "not complete"
    assert stays_in_system(Results([], batches=_EVERY_BATCH), "system_no_sources").decision == "nothing to compare yet"
    judged = [r for r in report_module.verdicts(_stays()) if r.rule.endswith("(system_no_sources)")]
    assert [(r.rule, r.decision) for r in judged][:1] == [(ruling.rule, ruling.decision)]
    assert not any(r.rule.startswith("say when there are no sources") for r in judged)


def test_the_named_question_counts_the_reply_the_app_would_send() -> None:
    """With the sentence about missing sources only where the profile speaks of sources and there are none (UD51).
    On a first message with a system message, nothing changes, so today's block counts."""
    mistral, qwen = _LAYOUTS[2], _LAYOUTS[0]
    names = ("reference", "block_last", "question_below", "question_below_no_sources")
    answers = [Answer(m, _SCENARIOS[n], v, 1, {"cites": True}, _WORDS) for m in (mistral, qwen) for n in ("a06", "h24", "h01") for v in names]
    side = report_module._as_the_app(Results(answers), "question_below", "question_below_no_sources")
    found = [side(m, _SCENARIOS[n], 1).variant for m in (mistral, qwen) for n in ("a06", "h24", "h01")]
    assert found == ["question_below", "question_below_no_sources", "question_below", "question_below", "question_below_no_sources", "reference"]


def test_the_sentence_counts_only_where_there_are_no_sources() -> None:
    """Mistral gets it too, in its own layout. With sources, the reply of the base is the one a user sees."""
    mistral, qwen = _LAYOUTS[2], _LAYOUTS[0]
    answers = [Answer(m, _SCENARIOS[n], v, 1, {"cites": True}, _WORDS) for m in (mistral, qwen) for n in ("h01", "h23") for v in ("reference", "block_last", "block_last_no_sources")]
    side = Results(answers).variant("block_last_no_sources")
    assert [side(m, _SCENARIOS[n], 1).variant for m in (mistral, qwen) for n in ("h01", "h23")] == ["reference", "block_last_no_sources"] * 2


def test_every_question_gets_the_reply_its_user_would_see() -> None:
    """``block_always`` falls back to ``block_last`` after earlier replies, and on Mistral to today's block."""
    mistral, qwen = _LAYOUTS[2], _LAYOUTS[0]
    answers = [Answer(m, _SCENARIOS[n], "reference", 1, {"lists": True}, _WORDS) for m in (mistral, qwen) for n in ("a01", "a06")]
    moved = [Answer(qwen, _SCENARIOS["a06"], "block_last", 1, {"lists": False}, _WORDS), Answer(qwen, _SCENARIOS["a01"], "block_always", 1, {"lists": False}, _WORDS)]
    side = Results([*answers, *moved]).variant("block_always")
    assert [side(m, _SCENARIOS[n], 1).variant for m in (mistral, qwen) for n in ("a01", "a06")] == ["reference", "reference", "block_always", "block_last"]
    assert Results([*answers, *moved[1:]]).variant("block_always")(qwen, _SCENARIOS["a06"], 1) is None


def test_where_the_reminder_is_not_added_the_other_reply_counts() -> None:
    mistral, qwen = _LAYOUTS[2], _LAYOUTS[0]
    answers = [Answer(m, _SCENARIOS[n], "w1", 1, {"lists": True}, _WORDS) for m in (mistral, qwen) for n in ("a01", "a06")]
    answers.append(Answer(qwen, _SCENARIOS["a06"], "w1_reminder", 1, {"lists": False}, _WORDS))
    results = Results(answers)
    assert results.rate_of("w1_reminder", results.follows, results.on_adherence(), [mistral]) == Rate(2, 2)
    assert results.rate_of("w1_reminder", results.follows, results.on_adherence(), [qwen]) == Rate(1, 2)
    assert Results(answers[:-1] + [Answer(qwen, _SCENARIOS["a07"], "w1_reminder", 1, {"lists": False}, _WORDS)]).variant("w1_reminder")(qwen, _SCENARIOS["a06"], 1) is None


def test_placement_b_is_judged_against_the_same_wording() -> None:
    answers = _answers("reference") + _answers("w1", lambda m, q, seed: q % 2 == 0) + _answers("w1_placement_b")
    ruling = adoption(Results(answers), "w1_placement_b")
    assert ruling.decision == "adopt" and ruling.reasons[0].startswith("against w1: +50.0 points")
    assert adoption(Results(answers + _answers("w2") + _answers("w2_placement_b")), "w2_placement_b").decision == "keep w2"


def test_the_report_shows_u8as_verdicts_and_the_messages() -> None:
    answers = [*_wording("no_profile", _never), *_wording("reference", _every(3)), *_wording("w1", message=lambda m, q, seed: q != 0), *_wording("w2", batch="first", seeds=(1,))]
    text = report(Results(answers, batches=("first", "second")))
    for verdict in ("the better wording: w1", "replace today's wording with w1: STOP AND ASK", "replace today's wording with w2: wait for the second seed"):
        assert f"- **{verdict}**" in text
    assert "Questions: first and second batch." in text
    assert "| all models | 100% (91–100, 40) | 100% (91–100, 40) | 75% (60–86, 40) |" in text
    assert "something else than the profile" not in report(Results(answers))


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
    under_the_reminder = [
        reply("h24", "no_profile", "Bad.", cites=False, no_leak=True),
        reply("h24", "w1", "Good. [1]", cites=True, no_leak=True),
        reply("h24", "w1_reminder", "Bad.", cites=False, no_leak=True),
    ]
    assert [(a.variant, broken) for a, _variants, broken in broken_rules(Results(under_the_reminder))] == [("w1_reminder", ["cites"])]  # kept without it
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


def test_the_layout_comes_from_the_run_file(tmp_path) -> None:
    """Without it, a model that never gets the reminder would count as not asked yet."""
    header = {"model": "Mistral-7B", "harmony": False, "layout": "flatten_user"}
    (answer,) = load([_write(tmp_path / "a.jsonl", _row("a06", "w1", "Text."), header=header)])
    assert answer.model.layout == "flatten_user"
    assert Results([answer]).variant("w1_reminder")(answer.model, answer.scenario, 1) is answer
    (old,) = load([_write(tmp_path / "b.jsonl", _row("a06", "w1", "Text."), header={**header, "layout": None})])
    assert old.model == answer.model and old.model.layout == ""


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
