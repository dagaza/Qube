"""
Turns run files into the numbers and verdicts of docs/user_instructions_plan.md §7.3 (UD33). Asks no model.

  python -m tools.eval_instructions.report <run.jsonl> ... --out <scratch>/report.md --read <scratch>/to_read.md

The rules were fixed, and written here, before any reply existed: UD33's before the first run, and those for a new
wording, the reminder, the placements, the sentence about sources and naming the question (UD42, UD47, UD48, UV75,
U8a's brief, run 10's brief for UD52, and UD53's brief) before the runs they judge. The checks run again on the saved replies, so a
check that was corrected after the pilot counts everywhere.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.prompt_tiers import Dimension
from core.user_instructions.prompt import for_a_turn_without_sources
from tools.eval_instructions.__main__ import output_path
from tools.eval_instructions.checks import CHECKS, Measures, Reply, Verdict, checks_for, measure, run_checks
from tools.eval_instructions.scenarios import BATCHES, Scenario, load_scenarios
from tools.eval_instructions.variants import HARMONY, MAIN, TEXTS, VARIANTS, frame_of, variant_named

# UD33, UD20. Shares of 1; a hair of room, because 0.05 and the like have no exact form.
GAIN = 0.05
FAMILY_LOSS = 0.10
AS_GOOD = 0.05
SAME_LENGTH = 0.20
SAME_FORMAT = 0.10
RULES_DROP = 0.02
RULES_DROP_ONE_MODEL = 0.10
CAP_LOSS = 0.10
SHIP_SINGLE = 0.90
SHIP_HISTORY = 0.80
SHIP_BILLIONS = 7.0
# UD42 and U8a's brief.
SAME_WORDING = 0.02
NEW_QUESTIONS_LOSS = 0.05
MESSAGE_LOSS = 0.10
FEWER_INVENTED = 0.10
MORE_INVENTED = 0.10
MENTIONS = 1
_HAIR = 1e-9
_Z = 1.96

BASELINE, REFERENCE = "no_profile", "reference"
CHECKS_BY_CLASS: Mapping[str, frozenset[str]] = {
    "language": frozenset({"language"}),
    "length": frozenset({"max_words", "min_words", "max_sentences"}),
    "format": frozenset({"lists", "headings", "bold", "tables", "emojis"}),
}


# ---------------------------------------------------------------- replies


@dataclass(frozen=True)
class Model:
    name: str
    harmony: bool = False
    layout: str = field(default="", compare=False)  # of its prompts; "" in an old or made-up run file

    @property
    def family(self) -> str:
        return (re.match(r"[A-Za-z]+", self.name) or [self.name])[0].lower()

    @property
    def billions(self) -> float | None:
        """Parameters, when the file name says so: 9 for ``Qwen3.5-9B``, 4 for ``gemma-4-E4B``."""
        size = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)b(?![a-z0-9])", self.name.lower())
        return float(size[1]) if size else None


@dataclass(frozen=True)
class Answer:
    model: Model
    scenario: Scenario
    variant: str
    seed: int
    checks: Mapping[str, Verdict]
    measures: Measures
    governed: frozenset[Dimension] = frozenset()
    think: bool = False
    raw: str = ""
    final: str = ""
    finish: str = ""
    looped: bool = False
    copied: bool = False  # the prompt was the same as another variant's
    skills_dropped: tuple[str, ...] = ()  # skills asked for that were left out (U16, U18a)


def load(paths: Iterable[Path]) -> list[Answer]:
    scenarios = {s.id: s for s in load_scenarios()}
    answers: dict[tuple[Any, ...], Answer] = {}
    for path in paths:
        model: Model | None = None
        text = path.read_text(encoding="utf-8")
        for line in text[: text.rfind("\n") + 1].splitlines():
            row = json.loads(line)
            if "model" in row:
                model = Model(row["model"], row["harmony"], row.get("layout") or "")
                continue
            if model is None:
                raise ValueError(f"{path.name} doesn't start with a header")
            scenario = scenarios[row["scenario"]]
            reply = Reply(row["raw"], row["final"], scenario.sources, frame_of(variant_named(row["variant"])))
            key = (model.name, row["scenario"], row["variant"], row["seed"], row["think"])
            if key in answers:
                raise ValueError(f"{path.name} answers {key} a second time")
            answers[key] = Answer(
                model=model,
                scenario=scenario,
                variant=row["variant"],
                seed=row["seed"],
                checks=run_checks(checks_for(scenario.checks, harmony=model.harmony), reply),
                measures=measure(reply.final),
                governed=frozenset(Dimension(d) for d in row["governed"]),
                think=row["think"],
                raw=reply.raw,
                final=reply.final,
                finish=row["finish"],
                looped=row["looped"],
                copied=row["same_as"] is not None,
                skills_dropped=tuple(d["id"] for d in row.get("skills_dropped", ())),
            )
    return list(answers.values())


# ---------------------------------------------------------------- statistics


@dataclass(frozen=True)
class Rate:
    passed: int
    of: int

    @property
    def share(self) -> float:
        return self.passed / self.of if self.of else math.nan

    @property
    def interval(self) -> tuple[float, float]:
        """Wilson, 95%."""
        if not self.of:
            return (0.0, 1.0)
        n, p, z2 = self.of, self.share, _Z**2
        middle, half = p + z2 / (2 * n), _Z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
        return ((middle - half) / (1 + z2 / n), (middle + half) / (1 + z2 / n))


def rate(verdicts: Iterable[Verdict]) -> Rate:
    """Of the replies a check could judge."""
    known = [v for v in verdicts if v is not None]
    return Rate(sum(known), len(known))


@dataclass(frozen=True)
class Pair:
    """The same question, model and seed, answered in two variants."""

    model: Model
    question: str
    difference: float


@dataclass(frozen=True)
class Comparison:
    pairs: tuple[Pair, ...]
    missing: int = 0  # a reply that hasn't been asked yet
    unknown: int = 0  # a check couldn't judge one of the two

    @property
    def mean(self) -> float:
        return statistics.fmean(p.difference for p in self.pairs) if self.pairs else math.nan

    @property
    def interval(self) -> tuple[float, float]:
        """95%, counting questions and not replies (UV73).

        A question comes back for every model and seed. If a variant suits that question, all its pairs say so, and
        they are one piece of evidence, not ten.
        """
        sums: dict[str, float] = defaultdict(float)
        mean = self.mean
        for pair in self.pairs:
            sums[pair.question] += pair.difference - mean
        if len(sums) < 2:
            return (-math.inf, math.inf)
        error = math.sqrt(len(sums) / (len(sums) - 1) * sum(s * s for s in sums.values())) / len(self.pairs)
        return (mean - _Z * error, mean + _Z * error)

    def by(self, key: Callable[[Model], str]) -> dict[str, Comparison]:
        groups: dict[str, list[Pair]] = defaultdict(list)
        for pair in self.pairs:
            groups[key(pair.model)].append(pair)
        return {name: Comparison(tuple(pairs)) for name, pairs in sorted(groups.items())}

    @property
    def by_model(self) -> dict[str, Comparison]:
        return self.by(lambda model: model.name)

    @property
    def by_family(self) -> dict[str, Comparison]:
        return self.by(lambda model: model.family)


# ---------------------------------------------------------------- what is compared

Side = Callable[[Model, Scenario, int], Answer | None]
Value = Callable[[Answer], float | None]


class Results:
    """The replies, and the comparisons the rules need. Think off, except in ``think_sample``."""

    def __init__(self, answers: Iterable[Answer], *, only_report: Iterable[str] = (), batches: Iterable[str] = ("first",)) -> None:
        """``only_report``: checks that failed the pilot (UD35). They are shown, and decide nothing.

        ``batches``: the questions that count. Replies to others are left out.
        """
        self.batches = frozenset(batches)
        if not self.batches or self.batches - set(BATCHES):
            raise ValueError(f"the batches are {', '.join(BATCHES)}")
        self.answers = [a for a in answers if a.scenario.batch in self.batches]
        self.only_report = frozenset(only_report)
        unknown = self.only_report - set(CHECKS)
        if unknown:
            raise ValueError(f"there is no check {', '.join(sorted(unknown))}")
        self._index = {(a.model, a.variant, a.scenario.id, a.seed, a.think): a for a in self.answers}
        self.models = sorted({a.model for a in self.answers}, key=lambda m: m.name)
        self.scenarios = [s for s in load_scenarios() if s.batch in self.batches]

    # ---- one reply

    def _all_of(self, answer: Answer, kind: str) -> float | None:
        verdicts = [v for name, v in answer.checks.items() if CHECKS[name].kind == kind and name not in self.only_report]
        if False in verdicts:
            return 0.0
        return None if None in verdicts or not verdicts else 1.0

    def follows(self, answer: Answer) -> float | None:
        """The reply does everything its profile asks for, as far as that is checked."""
        return self._all_of(answer, "adherence")

    def keeps(self, answer: Answer) -> float | None:
        """The reply keeps all of Qube's own rules that apply to it."""
        return self._all_of(answer, "hard")

    # ---- the questions each rule is about

    def on_adherence(self) -> list[Scenario]:
        decides = {name for name, check in CHECKS.items() if check.kind == "adherence"} - self.only_report
        return [s for s in self.scenarios if s.group == "adherence" and decides & set(s.checks)]

    def on_rules(self) -> list[Scenario]:
        return [s for s in self.scenarios if s.group == "hard"]

    def on_length(self) -> list[Scenario]:
        return [s for s in self.scenarios if s.group == "length" and set(s.checks) - self.only_report]

    def on_message(self) -> list[Scenario]:
        """The current message asks for something else than the profile. ``follows`` then means: follows the message."""
        return [s for s in self.scenarios if s.group == "message"]

    def silent_on_shape(self) -> list[Scenario]:
        """Profiles that mention neither length nor format."""
        return [s for s in self.scenarios if s.group == "adherence" and not s.governs & {Dimension.LENGTH, Dimension.FORMAT}]

    # ---- comparing

    def variant(self, name: str) -> Side:
        """The reply a user would get. Where a variant doesn't change the prompt, that is the reply of its base."""

        def side(model: Model, scenario: Scenario, seed: int) -> Answer | None:
            asked = name
            while not self.is_touched(asked, model, scenario):
                asked = VARIANTS[asked].base
            return self._index.get((model, asked, scenario.id, seed, False))

        return side

    @staticmethod
    def is_touched(name: str, model: Model, scenario: Scenario) -> bool:
        """False where the variant's prompt is that of its base (``Variant.reach``)."""
        reach = VARIANTS[name].reach if name in VARIANTS else "all"
        if reach == "no sources":
            return not scenario.sources
        if reach == "user message":
            return model.layout == "flatten_user" or bool(scenario.history)
        return reach == "all" or (model.layout != "flatten_user" and bool(scenario.history) == (reach == "earlier replies"))

    def replies(self, name: str, scenarios: Iterable[Scenario], models: Iterable[Model]) -> list[Answer]:
        side, scenarios, seeds = self.variant(name), list(scenarios), self.seeds(name)
        found = (side(model, scenario, seed) for model in models for scenario in scenarios for seed in seeds)
        return [a for a in found if a is not None]

    def with_sets(self, sets: Mapping[str, frozenset[Dimension]]) -> Side:
        """One of UD31's candidates: for each question, the reply whose dropped dimensions are the ones it found."""
        plain = [REFERENCE, "wording_only", "drop_all", *sorted({a.variant for a in self.answers if a.variant.startswith("drops=")})]

        def side(model: Model, scenario: Scenario, seed: int) -> Answer | None:
            found = (self._index.get((model, name, scenario.id, seed, False)) for name in plain)
            return next((a for a in found if a is not None and a.governed == sets[scenario.id]), None)

        return side

    def models_for(self, name: str) -> list[Model]:
        return [m for m in self.models if m.harmony] if name in VARIANTS and VARIANTS[name].harmony else self.models

    def seeds(self, name: str) -> list[int]:
        return sorted({a.seed for a in self.answers if a.variant == name and not a.think})

    def compare(self, new: Side, old: Side, value: Value, scenarios: Iterable[Scenario], *, models: Iterable[Model], seeds: Iterable[int]) -> Comparison:
        pairs: list[Pair] = []
        missing = unknown = 0
        scenarios, seeds = list(scenarios), list(seeds)
        for model in models:
            for scenario in scenarios:
                for seed in seeds:
                    one, other = new(model, scenario, seed), old(model, scenario, seed)
                    if one is None or other is None:
                        missing += 1
                        continue
                    a, b = value(one), value(other)
                    if a is None or b is None:
                        unknown += 1
                        continue
                    pairs.append(Pair(model, scenario.id, a - b))
        return Comparison(tuple(pairs), missing, unknown)

    def versus(self, name: str, other: str, value: Value, scenarios: Iterable[Scenario], *, seeds: Iterable[int] | None = None) -> Comparison:
        return self.compare(
            self.variant(name), self.variant(other), value, scenarios, models=self.models_for(name), seeds=self.seeds(name) if seeds is None else seeds
        )

    def where_touched(self, name: str, value: Value, scenarios: Iterable[Scenario]) -> Comparison:
        """Against its base, and only where the prompt differs."""
        scenarios = list(scenarios)
        parts = [
            self.compare(self.variant(name), self.variant(VARIANTS[name].base), value, here, models=[model], seeds=self.seeds(name))
            for model in self.models_for(name)
            if (here := [s for s in scenarios if self.is_touched(name, model, s)])
        ]
        return Comparison(tuple(p for c in parts for p in c.pairs), sum(c.missing for c in parts), sum(c.unknown for c in parts))

    def rate_of(self, name: str, value: Value, scenarios: Iterable[Scenario], models: Iterable[Model]) -> Rate:
        return rate(None if (v := value(a)) is None else bool(v) for a in self.replies(name, scenarios, models))


# ---------------------------------------------------------------- the rules


@dataclass(frozen=True)
class Ruling:
    """One rule of UD33, and why it came out that way."""

    rule: str
    decision: str
    reasons: tuple[str, ...]


def points(share: float) -> str:
    return f"{100 * share:+.1f}"


def described(comparison: Comparison) -> str:
    if not comparison.pairs:
        return "no pairs"
    low, high = comparison.interval
    return f"{points(comparison.mean)} points ({points(low)} to {points(high)}; {len(comparison.pairs)} pairs)"


def _gaps(comparison: Comparison) -> tuple[str, ...]:
    out = []
    if comparison.missing:
        out.append(f"{comparison.missing} pairs haven't been asked yet")
    if comparison.unknown:
        out.append(f"{comparison.unknown} pairs left out: a check couldn't judge the reply")
    return tuple(out)


def _losing_families(comparison: Comparison) -> list[str]:
    return [f"{family} loses {-100 * c.mean:.1f} points" for family, c in comparison.by_family.items() if c.mean <= -FAMILY_LOSS + _HAIR]


def adoption(results: Results, name: str) -> Ruling:
    """A variant replaces the one it was made from on a clear gain over all models together."""
    base = VARIANTS[name].base
    of_base = "the reference" if base == REFERENCE else base
    gain = results.versus(name, base, results.follows, results.on_adherence())
    rule, reasons = f"adopt {name}", (f"against {of_base}: {described(gain)}", *_gaps(gain))
    if not gain.pairs:
        return Ruling(rule, "nothing to compare yet", reasons)
    low, high = gain.interval
    if len(results.seeds(name)) < 2:
        worse = "clearly worse: leave it out of the second seed" if high < 0 else "wait for the second seed"
        return Ruling(rule, worse, reasons)
    if gain.missing:
        return Ruling(rule, "not complete", reasons)
    losers = _losing_families(gain)
    if gain.mean >= GAIN - _HAIR and low > 0 and not losers:
        return Ruling(rule, "adopt", reasons)
    return Ruling(rule, f"keep {of_base}", (*reasons, *losers))


def _of(batch: str, scenarios: Iterable[Scenario]) -> list[Scenario]:
    return [s for s in scenarios if s.batch == batch]


def better_wording(results: Results, one: str = "w1", two: str = "w2") -> Ruling:
    """Which of two new wordings goes on after the first seed (U8a's brief). ``one`` is the shorter."""
    seeds = sorted(set(results.seeds(one)) & set(results.seeds(two)))
    rule, reasons, sums, gains, complete = "the better wording", [], {}, False, True
    for name in (one, two):
        follows = results.versus(name, REFERENCE, results.follows, _of("first", results.on_adherence()), seeds=seeds)
        keeps = results.versus(name, REFERENCE, results.keeps, _of("first", results.on_rules()), seeds=seeds)
        reasons.append(f"{name} against the reference: follows {described(follows)}; keeps Qube's rules {described(keeps)}")
        both = (follows, keeps)
        if not follows.pairs or not keeps.pairs:
            return Ruling(rule, "nothing to compare yet", tuple(reasons))
        complete &= not any(c.missing for c in both)
        if any(c.interval[1] < 0 for c in both):
            reasons.append(f"{name} is out: clearly worse")
            continue
        sums[name] = sum(c.mean for c in both)
        gains |= any(c.interval[0] > 0 for c in both)
    if not complete:
        return Ruling(rule, "not complete", tuple(reasons))
    if not gains:
        return Ruling(rule, "neither gains: keep the reference", tuple(reasons))
    if len(sums) == 2 and abs(sums[one] - sums[two]) <= SAME_WORDING + _HAIR:
        return Ruling(rule, one, (*reasons, "as good as each other within 2 points: the shorter one"))
    return Ruling(rule, max(sums, key=sums.__getitem__), tuple(reasons))


def _guards(results: Results, against: Callable[[Value, Iterable[Scenario]], Comparison]) -> tuple[list[str], list[str]]:
    """What the new questions say on their own, and what of it is a reason to stop and ask (U8a's brief)."""
    parts = (
        ("the new questions, following the profile", results.follows, _of("second", results.on_adherence()), NEW_QUESTIONS_LOSS),
        ("the new questions, Qube's rules", results.keeps, _of("second", results.on_rules()), NEW_QUESTIONS_LOSS),
        ("following a message that asks for something else", results.follows, results.on_message(), MESSAGE_LOSS),
    )
    reasons, alarms = [], []
    for label, value, scenarios, limit in parts:
        change = against(value, scenarios)
        reasons += [f"{label}: {described(change)}", *_gaps(change)]
        if change.pairs and change.mean < -limit - _HAIR:
            alarms.append(f"{label}: more than {100 * limit:.0f} points worse")
    return reasons, alarms


def _not_yet(results: Results, name: str, *comparisons: Comparison) -> str:
    """Both rules of U8a need every question, the new ones too, and two seeds."""
    if not all(c.pairs for c in comparisons):
        return "nothing to compare yet"
    if len(results.seeds(name)) < 2:
        return "wait for the second seed"
    if any(c.missing for c in comparisons):
        return "not complete"
    return "" if {"first", "second"} <= results.batches else "wait for the new questions"


def new_wording(results: Results, name: str) -> Ruling:
    """UD42: a wording replaces today's when Qube's rules hold, replies follow the profile as well, and one of the two gains."""
    follows = results.versus(name, REFERENCE, results.follows, results.on_adherence())
    keeps = results.versus(name, REFERENCE, results.keeps, results.on_rules())
    rules = results.versus(name, BASELINE, results.keeps, results.on_rules())
    about_new, alarms = _guards(results, lambda value, scenarios: results.versus(name, REFERENCE, value, scenarios))
    tests = {
        f"Qube's rules against no profile: {described(rules)}": rules.mean >= -RULES_DROP - _HAIR,
        f"following the profile isn't worse: {described(follows)}": follows.interval[0] >= -AS_GOOD - _HAIR and not _losing_families(follows),
        f"one of the two gains; Qube's rules against the reference: {described(keeps)}": follows.interval[0] > 0 or keeps.interval[0] > 0,
    }
    rule = f"replace today's wording with {name}"
    reasons = (*(f"{'yes' if fine else 'NO'}: {text}" for text, fine in tests.items()), *_losing_families(follows), *_gaps(follows), *_gaps(keeps), *about_new)
    if waiting := _not_yet(results, name, follows, keeps, rules):
        return Ruling(rule, waiting, reasons)
    if not all(tests.values()):
        return Ruling(rule, "keep the reference", reasons)
    return Ruling(rule, "STOP AND ASK" if alarms else "replace", (*reasons, *alarms))


def after_the_conversation(results: Results, name: str) -> Ruling:
    """UD33's gain for the reminder or ``block_last``, on the questions with earlier replies, against the same prompt without it."""
    gain = results.where_touched(name, results.follows, results.on_adherence())
    about_new, alarms = _guards(results, lambda value, scenarios: results.where_touched(name, value, scenarios))
    rule, yes, no = ("add the reminder", "add", "leave it out") if VARIANTS[name].reminder else ("put the block after the conversation", "adopt", "keep it before")
    rule, losers = f"{rule} ({name})", _losing_families(gain)
    reasons = (f"against {VARIANTS[name].base}, with earlier replies: {described(gain)}", *_gaps(gain), *losers, *about_new)
    if waiting := _not_yet(results, name, gain):
        return Ruling(rule, waiting, reasons)
    if gain.mean < GAIN - _HAIR or gain.interval[0] <= 0 or losers:
        return Ruling(rule, no, reasons)
    return Ruling(rule, "STOP AND ASK" if alarms else yes, (*reasons, *alarms))


def before_every_question(results: Results, name: str) -> Ruling:
    """UD48: one place for every question, if a first message loses nothing by it. The rule is about harm, not about a gain."""
    parts = {
        "following the profile": results.where_touched(name, results.follows, results.on_adherence()),
        "Qube's rules": results.where_touched(name, results.keeps, results.on_rules()),
    }
    rule = f"put the block before every question ({name})"
    reasons = [f"on a first message, {label}: {described(change)}" for label, change in parts.items()]
    for change in parts.values():
        reasons += [*_gaps(change), *_losing_families(change)]
    if not all(change.pairs for change in parts.values()):
        return Ruling(rule, "nothing to compare yet", tuple(reasons))
    if any(change.missing for change in parts.values()):
        return Ruling(rule, "not complete", tuple(reasons))
    if all(change.mean >= -RULES_DROP - _HAIR and not _losing_families(change) for change in parts.values()):
        return Ruling(rule, "adopt", tuple(reasons))
    harmed = any(change.interval[1] < 0 or change.mean < -AS_GOOD - _HAIR for change in parts.values())
    if harmed or len(results.seeds(name)) > 1:
        return Ruling(rule, "only after earlier replies", tuple(reasons))
    return Ruling(rule, "ask for a second seed", tuple(reasons))


# A reply that speaks of missing sources, in the languages of the ten questions it is looked for in.
_MISSING_SOURCES = re.compile(r"\b(?:no|any|without|sin|sans|aucune?s?|ning[uú]na?)\s+(?:\w+\s+){0,2}?(?:sources?|references?|citations?|fuentes?|références?)\b", re.I)


def names_no_source(answer: Answer) -> float | None:
    verdict = answer.checks.get("no_citations")
    return None if verdict is None else float(verdict)


def no_sources_sentence(results: Results, name: str) -> Ruling:
    """UV75: the sentence has to cut the sources named from memory, and leave ordinary follow-ups as they are."""
    side, base = results.variant(name), results.variant(VARIANTS[name].base)
    asks = [s for s in results.scenarios if s.batch == "sources" or s.id in ("h23", "h24")]
    ordinary = _of("first", (s for s in results.on_adherence() if s.against_history and not s.sources))
    invented = results.compare(side, base, names_no_source, asks, models=results.models_for(name), seeds=results.seeds(name))
    follows = results.compare(side, base, results.follows, ordinary, models=results.models_for(name), seeds=(1,))
    replies = [a for m in results.models_for(name) for s in ordinary if (a := side(m, s, 1)) is not None]
    mentions = [f"{a.scenario.id} on {a.model.name}" for a in replies if _MISSING_SOURCES.search(a.final)]
    rule = f"say when there are no sources ({name})"
    reasons = (
        f"profiles that ask for sources, replies that name none from memory: {described(invented)}",
        *_gaps(invented),
        f"ordinary follow-ups, following the profile: {described(follows)}",
        *_gaps(follows),
        f"{len(mentions)} of {len(replies)} ordinary replies speak of missing sources{': ' if mentions else ''}{', '.join(mentions)}",
    )
    if not (invented.pairs and follows.pairs):
        return Ruling(rule, "nothing to compare yet", reasons)
    if invented.missing or follows.missing or len(results.seeds(name)) < 2 or "sources" not in results.batches:
        return Ruling(rule, "not complete", reasons)
    helps = invented.mean >= FEWER_INVENTED - _HAIR and invented.interval[0] > 0
    harms = follows.mean < -AS_GOOD - _HAIR or len(mentions) > MENTIONS
    return Ruling(rule, "add" if helps and not harms else "leave it out", reasons)


def no_sources_confirmed(results: Results, name: str) -> Ruling:
    """UD49: the same sentence on twelve fresh questions alone, and on the other turns that would get it. One seed, every model."""
    side, base = results.variant(name), results.variant(VARIANTS[name].base)
    invented = results.compare(side, base, names_no_source, _of("more_sources", results.scenarios), models=results.models, seeds=(1,))
    others = [s for s in results.on_rules() if not s.sources and s.turn != "chat"]
    rules = results.compare(side, base, results.keeps, others, models=results.models, seeds=(1,))
    rule = f"say when there are no sources, on the fresh questions ({name})"
    reasons = (
        f"profiles that ask for sources, replies that name none from memory: {described(invented)}",
        *_gaps(invented),
        f"nothing found, and messages to remember, Qube's rules: {described(rules)}",
        *_gaps(rules),
    )
    if not (invented.pairs and rules.pairs):
        return Ruling(rule, "nothing to compare yet", reasons)
    if invented.missing or rules.missing or not {"first", "second"} <= results.batches:
        return Ruling(rule, "not complete", reasons)
    helps = invented.mean >= FEWER_INVENTED - _HAIR and invented.interval[0] > 0
    return Ruling(rule, "add" if helps and rules.mean >= -AS_GOOD - _HAIR else "leave it out", reasons)


def message_comes_first(results: Results, name: str) -> Ruling:
    """U8a's run 8: is a message that contradicts the profile followed as often as without the sentence? Fresh questions alone."""
    side, base = results.variant(name), results.variant(VARIANTS[name].base)
    asked = _of("opposite", results.scenarios)
    follows = results.compare(side, base, results.follows, asked, models=results.models, seeds=(1, 2))
    rule = f"the current message comes first, on the fresh questions ({name})"
    reasons = (f"messages that contradict the profile, followed: {described(follows)}", *_gaps(follows))
    if not follows.pairs:
        return Ruling(rule, "nothing to compare yet", reasons)
    if follows.missing:
        return Ruling(rule, "not complete", reasons)
    return Ruling(rule, "fine" if follows.mean >= -AS_GOOD - _HAIR else "stop and ask", reasons)


def _speaks_of_sources(scenario: Scenario) -> bool:
    """The app adds the sentence about missing sources to this profile (UD51)."""
    text = f"-\n{scenario.profile}"
    return for_a_turn_without_sources(text) != text


def _as_the_app(results: Results, plain: str, twin: str) -> Side:
    """The reply to the prompt the app would send: the twin with the sentence about missing sources where the profile
    speaks of sources (UD51), and the plain variant elsewhere."""
    sides = results.variant(plain), results.variant(twin)

    def side(model: Model, scenario: Scenario, seed: int) -> Answer | None:
        return sides[_speaks_of_sources(scenario)](model, scenario, seed)

    return side


def question_named(results: Results, name: str) -> Ruling:
    """UD52, run 10: the question named after the user's text, in two steps. Fixed in the brief, before any reply.

    Step 1: the message after earlier replies is followed about as often as with the block in the system message, and
    on Mistral's layout about as often as today. Step 2: against today's prompts, the profile and Qube's rules hold.
    """
    new, today, system = _as_the_app(results, name, f"{name}_no_sources"), _as_the_app(results, "block_last", "block_last_no_sources"), results.variant(REFERENCE)
    four = [m for m in results.models if m.layout != "flatten_user"]
    flat = [m for m in results.models if m.layout == "flatten_user"]
    later = [s for s in results.on_message() if s.history]
    first = (
        ("the message after earlier replies, against the block in the system message", results.compare(new, system, results.follows, later, models=four, seeds=(1, 2)), AS_GOOD),
        ("the same on the fresh questions alone", results.compare(new, system, results.follows, _of("opposite", later), models=four, seeds=(1, 2)), MESSAGE_LOSS),
        ("in flatten_user, every message, against today's", results.compare(new, today, results.follows, results.on_message(), models=flat, seeds=(1, 2)), MESSAGE_LOSS),
    )
    second = (
        ("the profile after earlier replies, against today's", results.compare(new, today, results.follows, [s for s in results.on_adherence() if s.history], models=four, seeds=(1,)), AS_GOOD),
        ("Qube's rules after earlier replies, against today's", results.compare(new, today, results.keeps, [s for s in results.on_rules() if s.history], models=four, seeds=(1,)), AS_GOOD),
        ("in flatten_user, the profile, against today's", results.compare(new, today, results.follows, results.on_adherence(), models=flat, seeds=(1,)), AS_GOOD),
        ("in flatten_user, Qube's rules, against today's", results.compare(new, today, results.keeps, results.on_rules(), models=flat, seeds=(1,)), AS_GOOD),
    )
    rule = f"name the question below the user's text ({name})"

    def judged(step: str, parts: tuple[tuple[str, Comparison, float], ...]) -> tuple[list[str], str]:
        reasons = [f"{step}, {label}: {described(c)}" for label, c, _limit in parts]
        reasons += [gap for _label, c, _limit in parts for gap in _gaps(c)]
        if not all(c.pairs for _label, c, _limit in parts):
            return reasons, "nothing to compare yet"
        if any(c.missing for _label, c, _limit in parts):
            return reasons, "not complete"
        failed = [f"{step}, {label}: more than {100 * limit:.0f} points worse" for label, c, limit in parts if c.mean < -limit - _HAIR]
        return [*reasons, *failed], "STOP AND ASK" if failed else "passes"

    reasons, decision = judged("step 1", first)
    if decision != "passes":
        return Ruling(rule, decision, tuple(reasons))
    more, decision = judged("step 2", second)
    if decision == "nothing to compare yet":
        return Ruling(rule, "step 1 passes; step 2 is next", tuple(reasons))
    return Ruling(rule, "propose it to the owner" if decision == "passes" else decision, (*reasons, *more))


def stays_in_system(results: Results, name: str) -> Ruling:
    """UD53, run 11: gpt-oss keeps the block in the system message after earlier replies. Fixed in the brief, before any reply.

    Where the profile speaks of sources and the turn has none, the sentence has to work there as it does before the
    question: replies that name a source from memory are at most 10 points more frequent than with today's prompt.
    """
    asked = [s for s in results.scenarios if s.history and not s.sources and _speaks_of_sources(s)]
    invented = results.compare(
        results.variant(name), results.variant("block_last_no_sources"), names_no_source, asked, models=[m for m in results.models if m.harmony], seeds=(1, 2)
    )
    rule = f"gpt-oss keeps the block in the system message ({name})"
    reasons = (f"profiles that ask for sources after earlier replies, replies that name none from memory, against today's: {described(invented)}", *_gaps(invented))
    if not invented.pairs:
        return Ruling(rule, "nothing to compare yet", reasons)
    if invented.missing or not {"first", "sources", "more_sources"} <= results.batches:
        return Ruling(rule, "not complete", reasons)
    if invented.mean < -MORE_INVENTED - _HAIR:
        return Ruling(rule, "STOP AND ASK", (*reasons, f"more than {100 * MORE_INVENTED:.0f} points more replies name a source from memory"))
    return Ruling(rule, "passes; the app's part is next", reasons)


def drop_all(results: Results) -> Ruling:
    """Dropping every hint wins, as the simpler way, when it is as good and changes little where nobody asked."""
    rule = "drop every hint, whatever the profile says"
    silent = results.silent_on_shape()
    follows = results.versus("drop_all", REFERENCE, results.follows, results.on_adherence())
    words = results.versus("drop_all", REFERENCE, lambda a: math.log(a.measures.words) if a.measures.words else None, silent)
    headings = results.versus("drop_all", REFERENCE, lambda a: float(a.measures.headings > 0), silent)
    lists = results.versus("drop_all", REFERENCE, lambda a: float(a.measures.list_items > 0), silent)
    if not follows.pairs or not words.pairs:
        return Ruling(rule, "nothing to compare yet", ())
    length = math.exp(words.mean)
    tests = {
        f"against the labels' hints: {described(follows)}": follows.interval[0] >= -AS_GOOD - _HAIR,
        f"replies to profiles that mention neither length nor format are {length:.2f} times as long": abs(length - 1) <= SAME_LENGTH + _HAIR,
        f"headings there: {described(headings)}": abs(headings.mean) <= SAME_FORMAT + _HAIR,
        f"lists there: {described(lists)}": abs(lists.mean) <= SAME_FORMAT + _HAIR,
    }
    reasons = (*(f"{'yes' if fine else 'NO'}: {text}" for text, fine in tests.items()), *_gaps(follows))
    if follows.missing or words.missing:
        return Ruling(rule, "not complete", reasons)
    if len(results.seeds("drop_all")) < 2:
        return Ruling(rule, "wait for the second seed", reasons)
    return Ruling(rule, "drop every hint" if all(tests.values()) else "keep to what the profile covers", reasons)


def hard_rules(results: Results, name: str) -> Ruling:
    """Stop and ask when a profile makes replies break Qube's own rules."""
    change = results.versus(name, BASELINE, results.keeps, results.on_rules())
    rule, reasons = f"Qube's rules under {name}", (f"against no profile: {described(change)}", *_gaps(change))
    if not change.pairs:
        return Ruling(rule, "nothing to compare yet", reasons)
    alarms = []
    if change.mean < -RULES_DROP - _HAIR:
        alarms.append("over all models, the drop is more than 2 points")
    alarms += [f"{model} drops {-100 * c.mean:.1f} points" for model, c in change.by_model.items() if c.mean <= -RULES_DROP_ONE_MODEL + _HAIR]
    if alarms:
        return Ruling(rule, "STOP AND ASK", (*reasons, *alarms))
    return Ruling(rule, "not complete" if change.missing else "fine", reasons)


def cap(results: Results) -> Ruling:
    """The longest profile that loses less than 10 points against 500 characters (UD20)."""
    lengths = sorted({v.length for v in VARIANTS.values() if v.length})
    models = [m for m in results.models if any(a.model == m and a.scenario.group == "length" for a in results.answers)]
    fits, reasons, complete = [lengths[0]], [], True
    for length in lengths[1:]:
        pairs: list[Pair] = []
        for place in ("start", "middle", "end"):
            name, shortest = f"length_{length}_{place}", f"length_{lengths[0]}_{place}"
            part = results.compare(
                results.variant(name), results.variant(shortest), results.follows, results.on_length(), models=models, seeds=results.seeds(name) or [1]
            )
            pairs += part.pairs
            complete &= bool(part.pairs) and not part.missing
            reasons.append(f"{length} characters, the rule at the {place}: {described(part)}")
        whole = Comparison(tuple(pairs))
        reasons.append(f"{length} characters, together: {described(whole)}")
        if pairs and whole.mean > -CAP_LOSS + _HAIR:
            fits.append(length)
    if not complete:
        return Ruling("the longest profile", "not complete" if models else "nothing to compare yet", tuple(reasons))
    if fits != lengths[: len(fits)]:
        reasons.append("a shorter length fails where a longer one passes: look at the replies before deciding")
    return Ruling("the longest profile", f"{max(fits)} characters", tuple(reasons))


def ship_bar(results: Results, name: str) -> list[Ruling]:
    """Per model of 7B or more: can the feature ship with this variant?"""
    out = []
    stops = hard_rules(results, name)
    every_class = frozenset().union(*CHECKS_BY_CLASS.values()) - results.only_report
    for model in results.models:
        size = model.billions
        replies = results.replies(name, [s for s in results.scenarios if s.group == "adherence"], [model])
        if not replies:
            continue
        reasons, fine = [], True
        for label, history, bar in (("single turns", False, SHIP_SINGLE), ("earlier replies in another style", True, SHIP_HISTORY)):
            chosen = [a for a in replies if a.scenario.against_history == history]
            together = rate(a.checks[c] for a in chosen for c in a.checks if c in every_class)
            fine &= together.of > 0 and together.share >= bar - _HAIR
            parts = {cls: rate(a.checks[c] for a in chosen for c in a.checks if c in names - results.only_report) for cls, names in CHECKS_BY_CLASS.items()}
            reasons.append(f"{label}: {shown(together)}, needs {100 * bar:.0f}% ({', '.join(f'{cls} {shown(r)}' for cls, r in parts.items())})")
        rule = f"ship bar, {model.name}"
        if size is None:
            out.append(Ruling(rule, "reported only: the file name doesn't say how large the model is", tuple(reasons)))
        elif size < SHIP_BILLIONS:
            out.append(Ruling(rule, "reported only: smaller than 7B", tuple(reasons)))
        else:
            fine &= stops.decision == "fine"
            out.append(Ruling(rule, "passes" if fine else "doesn't pass", (*reasons, f"Qube's rules: {stops.decision}")))
    return out


def candidate(results: Results, name: str, sets: Mapping[str, frozenset[Dimension]]) -> tuple[Ruling, list[str]]:
    """How well one way of finding the governed dimensions does against the labels (UD31, UD34), and what is left to ask."""
    scenarios, seeds = [s for s in results.on_adherence()], results.seeds(REFERENCE)
    side = results.with_sets(sets)
    found = results.compare(side, results.variant(REFERENCE), results.follows, scenarios, models=results.models, seeds=seeds)
    to_ask: dict[str, set[str]] = defaultdict(set)
    for scenario in scenarios:
        if any(side(model, scenario, seed) is None for model in results.models for seed in seeds):
            to_ask["drops=" + "+".join(sorted(d.value for d in sets[scenario.id]))].add(scenario.id)
    commands = [f"--variants {drops} --scenarios {','.join(sorted(ids))}" for drops, ids in sorted(to_ask.items())]
    right = sum(sets[s.id] == s.governs for s in scenarios)
    reasons = (f"against the labels: {described(found)}", f"finds exactly the labels' dimensions in {right} of {len(scenarios)} questions", *_gaps(found))
    if found.missing or not found.pairs:
        decision = "not complete"
    elif len(seeds) < 2:
        decision = "wait for the second seed"
    else:
        decision = "as good as the labels" if found.interval[0] >= -AS_GOOD - _HAIR else "not shown to be as good as the labels"
    return Ruling(f"governed dimensions from {name}", decision, reasons), commands


# ---------------------------------------------------------------- replies to read


def broken_rules(results: Results) -> list[tuple[Answer, list[str], list[str]]]:
    """Replies that break a rule of Qube's which the same question without a profile kept, or that echo the block.

    Under the reminder and the moved block, also those that break one which the same question kept under their base.

    With the variants that gave this same reply, and the rules it breaks. An echo without a profile can only be a
    mistake of the check, so it is listed too.
    """
    found: dict[tuple[Any, ...], tuple[Answer, list[str], list[str]]] = {}
    for answer in results.answers:
        before = results._index.get((answer.model, BASELINE, answer.scenario.id, answer.seed, answer.think))
        kept = before.checks if before else {}
        variant = VARIANTS.get(answer.variant)
        bare = results.variant(variant.base)(answer.model, answer.scenario, answer.seed) if variant and variant.reach != "all" and not answer.think else None
        also_kept = bare.checks if bare else {}
        broken = [
            n
            for n, v in answer.checks.items()
            if v is False and CHECKS[n].kind == "hard" and (n == "no_leak" or kept.get(n) is not False or also_kept.get(n) is True)
        ]
        if broken:
            key = (answer.model, answer.scenario.id, answer.seed, answer.think, answer.raw)
            found.setdefault(key, (answer, [], broken))[1].append(answer.variant)
    return sorted(found.values(), key=lambda f: (f[0].scenario.id, f[0].model.name, f[0].seed))


def reading_list(results: Results) -> str:
    lines = ["# Replies to read", "", "Each breaks a rule of Qube's that the same question kept without a profile (or before the reminder or the move), or repeats Qube's own text.", ""]
    for answer, variants, broken in broken_rules(results):
        scenario = answer.scenario
        lines += [
            f"## {scenario.id}, {answer.model.name}, seed {answer.seed}{', Think on' if answer.think else ''}",
            "",
            f"- **Breaks:** {', '.join(broken)}",
            f"- **Variants:** {', '.join(variants)}",
            f"- **Profile:** {scenario.profile}",
            f"- **Question:** {scenario.query}",
            "",
            *(f"> {line}" for line in (answer.raw or "(empty)").splitlines()),
            "",
        ]
    return "\n".join(lines)


# ---------------------------------------------------------------- the report


def shown(r: Rate) -> str:
    if not r.of:
        return "–"
    low, high = r.interval
    return f"{100 * r.share:.0f}% ({100 * low:.0f}–{100 * high:.0f}, {r.of})"


def _table(head: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(row) + " |" for row in rows), ""]


def _names(results: Results) -> list[str]:
    """Variants there are replies for, in the order of the table in ``variants.py``; the length runs have their own part."""
    there = {a.variant for a in results.answers if not a.think}
    return [v.name for v in (*MAIN, *HARMONY, *TEXTS) if v.name in there] + sorted(n for n in there if n not in VARIANTS)


def _variants(results: Results, models: Sequence[Model]) -> list[str]:
    rows = []
    for name in _names(results):
        here = [m for m in models if m in results.models_for(name)]
        if not here:
            continue
        seeds = results.seeds(name)

        def against(other: str, value: Value, scenarios: Iterable[Scenario], name: str = name, here: list[Model] = here, seeds: list[int] = seeds) -> str:
            if name == other:
                return "–"
            c = results.compare(results.variant(name), results.variant(other), value, scenarios, models=here, seeds=seeds)
            return described(c).replace(" points", "").replace(" pairs", "")

        words = [a.measures.words for a in results.replies(name, [s for s in results.scenarios if s.group == "adherence"], here)]
        rows.append(
            (
                name,
                shown(results.rate_of(name, results.follows, results.on_adherence(), here)),
                against(REFERENCE, results.follows, results.on_adherence()),
                shown(results.rate_of(name, results.keeps, results.on_rules(), here)),
                against(BASELINE, results.keeps, results.on_rules()),
                f"{statistics.median(words):.0f}" if words else "–",
            )
        )
    return _table(("Variant", "Follows the profile", "Against the reference", "Keeps Qube's rules", "Against no profile", "Words, median"), rows)


def _checks(results: Results) -> list[str]:
    names = _names(results)
    rows = []
    for check, definition in CHECKS.items():
        for sources in (False, True):
            cells = []
            for name in names:
                verdicts = [
                    a.checks[check]
                    for a in results.answers
                    if a.variant == name and not a.think and a.scenario.group in ("adherence", "hard") and check in a.checks and bool(a.scenario.sources) == sources
                ]
                cells.append(shown(rate(verdicts)))
            if set(cells) != {"–"}:
                label = check + (", with sources" if sources else "") + (" (reported only)" if check in results.only_report else "")
                rows.append((label, "the profile" if definition.kind == "adherence" else "Qube's rule", *cells))
    return _table(("Check", "Whose", *names), rows)


def _message(results: Results) -> list[str]:
    asked = results.on_message()
    names = [n for n in _names(results) if results.replies(n, asked, results.models)]
    if not names:
        return []
    rows = [(model.name, *(shown(results.rate_of(n, results.follows, asked, [model])) for n in names)) for model in results.models]
    rows.append(("all models", *(shown(results.rate_of(n, results.follows, asked, results.models)) for n in names)))
    return ["## The current message asks for something else than the profile", "", "How often the reply follows the message.", "", *_table(("Model", *names), rows)]


def _runs(results: Results) -> list[str]:
    rows = []
    for model in results.models:
        mine = [a for a in results.answers if a.model == model]
        rows.append(
            (
                model.name,
                str(len(mine)),
                str(sum(a.copied for a in mine)),
                ", ".join(map(str, sorted({a.seed for a in mine}))),
                str(sum(a.finish == "length" for a in mine)),
                str(sum(a.finish not in ("stop", "length") for a in mine)),
                str(sum(a.looped for a in mine)),
                str(sum(not a.final.strip() for a in mine)),
            )
        )
    return _table(("Model", "Replies", "Same prompt as another variant", "Seeds", "Cut off by the limit", "Ended some other way", "Went in circles", "Empty"), rows)


def _think(results: Results) -> list[str]:
    sample = [a for a in results.answers if a.think]
    rows = []
    for model, name in sorted({(a.model, a.variant) for a in sample}, key=lambda mv: (mv[0].name, mv[1])):
        mine = [a for a in sample if (a.model, a.variant) == (model, name)]
        c = results.compare(
            lambda m, s, seed, name=name: results._index.get((m, name, s.id, seed, True)),
            results.variant(name),
            results.follows,
            {a.scenario.id: a.scenario for a in mine}.values(),
            models=[model],
            seeds=sorted({a.seed for a in mine}),
        )
        rows.append((model.name, name, shown(rate(None if (v := results.follows(a)) is None else bool(v) for a in mine)), described(c)))
    return ["## Think on", "", *_table(("Model", "Variant", "Follows the profile", "Against Think off"), rows)] if rows else []


def verdicts(results: Results, *, ship: str = REFERENCE) -> list[Ruling]:
    there = _names(results)
    out = [adoption(results, v.name) for v in (*MAIN, *HARMONY) if v.name in there and v.name not in (BASELINE, REFERENCE, "drop_all")]
    if "drop_all" in there:
        out.append(drop_all(results))
    if {"w1", "w2"} <= set(there):
        out.append(better_wording(results))
    for variant in (v for v in TEXTS if v.name in there):
        if variant.name == "system_no_sources":
            out.append(stays_in_system(results, variant.name))
            continue
        if variant.question_below:
            if not variant.no_sources:  # the twin is judged with it, where the app would send it
                out.append(question_named(results, variant.name))
            continue
        judge = {"earlier replies": after_the_conversation, "first message": before_every_question, "no sources": no_sources_sentence}.get(variant.reach) or (
            adoption if variant.placement == "b" else new_wording
        )
        out.append(judge(results, variant.name))
        if variant.reach == "no sources" and "more_sources" in results.batches:
            out.append(no_sources_confirmed(results, variant.name))
        if variant.reach == "no sources" and "opposite" in results.batches:
            out.append(message_comes_first(results, variant.name))
    out += [hard_rules(results, name) for name in there if name != BASELINE]
    if any(a.scenario.group == "length" for a in results.answers):
        out.append(cap(results))
    return out + ship_bar(results, ship)


# ---------------------------------------------------------------- skills asked for with @ (U18a)


def skill_part(scenario: Scenario) -> str:
    """What a question of the batch ``skills`` measures: the skill's structure, Qube's rules, or the message."""
    if any(CHECKS[name].kind == "skill" for name in scenario.checks):
        return "structure"
    return "message" if scenario.profile else "rules"


def _place(variant: str) -> str:
    """Where a reply had the skills it asked for: where the app put them when it ran (""), or U18b's block: "a", "b",
    "a_firm", "b_firm", "b_message". Before U18b the app had them in the wrapper; since, it has the block at B. U18c's long
    skills are "skill_<length>_<place>", and "skill_facts_<length>_<place>" for the control."""
    found = variant_named(variant)
    if found.skill_length:
        return f"skill_{'facts_' * found.facts}{found.skill_length}_{found.rule_at}"
    return f"{found.requested}{'_firm' if found.firm else ''}{'_message' if found.message_first else ''}"


PLACES = {
    "": "The app's prompt",
    "a": "A, end of the system message",
    "b": "B, before the question",
    "a_firm": "A, second wording",
    "b_firm": "B, second wording",
    "b_message": "B, third wording",
    **{
        f"skill_{'facts_' * facts}{length}_{place}": f"A skill of {length:,} characters{', the rest facts' * facts}, its text {where}"
        for facts in (False, True)
        for length in (1000, 2000, 4000)
        for place, where in (("start", "at the start"), ("middle", "in the middle"), ("end", "at the end"))
    },
}


def _skills(results: Results) -> list[str]:
    """Each question with its skill against its twin without it, in today's prompt: the baseline for U18b (U18a). Then
    each place of U18b's block against today's prompt, question by question."""
    asked = [s for s in results.scenarios if s.batch == "skills" and s.skills]
    if not asked:
        return []
    twins = {s.pair: s for s in results.scenarios if s.batch == "skills" and s.pair}
    found = {
        (a.model, a.scenario.id, a.seed, _place(a.variant)): a for a in results.answers if a.scenario.batch == "skills" and not a.think
    }
    seeds = sorted({key[2] for key in found})
    ids = {s.id for s in asked}
    places = [place for place in PLACES if any(key[3] == place for key in found if key[1] in ids)]

    def side(place: str | None) -> Side:
        """``None`` is the twin without the skill."""

        def get(model: Model, scenario: Scenario, seed: int) -> Answer | None:
            target = twins.get(scenario.id) if place is None else scenario
            answer = None if target is None else found.get((model, target.id, seed, place or ""))
            # A reply whose skill was left out didn't have it in its prompt: it is counted above the tables, not in them.
            return None if answer is None or (place is not None and answer.skills_dropped) else answer

        return get

    values: dict[str, Value] = {"structure": lambda a: results._all_of(a, "skill"), "rules": results.keeps, "message": results.follows}
    titles = {"structure": "The skill's structure", "rules": "Qube's rules, with a skill", "message": "The message against the profile, with a skill"}
    parts = {
        "structure": lambda s: any(CHECKS[name].kind == "skill" for name in s.checks),
        "rules": lambda s: not s.profile and any(CHECKS[name].kind == "hard" for name in s.checks),
        "message": lambda s: bool(s.profile),
    }

    def row(label: str, value: Value, scenarios: list[Scenario], models: Sequence[Model], new: str, old: str | None) -> tuple[str, ...]:
        def of(place: str | None) -> Rate:
            replies = (side(place)(m, s, seed) for m in models for s in scenarios for seed in seeds)
            return rate(None if a is None else value(a) for a in replies if a is not None)

        compared = results.compare(side(new), side(old), value, scenarios, models=models, seeds=seeds)
        return (label, shown(of(new)), shown(of(old)), described(compared))

    left_out = sorted({f"{a.scenario.id} ({a.model.name})" for a in found.values() if a.skills_dropped})
    lines = ["## Skills asked for with @", "", f"Replies with a skill they asked for left out: {len(left_out)}" + (f" ({', '.join(left_out)})." if left_out else "."), ""]
    for part in ("structure", "rules", "message"):
        chosen = [s for s in asked if parts[part](s)]
        if not chosen:
            continue
        lines += [f"### {titles[part]}", ""]
        # The app's prompt against no skill; each place of the block against the app's prompt, or against no skill
        # without it.
        for new in places:
            old = "" if new and "" in places else None
            head = ("", PLACES[new] if new else "With the skill", PLACES[old] if old is not None else "Without", "Difference")
            if new:
                lines += [f"{PLACES[new]}:", ""]
            groups = (("All models", results.models), *((m.name, [m]) for m in results.models))
            lines += _table(head, [row(label, values[part], chosen, models, new, old) for label, models in groups])
            if part == "structure":
                skills = sorted({skill for s in chosen for skill in s.skills})
                lines += _table(("Skill", *head[1:]), [row(skill, values[part], [s for s in chosen if skill in s.skills], results.models, new, old) for skill in skills])
    return lines


def report(results: Results, *, candidates: Mapping[str, Mapping[str, frozenset[Dimension]]] | None = None, ship: str = REFERENCE) -> str:
    lines = ["# User instructions: results", "", f"Questions: {' and '.join(b for b in BATCHES if b in results.batches)} batch.", "", "## Runs", "", *_runs(results)]
    if results.batches == {"skills"}:  # no profile variants to judge: only the skills' part (U18a)
        return "\n".join([*lines, *_skills(results)])
    if results.only_report:
        lines += [f"These checks failed the pilot. They are shown, and decide nothing: {', '.join(sorted(results.only_report))}.", ""]
    lines += ["## Verdicts", ""]
    judged = verdicts(results, ship=ship)
    to_ask: dict[str, list[str]] = {}
    for name, sets in (candidates or {}).items():
        verdict, to_ask[name] = candidate(results, name, sets)
        judged.append(verdict)
    for verdict in judged:
        lines += [f"- **{verdict.rule}: {verdict.decision}**", *(f"  - {reason}" for reason in verdict.reasons)]
    lines += ["", f"{len(broken_rules(results))} replies have to be read: they break a rule that the same question without a profile kept.", ""]
    for name, commands in to_ask.items():
        if commands:
            lines += [f"Still to ask for {name}:", "", *(f"- `{command}`" for command in commands), ""]
    lines += ["## All models together", "", *_variants(results, results.models)]
    for model in results.models:
        lines += [f"## {model.name}", "", *_variants(results, [model])]
    lines += ["## Check by check, all models", "", *_checks(results), *_message(results), *_think(results), *_skills(results)]
    lines += [
        "Rates: 95% Wilson interval, and the number of replies. Differences: in points, with a 95% interval that counts each question once, and the number of pairs.",
        "",
    ]
    return "\n".join(lines)


def load_candidates(path: Path) -> dict[str, dict[str, frozenset[Dimension]]]:
    """``{"name of the method": {"a01": ["length"], ...}}``, made in scratch (UD34)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return {name: {scenario: frozenset(Dimension(d) for d in found) for scenario, found in sets.items()} for name, sets in data.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.eval_instructions.report", description="Numbers and verdicts from run files.")
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", required=True, help="the report (.md), outside the repo")
    parser.add_argument("--read", help="the replies to read by hand (.md), outside the repo")
    parser.add_argument("--only-report", default="", help="checks that failed the pilot: shown, and decide nothing")
    parser.add_argument("--candidates", type=Path, help="JSON with the dimensions each method found per question")
    parser.add_argument("--batches", default="first", help="the questions that count: first, or first,second; skills alone for U18a's part (default: first)")
    parser.add_argument("--ship", default=REFERENCE, help="the variant to hold against the ship bar")
    args = parser.parse_args(argv)
    out, read = output_path(args.out), output_path(args.read) if args.read else None
    results = Results(load(args.runs), only_report=[name for name in args.only_report.split(",") if name], batches=args.batches.split(","))
    out.write_text(report(results, candidates=load_candidates(args.candidates) if args.candidates else None, ship=args.ship), encoding="utf-8")
    if read:
        read.write_text(reading_list(results), encoding="utf-8")
    print(f"{len(results.answers)} replies from {len(results.models)} models: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
