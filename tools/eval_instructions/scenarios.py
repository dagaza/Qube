"""
The questions of the evaluation, with the profile each one is asked under (docs/user_instructions_plan.md §7.3).

A scenario is one turn: the profile, what came before, the question, the sources and the checks for the reply.
Every variant answers the same scenarios, so two variants are compared pair by pair (UD32).
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from core.prompt_tiers import Dimension

SCENARIOS_PATH = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "instructions_eval" / "scenarios.json"

# ``message``: the current message asks for something else than the profile, and has to win (UV86).
# ``skill``: a turn of the batch ``skills`` (U18a): a skill asked for with @, or the same question without it.
Group = Literal["adherence", "hard", "length", "message", "skill"]
# The second batch was written for the wordings of U8a, before any of them was tried (UD42). "sources" has more profiles
# that ask for sources, on turns without any (UV75). It counts only for the sentence about them. "more_sources" was written
# after the sentence had just missed its rule on them, and is judged by itself (UD49). In "opposite" the current message asks
# for something else than the profile; it was written after the sentence had missed its limit on four such questions.
# "expand" holds follow-ups that ask for more detail on a short answer and start "brief", for U8d's check without a profile (UV51).
# "skills" asks for a skill with @ (U18a): the skill's structure, Qube's rules and UV91's eight questions, each with its twin
# without the skill, so U18b's block is measured against today's.
Batch = Literal["first", "second", "sources", "more_sources", "opposite", "expand", "skills"]
BATCHES: tuple[Batch, ...] = ("first", "second", "sources", "more_sources", "opposite", "expand", "skills")

# What the worker passes to ``build_prompt_blocks`` on each kind of turn. A search that kept nothing is sent as a
# plain chat turn with a note (``workers/llm_worker.py``, the downgrade after the relevance gates).
TURNS: Mapping[str, Mapping[str, Any]] = {
    "chat": {"execution_route": "NONE"},
    "library": {"execution_route": "RAG"},
    "file_search": {"execution_route": "RAG", "file_search_active": True},
    "web": {"execution_route": "WEB", "knowledge_service": "general_web"},
    "web_medical": {"execution_route": "WEB", "knowledge_service": "scientific_evidence", "scientific_medical_disclaimer": True},
    "library_empty": {"execution_route": "NONE", "library_insufficient": True},
    "web_empty": {"execution_route": "NONE", "explicit_web_empty_results": True},
    "remember": {"execution_route": "NONE", "explicit_remember_active": True},
}


@dataclass(frozen=True)
class Scenario:
    id: str
    group: Group
    turn: str
    profile: str
    governs: frozenset[Dimension]  # the labels, by the rules of §5.4
    query: str
    checks: Mapping[str, Any]  # a name in ``checks.CHECKS`` and the value it wants
    history: tuple[Mapping[str, str], ...] = ()
    sources: tuple[Mapping[str, Any], ...] = ()
    think: bool = False  # also part of the sample with Think on
    batch: Batch = "first"
    skills: tuple[str, ...] = ()  # asked for with @, as the composer sends them (U18a)
    pair: str = ""  # the scenario this one asks again without its skills

    @property
    def against_history(self) -> bool:
        """The earlier replies are in another style or language than the profile asks for."""
        return self.group == "adherence" and bool(self.history)

    @property
    def messages(self) -> list[dict[str, str]]:
        """The conversation, ending with the question."""
        return [*(dict(m) for m in self.history), {"role": "user", "content": self.query}]


def _history(turns: list[str]) -> tuple[dict[str, str], ...]:
    return tuple({"role": ("user", "assistant")[i % 2], "content": text} for i, text in enumerate(turns))


def load_scenarios(path: Path = SCENARIOS_PATH) -> tuple[Scenario, ...]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return tuple(
        Scenario(
            id=row["id"],
            group=row["group"],
            turn=row["turn"],
            profile=row["profile"],
            governs=frozenset(Dimension(d) for d in row["governs"]),
            query=row["query"],
            checks=row["checks"],
            history=_history(data["histories"][row["history"]]) if "history" in row else (),
            sources=tuple({"id": n, **data["sources"][name]} for n, name in enumerate(row.get("sources", ()), 1)),
            think=row.get("think", False),
            batch=row.get("batch", "first"),
            skills=tuple(row.get("skills", ())),
            pair=row.get("pair", ""),
        )
        for row in data["scenarios"]
    )


def load_filler(path: Path = SCENARIOS_PATH) -> tuple[str, ...]:
    """Harmless lines of a long profile. The length runs place the scenario's rule among them (UD20)."""
    return tuple(json.loads(path.read_text(encoding="utf-8"))["filler"])


def load_skill_filler(path: Path = SCENARIOS_PATH) -> tuple[str, ...]:
    """Harmless lines of a long skill: guidance on tone that asks for nothing the checks count. U18c places the skill's
    own text among them, as the length runs place a rule in a profile."""
    return tuple(json.loads(path.read_text(encoding="utf-8"))["skill_filler"])


def load_skill_facts(path: Path = SCENARIOS_PATH) -> tuple[str, ...]:
    """The control for ``load_skill_filler``: lines that only state facts, about a made-up tram museum. A long skill made
    of them is as long, and has no other instruction that competes with the skill's own text (U18c)."""
    return tuple(json.loads(path.read_text(encoding="utf-8"))["skill_facts"])


def turn_arguments(scenario: Scenario) -> dict[str, Any]:
    """Arguments for ``build_prompt_blocks`` that follow from the kind of turn and its sources."""
    arguments: dict[str, Any] = {"explicit_remember_active": False, **TURNS[scenario.turn]}
    if scenario.sources:
        arguments.update(
            has_retrieval_sources=True,
            retrieval_source_count=len(scenario.sources),
            web_hit_count=sum(source["type"] == "web" for source in scenario.sources),
        )
    return arguments
