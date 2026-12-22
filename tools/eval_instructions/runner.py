"""
Runs scenarios through the app's own chat path (docs/user_instructions_plan.md §7.3, UV41).

A plain question is first asked as a real ``LLMWorker`` turn that stops before the model. What the app would have
sent is recorded, and every variant is built from that record. A turn with sources can't be had without a search,
so it is put together from the same record and the scenario's made-up sources. Either way the worker's own
``_stream_via_native`` asks the model, so the prompt contract, stops, sampling, stream filters and citation repair
are the app's.

Importing this module imports the app. ``__main__`` checks the home folder and closes the network before it does.
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any
from unittest.mock import patch

from PyQt6.QtCore import Qt

import core.prompt_contract as prompt_contract
import workers.llm_worker as llm_worker
import workers.native_llama_engine as native_engine
from core.app_settings import get_skill_settings
from core.discourse_intent import FollowUpClassification, FollowUpKind
from core.prompt_blocks import resolve_retrieval_wrapper_mode
from core.skills.activation import activate_skills
from core.skills.context import build_skill_context
from core.skills.types import SkillActivationResult
from core.turn_context import TurnContext
from tools.eval_instructions.checks import Reply, checks_for, measure, run_checks
from tools.eval_instructions.scenarios import Scenario, turn_arguments
from tools.eval_instructions.variants import Prompt, Variant, build, frame_of, harmony_rendering, variant_named

# In every prompt, so that a run that goes past midnight keeps its prompts.
PROMPT_DATE = "2026-01-15"
# Kinds of turn the worker can be asked for without a search.
PLAIN_TURNS = frozenset({"chat", "remember"})
STUB_ANSWER = "Stub answer. [1]"
_NO_FOLLOW_UP = FollowUpClassification(FollowUpKind.NONE, 0.0)


class StubEngine(native_engine.NativeLlamaEngine):
    """No model: answers every turn with one sentence. ``kind`` is a prompt layout, or ``harmony`` for gpt-oss."""

    def __init__(self, kind: str = "system_ok", answer: str = STUB_ANSWER) -> None:
        super().__init__()
        self._harmony_model_active = kind == "harmony"
        self._layout = "system_ok" if kind == "harmony" else kind
        self.answer = answer
        self.requests: list[dict[str, Any]] = []

    def get_model_reasoning_telemetry(self) -> dict[str, Any]:
        return {"prompt_layout": self._layout, "prompt_layout_source": "stub"}

    def enqueue_generation(self, messages, temperature, max_tokens, token_queue, done_event, **options) -> None:
        self.requests.append({"messages": copy.deepcopy(messages), "temperature": temperature, "max_tokens": max_tokens, **options})
        token_queue.put(("delta", self.answer))
        token_queue.put(("end", self.answer))
        done_event.set()

    def enqueue_simple_completion(self, messages, temperature, max_tokens, out, done_event, **options) -> None:
        out.append("")
        done_event.set()


@dataclass(frozen=True)
class AppTurn:
    """What the app sends on a scenario's turn when no profile is active."""

    blocks: dict[str, Any]  # the arguments for ``build_prompt_blocks``
    context: TurnContext
    layout: str
    request: dict[str, Any] | None  # what reached the engine; None for a turn that was put together here
    follow_up: FollowUpClassification = _NO_FOLLOW_UP
    skills: SkillActivationResult | None = None  # what ``activate_skills`` made of the turn (U18a)

    def skills_record(self) -> dict[str, Any]:
        """The skills that went into the prompt, and those asked for that were left out, and why (U16)."""
        if self.skills is None:
            return {"skills_active": [], "skills_dropped": []}
        record = self.skills.telemetry_dict()
        return {"skills_active": [a["id"] for a in record["skills_active"]], "skills_dropped": record["skills_dropped"]}


@dataclass(frozen=True)
class Question:
    """One prompt, ready to be asked."""

    scenario: Scenario
    variant: Variant
    app: AppTurn
    prompt: Prompt
    context: TurnContext
    parameters: dict[str, Any]
    sha: str  # of everything the model gets, except the seed


class Bench:
    """A worker without a window, one engine, and the questions for it."""

    def __init__(self, engine: Any, *, embedder: Any, store: Any, db: Any, prompt_date: str | None = PROMPT_DATE) -> None:
        self.engine = engine
        self.prompt_date = prompt_date
        self.db = db
        self.worker = llm_worker.LLMWorker(embedder, store, db, native_engine=engine, sidecar_client=None)
        self.worker.set_engine_mode("internal")
        self.worker.USE_COGNITIVE_ROUTER = False  # plain chat, and no search
        self.worker.start = self.worker.run  # one turn at a time, in this thread
        self._notices: list[dict[str, Any]] = []
        self.worker.turn_notice.connect(lambda _session, notice: self._notices.append(dict(notice)))
        self._app_turns: dict[str, AppTurn] = {}

    @property
    def harmony(self) -> bool:
        return bool(self.worker._harmony_model_active())

    # -------------------------------------------------------- what the app sends

    def app_turn(self, scenario: Scenario) -> AppTurn:
        if scenario.id not in self._app_turns:
            plain = scenario.turn in PLAIN_TURNS
            self._app_turns[scenario.id] = self._recorded(scenario) if plain else self._assembled(scenario)
        return self._app_turns[scenario.id]

    def _recorded(self, scenario: Scenario) -> AppTurn:
        """A real turn of the worker, in a chat of its own, with the engine's answer cut short."""
        session = self.db.create_session(title="evaluation")
        for n, message in enumerate(scenario.history):
            self.db.add_message(session, message["role"], message["content"], timestamp=f"2026-01-15 10:00:{n:02d}")
        seen: dict[str, Any] = {}
        real_blocks, real_render, real_skills = llm_worker.build_prompt_blocks, llm_worker.render_messages, llm_worker.activate_skills
        real_context = self.worker._resolve_turn_context_for_turn

        def blocks(**arguments: Any) -> Any:
            seen["blocks"] = arguments
            return real_blocks(**arguments)

        def render(built: Any, layout: str) -> Any:
            seen["layout"] = layout
            return real_render(built, layout)

        def skills(*arguments: Any, **options: Any) -> SkillActivationResult:
            seen["skills"] = real_skills(*arguments, **options)
            return seen["skills"]

        def context(**arguments: Any) -> TurnContext:
            seen["follow_up"] = arguments["follow_up"]
            seen["context"] = real_context(**arguments)
            return seen["context"]

        def answer(messages, temperature, max_tokens, token_queue, done_event, **options) -> None:
            seen["request"] = {"messages": copy.deepcopy(messages), "temperature": temperature, "max_tokens": max_tokens, **options}
            token_queue.put(("end", STUB_ANSWER))
            done_event.set()

        def no_helper(_messages, _temperature, _max_tokens, out, done_event, **_options) -> None:
            out.append("")
            done_event.set()

        with (
            patch.object(llm_worker, "build_prompt_blocks", blocks),
            patch.object(llm_worker, "render_messages", render),
            patch.object(llm_worker, "activate_skills", skills),
            patch.object(self.worker, "_resolve_turn_context_for_turn", context),
            patch.object(self.engine, "enqueue_generation", answer),
            patch.object(self.engine, "enqueue_simple_completion", no_helper),
        ):
            # The skills go as the composer sends them: none, unless the scenario asks for some (U18a).
            self.worker.generate_response(scenario.query, session, **({"enforced_skills": scenario.skills} if scenario.skills else {}))
        if "request" not in seen:
            raise RuntimeError(f"the worker didn't get as far as the model on scenario {scenario.id}")
        return AppTurn(seen["blocks"], seen["context"], seen["layout"], seen["request"], seen["follow_up"], seen.get("skills"))

    def _assembled(self, scenario: Scenario) -> AppTurn:
        """A turn after a search: the worker's own defaults, with what the search would have changed."""
        # With a conversation, what the app makes of a follow-up comes from a real turn on the same question.
        plain = self._recorded(scenario) if scenario.history else self.app_turn(_ORDINARY)
        turn = turn_arguments(scenario)
        route = turn["execution_route"]
        sources = [dict(source) for source in scenario.sources]
        self.worker.prompt = scenario.query
        context = self.worker._resolve_turn_context_for_turn(
            execution_route=route,
            follow_up=plain.follow_up,
            prior_turn_unreliable=False,
            has_retrieval_sources=bool(sources),
            history_turn_count=len(scenario.messages),
        )
        service = turn.get("knowledge_service")
        skills = activate_skills(
            build_skill_context(
                user_query=scenario.query,
                clean_query=scenario.query,
                execution_route=route,
                all_ui_sources=sources,
                follow_up_active=plain.follow_up.active,
                explicit_remember_active=False,
                file_search_active=bool(turn.get("file_search_active")),
                narrative_active=False,
                explicit_web_empty_results=bool(turn.get("explicit_web_empty_results")),
                knowledge_service=service,
            ),
            settings=get_skill_settings(),
            # Those asked for with @, then the one the worker adds for scientific evidence (``_turn_forced_skill_ids``).
            forced_skill_ids=tuple(
                dict.fromkeys((*scenario.skills, *(("scientific_research",) if service == "scientific_evidence" and sources else ())))
            ),
        )
        blocks = {
            **plain.blocks,
            **turn,
            "conversation_history": plain.blocks["conversation_history"] if scenario.history else scenario.messages,
            "retrieval_context": self.worker._format_sources_for_llm_prompt(sources),
            "retrieval_wrapper_mode": resolve_retrieval_wrapper_mode(route, bool(sources)),
            "reply_shape_hint": context.reply_shape.system_reply_hint,
            "reply_shape_parts": context.reply_shape.hint_parts,
            "skill_guidance": skills.prompt_block,
            "requested_approach": skills.requested_block,
        }
        return AppTurn(blocks, context, plain.layout, None, skills=skills)

    # -------------------------------------------------------- asking

    def question(self, scenario: Scenario, variant: Variant) -> Question:
        app = self.app_turn(scenario)
        blocks = {**app.blocks, "current_date": self.prompt_date}
        prompt = build(variant, scenario, blocks, app.context.reply_shape, app.layout)
        context = replace(app.context, reply_shape=prompt.policy)
        parameters = self.worker._generation_params_from_turn_context(context, native=True)
        with harmony_rendering(variant):
            text = (
                prompt_contract.render_harmony_final_prompt(prompt.messages, reply_shape_policy=prompt.policy)
                if self.harmony
                else prompt.messages
            )
        sha = hashlib.sha256(json.dumps([text, parameters], sort_keys=True).encode("utf-8")).hexdigest()[:16]
        return Question(scenario, variant, app, prompt, context, parameters, sha)

    def is_its_base(self, scenario: Scenario, variant: Variant) -> bool:
        """Nothing new to ask: the variant changes only some prompts, and not this one."""
        return variant.reach != "all" and self.question(scenario, variant).sha == self.question(scenario, variant_named(variant.base)).sha

    def ask(self, question: Question, *, seed: int | None, think: bool = False) -> dict[str, Any]:
        """The model's answer before Qube repairs its citations, and the one the user sees."""
        worker, before_repair = self.worker, {"text": ""}
        repair = worker._finalize_turn_citations

        def record_and_repair(text: str, *arguments: Any, **options: Any) -> Any:
            before_repair["text"] = text
            return repair(text, *arguments, **options)

        parameters = copy.deepcopy(question.parameters)
        if seed is not None:
            parameters["sampling_overrides"]["seed"] = seed
        sources = [dict(source) for source in question.scenario.sources]
        worker.session_id = None  # nothing is saved, and no turn sees another one
        worker._reset_turn_trace_capture_state()  # among others: the reasoning so far, and "this reply went in circles"
        worker.prompt = question.scenario.query
        self._notices.clear()
        errors: list[str] = []
        to_the_engine = self.engine.enqueue_generation

        def note_errors(messages, temperature, max_tokens, token_queue, done_event, **options) -> None:
            put = token_queue.put

            def noting(item: Any, *arguments: Any, **more: Any) -> None:
                if item[0] == "error":
                    errors.append(str(item[1]))
                put(item, *arguments, **more)

            token_queue.put = noting
            to_the_engine(messages, temperature, max_tokens, token_queue, done_event, **options)

        started = time.monotonic()
        with (
            harmony_rendering(question.variant),
            patch.object(worker, "_finalize_turn_citations", record_and_repair),
            patch.object(self.engine, "enqueue_generation", note_errors),
            patch.object(native_engine, "get_native_reasoning_display_user_override", lambda: think or None),
        ):
            final = worker._stream_via_native(
                question.prompt.messages,
                sources,
                retrieval_context=question.app.blocks.get("retrieval_context") or "",
                execution_route=question.app.blocks["execution_route"],
                turn_ctx=question.context,
                gen_params=parameters,
            )
        if errors:  # the engine's failure, not the model's answer
            raise RuntimeError(f"the engine failed on scenario {question.scenario.id}, {question.variant.name}: {errors[0]}")
        raw = before_repair["text"]
        if raw.strip() == llm_worker.NATIVE_EMPTY_VISIBLE_OUTPUT_MSG.strip():
            raw = final = ""  # Qube's own words, not the model's
        return {
            "raw": raw,
            "final": final,
            "reasoning": worker._turn_reasoning_text,
            "seconds": round(time.monotonic() - started, 1),
            "finish": worker._turn_model_finish,
            "looped": worker._turn_stream_degeneration_cancelled,
            "notices": list(self._notices),
        }


_NO_PROFILE = Variant("no_profile", profile=False)
_ORDINARY = Scenario("ordinary", "adherence", "chat", "", frozenset(), "Tell me about tomato plants.", {})


# ---------------------------------------------------------------- does the tool send what the app sends?


def differences_from_the_app(bench: Bench, scenarios: Iterable[Scenario]) -> dict[str, list[str]]:
    """Per plain scenario, which parts of the request differ from the app's own turn (A14). Asks no model."""
    out: dict[str, list[str]] = {}
    for scenario in scenarios:
        if scenario.turn not in PLAIN_TURNS:
            continue
        app = bench.app_turn(scenario).request or {}
        sent: dict[str, Any] = {}

        def answer(messages, temperature, max_tokens, token_queue, done_event, **options) -> None:
            sent.update(messages=messages, temperature=temperature, max_tokens=max_tokens, **options)
            token_queue.put(("end", STUB_ANSWER))
            done_event.set()

        with patch.object(bench.engine, "enqueue_generation", answer):
            bench.ask(bench.question(scenario, _NO_PROFILE), seed=None)
        names = {name for name in (*app, *sent) if not name.startswith("debug_")}
        out[scenario.id] = sorted(name for name in names if app.get(name) != sent.get(name))
    return out


# ---------------------------------------------------------------- the run file


class RunFile:
    """One JSON object per line: a header for each start, then the replies. A stopped run goes on where it was."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.replies: list[dict[str, Any]] = []
        self.headers: list[dict[str, Any]] = []
        if path.exists():
            text = path.read_text(encoding="utf-8")
            whole = text[: text.rfind("\n") + 1]  # a line cut off by a crash doesn't count
            if whole != text:
                path.write_text(whole, encoding="utf-8")
            for line in whole.splitlines():
                row = json.loads(line)
                (self.headers if "model" in row else self.replies).append(row)
        self._answered = {self._key(row): row for row in self.replies}
        self._by_prompt = {(row["sha"], row["seed"], row["think"]): row for row in self.replies}

    @staticmethod
    def _key(row: dict[str, Any]) -> tuple[Any, ...]:
        return (row["scenario"], row["variant"], row["seed"], row["think"])

    def _write(self, row: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")

    def start(self, header: dict[str, Any]) -> None:
        """Refuses to mix two models, or two sizes of context window, in one file."""
        for earlier in self.headers:
            changed = [name for name in ("model", "n_ctx") if earlier.get(name) != header.get(name)]
            if changed:
                raise ValueError(f"{self.path.name} was started with another {' and '.join(changed)}")
        self.headers.append(header)
        self._write(header)

    def answered(self, row: dict[str, Any]) -> bool:
        earlier = self._answered.get(self._key(row))
        if earlier is not None and earlier["sha"] != row["sha"]:
            raise ValueError(f"the prompt of {self._key(row)} changed since {self.path.name} was started: use a new file")
        return earlier is not None

    def same_prompt(self, row: dict[str, Any]) -> dict[str, Any] | None:
        return self._by_prompt.get((row["sha"], row["seed"], row["think"]))

    def add(self, row: dict[str, Any]) -> None:
        self._write(row)
        self.replies.append(row)
        self._answered[self._key(row)] = row
        self._by_prompt.setdefault((row["sha"], row["seed"], row["think"]), row)


# ---------------------------------------------------------------- the run

_ANSWER_FIELDS = ("raw", "final", "reasoning", "seconds", "finish", "looped", "notices")


def run(
    bench: Bench,
    file: RunFile,
    questions: Iterable[tuple[Scenario, Variant]],
    *,
    seeds: Iterable[int],
    think: bool = False,
    may_go_on: Callable[[], bool] = lambda: True,
    say: Callable[[str], None] = lambda _line: None,
) -> dict[str, int]:
    """Asks what hasn't been asked yet. Scenario by scenario, so that a slow drift touches every variant alike."""
    count = {"asked": 0, "same_prompt": 0, "already_there": 0}
    questions = list(questions)
    for seed in seeds:
        for scenario, variant in questions:
            question = bench.question(scenario, variant)
            row = {"scenario": scenario.id, "variant": variant.name, "seed": seed, "think": think, "sha": question.sha}
            if file.answered(row):
                count["already_there"] += 1
                continue
            twin = file.same_prompt(row)
            if twin is None:
                if not may_go_on():
                    say("stopped: too little free memory")
                    return count
                answer = bench.ask(question, seed=seed, think=think)
                count["asked"] += 1
            else:
                answer = {name: twin[name] for name in _ANSWER_FIELDS}
                count["same_prompt"] += 1
            reply = Reply(answer["raw"], answer["final"], scenario.sources, frame_of(variant))
            risk = question.context.generation_risk
            row.update(
                same_as=twin["variant"] if twin else None,
                dropped=list(question.prompt.dropped),
                **question.app.skills_record(),
                governed=sorted(d.value for d in question.prompt.policy.governed_dimensions),
                prompt_chars=sum(len(m["content"]) for m in question.prompt.messages),
                max_tokens=question.parameters["max_tokens"],
                risk=risk.risk_tier,
                **answer,
                measures=asdict(measure(reply.final)),
                checks=run_checks(checks_for(scenario.checks, harmony=bench.harmony), reply),
            )
            file.add(row)
            failed = [name for name, verdict in row["checks"].items() if verdict is False]
            say(f"{scenario.id} {variant.name} seed {seed}: {row['measures']['words']} words, {answer['seconds']} s" + (f" (as {twin['variant']})" if twin else "") + (f", fails {', '.join(failed)}" if failed else ""))
    return count


# ---------------------------------------------------------------- the model


def free_memory() -> int:
    import psutil

    return int(psutil.virtual_memory().available)


@contextmanager
def loaded_engine(path: Path, *, n_ctx: int, gpu_layers: int, threads: int, spare_bytes: int) -> Iterator[tuple[Any, dict[str, Any]]]:
    """The app's engine with one model, and what was loaded. Stops when the machine or the load isn't as asked."""
    from core.native_context_cap import cap_native_load_n_ctx

    size = path.stat().st_size
    if free_memory() < size + spare_bytes:
        raise SystemExit(f"{path.name} needs {(size + spare_bytes) / 2**30:.1f} GiB of free memory, and {free_memory() / 2**30:.1f} are free")
    expected_ctx, _reason = cap_native_load_n_ctx(requested=n_ctx, n_gpu_layers=gpu_layers, model_path=str(path))
    engine = native_engine.NativeLlamaEngine()
    outcome: list[tuple[bool, str]] = []
    engine.load_finished.connect(lambda ok, text: outcome.append((bool(ok), str(text))), Qt.ConnectionType.DirectConnection)
    engine.start()
    try:
        started = time.monotonic()
        engine.load_model(str(path), gpu_layers, n_ctx, threads)
        _wait(lambda: bool(outcome), 900)
        if not outcome or not outcome[0][0]:
            raise SystemExit(f"{path.name} didn't load: {outcome[0][1] if outcome else 'no answer after 15 minutes'}")
        load_seconds = round(time.monotonic() - started, 1)
        info = {
            "model": path.name,
            "n_ctx": engine.loaded_n_ctx(),
            "gpu_layers": engine._n_gpu_layers,
            "load_seconds": load_seconds,
            "layout": engine.get_model_reasoning_telemetry().get("prompt_layout"),
        }
        if info["n_ctx"] != expected_ctx or info["gpu_layers"] != gpu_layers:
            raise SystemExit(f"the load fell back: asked for {gpu_layers} layers and {expected_ctx} tokens, got {info['gpu_layers']} and {info['n_ctx']}")
        if engine._gpu_offload_inactive_reason:  # the engine still reports the layers it was asked for
            raise SystemExit(f"the model runs on the CPU ({engine._gpu_offload_inactive_reason}); --gpu-layers 0 if that is wanted")
        yield engine, info
    finally:
        engine.stop_engine()


def _wait(done: Callable[[], bool], seconds: float) -> None:
    end = time.monotonic() + seconds
    while not done() and time.monotonic() < end:
        time.sleep(0.2)
