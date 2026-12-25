"""
Runs the evaluation of user instructions (docs/user_instructions_plan.md §7.3).

From the repo root, with a home folder of its own:
  HOME=<scratch> HF_HUB_OFFLINE=1 python -m tools.eval_instructions --model <file.gguf> --out <scratch>/run.jsonl
  ... --stub system_ok --out <scratch>/stub.jsonl     # no model: counts the prompts, and tries the whole path
  ... --stub system_ok --check-fidelity               # compares every plain question with the app's own turn

Answers go to --out, outside the repo. The same command goes on with a run that was stopped. Nothing is downloaded,
and every connection to another machine is refused.
"""
from __future__ import annotations

import argparse
import os
import socket
import sys
from datetime import datetime
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]


def _account_home() -> Path | None:
    """The home folder of the account, whatever ``HOME`` says. None on Windows, where Qube's data isn't found by ``HOME``."""
    try:
        import pwd
    except ImportError:
        return None
    return Path(pwd.getpwuid(os.getuid()).pw_dir)


def refuse_the_real_home() -> None:
    """The app keeps chats and settings under the home folder; a run has to leave them alone."""
    real = _account_home()
    if real is None:
        raise SystemExit("this runs on Linux and macOS only: elsewhere it can't tell your own Qube data from a scratch folder")
    if real.resolve() == Path.home().resolve():
        raise SystemExit("set HOME to a scratch folder first: this would use your own Qube data")


def refuse_the_network() -> None:
    real_connect = socket.socket.connect

    def connect(self: socket.socket, address: object) -> None:
        if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "::1", "localhost"):
            raise OSError("the evaluation works offline")
        return real_connect(self, address)

    socket.socket.connect = connect  # type: ignore[method-assign]


def output_path(text: str) -> Path:
    path = Path(text).resolve()
    if path.is_relative_to(_REPO):
        raise SystemExit("--out has to be outside the repo: answers are not committed")
    if not path.parent.is_dir():
        raise SystemExit(f"there is no folder {path.parent}")
    return path


def _arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m tools.eval_instructions", description="Measure how well a model follows the user's instructions.")
    engine = parser.add_mutually_exclusive_group(required=True)
    engine.add_argument("--model", type=Path, help="a GGUF file")
    engine.add_argument("--stub", choices=("system_ok", "short_system", "flatten_user", "harmony"), help="no model: every answer is the same sentence")
    parser.add_argument("--out", help="the run file (.jsonl), outside the repo")
    parser.add_argument("--check-fidelity", action="store_true", help="compare the requests with the app's own turns, and ask nothing")
    parser.add_argument("--groups", default="adherence,hard,message,skill", help="adherence, hard, length, message, skill (default: all but length)")
    parser.add_argument("--batches", default="first", help="first, second, sources, more_sources, opposite, expand: the questions of U7, those of U8a, two sets of profiles that ask for sources, messages that contradict the profile, follow-ups that ask for more detail, and skills asked for with @ (default: first)")
    parser.add_argument("--scenarios", default="", help="only these ids, from any batch")
    parser.add_argument("--variants", default="", help="only these, also drops=length+format (default: all that apply)")
    parser.add_argument("--requested", choices=("", "a", "b", "a_firm", "b_firm", "b_message", "lengths", "facts"), default="", help="the batch skills: the requested approach block at the end of the system message (a) or before the question (b), in place of where the app puts them; _firm is its second wording, b_message the third (U18b); lengths: the app's prompt and long skills of 1,000 to 4,000 characters (U18c); facts: its control, with lines that only state facts")
    parser.add_argument("--seeds", default="1")
    parser.add_argument("--think", action="store_true", help="Think on, for the scenarios of the Think sample, or for those named by --scenarios")
    parser.add_argument("--n-ctx", type=int, default=8192)
    parser.add_argument("--gpu-layers", type=int, default=99, help="99 is every layer, 0 is the CPU")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--spare-gib", type=float, default=2.0, help="memory to leave free next to the model")
    args = parser.parse_args(argv)
    if not args.check_fidelity and not args.out:
        parser.error("--out is needed")
    return args


def _names(text: str) -> list[str]:
    return [name.strip() for name in text.split(",") if name.strip()]


def main(argv: list[str] | None = None) -> int:
    args = _arguments(argv)
    refuse_the_real_home()
    refuse_the_network()
    out = output_path(args.out) if args.out else None

    # Only now: these read settings from the home folder as they are imported.
    from PyQt6.QtCore import QCoreApplication

    from core.database import DatabaseManager
    from rag.embedder import EmbeddingModel
    from rag.store import DocumentStore
    from tools.eval_instructions import runner
    from tools.eval_instructions.scenarios import load_scenarios
    from tools.eval_instructions.variants import variant_named, variants_for

    _app = QCoreApplication.instance() or QCoreApplication(sys.argv[:1])
    scenarios = [s for s in load_scenarios() if s.group in _names(args.groups)]
    if args.scenarios:
        scenarios = [s for s in scenarios if s.id in _names(args.scenarios)]
    else:
        scenarios = [s for s in scenarios if s.batch in _names(args.batches)]
    if args.think and not args.scenarios:
        scenarios = [s for s in scenarios if s.think]
    if not scenarios:
        raise SystemExit("no scenario fits")

    def go(engine: object, loaded: dict) -> int:
        embedder = EmbeddingModel()
        bench = runner.Bench(
            engine,
            embedder=embedder,
            store=DocumentStore(expected_vector_dim=embedder.vector_dim),
            db=DatabaseManager(),
            prompt_date=None if args.check_fidelity else runner.PROMPT_DATE,
        )
        if args.check_fidelity:
            found = runner.differences_from_the_app(bench, scenarios)
            for name, parts in found.items():
                if parts:
                    print(f"{name}: differs in {', '.join(parts)}")
            same = sum(not parts for parts in found.values())
            print(f"{same} of {len(found)} plain scenarios send what the app sends")
            return 0 if same == len(found) else 1
        file = runner.RunFile(out)
        file.start({**loaded, "harmony": bench.harmony, "started": datetime.now().isoformat(timespec="seconds"), "threads": args.threads})
        questions = [
            (scenario, variant)
            for scenario in scenarios
            for variant in ([variant_named(n) for n in _names(args.variants)] or variants_for(scenario, harmony=bench.harmony, requested=args.requested))
            # The batch "skills" asks today's prompt by its name, also where it is its base's (U18a).
            if scenario.batch == "skills" or not bench.is_its_base(scenario, variant)
        ]
        if not questions:
            raise SystemExit("nothing to ask: these variants don't change these prompts. They are for models with a system message, and for questions with earlier replies or, block_always, without")
        count = runner.run(
            bench,
            file,
            questions,
            seeds=[int(seed) for seed in _names(args.seeds)],
            think=args.think,
            may_go_on=lambda: runner.free_memory() > 2**30,
            say=lambda line: print(line, flush=True),
        )
        print(f"asked {count['asked']}, same prompt as another variant {count['same_prompt']}, already there {count['already_there']}")
        return 0

    if args.stub:
        return go(runner.StubEngine(args.stub), {"model": f"stub-{args.stub}", "n_ctx": None})
    with runner.loaded_engine(
        args.model, n_ctx=args.n_ctx, gpu_layers=args.gpu_layers, threads=args.threads, spare_bytes=int(args.spare_gib * 2**30)
    ) as (engine, loaded):
        print(f"loaded {loaded}", flush=True)
        return go(engine, loaded)


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)  # llama.cpp and Qt don't always survive a normal exit
