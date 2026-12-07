"""
Title barrage: offline regression run for sidecar chat titling.

Runs the production titling path (``run_title_generation`` with the profile and
context mode from app settings, on the active cognition model) over a synthetic
case file and, optionally, over the user's own chats read from the local DB at
run time. Every run records the raw model output next to the final title, and
checks both, so a failure can be traced to the model or to post-processing.

Usage (from repo root):
  python -m tools.title_barrage                       # synthetic cases only
  python -m tools.title_barrage --real-db ~/.qube/qube_data.db
  python -m tools.title_barrage --render OUT/synthetic_results.json --grades OUT/synthetic_grades.json
      (re-scores stored outputs with the current checks and re-renders; no model)
  python -m tools.title_barrage --cases eval/fixtures/title_barrage/holdout.json
      (held-out cases: tune a prompt on cases.json, then confirm the chosen change
      here once; do not edit holdout.json to fit results)

Privacy: real chats are read from the DB into memory and written only to the
output directory, which must be outside this repository (the repo is public).
The default output directory is ~/.qube/eval/title_barrage/<timestamp>/.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import sqlite3
import statistics
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CASES = REPO_ROOT / "eval" / "fixtures" / "title_barrage" / "cases.json"
DEFAULT_OUT_BASE = Path.home() / ".qube" / "eval" / "title_barrage"
NATIVE_MODEL_ERROR_RE = re.compile(r"(?i)native model not loaded")
MAX_WORDS = 6

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# --------------------------------------------------------------------------- #
#  Cases                                                                      #
# --------------------------------------------------------------------------- #


def load_synthetic_cases(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = []
    for case in data["cases"]:
        cases.append(
            {
                "id": case["id"],
                "category": case["category"],
                "user_prompt": case["user_prompt"],
                "assistant_reply": case.get("assistant_reply", ""),
                "must_include": case.get("must_include", []),
                "must_not": case.get("must_not", []),
                "should_skip": bool(case.get("should_skip", False)),
                "ideal": case.get("ideal", []),
            }
        )
    return cases


def load_real_cases(db_path: Path) -> list[dict[str, Any]]:
    """First user message and the first reply after it, per session (read-only)."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        sessions = con.execute(
            "SELECT id, title FROM sessions ORDER BY created_at, rowid"
        ).fetchall()
        cases = []
        for index, (session_id, stored_title) in enumerate(sessions, start=1):
            rows = con.execute(
                "SELECT role, content FROM messages WHERE session_id = ? ORDER BY rowid",
                (session_id,),
            ).fetchall()
            user = next((c for r, c in rows if r == "user"), None)
            if user is None:
                continue
            after_user = rows[[r for r, _ in rows].index("user") + 1 :]
            reply = next((c for r, c in after_user if r == "assistant"), "") or ""
            is_error = bool(NATIVE_MODEL_ERROR_RE.search(reply))
            from core.session_titling import is_titleable_reply
            cases.append(
                {
                    "id": f"real_{index:02d}",
                    "category": "real_chat",
                    "session_id": session_id,
                    "stored_title": stored_title or "",
                    "user_prompt": user or "",
                    "assistant_reply": reply,
                    "no_saved_reply": not reply.strip(),
                    "must_include": [],
                    "must_not": [],
                    # Production leaves the title alone for now (error or no saved reply).
                    "should_skip": not is_titleable_reply(reply),
                    "ideal": [],
                }
            )
        return cases
    finally:
        con.close()


# --------------------------------------------------------------------------- #
#  Checks                                                                     #
# --------------------------------------------------------------------------- #

_TOKEN_RE = re.compile(r"[A-Za-z0-9][\w+#]*(?:\.[\w+#]+)*")
_POSSESSIVE_RE = re.compile(r"\b(\w+)['’]s\b")
# A title ending on one of these (or starting on one in lower case) is a cut-off fragment.
_DANGLING_WORDS = frozenset(
    {"a", "an", "the", "of", "for", "to", "and", "or", "with", "in", "on", "by", "is", "are", "use"}
)


def _alt_matches(alt: str, title: str) -> bool:
    pattern = r"(?<![0-9A-Za-z])" + re.escape(alt)
    if len(alt) <= 2 or (alt.isupper() and len(alt) <= 4):
        pattern += r"s?(?![0-9A-Za-z])"  # PDF matches PDFs, not PDFium
    return re.search(pattern, title, re.IGNORECASE) is not None


def _special_case_tokens(*texts: str) -> set[str]:
    """Acronyms and mixed-case names (CORS, iPhone, macOS, RabbitMQ) in the sources."""
    tokens: set[str] = set()
    for text in texts:
        for tok in _TOKEN_RE.findall(text or ""):
            uppers = sum(1 for c in tok if c.isupper())
            if uppers >= 2 or (not tok[0].isupper() and uppers >= 1):
                tokens.add(tok)
    return tokens


def _casing_errors(title: str, sources: tuple[str, ...]) -> list[str]:
    errors = []
    special = _special_case_tokens(*sources)
    for tok in sorted(special):
        for m in re.finditer(r"(?<![\w])" + re.escape(tok) + r"(?![\w])", title, re.IGNORECASE):
            if m.group(0) not in special:
                errors.append(f"{m.group(0)}≠{tok}")
    return sorted(set(errors))


def _apostrophe_errors(title: str, sources: tuple[str, ...]) -> list[str]:
    errors = []
    for text in sources:
        for word in _POSSESSIVE_RE.findall(text or ""):
            if re.search(rf"\b{re.escape(word)}s\b", title, re.IGNORECASE) and not re.search(
                rf"\b{re.escape(word)}['’]s\b", title, re.IGNORECASE
            ):
                errors.append(f"{word}s")
    return sorted(set(errors))


def model_title_line(cleaned_output: str) -> str:
    """The model's answer as a title, with cosmetic cleanup (post-processing's job)."""
    for line in (cleaned_output or "").splitlines():
        line = line.strip().lstrip("#*-• ").strip().strip("*`\"'“”‘’").strip()
        line = re.sub(r"^(?:title|topic)\s*:\s*", "", line, flags=re.IGNORECASE)
        line = line.rstrip(".,;:!?").strip()
        if line:
            return line
    return ""


def check_title(
    title: str,
    case: dict[str, Any],
    *,
    raw: str = "",
    cosmetic: bool,
) -> list[str]:
    """Names of the checks the title fails (empty list = pass).

    Casing is checked against the user message, the reply the sidecar sees and
    the model's own output; apostrophes only against the message and the model
    output (a reply's "engineer's" must not forbid a title's "Engineers").
    """
    prompt = case.get("user_prompt", "")
    reply = (case.get("assistant_reply") or "")[:600]
    if case.get("should_skip"):
        return [] if not title else ["should_skip"]
    if not title:
        return ["empty"]
    failed = []
    words = title.split()
    if len(words) > MAX_WORDS:
        failed.append("too_long")
    for group in case.get("must_include") or []:
        if not any(_alt_matches(alt, title) for alt in group):
            failed.append("missing_key_term")
            break
    for pattern in case.get("must_not") or []:
        if re.search(pattern, title):
            failed.append("forbidden_pattern")
            break
    if words and (words[-1].lower() in _DANGLING_WORDS or words[0] in _DANGLING_WORDS):
        failed.append("fragment")
    if _casing_errors(title, (prompt, reply, raw)):
        failed.append("casing")
    if _apostrophe_errors(title, (prompt, raw)):
        failed.append("apostrophe")
    if cosmetic:
        if re.search(r"[.,;:!?]$|^[#*\"'“‘]|[\"”’]$|\*\*|`|<\s*/?\s*think", title):
            failed.append("formatting")
    return failed


def attribute_layer(case: dict[str, Any], final_failed: list[str], model_failed: list[str]) -> str:
    if case.get("should_skip"):
        return "ok" if not final_failed else "trigger"
    if not final_failed:
        return "ok" if not model_failed else "post_processing_rescued"
    return "post_processing_broke" if not model_failed else "both_failed"


def trigger_allows(case: dict[str, Any]) -> bool:
    """The app's titling trigger for a new chat whose saved history is this exchange."""
    from core.session_titling import title_request_for_session

    history = [{"role": "user", "content": case["user_prompt"]}]
    if case.get("assistant_reply"):
        history.append({"role": "assistant", "content": case["assistant_reply"]})
    return title_request_for_session(history, "New Conversation") is not None


_TRIGGER_SKIPPED = {"path": "trigger_skipped"}


def rescore(data: dict[str, Any]) -> dict[str, Any]:
    """Re-run the checks on stored outputs (after a checker change; no model needed)."""
    from core.session_titling import is_titleable_reply

    for res in data["results"]:
        case = res["case"]
        if case.get("category") == "real_chat":
            case["should_skip"] = not is_titleable_reply(case.get("assistant_reply"))
        for run in res["runs"]:
            run["final_failed"] = check_title(
                run["final_title"], case, raw=run["raw_model_output"], cosmetic=True
            )
            run["model_failed"] = check_title(run["model_title_line"], case, cosmetic=False)
            run["layer"] = attribute_layer(case, run["final_failed"], run["model_failed"])
    return data


# --------------------------------------------------------------------------- #
#  Generation                                                                 #
# --------------------------------------------------------------------------- #


def _git_revision() -> str:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
        ).stdout.strip()
        return f"{sha}{' (+uncommitted changes)' if dirty else ''}"
    except OSError:
        return "unknown"


def load_production_model(model_override: str = ""):
    from llama_cpp import Llama

    from core.auxiliary_cognition import cognition_n_ctx_for_path, resolve_active_cognition_path
    from core.cognition_prompt_adapter import resolve_cognition_chat_format
    from core.cpu_threads import sidecar_llama_threads

    path = os.path.abspath(os.path.expanduser(model_override or resolve_active_cognition_path()))
    if not os.path.isfile(path):
        raise SystemExit(f"Sidecar model not found: {path}")
    n_threads, n_threads_batch = sidecar_llama_threads()
    model = Llama(
        model_path=path,
        n_gpu_layers=0,
        n_ctx=cognition_n_ctx_for_path(path),
        n_threads=n_threads,
        n_threads_batch=n_threads_batch,
        verbose=False,
    )
    info = {
        "model_path": path,
        "model_name": os.path.basename(path),
        "chat_format": resolve_cognition_chat_format(path),
        "threads": f"{n_threads}/{n_threads_batch}",
    }
    return model, info


def run_suite(
    model: Any,
    info: dict[str, Any],
    cases: list[dict[str, Any]],
    *,
    profile_id: str,
    context_mode: str,
    runs: int,
) -> dict[str, Any]:
    from core.title_generation_experiment import run_title_generation
    from core.title_inference_profiles import get_title_profile

    profile = get_title_profile(profile_id)
    results = []
    for n, case in enumerate(cases, start=1):
        case_runs = []
        for _ in range(runs):
            if not trigger_allows(case):
                case_runs.append(
                    {
                        "raw_model_output": "",
                        "model_title_line": "",
                        "final_title": "",
                        "selection": dict(_TRIGGER_SKIPPED),
                        "candidates": [],
                        "inference_ms": 0.0,
                        "finish_reason": "",
                        "completion_tokens": 0,
                        "generation_error": "",
                        "final_failed": check_title("", case, cosmetic=True),
                        "model_failed": [],
                        "layer": attribute_layer(case, check_title("", case, cosmetic=True), []),
                    }
                )
                continue
            run = run_title_generation(
                model,
                profile=profile,
                user_prompt=case["user_prompt"],
                assistant_reply=case["assistant_reply"],
                context_mode=context_mode,
                model_path=info["model_path"],
                chat_format=info["chat_format"],
                evaluation_mode=True,
            )
            model_line = model_title_line(run.cleaned_model_output)
            final_failed = check_title(run.final_title, case, raw=run.raw_model_output, cosmetic=True)
            model_failed = check_title(model_line, case, cosmetic=False)
            case_runs.append(
                {
                    "raw_model_output": run.raw_model_output,
                    "model_title_line": model_line,
                    "final_title": run.final_title,
                    "selection": run.selection,
                    "candidates": run.candidates,
                    "inference_ms": round(run.inference_ms, 1),
                    "finish_reason": run.finish_reason,
                    "completion_tokens": run.completion_tokens,
                    "generation_error": run.generation_error,
                    "final_failed": final_failed,
                    "model_failed": model_failed,
                    "layer": attribute_layer(case, final_failed, model_failed),
                }
            )
        results.append({"case": case, "runs": case_runs})
        last = case_runs[-1]
        print(
            f"[{n:>3}/{len(cases)}] {case['id']:<22} final={last['final_title']!r:<40} "
            f"model={last['model_title_line'][:40]!r:<42} {','.join(last['final_failed']) or 'ok'}",
            flush=True,
        )
    return {
        "meta": {
            **info,
            "profile": profile.profile_id,
            "profile_label": profile.label,
            "context_mode": context_mode,
            "runs_per_case": runs,
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "git_revision": _git_revision(),
        },
        "results": results,
    }


# --------------------------------------------------------------------------- #
#  Report                                                                     #
# --------------------------------------------------------------------------- #

_LAYER_LABELS = {
    "post_processing_broke": "model title passed, post-processing broke it",
    "both_failed": "model title failed, post-processing did not fix it",
    "post_processing_rescued": "model title failed, post-processing fixed it",
    "trigger": "should not have been titled (trigger)",
}


def _cell(text: str, limit: int = 60) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    return text.replace("|", "\\|")


def _distinct(values: list[str]) -> str:
    counts = Counter(values)
    parts = []
    for value, count in counts.most_common():
        shown = f"`{_cell(value, 48)}`" if value else "*(none)*"
        parts.append(shown + (f" ×{count}" if len(counts) > 1 else ""))
    return "<br>".join(parts)


def render_report(data: dict[str, Any], title: str, grades: dict[str, Any] | None = None) -> str:
    meta, results = data["meta"], data["results"]
    grades = grades or {}
    all_runs = [r for res in results for r in res["runs"]]
    n_cases = len(results)
    case_pass = [res for res in results if all(not r["final_failed"] for r in res["runs"])]
    runs_pass = [r for r in all_runs if not r["final_failed"]]
    check_counts = Counter(c for r in all_runs for c in r["final_failed"])
    layer_counts = Counter(r["layer"] for r in all_runs)
    path_counts = Counter((r["selection"] or {}).get("path") or "(none)" for r in all_runs)
    latencies = sorted(
        r["inference_ms"] for r in all_runs if (r["selection"] or {}).get("path") != "trigger_skipped"
    )
    unstable = [res for res in results if len({r["final_title"] for r in res["runs"]}) > 1]
    is_real = any(res["case"].get("category") == "real_chat" for res in results)

    lines = [
        f"# {title}",
        "",
        f"- Model: `{meta['model_name']}` · profile {meta['profile']} ({meta['profile_label']}) · "
        f"context `{meta['context_mode']}` · {meta['runs_per_case']} run(s) per case · threads {meta['threads']}",
        f"- Generated {meta['generated_at']} on git `{meta['git_revision']}`",
        "",
        "## Summary",
        "",
        f"- **Cases passing every automatic check on every run: {len(case_pass)} / {n_cases} "
        f"({100 * len(case_pass) / max(n_cases, 1):.0f}%)**",
        f"- Runs passing: {len(runs_pass)} / {len(all_runs)}",
        f"- Cases whose title changed between runs: {len(unstable)}",
        f"- Generation time: median {statistics.median(latencies):.0f} ms, "
        f"p95 {latencies[max(0, math.ceil(0.95 * len(latencies)) - 1)]:.0f} ms" if latencies else "- No runs",
        "",
        "Failed checks (runs): "
        + (", ".join(f"{k} {v}" for k, v in check_counts.most_common()) or "none"),
        "",
        "Where failures came from (runs):",
        "",
    ]
    for key, label in _LAYER_LABELS.items():
        lines.append(f"- {label}: {layer_counts.get(key, 0)}")
    lines += [
        "",
        "How the final title was chosen (runs): "
        + ", ".join(f"{k} {v}" for k, v in path_counts.most_common()),
        "",
    ]
    if grades:
        grade_counts = Counter(g.get("grade", "") for g in grades.values())
        lines += [
            "Manual review (cases): "
            + ", ".join(f"{k} {grade_counts.get(k, 0)}" for k in ("good", "ok", "bad")),
            "",
        ]

    if not is_real:
        lines += ["## By category", "", "| Category | Cases | Pass | Bad (review) |", "|---|---|---|---|"]
        by_cat: dict[str, list[dict[str, Any]]] = {}
        for res in results:
            by_cat.setdefault(res["case"]["category"], []).append(res)
        for cat, group in by_cat.items():
            passed = sum(1 for res in group if all(not r["final_failed"] for r in res["runs"]))
            bad = sum(1 for res in group if grades.get(res["case"]["id"], {}).get("grade") == "bad")
            lines.append(f"| {cat} | {len(group)} | {passed} | {bad if grades else '–'} |")
        lines.append("")

    lines += ["## Cases", ""]
    header = "| Case | First message | "
    header += "Stored title | " if is_real else ""
    header += "Final title | Model said | Chosen by | Failed checks | Layer | Review |"
    lines += [header, "|" + "---|" * (header.count("|") - 1)]
    for res in results:
        case, runs = res["case"], res["runs"]
        failed = sorted({c for r in runs for c in r["final_failed"]})
        layers = Counter(r["layer"] for r in runs if r["layer"] != "ok")
        grade = grades.get(case["id"], {})
        review = f"**{grade.get('grade', '')}** {_cell(grade.get('note', ''), 90)}" if grade else ""
        row = f"| {case['id']} | {_cell(case['user_prompt'], 50)} | "
        if is_real:
            row += f"`{_cell(case.get('stored_title', ''), 40)}` | "
        row += (
            f"{_distinct([r['final_title'] for r in runs])} | "
            f"{_distinct([r['model_title_line'] for r in runs])} | "
            f"{', '.join(sorted({(r['selection'] or {}).get('path') or '–' for r in runs}))} | "
            f"{', '.join(failed) or '–'} | "
            f"{', '.join(k for k in layers) or '–'} | {review} |"
        )
        lines.append(row)
    lines.append("")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
#  CLI                                                                        #
# --------------------------------------------------------------------------- #


def _inside_repo(path: Path) -> bool:
    try:
        path.resolve().relative_to(REPO_ROOT)
        return True
    except ValueError:
        return False


def _write_suite(out_dir: Path, name: str, data: dict[str, Any], title: str) -> None:
    (out_dir / f"{name}_results.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    grades_path = out_dir / f"{name}_grades.json"
    grades = json.loads(grades_path.read_text(encoding="utf-8")) if grades_path.is_file() else None
    (out_dir / f"{name}_report.md").write_text(render_report(data, title, grades), encoding="utf-8")


def replay(data: dict[str, Any]) -> dict[str, Any]:
    """Re-run the current post-processing on stored raw model outputs (no model)."""
    import copy

    from core.sidecar_prompts import instrument_title_parse

    new = copy.deepcopy(data)
    new["meta"]["replayed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    new["meta"]["replayed_on_git"] = _git_revision()
    new["meta"]["git_revision"] = f"{data['meta']['git_revision']} → replayed on {new['meta']['replayed_on_git']}"
    for res in new["results"]:
        case = res["case"]
        allowed = trigger_allows(case)
        for run in res["runs"]:
            if not allowed:
                run["final_title"] = ""
                run["selection"] = dict(_TRIGGER_SKIPPED)
                run["candidates"] = []
                continue
            parsed = instrument_title_parse(
                run["raw_model_output"],
                user_prompt=case["user_prompt"],
                assistant_reply=case["assistant_reply"],
            )
            run["final_title"] = parsed.final_title
            run["selection"] = parsed.selection
            run["candidates"] = parsed.candidates
    return rescore(new)


def _titles(res: dict[str, Any]) -> list[str]:
    return sorted(r["final_title"] for r in res["runs"])


def carry_grades(old: dict[str, Any], new: dict[str, Any], grades: dict[str, Any]) -> dict[str, Any]:
    """Keep a manual grade only where the case's final titles are unchanged."""
    old_titles = {res["case"]["id"]: _titles(res) for res in old["results"]}
    return {
        res["case"]["id"]: grades[res["case"]["id"]]
        for res in new["results"]
        if res["case"]["id"] in grades and old_titles.get(res["case"]["id"]) == _titles(res)
    }


def render_changes(old: dict[str, Any], new: dict[str, Any], grades: dict[str, Any]) -> str:
    old_by_id = {res["case"]["id"]: res for res in old["results"]}
    lines = [
        "# Replay: cases whose final title changed",
        "",
        "| Case | Before | After | Before checks | After checks | Before grade |",
        "|---|---|---|---|---|---|",
    ]
    for res in new["results"]:
        cid = res["case"]["id"]
        before = old_by_id[cid]
        if _titles(before) == _titles(res):
            continue
        b_failed = ", ".join(sorted({c for r in before["runs"] for c in r["final_failed"]})) or "–"
        a_failed = ", ".join(sorted({c for r in res["runs"] for c in r["final_failed"]})) or "–"
        lines.append(
            f"| {cid} | {_distinct([r['final_title'] for r in before['runs']])} | "
            f"{_distinct([r['final_title'] for r in res['runs']])} | {b_failed} | {a_failed} | "
            f"{grades.get(cid, {}).get('grade', '')} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", default=str(DEFAULT_CASES), help="synthetic case file")
    parser.add_argument("--real-db", default="", help="also run the user's own chats from this DB")
    parser.add_argument("--out", default="", help="output directory (default ~/.qube/eval/title_barrage/<ts>)")
    parser.add_argument("--runs", type=int, default=3, help="runs per case (sampling is not greedy)")
    parser.add_argument("--model", default="", help="override the active sidecar model path")
    parser.add_argument("--profile", default="", help="override the titling profile (default: app setting)")
    parser.add_argument("--context", default="", help="override the context mode (default: app setting)")
    parser.add_argument("--only", default="", help="comma-separated case ids")
    parser.add_argument("--render", default="", help="re-render a *_results.json without running the model")
    parser.add_argument("--grades", default="", help="manual grades JSON for --render / --replay")
    parser.add_argument(
        "--replay",
        default="",
        help="re-run current post-processing on a *_results.json's stored model outputs into --out (no model)",
    )
    args = parser.parse_args(argv)

    if args.replay:
        source = Path(args.replay).expanduser()
        name = source.name.replace("_results.json", "")
        if not args.out:
            raise SystemExit("--replay needs --out")
        out_dir = Path(args.out).expanduser()
        if name == "real" and _inside_repo(out_dir):
            raise SystemExit(f"Refusing to write real chats inside the repository ({out_dir}).")
        out_dir.mkdir(parents=True, exist_ok=True)
        logging.disable(logging.CRITICAL)
        old = json.loads(source.read_text(encoding="utf-8"))
        new = replay(old)
        grades = json.loads(Path(args.grades).expanduser().read_text(encoding="utf-8")) if args.grades else {}
        (out_dir / f"{name}_grades_carried.json").write_text(
            json.dumps(carry_grades(old, new, grades), ensure_ascii=False, indent=1), encoding="utf-8"
        )
        (out_dir / f"{name}_changes.md").write_text(render_changes(old, new, grades), encoding="utf-8")
        title = "Title barrage: your chats (private)" if name == "real" else "Title barrage: synthetic cases"
        (out_dir / f"{name}_results.json").write_text(
            json.dumps(new, ensure_ascii=False, indent=1), encoding="utf-8"
        )
        (out_dir / f"{name}_report.md").write_text(
            render_report(new, f"{title} (replay)", carry_grades(old, new, grades)), encoding="utf-8"
        )
        if name == "real":
            (out_dir / "PRIVATE.txt").write_text(
                "real_* files contain the owner's own chats. Keep them out of the repository and off the internet.\n",
                encoding="utf-8",
            )
        return 0

    if args.render:
        results_path = Path(args.render).expanduser()
        data = rescore(json.loads(results_path.read_text(encoding="utf-8")))
        results_path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        grades = json.loads(Path(args.grades).expanduser().read_text(encoding="utf-8")) if args.grades else None
        is_real = results_path.name.startswith("real_")
        title = "Title barrage: your chats (private)" if is_real else "Title barrage: synthetic cases"
        results_path.with_name(results_path.name.replace("_results.json", "_report.md")).write_text(
            render_report(data, title, grades), encoding="utf-8"
        )
        return 0

    out_dir = Path(args.out).expanduser() if args.out else DEFAULT_OUT_BASE / time.strftime("%Y%m%d-%H%M%S")
    if args.real_db and _inside_repo(out_dir):
        raise SystemExit(
            f"Refusing to write real chats inside the repository ({out_dir}); choose an --out outside {REPO_ROOT}."
        )
    out_dir.mkdir(parents=True, exist_ok=True)

    os.environ["QUBE_TITLE_EXPERIMENT_LOG"] = "0"  # never append to the app's own title log
    logging.disable(logging.CRITICAL)

    from core.app_settings import get_sidecar_title_context_mode, get_sidecar_title_inference_profile

    profile_id = args.profile or get_sidecar_title_inference_profile()
    context_mode = args.context or get_sidecar_title_context_mode()
    only = {s.strip() for s in args.only.split(",") if s.strip()}

    suites: list[tuple[str, str, list[dict[str, Any]]]] = []
    synthetic = load_synthetic_cases(Path(args.cases))
    suites.append(("synthetic", "Title barrage: synthetic cases", synthetic))
    if args.real_db:
        real = load_real_cases(Path(args.real_db).expanduser())
        suites.append(("real", "Title barrage: your chats (private)", real))
    if only:
        suites = [(n, t, [c for c in cs if c["id"] in only]) for n, t, cs in suites]

    model, info = load_production_model(args.model)
    print(f"Model {info['model_name']} · profile {profile_id} · context {context_mode} · out {out_dir}", flush=True)
    for name, title, cases in suites:
        if not cases:
            continue
        data = run_suite(model, info, cases, profile_id=profile_id, context_mode=context_mode, runs=args.runs)
        _write_suite(out_dir, name, data, title)
    if args.real_db:
        (out_dir / "PRIVATE.txt").write_text(
            "real_* files contain the owner's own chats. Keep them out of the repository and off the internet.\n",
            encoding="utf-8",
        )
    print(f"Done: {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
