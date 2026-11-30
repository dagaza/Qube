#!/usr/bin/env python3
"""Record cross-encoder scores for the library and memory corpus (plan S34).

Scores every candidate of every run of the committed captures (the pool the
S34 shadow pass sees: every vector and FTS row, before the floors) with the
S3 cross-encoder, once per (question, passage), and writes the scores for
``tools/evaluate_library_memory.py --rerank-scores`` and for offline replays.

Run it under a scratch HOME with the reranker copied in (plan §7):

  HOME=<scratch> HF_HUB_OFFLINE=1 .venv/bin/python tools/capture_library_memory_rerank.py

``--model multilingual`` (plan S39) records the multilingual model's own
scores (before the map onto MiniLM-L-6's scale) for the questions it takes;
the others are recorded as skipped. The default records MiniLM-L-6 as
production runs before the multilingual model is downloaded (D88).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

MODES = ("balanced", "fast", "power")
SKIP_ENGLISH_MODEL = "english_model"


def main(argv: list[str] | None = None) -> int:
    from core.knowledge import library_memory_eval as lme
    from core.knowledge.ranking import rerank

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", default=str(lme.DEFAULT_CORPUS))
    parser.add_argument("--captures-dir", default=str(_ROOT / "eval" / "fixtures" / "library_memory"))
    parser.add_argument("--out", default=str(lme.DEFAULT_RERANK_SCORES))
    parser.add_argument(
        "--record-skipped",
        action="store_true",
        help=(
            "record the questions the reranker declines (non-English, no retrieval content) "
            "with their reason instead of refusing them (S37's multilingual corpus)"
        ),
    )
    parser.add_argument(
        "--model",
        choices=(rerank.MODEL_ENGLISH, rerank.MODEL_MULTILINGUAL),
        default=rerank.MODEL_ENGLISH,
        help="which cross-encoder to record (S39); multilingual implies --record-skipped",
    )
    args = parser.parse_args(argv)

    reason = rerank.unavailable_reason()
    if args.model == rerank.MODEL_MULTILINGUAL:
        reason = rerank.multilingual_unavailable_reason()
    if reason is not None:
        print(f"reranker unavailable: {reason}", file=sys.stderr)
        return 2
    corpus = lme.load_corpus(args.corpus)
    captures = [lme.load_json(Path(args.captures_dir) / f"captured_{m}.json") for m in MODES]

    if args.model == rerank.MODEL_MULTILINGUAL:

        def score(question: str, passages: list[str]):
            result = rerank.rerank_texts(question, passages)
            if result is None or result.model != rerank.MODEL_MULTILINGUAL:
                return None
            return result.raw_scores

        def skip(question: str) -> str | None:
            if rerank.scoring_model(question) == rerank.MODEL_MULTILINGUAL:
                return None
            return rerank.unavailable_reason(question) or SKIP_ENGLISH_MODEL

        recorded = lme.record_rerank_scores(
            captures,
            corpus,
            score,
            model=rerank.MULTILINGUAL_RERANKER_MODEL_ID,
            text_chars=rerank.DEFAULT_TEXT_CHARS,
            corpus_path=args.corpus,
            skip=skip,
        )
        from core.bootstrap_search_download import multilingual_reranker_onnx_file

        recorded["max_tokens"] = rerank.MULTILINGUAL_MAX_TOKENS
        recorded["onnx_file"] = multilingual_reranker_onnx_file()
    else:

        def score(question: str, passages: list[str]):
            result = rerank.rerank_texts(question, passages)
            return None if result is None else result.scores

        with rerank.english_only():
            recorded = lme.record_rerank_scores(
                captures,
                corpus,
                score,
                model=rerank.RERANKER_MODEL_ID,
                text_chars=rerank.DEFAULT_TEXT_CHARS,
                corpus_path=args.corpus,
                skip=rerank.unavailable_reason if args.record_skipped else None,
            )
    Path(args.out).write_text(json.dumps(recorded, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    pairs = sum(len(v) for v in recorded["scores"].values())
    skipped = f", {len(recorded['skipped'])} questions skipped" if "skipped" in recorded else ""
    print(f"recorded {pairs} scores for {len(recorded['scores'])} questions{skipped} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
