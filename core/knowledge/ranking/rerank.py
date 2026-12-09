"""Cross-encoder relevance reranking for knowledge retrieval (plan S3, S39).

One relevance scale for every retrieval path: ``Xenova/ms-marco-MiniLM-L-6-v2``
(fastembed ``TextCrossEncoder``, ~80 MB, Apache-2.0) scores (question, passage)
pairs. Scores are raw logits: higher = more relevant; on-topic rows typically
land > 0 and off-topic rows well below (§12.1 V1/V2).

Plan S39 (D84–D88) adds a second model for questions in other languages:
``cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`` (int8, Apache-2.0), downloaded on
demand the first time a non-English question reaches a gate (D85). Each pair is
cut at 256 tokens (D87), and its scores are mapped onto MiniLM-L-6's scale per
path (``rerank_calibration``, D86), so every gate keeps its thresholds. Which
model scores a question:

* the extended language check (``needs_multilingual``: today's check plus
  Danish, Norwegian, Swedish and a few German function words) calls it
  English: MiniLM-L-6;
* otherwise the multilingual model when it is on disk;
* otherwise, until it is downloaded, today's behaviour (D88): MiniLM-L-6 when
  today's check (``is_probably_english``) still calls the question English
  (most Danish questions, V109, V113), else the gate is skipped
  (``non_english``) and the legacy ranking applies.

Contract:
  * **Never raises.** Every public entry point returns ``None`` (or a reason)
    when the model is disabled, missing, fails to load, no model covers the
    question's language, or scoring fails. Callers then keep today's scorer.
  * Lazy, thread-safe singletons; ONNX threads capped at ``min(4, physical
    cores)`` so they do not starve llama.cpp.
  * Loads only from Qube's streamed download directories
    (``core.bootstrap_search_download.reranker_dir`` and
    ``multilingual_reranker_dir``) — never a runtime Hub fetch.

Used by the scientific relevance gate (S4, ``pipeline_scientific._rank_candidates_gated``;
thresholds in ``core.knowledge.ranking.sufficiency``), the web gates (S7), the
library and memory gate (S35) and the shadow and grounding passes. Rows are
scored after the legacy pre-order; a cold model loads synchronously (~160 ms
for MiniLM-L-6, ~1 s for the multilingual model on the dev laptop).
"""

from __future__ import annotations

import contextlib
import logging
import re
import threading
import time
import unicodedata
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

# The path names are re-exported: callers pass ``rerank.CALIBRATION_*``.
from core.knowledge.ranking.rerank_calibration import (
    CALIBRATION_LIBRARY,
    CALIBRATION_MEMORY,
    CALIBRATION_SCIENTIFIC,
    CALIBRATION_TRUSTED_FINANCE,
    CALIBRATION_WEB,
    calibrate_multilingual_score,
)

logger = logging.getLogger("Qube.Knowledge.Rerank")

RERANKER_MODEL_ID = "Xenova/ms-marco-MiniLM-L-6-v2"
MULTILINGUAL_RERANKER_MODEL_ID = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
DEFAULT_TEXT_CHARS = 800  # §12.1 V5: r=0.965 vs 1500 chars at half the latency
DEFAULT_MAX_ROWS = 40
# S39 (D87, V130): 800 characters of Chinese reach the 512-token limit and take
# p95 2.5 s for 40 rows; 256 tokens bound every language near 0.8 s and leave
# Latin-script rows (at most ~250 tokens) as they are.
MULTILINGUAL_MAX_TOKENS = 256
_MAX_THREADS = 4
_LOAD_RETRY_S = 300.0
_BATCH_SIZE = 16

MODEL_ENGLISH = "english"
MODEL_MULTILINGUAL = "multilingual"

# Skip / unavailability reasons (telemetry: rel_diag["rerank"]["skipped_reason"]).
SKIP_DISABLED = "disabled"
SKIP_MODEL_MISSING = "model_missing"
SKIP_LOAD_FAILED = "load_failed"
SKIP_NON_ENGLISH = "non_english"
SKIP_EMPTY = "empty"
SKIP_ERROR = "error"
SKIP_NO_CONTENT = "no_content"

ScorerFn = Callable[[str, list[str]], Sequence[float]]


@dataclass(frozen=True)
class RerankResult:
    # On MiniLM-L-6's scale, same order as the (capped) input: MiniLM-L-6's raw
    # logits, or the multilingual model's scores mapped for the caller's path.
    scores: tuple[float, ...]
    model_id: str
    latency_ms: float
    text_chars: int
    model: str = MODEL_ENGLISH
    # The multilingual model's own scores before the map (``None`` for MiniLM-L-6).
    raw_scores: tuple[float, ...] | None = None


# ---------------------------------------------------------------------------
# Language heuristic (D4: English-only model; non-English keeps the fallback)
# ---------------------------------------------------------------------------

_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)
_EN_FUNCTION_WORDS = frozenset(
    "the a an of and or to in on for with what how why when where who which is are "
    "was were do does did can could should would will be been being it its this that "
    "these those my your about from by vs versus than there their latest best".split()
)
# Frequent function words of common Latin-script languages that rarely occur in
# English queries. A query with more of these than English function words is
# treated as non-English.
_NON_EN_FUNCTION_WORDS = frozenset(
    # de
    "der die das und ist nicht wie was warum eine einer ein mit für auf ich sie wir "
    # fr
    "le la les et est une des du pour avec dans pas que qui comment pourquoi quel quelle "
    # es / pt
    "el los las y es una con por para qué como cómo porque está são não um uma com "
    # it
    "il gli e è di che per con come perché sono della delle "
    # ro
    "și si este cum ce care pentru cu sunt un o din pe la despre de "
    # nl
    "het een en is van niet hoe wat waarom met voor zijn".split()
)
# S39 (D88, V109, V139): Danish, Norwegian and Swedish function words, which
# today's check misses, and a few German ones, so such questions go to the
# multilingual model. Checked against every English question and turn in eval/
# (none changes). Short words that are also English tokens ("min", "med", "mit",
# "det", "et", "af", "im", "aus", "des", "dem") are left out, so an English
# keyword query does not flip.
_EXTENDED_NON_EN_FUNCTION_WORDS = frozenset(
    # da / no
    "og er jeg hvad hva hvor hvordan hvorfor hvilket hvilken hvilke hvem hvornår ikke på har skal "
    # sv
    "vad hur varför vilken vilket vilka och är inte jag mitt för "
    # de
    "meiner meine mein sich auf bei zu sind haben wird werden kann können".split()
)


# Conversational filler that carries no retrieval content on its own.
_FILLER_WORDS = frozenset(
    "yes yeah yep sure ok okay please thanks thank you tell me more go ahead continue "
    "sounds good great cool right exactly example examples another one".split()
)


def has_retrieval_content(text: str) -> bool:
    """False for content-free turns ("Yes, please.", "tell me more").

    A cross-encoder scores such a question against passages *literally* (S3
    eval: "Yes, please." ranked dictionary pages for the phrase highest), so
    reranking is skipped and the legacy scorer applies until query resolution
    (S5/S6) supplies a real question.
    """
    for word in _WORD_RE.findall(text or ""):
        w = word.lower()
        if len(w) >= 2 and w not in _EN_FUNCTION_WORDS and w not in _FILLER_WORDS:
            return True
    # Digits / versions ("3.14", "10-K") count as content.
    return bool(re.search(r"\d", text or ""))


def is_probably_english(text: str) -> bool:
    """Cheap script + function-word heuristic. Errs towards English.

    Non-English when most letters are outside the Latin script (Cyrillic, CJK,
    Arabic, …) or when the query has more common non-English function words
    than English ones. Keyword queries without function words ("Bled Castle
    opening hours", "Jørn Utzon") count as English.

    S39: this is the check MiniLM-L-6 was gated on since S3 (D4), and it still
    decides when MiniLM-L-6 may score a question while the multilingual model
    is not on disk (D88). ``needs_multilingual`` is the extended check.
    """
    words = _WORD_RE.findall(text or "")
    if not words:
        return True
    letters = [ch for w in words for ch in w]
    non_latin = sum(1 for ch in letters if "LATIN" not in unicodedata.name(ch, ""))
    if non_latin / max(1, len(letters)) > 0.3:
        return False
    lowered = [w.lower() for w in words]
    en = sum(1 for w in lowered if w in _EN_FUNCTION_WORDS)
    other = sum(1 for w in lowered if w in _NON_EN_FUNCTION_WORDS and w not in _EN_FUNCTION_WORDS)
    return not (other >= 1 and other > en)


def needs_multilingual(text: str) -> bool:
    """True when the question should go to the multilingual model (S39, D88).

    Today's check (``is_probably_english``) plus Danish, Norwegian, Swedish and
    a few German function words, counted against English ones the same way.
    """
    if not is_probably_english(text):
        return True
    lowered = [w.lower() for w in _WORD_RE.findall(text or "")]
    en = sum(1 for w in lowered if w in _EN_FUNCTION_WORDS)
    other = sum(
        1
        for w in lowered
        if (w in _NON_EN_FUNCTION_WORDS or w in _EXTENDED_NON_EN_FUNCTION_WORDS) and w not in _EN_FUNCTION_WORDS
    )
    return other >= 1 and other > en


# ---------------------------------------------------------------------------
# Model singletons
# ---------------------------------------------------------------------------

_lock = threading.Lock()
_models: dict[str, Any] = {}
_load_failed_at: dict[str, float] = {}
_test_scorer: ScorerFn | None = None
_test_scorer_multilingual: ScorerFn | None = None
_english_only = False


def set_reranker_scorer_for_tests(scorer: ScorerFn | None) -> None:
    """Inject a fake MiniLM-L-6 scorer (tests only). ``None`` restores the real model.

    While only this scorer is injected, the multilingual model counts as not
    downloaded, so tests see today's behaviour for non-English questions.
    """
    global _test_scorer
    _test_scorer = scorer


def set_multilingual_scorer_for_tests(scorer: ScorerFn | None) -> None:
    """Inject a fake multilingual scorer (tests only), returning the model's own scores.

    They are mapped onto MiniLM-L-6's scale as the real model's are. ``None``
    restores the real model.
    """
    global _test_scorer_multilingual
    _test_scorer_multilingual = scorer


@contextlib.contextmanager
def english_only() -> Iterator[None]:
    """Score as if the multilingual model were not downloaded (D88's fallback state).

    For recordings and replays of the English model on its own (S37's corpus):
    non-English questions then take today's route. No download is requested.
    """
    global _english_only
    previous = _english_only
    _english_only = True
    try:
        yield
    finally:
        _english_only = previous


def reranker_threads() -> int:
    try:
        import psutil

        physical = psutil.cpu_count(logical=False) or 1
    except Exception:
        import os

        physical = max(1, (os.cpu_count() or 2) // 2)
    return max(1, min(_MAX_THREADS, int(physical)))


def _enabled() -> bool:
    try:
        from core.app_settings import get_knowledge_reranker_enabled

        return bool(get_knowledge_reranker_enabled())
    except Exception:
        return True


def _model_path() -> str | None:
    try:
        from core.bootstrap_search_download import resolve_reranker_path

        return resolve_reranker_path()
    except Exception:
        return None


def _multilingual_model_path() -> str | None:
    try:
        from core.bootstrap_search_download import resolve_multilingual_reranker_path

        return resolve_multilingual_reranker_path()
    except Exception:
        return None


def _path_for(model: str) -> str | None:
    return _multilingual_model_path() if model == MODEL_MULTILINGUAL else _model_path()


def _model_unavailable(model: str) -> str | None:
    """Why ``model`` cannot score now (``None`` = it can). No model load."""
    if model == MODEL_ENGLISH:
        if _test_scorer is not None:
            return None
    else:
        if _english_only:
            return SKIP_MODEL_MISSING
        if _test_scorer_multilingual is not None:
            return None
        if _test_scorer is not None:
            # Tests that inject only the English scorer: no multilingual model.
            return SKIP_MODEL_MISSING
    if not _enabled():
        return SKIP_DISABLED
    if _path_for(model) is None:
        return SKIP_MODEL_MISSING
    failed = _load_failed_at.get(model)
    if failed is not None and time.monotonic() - failed < _LOAD_RETRY_S:
        return SKIP_LOAD_FAILED
    return None


def _request_multilingual_download() -> None:
    """D85: start the on-demand download (real models only; English reranker installed)."""
    if _english_only or _test_scorer is not None or _test_scorer_multilingual is not None:
        return
    if _model_path() is None:
        return
    try:
        from core.bootstrap_download import request_multilingual_reranker_download

        request_multilingual_reranker_download()
    except Exception:
        logger.debug("Multilingual reranker download request failed", exc_info=True)


def _route(question: str | None) -> tuple[str | None, str | None]:
    """``(model, None)`` when a model will score ``question``, else ``(None, reason)``."""
    if question is None:
        reason = _model_unavailable(MODEL_ENGLISH)
        return (None, reason) if reason is not None else (MODEL_ENGLISH, None)
    text = str(question)
    model: str | None = MODEL_ENGLISH
    if text.strip() and needs_multilingual(text):
        if _model_unavailable(MODEL_MULTILINGUAL) is None:
            model = MODEL_MULTILINGUAL
        else:
            if _multilingual_model_path() is None:
                _request_multilingual_download()
            # D88: until the multilingual model is on disk, today's behaviour.
            model = MODEL_ENGLISH if is_probably_english(text) else None
    reason = _model_unavailable(model or MODEL_ENGLISH)
    if reason is not None:
        return None, reason
    if not text.strip():
        return None, SKIP_EMPTY
    if model is None:
        return None, SKIP_NON_ENGLISH
    if not has_retrieval_content(text):
        return None, SKIP_NO_CONTENT
    return model, None


def multilingual_unavailable_reason() -> str | None:
    """Why the multilingual model cannot score now (``None`` = it can). No load, no download."""
    return _model_unavailable(MODEL_MULTILINGUAL)


def unavailable_reason(question: str | None = None) -> str | None:
    """Why reranking would be skipped for ``question`` (``None`` = it would run)."""
    return _route(question)[1]


def scoring_model(question: str) -> str | None:
    """``MODEL_ENGLISH`` or ``MODEL_MULTILINGUAL`` for ``question``; ``None`` when skipped."""
    return _route(question)[0]


def reranker_available() -> bool:
    """Enabled, on disk and not in a load-failure back-off (no model load)."""
    return unavailable_reason() is None


def _register_multilingual(onnx_file: str) -> str:
    """Register the multilingual export with fastembed; returns its model name."""
    from fastembed.common.model_description import ModelSource
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    name = "qube/mmarco-mMiniLMv2-L12-H384-v1-" + onnx_file.rsplit("/", 1)[-1].removeprefix("model_").removesuffix(".onnx")
    try:
        TextCrossEncoder.add_custom_model(
            model=name,
            sources=ModelSource(hf=MULTILINGUAL_RERANKER_MODEL_ID),
            model_file=onnx_file,
            description="mMiniLMv2 cross-encoder trained on mMARCO (int8)",
            license="apache-2.0",
            size_in_gb=0.13,
        )
    except ValueError:
        pass  # already registered in this process
    return name


def _cap_tokens(model: Any, max_tokens: int) -> None:
    """Cut each (question, passage) pair at ``max_tokens`` (longest first: the passage)."""
    try:
        model.model.tokenizer.enable_truncation(max_length=int(max_tokens))
    except Exception as exc:
        logger.warning("Could not cap the multilingual reranker at %d tokens (%s)", max_tokens, exc)


def _load_model(model: str = MODEL_ENGLISH) -> Any:
    """Return the loaded cross-encoder for ``model``, or ``None`` (never raises)."""
    loaded = _models.get(model)
    if loaded is not None:
        return loaded
    with _lock:
        loaded = _models.get(model)
        if loaded is not None:
            return loaded
        failed = _load_failed_at.get(model)
        if failed is not None and time.monotonic() - failed < _LOAD_RETRY_S:
            return None
        path = _path_for(model)
        if path is None:
            return None
        started = time.perf_counter()
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            if model == MODEL_MULTILINGUAL:
                from core.bootstrap_search_download import multilingual_reranker_onnx_file

                name = _register_multilingual(multilingual_reranker_onnx_file())
                loaded = TextCrossEncoder(model_name=name, specific_model_path=path, threads=reranker_threads())
                _cap_tokens(loaded, MULTILINGUAL_MAX_TOKENS)
                model_id = MULTILINGUAL_RERANKER_MODEL_ID
            else:
                loaded = TextCrossEncoder(
                    model_name=RERANKER_MODEL_ID,
                    specific_model_path=path,
                    threads=reranker_threads(),
                )
                model_id = RERANKER_MODEL_ID
            _models[model] = loaded
            _load_failed_at.pop(model, None)
            logger.info(
                "Loaded reranker %s from %s in %.0f ms (threads=%d)",
                model_id,
                path,
                (time.perf_counter() - started) * 1000.0,
                reranker_threads(),
            )
        except Exception as exc:
            _models.pop(model, None)
            _load_failed_at[model] = time.monotonic()
            logger.warning("Reranker load failed (%s); using fallback scorer", exc)
        return _models.get(model)


def warm_up_reranker() -> bool:
    """Load MiniLM-L-6 off the critical path (background/idle). Never raises.

    The multilingual model loads on the first question it scores.
    """
    if unavailable_reason() is not None:
        return False
    if _test_scorer is not None:
        return True
    return _load_model(MODEL_ENGLISH) is not None


def unload_reranker() -> None:
    with _lock:
        _models.clear()
        _load_failed_at.clear()


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def rerank_row_text(row: dict[str, Any], *, text_chars: int = DEFAULT_TEXT_CHARS) -> str:
    """``title + ". " + (full_text or snippet)``, truncated to ``text_chars``."""
    title = " ".join(str(row.get("title") or "").split())
    body = " ".join(str(row.get("full_text") or row.get("snippet") or row.get("abstract") or "").split())
    text = f"{title}. {body}" if title and body else (title or body)
    return text[: max(1, int(text_chars))]


def rerank_texts(
    question: str,
    texts: Sequence[str],
    *,
    calibration: str = CALIBRATION_SCIENTIFIC,
    model: str | None = None,
) -> RerankResult | None:
    """Score ``texts`` against ``question``; ``None`` when unavailable or failed.

    ``calibration`` names the path whose map puts the multilingual model's
    scores on MiniLM-L-6's scale (``rerank_calibration``); MiniLM-L-6's own
    scores are returned as they are.

    ``model`` (S52, V195) scores with that model and skips the language and
    content checks: a caller that scores a keyword wording of a question
    passes the model the question itself was routed to.
    """
    if not texts:
        return None
    if model is not None:
        if model not in (MODEL_ENGLISH, MODEL_MULTILINGUAL) or _model_unavailable(model) is not None:
            return None
    else:
        model, reason = _route(question)
        if reason is not None or model is None:
            return None
    docs = [str(t or "") for t in texts]
    started = time.perf_counter()
    try:
        fake = _test_scorer_multilingual if model == MODEL_MULTILINGUAL else _test_scorer
        if fake is not None:
            raw = fake(str(question), docs)
        else:
            loaded = _load_model(model)
            if loaded is None:
                return None
            raw = loaded.rerank(str(question), docs, batch_size=_BATCH_SIZE)
        scores = tuple(float(s) for s in raw)
    except Exception as exc:
        logger.warning("Reranker scoring failed (%s); using fallback scorer", exc)
        return None
    if len(scores) != len(docs):
        logger.warning("Reranker returned %d scores for %d docs; ignoring", len(scores), len(docs))
        return None
    raw_scores: tuple[float, ...] | None = None
    model_id = RERANKER_MODEL_ID
    if model == MODEL_MULTILINGUAL:
        raw_scores = scores
        scores = tuple(calibrate_multilingual_score(s, calibration) for s in raw_scores)
        model_id = MULTILINGUAL_RERANKER_MODEL_ID
    return RerankResult(
        scores=scores,
        model_id=model_id,
        latency_ms=(time.perf_counter() - started) * 1000.0,
        text_chars=max((len(d) for d in docs), default=0),
        model=model,
        raw_scores=raw_scores,
    )


def rerank_rows(
    question: str,
    rows: Sequence[dict[str, Any]],
    *,
    text_chars: int = DEFAULT_TEXT_CHARS,
    max_rows: int = DEFAULT_MAX_ROWS,
    calibration: str = CALIBRATION_SCIENTIFIC,
    model: str | None = None,
) -> RerankResult | None:
    """Score the first ``max_rows`` rows (input order). ``None`` when unavailable.

    ``len(result.scores) == min(len(rows), max_rows)``; rows past the cap are
    not scored (callers treat them as unscored). ``model`` as in ``rerank_texts``.
    """
    capped = [r for r in list(rows)[: max(0, int(max_rows))] if isinstance(r, dict)]
    if len(capped) != min(len(rows), max(0, int(max_rows))):
        return None
    texts = [rerank_row_text(r, text_chars=text_chars) for r in capped]
    result = rerank_texts(question, texts, calibration=calibration, model=model)
    if result is None:
        return None
    return RerankResult(
        scores=result.scores,
        model_id=result.model_id,
        latency_ms=result.latency_ms,
        text_chars=int(text_chars),
        model=result.model,
        raw_scores=result.raw_scores,
    )


# ---------------------------------------------------------------------------
# Warm-up off the critical path
# ---------------------------------------------------------------------------

_warm_thread: threading.Thread | None = None


def model_loaded() -> bool:
    return _test_scorer is not None or _models.get(MODEL_ENGLISH) is not None


def warm_up_reranker_async() -> bool:
    """Start a background load of MiniLM-L-6 if it is available and not loaded yet.

    Returns True when a load was started (or is already running). Never raises.
    """
    global _warm_thread
    if model_loaded() or unavailable_reason() is not None:
        return False
    with _lock:
        if _warm_thread is not None and _warm_thread.is_alive():
            return True
        try:
            _warm_thread = threading.Thread(
                target=warm_up_reranker, name="qube-reranker-warmup", daemon=True
            )
            _warm_thread.start()
        except Exception as exc:  # pragma: no cover - thread start failure
            logger.debug("Reranker warm-up thread failed to start: %s", exc)
            return False
    return True

