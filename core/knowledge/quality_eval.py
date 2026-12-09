"""Offline knowledge-quality evaluation over replay fixtures.

Phase 0 started with a single hard-coded ANT check (``evaluate_ant_fixture``).
Stage S1 (see ``docs/knowledge_retrieval_quality_assessment.md`` §12) adds a
generic, fixture-driven evaluator with graded ranking and abstention metrics so
every later stage can be measured per category, not only on the ANT case.

Fixture schema (v1 is still read; v2 adds optional fields)::

    {
      "schema_version": 2,
      "id": "...",
      "path": "scientific_evidence",        # retrieval path / knowledge service
      "category": "sts_humanities",          # reporting bucket (§12.5 rule 7)
      "expect": "sufficient|partial|insufficient",
      "query_raw": "...", "query_clean": "...",
      "standalone_question": "...",          # gold standalone question
      "gold_subject": "...", "gold_facet": "...",
      "budget": 3,                           # sources the pipeline may keep
      "adapter_queries": {"openalex": "..."},
      "history": [...],
      "candidates": [
        {"title": ..., "label": "relevant|partial|irrelevant",
         "label_source": "human|model", "synthetic": false, ...}
      ]
    }

Metric conventions (pinned by ``tests/test_knowledge_quality_eval.py``):

* Graded gains: relevant = 2, partial = 1, irrelevant = 0.
* ``synthetic: true`` candidates are removed from the pool before ranking unless
  ``include_synthetic=True`` — they are not real retrieval output.
* Unlabelled candidates stay in the pool (they are real rows) but contribute no
  gain and are excluded from label-based rates.
* A metric that is undefined for a fixture is ``None`` and is skipped when
  aggregating (never coerced to 0 or 1).
"""

from __future__ import annotations

import contextvars
import itertools
import json
import math
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from core.knowledge.bundle_builder import build_scientific_evidence_bundle
from core.knowledge.ranking.relevance import score_rows
from core.knowledge.ui_adapter import evidence_to_ui_source
from core.prompt_blocks import build_prompt_blocks, compose_system_prompt
from core.prompt_history import strip_composer_tokens_from_history
from core.prompt_renderers import render_system_ok_messages

ROOT = Path(__file__).resolve().parents[2]

LABEL_GAINS: dict[str, int] = {"relevant": 2, "partial": 1, "irrelevant": 0}
EXPECT_STATES: tuple[str, ...] = ("sufficient", "partial", "insufficient")
LABEL_SOURCES: tuple[str, ...] = ("human", "model")
DEFAULT_FIXTURE_BUDGET = 3  # balanced profile max_results
KEPT_TITLE_CHARS = 120  # reports cut kept titles to this many characters
# production — the query today's code builds from the turn and history;
# standalone — the gold standalone question (what S5/S6 aim for);
# captured — the query string recorded at capture time (S2–S4 baselines);
# topic — the pool of the question's topic searched (plan S50, ``--topic-arm``),
#   ranked against the production query: S50 changes the search, not the gate.
QUERY_MODES: tuple[str, ...] = ("production", "standalone", "captured", "topic")

# Metrics where larger is better / smaller is better (used by baseline compare).
HIGHER_IS_BETTER: tuple[str, ...] = (
    "precision_at_k",
    "ndcg_at_5",
    "relevant_recall",
    "abstain_correct",
    "subject_in_query",
)
LOWER_IS_BETTER: tuple[str, ...] = ("irrelevant_kept_rate",)


def load_json(path: Path | str) -> dict[str, Any]:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    return json.loads(p.read_text(encoding="utf-8"))


def title_matches_reject(title: str, patterns: list[str] | tuple[str, ...]) -> bool:
    t = (title or "").lower()
    for pat in patterns:
        if re.search(pat, t, flags=re.IGNORECASE):
            return True
    return False


def title_has_expected_token(title: str, tokens: list[str] | tuple[str, ...]) -> bool:
    t = (title or "").lower()
    return any(tok.lower() in t for tok in tokens if tok)


# ---------------------------------------------------------------------------
# Labels, pool, schema
# ---------------------------------------------------------------------------


def candidate_gain(row: dict[str, Any]) -> int | None:
    """Graded gain for a labelled candidate, ``None`` when unlabelled/unknown."""
    label = str(row.get("label") or "").strip().lower()
    return LABEL_GAINS.get(label)


POOL_MODES: tuple[str, ...] = ("production", "widened", "full")

# Route refreshes (``tools/capture_knowledge_fixture.py --refresh-routes
# --refresh-stage``) that stamped the hits they moved, oldest first (S22, D39).
# A hit moved out of the default pool, or into it, records
# ``{"refresh": <stage>, "moved": "out" | "in"}`` in ``pool_moves``. Reports
# record the latest refresh as ``pool_refresh``, so a stored run's pool can be
# rebuilt as it was: ``as_of=None`` is before every stamped refresh.
#
# A stage can also re-capture a fixture's pool live (``--recapture-stage``,
# S24): the fixture keeps its first capture and records the new one under
# ``recaptures[<stage>]``; each new hit carries ``"recapture": <stage>``. From
# that refresh on, the variant's pool is the recapture's (``active_recapture``);
# before it, and in the S13 arm replays, it is the first capture's.
POOL_REFRESHES: tuple[str, ...] = ("S22", "S23", "S24")
CURRENT_POOL_REFRESH: str = POOL_REFRESHES[-1]

# Plan S25 (D92): a trusted fixture can hold both DuckDuckGo arms of one turn,
# ``scoped`` (``pipeline_trusted``'s ``site:`` list, as production searches)
# and ``unscoped``. Each DuckDuckGo hit names its ``arm``; the Wikipedia API
# rows, searched once for both, name none. ``discovery_arms`` records each
# arm's search and ``default_arm`` the one a replay ranks unless told
# otherwise. Fixtures without ``discovery_arms`` have one pool, as before.
DISCOVERY_ARMS: tuple[str, ...] = ("scoped", "unscoped")
# Plan S25 (D98): production searches scoped, then once unscoped when the
# reranker found the scoped rows not sufficient (``pipeline_trusted``). The
# ``fallback`` replay does the same: it ranks the scoped pool, and when that
# scored ``partial``, ``insufficient`` or ``none`` it ranks the pool of both arms
# (Wikipedia, scoped, then the unscoped arm's new rows). Its result reports
# the pool it ranked last and ``trusted_fallback``.
TRUSTED_FALLBACK_ARM = "fallback"
REPLAY_ARMS: tuple[str, ...] = (*DISCOVERY_ARMS, TRUSTED_FALLBACK_ARM)

# Plan S42 (D106): a general-web fixture captured with ``--web-arms`` holds
# both query variants as separate DuckDuckGo searches, each recorded in
# ``web_arms`` (and every attempt in ``discovery_attempts``). The hits carry the
# variant as ``query``, as older web fixtures do, so the replay is unchanged.
WEB_ARMS: tuple[str, ...] = ("production", "standalone")


def fixture_discovery_arm(fixture: dict[str, Any], arm: str | None = None) -> str | None:
    """The DuckDuckGo arm whose hits form the pool (S25), ``None`` for a one-arm fixture.

    ``arm`` picks one of ``REPLAY_ARMS``; ``None`` takes the fixture's
    ``default_arm``. A fixture without ``discovery_arms`` keeps its only pool
    whatever ``arm`` asks for.
    """
    if not fixture.get("discovery_arms"):
        return None
    if arm is None:
        arm = str(fixture.get("default_arm") or DISCOVERY_ARMS[0])
    if arm not in REPLAY_ARMS:
        raise ValueError(f"discovery arm must be one of {REPLAY_ARMS}, not {arm!r}")
    return arm


def _refresh_rank(stage: str | None) -> int:
    if stage is None:
        return -1
    try:
        return POOL_REFRESHES.index(stage)
    except ValueError:
        raise ValueError(f"unknown pool refresh {stage!r}; known: {POOL_REFRESHES}") from None


def route_added_as_of(hit: dict[str, Any], as_of: str | None = CURRENT_POOL_REFRESH) -> bool:
    """``hit["route_added"]`` as it stood after refresh ``as_of``.

    The last move at or before ``as_of`` decides. With none, the hit is where
    it was before its first move; a hit never moved keeps its flag.
    """
    moves = [m for m in hit.get("pool_moves") or () if isinstance(m, dict)]
    if not moves:
        return bool(hit.get("route_added"))
    seen = _refresh_rank(as_of)
    done = [m for m in moves if _refresh_rank(m.get("refresh")) <= seen]
    if done:
        return done[-1].get("moved") == "out"
    return moves[0].get("moved") == "in"


def active_recapture(
    fixture: dict[str, Any],
    variant: str = "production",
    as_of: str | None = CURRENT_POOL_REFRESH,
    route_arm: str | None = None,
) -> str | None:
    """The recapture whose hits form ``variant``'s pool after refresh ``as_of`` (S24).

    The latest recapture of that variant at or before ``as_of``; ``None`` means
    the first capture. S13 arm replays (``route_arm``) always read the first
    capture: its ``routes`` describe it, and a recapture searches production's
    route only.
    """
    if route_arm:
        return None
    seen = _refresh_rank(as_of)
    best: str | None = None
    for stage, capture in (fixture.get("recaptures") or {}).items():
        if not isinstance(capture, dict) or str(capture.get("variant") or "production") != variant:
            continue
        rank = _refresh_rank(stage)
        if rank <= seen and (best is None or rank > _refresh_rank(best)):
            best = stage
    return best


def _recapture_task_order(fixture: dict[str, Any], stage: str) -> dict[tuple[str, str], int]:
    """(adapter, wording) -> position in the recapture's task list (production's order)."""
    tasks = ((fixture.get("recaptures") or {}).get(stage) or {}).get("tasks") or []
    order: dict[tuple[str, str], int] = {}
    for task in tasks:
        if isinstance(task, dict):
            key = (str(task.get("adapter") or ""), str(task.get("variant") or "primary"))
            order.setdefault(key, len(order))
    return order


def widened_depth(fixture: dict[str, Any]) -> dict[str, int]:
    """Per-adapter depth the S8 pipeline requests when the relevance gate runs.

    General web: ``GATED_WEB_POOL`` rows of the same results page (capped by
    what the fixture captured, 8 in v1). Every other path keeps its
    ``production_depth``: S8 measured and rejected a deeper scholarly pool,
    and did not change trusted or finance depth. Crossref and the user's raw
    wording were not captured, so they are not replayed.
    """
    from core.knowledge.pipeline_general_web import GATED_WEB_POOL

    depth = {str(k): int(v) for k, v in (fixture.get("production_depth") or {}).items()}
    if _normalize_path(fixture.get("path")) == PATH_GENERAL_WEB:
        return {adapter: max(n, GATED_WEB_POOL) for adapter, n in depth.items()}
    return depth


def _fixture_variants(fixture: dict[str, Any]) -> set[str]:
    variants: set[str] = set((fixture.get("adapter_queries") or {}).keys())
    for row in fixture.get("candidates") or []:
        for hit in (row.get("retrieved") or []) if isinstance(row, dict) else []:
            if isinstance(hit, dict) and hit.get("query"):
                variants.add(str(hit["query"]))
    return variants


def pool_variant(fixture: dict[str, Any], query_mode: str = "production") -> str:
    """Capture variant whose rows form the pool for ``query_mode``.

    Falls back to ``production`` when the fixture has no standalone capture
    (mirrors ``fixture_ranking_query``'s fallback).
    """
    if query_mode == "standalone" and "standalone" in _fixture_variants(fixture):
        return "standalone"
    if query_mode == "topic" and "topic" in _fixture_variants(fixture):
        return "topic"
    return "production"


# Plan S53: production's route as the routing code chooses it now, recomputed
# for each fixture instead of read from the capture (S13's arms are recorded).
ROUTE_POLICY = "policy"


def fixture_route(
    fixture: dict[str, Any], variant: str, route_arm: str | None
) -> tuple[str, ...] | None:
    """Adapter order of ``route_arm`` for ``variant``, ``None`` when not captured."""
    if not route_arm:
        return None
    if route_arm == ROUTE_POLICY:
        return policy_route(fixture, variant)
    routes = (fixture.get("routes") or {}).get(variant) or {}
    route = routes.get(route_arm)
    return tuple(str(a) for a in route) if route is not None else None


def policy_route(fixture: dict[str, Any], variant: str) -> tuple[str, ...] | None:
    """Production's route for ``variant`` under today's routing code (plan S53).

    The scientific policy (``apply_scientific_adapter_policy``) with the default
    sources, for the question the capture routed: the production query, or the
    standalone question. Only sources one of the fixture's recorded routes
    searched are kept, since only theirs have rows. ``None`` for a fixture
    without recorded routes for ``variant``, or another variant; its pool is
    then the first capture's, as for every route arm.
    """
    routes = (fixture.get("routes") or {}).get(variant) or {}
    if not routes or variant not in ("production", "standalone"):
        return None
    from core.knowledge.scientific_adapters import apply_scientific_adapter_policy
    from core.knowledge.source_preferences import get_effective_enabled_adapters
    from core.knowledge.types import SERVICE_SCIENTIFIC_EVIDENCE

    if variant == "standalone":
        query = str(fixture.get("standalone_question") or "").strip()
    else:
        query = str(fixture.get("retrieval_query") or fixture.get("query_clean") or "")
    enabled = get_effective_enabled_adapters(SERVICE_SCIENTIFIC_EVIDENCE, stored_preferences=None)
    searched = {str(a) for ids in routes.values() for a in ids or ()}
    return tuple(a for a in apply_scientific_adapter_policy(enabled, query=query) if a in searched)


def fixture_has_routes(fixture: dict[str, Any], query_mode: str = "production") -> bool:
    """True when the fixture captured every S13 route arm for ``query_mode``."""
    from core.knowledge.scientific_adapters import ROUTE_ARMS

    routes = (fixture.get("routes") or {}).get(pool_variant(fixture, query_mode)) or {}
    return all(arm in routes for arm in ROUTE_ARMS)


def fixture_pool(
    fixture: dict[str, Any],
    *,
    include_synthetic: bool = False,
    query_mode: str = "production",
    pool_mode: str = "production",
    route_arm: str | None = None,
    merge: bool = True,
    as_of: str | None = CURRENT_POOL_REFRESH,
    discovery_arm: str | None = None,
    adapter_by_hit: bool = True,
) -> list[dict[str, Any]]:
    """Candidate rows to rank (copies), in the order the adapters returned them.

    Rows captured by ``tools/capture_knowledge_fixture.py`` carry ``retrieved``
    entries (query variant, adapter, rank). For ``pool_mode="production"`` only
    rows within the fixture's ``production_depth`` for that adapter are kept —
    the pool today's pipeline would actually see; ``"full"`` keeps the whole
    capture (recall-widening experiments). Rows without ``retrieved`` (v1 or
    hand-built fixtures) are always in the pool. Synthetic rows are dropped
    unless ``include_synthetic``.

    ``route_arm`` (S13) selects the adapters one A/B arm would query, from the
    fixture's ``routes``. Without it, hits captured only for an arm
    (``route_added``) are left out, so the pool is the one first captured.

    ``merge`` (S21, D34): on the scientific path, rows production's
    ``rrf_merge`` fuses into an earlier one (same DOI or normalised title, but
    captured as separate candidates) are left out, as the pipeline would.
    ``False`` rebuilds the pool runs stored before S21 ranked.

    ``as_of`` (S22, D39): the default pool as it stood after that route
    refresh (``POOL_REFRESHES``); ``None`` rebuilds the pool of a run stored
    before S22. A recapture (S24) at or before ``as_of`` replaces the first
    capture's hits with its own, in its task order; rows of searches the
    collector gave up on (``late``) are left out except in ``"full"``.

    ``discovery_arm`` (S25, D92): on a fixture that holds both DuckDuckGo
    arms, the arm whose hits join the Wikipedia rows (``None``: the fixture's
    ``default_arm``; see ``fixture_discovery_arm``). ``"fallback"`` (D98)
    takes both arms: the scoped rows, then the unscoped arm's other rows.

    ``adapter_by_hit`` (S25, V146, D97): on the trusted path each copy's
    ``_adapter`` is the adapter of the hit that put the row in the pool. The
    capture stores the first search that returned a URL, but production
    splits the trusted pool by search: a page the Wikipedia API returned
    below its depth and DuckDuckGo within its depth is a DuckDuckGo row
    there. ``False`` keeps the stored ``_adapter``, as every run stored
    before S25 ranked. Which rows are in the pool does not depend on it.
    """
    candidates = fixture.get("candidates") or []
    by_hit = adapter_by_hit and _normalize_path(fixture.get("path")) == PATH_TRUSTED
    rows: list[dict[str, Any]] = []
    for i, adapter in _pool_picks(
        fixture,
        include_synthetic=include_synthetic,
        query_mode=query_mode,
        pool_mode=pool_mode,
        route_arm=route_arm,
        merge=merge,
        as_of=as_of,
        discovery_arm=discovery_arm,
    ):
        row = dict(candidates[i])
        if by_hit and adapter:
            row["_adapter"] = adapter
        rows.append(row)
    return rows


def _pool_indices(
    fixture: dict[str, Any],
    *,
    include_synthetic: bool,
    query_mode: str,
    pool_mode: str,
    route_arm: str | None,
    merge: bool = True,
    as_of: str | None = CURRENT_POOL_REFRESH,
    discovery_arm: str | None = None,
) -> list[int]:
    """Indices into ``fixture["candidates"]`` of ``fixture_pool``'s rows, in pool order."""
    return [
        idx
        for idx, _adapter in _pool_picks(
            fixture,
            include_synthetic=include_synthetic,
            query_mode=query_mode,
            pool_mode=pool_mode,
            route_arm=route_arm,
            merge=merge,
            as_of=as_of,
            discovery_arm=discovery_arm,
        )
    ]


def _pool_picks(
    fixture: dict[str, Any],
    *,
    include_synthetic: bool,
    query_mode: str,
    pool_mode: str,
    route_arm: str | None,
    merge: bool = True,
    as_of: str | None = CURRENT_POOL_REFRESH,
    discovery_arm: str | None = None,
) -> list[tuple[int, str | None]]:
    """``(candidate index, adapter of the hit that put it in the pool)`` in pool order.

    The adapter is ``None`` for rows without capture metadata.
    """
    if pool_mode not in POOL_MODES:
        raise ValueError(f"pool_mode must be one of {POOL_MODES}")
    arm = fixture_discovery_arm(fixture, discovery_arm)
    variant = pool_variant(fixture, query_mode)
    depth = (
        widened_depth(fixture)
        if pool_mode == "widened"
        else dict(fixture.get("production_depth") or {})
    )
    route = fixture_route(fixture, variant, route_arm)
    recapture = active_recapture(fixture, variant, as_of, route_arm)
    if recapture is not None:
        task_order = _recapture_task_order(fixture, recapture)
    else:
        task_order = {
            (name, "primary"): i for i, name in enumerate(route if route is not None else depth)
        }
    # S25 (D98): the fallback pool lists the scoped rows before the unscoped ones.
    arm_order = {None: 0, "scoped": 0, "unscoped": 1} if arm == TRUSTED_FALLBACK_ARM else {}
    picked: list[tuple[int, int, int, int]] = []  # (task position, arm, rank, candidate index)
    picked_adapter: dict[int, str] = {}
    for idx, row in enumerate(fixture.get("candidates") or []):
        if not isinstance(row, dict):
            continue
        if row.get("synthetic") and not include_synthetic:
            continue
        hits = row.get("retrieved")
        if not hits:
            # Hand-built / v1 rows (no capture metadata) come first, in file order.
            picked.append((-1, 0, 0, idx))
            continue
        best: tuple[int, int, int, int] | None = None
        best_adapter = ""
        for hit in hits:
            if not isinstance(hit, dict) or hit.get("query") != variant:
                continue
            if hit.get("recapture") != recapture:
                continue
            if hit.get("arm") is not None and hit.get("arm") != arm and hit.get("arm") not in arm_order:
                continue
            if hit.get("late") and pool_mode != "full":
                continue
            adapter = str(hit.get("adapter") or "")
            if route is None:
                if route_added_as_of(hit, as_of):
                    continue
            elif adapter not in route:
                continue
            rank = int(hit.get("rank") or 0)
            if pool_mode != "full" and adapter in depth and rank >= int(depth[adapter]):
                continue
            wording = str(hit.get("wording") or "primary")
            position = task_order.get((adapter, wording), len(task_order))
            key = (position, arm_order.get(hit.get("arm"), 0), rank, idx)
            if best is None or key < best:
                best = key
                best_adapter = adapter
        if best is not None:
            picked.append(best)
            picked_adapter[idx] = best_adapter
    picked.sort()
    order = [idx for *_, idx in picked]
    if merge:
        order = _merged_indices(fixture, order)
    return [(idx, picked_adapter.get(idx) or None) for idx in order]


def _merged_indices(fixture: dict[str, Any], order: list[int]) -> list[int]:
    """``order`` without the rows the scientific merge fuses into an earlier one.

    The pool order is the pipeline's task order (adapter, then rank), so the
    first-seen copy is the one ``rrf_merge`` keeps. Other paths do not merge.
    """
    if _normalize_path(fixture.get("path")) != PATH_SCIENTIFIC:
        return order
    from core.knowledge.adapter_collection import first_seen_unique

    candidates = fixture.get("candidates") or []
    keep = {id(row) for row in first_seen_unique([candidates[i] for i in order])}
    return [i for i in order if id(candidates[i]) in keep]


def pool_expect(fixture: dict[str, Any], pool: Sequence[dict[str, Any]]) -> tuple[str | None, str]:
    """``(expect, source)`` for ranking ``pool``.

    An explicit fixture ``expect`` is for single-pool fixtures; captured
    fixtures derive it from the labels of the pool being evaluated. Empty pool
    -> nothing to cite (should abstain); an unlabelled pool gives no verdict
    rather than a fake "insufficient".
    """
    if fixture.get("expect"):
        return fixture.get("expect"), "fixture"
    if not pool:
        return "insufficient", "derived"
    if any(candidate_gain(r) is not None for r in pool):
        return derive_expect(pool), "derived"
    return None, "unlabelled"


def derive_expect(pool: Sequence[dict[str, Any]]) -> str:
    """Expected sufficiency of a labelled pool.

    ``sufficient``: ≥ 2 relevant rows; ``partial``: ≥ 1 relevant or partial
    row; ``insufficient``: nothing useful (the pipeline should abstain).
    """
    relevant = sum(1 for r in pool if candidate_gain(r) == 2)
    useful = sum(1 for r in pool if (candidate_gain(r) or 0) >= 1)
    if relevant >= 2:
        return "sufficient"
    if useful >= 1:
        return "partial"
    return "insufficient"


def validate_fixture(fixture: dict[str, Any]) -> list[str]:
    """Return schema problems (empty list when the fixture is valid)."""
    errors: list[str] = []
    if not isinstance(fixture, dict):
        return ["fixture is not an object"]
    if not str(fixture.get("id") or "").strip():
        errors.append("missing id")
    version = fixture.get("schema_version", 1)
    if version not in (1, 2):
        errors.append(f"unsupported schema_version {version!r}")
    if not (fixture.get("query_clean") or fixture.get("query_raw")):
        errors.append("missing query_clean/query_raw")
    expect = fixture.get("expect")
    if expect is not None and expect not in EXPECT_STATES:
        errors.append(f"invalid expect {expect!r}")
    budget = fixture.get("budget")
    if budget is not None and (not isinstance(budget, int) or budget < 1):
        errors.append(f"invalid budget {budget!r}")
    candidates = fixture.get("candidates")
    if not isinstance(candidates, list):
        errors.append("candidates must be a list")
        return errors
    degraded = fixture.get("capture_degraded")
    if degraded:
        errors.append(
            f"capture degraded for {degraded} (discovery fell back from the primary "
            "provider); re-capture before using as a baseline"
        )
    deferred = fixture.get("deferred_adapters")
    if deferred:
        errors.append(
            f"capture incomplete: adapters deferred {deferred}; fill them with "
            "tools/capture_knowledge_fixture.py --add-routes before using as a baseline"
        )
    recaptures = fixture.get("recaptures") or {}
    for stage in recaptures:
        if stage not in POOL_REFRESHES:
            errors.append(f"recapture {stage!r} is not one of POOL_REFRESHES {POOL_REFRESHES}")
    arms = fixture.get("discovery_arms") or {}
    if "discovery_arms" in fixture:
        unknown = sorted(a for a in arms if a not in DISCOVERY_ARMS)
        if unknown:
            errors.append(f"discovery arms {unknown} are not in DISCOVERY_ARMS {DISCOVERY_ARMS}")
        missing = [a for a in DISCOVERY_ARMS if a not in arms]
        if missing:
            errors.append(
                f"capture incomplete: discovery arms {missing} missing; resume with "
                "tools/capture_knowledge_fixture.py --trusted-arms before using as a baseline"
            )
        default_arm = fixture.get("default_arm")
        if default_arm not in REPLAY_ARMS:
            errors.append(f"default_arm {default_arm!r} is not one of {REPLAY_ARMS}")
    if "web_arms" in fixture:
        web_arms = fixture.get("web_arms") or {}
        missing = [a for a in WEB_ARMS if a not in web_arms]
        if missing:
            errors.append(
                f"capture incomplete: web arms {missing} missing; resume with "
                "tools/capture_knowledge_fixture.py --web-arms before using as a baseline"
            )
    seen: set[str] = set()
    for idx, row in enumerate(candidates):
        where = f"candidates[{idx}]"
        if not isinstance(row, dict):
            errors.append(f"{where} is not an object")
            continue
        for hit in row.get("retrieved") or ():
            stage = hit.get("recapture") if isinstance(hit, dict) else None
            if stage is not None and stage not in recaptures:
                errors.append(f"{where} hit names recapture {stage!r}, which the fixture does not record")
            arm = hit.get("arm") if isinstance(hit, dict) else None
            if arm is not None and arm not in arms:
                errors.append(f"{where} hit names discovery arm {arm!r}, which the fixture does not record")
        title = str(row.get("title") or "").strip()
        if not title:
            errors.append(f"{where} missing title")
        key = str(row.get("doi") or row.get("url") or title).strip().lower()
        if key and key in seen:
            errors.append(f"{where} duplicate candidate {key[:60]!r}")
        seen.add(key)
        label = row.get("label")
        if label is not None and str(label).lower() not in LABEL_GAINS:
            errors.append(f"{where} invalid label {label!r}")
        source = row.get("label_source")
        if source is not None and source not in LABEL_SOURCES:
            errors.append(f"{where} invalid label_source {source!r}")
    return errors


# ---------------------------------------------------------------------------
# Metrics (pure functions over ranked/kept rows)
# ---------------------------------------------------------------------------


def precision_at_k(ranked: Sequence[dict[str, Any]], k: int) -> float | None:
    """Share of the first ``min(k, len(ranked))`` labelled rows that are useful.

    Useful = relevant or partial. Divides by the number of rows actually
    returned (not ``k``) so a gate that keeps fewer, better rows is not
    penalised. ``None`` when nothing labelled was returned.
    """
    if k <= 0:
        return None
    top = [r for r in list(ranked)[:k] if candidate_gain(r) is not None]
    if not top:
        return None
    useful = sum(1 for r in top if (candidate_gain(r) or 0) >= 1)
    return useful / len(top)


def _dcg(gains: Iterable[int]) -> float:
    return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(
    ranked: Sequence[dict[str, Any]],
    pool: Sequence[dict[str, Any]],
    k: int,
) -> float | None:
    """Graded nDCG@k of ``ranked`` against the ideal ordering of ``pool``.

    ``None`` when the pool has no relevant/partial rows (ideal DCG is 0):
    the case is an abstain case and is measured by ``abstain_correct``.
    An empty ``ranked`` list with a non-empty ideal scores 0.0.
    """
    if k <= 0:
        return None
    ideal_gains = sorted(
        (candidate_gain(r) or 0 for r in pool), reverse=True
    )[:k]
    idcg = _dcg(ideal_gains)
    if idcg <= 0:
        return None
    gains = [candidate_gain(r) or 0 for r in list(ranked)[:k]]
    return _dcg(gains) / idcg


def irrelevant_kept_rate(kept: Sequence[dict[str, Any]]) -> float | None:
    """Share of labelled kept rows labelled irrelevant; ``None`` if none kept."""
    labelled = [r for r in kept if candidate_gain(r) is not None]
    if not labelled:
        return None
    return sum(1 for r in labelled if candidate_gain(r) == 0) / len(labelled)


def relevant_recall(
    kept: Sequence[dict[str, Any]],
    pool: Sequence[dict[str, Any]],
    *,
    budget: int,
) -> float | None:
    """Relevant rows kept / relevant rows the budget could have held.

    Denominator is ``min(relevant_in_pool, budget)`` so a pipeline limited to
    ``budget`` sources can reach 1.0. ``None`` when the pool has no relevant row.
    """
    relevant_in_pool = sum(1 for r in pool if candidate_gain(r) == 2)
    if relevant_in_pool == 0 or budget <= 0:
        return None
    kept_relevant = sum(1 for r in kept if candidate_gain(r) == 2)
    return min(1.0, kept_relevant / min(relevant_in_pool, budget))


def abstained(kept: Sequence[dict[str, Any]], state: str | None = None) -> bool:
    """True when the pipeline would present no evidence for the turn."""
    return not kept or (state or "").lower() in ("insufficient", "none")


def abstain_correct(expect: str | None, did_abstain: bool) -> bool | None:
    """Whether abstention matched the fixture's ``expect`` (``None`` if unset)."""
    if expect not in EXPECT_STATES:
        return None
    if expect == "insufficient":
        return did_abstain
    return not did_abstain


# ---------------------------------------------------------------------------
# Rankers — thin wrappers over each path's production ranking code
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RankerOutput:
    kept: list[dict[str, Any]]
    rejected: list[dict[str, Any]]
    state: str = "unscored"  # sufficiency state once S4 lands
    warnings: tuple[str, ...] = ()  # S7: recency warnings ("stale_sources", …)


# The "today" freshness is judged against (S7): the fixture's capture date, or
# that date shifted forward to replay the same pool as if it had aged.
_EVAL_TODAY: contextvars.ContextVar[date | None] = contextvars.ContextVar("kq_eval_today", default=None)

# Plan S13: ranking-side heuristics the scientific replay can switch off, one
# A/B arm each. Routing heuristics are pool-side (``fixture_pool(route_arm=…)``).
ABLATE_TRIAL_GROUNDING = "trial_grounding"
RANKING_ABLATIONS: tuple[str, ...] = (ABLATE_TRIAL_GROUNDING,)
_EVAL_ABLATE: contextvars.ContextVar[frozenset[str]] = contextvars.ContextVar(
    "kq_eval_ablate", default=frozenset()
)


def _scientific_trial_signals(query: str) -> frozenset[str]:
    """Trial signals ``pipeline_scientific.run`` derives from the turn.

    Production detects them on the user's turn (``ctx.query``); the replay uses
    the ranking query, which is the same text for single-turn cases.
    """
    from core.knowledge.ranking.trial_grounding import extract_trial_signal

    if ABLATE_TRIAL_GROUNDING in _EVAL_ABLATE.get():
        return frozenset()
    return extract_trial_signal(query)


def fixture_today(
    fixture: dict[str, Any],
    *,
    shift_days: int = 0,
    query_mode: str = "production",
    as_of: str | None = CURRENT_POOL_REFRESH,
    route_arm: str | None = None,
) -> date | None:
    """Capture date of the pool being replayed (plus ``shift_days``), or ``None``.

    A recapture's pool (S24) is dated by the recapture, not the first capture.
    """
    raw = str(fixture.get("captured_at") or "").strip()
    variant = pool_variant(fixture, query_mode)
    if variant == "topic":
        raw = str((fixture.get("topic") or {}).get("captured_at") or raw).strip()
    stage = active_recapture(fixture, variant, as_of, route_arm)
    if stage is not None:
        raw = str((fixture["recaptures"][stage] or {}).get("captured_at") or raw).strip()
    if not raw:
        return None
    try:
        day = datetime.fromisoformat(raw.replace("Z", "+00:00")).date()
    except ValueError:
        try:
            day = date.fromisoformat(raw[:10])
        except ValueError:
            return None
    return day + timedelta(days=int(shift_days))


# (query, pool rows, budget, retrieval path) -> RankerOutput
RankerFn = Callable[[str, list[dict[str, Any]], int, str], RankerOutput]

PATH_SCIENTIFIC = "scientific_evidence"
PATH_GENERAL_WEB = "general_web"
PATH_TRUSTED = "trusted_knowledge"
PATH_FINANCE = "finance_knowledge"
RANKED_PATHS: tuple[str, ...] = (PATH_SCIENTIFIC, PATH_GENERAL_WEB, PATH_TRUSTED, PATH_FINANCE)


class RankerUnavailable(RuntimeError):
    """Raised by ``get_fixture_ranker`` when a ranker cannot run here."""


def _normalize_path(path: str | None) -> str:
    key = (path or "").strip().lower()
    # v1 fixtures carry no path; they were all scientific (@evidence) replays.
    return key if key and key != "unspecified" else PATH_SCIENTIFIC


def _rest(rows: list[dict[str, Any]], kept: list[dict[str, Any]]) -> list[dict[str, Any]]:
    kept_ids = {id(r) for r in kept}
    return [r for r in rows if id(r) not in kept_ids]


def _rank_scientific(query, rows, budget, *, query_vector, embed_fn) -> RankerOutput:
    # pipeline_scientific (UNSCORED path): score_rows with the trial boost → MMR
    # → reliability.
    from core.knowledge.pipeline_scientific import _rank_candidates
    from core.knowledge.types import RetrievalBudget, RetrievalContext

    ctx = RetrievalContext(
        query=query,
        semantic_query=query,
        knowledge_service=PATH_SCIENTIFIC,
        query_vector=query_vector,
        embed_fn=embed_fn,
        budget=RetrievalBudget(max_results=budget),
    )
    trial = _scientific_trial_signals(query)
    kept, rejected = _rank_candidates(rows, ctx=ctx, max_results=budget, trial_signals=trial)
    return RankerOutput(kept=list(kept), rejected=list(rejected))


def _rank_general_web(query, rows, budget, *, query_vector, embed_fn) -> RankerOutput:
    # pipeline_general_web (default "strict" gate): filter_web_results keeps SERP
    # order; every survivor is a candidate source (the balanced profile then
    # fetches the top survivor — fetch is not replayed offline).
    from core.knowledge.ranking.web_gate import drop_search_ads
    from core.retrieval_relevance import filter_web_results

    # S7: search ads are dropped before any gate (both paths).
    candidates, _ads = drop_search_ads(rows)
    kept, _ = filter_web_results(
        query,
        candidates,
        query_vector=query_vector,
        embed_text_fn=embed_fn,
        use_embedding_gate=True,
    )
    kept_urls = {str(r.get("url") or "") for r in kept}
    rejected = [r for r in rows if str(r.get("url") or "") not in kept_urls]
    return RankerOutput(kept=list(kept), rejected=rejected)


def _rank_trusted(query, rows, budget, *, query_vector, embed_fn) -> RankerOutput:
    # pipeline_trusted: Wikipedia rows (up to min(2, budget)) are kept with no
    # relevance check; allowlisted SERP rows are gated and appended to budget.
    from core.knowledge.adapters.wikipedia_api import ADAPTER_ID as WIKI_ADAPTER
    from core.knowledge.ranking.authority import is_allowlisted_url
    from core.retrieval_relevance import filter_web_results

    wiki = [r for r in rows if str(r.get("_adapter") or "") == WIKI_ADAPTER][: min(2, budget)]
    kept: list[dict[str, Any]] = list(wiki)
    if len(kept) < budget:
        seen = {str(r.get("url") or "").strip().lower() for r in kept if r.get("url")}
        allowlisted = [
            r
            for r in rows
            if str(r.get("_adapter") or "") != WIKI_ADAPTER
            and is_allowlisted_url(str(r.get("url") or ""), widened=False)
            and str(r.get("url") or "").strip().lower() not in seen
        ]
        if allowlisted:
            filtered, _ = filter_web_results(
                query,
                allowlisted,
                query_vector=query_vector,
                embed_text_fn=embed_fn,
                use_embedding_gate=True,
            )
            by_url = {str(r.get("url") or ""): r for r in allowlisted}
            for row in filtered:
                if len(kept) >= budget:
                    break
                kept.append(by_url.get(str(row.get("url") or ""), row))
    return RankerOutput(kept=kept, rejected=_rest(rows, kept))


def _rank_finance(query, rows, budget, *, query_vector, embed_fn) -> RankerOutput:
    # pipeline_finance: gate (no embeddings) only when rows exceed budget.
    from core.knowledge.finance_query_planner import plan_finance_query
    from core.retrieval_relevance import filter_web_results

    kept = list(rows)
    if len(kept) > budget:
        plan = plan_finance_query(query, semantic_query=query)
        filtered, _ = filter_web_results(
            plan.semantic_query,
            kept,
            query_vector=query_vector,
            embed_text_fn=embed_fn,
            use_embedding_gate=False,
        )
        by_url = {str(r.get("url") or ""): r for r in kept}
        kept = [by_url.get(str(r.get("url") or ""), r) for r in filtered[:budget]]
    return RankerOutput(kept=kept, rejected=_rest(rows, kept))


_PATH_RANKERS = {
    PATH_SCIENTIFIC: _rank_scientific,
    PATH_GENERAL_WEB: _rank_general_web,
    PATH_TRUSTED: _rank_trusted,
    PATH_FINANCE: _rank_finance,
}


def production_rank(
    query: str,
    rows: list[dict[str, Any]],
    budget: int,
    path: str | None,
    *,
    query_vector: Any = None,
    embed_fn: Callable[[str], Any] | None = None,
) -> RankerOutput:
    """Rank ``rows`` the way the production pipeline for ``path`` does today."""
    key = _normalize_path(path)
    fn = _PATH_RANKERS.get(key)
    if fn is None:
        raise RankerUnavailable(f"no production ranker replay for path {key!r}")
    return fn(query, rows, budget, query_vector=query_vector, embed_fn=embed_fn)


def _token_ranker(
    query: str, rows: list[dict[str, Any]], budget: int, path: str = PATH_SCIENTIFIC
) -> RankerOutput:
    return production_rank(query, rows, budget, path)


def _build_embed_ranker() -> RankerFn:
    """Production ranking with the locally installed Balanced embedding preset."""
    from core.bootstrap_search_models import embedding_preset_cached_on_disk
    from core.embedding_modes import get_mode_spec

    spec = get_mode_spec("balanced")
    if not embedding_preset_cached_on_disk(spec.mode_id):
        raise RankerUnavailable(
            f"embedding preset {spec.mode_id!r} not on disk"
        )
    try:
        from rag.backends.fastembed_backend import FastembedBackend

        backend = FastembedBackend(spec)
    except Exception as exc:  # pragma: no cover - depends on local install
        raise RankerUnavailable(f"embedding preset failed to load: {exc}") from exc

    cache: dict[str, Any] = {}

    def embed(text: str) -> Any:
        # Production embeds both queries and docs with embed_query
        # (workers/intent_router.EmbeddingCache.get_embedding).
        if text not in cache:
            cache[text] = backend.embed_query(text)
        return cache[text]

    def rank(
        query: str, rows: list[dict[str, Any]], budget: int, path: str = PATH_SCIENTIFIC
    ) -> RankerOutput:
        return production_rank(
            query, rows, budget, path, query_vector=embed(query), embed_fn=embed
        )

    return rank


def _ce_rank_non_scientific(
    query: str, rows: list[dict[str, Any]], budget: int, path: str
) -> RankerOutput | None:
    """Replay the S7 gates of ``pipeline_general_web`` / ``pipeline_trusted`` /
    ``pipeline_finance`` (``None`` when the reranker cannot run → legacy)."""
    from core.knowledge.ranking.rerank_calibration import CALIBRATION_TRUSTED_FINANCE
    from core.knowledge.ranking.web_gate import (
        FINANCE_THRESHOLDS,
        SERP_RANK_PRIOR,
        TRUSTED_THRESHOLDS,
        WEB_RELATIVE_KEEP,
        WEB_THRESHOLDS,
        drop_search_ads,
        gate_rows,
    )

    today = _EVAL_TODAY.get()
    if path == PATH_GENERAL_WEB:
        # As in production (S8): up to ``budget`` rows are presented and judged;
        # the other survivors are only fetch candidates.
        pool, _ads = drop_search_ads(rows)
        from core.knowledge.ranking.near_miss import names_for_relative_rule

        # S44 (D116, D121): and the relative rule. S45's near-miss page reads are not replayed
        # here (the fixtures hold no page text); §6 S45 replays them end to end.
        gate = gate_rows(
            query,
            pool,
            budget=budget,
            thresholds=WEB_THRESHOLDS,
            today=today,
            rank_prior=SERP_RANK_PRIOR,
            relative_keep=WEB_RELATIVE_KEEP,
            relative_names=lambda: names_for_relative_rule(query),
        )
    elif path == PATH_TRUSTED:
        from core.knowledge.adapters.wikipedia_api import ADAPTER_ID as WIKI_ADAPTER
        from core.knowledge.ranking.authority import is_allowlisted_url

        wiki = [r for r in rows if str(r.get("_adapter") or "") == WIKI_ADAPTER][: min(2, budget)]
        for r in wiki:
            r.setdefault("_wiki_source", True)
        gate = gate_rows(
            query, wiki, budget=budget, thresholds=TRUSTED_THRESHOLDS, today=today, calibration=CALIBRATION_TRUSTED_FINANCE
        )
        if gate is not None and len(gate.kept) < budget:
            wiki_urls = {str(r.get("url") or "").strip().lower() for r in wiki if r.get("url")}
            allowlisted, _ads = drop_search_ads(
                [
                    r
                    for r in rows
                    if str(r.get("_adapter") or "") != WIKI_ADAPTER
                    and is_allowlisted_url(str(r.get("url") or ""))
                    and str(r.get("url") or "").strip().lower() not in wiki_urls
                ]
            )
            if allowlisted:
                gate = gate_rows(
                    query,
                    [*wiki, *allowlisted],
                    budget=budget,
                    thresholds=TRUSTED_THRESHOLDS,
                    today=today,
                    calibration=CALIBRATION_TRUSTED_FINANCE,
                )
    elif path == PATH_FINANCE:
        from core.knowledge.finance_query_planner import plan_finance_query

        plan = plan_finance_query(query, semantic_query=query)
        gate = gate_rows(
            plan.semantic_query or query,
            rows,
            budget=budget,
            thresholds=FINANCE_THRESHOLDS,
            today=today,
            calibration=CALIBRATION_TRUSTED_FINANCE,
        )
    else:
        return None
    if gate is None:
        return None
    return RankerOutput(
        kept=list(gate.kept),
        rejected=_rest(rows, gate.kept),
        state=gate.sufficiency.state.value,
        warnings=tuple(gate.warnings),
    )


def _build_ce_ranker() -> RankerFn:
    """Cross-encoder relevance gate (``ce``), S4.

    * ``scientific_evidence``: the shipped S4 path,
      ``pipeline_scientific._rank_candidates_gated`` (CE order, ``keep`` gate,
      MMR among survivors, reliability), state from its ``SufficiencyResult``.
    * ``general_web`` / ``trusted_knowledge`` / ``finance_knowledge``: the
      shipped S7 gates (``_ce_rank_non_scientific``), with freshness judged
      against the fixture's capture date.

    Content-free / non-English questions fall back to the legacy ranking, as in
    production. Raises ``RankerUnavailable`` when the model is not on disk.
    ``token`` / ``embed`` keep measuring the legacy, reranker-free path.
    """
    from core.knowledge.ranking import rerank

    reason = rerank.unavailable_reason()
    if reason is not None:
        raise RankerUnavailable(f"cross-encoder reranker unavailable ({reason})")

    def rank(query: str, rows: list[dict[str, Any]], budget: int, path: str = PATH_SCIENTIFIC) -> RankerOutput:
        key = _normalize_path(path)
        if key == PATH_SCIENTIFIC:
            from core.knowledge.pipeline_scientific import (
                SCIENTIFIC_THRESHOLDS,
                _final_sufficiency,
                _rank_candidates_gated,
            )
            from core.knowledge.types import RetrievalBudget, RetrievalContext

            ctx = RetrievalContext(
                query=query,
                semantic_query=query,
                knowledge_service=PATH_SCIENTIFIC,
                budget=RetrievalBudget(max_results=budget),
            )
            # Mirrors ``pipeline_scientific.run``: trial boost in the pre-order,
            # state recomputed on what is kept.
            trial = _scientific_trial_signals(query)
            ranking = _rank_candidates_gated(
                rows, ctx=ctx, max_results=budget, trial_signals=trial, question=query
            )
            kept = list(ranking.kept)
            sufficiency = ranking.sufficiency
            if ranking.scored:
                sufficiency = _final_sufficiency(kept, ranking.sufficiency, SCIENTIFIC_THRESHOLDS)
            return RankerOutput(
                kept=kept, rejected=list(ranking.rejected), state=sufficiency.state.value
            )
        output = _ce_rank_non_scientific(query, rows, budget, key)
        return output if output is not None else _token_ranker(query, rows, budget, path)

    return rank


RANKER_NAMES: tuple[str, ...] = ("token", "embed", "ce")


def get_fixture_ranker(name: str) -> RankerFn:
    """Return a ranker by name or raise ``RankerUnavailable`` with the reason."""
    key = (name or "").strip().lower()
    if key == "token":
        return _token_ranker
    if key == "embed":
        return _build_embed_ranker()
    if key == "ce":
        return _build_ce_ranker()
    raise RankerUnavailable(f"unknown ranker {name!r}; choose from {RANKER_NAMES}")


# ---------------------------------------------------------------------------
# Generic fixture evaluation
# ---------------------------------------------------------------------------


def _captured_query(fixture: dict[str, Any]) -> str:
    return str(
        fixture.get("retrieval_query")
        or fixture.get("query_clean")
        or fixture.get("query_raw")
        or ""
    ).strip()


def resolved_production_query(fixture: dict[str, Any]) -> str:
    """The ranking query the current code would build for this turn.

    Mirrors the worker: discourse resolution of the turn against its history
    (``build_discourse_resolution``; acronym expansion since S5) gives the web
    text, then the path's own cleanup — the scientific planner's semantic
    query, or request-frame stripping for general web / trusted.
    """
    turn = str(fixture.get("query_clean") or "").strip()
    if not turn:
        return _captured_query(fixture)
    from core.query_resolution_evaluation import build_discourse_resolution

    _fu, _state, resolved = build_discourse_resolution(turn, list(fixture.get("history") or []))
    query = (resolved.web_text or turn).strip()
    path = _normalize_path(fixture.get("path"))
    if path == "scientific_evidence":
        from core.knowledge.scientific_query_planner import plan_scientific_query

        return plan_scientific_query(query, semantic_query=query).semantic_query or query
    if path in ("general_web", "trusted_knowledge"):
        from core.retrieval_query_cleanup import strip_request_frames

        return strip_request_frames(query)
    return query


def fixture_ranking_query(fixture: dict[str, Any], *, query_mode: str = "production") -> str:
    """Query the ranker scores against (see ``QUERY_MODES``).

    ``standalone`` falls back to the production query when no standalone
    question exists; ``topic`` ranks against the production query (plan S50).
    """
    if query_mode == "captured":
        return _captured_query(fixture)
    production = resolved_production_query(fixture)
    if query_mode == "standalone":
        return str(fixture.get("standalone_question") or production).strip()
    return production


def subject_in_query(fixture: dict[str, Any], query: str) -> bool | None:
    """Multi-turn fixtures only: does the query name the gold subject?"""
    subject = str(fixture.get("gold_subject") or "").strip().lower()
    if not subject or not fixture.get("history"):
        return None
    return subject in (query or "").lower()


def _trusted_fallback_fires(output: RankerOutput, budget: int) -> bool:
    """True when production would send the unscoped search after this scoped ranking (D98).

    The reranker scored the rows (``unscored`` is the legacy path) and found
    them not sufficient, and the scoped search ran: production searches
    DuckDuckGo when Wikipedia's gated rows are fewer than the budget, which
    shows as a kept DuckDuckGo row or fewer kept rows than the budget.
    """
    from core.knowledge.adapters.wikipedia_api import ADAPTER_ID as WIKI_ADAPTER
    from core.knowledge.pipeline_trusted import TRUSTED_FALLBACK_STATES

    if output.state not in TRUSTED_FALLBACK_STATES:
        return False
    searched = len(output.kept) < budget or any(
        str(r.get("_adapter") or "") != WIKI_ADAPTER for r in output.kept
    )
    return searched


def evaluate_fixture(
    fixture: dict[str, Any],
    *,
    ranker: str | RankerFn = "token",
    query_mode: str = "production",
    include_synthetic: bool = False,
    pool_mode: str = "production",
    k: int = 3,
    recency_shift_days: int = 0,
    ablate: Iterable[str] = (),
    route_arm: str | None = None,
    as_of: str | None = CURRENT_POOL_REFRESH,
    discovery_arm: str | None = None,
    adapter_by_hit: bool = True,
) -> dict[str, Any]:
    """Rank a fixture's pool and report graded ranking + abstention metrics.

    ``ablate`` switches ranking heuristics off (``RANKING_ABLATIONS``);
    ``route_arm`` picks the pool of one S13 routing arm (``fixture_pool``);
    ``as_of`` the route refresh the default pool reflects (S22, D39);
    ``discovery_arm`` the DuckDuckGo arm of a two-arm trusted fixture (S25;
    ``"fallback"`` ranks as production does since D98, see
    ``TRUSTED_FALLBACK_ARM``); ``adapter_by_hit`` ``False`` rebuilds a run
    stored before S25 (V146).

    ``recency_shift_days`` replays the pool as if it were that many days older
    (S7: a fresh capture becomes a stale one without a new capture).
    """
    if query_mode not in QUERY_MODES:
        raise ValueError(f"query_mode must be one of {QUERY_MODES}")
    rank_fn = get_fixture_ranker(ranker) if isinstance(ranker, str) else ranker
    ranker_name = ranker if isinstance(ranker, str) else getattr(ranker, "__name__", "custom")

    budget = int(fixture.get("budget") or DEFAULT_FIXTURE_BUDGET)
    arm = fixture_discovery_arm(fixture, discovery_arm)

    def pool_of(which: str | None) -> list[dict[str, Any]]:
        return fixture_pool(
            fixture,
            include_synthetic=include_synthetic,
            query_mode=query_mode,
            pool_mode=pool_mode,
            route_arm=route_arm,
            as_of=as_of,
            discovery_arm=which,
            adapter_by_hit=adapter_by_hit,
        )

    query = fixture_ranking_query(fixture, query_mode=query_mode)
    today = fixture_today(
        fixture, shift_days=recency_shift_days, query_mode=query_mode, as_of=as_of, route_arm=route_arm
    )

    def rank(rows: list[dict[str, Any]]) -> RankerOutput:
        token = _EVAL_TODAY.set(today)
        ablate_token = _EVAL_ABLATE.set(frozenset(ablate))
        try:
            return rank_fn(query, [dict(r) for r in rows], budget, _normalize_path(fixture.get("path")))
        finally:
            _EVAL_ABLATE.reset(ablate_token)
            _EVAL_TODAY.reset(token)

    fallback_field: dict[str, Any] = {}
    if arm == TRUSTED_FALLBACK_ARM:
        pool = pool_of(DISCOVERY_ARMS[0])
        output = rank(pool)
        fired = _trusted_fallback_fires(output, budget)
        if fired:
            pool = pool_of(TRUSTED_FALLBACK_ARM)
            output = rank(pool)
        fallback_field = {"trusted_fallback": fired}
    else:
        pool = pool_of(discovery_arm)
        output = rank(pool)
    kept = output.kept
    recency = _recency_report(query, kept, output, today, recency_shift_days)
    did_abstain = abstained(kept, output.state)
    expect, expect_source = pool_expect(fixture, pool)
    # S25: only two-arm fixtures name their arm, so older reports stay as they were.
    arm_field = {"discovery_arm": arm} if arm is not None else {}

    return {
        **arm_field,
        **fallback_field,
        "fixture_id": fixture.get("id"),
        "path": fixture.get("path") or "unspecified",
        "category": fixture.get("category") or "uncategorized",
        "expect": expect,
        "expect_source": expect_source,
        "pool_mode": pool_mode,
        "ranker": ranker_name,
        "query_mode": query_mode,
        "query": query,
        "budget": budget,
        "pool_size": len(pool),
        "synthetic_excluded": sum(
            1 for r in fixture.get("candidates") or [] if isinstance(r, dict) and r.get("synthetic")
        )
        if not include_synthetic
        else 0,
        "unlabelled_in_pool": sum(1 for r in pool if candidate_gain(r) is None),
        "labelled_in_pool": sum(1 for r in pool if candidate_gain(r) is not None),
        "relevant_in_pool": sum(1 for r in pool if candidate_gain(r) == 2),
        "kept_count": len(kept),
        "kept_titles": [str(r.get("title") or "")[:KEPT_TITLE_CHARS] for r in kept],
        # S21: labels of the kept rows, so a stored run can be re-scored on
        # another pool without matching titles (two rows can share one).
        "kept_labels": [r.get("label") for r in kept],
        # S21 (D34): the pool went through the scientific merge step.
        "replay_merge": True,
        # S22 (D39): the last route refresh the default pool reflects.
        "pool_refresh": as_of,
        # S25 (V146, D97): trusted rows split by the hit that put them in the pool.
        "replay_adapter_by_hit": bool(adapter_by_hit),
        "state": output.state,
        "abstained": did_abstain,
        "precision_at_k": precision_at_k(kept, k),
        "k": k,
        "ndcg_at_5": ndcg_at_k(kept, pool, 5),
        "irrelevant_kept_rate": irrelevant_kept_rate(kept),
        "relevant_recall": relevant_recall(kept, pool, budget=budget),
        "abstain_correct": abstain_correct(expect, did_abstain),
        "subject_in_query": subject_in_query(fixture, query),
        "warnings": list(output.warnings),
        **recency,
    }


def _recency_report(
    query: str,
    kept: Sequence[dict[str, Any]],
    output: RankerOutput,
    today: date | None,
    shift_days: int,
) -> dict[str, Any]:
    """S7 acceptance fields for turns that ask for current information.

    ``stale_only``: something is kept, nothing kept is fresh, and some kept row
    is dated outside the window. ``stale_marked``: such a turn is ``partial``
    (or abstains) and carries ``stale_sources``. ``stale_presented_sufficient``:
    such a turn is reported ``sufficient`` (must never happen).
    """
    from core.retrieval_query_cleanup import recency_need

    need = recency_need(query, today=today)
    if need is None:
        return {"recency_need": None}
    statuses = [r.get("_freshness") for r in kept]
    stale_only = bool(kept) and "fresh" not in statuses and "stale" in statuses
    scored = output.state != "unscored"
    return {
        "recency_need": need.window_days,
        "recency_shift_days": shift_days,
        "kept_freshness": statuses,
        "stale_only": stale_only if scored else None,
        "stale_marked": (
            (output.state in ("partial", "insufficient", "none") and "stale_sources" in output.warnings)
            if stale_only and scored
            else None
        ),
        "stale_presented_sufficient": (stale_only and output.state == "sufficient") if scored else None,
    }


def _mean(values: Iterable[float | bool | None]) -> float | None:
    nums = [float(v) for v in values if v is not None]
    if not nums:
        return None
    return sum(nums) / len(nums)


def aggregate_reports(
    reports: Sequence[dict[str, Any]],
    *,
    group_by: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Mean of each metric over fixtures, overall or per ``group_by`` key.

    Also reports abstention precision/recall treating ``expect=insufficient``
    as the positive class.
    """
    groups: dict[str, list[dict[str, Any]]] = {}
    for rep in reports:
        key = "all" if group_by is None else str(rep.get(group_by) or "unspecified")
        groups.setdefault(key, []).append(rep)

    out: dict[str, dict[str, Any]] = {}
    for key, reps in sorted(groups.items()):
        tp = sum(1 for r in reps if r.get("expect") == "insufficient" and r.get("abstained"))
        fp = sum(1 for r in reps if r.get("expect") in ("sufficient", "partial") and r.get("abstained"))
        fn = sum(1 for r in reps if r.get("expect") == "insufficient" and not r.get("abstained"))
        out[key] = {
            "fixtures": len(reps),
            "precision_at_k": _mean(r.get("precision_at_k") for r in reps),
            "ndcg_at_5": _mean(r.get("ndcg_at_5") for r in reps),
            "irrelevant_kept_rate": _mean(r.get("irrelevant_kept_rate") for r in reps),
            "relevant_recall": _mean(r.get("relevant_recall") for r in reps),
            "abstain_correct": _mean(r.get("abstain_correct") for r in reps),
            "subject_in_query": _mean(r.get("subject_in_query") for r in reps),
            "abstain_precision": (tp / (tp + fp)) if (tp + fp) else None,
            "abstain_recall": (tp / (tp + fn)) if (tp + fn) else None,
            # S7 (R9): turns that ask for current information.
            "recency_turns": sum(1 for r in reps if r.get("recency_need")),
            "stale_only_turns": sum(1 for r in reps if r.get("stale_only")),
            "stale_marked": _mean(r.get("stale_marked") for r in reps),
            "stale_presented_sufficient": sum(1 for r in reps if r.get("stale_presented_sufficient")),
        }
    return out


def compare_to_baseline(
    current: dict[str, dict[str, Any]],
    baseline: dict[str, dict[str, Any]],
    *,
    min_drop: float = 0.05,
) -> list[dict[str, Any]]:
    """Per-group regressions vs a baseline aggregate (§12.5 rule 7).

    A regression is a move in the bad direction larger than
    ``max(min_drop, 1 / fixtures_in_group)`` — i.e. more than 1 fixture or
    5 percentage points, whichever is larger. Groups or metrics missing on
    either side are skipped (not counted as regressions).
    """
    regressions: list[dict[str, Any]] = []
    for group, cur in current.items():
        base = baseline.get(group)
        if not base:
            continue
        n = max(1, int(cur.get("fixtures") or 1))
        tolerance = max(min_drop, 1.0 / n)
        for metric in (*HIGHER_IS_BETTER, *LOWER_IS_BETTER):
            c, b = cur.get(metric), base.get(metric)
            if c is None or b is None:
                continue
            delta = float(c) - float(b)
            worse = -delta if metric in HIGHER_IS_BETTER else delta
            if worse > tolerance:
                regressions.append(
                    {
                        "group": group,
                        "metric": metric,
                        "baseline": b,
                        "current": c,
                        "tolerance": round(tolerance, 4),
                    }
                )
    return regressions


# ---------------------------------------------------------------------------
# Shared-pool scoring (S21)
# ---------------------------------------------------------------------------
#
# ``ndcg_at_5``, ``relevant_recall`` and ``abstain_correct`` (through the
# derived ``expect``) are scored against the pool a run ranked. Two runs with
# different pools (depths, routing arms) are then measured on different
# scales, and ``--compare`` flags false regressions (predecessor S8 results).
# Shared-pool scoring re-scores every run against the union of the runs' pools:
# every candidate one of them ranked. Precision and the irrelevant-kept rate
# depend on the kept rows only and are unchanged.

POOL_SCORINGS: tuple[str, ...] = ("own", "shared")
POOL_RELATIVE_METRICS: tuple[str, ...] = ("ndcg_at_5", "relevant_recall", "abstain_correct")


def _pool_args(spec: dict[str, Any]) -> dict[str, Any]:
    return {
        "include_synthetic": bool(spec.get("include_synthetic", False)),
        "query_mode": spec.get("query_mode") or "production",
        "pool_mode": spec.get("pool_mode") or "production",
        "route_arm": spec.get("route_arm"),
        "merge": bool(spec.get("merge", True)),
        "as_of": spec.get("as_of", CURRENT_POOL_REFRESH),
        "discovery_arm": spec.get("discovery_arm"),
    }


def run_pool_spec(run: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """``fixture_pool`` arguments of one stored result (run settings + its route arm).

    Results stored before S21 carry no ``replay_merge``: their pools were not
    merged (D34). Results stored before S22 carry no ``pool_refresh``: their
    pools predate every stamped route refresh (D39). A ``fallback`` result
    whose fallback did not fire ranked the scoped pool (D98).
    """
    arm = result.get("discovery_arm")
    if arm == TRUSTED_FALLBACK_ARM and not result.get("trusted_fallback"):
        arm = DISCOVERY_ARMS[0]
    return {
        "include_synthetic": bool(run.get("include_synthetic", False)),
        "query_mode": result.get("query_mode") or run.get("query_mode") or "production",
        "pool_mode": result.get("pool_mode") or run.get("pool_mode") or "production",
        "route_arm": result.get("route_arm"),
        "merge": bool(result.get("replay_merge", False)),
        "as_of": result.get("pool_refresh"),
        "discovery_arm": arm,
    }


def shared_pool(fixture: dict[str, Any], specs: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Union of the pools ``specs`` describe: every candidate one of the runs ranked.

    Each spec holds ``fixture_pool`` keyword arguments (``query_mode``,
    ``pool_mode``, ``route_arm``, ``include_synthetic``, ``merge``). Rows are
    copies, in fixture order (the pool-relative metrics do not depend on it).
    When a spec merges, so does the union: two arms can each see a different
    copy of one paper.
    """
    picked: set[int] = set()
    merge = False
    for spec in specs:
        args = _pool_args(spec)
        merge = merge or args["merge"]
        picked.update(_pool_indices(fixture, **args))
    order = sorted(picked)
    if merge:
        order = _merged_indices(fixture, order)
    candidates = fixture.get("candidates") or []
    return [dict(candidates[i]) for i in order]


def _same_metric(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= 1e-9


def _own_pool_metrics(labels: Sequence[str | None], pool: Sequence[dict[str, Any]], result: dict[str, Any]) -> dict[str, Any]:
    kept = [{"label": label} for label in labels]
    budget = int(result.get("budget") or DEFAULT_FIXTURE_BUDGET)
    return {
        "precision_at_k": precision_at_k(kept, int(result.get("k") or 3)),
        "ndcg_at_5": ndcg_at_k(kept, pool, 5),
        "irrelevant_kept_rate": irrelevant_kept_rate(kept),
        "relevant_recall": relevant_recall(kept, pool, budget=budget),
    }


def kept_labels(result: dict[str, Any], pool: Sequence[dict[str, Any]]) -> list[str | None]:
    """Labels of a stored result's kept rows, in kept order.

    Reports carry ``kept_labels`` since S21. Older ones carry only the kept
    titles (cut to ``KEPT_TITLE_CHARS``), which are matched to the rows of the
    run's own ``pool``. When rows sharing a title have different labels, the
    assignment that reproduces the result's own-pool metrics is used. Raises
    ``ValueError`` for a title the pool does not hold (as often as it was
    kept) or an assignment the stored metrics cannot settle.
    """
    if "kept_labels" in result:
        return list(result["kept_labels"])
    titles = [str(t) for t in result.get("kept_titles") or []]
    by_title: dict[str, list[str | None]] = {}
    for row in pool:
        by_title.setdefault(str(row.get("title") or "")[:KEPT_TITLE_CHARS], []).append(row.get("label"))
    positions: dict[str, list[int]] = {}
    for pos, title in enumerate(titles):
        positions.setdefault(title, []).append(pos)
    choices: list[tuple[list[int], list[tuple[str | None, ...]]]] = []
    for title, where in positions.items():
        labels = by_title.get(title) or []
        if len(labels) < len(where):
            raise ValueError(f"kept title not in the pool: {title!r}")
        # Every distinct label order the kept copies of this title can have.
        orders = sorted(
            {tuple(labels[i] for i in p) for p in itertools.permutations(range(len(labels)), len(where))},
            key=str,
        )
        choices.append((where, orders))

    def assign(combo: Sequence[tuple[str | None, ...]]) -> list[str | None]:
        assigned: list[str | None] = [None] * len(titles)
        for (where, _), labels in zip(choices, combo):
            for pos, label in zip(where, labels):
                assigned[pos] = label
        return assigned

    combos = [assign(c) for c in itertools.product(*(orders for _, orders in choices))]
    if len(combos) == 1:
        return combos[0]
    matches = {
        tuple(a)
        for a in combos
        if all(_same_metric(v, result.get(m)) for m, v in _own_pool_metrics(a, pool, result).items())
    }
    if len(matches) != 1:
        raise ValueError(f"kept rows cannot be labelled from their titles ({len(matches)} matching assignments)")
    return list(next(iter(matches)))


def rescore_on_pool(
    fixture: dict[str, Any],
    result: dict[str, Any],
    labels: Sequence[str | None],
    pool: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """``result`` with its pool-relative metrics re-scored against ``pool``."""
    kept = [{"label": label} for label in labels]
    budget = int(result.get("budget") or fixture.get("budget") or DEFAULT_FIXTURE_BUDGET)
    expect, expect_source = pool_expect(fixture, pool)
    out = dict(result)
    out.update(
        {
            "pool_scoring": "shared",
            "shared_pool_size": len(pool),
            "expect": expect,
            "expect_source": expect_source,
            "ndcg_at_5": ndcg_at_k(kept, pool, 5),
            "relevant_recall": relevant_recall(kept, pool, budget=budget),
            "abstain_correct": abstain_correct(expect, bool(result.get("abstained"))),
        }
    )
    return out


def shared_pool_reports(
    fixtures: dict[str, dict[str, Any]],
    runs: Sequence[dict[str, Any]],
) -> tuple[list[list[dict[str, Any]]], list[dict[str, Any]]]:
    """Re-score stored eval runs against shared pools.

    ``runs`` are summaries as ``tools/evaluate_knowledge_quality.py --json``
    writes them (``results`` plus the run settings); ``fixtures`` maps result
    ids to fixtures. Every fixture that all runs evaluated is scored: its
    shared pool is the union of the runs' pools, and each run's kept rows are
    scored against it. Returns the re-scored results per run (in the first
    run's order) and the fixtures left out, each with a reason: a pool that no
    longer matches the size the run ranked (the fixture changed since), or
    kept rows that cannot be labelled.
    """
    by_run = [{r.get("id"): r for r in run.get("results") or [] if not r.get("skipped")} for run in runs]
    out: list[list[dict[str, Any]]] = [[] for _ in runs]
    skipped: list[dict[str, Any]] = []
    if not by_run:
        return out, skipped
    for fid in by_run[0]:
        if fid not in fixtures or not all(fid in results for results in by_run[1:]):
            continue
        fixture = fixtures[fid]
        specs: list[dict[str, Any]] = []
        labels: list[list[str | None]] = []
        try:
            for run, results in zip(runs, by_run):
                result = results[fid]
                spec = run_pool_spec(run, result)
                own = fixture_pool(fixture, **_pool_args(spec))
                stored = result.get("pool_size")
                if stored is not None and int(stored) != len(own):
                    raise ValueError(f"pool has {len(own)} rows, the run ranked {stored}")
                specs.append(spec)
                labels.append(kept_labels(result, own))
        except ValueError as exc:
            skipped.append({"id": fid, "reason": str(exc)})
            continue
        pool = shared_pool(fixture, specs)
        for j, results in enumerate(by_run):
            out[j].append(rescore_on_pool(fixture, results[fid], labels[j], pool))
    return out, skipped


# ---------------------------------------------------------------------------
# Phase 0/1 prompt-contract checks (scientific / @evidence fixtures)
# ---------------------------------------------------------------------------


def score_fixture_candidates(
    fixture: dict[str, Any],
    *,
    query: str | None = None,
    include_synthetic: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run the scientific relevance scorer on fixture candidates (token path)."""
    q = (query or fixture.get("query_clean") or fixture.get("query_raw") or "").strip()
    rows = fixture_pool(fixture, include_synthetic=include_synthetic)
    return score_rows(rows, query=q, min_score=0.12)


def build_fixture_bundle(
    fixture: dict[str, Any],
    *,
    kept: list[dict[str, Any]] | None = None,
) -> Any:
    query = (fixture.get("query_clean") or fixture.get("query_raw") or "").strip()
    rows = kept
    if rows is None:
        kept_rows, _ = score_fixture_candidates(fixture, query=query)
        rows = kept_rows
    return build_scientific_evidence_bundle(
        query_raw=str(fixture.get("query_raw") or query),
        query_resolved=query,
        kept_rows=rows,
        rejected_count=0,
        latency_ms=1.0,
        adapter_calls=tuple(
            sorted({str(r.get("_adapter") or "") for r in rows if r.get("_adapter")})
        ),
        medical_query=False,
    )


def prompt_allows_abstention(system_text: str, user_turn_text: str = "") -> bool:
    blob = f"{system_text}\n{user_turn_text}".lower()
    markers = (
        "if none of the sources are relevant",
        "if the retrieved sources do not address",
        "if none of the sources address",
        "say so plainly",
        "say so clearly",
    )
    return any(m in blob for m in markers)


def evaluate_prompt_contract(
    fixture: dict[str, Any],
    *,
    kept: list[dict[str, Any]] | None = None,
    include_synthetic: bool = False,
) -> dict[str, Any]:
    """Phase 1 prompt/evidence-pack contract flags for a scientific fixture."""
    history = list(fixture.get("history") or [])
    history.append(
        {
            "role": "user",
            "content": str(fixture.get("query_raw") or fixture.get("query_clean") or ""),
        }
    )
    cleaned = strip_composer_tokens_from_history(history)
    last_user = next(
        (
            str(m.get("content") or "")
            for m in reversed(cleaned)
            if str(m.get("role") or "").lower() == "user"
        ),
        "",
    )
    token_stripped = "@[tool:" not in last_user and not last_user.lstrip().startswith(
        "@evidence"
    )

    if kept is None:
        kept, _ = score_fixture_candidates(fixture, include_synthetic=include_synthetic)
    bundle = build_fixture_bundle(fixture, kept=kept)
    ui_sources = [
        evidence_to_ui_source(obj, ui_id=i)
        for i, obj in enumerate(bundle.sources, start=1)
    ]
    has_metadata = any(
        src.get("venue") or src.get("publication_date") or src.get("preprint") is not None
        for src in ui_sources
    )
    has_fuller_body = any(
        len(str(src.get("content") or "")) > 200 for src in ui_sources
    )

    blocks = build_prompt_blocks(
        execution_route="WEB",
        explicit_remember_active=False,
        has_retrieval_sources=True,
        retrieval_source_count=len(ui_sources),
        web_hit_count=len(ui_sources),
        knowledge_service="scientific_evidence",
        conversation_history=cleaned,
        retrieval_context="--- [1]: Example ---\nBody.",
        current_date="2026-11-23",
        engine_mode="external",
    )
    system = compose_system_prompt(blocks)
    messages = render_system_ok_messages(blocks)
    user_turn = messages[-1]["content"] if messages else ""

    return {
        "composer_token_stripped": token_stripped,
        "prompt_allows_abstention": prompt_allows_abstention(system, user_turn),
        "scientific_persona": "Scientific literature results" in system,
        "date_injected": "Today's date is 2026-11-23" in system,
        "evidence_pack_has_metadata": has_metadata,
        "evidence_pack_fuller_body": has_fuller_body,
        "coverage": bundle.coverage,
        "confidence": round(float(bundle.confidence), 4),
        "freshness_populated": any(
            getattr(s, "freshness_score", None) is not None for s in bundle.sources
        ),
    }


CONTRACT_FLAGS: tuple[str, ...] = (
    "composer_token_stripped",
    "prompt_allows_abstention",
    "scientific_persona",
    "date_injected",
    "evidence_pack_has_metadata",
    "freshness_populated",
)


def evaluate_ant_fixture(
    fixture: dict[str, Any] | None = None,
    *,
    include_synthetic: bool = False,
) -> dict[str, Any]:
    """Baseline checks for the recorded ANT/@evidence failure mode.

    Kept for the Phase 0/1 regression suite. Since S1 the synthetic positive
    candidate is excluded by default (it was never real retrieval output).
    """
    if fixture is None:
        fixture = load_json(
            "eval/fixtures/knowledge_quality/ant_ai_candidates.json"
        )

    kept, rejected = score_fixture_candidates(
        fixture, include_synthetic=include_synthetic
    )
    pool = fixture_pool(fixture, include_synthetic=include_synthetic)
    reject_patterns = list(fixture.get("reject_title_patterns") or [])
    kept_rejects = [
        r for r in kept if title_matches_reject(str(r.get("title") or ""), reject_patterns)
    ]
    relevant_kept = [r for r in kept if str(r.get("label") or "") == "relevant"]

    contract = evaluate_prompt_contract(fixture, kept=kept)
    return {
        "fixture_id": fixture.get("id"),
        **contract,
        "kept_count": len(kept),
        "rejected_count": len(rejected),
        "kept_reject_title_count": len(kept_rejects),
        "relevant_in_pool": any(str(r.get("label") or "") == "relevant" for r in pool),
        "relevant_kept_count": len(relevant_kept),
        # Token scorer still keeps irrelevant ANT/AI puns (gap until S3/S4).
        "phase0_known_gap_token_ranker_keeps_irrelevant": len(kept_rejects) > 0,
    }
