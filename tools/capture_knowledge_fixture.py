#!/usr/bin/env python3
"""Capture live retrieval candidates into knowledge-quality replay fixtures (Stage S2).

For each corpus case with a ``path`` the tool runs the same adapter / discovery
entry points the production pipeline for that path uses, for up to two query
variants:

* ``production`` — what today's code sends (composer token stripped, then
  ``core.query_resolution_evaluation.build_discourse_resolution`` for multi-turn
  cases, which mirrors ``LLMWorker`` discourse resolution);
* ``standalone`` — the case's gold standalone question (what S5/S6 aim for).

Rows are captured deeper than production uses (``--depth``) and each records
where it came from (``retrieved``: query variant, adapter, rank). The fixture's
``production_depth`` lets the evaluator rebuild the exact production pool, while
the full capture supports recall-widening work (S8).

Fixtures are written **without any scores** and with ``label: null`` so labelling
stays blind to rankers. Existing fixtures are never overwritten without
``--force``; labels from an existing file are carried over for rows that are
still present when ``--keep-labels`` is given.

Usage::

    .venv/bin/python tools/capture_knowledge_fixture.py --case kq_ace_hf_single
    .venv/bin/python tools/capture_knowledge_fixture.py --all-missing
    .venv/bin/python tools/capture_knowledge_fixture.py --from-evidence-cache \\
        ~/.qube/evidence_cache/<key>.json --case kq_ant_resolved
    .venv/bin/python tools/capture_knowledge_fixture.py --add-routes --case sci_sts_scot
    .venv/bin/python tools/capture_knowledge_fixture.py --topic-arm \\
        --corpus eval/retrieval_corpus/v1_evidence_long.json --case <id>
    .venv/bin/python tools/capture_knowledge_fixture.py --second-arm \\
        --corpus eval/retrieval_corpus/v1_evidence_long.json --case <id>
    .venv/bin/python tools/capture_knowledge_fixture.py --second-arm --second-first-pool production \\
        --corpus eval/retrieval_corpus/v1_evidence_long.json --case <id>
    .venv/bin/python tools/capture_knowledge_fixture.py --refresh-routes --refresh-stage S22 \\
        --path scientific_evidence

Scientific captures (plan S13) query the union of the adapter routes each A/B
arm would use (``scientific_adapters.scientific_adapter_routes``) and record
them as ``routes[variant][arm]``. ``--add-routes`` extends an existing fixture
with only the adapters it is missing: existing rows and labels are untouched,
and every new hit is marked ``route_added`` so the first-captured pool stays
the default replay. ``--refresh-routes`` (offline) re-derives the routes after
an adapter-policy change: hits of adapters production stopped querying leave
the default pool (``route_added``); rows and labels are kept.

``--recapture-stage S24`` (live, scientific only) re-captures a fixture's
production pool with production's own searches: the adapters, query wordings
and depth of ``pipeline_scientific.scientific_search_plan``, run through the
production collector under the Balanced deadlines. The first capture stays in
the fixture as the pool before that stage (``quality_eval.active_recapture``)::

    HOME=<scratch> HF_HUB_OFFLINE=1 .venv/bin/python tools/capture_knowledge_fixture.py \\
        --recapture-stage S24 --case sci_bio_microplastics

``--trusted-arms`` (live, trusted only; S25) captures both DuckDuckGo arms of a
``@trusted`` turn into one fixture: ``scoped`` (production's ``site:`` list,
``pipeline_trusted.trusted_search_plan``) and ``unscoped``. The Wikipedia API
rows are searched once for both; each DuckDuckGo hit names its ``arm``, and
``quality_eval.fixture_pool(discovery_arm=…)`` picks one, or ``fallback`` both
in production's order (D98). Searches are at least
``TRUSTED_ARMS_MIN_PAUSE_S`` apart; the run stops at the first failed search,
and the same command resumes it::

    HOME=<scratch> HF_HUB_OFFLINE=1 .venv/bin/python tools/capture_knowledge_fixture.py \\
        --corpus eval/retrieval_corpus/v1_trusted_non_us.json --trusted-arms --path trusted_knowledge

``--web-arms`` (live, general web only; S42) does the same for both query
variants of a general-web case: ``production`` (the question as
``pipeline_general_web`` searches it) and ``standalone``, each its own
DuckDuckGo search, at least ``WEB_ARMS_MIN_PAUSE_S`` apart, stopping at the
first failed search and resuming with the same command. With ``--pages-dir``
it also reads the production pool's pages with production's fetcher and
extractor, right after the production search. The extracted text goes to that
directory, outside the repo; the fixture keeps per-page metadata (D107)::

    HOME=<scratch> HF_HUB_OFFLINE=1 .venv/bin/python tools/capture_knowledge_fixture.py \\
        --corpus eval/retrieval_corpus/v1_web_long.json --web-arms \\
        --pages-dir eval/fixtures/knowledge_quality_web_long/pages --case <id> [--case ...]
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_CORPUS = ROOT / "eval" / "retrieval_corpus" / "v1_knowledge_quality.json"
FULL_TEXT_CAP = 4000
# Pause between calls to the same provider (arXiv asks for ~3 s; DDG throttles).
# Qube's own DDG burst budget is 6 live queries / 10 min (core/knowledge/discovery/
# session_budget.py); web captures must pace under it (>= 100 s) or fall back.
_PROVIDER_PAUSE_S = {"arxiv": 3.2, "duckduckgo": 4.0, "discovery": 110.0}
_last_call: dict[str, float] = {}
# Discovery provider used by the most recent web capture (None for adapter-only paths).
_last_discovery: dict[str, str | None] = {"provider": None, "primary": None}
# Adapter route per S13 arm from the most recent scientific capture.
_last_routes: dict[str, list[str]] = {}
# Adapters not called now (``--defer-adapter``, e.g. a spent daily quota) and
# the ones the most recent scientific capture skipped; ``--add-routes`` fills them.
_DEFERRED: set[str] = set()
_last_deferred: list[str] = []
# Adapters whose host did not answer in the most recent adapter sweep.
_last_failed: list[str] = []
# Plan S49: wall time per adapter call (ms) in the most recent scientific sweep,
# answered or not, so a replay can model production's adapter timeout.
_last_latency: dict[str, float] = {}
# Plan S49: the case's labelled discipline (``gold_route_discipline``), routed as
# its own arm so S53 can replay routing by meaning. Set per case by ``capture_case``.
_case_gold_discipline: list[str] = []
# Plan S49 (V177): read timeouts longer than production's, so a slow host's rows
# are captured and its latency measured instead of recorded as an outage. The
# platform caps every request at ``egress_policy.MAX_USER_TIMEOUT_SEC`` (30 s);
# the capture lifts that cap for these calls only (``_capture_timeout``). On
# 2026-12-07 Crossref and arXiv also timed out at their 10 s default, bioRxiv
# and ChemRxiv (Europe PMC's host) at 12 s, and ChEMBL (the same host) at 20 s.
CAPTURE_TIMEOUT_S: dict[str, float] = {
    "europe_pmc": 60.0,
    "biorxiv": 60.0,
    "chemrxiv": 60.0,
    "chembl": 60.0,
    "crossref": 60.0,
    "arxiv": 60.0,
}
# Plan S49: production's circuit breaker opens a host for 300 s after 3 failures
# within 60 s, in one app session. A capture asks every case back to back, so one
# slow spell would block the cases after it; during a scientific sweep the
# threshold is out of reach, and each call reaches its host as a fresh turn's would.
CAPTURE_CIRCUIT_THRESHOLD = 1_000_000


@contextlib.contextmanager
def _capture_circuit():
    import os

    key = "QUBE_CIRCUIT_FAILURE_THRESHOLD"
    before = os.environ.get(key)
    os.environ[key] = str(CAPTURE_CIRCUIT_THRESHOLD)
    try:
        yield
    finally:
        if before is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = before


def _takes_timeout(fn: Any) -> bool:
    import inspect

    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(p.name == "timeout" or p.kind is inspect.Parameter.VAR_KEYWORD for p in params)


@contextlib.contextmanager
def _capture_timeout(adapter_id: str, fn: Any = None):
    """Keyword arguments for one capture call, with the platform cap lifted if needed.

    Only a search function that takes ``timeout`` gets one.
    """
    from core.knowledge import egress_policy

    timeout = CAPTURE_TIMEOUT_S.get(adapter_id)
    if timeout is None or (fn is not None and not _takes_timeout(fn)):
        yield {}
        return
    cap = egress_policy.MAX_USER_TIMEOUT_SEC
    egress_policy.MAX_USER_TIMEOUT_SEC = max(cap, timeout)
    try:
        yield {"timeout": timeout}
    finally:
        egress_policy.MAX_USER_TIMEOUT_SEC = cap
# Plan S49: key-required adapters left out without a key, as production leaves
# them out (S22, D35), in the most recent scientific capture.
_last_key_skips: list[str] = []


# Outcomes that mean the provider did not really answer (vs. a genuine empty SERP).
_DEGRADED_OUTCOMES = {"bot_challenge", "empty_parse", "network_error"}


def _record_discovery(discovery) -> None:
    """Remember which provider answered and whether the answer was a real SERP.

    A genuine "no results" page (expected for fictional-entity abstain cases)
    is *not* degraded; a fallback provider, a bot challenge, a parse failure or
    Qube's own DuckDuckGo burst limiter tripping is.
    """
    from core.knowledge.discovery.privacy_policy import resolve_discovery_route

    provider = discovery.provider_id or "duckduckgo"
    outcome = discovery.search_outcome
    kind = str(getattr(getattr(outcome, "kind", None), "value", "") or "")
    if kind in _DEGRADED_OUTCOMES:
        provider = f"{provider}:{kind}"
    _last_discovery["provider"] = provider
    _last_discovery["primary"] = resolve_discovery_route().primary_id


def _pace(provider: str) -> None:
    wait = _PROVIDER_PAUSE_S.get(provider, 1.0)
    last = _last_call.get(provider)
    if last is not None:
        remaining = wait - (time.monotonic() - last)
        if remaining > 0:
            time.sleep(remaining)
    _last_call[provider] = time.monotonic()


def _clean_row(row: dict[str, Any], adapter: str) -> dict[str, Any]:
    """Keep content/metadata; drop every private/score key (``_…``) but ``_adapter``."""
    out: dict[str, Any] = {}
    for key, value in row.items():
        if key.startswith("_") and key != "_adapter":
            continue
        out[key] = value
    out["_adapter"] = str(row.get("_adapter") or adapter)
    full = out.get("full_text")
    if isinstance(full, str) and len(full) > FULL_TEXT_CAP:
        out["full_text"] = full[:FULL_TEXT_CAP]
    return out


def _row_key(row: dict[str, Any]) -> str:
    doi = str(row.get("doi") or "").strip().lower()
    if doi:
        return f"doi:{doi}"
    url = str(row.get("url") or "").strip().lower().rstrip("/")
    if url:
        return f"url:{url}"
    return "title:" + " ".join(str(row.get("title") or "").lower().split())


def production_query_for(entry: dict[str, Any]) -> str:
    from core.prompt_history import strip_composer_tokens_from_history
    from core.query_resolution_evaluation import build_discourse_resolution

    raw = str(entry.get("query") or "").strip()
    cleaned = strip_composer_tokens_from_history([{"role": "user", "content": raw}])
    query = str(cleaned[0].get("content") or raw).strip()
    history = list(entry.get("history") or [])
    _, _, resolved = build_discourse_resolution(query, history)
    return (resolved.web_text or query).strip()


# --- per-path capture -------------------------------------------------------


def _scientific_routes(query: str, gold_discipline: str | None = None) -> dict[str, list[str]]:
    """Adapter route per S13 arm; ``production`` is the pipeline's own resolution.

    With ``gold_discipline`` (plan S49) the ``gold_discipline`` arm is added.
    """
    from core.app_settings import get_knowledge_source_preferences
    from core.knowledge.retrieval_profiles import (
        get_profile_spec,
        normalize_profile_id,
        order_adapter_ids,
    )
    from core.knowledge.scientific_adapters import ROUTE_PRODUCTION, scientific_adapter_routes
    from core.knowledge.source_preferences import (
        get_effective_enabled_adapters,
        resolve_service_adapters,
    )
    from core.knowledge.types import SERVICE_SCIENTIFIC_EVIDENCE

    prefs = get_knowledge_source_preferences()
    profile = get_profile_spec(normalize_profile_id("balanced"))
    enabled = get_effective_enabled_adapters(SERVICE_SCIENTIFIC_EVIDENCE, stored_preferences=prefs)
    routes = {
        arm: list(ids)
        for arm, ids in scientific_adapter_routes(
            enabled, query=query, gold_discipline=gold_discipline
        ).items()
    }
    routes[ROUTE_PRODUCTION] = list(
        order_adapter_ids(
            tuple(
                resolve_service_adapters(
                    SERVICE_SCIENTIFIC_EVIDENCE,
                    query=query,
                    composer_adapter_filter=None,
                    stored_preferences=prefs,
                )
            ),
            profile=profile,
        )
    )
    return routes


def _query_scientific_adapters(
    query: str, adapter_ids: list[str], depth: int, plan: Any = None
) -> tuple[dict[str, list[dict]], dict[str, str]]:
    """Rows per adapter. An adapter whose host never answered (timeout, 5xx,
    429, quota; S12 ``failed_sources``) and that returned nothing is left out
    of both maps and listed in ``_last_failed``: an outage is not an empty result.
    ``plan`` overrides the plan built from ``query`` (S50's topic arm).
    """
    from core.knowledge.scientific_query_planner import plan_scientific_query

    plan = plan or plan_scientific_query(query, semantic_query=query)
    results: dict[str, list[dict]] = {}
    adapter_queries: dict[str, str] = {}
    _last_failed.clear()
    _last_latency.clear()
    with _capture_circuit():
        return _sweep_scientific_adapters(plan, adapter_ids, depth, results, adapter_queries)


def _sweep_scientific_adapters(
    plan: Any,
    adapter_ids: list[str],
    depth: int,
    results: dict[str, list[dict]],
    adapter_queries: dict[str, str],
) -> tuple[dict[str, list[dict]], dict[str, str]]:
    from core.knowledge.adapters.registry import get_search_function
    from core.knowledge.http_metrics import (
        begin_turn_http_metrics,
        failed_sources,
        snapshot_turn_http_summary,
    )
    from core.knowledge.scientific_query_planner import adapter_query_for

    for aid in adapter_ids:
        fn = get_search_function(aid)
        if fn is None:
            continue
        q = adapter_query_for(plan, aid)
        _pace(aid)
        begin_turn_http_metrics()
        raised = False
        started = time.monotonic()
        try:
            with _capture_timeout(aid, fn) as extra:
                rows = fn(q, max_results=depth, **extra) or []
        except Exception as exc:  # adapter failures are recorded, not fatal
            print(f"    ! {aid} failed: {exc}", file=sys.stderr)
            rows, raised = [], True
        _last_latency[aid] = round((time.monotonic() - started) * 1000.0, 1)
        failed = failed_sources(snapshot_turn_http_summary())
        if not rows and (raised or failed):
            reason = ", ".join(f"{f['host']}:{f['reason']}" for f in failed) or "raised"
            print(f"    ! {aid}: no answer ({reason}); deferred", file=sys.stderr)
            _last_failed.append(aid)
            continue
        adapter_queries[aid] = q
        results[aid] = [_clean_row(r, aid) for r in rows if isinstance(r, dict)]
    return results, adapter_queries


def _per_adapter_production() -> int:
    from core.knowledge.retrieval_profiles import get_profile_spec, normalize_profile_id

    budget = get_profile_spec(normalize_profile_id("balanced")).budget.max_results
    return max(2, budget)  # pipeline_scientific: per_adapter = max(2, budget)


def _capture_scientific(query: str, depth: int) -> tuple[dict[str, list[dict]], dict[str, int], dict[str, str]]:
    from core.knowledge.adapter_key_gate import split_keyless

    routes = _scientific_routes(query, _case_gold_discipline[0] if _case_gold_discipline else None)
    union = list(dict.fromkeys(aid for ids in routes.values() for aid in ids))
    # Plan S49: production never calls a key-required adapter without its key (D35);
    # calling it here would record a refusal as an outage.
    runnable, skips = split_keyless(union)
    _last_key_skips[:] = [str(s["adapter"]) for s in skips]
    union = list(runnable)
    deferred = [aid for aid in union if aid in _DEFERRED]
    results, adapter_queries = _query_scientific_adapters(
        query, [aid for aid in union if aid not in _DEFERRED], depth
    )
    _last_routes.clear()
    _last_routes.update(routes)
    _last_deferred[:] = [aid for aid in union if aid in set(deferred) | set(_last_failed)]
    per_adapter = _per_adapter_production()
    return results, {aid: per_adapter for aid in results}, adapter_queries


def add_routes(fixture: dict[str, Any], *, depth: int) -> int:
    from core.knowledge.adapter_key_gate import split_keyless

    """Extend a scientific fixture with the adapters its S13 arms need (in place).

    Each variant is re-routed with the query it was captured with. Adapters the
    variant already queried are not called again; existing rows keep their
    labels. Hits are ``route_added`` (kept out of the default pool) except for
    adapters the capture deferred, which join the pool they were deferred from.
    Returns the number of new candidate rows.
    """
    if fixture.get("path") != "scientific_evidence":
        raise SystemExit(f"{fixture.get('id')}: --add-routes is for scientific fixtures only")
    queries = {"production": str(fixture.get("retrieval_query") or fixture.get("query_clean") or "")}
    standalone = str(fixture.get("standalone_question") or "").strip()
    variants_seen = {
        str(h.get("query"))
        for c in fixture.get("candidates") or []
        for h in c.get("retrieved") or []
        if isinstance(h, dict)
    }
    # Plan S49: an arm whose every adapter returned nothing has no hits, but its
    # deferred adapters still need their call.
    standalone_captured = "standalone" in variants_seen or "standalone" in (
        fixture.get("adapter_queries") or {}
    ) or "standalone" in (fixture.get("deferred_adapters") or {})
    if standalone_captured and standalone:
        queries["standalone"] = standalone
    by_key = {_row_key(c): c for c in fixture.get("candidates") or [] if isinstance(c, dict)}
    adapter_queries = fixture.setdefault("adapter_queries", {})
    depths = fixture.setdefault("production_depth", {})
    routes_out = fixture.setdefault("routes", {})
    per_adapter = _per_adapter_production()
    recaptured = _latest_recaptures(fixture)
    added = 0
    for variant, query in queries.items():
        if not query:
            continue
        if variant in recaptured:
            # S24: the pool is the recapture's; its first capture stays as it is.
            print(f"  [{variant}] recaptured at {recaptured[variant]}: first capture left as it is")
            continue
        deferred = set((fixture.get("deferred_adapters") or {}).get(variant) or ())
        stored = (fixture.get("routes") or {}).get(variant)
        # A deferred capture keeps the routes it was captured with.
        routes = stored if deferred and stored else _scientific_routes(
            query, fixture.get("gold_route_discipline") or None
        )
        have = set((adapter_queries.get(variant) or {}).keys())
        union = list(dict.fromkeys(aid for ids in routes.values() for aid in ids))
        missing = [aid for aid in union if aid not in have and aid not in _DEFERRED]
        # Plan S49: as the capture, never call a key-required adapter without its key (D35).
        missing = list(split_keyless(missing)[0])
        print(f"  [{variant}] {query!r}: adding {missing or 'nothing'}")
        results, aq = _query_scientific_adapters(query, missing, depth)
        adapter_queries.setdefault(variant, {}).update(aq)
        if _last_latency:
            # Plan S49: the latest call's wall time replaces an earlier failed one.
            latency_out = fixture.get("adapter_latency_ms") or {}
            latency_out.setdefault(variant, {}).update(_last_latency)
            fixture["adapter_latency_ms"] = latency_out
        # An arm-only adapter that did not answer stays out of the arm; one the
        # capture had deferred stays deferred until it answers.
        still = sorted((deferred - set(results)) | (set(_last_failed) & deferred))
        for adapter, rows in results.items():
            print(f"    {adapter}: {len(rows)} rows")
            depths.setdefault(adapter, per_adapter)
            for rank, row in enumerate(rows):
                key = _row_key(row)
                cand = by_key.get(key)
                if cand is None:
                    cand = dict(row)
                    cand["retrieved"] = []
                    cand["label"] = None
                    by_key[key] = cand
                    fixture["candidates"].append(cand)
                    added += 1
                hit = {"query": variant, "adapter": adapter, "rank": rank}
                if adapter not in deferred or adapter not in routes.get("production", ()):
                    hit["route_added"] = True
                cand.setdefault("retrieved", []).append(hit)
        routes_out[variant] = routes
        if deferred:
            if still:
                fixture["deferred_adapters"][variant] = still
            else:
                fixture["deferred_adapters"].pop(variant, None)
        arm_failed = [aid for aid in _last_failed if aid not in deferred]
        if arm_failed:
            fixture.setdefault("route_failed_adapters", {})[variant] = arm_failed
    if "deferred_adapters" in fixture and not fixture["deferred_adapters"]:
        fixture.pop("deferred_adapters")
    fixture["routes_added_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    return added


TOPIC_VARIANT = "topic"


def add_topic_arm(fixture: dict[str, Any], *, depth: int) -> int:
    """Plan S50 (D128): search the question's topic as a third arm, ``topic`` (in place).

    The topic plan (``scientific_query_planner.plan_scientific_topic_query``) is
    searched over the production wording's routes, every arm, so S53 can replay
    the choice of sources as well. A source that already answered under ``topic``
    is not called again, so the same command fills only the ones that did not
    answer. Hits of sources outside the production route are ``route_added``.
    Existing rows keep their labels; new rows have ``label: null``. Returns the
    number of new candidate rows.
    """
    from core.knowledge.adapter_key_gate import split_keyless
    from core.knowledge.scientific_adapters import ROUTE_PRODUCTION
    from core.knowledge.scientific_query_planner import plan_scientific_topic_query
    from core.retrieval_question_topic import question_topic

    if fixture.get("path") != "scientific_evidence":
        raise SystemExit(f"{fixture.get('id')}: --topic-arm is for scientific fixtures only")
    query = str(fixture.get("retrieval_query") or fixture.get("query_clean") or "").strip()
    plan = plan_scientific_topic_query(query)
    topic = question_topic(query)
    if plan is None or topic is None:
        raise SystemExit(f"{fixture.get('id')}: no topic (is the word list installed?)")
    routes_out = fixture.setdefault("routes", {})
    stored = routes_out.get("production") or {}
    routes = {arm: list(ids) for arm, ids in stored.items()} if ROUTE_PRODUCTION in stored else _scientific_routes(
        query, fixture.get("gold_route_discipline") or None
    )
    union = list(dict.fromkeys(aid for ids in routes.values() for aid in ids))
    runnable, skips = split_keyless(union)
    adapter_queries = fixture.setdefault("adapter_queries", {})
    have = set((adapter_queries.get(TOPIC_VARIANT) or {}).keys())
    missing = [aid for aid in runnable if aid not in have and aid not in _DEFERRED]
    print(f"  [topic] {topic.text!r}: searching {missing or 'nothing'}")
    results, aq = _query_scientific_adapters(query, missing, depth, plan=plan)
    adapter_queries.setdefault(TOPIC_VARIANT, {}).update(aq)
    if _last_latency:
        latency_out = fixture.setdefault("adapter_latency_ms", {})
        latency_out.setdefault(TOPIC_VARIANT, {}).update(_last_latency)
    if skips:
        fixture.setdefault("adapters_skipped_no_key", {})[TOPIC_VARIANT] = [str(x["adapter"]) for x in skips]
    by_key = {_row_key(c): c for c in fixture.get("candidates") or [] if isinstance(c, dict)}
    depths = fixture.setdefault("production_depth", {})
    per_adapter = _per_adapter_production()
    production_route = set(routes.get(ROUTE_PRODUCTION) or ())
    added = 0
    for adapter, rows in results.items():
        print(f"    {adapter}: {len(rows)} rows")
        depths.setdefault(adapter, per_adapter)
        for rank, row in enumerate(rows):
            key = _row_key(row)
            cand = by_key.get(key)
            if cand is None:
                cand = dict(row)
                cand["retrieved"] = []
                cand["label"] = None
                by_key[key] = cand
                fixture["candidates"].append(cand)
                added += 1
            hit = {"query": TOPIC_VARIANT, "adapter": adapter, "rank": rank}
            if adapter not in production_route:
                hit["route_added"] = True
            cand.setdefault("retrieved", []).append(hit)
    routes_out[TOPIC_VARIANT] = routes
    record = fixture.get(TOPIC_VARIANT) or {}
    answered = set(adapter_queries.get(TOPIC_VARIANT) or {})
    fixture[TOPIC_VARIANT] = {
        "query": topic.text,
        "keyword_query": plan.keyword_query,
        "subject": list(topic.subject),
        "facet": list(topic.facet),
        "captured_at": record.get("captured_at") or _utc_now(),
        "unanswered": [aid for aid in runnable if aid not in answered],
    }
    if not fixture[TOPIC_VARIANT]["unanswered"]:
        fixture[TOPIC_VARIANT].pop("unanswered")
    return added


SECOND_VARIANT = "second"
SECOND_PRODUCTION_VARIANT = "second_production"  # D132: the second search drawn from production's first pool
SECOND_FIRST_POOLS = {TOPIC_VARIANT: SECOND_VARIANT, "production": SECOND_PRODUCTION_VARIANT}


def add_second_arm(
    fixture: dict[str, Any], *, depth: int, score_terms: Any = None, first_pool: str = TOPIC_VARIANT
) -> int:
    """Plan S51 (D130): search the second query built from a first pool, as a ``second`` arm (in place).

    The first pool is the topic arm's (D129; arm ``second``) or, with
    ``first_pool="production"``, production's own whole-question pool (D132; arm
    ``second_production``), replayed as the eval replays it
    (``quality_eval.fixture_pool``, widened). The second query
    (``core.knowledge.field_terms.second_search``) is the expanded acronym the
    pool defines, else the field term the reranker scores highest against the
    question, plus the topic's facet words; no term, no search. It is searched
    over the first pool's routes, every arm. Every case with a query is searched,
    whatever its gate state, so the trigger is replayed offline. A re-run keeps
    the recorded query and fills only the sources that did not answer. Existing
    rows keep their labels; new rows have ``label: null``. Returns the number of
    new candidate rows.
    """
    from core.knowledge.adapter_key_gate import split_keyless
    from core.knowledge.field_terms import second_search
    from core.knowledge.quality_eval import fixture_pool
    from core.knowledge.scientific_adapters import ROUTE_PRODUCTION
    from core.knowledge.scientific_query_planner import plan_scientific_second_query

    if fixture.get("path") != "scientific_evidence":
        raise SystemExit(f"{fixture.get('id')}: --second-arm is for scientific fixtures only")
    variant = SECOND_FIRST_POOLS.get(first_pool)
    if variant is None:
        raise SystemExit(f"--second-first-pool must be one of {sorted(SECOND_FIRST_POOLS)}")
    if first_pool == TOPIC_VARIANT and not isinstance(fixture.get(TOPIC_VARIANT), dict):
        raise SystemExit(f"{fixture.get('id')}: no topic arm to build on (run --topic-arm first)")
    query = str(fixture.get("retrieval_query") or fixture.get("query_clean") or "").strip()
    record = fixture.get(variant) or {}
    if record.get("query"):
        built = dict(record)
    else:
        first = fixture_pool(fixture, query_mode=first_pool, pool_mode="widened")
        search = second_search(query, first, score_terms=score_terms)
        if search is None:
            fixture[variant] = {"query": None, "first_pool": first_pool,
                                "captured_at": record.get("captured_at") or _utc_now()}
            print(f"  [{variant}] no second search: no acronym defined and no field term, or no row names the subject")
            return 0
        built = {**search.diag(), "first_pool": first_pool}
    plan = plan_scientific_second_query(str(built["query"]))
    if plan is None:
        raise SystemExit(f"{fixture.get('id')}: empty second query")
    routes_out = fixture.setdefault("routes", {})
    stored = routes_out.get(first_pool) or routes_out.get("production") or {}
    routes = {arm: list(ids) for arm, ids in stored.items()} if ROUTE_PRODUCTION in stored else _scientific_routes(
        query, fixture.get("gold_route_discipline") or None
    )
    union = list(dict.fromkeys(aid for ids in routes.values() for aid in ids))
    runnable, skips = split_keyless(union)
    adapter_queries = fixture.setdefault("adapter_queries", {})
    have = set((adapter_queries.get(variant) or {}).keys())
    missing = [aid for aid in runnable if aid not in have and aid not in _DEFERRED]
    print(f"  [{variant}] {built['query']!r} ({built['source']}): searching {missing or 'nothing'}")
    results, aq = _query_scientific_adapters(query, missing, depth, plan=plan)
    adapter_queries.setdefault(variant, {}).update(aq)
    if _last_latency:
        latency_out = fixture.setdefault("adapter_latency_ms", {})
        latency_out.setdefault(variant, {}).update(_last_latency)
    if skips:
        fixture.setdefault("adapters_skipped_no_key", {})[variant] = [str(x["adapter"]) for x in skips]
    by_key = {_row_key(c): c for c in fixture.get("candidates") or [] if isinstance(c, dict)}
    depths = fixture.setdefault("production_depth", {})
    per_adapter = _per_adapter_production()
    production_route = set(routes.get(ROUTE_PRODUCTION) or ())
    added = 0
    for adapter, rows in results.items():
        print(f"    {adapter}: {len(rows)} rows")
        depths.setdefault(adapter, per_adapter)
        for rank, row in enumerate(rows):
            key = _row_key(row)
            cand = by_key.get(key)
            if cand is None:
                cand = dict(row)
                cand["retrieved"] = []
                cand["label"] = None
                by_key[key] = cand
                fixture["candidates"].append(cand)
                added += 1
            hit = {"query": variant, "adapter": adapter, "rank": rank}
            if adapter not in production_route:
                hit["route_added"] = True
            cand.setdefault("retrieved", []).append(hit)
    routes_out[variant] = routes
    answered = set(adapter_queries.get(variant) or {})
    built["captured_at"] = record.get("captured_at") or _utc_now()
    built["unanswered"] = [aid for aid in runnable if aid not in answered]
    if not built["unanswered"]:
        built.pop("unanswered")
    fixture[variant] = built
    return added


def refresh_routes(fixture: dict[str, Any], *, stage: str | None = None) -> dict[str, int]:
    """Re-derive a scientific fixture's S13 routes with today's policy (in place, offline).

    The default replay pool is the pool first captured. After a routing change
    (S13 removed query-type routing) only the adapters whose production
    membership changed move: a hit of an adapter production no longer queries
    becomes ``route_added``, a hit of an adapter it newly queries rejoins the
    pool. Adapters on both routes keep their hits as captured, so a fixture the
    change does not touch replays exactly as before. Refuses when a new route
    needs an adapter the fixture never captured (run ``--add-routes``) or when a
    capture is still deferred. Returns hit counts.

    ``stage`` (S22, D39) names the refresh: each moved hit records
    ``{"refresh": stage, "moved": "out" | "in"}`` in ``pool_moves``, so a run
    stored before it can rebuild the pool it ranked
    (``quality_eval.route_added_as_of``).
    """
    if fixture.get("path") != "scientific_evidence":
        return {"left_pool": 0, "joined_pool": 0}
    # S24: a recaptured variant's pool is its latest recapture's; the first
    # capture of that variant is a record and stays as it is.
    latest = _latest_recaptures(fixture)
    counts = _refresh_recaptures(fixture, latest, stage=stage)
    if not fixture.get("routes"):
        return counts
    if fixture.get("deferred_adapters"):
        raise SystemExit(f"{fixture.get('id')}: deferred capture; run --add-routes first")
    queries = {
        "production": str(fixture.get("retrieval_query") or fixture.get("query_clean") or ""),
        "standalone": str(fixture.get("standalone_question") or "").strip(),
    }
    captured = fixture.get("adapter_queries") or {}
    failed = fixture.get("route_failed_adapters") or {}
    new_routes: dict[str, dict[str, list[str]]] = {}
    moved: dict[str, tuple[set[str], set[str]]] = {}
    for variant, old in fixture["routes"].items():
        if variant in latest:
            new_routes[variant] = old
            continue
        routes = _scientific_routes(queries[variant])
        have = set(captured.get(variant) or ()) | set(failed.get(variant) or ())
        missing = sorted({a for ids in routes.values() for a in ids} - have)
        if missing:
            raise SystemExit(f"{fixture.get('id')} [{variant}]: {missing} never captured; run --add-routes")
        old_prod, new_prod = set(old.get("production") or ()), set(routes["production"])
        moved[variant] = (old_prod - new_prod, new_prod - old_prod)
        new_routes[variant] = routes
    for cand in fixture.get("candidates") or []:
        for hit in cand.get("retrieved") or []:
            if hit.get("recapture"):
                continue  # refreshed above, with its recapture's route
            dropped, added = moved.get(str(hit.get("query")), (set(), set()))
            adapter = hit.get("adapter")
            if adapter in dropped and not hit.get("route_added"):
                hit["route_added"] = True
                _stamp_move(hit, stage, "out")
                counts["left_pool"] += 1
            elif adapter in added and hit.get("route_added"):
                hit.pop("route_added")
                _stamp_move(hit, stage, "in")
                counts["joined_pool"] += 1
    fixture["routes"] = new_routes
    return counts


def _latest_recaptures(fixture: dict[str, Any]) -> dict[str, str]:
    """variant -> its latest recapture stage (S24)."""
    from core.knowledge.quality_eval import POOL_REFRESHES

    latest: dict[str, str] = {}
    for stage, capture in (fixture.get("recaptures") or {}).items():
        variant = str((capture or {}).get("variant") or "production")
        if variant not in latest or POOL_REFRESHES.index(stage) > POOL_REFRESHES.index(latest[variant]):
            latest[variant] = stage
    return latest


def _refresh_recaptures(fixture: dict[str, Any], latest: dict[str, str], *, stage: str | None) -> dict[str, int]:
    """Re-derive each latest recapture's production route (offline, in place; S24).

    Hits of an adapter production no longer searches leave the pool (stamped
    ``out``, as route refreshes do). An adapter production now searches was
    never searched by the recapture: refused, since only a new recapture can
    fill it.
    """
    from core.knowledge.pipeline_scientific import scientific_search_plan

    counts = {"left_pool": 0, "joined_pool": 0}
    for variant, rstage in latest.items():
        capture = fixture["recaptures"][rstage]
        ctx = scientific_search_context(
            str(fixture.get("query_clean") or ""), fixture.get("history"), _fixture_tool(fixture)
        )
        new_route = list(scientific_search_plan(ctx).adapter_ids)
        old_route = list(capture.get("route") or ())
        added = sorted(set(new_route) - set(old_route))
        if added:
            raise SystemExit(
                f"{fixture.get('id')} [{variant}]: {added} never searched by the {rstage} recapture; "
                "recapture at a new stage"
            )
        dropped = set(old_route) - set(new_route)
        for cand in fixture.get("candidates") or []:
            for hit in cand.get("retrieved") or []:
                if hit.get("query") != variant or hit.get("recapture") != rstage:
                    continue
                if hit.get("adapter") in dropped and not hit.get("route_added"):
                    hit["route_added"] = True
                    _stamp_move(hit, stage, "out")
                    counts["left_pool"] += 1
        capture["route"] = new_route
    return counts


def _stamp_move(hit: dict[str, Any], stage: str | None, moved: str) -> None:
    if stage:
        hit.setdefault("pool_moves", []).append({"refresh": stage, "moved": moved})


# --- live recapture with production's own searches (S24) -------------------

# How long a recapture waits, after the collector's deadline, for searches it
# gave up on, so their rows can be recorded as ``late`` (outside the pool).
_LATE_WAIT_S = 60.0
OPENALEX_HOST = "api.openalex.org"


def scientific_search_context(query: str, history: list[dict[str, Any]] | None = None, tool: str | None = None):
    """The ``RetrievalContext`` the worker builds for an Evidence turn (S24).

    Mirrors ``LLMWorker``: discourse resolution gives the web text (searched
    and scored), the user's wording travels as ``query_raw`` only when it was
    rewritten, the assistant's recent words protect against spelling
    "corrections" (D6), and the budget is the Balanced profile's, as the
    capture profile has always been.
    """
    from core.knowledge.registry import adapter_filter_for_composer_tool, get_knowledge_service
    from core.knowledge.retrieval_profiles import get_profile_spec, normalize_profile_id
    from core.knowledge.spelling import conversation_terms
    from core.knowledge.types import SERVICE_SCIENTIFIC_EVIDENCE, RetrievalContext
    from core.prompt_history import strip_composer_tokens_from_history
    from core.query_resolution_evaluation import build_discourse_resolution

    raw = str(query or "").strip()
    cleaned = strip_composer_tokens_from_history([{"role": "user", "content": raw}])
    turn = str(cleaned[0].get("content") or raw).strip()
    hist = list(history or [])
    _, _, resolved = build_discourse_resolution(turn, hist)
    web_text = (resolved.web_text or turn).strip()
    rewritten = str(resolved.web_rewrite_reason or "none") != "none"
    profile = get_profile_spec(normalize_profile_id("balanced"))
    budget = profile.materialize_budget(get_knowledge_service(SERVICE_SCIENTIFIC_EVIDENCE).default_budget())
    return RetrievalContext(
        query=web_text,
        semantic_query=web_text,
        knowledge_service=SERVICE_SCIENTIFIC_EVIDENCE,
        budget=budget,
        adapter_filter=adapter_filter_for_composer_tool(tool),
        retrieval_profile="balanced",
        query_raw=resolved.raw_text if rewritten else None,
        conversation_terms=conversation_terms(hist),
    )


class _SearchRecorder:
    """Wraps adapter search functions so every search's rows are kept (S24).

    The collector discards the rows of a search it stopped waiting for, as
    production does; the recorder keeps them, so the fixture can hold them
    as ``late`` hits outside the pool.
    """

    def __init__(self, lookup) -> None:
        import threading

        self._lookup = lookup
        self._cond = threading.Condition()
        self.results: dict[tuple[str, str], dict[str, Any]] = {}

    def search_fn_for(self, adapter_id: str):
        fn = self._lookup(adapter_id)
        if fn is None:
            return None

        def recorded(query: str, **kwargs: Any):
            t0 = time.monotonic()
            out: dict[str, Any] = {"rows": []}
            try:
                rows = fn(query, **kwargs)
                out["rows"] = [dict(r) for r in (rows or []) if isinstance(r, dict)]
                return rows
            except Exception as exc:
                out["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
                raise
            finally:
                out["ms"] = round((time.monotonic() - t0) * 1000.0, 1)
                with self._cond:
                    self.results[(adapter_id, query)] = out
                    self._cond.notify_all()

        return recorded

    def wait_for(self, keys: set[tuple[str, str]], timeout_s: float) -> bool:
        with self._cond:
            return self._cond.wait_for(lambda: keys <= set(self.results), timeout=timeout_s)


def recapture_scientific(
    fixture: dict[str, Any],
    *,
    stage: str,
    ctx=None,
    search_fn_for=None,
    late_wait_s: float = _LATE_WAIT_S,
) -> dict[str, int]:
    """Re-capture a scientific fixture's production pool live, as production searches (S24, D80).

    The searches are ``pipeline_scientific.scientific_search_plan``'s tasks
    (production's route, wordings and depth), run through production's
    collector under the Balanced deadlines. The first capture stays in the
    fixture; the new hits carry ``recapture: stage`` and their ``wording``,
    and rows of searches the collector gave up on are kept as ``late``.
    ``fixture["recaptures"][stage]`` records the searches, timings, timeouts,
    errors and the HTTP summary. Rows already in the fixture (same DOI, URL
    or title) keep their candidate and label. Returns counts (in place).
    """
    from core.knowledge.adapter_collection import collect_adapter_rows
    from core.knowledge.adapters.registry import get_search_function
    from core.knowledge.http_metrics import begin_turn_http_metrics, snapshot_turn_http_summary
    from core.knowledge.pipeline_scientific import _COLLECT_MAX_WORKERS, scientific_search_plan
    from core.knowledge.quality_eval import POOL_REFRESHES

    if fixture.get("path") != "scientific_evidence":
        raise SystemExit(f"{fixture.get('id')}: --recapture-stage is for scientific fixtures only")
    if stage not in POOL_REFRESHES:
        raise SystemExit(f"{fixture.get('id')}: recapture stage {stage!r} is not one of {POOL_REFRESHES}")
    if stage in (fixture.get("recaptures") or {}):
        raise SystemExit(f"{fixture.get('id')}: already recaptured at {stage}")
    if ctx is None:
        ctx = scientific_search_context(
            str(fixture.get("query_clean") or ""), fixture.get("history"), _fixture_tool(fixture)
        )
    search = scientific_search_plan(ctx)
    if not search.gate_ready:
        raise SystemExit(
            f"{fixture.get('id')}: the reranker is unavailable, so production would search without its "
            "wording variants; run with the search models in HOME"
        )
    tasks = search.tasks()
    recorder = _SearchRecorder(search_fn_for or get_search_function)
    captured_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    begin_turn_http_metrics()
    result = collect_adapter_rows(
        tasks,
        per_adapter=search.per_adapter,
        adapter_timeout_s=search.profile.adapter_timeout_s,
        deadline_s=search.profile.collection_deadline_s,
        search_fn_for=recorder.search_fn_for,
        max_workers=_COLLECT_MAX_WORKERS,
    )
    query_of = {(t.adapter_id, t.variant): t.query for t in tasks}
    late = {(t["adapter"], t["variant"]) for t in result.timeouts}
    started = {(t["adapter"], query_of[(t["adapter"], t["variant"])]) for t in result.timings}
    started |= {
        (t["adapter"], query_of[(t["adapter"], t["variant"])]) for t in result.timeouts if t.get("started")
    }
    finished = recorder.wait_for(started, late_wait_s)
    http_summary = snapshot_turn_http_summary()

    by_key = {_row_key(c): c for c in fixture.get("candidates") or [] if isinstance(c, dict)}
    depths = fixture.setdefault("production_depth", {})
    task_log: list[dict[str, Any]] = []
    counts = {"tasks": len(tasks), "hits": 0, "late_hits": 0, "new_candidates": 0}
    for task in tasks:
        rec = recorder.results.get((task.adapter_id, task.query))
        is_late = (task.adapter_id, task.variant) in late
        entry: dict[str, Any] = {"adapter": task.adapter_id, "variant": task.variant, "query": task.query}
        if rec is None:
            entry["started"] = False
        else:
            entry.update(ms=rec["ms"], rows=len(rec["rows"]))
            if rec.get("error"):
                entry["error"] = rec["error"]
        if is_late:
            entry["late"] = True
        task_log.append(entry)
        if rec is None:
            continue
        depths.setdefault(task.adapter_id, search.per_adapter)
        for rank, row in enumerate(rec["rows"]):
            clean = _clean_row(row, task.adapter_id)
            key = _row_key(clean)
            cand = by_key.get(key)
            if cand is None:
                cand = dict(clean)
                cand["retrieved"] = []
                cand["label"] = None
                by_key[key] = cand
                fixture["candidates"].append(cand)
                counts["new_candidates"] += 1
            hit: dict[str, Any] = {
                "query": "production",
                "adapter": task.adapter_id,
                "rank": rank,
                "recapture": stage,
                "wording": task.variant,
            }
            if is_late:
                hit["late"] = True
                counts["late_hits"] += 1
            cand.setdefault("retrieved", []).append(hit)
            counts["hits"] += 1
    fixture.setdefault("recaptures", {})[stage] = {
        "variant": "production",
        "captured_at": captured_at,
        "capture_profile": "balanced",
        "query": ctx.semantic_query,
        "route": list(search.adapter_ids),
        "adapter_skips": [dict(s) for s in search.adapter_skips],
        "per_adapter": search.per_adapter,
        "spelling_corrections": list(search.spelling_diag),
        "tasks": task_log,
        "adapter_timeouts": list(result.timeouts),
        "adapter_errors": list(result.errors),
        "late_searches_finished": bool(finished),
        "http_summary": http_summary,
    }
    return counts


def _fixture_tool(fixture: dict[str, Any]) -> str | None:
    raw = str(fixture.get("query_raw") or "")
    if raw.startswith("@[tool:") and "]" in raw:
        return raw[len("@[tool:") : raw.index("]")]
    return None


def openalex_429s(fixture: dict[str, Any], stage: str) -> int:
    """429 answers from OpenAlex during the fixture's recapture at ``stage``."""
    capture = (fixture.get("recaptures") or {}).get(stage) or {}
    host = ((capture.get("http_summary") or {}).get("by_host") or {}).get(OPENALEX_HOST) or {}
    return int(host.get("429") or 0)


def _discovery_rows(discovery) -> list[dict[str, Any]]:
    rows = [
        {"title": c.title or "", "snippet": c.snippet or "", "url": c.url}
        for c in discovery.candidates
    ]
    if not rows and discovery.raw_rows:
        rows = [dict(r) for r in discovery.raw_rows if isinstance(r, dict)]
    return rows


def _capture_general_web(query: str, depth: int):
    from core.knowledge.adapters.duckduckgo import is_failure_sentinel
    from core.knowledge.discovery import discover_full
    from core.knowledge.retrieval_profiles import get_profile_spec

    profile = get_profile_spec("balanced")
    # pipeline_general_web._discovery_max_results
    prod = min(max(profile.budget.max_results, profile.fetch_url_count * 2, 3), 8)
    _pace("discovery")
    discovery = discover_full(query, max_results=max(depth, prod), retrieval_profile="balanced")
    _record_discovery(discovery)
    rows = _discovery_rows(discovery)
    if is_failure_sentinel(rows):
        print(f"    ! discovery failure sentinel for {query!r}", file=sys.stderr)
        rows = []
    provider = discovery.provider_id or "duckduckgo"
    return {provider: [_clean_row(r, provider) for r in rows]}, {provider: prod}, {provider: query}


def _capture_trusted(query: str, depth: int):
    from core.knowledge.adapters.duckduckgo import is_failure_sentinel
    from core.knowledge.adapters.wikipedia_api import ADAPTER_ID as WIKI, search_wikipedia
    from core.knowledge.discovery import discover_full_with_fallback
    from core.knowledge.retrieval_profiles import get_profile_spec

    budget = get_profile_spec("balanced").budget.max_results
    _pace(WIKI)
    wiki = search_wikipedia(query, max_results=max(2, min(depth, 4))) or []
    _pace("discovery")
    discovery = discover_full_with_fallback(
        query, max_results=max(depth, 5, budget * 2), retrieval_profile="balanced"
    )
    _record_discovery(discovery)
    serp = _discovery_rows(discovery)
    if is_failure_sentinel(serp):
        print(f"    ! discovery failure sentinel for {query!r}", file=sys.stderr)
        serp = []
    provider = discovery.provider_id or "duckduckgo"
    results = {
        WIKI: [_clean_row(r, WIKI) for r in wiki if isinstance(r, dict)],
        provider: [_clean_row(r, provider) for r in serp],
    }
    depths = {WIKI: min(2, budget), provider: max(5, budget * 2)}  # pipeline_trusted
    return results, depths, {WIKI: query, provider: query}


# --- S25: both DuckDuckGo arms of a trusted turn ------------------------------

# Seconds between two DuckDuckGo searches of a ``--trusted-arms`` run, at least
# (V27: the S12 live check was challenged about 2 min after a search).
TRUSTED_ARMS_MIN_PAUSE_S = 300.0
# Qube's DuckDuckGo bot backoff (``discovery/backoff.py``). It lives in memory,
# so the tool keeps it across runs from the fixtures' recorded searches.
TRUSTED_ARMS_BLOCK_WAIT_S = 1800.0


def trusted_search_context(query: str, history: list[dict[str, Any]] | None = None):
    """The ``RetrievalContext`` the worker builds for a ``@trusted`` turn (S25).

    As ``scientific_search_context``: discourse resolution gives the web text,
    and the budget is the Balanced profile's.
    """
    from core.knowledge.registry import get_knowledge_service
    from core.knowledge.retrieval_profiles import get_profile_spec, normalize_profile_id
    from core.knowledge.types import SERVICE_TRUSTED_KNOWLEDGE, RetrievalContext
    from core.prompt_history import strip_composer_tokens_from_history
    from core.query_resolution_evaluation import build_discourse_resolution

    raw = str(query or "").strip()
    cleaned = strip_composer_tokens_from_history([{"role": "user", "content": raw}])
    turn = str(cleaned[0].get("content") or raw).strip()
    _, _, resolved = build_discourse_resolution(turn, list(history or []))
    web_text = (resolved.web_text or turn).strip()
    profile = get_profile_spec(normalize_profile_id("balanced"))
    budget = profile.materialize_budget(get_knowledge_service(SERVICE_TRUSTED_KNOWLEDGE).default_budget())
    return RetrievalContext(
        query=web_text,
        semantic_query=web_text,
        knowledge_service=SERVICE_TRUSTED_KNOWLEDGE,
        budget=budget,
        retrieval_profile="balanced",
    )


def _utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _utc_epoch(stamp: str) -> float:
    import calendar

    return float(calendar.timegm(time.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ")))


def trusted_arm_order(index: int) -> tuple[str, ...]:
    """Arm order of the ``index``-th selected case: alternating, scoped first on even cases."""
    from core.knowledge.quality_eval import DISCOVERY_ARMS

    return DISCOVERY_ARMS if index % 2 == 0 else tuple(reversed(DISCOVERY_ARMS))


def new_trusted_arms_fixture(entry: dict[str, Any], plan) -> dict[str, Any]:
    """A two-arm fixture with the Wikipedia API rows and no DuckDuckGo search yet.

    Wikipedia is searched once for both arms (production searches it before
    DuckDuckGo, whatever the scope), at the depth the Wikipedia discovery
    fallback asks for, so the rows are also what that fallback returns: it
    searches the question too (V144, D99). Production keeps
    ``plan.wiki_max_results`` of them. The replay's default is production's
    order, scoped and then the unscoped fallback (``TRUSTED_FALLBACK_ARM``, D98).
    """
    from core.knowledge.adapters.duckduckgo import ADAPTER_ID as DDG
    from core.knowledge.adapters.wikipedia_api import ADAPTER_ID as WIKI, search_wikipedia
    from core.knowledge.quality_eval import TRUSTED_FALLBACK_ARM

    _pace(WIKI)
    searched_at = _utc_now()
    wiki = [r for r in (search_wikipedia(plan.search_query, max_results=plan.discovery_max_results) or [])
            if isinstance(r, dict)]
    candidates: list[dict[str, Any]] = []
    for rank, row in enumerate(wiki):
        cand = _clean_row(row, WIKI)
        cand["retrieved"] = [{"query": "production", "adapter": WIKI, "rank": rank}]
        cand["label"] = None
        candidates.append(cand)
    raw = str(entry.get("query") or "").strip()
    tool = str(entry.get("tool") or "").strip()
    standalone = str(entry.get("standalone_question") or "").strip()
    return {
        "schema_version": 2,
        "id": entry["id"],
        "path": "trusted_knowledge",
        "category": entry.get("category") or "uncategorized",
        "description": entry.get("notes") or "",
        "query_raw": f"@[tool:{tool}] {raw}" if tool and not raw.startswith("@[") else raw,
        "query_clean": raw,
        "retrieval_query": plan.search_query,
        "standalone_question": standalone or None,
        "gold_subject": entry.get("gold_subject"),
        "gold_facet": entry.get("gold_facet"),
        "budget": plan.budget,
        "history": list(entry.get("history") or []),
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "capture_profile": "balanced",
        "production_depth": {WIKI: plan.wiki_max_results, DDG: plan.discovery_max_results},
        "adapter_queries": {"production": {WIKI: plan.search_query, DDG: plan.search_query}},
        "wikipedia_search": {"searched_at": searched_at, "rows": len(wiki),
                             "max_results": plan.discovery_max_results},
        "default_arm": TRUSTED_FALLBACK_ARM,
        "discovery_arms": {},
        "discovery_attempts": [],
        "candidates": candidates,
    }


def _search_attempt(
    discovery,
    rows: list[dict[str, Any]],
    *,
    arm: str,
    searched_at: str,
    search_text: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The ``discovery_attempts`` record of one live DuckDuckGo search (S25, S42).

    ``ok`` only for a real DuckDuckGo results page: a block, a parse failure or a
    fallback to another provider is a failed search.
    """
    from core.knowledge.adapters.duckduckgo import ADAPTER_ID as DDG, is_failure_sentinel

    # An empty page is a real answer here (``kind`` says whether it was a
    # block); only rows carrying a failure text are a failed search.
    sentinel = bool(rows) and is_failure_sentinel(rows)
    outcome = discovery.search_outcome
    kind = str(getattr(getattr(outcome, "kind", None), "value", "") or "")
    provider = discovery.provider_id or DDG
    ok = provider == DDG and kind not in _DEGRADED_OUTCOMES and not sentinel
    # After a fallback, the outcome is the fallback's; DuckDuckGo's own (the
    # block S26 counts) is its ``primary_outcome``.
    ddg = dict(getattr(outcome, "primary_outcome", None) or {}) if provider != DDG else {}
    return {
        "arm": arm,
        "searched_at": searched_at,
        "search_text": search_text,
        **(extra or {}),
        "provider": provider,
        "outcome": ddg.get("kind") or kind or None,
        "http_status": ddg.get("http_status") if ddg else getattr(outcome, "http_status", None),
        "block_cause": ddg.get("block_cause") if ddg else getattr(outcome, "block_cause", None),
        "signals": list((ddg.get("bot_challenge_signals") if ddg else
                         getattr(outcome, "bot_challenge_signals", ())) or ()),
        "rows": 0 if sentinel else len(rows),
        "pace_wait_ms": int(discovery.discovery_pace_wait_ms or 0),
        "cache_hit": bool(discovery.discovery_cache_hit),
        "ok": ok,
    }


def capture_trusted_arm(fixture: dict[str, Any], plan, arm: str, *, depth: int) -> dict[str, Any]:
    """One live DuckDuckGo search of ``arm`` (S25, D92), recorded in ``fixture``.

    ``scoped`` sends production's ``site:`` list, ``unscoped`` the plain text,
    each through production's discovery entry point. Every search goes into
    ``discovery_attempts`` with its UTC time and outcome (S26 reads them). Only
    a real DuckDuckGo results page adds hits and fills ``discovery_arms[arm]``;
    a block, a parse failure or a fallback to another provider does neither.
    Returns the attempt record (``ok`` says which).
    """
    from core.knowledge.discovery import discover_full_with_fallback
    from core.knowledge.discovery.duckduckgo import format_site_bias_query

    scope = tuple(plan.site_scope) if arm == "scoped" else ()
    sent, _target = format_site_bias_query(plan.search_query, scope or None)
    _pace("discovery")
    searched_at = _utc_now()
    discovery = discover_full_with_fallback(
        plan.search_query,
        max_results=max(depth, plan.discovery_max_results),
        site_bias=scope or None,
        retrieval_profile="balanced",
    )
    _record_discovery(discovery)
    rows = _discovery_rows(discovery)
    record = _search_attempt(
        discovery, rows, arm=arm, searched_at=searched_at, search_text=sent,
        extra={"site_scope": list(scope)},
    )
    fixture.setdefault("discovery_attempts", []).append(record)
    if not record["ok"]:
        return record
    provider = record["provider"]
    by_key = {_row_key(c): c for c in fixture.get("candidates") or []}
    for rank, row in enumerate(rows):
        cleaned = _clean_row(row, provider)
        key = _row_key(cleaned)
        cand = by_key.get(key)
        if cand is None:
            cand = dict(cleaned)
            cand["retrieved"] = []
            cand["label"] = None
            fixture["candidates"].append(cand)
            by_key[key] = cand
        cand["retrieved"].append({"query": "production", "adapter": provider, "rank": rank, "arm": arm})
    fixture["discovery_arms"][arm] = {k: v for k, v in record.items() if k not in ("arm", "ok")}
    fixture["discovery_provider"] = {"production": provider}
    return record


def trusted_arms_wait(fixtures: list[dict[str, Any]], *, pause: float, now: float) -> tuple[float, str | None]:
    """Seconds to wait before the next DuckDuckGo search, from the recorded ones.

    ``(seconds, None)`` after a clean search: the pause since the latest. After
    a failed one, ``(seconds, reason)``: the tool stops instead of waiting out
    the 30-minute backoff.
    """
    attempts = [a for fx in fixtures for a in fx.get("discovery_attempts") or [] if a.get("searched_at")]
    if not attempts:
        return 0.0, None
    failed = [a for a in attempts if not a.get("ok")]
    if failed:
        last_failed = max(failed, key=lambda a: _utc_epoch(a["searched_at"]))
        wait = _utc_epoch(last_failed["searched_at"]) + TRUSTED_ARMS_BLOCK_WAIT_S - now
        if wait > 0:
            return wait, (f"a search at {last_failed['searched_at']} ({last_failed.get('arm')} arm) failed "
                          f"({last_failed.get('outcome')}, {last_failed.get('block_cause')})")
    latest = max(_utc_epoch(a["searched_at"]) for a in attempts)
    return max(0.0, latest + pause - now), None


def _recorded_trusted_fixtures(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The two-arm fixtures on disk for ``entries`` (their recorded searches pace the next)."""
    found = []
    for entry in entries:
        path = ROOT / str(entry.get("fixture") or "")
        if entry.get("path") == "trusted_knowledge" and entry.get("fixture") and path.is_file():
            fixture = json.loads(path.read_text(encoding="utf-8"))
            if "discovery_arms" in fixture:
                found.append(fixture)
    return found


def run_trusted_arms(
    entries: list[dict[str, Any]],
    *,
    depth: int,
    pause: float,
    force: bool,
    corpus_entries: list[dict[str, Any]] | None = None,
) -> int:
    """``--trusted-arms``: capture or resume both arms of each trusted case (S25, D92).

    Each case's arms run back to back, in alternating order, so a block leaves
    complete pairs. The fixture is written after every search, so a run that
    stops resumes at the missing arm. Stops (exit 3) at the first failed search.
    The first search waits ``pause`` after the latest one any two-arm fixture of
    the corpus (``corpus_entries``) records, and none runs within the backoff
    after a failed one.
    """
    from core.knowledge.pipeline_trusted import trusted_search_plan
    from core.knowledge.quality_eval import DISCOVERY_ARMS

    work: list[tuple[dict[str, Any], Path, dict[str, Any] | None]] = []
    for entry in entries:
        out = ROOT / str(entry.get("fixture") or f"eval/fixtures/knowledge_quality/{entry['id']}.json")
        if entry.get("path") != "trusted_knowledge":
            print(f"skip {entry['id']}: not a trusted case", file=sys.stderr)
            continue
        existing = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else None
        if existing is not None and "discovery_arms" not in existing and not force:
            print(f"skip {entry['id']}: {out.name} is a one-arm fixture (use --force to replace it)",
                  file=sys.stderr)
            continue
        if existing is not None and "discovery_arms" not in existing:
            existing = None
        work.append((entry, out, existing))
    if not work:
        print("nothing to capture", file=sys.stderr)
        return 2

    _PROVIDER_PAUSE_S["discovery"] = pause
    recorded = _recorded_trusted_fixtures(corpus_entries if corpus_entries is not None else entries)
    wait, reason = trusted_arms_wait(recorded, pause=pause, now=time.time())
    if reason is not None:
        print(f"not searching: {reason}; Qube's backoff ends in {wait:.0f} s", file=sys.stderr)
        return 3
    if wait > 0:
        print(f"waiting {wait:.0f} s since the last recorded search")
        time.sleep(wait)

    for index, (entry, out, fixture) in enumerate(work):
        ctx = trusted_search_context(str(entry.get("query") or ""), entry.get("history"))
        plan = trusted_search_plan(ctx)
        missing = [a for a in trusted_arm_order(index) if a not in ((fixture or {}).get("discovery_arms") or {})]
        if not missing:
            print(f"{entry['id']}: both arms captured")
            continue
        if fixture is None:
            fixture = new_trusted_arms_fixture(entry, plan)
            print(f"capture {entry['id']}: wikipedia_api {fixture['wikipedia_search']['rows']} rows")
        out.parent.mkdir(parents=True, exist_ok=True)
        for arm in missing:
            record = capture_trusted_arm(fixture, plan, arm, depth=depth)
            out.write_text(json.dumps(fixture, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"  {record['searched_at']} {entry['id']} [{arm}] {record['provider']} "
                  f"outcome={record['outcome']} http={record['http_status']} "
                  f"rows={record['rows']} block={record['block_cause']}")
            if not record["ok"]:
                print(f"  search failed; stopping. Wait out Qube's {TRUSTED_ARMS_BLOCK_WAIT_S:.0f} s backoff, "
                      "then re-run the same command to resume", file=sys.stderr)
                return 3
        shown = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
        print(f"  wrote {shown}: arms {sorted(fixture['discovery_arms'])}, "
              f"{len(fixture['candidates'])} candidates")
        if set(fixture["discovery_arms"]) != set(DISCOVERY_ARMS):
            return 3
    return 0


# --- S42: general-web arms and the production pool's pages --------------------

# Plan S42 (D106): DuckDuckGo searches at least 600 s apart. S25's second search,
# 300 s after its first, was challenged; nine at 600 s were answered (V145, D96).
WEB_ARMS_MIN_PAUSE_S = 600.0


def web_arm_order(index: int) -> tuple[str, ...]:
    """Arm order of the ``index``-th selected case: alternating, production first on even cases."""
    from core.knowledge.quality_eval import WEB_ARMS

    return WEB_ARMS if index % 2 == 0 else tuple(reversed(WEB_ARMS))


def web_search_text(entry: dict[str, Any], arm: str) -> str:
    """What one arm sends to DuckDuckGo.

    ``production`` is what ``pipeline_general_web`` searches: the turn after
    discourse resolution, with its request frames stripped (S5). The older
    ``capture_case`` sends the resolved turn unstripped. ``standalone`` is the
    case's gold question.
    """
    if arm == "standalone":
        return str(entry.get("standalone_question") or "").strip()
    from core.retrieval_query_cleanup import strip_request_frames

    return strip_request_frames(production_query_for(entry))


def new_web_arms_fixture(entry: dict[str, Any]) -> dict[str, Any]:
    """A general-web fixture with no search yet (S42, D106).

    ``production_depth`` is the pipeline's depth without the reranker gate,
    as ``_capture_general_web`` records it; the replay widens it to
    ``GATED_WEB_POOL`` (S8).
    """
    from core.knowledge.adapters.duckduckgo import ADAPTER_ID as DDG
    from core.knowledge.retrieval_profiles import get_profile_spec

    profile = get_profile_spec("balanced")
    prod = min(max(profile.budget.max_results, profile.fetch_url_count * 2, 3), 8)
    raw = str(entry.get("query") or "").strip()
    tool = str(entry.get("tool") or "").strip()
    standalone = str(entry.get("standalone_question") or "").strip()
    return {
        "schema_version": 2,
        "id": entry["id"],
        "path": "general_web",
        "category": entry.get("category") or "uncategorized",
        "description": entry.get("notes") or "",
        "query_raw": f"@[tool:{tool}] {raw}" if tool and not raw.startswith("@[") else raw,
        "query_clean": raw,
        "retrieval_query": web_search_text(entry, "production"),
        "standalone_question": standalone or None,
        "gold_subject": entry.get("gold_subject"),
        "gold_facet": entry.get("gold_facet"),
        "budget": 3,
        "history": list(entry.get("history") or []),
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "capture_profile": "balanced",
        "production_depth": {DDG: prod},
        "adapter_queries": {},
        "discovery_provider": {},
        "web_arms": {},
        "discovery_attempts": [],
        "candidates": [],
    }


def capture_web_arm(fixture: dict[str, Any], arm: str, text: str, *, depth: int) -> dict[str, Any]:
    """One live DuckDuckGo search of ``arm`` through production's entry point (S42).

    Every search goes into ``discovery_attempts``. Only a real DuckDuckGo
    results page adds hits (``query`` is the arm, as in older web fixtures) and
    fills ``web_arms[arm]``. Returns the attempt record.
    """
    from core.knowledge.discovery import discover_full
    from core.knowledge.pipeline_general_web import GATED_WEB_POOL

    _pace("discovery")
    searched_at = _utc_now()
    discovery = discover_full(text, max_results=max(depth, GATED_WEB_POOL), retrieval_profile="balanced")
    _record_discovery(discovery)
    rows = _discovery_rows(discovery)
    record = _search_attempt(discovery, rows, arm=arm, searched_at=searched_at, search_text=text)
    fixture.setdefault("discovery_attempts", []).append(record)
    if not record["ok"]:
        return record
    provider = record["provider"]
    by_key = {_row_key(c): c for c in fixture.get("candidates") or []}
    for rank, row in enumerate(rows):
        cleaned = _clean_row(row, provider)
        key = _row_key(cleaned)
        cand = by_key.get(key)
        if cand is None:
            cand = dict(cleaned)
            cand["retrieved"] = []
            cand["label"] = None
            fixture["candidates"].append(cand)
            by_key[key] = cand
        cand["retrieved"].append({"query": arm, "adapter": provider, "rank": rank})
    fixture["web_arms"][arm] = {k: v for k, v in record.items() if k not in ("arm", "ok")}
    fixture.setdefault("adapter_queries", {})[arm] = {provider: text}
    fixture.setdefault("discovery_provider", {})[arm] = provider
    return record


def page_document_record(document) -> dict[str, Any]:
    """What S45's replay needs of an extracted page (S42, D107).

    Section chunking reads only ``sections``; the evidence objects add the
    title, URL, date and extractor metadata. Tables and images are not read.
    """
    meta = document.metadata
    structured = document.structured_data or {}
    return {
        "url": document.url,
        "title": document.title,
        "author": document.author,
        "date": document.date,
        "sections": [
            {
                "heading": s.heading,
                "level": s.level,
                "text": s.text,
                "list_items": list(s.list_items),
                "char_offset": s.char_offset,
            }
            for s in document.sections
        ],
        "metadata": None if meta is None else {
            "extractor_name": meta.extractor_name,
            "extractor_version": meta.extractor_version,
            "extractor_confidence": meta.extractor_confidence,
            "fetch_tier": meta.fetch_tier,
            "page_count": meta.page_count,
            "language": meta.language,
        },
        "structured_data_type": str(structured.get("type") or "").strip() or None,
    }


def page_document_from_record(record: dict[str, Any]):
    """The ``Document`` a stored page record stands for (inverse of ``page_document_record``)."""
    from core.knowledge.document.types import Document, DocumentMetadata, DocumentSection

    meta = record.get("metadata")
    structured = {"type": record["structured_data_type"]} if record.get("structured_data_type") else {}
    return Document(
        url=record["url"],
        title=record.get("title"),
        author=record.get("author"),
        date=record.get("date"),
        sections=[
            DocumentSection(
                heading=s.get("heading"),
                level=int(s.get("level") or 0),
                text=s.get("text") or "",
                list_items=tuple(s.get("list_items") or ()),
                char_offset=int(s.get("char_offset") or 0),
            )
            for s in record.get("sections") or []
        ],
        structured_data=structured,
        metadata=None if not meta else DocumentMetadata(**meta),
    )


def _page_text_sha256(record: dict[str, Any] | None) -> str | None:
    if record is None:
        return None
    import hashlib

    return hashlib.sha256(json.dumps(record, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def production_pool_rows(fixture: dict[str, Any]) -> list[tuple[int, dict[str, Any]]]:
    """``(rank, candidate)`` of the production arm's gated pool, ads dropped, in SERP order.

    The ``GATED_WEB_POOL`` rows production gates (S8). S45 reads near misses in
    score order, which the wording decides, so every row's page is captured (D107).
    """
    from core.knowledge.adapters.duckduckgo import ADAPTER_ID as DDG
    from core.knowledge.pipeline_general_web import GATED_WEB_POOL
    from core.knowledge.ranking.web_gate import drop_search_ads

    ranked = sorted(
        (
            (int(hit["rank"]), cand)
            for cand in fixture.get("candidates") or []
            for hit in cand.get("retrieved") or []
            if hit.get("query") == "production" and hit.get("adapter") == DDG
            and int(hit.get("rank", GATED_WEB_POOL)) < GATED_WEB_POOL
        ),
        key=lambda t: t[0],
    )
    kept, _ads = drop_search_ads([cand for _rank, cand in ranked])
    kept_ids = {id(c) for c in kept}
    return [(rank, cand) for rank, cand in ranked if id(cand) in kept_ids]


def capture_web_pages(fixture: dict[str, Any], *, pages_dir: Path) -> dict[str, Any]:
    """Read the production pool's pages as production would (S42, D107).

    Each page goes through ``fetch_url`` and ``extract_document`` under Balanced's
    budget (``pipeline_general_web._fetch_and_extract``'s egress policy, byte cap
    and timeout). The whole extracted document goes to ``<pages_dir>/<id>.json``,
    which stays out of the repo; the fixture keeps per-page metadata only: the
    fetch outcome, sizes, section count and the stored record's SHA-256.
    """
    from core.knowledge.egress_policy import DEFAULT_MAX_RESPONSE_BYTES_USER, EgressPolicy
    from core.knowledge.extractors.registry import extract_document
    from core.knowledge.fetch.engine import fetch_url
    from core.knowledge.retrieval_profiles import get_profile_spec

    budget = get_profile_spec("balanced").budget
    max_bytes = budget.max_fetch_bytes or DEFAULT_MAX_RESPONSE_BYTES_USER
    timeout = min(10.0, (budget.max_latency_ms or 8000) / 1000.0)
    egress = EgressPolicy(max_response_bytes=max_bytes)
    captured_at = _utc_now()
    stored: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    for rank, cand in production_pool_rows(fixture):
        url = str(cand.get("url") or "").strip()
        started = time.monotonic()
        result = fetch_url(url, egress_policy=egress, max_fetch_bytes=max_bytes, timeout=timeout)
        failure = getattr(result.failure_reason, "value", result.failure_reason)
        error_type = None
        record = None
        if result.success and result.html:
            try:
                record = page_document_record(extract_document(result.html, result.final_url or url))
            except Exception as exc:  # as production: an unreadable page is one failed page
                error_type = type(exc).__name__
                failure = ("extractor_unavailable" if "trafilatura is not installed" in str(exc).lower()
                           else "extract_failed")
        elif not failure:
            failure = "no_html"
        text_chars = sum(len(s["text"] or "") for s in record["sections"]) if record else 0
        if record is not None and not text_chars:
            failure = "empty_extract"
        ms = round((time.monotonic() - started) * 1000.0, 1)
        meta = (record or {}).get("metadata") or {}
        rows.append({
            "rank": rank,
            "url": url,
            "final_url": result.final_url,
            "ok": record is not None and text_chars > 0,
            "failure_reason": None if record is not None and text_chars > 0 else failure,
            "error_type": error_type,
            "status_code": result.status_code,
            "tier": result.fetch_tier,
            "total_bytes": result.total_bytes,
            "ms": ms,
            "extractor": meta.get("extractor_name"),
            "extractor_version": meta.get("extractor_version"),
            "sections": len(record["sections"]) if record else 0,
            "text_chars": text_chars,
            "text_sha256": _page_text_sha256(record),
        })
        stored.append({"rank": rank, "url": url, "document": record})
    pages_dir.mkdir(parents=True, exist_ok=True)
    store = pages_dir / f"{fixture['id']}.json"
    store.write_text(
        json.dumps(
            {"schema_version": 1, "id": fixture["id"], "arm": "production", "captured_at": captured_at,
             "pages": stored},
            indent=1, ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )
    fixture["pages"] = {
        "store": store.name,
        "arm": "production",
        "captured_at": captured_at,
        "profile": "balanced",
        "max_fetch_bytes": max_bytes,
        "timeout_s": timeout,
        "rows": rows,
    }
    return fixture["pages"]


def _recorded_web_fixtures(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The ``--web-arms`` fixtures on disk for ``entries`` (their recorded searches pace the next)."""
    found = []
    for entry in entries:
        path = ROOT / str(entry.get("fixture") or "")
        if entry.get("path") == "general_web" and entry.get("fixture") and path.is_file():
            fixture = json.loads(path.read_text(encoding="utf-8"))
            if "web_arms" in fixture:
                found.append(fixture)
    return found


def run_web_arms(
    entries: list[dict[str, Any]],
    *,
    depth: int,
    pause: float,
    force: bool,
    corpus_entries: list[dict[str, Any]] | None = None,
    pages_dir: Path | None = None,
) -> int:
    """``--web-arms``: capture or resume both arms of each general-web case (S42, D106).

    As ``--trusted-arms``: each case's arms run back to back, in alternating
    order; the fixture is written after every search, so a run that stops
    resumes at the missing arm; the run stops (exit 3) at the first failed
    search; the first search waits ``pause`` after the latest one the corpus's
    fixtures record, and none runs within Qube's backoff after a failed one.
    With ``pages_dir`` the production pool's pages are read right after the
    production search (or on resume, if they are missing).
    """
    work: list[tuple[dict[str, Any], Path, dict[str, Any] | None]] = []
    for entry in entries:
        out = ROOT / str(entry.get("fixture") or f"eval/fixtures/knowledge_quality/{entry['id']}.json")
        if entry.get("path") != "general_web":
            print(f"skip {entry['id']}: not a general-web case", file=sys.stderr)
            continue
        existing = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else None
        if existing is not None and "web_arms" not in existing and not force:
            print(f"skip {entry['id']}: {out.name} was not captured with --web-arms (use --force to replace it)",
                  file=sys.stderr)
            continue
        if existing is not None and "web_arms" not in existing:
            existing = None
        work.append((entry, out, existing))
    if not work:
        print("nothing to capture", file=sys.stderr)
        return 2

    _PROVIDER_PAUSE_S["discovery"] = pause
    recorded = _recorded_web_fixtures(corpus_entries if corpus_entries is not None else entries)
    wait, reason = trusted_arms_wait(recorded, pause=pause, now=time.time())
    if reason is not None:
        print(f"not searching: {reason}; Qube's backoff ends in {wait:.0f} s", file=sys.stderr)
        return 3
    if wait > 0:
        print(f"waiting {wait:.0f} s since the last recorded search")
        time.sleep(wait)

    def write(out: Path, fixture: dict[str, Any]) -> None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(fixture, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def read_pages(out: Path, fixture: dict[str, Any]) -> None:
        pages = capture_web_pages(fixture, pages_dir=pages_dir)
        write(out, fixture)
        ok = sum(1 for r in pages["rows"] if r["ok"])
        failed = sorted({str(r["failure_reason"]) for r in pages["rows"] if not r["ok"]})
        print(f"  pages: {ok}/{len(pages['rows'])} read"
              + (f", failed: {', '.join(failed)}" if failed else ""))

    for index, (entry, out, fixture) in enumerate(work):
        if fixture is None:
            fixture = new_web_arms_fixture(entry)
        missing = [a for a in web_arm_order(index) if a not in fixture["web_arms"]]
        pages_missing = pages_dir is not None and "pages" not in fixture
        if not missing and not pages_missing:
            print(f"{entry['id']}: both arms captured")
            continue
        print(f"capture {entry['id']}")
        for arm in missing:
            record = capture_web_arm(fixture, arm, web_search_text(entry, arm), depth=depth)
            write(out, fixture)
            print(f"  {record['searched_at']} {entry['id']} [{arm}] {record['provider']} "
                  f"outcome={record['outcome']} http={record['http_status']} "
                  f"rows={record['rows']} block={record['block_cause']}")
            if not record["ok"]:
                print(f"  search failed; stopping. Wait out Qube's {TRUSTED_ARMS_BLOCK_WAIT_S:.0f} s backoff, "
                      "then re-run the same command to resume", file=sys.stderr)
                return 3
            if arm == "production" and pages_missing:
                read_pages(out, fixture)
                pages_missing = False
        if pages_missing and "production" in fixture["web_arms"]:
            read_pages(out, fixture)
        shown = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
        print(f"  wrote {shown}: arms {sorted(fixture['web_arms'])}, {len(fixture['candidates'])} candidates")
    return 0


def _capture_finance(query: str, depth: int):
    from core.app_settings import get_knowledge_source_preferences
    from core.knowledge.finance_query_planner import plan_finance_query
    from core.knowledge.pipeline_finance import _fetch_finance_rows
    from core.knowledge.retrieval_profiles import get_profile_spec
    from core.knowledge.source_preferences import resolve_service_adapters
    from core.knowledge.types import SERVICE_FINANCE_KNOWLEDGE

    budget = get_profile_spec("balanced").budget.max_results
    plan = plan_finance_query(query, semantic_query=query)
    adapter_ids = resolve_service_adapters(
        SERVICE_FINANCE_KNOWLEDGE,
        query=query,
        composer_adapter_filter=None,
        stored_preferences=get_knowledge_source_preferences(),
    )
    results: dict[str, list[dict]] = {}
    for aid in adapter_ids:
        _pace(aid)
        _, rows = _fetch_finance_rows(
            adapter_ids=(aid,),
            search_query=plan.search_query,
            form_filter=plan.form_types,
            max_results=depth,
        )
        results[aid] = [_clean_row(r, aid) for r in rows if isinstance(r, dict)]
    prod = max(2, max(3, budget))  # pipeline_finance: per_adapter = max(2, max(3, budget))
    return results, {aid: prod for aid in results}, {aid: plan.search_query for aid in results}


_CAPTURERS = {
    "scientific_evidence": _capture_scientific,
    "general_web": _capture_general_web,
    "trusted_knowledge": _capture_trusted,
    "finance_knowledge": _capture_finance,
}


def capture_case(entry: dict[str, Any], *, depth: int) -> dict[str, Any]:
    path = str(entry.get("path") or "").strip()
    capturer = _CAPTURERS.get(path)
    if capturer is None:
        raise SystemExit(f"{entry.get('id')}: no capturer for path {path!r}")

    variants = {"production": production_query_for(entry)}
    standalone = str(entry.get("standalone_question") or "").strip()
    if standalone and standalone.lower() != variants["production"].lower():
        variants["standalone"] = standalone

    candidates: dict[str, dict[str, Any]] = {}
    production_depth: dict[str, int] = {}
    adapter_queries: dict[str, dict[str, str]] = {}
    discovery_provider: dict[str, str] = {}
    routes: dict[str, dict[str, list[str]]] = {}
    deferred_adapters: dict[str, list[str]] = {}
    adapter_latency_ms: dict[str, dict[str, float]] = {}
    key_skips: dict[str, list[str]] = {}
    degraded: list[str] = []
    _case_gold_discipline[:] = [str(entry["gold_route_discipline"])] if entry.get("gold_route_discipline") else []
    for variant, query in variants.items():
        print(f"  [{variant}] {query!r}")
        _last_discovery.update(provider=None, primary=None)
        _last_routes.clear()
        _last_deferred.clear()
        _last_latency.clear()
        _last_key_skips.clear()
        results, depths, aq = capturer(query, depth)
        if _last_latency:
            adapter_latency_ms[variant] = dict(_last_latency)
        if _last_key_skips:
            key_skips[variant] = list(_last_key_skips)
        if _last_routes:
            routes[variant] = {arm: list(ids) for arm, ids in _last_routes.items()}
        if _last_deferred:
            deferred_adapters[variant] = list(_last_deferred)
            print(f"    deferred: {_last_deferred}")
        if _last_discovery["provider"]:
            discovery_provider[variant] = _last_discovery["provider"]
            if _last_discovery["provider"] != _last_discovery["primary"]:
                degraded.append(variant)
                print(
                    f"    ! discovery degraded: {_last_discovery['primary']} -> "
                    f"{_last_discovery['provider']}",
                    file=sys.stderr,
                )
        production_depth.update(depths)
        adapter_queries[variant] = aq
        for adapter, rows in results.items():
            print(f"    {adapter}: {len(rows)} rows")
            for rank, row in enumerate(rows):
                key = _row_key(row)
                cand = candidates.get(key)
                if cand is None:
                    cand = dict(row)
                    cand["retrieved"] = []
                    cand["label"] = None
                    candidates[key] = cand
                hit = {"query": variant, "adapter": adapter, "rank": rank}
                production_route = (routes.get(variant) or {}).get("production")
                if production_route is not None and adapter not in production_route:
                    # Queried only for a non-production S13 arm: not in the default pool.
                    hit["route_added"] = True
                cand["retrieved"].append(hit)

    raw = str(entry.get("query") or "").strip()
    tool = str(entry.get("tool") or "").strip()
    fixture = {
        "schema_version": 2,
        "id": entry["id"],
        "path": path,
        "category": entry.get("category") or "uncategorized",
        "description": entry.get("notes") or "",
        "query_raw": f"@[tool:{tool}] {raw}" if tool and not raw.startswith("@[") else raw,
        "query_clean": raw,
        "retrieval_query": variants["production"],
        "standalone_question": standalone or None,
        "gold_subject": entry.get("gold_subject"),
        "gold_facet": entry.get("gold_facet"),
        "budget": 3,
        "history": list(entry.get("history") or []),
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "capture_profile": "balanced",
        "production_depth": production_depth,
        "adapter_queries": adapter_queries,
        "discovery_provider": discovery_provider or None,
        # Variants whose web discovery fell back from the primary provider
        # (e.g. DuckDuckGo bot challenge -> Wikipedia). Such captures do not
        # represent the production pool and must be re-captured (V15).
        "capture_degraded": degraded or None,
        # S13: adapter route per A/B arm (scientific captures only).
        "routes": routes or None,
        "deferred_adapters": deferred_adapters or None,
        # Plan S49: per-adapter wall time, and the case's labelled discipline.
        "adapter_latency_ms": adapter_latency_ms or None,
        "adapters_skipped_no_key": key_skips or None,
        "gold_route_discipline": _case_gold_discipline[0] if _case_gold_discipline else None,
        "candidates": list(candidates.values()),
    }
    _case_gold_discipline.clear()
    return {k: v for k, v in fixture.items() if v is not None}


def import_evidence_cache(entry: dict[str, Any], cache_file: Path) -> dict[str, Any]:
    """Build a fixture from rows the app cached (``~/.qube/evidence_cache``)."""
    data = json.loads(cache_file.read_text(encoding="utf-8"))
    rows = data.get("rows") if isinstance(data, dict) else data
    candidates: dict[str, dict[str, Any]] = {}
    for rank, row in enumerate(rows or []):
        if not isinstance(row, dict):
            continue
        cand = _clean_row(row, str(row.get("_adapter") or "unknown"))
        cand["retrieved"] = [{"query": "production", "adapter": cand["_adapter"], "rank": rank}]
        cand["label"] = None
        candidates.setdefault(_row_key(cand), cand)
    raw = str(entry.get("query") or "").strip()
    return {
        "schema_version": 2,
        "id": entry["id"],
        "path": entry.get("path") or "scientific_evidence",
        "category": entry.get("category") or "uncategorized",
        "description": (entry.get("notes") or "") + f" Imported from evidence cache {cache_file.name}.",
        "query_raw": raw,
        "query_clean": raw,
        "retrieval_query": raw,
        "standalone_question": entry.get("standalone_question"),
        "budget": 3,
        "history": list(entry.get("history") or []),
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "candidates": list(candidates.values()),
    }


def _carry_labels(new: dict[str, Any], old_path: Path) -> int:
    old = json.loads(old_path.read_text(encoding="utf-8"))
    labels = {
        _row_key(c): (c.get("label"), c.get("label_source"), c.get("synthetic"))
        for c in old.get("candidates") or []
        if isinstance(c, dict)
    }
    carried = 0
    for cand in new["candidates"]:
        hit = labels.get(_row_key(cand))
        if hit and hit[0]:
            cand["label"], cand["label_source"] = hit[0], hit[1]
            carried += 1
    return carried


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--case", action="append", default=[], help="Corpus case id (repeatable)")
    parser.add_argument("--all-missing", action="store_true", help="Capture every case whose fixture file is missing")
    parser.add_argument("--depth", type=int, default=8, help="Rows per adapter/provider to capture")
    parser.add_argument("--from-evidence-cache", type=Path, default=None)
    parser.add_argument("--force", action="store_true", help="Overwrite existing fixture files")
    parser.add_argument("--keep-labels", action="store_true", help="Carry labels over from the existing file")
    parser.add_argument(
        "--discovery-pause", type=float, default=_PROVIDER_PAUSE_S["discovery"],
        help="Seconds between web discovery requests (be gentle with DuckDuckGo)",
    )
    parser.add_argument("--path", action="append", default=[], help="Only cases on this path (repeatable)")
    parser.add_argument(
        "--defer-adapter", action="append", default=[],
        help="Do not call this adapter now (e.g. a spent daily quota); --add-routes fills it later",
    )
    parser.add_argument(
        "--add-routes", action="store_true",
        help="Extend existing scientific fixtures with the adapters their S13 A/B arms need",
    )
    parser.add_argument(
        "--topic-arm", action="store_true",
        help="Live, scientific only (plan S50): search each fixture's question topic as a third arm, "
        "'topic'; a re-run fills only the sources that did not answer",
    )
    parser.add_argument(
        "--second-arm", action="store_true",
        help="Live, scientific only (plan S51, D130): search the second query built from each "
        "fixture's topic pool (expanded acronym or field term, plus the topic's facet words) as "
        "arm 'second'; needs the reranker; a re-run fills only the sources that did not answer",
    )
    parser.add_argument(
        "--second-first-pool", choices=("topic", "production"), default="topic",
        help="With --second-arm: the first pool the second query is drawn from; 'production' "
        "(D132) uses the whole question's pool and writes arm 'second_production'",
    )
    parser.add_argument(
        "--refresh-routes", action="store_true",
        help="Offline: re-derive scientific fixtures' routes after an adapter-policy change",
    )
    parser.add_argument(
        "--refresh-stage", default=None,
        help="With --refresh-routes: the plan stage of the refresh, stamped on every hit it "
        "moves (one of quality_eval.POOL_REFRESHES; S22, D39)",
    )
    parser.add_argument(
        "--recapture-stage", default=None,
        help="Live: re-capture scientific fixtures' production pools with production's own searches "
        "(route, wordings, depth, deadlines), kept beside the first capture under this plan stage "
        "(one of quality_eval.POOL_REFRESHES; S24). Stops at the first OpenAlex 429",
    )
    parser.add_argument(
        "--recapture-pause", type=float, default=10.0,
        help="Seconds between recaptured cases, so each starts with every host idle, as one turn "
        "would (production spaces arXiv requests 3.5 s apart; a queued request counts against "
        "the adapter timeout)",
    )
    parser.add_argument(
        "--trusted-arms", action="store_true",
        help="Live: capture both DuckDuckGo arms of trusted cases, scoped (production's site: list) "
        "and unscoped, into one fixture; resumes a fixture with one arm missing (S25). "
        f"Searches at least {TRUSTED_ARMS_MIN_PAUSE_S:.0f} s apart; stops at the first failed search",
    )
    parser.add_argument(
        "--web-arms", action="store_true",
        help="Live: capture both query variants of general-web cases as separate DuckDuckGo searches, "
        "resuming a fixture with one missing (S42). "
        f"Searches at least {WEB_ARMS_MIN_PAUSE_S:.0f} s apart; stops at the first failed search",
    )
    parser.add_argument(
        "--pages-dir", type=Path, default=None,
        help="With --web-arms: read the production pool's pages into this directory (kept out of the repo; "
        "the fixture records per-page metadata only; S42, D107)",
    )
    parser.add_argument(
        "--redo-degraded", action="store_true",
        help="Select web/trusted cases whose fixture is missing, degraded, or predates provider tracking",
    )
    args = parser.parse_args()
    _PROVIDER_PAUSE_S["discovery"] = max(0.0, args.discovery_pause)
    _DEFERRED.update(a.strip().lower() for a in args.defer_adapter if a.strip())

    corpus = json.loads(args.corpus.read_text(encoding="utf-8"))
    entries = {e["id"]: e for e in corpus.get("queries") or [] if e.get("id")}
    selected = [entries[c] for c in args.case if c in entries]
    missing_ids = [c for c in args.case if c not in entries]
    if missing_ids:
        print(f"unknown case ids: {missing_ids}", file=sys.stderr)
        return 2
    if args.all_missing:
        selected += [
            e for e in entries.values()
            if e.get("fixture") and e.get("path") and not (ROOT / e["fixture"]).exists()
            and e not in selected
        ]
    if args.redo_degraded:
        args.force = True
        for e in entries.values():
            if e.get("path") not in ("general_web", "trusted_knowledge") or e in selected:
                continue
            fx_path = ROOT / str(e.get("fixture") or "")
            if not fx_path.is_file():
                selected.append(e)
                continue
            fx = json.loads(fx_path.read_text(encoding="utf-8"))
            if fx.get("capture_degraded") or not fx.get("discovery_provider"):
                selected.append(e)
    if args.path:
        if not selected:  # --path alone selects every case on those paths
            selected = list(entries.values())
        selected = [e for e in selected if e.get("path") in set(args.path)]
    if not selected:
        print("nothing to capture", file=sys.stderr)
        return 2

    if args.pages_dir is not None and not args.web_arms:
        parser.error("--pages-dir needs --web-arms")
    if args.web_arms:
        return run_web_arms(
            selected,
            depth=args.depth,
            pause=max(args.discovery_pause, WEB_ARMS_MIN_PAUSE_S),
            force=args.force,
            corpus_entries=list(entries.values()),
            pages_dir=args.pages_dir.resolve() if args.pages_dir is not None else None,
        )

    if args.trusted_arms:
        return run_trusted_arms(
            selected,
            depth=args.depth,
            pause=max(args.discovery_pause, TRUSTED_ARMS_MIN_PAUSE_S),
            force=args.force,
            corpus_entries=list(entries.values()),
        )

    if args.recapture_stage is not None:
        from core.knowledge.quality_eval import POOL_REFRESHES

        if args.recapture_stage not in POOL_REFRESHES:
            parser.error(
                f"--recapture-stage must be one of {POOL_REFRESHES} "
                "(add a new stage to quality_eval.POOL_REFRESHES first)"
            )
        first = True
        for entry in selected:
            out = ROOT / str(entry.get("fixture") or "")
            if entry.get("path") != "scientific_evidence" or not out.is_file():
                print(f"skip {entry['id']}: not a captured scientific fixture", file=sys.stderr)
                continue
            if not first:
                time.sleep(max(0.0, args.recapture_pause))
            first = False
            fixture = json.loads(out.read_text(encoding="utf-8"))
            ctx = scientific_search_context(
                str(entry.get("query") or fixture.get("query_clean") or ""),
                entry.get("history") or fixture.get("history"),
                entry.get("tool") or _fixture_tool(fixture),
            )
            print(f"recapture {entry['id']} at {args.recapture_stage}: {ctx.semantic_query!r}")
            counts = recapture_scientific(fixture, stage=args.recapture_stage, ctx=ctx)
            capture = fixture["recaptures"][args.recapture_stage]
            for task in capture["tasks"]:
                flags = " late" if task.get("late") else ""
                flags += " not started" if task.get("started") is False else ""
                flags += f" error={task['error']}" if task.get("error") else ""
                print(f"    {task['adapter']} [{task['variant']}]: {task.get('rows', 0)} rows, "
                      f"{task.get('ms', 0):.0f} ms{flags}")
            blocked = openalex_429s(fixture, args.recapture_stage)
            if blocked:
                # Nothing is written: a pool OpenAlex refused is not production's pool.
                print(f"  OpenAlex answered 429 ({blocked}x); stopping without writing "
                      f"{entry['id']}", file=sys.stderr)
                return 3
            out.write_text(json.dumps(fixture, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"  wrote {out.relative_to(ROOT)}: {counts['hits']} hits ({counts['late_hits']} late), "
                  f"{counts['new_candidates']} new candidates")
        return 0

    if args.refresh_routes:
        from core.knowledge.quality_eval import POOL_REFRESHES

        if args.refresh_stage not in POOL_REFRESHES:
            parser.error(
                f"--refresh-routes needs --refresh-stage, one of {POOL_REFRESHES} "
                "(add a new stage to quality_eval.POOL_REFRESHES first)"
            )
        for entry in selected:
            out = ROOT / str(entry.get("fixture") or "")
            if entry.get("path") != "scientific_evidence" or not out.is_file():
                continue
            fixture = json.loads(out.read_text(encoding="utf-8"))
            before = json.dumps(fixture, sort_keys=True)
            counts = refresh_routes(fixture, stage=args.refresh_stage)
            if json.dumps(fixture, sort_keys=True) == before:
                continue
            out.write_text(json.dumps(fixture, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"refreshed {entry['id']}: {counts['left_pool']} hits left the default pool, "
                  f"{counts['joined_pool']} joined")
        return 0

    if args.topic_arm:
        for entry in selected:
            out = ROOT / str(entry.get("fixture") or "")
            if entry.get("path") != "scientific_evidence" or not out.is_file():
                print(f"skip {entry['id']}: not a captured scientific fixture", file=sys.stderr)
                continue
            fixture = json.loads(out.read_text(encoding="utf-8"))
            if fixture.get("history"):
                print(f"skip {entry['id']}: a follow-up (rewritten before search, S6)", file=sys.stderr)
                continue
            print(f"topic arm {entry['id']}")
            added = add_topic_arm(fixture, depth=args.depth)
            out.write_text(json.dumps(fixture, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            left = (fixture.get(TOPIC_VARIANT) or {}).get("unanswered")
            print(f"  wrote {out.relative_to(ROOT)} (+{added} candidates)" + (f"; unanswered {left}" if left else ""))
        return 0

    if args.second_arm:
        from core.knowledge.ranking import rerank

        reason = rerank.unavailable_reason()
        if reason is not None:
            raise SystemExit(f"--second-arm ranks field terms with the reranker, which is unavailable ({reason})")
        for entry in selected:
            out = ROOT / str(entry.get("fixture") or "")
            if entry.get("path") != "scientific_evidence" or not out.is_file():
                print(f"skip {entry['id']}: not a captured scientific fixture", file=sys.stderr)
                continue
            fixture = json.loads(out.read_text(encoding="utf-8"))
            if fixture.get("history"):
                print(f"skip {entry['id']}: a follow-up (rewritten before search, S6)", file=sys.stderr)
                continue
            print(f"second arm {entry['id']} (first pool: {args.second_first_pool})")
            added = add_second_arm(fixture, depth=args.depth, first_pool=args.second_first_pool)
            out.write_text(json.dumps(fixture, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            left = (fixture.get(SECOND_FIRST_POOLS[args.second_first_pool]) or {}).get("unanswered")
            print(f"  wrote {out.relative_to(ROOT)} (+{added} candidates)" + (f"; unanswered {left}" if left else ""))
        return 0

    if args.add_routes:
        for entry in selected:
            out = ROOT / str(entry.get("fixture") or "")
            if not out.is_file():
                print(f"skip {entry['id']}: no fixture to extend", file=sys.stderr)
                continue
            fixture = json.loads(out.read_text(encoding="utf-8"))
            print(f"add routes {entry['id']}")
            added = add_routes(fixture, depth=args.depth)
            out.write_text(json.dumps(fixture, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"  wrote {out.relative_to(ROOT)} (+{added} candidates)")
        return 0

    for entry in selected:
        out = ROOT / str(entry.get("fixture") or f"eval/fixtures/knowledge_quality/{entry['id']}.json")
        if out.exists() and not (args.force or args.keep_labels):
            print(f"skip {entry['id']}: {out.name} exists (use --force)")
            continue
        print(f"capture {entry['id']} ({entry.get('path')})")
        if args.from_evidence_cache:
            fixture = import_evidence_cache(entry, args.from_evidence_cache.expanduser())
        else:
            fixture = capture_case(entry, depth=args.depth)
        if out.exists() and args.keep_labels:
            print(f"  carried {_carry_labels(fixture, out)} labels")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(fixture, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"  wrote {out.relative_to(ROOT)} ({len(fixture['candidates'])} candidates)")
        if fixture.get("capture_degraded"):
            # Stop instead of hammering a provider that is challenging us; the
            # degraded fixture fails validation until it is re-captured.
            print("  discovery degraded — stopping; re-run later with --force", file=sys.stderr)
            return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
