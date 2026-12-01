"""Trusted knowledge pipeline: Wikipedia API + allowlisted DDG fallback."""

from __future__ import annotations

import dataclasses
import time
from typing import Any

from core.knowledge.adapters.duckduckgo import ADAPTER_ID as DDG_ADAPTER, is_failure_sentinel
from core.knowledge.adapters.wikipedia_api import ADAPTER_ID as WIKI_ADAPTER
from core.knowledge.adapters.wikipedia_api import search_wikipedia
from core.knowledge.bundle_builder import build_empty_bundle, build_trusted_knowledge_bundle
from core.knowledge.discovery import discover_full_with_fallback
from core.knowledge.discovery.types import CandidateUrl
from core.knowledge.ranking.authority import is_allowlisted_url
from core.knowledge.ranking.rerank_calibration import CALIBRATION_TRUSTED_FINANCE
from core.knowledge.ranking.web_gate import (
    TRUSTED_THRESHOLDS,
    drop_search_ads,
    dropped_for_diag,
    gate_rows,
)
from core.knowledge.search_outcome import SearchOutcomeKind, attach_search_outcome
from core.knowledge.types import EvidenceBundle, RetrievalContext, SERVICE_TRUSTED_KNOWLEDGE
from core.retrieval_query_cleanup import strip_request_frames
from core.retrieval_relevance import filter_web_results


# S12 (D19): DuckDuckGo search for @trusted is scoped to the allowlist's main
# zones (``site:wikipedia.org OR site:gov OR site:int OR site:edu <query>``).
# Live, on the 5 trusted fixtures: rows on the allowlist 16/30 unscoped vs
# 30/30 scoped, gate-kept rows 9 vs 12, sufficient 2 vs 4 of the 4 answerable
# fixtures; the fictional case stayed insufficient. A 6-site list (+ gov.uk,
# europa.eu) returned off-topic pages, so it is not used. The Wikipedia
# fallback searches the plain question (S25, V144, D99); the allowlist filter
# below still applies to every row.
#
# S25 (V147, D98): the scope keeps non-US official pages (gov.uk, nhs.uk,
# europa.eu, canada.ca, abs.gov.au) out of DuckDuckGo's rows. On 5 non-US
# cases the scoped gate was sufficient on 2 (both over-claims) and the
# unscoped one on 4. So when the reranker judged the scoped rows and found
# them not sufficient, one unscoped search follows (``_unscoped_fallback``).
TRUSTED_DISCOVERY_SITE_SCOPE: tuple[str, ...] = ("wikipedia.org", "gov", "int", "edu")

# Gate states after which the unscoped search is sent (D98): the reranker
# scored the rows and they are not enough. ``quality_eval`` replays the same.
TRUSTED_FALLBACK_STATES: frozenset[str] = frozenset({"partial", "insufficient", "none"})

# Search outcomes after which a second search is not sent: the provider is
# blocking or failing, and Qube's own backoff would refuse it anyway.
_DEGRADED_SEARCH = frozenset(
    {SearchOutcomeKind.BOT_CHALLENGE, SearchOutcomeKind.EMPTY_PARSE, SearchOutcomeKind.NETWORK_ERROR}
)


@dataclasses.dataclass(frozen=True)
class TrustedSearchPlan:
    """What ``TrustedEvidencePipeline.run`` searches for one turn (plan S25, D92).

    ``tools/capture_knowledge_fixture.py --trusted-arms`` sends the same
    searches, so a capture cannot drift from production's text, depths or scope.
    """

    search_query: str  # the question without its request frame (plan S5)
    semantic_query: str  # what the gate scores against
    budget: int
    wiki_max_results: int  # Wikipedia API rows
    discovery_max_results: int  # DuckDuckGo rows, and the fallback's
    site_scope: tuple[str, ...]  # DuckDuckGo ``site:`` OR list (D19); the unscoped fallback has none (D98)


def trusted_search_plan(ctx: RetrievalContext) -> TrustedSearchPlan:
    """The searches ``run`` sends for ``ctx``."""
    budget = ctx.budget.max_results
    return TrustedSearchPlan(
        search_query=strip_request_frames(ctx.query),
        semantic_query=strip_request_frames(ctx.semantic_query or ctx.query),
        budget=budget,
        wiki_max_results=min(2, budget),
        discovery_max_results=max(5, budget * 2),
        site_scope=TRUSTED_DISCOVERY_SITE_SCOPE,
    )


def _candidate_to_row(candidate: CandidateUrl) -> dict[str, Any]:
    row: dict[str, Any] = {
        "title": candidate.title or "",
        "snippet": candidate.snippet or "",
        "url": candidate.url,
    }
    # Plan S10 (R7): attribute the row to the provider that found it.
    if candidate.source:
        row["_discovery_provider"] = str(candidate.source)
    return row


def _discovery_rows(discovery) -> list[dict[str, Any]]:
    rows = [_candidate_to_row(candidate) for candidate in discovery.candidates]
    if rows:
        return rows
    if discovery.raw_rows:
        return [dict(r) for r in discovery.raw_rows if isinstance(r, dict)]
    return []


def _url_key(row: dict[str, Any] | None) -> str:
    return str((row or {}).get("url") or "").strip().lower()


def _answered_by_primary(discovery) -> bool:
    """True when the scoped search was answered, not blocked, failed or handed to a fallback."""
    outcome = discovery.search_outcome
    if outcome is None:
        return True
    return outcome.kind not in _DEGRADED_SEARCH and not outcome.fallback_from


class TrustedEvidencePipeline:
    """Wiki-first retrieval with gov/edu/wikipedia DDG fallback."""

    @staticmethod
    def _unscoped_fallback(
        ctx: RetrievalContext,
        plan: TrustedSearchPlan,
        gate,
        wiki_copies: list[dict[str, Any]],
        scoped_rows: list[dict[str, Any]],
        wiki_urls: set[str],
        adapter_calls: list[str],
        raw_audit: list[dict[str, Any]],
    ):
        """One unscoped search after a scoped one the reranker found not sufficient (S25, D98).

        Its new allowlisted rows are gated together with the Wikipedia and
        scoped rows. Returns the gate to use (the scoped one when the search
        adds nothing) and a diagnostic without the question or any URL.
        """
        discovery = discover_full_with_fallback(
            plan.search_query,
            max_results=plan.discovery_max_results,
            site_bias=None,
            retrieval_profile=ctx.retrieval_profile,
        )
        rows = _discovery_rows(discovery)
        raw_audit.extend(rows)
        diag: dict[str, Any] = {
            "provider": discovery.provider_id,
            "rows": 0,
            "new_allowlisted": 0,
            "used": False,
        }
        if discovery.search_outcome is not None:
            diag["search_outcome"] = discovery.search_outcome.to_dict()
        if is_failure_sentinel(rows):
            return gate, diag
        diag["rows"] = len(rows)
        provider = discovery.provider_id or DDG_ADAPTER
        if provider not in adapter_calls:
            adapter_calls.append(provider)
        seen = set(wiki_urls) | {_url_key(r) for r in scoped_rows}
        extra, _ads = drop_search_ads(
            [dict(r) for r in rows if is_allowlisted_url(str((r or {}).get("url") or "")) and _url_key(r) not in seen]
        )
        diag["new_allowlisted"] = len(extra)
        if not extra:
            return gate, diag
        merged = gate_rows(
            plan.semantic_query,
            [*wiki_copies, *scoped_rows, *extra],
            budget=plan.budget,
            thresholds=TRUSTED_THRESHOLDS,
            calibration=CALIBRATION_TRUSTED_FINANCE,
        )
        if merged is None:
            return gate, diag
        diag["used"] = True
        return merged, diag

    def run(
        self, ctx: RetrievalContext
    ) -> tuple[EvidenceBundle, dict[str, Any] | None, list[dict[str, Any]]]:
        t0 = time.time()
        query = ctx.query
        # Search and gate on the question, not its request frame (plan S5).
        plan = trusted_search_plan(ctx)
        search_query = plan.search_query
        semantic = plan.semantic_query
        budget = plan.budget
        adapter_calls: list[str] = []
        raw_audit: list[dict[str, Any]] = []
        rejected_count = 0
        rel_diag: dict[str, Any] | None = None

        wiki_rows = search_wikipedia(search_query, max_results=plan.wiki_max_results)
        if wiki_rows:
            adapter_calls.append(WIKI_ADAPTER)
            raw_audit.extend(dict(r) for r in wiki_rows)

        # S7: Wikipedia rows pass the relevance gate like every other row (V13);
        # ``None`` means the reranker cannot run and the legacy path applies.
        wiki_copies = [dict(r) for r in wiki_rows]
        gate = gate_rows(
            semantic,
            wiki_copies,
            budget=budget,
            thresholds=TRUSTED_THRESHOLDS,
            calibration=CALIBRATION_TRUSTED_FINANCE,
        )
        kept: list[dict[str, Any]] = list(gate.kept) if gate is not None else [dict(r) for r in wiki_rows]

        if len(kept) < budget:
            discovery = discover_full_with_fallback(
                search_query,
                max_results=plan.discovery_max_results,
                site_bias=plan.site_scope,
                retrieval_profile=ctx.retrieval_profile,
            )
            ddg_raw = _discovery_rows(discovery)
            raw_audit.extend(ddg_raw)
            wiki_urls = {_url_key(r) for r in wiki_rows if r.get("url")}
            allowlisted: list[dict[str, Any]] = []
            if not is_failure_sentinel(ddg_raw):
                provider = discovery.provider_id or DDG_ADAPTER
                if provider not in adapter_calls:
                    adapter_calls.append(provider)
                # S8: the widened allowlist only where the reranker judges each row.
                allowlisted, _ads = drop_search_ads(
                    [
                        dict(r)
                        for r in ddg_raw
                        if is_allowlisted_url(str((r or {}).get("url") or ""), widened=gate is not None)
                        and str((r or {}).get("url") or "").strip().lower() not in wiki_urls
                    ]
                )
                if allowlisted and gate is not None:
                    merged = gate_rows(
                        semantic,
                        [*wiki_copies, *allowlisted],
                        budget=budget,
                        thresholds=TRUSTED_THRESHOLDS,
                        calibration=CALIBRATION_TRUSTED_FINANCE,
                    )
                    if merged is not None:
                        gate = merged
                        kept = list(gate.kept)
                    else:
                        gate = None
                        kept = [dict(r) for r in wiki_rows]
                if gate is None and any(
                    is_allowlisted_url(str(r.get("url") or ""), widened=False) for r in allowlisted
                ):
                    existing_urls = {
                        str(r.get("url") or "").strip().lower() for r in kept if r.get("url")
                    }
                    legacy_pool = [
                        r
                        for r in allowlisted
                        if str(r.get("url") or "").strip().lower() not in existing_urls
                        and is_allowlisted_url(str(r.get("url") or ""), widened=False)
                    ]
                    filtered, rel_diag = filter_web_results(
                        semantic,
                        legacy_pool,
                        query_vector=ctx.query_vector,
                        embed_text_fn=ctx.embed_fn,
                        use_embedding_gate=True,
                    )
                    rejected_count = len(rel_diag.get("web_relevance_dropped") or [])
                    for row in filtered:
                        if len(kept) >= budget:
                            break
                        kept.append(dict(row))

            fallback_diag: dict[str, Any] | None = None
            if (
                gate is not None
                and gate.sufficiency.state.value in TRUSTED_FALLBACK_STATES
                and _answered_by_primary(discovery)
            ):
                gate, fallback_diag = self._unscoped_fallback(
                    ctx, plan, gate, wiki_copies, allowlisted, wiki_urls, adapter_calls, raw_audit
                )
                kept = list(gate.kept)

            if rel_diag is None:
                rel_diag = {}
            if fallback_diag is not None:
                rel_diag["unscoped_fallback"] = fallback_diag
            rel_diag["discovery_provider"] = discovery.provider_id
            if discovery.discovery_cache_hit:
                rel_diag["discovery_cache_hit"] = True
            if discovery.discovery_pace_wait_ms:
                rel_diag["discovery_pace_wait_ms"] = discovery.discovery_pace_wait_ms
            if discovery.privacy_tier:
                rel_diag["privacy_tier"] = discovery.privacy_tier
            rel_diag = attach_search_outcome(rel_diag, discovery.search_outcome)

        sufficiency, sufficiency_rationale, gate_warnings = "unscored", "", ()
        if gate is not None:
            rel_diag = dict(rel_diag or {})
            rel_diag["rerank"] = dict(gate.diag)
            rel_diag["sufficiency"] = gate.sufficiency.state.value
            if gate.dropped:
                rel_diag["rerank_dropped"] = dropped_for_diag(gate.dropped)
            rejected_count = len(gate.dropped)
            sufficiency = gate.sufficiency.state.value
            sufficiency_rationale = gate.sufficiency.rationale
            gate_warnings = tuple(gate.warnings)

        latency_ms = (time.time() - t0) * 1000

        if not kept:
            bundle = build_empty_bundle(
                query_raw=query,
                query_resolved=search_query,
                latency_ms=latency_ms,
                rejected_count=rejected_count,
                stop_reason="no_evidence",
                knowledge_service=SERVICE_TRUSTED_KNOWLEDGE,
                sufficiency=sufficiency,
                sufficiency_rationale=sufficiency_rationale,
            )
            return bundle, rel_diag, raw_audit

        stop_reason = (
            "sufficient_evidence"
            if len(kept) >= budget
            else "budget_exhausted"
        )
        bundle = build_trusted_knowledge_bundle(
            query_raw=query,
            query_resolved=search_query,
            kept_rows=kept,
            rejected_count=rejected_count,
            latency_ms=latency_ms,
            adapter_calls=tuple(adapter_calls),
            stop_reason=stop_reason,
            sufficiency=sufficiency,
            sufficiency_rationale=sufficiency_rationale,
            extra_warnings=gate_warnings,
        )
        return bundle, rel_diag, raw_audit

        stop_reason = (
            "sufficient_evidence"
            if len(kept) >= budget
            else "budget_exhausted"
        )
        bundle = build_trusted_knowledge_bundle(
            query_raw=query,
            query_resolved=search_query,
            kept_rows=kept,
            rejected_count=rejected_count,
            latency_ms=latency_ms,
            adapter_calls=tuple(adapter_calls),
            stop_reason=stop_reason,
        )
        return bundle, rel_diag, raw_audit
