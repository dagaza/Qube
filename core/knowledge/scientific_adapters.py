"""Scientific service adapter selection policy (discipline routing + user prefs)."""

from __future__ import annotations

from core.knowledge.adapters.arxiv_api import ADAPTER_ID as ARXIV_ID
from core.knowledge.adapters.biorxiv import ADAPTER_ID as BIORXIV_ID
from core.knowledge.adapters.crossref import ADAPTER_ID as CROSSREF_ID
from core.knowledge.adapters.europe_pmc import ADAPTER_ID as EUROPE_PMC_ID
from core.knowledge.adapters.inspire_hep import ADAPTER_ID as INSPIRE_HEP_ID
from core.knowledge.adapters.openalex import ADAPTER_ID as OPENALEX_ID
from core.knowledge.adapters.pubchem import ADAPTER_ID as PUBCHEM_ID
from core.knowledge.adapters.pubmed_eutils import ADAPTER_ID as PUBMED_ID
from core.knowledge.scientific_discipline import (
    SCIENTIFIC_DISCIPLINE_BIOMEDICAL,
    SCIENTIFIC_DISCIPLINE_BIOLOGY,
    SCIENTIFIC_DISCIPLINE_CHEMISTRY,
    SCIENTIFIC_DISCIPLINE_MEDICINE,
    SCIENTIFIC_DISCIPLINE_POLITICAL_SCIENCE,
    SCIENTIFIC_DISCIPLINE_PHYSICS,
    SCIENTIFIC_DISCIPLINE_PSYCHOLOGY,
    SCIENTIFIC_DISCIPLINE_SOCIOLOGY,
    detect_scientific_discipline,
    is_medical_query,
    preferred_adapters_for_discipline,
)

_MEDICAL_ADAPTERS = (PUBMED_ID, OPENALEX_ID, ARXIV_ID)
_BIOLOGY_ADAPTERS = (PUBMED_ID, BIORXIV_ID, OPENALEX_ID)
_CHEMISTRY_ADAPTERS = (PUBCHEM_ID, OPENALEX_ID, PUBMED_ID)
# Crossref is the keyless widening adapter for general and social science
# (plan S8, V8); Semantic Scholar is not, since it returns nothing without a key.
_PSYCHOLOGY_ADAPTERS = (PUBMED_ID, OPENALEX_ID, CROSSREF_ID)
_SOCIAL_SCIENCE_ADAPTERS = (OPENALEX_ID, CROSSREF_ID)
_PHYSICS_ADAPTERS = (ARXIV_ID, INSPIRE_HEP_ID, OPENALEX_ID)
_SCHOLARLY_ADAPTERS = (OPENALEX_ID, CROSSREF_ID, ARXIV_ID)

_PUBMED_ELIGIBLE = frozenset(
    {
        SCIENTIFIC_DISCIPLINE_BIOMEDICAL,
        SCIENTIFIC_DISCIPLINE_BIOLOGY,
        SCIENTIFIC_DISCIPLINE_CHEMISTRY,
        SCIENTIFIC_DISCIPLINE_PSYCHOLOGY,
    }
)

# Plan S53 (D135). OpenAlex and Crossref find nearly every relevant row on S49's
# long and short questions, whatever the discipline, so every route searches
# both, except the biomedical route: there Crossref brought rows on the asked
# facet that name no invented subject, and an abstain case kept them (V205,
# V206). PubMed and OpenAlex are that route's broad indexes.
BROAD_INDEXES: tuple[str, ...] = (OPENALEX_ID, CROSSREF_ID)
_NO_BROAD_INDEXES = frozenset({SCIENTIFIC_DISCIPLINE_BIOMEDICAL, SCIENTIFIC_DISCIPLINE_MEDICINE})
# Europe PMC answered in a median of about 20 s on three capture days, past
# every profile's wait, and its late calls count against its host's circuit
# breaker (V207). No route searches it first; a composer or preset that names
# it still does (``resolve_service_adapters``).
FIRST_SEARCH_EXCLUDED = frozenset({EUROPE_PMC_ID})


def discipline_ordered_adapters(
    enabled: tuple[str, ...],
    *,
    query: str = "",
    medical_query: bool | None = None,
    discipline: str | None = None,
) -> tuple[str, ...]:
    """Order enabled adapters by discipline pack.

    ``discipline`` skips detection and routes as that discipline (plan S49: the
    capture's ``gold_discipline`` arm). Production never passes it.
    """
    if discipline:
        disc = str(discipline)
    else:
        disc = detect_scientific_discipline(query, medical_query=medical_query).discipline
    preferred = preferred_adapters_for_discipline(disc)

    pool = enabled
    if disc not in _PUBMED_ELIGIBLE:
        pool = tuple(aid for aid in enabled if aid != PUBMED_ID)
    return _finish_route(_discipline_route(pool, disc, preferred), pool, disc)


def _discipline_route(
    pool: tuple[str, ...], disc: str, preferred: tuple[str, ...]
) -> tuple[str, ...]:
    ordered = [aid for aid in preferred if aid in pool]
    if ordered:
        return tuple(ordered)

    if disc == SCIENTIFIC_DISCIPLINE_BIOMEDICAL:
        return _fallback_from_enabled(pool, _MEDICAL_ADAPTERS)
    if disc == SCIENTIFIC_DISCIPLINE_BIOLOGY:
        return _fallback_from_enabled(pool, _BIOLOGY_ADAPTERS)
    if disc == SCIENTIFIC_DISCIPLINE_CHEMISTRY:
        return _fallback_from_enabled(pool, _CHEMISTRY_ADAPTERS)
    if disc == SCIENTIFIC_DISCIPLINE_PSYCHOLOGY:
        return _fallback_from_enabled(pool, _PSYCHOLOGY_ADAPTERS)
    if disc in (
        SCIENTIFIC_DISCIPLINE_SOCIOLOGY,
        SCIENTIFIC_DISCIPLINE_POLITICAL_SCIENCE,
    ):
        return _fallback_from_enabled(pool, _SOCIAL_SCIENCE_ADAPTERS)
    if disc == SCIENTIFIC_DISCIPLINE_PHYSICS:
        return _fallback_from_enabled(pool, _PHYSICS_ADAPTERS)
    return _fallback_from_enabled(pool, _SCHOLARLY_ADAPTERS)


def _finish_route(route: tuple[str, ...], pool: tuple[str, ...], disc: str) -> tuple[str, ...]:
    """S53 (D135): the broad indexes added at the end, Europe PMC left out.

    Only enabled sources are added. A route left with no source once Europe PMC
    is out keeps it: the user enabled nothing else.
    """
    out = [aid for aid in route if aid not in FIRST_SEARCH_EXCLUDED] or list(route)
    if disc not in _NO_BROAD_INDEXES:
        out += [aid for aid in BROAD_INDEXES if aid in pool and aid not in out]
    return tuple(out)


def apply_scientific_adapter_policy(
    enabled: tuple[str, ...],
    *,
    query: str = "",
    medical_query: bool | None = None,
) -> tuple[str, ...]:
    """Filter and order user-enabled adapters by discipline.

    Plan S13 removed query-type routing (institutional adapters moved first for
    guideline / statistics / standard / patent / trial-registry wording): the
    A/B changed no kept set with the reranker and lost on the fallback.
    """
    return discipline_ordered_adapters(
        enabled,
        query=query,
        medical_query=medical_query,
    )


# Plan S13: the adapter route each A/B arm would query. ``production`` is
# ``apply_scientific_adapter_policy``; each other arm switches one heuristic off.
ROUTE_PRODUCTION = "production"
ROUTE_NO_DISCIPLINE = "no_discipline_routing"
ROUTE_ARMS: tuple[str, ...] = (ROUTE_PRODUCTION, ROUTE_NO_DISCIPLINE)
# Plan S49: the route of the case's labelled discipline, captured beside the S13
# arms so S53 can replay routing by meaning. Optional, so not in ``ROUTE_ARMS``.
ROUTE_GOLD_DISCIPLINE = "gold_discipline"


def scientific_adapter_routes(
    enabled: tuple[str, ...],
    *,
    query: str,
    gold_discipline: str | None = None,
) -> dict[str, tuple[str, ...]]:
    """Adapter order per S13 arm, for the eval capture.

    ``no_discipline_routing`` routes every query as ``general_science`` (the
    route an undetected query gets today). With ``gold_discipline`` (plan S49),
    ``gold_discipline`` routes the query as that discipline.
    """
    routes = {
        ROUTE_PRODUCTION: apply_scientific_adapter_policy(enabled, query=query),
        ROUTE_NO_DISCIPLINE: discipline_ordered_adapters(enabled, query=""),
    }
    if gold_discipline:
        routes[ROUTE_GOLD_DISCIPLINE] = discipline_ordered_adapters(
            enabled, discipline=gold_discipline
        )
    return routes


def default_scientific_adapters_for_query(
    query: str,
    *,
    composer_adapter_filter: tuple[str, ...] | None = None,
) -> tuple[str, ...]:
    """Legacy default when no user preferences are stored."""
    if composer_adapter_filter:
        return composer_adapter_filter
    match = detect_scientific_discipline(query)
    return preferred_adapters_for_discipline(match.discipline)


def _fallback_from_enabled(
    enabled: tuple[str, ...],
    preferred_order: tuple[str, ...],
) -> tuple[str, ...]:
    ordered = [aid for aid in preferred_order if aid in enabled]
    if ordered:
        return tuple(ordered)
    return enabled
