"""Deterministic query planning for scientific_evidence (Stage 1).

Maps conversational @evidence / @science prompts to adapter-oriented keyword queries.
semantic_query (OpenAlex search, reranker question) keeps the user's phrasing minus
request frames ("Yes, please tell me …", "… for example"; plan S5) — the
scientific-specific prefixes below apply to the keyword query only.

The scientific service spans all scholarly disciplines (medicine, CS, physics,
economics, etc.). Medical entity keyword extraction here is a **medical discipline
helper** only — activated when the biomedical activator matches the query. It is not
the service boundary. Stage 2 adapter routing lives in `scientific_discipline.py`
(Slice 6a); discipline entity packs and RePEc/DBLP adapters remain future work.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from core.knowledge.adapters.query_sanitize import sanitize_api_query
from core.knowledge.entities.activators.biomedical import BIOMEDICAL_ACTIVATOR
from core.knowledge.entities.conditions import extract_condition_entities
from core.knowledge.entities.drug_classes import extract_drug_entities
from core.knowledge.entities.trials import extract_trial_entities
from core.retrieval_query_cleanup import strip_request_frames

_CONVERSATIONAL_PREFIXES: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^summarize(?:\s+key\s+outcomes\s+from)?\s+(?:the\s+)?",
        re.IGNORECASE,
    ),
    re.compile(r"^what\s+does\s+the\s+literature\s+say\s+about\s+", re.IGNORECASE),
    re.compile(r"^what\s+is\s+the\s+evidence\s+for\s+", re.IGNORECASE),
    re.compile(r"^what\s+do\s+studies\s+show\s+(?:about\s+)?", re.IGNORECASE),
    re.compile(r"^tell\s+me\s+about\s+", re.IGNORECASE),
    re.compile(r"^explain\s+", re.IGNORECASE),
    re.compile(r"^describe\s+", re.IGNORECASE),
    re.compile(r"^overview\s+of\s+", re.IGNORECASE),
)

_TRAILING_FILLER = re.compile(
    r"\s+(?:please|thanks|thank\s+you)\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ScientificQueryPlan:
    keyword_query: str
    semantic_query: str
    entity_keywords: tuple[str, ...] = ()


def _strip_conversational_phrasing(text: str) -> str:
    q = _TRAILING_FILLER.sub("", strip_request_frames(text))
    for pattern in _CONVERSATIONAL_PREFIXES:
        q = pattern.sub("", q).strip()
    q = re.sub(r"^\s*(?:the\s+)", "", q, flags=re.IGNORECASE).strip()
    q = re.sub(r"\s+trial\s+(?:for|in)\s+", " ", q, flags=re.IGNORECASE).strip()
    return sanitize_api_query(q)


def _extract_entity_keyword_labels(text: str) -> tuple[str, ...]:
    """Medical discipline keyword labels for PubMed/arXiv — not general entity resolution."""
    if not BIOMEDICAL_ACTIVATOR.matches_query(text):
        return ()
    labels: list[str] = []
    for _eid, label in extract_trial_entities(text):
        labels.append(label)
    for _eid, label in extract_drug_entities(text):
        labels.append(label)
    for _eid, label in extract_condition_entities(text):
        labels.append(label)
    return tuple(dict.fromkeys(part for part in labels if part))


def _build_keyword_query(
    *,
    stripped: str,
    entity_keywords: tuple[str, ...],
    fallback: str,
) -> str:
    if entity_keywords:
        return " ".join(entity_keywords)
    if stripped and len(stripped.split()) >= 2:
        return stripped
    return fallback


def plan_scientific_query(
    query: str,
    *,
    semantic_query: str | None = None,
) -> ScientificQueryPlan:
    """Produce adapter-oriented queries for scientific_evidence retrieval."""
    raw = sanitize_api_query(query)
    semantic = sanitize_api_query(strip_request_frames(semantic_query or query))
    entity_keywords = _extract_entity_keyword_labels(raw)
    stripped = _strip_conversational_phrasing(raw)
    keyword = _build_keyword_query(
        stripped=stripped,
        entity_keywords=entity_keywords,
        fallback=semantic or raw,
    )
    return ScientificQueryPlan(
        keyword_query=keyword,
        semantic_query=semantic,
        entity_keywords=entity_keywords,
    )


def plan_scientific_topic_query(query: str) -> ScientificQueryPlan | None:
    """Plan S50: the question's topic as the sources' query (measured before wiring).

    Every query is the topic (``core.retrieval_question_topic``), except that
    keyword sources keep the entity keywords the biomedical helper finds, which
    already leave the question's shape out. None when there is no topic (no word
    list, or nothing but the question's shape): callers keep today's plan. Not
    used by the pipeline yet; ``tools/capture_knowledge_fixture.py --topic-arm``
    captures it.
    """
    from core.retrieval_question_topic import question_topic

    plan = plan_scientific_query(query, semantic_query=query)
    topic = question_topic(query)
    if topic is None:
        return None
    text = sanitize_api_query(topic.text)
    return ScientificQueryPlan(
        keyword_query=plan.keyword_query if plan.entity_keywords else text,
        semantic_query=text,
        entity_keywords=plan.entity_keywords,
    )


def plan_scientific_second_query(second_query: str) -> ScientificQueryPlan | None:
    """Plan S51 (D130): every source gets the second search's query as built
    (``core.knowledge.field_terms.second_search``), sanitised for the APIs.

    None for an empty query. Not used by the pipeline yet;
    ``tools/capture_knowledge_fixture.py --second-arm`` captures it.
    """
    text = sanitize_api_query(" ".join(str(second_query or "").split()))
    if not text:
        return None
    return ScientificQueryPlan(keyword_query=text, semantic_query=text)


def adapter_query_for(plan: ScientificQueryPlan, adapter_id: str) -> str:
    """Keyword adapters use stripped entity/keyword query; OpenAlex keeps semantic query."""
    if adapter_id in {"pubmed", "arxiv", "biorxiv", "pubchem", "repec", "inspire_hep"}:
        return plan.keyword_query
    return plan.semantic_query
