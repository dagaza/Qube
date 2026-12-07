"""The field's own words for a work, as its source labels it (plan S49, V176).

OpenAlex tags every work, in every discipline, with keywords and topics; Europe PMC
returns author keywords and MeSH headings. Adapters keep them on the row as
``subject_terms`` so Phase 9 (S51) can learn a field's vocabulary from the first
results instead of from a list per discipline (D125). Nothing reads the field
before S51: evidence objects copy named row fields only.
"""

from __future__ import annotations

from typing import Any, Iterable

SUBJECT_TERMS_KEY = "subject_terms"
MAX_SUBJECT_TERMS = 16


def unique_terms(values: Iterable[Any], *, limit: int = MAX_SUBJECT_TERMS) -> tuple[str, ...]:
    """Non-empty strings, whitespace collapsed, first spelling of each kept, in order."""
    out: list[str] = []
    seen: set[str] = set()
    for value in values:
        if not isinstance(value, str):
            continue
        term = " ".join(value.split())
        key = term.casefold()
        if not term or key in seen:
            continue
        seen.add(key)
        out.append(term)
        if len(out) >= limit:
            break
    return tuple(out)


def _display_names(items: Any) -> list[Any]:
    if not isinstance(items, list):
        return []
    return [item.get("display_name") for item in items if isinstance(item, dict)]


def openalex_subject_terms(work: dict[str, Any]) -> tuple[str, ...]:
    """Keywords first (most specific), then the primary topic and the other topics."""
    primary = work.get("primary_topic")
    values = _display_names(work.get("keywords"))
    if isinstance(primary, dict):
        values.append(primary.get("display_name"))
    values += _display_names(work.get("topics"))
    return unique_terms(values)


def europe_pmc_subject_terms(entry: dict[str, Any]) -> tuple[str, ...]:
    """Author keywords, then MeSH descriptor names."""
    values: list[Any] = []
    keywords = entry.get("keywordList")
    if isinstance(keywords, dict) and isinstance(keywords.get("keyword"), list):
        values += keywords["keyword"]
    mesh = entry.get("meshHeadingList")
    if isinstance(mesh, dict) and isinstance(mesh.get("meshHeading"), list):
        values += [h.get("descriptorName") for h in mesh["meshHeading"] if isinstance(h, dict)]
    return unique_terms(values)
