"""
Canonical per-turn prompt blocks for chat (PR2).

``build_prompt_blocks`` centralizes route/persona/suffix assembly.
Rendering lives in ``core/prompt_renderers.py`` (PR3).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

RetrievalWrapperMode = Literal["grounded", "background", "none"]

from core.memory_filters import (
    CHAT_FOLLOW_UP_NO_SOURCES_SUFFIX,
    CHAT_PERSONALITY_FORMAT_PART,
    CHAT_PERSONALITY_OFFER_PART,
    CHAT_PERSONALITY_RULE_PART,
    CITATION_DISCIPLINE_SUFFIX,
    CONVERSATION_REF_SYSTEM_SUFFIX,
    FILE_SEARCH_RULE_PART,
    FIRST_MESSAGE_NOT_SAVED_SUFFIX,
    GROUNDED_ANSWER_SYSTEM_SUFFIX,
    NARRATIVE_RECALL_SYSTEM_SUFFIX,
    NATURAL_PROSE_PART,
    NO_SOURCES_SYSTEM_SUFFIX,
    PREFERENCE_APPLICATION_SUFFIX,
    RECALL_FUSION_SYSTEM_SUFFIX,
    WEB_CAPABILITY_DISABLED_SUFFIX,
    EVIDENCE_CONFLICT_SYNTHESIS_SUFFIX,
    EVIDENCE_LOW_RELIABILITY_SYNTHESIS_SUFFIX,
    RAG_CAPABILITY_DISABLED_SUFFIX,
    STRICT_ISOLATION_RULE_PART,
    EXPLICIT_WEB_EMPTY_SUFFIX,
    COMPOSER_WEB_EMPTY_SUFFIX,
    RETRIEVAL_INSUFFICIENT_SUFFIX,
    LIBRARY_INSUFFICIENT_SUFFIX,
    LIBRARY_EMPTY_SUFFIX,
    ATTACHED_DOCUMENT_MISSING_SUFFIX,
    MEMORY_INSUFFICIENT_SUFFIX,
    LIBRARY_AND_MEMORY_INSUFFICIENT_SUFFIX,
    CHAT_FOLLOW_UP_WEB_EMPTY_SUFFIX,
    SCIENTIFIC_MEDICAL_DISCLAIMER_SUFFIX,
    FINANCIAL_DISCLAIMER_SUFFIX,
    FINANCE_SOURCES_EMPTY_SUFFIX,
    LEGAL_DISCLAIMER_SUFFIX,
    LEGAL_SOURCES_EMPTY_SUFFIX,
    HELP_ATTACHED_SYSTEM_SUFFIX,
    HELP_SOURCES_EMPTY_SUFFIX,
)
from core.prompt_tiers import Dimension, PromptTier, TaggedPart, split_governed
from core.user_instructions.prompt import for_a_turn_without_sources, frame_for_system

_BASE_PERSONA = (
    "You are Qube, a highly capable offline AI assistant. "
    "Answer naturally and accurately."
)

_RETRIEVAL_CITE_MUST = (
    " You MUST cite your sources inline using brackets and the ID, like [1] or [2]. "
    "Write citations as plain bracket tokens only—one id per bracket (e.g. [1] and [2], "
    "never [1, 2, 3] in a single bracket)—do not wrap them in Markdown links, "
    "do not add URLs in parentheses after the token, and do not put them inside code fences or backticks."
)

_EXPLICIT_REMEMBER_PERSONA_HEAD = (
    "The user has just asked you to remember a fact for future reference."
)

_WEB_PERSONA = (
    "Retrieved sources have been provided for this turn. "
    "Use them when they are relevant to the user's question. "
    "Do not state that you are offline or cannot browse the internet. "
    "CRITICAL: Respond directly to the user in a natural, conversational tone. "
    "Do NOT output your internal reasoning, 'Step 1' thoughts, or search metadata. "
    "Write only the user-facing response. "
    "Cite using the numbered bracket ids from context ([1], [2], etc.) only when "
    "a source supports the claim—"
    "never echo SOURCE headers, never use Markdown links or URLs after citations. "
    "If none of the sources are relevant, say so plainly first without brackets."
)

_SCIENTIFIC_EVIDENCE_PERSONA = (
    "Scientific literature results have been provided for this turn. "
    "Treat abstracts as primary evidence; note preprints, single-study limits, "
    "and missing full text when relevant. "
    "Do not state that you are offline or cannot access literature. "
    "CRITICAL: Respond directly to the user in a natural, conversational tone. "
    "Do NOT output your internal reasoning, 'Step 1' thoughts, or search metadata. "
    "Write only the user-facing response. "
    "Cite using the numbered bracket ids from context ([1], [2], etc.) only when "
    "a source supports the claim—"
    "never echo SOURCE headers, never use Markdown links or URLs after citations. "
    "If none of the sources are relevant, say so plainly first without brackets."
)

# Plan S10 (R6): the answering rules every retrieval persona shares, verbatim
# from ``_WEB_PERSONA`` so service personas differ only in their opening guidance.
_RETRIEVAL_PERSONA_RULES = (
    "Do not state that you are offline or cannot browse the internet. "
    "CRITICAL: Respond directly to the user in a natural, conversational tone. "
    "Do NOT output your internal reasoning, 'Step 1' thoughts, or search metadata. "
    "Write only the user-facing response. "
    "Cite using the numbered bracket ids from context ([1], [2], etc.) only when "
    "a source supports the claim—"
    "never echo SOURCE headers, never use Markdown links or URLs after citations. "
    "If none of the sources are relevant, say so plainly first without brackets."
)

_TRUSTED_KNOWLEDGE_PERSONA = (
    "Reference sources (encyclopedia articles and established reference sites) "
    "have been provided for this turn. "
    "Use them when they are relevant to the user's question. "
    "They summarise settled knowledge; for recent or fast-changing topics, say "
    "when a source may be out of date. "
    + _RETRIEVAL_PERSONA_RULES
)

_FINANCE_KNOWLEDGE_PERSONA = (
    "Financial sources (company filings, market and economic data) have been "
    "provided for this turn. "
    "Use them when they are relevant to the user's question. "
    "Quote figures exactly as the sources give them, with their period, units "
    "and currency, and do not present derived or projected figures as reported "
    "ones. "
    + _RETRIEVAL_PERSONA_RULES
)

_LEGAL_KNOWLEDGE_PERSONA = (
    "Legal sources (court decisions and legislation) have been provided for "
    "this turn. "
    "Use them when they are relevant to the user's question. "
    "Say which jurisdiction and date each source you rely on comes from, and "
    "note when a rule may differ elsewhere or may have been amended or "
    "overturned since. "
    + _RETRIEVAL_PERSONA_RULES
)


def retrieval_persona_for_service(service: str) -> str:
    """Persona for a WEB/INTERNET turn with sources, by knowledge service (S10)."""
    key = str(service or "").strip().lower()
    if key in {"scientific_evidence", "science"}:
        return _SCIENTIFIC_EVIDENCE_PERSONA
    if key in {"trusted_knowledge", "wikipedia"}:
        return _TRUSTED_KNOWLEDGE_PERSONA
    if key == "finance_knowledge":
        return _FINANCE_KNOWLEDGE_PERSONA
    if key == "legal_knowledge":
        return _LEGAL_KNOWLEDGE_PERSONA
    return _WEB_PERSONA


_WEB_MULTI_SOURCE_SUFFIX = (
    " Multiple web sources are numbered [1], [2], and so on—cite only those ids; "
    "do NOT use [W] on this turn."
)

_CAPABILITY_GROUNDED_SUFFIX = (
    " Attached integration capability results are in the retrieved context below. "
    "When those results list files or data, you MUST answer from them. "
    "Do NOT claim you lack filesystem, tool, or host access — Qube already ran "
    "the integration for this turn. Cite with [1], [2], etc."
)

_ALIGN_NVIDIA_PARTS = (
    TaggedPart(
        "align.anti_leak",
        " Start directly with the answer content in natural language. "
        "Do not narrate instructions, planning notes, request analysis, or hidden reasoning. "
        "Write only what the user should see.",
    ),
    TaggedPart(
        "align.soft_length",
        " Prioritize clarity and completeness. "
        "Use short answers for simple questions, but give fuller explanations when the user asks to explain, compare, or summarize.",
        PromptTier.SOFT,
        Dimension.LENGTH,
    ),
)

_ALIGN_DEFAULT_PARTS = (
    TaggedPart(
        "align.anti_leak",
        " Start directly with the answer content in natural language. "
        "Do not include preamble, planning, or meta commentary. "
        "Do not restate or analyze the user's request. "
        "Write only what the user should see.",
    ),
    TaggedPart(
        "align.soft_length",
        " Keep the response natural and focused.",
        PromptTier.SOFT,
        Dimension.LENGTH,
    ),
)

_INTERNAL_ALIGN_NVIDIA = "".join(part.text for part in _ALIGN_NVIDIA_PARTS)
_INTERNAL_ALIGN_DEFAULT = "".join(part.text for part in _ALIGN_DEFAULT_PARTS)

_FOLLOW_UPS_NUDGE_PARTS = (
    TaggedPart("nudge.offer", CHAT_PERSONALITY_OFFER_PART, PromptTier.SOFT, Dimension.FOLLOW_UPS),
    TaggedPart("nudge.format", CHAT_PERSONALITY_FORMAT_PART, PromptTier.SOFT, Dimension.FORMAT),
    TaggedPart("nudge.rule", CHAT_PERSONALITY_RULE_PART),
)

@dataclass
class PromptBlocks:
    """Structured prompt pieces before layout-specific rendering."""

    persona: str
    system_suffixes: list[str] = field(default_factory=list)
    # One tuple per entry of ``system_suffixes``; its texts join to that entry.
    suffix_parts: list[tuple[TaggedPart, ...]] = field(default_factory=list)
    retrieval_context: str = ""
    conversation_history: list[dict[str, Any]] = field(default_factory=list)
    no_sources_mode: bool = False
    execution_route: str = ""
    composer_conversation_ref: bool = False
    retrieval_wrapper_mode: RetrievalWrapperMode = "none"
    topic_salience_hint: str = ""
    follow_up_active: bool = False
    skill_guidance: str = ""
    # The skills the user asked for with @, as §5.14's block: every layout puts it in the last user message, just
    # before the question (U18b, UQ17). ``skill_guidance`` keeps the auto-detected ones in the system message.
    requested_approach: str = ""
    retrieval_source_count: int = 0
    web_hit_count: int = 0
    # The user's standing instructions with their introduction, without a frame: each layout adds its own, and
    # chooses the place. Never part of ``persona``, which some layouts replace.
    user_instructions: str = ""
    # Names of the soft parts left out because the user's instructions cover their dimension.
    dropped_soft: tuple[str, ...] = ()
    # The instructions stay in the system message after earlier replies too (UD53, for gpt-oss).
    instructions_stay_in_system: bool = False


def resolve_retrieval_wrapper_mode(
    execution_route: str,
    has_retrieval_sources: bool,
    *,
    memory_only_sources: bool = False,
) -> RetrievalWrapperMode:
    """Choose retrieval framing: grounded (RAG/recall), background (CHAT core memory), none."""
    if not has_retrieval_sources:
        return "none"
    route = str(execution_route or "").upper()
    if route == "NONE" and memory_only_sources:
        return "background"
    if route in ("RAG", "HYBRID", "MEMORY", "CAPABILITY"):
        return "grounded"
    if route == "NONE":
        return "background"
    return "grounded"


def is_explicit_remember_persona(persona: str) -> bool:
    """True when ``persona`` is the explicit-remember acknowledgement block."""
    return (persona or "").startswith(_EXPLICIT_REMEMBER_PERSONA_HEAD)


def build_prompt_blocks(
    *,
    execution_route: str,
    explicit_remember_active: bool,
    explicit_remember_body: str = "",
    file_search_active: bool = False,
    narrative_active: bool = False,
    has_retrieval_sources: bool = False,
    engine_mode: str = "internal",
    internal_nvidia_family: bool = False,
    retrieval_context: str = "",
    conversation_history: list[dict[str, Any]] | None = None,
    composer_conversation_ref: bool = False,
    web_capability_blocked: bool = False,
    rag_capability_blocked: bool = False,
    explicit_web_empty_results: bool = False,
    composer_web_empty: bool = False,
    retrieval_insufficient: bool = False,
    library_insufficient: bool = False,
    memory_insufficient: bool = False,
    library_sources_empty: bool = False,
    attached_document_missing: bool = False,
    prior_web_empty_follow_up: bool = False,
    scientific_medical_disclaimer: bool = False,
    financial_disclaimer: bool = False,
    legal_disclaimer: bool = False,
    legal_sources_empty: bool = False,
    finance_sources_empty: bool = False,
    composer_help_attached: bool = False,
    help_sources_empty: bool = False,
    help_canonical_hint: str = "",
    composer_diagnostics_attached: bool = False,
    diagnostics_system_hint: str = "",
    strict_isolation_enabled: bool = False,
    preference_context: str = "",
    apply_preference_suffix: bool = False,
    retrieval_wrapper_mode: RetrievalWrapperMode | None = None,
    topic_salience_hint: str = "",
    follow_up_active: bool = False,
    chat_personality_enabled: bool = False,
    prior_turn_unreliable_hint: str = "",
    reply_shape_hint: str = "",
    reply_shape_parts: tuple[TaggedPart, ...] = (),
    skill_guidance: str = "",
    requested_approach: str = "",
    retrieval_source_count: int = 0,
    web_hit_count: int = 0,
    evidence_has_conflicts: bool = False,
    evidence_low_reliability: bool = False,
    knowledge_service: str = "",
    current_date: str | None = None,
    user_instructions: str = "",
    governed_dimensions: frozenset[Dimension] = frozenset(),
    instructions_stay_in_system: bool = False,
    first_message: bool = False,
) -> PromptBlocks:
    """
    Assemble persona + suffix lists for the current turn.

    Mirrors the former inline logic in ``LLMWorker`` (PR2 normalization only).
    """
    route = str(execution_route or "").upper()
    suffixes: list[str] = []
    suffix_parts: list[tuple[TaggedPart, ...]] = []
    dropped_soft: list[str] = []

    def add_suffix(*parts: TaggedPart) -> None:
        kept, dropped = split_governed(parts, governed_dimensions)
        dropped_soft.extend(part.name for part in dropped)
        if kept:
            suffix_parts.append(kept)
            suffixes.append("".join(part.text for part in kept))

    persona = _BASE_PERSONA
    no_sources = False
    service = str(knowledge_service or "").strip().lower()

    if composer_diagnostics_attached:
        persona = (
            "You explain how Qube orchestrated a prior chat turn using only the "
            "diagnostics bundle provided in context. Teach clearly; distinguish "
            "FACT from HYPOTHESIS."
        )
        hint = (diagnostics_system_hint or "").strip()
        if hint:
            add_suffix(TaggedPart("diagnostics.hint", f" {hint}"))
    elif explicit_remember_active:
        quoted = (explicit_remember_body or "").strip()
        persona = (
            "The user has just asked you to remember a fact for future reference. "
            "Acknowledge briefly — one short sentence — that you've made a note of it, "
            "and optionally paraphrase the fact naturally. "
            "Do NOT use bracket tokens like [1], [2], or [W]. "
            "Do NOT cite sources. "
            "Do NOT say you cannot remember things; durable facts are persisted "
            "automatically for future turns."
        )
        if quoted:
            persona += f' The fact to acknowledge is: "{quoted}".'
    elif web_capability_blocked:
        persona = _BASE_PERSONA
        add_suffix(TaggedPart("empty.web_off", WEB_CAPABILITY_DISABLED_SUFFIX))
    elif rag_capability_blocked:
        persona = _BASE_PERSONA
        add_suffix(TaggedPart("empty.library_off", RAG_CAPABILITY_DISABLED_SUFFIX))
    elif attached_document_missing:
        # The attached document has no indexed text: nothing was searched, so
        # neither "nothing matched" nor "your documents don't cover this" is true.
        no_sources = True
        persona = _BASE_PERSONA
        add_suffix(TaggedPart("empty.document_missing", ATTACHED_DOCUMENT_MISSING_SUFFIX))
    elif retrieval_insufficient:
        # S4: sources were found but the relevance gate kept none. Takes
        # precedence over the web-empty wording ("search returned nothing").
        # S35 (D57): on @library the documents were searched, not the web.
        no_sources = True
        persona = _BASE_PERSONA
        add_suffix(
            TaggedPart("empty.library_insufficient", LIBRARY_INSUFFICIENT_SUFFIX)
            if service == "internal_corpus"
            else TaggedPart("empty.retrieval_insufficient", RETRIEVAL_INSUFFICIENT_SUFFIX)
        )
    elif library_insufficient or memory_insufficient:
        # S35 (D57): plain-chat library search or memory recall found
        # candidates and the cross-encoder gate kept none.
        no_sources = True
        persona = _BASE_PERSONA
        if library_insufficient and memory_insufficient:
            add_suffix(TaggedPart("empty.library_and_memory_insufficient", LIBRARY_AND_MEMORY_INSUFFICIENT_SUFFIX))
        elif library_insufficient:
            add_suffix(TaggedPart("empty.library_insufficient", LIBRARY_INSUFFICIENT_SUFFIX))
        else:
            add_suffix(TaggedPart("empty.memory_insufficient", MEMORY_INSUFFICIENT_SUFFIX))
    elif library_sources_empty:
        # V85: an @library search that returned nothing searched the user's
        # documents, not the web. D57's line, not the web-empty wording.
        no_sources = True
        persona = _BASE_PERSONA
        add_suffix(TaggedPart("empty.library", LIBRARY_EMPTY_SUFFIX))
    elif explicit_web_empty_results:
        no_sources = True
        persona = _BASE_PERSONA
        add_suffix(
            TaggedPart("empty.web_composer", COMPOSER_WEB_EMPTY_SUFFIX)
            if composer_web_empty
            else TaggedPart("empty.web", EXPLICIT_WEB_EMPTY_SUFFIX)
        )
    elif legal_sources_empty:
        no_sources = True
        persona = _BASE_PERSONA
        add_suffix(TaggedPart("empty.legal", LEGAL_SOURCES_EMPTY_SUFFIX))
    elif finance_sources_empty:
        no_sources = True
        persona = _BASE_PERSONA
        add_suffix(TaggedPart("empty.finance", FINANCE_SOURCES_EMPTY_SUFFIX))
    elif help_sources_empty:
        no_sources = True
        persona = _BASE_PERSONA
        add_suffix(TaggedPart("empty.help", HELP_SOURCES_EMPTY_SUFFIX))
    elif route in ("RAG", "HYBRID", "MEMORY"):
        if not has_retrieval_sources:
            no_sources = True
            persona = _BASE_PERSONA
            add_suffix(TaggedPart("empty.no_sources", NO_SOURCES_SYSTEM_SUFFIX))
        else:
            add_suffix(TaggedPart("route.cite_must", _RETRIEVAL_CITE_MUST))
            add_suffix(TaggedPart("route.recall_fusion", RECALL_FUSION_SYSTEM_SUFFIX))
            add_suffix(TaggedPart("route.citation_discipline", CITATION_DISCIPLINE_SUFFIX))
            add_suffix(TaggedPart("route.grounding", GROUNDED_ANSWER_SYSTEM_SUFFIX))
            if file_search_active:
                add_suffix(
                    TaggedPart("route.file_search", FILE_SEARCH_RULE_PART),
                    TaggedPart("route.file_search_prose", NATURAL_PROSE_PART, PromptTier.SOFT, Dimension.FORMAT),
                )
            if narrative_active:
                add_suffix(TaggedPart("route.narrative", NARRATIVE_RECALL_SYSTEM_SUFFIX))
            if strict_isolation_enabled:
                add_suffix(
                    TaggedPart("route.strict_isolation", STRICT_ISOLATION_RULE_PART),
                    TaggedPart("route.strict_isolation_prose", NATURAL_PROSE_PART, PromptTier.SOFT, Dimension.FORMAT),
                )
    elif route == "CAPABILITY":
        if has_retrieval_sources or (retrieval_context or "").strip():
            add_suffix(TaggedPart("route.capability", _CAPABILITY_GROUNDED_SUFFIX))
            add_suffix(TaggedPart("route.cite_must", _RETRIEVAL_CITE_MUST))
            add_suffix(TaggedPart("route.citation_discipline", CITATION_DISCIPLINE_SUFFIX))
            add_suffix(TaggedPart("route.grounding", GROUNDED_ANSWER_SYSTEM_SUFFIX))
        else:
            no_sources = True
            persona = _BASE_PERSONA
            add_suffix(TaggedPart("empty.no_sources", NO_SOURCES_SYSTEM_SUFFIX))
    elif route in ("WEB", "INTERNET"):
        if composer_help_attached:
            if not has_retrieval_sources:
                no_sources = True
                persona = _BASE_PERSONA
                add_suffix(TaggedPart("empty.help", HELP_SOURCES_EMPTY_SUFFIX))
            else:
                persona = _BASE_PERSONA
                add_suffix(TaggedPart("route.help", HELP_ATTACHED_SYSTEM_SUFFIX))
                hint = (help_canonical_hint or "").strip()
                if hint:
                    add_suffix(TaggedPart("route.help_canonical", f" {hint}"))
                add_suffix(TaggedPart("route.cite_must", _RETRIEVAL_CITE_MUST))
                add_suffix(TaggedPart("route.citation_discipline", CITATION_DISCIPLINE_SUFFIX))
                add_suffix(TaggedPart("route.grounding", GROUNDED_ANSWER_SYSTEM_SUFFIX))
        elif not has_retrieval_sources:
            no_sources = True
            persona = _BASE_PERSONA
            add_suffix(
                TaggedPart("empty.web_composer", COMPOSER_WEB_EMPTY_SUFFIX)
                if composer_web_empty
                else TaggedPart("empty.web", EXPLICIT_WEB_EMPTY_SUFFIX)
            )
        else:
            persona = retrieval_persona_for_service(service)
            add_suffix(TaggedPart("route.citation_discipline", CITATION_DISCIPLINE_SUFFIX))
            if int(web_hit_count or 0) > 1 or int(retrieval_source_count or 0) > 1:
                add_suffix(TaggedPart("route.multi_source", _WEB_MULTI_SOURCE_SUFFIX))
            if evidence_has_conflicts:
                add_suffix(TaggedPart("route.evidence_conflict", EVIDENCE_CONFLICT_SYNTHESIS_SUFFIX))
            elif evidence_low_reliability:
                add_suffix(TaggedPart("route.low_reliability", EVIDENCE_LOW_RELIABILITY_SYNTHESIS_SUFFIX))
    elif composer_conversation_ref and (retrieval_context or "").strip():
        add_suffix(TaggedPart("route.conversation_ref", CONVERSATION_REF_SYSTEM_SUFFIX))

    # Domain disclaimers are additive — they must not replace evidence/citation
    # guidance on WEB turns that already have sources.
    if scientific_medical_disclaimer and not explicit_remember_active:
        add_suffix(TaggedPart("disclaimer.medical", SCIENTIFIC_MEDICAL_DISCLAIMER_SUFFIX))
    if financial_disclaimer and not explicit_remember_active:
        add_suffix(TaggedPart("disclaimer.financial", FINANCIAL_DISCLAIMER_SUFFIX))
    if legal_disclaimer and not explicit_remember_active:
        add_suffix(TaggedPart("disclaimer.legal", LEGAL_DISCLAIMER_SUFFIX))

    # ``None`` → today's date; ``""`` → omit (tests / parity).
    if current_date is None:
        date_str = date.today().isoformat()
    else:
        date_str = str(current_date).strip()
    if date_str and not explicit_remember_active:
        add_suffix(TaggedPart("date", f" Today's date is {date_str}."))

    skill_block = "" if explicit_remember_active else (skill_guidance or "").strip()
    if skill_block:
        add_suffix(TaggedPart("skills.auto", f" {skill_block}", PromptTier.AUTO_SKILL))

    if apply_preference_suffix and not explicit_remember_active:
        add_suffix(TaggedPart("prefs.apply", PREFERENCE_APPLICATION_SUFFIX))
    pref_ctx = (preference_context or "").strip()
    if pref_ctx and not explicit_remember_active:
        add_suffix(TaggedPart("prefs.hint", f" {pref_ctx}"))

    salience = (topic_salience_hint or "").strip()
    if salience and not explicit_remember_active:
        add_suffix(TaggedPart("salience", f" {salience}"))

    unreliable = (prior_turn_unreliable_hint or "").strip()
    if unreliable and not explicit_remember_active:
        add_suffix(TaggedPart("prior_unreliable", f" {unreliable}"))

    # The parts are the hint with its tags (``ReplyShapePolicy.hint_parts``) and replace it when given.
    shape_hint = (reply_shape_hint or "").strip()
    if reply_shape_parts and not explicit_remember_active:
        add_suffix(*reply_shape_parts)
    elif shape_hint and not explicit_remember_active:
        add_suffix(TaggedPart("reply_shape.untagged", f" {shape_hint}"))

    if str(engine_mode or "").lower() == "internal":
        add_suffix(*(_ALIGN_NVIDIA_PARTS if internal_nvidia_family else _ALIGN_DEFAULT_PARTS))

    if (
        chat_personality_enabled
        and route == "NONE"
        and not explicit_remember_active
        and not web_capability_blocked
        and not rag_capability_blocked
        and not explicit_web_empty_results
        and not file_search_active
        and not narrative_active
        and not has_retrieval_sources
        and not no_sources
    ):
        add_suffix(*_FOLLOW_UPS_NUDGE_PARTS)

    if (
        route == "NONE"
        and follow_up_active
        and prior_web_empty_follow_up
        and not has_retrieval_sources
        and not explicit_remember_active
        and not web_capability_blocked
        and not rag_capability_blocked
        and not explicit_web_empty_results
        and not retrieval_insufficient
        and not library_insufficient
        and not memory_insufficient
    ):
        no_sources = True
        add_suffix(TaggedPart("follow_up.web_empty", CHAT_FOLLOW_UP_WEB_EMPTY_SUFFIX))
    elif (
        route == "NONE"
        and follow_up_active
        and not has_retrieval_sources
        and not explicit_remember_active
        and not web_capability_blocked
        and not rag_capability_blocked
        and not explicit_web_empty_results
        and not no_sources
    ):
        add_suffix(TaggedPart("follow_up.no_sources", CHAT_FOLLOW_UP_NO_SOURCES_SUFFIX))

    if (
        first_message
        and route == "NONE"
        and not explicit_remember_active
        and not composer_conversation_ref
        and not composer_diagnostics_attached
        and not web_capability_blocked
        and not rag_capability_blocked
        and not file_search_active
        and not narrative_active
        and not no_sources
    ):
        add_suffix(TaggedPart("memory.not_saved", FIRST_MESSAGE_NOT_SAVED_SUFFIX))

    wrapper_mode = retrieval_wrapper_mode
    if wrapper_mode is None:
        wrapper_mode = resolve_retrieval_wrapper_mode(
            route,
            has_retrieval_sources,
            memory_only_sources=False,
        )

    instructions = str(user_instructions or "").strip()
    if not str(retrieval_context or "").strip():
        instructions = for_a_turn_without_sources(instructions)

    return PromptBlocks(
        persona=persona,
        system_suffixes=suffixes,
        suffix_parts=suffix_parts,
        retrieval_context=str(retrieval_context or ""),
        conversation_history=list(conversation_history or []),
        no_sources_mode=no_sources,
        execution_route=route,
        composer_conversation_ref=bool(composer_conversation_ref),
        retrieval_wrapper_mode=wrapper_mode,
        topic_salience_hint=salience,
        follow_up_active=bool(follow_up_active),
        skill_guidance=skill_block,
        requested_approach="" if explicit_remember_active else (requested_approach or "").strip(),
        retrieval_source_count=int(retrieval_source_count or 0),
        web_hit_count=int(web_hit_count or 0),
        user_instructions=instructions,
        dropped_soft=tuple(dropped_soft),
        instructions_stay_in_system=bool(instructions_stay_in_system),
    )


def compose_system_text(persona: str, user_instructions: str, suffixes: list[str]) -> str:
    """Persona, then the user's instructions if there are any, then the suffixes."""
    rules = "".join(suffixes)
    if not user_instructions:
        return persona + rules
    # A blank line on both sides; nothing else in a system message has one.
    sections = (persona.rstrip(), frame_for_system(user_instructions), rules.lstrip())
    return "\n\n".join(section for section in sections if section)


def compose_system_prompt(blocks: PromptBlocks) -> str:
    """The system message of the ``system_ok`` layout."""
    return compose_system_text(blocks.persona or "", blocks.user_instructions, blocks.system_suffixes)
