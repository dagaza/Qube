"""Case table for the prompt characterisation tests (user instructions plan, U14a).

Each case is one made-up chat turn. ``render_case`` renders it as Qube would send it: the messages of
every prompt layout, then the Harmony prompt gpt-oss gets. ``tests/test_prompt_characterisation.py``
compares the result with the golden file of the same name, byte for byte, so any change to the text or
its order shows up. ``tools/regen_prompt_goldens.py`` rewrites the golden files.

This module holds the table because later stages (U15, U2b, U3a) and the tool use it too. All text
is synthetic. Per-turn hints are written out here rather than built by their own functions, so the
golden files pin only prompt assembly and rendering.
"""
from __future__ import annotations

import difflib
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any
from unittest.mock import patch

from core import prompt_blocks
from core.chat_format_mode import ChatFormatMode
from core.discourse_intent import FollowUpClassification, FollowUpKind
from core.harmony_renderer import render_harmony_final_prompt
from core.harmony_reply_guidance import merge_harmony_system_content
from core.prompt_blocks import PromptBlocks
from core.prompt_layout import VALID_PROMPT_LAYOUTS
from core.prompt_renderers import render_messages
from core.reply_shape_policy import ReplyShapePolicy, resolve_reply_shape_policy

GOLDEN_DIR = Path(__file__).resolve().parent / "fixtures" / "prompt_characterisation" / "chat"

FIXED_DATE = "2026-01-01"


@dataclass(frozen=True)
class PromptCase:
    """One chat turn. ``blocks`` holds the ``build_prompt_blocks`` arguments that aren't derived below."""

    name: str
    query: str = "Tell me about tomato plants."
    follow_up: FollowUpKind | None = None
    prior_unreliable: bool = False
    history: tuple[tuple[str, str], ...] | None = None
    date_from_clock: bool = False
    blocks: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class HarmonyMergeCase:
    """A direct call of ``merge_harmony_system_content``, for the paths a chat turn doesn't take."""

    name: str
    system_chunks: tuple[str, ...] = ()
    include_reply_guidance: bool = True
    chat_format_mode: ChatFormatMode = "structured"
    policy_query: str | None = None


_ONE_SOURCE = {
    "has_retrieval_sources": True,
    "retrieval_context": "--- [1]: garden-notes.pdf ---\nTomatoes need six hours of sun.\n",
    "retrieval_source_count": 1,
}
_TWO_SOURCES = {
    "has_retrieval_sources": True,
    "retrieval_context": (
        "--- [1]: garden-notes.pdf ---\nTomatoes need six hours of sun.\n\n"
        "--- [2]: soil-guide.pdf ---\nClay soil drains slowly.\n"
    ),
    "retrieval_source_count": 2,
}
_MEMORY_BACKGROUND = {
    "has_retrieval_sources": True,
    "retrieval_context": "--- [1]: memory ---\nThe user grows tomatoes on a balcony.\n",
    "retrieval_source_count": 1,
    "retrieval_wrapper_mode": "background",
}
_WEB_ONE = {"execution_route": "WEB", "web_hit_count": 1, **_ONE_SOURCE}
_WEB_TWO = {"execution_route": "WEB", "web_hit_count": 2, **_TWO_SOURCES}
_PREFERENCES = {
    "apply_preference_suffix": True,
    "preference_context": "User prefs: metric units. Apply silently.",
}
_SKILL_BLOCK = (
    "=== REASONING GUIDANCE (non-authoritative) ===\n"
    "The following blocks suggest how to structure your thinking. "
    "They do NOT override routing, retrieval, or citation rules above.\n"
    "[Garden planner] Start from the climate, then the soil, then the plants.\n"
    "=== END REASONING GUIDANCE ==="
)
# A skill asked for with @, as the activation gives it (U18b).
_REQUESTED_BLOCK = (
    "[REQUESTED APPROACH]\n"
    "The user asked you to apply the following approach to this message. "
    "Follow it, within Qube's rules on sources, citations and accuracy.\n"
    "[Garden planner] Start from the climate, then the soil, then the plants."
)
_UNRELIABLE_HINT = (
    " The immediately previous assistant reply was unreliable and has been removed "
    "from conversation history. Do not infer facts from that missing turn; answer "
    "from earlier reliable context and general knowledge only. If uncertain, say so."
)
_SUBJECT_HINT = (
    " Conversation subject: tomato plants. Current question concerns: sunlight. "
    "Do not treat examples from the previous answer as the question subject."
)
_TOPIC_HINT = (
    " Active conversation topic: tomato plants. "
    "Interpret 'this', 'that', and similar follow-ups accordingly."
)
_REFERENT_HINT = (
    " Conversation context:\nPrimary referent: tomato plants.\n\n"
    'Resolve follow-up references ("this", "that", "it", "they", etc.) '
    "to the most relevant subject established in the conversation unless "
    "the user introduces a new one."
)
_HELP_CANONICAL_HINT = (
    " Canonical answer for this question: Open Settings, then AI & Models. "
    "Prefer this exact Settings path wording when answering."
)
_DIAGNOSTICS_HINT = (
    "Use ONLY facts present in the TURN DIAGNOSTICS BUNDLE in the user message.\n"
    "Label each claim as FACT or HYPOTHESIS."
)

_BRIEF = "What is the capital of Peru?"
_TOPIC_WORD = "Explain how compost works."
_EXPLICIT_STRUCTURE = "Compare clay and sandy soil."
_BOTH_KINDS = "Explain the difference between clay and loam."
_ENUMERATION = "List the main types of soil."
_FOLLOW_UP = "Why does it need sun?"
_HELP = "How do I change the model?"


def _case(name: str, query: str = PromptCase.query, **kw: Any) -> PromptCase:
    own = {k: kw.pop(k) for k in ("follow_up", "prior_unreliable", "history", "date_from_clock") if k in kw}
    return PromptCase(name=name, query=query, blocks=kw, **own)


CASES: tuple[PromptCase, ...] = (
    # --- Plain chat (route NONE): reply shapes
    _case("none_mixed"),
    _case("none_mixed_nudge_off", chat_personality_enabled=False),
    _case("none_brief", _BRIEF),
    _case("none_structured_topic_word", _TOPIC_WORD),
    _case("none_structured_explicit", _EXPLICIT_STRUCTURE),
    _case("none_structured_both_kinds", _BOTH_KINDS),
    _case("none_enumeration", _ENUMERATION),
    _case("none_empty_query", "", history=()),
    _case("none_history_ends_with_reply", history=(("user", "Hello."), ("assistant", "Hello, how can I help?"))),
    _case("none_date_from_clock", date_from_clock=True),
    _case("none_date_omitted", current_date=""),
    # --- Plain chat: a chat's first message (U26c)
    _case("none_first_message", "What's my cat called?", first_message=True),
    _case("none_first_message_background_memory", "What should I plant?", first_message=True, **_MEMORY_BACKGROUND),
    # --- Plain chat: follow-ups
    _case("none_follow_up_anaphoric", _FOLLOW_UP, follow_up=FollowUpKind.ANAPHORIC),
    _case("none_follow_up_compare", "And versus peppers?", follow_up=FollowUpKind.COMPARE),
    _case("none_follow_up_expand", "Say more.", follow_up=FollowUpKind.EXPAND),
    _case("none_follow_up_expand_after_lookup", "What is humus in more detail?", follow_up=FollowUpKind.EXPAND),
    _case("none_follow_up_subject", _FOLLOW_UP, follow_up=FollowUpKind.ANAPHORIC, topic_salience_hint=_SUBJECT_HINT),
    _case("none_follow_up_topic", _FOLLOW_UP, follow_up=FollowUpKind.ANAPHORIC, topic_salience_hint=_TOPIC_HINT),
    _case("none_follow_up_referent", _FOLLOW_UP, follow_up=FollowUpKind.ANAPHORIC, topic_salience_hint=_REFERENT_HINT),
    _case("none_follow_up_after_empty_web", "And tomorrow?", follow_up=FollowUpKind.ELLIPSIS, prior_web_empty_follow_up=True),
    _case("none_new_topic_after_empty_web", prior_web_empty_follow_up=True),
    # --- Plain chat: the previous reply was unreliable
    _case("none_unreliable_mixed", prior_unreliable=True),
    _case("none_unreliable_brief", _BRIEF, prior_unreliable=True),
    _case("none_unreliable_structured", _TOPIC_WORD, prior_unreliable=True),
    _case("none_unreliable_enumeration", _ENUMERATION, prior_unreliable=True),
    _case("none_unreliable_follow_up", _FOLLOW_UP, follow_up=FollowUpKind.ANAPHORIC, prior_unreliable=True),
    # --- Plain chat: engines, preferences, skills, background memory, an attached chat
    _case("none_external_engine", engine_mode="external"),
    _case("none_nvidia_family", internal_nvidia_family=True),
    _case("none_preferences", **_PREFERENCES),
    _case("none_skill", skill_guidance=_SKILL_BLOCK),
    # A skill asked for with @ goes just before the question, an auto-detected one stays in the system message (U18b).
    _case("none_requested_skill", requested_approach=_REQUESTED_BLOCK),
    _case("none_requested_and_auto_skill", requested_approach=_REQUESTED_BLOCK, skill_guidance=_SKILL_BLOCK),
    _case("none_requested_skill_follow_up", _FOLLOW_UP, follow_up=FollowUpKind.ANAPHORIC, requested_approach=_REQUESTED_BLOCK),
    _case("none_requested_skill_background_memory", "What should I plant?", requested_approach=_REQUESTED_BLOCK,
          **_MEMORY_BACKGROUND),
    _case("none_requested_skill_background_memory_follow_up", "What should I plant next to it?",
          follow_up=FollowUpKind.ANAPHORIC, requested_approach=_REQUESTED_BLOCK, **_MEMORY_BACKGROUND),
    _case("none_background_memory", "What should I plant?", **_MEMORY_BACKGROUND),
    _case("none_background_memory_follow_up", "What should I plant next to it?", follow_up=FollowUpKind.ANAPHORIC, **_MEMORY_BACKGROUND),
    _case("none_background_memory_after_empty_web", "What should I plant next to it?", follow_up=FollowUpKind.ANAPHORIC,
          prior_web_empty_follow_up=True, **_MEMORY_BACKGROUND),
    _case("none_attached_chat", "What did we decide?", composer_conversation_ref=True, has_retrieval_sources=True,
          retrieval_context="User: Which soil is best?\nAssistant: Loam."),
    _case("none_attached_chat_without_text", "What did we decide?", composer_conversation_ref=True),
    _case("none_attached_chat_requested_skill", "What did we decide?", composer_conversation_ref=True,
          has_retrieval_sources=True, retrieval_context="User: Which soil is best?\nAssistant: Loam.",
          requested_approach=_REQUESTED_BLOCK),
    # --- Turns with a persona of their own
    _case("diagnostics", "Why was the last reply short?", composer_diagnostics_attached=True,
          diagnostics_system_hint=_DIAGNOSTICS_HINT, has_retrieval_sources=True,
          retrieval_context='--- TURN DIAGNOSTICS BUNDLE ---\n{"route": "NONE"}\n--- END TURN DIAGNOSTICS BUNDLE ---'),
    _case("diagnostics_no_hint", "Why was the last reply short?", composer_diagnostics_attached=True),
    _case("remember", "Remember that I grow tomatoes.", explicit_remember_active=True, explicit_remember_body="I grow tomatoes"),
    _case("remember_no_body", "Remember this.", explicit_remember_active=True),
    _case("remember_on_web_route", "Remember that I grow tomatoes.", execution_route="WEB", explicit_remember_active=True,
          explicit_remember_body="I grow tomatoes"),
    # "Remember this" drops every later hint, so this case switches them all on.
    _case("remember_drops_later_hints", "Remember that I grow tomatoes.", explicit_remember_active=True,
          explicit_remember_body="I grow tomatoes", follow_up=FollowUpKind.ANAPHORIC, prior_unreliable=True,
          skill_guidance=_SKILL_BLOCK, requested_approach=_REQUESTED_BLOCK, topic_salience_hint=_SUBJECT_HINT,
          scientific_medical_disclaimer=True,
          financial_disclaimer=True, legal_disclaimer=True, prior_web_empty_follow_up=True, **_PREFERENCES),
    # --- Nothing to answer from
    _case("web_search_off", "What's the weather now?", web_capability_blocked=True),
    _case("web_search_off_follow_up", "And tomorrow?", follow_up=FollowUpKind.ELLIPSIS, web_capability_blocked=True, prior_web_empty_follow_up=True),
    _case("library_search_off", "Search my files for soil.", rag_capability_blocked=True),
    _case("library_search_off_follow_up", "And in my notes?", follow_up=FollowUpKind.ELLIPSIS, rag_capability_blocked=True, prior_web_empty_follow_up=True),
    _case("attached_document_missing", "What does this document say?", execution_route="RAG", attached_document_missing=True),
    _case("web_sources_insufficient", execution_route="WEB", retrieval_insufficient=True),
    _case("library_tool_insufficient", execution_route="RAG", retrieval_insufficient=True, knowledge_service="internal_corpus"),
    _case("library_insufficient", library_insufficient=True),
    _case("library_insufficient_follow_up", _FOLLOW_UP, follow_up=FollowUpKind.ANAPHORIC, library_insufficient=True, prior_web_empty_follow_up=True),
    _case("memory_insufficient", memory_insufficient=True),
    _case("memory_insufficient_follow_up", _FOLLOW_UP, follow_up=FollowUpKind.ANAPHORIC, memory_insufficient=True, prior_web_empty_follow_up=True),
    _case("library_and_memory_insufficient", library_insufficient=True, memory_insufficient=True),
    _case("library_empty", execution_route="RAG", library_sources_empty=True),
    _case("web_empty", execution_route="WEB", explicit_web_empty_results=True),
    _case("web_empty_tool", execution_route="WEB", explicit_web_empty_results=True, composer_web_empty=True),
    _case("web_empty_route_none_follow_up", "And tomorrow?", follow_up=FollowUpKind.ELLIPSIS, explicit_web_empty_results=True, prior_web_empty_follow_up=True),
    _case("web_insufficient_route_none_follow_up", "And tomorrow?", follow_up=FollowUpKind.ELLIPSIS, retrieval_insufficient=True, prior_web_empty_follow_up=True),
    _case("legal_empty", execution_route="WEB", legal_sources_empty=True),
    _case("finance_empty", execution_route="WEB", finance_sources_empty=True),
    _case("help_empty", _HELP, execution_route="WEB", help_sources_empty=True),
    _case("rag_no_sources", execution_route="RAG"),
    _case("rag_no_sources_after_empty_web", _FOLLOW_UP, execution_route="RAG", follow_up=FollowUpKind.ANAPHORIC, prior_web_empty_follow_up=True),
    _case("capability_no_sources", execution_route="CAPABILITY"),
    _case("web_no_sources", execution_route="WEB"),
    _case("web_no_sources_tool", execution_route="INTERNET", composer_web_empty=True),
    _case("help_route_no_sources", _HELP, execution_route="WEB", composer_help_attached=True),
    # --- Library, memory and integrations with sources
    _case("rag_one_source", execution_route="RAG", **_ONE_SOURCE),
    _case("hybrid_two_sources", execution_route="HYBRID", **_TWO_SOURCES),
    _case("memory_two_sources", execution_route="MEMORY", **_TWO_SOURCES),
    _case("rag_file_search", "Search my files for soil.", execution_route="RAG", file_search_active=True, **_ONE_SOURCE),
    _case("memory_narrative", "What have we been working on?", execution_route="MEMORY", narrative_active=True, **_TWO_SOURCES),
    _case("rag_strict_isolation", execution_route="RAG", strict_isolation_enabled=True, **_ONE_SOURCE),
    _case("rag_enumeration", _ENUMERATION, execution_route="RAG", **_TWO_SOURCES),
    _case("rag_follow_up", _FOLLOW_UP, execution_route="RAG", follow_up=FollowUpKind.ANAPHORIC, **_ONE_SOURCE),
    _case("rag_external_engine", execution_route="RAG", engine_mode="external", **_ONE_SOURCE),
    _case("rag_nvidia_family", execution_route="RAG", internal_nvidia_family=True, **_ONE_SOURCE),
    _case("capability_with_sources", "List my project files.", execution_route="CAPABILITY", **_ONE_SOURCE),
    _case("capability_sources_without_text", "List my project files.", execution_route="CAPABILITY", has_retrieval_sources=True, retrieval_source_count=1),
    _case("capability_text_only_follow_up", "And the older ones?", execution_route="CAPABILITY", follow_up=FollowUpKind.ELLIPSIS,
          retrieval_context="notes.txt\nplan.txt"),
    _case("file_search_route_none", "Search my files for soil.", file_search_active=True),
    _case("narrative_route_none", "What have we been working on?", narrative_active=True),
    # --- Web and knowledge services with sources
    _case("web_one_source", **_WEB_ONE),
    _case("web_two_sources", **_WEB_TWO),
    _case("web_two_sources_one_from_web", execution_route="WEB", web_hit_count=1, **_TWO_SOURCES),
    _case("web_hits_without_numbered_sources", execution_route="WEB", has_retrieval_sources=True,
          retrieval_context="Tomatoes need six hours of sun.", web_hit_count=2),
    _case("web_conflicting_sources", evidence_has_conflicts=True, **_WEB_TWO),
    _case("web_low_reliability", evidence_low_reliability=True, **_WEB_TWO),
    _case("web_science", "Explain how vaccines work.", knowledge_service="scientific_evidence", scientific_medical_disclaimer=True, **_WEB_TWO),
    _case("web_trusted_knowledge", knowledge_service="trusted_knowledge", **_WEB_TWO),
    _case("web_finance", knowledge_service="finance_knowledge", financial_disclaimer=True, **_WEB_TWO),
    _case("web_legal", knowledge_service="legal_knowledge", legal_disclaimer=True, **_WEB_TWO),
    _case("web_skill_and_preferences", _EXPLICIT_STRUCTURE, skill_guidance=_SKILL_BLOCK, **_PREFERENCES, **_WEB_TWO),
    _case("web_requested_skill", requested_approach=_REQUESTED_BLOCK, **_WEB_TWO),
    _case("web_science_requested_skill", "Explain how vaccines work.", knowledge_service="scientific_evidence",
          scientific_medical_disclaimer=True, requested_approach=_REQUESTED_BLOCK, **_WEB_TWO),
    _case("help_with_sources", _HELP, composer_help_attached=True, **_WEB_ONE),
    _case("help_with_canonical_answer", _HELP, composer_help_attached=True, help_canonical_hint=_HELP_CANONICAL_HINT, **_WEB_ONE),
)

HARMONY_MERGE_CASES: tuple[HarmonyMergeCase, ...] = (
    HarmonyMergeCase("harmony_merge_guidance_off", ("You are Qube.", "Second chunk."), include_reply_guidance=False),
    HarmonyMergeCase("harmony_merge_no_policy", ("You are Qube.",), chat_format_mode="brief"),
    HarmonyMergeCase("harmony_merge_already_present", ("You are Qube.\n\nUse section formatting only if it improves clarity.",), chat_format_mode="mixed"),
    HarmonyMergeCase("harmony_merge_no_system_text", policy_query=_TOPIC_WORD),
)

ALL_CASES: tuple[PromptCase | HarmonyMergeCase, ...] = CASES + HARMONY_MERGE_CASES


class _FixedClock(date):
    @classmethod
    def today(cls) -> date:
        return date.fromisoformat(FIXED_DATE)


def _history(case: PromptCase) -> list[dict[str, str]]:
    turns = case.history
    if turns is None:
        earlier = (
            (("user", "Tell me about tomato plants."), ("assistant", "Tomatoes are warm-season plants."))
            if case.follow_up is not None
            else ()
        )
        turns = (*earlier, ("user", case.query))
    return [{"role": role, "content": content} for role, content in turns]


def build_case(case: PromptCase, *, tagged_reply_shape: bool = True) -> tuple[ReplyShapePolicy, PromptBlocks]:
    """Reply-shape policy and prompt blocks, with the arguments the worker derives derived the same way.

    ``tagged_reply_shape=False`` leaves out the hint's tagged parts, as a caller with only its text would.
    """
    kwargs: dict[str, Any] = {
        "execution_route": "NONE",
        "explicit_remember_active": False,
        "chat_personality_enabled": True,  # the setting's default
        "current_date": None if case.date_from_clock else FIXED_DATE,
        "follow_up_active": case.follow_up is not None,
        "prior_turn_unreliable_hint": _UNRELIABLE_HINT if case.prior_unreliable else "",
        **case.blocks,
    }
    policy = resolve_reply_shape_policy(
        execution_route=kwargs["execution_route"],
        user_query=case.query,
        follow_up=FollowUpClassification(case.follow_up, 0.95) if case.follow_up is not None else None,
        prior_turn_unreliable=case.prior_unreliable,
        has_retrieval_sources=bool(kwargs.get("has_retrieval_sources")),
    )
    with patch.object(prompt_blocks, "date", _FixedClock):
        blocks = prompt_blocks.build_prompt_blocks(
            conversation_history=_history(case),
            reply_shape_hint=policy.system_reply_hint,
            reply_shape_parts=policy.hint_parts if tagged_reply_shape else (),
            **kwargs,
        )
    return policy, blocks


def render_case(case: PromptCase | HarmonyMergeCase) -> str:
    """The golden file's text. ``[end]`` lines make trailing line breaks in a message visible."""
    if isinstance(case, HarmonyMergeCase):
        policy = (
            resolve_reply_shape_policy(execution_route="NONE", user_query=case.policy_query)
            if case.policy_query is not None
            else None
        )
        merged = merge_harmony_system_content(
            list(case.system_chunks),
            include_reply_guidance=case.include_reply_guidance,
            chat_format_mode=case.chat_format_mode,
            reply_shape_policy=policy,
        )
        return f"===== harmony system text\n{merged}\n[end]\n"

    policy, blocks = build_case(case)
    out: list[str] = []
    for layout in VALID_PROMPT_LAYOUTS:
        out.append(f"===== {layout}")
        for message in render_messages(blocks, layout):
            out.append(f"[{message['role']}]\n{message['content']}\n[end]")
    harmony = render_harmony_final_prompt(render_messages(blocks, "system_ok"), reply_shape_policy=policy)
    out.append(f"===== harmony\n{harmony}\n[end]")
    return "\n".join(out) + "\n"


def golden_path(name: str, directory: Path = GOLDEN_DIR) -> Path:
    return directory / f"{name}.txt"


def read_golden(name: str, directory: Path = GOLDEN_DIR) -> str | None:
    """The stored text, or None. Text mode turns a Windows checkout's CRLF back into LF."""
    path = golden_path(name, directory)
    return path.read_text(encoding="utf-8") if path.is_file() else None


def describe_difference(stored: str, rendered: str, *, context: int = 60) -> str:
    """A line diff cut down to what changed: prompt lines are long, so each is shown around its first change."""
    lines: list[str] = []
    old, new = stored.splitlines(), rendered.splitlines()
    for op, a1, a2, b1, b2 in difflib.SequenceMatcher(a=old, b=new, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        for i in range(max(a2 - a1, b2 - b1)):
            before = old[a1 + i] if a1 + i < a2 else None
            after = new[b1 + i] if b1 + i < b2 else None
            at = 0
            if before is not None and after is not None:
                at = next((k for k, (x, y) in enumerate(zip(before, after)) if x != y), min(len(before), len(after)))
            start = max(0, at - context)
            for sign, text, number in (("-", before, a1 + i + 1), ("+", after, b1 + i + 1)):
                if text is not None:
                    lines.append(f"{sign} line {number}, column {at + 1}: …{text[start:at + context]}…")
    if not lines and stored != rendered:
        lines.append("the texts differ only in line breaks")
    return "\n".join(lines)
