"""
Per-task ChatML prompts, inference params, and parsers for the sidecar model.
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from core.cognition_prompt_adapter import (
    apply_qwen3_no_think_to_prompt,
    build_cognition_prompt,
    cognition_stop_tokens,
    prefill_qwen3_empty_think,
)
from core.companion_verbal_prompts import (
    COMPANION_LINE_MAX_CHARS,
    build_companion_line_prompt,
    truncate_companion_caption,
)
from core.companion_line_quality import (
    is_acceptable_companion_line,
    is_meta_companion_prose,
    strip_companion_tutorial_prefix,
)
from core.redacted_thinking_filter import strip_reasoning_blocks_from_text
from core.sidecar_types import SidecarResult, SidecarTask

IM_END = "<|im_end|>"
CHATML_STOPS = cognition_stop_tokens("chatml")

_VALID_REFLECTION_LABELS = frozenset({
    "durable_user_fact",
    "third_party_stub",
    "system_claim",
    "transient",
    "unclear",
    "tier_mismatch",
    "orphan_knowledge",
})

_JUDGE_WORDS = ("duplicate", "contradiction", "complement")

_VALID_COMPANION_KINDS = frozenset({"idle_quip", "ingest_ack", "download_ack", "skip"})


@dataclass(frozen=True)
class TitleSelectionDetail:
    """Observability for sidebar title candidate selection."""

    winner: str = ""
    winner_source: str = ""
    winner_score: float = 0.0
    runner_up: str = ""
    runner_up_source: str = ""
    runner_up_score: float = 0.0
    path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Plan S19 (D9): raw-path tasks whose ChatML prompt gets Qwen3's empty think block
# pre-filled, so the completion is not cut at "<think>" by the "\n\n" stop. Opt-in
# per task: each entry needs its own evaluation and an owner decision (D-row).
# ``query_slots`` and ``answer_type`` pre-fill in their own builders (S9, S30);
# titles use the chat path.
# Kept out after evaluation: contradiction_judge (D29), source_digest (D30),
# companion_line (D33: copies its prompt's example line). reflection_label uses a
# flat prompt that never opens a think block and works as shipped (V49).
QWEN3_THINK_PREFILL_TASKS: frozenset[SidecarTask] = frozenset(
    {
        SidecarTask.ingest_blurb,  # D31, with the joined sample below
        SidecarTask.episode_summary,  # D32, with the small-talk guard in EnrichmentWorker
    }
)

# Plan S20 (V50, D31): the blurb reads up to this many characters of the document.
INGEST_BLURB_SAMPLE_CHARS = 2500


def build_ingest_blurb_sample(chunks: list[str], limit: int = INGEST_BLURB_SAMPLE_CHARS) -> str:
    """The first ingest chunks joined up to ``limit`` characters.

    A first chunk that is only a heading ("## Prerequisites") made the sidecar
    invent a generic blurb; joining the following chunks gives it the content.
    """
    parts: list[str] = []
    size = 0
    for chunk in chunks or []:
        text = (chunk or "").strip()
        if not text:
            continue
        parts.append(text)
        size += len(text) + 2
        if size >= limit:
            break
    return "\n\n".join(parts)[:limit]


def task_inference_params(task: SidecarTask) -> dict[str, Any]:
    defaults: dict[SidecarTask, dict[str, Any]] = {
        SidecarTask.title: {"max_tokens": 20, "temperature": 0.1},
        SidecarTask.contradiction_judge: {"max_tokens": 8, "temperature": 0.1},
        SidecarTask.reflection_label: {"max_tokens": 64, "temperature": 0.1},
        SidecarTask.episode_summary: {"max_tokens": 220, "temperature": 0.2},
        SidecarTask.query_rewrite: {"max_tokens": 120, "temperature": 0.15},
        SidecarTask.source_digest: {"max_tokens": 400, "temperature": 0.2},
        SidecarTask.ingest_blurb: {"max_tokens": 48, "temperature": 0.2},
        SidecarTask.companion_line: {"max_tokens": 64, "temperature": 0.35},
        # Two short lines (measured 5-23 tokens); greedy for replayable output.
        SidecarTask.query_slots: {"max_tokens": 32, "temperature": 0.0},
        # One word (S30: GUIDE / REFERENCE / RESEARCH); greedy for replayable output.
        SidecarTask.answer_type: {"max_tokens": 4, "temperature": 0.0},
    }
    return dict(defaults.get(task, {"max_tokens": 128, "temperature": 0.2}))


def build_prompt_for_task(
    task: SidecarTask,
    *,
    chat_format: str = "chatml",
    model_path: str = "",
    **kwargs: Any,
) -> str:
    prompt = _build_task_prompt(task, chat_format=chat_format, model_path=model_path, **kwargs)
    # One exit for every builder (companion lines have their own): the helper only
    # touches Qwen3 ChatML prompts that end at the assistant header (plan S19 / S20).
    if task in QWEN3_THINK_PREFILL_TASKS and task != SidecarTask.title:
        prompt = prefill_qwen3_empty_think(prompt, chat_format, model_path)
    return prompt


def _build_task_prompt(
    task: SidecarTask,
    *,
    chat_format: str = "chatml",
    model_path: str = "",
    **kwargs: Any,
) -> str:
    def _prompt(system: str, user: str) -> str:
        return build_cognition_prompt(
            system, user, chat_format, model_path=model_path
        )

    def _finish(prebuilt: str) -> str:
        return apply_qwen3_no_think_to_prompt(prebuilt, model_path)

    if task == SidecarTask.title:
        user_prompt = (kwargs.get("user_prompt") or "").strip()
        assistant_reply = (kwargs.get("assistant_reply") or "").strip()
        system, user = build_title_task_parts(user_prompt, assistant_reply)
        return _prompt(system, user)

    if task == SidecarTask.query_slots:
        from core.query_slots_llm import build_slot_prompt

        return build_slot_prompt(
            history=kwargs.get("history") or [],
            prompt=str(kwargs.get("prompt") or ""),
            chat_format=chat_format,
            model_path=model_path,
        )

    if task == SidecarTask.answer_type:
        from core.answer_type_llm import build_answer_type_prompt

        return build_answer_type_prompt(
            question=str(kwargs.get("question") or ""),
            chat_format=chat_format,
            model_path=model_path,
        )

    if task == SidecarTask.contradiction_judge:
        old_s = (kwargs.get("old_content") or "").strip()
        new_s = (kwargs.get("new_content") or "").strip()
        system = (
            "Classify the relationship between two short facts ABOUT THE SAME USER. "
            "Respond with EXACTLY one word: duplicate, contradiction, or complement."
        )
        user = f"A: {old_s}\nB: {new_s}\n\nAnswer:"
        return _prompt(system, user)

    if task == SidecarTask.reflection_label:
        prebuilt = kwargs.get("prompt")
        if prebuilt:
            return _finish(str(prebuilt))
        return _prompt(
            "Return STRICT JSON: {\"label\": \"durable_user_fact|...\"}",
            (kwargs.get("content") or "")[:800],
        )

    if task == SidecarTask.episode_summary:
        prebuilt = kwargs.get("prompt")
        if prebuilt:
            return _finish(str(prebuilt))
        conversation = (kwargs.get("conversation") or "")[:6000]
        system = (
            "You are writing a single-paragraph summary of the recent conversation below.\n\n"
            "Goal: capture what the user was DOING or DECIDING in this session, so the "
            'assistant can later answer "what have we been working on?" or '
            '"recap this conversation".\n\n'
            "STRICT RULES:\n"
            "- One paragraph. <= 120 words. Plain English prose.\n"
            "- Describe the USER's project / goal / decisions / open questions. "
            "Never describe the assistant.\n"
            "- Never invent facts that are not in the conversation.\n"
            "- If the conversation is small talk, trivial, or has no narrative arc, "
            "output EXACTLY:\n"
            "  SUMMARY: SKIP\n"
            "  TOPICS:\n"
            "- Otherwise output EXACTLY this format (two labeled lines):\n\n"
            "SUMMARY: <one paragraph summary>\n"
            "TOPICS: <comma-separated short topic keywords>"
        )
        return _prompt(system, conversation)

    if task == SidecarTask.query_rewrite:
        original = (kwargs.get("original_query") or "").strip()
        entity = (kwargs.get("topic") or "").strip()
        aspect = (kwargs.get("active_aspect") or "").strip()
        kind = (kwargs.get("follow_up_kind") or "none").strip()
        tail = (kwargs.get("history_tail") or "").strip()[:1200]
        tentative_route = (kwargs.get("tentative_route") or "none").strip().lower()
        retrieval_query = (kwargs.get("retrieval_query") or original).strip()
        system = (
            "Expand deictic follow-up queries using the conversation entity ONLY. "
            "The entity is the durable subject (city, person, game); the aspect is "
            "the current facet being discussed. Do NOT invent names or latch onto "
            "examples from prior assistant replies. "
            "tentative_route and retrieval_query are read-only context from the "
            "cognitive router — do NOT override routing; only improve the search query. "
            "If unsure, set expanded_query to the original and confidence below 0.5. "
            "recommended_target is optional telemetry (chat|memory|rag|web); "
            "echo tentative_route when unsure. "
            "Return STRICT JSON only: "
            '{"expanded_query":"...","confidence":0.0,'
            '"topic_source":"discourse_state|none",'
            '"recommended_target":"chat|memory|rag|web|none"}'
        )
        aspect_line = f"current_aspect: {aspect}\n" if aspect else ""
        user = (
            f"original_query: {original}\n"
            f"retrieval_query: {retrieval_query}\n"
            f"tentative_route: {tentative_route}\n"
            f"conversation_entity: {entity or '(none)'}\n"
            f"{aspect_line}"
            f"follow_up_kind: {kind}\n"
            f"recent_turns:\n{tail}"
        )
        return _prompt(system, user)

    if task == SidecarTask.source_digest:
        sources_text = (kwargs.get("sources_text") or "").strip()[:8000]
        system = (
            "Compress retrieval sources into claim-oriented bullets. "
            "Keep each source citation id [N] from the input. "
            "One or two bullets per source. No prose outside bullets."
        )
        return _prompt(system, sources_text)

    if task == SidecarTask.ingest_blurb:
        sample = (kwargs.get("sample_text") or "").strip()[:INGEST_BLURB_SAMPLE_CHARS]
        system = (
            "Write ONE sentence describing what this document is about. "
            "No quotes. No markdown. Under 30 words."
        )
        return _prompt(system, sample)

    if task == SidecarTask.companion_line:
        from core import app_settings

        payload = dict(kwargs)
        if payload.get("expression_level") is not None or payload.get("thought"):
            from core.companion_cognition.expression_prompts import build_companion_line_prompt_v2

            return build_companion_line_prompt_v2(
                chat_format=chat_format,
                model_path=model_path,
                payload=payload,
                trait_preset=kwargs.get("trait_preset")
                or app_settings.get_companion_verbal_trait_preset(),
                user_system_prompt=kwargs.get("user_system_prompt")
                or app_settings.get_companion_verbal_system_prompt(),
            )

        return build_companion_line_prompt(
            chat_format=chat_format,
            model_path=model_path,
            trait_preset=kwargs.get("trait_preset")
            or app_settings.get_companion_verbal_trait_preset(),
            user_system_prompt=kwargs.get("user_system_prompt")
            or app_settings.get_companion_verbal_system_prompt(),
            trigger=str(kwargs.get("trigger") or "idle"),
            file_count=kwargs.get("file_count"),
            filename=kwargs.get("filename"),
            basename=kwargs.get("basename"),
        )

    return _prompt("Respond concisely.", str(kwargs))


def _normalize_sidecar_completion_text(raw: str) -> str:
    return strip_reasoning_blocks_from_text((raw or "").strip())


_POST_THINK_TAIL_RE = re.compile(
    r"(?is)</(?:redacted_)?think(?:ing)?>\s*(.+)$"
)
_THINK_INTERIOR_RE = re.compile(
    r"(?is)<(?:redacted_)?think(?:ing)?>\s*(.*?)(?:</(?:redacted_)?think(?:ing)?>|$)"
)
_TITLE_WORD_RE = re.compile(r"[\w']+", re.UNICODE)
# Meta commentary about the titling task ("The user wants a title about...", "Here
# is a title"), matched as a phrase at the start of the line. Single words such as
# user, message, engine, output or extract are ordinary topic words ("User
# Authentication", "Search Engine Optimization", "Extract Text from PDF").
_META_TITLE_LINE = re.compile(
    r"(?i)^(?:"
    r"(?:the\s+)?user(?:'s)?\s+(?:asks?|asked|wants?|wanted|is|was|needs?|requests?|"
    r"requested|says?|said|would|seems|might)\b|"
    r"(?:this|the)\s+(?:conversation|chat|exchange|message)\b|"
    r"here(?:'s|\s+is|\s+are)\b|"
    r"(?:sure|okay|ok)\b"
    r")"
)
# A one-word "title" that is only a word about the task itself.
_META_TITLE_WORDS = frozenset({
    "title", "titling", "untitled", "output", "response", "respond", "none", "null",
    "unknown", "topic", "conversation", "chat", "user", "assistant", "message",
})
# A leading label the model sometimes adds ("Title: Sourdough Basics").
_TITLE_LABEL_PREFIX_RE = re.compile(r"(?i)^(?:(?:suggested|chat|conversation)\s+)?title\s*:\s*")
# Markdown heading / bullet / list marker in front of the title.
_TITLE_LINE_MARKER_RE = re.compile(r"^(?:#{1,6}|[*\-•>]|\d{1,2}[.)])\s+")
# A single quote that is not inside a word (inside: Python's, don't).
_TITLE_EDGE_QUOTE_RE = re.compile(r"(?<![\w])['‘’]|['‘’](?![\w])")
# A title that ends on one of these was cut off mid-phrase ("Taxes a Broad Topic a").
_TITLE_DANGLING_END_WORDS = frozenset({
    "a", "an", "the", "of", "for", "to", "and", "or", "with", "in", "on", "at", "by",
    "from", "is", "are",
})
# Lower-case in display title case unless first (English minor words).
_TITLE_DISPLAY_LOWER_WORDS = frozenset({
    "a", "an", "the", "and", "or", "nor", "of", "in", "on", "at", "by", "for", "to",
    "via", "vs", "vs.", "with", "from", "into", "per",
})
# First words of a request or question: a short prompt starting with one of these
# is a request, not a topic label ("Tell me about black holes").
_REQUEST_LEAD_WORDS = frozenset({
    "can", "could", "would", "will", "please", "how", "what", "what's", "whats", "why",
    "when", "where", "who", "which", "is", "are", "do", "does", "did", "should", "write",
    "tell", "give", "explain", "help", "show", "make", "create", "generate", "draft",
    "describe", "list", "i", "i'm", "im", "my", "we", "hey", "hi", "hello", "thanks",
})
_TITLE_USER_MAX_CHARS = 1200
_TITLE_ASSISTANT_MAX_CHARS = 600
_WEB_META_PREFIX_RE = re.compile(
    r"^(?:(?:can|could|would)\s+you\s+(?:please\s+)?)?"
    r"(?:please\s+)?"
    r"(?:"
    r"look(?:\s+\w+){0,3}\s+online(?:\s+for)?|"
    r"search(?:\s+(?:the\s+)?(?:web|internet))(?:\s+for)?|"
    r"(?:check|find)(?:\s+\w+){0,2}\s+"
    r"(?:on\s+(?:the\s+)?(?:web|internet)|(?:the\s+)?(?:web|internet)\s+for)"
    r")\s*[:,\-]?\s*",
    re.IGNORECASE,
)
_WH_LEAD_RE = re.compile(
    r"^(?:which|what|who|when|where|how many|how much)\s+",
    re.IGNORECASE,
)
_QUESTION_EVENT_OF_RE = re.compile(
    r"\b(?:day|game|match|round|final|finals|series|stage)\s+of\s+(?:the\s+)?(.+)$",
    re.IGNORECASE,
)
_WEB_META_PROMPT_RE = re.compile(
    r"\b(?:"
    r"look(?:\s+\w+){0,3}\s+online|"
    r"search(?:\s+(?:the\s+)?(?:web|internet))|"
    r"(?:check|find)(?:\s+\w+){0,2}\s+(?:on\s+)?(?:the\s+)?(?:web|internet)"
    r")\b",
    re.IGNORECASE,
)
_ASSISTANT_ANSWER_VERBS = frozenset({
    "defeated", "won", "lost", "beat", "beats", "scored", "clinched", "advanced",
})
TITLE_SYSTEM_PROMPT = (
    "You name chat conversations for a sidebar history list. Read the user's "
    "first message and the assistant's reply, then write a short topic label "
    "for the SUBJECT — like a folder name, not a sentence. "
    "Name the topic, not the assignment: ignore word counts, format requirements, "
    "and task verbs (write, essay, comprehensive, draft). "
    "Use the core topic name when obvious (e.g. Lord of the Rings, "
    "Nginx Reverse Proxy, Human Problem Solving). "
    "Examples: "
    "'Write a 1000-word essay on climate change' → Climate Change; "
    "'Draft a scholarly paper on quantum tunneling' → Quantum Tunneling; "
    "'Steelman both sides: \"Remote work always hurts productivity\"' → "
    "Remote Work Productivity. "
    "For debate or devil's-advocate prompts, name the neutral TOPIC under "
    "discussion — not one side's thesis, not the assistant's opening sentence. "
    "Do not describe plot, list characters, or write meta commentary. "
    "Keep specific names as written — products, tools, people, places, acronyms "
    "and versions ('Should I learn Svelte or Vue first?' → Svelte vs Vue). "
    "Never use one generic word such as Help or Question: name what the user "
    "is asking about. "
    "Output exactly one title.\n"
    "Requirements:\n"
    "- 2–6 words\n"
    "- no punctuation\n"
    "- no explanation\n"
    "- no markdown\n"
    "- no quotes"
)
# Last line of the title request. "Naming its topic" stops one-word titles such as
# "Help"; adding a word count here made titles shorter and vaguer (barrage V8).
TITLE_CLOSING_INSTRUCTION = (
    "Write the sidebar title for the conversation above, naming its topic. "
    "Reply with the title only."
)
_TITLE_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "is", "are", "was", "were", "be", "been", "being", "do", "does", "did",
    "can", "could", "would", "should", "will", "shall", "may", "might", "must",
    "i", "me", "my", "we", "our", "you", "your", "he", "she", "it", "they",
    "this", "that", "these", "those", "what", "which", "who", "whom", "whose",
    "when", "where", "why", "how", "please", "help", "tell", "explain", "show",
    "write", "give", "make", "need", "want", "like", "just", "also", "about",
    "generate", "comprehensive", "detailed", "overview", "summary", "story",
})
# Verbs that mark a plot / content description ("The story follows Frodo...").
# Words that are just as often plural nouns (features, details, covers, walks,
# starts, outlines) are left out: "Python 3.13 New Features" is a title.
_TITLE_FRAGMENT_VERBS = frozenset({
    "follows", "explains", "describes", "discusses", "explores",
    "begins", "tells", "summarizes",
    "lets", "involves", "centers", "focuses", "revolves",
})
_TITLE_SMALL_WORDS = frozenset({"of", "the", "and", "in", "a", "an", "for", "to"})
_OF_THE_PHRASE_RE = re.compile(
    r"\b([A-Z][\w']+\s+of\s+the\s+[A-Z][\w']+(?:\s+[A-Z][\w']+)?)\b"
)
_PHRASE_LEAD_SKIP = frozenset({
    "generate", "comprehensive", "detailed", "explanation", "overview", "summary",
    "describe", "discuss", "tell", "write", "give", "provide", "create",
})
_TITLE_INSTRUCTION_WORDS = frozenset({
    "essay", "scholarly", "comprehensive", "least", "words", "word", "pages", "page",
    "minimum", "maximum", "paragraph", "paragraphs", "draft", "approximately",
    "roughly", "assignment", "paper",
})
_TITLE_TASK_VERBS = frozenset({
    "write", "compose", "draft", "generate", "create", "produce", "prepare",
})
_TITLE_FORMAT_CUES = frozenset({
    "words", "word", "pages", "page", "least", "minimum", "essay", "paper",
})
_SUBJECT_CLAUSE_RE = re.compile(
    r"\b(?:on|about|regarding|concerning)\s+(.+)$",
    re.IGNORECASE | re.DOTALL,
)
_EXPLAIN_TOPIC_RE = re.compile(
    r"\b(?:"
    r"explain(?:\s+to\s+me)?|tell\s+me\s+about|describe|"
    r"what\s+is|what's|what\s+are|how\s+does|how\s+do"
    r")\s+(.+)$",
    re.IGNORECASE | re.DOTALL,
)
_TOPIC_TAIL_GENERIC = frozenset({
    "work", "works", "function", "mean", "means", "do", "does",
})
_QUOTED_TOPIC_RE = re.compile(
    r'"([^"]{3,120})"|\'([^\']{3,120})\'|“([^”]{3,120})”|‘([^’]{3,120})’'
)
_DEBATE_STYLE_RE = re.compile(
    r"\b(?:"
    r"devil'?s\s+advocate|steelman(?:ing)?|both\s+sides|counter-?argument|"
    r"argue\s+(?:for\s+and\s+against|both\s+sides)|debate\s+(?:the|this|whether)"
    r")\b",
    re.IGNORECASE,
)
_STANCE_MODIFIER_WORDS = frozenset({
    "always", "never", "indeed", "only", "must", "cannot", "can't", "clearly",
    "obviously", "simply", "just", "truly", "really",
})
_STANCE_VERB_WORDS = frozenset({
    "hurts", "hurt", "helps", "help", "kills", "kill", "ruins", "ruin",
    "destroys", "destroy", "boosts", "boost", "improves", "improve",
    "harms", "harm", "damages", "damage",
})
_MARKDOWN_HEADING_RE = re.compile(r"^#+\s+(.+)$", re.MULTILINE)
_TITLE_MIN_ACCEPT_SCORE = 4.0
_TITLE_SOURCE_BASE_SCORE: dict[str, float] = {
    "quoted_topic": 12.5,
    "assistant_heading": 12.0,
    "subject_clause": 11.0,
    "user_explain_phrase": 10.5,
    "subject_clause_snippet": 10.0,
    "assistant_proper_phrase": 9.0,
    "assistant_topic": 7.0,
    "sidecar_proper_phrase": 6.0,
    "sidecar_line": 5.0,
    "user_proper_phrase": 4.0,
    "post_think_tail": 4.0,
    "think_interior": 2.0,
    "sidecar_coerced": 1.0,
    "user_topic": 1.0,
    "question_core_topic": 11.5,
}


def normalize_title_user_prompt(user_prompt: str) -> str:
    """Strip composer @ tokens and web-search meta phrasing before titling.

    Titling-owned preprocessing: callers may pass raw DB composer text; every
    production boundary (``SidecarLlmWorker._do_title``, ``run_title_generation``)
    and parse helper must route through this function — not ``parse_composer_input``.
    """
    from core.composer_attachments import strip_tokens_for_display

    text = strip_tokens_for_display(user_prompt or "")
    text = _WEB_META_PREFIX_RE.sub("", text).strip()
    return text


def format_title_exchange_context(
    user_prompt: str,
    assistant_reply: str = "",
) -> str:
    """Bounded first-turn context for sidecar titling."""
    user = normalize_title_user_prompt(user_prompt)
    assistant = (assistant_reply or "").strip()
    parts: list[str] = []
    if user:
        parts.append(f"User: {user[:_TITLE_USER_MAX_CHARS]}")
    if assistant:
        parts.append(f"Assistant: {assistant[:_TITLE_ASSISTANT_MAX_CHARS]}")
    return "\n\n".join(parts) if parts else user


def build_title_task_parts(
    user_prompt: str,
    assistant_reply: str = "",
    *,
    context_mode: str = "full",
) -> tuple[str, str]:
    """System + user content for titling (supports user-only context experiments).

    The exchange is fenced and followed by the instruction, so the model titles
    the chat instead of answering or continuing it (title barrage, step 5).
    """
    mode = (context_mode or "full").strip().lower()
    normalized_user = normalize_title_user_prompt(user_prompt)
    if mode in ("user_only", "user-only", "user"):
        exchange = f"User: {normalized_user[:_TITLE_USER_MAX_CHARS]}"
    else:
        exchange = format_title_exchange_context(normalized_user, assistant_reply)
    user_content = f"<conversation>\n{exchange}\n</conversation>\n\n{TITLE_CLOSING_INSTRUCTION}"
    return TITLE_SYSTEM_PROMPT, user_content


@dataclass
class TitleParseInstrumentation:
    """Observability for title post-processing without changing selection logic."""

    raw_output: str = ""
    cleaned_output: str = ""
    had_think_block: bool = False
    think_block_stripped: bool = False
    candidates: list[dict[str, str]] = field(default_factory=list)
    selection: dict[str, Any] = field(default_factory=dict)
    final_title: str = ""


def instrument_title_parse(
    raw: str,
    *,
    user_prompt: str = "",
    assistant_reply: str = "",
) -> TitleParseInstrumentation:
    """Run existing title finalize pipeline and capture diagnostic metadata."""
    user_prompt = normalize_title_user_prompt(user_prompt)
    raw_s = (raw or "").strip()
    had_think = bool(
        _THINK_INTERIOR_RE.search(raw_s)
        or re.search(r"<\s*/?\s*(?:redacted_)?think(?:ing)?>", raw_s, re.IGNORECASE)
    )
    cleaned = _normalize_sidecar_completion_text(raw_s)
    think_stripped = had_think and cleaned != raw_s

    candidates_raw = _collect_title_candidates(
        raw_s,
        user_prompt=user_prompt,
        assistant_reply=assistant_reply,
    )
    candidates = [{"title": t, "source": s} for t, s in candidates_raw]

    title, selection = _finalize_title_text(
        raw_s,
        user_prompt=user_prompt,
        assistant_reply=assistant_reply,
    )
    return TitleParseInstrumentation(
        raw_output=raw_s,
        cleaned_output=cleaned,
        had_think_block=had_think,
        think_block_stripped=think_stripped,
        candidates=candidates,
        selection=selection.to_dict(),
        final_title=title,
    )


def _normalize_title_compare(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip(" \"'.,!?;:")


def _prompt_is_title_like(user_prompt: str) -> bool:
    """A short topic label ("Sourdough starter tips", "taxes"), not a request or question.

    Such a prompt is already a good title, so the model repeating it is fine.
    """
    text = (user_prompt or "").strip()
    words = [w.lower() for w in _TITLE_WORD_RE.findall(text)]
    if not 1 <= len(words) <= 6 or "?" in text or "\n" in text:
        return False
    return words[0] not in _REQUEST_LEAD_WORDS


def _title_is_verbatim_of_prompt(title: str, user_prompt: str) -> bool:
    title_norm = _normalize_title_compare(title)
    prompt_norm = _normalize_title_compare(user_prompt)
    if not title_norm or not prompt_norm:
        return False
    if _prompt_is_title_like(user_prompt):
        return False
    if title_norm == prompt_norm:
        return True
    title_words = _TITLE_WORD_RE.findall(title_norm)
    prompt_words = _TITLE_WORD_RE.findall(prompt_norm)
    # Reject long openings copied from the user message, not short embedded topic names.
    if len(title_words) >= 5 and title_words == prompt_words[: len(title_words)]:
        return True
    if len(title_norm) >= max(24, int(len(prompt_norm) * 0.65)):
        if title_norm in prompt_norm or prompt_norm.startswith(title_norm):
            return True
    return False


def _contains_title_fragment_verb(text: str) -> bool:
    words = {w.lower() for w in _TITLE_WORD_RE.findall(text or "")}
    return bool(words & _TITLE_FRAGMENT_VERBS)


def _format_title_word(word: str, *, first: bool) -> str:
    """Title-case one word without touching words that already carry capitals.

    ``str.capitalize`` lower-cased the rest of the word: NASA → Nasa, iPhone →
    Iphone, macOS → Macos, TCP → Tcp. Only all-lower-case words are changed here.
    """
    if any(c.isupper() for c in word):
        return word
    # Identifiers and file-like names keep their spelling (unique_ptr, node.js, fetch()).
    if any(c in word for c in "_/()`@#") or re.search(r"\w\.\w", word):
        return word
    if not first and word in _TITLE_DISPLAY_LOWER_WORDS:
        return word
    parts = word.split("-")
    out = [parts[0][:1].upper() + parts[0][1:]]
    for part in parts[1:]:
        out.append(part if part in _TITLE_DISPLAY_LOWER_WORDS else part[:1].upper() + part[1:])
    return "-".join(out)


def _format_title_display(line: str) -> str:
    words = line.split()
    return " ".join(_format_title_word(w, first=(i == 0)) for i, w in enumerate(words))


def _title_from_proper_phrases(text: str) -> str:
    candidates: list[tuple[str, int]] = []
    for match in _OF_THE_PHRASE_RE.finditer(text or ""):
        phrase = re.sub(r"\s+", " ", match.group(1)).strip(" \"'.,!?;:")
        lead = phrase.split()[0].lower() if phrase else ""
        if lead in _PHRASE_LEAD_SKIP:
            continue
        polished = _polish_title_candidate(phrase)
        if polished:
            candidates.append((polished, len(polished.split())))
    if not candidates:
        return ""
    candidates.sort(key=lambda item: (-item[1], item[0]))
    return candidates[0][0]


def _topic_words_from_text(text: str, *, max_words: int = 5) -> list[str]:
    text = (text or "").strip()
    for match in _OF_THE_PHRASE_RE.finditer(text):
        phrase_words = _TITLE_WORD_RE.findall(match.group(1))
        if 2 <= len(phrase_words) <= max_words:
            return phrase_words[:max_words]

    words = _TITLE_WORD_RE.findall(text)
    picked: list[str] = []
    i = 0
    while i < len(words) and len(picked) < max_words:
        word = words[i]
        low = word.lower()
        if low in _TITLE_STOPWORDS:
            if (
                low in _TITLE_SMALL_WORDS
                and picked
                and i + 1 < len(words)
                and words[i + 1].lower() not in _TITLE_STOPWORDS
            ):
                picked.append(word)
            i += 1
            continue
        if low in _TITLE_FRAGMENT_VERBS:
            i += 1
            continue
        picked.append(word)
        i += 1
    if len(picked) < 2:
        picked = [w for w in words if w.lower() not in _TITLE_STOPWORDS][:max_words]
    if len(picked) < 2:
        picked = words[:max_words]
    return picked[:max_words]


def _is_technical_single_token_title(line: str) -> bool:
    """Allow one-token labels for tech terms (OAuth, Redis, TCP/IP)."""
    token = (line or "").strip()
    if not token or " " in token:
        return False
    if token.lower() in _META_TITLE_WORDS:
        return False
    if _contains_title_fragment_verb(token):
        return False

    if "/" in token:
        parts = [part for part in token.split("/") if part]
        if not parts or len(parts) > 3:
            return False
        for part in parts:
            if not re.match(r"^[\w']+$", part):
                return False
            low = part.lower()
            if low in _TITLE_STOPWORDS or low in _TITLE_INSTRUCTION_WORDS:
                return False
        return True

    words = _TITLE_WORD_RE.findall(token)
    if len(words) != 1:
        return False
    word = words[0]
    if len(word) < 2:
        return False
    low = word.lower()
    if low in _TITLE_STOPWORDS or low in _TITLE_INSTRUCTION_WORDS:
        return False
    if any(c.isupper() for c in word[1:]):
        return True
    if word.isupper() and len(word) >= 2:
        return True
    # A plain word of 4+ letters ("Taxes", or "taxes" when the model skips the capital).
    # ASCII only: a run of CJK text is usually the model answering (a translation).
    return len(word) >= 4 and (word[0].isupper() or (word.isascii() and word.isalpha()))


def _format_single_token_title(line: str) -> str:
    token = (line or "").strip()
    if any(c.isupper() for c in token) and any(c.islower() for c in token):
        return token
    if token.isupper():
        return token
    if "/" in token:
        parts = token.split("/")
        formatted: list[str] = []
        for part in parts:
            if part.isupper() or (len(part) <= 4 and part.isalpha()):
                formatted.append(part.upper())
            else:
                formatted.append(part.capitalize())
        return "/".join(formatted)
    return token.capitalize()


def _clean_title_line(candidate: str) -> str:
    """Strip decoration around a title; keep apostrophes inside words (Python's GIL)."""
    line = (candidate or "").replace('"', "").replace("“", "").replace("”", "")
    line = line.replace("**", "").replace("`", "")
    line = _TITLE_EDGE_QUOTE_RE.sub("", line)
    line = re.sub(r"\s+", " ", line).strip()
    line = _TITLE_LINE_MARKER_RE.sub("", line)
    line = _TITLE_LABEL_PREFIX_RE.sub("", line).strip()
    line = line.rstrip(",;:!?").rstrip()
    # A trailing full stop goes, unless it ends an abbreviation (D.C., U.S.).
    if line.endswith(".") and "." not in line.split()[-1][:-1]:
        line = line[:-1].rstrip()
    return line


def _polish_title_candidate(candidate: str) -> str:
    if re.search(r"<\s*/?\s*think", candidate or "", re.IGNORECASE):
        return ""
    line = _clean_title_line(candidate)
    if not line:
        return ""
    words = line.split()
    if len(words) == 1:
        if _is_technical_single_token_title(line):
            return _format_single_token_title(line)
        return ""
    if len(words) < 2 or len(words) > 8:
        return ""
    if _META_TITLE_LINE.search(line):
        return ""
    if _contains_title_fragment_verb(line):
        return ""
    if words[-1].lower() in _TITLE_DANGLING_END_WORDS:
        return ""
    return _format_title_display(line)


def _is_task_wrapper_prompt(user_prompt: str) -> bool:
    words = {w.lower() for w in _TITLE_WORD_RE.findall(user_prompt or "")}
    if not words & _TITLE_TASK_VERBS:
        return False
    if words & _TITLE_FORMAT_CUES:
        return True
    return bool(_SUBJECT_CLAUSE_RE.search(user_prompt or ""))


def _subject_clause_from_user_prompt(user_prompt: str) -> str:
    text = (user_prompt or "").strip()
    match = _SUBJECT_CLAUSE_RE.search(text)
    if not match:
        return ""
    clause = match.group(1).strip().strip(".,!?;:\"'")
    if len(clause) > 96:
        clause = clause[:96].rsplit(" ", 1)[0] or clause[:96]
    return clause


def _user_topic_phrase_from_prompt(user_prompt: str) -> str:
    """Trailing topic from explain / tell-me / what-is style user prompts."""
    text = (user_prompt or "").strip()
    match = _EXPLAIN_TOPIC_RE.search(text)
    if not match:
        return ""
    clause = match.group(1).strip().strip(".,!?;:\"'")
    if len(clause) > 96:
        clause = clause[:96].rsplit(" ", 1)[0] or clause[:96]
    return clause


def _is_debate_style_prompt(user_prompt: str) -> bool:
    return bool(_DEBATE_STYLE_RE.search(user_prompt or ""))


def _quoted_topic_from_user_prompt(user_prompt: str) -> str:
    """Extract the thesis/topic from quoted text in rhetoric or debate prompts."""
    matches: list[str] = []
    for match in _QUOTED_TOPIC_RE.finditer(user_prompt or ""):
        text = next(group for group in match.groups() if group)
        cleaned = text.strip().strip(".,!?;:")
        if cleaned:
            matches.append(cleaned)
    if not matches:
        return ""
    return max(matches, key=len)


def _neutralize_stance_phrasing(text: str, *, max_words: int = 5) -> str:
    """Drop one-sided stance words so debate topics become neutral labels."""
    words = _TITLE_WORD_RE.findall(text or "")
    if not words:
        return ""
    filtered = [
        word
        for word in words
        if word.lower() not in _STANCE_MODIFIER_WORDS
        and word.lower() not in _STANCE_VERB_WORDS
    ]
    picked = filtered if len(filtered) >= 2 else words
    return " ".join(picked[:max_words])


def _title_has_stance_framing(title: str) -> bool:
    words = {w.lower() for w in _TITLE_WORD_RE.findall(title or "")}
    return bool(words & (_STANCE_MODIFIER_WORDS | _STANCE_VERB_WORDS))


def _assistant_opening_sentence(assistant_reply: str) -> str:
    text = (assistant_reply or "").strip()
    if not text:
        return ""
    end = text.find(".")
    if end == -1:
        return text[:160]
    return text[: end + 1]


def _title_is_assistant_opening_echo(
    title: str,
    *,
    assistant_reply: str = "",
) -> bool:
    """Reject titles that mirror the assistant's opening thesis sentence."""
    if not _title_has_stance_framing(title):
        return False
    opening = _assistant_opening_sentence(assistant_reply)
    if not opening:
        return False
    title_words = [
        w.lower()
        for w in _TITLE_WORD_RE.findall(title or "")
        if w.lower() not in _TITLE_STOPWORDS
    ]
    if len(title_words) < 2:
        return False
    opening_words = {
        w.lower()
        for w in _TITLE_WORD_RE.findall(opening)
        if w.lower() not in _TITLE_STOPWORDS
    }
    overlap = len(set(title_words) & opening_words)
    return overlap >= 2


def _title_is_incomplete_vs_user_topic(title: str, user_prompt: str) -> bool:
    """Reject a one-word title that only names the first word of a richer user topic."""
    title_words = _TITLE_WORD_RE.findall(title or "")
    if len(title_words) != 1:
        return False
    topic_words = _topic_words_from_text(user_prompt, max_words=6)
    if len(topic_words) < 2:
        return False
    if topic_words[1].lower() in _TOPIC_TAIL_GENERIC:
        return False
    title_norm = title_words[0].lower().rstrip("s")
    first_norm = topic_words[0].lower().rstrip("s")
    return title_norm == first_norm


def _title_from_markdown_heading(text: str) -> str:
    for match in _MARKDOWN_HEADING_RE.finditer(text or ""):
        heading = re.sub(r"\s+", " ", match.group(1)).strip(" \"'.,!?;:")
        if heading:
            return heading
    return ""


def _is_web_meta_prompt(user_prompt: str) -> bool:
    return bool(_WEB_META_PROMPT_RE.search(user_prompt or ""))


def _title_looks_like_answer_snippet(title: str) -> bool:
    words = {w.lower() for w in _TITLE_WORD_RE.findall(title or "")}
    return bool(words & _ASSISTANT_ANSWER_VERBS)


def _core_topic_from_question(user_prompt: str) -> str:
    """Extract a sidebar topic from wh-questions after web/meta prefixes are stripped."""
    text = (user_prompt or "").strip().rstrip("?").strip()
    if not text:
        return ""

    labeled = _title_from_proper_phrases(text)
    if labeled:
        return labeled

    event_match = _QUESTION_EVENT_OF_RE.search(text)
    if event_match:
        clause = event_match.group(1).strip().strip(".,!?;:\"'")
        clause = re.sub(r"\b(?:this|that)\s+year\b", "", clause, flags=re.IGNORECASE).strip()
        labeled = _title_from_proper_phrases(clause)
        if labeled:
            return labeled
        topic_words = _topic_words_from_text(clause, max_words=4)
        if len(topic_words) >= 2:
            return " ".join(topic_words)

    wh_stripped = _WH_LEAD_RE.sub("", text).strip()
    if wh_stripped and wh_stripped != text:
        labeled = _title_from_proper_phrases(wh_stripped)
        if labeled:
            return labeled

    return ""


def _title_has_web_meta_framing(title: str) -> bool:
    """Reject fallback titles that echo web-search request phrasing."""
    words = [w.lower() for w in _TITLE_WORD_RE.findall(title or "")]
    if len(words) < 2:
        return False
    if words[0] in {"look", "search", "check", "find"} and words[1] in {
        "online",
        "the",
        "web",
        "internet",
        "on",
    }:
        return True
    # "Search For ...", "Web Search ...", "Online Lookup ..." echo the request; a
    # topic that merely starts with one of these words does not ("Search Engine
    # Optimization", "Web Development", "Online Banking").
    if words[0] == "search" and words[1] in {"for", "about", "results", "query"}:
        return True
    if words[0] in {"web", "internet", "online"} and words[1] in {
        "search", "searches", "lookup", "results", "query",
    }:
        return True
    return False


def _title_is_instruction_like(title: str) -> bool:
    """Reject essay/format-assignment titles, not bare years or numbered standards."""
    words = [w.lower() for w in _TITLE_WORD_RE.findall(title or "")]
    instruction_count = sum(1 for word in words if word in _TITLE_INSTRUCTION_WORDS)
    if instruction_count >= 2:
        return True
    if re.search(r"\b\d+\s*(?:words?|pages?|paragraphs?)\b", title or "", re.IGNORECASE):
        return True
    if re.search(
        r"\b(?:least|minimum|maximum|approximately|roughly)\s+\d",
        title or "",
        re.IGNORECASE,
    ):
        return True
    if instruction_count >= 1 and re.search(
        r"\b\d{3,}\s*(?:words?|pages?|paragraphs?)\b",
        title or "",
        re.IGNORECASE,
    ):
        return True
    return False


def _prepare_title_candidate(
    candidate: str,
    *,
    user_prompt: str,
    assistant_reply: str = "",
) -> str:
    polished = _polish_title_candidate(candidate)
    if not polished:
        return ""
    if _title_is_verbatim_of_prompt(polished, user_prompt):
        return ""
    if _title_is_instruction_like(polished):
        return ""
    if _title_is_incomplete_vs_user_topic(polished, user_prompt):
        return ""
    if _title_has_stance_framing(polished) and _is_debate_style_prompt(user_prompt):
        return ""
    if _title_is_assistant_opening_echo(
        polished,
        assistant_reply=assistant_reply,
    ):
        return ""
    if _title_has_web_meta_framing(polished):
        return ""
    return polished


def _score_title_candidate(
    title: str,
    *,
    source: str,
    user_prompt: str,
    assistant_reply: str,
    task_wrapper: bool,
) -> float:
    score = _TITLE_SOURCE_BASE_SCORE.get(source, 0.0)
    words = [w.lower() for w in _TITLE_WORD_RE.findall(title)]
    word_count = len(words)

    debate_prompt = _is_debate_style_prompt(user_prompt)
    quoted_topic = _quoted_topic_from_user_prompt(user_prompt)
    web_meta_prompt = _is_web_meta_prompt(user_prompt)

    if web_meta_prompt:
        if source == "user_topic":
            score -= 18.0
        elif source in {"subject_clause", "subject_clause_snippet", "user_explain_phrase"}:
            score += 8.0
        elif source == "question_core_topic":
            score += 6.0
        if source == "assistant_topic" and _title_looks_like_answer_snippet(title):
            score -= 16.0

    if _title_has_web_meta_framing(title):
        score -= 20.0

    if task_wrapper:
        if source.startswith("assistant") or source == "assistant_heading":
            score += 8.0
        elif source.startswith("subject"):
            score += 10.0
        elif source == "user_topic":
            score -= 12.0
        elif source.startswith("sidecar"):
            score -= 6.0

    if debate_prompt:
        if source == "quoted_topic":
            score += 6.0
        elif source == "assistant_topic":
            score -= 18.0
        elif source == "user_topic":
            score -= 10.0
        elif source.startswith("sidecar") and _title_has_stance_framing(title):
            score -= 10.0
    elif quoted_topic and source == "assistant_topic":
        score -= 12.0

    if 2 <= word_count <= 5:
        score += 4.0
    elif word_count > 6:
        score -= 3.0

    instruction_in_title = sum(1 for word in words if word in _TITLE_INSTRUCTION_WORDS)
    for word in words:
        if word in _TITLE_INSTRUCTION_WORDS:
            score -= 10.0

    if instruction_in_title >= 1 and re.search(r"\d", title or ""):
        score -= 8.0
    elif re.search(r"\b\d+\s*(?:words?|pages?|paragraphs?)\b", title or "", re.IGNORECASE):
        score -= 12.0

    assistant_words = {
        w.lower()
        for w in _topic_words_from_text(assistant_reply, max_words=8)
    }
    title_words = set(words)
    overlap = len(title_words & assistant_words)
    if source not in {
        "assistant_topic",
        "assistant_proper_phrase",
        "assistant_heading",
    }:
        if overlap >= 2:
            score += 6.0
        elif overlap == 1:
            score += 2.0

    if task_wrapper and source.startswith("sidecar") and overlap == 0:
        score -= 8.0

    embedded = _title_from_proper_phrases(user_prompt)
    if source.startswith("sidecar") and embedded:
        if _normalize_title_compare(title) == _normalize_title_compare(embedded):
            score += 5.0

    return score


def _collect_title_candidates(
    raw_s: str,
    *,
    user_prompt: str,
    assistant_reply: str,
) -> list[tuple[str, str]]:
    by_key: dict[str, tuple[str, str]] = {}

    def add(raw: str, source: str) -> None:
        title = _prepare_title_candidate(
            raw,
            user_prompt=user_prompt,
            assistant_reply=assistant_reply,
        )
        if not title:
            return
        key = _normalize_title_compare(title)
        existing = by_key.get(key)
        if existing is not None and _TITLE_SOURCE_BASE_SCORE.get(source, 0) <= _TITLE_SOURCE_BASE_SCORE.get(
            existing[1], 0
        ):
            return
        by_key[key] = (title, source)

    subject_clause = _subject_clause_from_user_prompt(user_prompt)
    if subject_clause:
        add(subject_clause, "subject_clause")
        clause_words = _topic_words_from_text(subject_clause)
        if len(clause_words) >= 2:
            add(" ".join(clause_words), "subject_clause_snippet")

    quoted_topic = _quoted_topic_from_user_prompt(user_prompt)
    if quoted_topic:
        add(_neutralize_stance_phrasing(quoted_topic), "quoted_topic")
        add(quoted_topic, "quoted_topic")

    explain_phrase = _user_topic_phrase_from_prompt(user_prompt)
    if explain_phrase:
        add(explain_phrase, "user_explain_phrase")

    question_core = _core_topic_from_question(user_prompt)
    if question_core:
        add(question_core, "question_core_topic")

    heading = _title_from_markdown_heading(assistant_reply)
    if heading:
        add(heading, "assistant_heading")

    for source_text, source in (
        (assistant_reply, "assistant_proper_phrase"),
        (user_prompt, "user_proper_phrase"),
    ):
        labeled = _title_from_proper_phrases(source_text)
        if labeled:
            add(labeled, source)

    for source_text, source in (
        (assistant_reply, "assistant_topic"),
        (user_prompt, "user_topic"),
    ):
        topic_words = _topic_words_from_text(source_text)
        if len(topic_words) >= 2:
            snippet = " ".join(topic_words)
            if len(snippet) > 48:
                snippet = snippet[:48].rsplit(" ", 1)[0] or snippet[:48]
            add(snippet, source)

    if raw_s:
        cleaned = _normalize_sidecar_completion_text(raw_s)
        lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        for line in reversed(lines):
            add(line, "sidecar_line")
            labeled = _title_from_proper_phrases(line)
            if labeled:
                add(labeled, "sidecar_proper_phrase")
            coerced_words = _topic_words_from_text(line)
            if len(coerced_words) >= 2:
                add(" ".join(coerced_words), "sidecar_coerced")

        post_think = _title_from_post_think_tail(raw_s)
        if post_think:
            add(post_think, "post_think_tail")

        think_match = _THINK_INTERIOR_RE.search(raw_s)
        if think_match:
            interior_lines = [
                ln.strip()
                for ln in think_match.group(1).splitlines()
                if ln.strip()
            ]
            for line in sorted(interior_lines, key=lambda ln: len(ln.split())):
                add(line, "think_interior")

    return list(by_key.values())


def _select_best_title(
    candidates: list[tuple[str, str]],
    *,
    user_prompt: str,
    assistant_reply: str,
    path: str = "fallback_tournament",
) -> tuple[str, TitleSelectionDetail]:
    if not candidates:
        return "", TitleSelectionDetail(path=path)
    task_wrapper = _is_task_wrapper_prompt(user_prompt)
    scored: list[tuple[float, str, str]] = []
    for title, source in candidates:
        score = _score_title_candidate(
            title,
            source=source,
            user_prompt=user_prompt,
            assistant_reply=assistant_reply,
            task_wrapper=task_wrapper,
        )
        scored.append((score, title, source))
    scored.sort(key=lambda item: (-item[0], item[1]))
    if not scored or scored[0][0] < _TITLE_MIN_ACCEPT_SCORE:
        return "", TitleSelectionDetail(path=path)
    best_score, best_title, best_source = scored[0]
    runner_score, runner_title, runner_source = (
        scored[1] if len(scored) > 1 else (0.0, "", "")
    )
    return best_title, TitleSelectionDetail(
        winner=best_title,
        winner_source=best_source,
        winner_score=best_score,
        runner_up=runner_title,
        runner_up_source=runner_source,
        runner_up_score=runner_score,
        path=path,
    )


def _fallback_title_from_exchange(
    user_prompt: str,
    *,
    assistant_reply: str = "",
) -> tuple[str, TitleSelectionDetail]:
    candidates = _collect_title_candidates(
        "",
        user_prompt=user_prompt,
        assistant_reply=assistant_reply,
    )
    return _select_best_title(
        candidates,
        user_prompt=user_prompt,
        assistant_reply=assistant_reply,
        path="fallback_tournament",
    )


def _fallback_title_from_user_prompt(user_prompt: str) -> str:
    title, _detail = _fallback_title_from_exchange(user_prompt)
    return title


def _model_selection_detail(title: str, source: str) -> TitleSelectionDetail:
    return TitleSelectionDetail(
        winner=title,
        winner_source=source,
        path=source,
    )


def _title_from_post_think_tail(raw: str) -> str:
    m = _POST_THINK_TAIL_RE.search(raw or "")
    if not m:
        return ""
    lines = [ln.strip() for ln in m.group(1).splitlines() if ln.strip()]
    for line in reversed(lines):
        polished = _polish_title_candidate(line)
        if polished:
            return polished
    return ""


def _accept_title_candidate(
    candidate: str,
    *,
    user_prompt: str,
    assistant_reply: str = "",
) -> str:
    return _prepare_title_candidate(
        candidate,
        user_prompt=user_prompt,
        assistant_reply=assistant_reply,
    )


def _finalize_title_text(
    raw: str,
    *,
    user_prompt: str = "",
    assistant_reply: str = "",
) -> tuple[str, TitleSelectionDetail]:
    """Single-line title: validated model output first, heuristic tournament fallback."""
    user_prompt = normalize_title_user_prompt(user_prompt)
    raw_s = (raw or "").strip()
    if not raw_s:
        return _fallback_title_from_exchange(
            user_prompt,
            assistant_reply=assistant_reply,
        )

    cleaned = _normalize_sidecar_completion_text(raw_s)
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    for line in reversed(lines):
        accepted = _accept_title_candidate(
            line,
            user_prompt=user_prompt,
            assistant_reply=assistant_reply,
        )
        if accepted:
            return accepted, _model_selection_detail(accepted, "model_line")
        labeled = _title_from_proper_phrases(line)
        if labeled and not _title_is_verbatim_of_prompt(labeled, user_prompt):
            polished = _prepare_title_candidate(
                labeled,
                user_prompt=user_prompt,
                assistant_reply=assistant_reply,
            )
            if polished:
                return polished, _model_selection_detail(polished, "model_proper_phrase")
        coerced_words = _topic_words_from_text(line)
        if len(coerced_words) >= 2:
            coerced = _accept_title_candidate(
                " ".join(coerced_words),
                user_prompt=user_prompt,
                assistant_reply=assistant_reply,
            )
            if coerced:
                return coerced, _model_selection_detail(coerced, "model_coerced")

    post_think = _title_from_post_think_tail(raw_s)
    if post_think and not _title_is_verbatim_of_prompt(post_think, user_prompt):
        polished = _prepare_title_candidate(
            post_think,
            user_prompt=user_prompt,
            assistant_reply=assistant_reply,
        )
        if polished:
            return polished, _model_selection_detail(polished, "post_think_tail")

    quoted_topic = _quoted_topic_from_user_prompt(user_prompt)
    if quoted_topic:
        accepted = _accept_title_candidate(
            _neutralize_stance_phrasing(quoted_topic),
            user_prompt=user_prompt,
            assistant_reply=assistant_reply,
        )
        if accepted:
            return accepted, _model_selection_detail(accepted, "quoted_topic")

    explain_phrase = _user_topic_phrase_from_prompt(user_prompt)
    if explain_phrase:
        accepted = _accept_title_candidate(
            explain_phrase,
            user_prompt=user_prompt,
            assistant_reply=assistant_reply,
        )
        if accepted:
            return accepted, _model_selection_detail(accepted, "user_explain_phrase")

    return _fallback_title_from_exchange(
        user_prompt,
        assistant_reply=assistant_reply,
    )


def parse_task_output(task: SidecarTask, raw: str, **kwargs: Any) -> SidecarResult:
    raw_s = (raw or "").strip()
    if not raw_s:
        return SidecarResult(ok=False, error="empty_output", task=task)

    if task == SidecarTask.title:
        title, selection = _finalize_title_text(
            raw_s,
            user_prompt=str(kwargs.get("user_prompt") or ""),
            assistant_reply=str(kwargs.get("assistant_reply") or ""),
        )
        return SidecarResult(
            text=title,
            parsed={"title": title, "selection": selection.to_dict()},
            confidence=0.9 if title else 0.0,
            ok=bool(title),
            task=task,
        )

    text = _normalize_sidecar_completion_text(raw_s)
    if not text:
        return SidecarResult(ok=False, error="empty_output", task=task)

    if task == SidecarTask.contradiction_judge:
        low = text.lower()
        first = low.split()[0] if low else ""
        if first.startswith("duplicate") or "duplicate" in low:
            verdict = "duplicate"
        elif first.startswith("contradict") or "contradiction" in low:
            verdict = "contradiction"
        elif first.startswith("complement") or "complement" in low:
            verdict = "complement"
        else:
            verdict = "complement"
        return SidecarResult(
            text=verdict,
            parsed={"verdict": verdict},
            confidence=0.85,
            ok=True,
            task=task,
        )

    if task == SidecarTask.reflection_label:
        label = _parse_reflection_label(text)
        return SidecarResult(
            text=label,
            parsed={"label": label},
            confidence=0.8 if label != "unclear" else 0.3,
            ok=True,
            task=task,
        )

    if task == SidecarTask.episode_summary:
        summary, topics = _parse_episode_lines(text)
        return SidecarResult(
            text=text,
            parsed={"summary": summary, "topics": topics},
            confidence=0.75 if summary and summary.upper() != "SKIP" else 0.2,
            ok=bool(summary),
            task=task,
        )

    if task == SidecarTask.query_slots:
        from core.query_slots_llm import parse_slot_output

        slots = parse_slot_output(text)
        if slots is None:
            return SidecarResult(ok=False, error="parse_fail", task=task, text=text)
        return SidecarResult(
            text=text,
            parsed={"subject": slots.subject, "facet": slots.facet},
            confidence=0.5,
            ok=True,
            task=task,
        )

    if task == SidecarTask.answer_type:
        from core.answer_type_llm import parse_answer_type_output

        kind = parse_answer_type_output(text)
        if kind is None:
            return SidecarResult(ok=False, error="parse_fail", task=task, text=text)
        return SidecarResult(text=text, parsed={"answer_type": kind}, confidence=0.5, ok=True, task=task)

    if task == SidecarTask.query_rewrite:
        parsed = _parse_query_rewrite_json(text)
        if not parsed:
            return SidecarResult(ok=False, error="parse_fail", task=task, text=text)
        conf = float(parsed.get("confidence") or 0.0)
        return SidecarResult(
            text=str(parsed.get("expanded_query") or ""),
            parsed=parsed,
            confidence=conf,
            ok=True,
            task=task,
        )

    if task == SidecarTask.source_digest:
        if not _digest_preserves_citation_ids(text, kwargs.get("expected_ids") or []):
            return SidecarResult(ok=False, error="citation_ids_missing", task=task, text=text)
        return SidecarResult(
            text=text[:1200],
            parsed={"digest": text[:1200]},
            confidence=0.7,
            ok=True,
            task=task,
        )

    if task == SidecarTask.ingest_blurb:
        blurb = re.sub(r"\s+", " ", text).strip()[:300]
        return SidecarResult(
            text=blurb,
            parsed={"blurb": blurb},
            confidence=0.75 if len(blurb) > 10 else 0.2,
            ok=bool(blurb),
            task=task,
        )

    if task == SidecarTask.companion_line:
        trigger = str(kwargs.get("trigger") or "idle")
        parsed = _parse_companion_line_json(text)
        if not parsed:
            parsed = _parse_companion_line_fallback(text, trigger=trigger)
        if not parsed:
            return SidecarResult(ok=False, error="parse_fail", task=task, text=text)
        kind = str(parsed.get("kind") or "skip")
        line = str(parsed.get("line") or "").strip()
        if kind == "skip" or not line:
            return SidecarResult(
                text=line,
                parsed=parsed,
                confidence=0.0,
                ok=False,
                error="skip",
                task=task,
            )
        if not is_acceptable_companion_line(line):
            return SidecarResult(
                text=line,
                parsed=parsed,
                confidence=0.0,
                ok=False,
                error="low_quality",
                task=task,
            )
        conf = 0.7 if parsed.get("_strict_json") else 0.55
        return SidecarResult(
            text=line,
            parsed=parsed,
            confidence=conf,
            ok=True,
            task=task,
        )

    return SidecarResult(text=text, ok=bool(text), task=task, confidence=0.5)


def _parse_reflection_label(raw: str) -> str:
    match = re.search(r"\{[^{}]*\}", raw)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                label = str(obj.get("label") or "").strip().lower()
                if label in _VALID_REFLECTION_LABELS:
                    return label
        except Exception:
            pass
    lower = raw.lower()
    for label in _VALID_REFLECTION_LABELS:
        if label in lower:
            return label
    return "unclear"


def _parse_episode_lines(raw: str) -> tuple[str, list[str]]:
    text = raw.strip()
    summary = ""
    topics: list[str] = []
    m_sum = re.search(
        r"SUMMARY\s*:\s*(.*?)(?:\n\s*TOPICS\s*:|$)",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if m_sum:
        summary = re.sub(r"\s+", " ", m_sum.group(1)).strip()
    m_top = re.search(r"TOPICS\s*:\s*(.*?)$", text, flags=re.IGNORECASE | re.DOTALL)
    if m_top:
        raw_topics = m_top.group(1).strip()
        topics = [
            t.strip().lower()
            for t in re.split(r"[,\n]", raw_topics)
            if t.strip()
        ][:6]
    return summary, topics


def _parse_query_rewrite_json(raw: str) -> Optional[dict[str, Any]]:
    match = re.search(r"\{[\s\S]*\}", raw)
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    expanded = str(obj.get("expanded_query") or "").strip()
    if not expanded:
        return None
    try:
        conf = float(obj.get("confidence", 0.0))
    except (TypeError, ValueError):
        conf = 0.0
    conf = max(0.0, min(1.0, conf))
    topic_source = str(obj.get("topic_source") or "discourse_state").strip() or "discourse_state"
    recommended_target = str(obj.get("recommended_target") or "").strip().lower()
    if recommended_target not in ("chat", "memory", "rag", "web", "none", ""):
        recommended_target = ""
    return {
        "expanded_query": expanded,
        "confidence": conf,
        "topic_source": topic_source,
        "recommended_target": recommended_target,
    }


def _digest_preserves_citation_ids(text: str, expected_ids: list) -> bool:
    if not expected_ids:
        return True
    for eid in expected_ids:
        token = f"[{eid}]"
        if token not in text:
            return False
    return True


def _companion_line_kind_for_trigger(trigger: str) -> str:
    trig = str(trigger or "idle").strip().lower()
    if trig == "ingest_complete":
        return "ingest_ack"
    if trig == "download_complete":
        return "download_ack"
    return "idle_quip"


def _normalize_companion_line_dict(
    line: str,
    *,
    trigger: str,
    strict_json: bool = False,
) -> Optional[dict[str, Any]]:
    kind = _companion_line_kind_for_trigger(trigger)
    cleaned = truncate_companion_caption(
        re.sub(r"\s+", " ", (line or "")).strip().strip("\"'"),
        COMPANION_LINE_MAX_CHARS,
    )
    if not is_acceptable_companion_line(cleaned):
        return None
    return {
        "line": cleaned,
        "kind": kind,
        "trigger": trigger,
        "_strict_json": strict_json,
    }


def _parse_companion_line_json(raw: str) -> Optional[dict[str, Any]]:
    match = re.search(r"\{[\s\S]*\}", raw or "")
    if not match:
        return None
    try:
        obj = json.loads(match.group(0))
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    kind = str(obj.get("kind") or "skip").strip().lower()
    if kind not in _VALID_COMPANION_KINDS:
        kind = "skip"
    line = truncate_companion_caption(
        re.sub(r"\s+", " ", str(obj.get("line") or "")).strip().strip('"\''),
        COMPANION_LINE_MAX_CHARS,
    )
    result = {
        "line": line,
        "kind": kind,
        "trigger": str(obj.get("trigger") or ""),
        "_strict_json": True,
    }
    return result


def _parse_companion_line_fallback(raw: str, *, trigger: str = "idle") -> Optional[dict[str, Any]]:
    """Salvage a caption when the cognition model returns prose instead of JSON."""
    text = (raw or "").strip()
    if not text:
        return None
    if text.startswith('"') and text.endswith('"'):
        text = text[1:-1].strip()

    m_line = re.search(
        r'["\']line["\']\s*:\s*["\']([^"\']{3,72})',
        text,
        flags=re.IGNORECASE,
    )
    if m_line:
        line = m_line.group(1).strip()
        if line and line.lower() != "skip" and not is_meta_companion_prose(line):
            parsed = _normalize_companion_line_dict(line, trigger=trigger, strict_json=False)
            if parsed:
                return parsed

    quotes = re.findall(r'"([^"\n]{3,72})"', text) or re.findall(r"'([^'\n]{3,72})'", text)
    if quotes:
        meta = (
            "welcome",
            "settings",
            "preview",
            "sample",
            "json",
            "companion caption",
            "write your own",
            "something about",
            "maybe something",
        )

        def _quote_score(candidate: str) -> int:
            low = candidate.lower()
            penalty = sum(50 for token in meta if token in low)
            if not is_acceptable_companion_line(candidate):
                penalty += 200
            return len(candidate) + penalty

        candidates = [q for q in quotes if q.strip().lower() not in ("skip",)]
        if candidates:
            line = min(candidates, key=_quote_score)
            if line and _quote_score(line) < 120:
                parsed = _normalize_companion_line_dict(line, trigger=trigger)
                if parsed:
                    return parsed

    for pattern in (
        r"sample\s*:\s*[\"']?([^\"'\n]{3,72})",
        r"caption\s*:\s*[\"']?([^\"'\n]{3,72})",
        r"line\s*:\s*[\"']?([^\"'\n]{3,72})",
    ):
        m = re.search(pattern, text, flags=re.IGNORECASE)
        if m:
            line = m.group(1).strip().strip('"\'')
            if line:
                parsed = _normalize_companion_line_dict(line, trigger=trigger)
                if parsed:
                    return parsed

    flat = re.sub(r"\s+", " ", text).strip().strip('"\'')
    sentences = [
        re.sub(r"\s+", " ", part).strip()
        for part in re.split(r"[.!?]+", flat)
        if part.strip()
    ]
    for candidate in reversed(sentences):
        if 3 <= len(candidate) <= COMPANION_LINE_MAX_CHARS and not is_meta_companion_prose(
            candidate
        ):
            parsed = _normalize_companion_line_dict(candidate, trigger=trigger)
            if parsed:
                return parsed

    if len(flat) > COMPANION_LINE_MAX_CHARS:
        flat = flat[:COMPANION_LINE_MAX_CHARS].rstrip()
    if 3 <= len(flat) <= COMPANION_LINE_MAX_CHARS and not is_meta_companion_prose(flat):
        parsed = _normalize_companion_line_dict(flat, trigger=trigger)
        if parsed:
            return parsed

    stripped = strip_companion_tutorial_prefix(text)
    if stripped and stripped != flat:
        if 3 <= len(stripped) <= COMPANION_LINE_MAX_CHARS and not is_meta_companion_prose(stripped):
            parsed = _normalize_companion_line_dict(stripped, trigger=trigger)
            if parsed:
                return parsed
        for candidate in reversed(
            [p.strip() for p in re.split(r"[.!?]+", stripped) if p.strip()]
        ):
            if (
                3 <= len(candidate) <= COMPANION_LINE_MAX_CHARS
                and not is_meta_companion_prose(candidate)
            ):
                parsed = _normalize_companion_line_dict(candidate, trigger=trigger)
                if parsed:
                    return parsed

    return None
