"""Composer @-mention attachments: token format, parsing, and context builders."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from core.database import DatabaseManager

AttachmentKind = Literal["file", "conversation", "tool", "capability"]

_CHAT_TOKEN_SEP = "::"

_TOKEN_RE = re.compile(
    r"@\[(file|chat|tool|cap):([^\]]+)\]",
    re.IGNORECASE,
)

CONVERSATION_REF_BUDGET = 7000

_ANY_TOKEN_RE = re.compile(r"@\[(?=(?:file|chat|tool|cap|skill):[^\]]+\])", re.IGNORECASE)
_WORD_JOINER = "\u2060"  # shows nothing, and keeps the text from being read as a token


def pasted_as_text(text: str) -> str:
    """Pasted text, whose tokens don't become chips: a page about Qube names them as examples."""
    text = _ANY_TOKEN_RE.sub(f"@{_WORD_JOINER}[", text)
    if lift_bare_tool_mentions(text)[1]:
        text = text.replace("@", f"@{_WORD_JOINER}", 1)
    return text

# Single-token shorthands for tools whose palette label contains spaces.
# Old names, still read in typed tokens such as ``@[tool:underhood]`` so that text already written keeps working, but
# no longer offered in the @ list, its tooltip or the help: ``@diagnostics`` is the name (UD80).
COMPOSER_TOOL_ID_ALIASES: dict[str, str] = {
    "underhood": "diagnostics",
    "underthehood": "diagnostics",
}


def canonical_composer_tool_id(tool_id: str) -> str:
    """Map alias ids (e.g. ``underhood``) to canonical tool ids; preserve ``::`` suffixes."""
    raw = (tool_id or "").strip()
    if not raw:
        return raw
    if "::" in raw:
        base, rest = raw.split("::", 1)
        canon = COMPOSER_TOOL_ID_ALIASES.get(base.lower())
        if canon:
            return f"{canon}::{rest}"
        return raw
    return COMPOSER_TOOL_ID_ALIASES.get(raw.lower(), raw)


COMPOSER_TOOLS: list[dict[str, str | bool]] = [
    {
        "id": "trusted",
        "label": "Trusted",
        "description": "Wikipedia and allowlisted sources",
    },
    {
        "id": "evidence",
        "label": "Scientific literature",
        "description": "Peer-reviewed papers and preprints across disciplines",
    },
    {
        "id": "finance",
        "label": "Finance",
        "description": "SEC EDGAR company filings (10-K, 10-Q, 8-K)",
    },
    {
        "id": "legal",
        "label": "Legal",
        "description": "U.S. case law opinions via CourtListener",
    },
    {
        "id": "research",
        "label": "Deep research",
        "description": "Multi-step evidence report (async, non-blocking)",
    },
    {
        "id": "proresearch",
        "label": "Pro deep research",
        "description": "Thorough @research with higher local orchestration limits (Pro)",
        "advanced": True,
    },
    {"id": "internet", "label": "Internet", "description": "Live web search"},
    {
        "id": "fetch",
        "label": "Fetch",
        "description": "Discover a page and extract readable content",
    },
    {
        "id": "recipe",
        "label": "Recipe",
        "description": "Recipe sites with structured ingredients and steps",
        "advanced": True,
    },
    {"id": "library", "label": "Library", "description": "Search your documents"},
    {
        "id": "help",
        "label": "Help",
        "description": "Search Qube's built-in documentation",
    },
    {
        "id": "diagnostics",
        "label": "Under the hood",
        "description": "Explain orchestration for a chat turn using recorded diagnostics",
    },
    {"id": "memory", "label": "Memory", "description": "Search stored memories"},
    {
        "id": "science",
        "label": "Scientific literature",
        "description": "Alias for @evidence (same routing)",
        "advanced": True,
    },
    {
        "id": "wikipedia",
        "label": "Wikipedia",
        "description": "Wikipedia intro extracts only",
        "advanced": True,
    },
    {
        "id": "pubmed",
        "label": "PubMed",
        "description": "Biomedical literature abstracts",
        "advanced": True,
    },
    {
        "id": "arxiv",
        "label": "arXiv",
        "description": "Preprint abstracts (CS, physics, math)",
        "advanced": True,
    },
]

_WEB_COMPOSER_TOOLS = frozenset(
    {
        "internet",
        "fetch",
        "recipe",
        "trusted",
        "evidence",
        "science",
        "wikipedia",
        "pubmed",
        "arxiv",
        "finance",
        "legal",
    }
)


# V85: these tools search Qube's own documents (the library, the help docs) on
# the WEB route's pipeline, but never the web.
_LOCAL_CORPUS_COMPOSER_TOOLS = frozenset({"library", "help"})


def composer_tool_searches_web(tool_id: str) -> bool:
    """False for ``@library`` and ``@help``: an empty result there is not an empty web search."""
    return (tool_id or "").strip().lower() not in _LOCAL_CORPUS_COMPOSER_TOOLS


def is_web_composer_tool(tool_id: str) -> bool:
    tool = (tool_id or "").strip().lower()
    if tool in _WEB_COMPOSER_TOOLS:
        return True
    if tool.startswith("user:") or tool.startswith("source:"):
        return True
    return False


def composer_preset_tools() -> list[dict[str, str | bool]]:
    from core.knowledge.presets import list_presets

    tools: list[dict[str, str | bool]] = []
    for preset in list_presets(composer_visible_only=True):
        from core.knowledge.explain_preset import build_explain_preset
        from core.app_settings import get_retrieval_profile
        from core.knowledge.types import SERVICE_GENERAL_WEB

        explain = build_explain_preset(preset.id, retrieval_profile=get_retrieval_profile())
        if preset.base_service == SERVICE_GENERAL_WEB:
            uses = ", ".join(preset.site_bias)
            desc = preset.description or f"Web fetch from {uses or 'curated domains'}."
        else:
            uses = ", ".join(
                str(item.get("label") or item.get("id"))
                for item in (explain.get("uses") or [])
            )
            desc = preset.description or f"My knowledge preset ({preset.base_service})"
            if uses:
                desc = f"{desc} Uses: {uses}."
        tools.append(
            {
                "id": f"user:{preset.id}",
                "label": preset.label,
                "description": desc,
                "group": "My knowledge",
            }
        )
    return tools


_TOOL_USAGE_HINTS: dict[str, str] = {
    "trusted": "Use for general facts from vetted allowlisted sources.",
    "evidence": "Use when you need cited papers; discipline-specific sources are chosen automatically.",
    "finance": "Use for SEC filings, company financials, and regulatory disclosures.",
    "legal": "Use for U.S. court opinions and case law.",
    "research": "Use for a multi-step async literature review report.",
    "proresearch": "Use for thorough deep research with higher local limits (Pro).",
    "internet": "Use for timely web information beyond your library.",
    "fetch": "Use when you need full page content, not just search snippets.",
    "recipe": "Use for structured recipe ingredients and steps from recipe sites.",
    "library": "Use to search only your uploaded documents.",
    "help": "Use for how-to questions, settings locations, and troubleshooting.",
    "diagnostics": (
        "Use to investigate routing, retrieval, and generation for a prior reply. "
        "Shorthand: @diagnostics."
    ),
    "memory": "Use to recall facts saved from past chats.",
    "science": "Same routing as @evidence; prefer @evidence in the palette.",
    "wikipedia": "Use for quick encyclopedia summaries only.",
    "pubmed": "Use for biomedical papers and clinical research.",
    "arxiv": "Use for CS, physics, and math preprints.",
}


def _tool_matches_palette_filter(tool: dict[str, str | bool], query: str) -> bool:
    """Return whether a tool should appear in browse/search palettes for ``query``."""
    tool_id = str(tool["id"]).lower()
    if tool.get("advanced"):
        if not query:
            return False
        return query == tool_id or tool_id.startswith(query) or query.startswith(tool_id)
    if not query:
        return True
    label = str(tool["label"]).lower()
    desc = str(tool["description"]).lower()
    return query in label or query in desc or query in tool_id


def composer_tools_for_palette(query: str = "") -> list[dict[str, str | bool]]:
    """Tools shown in composer palettes; hides advanced aliases unless id matches."""
    q = (query or "").strip().lower()
    tools = [tool for tool in COMPOSER_TOOLS if _tool_matches_palette_filter(tool, q)]
    if not q or q in {"my", "user", "knowledge", "preset"}:
        tools.extend(composer_preset_tools())
    elif q.startswith("user:") or q.startswith("source:"):
        tools.extend(
            t
            for t in composer_preset_tools()
            if str(t["id"]).lower().startswith(q) or q in str(t["label"]).lower()
        )
    return tools


def composer_tool_by_id(tool_id: str) -> dict[str, str | bool] | None:
    canon_id = canonical_composer_tool_id(tool_id)
    for tool in COMPOSER_TOOLS:
        if tool["id"] == canon_id:
            return tool
    for tool in COMPOSER_TOOLS:
        if tool["id"] == tool_id:
            return tool
    for tool in composer_preset_tools():
        if tool["id"] == tool_id:
            return tool
    return None


_BARE_MENTION_TOOL_IDS: tuple[str, ...] = tuple(
    sorted(
        {str(tool["id"]) for tool in COMPOSER_TOOLS} | set(COMPOSER_TOOL_ID_ALIASES),
        key=len,
        reverse=True,
    )
)


def lift_bare_tool_mentions(text: str) -> tuple[str, list[ComposerAttachment]]:
    """When enabled via settings, treat a leading @tool shorthand as a routing attachment."""
    raw = text or ""
    leading = len(raw) - len(raw.lstrip())
    stripped = raw.lstrip()
    if not stripped.startswith("@"):
        return raw, []

    import re

    phrase = re.match(r"(?i)@under\s+the\s+hood(?=\s|$)", stripped)
    if phrase:
        body = stripped[phrase.end() :].lstrip()
        tool = composer_tool_by_id("diagnostics")
        label = str(tool["label"]) if tool else "Under the hood"
        attachment = ComposerAttachment(kind="tool", id="diagnostics", label=label)
        clean = f"{raw[:leading]}{body}".strip()
        return clean, [attachment]

    lower = stripped.lower()
    for tool_id in _BARE_MENTION_TOOL_IDS:
        prefix = f"@{tool_id}"
        if not lower.startswith(prefix.lower()):
            continue
        suffix = stripped[len(prefix) :]
        if suffix and not suffix[0].isspace():
            continue
        body = suffix.lstrip()
        canon_id = canonical_composer_tool_id(tool_id)
        tool = composer_tool_by_id(canon_id)
        label = str(tool["label"]) if tool else tool_id
        attachment = ComposerAttachment(kind="tool", id=canon_id, label=label)
        clean = f"{raw[:leading]}{body}".strip()
        return clean, [attachment]
    return raw, []


def composer_tool_tooltip(tool: dict[str, str | bool]) -> str:
    label = str(tool["label"])
    desc = str(tool["description"])
    hint = _TOOL_USAGE_HINTS.get(str(tool["id"]), "")
    parts = [f"{label}. {desc}"]
    if hint:
        parts.append(hint)
    return " ".join(parts) + f" Inserts @[tool:{tool['id']}]."

_ROLE_HEADINGS = {
    "user": "User",
    "assistant": "Assistant",
    "system": "System",
}


@dataclass(frozen=True)
class ComposerAttachment:
    kind: AttachmentKind
    id: str
    label: str


def _sanitize_conversation_label(label: str) -> str:
    """Keep labels readable inside ``@[chat:uuid::label]`` tokens."""
    cleaned = (label or "").strip().replace("]", "").replace(_CHAT_TOKEN_SEP, " ")
    return cleaned[:120] if cleaned else "Conversation"


def format_token(att: ComposerAttachment) -> str:
    """Return the plain-text token inserted into the composer."""
    if att.kind == "file":
        return f"@[file:{att.id}]"
    if att.kind == "conversation":
        title = _sanitize_conversation_label(att.label)
        return f"@[chat:{att.id}{_CHAT_TOKEN_SEP}{title}]"
    if att.kind == "capability":
        body = att.id
        if body.startswith("cap:"):
            body = body[4:]
        return f"@[cap:{body}]"
    return f"@[tool:{att.id}]"


def validate_file_token(filename: str) -> bool:
    """Reject filenames that would break token parsing."""
    return bool(filename and "]" not in filename)


def parse_attachments(text: str) -> tuple[str, list[ComposerAttachment]]:
    """Split composer text into clean user prompt and structured attachments."""
    attachments: list[ComposerAttachment] = []
    seen: set[tuple[str, str]] = set()

    def _repl(match: re.Match[str]) -> str:
        kind_raw = match.group(1).lower()
        att_id = match.group(2).strip()
        if not att_id:
            return ""
        if kind_raw == "file":
            kind: AttachmentKind = "file"
            label = att_id
        elif kind_raw == "chat":
            kind = "conversation"
            if _CHAT_TOKEN_SEP in att_id:
                session_id, _, title = att_id.partition(_CHAT_TOKEN_SEP)
                att_id = session_id.strip()
                label = title.strip() or att_id[:8] + "…"
            else:
                label = att_id[:8] + "…" if len(att_id) > 12 else att_id
        elif kind_raw == "cap":
            from core.integrations.capability_invoke import parse_composer_capability_urn

            parsed = parse_composer_capability_urn(att_id)
            if parsed is None:
                return ""
            kind = "capability"
            att_id = str(parsed)
            label = f"{parsed.namespace}/{parsed.action}"
        else:
            kind = "tool"
            att_id = canonical_composer_tool_id(att_id)
            from core.turn_forensics import is_diagnostics_tool_id

            if is_diagnostics_tool_id(att_id):
                label = "Under the hood"
            else:
                tool = composer_tool_by_id(att_id)
                if tool is None:
                    tool = next((t for t in COMPOSER_TOOLS if t["id"] == att_id), None)
                label = tool["label"] if tool else att_id
        key = (kind, att_id)
        if key not in seen:
            seen.add(key)
            attachments.append(ComposerAttachment(kind=kind, id=att_id, label=label))
        return ""

    clean = _TOKEN_RE.sub(_repl, text or "")
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean, attachments


def collapse_whitespace_outside_tokens(text: str) -> str:
    """Collapse whitespace runs to one space, leaving ``@[kind:…]`` tokens as they are.

    A token's id is a key: a Library file name can hold a line break, and the
    file-scoped search matches the stored name exactly.
    """
    text = text or ""
    parts: list[str] = []
    last = 0
    for match in _TOKEN_RE.finditer(text):
        parts.append(re.sub(r"\s+", " ", text[last : match.start()]))
        parts.append(match.group(0))
        last = match.end()
    parts.append(re.sub(r"\s+", " ", text[last:]))
    return "".join(parts).strip()


def strip_tokens_for_display(text: str) -> str:
    """Remove attachment tokens for compact display."""
    from core.composer_skills import strip_skill_tokens

    _enforced, without_skills = strip_skill_tokens(text or "")
    return re.sub(r"\s+", " ", _TOKEN_RE.sub("", without_skills)).strip()


def attachment_summary(attachments: list[ComposerAttachment]) -> str:
    if not attachments:
        return ""
    parts = [f"{a.kind}:{a.label}" for a in attachments]
    return ", ".join(parts)


def resolve_attachment_routing(
    attachments: list[ComposerAttachment],
) -> dict | None:
    """
    Return a routing decision patch from composer attachments, or None.
    First attachment in message order (left-to-right parse order) drives routing.
    """
    if not attachments:
        return None
    if len(attachments) > 1:
        import logging

        logging.getLogger("Qube.LLM").warning(
            "[LLM Worker] Multiple composer attachments; first drives routing: %s",
            attachment_summary(attachments),
        )
    primary = attachments[0]
    if primary.kind == "capability":
        return {
            "route": "capability",
            "strategy": "attachment_capability",
            "capability_urn": primary.id,
            "composer_attachments": _attachments_telemetry(attachments),
        }
    if primary.kind == "file":
        return {
            "route": "rag",
            "strategy": "attachment_file",
            "attachment_file": True,
            "rag_query": None,
            "source_filter": primary.id,
            "composer_attachments": _attachments_telemetry(attachments),
        }
    if primary.kind == "conversation":
        return {
            "route": "none",
            "strategy": "attachment_conversation",
            "attachment_conversation": True,
            "referenced_session_id": primary.id,
            "composer_attachments": _attachments_telemetry(attachments),
        }
    tool_id = primary.id
    if tool_id.startswith("user:"):
        from core.integrations.preset_capability_alias import preset_capability_bundle

        bundle = preset_capability_bundle(tool_id)
        if bundle is not None:
            return {
                "route": "capability",
                "strategy": "attachment_preset_capability",
                "capability_preset_id": bundle.preset_id,
                "capability_urns": list(bundle.urns),
                "capability_urn": bundle.urns[0],
                "composer_attachments": _attachments_telemetry(attachments),
            }
    if is_web_composer_tool(tool_id):
        return {
            "route": "web",
            "strategy": f"attachment_tool_{tool_id}",
            "attachment_tool": tool_id,
            "composer_attachments": _attachments_telemetry(attachments),
        }
    if tool_id in ("research", "proresearch"):
        return {
            "route": "deep_research",
            "strategy": (
                "attachment_tool_proresearch"
                if tool_id == "proresearch"
                else "attachment_tool_research"
            ),
            "attachment_tool": tool_id,
            "deep_research_force_thorough": tool_id == "proresearch",
            "composer_attachments": _attachments_telemetry(attachments),
        }
    if tool_id == "library":
        return {
            "route": "web",
            "strategy": "attachment_tool_library",
            "attachment_tool": tool_id,
            "composer_attachments": _attachments_telemetry(attachments),
        }
    if tool_id == "help":
        return {
            "route": "web",
            "strategy": "attachment_tool_help",
            "attachment_tool": tool_id,
            "composer_attachments": _attachments_telemetry(attachments),
        }
    if tool_id == "memory":
        return {
            "route": "memory",
            "strategy": "attachment_tool_memory",
            "attachment_tool": tool_id,
            "composer_attachments": _attachments_telemetry(attachments),
        }
    from core.turn_forensics import is_diagnostics_tool_id, parse_diagnostics_tool_id

    if is_diagnostics_tool_id(tool_id):
        target_msg, thread_depth = parse_diagnostics_tool_id(tool_id)
        return {
            "route": "none",
            "strategy": "attachment_tool_diagnostics",
            "attachment_tool": "diagnostics",
            "diagnostics_target_message_id": target_msg,
            "diagnostics_thread_depth": thread_depth,
            "composer_attachments": _attachments_telemetry(attachments),
        }
    return None


def _attachments_telemetry(attachments: list[ComposerAttachment]) -> list[dict]:
    return [{"kind": a.kind, "id": a.id, "label": a.label} for a in attachments]


def build_referenced_conversation_context(
    session_id: str,
    db: DatabaseManager,
    *,
    max_chars: int = CONVERSATION_REF_BUDGET,
) -> str:
    """Load another session's transcript for injection into the current turn."""
    session = db.get_session(session_id)
    if not session:
        return ""
    title = str(session.get("title") or "Untitled").strip()
    messages = db.get_session_history(session_id)
    if not messages:
        return f"--- REFERENCED CONVERSATION: {title} ---\n(No messages in this conversation.)\n"

    lines = [f"--- REFERENCED CONVERSATION: {title} ---", ""]
    used = len(lines[0]) + 2
    for msg in messages:
        role = str(msg.get("role") or "user").lower()
        heading = _ROLE_HEADINGS.get(role, role.title())
        content = strip_tokens_for_display(str(msg.get("content") or "")).strip()
        if not content:
            continue
        block = f"{heading}: {content}"
        if used + len(block) + 2 > max_chars:
            lines.append("[…conversation truncated for context budget…]")
            break
        lines.append(block)
        lines.append("")
        used += len(block) + 2

    return "\n".join(lines).strip() + "\n"
