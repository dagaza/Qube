"""LLM synthesis for deep-research merged bundles (Phase 4 slice 3)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from core import helper_progress_wait as hpw
from core.citation_renumber import renumber_citations_by_appearance
from core.knowledge.deep_research import build_bibliography_report
from core.knowledge.deep_research_profiles import DeepResearchProfileSpec, get_profile_spec
from core.knowledge.types import EvidenceBundle
from core.knowledge.ui_adapter import bundle_to_ui_sources
from core.output_token_budget import PROMPT_MARGIN_WHEN_KNOWN
from core.retrieval_budget import PER_MESSAGE_TEMPLATE_TOKENS, estimate_tokens
from core.skills.builtin.scientific_research import SCIENTIFIC_RESEARCH
from core.user_instructions.prompt import frame_for_system

DEEP_RESEARCH_CONTEXT_CHAR_BUDGET = 12000
DEEP_RESEARCH_SYNTHESIS_MAX_TOKENS = 1400
# U6 (UD18): the user's instructions shape the findings' language and tone; the report keeps its structure (UV31).
DEEP_RESEARCH_INSTRUCTIONS_SCOPE = (
    "Apply these instructions to the language and tone of the findings only; keep the structure below."
)
# U6 (UD57 for deep research): a job keeps the user's instructions only while the findings still get this many tokens,
# or their whole limit when that is smaller. With less, the job goes without them, never with them cut.
INSTRUCTIONS_MIN_FINDINGS_TOKENS = 512


@dataclass(frozen=True)
class DeepResearchSynthesisResult:
    findings_markdown: str
    ui_sources: list[dict]
    synthesized: bool
    # S62 (D148): how the model call ended (``core.helper_progress_wait``'s statuses), or
    # "not_run" when no call was made (no sources, no context or no model).
    status: str = "not_run"
    # U6: "window" when the user's instructions were left out because the window can't hold them.
    instructions_skipped_reason: str = ""


_ASK_AGAIN = "The sources found are listed below; ask again to retry."


def synthesis_note(status: str) -> str:
    """The report's one line when the findings are missing or cut off (S62, D148; V231)."""
    quiet_min = int(round(hpw.QUIET_PHASE_S / 60))
    stall_min = int(round(hpw.STALL_AFTER_WRITING_S / 60))
    if status == hpw.STATUS_CUT_OFF:
        return (
            f"_The findings stop here: the model wrote nothing new for {stall_min} minutes. "
            "Ask again for a complete report._"
        )
    reasons = {
        hpw.STATUS_STALLED: f"the model wrote nothing for {stall_min} minutes",
        hpw.STATUS_NO_FIRST_TOKEN: f"the model did not start writing within {quiet_min} minutes",
        hpw.STATUS_EMPTY: "the model returned no text",
        hpw.STATUS_CANCELLED: "the model's work was interrupted by another request",
        hpw.STATUS_FAILED: "the model call failed",
    }
    reason = reasons.get(status)
    if not reason:
        return ""
    return f"_No findings: {reason}. {_ASK_AGAIN}_"


def build_numbered_retrieval_context(
    ui_sources: list[dict],
    *,
    char_budget: int = DEEP_RESEARCH_CONTEXT_CHAR_BUDGET,
) -> str:
    """Format UI sources as numbered blocks for bracket citations."""
    blocks: list[str] = []
    for src in ui_sources:
        if not isinstance(src, dict):
            continue
        sid = src.get("id")
        title = str(src.get("filename") or src.get("title") or "Source").strip()
        header = f"--- [{sid}]: {title} ---"
        body_parts: list[str] = []
        for key in ("venue", "publication_date", "authors"):
            val = src.get(key)
            if val:
                if isinstance(val, list):
                    body_parts.append(", ".join(str(v) for v in val[:3]))
                else:
                    body_parts.append(str(val))
        content = str(src.get("content") or "").strip()
        if content:
            body_parts.append(content)
        block = header
        if body_parts:
            block = f"{block}\n" + "\n".join(body_parts)
        blocks.append(block)

    body = "\n\n".join(blocks)
    if char_budget > 0 and len(body) > char_budget:
        body = body[:char_budget].rsplit("\n\n", 1)[0]
    return body


def _strip_redundant_findings_heading(text: str) -> str:
    """Remove a leading Findings heading when the report wrapper adds ## Findings."""
    import re

    cleaned = (text or "").strip()
    cleaned = re.sub(r"^#+\s*Findings\s*:?\s*\n+", "", cleaned, flags=re.IGNORECASE)
    return cleaned.strip()


def build_deep_research_system_prompt(*, coverage: str, has_conflicts: bool, user_instructions: str = "") -> str:
    """The synthesizer's system message. ``user_instructions`` is the rendered block without its frame (U6): it goes
    right after the persona, framed, with the scope line after it. Without it, the text is unchanged."""
    skill = (SCIENTIFIC_RESEARCH.prompt_fragment or "").strip()
    hint = SCIENTIFIC_RESEARCH.retrieval_hint or ""
    if has_conflicts:
        hint = (
            f"{hint} Material disagreement detected — present both sides with caveats."
        )
    elif coverage in {"poor", "none"}:
        hint = (
            f"{hint} Coverage is limited — state uncertainty and avoid overconfident claims."
        )
    structure = skill if skill.lower().startswith("structure:") else f"Structure: {skill}"
    instructions = (
        f"{frame_for_system(user_instructions)}\n{DEEP_RESEARCH_INSTRUCTIONS_SCOPE}\n\n" if user_instructions else ""
    )
    return (
        "You are Qube's deep-research synthesizer. Write a concise, evidence-grounded "
        "answer using ONLY the numbered source blocks provided.\n\n"
        f"{instructions}"
        f"Guidance: {hint}\n"
        f"{structure}\n\n"
        "Citation rules:\n"
        "- Place bracket citations at the END of each claim, e.g. One sentence. [1]\n"
        "- Match citation numbers to --- [N]: headers in the context.\n"
        "- Do not invent sources or cite ids not present in the context.\n"
        "- Do not repeat the bibliography; findings body only.\n"
        "- Do not include a top-level 'Findings' heading; optional ### subsections only."
    )


def build_deep_research_user_prompt(*, query: str, retrieval_context: str, bundle: EvidenceBundle) -> str:
    meta = (
        f"Coverage: {bundle.coverage} | Confidence: {bundle.confidence:.2f}\n"
        f"{bundle.coverage_rationale}"
    )
    if bundle.warnings:
        meta += f"\nWarnings: {', '.join(bundle.warnings)}"
    return (
        f"Research question:\n{query.strip()}\n\n"
        f"Evidence metadata:\n{meta}\n\n"
        "=== NUMBERED SOURCES ===\n"
        f"{retrieval_context.strip()}\n"
        "=== END SOURCES ===\n\n"
        "Write a cited findings body answering the research question. "
        "Do not include a 'Findings' title or heading."
    )


def instructions_fit_synthesis(
    *,
    n_ctx: int | None,
    system: str,
    user: str,
    max_tokens: int,
    count_tokens: Callable[[str], int] | None = None,
) -> bool:
    """Whether a synthesis prompt, the user's instructions included, leaves the findings at least
    ``INSTRUCTIONS_MIN_FINDINGS_TOKENS`` tokens, or their whole limit when that is smaller (U6, UD57).

    Counted with ``count_tokens``, the synthesis model's tokenizer, when there is one, else ``estimate_tokens``
    (U3e, UV101); with the template's tokens and the engine's margin. True when the window is unknown.
    """
    ctx = int(n_ctx or 0)
    if ctx <= 0:
        return True
    count = count_tokens or estimate_tokens
    prompt_tokens = int(count(system)) + int(count(user)) + 2 * PER_MESSAGE_TEMPLATE_TOKENS
    needed = min(max(0, int(max_tokens)), INSTRUCTIONS_MIN_FINDINGS_TOKENS)
    return ctx - prompt_tokens - PROMPT_MARGIN_WHEN_KNOWN >= needed


def synthesize_deep_research_findings(
    query: str,
    bundle: EvidenceBundle | None,
    *,
    generate_fn: Callable[..., str] | None = None,
    profile: DeepResearchProfileSpec | None = None,
    user_instructions: str = "",
    n_ctx: int | None = None,
    count_tokens: Callable[[str], int] | None = None,
) -> DeepResearchSynthesisResult:
    """Return cited findings markdown and cited-only UI sources.

    ``user_instructions``: the job's block (U6), left out when ``n_ctx`` can't hold it with the findings' minimum,
    counted with ``count_tokens`` (``instructions_fit_synthesis``).
    """
    if bundle is None or not bundle.sources:
        return DeepResearchSynthesisResult("", [], synthesized=False)

    profile_spec = profile or get_profile_spec(None)
    ui_sources = bundle_to_ui_sources(bundle)
    for i, src in enumerate(ui_sources, start=1):
        src["id"] = i

    retrieval_context = build_numbered_retrieval_context(
        ui_sources,
        char_budget=profile_spec.context_char_budget,
    )
    if not retrieval_context.strip() or generate_fn is None:
        return DeepResearchSynthesisResult("", ui_sources, synthesized=False)

    user = build_deep_research_user_prompt(
        query=query,
        retrieval_context=retrieval_context,
        bundle=bundle,
    )
    system = build_deep_research_system_prompt(
        coverage=bundle.coverage,
        has_conflicts=bool(bundle.conflicts),
        user_instructions=user_instructions,
    )
    skipped = ""
    if user_instructions and not instructions_fit_synthesis(
        n_ctx=n_ctx,
        system=system,
        user=user,
        max_tokens=profile_spec.synthesis_max_tokens,
        count_tokens=count_tokens,
    ):
        # The prompt is then exactly the one with no profile.
        system = build_deep_research_system_prompt(
            coverage=bundle.coverage,
            has_conflicts=bool(bundle.conflicts),
        )
        skipped = "window"
    raw = generate_fn(system=system, user=user)
    # ``generate_fn`` returns the text, or a ``HelperCallResult`` saying how the call ended (S62).
    if isinstance(raw, hpw.HelperCallResult):
        findings, status = str(raw.text or "").strip(), raw.status
    else:
        findings = str(raw or "").strip()
        status = hpw.STATUS_OK if findings else hpw.STATUS_EMPTY
    if status == hpw.STATUS_OK and not findings:
        status = hpw.STATUS_EMPTY
    if status not in (hpw.STATUS_OK, hpw.STATUS_CUT_OFF) or not findings:
        if status == hpw.STATUS_CUT_OFF:
            status = hpw.STATUS_STALLED
        return DeepResearchSynthesisResult(
            "", ui_sources, synthesized=False, status=status, instructions_skipped_reason=skipped
        )

    findings = _strip_redundant_findings_heading(findings)
    findings, cited_sources = renumber_citations_by_appearance(findings, ui_sources)
    return DeepResearchSynthesisResult(
        findings, cited_sources, synthesized=True, status=status, instructions_skipped_reason=skipped
    )


def compose_deep_research_report(
    *,
    query: str,
    bundle: EvidenceBundle | None,
    sub_queries: tuple[str, ...],
    synthesis: DeepResearchSynthesisResult,
) -> str:
    """Stitch synthesis + bibliography into the user-facing report."""
    lines = [
        "# Deep Research Report",
        "",
        f"**Query:** {query.strip()}",
        "",
    ]
    if sub_queries and len(sub_queries) > 1:
        lines.extend(["## Sub-queries", ""])
        for idx, sq in enumerate(sub_queries, start=1):
            lines.append(f"{idx}. {sq}")
        lines.append("")

    note = synthesis_note(synthesis.status)
    if synthesis.findings_markdown.strip():
        lines.extend(["## Findings", "", synthesis.findings_markdown.strip(), ""])
        if note:
            lines.extend([note, ""])
    elif bundle is not None and bundle.sources and note:
        lines.extend(["## Findings", "", note, ""])
    elif bundle is None or not bundle.sources:
        lines.extend(
            [
                "## Findings",
                "",
                "_No evidence sources were retained after retrieval and ranking._",
                "",
            ]
        )

    bib = build_bibliography_report(
        query=query,
        bundle=bundle,
        sub_queries=sub_queries,
        include_summary=False,
    )
    if bundle is not None and bundle.sources:
        lines.extend(
            [
                "## Evidence summary",
                "",
                bundle.coverage_rationale,
                "",
                f"Coverage: **{bundle.coverage}** · Confidence: **{bundle.confidence:.2f}**",
                "",
            ]
        )
    if "## Bibliography" in bib:
        tail = bib.split("## Bibliography", 1)[1].lstrip()
        lines.extend(["## Bibliography", "", tail.strip(), ""])
    else:
        lines.append(bib.strip())
    return "\n".join(lines).strip() + "\n"
