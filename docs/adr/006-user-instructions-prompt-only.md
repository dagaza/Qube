# ADR 006: User instructions are prompt-only, rank below Qube's hard rules, and replace Qube's soft hints on the dimensions they set

**Status:** Accepted
**Date:** 2026-12-19
**Deciders:** Qube maintainers (the user-instructions plan, `docs/user_instructions_plan.md`, Phases 0–3)

## Context

Users can keep standing instructions ("reply in British English", "keep answers short", "use bullet points for steps") in named profiles, one of them active. The text is free-form, written by the user, and applies to every chat reply until it is changed.

Qube's prompt already carries text of very different weight: rules on sources, citations and accuracy that keep replies honest; facts about the turn; what the user asked in the current message; and style defaults such as brevity or formatting nudges. Free text from the user can conflict with any of them. It can also ask for things the prompt can't deliver ("always search the web"), and it costs room in small context windows.

This ADR records how the instructions fit in, so later work (the settings UI, per-folder and per-chat layers, deep research) and agent proposals can be checked against it.

## Decision

**Prompt-only** (UD5). Instructions shape the reply's wording, tone, length and format. They never change routing, tools, retrieval, relevance gates or vetoes, and the router never reads them. A profile that says "always search the web" doesn't force a search; to choose a tool, the user attaches it with `@` for that message. The reason is ADR 001's for skills: routing has hardened rules, vetoes and evals that free text would bypass.

**Precedence** (UD3), highest first:

1. Qube's hard rules (sources, citations, accuracy, safety);
2. a skill the user forced with `@` for this message;
3. the user's standing instructions;
4. auto-detected skills;
5. Qube's style defaults.

The user's current message also beats their standing instructions: the block says so in its introduction.

**Soft hints give way on the dimensions the instructions set** (UD11, UD22). Each part of Qube's prompt suffixes is tagged in a tier table (`core/prompt_tiers.py`): *hard* (a rule or a fact about the turn: never dropped), *request* (from the current message: never dropped) or *soft* (a style default, with the dimension it sets: length, format or follow-ups). When the active instructions set a dimension (`core/user_instructions/governs.py`), the soft parts on that dimension are left out of the prompt, so the model doesn't get two competing hints. Hard and request parts always stay.

**Where the block goes.** On a first message it is part of the system message; once there are earlier replies it goes just before the user's question (UD48), except for gpt-oss, which keeps it in the system message (UD53). The turn reads the active profile once and uses that snapshot throughout (U3a).

**Small windows** (UD57). The block is a fixed cost in the context budget. Earlier messages give way first; when even none would leave the answer its minimum, the turn goes without the block, never with it cut, and is built exactly as a turn with no profile.

**No profile, no change** (UD6). With no profile active, every prompt is byte-identical to Qube's prompts without the feature; characterisation tests pin this.

**Telemetry without the text** (UD9, UD19). Each turn's routing-debug record says whether the instructions applied and why not: active or not, the profile's id, the body's length, an 8-hex-digit hash of the rendered text, the governed dimensions, the names of the soft hints that were dropped, and the skip reason (`none_active`, `diagnostics`, `window`). The text and the profile's name are never recorded. `@diagnostics` can then explain a reply's shape without quoting the instructions. The LLM debug log, when the user turns it on, contains whole prompts, as it already does for all prompt text.

## Alternatives rejected

- **Letting instructions steer routing or tools.** Rejected for the reasons above; `@` attachments already give the user that control per message.
- **Adding the instructions next to Qube's soft hints.** Two competing length or format hints make replies follow neither reliably; dropping the governed soft hints removes the conflict without touching rules.
- **Ranking instructions above Qube's hard rules.** "Don't cite sources" or "never say you don't know" would turn off the safeguards that keep answers grounded.
- **Cutting a long profile to fit a small window.** A cut can split a rule in half; leaving the block out of that turn, and saying so, is predictable.
- **Recording the text or a digest that can be reversed.** Profiles can be personal; the hash only shows that the text changed.

## Consequences

- New prompt text in Qube must be placed in the tier table, so it is clear whether a profile can replace it.
- Features that read the instructions (the settings page's chips, per-folder and per-chat layers, deep research) go through the turn's snapshot and its governed dimensions, not the raw text.
- Changes that would let instructions influence routing, tools or retrieval need a new ADR.
- On very small windows (2,048 tokens), long profiles are left out of turns with sources; the settings page is to warn about it (UD54), and `@diagnostics` shows when it happened.
