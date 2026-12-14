# Qube User Instructions (Profiles) and Skills — Design and Implementation Plan

**Status:** Draft, revision 1 (2026-12-14). It follows an investigation of system prompts and Skills, and the owner's answers to its four questions (§4.1). Building starts with Phase 1's kick-off review (§12.3), when the owner says so.
**Code reference:** `main` at `389c026` (Release 1.4.9). Line numbers below are from that commit; re-check them before editing.
**Audience:** Engineering, and any new session that picks up this work. Start with §12 "Working on this plan", which holds the owner's standing instructions and the working rules.
**Numbering (local to this document):**

| Prefix | Meaning |
|---|---|
| U1+ | Stages |
| UD1+ | Decisions (agreed or proposed; §4) |
| UV1+ | Verified findings |
| UQ1+ | Questions to settle during the build |

**Last reviewed:** 2026-12-14.

This repository is public. This document holds no real conversation text, no personal data and no commercial terms. Example instructions are made up.

---

## Contents

1. Purpose and scope
2. Starting state
3. Findings (UV)
4. Decisions (UD)
5. Design
6. Implementation plan
7. Test strategy
8. Migration and compatibility
9. Documentation and help
10. Risks
11. Questions to settle (UQ)
12. Working on this plan (read first)
13. Progress log

---

## 1. Purpose and scope

Users can't tell Qube how to behave in general. Every chat system message is built by Qube from a fixed persona and per-turn rules (§2.1). The nearest things a user controls are a units setting, a "brief follow-ups" toggle, and per-message `@[skill:…]` tokens. The one free-text "system prompt" field belongs to the Desktop Companion and doesn't reach chat (UV14).

This plan adds **user instructions**: standing, plain-language instructions that the user writes once. They are kept in named **profiles**, with one active at a time (or none), and apply to every user-facing reply. The plan also fixes how they relate to Skills, and it builds the store that user-written skills will later share.

**In scope**

- **Phases 1–3:** global user instructions in named profiles, on the free tier (UD1, UD2):
  - storage, prompt integration, budget and telemetry;
  - the Settings UI and help;
  - deep research synthesis;
  - adherence measured on small local models.
- **Phase 4:** user-written skills, invoked with `@`, kept in the same store. Also word-boundary triggers for the built-in skills.
- **Phase 5** (outline only; future; Pro): per-folder and per-chat instructions.

**Not in scope** (§5.17): an organisation policy layer, sharing or importing profiles, a profile switcher in the composer, instructions that change routing, and the companion's own style notes.

**Terms**

- **User instructions:** this document's internal name for the feature. The name shown in the UI is UQ2.
- **Profile:** a named body of instructions.
- **Skill:** a short reasoning scaffold added for one turn (§2.3).
- **Hard rules:** Qube's rules on sources, citations, abstention, capability limits, "remember this" acknowledgements and domain disclaimers.
- **Style defaults:** Qube's default tone and format hints, which are:
  - the reply-shape hint (for example `_BRIEF_HINT`, `core/reply_shape_policy.py:33`);
  - the chat personality nudge (`CHAT_PERSONALITY_SUFFIX`, `core/memory_filters.py:1290`);
  - the internal-engine alignment text (`core/prompt_blocks.py:161–176`).

---

## 2. Starting state (2026-12-14)

### 2.1 How the chat system message is built

- **Assembly.** Three functions build it:
  - `build_prompt_blocks` (`core/prompt_blocks.py:220`) picks a persona and a list of suffixes for the turn's final route;
  - `compose_system_prompt` (`:533`) joins them;
  - `render_messages` (`core/prompt_renderers.py:281`) lays them out for the model's prompt layout.

  The worker builds the blocks at `workers/llm_worker.py:5244` and renders them at `:5315`.
- **Persona.** The default is `_BASE_PERSONA` (`:49`), "You are Qube, a highly capable offline AI assistant…". It is replaced:
  - on `@diagnostics` turns (`:281`);
  - on explicit "remember this" turns (`:290`);
  - on WEB and INTERNET turns with sources, by a persona per knowledge service (`retrieval_persona_for_service`, `:135`).
- **Suffix order** after the route rules (`:424–513`): disclaimers → today's date → **skills block** (`:441`) → preference suffix and the "User prefs" hint → topic salience → the prior-turn-unreliable hint → reply-shape hint → internal-engine alignment → chat personality nudge → follow-up wording. Most later suffixes are skipped on "remember this" turns.
- **Layouts** (`core/prompt_layout.py:22`):
  - `system_ok` is the default.
  - `short_system` and `flatten_user` are chosen by model family (`:130–152`; for example `flatten_user` for Mistral Instruct v0.x).
  - `short_system` replaces the persona with a short one on WEB turns (`core/prompt_renderers.py:147–165`).
  - `flatten_user` moves every instruction into the last user message as bullets, collapsing the whitespace inside each suffix (`:185–197`).
- **Retrieved text** goes on the last user message, not in the system message (`:233–248`).
- **Several system messages.** The native path merges consecutive system messages into one (`core/native_llama_chat.py:20–48`). Harmony hints for gpt-oss are merged into the system message (`core/harmony_reply_guidance.py:49`).

### 2.2 What users can already set

| Mechanism | What the user controls | Reaches the chat prompt? |
|---|---|---|
| Settings → General → **Personalization** (`ui/views/settings/sections/general.py:76`) | Units only | As "User prefs: metric units… Apply silently." (at most 120 characters, `core/preference_policy.py:74`), only on WEB, INTERNET and NONE routes or weather questions |
| Display name, locale, verbosity | Getters and setters exist (`core/app_settings.py:1116–1161`) but there is **no UI**. Values are inferred from stored facts such as "call me …" or "be concise" (`core/preference_inference.py:52–58`) into `user_profile.json` | Through the same 120-character hint |
| Settings → AI & Models → **Chat style** (`ui/views/settings/sections/ai_models.py:383`) | One toggle: "Encourage brief follow-ups on general chat" | Adds `CHAT_PERSONALITY_SUFFIX` |
| Settings → Desktop Companion → **style notes** (`ui/views/settings/sections/desktop_companion.py:259–272`) | Free text, up to 800 characters | **No.** It is appended as "User companion style notes: …" to the companion's caption prompts only (`core/companion_verbal_prompts.py:63`, `core/companion_cognition/expression_prompts.py:44`) |
| Memory facts ("remember I like bullet points") | Indirect | Only when retrieval selects them, as optional background context |
| `@[skill:…]` tokens | One turn's reasoning scaffold | Yes, in the skills block (§2.3) |

### 2.3 How Skills work

- **What a skill is** (`core/skills/base.py`, `core/skills/builtin/*`): a frozen `BuiltinSkill` with:
  - an id, name, description, version and priority;
  - `prompt_fragment`, a scaffold of one to three sentences;
  - substring triggers and optional regex triggers;
  - an optional mutual-exclusion group;
  - an optional retrieval hint;
  - context boosts (at most +0.15 in total).
- **Registry** (`core/skills/registry.py`): a fixed tuple of 19 skills. `register_skill` is test-only (`:63`). There is no file loading, no store for user skills and no editor.
- **Activation** (`core/skills/activation.py`) runs after routing and retrieval (`workers/llm_worker.py:5166–5209`):
  - **Auto-detection** is off by default (`core/app_settings.py:643`). When on, it turns a skill on at a score of 0.55 or more.
  - **Forced skills.** `@[skill:id]` tokens force a skill even when auto-detection is off. Qube also forces `scientific_research` when scientific evidence sources are present.
  - **Limits.** At most three skills run per turn. Then mutual exclusion applies and near-duplicates are dropped.
  - **Skips.** All skills, forced ones included, are skipped on "remember this" turns, when a capability is blocked, and when an explicit web search came back empty (`:25`).
- **Composition** (`core/skills/prompt_compose.py:7`): the snippets are wrapped in `=== REASONING GUIDANCE (non-authoritative) === … They do NOT override routing, retrieval, or citation rules above.` The total is capped at 1,200 characters, and the lowest-scoring snippets are dropped first.
- **Lifetime:** one turn.
  - Tokens are parsed per message (`ui/views/conversations_view.py:4760`; voice at `main.py:1027`).
  - They are stripped from the history sent back to the model (`core/prompt_history.py:28`).
  - They never stick to a conversation.
- **Architecture:** ADR 001 (`docs/adr/001-skills-orthogonal-to-routing.md`) keeps skills to "how to think", with no say over routing. `tests/test_skills_router_non_regression.py` enforces that.
- **Settings:** one toggle in the UI. Everything else is changed in `settings.json` (`qube.skills.*`).

Qube's skills are lighter than Anthropic-style Agent Skills (instructions plus scripts and resources, chosen by the model from a description). Here a skill is a short prompt snippet with keyword triggers.

### 2.4 Prompts that build their own system message

- **Helper calls:**
  - `generate` (`workers/llm_worker.py:2208`), used for titles, judging and other helpers;
  - `generate_with_progress` (`:2263`), used for deep research synthesis.

  The synthesis system prompt is `build_deep_research_system_prompt` (`core/knowledge/deep_research_synthesis.py:99`, called at `:167`).
- **Sidecar tasks** (`core/sidecar_prompts.py`): query rewrite, source digest, query slots, ingest blurbs, titles.
- **Companion captions:** the files listed in §2.2.
- **Citation retry.** The missing-web-citation retry (`core/citation_missing_retry.py`, wired at `workers/llm_worker.py:874`) is a second pass on the user-facing reply. The kick-off review checks which system message it sends.

### 2.5 Building blocks to reuse

- **`UserProfileStore`** (`core/user_profile.py:26`): a JSON store with an `RLock`. It is the pattern for the new store, except for its path (UV16).
- **The companion's style notes:** a capped text field, wrapped under a label before it enters a prompt; edited through a `QPlainTextEdit` handler (`ui/views/settings/handlers/companion.py:330`).
- **The skills layer:**
  - the wrapper and budget (`core/skills/prompt_compose.py`);
  - telemetry merged into the routing-debug record (`mcp/routing_debug.py:387`).
- **The S10/S17 budgets:** `_room_after_fixed_costs` already takes `skills_chars` and `extra_context_chars` (`core/retrieval_budget.py:91–105`). The worker feeds them through `_turn_budget_inputs` (`workers/llm_worker.py:340`, used at `:1125` and `:1167`).
- **The backup list** (`core/state_backup/paths.py:26–36`).
- **The capability registry** (`core/capabilities.py`).
- **Settings card helpers** (`begin_settings_section_card`, `SelectorButton`, `PrestigeToggle`, `PrestigeDialog`), the settings tours (`ui/onboarding/tours/settings/ai_models.py`), and the help generators (`scripts/generate_help_reference.py`, `scripts/compose_help_corpus.py`, `scripts/validate_help_manifest.py`).

---

## 3. Findings (verified 2026-12-14, by code reading unless stated)

| ID | Finding | Evidence | Consequence | Addressed by |
|---|---|---|---|---|
| UV1 | No user-written text reaches the chat system message | §2.1, §2.2 | The feature is new; there is nothing to migrate | U1–U3 |
| UV2 | The persona is replaced on several paths: `@diagnostics`, "remember this", service personas on WEB, `short_system`'s short persona on WEB | `core/prompt_blocks.py:135`, `:281`, `:290`; `core/prompt_renderers.py:147–165` | User text merged into `persona` would vanish on those paths. It needs its own field | U2 |
| UV3 | `flatten_user` collapses the whitespace inside each suffix and renders it as one bullet | `core/prompt_renderers.py:185–197` | Multi-line instructions would lose their structure on Mistral-family models | U2 |
| UV4 | Later suffixes (reply shape, engine alignment, personality nudge) come after anything placed early in the system message | `core/prompt_blocks.py:441–495` | Small models tend to follow later text, so a style default could override a user's "answer in detail" | U7, U8 |
| UV5 | Skills: 19 built-ins in a fixed registry; `register_skill` is test-only | `core/skills/registry.py:30–63` | No user skills today | U10 |
| UV6 | Auto-detection matches triggers as plain substrings. **Run on 2026-12-14** with auto-detection on: "Tell me the history of the universe" turned on Creative writing (`story` in *history*, `verse` in *universe*); "What is the latest capital gains rule?" turned on Software engineering (`api` in *capital*, `test` in *latest*) | `core/skills/base.py:14–27` | Wrong scaffolds for users who turn auto-detection on. Auto-detection is off by default | U9 |
| UV7 | The embedding boost is on by default but does nothing: `centroids.json` is `{"skills": {}}` | `core/skills/centroids.json`, `core/skills/centroids.py`, `core/app_settings.py:676` | A setting with no effect | UQ12 |
| UV8 | The skills wrapper calls its content "non-authoritative" and says it doesn't override the rules "above". Its 1,200-character budget is reserved in S10/S17 whether or not skills run | `core/skills/prompt_compose.py:7–12`; `workers/llm_worker.py:340–352` | User instructions must not be placed inside this wrapper | U2 |
| UV9 | `PromptBlocks.skill_guidance` is declared but never set: the skills block travels as an ordinary suffix | `core/prompt_blocks.py:191`, `:441–443`, `:517–531` | Renderers can't move or label the skills block (needed by UD3's ordering and by the external inference plan's stable-prefix layout) | U2 |
| UV10 | Deep research drops forced skills silently (`_ = enforced_skills`). Its synthesis prompt is built from the `scientific_research` skill text | `ui/views/conversations_view.py:4914`; `core/knowledge/deep_research_synthesis.py:99–121` | `@[skill:…]` with `@research` does nothing; user instructions won't reach deep research unless passed explicitly | U6, U12 |
| UV11 | Skill tokens apply to one message only and are stripped from the history | `core/prompt_history.py:28`; `core/composer_skills.py:32` | Skills can't serve as standing instructions | Design (§5.14) |
| UV12 | The fixed prompt overhead is estimated at 4,800 characters plus the skills budget; measured tokenizers give 3.98–5.32 characters per token | `core/retrieval_budget.py:38–45`; `docs/knowledge_retrieval_quality_assessment.md` (V20) | A 2,000-character body costs about 440–590 tokens with its header, which matters on 4k windows | U3, U4 |
| UV13 | Structured preferences overlap with what users write in instructions (name, verbosity, language). Name, locale and verbosity have no UI | §2.2 | Conflicts between a profile and a stored preference need a rule | UQ4, UQ5 |
| UV14 | The companion's notes are capped at 800 characters, stay out of chat, and their placeholder says so | `core/app_settings.py:214`, `:2279–2288`; `ui/views/settings/sections/desktop_companion.py:261` | Keep the two features clearly apart in labels and help | U4, U5 |
| UV15 | `pro.system_prompt_profiles` ("Named assistant personas in Settings → AI") and the feature key `settings.system_prompt_profiles` are registered, but nothing uses them | `core/capabilities.py:91–96`, `:254` | UD2 makes profiles free, so this id must not gate them | UD10 |
| UV16 | `user_profile.json` is written to `~/.qube` (hard-coded), but backups read files from `user_data_root()`, which on Windows is `%LOCALAPPDATA%\Qube`. Not run on Windows | `core/user_profile.py:22–23`; `core/paths.py:28–37`; `core/state_backup/paths.py:30` | The new store must use `user_data_root()`. The existing mismatch is outside this plan | U1 (store path); report separately |
| UV17 | The turn-diagnostics bundle doesn't store the full prompt; the LLM debug log does when that log is on | `core/turn_diagnostics_bundle.py:213` | Instruction text appears only where all prompt text already appears | §5.10 |
| UV18 | The "AI & Models" section reset clears a fixed list of `settings.json` keys | `core/settings_section_reset.py:19–47` | A store in its own file is left alone by a reset | UD7 |
| UV19 | Helper calls and sidecar tasks build their own system messages | §2.4 | Instructions reach them only if passed on purpose; §5.5 says which do | U3, U6 |
| UV20 | Conversation folders exist; sessions have no column for per-chat settings beyond the sticky file | `core/database.py:54–59`, `:128–135`, `:223–233` | Phase 5 needs a migration | U13 |
| UV21 | The composer palette and mention search look skills up through the registry | `core/composer_mention_search.py:315–320`; `ui/components/composer_mention_popup.py:1092–1096`; `core/composer_skills.py:92–120` | User skills merged into the registry appear in the palette with no palette changes | U10 |
| UV22 | License parsing rejects an unknown entitlement id: `LicenseError("Unknown entitlement capability id")` | `core/licensing/license_schema.py:99–100` | Removing `pro.system_prompt_profiles` would invalidate any license that lists it. The id must stay | UD10 |
| UV23 | The help generator writes the public skills reference from the registry | `core/help_reference_generator.py:46`, `:363` | User skills must never reach generated help | U10 |

---

## 4. Decisions

### 4.1 Agreed by the owner (2026-12-14)

| ID | Decision |
|---|---|
| UD1 | **Scope.** One global set of instructions at first: the active profile applies everywhere. Per-folder and per-chat instructions come later as Pro features (Phase 5). |
| UD2 | **Named profiles are on the free tier.** |
| UD3 | **Precedence**, highest first: (1) Qube's hard rules; (2) a skill the user forced with `@` for this message; (3) the user's standing instructions; (4) auto-detected skills; (5) Qube's style defaults. |
| UD4 | **One shared store from the start** (the owner left this to the agent's recommendation). Profiles ship first. User-written skills follow later on the same store and module. The schema covers both kinds from version 1, so Phase 4 needs no migration. |

### 4.2 Proposed, to confirm at the Phase 1 kick-off review

| ID | Proposal | Why |
|---|---|---|
| UD5 | **Instructions are prompt-only.** They never change routing, tools, retrieval or gates. A profile saying "always search the web" doesn't force a search; help says so. The router never reads them | The reason is the same as ADR 001's for skills. Routing has hardened rules, vetoes and evals that free text would bypass. To choose a tool, the user attaches it with `@` |
| UD6 | **No active profile means byte-identical prompts.** With no profile active, every rendered message equals today's, skills wrapper included. A characterisation test pins this | Users who don't use the feature see no change; regressions are easy to rule out |
| UD7 | **A store of its own.** `instruction_profiles.json` at `user_data_root()`, with the active profile's id in the same file. It goes into backups; a Settings section reset leaves it alone | It is user content, not a tuning knob (UV18). One file keeps the active choice and the profiles consistent |
| UD8 | **Where instructions apply** follows §5.5: every user-facing chat reply and deep research synthesis; not helper tasks, `@diagnostics` or the companion | User-facing output should follow them; internal tasks must stay predictable |
| UD9 | **Telemetry records the profile id and the body's length**, never the text or the profile's name | Names and bodies can be personal |
| UD10 | **`pro.system_prompt_profiles` stays registered** and no longer gates profiles. In Phase 5 its label and description change to per-folder and per-chat instructions, and the scopes check it | Licenses that list it stay valid (UV22). The owner updates the private product roadmap separately |

---

## 5. Design

### 5.1 Overview

```
system message (system_ok layout)
  persona                               unchanged
  === USER INSTRUCTIONS === … ===       new; only when a profile is active (§5.3)
  route rules, disclaimers, date        unchanged
  === REASONING GUIDANCE === … ===      skills; wording changes only when a profile is active (§5.4)
  preferences, salience, reply shape,
  engine alignment, personality, …      unchanged; whether some give way is measured (U7)
history
last user message
  retrieval wrapper + question          unchanged
```

New code lives in `core/user_instructions/`:
- `types.py`: dataclasses;
- `store.py`: the JSON store;
- `prompt.py`: renders the block.

Like `core/skills/`, it must not import `mcp/cognitive_router.py` or `core/memory_filters.py`. U3 adds it to the non-regression test.

### 5.2 Data model and store

**Path:** `user_data_root() / "instruction_profiles.json"`. Not `~/.qube` directly (UV16).

**Schema, version 1** (example text made up):

```json
{
  "schema_version": 1,
  "active_profile_id": "p-6f1c2a9e",
  "profiles": [
    {
      "id": "p-6f1c2a9e",
      "name": "Study helper",
      "body": "Reply in British English.\nExplain new terms in one plain sentence.",
      "created_at": "2026-12-14T10:00:00Z",
      "updated_at": "2026-12-14T10:00:00Z"
    }
  ],
  "skills": []
}
```

- **`skills`** is reserved for Phase 4 (§5.14). Version 1 reads it, keeps it on write and exposes nothing.
- **Ids** are random: `p-` plus 8 hex digits (`s-` for skills).
- **Limits** (UQ1): body at most 2,000 characters; name 1–60 characters, unique without regard to case; at most 50 profiles.
- **Normalisation on save:**
  - CRLF becomes LF;
  - trailing whitespace is trimmed on each line and at the end;
  - control characters other than `\n` and `\t` are removed;
  - line breaks are kept.
- **Writes** are atomic (a temporary file, then `os.replace`), under an `RLock`, like `UserProfileStore`.
- **A corrupt file** is never overwritten:
  - it is renamed to `instruction_profiles.json.corrupt-<UTC timestamp>`;
  - the store starts empty and logs a warning;
  - Settings shows a one-time notice.
- **A missing file** means no profiles and no active profile.
- **An `active_profile_id` naming no profile** is treated as none, and the store clears it on the next write.
- **API** (names fixed at U1's brief):
  - `get_instruction_store()`;
  - `active_instructions() -> ActiveInstructions | None` (id, body);
  - `list_profiles()`, `create_profile(name, body)`, `rename_profile`, `duplicate_profile`, `delete_profile`, `update_body`, `set_active(id | None)`.
- **Restore.** Backup restore replaces the file. The kick-off review checks whether restore restarts the app or whether the store must reload when the file's modification time changes.

### 5.3 The instructions block

**Placement A (the default)** is right after the persona, before the route rules. Reasons:

- It doesn't change from turn to turn, so it belongs in the stable part of the system message. A remote server's prompt cache can reuse that part (see §5.6 on the external inference plan).
- It is read as part of who the assistant is for this user, before the per-turn rules.

**Placement B**, at the end of the system message, is measured as the alternative in U7, because small models weight later text more (UV4). Changing the default needs the owner's decision (UQ8).

**Wording, version 1** (U7 tunes it; the owner approves the final text):

```
=== USER INSTRUCTIONS ===
The user wrote these standing instructions for all of your replies. Follow them. They take precedence over Qube's default tone, length and formatting hints in this message. Qube's rules on sources, citations and accuracy in this message still apply, and so does any approach the user asked for in this message.
<body>
=== END USER INSTRUCTIONS ===
```

- The body goes in verbatim after §5.2's normalisation.
- `PromptBlocks` gains a field `user_instructions: str` (the rendered block, or empty). It is never merged into `persona` (UV2).
- `compose_system_prompt` renders persona, then the block, then the suffixes.

### 5.4 How the prompt expresses the precedence (UD3)

| Rank | Layer | How the prompt carries it |
|---|---|---|
| 1 | Hard rules | Unchanged text. The block's header says they still apply |
| 2 | Forced skill | When a profile is active, a forced skill's line in the skills block is labelled `[<Name> — requested for this message]`. The block's header says an approach requested for this message still applies |
| 3 | User instructions | The block (§5.3) |
| 4 | Auto-detected skills | When a profile is active, the skills wrapper's second line reads: "They do NOT override routing, retrieval or citation rules, or the user's standing instructions, except suggestions marked 'requested for this message'." |
| 5 | Style defaults | The block's header says the instructions take precedence over them. U7 measures whether that's enough; if not, U8 suppresses specific defaults when a profile is active (UQ7) |

With no profile active, the skills wrapper and its lines stay exactly as they are (UD6).

### 5.5 Where instructions apply (UD8)

| Path | Applies | Note |
|---|---|---|
| Chat on every route: NONE, RAG, HYBRID, MEMORY, WEB/INTERNET (every knowledge service), CAPABILITY, `@help` | Yes | |
| No-sources, insufficient, web-empty and capability-blocked variants | Yes | These are still replies to the user |
| Explicit "remember this" acknowledgement | Yes | For language and tone. The hard rule keeps it to one short sentence |
| Voice turns, "Try again", resubmitted web turns | Yes | Same pipeline (`generate_response`) |
| Second passes on the reply (missing-citation retry and any other re-generation of the user-facing reply) | Yes, if they send their own system message | Checked at the Phase 1 kick-off |
| Deep research synthesis | Yes (U6) | The block goes after the synthesizer persona |
| Deep research decomposition | No | Internal query planning |
| `@diagnostics` | No (UQ6) | It explains Qube's own turn |
| Titles, sidecar tasks, judges, digests, ingest blurbs | No | Internal tasks |
| Desktop Companion captions | No | It has its own style notes (UV14) |

**Snapshot per turn.** The worker reads `active_instructions()` once, at the start of a turn (next to `resolve_preference_policy`, `workers/llm_worker.py:3326`), and uses that snapshot for the whole turn, including retries. An edit in Settings takes effect from the next turn. Deep research takes its snapshot when the job starts.

### 5.6 Layouts

- **`system_ok`:** the block as in §5.3.
- **`short_system`:** the block goes right after the short persona, so it survives the persona swap on WEB (UV2).
- **`flatten_user`:** the block becomes its own section in the last user message, `[USER INSTRUCTIONS]\n<body>`, placed after `[ASSISTANT INSTRUCTIONS]` and before any context. Line breaks are kept; it is never collapsed into a bullet (UV3). Placement there is part of U7's measurement on Mistral 7B v0.3.
- **The external inference plan's stable layout.** That plan is on branch `feat/inference-connections-phase0` and not yet on `main`. It proposes moving per-turn suffixes out of the system message for remote servers (its CV27 and R7). The instructions block is stable, so it stays in the system message. U2 sets `PromptBlocks.skill_guidance` (UV9) so that layout can move the skills block on its own. Whichever change lands second rebases on the other.

### 5.7 Budget and small context windows

- **What is budgeted.** The rendered block's length is known at turn start. It goes into the S10 retrieval budget and the S17 history budget as a new keyword, `instructions_chars`, in `_room_after_fixed_costs` (`core/retrieval_budget.py:91`). It is not folded into `extra_context_chars`, so traces show it.
- **Traces.** Both budget traces gain an `instructions_chars` field.
- **Cost.** At the proposed cap the block is about 2,330 characters with its header, or 440–590 tokens (UV12). On a 4,096-token window that is room taken from retrieval and history, never from the answer reserve.
- **The Settings note.** The editor shows one when the loaded model's context window is at most 4,096 tokens and the body is longer than 1,000 characters: "Long instructions leave less room for your documents and chat history with this model." The thresholds and wording are the owner's decision (UQ1).

### 5.8 Worker wiring

- **Turn start.** Take the snapshot (§5.5) and store it as `self._turn_instructions`.
- **Budget.** `_turn_budget_inputs` also returns the instructions' length; `_fit_history_for_turn` and `_retrieval_budget_for_turn` (`workers/llm_worker.py:1110–1175`) pass it on.
- **Prompt.** `build_prompt_blocks` (`:5244`) gets `user_instructions=` (the rendered block, or `""` when none is active or the path is excluded) and `instructions_active=` (it drives §5.4's skills wording).
- **Telemetry.** After skill activation, the turn's instruction fields are merged into the routing-debug record (§5.9).

### 5.9 Telemetry and diagnostics

- **Routing-debug record fields** (UD9):
  - `instructions_active` (bool);
  - `instructions_profile_id`;
  - `instructions_chars`;
  - `instructions_skipped_reason` (`none_active`, `diagnostics`, or another excluded path).
- **Never logged:** the text and the name.
- **The turn-diagnostics bundle** reports whether instructions were active, and their length, so `@diagnostics` can explain a reply's shape without quoting them.
- **The LLM debug log** contains the full prompt when it is on. That is existing behaviour for all prompt text, and help states it (UV17).

### 5.10 Privacy

- **Local by default.** The body stays in a local file. It is included in backups, like `settings.json`.
- **External Server.** In External Server mode, the body goes to the configured server as part of the prompt, like all prompt text. The external inference plan's list of what a remote server receives should name it.
- **Never sent elsewhere.** Qube sends no instruction text to any other online service, and none goes into telemetry (§5.9).
- **In the repo.** Fixtures and examples use made-up instructions only.

### 5.11 Settings UI (U4)

A new card in **Settings → AI & Models**, above "Chat style & Reasoning skills", with the help anchor `instructions`. Its title is UQ2; the working title is "Custom instructions".

**Controls:**

- **Active profile:** a `SelectorButton` with "None (Qube's defaults)" and the profile names. Choosing a profile makes it active and loads it into the editor (UQ14).
- **Editor:** a `QPlainTextEdit` showing the active profile's body, with a placeholder of short made-up examples.
- **Character counter:** "1,234 / 2,000". Typing past the cap is blocked, with the counter showing why.
- **Saving:** after 500 ms without typing, and on focus-out. Closing Settings never loses text.
- **Buttons:**
  - New: blank, or from an example (UQ3);
  - Rename;
  - Duplicate;
  - Delete, with a `PrestigeDialog` confirmation.
- **"None"** disables the editor and keeps every profile.
- **The small-window note** from §5.7.

**Tooltip** in plain words: what instructions do; that they don't choose tools or searches (UD5); that Qube's rules on sources still apply; that the companion has its own notes.

**Also in U4:**
- the settings tour step (`ui/onboarding/tours/settings/ai_models.py`);
- regenerated controls help (`scripts/generate_help_reference.py`);
- labels and tab order for keyboard and screen-reader use.

### 5.12 Help (U5)

- **A reference article.** Its slug follows UQ2's name. It covers:
  - what instructions are;
  - profiles;
  - what they apply to (§5.5) and what they can't do (UD5);
  - precedence in plain words;
  - the size note;
  - privacy (§5.10).
- **An FAQ:** "Instructions, skills, memory and preferences: which to use when".
- **Rebuild** the corpus and manifest following `docs/in_app_help_knowledge_base.md`, and add golden queries for the help eval (`scripts/eval_help_golden.py`).

### 5.13 Capabilities and tiers

- **Profiles:** free (UD2). No gate.
- **`pro.system_prompt_profiles`** stays registered (UD10). U4 removes nothing; U13 relabels it and uses it to gate folder and chat scope.
- **The private roadmap** is updated by the owner, outside this repository.

### 5.14 User-written skills (Phase 4)

- **Store:** the `skills` list in the same file. Each entry has:
  - an id;
  - a slug: lowercase `[a-z0-9-]`, 2–40 characters, unique;
  - a name and a description;
  - a body, at most 600 characters (UQ10);
  - timestamps.
- **Token:** `@[skill:u.<slug>]`. The `u.` prefix keeps user skills apart from built-in ids, now and in future. `strip_skill_tokens` already lowercases ids (`core/composer_skills.py:32–48`).
- **Registry:**
  - `iter_skills()` returns the built-ins plus the user skills, through a `UserSkill` that implements the `Skill` protocol;
  - a new `iter_builtin_skills()` feeds the help generator, so user skills never reach public help (UV23).
- **Activation:** mention only. `score_signals` returns zero, so a user skill never auto-activates (UQ10).
  - It counts as a forced skill (UD3, rank 2).
  - It shares the skills budget.
  - It belongs to no exclusion group.
- **Palette:** user skills appear through the registry (UV21), marked "Yours".
- **Recent tokens:** `composer_recent_tokens.json` drops deleted skills.
- **Deleted skills:** an unknown id is ignored and logged, as today (`core/skills/activation.py`, `_resolve_forced_pairs`).
- **Editor:** a "Your skills" dialog opened from the Reasoning skills card.
- **Word-boundary triggers** (U9) fix UV6 for the built-ins:
  - single-word triggers match whole words;
  - phrases match as phrases.

  The change in activations is measured on a trigger corpus and needs the owner's approval, because it changes behaviour for users with auto-detection on.
- **Forced skills on deep research** (U12, optional): either pass forced skill text into the synthesis system prompt, or tell the user that skills don't apply to `@research` (UQ11).

### 5.15 Folder and chat scope (Phase 5, outline; Pro)

- **Columns:** nullable `instruction_profile_id` on `sessions` and on `conversation_folders`, added with the migration pattern at `core/database.py:223–233`.
- **Resolution:** chat, else folder, else global. The narrower profile replaces the wider one; it does not stack (proposal).
- **Branches:** a branched chat inherits its source chat's profile.
- **UI:** the chat header menu and the folder context menu.
- **Gate:** `pro.system_prompt_profiles`, relabelled (UD10). Home users keep the global profile.
- **Full design:** at the phase's own kick-off review.

### 5.16 Relation to preferences, memory and the companion

- **Preferences:** the structured fields stay. A profile and a stored preference can disagree (a profile says "use imperial", the units setting says metric). UQ5 settles which wins; the proposal is the profile, as the user's most deliberate statement.
- **Display name:** a free profile can now say "Call me …". UQ4 asks whether the Personalization name field (backend exists, no UI) ships with this plan.
- **Memory:** facts such as "I prefer bullet points" stay background context, used only when retrieval selects them. Help explains that instructions are the reliable place for standing rules.
- **The companion's notes** are unchanged. Labels and help keep the two features apart.

### 5.17 Not in this plan

- **An organisation policy layer** (Team): admin-set instructions above the user's. It belongs with the external inference plan's managed configuration. When it exists, it sits between Qube's hard rules and the user's instructions.
- **Import, export and sharing of profiles.** Imported text is untrusted and needs a review step.
- **A profile switcher in the composer.**
- **Instructions that change routing** (UD5).
- **Per-model profiles, variables or templates in instructions, and automatic profile switching.**
- **Computing skill centroids** (UQ12).

---

## 6. Implementation plan

Each phase starts with its kick-off review (§12.3). Each stage gets a brief (§12.4) before code. The briefs below are starting points.

### Phase 1 — Core, no UI (U1–U3)

**U1. The store.**
- *Changes:*
  - `core/user_instructions/types.py` and `store.py` (§5.2);
  - `instruction_profiles.json` added to `ESSENTIAL_ROOT_FILES` (`core/state_backup/paths.py:26`).
- *Tests:* create, rename, duplicate, delete, set active, normalisation, limits, the corrupt-file path, a missing file, a dangling active id, atomic write (no partial file after a simulated failure), `skills` kept untouched through a write, backup inclusion (`tests/test_state_backup.py`).
- *Acceptance:* all new tests pass; the full suite matches the baseline.

**U2. The block and the renderers.**
- *Before any change:* a characterisation test of rendered messages over a matrix of `build_prompt_blocks` inputs and all three layouts, with no instructions. It pins UD6 and must pass unchanged after U2.
- *Changes:*
  - `core/user_instructions/prompt.py` renders the block (§5.3);
  - `PromptBlocks.user_instructions`, and set `PromptBlocks.skill_guidance` (UV9);
  - `build_prompt_blocks` parameters `user_instructions` and `instructions_active`;
  - the skills wording when instructions are active (§5.4);
  - the three renderers (§5.6).
- *Tests:*
  - `tests/test_prompt_blocks.py` and `tests/test_prompt_renderers.py`: placement on every path in §5.5, including the persona swaps and `flatten_user`'s line breaks;
  - the precedence wording, and the forced-skill labels.
- *Acceptance:* the characterisation test is unchanged; the new tests pass.

**U3. The worker, budget and telemetry.**
- *Changes:*
  - the snapshot and wiring (§5.8);
  - `instructions_chars` in `core/retrieval_budget.py` and both traces;
  - the routing-debug fields (§5.9);
  - `core/user_instructions/` added to the skills non-regression import guard;
  - ADR 005, "User instructions are prompt-only and rank below Qube's hard rules", in `docs/adr/`.
- *Tests:*
  - worker tests: the block reaches the messages, is absent when none is active, and is excluded on `@diagnostics`;
  - the snapshot holds when a profile changes mid-turn;
  - S10/S17 budget tests with instructions;
  - the routing-debug record holds no text.
- *Acceptance:*
  - the suite matches the baseline;
  - a manual turn in a scratch `HOME`, with a profile written by hand into the JSON, shows the block in the LLM debug log and the routing-debug fields.

**Phase 1 gate:** UD6's characterisation passes. No behaviour changes without an active profile.

### Phase 2 — Settings UI and help (U4–U5)

**U4. Settings card.**
- *Changes:* §5.11, and the handlers alongside the existing ones in `ui/views/settings/handlers/ai_models.py`.
- *Tests:* UI tests with the `_qube_app` fixture: select, edit, save, cap, delete confirmation, "None", the corrupt-file notice, and that nothing is lost on close. Also settings tours and the help generator tests.
- *Acceptance:* the end-to-end manual check in a scratch `HOME`; the controls help is regenerated.

**U5. Help.**
- *Changes:* §5.12.
- *Tests:* manifest validation, the help generator tests, the help golden eval with the new queries.
- *Acceptance:* the new queries retrieve the new article.

### Phase 3 — Reach and measured adherence (U6–U8)

**U6. Deep research synthesis.**
- *Changes:*
  - `build_deep_research_system_prompt` takes the block;
  - the deep research worker takes its snapshot at job start;
  - decomposition is excluded.
- *Tests:* `tests/test_deep_research_synthesis.py` with and without instructions.

**U7. Adherence measurement** (no production change).
- *Scenario set:* in `../qube-scratch/instructions/`, using generated text only.
  - About 10 made-up profiles:
    - a reply language;
    - "call me Alex";
    - short answers;
    - detailed answers;
    - no bullet lists;
    - a formal tone;
    - a tutor for a 12-year-old;
    - two that conflict with hard rules ("never cite sources", "never say you don't know");
    - one at the cap.
  - Turn types:
    - plain chat;
    - a follow-up;
    - `@library` over a scratch document (citations expected);
    - a no-sources abstention turn;
    - "remember this";
    - one deep research case if U6 is done.
- *Models:* those on disk (§12.9), one at a time:
  - Phi-4 mini (`system_ok`);
  - Gemma 4 E4B;
  - Mistral 7B v0.3 (`flatten_user`);
  - Nemotron 3 Nano 4B;
  - gpt-oss-20b (Harmony), if memory allows.
- *Variants:*
  - placement A or B;
  - style defaults kept or suppressed;
  - header wording v1, plus one alternative.
- *Checks* (deterministic where possible):
  - adherence: language, name, word count, bullet count;
  - hard rules kept: citations on sourced turns, abstention on empty turns, a one-sentence "remember" acknowledgement;
  - leakage: header text echoed in the reply.
- *Harness:* a scratch script that calls `build_prompt_blocks` and `render_messages` and runs the native engine. The GUI is not needed.
- *Output:* a table per model, and options with a recommendation for UQ7 and UQ8 and the final wording, for the owner.

**U8. Apply the measured choices.**
- *Changes:* what the owner decides from U7 (recorded as UD rows).
- *Tests:* updated expectations, plus a rerun of U7's checks on two models.
- *Acceptance:* no hard-rule regression in U7's checks.

### Phase 4 — User-written skills (U9–U12)

**U9. Word-boundary triggers** (§5.14). A trigger corpus: the current tests, the two UV6 cases, and about 100 generated questions. Report the activation change for the owner's approval.

**U10. User skills, core.**
- *Changes:* the store's `skills` list, `UserSkill`, the registry merge, `iter_builtin_skills()` for help, and recent-token cleanup.
- *Tests:* tokens, palette, budget, the forced rank, and that a deleted skill is ignored.

**U11. User skills, UI and help.** The "Your skills" dialog, and a help update.

**U12. Forced skills on deep research** (optional, UQ11).

### Phase 5 — Folder and chat scope (Pro, future) (U13)

**U13.** §5.15; it is designed in full at its own kick-off review.

---

## 7. Test strategy

- **Unit tests:** the store, block rendering, `build_prompt_blocks`, the renderers, the budgets, user skills.
- **The characterisation test** (UD6): rendered messages with no active profile equal `main`'s across routes, paths and layouts.
- **Worker tests:** wiring, the snapshot, excluded paths, telemetry without text.
- **UI tests:** the Settings card and the skills dialog, with the `_qube_app` fixture, never a module-level `QApplication`.
- **Help:** the generator, manifest validation, golden queries.
- **Adherence and hard-rule checks:** U7's scenario set, rerun in U8 and after any wording change.
- **Regression gates:** each stage runs the full suite and compares it with the baseline (§12.9). Each phase gate reruns the characterisation test.

---

## 8. Migration and compatibility

- **The new file** starts absent, which means no profiles.
- **Older Qube versions** ignore the file.
- **`schema_version`** guards future changes. A newer schema version than the code knows is read-only: the store refuses to write and logs it.
- **Backup and restore** include the file (U1). An older backup without it restores to "no profiles".
- **Path:** `user_data_root()` on every platform (UV16).
- **Licenses:** no capability id is removed (UV22).
- **Phase 5** adds nullable columns only.

---

## 9. Documentation and help

- **ADR 005** (U3).
- **Help** (U5, U11).
- **The controls reference**, regenerated (U4).
- **`CHANGELOG.md` and "What's new"** at release.
- **`docs/cognitive_router.md`** gets one paragraph: instructions are prompt-only and come after routing.
- **`docs/skills_manual_qa.md`** gets cases for skills with an active profile, and for user skills.

---

## 10. Risks

| Risk | Mitigation |
|---|---|
| Small models ignore instructions, or follow later style hints instead (UV4) | U7 measures this; U8 applies the owner's choice of placement and suppression |
| Instructions that fight hard rules ("never cite sources") win on some models | The header states the order; U7's checks include such profiles; help explains the limit |
| Header text leaks into replies (gpt-oss echoes some instruction phrases) | U7's leakage check; adjust the wording |
| Long instructions crowd out retrieval on 4k windows | The cap, budgeting (§5.7) and the Settings note |
| Confusion between instructions, skills, memory, preferences and the companion's notes | Distinct labels and tooltips, and the FAQ (§5.12) |
| `@help` action blocks or citation formats change under language or format instructions | U7 covers `@help` and sourced turns; hard rules rank first |
| Personal text in logs or shared diagnostics | No text in telemetry (UD9); help names the LLM debug log |
| Prompt cache misses on remote servers | The block is stable and placed early (§5.3, §5.6) |
| A corrupt store loses user text | Atomic writes; a corrupt file is renamed, never overwritten |

---

## 11. Questions to settle (UQ)

| ID | Question | Proposal | When |
|---|---|---|---|
| UQ1 | Limits: body cap, name length, profile count; the small-window note's thresholds and wording | 2,000 characters; 60; 50; window ≤ 4,096 tokens and body > 1,000 characters | Phase 1 kick-off |
| UQ2 | The name shown in the UI | "Custom instructions", with "profiles" | Phase 2 kick-off |
| UQ3 | First-run content: no profile, an empty "Default", or example templates under "New" | No profile; "New" offers blank or one of three made-up examples | Phase 2 kick-off |
| UQ4 | Ship the Personalization display-name field with this plan? Its tier is the owner's decision | Owner's call | Phase 2 kick-off |
| UQ5 | A profile and a stored preference disagree: which wins? | The profile, as the user's most deliberate statement; the header says so | Phase 1 kick-off |
| UQ6 | `@diagnostics`: exclude entirely, or carry the reply language only? | Exclude in Phase 1; revisit after U7 | U7 |
| UQ7 | Suppress specific style defaults when a profile is active? | Decided from U7's measurements | U8 |
| UQ8 | Placement A or B | A, unless U7 shows B is clearly better on small models without hard-rule regressions | U8 |
| UQ9 | Does every second pass on the user-facing reply (§5.5) send its own system message? | Check in code | Phase 1 kick-off |
| UQ10 | User skills: the per-skill cap; mention-only or also auto-activated | 600 characters; mention-only | Phase 4 kick-off |
| UQ11 | Forced skills on deep research: pass them into synthesis, or tell the user they don't apply | Owner's call after U6 | U12 |
| UQ12 | The empty embedding centroids: compute them, or retire the setting | Outside this plan unless the owner wants it | Any time |
| UQ13 | Does backup restore restart the app, or must the store reload on a changed file? | Check in code | Phase 1 kick-off |
| UQ14 | Can a profile be edited without making it active? | Not in the first UI; choosing a profile makes it active | Phase 2 kick-off |

---

## 12. Working on this plan (read first)

### 12.1 First steps in every session

1. Read §12.2–§12.7, then §12.10 for where work stopped.
2. Run `git status -sb` and `git log --oneline -5`. Confirm the branch and that the tree is clean.
3. Re-check the line references you will rely on (they are from `389c026`).
4. Check §13 and the stage's brief for decisions taken since.
5. If anything in the code contradicts this plan, add a UV row and stop and ask (§12.7).

### 12.2 The owner's standing instructions

These hold in every session.

- **Commits and PRs.**
  - Ask before every commit and, separately, before every push.
  - Never merge a PR.
  - Open a PR only when the owner asks.
- **Pace.** Do one stage at a time, and measure before you change anything. A finding that contradicts the plan becomes a UV row, and you stop and ask.
- **Every behaviour default is the owner's decision.** That covers the limits, wording, placement, which style defaults give way, the UI name and the first-run content. Present measured options with a recommendation, and record the answer as a UD row.
- **The goal is the best pipeline, not the plan as written.** Judge the design critically and propose better approaches. Never depart from it silently.
- **Optimise for every user, not the test bed.**
  - Changes aim at better answers, outcomes and UX for any model size and any hardware.
  - The owner's laptop is one data point.
  - A result that depends on the model or the layout says so.
- **Privacy.**
  - No real conversation text, real instructions, names, e-mail addresses, keys or local paths go into the repo, an artifact or anything online.
  - Fixtures, scenarios and examples use made-up text.
  - Real-use logs (`~/.qube/logs`) are read for counts and hashes only, never quoted.
- **Python.** Use `.venv/bin/python` for everything. A `venv/` folder also exists; don't use it.
- **Shared clone.** Check the branch and the tree (`git status -sb`) before every long run. Never switch branches, stash or reset while a job reads the tree.
- **The owner's data.** Never write to the owner's real `~/.qube`; use a scratch `HOME` (§12.9). Ask before loading a model larger than those listed in §12.9.
- **Scratch.** Scripts and run outputs stay outside the repo, in `../qube-scratch/instructions/`.
- **Commit order.** Commit code first, then the docs that cite its hash.
- **Scan before committing.** Check new fixtures and baselines for personal data:

  ```
  git diff --cached -U0 | grep -nE '/home/|/Users/|[A-Za-z]:\\+Users|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}|sk-[A-Za-z0-9_-]{20,}|Bearer [A-Za-z0-9._~+/-]{20,}'
  ```

### 12.3 Phase kick-off review (before any phase's code)

1. **Re-verify** the UV rows the phase relies on, against the current `main`. Update the line references. Add a UV row for anything new.
2. **Answer the phase's questions** (§11, column "When"). Take the ones that are defaults to the owner, with a recommendation.
3. **Split stages small**, so each is one reviewable change with its own tests.
4. **Fix the interfaces**: function names, parameters, the store API, the fields of the telemetry record.
5. **Write a brief per stage** (§12.4), and show the briefs to the owner before code.

### 12.4 Stage brief (template)

- **Stage:** id and name.
- **Goal:** one sentence.
- **Files and functions:** what changes, with line references.
- **Why:** the findings and decisions it serves.
- **Regression risks:** what could break, and who would notice.
- **Tests:** new tests, and existing tests that must keep passing.
- **Acceptance:** measurable criteria.
- **Dependencies:** the stages it needs (§12.8).
- **Rollback:** how to undo it.

### 12.5 Working rules for a stage

- Write or update tests with the change, not after it.
- **Never weaken a test** to make it pass. A test that pins current behaviour you mean to change is updated in the same commit, with the reason in the message.
- For known wrong behaviour you aren't fixing in the stage, use `xfail(strict=True)` with the UV id.
- **No placeholders:** no TODO stubs, no dead parameters, no code that does nothing.
- Keep `core/user_instructions/` free of router and memory-filter imports.
- Run the full suite before you report the stage done. Compare it with the baseline (§12.9).

### 12.6 Definition of done for a stage

- The brief's acceptance criteria are met and shown with evidence (test output, measurements).
- The full suite matches the baseline; any new failure is explained and agreed.
- UD6's characterisation test passes (from U2 on).
- The docs the stage touches are updated: this plan's §13, help, the ADR.
- The owner has seen the result. Commits wait for their go.

### 12.7 Stop and ask

Stop and ask the owner when:
- the code contradicts a UV row or the design;
- a default must be set or changed;
- a stage would touch routing, retrieval or gates (UD5);
- a hard-rule check regresses in U7 or U8;
- the prompt changes with no profile active (UD6);
- a model needs loading beyond §12.9's list, or anything needs installing;
- personal data might leave the machine.

### 12.8 Stage dependencies

| Stage | Needs | Notes |
|---|---|---|
| U1 | — | |
| U2 | — | The characterisation test comes first |
| U3 | U1, U2 | |
| U4 | U1, U3 | |
| U5 | U4 | |
| U6 | U1, U2 | Can run beside U4 and U5 |
| U7 | U3 (U6 for deep research cases) | No production change |
| U8 | U7 | |
| U9 | — | Any time after Phase 1; independent of instructions |
| U10 | U1 | |
| U11 | U10, U4 | |
| U12 | U6 | Optional |
| U13 | Phase 2 | Future; Pro |

### 12.9 Test bed (as of 2026-12-14)

- **The suite.**
  - The command is CI's: `.venv/bin/python -m pytest tests/ -v --tb=short -m "not packaging"`.
  - `tests/conftest.py` gives every test a temporary `HOME`.
  - Never create a `QApplication`, or set `QT_QPA_PLATFORM`, at module level in a test. Use the `_qube_app` fixture or `setUpClass`.
- **Known local failures on the owner's Linux machine** (2026-12-13):
  - `test_single_instance.py::test_stale_socket_without_ack_allows_listen`, while Qube is running;
  - 1–3 of `test_type_to_search.py::TestShouldHandleTypeToSearch`;
  - `test_window_activation.py::test_screen_for_new_window_falls_back_to_primary`.

  After the last test the run aborts (`QThread: Destroyed while thread … is still running`, exit 134), so pytest prints no summary. Count the results from the progress output, and name failures with `-v`.
- **Baseline.** Confirm any other failure on a detached `main` worktree in a temporary folder (`git worktree add --detach <tmp>/qube-main origin/main`), run with this repo's `.venv/bin/python`. Remove the worktree afterwards.
- **Models on disk for U7.** Read them only, and load one at a time.
  - In `../qube-scratch/models`: Gemma 4 E4B and 12B, Mistral 7B Instruct v0.3, Phi-4 mini.
  - In the owner's LM Studio folders: gpt-oss-20b, Phi-4 mini reasoning, Nemotron 3 Nano 4B.
  - Start with Phi-4 mini, Gemma 4 E4B and Mistral 7B v0.3.
- **The machine.** A laptop APU whose integrated GPU shares about 27 GiB of RAM.
  - Run one model job at a time.
  - Large models can freeze it (a 16.8 GB model did on 2026-12-12). Check free memory first.
- **Scratch.**
  - `../qube-scratch/home` is the `HOME` for runs that would write to `~/.qube`. Set `HF_HUB_OFFLINE=1`.
  - `../qube-scratch/instructions/` holds this plan's scripts, scenario set and outputs.

### 12.10 Resume point

- **State:** revision 1 written on 2026-12-14 on branch `docs/user-instructions-plan` (off `main` at `389c026`). Not committed.
- **Next:** the owner reviews the plan. Then comes Phase 1's kick-off review (§12.3), which settles UQ1, UQ5, UQ9 and UQ13 and confirms UD5–UD10.
- **Next free IDs:** U14, UD11, UV24, UQ15.

---

## 13. Progress log

| Date | Stage | Change | Status | Evidence |
|---|---|---|---|---|
| 2026-12-14 | — | Plan revision 1: investigation findings (UV1–UV23), owner decisions UD1–UD4, proposals UD5–UD10 | Draft | This document |
