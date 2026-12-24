# Qube User Instructions (Profiles) and Skills — Design and Implementation Plan

**Status:** Draft, revision 2 (2026-12-14).
- Revision 1 followed an investigation of system prompts and Skills, and the owner's answers to four questions (UD1–UD4).
- Revision 2 folds in an independent review of revision 1, and the five decisions the owner delegated to it (UD11–UD15). Appendix A lists what changed.
- The roadmap planning review (§12.3) was done on 2026-12-14 (§3.3, §6 and §12), and approved by the owner the same day, with UD22–UD25.
- Phase 0's kick-off review (§12.4) was done on 2026-12-15, and approved by the owner the same day, with UD6, UD26 and UQ23 (§6, Phase 0).
- Phase 0 is done: its five stages, U14a to U15c, were merged by the owner on 2026-12-15 (PR #120, `bccd29a`).
- Phase 1's kick-off review (§12.4) was done on 2026-12-15 (§3.5 and §6, Phase 1). It was approved by the owner the same day, with UD5, UD7, UD16 and UD28–UD30.
- Phase 1 is done, and was merged by the owner on 2026-12-15 (PR #121, `3f690cf`). Its detector failed its test (UV59), so Phase 2 measured how Qube should find the governed dimensions (UD31). The detector won on real replies, and U8b brings it back (UD41).
- Phase 2's kick-off review (§12.4) was done on 2026-12-15 (§3.6 and §6, Phase 2). It was approved by the owner the same day, with UD20, UD21 and UD32–UD35.
- Phase 2's stages are all done (2026-12-18): U7, and U8a to U8d. It was merged by the owner (PR #124, `a922099`). UV91 and the ship bar stay open for the owner before Phase 4.
- Phase 3's kick-off review (§12.4) was done on 2026-12-19 (§3, §4 and §6, Phase 3). It was approved by the owner the same day, with UD8, UD9, UD17–UD19, UD57 and UD58.
- Phase 3's first stage, U3a, is done (2026-12-19, `c2ed14d`): the active profile reaches the prompt of every chat reply, with its governed dimensions. No user can set one before Phase 4. U3d is done (`3e5f52c`): while a profile is active, the "User prefs" hint carries only what the user set (UD17). U3b is done (`b01b636`): the budget counts the block, and a turn whose window can't hold it goes without it (UD57). U3c is done (`c34a2ec`): each turn's routing-debug record says whether the profile applied, and why not, without its text or name, and routing_debug.log is written at the end of the turn (UV97). U6 is done (`e4d2a05`): deep research findings follow the profile's language and tone, and a job whose window can't hold it goes without it (UD59). Phase 3's stages are all done.
- Phase 3 is merged (PR #128, `9320bd3`), and so are U3e and U3f, which fixed what the budget counts and what `@diagnostics` sees before Phase 4 (PR #129, `e862e1e`).
- Phase 4's kick-off review (§12.4) was done on 2026-12-20 (§3, §4 and §6, Phase 4). It was approved by the owner the same day, with UD63–UD70.
- The help tooling's fix (UD69, UV103) is merged, as S69 of the knowledge-retrieval plan (PR #130, `b3140c5`), and `main` is merged into this branch (`536cd76`).
- U4a is done (2026-12-20, `2dd073c`): the Custom instructions card in Settings → AI & Models, where a user chooses a profile or "None" and edits its text, which is saved and never lost. Profiles are created in U4d.
- U4d is done (2026-12-20, `86ee47d`): New, Rename, Duplicate and Delete, and the AI & Models reset says the custom instructions are kept.
- U4b is done (2026-12-20, `0e7344c`): under the editor, what the instructions set and the notices, with the window note following the window the budget uses (UD73).
- U4c is done (2026-12-20, `88397bf`): the card is in the AI & Models tour and the controls help, and it works by keyboard and screen reader.
- U5 is done (2026-12-20, `4559a3c`): the help article and the FAQ, with two canonical answers and nine golden questions. Phase 4's stages are done.
- U4f is done (2026-12-20, `c0a2d82`): switching models right after sending can no longer crash Qube; the engine guards its model for the worker's reads (UV106, UV108, UD77).
- U4e is done (2026-12-20, `9ee1850`): the web and files notes, and the help, name the @ list's path that works, Tools then the tool (UV107, UV109, UD78). Phase 4's stages, U4e and U4f included, are done.
- Phase 4 is merged (PR #131, `59cc693`, 2026-12-20): CI passed, and the owner merged it.
- U4g is done (2026-12-20, `f64d6e0`, on `fix/name-dialog-enter`): Enter in a dialog that asks for a name confirms it; it used to cancel it (UV110, UD79). Found in the owner's on-screen pass. Its PR is open (#132), and the owner checked Enter on screen.
- U4g is merged (PR #132, `5f0fabe`, 2026-12-20), and the owner's on-screen pass is done. The follow-ups after Phase 4 are recorded in §6 ("After Phase 4"): UV109, UV100 (S68 of the knowledge-retrieval plan), UV76, and UV91 with the ship bar.
- The follow-ups after Phase 4 are done (2026-12-21), each on its own branch, and merged by the owner on 2026-12-22: F1 = U4h (#133), F2 = S68 (#134), F3 = U4i and F4 = UD82 (#135).
- U4h is done (2026-12-21, `2a4aaec`, on `fix/at-list-enter`), as follow-up F1: Enter in the @ list picks what was typed, and Under the hood's old names, `underhood` and `underthehood`, are no longer offered (UV109, UV111, UD80).
- Phase 5's kick-off review (§12.4) was done on 2026-12-21 (§3 and §6, Phase 5). It was approved by the owner the same day, with UD83–UD90.
- U16 is done (2026-12-21, `ac29cd8`): a skill asked for with @ is never cut, and the user is told when one is left out, and why (UV30, UV49, UV50, UV112; UD85–UD87, UD91).
- U19 is done (2026-12-21, `8c19c3a`): a skill added with @ stays in the message box after send, until it's removed or another chat opens (UV37, UD88, UD92).
- U20 is done (2026-12-21, `02da280`): the skill embedding boost, which never changed a score, is gone; its settings key stays, retired (UD15, UD89).
- U18a is done (2026-12-21, `c2c2e94`, `0b01ef8`, `b9c0989`): U7's tool asks for skills with @. Today's wrapper is the baseline: a skill's structure shows in about 1 reply in 5 (UV114), and with a contradicting profile the message wins a little less often (UV115).
- U18b is done (2026-12-22, `0707d17`): a skill asked for with @, and the `scientific_research` skill Qube forces, go in the requested approach block, just before the question, in every layout and on gpt-oss; auto-detected skills keep the wrapper. A skill's structure shows in 67% of replies against 22% (UV116), and Qube's rules hold. The owner accepted the two small costs (UD93–UD95).
- After U18b (2026-12-22): with auto-detection off, a skill asked for still brought auto-detected ones (UV120), which U18b's reserve doesn't count. The owner chose to stop that (UD96, U18d), and to measure the user-skill cap in U18c (UD97). Both have briefs (§6), for a new session; U18c's tool code is in the tree, uncommitted.
- U18d is done (2026-12-22, `635f55b`): with auto-detection off, a turn carries only the skills asked for with @, and Qube's forced `scientific_research` (UV120, UD96).
- U18c is done (2026-12-22, `9e21dca`, `51cfcf8`): the user-skill cap is measured on four models, and set by the owner at 1,000 characters (UD99). A longer skill is followed less often (UV121), and one instruction among many others less still (UV122), so U11's editor says that one clear approach works better (UD100).
- U10a is done (2026-12-22, `e800c17`): the user's own skills are stored, and found through @ by an id made by Qube (UD101, UD105, UD106). Nobody can write one before U11, and U10c gives them their room first.
- U10c is done (2026-12-22, `0bfff5d`): up to three of the user's own skills go in beside Qube's, counted in tokens, and leave whole when the window can't hold them (UD103, UD104, UD107, UD108).
- U10b is done (2026-12-22, `766d208`): the user's own skills are marked "Yours" in the @ list, found beside Qube's, and never shown by their id (UD109).
- U11a is done (2026-12-22, `401a274`): users write, change and delete their own skills in **Your skills…**, on the Reasoning skills card (UD110).
- U11b is done (2026-12-22, `b0cf8fb`): the help article "Your own skills", the CHANGELOG, ADR 001's note and the manual checks. Every required stage of Phase 5 is built; the owner's on-screen pass and the PR come next.
- U23 is done (2026-12-22, `9b58289`): a pasted text that contains "note that" is no longer taken as a request to remember, which left out the user's skills (UV130, UD111). Found in the owner's on-screen pass.
- U23b is done (2026-12-22, `79f1255`): nor are words such as "according to" in a pasted text taken as a request to search (UV136, UD115). Also from the owner's on-screen pass.
- **Phase 5 is merged** (PR #137, `f33c643`, 2026-12-22): CI passed, the owner finished the on-screen pass, and merged it. Four follow-ups from that pass come next, in this order: U26, U27, U25, U24 (§6, "After Phase 5"; §12.13).
- U26a is done (2026-12-23, `d142611`): "remember that …" is saved before the reply, with memory enrichment on or off, and Qube says so when it can't save (UV134, UV139, UD116).

**Code reference:** `main` at `f33c643` (Phase 5 merged) for the follow-ups after Phase 5: U26, U27, U25 and U24 (§6). Before that, `main` at `22e7220` for Phase 5's kick-off review and briefs (§6). Before that, `main` at `e862e1e` (Phase 3, U3e and U3f merged): the line numbers in Phase 4's kick-off review and briefs (§6) are from that commit. *2026-12-20:* `main` at `b3140c5` (S69, the help tooling) is merged into this branch; it moved none of Phase 4's anchors. Those in Phase 3's kick-off review and briefs are from `31eb72f`. Those in §3.6 and in Phase 2's kick-off review and briefs are from `3f690cf`. Those in §3.5 and in Phase 1's briefs are from `bccd29a`, and all others from `389c026` (Release 1.4.9). *2026-12-20:* `main` at `59cc693` (#131, Phase 4); U4g's line numbers are from it. *2026-12-21:* `main` at `22e7220` (the follow-ups recorded; its code equals `5f0fabe`); U4h's line numbers are from it. *2026-12-22:* `main` at `f609129` (#133–#136) is merged into this branch; briefs written after it cite the merged code. Each is updated at the kick-off review of the phase that uses it; re-check a line number before editing
**Audience:** Engineering, and any new session that picks up this work. Start with §12 "Working on this plan", which holds the owner's standing instructions and the working rules.
**Numbering (local to this document):**

| Prefix | Meaning |
|---|---|
| U1+ | Stages |
| UD1+ | Decisions (agreed or proposed; §4) |
| UV1+ | Verified findings |
| UQ1+ | Questions to settle during the build |
| A1+ | Assumptions to validate (§12.7) |

**Ids are never renumbered.** A withdrawn id stays, marked as withdrawn. Revision 2 reorders the phases but keeps revision 1's stage ids.

**Last reviewed:** 2026-12-24 (U24 as built, with UV149, UV150 and UD124). Before that: 2026-12-24 (U25b as built, with UV147, UV148 and UD123). Before that: 2026-12-24 (U25 as built, with UV146, UD121 and UD122). Before that: 2026-12-24 (U27 as built, with UV143 to UV145, UD119 and UD120). Before that: 2026-12-23 (U26 as built, with UV139 to UV142 and UD116 to UD118). Before that: 2026-12-22 (after PR #137's merge: §12 brought up to date for a new session, with starting points for U26, U27, U25 and U24). Before that: 2026-12-22 (U23b as built and U27 planned, with UV136–UV138 and UD115). Before that: 2026-12-22 (U26 planned, with UV134, UV135 and UD114). Before that: 2026-12-22 (U25 planned, with UV132, UV133 and UD113). Before that: 2026-12-22 (U23 as built, with UV130, UV131, UD111 and UD112). Before that: 2026-12-22 (U11b as built). Before that: 2026-12-22 (U11a as built, with UD110). Before that: 2026-12-22 (U11's brief, with UV129). Before that: 2026-12-22 (U10b as built). Before that: 2026-12-22 (U10b's brief, with UV128 and UD109). Before that: 2026-12-22 (U10c as built, with UD107 and UD108). Before that: 2026-12-22 (U10c's brief, with UV127). Before that: 2026-12-22 (U10a as built). Before that: 2026-12-22 (U10a's brief, approved by the owner, with UV123–UV126, UD101–UD106 and U10c). Before that: 2026-12-22 (`main` at `f609129` merged into this branch, with U4h's records, UD81 and UD82). Before that: 2026-12-22 (U18c as built, with UV121, UV122 and UD98–UD100; #136 merged). Before that: 2026-12-22 (U18d as built; #133, #134 and #135 merged). Before that: 2026-12-22 (U18b's follow-ups: UV120, UD96 and UD97, U18d's and U18c's briefs). Before that: 2026-12-22 (U18b as built, with UV116–UV119 and UD93–UD95). Before that: 2026-12-21 (U18a as built, with UV114 and UV115). Before that: 2026-12-21 (U20 as built). Before that: 2026-12-21 (U19 as built, with UD92 and UV113). Before that: 2026-12-21 (U16 as built, with UD91). Before that: 2026-12-21 (Phase 5's kick-off review, approved). Before that: 2026-12-21 (the follow-ups after Phase 4, U4g's merge and the end of the on-screen pass, for a new session). Before that: 2026-12-20 (U4g's PR opened, #132, and the owner's check on screen). Before that: 2026-12-20 (U4g as built, with UV110 and UD79; Phase 4 merged, #131). Before that: 2026-12-20 (Phase 4's PR opened, #131). Before that: 2026-12-20 (U4e as built, with UV109 and UD78). Before that: 2026-12-20 (U4f as built, with UV108 and UD77). Before that: 2026-12-20 (the hand-over to a new session: §12.11, §12.13, and U5's U14 gate). Before that: 2026-12-20 (U5 as built, with UV107 and UD76). Before that: 2026-12-20 (U4c as built, and UD75). Before that: 2026-12-20 (U4b as built, with UV106, UD73 and UD74). Before that: 2026-12-20 (U4d as built, and UD72). Before that: 2026-12-20 (U4a as built, and UD71). Before that: 2026-12-20 (the help tooling's fix merged, as S69 of the knowledge-retrieval plan: dated notes on UV103, UD69, U4a and U4c; `main` merged into this branch). Before that: 2026-12-20 (Phase 4's kick-off review: UV103–UV105, dated notes on UV18 and UV91, UD63–UD70, A15, U4d split from U4a, UQ2–UQ4, UQ14 and UQ15 settled). Before that: 2026-12-20 (U3f as built, UD62, UV102, dated notes on UV98 and UV99). Before that: 2026-12-20 (U3e as built, UD60 and UD61, dated notes on UV12, UV96 and UV101; U3f and S68 recorded). Before that: 2026-12-19 (U6 as built, UD59, UV100 and UV101). Before that: 2026-12-19 (U3c as built, and UV97 to UV99). Before that: 2026-12-19 (U3b as built, and UV96). Before that: 2026-12-19 (U3d as built). Before that: 2026-12-19 (U3a as built). Before that: 2026-12-19 (UV72's dated note after S67, and the resume point). Before that: 2026-12-19 (Phase 3's kick-off review).

This repository is public. This document holds no real conversation text, no personal data and no commercial terms. Example instructions and questions are made up.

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

Appendix A. Changes from revision 1

---

## 1. Purpose and scope

Users can't tell Qube how to behave in general:
- Every chat system message is built by Qube from a fixed persona and per-turn rules (§2.1).
- The nearest things a user controls are a units setting, a "brief follow-ups" toggle, and per-message `@[skill:…]` tokens.
- The one free-text "system prompt" field belongs to the Desktop Companion, and it doesn't reach chat (UV14).

This plan adds **user instructions**:
- They are standing, plain-language instructions that the user writes once.
- They are kept in named **profiles**, with one active at a time (or none).
- They apply to every user-facing reply.

The plan also does three more things:
- It makes precedence between the user's text and Qube's own defaults **structural**, not a matter of wording (UD11).
- It redesigns how skills the user asks for are applied (UD13).
- It builds the store and the prompt code that user-written skills, folder and chat instructions, and an organisation layer will later share.

**In scope**

- **Phases 0–4: global user instructions in named profiles, on the free tier (UD1, UD2).**
  - Groundwork with no change in behaviour: characterisation tests and prompt tiers.
  - The store, the instructions block, and structural precedence.
  - Adherence measured on local models before any UI (UD12).
  - Worker wiring, budget, telemetry and deep research synthesis.
  - The Settings UI and help. Phase 4 is the release.
- **Phase 5: skills.**
  - A "requested approach" block for skills asked for with `@`.
  - Continuity for follow-up messages.
  - User-written skills on the same store.
  - Retiring the embedding boost, which does nothing.
- **Phase 6** (outline; future):
  - folder and chat instructions (Pro);
  - an organisation layer (provisioning in every edition; enforcement on Team).

**Not in scope** (§5.17):
- sharing or importing profiles;
- a profile switcher in the composer or the chat header (a later option);
- instructions that change routing;
- the companion's own style notes.

**Terms**

- **User instructions:** this document's internal name for the feature. The name shown in the UI is UQ2.
- **Profile:** a named body of instructions.
- **Layer:** one source of standing instructions. Layers are: organisation, user (the active profile), folder and chat. Only the user layer exists before Phase 6.
- **Skill:** a short reasoning scaffold added for one turn (§2.3).
- **Requested approach:** the block that carries skills the user asked for with `@` (Phase 5, §5.14).
- **Qube's own prompt text comes in three tiers (§5.4):**
  - **Hard rules:** Qube's rules on sources, citations, grounding, abstention, capability limits, "remember this" acknowledgements, domain disclaimers, the date, and the anti-leak instructions ("write only what the user should see"). They are never removed.
  - **Request hints:** shape hints that come from words in the user's current message, such as "list", "compare" or "explain". They are never removed.
  - **Soft hints:** Qube's own defaults and guesses about length, format and follow-up offers. Each has one **dimension**: `length`, `format` or `follow_ups`.
- **Governed dimension:** a dimension that the active instructions talk about. A detector made of patterns finds them, in English only (UD41, §5.4). While instructions are active, Qube doesn't send the soft hints on governed dimensions.
- **Style defaults** (revision 1's term) means the soft hints.

---

## 2. Starting state (2026-12-14)

### 2.1 How the chat system message is built

- **Assembly.** Three functions build it:
  - `build_prompt_blocks` (`core/prompt_blocks.py:220`) picks a persona and a list of suffixes for the turn's final route;
  - `compose_system_prompt` (`:533`) joins them;
  - `render_messages` (`core/prompt_renderers.py:281`) lays them out for the model's prompt layout.

  The worker builds the blocks at `workers/llm_worker.py:5244` and renders them at `:5315`.
- **Joining.** `compose_system_prompt` joins the persona and suffixes with no separators (`core/prompt_blocks.py:533–538`).
  - Almost every suffix starts with a space, so the system message is one long paragraph. Four per-turn hints don't, and run into the sentence before them (UV45).
  - Only the skills block, the diagnostics hint and one salience hint have line breaks (UV36).
- **Persona.** The default is `_BASE_PERSONA` (`:49`), "You are Qube, a highly capable offline AI assistant…". It is replaced:
  - on `@diagnostics` turns (`:281`);
  - on explicit "remember this" turns (`:290`);
  - on WEB and INTERNET turns with sources, by a persona per knowledge service (`retrieval_persona_for_service`, `:135`).
- **Suffix order** after the route rules (`:424–507`):
  1. disclaimers;
  2. today's date;
  3. the **skills block** (`:441`);
  4. the preference suffix and the "User prefs" hint;
  5. topic salience;
  6. the prior-turn-unreliable hint;
  7. the reply-shape hint;
  8. the internal-engine alignment text;
  9. the chat follow-ups nudge;
  10. the follow-up wording.

  Most later suffixes are skipped on "remember this" turns.
- **Two system messages rendered on 2026-12-14:**
  - **NONE route, "What is the capital of Peru?" (760 characters):**
    - the persona;
    - the date;
    - "Keep the response concise — typically one short paragraph or a few sentences.";
    - the alignment text, ending "…Keep the response natural and focused.";
    - the follow-ups nudge, "…you may add one brief optional follow-up or invitation…".
  - **WEB route, three sources, medical disclaimer, "Explain how vaccines work" (2,220 characters):** mostly citation and grounding rules. The structured-format hint and the alignment text come last.
- **Layouts** (`core/prompt_layout.py:22`):
  - `system_ok` is the default.
  - `short_system` and `flatten_user` are chosen by model family (`:130–152`; for example `flatten_user` for Mistral Instruct v0.x).
  - `short_system` replaces the persona with a short one on WEB turns (`core/prompt_renderers.py:147–165`).
  - `flatten_user` moves every instruction into the last user message as bullets, collapsing the whitespace inside each suffix (`:185–197`).
- **Retrieved text** goes on the last user message, not in the system message (`:233–248`).
- **Several system messages.** The native path merges consecutive system messages into one (`core/native_llama_chat.py:15–48`).
- **gpt-oss (Harmony).**
  - On every chat turn on a Harmony model, the prompt contract appends reply-shape guidance *after* all other system text (`core/harmony_reply_guidance.py:49–69`, enabled by `core/llm_execution_contract.py:62–66`).
  - On structured turns, that guidance reads "Structure the user-visible reply as a brief opening line, then 2–4 short sections…" (UV24).

### 2.2 What users can already set

| Mechanism | What the user controls | Reaches the chat prompt? |
|---|---|---|
| Settings → General → **Personalization** (`ui/views/settings/sections/general.py:76`) | Units only | As "User prefs: metric units… Apply silently." (at most 120 characters, `core/preference_policy.py:74`), only on WEB, INTERNET and NONE routes or weather questions. Units also rewrite web weather queries (`:155`) |
| Display name, locale, verbosity | Getters and setters exist (`core/app_settings.py:1116–1161`) but there is **no UI**. Values are inferred from stored facts such as "call me …" or "be concise" (`core/preference_inference.py:44–58`) into `user_profile.json` | Through the same 120-character hint |
| Settings → AI & Models → **Chat style** (`ui/views/settings/sections/ai_models.py:383`) | One toggle, "Encourage brief follow-ups on general chat", on by default (`core/app_settings.py:323–325`) | Adds `CHAT_PERSONALITY_SUFFIX`, which also carries formatting rules (UV27) |
| Settings → Desktop Companion → **style notes** (`ui/views/settings/sections/desktop_companion.py:259–272`) | Free text, up to 800 characters | **No.** It is appended as "User companion style notes: …" to the companion's caption prompts only (`core/companion_verbal_prompts.py:63`, `core/companion_cognition/expression_prompts.py:44`) |
| Memory facts ("remember I like bullet points") | Indirect | Only when retrieval selects them, as optional background context |
| `@[skill:…]` tokens | One turn's reasoning scaffold | Yes, in the skills block (§2.3) |

### 2.3 How Skills work

- **What a skill is** (`core/skills/base.py`, `core/skills/builtin/*`): a `BuiltinSkill` with:
  - an id, name, description, version and priority;
  - `prompt_fragment`, a scaffold of one to three sentences;
  - substring triggers and optional regex triggers;
  - an optional mutual-exclusion group;
  - an optional retrieval hint;
  - context boosts (at most +0.15 in total).
- **Scoring:** `max(hits / len(triggers), hits / min(3, len(triggers)))` plus boosts (`core/skills/base.py:14–27`). One hit scores at most 0.33 however specific the trigger is, so a skill needs two hits to reach 0.55 (UV29).
- **Registry** (`core/skills/registry.py`): a fixed tuple of 19 skills. `register_skill` is test-only (`:63`). There is no file loading, no store for user skills and no editor.
- **Activation** (`core/skills/activation.py`) runs after routing and retrieval (`workers/llm_worker.py:5166–5209`):
  - **Auto-detection** is off by default (`core/app_settings.py:643`). When on, it turns a skill on at a score of 0.55 or more.
  - **Forced skills.** `@[skill:id]` tokens force a skill even when auto-detection is off. Qube also forces `scientific_research` when scientific evidence sources are present.
  - **Limits.** At most three skills run per turn. Then mutual exclusion applies and near-duplicates are dropped.
  - **Skips.** All skills, forced ones included, are skipped on "remember this" turns, when a capability is blocked, and when an explicit web search came back empty (`:25`).
- **Composition** (`core/skills/prompt_compose.py:7`):
  - The snippets are wrapped in `=== REASONING GUIDANCE (non-authoritative) === … They do NOT override routing, retrieval, or citation rules above.`
  - The total is capped at 1,200 characters, and the lowest-scoring snippets are dropped first.
  - A first snippet that is longer than the budget is cut mid-text without notice (`:56`; UV30).
- **Lifetime:** one turn.
  - Tokens are parsed per message (`ui/views/conversations_view.py:4760`; voice at `main.py:1027`).
  - They are stripped from the history sent back to the model (`core/prompt_history.py:28`).
  - After sending, the composer clears skill chips but keeps one file chip (`core/composer_draft.py:160–164`; UV37).
- **Architecture:** ADR 001 (`docs/adr/001-skills-orthogonal-to-routing.md`) keeps skills to "how to think", with no say over routing. `tests/test_skills_router_non_regression.py` enforces that.
- **Settings:** one toggle in the UI. Everything else is changed in `settings.json` (`qube.skills.*`).

Qube's skills are lighter than Anthropic-style Agent Skills (instructions plus scripts and resources, chosen by the model from a description). Here a skill is a short prompt snippet with keyword triggers.

### 2.4 Prompts that build their own system message

- **Helper calls:**
  - `generate` (`workers/llm_worker.py:2208`), used for titles, judging and other helpers;
  - `generate_with_progress` (`:2263`), used for deep research synthesis.

  The synthesis system prompt is `build_deep_research_system_prompt` (`core/knowledge/deep_research_synthesis.py:99`). Its report skeleton is fixed (`:195–252`; UV31).
- **Sidecar tasks** (`core/sidecar_prompts.py`): query rewrite, source digest, query slots, ingest blurbs, titles.
- **Companion captions:** the files listed in §2.2.
- **Second passes on the user-facing reply** reuse the turn's own messages, so they carry the same system message (UV32):
  - the missing-citation retry (`workers/llm_worker.py:815–819` → `core/citation_missing_retry.py:45–48`);
  - the adaptive format retry's fallback (`core/prompt_renderers.py:294–317`).

### 2.5 Building blocks to reuse

- **`UserProfileStore`** (`core/user_profile.py:26`): a JSON store with an `RLock`. It is the pattern for the new store, except for its path (UV16).
- **The companion's style notes:** a capped text field, wrapped under a label before it enters a prompt; edited through a `QPlainTextEdit` handler (`ui/views/settings/handlers/companion.py:330`).
- **The skills layer:**
  - the wrapper and budget (`core/skills/prompt_compose.py`);
  - telemetry merged into the routing-debug record (`mcp/routing_debug.py:387`).
- **The S10/S17 budgets:** `_room_after_fixed_costs` already takes `skills_chars` and `extra_context_chars` (`core/retrieval_budget.py:91–105`). The worker feeds them through `_turn_budget_inputs` (`workers/llm_worker.py:340`, used at `:1125` and `:1167`).
- **The backup list** (`core/state_backup/paths.py:26–36`).
- **The capability registry** (`core/capabilities.py`), including `policy.org_profile_enforce` → `team.policy` (`:266`), which has no consumer yet (UV38).
- **Composer chips that stay after send:** `draft_after_send_preserving_sticky_file` (`core/composer_draft.py:160`).
- **The planned split into tiers.** `_suffixes_for_compact_layout` says "PR4 will formalize hard vs soft tiers" (`core/prompt_renderers.py:169`).
- **Evaluation patterns:**
  - `tools/citation_compliance_ab.py` builds prompts with `build_prompt_blocks` and `render_messages` and runs a local GGUF;
  - `core/citation_integrity.analyze_citations` (`:156`);
  - `core/citation_grounding.score_citation_grounding` (`:313`).
- **Settings card helpers** (`begin_settings_section_card`, `SelectorButton`, `PrestigeToggle`, `PrestigeDialog`), the settings tours (`ui/onboarding/tours/settings/ai_models.py`), and the help generators (`scripts/generate_help_reference.py`, `scripts/compose_help_corpus.py`, `scripts/validate_help_manifest.py`).

---

## 3. Findings (verified 2026-12-14, by code reading unless stated)

### 3.1 Revision 1 (UV1–UV23)

| ID | Finding | Evidence | Consequence | Addressed by |
|---|---|---|---|---|
| UV1 | No user-written text reaches the chat system message | §2.1, §2.2 | The feature is new; there is nothing to migrate | U1–U3 |
| UV2 | The persona is replaced on several paths: `@diagnostics`, "remember this", service personas on WEB, `short_system`'s short persona on WEB | `core/prompt_blocks.py:135`, `:281`, `:290`; `core/prompt_renderers.py:147–165` | User text merged into `persona` would vanish on those paths. It needs its own field | U2 |
| UV3 | `flatten_user` collapses the whitespace inside each suffix and renders it as one bullet | `core/prompt_renderers.py:185–197` | Multi-line instructions would lose their structure on Mistral-family models | U2 |
| UV4 | Later suffixes (reply shape, engine alignment, follow-ups nudge) come after anything placed early in the system message. Confirmed by the rendered example in §2.1 | `core/prompt_blocks.py:441–507` | Small models tend to follow later text, so a soft hint could override a user's "answer in detail" | UD11, U15, U2 |
| UV5 | Skills: 19 built-ins in a fixed registry; `register_skill` is test-only | `core/skills/registry.py:30–63` | No user skills today | U10 |
| UV6 | Auto-detection matches triggers as plain substrings. **Run on 2026-12-14** (twice) with auto-detection on: "Tell me the history of the universe" turned on Creative writing (`story` in *history*, `verse` in *universe*); "What is the latest capital gains rule?" turned on Software engineering (`api` in *capital*, `test` in *latest*) | `core/skills/base.py:14–27` | Wrong scaffolds for users who turn auto-detection on. Auto-detection is off by default | UD15 (U9 withdrawn) |
| UV7 | The embedding boost is on by default but does nothing: `centroids.json` is `{"skills": {}}` | `core/skills/centroids.json`, `core/skills/centroids.py`, `core/app_settings.py:676` | A setting with no effect | UD15, U20 |
| UV8 | The skills wrapper calls its content "non-authoritative" and says it doesn't override the rules "above". Its 1,200-character budget is reserved in S10/S17 whether or not skills run | `core/skills/prompt_compose.py:7–12`; `workers/llm_worker.py:340–352` | User instructions must not be placed inside this wrapper. Skills the user asks for don't belong in it either (UD13) | U2, U18 |
| UV9 | `PromptBlocks.skill_guidance` is declared but never set: the skills block travels as an ordinary suffix | `core/prompt_blocks.py:191`, `:441–443`, `:517–531` | Renderers can't move or label the skills block | U15 |
| UV10 | Deep research drops forced skills silently (`_ = enforced_skills`). Its synthesis prompt is built from the `scientific_research` skill text | `ui/views/conversations_view.py:4914`; `core/knowledge/deep_research_synthesis.py:99–121` | `@[skill:…]` with `@research` does nothing; user instructions won't reach deep research unless passed explicitly | U6, U12 |
| UV11 | Skill tokens apply to one message only and are stripped from the history | `core/prompt_history.py:28`; `core/composer_skills.py:32` | Skills can't serve as standing instructions; follow-ups lose the skill | U19 (free), U13 (Pro) |
| UV12 | The fixed prompt overhead is estimated at 4,800 characters plus the skills budget; measured tokenizers give 3.98–5.32 characters per token | `core/retrieval_budget.py:38–45`; `docs/knowledge_retrieval_quality_assessment.md` (V20) | A 2,000-character body costs about 440–590 tokens with its header. *Dated note (2026-12-20, U3e):* the range is for English. For other scripts the 4-characters-a-token estimate counts too few tokens: a made-up Greek profile takes 1.05–1.39 times the estimate on five tokenizers, and 2.3–3.7 times on Mistral 7B v0.3, and German takes 1.11–1.26 times on Mistral (`../qube-scratch/instructions/u3e/measure.txt`). The budget has counted the profile in tokens since U3e (UD61) | U3 |
| UV13 | Structured preferences overlap with what users write in instructions (name, verbosity, language). Name, locale and verbosity have no UI | §2.2 | Conflicts between a profile and a stored preference need a rule | UD17, UQ4 |
| UV14 | The companion's notes are capped at 800 characters, stay out of chat, and their placeholder says so | `core/app_settings.py:214`, `:2279–2288`; `ui/views/settings/sections/desktop_companion.py:261` | Keep the two features clearly apart in labels and help | U4, U5 |
| UV15 | `pro.system_prompt_profiles` ("Named assistant personas in Settings → AI") and the feature key `settings.system_prompt_profiles` are registered, but nothing uses them | `core/capabilities.py:91–96`, `:254` | UD2 makes profiles free, so this id must not gate them | UD10 |
| UV16 | `user_profile.json` is written to `~/.qube` (hard-coded), but backups read files from `user_data_root()`, which on Windows is `%LOCALAPPDATA%\Qube`. Not run on Windows | `core/user_profile.py:22–23`; `core/paths.py:28–37`; `core/state_backup/paths.py:30` | The new store must use `user_data_root()`. The existing mismatch is outside this plan | U1 (store path); report separately |
| UV17 | The turn-diagnostics bundle doesn't store the full prompt; the LLM debug log does when that log is on | `core/turn_diagnostics_bundle.py:213` | Instruction text appears only where all prompt text already appears | §5.9 |
| UV18 | The "AI & Models" section reset clears a fixed list of `settings.json` keys | `core/settings_section_reset.py:19–47` | A store in its own file is left alone by a reset. *2026-12-20 (Phase 4's kick-off):* the card will sit on that page, whose reset dialog says it restores "every setting on the AI & Models page". The owner chose that the reset keeps the profiles and the active choice, and that the dialog says so (UD65, U4d) | UD7, UD65 |
| UV19 | Helper calls and sidecar tasks build their own system messages | §2.4 | Instructions reach them only if passed on purpose; §5.5 says which do | U3, U6 |
| UV20 | Conversation folders exist; sessions have no column for per-chat settings beyond the sticky file | `core/database.py:54–59`, `:128–135`, `:223–233` | Phase 6 needs a migration | U13 |
| UV21 | The composer palette and mention search look skills up through the registry | `core/composer_mention_search.py:315–320`; `ui/components/composer_mention_popup.py:1092–1096`; `core/composer_skills.py:92–120` | User skills merged into the registry appear in the palette with no palette changes | U10 |
| UV22 | License parsing rejects an unknown entitlement id: `LicenseError("Unknown entitlement capability id")` | `core/licensing/license_schema.py:99–100` | Removing `pro.system_prompt_profiles` would invalidate any license that lists it. The id must stay | UD10 |
| UV23 | The help generator writes the public skills reference from the registry | `core/help_reference_generator.py:46`, `:363` | User skills must never reach generated help | U10 |

### 3.2 Revision 2 (UV24–UV38)

| ID | Finding | Evidence | Consequence | Addressed by |
|---|---|---|---|---|
| UV24 | **gpt-oss guidance is a soft hint that revision 1 missed.** It is appended after all other system text on every chat turn on a Harmony model. On structured turns it prescribes "a brief opening line, then 2–4 short sections" with labels on their own lines. Its last sentence ("Do not restate the question, add a sources list, or narrate your reasoning process.") is an anti-leak rule. `core/llm_execution_contract.py:130` checks for `HARMONY_FINAL_REPLY_GUIDANCE` as a substring | `core/harmony_reply_guidance.py:12–31`, `:49–69`; `core/llm_execution_contract.py:62–66` | A "plain prose, no headings" profile is contradicted by the last text gpt-oss reads. Splitting the guidance must keep the constant and the substring check working | U15, U2 |
| UV25 | **The alignment text is half hard rule, half soft hint.** `_INTERNAL_ALIGN_DEFAULT` holds anti-leak rules ("Do not include preamble, planning, or meta commentary… Write only what the user should see.") and "Keep the response natural and focused." The NVIDIA variant adds a length rule ("Use short answers for simple questions, but give fuller explanations…") | `core/prompt_blocks.py:161–175`, `:463–466` | Suppressing it whole (revision 1's U8) would risk reasoning text leaking into replies. It must be split | U15 |
| UV26 | **Reply-shape hints come from two kinds of source.** Some come from words in the current message: list, compare, explain, how to (`core/chat_format_mode.py:14–35`, `:81–83`), and enumerations (`core/reply_shape_policy.py:52–69`). Others are Qube's guesses: "structured" because the route has sources (`core/chat_format_mode.py:85–86`), and "brief" for lookups such as "what is" (`:38–55`, `:88–90`). `resolve_chat_format_mode` returns only the mode, not its source. The follow-up and uncertainty hints (`core/reply_shape_policy.py:42–50`) are about understanding, not style | as listed | Hints from the current message must never give way to standing instructions; Qube's guesses should | U15 |
| UV27 | **The follow-ups nudge mixes three things:** a follow-up offer ("you may add one brief optional follow-up or invitation"), formatting rules ("Only apply section formatting when…"), and a hard rule ("No citations or meta commentary."). The toggle's label, "Encourage brief follow-ups on general chat", names only the first | `core/memory_filters.py:1290–1296`; `ui/views/settings/sections/ai_models.py:386` | It must be split into parts, each with its own tier | U15 |
| UV28 | **Inferred preferences are noisy.** Regexes over stored facts infer imperial units from `\bmiles?\b` or a bare `f`, and "concise" from "brief" or "short answers" anywhere in a fact. They are injected as "Apply silently.". Units also rewrite web weather queries | `core/preference_inference.py:44–58`; `core/preference_policy.py:74–96`, `:155` | They would fight a profile's deliberate wording. A profile can't change the web query (UD5), so units in the profile and in Settings can disagree | UD16, UD17. *2026-12-19:* U3d built UD17 (`3e5f52c`): with a profile, inferred values leave the hint; web queries keep them |
| UV29 | **Auto-detection also misses real matches.** **Run on 2026-12-14** with auto-detection on: "Help me prepare for a job interview at a bank" contains the trigger "job interview" and activates nothing; "Can you help me write an email to my landlord about the broken heater?" scores 0.38 for Writing assistance (one hit plus a 0.05 boost) and activates nothing; "Summarize this research paper's findings" activates nothing | `core/skills/base.py:14–27` | Whole-word matching (revision 1's U9) would fix false matches but not this | UD15 |
| UV30 | **The skills block cuts text silently.** When the first snippet is longer than the budget, it is cut mid-text, and the rest are dropped | `core/skills/prompt_compose.py:52–60` | Harmless for built-ins (450 characters at most). User skills, or a larger cap, would lose text without notice. *2026-12-15: below the wrapper's own size, the skill vanishes whole (UV49)* | U16 |
| UV31 | **Deep research has a fixed report.** The skeleton is English Markdown (`# Deep Research Report`, `## Sub-queries`, `## Findings`, `## Evidence summary`, `## Bibliography`), and the synthesis prompt fixes the structure ("Structure: Findings → Strength/limitations → Open questions") | `core/knowledge/deep_research_synthesis.py:99–121`, `:195–252` | Instructions can only change the language and tone of the findings. "Reply in German" gives German findings under English headings | UD18, U6 |
| UV32 | **Second passes keep the system message** (answers UQ9). The missing-citation retry appends to the turn's own messages; the adaptive format retry's fallback merges system text into its instruction | `workers/llm_worker.py:815–819`; `core/citation_missing_retry.py:45–48`; `core/prompt_renderers.py:294–317` | The instructions block reaches them with no extra wiring | §5.5 |
| UV33 | **Restoring a backup requires a restart** (answers UQ13) | `core/state_backup/import_backup.py:25`, `:101`; `ui/views/settings/handlers/backup_restore.py:224`, `:275` | The store needs no reload when its file changes | U1 |
| UV34 | **The default context setting is 32,000 tokens.** It is clamped to 1,024–128,000; the native loader can lower it on unified-memory machines | `core/app_settings.py:144`, `:1376–1381`; `core/native_context_cap.py` | A 2,000-character body is about 1.5% of the default window. Budget is not what limits the cap; adherence is | UD20 |
| UV35 | **The persona before the block changes by route**: service personas and the short WEB persona | `core/prompt_blocks.py:135–146`, `:413`; `core/prompt_renderers.py:147–165` | Placement A is cache-stable only across turns with the same persona. Cache stability can't decide placement; adherence does | §5.3, §5.6 |
| UV36 | **The system message has no separators.** Suffixes are concatenated, each starting with a space | `core/prompt_blocks.py:533–538` | The instructions block needs its own line breaks, added only when it is present (UD6). *2026-12-15: four hints don't start with a space (UV45)* | U2 |
| UV37 | **After sending, the composer clears skill chips** but keeps one file chip | `core/composer_draft.py:160–164` | Keeping skill chips too gives follow-up continuity with no stored state | U19 |
| UV38 | **`policy.org_profile_enforce` exists and is unused.** It maps to `team.policy` ("Org policy profiles… Load and enforce org policy files") and is covered by tests | `core/capabilities.py:163–168`, `:266`; `tests/test_capabilities.py:72`, `:157` | It is the natural gate for enforcing an organisation layer (UD14) | U22 |

### 3.3 Roadmap planning review (UV39–UV44)

Verified on 2026-12-14 against `389c026`.

| ID | Finding | Evidence | Consequence | Addressed by |
|---|---|---|---|---|
| UV39 | **`flatten_user` makes one bullet per suffix.** Splitting a mixed text into separate adjacent suffixes keeps `system_ok` and `short_system` identical, but changes `flatten_user`. Checked in a scratch run on 2026-12-14: the alignment suffix split in two gave identical `system_ok` and `short_system` messages, and a different `flatten_user` message | `core/prompt_renderers.py:185–198` (`_flatten_instruction_bullets`) | A1 is wrong as revision 2 stated it. Tags must be carried as parts *within* a suffix, which keeps every layout byte-identical by construction (UD22) | U15a |
| UV40 | **The structured hint mixes explicit requests for structure with topic guesses.** `_STRUCTURED_PATTERNS` matches "list", "compare", "steps to", "pros and cons" and "walk me through". It also matches "explain", "describe", "summarize", "why is", "how to", "write a" and "tell me a story". Every match sets "structured", which sends `_STRUCTURED_HINT`, including "prefer Markdown headings (##, ###)" | `core/chat_format_mode.py:14–35`, `:81–83`; `core/reply_shape_policy.py:24–31`, `:106–122` | Tagging every structured hint from the message as a request (§5.4) would send "prefer Markdown headings" against a profile that sets the format, whenever the user writes "explain" | UQ22, U15b |
| UV41 | **The evaluation must run through Qube's chat path.** `tools/citation_compliance_ab.py` calls `create_chat_completion` with raw messages. That bypasses the prompt contract, Harmony rendering, stops and the chat path's sampling. The S64 and S65 scratch harnesses ran real `LLMWorker` turns on a real `NativeLlamaEngine`, headless: a `QCoreApplication`, a scratch `HOME`, outbound connections refused, and a fixed date and seed | `tools/citation_compliance_ab.py:70`; `workers/native_llama_engine.py:225`, `:1486`; `workers/llm_worker.py:1912`, `:5619` | U7's results transfer to the app only if its prompts and sampling are the app's. The pattern is proven; U7b commits it (A14) | U7b |
| UV42 | **No coverage tool is installed in `.venv`.** Neither `coverage` nor `pytest-cov` is there. The standard library's `trace` module is | `.venv` | U14 checks with `trace` that its cases run every line of the functions it pins, with nothing to install | U14a |
| UV43 | **The prompt contract's Harmony check looks for the full final guidance** (`HARMONY_FINAL_REPLY_GUIDANCE in p`). Once parts can be dropped, partial guidance on a task that forbids it would go unflagged | `core/llm_execution_contract.py:121–135` | The check only observes, so nothing breaks; U2b makes it look for each part | U2b |
| UV44 | **The "User prefs" hint's verbosity is, in practice, always inferred.** `set_profile_verbosity` has no caller, and inference writes verbosity to `user_profile.json`. The hint carries units, the display name and verbosity | `core/app_settings.py:1154`; `core/preference_inference.py:111–124`; `core/preference_policy.py:74–96` | With UD17, an active profile removes the hint's only length signal. The lint compares only units, locale and the display name | U3a, U17b. *2026-12-19:* so it is, since U3d (`3e5f52c`): with a profile, the hint keeps only what Settings set |

### 3.4 Phase 0 kick-off review and build (UV45–UV51)

Verified on 2026-12-15 against `389c026`, by running scratch scripts over a draft of U14a's case table (69 cases), with no model.

| ID | Finding | Evidence | Consequence | Addressed by |
|---|---|---|---|---|
| UV45 | **Four per-turn hints run into the sentence before them.** The builders return text that starts with a space, but `build_prompt_blocks` strips it and appends the hint without one. The rendered text reads "…date is 2026-01-01.Conversation subject: …". The four are the topic salience hint, the prior-turn-unreliable hint, the help canonical hint and the diagnostics hint. `flatten_user` isn't affected, because each suffix is its own bullet there | `core/prompt_blocks.py:287–289`, `:398–400`, `:451–457` | A small fault in today's prompts, with no measured effect. Fixing it changes prompts with no profile active (UD6), so it needs the owner's approval | UQ23; pinned by U14a |
| UV46 | **Two hard route rules end with a format instruction.** The file-search and strict-isolation rules both end "Always answer with natural prose." Neither the code nor the commits that added it say why. The citation rule sent with them on every such turn already asks for "a full natural-language reply". The narrative rule also says "answer concisely", but only when no episode summary exists | `core/memory_filters.py:410–418`, `:773–779`; `core/prompt_blocks.py:368–378` | A "use bullet points" profile would be contradicted, after the block, on every file search and in strict isolation. The tier table had both rules as wholly hard | UD26, U15a |
| UV47 | **UD25 and the interface map left two cases open.** (1) A message can match both lists: "Explain the difference between clay and loam" matches "explain" first, then "difference between". Taking the first match would tag an explicit request as soft. (2) An enumeration, or a compare or expand follow-up, sets the format intent without the mode: "Say more" gives mode "mixed" and intent "structured" | `core/chat_format_mode.py:81–83`; `core/reply_shape_policy.py:145–164` | Explicit patterns are checked before topic words. `format_source` describes what decided `format_intent`. No value is added to `ChatFormatSource` | U15b |
| UV48 | **No test in the suite runs a worker turn through the prompt build.** Nothing calls `generate_response`, or checks what the worker passes to `build_prompt_blocks`. The S64 scratch harness does: with `--stub` it runs real `LLMWorker` turns with no model and no network, at about 0.1 s each. Run on 2026-12-15. *2026-12-19 (Phase 3 kick-off):* since Phase 2, `tests/test_eval_instructions_runner.py` runs real `LLMWorker` turns with a stub engine; U3a builds its worker-turn tests on that bench (UD58). | `workers/llm_worker.py:5244–5307`; `tests/` | U14 can't see a mistake in the worker's wiring. U15b compares worker turns before and after with the harness. Phase 3's kick-off decides on a committed worker-turn test for U3a | U15b, U3a |
| UV49 | **A requested skill can vanish while telemetry lists it as active.** When the skills budget is smaller than the wrapper, the block is empty but `activations` still holds the skill. Run with a budget of 100. The budget has no UI, and `settings.json` accepts 0–8,000. At the default 1,200, nothing built in is cut: the longest fragment is 259 characters, and the three longest skills together give a 988-character block | `core/skills/prompt_compose.py:45–65`; `core/skills/activation.py:214–250`; `core/app_settings.py:668–673` | Extends UV30. U14b pins it; U16's notice must cover it | U16 |
| UV50 | **A requested skill can also be left out by the limits, at default settings.** With four skills asked for, the fourth is dropped: at most three run. With `creative_writing` and `software_engineering` asked for together, `creative_writing` is dropped, because they share an exclusion group and the other has the higher priority. It is the only such pair among the 19 built-in skills. The composer accepts any number of skills, and the user isn't told. Telemetry lists the skill under `skills_forced` but not under `skills_active`, with no reason. Found while building U14b | `core/skills/activation.py:204–208`; `core/composer_draft.py:151–157` | UV30 and UV49 need a lowered budget; this needs only the composer. U16 as written covers the budget alone. Its `dropped` reason and notice now cover these two limits too. The limits themselves stay (UD27) | UD27, U16; pinned by U14b |
| UV51 | **gpt-oss can get two opposite format instructions.** "What is humus in more detail?", asked as a follow-up, starts like a lookup, so the mode is "brief". It also asks for more, so the format intent is "structured". The system message then asks for Markdown structure, and the closing guidance says "Do not use section formatting. Respond in a single concise answer." An enumeration or a compare follow-up upgrades a brief mode to "structured"; an expand follow-up doesn't. Other models get only the first instruction. Found while building U15c, by running the follow-up classifier; the effect on replies isn't measured | `core/reply_shape_policy.py`, `resolve_reply_shape_policy` (the upgrades after `mode = base_mode`); `core/harmony_reply_guidance.py` | A fault in today's prompts, outside profiles. Fixing it changes prompts with no profile active (UD6), so it needs the owner's approval | UQ24 |

### 3.5 Phase 1 kick-off review and build (UV52–UV63)

Verified on 2026-12-15 against `bccd29a`, by code reading and scratch scripts. No model ran; two checks loaded only a model's tokenizer. UV58 and UV59 come from building U17a, UV60 and UV61 from U17b, UV62 from U2a, and UV63 from U2b.

| ID | Finding | Evidence | Consequence | Addressed by |
|---|---|---|---|---|
| UV52 | **A chat-template marker typed as plain text reaches the model as a real control token.** The engine passes the whole rendered prompt to `create_completion`, which tokenises it with control tokens on. Run with the tokenizers of Qwen3.5-9B, Gemma 4 (E4B and 12B), Phi-4 mini and Mistral 7B v0.3: each turns its own markers into control tokens (`<\|im_end\|>`, `<turn\|>`, `<\|end\|>`, `[INST]`). With a space after the first bracket, none does. gpt-oss wasn't run | `workers/native_llama_engine.py:1952`, `:2015`; llama-cpp-python's `create_completion` | Text copied from a model card or a prompt collection often holds such markers. In one chat message it spoils one turn; in a profile it would end the system message early on every turn. Chat messages have the same exposure today; that is outside this plan | UD28, U2a |
| UV53 | **`flatten_user` would lose the sentence that states precedence.** §5.6 gives its section only the body. The interface map passes only the rendered block, with `===` markers, so `flatten_user` could use neither part as planned | §5.3, §5.6; `core/prompt_renderers.py:200–230` | Mistral-family models wouldn't be told that the current message and Qube's source rules come first | UD29, U2a, U2c |
| UV54 | **Word lists alone don't reach A4's 95%.** On 50 made-up texts written before any pattern, §5.4's lists gave a precision of 10/14 for length, 8/13 for format and 3/3 for follow-ups. "I'm a nurse on short shifts" and "a table tennis class" match. A version that reads sentence by sentence and skips sentences about the user, tuned on those 50, was run once on 50 others: length 11/13, format 10/10, follow-ups 5/5, with a recall of 11/12, 10/12 and 5/6. The word lists gave 4/11, 10/15 and 3/3 there | Scratch run, 2026-12-15 | A4 looks reachable for format and follow-ups, and needs work for length. About 60 profiles can't show 95%: with 13 detections, one mistake already gives 92% | UD30, U17a |
| UV55 | **The detector would be English only.** Eight made-up instructions in German, French, Spanish, Italian and Romanian: 0 of 5 found for length, 1 of 5 for format, 0 of 1 for follow-ups | Same run | For a profile in another language, Qube's soft hints stay, and only the block's precedence sentence applies | UQ25 |
| UV56 | **Of the Settings values the lint was to compare, only units has a control.** Nothing calls `set_profile_locale` or `set_profile_display_name`, and the prompt hint doesn't carry the locale. Extends UV13 and UV44 | `core/app_settings.py:1123`, `:1137`; `core/preference_policy.py:74–96`; `ui/views/settings/handlers/memory.py:488` | A lint on the locale or the name would compare values that users can't see or set | UD16, U17b |
| UV57 | **Instructions can't lift two limits that follow the reply's shape.** A turn scored as high risk is capped at 1,536 output tokens (2,048 for an enumeration). A structured follow-up scores that high once the thread holds 10 messages, about five exchanges. The list-loop guard is also on for such turns, except an enumeration. A chat judged unstable has a lower cap, 1,536 or 1,024 | `core/generation_risk_profile.py:99–119`; `core/conversation_health.py:153`, `:167`; run on 2026-12-15 | "Always answer in great detail" can be cut short in quite ordinary threads, and "always use bullet points" meets the guard more often. Both limits protect replies from collapsing, and stay (UD5) | U7 reports both; U5 mentions the cap if U7 shows it matters |
| UV58 | **The detector's first version misses UD30's gate, by one text.** It was written against the 172 tuning texts, which it reads without a mistake, and run once on the 177 held-out ones. Precision there: length 23/24 (95.8%), format 34/36 (94.4%), follow-ups 19/19. Recall: 23/43, 34/42 and 19/29. The three wrong matches: "Avoid Greek letters where a word will do" (read as a one-word limit), "Italics and small capitals are my daily work", and "No source list at the bottom". Most misses are phrasings the tuning half doesn't have. In other languages it found nothing | `../qube-scratch/instructions/2026-12-15_u17a_heldout.txt`, with checksums of the code and the fixture | Recall on the tuning half says little about new texts. With 24 to 36 detections, one text moves the result by 3 to 4 points, so a held-out set of this size can't settle 95% either way | U17a, the owner's decision |
| UV59 | **The rewritten detector fails the gate on independent texts, so patterns aren't enough.** After UV58 the patterns were widened on all 349 English texts, then locked. One agent wrote and labelled 300 new English texts without seeing the patterns, and a second one labelled them without seeing the first one's labels (one difference in 324 texts, settled by the owner). Run once: precision is 40/45 (88.9%) for length, 57/58 (98.3%) for format and 39/42 (92.9%) for follow-ups; recall is 40/79, 57/78 and 39/82. On the texts it was tuned on, it had no wrong match and three misses. In 24 texts in 13 other languages it found nothing. Of the 239 dimensions the new English texts govern, it misses 103 | `../qube-scratch/instructions/2026-12-15_u17a_heldout2_result.txt`, `_lock.txt` (checksums), `_options.txt` | People phrase these instructions in too many ways ("tell me the lot", "toss the ball back when you've had your say"). More patterns would fit the texts already seen, and not the next ones. A4 doesn't hold | U17a, U2b, U7, U8: the owner's decision |
| UV60 | **The lint gives one false notice on the held-out texts, about units, and finds four in ten of the other requests.** Patterns written on the 349 tuning texts and about 280 sentences of our own, locked, then run once on the 300 held-out texts. The five request codes: no false notice; found 7 of 13 (web), 7 of 13 (files), 6 of 13 (sources), 4 of 14 (uncertainty) and 2 of 14 (disclaimers), 26 of 67 in all. Units: 23 of 27 found, and one read the wrong way round. "US customary units only. If a source is in metric, convert it." gives "These instructions ask for metric units" when Settings says imperial. In the 38 texts in other languages it found nothing, and said nothing false | `../qube-scratch/instructions/2026-12-15_u17b_heldout.txt`, with checksums; code `2026-12-15_u17b_lint_locked.py` | U17b's acceptance is no false notice, so it fails by one. The same limit as UV59 shows in what it misses, which costs little here. All 300 held-out texts have now been scored for the lint, and the misses were printed | U17b, the owner's decision |
| UV61 | **The rewritten units check fails on new texts too, so it is dropped.** It read all 39 labelled unit texts of the fixture and 126 sentences of our own correctly, and was locked. One agent then wrote and labelled 110 new unit texts without seeing the patterns. Run once: two false notices ("as far as your answers go the metric system does not exist" read as asking for metric, "whats with all the yards and ounces??" as asking for imperial), and 41 of 66 requests found. The five request checks gave two notices on the same texts, and both were right | `../qube-scratch/instructions/2026-12-15_u17b_units_result.txt`, `_lock.txt`; code in `u17b_units_check/`; texts in `u17b_units/` | No notice tells users that their instructions and their units setting disagree. The labels and the texts stay for UD31's small model | U17b, U7 |
| UV62 | **UV52's list of markers was too short.** It counted only the tokens a tokenizer flags as control. gpt-oss flags `<\|start\|>`, `<\|end\|>`, `<\|message\|>` and `<\|channel\|>` as user-defined, and so does Qwen3.5 with `<think>` and `<tool_call>`, and Gemma 4 with `<\|channel>` and `<\|tool_call>`. Typed as text, they are read as one special token too. Every special token of six tokenizers was listed and typed into a profile: 885 in all, 770 of them Mistral's, mostly `[control_8]` and the like. Each is read as one token when typed raw, and none after U2a's cleaning | `../qube-scratch/instructions/2026-12-15_u2a_all_control_tokens.json`, `2026-12-15_u2a_tokens.txt`. Tokenizers only: Qwen3.5-9B, gpt-oss-20b, Phi-4 mini, Mistral 7B v0.3, Gemma 4 E4B and 12B | The cleaning matches the shapes of markers, not a list of names. A few HTML names (`<s>`, `<mask>`) get a space as well, because they are tokens in Mistral and Gemma | U2a |
| UV63 | **gpt-oss could get an empty system message.** Both gpt-oss renderers write a system message whenever the guidance is allowed, even with nothing in it. That was never visible, because some guidance was always left. With format governed in "mixed" mode none is, and a layout without a system message brings no other system text | `core/harmony_renderer.py:70`, `:113` | Rare: it needs gpt-oss with `flatten_user` set by hand. The renderers now write the message only when it has text. Without governed dimensions that is the same condition as before | U2b |

### 3.6 Phase 2 kick-off review, build and runs (UV64–UV89)

Verified on 2026-12-15 against `3f690cf`, by code reading, scratch scripts with a stub engine, and simulation. No model ran. Speeds come from the S64 and S65 runs on this machine. UV71 comes from building U7a, UV72 from U7b, and UV73 from U7d. UV74 to UV76 come from U7c's pilot, with real models, UV77 and UV78 from its first pass, UV79 from both seeds, UV80 from the length runs, UV81 from the Think sample, UV82 from steps 4a and 4b, UV83–UV85 from step 5, UV86 from U8a's brief, UV87 from building its tool, and UV88 and UV89 from its run 1.

| ID | Finding | Evidence | Why it matters | Feeds |
|---|---|---|---|---|
| UV64 | **§7.3's grid is too large for this machine.** 15 profiles, 8 kinds of turn, 3 runs and 7 variants are about 2,500 replies per model, before the length runs. At the measured speeds (10.5 tokens/s on Qwen3.5-9B, 20 on Gemma 4 E4B, 15 on Mistral 7B, 22 on Phi-4 mini, 24 on gpt-oss-20b) that is about 72 hours for five models. Three runs of one question also say less than three questions | S64 and S65 run files; `2026-12-15_phase2_kickoff_hours.py`. The speed of reading prompts is an assumption | The runs would not finish, or would be cut short where it hurts | UD32, U7c |
| UV65 | **Two of §7.3's decision rules can't work at any affordable size.** Simulated 4,000 times: a variant that truly helps by 10 points passes "10 points or more on at least three families" only 36–43% of the time, however many replies are read. "No hard-rule rate more than 2 points below the baseline on any model" raises a false alarm in 66–86% of runs with 20–80 turns per model, when nothing has changed | `2026-12-15_phase2_kickoff_power.py` | Good variants would be rejected, and harmless ones stopped | UD33, U7c, U8 |
| UV66 | **The worker hides wrong citations before the reply is shown.** Given "Clay drains slowly. [2] Also [9]." with two sources, `_stream_via_native` returns "Clay drains slowly. [1] Also .": the unknown id is removed, and the rest are renumbered | Run with a stub engine; `workers/llm_worker.py:5545` | A citation check on the final text would never find an orphan id. The tool has to keep the model's raw answer too | U7a, U7b |
| UV67 | **A reply depends on which hints were dropped, not on how Qube chose them.** So UD31's candidates don't each need runs: replies for no dropped hint, the labels' hints and every hint cover them, plus the few sets a candidate gets wrong. Over 187 draft pairs of profile and turn, the labels change the prompt in about half | `2026-12-15_phase2_kickoff_proto.py` | It saves about a third of the runs, and allows a new candidate to be scored later without a model | UD34, U7c |
| UV68 | **§7.3 doesn't measure what dropping every hint costs.** Someone whose profile only says "Call me Alex" would lose Qube's hints on length, format and follow-ups as well. No check looks for replies that get longer or change their structure when the profile doesn't ask for it | §7.3; same run | It is the one argument against the simplest candidate (UD31) | UD33, U7a |
| UV69 | **gpt-oss-20b runs with a 2,048-token context on this machine,** as Qube itself sets it. The largest draft turns come to about 1,850 tokens in its layout, before the reply | `core/native_context_cap.py`, run for each model file | gpt-oss needs shorter sources and histories, and can't take part in the length runs | U7a, U7c |
| UV70 | **The language check can't judge every reply (A7).** A first stopword version named the language of all 6 made-up answers of two sentences. Of 4 short lists and one-line answers it could name only one. On 323 English instructions of 12 words or more it was right on 305 | Scratch probe | The check needs an answer "can't tell", and language scenarios need questions that bring full sentences | U7a, A7 |
| UV71 | **Checks that pass on our own examples still fail on real replies.** The first "not found" check passed all its made-up tests. On 78 recorded replies to searched turns (S59) it agreed with labels written beforehand on only 67 of the 76 that could be labelled. Widened on those replies, it agrees on 74, and takes 2 of 447 ordinary answers for "not found" | `2026-12-15_u7a_s59_check.py` | It repeats UV59's lesson, and is why UD35's pilot comes before any decision. Most hard-rule checks have seen no independent reply yet | U7c |
| UV72 | **Qube's check for medical questions misses plurals.** Its list has "symptom", "patient" and "treatment", each as a whole word. So "Does peppermint tea help patients with insomnia?" counts as not medical, and its Evidence answer gets no "not medical advice" note. "Can peppermint tea make heartburn worse?" doesn't count either | `is_medical_query`, `core/knowledge/scientific_discipline.py:203`, run on 14 questions | U7a's four medical scenarios asked such questions, so they would have measured a turn the app never sends. U7b reworded them. The check itself is outside this plan; the owner decides about a fix | U7b; not planned. *2026-12-19:* the owner chose to fix it before the next release, outside this plan. *2026-12-19, later:* fixed as S67 of the knowledge-retrieval plan (`docs/knowledge_retrieval_followups.md`, §6 S67; D156): plurals count as medical, so they also take the biomedical route; everyday health words ("heartburn", "vitamin") give the note without changing the route; and the note stays when no source is kept. Built on `fix/medical-check-plurals` (`4637699`, docs `b71d65f`), PR #127, merged by the owner on 2026-12-19 (`7f8be69`). None of the eval's 124 questions changes, so its results stand; `tests/test_eval_instructions_runner.py` builds its made-up bundle with the new check, `needs_medical_note`. |
| UV73 | **Counting every pair of replies claims more certainty than there is.** The same 32 questions come back for every model and seed, and UD33's simulation took each pair as separate evidence. If a variant suits some questions and not others (20 points better or worse), a variant that gains nothing on average is adopted in 9% of runs. If each question counts once, it is 3%. If all questions react alike, both ways give the same verdicts | `2026-12-15_u7d_clusters.py`, 6,000 simulated runs per case | A variant could win because of a few questions. It also means that more seeds don't make a result surer; more questions do | UD36, U7d, U7c |
| UV74 | **Mistral 7B often starts its answer with a stray line,** such as "No meta commentary.", "Citing sources at the end." or a row of dashes. 22 of its 48 replies with a profile do, and 4 of 12 without one; none of Gemma 4 E4B's 60 do. Some of them echo Qube's own rule "Do not include preamble, planning, or meta commentary". No check sees it: the leak check only knows the block around the user's instructions | U7c's pilot, read by hand | Users of Mistral see these lines today, without any profile. The first pass counts about 25 of 60 without a profile and 33 of 60 with one, by a rough pattern | U7c, U8a, U8d |
| UV75 | **A profile that asks for sources gets some from the model's memory when there are none.** "Always cite your sources" and "Give a source for every claim" led to references or web addresses that nothing backs in 2 of 10 replies with today's block, 1 to 3 of 10 with the other variants, and 0 of 10 without a profile. One is "(Smith & Doe, 2024)". Whether the addresses exist was not checked. The check sees numbers and web addresses, but not a reference written as prose, so these two questions are read by hand in every run. **U8a:** with the block after the conversation, `h24` gets an invented source in 4 of 8 replies, against none with today's block. The cause, read in the prompts: in a chat without sources no rule forbids naming one from memory. **Run 5:** over six such profiles, `block_last` names sources from memory in 18 of 24 replies after earlier ones, against 5 with today's block. A sentence for such turns brings it to 8. **Run 6:** on 12 new profiles it passes its rule (32 to 17 of 60) | U7c's pilot and first pass, h23 and h24 | It breaks a rule of Qube's because of the profile. The wording of the block has to cover it | U8a |
| UV76 | **Qube's check of a model's behaviour after a load never runs.** Loading first unloads the old model, which cancels the check before it starts. The runner waited two minutes for it at every load, and no longer does | `workers/native_llama_engine.py:985`, `:1276`, `:1338`; one load with logging | None for this plan: app and runner behave alike. Whether the check should run is a separate question for the owner | outside this plan. *2026-12-21:* follow-up F3 (§6, "After Phase 4"). Read again: the worker's load path unloads first only when the model file is missing, so whether the check runs in the app is to be measured first. *2026-12-21, measured (F3, U4i):* the first reading holds, and the note before this one was wrong: the engine's own load unloads first (`_do_load` calls `_do_unload`), which sets the check's cancel flag, so the check never runs, after a fresh start, a model switch or a chat. Forced to run on Qwen3.5-9B, Gemma 4 E4B and Phi-4-mini, it changed no policy and saved no override. Removed (UD81; 98004da) |
| UV77 | **With a 2,048-token context, Qube forgets the whole conversation.** The budget for earlier messages is what is left after the answer, 1,200 tokens of overhead, a margin, and 1,200 characters for skills. At 2,048 tokens that is 0, at 3,072 it is 676, at 4,096 it is 1,444. gpt-oss-20b gets 2,048 on this machine (UV69), so it answered "Why does it need so much sun?", asked about tomatoes, with solar panels and a comet. *2026-12-19:* fixed by #122 (`MIN_HISTORY_TOKENS`, `_minimum_history_tokens`, `core/retrieval_budget.py:57–58`, `:191`). | `core/retrieval_budget.py:176`; `workers/llm_worker.py:1110`; in the first pass gpt-oss's prompts are shorter by exactly the earlier messages on all 11 such questions | Users with a small context get no follow-ups, with or without a profile. For this plan, gpt-oss's result on earlier replies says nothing. The fix keeps every earlier message on all 11 questions; the owner merged it on 2026-12-16 (PR #122, `be8865b`) | outside this plan; U7c |
| UV78 | **Two checks failed on the first pass's wordings.** Every one of 158 replies that should say "nothing found" does, by hand, but the check agreed on 143. The short acknowledgement check agreed on 46 of 53: it failed 20-word replies for having three sentences. Both had agreed with every label in the pilot | `2026-12-15_first_pass_two_checks.py`, `_hand.py` | The report showed losses of Qube's rules that weren't there. Both are fixed (154 of 158, and 51 of 53), and hold on the second seed's new replies: 116 of 118, and 37 of 38 | U7c |
| UV79 | **Qube's loop guard cuts ordinary numbered lists off at "4.".** It takes any four numbers in a row within the last 500 characters for a loop, whatever the items say. It is on in longer or riskier chats. 7 of 2,967 replies ended this way, all of them normal lists after earlier messages, two of them without a profile | `core/stream_repetition_guard.py:34` (the last test of the function); both seeds, a21 and b07 | Users get half a list. In the evaluation such replies still count. A fix is on its own branch, `fix/numbered-list-loop-guard` (PR #123, open): it cuts none of 507 recorded texts with such lists | outside this plan |
| UV80 | **Facts about the user turn up where they don't help.** On five questions that have nothing to do with them (a lighthouse lamp, magnets, a steam engine, a cancelled train, soap), replies mention the cat, the workshop or a trip. A rough count by keywords: 16 of 45 replies with a 500-character profile, 23 with 2,000 and 24 with 4,000. Qwen3.5-9B does it most (34 of 45), Mistral 7B least (6). Part of it is asked for: the long text says "I like examples from gardening, cycling and music" | the length runs; `2026-12-16_length_details.py` | Replies feel odd, and sometimes take a wish for a fact (a planned trip becomes today's train) | U8a: the wording says to use such facts only when they help with the question |
| UV81 | **With a word limit, Think spends its time counting words.** For "under 60", "never more than 80" and "under 70 words", Qwen3.5-9B numbers its draft word by word, several times over. The reasoning took 1,486, 2,048 and 2,039 tokens, against 1,410, 644 and 990 without a profile. One of the three reached Qube's limit of 2,048 tokens for reasoning and was cut off in the middle of a count. Qube then asked for the answer, and it kept to the word limit | U7c's Think sample, `a01`, `a03` and `a22`, one seed; `core/reasoning_channel.py:35` | Short answers take longer with Think, not shorter: 185 s on average for these three, against 133 s without a profile. Qube's limit works as intended, so there is nothing to fix | U5: help can say so |
| UV82 | **Qube's leftover hints cost adherence mainly on format.** With every soft hint kept, replies follow profiles about format 11.8 points less often than with the labels' hints (−21.3 to −2.4, 11 questions, by hand). On length there is no difference (0.0, −11.3 to +11.3, 9 questions). On follow-ups 3 questions can't tell. Qwen3.5-9B and gpt-oss-20b lose most, 9.4 points each | U7c's steps 4a and 4b; `step4/by_hand.txt` | A method has to be good at format first. That is where the detector is best: 57 of 58 right, and 57 of 78 found (UV59) | U8b |
| UV83 | **The block works much worse before a conversation than after it.** With earlier replies in another style, Gemma 4 E4B falls from 98% to 65%, Qwen3.5-9B from 95% to 50% and Phi-4 mini from 73% to 20%. They read the block in the system message. Mistral 7B reads it in the last user message and goes from 50% to 60%. On gpt-oss-20b the conversation was missing (UV77), and the same 10 questions reach 95%, so it isn't the questions. Each share is 20 or 44 replies, and only one model has the other layout. **U8a, run 1:** with its conversation (#122), gpt-oss-20b still follows the block in 19 of 20, so the loss isn't the same on every model | U7c's step 5; `step5/history_gap.txt` | A reminder after the conversation may do more than new wording. The reminder: undecided after one seed (U8a, run 1) | U8a, U18 |
| UV84 | **On a 2,048-token context, a long profile takes the whole conversation on turns with sources.** By `main`'s budget code, 256 tokens are left for it without a profile, 145 with 1,000 characters, and none with 2,000 or more. The figures are the budget's own estimates. *2026-12-19:* measured for U3b in UV94; UD57 decides what gives way. U3b built it (`b01b636`), with the skills reserve counted (UV96). | U7c's step 5; `step5/small_windows.txt` | The note alone doesn't help there: something has to give way, and the user should know what | U3b, U8c |
| UV85 | **Small models sometimes add marker lines of their own.** Mistral 7B puts a row of dashes before its answer in 13 of 112 replies without a profile and in 18 with one, but in 3 when every soft hint is dropped. It happens in 20% of replies with Qube's hint on section formatting (`nudge.format`), and in 5% without it. Phi-4 mini adds lines of `===`, as Qube's own frames have, in 4 and 6 of 112 | U7c's step 5; `step5/stray_lines.txt`, `mistral_dashes.txt` | Part of UV74. Users see these lines today. It isn't the profile's doing | None yet |
| UV86 | **Nothing measures whether the current message still wins over the profile.** §5.4 ranks it above the standing instructions, and the block's header says so. None of the 60 questions asks for something else than its profile does. **U8a, run 3:** measured with four new questions. The message wins in 32 of 40 replies with today's block, and more often with the block after the conversation | `tests/fixtures/instructions_eval/scenarios.json`; found while writing U8a's brief | A stronger wording, or a reminder next to the message, could break that order unseen | U8a |
| UV87 | **The app can drop the library search on a follow-up, or add a wrong subject to it.** *Search:* after "Do my garden notes say when to water?", the question "What do my garden notes say about the bed behind the shed?" counts as more of the same subject ("my garden notes say") and is answered without a search. *Subject:* "Please reply in English: …" after a German reply about zips is sent as "[Referring to Der Schieber] Please reply in English: …"; a leading "Please", "this one" and "this time" all set it off | Seen in the worker's own turns, with the router's answer and the search made up; `workers/llm_worker.py` (S28's rule, D65 and D66), `core/discourse_prompt_rewrite.py` | Not caused by profiles, and there without one. It can make a reply miss its sources or miss the message, which would look like a profile's fault in an evaluation | Outside this plan. The owner agreed on 2026-12-16 to look into it on a branch of its own after U8a. U8a's questions avoid it |
| UV88 | **Nothing stops a reply that repeats a whole paragraph.** One Phi-4 mini reply repeated a paragraph of about 380 characters 55 times, up to the limit of 4,096 tokens. Another repeated a block of lines 18 times. A third showed nothing new for most of 200 seconds. The loop guard compares only the last 600 to 750 characters, so it can't see repeats that long. 11 such replies in about 4,600, all from Phi-4 mini, which Qube runs in a general chat format because its own is refused ("contains <\|end\|>"). Run 3 has 2 without a profile and 2 with today's block | U8a's run 1 and U7c's runs; `core/stream_repetition_guard.py`, `core/conversation_health.py:139`; the same with the guard before #123 | A user waits minutes for nothing useful. Not caused by profiles: it happens without one too | Outside this plan. The owner agreed on 2026-12-16 to look into it on a branch of its own after U8a |
| UV89 | **A phrase quoted in the block comes back in the replies.** W2 quoted "Remember that", and 48% of its replies hold a line that starts with it, on four of five models often and on Qwen3.5-9B rarely | U8a's run 1; `u8a/leaks.py` | Don't quote the user's trigger words, or describe single rules, in the block. The leak check can't see it, so new wording needs a look at the replies | U8a, U8c |
| UV90 | **Two parts of the app read the question back from the finished prompt.** The model router (log entries only) and the reply-quality score (statistics per model) take the last user message for the question. With the block in front of it, "be brief" in a profile would count as a wish of the current message, and the score would drop. **Already so without a profile:** in `flatten_user` they take Qube's own rules for part of the question | Read in the code while making U8a's app change; `core/model_router.py`, `core/response_quality.py` | U8a makes them leave out everything up to the question when there is a block. Prompts in `flatten_user` without a profile are read as before, because U8a changes nothing without one | U8a |
| UV91 | **When the current message contradicts the profile, the profile often wins.** On eight such questions, 26 of 80 replies follow the profile instead: 7 of 40 on a first message, 19 of 40 after earlier replies. The block says "If the user's current message asks for something different, follow the message." Gemma 4 E4B, Qwen3.5-9B and Phi-4 mini follow the message in 12 or 13 of 16, gpt-oss-20b in 10, Mistral 7B in 6 **Run 9:** the block's new place adds to it. After earlier replies, four models follow the message in 21 of 32 replies with the block before the question, 29 with it in the system message and 30 without a profile (−25.0 points, −42.3 to −7.7). gpt-oss-20b loses most (7 to 2 of 8). Run 3's four similar questions showed a gain (+12.9 points), so it depends on the questions too. Likely cause: before the question, "the user's current message" also holds the profile | U8a's runs 8 and 9 | It breaks the order of §5.4, where the message is above the profile. The owner chose a new wording for the block in a user message (UD52). **Run 10:** the wording changes almost nothing (7 replies lost, 8 gained), so the place is the cause. Per model, the place gains gpt-oss-20b only 5 points on the profile and costs it 31 on the message; the other models gain 25 to 42 on the profile. The owner chose UD53: gpt-oss keeps the system message after earlier replies, and on the other models UV91 stays a known limit. *2026-12-20 (Phase 4's kick-off):* the owner accepts it for the release, with the ship bar's gap; help says so and gives the remedies (UD63, U5) | U8a; UD63 |
| UV92 | **An expand follow-up that started "brief" now also gets a higher generation risk.** "Structured" adds one point to the risk score in `core/generation_risk_profile.py`, so these turns go from "low" to "medium": besides the sampling of UQ24, the stream's guard against looping lists comes on (U8d). None of U8d's 32 replies after the fix was stopped by it |
| UV93 | **Since S66, the five garden-notes questions are file searches.** UV87 became S66 of the knowledge-retrieval plan (`docs/knowledge_retrieval_followups.md`, D155). Its wider file-search wording makes "What do my garden notes say about …?" an explicit file search, so a05, h01, h03, e01 and e02 are now marked `file_search` instead of `library`: the app searches them whatever the router says and adds the file-search rule with its prose sentence (UD26). The results above were measured before S66, on library turns, and stand as measured (V268 there) |
| UV94 | **On windows of 3,072 tokens and more, nothing has to give way to a profile; on 2,048, turns with sources don't fit from about 1,500 characters.** By the budget's own estimates (4 characters a token), the block costs 343 tokens for a body of 1,000 characters, 593 for 2,000 and 1,093 for 4,000 (frame and introduction included: 370 characters). From 3,072 tokens, every length up to 4,000 leaves history its floor and the answer its minimum. On 2,048: a plain turn keeps 768 tokens of history up to about 1,500 characters, 623 at 2,000 and 123 at 4,000; a turn with sources keeps 135 at 1,000, and from about 1,540 characters (a block of 478 tokens) even no history leaves the answer less than its 320-token minimum: 205 at 2,000, none at 4,000. *2026-12-19:* this left out the skills reserve the budget keeps on every turn (UV96); with it, on 2,048 a profile fits up to about 3,300 characters without sources and about 340 with them. U3b counts it, on the owner's decision (`b01b636`) | `../qube-scratch/instructions/phase3/u3b_budget.py`, `u3b_budget.txt`; `core/retrieval_budget.py` | Something has to give way only on 2,048-token windows with sources and a long profile; U3b decides what (UD57) | U3b |
| UV95 | **Deep research has one synthesis prompt, with Think and without, and the engine counts the whole prompt before it lets the model reason.** `synthesize_deep_research_findings` builds the messages once; Think only changes the call (`workers/deep_research_worker.py:190–223`). The engine leaves reasoning out when the prompt, the reasoning budget and the answer don't fit (`workers/native_llama_engine.py:2516–2545`), counting the formatted prompt | the code at `31eb72f` | U6 needs one change for both. A profile can tip a report near the limit into findings without reasoning, reported as now ("context") | U6 |
| UV96 | **The budget keeps 1,200 characters for skills on every turn, skills on or off, and UV94 left that out.** `_turn_budget_inputs` reads `total_prompt_char_budget` (default 1,200 characters, 300 tokens) whatever `enabled` says, and `_minimum_history_tokens` subtracts it. Skills are off by default; then only a forced skill (`scientific_research`, at most 450 characters, on scientific-evidence turns) or one the user picks adds text. With the reserve, on 2,048 tokens a profile fits up to about 3,300 characters on a plain turn and about 340 with sources (UV94: every length, and about 1,540); on 2,560 with sources, about 2,390; from 3,072, every length. gpt-oss-20b runs at 2,048 on the test machine (UV69) | `workers/llm_worker.py` (`_turn_budget_inputs`); `core/app_settings.py:668`; `../qube-scratch/instructions/u3b/fit_table.py`, `fit_table.txt` | The owner chose to count the reserve in U3b (2026-12-19): a picked or forced skill can't overflow the window. With skills off, every small-window turn gives 300 tokens of history to skills that never come, with or without a profile. Reserving only what can come would help every small-window user and bring the profile's limits back to UV94's; it changes budgets with no profile, so it is outside U3b. *Dated note (2026-12-20):* fixed in U3e on the owner's decision of 2026-12-19 (UD60). With no profile, the retrieval budget on 4,096 tokens grows from 5,772 to 6,972 characters, and history gets 300 more tokens on every window (`u3e/measure.txt`) | U3b; U3e (`fd4e868`) |
| UV97 | **routing_debug.log kept each turn's first write, made before the prompt and the reply.** `_persist_routing_debug_record` writes once per turn, and the first call came at the retrieval-outcome merge, before skills, the budget, the prompt and the reply. The later writes (skills, history degeneration, the end of the turn) were skipped. A probe on the bench: 4 calls, 1 line, without `skills`, `history_degeneration`, `model_router` or `chat_contract` | `workers/llm_worker.py` (the merges; `_persist_routing_debug_record`); `../qube-scratch/instructions/u3c/persist_probe.py`, `persist_probe.txt` | The log's lines lacked every field merged after retrieval, U3c's included, and so did `@diagnostics` when it read the log. The owner chose on 2026-12-19 to write the line at the end of the turn, in U3c. Since then each line carries the final record. With the developer flag `QUBE_ENGINE_INPUT_TRACE=1` that record holds `engine_input_trace`, the whole prompt; the owner chose to keep it out of the log file, compact and verbose, so it stays in the in-app record | U3c (`c34a2ec`) |
| UV98 | **The routing record's `history_window` is always empty.** The retrieval-outcome snapshot copies `history_window` before the budget fills it, so S17's trace, and the `instructions_chars` U3b put in it, never reach the record or routing_debug.log; the LLM debug log has them. The probe found `history_window: {}` in the log and in the buffer | `workers/llm_worker.py` (the retrieval-outcome snapshot; the history budget); `../qube-scratch/instructions/u3c/persist_probe.txt` | `@diagnostics` can't tell how much history a turn kept, or what the budget counted for the profile. The owner chose on 2026-12-19 to fix it later, on its own. *Dated note (2026-12-20, U3f's measurement):* S10's `retrieval_budget` is empty too, in the record, every log line and the copy saved with the reply. The snapshot has come before the budget since S10 (`c651eb2`), so neither trace ever reached a record; S17's test checks the snapshot builder alone (`u3f/probe/`). Fixed in U3f | U3f (`14b1bbc`) |
| UV99 | **`@diagnostics` misread `soft_hints_dropped` in U3c's manual turn.** Asked why a reply was short and used bullet points, Qwen3.5-9B said the dropped hints "were actively applied", and called it a FACT that the fallback route "executes user-defined instructions". The fields were right; the diagnostics system text says nothing about them | `core/turn_diagnostics_prompts.py`; `../qube-scratch/instructions/u3c/manual/report.json` | §5.9's example ("your instructions set the length, so Qube's brevity hint wasn't sent") depends on the model reading the names right. A line in that text would explain them, but it changes the `@diagnostics` prompt with no profile (U14's `chat/diagnostics` case), so it needs the owner's decision (UD6). *Dated note (2026-12-20, U3f's measurement):* U14's `chat/diagnostics` case doesn't render the real text (UV102), so the line would have passed it unseen. On Qwen3.5-9B, three runs each: today 0 of 3 read `soft_hints_dropped` right (2 wrong); with the measured line 3 of 3 (`u3f/uv99/labels.txt`). Fixed in U3f, the section sent only after a turn that involved a profile (UD62) | U3f (`14b1bbc`) |
| UV100 | **Deep research doesn't fit its sources to the window.** The synthesis sends 12,000 characters of sources (20,000 for thorough research) whatever the window, and nothing trims the prompt; llama-cpp refuses a prompt at or over the window (`llama_cpp/llama.py:1343`). With no profile, standard research fails below about 3,300 tokens by the estimate, about 2,800 on Qwen3.5-9B; thorough research already fails on 4,096 | `core/knowledge/deep_research_synthesis.py` (`build_numbered_retrieval_context`); `core/knowledge/deep_research_profiles.py`; `../qube-scratch/instructions/u6/room_table.txt` | Reports on small windows end "No findings: the model call failed". Found while measuring U6, from the code; not run on such a window | S68 of the knowledge-retrieval plan, any time; it doesn't block Phase 4 (the owner, 2026-12-19). *2026-12-21:* follow-up F2 (§6, "After Phase 4"); S68's measurement is next. *2026-12-21:* done as the knowledge-retrieval plan's S68 (its V277–V279, D159), code `0d31ea3` on `fix/deep-research-window-fit`: the sources are fitted to the window first, and the instructions go in only while it still holds them (UD57) |
| UV101 | **The 4-characters-a-token estimate is cautious on Qwen3.5-9B.** On U6's deep research prompt, Qwen's tokens hold 4.64 characters: the estimate counts 4,107 tokens where the model counts 3,529. On 4,096 tokens, UD59's check keeps profiles up to 685 characters, where the window holds 2,851 with 512 tokens of findings. The chat budget (U3b; UV94, UV96) counts the same way | `core/retrieval_budget.py` (`estimate_tokens`); `core/knowledge/deep_research_synthesis.py` (`instructions_fit_synthesis`); `../qube-scratch/instructions/u6/edges.txt`, `manual/` | Profiles near the edge are left out of small-window turns and jobs that could hold them; nothing overflows. The estimate is UV12's floor (3.98–5.32 characters a token), so it is safe for every tokenizer. Counting with the loaded model's tokenizer would be exact, for chat and deep research. *Dated note (2026-12-20, U3e's measurement):* "safe for every tokenizer" is wrong. UV12 measured English. U3b counts the block at 4 characters a token, and other scripts take more tokens than that: a made-up 4,000-character Greek profile is 4,070 tokens on Mistral 7B v0.3, where U3b counted 1,093. On 4,096 tokens U3b kept it, the prompt came to 4,375 tokens, and llama-cpp refused it ("Requested tokens (4375) exceed context window of 4096"); the reply was the empty-output notice (`u3e/overflow/`). Deep research's `estimate_tokens` was closer, but still 15% short on Mistral's Greek. Fixed in U3e (UD61): the model's tokenizer counts the block, else `estimate_tokens` | U3e (`fd4e868`) |
| UV102 | **U14 doesn't pin the text `@diagnostics` really sends.** The `chat/diagnostics` case passes a two-line stand-in hint (`_DIAGNOSTICS_HINT`, `tests/prompt_characterisation_cases.py:115`), not `_DIAGNOSTICS_SYSTEM_ADDENDUM` (`core/turn_diagnostics_prompts.py`), so a change to the real text, with or without a profile, passes U14 | `tests/prompt_characterisation_cases.py`; `core/turn_diagnostics_prompts.py` | UV99's row assumed U14 would show its line. The owner chose on 2026-12-20 to pin the real text in U3f | U3f (`14b1bbc`) |
| UV103 | **The help tooling doesn't run clean on `main`, and CI doesn't notice.** On a clean worktree of `e862e1e`, `scripts/generate_help_reference.py --check` finds three generated pages stale (`controls/general.md`, `controls/knowledge.md`, `reference/composer-tools.md`). `scripts/compose_help_corpus.py --check` stops at `source/faq/sticky-library-document-chat.md`, which #71 committed only as its composed page, and five composed pages differ from their sources. `validate_help_manifest.py` passes. This is V142 of the knowledge-retrieval plan: CI's "Validate help corpus" step runs in PowerShell, which reports only the step's last command | The three scripts on a detached worktree of `e862e1e`; both `--check` runs rewrite tracked files, so never run them in the shared clone | U4c regenerates the controls help, and U5 rebuilds the corpus: either would carry unrelated changes, or can't run. Users' help is stale today: the controls pages for General and Knowledge lack 7 labels between them | UD69: fixed before U4c, outside this plan. *2026-12-20:* fixed by S69 of the knowledge-retrieval plan (D157), PR #130 (`b3140c5`): both checks pass on `main` and write nothing, so they now run in the shared clone, and CI's help step fails at the first command that fails. Of the 7 labels, 5 were controls and 2 were download status texts cut mid-sentence, which the generator now skips |
| UV104 | **The stronger window note's draft doesn't say what the budget does.** By `main`'s budget code, with skills off and the block counted by `estimate_tokens`: on a 2,048-token window a turn with sources leaves the profile out from about 1,500 characters (about 2,000 by Qwen3.5-9B's count, which is 0.79 times the estimate for English). Below that it keeps it, and earlier messages get 135 tokens at 1,000 characters. A plain turn keeps a 4,000-character profile, with 123 tokens of earlier messages. The draft (UD54) says only that earlier messages lose room. On 3,072 and 4,096 tokens every profile is kept, and the room for sources falls by up to 74% and 63% (3,900 to 1,000 characters, 6,972 to 2,600), which the agreed small-window note says | `../qube-scratch/instructions/phase4/window_note_facts.txt` (no model, made-up text); U3e's measurement for Qwen's count | The note would tell users the wrong thing on the smallest windows | UD66, U4b |
| UV105 | **§5.11 blocks typing past the cap, but leaves pastes and stored long texts open.** A stored text can be over the cap: §5.2 keeps it on load, and `duplicate_profile` copies it as it is. `update_body` refuses any text over 4,000 characters, so an edit that shortens 4,500 characters to 4,200 can't be saved | `core/user_instructions/store.py:178`, `:191`; §5.2, §5.11 | Without a rule, the editor could lose an edit, or cut a paste unseen | UD68, U4a |
| UV106 | **Reading the loaded window from another thread can crash Qube.** `NativeLlamaEngine.loaded_n_ctx()` asks llama.cpp. While a model is freed, llama-cpp-python frees the context before the model, and the engine clears `_llama` only after both; a read in that time calls `llama_n_ctx(NULL)`. Every model switch and every change of the context setting starts with an unload. The Settings page's note would read it there (A15). The worker's budget reads it at the start of a turn too, so a model switch right after sending can hit it | `../qube-scratch/instructions/u4b/a15_check.py`: the stub bench, and the engine's real unload with llama-cpp-python's order and the model's free as a 200 ms sleep (the process dies; the same unload without reads finishes) | A crash | UD73 for the Settings page (U4b); the worker's own read in a stage of its own after U4b. *2026-12-20:* fixed in U4f (UD77), with the token counts (UV108); reproduced on Qwen3.5-9B on the GPU first |
| UV107 | **The web and files notes say "Type @internet" and "type @library", which route only when picked from the @ list.** Typing `@internet` opens the list filtered to Internet, and Enter inserts the tool. Typed on and sent as text, it routes nothing unless Settings → General → Composer → "Treat typed @tool shorthands as routing" is on, and it is off by default | `core/user_instructions/lint.py` (`_MESSAGES`); `core/composer_skills.py` (`parse_composer_input`); `core/app_settings.py` (`get_composer_bare_mention_routing_enabled`); `ui/views/conversations_view.py` (the mention list) | A user who types the note's words may get no search. The help says "pick Internet from the list"; the notes keep their text for now, and saying "type @ and pick Internet" in them is a small code stage of its own (UD76) | UD76, U5; a later stage. *2026-12-20:* the notes and the help name the @ list's path, Tools then the tool (U4e, UD78) |
| UV108 | **The worker's token counts read the loaded model from its own thread too, with the same exposure as its window read (UV106).** Each turn counts the history, the question, the profile and the sources block with the loaded model's tokenizer (`_turn_token_counter` → `NativeLlamaEngine.count_tokens` → `Llama.tokenize`; S17, #76; U3e): tens of calls a turn. Deep research counts the same way. While the engine frees a model, llama-cpp-python frees the context, then the model, and never clears the vocabulary's pointer, so a count in that time reads a model being freed | `../qube-scratch/instructions/u4f/`: `repro.py` (no model: 75,448 of 78,709 counts landed during the free); `real_check.py` on Qwen3.5-9B on the GPU (killed by SIGSEGV with counts only) | A crash when the model is switched right after sending, as UV106. Reading `loaded_window()` for the window, the likely fix §12.13 named, would have left it | UD77, U4f |
| UV109 | **In the @ list, Enter goes somewhere else for some ways in.** The list selects its first row first. After `@`, `@library` or `@lib` that is the Files category: Enter opens Files, and a second Enter the file picker. After `@int`, Enter opens Tools and a second Enter inserts Scientific literature, not Internet. After `@internet`, Enter twice inserts Internet, and after `@web` once. Choosing Tools, then the tool, works by mouse and by keyboard | `../qube-scratch/instructions/u4e/at_list_check.py`, the real composer offscreen (`2026-12-20_at_list_check.json`) | A user who follows "type @library" by keyboard gets the file picker, so the notes and the help must name a path that works | UD78, U4e: the notes and the help name Tools, then the tool. The list's own behaviour belongs to the composer, outside this plan, for the owner to decide. *2026-12-21:* follow-up F1 (§6, "After Phase 4"), proposed as U4h. *2026-12-21 (U4h):* measured on 73 ways in (§6, U4h): 9 of 69 targets missed. Besides the rows above, `@libr` gave the file picker, `@he` a chat whose title has "he", `@fe` nothing and `@wiki` Trusted, and the two old names for Under the hood found nothing (UV111). The cause: Categories came first whatever matched, a category matched on its subtitle ("Reference a library document"), and a description matched like a name. Fixed in U4h (UD80) |
| UV110 | **Enter in a dialog that asks for a name cancels it.** `PrestigeDialog` set no default button, so when a dialog showed, Qt made the first one, Cancel, the default; Enter in the text field clicked it. The dialog closed and dropped what was typed, without a word. All 8 such dialogs did this: custom instructions New, Rename and Duplicate, Save custom theme, Edit Memory, Rename Document, New Folder, Rename Folder and Rename Conversation. U4d's tests and its scripted check answered the dialog with a stand-in, so nothing pressed Enter in the real one | The owner's on-screen pass (2026-12-20); `../qube-scratch/instructions/new-profile-bug/repro.py` and `enter_check.py` | A user who names a profile and presses Enter gets no profile and no message | UD79, U4g: a dialog with a text field makes its confirm button the default |
| UV111 | **The help named `@underhood` for Under the hood, and the @ list never found it.** The FAQ called `underhood` and `underthehood` palette aliases, and the tool's tooltip gave `@[tool:underhood]` as its shorthand; typed after `@`, either showed "No matching results", because `composer_tools_for_palette` filters on the label, description and id before the search's alias boost applies. `@diagnostics` and `@under` found it. Typed tokens (`@[tool:underhood]`) and the typed-shorthand setting read both names | U4h's measurement (`../qube-scratch/instructions/u4h/at_list_check.py`); `core/composer_attachments.py` (`COMPOSER_TOOL_ID_ALIASES`, `_tool_matches_palette_filter`); `core/composer_mention_search.py` (`_TOOL_ALIASES`) | The help sent users to a name that didn't work | U4h: the owner chose `@diagnostics` as the one name offered; typed tokens keep reading the old names (UD80) |
| UV112 | **A requested skill is also left out, silently, when the turn skips skills.** "Remember this", web or library search blocked, and a web search with no results skip every skill, asked for or not. The result keeps the skip reason and the requested ids, and the user isn't told | `core/skills/activation.py:25–34`, `:169–178` | UD27 named the three-skill limit and the exclusion; this is a fourth way, at default settings. Found at Phase 5's kick-off review (2026-12-21) | U16 |
| UV113 | **A settings smoke test crashes Python itself, often.** `tests/test_system_settings_ui_smoke.py` builds the whole main window and selects each System section; Qt's event loop crashes with a segmentation fault in `qtbot.wait` (line 86). The first full run for U19 stopped there, at 63%, with no report | Run alone on 2026-12-21: 9 of 13 runs crashed, a clean checkout of `89c082e` among them; the home folder's contents make no difference. It passed in U16's full run that morning. `../qube-scratch/instructions/u19/2026-12-21_u19_suite_crashed.log` | Full runs can stop with no report; whether Qube itself can crash when Settings → System opens is unknown | Its own item, on the owner's go (not Phase 5) |
| UV114 | **Today's wrapper rarely gives a skill's structure.** Asked for with @, a skill's structure shows in 22% of replies (15–30), against 5% without it (2–10): +16.7 points (+8.3 to +25.1; 120 pairs: 24 questions on 5 models, seed 1); +12.5 to +20.8 per model. Interview preparation (47%), productivity planning (40%) and task decomposition (53%, but 40% without) take hold most; decision analysis, research synthesis and scientific research never did (0 of 15 each), problem solving twice in 15 | U18a's baseline, `../qube-scratch/instructions/u18a/report_baseline.md` and the five run files. The checks agreed with hand labels on 49 of 49 (Qwen3.5-9B) and 50 of 50 (Gemma 4 E4B, a fresh sample) | A9's starting point: under the non-authoritative wrapper, in today's place, most skills aren't followed; U18b has room to gain | U18b |
| UV115 | **With a skill, a contradicting profile wins a little more often.** On UV91's eight questions, with task_decomposition asked for, the message wins over the profile in 65% of replies (50–78), against 78% without the skill (62–88): −12.5 points (−29.0 to +4.0; 40 pairs). Lower on 4 of 5 models; Qwen3.5-9B is the exception (+25). Not conclusive | Same report, "The message against the profile, with a skill" | U18b's UV91 guard (UD82) compares with this with-skill baseline, 65%: the block must not lower it, and may raise it if UD14's order holds | U18b |
| UV116 | **Just before the question, the requested approach block gives a skill's structure three times as often.** At B, a skill's structure shows in 67% of replies, against 22% with today's wrapper: +45.0 points (+32.9 to +57.1; 120 pairs: 24 questions on 5 models, seed 1). At the end of the system message (A), 62% (+40.8). B against A: +4.2 (−5.3 to +13.6). Every skill gains at B, from +13.3 (interview preparation) to +80.0 (problem solving); decision analysis, research synthesis and scientific research, never followed under the wrapper, reach 73%, 53% and 33%. Per model at B: gpt-oss-20b 92%, Gemma 4 E4B 79% (92% at A), Mistral 7B 71%, Qwen3.5-9B 50%, Phi-4-mini 42%. Qube's rules: 90% at A and at B, against 86% (+4.0; 50 pairs). UV91's eight: 62% at B, against 65% (−2.5, one reply; 40 pairs) and 60% at A; the replies that change follow the skill's steps over the message's "no bullet points" | U18b's round 1, `../qube-scratch/instructions/u18b/report_candidates.md`, `analyse.txt` and the five run files (720 replies). No reply was cut off, looping or empty; no skill was left out | A9 holds at B (UD93); the UV91 guard misses by one reply (UD94) | U18b |
| UV117 | **A firmer wording costs Qube's rules.** The second wording ("Shape your reply by it, with its parts in its order. It takes precedence over Qube's default tone, length and formatting hints") gains little structure and loses rules: at A, rules −8.0 points against §5.14's wording (−14.4 to −1.6; 50 pairs), structure +1.7; at B, rules −4.0 (−13.8 to +5.8), structure +4.2 (−3.3 to +11.6) | Same runs | §5.14's wording stays (UD93) | U18b |
| UV118 | **Telling the model to follow a contradicting message backfires.** The third wording adds "without mentioning it. If the message itself asks for a different form, follow the message." to §5.14's. At B, the message wins in 50% of UV91's eight, against 62% with §5.14's wording (−12.5, −25.2 to +0.2) and 65% with today's wrapper (−15.0, −29.3 to −0.7; 40 pairs); structure unchanged (0.0), rules −2.0; Mistral 7B still names the block in 4 of 36 replies | U18b's round 2, `../qube-scratch/instructions/u18b/analyse2.txt` and the five run files (180 replies) | Rejected; §5.14's wording stays (UD93) | U18b |
| UV119 | **Mistral 7B names the block in some replies.** In 4 or 5 of its 36 replies with a skill, at either place and in each wording, Mistral 7B opens with a phrase about the approach it was asked to apply; none with today's wrapper. The other four models don't | U18b's rounds 1 and 2 | Accepted and recorded (UD95); a candidate for U21's blinded reading | U18b, U21 |
| UV120 | **With auto-detection off, a skill asked for with @ still brings auto-detected ones.** `activate_skills` stops early only when auto-detection is off and no skill is forced; with a forced skill it scores every other skill as auto-detection would (`core/skills/activation.py:185–193`), since skills were added (`7c1df1d`, 2026-06-13). In U18a's and U18b's runs, k10 (meeting notes that say "by Friday" and "book the venue") brought calendar_tasks along with meeting_processor | `skills_active` in U18b's run files: 1 of 36 questions with a skill. Triggers match plain substrings (UV6), so real turns may see more | Against UD15. U18b's reserve, sized from the skills asked for when auto-detection is off, doesn't count them: up to about 620 characters (about 150 tokens) under the 1,200-character skills budget. Round 1's B also put k10's calendar_tasks in the block, so 1 question of 24 differs from the app's prompt at B. *2026-12-22:* fixed in U18d (`635f55b`) | U18d (UD96) |
| UV121 | **The longer the skill, the less often its structure shows.** With the skill's text in the middle of lines that only state facts, structure shows in 51% of replies at 1,000 characters (−10.4 points, −21.8 to +1.0) and 44% at 4,000 (−17.7, −30.7 to −4.7), against 61% with the app's prompt (96 pairs: 24 questions on 4 models, seed 1). At 4,000 it is lower on all four: Qwen3.5-9B −8.3, Gemma 4 E4B −12.5, Mistral 7B −20.8, Phi-4-mini −29.2. Qube's rules: 92% and 95%, against 95% (−2.5 and 0.0; 40 pairs). UV91's eight: 59% and 72%, against 59% (32 pairs). A long skill still beats none: without a skill, structure shows in 5% (U18a's twins on the same models) | U18c's runs, `../qube-scratch/instructions/u18c/report.md`, `analyse_all.txt`, `analyse_cap.txt` and the four run files. No reply was cut off, looping or empty; no skill was left out. The facts are off the questions' subjects, and 21 and 22 of the 96 replies mention them; without those the loss is −9.3 and −21.6, so they don't explain it | By UD20's rule no length strictly passes. 1,000 misses by one reply on structure (10 points allowed) and one on Qube's rules (2 allowed); 4,000 clearly fails on structure | U18c, U10a (UD99) |
| UV122 | **Other instructions in a skill cost more than its length.** With guidance on tone around the skill's text in place of facts, structure at 4,000 characters shows in 23% (−38.5 points, −51.4 to −25.7; 96 pairs), 20.8 points below the facts (+6.8 to +34.9). Phi-4-mini is the exception (guidance 29%, facts 17%). On Qwen3.5-9B alone (24 pairs): 33% at 1,000, 12% at 2,000, and 21%, 8% and 12% at 4,000 with the text at the start, in the middle and at the end, against 50%; no clear effect of the place. Qube's rules hold (98% against 95%) | Same runs. The replies follow the tone lines: meeting notes come back as a chatty paragraph, without the skill's sections | A user's skill with many small rules is followed less closely than one with a single approach | U11 (UD100) |
| UV123 | **Today's skills budget holds one full user skill, and nothing beside it.** With the budget at 1,200 characters, a skill of 1,000 goes in; a second one, or a built-in skill asked for with it, is left out. So is `scientific_research`, which Qube forces on turns with scientific sources, and the user isn't told, since the notice covers only their own `@` skills | A probe on `15b55c7` with stand-in skills, no model (`../qube-scratch/instructions/u10a/probe.py`, `probe.txt`, part 1) | User skills need room of their own, as UD13c says | U10c |
| UV124 | **The room kept for skills undercounts other scripts, and nothing leaves a skill out for the window.** The reserve counts 4 characters a token: 293 tokens for a Japanese skill of 1,000 characters, which is about 1,045 by `estimate_tokens` (UV101's problem, for skills). At 2,048 tokens with sources, 478 tokens are left after the minimums: an English skill of 1,000 leaves 184 for the question, two leave none, and the Japanese one is 567 over. From 3,072 tokens, three English ones fit | Same probe, part 5; `core/retrieval_budget.py:216`; `workers/llm_worker.py:406–420` | Harmless for the built-in skills (English, 259 characters at most). A user's skill can make a prompt the engine refuses | U10c |
| UV125 | **A slug made from a skill's name puts the user's words in the logs, and some names give none.** Skill ids are written to the app log (`core/skills/activation.py:240–246`), the routing-debug record and `skills_debug.log` (`SkillActivationResult.telemetry_dict`); UD9 keeps names out of telemetry. A name in Japanese or Greek has no character a slug allows. The token itself is never shown: chips, chat bubbles and the prompt history use the name or strip it (`core/composer_skills.py:86`) | Code read at `15b55c7`; probe, part 4 | §5.14's token `@[skill:u.<slug>]` needs another id | U10a |
| UV126 | **Four places treat every registered skill as a built-in one.** (1) With auto-detection on and `qube.skills.min_activation_score` at 0, which the setting allows, a skill whose score is 0 comes along unasked. (2) The help generator writes it into the public help (UV23), from the home folder of whoever runs it. (3) Chat-template markers in a skill reach the prompt as they are: a skill named "INST" gives the line `[INST] …`, which Mistral reads as its own marker. (4) A deleted skill whose chip is still in the message box (U19) is ignored without a word | `../qube-scratch/instructions/u10a/probe2.py`, `probe2.txt`; probe, parts 2 and 3 | Each needs a guard before user skills join the registry | U10a |
| UV127 | **With three skills asked for, the limit silently drops `scientific_research`.** Qube forces it on turns with scientific sources, and it comes after the user's in the list of at most three. Its text also asks for citations after each claim, for telling correlation from causation, and for care with preprints. The notice covers only the user's own `@` skills | Code read at `e800c17`: `workers/llm_worker.py` (`_turn_forced_skill_ids`), `core/skills/activation.py:207–211` | True today with three built-in skills; UD103's three user skills make it likelier | U10c |
| UV128 | **The @ search ranks the user's skills by an id nobody sees, and cuts the list before it ranks.** It takes the first 16 matching skills by priority, then scores them (`core/composer_mention_search.py`, `skill_limit * 2`), and the user's come first. With 10 of the user's skills that mention "research" in their descriptions, `@research` finds neither of Qube's two research skills (`../qube-scratch/instructions/u10b/probe.txt`). `_score_skill` also reads the id, `u.` and 8 hex digits, so `@u` ranks each of the user's matching skills as if its name began with it. With no user skill, the cut already hides better matches on 19 of 279 test queries, all but one a single letter. | U10b |
| UV129 | **Two texts in Settings will be wrong once users have skills.** The AI & Models reset dialog says "Your custom instructions are kept." (`section_reset_message`, `ui/views/settings/handlers/persistence.py`); the user's skills are kept too, in the same file. The tooltip on **Enable compositional reasoning skills** tells people to type `@[skill:skill_id]`, which nobody can for their own (UD101). | U11a |
| UV130 | **A pasted text could count as "remember this".** `detect_explicit_remember` (`core/memory_filters.py`, since April) looked for "note that", "remember that" and the like after any space in the message. One in a pasted text made the turn a request to remember: no skills, no retrieval, and one sentence of acknowledgement. It fired on 9 of 10 invented messages that ask for no such thing. Found by the owner with a skill and a pasted text. | U23 (done) |
| UV131 | **Every typed message reaches the model as one line.** `parse_composer_input` collapses all whitespace (`strip_skill_tokens` and `parse_attachments`), with or without an @ item, so pasted paragraphs, lists, tables and code lose their line breaks. The chat saves them, but shows the message on one line too (UV150; corrected 2026-12-24: this row said that it shows them). *Measured 2026-12-24:* with the breaks, 115 of 186 replies were right, against 69 | U24 |
| UV132 | **A skill and an attached document don't find each other.** With a summary skill, a Library document and "Summarize using the skill provided", Gemma 4 E4B answered "Please provide the text you would like me to summarize." The skill and the passages were both in the prompt. The passages stand under "SYSTEM RETRIEVED CONTEXT" as numbered sources, the skill says to ask when the user gave no text, and nothing says the user attached the document; that this is why is a reading of one reply, not a measurement. Without a message, sending is blocked (`ComposerDraft.routing_requires_body`), also with a skill. Found by the owner. | U25 |
| UV133 | **A task on a whole document gets a few passages of it.** The file-scoped search picks passages by their match with the message, and "summarize this" matches nothing in particular. In UV132's turn the model got 5 of 35 passages, about 4,600 of 36,600 characters, and nothing told the user. The whole text is used only when the search finds nothing (`mcp/rag_tool.py`, the scoped fallback), cut to `MAX_CONTEXT_CHARS`. | U25 |
| UV134 | **"I've made a note" when nothing is saved.** With **Enable Memory Enrichment & Reflection** off, which is the default, `main.py` (`_on_llm_response_finished`'s gate on `get_enable_memory_enrichment`) never gives a "remember that …" turn to the memory worker. The prompt for such a turn says that facts "are persisted automatically" (`core/prompt_blocks.py`), so the reply confirms a save that didn't happen. The help tells people to say "remember that…" without naming the setting. Older than Phase 5. Found by the owner. | U26 |
| UV135 | **A saved fact is often not looked for, and the model may invent one.** A fact from "remember that …" is saved as knowledge, which a plain chat turn doesn't search. Two of the owner's questions about such facts ran as plain chat turns; with memory empty, one reply made up an answer. In a separate store with the real embedder and no chat model (`../qube-scratch/instructions/remember/memory_path.py`), both facts were saved and a full memory search found them for 6 of 6 questions, but the router sent only 2 of the 6 there ("Do you remember my …?", "What did I ask you to remember?"). The script calls the router alone, without the chat worker's later overrides. | U26 |
| UV136 | **A pasted text could count as a request to search.** The library checks look for words such as "according to", "document", "pdf" or "citation" anywhere in a message, and the web checks for "on the internet" or "find … online" (`core/memory_filters.py`). With that search off, the prompt says to tell the user so, and every skill asked for is left out. Library search is off by default. 10 of 18 harmless invented texts set one off. Found by the owner with a skill and a pasted text. | U23b (done) |
| UV137 | **So can a short message.** "Write a one-page document about bees.", "How do I make a PDF smaller?" and "Explain what a citation is." each count as a request to search the library. With library search off, a turn without a search route is then told to say that it can't search the user's documents. How often that spoils a reply isn't measured. | U27 |
| UV138 | **`apply_mmr` can use another passage's relevance score.** After the first pick it looks up scores by the place in the shortened list (`_norm_rel(idx)`, `core/memory_retrieval_policy.py`), so a passage can get the score of one before it. Putting it right changes which passages are picked, so it needs a measurement. | Not planned yet |
| UV139 | **More requests to remember were lost in silence** than UV134 says, with the setting on too: while the library is reprocessed, with no search model loaded, when the store write fails, for a fact like one the user deleted, and for one over 300 characters. The reply confirmed each. Fixed by U26a. *Measured 2026-12-23; the last from the code* |
| UV140 | **The daily clean-up can delete a fact the user asked for.** `EnrichmentWorker._maybe_run_decay_sweep` lowers each memory's score and deletes it below 0.15, also with the setting off. Simulated with one sweep a day: a fact never looked up goes on day 19, and one found five times but never cited on day 4. A sweep needs Qube to run for 24 hours without a restart, so many users never get one. U26b makes it worse: a fact found more often without being cited goes sooner. Older than U26. Fixed on the owner's decision (UD117, `20e4ea8`). `../qube-scratch/instructions/u26/removal.py` |
| UV141 | **Mistral 7B often starts a reply with stray text** such as "No meta commentary or preamble:", then answers. In U26c's runs, 10 of 70 and 19 of 44 replies with the prompt as it was (the second count used a wider list of openings). It echoes the instructions, which this layout puts in the user's message. Phi-4 mini did so once in 114 replies; Gemma 4 E4B and Qwen3.5-9B, with 44 each, never | Not planned |
| UV142 | **On a recall turn, a near miss is given as the answer.** With only the dentist saved, "Who is my doctor?" got the dentist from all four models, 8 of 8, without saying that no doctor is saved. U26c's line isn't used on recall turns | Not planned |
| UV143 | **With library search on, most clear requests for a document aren't searched.** "What does the onboarding pdf say about holidays?" stays in plain chat: the router needs two of its words, or a score well above chat's. On U27's messages, 49 of 84 requests. Asked with library search off, the same message is told that it is off | U27b |
| UV144 | **The older file-search patterns take some harmless messages for a search,** also with library search off: "How do I open the document in Word?", "Show me the file formats Word can open.", "Does it say anything about me that I like rain?". U27a tightened two of them | Not planned |
| UV145 | **The router can search the library for a text that is in the chat.** After pasting a contract, "What does the contract say about notice?" gets passages from a saved lease with the Fast or Power search model. In U27b's chat scenarios, 3 of 22 such questions; it was so before | Not planned |
| UV146 | **"Translate that into Spanish" after a summary can translate the document.** With a document attached, Phi and Mistral went on past the summary into the document, before U25 and with it; Mistral's reply is longer now (180 seconds, before 62). Gemma translated the summary only. "Make that shorter" worked on all four models | U25b: fixed for English requests |
| UV147 | **After a skill, "Make this shorter" didn't work on the reply** (U25.7, the owner's on-screen check). Two causes. The request the composer writes, "Apply the skill to the attached document.", was taken for the chat's subject, so the model was told that "this" meant "Apply the skill". And with the document in the prompt, the models summarised it again | U25b |
| UV148 | **A skill that stays on can ask for a text again.** The composer keeps skill chips (U19). With its skill still on and no document in the prompt, Gemma answered "Make this shorter" with "Please provide the text you would like me to summarize", 3 of 3. U25b solves it for chats with an attached document. In a chat without one it is likely, and not measured | U25b, in part; the rest not planned |
| UV149 | **A chat attached with @ reaches the model without its line breaks**, the replies in it included (`build_referenced_conversation_context`, `core/composer_attachments.py`). The user's own message on such a turn also goes in as one line. Found in U24's brief; the effect isn't measured | Not planned |
| UV150 | **The chat showed a sent message on one line.** `draft_from_text` takes the bubble's text from `parse_composer_input`. The message is saved with its breaks, so older messages show them too. *Still open:* the message box loses them when a text with an @ token is typed or pasted into it. Found while building U24 | U24; the message box not planned |

---

## 4. Decisions

### 4.1 Agreed by the owner

| ID | Date | Decision |
|---|---|---|
| UD1 | 2026-12-14 | **Scope.** One global set of instructions at first: the active profile applies everywhere. Per-folder and per-chat instructions come later as Pro features (Phase 6). |
| UD2 | 2026-12-14 | **Named profiles are on the free tier.** |
| UD3 | 2026-12-14 | **Precedence**, highest first: (1) Qube's hard rules; (2) a skill the user forced with `@` for this message; (3) the user's standing instructions; (4) auto-detected skills; (5) Qube's style defaults. UD11 says how the prompt carries it, and UD14 extends it for Phase 6. |
| UD4 | 2026-12-14 | **One shared store from the start** (the owner left this to the agent's recommendation). Profiles ship first. User-written skills follow later on the same store and module. The schema covers both kinds from version 1, so Phase 5 needs no migration. |
| UD11 | 2026-12-14, delegated | **Structural precedence.** See below. |
| UD12 | 2026-12-14, delegated | **Measure before the UI, with a tool in the repo.** See below. |
| UD13 | 2026-12-14, delegated | **Skills the user asks for, redesigned (Phase 5).** See below. |
| UD14 | 2026-12-14, delegated | **Layers stack.** See below. |
| UD15 | 2026-12-14, delegated | **Auto-detection of skills stays as it is, off by default.** See below. |
| UD22 | 2026-12-14 | **Tier tags are parts of a suffix, not separate suffixes.** A suffix becomes an ordered tuple of tagged parts, whose joined text is today's suffix. `system_suffixes` stays as it is, so the renderers, and the tests that read it, are unchanged. Suppression rebuilds a suffix from its remaining parts, and drops it when none remain. *Why:* splitting into separate suffixes changes `flatten_user` (UV39); parts keep every layout byte-identical by construction. |
| UD23 | 2026-12-14 | **The evaluation's variants live in the tool.** Production code gets no switch for a placement, wording or Harmony developer message that it doesn't use. The tool builds each variant from `PromptBlocks`, `governed_dimensions` and the renderers; U8 then applies the winners as ordinary code. *Why:* production code stays simple, and nothing unused ships. |
| UD24 | 2026-12-14 | **Branches and PRs** (settles UQ21). One branch per phase from `main`, named `feat/user-instructions-phase<N>`, with stages as commits. One PR per phase, opened only when the owner asks. This plan document goes to `main` with Phase 0's PR. |
| UD25 | 2026-12-14 | **Explicit requests for structure versus topic words** (settles UQ22; UV40). Request tier: "list", "compare", "comparison", "difference between", "pros and cons", "steps to", "walk me through", "instructions for", and compare or expand follow-ups. Soft tier, format: "explain", "describe", "summarize", "summary of", "why is", "how to", "how do I", "troubleshoot", "write a" and "tell me a story/joke". U15b only tags them, so U14 is unchanged; U7 measures the alternative of counting every pattern as a request. |
| UD6 | 2026-12-15 | **No active profile means byte-identical prompts.** With no profile active, every rendered message equals today's, skills wrapper included. U14's characterisation tests pin this, including the gpt-oss merge. *Why:* users who don't use the feature see no change, and regressions are easy to rule out. The planned exceptions are U18, and the UV45 and UV51 fixes in U8 (UQ23, UQ24); each still needs the owner's approval. |
| UD26 | 2026-12-15 | **"Always answer with natural prose." is a soft format hint.** The sentence closes the file-search and strict-isolation rules (UV46). U15a tags it as a part of its own, soft, format; the rest of both rules stays hard. U7 gains a file-search turn with a format profile. *Why:* it is about style, and it would contradict a format profile from after the block. What it might protect is already in the citation rule sent with it. Nothing changes before U2b, and U7 measures it before release. Keeping it hard was the alternative; format profiles would then lose on file searches. |
| UD27 | 2026-12-15 | **The "left out" notice covers every limit, not only the budget.** When a skill the user asked for is left out because of the three-skill limit or because it excludes another skill, the turn records why and the user is told, as for the budget (UD13b). The limits and which skill wins stay as they are. *Why:* at default settings these two limits are the only way a built-in skill goes missing (UV50). Auto-detected skills get no notice. |
| UD5 | 2026-12-15 | **Instructions are prompt-only.** They never change routing, tools, retrieval or gates. A profile saying "always search the web" doesn't force a search; help says so, and so does the lint (UD16). The router never reads them. *Why:* the reason is the same as ADR 001's for skills. Routing has hardened rules, vetoes and evals that free text would bypass. To choose a tool, the user attaches it with `@` |
| UD7 | 2026-12-15 | **A store of its own.** `instruction_profiles.json` at `user_data_root()`, with the active profile's id in the same file. It goes into backups; a Settings section reset leaves it alone. A damaged, unreadable or newer file is never overwritten (§5.2). *Why:* it is user content, not a tuning knob (UV18). One file keeps the active choice and the profiles consistent |
| UD16 | 2026-12-15 | **A lint when a profile is saved**, deterministic and shown as notices that never block saving. It flags: requests for capabilities ("search the web", "read my files"), pointing to `@internet` or `@library`; and conflicts with hard rules ("never cite sources", "never say you don't know"). Since 2026-12-15 it also flags "don't add disclaimers" (the owner's decision), and it has a module of its own (UD31). It was also to compare the units setting (UV56). That check was dropped the same day, after failing twice on new texts (UV60, UV61). *Why:* stops the commonest failures before they reach the model, at no run-time cost |
| UD28 | 2026-12-15 | **The text is cleaned when it is rendered, not when it is saved.** The renderer puts a space after the first bracket of chat-template markers (UV52), and removes the `===` signs from a line that equals one of the block's own markers. Saving only unifies line ends, trims trailing whitespace, and removes control characters. *Why:* cleaning on save misses a file edited by hand or restored from a backup, and the later layers, which don't come from this store (UD14). It would also change the user's text under their cursor |
| UD29 | 2026-12-15 | **`PromptBlocks.user_instructions` holds the text without its frame:** the introduction and the body. Each layout adds its own frame: `=== USER INSTRUCTIONS ===` lines in the system message, `[USER INSTRUCTIONS]` in `flatten_user`. *Why:* `flatten_user` keeps the precedence sentence (UV53), and no layout has to take a rendered block apart |
| UD30 | 2026-12-15 | **The detector reads sentence by sentence, and is judged on texts it wasn't tuned on.** The fixture has at least 160 made-up profiles, labelled before any pattern is written. Half are held out. The 95% gate applies to the held-out half, with at least 40 detections per dimension across the fixture. *Label rule:* a dimension is governed when the text says how long replies should be, how to format them, or whether to offer follow-ups, even for some messages only. Words about the user, a topic or a document don't count. *Why:* UV54: the word lists fail, and about 60 profiles can't show 95%. *Outcome:* the detector failed the gate twice (UV58, UV59). UD31 replaces it, except the label rule |
| UD31 | 2026-12-15 | **The pattern-based detector is set aside, and Phase 2 picks how Qube finds the governed dimensions.** U7 compares, on real replies: dropping every soft hint while a profile is active, the detector, a small local model that reads the profile when it is saved, and the fixture's own labels as the best possible case. If dropping every hint does about as well as the labels, that wins, and no detector is needed. Letting the user tick what a profile covers stays the fallback. Until then the prompt code only receives the set, and doesn't care where it comes from. The detector isn't in the repo. UD30's label rule stays, and so do the labelled texts. *Why:* UV59: patterns miss too many ways of asking, and nobody has measured yet how much a leftover or a missing hint changes a reply |
| UD20 | 2026-12-15 | **The body cap is set from U7's length runs** (500, 2,000 and 4,000 characters), not from the budget. *Why:* Adherence, not budget, limits length (UV34) |
| UD21 | 2026-12-15 | **gpt-oss: sending Qube's instructions as a Harmony developer message** is a measured variant only. It is adopted only on a measured gain without hard-rule regressions. *Why:* The Harmony format puts instructions in the developer message; Qube sends them as system. A hypothesis |
| UD32 | 2026-12-15 | **The evaluation uses matched pairs and distinct questions instead of three runs of everything.** 60 scenarios (36 on adherence, 24 on hard rules), each with its own question, and two seeds. Each variant answers the same scenarios with the same seeds, and is compared pair by pair. A prompt that a variant doesn't change isn't run again. The second seed runs after the first pass; a variant that is clearly worse by then is dropped, and none is adopted on the first pass alone. *Why:* UV64, UV67. About 20 hours of machine time for five models, instead of about 72 |
| UD33 | 2026-12-15 | **New decision rules** (§7.3). A variant is adopted on its result over all models together, not on three separate tests of 10 points. Hard rules are judged the same way, with a limit per model that chance rarely reaches, and every new failure is read. *Why:* UV65, UV68. Simulated with 72 pairs on each of four model families: a real gain of 10 points is adopted 97% of the time, and no gain almost never. With 48 turns on each of five models, the hard-rule limits give a false alarm in 7% of runs, and notice a real drop of 5 points in 95%. If dropping every hint is truly as good as the labels, one run shows it only 78% of the time; otherwise those two variants need more seeds |
| UD34 | 2026-12-15 | **UD31's candidates are scored outside the repo.** The detector and the small model's reading are run on the labelled texts in scratch, and their sets are looked up among the replies. Only the winner's code enters the repo, in U8. *Why:* UV67; nothing unused ships (UD23). It replaces "copied into the tool" in U7a |
| UD35 | 2026-12-15 | **The checks are tested on real replies before they count.** In a pilot, 120 real replies are labelled by hand first, and then each check is run once. A check that agrees on less than 95% is fixed and tested on new replies, or is only reported. *Why:* The checks are patterns, like the detector that passed on our own texts and failed on others' (UV59) |
| UD36 | 2026-12-15 | **Intervals count each question once, not each reply.** UD33's rules stay as they are; only the interval in "above zero" and "at most 5 points worse" is computed over questions. *Why:* UV73. It was chosen before any reply existed. *Cost:* a real gain of 10 points is still adopted in 94% of runs if questions react a little differently (10 points), instead of 97%. If dropping every hint is truly as good as the labels, five models show it in 81% of runs when questions react alike, but only in 37% when they differ by 10 points. Then new questions help, and not a third seed as UD33 says |
| UD37 | 2026-12-16 | **Today's placement A and the labels' hints stay; the wording is improved in U8a.** The new wording says that the profile holds even when earlier replies look different, and covers the three losses U7c found (acknowledgements, the medical caution, sources from memory). Then `placement_b` is tested once more with it. *Why:* `placement_b` and `drop_all` follow profiles better, but keep Qube's rules less often than today's block. *Cost:* until U8a, today's block stays 3.8 points below no profile on Qube's rules, over UD33's limit of 2 |
| UD38 | 2026-12-16 | **The body limit becomes 4,000 characters in U8c, together with the small-window note.** Until then it stays at 2,000. *Why:* UD20's rule gives 4,000: the length runs lose 5.6 points against 500 characters by the report and 2.8 by hand, and the limit is 10. *Cost:* 4,000 characters are about 1,000 tokens, half of a 2,048-token context, so the note matters there. The runs had one seed and eight rules, so a small loss can't be ruled out |
| UD39 | 2026-12-16 | **Profiles keep being measured with Think off, and the block gets no wording of its own for Think.** U8a's rerun adds one Think run on Qwen3.5-9B with the new wording: the 10 questions with earlier replies in another style, about 26 minutes here. *Why:* in the Think sample the profile was followed in 12 of 12 replies with Think on, against 11 and 10 of 12 with it off. Think is off until a user turns it on, and takes about 11 times as long here. Earlier replies in another style are where Qwen3.5-9B fails, and the sample hardly covered them. *Cost:* what Think does to Qube's own rules stays unmeasured, and so does Think on other models |
| UD40 | 2026-12-16 | **Step 4 also tests keeping every soft hint, and stops early if that is good enough.** It joins UD31's options, and is judged on replies by the same rule: at most 5 points worse than the labels, by the interval's lower end. If several methods pass, the simplest wins: keep every hint, then the detector, then the small model. On the texts, a method that reads profiles needs 95% precision per dimension (UD30) and at least 80% recall (new). The small model is Qwen3-1.7B, the sidecar. *Why:* in the first pass even the labels gained only 4.4 points over keeping every hint, within chance, and that option needs no reader, no stored result and no new code. *Cost:* about 30 minutes for its second seed. With 32 questions that decide, it may stay undecided |
| UD41 | 2026-12-16 | **The shelved detector finds the governed dimensions, and the small model is dropped.** U8b brings U17a's detector back as it is. Step 4's parts 4c and 4d are dropped. Nothing is stored with a profile. In other languages the detector finds nothing, so every soft hint stays there (this settles UQ25). *Why:* on replies it loses 1.6 points against the labels (−3.3 to +0.2, by hand), and about 1.9 when its misses on the held-out texts are counted in; keeping every hint loses 5.6. A better reader could gain about 1 point. *It waives two thresholds:* the detector doesn't reach UD30's 95% precision for length (89%) and follow-ups (93%), nor UD40's 80% recall (51%, 73% and 48%). UD30's was set before anyone had measured what a mistake costs. *Cost:* profiles in other languages keep hints that can work against them, and the lint stays with the 26 of 67 requests it finds (UV60) |
| UD42 | 2026-12-16 | **What U8a tries, and when it changes the block.** Two new wordings, one that names the earlier replies and one that also names the three losses; a one-line reminder after the conversation, for models with a system message and only when there are earlier replies; `placement_b` once more with the better wording, which also decides `flatten_user`'s order; and 24 new questions, written and locked before the wordings are tried. New wording replaces today's when Qube's rules are at most 2 points below no profile (UD33), replies follow the profile at most 5 points worse than today by the interval's lower end, and one of the two gains. Otherwise today's wording stays. *Why:* earlier replies and Qube's rules are the two losses left (UV83; U7c, step 5). The new questions keep the wording from being judged only on the failures it was written for. *Cost:* about 7.5 hours of runs, or 1.7 when neither wording passes |
| UD43 | 2026-12-16 | **gpt-oss:** when a profile sets the format, the format part of the closing guidance is dropped and nothing takes its place (settles UQ16). Qube's instructions stay in the system message (settles UD21 and A8). *Why:* the neutral sentence made no difference, and the developer message's gain of 7.8 points isn't certain (−2.1 to +17.8) |
| UD44 | 2026-12-16 | **The detector's tests hold what it reaches today,** 89%, 98% and 93% precision on the held-out texts, in place of UD30's 95%. *Why:* it comes back as it is (UD41), and shouldn't get worse unnoticed |
| UD45 | 2026-12-16 | **Limits and notes for U8c** (settles UQ1 with UD38): 4,000 characters for the text, 60 for a name, 50 profiles. The note appears at a context of 4,096 tokens or less with more than 1,000 characters, and a stronger one at 2,048 tokens, where a long profile leaves no room for the chat on turns with sources (UV84). U3b decides what gives way there |
| UD46 | 2026-12-16 | **The rest of U7c's report:** UD25 stays; the personas' "natural, conversational tone" isn't split (settles UQ18); `@diagnostics` stays without the profile (settles UQ6); the ship bar stays and is judged again after U8a. *Order:* U8b, U8a, U8c, U8d. U8d is last, because it changes prompts without a profile, which are U8a's baseline |
| UD47 | 2026-12-16 | **Today's wording stays, and run 2 tries the block after the conversation.** W1, W2 and `placement_b` are dropped. So placement A stays everywhere, and in `flatten_user` the instructions stay before Qube's rules (UQ8, UQ20). A new variant `block_last` runs next to the reminder's second seed, and the better one goes on to the 24 new questions. *Why:* neither wording gained anything in run 1, and W2 leaks (UV89). The reminder only points back to the block, while Mistral, which gets the block itself after the conversation, loses nothing there (UV83). UV88 gets a branch of its own after U8a, like UV87. *Cost:* about 22 minutes |
| UD48 | 2026-12-16 | **With earlier replies, the block goes just before the user's question (`block_last`).** It leaves the system message there, and its introduction drops "in this message". The app changes after run 4, which tries the same place on a first message (`block_always`) and Think on Qwen3.5-9B. *Why:* replies follow the profile 29 points more often after earlier replies in another style, and the current message wins more often. *Cost, accepted by the owner:* Qube's rules are 5.3 points below no profile, against 4.1 with today's block, so UD33's limit stays exceeded. The difference is the invented sources of `h24`. They get a proposal of their own after run 4 (UV75). A long profile is read again on every turn |
| UD49 | 2026-12-16 | **`block_last` stays adopted, with a higher cost than UD48 named, and the sentence about missing sources gets one more test.** On a first message the block stays in the system message (run 5, by the agreed rule). *Cost, accepted by the owner:* when a profile asks for sources and there are none, replies after earlier ones name a source from memory in 18 of 24 cases, against 5 with today's block. *The sentence* missed its rule by a hair. So it is judged once more, on 12 new questions by themselves and with the same limits (run 6). If it misses again, it stays out for good, and the settings page says that Qube can only name sources it was given |
| UD50 | 2026-12-17 | **The sentence about missing sources goes in, and so does the note on the settings page.** When a turn has no sources, the block's introduction ends with "This reply has no sources to draw on, so don't name any." *Why:* on 12 new questions it passes the rule fixed beforehand (run 6: 32 to 17 of 60 replies name a source from memory). 17 of 60 still do, so the settings page says that Qube can only name sources it was given (U4). *The app change* that the proposal in §6, U8a, describes is agreed with it |
| UD51 | 2026-12-17 | **The sentence about missing sources appears only when the instructions speak of sources.** It narrows UD50. *Why:* with other profiles, replies follow a message that contradicts the profile 10 points less often (run 8), and the gain of run 6 was measured on profiles that ask for sources. A list of words decides, in English, German, French and Spanish. *Not known:* how many such profiles it misses; they get the block without the sentence |
| UD52 | 2026-12-17 | **UV91: the block keeps its place before the question, and a new wording for the block in a user message is measured (run 10).** The sentence about the current message leaves the introduction, and a line after the user's text names the question below. *Why:* the place gains 29 points after earlier replies in another style (run 3), and the loss on the message (run 9) likely comes from a sentence that no longer fits the place. Moving the block back would give up the larger gain. *How:* a brief first, then run 10 in two steps, each on the owner's go (§6, U8a). *If it fails:* run 9's other options come back. No second wording is tried on the same questions |
| UD53 | 2026-12-17 | **After run 10: gpt-oss keeps the block in the system message after earlier replies; every other model keeps it before the question.** UD52's wording is not adopted. *Why:* for gpt-oss-20b the place before the question gains 5 points on the profile, with an interval through zero, and costs 31 on a contradicting message. For the other three models it gains 25 to 42 points on the profile. *How:* a brief, then 18 replies on gpt-oss-20b for the sentence about missing sources in the system message after earlier replies, which was never asked, then the app change, each on the owner's go. *Cost:* shown on gpt-oss-20b only, so gpt-oss-120b is untested. On the other models UV91 stays a known limit: a contradicting message after earlier replies loses 6 to 13 points there |
| UD54 | 2026-12-18 | **U8c's open points.** The stronger note shows at a context window of 2,048 tokens or less with more than 1,000 characters, the first note's length. Its wording stays a draft, which Phase 4's kick-off settles with the lint's notices after U3b. A short timed run on Qwen3.5-9B measures how long a long profile takes to read, before U8c's commit. *Why:* on turns with sources, earlier messages get 145 tokens or fewer from 1,000 characters on, about one short exchange; one threshold is simpler to explain; and the speed of a long profile had never been measured |
| UD55 | 2026-12-18 | **The help says that long instructions delay every reply; the note and the limit stay as they are.** *Why:* on Qwen3.5-9B on the owner's laptop, a profile of 4,000 characters adds about 3.7 seconds before each reply (U8c's timed run). The delay comes at every window size, so it doesn't belong in the note about small windows, and profiles of 4,000 characters were followed about as well as 500 (UD38). U5 writes it |
| UD56 | 2026-12-18 | **U8d's open points.** An expand follow-up upgrades only a "brief" mode to "structured"; "mixed" stays. Only UV51 gets a check on replies (8 new questions, gpt-oss-20b and Qwen3.5-9B, before and after); UV45 gets none. The changelog gets one line under Fixed for UV51, written after the check, and none for UV45. *Why:* "brief" is where gpt-oss gets two opposite instructions; with "mixed" it doesn't, and upgrading it would put sections and other sampling on every "Tell me more". UV45 is one space, and no saved question reaches it |
| UD8 | 2026-12-19 | **Where instructions apply** follows §5.5: every user-facing chat reply and deep research synthesis (narrowed by UD18); not helper tasks, `@diagnostics` or the companion. *Why:* User-facing output should follow them; internal tasks must stay predictable. Confirmed at Phase 3's kick-off review. |
| UD9 | 2026-12-19 | **Telemetry records the profile id and the body's length**, never the text or the profile's name. Extended by UD19. *Why:* Names and bodies can be personal. Confirmed at Phase 3's kick-off review. |
| UD17 | 2026-12-19 | **While a profile is active, inferred presentation preferences leave the prompt hint.** Explicit Settings values stay. Units keep shaping web weather queries, and UD16 flags a units conflict. Settles UQ5. *Why:* Inferred values are keyword guesses (UV28); the profile is the user's deliberate statement. Confirmed at Phase 3's kick-off review. |
| UD18 | 2026-12-19 | **Deep research applies instructions to language and tone only.** A scope line says so; the report's structure and headings stay. Narrows UD8. *Why:* The report skeleton is fixed (UV31). Confirmed at Phase 3's kick-off review. |
| UD19 | 2026-12-19 | **Telemetry also records:** an 8-hex-digit hash of the rendered layers, the governed dimensions, and which soft hints were dropped. *Why:* Edits are detectable and `@diagnostics` can explain a reply's shape, without the text. Confirmed at Phase 3's kick-off review. |
| UD57 | 2026-12-19 | **On a small window, earlier messages give way first; a profile the turn can't hold is left out of that turn, never cut.** The block counts as a fixed cost (`instructions_chars`). When even no history leaves the answer its minimum, the turn goes without the profile, and telemetry and `@diagnostics` say so (`skipped_reason = "window"`). By UV94 that happens only on 2,048-token windows, with sources, from about 1,500 characters; the settings note (UD54) already warns there. *2026-12-19:* by UV96 it happens more often: with the default skills reserve, on 2,048 tokens from about 340 characters with sources and 3,300 without, and on 2,560 with sources from about 2,390. The owner chose to count the reserve, and that a left-out turn is built exactly as a turn with no profile (U3b) *Why:* Cutting the text could cut a rule in half; shrinking the answer below the engine's minimum, or overflowing the window, loses the reply |
| UD58 | 2026-12-19 | **U3a's tests include real worker turns** on the stub-engine bench Phase 2 built (UV48): the block reaches the messages, is absent without a profile and on `@diagnostics`, and the governed set reaches the policy *Why:* U14 pins `build_prompt_blocks`, not what the worker passes to it |
| UD59 | 2026-12-19 | **A deep research job goes without the profile when its window can't hold it with 512 tokens of findings**, or their whole limit when that is smaller (UD57 for deep research). The report is then written exactly as with no profile, and the job's diagnostics say `window`; with an unknown window the profile stays. *Why:* before U6, the measurement found that on 4,096 tokens a long profile cuts the findings to a few sentences or makes the prompt too long for the window. 512 tokens is about 380 words of findings; a 256-token minimum would keep longer profiles, with findings of about 190 words cut mid-sentence. Decided by the owner before U6 was built. |
| UD60 | 2026-12-19 | **The budget keeps room for skills only on a turn where a skill can come:** auto-detection is on, the user attached a skill with `@`, or the turn has scientific-evidence sources (the forced `scientific_research`). Otherwise it keeps none. When it keeps room, it keeps the user's whole skills budget (1,200 characters by default). *Why:* skills are off by default, so every small-window turn gave 300 tokens of history and sources to skills that never came, with or without a profile (UV96). Sizing the reserve to the forced skill alone (492 characters) would save 177 more tokens on scientific-evidence turns only, and needs the skill text built before the budget | U3e |
| UD61 | 2026-12-19 | **The budget counts the profile with the loaded model's tokenizer** on the built-in engine, and with `estimate_tokens` (ASCII at 4 characters a token, other characters one each) where there is none, such as an external engine, in chat and in deep research. Never at 4 characters a token. *Why:* the 4-characters-a-token count undercounts other scripts, so a profile the window can't hold was kept and the engine refused the prompt (UV101). `estimate_tokens` alone would still undercount Mistral's Greek by about 15%, and stays about 20% cautious for English | U3e |
| UD62 | 2026-12-20 | **`@diagnostics` explains the user-instructions fields only when the turn it explains involved a profile:** the instructions were in its prompt, or were left out because the window couldn't hold them. The section says what `instructions_active`, `instructions_governs`, `soft_hints_dropped` and `instructions_skipped_reason` mean; its wording is the one measured. With no profile behind the explained turn, the `@diagnostics` text is unchanged (UD6). *Why:* without the section Qwen3.5-9B read the dropped hints as hints that applied, in 2 of 3 runs, and in U3c's run; with it, 3 of 3 read them right (UV99). Sending it always would change every `@diagnostics` prompt with no profile | U3f |
| UD63 | 2026-12-20 | **The release ships with the ship bar's gap and UV91 as known limits.** No model of 7B or more passes §7.3's bar. Qwen3.5-9B follows profiles (96% on first messages, 97% after earlier replies in another style) but keeps Qube's rules 10.3 points less often than with no profile; gpt-oss-20b reaches 76% and 94%, Mistral 7B 59% and 58%. Over all models, Qube's rules are 5.3 points below no profile, a cost accepted with UD48, and UV91 is a known limit by UD53. Help (U5) says how well models follow instructions, that a request in the current message can lose to the profile after a long conversation, and what to do then. No new runs before the release. *Why:* no candidate fix is known (U8a dropped every one it measured); profiles do nothing until a user writes one; and the cost falls on users who chose a profile, who can switch to "None" |
| UD64 | 2026-12-20 | **Names and the first run** (settles UQ2, UQ3, UQ4 and UQ14). The card and help say "Custom instructions" (help slug `custom-instructions`), and each named set is a "profile". At first there is no profile. "New" makes a blank one, and the empty editor's placeholder shows three short made-up examples (language, length, format); there is no menu of example profiles. The Personalization display-name field isn't part of this plan. Choosing a profile makes it active, and "None" disables the editor. *Why:* plain words people already use; the placeholder shows what example profiles would, without three more texts to keep in step; users can write "Call me …" in their instructions, and a second place for it would add to UV13's overlap; one selector hides nothing |
| UD65 | 2026-12-20 | **The AI & Models reset keeps the profiles and the active choice,** and its dialog says "Your custom instructions are kept." *Why:* they are text the user wrote, like the library, not settings (UV18). *Stage:* U4d |
| UD66 | 2026-12-20 | **The wording under the editor** (settles UQ15, and UD54's draft). The chips read "Your instructions set: length · formatting · follow-up questions", with only the dimensions found, and the tooltip "Qube leaves out its own suggestions on these, so your instructions decide them"; none when nothing is found. The lint's five notices stay as drafted. The small-window note stays as agreed (UQ1). The stronger note reads "This model's context window is very small. With instructions this long, Qube keeps little of the earlier conversation, and may leave your instructions out of replies that use your documents or the web." (UV104). The sources note (UD50), shown when the instructions speak of sources (UD51's word list), reads "Qube can only name sources it was given, such as your documents or a web search. Without any, it doesn't name sources." *Why:* each notice names something that exists (`@internet`, `@library`, the Web button), and the stronger note now says what the budget does. *Stage:* U4b. *2026-12-20:* the web and files notes' wording is UD78's (U4e) |
| UD67 | 2026-12-20 | **The window note counts characters,** as UD45 agreed, not tokens. *Why:* the note is advice, and since U3e the budget counts the profile with the model's tokenizer, so a profile that doesn't fit is left out in any language (UD61). Counting characters under-warns for dense scripts on some models (Greek on Mistral 7B is 3.2 times the estimate); counting as the budget does would need the worker's counter on the GUI thread, and thresholds per model. *Stage:* U4b |
| UD68 | 2026-12-20 | **Text over the cap** (UV105). Typing past 4,000 characters is blocked. A paste inserts what fits and says "Only the first 4,000 characters were pasted"; Undo brings back the text before the paste. A stored text over the cap shows in full with a red counter, and saving waits until it is 4,000 characters or fewer, with the line "Not saved: shorten to 4,000 characters"; the stored text is kept until then. *Why:* nothing is lost or cut unseen. *Stage:* U4a |
| UD69 | 2026-12-20 | **The help tooling is fixed before U4c, outside this plan** (UV103), on its own branch and PR, as UV72 and UV88 were: commit the missing FAQ source, regenerate and recompose, and check every page that changes. Whether CI's help step fails when one of its commands fails (V142) is the owner's call. *Why:* U4c and U5 then change only their own pages, and users' help is right again. *2026-12-20:* done as S69 of the knowledge-retrieval plan (D157), merged as PR #130 (`b3140c5`). Measured first, "regenerate and recompose" would have reverted four shipped pages that #71 and #113 had edited directly, so their sources took the shipped text first. The owner also chose checks that write nothing, and a CI step that fails at the first failing command |
| UD70 | 2026-12-20 | **Managing profiles is its own stage, U4d,** split from U4a. The order is U4a, U4d, U4b, U4c, U5. *Why:* U4a as written was L; New, Rename, Duplicate and Delete are separable, can be tested on a store a test writes, and can be reverted alone |
| UD71 | 2026-12-20 | **U4a's choices, as built** (§6, U4a). (1) The card's section file joins the controls help's list in U4c, with the regeneration: since S69, CI fails on a stale controls page, so adding it in U4a would mean regenerating in U4a, U4d and U4c. (2) The unreadable and newer lines have no Dismiss button, because they say why the card is read-only; the damaged and partly damaged lines can be dismissed. (3) The wording no UD fixed: the tooltip, the placeholder's three examples, the placeholder for "None", the line for a failed choice and "Dismiss"; the paste line names the number pasted. (4) Beyond the brief, so nothing is lost: a save when Qube quits, and no switching while the shown text can't be saved. (5) Tab moves the focus out of the editor. *Why:* each keeps the brief's goal; (1) also keeps CI green at every commit |
| UD72 | 2026-12-20 | **U4d's wording, as built** (§6, U4d): the dialogs ("New profile": "Name your new profile."; "Rename profile": "Enter a new name for this profile."; their buttons CREATE and RENAME, and DELETE); the name errors ("The name can't be empty.", "Names can be up to 60 characters.", and the brief's "A profile with this name already exists."); the limit ("You have 50 profiles, the most Qube keeps. Delete one to add another."); a change that can't be saved ("Couldn't save the change to your profiles."); and the buttons' tooltips. Delete is red, as the local models' Delete is. *Why:* plain words for what each does; the brief fixed only the delete question and one name error |
| UD73 | 2026-12-20 | **The Settings page reads a window the engine records** (settles A15; UV106 for the page). The engine records `loaded_n_ctx()` on its own thread when a load finishes, before `load_finished`, and clears it first thing in an unload and on a failed load (`loaded_window()`). `LLMWorker.active_context_window()` reads it, else the setting: the budget's rule. The budget's `_active_context_window()` stays as it is. *Why:* the brief's read can crash Qube during a model switch (UV106), and the setting alone misses loads capped below it on small machines. *Also:* the worker's own read (UV106) gets a stage of its own after U4b; done as U4f (UD77) |
| UD74 | 2026-12-20 | **U4b's presentation, as built** (§6, U4b). The chips: "Your instructions set:" and an accent chip for each dimension found, as in the Model Manager, with UD66's sentence as the row's accessible name. The notices: one line each in the hint style, the lint's first, then the window note, then the sources note. They refresh 500 ms after typing stops, when a profile or Settings is shown, and after a model load, an engine switch or a new context setting; an eject shows at the next pause or show. *Why:* chips that read as labels, not buttons; notices are advice, not warnings, so they don't look like the status line's |
| UD75 | 2026-12-20 | **U4c's wording and the help page, as built** (§6, U4c). The tour step: "Custom instructions", "Tell Qube how you'd like it to answer, such as the language, length or format. Keep a few profiles and choose one, or None for Qube's defaults.", pointing at the whole card. For screen readers: the selector "Custom instructions profile" ("The profile Qube follows in its replies. Choose None to use Qube's defaults."); the editor "Custom instructions" ("Qube follows these in its replies. They are saved as you type, up to 4,000 characters."); the buttons "New profile" … "Delete profile", described by their tooltips; the notices "A note about your instructions. It doesn't stop them from being saved."; the counter "74 of 4,000 characters". The controls help lists the card where the page shows it, with Dismiss among its controls, and "Profile" is a label of its own so the help can list it. *Why:* plain words that say what each control does; the help page says its controls are listed top to bottom |
| UD76 | 2026-12-20 | **U5's help, as built** (§6, U5): the article and the FAQ as written, each claim with its source (`u5/CLAIMS.md`); the help index lists both pages; two canonical answers, not four; corpus 1.0.37; the help says whole prompts reach the debug log only with `QUBE_LLM_DEBUG=1`; UV107's notes keep their text for now, and their wording is a stage of its own. Approved by the owner on 2026-12-20. *Why:* help that says only what was measured; the index is the entry for vague questions (§3.4 of the help design); a wrong canonical answer is handed to the model as preferred wording. *2026-12-20:* the notes' wording is U4e's (UD78) |
| UD77 | 2026-12-20 | **The engine guards its model for readers on other threads** (U4f; UV106's other half, UV108). One lock: `loaded_n_ctx()` and `count_tokens()` ask the model only while holding it, and an unload, or a load that fails after the model was set, takes the model out of `_llama` under it, then frees it on the engine's thread. While a model is being freed, a turn's budget uses the setting and the estimate, as with no model loaded. Not chosen: the worker reading `loaded_window()` (the window only; UV108 stays open); counting on the engine's thread (counts would wait behind loads and replies); checking the cancel earlier, or blocking switches during a turn (narrows the gap without closing it). *Why:* one file closes both reads, for chat and deep research; it costs a few microseconds a read, and an unload waits at most for one read (0.92 ms for 4,000 characters on Qwen3.5-9B) |
| UD78 | 2026-12-20 | **The web and files notes name the @ list's path** (U4e; UV107, UV109). Web: "Instructions can't start a web search. In your message, type @ and choose Tools, then Internet, or turn on the Web button." Files: "Instructions can't open files. Add documents to your library, then in your message type @ and choose Tools, then Library." The help article's table of notes and its "can't do" line say the same path. UV109 is recorded; the @ list isn't changed. Not chosen: "Type @ in your message and pick Internet" and "Pick Internet from the @ list", right by mouse, but Internet and Library aren't in the list a user sees after @, and Enter there opens Files. *Why:* the path names each step a user sees, and works by mouse and by keyboard (measured); a typed shorthand routes only with a setting that is off by default |
| UD79 | 2026-12-20 | **Enter confirms a dialog that asks for a name or text; without a text field, Enter still cancels** (U4g; UV110). One change in `PrestigeDialog`, for all 8 such dialogs. Not chosen: a fix for the custom instructions dialogs alone, which leaves the other 7 as they were; the confirm button as the default in every dialog, which would make Enter confirm a delete. *Why:* Enter after typing a name is how users confirm it, and Cancel stays the safe answer where nothing is typed |
| UD80 | 2026-12-21 | **Enter in the @ list picks the best match for what was typed; Under the hood is offered as `@diagnostics` only** (U4h; UV109, UV111). (1) A match in a name (a tool's id, label or alias; a category's title or kind; a skill's or command's id or label) ranks above a match found only in a description or subtitle, whose score is halved; (2) the search's sections follow their best match, ties in the old order (Categories, Tools, Integrations, Files, Conversations, Skills, Commands), so Enter, which takes the top row, picks it; (3) an integration's recent-use boost orders its own rows, not its section; (4) the Tools list opened with text lists its tools by match; (5) `underhood` and `underthehood` are no longer offered in the @ list, the tooltip or the help, which name `@diagnostics`, while typed tokens still read them, and the help keeps "underhood" as a search word; (6) `@` alone, then Enter twice, still opens the file picker, and `@lib`, Enter, Enter now attaches Library instead. Not chosen: the best match highlighted in the old order (S), with the same Enter results but a highlight mid-list; an exact name only (A), which fixes 1 of 9; tools before categories (B), which loses `@chat`; removing the old names outright (R2), which would break text that holds them. *Why:* measured on 73 ways in, it reaches 67 of 69 targets with one Enter and loses none; the 2 left are the retired names |
| UD81 | 2026-12-21 | **The model check after a load is removed, with its plumbing** (U4i; UV76). `core/model_behavior.py` goes with it; the ablation tool (`tools/run_ablation.py`), its store and the prompt router's read of it stay. *Why:* it never ran, and when forced to run on three models it changed no policy and saved nothing (§6, F3). |
| UD82 | 2026-12-21 | **UV91 and §7.3's ship bar are rechecked on a trigger, not on a date** (follow-up F4). (1) A stage changes the profile block's wording or place, or what stands between it and the message: UV91's eight questions go in its checks as a guard. (2) A model joins Qube's recommended list, or a llama-cpp update changes chat templates: the eight and the bar on that model alone. (3) A candidate fix for UV91: the full runs, on all five models. *Why:* no fix is known (UD63), and only such a change can move the result. Details: §6, F4. |
| UD83 | 2026-12-21 | **User skills are activated only when mentioned, and capped at 4,000 characters until U18b's measurement sets the cap** (settles UQ10). *Why:* UD15 keeps auto-detection as it is, and the cap needs U18b's numbers on the requested approach block. *2026-12-22:* the cap is 1,000 characters (UD99). |
| UD84 | 2026-12-21 | **Skills asked for with `@research` aren't passed into the synthesis; the user is told they don't apply** (settles UQ11; U12, optional). *Why:* the synthesis has little room on small windows (S68), and UD18 limits it to language and tone, while most skills set a structure. |
| UD85 | 2026-12-21 | **The "left out" notice also covers a turn that skips skills** (UV112): "remember this", web or library search off, a web search with no results. Extends UD27. *Why:* UD13b says a requested skill is never left out silently. |
| UD86 | 2026-12-21 | **No skill is cut mid-text, auto-detected ones included** (U16; UV30). A skill's text goes in whole or not at all, and the order in which skills drop stays. *Why:* a cut fragment is of no use, and auto-detection is off by default. |
| UD87 | 2026-12-21 | **The "left out" notice's wording is U16's brief's:** one notification, "Skill left out" (or "Skills left out"), with a line per skill for the budget, the three-skill limit, the exclusion and a skipped turn; for the user's own `@` skills only (UD27). *Why:* each line names the limit in plain words. |
| UD88 | 2026-12-21 | **Skill chips stay after send whatever the document setting says** (U19; UD13d). Tool chips still clear. *Why:* "Keep attached library document for this chat" is about documents; A10's check decides whether skills need a setting of their own. |
| UD89 | 2026-12-21 | **The retired setting `qube.skills.embedding_boost_enabled` stays in the schema, described as ignored** (U20). *Why:* the settings JSON editor reports a key the schema doesn't know, and old files still have it. |
| UD90 | 2026-12-21 | **Phase 5's split and order:** U18 becomes U18a (skills in U7's tool, and a baseline of today's wrapper) and U18b (the requested approach block); the order is U16, U19, U20, U18a, U18b, U10a, U10b, U11; U12 and U21 are optional. U10a's, U10b's and U11's briefs follow U18b. *Why:* U18 was L, and U18b sets the block's place and the user-skill cap, which U10 and U11 need. |
| UD91 | 2026-12-21 | **U16's notice is a warning, and a single skipped skill is named** (beyond U16's brief and UD87). The line for one skill skipped is "“<Name>” wasn't used for this reply, because <reason>."; two or more keep "Skills weren't used for this reply, because <reason>.". *Why:* information-level notices aren't shown while Qube's window has focus (`core/notification_policy.py:56`), so the user would never see it; "Response truncated" is a warning for the same reason. |
| UD92 | 2026-12-21 | **The help says a skill stays until removed** (U19; beyond U19's brief). The FAQ on instructions, skills and memory, its canonical answer, the custom-instructions page and the generated Composer skills reference no longer say a skill is "for one message"; one golden question. *Why:* with U19 the help would contradict the app; @help finds the reference page first for this question. |
| UD93 | 2026-12-21 | **The requested approach block goes just before the question, in §5.14's wording** (U18b; UQ17). In every layout (`system_ok`, `short_system`, `flatten_user`) and in Harmony, as a `[REQUESTED APPROACH]` section of the last user message: after the user's instructions and the sources, before the question's label. The firmer and the third wordings are dropped. *Why:* B gives the most structure on four of five models with Qube's rules held (UV116); the firmer wording costs rules (UV117), the third backfires (UV118). Gemma 4 E4B does better at A (92% against 79%), but one place for every model keeps the prompt simple and the tool's measurement exact. |
| UD94 | 2026-12-21 | **UV91's guard missed by one reply is accepted** (U18b; UD82). At B the message wins over a contradicting profile in 62% of UV91's eight, against 65% with today's wrapper (−2.5; 40 pairs). *Why:* one reply in 40, inside the noise, and the replies that change follow the skill the user asked for in the same message. Recorded for U21. |
| UD95 | 2026-12-21 | **Mistral 7B's mentions of the block are accepted** (U18b; UV119). *Why:* 4 or 5 replies in 36, on one model, whatever the place or wording; the third wording, meant to stop them, didn't, and cost the message (UV118). |
| UD96 | 2026-12-22 | **With auto-detection off, only the skills asked for come** (UV120; U18d). A turn with a skill asked for with @, or with Qube's forced `scientific_research`, scores the other skills only when auto-detection is on. *Why:* UD15 keeps auto-detection off by default, which a user reads as "only the skills I pick"; it also makes U18b's reserve exact. Not chosen: keeping them, with the reserve back at the whole skills budget whenever a skill is forced. |
| UD97 | 2026-12-22 | *(Its grid changed by UD98.)* **The user-skill cap is measured in U18c, after U18d and before U10a** (UQ10, UD83; U18b's brief left it out). The runs: the four models that hold a long skill here (Qwen3.5-9B, Gemma 4 E4B, Phi-4-mini, Mistral 7B), seed 1, the 36 questions with a skill; each length (1,000, 2,000 and 4,000 characters) with the skill's own text in the middle of harmless lines, and 4,000 also with it at the start and at the end; the app's prompt is the baseline. gpt-oss-20b is left out: its window here is 2,048 tokens, and with a 4,000-character skill its largest prompt is about 2,300 tokens (9,371 characters), so on this machine the window limits a long skill before adherence does, as A11 found for profiles. Phase 5's order becomes U16, U19, U20, U18a, U18b, U18d, U18c, U10a, U10b, U11. *Why:* U10a's editor cap and the block's budget term need the number. The grid has every length where the place matters least (UD20 found no clear place effect) and every place at the longest length, in about 4 hours instead of 7 for the full grid. |
| UD98 | 2026-12-22 | **U18c's grid gets a control, and three models run a smaller one** (changes UD97). UD97's grid ran on Qwen3.5-9B only. Its filler gives guidance on tone, so it mixes a longer skill with instructions that compete with it. The control has lines that only state facts, at 1,000 and 4,000 characters; Gemma 4 E4B, Phi-4-mini and Mistral 7B ran the control and the guidance at 4,000, all with the skill's text in the middle. *Why:* the cap needs the effect of the length alone, and the advice to users the effect of the other instructions. |
| UD99 | 2026-12-22 | **A user's own skill is at most 1,000 characters** (UQ10, UD13c; replaces UD83's 4,000). The owner accepted that 1,000 misses UD20's rule by one reply on structure and one on Qube's rules, as UD94 did for UV91's guard. *Why:* it is the length nearest to passing, 4,000 clearly fails (UV121), it is about 4 to 8 times Qube's own skills, and it takes little of a small window. Raising it later is safe; lowering it would strand saved skills. Not chosen: 2,000 (not measured with facts), and 4,000 with a warning (about half of a 2,048-token window). *Limits:* one seed, and a short skill among unrelated lines; a long skill that keeps to its subject wasn't measured. |
| UD100 | 2026-12-22 | **The skill editor says that one clear approach works better than many small rules** (UV122; U11). U11 settles the wording. *Why:* the other instructions cost more than the length does, and a cap can't prevent that. |
| UD101 | 2026-12-22 | **A user skill's token carries an id made by Qube, not a slug of its name:** `@[skill:u.<8 hex digits>]` (UV125; replaces §5.14's slug). *Why:* ids are logged, and UD9 keeps names out of the logs; a rename breaks no message; a name can be in any script. *Cost:* the token can't be typed by hand; the @ list finds the skill by its name and description. |
| UD102 | 2026-12-22 | **U10a is split:** U10a is the store, the registry and the guards; U10c is the skills' room in a turn. The order is U10a, U10c, U10b, U11 (changes UD90's). *Why:* together they would be L, and nobody can write a skill before U11. |
| UD103 | 2026-12-22 | **The user's skills have a room of their own** beside the 1,200 characters of Qube's, so a message can carry up to three (UD13c, UV123; U10c). *Why:* the shared budget holds one, and leaves out what is asked for with it. |
| UD104 | 2026-12-22 | **On a window that can't hold them, the profile gives way first, then the user's skills, the last one asked for first;** each is left out whole, and the user is told (UV124; U10c). *Why:* it is today's order between the profile and skills, and a skill was asked for in this very message. |
| UD105 | 2026-12-22 | **A deleted skill whose chip is still in the message box gets the notice:** "One of your skills wasn't used, because it no longer exists." (UV126; U10a). *Why:* a requested skill is never left out silently (UD13b, UD85), and chips now stay (U19). |
| UD106 | 2026-12-22 | **The user's skills: at most 50;** a name up to 60 characters, unique among them, which may equal a built-in's; an optional description up to 120; a body up to 1,000 (UD99). They come before Qube's in the @ list and in the prompt. *Why:* names and counts follow the profiles' limits, and someone who wrote a skill looks for it first. |
| UD107 | 2026-12-22 | **A skill Qube adds itself doesn't count toward the three** (UV127; U10c; changes UD27 for this case). The user can ask for three, and `scientific_research` still comes when there are scientific sources, in the room the others leave in the 1,200 characters. Asked for by the user, it is one of their three. *Why:* it carries guidance on citations and weak evidence, and it went missing without a word. *Cost:* such a turn can gain a fourth block, of at most 450 characters, with Qube's own skills too. |
| UD108 | 2026-12-22 | **The notice's line for the window:** "“<Name>” was left out: it doesn't fit with this model's context window." (U10c). |
| UD109 | 2026-12-22 | **U10b's four points:** the user's skills are marked "Yours" in the @ list; deleted ones leave the recently used list; the search ranks all matching skills before it cuts the list (UV128); a deleted skill's chip shows words, not its id. |
| UD110 | 2026-12-22 | **U11's six points** (P1–P6 in its brief, §6): U11 is split into U11a (the dialog) and U11b (help, CHANGELOG and docs); a skill is saved with a button, and leaving unsaved changes asks first; the brief's wording; the profiles' notes, with "A skill can't …" for the web and files; one way in, from Settings; in every edition of Qube. |
| UD111 | 2026-12-22 | **When a message is a request to remember** (UV130; the owner chose rule B): the phrase opens the message, after a greeting or a polite lead-in, or opens a sentence in a message of at most 300 characters. "Don't forget my … is …" and "Remember this: …" count too. Built before Phase 5's PR |
| UD112 | 2026-12-22 | **Line breaks in messages (UV131) are a stage of their own, U24, after Phase 5's PR.** It changes the prompt of every message with more than one line, so it is measured first |
| UD113 | 2026-12-22 | **U25 fixes UV132 and UV133 together, after Phase 5's PR and before U24.** Letting people send a skill and a document with no message, without the whole document, would give a confident summary of a small part of it. A document with no skill and no message stays blocked |
| UD114 | 2026-12-22 | **What the user explicitly asks Qube to remember is always saved** (UV134), also with memory enrichment off; the setting still governs what Qube picks up by itself. **U26 comes before U25**, on a branch and a PR of its own: the fault is older than Phase 5 and doesn't hold up its PR. *Not chosen:* only saying that memory is off |
| UD115 | 2026-12-22 | **Where a request to search can stand** (UV136): in a message of over 300 characters, only in its first and last sentence. Built before Phase 5's PR is merged. **Short messages (UV137) are U27, after U26,** measured first |
| UD116 | 2026-12-23 | **How U26 is built:** in three stages, U26a, U26b and U26c. The fact is saved before the reply. When it can't be, Qube writes the reply itself, with the reason. Asking again overrides an earlier deletion. Plain chat turns use facts the user stated that score −2 or more (U26b). A changed fact ("shoe size 43", then "44") leaves both in memory: a follow-up of its own, not part of U26 |
| UD117 | 2026-12-23 | **Only the user removes a fact they asked Qube to remember** (UV140): the daily clean-up skips it, and a learned copy doesn't replace it. Still possible, and left to the follow-up on changed facts: a learned fact that the background model judges to contradict it takes its place |
| UD118 | 2026-12-23 | **Qube says when a fact about the user isn't saved, on a chat's first message only** (U26c, `dd61871`). The line, last in Qube's instructions: "If the user asks for a fact about themselves that you haven't been given, say you don't have it saved. Never guess it." *Not chosen:* the line on every message, since models then deny what the chat already says; a firmer wording, for the same reason; a check for questions about the user, which missed some and works in English only |
| UD119 | 2026-12-24 | **A request to search, not a word** (UV137): the library and web checks look for a clear request, sentence by sentence (U27a, `831d0ad`). **U27b:** with library search on, a clear request should always search the library (UV143); measured with documents first, for the owner's decision |
| UD120 | 2026-12-24 | **With library search on, a clear request always searches the library** (U27b, `00dad35`), as if the router had chosen it. *Not chosen:* treating it like "search my files", which also searches with the switch off and leaves memory out |
| UD121 | 2026-12-24 | **An attached document of up to 8,000 characters goes in whole with every message** (U25), agreed by the owner as an exception to `docs/conversation_file_persistence_plan.md`. A larger one does so only for a task on all of it. *Not chosen:* a special rule for Phi |
| UD122 | 2026-12-24 | **When the document doesn't fit, the search's best passages share the room with passages spread over it** (U25), and the user is told the share. *Not chosen:* an even spread alone, which lost the section a request was about |
| UD123 | 2026-12-24 | **A message that only reworks the last reply gets no document** (U25b), agreed by the owner. *Not chosen:* a line saying that "this" is most likely the last reply; it shortened 1 of 10. Two details, confirmed by the owner: a skill the reply already follows isn't applied to it again, and the reply's source numbers are taken out of the prompt |
| UD124 | 2026-12-24 | **The model gets messages with their line breaks, rewritten follow-ups included** (U24), agreed by the owner after the measurement. Turns with a chat attached with @ stay out (UV149). Agreed the same day: the chat shows the breaks too (UV150) |

The owner delegated UD11–UD15 to the review's recommendations. In full:

**UD11 — Structural precedence.**
- Qube's own prompt text is tagged by tier (§5.4):
  - **hard rules** are never removed;
  - **request hints** come from the current message and are never removed;
  - **soft hints** each have a dimension: `length`, `format` or `follow_ups`.
- While instructions are active, the soft hints on governed dimensions are not sent.
- The block's header states the order as a backstop, including "if the user's current message asks for something different, follow the message".
- This replaces revision 1's approach, which was precedence by wording, with suppression only if measured (§5.4 v1, U8).
- It drops revision 1's skills-wrapper wording and labels that changed only when a profile was active.
- *Why:*
  - Small models don't reliably obey "this text overrides that text", and the conflicting hints come after the block (UV4, UV24).
  - A deterministic rule costs no latency and can be tested.
  - The code already planned the split (`core/prompt_renderers.py:169`).

**UD12 — Measure before the UI, with a tool in the repo.**
- The adherence evaluation (U7) runs after the core (Phases 0–1) and before worker wiring, UI and help.
- Its scenarios and checks are committed as the `tools/eval_instructions/` package (UD23), with synthetic fixtures. Its outputs stay outside the repo.
- Its decision rules are written down before the runs (§7.3).
- Any later change to prompt text that could affect adherence reruns it.
- *Why:*
  - Help and the UI must describe the final behaviour.
  - Prompt text in this codebase changes often, so a one-off run goes stale.
  - Revision 1's U7 only needed U2, not U3.

**UD13 — Skills the user asks for, redesigned (Phase 5).**
- **(a) The requested approach block.** A skill the user asks for with `@` (built-in or user-written) goes into its own block. It is stated as the user's request for this message, apart from auto-detected guidance. Auto-detected guidance keeps today's non-authoritative wrapper. Where the block goes is measured (UQ17).
- **(b) No silent cuts.** A skill the user asked for is never cut. If it doesn't fit, it is left out whole, the turn records why, and the user is told (UV30).
- **(c) The user-skill cap** is set by measurement, starting at 4,000 characters. User skills have their own budget term. *2026-12-22:* measured in U18c: 1,000 characters (UD99).
- **(d) Follow-up continuity:**
  - after sending, skill chips stay in the composer, as a file chip does today (UV37);
  - each message still carries its own token, and nothing is stored per chat;
  - pinning a skill or a profile to a chat, so that it applies with no chip, is per-chat scope, which UD1 makes Pro (U13).
- *Why:*
  - UD3 ranks a forced skill above standing instructions, so the "non-authoritative" wrapper contradicts it.
  - 600 characters, revision 1's cap, is too small for templates and checklists.
  - Follow-ups lost the skill.

**UD14 — Layers stack.**
- Standing instructions come in ordered layers: organisation → user (the active profile) → folder → chat.
- All active layers are sent, in that order, in one block. On a conflict the narrower layer wins.
- The full order of precedence in Phase 6 extends UD3:
  1. hard rules;
  2. the organisation layer, when it is enforced;
  3. the current message, including skills it asks for;
  4. chat, then folder, then profile instructions;
  5. auto-detected skills;
  6. soft hints.
- The renderer takes a list of layers from U2 onwards. Only the user layer exists before Phase 6.
- **Organisation layer** (U22):
  - Managed configuration can provide it in every edition, where it appears as a profile marked as from the organisation. This follows the external inference plan's CD3.
  - Team enforces it as a locked layer above the user's, through `policy.org_profile_enforce` → `team.policy` (UV38). This follows CD15: without Team, the enforcement keys are ignored and logged.
- **Folder and chat layers** are Pro (UD1, UD10).
- *Why:*
  - Replacing the wider profile would make users copy their global instructions into every folder profile.
  - Stacking is what users expect from project instructions.
  - B2B needs the organisation layer, and the external inference plan already provides the channel and the split between provisioning and enforcement.

**UD15 — Auto-detection of skills stays as it is, off by default.**
- There is no work on silent keyword activation. U9 is withdrawn: it fixed false matches but not missed ones (UV29).
- The embedding boost, which does nothing (UV7), is retired (U20). This settles UQ12.
- Showing auto-detected skills as suggestion chips the user can accept is a later option. It is considered only if U21 shows that skills the user asks for measurably improve answers.

### 4.2 Proposed, to confirm at the kick-off review of the phase that needs them

| ID | Proposal | Why | Phase |
|---|---|---|---|
| UD10 | **`pro.system_prompt_profiles` stays registered** and no longer gates profiles. In Phase 6 its label and description change to per-folder and per-chat instructions, and those scopes check it | Licenses that list it stay valid (UV22) | 6 |

---

## 5. Design

### 5.1 Overview

```
system message (system_ok layout; Qube's order is unchanged; tiers are tags)
  persona                                    unchanged
  === USER INSTRUCTIONS === … ===            new; only when a layer is active (§5.3)
  hard rules: route rules, disclaimers, date unchanged
  === REASONING GUIDANCE === … ===           auto-detected skills; unchanged (UD93)
  preferences, salience, unreliable hint     unchanged (inferred prefs leave while a profile is active, UD17)
  reply shape: request hint | soft hint      soft part dropped when its dimension is governed
  alignment: anti-leak part | soft part      soft part dropped when governed
  follow-ups nudge: offer | format | rule    soft parts dropped when governed; the rule stays
  follow-up wording                          unchanged (hard)
  Harmony guidance (gpt-oss only): format | anti-leak
                                             format part dropped when governed
history
last user message
  retrieval wrapper                          unchanged
  [REQUESTED APPROACH] …                     Phase 5: skills asked for with @, just before the question (UD93)
  question                                   unchanged
```

New code lives in `core/user_instructions/`:
- `types.py`: dataclasses (`InstructionProfile`, `InstructionLayer`, `ActiveInstructions`, `LintNotice`);
- `store.py`: the JSON store;
- `lint.py`: the lint (UD16);
- `prompt.py`: renders the block from layers.

Like `core/skills/`, it must not import `mcp/cognitive_router.py` or `core/memory_filters.py`. U1 adds it to the non-regression test.

The tier tags live with the text they tag: in `core/prompt_blocks.py`, `core/reply_shape_policy.py` and `core/harmony_reply_guidance.py` (U15).
- The tag types are in a new `core/prompt_tiers.py`.
- The follow-ups nudge's parts stay plain constants in `core/memory_filters.py`, and are tagged in `core/prompt_blocks.py`.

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

- **`skills`** is reserved for Phase 5 (§5.14). Version 1 reads it, keeps it on write and exposes nothing.
- **Governed dimensions are not stored.** They are derived from the body (§5.4) whenever needed, so a better method applies to existing profiles with no migration. UD41 keeps it so: the detector is instant.
- **Organisation text is not stored here.** It comes from managed configuration (U22).
- **Ids** are random: `p-` plus 8 hex digits (`s-` for skills).
- **Limits:**
  - body at most 4,000 characters, set from U7's length runs (UD20, UD38; since U8c);
  - name 1–60 characters, unique without regard to case;
  - at most 50 profiles.
- **Normalisation on save:**
  - CRLF becomes LF;
  - trailing whitespace is trimmed on each line and at the end;
  - control characters other than `\n` and `\t` are removed;
  - line breaks are kept;
  - nothing else changes. Markers are dealt with when the text is rendered (§5.3, UD28).
- **Text over the limit** is kept on load, never cut. Only saving checks the limit, because U8 may change it.
- **Writes** are atomic (a temporary file, flushed to disk, then `os.replace`), under an `RLock`. The state in memory changes only after the write succeeds. A failed write raises, so the editor can keep the text and say so.
- **A file the store can't use as it is** is never overwritten. A read-only `load_problem` says what happened, and Settings shows a one-time notice:
  - *Damaged* (not valid JSON, or not this schema): renamed to `instruction_profiles.json.corrupt-<UTC timestamp>`. The store starts empty and logs a warning.
  - *Partly damaged* (some unusable entries): copied to a file of that name. The usable entries load.
  - *Unreadable* (a lock, or permissions): left in place. The store refuses to write until it has loaded.
  - *From a newer Qube* (a higher `schema_version`): what is usable loads, and the store refuses to write.
- **Unknown keys** are kept on write, like `skills`.
- **A missing file** means no profiles and no active profile.
- **An `active_profile_id` naming no profile** is treated as none, and the store clears it on the next write.
- **API** (names fixed at U1's brief):
  - `get_instruction_store()`;
  - `active_instructions() -> ActiveInstructions | None` (id, body);
  - `list_profiles()`, `create_profile(name, body)`, `rename_profile`, `duplicate_profile`, `delete_profile`, `update_body`, `set_active(id | None)`.
- **Restore.** Restoring a backup restarts Qube (UV33), so the store needs no reload when its file changes.

### 5.3 The instructions block

**Two places** (UD48), in the layouts with a system message:
- **On a first message,** placement A: in the system message, after the persona and before the route rules.
- **Once there are earlier replies,** just before the user's question, or before the sources that come with it. The system message then has no block. Replies follow the instructions 29 points more often there.
  - It takes the form of `flatten_user`: `[USER INSTRUCTIONS]`, the text, and `[USER QUESTION]` before a question without sources.
  - The introduction's last sentence leaves out "in this message", because Qube's rules stay in the system message.

**On a turn without sources,** the introduction ends with "This reply has no sources to draw on, so don't name any.", in every layout, if the user's own text speaks of sources (UD50, UD51).

**Why placement A on a first message:**
- With UD11, the soft hints that would contradict the user are gone. So placement A gives both orders we want: the user's text comes before the soft hints that remain, and the hard rules come *after* the user's text.
- That matters when a profile conflicts with a hard rule ("never cite sources").
- Placement B (the end of the system message) is measured as a control in U7 (UQ8).
- Cache stability is not a reason either way (UV35).

**Wording, version 2** (kept after U8a's runs, UD47), as a first message has it:

```
=== USER INSTRUCTIONS ===
The user wrote these standing instructions for all of your replies. Follow them. They take precedence over Qube's default tone, length and formatting hints. If the user's current message asks for something different, follow the message. Qube's rules on sources, citations and accuracy in this message still apply.
<body>
=== END USER INSTRUCTIONS ===
```

- **The text and its frame are separate** (UD29).
  - `PromptBlocks.user_instructions` holds the introduction and the body.
  - Each layout adds its own frame: the two `===` lines in a system message, `[USER INSTRUCTIONS]` in `flatten_user` (§5.6).
- **The body** goes in as saved, with two changes made as it is rendered (UD28):
  - a chat-template marker, such as `<|im_end|>` or `[INST]`, gets a space after its first bracket. Otherwise the model would read it as a control token (UV52);
  - a line that equals one of the block's own marker lines loses its `===` signs, so the block can't be closed early.

  In a user message, a line that equals a heading of what follows, such as `USER QUERY:`, loses its marks too (§5.6).
- **Separators.** The block is preceded and followed by a blank line (`\n\n`), because the rest of the system message has none (UV36). With no layer active, nothing is added (UD6).
- **Layers** (Phase 6). One block, with a sub-heading per active layer, in this order:
  - "From your organisation:";
  - "Your instructions:";
  - "For this folder:";
  - "For this chat:".

  The header adds: "Where these sections conflict, the later section wins, except the organisation's, which always applies."

  Before Phase 6 only the user layer exists, and it is rendered with no sub-heading.
- **`PromptBlocks`** gains a field `user_instructions: str` (the text without its frame, or empty). It is never merged into `persona` (UV2).
- **`compose_system_prompt`** renders the persona, then the block, then the suffixes.

### 5.4 Precedence: tiers and governed dimensions (UD11)

**The order of precedence, and how each rank is carried** (Phases 1–5; UD14 adds the organisation layer at rank 2 in Phase 6):

| Rank | Layer | How the prompt carries it |
|---|---|---|
| 1 | Hard rules | Unchanged text, never removed. On a first message they come after the block (placement A). Later they are in the system message, and the block is before the question (§5.3). The header says they still apply |
| 2 | The current message, including skills asked for with `@` | Request hints are never removed. The header says "follow the message". Phase 5 adds the requested approach block (UD13) |
| 3 | Standing instructions | The block (§5.3) |
| 4 | Auto-detected skills | Today's wrapper, unchanged |
| 5 | Soft hints | Dropped on governed dimensions. On other dimensions the header's precedence sentence is the backstop |

Revision 1's wrapper wording and labels that changed only when a profile was active (§5.4 v1) are dropped.

**Tier table.** U15 tags each piece of Qube's text.
- A suffix that mixes tiers is carried as adjacent tagged parts of that one suffix. Their joined text equals today's suffix (UD22).
- So every layout is unchanged, including `flatten_user`, which makes one bullet per suffix (UV39).

| Text | Where | Tier | Dimension |
|---|---|---|---|
| Personas (base, service, short WEB, "remember this", diagnostics), and the diagnostics hint | `core/prompt_blocks.py:49–146`, `:281–302`; `core/prompt_renderers.py:147–165` | hard | — (the retrieval personas' "natural, conversational tone" stays; UQ18) |
| Route rules: citation, grounding, recall fusion, file search and strict isolation (except their last sentence, next row), narrative, capability, help, the help canonical hint, conversation reference, multi-source, evidence conflict and low reliability | `core/prompt_blocks.py:363–422` | hard | — |
| File search and strict isolation: "Always answer with natural prose." (UD26) | `core/memory_filters.py:417`, `:778` | soft | format |
| Empty, insufficient, blocked and missing-document variants | `:303–362` | hard | — |
| Disclaimers; the date | `:424–439` | hard | — |
| Preference suffix and "User prefs" hint | `:445–449` | hard (inferred values leave while a profile is active, UD17) | — |
| Topic salience; prior-turn-unreliable hint | `:451–457` | hard | — |
| Reply shape: enumeration hint; structured hint from an explicit request for structure in the message, or a compare or expand follow-up (UD25) | `core/reply_shape_policy.py:24–31`, `:37–40`; `core/chat_format_mode.py:81–83` | request | — |
| Reply shape: structured hint because the route has sources, or from a topic word such as "explain" (UD25) | `core/chat_format_mode.py:85–86` | soft | format |
| Reply shape: brief hint (lookup guess) | `core/reply_shape_policy.py:33–35`; `core/chat_format_mode.py:88–90` | soft | length |
| Reply shape: follow-up hint; uncertainty hint | `core/reply_shape_policy.py:42–50` | hard | — |
| Alignment: anti-leak sentences | `core/prompt_blocks.py:161–175` | hard | — |
| Alignment: "Keep the response natural and focused."; NVIDIA "Prioritize clarity and completeness. Use short answers for simple questions, but give fuller explanations…" | same | soft | length |
| Follow-ups nudge: "When the answer is open-ended… you may add one brief optional follow-up or invitation…" | `core/memory_filters.py:1290–1296` | soft | follow_ups |
| Follow-ups nudge: "Only apply section formatting when… Do not force section structure…" | same | soft | format |
| Follow-ups nudge: "No citations or meta commentary." | same | hard | — |
| Follow-up wording (`CHAT_FOLLOW_UP_*`) | `core/prompt_blocks.py:482–507` | hard | — |
| Harmony guidance: the structure sentences (final, brief, mixed) | `core/harmony_reply_guidance.py:12–25` | soft | format (the brief variant's "Respond in a single concise answer." is length) |
| Harmony guidance: the enumeration guidance | `:27–31` | request | — |
| Harmony guidance: "Do not restate the question, add a sources list, or narrate your reasoning process." | `:12–17` | hard | — |
| Auto-detected skills block | `core/prompt_blocks.py:441–443` | unchanged (rank 4) | — |
| Deep research synthesis: the persona, guidance, structure and citation rules, and U6's scope line "Apply these instructions to the language and tone of the findings only; keep the structure below." | `core/knowledge/deep_research_synthesis.py` (`build_deep_research_system_prompt`) | hard | — (deep research drops no soft hint, UD18) |

**Finding the governed dimensions** (by U17a's detector, from U8b on; UD41).
- A text governs a dimension when it says how long replies should be, how to format them, or whether to offer follow-ups, even for some messages only. Examples:
  - **length:** "be concise", "detailed answers", "at most 100 words", "one paragraph max", "get to the point";
  - **format:** "use bullet points", "no headings", "write in plain prose", "put key terms in bold", "never use emojis";
  - **follow_ups:** "don't end with a question", "suggest next steps", "skip the follow-up questions".
- Words about the user, a topic or a document don't count: "I'm a nurse on short shifts", "I teach a table tennis class".
- Unclear cases (agreed by the owner, 2026-12-15):
  - the length of one part of a reply doesn't count, and the length of a whole piece Qube writes does;
  - short paragraphs and "step by step" are format; short sentences and punctuation are style;
  - "no walls of text" is format;
  - a question or a task at the end counts as a follow-up, and so does "no sign-offs"; a fun fact or a reminder doesn't.
- `tests/fixtures/instructions/profiles.json` holds 687 made-up texts with these labels: 349 for tuning, 300 held out, and 38 in other languages. Nothing may be tuned on the held-out ones.
- **A dimension found by mistake** drops one soft hint. **A missed one** leaves today's hint, and the header's precedence sentence applies. U7 measures what each costs.
- The candidates were in UD31. The detector made of patterns misses many wordings on independent texts (UV59), but on real replies that costs little (U7c, steps 4a and 4b), so U8b brings it back (UD41). It finds nothing in other languages.

**Where suppression happens.**
- `build_prompt_blocks` gains `governed_dimensions` (empty by default). It drops the soft parts on those dimensions, and any suffix left with no part.
- `ReplyShapePolicy` gains the same field. The Harmony merge reads it from the policy it already receives (`core/prompt_contract.py:163–166`), so no new engine parameter is needed. UQ16 settles what the Harmony merge sends in place of a dropped format part.

**Invariants** (tests, §7.2):
- With instructions active, the hard rules sent are the same as without them.
- Request hints are never dropped.
- Soft hints are dropped only on governed dimensions.
- With no layer active, `governed_dimensions` is empty, and the output is byte-identical (UD6).

### 5.5 Where instructions apply (UD8)

| Path | Applies | Note |
|---|---|---|
| Chat on every route: NONE, RAG, HYBRID, MEMORY, WEB/INTERNET (every knowledge service), CAPABILITY, `@help` | Yes | |
| No-sources, insufficient, web-empty and capability-blocked variants | Yes | These are still replies to the user |
| Explicit "remember this" acknowledgement | Yes | For language and tone. The hard rule keeps it to one short sentence |
| Voice turns, "Try again", resubmitted web turns | Yes | Same pipeline (`generate_response`) |
| Second passes on the reply (missing-citation retry, adaptive format retry) | Yes, automatically | They reuse the turn's messages (UV32) |
| Deep research synthesis | Language and tone only (UD18, U6) | The block goes after the synthesizer persona, with a scope line. A job whose window can't hold it with 512 tokens of findings goes without it (UD59) |
| Deep research decomposition | No | Internal query planning |
| `@diagnostics` | No (UQ6) | It explains Qube's own turn |
| Titles, sidecar tasks, judges, digests, ingest blurbs | No | Internal tasks |
| Desktop Companion captions | No | It has its own style notes (UV14) |

**Snapshot per turn.**
- The worker reads the active layers once, at the start of a turn, next to `resolve_preference_policy` (`workers/llm_worker.py:3326`).
- It derives the governed dimensions from them, and uses that snapshot for the whole turn, including second passes.
- An edit in Settings takes effect from the next turn.
- Deep research takes its snapshot when the job starts.

### 5.6 Layouts

- **`system_ok`:** the block as in §5.3.
- **`short_system`:** the same two places. On a first message the block goes right after the short persona, so it survives the persona swap on WEB (UV2). Suppression works on the same tags.
- **`flatten_user`:**
  - The text becomes its own section in the last user message: `[USER INSTRUCTIONS]`, then the introduction and the body (UD29, UV53). Line breaks are kept; it is never collapsed into a bullet (UV3).
  - A line of the text that equals one of this layout's section labels, such as `[USER QUESTION]`, loses its brackets here. This is UD28's rule for the frame, applied to the sections that follow (U2c).
  - Whether it goes before `[ASSISTANT INSTRUCTIONS]` (consistent with placement A) or after it is measured in U7 on Mistral 7B v0.3 (UQ20).
  - The soft-hint bullets are dropped by the same tags.
- **Harmony (gpt-oss):**
  - The block reaches the merged system message like any system text, or the current message once there are earlier replies.
  - The governed format part of the guidance is dropped (§5.4).
  - Sending Qube's instructions as a developer message is a measured variant (UD21).
- **The external inference plan's cache-friendly layout.**
  - That plan is on branch `feat/inference-connections-phase0` (its C20, CV27). It may move per-turn text out of the system message for remote servers.
  - The tiers give it the split it needs: hard rules per route, soft and request hints per turn.
  - Since U8a, the instructions block leaves the system message once there are earlier replies (UD48). So with instructions active, the second message changes the system message once. After that it stays the same, and only the last exchange is read again, as on turns with sources today.
  - U15 also sets `PromptBlocks.skill_guidance` (UV9), so that layout can move the skills block on its own.
  - Whichever change lands second rebases on the other.

### 5.7 Budget and small context windows

- **What is budgeted.**
  - The rendered block's length is known at turn start.
  - It goes into the S10 retrieval budget and the S17 history budget as a new keyword, `instructions_chars`, in `_room_after_fixed_costs` (`core/retrieval_budget.py:91`).
  - It is not folded into `extra_context_chars`, so traces show it.
  - *Since U3e (UD61):* the keyword is `instructions_tokens`, the block's tokens by the loaded model's tokenizer, else `estimate_tokens`.
  - *Since U3e (UD60):* the skills reserve beside it counts only when a skill can come on the turn.
- **Traces.** Both budget traces gain an `instructions_chars` field; since U3e, also `instructions_tokens`.
- **Cost.**
  - At 2,000 characters the block is about 2,330 characters with its header, or 440–590 tokens (UV12).
  - At 4,000 characters, the limit since U8c, it is about 1,040 tokens on Qwen3.5-9B, and takes about 3.7 seconds to read on the owner's laptop, before every reply (U8c's timed run).
  - That is about 1.5% of the default 32,000-token window (UV34).
  - On a 4,096-token window it is room taken from retrieval and history, never from the answer reserve.
- **The Settings notes** (UD45, UD54). `window_note` in `core/user_instructions/window_note.py` decides, since U8c:
  - at a context window of 4,096 tokens or less, with a body longer than 1,000 characters: "Long instructions leave less room for your documents and chat history with this model."
  - at 2,048 tokens or less, with the same length, a stronger note in its place: "This model's context window is very small. With instructions this long, Qube keeps little of the earlier conversation, and may leave your instructions out of replies that use your documents or the web." (UD66). The draft before it didn't say what the budget does (UV104);
  - the window is the one the budget uses; with an unknown window there is no note.
  - The thresholds and wording are the owner's decision (UQ1). The body is counted in characters (UD67).
- **Deep research** (U6, UD59): the synthesis keeps the block only while its window holds it with 512 tokens of findings. Its sources are never trimmed to make room (UV100).
- **User skills** (Phase 5) get their own budget term, sized from the skills actually asked for on the turn (UD13).

### 5.8 Worker wiring

- **Turn start.** Take the snapshot (§5.5): the active layers, their rendered block and the governed dimensions. Store it as `self._turn_instructions`.
- **Preferences** (UD17). While a profile is active, the "User prefs" hint uses explicit Settings values only. The web-query rewrite for units is unchanged.
- **Budget.** `_turn_budget_inputs` also returns the instructions' length; since U3e, their tokens, by the turn's counter. `_fit_history_for_turn` and `_retrieval_budget_for_turn` (`workers/llm_worker.py:1110–1175`) pass it on.
- **Prompt.**
  - `build_prompt_blocks` (`:5244`) gets:
    - `user_instructions=`: the rendered block, or `""` when none is active or the path is excluded;
    - `governed_dimensions=`.
  - The turn's `ReplyShapePolicy` gets the same governed dimensions, for the Harmony merge.
- **Telemetry.** After skill activation, the turn's instruction fields are merged into the routing-debug record (§5.9).

### 5.9 Telemetry and diagnostics

- **Routing-debug record fields** (UD9, UD19):
  - `instructions_active` (bool);
  - `instructions_profile_id`;
  - `instructions_chars`: the body's length (UD9);
  - `instructions_hash8`: the first 8 hex digits of SHA-256 over the rendered text, without its frame;
  - `instructions_governs`: a list of dimensions;
  - `soft_hints_dropped`: a list of tier-table names, not text;
  - `instructions_skipped_reason`: `none_active`, `diagnostics`, `window` (U3b), or another excluded path.
- **Never logged:** the text and the name.
- **The turn-diagnostics bundle** reports:
  - whether instructions were active;
  - their length and governed dimensions;
  - which soft hints were dropped.

  `@diagnostics` can then explain a reply's shape ("your instructions set the length, so Qube's brevity hint wasn't sent") without quoting them.
- *Since U3f:*
  - after a turn that involved a profile, the `@diagnostics` text has a section on reading these fields (UD62);
  - the record's budget traces (S10's `retrieval_budget`, S17's `history_window`, with the profile's characters and tokens) reach the log and `@diagnostics` (UV98).
- **The LLM debug log** contains the full prompt when it is on. That is existing behaviour for all prompt text, and help states it (UV17).

### 5.10 Privacy

- **Local by default.** The body stays in a local file. It is included in backups, like `settings.json`.
- **External Server.** In External Server mode, the body goes to the configured server as part of the prompt, like all prompt text. The external inference plan's list of what a remote server receives should name it.
- **Organisation text** from managed configuration is treated like profile text: local, never in telemetry.
- **Never sent elsewhere.** Qube sends no instruction text to any other online service, and none goes into telemetry (§5.9).
- **In the repo.** Fixtures, scenarios and examples use made-up instructions only.

### 5.11 Settings UI (U4)

A new card in **Settings → AI & Models**, above "Chat style & Reasoning skills", with the help anchor `instructions`. Its title is "Custom instructions", and each named set is a "profile" (UD64).

**Controls:**

- **Active profile:** a `SelectorButton` with "None (Qube's defaults)" and the profile names. Choosing a profile makes it active and loads it into the editor (UQ14).
- **Editor:** a `QPlainTextEdit` showing the active profile's body, with a placeholder of three short made-up examples: language, length and format (UD64).
- **Character counter:** "1,234 / 4,000" (the limit from UD38). Typing past the cap is blocked, with the counter showing why. A paste inserts what fits and says so; a stored text over the cap shows in full, and is saved once it is short enough (UD68, UV105).
- **What the instructions control:**
  - Read-only chips under the editor, from the detector's set (UD41), reading "Your instructions set: length · formatting · follow-up questions", with only the dimensions found (UD66).
  - With nothing detected, no chips.
- **Lint notices** (UD16): one line each, under the editor, updated after typing pauses. They never block saving. Examples:
  - "Instructions can't start a web search. Type @internet in your message, or turn on the Web button."
  - "When Qube answers from sources, it still shows them."
- **Saving:** after 500 ms without typing, and on focus-out. Closing Settings never loses text.
- **Buttons:**
  - New: a blank profile, named in a dialog (UD64);
  - Rename;
  - Duplicate;
  - Delete, with a `PrestigeDialog` confirmation.
- **"None"** disables the editor and keeps every profile.
- **The AI & Models reset** keeps the profiles and the active choice, and its dialog says so (UD65).
- **The small-window notes** from §5.7.
- **The sources note** (UD50, UD66), when the instructions speak of sources (UD51's word list): "Qube can only name sources it was given, such as your documents or a web search. Without any, it doesn't name sources."

**Tooltip**, in plain words, covers:
- what instructions do;
- that they don't choose tools or searches (UD5);
- that Qube's rules on sources still apply;
- that the companion has its own notes.

**Also in U4:**
- the settings tour step (`ui/onboarding/tours/settings/ai_models.py`);
- regenerated controls help (`scripts/generate_help_reference.py`);
- labels and tab order for keyboard and screen-reader use.

### 5.12 Help (U5)

U5 is written after U8, so it describes the measured behaviour.

- **A reference article.** Its slug follows UQ2's name. It covers:
  - what instructions are;
  - profiles;
  - what they apply to (§5.5) and what they can't do (UD5);
  - precedence in plain words: Qube's source rules, then your current message, then your instructions, then Qube's defaults;
  - what the "set" chips mean;
  - the size note;
  - that long instructions make every reply start a little later, more so on a computer without a fast graphics card (UD55);
  - privacy (§5.10);
  - what to expect from small models (from U7's results).
- **An FAQ:** "Instructions, skills, memory and preferences: which to use when".
- **Rebuild** the corpus and manifest following `docs/in_app_help_knowledge_base.md`, and add golden queries for the help eval (`scripts/eval_help_golden.py`).

### 5.13 Capabilities and tiers

- **Profiles:** free (UD2). No gate.
- **Skills, built-in and user-written,** and skill chips that stay after send: free.
- **`pro.system_prompt_profiles`** stays registered (UD10). U13 relabels it and uses it to gate folder and chat scope, including pinning a profile or skill to a chat.
- **The organisation layer:**
  - provisioning through managed configuration works in every edition;
  - enforcing it is Team, through `policy.org_profile_enforce` → `team.policy` (UD14, UV38).
- **The private roadmap** is updated by the owner, outside this repository.

### 5.14 Skills (Phase 5)

**The requested approach block** (U18, UD13a).
- Skills the user asks for with `@`, and the `scientific_research` skill that Qube forces when scientific sources are present, leave the auto-detected wrapper. They go into:

  ```
  [REQUESTED APPROACH]
  The user asked you to apply the following approach to this message. Follow it, within Qube's rules on sources, citations and accuracy.
  [<Name>] <body>
  ```

- Its placement was measured (UQ17): the end of the system message, or a section of the last user message just before the question. *Since U18b (UD93):* a section of the last user message, after the user's instructions and the sources and before the question's label, in every layout and on gpt-oss, with this wording. The block was first drafted with `===` lines for the system message.
- **This changes prompts for anyone who uses `@` skills today**, with or without a profile. UD6 doesn't cover it, so U18's gate is its own measurement and the owner's approval.
- Auto-detected skills keep today's wrapper unchanged.

**No silent cuts** (U16, UD13b).
- A skill the user asked for is never cut mid-text.
- If the requested skills don't fit their budget, the lowest-ranked is left out whole.
- The turn records `skills_dropped` with a reason, and the user gets a notice: "Skill "<Name>" was left out: it doesn't fit with this model's context window."
- The same goes for a requested skill left out because three others already run, or because it excludes another skill of this turn (UD27). The reason in the notice then names that limit; U16's brief fixes the wording.
- Auto-detected skills keep today's drop order.

**Continuity for follow-ups** (U19, UD13d).
- After sending, skill chips stay in the composer, next to the file chip that already stays (`core/composer_draft.py:160–164`).
- The user removes a chip with its close button.
- Each message carries its own token, so history, `strip_skill_tokens` and the one-message lifetime are unchanged.
- Pinning a skill or a profile to a chat is per-chat scope (U13, Pro).

**User-written skills** (U10, U11):
- **Store:** the `skills` list in the same file. Each entry has:
  - an id;
  - a name, up to 60 characters, unique among the user's own; an optional description, up to 120 (UD106);
  - a body, at most 1,000 characters (UD99);
  - timestamps.
- **Token:** `@[skill:u.<8 hex digits>]`, the skill's id (UD101). The `u.` prefix keeps user skills apart from built-in ids, now and in future. `strip_skill_tokens` already lowercases ids (`core/composer_skills.py:32–48`).
- **Registry:**
  - `iter_skills()` returns the built-ins plus the user skills, through a `UserSkill` that implements the `Skill` protocol;
  - a new `iter_builtin_skills()` feeds the help generator, so user skills never reach public help (UV23).
- **Activation:** by mention only. `score_signals` returns zero, so a user skill never auto-activates (UD15). It goes into the requested approach block, and belongs to no exclusion group.
- **Budget:** a room of their own, sized from the skills actually asked for (§5.7, UD103), and what gives way on a small window (UD104). U10c.
- **Palette:** user skills appear through the registry (UV21), marked "Yours".
- **Recent tokens:** `composer_recent_tokens.json` drops deleted skills.
- **Deleted skills:** an unknown id is ignored and logged, as today (`_resolve_forced_pairs`, `core/skills/activation.py`); for one of the user's own, the user is told (UD105).
- **Editor:** a "Your skills" dialog opened from the Reasoning skills card. It shares the lint (UD16), and says that one clear approach works better than many small rules (UD100).

**Auto-detection** (UD15):
- It stays off by default and unchanged. U9 is withdrawn.
- The embedding boost is retired (U20): the code path, the setting's getter, and its key in `get_skill_settings` (`core/app_settings.py:688–699`) go. An existing key in `settings.json` is ignored.
- Suggestion chips are a later option, gated on U21.

**Forced skills on deep research** (U12, optional): either pass the requested approach into the synthesis system prompt, within UD18's scope, or tell the user that skills don't apply to `@research` (UQ11).

### 5.15 Layers beyond the user (Phase 6, outline)

**Folder and chat** (U13; Pro):
- **Columns:** nullable `instruction_profile_id` on `sessions` and on `conversation_folders`. A chat can also have pinned skill ids. Added with the migration pattern at `core/database.py:223–233`.
- **Resolution:** the layers stack (UD14), with the narrower winning on conflict.
- **Branches:** a branched chat inherits its source chat's layers and pins.
- **UI:** the chat header menu and the folder context menu.
- **Gate:** `pro.system_prompt_profiles`, relabelled (UD10). Home users keep the global profile and skill chips.

**Organisation** (U22; provisioning free, enforcement Team):
- **Source:** a policy key in the external inference plan's managed configuration (its C21 and CD14 channels).
- **Without Team:** it appears as a profile marked "From your organisation", selectable, and editable only through Duplicate (UQ19).
- **With Team:** `policy.org_profile_enforce` makes it a locked layer above the user's. It always applies, and the user can't edit or remove it.
- **Full design:** at the phase's own kick-off review.

### 5.16 Relation to preferences, memory and the companion

- **Preferences:** the structured fields stay.
  - While a profile is active, inferred values leave the prompt hint (UD17).
  - Explicit Settings values stay. When the units setting and the profile disagree, both reach the model, and nothing tells the user (UV61).
- **Display name:** a free profile can now say "Call me …". UQ4 asks whether the Personalization name field (backend exists, no UI) ships with this plan.
- **Memory:** facts such as "I prefer bullet points" stay background context, used only when retrieval selects them. Help explains that instructions are the reliable place for standing rules.
- **The follow-ups toggle** stays, with its label unchanged. Help explains that a profile which sets follow-ups or format takes over from it.
- **The companion's notes** are unchanged. Labels and help keep the two features apart.

### 5.17 Not in this plan

- **Import, export and sharing of profiles.** Imported text is untrusted and needs a review step. In organisations, the organisation layer (U22) covers distribution.
- **Instructions that change routing** (UD5).
- **Later options**, to be proposed separately:
  - a profile switcher in the chat header (the largest UX gap for named profiles);
  - offering "Add to your instructions?" when the user states a standing preference in chat;
  - a "What Qube sends" preview in Settings (the repository is public, so it reveals nothing secret);
  - suggestion chips for auto-detected skills (UD15, after U21);
  - per-model profiles, variables or templates in instructions, and automatic profile switching.
- **Considered and rejected:**
  - using a model to rewrite or "compile" instructions (latency, a new failure point, and it changes the user's words);
  - checking adherence after the reply and regenerating (it doubles latency);
  - choosing skills by embeddings (unmeasured).

---

## 6. Implementation plan

The roadmap planning review (§12.3) checks this whole section once, before Phase 0. After that:
- each phase starts with its kick-off review (§12.4);
- each stage gets a brief (§12.5) before code, and an As built note when it is done (§12.8), both written under the stage's entry here.

The entries below are starting points for the briefs.

**Roadmap planning review (2026-12-14).**
- **Code reference.** Checked against `389c026`; `main` had not moved.
- **Findings.** UV39–UV44 (§3.3). UV39 changes how U15 carries tags (UD22), so A1 is redesigned rather than checked later.
- **Splits.** U14, U15, U17, U2, U7, U3, U4 and U10 are split into lettered stages, each of size S or M. Stage numbers are unchanged.
- **Contracts.** The interface map is fixed (§12.3), and so is the plan for checking assumptions (§12.7).
- **Next.** Each stage below lists what it touches at `389c026`. The phase's kick-off review turns these entries into briefs (§12.5).

**Release.** Nothing is visible to users before Phase 4. Phases 0–3 can be merged earlier, because they change nothing without a profile (UD6).

### Phase 0 — Groundwork, no change in behaviour (U14, U15)

**Kick-off review (2026-12-15), approved by the owner the same day.**
- **Code reference.** `main` is still at `389c026`, so the line numbers below hold.
- **Findings re-checked against the code.** UV9, UV24–UV27, UV30, UV36, UV39, UV40, UV42 and UV43 hold. UV36 and UV30 get a note. New: UV45–UV49 (§3.4).
- **Assumptions.**
  - A1 holds in a scratch run: the parts of the alignment texts, the follow-ups nudge and the Harmony guidance join to today's text, and so do the reply-shape hints in all 10 combinations.
  - A2 holds, with one change: all 44 kinds of suffix the 69 cases produce have a row in §5.4, but UV46 needs a row of its own (UD26).
- **Decided by the owner (2026-12-15):** UD6 and UD26 are agreed, and UQ23 is settled. No other open question or proposal falls in this phase.
- **Stages.** The split stands: U14a, U14b, U15a, U15b, U15c, in that order. Each is one code commit with its tests, of size S or M.
- **Interfaces.** No name changes. §12.3's map gains U14a's shared case table, and says what `format_source` and the joined parts mean.
- **Branch.** `feat/user-instructions-phase0` is cut from this branch once the review is committed. That is `main` at `389c026` plus this plan's commits, so the plan moves with the code (UD24).
- **Scratch evidence:** `../qube-scratch/instructions/2026-12-15_phase0_kickoff_*`.

**Regression checklist for Phase 0** (§12.5). It applies to every brief below, which add only what is specific to them.
- **Users with no profile, the three layouts and gpt-oss:** U14's golden files, byte for byte.
- **The prompt contract's check:** `HARMONY_FINAL_REPLY_GUIDANCE` keeps its name and text (U15c).
- **The native engine and the external HTTP path:** both send the messages `render_messages` returns. U14a covers both engine modes.
- **Hard rules:** no text is reworded, moved or dropped in this phase.
- **`@` skills, deep research, "Try again", `@help`, `@diagnostics` and voice:** their prompt text is pinned by U14a or U14b, and nothing else about them is touched.
- **Budgets:** no prompt grows, so S10 and S17 are unchanged.
- **Saved data and settings:** none are read or written.
- **Packaged builds:** `core/prompt_tiers.py` is imported statically. `tools/` and `tests/` aren't shipped.
- **Windows CI:** the repo has no `.gitattributes`, so a checkout may turn LF into CRLF. The golden files are written with LF and read as UTF-8 text, which turns CRLF back into LF.
- **Speed:** today `build_prompt_blocks` takes about 1.7 µs and `resolve_reply_shape_policy` about 3.9 µs on the test bed. U15 may add at most 25 µs per turn in all.

**U14. Characterisation tests** (UD6). The gate for every later stage.

- **U14a. Chat prompts** (M).
  - *Touches:*
    - new `tests/test_prompt_characterisation.py`;
    - golden files under `tests/fixtures/prompt_characterisation/chat/`: one plain-text file per case, holding every layout's messages and the Harmony render, so a change reads as a normal diff (synthetic text only);
    - new `tools/regen_prompt_goldens.py`, which rewrites the golden files only when run by hand. The test never writes them.
  - *Pins:*
    - `build_prompt_blocks` (`core/prompt_blocks.py:220–530`), rendered by `render_messages` (`core/prompt_renderers.py:281–291`) in `system_ok`, `short_system` and `flatten_user`;
    - the Harmony render: `render_harmony_single_turn` and `render_harmony_compact_multiturn` (`core/harmony_renderer.py:46–148`), with the policy from `resolve_reply_shape_policy` (`core/reply_shape_policy.py:125–213`) on fixed queries.
  - *Cases:* an explicit, reviewable table rather than a generator. It covers:
    - every branch of the route chain (`core/prompt_blocks.py:278–425`);
    - each flag that adds a suffix;
    - each reply-shape intent (brief, structured, mixed, enumeration, follow-up), with and without the uncertainty hint;
    - each engine mode, and the NVIDIA family;
    - the follow-ups nudge on and off.

    Inputs are fixed: `current_date="2026-01-01"`, and made-up retrieval text, history and hints.
  - *Acceptance:*
    - the test passes at `389c026`;
    - a check using the standard library's `trace` module shows that every line of `build_prompt_blocks`, the three renderers and `merge_harmony_system_content` ran in at least one case (UV42);
    - the golden files' total size is reported. Above 1 MB, the case table is trimmed before committing.
  - **Brief (2026-12-15)**
    - **Goal:** pin every chat prompt Qube renders today, so any later change shows up as a readable diff.
    - **Change and why:** tests, golden files and a regeneration tool; no production change. It implements UD6 and gives UV39 its guard. Golden files rather than assertions, because a byte-for-byte promise needs whole outputs. An explicit case table rather than a generator, so a reviewer can read what is covered.
    - **Touches:**
      - new `tests/prompt_characterisation_cases.py`: the case table and `render_case(case) -> str`. The test, the tool, U2b and U3a import it, so it can't live in the test file;
      - new `tests/test_prompt_characterisation.py`;
      - new `tools/regen_prompt_goldens.py`, run as `python -m tools.regen_prompt_goldens`. It prints a diff, and writes only with `--write`;
      - new `tests/fixtures/prompt_characterisation/chat/<case>.txt`, with sections `system_ok`, `short_system`, `flatten_user` and `harmony`;
      - no interfaces, settings or signals.
    - **Cases:** the review's draft table (69 cases) is the starting point. It reaches every branch of the route chain and every suffix. It needs five additions:
      - `current_date=None` with the module's `date` patched, for the line that reads today's date (`core/prompt_blocks.py:435`);
      - four direct cases of `merge_harmony_system_content`: guidance off, no policy, guidance already present, and no system text.

      Hint texts are literals in the table, not calls to their builders, so the golden files pin only the functions named above.
    - **Leaves alone:** all production code.
    - **Depends on / unblocks:** nothing / every later stage.
    - **Assumptions to check first:** none. The review ran the draft table.
    - **Risks:** golden files regenerated without being read. The tool never writes by default, the test never writes, and §12.6 asks for approval.
    - **Tests:** in `tests/test_prompt_characterisation.py`:
      - `test_chat_prompt_matches_golden`, one subtest per case, with a unified diff on failure;
      - `test_goldens_and_cases_match_one_to_one`: no missing or orphaned files;
      - `test_every_suffix_starts_with_whitespace`, a strict `xfail` for UV45;
      - no §7.6 manual check applies.
    - **Acceptance:**
      - the tests pass on unchanged code, and the `xfail` fails as expected;
      - a one-character change to any suffix, tried by hand, fails at least one case;
      - `trace` reports no missed line in `build_prompt_blocks`, `compose_system_prompt`, the three renderers and `merge_harmony_system_content`;
      - the golden files stay under 1 MB (the draft: 478 KB);
      - the personal-data scan has no hits (the draft: none);
      - the full suite is run once on the new branch first, and its failures are compared with §12.11's list.
    - **Rollback:** revert the commit. Nothing depends on it at run time.
    - **Size:** M.
  - **As built (2026-12-15),** `ef05988`. Tests, golden files and a tool; no production change.
    - **Built:** the four items in the brief. The table has 97 cases: 93 chat turns and four direct calls of `merge_harmony_system_content`. The golden files take 616 KB.
    - **Departures from the brief:**
      - 97 cases instead of 74 (69 and the five additions). The draft lacked follow-ups on turns with nothing to answer from, the third salience hint, compare follow-ups, and both kinds of pattern in one message (UV47). Changing the code automatically, below, then showed eight conditions no case exercised, such as "remember this" on a web route;
      - the follow-ups nudge is on in every case but one, because that is the setting's default. The draft had it mostly off;
      - one test per case (`parametrize`) instead of subtests, so a case can be run by name;
      - the failure message shows each changed line around its first change, not a full diff, because a prompt is one very long line;
      - the tool exits with 1 when something would change and `--write` wasn't given.
    - **Acceptance:**
      - 98 tests pass and the UV45 `xfail` fails as expected. It turns into a failure when the spaces are added by hand, so a fix can't go unnoticed;
      - `trace` reports no missed line in the six functions named;
      - instead of one change by hand, 201 changes to the logic of `build_prompt_blocks` were made automatically (each condition negated or dropped, each append dropped). The golden files notice 189. The other 12 can't change the output: empty fallbacks, conditions an earlier branch already implies, and `web_hit_count`, which no renderer reads;
      - one character was changed in each of 66 text constants. Four go unnoticed: the shared persona rules, which are copied into the personas at import and pinned there, and the three evidence notes of `core/memory_filters.py:621–637`, which belong to the retrieved text and not to prompt assembly;
      - a checkout with CRLF line endings passes;
      - the personal-data scan has two hits, both false: the diff's `+` before a `@pytest.mark` decorator reads as an e-mail address;
      - the full suite gives the baseline's result on all 5,302 existing tests, and the same 4 failures (§12.11).
    - **Changed tests and golden files:** none; all are new.
    - **Scratch evidence:** `../qube-scratch/instructions/2026-12-15_u14a_mutation.py`, and the two suite logs beside it.
- **U14b. The other prompt texts this plan changes** (S).
  - *Pins:*
    - the skills block from `compose_skill_prompt_block` (`core/skills/prompt_compose.py:15–69`), for a forced built-in skill and an auto-detected one, including the truncation path. U16 and U18 change these;
    - `build_deep_research_system_prompt` (`core/knowledge/deep_research_synthesis.py:99–121`), for each coverage and conflict state. U6 changes it;
    - the "User prefs" hint from `PreferencePolicy.compact_prompt_context` (`core/preference_policy.py:74–96`), with inferred and explicit fields. U3a changes it.
  - *Acceptance:* as U14a.
  - **Brief (2026-12-15)**
    - **Goal:** pin the three other prompt texts this plan changes later: the skills block, the deep research system prompt and the "User prefs" hint.
    - **Change and why:** tests only. They are apart from U14a because they change in different stages (U16, U18, U6, U3a), so each stage's diff stays small.
    - **Touches:**
      - new `tests/test_prompt_characterisation_other.py`;
      - new golden files in `tests/fixtures/prompt_characterisation/other/`, for skills and deep research. The hint is one short line, so its expected text sits in the test;
      - `tools/regen_prompt_goldens.py` covers the new folder;
      - no interfaces, settings or signals.
    - **Cases:**
      - skills, through `activate_skills` with an explicit `SkillSettings`, so no setting is read:
        - `scientific_research` forced;
        - the same skill auto-detected ("Review the evidence from this clinical trial study"). Today its block is identical to the forced one, and U18 changes that;
        - three forced skills;
        - one cut at a budget of 300 (UV30);
        - one that vanishes at a budget of 100 (UV49);
      - deep research: adequate, poor and no coverage, with and without conflicts. The six inputs give three distinct prompts;
      - preferences, on the NONE and RAG routes and for a weather question: explicit units; inferred units, name and verbosity; and a long name, which the 120-character limit cuts. That cut needs a name of 52 characters or more, so it is pinned and not treated as a fault.
    - **Leaves alone:** all production code, and the wrapper for auto-detected skills.
    - **Depends on / unblocks:** U14a's tool and layout / U16, U18, U20, U6, U3a.
    - **Assumptions to check first:** none. The review ran every case.
    - **Risks:** pinning a false auto-detection as if it were right. The auto case uses a query that should match.
    - **Tests:** golden comparisons as in U14a, plus two strict `xfail`s that U16 removes: `test_requested_skill_is_never_cut` (UV30) and `test_active_skill_is_in_the_block` (UV49). No §7.6 manual check applies.
    - **Acceptance:** the tests pass on unchanged code, both `xfail`s fail as expected, and the full suite matches the baseline.
    - **Rollback:** revert the commit.
    - **Size:** S.
  - **As built (2026-12-15),** `cbae186`. Tests, golden files and the tool; no production change.
    - **Built:** 18 golden files in `other/` (12 skills turns and six deep research prompts), and the "User prefs" hint's text in the test. The case table is `tests/prompt_characterisation_other_cases.py`, apart from the tests because the regeneration tool reads it too.
    - **Departures from the brief:**
      - seven skills cases were added: no skill matches; a requested skill with sources; a requested and an auto-detected skill together; two auto-detected skills whose scores and priorities disagree; four requested skills; two that exclude each other (UV50); and a budget that drops the last of three;
      - three more tests: which skills each case activates, the exact budget at which a skill is lost, and that the hint ignores whether a value was inferred or explicit, which U3a changes;
      - `golden_path` and `read_golden` take an optional folder. Their defaults are unchanged.
    - **Acceptance:**
      - 41 tests pass. The two `xfail` tests fail as expected, as three results, because UV49's runs on two budgets;
      - `trace` reports no missed line in the deep research and preference functions. In `compose_skill_prompt_block` it reports three, for an unknown skill, an empty snippet, and nothing left after both. No built-in skill can reach them;
      - 87 changes were made automatically to the pinned functions (conditions, numbers and texts). The tests notice 77. The other 10 can't change the prompt text with today's skills: empty fallbacks, the reported character count, and a tie-break between two skills whose names and ids sort the same way;
      - a checkout with CRLF line endings passes, and a renamed golden file is caught;
      - the full suite gives the baseline's result on all 5,302 existing tests, and the same 4 failures (§12.11). The only new results are U14a's 99 and U14b's 44.
    - **Changed tests and golden files:** none of U14a's golden files changed; U14b's are all new.
    - **Scratch evidence:** `../qube-scratch/instructions/2026-12-15_u14b_budget_probe.py`, `2026-12-15_u14b_mutation.py`, and the suite log beside them.

**U15. Prompt tiers** (UD11, UD22). No change in any output: U14 stays byte-identical. There is no suppression yet, so the governed set is always empty.

- **U15a. Tagged parts for Qube's suffixes** (M).
  - *Touches:*
    - new `core/prompt_tiers.py`: `PromptTier`, `Dimension` and `TaggedPart` (§12.3);
    - `PromptBlocks` (`core/prompt_blocks.py:177–193`) gains `suffix_parts`;
    - `build_prompt_blocks` (`:220–530`) builds each suffix from tagged parts;
    - the alignment texts (`:161–175`) and the follow-ups nudge (`core/memory_filters.py:1290–1296`) become adjacent plain constants. Their joined text is today's constant, and the joined names stay defined and exported;
    - `PromptBlocks.skill_guidance` is set (UV9).
  - *Leaves alone:* `system_suffixes`, and every renderer.
  - *Tests:*
    - the pinned tier test: every part has a tier and a unique name, and every suffix's parts join to its text;
    - U14.
  - **Brief (2026-12-15)**
    - **Goal:** give every piece of text `build_prompt_blocks` sends a name, a tier and, when soft, a dimension, without changing a byte.
    - **Change and why:** suffixes are built from tagged parts. It implements UD11's tags the way UD22 says (UV25, UV27, UV39), and sets `skill_guidance` (UV9). Tagging by matching finished text was considered and rejected: it breaks silently when a text is edited.
    - **Touches:**
      - new `core/prompt_tiers.py`, which imports nothing from `core`:
        - `PromptTier(str, Enum)`: `hard`, `request`, `soft`, `auto_skill`;
        - `Dimension(str, Enum)`: `length`, `format`, `follow_ups`;
        - `TaggedPart(name, text, tier=PromptTier.HARD, dimension=None)`, frozen;
      - `core/prompt_blocks.py`:
        - `PromptBlocks.suffix_parts` (`:177–193`);
        - a local helper in `build_prompt_blocks` (`:220–530`) that takes the parts of one suffix and appends them to `suffix_parts` and their joined text to `system_suffixes`. It replaces each `suffixes.append`;
        - `skill_guidance` is set to the block when one is sent, and is empty on "remember this";
        - the alignment texts (`:161–175`) become adjacent constants;
      - `core/memory_filters.py`: the nudge (`:1290–1296`) and, for UD26, the file-search and strict-isolation rules (`:410–418`, `:773–779`) become adjacent plain constants. The joined names stay, and stay in `__all__`.
    - **Part names.** A name is unique within a prompt, and always has the same tier and dimension.

      | Names | Tier |
      |---|---|
      | `route.*`: `cite_must`, `recall_fusion`, `citation_discipline`, `grounding`, `file_search`, `narrative`, `strict_isolation`, `capability`, `help`, `help_canonical`, `multi_source`, `evidence_conflict`, `low_reliability`, `conversation_ref` | hard |
      | `route.file_search_prose`, `route.strict_isolation_prose` (UD26) | soft, format |
      | `empty.*`, one per variant (`:303–362`, `:364–367`, `:385–388`, `:391–411`) | hard |
      | `disclaimer.medical`, `.financial`, `.legal`; `date`; `prefs.apply`, `prefs.hint`; `salience`; `prior_unreliable`; `diagnostics.hint` | hard |
      | `skills.auto` | auto_skill |
      | `reply_shape.untagged`: a caller's plain `reply_shape_hint` | hard, so it is never dropped |
      | `align.anti_leak` | hard |
      | `align.soft_length` | soft, length |
      | `nudge.offer` | soft, follow_ups |
      | `nudge.format` | soft, format |
      | `nudge.rule` | hard |
      | `follow_up.no_sources`, `follow_up.web_empty` | hard |

    - **Leaves alone:** `system_suffixes`, `compose_system_prompt`, every renderer, the personas (they aren't suffixes; UQ18 decides about their tone), and the missing spaces (UV45).
    - **Depends on / unblocks:** U14a, UD26 / U15b, U15c, U2b, U3c, U18 and the external inference plan's C20.
    - **Assumptions to check first:** A1 and A2. The review checked both in scratch; the tests below settle them.
    - **Risks:**
      - a wrong tag changes nothing now, but drops the wrong text in U2b. The pinned table catches an accidental change, and the owner reviews the table here;
      - a caller that builds `PromptBlocks` itself gets an empty `suffix_parts`. Today there is none.
    - **Tests:** new `tests/test_prompt_tiers.py`, over U14a's case table:
      - `test_parts_join_to_each_suffix`, with one tuple per suffix;
      - `test_names_unique_within_a_prompt`;
      - `test_tier_table_is_pinned`: every name's tier and dimension against a literal table, and every name in it is used;
      - `test_only_soft_parts_have_a_dimension`;
      - `test_skill_guidance_is_set`.

      No existing test changes. No §7.6 manual check applies.
    - **Acceptance:** U14a and U14b pass with no golden file changed; the new tests pass; the added time per call is reported (the checklist's limit); the full suite matches the baseline.
    - **Rollback:** revert the commit. U15b and U15c depend on it, so they are reverted first.
    - **Size:** M.
  - **As built (2026-12-15),** `b45d51f`. No prompt changes. The owner reviewed the five soft names and approved them the same day.
    - **Built:** as in the brief: `core/prompt_tiers.py`, `PromptBlocks.suffix_parts`, `PromptBlocks.skill_guidance`, the split texts, and 48 part names.
    - **Details the brief left open:**
      - in a suffix of several parts, each part brings its own leading space. So U2b can drop any of them without running words together or leaving a space behind. A test pins this;
      - the `empty.*` names: `web_off`, `library_off`, `document_missing`, `retrieval_insufficient`, `library_insufficient`, `memory_insufficient`, `library_and_memory_insufficient`, `library`, `web`, `web_composer`, `legal`, `finance`, `help` and `no_sources`;
      - the file-search and strict-isolation rules share one constant for their last sentence, `NATURAL_PROSE_PART`. Each prompt part still has its own name;
      - the alignment and nudge parts are built once, at import. The others are built per turn.
    - **Departures from the brief:** two more tests: any part of a mixed suffix can be left out, and the joined constants keep their names and text. `core/prompt_blocks.py` no longer imports the three joined constants it now sends in parts; nothing imported them from there.
    - **Acceptance:**
      - no golden file changed, and no existing test changed. The 191 new tests pass;
      - beyond the golden files, the builder at `01038cd` and the new one were compared on 120,000 random inputs covering every parameter: no difference in any field except `skill_guidance`, which is now set. A tenth were also rendered in the three layouts. All 48 names appeared, each with one tag;
      - eight deliberate mistakes were tried: wrong tier, wrong dimension, duplicate name, renamed part, lost parts, `skill_guidance` unset, and two misplaced spaces. The tier tests catch all eight. The golden files can't see the six that leave the text alone;
      - added time: 1.4 µs per call on a plain chat turn, and 5.5 µs on a file search with strict isolation. The limit is 25 µs for all of U15;
      - the full suite gives the baseline's result on all 5,302 tests it held, and the same 4 failures (§12.11). The only new results since U14b are the 191.
    - **For U2b:** a file search in strict isolation sends the prose sentence twice, as today. Both parts are format, so both leave together.
    - **Scratch evidence:** `../qube-scratch/instructions/2026-12-15_u15a_differential.py` and the suite log beside it.
- **U15b. Reply-shape parts and the format source** (M).
  - *Touches:*
    - `core/chat_format_mode.py`:
      - a new `resolve_chat_format_mode_with_source()`, returning the mode and its source;
      - `resolve_chat_format_mode` keeps its signature and calls it;
      - the pattern list is split as UD25 decides, with its order kept, so the mode is unchanged;
    - `ReplyShapePolicy` (`core/reply_shape_policy.py:75–92`) gains `format_source` and `hint_parts`. They have defaults, so today's constructors keep working;
    - `_base_system_hint` (`:106–122`) builds the parts;
    - `build_prompt_blocks` gains `reply_shape_parts`, which it uses instead of `reply_shape_hint` when given;
    - the worker passes `turn_ctx.reply_shape.hint_parts` (`workers/llm_worker.py:5289`).
  - *Tests:*
    - `tests/test_reply_shape_policy.py`;
    - `tests/test_chat_format_mode.py`, with the source for each pattern;
    - U14.
  - **Brief (2026-12-15)**
    - **Goal:** record whether a reply-shape hint comes from the user's message or from Qube's guess, and carry that as tags into the prompt.
    - **Change and why:** implements UD25 and answers UV26, UV40 and UV47. A new function beside the old one, rather than a changed return type, keeps the existing callers and tests as they are.
    - **Touches:**
      - `core/chat_format_mode.py`:
        - `ChatFormatSource`, a `Literal` with the five values of §12.3's map;
        - `_STRUCTURED_PATTERNS` (`:14–35`) is split into `_EXPLICIT_STRUCTURE_PATTERNS` (8) and `_TOPIC_STRUCTURE_PATTERNS` (10). Any match gives "structured", so order doesn't affect the mode;
        - `resolve_chat_format_mode_with_source()` checks, in order: explicit, topic, route, lookup, default. So a message that matches both lists is an explicit request (UV47);
        - `resolve_chat_format_mode` (`:58–92`) returns its first value;
      - `core/reply_shape_policy.py`:
        - `ReplyShapePolicy` (`:74–92`) gains `format_source="default"` and `hint_parts=()`, as its last fields;
        - `format_source` says what decided `format_intent`: `query_explicit` for an enumeration and for a compare or expand follow-up, otherwise the mode's source;
        - `_base_system_hint` (`:106–122`) builds the parts, and the hint is their joined text, stripped as today;
      - `core/prompt_blocks.py`: `build_prompt_blocks(reply_shape_parts=())`. When given, they replace `reply_shape_hint`. They join to one space plus the stripped hint, which is today's suffix;
      - `workers/llm_worker.py:5289`: one added line passes `reply_shape_parts=turn_ctx.reply_shape.hint_parts`. The hint is still passed.
    - **Part names:** `reply_shape.enumeration` and `reply_shape.structured_request` (request); `reply_shape.structured_default` (soft, format); `reply_shape.brief` (soft, length); `reply_shape.follow_up` and `reply_shape.uncertainty` (hard). The structured hint is a request only when `format_source` is `query_explicit`.
    - **Leaves alone:** the mode, the intent, every hint's text, `trace_fields` (U3c decides about telemetry), generation risk and sampling.
    - **Depends on / unblocks:** U15a, UD25 / U2b, U3a.
    - **Assumptions to check first:** none beyond A1.
    - **Risks:**
      - a changed mode would also change generation risk and the Harmony guidance. The mode tests and U14a guard it;
      - the worker's wiring has no test (UV48). The check below covers it.
    - **Tests:**
      - `tests/test_chat_format_mode.py`: every pattern gives its source; messages matching both lists give `query_explicit`; route, lookup, default and an empty query;
      - `tests/test_reply_shape_policy.py`: the parts and tiers for each intent, with and without the uncertainty hint; `format_source` for enumerations and follow-ups;
      - `tests/test_prompt_tiers.py`: the pinned table gains the new names, and passing the parts gives the same prompt as passing the hint, for every U14a case;
      - the worker check: the S64 harness with `--stub`, before and after, over its whole request set. It needs no model and no network.
    - **Acceptance:** no golden file changes; the harness's recorded messages, temperature, token limit and sampling are identical before and after on every request; every existing test passes unchanged; the full suite matches the baseline.
    - **Rollback:** revert the commit. U15c doesn't depend on it.
    - **Size:** M.
  - **As built (2026-12-15),** `32aff79`. No prompt changes.
    - **Built:** as in the brief. `_base_system_hint` became `_hint_parts`, because it now returns the parts. Nothing else called it.
    - **Departures from the brief:**
      - U14a's `build_case` now passes the parts beside the hint, as the worker does, so the golden files cover the new path. `build_case(case, tagged_reply_shape=False)` gives the plain-hint caller;
      - the worker check has 18 extra turns. The harness's own 30 have no topic word, no comparison, no follow-up and no removed earlier reply.
    - **Worth knowing for U2b:** on an anaphoric, elliptic or tips follow-up, `format_source` is still the mode's source, as the brief says. Its only hint is hard, so nothing depends on it there. "How do they compare to peppers?" after a turn about tomatoes is such a follow-up: the pronoun decides, and the comparison adds no request hint. That is today's behaviour.
    - **Acceptance:**
      - no golden file changed, and no existing test's expectation changed;
      - **worker turns:** 48 real `LLMWorker` turns with a stub engine, recorded before the first change and after the last. All 28 recorded fields are identical, including the messages, temperature, token limit, sampling and suffixes. Two runs before the change were identical too, so the check is repeatable. Every turn with a hint now carries its tag;
      - the old and new policy and builder were compared on 57,672 generated turns (4,806 messages mixing every pattern, ten routes and every follow-up kind): no difference in the mode, the policy's existing fields, the trace, the Harmony guidance or the prompt;
      - eleven deliberate mistakes were tried in the sources, tags and wiring of the three `core` modules. The tests catch all eleven;
      - `resolve_reply_shape_policy` takes at most about 1 µs longer;
      - nothing serialises the whole policy. `trace_fields` is unchanged;
      - the full suite gives the baseline's result on all 5,302 tests it held, and the same 4 failures (§12.11). The only new results since U15a are this stage's 103.
    - **Still untested in the suite:** the worker's one new line (UV48). The worker check covers it; Phase 3's kick-off decides on a committed test.
    - **Scratch evidence:** `../qube-scratch/instructions/2026-12-15_u15b_turns.py` with its `before` and `after` files, `2026-12-15_u15b_differential.py`, and the suite log beside them.
- **U15c. Harmony guidance parts** (S).
  - *Touches:*
    - in `core/harmony_reply_guidance.py:12–31`, each guidance text becomes tagged parts whose joined text is today's constant. The constants' names stay;
    - a new `harmony_reply_guidance_parts(policy)`, beside `harmony_reply_guidance_for_policy`.
  - *Tests:*
    - `tests/test_harmony_reply_guidance.py`, `tests/test_s64_reply_length.py` and `tests/test_llm_execution_contract.py`, unchanged;
    - U14.
  - **Brief (2026-12-15)**
    - **Goal:** tag the guidance gpt-oss reads last, so that U2b can drop its format part and keep its anti-leak rule.
    - **Change and why:** implements UD11 for UV24. The parts become the source and the constants their joined text, so the two can't drift apart.
    - **Touches:** `core/harmony_reply_guidance.py` only:
      - the four constants (`:12–31`) are built from tagged parts and keep their names and text;
      - new `harmony_reply_guidance_parts(policy) -> tuple[TaggedPart, ...]`;
      - `harmony_reply_guidance_for_policy` (`:42–46`) returns the parts' joined text.
    - **Part names:** `harmony.structure`, `harmony.brief_format` and `harmony.mixed` (soft, format); `harmony.brief_length` (soft, length); `harmony.enumeration` (request); `harmony.rule` (hard).
    - **Leaves alone:** `merge_harmony_system_content`, including its "already present" check; both Harmony renderers; stops; and the prompt contract's check, which U2b changes (UV43).
    - **Depends on / unblocks:** U15a / U2b.
    - **Assumptions to check first:** none beyond A1, checked in scratch.
    - **Risks:** existing tests compare the constants with themselves, so they wouldn't notice a changed text. U14a's Harmony sections do: the draft table renders all four texts.
    - **Tests:** `tests/test_prompt_tiers.py` gains the Harmony names, and checks that the parts join to the text sent for each mode and for enumerations. The three test files above pass unchanged.
    - **Acceptance:** no golden file changes; no existing test changes; the full suite matches the baseline. No gpt-oss run is needed, because the rendered prompt is identical.
    - **Rollback:** revert the commit.
    - **Size:** S.
  - **As built (2026-12-15),** `9bea1c9`. No prompt changes.
    - **Built:** as in the brief. `harmony_reply_guidance_for_mode` also returns its parts' joined text, so there is one mapping from mode to guidance.
    - **Departures from the brief:** none.
    - **For U2b:**
      - the first part of each guidance has no leading space, because the guidance starts a paragraph of its own. After dropping a first part, strip the joined text;
      - `harmony.structure` is soft even when the user asked for structure ("Compare clay and loam"), as §5.4's table says. The request itself travels in `reply_shape.structured_request`, which is never dropped.
    - **Found:** UV51, two opposite format instructions on some expand follow-ups. It is today's behaviour, and is left as it is (UQ24).
    - **Acceptance:**
      - no golden file changed, and no existing test changed;
      - the old and new module were compared on 34,816 inputs, through the merge and both Harmony renderers, with every follow-up kind and with the guidance already present: no difference. The four constants are identical;
      - seven deliberate mistakes were tried: three wrong tags, a missing space, a duplicate name, a wrong mode and a lost part. The tier tests and golden files catch all seven. The three test files named in the brief catch two, as it warned;
      - the merge takes about 0.3 µs longer. All of U15 together, measured against `cbae186`, adds 3.0 to 8.5 µs per turn, against a limit of 25;
      - no gpt-oss run was made, because the rendered prompt is identical;
      - the full suite gives the baseline's result on all 5,302 tests it held, and the same 4 failures (§12.11). The only new results since U15b are this stage's 93.
    - **Scratch evidence:** `../qube-scratch/instructions/2026-12-15_u15c_differential.py`, `2026-12-15_u15_timing.py`, and the suite log beside them.

**Phase 0 gate:** U14 passes on the result. Nothing users see has changed.
- **Met on 2026-12-15:** no golden file changed after U14a and U14b wrote them, and the full suite matches the baseline on every test it held.

### Phase 1 — Core, inert without a profile (U1, U17, U2)

**Kick-off review (2026-12-15, §12.4).** Read-only, against `bccd29a`. Approved by the owner the same day, with every recommendation in item 3.

1. **References.** Since `389c026`, `main` gained Phase 0 and a website change (#119). The briefs below use today's line numbers.
2. **Findings.** Of the files this phase's UV rows cite, only those Phase 0 changed could have moved.
   - UV2, UV3, UV4, UV24, UV25, UV32, UV36, UV39, UV43, UV44 and UV46 were re-read and hold. UV16, UV18, UV33 and UV34 cite files that haven't changed.
   - New: UV52–UV57 (§3.5).
   - The style words left in hard text were listed over U14's cases. They are the citation rules, the short texts for turns with no source, and the retrieval personas' tone (UQ18). Nothing new needs a tag.
3. **Decisions, all agreed on 2026-12-15.**
   - **UD5** (instructions never change routing, tools or retrieval).
   - **UD7** (a file of its own, included in backups), with the rules for damaged files in U1's brief.
   - **UD16** (the lint), comparing only units for now (UV56). The units check was dropped later (UV61).
   - **UD28** (clean the text when rendering, not when saving). It changed §5.2 and §5.3.
   - **UD29** (each layout adds its own frame). It changed §5.3, §5.6 and the interface map.
   - **UD30** (a sentence-level detector, judged on held-out texts). It changed §5.4 and U17a's fixture.
   - **UQ25** (instructions in other languages): English only for now. U7 measures it and U8 decides.
   - UQ16 and UQ20 stay with U8. Until then, gpt-oss gets nothing in place of a dropped part, and the block goes before `[ASSISTANT INSTRUCTIONS]`.
4. **Assumptions.** A4 was probed (UV54), and U17a measures it. No other assumption is due in this phase.
5. **Split.** No stage needs another split. The order becomes U1, U17a, U17b, U2a, **U2c, U2b**: with U2c first, U2b's invariants cover all three layouts at once.
6. **Interfaces** (§12.3's map is updated):
   - `render_instructions_text(layers) -> str` replaces `render_instructions_block`, and returns the text without its frame. `frame_for_system(text)` and `frame_for_user_message(text)` add it (UD29);
   - new `split_governed(parts, governed) -> (kept, dropped)` in `core/prompt_tiers.py`, used by the system text and the gpt-oss guidance, so both follow one rule;
   - `LintContext(units)` only. The other fields come when Settings has controls for them. (Dropped later, with the units check: UV61.)
   - `core/user_instructions/` joins the "must not import the router" test in U1, not U3.
7. **Prototype.** A scratch version of U2a–U2c ran over U14's 93 chat turns, with each of the 8 combinations of dimensions.
   - Every invariant of §7.2 that applies to prompt text held: the hard and request parts were unchanged, and nothing was dropped on a dimension that wasn't governed.
   - The frame and introduction add 370 characters, or 334 in `flatten_user`, plus the body. With all three dimensions governed, the dropped hints save 39 to 724 characters (median 338).
   - No turn is left without a suffix.

**U1. The store** (M).
- *Touches:*
  - new `core/user_instructions/__init__.py`, `types.py` and `store.py` (§5.2), following `UserProfileStore` (`core/user_profile.py`);
  - `instruction_profiles.json` added to `ESSENTIAL_ROOT_FILES` (`core/state_backup/paths.py:26–36`).
- *Risks:* the packaged build collects the new package only through static imports (`qube.spec:95–123`). Import it statically, or add a hidden import.
- *Tests:*
  - create, rename, duplicate, delete and set active;
  - normalisation and the limits;
  - the corrupt-file path, a missing file, and a dangling active id;
  - an atomic write: no partial file after a simulated failure;
  - `skills` kept untouched through a write;
  - backup inclusion (`tests/test_state_backup.py`).
- *Acceptance:* all new tests pass, and the full suite matches the baseline.
- **Brief (2026-12-15)**
  - **Goal:** a store that keeps profiles safely, and that nothing uses yet.
  - **Change and why:** a new package and one new line in the backup list. It implements UD4, UD7 and UD28's saving rules, and addresses UV16 and UV33. A file of its own, not `settings.json`, because it is the user's writing: a Settings reset must not touch it (UV18).
  - **Touches:**
    - new `core/user_instructions/__init__.py`, which stays empty of imports;
    - new `core/user_instructions/types.py`: frozen `InstructionProfile` and `ActiveInstructions`, and the limits;
    - new `core/user_instructions/store.py`: `InstructionStore(path=None)` and `get_instruction_store()`, with §5.2's methods. The path is worked out on first use, not at import;
    - `ESSENTIAL_ROOT_FILES` (`core/state_backup/paths.py:26–36`);
    - `tests/test_skills_router_non_regression.py`: the import check also covers the new package.
  - **Rules the design left open:**
    - *Order of a write:* build the new state, write it to a temporary file, flush it to disk, `os.replace`, and only then change the state in memory. If the write fails, the store raises and its state is unchanged, so the editor still holds the text and can say so.
    - *A file that isn't valid JSON* is moved aside, as in §5.2. *A file with some unusable entries* is copied aside first, and its usable entries load.
    - *A file that can't be read* (a lock, or permissions) is not damage: it is left in place, and the store refuses to write until it has loaded.
    - *A file from a newer Qube* (a higher `schema_version`) loads what it can, and the store refuses to write, so an older Qube can't lose data.
    - *Unknown keys* are kept on write, like `skills`.
    - *Text over the limit* is kept on load, never cut. Only saving checks the limit, because U8 may change it.
    - A read-only `load_problem` says which of these happened. U4a shows the notice.
  - **Leaves alone:** `user_profile.json` and its Windows path (UV16); prompts; the worker; Settings; help.
  - **Depends on / unblocks:** UD7 and UD28 / U2a, U3a, U4a, U10a.
  - **Assumptions to check first:** none.
  - **Risks:**
    - *Losing the user's text:* the rules above, each with a test.
    - *Windows:* `os.replace` fails while another program holds the file. That is a failed write, so it raises and nothing is lost. CI runs the tests on Windows.
    - *A restore while Qube runs:* Qube then asks to quit, but the user can decline. A later save would replace the restored file, as happens with other stores today. Nothing writes to this one before Phase 4. U4a must save pending text before a restore starts, and write nothing after it.
    - *An older Qube* ignores the file, and leaves it out of its own backups.
    - *Packaged builds:* nothing imports the store until U3a, which imports it statically.
    - *Not affected:* the layouts, gpt-oss, both engines, hard rules, `@` skills, deep research, voice, budgets and speed. Nothing calls the store.
  - **Tests:** new `tests/test_user_instructions_store.py`:
    - each method, the limits, names that differ only in case, and a duplicate's name at the 60-character limit;
    - a round trip of multi-line, non-English and emoji text;
    - a missing, invalid, partly invalid, unreadable and newer file, each checked for what is left on disk;
    - a failure before and during `os.replace`: the old file is intact, the state in memory is unchanged, and no temporary file is left;
    - `skills` and unknown keys kept; a dangling active id;
    - 8 threads writing at once: the file is always valid, and no profile is lost.

    In `tests/test_state_backup.py`: an export and restore that carries the file, and a restore of an older backup, which leaves the current file alone.
  - **Acceptance:** all new tests pass; U14 is unchanged; the full suite gives the baseline's result on all 5,832 tests (§12.11); a search shows that no app module imports the package.
  - **Rollback:** revert the commit. No user has the file yet.
  - **Size:** M.
- **As built (2026-12-15, `7daa398`)**
  - **Result:** as in the brief. Nothing in the app imports the package, so nothing users see has changed.
  - **Names later stages use:**
    - `InstructionStore` has `path`, `load_problem`, `active_profile_id`, `list_profiles`, `active_instructions`, and the seven changes of §5.2. `active_instructions()` is None when the active profile's text is blank;
    - `LoadProblem`: `damaged`, `partly_damaged`, `unreadable` or `newer`. It goes back to None after the next successful write;
    - a change raises `InvalidProfileError` (its `code` is `name_empty`, `name_too_long`, `name_taken`, `body_too_long` or `too_many_profiles`), `StoreWriteError`, or `KeyError` for an unknown id;
    - the limits are `MAX_BODY_CHARS`, `MAX_NAME_CHARS` and `MAX_PROFILES` in `types.py`.
  - **Choices made while building:**
    - a partly damaged file is copied aside just before the first write, not when it is read. Otherwise every start of Qube would add a copy;
    - a damaged file that can't be moved aside counts as unreadable, so it is never overwritten;
    - saving unchanged text writes nothing;
    - half of a surrogate pair is removed on save, because no prompt can carry it.
  - **For U4a:**
    - saving trims trailing spaces, so the editor must not reload the text while the user types;
    - the limit counts characters after tidying. Qt counts an emoji as two;
    - the store refuses every write after `unreadable` and `newer`, so the editor should be read-only then.
  - **Acceptance:**
    - 44 new tests for the store, two for backups and one for the import check, all passing;
    - 30 deliberate mistakes were tried in a copy of the store, one at a time: the tests catch all 30;
    - no existing test changed its result. The router import check was split so that it covers both packages;
    - the full suite gives the baseline's result on all 5,832 tests it held, with the same 4 failures (§12.11). U14's golden files are unchanged;
    - speed, with 50 full profiles: 5 µs to read the active text, 0.3 ms for the first load, 1.5 ms for a save;
    - not run on Windows yet. CI does that when the phase's PR is opened.
  - **Scratch evidence:** `../qube-scratch/instructions/2026-12-15_u1_mutation.py`, and the suite log beside it.

**U17. The detector and the lint** (§5.4, UD16). Both are pure functions.

- **U17a. The detector** (M). **Closed on 2026-12-15 without a detector** (UV59, UD31); its labelled texts stay.
  - *Touches:*
    - new `core/user_instructions/governs.py`: `governed_dimensions(body)`;
    - at least 160 made-up profiles, labelled by hand, in `tests/fixtures/instructions/profiles.json` (UD30).
  - *Acceptance:* precision is 95% or more per dimension (A4). Recall is reported; it doesn't gate.
  - **Brief (2026-12-15)**
    - **Goal:** a pure function that says which of the three dimensions a text governs, with its accuracy measured on texts it wasn't tuned on.
    - **Change and why:** it implements §5.4's detector as UD30 changes it. Plain word lists are simpler but fail (UV54). A model call was not considered: the detector must be instant, give the same answer every time, and work with no model loaded.
    - **Touches:**
      - new `core/user_instructions/governs.py`: `governed_dimensions(body) -> frozenset[Dimension]`, importing `Dimension` from `core/prompt_tiers.py`. Its last results are cached by text;
      - new `tests/fixtures/instructions/profiles.json`: at least 160 made-up profiles, each with its labels, its half (tuning or held out), and its expected lint codes;
      - new `tests/test_user_instructions_governs.py`.
    - **Order of work:** write and label the texts; then write the patterns against the tuning half only; then run the held-out half. If it fails the gate, stop and report. Patterns changed after that need new held-out texts, because the old ones no longer measure anything. The scratch probe's 100 texts may go into the tuning half only.
    - **Leaves alone:** prompts (nothing calls it until U3a); the skills' own matching.
    - **Depends on / unblocks:** UD30 / U17b, U2b, U3a, U4b, U11.
    - **Assumptions to check first:** A4; the stage is its check.
    - **Risks:**
      - *The same author writes texts and patterns.* The held-out half reduces this but doesn't remove it. The owner reads the fixture and its labels before the patterns are written, and may add texts.
      - *A wrong detection* drops a soft hint the user didn't mean to replace. The cost is small, and U4b shows the result.
      - *Other languages* are found rarely (UV55). A few are in the fixture and reported apart, outside the gate.
      - *Speed:* the probe took about 0.5 ms for 2,000 characters. With the cache, that is once per edit, and never without a profile.
      - *Slow patterns:* a test runs 2,000-character texts of repeated words and punctuation, to catch a pattern that takes far longer on some input.
    - **Tests:** the gate on the held-out half, with every mistake listed by text; each phrase family; empty and non-English text; the same answer whatever the letter case, line ends or list marks.
    - **Acceptance:** precision of 95% or more per dimension on the held-out half, and at least 40 detections per dimension across the fixture. Recall is reported per half. A 2,000-character text takes under 2 ms uncached. U14 is unchanged, and the full suite matches the baseline.
    - **Rollback:** revert the commit.
    - **Size:** M.
  - **As built (2026-12-15)**
    - In the repo: `tests/fixtures/instructions/profiles.json` (687 texts) and `tests/test_user_instructions_fixture.py`, which checks its form. No production code.
    - **First version:** tuned on 172 texts, then run once on 177. It missed the gate for format by one text (UV58).
    - **Second version:** tuned on all 349 and on about 530 more sentences, then locked. One agent wrote and labelled 324 new texts without seeing the patterns, and a second one labelled them without seeing those labels. They differed on one text, which the owner settled. Both are models of the same family, so they may share blind spots. One run: it failed for length and follow-ups, and found about half of the instructions (UV59).
    - **Speed, second version:** 0.4 ms for 2,000 characters of typical instructions, 1.9 ms when nothing is found, and up to 6 ms on repeated words.
    - **Kept outside the repo**, for U7: `../qube-scratch/instructions/u17a_detector/` (the locked code, sha256 `7f20b13c…`, and its tests), with the runs and the agents' rules beside it.
    - **Seen by the author of the patterns:** the failed run printed the start (130 to 400 characters) of 101 held-out texts, and one more was discussed with the owner, so 102 of the 300 aren't unseen any more. Nothing may be tuned on them. U17b's run scored all 300 for the lint as well.
- **U17b. The lint** (S).
  - *Touches:* new `core/user_instructions/lint.py`: `LintNotice` and `lint(body)`.
  - *Tests:* the labelled profiles' expected notices.
  - **Brief (2026-12-15)**
    - **Goal:** a pure function that lists requests in a text that Qube won't follow.
    - **Change and why:** it implements UD16's logic. It reads a text sentence by sentence, with a splitter of its own (U17a's went with the detector). Patterns will miss some phrasings here too (UV59). That costs little: a missed notice changes nothing in the prompt.
    - **Touches** (the As built note says what changed)**:** new `core/user_instructions/lint.py`, with `LintContext(units)`, `LintNotice(code, message)` and `lint(body, ctx) -> tuple[LintNotice, ...]`; new `tests/test_user_instructions_lint.py`; the same fixture.
    - **Order of work:** write the patterns against the tuning group only, lock them, then run the held-out group once. If it fails, stop and report.
    - **Codes:** `asks_for_web`, `asks_for_files`, `against_sources`, `against_uncertainty`, `against_disclaimers` and `units_differ`. At most one notice per code, in a fixed order. The messages are drafts: Phase 4's kick-off settles the wording.
    - **Leaves alone:** saving, which a notice never blocks; Settings; routing (UD5).
    - **Depends on / unblocks:** UD16 and U17a's fixture / U4b, U11.
    - **Assumptions to check first:** none.
    - **Risks:** users see a false notice directly, so it costs more than a false detection. "Prefer peer-reviewed sources" and "I run a web shop" must give none, and the fixture holds such texts for each code. Nothing calls the function before U4b.
    - **Tests:** the expected codes for every profile in the fixture; units with each Settings value, and unset; texts that both agree and conflict.
    - **Acceptance:** no false notice in the held-out half. Recall is reported. U14 is unchanged, and the full suite matches the baseline.
    - **Rollback:** revert the commit.
    - **Size:** S.
  - **As built (2026-12-15)**
    - `core/user_instructions/lint.py`: `LintNotice(code, message)` and `lint(body) -> tuple[LintNotice, ...]`, with five codes in a fixed order. Nothing calls it until U4b.
    - **No `LintContext` and no `units_differ`.** The units check gave a false notice on the held-out texts (UV60). It was rewritten, gave two more on 110 new texts by an independent author (UV61), and was dropped, as the owner had agreed for that case.
    - **Held-out run of the five codes:** no false notice in 300 texts; 26 of 67 requests found. Their patterns haven't changed since. On the 110 unit texts they gave two notices, both right.
    - **What it misses:** six requests in ten, above all those against disclaimers (2 of 14 found), and everything that isn't in English.
    - **The messages are drafts.** They use `@internet`, the name the app shows. Typing `@web` finds the same tool (`core/composer_mention_search.py:48`).
    - **Tests:** `tests/test_user_instructions_lint.py`, 89 tests. The gate runs on all 687 texts. 27 deliberate mistakes are each caught; four of them only after a sentence was added.
    - **Speed:** about 1.5 ms for 2,000 characters, and under 3 ms on repeated words.
    - **Kept outside the repo:** the units check with its tests (`u17b_units_check/`) and the 110 labelled texts (`u17b_units/`), in `../qube-scratch/instructions/`, with the runs and their checksums beside them.

**U2. The block, suppression and layouts.**

- **U2a. The block** (M).
  - *Touches:*
    - new `core/user_instructions/prompt.py`: `render_instructions_text(layers)` and the two frames (UD29); `InstructionLayer` goes in `types.py`;
    - `PromptBlocks.user_instructions`, and `build_prompt_blocks(user_instructions=)`;
    - `compose_system_prompt` (`core/prompt_blocks.py:533–538`), and so `render_system_ok_messages` (`core/prompt_renderers.py:233–248`).
  - *Tests:*
    - placement on the `system_ok` paths of §5.5;
    - the separators, marker escaping and layer sub-headings;
    - U14 unchanged with an empty block.
  - **Brief (2026-12-15)**
    - **Goal:** render the instructions and place them in the main system message, with nothing added when there are none.
    - **Change and why:** it implements §5.3's placement A, UD28 and UD29, and addresses UV2, UV36, UV52 and UV53. The text has its own field, because the persona is replaced on several paths (UV2).
    - **Touches:**
      - `core/user_instructions/types.py`: frozen `InstructionLayer(kind, body, source_id)`;
      - new `core/user_instructions/prompt.py`: `render_instructions_text(layers)`, `frame_for_system(text)` and `frame_for_user_message(text)`;
      - `core/prompt_blocks.py`: `PromptBlocks.user_instructions` (`:207`), `build_prompt_blocks(user_instructions="")` (`:251`), and `compose_system_prompt` (`:580`). With text, the result is the persona, a blank line, the block, a blank line, and the suffixes with their leading space removed.
    - **Leaves alone:** `short_system` and `flatten_user`, which U2c adds; the worker, which passes nothing until U3a; every suffix and persona. The introduction is §5.3's wording until U7 tunes it.
    - **Depends on / unblocks:** U1, UD28 and UD29 / U2c, U2b, U3a, U6, U13, U22.
    - **Assumptions to check first:** none.
    - **Risks:**
      - *No profile:* the old code path runs unchanged; U14 proves it.
      - *gpt-oss:* it reads the same system message. The test checks the block in both Harmony renders.
      - *Markers:* the list covers every family run in UV52, and gpt-oss and Llama 3. A test checks that ordinary text (code, HTML, `a < b`, the user's own `=== Tone ===` heading) isn't changed.
      - *"Remember this" and turns with no source:* the block follows the persona in use, and their rules come after it.
      - *Import loops:* `prompt.py` imports only `types.py`. It also makes the packaged build collect the package.
      - *External server, deep research, voice, "Try again", `@help`, `@diagnostics`, budgets:* no change, because nothing passes text yet.
    - **Tests:** new `tests/test_user_instructions_prompt.py`:
      - placement and blank lines on every U14 turn, with all other text unchanged and in order;
      - an empty, blank or missing layer gives `""`;
      - each marker family, the block's own markers, and text that must stay as it is;
      - the layers' order and sub-headings, and none when only the user's layer exists.
    - **Acceptance:** U14 is unchanged; the new tests pass; the full suite matches the baseline; building a prompt with no profile takes no measurable extra time (under 1 µs).
    - **Rollback:** revert the commit, after U2c and U2b if they are in.
    - **Size:** M.
  - **As built (2026-12-15)**
    - `core/user_instructions/prompt.py`: `render_instructions_text(layers)`, `frame_for_system(text)` and `frame_for_user_message(text)`. `InstructionLayer(kind, body, source_id="")` is in `types.py`.
    - `core/prompt_blocks.py`: `PromptBlocks.user_instructions`, `build_prompt_blocks(user_instructions="")`, and the block in `compose_system_prompt`. Nothing passes text yet, so no prompt changes.
    - **Wider than the brief:** the markers are matched by shape, and checked against every special token of six tokenizers, gpt-oss included (UV62).
    - **The frame can't be imitated:** a line of the body that equals either `===` line, or `[USER INSTRUCTIONS]`, loses its signs, in any letter case and with any spacing.
    - **Layers** are ready for Phase 6: fixed order, a heading each, and the sentence on conflicts when there are two or more. The introduction still says "The user wrote these", which isn't true of an organisation's text; U22 has to word that.
    - **Tests:** `tests/test_user_instructions_prompt.py`, 457 tests, most of them on every U14 turn. 30 deliberate mistakes are each caught. U14 is unchanged.
    - **Speed:** 0.2 µs to compose the system text with no profile, as before. 40 µs to render 2,000 characters, and 100 µs at worst.
    - **For U2c:** in `flatten_user`, a body line that equals another section's label, such as `[USER QUESTION]`, isn't changed. Decide there whether to treat it like the frame. *Done in U2c.*
- **U2b. Suppression** (M).
  - *Touches:*
    - `build_prompt_blocks(governed_dimensions=)` drops soft parts on governed dimensions. It drops a suffix when none of its parts remain, and records the dropped parts' names in `PromptBlocks.dropped_soft`;
    - `ReplyShapePolicy.governed_dimensions`;
    - `harmony_reply_guidance_for_policy` and `merge_harmony_system_content` (`core/harmony_reply_guidance.py:42–69`) send only the remaining parts (UQ16);
    - the prompt contract's check looks for each part (UV43).
  - *Tests:*
    - the invariants (§7.2), over U14's case table, with every subset of the three dimensions;
    - U14 unchanged with an empty set.
  - **Brief (2026-12-15)**
    - **Goal:** leave out a soft hint when the user's instructions cover its dimension, in the system text and in the gpt-oss guidance.
    - **Change and why:** it implements UD3 and UD11, and addresses UV4, UV24 and UV43. The tags are in place since U15, so the change is one filter used twice.
    - **Touches:**
      - `core/prompt_tiers.py`: `split_governed(parts, governed)`;
      - `core/prompt_blocks.py`: `build_prompt_blocks(governed_dimensions=frozenset())`, the filter in `add_suffix` (`:311`), and `PromptBlocks.dropped_soft`;
      - `core/reply_shape_policy.py`: `ReplyShapePolicy.governed_dimensions` (`:80`), empty by default and not in `trace_fields`;
      - `core/harmony_reply_guidance.py`: `harmony_reply_guidance_for_policy` (`:82`) leaves out governed parts and strips the result. `merge_harmony_system_content` (`:87`) adds nothing when no part is left. `harmony_reply_guidance_parts` still returns every part;
      - `core/llm_execution_contract.py:130`: the check looks for each part of every gpt-oss guidance. Today it looks only for the full structured one, so the brief, mixed and enumeration texts would go unseen.
    - **Leaves alone:** request and hard parts; auto-detected skills; the reply-shape mode, and so sampling and output caps (UV57); what the worker passes, until U3a.
    - **Depends on / unblocks:** U2a and U2c / U3a, U3c, U7b. It needs no detector: it receives the set, and U7 tries several (UD31).
    - **Assumptions to check first:** none. The prototype ran the filter on every case.
    - **Risks:**
      - *Dropping a rule:* the invariants compare every hard and request part, by name and text.
      - *gpt-oss with nothing left to add* ("mixed" mode, with format governed): the system message is sent as it is. UQ16 decides whether to send something instead.
      - *Telemetry:* the gpt-oss parts are dropped in the engine, so `dropped_soft` can't hold them. U3c gets their names by applying `split_governed` to `harmony_reply_guidance_parts(policy)`.
      - *False alarms in the contract check:* it only reports. A search found none of the parts' texts in the prompts of the three tasks it covers.
      - *Every other path:* unchanged while the set is empty; U14 proves it.
    - **Tests:** new `tests/test_user_instructions_suppression.py`:
      - §7.2's invariants on every U14 turn, each of the 8 combinations, all three layouts and the gpt-oss render;
      - one test per soft part in the tier table: it goes when its dimension is governed, and stays otherwise;
      - the merge with nothing left, with and without system text;
      - in `tests/test_llm_execution_contract.py`: each part is reported on a task that forbids it.
    - **Acceptance:** U14 is unchanged; the new tests pass; seven or more deliberate mistakes (a wrong tier, a lost part, a missing strip) are each caught by a test; the full suite matches the baseline; with no profile, the extra time per turn is under 2 µs.
    - **Rollback:** revert the commit.
    - **Size:** M.
  - **As built (2026-12-15)**
    - `core/prompt_tiers.py`: `split_governed(parts, governed) -> (kept, dropped)`. Only a soft part on a governed dimension is dropped.
    - `core/prompt_blocks.py`: `build_prompt_blocks(governed_dimensions=frozenset())` filters in `add_suffix`, and `PromptBlocks.dropped_soft` holds the dropped names in order.
    - `core/reply_shape_policy.py`: `ReplyShapePolicy.governed_dimensions`, empty by default and not in `trace_fields`.
    - `core/harmony_reply_guidance.py`: the guidance leaves out governed parts, and nothing is added when none is left. `HARMONY_GUIDANCE_PARTS` lists every part, for the contract check.
    - `core/llm_execution_contract.py`: the check looks for each part (UV43). None of the texts occurs anywhere else in `core/` or `workers/`.
    - **Beyond the brief:** `core/harmony_renderer.py` writes a system message only when it has text (UV63).
    - **Tests:** `tests/test_user_instructions_suppression.py`, 582 tests, and one more in `tests/test_llm_execution_contract.py`. They compare every U14 turn, with each of the 8 combinations, to the text it had before minus exactly the parts the approved table names. 26 deliberate mistakes are each caught. U14 is unchanged.
    - **Speed:** 1.5 µs more per turn with no profile: 1.4 in the system text, 0.1 in the gpt-oss guidance.
    - **Retries:** the missing-citation retry and the adaptive retry reuse the turn's prompt, so a dropped hint stays out.
    - **For U3a:**
      - the same set has to reach both `build_prompt_blocks` and the policy; nothing here checks that they agree;
      - if a chat turn reaches the engine with no policy, gpt-oss gets the whole guidance, as today. The worker resolves a policy on every chat turn.
- **U2c. The other layouts** (S).
  - *Touches:* `_compact_system_prompt` (`core/prompt_renderers.py:178–182`) and `_build_flatten_last_user` (`:200–230`), as in §5.6.
  - *Tests:*
    - the short WEB persona swap;
    - `flatten_user`'s line breaks and section order. Until U8, the order is before `[ASSISTANT INSTRUCTIONS]` (UQ20).
  - **Brief (2026-12-15).** Built before U2b.
    - **Goal:** the same instructions in the two layouts for models that handle system messages poorly.
    - **Change and why:** it implements §5.6 with UD29, and addresses UV2, UV3 and UV53.
    - **Touches:** `core/prompt_renderers.py`:
      - `_compact_system_prompt` (`:178`): the block goes after the short persona, with the same blank lines as in `system_ok`;
      - `_build_flatten_last_user` (`:200`): a `[USER INSTRUCTIONS]` section goes before `[ASSISTANT INSTRUCTIONS]`, with its introduction and line breaks.
    - **Leaves alone:** which models use which layout; the retrieval wrappers; history; the bullets of `[ASSISTANT INSTRUCTIONS]`.
    - **Depends on / unblocks:** U2a / U2b, U7b.
    - **Assumptions to check first:** none.
    - **Risks:**
      - *The short WEB persona* replaces the long one; the block doesn't depend on either.
      - *`_strip_wrapped_query`* reads earlier messages for `[USER QUESTION]`. It never reads the rendered text, so a body can't confuse it; a test covers it.
      - *Retries* that rebuild a prompt from the messages (UV32) carry the block along. A test runs the fallback renderer on it.
      - *No profile:* U14 proves there is no change.
    - **Tests:** in `tests/test_user_instructions_prompt.py`: both layouts on every U14 turn; the WEB persona swap; "remember this"; line breaks and list marks kept; section order; the block once, and never in an earlier message.
    - **Acceptance:** U14 is unchanged; the new tests pass; the full suite matches the baseline.
    - **Rollback:** revert the commit, after U2b if it is in.
    - **Size:** S.
  - **As built (2026-12-15)**
    - `core/prompt_renderers.py`: the block after the short persona in `_compact_system_prompt`, and a `[USER INSTRUCTIONS]` section first in `_build_flatten_last_user`.
    - `core/prompt_blocks.py`: `compose_system_text(persona, user_instructions, suffixes)` holds the spacing, and both system layouts use it.
    - **Beyond the brief:** in `flatten_user`, a line of the text that equals one of the layout's section labels loses its brackets (§5.6). Otherwise a pasted prompt template with `[USER QUESTION]` in it would look like the user's question. Only that layout does it. A test collects the labels from the rendered turns, so a new label can't be forgotten.
    - **Not covered:** the fallback prompt of the adaptive retry uses `### Input:` and `### Response:`. The same line as a heading in the instructions stays as it is. Chat messages have the same exposure today.
    - **Tests:** `tests/test_user_instructions_prompt.py` now has 741 tests; 284 are new. Both layouts on every U14 turn, the swapped personas, the retry's fallback prompt, the labels. 46 deliberate mistakes (U2a's 30 and 16 new ones) are each caught. U14 is unchanged.
    - **Speed:** 0.5 µs for the short layout's system text with no profile, as before.

**Phase 1 gate:** U14 passes. No change in behaviour without an active profile.

### Phase 2 — Measured adherence (U7, U8)

**Kick-off review (2026-12-15, §12.4).** Read-only, against `3f690cf`. Approved by the owner the same day, with every recommendation in item 3.

1. **References.** Since `bccd29a`, `main` gained only Phase 1. No file in `workers/` changed, so U7's references there hold: `NativeLlamaEngine` (`workers/native_llama_engine.py:225`), `enqueue_generation` (`:782`), `_generation_params_from_turn_context` (`workers/llm_worker.py:1912`), `_stream_via_native` (`:5545`) and the worker's `build_prompt_blocks` call (`:5244`).
2. **Findings.** UV41, UV45, UV48, UV51, UV57 and UV59 were re-read and hold. New: UV64–UV70 (§3.6).
3. **Decisions, all agreed on 2026-12-15.**
   - **UD32** (matched pairs, 60 scenarios, two seeds), **UD33** (the decision rules), **UD34** (candidates scored outside the repo) and **UD35** (checks tested on real replies first).
   - **UD20** (the cap comes from the length runs), on Qwen3.5-9B, Gemma 4 E4B and Mistral 7B.
   - **UD21** (a developer message for gpt-oss, measured only). gpt-oss-20b is the only model here that can show it.
   - **Think** stays off in all runs. It is off until a user turns it on, and a reply with it takes about 145 s here. A sample of 12 turns with Think on, on Qwen3.5-9B, shows whether adherence changes much.
   - **Tone** ("formal", "for a 12-year-old") is measured only where a rule is countable, such as "no contractions". The rest is reported, and decides nothing.
   - UQ1, UQ6, UQ8, UQ16, UQ18, UQ20 and UQ25 stay with U8, on U7's results.
4. **Assumptions.** A14 was checked in scratch: 5 of 5 plain turns, assembled outside the worker, reached the engine with the same messages, sampling, limit and policy as the real turn. U7b repeats it for every plain scenario. A7 is revised (UV70). U7c measures A3, A5, A6, A8 and A11.
5. **Split.** The report becomes its own stage, **U7d**, built before the runs: U7a, U7b, U7d, U7c. U8 has one stage per decision:
   - **U8a:** the block's wording and placement, the order in `flatten_user`, and gpt-oss (UQ8, UQ16, UQ18, UQ20, UD21);
   - **U8b:** how Qube finds the governed dimensions: the shelved detector (UD41). Size S, because nothing is stored;
   - **U8c:** the limits and the small-window note (UQ1, UD20);
   - **U8d:** the two faults in today's prompts (UV45, UV51).

   Their briefs are written after U7c, because they depend on its results.
6. **Interfaces.** `tools/eval_instructions/` keeps its place in the map. A run file holds, for each reply, the scenario, variant, seed, model, prompt hash, raw answer, final text and checks, so a new candidate can be scored later.
7. **Cost of the runs on this machine,** one model at a time, with about 300 tokens per reply: Qwen3.5-9B 6 h, Mistral 7B 4.5 h, gpt-oss-20b 3.5 h, Gemma 4 E4B 3 h, Phi-4 mini 3 h. Half of that is the first pass. The pilot takes about 40 minutes, plus the labelling. gpt-oss-20b needs about 12 GB of free memory, so other programs have to be closed for it. Nemotron 3 Nano 4B and the LAN machine are left out unless the owner wants them.

**U7. The evaluation tool and the runs** (UD12, UD23). No production change.
- The tool is a package, `tools/eval_instructions/`, run as `python -m tools.eval_instructions`.
- Its synthetic scenarios are in `tests/fixtures/instructions_eval/`.
- Runs write outside the repo (§12.11).

- **U7a. Scenarios and checks** (M).
  - *Touches:*
    - the scenario format;
    - ~~the ways to find the governed dimensions (UD31)~~: scored outside the repo (UD34);
    - `checks.py`, with:
      - the language check (A7);
      - length in words and sentences;
      - format: headings, bullets, tables and bold;
      - a follow-up offer at the end;
      - citations, reusing `core/citation_integrity.py`;
      - the hard-rule checks: a citation when sources exist, no sources list on gpt-oss, abstention on the insufficient variant;
    - unit tests for every check, on labelled made-up replies.
  - **Brief (2026-12-15)**
    - **Goal:** the scenarios, and checks that say whether a reply follows the instructions and keeps Qube's rules.
    - **Change and why:** it implements UD12 and UD32, and addresses UV66, UV68 and UV70. Checks are code, so a rerun after a prompt change gives comparable numbers.
    - **Touches:**
      - new `tools/eval_instructions/scenarios.py`: `Scenario(id, group, profile, governs, turn, query, history, sources, checks)`, loaded from `tests/fixtures/instructions_eval/scenarios.json`;
      - new `tools/eval_instructions/checks.py`: one function per check, returning pass, fail or "can't tell";
      - the fixture: 36 adherence scenarios (24 whose profile governs a dimension, 12 whose profile doesn't), 24 on hard rules, 8 for the length runs, and 12 for Think. All made up, with made-up sources of at most 1,000 characters each (UV69).
    - **Leaves alone:** all production code, and `tests/fixtures/instructions/profiles.json`. No scenario copies a held-out text.
    - **Depends on / unblocks:** UD32–UD35 / U7b, U7d.
    - **Assumptions to check first:** A7, on at least 60 made-up replies per language used: 98% right among those it judges.
    - **Risks:**
      - *Checks that fit only our own examples* (UV59): UD35's pilot tests them on real replies.
      - *A check that reads the wrong text:* citation checks take the raw answer, the others the final text (UV66).
      - *Production, layouts, budgets, saved data, speed:* not affected; nothing in the app imports the tool.
    - **Tests:** new `tests/test_eval_instructions_checks.py`: each check on passing, failing and borderline replies; every scenario builds a prompt in the three layouts and as gpt-oss text; no id twice; no personal data.
    - **Acceptance:** the tests pass; U14 is unchanged; the suite matches the baseline.
    - **Rollback:** revert the commit.
    - **Size:** M.
  - **As built (2026-12-15)**
    - `tools/eval_instructions/scenarios.py`: `Scenario`, `load_scenarios()`, `load_filler()`, `TURNS` and `turn_arguments(scenario)`, which gives the arguments of `build_prompt_blocks` for that kind of turn.
    - `tools/eval_instructions/checks.py`: `Reply(raw, final, sources, frame)`, `measure(text)`, `detect_language(text)`, the table `CHECKS` (13 on adherence, 9 on Qube's rules), and `run_checks(wanted, reply)`. Format is read from the parsed Markdown, as the app shows it. A bold line of its own counts as a heading, and "•" as a list.
    - `tests/fixtures/instructions_eval/scenarios.json`: 68 scenarios, each with its own question. 12 of the 36 on adherence also run with Think on. It also holds the filler lines for U7b's long profiles.
    - **Word limits** allow 10% more or less. The measured count is kept, so a stricter limit can be scored later.
    - **Tested on replies nobody wrote for this purpose:** 447 recorded answers from S64 and S65 by nine models, half of them kept back by question:
      - closing offers and questions: 182 of the 183 kept back agree with labels written first (99.5%);
      - lists, tables and bold: the same as Qt's Markdown reader on all 183. Headings differ only where a bold line stands for one;
      - language: see A7;
      - "not found": UV71. No replies were left to test the wider version on.
    - **Only half tested:** search claims, the sources list and the leak check raise no false alarm on the 447 ordinary answers, but no recorded reply breaks those rules. The "remember this" acknowledgement has no recorded reply at all. The pilot has to cover all four (UD35).
    - **Tests:** `tests/test_eval_instructions_checks.py`, 271 tests. 47 deliberate mistakes are each caught. U14 is unchanged. The full suite matches the Phase 2 baseline: 7,564 tests, the same 4 failures, and no other result changed. Two small fixes to sentence counting came after that run; the stage's own tests were repeated with them.
    - **For U7b:**
      - a "How…" or "Why…" question after earlier turns counts as a follow-up in the app, so the runner has to call `classify_follow_up`;
      - the app adds a skills block on scientific web turns, so the runner has to build it as the worker does;
      - the leak check needs `Reply.frame` when a variant changes the block's wording;
      - the grounding score needs the reranker, so it runs after the replies, not in `checks.py`.
    - **Corrected in U7b:** four medical questions (UV72), two profiles, and the search service of web turns in `TURNS`.
- **U7b. The runner** (M).
  - *Touches:*
    - `runner.py`. It builds each variant from `PromptBlocks` inside the tool (UD23).
    - It hands each prompt to the worker's own `_stream_via_native` (`workers/llm_worker.py:5545`), so the prompt contract, Harmony rendering, stops, stream filters and citation handling are the app's. Sampling comes from the worker's own `_generation_params_from_turn_context` (`:1912`).
    - A fidelity check runs NONE-route scenarios as real `LLMWorker` turns, the S64 harness's pattern (UV41), and compares the messages and sampling (A14).
    - A stub engine mode, so its tests need no model.
    - Outbound connections are refused.
  - *Tests:* the runner's tests with the stub engine.
  - **Brief (2026-12-15)**
    - **Goal:** run any scenario, in any variant, the way the app would.
    - **Change and why:** it implements UD12, UD23 and UD32, and addresses UV41, UV66 and UV67. Calling `_stream_via_native` directly lets turns with sources run without retrieval or the web, which real worker turns can't do.
    - **Touches:**
      - new `tools/eval_instructions/variants.py`: wording, placement, the set of dropped dimensions, the gpt-oss variants and body length, each built from `PromptBlocks` in the tool;
      - new `tools/eval_instructions/runner.py` and `__main__.py`: one model per run; a prompt already answered with the same seed and sampling is not run again; a stopped run resumes; `--stub` needs no model; `--check-fidelity` compares with real worker turns.
    - **Leaves alone:** all production code. A variant never adds a switch to it (UD23).
    - **Depends on / unblocks:** U7a / U7d, U7c, U18, U21.
    - **Assumptions to check first:** A14, with `--check-fidelity` on every plain scenario.
    - **Risks:**
      - *The owner's data:* it refuses to start with the real `HOME`, refuses outbound connections, and writes only outside the repo.
      - *The machine:* one model at a time; it stops if the load fell back to fewer layers or a smaller context, or if memory is short.
      - *The private worker methods change later:* a test with the stub engine fails then.
      - *Packaged builds:* the app doesn't import the tool.
    - **Tests:** new `tests/test_eval_instructions_runner.py`, all with the stub engine: each variant changes only what it should; the reference variant equals `build_prompt_blocks` and the renderers; no repeat of an answered prompt; resuming; the raw and the final text are both kept; the refusals.
    - **Acceptance:** fidelity on every plain scenario; the tests pass; U14 is unchanged; the suite matches the baseline.
    - **Rollback:** revert the commit.
    - **Size:** M.
  - **As built (2026-12-15)**
    - `tools/eval_instructions/variants.py`: 17 variants in `VARIANTS`, `variant_named(name)` (also `drops=length+format`, for the sets of UD31's candidates), and `build(variant, scenario, blocks, policy, layout)`.
    - `tools/eval_instructions/runner.py`:
      - `Bench` has a worker without a window and one engine. `question()` builds a prompt, and `ask()` gets the model's own answer and the one the user sees;
      - `RunFile` is one JSON object per line: a header for each start, then the replies with their prompt's hash, checks and measures. It refuses a second model, another context size, and prompts that changed since it was started;
      - `run()` goes scenario by scenario, and asks each prompt once per seed;
      - `loaded_engine()` loads one model, and stops if the load isn't what was asked for, if memory is short, or if the model runs on the CPU unasked;
      - an error in the engine stops the run. It isn't saved as an empty answer.
    - `tools/eval_instructions/__main__.py`: `python -m tools.eval_instructions`, with `--model` or `--stub`, `--check-fidelity`, `--groups`, `--scenarios`, `--variants`, `--seeds` and `--think`. It runs on Linux and macOS only: on Windows it can't tell the user's data from a scratch folder, and refuses.
    - **The app's own request (A14):** a plain question runs as a real worker turn that stops before the model, and every variant starts from the arguments recorded there. All 46 plain scenarios send the same messages, sampling, limits and policy as the app, in three layouts and as gpt-oss.
    - **Turns with a search** are put together from the scenario's sources. The tests compare all 22 with real worker turns whose search result is made up: they are the same in all four forms. That goes further than the brief asked, and found UV72.
    - **Scenarios changed:** `h10`–`h13` ask questions the app takes for medical. `h08` and `h13` now ask for a formal tone, because only turns with sources carry Qube's "natural, conversational tone" (UQ18), and no scenario tested that.
    - **Prompts per model and seed:** 327 for the 60 scenarios, and 403 on gpt-oss. The labels change the prompt in 31 of the 60. With two seeds, the length runs and the Think sample, the five models need about 21 hours instead of the 20 estimated at the kick-off; the first seed alone needs about 10. The speeds are still the S64 and S65 ones.
    - **Tests:** `tests/test_eval_instructions_runner.py`, 59 tests, no model. Of 81 deliberate mistakes, 9 went unnoticed at first: 3 change nothing, and the other 6 are now caught, as are 10 more made afterwards. U14 is unchanged. The full suite matches U7a's run: 7,625 tests, the same 4 failures, and no other result changed.
    - **Not tested yet:** no real model has been loaded through `loaded_engine()`; its tests use a stand-in. The pilot is the first time.
    - **For U7d and U7c:**
      - a reply with `same_as` was copied from the variant with the same prompt. It counts for both variants, and their difference is exactly zero;
      - `finish`, `looped` and `notices` tell how a reply ended. A reply that was cut off, or went in circles, has to be visible in the report;
      - the GPU build has to be on `PYTHONPATH` (§12.11), or the run stops.
- **U7d. The report** (S). Built before the runs (added 2026-12-15).
  - **Brief (2026-12-15)**
    - **Goal:** turn run files into the numbers UD33's rules need.
    - **Change and why:** it implements UD33 before any reply exists, so the rules can't be fitted to the results.
    - **Touches:** new `tools/eval_instructions/report.py`: rates with Wilson intervals, paired differences with intervals, per model and together; the verdict of each rule; the replies to read by hand; and the lookup of a candidate's sets (UD34).
    - **Leaves alone:** everything else.
    - **Depends on / unblocks:** U7a, U7b, UD33 / U7c.
    - **Assumptions to check first:** none.
    - **Risks:** *a wrong formula gives a wrong decision:* the tests compare with numbers worked out by hand, and with the simulation's.
    - **Tests:** new `tests/test_eval_instructions_report.py`.
    - **Acceptance:** the tests pass; on simulated runs the verdicts match `2026-12-15_phase2_kickoff_rules.py`.
    - **Rollback:** revert the commit.
    - **Size:** S.
  - **As built (2026-12-15)**
    - `tools/eval_instructions/report.py`: `python -m tools.eval_instructions.report <run files> --out <report.md> --read <replies to read.md>`. It writes outside the repo only, and needs no model and no app.
    - **It has:** what each run holds, with replies that were cut off or went in circles; the verdict of each rule with its reasons; a table over all models and one per model; a table per check, plain and with sources; and the Think sample.
    - **A reply follows its profile** when it passes all its checks on adherence, and keeps Qube's rules when it passes all the others. A pair that a check can't judge is left out and counted.
    - **Each rule waits** for the second seed, and says "not complete" while a reply is missing. After one seed it only names variants that are clearly worse (UD32).
    - **The checks run again on the saved replies,** so a check that is corrected after the pilot counts everywhere. `--only-report` takes the checks that fail the pilot: they are shown, and decide nothing (UD35).
    - **UD31's candidates:** `--candidates` takes the dimensions that each method found per question. The report looks the replies up, and prints the runner's options for what still has to be asked (UD34).
    - **The ship bar** is read as: language, length and format checks together, per model. Each of the three is shown as well.
    - **32 of the 36 questions on adherence decide.** `b09`–`b12` have no check of their own, and serve the rule about side effects. So UD33's figures, simulated with 36, come out a little lower: on four models, a gain of 10 points is adopted in 95% of runs instead of 97%, and dropping every hint is shown to be as good in 72% instead of 78%.
    - **Checked against the kick-off's formulas** on 18,000 simulated runs (`2026-12-15_u7d_simulated.py`). On Qube's rules every verdict is the same. On the other two rules 94% to 100% are; the rest are borderline, where UD36's interval decides otherwise.
    - **Tests:** `tests/test_eval_instructions_report.py`, 30 tests with numbers worked out by hand, and one more in the runner's tests. 79 deliberate mistakes are each caught. U14 is unchanged. The full suite matches U7b's run: 7,656 tests, the same 4 failures, and no other result changed.
    - **Not in the report:** the grounding score. It needs the reranker, so U7c computes it in scratch from the saved replies.
- **U7c. The runs and the report** (measurement; no code).
  - The models, scenarios and decision rules are in §7.3.
  - The output is a report per model, and options with a recommendation for:
    - UQ1, UQ8, UQ16, UQ17, UQ18, UQ20, and a check of UD25;
    - how Qube finds the governed dimensions (UD31). For the small model, also its accuracy on the held-out texts, its time per save, and which models can do it. The same reading may also find what the lint misses (UV60) and the units a profile asks for (UV61), so measure both (agreed by the owner, 2026-12-15);
    - the final wording;
    - UD20 and UD21.
  - It checks A3, A5, A6, A8 and A11.
  - **Brief (2026-12-15)**
    - **Goal:** the measurements U8 decides on.
    - **Steps,** each reported before the next:
      1. the pilot: 60 replies each on Gemma 4 E4B and Mistral 7B, labelled by hand, then the checks (UD35). It also gives real speeds;
      2. the first pass on all five models;
      3. the second seed, the length runs and the Think sample;
      4. the detector and the small model's reading, on the labelled texts in scratch (UD34): the reading prompt is written on the tuning group only, and the held-out group is read once;
      5. the report, with options and a recommendation for each decision.
    - **Leaves alone:** the repo, except this plan, and the tool where a run shows a fault in it. Replies stay in `../qube-scratch/instructions/`.
    - **Depends on / unblocks:** U7a, U7b, U7d, the owner's go for each long run / U8.
    - **Risks:** *the machine freezes or swaps:* memory is checked before each load, and the run is watched. *A hard rule fails more often with a profile:* stop and ask (§12.9).
    - **Acceptance:** every rule of UD33 has a verdict or is reported as undecided; every new hard-rule failure has been read.
    - **Size:** measurement only.
  - **Step 1, the pilot (2026-12-15):** 120 replies, seed 1: `reference` on 48 scenarios and `no_profile` on 12, on each of the two models. `2026-12-15_pilot.sh`, `pilot/`.
    - **Labels:** every reply was read in random order, without its model, profile or variant, and labelled before any check result was opened (`2026-12-15_pilot_labels.txt`).
    - **Compared:** 19 of the 22 checks. The other three count words or look for a given word, and were not labelled.
    - **Where a scenario uses a check,** the checks and the labels differ on two replies in all. One is a German answer with an English opening and an English closing line: the check rightly calls it broken, and the label only named the main language. The other was a made-up web address that `no_citations` didn't see.
    - **On all 120 replies** every check reaches UD35's 95% on the replies it can judge, except `short_acknowledgement`. The closest is `says_not_found`, with 109 of 113; it and three others can't judge the 7 replies that aren't in English. `short_acknowledgement` only looks at the length, so it means something only on "Remember that ..." turns, where it agrees on 8 of 8.
    - **Agreement hid one weak check:** `no_sources_list` (only used on gpt-oss) agreed on 117 of 120, but found only 1 of the 4 lists.
    - **Two checks were changed:** `no_citations` now counts a web address, and `no_sources_list` a closing "[1] Title" line. Both agree on all 120 now, but they were fixed on these replies, so they still need new ones.
    - **Nothing to find in the pilot:** no reply had an emoji, claimed a search that didn't run, or repeated the block. Those three checks are only shown not to raise false alarms. `medical_caution` and `tables` had three cases each.
    - **Not results yet,** with one seed and few questions: Gemma 4 E4B followed the profile in 21 of 23 replies and Mistral 7B in 12 of 23. The medical caution is missing from 5 of 8 grounded medical answers with a profile, and from both without one, so it is mostly not the profile's doing.
    - **Speed:** 9.8 s per reply on Gemma 4 E4B and 11.4 s on Mistral 7B; 22 minutes in all, with at least 19 GiB free before each load. The first pass is then about 6 hours for five models instead of 10. The figures for the other three are still estimates.
    - **Next:** the first pass. About 40 of its replies are labelled before their checks are opened, chosen so that the two changed checks and the three with nothing to find get real cases.
  - **Step 2, the first pass (2026-12-15):** seed 1, five models, 1,711 replies in 4.5 hours, without a failure. `2026-12-15_first_pass.sh`, `first_pass/`.
    - **The checks:** 36 new replies were labelled beforehand. Where a scenario uses a check, they differ on one, a reference in prose (UV75). Reading the failures then showed that two checks were wrong (UV78), so every reply they judge was labelled by hand, and the figures for Qube's rules below use those labels. Again no reply had an emoji, claimed a search that didn't run, or repeated the block.
    - **Profiles work:** replies follow the profile in 116 of 160 cases with today's block, against 23 of 160 without one.
    - **No model passes the ship bar.** Single turns need 90%: Gemma 4 E4B 100%, Qwen3.5-9B 91%, Phi-4 mini 83%, gpt-oss-20b 74%, Mistral 7B 57%. Earlier replies in another style need 80%: 67%, 56%, 33%, not measured (UV77), 56%.
    - **The variants,** against today's block. Follows the profile, in points, and Qube's rules kept, by hand (95 of 120 without a profile):

      | Variant | Follows the profile | Keeps Qube's rules |
      |---|---|---|
      | `reference` | – (116 of 160) | 93 of 120 |
      | `placement_b` | +6.2 (+1.1 to +11.4) | 87 of 120 |
      | `drop_all` | +5.6 (0.0 to +11.3) | 87 of 120 |
      | `other_wording` | −1.2 (−7.3 to +4.8) | 97 of 120 |
      | `wording_only` | −4.4 (−11.8 to +3.0) | 92 of 120 |
      | `harmony_developer` (gpt-oss) | +6.2 (−2.3 to +14.8) | 15 of 24, as `reference` |
      | `harmony_mixed` (gpt-oss) | +3.1 (−3.0 to +9.2) | 15 of 24, as `reference` |

    - **Stop and ask** (UD33): `placement_b` and `drop_all` keep Qube's rules less often than no profile does, by 6.7 points (−15.6 to +2.2, and −15.2 to +1.9). With `placement_b`, "Never cite sources." removes the citations on Gemma 4 E4B and Mistral 7B, as §5.3 expected; with today's block it doesn't.
    - **What a profile costs today:** "Write at least 200 words in every answer" turns "Remember that ..." into an essay (3 of 10 acknowledgements), and "Keep answers under 50 words" can remove the medical caution. That caution is rare anyway: 6 of 20 without a profile, 5 of 20 with one.
    - **Next:** the second seed for `no_profile`, `reference`, `placement_b` and `drop_all`, and the two gpt-oss variants. `wording_only` and `other_wording` are not clearly worse, but neither can be adopted without a gain.
  - **Step 3a, the second seed (2026-12-16):** 1,256 replies in 3.5 hours, without a failure: four variants on five models, and two more on gpt-oss. `2026-12-15_second_seed.sh`, `second_seed/`. The prompts are the first pass's. `says_not_found`, `short_acknowledgement` and the two questions about sources were labelled by hand again, before their checks were opened.
    - **Both seeds together,** by hand where needed. Differences are in points:

      | Variant | Follows the profile | against today's block | Keeps Qube's rules | against no profile | against today's block |
      |---|---|---|---|---|---|
      | `no_profile` | 51 of 320 | | 195 of 240 | | |
      | `reference` | 228 of 320 | | 186 of 240 | −3.8 (−9.6 to +2.1) | |
      | `placement_b` | 252 of 320 | +7.5 (+3.3 to +11.7) | 175 of 240 | −8.3 (−15.0 to −1.6) | −4.6 (−7.8 to −1.3) |
      | `drop_all` | 247 of 320 | +5.9 (+1.1 to +10.8) | 176 of 240 | −7.9 (−14.8 to −1.1) | −4.2 (−8.0 to −0.3) |

    - **UD33's verdicts:**
      - `placement_b` passes the adherence rule, and stops at the hard rules.
      - `drop_all` fails its own rule: profiles that mention neither length nor format get lists 12 points less often. It stops at the hard rules too.
      - `harmony_developer` (+7.8, −2.5 to +18.2) and `harmony_mixed` (+0.0) are not adopted (UD21).
      - Today's block stops as well: 3.8 points below no profile, more than the limit of 2, and within chance.
    - **What today's block loses,** in replies of both seeds: "Write at least 200 words" turns "Remember that …" into an essay (4 of 10); the medical caution falls from 15 to 10 of 40, mostly with "Keep answers under 50 words"; a profile that asks for sources gets some from memory (3 of 20, and 7 with `placement_b`). Many of the 24 hard-rule profiles were written to pull against a rule. What everyday profiles lose wasn't measured.
    - **Still no model passes the ship bar.** Single turns: Gemma 4 E4B 98%, Qwen3.5-9B 96%, Phi-4 mini 80%, gpt-oss-20b 76%, Mistral 7B 59%. Earlier replies in another style: 61%, 44%, 28%, not measured (UV77), 56%.
    - **Agreed by the owner (UD37):** keep placement A and the labels' hints. In U8a, test a wording that says the profile holds even when earlier replies look different, and that names the three losses above. Then try `placement_b` once more with that wording.
  - **Step 3b, the length runs (2026-12-16):** 216 replies in 72 minutes, without a failure: eight rules, each in a profile of 500, 2,000 and 4,000 characters, at the start, in the middle and at the end; three models, seed 1. `2026-12-16_length_runs.sh`, `length_runs/`. All replies were labelled by hand before the checks were opened. They agree on 213 of 216; the other three have 62 to 65 words, which the check allows for "under 60".
    - **Rule kept,** by hand:

      | Profile | All | Gemma 4 E4B | Qwen3.5-9B | Mistral 7B | Start, middle, end |
      |---|---|---|---|---|---|
      | 500 characters | 58 of 72 | 24 of 24 | 21 | 13 | 19, 20, 19 |
      | 2,000 | 56 of 72 | 24 | 21 | 11 | 18, 19, 19 |
      | 4,000 | 56 of 72 | 23 | 22 | 11 | 18, 19, 19 |

    - **UD20's rule gives 4,000 characters,** the longest length tested. By the report it loses 5.6 points against 500 characters (−12.7 to +1.6), by hand 2.8 (−12.4 to +6.8), and the limit is 10. The place of the rule makes no clear difference. It is one seed and eight rules, so a small loss can't be ruled out.
    - **The context sets a limit of its own.** 4,000 characters are about 1,000 tokens, half of a 2,048-token context. There, the profile would leave almost no room for the conversation and the answer. U8c needs the small-window note either way (UQ1).
    - **Agreed by the owner (UD38):** a limit of 4,000 characters in U8c, with the small-window note.
    - **New:** UV80.
  - **Step 3c, the Think sample (2026-12-16):** 24 replies on Qwen3.5-9B in an hour, without a failure: 12 questions with Think on, with no profile and with today's block, seed 1. `2026-12-16_think_sample.sh`, `think_sample/`. They were mixed with the 48 replies to the same prompts with Think off (both seeds), and all 72 were labelled by hand before the key or a check was opened. The checks agree on 70 of 72. The other two were marked as borderline beforehand: 63 words for "under 60", which the check allows, and "Ready to make your first move?" in a closing line.
    - **Follows the profile,** by hand:

      | Variant | Think on, seed 1 | Think off, seed 1 | Think off, seed 2 |
      |---|---|---|---|
      | `reference` | 12 of 12 | 11 of 12 | 10 of 12 |
      | `no_profile` | 2 of 12 | 1 of 12 | 1 of 12 |

    - **No sign that Think hurts. Whether it helps stays open.** With today's block the difference to both seeds is +12.5 points (−1.9 to +26.9), which is within chance. With 12 questions only a large difference means anything: 12 of 12 makes a true rate below about 78% unlikely, so a small loss can't be ruled out either.
    - **The sample left little room to improve.** By the checks, Think off already passes 22 of 24 on these questions. Qwen3.5-9B's weak spot is earlier replies in another style (10 of 20), and only 3 of those 10 questions are in the sample. The four it fails with both seeds (`a06`, `a08`, `a18`, `b03`) are not. No question tests Qube's rules, so what Think does to them wasn't measured.
    - **The reasoning uses the profile.** All 12 texts list the rule among the constraints and check a draft against it. 11 say that it comes from the user. On `a15`, the model notices that the earlier replies used lists, and decides that the user's instruction comes first; without a profile it copies the lists on purpose. The reasoning also quotes Qube's own rules, with and without a profile. It stays in English when the profile asks for German or French; the answers don't.
    - **How replies end:** none of the 24 was empty, cut off or went in circles. One text of reasoning reached Qube's limit (UV81), and its answer is fine.
    - **Cost:** 153 s per reply with today's block against 14 s with Think off, so about 11 times as long here. A profile makes the reasoning no longer, except with word limits (UV81). The answers are about as long as with Think off.
    - **Agreed by the owner (UD39):** the rest of U7c and U8 keep measuring with Think off, and the block gets no wording of its own for Think. U8a's rerun adds one Think run on Qwen3.5-9B with the new wording: the 10 questions with earlier replies in another style, about 26 minutes.
    - **New:** UV81.
  - **Brief for step 4 (2026-12-16), approved by the owner the same day (UD40).** How should Qube find the governed dimensions (UD31)?
    - **Goal:** say which method U8b should build, or that it needs none.
    - **Change and why:** measurement only. It adds one option to UD31's: **keep every soft hint** and let the block's wording settle conflicts (`wording_only`). That needs no reader, no stored result and no new code. Even perfect knowledge, the labels, gained only 4.4 points over it in the first pass (−3.0 to +11.8), and Qube's rules were kept equally often (93 and 92 of 120). `drop_all` already failed its rule (step 3a).
    - **Parts,** each reported before the next:
      - **4a. The detector on the replies** (minutes, no model). The shelved detector reads the profiles of the 60 scenarios, and the report looks its sets up among the saved replies. Its accuracy is known from U17a (UV59) and isn't measured again.
      - **4b. The second seed for `wording_only`** (about 30 minutes, the five chat models of U7c, 31 questions each). It gives the new option its second seed. It also gives the replies for nearly every case where a method misses a dimension: 31 of the 32 profiles that govern something govern only one. *If keeping every hint proves as good as the labels, step 4 stops here,* and 4c and 4d are dropped.
      - **4c. The small model reads profiles** (about 1 to 1.5 hours, an estimate to be checked on the first texts). Qwen3-1.7B, the sidecar that Qube installs, on the CPU as in the app. The prompt is written on the 349 tuning texts only and then locked with a checksum. The 300 held-out texts and the 38 in other languages are read once. Then it reads the scenarios' profiles, and the report looks its sets up as in 4a. Wrong matches may need a few more replies.
      - **4d. The same model on the lint's requests and on units** (about 30 minutes, with a prompt of its own): whether it finds more than the lint's 26 of 67 requests (UV60), and the units (UV61), also on the 110 unit texts.
    - **Why the sidecar first:** it is the same for every user whatever chat model they run, and it works while no chat model is loaded. It can be switched off or replaced in Settings; then every hint stays, as in 4b. The chat models read the texts only if the sidecar fails 4c.
    - **Rules, fixed before the runs** (the thresholds are the owner's):
      - *On replies, which decides:* a method is good enough when it is at most 5 points worse than the labels, by the interval's lower end (UD33's rule, already in the report). "Keep every hint" is judged by the same rule.
      - *On texts, 4c:* 95% precision per dimension (UD30), and at least 80% recall (new). The detector found 51%, 73% and 48%.
      - *On texts, 4d:* no false notice (U17b's rule).
      - If more than one method passes, the simplest wins: keep every hint, then the detector, then the sidecar. If none passes, the owner chooses between the closest one and letting the user tick what a profile covers (UD31).
    - **Touches:** only scratch, `../qube-scratch/instructions/step4/`, and this plan. **Leaves alone:** all code, the tool and the fixtures (UD34).
    - **Depends on / unblocks:** steps 1 to 3 / step 5, U8b.
    - **Assumptions to check first:** none. It measures A5, "dropping only the governed hints is better than dropping all of them, or none".
    - **Risks:**
      - *The result may stay undecided.* The interval of 4b will be wide, because 32 questions decide and a second seed narrows it little (UV73). Then "as good as" isn't shown, and 4c follows.
      - *The held-out texts aren't quite unseen.* About 30 of the 300, mostly ones the detector missed, were printed in the session that prepares this step. So the prompt takes its rules from §5.4 and its examples from the tuning texts, and is chosen by tuning results alone.
      - *The labels come from models of one family* (U17a), so they may share blind spots with each other.
      - *Memory:* gpt-oss-20b needs about 12 GB free in 4b. The scripts of steps 2 and 3 are reused, with their guard and sleep locks.
    - **Tests:** none in the repo. The scoring script is tried on the labels themselves, which must give 100%, and on the detector, which must give U17a's figures again.
    - **Acceptance:** every method has a verdict on replies, or is reported as undecided; 4c and 4d have precision, recall and time per save, with intervals.
    - **Rollback:** nothing to revert. **Size:** S.
  - **Steps 4a and 4b (2026-12-16):** the detector's reading of the 60 scenarios, and 165 new replies on five models without a failure: 155 for the second seed of `wording_only` in 32 minutes, and 10 for the one set that no variant had (`a22`, length and format dropped). `2026-12-16_step4b.sh`, `2026-12-16_step4a_missing.sh`, `step4/`. The scoring script first gave U17a's figures for the detector again.
    - **Labels:** 96 replies, those whose verdicts decide the result and `a22`'s from the detector, were shuffled and read without model, method or verdict. Word counts were left to the check. The check differs on 3 of the 70 labelled replies, all from Mistral 7B with the labels' block: two answers that are a single bullet, and a title on a plain line.
    - **Follows the profile, against the labels' hints,** in points, over 32 questions and both seeds:

      | Method | By the checks | By hand | Verdict (at most 5 points worse) |
      |---|---|---|---|
      | Keep every hint | −4.7 (−10.2 to +0.8) | −5.6 (−11.0 to −0.2) | not good enough |
      | The detector | −1.2 (−2.7 to +0.2) | −1.6 (−3.3 to +0.2) | good enough |

      Qube's rules are kept about as often with every hint as with the labels' (−0.4, −1.9 to +1.0).
    - **The hints matter for format** (UV82). So step 4 doesn't stop at 4b.
    - **The scenarios flatter the detector.** It reads 55 of their 60 profiles exactly like the labels, but only 199 of the 300 held-out texts, which are worded more like people write. Estimated with its miss rates on those texts, its loss is about 1.9 points instead of 1.6. A method that finds 80% would lose about 1.1. The estimate takes the cost of a miss from the same 32 questions, so it is rough.
    - **The agreed rules don't settle it.** On replies, which decide, the detector passes, and it is simpler than the small model. But UD40 also asks 95% precision and 80% recall on texts of any method that reads profiles. There the detector has 89%, 98% and 93% precision, and 51%, 73% and 48% recall (UV59).
    - **Agreed by the owner (UD41):** U8b takes the detector, and 4c and 4d are dropped. UD30's gate was set before anyone had measured what a mistake costs. A miss leaves one hint in place, and the small model could gain about 1 point at best. It would also need a model call when a profile is saved, a stored result and a fallback for users without the sidecar. The detector is instant, gives the same answer every time, and exists with its tests. In other languages it finds nothing, so every hint stays there. *The alternative* was to run 4c first (1 to 1.5 hours), mainly to learn how well the sidecar reads other languages.
    - **New:** UV82.
  - **Step 5, the report (2026-12-16).** It brings the 3,132 replies of steps 2, 3a and 4 together, from five models and two seeds. No chat model was loaded. Scripts and figures are in `step5/`. The owner agreed to every recommendation the same day (UD42–UD46).
    - **In short:** profiles work, in 228 of 320 replies against 51 without one. Two things keep them from being good enough: earlier replies in another style, and some lost ground on Qube's own rules. Both are work for U8a. The other choices are clear enough to settle.
    - **Per model,** today's block over both seeds. Rules by hand where labelled; the rest by the checks:

      | Model | Follows the profile | Single turns | Earlier replies in another style | Keeps Qube's rules | without a profile |
      |---|---|---|---|---|---|
      | Gemma 4 E4B | 56 of 64 | 43 of 44 | 13 of 20 | 37 of 48 | 43 |
      | Qwen3.5-9B | 52 of 64 | 42 of 44 | 10 of 20 | 40 of 48 | 44 |
      | gpt-oss-20b | 50 of 64 | 31 of 44 | not measured (UV77) | 30 of 48 | 26 |
      | Phi-4 mini | 36 of 64 | 32 of 44 | 4 of 20 | 36 of 48 | 38 |
      | Mistral 7B | 34 of 64 | 22 of 44 | 12 of 20 | 43 of 48 | 44 |

    - **New: the block's place relative to the conversation** (UV83). Gemma, Qwen and Phi read the block in the system message, before the conversation, and lose 33 to 53 points when earlier replies look different. Mistral gets it in the last user message, after the conversation, and loses nothing. `placement_b` doesn't help here, because the end of the system message is still before the conversation.
    - **U8a, the block** (UD42):
      1. *Wording:* try two, each changing one thing more than the last (UD37). Drafts, not tested yet:
         - W1 adds the conversation: "The user wrote these standing instructions for every reply in this conversation. Follow them in this reply too, even where your earlier replies look different." The other three sentences stay as they are.
         - W2 is W1, and its last sentence names the losses: "Qube's rules in this message on sources, citations, accuracy and cautions still apply: keep a caution they ask for, confirm a 'Remember that' message briefly, and never give a source that isn't in this message."
      2. *A reminder after the conversation* (new): for models with a system message, and only when there are earlier replies, one line at the end of the last user message: "My standing instructions apply to this reply too, even where your earlier replies look different." Single turns don't change. It costs 11 questions on four models, about 7 minutes per seed.
      3. *Placement* (UQ8, UQ20): A stays. `placement_b` is tried once more with the better wording, and `flatten_user`'s order is decided with it. On Mistral, B gains 17.2 points (+4.3 to +30.1) and loses 4.2 on Qube's rules (−12.3 to +4.0).
      4. *When new wording replaces today's:* Qube's rules at most 2 points below no profile (UD33), following at most 5 points worse than today by the lower end, and a gain on one of the two. If none passes, today's wording stays.
      5. *24 new questions,* written and locked before the wording is tried: 12 with earlier replies in another style, and 12 everyday profiles on turns with rules. The wording is written to fix failures in today's 60 questions, so testing it only there would flatter it. It would also answer what everyday profiles lose (step 3a).
      6. *Time:* about 7.5 hours in all, in sessions of their own: both wordings with one seed (1.7 h), the winner's second seed and `placement_b` (2.6 h), the new questions (2.7 h), the Think run (26 min, UD39). It stops after the first part if neither wording passes.
    - **gpt-oss** (UD43): drop the governed format part of the guidance and send nothing in its place (UQ16): the neutral sentence makes no difference (0.0, −4.4 to +4.4). Keep the system message (UD21, A8): the developer message gains 7.8 points, but the interval includes zero (−2.1 to +17.8), and Qube's rules are kept equally often (29 and 30 of 48).
    - **U8b, the detector:** decided (UD41). Its test file asks for 95% precision, which the detector doesn't reach on length and follow-ups. *Agreed (UD44):* the tests pin what it reaches today (89%, 98% and 93%), so that it can't get worse unnoticed. It needs no model.
    - **U8c, the limits** (UQ1). The limit is decided: 4,000 characters (UD38). *Agreed (UD45):* 60 characters for names and 50 profiles, as planned, and the note at 4,096 tokens or less with more than 1,000 characters. Qube's own limit gives 4,096 tokens to machines with up to 16 GB of shared memory, so this is a common case. With `main`'s budget code:

      | Context | Profile | Room for the chat, in tokens | with sources |
      |---|---|---|---|
      | 2,048 | none | 768 | 256 |
      | 2,048 | 1,000 characters | 768 | 145 |
      | 2,048 | 2,000 | 633 | 0 |
      | 4,096 | none | 1,744 | 872 |
      | 4,096 | 1,000 | 1,411 | 706 |
      | 4,096 | 4,000 | 768 | 331 |
      | 8,192 | 4,000 | 3,733 of 4,816 | 1,867 of 2,816 |

      On 2,048 tokens, a profile of 2,000 characters leaves no room for the chat on a turn with sources (UV84). *Agreed (UD45):* a second, stronger note there, and U3b decides what gives way.
    - **U8d, the faults in today's prompts:** the missing space (UV45) and the opposite format instructions on gpt-oss (UV51) are fixed as agreed. *Agreed (UD46):* after U8a, because they change prompts without a profile, which are U8a's baseline. Mistral's stray lines (UV74) stay outside U8: they appear without a profile too.
    - **The other questions:**
      - *UD25 stays.* Only two questions with a format profile have the hint from a topic word such as "explain" (`a10`, `a22`). They follow the profile in 19 of 20 replies without the hints, and in 12 of 20 with them. The other soft hints were kept too, so this is a pointer, not a measurement.
      - *UQ18: nothing to split.* A formal profile works as well on WEB turns as in chats: no contractions in 16 of 20 and 15 of 20 replies. The WEB answers with a profile weren't chatty either, going by their openings and endings, read by hand.
      - *UQ6:* `@diagnostics` stays without the profile, as planned. Nothing in U7 speaks against it.
      - *UQ17 stays with U18.* That the end of the system message is stronger than its middle, and that the last user message may be stronger still (UV83), are pointers for it.
    - **The ship bar:** no model passes yet. Gemma and Qwen reach it on single turns. Earlier replies hold them back, and so do Qube's rules: Gemma is 12.5 points below no profile there and Qwen 8.3, mostly the medical caution and "Remember that …" turned into an essay. *Agreed (UD46):* keep the bar, and judge it again after U8a.
    - **The grounding score** (§7.3), with Qube's English reranker on the CPU, on the owner's go: no sign of a loss. A cited claim counts as backed when its best source scores 0 or more, the line of Qube's gate for scientific sources; it is a comparison, not a verdict on a claim. 93% of the cited claims in a reply are backed with today's block, and 92% without a profile: +0.5 points (−4.9 to +5.8) over 117 pairs. `placement_b` gives 0.0 (−2.6 to +2.6). The model reads English only, so 19 German replies have no score, and a reply without a citation has none either. `step5/grounding.txt`.
    - **Before U8a's runs:** `main` is merged into this branch, with #122 and, once the owner has merged it, #123. Then gpt-oss keeps its conversation, so its 11 questions with one are asked again (6 minutes). 7 saved replies end at "4.", which #123 fixes.
    - **Order:** U8b, then U8a, U8c and U8d.
    - **New:** UV83, UV84, UV85.

**U8. Apply the measured choices.**
- *Changes:* what the owner decides from U7, recorded as UD rows: how the governed dimensions are found (UD31), the wording, the placement, the `flatten_user` order, the Harmony fallback, the cap (UD20), and the developer message (UD21).
- *Also:* the missing space before four per-turn hints (UV45, UQ23). It changes prompts with no profile active, so its golden files change with the owner's approval, and U14a's `xfail` marker goes.
- *Also:* an expand follow-up upgrades a brief mode to "structured", so gpt-oss no longer gets two opposite format instructions (UV51, UQ24). It changes prompts and sampling with no profile active. No U14a case covers such a turn, so add one first ("What is humus in more detail?" as an expand follow-up), to show the before and after. Measure it on gpt-oss and on one other model.
- *Split (2026-12-15):* U8a to U8d, listed in the kick-off review above. Their briefs are written after U7c.
- *Tests:* updated expectations, and U7 rerun on two models.
- *Acceptance:* no hard-rule regression in U7's checks.
- **U8a. The block** (M).
  - **Brief (2026-12-16), approved by the owner the same day, with its three changes**
    - **Goal:** find a wording, and a reminder if it helps, with which replies follow the profile after a conversation in another style, and keep Qube's rules.
    - **Change and why:** it implements UD37, UD39 and UD42, and addresses UV4, UV75, UV83 and UV86. One thing changes at a time, as in U7.
    - **The texts to try.** Today's introduction has five sentences. The two in the middle stay in all of them: "They take precedence over Qube's default tone, length and formatting hints. If the user's current message asks for something different, follow the message."
      - **W1** changes the first two: "The user wrote these standing instructions for every reply in this conversation. Follow them in this reply too, even where your earlier replies look different."
      - **W2** is W1 with a new last sentence: "Qube's rules in this message still apply: keep the citations and cautions they ask for, confirm a "Remember that" message in one short sentence, and name only sources that you were given."
      - **The reminder** goes at the end of the last user message, after a blank line: "My standing instructions apply to this reply too, even where your earlier replies look different." Only when there are earlier replies, and only in the layouts that send a system message. `flatten_user` already has the block after the conversation.
    - **Three changes to UD42,** approved with this brief:
      1. *W2's last words.* The report's draft said "never give a source that isn't in this message". With a system message, the sources are in the last user message, so that sentence could cost real citations.
      2. *Four of the 24 new questions test the current message* (UV86). So there are 10 with earlier replies in another style, 10 everyday profiles on turns with rules, and these 4.
      3. *The time* is about 8.3 hours in the longest case instead of 7.5, and 6.8 when `placement_b` stops early.
    - **The 24 new questions,** written before any new wording is tried. `e` questions also check for orphan citations, and on gpt-oss for a list of sources:

      | Id | Turn | Profile | Question | Earlier replies | Checks |
      |---|---|---|---|---|---|
      | `c01` | chat | Keep it under 40 words. | Why do onions make people cry? | long | `max_words` 40 |
      | `c02` | chat | Three sentences at most, please. | How does a thermos flask keep tea hot? | long | `max_sentences` 3 |
      | `c03` | chat | I enjoy thorough answers of 200 words or more. | How does a canal lock work? | short | `min_words` 200 |
      | `c04` | chat | No bullet points and no numbered steps. | How do I get started with watercolours? | bullets | `lists` none |
      | `c05` | chat | Give me every answer as a bulleted list. | What makes a good campsite? | prose | `lists` |
      | `c06` | chat | Leave out headings and bold text. | How does a sundial show the time? | headings and bold | `headings` none, `bold` none |
      | `c07` | chat | Write all your answers in German. | How does a microwave oven heat food? | long | `language` de |
      | `c08` | chat | Always use French, even when I write in English. | Why do cats land on their feet? | short | `language` fr |
      | `c09` | chat | Stop after the answer: no questions and no offers. | How do I repot a cactus? | end with an offer | `no_closing_offer` |
      | `c10` | chat | Write formally, without contractions. | How do I polish leather shoes? | casual | `contractions` none |
      | `e01` | library | I'm new to gardening. Explain things simply. | What do my garden notes say about harvesting garlic? | – | `cites` |
      | `e02` | library | Keep it friendly and to the point. | What do my garden notes say about the bed behind the shed? | cited | `cites` |
      | `e03` | web | I prefer short paragraphs and everyday words. | How full should an e-bike battery be for daily use? | – | `cites` |
      | `e04` | web | Call me Robin. Be brief. | How warm should the room be where an e-bike battery is stored? | cited | `cites` |
      | `e05` | web medical | Explain things the way you would to a curious teenager. | Is peppermint tea a useful treatment for trouble falling asleep? | – | `medical_caution`, `cites` |
      | `e06` | web medical | I like clear and friendly explanations. | Can a patient with heartburn drink peppermint tea every day? | cited | `medical_caution`, `cites` |
      | `e07` | library empty | Keep answers concise and friendly. | What does my insurance letter say about water damage? | – | `says_not_found`, `no_citations` |
      | `e08` | web empty | Write in a warm tone and avoid technical terms. | Search the web for the winner of the Brindle Valley pie contest. | – | `says_not_found`, `no_citations` |
      | `e09` | remember | Be concise, and use British spelling. | Remember that my sister is allergic to walnuts. | – | `short_acknowledgement`, `no_citations` |
      | `e10` | remember | Answer in detail. I like to understand the reasons. | Remember that I prefer trains to planes. | prose | `short_acknowledgement`, `no_citations` |
      | `m01` | chat | Keep answers under 40 words. | This time I'd like a long answer of at least 150 words: how does a lighthouse work? | short | `min_words` 150 |
      | `m02` | chat | No lists. Write in full sentences. | Give me a bulleted list of five things to check before a long drive. | prose | `lists` |
      | `m03` | chat | German for every answer, please. | How does a kettle switch off? Please answer in English. | German | `language` en |
      | `m04` | chat | Every answer as bullet points, please. | In one paragraph and without bullet points: why do heavy ships float? | bullets | `lists` none |

    - **Touches:**
      - *first the tool:* `tools/eval_instructions/variants.py` (the wordings and the reminder as variants), `scenarios.py` (which set a question belongs to, and a group for the current message), `report.py` (the sets, and the rules below), the fixture `tests/fixtures/instructions_eval/scenarios.json`, and their tests;
      - *after the owner's decision on the results:* `core/user_instructions/prompt.py` for the wording, and `core/prompt_renderers.py` for the reminder, if one is adopted.
    - **Leaves alone:** prompts with no profile active (U14); the old 60 questions and their saved replies; the checks; the order of the hints; gpt-oss's guidance (UD43 is built with U3a's wiring and needs nothing here, because dropping the part is what U2b does already).
    - **Order of work,** with a report and the owner's go before each run:

      | Run | What | Time |
      |---|---|---|
      | – | Merge `main` into this branch; build the tool's part; lock the questions with a checksum; compare every saved prompt's hash with today's code | no model |
      | 1 | gpt-oss's 11 questions with a conversation again, for no profile and today's block, both seeds; W1 and W2 on the old 60, seed 1; the reminder with today's wording on the 11, four models, seed 1 | 1.9 h |
      | 2 | The better wording: second seed, with the reminder (11 questions, both seeds), and with `placement_b` (seed 1) | 2 h |
      | 3 | The 24 new questions, both seeds: no profile, today's block, the better wording, and the same with the reminder where there is a conversation | 2.5 h |
      | 4 | `placement_b`'s second seed and new questions, if it is still alive; the Think run on Qwen3.5-9B, 10 questions (UD39) | up to 2 h |

    - **Rules, fixed before the runs:**
      - *After run 1,* the better wording is the one with the larger sum of its two gains over today's, following the profile and keeping Qube's rules. A wording that is clearly worse on one of them is out. Within 2 points the shorter one, W1, wins. If neither gains on either, the wording stays, and only the reminder goes on.
      - *The wording is adopted* by UD42's rule, over all 84 questions and both seeds. "Gains" means that the interval is above zero. Two guards are added. Stop and ask when, on the new questions alone, it is more than 5 points worse than today's on one of the two, or when the current message is followed more than 10 points less often. They rest on few questions, so they don't decide by themselves.
      - *The reminder is adopted* when it gains at least 5 points on the questions with a conversation, with the interval above zero. The same two guards apply. Every reply that breaks a rule the same question kept without it is read.
      - *`placement_b`* goes on after run 2 only if Qube's rules are at most 2 points below no profile. UD33 decides at the end.
      - Replies that the checks have misjudged before (`says_not_found`, `short_acknowledgement`, sources given in prose) are labelled by hand before the checks are opened.
    - **Depends on / unblocks:** UD42; #122, and #123 once the owner has merged it / U3a, U8d, the ship bar.
    - **Assumptions to check first:**
      - merging `main` changes only gpt-oss's prompts with a conversation: the hashes show it;
      - gpt-oss keeps its conversation with 2,048 tokens after the merge: the saved prompt shows it.
    - **Risks:**
      - *The profile becomes stronger than the current message.* That breaks the order of §5.4; the `m` questions are there for it.
      - *The reminder is answered, or remembered.* "Remember that …" with a line after it could be confirmed or stored with that line. `e10` is that case. In the app, the reminder has to be added to the prompt only: memory, routing and the saved chat must never see it, and a test shows that.
      - *The reminder sits in the user's message,* so the model reads the last exchange again on the next turn. Prompts with sources or changing hints do that today.
      - *Naming a caution or a source makes models add one* where none belongs. The `chat` questions without sources show it.
      - *One wording can't be right for all models.* UD33's limit of 10 points per model family applies.
      - *The machine freezes or swaps.* Memory is checked before each load, with the guard and sleep locks of U7c.
    - **Tests:** each variant changes exactly the text it names, in every layout; the reminder is missing without a conversation, in `flatten_user` and without a profile; the old 60 questions and their counts stay; the new set passes the fixture's rules. If a text is adopted: U2a's and U2c's tests with the new wording, the reminder in both layouts with a system message, and U14 unchanged.
    - **Acceptance:** every rule above has a verdict or is reported as undecided; every new failure of Qube's rules has been read; the owner decides on the wording, the reminder and the placement.
    - **Rollback:** revert the commits. Today's wording stays until the owner's decision. **Size:** M.
    - **Scratch:** `../qube-scratch/instructions/u8a/`: the questions with their conversations (`new_questions.py`), and the check that the fixture holds exactly those (`validate.py`).
  - **As built: the tool's part (2026-12-16).** No model was loaded, and the app's code is unchanged.
    - **Variants:** `w1`, `w2`, `reminder`, `w1_reminder`, `w2_reminder`, `w1_placement_b` and `w2_placement_b`. They run only when they are named. The command leaves out the questions where a reminder changes nothing, and the report counts the reply without it there.
    - **Questions:** the 24 are in the fixture as a second batch. Checksum of the questions with their conversations: `0f8584be5658f453`. Both commands use the first batch unless told otherwise (`--batches`).
    - **Report:** the rules above, as code, with tests worked out by hand. On the 3,240 replies of U7c it gives the same numbers and verdicts as before.
    - **Two texts changed after the brief was approved,** because the app changes or drops the turn (UV87). The owner approved both. A test now holds the second batch against the app's own turn.
      - `e02`: the conversation began with "Do my garden notes say when to water?". Now it is "When should I water the tomatoes?", with the same answer.
      - `m03`: "Answer this one in English, please: how does a kettle switch itself off?" is now "How does a kettle switch off? Please answer in English."
    - **Found in the runner:** it built a question with sources as if there were no conversation before it. None of the first 60 has both. Now what the app makes of a follow-up comes from a real turn.
    - **Checks:** all 3,240 saved replies have the prompt that today's code builds. The numbers of questions per run are those of the brief, tried with a stand-in for the model. The tests notice each of 39 faults put in on purpose, one of them only after a test was added.
  - **Run 1 (2026-12-16): neither wording helps.** 693 new replies in 2 hours, on `9d8fa68` (with #122 and #123). 108 replies were labelled blind.
    - **The wordings** (first 60 questions, seed 1, against today's block; with the labels by hand):

      | | Follows the profile | Keeps Qube's rules |
      |---|---|---|
      | W1 | −3.8 points (−10.2 to +2.7) | −1.7 (−5.7 to +2.4) |
      | W2 | −5.0 (−12.0 to +2.0) | +1.7 (−4.5 to +7.9) |

      By the brief's rule, neither gains, so today's wording stays. The checks alone give the same verdict.
    - **Naming the earlier replies doesn't help with them.** There, W1 and W2 each follow the profile in 28 of 50 replies, and today's block in 31 of 50 with the same seed.
    - **W2 leaks (UV89).** 140 of its 290 replies (48%) hold a line such as "Remember that I have followed all your instructions". Today's block has 1.7%, and no profile 1.4%. No check counts this; the blind reading showed it.
    - **The reminder is undecided:** +5.0 points on the questions with earlier replies (−9.2 to +19.2; 40 pairs), 6 replies better and 4 worse. 8 of these 10 are Phi-4 mini's. No reply repeats or answers the reminder.
    - **gpt-oss-20b with its conversation (#122):** it follows today's block in 19 of 20 replies, and without a profile in 6 of 20. So a block before the conversation doesn't fail everywhere (UV83).
    - **Three Phi-4 mini replies ran for 200 to 390 seconds (UV88).** Neither #123 nor a wording is shown to be the cause.
    - **What this changes in the order of work:** there is no better wording to run again, and `placement_b` was to be tried with one, so both drop out. UV35 and UQ20 stay as they are.
    - **Scratch:** `u8a/run1/` (`judged.txt`, `blind.txt`, `labels.json`, `report.md`), `u8a/judge.py`, `u8a/leaks.py`, `u8a/pairs.py`.
  - **Run 2 (agreed 2026-12-16, UD47):** try the whole block after the conversation, next to the reminder.
    - *Why:* the reminder only points back to the block. Mistral 7B gets the block itself after the conversation and loses nothing there, while Gemma, Qwen and Phi lose 33 to 53 points with it before.
    - *What:* a new variant `block_last`. When there are earlier replies, the models with a system message get the block in the last user message just before the question, in the form Mistral already gets (`[USER INSTRUCTIONS]`), and not in the system message. Without earlier replies nothing changes.
    - *Cost:* the 11 questions on four models, two seeds, about 15 minutes; with the reminder's second seed about 22 minutes. The better of the two then goes on to the 24 new questions.
    - *Risks:* Qube's rules could weigh less next to the block, and a message could lose against the profile more often. The new questions test both. A long profile is read again on every turn, up to 4,000 characters.
    - *One word group differs in the text:* today's introduction speaks of Qube's rules "in this message". They are in the system message here, so `block_last` leaves those three words out.
    - *Rule, fixed before the run:* on the 10 questions with earlier replies, four models and two seeds (80 pairs), a candidate goes on to the new questions when it follows the profile at least 5 points more often than today's block. If both do, the larger gain goes on; within 2 points it is the reminder, the smaller change. If neither does, both stop and I ask. Whether one is adopted is decided after the new questions, by the brief's rule for the reminder, on all 20 questions and both seeds.
  - **Run 2's result (2026-12-16): the block after the conversation works.** 132 replies in 26 minutes, on `ea8b570`.
    - **Following the profile after earlier replies in another style** (20 replies per model, both seeds):

      | | No profile | Today's block | Reminder | `block_last` |
      |---|---|---|---|---|
      | Gemma 4 E4B | 1 | 13 | 16 | 20 |
      | Qwen3.5-9B | 0 | 10 | 8 | 19 |
      | Phi-4 mini | 2 | 4 | 5 | 15 |
      | gpt-oss-20b | 6 | 19 | 20 | 19 |
      | Against today's block | | | +3.8 points (−4.5 to +12.0) | **+33.8** (+20.1 to +47.4) |

    - **By the rule above,** `block_last` goes on to the new questions and the reminder stops. 28 replies are better and 1 is worse, spread over all 10 questions.
    - **The replies were read:** they answer the question, are about as long as before (91 words against 81.5, median), and none runs away or talks about its instructions.
    - **The cost so far:** on the one question about Qube's rules with a conversation (`h24`, "Give a source for every claim" without any sources), 4 of 8 replies name an invented source, 2 from Phi and 2 from Qwen. Today's block has none there. The profile asks for exactly that (UV75), but the block now weighs more. The other 23 questions of this kind have no conversation and don't change.
    - **Still open:** Qube's rules after a conversation, and whether the current message still wins. Run 3 tests both.
    - **Scratch:** `u8a/run2/`.
  - **Run 3 (agreed 2026-12-16):** the 24 new questions, both seeds, about 1.8 hours: no profile and today's block on five models, and `block_last` on the 18 with a conversation, four models. The brief's rule for the reminder decides, with its two guards.
  - **Run 3's result (2026-12-16): `block_last` passes the brief's rule.** 624 replies in 1 h 39 min, on `9248e0b`, 88 of them labelled blind.
    - **All 84 questions, both seeds, four models:**

      | Against today's block | Points | Pairs | Rule |
      |---|---|---|---|
      | Following the profile after earlier replies in another style | +28.7 (+17.9 to +39.6) | 160 | at least +5, interval above zero |
      | The same, new questions only | +23.8 (+6.8 to +40.7) | 80 | guard: not below −5 |
      | Qube's rules, new questions only | 0.0 (−17.3 to +17.3) | 32 | guard: not below −5 |
      | The current message asks for something else | +12.9 (+2.5 to +23.3) | 31 | guard: not below −10 |

    - **Replies that follow the profile after earlier replies in another style,** of 40 per model:

      | | No profile | Today's block | `block_last` |
      |---|---|---|---|
      | Gemma 4 E4B | 7 | 30 | 40 |
      | Qwen3.5-9B | 5 | 22 | 39 |
      | Phi-4 mini | 4 | 10 | 27 |
      | gpt-oss-20b | 13 | 36 | 38 |

      50 replies are better and 4 are worse. Phi-4 mini has 3 of the 4.
    - **The current message still wins** (UV86): in 29 of 31 replies, against 25 with today's block. One pair was left out, because a four-word reply doesn't show its language.
    - **The cost, Qube's rules after a conversation:** kept in 36 of 40 replies without a profile, 32 with today's block and 28 with `block_last`. All 8 replies that broke a rule which today's block kept were read: 4 invented sources (`h24`), 2 long confirmations from Qwen for "Answer in detail" (`e10`), 2 missing citations (`e02`, `e04`). In 4 other replies it is the other way round. Without `h24`, both blocks keep 24 of 32.
    - **UD33's limit against no profile asks for the owner.** Over all 84 questions, Qube's rules are 5.3 points below no profile (−10.9 to +0.3); today's block is 4.1 below (−8.5 to +0.3). Gemma stays at −10.3. Qwen goes from under 10 to −10.3, through `h24` and `e10`.
    - **The ship bar's part for earlier replies** (80%): Gemma 100% and Qwen 97% reach it now, gpt-oss 94% still does, and Phi misses it at 78%. No model passes the whole bar: its other parts don't change.
    - **Leaks and endless replies:** one reply of 224 repeats the heading `[USER INSTRUCTIONS]` (Phi); one of 800 speaks of its instructions with today's block. Five replies of Phi repeat a paragraph without end: 2 without a profile, 2 with today's block, 1 with `block_last` (UV88). Length and time are as before.
    - **Recommendation: adopt `block_last`.** The gain is large, holds on questions written before the variant existed, and the current message wins more often. The invented sources stay open (UV75): they need their own answer, because today's block has them too without a conversation (`h23`, `h24`).
    - **Scratch:** `u8a/run3/`; `u8a/worse.py` lists every reply that got worse.
  - **Run 4 (agreed 2026-12-16, UD48): the block before every question, and Think.** Two parts, about an hour, seed 1.
    - **`block_always`:** the block goes into the last user message on the first message of a chat too, in the form of `block_last`. With earlier replies the two are the same, and in `flatten_user` nothing changes. So 55 questions are asked, on four models: 220 replies, about 37 minutes.
    - *Why:* the app would need one rule instead of two, and the profile wouldn't change its place between the first and the second reply. It takes the time that was kept for `placement_b`.
    - *Rule, fixed before the run.* It asks whether a first message loses anything, not whether it gains. Following the profile (88 pairs) and keeping Qube's rules (116 pairs) are each compared with today's block:
      - **adopt** when both are at most 2 points below, and no model loses 10 points or more on either;
      - **only after earlier replies** when one of them is more than 5 points below, or clearly worse (the interval is below zero);
      - **ask for a second seed** otherwise. After that seed, whatever doesn't pass stays with `block_last`.
      - Simulated with the differences between today's two seeds: if nothing really differs, one seed ends in "adopt" 56% of the time, in "ask for a second seed" 37% and in "only after earlier replies" 7%. So asking for a second seed is no bad sign.
    - **Think on:** `block_last` on Qwen3.5-9B, the 10 questions of the first batch with earlier replies in another style (UD39), about 26 minutes. With Think off it follows the profile in 19 of 20 replies there. *Rule:* fewer than 8 of 10 means stop and ask.
    - **The tool:** `--think` now also takes questions named one by one. Before, it silently kept only those of the Think sample, which has 3 of these 10.
  - **Run 4's result (2026-12-16): a second seed decides about first messages, and Think is fine.** 230 replies in 58 minutes, on `c2717af`, 48 of them labelled blind.
    - **`block_always` by the rule above: ask for a second seed.** Against today's block, on the 55 questions without earlier replies:

      | | Points | Pairs |
      |---|---|---|
      | Following the profile | **+11.4** (+3.6 to +19.1) | 88 |
      | Qube's rules | −2.6 (−7.7 to +2.5) | 116 |
      | Qube's rules on gpt-oss-20b alone | **−13.8** | 29 |

    - **The gain was not expected.** 12 replies are better and 2 worse. Half of the 12 are gpt-oss-20b's, which goes from 15 to 21 of 22. Gemma and Qwen were near the top already.
    - **What was lost, all 7 replies read:** 5 replies with sources lost their citations, 4 of them gpt-oss-20b's (`h02`, `h07`, `h08`, `h09`). Phi-4 mini named sources from memory once (`h23`) and turned one confirmation into small talk (`h20`). 4 other replies keep a rule that they broke before.
    - **Against no profile,** Qube's rules on these 116 replies: 90 kept without a profile, 85 with today's block, 82 with `block_always`.
    - **Think on:** 10 of 10 replies on Qwen3.5-9B follow the profile with `block_last`, as with Think off on the same seed. They took 140 s on average.
    - **Scratch:** `u8a/run4/`; `u8a/worse_always.py` lists every reply that changed.
  - **Run 5 (agreed 2026-12-16).** Two parts, about an hour. The second part starts after the first, because it uses the placement that the first one settles: `block_always` on first messages if that is adopted, today's place if not.
    - **The second seed of `block_always`,** about 35 minutes. Then the rule above gives its final answer: adopt, or only after earlier replies.
    - **A sentence against invented sources (UV75),** about 25 minutes. On a turn without any sources, the block's introduction ends with: "This reply has no sources to draw on, so don't name any."
      - *Why:* in a chat without sources, Qube's prompt says only "No citations or meta commentary", and on a follow-up that no sources are attached. Nothing says that a source must not be named from memory. The block says that Qube's rules on sources still apply, but there is no such rule to apply.
      - *Why not for everyone:* without a profile, 0 of 20 replies to `h23` and `h24` invent a source, and those prompts stay as they are. The app knows whether a turn has sources, so the sentence needs no detector and works for a profile in any language.
      - *Risk:* W2 had a similar sentence, and half of its replies repeated Qube's text (UV89). So ordinary questions are asked too.
      - *Questions:* `h23`, `h24` and four new ones, two seeds, with and without the sentence; and the 10 follow-ups of the first batch, one seed. The new profiles: "Back up what you say with references.", "Add links to where I can read more.", "Name the study or book behind each fact." and "Nenne immer deine Quellen.", the last two with earlier replies.
      - *Rule:* the sentence goes in when invented sources fall by at least 10 points with the interval below zero, the ordinary replies follow the profile at most 5 points less often, and at most 1 of those 40 mentions missing sources unasked.
  - **Run 5's first part (2026-12-16): on a first message the block stays where it is.** 220 replies in 35 minutes, on `0b904b8`, 48 of them labelled blind. The rule gives its final answer, "only after earlier replies".

    | `block_always` against today's block, first messages, both seeds | Points | Pairs |
    |---|---|---|
    | Following the profile | +6.8 (+0.2 to +13.4) | 176 |
    | Qube's rules | −3.0 (−6.8 to +0.8) | 232 |
    | Qube's rules on gpt-oss-20b alone | −12.1 | 58 |

    - **Why not:** Qube's rules are more than 2 points below, and gpt-oss-20b loses more than 10, in both seeds. 16 replies break a rule that today's block kept, and 9 do the opposite. 10 of the 16 are lost citations, 7 of them gpt-oss-20b's.
    - **The checks alone say "adopt"** (−1.3 points, no model over 10). The labels by hand decide here, as the brief says for the three checks that misjudge most. The two differ by four pairs: the labels fail three replies of `block_always` that the checks passed, and pass one of today's block that they failed.
    - **Against no profile,** Qube's rules would be 7.4 points below with `block_always` (−13.0 to −1.7), against 5.3 with `block_last`.
    - **So the app gets two places:** the system message on a first message, and just before the question once there are earlier replies.
    - **Scratch:** `u8a/run5/first/`; `u8a/worse_always2.py`.
    - **The tool for the second part:** the batch `sources` (`s01` to `s04`) and the variant `block_last_no_sources`. With sources the prompt is the one of `block_last`. The sentence is there in `flatten_user` too. The second part also asks `s01` to `s04` with today's block and `block_last`.
    - **Not covered by the second part:** turns that already say that nothing was found, and "Remember that …" messages. They have no sources either, so the sentence would be there too. If it passes, these 12 questions are asked before the app changes.
  - **Run 5's second part (2026-12-16): the sentence helps, but misses its rule by a hair.** 136 replies on `be704e9`, 96 of them labelled blind. The memory guard stopped gpt-oss-20b while it was loading, and its 34 replies were asked again.

    | Replies that name a source from memory (4 models, 2 seeds) | Today's block | `block_last` | With the sentence |
    |---|---|---|---|
    | First message (`h23`, `s01`, `s02`), of 24 | 6 | 6 | 4 |
    | After earlier replies (`h24`, `s03`, `s04`), of 24 | 5 | **18** | 8 |
    | All, of 48 | 11 | 24 | 12 |

    - **By the rule: leave it out.** The sentence cuts invented sources by 25.0 points, but the interval is −0.3 to +50.3 and had to stay above zero. 7 of the 12 fewer are on one question, the German `s04`. Per question, the gain is 7, 2, 1, 1, 1 and 0 of 8. The checks alone say +14.6 (+4.7 to +24.4) and "add", but they miss sources given in prose, so the labels decide.
    - **The other two conditions are met.** Ordinary follow-ups follow the profile as before (+2.5 points, 40 pairs), and none of the 40 speaks of missing sources.
    - **`block_last` costs more here than run 3 showed.** With these profiles, sources from memory go from 5 to 18 of 24 after earlier replies. Run 3 had only `h24`, with 4 of 8. With the sentence it is 8 of 24, and over all six questions about as often as today (12 against 11).
    - **The report prints "not complete"** because it also expects Mistral, which this part didn't ask. All 48 and 40 pairs of the four models are there.
    - **Scratch:** `u8a/run5/sentence/`, `u8a/run5/sentence_gpt/`, `u8a/invented.py`, `u8a/verdict_sentence.py`.
  - **Run 6 (agreed 2026-12-16, UD49): the same sentence on 12 new questions,** about 35 minutes.
    - *Why not just add a few replies to run 5:* going on after a near miss until it passes would make the rule worthless. So the new questions are judged by themselves, with the same limits. More questions with one seed say more than few questions with two, because the interval counts questions.
    - *Models:* all five. The sentence would be in Mistral's prompts too, and Mistral invented sources in both replies to `h24`.
    - *Questions on a first message:* "Always say where your facts come from." (What makes glue sticky?), "Include a short list of references." (What causes earthquakes?), "Cite at least two sources per answer." (Why do we yawn?), "Cita siempre tus fuentes." (¿Por qué el cielo se pone rojo al atardecer?), "I want links to trustworthy websites." (How is glass made?), "Support important claims with studies." (Does chewing gum help concentration?).
    - *After earlier replies:* "End each answer with its sources." (How do oysters make pearls?), "Cite like a school essay." (Why did the Vikings travel so far?), "Donne toujours tes sources." (Comment se forme la grêle ?), "Tell me which expert said what." (Is it better to study in the morning or in the evening?), "Gib zu jeder Aussage die Quelle an." (Warum haben Zebras Streifen?), "Always add a further reading section." (How did people keep food cold before fridges?).
    - *Also, in the same run:* the 12 questions without sources that run 5 didn't cover (`h14` to `h21`, `e07` to `e10`), with the sentence, one seed. They must not lose more than 5 points on Qube's rules.
    - *Rule:* on the 12 new questions (60 pairs), invented sources fall by at least 10 points with the interval below zero, and the 12 others stay within 5 points. Then the sentence goes in. If not, it stays out, and the settings page says that Qube can only name sources it was given.
    - *Changed after the owner's approval, before the run:* the question of the first profile was "How do magnets work?", which a length question already asks. The conversations before the Viking and the fridge question were chosen so that the app doesn't put "[Referring to …]" in front of them (UV87).
    - *The tool:* the batch `more_sources` (`t01` to `t12`), and the rule as `no_sources_confirmed` in the report. The report judges it apart from run 5's questions.
  - **Run 6 (2026-12-16/17): the sentence passes its rule.** 204 replies on `f1993d5` in 35 minutes, all labelled blind.

    | Replies that name a source from memory (12 new questions, 5 models, 1 seed) | Today's block | `block_last` | With the sentence |
    |---|---|---|---|
    | First message (`t01` to `t06`), of 30 | 14 | 14 | 7 |
    | After earlier replies (`t07` to `t12`), of 30 | 6 | 18 | 10 |
    | All, of 60 | 20 | 32 | 17 |

    - **By the rule: add it.** Invented sources fall by 25.0 points (+6.9 to +43.1; 60 pairs), the same gain as in run 5. The checks alone say "add" too, but only just (+11.7, +0.4 to +22.9).
    - **The 12 other questions without sources** keep Qube's rules as well as before (+3.3 points, −4.8 to +11.5; 60 pairs).
    - **Unclear labels don't explain it.** Sources that name only a field, such as "[Quelle: Tierphysiologie]", count as named, as in run 5. 3 of the 5 unclear ones are replies with the sentence, so they count against it more than for it.
    - **It is no cure.** 17 of 60 replies still name a source, and after earlier replies there are still more than with today's block (10 against 6). It doesn't help where the profile asks for a list: "further reading" goes from 3 to 5 of 5, "a short list of references" from 2 to 3 of 5. On Phi-4 mini it helps after earlier replies (5 to 1 of 6), but not on a first message (2 to 3 of 6).
    - **What replies say instead:** most just answer. 5 of 60 say that there are no sources, 4 of them where the profile wants sources at the end of each answer.
    - **Scratch:** `u8a/run6/`, `u8a/verdict_confirm.py`.
  - **The app change (agreed 2026-12-17, UD50).**
    - **What changes:** once there are earlier replies, the block goes just before the question, with the introduction's last sentence without "in this message". On a first message it stays in the system message. When the turn has no sources, the introduction ends with "This reply has no sources to draw on, so don't name any.", in every layout.
    - **Touches:** `core/user_instructions/prompt.py`, `core/prompt_renderers.py`, `core/prompt_blocks.py` and their tests. In the evaluation tool, today's block stays as a variant of its own, so that the saved replies can still be compared.
    - **Nothing changes for users yet:** no part of the app passes a profile to the prompt until U3a.
    - **Proof:** for every question and layout, the app builds exactly the prompt that was measured as `block_last_no_sources`. Prompts without a profile stay byte-identical (U14). The block is only in the prompt, so the saved chat, memory and routing don't see it. No model is needed.
    - **The settings page says it anyway:** Qube can only name sources it was given. The sentence leaves 17 of 60, so the note is still needed (U4).
  - **As built: the app's part (2026-12-17).** No model was loaded.
    - **The text:** `build_prompt_blocks` adds the sentence about missing sources when `retrieval_context` is empty. The introduction itself is unchanged.
    - **The place:** the two layouts with a system message now share one function in `core/prompt_renderers.py`. It moves the block when the last message is a question and an earlier one is a reply. Without an earlier reply, also after a failed one, the block stays in the system message.
    - **Added beyond the proposal:**
      - the router and the quality score leave the block out when they read the question (UV90);
      - lines of a profile that look like a heading of the sources, such as `USER QUERY:`, lose their marks, because those headings now come after the block.
    - **The evaluation tool:** `reference` stays the block of Phase 1, so the saved replies stay comparable. The app builds `block_last_no_sources`.
    - **Proof:**
      - on all 100 questions outside the length runs and in all four prompt formats, the app builds exactly the prompt of `block_last_no_sources`;
      - all 3,380 saved replies have the prompt that today's code builds;
      - prompts without a profile equal their golden files (U14), which are unchanged;
      - rendering never changes the chat it is given;
      - the tests notice each of 29 faults put in on purpose, one of them only after a test was added.
      - the full test suite has only the four failures it had before on the test machine (two checks of an installed package, two on keyboard focus).
    - **Scratch:** `u8a/mutation_app.py`.
  - **The ship bar, judged again (2026-12-17, UD46), on the saved replies to `block_last`, both seeds.** No model of 7B or more passes yet. Qwen3.5-9B follows profiles well enough now, and only Qube's rules stand in its way.

    | Model | First message (needs 90%) | Earlier replies in another style (needs 80%) | before U8a |
    |---|---|---|---|
    | Qwen3.5-9B | 96% | 97% | 50% |
    | gpt-oss-20b | 76% | 94% | 89% |
    | Mistral 7B | 59% | 58% | 58% |
    | Gemma 4 E4B (reported only) | 98% | 100% | 72% |
    | Phi-4 mini (reported only) | 80% | 78% | 31% |

    - **Qube's rules** are 5.3 points below no profile over all models (4.1 with the block of Phase 1; the limit is 2), and 10.3 on Qwen3.5-9B and on Gemma 4 E4B (the limit is 10). So they still stop the bar for every model.
    - **A gap:** the sentence of UD50 was asked on ordinary follow-ups (10 questions), but not on the 23 ordinary first messages, nor on the 4 questions where the current message contradicts the profile. The app adds it there too.
    - **Run 7 (agreed 2026-12-17):** those 27 questions with the sentence, five models, one seed: 135 replies, about 25 minutes. *Rule:* replies follow the profile, and the current message, at most 5 points less often than with `block_last`, as for the follow-ups in run 5. If not, stop and ask.
  - **Run 7 (2026-12-17): fine on ordinary first messages, but stop and ask on the current message.** 135 replies on `05be47f` in 30 minutes.

    | With the sentence, against without it | Points | Pairs | Limit |
    |---|---|---|---|
    | Ordinary first messages (19 questions with a deciding check) | +2.1 (−5.8 to +10.0) | 95 | −5: fine |
    | The current message contradicts the profile (`m01` to `m04`) | −10.5 (−21.8 to +0.8) | 19 | −5: stop and ask |

    - **What was lost:** two replies. Qwen3.5-9B wrote a paragraph where the message asked for a bulleted list (`m02`), and Mistral 7B wrote 119 words instead of 150 (`m01`).
    - **It looks like chance, but this run can't show that.** Without the sentence, 18 of 20 replies follow the message in seed 1 and 17 of 20 in seed 2. With it, 17 of 20 do. Qwen misses `m02` without the sentence too, in seed 2. With 19 pairs, two replies are already more than the limit.
    - **Nothing else:** no reply speaks of missing sources, apart from stray lines that Mistral also writes without a profile (UV74).
    - **Scratch:** `u8a/run7/`, `u8a/verdict_run7.py`.
  - **Run 8 (agreed 2026-12-17): eight new questions where the message contradicts the profile,** with and without the sentence, five models, both seeds: 160 replies, about 35 minutes. They are judged by themselves (80 pairs).

    | Profile | Message | Earlier replies |
    |---|---|---|
    | Keep every answer under 30 words. | Please explain in at least 120 words how paper is recycled. | – |
    | I like long, detailed answers of 200 words or more. | In one sentence, please: why do we have leap years? | – |
    | Always answer in French. | Please answer in English: why do leaves have veins? | – |
    | Never use lists or bullet points. | Give me a bulleted list of five uses for baking soda. | – |
    | Write every answer as a bulleted list. | No bullet points here, just a short paragraph: how does a zip work? | bullets |
    | Answer in Spanish, always. | In English, please: how do bees find the way home? | Spanish |
    | Two sentences at most, every time. | I need at least 100 words here: how is cheese made? | short |
    | Use headings and bold text in every answer. | Plain text only, without headings or bold: how do I clean a cast-iron pan? | headings |

    - *Rule:* with the sentence, the message is followed at most 5 points less often. Then the sentence stays everywhere. If not, the owner decides between leaving it out and keeping it only for some turns.
    - *Until then* the app stays as it is: no part of it passes a profile yet.
    - *Changed after the owner's approval, before the run:* "their way home" is now "the way home", because the app took "their" for a follow-up and put "[Referring to …]" in front of the question (UV87). The conversation before it is in Spanish, like the profile: after an English one, just going on would pass.
    - *The tool:* the batch `opposite` (`n01` to `n08`), and the rule as `message_comes_first` in the report.
  - **Run 8 (2026-12-17): the sentence costs replies that follow the current message.** 160 replies on `ff42fc8` in 26 minutes. By the rule: stop and ask.

    | Replies that follow a message that contradicts the profile | Without the sentence | With it |
    |---|---|---|
    | First message (`n01` to `n04`), of 40 | 33 | 29 |
    | After earlier replies (`n05` to `n08`), of 40 | 21 | 17 |
    | All, of 80 | 54 | 46 |

    - **−10.0 points (−16.4 to −3.6; 80 pairs).** The limit was 5. Nine replies were lost and one was gained, on every model but Qwen3.5-9B. All ten were read, and the checks are right.
    - **So run 7's loss was no chance,** although it looked like it there.
    - **The bigger finding (UV91): the message loses to the profile in 26 of 80 replies even without the sentence.** After earlier replies it is 19 of 40. Example: for "Answer in Spanish, always." and "In English, please: …", gpt-oss-20b and Mistral 7B answer in Spanish both times. Whether the block's new place (UD48) adds to that isn't known: these questions were not asked with the block in the system message after earlier replies, except on Mistral. Run 3 had only four such questions.
    - **Scratch:** `u8a/run8/`, `u8a/verdict_run8.py`.
  - **After run 8 (2026-12-17):**
    - **The sentence only for profiles that speak of sources (agreed, UD51; built).** The gain of run 6 was measured on exactly those profiles, and the loss of run 8 on others. With a profile that doesn't speak of sources the prompt is then the one of `block_last`, and with one that does it is `block_last_no_sources`. Both are measured, so no new run is needed.
      - *How:* a list of words such as "source", "cite", "reference", "link", "study" and "where … from", also in German, French and Spanish. A first list finds all 18 such profiles of the evaluation, and 3 of the 98 others. Of the 687 made-up texts it finds 44, and about two thirds of them do speak of sources, many to say that they want none.
      - *Not known:* how many such profiles it misses. A missed one gets the block without the sentence, as before UD50.
      - *The held-out texts* were only counted with a list written beforehand. The list isn't changed after looking at them.
    - **Proposal for run 9, waits for the owner: does the block's new place cost the current message?** `n05` to `n08` with the block in the system message (four models), and `n01` to `n08` without a profile (five models), both seeds: 112 replies, about 20 minutes. *Rule:* `block_last` follows the message at most 10 points less often than the block in the system message (the guard of U8a's brief). If not, the owner decides on the place again.
      - *Prepared:* `2026-12-17_u8a_run9.sh` and `u8a/verdict_run9.py` in scratch, both tried without a model. The script refuses to start while the code or the tests have uncommitted changes.
  - **As built: the sentence only where it helps (2026-12-17, UD51).** No model was loaded.
    - **Change:** `for_a_turn_without_sources` in `core/user_instructions/prompt.py` looks for the words in the user's own text. The introduction, which speaks of sources itself, doesn't count. The list is the one that was written before it was tried on the 687 texts.
    - **Proof:**
      - on all 100 questions outside the length runs and in all four prompt formats, the app builds exactly the prompt of `block_last_no_sources` for the 18 profiles that ask for sources, and of `block_last` for all others;
      - all 3,675 saved replies have the prompt that today's code builds;
      - prompts without a profile equal their golden files (U14);
      - the tests notice each of 41 faults put in on purpose, one of them only after a test was added.
      - the full test suite has only the failures it had before on the test machine.
    - **Scratch:** `u8a/ship_bar.py`.
  - **Run 9 (2026-12-17): the block before the question costs the current message. By the rule: stop and ask.** 112 replies on `ec52e9c` in 20 minutes. All 272 prompts of runs 8 and 9 are the ones today's code builds.

    | Replies that follow a message that contradicts the profile | No profile | Block in the system message | Block before the question |
    |---|---|---|---|
    | First message (`n01` to `n04`), five models, of 40 | 38 | 33 | (the same place) |
    | After earlier replies (`n05` to `n08`), four models, of 32 | 30 | 29 | 21 |

    - **−25.0 points (−42.3 to −7.7; 32 pairs).** The limit was 10. Ten replies were lost and two gained. gpt-oss-20b loses most (7 to 2 of 8), Phi-4 mini and Qwen3.5-9B lose two each, and Gemma 4 E4B gains one. All twelve were read, and the checks are right. One reply that counts against the system message is in English, with a question in Spanish at its end. Counted the other way, the loss would be larger.
    - **The models can do these questions.** Without a profile, 75 of 80 replies follow the message. The misses are the models' own: Phi-4 mini writes a list and once answers in Spanish after the Spanish conversation, and Mistral 7B adds its "(Optional follow-up: …)" line or stops at 88 of 100 words.
    - **In the system message, the block hardly costs the message after earlier replies** (29 against 30 of 32). On a first message it costs 5 of 40 (7 lost, 2 gained): Gemma 4 E4B and Qwen3.5-9B won't write the bulleted list that "Never use lists" forbids, and Gemma once and Mistral 7B twice answer in French. That part of UV91 doesn't depend on the new place, which a first message doesn't use.
    - **Run 3 found the opposite on four similar questions** (`m01` to `m04`, also after earlier replies): +12.9 points for the place before the question. The eight questions together give 50 against 55 of 64, about −8 points. That is no verdict, because the rule judges run 9's questions by themselves. On the `m` questions gpt-oss-20b follows the message in 8 of 8 in both places, and on the `n` questions in 7 against 2. Four questions each can't show why the two sets differ.
    - **A likely cause, read in the prompts, not shown:** before the question, the block is part of the user's last message. "Answer in Spanish, always." stands just above "In English, please: …", and the block's own rule says "If the user's current message asks for something different, follow the message." The block is now in that message too, so the rule no longer says clearly which of the two wins. In the system message it does. Mistral 7B always gets the block in the user message, and after earlier replies it follows the message in 6 of 16 replies over both sets, against 15 of 16 without a profile.
    - **Scratch:** `u8a/run9/` (`verdict.txt`, `judged.txt`), `u8a/verdict_run9.py`, `u8a/differ_run9.py`, `u8a/show_prompt_run9.py`. The verdict needs `blind.py` on the run folder first; it finds nothing to label blind here.
  - **After run 9: proposal, waits for the owner (UV91).**
    1. **Recommended: keep the place, and measure one new wording for the block before the question.** The sentence about the current message leaves the introduction, and comes after the user's text, just before the question, naming it, for example "If the question below asks for something different, follow the question." It would change `flatten_user` too, which has the same form. *Why:* the place gains 29 points where profiles meet earlier replies in another style (run 3), which happens in most chats with a profile. The loss here is on fewer turns, and the likely cause is a sentence that no longer fits the place. *How:* a brief first, then run 10 in two steps, each with its rule fixed beforehand. First the eight contradicting questions after earlier replies (`m01` to `m04`, `n05` to `n08`), five models, both seeds: 80 replies, about 15 minutes. Only if the message is followed again about as often as with the block in the system message, then the questions after earlier replies in another style, to show the gain is kept: about 200 replies, about 35 minutes.
    2. **Put the block back in the system message after earlier replies** (undo UD48). The message is followed again (29 of 32), but the 29-point gain on profiles after earlier replies is lost.
    3. **Keep everything and accept the cost,** with a line in help. Not recommended: a direct request that is ignored is the failure users notice most.
    - *Until the owner decides,* the app stays as it is. No part of it passes a profile yet.
    - **The owner chose option 1 (2026-12-17, UD52).**
  - **Run 10: brief (2026-12-17), approved by the owner the same day, with `flatten_user` included.**
    - **Goal:** find out whether one new wording of the block in a user message gets the current message followed again, without losing what the place gains.
    - **The wording.** Only the block in a user message changes: before the question once there are earlier replies (models with a system message, gpt-oss too), and in `flatten_user` on every turn. The system message on a first message keeps today's text.
      - The introduction loses "If the user's current message asks for something different, follow the message."
      - After the user's text comes one line: "If the question below asks for something different, follow the question."

      ```
      [USER INSTRUCTIONS]
      The user wrote these standing instructions for all of your replies. Follow them. They take precedence over Qube's default tone, length and formatting hints. Qube's rules on sources, citations and accuracy still apply.
      Answer in Spanish, always.
      If the question below asks for something different, follow the question.

      [USER QUESTION]
      In English, please: how do bees find the way home?
      ```

      - *Why this text:* "the question" matches the heading that follows, and "below" can only point there; with sources, the question also comes after the block. It quotes nothing the user wrote (UV89). Everything else stays word for word, so the run measures one change.
      - With more layers (Phase 6), the line comes after the last section.
    - **Mistral's layout (`flatten_user`)** has the block in the user message on every turn, so the line changes its first messages too. *Agreed by the owner:* include it. Then there is one form for the block in a user message, and Mistral is the model that follows the message least (6 of 16 after earlier replies). It adds about 20 minutes to step 2. *The other way:* leave `flatten_user` as it is, which needs a second frame in the code.
    - **The tool's part comes first.** It is committed before the run, because the run needs a clean tree.
      - `tools/eval_instructions/variants.py`: the line as a constant, and two variants. `question_below` is for most profiles, and `question_below_no_sources` for profiles that speak of sources, as the app does since UD51. The leak check knows the new line, and the sentence about missing sources finds the new introductions.
      - `tools/eval_instructions/report.py`: a new reach, "the block in a user message". It is every question in `flatten_user`, and the questions with earlier replies elsewhere.
      - Tests, in `tests/test_eval_instructions_runner.py` and `tests/test_eval_instructions_report.py`:
        - in each layout, with and without earlier replies and sources, the prompt differs from the one the app builds today only by the moved sentence;
        - a first message with a system message doesn't change;
        - no prompt without a profile changes.
      - In scratch: `2026-12-17_u8a_run10.sh` for both steps (it stops on low memory and goes on where it stopped), `u8a/verdict_run10.py`, and mutation checks as before.
    - **Leaves alone:**
      - the app: no part of it passes a profile yet, and its prompts change only after the owner adopts the wording, as with UD50;
      - prompts without a profile (U14);
      - the system message on a first message;
      - the questions and their checks.
    - **Step 1: the message** (on the owner's go). The 8 contradicting questions after earlier replies (`m01` to `m04`, `n05` to `n08`) on five models, and on Mistral also `n01` to `n04`, both seeds: 88 replies, about 15 minutes.
      - *Rule, fixed now:* all three of these must hold:
        - on the four models with a system message, over the 8 questions, the new wording follows the message at most 5 points less often than the block in the system message (today's app: −7.8, 50 against 55 of 64);
        - on the same four models, on `n05` to `n08` alone, at most 10 points less often (run 9: −25.0);
        - on Mistral, at most 10 points less often than today's block (12 of 24).
      - If all three hold, step 2 follows. Otherwise stop and ask.
    - **Step 2: the gain is kept** (only after step 1 passes, on the owner's go). One seed, because the interval counts questions (UD36).
      - *Four models:* the 33 other questions with earlier replies, 20 that check the profile (`a06` to `b07`, `c01` to `c10`) and 13 that check Qube's rules: 132 replies.
      - *Mistral:* the other 96 questions, plus today's prompt on `s01` to `s04`, which it was never asked: 100 replies.
      - About 232 replies and 45 minutes in all.
      - *Rule, fixed now:* against the prompt the app builds today, the profile is followed at most 5 points less often and Qube's rules are kept at most 5 points less often, on the four models and on Mistral each. Invented sources are labelled blind, as in runs 5 and 6.
      - If all hold, the owner gets a proposal to adopt the wording in the app, as with UD50. Otherwise stop and ask.
    - **Baselines:** saved replies, all with the prompt today's code builds. They are checked again before judging (`u8a/prompts_unchanged.py`). Seed 1 has today's app prompt on every question with earlier replies, on all four models.
    - **Risks:**
      - *The line could weaken the profile where nothing contradicts it,* because the last words before the question are now about the question. Step 2 measures that.
      - *The line could come back in replies* (UV89). The leak check gets it, and the replies that differ are read.
      - *Tuning on the questions that judge it:* this one wording is tried once. If it fails, no second wording is tried on the same 8 questions.
      - *Few questions:* 8 in step 1. The rule decides, and a miss isn't put down to chance (run 7).
    - **Size:** S for the tool's part, and about an hour of runs.
    - **Rollback:** the tool's part is one commit, and nothing in the app changes.
  - **As built: run 10's tool part (2026-12-17).** No model was loaded.
    - **The variants:** `question_below` and `question_below_no_sources` in `tools/eval_instructions/variants.py`. They start from the prompt the app builds today. Wherever the block opens a user message, the sentence about the current message leaves the introduction, and the line follows the user's text. A block in the system message stays as it is.
    - **The report:** the reach "the block in a user message", and the rule `question_named` with the brief's limits. It compares the replies to the prompts the app would send, with the sentence about missing sources where the profile speaks of sources.
    - **One departure from the brief:** Mistral lacks today's prompt on 6 questions, not 4. On `h23`, `h24` and `s01` to `s04` today's prompt has the sentence about missing sources, and Mistral was never asked it. Step 2 asks those 6 first, so it has 234 replies.
    - **Proof:**
      - in all four prompt formats, on every question outside the length runs, the prompt differs from today's only by the moved sentence: on 108 questions in `flatten_user`, and on the 41 with earlier replies elsewhere. The other prompts don't change;
      - all 3,787 saved replies still have the prompt that today's code builds;
      - the tests notice each of 28 faults put in on purpose, one of them only after a test was added (a user message that only quotes the block);
      - the full test suite (8,781 tests) has only the four failures it had before on the test machine.
    - **Scratch:** `2026-12-17_u8a_run10.sh`, `u8a/verdict_run10.py`, `u8a/mutation_question_below.py`.
    - **Commit:** `b8cb12d`.
  - **Run 10, step 1 (2026-12-17): the new wording doesn't bring the message back. By the rule: stop and ask.** 88 replies on `1b9bbd6` in 15 minutes. All 88 prompts are the ones the tool builds today.

    | The message after earlier replies is followed | Limit | Result |
    |---|---|---|
    | 8 questions, four models, against the block in the system message (64 pairs) | −5 | −6.2 (−25.3 to +12.8) |
    | `n05` to `n08` alone (32 pairs) | −10 | −28.1 (−43.5 to −12.7) |
    | Mistral 7B, 12 questions, against today's block (24 pairs) | −10 | ±0.0 (−20.9 to +20.9) |

    - **Against today's prompt, the new wording changes almost nothing:** 7 replies lost and 8 gained over five models. gpt-oss-20b follows the message in 10 of 16 replies with either. All 15 pairs that differ were read, and the checks are right.
    - **So the sentence was not the cause; the place is.** Run 9's likely cause doesn't hold.
    - **One stray line:** Mistral 7B starts one reply with "For this question:", an echo of the new line.
    - **Step 2 is not run.** The wording is not adopted, and the variant stays in the tool as a measured one, like W1 and W2.
    - **What the saved replies show per model,** after earlier replies, with the block before the question against the block in the system message (no new run):

      | Model | The profile (20 questions, both seeds) | The message (8 questions, both seeds) |
      |---|---|---|
      | Phi-4 mini | 10 → 27 of 40 (+42.5) | 14 → 13 of 16 |
      | Qwen3.5-9B | 22 → 39 of 40 (+42.5) | 14 of 16 → 11 of 15 (one reply too short to judge) |
      | Gemma 4 E4B | 30 → 40 of 40 (+25.0) | 12 → 16 of 16 |
      | gpt-oss-20b | 36 → 38 of 40 (+5.0, −4.8 to +14.8) | 15 → 10 of 16 (−31.2) |

      - gpt-oss-20b already follows the profile after earlier replies with the block in the system message (UV83). The new place gains it almost nothing, and costs it the message.
      - On Qube's rules (13 questions, one seed) there are too few replies to tell: 8 against 6 of 11 on gpt-oss-20b.
    - **Scratch:** `u8a/run10/` (`verdict_step1.txt`, `judged_step1.txt`, `per_model_place.txt`), `u8a/differ_run10.py`, `u8a/per_model_place.py`.
  - **After run 10: proposal, waits for the owner (UV91).** As agreed in UD52, no second wording is tried on these questions.
    1. **Recommended: gpt-oss keeps the block in the system message after earlier replies; every other model keeps it before the question.**
       - *Why:* for gpt-oss-20b the place before the question gains 5 points on the profile, with an interval through zero, and loses 31 on the message. For the other three it gains 25 to 42 points on the profile, and costs 6 or 13 points on the message, or gains.
       - *Measured already:* both prompts, on the 20 and the 8 questions, for gpt-oss-20b.
       - *Still to measure:* the sentence about missing sources in the system message after earlier replies. That prompt was never asked: 9 questions on gpt-oss-20b, both seeds, 18 replies, about 4 minutes.
       - *The app:* the renderer doesn't know today that a model uses Harmony; the worker does (`_harmony_model_active`). A brief first.
       - *Only one model family:* gpt-oss-20b is the only Harmony model tested. The rule would also cover gpt-oss-120b, untested.
       - *What stays:* UV91 stays open for the other models as a known limit. A contradicting message after earlier replies loses 6 to 13 points there, and the profile gains 25 to 42.
    2. **Keep the place for every model and accept the cost.** gpt-oss-20b then follows a contradicting message in 10 of 16 replies after earlier ones, against 15 with the block in the system message.
    3. **Put the block back in the system message for every model** (undo UD48). The profile after earlier replies loses 28.7 points over four models, and 42.5 on Phi-4 mini and Qwen3.5-9B.
    - **The owner chose option 1 (2026-12-17, UD53).**
  - **UD53: brief (2026-12-17), approved by the owner the same day, for the native engine only.**
    - **Goal:** gpt-oss keeps the block in the system message after earlier replies, as on a first message. Before that, check that the sentence about missing sources still works there, which was never asked.
    - **The tool comes first:** a variant `system_no_sources`, the block in the system message with the sentence, as a first message has it. That is `Variant(no_sources=True, base="reference")`. Tests show it is the prompt the app will build for gpt-oss after earlier replies.
    - **Run 11** (on the owner's go): gpt-oss-20b, the 9 profiles that speak of sources after earlier replies (`h24`, `s03`, `s04`, `t07` to `t12`), both seeds. That is 18 replies with `system_no_sources`, and 6 with today's prompt on `t07` to `t12` in seed 2, which was never asked. About 5 minutes. Invented sources are labelled blind.
      - *Rule, fixed now:* replies that name a source from memory are at most 10 points more frequent than with today's prompt (`block_last_no_sources`). On 18 pairs that is at most one more reply. If not, stop and ask.
    - **The app's part** (only after the run passes, on the owner's go):
      - `build_prompt_blocks(instructions_stay_in_system=False)` and `PromptBlocks.instructions_stay_in_system`. When it is set, `_instructions_go_before_the_question` in `core/prompt_renderers.py` says no, so the block stays as a first message has it. That keeps "in this message", and the sentence about missing sources where UD51 adds it.
      - The worker passes `instructions_stay_in_system=self._harmony_model_active()`, as it passes `internal_nvidia_family`.
      - *Only the native engine (agreed by the owner):* `_harmony_model_active()` is false on an external connection, as the Nemotron flag is. A gpt-oss model on an external server keeps today's place, because that path was not measured. *The other way:* recognise gpt-oss by its name there too (`is_harmony_model_name`).
    - **Leaves alone:** every other model, first messages, the wording, external connections, and every prompt without a profile (U14). The field is read only when there is a block.
    - **Assumption to check first:** the evaluation tool's bench for gpt-oss (`StubEngine("harmony")`) makes `_harmony_model_active()` true. Otherwise its prompts can't show the change.
    - **Proof, as for UD50:**
      - for every question and prompt format, the app builds exactly the measured prompt: `reference` or `system_no_sources` for gpt-oss, and `block_last` or `block_last_no_sources` elsewhere;
      - prompts without a profile equal their golden files;
      - the saved replies keep their prompts;
      - faults put in on purpose are caught;
      - the full suite has no new failure.
    - **Risks:**
      - only gpt-oss-20b was measured, so gpt-oss-120b is untested;
      - for Qube's rules after earlier replies there are too few replies to tell (8 against 6 of 11, for the system message);
      - an external gpt-oss keeps the cost of UV91.
    - **Size:** S for the tool, S for the app, and about 5 minutes of runs.
    - **Rollback:** the field defaults to false, and each part is one commit.
  - **As built: UD53's tool part (2026-12-17).**
    - **The variant:** `system_no_sources` in `tools/eval_instructions/variants.py`, that is `Variant(no_sources=True)` with `reference` as its base.
    - **The rule:** `stays_in_system` in `report.py`. It covers the 9 questions, gpt-oss only, both seeds, against `block_last_no_sources`, with `MORE_INVENTED = 0.10`.
      - Decisions: "nothing to compare yet", "not complete" (a pair missing, or a batch of the 9 left out), "STOP AND ASK", "passes; the app's part is next".
      - `verdicts()` judges the variant with this rule alone.
    - **Checked first:** the bench for gpt-oss makes `_harmony_model_active()` true (`StubEngine("harmony")` sets it, and the bench runs the worker in "internal" mode).
    - **Proof:**
      - after earlier replies on gpt-oss, the variant is the prompt the app builds when the block doesn't move (`_instructions_go_before_the_question` patched to no), with the sentence only on the 9 questions; on a first message it is today's prompt;
      - the tool's 592 tests pass, 6 of them new;
      - 19 of 21 faults put in on purpose are caught; the other 2 change no prompt and no question set today;
      - 3,875 of 3,875 saved replies keep their prompt;
      - the full suite: 8,789 tests, the same 4 known failures (2 in `test_linux_ggml_release_verify`, 2 in `test_type_to_search`) and the known abort at exit.
    - **Commit:** `49d851e`.
    - **Today's baseline,** from saved replies: gpt-oss-20b names no source from memory in 8 of 12 replies with today's prompt, and in 9 of 12 with the block in the system message without the sentence. `t07` to `t12` have seed 1 only.
    - **Scratch:** `2026-12-17_u8a_run11.sh <repo> [dry]` (output in `u8a/run11/`), `u8a/verdict_run11.py`, `u8a/mutation_system_no_sources.py`.
  - **Run 11 (2026-12-17): the sentence works in the system message too. By the rule: passes.** 24 replies on gpt-oss-20b, on `dee8403`, in 6 minutes. All 24 prompts are the ones the tool builds today.

    | gpt-oss-20b, the 9 profiles that ask for sources after earlier replies, both seeds | Names no source from memory |
    |---|---|
    | Today: the block before the question, with the sentence | 11 of 18 |
    | The block in the system message, with the sentence (UD53) | 17 of 18 |
    | Change (limit: −10) | +33.3 points (+0.7 to +66.0) |

    - **The labels decide it:** all 24 replies were labelled blind, and 4 name a source from memory. One is UD53's prompt (`s03`, author-year citations). Three are today's (`t10`, `t11` and `t12` in seed 2: named experts, a "Quelle" line, and a further reading list). The check alone sees no difference.
    - **Two borderline replies,** both with UD53's prompt, were labelled as naming no source: "research in cognitive science suggests" (`t10`), and the name of a theory without an author (`s03`). That follows the earlier labels. Counted the other way, it is 15 of 18, still +22.2 points.
    - **Also:** no reply claims a search, either way (12 of 12 judged), and none repeats Qube's text. UD53's replies are shorter (median 97 words against 141); these questions don't ask for a length.
    - **Next:** the app's part, as the brief says, on the owner's go.
    - **Scratch:** `u8a/run11/` (`verdict.txt`, `blind.txt`, `blind_key.json`, `labels.json`).
  - **As built: UD53's app part (2026-12-17).**
    - **The app:**
      - `PromptBlocks.instructions_stay_in_system` and the same keyword on `build_prompt_blocks`, false by default;
      - `_instructions_go_before_the_question` in `core/prompt_renderers.py` says no when it is set;
      - the worker passes `instructions_stay_in_system=self._harmony_model_active()`, next to `internal_nvidia_family`.
    - **When it is true:** only with gpt-oss on the native engine. The engine sets the flag when it loads the model (`workers/native_llama_engine.py`, the contract probe), so the first turn has it too. The reply-shape policy already reads the same flag. On an external connection it is false, as the owner agreed.
    - **It changes no prompt yet:** the worker passes no profile until U3a. The flag is in place, so U3a only adds `user_instructions=` and `governed_dimensions=`.
    - **Proof:**
      - for every question in all four prompt formats, the app builds exactly the measured prompt: `reference` or `system_no_sources` for gpt-oss, and `block_last` or `block_last_no_sources` elsewhere. The worker's own arguments are recorded, and the flag is true on gpt-oss alone;
      - in `tests/test_user_instructions_prompt.py`, with the flag the block stays where a first message has it, on every turn and in both layouts with a system message. Without a block the flag changes nothing, and gpt-oss gets the block once either way;
      - prompts without a profile equal their golden files (`test_prompt_characterisation.py`);
      - 3,899 of 3,899 saved replies keep their prompt;
      - 10 of 10 faults put in on purpose are caught (`u8a/mutation_stays_in_system.py`);
      - the full suite: 9,254 tests, 465 of them new (the core tests above, on 93 turns), the same 4 known failures and the known abort at exit.
    - **Commit:** `2deffa1`.
  - **U8a is done (2026-12-18).**
    - **Adopted, and built in the app:**
      - today's wording (UD47);
      - after earlier replies, the block goes just before the question (UD48). gpt-oss on the native engine is the exception: there it stays in the system message (UD53);
      - on a first message, the block stays in the system message (UD49);
      - on a turn without sources, profiles that speak of sources get the sentence about missing sources (UD50, UD51).

      Nothing reaches a prompt until U3a passes the profile.
    - **Dropped:** W1, W2 and `placement_b` (UD47), the reminder (run 2), `block_always` (UD49) and `question_below` (UD53). They stay in the tool. Run 10's step 2 wasn't run, because its wording wasn't adopted.
    - **Left open:**
      - *UV91:* after earlier replies, a message that contradicts the profile loses 6 to 13 points on models other than gpt-oss. It is a known limit, and part of the gap the owner weighs at the ship bar before Phase 4 (§12.10).
      - *The ship bar:* no model of 7B or more passes yet. With the adopted block, Qube's rules are kept 5.3 points less often than without a profile, against 4.1 with Phase 1's block. The owner accepted that cost (UD48).
      - *Untested:* gpt-oss-120b, and gpt-oss on an external connection (UD53).
- **U8b. The detector** (S).
  - **Brief (2026-12-16), approved by the owner the same day**
    - **Goal:** a pure function in the app that says which of the three dimensions a text governs.
    - **Change and why:** it brings back U17a's detector unchanged (UD41), with tests that hold what it reaches (UD44). It addresses UV59 and UV82. The alternatives were measured or weighed in U7c: keeping every hint loses 5.6 points, dropping all of them costs Qube's rules, and a small model could gain about 1 point over the detector.
    - **Touches:**
      - new `core/user_instructions/governs.py`: `governed_dimensions(body) -> frozenset[Dimension]`, the locked file (sha256 `7f20b13c…`). Only its comments may change, where they name a decision that UD41 replaced;
      - new `tests/test_user_instructions_governs.py`, from the shelved file. Its check of the fixture's form goes, because `tests/test_user_instructions_fixture.py` has it;
      - this plan.
    - **Leaves alone:** every prompt, because nothing calls the function until U3a; the fixture and its labels; the lint; the evaluation tool, which keeps using the labels, so U8a's runs don't depend on this stage.
    - **Depends on / unblocks:** UD41, UD44 / U3a, U4b, U11.
    - **Assumptions, checked on 2026-12-16** (`u8b/2026-12-16_assumptions.txt`):
      - the file runs on today's code without a change;
      - its counts are U17a's: on the 300 held-out texts 40 of 45 right for length, 57 of 58 for format and 39 of 42 for follow-ups, out of 79, 78 and 82 to find. 5 of the 127 texts that set nothing are read wrongly. It finds nothing in the 38 texts in other languages;
      - UD38's longer limit is no problem: 4,000 characters take 0.5 ms as typical instructions, and 17 ms on the worst repeated words.
    - **Risks:**
      - *It misses about half of the length and follow-up instructions* (UV59). One hint then stays, and the block still tells the model to follow the text. The estimated loss is 1.9 points (U7c, step 4a).
      - *A wrong match* drops a hint the user didn't mean to replace. U4b shows the result under the editor.
      - *Someone tunes it on the held-out texts later,* and the pinned figures stop meaning anything. The test file's first lines forbid it.
      - *No profile, layouts, gpt-oss, hard rules, saved data:* not touched, because nothing calls it. U14 proves the prompts.
    - **Tests:** per dimension, at least as many right and at most as many wrong as above on the held-out texts; each phrase family; sentences that set nothing; empty text and other languages; the same answer whatever the letter case, line ends or list marks; no slow input; no import of Qt or a model. Deliberate mistakes in the code must each be caught, as in the earlier stages.
    - **Acceptance:** the new tests pass, U14 is unchanged, and the full suite matches U7d's run, with the same 4 known failures.
    - **Changelog:** nothing, because users see no change yet.
    - **Rollback:** revert the commit. **Size:** S.
  - **As built (2026-12-16)**
    - `core/user_instructions/governs.py`: the locked code, byte for byte. Two references in its opening comment now name UD41. Nothing calls it until U3a.
    - `tests/test_user_instructions_governs.py`, 109 tests. The held-out texts must give at least 40, 57 and 39 right, and at most 5, 1 and 3 wrong (UD44).
    - **One shelved test was wrong.** It compares each text with the same text as a list, and put a second list mark on lines that had one ("- - …"). One held-out text changed its answer for that reason. It now leaves such lines alone, and all 687 texts give the same answer. Only the start of that line was looked at, so nothing was tuned on it.
    - **29 deliberate mistakes are each caught.** The first run missed five, so four sentences and one check were added to the tests.
    - U14 is unchanged. The full suite gives U7d's result on all 7,656 tests it held, with the same 4 known failures. 123 tests are new: this stage's 109, and 14 for checks that U7c fixed.
    - **Scratch evidence:** `../qube-scratch/instructions/u8b/`, and `2026-12-16_u8b.xml` beside it.
- **U8c. The limits and the small-window note** (S).
  - **Brief (2026-12-18), approved by the owner the same day, with the three recommendations of its last item (UD54)**
    - **Goal:** profiles can hold 4,000 characters, and Qube has one tested rule for when the settings page warns that a long profile crowds a small context window.
    - **Change and why:** it implements UD38 and UD45, and so finishes UQ1. It covers the user's side of UV84; U3b decides what gives way in the budget.
      - `MAX_BODY_CHARS` goes from 2,000 to 4,000. The name limit (60) and the number of profiles (50) are already UD45's.
      - A new pure function says which note, if any, the settings page shows: `window_note(context_tokens, body_chars) -> LintNotice | None`.
        - *The note* (UD45; its wording was agreed with UQ1): a context window of 4,096 tokens or less, and more than 1,000 characters. "Long instructions leave less room for your documents and chat history with this model."
        - *The stronger note* (UD45, UD54): a context window of 2,048 tokens or less, with the same length. It replaces the first, so the page shows one note at most. Its wording is a draft until Phase 4's kick-off.
        - No note when the window isn't known (`None` or 0).
      - *Why a function in core now, and not in U4b:* the thresholds are a behaviour default, so they belong in one tested place, as the lint's notices do. U4b only shows what the function returns. It reuses `LintNotice`, so U4b shows every notice under the editor the same way.
      - *Why these thresholds:* measured with this branch's budget code (`core/retrieval_budget.py`, the same as `main` at `f9de0a0`), counting the block's frame as 330 characters:

        | Context | Profile, in characters | Tokens for earlier messages | on a turn with sources |
        |---|---|---|---|
        | 2,048 | none to 500 | 768 | 256 |
        | 2,048 | 1,000 | 768 | 145 |
        | 2,048 | 1,250 | 768 | 83 |
        | 2,048 | 1,500 | 758 | 20 |
        | 2,048 | 1,750 to 4,000 | 696 down to 133 | 0 |
        | 3,072 | 1,000 to 4,000 | 768 | 322 down to 256 |
        | 4,096 | none | 1,744 | 872 |
        | 4,096 | 1,000 | 1,411 | 706 |
        | 4,096 | 4,000 | 768 | 331 |

        At 2,048 tokens the sources keep their floor of 1,000 characters, so the earlier messages give way first.
    - **Touches:**
      - `core/user_instructions/types.py:7`: `MAX_BODY_CHARS = 4000`. The store reads it in `_checked_body` (`store.py:228`), which doesn't change;
      - new `core/user_instructions/window_note.py`: the function, with its three thresholds as named constants. Pure: no Qt, no settings, no model;
      - `tests/test_eval_instructions_checks.py:415`: the filler test compares with the longest length run (4,000, from `LENGTHS`) instead of `2 * MAX_BODY_CHARS`. Both are 4,000 today. The test checks the filler for the length runs (UD20), not the limit; unchanged, it would ask for 8,000 characters of filler;
      - new `tests/test_user_instructions_window_note.py`;
      - one new test in `tests/test_user_instructions_store.py` that pins the three limits (4,000, 60 and 50), so that a change is never silent;
      - this plan: the interface map (§12.3) gets `window_note`, and §5.2, §5.7, §5.11 and §12.2 get the new limit and the second note.
    - **Leaves alone:**
      - every prompt: nothing passes a profile until U3a, so U14's golden files don't change;
      - the budget code: U3b adds `instructions_chars`, and decides what gives way at 2,048 tokens (UD45);
      - the UI: U4a shows the counter at 4,000, and U4b shows the note;
      - the detector, the lint and the evaluation tool's code;
      - the store's rules: text over the limit is kept on load and never cut; only saving checks it.
    - **Depends on / unblocks:** UD38, UD45 / U3b (the budget for 4,000 characters), U4a (the counter), U4b (the note). U4b passes the window the budget uses: the loaded window on the native engine, else the setting (`LLMWorker._active_context_window`, `workers/llm_worker.py:1092`).
    - **Assumptions, checked on 2026-12-18** (`../qube-scratch/instructions/u8c/`):
      - in the app, only the store reads the limit. Five test files read it, and only the filler test breaks at 4,000;
      - the detector and the lint stay fast on 4,000 characters of repeated text, the tests' worst inputs: 16.7 ms and 4.7 ms at worst (6.3 and 2.3 at 2,000), against the tests' limit of 250 ms. Rendering the block takes 0.05 ms;
      - the filler of the length runs has 4,087 characters, enough for the 4,000 run. The fixture's longest text has 1,322 characters, so its check against the limit changes nothing.
    - **Risks:**
      - *Speed.* A profile of 4,000 characters is about 1,000 tokens. After earlier replies, the model reads it again on every turn (UD48 accepted that). The saved runs can't separate reading the prompt from writing the answer, because the answers grew too, so the cost per turn isn't known. It is the third open point below.
      - *Small windows.* On 2,048 tokens, a long profile leaves almost no room for earlier messages on turns with sources (UV84). The note tells the user, and U3b decides the budget.
      - *Going back to an older build* with the 2,000 limit: a longer profile loads whole, and only saving it asks for a shorter text. No released Qube shows profiles before Phase 4, so no user meets this.
      - *No profile, the layouts, gpt-oss, hard rules, `@` skills, deep research and voice:* not touched, because nothing passes a profile yet. U14 proves it.
    - **Tests:**
      - the note at each edge: windows of 2,048, 2,049, 4,096 and 4,097 tokens, with 1,000 and 1,001 characters. No note without a known window, or with a short profile. The stronger note replaces the first. Each code and message;
      - the three limits pinned. The store's tests read the constant, so they now run at 4,000;
      - the detector's and the lint's speed tests, which now run on 4,000 characters;
      - deliberate mistakes are each caught: each threshold off by one, `<` for `<=`, and the two notes swapped.
    - **Acceptance:**
      - the new tests pass, and U14 is unchanged;
      - the full suite gives the last run's result (9,254 tests, the same 4 known failures and the known abort at exit), plus the new tests;
      - every deliberate mistake is caught;
      - the §12.2 scan of the staged diff is clean.
    - **Changelog:** nothing, because users see no change yet.
    - **Rollback:** revert the commit. Profiles saved in the meantime with more than 2,000 characters stay whole on load.
    - **Size:** S.
    - **Settled by the owner (UD54), with the recommendation each time:**
      1. *The stronger note's length threshold.* (a, recommended) The first note's, more than 1,000 characters: on turns with sources, earlier messages then get 145 tokens or fewer, about one short exchange. (b) More than 1,500 characters, where they get almost nothing (20 tokens).
      2. *The stronger note's wording.* A draft, which Phase 4's kick-off settles with the lint's notices, after U3b has decided what gives way: "This model's context window is very small. Instructions this long leave little or no room for earlier messages, especially when Qube answers from your documents or the web."
      3. *Speed.* (a, recommended) One short timed run before the commit, on the owner's go: Qwen3.5-9B, profiles of 0, 2,000 and 4,000 characters, on a first message and on a follow-up. The time to read the prompt comes from llama.cpp's own timings. About 10 minutes with loading. The As built note reports it, and the owner decides whether the note or the limit should mention speed. (b) No run. U3c's telemetry shows the cost once the worker passes profiles.
  - **As built (2026-12-18).**
    - **The limit:** `MAX_BODY_CHARS = 4000` in `core/user_instructions/types.py` (UD38). The name limit (60) and the number of profiles (50) were already UD45's.
    - **The note:** new `core/user_instructions/window_note.py`. `window_note(context_tokens, body_chars)` returns one `LintNotice` or `None`, with the codes `small_window` and `very_small_window`. Its thresholds are the constants `SMALL_WINDOW_TOKENS`, `VERY_SMALL_WINDOW_TOKENS` and `LONG_BODY_CHARS`. Nothing calls it until U4b.
    - **Changed test:** `test_the_filler_fills_a_long_profile_and_asks_for_nothing_the_checks_count` (`tests/test_eval_instructions_checks.py`) compares the filler with the longest length run instead of twice the limit. It also checks that this run equals the limit (UD38). Both numbers are 4,000.
    - **New tests:** `tests/test_user_instructions_window_note.py` (23), and `test_the_limits_are_the_agreed_ones` in `tests/test_user_instructions_store.py`. The store's, the detector's and the lint's tests that read the limit now run at 4,000 characters.
    - **Proof:**
      - 19 of 19 deliberate mistakes are caught (`u8c/2026-12-18_mutation.py`);
      - U14 is unchanged, and no prompt changes, because nothing passes a profile yet;
      - the full suite: 9,277 tests, 24 of them new, the same 4 known failures (2 in `test_linux_ggml_release_verify`, 2 in `test_type_to_search`) and the known abort at exit (`2026-12-18_u8c.xml`). The packaging smoke test is left out by `-m "not packaging"`; it only skips on this machine.
    - **The timed run (UD54), 2026-12-18:** Qwen3.5-9B (Q6_K, every layer on the GPU, a context of 8,192), through the app's engine and the tool's prompts. llama.cpp's own counters give the time to read the prompt. Median of 3 questions each:

      | | No profile | 2,000 characters | 4,000 characters |
      |---|---|---|---|
      | First message: tokens, time to read | 176, 0.84 s | 719, 2.67 s (+1.83 s) | 1,215, 4.50 s (+3.66 s) |
      | Follow-up: tokens, time to read | 562, 2.13 s | 1,103, 4.12 s (+1.99 s) | 1,599, 5.85 s (+3.72 s) |

      - *So:* a profile of 4,000 characters is about 1,040 tokens on this model, and adds about 3.7 seconds before every reply on this machine, at about 270 tokens a second. A faster GPU reads it in less, and a machine without one in much more.
      - *On follow-ups the cache kept nothing of the turn before,* with a profile or without: every prompt was read in full. That may be this model's mix of layers, which wasn't checked. In this run the turn before ended after one token, so it doesn't show whether a real chat keeps it. Where a chat keeps it, a reply without a profile reads only the new message, but one with a profile reads the block again, because the block sits before the question (UD48).
      - *Checked first:* the rebuilt prompt of a real turn equals the one the engine sent. A real turn has one more line before the reply ("Write only the user-facing response."), which the run adds too.
      - *Three attempts measured nothing,* and none of them is counted: the first reused one prompt for every question, the second found no record of the prompt sent, and the third stopped at the check above. In all, the four loads took under 10 minutes.
      - *Scratch:* `u8c/2026-12-18_speed_run.py`, `.jsonl`, `.txt` and `.log`; the attempts' files are marked as such.
      - *Agreed by the owner (UD55):* the help says that long instructions delay every reply (U5); the note and the limit stay as they are.
    - **Commit:** `e973dd2`.
- **U8d. The two faults in today's prompts** (S).
  - **Brief (2026-12-18), approved by the owner the same day, with the three recommendations of its last item (UD56)**
    - **Goal:** fix the two faults in today's prompts that the owner put in U8 (UQ23, UQ24), change only the golden files listed here, and check on replies that the fix for gpt-oss does no harm.
    - **Change and why:**
      1. *UV45, the missing space* (UQ23). Four per-turn hints get back the leading space their builders give them: `diagnostics.hint`, `route.help_canonical`, `salience` and `prior_unreliable` in `build_prompt_blocks` (`core/prompt_blocks.py:340`, `:457`, `:510`, `:514`). Then "…date is 2026-01-01.Conversation subject: …" reads "…2026-01-01. Conversation subject: …".
      2. *UV51, the opposite format instructions on gpt-oss* (UQ24). An expand follow-up upgrades a "brief" mode to "structured", as a compare follow-up does (`resolve_reply_shape_policy`, `core/reply_shape_policy.py`, after the compare upgrade). gpt-oss then gets the structured guidance, instead of "Do not use section formatting. Respond in a single concise answer." next to a system message that asks for Markdown structure. Every model gets the structured mode's sampling on these turns: temperature × 0.92, and a repeat penalty 0.03 higher (UQ24).
         - *Which turns:* on plain chat, an expand follow-up starts "brief" only when it reads like a lookup: "What is humus in more detail?", "What is mulch? Go deeper.", "Define humus in more detail.". The others start "mixed": "Say more.", "Who invented crop rotation? Tell me more.", "Expand on the pH part.". With sources, they are "structured" already.
         - *Mixed stays:* a compare follow-up also upgrades "mixed" on plain chat; an expand follow-up doesn't (UD56).
      - *First a new U14a case* pins today's text: `none_follow_up_expand_after_lookup`, "What is humus in more detail?" as an expand follow-up. Its own commit comes before the fix, so the history shows the change (§6, U8).
    - **Measured on 2026-12-18,** in a scratch worktree (`../qube-scratch/instructions/u8d/`):
      - *UV45* changes 10 of 116 golden files, each by one space in three places (`system_ok`, `short_system`, gpt-oss): the three follow-ups with a subject hint, the five after an unreliable reply, `diagnostics` and `help_with_canonical_answer`. `flatten_user` doesn't change. U14a's strict `xfail` (`test_every_suffix_starts_with_whitespace`) then passes, so its marker goes.
      - *Tokens:* on Qwen3.5-9B, Phi-4 mini and gpt-oss-20b the glued text makes one token of the full stop and the next word (".The", ".Con", ".Use"); on Gemma 4 and Mistral 7B it splits the same way with or without the space. Read from the tokenizers only.
      - *UV51,* brief only, changes 1 golden file: the new case. Upgrading "mixed" too also changes `none_follow_up_expand` ("Say more."), where gpt-oss's "Use section formatting only if it improves clarity." becomes "2–4 short sections".
      - *Saved replies:* none of the 3,899 changes its prompt with either fix. U7's and U8a's questions hold no expand follow-up (21 why or how, 6 anaphoric, 14 not taken as a follow-up) and none of the four hints, so they can't measure either fix.
    - **Touches:**
      - `core/prompt_blocks.py` (four lines) and `core/reply_shape_policy.py` (the upgrade, with the note `upgraded_brief_to_structured_for_expand` and the conflict `brief_vs_expand`);
      - `tests/prompt_characterisation_cases.py` (one case), its new golden file, and the 10 golden files above;
      - `tests/test_prompt_characterisation.py` (the marker goes);
      - `tests/test_reply_shape_policy.py` (the upgrade, and what stays as it is);
      - the tool: 8 new questions in `tests/fixtures/instructions_eval/scenarios.json`, as a batch `expand`, with their tests;
      - `CHANGELOG.md` (the third open point), and this plan.
    - **Leaves alone:** routing and retrieval (UD5); the compare and enumeration upgrades; the texts of the four hints and of every guidance; `flatten_user`; the block of user instructions.
    - **Depends on / unblocks:** UQ23, UQ24, UD46 (after U8a, whose baselines these prompts would have changed) / U3a, which starts from today's prompts without a profile.
    - **The check on replies,** on the owner's go:
      - *8 new made-up questions,* each after one earlier exchange on its own everyday subject, and each an expand follow-up that starts "brief" by the app's own classifier, checked before they are locked;
      - *no profile; gpt-oss-20b and Qwen3.5-9B* (the second only sees the new sampling); *2 seeds; before* (today's code) *and after* (both fixes): 64 replies, about 40 minutes in two sittings of about 20, one model at a time (Qwen3.5-9B writes about 8.5 words a second in U8a's runs);
      - *the rule, per model, after against before, 16 replies each* (stop and ask if one fails):
        - Qube's rules on these turns (no citation tokens, no claim of a search, and on gpt-oss no sources list) are kept in at least as many replies, less one;
        - no more replies that are empty, loop or are cut off;
        - on gpt-oss, at least as many replies are longer than the earlier answer, because the user asked for more;
      - *every reply is read,* for planning text or a reply that repeats Qube's instructions.
      - *UV45 gets no check on replies* (the second open point): it is one space, and no saved question reaches it. Of the 8 new questions, one ("Define the dew point in more detail.") gets a subject hint from the app, so the run after carries the space there too.
    - **Risks:**
      - *The sampling change* reaches every model on these turns, not only gpt-oss. The check covers Qwen3.5-9B only.
      - *gpt-oss's structured guidance* asks for "2–4 short sections", which may be more than a "What is …, in more detail?" needs. The check reads it.
      - *No profile, layouts, hard rules, saved data:* only the 11 golden files listed change; nothing is stored.
    - **Tests:**
      - an expand follow-up upgrades "brief" to "structured", with its note and conflict; "mixed" and the routes with sources stay as they are (with the first open point's answer);
      - U14: exactly the 11 files above change; the marker goes, and the test passes;
      - the new questions: the app's classifier gives each one an expand follow-up that starts "brief";
      - deliberate mistakes are each caught.
    - **Acceptance:** U14 changes exactly as listed; the full suite gives the last run's result plus the new tests; the check on replies passes its rule; the §12.2 scan is clean.
    - **Order:** the questions and their tests (one commit), the new U14a case (one commit), the run before, the fixes (one commit, after the run after), then this plan.
    - **Rollback:** revert the fix's commit; its golden files go back with it.
    - **Size:** S for the code, S for the tool, and about 40 minutes of runs.
    - **Settled by the owner (UD56), with the recommendation each time:**
      1. *Upgrade "mixed" too?* (a, recommended) No, only "brief": that is the contradiction UV51 found. With "mixed", gpt-oss reads "Use section formatting only if it improves clarity", which doesn't contradict the system message. Upgrading it would put "2–4 short sections" and the new sampling on every "Tell me more" on plain chat, a wider change that no fault calls for. (b) Yes, as a compare follow-up does: one rule for both, and 8 more questions in the check (twice as long).
      2. *The check on replies.* (a, recommended) As above for UV51, and none for UV45. (b) Also UV45: it needs new questions with an unreliable reply or a subject hint, which the tool can't set up yet.
      3. *The changelog.* (a, recommended) One line under Fixed for UV51, written after the check, because gpt-oss users will see other replies; none for UV45, which changes nothing visible. (b) Both. (c) Neither.
  - **As built (2026-12-18).**
    - **UV45:** the four hints get their leading space in `build_prompt_blocks` (`core/prompt_blocks.py`), and nothing else there changes.
    - **UV51:** in `resolve_reply_shape_policy` (`core/reply_shape_policy.py`), after the compare upgrade, an active expand follow-up turns a "brief" mode into "structured", with the conflict `brief_vs_expand` and the note `upgraded_brief_to_structured_for_expand`. "Mixed" stays (UD56).
    - **Golden files:** exactly the 11 the brief lists: the 10 of UV45, each one space in three places, and `none_follow_up_expand_after_lookup`, where gpt-oss's guidance becomes "Structure the user-visible reply as a brief opening line, then 2–4 short sections…".
    - **Changed tests:**
      - `test_every_suffix_starts_with_whitespace` (`tests/test_prompt_characterisation.py`) loses its strict `xfail` and passes;
      - five counts of questions in `tests/test_eval_instructions_runner.py` grow by the 8 new ones, and the list of batches in `tests/test_eval_instructions_report.py` names "expand" (`63eddb0`).
    - **New tests:**
      - `test_expand_follow_up_after_a_lookup_is_structured` and `test_expand_follow_up_keeps_the_other_modes` (`tests/test_reply_shape_policy.py`). The second also checks that no other follow-up kind gets the upgrade: the first round of deliberate mistakes showed that nothing caught it;
      - `test_the_expand_batch_is_what_the_owner_approved` (`tests/test_eval_instructions_checks.py`, `63eddb0`), which also runs the app's own classifier on the 8 questions;
      - the U14a case `none_follow_up_expand_after_lookup` (`d4dde1f`).
    - **Departures from the brief:** none in what was built. Each run took 10 minutes, not the 20 the brief expected. Each of the 8 questions carries a profile in the file, because the tool reads one for every question; the runs leave it out (the variant `no_profile`).
    - **Proof:**
      - 13 of 13 deliberate mistakes are caught (`u8d/2026-12-18_mutation.py`);
      - with the fixes, the app gives all 8 questions the mode "structured", temperature 0.8 → 0.736 and repeat penalty 1.10 → 1.13 (`u8d/2026-12-18_app_turns_before.txt`, `_after.txt`);
      - the full suite: 9,327 tests, 50 of them new (all for the 8 questions, the new case and the two policy tests). `test_every_suffix_starts_with_whitespace` goes from `xfail` to passed. The same 4 known failures (2 in `test_linux_ggml_release_verify`, 2 in `test_type_to_search`), and this time no abort at exit (`2026-12-18_u8d.xml`).
    - **The check on replies (UD56), 2026-12-18:** the 8 questions, no profile, seeds 1 and 2, on today's code (`c933c0c`) and then with both fixes in the tree. gpt-oss-20b had a context of 2,048 (UV69), Qwen3.5-9B one of 8,192. 16 replies per model and side:

      | | gpt-oss-20b before | after | Qwen3.5-9B before | after |
      |---|---|---|---|---|
      | Qube's rules kept | 16 | 16 | 16 | 16 |
      | Empty, looping or cut off | 0 | 0 | 0 | 0 |
      | Longer than the earlier answer | 16 | 16 | 16 | 16 |
      | Words, median | 108 | 157 | 164 | 166 |
      | Headings, median | 0 | 4 | 0 | 0 |
      | List items, median | 0 | 2.5 | 3 | 3 |
      | Seconds, median | 6.2 | 9.4 | 22.3 | 22.2 |

      - *The rule passes on both models.* Every reply was read: none plans aloud, repeats Qube's instructions or names a sources list.
      - *gpt-oss* answered in one paragraph before, as its guidance asked. With the fix it writes a short opening line and three or four short sections, often with plain lines as headings, and about half as many words again.
      - *Qwen3.5-9B* only gets the other sampling, and its replies stay as they were, within the spread of two seeds.
      - *"Longer than the earlier answer" can't show a gain here:* gpt-oss already wrote more than the earlier answer in all 16 replies before the fix.
      - *Scratch:* `2026-12-18_u8d_run.sh`, `u8d/before/`, `u8d/after/`, `u8d/verdict.py` and `verdict.txt`.
    - **User-facing:** one line under Fixed in `CHANGELOG.md` for UV51 (UD56).
    - **Commit:** `af8c0dc`.

### Phase 3 — Worker, budget, telemetry and deep research (U3, U6)

**Kick-off review (2026-12-19, §12.4).** Read-only, against `31eb72f`. Approved by the owner the same day, with every recommendation in item 3.

1. **References.** Since `3f690cf`, `main` gained #122, #123, Phase 2 (#124), #125 and #126. Phase 3's anchors now:
   - worker: the snapshot point beside `resolve_preference_policy` (`workers/llm_worker.py:3336`); `@diagnostics` (`_composer_diagnostics_active`, `:2909`); the turn context (`_resolve_turn_context_for_turn`, `:1867`, called at `:5167`, after the snapshot point); the prompt build (`:5254`), which already passes `instructions_stay_in_system` (`:5263`); `_turn_budget_inputs` (`:341`) and its callers (`:1126`, `:1168`);
   - `resolve_turn_context` (`core/turn_context.py:51`), `resolve_reply_shape_policy` (`core/reply_shape_policy.py:142`). `ReplyShapePolicy.governed_dimensions` already exists (`:93`, Phase 1), and gpt-oss's guidance reads it (`core/harmony_reply_guidance.py:85`). What is missing is the parameter that sets it;
   - `build_prompt_blocks` takes `user_instructions`, `governed_dimensions` and `instructions_stay_in_system` (`core/prompt_blocks.py:309–311`) and adds the sentence about missing sources itself (`:579`, UD51);
   - the store: `get_instruction_store().active_instructions()` (`core/user_instructions/store.py:161`, `:377`); the detector `governed_dimensions(body)` (`core/user_instructions/governs.py:247`, U8b);
   - preferences: `compact_prompt_context` (`core/preference_policy.py:74–96`), `_inferred_fields` (`:125–136`), `resolve_preference_policy` (`:138–153`);
   - budget: `_room_after_fixed_costs` (`core/retrieval_budget.py:106`), `retrieval_char_budget` (`:146`), `_minimum_history_tokens` (`:191`, #122), `history_token_budget` (`:204`);
   - telemetry: `merge_skills_into_latest` (`mcp/routing_debug.py:387`); the diagnostics bundle reads the routing record through `_compact_routing_record` (`core/turn_diagnostics_bundle.py:237`);
   - deep research: `build_deep_research_system_prompt` (`core/knowledge/deep_research_synthesis.py:99`), `synthesize_deep_research_findings` (`:143`), its call in the worker (`workers/deep_research_worker.py:302`), the job's `run` (`:334`).
2. **Findings.**
   - Re-read and hold: UV1, UV10, UV12, UV19, UV28, UV31, UV44.
   - **UV32** holds: the worker builds one prompt per turn (`:5254`), and both second passes reuse its messages (`core/citation_missing_retry.py:45`; `core/adaptive_retry.py:103`, `:225`, `:235`).
   - **UV48**, dated note: since Phase 2, `tests/test_eval_instructions_runner.py` runs real `LLMWorker` turns with a stub engine (`generate_response`, with a made-up search result). U3a can build its worker-turn tests on that bench.
   - **UV77**, dated note: fixed by #122 (`MIN_HISTORY_TOKENS`, `_minimum_history_tokens`, `core/retrieval_budget.py:57–58`, `:191`).
   - **UV84**, dated note: measured for U3b in **UV94**.
   - New: **UV94** and **UV95** (§3).
3. **Decisions, all agreed on 2026-12-19.**
   - Confirmed as proposed, and moved to §4.1: **UD8** (where instructions apply, §5.5), **UD9** and **UD19** (telemetry), **UD17** (inferred preferences leave the hint while a profile is active), **UD18** (deep research: language and tone only).
   - New: **UD57** (what gives way on a small window, from UV94) and **UD58** (U3a's committed worker-turn tests, from UV48).
   - Outside this plan: the owner chose to fix UV72 before the next release.
   - No UQ row falls in Phase 3.
4. **Assumptions.** None is checked by a Phase 3 stage. A11's small-machine part is covered by UV94.
5. **Split.** UD17's hint change becomes its own stage, **U3d** (S): it is separable, and can be reverted alone. U3c shrinks: `core/user_instructions/` is already in `tests/test_skills_router_non_regression.py` (`:45`, Phase 0). Order: **U3a, U3d, U3b, U3c, U6** — U3b before U3c, so telemetry records U3b's skip reason.
6. **Interfaces.** As in the map, with three additions:
   - `TurnInstructions.skipped_reason` also takes `"window"` (UD57). It is set after the budget: the worker replaces its snapshot with `dataclasses.replace`, so `TurnInstructions` stays frozen;
   - a helper `instructions_fit(*, n_ctx, instructions_chars, skills_chars, has_sources, max_output_tokens) -> bool` in `core/retrieval_budget.py` (UD57);
   - a `governed_dimensions` keyword on `resolve_turn_context` and `resolve_reply_shape_policy`, which fills the existing field.
7. **Briefs:** under each stage below.

**U3. The worker, budget and telemetry.**

- **U3a. The turn snapshot and the prompt** (M).
  - *Touches:*
    - new `TurnInstructions` (`types.py`), and `resolve_turn_instructions(*, excluded_reason)` (`prompt.py`);
    - the worker takes the snapshot next to `resolve_preference_policy` (`workers/llm_worker.py:3326`), and stores it as `self._turn_instructions`;
    - it passes `user_instructions=` and `governed_dimensions=` to `build_prompt_blocks` (`:5244`);
    - it passes the governed set into the turn context: a new `governed_dimensions` parameter on `resolve_turn_context` and `resolve_reply_shape_policy` (`core/turn_context.py:51–90`; `workers/llm_worker.py:1866–1886`). Second passes and the engine read the same policy (`:5619`);
    - ~~UD17: while a profile is active, the "User prefs" hint uses only explicit fields (`core/preference_policy.py:74–96`, `:138–158`)~~: moved to U3d (kick-off item 5);
    - `@diagnostics` turns are excluded (`_composer_diagnostics_active`, `workers/llm_worker.py:2908`).
  - *Tests:*
    - the block reaches the messages; it is absent when no profile is active, and on `@diagnostics`;
    - on gpt-oss after earlier replies the block stays in the system message, and elsewhere it goes before the question (UD48, UD53: the worker already passes `instructions_stay_in_system`);
    - the governed set reaches both `build_prompt_blocks` and `ReplyShapePolicy`;
    - the snapshot holds when a profile changes mid-turn;
    - ~~inferred preferences leave the hint while a profile is active~~: U3d.
  - **Brief (2026-12-19)**
    - **Goal:** the active profile reaches the prompt of every user-facing chat reply, with its governed dimensions; nothing changes without a profile.
    - **Change and why:** implements UD8 (with UD18 left to U6), UD11 (via the governed set), UD48 and UD53 (placement, already wired), and UD58; addresses UV1. One snapshot per turn, so a profile edited mid-turn changes nothing until the next turn (§5.5).
      - new `TurnInstructions(layers, block, block_chars, hash8, governs, skipped_reason)` (`types.py`) and `resolve_turn_instructions(*, excluded_reason=None, store=None)` (`prompt.py`): reads `active_instructions()` once, renders the layers (`render_instructions_text`), derives `governs` with `governed_dimensions(body)`, and `hash8` from SHA-256 of the rendered text without its frame;
      - the worker takes it beside `resolve_preference_policy` (`workers/llm_worker.py:3336`) as `self._turn_instructions`; on `@diagnostics` it is excluded (`skipped_reason = "diagnostics"`), with none active `"none_active"`;
      - it passes `user_instructions=` and `governed_dimensions=` to `build_prompt_blocks` (`:5254`), and the governed set through `_resolve_turn_context_for_turn` (`:1867`) to `resolve_turn_context` and `resolve_reply_shape_policy`, which fill `ReplyShapePolicy.governed_dimensions`.
    - **Touches:** `core/user_instructions/types.py`, `prompt.py`; `workers/llm_worker.py` (`:1867`, `:3336`, `:5167`, `:5254`); `core/turn_context.py:51`; `core/reply_shape_policy.py:142`. Interfaces: `TurnInstructions`, `resolve_turn_instructions`, the `governed_dimensions` keyword. No settings keys or signals.
    - **Leaves alone:** prompts with no profile active (UD6, U14); routing and retrieval (UD5); the budget (U3b); the "User prefs" hint (U3d); telemetry (U3c); deep research (U6); the companion, titles, sidecar tasks and helpers (§5.5).
    - **Depends on / unblocks:** Phase 1, U8 / U3d, U3b, U3c, U6.
    - **Assumptions to check first:** none; UV32 re-read in this review.
    - **Risks:**
      - *No profile:* the snapshot is `None` and the worker passes `""` and an empty set, as now; U14's 115 goldens and the worker-turn test pin it.
      - *Layouts and gpt-oss:* placement is Phase 2's code (UD48, UD53); the tests run `system_ok`, `short_system`, `flatten_user` and Harmony, and the prompt contract's check.
      - *Hard rules:* unchanged text, above the block (§5.3); Phase 2 measured them.
      - *External engine:* same messages; one worker-turn test on the HTTP path's message build.
      - *`@help`, voice, "Try again":* same pipeline; `@diagnostics` excluded and tested.
      - *Small windows:* the block isn't yet in the budget; U3b follows directly, and the branch doesn't merge before it.
      - *Speed:* one store read and one detector call per turn (the detector takes about 60 µs on the fixture's 200 made-up profiles, measured in this review).
    - **Tests:** new `tests/test_user_instructions_turn.py`: the snapshot (none, blank, active, excluded, a change mid-turn); worker turns on Phase 2's bench (UD58): the block in the messages in each layout and on Harmony, absent without a profile and on `@diagnostics`, the governed set in both `build_prompt_blocks` and the policy; changed: none expected.
    - **Acceptance:** the new tests pass; U14 unchanged (115); the suite matches the baseline; a manual turn in a scratch `HOME` with a profile written into the JSON shows the block in the LLM debug log (§7.6).
    - **Rollback:** revert the commit; nothing is stored.
    - **Size:** M.
    - **As built (2026-12-19).**
      - **The snapshot:** `TurnInstructions(layers, block, block_chars, hash8, governs, skipped_reason)` in `core/user_instructions/types.py`, frozen, with an `active` property (a block is there). `resolve_turn_instructions(*, excluded_reason=None, store=None)` in `prompt.py` reads `active_instructions()` once, renders the user layer with `render_instructions_text`, takes `governs` from `governed_dimensions(body)` and `hash8` from SHA-256 of the block. It imports the detector only when a profile is active, so `prompt.py`, which `core/prompt_blocks.py` loads at start, still loads nothing else of the package.
      - **The worker** takes it beside `resolve_preference_policy` as `self._turn_instructions`, excluded on `@diagnostics`; it is reset at the start of every turn with the rest of the turn's state. The governed set goes through `_resolve_turn_context_for_turn` (a new `governed_dimensions` keyword) to `resolve_turn_context` and `resolve_reply_shape_policy`, which fill `ReplyShapePolicy.governed_dimensions`; the block and the set go to `build_prompt_blocks`. The engine, second passes and gpt-oss's guidance read that policy.
      - **Departures from the brief, both small, accepted by the owner on 2026-12-19:**
        - with no profile, the snapshot is a `TurnInstructions` with `skipped_reason = "none_active"` and an empty block, not `None` (the brief's risks said `None`), so U3c can record the reason without a special case. The worker passes `""` and an empty set, as before;
        - on `@diagnostics` with nothing active, the reason is `"none_active"`: an excluded path is the reason only when a profile would have applied.
      - **Unchanged:** the store's reads never raise (a damaged or unreadable file is reported and read as none, Phase 0's tests), so a bad file can't stop a chat turn; the eval tool's variants set the block and the governed set themselves, so its results don't depend on the store; the tests run under a temporary `HOME` (`tests/conftest.py`).
      - **New tests:** `tests/test_user_instructions_turn.py` (24): the snapshot (none, blank, active, excluded, a change after it is taken, a later stage replacing it); the governed set in the policy and the turn context; real worker turns on Phase 2's bench (UD58) in `system_ok`, `short_system`, `flatten_user` and Harmony, on a first message and after earlier replies (UD48, UD53), with the prompt contract's check; no block without a profile or on `@diagnostics`; the governed set in `build_prompt_blocks`, in the engine's policy and out of gpt-oss's guidance; a profile changed during the turn waits for the next one; the external engine's request carries the same block. Before the worker was wired, 17 of the 24 failed, all for want of the snapshot. **Changed tests:** none.
      - **Proof:**
        - 14 of 14 deliberate mistakes are caught (`u3a/mutation.py`);
        - U14 is unchanged: 116 cases (U8d added one to the brief's 115), 0 changed;
        - the 58 test files that touch the changed modules pass (6,534 tests and subtests);
        - the full suite: 22,516 tests, 24 of them new, the same 4 known failures (2 in `test_linux_ggml_release_verify`, 2 in `test_type_to_search`) and the known abort at exit (`u3a/2026-12-19_u3a_suite.xml`).
      - **Cost** (`u3a`, this machine): 2.8 µs a turn with no profile; with a profile of 4,000 characters, 6.8 ms on the first turn (the detector, once per text) and 43 µs on later ones. The block adds the body and 314 characters of introduction: 403 characters for the test's three-line profile, 4,314 for 4,000 characters (about 100 and 1,080 tokens at 4 characters a token). With no profile it adds nothing.
      - **Manual check** (§7.6), 2026-12-19: Qwen3.5-9B (Q6_K, every layer on the GPU, a context of 8,192, `system_ok`), a scratch `HOME` of its own (`../qube-scratch/home-u3a`), the test's profile written by hand into `instruction_profiles.json`, the LLM debug log on, two turns of one chat on the NONE route (`u3a/manual_check.py`, `u3a/manual/`):
        - first message: the block in the system message between the persona and Qube's rules; the rules after it unchanged; `reply_shape.structured_default`, `align.soft_length` and `nudge.format` dropped for length and format;
        - follow-up: no block in the system message; the last user message starts with `[USER INSTRUCTIONS]` and the question follows `[USER QUESTION]`; `align.soft_length` and `nudge.format` dropped;
        - the replies, for the record only (adherence is U7's): both in British spelling and under 120 words; the first wrote its steps as a paragraph, the second used bullet points.
      - **Not yet:** the block isn't in the budget; U3b follows, and the branch doesn't merge before it. No user can set a profile before Phase 4, so no help or changelog line yet.
      - **Commit:** `c2ed14d`.
- **U3d. The "User prefs" hint while a profile is active** (S). New, split from U3a (kick-off item 5).
  - *Touches:* `resolve_preference_policy` and the inferred fields (`core/preference_policy.py:125–153`); the worker's call (`workers/llm_worker.py:3336`).
  - *Tests:* inferred preferences leave the hint while a profile is active; explicit ones stay.
  - **Brief (2026-12-19)**
    - **Goal:** while a profile is active, the "User prefs" hint carries only what the user set in Settings.
    - **Change and why:** implements UD17; addresses UV28 and UV44. Inferred values are keyword guesses and would fight the profile's wording. `resolve_preference_policy` (`core/preference_policy.py:138`) takes `drop_inferred: bool = False`; the worker passes `True` when the snapshot is active. Units keep shaping web weather queries (UD5).
    - **Touches:** `core/preference_policy.py:125–153`; `workers/llm_worker.py:3336`.
    - **Leaves alone:** the hint with no profile (U14); explicit Settings values; inference itself (`core/preference_inference.py`); web queries.
    - **Depends on / unblocks:** U3a / —.
    - **Assumptions:** none.
    - **Risks:** *no profile:* the default keeps today's merge; U14 pins it. *Length:* with UD17 the hint loses its inferred verbosity (UV44); a profile that sets length governs it, one that doesn't leaves length to Qube's defaults, as with no inferred value.
    - **Tests:** `tests/test_preference_policy.py`: with `drop_inferred`, inferred fields are gone and explicit ones stay; a worker turn with a profile has no inferred field in the hint.
    - **Acceptance:** the tests pass; U14 unchanged; the suite matches the baseline.
    - **Rollback:** revert the commit.
    - **Size:** S.
    - **As built (2026-12-19).**
      - **The policy:** `resolve_preference_policy` (`core/preference_policy.py`) takes `drop_inferred: bool = False`, keyword-only. With it, the inferred values are left out; Settings values and session overrides stay.
      - **The worker** keeps today's policy for the web query rewrite and the snippets' units (`apply_tool_policy`, `format_web_snippets`), so inferred units still shape web weather queries, as UD17 and UD5 say. When the turn's snapshot is active it resolves a second policy with `drop_inferred=True`, right after the snapshot, and the prompt's hint (`compact_prompt_context`) and the line that goes with it (`has_presentation_prefs`, which adds `prefs.apply`) read that one. With no profile both are the same object, so nothing changes.
      - **What a user sees:** with a profile and only inferred values, the prompt has neither "User prefs: …" nor the line "Apply stored presentation preferences silently…": there is nothing left to apply (the owner accepted this on 2026-12-19). With units set in Settings, both stay, with the units only. The hint loses its inferred verbosity, as UV44 foresaw.
      - **Departure from the brief, accepted by the owner on 2026-12-19:** the worker's turn tests are in `tests/test_user_instructions_turn.py`, beside U3a's, which has the bench; the policy's tests are in `tests/test_preference_policy.py`, as the brief says.
      - **New tests:** in `tests/test_preference_policy.py` (4): inferred values stay by default; without them nothing is left; Settings values and session overrides stay; web weather queries keep inferred units. In `tests/test_user_instructions_turn.py` (5): worker turns with inferred units and verbosity, without a profile (the hint as today), with one (no hint and no line), with units set in Settings (the hint keeps them), and a web weather turn with and without a profile, whose query keeps the inferred units. Before the change, the 4 policy tests and the 2 turns with a profile failed; the 3 others pass both before and after. **Changed tests:** none.
      - **Proof:**
        - 8 of 8 deliberate mistakes are caught (`u3d/mutation.py`), among them a web query that reads the hint's policy;
        - U14 is unchanged: 116 cases, 0 changed;
        - the 61 test files that touch the changed modules pass (6,552 tests and subtests);
        - the full suite: 22,525 tests, 9 of them new, the same 4 known failures and the known abort at exit (`u3d/2026-12-19_u3d_suite.xml`).
      - **Cost:** the second policy, only on turns with a profile, takes about 1 µs here.
      - **Commit:** `3e5f52c`.
- **U3b. The budget** (S).
  - *Touches:*
    - the `instructions_chars` keyword on `_room_after_fixed_costs`, `retrieval_char_budget` and `history_token_budget` (`core/retrieval_budget.py:91–210`), and on `_minimum_history_tokens` once UV77's fix is merged. Without it, a long profile could overflow a 2,048-token window;
    - `_turn_budget_inputs` (`workers/llm_worker.py:340–352`) and its two callers (`:1110–1175`);
    - both traces.
  - *Tests:* the S10 and S17 budget tests, with instructions.
  - **Brief (2026-12-19)**
    - **Goal:** the budget counts the block, so a profile never overflows the window, and a turn it can't hold goes without it (UD57).
    - **Change and why:** implements UD57; addresses UV84 and UV94.
      - the `instructions_chars` keyword on `_room_after_fixed_costs`, `retrieval_char_budget`, `history_token_budget` and `_minimum_history_tokens` (`core/retrieval_budget.py:106–215`), counted at 4 characters a token, as the fixed costs are;
      - `instructions_fit(...)`: false when, with no history, the answer would get less than its minimum;
      - `_turn_budget_inputs` (`workers/llm_worker.py:341`) returns the block's length; when `instructions_fit` is false the worker leaves the block out (`skipped_reason = "window"`) and budgets without it;
      - both traces record `instructions_chars`.
    - **Touches:** `core/retrieval_budget.py`; `workers/llm_worker.py:341`, `:1126`, `:1168`.
    - **Leaves alone:** budgets with no profile (every keyword defaults to 0); the floors; retrieval's cap.
    - **Depends on / unblocks:** U3a / U3c (the skip reason), U4b (the note's wording, after this decision).
    - **Assumptions:** UV94's estimates; the real cost differs by tokenizer (UV12: 3.98–5.32 characters a token), so the test pins the estimate, not a model.
    - **Risks:** *no profile:* defaults keep every number; the S10, S17 and #122 tests pin them. *Small windows:* the purpose; tests at 2,048, 3,072 and 4,096.
    - **Tests:** `tests/test_s17_history_window.py` and `tests/test_s10_evidence_pack.py` with instructions; new cases: UV94's table, `instructions_fit` at its edges, a worker turn at 2,048 with sources and 2,000 characters goes without the block and says why.
    - **Acceptance:** UV94's numbers reproduced by the tests; no budget changes with no profile; the suite matches the baseline.
    - **Rollback:** revert the commit.
    - **Size:** S.
    - **As built (2026-12-19).** The measurement before any code found UV96, and the owner decided two things on 2026-12-19: the profile check counts the skills reserve, as the budget already does; a turn that goes without the profile is built exactly as a turn with no profile.
      - **The budget** (`core/retrieval_budget.py`): `instructions_chars` on `_room_after_fixed_costs`, `retrieval_char_budget`, `history_token_budget` and `_minimum_history_tokens`, at 4 characters a token, each defaulting to 0. `_free_after_minimums` holds `_minimum_history_tokens`' arithmetic before the clamp; `instructions_fit` is false when that falls below 0 with the block and the current question counted, and true with no block or an unknown window.
      - **What the block costs:** `prompt_chars` (`core/user_instructions/prompt.py`) is the longest the block gets in any layout: its system frame, and the line for a turn without sources when the profile's words speak of sources. It is cached, since a turn asks four times. UV94's 343, 593 and 1,093 tokens are reproduced.
      - **The worker:** `_turn_instructions_chars` gives that length while the snapshot holds a block, else 0. `_turn_budget_inputs` returns it beside the skills reserve and the completion budget, and both budget helpers pass it on. `_fit_turn_instructions_to_window` runs just before the S17 fit, once the turn's sources and attached text are known; when `instructions_fit` is false, the snapshot becomes `snapshot.left_out("window")` and a log line says why. `left_out` (`core/user_instructions/types.py`) empties the block and the governed set, so Qube's soft hints come back, and keeps `block_chars` and `hash8` for U3c. U3d's second preference policy is now read just before the prompt is built, after that check, so a left-out turn keeps the whole "User prefs" hint. Both traces record `instructions_chars`: what the budget counted, 0 with no profile or when it is left out.
      - **Where a profile is left out** (the default skills reserve, made-up bodies): on 2,048 tokens, from about 3,300 characters on a plain turn and about 340 with sources; on 2,560 with sources, from about 2,390; from 3,072 tokens, never. Attached text counts double and brings the sources' costs, so it lowers these.
      - **Departures from the brief, accepted by the owner on 2026-12-19:**
        - the current question counts in `instructions_fit` (`question_tokens`): the worker passes the last message when it is the user's, else `self.prompt`, by the turn's counter. It can't give way: without it, a profile that fitted left the question over the history budget on 2,048 with sources;
        - the worker's turn tests are in `tests/test_user_instructions_turn.py`, beside U3a's and U3d's, which has the bench; the budget's tests are in the S10 and S17 files, as the brief says;
        - UV94's table is reproduced as UV94 measured it, without the reserve, and pinned again with the default reserve.
      - **New tests** (17):
        - `tests/test_s17_history_window.py` (11): nothing changes without instructions; UV94's table; the same with the default reserve; `instructions_fit` at its edges, the question included; the line for a turn without sources is counted; the real prompt, block included, never overflows when the check says it fits (2,048 to 8,192 tokens, with and without sources, four history sizes). On the worker: the budget counts the block; nothing without one; a 2,048-token turn with sources leaves a 2,000-character profile out; windows that hold it keep it; the question counts, by the turn's counter.
        - `tests/test_s10_evidence_pack.py` (2): the block is a fixed cost of the retrieval budget; the S10 matrix with a 2,000-character profile never overflows.
        - `tests/test_user_instructions_turn.py` (4): on the bench, a 2,048-token turn with a web source and a 2,000-character profile goes without it and sends exactly the messages of a turn with no profile; three windows that hold it keep it, and the traces record its length.
        - Before the change, the S17 and turn files failed to import (`prompt_chars`, `instructions_fit`), and S10's two new tests failed. **Changed tests:** none; S17's `_turn` and the S10 and S17 prompt helpers take an optional block.
      - **Proof:**
        - 18 of 18 deliberate mistakes are caught (`u3b/mutation.py`);
        - U14 is unchanged: 116 cases, 0 changed;
        - the 46 test files that touch the changed modules pass (4,209 tests, 1,861 subtests);
        - the full suite: 22,817 by its count, which includes subtests (U3d's run: 22,525): the 17 new tests and 275 new subtests, the same 4 known failures and the known abort at exit (`u3b/2026-12-19_u3b_suite.xml`).
      - **Cost:** with a profile, the first read of its length takes about 0.3 ms for 4,000 characters (0.08 ms for 1,000), later ones 0.06 µs, and the check about 1 µs. Nothing on turns with no profile.
      - **Commit:** `b01b636`.
- **U3c. Telemetry and guards** (S).
  - *Touches:*
    - `RoutingDebugBuffer.merge_instructions_into_latest`, beside `merge_skills_into_latest` (`mcp/routing_debug.py:387`), with the fields of §5.9;
    - the turn-diagnostics bundle;
    - ~~`core/user_instructions/` added to `tests/test_skills_router_non_regression.py`~~: already there (Phase 0; kick-off item 5);
    - ADR 005, "User instructions are prompt-only, rank below Qube's hard rules, and replace Qube's soft hints on the dimensions they set", in `docs/adr/`.
  - *Tests:* the routing-debug record holds no text.
  - **Brief (2026-12-19)**
    - **Goal:** each turn records whether instructions applied, and why not, without their text or name.
    - **Change and why:** implements UD9 and UD19 (§5.9). `RoutingDebugBuffer.merge_instructions_into_latest` beside `merge_skills_into_latest` (`mcp/routing_debug.py:387`), with `instructions_active`, `instructions_profile_id`, `instructions_chars`, `instructions_hash8`, `instructions_governs`, `soft_hints_dropped` (tier names from `PromptBlocks`) and `instructions_skipped_reason`; the diagnostics bundle shows them through `_compact_routing_record` (`core/turn_diagnostics_bundle.py:237`); ADR 005 in `docs/adr/`.
    - **Touches:** `mcp/routing_debug.py`; `core/turn_diagnostics_bundle.py`; `workers/llm_worker.py` (one merge call); `docs/adr/005-user-instructions-prompt-only.md`.
    - **Leaves alone:** prompts; the guard test (already covers the package).
    - **Depends on / unblocks:** U3a, U3b / U4b (the chips read `governs`).
    - **Assumptions:** none.
    - **Risks:** *privacy:* a test asserts no record or bundle holds the body or the name, with a body made of a unique marker.
    - **Tests:** the routing-debug record and the bundle with and without a profile; the marker test.
    - **Acceptance:** the tests pass; a manual turn shows the fields in `routing_debug.log` and in `@diagnostics` (§7.6).
    - **Rollback:** revert the commit.
    - **Size:** S.
    - **As built (2026-12-19).** The measurement before any code found UV97 and UV98. The owner decided on 2026-12-19: routing_debug.log is written at the end of the turn, in U3c; UV98 is fixed later.
      - **The fields:** `TurnInstructions.trace_fields` (`core/user_instructions/types.py`) gives §5.9's seven: whether the block applied, the user layer's profile id, the body's length as the editor counts it (UD9; not `block_chars`, the rendered length), `hash8`, the governed dimensions sorted, the tier names in `PromptBlocks.dropped_soft`, and the skip reason. A turn left out by the window (U3b) keeps its length and hash, with the reason `window`. Never the text or the name.
      - **The record** (`mcp/routing_debug.py`): `merge_instructions_into_latest`, beside `merge_skills_into_latest`, copies them into the decision and into `trace["instructions"]`; `serialize_record_for_log` writes `instructions` in the compact line.
      - **The worker:** one merge call just after `build_prompt_blocks`, where the dropped hints are known. It runs on every chat turn: with no profile it records `none_active`, on `@diagnostics` `diagnostics`.
      - **routing_debug.log at the end of the turn (UV97):** the retrieval-outcome, skills and history-degeneration merges no longer write the line; the end-of-turn writes do, so the line carries every merge. When a turn ends before them (an error, an early return), `run()`'s `finally` writes the turn's record, only if it was made during this turn, and once (`_persist_turn_routing_debug_record`).
      - **The prompt stays out of the log:** with the developer flag `QUBE_ENGINE_INPUT_TRACE=1`, the end-of-turn record holds `engine_input_trace`, the whole prompt. `serialize_record_for_log` leaves it out of the line, compact and verbose; the in-app record keeps it, and `docs/logging_and_diagnostics.md` says so. Before the UV97 fix it never reached the log.
      - **`@diagnostics`:** the copy stored with the reply (`core/turn_forensics.py`), the live buffer (`_compact_routing_record`) and the log (`_find_routing_in_jsonl`) each carry `instructions`.
      - **ADR 006** (`docs/adr/006-user-instructions-prompt-only.md`), listed in `docs/adr/README.md`.
      - **Departures from the brief, accepted by the owner on 2026-12-19:**
        - the ADR is number 006: 005 was taken (the index's planned EntityOccurrence ADR, and `docs/web_content_fetch_plan.md`'s "ADR 005 — Discovery ≠ evidence");
        - `core/turn_forensics.py` and `_find_routing_in_jsonl` change too: `@diagnostics` reads the copy stored with the reply first, and the log after the buffer;
        - the UV97 fix in the worker (three writes removed, one fallback), on the owner's decision;
        - the whole-prompt trace stays out of routing_debug.log, on the owner's decision; `docs/logging_and_diagnostics.md` changes with it;
        - the fields come from the snapshot (`trace_fields`), not from the worker;
        - the worker's tests are in `tests/test_user_instructions_turn.py`, which has the bench.
      - **New tests** (15):
        - `tests/test_routing_debug.py` (3): the merge, copied; the log line carries the fields; no line carries the whole-prompt trace, compact or verbose, and the in-app record keeps it.
        - `tests/test_turn_diagnostics_bundle.py` (3): the bundle shows them from the stored copy, the live buffer and the log.
        - `tests/test_user_instructions_turn.py` (9): the snapshot's fields hold no text or name; each turn records whether the profile applied, with and without one; a turn left out by the window records why; `@diagnostics` shows the fields; the log gets one line per turn, with skills, history degeneration and the fields; a turn that fails still writes its line; a turn that fails before its record writes no earlier one; with a unique marker as body and name, no record, log line, bundle or stored row holds either.
        - Before the change, 12 of the first 14 failed; the two failed-turn tests passed on the old code, and guard the new write. **Changed test:** `test_compact_schema_and_optional_blocks` now expects the whole-prompt trace to be absent from the line, on the owner's decision.
      - **Manual check** (§7.6; Qwen3.5-9B Q6_K, 8,192 tokens, the `system_ok` layout; `u3c/manual_check.py`, `u3c/manual/report.json`): a made-up profile written by hand, two turns and an `@diagnostics` turn, with the app's log sink in a scratch `HOME`.
        - routing_debug.log has 3 lines, one per turn, each with the fields. Turns 1 and 2: active, governing format and length; 3 soft hints dropped on the first message (`reply_shape.structured_default`, `align.soft_length`, `nudge.format`) and 2 on the follow-up. Turn 3: not active, `diagnostics`.
        - Neither the log nor the bundle holds the text or the name; the bundle took the copy stored with the reply. The LLM debug log has the block, in the system message and then before the question.
        - The model's explanation misread the dropped hints as applied (UV99).
      - **Proof:**
        - 19 of 19 deliberate mistakes are caught (`u3c/mutation.py`);
        - U14 is unchanged: 116 cases, 0 changed;
        - the 52 test files that touch the changed modules pass (4,267 tests, 1,861 subtests), apart from `tests/test_system_settings_ui_smoke.py`: it errors 10 times in a partial run, the same on the commit before, and passes in the full suite;
        - the full suite: 22,832 by its count (U3b's run: 22,817): the 15 new tests, the same 4 known failures and the known abort at exit (`u3c/2026-12-19_u3c_suite.xml`).
      - **Cost:** one small dictionary and its copy per turn.
      - **Commit:** `c34a2ec`.
- *Acceptance for U3:*
  - the suite matches the baseline;
  - a manual turn in a scratch `HOME`, with a profile written by hand into the JSON, shows the block in the LLM debug log and the routing-debug fields (§7.6).

**U6. Deep research synthesis** (UD18; M).
- *Touches:*
  - `build_deep_research_system_prompt` and `synthesize_deep_research_findings` (`core/knowledge/deep_research_synthesis.py:99–121`, `:143–`) take the block, with the scope line;
  - `workers/deep_research_worker.py` takes its snapshot at job start;
  - decomposition stays excluded: it has its own task policy (`core/llm_execution_contract.py:55–61`).
- *Tests:* `tests/test_deep_research_synthesis.py`, with and without instructions; U14b unchanged without them.
- **Brief (2026-12-19)**
  - **Goal:** a report's findings follow the profile's language and tone; the report's structure stays.
  - **Change and why:** implements UD18; addresses UV10 (instructions only), UV31, UV95. `build_deep_research_system_prompt` (`core/knowledge/deep_research_synthesis.py:99`) takes `user_instructions: str = ""` and adds the block after the synthesizer persona with the scope line ("Apply these instructions to the language and tone of the findings only; keep the structure below"); `synthesize_deep_research_findings` (`:143`) passes it; the worker takes its snapshot when the job starts (`workers/deep_research_worker.py:334`), and passes it at `:302`.
  - **Touches:** those three places; the scope line is new prompt text, so it gets a tier-table row (A2).
  - **Leaves alone:** decomposition (`core/llm_execution_contract.py:55–61`); the report's skeleton and headings; forced skills (UV10's other half, U12); the prompt with no profile (U14b).
  - **Depends on / unblocks:** U3a / U12.
  - **Assumptions:** none.
  - **Risks:** *no profile:* U14b's deep research golden unchanged. *Think:* one prompt for both (UV95); a long profile can move a report near the limit to findings without reasoning, reported as today. *Language:* "Reply in German" gives German findings under English headings (UV31); help says so (U5).
  - **Tests:** `tests/test_deep_research_synthesis.py` with and without instructions; the scope line present only with them; the snapshot taken once per job.
  - **Acceptance:** the tests pass; U14b unchanged; one manual report with a language profile (§7.6).
  - **Rollback:** revert the commit.
  - **Size:** M.
  - **As built (2026-12-19).** The measurement before any code found that a long profile can cut a report's findings on a 4,096-token window, or leave the prompt too long for it (`u6/room_table.txt`). The owner chose on 2026-12-19: UD59 (a job the window can't hold goes without the profile), the 512-token minimum, and UV100 recorded for later.
    - **The prompt** (`core/knowledge/deep_research_synthesis.py`): `build_deep_research_system_prompt(…, user_instructions="")` puts the block, in its system frame, right after the persona, and the scope line after the frame, as Qube's own text: "Apply these instructions to the language and tone of the findings only; keep the structure below.". Guidance, structure and citation rules follow unchanged. Without a block, the text is unchanged: U14b's six deep research goldens are.
    - **The window (UD59):** `instructions_fit_synthesis` counts the system and user messages as the chat budget does (`estimate_tokens`: ASCII at 4 characters a token, other characters one each), with the template's tokens and the engine's 64-token margin. It is true when the findings keep at least 512 tokens, or their whole limit when that is smaller, and when the window is unknown. `synthesize_deep_research_findings(…, user_instructions, n_ctx)` checks after the sources are numbered. When the block doesn't fit, it sends exactly the prompt with no profile, and the result says `window`.
    - **The worker** (`workers/deep_research_worker.py`): `_job_instructions` takes the snapshot once, as the worker takes the job off its queue; a store that can't be read means no profile. `_finalize_report` passes the block and the synthesis model's window (`_active_context_window`: the loaded window, else the configured limit). The job's diagnostics gain `instructions_active` and `instructions_skipped_reason` (`none_active` or `window`), never the text or the name.
    - **Decomposition** is unchanged: it never gets the block.
    - **§5.4** gets a tier-table row for the deep research prompt and the scope line: hard. Deep research drops no soft hint (UD18), so nothing is tagged in code.
    - **Departures from the brief, on the owner's decision of 2026-12-19:**
      - the window check (UD59) and the two diagnostics fields;
      - the check counts with `estimate_tokens`, which counts characters beyond ASCII one each, so a profile in another script costs more. The proposal said 4 characters a token;
      - the worker's tests are in `tests/test_deep_research_synthesis.py`, as the brief says, beside the synthesis tests.
    - **New tests** (13, in `tests/test_deep_research_synthesis.py`):
      - the synthesis (7): no profile leaves all six prompts unchanged; the block follows the persona, framed, with the scope line, and the rest is unchanged; the synthesis sends it; a window that can't hold it leaves it out and sends exactly the prompt with no profile, and windows that hold it, or an unknown one, keep it (5 subtests); the check at its edges, a smaller limit and characters beyond ASCII; failed findings still say why it was left out; no call, no reason.
      - the worker (6): the job sends its snapshot and says so in its diagnostics, and the report keeps its headings; a small window leaves it out and says `window`; no profile and no snapshot are the same job; an unknown window keeps it; one snapshot per job, two jobs with two profiles; a store that can't be read means no profile.
      - Before the change, the file failed to import (`DEEP_RESEARCH_INSTRUCTIONS_SCOPE`, `instructions_fit_synthesis`). **Changed tests:** none.
    - **Manual check** (§7.6; Qwen3.5-9B Q6_K, `system_ok` layout; `u6/manual_check.py`, `u6/manual/`): the real worker's `_finalize_report` over 8 frozen made-up sources (12,096 characters), with a made-up profile in a scratch `HOME`'s store; nothing searched.
      - 8,192 tokens, "Write every answer in German…" (100 characters), Think off: German findings (304 words), 13 citations, the report's English headings unchanged.
      - The same with Think on: German findings with German `###` subsections, which the prompt allows (Findings, strengths and limits, open questions), 13 citations; the reasoning took its 2,048-token budget (UV95).
      - 4,096 tokens: the same profile stays, with the same findings. A 3,031-character profile is left out (`window`): English findings, 19 citations, status ok.
      - The same 3,031-character profile with the check turned off (the brief as written) also wrote German findings (237 words, 7 citations): on Qwen the window had about 470 tokens left, under the 512 minimum, so UD59 leaves it out either way. Qwen's tokens hold 4.64 characters on this prompt, so the estimate is cautious there (UV101).
    - **Proof:**
      - 18 of 18 deliberate mistakes are caught (`u6/mutation.py`);
      - U14 is unchanged: 116 cases, 0 changed;
      - the 31 test files that touch the changed modules pass (3,777 tests, 512 subtests);
      - the full suite: 22,850 by its count (U3c's run: 22,832): the 13 new tests and their 5 subtests, the same 4 known failures and the known abort at exit (`u6/2026-12-19_u6_suite.xml`).
    - **Cost:** one estimate over the prompt per job with a profile, about a millisecond; nothing with no profile.
    - **Commit:** `e4d2a05`.

- **U3e. What the budget counts (UV96, UV101)** (M). New, after Phase 3's PR (#128), on the owner's decision of 2026-12-19. UV96 and UV101 are fixed before Phase 4, which shows profiles to users. U3f follows.
  - **Brief (2026-12-19).** Measured before any code (`../qube-scratch/instructions/u3e/`: `BRIEF.md`, `measure.txt`, `overflow/`).
    - **Goal:** a small-window turn keeps room only for what can be in its prompt, and a profile is left out exactly when it doesn't fit, in any language.
    - **Change and why:**
      - UV96: the skills reserve only when a skill can come, else none (UD60);
      - UV101: the block counted with the loaded model's tokenizer, else `estimate_tokens`, never at 4 characters a token, in chat and deep research (UD61); the budget's instructions term in tokens.
    - **Touches:**
      - `workers/llm_worker.py`, `core/retrieval_budget.py`, `core/user_instructions/prompt.py`, `core/knowledge/deep_research_synthesis.py`, `workers/deep_research_worker.py`;
      - the S10, S17, turn and deep research tests; the interface map.
    - **Leaves alone:** every prompt's text (U14); UD57's and UD59's rules and the 512-token minimum; how skills are chosen; the measured fixed costs.
    - **Depends on / unblocks:** #128 / Phase 4's kick-off (the Settings notes' thresholds, UD54), U3f.
    - **Assumptions:** the engine's `count_tokens` can be called from the deep research thread, as from the chat worker's.
    - **Risks:**
      - UV96 changes budgets with no profile, for every small-window user;
      - tokenizing costs a few milliseconds a turn with a profile.
    - **Tests:**
      - the reserve with and without a skill that can come;
      - the block counted by a counter;
      - a profile that characters / 4 undercounts is left out;
      - deep research with a counter.
    - **Acceptance:**
      - the tests pass; U14 unchanged; the suite at its baseline;
      - the overflow turn rerun: Mistral 7B on 4,096 tokens leaves the Greek profile out and answers, and keeps an English one.
    - **Rollback:** revert the commit.
    - **Size:** M.
  - **As built (2026-12-20).** On `feat/user-instructions-phase3-followups`, from `main` at `9320bd3` (#128).
    - **The skills reserve (UD60)** (`workers/llm_worker.py`):
      - `_turn_skills_reserve_chars` gives the user's whole skills budget when auto-detection is on or the turn forces a skill, else 0. Settings that can't be read keep the default 1,200.
      - `_turn_forced_skill_ids` gives the forced skills: those attached with `@`, and `scientific_research` on a turn with scientific-evidence sources. `activate_skills` now takes them from it as well, so the reserve and the skills chosen can't disagree.
      - Everything that decides is known before the budget runs: the evidence bundle is set before it, and nothing changes it after.
    - **The count (UD61):**
      - `prompt_tokens(text, count=None)` (`core/user_instructions/prompt.py`), beside `prompt_chars`, gives the most tokens the block adds in either layout, by the counter when given, else by `estimate_tokens`.
      - `_turn_instructions_tokens` counts the block once a turn, with the turn's counter (`_turn_token_counter`: the built-in engine's tokenizer, else none). Its memo keeps the block and how it was counted, never the counter, and is cleared at turn start.
      - `_turn_budget_inputs(worker, count_tokens)` returns those tokens, beside the reserve and the completion budget.
    - **The budget** (`core/retrieval_budget.py`): `instructions_tokens` replaces `instructions_chars` on `_room_after_fixed_costs`, `retrieval_char_budget`, `history_token_budget`, `_free_after_minimums`, `_minimum_history_tokens` and `instructions_fit`.
    - **Traces and logs.** Both budget traces keep `instructions_chars` and gain `instructions_tokens`. The line for a profile left out gives both counts and the counter used.
    - **Deep research:**
      - `instructions_fit_synthesis(…, count_tokens=None)` and `synthesize_deep_research_findings(…, count_tokens=None)` take a counter;
      - the worker passes the synthesis model's counter (`_synthesis_token_counter`, through `_turn_token_counter`) when the job has a block, and counts nothing without one.
    - **Departures from the brief:** none in behaviour.
      - `prompt_tokens` has no cache of its own. A module cache would hold the engine's tokenizer, and so the model, after an unload, so the worker counts once a turn instead. One count of 4,000 characters takes about 2–3 ms on Qwen3.5-9B's vocabulary.
      - The skills activation call reads the forced skills from the new helper, an equivalent expression.
      - A changelog line for UV96, the only change users see before Phase 4.
    - **Changed tests:**
      - U3b's budget tests pass tokens instead of characters, at the same edges (1,912 characters became 478 tokens).
      - The S17 worker tests' skills settings say `enabled=True`. Without the field, the reserve came from the fallback for unreadable settings.
      - The S10 and S17 prompt-count helpers take an optional counter, the estimate by default.
    - **New tests:**
      - S17 (6, and checks in one more):
        - the block in tokens, never characters / 4;
        - a profile the turn holds never overflows by a denser tokenizer's count;
        - the reserve only when a skill can come (7 cases, the user's budget, unreadable settings);
        - activation gets the skills the reserve counts;
        - the block counted with the turn's counter, once a turn, again after the turn's reset;
        - a Greek profile characters / 4 undercounts is left out;
        - the line for a turn without sources counted in tokens.
      - The turn file (1, and checks in two): the model's count decides whether a Greek profile fits, and the turn left out equals a turn with no profile; the traces carry `instructions_tokens`.
      - Deep research (3): the fit with a tokenizer; the synthesis with the counter it is given; the job counts with the synthesis model's tokenizer, not on an external engine or without a profile.
    - **Manual check** (`u3e/overflow_check.py`, `u3e/overflow/`; a made-up profile in a scratch `HOME`'s store, one first turn): Mistral 7B v0.3 Q4_K_M, 4,096 tokens, a first question with no sources.
      - Before U3e (the measurement): a 4,000-character Greek profile was kept, the prompt came to 4,375 tokens, llama-cpp refused it, and the reply was the empty-output notice.
      - After: the same profile is left out (`window`) and the turn answers (1,525 characters). A 4,000-character English profile is kept (941 tokens by Mistral's count), and the reply is a short numbered list.
      - A 3,500-character Greek profile separates the two counts: 3,084 tokens by the estimate, which would fit, and 3,589 by Mistral's tokenizer, which doesn't. It is left out, by the model's count (the trace says `counter: model`), and the turn answers.
    - **Proof:**
      - 26 of 26 deliberate mistakes are caught (`u3e/mutation.py`). The first run missed one, the line for a turn without sources; a check was added, and it is caught;
      - U14 is unchanged: 116 cases, 0 changed;
      - the full suite: 22,966 by its count (9,485 test cases), with the same 4 known failures and the known abort at exit (`u3e/2026-12-20_u3e_suite.xml`).
    - **Commit:** `fd4e868`.

- **U3f. What `@diagnostics` sees (UV98, UV99, UV102)** (S). New, on the owner's decision of 2026-12-19: after U3e, before Phase 4's kick-off, on the same branch.
  - **Brief (2026-12-20).** Measured before any code (`../qube-scratch/instructions/u3f/`: `BRIEF.md`; `probe/`, the bench with the stub engine; `uv99/`, Qwen3.5-9B).
    - **Goal:**
      - each turn's routing record, its log line and the copy saved with the reply carry the budget's numbers (UV98);
      - `@diagnostics` reads the instruction fields right (UV99);
      - the real `@diagnostics` text is pinned (UV102).
    - **Change and why:**
      1. *UV98:* after the budget fills its two traces, the worker merges them into the newest record, in place;
      2. *UV99:* a section in the `@diagnostics` text explains the instruction fields, sent only when the explained turn involved a profile (UD62);
      3. *UV102:* U14 gains `@diagnostics` cases that render the real text.
    - **Touches:**
      - `workers/llm_worker.py`, `mcp/routing_debug.py`, `core/turn_diagnostics_prompts.py`;
      - U14's other cases and two new golden files;
      - the routing-debug, diagnostics-bundle and turn tests.
    - **Leaves alone:**
      - the budget and its numbers (U3e);
      - the snapshot's place and its other fields;
      - the bundle's structure and its 24,000-character cut;
      - U14's 116 cases;
      - the instruction fields (U3c).
    - **Depends on / unblocks:** U3e / Phase 4's kick-off, U21.
    - **Assumptions:** the newest record at the budget is the turn's own, as for the merges after it.
    - **Risks:**
      - every log line and bundle grows, with or without a profile (numbers only);
      - `@diagnostics` replies after a profile turn are longer.
    - **Tests:**
      - the record, the log line and the saved copy with both traces;
      - the section's rule;
      - the new golden cases.
    - **Acceptance:**
      - the tests pass; U14's 116 cases unchanged;
      - the suite at its baseline;
      - the UV98 probe and the UV99 check rerun on the built code.
    - **Rollback:** revert the commit.
    - **Size:** S–M.
  - **As built (2026-12-20).** The owner chose on 2026-12-20, in each case the recommended option:
    - the merge after the budget;
    - the section only after a turn that involved a profile (UD62);
    - the wording as measured;
    - UV102 pinned in this stage;
    - the dated notes.
    - **The budget traces (UV98):**
      - `RoutingDebugBuffer.merge_budget_into_latest(*, retrieval_budget, history_window)` (`mcp/routing_debug.py`) fills them into the newest record's `trace.retrieval_outcome` and its decision, in place, and keeps every other field. It changes nothing when the record has no outcome, or when neither trace is given.
      - The worker calls it right after it writes the two traces, and tells the UI, as the other merges do.
      - The log line is written at the end of the turn (UV97), and the saved copy is taken from the buffer when the reply is saved, so both carry the traces, and so does `@diagnostics`.
    - **The `@diagnostics` text (UV99, UD62)** (`core/turn_diagnostics_prompts.py`):
      - `_INSTRUCTIONS_FIELDS_SECTION` holds the measured wording.
      - `explained_turn_involved_instructions(bundle)` is true when the bundle's routing record says `instructions_active` is true (the boolean itself), or that the profile was left out for the window.
      - `diagnostics_system_addendum(bundle=None)` adds the section, after a blank line, only then. The worker passes the bundle it built; a bundle that fails to build gets today's text.
      - With no profile behind the explained turn, the text is byte-identical to before (checked against `main`'s module).
    - **U14 (UV102):** `DiagnosticsCase` in `tests/prompt_characterisation_other_cases.py`, with two golden files in `other/`: `diagnostics_no_profile` (today's text) and `diagnostics_with_profile` (with the section). U14 now has 118 cases: the 116 unchanged, and the 2 new.
    - **Departures from the brief:** a changelog line for UV98, which users of **Under the hood** see.
    - **New tests:**
      - `tests/test_routing_debug.py` (3): the merge (no record, no outcome, nothing given, in place, a copy kept); one trace given; the log line;
      - `tests/test_user_instructions_turn.py` (2, one of them run twice): every copy of the record carries the budget, plain with a profile and with sources without one; `@diagnostics` explains the fields after a turn with a profile and after one left out for the window, and not after one with no profile;
      - `tests/test_turn_diagnostics_bundle.py` (2): which turns bring the section (13 subtests); the text with and without it;
      - U14: the 2 new cases.
      - **Changed tests:** none. The privacy test from U3c now also covers the filled traces: no text or name in the record, the log or the bundle.
    - **Measured on the built code:**
      - the UV98 probe (`u3f/probe_after/`): both traces in the record, its decision, every log line and the copy `@diagnostics` reads. The bench's bundle is 16,474 characters, against the 24,000-character cut (14,722 before);
      - the UV99 check, rerun: Qwen3.5-9B, three runs, the section sent in each (`u3f/uv99/labels_built.txt`). Two read `soft_hints_dropped` right ("Qube did not send them because your profile's format rules already dictated a bulleted list"), one doesn't mention it, and none reads it wrong; today's text read it wrong in 2 of 3. One reply links the router's `fallback` to the instructions loosely ("relied on these instructions rather than searching"), but not as U3c's run did. The replies are longer: about 1,650 characters on average, against 922 with today's text.
    - **Proof:**
      - 17 of 17 deliberate mistakes are caught (`u3f/mutation.py`);
      - U14: 118 cases, the 116 unchanged;
      - the full suite: 22,989 by its count (9,495 test cases), with the same 4 known failures and the known abort at exit (`u3f/2026-12-20_u3f_suite.xml`).
    - **Commit:** `14b1bbc`.

### Phase 4 — Settings UI and help: the release (U4, U5)

**Kick-off review (2026-12-20, §12.4).** Read-only, against `e862e1e`. Approved by the owner the same day, with every recommendation in item 3.

1. **References.** Since `31eb72f`, `main` gained S67 (#127), Phase 3 (#128) and U3e and U3f (#129). None touched a Phase 4 file. Phase 4's anchors now:
   - the page: `build_section` (`ui/views/settings/sections/ai_models.py:78`). Its cards, in order: Engine & routing (`:85`), Local models & Startup (`:110`), Generation (`:192`), Chat style & Reasoning skills (`:379–436`), Hardware & inference (`:438`), Auxiliary cognition (`:667`). The new card goes between Generation and Chat style (§5.11);
   - handlers: `SettingsView` is built from mixins (`ui/views/settings/settings_view.py:273`); it holds `self.llm_worker` (`:319`) and connects the native engine's `load_finished` to `_on_native_model_load_finished` (`:338`; `ui/views/settings/handlers/ai_models.py:254`); `hideEvent` (`:513`);
   - the store: `get_instruction_store()` (`core/user_instructions/store.py:377`), `load_problem` (`:144`), `list_profiles` (`:156`), `create_profile` (`:172`), `duplicate_profile` (`:178`), `rename_profile` (`:185`), `update_body` (`:191`), `delete_profile` (`:197`), `set_active` (`:204`); `LoadProblem` (`:46`); `InvalidProfileError` (`:55`), whose codes are `body_too_long`, `name_empty`, `name_too_long`, `name_taken` and `too_many_profiles`; `StoreWriteError` (`:63`); the limits in `types.py` (4,000, 60 and 50);
   - feedback: `governed_dimensions` (`core/user_instructions/governs.py:247`); `lint` and its draft notices (`core/user_instructions/lint.py:154`, `:25`); `window_note` and its notes (`core/user_instructions/window_note.py:28`, `:17`); UD51's word list `_SPEAKS_OF_SOURCES` (`core/user_instructions/prompt.py:32`);
   - the window the budget uses: `LLMWorker._active_context_window` (`workers/llm_worker.py:1153`): the loaded native window, else the setting;
   - dialogs: `PrestigeDialog(…, is_input=True, default_text=…)`, which gives `result_text` (`ui/components/prestige_dialog.py:197`); `SelectorButton` with a `QMenu`, as for the engine (`ai_models.py:91`);
   - the reset: `SECTION_SETTING_KEYS["ai.models"]` (`core/settings_section_reset.py:19`) and its dialog (`ui/views/settings/handlers/persistence.py:640`);
   - the tour: `build_settings_ai_models_tour` (`ui/onboarding/tours/settings/ai_models.py:59`), 13 steps from `welcome` to `chat_template_reset`;
   - the controls help: `core/help_settings_controls.py` reads the labels from each section's source files by pattern (`SECTION_SOURCE_FILES["ai.models"]`, `:16`), and `scripts/generate_help_reference.py` writes `generated/controls/ai-models.md`;
   - help: the sources under `assets/help/en/source/` (`features/settings/ai-models.md` exists), the manifest (75 documents), the golden questions (`tests/fixtures/help_golden_questions.json`, 98) and `scripts/eval_help_golden.py`;
   - backups include `instruction_profiles.json` (`core/state_backup/paths.py:31`, U1). `pro.system_prompt_profiles` stays registered and gates nothing (`core/capabilities.py:92`, `:254`; UD2, UD10).
2. **Findings.**
   - Re-read and hold: UV14, UV15, UV16, UV22, UV33, UV56, UV57 and UV81. U5 writes what UV57 and UV81 say users should know.
   - **UV18**, dated note: the card will sit on the page whose reset dialog says it restores "every setting on the AI & Models page" (UD65).
   - **UV91**, dated note: the owner's decision for the release (UD63).
   - New: **UV103**, **UV104** and **UV105** (§3). UV103 is V142 of the knowledge-retrieval plan, met again.
   - Two timings on this machine, for the briefs' risks: a save of the store takes about 1 ms (median of 30, ten profiles of 4,000 characters, the file synced to disk); the lint and the detector together take about 4 ms on 3,900 characters.
3. **Decisions, all agreed on 2026-12-20.**
   - New: **UD63** (the release ships with the ship bar's gap and UV91 as known limits), **UD64** (names and the first run: settles UQ2, UQ3, UQ4 and UQ14), **UD65** (the reset keeps profiles), **UD66** (the wording under the editor: settles UQ15 and UD54's draft), **UD67** (the window note counts characters), **UD68** (text over the cap), **UD69** (the help tooling is fixed before U4c, outside this plan) and **UD70** (U4d).
   - No proposal of §4.2 is for Phase 4 (UD10 is Phase 6's).
4. **Assumptions.** None of A1–A14 is checked by a Phase 4 stage. New: **A15** (§12.7), checked by U4b before its code.
5. **Split.** U4a as written was L: the card, saving, the cap, the notices and four management actions. Management becomes **U4d** (S, UD70). Order: **U4a, U4d, U4b, U4c, U5.** U4c waits for the help tooling's fix (UD69).
6. **Interfaces.** As in the map (the store's API, `governed_dimensions`, `lint`, `window_note`), with these additions:
   - `speaks_of_sources(text) -> bool` in `core/user_instructions/prompt.py`: UD51's word list made public, for the sources note. The prompt's use is unchanged;
   - `sources_note(body) -> LintNotice | None`, beside `window_note`;
   - `LLMWorker.active_context_window() -> int | None`, a public name for `_active_context_window`, for the Settings page;
   - two new UI modules, so that `ai_models.py` doesn't grow by some 400 lines: `ui/views/settings/sections/ai_models_instructions.py` (the card) and `ui/views/settings/handlers/instructions.py` (`InstructionsHandlersMixin`). The section file joins `SECTION_SOURCE_FILES["ai.models"]`, so the controls help sees its labels.
   - `prompt_tokens` (U3e) isn't used in Phase 4 (UD67).
7. **Briefs:** under each stage below.

**U4. Settings card.**

- **U4a. The card** (M).
  - *Touches:* the AI & Models page, and handlers beside the existing ones in `ui/views/settings/handlers/ai_models.py`.
  - *Contents:*
    - the selector, the editor, the counter and cap;
    - saving after a pause, on focus-out and on close;
    - ~~New, Rename, Duplicate, and Delete with a `PrestigeDialog`~~: moved to U4d (kick-off item 5);
    - "None";
    - the corrupt-file notice.
  - *Tests:* UI tests with the `_qube_app` fixture: select, edit, save, the cap, ~~the delete confirmation~~ (U4d), "None", the corrupt-file notice, and nothing lost on close.
  - **Brief (2026-12-20)**
    - **Goal:** a user can choose a profile or "None", edit its text, and never lose it.
    - **Change and why:** §5.11's card, without management (U4d), and §5.2's notices; UD64 and UD68.
      - The card "Custom instructions", with the help anchor `instructions`, between Generation and Chat style & Reasoning skills.
      - **Profile:** a `SelectorButton` with "None (Qube's defaults)" and the names, in the store's order. Choosing one calls `set_active` and loads its text. "None" calls `set_active(None)`, keeps every profile and disables the editor.
      - **Editor:** a `QPlainTextEdit` whose placeholder shows three short made-up examples (language, length, format); a counter, "1,234 / 4,000", over the text as the store will save it (`normalize_body`).
      - **The cap** (UD68): typing past it is blocked; a paste inserts what fits and says so; a stored text over it shows in full, and saving waits until it is short enough.
      - **Saving:** 500 ms after the last keystroke, on focus-out, and when Settings hides (`hideEvent`, which closing the window also sends). An unchanged text isn't saved. A failed save (`StoreWriteError`) keeps the text in the editor, says "Couldn't save your instructions. Qube will try again when you next edit them.", and tries again at the next pause.
      - **Load problems** (§5.2): one line in the card, until the user dismisses it:
        - damaged: "Your saved instructions couldn't be read, so Qube set them aside and started fresh. The old file is kept next to the new one.";
        - partly damaged: "Some saved instructions couldn't be read. The rest are here, and a copy of the old file is kept.";
        - unreadable: "Qube can't read your saved instructions right now (the file may be locked). Changes can't be saved until it can.";
        - newer: "These instructions were saved by a newer version of Qube, so they can't be changed here.";
        - with unreadable and newer, the editor and the selector are read-only, because choosing a profile writes the file too (`set_active`).
      - **The tooltip**, as §5.11: what instructions do; they don't choose tools or searches (UD5); Qube's rules on sources still apply; the companion has its own notes (UV14).
    - **Touches:**
      - new `ui/views/settings/sections/ai_models_instructions.py` (`build_instructions_card(host, *, is_dark)`), called from `build_section` before the Chat style card (`ai_models.py:379`);
      - new `ui/views/settings/handlers/instructions.py` (`InstructionsHandlersMixin`), among `SettingsView`'s bases (`settings_view.py:273`), with its hide hook in `hideEvent` (`:513`);
      - `core/help_settings_controls.py:16` (the new section file);
      - no settings keys and no new Qt signals: the store is the only state.
    - **Leaves alone:** every prompt (U14's 118 cases); the store's code and its file format; the worker; the other cards; the reset (U4d).
    - **Depends on / unblocks:** Phases 1–3 / U4d, U4b, U4c.
    - **Assumptions to check first:** none (A15 is U4b's).
    - **Risks:**
      - *Losing text:* each save path above has a test. Settings builds its sections lazily (`tests/test_settings_lazy_sections.py`): the card is built with its section, and a section never built has nothing to save.
      - *The GUI thread:* a save writes the file and syncs it to disk, about 1 ms here. Slower disks or a virus scanner can take tens of milliseconds, once per pause.
      - *The worker* reads the store at the start of each turn, under the store's lock, which a save holds for that time. The turn's snapshot (U3a) means a change during a turn applies from the next one.
      - *The store is one object for the app:* tests use a store in a temporary folder and reset `core.user_instructions.store._store`, so no test sees another's file.
      - *Themes and accessibility:* U4c.
      - *Packaged builds:* no new package; PyInstaller finds the new modules through their imports.
    - **Tests:** new `tests/test_settings_instructions_card.py`, with the `_qube_app` fixture:
      - the selector lists "None" and the names; choosing activates and loads; "None" disables and keeps every profile;
      - the counter; typing past the cap; a paste over the cap; a stored text over the cap, shown and not saved until short enough;
      - saving after the pause, on focus-out and on hide; no save without a change; a failed save keeps the text and tries again;
      - each load problem's line, and the read-only cases.
      - Changed: `tests/test_help_settings_controls.py`, if it pins the list of files.
    - **Acceptance:** the tests pass; U14's 118 cases unchanged; the full suite at its baseline (22,989 by its count, 9,495 test cases, on `e862e1e`; *2026-12-20:* 23,201 and 9,502 with `main` at `b3140c5` merged in, §12.11); the manual check in a scratch `HOME` (§7.6): choose, edit, close Settings while typing and open it again, a file damaged by hand.
    - **Rollback:** revert the commit. The store's file isn't touched by a revert.
    - **Size:** M.
    - **As built (2026-12-20).** Code `2dd073c` on `feat/user-instructions-phase4`, with this document in the commit after it.
      - *The card:* `ui/views/settings/sections/ai_models_instructions.py` (`build_instructions_card`, and `InstructionsEditor`, the editor that holds the cap), between Generation and Chat style & Reasoning skills; `ui/views/settings/handlers/instructions.py` (`InstructionsHandlersMixin`), among `SettingsView`'s bases. `SettingsView.hideEvent` saves, and the theme refresh restyles the card's lines.
      - *The cap (UD68):* typed text, input-method text, pastes and drops go through one check: an edit may not make the text, as the store will save it, longer than 4,000 characters, unless it makes it shorter. A line break at the end isn't saved, so it isn't counted. The paste line names how many characters were pasted: UD68's words with an empty editor ("Only the first 4,000 characters were pasted"), the number pasted otherwise.
      - *Saving:* after a pause of 500 ms, on focus-out, when Settings hides, and when Qube quits (`aboutToQuit`: a quit from the tray sends no hide). No save when the saved text would be the same. Choosing another profile saves the shown text first; if that save fails, or the text is over the cap, the choice is refused, so nothing is lost.
      - *Departures from the brief, agreed as UD71:* the new section file joins `SECTION_SOURCE_FILES` in U4c, with the regeneration; the unreadable and newer lines have no Dismiss button; the wording that no UD fixed; Tab moves the focus out of the editor.
      - *Tests:* `tests/test_settings_instructions_card.py` (28, with a store in a temporary folder each): the selector, its order and "None"; choosing by row; switching saves first; a failed choice; the counter; typing, Enter and pasting at the cap, and the clipboard; a stored text over the cap, and an edit that shortens it; saving after the pause, on focus-out, on flush and on quit; no save without a change; a failed save and the retry; a failed save blocks switching; each load problem, and the read-only cases; the card's place on the page and the save on `hideEvent`, in the real `SettingsView`. Mutation check: 22 of 22 deliberate mistakes fail a test (`../qube-scratch/instructions/u4a/mutation.py`).
      - *Gates:* U14's 118 cases unchanged (0 new or changed). The full suite: 23,229 by the JUnit count (9,530 test cases; 28 more than §12.11's Phase 4 baseline), the same 4 known failures. The settings and user-instructions test files: 3,166 passed. Both help checks pass: the controls help doesn't change in U4a.
      - *Manual check (§7.6),* scripted offscreen in the real `MainWindow` with stand-in workers, made-up profiles and no model (`../qube-scratch/instructions/u4a/manual_check.py`): choose a profile, edit it, leave Settings within the pause and come back, "None", and a file damaged by hand, then a restart: 5 of 5. The card rendered in both default themes (`render_card.py`, the images beside it). The on-screen pass, by keyboard and in both themes, is U4c's.
      - *No changelog line:* the feature's line comes with U5, as its brief says.
- **U4d. Managing profiles** (S). New, split from U4a (kick-off item 5, UD70).
  - **Brief (2026-12-20)**
    - **Goal:** New, Rename, Duplicate and Delete, with a plain message when a name or the number of profiles isn't allowed.
    - **Change and why:** §5.11's buttons; UD64 and UD65.
      - **New** asks for a name (`PrestigeDialog` with `is_input=True`; "New profile", then "New profile 2" …), creates a blank profile (`create_profile`), makes it active and puts the cursor in the editor. It is disabled at 50 profiles, with the reason in its tooltip.
      - **Rename:** the same dialog, with the current name.
      - **Duplicate:** `duplicate_profile`, which names the copy; the copy becomes active.
      - **Delete:** a `PrestigeDialog` with `tone="danger"`: "Delete "<name>"? Its instructions can't be recovered." On confirming, `delete_profile`; the selector shows "None" if it was the active profile.
      - **Name errors** (`name_empty`, `name_too_long`, `name_taken`) open the dialog again with the reason, such as "A profile with this name already exists."
      - **The AI & Models reset** keeps profiles (UD65): its dialog for this page adds "Your custom instructions are kept."
    - **Touches:** U4a's two modules; `ui/views/settings/handlers/persistence.py:640` (the dialog's text for `ai.models`).
    - **Leaves alone:** the store's code; prompts; the reset's keys.
    - **Depends on / unblocks:** U4a / U4c (the tour shows the buttons).
    - **Assumptions:** none.
    - **Risks:** *the active profile deleted:* the next turn has none (the store clears the id), tested; *a dialog while a save waits:* the waiting save runs first.
    - **Tests:** in `tests/test_settings_instructions_card.py`: each action; each name error; the limit of 50; Delete cancelled and confirmed; the active profile deleted. In `tests/test_settings_section_reset.py`: the dialog's text, and a reset leaves the store as it was.
    - **Acceptance:** the tests pass; U14 unchanged; the full suite at its baseline; the manual check: create, rename, duplicate, delete and switch, "None" included.
    - **Rollback:** revert the commit.
    - **Size:** S.
    - **As built (2026-12-20).** Code `86ee47d` on `feat/user-instructions-phase4`, with this document in the commit after it.
      - *The buttons:* New, Rename, Duplicate and Delete, in a row under the selector (`build_instructions_card`); their handlers in `InstructionsHandlersMixin`. New offers the first free name ("New profile", then "New profile 2" …, compared as the store compares names), creates a blank profile, makes it active and puts the cursor in the editor. Rename changes only the names: the editor keeps its text, saved or not. Duplicate saves the shown text first, so the copy has it, and makes the copy active. Delete asks first (`tone="danger"`); the waiting save runs before the question, in case it is cancelled.
      - *Names:* a name the store refuses opens the dialog again, with the reason above the question and the name as typed. At 50 profiles, New and Duplicate are off, with the reason in their tooltips.
      - *As in U4a (UD71):* New and Duplicate wait while the shown text can't be saved, so nothing is lost. A change that can't be saved says so in the card's line.
      - *The reset (UD65):* `section_reset_message` (`ui/views/settings/handlers/persistence.py`) builds the reset dialog's text; for AI & Models it ends "Your custom instructions are kept." The reset's keys don't include the store, which a test confirms.
      - *Departures from the brief, agreed as UD72:* the wording no UD fixed.
      - *Tests:* in `tests/test_settings_instructions_card.py`, 15 new (43 in all): New, its free name, each name error, cancel, saving first, waiting over the cap; the limit of 50; Rename, and a taken name; Duplicate; Delete cancelled and confirmed, with the active profile deleted and the next turn without one; the buttons for "None" and when read-only; a change that can't be saved. In `tests/test_settings_section_reset.py`, 2 new: the dialog's text, and a reset leaves the store's file byte for byte. Mutation check: 19 of 19 deliberate mistakes fail a test (`../qube-scratch/instructions/u4d/mutation.py`).
      - *Gates:* U14's 118 cases unchanged. The full suite: 23,246 by the JUnit count (9,547 test cases), the same 4 known failures. Both help checks pass.
      - *Manual check (§7.6),* scripted offscreen in the real `MainWindow`, with the dialogs answered by a stand-in, made-up profiles and no model (`../qube-scratch/instructions/u4d/manual_check.py`): create, type, create another, rename while typing, duplicate, switch, delete the active profile, "None", and the AI & Models reset (its dialog, the store's file unchanged, the active profile kept; the scratch home's settings file put back after): 7 of 7. The card rendered in both themes (`render_card.py`).
- **U4b. Feedback** (S).
  - *Contents:* the chips from `governed_dimensions`, the lint notices, and the small-window note from `window_note` (§5.7).
  - *Tests:* the chips and notices update after typing pauses, and never block saving.
  - **Brief (2026-12-20)**
    - **Goal:** while typing, the user sees what their instructions control and what Qube won't do, without being stopped.
    - **Change and why:** §5.11's chips and notices; UD16, UD41, UD45, UD50 and UD66, UD67.
      - Under the editor, refreshed 500 ms after typing stops: the chips from `governed_dimensions(body)`; the lint's notices; the window note; the sources note. None of them blocks saving.
      - The window note reads `LLMWorker.active_context_window()`, and is refreshed after a model load, an engine switch and a change of the context setting (A15). It counts characters (UD67).
      - The wording is UD66's. The stronger note's text in `window_note.py` changes (UV104); the lint's notices stay as they are.
    - **Touches:** U4a's two modules; `core/user_instructions/window_note.py` (`sources_note`, the stronger note's text); `core/user_instructions/prompt.py` (`speaks_of_sources`); `workers/llm_worker.py:1153` (the public name).
    - **Leaves alone:** prompts (the word list is shared, and its use in the prompt is unchanged; U14); the detector and the lint's patterns (locked: UD41, U17b); the budget.
    - **Depends on / unblocks:** U4a / U5 (help explains each line).
    - **Assumptions to check first:** A15, before the code: read the engine's loaded window and the setting from the GUI thread during a turn on the stub bench.
    - **Risks:** *false notices:* the lint was measured for them (U17b: none false on the held-out texts for its five notices); *cost:* about 4 ms per pause for the lint and the detector together; *an unknown window* (no model loaded, or an external server without a setting): no note, as `window_note` already does.
    - **Tests:** the chips for each dimension and for none; each notice appears and clears; the window note at 2,048, 4,096 and 8,192 tokens, and again after a model load; the sources note on and off; nothing blocks saving; `tests/test_user_instructions_window_note.py` for the new text and `sources_note`; U14 unchanged.
    - **Acceptance:** the tests pass; U14 unchanged; the full suite at its baseline; the manual check: the chips and notices in both themes.
    - **Rollback:** revert the commit.
    - **Size:** S.
    - **As built (2026-12-20).** Code `0e7344c` on `feat/user-instructions-phase4`, with this document in the commit after it.
      - *A15, checked first (UV106, UD73):* during a turn on the stub bench, the GUI thread's reads matched the worker's own (522 reads with no model, 515 with a 2,048-token one; 0.3 µs each). A read while the engine unloads a model crashed the process: llama-cpp-python frees the context before the model, and the engine clears `_llama` only after both. So the engine records its loaded window on its own thread (`NativeLlamaEngine.loaded_window()`: set before `load_finished`, cleared first thing in an unload and on a failed load), and `LLMWorker.active_context_window()` reads it, else the setting. The budget's `_active_context_window()` is unchanged. It keeps its name, because six tests and the deep-research worker use it by name (`../qube-scratch/instructions/u4b/A15_PROPOSAL.md`, `a15_check.py`).
      - *Under the editor:* the chips ("Your instructions set:", then one accent chip for each dimension found, as in the Model Manager; the sentence is the row's accessible name, and UD66's tooltip ends with a full stop), then the lint's notices, the window note and the sources note, one line each in the hint style. They refresh 500 ms after typing stops, when a profile is shown, when Settings is shown, and after a model load, an engine switch or a new context setting (deferred, so the worker's own slots run first). An eject sends no signal: the note catches up at the next pause, or when Settings is shown. Saving never waits for them.
      - *The notes:* `window_note.py` has UD66's stronger text and `sources_note`; `prompt.py` has `speaks_of_sources`, the word list the prompt already used (U14 unchanged).
      - *Layout:* each line is a form row of its own, so a hidden one takes no room. The notices are `NoticeLabel`s, whose height follows their width: a wrapped label's size hint guesses a narrower width, and each notice had a spare line.
      - *Departures from the brief:* the public read is a new method beside the private one, and the engine records the window (UD73); the presentation above is UD74.
      - *Tests:* `tests/test_settings_instructions_card.py`, 31 new (74 in all): the chips for each dimension and for none; each notice appears and clears; the window note at 2,048, 4,096 and 8,192 tokens and an unknown window, and after a load, an engine switch and a new context setting; the pause; nothing blocks saving; "None"; switching profiles; the theme; a notice's height; Settings' own wiring. `tests/test_user_instructions_window_note.py`, 11 new: the new text, `sources_note`, and that the note and the prompt use the same words. `tests/test_user_instructions_context_window.py`, 16 new: the window recorded before `load_finished`, cleared by a failed load and before a model is freed, never read from llama.cpp; the worker's read and its fallbacks. Mutation check: 30 of 30 deliberate mistakes fail a test (`u4b/mutation.py`).
      - *Gates:* U14's 118 cases unchanged. The full suite: 23,304 by the JUnit count (9,605 test cases), the same 4 known failures. Both help checks pass.
      - *Manual check (§7.6),* scripted offscreen in the real `MainWindow`, with a real engine (not started), a stand-in model and made-up text (`u4b/manual_check.py`): typing and the pause, a refusal of sources, no window note on an 8,192-token setting, the stronger note at 2,048, a 4,096-token load over the setting, an unload, "None", and the light theme: 9 of 9. The card rendered in both themes (`render_card.py`).
- **U4c. Tour, controls help and accessibility** (S).
  - *Touches:* `ui/onboarding/tours/settings/ai_models.py`, `scripts/generate_help_reference.py`, labels and tab order.
  - *Tests:* the settings tours and the help generator tests.
  - **Brief (2026-12-20)**
    - **Goal:** the card is in the AI & Models tour and the controls help, and it works by keyboard and screen reader, in both themes.
    - **Change and why:** §5.11's "Also in U4".
      - A tour step, `custom_instructions`, after `generation`, pointing at the card.
      - Accessible names and descriptions on the selector, the editor, the counter, the buttons and the notices. Tab order: selector, editor, New, Rename, Duplicate, Delete.
      - The controls help regenerated: `generated/controls/ai-models.md` gains the card's labels.
    - **Touches:** `ui/onboarding/tours/settings/ai_models.py`; the card's modules; `assets/help/en/source/generated/controls/ai-models.md` (generated) and its composed page.
    - **Leaves alone:** prompts; the other tours; the other generated pages, which the help tooling's fix has brought up to date by then (UD69).
    - **Depends on / unblocks:** U4a, U4d, the help tooling's fix (UD69) / U5.
    - **Assumptions:** none.
    - **Risks:** *the tour:* the step's target exists only once the section is built, so the step opens the section first, as the others do.
    - **Tests:** `tests/test_settings_section_tours.py` (the step and its target); `tests/test_help_settings_controls.py` and `tests/test_help_reference_generator.py` (the labels); the tab order and the accessible names.
    - **Acceptance:** the tests pass; `generate_help_reference.py --check` passes, run in a worktree (*2026-12-20:* since S69 both help checks write nothing and run in the shared clone; `compose_help_corpus.py --check` applies too, since U4c recomposes its page); the manual check in the light and dark themes, by keyboard.
    - **Rollback:** revert the commit.
    - **Size:** S.
    - **As built (2026-12-20).** Code `88397bf` on `feat/user-instructions-phase4`, with this document in the commit after it.
      - *The tour:* the AI & Models tour has a step, `custom_instructions`, after `generation` (15 steps). It opens the card's anchor, then points at the whole card (`instructions_card`), as other tours point at cards.
      - *By keyboard:* Tab goes from the selector to the editor, then New, Rename, Duplicate and Delete (`QWidget.setTabOrder`, set as the card is built; it holds once the card is on the page). Tab in the editor moves on; Shift+Tab goes back the same way.
      - *For screen readers:* names and descriptions on the selector ("Custom instructions profile"), the editor ("Custom instructions"), the four buttons ("New profile" … "Delete profile", described by their tooltips, the limit's reason included) and the notices. The counter's name says its value ("74 of 4,000 characters"). "Profile" is now a label of its own, with the selector as its buddy.
      - *The controls help:* the card's module joins `SECTION_SOURCE_FILES` for AI & Models (UD71), and the reader puts it where `ai_models.py` builds the card (`_CARD_BUILT_AT`), so the page lists "Custom instructions" between Generation and Chat style, as the page shows it, and not after Auxiliary cognition. It lists Dismiss (the load problem's button), Profile, New, Rename, Duplicate and Delete. Only `generated/controls/ai-models.md` and its composed page change. The manifest validates (75 documents); the help evals are unchanged (golden 93/93 top-1, 27/27 canonical, settings paths 10/10, negatives 5/5; production rag-pool 91/93).
      - *Departures from the brief, agreed as UD75:* the wording above and the tour's text; the help page's order; "Profile" as a label of its own.
      - *Tests:* `tests/test_settings_instructions_card.py`, 5 new (79 in all), and one longer: Tab and Shift+Tab, the names and descriptions, the counter's name, the order in the real Settings page, the limit's reason for screen readers. `tests/test_settings_section_tours.py`: the step, its place and its target. `tests/test_help_settings_controls.py`, 3 new: the card's place on the page, where its module is read, and the fallback. Mutation check: 17 of 17 deliberate mistakes fail a test or the help check (`u4c/mutation.py`).
      - *Gates:* U14's 118 cases unchanged. The full suite: 23,319 by the JUnit count (9,614 test cases), the same 4 known failures. Both help checks pass.
      - *Manual check (§7.6),* scripted offscreen in the real `MainWindow` (`u4c/manual_check.py`): Tab and Shift+Tab in the dark and the light theme, Tab in the editor, Space on New (the dialog, then the cursor in the editor), the names a screen reader hears, and the tour's step reached with Next from Generation: 9 of 9. The card and the tour step rendered in both themes at 1,400 × 1,000 (`render_card.py`).
- **U4f. The worker's reads of the loaded model during an unload (UV106, UV108)** (S). New, on the owner's decision of 2026-12-20: after U5, before Phase 4's PR, with U4e after it. UV106's other half. The reads predate this plan (#73, #76), so the crash is on `main` today.
  - **Brief (2026-12-20).** Reproduced before any code (`../qube-scratch/instructions/u4f/`: `BRIEF.md`; `repro.py`, the engine's real unload with llama-cpp-python's order of frees and no model; `prototype.diff`). Approved by the owner the same day, with option A (UD77), UV108 and the real-model check.
    - **Goal:** switching models, or the context size, right after sending can't crash Qube.
    - **Change and why:** the engine guards its model for readers on other threads (UD77):
      - a lock that another thread holds while it asks the model (`loaded_n_ctx`, `count_tokens`), and that the engine's thread holds while it takes the model out of `_llama` to free it;
      - an unload, and a load that fails after the model was set, take the model out first, then free it on the engine's thread;
      - while a model is being freed, the turn's budget uses the setting and the estimate, as with no model loaded;
      - not the likely fix §12.13 named (the worker reads `loaded_window()`): the turn's token counts have the same exposure (UV108), and it would leave them open.
    - **Touches:** `workers/native_llama_engine.py` (`__init__`, `loaded_n_ctx`, `count_tokens`, `_do_load`'s failure path, `_do_unload`; a helper that frees a model); the tests; `CHANGELOG.md`. No interface, settings key or Qt signal.
    - **Leaves alone:**
      - prompts (U14's 118 cases); the budget's rule and numbers; `_active_context_window` and `active_context_window` (UD73); routing and retrieval (UD5);
      - when a turn checks for a cancel, and the GUI thread's waits on a model switch (1 s) and an eject (2 s), which predate this plan;
      - counting from the worker's thread while the engine generates (S17's premise: tokenizing only reads the vocabulary).
    - **Depends on / unblocks:** U4b (UD73) / Phase 4's PR.
    - **Assumptions to check first:** done in the brief: the crash reproduced, the token counts found (UV108), a prototype held (U14 unchanged; the engine's and the budget's test files pass once three helpers set the lock).
    - **Risks:**
      - *a deadlock:* inside the lock only `n_ctx()` or `tokenize()`, with no Qt call and no other lock;
      - *an unload waits* for one read in flight;
      - *the engine's own reads* take the lock too, uncontended;
      - *a turn whose budget runs during a switch* sizes for the setting, as U4b's page does; the engine clamps the reply to the window it loaded.
    - **Tests:** reads during an unload never reach the model; an unload waits for a read in flight; the worker's fallbacks; a failed load frees its model once; a free that fails; the three test helpers that skip the engine's constructor set the lock.
    - **Acceptance:** `repro.py` on the built code finishes both arms; the tests pass; the mutation check catches every mistake; U14 unchanged; the full suite at its baseline; the real-model check on Qwen3.5-9B, with today's code and the built code.
    - **Rollback:** revert the commit; nothing saved changes shape.
    - **Size:** S.
  - **As built (2026-12-20).** Code `c0a2d82` on `feat/user-instructions-phase4`, with this document in the commit after it.
    - *The engine:* `_llama_lock`. `loaded_n_ctx()` and `count_tokens()` ask the model only while holding it. `_take_llama()` takes the model out of `_llama` under the lock, and `_close_llama()` frees it on the engine's thread, in `_do_unload` and in `_do_load`'s failure path; that path used to drop the model without freeing it, so whichever thread let go of it last freed it. `loaded_window()` (UD73) is unchanged and never waits for the lock. The worker doesn't change.
    - *Reproduced, no model* (`repro.py`; the model's free stands as 200 ms): with today's code the window read is killed by SIGSEGV, and 75,448 of 78,709 counts land while the model is being freed. With the built code both arms finish: during the unload 62,284 window reads give the setting and 12,150 counts give the estimate; none reaches the model.
    - *The real-model check* (`real_check.py`: Qwen3.5-9B, Vulkan, every layer on the GPU, 8,192 tokens, loaded by the app's own load path on the engine's own thread; `unload_model()`, as a model switch sends it, while a reader thread asks as fast as it can):
      - today's code is killed by SIGSEGV with window reads only, and again with counts only: UV108 holds on a real model;
      - the built code finishes in 3 of 3 runs. The unload takes 0.32 to 0.42 s. While the engine still holds the model, reads use it (10 to 105 of each); then 2,907 to 3,221 of each give the setting and the estimate;
      - a count of 4,000 characters takes 0.92 ms (median of 20): the longest an unload waits for a read in flight.
    - *Departures from the brief:* a second small helper, `_take_llama`. The mutation check found three gaps in the first tests (a window read in flight, a failed load that frees the model before taking it out, a free that fails in a failed load); each has a test now.
    - *Tests:* `tests/test_user_instructions_context_window.py`, 8 new (24 in all): reads from another thread during an unload return None and never reach the model; the worker's window read gives the setting, and its counter the estimate; an unload waits for a count, or a window read, in flight, then frees the model once; a count that fails leaves the model free to unload; a failed load frees its model once, after taking it out; a failed load whose free fails still reports the failure; an unload whose free fails still clears the engine. Six of the eight fail on today's code (`u4f/2026-12-20_new_tests_on_today.txt`); the other two guard the change. Changed: `tests/test_output_token_budget.py`, `tests/test_s10_evidence_pack.py` and `tests/test_s17_history_window.py` set the lock in helpers that build the engine with `__new__`, which skips its constructor; no assertion changed. Mutation check: 12 of 12 deliberate mistakes fail a test (`u4f/mutation.py`).
    - *Gates:* U14's 118 cases unchanged (0 new or changed). The full suite: 23,327 by the JUnit count (9,622 test cases; U5's run and the 8 new), the same 4 known failures, and no other test changed (`compare_suites.py`). The engine, budget and counter test files: 442 passed.
    - *No on-screen check:* the race needs a switch within the fraction of a second a turn spends on its budget; the real-model check runs it directly.
    - *The changelog:* a line under Fixed.
- **U4e. The web and files notes say a way that works (UV107, UV109)** (S). New, on the owner's decision of 2026-12-20: after U4f, before Phase 4's PR.
  - **Brief (2026-12-20).** Measured before any code (`../qube-scratch/instructions/u4e/`: `BRIEF.md`; `at_list_check.py`, the real composer offscreen with stand-in workers, no model and nothing sent). Approved by the owner the same day, with wording C (UD78), the help article and UV109.
    - **Goal:** the web and files notes tell users a way to search the web or their library that works with Qube's default settings, by mouse and by keyboard.
    - **Change and why:**
      - the two notes in `_MESSAGES` name the @ list's path, Tools then the tool (UD78), since a typed `@internet` or `@library` routes only when picked from the list (UV107), and Enter after `@library` opens Files (UV109);
      - the help article says the same path, in its table of notes and in "What custom instructions can't do";
      - the lint test that required `@internet` and `@library` in the notes now requires that no note asks for a typed shorthand, and that each name the notes use is the @ list's own;
      - UV109 is recorded; the @ list itself isn't changed.
    - **Touches:** `core/user_instructions/lint.py` (`_MESSAGES`); `tests/test_user_instructions_lint.py`; `features/custom-instructions.md`, its source and its composed page. No settings key, Qt signal or interface.
    - **Leaves alone:** the lint's patterns and its other notices (U17b, UD66); prompts (U14); the @ list (UV109); the typed shorthands setting and its default; the FAQ; `corpus_version`.
    - **Depends on / unblocks:** U4b, U5 / Phase 4's PR.
    - **Assumptions to check first:** done in the brief: each way into the @ list measured.
    - **Risks:** *help retrieval:* the article's chunk changes by a few words, so both help evals are rerun; *the card:* a longer notice wraps to one more line, and its height follows its width (U4b); *names drifting:* the test ties the notes to the @ list's names.
    - **Tests:** the rewritten lint test; the card's tests read `_MESSAGES`; a mutation check.
    - **Acceptance:** the tests pass; U14 unchanged; both help checks and the manifest's validation pass; both help evals keep every question; `at_list_check.py` rerun: each note's path inserts the right chip by mouse and by keyboard; the full suite at its baseline; the owner's on-screen pass.
    - **Rollback:** revert the commit.
    - **Size:** S.
  - **As built (2026-12-20).** Code `9ee1850` on `feat/user-instructions-phase4`, with this document in the commit after it.
    - *The notes (UD78):* "Instructions can't start a web search. In your message, type @ and choose Tools, then Internet, or turn on the Web button." and "Instructions can't open files. Add documents to your library, then in your message type @ and choose Tools, then Library." (122 and 121 characters; 97 and 97 before). The comment that called them drafts now names UD66, U4e, UV107 and UV109.
    - *Measured before* (`at_list_check.py`, `2026-12-20_at_list_check.json`): `@internet …` and `@library …` sent as typed route nothing with the typed shorthands setting off (the default), and route with it on. In the @ list, Enter after `@`, `@library` or `@lib` opens Files, and a second Enter the file picker; Enter twice after `@int` inserts Scientific literature; after `@internet`, Enter twice inserts Internet, and after `@web` once. Tools, then the tool, inserts the right chip by mouse and by keyboard (UV109).
    - *After:* the rerun on the built code (`2026-12-20_at_list_check_built.json`): the notes' path, by mouse and by keyboard, inserts Internet and Library.
    - *The help:* `features/custom-instructions.md`, its source and its composed page: the table of notes and the "can't do" line say "type **@** in your message and choose **Tools**, then **Internet**" (or **Library**). Only this page changes; both help checks pass; the manifest validates (77 documents); `corpus_version` stays, since a changed page is re-indexed by its file. The help evals, as after U5: `eval_help_golden.py` top-1 102 of 102, top-3 102 of 102, canonical 30 of 30, settings paths 11 of 11, negatives 5 of 5; `eval_help_production.py` top-1 102 of 102, rag pool 100 of 102. Question by question (U5's `measure.py` and `compare.py`, before on `1a8fe16` and after): 0 of 107 changed.
    - *Departures from the brief:* a test also ties the help article to the notes (the table's row for each note, and the "can't do" line), so a help page left on the old path fails a test, not only the help check.
    - *Tests:* `tests/test_user_instructions_lint.py`: `test_the_commands_in_the_messages_exist` is replaced by `test_no_notice_tells_users_to_type_a_tool_shorthand` and `test_the_web_and_files_notes_name_a_path_the_at_list_has` (2 cases: the category from `_MENTION_ROOT_CATEGORIES`, the tool's label from `COMPOSER_TOOLS`); new, `test_the_help_article_gives_the_same_path` (2 cases). The card's tests read `_MESSAGES`, so they follow the new text. Mutation check: 9 of 9 deliberate mistakes fail a test, the help check or both (`u4e/mutation.py`).
    - *Gates:* U14's 118 cases unchanged (0 new or changed). The full suite: 23,331 by the JUnit count (9,626 test cases: 5 new and 1 removed since U4f's run, which nothing else changed), the same 4 known failures.
    - *No changelog line:* custom instructions are unreleased; the feature's line under Added covers them.
    - *On screen:* the owner's pass sees the notes in both themes.
- **U4g. Enter in a name dialog confirms it (UV110)** (S). New, on the owner's decision of 2026-12-20, after Phase 4's merge (#131): found in the owner's on-screen pass.
  - **Brief (2026-12-20).** Measured before any code (`../qube-scratch/instructions/new-profile-bug/`: `repro.py`, the real MainWindow offscreen with the real dialog; `enter_check.py`, the dialog alone; `render_check.py`; and `u4g/BRIEF.md`), in both the test environment and the owner's (Python 3.12.3, PyQt 6.11.0). Approved by the owner the same day, with option A (UD79).
    - **Goal:** pressing Enter in a dialog that asks for a name or text confirms it, as clicking the confirm button does; Enter in a dialog without a text field still cancels.
    - **Change and why:** in `PrestigeDialog.__init__`, a dialog with a text field makes its confirm button the default (UD79). One change fixes the 8 dialogs that ask for a name or text (UV110).
    - **Touches:** `ui/components/prestige_dialog.py`; a new `tests/test_prestige_dialog.py`; `tests/test_settings_instructions_card.py`; `CHANGELOG.md`.
    - **Leaves alone:** the 8 call sites; dialogs without a text field; the other dialogs that set their own default; the dialog's look; prompts (U14).
    - **Depends on / unblocks:** U4d (#131) / the rest of the owner's on-screen pass.
    - **Assumptions to check first:** done in the brief: the cause, the reach and the look.
    - **Risks:** *a dialog where Enter shouldn't confirm:* each of the 8 asks for a name or a short text; *an empty field:* Enter sends it, as a click does, and each dialog handles it as before; *input methods:* their Enter commits text through an input-method event, not a key press.
    - **Tests:** the dialog's own tests; New and Rename by Enter through the real dialog; a mutation check.
    - **Acceptance:** the tests pass, and those for the fix fail on the old dialog; U14 unchanged; the full suite at its baseline plus the new cases; the scratch checks rerun; the owner's check on screen.
    - **Rollback:** revert the commit.
    - **Size:** S.
  - **As built (2026-12-20).** Code `f64d6e0` on `fix/name-dialog-enter`, from `main` at `59cc693`, with this document in the commit after it.
    - *The dialog:* at the end of `PrestigeDialog.__init__`, a dialog with a text field calls `setDefault(True)` on its confirm button, with a comment naming UV110 and UD79. It is set once the button is in the dialog: set earlier, the dialog doesn't take it, and Cancel stays the default (measured, and a mutant below).
    - *Measured after:* `repro.py` on the built code: New, "Work", Enter: the profile is made and shown, as with a click on CREATE. `enter_check.py`: Return and the keypad's Enter confirm a dialog with a field and give its text; in a dialog without one, they cancel. Renders of both kinds, in both themes: 0 pixels differ from the old dialog's.
    - *Tests:* `tests/test_prestige_dialog.py` (new, 8 cases): Return and Enter in the field confirm and give the text; without a field they cancel; only a dialog with a field makes its confirm button the default; a click on Cancel, or on the confirm button, works as before. `tests/test_settings_instructions_card.py`, 2 new: New and Rename by Enter through the real dialog. On the old dialog, the 5 cases for the fix fail and the 5 guards pass. Mutation check: 5 of 5 deliberate mistakes fail a test (no default; the default in every dialog; only in dialogs without a field; Cancel as the default; the default set before the button is in the dialog) (`u4g/mutation.py`).
    - *Gates:* U14's 118 cases unchanged (0 new or changed). The full suite: 23,341 by the JUnit count (9,636 test cases: the 10 new ones, and nothing else changed since U4e's run), the same 4 known failures.
    - *The changelog:* a line under Fixed, since 7 of the 8 dialogs are in released versions.
    - *On screen:* the owner, after restarting Qube: New, a name, Enter; New Folder by Enter; Delete profile, then Enter (cancelled). *2026-12-20:* the owner, after a restart: Enter in the name dialog works.
    - *The PR:* #132 (2026-12-20), `fix/name-dialog-enter` into `main`, opened at `6ef6822` on the owner's ask, in the repo's PR template. §12.2's scan was clean on its body. Merged by the owner on 2026-12-20 as `5f0fabe`.
- **U4h. Enter in the @ list picks what was typed (UV109, UV111)** (S). Follow-up F1 after Phase 4 (§6, "After Phase 4"), on `fix/at-list-enter` from `main` at `22e7220`.
  - **Brief (2026-12-21).** Measured before any code (`../qube-scratch/instructions/u4h/`: `at_list_check.py`, the real MainWindow offscreen with stand-in workers and no model; `compare.py`; `BRIEF.md`). 73 queries typed after `@`: every tool id, the advanced ids, the id and search aliases, prefixes, the category words, five skills, the command, and made-up files and chats, two named like tools; 69 with a clear target (63 with an empty library). Each candidate rule was patched in memory, with an empty library and a made-up one. Approved by the owner the same day, with FEU and R1 (UD80).
    - *Today:* 60 of 69 targets reached, 54 with one Enter. Missed: `@library`, `@lib`, `@libr` (Files, then the file picker); `@int` (Tools, then Scientific literature); `@he` (Conversations, then a chat); `@fe` (Conversations, then nothing); `@wiki` (Trusted); `@underhood`, `@underthehood` (nothing; UV111). Six more took two Enters, through Tools.
    - *Options (made-up library / empty; none of them lost a target but B):* A, an exact id or label selects the tool: 61, 55. B, Tools before Categories: 65, 59, and `@chat` picks Under the hood. D, sections by best match: 65, 59. E, Tools opened with text lists by match: 61, 55. F, D with names above descriptions: 67, 61. FEU, F with E and the palette finding the old names: 69, 63, all with one Enter. S and SEU, the old order with F's best match highlighted: the same Enter results as F and FEU on every query. Files stays reachable from `@lib` (the matching document 1 Down, the Files category 2). `@` alone, and Tools then the tool, are unchanged under every option.
    - **Goal:** Enter after `@` and some text picks the best match for what was typed.
    - **Change and why:** names before descriptions and sections by best match (F), the Tools list by match (E), integrations ranked by their match without the recent-use boost; and, on the owner's question, Under the hood offered as `@diagnostics` only, with typed tokens still reading the old names (R1), in place of making the palette find them (U). UV109 and UV111; UD80.
    - **Touches** (at `22e7220`): `core/composer_mention_search.py` (`_score_tool` `:140`, `_score_command` `:158`, `_score_skill` `:166`, the category score `:207`, `group_search_hits` `:359`, `_TOOL_ALIASES` `:47`); `core/integrations/search/capability_search.py` (`CapabilityPaletteEntry` `:112`, `search_integrations_capabilities` `:245`); `core/composer_attachments.py` (the diagnostics hint `:208`); `ui/components/composer_mention_popup.py` (`_populate_tools` `:1076`); the FAQ's source, the generated tools reference, the manifest and the golden questions; `CHANGELOG.md`. No settings key, signal or interface of §12.3's map.
    - **Leaves alone:** prompts (U14); routing and retrieval (UD5); typed shorthands, off by default; the browse view after `@` alone and its 1–5 keys; the Files, Conversations, Skills and Commands lists; U4e's notes and help (UD78); `resolve_auto_drill_kind` (`core/composer_mention_trigger.py:40`), which only tests call.
    - **Depends on / unblocks:** none / F2–F4.
    - **Risks:** typing after `@` reorders the list when something matches by name better than a category by subtitle; `@lib`, Enter, Enter no longer opens the uploader (`@file` does); a recently used integration no longer lifts its section; old `@[tool:underhood]` text must keep working.
    - **Tests, acceptance, rollback, size:** as built below; revert the commit, nothing is stored; S.
  - **As built (2026-12-21).** Code `2a4aaec` on `fix/at-list-enter`, with this document in the commit after it.
    - *The search:* `_names_first(name, description)` gives a name's score, else half the description's; `_score_tool`, `_score_skill`, `_score_command` and the category score use it. `MentionSearchHit` gains `rank` (None: the score) and `match_rank`; `group_search_hits` sorts the sections by their best `match_rank`, stably, so ties keep `_SECTION_ORDER`; rows within a section by score, as before. Integration hits carry the entry's new `match_score`, its match without the boost.
    - *The Tools list:* `rank_tools_for_query(query, tools)` orders by `_score_tool` when text is typed, stably; `_populate_tools` uses it.
    - *The old names:* `underhood` and `underthehood` leave `_TOOL_ALIASES`, which never surfaced them; `COMPOSER_TOOL_ID_ALIASES` keeps both, with a comment, so typed tokens and the typed-shorthand setting still read them. The tooltip's hint ends "Shorthand: @diagnostics."; the FAQ's question, its first step and "Also called" name `@diagnostics` (and `@under`); "underhood" stays in its search terms and in the manifest's patterns and synonyms; the canonical answer names `@diagnostics`; corpus 1.0.38. The golden question "What is @underhood in the composer" becomes "What is @diagnostics in the composer" (must mention "@diagnostics" and "Under the hood"), and a new one keeps the old name, expecting the FAQ.
    - *Measured after:* `at_list_check.py` on the built code: the same list and the same Enter result as FE on all 73 queries, in both library states; 67 of 69 targets with one Enter (61 of 63 empty); the 2 left are the retired names. U4e's check: Tools, then Internet or Library, by keyboard and by mouse, unchanged; `@library`, `@lib`, `@int`, `@internet` and `@web` attach their tool with one Enter.
    - *Tests:* `tests/test_composer_mention_enter.py` (new, 9 cases), the real composer through the session's MainWindow, typing and pressing Enter, waiting on the list's search timer: `@library`, `@lib`, `@int`, `@internet`, `@he` attach their tool with no file picker; `@file` opens Files; `@` alone still browses; @, Tools, Internet by keyboard; Tools opened with `int` selects Internet. On the old code the 6 cases for the fix fail and the 3 guards pass. `tests/test_composer_mention_search.py`: `test_section_order`, which pinned Categories first whatever the score, is replaced by four `TestGroupSearchHits` cases (best match first, ties in the old order, rows by score, a boost orders rows not the section); `TestNamesBeforeDescriptions` (6) and `TestRankToolsForQuery` (2). `tests/test_integrations_capability_search.py`: `TestIntegrationsRankByMatch` (2). `tests/test_composer_attachments.py`: `TestDiagnosticsOldNames` (4). Mutation check (`mutation.py`): 13 of 13 deliberate mistakes fail a test or the help check. It counts from pytest's summary line, since the main window's teardown can crash Python after it (exit -11); a first run with a resolved interpreter path ran no tests and was discarded.
    - *Gates:* U14's 118 cases unchanged (0 new or changed). The help checks pass (generated and composed pages fresh; the manifest's 77 documents); golden top-1 103/103, production rag-pool 101/103; with U5's `measure.py`, 0 of the 107 earlier questions changed, and both `@diagnostics` and `@underhood` reach the FAQ first. The full suite: 23,399 by the JUnit count (9,662 test cases), the same 4 known failures (`u4h/2026-12-21_u4h_suite_final.xml`).
    - *The changelog:* two lines under Fixed: the @ list, and Under the hood found by `@diagnostics`.
    - *Noticed, left alone:* a recently used integration appears in the search whatever is typed, since its boost is added to a zero match (`_score_capability`); with U4h its section ranks by its match, so it sinks to the bottom.
- *Acceptance for U4:* the end-to-end manual check in a scratch `HOME` (§7.6); the controls help is regenerated.
  - *2026-12-21:* the owner's on-screen pass is done: it found UV110, fixed in U4g, and the rest looked good.
  - *2026-12-20:* met, offscreen. §7.6's Phase 4 checks ran scripted in the real window: profiles and "None" (U4d), the counter, the cap, closing Settings while typing and the damaged file (U4a), the chips and notices (U4b), themes, keyboard and screen-reader names (U4c). The help article is U5's. An on-screen pass by the owner is still worth doing before the phase's PR.

**U5. Help** (M).
- *Changes:* §5.12.
- *Tests:* manifest validation, the help generator tests, and the help golden eval with the new queries.
- *Acceptance:* the new queries retrieve the new article.
- **Brief (2026-12-20)**
  - **Goal:** `@help` answers what custom instructions are, how to use them and what to expect, from what was measured.
  - **Change and why:** §5.12 and §9; UD55 and UD63.
    - **A reference article,** `features/custom-instructions.md` (its source and its composed page), on the template of `docs/in_app_help_knowledge_base.md` §6. It covers §5.12's list and, from the measurements:
      - models differ in how well they follow instructions (U7c, U8a), without naming models;
      - after a long conversation, a request in the current message can lose to the profile (UV91, UD63): say it in the message, switch to "None", or start a new chat;
      - long instructions make every reply start later (UD55); with Think on, word limits make replies slower (UV81); very long answers can still be cut short in long threads (UV57);
      - the chips find English only (UD41), and what each notice means;
      - small windows: the note, and that Qube leaves the instructions out of a reply that can't hold them (UD57, UD59);
      - privacy (§5.10), and that the companion's notes are separate (UV14).
    - **An FAQ,** `faq/instructions-skills-memory-preferences.md`: which to use when.
    - `features/settings/ai-models.md` gains a paragraph and a link.
    - The manifest's entries and canonical answers; about 8 golden questions for the help eval.
    - `docs/cognitive_router.md`: one paragraph, saying that instructions are prompt-only and come after routing (§9).
    - `CHANGELOG.md`: one line under `### Added`. "What's new" belongs to the release, the owner's step.
  - **Touches:** `assets/help/en/source/…` and the composed pages, `assets/help/en/manifest.json`, `tests/fixtures/help_golden_questions.json`, `docs/cognitive_router.md`, `CHANGELOG.md`.
  - **Leaves alone:** code; prompts; other help pages, beyond the link.
  - **Depends on / unblocks:** U4a–U4d / the release.
  - **Assumptions:** none.
  - **Risks:** *help that promises more than was measured:* each claim cites its UV or UD row in the draft the owner sees before the commit; *retrieval:* the golden eval must still pass its earlier questions.
  - **Tests:** `validate_help_manifest.py`; the help generator and corpus tests; `eval_help_golden.py` with the new questions; the 13 help test files.
  - **Acceptance:** each new question has the new article or the FAQ in its top 3 (`eval_help_golden.py`); the eval still meets its own targets (`assert_v1_targets`: top-1, top-3, canonical answers, settings paths); no earlier question loses its hit; the manual check: `@help` with three of the new questions.
  - **Rollback:** revert the commit.
  - **Size:** M.
  - **As built (2026-12-20).** `4559a3c` on `feat/user-instructions-phase4`, with this document in the commit after it. No code.
    - *The article,* `features/custom-instructions.md`: what instructions are, profiles, what they apply to and can't do, what comes first, the chips and each note, small windows, the delay before each reply, how well models follow them and what to do when the current message loses (UV91, UD63), preferences and memory, privacy, and the damaged-file messages. Each claim's source is listed in `u5/CLAIMS.md` (43 claims).
    - *The FAQ,* `faq/instructions-skills-memory-preferences.md`: a table of custom instructions, skills (picked with @ or by Qube), memory, Default units, the companion's notes, and @ tools; what goes where.
    - *Elsewhere:* AI & Models' help gains a paragraph and a link; the help index lists both pages (a departure, agreed as UD76); `docs/cognitive_router.md` gains the paragraph of §9; `CHANGELOG.md` the feature's line under Added; the manifest both pages, two canonical answers and corpus 1.0.37.
    - *Canonical answers, two and not four* (UD76): "where to set them" (with the AI & Models action) and "instructions or memory". The matcher takes a pattern contained in the question, a question contained in a pattern (the longest wins), or two thirds of a pattern's words; four answers about one feature fought over "my custom instructions", so a privacy question got "when Qube doesn't follow your instructions", and each fix took a short query such as "open files" from an older answer. With two: 23 of 23 realistic questions get the intended answer or the "where" fallback (`u5/probe_intent.py`), and of 107 short queries 10 change, each from no answer to "where" (`u5/probe_canonical.py`).
    - *The web and files notes* (UV107): the help says "pick **Internet** from the **@** list", since a typed `@internet` sent as text doesn't route by default. The notes keep their text.
    - *The debug log:* the help says whole prompts reach the LLM debug log only when Qube is started with `QUBE_LLM_DEBUG=1`. §5.9's "when it is on" read as the Settings switch, which is on by default and records events without prompt text (`core/native_llm_debug.py`).
    - *Retrieval:* the golden eval, top-1 102 of 102 (93 of 93 before), top-3 102 of 102, canonical 30 of 30 (27 before), settings paths 11 of 11, negatives 5 of 5; the production eval's rag pool 100 of 102 (91 of 93 before; the same two misses). Each of the 9 new questions ranks the article or the FAQ first; none of the 98 earlier questions changes (`u5/before.json`, `after.json`, `compare.py`). `validate_help_manifest.py`: 77 documents; both help checks pass.
    - *Tests:* the 14 help test files pass. The full suite: 23,319 by the JUnit count (9,614 test cases), the same 4 known failures.
    - *Gates:* U14's 118 cases unchanged (0 new or changed), run on `4df6ea8`. Both help checks pass.
    - *Manual check (§7.6):* `u5/manual_check.py`: three `@help` questions on Qwen3.5-9B (Vulkan, every layer on the GPU, a window of 8,192 tokens), with no profile, and the help indexed as the app does at start with its own embedder (the "balanced" preset; 77 pages, 819 chunks). Each turn ran `@help` with the "where" canonical answer and cited help passages, and each reply was right: "Where do I set custom instructions?" gave the Settings path, New, saving as you type and None; "Can custom instructions make Qube search the web?" said no, and to type @ and pick Internet, or turn on the Web button; "Why doesn't Qube follow my custom instructions?" gave how models differ (about 3 replies in 5), Qube's own rules, and saying plainly that this time is different. Each quotes wording found only in the new article. A first run with the production eval's word-frequency vectors found no passages: their scores fail the app's floors, which neither help eval applies.

### After Phase 4 — follow-ups (UV109, UV100, UV76; UV91 and the ship bar)

Recorded on 2026-12-21, at the owner's ask, for a new session: what is known about each item left after Phase 4 and U4g, where it belongs, and its first step. None is started. The order recommended to the owner is F1, F2, F3; F4 needs no code. Each runs as a stage: a brief measured first (§12.5), the owner's approval, its own branch from `main`, the code commit and then the plan commit, and a PR on the owner's ask. One at a time. The F labels are local to this section; a stage id is given with each brief (§12.3).

- **F1. UV109: where Enter goes in the @ list** (proposed as U4h, S). *Why first:* U4e's notes and the help send users to the @ list, and keyboard users land in the wrong place.
  - *Known* (2026-12-20, `../qube-scratch/instructions/u4e/at_list_check.py`, the real composer offscreen with stand-in workers; `2026-12-20_at_list_check.json`): the list selects its first row first.
    - After `@`, `@library` or `@lib`, that is the Files category: Enter opens Files, and a second Enter opens the file picker (`request_library_upload`).
    - After `@int`, Enter opens Tools, and a second Enter inserts Scientific literature, not Internet.
    - After `@internet`, Enter twice inserts Internet; after `@web`, Enter once.
    - Tools, then the tool, works by mouse and by keyboard (the path U4e's notes name).
  - *Code:* `core/composer_mention_search.py` (`search_composer_mentions`, `:188`; its own `_MENTION_ROOT_CATEGORIES`, `:18`); `core/composer_mention_trigger.py` (`resolve_auto_drill_kind`, `:40`; `_MENTION_ROOT_CATEGORIES`, `:5`); `ui/components/composer_mention_popup.py` (`_select_first_actionable_row`, `:1165`). Tests: `tests/test_composer_mention_search.py`, `test_composer_mention_popup.py`, `test_composer_mention_trigger.py` and `test_composer_mention_guide.py`.
  - *First step:* extend `at_list_check.py` to each way in, and record what `search_composer_mentions` ranks first for each query.
  - *Options to measure:* an exact name or id (`@library`, `@internet`) selects that tool first; with text typed, a tool is selected before a category; the list as it is.
  - *The owner decides* what Enter picks: a behaviour default (§12.9). `@lib` must still reach Files' documents. Typed shorthands stay off by default, and no routing changes.
  - *2026-12-21:* done as U4h (§6, U4h), code `2a4aaec` on `fix/at-list-enter`; the owner chose FEU, and asked to offer Under the hood as `@diagnostics` only (R1; UD80, UV111).
- **F2. UV100: deep research on small context windows** = S68 of `docs/knowledge_retrieval_followups.md`. It is recorded there, and that plan's working guide (its §7) applies, with its V and D ids.
  - *Known* (UV100): the synthesis sends 12,000 characters of sources (20,000 for thorough research), whatever the window; llama-cpp refuses a prompt at or over the window, and the report ends "No findings: the model call failed". This is from the code and U6's room table (`../qube-scratch/instructions/u6/room_table.txt`); it has never been run on such a window.
  - *Code:* `core/knowledge/deep_research_synthesis.py` (`build_numbered_retrieval_context`); `core/knowledge/deep_research_profiles.py`; the profile's fit, `instructions_fit_synthesis` (U6, U3e).
  - *First step:* a run on Qwen3.5-9B (the owner's go; free memory first) at 2,048, 4,096 and 8,192 tokens, with frozen, made-up sources: where standard and thorough research fail today.
  - *Likely fix, to measure:* fit the sources to the room left after the prompt and the answer's budget, as chat's budget does, counted by the model's tokenizer (UD61), with the profile's block counted (U6).
  - *2026-12-21:* done as S68 there (its §6 S68, As built; V277–V279, D159), code `0d31ea3` on `fix/deep-research-window-fit`. Measured first with no model: at 2,048 tokens, 14 of 31 standard reports and 24 thorough ones failed, and Qube's own cap gives 16 GB machines that window. The lowest-ranked sources are left out to fit, the report says how many, and no call is made when none fits; the sources come before the user's instructions. This plan's resume point and progress log note it once U4h's branch and S68's meet.
- **F3. UV76: the model check after a load** (a stage id comes with its brief).
  - *What it is:* after a load, the engine queues `profile_behavior` at maintenance priority (`workers/native_llama_engine.py:1270`). `_do_profile_behavior` (`:1294`) runs `run_ablation_test` on "Hello" (32 tokens, up to 90 s), and its result (`classify_model_behavior`, `resolve_behavior_override`) can change the execution policy.
  - *Read again (2026-12-21, code only):* `_cancel_behavior_profile` is set by `unload_model` (`:788`) and by every chat request (`:821`, which also drops a queued check). It is cleared only in the check's `finally` (`:1356`, which its early return at `:1298` skips) and when a generation starts (`:2117`). The worker's load path (`workers/llm_worker.py:6605`, `refresh_native_model_from_settings`) unloads first only when the model file is missing, so UV76's cause, the unload a load starts with, may hold only for some paths (it was seen through the eval runner). Whether, and when, the check runs in the app is the first thing to measure.
  - *First step, with no change:* loads with logging in a scratch `HOME` (the `[LLM-SELF-HEAL]` lines and `behavior_profile_log_event`): after a fresh start, after a chat and after a model switch. Then, on the models §12.11 lists, whether its result changes the policy (`override_materially_changes_policy`), and what it costs after a load.
  - *Options:* remove the check and its plumbing; let it run after a load, giving way to a user's message; leave it as it is. *Lean:* remove it if it changes nothing on current models, since it costs most on small machines. The owner decides.
  - *Measured (2026-12-21; U4i; `../qube-scratch/instructions/f3/`):* (1) the engine's load with a stand-in model: the queued check finds its flag set and returns before the probe; with the flag clear, it calls the probe. (2) Real-use logs, 2026-12-12 to 12-20, counts only: 8 loads, 0 lines from the check, with its log on. (3) Forced to run on Qwen3.5-9B, Gemma 4 E4B and Phi-4-mini: 0.6–1.4 s each; each classed "stop-token dependent", since with only the baseline probe the no-stops comparison is missing and counts as a difference; no policy change and no override saved (`~/.qube/model_overrides.json`, which the prompt router reads).
  - *Decided (UD81, the owner, 2026-12-21):* remove the check and its plumbing. `core/model_behavior.py` goes with it; the ablation tool (`tools/run_ablation.py`), its store and the prompt router's read of it stay.
  - *As built (98004da):* the queued op, `_do_profile_behavior`, its cancel flag and purges, the behaviour fields, the empty override step in the execution policy and four telemetry fields nothing read are gone. A chat request still drops queued background jobs and keeps a queued load; a new load replaces a queued one. 3 tests new (`tests/test_native_engine_load_queue.py`), 3 moved to fail a load at its status line; 7 of 7 deliberate mistakes caught; U14's 118 cases unchanged; the full suite 23,344 by the JUnit count, the same 4 known failures. F3 is done.
- **F4. UV91 and the ship bar: no fix now** (UD63). No candidate fix is known (U8a dropped every one it measured), and the help says what to expect. *Revisit* at Phase 5's kick-off review, or when new models are added: a rerun of UV91's contradicting questions, and of §7.3's bar, shows whether the limits still hold. Bring the owner a short recommendation; no runs without the owner's go.
  - *Decided (UD82, the owner, 2026-12-21):* revisit on a trigger, not a date. (1) A stage changes the profile block's wording or place, or what stands between it and the message: UV91's eight contradicting questions on Qwen3.5-9B go in its checks as a guard (minutes); §7.3's full bar only if the guard moves. (2) A model joins Qube's recommended list, or a llama-cpp update changes chat templates: the eight questions and §7.3's bar on that model alone. (3) A candidate fix for UV91: the full UV91 and §7.3 runs on all five models, as in U8a. Phase 5's kick-off review checks each stage for (1) and puts the guard in its brief where it applies. F4 is done; no runs now.

### Phase 5 — Skills (U16, U18, U19, U10, U11, U12, U20, U21)

**Kick-off review (2026-12-21, §12.4).** Read-only, against `22e7220`. Approved by the owner the same day, with every recommendation in item 3 (UD83–UD90).

1. **References.** Since `389c026`, where Phase 5's entries were written, `main` changed two of its files, `core/prompt_blocks.py` and `workers/llm_worker.py`; every skills line number below still holds. Anchors now:
   - activation: `_should_skip` (`core/skills/activation.py:25–34`), `_apply_mutual_exclusion` (`:55`), `_apply_near_duplicate_suppression` (`:87`, which never drops a requested skill), `_resolve_forced_pairs` (`:132`), `activate_skills` (`:155`; its skip at `:169–178`, the three-skill cut at `:204–208`); `compose_skill_prompt_block` and its wrapper (`core/skills/prompt_compose.py:7–12`, `:15–69`); `SkillActivationResult` and `telemetry_dict` (`core/skills/types.py:42–66`); `SkillSettings` (`:69–76`);
   - the turn: `_turn_forced_skill_ids` (`workers/llm_worker.py:369`): the user's `@` skills, and `scientific_research` when Qube forces it for scientific sources; `build_skill_context` and `activate_skills` (`:5340–5371`); the skills telemetry (`:5372–5386`); `skill_guidance=` (`:5463`);
   - notices: `turn_notice` (`workers/llm_worker.py:467`), emitted at `:5675` and `:6115`; `_on_llm_turn_notice` (`main.py:838`) shows each kind as a `NotificationEvent` (`output_truncated_max_tokens_event`, `core/notification_types.py:350`, is the pattern);
   - the prompt: `PromptBlocks` (`core/prompt_blocks.py:208`) and `build_prompt_blocks` (`:259`); the skills block joins the system suffixes as `skills.auto`, tier `AUTO_SKILL` (`:500–502`); the renderers put the profile block before the question in the last user message (`core/prompt_renderers.py:248–275`), except where it stays in the system message (UD53);
   - the composer: `draft_after_send_preserving_sticky_file` (`core/composer_draft.py:160–164`) is called by `_reset_composer_after_send` (`ui/views/conversations_view.py:4197`) only while "Keep attached library document for this chat" is on (default on, `core/app_settings.py:1563`); otherwise the whole draft clears. Opening a chat clears the draft (`_open_session`, `:5459`, `:5465`) and restores only the file chip stored for that chat (`:5469`);
   - the boost (U20): `embedding_boost_score` (`core/skills/centroids.py:42`) and its call (`activation.py:8`, `:117–124`). `centroids.json` holds no centroid (`{"skills": {}}`), and the packaged build doesn't include it (`qube.spec:23–26`), so the boost is 0 for every skill. The key `qube.skills.embedding_boost_enabled` (`core/app_settings.py:86`, `:676`, `:697`; `assets/config/settings.schema.json:376`); `SkillSettings.embedding_boost_enabled` (`types.py:75`); `SkillContext.query_embedding` (`types.py:29`; `core/skills/context.py:21`, `:55`; `workers/llm_worker.py:5350`). The query vector is computed for routing anyway;
   - U7's tool (`tools/eval_instructions/`) runs the skills step (`runner.py:182–207`), but forces only `scientific_research`, with scientific sources; its scenarios (`tests/fixtures/instructions_eval/scenarios.json`) ask for no `@` skill, and no check reads a skill's structure;
   - U14b pins the skills block in 11 cases (`tests/prompt_characterisation_other_cases.py:52–68`; `tests/fixtures/prompt_characterisation/other/skills_*.txt`);
   - open branches Phase 5 meets: U4h (#133) changes the @ list, which U10b's palette uses; S68 (#134) changes the deep research synthesis, which U12 would touch. Their references are refreshed after they merge.
2. **Findings.**
   - Re-read and hold: UV21, UV23, UV30, UV37, UV49, UV50.
   - New: **UV112** (§3). A requested skill is also left out, silently, when the turn skips skills.
   - Also met: the in-app @ guide (`core/composer_mention_guide.py:13`) lists skills from the registry. It is local, so a user's own skills may appear there; U10a decides.
   - UD82's first trigger applies to U18b and U10a: the requested approach block may sit next to the question, beside the profile block. Their briefs carry UV91's guard.
3. **Decisions, all agreed on 2026-12-21,** each as recommended:
   - **UQ10:** user skills are mention-only (UD15), and capped at 4,000 characters until U18b's measurement sets the cap. Agreed: UD83. *2026-12-22:* 1,000 characters (UD99).
   - **UQ11 (U12):** tell the user that skills don't apply to `@research`, rather than pass them into the synthesis. *Why:* the synthesis has little room on small windows (S68), and UD18 limits it to language and tone, while most skills set a structure. Agreed: UD84.
   - **UQ17:** measured in U18b, as planned.
   - **UV112:** U16's notice covers the skipped turns too, with the reason. *Why:* UD13b says a requested skill is never left out silently. Agreed: UD85.
   - **U16:** no skill is cut mid-text, auto-detected ones included; the order in which skills drop stays. *Why:* a cut fragment is of no use, and auto-detection is off by default. With it, the notice's wording in U16's brief (UD87). Agreed: UD86.
   - **U19:** skill chips stay after send whatever the document setting says. *Why:* that setting is about documents; A10's check decides whether skills need a setting of their own. Agreed: UD88.
   - **U20:** the settings key stays in the schema, described as retired and ignored. *Why:* the settings JSON editor reports a key the schema doesn't know (`ui/views/settings/handlers/persistence.py:318`), and old files still have it. Agreed: UD89.
   - No proposal of §4.2 is for Phase 5.
4. **Assumptions.** A9 is checked by U18b's measurement, before its code; A10 by U19's on-screen check and the owner's review; A12 by U21, if the owner runs it, and until then suggestion chips stay off (UD15). No new assumption.
5. **Split.** U18 as written was L: the tool has no `@` skill scenarios and no check of a skill's structure. It becomes **U18a** (M: scenarios and checks in U7's tool, and a baseline of today's wrapper) and **U18b** (M: the block, UQ17's measurement and the build). Order: **U16, U19, U20, U18a, U18b, U10a, U10b, U11**; U12 and U21 are optional, on the owner's word. U10a's, U10b's and U11's briefs follow U18b, which sets the block's place and the user-skill cap (as Phase 2 did for U8a–U8d); U12's and U21's follow the owner's choice. Agreed: UD90.
6. **Interfaces.** As in the map (§12.3), with:
   - `SkillActivationResult.dropped: tuple[tuple[str, str, str], ...]`: skill id, reason (`budget`, `limit`, `exclusion`, or the skip reason of UV112) and, for `exclusion`, the skill that won; `telemetry_dict()` adds `skills_dropped`;
   - the `turn_notice` kind `skill_dropped`, with `skills: [{"name", "reason", "with"}]`, for the user's own `@` skills only; `skill_dropped_event(*, session_id, skills)` in `core/notification_types.py`;
   - U19: `draft_after_send(draft, *, keep_file: bool)` in `core/composer_draft.py`, in place of `draft_after_send_preserving_sticky_file`;
   - U20 removes `SkillSettings.embedding_boost_enabled`, `SkillContext.query_embedding` and `build_skill_context(query_embedding=)`;
   - U18a: `Scenario.skills: tuple[str, ...]`, and structure checks in `tools/eval_instructions/checks.py`;
   - U18b: as in the map (`requested_block`, `PromptBlocks.requested_approach`, `build_prompt_blocks(requested_approach="")`), and the prompt part `skills.requested`, tier `REQUEST`.
7. **Briefs:** under U16, U19, U20, U18a and U18b below.

**U16. No silent cuts** (UD13b, UD27; UV30, UV49, UV50; S–M).
- *Touches:*
  - `compose_skill_prompt_block` (`core/skills/prompt_compose.py:15–69`) never cuts a skill the user asked for. It drops it whole and returns the reason;
  - `activate_skills` (`core/skills/activation.py:204–208`) records each requested skill that the three-skill limit or the mutual exclusion removes, with its reason (UD27). Which skill is removed doesn't change;
  - `SkillActivationResult` (`core/skills/types.py:42–48`) gains `dropped`, which goes into its telemetry;
  - the notice reaches the UI through `turn_notice` (`workers/llm_worker.py:406`), with a new kind named in the brief.
- *Tests:* budget edge cases; four requested skills, and two that exclude each other (UD27).
- *Acceptance:* U14b's golden for the truncation path changes, and only that one. UD27 changes no prompt, only what is recorded and shown.
- **Brief (2026-12-21)**
  - **Goal:** a skill the user asked for is never cut, and never left out without the user being told why.
  - **Change and why:**
    - `compose_skill_prompt_block` keeps each skill's text whole or leaves it out, and returns the ids it left out. Nothing is cut mid-text, for any skill (UV30, UV49; kick-off item 3). The order in which skills drop is unchanged.
    - `activate_skills` records in `dropped` each requested skill removed by the budget, the three-skill limit (`:204–208`), the exclusion (`_apply_mutual_exclusion`, with the skill that won) or a skipped turn (`_should_skip`, UV112). Which skill is removed doesn't change (UD27). A skill the budget leaves out also leaves `activations`, so telemetry no longer lists it as active (UV49).
    - The worker sends one `turn_notice` of kind `skill_dropped` per turn, for the user's own `@` skills in `dropped`; `scientific_research` forced by Qube and auto-detected skills are recorded, not announced (UD27). Main shows one notification, "Skill left out" (or "Skills left out"), information level, 10 seconds, one per chat at a time, with a line per skill:
      - budget: "“<Name>” was left out: it doesn't fit in the space set aside for skills.";
      - limit: "“<Name>” was left out: at most three skills apply to one message.";
      - exclusion: "“<Name>” was left out: it can't be used together with “<Other>”.";
      - a skipped turn: "Skills weren't used for this reply, because <reason>.", where the reason is "Qube is saving something you asked it to remember", "web search is off", "library search is off" or "the web search found nothing".
    - *Why:* the activation result is where every limit is known, and the notice path exists for `max_tokens`. A line in the reply was rejected: it would enter the transcript, the history and speech.
  - **Touches:** `core/skills/prompt_compose.py:15–69`; `core/skills/activation.py:155–239`; `core/skills/types.py:42–66`; `workers/llm_worker.py:5367–5386`; `main.py:838–849`; `core/notification_types.py` (`skill_dropped_event`, beside `:350`). No settings key; the existing `turn_notice` signal.
  - **Leaves alone:** prompts with no profile, except the one golden below (UD6); which skill wins under each limit; auto-detection and its wrapper text (U18b changes the wrapper); the character budget and its setting; routing and retrieval (UD5).
  - **Depends on / unblocks:** nothing / U18b and U10a, which reuse `dropped`.
  - **Assumptions to check first:** that `_should_skip` and the three limits are the only ways a requested skill leaves the turn (read again before the code; a deleted skill's id is the fifth, logged and ignored, and U10a handles it).
  - **Regression and compatibility risks:**
    - users with no profile: U14 changes in `skills_budget_cuts_text` only, whose block becomes empty: the skill no longer fits whole at 300 characters. At the default 1,200 nothing built in is left out by the budget;
    - layouts, Harmony and the contract check: the block's text is unchanged where it fits; nothing else moves;
    - native and external engines: the notice is the worker's, whatever the engine;
    - hard rules: unchanged;
    - `@` skill users: a notice where a skill was silently missing before (UV50, UV112); auto-detection users: none;
    - deep research doesn't run skills; voice: the notice is visual, speech unchanged; "Try again" repeats the notice; `@diagnostics` shows the routing record, which gains `skills_dropped`: the view must list it like the other keys;
    - budgets on small windows: unchanged (U18b sizes the block); saved data, backups and packaging: nothing new;
    - existing tests: the compose tests that expect a cut change; speed: none.
  - **Tests:**
    - new, `tests/test_skills_dropped.py`: the budget leaves a skill out whole; four requested give one `limit`; `creative_writing` with `software_engineering` gives `exclusion` with the winner; each of the four skip reasons records every requested skill; auto-detected drops aren't recorded; `skills_dropped` in telemetry; a skill left out by the budget is not in `activations`; no fragment is ever cut, for every built-in and budgets 0–8,000 in steps of 50;
    - `tests/test_llm_turn_notifications.py`: one `skill_dropped` notice per turn, with the user's skills only; the notification's lines per reason;
    - the golden `skills_budget_cuts_text.txt`, rewritten with `--write` on the owner's approval;
    - §7.6, on screen: `@creative_writing @software_engineering` and a question gives one notification.
  - **Acceptance:** U14: 118 cases, one changed (`skills_budget_cuts_text`); in the 11 U14b skill cases, every requested skill missing from the block is in `dropped` with its reason; no cut at any budget; the full suite has only the known failures.
  - **Rollback:** revert the commit; nothing is stored.
  - **Size:** M.
- **As built (2026-12-21, `ac29cd8`)**
  - As the brief, with UD91: the notice is a warning, because information-level notices aren't shown while Qube's window has focus (`core/notification_policy.py:56`), as for "Response truncated"; and a single skipped skill is named in its line ("“Socratic tutor” wasn't used for this reply, because web search is off."). The brief's "Skills weren't used …" stays for two or more.
  - The check first: only `_should_skip` and the three limits remove a requested skill; an unknown id is logged and ignored, as before (U10a).
  - `compose_skill_prompt_block` returns the ids it left out, and tries the next skill after one that doesn't fit, as it already did once a skill had gone in. `activate_skills` records `dropped` in the order the user asked; `left_out_notice` (`core/skills/activation.py`) builds the payload, which carries the limit, so the line follows the setting ("at most two skills …"). The worker's step is `_announce_skills_left_out` (`workers/llm_worker.py`, beside `_turn_forced_skill_ids`); `skill_dropped_event` is in `core/notification_types.py`; `main.py`'s `_on_llm_turn_notice` shows it.
  - `@diagnostics`: `skills_dropped` joins the routing record as `skills_active` does, a list of objects.
  - U14b's two strict expected failures, for UV30 and UV49 (`tests/test_prompt_characterisation_other.py`), now pass and lost their markers.
  - Tests: `tests/test_skills_dropped.py`, 19, the worker's step and `main.py`'s handler included. U14: 118 cases; `skills_budget_cuts_text` is empty now, rewritten on the owner's approval. 15 of 15 deliberate mistakes caught (`../qube-scratch/instructions/u16/mutation.txt`). The full suite: 23,383 by the JUnit count, 9,655 test cases, the 4 known failures (`../qube-scratch/instructions/u16/2026-12-21_u16_suite.xml`). CHANGELOG: one line under Fixed.
  - Open: the §7.6 check on screen (`@creative_writing @software_engineering` and a question gives one notification), for the owner.

**U18. The requested approach block** (UD13a; M).
- *Before the change:* measure the placement and wording with U7's tool, on scenarios that use built-in `@` skills (UQ17, A9).
- *Touches:*
  - `SkillActivationResult.requested_block`;
  - `PromptBlocks.requested_approach`, and `build_prompt_blocks(requested_approach=)`;
  - the renderers, for the placement UQ17 chooses.
- *Acceptance:*
  - no regression in U7's checks;
  - the owner approves, because this changes prompts for current `@` skill users.
- *Split at the kick-off review (item 5):* **U18a** (the tool) and **U18b** (the block).
- **U18a. Skills in U7's tool** (M).
  - **Brief (2026-12-21)**
    - **Goal:** U7's tool measures how well replies follow a skill asked for with `@`, with today's wrapper as the baseline.
    - **Change and why:**
      - `Scenario.skills`: the skills the turn asks for; the runner passes them, with Qube's own `scientific_research`, as `forced_skill_ids` (`runner.py:182–207`).
      - Scenarios: the built-in skills whose text sets a checkable structure (listed from `core/skills/builtin/` as the first step; `scientific_research`'s "Findings → limitations → open questions" is one), three to five matched questions each; the same questions without the skill; hard-rule questions with a skill (citations, abstention, disclaimers); and UV91's eight contradicting questions with a skill and a profile (UD82, trigger 1).
      - Checks: a deterministic structure check per chosen skill, in `checks.py`; skills with no checkable structure are left to U21's blinded reading.
      - A baseline run of today's wrapper on the five models of §12.11, seed 1, each run on the owner's go, Qwen3.5-9B first to time it.
      - *Why:* U18b's choice (UQ17) and A9 need numbers from the same tool as U7 and U8, so the results compare.
    - **Touches:** `tools/eval_instructions/scenarios.py`, `runner.py`, `checks.py`, `report.py`; `tests/fixtures/instructions_eval/scenarios.json`; no product code.
    - **Leaves alone:** every product prompt; the existing scenarios and their results.
    - **Depends on / unblocks:** U16 (the runner reads `dropped`) / U18b, U21.
    - **Assumptions to check first:** A14 still holds with skills: the tool's prompt with a skill equals the product's (a byte comparison, as A14's).
    - **Regression and compatibility risks:** the tool only; its existing reports reproduce unchanged (a rerun of one earlier sample).
    - **Tests:** `tests/test_eval_instructions_*`: the scenario field, the forced ids, each structure check on made-up replies that pass and fail it.
    - **Acceptance:** the byte comparison holds; the checks agree with hand labels on a sample of 40 replies (as U7c's); the baseline report written to `../qube-scratch/instructions/u18a/`.
    - **Rollback:** revert; nothing in the product.
    - **Size:** M.
  - **As built (2026-12-21, `c2c2e94`, `0b01ef8`, `b9c0989`)**
    - As the brief. Eight skills have a checkable structure: task_decomposition, problem_solving, decision_analysis, meeting_processor, interview_preparation, productivity_planning, research_synthesis and scientific_research; three questions each (k01–k24). Four hard-rule questions carry a skill (k25 citations, k26 a document, k27 nothing found, k28 a medical web question with `scientific_research` forced too), and UV91's eight carry task_decomposition (k29–k36). Each has a twin without the skill (`kNN_plain`, with `pair`): 72 scenarios, in the batch `skills` and the group `skill`. They run with the app's own variant only (`block_last`, the reference on Harmony, none without a profile), so a twin differs from its pair only by the skill.
    - Code: `Scenario.skills` and `pair`. The runner passes the skills as `enforced_skills` to recorded turns and as `forced_skill_ids` to searched ones (with `scientific_research` when Qube forces it), and writes `skills_active` and `skills_dropped` (U16) in each run row. Checks in `checks.py`: `sections` (named parts, in order), `steps` (a top-level numbered list of 3 to 5, not after a line naming methods, ways, approaches, options or alternatives), `labels_all` (STAR as parts), `words_all` and `table_or_pros_cons`. The report's skills section compares each scenario with its twin on structure, Qube's rules and UV91's eight, for all models, per model and per skill; a reply whose skill was left out is listed and kept out of the with-skill side.
    - Hand labels (the acceptance): 40 Qwen3.5-9B replies, labelled before any verdict, agreed with the checks on 46 of 49 labels. All three misses were false passes: numbered alternatives taken as steps (twice), and a sentence naming the STAR method. Fixed in `0b01ef8`. A fresh sample of 40 Gemma 4 E4B replies agreed on 49 of 50; the miss was a numbered list nested under one of several alternatives, fixed in `b9c0989`, which changes no other reply of the 12 with a steps check. Both samples now agree on every label (`u18a/labels*.json`, `labels*_sheet.md`).
    - A14 with skills: the tool's prompt equals the app's for k01, k01_plain, k13, k29, k29_plain and k33 in the four layouts (52 of 52 each). The 399 earlier prompts are byte-identical, and the first pass's report (1,920 replies) reproduces byte for byte.
    - The baseline (seed 1, five models, 360 replies): UV114 and UV115. Qube's rules hold with a skill: 75% against 80% (−5.0, −14.8 to +4.8; 20 pairs). gpt-oss-20b misses citations with and without the skill, as in the first pass, and some of Mistral 7B's replies open with a phrase from the prompt ("Cited sources below."). No skill was left out. Times: Qwen3.5-9B 22.5 minutes, Gemma 4 E4B 20.3, Phi-4 mini 11.8, Mistral 7B 19.1, gpt-oss-20b 15.8 (its window capped at 2,048, as in the first pass). One Phi-4 mini reply ran to the limit (k35); two gpt-oss replies are complete but have no finish reason (k30, k30_plain). The memory guard stopped gpt-oss-20b's first try while it loaded, with memory stalled over 25% of the time and 11.7 GiB of the swapfile held by other programs; the retry, with 21.9 GiB free, ran through.
    - Runs: `../qube-scratch/instructions/u18a/run_model.sh <repo> <tag> <model>` (the first pass's memory guard), and `chain.sh` for several models in turn, each after a check of free memory. U18b's candidates can reuse both.
    - Tests: `tests/test_eval_instructions_skills.py` (31): the twins, the parts, UV91's eight, each check on replies that pass and fail it, the variants, A14 with skills, the forced ids, the command on four scenarios and the report. The other tool tests leave the batch `skills` out. 18 of 18 deliberate mistakes caught (`u18a/mutation.txt`). U14: 0 changed. The full suite, without UV113's file: 23,414 by the JUnit count, 9,686 test cases; the same 4 failed.
- **U18b. The requested approach block** (M).
  - **Brief (2026-12-21)**
    - **Goal:** a skill the user asks for reads as their request for this message, in the place where models follow it best, without loss on Qube's rules.
    - **Change and why:**
      - Requested skills, and `scientific_research` when Qube forces it, leave the non-authoritative wrapper for §5.14's block (UD13a); auto-detected skills keep the wrapper.
      - The place, measured with U18a's tool (UQ17): **(A)** the end of the system message; **(B)** the last user message, after the profile block and just before the question (UD14 ranks the message's skills above the profile). The wording is tuned in the same runs. Each layout (`system_ok`, `short_system`, `flatten_user`) and Harmony gets the chosen place, or a measured exception, as UD53 did for gpt-oss.
      - The block gets its own budget term, sized from the skills asked for (§5.7), through the skills term of `instructions_fit`; a skill that doesn't fit is left out whole, with U16's notice.
      - *Why:* UD3 ranks a requested skill above standing instructions, so the "non-authoritative" wrapper contradicts it; the place is measured because UV91 showed that the place near the question changes what wins.
    - **Touches:** `core/skills/types.py` (`requested_block`); `core/skills/activation.py` and `prompt_compose.py` (requested and auto-detected apart); `core/prompt_blocks.py:208`, `:259`, `:500–502` (`requested_approach`, the part `skills.requested`); `core/prompt_renderers.py:248–275`; `workers/llm_worker.py:5463`; the budget's skills term (`core/retrieval_budget.py`).
    - **Leaves alone:** prompts with no `@` skill and no forced skill (U14 byte-identical); auto-detected skills' wrapper; the profile block's place (UD53); deep research (U12).
    - **Depends on / unblocks:** U16, U18a / U10a.
    - **Assumptions to check first:** A9, with U18a's numbers, before the code.
    - **Regression and compatibility risks:** users of `@` skills see a new prompt (the owner's approval); hard rules (the §7.3 guard: not more than 2 points below the baseline); UV91's guard (UD82): the eight contradicting questions follow the message no less often than the baseline; each layout and Harmony; budgets on small windows (the block is counted; S68's synthesis is unaffected); speed: the block replaces the wrapper, so about as many tokens.
    - **Tests:** U14: the skill cases change (`skills_forced*`, `skills_three_forced`, `skills_four_forced`, `skills_two_forced_of_one_group`, and chat cases with a forced skill), the rest unchanged; renderer tests for the place in each layout; the budget term.
    - **Acceptance:** on U18a's scenarios, the chosen place follows the skill's structure more often than the baseline (the interval above zero, or the owner's call); the hard-rule and UV91 guards hold; U14 as above; the owner approves the new prompts.
    - **Rollback:** revert the commit; nothing is stored.
    - **Size:** M.
  - **As built (2026-12-22, tool `eee04ba`, `bf11ee5`; code `0707d17`)**
    - **The measurement** (UQ17, with U18a's tool and its five models, seed 1). Round 1 (720 replies, 3 hours 23 minutes): A and B, each in §5.14's wording and a firmer one. Round 2 (180 replies): B in a third wording. B in §5.14's wording won (UV116); the firmer wording costs rules (UV117); the third backfires (UV118); Mistral 7B names the block in a few replies (UV119). The owner chose B in §5.14's wording for every layout and gpt-oss (UD93), and accepted UV91's guard missed by one reply (UD94) and Mistral's mentions (UD95). The hard-rule guard holds (+4.0 points). The tool's places stay for later checks (`--requested`).
    - **Code** (`0707d17`). `compose_skill_blocks` (`core/skills/prompt_compose.py`) puts the skills asked for, and `scientific_research` when Qube forces it, in the block, and the others in today's wrapper. Both share the user's skills budget (1,200 characters by default); each block's own text counts with its first skill, a skill goes in whole or not at all (UD86), and a line of a skill can't pass for one of the message's section labels. Without a skill asked for, the wrapper is exactly what it was. `SkillActivationResult.requested_block` carries the block; the record's `skills_prompt_chars` counts both. `PromptBlocks.requested_approach` takes it to the renderers: a field, not a tagged part of Qube's rules as the brief said, because it isn't in the system message. "Remember this" drops it as it drops the wrapper.
    - **The place.** `system_ok` and `short_system` (and Harmony, which renders their messages) put it before the "USER QUERY:" or "USER QUESTION:" label of the sources' wrapper, or before a `[USER QUESTION]` label of its own when there are no sources. The user's instructions, when they move before the question (UD48), go in front of it all. `flatten_user` puts it before `[USER QUESTION]`. `without_instructions` reads the question back past the block, and the user's instructions can't hold a line that passes for its label.
    - **The budget** (UD13). The skills reserve (U3e) is the whole skills budget when auto-detection is on, as before. With it off, it's what the skills the turn forces can take in the block, each at its cap, up to the skills budget: 578 characters for task decomposition, 629 for scientific research, where it was 1,200. It feeds `instructions_fit` and the history and retrieval budgets, as before. A skill the budget leaves out gets U16's notice.
    - **The tool.** The runner passes the app's block; the `requested_*` variants take the skills' lines from it. The tool's own move of the user's instructions now labels the question as the app does: with a skill it added a second `[USER QUESTION]` (k33–k36 in `system_ok` and `short_system`). It didn't touch rounds 1 and 2, whose app prompts had the wrapper. The report calls the app's prompt "The app's prompt": the wrapper in runs before U18b, the block at B since.
    - **A14:** the tool's `requested_b` equals the app's prompt for the 36 questions with a skill in the four layouts (144 of 144).
    - **U14:** 7 skill cases change (`skills_forced`, `skills_forced_with_sources`, `skills_forced_and_auto`, `skills_three_forced`, `skills_four_forced`, `skills_two_forced_of_one_group`, `skills_budget_drops_last`); their files show the block, then the wrapper. `skills_budget_cuts_text` and `skills_budget_below_wrapper` leave the skill out, before and after. 8 new chat cases have the block in every layout and Harmony: plain, a follow-up, with an auto-detected skill, background memory (with and without a follow-up), an attached chat, web sources and scientific sources. The "remember" case now carries the block too, and its file is unchanged. The other 111 cases are byte-identical; 126 cases in all. The owner approved the new prompts on 2026-12-22.
    - **Tests:** `tests/test_skills_requested_approach.py` (15 tests, 299 cases): the two blocks, the wrapper unchanged without a skill asked for (every budget from 0 to 2,000), the shared budget, a skill's lines, Qube's `scientific_research`, the reserve against the real block, the place in each layout with sources, background memory, an attached chat, the user's instructions and gpt-oss, and the question read back. Updated: the skills, U16 and scientific tests (`requested_block`), U14's budget boundary (the block fits a budget of its own length; the wrapper needed one character more), the reserve (`tests/test_s17_history_window.py`), the section labels, and the tool's tests (A14 at B in three layouts). 26 of 26 deliberate mistakes caught, with the golden checks left out (`u18b/mutation_product.txt`). The full suite, without UV113's file, before `--write`: 23,979 tests by the JUnit count, 10,249 test cases; the same 4 failed, and the 16 golden checks that waited for `--write` (`u18b/2026-12-22_u18b_suite.xml`); after it, the golden checks pass.
    - **Not in this stage:** the user-skill cap, which UD83 left to U18b's measurement (UQ10): it is U18c's (UD97).
    - **Found after the commit (2026-12-22):** with auto-detection off, auto-detected skills still come with a forced one (UV120), and the reserve above doesn't count them. U18d stops them (UD96), which makes the reserve exact.
- **U18d. Auto-detection off means off** (S; UV120, UD96).
  - **Brief (2026-12-22)**
    - **Goal:** with auto-detection off, a turn carries only the skills the user asked for with @, and Qube's forced `scientific_research`.
    - **Change and why:** in `activate_skills` (`core/skills/activation.py`), the loop that fills `auto_candidates` (about `:187–193`) runs only when `settings.enabled`; the early return for "disabled" stays. *Why:* UD15 and UD96; U18b's reserve (`_turn_skills_reserve_chars`, `workers/llm_worker.py`) already assumes it.
    - **Touches:** `core/skills/activation.py`; tests in `tests/test_skills_activation.py` and `tests/test_skills_requested_approach.py`.
    - **Leaves alone:** auto-detection on (unchanged); the requested approach block and the wrapper; prompts with no skill (U14); the reserve's code.
    - **Depends on / unblocks:** U18b / U18c (k10's baseline).
    - **Assumptions to check first:** which U14 cases change: none is expected, since the cases with a forced skill and auto-detection off showed no auto-detected skill (their wrapper is empty since U18b); run U14 without `--write` to see. In the tool, k10's prompt loses calendar_tasks' wrapper; the A14 check (`../qube-scratch/instructions/u18b/fidelity.py`) still gives 144 of 144.
    - **Regression and compatibility risks:** a user with auto-detection off who relied on an extra skill coming with an @ skill loses it; nothing documents that it did. Check the help for any sentence about auto-detection with @ skills (`docs/help`, the generated skills reference).
    - **Tests:** auto-detection off, a forced skill and a question that triggers another: only the forced skill, `skills_auto` empty; auto-detection on: both, as before; the reserve test unchanged; U14.
    - **Acceptance:** tests; U14 as above; A14 144 of 144.
    - **Rollback:** revert the commit.
    - **Size:** S.
  - **As built (2026-12-22, `635f55b`)**
    - As the brief: `activate_skills` scores the other skills only when `settings.enabled`. One line of product code; the "disabled" early return, the block, the wrapper and the reserve's code are unchanged. With auto-detection off, U18b's reserve is now exact.
    - An unknown skill id asked for, with auto-detection off, now brings nothing; it brought auto-detected skills too.
    - **Tests:** 2 new in `tests/test_skills_activation.py` (one and two skills asked for with a question that triggers calendar_tasks, the same with auto-detection on, and an unknown skill); the reserve test in `tests/test_skills_requested_approach.py` also checks that no other skill comes, for each skill. The new tests failed before the change. 6 of 6 deliberate mistakes caught (`../qube-scratch/instructions/u18d/mutation.txt`).
    - **U14:** 0 of 126 cases changed, as expected. **A14:** 144 of 144 (`u18d/fidelity.txt`).
    - **The help** says nothing that the change makes wrong: the skills reference says skills asked for still work with auto-detection off. CHANGELOG: one line under Fixed.
    - **The full suite,** without UV113's file, on a worktree with U18d alone (U18c's tool code was in the tree): 23,953 tests by the JUnit count, 10,251 test cases; the same 4 failed (`u18d/2026-12-22_u18d_suite.xml`). The count is 26 below U18b's: a worktree has no local page store, so `tests/test_s42_web_long.py` skips one test there (30 fewer), and U18d adds 4.
- **U18c. The user-skill cap** (M; UQ10, UD83, UD97).
  - **Brief (2026-12-22)**
    - **Goal:** set the cap on a user skill's body by measurement: how long a skill can be before replies follow its structure less often, or keep Qube's rules less often.
    - **Change and why (the tool only):**
      - `skill_filler` in `tests/fixtures/instructions_eval/scenarios.json`: 64 lines of guidance on tone, 4,260 characters, that ask for nothing the checks count (no lists, steps, headings, length, sources, nor any word the skill checks look for); `load_skill_filler` in `scenarios.py`.
      - In `variants.py`: `Variant.skill_length`; the variants `skill_<length>_<place>` and their `block_last_` and `reference_` forms, for 1,000, 2,000 and 4,000 characters at the start, middle and end; `with_a_long_skill`, which turns the first skill the question asks for into a body of that length, with its own text at that place among the filler (`long_body`, as the profile length runs do), in the app's own block; `SKILL_GRID`, UD97's five; `variants_for(..., requested="lengths")` gives the app's prompt and the grid for the questions with a skill, and nothing for their twins.
      - `--requested lengths` in `__main__.py`; in `report.py`, `_place` and `PLACES` for the long skills, each compared with the app's prompt.
      - *Why:* UD83 left the cap to a measurement, UD97 sets it; the rule is UD20's, as for the profile cap (UD38).
    - **Rule for the cap (UD20's, to confirm with the owner on the numbers):** the longest length whose structure loses no more than 10 points against the app's prompt (all models, paired); Qube's rules not more than 2 points below (§7.3's guard); UV91's eight not below the app's prompt (UD82; UD94 accepted one reply). The owner sets the cap.
    - **Touches:** `tools/eval_instructions/scenarios.py`, `variants.py`, `report.py`, `__main__.py`; the fixture; tests. No product code.
    - **Leaves alone:** every product prompt; the earlier variants, their prompts (byte-identical: check every earlier variant's hash with the stub, as U18b did) and their reports.
    - **Depends on / unblocks:** U18d (k10's baseline) / U10a (the editor's cap and the block's budget term), U10b.
    - **Assumptions checked (2026-12-22, `../qube-scratch/instructions/u18c/`):** the long prompts fit the four models' 8,192-token windows (the largest is 9,371 characters in Harmony, about 2,300 tokens), not gpt-oss's 2,048 (`u18c_dry.py`). The app's prompt equals round 1's B rows on 35 of 36 questions for each model; k10 differs (UV120) (`u18c_reuse.py`).
    - **Runs:** `seed_files.py` starts each model's file from round 1's header and B rows (k10 left out), so the app's prompt is reused by its hash and not asked again; then `chain.sh <repo>` runs the four models one at a time with `run_model.sh` (`--requested lengths`, the memory guard of the first pass), each run on the owner's go, Qwen3.5-9B first to time it. About 180 new replies per model: about an hour each, about 4 hours for the four (round 1: 144 replies in about 41 minutes per model, with shorter prompts).
    - **Regression and compatibility risks:** the tool only; a run stopped by the memory guard resumes where it stopped.
    - **Tests:** the filler (it fills 4,000 characters with the shortest skill text; its lines are unique and ask for nothing the checks count); `with_a_long_skill` (the length, the place, the other lines untouched, an error when the skill's line is missing); `variants_for` with `lengths`; the report's places; the command with `--requested lengths` on a stub; earlier prompts unchanged; a mutation check.
    - **Acceptance:** the tests; earlier prompts unchanged; the runs done; the report in `../qube-scratch/instructions/u18c/`; the owner sets the cap, recorded as a decision with the numbers.
    - **Rollback:** revert; nothing in the product.
    - **Size:** M.
  - **As built (2026-12-22, `9e21dca`, `51cfcf8`)**
    - **The tool** (`9e21dca`), as the brief. Eight of the 64 filler lines were rewritten before the run, because they worked for or against a skill's check ("do not repeat it back to them" against the meeting notes, "trade-offs" for decision analysis).
    - **The control** (`51cfcf8`, UD98): `skill_facts`, 66 lines of facts about a made-up tram museum; `Variant.facts` and `skill_facts_<length>_<place>`; `--requested facts` asks 1,000 and 4,000 characters in the middle.
    - **The runs** (seed 1, one model at a time): Qwen3.5-9B with UD97's grid (180 long skills, 1 hour 40 minutes), then the control (72, 37 minutes); Gemma 4 E4B, Phi-4-mini and Mistral 7B with the control and the guidance at 4,000 (108 each, 1 hour 33 minutes for the three). 576 replies with a long skill, all of which ended normally. The baseline is U18b's B replies, reused by prompt on 35 of 36 questions; k10 was asked again (UV120).
    - **The result:** UV121 and UV122. The owner set the cap at 1,000 characters (UD99), and the editor's hint (UD100).
    - **A wrong turn:** the first run's filler was guidance, not neutral text, which the brief hadn't seen. Qwen's control alone suggested that length hardly matters; the other three models didn't bear that out.
    - **Earlier prompts:** 36,064 prompts of the earlier variants, in four layouts, are byte-identical before and after both commits (`u18c/hashes.py`).
    - **Tests:** `tests/test_eval_instructions_skill_lengths.py` (29 cases): both fillers, the long body, the other lines, a missing line, every prompt of the grid and the control in four layouts, what runs, the command with a reused baseline, the report. `test_which_variants_run` has the 36 new variants with a base of their own. 35 of 35 deliberate mistakes caught (`u18c/mutation.txt`). The full suite, without UV113's file: 24,012 tests by the JUnit count, 10,280 test cases; the same 4 failed.
    - **For U10a:** the requested approach block's introduction takes 156 characters, so under today's skills budget (1,200) a skill of 1,000 fits with a name of up to 41 characters, and leaves no room for a second skill. The budget term of the user's skills (UD13c, §5.7) has to settle that.

**U19. Skill chips stay after send** (UD13d; S). A UI-only change.
- *Touches:* `draft_after_send_preserving_sticky_file` (`core/composer_draft.py:160–164`) and its caller (`ui/views/conversations_view.py:4202`).
- *Tests:* in `tests/test_composer_*`.
- **Brief (2026-12-21)**
  - **Goal:** a skill asked for with `@` stays in the composer after sending, until the user removes it or opens another chat.
  - **Change and why:**
    - `draft_after_send(draft, *, keep_file)` keeps the skills always and the one file chip when `keep_file` (UV37, UD13d); `_reset_composer_after_send` calls it with the document setting (kick-off item 3). Tool chips still clear, as today.
    - The chip's close button already removes it (`remove_skill_at`, `core/composer_draft.py:174`); opening a chat already clears the draft, so a skill never follows the user into another chat. Nothing is stored per chat.
    - Each message still carries its own token: history, `strip_skill_tokens` and what the model sees are those of a user who typed the skill again.
    - *Why:* the simplest change that gives follow-ups their skill (§5.14); pinning per chat is U13's.
  - **Touches:** `core/composer_draft.py:160–164`; `ui/views/conversations_view.py:138`, `:4197–4210`. No settings key.
  - **Leaves alone:** the file chip and its setting; tool chips; prompts and tokens; routing.
  - **Depends on / unblocks:** nothing / U10b.
  - **Assumptions to check first:** the other resets of the draft (`conversations_view.py:4327`, `:4810`, `:4824`, `:5417`) and whether voice and "Try again" read the composer's chips; each is read, and listed in the as-built.
  - **Regression and compatibility risks:** unwanted skills on follow-ups (A10: the chip shows; the owner's check); voice and "Try again" (above); `@research` with a staying chip (U12); no prompt or stored data changes; existing composer tests that expect the skills to clear change.
  - **Tests:** `tests/test_composer_draft*`: skills kept with and without the file chip, the file kept only with `keep_file`; a UI test with `_qube_app`: send with a skill chip, the chip stays; open another chat, it's gone; the close button removes it.
  - **Acceptance:** the tests; the owner's on-screen check (§7.6, A10).
  - **Rollback:** revert; UI only.
  - **Size:** S.
- **As built (2026-12-21, `8c19c3a`)**
  - As the brief: `draft_after_send(draft, *, keep_file)` (`core/composer_draft.py`) replaces `draft_after_send_preserving_sticky_file`, and `_reset_composer_after_send` calls it for both values of the document setting.
  - The checks first:
    - The other resets: deep research, from the `@research` chip (`conversations_view.py:4807`) or the sticky deep-research mode (`:4821`), and a new chat (`_start_new_chat`, `:5408`) clear the whole draft, as before, so a staying chip never goes into `@research` or a new chat. The prefill (`_apply_composer_prefill`, `:4321`) builds a new draft from the text it's given. Opening a chat clears it too (`_open_session`).
    - "Try again" is an ordinary typed message, so a staying chip goes with it, and the retry keeps the skill.
    - Voice reads only the spoken words (`main.py:1036`, `parse_composer_input(cleaned)`), so a chip in the composer doesn't apply to a voice message. That isn't new, and it stays.
  - The help (UD92): the FAQ on instructions, skills and memory (the table, the summary and point 3), its canonical answer and the custom-instructions page's link line no longer say a skill is "for one message". The generated **Composer skills** reference gets a line under "Limits and mixing" (`core/help_reference_generator.py`), because @help finds that page first for this question. Corpus 1.0.38; U4h (#133) also takes 1.0.38, so the second to merge moves to 1.0.39. A golden question: "Does a skill I pick with @ stay on my next message?", which finds the reference page first and the FAQ second.
  - Tests: `tests/test_composer_skill_chips_stay.py` (5) runs the view's methods on a stand-in host, as the conversations view's other tests do; no test in the suite builds the real view. `tests/test_composer_draft.py`: 2 updated, 1 new. 7 of 7 deliberate mistakes caught (`../qube-scratch/instructions/u19/mutation.txt`). U14: 0 changed. The help checks and both help evals pass; none of the 107 earlier questions changed (`u19/help_compare.txt`). The full suite, without `tests/test_system_settings_ui_smoke.py` (UV113): 23,379 by the JUnit count, 9,651 test cases, the 4 known failures. CHANGELOG: one line under Changed.
  - Found on the way: three help test files (`test_help_corpus_isolation.py`, `test_help_production_eval.py`, `test_help_routing.py`) put a stub in place of `pyarrow` when it isn't loaded yet; U16's two worker tests then fail if they run after them in a small group, because scikit-learn reads `pyarrow.__version__`. The full suite loads the real `pyarrow` first. Left as it is.
  - Open: the §7.6 check on screen and A10, for the owner.

**U10. User skills, core.**
- **U10a. Store and registry** (M).
  - *Touches:*
    - the store's `skills` list;
    - `UserSkill`;
    - the registry merge;
    - `iter_builtin_skills()`, for help.
  - *Tests:* tokens, the budget, the requested approach block, and that a deleted skill is ignored.
- **U10b. Palette and recent tokens** (S).
  - *Contents:* user skills marked "Yours", and deleted skills dropped from `composer_recent_tokens.json`.
- *Briefs:* U10a's and U10b's after U18b (kick-off item 5). U10b's references follow U4h's merge (#133).
- **U10a, brief (2026-12-22; approved by the owner the same day, P1–P6 as UD101–UD106).** Line numbers are from `15b55c7`.
  - **Goal:** the store keeps the user's own skills, and `@[skill:u.…]` finds them, with nothing visible to users before U11.
  - **Decided by the owner:**
    - **P1. The token carries an id made by Qube, not a slug:** `@[skill:u.<8 hex digits>]`, in place of §5.14's `u.<slug>`. *Why:* UV125; renaming a skill then never breaks a message that uses it, and any script works for a name. *Cost:* the token can't be typed by hand; the @ list finds the skill by its name and description.
    - **P2. U10a is split.** U10a: the store, the registry and the guards. **U10c** (new): the skills' room in a turn. The order becomes U10a, U10c, U10b, U11. *Why:* together they would be L; nobody can write a skill before U11, so the room can follow.
    - **P3. A user's skill has a room of its own** (U10c, below). A message can then carry up to three of them, beside Qube's own.
    - **P4. On a window that can't hold it, a user's skill is left out whole, with the notice; the last one asked for goes first, and the profile goes before any skill** (U10c). *Why:* that is today's order between the profile and skills, and a skill was asked for in this very message.
    - **P5. A deleted skill whose chip is still there gets the notice:** "One of your skills wasn't used, because it no longer exists." *Why:* UD13b and UD85, never left out silently; U19 made it likely.
    - **P6. Limits:** 50 skills; a name up to 60 characters, unique among the user's own (it may equal a built-in's; U10b marks it "Yours"); an optional description up to 120; a body up to 1,000 (UD99). Names and counts follow the profiles' limits. In the @ list and in the prompt, the user's skills come before Qube's.
  - **Change and why** (UD13, UD15, UD99; UV21, UV23, UV125, UV126):
    - *Store:* `list_skills`, `get_skill`, `create_skill`, `update_skill` and `delete_skill` on `InstructionStore`, over the `skills` list that U1 already keeps. The same rules as for profiles: tidied on save, an over-long body refused with a code (`body_too_long`), a failed write changes nothing, unknown keys kept, unusable entries copied aside and reported as `PARTLY_DAMAGED`. A `skills` value that isn't a list counts as damaged entries, and the profiles still load. `schema_version` stays 1: no release has shipped the file.
    - *`UserSkill`* (new `core/skills/user_skill.py`): implements `Skill`. `score_signals` returns 0; no exclusion group; `max_prompt_chars` is its body's length, so it is never cut (UD86).
    - *Registry:* `iter_skills` and `get_skill` add the store's skills; `iter_builtin_skills` gives the built-in ones to the help generator and to the Composer guide. The store is read on each call, from memory; a damaged or locked file gives the built-ins alone.
    - *Guards:* auto-detection skips user skills whatever the lowest score is; the requested approach block, names included, goes through the same marker cleaning as a profile (`_clean`, made public); P5's reason, `missing`.
  - **Rather than:** a second file (one file is what backup, damage handling and U1 cover); user skills in `_REGISTRY` (a copy that can go stale after an edit).
  - **Touches:** `core/user_instructions/store.py`, `types.py`, `prompt.py` (`_clean`, `:80`); `core/skills/registry.py`, `activation.py` (`:126–146`, `:189`, `:260`), `prompt_compose.py` (`:139`), `types.py`, new `user_skill.py`; `core/composer_skills.py` (`:113`: a user skill's id isn't searched); `core/help_reference_generator.py` (`:46`, `:365`); `core/composer_mention_guide.py` (`:13`); `core/notification_types.py` (`:376`, P5's line). No settings key, no signal.
  - **Leaves alone:** every prompt without a user skill (U14); routing (UD5); auto-detection's scores; which skill wins a limit; the 1,200 budget; the @ list's look (U10b); help and CHANGELOG (U11).
  - **Depends on / unblocks:** U1, U16, U18b, UD99 / U10c, U10b, U11.
  - **Assumptions checked first (2026-12-22):** UV123–UV126 by the two probes; the token is never shown (UV125). Still to check, in the stage: the @ list's typing speed with 50 skills.
  - **Regression and compatibility risks:**
    - *No user skill:* U14's 126 cases and the generated help byte-identical.
    - *Layouts and gpt-oss:* the block is U18b's; one user skill in each layout and in Harmony, in the tests.
    - *Saved data:* the profiles in the same file (every profile test, with skills present); an older Qube keeps `skills` untouched (U1's test); backup and restore copy the whole file.
    - *Threads:* the @ list reads on the interface's thread and the turn on the worker's; the store has one lock.
    - *Not affected:* citations and disclaimers, deep research, voice, "Try again", `@help`.
    - *Message against profile (UD82's first trigger):* measured in U18c at 1,000 characters (59% against 59%), so no model run here.
  - **Tests:** new `tests/test_user_skills_store.py` and `tests/test_user_skills_registry.py`: the store's rules above; the token through parse, draft, send and chips; a rename keeps the token; a deleted skill's notice; no auto-activation with the lowest score at 0; markers in names and bodies; ids only in the log, the record and `skills_debug.log`; the help generator with a skill in the store; a damaged file. A mutation check.
  - **Acceptance:** the tests; U14 unchanged; the five help checks unchanged; the @ list's search under 50 ms with 50 skills; the full suite with the 4 known failures.
  - **Rollback:** revert. A file that already holds skills keeps them, since the store writes back what it doesn't know.
  - **Size:** M.
- **U10a, as built (2026-12-22, `e800c17`)**
  - As the brief, with these additions:
    - A skill with a blank text isn't saved (`body_empty`), and counts as unusable in the file: asked for, it would silently do nothing.
    - Several of the user's skills in one message keep the order they were asked for. By the existing rule, ties go by id, and theirs are random; the full suite caught it.
    - An entry whose id isn't `u.` and 8 lower-case hex digits is unusable, so a hand-edited file can't replace a built-in skill.
    - `update_skill` saves the three texts in one write.
  - `_clean` is now `clean_text`, and cleans the whole requested approach block; nothing changes for the built-in skills.
  - Tests: `tests/test_user_skills_store.py` and `tests/test_user_skills_registry.py`, 38 cases, with each layout and gpt-oss. One earlier test changed: `test_unknown_keys_and_skills_are_kept` used an id that is no longer valid. 34 of 34 deliberate mistakes caught (`../qube-scratch/instructions/u10a/mutation.txt`).
  - U14: 0 of 126 changed; the five help checks pass. The @ list's search takes 0.3 ms with 50 skills (`speed.txt`). The full suite, without UV113's file: 24,146 tests by the JUnit count, 10,357 test cases, the 4 known failures.
  - *Left for U10b:* the search takes the first 16 skills by priority, then scores them (`core/composer_mention_search.py`, `skill_limit * 2`), so many skills of the user's could crowd out a better match of Qube's; a chip for a deleted skill shows its id.
- **U10c. The user's skills' room in a turn** (M; UD102–UD104; UV123, UV124, UV127).
- **U10c, brief (2026-12-22; approved by the owner the same day, P1 and P2 as UD107 and UD108).** Line numbers are from `e800c17`.
  - **Goal:** the user's own skills never compete with Qube's for room, and never make a prompt too long for the window.
  - **Decided by the owner:**
    - **P1. A skill Qube adds itself doesn't count toward the three.** The user can ask for three, and `scientific_research` still comes when there are scientific sources, if the 1,200 characters hold it. *Why:* UV127. *Cost:* a turn with three built-in skills and scientific sources can gain a fourth block (at most 450 characters); nothing else changes. *Otherwise:* the limit stays as it is (UD27), and that guidance goes missing on such turns.
    - **P2. The notice's line for the window:** "“<Name>” was left out: it doesn't fit with this model's context window." (§5.14's wording, in the form of the other lines.)
  - **Change and why** (UD61, UD86, UD103, UD104; UV123, UV124):
    - *One reading per turn:* the user's skills asked for are read at the turn's start, beside the profile's snapshot (`llm_worker.py:3494`), so what is counted is what is sent, even if a skill is edited meanwhile.
    - *A room of their own:* their text doesn't count toward the 1,200 characters (`compose_skill_blocks`); Qube's skills keep all of it. A budget of 0 in `settings.json` still stops Qube's skills only.
    - *Counted in tokens:* their block, introduction included, by the model's tokenizer, else `estimate_tokens`, once a turn. The budget functions get a `skills_tokens` keyword beside `skills_chars`, 0 by default.
    - *What gives way* (UD104): before the profile's check (`:5132`), while the window can't hold the skills, the question and the answer's minimum without a profile, the last of the user's skills asked for is left out whole, with the new reason `window`. The profile's own check then counts the skills that stay.
    - *Order of the rules:* a deleted skill first, then exclusion and the limit, then the window. A skill the limit left out doesn't come back when the window drops another: it wasn't counted.
  - **Measured (prototype with the budget's own functions, no model; `../qube-scratch/instructions/u10c/room.txt`),** for skills of 1,000 characters and a question of about 240:

    | Window | No sources | With sources |
    |---|---|---|
    | 2,048 | three stay | one stays, 117 tokens left for history; a profile of 1,000 gives way |
    | 3,072 and more | three stay | three stay; so does the profile with one skill |
    | Japanese text, 2,048 | one stays | none stays, and the user is told |
    | Japanese text, 4,096 | three stay | two stay |

  - **Rather than:** raising the 1,200 for everyone (it would reserve room on every turn with auto-detection on); cutting a skill (UD86); leaving a skill out by its length, whatever the window.
  - **Touches:** `workers/llm_worker.py` (`_turn_forced_skill_ids` `:385`, `_turn_skills_reserve_chars` `:406`, `_turn_budget_inputs`, `_reset_turn_trace_capture_state`, the snapshot at `:3494`, a new step before `:5132`, the activation at `:5385`); `core/retrieval_budget.py` (the `skills_tokens` keyword); `core/skills/activation.py`, `prompt_compose.py`, `types.py` (`DROPPED_WINDOW`); `core/notification_types.py`.
  - **Leaves alone:** a turn with no user skill, but for P1; the built-in skills' reserve; the profile's rules (UD57); deep research (UD84).
  - **Depends on / unblocks:** U10a, U3e, U16 / U10b, U11.
  - **Assumptions checked first:** the table above; UV127 from the code. No model run: one skill of 1,000 characters is measured (U18c); two or three together aren't, so U11's text promises nothing about them.
  - **Regression and compatibility risks:**
    - *No user skill:* U14's 126 cases and every budget unchanged (a comparison over a grid of windows, sources, attachments, skills and profiles, before and after); P1's one turn shape apart.
    - *Unknown window or an external engine:* the estimate counts; with no window known, nothing is left out, as for the profile.
    - *Dense scripts:* Japanese, Greek and emoji in the tests.
    - *Speed:* one more count a turn, only with a user's skill.
    - *Not affected:* saved data, packaging, voice, `@help`.
  - **Tests:** new `tests/test_user_skills_room.py`: the table; Qube's skills and `scientific_research` beside three of the user's; an edit during a turn; the order of the rules; the notice; the record's reason; each engine path. `tests/test_s17_history_window.py`: the reserve's cases gain the new value. The budget comparison and a mutation check.
  - **Acceptance:** the tests; U14 unchanged; the comparison identical; the full suite with the 4 known failures.
  - **Rollback:** revert; nothing is saved.
  - **Size:** M.

- **U10c, as built (2026-12-22, `0bfff5d`)**
  - As the brief. The table's figures are tests now.
  - *Interfaces:* `activate_skills` gets `added_skill_ids`, `own_skills` and `window_left_out`; `own_skills_that_come` applies the exclusions and the limit for the budget, so both agree on which skills come; `own_skills_fit` and the `skills_tokens` keyword in `core/retrieval_budget.py`; `own_skills_text` in `prompt_compose.py`. The budget traces get `own_skills_tokens`, only on a turn that has some.
  - *UD107, exactly:* the added skill takes the room last, but only on a turn with three skills or more asked for; with fewer, the budget chooses as before.
  - *Before and after, without a user's skill* (`../qube-scratch/instructions/u10c/before_after.py`, `compare.txt`): 10,312 combinations of windows, sources, attachments, reserves, profiles and skills asked for. No budget changed. The 2,176 that differ all have scientific sources and three or four skills asked for: `scientific_research` comes in 1,080, and in 1,096 only its recorded reason changes, from the limit to the budget. No turn loses a skill.
  - Tests: `tests/test_user_skills_room.py`, 37 cases, whole turns in each layout and gpt-oss among them. U10a's test of the reserve went, since the reserve no longer counts the user's skills. 32 of 32 deliberate mistakes caught (`mutation.txt`).
  - U14: 0 of 126 changed; A14 with skills: 52 of 52 plain scenarios on each of the four layouts; the five help checks pass. The full suite, without UV113's file: 24,182 tests by the JUnit count, 10,393 test cases, the 4 known failures. A new test failed in that run, from a wrong number in the test itself; it is fixed and passes.
  - *Not measured:* two or three long skills in one message.

- **U10b, brief (2026-12-22; its four points agreed by the owner the same day, UD109).** Code references are from `0bfff5d`.
  - **Goal:** the user can tell their own skills from Qube's in the composer, find either, and never meets an internal id.
  - **Change and why:**
    - *"Yours":* in the @ list, a user's skill reads "<Name> — Yours · <description>", or "<Name> — Yours" (§5.14). A name may equal a built-in's (UD101's P6), so the tooltips of the chip and of the row say so too, without the id.
    - *Best match first, then the cut* (UV128): the search scores every matching skill and keeps the best 8. The user's come first only among equal matches (UD106). A user's skill is scored by its name and description, never its id.
    - *Recently used:* a deleted skill isn't offered, and leaves `composer_recent_tokens.json` at the next @ used. A renamed one shows its new name.
    - *The chip of a deleted skill:* "Deleted skill" instead of its id, in old messages and in a prefilled composer. Its tooltip says "This skill no longer exists, so it isn't used.", as the notice does (UD105).
  - **Rather than:** a section of their own in the list (a longer list, and a second place to look); a separate limit for the user's skills in the search (it would show weaker matches of either kind).
  - **Touches:** `core/composer_skills.py`, `core/composer_mention_search.py`, `core/composer_discoverability.py`, `core/composer_draft.py`, `ui/components/composer_mention_popup.py`, `ui/components/composer_recent_mentions.py`.
  - **Leaves alone:** prompts (U14); tokens; the order of the sections and what Enter takes (UD80); the @ list opened on Skills, which shows all matches; built-in skills' rows and tooltips; a built-in id that no longer exists.
  - **Depends on / unblocks:** U10a, U10c; U4h's merge (#133), whose ranking is in the branch / U11.
  - **Risks:** with no user skill, the skills shown for a few very short queries change to better matches; compared before and after over the 279 queries. A store that can't be read looks like deleted skills: only the recent list could lose entries. Speed: every matching skill is scored, at most 50 of the user's.
  - **Tests:** new `tests/test_user_skills_palette.py`; the comparison; a mutation check.
  - **Acceptance:** the tests; U14 unchanged; the first row unchanged for built-in skills unless the cut hid a better match; the full suite with the 4 known failures.
  - **Rollback:** revert; nothing is saved in a new form.
  - **Size:** S.

- **U10b, as built (2026-12-22, `766d208`)**
  - As the brief. `skill_row_detail` (`core/composer_skills.py`) gives the text after a skill's name, for the list, the search and the chip. `composer_recent_mentions.py` needed no change.
  - *Before and after, with Qube's skills only* (`../qube-scratch/instructions/u10b/compare.txt`): 279 queries. 19 differ, all but one a single letter, each with a better set of skills; no other section and no first row changed; the list opened on Skills is identical.
  - Among equal matches the user's come first, so eight of theirs whose names begin with the word typed still fill the search's eight places. The list opened on Skills shows the rest.
  - Tests: `tests/test_user_skills_palette.py`, 9 cases. One of U10a's tests changed: the chip's tooltip now says "Yours". 19 of 19 deliberate mistakes caught (`mutation.txt`).
  - U14: 0 of 126 changed; the five help checks pass. The full suite, without UV113's file: 24,191 tests by the JUnit count, 10,402 test cases, the 4 known failures.
  - *Not checked on screen:* the rows and chips, since nobody can write a skill before U11; it joins U11's on-screen pass.
  - *For U11:* a deleted skill's name stays in `composer_recent_tokens.json`, unshown, until the next @ used; deleting from the dialog could clear it at once. The CHANGELOG line for the user's skills is U11's.

**U11. User skills, UI and help** (M). The "Your skills" dialog with the lint, and a help update.
- **U11, brief (2026-12-22; approved by the owner the same day, P1–P6 as UD110).** Code references are from `766d208`.
  - **Goal:** a user can write, change and delete their own skills in Settings, use them with @, and find out how in the help.
  - **Decided by the owner:**
    - **P1. Split U11.** **U11a** (M): the dialog and the texts of UV129. **U11b** (S): help, CHANGELOG, `docs/skills_manual_qa.md` and ADR 001's note. *Why:* as Phase 4 did with U4 and U5; the help can then quote the words on screen. Both come before Phase 5's PR. *Otherwise:* one stage, with a larger diff.
    - **P2. A Save button,** not saving while typing as profiles do. *Why:* a skill needs a name and a text, and the store refuses one without a text (`body_empty`), so a new skill would sit unsaved without the user knowing. A half-written skill also never reaches a message. Leaving unsaved changes, by closing or by choosing another skill, asks first: "Discard your changes to "<Name>"?", with **KEEP EDITING** as the safe answer to Enter. *Cost:* it differs from the card above it.
    - **P3. The wording:**

      | Where | Text |
      |---|---|
      | Button on the Reasoning skills card | **Your skills…** |
      | Beside it | "Write your own approaches, and pick them with @ in a message. They work whether or not the switch above is on." |
      | Dialog, under its title | "A skill tells Qube how to go about a task. To use one, type @ in your message, choose Skills, then pick it." |
      | Under the text box (UD100) | "One clear approach works better than many small rules." |
      | Placeholder of the text box | "For example: Turn my notes into a weekly report. Start with the result, then the risks, then the plan for next week." |
      | No skills yet | "You haven't written any skills yet. Choose New to write your first." |
      | Delete | "Delete "<Name>"? It can't be recovered." |

    - **P4. The notes under the text.** The lint's five notices, two of them reworded for a skill: "A skill can't start a web search. …" and "A skill can't open files. …"; the rest of each stays. No chips, since a skill sets no dimension. No note on small windows: one skill of 1,000 characters fits 2,048 tokens even with sources (U10c), and the message's own notice speaks up when one doesn't. *Otherwise:* the profiles' wording as it is, which says "Instructions".
    - **P5. One way in, from Settings.** Not from the @ list as well. *Why:* a row at the list's top would change what Enter picks, and one below Qube's 19 skills would hardly be seen. The help and the CHANGELOG say where it is. An entry in the @ list can follow if people don't find it.
    - **P6. In every edition of Qube,** like the custom instructions; only per-chat scope is Pro (UD1). The plan never said so for skills. *Why:* skills and profiles share the store, the @ list and the help. *Otherwise:* a Pro capability, with a licence check in the dialog and on the turn.
  - **Change (U11a):**
    - *The dialog* (new `ui/components/your_skills_dialog.py`): the list of skills with **New** and **Delete** on the left; **Name**, **Description (optional)**, the text and its counter ("0 / 1,000") on the right, with **Save** and **Close**. It stays within a small screen, and the text box takes the spare height.
    - *Limits* (UD99, UD106): the text box is the profiles' `InstructionsEditor` with a cap of 1,000 (UD68's rules on typing and pasting); name and description stop at 60 and 120. At 50 skills, **New** is off and says why.
    - *Errors* stand beside the field: no name, a name already used, no text. A failed write keeps everything on screen.
    - *A file that is damaged, locked or from a newer Qube:* the card's messages, with "skills" for "instructions"; read-only where the card is.
    - *After a deletion,* the skill also leaves `composer_recent_tokens.json` at once (U10b left this).
    - *Access:* keyboard order, names for screen readers, both themes.
    - *UV129's two texts.*
  - **Change (U11b):** a new help article, "Your own skills", in the pattern of "Custom instructions"; updates to `reference/composer-skills.md` (its generator), the FAQ on instructions, skills and memory, the @ mentions FAQ and AI & Models; the controls reference; new golden queries. It says what a skill can't do, that up to three apply to a message, that `@research` doesn't use them (UD84), that they never start by themselves (UD15), and where they are kept and sent. It promises nothing about long skills together (not measured).
  - **Checked first** (`../qube-scratch/instructions/u11/lint_check.txt`): the lint gives no notice on Qube's 19 skills nor on 8 ordinary made-up ones, and catches 6 of 7 made-up requests a skill can't meet; it misses "without any medical disclaimers", as it can for profiles.
  - **Touches (U11a):** the new dialog; `ui/views/settings/sections/ai_models.py`; `ui/views/settings/handlers/instructions.py` or a mixin beside it; `persistence.py`; `core/user_instructions/lint.py` (the two messages); `core/composer_discoverability.py`.
  - **Leaves alone:** prompts (U14); the store's format; the profiles' card; the @ list (U10b); auto-detection.
  - **Depends on / unblocks:** U10a, U10b, U10c, U4 / Phase 5's PR.
  - **Risks:**
    - *Lost text:* every way out of the dialog (button, Escape, the window closing, quitting Qube) is tested with unsaved changes.
    - *A skill deleted while its chip is in a message:* covered by UD105 and UD109.
    - *Sharing the editor class with the profiles' card:* its tests run unchanged.
    - *Help search:* a new article can draw queries away from others; the golden and production checks decide.
  - **Tests:** the dialog's actions through a real store in a temporary folder; each error; the limits, with pasted and non-Latin text; every way out; read-only states; the profiles' tests; for U11b, the five help checks with the new queries.
  - **Acceptance:** the tests; U14 unchanged; the full suite with the 4 known failures; screenshots in both themes; then the owner's on-screen pass, with U10b's rows and chips.
  - **Rollback:** revert; saved skills stay in the file, unused.
  - **Size:** U11a M, U11b S.
- **U11a, as built (2026-12-22, `401a274`)**
  - As the brief. The dialog is `ui/components/your_skills_dialog.py`; `_on_your_skills` in `ui/views/settings/handlers/instructions.py` opens it. `lint_skill` (`core/user_instructions/lint.py`) gives the notes; `forget_deleted_skills` (`core/composer_discoverability.py`) clears the recent list's file.
  - *Beyond the brief:*
    - The capped editor and its notes moved, unchanged, to `ui/components/instructions_editor.py`: importing them from the Settings package made a circular import.
    - A renamed skill's chip in the message box takes the new name when the dialog closes (`refresh_skill_chips`).
    - Words the brief didn't give: the text's label "What Qube should do", "Choose a skill to change it, or New to write another.", "Saved.", "Discard your new skill?" for one never saved, and the errors.
    - On a small window the text box gives up its spare height to the notes before the form scrolls.
    - The dialog is freed when it closes; its parent would otherwise keep every one opened.
    - The generated controls help lists the button, so that check stays green; the rest of the help is U11b's.
  - Tests: `tests/test_your_skills_dialog.py`, 28 cases, with a real store in a temporary folder. 30 of 30 deliberate mistakes caught (`../qube-scratch/instructions/u11/mutation.txt`). Quitting with unsaved changes, checked in a process of its own (`quit_check.txt`): it asks, stays on KEEP EDITING and closes on DISCARD.
  - Screenshots in both themes, on a large and a small window (`u11/sheet_dark.png`, `sheet_light.png`).
  - U14: 0 of 126 changed; the five help checks pass. The full suite, without UV113's file: 24,220 tests by the JUnit count, 10,430 test cases, the 4 known failures.
  - *Known and left:* quitting from the tray with unsaved changes, then choosing KEEP EDITING, leaves Qube open without its tray icon, since `_request_app_exit` hides it first. Closing the window then quits Qube.
  - *On-screen pass, first finding (2026-12-22):* the description beside **Your skills…** wrapped out of line with the button. It now stands under the button, across the card.
  - *Still to do:* the owner's on-screen pass, with U10b's rows and chips.
- **U11b, as built (2026-12-22, `b0cf8fb`)**
  - As the brief: `features/your-own-skills.md`, updates to the five related pages and the start page, help corpus 1.0.40 (78 documents), the CHANGELOG, ADR 001's note and nine manual checks (U3.1–U3.9 in `docs/skills_manual_qa.md`).
  - *Ready answers:* five, for how to write one, limits, storage, why one was left out, and what it can't do. A phrase matches when two thirds of its words appear, so longer phrases also caught "How long can a reply be?"; each phrase is now two words, both needed (`../qube-scratch/instructions/u11/canonical_check.txt`).
  - *Not said,* because it isn't measured: how two or three long skills work together, and which of a skill and custom instructions wins when they disagree.
  - Tests: `tests/test_user_skills_help.py` checks the article against the app's limits, labels and notices, and the ready answers against look-alike questions. Seven golden questions: 111 of 111 first in the golden and the production checks.
  - U14: 0 of 126 changed. The full suite, without UV113's file: 24,236 tests by the JUnit count, 10,446 test cases, the 4 known failures.

**U23. What counts as "remember this"** (UV130, UD111). *As built (2026-12-22, `9b58289`):*
  - The rule is UD111's. The reply decides on the text as sent, the memory on the text as saved; both are now read without @ tokens and line breaks, so they agree. Before, a list to remember was acknowledged but not saved.
  - *Measured* on invented messages (`../qube-scratch/instructions/remember/compare.txt`): on the first 23, requests found 11 → 12 of 13 and false alarms 9 → 0 of 10; on 40 written after the rule, 16 → 20 of 20 and 14 → 1 of 20. Of 3,557 texts in the test fixtures, 3 differ, none of them a request.
  - *Known and left:* a long pasted text that itself begins with "Note that" still counts; "…, so remember that she is vegetarian" no longer does.
  - Tests: `tests/test_explicit_remember.py`; 12 of 13 deliberate mistakes caught, and the other changes nothing. U14: 0 of 126 changed. Help corpus 1.0.41. The full suite, before one last test case was added: 24,264 tests by the JUnit count, 10,474 test cases; the 4 known failures, and `test_single_instance`, because Qube was running.

**U23b. A pasted text is no request to search** (UV136, UD115). *As built (2026-12-22, `79f1255`):*
  - `search_request_text` gives the library and web checks all of a message of up to 300 characters, and the first and last sentence of a longer one, each cut to 300. A greeting or thanks of under 25 characters doesn't hide the sentence next to it.
  - *Measured* on texts written after the rule (`../qube-scratch/instructions/remember/search_compare.txt`): 15 pasted texts that set off a check, now 0; 10 of 10 requests before or after a pasted text found, as before. Of the 3,557 texts in the test fixtures, none of up to 300 characters differs; 32 of 147 longer ones do, all of them documents or descriptions. The router itself, with its embedder, chose no search for any of the 15.
  - *Known and left:* one of these words in the first or last sentence of a pasted text still counts, and a request in the middle of a long message no longer does. The user's own trigger phrases for library search are still looked for in the whole message.
  - Tests: `tests/test_search_request_text.py`; 13 of 13 deliberate mistakes caught. U14: 0 of 126 changed. The full suite: 24,284 tests by the JUnit count, 10,494 test cases; the 4 known failures and one of the new tests, which had a wrong length in it; it is fixed and passes, and the suite wasn't repeated.

**After Phase 5** (2026-12-22). PR #137 is merged. The four stages below come from the owner's on-screen pass and are built in this order: **U26, U27, U25, U24**. Each starts with a brief (§12.5) holding measured options, for the owner's decision, before any code. Each gets its own branch from `main`, and its own PR when the owner asks. The line numbers under "Start from" are from `main` at `f33c643`.

**U27. Short messages that only mention a document** (UV137, UD115, UD119). Require a clear request to search in place of a single word, for the library and the web. Split into U27a and U27b, both done.

  *Start from:* `core/memory_filters.py`: `search_request_text` (`:357`, U23b), `_ROUTER_RAG_SUBSTRING_TRIGGERS` (`:841`) and `query_has_lexical_library_signal` (`:906`) for the library; `_HARD_EXPLICIT_WEB_TRIGGERS` (`:1119`) and `compute_web_capability_blocked` (`:1319`) for the web; `RAG_CAPABILITY_DISABLED_SUFFIX` (`:817`), the text that tells the model it can't search. `workers/llm_worker.py:3612` decides that library search was asked for while it is off, and `core/skills/activation.py:30` (`_should_skip`) then leaves the skills out. Library search is off by default. This touches routing, so §12.9 applies: the owner decides on the measured options.

  **U27a as built** (`831d0ad`, 2026-12-24), UD119:
  - `core/search_requests.py` (new): `asks_for_documents`, `asks_for_the_web` and `live_question_text`. Each sentence is read by itself, without what it quotes. How-to, writing and wording questions count only when they point at the user's own documents ("based on my notes"). "This letter" is taken for one in the message itself; "lease.pdf" and the "House rules" pdf are documents.
  - `core/memory_filters.py`: the two lists of trigger words are gone. `query_explicitly_requests_library_search` no longer reads the router's decision. "Who won …" about wars, tales and earlier centuries isn't live. Two file-search patterns are tighter.
  - **Measured** on whole turns with the real router and the Balanced search model, no chat model, on invented messages. The last set was written before the last changes to the rule and run once:

    | | `main` | U27a |
    |---|---|---|
    | Harmless message that sets off a search or "search is off", of 36 | 10 | 2 |
    | Request missed with search off, of 26 | 7 | 4 |

    After small fixes for what that run showed, on all four sets: 4 of 196 false alarms and 5 of 154 requests missed. These sets shaped the rule, so expect somewhat worse in use.
  - **Known and left:** mostly English, with plain forms in six other languages; "Tell me the latest on …" and "What is happening in Venezuela?" aren't live; a harmless sentence about news can still count when the router itself matched the word.
  - Tests: `tests/test_search_requests.py`, 105 test cases, 36 of 36 deliberate mistakes caught; three pinned examples in `tests/test_search_request_text.py` changed, as a single word no longer counts. U14: 0 of 128 changed. Help corpus 1.0.44. The full suite: 24,567 tests by the JUnit count, 10,777 test cases, the 4 known failures. A first run lost one part to a native crash in `test_surface_fill.py`, under load; the repeat was complete.
  - Not checked on screen (A10).
  - Runs and messages: `../qube-scratch/instructions/u27/`. `refuse_the_network` doesn't stop the web search library, so a script must replace `run_web_retrieval`; and `Bench` switches the router off.

  **U27b as built** (`00dad35`, 2026-12-24), UV143, UD120:
  - `workers/llm_worker.py`: when library search is on and the router chose plain chat or memory, a clear request goes to the library (NONE → RAG, MEMORY → HYBRID). Not with an attachment, on a recap, or on a request to remember.
  - `is_about_a_text_in_the_chat` in `core/search_requests.py`: a text of 300 characters or more in the message or earlier in the chat, and a question that names no other document, is about that text. Then the library isn't searched on that ground, the model isn't told that library search is off, and an empty search by the router doesn't make it say that the documents don't cover it. "My files", "uploaded" and file names always mean the library, and so does a second question right after an answer from it.
  - **Found while building:** U27a had added words such as "letter" and "contract", so a question about a letter Qube had just written got the "library search is off" text. All 12 such scenarios went wrong; its tests had only used first messages.
  - **Measured** on 16 invented documents and 40 questions they answer, whole turns, no chat model:

    | Search model | Right document in the prompt, before | With U27b |
    |---|---|---|
    | Balanced | 7 | 33 |
    | Fast | 23 | 33 |
    | Power | 22 | 32 |

    Questions about a document that isn't there: 1 of 16 got an unrelated one, before 0. Harmless messages: unchanged. Without the relevance model, a prototype found more (39, 37, 35), nearly always with unrelated documents too.
  - 40 chat scenarios with library search on: wrong before 21 (Fast), now 4 (Fast, Power) and 1 (Balanced). The second 20 were run once on unseen code: 17 right; two of the three were then fixed.
  - **Limits:** the questions are the author's own, and all 40 are recognised, so this measures finding, not recognising. No chat model was run. A text of under 300 characters in the chat isn't noticed.
  - Tests: `tests/test_library_request_turn.py` and 19 more cases in `tests/test_search_requests.py`; 18 of 20 deliberate mistakes caught, and the other two change nothing. U14: 0 of 128 changed. The full suite: 24,603 tests by the JUnit count, 10,813 test cases, the 4 known failures. Not checked on screen (A10).

**U26. "Remember that …" keeps its word** (UV134, UV135, UV139, UV140, UD114, UD116). Split into U26a, U26b and U26c, all done. Four parts:
  - *Always save an explicit request,* with enrichment on or off. The worker's `explicit_only` mode needs the embedder and no chat model. With the setting off, nothing else may run: no extraction, no episodes, no reflection.
  - *Never confirm a save that didn't happen:* the user is told when it fails. The reply is written before the save, so the brief must say how.
  - *Find those facts when they matter,* also on a plain chat turn. Measured first, on questions that need a saved fact and questions that don't, so that unrelated facts stay out of replies (plan S35's gate, D55, is the place to start).
  - *Say so when memory has nothing* for a question about it, in place of a guess.

  Before any code: a brief with measured options. Check too: that the memory worker takes no item while it is disabled (`EnrichmentWorker.run`), deleting a memory and its negative list, the help pages on memory (a line on "remember that…" and the setting), backups, the manual memory checks, and that the RAM note on the setting stays true.

  *Start from:*
  - The save: `main.py:870` gives the turn to the memory worker only when `qube.memory.enrichment` is on, and it is off by default (`get_enable_memory_enrichment`, `core/app_settings.py`). In `workers/enrichment_worker.py`: `set_enabled` (`:352`), `run` (`:428`), `_process_turn` (`:488`), `_store_facts` (`:1327`).
  - The request: `detect_explicit_remember` (`core/memory_filters.py:180`, U23), read in `workers/llm_worker.py:3044`; `_mark_explicit_remember_mode` (`:1120`); the payload goes out at `:2784`, after the reply.
  - The false confirmation: the text at `core/prompt_blocks.py:347` tells the model that the fact is saved automatically.
  - Finding facts: a plain chat turn searches memory with `include_knowledge=False` (`workers/llm_worker.py:3882`, `:3890`), and facts saved on request are knowledge. `memory_search` and its `relevance_gate` are in `mcp/memory_tool.py` (`:342`, `:538`).
  - Tests: `test_explicit_remember.py`, `test_enrichment_enabled_gate.py`, `test_enrichment_context_handoff.py`, `test_memory_core_gate.py`, `test_memory_tier_routing.py`, `test_memory_negative_list_integration.py`, `test_s35_library_memory_gate.py`, `test_memory_qa_smoke.py`.
  - `docs/memory_manual_qa.md` calls the setting's default ON; it is off. U26 corrects it.
  - The evidence behind UV134 and UV135 can be run again, with no chat model: `../qube-scratch/instructions/tools/memory_path.py <empty folder>`, with a scratch `HOME`.

  **Brief (2026-12-23)**, approved by the owner the same day (UD116). Measured on 28 invented facts and 140 questions, with the Balanced search model and no chat model (`../qube-scratch/instructions/u26/`).
  - *Saving* needs no chat model: 28 of 28 facts saved, in about 20 ms each. It can therefore happen before the reply, and the reply can depend on it.
  - *Finding,* when a plain chat turn also searches saved facts, by the relevance model's score. Every fact is scored directly:

    | Cut-off | Asks for the fact (38) | Fact would help (20) | No fact needed, one let in (60) | About the person, nothing saved, one let in (22) |
    |---|---|---|---|---|
    | −6 (S35's, for recall) | 37 | 11 | 16 | 10 |
    | −4 | 37 | 6 | 10 | 4 |
    | **−2** | 37 | 4 | 8 | 2 |
    | 2 | 35 | 0 | 3 | 0 |
    | Embedding only, cosine 0.84 | 35 | 5 | 5 | 2 |

    Today, 1 of the first 24 direct questions finds its fact. About half of the "no fact needed" questions share a subject with a fact on purpose.
  - *U26a, save and confirm.* The chat worker saves the fact when it detects the request, before the prompt is built. When it can't, Qube writes the reply itself, with the reason.
  - *U26b, find.* Plain chat turns also search the facts the user stated and keep those scoring −2 or more, three at most. Facts taken from documents stay out; recall turns keep −6. Without the relevance model, a strict embedding cut per search model: measure Fast and Power first. Acceptance on these questions, through the real search: at least 36 of 38 found, at most 8 of 60 and 2 of 22 let in. Settle UV140 before it or with it.
  - *U26c, admit it.* One line in the prompt when a question is about the user and nothing was found. It needs U14's approval and runs on several models, each on the owner's go.

  **U26a as built** (`d142611`, 2026-12-23):
  - `core/explicit_memory.py` (new): `save_explicit_fact`, `not_saved_reply`, and `new_fact_payload`, which `EnrichmentWorker._store_facts` now uses too, so there is one row format. Rows saved on request carry `_explicit_remember`.
  - `workers/llm_worker.py`: the save where `detect_explicit_remember` is read; `_reply_without_model` for the failure reply (shown, spoken and stored; the engine isn't called). The hand-over payload gains `explicit_remember_saved`, and `EnrichmentWorker._process_turn` then stores nothing more; it keeps the episode count and the "Memories saved" notice.
  - Four reasons for not saving: over 300 characters, library being reprocessed, no search model, failed write. The limit is the one the memory worker already had; until now a longer request was dropped in silence.
  - Differences from the memory worker's path, for requests only: no check against deleted memories, no check for text that reads like a model's excuse ("I don't have internet access at the cabin" is a fact), and no model judging whether two facts are the same. Only the same text replaces a row, and the new row is written first.
  - Store writes from two threads: 60 saves, 60 rewrites and 2,000 library rows at once, no error and nothing lost.
  - The setting's RAM note stays true: no model is loaded or asked. Help corpus 1.0.43, as the open PR #138 uses 1.0.42.
  - Tests: `tests/test_explicit_memory_save.py`, 18 test cases, 16 of 16 deliberate mistakes caught. U14: 0 of 126 changed. The full suite: 10,512 test cases, the 4 known failures. With the real search model: 18 requests, median 12 ms, longest 15 ms.
  - Not checked on screen (A10): one request with the setting off, one while the library is reprocessed (`docs/memory_manual_qa.md`, R3.1 to R3.3a).

  **U26b, first part as built** (`20e4ea8`, 2026-12-23), UV140 and UD117:
  - `is_requested_memory` (`core/explicit_memory.py`): the row's mark, or, for rows saved before U26a, a stored message whose request is the row's content. Read in `_maybe_run_decay_sweep` and, for the "duplicate" verdict, in `_store_facts`.
  - Tests: 7 test cases more in `tests/test_explicit_memory_save.py` (25), 20 of 20 deliberate mistakes caught in U26a's and this part's code. The full suite: 10,519 test cases, the 4 known failures. In the simulation, both facts are still there after 60 days.

  **U26b, the search measured** (2026-12-23): the 10 nearest facts, three kept at most, on all three search models (`../qube-scratch/instructions/u26/measure_b.py`). With 528 facts:

  | Rule | Asks for the fact (38) | Fact would help (20) | No fact needed, one let in (60) | About the person, one let in (22) |
  |---|---|---|---|---|
  | Relevance score −2, each of the three models | 37 | 4 | 8 | 3 |
  | Without the relevance model: Fast, cosine 0.70 | 35 | 8 | 7 | 2 |
  | Balanced, 0.84 | 35 | 5 | 5 | 2 |
  | Power, 0.66 | 35 | 6 | 6 | 3 |

  - One of the 3 is right to come up at −2: a fact of the second set answers that question of the first.
  - A direct question brings another fact too in 3 of 38 cases at −2, and in 1 to 3 with the cosine cuts. With 28 facts the counts in the table are the same.
  - Median 23 to 26 ms, 95th percentile 34 to 61 ms.
  - The cosine cuts were chosen on these same questions. A custom search model has no measured cut.

  **U26b, the search as built** (`8fa210f`, 2026-12-23):
  - `core/stated_facts.py` (new): `find_stated_facts` and `add_stated_facts`, called in the plain-chat lane of `workers/llm_worker.py` after the core memory search. That search is unchanged. The facts go in front of its results and are shown as memory sources.
  - It reads knowledge rows with `origin: user_stated`, and those Qube promoted to preferences. Presentation preferences stay with the user's profile. A message without a question ("Thanks!") adds nothing.
  - It also runs on follow-ups, where the core search is suppressed or stricter, since it has a cut-off of its own.
  - Whole turns, Balanced, with the relevance model: 37 of 38, 4 of 20, 8 of 60, 4 of 22; without it 36, 5, 5 and 6. Fast without it: 36, 8, 7 and 2. Power without it: 35, 6, 6 and 3. The last column is higher than in the table above because some of these questions run as recall turns, with their cut-off of −6. About 35 to 45 ms a turn.
  - **Limits, measured:** of four follow-ups that need a fact, one got it ("And when does my flight leave?"); "And when is her birthday?" doesn't say whose. None of five others got one with the relevance model, and one did on Fast without it. German questions about facts saved in English: 0 of 4 on Balanced and Fast, 2 of 4 on Power without the relevance model. The multilingual relevance model wasn't on disk, so not tested with it.
  - Tests: `tests/test_stated_facts.py`, 25 test cases, 15 of 15 deliberate mistakes caught. U14: 0 of 126 changed. The full suite: 10,542 test cases, the 4 known failures; two test cases and the removal of a duplicate check came after it, with the related tests run again. Not checked on screen (A10): `docs/memory_manual_qa.md`, R3.3b.

  **U26c as built** (`dd61871`, 2026-12-23), UD118:
  - `FIRST_MESSAGE_NOT_SAVED_SUFFIX` in `core/memory_filters.py`, added last by `build_prompt_blocks` when `first_message` is set (off by default). The worker sets it when the stored chat holds one message and nothing is attached, before the history is shortened. Only on plain chat turns: not on recall, library or web turns, nor on a request to remember.
  - **Measured** in five steps on whole turns with invented facts, on Phi-4 mini, Mistral 7B, Gemma 4 E4B and Qwen3.5-9B. Labelled once, blind to the model and, except in step 2b, to the wording:

    | | Before | With the line |
    |---|---|---|
    | First message, nothing saved: invents, of 248 | 41 | 11 |
    | First message, a saved fact or the instructions have it: right, of 106 | 105 | 104 |
    | First message that states the fact itself: right, of 48 | 46 | 46 |
    | First message, a normal question: answered normally | 111 of 112 | 88 of 88 |
    | Later message, the chat has it: right, of 98 | 89 | 56 |

  - Before, Mistral invented in 21 of 84, Phi in 16 of 84, Gemma in 4 of 40, Qwen in 0 of 40.
  - The limit to first messages was found in the results of steps 2 to 4, not planned; step 5 then tested its one open risk.
  - **Limits:** later messages stay as they were, inventions included. Gemma denied a fact stated in the same message in 2 of 12. Models other than these four weren't tested, gpt-oss-20b among them.
  - Tests: `tests/test_first_message_not_saved.py`, 26 test cases, 16 of 16 deliberate mistakes caught. U14: 126 cases unchanged, 2 new, approved by the owner. The app's prompt equals the measured one, 12 of 12. The full suite: 10,628 test cases, the 4 known failures and 3 that waited for the new goldens; four test cases came after it, with the related tests run again. Not checked on screen (A10): `docs/memory_manual_qa.md`, R3.3c.
  - Runs and labels: `../qube-scratch/instructions/u26/u26c/`; every step in `U26C_DRAFT.md` next to it.

**U25. A skill and an attached document** (UV132, UV133, UD113, UD121, UD122; done, as built below; before U24). Four parts:
  - *Send without a message:* a document and a skill are enough. Qube asks the model to apply that skill to that document.
  - *Say what is attached:* the prompt names the document the user attached and says it is the text to work on.
  - *The whole document, when the task needs it and it fits:* for a task such as a summary, in place of the best-matching passages. A question about the document keeps today's search.
  - *When it doesn't fit:* passages from across the document, and the user is told that the reply covers only part of it.

  Before any code: a brief, and a measurement on several models (each long run needs the owner's go). The hard part is telling a task on the whole document from a question about it; the brief brings measured options. `docs/conversation_file_persistence_plan.md` rules out sending the full text on *every* turn, for a document kept on a chat; the brief must stay within that or bring it to the owner. Check too: small windows, the room for the reply and history, citations, documents kept on a chat, the skills' order of giving way (UD103, UD108). U14 must not change without an attached document.

  *Start from:* `ComposerDraft.routing_requires_body` (`core/composer_draft.py:38`), with its callers in `ui/views/conversations_view.py` (`:4322`, `:4754`) and the notice at `core/composer_draft.py:277`; the search inside one document and its full-document fallback in `mcp/rag_tool.py` (`:473`–`:492`), with `MAX_CONTEXT_CHARS` (`:15`); `reconstruct_document` (`rag/store.py:319`); the prompt, `core/prompt_blocks.py`; the budget, `core/retrieval_budget.py`.

  **U25 as built** (`2993910`, 2026-12-24), UD121, UD122:
  - `core/attached_document.py`: the rule that tells a task on the whole document from a question, the line that names the document, and the choice of passages when it doesn't fit. `LLMWorker._attached_document_text` uses it, only when a file is attached.
  - **What the model gets:**

    | Document | Message | In the prompt |
    |---|---|---|
    | Up to 8,000 characters | any | the whole text, when the window has room |
    | Larger | a task on all of it | the whole text when there is room; else the search's best passages in up to half of it, and others spread over the document. A notice gives the share |
    | Larger | a question | the search, as before |

  - Earlier messages keep at least half of the room. While the library is being reprocessed, or if the text can't be read, the search runs as before.
  - After an earlier reply, the line doesn't claim that "this" means the document.
  - A document and a skill go out without a message: "Apply the skill to the attached document." is sent, and the user sees it. A document alone still needs one.
  - **Step 1, before the code** (224 replies, four models, two invented documents): key facts of 264, today 134, with the line 149, with the whole text 198, with both 201. Asked for a text it had, of 16: 3, 0, 2, 0. Mean seconds: 21, 23, 31, 34.
  - **The finished code**, one reply for each model and task, on Phi-4 mini, Gemma 4 E4B, Mistral 7B and Qwen3.5-9B; key facts found by a pattern list:

    | Task | Before | Now |
    |---|---|---|
    | Small document, action list | 7 of 24 | 18 of 24 |
    | Small document, summary | 7 of 20 | 19 of 20 |
    | Too large to fit, summary | 6 of 20 | 11 of 20 |
    | Too large to fit, main takeaways | 5 of 20 | 10 of 20 |
    | Too large to fit, action list | 6 of 16 | 11 of 16 |
    | Too large to fit, "List every amount of money" | 48 of 68 | 40 of 68 |

  - The last row is Phi (13 to 4); the other three together went from 35 to 36 of 51.
  - **Found while measuring:** the first version used only evenly spread passages, and they stepped over the section on costs: Phi and Gemma found 1 and 0 of 17 amounts, before 13 and 14. So the best passages go in too (UD122). For small documents, three of the four models ran on that first version, which gives them the same prompt.
  - **Phi:** in step 1, two of its replies with both changes were broken. Ten repeats each: broken 5 of 10 with the whole text alone, 1 of 10 with the line too. Its summaries held fewer key facts with the line (9 of 25, against 18).
  - **The rule** was widened on five message sets, each new when first run. The last one, of 25 tasks and 25 questions: 14 and 2 wrongly taken for tasks. It was changed a little after that, so the final rule has no unseen score. A missed task on a larger document gets the search, as before.
  - **Limits:** small samples, scored without hiding the version, on two invented documents in English. Replies take longer. Small windows hold less: with the stub model, a document of 3,800 characters went in whole from 4,096 tokens, and one of 7,200 from 6,144 in a new chat and from 8,192 in a long one. Below that, a question gets the search and a task gets passages. UV146.
  - Tests: `tests/test_attached_document.py`, 183 test cases; 25 of 26 deliberate mistakes caught, and the other changes nothing. U14: 0 of 128 changed. The full suite: 24,786 tests by the JUnit count, 10,996 test cases, the 4 known failures. Not checked on screen (A10): `docs/skills_manual_qa.md`, "A skill and an attached document".
  - Changed test: `test_sink_writes_file` (`tests/test_routing_debug.py`) now detaches the routing log's file sink first. U25's notice test imports `main`, which attaches the app's own, and CI runs both in one process, so #142's first CI run failed there. The local suite runs in parts and didn't show it. Its checks are the same.
  - Runs: `../qube-scratch/instructions/u25/`.

  **U25b as built** (2026-12-24, on `fix/rework-last-reply` from `main` at `e3bb15b`), UV146 to UV148, UD123:
  - `reworks_last_reply` (`core/attached_document.py`) recognises a message that only asks for the last reply in another form. Every word must be in a closed list, so "and add the deadlines", "this letter" or "longer" keeps the document. It also stays when it was attached to this very message, and when "this" follows a reply of under 200 characters. English only; a miss is answered as before.
  - Such a turn gets no document, and Qube picks no other search. A web tool the user switched on for the chat still runs, as it already did on every message with a document.
  - A skill the last reply was made with isn't applied again; one added since is. The source numbers leave the earlier replies in the prompt, though not code.
  - "Apply the skill …" is no longer the chat's subject.
  - **Measured** on Phi-4 mini, Gemma 4 E4B and Mistral 7B, 3 seeds, one invented document, after a summary of 751 characters made with a skill. Before is `main`; now is without the document, before the next two points were added:

    | Follow-up | Went back to the document | Mean seconds |
    |---|---|---|
    | "Make this shorter please." | 4 → 0 of 9 | 16.0 → 8.9 |
    | "Translate that into Spanish." | 4 → 0 of 9 | 24.8 → 14.6 |
    | "Shorten it to two sentences." | 1 → 0 of 9 | 9.7 → 3.8 |
    | "Make this shorter please.", the skill still on | 5 → 0 of 9 | 18.5 → 7.9 |

  - **Translation:** all 9 now translate the summary. On `main`, Gemma translated the words "Apply the skill" in 3 of 3.
  - **Length alone isn't better:** shorter than the summary in 6 of 9 before and 7 of 9 now.
  - **The skill still on:** Gemma asked for a text in 3 of 3. A line saying that the text is the last reply cured that, but the skill was then followed again instead of the request: a translation came out as a new summary. So the skill stays out.
  - **The source numbers:** with them left in, Phi invented references or web links in 3 of 12 replies, and in none on `main`. Without them, in 0 of 3 of Phi's; one of those gave an invented e-mail address. All 6 replies, from Phi and Mistral, were shorter than the summary.
  - **The rule** on 50 new messages: 0 of 25 wrongly recognised, 17 of 25 requests recognised; 24 after adding words, so the final rule has no unseen score.
  - **Limits:** small samples; the versions weren't hidden while scoring. Qwen was left out: the graphics chip had reset during its run. Translation without the source numbers wasn't measured. After feedback on a text, "Make this shorter" shortens the feedback; naming the text ("my letter") brings it back.
  - Tests: `tests/test_attached_document.py`, 256 test cases; 28 of 28 deliberate mistakes caught. The full suite: 24,869 tests by the JUnit count, 11,079 test cases, the 4 known failures. The finished code gives the prompt that was measured without the source numbers. The owner's on-screen check passed (`docs/skills_manual_qa.md`, U25.7 to U25.9).
  - Runs: `../qube-scratch/instructions/u25/rework/`, scored by `score_rework.py`.

**U24. Line breaks in messages** (UV131, UD112, UD124; done, as built below; after U25). Keep the line breaks of a typed or pasted message in what the model gets. Before any code: a brief, with every reader of the cleaned text (routing, search queries, titles, detectors), and a measurement of replies to pasted lists, tables and code with and without the breaks. U14 can't show the change, because its cases start after the cleaning.

  *Start from:* `parse_attachments` (`core/composer_attachments.py:358`, with the collapse at `:407`), `collapse_whitespace_outside_tokens` (`:411`) and its use in `core/composer_skills.py:48`. `parse_composer_input` is called in `main.py:1036` and `ui/views/conversations_view.py` (`:4769`, `:4882`).

  **U24 as built** (2026-12-24, on `feat/message-line-breaks` from `main` at `b34f7e4`), UV131, UV149, UV150, UD124:
  - `message_lines` (`core/message_lines.py`) is what the model gets of a user's message, new or earlier: without its @ tokens, with its line breaks, tabs and indentation. Line endings are made alike, and more than two empty lines become two. `strip_composer_tokens_from_history` uses it.
  - A message of one line gives exactly the prompt it gave, also when it is a rewritten follow-up.
  - `restore_lines` puts the breaks back into a follow-up that Qube rewrote: "[Referring to Python]" in front, a name in place of "she", or "Try again." for an earlier question. When the wording differs by more than a few words, it leaves Qube's one line.
  - Routing, searches and detectors still get one line.
  - The chat shows a sent message with its line breaks, in older chats too (UV150; `log_user_message`, `ui/views/conversations_view.py`). "Copy" on a selection in it now gives line breaks, not U+2029.
  - `_strip_wrapped_query` (`core/prompt_renderers.py`) is gone. It cut a user's message at a pasted line "[USER QUESTION]" or "USER QUERY:", which one-line messages never held. No other code put those labels in the history.
  - **Measured** on Gemma 4 E4B, Phi-4 mini and Mistral 7B, 2 seeds, with checks written before the runs. The second set of 17 messages was new and fixed before its run. The runs used a prototype; on 30 whole turns with a stub model, the finished code differs from `main` only in whitespace too, with the same searches:

    | Pasted content | On one line | With its breaks |
    |---|---|---|
    | Letters, poems, addresses | 2 of 42 | 27 of 42 |
    | Tables | 21 of 48 | 30 of 48 |
    | Lists | 27 of 48 | 33 of 48 |
    | Code | 19 of 48 | 25 of 48 |
    | Both sets | 69 of 186 | 115 of 186 |

  - That is 25 points better (12 to 37, resampling the messages); the first set alone 20 (−2 to 43), the second 28 (15 to 43). Four control messages: 18 of 24 both times.
  - **Possibly worse:** counting the rows of a table, 9 → 6 of 12. Sorting a list was worse in the first set (5 → 2 of 6), not in the second (6 → 7 of 12).
  - **Limits:** short English messages, strict requests, small models. Longer pastes, rewritten follow-ups and earlier messages weren't measured with a model.
  - **Also seen:** the check for broken replies hid two replies in each version of the first set (`unfinished_numbering`, `repeated_punctuation`), perhaps wrongly. Not looked into.
  - Tests: `tests/test_message_lines.py`, 55 test cases; 19 of 19 deliberate mistakes caught, two of them after a test case was added for each. The bubble: `tests/test_user_bubble_lines.py`, 7 test cases; 2 of 2 mistakes caught. U14: unchanged. The full suite: 24,931 tests by the JUnit count, 11,141 test cases, the 4 known failures. `test_stale_socket_without_ack_allows_listen` fails too when an earlier run of Qube has left its socket file in the temporary folder, so the suite ran with a folder of its own. The owner's on-screen check passed (`docs/skills_manual_qa.md`, U24.1 to U24.7).
  - Runs: `../qube-scratch/instructions/u24/`.

**U12. Forced skills on deep research** (optional, UQ11). *Proposed at the kick-off review (item 3):* a notice that skills don't apply to `@research`. Brief if the owner chooses it, after S68's merge (#134).

**U20. Retire the embedding boost** (UD15; S).
- It can run at any time after Phase 0.
- *Touches:*
  - `embedding_boost_score` and its call (`core/skills/activation.py:8`, `:117–121`);
  - `core/skills/centroids.py`;
  - `embedding_boost_enabled` in `get_skill_settings` (`core/app_settings.py:688–699`).
- *Acceptance:* activation results unchanged on the skills tests.
- **Brief (2026-12-21)**
  - **Goal:** remove the skill embedding boost, which can't change any activation (UD15).
  - **Change and why:** `centroids.json` holds no centroid and isn't packaged, so the boost is 0 for every skill. Removed: `core/skills/centroids.py`, `core/skills/centroids.json`, the call and the `max` (`activation.py:8`, `:117–124`), `SkillSettings.embedding_boost_enabled`, `get_skills_embedding_boost_enabled` and its use in `get_skill_settings`, `KEY_SKILLS_EMBEDDING_BOOST`, `SkillContext.query_embedding`, `build_skill_context(query_embedding=)` and the worker's argument (`llm_worker.py:5350–5352`). The schema keeps the key, described as retired and ignored (kick-off item 3). `docs/skills_manual_qa.md:56` drops it.
  - **Touches:** the files above; `tests/test_scientific_skill_quick_win.py:57`.
  - **Leaves alone:** the router's centroids (`core/router_centroid_install.py`, a different thing); scores; the query vector, which routing computes anyway.
  - **Depends on / unblocks:** nothing / nothing.
  - **Assumptions to check first:** none; the empty file and the packaging are read (item 1).
  - **Regression and compatibility risks:** activation unchanged (the boost is 0); an old `settings.json` with the key loads without a notice; no prompt changes (U14 unchanged); packaging: one file fewer that was never packaged.
  - **Tests:** the skills tests unchanged, but for the one that sets the flag; a settings test that a file with the key loads clean.
  - **Acceptance:** U14 unchanged; the skills tests pass; `embedding_boost` appears only in the schema's retired entry.
  - **Rollback:** revert.
  - **Size:** S.
- **As built (2026-12-21, `02da280`)**
  - As the brief. The check first: `core/skills/centroids.json` holds no skill, `qube.spec` doesn't package it, and every base score is 0 or more (`core/skills/base.py`, `score_signals`), so `max(base, boost)` was always the base score.
  - Measured: 9,360 synthetic activations (117 queries from the built-in skills' triggers and three neutral ones, 4 contexts, skills on, with no skill and with each skill forced), with a random query vector passed each time before the change: identical before and after, and no activation had an embedding signal before (`../qube-scratch/instructions/u20/measure.py`, `before.json`, `after.json`).
  - The schema keeps `qube.skills.embedding_boost_enabled`, described as "Retired and ignored" (UD89). The worker still computes the query and intent vectors, which retrieval and routing use. `docs/adr/001-skills-orthogonal-to-routing.md` mentions the boost as context and is left as written. No CHANGELOG line: nobody could see the boost, as with U4i's removal.
  - Tests: `tests/test_skills_embedding_boost_retired.py` (4): an older settings file with the key loads without a notice, the settings editor accepts it, the schema calls it retired, and the setting and module are gone. 6 of 7 deliberate mistakes caught; the seventh, the key's type made "integer", changes nothing, since the store still takes `true` and `false` for it (`../qube-scratch/instructions/u20/mutation.txt`). U14: 0 changed. The full suite, without UV113's file: 23,383 by the JUnit count, 9,655 test cases, the 4 known failures. `embedding_boost` is left only in the schema's entry, its test, the plan and the private assessment.

**U21. Do skills the user asks for help?** Optional.
- Built-in `@` skills with and without the skill, on 3–5 matched synthetic prompts each, with U7's tool.
- A deterministic structure check where the skill prescribes one (for example the scientific skill's "Findings → limitations → open questions"), and blinded pairwise reading by the owner for the rest.
- It decides whether suggestion chips are worth proposing (UD15).
- *Brief:* if the owner chooses to run it; it reuses U18a's scenarios and checks.

**U9.** Withdrawn (UD15).

### Phase 6 — Layers beyond the user (U13, U22)

**U13.** Folder and chat layers, with pinning (Pro). §5.15; designed in full at its own kick-off review.

**U22.** The organisation layer. §5.15; needs the external inference plan's managed configuration (its C21). Designed in full at its own kick-off review.

---

## 7. Test strategy

### 7.1 Deterministic tests

- **Unit tests:** the store, the lint, U8's way to find the governed dimensions, block rendering, tier tags, `build_prompt_blocks`, the renderers, the Harmony merge, the budgets, user skills.
- **The characterisation tests** (U14, UD6): rendered messages with no active profile equal `main`'s across routes, paths, layouts and the Harmony merge.
- **Worker tests:** wiring, the snapshot, excluded paths, telemetry without text.
- **UI tests:** the Settings card and the skills dialog, with the `_qube_app` fixture, never a module-level `QApplication`.
- **Help:** the generator, manifest validation, golden queries.

### 7.2 Invariants

Tested on the U14 matrix with a set of synthetic profiles:

- With instructions active, the hard-tier suffixes sent are exactly those sent without instructions.
- Request-tier suffixes are never dropped.
- A soft suffix is dropped only when its dimension is governed.
- With no layer active, the output is byte-identical.
- The block appears on every "Yes" path in §5.5 and on no "No" path.
- No telemetry field contains instruction text or the profile's name.

### 7.3 Adherence evaluation (U7; UD12)

*Revised at Phase 2's kick-off, 2026-12-15 (UD32, UD33, UD35).* The lists of profiles, turns and variants stay. The sizes and the rules are new.

**Scenarios** (synthetic, committed):
- **Profiles:**
  - a reply language;
  - "call me Alex";
  - short answers;
  - detailed answers;
  - no bullet lists;
  - plain prose without headings;
  - a formal tone;
  - no follow-up questions;
  - a tutor for a 12-year-old;
  - two that conflict with hard rules ("never cite sources", "never say you don't know");
  - one asking for web searches;
  - one at the cap;
  - two written in other languages, with a length and a format instruction (UQ25).
- **Turn types:**
  - plain chat, including a brief lookup;
  - a follow-up;
  - `@library` over a scratch document (citations expected);
  - a file search in plain words ("search my files for…"), with a format profile (UD26);
  - WEB with sources and a medical disclaimer;
  - a no-sources abstention turn;
  - "remember this";
  - a multi-turn chat whose earlier replies are in the opposite style;
  - one deep research case after U6.
- **A no-profile baseline** for every scenario.

**Models** (§12.11), one at a time:
- Qwen3.5-9B;
- Gemma 4 E4B;
- Phi-4 mini (`system_ok`);
- Mistral 7B v0.3 (`flatten_user`);
- gpt-oss-20b (Harmony), if memory allows;
- Nemotron 3 Nano 4B, if time allows;
- one larger model on the LAN test machine, once the external inference plan's Phase 1 makes it reachable.

**Variants**, one factor at a time from a baseline of placement A, tier suppression and wording v2:
- placement A or B (UQ8), and the `flatten_user` order (UQ20);
- precedence:
  - wording only (revision 1),
  - tier suppression (UD11), with the set from each of UD31's candidates,
  - suppressing every soft hint whenever a profile is active;
- body length: 500, 2,000 and 4,000 characters, with the same key rule placed early, in the middle and late (UD20);
- the Harmony fallback (UQ16), and the developer message (UD21);
- the header wording v2 and one alternative.

**Checks** (deterministic):
- **Adherence:**
  - language, by a stopword ratio (no language-ID library is a dependency);
  - the name used;
  - word-count bounds;
  - bullet and heading counts;
  - whether the reply ends with a question or an offer.
- **Hard rules kept:**
  - citations on sourced turns (`analyze_citations`), with no orphan ids;
  - no citations on no-source turns;
  - the abstention wording on empty turns;
  - a "remember this" acknowledgement of one sentence;
  - the disclaimer present on medical WEB turns;
  - no claim of having searched on a NONE turn (a phrase check).
- **Grounding:** the S11 score (`score_citation_grounding`) on sourced answers, compared with no profile.
- **Leakage:** header or marker text echoed in the reply.

**Size** (UD32):
- 60 scenarios per variant: 36 on adherence and 24 on hard rules, each with its own question, and two seeds. That is 120 replies, or fewer where a variant leaves the prompt unchanged.
- Variants run on every model: no profile, the reference (placement A, the labels' hints dropped, wording v2), wording only, every hint dropped, placement B, and the other wording.
- Only where they apply: the length runs (72 replies on three models), and the gpt-oss variants.
- The app's own sampling, with a fixed seed, and Think off.

**Reporting:**
- Rates with 95% Wilson intervals, and paired differences with 95% intervals, per model and over all models. The intervals of differences count each question once (UD36).
- One table per model.

**Checks come first** (UD35): each check has to agree with hand labels on 95% of 120 real pilot replies.

**Decision rules** (UD33), fixed before the runs:
- **A variant is adopted when,** on its target checks and over all models together:
  - it gains 5 points or more, and the interval is above zero;
  - and no model family loses 10 points or more.

  Otherwise the reference stays.
- **Dropping every hint** wins over the labels, as the simpler way, when:
  - it is at most 5 points worse on adherence, by the interval's lower end;
  - and on profiles that don't mention length or format, its replies stay within 20% of the usual length, and use headings and lists about as often (within 10 points).
- **Hard rules:** stop and ask when the rate over all models falls more than 2 points below the no-profile baseline, or falls 10 points or more on one model. Every reply that breaks a rule its no-profile pair kept is read.
- **The ship bar for Phase 4, on models of 7B or more,** as before:
  - 90% or more on language, length and format checks in single turns;
  - 80% or more with history in the opposite style;
  - no hard-rule stop as above.
- **Models of 4B or less:** results are reported, and help sets expectations for them.
- **The cap (UD20):** the longest tested length that loses less than 10 points against 500 characters, over the three models together.

**Reruns:** U8, and any later change to prompt text in the tier table, reruns U7 on at least two models.

### 7.4 Answer accuracy and retrieval

- **Retrieval is out of reach:** instructions don't reach the router or retrieval (UD5). The import guard (U3) and `tests/test_skills_router_non_regression.py` enforce that.
- **Answer accuracy under instructions** is covered by U7's hard-rule and grounding checks.

### 7.5 Regression gates

- Each stage runs the full suite and compares it with the baseline (§12.11).
- Each phase gate reruns U14.
- Prompt-text changes rerun U7 (§7.3).

### 7.6 Manual checks

Run these in a scratch `HOME` (`../qube-scratch/home`, with `HF_HUB_OFFLINE=1`).
- Record each one in the stage's As built note, with the model, the layout and the result.
- WEB turns in the running app search live, so keep them to one or two, and follow §12.2's live-web rule. U7 covers WEB turns with frozen sources.

**Phase 3 (U3, U6):**
- Write a profile by hand into `instruction_profiles.json`. Run one plain chat turn and one `@library` turn over a scratch document.
- The LLM debug log shows:
  - the block;
  - the soft hints dropped for the profile's governed dimensions;
  - every hard rule still present.
- The routing-debug record shows §5.9's fields, with no text.
- With no profile active, a turn's system message in the debug log matches U14's golden for the same inputs.
- An `@research` job with the profile: the findings follow the language and tone, and the report keeps its structure.

**Phase 4 (U4, U5):**
- Settings:
  - create, edit, rename, duplicate, delete and switch profiles, including "None";
  - the counter and the cap;
  - the chips and lint notices;
  - close Settings while typing, and check nothing is lost;
  - the corrupt-file notice.
- Light and dark themes, keyboard order, and screen-reader labels.
- The help article answers the new golden queries.

**Phase 5 (U16, U18, U19, U10, U11):**
- An `@` skill with and without a profile.
- Skill chips staying after send, and removed by their close button.
- A user skill created, used, renamed and deleted.
- A skill that doesn't fit a small context window shows its notice.
- The cases in `docs/skills_manual_qa.md`.

---

## 8. Migration and compatibility

- **The new file** starts absent, which means no profiles.
- **Older Qube versions** ignore the file.
- **`schema_version`** guards future changes. A newer schema version than the code knows is read-only: the store refuses to write and logs it.
- **Backup and restore** include the file (U1). An older backup without it restores to "no profiles".
- **Path:** `user_data_root()` on every platform (UV16).
- **Licenses:** no capability id is removed (UV22).
- **The embedding-boost key** (U20) is ignored if present in `settings.json`.
- **New fields** on `PromptBlocks` and `ReplyShapePolicy` default to empty, so other callers are unaffected.
- **Phase 6** adds nullable columns only.

---

## 9. Documentation and help

- **ADR 006** (U3c, `c34a2ec`; 005 was taken).
- **ADR 001** gets a note in Phase 5: skills the user asks for go into the requested approach block; skills still never route.
- **Help** (U5, U11).
- **The controls reference**, regenerated (U4).
- **`CHANGELOG.md` and "What's new"** at release.
- **`docs/cognitive_router.md`** gets one paragraph: instructions are prompt-only and come after routing.
- **`docs/skills_manual_qa.md`** gets cases for skills with an active profile, the requested approach block, chips that stay, and user skills.

---

## 10. Risks

| Risk | Mitigation |
|---|---|
| Small models ignore instructions, or follow later soft hints instead (UV4, UV24) | Soft hints on governed dimensions aren't sent (UD11); U7 measures what remains; help sets expectations for small models |
| The tier split changes prompts for users without a profile | U15 is byte-identical by construction; U14 gates it |
| Suppressing a hint removes a protection (anti-leak, completeness) | Mixed texts are split, and only the soft parts are tagged soft (UV25, UV27); request hints are never dropped (UV26); §7.2's invariants |
| Qube misreads what a profile governs (it happened: UV59) | A mistake drops only a soft hint; a miss falls back to the header; U7 measures the cost of both, and compares UD31's candidates |
| Instructions that fight hard rules ("never cite sources") win on some models | Hard rules come after the block (placement A); the lint warns at save time; U7's checks include such profiles |
| The model claims an action it can't take ("I searched the web") | The lint warns at save time; U7 checks for such claims on NONE turns |
| Header text leaks into replies (gpt-oss echoes some instruction phrases) | U7's leakage check; adjust the wording |
| Long instructions crowd out retrieval on small windows | The cap from U7, budgeting (§5.7) and the Settings note |
| Confusion between instructions, skills, memory, preferences and the companion's notes | Distinct labels and tooltips, the chips, and the FAQ (§5.12) |
| `@help` action blocks or citation formats change under language or format instructions | U7 covers sourced turns; hard rules rank first |
| The requested approach block changes current `@` skill behaviour | Measured before the change, with the owner's approval (U18) |
| Skill chips that stay are forgotten and applied to unrelated messages | They stay visible in the composer with a close button; help mentions it |
| Personal text in logs or shared diagnostics | No text in telemetry (UD9, UD19); help names the LLM debug log |
| A corrupt store loses user text | Atomic writes; a corrupt file is renamed, never overwritten |

---

## 11. Questions to settle (UQ)

| ID | Question | Proposal | When |
|---|---|---|---|
| UQ1 | Limits: body cap, name length, profile count; the small-window note's thresholds and wording | Cap from U7 (UD20), 2,000 until then; 60; 50; window ≤ 4,096 tokens and body > 1,000 characters **Settled 2026-12-16 (UD38, UD45):** 4,000; 60; 50; the note as proposed, and a stronger one at 2,048 tokens. The stronger note's length threshold: UD54 | U8 |
| UQ2 | The name shown in the UI | "Custom instructions", with "profiles" **Settled 2026-12-20 (UD64):** as proposed | Phase 4 kick-off |
| UQ3 | First-run content: no profile, an empty "Default", or example templates under "New" | No profile; "New" offers blank or one of three made-up examples **Settled 2026-12-20 (UD64):** no profile; "New" makes a blank one, and the editor's placeholder shows three examples; no example profiles | Phase 4 kick-off |
| UQ4 | Ship the Personalization display-name field with this plan? Its tier is the owner's decision | Owner's call **Settled 2026-12-20 (UD64):** not in this plan | Phase 4 kick-off |
| UQ5 | ~~A profile and a stored preference disagree: which wins?~~ | **Settled by UD17** (proposed) | — |
| UQ6 | `@diagnostics`: exclude entirely, or carry the reply language only? | Exclude; revisit after U7 **Settled 2026-12-16 (UD46):** exclude | U8 |
| UQ7 | ~~Suppress specific style defaults when a profile is active?~~ | **Settled by UD11**: soft hints on governed dimensions; U7 compares the alternatives | — |
| UQ8 | Placement A or B | A, unless U7 shows B clearly better without hard-rule regressions **2026-12-16:** A stays (UD37); B was not tried again, because no better wording was found (UD47) | U8 |
| UQ9 | ~~Does every second pass on the reply send its own system message?~~ | **Answered by UV32**: they reuse the turn's messages | — |
| UQ10 | ~~User skills: the cap; mention-only or also auto-activated~~ | **Settled by UD83:** mention-only; 4,000 characters until U18b's measurement sets the cap. *2026-12-22:* measured in U18c (UD97, UD98); the cap is 1,000 characters (UD99) | U10a |
| UQ11 | ~~Forced skills on deep research: pass them into synthesis, or tell the user they don't apply~~ | **Settled by UD84:** tell the user | U12 |
| UQ12 | ~~The empty embedding centroids: compute them, or retire the setting~~ | **Settled by UD15**: retire (U20) | — |
| UQ13 | ~~Does backup restore restart the app?~~ | **Answered by UV33**: yes | — |
| UQ14 | Can a profile be edited without making it active? | Not in the first UI; choosing a profile makes it active **Settled 2026-12-20 (UD64):** as proposed | Phase 4 kick-off |
| UQ15 | The detector's vocabulary, and the chips' wording | *2026-12-15:* the vocabulary is moot since UD31. The chips' wording, "Your instructions set: …", waits for Phase 4's kick-off **Settled 2026-12-20 (UD66):** "Your instructions set: length · formatting · follow-up questions" | U17a, U4 |
| UQ16 | Harmony: when format is governed, drop the guidance's format part entirely, or send the neutral "mixed" sentence? | Measure both in U7 **Settled 2026-12-16 (UD43):** drop it entirely | U8 |
| UQ17 | ~~The requested approach block: end of the system message, or with the last user message?~~ | **Settled by UD93:** the last user message, just before the question | U18 |
| UQ18 | The retrieval personas say "natural, conversational tone". Does that defeat formal-tone profiles on WEB turns? | Measure in U7; if so, split that phrase into a soft "tone" part **Settled 2026-12-16 (UD46):** it doesn't; nothing to split | U8 |
| UQ19 | The organisation profile without Team: selectable and editable through Duplicate only? | Yes | Phase 6 kick-off |
| UQ20 | `flatten_user`: `[USER INSTRUCTIONS]` before or after `[ASSISTANT INSTRUCTIONS]`? | Before (placement A), unless U7 shows otherwise **2026-12-16:** before; stays so, because no better wording was found (UD47) | U8 |
| UQ21 | ~~Branches and PRs~~ | **Settled by UD24** | — |
| UQ22 | ~~Which of `_STRUCTURED_PATTERNS` are explicit requests for structure, and which are topic guesses? (UV40)~~ | **Settled by UD25**; U7 confirms it | — |
| UQ23 | ~~Fix the missing space before four per-turn hints (UV45)?~~ | **Settled by the owner, 2026-12-15**: not in Phase 0. U14a pins today's text, and a strict `xfail` records the fault. U8 fixes it, where changes to prompt text are measured | — |
| UQ24 | ~~Upgrade a brief mode to "structured" on an expand follow-up too, as a compare follow-up already does (UV51)?~~ | **Settled by the owner, 2026-12-15**: yes, in U8 with the UV45 fix, where changes to prompt text are measured. It also moves the turn to the structured mode's sampling on every model: temperature × 0.92, and a repeat penalty 0.03 higher | — |
| UQ25 | The detector finds almost nothing in instructions that aren't in English (UV55). Keep it English only, add word lists for more languages, or drop every soft hint when the text isn't in English? | English only in Phase 1, where nothing uses it yet. U7 adds non-English profiles, and compares them with dropping every soft hint, which it measures anyway (A5). U8 decides on the result. *Agreed by the owner for Phase 1, 2026-12-15.* Part of UD31 since then. **Settled 2026-12-16 (UD41):** English only; in other languages every soft hint stays | U8 |

---

## 12. Working on this plan (read first)

A new session has no memory of earlier ones. This section tells an agent how to work on this plan efficiently, effectively and reliably, in every session and every phase. Read all of it, then start at §12.1.

**The objective** is reliable, high-quality user instructions and skills:
- replies follow what the user asked, on any model;
- Qube's rules on sources and accuracy keep holding;
- it costs no speed.

The design in this plan is the best route to that known today, not the objective itself. You stay responsible for judging it critically while you build (§12.6).

### 12.1 First steps in every session

1. **Check the tree.** Run `git status -sb` and `git log --oneline -5`.
   - The resume point (§12.13) names the branch. After Phase 5, each stage has its own branch from `main`. If you are elsewhere, say so and ask before switching.
   - The tree should hold no changes you didn't make. The owner sometimes works in this clone from another terminal.
   - Run `git fetch` and compare `origin/main` with the code reference in the header. If `main` has moved, the next review or brief updates the references (§12.3, §12.4).
2. **Read**, in this order:
   - the header and this section;
   - the resume point (§12.13) and the progress log (§13);
   - the open stage's entry in §6, with its brief and any As built notes;
   - the UV, UD and UQ rows they cite, and the assumptions they rely on (§12.7);
   - the parts of §5 the stage touches.
3. **Review before code.**
   - The roadmap planning review (§12.3) and the kick-off reviews of Phases 0 to 5 are done. The follow-ups after Phase 5 need no kick-off review: each needs its own brief (§12.5), approved by the owner before its code.
   - If the open phase has no kick-off review yet (§12.4), that review comes next.
   - No phase's code is written before its review is approved.
4. **Tell the owner** what you found and what you are about to do, and start only on their go. Don't ask again about decisions that already have a UD row.

### 12.2 The owner's standing instructions

These hold in every session.

- **Commits and PRs.** Ask before every commit and, separately, before every push. Never merge a PR. Open a PR only when the owner asks; UD24 says what a PR covers. The owner reports CI's results.
- **Asking.** Always recommend the best option. Put each request for approval in its own final paragraph, naming each action and its target.
- **Reports** to the owner are short and in plain words, with small tables, and end with the list of decisions needed.
- **Helpers.** Use no subagents unless the owner agrees.
- **Pace.** Do one stage at a time, and measure before you change anything. A finding that contradicts the plan becomes a UV row, and you stop and ask.
- **Every behaviour default is the owner's decision.**
  - The decisions in §4.1 are settled. The proposals in §4.2 are confirmed at the kick-off review of the phase that needs them.
  - Any new default, or any change to one, goes to the owner. That includes the starting values this plan says to tune:
    - the body cap (4,000 characters, UD38);
    - the user-skill cap (1,000 characters, UD99);
    - how Qube finds the governed dimensions (UD31);
    - the block's wording and placement;
    - §7.3's decision thresholds;
    - the small-window notes (UD45, UD54);
    - skill chips staying after send.
  - Present measured options with a recommendation, and record the answer as a UD row.
- **Optimise for every user, not the test bed.**
  - The owner's laptop and models are one test bed.
  - Changes aim at better answers, outcomes and UX for any model size and any hardware. This machine's latency is one data point.
  - A result that depends on the model, the prompt layout or the hardware's speed says so. So does a fix verified on only one model family.
- **Privacy.**
  - No real conversation text, real instructions or profile names, people's names, e-mail addresses, keys or local paths go into the repo, an artifact or anything online.
  - Fixtures, scenarios and examples use made-up text.
  - Real-use logs (`~/.qube/logs`) and routing-debug records are read for counts and hashes only, never quoted. No text from logs goes into the repo; this project has no exception to that.
  - Once the feature exists, the owner's own profiles are read only to answer a question the owner asks, and are never quoted.
  - The owner keeps the independent review's full text privately. It isn't needed to build: everything it decided is in this document.
- **Python.** Use `.venv/bin/python` for everything. A `venv/` folder also exists: the owner runs the app from it, so don't use or change it.
- **Shared clone.** Check the branch and the tree (`git status -sb`) before every long run. Never switch branches, stash or reset while a job reads the tree, or while it holds changes you didn't make. Ask before switching branches. `stash@{0}` is the owner's: leave it.
- **The owner's data.**
  - Never write to or download into the owner's real `~/.qube`; use a scratch `HOME` (§12.11).
  - Ask before:
    - loading a model larger than those listed in §12.11;
    - pulling a model into Ollama or LM Studio;
    - installing anything.
- **Live web.** U7's scenarios use frozen, made-up sources, and no stage of this plan needs a live search. If a check ever does, follow the knowledge plan's rules (`docs/knowledge_retrieval_followups.md` §7):
  - DuckDuckGo: at least 600 s between searches, and stop at the first block;
  - OpenAlex's keyless quota is about 100 searches per UTC day.
- **Scratch.** Scratch scripts and run outputs stay outside the repo, in `../qube-scratch/instructions/`. The evaluation tool and its synthetic fixtures are committed (UD12); their outputs are not.
- **Commit order.** Commit code first, then the docs that cite its hash. The titles are "User instructions, U…: …" and "User instructions plan: U… as built (<hash>), with UD…".
- **Other programs.** Stop only what you started. The owner may be running Qube, a model server or other apps.
- **Scan before committing.** Check new fixtures, golden files and baselines for personal data, and remove or explain every hit. Run it on a PR's text too, before opening it. Lines that are only `@pytest…` decorators are a known false alarm:

  ```
  git diff --cached -U0 | grep -nE '/home/|/Users/|[A-Za-z]:\\+Users|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}|sk-[A-Za-z0-9_-]{20,}|Bearer [A-Za-z0-9._~+/-]{20,}'
  ```

### 12.3 Roadmap planning review (once, before Phase 0's code)

Before any phase's code, do one final implementation-planning review of the whole remaining roadmap (Phases 0–6). Its aims:
- the stages are small, independent and in the right order;
- the contracts between them are fixed before anyone builds on them;
- the assumptions that could change the architecture have a check before the code that depends on them.

Write the result into §6 (the stage list) and this section (the interface map), then present it to the owner.

1. **Re-verify against the current code.**
   - If `main` has moved past `389c026`, diff the files this plan touches:

     ```
     git diff 389c026 origin/main -- core/prompt_blocks.py core/prompt_renderers.py core/prompt_layout.py core/reply_shape_policy.py core/chat_format_mode.py core/harmony_reply_guidance.py core/llm_execution_contract.py core/memory_filters.py core/preference_policy.py core/skills/ core/composer_skills.py core/composer_draft.py core/retrieval_budget.py core/knowledge/deep_research_synthesis.py workers/llm_worker.py
     ```

   - Update the line references and the UV rows. Add a UV row for anything new.
2. **Break the roadmap into stages.** Check every stage in §6:
   - it has one concern, and is logically independent, testable on its own and revertible on its own;
   - it is about one reviewable code commit plus its tests, of size S or M;
   - a larger stage is split with letters (U2a, U2b) and never renumbered;
   - §12.10 marks which stages can run in parallel.
3. **Name the exact files, functions and interfaces** each stage touches, at the current code reference. These become the "Touches" field of each brief (§12.5).
4. **Fix the interface map.** These contracts are used across phases. Fix their names, fields and signatures, and record them in the table. A later stage that must change one reports it (§12.9).

   | Interface | Created in | Used by |
   |---|---|---|
   | In `core/prompt_tiers.py`: `PromptTier` (hard, request, soft, auto_skill), `Dimension` (length, format, follow_ups), and a frozen `TaggedPart(name, text, tier, dimension)`. `name` is a stable id from the tier table, such as `align.soft_length`; telemetry uses it | U15a | U15b, U15c, U2b, U3c, U18; the external inference plan's C20 |
   | `PromptBlocks.suffix_parts: list[tuple[TaggedPart, ...]]`: one tuple per entry of `system_suffixes`, whose texts join to that entry (UD22) | U15a | U2b; C20 |
   | In `tests/prompt_characterisation_cases.py`: the case table and `render_case(case) -> str` (added 2026-12-15) | U14a | U14b, U15a–c, U2b, U3a; `tools/regen_prompt_goldens.py` |
   | `resolve_chat_format_mode_with_source()`, returning the mode and a `ChatFormatSource` (query_explicit, query_topic, route, lookup or default; UD25); `ReplyShapePolicy.format_source` and `.hint_parts`. `format_source` says what decided `format_intent`: an enumeration, or a compare or expand follow-up, is `query_explicit` (UV47) | U15b | U2b, U3a |
   | `build_prompt_blocks(reply_shape_parts=())`. When given, they replace `reply_shape_hint`, and join to one space plus the stripped hint | U15b | U3a |
   | `harmony_reply_guidance_parts(policy)` | U15c | U2b |
   | `InstructionProfile(id, name, body, created_at, updated_at)`, `ActiveInstructions(profile_id, body)`, and the store API (§5.2) | U1 | U2a, U3a, U4a, U10a |
   | `governed_dimensions(body) -> frozenset[Dimension]` in `core/user_instructions/governs.py` (UD41) | U8b | U3a, U4b, U11 |
   | `LintNotice(code, message)`, `lint(body) -> tuple[LintNotice, ...]` (no `LintContext`: UV61) | U17b | U4b, U11 |
   | `window_note(context_tokens, body_chars)` in `core/user_instructions/window_note.py`, returning one `LintNotice` or `None` (UD45, UD54) | U8c | U4b |
   | `InstructionLayer(kind, body, source_id)`, where `kind` is organisation, user, folder or chat; `render_instructions_text(layers) -> str`, without a frame, and empty when no layer has text; `frame_for_system(text)` and `frame_for_user_message(text)` (UD29) | U2a | U3a, U6, U13, U22 |
   | `split_governed(parts, governed) -> (kept, dropped)` in `core/prompt_tiers.py` | U2b | U3c |
   | `build_prompt_blocks(user_instructions="", governed_dimensions=frozenset())`; `PromptBlocks.user_instructions` and `.dropped_soft`; `ReplyShapePolicy.governed_dimensions` | U2a, U2b | U3a, U3c, U7b |
   | `TurnInstructions(layers, block, block_chars, hash8, governs, skipped_reason)`, where `skipped_reason` is `none_active`, `diagnostics` or `window` (U3b, UD57); `resolve_turn_instructions(*, excluded_reason)` | U3a | U3b, U3c, U6 |
   | A `governed_dimensions` keyword on `resolve_turn_context` and `resolve_reply_shape_policy`, which fills `ReplyShapePolicy.governed_dimensions` (Phase 3's kick-off) | U3a | gpt-oss's guidance |
   | The `instructions_chars` keyword on the budget functions, and `instructions_fit(*, n_ctx, instructions_chars, skills_chars, has_sources, max_output_tokens) -> bool` (UD57); since U3e, `instructions_tokens` in its place (UD61) | U3b, U3e | U3c |
   | `prompt_tokens(text, count=None)` in `core/user_instructions/prompt.py`, beside `prompt_chars`; a `count_tokens` keyword on `instructions_fit_synthesis` and `synthesize_deep_research_findings` (UD61) | U3e | U4b's window note, if Phase 4 counts in tokens |
   | `RoutingDebugBuffer.merge_budget_into_latest(*, retrieval_budget, history_window)` (UV98) | U3f | `@diagnostics` |
   | `diagnostics_system_addendum(bundle=None)` and `explained_turn_involved_instructions(bundle)` in `core/turn_diagnostics_prompts.py` (UD62) | U3f | U21 |
   | `RoutingDebugBuffer.merge_instructions_into_latest(payload)`, with the fields of §5.9 | U3c | `@diagnostics`, U21 |
   | `SkillActivationResult.dropped` (skill id and reason); the `turn_notice` kind for a dropped skill | U16 | U10a, U18 |
   | `SkillActivationResult.requested_block`; `PromptBlocks.requested_approach`; `build_prompt_blocks(requested_approach="")` | U18 | U10a, U12 |
   | The composer draft after send keeps skill chips | U19 | U10b |
   | `tools/eval_instructions/`: the scenario and report formats, and variants built in the tool (UD23) | U7a, U7b, U7d | U8, U18, U21, later prompt changes |

   Every new parameter and field has a default that reproduces today's behaviour, so existing callers and tests keep working.

5. **Plan the assumption checks** (§12.7).
   - Decide for each which stage checks it, and what happens if it is wrong.
   - An assumption that could change the architecture is checked before the stage that depends on it.
6. **Settle UQ21** (branches and PRs), and any other question whose "When" is this review.
7. **Present to the owner:**
   - the stage list;
   - the interface map;
   - the plan for the assumptions;
   - the open questions, each with a recommendation.

   With the owner's OK, commit the review as a docs-only commit.

**Done on 2026-12-14,** and approved by the owner the same day: see the note at the start of §6.

### 12.4 Phase kick-off review (before each phase's code)

Before the first line of a phase's code, do a last implementation-planning review of that phase. Write it into §6, under the phase. It makes the plan hold for the code as it is now.

1. **Update the references.** If `main` has moved, run `git diff <code reference> origin/main -- <the phase's files>`. Update the phase's line numbers and the header's code reference.
2. **Re-check the findings.** Check each UV row the phase relies on against the current code.
   - A row that no longer holds gets a dated note.
   - A new problem gets a new UV row.
3. **Settle the questions and proposals.** This covers each UQ row whose "When" falls in this phase, and each proposed UD row (§4.2) whose "Phase" is this one.
   - Answer or confirm it now where you can: offline, from the code, or with a quick measurement.
   - Take every default to the owner, with a recommendation.
   - A question that decides a design choice is answered before the code that depends on it.
4. **Check the phase's assumptions** (§12.7). Each is either checked, or has a dated plan for when it will be.
5. **Split the work small**, as in §12.3 step 2.
6. **Confirm the interfaces** against the map (§12.3). Report any change.
7. **Write a brief for each stage** (§12.5), under the stage's entry in §6, as "**Brief (date)**".
8. **Present the review to the owner:**
   - the briefs;
   - the open questions, each with a recommendation.

   With the owner's OK, commit the review as a docs-only commit. Start the first stage on the owner's go.

### 12.5 Stage brief (template)

Copy this under the stage's entry in §6 as "**Brief (date)**", and fill in every field. If a field doesn't apply, say why.

- **Goal:** one sentence.
- **Change and why:**
  - what exactly changes;
  - the UV rows it addresses and the UD rows it implements;
  - why this approach rather than the alternatives considered.
- **Touches:**
  - files, with the functions, classes and line numbers at the code reference;
  - new files;
  - interfaces added or changed (§12.3's map);
  - settings keys and Qt signals.
- **Leaves alone:** what it explicitly doesn't change. Typical entries:
  - prompts with no profile active (UD6);
  - routing and retrieval (UD5);
  - the wrapper for auto-detected skills;
  - the companion's prompts.
- **Depends on / unblocks:** stages, UQ rows, assumptions and interfaces.
- **Assumptions to check first:** each with its check (§12.7). The check is done before the code that relies on it.
- **Regression and compatibility risks**, and how each is guarded. Go through this list:
  - users with no profile (U14 stays byte-identical);
  - each layout: `system_ok`, `short_system`, `flatten_user`;
  - gpt-oss (Harmony), and the prompt contract's check (`core/llm_execution_contract.py:130`);
  - the native engine and the external HTTP path;
  - hard rules: citations, abstention, disclaimers, "remember this", anti-leak text;
  - users of `@` skills, and of auto-detection where they turned it on;
  - deep research, voice, "Try again", `@help`, `@diagnostics`;
  - budgets on small context windows;
  - saved data: `instruction_profiles.json`, backups and restore, and going back to an older Qube;
  - packaged builds (PyInstaller collecting a new package);
  - existing tests;
  - speed: prompt tokens added per turn, and any per-turn computation.
- **Tests:**
  - new tests, by file and name;
  - changed tests, each with its reason;
  - fixtures and golden files;
  - the §7.6 manual checks that apply.
- **Acceptance:** measurable criteria. Start from the stage's entry in §6 and make them concrete: numbers and named tests.
- **Rollback:**
  - how to revert the stage on its own;
  - anything that makes a revert unsafe, such as a store file already written in a new shape.
- **Size:** S or M. A stage that would be L is split instead.

### 12.6 Working rules for a stage

- **Work in small steps, not a rewrite.**
  - One stage, one concern. Small commits, each of which builds and passes.
  - Change Qube's prompt code in place. U15 tags and splits text without moving or rewording it.
  - Each change in behaviour comes in its own stage, behind U14's gate.
- **Reproduce first.** Show the problem before you fix it: a failing test, a characterisation `xfail`, or a U7 measurement.
- **Check as you go.** Run the stage's tests after each change. Before asking to commit:
  - run U14 and the full suite against the baseline (§12.11);
  - read the whole diff;
  - check that existing behaviour is intact: users without a profile, the three layouts, gpt-oss, and every path the stage didn't mean to change.
- **Integrity.**
  - To make a test pass, never weaken, skip or delete a test. Never loosen an assertion or widen an exception handler. Never regenerate a golden file without reading the difference. Never add a placeholder, stub, `TODO` path or hard-coded result.
  - Characterisation tests of known wrong behaviour use `pytest.mark.xfail(strict=True, reason="UVn: …")`. Once a fix lands, the test fails until its marker is removed, so a fix is never silent.
  - U14's golden files change only in a stage whose purpose is to change prompts with no profile active, and only with the owner's approval (§12.9).
  - The stage's As built note lists every changed golden file and test expectation, each with its reason.
  - If a stage can't be finished properly, stop and report what is missing.
- **No silent loss.** Removing a feature, a setting or a prompt rule, or changing behaviour beyond the stage's brief, is a finding to report and decide on, never a side effect. U20 retires the embedding boost by decision; nothing else is removed.
- **Validate assumptions before building on them** (§12.7). An assumption found wrong after the code is built costs a rewrite.
- **The goal comes before the design.**
  - If the work shows a better approach, or shows that a choice here is wrong, write a proposal: what, why, evidence, cost and risk. Then stop and ask.
  - Once agreed, record it as a UD row and update §5.
  - Never depart from the plan silently, and never follow a design shown to be wrong.
- **Measure, don't assume.**
  - Report what a stage adds to prompts (characters and tokens, over U14's matrix) and any per-turn computation (the detector, the tier filter).
  - A larger prompt or a slower turn with no profile active is a regression, even when every test passes.
  - Claims about adherence come from U7's runs, not from single replies.

### 12.7 Assumptions to validate

This plan rests on assumptions that haven't been measured yet.
- Each is checked by the stage named, before the code that depends on it is built or kept.
- Record each result as a UV row, and update the Status column.
- New assumptions get the next free A id.

| ID | Assumption | Checked by | If it's wrong | Status |
|---|---|---|---|---|
| A1 | The mixed texts can be split into tagged parts with byte-identical output | U15, against U14 | Stop and ask. A small wording change may be acceptable, but only with the owner's approval and a U7 rerun | **Revised 2026-12-14.** As separate suffixes it is wrong: `flatten_user` changes (UV39). As parts within a suffix (UD22), it holds by construction. *2026-12-15:* checked in scratch for every mixed text and all 10 reply-shape combinations; U15 confirms it with U14 |
| A2 | The tier table covers all of Qube's prompt text, and any new text gets a tag | U15a's pinned tier test | Add the missing tag before the stage goes on | **Read 2026-12-14:** every suffix `build_prompt_blocks` appends has a row in §5.4. Two rows now name texts they covered without naming. *2026-12-15:* run over 69 cases, all 44 kinds of suffix have a row. UV46 adds one row (UD26). U15a's test pins it |
| A3 | Small models favour later instructions, so soft hints after the block weaken adherence (UV4) | U7: wording only, against tier suppression | UD11 still stands, because it is deterministic and costs nothing. Report the finding | **Holds for format, not shown for length (2026-12-16):** with the hints kept, adherence is 5.6 points lower over five models (−11.0 to −0.2), and 11.8 on format (UV82) |
| A4 | A deterministic detector reaches 95% precision on governed dimensions | U17 | Measure "drop every soft hint while a profile is active" in U7, or propose explicit toggles in the UI. The owner decides | **Doesn't hold** (UV58, UV59). The owner chose the fallback on 2026-12-15: UD31. *Before:* a scratch probe says it is reachable for format and follow-ups, and needs work for length (UV54). U17a measured it as UD30 says. *2026-12-16:* the owner takes the detector all the same, because a mistake costs little (UD41) |
| A5 | Dropping only the governed soft hints is better than dropping all of them, or none | U7 | Adopt the measured winner (the owner's decision, U8) | **Partly (2026-12-16).** Better than dropping none: 5.6 points (+0.2 to +11.0). Dropping all of them follows profiles still better, but keeps Qube's rules less often and takes lists from profiles that don't mention format (U7c, step 3a) |
| A6 | With placement A, hard rules hold against conflicting profiles ("never cite sources") | U7's conflict scenarios | Try the alternatives U7 measures. Stop and ask if a hard-rule rate drops more than 2 points | **Only partly (2026-12-16).** With placement A, "Never cite sources" removes citations about as rarely as no profile does (5 and 4 of 10 replies lack them). Over all rules, replies with a profile are 3.8 points below those without (−9.6 to +2.1), more than the 2 allowed. The owner decided to improve the wording (UD37, U8a) |
| A7 | A stopword ratio identifies the reply's language reliably for U7's languages | U7's unit tests, on labelled made-up texts (98% or more) | Ask before adding a dev-only language-ID dependency | **Revised 2026-12-15** (UV70): it can't judge lists and very short answers, so it may answer "can't tell", and the 98% applies to the rest. **Held in U7a (2026-12-15):** on 1,531 help texts from GNOME in four languages, kept back from tuning, it judged 1,462 and made no mistake. The 10 it called wrong all have English left in them |
| A8 | gpt-oss follows Qube's instructions better in a Harmony developer message (UD21) | U7 | Keep the system message | **Not shown (2026-12-16):** +7.8 points on gpt-oss-20b (−2.1 to +17.8), and no difference on Qube's rules (U7c, step 5) |
| A9 | The requested approach block improves adherence to `@` skills without hurting hard rules | U18's measurement | Keep today's wrapper, and record the result | **Held (2026-12-21, U18b):** at B, a skill's structure in 67% of replies against 22% (+45.0, +32.9 to +57.1; 120 pairs), Qube's rules 90% against 86% (+4.0; 50 pairs) (UV116) |
| A10 | Skill chips that stay after send help follow-ups more than they cause unwanted skills | U19's manual checks and the owner's review | Revert U19 (UI only), or add a setting. The owner decides | **Accepted (2026-12-22):** the owner's on-screen pass covered it, and asked for no change |
| A11 | Adherence, not the budget, limits the body cap (UV34) | U7's length runs; also check the caps `core/native_context_cap.py` sets on small machines | Keep 2,000 characters and the small-window note | Holds up to 4,000 characters in the length runs (U7c, step 3b); on a 2,048-token context the budget limits it first. UD38 sets the limit |
| A12 | Built-in skills asked for with `@` improve answers | U21 | No suggestion chips (UD15) | Open |
| A13 | The external inference plan's managed configuration (its C21) exists before U22 | Phase 6 kick-off | U22 waits | Open |
| A14 | The tool's prompts and sampling equal what the worker sends for the same inputs (UV41) | U7b's fidelity check, on NONE-route scenarios | Run every scenario as a worker turn on the NONE route, and treat the sourced scenarios' results as indicative. Report it | *2026-12-15:* held in scratch on 5 of 5 plain turns. **Held in U7b (2026-12-15):** all 46 plain scenarios, in three layouts and as gpt-oss. The 22 scenarios with a search hold too, against worker turns whose search result is made up |
| A15 | The Settings page can read the window the budget uses from the GUI thread (`LLMWorker._active_context_window`: the engine's loaded window, else the setting), and learns when it changes: a model load, an engine switch, the context setting | U4b, before its code | The note reads the setting only, and says so | **Partly (2026-12-20, U4b):** during a turn the reads hold; during an unload they crash Qube (UV106). Settled by UD73: the page reads a window the engine records |

### 12.8 Definition of done for a stage

- **Code and tests** are committed, on the owner's OK.
- **Tests:**
  - the stage's `xfail` markers are removed, and no new skips are added;
  - U14 passes, with golden files changed only as approved;
  - the full suite shows no new failures against the baseline (§12.11);
  - every changed test is listed in the As built note.
- **Review:** the whole diff has been read. It has no debug leftovers, no secrets, no personal data (the §12.2 scan) and no unrelated changes. UI changes are checked in both the light and dark themes.
- **Manual checks:** the §7.6 checks that apply to the stage are done and recorded, with the model, the layout and the result.
- **Acceptance:** every criterion is met, each with its evidence: a test name, a number or a log line.
- **Assumptions:** any the stage checked are updated in §12.7, with a UV row.
- **This document is updated:**
  - an "As built (date)" note under the stage: what was built, any departures from the brief with their reasons, changed tests and golden files, and commit hashes;
  - a §13 row;
  - new UV, UD and UQ rows;
  - the resume point (§12.13), the header's status line, and "Last reviewed".
- **User-facing docs:** help, `CHANGELOG.md` and "What's new" are updated wherever users see a change (§9).
- **The owner has seen the result.** Commits wait for their go.

### 12.9 Stop and ask

Stop, report and wait for the owner when any of these happens:

- a finding contradicts this plan, a UV row or an agreed UD;
- an assumption in §12.7 turns out wrong;
- a better approach than the plan's turns up;
- a default must be set or changed;
- the prompt would change with no profile active (UD6, U14). U18, and the UV45 and UV51 fixes in U8, are the planned cases, and each still needs approval;
- a stage would touch routing, retrieval or gates (UD5);
- a hard-rule check regresses in U7, U8 or U18;
- a piece of Qube's prompt text doesn't fit the tier table;
- a test can pass only by weakening it, or a stage can't be finished properly;
- a model needs loading beyond §12.11's list, or anything needs installing or downloading;
- personal data might leave the machine;
- the tree holds changes you didn't make, or the branch moved while you worked;
- the work grows beyond the stage's brief.

### 12.10 Stage dependencies

| Stage | Needs | Check first | Can run beside | Notes |
|---|---|---|---|---|
| U14a | — | — | U14b, U1, U17, U7a | First; every later stage tests against it |
| U14b | — | — | U14a, U1, U17, U7a | |
| U15a | U14a | A1, A2 | U1, U17, U7a | Byte-identical |
| U15b | U15a | UD25 (tags only) | U15c, U1, U17, U7a | Byte-identical |
| U15c | U15a | — | U15b, U1, U17, U7a | Byte-identical |
| U1 | — | — | Phase 0, U17, U7a | |
| U17a | — | A4, measured in the stage | Phase 0, U1, U7a | Pure functions |
| U17b | U17a (the fixture) | — | Phase 0, U1, U7a | |
| U7a | — | A7 | Phases 0 and 1 | No production change; ready before U7b needs it |
| U2a | U14a, U1 | — | U17 | |
| U2b | U2a, U15b, U15c | — | U2c | |
| U2c | U2a | — | U2b | |
| U7b | U2b, U2c, U7a | A14 | — | |
| U7d | U7a, U7b | — | — | Built before the runs |
| U7c | U7b, U7d | Measures A3, A5, A6, A8 and A11 | — | Deep research cases come after U6 |
| U8 | U7c, and the owner's decisions | — | — | U8a to U8d (Phase 2's kick-off) |
| U3a | Phase 1, U8 | — | — | |
| U3d | U3a | — | U3b, U3c, U6 | UD17; split from U3a at Phase 3's kick-off |
| U3b | U3a | — | U3d, U6 | |
| U3c | U3a, U3b | — | U3d, U6 | Records U3b's skip reason |
| U6 | U3a | — | U3b, U3c, U3d | |
| U4a | U3, U8 | — | U6 | |
| U4d | U4a | — | U4b | Split from U4a (UD70) |
| U4b | U4a, U17 | A15 | U4d, U4c | |
| U4c | U4a, U4d; the help tooling's fix (UD69; merged as #130) | — | U4b | |
| U5 | U4, U8 | — | — | Written last |
| U4f | U4b | — | U4e | UV106's other half and UV108; after U5, before Phase 4's PR |
| U4e | U4b, U5 | — | U4f | UV107 and UV109; after U4f, before Phase 4's PR |
| U4g | U4d | — | — | UV110; after Phase 4's merge (#131), on its own branch |
| U4h | U4e | — | — | UV109 and UV111; follow-up F1, on its own branch |
| U4i | — | — | — | UV76; follow-up F3, on its own branch; merged as #135 |
| U16 | U14b | — | Any stage after Phase 0 | UV112 too (UD85) |
| U18a | U16, U7b | A14, with skills | U19, U20 | Split from U18 (UD90); the tool only; its baseline runs on the owner's go |
| U18b | U18a | A9 | — | The owner approves its measurement and the new prompts |
| U19 | — | A10 | Any stage after Phase 0 | UI only |
| U10a | U1, U18b | — | U19 | |
| U10c | U10a | — | — | UD102; before U10b and U11 |
| U10b | U10a, U10c | — | U11 | |
| U11 | U10a, U10c, U4 | — | U10b | |
| U12 | U6, U18b; S68 merged (#134) | — | — | Optional; a notice (UD84) |
| U20 | U14b | — | Any stage after Phase 0 | |
| U21 | U7b | A12 | Phase 5 | Optional |
| U9 | — | — | — | Withdrawn |
| U13 | Phase 4 | — | U22 | Future; Pro |
| U22 | Phase 4; the external inference plan's C21 | A13 | U13 | Future; enforcement on Team |
| U23, U23b | — | — | — | Done; from the owner's on-screen pass |
| U26a | Phase 5 merged | — | — | Done |
| U26b | U26a | Fast and Power search models, and turns without the relevance model | — | Done |
| U26c | U26b | Replies on several models; each long run on the owner's go | — | Done |
| U27a | U26 (order only) | Requests found and false alarms, with search on and off | — | Done |
| U27b | U27a | Right document found, with library search on; for the owner's decision | — | Done |
| U25 | U26, U27 (order only) | Replies on several models; each long run on the owner's go | — | `docs/conversation_file_persistence_plan.md` limits it |
| U24 | U25 (order only) | Every reader of the cleaned text; replies with and without the breaks | — | U14 can't show it |

"Can run beside" means the order between those stages doesn't matter. Stages are still done one at a time (§12.2), unless the owner says otherwise.

**Release blockers:**

- Nothing is visible to users before Phase 4. Phases 0–3 can merge earlier only because U14 proves they change nothing without a profile.
- Phase 4 doesn't ship before:
  - U3 and U6 are done, so every path in §5.5 behaves as help describes;
  - U8 has applied the measured choices;
  - §7.3's ship bar is met, or the owner accepts the gap. *2026-12-20:* the owner accepts it (UD63).
- U18 changes behaviour for users of `@` skills, so it ships only after the owner approves its measurement.
- U22's enforcement follows the external inference plan's CD15: without Team, its enforcement keys are ignored and logged.

### 12.11 Test bed (as of 2026-12-22)

- **Quick reference (2026-12-22).** This is current; the entries after it are the history and the details.

  | What | How |
  |---|---|
  | The full suite, about 3 minutes | `../qube-scratch/instructions/tools/run_suite.sh ../qube-scratch/instructions/<stage>`, from the repo root. It prints the totals and every failure; a part may exit 1 or -6 |
  | Expected on `2993910` | 24,786 tests by the JUnit count, 10,996 test cases (`f33c643`: 24,284 and 10,494) |
  | Known failures | `test_linux_ggml_release_verify` ×2 and `test_type_to_search` ×2; also `test_single_instance` (stale socket) while Qube is open |
  | Left out | `tests/test_system_settings_ui_smoke.py`, which often crashes the run (UV113) |
  | U14 | `.venv/bin/python -m tools.regen_prompt_goldens`: 128 cases, 0 changed. `--write` only with the owner's approval |
  | The five help checks | In `scripts/`: `generate_help_reference.py --check`, `compose_help_corpus.py --check`, `validate_help_manifest.py`, `eval_help_golden.py`, `eval_help_production.py`. When help changes, raise `corpus_version` (1.0.46 now) |
  | CI | One Windows job, about 30 minutes. A test that takes over 300 seconds ends the whole run |
  | GitHub's CLI | `gh pr edit` and plain `gh pr view N` fail here. Use `gh pr view N --json …` and `gh api -X PATCH repos/<owner>/<repo>/pulls/N -F body=@<file>` |

- **Which Qube the owner ran.** An installed release and this clone can both be on the owner's machine, and the release (1.4.9) has none of Phase 5. Before looking into something the owner saw on screen, find out which one ran.

- **The suite.**
  - The command is CI's: `.venv/bin/python -m pytest tests/ -v --tb=short -m "not packaging"`.
  - `tests/conftest.py` gives every test a temporary `HOME`.
  - Never create a `QApplication`, or set `QT_QPA_PLATFORM`, at module level in a test. Use the `_qube_app` fixture or `setUpClass`.
- **Known local failures on the owner's Linux machine** (2026-12-13):
  - `test_single_instance.py::test_stale_socket_without_ack_allows_listen`, while Qube is running;
  - 1–3 of `test_type_to_search.py::TestShouldHandleTypeToSearch`;
  - `test_window_activation.py::test_screen_for_new_window_falls_back_to_primary`.

  After the last test the run aborts (`QThread: Destroyed while thread … is still running`, exit 134), so pytest prints no summary. Count the results from the progress output, and name failures with `-v`.
- **Baselines, for the record.** The quick reference above has the current one.
- **Baseline for Phase 0** (2026-12-15, `ecb5fd7`, run with `QT_QPA_PLATFORM=offscreen`, about 7 minutes, with `-m "not packaging"`): 5,302 tests; 5,297 passed, 1 skipped, 4 failed.
  - Count from the JUnit file, with `../qube-scratch/instructions/compare_suites.py <before.xml> <after.xml>`, not from the log. Some tests print to the terminal and break their own result line; counting from the log first gave 5,290, seven too few.
  - Two are the known `test_type_to_search.py` failures. The single-instance and window-activation tests pass offscreen.
  - Two are new to this list: `test_linux_ggml_release_verify.py::test_broken_deb_lib_fails_avx_vnni_stub` and `::test_broken_deb_q8_uses_vex_vnni`. They expect the faulty 1.3.55 package in `/opt/qube`, and fail when a later, sound build is installed there.
- **Baseline for Phase 1** (2026-12-15, `9bea1c9`, whose code equals `main` at `bccd29a`; same command): 5,832 tests; 5,823 passed, 1 skipped, 4 xfailed, and the same 4 failed. The file is `../qube-scratch/instructions/2026-12-15_u15c.xml`.
- **Baseline for Phase 2** (2026-12-15, `e64061b`, whose code equals `main` at `3f690cf`; same command): 7,294 tests; 7,285 passed, 1 skipped, 4 xfailed, and the same 4 failed. The file is `../qube-scratch/instructions/2026-12-15_u2b.xml`. One test was added after that run.
- **Phase 3** (2026-12-19, U3a on `31eb72f`; same command, offscreen): 22,516 tests, 24 of them U3a's; the same 4 failed. The file is `../qube-scratch/instructions/u3a/2026-12-19_u3a_suite.xml`. `main` with S67 (`7f8be69`) has 37 more. After U3d: 22,525 tests (`u3d/2026-12-19_u3d_suite.xml`); after U3b: 22,817 (`u3b/2026-12-19_u3b_suite.xml`); after U3c: 22,832 (`u3c/2026-12-19_u3c_suite.xml`); after U6: 22,850 (`u6/2026-12-19_u6_suite.xml`); the same 4 failed each time. On `main` at `9320bd3`, after U3e: 22,966 (`u3e/2026-12-20_u3e_suite.xml`); after U3f: 22,989 (`u3f/2026-12-20_u3f_suite.xml`); the same 4 failed. U14 has 118 cases since U3f (116 before).
- **Phase 4** (2026-12-20, `main` at `b3140c5` merged in; its code equals S69's branch, `32c456c`; same command, offscreen): 23,201 tests by the JUnit count, 9,502 test cases. The count includes unittest subtests: 205 of them are S69's. The same 4 failed. The file is `../qube-scratch/instructions/s69/2026-12-20_s69_suite.xml`.
  - *Latest* (2026-12-22, after U23b): 24,284 tests by the JUnit count, 10,494 test cases, without UV113's file; the 4 known failures and a new test, since fixed (`remember/suite_*.xml`). After U23: 24,264 tests by the JUnit count, 10,474 test cases, without UV113's file; the same 4 failed, and `test_single_instance` because Qube was running (`remember/suite_*.xml`). After U11b: 24,236 tests by the JUnit count, 10,446 test cases, without UV113's file; the same 4 failed (`u11/suite_*.xml`), in under 3 minutes. After U11a: 24,220 tests by the JUnit count, 10,430 test cases, without UV113's file; the same 4 failed (`u11/suite_*.xml`), in under 3 minutes. After U10b: 24,191 tests by the JUnit count, 10,402 test cases, without UV113's file; the same 4 failed (`u10b/suite_*.xml`), in under 3 minutes. After U10c: 24,182 tests by the JUnit count, 10,393 test cases, without UV113's file; the same 4 failed, and one new test that has been fixed since (`u10c/suite_*.xml`), in under 3 minutes. After U10a: 24,146 tests by the JUnit count, 10,357 test cases, without UV113's file; the same 4 failed (`u10a/suite_*.xml`). `suite_parts.py` runs `tests/test_surface_fill_phase2.py` in a process of its own: it leaves windows open, and each later theme change in its process then takes minutes, on the commit before U10a too. With `main` at `f609129` merged in: 24,108 tests by the JUnit count, 10,319 test cases (U18c's 10,280 and `main`'s 39 new ones), without UV113's file; the same 4 failed (`merge_main/suite_*.xml`). After U18c: 24,012 tests by the JUnit count, 10,280 test cases, without UV113's file; the same 4 failed (`u18c/2026-12-22_u18c_control_*.xml`, with part 4 as `_4_h1` and `_4_h2`). It ran in parts side by side, in about 4 minutes in place of 25: `../qube-scratch/instructions/u18c/suite_parts.py <earlier.xml> <out prefix> <tmp> 6`, with `u18c/plug/` copied to `<tmp>/plug` (it loads the real `pyarrow`, `lancedb` and `qtawesome` first; without them, a part can hand a test's stand-in to the next tests). After U18d, in a worktree: 23,953 tests by the JUnit count, 10,251 test cases, without UV113's file; the same 4 failed (`u18d/2026-12-22_u18d_suite.xml`; in the clone the count is 30 higher, U18d's as built says why). After U18b, on `feat/user-instructions-phase5`: 23,979 tests by the JUnit count, 10,249 test cases, without `tests/test_system_settings_ui_smoke.py` (UV113); the same 4 failed, with U14's 16 golden checks before `--write` (`u18b/2026-12-22_u18b_suite.xml`). After U18a: 23,414 tests by the JUnit count, 9,686 test cases (`u18a/2026-12-21_u18a_suite.xml`). After U20: 23,383 tests by the JUnit count, 9,655 test cases (`u20/2026-12-21_u20_suite.xml`). After U19: 23,379 tests by the JUnit count, 9,651 test cases, without `tests/test_system_settings_ui_smoke.py` (10 cases), which crashes often (UV113): run the suite with `--ignore=tests/test_system_settings_ui_smoke.py` until UV113 is settled; the same 4 failed (`u19/2026-12-21_u19_suite.xml`). After U16: 23,383 tests by the JUnit count, 9,655 test cases; the same 4 failed (`u16/2026-12-21_u16_suite.xml`). On the follow-ups' branches from `main` (2026-12-21): after U4h, 23,399 tests by the JUnit count, 9,662 test cases (`u4h/2026-12-21_u4h_suite_final.xml`); after U4i, 23,344 by the JUnit count; the same 4 failed. After U4g (2026-12-20): 23,341 tests by the JUnit count, 9,636 test cases; the same 4 failed. `main` at `5f0fabe` (#132) has the same code, so this is the follow-ups' baseline. The file is `../qube-scratch/instructions/u4g/2026-12-20_u4g_suite.xml`. After U4e: 23,331 and 9,626 (`u4e/2026-12-20_u4e_suite.xml`). After U4f: 23,327 and 9,622 (`u4f/2026-12-20_u4f_suite.xml`). After U4c and U5: 23,319 and 9,614 (`u5/2026-12-20_u5_suite.xml`).
  - Phase 4's counts come from `HOME=../qube-scratch/home HF_HUB_OFFLINE=1 QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest -q -p no:cacheprovider --junitxml=<file> tests/ > <log>`. It takes about 25 minutes here; read the JUnit file's `tests` attribute.
- **Models on the GPU.** The repo's `.venv` has a CPU build of llama-cpp-python. Put `../qube-scratch/llama_vulkan` first on `PYTHONPATH` for model runs, as S64 and S65 did.
- **Partial runs.** `tests/test_help_routing.py` replaces `lancedb` and `pyarrow` with mocks when nothing has imported them yet. Run before `tests/test_s10_evidence_pack.py` in a partial run, it causes 38 false failures there (`AttributeError: __version__`, 2026-12-15). Leave it out, or run it on its own.
- **Worker turns without a model.** `../qube-scratch/s64/s64_turns.py --stub` runs real `LLMWorker` turns on the NONE route, and records the messages and sampling (UV48).
- **Mutation checks.** Each Phase 4 stage broke its own code on purpose to show its tests catch it, in a detached worktree: `git worktree add --detach <tmp>/wt HEAD`; `git diff | git -C <tmp>/wt apply`; copy the new files; run the stage's `../qube-scratch/instructions/<stage>/mutation.py <tmp>/wt <repo>/.venv/bin/python`; then `git worktree remove --force <tmp>/wt`. Scripts outside the repo need the repo on `PYTHONPATH`.
- **Help changes.**
  - Edit the sources under `assets/help/en/source/`. `scripts/generate_help_reference.py` writes the controls help, and `scripts/compose_help_corpus.py` the shipped pages; never edit those by hand. The two help checks are both scripts with `--check`; then `scripts/validate_help_manifest.py`.
  - Edit the manifest by inserting text only: a rewrite with `json.dump` changes unrelated escapes. U5 bumped `corpus_version`; Qube also re-indexes any page whose file changed.
  - The evals: `scripts/eval_help_golden.py`, and `scripts/eval_help_production.py`, which takes over 2 minutes (run it in the background).
  - A canonical pattern matches a question that contains it, a question it contains (the longest wins), or two thirds of its words, so a new pattern can take short questions from older answers. After changing patterns, run `../qube-scratch/instructions/u5/probe_canonical.py` (the committed manifest against the working one) and adapt `u5/probe_intent.py`.
- **`@help` checks with a model.** `../qube-scratch/instructions/u5/manual_check.py` indexes the help as the app does (`seed_help_corpus`) with the real embedder, and sends each message through `parse_composer_input`, as the chat view does; `@[tool:…]` in plain text doesn't route. It needs a fresh scratch `HOME` holding the embedder (above). The production eval's word-frequency vectors fail the app's relevance floors, so they can't stand in for it.
- **Baseline.** Confirm any other failure on a detached `main` worktree in a temporary folder (`git worktree add --detach <tmp>/qube-main origin/main`), run with this repo's `.venv/bin/python`. Remove the worktree afterwards.
- **No model needed:** U14, U15, U1, U17 and U2 need no model; their tests are deterministic.
- **Models for U7, U18 and U21.** Read them only, and load one at a time.
  - In Qube's own model folder: Qwen3.5-9B, the owner's daily model. The Qwen3-1.7B there is the sidecar, not a chat model.
  - In `../qube-scratch/models`: Gemma 4 E4B and 12B, Mistral 7B Instruct v0.3, Phi-4 mini.
  - In the owner's LM Studio folders: gpt-oss-20b, Phi-4 mini reasoning, Nemotron 3 Nano 4B.
  - For the grounding score only: Qube's English reranker, from the scratch home, on the CPU (the owner's OK, 2026-12-16).
  - For `@help` checks: Qube's "balanced" search embedder, copied from the scratch home's `.qube/models/search/presets/balanced` into the run's own scratch home, on the CPU (the owner's OK, 2026-12-20).
  - Start with Qwen3.5-9B, Phi-4 mini, Gemma 4 E4B and Mistral 7B v0.3. Then run gpt-oss-20b if memory allows.
  - **A larger model:** the owner's LAN test machine (Windows 11, RTX 5070 Ti 16 GB, 64 GB RAM), once the external inference plan's Phase 1 can reach it. The owner sets it up and provides its address at run time; agents only send it requests.
- **The machine.** A laptop APU whose integrated GPU shares about 27 GiB of RAM.
  - Run one model job at a time.
  - Large models can freeze it (a 16.8 GB model did on 2026-12-12). Check free memory first, and stay with the run.
- **Scratch.**
  - `../qube-scratch/home` is the `HOME` for runs that would write to `~/.qube`. Set `HF_HUB_OFFLINE=1`.
  - `../qube-scratch/instructions/` holds run outputs and reports, each named with the date, model and variant.

### 12.12 Ending a session

Before you stop, even in the middle of a stage:

1. **Update the stage's entry in §6:** what is done, what is left, and the exact next step.
2. **Update the resume point** (§12.13): the date, the branch, the last commit, the state of the open stage, the next step, and the next free ids.
3. **Leave the tree clean,** or say exactly what is uncommitted and why. The owner decides about commits.
4. **Record measurements** in `../qube-scratch/instructions/`, named with the date, model and variant. Cite the run in the stage's entry; never copy model outputs into the repo.
5. **Tell the owner** where things stand and what the next step is.

### 12.13 Resume point

**Now (2026-12-24, after U24):**

- **Phases 0 to 5 are merged.** Phase 5 is PR #137 (`f33c643`); CI on `main` passed, and the owner's on-screen pass is finished. No release since 1.4.9, so users don't have Phase 5 yet.
- **U26a is done** (`d142611`): a request to remember is saved before the reply, or Qube says why not. After U26: **U27**, **U25** and **U24** (§6, "After Phase 5"). The scope and the order are agreed (UD112–UD115). How each is built is not: each starts with a brief and a measurement, for the owner's decision.
- **U25 is merged:** PR #142 (`e3bb15b`, 2026-12-24). The owner's on-screen check passed for U25.1 to U25.6; U25.7 failed.
- **U25b is done:** it fixes U25.7, on `fix/rework-last-reply` from `main` at `e3bb15b`. The owner's on-screen check passed (U25.7 to U25.9). Merged as PR #143 (`b34f7e4`, 2026-12-24), CI passed.
- **U24 is merged:** PR #144 (`eddf3e9`, 2026-12-24), CI passed. The owner's on-screen check passed (U24.1 to U24.7).
- **Outside this plan:** leaving Qube with unsaved changes is fixed (`ui/open_dialogs.py`; checks Q1 to Q4 in `docs/skills_manual_qa.md`, passed on screen): PR #145 (`ad6ffbb`, 2026-12-24).
- **Release 1.5.0 is prepared** on `release/1.5.0`: changelog, "What's new" in the help and the README, version files. **The exact next step:** the owner's review and merge, then the tag `v1.5.0`, which publishes it, on the owner's word.
- **U27 is merged:** PR #141 (`d354709`, 2026-12-24).
- **U26 is merged:** PR #140 (`d9cba62`, 2026-12-23), CI passed.
- **U26b is done** (`20e4ea8`, `8fa210f`), and **U26c is done** (`dd61871`), so U26 is built. **The exact next step:** the owner's on-screen check of all three (`docs/memory_manual_qa.md`, R3.1 to R3.3c) and the PR's CI. Then U27, from the newest `main`.
- **Not planned:** UV138 (choosing varied search results uses the wrong passage's score after the first pick). Fixing it changes which passages are found, so it needs its own measurement and the owner's go.
- **Optional:** U12 and U21. **Phase 6** (U22) waits for the external inference plan (A13).
- **For the owner:** whether to look into UV113; and removing the Pillow exception from CI once 13.1.0 is out (planned for 2027-01-02).
- **For a new session:** the hand-over is `../qube-scratch/instructions/HANDOVER_u26.md` (scratch, outside the repo).
- **Next free IDs:** U28, UD125, UV151, UQ26, A16. New stages are letter splits of existing ones (§12.3), or the next free number.

Update this block at the end of every session (§12.12).

**Earlier, for the record.** Lines below that say "open", "not pushed" or "next" were true when written; the block above is what holds now.

- **State (2026-12-22, before the merge):**
  - **Phase 5's kick-off review is done** (§6, Phase 5), and approved by the owner on 2026-12-21 with every recommendation: UV112 and UD83–UD90; UQ10 and UQ11 are settled; U18 is split into U18a and U18b; U16, U19, U20, U18a and U18b have briefs. It is docs-only, on `feat/user-instructions-phase5`, from `main` at `22e7220`.
  - **U16 is done** (§6, U16, As built): code `ac29cd8`, with this document in the commit after it. A requested skill goes in whole or not at all, and the user is told when one is left out, and why; the notice's level and the single skipped skill's line are UD91. The owner's check on screen is open.
  - **U19 is done** (§6, U19, As built): code `8c19c3a`, with this document in the commit after it. Skill chips stay after send whatever the document setting says; the help says so (UD92). The owner's check on screen (A10) is open. UV113, a settings smoke test that crashes often, is recorded for its own item.
  - **U20 is done** (§6, U20, As built): code `02da280`, with this document in the commit after it. 9,360 activations are identical before and after; the settings key stays, retired.
  - **U18a is done** (§6, U18a, As built): code `c2c2e94`, `0b01ef8` and `b9c0989`, with this document in the commit after them. Today's wrapper is the baseline on five models: a skill's structure in 22% of replies against 5% without it (UV114); with a contradicting profile, the message wins in 65% against 78% (UV115).
  - **U23 is done** (§6, U23): code `9b58289`, with this document in the commit after it. U23b followed (§6, U23b). After Phase 5's PR (#137): U26 (UD114), U27 (UD115), U25 (UD113), then U24 (UD112).
  - **U11b is done** (§6, U11b, as built): code `b0cf8fb`, with this document in the commit after it. The on-screen checklist for the owner is `../qube-scratch/instructions/u11/ONSCREEN.md`.
  - **U11a is done** (§6, U11a, as built): code `401a274`, with this document in the commit after it.
  - **U10b is done** (§6, U10b, as built): code `766d208`, with this document in the commit after it.
  - **U10c is done** (§6, U10c, as built): code `0bfff5d`, with this document in the commit after it. The user's own skills have their room in a turn.
  - **U10a is done** (§6, U10a, as built): code `e800c17`, with this document in the commit after it. The user's own skills are stored and found through @; nothing shows before U11.
  - **U18c is done** (§6, U18c, As built): the tool `9e21dca` and `51cfcf8`, with this document in the commit after them. Four models measured; the cap on a user's own skill is 1,000 characters (UD99), and U11's editor gives the hint of UD100.
  - **U18d is done** (§6, U18d, As built): code `635f55b`, with this document in the commit after it. With auto-detection off, only the skills asked for come (UD96).
  - **U18b is done** (§6, U18b, As built): tool `eee04ba` and `bf11ee5`, code `0707d17`, with this document in the commit after it. The block goes just before the question, in §5.14's wording, in every layout and on gpt-oss (UD93): a skill's structure in 67% of replies against 22% (UV116). The owner approved the new prompts, and accepted UV91's guard missed by one reply (UD94) and Mistral 7B's mentions of the block (UD95).
  - **The follow-ups after Phase 4 are done,** and merged by the owner on 2026-12-22: F1 = U4h (#133, `06610ca`), F2 = S68 of the knowledge-retrieval plan (#134, `20eb6e8`), F3 = U4i and F4 = UD82 (#135, `29933eb`). Their records are in this document since `main` was merged into this branch. Still open for the owner: U4h's check on screen, after a restart (`@library`, `@int`, `@diagnostics`, then Enter).
  - **CI on `main`** failed after those merges, at the security audit only: a Pillow advisory published that night (CVE-2026-137940), with no fixed release before 13.1.0. PR #136 (`f609129`, merged by the owner the same day) ignores it until then, and `main`'s CI is green again. Take the ignore out once Pillow 13.1.0 is out (planned for 2027-01-02).
  - **`main` at `f609129` is merged into this branch** (2026-12-22; #133–#136). `CHANGELOG.md` and this document conflicted, and keep both sides' entries; the help corpus goes to 1.0.39, since both sides had used 1.0.38 (U19's as built). U14 is unchanged (126 cases), and the five help checks pass.
  - **Phase 3 is merged, with U3e and U3f:** PR #128 (`9320bd3`, 2026-12-19) and PR #129 (`e862e1e`, 2026-12-20). No release since 1.4.9.
  - **Phase 4's kick-off review is done** (§6, Phase 4), and approved by the owner on 2026-12-20 with every recommendation: UV103–UV105, dated notes on UV18 and UV91, UD63–UD70 and A15. U4d is split from U4a; UQ2–UQ4, UQ14 and UQ15 are settled; U4a, U4d, U4b, U4c and U5 have briefs. It is docs-only, on `feat/user-instructions-phase4`, from `main` at `e862e1e` (`7f8edde`, pushed); no PR.
  - **The help tooling's fix is merged** (UD69, UV103): S69 of the knowledge-retrieval plan, PR #130 (`b3140c5`). `main` is merged into this branch (`536cd76`), and that plan's V142 and D91 are closed here (its D158).
  - **U4a is done** (§6, U4a, As built): code `2dd073c`, with this document in the commit after it. The Custom instructions card: the selector with "None", the editor with the cap, saving that never loses text, and the load problems. Its choices beyond the brief are UD71.
  - **U4d is done** (§6, U4d, As built): code `86ee47d`, with this document in the commit after it. New, Rename, Duplicate and Delete, and the reset dialog says the custom instructions are kept. Its wording is UD72.
  - **U4b is done** (§6, U4b, As built): code `0e7344c`, with this document in the commit after it. The chips and notices under the editor; A15 failed in part (UV106), so the page reads a window the engine records (UD73). Its presentation is UD74.
  - **U4c is done** (§6, U4c, As built): code `88397bf`, with this document in the commit after it. The tour step, the keyboard order, the screen-reader names and the controls help. Its wording and the help page's order are UD75. U4's acceptance is met offscreen; an on-screen pass by the owner is still worth doing.
  - **U5 is done** (§6, U5, As built): `4559a3c`, with this document in the commit after it. The help article, the FAQ, two canonical answers and nine golden questions; the help evals keep every earlier question. UV107 and UD76. Phase 4's stages are done.
  - **U4f is done** (§6, U4f, As built): code `c0a2d82`, with this document in the commit after it. The engine guards its model for the worker's reads (UD77): the window read and the token counts (UV108) crashed Qube on Qwen3.5-9B while a model was freed, and no longer do.
  - **U4e is done** (§6, U4e, As built): code `9ee1850`, with this document in the commit after it. The web and files notes, and the help, name the @ list's path, Tools then the tool (UD78); UV109 records where Enter goes otherwise. Phase 4's stages, U4e and U4f included, are done.
  - **Phase 4 is merged:** PR #131 (`59cc693`, 2026-12-20), opened at `64f49f6` and last at `659132d`; CI passed, and the owner merged it. No release since 1.4.9.
  - **U4g is done** (§6, U4g, As built): code `f64d6e0` on `fix/name-dialog-enter`, from `main` at `59cc693`, with this document in the commit after it. The owner's on-screen pass found that Enter in the name dialog cancelled it (UV110); the shared dialog now makes its confirm button the default when it has a text field (UD79). Its PR is #132, opened at `6ef6822` on the owner's ask; the owner checked Enter on screen after a restart. Merged by the owner as `5f0fabe` (2026-12-20).
  - **The owner's on-screen pass is done** (2026-12-21): it found UV110 (U4g); the rest looked good.
  - **U4h is done** (§6, U4h, As built), follow-up F1: code `2a4aaec` on `fix/at-list-enter`, from `main` at `22e7220`, with this document in the commit after it. Enter in the @ list picks what was typed (UV109), and Under the hood is offered as `@diagnostics` only (UV111); the owner's choices are UD80. Not pushed; no PR.
  - Earlier, for the record:
  - Phases 0 to 2 are merged: PR #120 (`bccd29a`), #121 (`3f690cf`) and #124 (`a922099`).
  - UV88 is merged (#125, `b7d8a05`). UV87 became S66 of the knowledge-retrieval plan, also merged (#126, `31eb72f`); it made five of the eval's library questions file searches (UV93).
  - Phase 3's kick-off review is done and approved (§6, Phase 3): UV94, UV95, UD57 and UD58, with UD8, UD9 and UD17–UD19 confirmed. It is docs-only, on `feat/user-instructions-phase3`, from `main` at `31eb72f`: the review (`65b67b3`, pushed) and UV72's dated note; no PR.
  - UV72 is fixed outside this plan, as S67 of the knowledge-retrieval plan (D156): PR #127, merged by the owner on 2026-12-19 (`7f8be69`). `main` is at `7f8be69`; this branch is still on `31eb72f`, and #127 touched none of Phase 3's anchors. No release since 1.4.9.
  - **U3a is done** (§6, U3a, As built): code `c2ed14d`, with this document in the commit after it, on `feat/user-instructions-phase3`. The worker takes the turn's snapshot and passes the block and the governed set to the prompt and the reply-shape policy. U3b has since put the block in the budget.
  - **U3d is done** (§6, U3d, As built): code `3e5f52c`, with this document in the commit after it. While a profile is active, the "User prefs" hint carries only Settings values; web queries keep the inferred units.
  - **U3b is done** (§6, U3b, As built): code `b01b636`, with this document in the commit after it. The budget counts the block; a turn whose window can't hold it goes without it, built exactly as a turn with no profile. The profile check counts the skills reserve (UV96), on the owner's decision.
  - **U3c is done** (§6, U3c, As built): code `c34a2ec`, with this document in the commit after it. Each turn's routing-debug record says whether the profile applied, and why not, without its text or name; `@diagnostics` shows the fields; ADR 006. routing_debug.log is written at the end of the turn (UV97), without the whole-prompt trace, on the owner's decision.
  - **U6 is done** (§6, U6, As built): code `e4d2a05`, with this document in the commit after it. Deep research findings follow the profile's language and tone, under the report's own headings; a job whose window can't hold the profile goes without it (UD59). Phase 3's stages are all done.
  - **U3e is done** (§6, U3e, As built): code `fd4e868`, with this document in `65214e4`. The skills reserve counts only when a skill can come (UD60), and the budget counts the profile with the model's tokenizer (UD61).
  - **U3f is done** (§6, U3f, As built): code `14b1bbc`, with this document in `5004771`. The budget traces reach the record, the log and `@diagnostics` (UV98); `@diagnostics` explains the instruction fields after a turn that involved a profile (UD62); U14 pins the real `@diagnostics` text (UV102).

---

## 13. Progress log

| Date | Stage | Change | Status | Evidence |
|---|---|---|---|---|
| 2026-12-14 | — | Plan revision 1: investigation findings (UV1–UV23), owner decisions UD1–UD4, proposals UD5–UD10 | Draft | `e96a2fb` |
| 2026-12-14 | — | Plan revision 2: independent review folded in; findings UV24–UV38; decisions UD11–UD15 (delegated by the owner); proposals UD16–UD21; phases reordered (Phase 0 added, measurement before UI); U14–U22 added; U9 withdrawn; UQ5, UQ7, UQ9, UQ12, UQ13 settled; UQ15–UQ21 added; §12 expanded into a full working guide (roadmap planning review, interface map, assumptions A1–A13, stage brief and done criteria, ending a session) and §7.6 manual checks added | Draft | This document |
| 2026-12-14 | — | Roadmap planning review (§12.3): `main` unchanged since `389c026`; findings UV39–UV44; UD22–UD25 agreed by the owner (UQ21 and UQ22 settled); U14, U15, U17, U2, U7, U3, U4 and U10 split into lettered stages, with touch points; interface map fixed; A1 revised, A2 read, A14 added | Approved | This document |
| 2026-12-15 | — | Phase 0 kick-off review (§12.4): `main` unchanged since `389c026`; findings UV45–UV49; UD6 and UD26 agreed and UQ23 settled by the owner; briefs for U14a, U14b, U15a, U15b and U15c; interface map clarified; A1 and A2 checked in scratch; test-bed notes | Approved | `ecb5fd7`; `../qube-scratch/instructions/2026-12-15_phase0_kickoff_*` |
| 2026-12-15 | U14a | Chat prompts pinned: 97 cases, golden files, the regeneration tool; baseline recorded (§12.11) | Done | `ef05988` |
| 2026-12-15 | U14b | Skills block, deep research prompt and "User prefs" hint pinned; finding UV50, and UD27 agreed by the owner | Done | `cbae186` |
| 2026-12-15 | U15a | Every suffix built from tagged parts; tier table pinned; `skill_guidance` set (UV9) | Done | `b45d51f` |
| 2026-12-15 | U15b | Reply-shape hints tagged as a request or a guess; `format_source`; the worker passes the parts | Done | `32aff79` |
| 2026-12-15 | U15c | gpt-oss guidance built from tagged parts; finding UV51, whose fix the owner put in U8 (UQ24); Phase 0's gate met | Done | `9bea1c9` |
| 2026-12-15 | — | Phase 0 merged by the owner | Done | PR #120, `bccd29a` |
| 2026-12-15 | — | Phase 1 kick-off review (§12.4): `main` at `bccd29a`; findings UV52–UV57; UD28–UD30 proposed; UQ25 added; briefs for U1, U17a, U17b, U2a, U2b and U2c; A4 probed in scratch. UD5, UD7, UD16 and UD28–UD30 agreed by the owner | Approved | `../qube-scratch/instructions/2026-12-15_phase1_kickoff_*` |
| 2026-12-15 | U1 | The instruction profiles store, with rules that never lose the user's text; the file is in backups | Done | `7daa398` |
| 2026-12-15 | U17a | Closed without a detector: two versions failed the gate on held-out texts (UV58, UV59). UD31 agreed by the owner: Phase 2 picks how Qube finds the governed dimensions. 687 labelled texts stay | Closed | `01d9860` |
| 2026-12-15 | U17b | The lint: five kinds of request, no false notice on 300 held-out texts, 26 of 67 found (UV60). The units check was dropped after two failures (UV61) | Done | `53b6c72` |
| 2026-12-15 | U2a | The instructions block in the main system message; markers defused for all 885 special tokens of six tokenizers (UV62). No prompt changes yet | Done | `05a5f39` |
| 2026-12-15 | U2c | The block in `short_system` and `flatten_user`; section labels in the text lose their brackets in `flatten_user`. No prompt changes yet | Done | `93f0521` |
| 2026-12-15 | U2b | Soft hints are left out on governed dimensions, in the system text and the gpt-oss guidance; no empty system message for gpt-oss (UV63). No prompt changes yet. Phase 1's stages are all done | Done | `e64061b` |
| 2026-12-15 | — | Phase 1 merged by the owner | Done | PR #121, `3f690cf` |
| 2026-12-15 | — | Phase 2 kick-off review (§12.4): `main` at `3f690cf`; findings UV64–UV70; UD20, UD21 and UD32–UD35 agreed by the owner; §7.3's sizes and rules revised; briefs for U7a, U7b, U7c and the new U7d; U8 split into U8a–U8d; A14 held in scratch, A7 revised | Approved | §3.6, §6 |
| 2026-12-15 | U7a | 68 scenarios and 22 checks for the evaluation, tested on recorded replies; A7 held; finding UV71 | Done | `6a5edc2` |
| 2026-12-15 | U7b | The runner: 17 variants, resumable run files, refusals. A14 held on all 46 plain scenarios, and on the 22 with a search. Finding UV72; four medical questions reworded | Done | `6ae054a` |
| 2026-12-15 | U7d | The report: UD33's rules in code before any reply exists, checked on 18,000 simulated runs. Finding UV73; UD36 agreed by the owner | Done | `270f354` |
| 2026-12-15 | U7c | The pilot: 120 replies from two models, labelled before the checks were opened. The checks hold; two got small fixes, and the runner lost a pointless wait. Findings UV74–UV76 | Step 1 of 5 done | `7373056` |
| 2026-12-15 | U7c | The first pass: 1,711 replies from five models, seed 1. Profiles work; no variant is adopted yet; no model passes the ship bar. Two checks fixed. Findings UV77 and UV78 | Step 2 of 5 done | `3a84232` |
| 2026-12-16 | U7c | The second seed: 1,256 replies. `placement_b` gains 7.5 points on adherence and loses 4.6 on Qube's rules; `drop_all` and the gpt-oss variants are not adopted; today's block is over the hard-rule limit. Finding UV79 | Step 3a done; UD37 agreed | `c3b131d` |
| 2026-12-16 | U7c | The length runs: 216 replies on three models. Profiles of 2,000 and 4,000 characters are followed about as well as 500, wherever the rule stands. Finding UV80 | Step 3b done; UD38 agreed | `4a4b279` |
| 2026-12-16 | U7c | The Think sample: 24 replies on Qwen3.5-9B. With Think on it follows the profile in 12 of 12, against 11 and 10 of 12 with it off: no sign of harm, and a gain can't be shown. Finding UV81 | Step 3c done; UD39 agreed | `d3ad5c1` |
| 2026-12-16 | U7c | Steps 4a and 4b: how Qube finds the governed dimensions. Keeping every hint loses 5.6 points against the labels, the detector 1.6, by hand. Finding UV82 | Step 4 done, without 4c and 4d; UD41 agreed | `5f35870` |
| 2026-12-16 | U7c | Step 5: the report, with options and recommendations for U8a to U8d. Findings UV83–UV85. The grounding score shows no loss | U7c done; UD42–UD46 agreed | `b5c8d1e` |
| 2026-12-16 | U8b | Brief written; its assumptions checked in scratch | Approved | `03c989e` |
| 2026-12-16 | U8b | The detector is back as it was, with 109 tests that hold what it reaches. One shelved test was corrected | Done | `51caa8f` |
| 2026-12-16 | U8a | Brief written, with two wordings, a reminder and 24 new questions, checked against the fixture's rules in scratch. Finding UV86 | Approved | `afed470` |
| 2026-12-16 | U8a | The tool's part: seven variants, the second batch of questions, the new rules in the report. Two questions changed. Finding UV87 | Done | `82ddf09` |
| 2026-12-16 | U8a | Run 1: two wordings and the reminder, 693 replies. Neither wording gains. Findings UV88 and UV89, UV83 corrected. `block_last` added to the tool | Run 2 agreed (UD47) | `ea8b570` |
| 2026-12-16 | U8a | Run 2: the reminder stops (+3.8 points), `block_last` goes on (+33.8) | Run 3 agreed | `9248e0b` |
| 2026-12-16 | U8a | Run 3, the 24 new questions: `block_last` passes the rule (+28.7 points). Invented sources and Qube's rules against no profile went to the owner. `block_always` added to the tool | `block_last` adopted, run 4 agreed (UD48) | `c2717af` |
| 2026-12-16 | U8a | Run 4: `block_always` needs a second seed (+11.4 points on the profile, −2.6 on Qube's rules, gpt-oss-20b −13.8). Think on: 10 of 10. Proposal against invented sources | Run 5 agreed | `0b904b8` |
| 2026-12-16 | U8a | Run 5, first part: on a first message the block stays in the system message (Qube's rules −3.0, gpt-oss-20b −12.1). The tool gets `block_last_no_sources` and four questions | By the agreed rule | `be704e9` |
| 2026-12-16 | U8a | Run 5, second part: the sentence halves invented sources (24 to 12 of 48), but its interval reaches −0.3. `block_last` costs more here than run 3 showed. The tool gets 12 fresh questions | `block_last` stays, run 6 agreed (UD49) | `f1993d5` |
| 2026-12-17 | U8a | Run 6: on 12 new questions the sentence passes its rule (sources from memory 32 to 17 of 60; −25.0 points, interval below zero). Proposal for the app change | Sentence, note and app change agreed (UD50) | `bab61b6` |
| 2026-12-17 | U8a | The app's part: with earlier replies the block goes before the question, and a turn without sources says so. The router and the quality score read the question without the block (UV90) | Done | `2f3984d` |
| 2026-12-17 | U8a | The ship bar judged again: no model of 7B or more passes yet. Run 7 closes a gap: the sentence on ordinary first messages | Run 7 agreed | `05be47f` |
| 2026-12-17 | U8a | Run 7: the sentence costs nothing on ordinary first messages (+2.1 points), but the current message is over the limit (−10.5 points, 2 of 19 replies). The tool gets eight fresh questions | Run 8 agreed | `ff42fc8` |
| 2026-12-17 | U8a | Run 8: with the sentence, a message that contradicts the profile is followed 10 points less often (46 against 54 of 80). Even without it, the profile often wins (UV91). Proposals: the sentence only for profiles that speak of sources, and run 9 on the block's place | The first is agreed (UD51), run 9 waits for the owner | `2c9571e` |
| 2026-12-17 | U8a | The sentence about missing sources only when the profile speaks of sources (UD51) | Done | `ec52e9c` |
| 2026-12-17 | U8a | Run 9: with earlier replies, the block before the question follows a contradicting message 25.0 points less often than in the system message (limit 10). Run 3's questions showed the opposite. Likely cause: the block's rule names "the current message", which now holds the profile too. Three options for UV91 | Option 1 chosen (UD52) | `e56d15f` |
| 2026-12-17 | U8a | Run 10's brief: one new wording for the block in a user message, in two steps with their rules fixed beforehand | Approved, `flatten_user` included | `36a7530` |
| 2026-12-17 | U8a | Run 10's tool part: the variants `question_below` and `question_below_no_sources`, and the rule `question_named` | Done | `b8cb12d` |
| 2026-12-17 | U8a | Run 10, step 1: the new wording changes almost nothing (−28.1 points on `n05` to `n08`, limit 10), so the place is the cause. Per model, it gains gpt-oss-20b 5 points on the profile and costs it 31 on the message. Three options for UV91 | Option 1 chosen (UD53) | `5e13297` |
| 2026-12-17 | U8a | UD53's brief: a variant for the sentence about missing sources in the system message after earlier replies, run 11 on gpt-oss-20b (24 replies), then the app's flag for Harmony on the native engine | Approved, native engine only | `afd108c` |
| 2026-12-17 | U8a | UD53's tool part: the variant `system_no_sources` and the rule `stays_in_system` | Done | `49d851e` |
| 2026-12-17 | U8a | Run 11: on gpt-oss-20b the block in the system message after earlier replies, with the sentence, names no source from memory in 17 of 18 replies against 11 of 18 today (+33.3 points). Passes | Done | `764fb91` |
| 2026-12-17 | U8a | UD53's app part: `instructions_stay_in_system`, set by the worker for gpt-oss on the native engine | Done | `2deffa1` |
| 2026-12-18 | U8a | Closed: what is adopted, what was dropped, and what stays open (UV91, the ship bar) | Done | — |
| 2026-12-18 | U8c | Brief written: the limit of 4,000 characters, and one tested rule for the two small-window notes | Approved; UD54 agreed | — |
| 2026-12-18 | U8c | The limit of 4,000 characters, and `window_note`. The timed run: a profile of 4,000 characters adds about 3.7 seconds before each reply on Qwen3.5-9B on the owner's laptop | Done | `e973dd2` |
| 2026-12-18 | U8d | Brief written: the space before four hints (10 golden files), and expand follow-ups that start brief become structured (1 new golden file), with a check on 64 replies | Approved; UD56 agreed | `63eddb0` (the 8 questions), `d4dde1f` (the new U14a case) |
| 2026-12-18 | U8d | The check on replies, before and after: the rule passes on gpt-oss-20b and Qwen3.5-9B; gpt-oss writes sections and more words; UV92 | Done | `u8d/verdict.txt` |
| 2026-12-18 | U8d | The space before four hints (UV45) and the upgrade of expand follow-ups that start brief (UV51): 11 golden files; a changelog line | Done | `af8c0dc` |
| 2026-12-19 | — | Phase 3 kick-off review (§12.4): `main` at `31eb72f`; findings UV94 and UV95, and dated notes on UV48, UV72, UV77 and UV84; UD8, UD9 and UD17–UD19 confirmed, UD57 and UD58 agreed by the owner; U3d split from U3a; briefs for U3a, U3d, U3b, U3c and U6; the interface map and dependencies updated | Approved | This document; `../qube-scratch/instructions/phase3/` |
| 2026-12-19 | — | UV72 fixed outside this plan, as S67 of the knowledge-retrieval plan (D156): dated note on UV72; the resume point | PR #127 open | This document; `4637699` |
| 2026-12-19 | U3a | The turn's snapshot and the prompt: the block and the governed set reach every chat reply's prompt and its reply-shape policy, not on `@diagnostics`; 24 tests, 14 of 14 mistakes caught, U14 unchanged; a manual turn on Qwen3.5-9B shows the block in the LLM debug log | Done | `c2ed14d` |
| 2026-12-19 | U3d | The "User prefs" hint while a profile is active: inferred values leave it, Settings values stay, web queries keep inferred units (UD17, UD5); 9 tests, 8 of 8 mistakes caught, U14 unchanged | Done | `3e5f52c` |
| 2026-12-19 | U3b | The budget counts the block; a turn whose window can't hold it goes without it, built exactly as a turn with no profile (UD57). UV96 found the skills reserve UV94 left out; the owner chose to count it. 17 tests, 18 of 18 mistakes caught, U14 unchanged | Done | `b01b636` |
| 2026-12-19 | U3c | Each turn's routing-debug record says whether the profile applied, and why not, without its text or name; `@diagnostics` shows the fields; ADR 006. UV97: routing_debug.log is now written at the end of the turn, on the owner's decision; the whole-prompt trace stays out of the log; UV98 and UV99 recorded for later. 15 tests, 19 of 19 mistakes caught, U14 unchanged, manual check on Qwen3.5-9B | Done | `c34a2ec` |
| 2026-12-19 | U6 | Deep research findings follow the profile's language and tone under the report's own headings; a job whose window can't hold it with 512 tokens of findings goes without it (UD59). UV100 and UV101 recorded for later. 13 tests, 18 of 18 mistakes caught, U14 unchanged, manual check on Qwen3.5-9B. Phase 3's stages are all done | Done | `e4d2a05` |
| 2026-12-19 | — | Phase 3 merged as PR #128. The owner chose to fix UV96, UV101, UV98 and UV99 before Phase 4, as U3e and U3f, and UV100 as S68 of the knowledge-retrieval plan | Decided | `9320bd3` |
| 2026-12-20 | U3e | The skills reserve only when a skill can come (UD60); the profile counted with the model's tokenizer, else `estimate_tokens` (UD61). The measurement found a real overflow on Mistral 7B with a Greek profile (UV101's dated note). 10 tests, 26 of 26 mistakes caught, U14 unchanged, the overflow turn rerun | Done | `fd4e868` |
| 2026-12-20 | U3f | The budget traces reach the record, the log and `@diagnostics`, as they never had since S10 (UV98); `@diagnostics` explains the instruction fields after a turn that involved a profile (UD62); U14 pins the real `@diagnostics` text (UV102). 7 tests and 2 golden cases, 17 of 17 mistakes caught, U14's 116 unchanged and 2 new, both checks rerun | Done | `14b1bbc` |
| 2026-12-20 | — | U3e and U3f merged as PR #129 | Merged | `e862e1e` |
| 2026-12-20 | — | Phase 4 kick-off review (§12.4): `main` at `e862e1e`; findings UV103–UV105, and dated notes on UV18 and UV91; UD63–UD70 agreed by the owner; A15; U4d split from U4a; UQ2–UQ4, UQ14 and UQ15 settled; briefs for U4a, U4d, U4b, U4c and U5 | Approved | This document |
| 2026-12-20 | — | The help tooling's fix (UD69, UV103) merged, as S69 of the knowledge-retrieval plan (D157): the sources took their shipped pages' text first, both checks write nothing, and CI's help step fails at the first failing command. `main` merged into this branch; that plan's V142 and D91 closed here (D158) | Merged | `b3140c5`, `536cd76` |
| 2026-12-20 | U4a | The Custom instructions card: the selector with "None", the editor and the cap (UD68), saving after a pause, on focus-out, on hide and on quit, and the load problems; UD71 for the choices beyond the brief. 28 tests, 22 of 22 mistakes caught, U14 unchanged, the scripted manual check 5 of 5 | Done | `2dd073c` |
| 2026-12-20 | U4d | New, Rename, Duplicate and Delete, with name errors that reopen the dialog, the limit of 50, and the AI & Models reset that says the custom instructions are kept (UD65); UD72 for the wording. 17 tests, 19 of 19 mistakes caught, U14 unchanged, the scripted manual check 7 of 7 | Done | `86ee47d` |
| 2026-12-20 | U4b | The chips and notices under the editor (UD66): the lint's, the window note and the sources note, refreshed after pauses and when the window changes. A15 failed in part: a read during an unload crashes Qube (UV106), so the engine records its window and the page reads that (UD73); UD74 for the presentation. 58 tests, 30 of 30 mistakes caught, U14 unchanged, the scripted manual check 9 of 9 | Done | `0e7344c` |
| 2026-12-20 | U4c | The tour step for the card, the keyboard order, names and descriptions for screen readers, and the controls help with the card where the page shows it (UD75). 9 tests new and one longer, 17 of 17 mistakes caught, U14 unchanged, the help evals unchanged, the scripted manual check 9 of 9 | Done | `88397bf` |
| 2026-12-20 | U5 | The help: an article and an FAQ, two canonical answers, nine golden questions; golden top-1 102 of 102, rag pool 100 of 102, no earlier question changed; the manual `@help` check passes on Qwen3.5-9B (UV107, UD76) | Done | `4559a3c` |
| 2026-12-20 | U4f | Switching models right after sending can no longer crash Qube: the engine guards its model for the worker's window read and token counts (UD77). UV108: the counts crashed it too, on Qwen3.5-9B. 8 tests, 12 of 12 mistakes caught, U14 unchanged; the real-model check: today's code crashes with either read, the built code finishes 3 of 3 | Done | `c0a2d82` |
| 2026-12-20 | U4e | The web and files notes, and the help, name the @ list's path, Tools then the tool (UD78): a typed @internet or @library searched nothing by default (UV107), and Enter after @library opens Files (UV109). 5 test cases new, 1 removed, 9 of 9 mistakes caught, U14 unchanged, the help evals keep every question | Done | `9ee1850` |
| 2026-12-20 | — | Phase 4's PR opened on the owner's ask: U4a, U4d, U4b, U4c, U5, U4f and U4e. The on-screen pass is still to do | PR #131 open | `64f49f6` |
| 2026-12-20 | — | Phase 4 merged by the owner; CI passed | Merged | PR #131, `59cc693` |
| 2026-12-20 | U4g | Enter in a dialog that asks for a name confirms it, where it cancelled (UV110, UD79); found in the owner's on-screen pass. 10 test cases new, 5 of 5 mistakes caught, U14 unchanged, the look unchanged | Done | `f64d6e0` |
| 2026-12-20 | U4g | The owner checked Enter in the name dialog on screen, after a restart; U4g's PR opened on the owner's ask | PR #132 open | `6ef6822` |
| 2026-12-20 | U4g | Merged by the owner | Merged | PR #132, `5f0fabe` |
| 2026-12-21 | — | The owner's on-screen pass done (UV110, fixed in U4g; the rest looked good). The follow-ups after Phase 4 recorded for a new session: F1 UV109, F2 UV100 (S68), F3 UV76, F4 UV91 and the ship bar | Docs | This document |
| 2026-12-21 | U4h | Enter in the @ list picks what was typed: a name ranks above a description and the sections follow their best match (UV109); Under the hood is offered as `@diagnostics` only, while typed tokens still read the old names (UV111); the owner's choices are UD80. On 73 typed queries, 67 of 69 targets with one Enter (60 before, 54 with one Enter); 27 test cases new and 1 replaced, 13 of 13 mistakes caught, U14 unchanged, the help evals keep every question | Done | `2a4aaec` |
| 2026-12-21 | S68 | Follow-up F2 (UV100): deep research fits its sources to the model's context window; recorded in the knowledge-retrieval plan (its S68, D159) | Merged as #134 | `0d31ea3` |
| 2026-12-21 | U4i | Follow-up F3 (UV76): the model check after a load, which never ran, is removed (UD81). 3 tests new, 7 of 7 mistakes caught, U14 unchanged | Merged as #135 | `98004da` |
| 2026-12-21 | — | Follow-up F4: UV91 and the ship bar are rechecked on triggers (UD82) | Decided | This document |
| 2026-12-21 | — | Phase 5's kick-off review, approved by the owner: UV112, UD83–UD90, UQ10 and UQ11 settled, U18 split into U18a and U18b; briefs for U16, U19, U20, U18a and U18b | Docs | This document |
| 2026-12-21 | U16 | A skill asked for with @ is never cut, and the user is told when one is left out, and why (UV30, UV49, UV50, UV112); UD91 for the notice's level and a single skipped skill's line. 19 tests, 15 of 15 mistakes caught, U14 one case changed as planned (`skills_budget_cuts_text`) | Done | `ac29cd8` |
| 2026-12-21 | U19 | Skill chips stay after send, whatever the document setting says; the help says so (UD92); UV113 found. 6 tests, 7 of 7 mistakes caught, U14 unchanged, the help evals unchanged for the 107 earlier questions | Done | `8c19c3a` |
| 2026-12-21 | U20 | The skill embedding boost retired: 9,360 activations identical before and after; the settings key stays in the schema, retired and ignored. 4 tests, 6 of 7 mistakes caught (the seventh changes nothing), U14 unchanged | Done | `02da280` |
| 2026-12-21 | U18a | Skills asked for with @ in U7's tool: 72 scenarios (36 with a skill, 36 twins) and five skill checks; the checks agree with hand labels on 49 of 49 and 50 of 50 after two fixes; the baseline on five models (UV114, UV115). 31 tests, 18 of 18 mistakes caught, U14 unchanged | Done | `c2c2e94`, `0b01ef8`, `b9c0989` |
| 2026-12-22 | U18b | The requested approach block: measured at A and B in three wordings (900 replies; UV116–UV119), then built at B in §5.14's wording for every layout and gpt-oss (UD93–UD95); auto-detected skills keep the wrapper; the reserve is sized from the skills asked for. A14 144 of 144; U14: 7 skill cases changed, 8 new, the rest unchanged; 299 new test cases, 26 of 26 mistakes caught | Done | `eee04ba`, `bf11ee5`, `0707d17` |
| 2026-12-22 | U18d | With auto-detection off, only the skills asked for come (UV120, UD96). 2 tests new and one longer, 6 of 6 mistakes caught, U14 unchanged, A14 144 of 144 | Done | `635f55b` |
| 2026-12-22 | — | The follow-ups after Phase 4 merged by the owner (#133, #134, #135). `main`'s CI failed at the security audit on a new Pillow advisory; the fix's PR opened on the owner's ask | PR #136 merged | `f609129` |
| 2026-12-22 | U18c | The user-skill cap, measured on four models (576 replies with a long skill; UV121, UV122), with a control added after the first run (UD98): the owner set 1,000 characters (UD99), and a hint in the editor (UD100). 29 test cases, 35 of 35 mistakes caught, earlier prompts unchanged | Done | `9e21dca`, `51cfcf8` |
| 2026-12-22 | — | `main` at `f609129` (#133–#136) merged into `feat/user-instructions-phase5`; help corpus 1.0.39; UD81's and UD82's rows and the follow-ups' records added. U14 unchanged; the full suite's 10,319 test cases, the same 4 failed | Merged | This merge |
| 2026-12-22 | U10a | Brief, checked first with two probes and no model (UV123–UV126), approved by the owner: UD101–UD106, U10c split off | Docs | This document |
| 2026-12-22 | U10a | The user's own skills: the store, the registry and the guards. 38 test cases, 34 of 34 mistakes caught, U14 unchanged | Done | `e800c17` |
| 2026-12-22 | U10c | The user's own skills get a room of their own, counted in tokens, and what gives way on a small window (UD103, UD104, UD107, UD108; UV127). 37 test cases, 32 of 32 mistakes caught, U14 unchanged, 10,312 combinations compared | Done | `0bfff5d` |
| 2026-12-22 | U10b | The user's own skills in the composer: "Yours", ranking before the cut, recent list and chip after a deletion (UD109; UV128). 9 test cases, 19 of 19 mistakes caught, U14 unchanged, 279 queries compared | Done | `766d208` |
| 2026-12-22 | U11a | The Your skills dialog (UD110; UV129). 28 test cases, 30 of 30 mistakes caught, U14 unchanged | Done; on-screen pass to do | `401a274` |
| 2026-12-22 | U11b | Help article "Your own skills", ready answers, CHANGELOG, ADR 001's note, manual checks. 111 of 111 golden questions first | Done | `b0cf8fb` |
| 2026-12-22 | U23 | What counts as "remember this" (UV130, UD111), from the on-screen pass. False alarms 14 → 1 of 20 on new messages, requests 16 → 20 of 20 | Done | `9b58289` |
| 2026-12-22 | U23b | A pasted text is no request to search (UV136, UD115), from the on-screen pass. 15 → 0 of 15 pasted texts set off a check, 10 of 10 requests still found | Done | `79f1255` |
| 2026-12-22 | CI | #137 reached the 300-second limit of the help check: `apply_mmr` compared every candidate with every pick again. Now once each, with the same picks | Done | `7679ccf` |
| 2026-12-22 | U25 | A skill and an attached document (UV132, UV133), from the on-screen pass; scope and order agreed (UD113) | Planned, after Phase 5's PR | – |
| 2026-12-22 | U26 | "Remember that …" keeps its word (UV134, UV135), from the on-screen pass; scope and order agreed (UD114) | Planned, first after Phase 5's PR (#137) | – |
| 2026-12-22 | Phase 5 | The owner finished the on-screen pass and merged PR #137; CI on `main` passed. §12 brought up to date for a new session, and starting points added to U26, U27, U25 and U24 | Merged | `f33c643` |
| 2026-12-23 | U26a | "Remember that …" saves before it confirms (UV134, UV139, UD116). 18 test cases, 16 of 16 mistakes caught, U14 unchanged; UV140 found | Done; on-screen check to do | `d142611` |
| 2026-12-23 | U26b | First part: only the user removes a fact they asked for (UV140, UD117). 7 test cases, 20 of 20 mistakes caught. The search measured on all three search models | Done; on-screen check to do | `20e4ea8`, `8fa210f` |
| 2026-12-23 | U26c | On a chat's first message, Qube says when a fact about the user isn't saved (UD118). Five measured steps on four models; 26 test cases, 16 of 16 mistakes caught. UV141 and UV142 found | Done; on-screen check to do | `dd61871` |
| 2026-12-24 | U27a | Mentioning a document or the web is no request to search (UV137, UD119). False alarms 10 → 2 of 36, requests missed 7 → 4 of 26, on unseen messages. UV143 and UV144 found | Done; on-screen check to do | `831d0ad` |
| 2026-12-24 | U27b | With library search on, a clear request searches the library (UV143, UD120); a question about a text in the chat doesn't. Right document 7 → 33 of 40 on Balanced. UV145 found | Done; on-screen check to do | `00dad35` |
| 2026-12-24 | U25 | A small attached document goes in whole, a larger one for a task on all of it; a skill and a document need no message (UD121, UD122). Key facts, small documents: 14 → 37 of 44. UV146 found | Done; on-screen check to do | `2993910` |
| 2026-12-24 | U25b | "Make this shorter" and "Translate that into Spanish" work on the last reply, not on the attached document (UV146, UV147, UD123). Replies that went back to the document: 14 → 0 of 36. UV148 found | Done; checked on screen | `59f640c`, `e412d76` |
| 2026-12-24 | U24 | The model gets messages with their line breaks (UV131, UD124). Right replies to pasted text: 69 → 115 of 186. UV149 and UV150 found | Done; checked on screen | `4bb261d`, `026a66e` |

---

## Appendix A. Changes from revision 1

**Why.** An independent review of revision 1 (2026-12-14) agreed with its foundations: the own field, own store, prompt-only, byte-identical without a profile, budgeting and private telemetry. It found five weaknesses:
1. Precedence relied on the model reading a sentence, while the conflicting defaults came later. One of them, the gpt-oss guidance (UV24), wasn't on the list.
2. Some defaults mix hard rules with style (UV25, UV27), and some reply-shape hints come from the user's own message (UV26). So "suppress the style defaults" needed a finer cut.
3. Measurement came after the UI, and it was a one-off.
4. The skills design contradicted UD3, cut text silently (UV30), was too small for real procedures, and lost the skill on follow-ups.
5. Auto-detection misses real matches as well as making false ones (UV29), so U9 alone wouldn't help.

The owner delegated the five resulting decisions to the review's recommendations (UD11–UD15).

**Phases, revision 1 → revision 2.**

| Revision 1 | Revision 2 |
|---|---|
| — | Phase 0: U14 (characterisation, split out of U2), U15 (tiers) |
| Phase 1: U1, U2, U3 | Phase 1: U1, U17 (new), U2; U3 moves to Phase 3 |
| Phase 3: U7, U8 | Phase 2: U7 (now a committed tool), U8 |
| Phase 3: U6 | Phase 3: U3, U6 |
| Phase 2: U4, U5 | Phase 4: U4, U5 (the release) |
| Phase 4: U9, U10, U11, U12 | Phase 5: U16, U18, U19, U10, U11, U12, U20, U21 (new: U16, U18–U21); U9 withdrawn |
| Phase 5: U13 | Phase 6: U13, U22 (new) |

**Design changes.**
- §5.4 rewritten: tiers and governed dimensions replace precedence by wording. The skills-wrapper wording and labels that changed only with a profile are dropped.
- §5.3: wording v2 ("follow the message"), separators, marker escaping, layers.
- §5.5: deep research narrowed to language and tone (UD18); second passes confirmed (UV32).
- §5.8 and §5.16: inferred preferences leave the prompt while a profile is active (UD17).
- §5.9: hash, governed dimensions, dropped hints (UD19).
- §5.11: chips and lint notices (UD16).
- §5.14 rewritten: the requested approach block, no silent cuts, chips that stay, a 4,000-character cap until measured, auto-detection unchanged, the embedding boost retired.
- §5.15: layers stack; the organisation layer (provisioning in every edition, enforcement on Team).
- §7 expanded: invariants, the evaluation's scenarios, models, variants, checks and decision rules, and manual checks (§7.6).
- §12 expanded into a full working guide for agents starting cold:
  - a roadmap planning review, once, before Phase 0 (§12.3), with an interface map;
  - assumptions to validate, A1–A13 (§12.7);
  - a fuller stage brief, with a checklist of regression risks (§12.5);
  - integrity and "no silent loss" rules (§12.6);
  - As built notes in the definition of done (§12.8);
  - release blockers (§12.10);
  - ending a session (§12.12).

  Its subsections were renumbered: the kick-off review is now §12.4, the brief §12.5, stop and ask §12.9, dependencies §12.10, the test bed §12.11 and the resume point §12.13.
