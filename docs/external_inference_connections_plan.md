# Qube External Inference Connections — Design and Implementation Plan

**Status:** Agreed — revision 2. Revision 1 (2026-12-14, `0cebd6b`) was reviewed independently the same day. The owner accepted the review's findings and changes, and confirmed the plan's decisions (§4). Phase 0's kick-off review was written on 2026-12-25 (§6, "Phase 0 kick-off review"); the owner agreed to it, and to CD33–CD38, the same day. **Phase 0 is built and merged** (PR #147, `aa91c63`, 2026-12-26). Phase 1's kick-off review was written on 2026-12-26 (§6, "Phase 1 kick-off review"); the owner agreed to CD43–CD51 the same day. **Phase 1 is built, its gate passed, and it is merged** (PR #150, `09fa874`, 2026-12-27). Phase 2's kick-off review was written on 2026-12-28 (§6, "Phase 2 kick-off review"); the owner agreed to CD58–CD67 the same day. **Phase 2 is built, its gate passed, and it is merged** (PR #155, `100ee07`, 2026-12-28). Phase 3's kick-off review was written on 2026-12-28 (§6, "Phase 3 kick-off review"); the owner agreed to CD70–CD80 the same day. **Phase 3 is built, its gate passed, and it is merged** (PR #159, `29dd0023`, 2026-12-29). The owner has checked Phases 1 to 3 on screen (2026-12-29), and what they found is fixed (PR #164, `beb7a38b`). **Release 1.6.0 brings Phases 0 to 3 to users.** After it the work stops (CD82).
**Code reference:** Phase 0's review and briefs (§6) use `main` at `74a980c` (Release 1.5.0). Phase 1's review and briefs use `main` at `aa91c63`, Phase 2's `846db24`, Phase 3's `100ee07`. Line numbers in every other section are still from `389c026` (Release 1.4.9); Phase 0's review has a table of the ones that moved. Re-check them before editing.
**Audience:** Engineering, and any new session that picks up this work. Start with §12 "Working on this plan", which holds the owner's standing instructions and the working rules.
**Numbering (local to this document):**

| Prefix | Meaning |
|---|---|
| C1+ | Stages. Renumbered in revision 2; see Appendix A |
| CD1+ | Owner decisions |
| CV1+ | Verified findings |
| Q1+ | Questions to verify during the build |

**Last reviewed:** 2026-12-28 (Phase 3's kick-off review: CV99–CV106, CD70–CD80). Before that: 2026-12-28 (Phase 2's kick-off review: CV77–CV86, CD58–CD67), 2026-12-26 (Phase 1's kick-off review: CV54–CV64, CD43–CD51), 2026-12-25 (Phase 0's kick-off review) and 2026-12-14 (revision 2).

This repository is public. This document holds no customer names, no real conversation text, no keys and no commercial terms. Examples use `example.com`.

---

## Contents

1. Purpose and scope
2. Starting state
3. Findings (CV)
4. Decisions (CD)
5. Design
6. Implementation plan
7. Test strategy
8. Migration, compatibility and packaging
9. Documentation and help
10. Risks
11. Questions to verify during the build (Q)
12. Working on this plan (read first)
13. Progress log
- Appendix A: Changes in revision 2

---

## 1. Purpose and scope

**Goal.** Let Qube use a chat model that runs wherever the user or their organisation chooses, and give answers as good and as reliable as that model can produce.

The model can run:
- **on this computer**, as today: LM Studio, Ollama, or a llama.cpp server;
- **on a company server**: vLLM, SGLang, NVIDIA NIM, TGI, llama.cpp, Ollama, or an internal gateway;
- **in a cloud tenancy**: Azure OpenAI, OpenAI, a LiteLLM or similar gateway in front of Bedrock or Vertex, or a hosted provider's OpenAI-compatible API.

For organisations, IT can pre-configure the connection and, with a Team licence, lock it down.

Revision 1 treated this as a connectivity problem. The review showed that reaching the server is only half the work. The other half is the **remote model contract**: how Qube shapes requests for a model it doesn't run and reads what comes back. It covers:
- **reasoning:** how a thinking model's output is handled;
- **sampling:** which generation settings Qube sends;
- **history:** keeping the conversation well-formed after a failure;
- **context:** sizing the prompt to the server's real window;
- **post-processing:** applying the same safeguards as the native engine.

Both halves are in scope, and the contract comes first (Phases 0–1).

**In scope:**

- The chat model, and the helper jobs that use it today: chat turns, memory extraction, and deep research decomposition and synthesis (§2.2).
- **The remote model contract:**
  - reasoning models (§5.10);
  - sampling policy (§5.5);
  - history hygiene (§5.5);
  - context taken from the server (§5.9);
  - one stream consumer with the safeguards that apply to remote servers (§5.7).
- Connection profiles and authentication, including a credential helper.
- Company-network TLS and proxies.
- Discovery of model, context and capabilities.
- Error handling.
- Transparency and consent.
- Managed configuration through the standard device-management channels.
- Enforcement, and an egress record.
- Per-turn telemetry, plus measured experiments on context use and prompt caching (§5.19).
- Fixing today's External Server bugs for current users, first.

**Out of scope for the first release:**

- Running the sidecar, embeddings, speech-to-text, text-to-speech or wake word remotely (CD5). §5.20 keeps them as later options.
- A Qube-hosted inference service or proxy (CD2).
- Vendor SDKs (CD1).
- Deploying Qube itself as a multi-user server.
- **Not planned at all (CD27):**
  - client-side failover or load balancing across endpoints;
  - response caching;
  - a remote sidecar.

  Gateways such as LiteLLM already do failover and load balancing.

---

## 2. Starting state (2026-12-14)

### 2.1 How External Server works today

- **The mode.** `qube.engine.mode` is `internal` or `external` (`core/app_settings.py:113`). External means "an OpenAI-compatible server on this computer".
- **One URL, held in memory only.**
  - `LLMWorker.api_url = "http://localhost:1234/v1/chat/completions"` (`workers/llm_worker.py:429`).
  - `set_provider(port)` (`:6122`) rebuilds it with another port.
  - Nothing can change the host, scheme or path, and nothing is saved.
- **The provider menu.**
  - It offers "Ollama (Port 11434)" and "LM Studio (Port 1234)" (`ui/views/settings/handlers/voice.py:598`).
  - At startup the label is picked with `is_port_open` (`core/network.py`), but `set_provider` is not called (`voice.py:610–613`).
- **Every request** is a bare `requests.post` with only `{"Connection": "close"}`:
  - no `Authorization` header and no `model` field;
  - certificates are checked against certifi's bundle, unless `REQUESTS_CA_BUNDLE` or `CURL_CA_BUNDLE` is set (see CV14);
  - proxies come from the environment and system settings;
  - the llama.cpp sampling settings are sent to every server (CV21).
- **Switching to External.**
  - It unloads the native model ("one brain at a time", `:6379`).
  - The toolbar model picker shows "Inactive — External Server" (`ui/main_window.py:3131`).
  - The Think button is hidden (`ui/views/conversations_view.py:5649–5666`).
- **Budgets.**
  - External turns take their context window from the Context limit setting, default 32,000 (`_active_context_window`, `:1092`).
  - Tokens are estimated at 4 characters per token.
  - The retrieval block is capped at 8,000 characters whatever the window (`core/retrieval_budget.py:131–171`; decision D12 of the retrieval work).
  - History is limited to 10 messages by default (`_bound_session_history`, `:1557`).

### 2.2 Call sites

| # | Call | Where | Used by | Streams | Notes |
|---|---|---|---|---|---|
| 1 | Main chat turn | `workers/llm_worker.py:5376–5530` | Every chat turn | SSE | `messages`, `temperature`, `max_tokens`, sampling from `_sampling_payload` (`:497`); `cache_prompt: false` on localhost. Inline loop; no tests |
| 2 | `generate()` | `:2208–2261` | Memory extraction (`workers/enrichment_worker.py:1182`, `max_tokens` 1000); deep research decomposition (`workers/deep_research_worker.py:131`, `max_tokens` **180**) | No | No HTTP status check; returns `None` when `content` is `null` |
| 3 | `_stream_helper_over_http` | `:2393–2470` | Deep research synthesis, through `generate_with_progress` (`deep_research_worker.py:210`) | SSE | Reads `reasoning_content` for progress only. A new thread per call (`:2325`) |
| 4 | KV flush hint | `_flush_server_kv_hint` (`:594`); callers `notify_active_session_changed` (`:627`) and `_ensure_cross_session_server_flush` | Switching sessions | No | Localhost only (`_is_local_llm_service`, `:515`) |
| 5 | Scenario replay and workflow | `core/conversation_replay.py:444`, `core/scenario_workflow.py:47` | Developer tools | No | Already take a URL and send `model` |

### 2.3 What the external server receives, and what stays local

**Sent to the server:**
- The chat turn as Qube assembles it: the system prompt, the history window, the user's message and attachment text, plus any Library excerpts, memories and web results the router adds.
- A background memory-extraction request after a turn, when memory enrichment is on (it is off by default).
- Deep research's decomposition and synthesis prompts, which include web findings.
- **Since 1.5.0 (added 2026-12-25), in the same chat request:**
  - the active custom instructions profile, and the user's own skills on a message that asks for them (`docs/adr/006-user-instructions-prompt-only.md`). The help pages for both already say so;
  - the whole text of an attached document when it fits the window Qube assumes, no longer only passages of it (CV37);
  - messages with their line breaks and indentation.

**Stays on this computer:**
- The sidecar's work: titles, contradiction judge, reflection labels, episode summaries, query rewrite, source digest, ingest blurbs and companion lines (`docs/sidecar_tasks.md`).
- Embeddings, the reranker and the Library index.
- Speech-to-text, text-to-speech and wake word.
- All databases and files.

For the consent text: Library *files* never leave the device, but excerpts of them do.

**First run still needs Hugging Face.** The sidecar (1.4 GB) and the search models are locked into the recommended download set (`core/bootstrap_manifest.py`); only the main chat model can be left out.

### 2.4 Native and external paths compared

| Capability | Native (`workers/native_llama_engine.py`) | External (`llm_worker.py:5376–5530`) |
|---|---|---|
| Reasoning separated from the answer, Think | Yes | Reasoning field dropped; inline `<think>` not filtered |
| Thinking off for helper jobs | Yes (`allow_thinking=False`, `:2685`) | No control |
| Model-specific output filters | Harmony, Gemma, delimiter grammar, thinking tags | Gemma and Mistral artefact strip only |
| Empty-output recovery | Non-streaming retry (`:2302–2335`) | None: blank reply, nothing saved |
| Output validation and retry | `run_output_validation_and_retry` (`:2363`) | None |
| Errors | Notices by kind | One generic message; partial text lost |
| Token counts | The model's tokenizer (S17) | Estimate |
| Context window | Loaded `n_ctx` | User setting |
| Tests | Extensive | Helper stream only (S62/S63 patch `requests.post`) |

Native validation and retry should **not** be ported. It retries with template changes (re-rendered and Alpaca-style prompts), and a remote server owns its own template. External needs only the parts that apply to remote servers (CD22, §5.7).

### 2.5 Building blocks to reuse

| Need | Existing piece |
|---|---|
| `/v1/models` URL and readiness poll | `core/scenario_workflow.py:27` (`models_url_from_chat_completions`, `wait_for_external_api`) |
| HTTP library | `httpx` 0.28.1, already pinned in `requirements.txt:28` and not yet used directly (CD16) |
| Keyring access | `core/knowledge/secret_store.py`. Only used when `QUBE_KNOWLEDGE_USE_KEYRING` is set; `keyring` is not in the requirements |
| Credential test and setup UX | `core/knowledge/provider_credential_test.py`, `ui/components/searxng_setup_wizard_dialog.py` |
| Licence gates | `core/capabilities.py:182` declares `team.policy`, `team.external_server_allowlist`, `team.audit_export`, `enterprise.sso` and `enterprise.policy_server`. The feature ids are at `:269`: `policy.org_profile_enforce`, `policy.external_server_allowlist` and `audit.session_egress_export`. Nothing uses them yet. Follow the `has_feature()` pattern in `core/library_pro_features.py` |
| Privacy card | "What leaves your device" (`ui/views/settings/sections/knowledge_web_discovery.py:683`) |
| Turn notices | `LLMWorker.turn_notice` → `main.py:838` (kinds `max_tokens`, `format_retry`) |
| Reasoning split and UI | `ReasoningChannelSplitter` (`core/reasoning_channel.py:117`, `feed` → `(reasoning, answer)`); `strip_saved_reasoning`; the `reasoning_streamed` and `reasoning_finished` signals; `REASONING_TOKEN_BUDGET` (2,048) and `REASONING_STREAM_EXTRA_S` |
| Output filters by model name | `is_gemma_model_identity`, `is_reasoning_family_harmony_leak_strip_candidate` (`core/qwen3_thinking_policy.py`), `strip_output_artifacts` |
| Stream guards | `create_stream_repetition_guard`, `OutputDegenerationStreamObserver`, `probable_max_tokens_truncation` |
| History fitting | `fit_history_to_token_budget`, `history_token_budget`, `retrieval_char_budget` (`core/retrieval_budget.py`) |
| Prompt layouts | `core/prompt_layout.py` (`resolve_prompt_layout(model_id=…)`) |
| Quality evaluation | `core/conversation_replay.py` (external backend), `tools/evaluate_citation_grounding.py`, `tools/evaluate_deep_research.py` |
| Settings schema | `assets/config/settings.schema.json` |

---

## 3. Findings (verified 2026-12-14, by code reading unless stated)

### 3.1 Revision 1 findings (re-verified by the review)

| ID | Finding | Evidence | Effect | Fixed in |
|---|---|---|---|---|
| CV1 | External mode can only reach localhost | `llm_worker.py:429`, `:6122` | No company or cloud endpoint is possible | C7, C8 |
| CV2 | The provider choice is neither saved nor applied at startup | `voice.py:598–613`; no settings key | After a restart, requests always go to port 1234. A user with only Ollama running sees "Ollama" while requests go to 1234 | C3 |
| CV3 | No request carries a `model` field | Call sites 1–4 | Ollama rejects every request. Verified live against Ollama 0.20.2: `400 {"error":{"message":"model is required",…}}`. Strict APIs need `model` too | C2 |
| CV4 | No authentication header, and a new TCP connection for every request (`Connection: close`) | Call sites 1–4 | Endpoints that need a key are impossible, and every remote request pays a TLS handshake | C7, C9 |
| CV5 | The main-stream parser accepts only `data: ` with a space (`:5426`). It reads `packet["choices"][0]` while catching only `JSONDecodeError` (`:5433`) | Code | A chunk with an empty `choices` list (Azure's content-filter chunk, usage chunks) raises, so the turn shows the generic error and the streamed text is lost. `data:` without a space gives an empty reply. The helper parser (`:2393`) already handles both | C4 |
| CV6 | `generate()` never checks the HTTP status (`:2253–2261`) | Code | Any error becomes `""`, so memory extraction silently does nothing | C5 |
| CV7 | External turns take their prompt layout from the internal model (`_resolve_turn_prompt_layout`, `:571`). `_truth_diff_context` logs the URL as the model name (`:1709`) | Code | A remote model gets messages shaped for whichever GGUF was last selected | C6 |
| CV8 | In external mode the context window is the Context limit setting (`_active_context_window`, `:1092`), and tokens are estimated (`_turn_token_counter`, `:355`) | Code; the help FAQ already explains it | History and retrieval budgets don't match the server. Ollama's small default context cuts prompts short without any error | C10 |
| CV9 | llama.cpp-specific sampling (`repeat_penalty`, `top_k`, `min_p`) is sent to every server | `_sampling_payload` (`:497`), `:5380` | Strict APIs such as OpenAI and Azure reject unknown parameters with a 400 | C10 |
| CV10 | One generic error for every failure, and any partial text is dropped | `:5516–5525` | The user can't tell a bad key from a server that is down | C5, C12 |
| CV11 | The main stream ignores `reasoning_content`, and Think is hidden for external | `:5430–5440`; `conversations_view.py:5649–5666` | A reasoning model shows nothing, no tokens and no progress, for its whole reasoning phase | C4, C17 |
| CV12 | `cache_prompt` and the KV hint depend on the hostname being localhost | `:515–520` | Fine today; must become server type plus locality | C10 |
| CV13 | The help FAQ says a provider can point at another PC | `assets/help/en/source/faq/internal-engine-vs-external-server.md` ("Privacy" bullet) | It describes something the UI can't do | C2 (wording), C13 |
| CV14 | **Corrected in revision 2.** Neither `keyring` nor `truststore` is a dependency. `requests` (2.33.1) trusts certifi, **unless `REQUESTS_CA_BUNDLE` or `CURL_CA_BUNDLE` is set** (`requests/sessions.py:769–774`). `httpx` reads `SSL_CERT_FILE` / `SSL_CERT_DIR` instead | `requirements.txt`; library code | Company CAs aren't trusted by default, and there is no keychain storage. IT can supply a company CA through the environment variable today, but it replaces the whole bundle rather than adding to it | C9, C15 |
| CV15 | `settings.json` is part of state backups | `core/state_backup/paths.py:27` | Secrets must not be stored in `settings.json` | C9 (CD6) |
| CV16 | Licence capabilities for policy, allowlist, audit and SSO are declared but unused | `core/capabilities.py:182`, `:269` | Ready to gate C22–C25 | C22–C25 |

### 3.2 Findings added by the review

| ID | Finding | Evidence | Effect | Fixed in |
|---|---|---|---|---|
| CV17 | **A failed turn leaves two user messages in a row.** The user message is saved before the request (`:2620`). On failure no assistant row is saved, and nothing merges consecutive same-role messages: `_bound_session_history` only drops a leading assistant message (`:1591`), and `_normalize_history` passes roles through (`core/prompt_renderers.py:76`) | Code. The native path special-cases this; the comment at `:5937` reads "would leave back-to-back user roles … breaks Mistral" | Templates that enforce alternation (Mistral, Gemma, several older Llama-family templates under vLLM, TGI or llama.cpp) answer 400 to every later turn in that chat, until the 10-message window slides past. On a shared server, 429s and 503s make this a routine path. *The server-side effect is to confirm with the fake server's strict mode (C1)* | C5 |
| CV18 | **Inline reasoning leaks into the answer.** The external loop has no thinking-tag filter (native creates one at `:5634`). `strip_output_artifacts(harmony_active=False)` (`:5478`) strips only Gemma and Mistral artefacts, and the UI sanitizer (`conversations_view.py:3837`) calls the same function | Code | On servers without a reasoning parser (many gateways, TGI, older llama-server), `<think>…</think>` is shown, spoken by TTS, saved, and sent to memory extraction. `strip_saved_reasoning` (`:1581`) only cleans *later* history | C4 |
| CV19 | **Helper jobs starve on reasoning models.** Native renders helper prompts with thinking off; external has no switch. On vLLM and OpenAI, reasoning counts against `max_tokens`: decomposition has 180, extraction 1000. When `content` is `null`, `generate()` returns `None`, `.strip()` raises inside the enrichment `try`, and the result is `""` with no reason logged | Code; servers' budget semantics [docs] | Deep research falls back to its heuristic decomposition and memory extraction silently does nothing, on the most common company models (Qwen3, R1 distills, gpt-oss) | C5 (logging), C11 |
| CV20 | **Chat replies can be eaten by reasoning.** The default reply limit, 4096 (`core/app_settings.py:146`), includes reasoning tokens on vLLM and OpenAI | Code; [docs] | Long reasoning leaves a cut or empty answer. Nothing is saved, and CV17 follows | C11 |
| CV21 | **Local sampling defaults go to remote models.** `top_p 0.95`, `top_k 40`, `min_p 0.05`, `repeat_penalty 1.1` and `temperature 0.8` (`core/app_settings.py:143–152`) override the generation settings the server's operator or model vendor chose. The generation-risk profile can raise `repeat_penalty` further (`core/generation_risk_profile.py:34`). Revision 1's proposal to send `repeat_penalty` to vLLM as `repetition_penalty` would change what it means. llama.cpp penalises the last 64 tokens (`repeat_last_n`); vLLM penalises every token in the prompt and the output, so it would steer the model away from the names and figures in the retrieved sources | Code; vLLM and llama.cpp docs [docs]; the effect on answers is to measure (§7.6) | Lower answer quality on remote models, and 400s on strict APIs. OpenAI reasoning models also reject `max_tokens` and any temperature but the default | C10 |
| CV22 | **Overflow fails loudly on some servers and silently on others.** With the Context limit setting larger than the server's window, vLLM and OpenAI reject a request whose prompt plus `max_tokens` exceeds the model's maximum. Ollama truncates without telling (CV8) | Code; [docs] | A generic error then CV17, or answers built from a cut prompt | C10 |
| CV23 | **Budgets only shrink.** Retrieval is capped at 8,000 characters whatever the window (`cap_chars=MAX_TOTAL_RETRIEVAL_CHARS`, `:1135`, `:1175`; `core/retrieval_budget.py:169`). History defaults to 10 messages. Attached files always go through file-scoped retrieval (`_turn_source_filter`, `:2878`), never whole. **2026-12-25:** no longer true for attached files; since 1.5.0 a small one goes in whole, and a larger one does for a task on all of it (CV37). The rest of the row holds | Code; D12 of the retrieval work was decided on local models | A 128k-context company model answers from at most about 2k tokens of evidence, the same as a 4B laptop model. *Whether more evidence helps is to measure (C19)* | C19 |
| CV24 | **A stalled stream is reported as a connection error.** `requests` wraps a read timeout during streaming as `ConnectionError` (`requests/models.py:827–828`), so `except requests.exceptions.Timeout` (`:5516`) never catches it | Library code | A stall shows "(Connection Error)", and the error classifier must look through the wrapper. `httpx` raises `ReadTimeout` directly (C7) | C5, C7 |
| CV25 | **Content filtering isn't recognised.** Azure ends a stream with `finish_reason: "content_filter"`, or rejects a prompt with a 400 carrying `code: content_filter` | Code; [docs] | The user sees a cut reply or a generic error instead of "the server's filter blocked this" | C5 |
| CV26 | **The external path is inline and untested.** About 150 lines inside `_execute_llm_turn` (`:5376–5530`), with none of the native safeguards (§2.4). The only external tests are the S62/S63 helper tests | Code | Every future quality fix must be built twice, or external falls behind | C7 |
| CV27 | **The first message changes from turn to turn.** The system message is the route's persona plus per-turn suffixes: skills, reply shape, salience, preferences, disclaimers and the date (`compose_system_prompt`, `core/prompt_blocks.py:533`; suffixes `:220–470`). Retrieval sits on the last user message (`core/prompt_renderers.py:233–248`) | Code; *how often it changes is Q14* | Server prefix caches break near the top whenever the route or a hint changes. vLLM (prefix caching on by default in its V1 engine), SGLang, and Azure and OpenAI (prefixes of at least 1,024 tokens, with cheaper cached tokens) then process the whole history again. The cost is latency on shared GPUs and money on Azure or OpenAI | C20 |
| CV28 | **First run fails on locked-down networks.** It downloads the sidecar and the search models from Hugging Face (`core/bootstrap_download.py`, `core/bootstrap_manifest.py`); both are locked into the recommended set | Code | Behind a TLS-inspecting proxy, setup fails before inference is configured, and so do web search and knowledge adapters. Levers that work today: `REQUESTS_CA_BUNDLE`, `HF_ENDPOINT` (an internal mirror), `HF_HUB_OFFLINE` with pre-placed files | C15 |
| CV29 | **Ollama details** (live, Ollama 0.20.2, 2026-12-14). `GET /v1/models` returns `"data": null`, not `[]`, when no model is pulled. Errors use the OpenAI shape: `{"error":{"message","type","param","code"}}`, with `404 not_found_error` "model 'x' not found" for an unknown model | Live | Discovery must accept `data: null`. The error classifier can read `type`, `code` and `param` before matching message text | C2, C5 |
| CV30 | **Helper streams run on a new thread per call** (`threading.Thread(target=self._stream_helper_over_http …)`, `:2325`) | Code | Revision 1's one-session-per-thread design (`threading.local`) would give every helper call a new session that is never reused or closed | C7 (CD9) |

### 3.3 Findings added by Phase 0's kick-off review (2026-12-25, `74a980c`)

"Reproduced" means today's `LLMWorker` was run against a throwaway fake server. No model was used.

| ID | Finding | Evidence | Effect | Fixed in |
|---|---|---|---|---|
| CV31 | **Stop doesn't work on an external server** (settles Q15). `cancel_generation` closes the response from another thread. While text flows, the reader then fails with `'NoneType' object has no attribute 'read'`, which counts as a connection error. While the server is silent, between tokens or before the first one, closing doesn't wake the reader at all | Reproduced: Stop in a gap, and Stop before the headers, ended only when the read timeout did (180 s in the app) | The partial reply is lost and "Sorry, my brain encountered an error." is shown for the user's own Stop. In a silence, the worker stays busy for up to 180 s: the server keeps generating, and `generate_response` ignores the next message (`:2547`) | C4a |
| CV32 | **A reply that was cut short can look finished.** A stream that closes cleanly with neither a `finish_reason` nor `[DONE]` is saved as a complete reply, and so is one that ends with `content_filter`. A dropped connection loses the text instead | Reproduced | The user can't tell a cut answer from a whole one | C5a |
| CV33 | **`ReasoningChannelSplitter` misses reasoning without an opening tag.** Some templates open `<think>` in the prompt, so the server's text has only the closing tag. The splitter then treats all of it as the answer. `split_saved_reply` does recognise it | Reproduced with the splitter and with a whole turn | C4 as first designed would still show, speak and save that reasoning | C4b |
| CV34 | **Deep research text is garbled on servers that send no charset.** `requests` reads `text/event-stream` without a charset as ISO-8859-1, and the helper asks it to decode (`iter_lines(decode_unicode=True)`, `:2803`). It also splits lines at U+2028 and U+0085, and drops those chunks. The main stream decodes UTF-8 itself and is correct | Reproduced: "Café" becomes "CafÃ©". Ollama 0.20.2 and llama-server send no charset (source), nor does LM Studio 0.4.9 (recorded, C1b), so this affects today's users | Findings with accents, dashes or non-Latin text are unreadable | C4a |
| CV35 | **The KV hint blocks.** `notify_active_session_changed` sends it on the UI thread, with timeouts of 5 s and 25 s, whenever the user opens another chat. The first turn in another chat waits for it too, before its own request. Today Ollama refuses it at once for lack of a model; with a `model` it would run, and could load the model just because a chat was opened | Reproduced: a server that took 4 s froze the call for 4 s | The window freezes on a busy server. C2 would make this worse on Ollama | C2a |
| CV36 | **A turn notice can be invisible.** `turn_notice` becomes a notification, which is dropped when notifications or their category are off, and in do-not-disturb (`core/notification_service.py`, `_deliver`) | Code | With §5.8 as written, a failed turn could end with no message at all | C5a |
| CV37 | **1.5.0 sends much larger requests to servers whose window Qube doesn't know.** Retrieval was capped at 8,000 characters; an attached document is now sent whole when it fits the Context limit setting. Nothing clamps `max_tokens` to what is left, as the native engine does | Reproduced, estimated tokens of prompt plus `max_tokens` at the default 32,000: 24,279 for a 150-passage document sent whole, 4,244 for a plain question. At a setting of 4,096: up to 6,062, more than the window. Ollama's default window is 4,096 on machines with under 23 GiB of VRAM, and it cuts the prompt silently (source, 0.20.2; **live** in C1b: with a 4,096 window, a prompt of 7,550 tokens and a longer chat both got a normal 200. The first lost the instructions and a fact at the start and answered wrongly; the second lost the turn with the user's name. The only sign was `prompt_tokens`, 4,096 and 1,539) | Qube tells the model it has the document's whole text while the server has cut it. Other servers refuse the request. This makes CV8 and CV22 more urgent, and C2 brings Ollama's users into it | C2c (CD35); the clamp stays in C10 |
| CV38 | **More than the layout follows the internal model.** `instructions_stay_in_system=self._harmony_model_active()` (`:5766`) is always false on an external server, so gpt-oss there gets the user's instructions before the question, where it follows a contradicting message less often (UD53 of the user instructions plan) | Reproduced for CV7: with Mistral 7B v0.3 picked for the internal engine, an external turn is sent with no system message. Code for gpt-oss | Instructions are followed less well on external gpt-oss | C6 |
| CV39 | **`/v1/models` lists more than chat models** (part of Q11). Ollama lists every pulled model, embedding models included, with `owned_by` set to the model's namespace and no context. llama-server lists the one loaded model, with `owned_by: "llamacpp"` and a `meta` that can be null and holds the *training* context (`n_ctx_train`), not the running one. LM Studio lists every downloaded model, loaded or not, embedding models included, with `owned_by: "organization_owner"` and nothing else to tell them apart. Its `/api/v0/models` adds `type` (`llm`, `vlm`, `embeddings`), `state` and `max_context_length`; `/api/v1/models` adds `loaded_instances` and, for reasoning models, the options `capabilities.reasoning` allows | Ollama 0.20.2 and llama.cpp source; Ollama's empty list and LM Studio's three lists live, with no model loaded | "Exactly one model" isn't proof that it's a chat model, and `n_ctx_train` must not be used as the window | C2a, C10 |
| CV40 | **Ollama's reasoning switch is `reasoning_effort`** (answers Q9 and part of Q12, from source): `"none"` turns thinking off, and any value but high, medium, low or none is a 400. Its OpenAI endpoint has no `think`, `top_k`, `min_p`, `repeat_penalty`, `cache_prompt` or `chat_template_kwargs` field, so those are ignored. With no `top_p` it uses 1.0. llama-server also reads `reasoning_effort: "none"` and `chat_template_kwargs`. **LM Studio** takes `reasoning_effort` too (none, minimal, low, medium, high, xhigh; anything else is a 400): `"none"` turned reasoning off on Nemotron 3 Nano 4B, and did nothing, without an error, on Phi-4 mini reasoning, whose `capabilities.reasoning.allowed_options` is only `on`. It ignores `chat_template_kwargs` and unknown fields | Ollama 0.20.2 source; llama.cpp README. Confirmed on a running Ollama with qwen3:0.6b (C1b): `"none"` gives an answer with no reasoning, `chat_template_kwargs` changes nothing, and `minimal`, which LM Studio takes, is a 400 like any other word. LM Studio 0.4.9, live | C11 can use one switch on all three, and read from LM Studio whether a model has it. §5.10's `think: false` for Ollama is wrong | C11 |
| CV41 | **LM Studio answers for another model than the one asked for.** With one model loaded, a request naming a model it doesn't know gets a normal 200 from the loaded one. Only the reply's `model` field tells. It also accepts a request with no `model`, and two user messages in a row, on both models tried | LM Studio 0.4.9, live (C1b) | A chosen model that was removed or renamed goes unnoticed, and the model shown for the reply would be wrong | C2a (compare the reply's `model`, log it), C12 (show it) |
| CV42 | **LM Studio refuses a prompt larger than its window with a bare string:** a 400 with `{"error": "The number of tokens to keep from the initial prompt is greater than the context length (n_keep: 7520>= n_ctx: 4096). …"}`. No code and no `param`; its other errors have OpenAI's shape | LM Studio 0.4.9, live (C1b) | The overflow check must read both shapes, and know these words | C5a (kind and text), C10 (overflow retry) |
| CV43 | **A short menu in Settings hides part of its last entry.** The height counts 32 px an entry, but the theme draws 44: with two entries, 14 px are cut and a scroll bar shows | `prestige_menu.py`, `_build_prestige_menu`; rendered offscreen (C2b) | Cosmetic, and older than this plan. The Model menu measures its entries instead | Outside this plan; C2b for its own menu |
| CV44 | **Ollama reports no window until the model is loaded,** so the first message still goes by the Context limit, and so does the first one after a pause: Ollama unloads an unused model after 5 minutes | Reproduced on the fake server: a 150-passage document as the first message is sent whole, about 21,800 tokens for a window of 4,096. The 5 minutes: `expires_at` in C1b's live `/api/ps` | A document attached to a first message is still cut silently, which is a common way to start | C2d for Ollama. LM Studio with a model it hasn't loaded: C10 |
| CV45 | **The filters chosen by a model's name would do harm.** §5.7 wanted the Gemma and the Harmony clean-up of the built-in engine on external replies too | Run on sample replies. Gemma: `<\|channel>thought`, a thought, `<channel\|>` and an answer come out as the thought and the answer together. Harmony, on a gpt-oss reply the server didn't parse: only the word "analysis" is left, and good replies lose a closing "..." | They were made for the built-in engine's own prompts. Servers that know these models send the reasoning in a field; no recording has such markers | — (CD40) |
| CV46 | **A saved answer that quotes a closing tag on a line of its own loses its start in the next turn's history.** `strip_saved_reasoning` can't tell it from old replies that carry reasoning | `strip_saved_reasoning` on such an answer in a code block | Both engines, rare, and only what the model is told: the chat shows the whole answer | — |
| CV47 | **A reply whose first sentence is long can freeze Qube.** `extract_referent_from_assistant_answer` (`core/discourse_answer_patterns.py`) runs patterns whose time doubles with every few words like "the" or "and", because `re.I` lets a name match any word | Measured on ordinary words without a full stop: 0.001 s for 200 characters, 0.2 s for 400, no end within 25 s for 800. A loop that Qube itself stopped does the same | Both engines, and older than this plan. The whole window stands still, as Python runs nothing else meanwhile | A fix of its own, off `main` |
| CV48 | **On LM Studio the model's name is usually unknown,** as "Loaded model" is the default. The layout is then the standard one, and a loaded gpt-oss gets the user's instructions before the question, where it follows a contradicting message less often (UD53) | Test of C6 with an empty name. LM Studio's `/api/v0/models`, which every turn already reads for the window, gives the loaded model's `id` beside `loaded_context_length` | gpt-oss, and models that need another layout, are served less well on LM Studio's default | C6b |
| CV49 | **A message over 14,000 characters is shortened without telling the user,** on both engines and whatever the window (`_bound_session_history`, `CHAT_HISTORY_SINGLE_MESSAGE_MAX_CHARS`). Only the model reads that it was cut. Older than this plan | Live, 2026-12-25: 63,389 pasted characters became about 14,000, with no notice. Ollama then cut the prompt again, from 5,727 to its 4,096 tokens (CV22), as rows of figures take about 2.5 characters a token, not 4 | A long pasted text is answered from its first part, or from its last part once the server has cut it, and nothing says so | C10e (CD45); the server's half is C10d |
| CV50 | **Ollama goes on reading a prompt after the client has hung up.** Stop before the first word is immediate in Qube, but the model works on | Live, 2026-12-25, Ollama 0.20.2, Mistral 7B on the processor: after Stop, all 8 cores stayed busy for the 6 s measured. The same with plain `curl`: the request ended with it, the model read on for the 45 s measured. Stop while thinking or mid-answer does end the work | The next question waits until the old prompt is read | None: it is Ollama's own behaviour, and closing sooner doesn't change it |
| CV51 | **"Raise Max reply tokens" can be the wrong advice.** When a model spends the whole reply on thinking, the notice says so and names that setting. But a brief question's limit is Qube's own, lower one, and the window can be the real bound | Live, 2026-12-25, Phi-4 mini reasoning on LM Studio: a request with `max_tokens` 1,536, the setting being 4,096 | The user changes a setting that may not help | C10b (CD46). Reproduced 2026-12-26: with a window of 2,048 the reply was bounded at 1,536, and the notice named the setting of 4,096 |
| CV52 | **Helper jobs always send a system message,** also to a model whose template refuses one. Chat turns fold it into the question for such a model (C6); `generate()` and `_stream_helper_over_http` don't. C6's note that the server's own template sorts it out holds for Ollama, not for LM Studio | Live, 2026-12-25, LM Studio with Mistral 7B v0.3: six of six memory extractions and both deep research calls refused with 400, "Only user and assistant roles are supported!". With a name that doesn't tell the layout, chat turns fail the same way | Memory learns nothing, without a word; deep research has no findings | **Helpers fixed in C6c (2026-12-25).** A name that doesn't tell: a retry without the system message, in C10c (CD47). Reproduced 2026-12-26 for a chat turn. **llama-server never refuses it:** it puts the system text into the next message itself (source and live, b13368) |
| CV53 | **An answer can arrive as reasoning.** When the model answers without thinking first, LM Studio still puts the text in `reasoning_content`. Qube shows it folded under Think and says that there was no answer | Live, 2026-12-25, Nemotron 3 Nano 4B: 6 of 72 messages, all with `finish_reason` "stop" and 100 to 320 characters, each a whole answer. The same request sent five times more was answered normally | The answer is there, and the chat says that it isn't; it isn't saved | The line in the chat now points to the thinking (C6c). Taking it as the answer could show real thinking as a reply: measure first, in C11b (CD48; CV63) |

On Linux, with `HTTP_PROXY` set and no `NO_PROXY`, requests to this computer go through the proxy (Q8; reproduced on 2026-12-26).

### 3.4 Findings added by Phase 1's kick-off review (2026-12-26, `aa91c63`)

"Reproduced" means on the fake server, without a model. "Source" means read in the named version, not yet seen live.

| ID | Finding | Evidence | Effect | Fixed in |
|---|---|---|---|---|
| CV54 | **A turn can go to another server than the one it began with.** The worker reads `self.connection` anew for the window, the layout and the request, so a server picked while Qube still searches gets this turn, not the next one | Reproduced: a turn that began on server A sent its only request to server B | The prompt was fitted to the wrong window and layout. With remote servers it matters more: the user agreed to one server, and the text goes to another | C7d |
| CV55 | **`httpx`'s own helpers would bring back fixed bugs.** `iter_lines()` also splits at U+2028 and U+0085 (CV34), and `json=` writes the body differently and can't encode a lone surrogate | Reproduced: a piece with U+2028 disappears; half an emoji raises `UnicodeEncodeError`, where `requests` sends it | Lost text, and a turn that fails for one broken character in a pasted text or a document | C7a splits lines and writes JSON itself |
| CV56 | **A connection kept open can die at the moment it is used again.** vLLM closes an idle one after 5 s (source, 0.35.0), the same 5 s that `httpx` keeps it. llama-server b13368 does too: it announces `timeout=5` and closed after 4.7 s (live) | Reproduced with a server and client of equal limits: 5 of 30 requests failed (`RemoteProtocolError`, `ReadError`); none of 30 with a shorter limit in the client | A random error on every so many messages to a remote server | C7e |
| CV57 | **Today a redirect is followed, and can turn a question into something else.** After a 302, `requests` asks for the new page with GET and without the question | Reproduced: 302 ends in a GET with status 200. `httpx` doesn't follow | An unreadable reply instead of an explanation; with a key, a risk of sending it on | C7a, C8b |
| CV58 | **llama-server now tells its running window,** as `meta.n_ctx` in `/v1/models` and as `default_generation_settings.n_ctx` in `/props`. Both need the key. While it loads a model, everything but its health page answers 503, "Loading model" | Source, b13368; live on the LAN machine (2026-12-26): both fields are there, `/v1/models` without the key is a 401. That server ran with the model's full window, so running and maximum were the same number; one more look with a smaller window is due. Corrects CV39 for new builds; older ones list only `n_ctx_train` | Answers Q2. One request gives the model and its window | C10a |
| CV59 | **vLLM 0.35.0 asks for less than §5.3 says.** `model` is optional, an unknown one is a 404. Fields it doesn't know (`repeat_penalty`, `cache_prompt`) are ignored. A `max_tokens` that doesn't fit beside the prompt is shortened; only one above the whole window is refused, and so is a prompt above it ("This model's maximum context length is N tokens"). Reasoning comes in `reasoning` | Source. Older versions refused prompt plus `max_tokens` (CV22) | The clamp stays, for older versions and other servers. Always naming the model is right all the same: gateways need it | C10a, C10b |
| CV60 | **`reasoning_effort: "none"` is understood by all five servers,** on LM Studio only for models that allow it. vLLM 0.35.0 and SGLang 1.0.1 turn it into the template's `enable_thinking: false` (not for gpt-oss on SGLang); llama-server b13368, Ollama and LM Studio read it themselves (CV40). LiteLLM 1.115.1 passes it and `chat_template_kwargs` on for `hosted_vllm/…`; for an `openai/…` route, its list of supported fields has no `reasoning_effort`, and it refuses unless `drop_params` is on, in the source with status **500**, not 400 | Source; live for Ollama and LM Studio. On llama-server live only that a model that doesn't think accepts every switch, nonsense values included, without a refusal | One switch to try first instead of one for each server. `chat_template_kwargs` stays as the second try, for older versions | C11a |
| CV61 | **TGI is no longer developed:** its repository is archived, and the last release is 3.3.7 | GitHub, 2026-12-26 | No code of its own (`GET /info`, Q6). It works as an `openai` server | — |
| CV62 | **Two things are planned later than they are needed.** The rule against plain `http://` on the internet (CD8) is in C15, Phase 2, but keys are sent from C8 on. `locality.py` is in C13, but C8, C10b and the consent need it | The plan itself | Phase 1 would send a key and whole chats unencrypted over the internet | C13a comes first (CD44) |
| CV63 | **"It ended by itself" doesn't tell an answer from thinking** (CV53) | The recordings of Phase 0's gate: 8 replies ended with `stop` and held only reasoning. Nemotron: 6 of 6 were whole answers of 100 to 320 characters. Phi-4 mini reasoning: 2 of 2 were thinking, 780 and 9,545 characters | A simple rule would have shown Phi's thinking as the reply | C11b measures more (CD48) |
| CV64 | **The overflow retry can't re-fit the prompt as §5.9 says.** History and sources are fitted in the middle of the turn (`workers/llm_worker.py:5541`, an attached document at 4204), long before the request (6049). Going back would search again, and could change the sources already shown | Code | The retry must work on the finished messages | C10d (CD49) |
| CV65 | **Qube counts far too few tokens for tables, JSON, code and some languages** on external servers. It has no tokenizer there and reckons 4 ASCII characters a token, and one token for any other character | Live, llama-server with Mistral 7B v0.3, texts of 3,000 characters. Qube's estimate as a share of the real count: English 116 %, French 91 %, Chinese 86 %, Romanian 80 %, German 69 %, Python 63 %, JSON 48 %, Markdown table 41 %, CSV 35 %, bare figures 25 % | A prompt that Qube thinks fits can be two to four times too long. The server refuses it, or Ollama cuts it silently. §5.9's floor of 3.0 characters a token can't correct that, nor can one average for each model | C10d. Qwen2.5's tokenizer on vLLM, same texts: English 117 %, French 92 %, Chinese 148 % (1 token a character), Romanian 83 %, German 76 %, Python 73 %, JSON 47 %, Markdown table 46 %, CSV 35 %. Counting words, digits and punctuation apart gives, on Mistral / Qwen: English 108 / 109 %, French 87 / 91 %, Romanian 78 / 80 %, German 65 / 72 %, Python 85 / 98 %, JSON 112 / 111 %, table 84 / 93 %, CSV 92 / 91 %, Chinese 102 / 176 %. Two tokenizers and short made-up texts only. The proposal comes with C10d |
| CV66 | **A model's name can be a full path on the server's disk.** llama-server without `--alias` lists the file's path as `id` | Live, b13368 | The Model row and the toolbar would show a long path. It can hold a user's name, and it would reach the connection report and the routing record | C10a (show the file's name, send the full id), C12d, C14 |
| CV67 | **A Deep Research run begun on the built-in engine finishes on the external server when the user switches the engine meanwhile.** The run asks for the engine again before it writes the findings; a chat turn is stopped at a switch, a research run isn't | Reproduced with a fake server: the findings' request, with all sources in it, went to the external server | The user began something on their own computer, and it leaves it. CV54 is about servers only, so C7d doesn't cover it | CD52, C13b |
| CV68 | **A server that says it has finished but doesn't close held the turn for 180 s, and the whole reply then counted as broken off.** The turn waited for `[DONE]` or the end of the connection | Reproduced with a fake server on `8c7a234` | Rare: a proxy or a small server that leaves the connection open | Fixed in C7e |
| CV69 | **Stop is lost when it comes before the turn's thread has started.** `run()` cleared `_cancel_requested` as its first step, so an earlier Stop is forgotten and the whole reply is written | Reproduced by starting the thread late, on `c403628` and before; seen once in a busy test run | Both engines; needs a very busy computer, or a very quick Stop | Fixed for both engines in a commit of its own (agreed 2026-12-26): `generate_response` clears it, before the thread starts and only when no turn is running |
| CV70 | **Qube's speed (tokens per second) counts words, not tokens.** It does so on the built-in engine and on external servers. Against the servers' own counts, in the recorded streams: 11 words for 15 tokens, 17 for 21, 68 for 109 | C14, C7c's captures | The speed shown is about 20% to 40% too low. §5.7 wants the server's count when there is one; then external replies would look faster than built-in ones for no reason but the counting | Agreed (2026-12-26): the display stays as it is for now; later both sides count real tokens at once |
| CV71 | **vLLM doesn't say how much too long a prompt is.** Whatever its length, the 400 says "your prompt contains at least 32769 input tokens" for a window of 32,768. llama-server and LM Studio give the real count | Live, vLLM 0.36.0, prompts of about 33,000 and 40,000 tokens | What must leave the request depends on Qube's own count (CV65). A count that is too low makes the only retry fail too | C10d (CD55) |
| CV72 | **§5.9's threshold for a prompt that was cut silently gives false alarms.** It warns when the server counts less than 0.6 of Qube's estimate. For Russian and Arabic today's estimate is 2.4 times the real count on Qwen2.5 | Live, vLLM 0.36.0: 28 made-up texts of different kinds. Today's estimate as a share of the real count: lowest 25 % (figures), median 96 %, highest 241 %, under 80 % for 10 of 28 | A warning on every long chat in Russian | C10d (CD55) |
| CV73 | **Thinking off can empty a job that worked with thinking.** C11a saves the switch for the model, so a planning that needed it also takes the thinking from memory extraction, whose limit left room for it | Live, 2026-12-26, Ollama with qwen3 0.6B, made-up text. Plannings with text: 3 of 20 before, 20 of 20 with C11a. Memory jobs: 20 of 20 gave text both ways, but in a second run of 6 each, read one by one, 3 of 6 held facts with thinking and 0 of 6 without: every reply was `[]` | "Gives text" is too weak a test for memory jobs. The switch goes only with the kinds of job that ran out of room on that model (CD56). The built-in engine never thinks in helper jobs; Qwen3.5 4B on vLLM finds the facts without thinking (20 of 20) | C11a |
| CV74 | **The memory prompt shows its examples with doubled braces** (`{{ … }}`, three times), left over from a format string. A small model copies them, and `_extract_json_facts` then finds nothing. Older than this plan, both engines | `workers/enrichment_worker.py`; live, 2 of the 3 replies with facts in CV73's run were written that way, and lost | Facts are found and dropped. **Fixed 2026-12-27:** the examples have single braces, in the prompt of both engines | #151, `e2a003e` |
| CV75 | **What a LiteLLM gateway does with Qube's requests.** Both kinds of route pass every field on: the sampling fields, `max_completion_tokens`, `stream_options`, `chat_template_kwargs`, a made-up one, and `reasoning_effort`, which the source (CV60) had suggested an `openai/…` route refuses. Refusals of vLLM come through as 400 with `param` kept, `body.` before it at times. **After a 404 (a model vLLM doesn't have) the route is shut for 5 s:** every request gets a 429 with `Retry-After: 5`. A 400 doesn't shut it | Live, 2026-12-26, LiteLLM 1.114.1, vLLM 0.36.0, 15 requests on each route | A retry right after a refused field works. A 500 from LiteLLM itself wasn't seen; the rule for it stays, with the wait for a 429 after it | C10c |
| CV76 | **Qube could crash while it quit, after everything was saved.** When the application goes, PyQt walks through its table of wrapped objects and deletes those that Python owns. Deleting windows runs Python code (an event filter on the application is enough; Qube has four), which adds objects. When that fills the table, PyQt replaces it, and the walk goes on in the old, freed one. Nothing to do with C12c, whose tests only made the table larger | The source of `PyQt6_sip` 13.11.1 (`sip_api_visit_wrappers`, `reorganiseMap`) and PyQt6 6.11.0; the freed table seen in the debugger; a program of 25 lines without Qube crashes the same way. With `PYTHONMALLOC=debug`, part 3 of the suite crashed 4 of 4 times before the fix and 0 of 3 after | Fixed: `core/qt_exit.py` deletes the same objects from a list, before the application goes (`qube_entry.run`, and `tests/conftest.py`). PyQt's walk then changes nothing in its table. The bug itself is PyQt's; it isn't reported there yet | A fix of its own |

### 3.5 Findings added by Phase 2's kick-off review (2026-12-28, `846db24`)

"Reproduced" means on fake servers on one Linux computer, without a model. "Source" means read in the named version. "[docs]" means Microsoft's pages, not seen live.

| ID | Finding | Evidence | Effect | Fixed in |
|---|---|---|---|---|
| CV77 | **A request can go to the system's proxy although the server is on its list of exceptions.** `httpx` 0.28.1 reads only `NO_PROXY`, and no ranges of addresses in it. The lists that Windows and macOS keep are known only to Python's `proxy_bypass()`, which it never asks. A SOCKS proxy ends in an `ImportError` or `ValueError` that no caller expects, and a proxy that refuses is reported as a server that isn't running | Reproduced for `NO_PROXY` and SOCKS; the two systems' lists from source, and imitated. `requests`, which Qube used before C7a, honours all of these lists | On a company network, a server inside it can't be reached, or an `http://` one gets the chat and the key by way of the proxy, unencrypted. Only servers that aren't on this computer; in no release yet | C15a |
| CV78 | **A server that wants a client certificate is asked three times, and the message is wrong:** "doesn't answer over https://… some servers only take http://". With TLS 1.3 the refusal comes only while the reply is read, so it looks like a broken connection | Reproduced | Nobody could guess the reason | C15c |
| CV79 | **The app-wide switch of CD30 doesn't reach web search.** `inject_into_ssl()` changes Python's encryption; web search uses `curl_cffi`, which has its own and takes only a file (`SSL_CERT_FILE`, `CURL_CA_BUNDLE`, `REQUESTS_CA_BUNDLE`, else `certifi`'s) | Reproduced: `requests` and `urllib` accept a server with a private CA after the call, `curl_cffi` doesn't | Behind a proxy that opens encrypted connections, web search would go on failing with the switch on | C15d |
| CV80 | **A mirror of Hugging Face doesn't cover the whole first run.** `HF_ENDPOINT` reaches the language, search and Whisper models. The voice comes from GitHub, and the check whether Hugging Face can be reached has its address built in | `core/tts_models.py:26`, `workers/hf_connectivity_probe_worker.py:14` | With a mirror, voice output is missing, and Qube may say that it is offline. Adds to CV28 | C15e; the guide (C23) |
| CV81 | **Without the sidecar, chats keep "New Conversation" as their title,** and the first run doesn't expect somebody who has a server: only its advanced view lets the sidecar be left out, and "Model required" speaks of a local model only | Code. Memory works without the sidecar: the chat model finds the facts, and a simple rule decides about contradictions | CD28's lean installs work, but not well | C15f |
| CV82 | **`reasoning_effort: "medium"` is the wrong way to switch thinking on** (§5.10). Ollama refuses it with a 400 for a model that can't think. llama-server only hands it to the template and doesn't switch thinking on. vLLM does switch it on. Without any field, Ollama and llama-server let a model think that can | Source: Ollama 0.20.2, llama-server b13368, vLLM 0.36.0 | "On" needs nothing where the model thinks by itself, else `enable_thinking: true` | C17a, C17c |
| CV83 | **Azure OpenAI's v1 path works with what Qube has:** the address, the key in `api-key`, the deployment as `model`, `max_completion_tokens` once the server asks for it. Pasting only the resource's address gives `/v1`, where Azure has `/openai/v1`. The older path with `?api-version=` is refused | Reproduced for the address and the header; the rest [docs]. Azure API Management also offers the v1 path, with the deployment in the body [docs] | C16 is mostly done | C16a |
| CV84 | **A steady first message alone does little for a server's prompt cache.** The history holds ten messages, so in a longer chat the oldest leaves on every turn, and everything after it moves | Counted on 300 turns of Phase 1's gate, made-up chats. Share of the prompt equal to the start of the one before, median: 8 % today; 84 % in the first five messages and 38 % later when the first message never changes; 87 % when the history doesn't slide either | C20's layout can't reach its aim alone | C20 (CD66) |
| CV85 | **Q14 can't be answered from the routing records.** They leave the prompt out on purpose, and hold no fingerprint of it either | `mcp/routing_debug.py:122` | Counted on made-up chats instead | — |
| CV86 | **§7.6's question set doesn't exist.** `eval/` has documents, retrieval questions and labelled citations, but no questions with their expected points | `eval/`, `tools/` | C19 needs a stage of its own before it can begin | C19 (CD66) |
| CV87 | **Models that think only when asked use two different names for the switch.** Gemma 4 takes `enable_thinking: true`; IBM Granite 3.2 and DeepSeek-V3.1 take `thinking: true`. C17c's brief has only the first | vLLM's page "Reasoning Outputs" (latest, read on 2026-12-28); the chat templates of Gemma 4 E2B and E4B, line 186: `enable_thinking` is false by default | C17c sends both names in the one extra request (agreed 2026-12-28). vLLM 0.36.0 takes a name that the template doesn't know, checked with Qwen3.5 and Gemma 4 | C17c |
| CV88 | **Such a model doesn't think about every question.** Asked to think, Gemma 4 E2B did so for 1 of 30 requests with "Reply with the word OK", the connection test's text, but for 30 of 30 with a sum, a small riddle and counting letters. Without being asked: 0 of 120 | `../qube-scratch/inference/c17c/questions.py`, vLLM 0.36.0, 64 tokens, three temperatures | The extra request asks "What is 17 times 24, minus 9?". In a chat, a reply without thinking doesn't make Qube forget that the model can | C17c |
| CV89 | **On Linux, `SSL_CERT_FILE` and `SSL_CERT_DIR` replace the system's list in `truststore`**, for OpenSSL reads them so. On Windows and macOS it ignores them. CD61 wants them beside the list | truststore 0.10.5, source; live, 2026-12-28 | Qube loads the system's list itself when one of them is set, and the files on every system | C15b |
| CV90 | **On Windows `truststore` can give the wrong reason.** When a file is trusted beside the system's list, it raises what the system said and drops what was wrong with the file's: an expired certificate looks like an unknown issuer | truststore 0.10.5, source | There the message names all three reasons | C15b |
| CV91 | **An `https://` proxy was checked against `certifi`'s list**, whatever Qube gave the client: `httpx` makes a context of its own for it | httpx 0.28.1; test | It gets the same certificates as the server | C15b |
| CV92 | **`truststore` lets one handshake at a time through for each connection.** While one server connection hung in its handshake, a second one waited 1.87 s of the 2 s limit; with Python's own context, 0.04 s. In Qube the limit is 20 s. A new connection costs 57 ms instead of 44 ms on Linux, where the list is read again each time; making a client 0.2 ms instead of 11 ms | measured on Linux, 2026-12-28 | Accepted: it takes a server that answers one connection and not another | C15b |
| CV93 | **nginx lets a client without a certificate in, and answers with a page:** 400 with "No required SSL certificate was sent" or "The SSL certificate error". Apache, HAProxy and Go servers break off the handshake instead | nginx's source, 2026-12-28; the others from memory | Qube recognises both ways. The page alone would have looked like a refused question | C15c |
| CV94 | **The switch for system certificates can't be reached before the first start's downloads.** Settings opens only after them | Read in the code; the first start offers **Continue without models** | In a network that opens encrypted connections the first downloads fail. The user can skip them, turn the switch on and download later; a company needs the policy key | C15d, C21 |
| CV95 | **Who chooses no model at the first start is asked again at every start,** also with a server in use | Measured 2026-12-28: three starts in a row. `maybe_reset_stale_shell_bootstrap_completion` forgets the answer when no model was chosen and none is on disk; it was added in 1.3.43 against answers left by test starts. The server and the engine stay as set | A thin client meets the first-start screen every day | C15f |
| CV96 | **Memory works without the sidecar, but its switch refuses to go on without it, and the reviews then doubt every memory** | Measured with the whole program and a made-up server: "Memories saved" came without a sidecar; the switch in Settings asks for the 1.40 GB download and goes back off. `MemoryReflectionWorker` takes a failed answer as "unclear" and flags the memory: 5 of 5 made-up ones. Flagged ones are left out of promotion and consolidation | The two must be fixed together | C15f |
| CV97 | **The first start warns of "app instability" without the sidecar. None was seen** | Four questions each in three new homes, without a crash. With the default settings, retrieval uses nothing from the sidecar: the rewrite and the digest are off, and the slots and the answer type are only logged. Its verdict on contradictions is unusable as shipped, so the simple rule decides with it too (S19, V45) | The warning scares off lean installs. Lost: titles, chat summaries for the memory, the one-line description of a document, the companion's own lines, memory reviews | C15f |
| CV98 | **Without a chosen model, the Think button is missing until the first reply, after every start** | llama-server b13368 with Qwen3.5 4B, 2026-12-28: Test connection learned that the model thinks, and the button stayed away. What was learned is kept under the model's name, and Qube asks for the loaded model's name only in a turn. The first question follows the saved Think setting all the same | Users of llama-server and LM Studio who leave **Model** empty can't change Think before their first question. With a chosen model, and on vLLM, where Qube chooses the only one, the button is there at once | C17d |

### 3.6 Findings added by Phase 3's kick-off review (2026-12-28, code reference `100ee07`)

| ID | Finding | Evidence | Consequence | Stage |
|---|---|---|---|---|
| CV99 | **On Windows, any user can put a file into `%ProgramData%`.** §5.16 reads a policy there, and a policy can name a command that Qube runs without a question | Published descriptions of the folder's default rights (CERT/CC, Microsoft's Old New Thing); not tried on Windows here | One user of a shared computer could run programs as another, or send the other's chats elsewhere. "The current user can't write it" (§5.16) doesn't catch that, on no system: the file may be a third person's | C21a |
| CV100 | **`QUBE_POLICY_FILE` comes first (CD14), and every user can set it** | By the design | One line in the user's environment replaces the organisation's policy, and a file with an error in it is enough to have none | C21a |
| CV101 | **Qube can't tell whether the user chose the built-in engine.** The first start always saves it | `ensure_engine_mode_initialized`, measured | "Whenever the user hasn't made a choice of their own" (§5.16) can only be known for a new installation | C21d |
| CV102 | **A Team licence can't be rolled out, and the user can remove it.** It lies in the user's own folder and comes there by hand | `core/licensing/store.py`; Settings → License → **Remove cached license** | Each user would have to import the licence that restricts them, and one button ends all restrictions | C22a |
| CV103 | **`allow_http_hosts` is listed as enforcement, but it permits something** | §5.16; CD2 and CD8 | Without Team, a company that uses public addresses inside its network couldn't connect to its own server over `http://`. CD2 says that connecting is never a matter of the edition | C22c |
| CV104 | **An address with dots gets past a rule for its path.** `…/team-a/../team-b/v1` is saved as typed, and `httpx` sends it to `/team-b/v1`. `%2e%2e` is sent as it is, and the server may resolve it | httpx 0.28.1, measured | `allowed_base_urls` with a path wouldn't hold | C22c |
| CV105 | **The client doesn't know what §5.17's record needs:** not what a request is for, nor, for a streamed reply, its token counts, which are read later. "Time to the first token" is known only to the reader as well | `client.py`, `stream_reader.py` | Callers have to name the task; the record takes the time to the first piece of the reply | C23a |
| CV106 | **OpenAI has replaced the field `user`,** which §5.12 wants for attribution, by `safety_identifier` and `prompt_cache_key`; `user` still works | OpenAI's API reference and help pages, 2026-12-28 | The field is on its way out before Qube has used it | CD78 |
| CV107 | **The application log holds text from chats.** `qube.log`, on by default, gets the first 80 characters of each message, whole questions in searches of memories and the Library, the start of spoken replies, what was dictated, new titles and facts to remember. An error of a web request brings its whole address, with the question and, for some sources, an API key | Phase 3's gate, point 5; then every log call read through the syntax tree. In `main` too, and older than this plan | People attach this log to feedback, and an administrator may collect it | Fixed in `main`: the log's lines give only lengths (PR #156, `8b321e35`). `llm_debug.log`, `routing_debug.log` and `title_experiment.jsonl` held whole questions or replies and were on for everybody; now they are off by default (PR #158, `1111dc74`). Questions with **@help** are still logged, as the owner decided |
| CV108 | **Where the organisation's model thinks, each user's first message takes half a minute or more.** Qube learns that a model thinks from its first reply or from **Test connection**, which nobody has to run there | llama-server with Qwen3.5 4B, whole program from a policy: 28 to 37 s for the first message, about 0.5 s for the next | The first impression of every new user | C21e (CD81) |
| CV109 | **Qube crashes at the end of a first start where the network leaves connections unanswered.** The first-start screen asked Hugging Face for sizes in a `QThread` that belonged to it. When the screen was deleted before the last answer, Qt ended the program. The same worker, left over from other tests, made `test_a_whole_first_start_without_internet` fail on CI now and then | CI of PR #156; then a real first start with "I use my own server", mock downloads and connections that hang for 10 s: exit 134. Since 1.0.1 | "I use my own server", models from a folder (CD63) and a policy (C21d) make it likelier, and they are for just such networks | Fixed in `main` (PR #157, `612cb0d2`) |
| CV110 | **Some texts recommend an engine that the organisation has switched off.** Settings says "Switch AI Engine to Internal" where only servers may be used; "Model required" and the first tour offer a server where only the built-in engine may be | Seen in pictures of the ten cases for the owner's checks, then every text in the code that names an engine | Advice that nobody can follow | Fixed: the line is hidden, the other two don't mention servers. Only with a policy that counts |
| CV111 | **The first window hides the organisation's server among the downloads.** The owner overlooked its button and took **Download & Continue**, with 8.56 GB ticked | On screen, gate 3 A1 | A new user downloads models that they don't need | #164, `beb7a38b`: a first page with only the server, the models on a second one. The window reserves the second page's height, and its buttons have short names, because Windows' font is wider |
| CV112 | **What the organisation has set up is easy to miss,** above all when something is wrong with it (small grey text). **Save** looked as if it worked on a read-only connection, and a user could replace their own key there, but not delete it | A3, A4, A14 to A20, gate 2's list | Users don't see why something is switched off, or that a licence has expired | #164, `beb7a38b`: a box with an icon, red for an expired licence; **Delete your key**; unusable buttons are grey in all of Qube |
| CV113 | **The menus of the connection window opened empty.** Their height was worked out while the window was still 30 px high | A4 | **Server type** and **Sign-in** couldn't be chosen | #164, `beb7a38b` |
| CV114 | **Without an allowed or existing connection, Qube fell back to LM Studio,** which nobody had chosen, and its messages named it | A16, A21 | After an organisation takes its server back, messages would go to another program | #164, `beb7a38b`: nothing is sent until the user chooses |
| CV115 | **Manage connections…** was the last entry of a long menu, almost out of view | C4 | Hard to find | #164, `beb7a38b`: a cogwheel next to **Connection** |
| CV116 | **A question without an answer was answered together with the next one.** CD19 merges messages of the same role for strict templates | C5 | Confusing answers after a failure | #164, `beb7a38b`: `core/unanswered.py` leaves it out unless the next message refers to it. The saved chat is unchanged, and the request still has one message for each turn |
| CV117 | **With Think off, the first reply of a model that Qube doesn't know yet thought for half a minute.** The line about thinking without an answer was unclear, too | C5 | The first impression of each new connection | #164, `beb7a38b`: the first thought stops the reply, and Qube asks again with the model's switches |
| CV118 | **Pasted text with Qube's own tokens turned into chips,** such as `@[tool:help]` from the README | C6 | The message changed, and two sources at once were refused | #164, `beb7a38b` |
| CV119 | **A message on the desktop said "The reply failed"** while the chat was on screen | Re-check R2 | Asks the user to open what they are looking at | #164, `beb7a38b` |
| CV120 | **Model** in the connection window looked like free text only; the list appeared after **Test connection** | Gate 2's list, A1 | Users type names by hand | #164, `beb7a38b`: **Choose…** is always there and asks the server for its models |
| CV121 | **A chat that begins with a Deep Research never got a title.** Older than this plan, both engines | Gate 2's list, A3 to A6 | **New Conversation** stays | #164, `beb7a38b` |
| CV122 | **Use your system's certificates everywhere** hid in its hint that it needs a restart | Gate 2's list, C18 | The switch seems to do nothing | #164, `beb7a38b`: Qube asks whether to restart, and a red card stays until then |
| CV123 | **A small model can think in circles** until its allowance is used up, before Qube asks again without thinking | "My bicycle is green…", Qwen3.5 4B, **Think** on: about 40 s. C11b: 8 of 100 questions ended in thinking alone | A long wait for an answer that needed no thinking | Built 2026-12-29, after the release: `stream_consumer.py` and the report's reader in `llm_worker.py` watch the thinking with the built-in engine's own check (`stream_repetition_guard.py`), and CD57's second request follows at once. **Measured first** on recordings: it stops 5 of C11b's 6 loops, after 1,157 to 7,332 tokens, and none of 369 good replies of several models. At C11b's speed these six wait 66 s on average instead of 105. A stricter limit or a rule for repeated phrases gains a few seconds and comes closer to good replies. The first part, before a model repeats itself, stays as long as it is. **Second part, 2026-12-30:** a live run (156 replies, Qwen3.5 4B, 4-bit, `llama-server`) showed loops that the check passes over: lines under 20 characters, and one line without an end. `thought_guard.py` adds a look at how far the last 3,000 characters can be compressed. It stops 6 of the 15 replies that had run to the limit (some of the others still had new thoughts), and none of 473 good ones. The same run led to CD83 |

---

## 4. Decisions

### 4.1 Agreed by the owner

CD1–CD5 were agreed before revision 1. CD6–CD17 are revision 1's proposals PD1–PD12, confirmed with the review's changes. CD18–CD32 come from the review. Those were agreed on 2026-12-14. CD33–CD38 come from Phase 0's kick-off review and were agreed on 2026-12-25, and so was CD39, which comes from building C2c. CD43–CD51 come from Phase 1's kick-off review and were agreed on 2026-12-26.

| ID | Decision |
|---|---|
| CD1 | **One wire protocol.** Qube talks to every inference server through the OpenAI-compatible Chat Completions API (`/v1/chat/completions`, `/v1/models`). Per-server differences are handled as capabilities (§5.3). No vendor SDKs. Bedrock, Vertex and similar are reached through a gateway (e.g. LiteLLM) or the provider's own OpenAI-compatible endpoint. Ollama's context size (`num_ctx`), which its OpenAI endpoint can't set, is detected and explained (CD21), not solved with Ollama's native API. |
| CD2 | **Connecting is never tier-gated; governance is.** Connecting to any endpoint (this computer, a company network or the cloud) is available in every edition. Team gates enforcement: locked engine, allowlist, required TLS, and the egress record. Enterprise gates OIDC SSO and the policy server. Qube never proxies or resells inference: requests go from the desktop straight to the customer's endpoint, with the customer's credentials. |
| CD3 | **Managed configuration is free; enforcement is Team.** Connections pre-filled from managed configuration work in every edition. Enforcing the policy's restrictions needs Team. |
| CD4 | **Keychain first.** API keys live in the OS keychain by default, with a fallback when no keychain is available (CD6). |
| CD5 | **Everything else stays local in the first release.** The sidecar, embeddings, speech-to-text, text-to-speech and wake word keep running on this computer. |
| CD6 (was PD1) | **Keychain fallback file.** `~/.qube/secrets/inference.json`, mode 0600, kept out of state backups; never `settings.json`. Settings shows "Stored in a file — no system keychain found". For managed fleets, the environment variable is the recommended channel. |
| CD7 (was PD2) | **Settings keys.** Connections are stored in `settings.json` under `qube.inference.*`, without secrets. Phase 0 creates the keys in their final shape. Learned capabilities are kept **per (connection, model)**, because one gateway serves models with different limits and parameters. |
| CD8 (was PD3) | **TLS and plain HTTP.** There is no "skip certificate verification" option. Plain `http://` is allowed for this computer and allowed with a warning on private networks. For internet hosts it is refused, unless a policy names the host. Company CAs come from the OS trust store or a CA file. |
| CD9 (was PD4) | **Connections.** Connections to this computer keep `Connection: close`, today's tested behaviour, and are never proxied. Every other connection uses **one pooled keep-alive `httpx.Client` per connection, shared by all threads** (not one per thread; CV30). |
| CD10 (was PD5) | **Retries.** Retry only before the first token: connection errors and 429/502/503/504, at most 2 retries, honouring `Retry-After` up to 20 s. The status line shows "Server busy — retrying in N s". Also retry **once on context overflow**, after learning the limit and re-fitting the prompt (CD21). |
| CD11 (was PD6) | **Parameter self-heal is a fallback, not the main mechanism.** The main mechanisms are a minimal request (CD20) and capabilities learned at Test connection (CD23). When a 400 still names an unsupported parameter or value, Qube reads `error.param` and `error.code` before matching message text. It drops the parameter or value, or switches `max_tokens` to `max_completion_tokens`, then retries once and stores the change for that (connection, model). |
| CD12 (was PD7) | **Locality from the resolved address.** Loopback is this computer. Private, link-local, ULA and CGNAT addresses (100.64/10, e.g. Tailscale) are the private network. Anything else, or a host that won't resolve, is the internet. The result is cached per network, since split-horizon DNS can change it on and off VPN, and a policy may label hosts. |
| CD13 (was PD8) | **One-time consent.** Before the first request carrying user data to anything not on this computer, the user confirms once per connection and URL. Test connection, which sends only a fixed prompt, works before consent. A managed connection may pre-acknowledge consent, which turns the dialog into a banner. |
| CD14 (was PD9) | **Managed configuration channels.** One schema, read from: (1) `QUBE_POLICY_FILE`; (2) Windows `HKLM\SOFTWARE\Policies\dagaza\Qube` (`winreg`); (3) macOS `/Library/Managed Preferences/com.dagaza.Qube.plist` (`plistlib`); (4) the JSON file at a fixed path per OS (§5.16). All are standard library. These are the channels Intune, Group Policy, Jamf and Kandji use. The policy never contains secrets. |
| CD15 (was PD10) | **Without a Team licence**, a policy's enforcement keys are ignored and logged, and Settings says so. Provisioned connections still appear (CD3). |
| CD16 (was PD11) | **Dependencies.** The inference client is built on **`httpx`**, already pinned. It gives a per-client `SSLContext` (so `truststore.SSLContext` plugs in directly), client certificates, proxies, separate connect/read/write/pool timeouts and a thread-safe client. New runtime dependencies are `keyring` and `truststore`; the new dev dependency is `trustme`. The rest of Qube stays on `requests`. |
| CD17 (was PD12) | **Branches.** One branch per phase, `feat/inference-connections-phase<N>` from `main`; one PR per phase, with stages as commits. Ask before every commit and, separately, before every push. The owner merges. |
| CD18 | **Reasoning models are a Phase 0–1 correctness issue, not a Phase 2 feature.** See §5.10. **Phase 0:** separate reasoning from the answer, whether it arrives in a field or as inline tags; show it in the reasoning block; never speak it or save it as the answer. **Phase 1:** helper jobs ask for reasoning off where the server supports it, and retry once when reasoning used up the budget. A chat turn on a reasoning model gets a reasoning allowance of **4,096 tokens** on top of the answer budget (twice native's 2,048-token Think budget, since remote models aren't stopped at a budget), clamped to the context and tuned from telemetry. **Phase 2:** the Think toggle for external connections. |
| CD19 | **History hygiene on every external request.** Merge consecutive messages from the same role, and make sure the first message after the system message is from the user (§5.5). This fixes CV17, including in existing chats. *Since CV116:* a question that got no answer is left out first, unless the next message refers to it. |
| CD20 | **Sampling policy per connection** (§5.5). **Model defaults** is the default for every connection not on this computer: chat turns send no temperature or other sampling fields, so the server applies the model's own generation settings. Helper jobs send their task temperatures (0.1–0.2) where the model accepts temperature. **Qube settings** is the default for connections on this computer, and is today's behaviour, filtered by capabilities. The generation-risk profile's temperature and repeat-penalty adjustments apply only under Qube settings; its `max_tokens` cap applies under both. `repeat_penalty` is **never** sent as `repetition_penalty`. |
| CD21 | **Context comes from the server** (§5.9). The window is the smaller of the discovered and declared values; the Context limit setting is the fallback and an override. `max_tokens` is clamped so the request fits. On a 400 for overflow, Qube learns the limit, re-fits and retries once. **Silent truncation** is detected when `usage.prompt_tokens` is far below the estimate, and Qube warns and learns the limit. Characters per token are calibrated per (connection, model) from reported usage. `/tokenize` is not planned. |
| CD22 | **One stream consumer** (§5.7). The external stream loop moves out of `_execute_llm_turn` into a Qt-free `TurnStreamConsumer`. It holds filters, guards, TTS sentence breaks, kept partial text, notices, empty-answer handling and metrics, and is tested with recorded streams. Only the native safeguards that apply to remote servers are carried over; template-level validation and retry is not. Moving the native engine onto the same consumer is a later option, not part of this project. |
| CD23 | **Capabilities, not brand names** (§5.3). The server type is a hint that seeds defaults. What Test connection learns per (connection, model) decides the request: whether `model` is required, the token parameter, accepted parameters, temperature, `include_usage`, the reasoning field and switch, and the context. Detection starts with `GET /v1/models`; vendor endpoints are called only to find the context. |
| CD24 | **Credential helper in every edition** (§5.12). A connection can get its bearer token by running a configured command: argv list, no shell, from policy or typed by the user. This covers Entra ID (`az account get-access-token`), gcloud, and secret-manager or identity-provider CLIs. It is a way of connecting, so it is free (CD2). OIDC SSO (C24) stays Enterprise. An optional opaque per-install `user` attribution for gateways is policy-controlled and off by default. |
| CD25 | **Egress record, not audit** (§5.17). The Team log on the user's machine is presented as an egress record for the privacy report. Compliance audit lives on the customer's gateway. The record is built after enforcement. |
| CD26 | **Measured experiments before changing budgets or prompt shape** (§5.19). C19 tests a large-context profile for remote models, which re-opens D12 for remote connections only. C20 tests a cache-friendly prompt layout. Each ships only if its decision rule is met. |
| CD27 | **Not planned.** Client-side failover or load balancing, response caching, a remote sidecar, and vendor SDKs. |
| CD28 | **Lean installs are supported.** External mode with the sidecar off, and a first run without the main chat model, are tested and supported configurations. Thin clients and virtual desktops are common in B2B. What turning the sidecar off costs in quality is measured before any remote-sidecar work is considered (C15). |
| CD29 | **Company-network deployment levers are documented and provisionable.** The managed-configuration guide documents `REQUESTS_CA_BUNDLE`, `SSL_CERT_FILE`, `HF_ENDPOINT` and `HF_HUB_OFFLINE`. A policy key names a local folder or share holding the first-run models (C15, C21). |
| CD30 | **App-wide system certificates: a setting and a policy key, off by default.** When on, every outbound HTTPS connection (downloads, web search, knowledge adapters) uses the OS trust store (`truststore.inject_into_ssl()` at startup). Inference connections use the OS trust store by default from Phase 2, whatever this setting (C15). |
| CD31 | **Helper model scope.** The optional helper model serves memory extraction and deep research decomposition. Deep research synthesis is user-facing and stays on the main model. No per-connection limit on concurrent helper requests is built; telemetry watches for 429s (C14). |
| CD32 | **Releases.** Phase 0 ships alone, as a fix release. Phase 1 ships when complete as the connections release; it already serves LAN servers, vLLM and gateways with public certificates. Phase 2 follows. |
| CD33 | **External streams are read on their own thread, and the consumer polls a queue,** as the native path does. Stop is then noticed within a quarter of a second, whatever the server does. The partial reply is saved as on the built-in engine, and no error is shown. The abandoned reader closes its own connection. The same design carries over to `httpx` in C7; §5.4's "`cancel` is checked on every chunk" is replaced *Why:* CV31: closing a response from another thread doesn't wake a blocked read |
| CD34 | **A failed external turn is explained in the chat itself,** where the reply would be, not only as a notification. It isn't saved as a reply. Text that had arrived is kept and saved, with the explanation under it, and isn't used for memory extraction. A stream that ends with neither a finish reason nor `[DONE]` gets "The reply may be incomplete." *Why:* CV32, CV36 |
| CD35 | **Part of C10 moves into Phase 0, as C2c:** when Ollama or LM Studio reports the window of the loaded model, Qube uses the smaller of it and the Context limit setting. Nothing else of C10 moves *Why:* CV37: 1.5.0 and C2 together would give Ollama users silently cut documents |
| CD36 | **Existing external users stay on LM Studio.** With External already on and no saved choice, `builtin:lmstudio` is used, whatever answers. The ports are only looked at when a user switches to External and has no saved choice; the result is then saved. This replaces §5.2's first-run rule and §8's exception *Why:* CV3: Ollama refuses every request today, so nobody can be using it through Qube. Ollama often starts with the computer, so the agreed rule would move LM Studio users to Ollama whenever Qube starts first |
| CD37 | **A model is chosen for the user only when the server requires one,** and only when exactly one listed model isn't an embedding or reranking model. On LM Studio and llama-server the default stays "Loaded model", with no `model` sent *Why:* CV39. Pinning the only listed model would change what LM Studio's users get after they load another one |
| CD38 | **"Reset this page" on AI & Models also resets the connection and the chosen models.** Phase 0 has only the built-in connections; for the user's own, see CD50. *Why:* The keys are new, so the reset list needs a decision |
| CD39 | **Before a turn, Ollama is asked to load the chosen model when it hasn't yet** (`/api/generate` without a prompt), so that its window is known from the first message on *Why:* CV44; the reply needs the model anyway. Measured: 0.07 s more in all |
| CD40 | *(agreed 2026-12-25)* **No filter is chosen by the model's name on external replies.** What the server marks as reasoning, by field or tags, is taken out; the general clean-up at the end stays. Markers of Gemma and gpt-oss that a server leaves in the text get a rule of their own once a recording shows them. *Why:* CV45 |
| CD41 | *(agreed 2026-12-25)* **Without a chosen model, LM Studio's loaded model decides the layout,** when exactly one chat model is loaded. The name comes from the answer that gives the window, so nothing more is asked, and it isn't sent with the request. *Why:* CV48 |
| CD42 | *(agreed 2026-12-25)* **The live check with llama-server moves from Phase 0 to Phase 1.** *Why:* Settings offers only LM Studio and Ollama until Phase 1 |
| CD43 | *(agreed 2026-12-26)* **No retry when a server on this computer refuses the connection** (narrows CD10). It isn't running, and a second try a moment later changes nothing. On Windows each try takes about 2 s, so users of LM Studio and Ollama would wait about 9 s for a message they get after 2 s today |
| CD44 | *(agreed 2026-12-26)* **CD8's rule for plain `http://` moves from C15 into Phase 1, as C13a:** allowed for this computer, allowed with a warning on a private network, refused for the internet. The exception that a policy can make stays in Phase 3. *Why:* CV62 |
| CD45 | *(agreed 2026-12-26)* **A message that was shortened says so in the chat, on both engines** (C10e). The limit of 14,000 characters stays; whether it should grow with the window belongs to C19. *Why:* CV49. This is the only part of Phase 1 that users of the built-in engine see |
| CD46 | *(agreed 2026-12-26)* **The notice about a reply that was all thinking names what really bounded it:** the setting, Qube's own lower limit for this kind of question, or the model's window. Only the first case advises a higher setting. *Why:* CV51 |
| CD47 | *(agreed 2026-12-26)* **When a server refuses the system message, Qube sends the request once more with that text at the head of the user's message,** and remembers it for that connection and model. *Why:* CV52 |
| CD48 | *(agreed 2026-12-26)* **Reasoning as an answer.** Helper jobs: when thinking was switched off and the switch is known to work, text that arrives as reasoning is the answer. Chat: nothing changes until C11b has measured it on two servers and two models; then the owner decides. *Why:* CV53, CV63 |
| CD49 | *(agreed 2026-12-26)* **After an overflow, the oldest messages leave the finished request, and it is sent once more** (replaces step 2 of §5.9's retry). Sources and the question are never cut there; the next turn is fitted anew. *Why:* CV64 |
| CD50 | *(agreed 2026-12-26)* **"Reset this page" keeps the user's own connections and their keys,** goes back to LM Studio and forgets the models chosen for LM Studio and Ollama (completes CD38). The user's own connections keep their model too, which may have been typed by hand (narrowed by the owner, 2026-12-26). Deleting a connection stays a step of its own. *Why:* a reset can't bring a key back |
| CD51 | *(agreed 2026-12-26)* **Qube asks every server for its token counts, LM Studio and Ollama too** (`stream_options.include_usage`). Their requests gain this one field, which §5.4 says and §8 doesn't. *Why:* it is the only way to notice that Ollama cut a prompt (CV37, Q13) |
| CD52 | *(agreed 2026-12-26)* **A Deep Research run never goes from the built-in engine to an external server.** After such a switch it ends with its sources and without findings, and says why. The other direction stays as it is: nothing leaves the computer. *Why:* CV67 |
| CD53 | *(agreed 2026-12-26)* **A server elsewhere that doesn't answer the connection within 20 s isn't tried again** (narrows CD10 and §5.8's `Timeout` row). Three tries would keep the user waiting for 63 s. A connection that is refused or breaks at once is tried again |
| CD54 | *(agreed 2026-12-26)* **A turn waits at most 2 s for the window of a server elsewhere:** 1 s to connect, 1 s for the answer. On this computer it stays 0.5 s. *Why:* a secure connection over the internet takes several round trips; half a second would often miss the window, and the chat would then be cut to the wrong size. The connection is used again for the reply, so most of the time isn't lost |
| CD55 | *(agreed 2026-12-26)* **On external servers Qube counts tokens by kind of character, and lets the server's own counts correct it upwards** (replaces §5.9's characters a token and their floor of 3.0). (1) A Latin word without accents counts a token for each 4 letters, at least one; digits, signs and line breaks one each; other letters 1 for each 1.4; Chinese, Japanese and Korean one each; other symbols two. (2) When a server counts more than that for a model, the ratio is kept for the model, up to 2, and applied from the next turn. It never goes below 1. (3) A silent cut is suspected below 0.5 of the estimate, not 0.6. The built-in engine keeps its real tokenizer. *Why:* CV65, CV71, CV72. On the 28 texts: lowest 72 % (Greek), median 115 %, highest 188 % (technical English), under 80 % for 1 of 28. Code and some languages are counted too high, so somewhat less of a long chat goes along. One tokenizer for the 28 texts, two for nine others |
| CD56 | *(agreed 2026-12-26)* **Thinking is switched off only for the kinds of helper job that ran out of room on that model.** The others keep it until it happens to them. *Why:* CV73 |
| CD57 | *(agreed 2026-12-26)* **A chat reply that is nothing but thinking is asked for once more without thinking, and the user is told to check it.** Replaces §5.10's "shown, not retried". *Why:* C11b's measurement |
| CD58 | *(agreed 2026-12-28)* **C15a is a fix on a branch of its own, before Phase 1 is released. After it comes C17, then the rest of C15.** *Why:* CV77 is in Phase 1's code. C17 helps everybody whose model thinks, C15 those behind a company's own certificate |
| CD59 | *(agreed 2026-12-28)* **Think is one button and one setting on both engines. Never touched means off,** as on the built-in engine. Settled by the owner on 2026-12-28 with C17a's numbers. *Why:* One meaning everywhere; today such a model can take 40 s to answer a greeting. It changes what users of LM Studio and Ollama get from a model that thinks: faster, perhaps worse. **C17a's numbers:** the first word after 0.09 s instead of 39 s, 35 instead of 39 of 40 harder questions right |
| CD60 | *(agreed 2026-12-28)* **"On" sends nothing where the model thinks by itself, else `enable_thinking: true`.** With "off" and a switch that is known to work, a whole reply that arrives as reasoning is the answer, in chats too (extends CD48). *Why:* CV82; CV53: nobody asked for thinking |
| CD61 | *(agreed 2026-12-28)* **Certificates: the system's list, and one optional file beside it.** The mode `bundled` goes, and `file` isn't `certifi` plus a file. `SSL_CERT_FILE` keeps working. A client key with a password is refused. *Why:* One field instead of three modes; a second secret would need the keychain, too |
| CD62 | *(agreed 2026-12-28)* **`truststore` comes in, `trustme` doesn't.** `truststore` 0.10.5: MIT, 19 kB, pure Python, needs nothing else, no known vulnerability (PyPI, 2026-12-28); `pip` carries it, too. Test certificates are made with `cryptography`, a dependency already. *Why:* One package fewer to keep an eye on |
| CD63 | *(agreed 2026-12-28)* **The folder with first-run models is set by the variable `QUBE_MODEL_SOURCE_DIR` for now;** the policy key comes with C21. *Why:* Before the first run there are no settings yet |
| CD64 | *(agreed 2026-12-28)* **The switch for app-wide certificates says what it covers.** Web search is covered only if C15d finds a way that keeps its browser disguise. *Why:* CV79 |
| CD65 | *(agreed 2026-12-28)* **Azure: the v1 path only,** no server type of its own. **`user` attribution moves to C21; `extra_headers` waits** until somebody needs one. *Why:* CV83. Attribution can only be switched on by a policy |
| CD66 | *(agreed 2026-12-28)* **C19 and C20 are postponed, and Phase 2 closes without them.** *Why:* CV84, CV86, and the reviews under C19 and C20 |
| CD67 | *(agreed 2026-12-28)* **C18 stays, as the last stage.** *Why:* Small, useful for gateways, and nothing depends on it |
| CD68 | **A token command runs only after the user's yes on this computer** (C16b; agreed 2026-12-28). A setting that starts a program can come from someone else's backup. Qube shows the command and asks when the connection is first used, not during the restore. What the user types is a yes. |
| CD69 | **Lean installs keep working without a request or a download the user didn't ask for** (C15f; agreed 2026-12-28). With a server in use, "no models" at the first start is a lasting answer, and the memory switch asks for the search models only. Without the sidecar, on either engine, the start of the question makes a chat's title, and memory reviews change nothing. |
| CD70 | *(agreed 2026-12-28)* **Only what an administrator wrote is an organisation's policy** (changes CD14). Windows: the registry only, one value `Policy` with the whole document; no file in `%ProgramData%`, no other values. macOS: the configuration profile, then the file. Linux: the file. A file counts only if it and its folders belong to the system's administrator and nobody else can write them. `QUBE_POLICY_FILE` comes last, for trying a policy out: it is read only when there is no other, and Qube then asks as usual before it sends chats or runs a command. *Why:* CV99, CV100 |
| CD71 | *(agreed 2026-12-28)* **A policy is read once, at the start.** One with an error isn't used at all, and Settings, the log and the connection report say so (as §5.16). A key this version doesn't know is ignored and named, so that one policy serves old and new versions. `Qube --check-policy` checks a file before the roll-out. *Why:* an error lifts the restrictions too, so it has to be found before |
| CD72 | *(agreed 2026-12-28)* **What stays the user's on a managed connection:** their own key, where the policy names no variable or command, and the model, where the policy names none. *Why:* "Read-only" would leave no place for a personal key |
| CD73 | *(agreed 2026-12-28)* **`default_connection` never moves somebody who already uses the built-in engine.** It decides on a new installation, and for users of External Server who never chose a server. Moving everybody is what `engine` is for (Team). *Why:* CV101; else the chats of a user who has everything on their computer would go to a server after an update of the policy |
| CD74 | *(agreed 2026-12-28)* **An organisation's consent and token command need no question, but the user is told:** one line in the chat before the first message (CD13's banner). *Why:* completes CD13 and CD68 |
| CD75 | *(agreed 2026-12-28)* **`allow_http_hosts` is free.** *Why:* CV103 |
| CD76 | *(agreed 2026-12-28)* **One key, `engine`: `any`, `external` or `internal`,** instead of `lock_engine` and `allow_internal_engine` (Team). *Why:* the two could contradict each other, and none said "only the built-in engine", which is what an organisation needs that allows no server |
| CD77 | *(agreed 2026-12-28)* **The policy can bring the organisation's licence.** It counts before the user's own and can't be removed in Settings. *Why:* CV102 |
| CD78 | *(agreed 2026-12-28)* **Attribution waits until an organisation asks** (changes CD65). *Why:* CV106; a key or token for each user tells a gateway more than a random number, and this number would only be one more mark on people |
| CD79 | *(agreed 2026-12-28)* **The egress record has one line for each try,** repeats, tests and lists of models included, and the time to the first piece instead of the first token. *Why:* CV105; it is about what left the computer |
| CD80 | *(agreed 2026-12-28)* **The guide is public, `docs/managed-configuration.md`.** Address rules are exact: scheme, host (with `*.` in front for subdomains only), port, and the beginning of a path by whole parts. Dots in a path are refused for everybody. *Why:* provisioning is free (CD3); CV104 |
| CD81 | *(agreed 2026-12-28)* **A policy can say that a connection's model thinks:** `"thinks": true`. Optional and free. What Qube learns itself counts more. *Why:* CV108; the administrator knows the model, and nothing is asked of the server to find out (CD60) |
| CD82 | *(agreed 2026-12-29)* **The work stops once Phases 0 to 3 are released.** Phase 4 (C24, C25) and the experiments (C19, C20) wait. *Why:* each depends on real companies using what is there. Single sign-on is worth building only where the token command (C16) isn't enough, and a policy server needs a decision on hosting and signing first; without a customer, both would be guesses. C19 and C20 have nothing to be measured with yet (CD66). **Come back when** a company needs a sign-in that no command can do, wants to hand out policies without its own tools (Intune, Group Policy, a Mac profile), or uses a large model with a large window or long waits. A trial with one company is the best next step: it would also cover Intune, Group Policy, a managed Mac and Azure, which nobody has tried |
| CD83 | *(agreed 2026-12-30)* **A model that was seen to think in circles gets a presence penalty of 1.5 from then on**, in requests in which it thinks: chats, and Deep Research's report. An exception to CD20. *Why:* Qwen's model cards recommend 1.5 for thinking, but llama-server, vLLM and the others use 0 unless they are told otherwise. Measured with Qwen3.5 4B (4-bit) on `llama-server`, today's requests against 1.5: of 40 questions about a fact or a rhyme, 31 against 8 ended without an answer; of 12 others, 4 against 0. All finished sums were right and all finished code was valid with both, but there were only a few. Looking back over the whole reply (`repeat_last_n`) brought nothing more. *Limits:* only once the model was seen to loop, so that others stay as they are; only for llama.cpp's server, LM Studio, Ollama and vLLM, as hosted services may refuse it; a value of the user's own stays; a server's refusal is remembered (CD11); **Test connection** forgets it all. Qwen recommends 0 for precise coding, which Qube can't tell apart. *Tried in the app* with the same model: after the first loop, four of six questions were answered after normal thinking; one looped again and one ran out of room, and Qube answered both without thinking |

### 4.2 Proposed, to confirm in review

None open.

---

## 5. Design

### 5.1 Overview

```
Managed config (JSON · Windows registry · macOS managed prefs) ─► ConnectionStore ─► active connection
                                                               │  learned capabilities per (connection, model)
Secrets: env var · keychain · fallback file · token command ───┤
                                                               ▼
LLMWorker ─► RequestBuilder ─────────────► InferenceClient (httpx) ─────────────► server
  turns       · history hygiene (CD19)       TLS · proxy · pooled keep-alive
  generate()  · sampling policy (CD20)       retries · overflow retry · fallback self-heal
  helpers     · reasoning control (CD18)     policy guard · egress hook
              · context clamp (CD21)         SSE parser → Content · Reasoning · Usage · Finish · Error
                                                          │
                                                          ▼
              TurnStreamConsumer (CD22): reasoning split · filters · guards · TTS · partial text ·
                                         notices · empty answer · metrics → telemetry (§5.15) · persist
```

New package `core/inference/`. It doesn't import Qt, so it can be tested without a UI.

| Module | Responsibility | Stage |
|---|---|---|
| `connections.py` | `InferenceConnection` dataclass and serialisation; built-in connections; `ConnectionStore` (merges settings and managed config, holds the active connection, notifies listeners) | C2, C3, C8 |
| `capabilities.py` | Server types as hints; `ModelCapabilities` per (connection, model); detection from `/v1/models` | C2, C10 |
| `request_builder.py` | History hygiene, sampling policy, reasoning control, token parameter, context clamp | C5, C10, C11 |
| `sse.py` | Tolerant SSE → `StreamEvent` parser, including the reasoning split | C4 |
| `stream_consumer.py` | `TurnStreamConsumer` (§5.7) | C7 |
| `errors.py` | `Failure` (kind, message, status, detail); classifies responses and exceptions; user-facing messages | C5 |
| `client.py` | `InferenceClient`: auth headers, retries, overflow retry, fallback self-heal, `stream_chat()`, `complete()`, cancellation | C7 |
| `transport.py` | One `httpx.Client` per connection; TLS context, CA file, client certificate, proxy mode | C7, C15 |
| `discovery.py` | `list_models`, server-type detection, context discovery, Test connection steps, connection report | C2, C10, C12 |
| `locality.py` | Host classification (CD12) and the rule for plain HTTP (CD44) | C13a |
| `secrets.py` | Environment variable, keychain, fallback file, token command | C9, C16 |
| `telemetry.py` | Per-turn inference record (§5.15) | C14 |
| `core/policy/` (a package of its own: certificates and first-run models need it too) | Reads and checks managed config; restrictions, gated by licence | C21, C22 |
| `egress.py` | Egress record (Team) | C23 |

### 5.2 Connection profile

```python
@dataclass(frozen=True)
class InferenceConnection:
    id: str                      # "builtin:lmstudio", "builtin:ollama", or a uuid
    label: str                   # "Company GPU server"
    server_type: ServerType      # auto | llamacpp | lmstudio | ollama | vllm | openai (a hint, §5.3)
    base_url: str                # "https://llm.example.com/v1" (normalised: /v1 added if missing; /openai/v1 for Azure's own hosts, C16a)
    model: str = ""              # required unless the server serves its loaded model
    helper_model: str = ""       # optional model for memory extraction and decomposition (C18, CD31)
    sampling_mode: SamplingMode = "auto"  # auto | model_defaults | qube_settings (auto: by locality, CD20)
    auth: AuthSpec = AuthSpec()  # type: none | bearer | header(name) | token_command ; env_var ; command
    ca_file: str = ""            # trusted beside the system's certificates (CD61, C15b)
    client_cert_file: str = ""   # and client_key_file, unless one file holds both (C15c)
    client_key_file: str = ""
    proxy: str = ""              # "" the system's | "none" | an address without a password (C15g)
    connect_timeout_s: float = 20
    stall_timeout_s: float = 180 # longest gap between stream chunks
    wall_timeout_s: float = 900
    context_tokens: int | None = None        # declared by the user or the policy
    # learned: only in the settings, not in here (C8a): {models: {model_id: ModelCapabilities}}
    # managed: a property, from the id "managed:…"; the §5.13 label of its place is in the policy (C21b)
```

- **Storage (CD7):**
  - `qube.inference.connections`: an object keyed by the connection's id, without secrets (C2a: for the built-ins, only what differs from them);
  - `qube.inference.activeConnectionId`: empty by default, which means `builtin:lmstudio` (CD36);
  - `qube.inference.consents`: `{connection_id: {"address": sha256(base_url), "place": "private" | "internet"}}` (C13b).

  Add the keys to `assets/config/settings.schema.json`, and change the `qube.engine.mode` description to say that `external` means an inference connection.
- **Built-in connections:**
  - `builtin:lmstudio` at `http://127.0.0.1:1234/v1`, type `lmstudio`;
  - `builtin:ollama` at `http://127.0.0.1:11434/v1`, type `ollama`.

  The port and model can be edited, but the built-ins can't be deleted. Both resolve to `qube_settings` sampling, today's behaviour. "Reset this page" goes back to LM Studio and forgets the models chosen for the built-in ones; the user's own connections, their models and their keys stay (CD50). Use `127.0.0.1` rather than `localhost` to avoid IPv6 surprises, as `core/network.py` already does.
- **Addresses that hold a secret** (`https://name:password@…`, `?key=…`) are refused, with a hint to use the sign-in fields: they would end up in `settings.json`, backups and logs.
- **No saved choice (CD36):**
  - External was already on: `builtin:lmstudio`, whatever answers. That is where every working setup sends its requests today (CV3).
  - The user switches to External: LM Studio if port 1234 answers, else Ollama if 11434 answers, else LM Studio. The result is saved.

  Either way the choice is *applied*, not just shown (CV2).
- **`LLMWorker` changes:**
  - `set_provider(port)` becomes `set_active_connection(connection_id)`, and `api_url` goes away.
  - `_is_local_llm_service()` becomes "the connection's locality is this computer".

### 5.3 Server types and capabilities

The server type seeds defaults. The capabilities learned per (connection, model) decide the request (CD23).

| Server type | Typical servers | Seeds: `model` | Seeds: sampling accepted | Extras | Context discovery |
|---|---|---|---|---|---|
| `llamacpp` | llama.cpp `llama-server` | Optional (loaded model) | temperature, top_p, top_k, min_p, repeat_penalty, presence_penalty | `cache_prompt: false` and the KV hint, on this computer only | `meta.n_ctx` in `/v1/models`; older builds: `GET /props` (CV58). Never `n_ctx_train`, the model's maximum |
| `lmstudio` | LM Studio | Optional (loaded model; LM Studio may load one on demand) | As `llamacpp` | As `llamacpp` | `GET /api/v0/models` (Q3) |
| `ollama` | Ollama | **Required** | temperature, top_p, presence_penalty, frequency_penalty, seed | — | `GET /api/ps` for the loaded runtime context; `POST /api/show` for the maximum (Q1) |
| `vllm` | vLLM, SGLang, NIM | Always sent (vLLM 0.35.0 doesn't require it, CV59) | temperature, top_p, top_k, min_p, presence_penalty (**not** `repetition_penalty`, CD20) | `stream_options.include_usage` | `max_model_len` in `/v1/models` |
| `openai` | OpenAI, Azure OpenAI (v1 path, CD65), LiteLLM and other gateways, TGI, hosted providers | Required; on Azure the deployment's name | temperature, top_p, presence_penalty, frequency_penalty | `max_completion_tokens` where required; `stream_options.include_usage` | None: a declared `context_tokens`, or learned from an overflow error. TGI gets no code of its own (CV61) |

**Detection (`auto`).**
1. `GET {base}/models` is needed anyway, for auth and the model list.
2. Its shape identifies most servers (Q11):
   - entries with `max_model_len` mean `vllm`, or SGLang, which is treated as `vllm`;
   - `owned_by` and `meta` fields point to llama.cpp, LM Studio or Ollama;
   - `"data": null` is treated as an empty list (CV29).
3. Only when that is ambiguous, and only for a local or private connection, probe one vendor endpoint: `/api/version`, then `/props`, then `/api/v0/models`.
4. Internet and gateway connections that stay ambiguous are `openai`.

This avoids sending a string of vendor-specific paths to a company gateway, where they would show up as 404/401 noise in its security logs.

**`ModelCapabilities`**, stored in `learned.models[model_id]`:
- `model_required`;
- `token_param`: `max_tokens` or `max_completion_tokens`;
- `accepted_params`, `rejected_params`;
- `accepts_temperature`;
- `include_usage_ok`;
- `system_ok`: false once the server has refused a system message (CD47);
- `context_tokens` and `context_source`: discovered, declared, overflow or truncation;
- `chars_per_token`: calibrated from usage;
- `reasoning`, made of:
  - `seen`: field, inline or none;
  - `switch`: `reasoning_effort`, `chat_template_kwargs` or none (CV60);
  - `switch_works`;
- `checked_at`, `server_version`.

Test connection fills the record (§5.14). Chat-time fallbacks update it, also without a test: self-heal (CD11, CD47), the reasoning switch (§5.10), overflow learning and truncation detection (CD21).

### 5.4 Inference client

```python
class InferenceClient:
    def stream_chat(self, conn, payload: dict, *, timeouts) -> StreamReader: ...
    def complete(self, conn, payload: dict, *, timeouts) -> Completion: ...
    def get_json(self, conn, url: str, body: dict | None = None, *, timeouts) -> Any: ...
```

`StreamReader.events(cancelled)` and `.close()` are Phase 0's. Callers see one exception, `RequestFailed`, with the `Failure` in it. `discovery.py` uses `get_json`. From C13b on, a call that carries nothing of the user's says `user_data=False`; every other call needs consent when the server isn't on this computer (CD13).

- **Transport (CD9, CD16).**
  - One `httpx.Client` per connection, shared by all threads and rebuilt when the connection changes.
  - Timeouts: connect `connect_timeout_s`, read `stall_timeout_s`, write 30 s, pool 10 s. The wall clock is enforced by the consumer.
  - **Connections to this computer:** `trust_env=False`, so they are never proxied, and `Connection: close`.
  - **Remote connections:** a keep-alive pool. An unused connection is closed after 3 s, before the server does it (CV56). `trust_env` is off here too: Qube picks the proxy itself (§5.12, C15a). `verify=` takes the connection's SSL context (§5.12).
- **Headers.**
  - Always: `Content-Type` and `User-Agent: Qube/<version>`.
  - Auth from `secrets.resolve(conn)`.
  - No others until somebody needs one (CD65).
- **Lines and JSON are Qube's own work,** not `httpx`'s (CV55): lines are split on bytes at `\n`, and the body is `json.dumps(payload)` encoded.
- **Redirects** are not followed (CV57). The error says where the server pointed.
- **Request body.** The body comes from `RequestBuilder` (§5.5). The client adds nothing except `stream_options.include_usage`, sent to every server, LM Studio and Ollama too (CD51), unless that one has refused it. Usage is requested from the start, because CD21, TPS and the egress record all need it.
- **Cancellation.**
  - The response is read on its own thread, and the consumer polls a queue, checking `cancel` at least every 0.25 s (CD33). Closing a response from another thread doesn't wake a blocked read (CV31).
  - On cancel the response is closed and its connection discarded, not returned to the pool.
  - The result is `Stopped`, which is not an error (§5.8).
  - `LLMWorker._close_active_stream` (`:6278`) closes the client's active response.
- **Retries and fallbacks.** Retries before the first token (CD10), the one overflow retry (CD21, CD49) and fallback self-heal (CD11, CD47) live here, so every caller gets them. A server on this computer that refuses the connection isn't tried again (CD43).
- **One server for a whole turn (CV54).** A turn or helper job takes its connection when it starts, and keeps it.
- **Policy guard (Phase 3).** Before any request, `policy.restrictions().problem_with(connection)` runs. A blocked URL raises `PolicyBlocked` without touching the network.
- **Egress hook (Phase 3).** After each request, one metadata record is written (§5.17).
- **Logging.**
  - Headers are never logged, and query values in logged URLs are masked.
  - Request bodies are logged only through the existing truth-diff and LLM-debug paths. Their payloads contain no secrets.
  - `_truth_diff_context` records the connection's label and model instead of the URL (CV7).

**Call-site migration (C7):**

| Today | Becomes |
|---|---|
| Main stream (`:5376–5530`) | `client.stream_chat()` events fed into `TurnStreamConsumer` (§5.7) |
| `generate()` (`:2208`) | `client.complete()`. Errors are logged with their kind. Callers still get `""` on failure (never `None`), but the log now says why |
| `_stream_helper_over_http` (`:2393`) | An adapter from `stream_chat()` events to the `progress` dict: phase, tokens, text, reasoning. Runs on a worker thread that shares the connection's client |
| `_flush_server_kv_hint` (`:594`) | `client.complete(max_tokens=1)`, only for `llamacpp` and `lmstudio` on this computer |
| `conversation_replay.py:444`, `scenario_workflow.py:47` | `client.complete()` and `client.list_models()`, with a temporary connection built from the URL |

### 5.5 Request builder

`RequestBuilder.build(conn, caps, messages, params, *, task)` is used by every external request: chat, helpers, the KV hint and Test connection.

**History hygiene (CD19).** `normalize_roles(messages)`:
- keeps one leading system message;
- drops messages with empty content;
- merges consecutive same-role messages, earlier first, joined by a blank line;
- drops leading assistant messages, so the first message after the system message is from the user.

It runs on the final message list, after the retrieval wrapper is applied. In the merged turn, the unanswered earlier question comes first and the wrapped current question last. This fixes CV17 for new and existing chats; the plan's partial-text rule (§5.8) covers failures after the first token.

**Sampling policy (CD20).** `sampling_mode: auto` resolves to `qube_settings` for this computer and to `model_defaults` for everything else.

| | `model_defaults` | `qube_settings` |
|---|---|---|
| Chat turn | `model`, `messages`, `stream`, token limit; reasoning switch only when §5.10 needs it | As today: temperature (risk-adjusted), top_p, top_k, min_p, repeat_penalty (risk-adjusted), presence_penalty, minus `rejected_params` |
| Helper job | Adds the task temperature (0.1–0.2) when `accepts_temperature` | Task temperature plus the Qube sampling above |
| Risk profile | `max_tokens` cap only | Temperature multiplier, repeat-penalty adjust and `max_tokens` cap |

- `repeat_penalty` is sent only to `llamacpp` and `lmstudio`, under its own name.
- In external mode under `model_defaults`, the Settings sampling controls show "Set by the model — change in the connection's settings".

**Token parameter.** `max_tokens`, or `max_completion_tokens` when `caps.token_param` says so.

**Context clamp (CD21).** The prompt estimate plus the token limit must fit `context_tokens` minus a margin. If it doesn't, the token limit shrinks first, down to the floor (`ABSOLUTE_MIN_OUTPUT_TOKENS`); after that, the oldest messages leave the request (CD49, §5.9). The window is the one the server reports, not the Context limit setting.

**A refused system message (CD47).** When the server refuses the system role and the model's name didn't tell, the request is sent once more with the system text at the head of the first user message. `system_ok: false` is saved for that connection and model, and later requests start that way.

**Reasoning control.** §5.10.

### 5.6 Stream parsing

`sse.parse(lines, *, inline_reasoning: bool) -> Iterator[StreamEvent]` follows these rules:

- **Line handling.**
  - Bytes are decoded as UTF-8 whatever the headers say, and lines end only at `\n` (CV34).
  - `data:` is accepted with or without a following space.
  - `event:`, `id:`, `retry:` and `:` comment lines are ignored.
  - `[DONE]` ends the stream.
- **Chunks with no `choices`, or an empty list** (Azure's `prompt_filter_results`, usage chunks), are not errors. A `usage` object becomes a `Usage` event; other empty chunks are skipped.
- **Content.**
  - `delta.content` becomes `Content`; `null` counts as empty.
  - Inline `<think>…</think>` (and the other tag pairs `core/redacted_thinking_filter.py` knows) is split out with `ReasoningChannelSplitter` and becomes `Reasoning` (CD18).
  - A closing tag on its own line with no opening tag before it turns what came before into reasoning (CV33).
- **Reasoning field.** `delta.reasoning_content` or `delta.reasoning` becomes `Reasoning`.
- **Finish.**
  - `finish_reason` becomes `Finish(reason)`.
  - `content_filter` is kept as a reason the consumer reports (CV25).
- **Errors.**
  - A data line holding `{"error": {...}}` becomes `StreamError(message, code, param)`.
  - Malformed JSON lines are skipped and counted; more than 20 in a row becomes a `StreamError`.

Discovery parsing treats `"data": null` as an empty list (CV29).

The main stream and the helper both use this parser (C4), which fixes CV5 and CV18.

### 5.7 Stream consumer

`TurnStreamConsumer` (CD22) takes `StreamEvent`s and reports through callbacks, which the worker turns into Qt signals. It replaced the worker's inline loop in C7c.

- **Answer text.**
  - No filter is chosen by the model's name (CD40). `strip_output_artifacts` at the end stays.
  - First the repetition guard and the degeneration observer, as today.
  - Then the sentence queue for TTS.
- **Reasoning.**
  - Goes to `reasoning_streamed`. `reasoning_finished` fires with `{seconds, tokens, cut_short}` when the answer starts or the stream ends.
  - Never spoken, never part of the answer, never saved as the answer.
  - Once reasoning is seen, the wall cap is extended by `REASONING_STREAM_EXTRA_S`, as native does.
- **Partial text.** If text has streamed and the stream then fails or is stopped, the text is kept and saved with the notice (§5.8).
- **Empty answer.** The stream ended with no answer text:
  - after reasoning, the result is `EmptyAnswer` (§5.8, §5.10);
  - otherwise, a `connection_error` notice of kind `EmptyAnswer`;
  - nothing is saved, and history hygiene keeps the chat valid.
- **Truncation.** `probable_max_tokens_truncation` with the server's `finish_reason`, as today.
- **Metrics.** TTFT (first answer token, and first reasoning token separately), TPS from `Usage` when reported, otherwise estimated. Everything goes to telemetry (§5.15).

Not carried over from native: prompt-contract validation and template-level retries (§2.4). The native engine keeps its own loop; moving it onto this consumer is a later option (CD22).

### 5.8 Errors

| Kind | Detected from | Message in the chat notice | Retried |
|---|---|---|---|
| `Unreachable` | Connection refused, DNS failure | "Can't reach {label} ({host}). Check the server is running and this computer can reach it." | Before the first token; not for a server on this computer (CD43) |
| `TlsUntrusted` | Certificate verify failed | "{host}'s certificate isn't trusted on this computer. Add your organisation's CA in the connection's advanced settings, or ask IT." | No |
| `AuthRejected` | 401, 403 | "{label} rejected the credentials ({status})." | Once after refreshing a token command's token (CD24) |
| `ModelMissing` | 404, or a 400 naming the model ("model is required", "not found", "does not exist"; `type: not_found_error`) | "{label} has no model named “{model}”. Pick one in Settings → AI & Models." | No |
| `ContextOverflow` | 400 with `context_length_exceeded`, "maximum context length", "exceeds" | Shown only if the automatic retry also fails: "This conversation is longer than {model}'s context ({n} tokens). Start a new chat or lower Chat history." | **Once**, after learning the limit and dropping the oldest messages (CD21, CD49) |
| `UnsupportedParam` | 400 naming a parameter or an unsupported value (`error.param`, `code: unsupported_parameter` / `unsupported_value`) | Shown only if the retry also fails | Once (CD11). A refused system message counts too (CD47), and so does a 422 or 500 that names a field Qube sent (CV60) |
| `RateLimited` | 429 | "{label} is busy. Try again in {s} s." | Before the first token, honouring `Retry-After` |
| `ServerError` | 5xx | "{label} returned an error ({status})." | 502/503/504, before the first token |
| `Timeout` | Connect timeout | "{label} didn't answer within {s} s." | No (CD53) |
| `Stall` | Read timeout between chunks (`httpx.ReadTimeout`; with `requests`, a `ConnectionError` wrapping `ReadTimeoutError`, CV24) | "{label} stopped sending for {s} s; the reply may be incomplete." | No |
| `ContentFiltered` | `finish_reason: content_filter`; 400 with `code: content_filter` | "{label}'s content filter blocked this {request\|reply}." | No |
| `EmptyAnswer` | Stream ended with no answer text | After reasoning, it names what bounded the reply (CD46): the Max reply tokens setting, with the advice to raise it; Qube's own lower limit for this kind of question; or the model's window. Stopped by itself after reasoning: it also says that the answer may be in the thinking (CV53). Otherwise: "{label} returned an empty reply." | Helper jobs: once (§5.10). Chat: no |
| `Incomplete` | The stream ended with neither a `finish_reason` nor `[DONE]` (CV32) | "The reply may be incomplete." | No |
| `Redirected` | 3xx (CV57) | "{label} points Qube to another address ({host}) instead of answering ({status})." | No |
| `NotEncrypted` | An `http://` address on the internet (CD8, CD44); nothing is sent | "{label}: This address isn't encrypted (http://), and the server is on the internet. Use an address that starts with https://." | No |
| `NoKey` | The connection signs in and there is no key, or it can't be read; nothing is sent | "{label} needs a key, but none is stored." With a variable: "…but {name} isn't set, and none is stored." With a locked keychain: "{label}: The key couldn't be read: the system's keychain is locked or doesn't answer. Unlock it, then ask again." | No |
| `Unreadable` | A reply that isn't JSON, or has no answer in it | "{label} sent a reply that can't be read." | No |
| `StreamError` | §5.6 | "{label} stopped the reply: {message}" | No |
| `PolicyBlocked` | §5.16 | "Your organisation doesn't allow {host}." | No |
| `Stopped` | User Stop | No notice: the partial reply stays as it is | No |

- **Classification** reads `error.type`, `error.code` and `error.param` first, then the status, then the message text.
- **How errors reach the user.**
  - They arrive through `turn_notice` with `kind: "connection_error"` and `{error_kind, status, label, host, detail}`.
  - `main.py:_on_llm_turn_notice` (`:838`) and the conversations view render the notice (C5; polished in C12). It is shown **in the chat**, where the reply would be, because a notification can be switched off (CD34, CV36). It isn't saved as a reply.
  - The "(Connection Error)" token and the "Sorry, my brain encountered an error." text go away for external turns.
- **A shortened message (CD45)** is not an error, but is told in the same place, on both engines: "Only the first 14,000 of this message's {n} characters were used. Attach the text as a document to work on all of it." It is shown for the current question only.
- **Partial replies.** If text had already streamed, it is kept and saved, with the notice under it, and isn't used for memory extraction (CD34). Today it is lost.
- **Other surfaces.**
  - The status bar shows the same short message.
  - Settings shows each connection's last error.
  - The connection report includes the last 10 (§5.14).

### 5.9 Context window and token counting

- **Which context wins.** For external turns, `_active_context_window()` uses:
  1. the smaller of the discovered context (`caps.context_tokens`) and the declared `context_tokens`, when both exist; Settings shows both;
  2. else whichever of the two exists;
  3. else the Context limit setting (today's behaviour).

  **Phase 0 (C2c, CD35)** does part of this: the smaller of the Context limit setting and the window Ollama or LM Studio reports for the loaded model.
- **The Context limit control** in external mode becomes "Server context: 32,768 tokens (read from server)", with an override.
- **Clamp.** §5.5.
- **Overflow retry (CD21).**
  1. On `ContextOverflow`, read the limit from the error's fields (`n_ctx`) or words ("maximum context length is N tokens") and store it with source `overflow`.
  2. Drop the oldest messages from the finished request until it fits (CD49). The question and its sources are never cut there; if they don't fit by themselves, the chat says so.
  3. Retry once, before the first token. A second overflow is shown to the user.
  4. From the next turn on, history, sources and attached documents are fitted to the learned window from the start.
- **Silent truncation (CD21).**
  - When a `Usage` event reports `prompt_tokens` below 0.6 × the estimate, and the estimate is above 2,048 tokens, Qube:
    - logs it;
    - shows "The server may have cut this prompt to {n} tokens. Set the model's context length on the server, or lower Chat history." (once per connection and model);
    - stores `context_tokens = prompt_tokens` with source `truncation`.
  - The 0.6 threshold is a starting value; tune it from telemetry. This is the main defence for Ollama, whose OpenAI endpoint can't set `num_ctx` (CD1, Q1, Q13).
- **Token counts.**
  - Still estimates (`estimate_tokens`).
  - `chars_per_token` per (connection, model) is calibrated from `Usage` as an exponential moving average over the prompt text sent. The estimate then uses the calibrated value instead of 4.0, never going below 3.0. The floor is open: most texts other than English prose take fewer (CV65). The owner gets a proposal once a second tokenizer is measured.
- **Budgets for large windows.** CV23 is not changed here; that is C19's experiment (§5.19).

### 5.10 Reasoning models

**Phase 0 (C4), on every external stream:**
- Reasoning from a field or inline tags becomes `Reasoning` events (§5.6).
- The consumer sends it to the reasoning block, even though Think is hidden in external mode. A reasoning model then shows progress instead of a blank wait (CV11).
- Reasoning is never spoken, never part of the answer, never saved as the answer, and never sent to memory extraction.

**Phase 1 (C11):**
- **The reasoning switch,** learned at Test connection (§5.14) or by the first helper job that needs it. Tried in this order (CV60):
  1. `reasoning_effort: "none"`: vLLM 0.35.0, SGLang, llama-server, Ollama, and LM Studio for models that allow it;
  2. `chat_template_kwargs: {"enable_thinking": false}`: older vLLM and llama-server builds;
  3. `reasoning_effort: "low"` (`"minimal"` where accepted): OpenAI, and gpt-oss on any server. It makes thinking shorter, not absent.

  `switch_works` is recorded from whether reasoning still appeared. Whether gateways pass these fields through is Q16.
- **Helper jobs** (`generate()`, deep research decomposition, memory extraction):
  - send the switch whenever `switch_works`, for the kinds of job that ran out of room on that model (CD56);
  - if the result is `EmptyAnswer` after reasoning, send it again with the first switch not yet tried; when none works, once with twice the token limit;
  - with a switch that is known to work, text that arrives as reasoning in a reply that ended by itself is the answer (CD48);
  - log `empty_after_reasoning` with the token counts.
- **Deep research synthesis** keeps reasoning when the user had Think on and the connection can reason (§5.10 Phase 2); otherwise it is a helper job as above.
- **Chat turns on a model with `reasoning.seen != none`:**
  - the token limit is the answer budget plus a 4,096-token reasoning allowance, clamped to the context (§5.5);
  - `completion_tokens_details.reasoning_tokens`, when reported, feeds telemetry to tune the allowance;
  - after `EmptyAnswer` following reasoning, the reply is asked for once more without thinking, and the user is told (CD57);
  - reasoning isn't shown as the answer in chat until C11b has measured how often it is one, and the owner has decided (CD48).

**Phase 2 (C17), the Think toggle for external connections:**
- One button and one setting for both engines (CD59). Never touched means off here too.
- It appears once the chosen model was seen to think, also without Test connection, and goes away when the model turns out to think always.
- **Off** sends the switch that is known to work, else the first one that isn't refused, and no extra room for thinking. A whole reply that arrives as reasoning is then the answer (CD60).
- **On** sends nothing where the model thinks by itself. A model that thinks only when asked gets `chat_template_kwargs: {"enable_thinking": true, "thinking": true}` (CV87); Test connection finds out (C17c). `reasoning_effort` isn't used for "on" (CV82).
- Where the dialect supports it, `generate_with_progress(think=True)` stops returning `reasoning_skipped="external"`.

### 5.11 Prompt layout

External turns take their layout from the connection's model name:

```python
resolve_prompt_layout(model_id=conn.model, model_display_name=conn.model,
                      model_path="", settings_override=None)
```

Servers apply their own chat templates, so the default `system_ok` holds unless the model-name rules say otherwise. Internal turns are unchanged (C6, CV7). C20 may add a cache-friendly layout for remote connections (§5.19).

### 5.12 Network, security and credentials

- **TLS.** Each connection has its own `ssl.SSLContext`, passed to its `httpx.Client` as `verify=`:
  - before C15b: `certifi`'s list, or the file in `SSL_CERT_FILE`;
  - from C15b on: `truststore.SSLContext`, so the system's list is used, including any company CA that IT installed. The connection's `ca_file` and `SSL_CERT_FILE` are trusted beside it (CD61).

  A client certificate (mTLS) is loaded with `load_cert_chain`. A key with a password is refused (CD61).
- **App-wide system certificates (CD30).** A setting under Advanced and a policy key, `network.use_system_certificates`, off by default. When on, `truststore.inject_into_ssl()` runs at startup, so downloads and knowledge adapters also use the OS trust store. Web search has an encryption of its own (CV79): C15d looks for a way, else the setting says that it isn't covered (CD64).
- **Plain HTTP (CD8).**
  - Allowed for this computer.
  - Allowed with a warning on private networks.
  - Refused for internet hosts, and for a host that doesn't resolve. The exception for a host that a policy names comes with C21.
  - Built in C13a, before any key can be sent (CD44).
  - A Team policy may require HTTPS for everything except this computer.
- **Proxy.** Three modes:
  - `system`: environment variables and the OS proxy settings, with their exceptions. Qube reads them itself through `urllib.request.getproxies()` and `proxy_bypass()`, for `httpx` misses some exceptions (CV77, C15a).
  - `none`.
  - an explicit URL, without a password in it (C15g).

  Loopback is never proxied (`trust_env=False`; Q8). PAC files aren't supported, and the help says so.
- **Secrets (CD4, CD6).** Qube looks for a credential in this order:
  1. the connection's `env_var`, which device-management tools can set;
  2. the keychain (`keyring`, service `Qube.Inference`, user = connection id);
  3. the fallback file, mode 0600, kept out of backups, with a visible note;
  4. **the token command (CD24)**, for `auth.type = token_command`.

  Keys never enter `settings.json`, logs, traces, backups or the policy file. Removing a connection deletes its key.
- **Token command (CD24).**
  - `auth.command` is an argv list, run without a shell, with a 30 s timeout.
  - Its stdout is either the token, or JSON `{"token": "...", "expires_at": "<ISO-8601>"}`.
  - The token is cached in memory until 60 s before `expires_at`, or for 50 minutes when no expiry is given, and refreshed once on a 401.
  - stderr is logged with tokens masked.
  - The command comes from managed config or is typed by the user, and Settings shows it.

  Examples: `["az", "account", "get-access-token", "--resource", "https://cognitiveservices.azure.com", "--query", "accessToken", "-o", "tsv"]`; `["gcloud", "auth", "print-access-token"]`.
- **Gateway attribution (CD24; waits, CD78).** A policy key, `inference.attribution`, off by default. When on, requests carry the OpenAI `user` field with an opaque per-install id (a random UUID stored in settings, never the OS user name), so a gateway can rate-limit and attribute per seat.
- **What Qube sends.** Only what §2.3 lists. Test connection sends fixed test prompts, never user data. Qube sends no telemetry to the endpoint beyond the requests themselves.

### 5.13 Locality, consent and transparency

- **Locality.** `locality.classify(host)` (CD12) runs at Test connection and on first use in each session, and the result is cached per network. The labels are:
  - "This computer";
  - "Private network", or "Company network" for a managed connection, or the policy's `locality_label`;
  - "Internet".
- **Consent (CD13).** Before the first request carrying user data to a connection not on this computer, and again if its URL changes, a dialog:
  - names the host;
  - lists what is sent: messages and history, attachment text, Library excerpts, memories, web results, background memory extraction and deep research;
  - lists what isn't: Library files, voice audio, embeddings, the sidecar's work.

  The choices are "Use this connection" and "Cancel". Answers are stored in `qube.inference.consents`. Nothing carrying user data is sent before consent, including background memory extraction. Test connection's fixed prompts are allowed.
- **Toolbar.** In external mode the native model selector shows "{label} · {model}", with the locality as an icon and tooltip. Its menu lists the server's models and "Manage connections…". Eject stays disabled.
- **Status text.** "Engine: {label} ({locality})" replaces "Engine: External (localhost)".
- **"What leaves your device"** gains an "AI model" row naming the active connection, its host and its locality.

### 5.14 Settings UI, Test connection and the connection report

**Engine & routing card** (`ui/views/settings/sections/ai_models.py:86–106`):

- **AI Engine:** "Internal engine (this computer)" or "External connection".
- **Connection:** the connections, each with its locality tag, plus "Manage connections…".
- **Model:** filled from the server, with a refresh button. Free text where the server has no list. A model is chosen for the user only when the server requires one and lists exactly one chat model; otherwise LM Studio and llama-server keep "Loaded model" (CD37).
- **Status line:** e.g. "Connected · llama-3.3-70b · 32k context · reasons · Private network", or the last error.

**Connection editor** (new `ui/components/inference_connection_dialog.py`, modelled on the SearXNG wizard):

- **Basic:**
  - Name.
  - Server type: Auto-detect, LM Studio, Ollama, llama.cpp server, vLLM / SGLang / NIM, OpenAI-compatible, or Azure OpenAI.
  - Base URL.
  - Authentication: None, API key, API key in a custom header, Azure key, or Token command. The key field is masked, and "Read from environment variable" is an alternative.
  - Model.
  - Context window: Auto or a number.
- **Advanced** (collapsed):
  - Sampling: Auto, Model defaults or Qube settings;
  - certificate authority: System, Qube's bundle or File…;
  - client certificate and key;
  - proxy: System, None or URL;
  - timeouts;
  - extra headers;
  - helper model.
- **Test connection** runs the steps below and shows ✓ or ✗ with a fix hint for each. Save works even after a failed test, since a server may simply be down, but shows a warning.

**Test connection steps** (`discovery.run_connection_test`), each with its own timeout:

1. The URL parses, and the policy allows it (Phase 3).
2. DNS lookup, giving the locality.
3. TCP and TLS, with certificate errors explained.
4. `GET /models`: checks auth (401/403) and fetches the model list (`data: null` → empty).
5. Server-type detection, when Auto is chosen (§5.3).
6. The model exists, or the server serves its loaded model.
7. Context discovery.
8. **A one-token streamed completion with Qube's full parameter set.** Rejected parameters or values are learned (CD11), along with the token parameter and `include_usage`. It also measures time to first token and notes whether reasoning appeared.
9. **Reasoning probe** (only when step 8 saw reasoning, or the model name matches a family `core/qwen3_thinking_policy.py` knows): a short fixed prompt with the reasoning switch off. Records `switch` and `switch_works`.

The results are saved to `ModelCapabilities` (§5.3). Steps 8 and 9 send fixed text, never user data.

**Connection report** (R10 of the review). "Copy report" on the connection editor and in Settings produces a redacted text report:
- the app version;
- server type and version, base URL host, locality;
- model and capabilities;
- context and its source;
- the Test connection results;
- TTFT;
- the last 10 errors with their kinds;
- telemetry summaries (§5.15).

It never contains keys, tokens, header values or user data. This is the first thing B2B support needs.

**Managed connections** show a lock and "Set by your organisation", and their fields are read-only. Test connection and the report still work.

### 5.15 Telemetry

Every external turn adds an `inference` block to the routing-debug record that is already persisted per turn. It holds:

- connection id, server type, model and locality;
- sampling mode;
- TTFT for answer and reasoning;
- prompt, completion, reasoning and cached token counts (`usage.prompt_tokens_details.cached_tokens`), when reported;
- the estimate, and the truncation flag;
- finish reason and error kind;
- retries, overflow retry and self-heal actions;
- reasoning seen;
- guard trips (repetition, degeneration);
- whether the answer was empty.

Helper jobs log one line with task, model, status, tokens and `empty_after_reasoning`.

A rolling per-connection summary over the last 100 turns feeds the status line and the report:
- success rate;
- TTFT p50 and p95;
- errors by kind;
- cached-token share;
- empty-answer rate.

No content is recorded. These are the measurements §7.7 and C19–C20 depend on.

### 5.16 Managed configuration (Phase 3)

**Rewritten on 2026-12-28 by Phase 3's kick-off review, with CD70–CD80.**

**Where Qube looks (CD14, CD70).** The first source found is the policy, even when it has an error. Nothing is merged:

1. Windows: `HKLM\SOFTWARE\Policies\dagaza\Qube`, the value `Policy` (REG_SZ) with the whole JSON document. Only administrators can write there;
2. macOS: `/Library/Managed Preferences/com.dagaza.Qube.plist` (configuration profile for the computer), with the same keys as the JSON; then the file `/Library/Application Support/Qube/policy.json`;
3. Linux: the file `/etc/qube/policy.json`;
4. `QUBE_POLICY_FILE`, only when none of these exists.

A file (2 and 3) counts only if it and its folders belong to the system's administrator and nobody else can write them. Else it isn't used, and Settings says so. A policy from `QUBE_POLICY_FILE` works, but isn't trusted: consent given in advance, token commands, a licence and `allow_http_hosts` in it don't count.

```json
{
  "schema": "qube.policy/1",
  "organisation": "Example Ltd",
  "license": "QUBE1-…",
  "inference": {
    "connections": [
      {
        "id": "example-gpu",
        "label": "Example GPU cluster",
        "server_type": "vllm",
        "base_url": "https://llm.example.com/v1",
        "model": "llama-3.3-70b-instruct",
        "thinks": false,
        "helper_model": "llama-3.1-8b-instruct",
        "auth": {"type": "bearer", "env_var": "EXAMPLE_LLM_KEY"},
        "ca_file": "/etc/ssl/example-ca.pem",
        "locality_label": "Example Ltd network",
        "consent": "preacknowledged"
      }
    ],
    "default_connection": "example-gpu",
    "allow_http_hosts": [],

    "engine": "external",
    "allow_user_connections": false,
    "allowed_base_urls": ["https://llm.example.com/v1", "http://127.0.0.1:*"],
    "require_tls": true,
    "egress_record": true
  },
  "network": {
    "use_system_certificates": true
  },
  "bootstrap": {
    "model_source_dir": "\\\\fileserver.example.com\\qube-models"
  }
}
```

A connection takes every field of `InferenceConnection` (§5.2), by the same names. A token-command connection uses `"auth": {"type": "token_command", "command": ["az", "account", "get-access-token", "..."]}`.

**Which keys need which edition:**

- **Free (CD3):**
  - `connections`, including token commands;
  - `locality_label` and `consent: "preacknowledged"` (CD13, CD74);
  - `default_connection` (CD73);
  - `allow_http_hosts` (CD75);
  - `network.use_system_certificates`;
  - `bootstrap.model_source_dir`.
- **Team, through `has_feature("policy.org_profile_enforce")`:** `engine`, `allow_user_connections`, `require_tls`, `egress_record`.
- **Team, through `has_feature("policy.external_server_allowlist")`:** `allowed_base_urls`.
  - A rule names the scheme, the host (`*.` in front only, for subdomains), the port (`*` allowed; without one, the scheme's own) and the beginning of a path, by whole parts (CD80). It is compared with the connection's address.
  - The rules hold in the client for every request (§5.4) as well as in the UI, so editing `settings.json` doesn't get around them. This guards against mistakes, not against a user with admin rights; network egress rules are the real control.
- **The licence itself** can come with the policy, as `license` (CD77).

**Managed connections (CD72)** have the id `managed:<id>`, so they can't collide with the user's own. The settings hold only what Qube learned about them, and the user's model where the policy names none.

**Edge cases:**

- **Without the licence (CD15):** enforcement keys are ignored and a warning is logged. Settings shows "Your organisation's restrictions need a Qube Team licence; they are not enforced on this device."
- **An invalid policy** is ignored as a whole (CD71). The validation error appears in Settings, in the log and in the connection report. It names the key, never its value.
- **An unknown key** is ignored and named. An unknown `schema` makes the policy invalid.

### 5.17 Egress record (Phase 3, Team)

`~/.qube/logs/inference_egress.jsonl`, rotated like the other logs. One line for each try of a request (CD79), with no content:

```
ts, try, connection_id, host, locality, model,
task (chat | memory_extraction | deep_research_decompose | deep_research_synthesis | kv_hint | test | server_info | replay),
request_bytes, response_bytes, prompt_tokens, completion_tokens, cached_tokens (when reported),
status, error_kind, duration_ms, first_byte_ms
```

`task` can also be `other`: a request that didn't say. No caller leaves it out, and a test checks that.

- **When it is written:** when the policy sets `egress_record` and a Team licence is present.
- **What it is:** the inference half of the planned session egress export (`audit.session_egress_export`, capability `team.audit_export`).
- **How it is presented (CD25):** as an egress record for the privacy report. The file is on the user's own machine and the user can edit it, so compliance audit stays on the customer's gateway. The deployment guide says so.

### 5.18 Enterprise (Phase 4, outline)

- **OIDC SSO** (`enterprise.sso`).
  - `AuthSpec.type = "oidc"` with a `TokenProvider`, using authorisation code with PKCE in the system browser, or device code.
  - Tokens and refresh tokens are kept in the keychain, refreshed before they expire, and refreshed once on a 401.
  - This is for gateways that accept the user's identity-provider token when the token command (CD24) isn't enough: no suitable CLI on the machine, or a sign-in the CLI can't do.
- **Policy server** (`enterprise.policy_server`). It fetches the §5.16 document from an HTTPS URL and verifies its signature, with the licence signing in `core/licensing/sign.py` as the model. It needs its own decision on hosting and key management before any build.

### 5.19 Measured experiments (postponed)

**Postponed on 2026-12-28 (CD66);** the reasons, and when to come back, are in §6 under C19 and C20.

Both experiments run on the quality harness (§7.6) against at least one remote model of 30B+ parameters with a 32k+ context. Their results go in §13 with the data.

**C19: large-context profile (CD26; CV23).** For connections with a known context of at least 32k, compare today's settings with:
- a retrieval cap of 16,000 and 24,000 characters, with the retrieval depth raised so the extra room fills (more sources, not just longer ones);
- sending an attached file whole when it fits in 30% of the window, instead of file-scoped retrieval;
- history fitted by tokens, with the 10-message default raised to the token budget for these connections.

*Decision rule:* a variant ships, for remote connections with ≥ 32k context only, if:
- the grounded-claim rate does not fall;
- labelled completeness improves on the long-document and multi-source items;
- TTFT p95 stays within 1.5× of today's on the test server.

Otherwise D12 stands for remote models too.

**C20: cache-friendly layout (CD26; CV27).**
1. First, measure how often the system message changes between turns, from routing-debug records (Q14).
2. If it changes on more than about 20% of follow-up turns, try a `system_stable` layout for remote connections. The persona and the stable suffixes stay in the system message; per-turn suffixes move into the final user message, beside the retrieval block.

*Decision rule:* it ships if:
- the cached-token share rises;
- TTFT p50 falls on a server with prefix caching;
- the replay set shows no instruction-following regressions (citations, reply shape, disclaimers).

### 5.20 Not in the first release, and not planned

**Later options (CD5):**

- **Remote embeddings** (`/v1/embeddings`).
  - Costs: they change the vector dimensions, which means a full reindex; they send Library chunks off the device during ingest; and they need the same consent.
  - Benefit: worth it for organisations that share one embedding service.
- **Remote sidecar.**
  - Costs: the sidecar's foreground budget (1,500 ms) is tight over a network, and ADR 001's constraints still apply.
  - Alternatives: the helper model (C18) covers most of the value for memory extraction and decomposition. A lean install without the sidecar is supported (CD28).

**Not planned (CD27):** client-side failover or load balancing, response caching, vendor SDKs. Gateways already provide failover and load balancing.

---

## 6. Implementation plan

Sizes: S ≤ 1 day, M 2–4 days, L 5+ days of focused work, including tests and docs.

| Phase | Theme | Stages | Edition | Size | Ships as (CD32) |
|---|---|---|---|---|---|
| 0 | Fix External Server for today's users | C1–C6 | All | M–L | A fix release, on its own |
| 1 | Any endpoint, reliably | C7–C14 | All | L | The connections release |
| 2 | Company networks, Think, measured quality | C15–C20 | All | L | A following release |
| 3 | Managed configuration and governance | C21–C23 | Provisioning: all; enforcement: Team | M–L | |
| 4 | Enterprise | C24–C25 | Enterprise | L each; each needs a decision first | |

### Phase 0 — Fix External Server (C1–C6)

#### Phase 0 kick-off review (2026-12-25, code reference `74a980c`)

**Result.** Phase 0 is still right, and every bug it fixes is still there. Checked by running today's worker against a throwaway fake server, without a model. Ten findings are new (CV31–CV40); they change C2, C4 and C5, and led to six decisions (CD33–CD38, §4.1), agreed by the owner on 2026-12-25.

**The findings Phase 0 fixes:**

| Row | Today | How it was checked |
|---|---|---|
| CV2 | Holds | Code: `voice.py:598–613` picks a label only; no settings key |
| CV3 | Holds | None of the four requests carries `model` |
| CV5 | Holds | `data:` without a space gives an empty reply. An empty `choices` list, first or last, gives the error text, and what had streamed isn't saved |
| CV6, CV19 | Hold | `generate()` returns `""` on a 500, and `None` when `content` is null |
| CV7 | Holds, and is wider | See CV38 |
| CV10 | Holds | 401, 400, 503 and a mid-stream `error` all give the same text |
| CV11, CV18 | Hold | A reasoning field is dropped; inline `<think>` is shown, spoken and saved |
| CV13 | Holds | The FAQ's "Privacy" bullet |
| CV17 | Holds | After one 503, a server that enforces alternation refused the next three questions in that chat |
| CV24, CV25 | Hold | A stall shows "(Connection Error)"; `content_filter` is saved as a normal reply |

**What 1.5.0 added, checked for Phase 0:**
- **Custom instructions and the user's own skills** reach the server inside the system message or the last user message. Merging same-role messages (C5b) keeps them in front of the current question, because the earlier, unanswered question goes first. After a failed first turn the instructions stay in the system message, since the chat has no reply yet.
- **Whole documents** make an unknown window much more costly (CV37, CD35).
- **Line breaks** are kept in what is sent. Messages are merged with a blank line, so nothing is flattened.
- **`_message_behind`** (`:389`) reads the saved history before the prompt is rendered. History hygiene runs on the rendered list, after it, so the two don't touch.

**Moved lines in `workers/llm_worker.py`:**

| What | `389c026` | `74a980c` |
|---|---|---|
| `api_url` | 429 | 592 |
| `_sampling_payload`, `_is_local_llm_service` | 497, 515 | 660, 678 |
| `_resolve_turn_prompt_layout` | 571 | 729 |
| `_flush_server_kv_hint`, `notify_active_session_changed`, `_ensure_cross_session_server_flush` | 594, 627, — | 757, 790, 810 |
| `_active_context_window` | 1092 | 1284 |
| `_bound_session_history` | 1557 | 1922 |
| `_truth_diff_context` | 1709 | 2068 |
| `generate`, `generate_with_progress`, `_stream_helper_over_http` | 2208, —, 2393 | 2584, 2639, 2769 |
| The user message is saved | 2620 | 2999 |
| Main stream | 5376–5530 | 5890–6058 |
| `set_provider`, `_close_active_stream` | 6122, 6278 | 6650, 6806 |

Elsewhere: `main.py:_on_llm_turn_notice` is at 840, and `refresh_think_toggle` in `ui/views/conversations_view.py` at 5660.

**Stages.** C1, C2, C4 and C5 are split, so that each part can be reviewed and reverted on its own. Order: **C1a, C1b, C2a, C3, C2b, C2c, C4a, C4b, C5a, C5b, C6.** C5b needs only C1a and C6 only C2a, so either can move forward. C1b needs a model run; if it has to wait, C2a and C3 go ahead without it, but C4a should not.

**Interfaces fixed by this review:**

| Interface | Made in | Used by |
|---|---|---|
| `InferenceConnection`, `ConnectionStore.active()`, `.set_active(id)`, `.set_model(id, model)` | C2a | C3, C2b, C2c, C6, C8 |
| Settings `qube.inference.connections`, `qube.inference.activeConnectionId` | C2a | All |
| `capabilities.defaults_for(server_type)` with `model_required` | C2a | C2b, C10 |
| `discovery.list_models(conn)`, `discovery.loaded_window(conn, model)` | C2a, C2c | C2b, C10, C12 |
| `StreamEvent`: `Content`, `Reasoning`, `Usage`, `Finish`, `StreamError` | C4a | C4b, C5a, C7 |
| `read_stream(open_response, cancelled) -> Iterator[StreamEvent]` | C4a | C5a, C7 |
| `InferenceError(kind, status, detail)` and `user_message(error, conn)` | C5a | C7, C12 |
| `turn_notice` of kind `connection_error`: `{error_kind, status, label, host, detail, partial}` | C5a | C12 |
| `normalize_roles(messages)` | C5b | C7, C10 |

**Common to every brief below:**
- **Leaves alone:** the native engine's path and requests, the sidecar, sampling values, and `core/prompt_renderers.py`. The 128 prompt goldens stay identical.
- **Regression checks:** the whole suite against the baseline (§12.9); `core/inference/` imports no Qt. New modules are plain Python, so PyInstaller finds them through their imports.
- **Rollback:** revert the stage's commit. Older builds ignore the new settings keys and go back to port 1234.

**C1 — Test infrastructure.**

- `tests/fixtures/fake_inference_server.py`: a `ThreadingHTTPServer` on a random port, in a thread. Each test scripts what it needs, and every request is captured for assertions. Scripts cover:
  - required auth and a required model;
  - `/v1/models` variants, including `data: null`;
  - the §5.6 stream variants;
  - status codes with OpenAI-, vLLM- and Ollama-shaped error bodies;
  - `Retry-After`;
  - a slow first token, stalls, and a disconnect mid-stream;
  - **a strict-alternation mode that answers 400 to consecutive same-role messages**;
  - an overflow error naming the limit;
  - under-reported `usage`;
  - a rejected parameter or value named in `error.param`;
  - reasoning in a field and inline;
  - `finish_reason: content_filter`.
- `tools/capture_inference_stream.py`: records the raw SSE bytes of fixed synthetic prompts from a running server into `tests/fixtures/inference_streams/<server>-<version>-<model>.sse`, with a metadata header. Start with what runs locally: Ollama, LM Studio, llama-server. Add more as the §7.5 matrix grows. No user data, ever.
- **Characterisation tests.** Drive today's external chat turn, `generate()` and the helper stream against the fake server, marked `xfail(strict=True)` with the CV each one shows: CV3, CV5, CV6, CV17, CV18, CV19, CV24. Later stages remove the markers; with `strict=True`, a fix fails the test until its marker goes (§12.5).
- **Acceptance:** the fixture's self-tests pass, and the characterisation tests run in CI (HTTP only; HTTPS comes with C15).

**Brief (2026-12-25): C1a — the fake server and the characterisation tests.** Size M.
- **Change and why:** the fixture above, and a strict `xfail` for each bug, so that no later fix is silent. Real servers send chunked replies; the fixture must too, because `requests` holds back unchunked text and that looks like a Qube bug.
- **Touches:** new `tests/fixtures/fake_inference_server.py`, `tests/test_fake_inference_server.py`, `tests/test_external_engine_characterisation.py`. Whole turns run on a real `LLMWorker` built as in `tools/eval_instructions/runner.py:Bench`, in external mode. No product code.
- **Depends on / unblocks:** nothing / every other stage.
- **Assumptions to check first:** a turn runs in the test's own thread (`worker.start = worker.run`), except the Stop tests, which need a real thread.
- **Risks:** slow or flaky tests. Timeouts are set to under a second on the worker, and no test waits for a real one.
- **Tests:** `xfail(strict=True)` for CV3, CV5, CV6, CV17, CV18, CV19 and CV24, plus CV31 to CV35. The KV hint's test has a slow server and measures the caller's wait.
- **Acceptance:** every `xfail` fails for its own reason, checked once by hand; the new files add under 60 s to the suite.
- **As built (2026-12-25):** 20 tests of the fake server, and 33 of whole requests on a real `LLMWorker`: 9 hold today and must go on holding (among them the exact set of keys each kind of request sends), 24 are strict `xfail`s for CV3, CV5, CV6, CV10, CV17, CV18, CV19, CV24, CV31, CV32, CV33, CV34 and CV35. Each was checked by hand to fail for its own reason. Both files take about 9 s together.
  - Departures: every turn runs on the worker's own thread, as in the app, not only the Stop tests. The shared bench is a file of its own, `tests/external_engine_bench.py`. The Stop tests use a 1.5 s read timeout, so that today's wait can be told from the 0.25 s of CD33.
  - The `xfail`s accept only an `AssertionError`, so a broken test can't pass for a finding.
  - For C5a: `test_a_cut_reply_is_announced` expects the notice kind `connection_error`. If C5a names it otherwise, that expectation changes with it.
  - No existing test changed, and no product code.

**Brief (2026-12-25): C1b — recorded streams from local servers.** Size S. **Needs the owner's OK for each model run.**
- **Change and why:** `tools/capture_inference_stream.py` and the first captures. Hand-written streams only contain the quirks we already know. The captures also confirm CV39 and CV40.
- **Touches:** the new tool; `tests/fixtures/inference_streams/`; `tests/test_inference_stream_corpus.py`.
- **Depends on / unblocks:** C1a / C4a, C4b.
- **Runs, one at a time, smallest first:** Phi-4 mini, then Phi-4 mini reasoning, on LM Studio and then on Ollama. Importing them into Ollama copies several GB into its store. llama-server isn't installed, so it waits for the owner's word.
- **Risks:** personal data in a capture. Prompts are fixed and made up, and the scan of §12.2 runs on the files. Paths in a model's id are replaced.
- **Tests:** each capture parses, and its header names the server, version and model.
- **Acceptance:** an ordinary and a reasoning capture from each of the two servers, with the charset header recorded (CV34).
- **As built (2026-12-25), LM Studio's part:** the tool, its tests, and six captures from LM Studio 0.4.9: Phi-4 mini reasoning (`plain`, `sum`, `cut`) and Nemotron 3 Nano 4B with `reasoning_effort: "none"` (the same three).
  - Each capture is one file: a first line, an SSE comment, with what was asked, then the reply's bytes. A `.gitattributes` beside them keeps git from changing their line ends on Windows.
  - Departures: Nemotron instead of Phi-4 mini, which LM Studio doesn't have here. `<case>` and a tag are added to the file names.
  - What they show: no charset (CV34); reasoning in `reasoning_content`, never inline; an empty `delta` with the finish reason; and, when usage is asked for, a last chunk with empty `choices`, which today's parser fails on (CV5). A reply cut while reasoning has an empty text (CV19). New: CV41, CV42; Q3 answered.
  - How they were run: on the processor only. `--gpu off` alone isn't enough, because LM Studio keeps the Vulkan engine; its service was started with `VK_DRIVER_FILES=/dev/null`. `lms server start` also turns on LM Studio's "start on launch" and must be undone afterwards.
- **As built (2026-12-25), Ollama's part:** five captures from Ollama 0.20.2 with `qwen3:0.6b`: `plain`, `sum` and `cut` with its usual reasoning, `plain` and `sum` with `reasoning_effort: "none"`. A `cut` without reasoning was dropped: the model stopped by itself before the limit.
  - Departure: one small model pulled into a temporary Ollama of its own (own port, own store, processor only) instead of importing Phi-4, so the owner's store stayed as it was. The model from Ollama's library has the template that makes reasoning switchable; an imported file might not.
  - What they show: no charset (CV34); reasoning in a field named `reasoning`, not `reasoning_content`; a `content` of `""` beside it. Confirmed: CV37, CV40, and `context_length` in `/api/ps`. An unknown model is a 404, a missing one a 400.

**C2 — Send a model, picked from the server's list** (was C1).

- Minimal `core/inference/capabilities.py`: the `llamacpp`, `lmstudio` and `ollama` server types, and `model_required`.
- Minimal `core/inference/connections.py`: the built-ins only, plus the `qube.inference.*` settings keys (CD7).
- `discovery.list_models()`: `GET /v1/models` (with `data: null` → empty), falling back to Ollama's `/api/tags`.
- A **Model** selector in the Engine & routing card, filled when a provider is chosen and on refresh. When a model is chosen for the user: CD37.
- Every request carries `model` when one is set. For Ollama with no model chosen, Qube asks the user to pick one instead of sending.
- Help: correct the FAQ's "another PC" bullet (CV13) and describe the Model selector.
- **Acceptance:**
  - With Ollama running and a model pulled, a chat turn streams a reply, and memory extraction and deep research reach Ollama.
  - LM Studio with no model chosen behaves as today.
  - Unit tests assert that every call site's payload includes `model`.
  - The CV3 `xfail` marker is removed.

**Brief (2026-12-25): C2a — connections, and a `model` in every request.** Size M.
- **Change and why:** fixes CV3 and CV35; implements CD7, CD37 and CD38. The worker gets its URL, model and server type from the active connection. The KV hint moves off the UI thread and isn't sent to Ollama. A turn no longer waits for the hint.
- **Touches:**
  - new `core/inference/{__init__,connections,capabilities,discovery}.py`;
  - `workers/llm_worker.py`: the four requests (776, 2629, 2795, 5923), `api_url` (592), `set_provider` (6650), and the hint (757–825);
  - `core/app_settings.py`, `assets/config/settings.schema.json`, `core/settings_section_reset.py`.
- **Leaves alone:** the saved provider (C3), the UI (C2b).
- **Depends on / unblocks:** C1a / C3, C2b, C2c, C6.
- **Assumptions to check first:** LM Studio accepts a request with no `model` when one is loaded, as today (confirmed, C1b). With none loaded and no `model`, it may load one by itself or refuse; not tried in C1b, because it could have picked a model of 17 GB. The settings schema has no list type yet, so `qube.inference.connections` needs one, or an object keyed by id.
- **Risks:**
  - LM Studio's users: with no model chosen, the body must be identical to today's. A test compares them.
  - `localhost` becomes `127.0.0.1`. A server that listens only on `::1` would stop being found; say so in the changelog.
  - Dropping the wait for the hint could let the hint and the turn overlap on LM Studio. The hint is skipped once a turn has started.
- **Tests:** `tests/test_inference_connections.py`, `tests/test_inference_discovery.py` (`data: null`, embedding models, `/api/tags`); each request's body with and without a model; Ollama with no model sends nothing and says why. The CV3 and CV35 markers go.
- **Acceptance:** every request carries the chosen model; without one, LM Studio's bodies are byte-identical; opening a chat returns in under 50 ms on a server that takes 4 s.
- **As built (2026-12-25):** `core/inference/` with `connections.py`, `capabilities.py` and `discovery.py`, no Qt; the two settings keys, their reset (CD38); the worker's four requests go to `worker.connection` and carry its model. `api_url` and `_is_local_llm_service` are gone.
  - **LM Studio's users:** the raw bytes and headers of six kinds of request (three chat turns in two chats, `generate()`, the helper stream, the hint) are identical to the version before, compared with both versions side by side. Only the address differs: `127.0.0.1` for `localhost`.
  - **Ollama:** its only chat model is chosen and saved (CD37). With none, or several, nothing is sent and the chat says what to do. `/api/show` tells which models are for chat; LM Studio's `/api/v0/models` does the same for C2b; names decide only where neither answers.
  - **The hint** goes out from a thread of its own, for a chat that is opened and for a turn in another chat. It is never sent to Ollama.
  - **CV41:** a reply by another model than the chosen one is logged. Showing it stays with C12.
  - Departures: `qube.inference.connections` is an object keyed by id, not a list (§5.2), so an entry can't be there twice and the schema needs no new type. The settings store turned every object's values into numbers and dropped the rest, so the key has a case of its own there. The hint of a turn in another chat is still sent, only without waiting, instead of being skipped: it leaves before the turn's request, as today. `set_provider(port)` stays until C3 rewires the menu.
  - Changed tests: the CV3 and CV35 markers are gone, and the CV3 test names a model, as a user of such a server now has one. The stand-in workers of `test_s62_synthesis_wait.py` and `test_s63_synthesis_reasoning.py` have a connection instead of `api_url`; what they check is the same.
  - Left for C5a: `generate()` still fails without a log line (CV6), also when no model is chosen.

**Brief (2026-12-25): C2b — the Model selector and its help.** Size S.
- **Change and why:** the user picks the model from the server's list, or types a name when there is none (§5.14).
- **Touches:** `ui/views/settings/sections/ai_models.py:97–112`, `ui/views/settings/handlers/voice.py:575–619`, `ai_models.py:150–160`, `persistence.py:345`; the FAQ and AI & Models help pages; the settings tour if its steps move.
- **Depends on / unblocks:** C2a, C3 / C2c.
- **Assumptions to check first:** the list is fetched off the UI thread; Settings can close while it loads.
- **Risks:** a dead server must not slow Settings down. The two copies of the engine labels must stay the same.
- **Tests:** the list, an empty list, a refused connection, LM Studio's `type` from `/api/v0/models` where it answers, one chat model beside an embedding model; a saved model that is no longer listed stays selected and is marked. The five help checks.
- **Acceptance:** checked on screen in both themes with Ollama's empty list and with LM Studio's; the FAQ no longer mentions another PC.

- **As built (2026-12-25):** `ui/views/settings/external_model_row.py`, a row under External Provider with the menu, **Refresh** and one line of notice. It asks the server from a thread of its own each time it comes into view, when the engine or the provider changes, and on Refresh. An answer for an earlier question is dropped, and so is one that arrives after the page is gone. With the built-in engine, nobody is asked and the row is off.
  - **The menu:** "Loaded model" where the server doesn't require a name; the chat models; a saved model the server no longer lists, which stays chosen, with a notice; and "Type a name…", always. Embedding models are left out, and a typed name reaches one whose name misled Qube.
  - **CD37** has one rule for the page and for a turn, `discovery.only_choice()`: opening the page with Ollama's only chat model chooses and saves it.
  - **Notices:** the server didn't answer; it has no chat model; it needs to know which one; it doesn't list the saved one.
  - Help: the FAQ has a section "which model answers" and no longer mentions another PC (CV13); the AI & Models page; `corpus_version` 1.0.48. The settings tour's step on the provider names the model too. The five help checks pass.
  - Found on the way: CV43. A long model name gives way in a narrow window instead of widening the page.
  - `tests/test_external_model_row.py`, 21 tests; 12 pieces were broken once to see that a test fails. Rendered offscreen in both themes at two widths, with made-up answers.
  - On screen (2026-12-25, the owner, with a real Ollama holding two models): the ten steps for C2a, C3 and C2b passed.

**Brief (2026-12-25): C2c — use the window the server reports.** Size S.
- **Change and why:** CV37. `_active_context_window` and `active_context_window` (1262–1300) use the smaller of the Context limit and what the server reports for the loaded model.
- **Touches:** `core/inference/discovery.py:loaded_window`, the two functions above, the FAQ's "context limit quirks".
- **Leaves alone:** the Context limit setting itself, the clamp, overflow retries, calibration and truncation warnings (C10).
- **Depends on / unblocks:** C2a / C10.
- **Assumptions to check first:** Ollama's `/api/ps` gives `context_length` for the loaded model (confirmed live, C1b). LM Studio reports the loaded window as `loaded_context_length` in `/api/v0/models` (Q3, confirmed). Before the first message the model isn't loaded, so the window is unknown: that turn uses the setting, as today.
- **Risks:** smaller budgets for users whose server really has a small window. That is the point, but earlier messages and documents get less room, so the changelog says so. A slow or missing answer must cost at most 0.5 s and fall back to the setting.
- **Tests:** smaller, larger, absent, malformed and slow answers; an attached document on a 4,096 window goes in as passages with the existing notice.
- **Acceptance:** with a reported 4,096, no prompt is estimated above it; with none reported, requests are identical to C2a's.

- **As built (2026-12-25):** `discovery.loaded_window()` reads Ollama's `/api/ps` and LM Studio's `/api/v0/models`. `LLMWorker.refresh_server_window()` asks once at the start of a turn, and before a Deep Research synthesis, so that all budgets of a turn agree. The answer belongs to one server and model. The two window functions share `_configured_window()`; the Settings page's note reads the last answer and never asks.
  - LM Studio without a chosen model, or with one it doesn't list, answers with a loaded model (CV41): with several loaded, the smallest window counts. A loaded embedding model's window doesn't.
  - **Measured** on the fake server, Context limit 32,000 (prompt tokens, estimated):

    | Reported window | 150-passage document | Long chat |
    |---|---|---|
    | none | 21,799 | 7,332 |
    | 16,384 | 11,574 | 7,332 |
    | 8,192 | 4,994 | 4,877 |
    | 4,096 | 2,194 | 1,838 |

    Each is what the same number as the Context limit gives. With nothing reported, or more than the setting, the requests are C2a's.
  - `max_tokens` still comes from the setting: 4,096 for a window of 4,096. That is C10's clamp (CD21).
  - Help: the FAQ's "context limit quirks" and the generation parameters page; `corpus_version` 1.0.49.
  - `tests/test_external_window.py`; 12 pieces were broken once to see that a test fails. Changed test: `test_ollama_s_only_model_is_chosen` counts the requests for the model list, no longer all page requests, as a turn now makes one more.
- **Not covered:** the first message, before Ollama has loaded the model (CV44): C2d.

**C2d — Load Ollama's model first** (added 2026-12-25; CV44, CD39). Size S.
- **Measured first,** with Ollama 0.20.2 and qwen3:0.6b on the processor, four rounds: the first token came after 0.75 s without and 0.82 s with the load in front (medians). The chat request keeps the window of 4,096. Asking for a model that is loaded already takes under 0.1 s. Ollama drops a load whose request goes away.
- **As built (2026-12-25):** when `/api/ps` doesn't list the chosen model, `refresh_server_window()` calls `discovery.load_model()` from a thread of its own, then reads the window. Ollama's only chat model is chosen before that, so it counts for the first message too.
  - **Stop** ends the wait within a tenth of a second, and a turn stopped before its request sends nothing. Stop during a request stays with C4a. Deep Research has its own cancel.
  - A load that fails, or a server that doesn't answer, leaves the turn as in C2c; the request itself then shows the error.
  - The question is saved before the load starts, so closing Qube meanwhile doesn't lose it.
  - Without a chosen model, a turn now asks for the model list at its start and again at the request.
- **Live** (made-up document of 150 passages as the first message, window 4,096): before, a prompt of 19,488 tokens, which Ollama's log shows cut to 4,096; now 2,569, uncut, and a reply after 21.5 s on the processor.
- `tests/test_external_window.py`, 43 tests with C2c's; ten pieces were broken once to see that a test fails. Help `corpus_version` 1.0.50.

**C3 — Save and apply the provider choice** (was C2).

- `activeConnectionId` is saved when the user selects a provider. It is applied when the worker starts (`LLMWorker.__init__`) and whenever the setting changes (the settings-changed path in `main.py`).
- With no saved choice, CD36's rule applies (§5.2), and the choice is applied, not just displayed.
- **Acceptance:** choose Ollama and restart, and requests go to 11434 (tested with a fake server on a random port). The label and the target never disagree.

**Brief (2026-12-25): C3 — save and apply the provider.** Size S.
- **Change and why:** fixes CV2, with CD36's rule (§5.2).
- **Touches:** `workers/llm_worker.py:592, 6650, 6921`; `voice.py:598–613`; `persistence.py:345–360`; `main.py:1421` and `_on_external_settings_reloaded` (1433).
- **Leaves alone:** the engine switch itself, and unloading the native model.
- **Depends on / unblocks:** C2a / C2b.
- **Assumptions to check first:** every path that changes the engine emits `engine_mode_changed`.
- **Risks:** the label is filled only when Settings opens, so it must read the saved choice and never the ports. A change during a reply applies to the next turn.
- **Tests:** choose, restart, and the request goes to the saved server; an existing external user with only Ollama running stays on LM Studio; a first switch to External saves what it found; an edit of `settings.json` and a page reset are applied.
- **Acceptance:** label and target agree in every one of those cases. The CV2 test is new, since C1's list had none.
- **As built (2026-12-25):** `set_active_connection(id)` saves the choice and uses it from the next request on; the worker starts with the saved one; `reload_connection()` follows an edit of `settings.json` or a reset of the page. The label shows the saved connection, never the ports.
  - The first switch from the built-in engine to External looks at 1234, then 11434, saves what answers (LM Studio when neither does) and never looks again (CD36). It's the worker that notices the switch, so it also holds for an edit of `settings.json`. Who already used External stays on LM Studio.
  - `tests/test_inference_provider_choice.py` clicks through the real settings page and `main.py`'s own handlers. Each of the seven pieces was broken once to see that a test fails.
  - Changed test: `test_the_external_engine_gets_the_same_block` (user instructions) switches to External, which now looks at the ports, so its result hung on whether an Ollama ran on the computer. It no longer looks at real ports; what it checks is the same.
  - Small differences: the menu now lists LM Studio before Ollama. The status line names the server as well as the port.
  - On screen: passed together with C2b.

**C4 — One tolerant stream parser, with the reasoning split** (was C3, plus CD18 Phase 0).

- `core/inference/sse.py` (§5.6), with inline-tag splitting through `ReasoningChannelSplitter`.
- Used by the main stream (`:5420–5470`, changed in place until C7) and by `_stream_helper_over_http`.
- In the main stream:
  - `Reasoning` events drive `reasoning_streamed` and `reasoning_finished`;
  - reasoning is never added to the answer, the TTS queue or the saved reply;
  - the wall cap is extended once reasoning is seen;
  - model-name filters are chosen from the connection's model (§5.7).
- Check that the conversations view shows the reasoning block while the Think button is hidden. Fix it if it doesn't.
- **Acceptance:**
  - Fixture streams each produce the right text, reasoning or error: `data:` without a space, an empty-`choices` first chunk, a usage-only last chunk, `null` content, inline `<think>`, `reasoning_content`, and a mid-stream `error`.
  - Inline reasoning never reaches the answer, TTS or the database.
  - The existing S62/S63 helper tests pass.
  - The CV5 and CV18 `xfail` markers are removed.

**Brief (2026-12-25): C4a — one parser, and a Stop that works.** Size M.
- **Change and why:** fixes CV5, CV31 and CV34; implements CD33. Checking `cancel` on each chunk can't work while the server is silent. Shutting the socket down would, but only once a response exists, and it reaches into `requests`' internals.
- **Touches:** new `core/inference/sse.py` and `core/inference/stream_reader.py`; the main loop (5923–6000), `_stream_helper_over_http` (2769) and `cancel_generation` (6909).
- **Leaves alone:** filters, guards, TTS sentence breaks and the wall limit keep today's behaviour. The helper keeps its progress phases and its 300 s and 900 s waits.
- **Depends on / unblocks:** C1a, C1b / C4b, C5a.
- **Assumptions to check first:** what the chat view does with a reply that finishes after Stop: `on_llm_response_finished` starts a new bubble when the old one was let go. Compare with the built-in engine, and match it.
- **Risks:**
  - the reader outlives a stopped turn until its read ends. It holds no lock and can't send events to the next turn.
  - closing Qube must not wait for it, so it is a daemon thread.
  - speed: the queue must not delay tokens. Time to first token and throughput are compared before and after on the fake server.
- **Tests:** every §5.6 variant; bytes decoded as UTF-8 whatever the headers say, and lines split only at `\n`; Stop while text flows, in a gap, and before the headers; a second message right after Stop. The S62 and S63 tests that patch `requests.post` stay as they are. The CV5, CV31 and CV34 markers go.
- **Acceptance:** in all three cases Stop ends the turn within 0.5 s, keeps the text, and shows no error; "Café" arrives as "Café" in deep research.

- **As built (2026-12-25):** `core/inference/sse.py`, a parser that gives `Content`, `Reasoning`, `Finish`, `Usage`, `AnsweredBy` (the model's name, for CV41) and `StreamError`; and `core/inference/stream_reader.py`, which reads on a daemon thread and hands the events over in a queue that is polled every 0.1 s. The main stream uses both. The helper has a thread of its own already, and uses the parser.
  - **Stop** ends the turn within 0.5 s while text flows, in a silence, and before the first token. The text so far is saved, as on the built-in engine, and no error is shown.
  - **The chat view,** checked with the real one: a reply that ends after Stop adds no second bubble. It is the path the built-in engine takes.
  - **What an abandoned reader does:** while text flows, it closes its connection with the next piece, so the server can stop writing. In a silence it waits for the server or its timeout, as before; the next message is answered meanwhile, on a server that answers more than one request at a time.
  - **Speed** on the fake server, old and new: first token 1.4 and 2.0 ms; 4,400 and 4,270 tokens a second; no difference at a token every 10 ms.
  - Departures: lines are split by `requests` as bytes, so also at a lone `\r`, which JSON never holds bare. A chunk that carries nothing becomes an empty `Content`, as the helper counts it as a sign of life. An error in the middle of a Deep Research stream now fails the job; before, half a report passed for a whole one.
  - Left as they were: an error in a chat's stream still loses the text and shows the generic message (CV10, C5a), and reasoning in a field is dropped (C4b).
  - `tests/test_inference_sse.py`, 39 tests, with the recordings of C1b among them. Sixteen pieces were broken once; two of them needed a test more. The CV5, CV31 and CV34 markers are gone.
  - On screen (2026-12-25, the owner, with a real Ollama): the six steps for C2c, C2d and C4a passed.

**Brief (2026-12-25): C4b — reasoning apart from the answer.** Size M.
- **Change and why:** fixes CV18, CV33 and the first half of CV11 (CD18, Phase 0).
- **Touches:** `sse.py` (inline tags through `ReasoningChannelSplitter`); the main loop; model-name filters (`is_gemma_model_identity`, and the Harmony leftovers for gpt-oss names: `is_reasoning_family_harmony_leak_strip_candidate` covers Qwen3 and Nemotron only, so §5.7's use of it for gpt-oss needs `is_harmony_model_name` in `core/harmony_protocol.py`).
- **The lone closing tag:** when one arrives on its own line in text that never opened a block, what came before it becomes reasoning. The answer in the chat is replaced through `stream_replaced`, and speech through `tts_turn_superseded`. Sentences already spoken can't be taken back.
- **Depends on / unblocks:** C4a, and C2a for the model's name / C11, C17.
- **Assumptions to check first:** the chat view shows the reasoning block while Think is hidden (from the code it doesn't depend on the button); how the captures of C1b mark reasoning.
- **Risks:** an answer *about* `<think>` tags must not be cut: tags inside a line stay text, as today. Reasoning isn't in history, as on the built-in engine.
- **Tests:** a field, inline tags, tags split across chunks, a lone closing tag, a tag quoted in an answer, reasoning and no answer. For each: shown, spoken, saved, and what memory extraction gets. The CV18 and CV33 markers go.
- **Acceptance:** no reasoning in the saved reply in any of them, and none spoken except before a lone closing tag; the block closes when the answer starts, or at Stop.

- **As built (2026-12-25):** `core/inference/reasoning.py`. `separate()` sits between the parser and whoever reads the events. It turns tagged text into `Reasoning`, and gives `WasReasoning` when a closing tag without an opening one shows that all the text so far was reasoning. The chat and Deep Research both use it.
  - **In the chat,** reasoning goes to the block the built-in engine uses, which doesn't need the Think button. It is saved with the reply, apart from it. It isn't spoken, isn't in the next turn's history, and isn't in the text memory extraction reads. The block closes when the answer starts, at the end, at Stop and on an error.
  - **A lone closing tag** counts when it begins or ends its line, no opening tag came before it, and it isn't in a code block. The reasoning then moves to the block, speech that waits is dropped, and the answer takes the text's place with its first words. If the chat isn't the open one at that moment, it is put right when the reply ends.
  - **The turn's time limit** grows by 5 minutes once a model reasons, as on the built-in engine. There is no limit on the reasoning itself (CD18).
  - **Speed** on the fake server is that of C4a.
  - **Departures:** no filter by the model's name (CV45, CD40). Deep Research was not in the brief; its reports carried inline reasoning too.
  - **Not in this stage:** `generate()` doesn't use a stream, and still returns inline reasoning; C5a takes it in. Reasoning without an answer shows the block and nothing else until C5a.
  - `tests/test_inference_reasoning.py`, 94 tests, some with the real chat view. Twenty-two pieces were broken once; six of them needed a test more, and one line proved needless and went. The CV18 and CV33 markers are gone.
  - On screen (2026-12-25, the owner, qwen3:0.6b on a real Ollama): the five steps passed.

**C5 — Real errors, and history hygiene** (was C4, plus CD19).

- `core/inference/errors.py` with the §5.8 classification, structured fields first. It includes `Stall` (CV24), `ContentFiltered` (CV25), `EmptyAnswer` and `Stopped`.
- `generate()` checks the HTTP status, never returns `None`, and logs why it returns `""` (CV6, CV19).
- The main stream keeps partial text on failure and on Stop.
- A `connection_error` turn notice replaces "Sorry, my brain encountered an error." for external turns (`main.py:838` and the conversations view).
- `core/inference/request_builder.py` with `normalize_roles` (§5.5), applied to every external request.
- **Acceptance:**
  - Fake-server cases each show their own message: refused, 401, 400 "model is required", 404, 429, 500, connect timeout, stall, content filter, empty answer.
  - Partial text survives a mid-stream failure and a Stop (Q15).
  - **In strict-alternation mode, a failed turn followed by a new question succeeds.**
  - The CV6, CV17 and CV24 `xfail` markers are removed.

**Brief (2026-12-25): C5a — errors that say what happened.** Size M.
- **Change and why:** fixes CV6, CV10, CV24, CV25, CV32 and CV36, and logs CV19; implements CD34. A notification alone can be suppressed, so the message goes in the chat.
- **Touches:** new `core/inference/errors.py`; the main stream's error handling (6044–6058); `generate()` (2584), which also leaves out inline reasoning (`separate()`, C4b); `main.py:840`; `ui/views/conversations_view.py` (a line under the reply, in the theme's colours); `docs/` and the FAQ.
- **`ContextOverflow` in Phase 0:** there is no retry until C10, so its message is shown at once and names what the user can do: a longer context on the server, a lower Context limit, or a new chat.
- **Leaves alone:** the built-in engine's error texts, and retries (CD10, C7).
- **Depends on / unblocks:** C4a / C7, C12.
- **Assumptions to check first:** what reads the old error texts: `is_assistant_failure_message` (`core/memory_filters.py:45`) skips memory extraction through them, so the turn must now mark itself. Chat titles need a saved reply, so a partial one could become a title; check that this is acceptable or skip it.
- **Risks:** a server that never sends a finish reason or `[DONE]` would show "may be incomplete" on every reply. The captures show whether LM Studio or Ollama does.
- **Tests:** each kind in the acceptance list above, plus overflow and an unfinished stream; partial text is saved, and nothing is saved when there is none; the message shows with notifications off; `generate()` returns `""`, never `None`, and logs the kind. The CV6, CV19 and CV24 markers go.
- **Acceptance:** each case shows its own message in the chat; no key or full URL reaches the log.

- **As built (2026-12-25):** `core/inference/errors.py` names each failure and words it. The worker ends every external turn in one place: it keeps what arrived, saves it, marks the turn so that memory extraction skips it, and sends one `connection_error` notice.
  - **In the chat,** the explanation is a line of its own (`TurnErrorLabel`), under the reply or in its place, with notifications on or off. It isn't saved. It comes back after a visit to another chat, until the chat goes on or Qube closes.
  - **Notifications:** with the window hidden, "The reply failed" and the reason replace "Reply ready".
  - **`generate()`** checks the status, never returns `None`, leaves out inline reasoning, and logs why it returns nothing. Deep Research logs the same kinds.
  - **No key and no address in the log:** the text of a 401 or 403 is never used, and addresses are cut from what a server says.
  - **The end of a stream:** `[DONE]` without a finish reason gives `Finish("")`. Every recording has both, so "may be incomplete" doesn't appear on whole replies.
  - **A reply that Qube cut itself,** at its time limit of 15 minutes, now says that it may be incomplete. One that it stopped for looping, or that the user stopped, says nothing, as before.
  - **Departures:** a 404 means `ModelMissing` only when the server's words say so; otherwise another program on the port would be blamed on the model. A 400 of no known kind is `Refused` and shows what the server said; `UnsupportedParam` comes with its retry (C10). `Timeout` names no seconds, as listing models and the reply wait for different times. `TlsUntrusted` and `PolicyBlocked` wait for the stages that make them possible. The missing choice of a model (C2a) uses the same line now.
  - **Titles** need nothing: a chat is titled from a saved question and its reply. A failed reply gives no title, and half a reply still comes with its question.
  - `tests/test_inference_errors.py`, 49 tests. Thirty-six pieces were broken once: three of them needed a stricter test, one line proved needless and went, and two change nothing, as something later covers them. The CV6, CV10, CV19, CV24 and CV32 markers are gone.
  - On screen (2026-12-25, the owner): the five steps passed.

**Brief (2026-12-25): C5b — history hygiene.** Size S.
- **Change and why:** fixes CV17 (CD19).
- **Touches:** new `core/inference/request_builder.py:normalize_roles`; called on `messages` just before the external payload is built (after 5876), and in `generate()` and the helper.
- **Leaves alone:** `core/prompt_renderers.py`, `_bound_session_history` and the saved chat. The built-in engine never sees it.
- **Depends on / unblocks:** C1a / C10.
- **Assumptions to check first:** the token budget can leave a reply as the oldest message (`fit_history_to_token_budget`); if so, that is a second way to break alternation, and the same function mends it.
- **Risks:**
  - the last user message is never dropped, even if it is empty;
  - two merged questions can get two answers. That is CD19's agreed trade-off;
  - with the flattened layout there is no system message, and the first message is still the user's.
- **Tests:** one, two and three failed turns; a leading reply; empty messages; each layout with custom instructions, a skill, sources and an attached document, checking that the current question stays last; line breaks kept; an already valid history returned unchanged. The CV17 marker goes.
- **Acceptance:** in strict mode the question after a failed turn succeeds, in new and existing chats; for chats without failures, requests are identical to before.

- **As built (2026-12-25):** `core/inference/request_builder.py` has `normalize_roles`. It runs on the finished message list of a chat turn, and on those of `generate()` and Deep Research. The built-in engine's path branches off before it.
  - **Both assumptions hold.** Every layout puts the current question, with all that Qube places around it, in the last message. The token budget already drops a leading reply; the function would mend it too.
  - **A chat without failures** sends the same messages as before, in every layout and with each kind of extra content.
  - **Departure:** a question sent again after a failure is asked once, not twice.
  - The saved chat is untouched, so chats with old failures work again too.
  - `tests/test_inference_request_builder.py`, 40 tests. It tries every chat of up to six messages, and one to three failed turns on a strict server. Thirteen pieces were broken once, and each break was caught. The CV17 marker is gone, and with it the last one.

**C6 — Prompt layout from the external model** (was C5).

- `_resolve_turn_prompt_layout()` and `_truth_diff_context()` branch on the engine mode (§5.11).
- **Acceptance:** with a Gemma GGUF selected for the internal engine and External active on a Llama model, the turn logs `layout=system_ok`, with a source based on the model id.

**Brief (2026-12-25): C6 — the external model decides its own layout.** Size S.
- **Change and why:** fixes CV7 and CV38 (§5.11).
- **Touches:** `_resolve_turn_prompt_layout` (729), `_truth_diff_context` (2068), and `instructions_stay_in_system` (5766), which on an external server follows the model's name through `is_harmony_model_name` (`core/harmony_protocol.py:67`).
- **Leaves alone:** the layout rules in `core/prompt_layout.py`, and the rest of `_harmony_model_active`, which drives output parsing for the built-in engine.
- **Depends on / unblocks:** C2a / C20.
- **Assumptions to check first:** the names servers use. `mistral:7b-instruct` gets the flattened layout but `mistral:7b`, the same model on Ollama, gets the standard one. Both work, since the server applies its own template; record it, and don't add rules without measuring.
- **Risks:** with no model chosen on LM Studio the name is empty, and the layout must then be the standard one, not the internal model's. For a user whose internal pick was a Mistral 7B, external prompts change; that is the fix. The internal layout override no longer applies to external turns.
- **Tests:** a Gemma or Mistral file picked for the internal engine with an external Llama; an empty name; gpt-oss names from LM Studio and Ollama with custom instructions. The trace shows the connection's label and model, not its URL.
- **Acceptance:** the turn logs `layout=system_ok` with a source based on the external model, and external gpt-oss keeps the instructions in the system message.

- **As built (2026-12-25):** three places in `workers/llm_worker.py`. `_resolve_turn_prompt_layout` goes by the connection's model on an external server, `instructions_stay_in_system` by its name through `is_harmony_model_name`, and the trace names the connection's label and model, not its URL.
  - The built-in engine's layout override no longer reaches an external turn. An empty name gives the standard layout.
  - `mistral:7b-instruct` gets the flattened layout and `mistral:7b` the standard one, as the brief expected. No rule was added.
  - `tests/test_external_prompt_layout.py`, 26 tests; 18 of them failed before the change.
  - Found on the way: CV48, which led to CD41 and C6b.
  - On screen (2026-12-25, the owner): the four steps for C5b and C6 passed.

**C6b — LM Studio's loaded model decides the layout** (CV48, CD41). Size S.

- **As built (2026-12-25):** `loaded_window` in `core/inference/discovery.py` is now `what_is_loaded`, which returns the window and the name of LM Studio's loaded chat model, from the same answer. `_external_model_name` in the worker takes the chosen model, else that name, for the layout, for the place of the user's instructions and for the trace.
  - With two chat models loaded, none, or no answer, the layout is the standard one, as in C6. So the first message, sent while LM Studio still has to load a model, gets the standard layout too.
  - The name is never sent with a request, and each turn still asks once.
  - `tests/test_external_prompt_layout.py` has 38 tests now; four of the new ones failed before the change. Twelve pieces were broken once: eleven breaks were caught, and the twelfth showed a needless condition, which went.
  - Not checked yet: with a real LM Studio and gpt-oss.

**C6c — Helper jobs follow the external model's layout** (CV52), and the line for CV53. Size S.

- **As built (2026-12-25):** `_helper_messages` in `workers/llm_worker.py` is used by both helper paths, `generate` and `_stream_helper_over_http`. For a model with the flattened layout, the system text leads the user's message, with an empty line between them. Every other model's request is unchanged.
  - With LM Studio's "Loaded model", each helper job asks which model is loaded, half a second at most. It doesn't use the name a chat turn was told: deep research can come before any chat, and it leaves that name alone, as a turn may be running.
  - `short_system` keeps the system message, as in chat.
  - CV53: a reply that stops after thinking, with no text, now says that the answer may be in the thinking above. A reply that thought up to its limit keeps its own words.
  - Help 1.0.54, CHANGELOG. 16 new tests in `tests/test_external_prompt_layout.py`; six failed before the change, and so did the one for the line. Four pieces were broken once, and all four breaks were caught.
  - Suite: 25,428 tests, only the two known `test_type_to_search` failures. Prompt check: 128 cases, 0 changed.
  - **Live, LM Studio with Mistral 7B:** six of six memory jobs and deep research work with the model named; two of two and deep research with "Loaded model", with no chat turn before.
  - **Limit:** a model that refuses system messages but whose name doesn't tell still fails, in chat and in helper jobs (CV52, C10).

**Phase 0 docs:**
- the help FAQ: CV13, the Model selector, provider persistence, and how reasoning models show their thinking;
- the CHANGELOG.
- **As built (2026-12-25):** each stage wrote its own help, so what was left was a section on models that think first, remembering the server, and the Think button on an external server (help 1.0.53, two search questions). The CHANGELOG has Phase 0's changes under Unreleased.

**Phase 0 gate (§7.8).** In three steps, each with the owner's OK:
1. Ollama with qwen3 0.6B (thinks first) and qwen2.5 0.5B: **passed 2026-12-25.**
2. Ollama with Mistral 7B, the strict-template model: **passed 2026-12-25.**
3. LM Studio with Mistral 7B and a thinking model (Nemotron 3 Nano 4B, in place of Phi-4 mini reasoning), without the graphics chip: **passed 2026-12-25,** after C6c.

**Step 1, as run (Ollama 0.20.2, processor only).** A relay between Qube's real worker and Ollama broke the chosen replies and recorded what the server sent.
- **A chat of 52 messages per model,** with a fault at every tenth: 429, a connection cut mid-reply, a server that is down, an error inside the stream, and a silence (with an 8 s limit in place of 180 s). All ten gave the expected error kind and message, and the next message always worked.
- **Reasoning:** no tags in what was shown, spoken, saved or sent back as history. On every reply without a fault, the answer and the reasoning matched what the server had sent (source numbers aside, which Qube removes when there are no sources).
- **Roles** alternated in every request.
- **Scenarios:** an attached file, a Library question, Stop (before the first word, while thinking, mid-answer), a restart mid-reply, a 500, a model that is gone, memory extraction and deep research (made-up sources, no web search) all passed.
- **Not a failure of Phase 0, but seen:**
  - deep research's planning call (180 tokens) went entirely on qwen3's thinking, so the simple plan was used (CV19, C11);
  - a pasted text far over the window is cut without a word (CV22, CV49).
- **The first piece came after** 0.94 s (p50) and 1.89 s (p95) on qwen2.5, 0.90 s and 1.55 s on qwen3, 47 messages each.
- **Limits:** the restarts were simulated by the relay. qwen2.5's memory extraction replies weren't JSON, so nothing could be stored from them.

**Step 2, as run (Ollama 0.20.2, Mistral 7B Instruct v0.3 Q4_K_M, processor only).** The same script, with a silence limit of 60 s for the injected stall, as this model needs up to 30 s for its first word.
- **The 52-message chat:** all five faults gave the expected kind and message, the next message always worked, and roles alternated in every request.
- **Scenarios:** all passed. All six memory extractions returned valid JSON, one fact each. Deep research planned three sub-questions with the model.
- **Stop before the first word** is immediate in Qube; Ollama itself reads the prompt to its end (CV50).
- **The first piece came after** 17.9 s (p50) and 28.8 s (p95), 47 messages. The wait grows with the prompt, about 3,000 characters in 18 s, so most of the prompt seems to be read anew each time: a case for C20.
- **Limit:** the format Ollama gives the imported file doesn't reject roles out of order, so the relay's check stands in for it. LM Studio may enforce the model's own template (step 3).

**Step 3, so far (LM Studio, Phi-4 mini reasoning Q4_K_M, window 4,096, processor only): not finished, not passed.**
- **Scenarios:** no fault of Qube's found. An overflow is an error on LM Studio, and Qube names it. Two of six memory extractions came back empty, as Phi spent all 1,000 tokens on thinking (CV19).
- **Stop before the first word:** LM Studio was idle about 4 s after the client left (compare CV50).
- **The chat stopped at message 31 of 52,** as the computer ran short of memory: another large job ran beside it, and LM Studio's prompt cache had grown.
  - 429 and a server that is down gave the right messages. The dropped connection wasn't tested: Phi gave no answer to break.
  - Six messages had no answer; four of them spent the whole limit on thinking. Qube said so each time (CV51), and the chat went on.
  - From message 18 Phi often wrote nonsense, once with a broken `<think s-` in the reply. **Cause not known.** Overflowing the window doesn't explain it: after 148 and after 1,623 tokens too many, sent without Qube, the next replies were good. The settings were the same on good and bad messages.
- **Nemotron's chat, below, had no such nonsense** over the same 52 questions, which points to Phi.

**Step 3, Mistral 7B Instruct v0.3 Q4_K_M, whose own template LM Studio enforces.**
- **The 52-message chat passed:** five faults, five right messages, no message refused, also right after a fault. First piece after 10.7 s (p50) and 14.8 s (p95).
- **Scenarios: the helper jobs fail** (CV52). The others passed.

**Step 3, Nemotron 3 Nano 4B Q4_K_M, thinking,** in Phi's place for the chat (agreed 2026-12-25).
- **The 52-message chat:** no reasoning in a reply, and the next message always went through. Four of the five faults gave the right message. The dropped connection didn't fire, as that message had no answer to break; it did pass in the scenarios, while thinking.
- **Five messages, and one in the scenarios, had their answer in the reasoning** (CV53).
- **Scenarios:** the rest passed; five of six memory extractions gave facts, and the sixth rightly none. First piece after 7.8 s (p50) and 9.6 s (p95).

**Step 3, repeated after C6c (2026-12-25).**
- **Mistral's helper jobs** work (C6c above).
- **Nemotron, connection cut in the middle of the answer, after its thinking:** two of two gave the right message, kept the part that had arrived, and answered the next question. These were short chats, not the long one.
- The script now keeps whole requests, and `replay.py` sends one again without Qube.

### Phase 1 — Any endpoint, reliably (C7–C14)

#### Phase 1 kick-off review (2026-12-26, code reference `aa91c63`)

**Result.** Phase 1 is still right, but its text predates Phase 0. Phase 0 already built the parser, the reader, the reasoning split, the errors, the built-in connections and part of the discovery. What is left is split into 23 small stages. Eleven findings are new (CV54–CV64), and nine decisions come from it (CD43–CD51, §4.1; agreed by the owner on 2026-12-26). **Not checked yet:** anything that needs the LAN test machine. Its address wasn't available to the session that wrote this, so what is said about vLLM, llama-server and LiteLLM comes from their source.

**What Phase 0 already did, and what is left:**

| Stage | Done in Phase 0 | Left | Changed by this review |
|---|---|---|---|
| C7 | `api_url` and `set_provider` are gone; `sse.py`, `stream_reader.py`, `errors.py`; Stop | `httpx`, the consumer, retries, usage | Five parts. Don't use `httpx`'s own line splitting or JSON (CV55). A turn keeps its server (CV54) |
| C8 | `InferenceConnection` with five fields, the store, the two keys | The user's own connections, sign-in | Two parts, with C9 between them |
| C9 | — | All | The Flatpak question falls away (Q10) |
| C10 | The window from Ollama and LM Studio (C2c, C2d); roles (C5b) | vLLM and llama-server, sampling, clamp, fallbacks, overflow | Five parts; the retry works on the finished messages (CV64) |
| C11 | Reasoning apart from the answer; the reason in the log | The switch, the retry, the allowance | One switch is tried first (CV60). It also learns without Test connection, which users of LM Studio and Ollama may never run |
| C12 | The Model row and its notices; the line in the chat | Editor, test, report, toolbar | Four parts |
| C13 | — | All | Locality and the HTTP rule come first (CV62); consent comes before the editor |
| C14 | Error kinds | All | After C7e, not beside C7a |

**Where requests leave Qube today** (every place, at `aa91c63`):

| Place | Library | Moves in |
|---|---|---|
| `core/inference/stream_reader.py:51`, the chat turn (called at `workers/llm_worker.py:6049`) | `requests` | C7a |
| `workers/llm_worker.py:2710`, `generate()` | `requests` | C7b |
| `workers/llm_worker.py:2889`, `_stream_helper_over_http` | `requests` | C7b |
| `workers/llm_worker.py:821`, the KV hint | `requests` | C7b |
| `core/inference/discovery.py:148` (`_ask`): `/models`, `/api/tags`, `/api/show`, `/api/ps`, `/api/v0/models`, `/api/generate`. Called by the worker (570, 714, 1336, 1352) and by `ui/views/settings/external_model_row.py:97` | `requests` | C7b |
| `core/conversation_replay.py:444`, `core/scenario_workflow.py:47` (developer tools) | `requests` | C7b |
| `core/inference/connections.py:79` (`choose_if_none`): only looks whether a local port is open | socket | Stays |

`tools/capture_inference_stream.py` keeps its own bare HTTP client on purpose: it records raw bytes.

**The findings Phase 1 fixes** still hold: CV1, CV4, CV8 (vLLM and llama-server), CV9, CV12, CV19–CV21, CV26, CV30, CV37 (the clamp). CV22 changed for new vLLM versions (CV59).

**Decided with this review** (§4.1):
- **CV49**, a long message is cut silently: CD45, stage C10e.
- **CV51**, the wrong advice: CD46, in C10b.
- **CV52**, a model that refuses a system message: CD47, in C10c.
- **CV53**, an answer that arrives as reasoning: CD48, in C11a and C11b.

**Questions:**

| Q | State |
|---|---|
| Q1 | **Answered.** `/api/ps` gives the running window (in use since C2c) and `/api/show` the model's maximum, `<family>.context_length` (live, 0.20.2). The OpenAI endpoint takes no context option (CV40) |
| Q2 | **Answered**, source and live (CV58). Left: one look at a llama-server with a smaller window than the model's maximum, before C10a |
| Q3, Q9, Q13 | Answered earlier for Ollama and LM Studio. llama-server refuses a prompt that is too long, with both numbers in the error (live): 400, `exceed_context_size_error`, `n_prompt_tokens`, `n_ctx`. It accepts any `max_tokens`. vLLM refuses too (source) |
| Q6 | **Answered from source** for vLLM, SGLang and TGI (CV59, CV61). llama-server live: `model` is optional and an unknown one is served all the same; every field was accepted. vLLM 0.36.0 live: a request without `model` is answered, an unknown one refused with 404; unknown fields are passed over. NIM can't be tested here; what Qube learns about each model has to do |
| Q8 | **Answered for Linux** (below); Windows and macOS stay with C15. C7a makes it harmless, as connections to this computer ignore proxy settings |
| Q10 | **Doesn't apply to Phase 1:** Qube ships no Flatpak (`faq/install-linux.md`). It stays open for C21 |
| Q11 | **Answered from source** for vLLM (`owned_by: "vllm"`, `max_model_len`), SGLang and llama-server; llama-server confirmed live (`owned_by: "llamacpp"`), and vLLM 0.36.0 too (`owned_by: "vllm"`, `max_model_len`) |
| Q12 | **Answered from source** for vLLM, llama-server and SGLang (CV60). Live, vLLM 0.36.0 takes `reasoning_effort` and unknown `chat_template_kwargs`, and refuses an unknown effort with 400. Whether the switch works needs a thinking model there (it ran Qwen2.5 1.5B), before C11a. On llama-server a thinking model would be needed to see the switch work |
| Q16 | **Partly answered from source** for LiteLLM (CV60). Live before C10c and C11a, see below. Azure API Management needs a real company endpoint and stays open |

- **The LAN run:** `../qube-scratch/inference/phase1_review/lan_probe.py` asks all of this in one short run per server. It prints neither the address nor the key, and was tried on the fake server.
- **If vLLM doesn't run:** nothing is blocked before C10a. The live checks of C10a and C11a then stay open for vLLM, and llama-server is the "real remote server" of the Phase 1 gate.
- **For Q16 the owner sets up, before C10c:** a LiteLLM proxy in front of vLLM on the same machine, with a key of its own and two routes to the same model, one as `hosted_vllm/<model>` and one as `openai/<model>`, and `drop_params` off. The two routes treat unknown fields differently.

**Measured for this review** (fake server, no model; the scripts are in the same scratch folder):

| | `requests` (today) | `httpx` 0.28.1 |
|---|---|---|
| First token, 3,000 pieces, median of 9 | 1.4 ms | 1.2 ms |
| Events a second | 74,000 | 60,000. Far above any model; the queue between the threads costs more |
| Creating a client | — | 58 ms with certificates, 0.4 ms without. So: once per connection, and no certificates for `http://` |
| Eight threads on one client | — | All complete |
| `HTTP_PROXY` set, a request to 127.0.0.1 | Goes to the proxy and fails | Direct with `trust_env=False` |
| The client is closed while a stream runs | — | The stream fails with `ReadError` |

**Order:** C7a, C7b, C7c, C7d, C7e, C13a, C8a, C9, C8b, C14, C10a, C10b, C10c, C10d, C10e, C11a, C11b, C13b, C12a, C12b, C12c, C12d, C13c, then the gate.

**What can run side by side** (they touch different files; each on a worktree of its own, only if the owner wants it):
- C13a with C7b–C7e, as `locality.py` stands alone.
- C9 with C8a, once the connection's id is fixed.
- C10e with anything: it needs no other stage.
- C14 with C10a, once C7e is done.
- C12a with C13b.

C7a–C7e and C10b–C10d all change the same part of `workers/llm_worker.py`: never side by side.

**Release blockers:** C9 and C13b, as before; also C13a (CV62). Until C12b, a remote connection can only be made by editing `settings.json`, and by then C13b refuses to send anything to it before consent.

**Interfaces fixed by this review:**

| Interface | Made in | Used by |
|---|---|---|
| `InferenceClient.stream_chat(conn, payload, *, timeouts) -> StreamReader`, whose `.events(cancelled)` and `.close()` stay as they are | C7a | C7c, C7e, C12a |
| `InferenceClient.complete(conn, payload, *, timeouts) -> Completion(text, finish)`, later also reasoning, usage and model, and `.get_json(conn, url, body, *, timeouts)` | C7b | C10a, C11a, C12a |
| `RequestFailed(failure: Failure, retry_after_s, body)`: the only exception callers see; no `httpx` type leaves `core/inference/` | C7a | All |
| `TurnStreamConsumer(callbacks, *, guards, time_limit_s).run(events, conn) -> TurnResult(text, raw_text, unspoken, reasoned, finish, failure, guard, tokens, first_text_at)`, later also usage; `.result` is what there is so far | C7c | C7e, C11b, C14 |
| Every client call takes `user_data: bool = True` | C13b | C12a |
| `locality.classify(host) -> Locality` (`THIS_COMPUTER`, `PRIVATE`, `INTERNET`, `UNKNOWN`); `check_url(url) -> Problem(kind, message, refused) or None` | C13a | C8a, C10b, C12b, C13b |
| `InferenceConnection` as in §5.2, without `tls`, `proxy`, `extra_headers`, `helper_model`, `managed` and `locality_label` (C15–C21 add them) | C8a | All |
| `ConnectionStore.all/find/add/update/remove`, `.capabilities(conn, model)`, `.learn(conn, model, **facts)` | C8a, C10a | C10–C12 |
| `secrets.resolve(id, env_var="") -> str`, `.store(id, key) -> keychain \| file`, `.forget(id)`, `.where(id)`, `.redact(text)`; `KeyProblem` | C9 | C8b, C12b, C12d |
| `telemetry.turn_record(...) -> dict`, `.remember(conn, record)`, `.summary(conn) -> dict`, `.log_helper(...)`; `RoutingDebugBuffer.merge_inference_into_latest(record, *, turn_id)` | C14 | C10c, C10d (their fields), C12a, C12d |
| `discovery.with_type(conn, store) -> conn`; `ConnectionStore.typed(conn)`, `.learn_type(conn, type)`; `Loaded(window, model, server_type)`; `connections.model_name(model)` | C10a | C10b–C12 |
| `ModelCapabilities` as in §5.3, plus `system_ok` (CD47) | C10a | C10–C12 |
| `RequestBuilder.build(conn, caps, messages, params, *, task)` | C10b | C10c, C10d, C11 |
| `turn_notice` kinds `message_shortened`, `prompt_cut` | C10e, C10d | C12c |

**Common to every brief below:**
- **Leaves alone:** the native engine's path and requests, the sidecar, `core/prompt_renderers.py`, saved chats. The 128 prompt goldens stay identical. Anything that would change for users of the built-in engine is named in the brief; only C10e does.
- **Regression checks:** the whole suite against the baseline (§12.9); `core/inference/` imports no Qt; each new check is seen to fail once with its piece broken. Tests that use the main window also run in one process, in CI's order.
- **Windows** needs about 2 s to refuse a closed port. Tests with a dead server allow for it.
- **Rollback:** revert the stage's commit, later stages first. Older builds ignore keys they don't know. Exceptions are named.

**C7 — Inference client and stream consumer** (was C6, plus CD16 and CD22).

- `client.py` and `transport.py` on `httpx` (§5.4):
  - one client per connection, shared across threads (CD9);
  - retries (CD10);
  - `include_usage` with a fallback.
- TLS stays `bundled` until C15.
- `stream_consumer.py` (§5.7). It replaces the inline main-stream loop. The repetition and degeneration guards, the TTS sentence queue, the TTFT/TPS metrics and the truncation notice move into it unchanged.
- Migrate every call site in the §5.4 table, including the developer tools, then delete `api_url` and `set_provider`.
- Move the tests that patch `workers.llm_worker.requests.post` (`tests/test_s62_synthesis_wait.py:416`, `:425`; `tests/test_s63_synthesis_reasoning.py:411`, `:432`) to the client or the fake server.
- **Acceptance:**
  - No `requests.post` is left in `workers/llm_worker.py`.
  - The consumer's unit tests run over the whole recorded-stream corpus.
  - LM Studio and Ollama behave as before in manual checks.
  - The full suite matches the `main` baseline.

**Brief (2026-12-26): C7a — the client, and the chat turn on it.** Size M.
- **Change and why:** CV4, CV24, Q8; CD9, CD16. One client per connection, shared by all threads, with its own certificates later on (C15). Behaviour stays the same; improvements come in C7d and C7e.
- **Touches:** new `core/inference/transport.py` (one `httpx.Client` per connection) and `client.py`; `stream_reader.py:26, 48–61`; `errors.py:44–67, 94, 127` (takes `httpx` responses); `workers/llm_worker.py:6049–6126`.
- **Leaves alone:** the other senders (C7b); certificates stay certifi's (C15).
- **Depends on / unblocks:** — / everything else.
- **Assumptions to check first:** done in this review (CV55, CV57 and the table above). Still to check: that PyInstaller collects `httpx`, `httpcore` and `h11` on the three systems (the release workflow's smoke tests).
- **Risks:**
  - Text with U+2028 would vanish with `iter_lines()`, and a lone surrogate would raise (CV55). Lines are split on bytes, and the body is `json.dumps(payload).encode()`, so it stays byte-identical to today's.
  - `httpx.InvalidURL` isn't an `HTTPError`; the client turns every failure into `RequestFailed`.
  - A client is replaced when its connection changes. The old one is closed only after its last stream has ended.
  - Redirects are no longer followed (CV57): the chat says where the server pointed, without the path.
- **Tests:** new `tests/test_inference_client.py` (threads, replaced client, proxy variables, U+2028, surrogate, redirect, every error kind). `test_inference_errors.py:191` and `test_user_instructions_turn.py:318–324` use `requests` types and change with it; what they check stays.
- **Acceptance:** the recorded and the fake streams give the same events as before; the bodies of the six kinds of request are byte-identical (compared as in C2a); first token and events a second are no worse than the table above; with `HTTP_PROXY` set, a local turn works.
- **As built (2026-12-26):** `core/inference/client.py` and `transport.py`; `StreamReader` now gets the function that sends, and knows nothing of HTTP. `lines()` in `sse.py` splits the bytes.
  - The raw requests of a chat, both helpers and the hint are byte-identical to `main`, header names included.
  - First token after 1.5 ms (`main`: 1.9 ms), 95,000 pieces a second (`main`: 134,000).
  - Departures:
    - Lines also end at a lone `\r`, as before (C4a).
    - Every connection closes after its reply until C7e; there are no remote ones yet.
    - `user_data` comes with the consent check that reads it, in C13b, and `retry_after_s` and the body of a refusal in C7e and C10c. Until then they would do nothing.
    - `http://` on this computer gets an empty certificate store that trusts no one, not a switched-off check.
    - `httpx`'s own log is off: it writes every address.
  - New error kind `Redirected` (§5.8).
  - 32 new tests; 16 breakages of the new code were each caught.
  - Suite: 25,471 JUnit tests, 2 known failures (`test_type_to_search`); 0 of 128 goldens changed.
  - Passed the owner's check on screen: a streamed reply and Stop with Ollama, and LM Studio switched off.
  - A small PyInstaller program with the client runs on Linux. Windows and macOS wait for a release build.

**Brief (2026-12-26): C7b — the other senders.** Size M.
- **Change and why:** one way out of Qube, so that sign-in, consent and retries can't be forgotten at one place. CV30.
- **Touches:** the other rows of the table of places above; `_wait_for_load` (1345) and the `except requests…` lines at 1334, 1354, 2723 and 2929; `external_model_row.py:98`.
- **Depends on / unblocks:** C7a / C8b, C13b.
- **Assumptions to check first:** the developer tools send `model: "local-model"` and `localhost`; both stay.
- **Risks:** the short waits of `what_is_loaded` (0.2 s and 0.3 s) must stay, or every turn starts later. `httpx` counts connecting, reading and waiting for the pool apart.
- **Tests:** `test_s62_synthesis_wait.py:416, 425` and `test_s63_synthesis_reasoning.py:411, 432` patch `requests.post`; they move to the fake server and keep their assertions. `test_inference_discovery.py:75–84` and `test_external_model_row.py:167` expect the new exception. A new test fails when a file outside `core/inference/` that is on the list sends a request by itself.
- **Acceptance:** no `requests` in `core/inference/` or in `workers/llm_worker.py`.
- **As built (2026-12-26):** `complete()` and `get_json()` in the client; every sender in the table uses it, the two developer tools included. `ModelNotChosen` is now a `RequestFailed`, so a caller catches one exception.
  - Every request is identical to `main` before C7: method, path and body, for the chat, both helpers, the hint, the lists, the windows and the load.
  - Asking for the window takes 0.7 ms (before: 0.9 ms), for ten Ollama models 8.3 ms (9.5 ms), measured without a model.
  - Two small improvements came with it. A cancelled Deep Research request leaves a silent server at once, not at its next piece. A model list that isn't JSON gives "sent a reply that can't be read" instead of "can't reach" (new kind `Unreadable`, §5.8).
  - A test reads the source of every file in the table: none may import a library that sends requests.
  - Two log lines name the kind of failure instead of `requests`' exception; two tests expect the new word. The tests that patched `requests` now ask the fake server and kept their checks. 8 breakages of the new code were each caught.
  - Suite: 25,493 JUnit tests, 2 known failures (`test_type_to_search`); 0 of 128 goldens changed.

**Brief (2026-12-26): C7c — the stream consumer.** Size M.
- **Change and why:** CV26, CD22. The loop at `workers/llm_worker.py:6001–6168` moves into `core/inference/stream_consumer.py`, without Qt and with its behaviour unchanged.
- **Leaves alone:** saving, citations and the routing record stay in the worker. No filter by the model's name (CD40; §5.7's first bullet is out of date). `_stream_helper_over_http` keeps its own small loop, as its progress phases differ.
- **Depends on / unblocks:** C7a / C7e, C11b, C14.
- **Assumptions to check first:** the order of the signals. `ExternalBench` records it (`Turn.log`), so record it before the move and compare.
- **Risks:** speech, the two guards, the 15-minute limit and `WasReasoning` all share state in today's loop. They move in one piece.
- **Tests:** new `tests/test_inference_stream_consumer.py` over all recordings, each guard, Stop, the time limit and the lone closing tag. The existing turn tests stay untouched: they are the proof.
- **Acceptance:** the same signals in the same order for every scripted stream; no changed expectation in any existing test.
- **As built (2026-12-26):** `core/inference/stream_consumer.py`, without Qt; the worker's part shrank by 80 lines. The worker makes the guards and hands them over, and keeps the notice about the length limit, speaking the last sentence, and everything after.
  - Every signal of the worker was recorded with its arguments before the move and after it: 56 streams (all recordings, each kind of reasoning, each way to end, both guards, Stop, the time limit), 3,142 signals. They are identical, and so are the saved chats, the state left behind and the log.
  - No existing test changed. New: `tests/test_inference_stream_consumer.py`. 15 breakages were each caught; two of them only by turn tests added here (the last sentence is spoken without a full stop; a reply that a guard ended isn't used for memory).
  - The consumer adds about 0.007 ms per piece.
  - Suite: 25,523 JUnit tests, the 2 known failures, and `test_transcript_wallpaper_async_build_applies_cache` once: it waits for a background build without a real wait. It passed alone (3 of 3) and when its whole part ran again. 0 of 128 goldens changed.

**Brief (2026-12-26): C7d — a turn keeps its server.** Size S.
- **Change and why:** CV54. The turn takes its connection when it starts and uses it for the window, the layout, the request and the errors. A server picked meanwhile gets the next turn, as C3 promised.
- **Touches:** `workers/llm_worker.py:711, 762, 1323, 2153, 5857, 6006, 6046`, `_configured_window` (517).
- **Depends on / unblocks:** C7a / C13b: consent for one server must never cover another.
- **Assumptions to check first:** `with_model` may still choose Ollama's only model during the turn; that isn't a change of server.
- **Risks:** a turn that stops early must let go of its server.
- **Tests:** a strict `xfail` first, from this review's `switch.py`; then a switch during the search, before the request and during the reply; the same for a helper job.
- **Acceptance:** in each case the whole turn goes to the server it began with, and the next one to the new server.
- **As built (2026-12-26):** a chat turn, a helper job and a whole Deep Research run each keep their server, with the window and the model it reported. It is held for the thread (`one_server` in `workers/llm_worker.py`), so the Settings page still sees the server chosen now, and a turn that stops early lets go of it.
  - Wider than CV54 said: a Deep Research run sent its search terms to the first server and the findings, with all sources, to the one picked meanwhile. A run and a chat on two servers also overwrote each other's window. Both are fixed.
  - Another model picked on the same server counts from the next turn on, too.
  - Eight tests failed first (`tests/test_external_server_switch.py`). Without a switch nothing changes: C7c's 3,142 signals and the raw requests are identical. 12 breakages were each caught.
  - `DeepResearchWorker.run` now calls `_run_job` for each request; its content only moved.
  - Suite: 25,535 JUnit tests, only the 2 known failures; 0 of 128 goldens changed.
  - Found on the way and not fixed here: CV67, a switch of the *engine* during a research run.

**Brief (2026-12-26): C7e — retries, usage and kept connections.** Size M.
- **Change and why:** CD9, CD10 and the usage part of §5.4; CV56; CD43 and CD51.
- **Touches:** `client.py`, `transport.py`, `sse.py:33` (`Usage` gains cached and reasoning tokens), the status line through `status_update`.
- **Rules:**
  - Retried only while nothing has arrived: a connection that fails, 429, 502, 503, 504. After 1 s and 2 s, or the server's `Retry-After` up to 20 s. A read timeout is never retried: the server is at work.
  - Not retried: a server on this computer that refuses the connection (CD43).
  - A remote connection stays open for 3 s without use, less than the 5 s after which vLLM closes it (CV56).
  - `stream_options.include_usage` is sent to every server. A 400 that names it is answered by sending again without, remembered until Qube closes (from C10a on, saved).
- **Depends on / unblocks:** C7a, C7c / C10c, C10d, C14.
- **Assumptions to check first:** LM Studio and Ollama accept `include_usage` (yes, C1b's captures and tests).
- **Risks:** Stop during a wait must end it within 0.25 s. A turn's time limit starts with the last try. The helper loop leaves at `Finish` (`llm_worker.py:2904`), before the usage arrives; it must read on, without waiting for a server that never closes.
- **Tests:** each status and each wait with a fake clock; `Retry-After` over 20 s; a kept connection that the server has closed; usage in the last chunk, in each chunk, and refused.
- **Acceptance:** 429 twice and then a reply gives a normal turn and three requests; a refused local server is reported as fast as today; 100 idle gaps around the server's limit give no error.
- **As built (2026-12-26):** as the rules say, in `client.py`, `transport.py` and `stream_reader.py`. The status line says "{label} is busy. Trying again in N s..." or "Can't reach {label}. …", then "Synthesizing..." again.
  - The chat, memory and Deep Research are tried again. Lists, windows and the cache hint are asked once: somebody waits for them, or nobody needs them.
  - Not tried again besides CD43: an untrusted certificate, and a connection that times out (CD53). The server's `Retry-After` can be a date; less than Qube's own wait counts as Qube's own.
  - A reply counts as ended 2 s after the server says so, or when its token counts are there (CV68). That is also how the helper loop reads on.
  - The counts are in `TurnResult.usage` and the helper's `progress["usage"]`, cached and reasoning tokens included. Nothing shows them yet: the speed stays an estimate until C14, as the server's count includes the reasoning.
  - `RequestFailed` got `again` and `retry_after_s`; the body of a refusal comes with C10c.
  - Requests: streams gain `stream_options` and nothing else; the rest is identical. Of C7c's 56 streams only the 429 behaves differently.
  - Idle gaps within 2 ms of a server's limit: 1 of 100 requests failed with equal limits, none with the shorter one. 24 breakages were each caught.
  - Suite: 25,590 JUnit tests, only the 2 known failures; 0 of 128 goldens changed.
  - Changed tests: the list of a request's fields (CD51), and three that used a single 503 to make a turn fail now use a 500. New: `tests/test_inference_retries.py`.

**C8 — Connection profiles** (was C7).

- The full `InferenceConnection` (§5.2), with `sampling_mode` and `learned.models`.
- `ConnectionStore`, and adding, editing and removing connections.
- `AuthSpec` types none, bearer and custom header. Keys are stored through C9.
- **Acceptance:**
  - A connection to the fake server with a bearer key streams a turn.
  - No key appears in `settings.json`.
  - Capabilities stored for one model don't apply to another on the same connection.

**Brief (2026-12-26): C8a — the user's own connections.** Size M.
- **Change and why:** CV1, CD7. No sign-in yet, no UI.
- **Touches:** `connections.py`; `core/app_settings.py:1175–1190`; `assets/config/settings.schema.json:8–16`; `core/settings_section_reset.py:21`; `llm_worker.py:6780–6789`.
- **Leaves alone:** the two built-ins and what is saved for them.
- **Depends on / unblocks:** C7b, C13a / C9, C8b, C10a.
- **Assumptions to check first:** the settings store keeps nested values of a record (`_RECORD_SETTINGS`, `settings_store.py:97`), as `learned.models` needs.
- **Risks:**
  - An address can hold a password (`https://name:password@…`) or a key (`?key=…`). Both are refused, or they would land in `settings.json`, in backups and in the log. The line at `llm_worker.py:6789` logs the whole address and becomes the label.
  - `/v1` is added when missing; an address that already has a path keeps it.
  - An entry that can't be read is skipped and kept, never deleted.
  - What Qube learned about a server goes when its address changes.
  - The status message shows a port, which a remote address may not have.
- **Tests:** round trip, each refused address, an unknown field, a damaged entry, two models on one connection, "Reset this page" (CD50), an older build's settings.
- **Acceptance:** a connection written to the settings streams a turn from the fake server; capabilities of one model don't apply to another.
- **As built (2026-12-26):** `ConnectionStore.all/find/add/update/remove/reset/capabilities/learn` and `clean_address` in `connections.py`.
  - **What was learned isn't a field of `InferenceConnection`,** as §5.2 had it, but only in the settings. A turn compares connections to know whether the window it read still counts (`llm_worker.py:570`), so each new fact would have made it a different server.
  - `learn` and `capabilities` take the connection, not its id. A turn that began before the user changed the address, or deleted the connection, can't leave facts about another server.
  - **Addresses:** `/v1` is added when there is no path, and a pasted `/chat/completions` is taken off. A name, a password, `?` and `#` are refused, and the message doesn't repeat the address.
  - `add` doesn't run `check_url`: it looks names up, which can take seconds on the UI thread. The client refuses `http://` on the internet anyway; the editor (C12b) shows the warning.
  - **Unreadable entries** are skipped and stay in the file. Until now the settings store dropped any entry that wasn't an object, and the next save deleted it.
  - A connection's own time limits are used by chat turns. `sampling_mode` and `context_tokens` are only kept so far: C10b and C10a use them.
  - **"Reset this page"** keeps the user's own connections as they are, with their models, and resets the two built-in ones (CD50).
  - The log names the connection by its label, no longer by its address. When the chosen one can't be used, LM Studio is, and the log says so.
  - The menu in Settings still lists the two built-in ones (C12c). Someone who writes a connection into `settings.json` by hand can use it already, and isn't asked for consent until C13b, so this must not be released before C13b.
  - Tests: `tests/test_inference_own_connections.py`; 34 breakages were each caught. Suite: 25,730 JUnit tests, only the 2 known failures; 0 of 128 goldens changed. For LM Studio and Ollama the raw requests and all signals of C7c's 56 streams are identical.

**Brief (2026-12-26): C8b — signing in.** Size S.
- **Change and why:** CV4. `AuthSpec` with `none`, `bearer` and `header`, and a key from an environment variable, the keychain or the file (C9). One place adds the header: the client.
- **Touches:** `connections.py`, `transport.py`, `errors.py` (401 and 403 keep saying nothing of the server's text).
- **Depends on / unblocks:** C8a, C9 / C12.
- **Assumptions to check first:** llama-server wants the key for everything except its health pages, `/props` and `/v1/models` included (source, CV58).
- **Risks:** a header's name typed by the user must not replace `Host` or `Content-Length`; a key with a line break is refused. A missing key is said before anything is sent.
- **Tests:** each kind; the fake server records what it got; the header is on every kind of request, discovery too; `Authorization` never goes to another host.
- **Acceptance:** a turn, a memory job, deep research and the model list work on a fake server that asks for a key; `settings.json` holds none.
- **As built (2026-12-26):** `AuthSpec(type, header, env_var)` in `connections.py`; `client.py` adds the header to every request, in one place.
  - **The key goes to the connection's own server only:** the scheme, host and port of each request are compared, and redirects aren't followed. An `http://` address on the internet is refused before the key is even fetched.
  - **A missing key** is its own kind of failure, `NoKey`. Nothing is sent, not even a connection is opened. C12b adds to the message where a key is entered.
  - **A locked keychain** (new in this stage; the brief didn't have it): the key is first needed on the turn's thread, so Stop would have waited with it for up to 30 s. That wait now has its own thread, as the wait for Ollama's load had; both use `_unless`. A turn, a helper job or a research run asks the user once: after a dismissed prompt it fails without asking again.
  - **A header's name** may not be one that the request itself needs (`Host`, `Content-Length` and others). A variable's name must look like one, so that a key pasted there by mistake isn't saved.
  - **A server that repeats the key** in an error: it is taken out before the text is shown or logged.
  - A sign-in this version doesn't know, such as a later `token_command`, stays in the settings; until then nothing is signed.
  - A connection that stops signing in keeps its stored key. C12b decides when to forget it.
  - Tests: `tests/test_inference_sign_in.py`; 24 breakages were each caught. Suite: 25,805 JUnit tests, the 2 known failures, and one test whose stand-in for the client lacked the new `sign_in`; it passes with it. 0 of 128 goldens changed. For LM Studio and Ollama the raw requests and all signals of C7c's 56 streams are identical. Not tried yet: a real server with a key (the LAN machine).

**C9 — Secrets** (was C10).

- `secrets.py` (CD4, CD6) and the `keyring` dependency (CD16).
- The fallback file is kept out of `core/state_backup`.
- Keys are redacted in logs and traces.
- **Acceptance:**
  - Keys round-trip through a fake keyring backend.
  - The fallback file has mode 0600.
  - A backup taken with a stored key contains no key.
  - A grep of the logs after a session with a key finds no key.

**Brief (2026-12-26): C9 — Secrets.** Size M.
- **Change and why:** CD4, CD6, CD16.
- **Touches:** new `core/inference/secrets.py`; `requirements.txt` and `uv.lock` (`keyring`, and with it `SecretStorage`, `jeepney`, `pywin32-ctypes` and three small `jaraco` packages); `core/state_backup/paths.py:14` (`secrets` joins the excluded folders); `core/turn_diagnostics_bundle.py:37` (its patterns miss custom headers).
- **Leaves alone:** the knowledge sources' keys. They stay where they are, and `QUBE_KNOWLEDGE_USE_KEYRING` keeps its meaning.
- **Depends on / unblocks:** a connection's id (C8a) / C8b.
- **Assumptions to check first:** backups only take listed files, so the new file is out already (code); PyInstaller 6.22.2 brings a hook for `keyring` (seen); a packaged build on each system finds its keychain. The last needs a release build: ask.
- **Risks:**
  - A locked keychain can ask the user and block. It is never read on the UI thread, a turn waits at most 30 s, and the value is kept in memory for the session.
  - Windows takes about 1,280 characters per entry [docs]; a longer key goes to the file, and Settings says so.
  - On Linux without a keychain service, `keyring` raises, and the file is used.
  - `keyring` marks Windows entries as roaming with the user's profile; Qube asks for this computer only.
  - Mode 0600 means nothing on Windows, where the user's folder is protected by its own rights.
  - A failed write must never look like a stored key.
- **Tests:** a fake keychain that works, refuses, is locked and is missing; the file's mode (on Linux and macOS); a backup and a diagnostics bundle after storing a key; the log of a whole session searched for the key.
- **Acceptance:** the plan's four points.
- **Rollback:** a key in the keychain stays there. The commit's note says how to remove it.
- **As built (2026-12-26):** `core/inference/secrets.py`. Nothing in the app uses it yet: C8b sends the keys, C12b takes them from the user.
  - **Interface:** `resolve(id, env_var="")`, `store(id, key)`, `where(id)`, `forget(id)`, `redact(text)`, and one exception, `KeyProblem`, whose text is for the user. They take the connection's id, not the connection.
  - **The file also says where each key is,** without the key when it is in the keychain. So Settings can show it without asking the keychain, and a connection without a key never makes it ask. When the file is lost, as after restoring a backup, the key is found in the keychain again.
  - **A stored key is read back** before it counts as stored; if it isn't there, it goes to the file. A failed write raises.
  - **A locked keychain:** 30 s at most, one prompt at a time, and an answer that comes too late serves the next turn. A key in the file is always newer than a late answer.
  - **A damaged file** is put aside as `inference.damaged`, not overwritten.
  - **Deleting a connection deletes its key,** and so may take as long as the keychain: not on the UI thread (C12b).
  - **Diagnostics bundles** lose every key that was used or stored in the session, whatever the header's name, and now also `"api-key": "…"`, `Authorization: Basic …` and keys with `+`, `/`, `~` or `=`.
  - **Packages:** `keyring` 25.7.0 also needs `more-itertools`. `pip-audit` knows of no problem with any of them. `uv.lock` holds no packages, so it didn't change. A source checkout that isn't updated goes on without a keychain and uses the file.
  - **Checked for real:** Linux, with a GNOME keychain of its own, apart from the user's. **Still open:** Windows, macOS and the packaged builds, which need a release build or those computers.
  - Tests never ask the developer's keychain (`tests/conftest.py`). 34 breakages were each caught. Suite: 25,763 JUnit tests, only the 2 known failures; 0 of 128 goldens changed.

**C10 — Capabilities, sampling and context** (was C9, plus CD20, CD21 and CD23, and the usage part of the old C15).

- **Server types and detection.** All the §5.3 server types; detection from `/v1/models` first.
- **Capabilities.** `ModelCapabilities` per (connection, model). Test connection steps 7–8 fill them.
- **Request building.**
  - Sampling policy (§5.5), with no `repetition_penalty` mapping.
  - Token parameter.
  - Context clamp.
- **Context.**
  - Context discovery, and `_active_context_window()` as in §5.9.
  - The overflow retry, silent-truncation detection and `chars_per_token` calibration.
- **Fallbacks.** Fallback self-heal (CD11).
- **Local-only extras.** `cache_prompt` and the KV hint decided by server type and locality (CV12).
- **Acceptance:**
  - Contract tests on the fake server:
    - under `model_defaults`, chat sends no sampling fields and helpers send only the task temperature;
    - under `qube_settings`, the accepted parameters are sent;
    - `repetition_penalty` is never sent;
    - a 400 with `param: top_k` self-heals once and is remembered per model;
    - a 400 for an unsupported temperature value self-heals;
    - `max_tokens` is clamped to the discovered context;
    - an overflow 400 naming 8,192 is learned, re-fitted and retried once, and the retry succeeds;
    - an under-reported `usage` triggers the truncation notice once and stores the limit.
  - History fitting uses the discovered context.

**Brief (2026-12-26): C10a — what a server is and can do.** Size M.
- **Change and why:** CV8, CV58, CV59; CD23. `ModelCapabilities` for each connection and model, and the window from vLLM, SGLang and llama-server.
- **Touches:** `capabilities.py`; `discovery.py:85` (`what_is_loaded`); `connections.py` (`learned`); the FAQ's part on the window.
- **How a server is told apart:** `max_model_len` means vLLM or SGLang; `owned_by: "llamacpp"` means llama-server; `/api/version` and `/api/v0/models` are asked only on this computer or a private network. Anything else is `openai`.
- **Depends on / unblocks:** C8b / C10b–C12.
- **Assumptions to check first:** the LAN run for Q2, Q6 and Q11. Older llama-server builds have no `meta.n_ctx`: then `/props`, never `n_ctx_train`.
- **Risks:** a window that changes when the server is restarted with other settings: it is read each turn, as today, and only what can't be read is saved. TGI gets no code of its own (CV61).
- **Tests:** the lists recorded from the LAN servers, old and new llama-server, a gateway, garbage; nothing vendor-specific is asked of an internet host.
- **Acceptance:** with 16,384 reported by each of the two LAN servers and a Context limit of 32,000, history and sources are fitted to 16,384.
- **As built (2026-12-26);** checked on a real vLLM 0.36.0 the same day: `auto` became `vllm`, and its window of 32,768 was read:
  - **The type** of a connection left on `auto` is found before its first request, from the list of models: `owned_by: "llamacpp"`; `owned_by` `vllm` or `sglang`, or a `max_model_len`. Only when the list says nothing, and only on this computer or a private network, `/api/version`, `/props` and `/api/v0/models` are tried. Anything else is `openai`, a server without a list (404) too.
  - It is kept in `learned.server_type`; the user's own choice stays `auto`. A server that can't be asked is asked again. Another server at the same address is noticed by the next turn's answer. `openai` is the exception: nothing is asked of it again, so it stays until the address changes.
  - **The window** is read each turn from the list, in the same request as the loaded model's name; from an older llama-server's `/props`. An adapter's row has none: then the only window in the list counts.
  - **What bounds the prompt** is the smallest of the Context limit, the reported window and the connection's own `context_tokens`. §5.9 would let the server's window raise the limit; that waits for C12's control, so that nothing grows unasked.
  - **How long a turn waits for it:** 0.5 s on this computer, as before, and up to 2 s elsewhere (CD54). Stop works meanwhile.
  - `vllm` and `openai` servers get a model's name with every request. The only one there is is chosen and saved, as for Ollama; with more, the chat asks the user to choose.
  - **A model named by its file's path** (CV66) is shown, logged and used for the layout by its file's name; the request keeps the whole. Two that would look the same are shown whole.
  - `ModelCapabilities` stays the plain facts of `ConnectionStore.learn`: C10b to C11a add theirs when they need them.
  - Tests: `tests/test_inference_server_types.py`; 34 breakages were each caught. Suite: 25,898 JUnit tests, the 2 known failures. 0 of 128 goldens changed. For LM Studio and Ollama the raw requests and all signals of C7c's 56 streams are identical.

**Brief (2026-12-26): C10b — sampling, and a reply that fits.** Size M.
- **Change and why:** CV9, CV12, CV21, CV37 (the clamp), CV51; CD20, CD21, CD46.
- **Touches:** `request_builder.py`; `llm_worker.py:693, 808–816, 2698, 2874, 5993, 6191`; `capabilities.py:28–40`; `errors.py:82`; the hint beside the sampling controls in Settings.
- **Rules:** as §5.5. The reply's limit is clamped to the window that the *server* reports; today it follows the setting. The reasoning notice names what really bounded the reply: the setting, Qube's lower limit for this kind of question, or the window.
- **Leaves alone:** requests to LM Studio and Ollama, except that `max_tokens` shrinks when the reply can't fit.
- **Depends on / unblocks:** C10a, C13a / C10c, C10d, C11.
- **Assumptions to check first:** on the LAN machine, that vLLM uses the model's own sampling when none is sent.
- **Risks:** estimates can be too low for tables and code, which take about 2.5 characters a token (CV49). C10d's calibration and the overflow retry cover the rest.
- **Tests:** the exact keys for each mode, job and server type; `repetition_penalty` never; the clamp at 4,096, 8,192 and 16,384; each of the three bounds in the notice.
- **Acceptance:** the plan's first three contract tests and the clamp; with the default settings, LM Studio's bodies stay identical while the reply fits.
- **As built (2026-12-26);** checked on a real vLLM 0.36.0 the same day. With no sampling sent it uses the model's own: 100 one-word answers held 31 and 26 different words in two runs, against 29 and 27 with Qwen's published sampling, and 92 and 86 with neutral values:
  - `request_builder.chat_request(...)` makes the body of every chat turn and helper job. The cache hint keeps its own small one.
  - **Sampling:** `ServerCapabilities.sampling` names what each type takes. A connection on `auto` follows the model's own sampling, except on this computer; a private network counts as elsewhere (CD20). Helper jobs send their own temperature in both modes and nothing else, as before; §5.5's table would add Qube's sampling to them on this computer, which would change LM Studio's requests.
  - Ollama keeps getting all six fields, as before: it passes over those it doesn't know.
  - **A reply that fits:** `max_tokens` shrinks to what the window leaves beside the prompt, down to 256. The window is the smaller of the reported one and the connection's own `context_tokens`; with neither nothing changes. It holds for helper jobs, too. Messages that leave a request which still doesn't fit come with C10d (CD49).
  - **The advice when a reply was all thinking** (CD46): "raise Max reply tokens" only when that setting was the limit. In a chat where Qube itself keeps replies shorter (`max_tokens_cap`: long chats and follow-ups, not brief questions as CV51 says), it suggests a new chat; otherwise it names the window.
  - **Settings:** a line under Temperature says when the chosen server uses the model's own settings. Nobody sees it before C12 brings connections of the user's own.
  - The routing record's `sampling_mode` is now what was used, never `auto`.
  - Tests: `tests/test_inference_sampling.py`; 28 breakages were each caught. Suite: 25,925 JUnit tests, the 2 known failures. 0 of 128 goldens changed. For LM Studio the raw requests and all signals of C7c's 56 streams are identical.

**Brief (2026-12-26): C10c — when a server refuses a field, or the system message.** Size M.
- **Change and why:** CD11, CV52, CD47.
- **Rules:** a refusal is a 400, or a 422 or 500 whose words name a field that Qube sent. One retry for each cause and turn, before the first token, at most two in all; the result is saved for that connection and model. A server that says "Only user and assistant roles are supported!" or "System role not supported" gets the system text at the head of the user's message, as C6c does by name.
- **Touches:** `client.py`, `request_builder.py`, `llm_worker.py:564` (`_helper_messages`).
- **Depends on / unblocks:** C10b, C7e / C11a, C12a.
- **Assumptions to check first:** the words llama-server and vLLM use for Mistral's template (LAN), and LiteLLM's refusal (Q16).
- **Risks:** a wrong match would drop something useful for good. Only fields Qube sent can be dropped, never `messages` or `model`, and Test connection learns anew.
- **Tests:** a refused field by `param`, by code and by words only; a refused value; two causes in one turn; the template, in chat and in both kinds of helper job; a 400 for another reason is shown at once; a 500 that names a field Qube sent counts as a refusal (LiteLLM, CV60).
- **Acceptance:** the plan's two self-heal tests; Mistral under a name that doesn't tell works from the first message on.

- **Checked first (2026-12-26, live):** LiteLLM 1.114.1 in front of vLLM 0.36.0, routes `hosted_vllm/…` and `openai/…`, `drop_params: false`. Q16 is answered for LiteLLM; the results are in CV75.
- **As built (2026-12-26):** `core/inference/refusals.py`: `lesson` reads a refusal, `adapt` changes the request. Both are used in one place, `InferenceClient._reply`, so chat turns, both kinds of helper job and the answer without thinking get them.
  - **What can be left out:** the sampling fields, `cache_prompt`, and `max_tokens`, which becomes `max_completion_tokens`. The switches for thinking keep their own way (C11a).
  - **A field or only its value.** A field the server doesn't know is left out from then on. When it refuses the value, only that value is: a user who tries a temperature of 1.5 once doesn't lose the setting for good.
  - `max_tokens` with too high a value isn't changed: the user is told.
  - **Kept only once it worked,** after the server accepted the changed request, per connection and model: `refused` and `no_system`. Without a model's name nothing is kept, and each request costs one refusal.
  - **The system message:** the first time, its text goes to the head of the last question. From the next turn on, Qube's own layout for such models is used (`_layout_on_server`), as for a name that tells.
  - The user sees no line about it. The turn's record has `UnsupportedParam` among its `retries`. A refusal that stays keeps its kind, `Refused` or `ServerError`.
- **Not checked live:** Mistral on vLLM or LM Studio with a name that doesn't tell. The words in the tests are LM Studio's, recorded on 2026-12-25 (CV52).
- **Checked:** `tests/test_inference_refusals.py`, 53 tests; 32 breakages, all caught (three only after tests were made stricter). Live, both routes: a `top_p` and a job's temperature that vLLM refuses, then a normal reply and no second refusal. Suite: 26,163 JUnit tests, the 2 known failures. Requests to a server that refuses nothing, the signals of 56 streams and the built-in engine's prompts are unchanged.

**Brief (2026-12-26): C10d — too long for the server.** Size M.
- **Change and why:** CV22, CV42, CV64; CD21, CD49.
- **Rules:**
  - The limit is read from the server's words or fields: `n_ctx` (llama-server and LM Studio), "maximum context length is N" (vLLM, OpenAI).
  - The oldest messages leave the finished request until it fits, then it is sent once more. If the question with its sources doesn't fit by itself, the chat says so.
  - The next turn fits everything to the learned window from the start.
  - The warning for a prompt that was cut silently is as in §5.9.
- **Touches:** `client.py`, `request_builder.py`, `retrieval_budget.py` (a counter with the calibrated value, for external turns only), `llm_worker.py:537`.
- **Depends on / unblocks:** C10b, C7e, C14 / C12.
- **Assumptions to check first:** §5.9's floor of 3.0 characters a token. The first LAN run shows that it is wrong (CV65): 0.9 to 2.5 for most kinds of text, on Mistral's tokenizer. After the same run with Qwen's, the owner gets a proposal.
  **Checked on 2026-12-26** with 28 kinds of text on Qwen2.5: CV71, CV72. The proposal became CD55.
- **Risks:** one average for each model can't fit prose and tables alike. The estimate should therefore only get more careful than 4.0, never less; §5.9 lets it go both ways.
- **Tests:** the plan's last three contract tests; an overflow with no number in it; a second overflow; Ollama's cut prompt; messages stay in turns after the oldest are dropped.
- **Acceptance:** the plan's points; no turn needs a second search.
- **As built (2026-12-26):**
  - **Counting (CD55):** `core/inference/token_count.py`, `TokenEstimate(ratio)`. It is the counter of every external turn, helper job and Deep Research synthesis, and of the clamp from C10b. The built-in engine doesn't use it. `estimate_tokens` stays as it was, for the built-in engine without a loaded model.
  - **What is learned** is kept for each connection and model: `context_tokens` from a refusal that names the window, `token_ratio` from the server's counts. The ratio goes up at once and comes down by a fifth of the difference each turn. A window that the server reports goes before a learned one, for a model can be loaded again with more.
  - **One more try:** `_after_overflow` in the worker, `without_oldest` in `request_builder.py`. Whole exchanges leave, the oldest first, until a quarter of the window is free for the reply. Without a known window, half of the prompt leaves. Nothing is sent again when nothing would change, nor after the first words of a reply. The numbers are read from the words of vLLM, OpenAI, llama-server and LM Studio, and of Anthropic's models behind a gateway.
  - **A question that doesn't fit by itself** gets its own message in the chat.
  - **A prompt cut without a word:** a note under the question, in C10e's place, once for each model. The suspected window is used until Qube closes and isn't saved, which differs from §5.9: a false alarm would shrink every later prompt for good. No alarm when the server reports a window with far more room.
  - The routing record has two new fields, `messages_dropped` and `prompt_cut`.
  - Helper jobs aren't sent again after an overflow: they have no earlier messages that could leave.
  - **For C12:** a learned window should be visible and removable. A gateway that reports none and later gets a larger model would otherwise keep the small one.
  - **Live on vLLM 0.36.0:** a chat of figures fits at the first try (estimate 27,593, real 27,510; 32,768 is the window). With the window hidden, one refusal, 16 messages left out, an answer after 2.2 s, and the next turn fits at once.
  - Tests: `tests/test_inference_overflow.py`; 41 breakages were each caught. 0 of 128 goldens changed; for LM Studio the raw requests of short chats and the signals of the 56 streams are identical. Suite: 26,000 JUnit tests, the 2 known failures. An earlier run had a third, `test_transcript_wallpaper_async_build_applies_cache`, which doesn't belong to this stage: it gives a background thread 30 turns of the event loop and no time; on a busy computer it fails in 6 of 14 runs on `9ae1d5b` too.

**Brief (2026-12-26): C10e — a message that is too long says so.** Size S. **Affects the built-in engine too** (CD45).
- **Change and why:** CV49. The prompt doesn't change; the user is told.
- **Touches:** `llm_worker.py:2001–2032`, a `turn_notice` of kind `message_shortened`, `main.py:846`, a line in the chat like the one for errors.
- **Words:** "Only the first 14,000 of this message's 63,389 characters were used. Attach the text as a document to work on all of it."
- **Depends on / unblocks:** — / C19, which decides on the limit itself.
- **Assumptions to check first:** an attached document of that size goes in whole for a task on all of it, when the window has room (U25). When it doesn't, the existing notice names the share.
- **Risks:** the line is only for the current question, not for older long messages, or it would come back each turn.
- **Tests:** both engines; 13,999, 14,000 and 14,001 characters; an older long message; notifications off; the prompts are unchanged.
- **Acceptance:** 0 of 128 goldens change; the line shows on both engines, in both themes.
- **As built (2026-12-26):**
  - The turn compares the saved question with the limit before the history is shortened, and sends a `turn_notice` of kind `message_shortened` with the message's id.
  - The line stands under the message it is about, above the reply. It is kept by message id until Qube closes, so it is there again after a visit to another chat, and no later turn repeats it. It isn't a notification, so the notification settings don't matter.
  - **The number is 13,959, not 14,000:** the mark that closes a shortened message takes the last 41 characters.
  - **Seen on vLLM, for C19:** the start of a message is kept, so a question at the end of a long pasted text is lost. The line shows that, but doesn't mend it.
  - Tests: `tests/test_long_message_note.py`; 15 breakages were each caught. 0 of 128 goldens changed; the requests to LM Studio are identical. Suite: 25,942 JUnit tests, the 2 known failures.

**C11 — Reasoning models: helper jobs and budgets** (CD18 Phase 1).

- The reasoning probe (Test connection step 9).
- The helper-job switch, and the retry once on `EmptyAnswer` after reasoning.
- The reasoning allowance for chat (§5.10).
- `empty_after_reasoning` logging.
- **Acceptance:**
  - Against a fake reasoning model that uses its whole budget unless the switch is sent, deep research decomposition and memory extraction return non-empty results.
  - A chat turn that runs out shows the `EmptyAnswer` notice, and the next turn works.
  - The CV19 `xfail` marker is removed.

**Brief (2026-12-26): C11a — helper jobs without thinking.** Size M.
- **Change and why:** CV19, CV60; CD18, and CD48 for helper jobs.
- **Rules:**
  - When a helper job ends with nothing but thinking, it is sent once more with `reasoning_effort: "none"`; if that is refused or changes nothing, with `chat_template_kwargs: {"enable_thinking": false}`. What works is saved for that model and sent from then on. No test run is needed first.
  - Where neither works, once more with twice the limit.
  - With the switch known to work, text that arrives as reasoning in a reply that ended by itself is the answer: nobody asked for thinking (CD48).
- **Touches:** `client.py`, `request_builder.py`, `llm_worker.py:2663, 2861`.
- **Leaves alone:** Deep Research's report keeps its thinking until C17.
- **Depends on / unblocks:** C10c / C12a, C17.
- **Assumptions to check first:** the LAN run for Q12, with the counts for CV53; LiteLLM (Q16).
- **Risks:** `reasoning_effort` is refused by OpenAI's models that don't reason. It is sent only after thinking was seen.
- **Tests:** a fake reasoning model that honours the first switch, the second, neither, or refuses one; the CV19 case of 180 tokens; a model that doesn't reason gets no new field.
- **Acceptance:** the plan's first point; against qwen3 0.6B on Ollama and Qwen3-8B on vLLM, 20 of 20 plannings and 20 of 20 memory jobs give text (each live run after the owner's OK).

- **As built (2026-12-26):** `core/inference/thinking.py` (`ask`, the two switches), used by both helper calls in `workers/llm_worker.py`. As briefed, with these details:
  - Nothing new is sent before a reply was seen that was all thinking, in a field of its own or between tags.
  - A switch that works is saved for that connection and model (`thinking_off`). It is forgotten when the server refuses it and then takes the same request without it, not when the server fails altogether.
  - **CD56, a departure from the brief:** which kinds of job go without thinking is saved beside the switch (`jobs_without_thinking`). A kind is added when its first try was cut at its limit while thinking; a reply that ended by itself (CV53) doesn't count, nor does the report's.
  - That neither switch works is remembered until Qube closes: the server's next version may know one. Until then those kinds of job go out with twice the limit at once.
  - A refusal is a 400 or a 500, because LiteLLM answers with a 500 (CV60). A refused key or a server that can't be reached ends the job as before.
  - A reply that still thinks but also brings an answer is taken, and its switch isn't saved.
  - Reasoning taken as the answer (CD48): only with a switch known from an earlier job, only from the field for reasoning, and only when the reply ended by itself.
  - **Deep Research's report** goes out without a switch first, also where one is known, and thinks as before. Only if nothing else came is it sent again. The wait counts another try as a new reading of the prompt, not as a stall, and Stop prevents it.
  - The log line has `tries` and `thinking_off`.
  - **Cost:** up to four requests for one job, once for each model and run of Qube, each with the usual limit of 120 s.
  - **Not here:** `reasoning_effort: "low"`, §5.10's third switch. Such models get twice the limit.
- **Changed tests:** the stand-in workers of S62 and S63 got the new method; what they check is the same. The C5 `xfail` for CV19 was gone already.
- **Checked:** `tests/test_inference_thinking.py`, 36 tests; 33 breakages, all caught (one only after its test waited for the job's thread). Requests to a model that doesn't think and the signals of 56 streams are identical to `9fe56bc`'s. vLLM 0.36.0 with Qwen2.5 1.5B takes both switches. Suite: 26,037 JUnit tests, the 2 known failures. The built-in engine's prompts are unchanged (0 of 128).
- **Live, Ollama 0.20.2 with qwen3 0.6B:** plannings with text 3 of 20 and 1 of 20 before (two runs), 20 of 20 now. With CD56 a memory job's request is the same, byte for byte, as before C11a, also after a planning has taught Qube the switch; facts in 10 of 20 before and 6 of 20 now are the model's own chance (p = 0.33).
- **Live, vLLM 0.36.0 with Qwen3.5 4B (window 32,768):** plannings with text 0 of 6 before, 20 of 20 now; memory jobs with facts 0 of 6 before, 20 of 20 now, 3.6 s each instead of 12.2. After the first job of each kind one request is enough. Both switches work there. Without one, a one-sentence question was still being thought about after 3,000 tokens: for C11b.
- **Still open:** LiteLLM (Q16).

**Brief (2026-12-26): C11b — room to think in chat, and answers inside the thinking.** Size S.
- **Change and why:** CV20, CV51; CD18, CD48. A model that was seen to reason gets 4,096 more tokens, within the window.
- **Measure first for CV53:** at least 100 replies each from two servers and two models, counting how often a reply holds only reasoning, and whether that is an answer or thinking. From the gate's runs: with Nemotron 6 of 6 were whole answers, with Phi 2 of 2 were thinking (CV63). So "it ended by itself" is not enough to call it the answer.
- **Touches:** `request_builder.py`, `stream_consumer.py`, `errors.py:85`.
- **Depends on / unblocks:** C11a, C7c / the gate.
- **Assumptions to check first:** the first reply of a new model comes before Qube knows that it reasons, so it goes without the extra room.
- **Risks:** on a small window the allowance takes nothing from the prompt, only from what is left.
- **Tests:** the allowance at 4,096, 8,192 and 16,384; the first and the second reply; a turn that runs out, and the one after it.
- **Acceptance:** the plan's second point; the numbers for CV53 are in §13, with a proposal. Showing reasoning as the answer is a decision of its own.

- **Measured first (2026-12-26):** 100 made-up questions of ten kinds, as Qube sends them.
  - **Qwen3.5 4B, vLLM 0.36.0,** window 32,768, with room for 8,192 more tokens. Half of the replies needed over 3,000 tokens of thinking, also for one word or a greeting. At today's limit 66 of 100 would have got at least the start of an answer; with 1,024 more 81, with 2,048 86, **with 4,096 92**, with 6,144 93, with 8,192 94. The other 6 went round in circles: 59 % of their eight-word runs were repeats, against 2 to 5 % elsewhere.
  - **qwen3 0.6B, Ollama,** window 4,096: 100 of 100 answered within today's limit, with at most 1,367 tokens of thinking.
  - **CV53:** in none of the 200 replies was the answer in the thinking. The 6 replies with only thinking were all cut at the limit.
- **As built (2026-12-26):**
  - `thinks` is saved for the connection and model once a reply showed thinking, in a chat or a helper job, or the server only counted it (`reasoning_tokens`, as OpenAI does). From then on `CHAT_ALLOWANCE_TOKENS` (4,096) goes on top of the reply's limit.
  - The room stays within the server's window and within the user's Context limit. No message leaves the prompt for it.
  - **Beyond the brief: the answer keeps its own limit.** Else someone who set Max reply tokens to 500 would get answers of 4,500. Qube counts the answer's pieces and ends the reply there, with the usual notice. A server sends a piece for each token or fewer, so no answer ends too early.
  - A model whose thinking looks like the answer until its closing tag (CV18) is kept as `unmarked`; nothing is counted before the tag.
  - The advice under a reply that was all thinking names the window when a window took the room.
- **Reasoning as the answer in chat (CD48), proposal:** leave it as it is. It never happened in 200 replies, and the notice already points to the thinking.
- **Changed test:** the last limit in `test_the_advice_names_what_limited_the_reply` is 1,536 + 4,096, for the model is known to think by then.
- **For C13c:** `faq/generation-parameters.md` says that each reply stops at Max reply tokens. For models that think on an external server, that is now the answer alone.
- **Checked:** `tests/test_inference_room_to_think.py`, 17 tests; 19 breakages, all caught (two only after their tests were made stricter). Suite: 26,054 JUnit tests, the 2 known failures. Requests to a model that doesn't think, the signals of 56 streams and the built-in engine's prompts are unchanged.
- **After it, C11c (CD57):** 8 of the 100 questions to Qwen3.5 4B would still end with thinking alone. Asked again without thinking, all 8 got an answer, in 0.1 to 5.1 s, but of mixed quality: one of two sums was wrong, and some facts looked invented.
- **Live, vLLM with Qwen3.5 4B:** real turns went out with 4,096, then 8,192. With Max reply tokens at 300, a greeting got no answer at first; the next reply thought for about 4,000 tokens and its answer ended at the limit, with the notice.

**C11c — an answer after thinking that led nowhere** (added 2026-12-26). Size S.
- **Change and why:** CV20; CD57. More room doesn't help a model that goes round in circles.
- **As built (2026-12-26):**
  - A chat reply that is nothing but thinking, whether it was cut or ended by itself, is asked for once more with thinking switched off: first with the switch known for the model, then with the other. The request is the same but for the switch and the reply's limit, which is the answer's own.
  - The try is left at the first sign of thinking, so a switch that does nothing costs a moment. Nothing of that try is shown.
  - **Thinking that looked like the answer** (CV18): it was on screen already, so the answer replaces it. The new try is read to its end before anything of it is shown, for only a closing tag tells. The comparison of 56 recorded streams found this; the tests first had no such model.
  - When no switch works, the reply ends with the notice it had before, and Qube doesn't try again with that model until it is restarted. A switch that works is saved, for helper jobs too (C11a).
  - The chat says "The model's thinking led to no answer, so Qube asked again without it. Check this reply carefully." The thinking stays above the answer and is titled "(cut short)", as on the built-in engine, also after a restart; the line itself isn't saved.
  - The turn's record has `EmptyAnswer` in `retries`.
- **Checked:** `tests/test_inference_without_thinking.py`, 19 tests, and one each more for the thinking block and the notes; 30 breakages, all caught (one only after its test was made stricter). The 56 streams give the same signals as before. Suite: 26,075 JUnit tests, the 2 known failures. Live on vLLM with Qwen3.5 4B and Max reply tokens at 300: a greeting that got no answer in C11b's run got one.
- **For C13c:** the help's troubleshooting row "Spent the whole reply on thinking".

**C12 — Settings UI, Test connection and the connection report** (was C8, plus R10).

- The §5.14 card, editor, Test connection steps and connection report.
- The toolbar selector, the status line, and polished error notices.
- **Acceptance:**
  - Against a scripted fake server, each Test connection step fails with its own hint.
  - The report contains no secret (a test greps it for the key and token).
  - The dialog works in light and dark themes.

**Brief (2026-12-26): C12a — Test connection, without its window.** Size M.
- **Change and why:** §5.14's nine steps as `discovery.run_connection_test(conn, on_step)`, filling the capabilities.
- **Depends on / unblocks:** C10d, C11a / C12b, C12d.
- **Assumptions to check first:** how long the probe takes on a slow machine that must load the model first. Steps 8 and 9 may take minutes there and must be cancellable.
- **Risks:** it sends fixed text only (`user_data=False`; a test compares the words). It never asks an internet host for vendor pages.
- **Tests:** each step fails by itself with its own hint; Cancel in each step; a server that is still loading (503).
- **Acceptance:** the plan's first point.

- **As built (2026-12-26):** `core/inference/connection_check.py`, `run_connection_test(connection, on_step, cancelled) -> ConnectionCheck`, in a module of its own rather than in `discovery.py`. `on_step` hears each step begin and end: `running`, `ok`, `note`, `failed` or `skipped`.
  - **The connection needn't be saved.** What the test finds out is in its result; `ConnectionCheck.keep(store)` saves it: the type, the only model of a server that needs one, and the facts for `learn`. What an earlier refusal taught is replaced. An overflow's window and the token ratio stay, for the test can't measure them.
  - **For C12b:** a key that was typed but isn't saved needs a way into the test. The client finds keys by the connection's id.
  - **Steps:** address, place, reach, sign-in, server, model, reply, window, thinking. Reach, sign-in and server are one request. The window comes after the reply, as Ollama tells it only once the model is loaded.
  - **The reply** has a limit of 64 tokens instead of one: some services refuse a limit that leaves a thinking model no room (from memory, not checked), and one token can't show thinking between tags. The request is one that Qube really sends, and up to eight refusals are learned from, instead of a chat's two.
  - **Thinking** is probed only when the reply showed or counted some. The families by name aren't used: a model that didn't think needs no switch.
  - **Cancel** is heard within a tenth of a second in every step. The worker's `_unless` moved to `core/inference/waiting.py` for that, unchanged.
  - **Errors:** `TlsUntrusted` came early, without the advice about a company's own certificates, which needs C15. `https://` at a server that only speaks `http://` says so. LiteLLM's "Invalid model name" counts as `ModelMissing`.
- **Checked:** `tests/test_inference_connection_check.py`, 52 tests; 46 breakages, all caught (one only after a test was added). Live: vLLM with address and key only, LiteLLM with and without a model, a wrong model, a wrong type and a closed port; about one second for a whole test. Suite: 26,217 JUnit tests, the 2 known failures. Chat requests, the signals of 56 streams and the built-in engine's prompts are unchanged.
- **Not checked:** how long it takes on a slow machine that must load its model first. It waits as long as a chat does, and can be cancelled.

**Brief (2026-12-26): C12b — the connection editor.** Size M.
- **Touches:** new `ui/components/inference_connection_dialog.py`, after `searxng_setup_wizard_dialog.py`; "Manage connections…". Basic: name, type, address, sign-in, model, window. Advanced: sampling and time limits. Certificates, proxy, extra headers and the helper model come with their stages; no control is shown that does nothing.
- **Depends on / unblocks:** C12a, C13b, C9 / C12c.
- **Assumptions to check first:** which dialogs hold a list with add, edit and delete already (instruction profiles, skills): reuse one.
- **Risks:** a stored key is never shown again, only "Stored in your system's keychain" or "Stored in a file". Deleting the active connection goes back to LM Studio, after a question. Nothing slow on the UI thread.
- **Tests:** add, edit, delete, a failed test that is saved anyway, http with a key on the internet, both themes.
- **Acceptance:** by hand on the LAN machine: a new user connects with address and key only, without typing `/v1` or a model.

- **As built (2026-12-26):** `ui/views/settings/connection_dialog.py`, beside the Model row rather than in `ui/components/`, because it uses Settings' own menus. "Your skills" was the dialog to follow: a list with New and Delete, the fields, and a question before unsaved changes are lost.
  - **The way in:** "Manage connections…" is the last entry of the External Provider menu, which now lists the user's own connections as well. That was planned for C12c, but without it nobody could use what they add here. Labels that would be the same get a number, for the menu finds an entry by its label.
  - **Using one:** a new connection isn't used by itself. "Use this connection" does that, or the menu.
  - **The built-in ones** are listed too, so that they can be tested. Their fields can't be changed.
  - **Test connection** tests what is in the fields, saved or not. A key that was typed is lent to that test alone (`secrets.lent`), under an id of its own. Any edit but the name ends the test and takes its results away. What a test of unsaved fields found is kept on saving; a test of a saved connection keeps it at once.
  - **The key:** the field only says where one is stored. Saving, replacing and deleting run on a thread; meanwhile the form is locked, and the window can be closed. Switching sign-in off forgets the key.
  - **http:** saving says what is wrong with the address, whether or not a test ran. On the internet Qube still refuses to use it.
  - **Learned windows** (C10b) are listed with "Forget", for all models of the connection.
  - `ConnectionStore.remove(..., with_key=False)` deletes without waiting for the keychain. `NoKey` now says where a key is entered.
  - A window below 1,024 tokens is refused: who types 32 means 32,768.
- **Not in it:** Azure, a token command, certificates, a proxy, extra headers and the helper model come with their stages. "Copy report" is C12d.
- **Checked:** `tests/test_connection_dialog.py`, 63 tests, and one more in the main window; 50 breakages, all caught (two only after tests were tightened). Live, in the real dialog: vLLM with address and key only, so the plan's acceptance passes by script; and LiteLLM, where one of two models had to be chosen. Suite: 26,281 JUnit tests, the 2 known failures. The window tests pass in one process, in CI's order. Chat requests, the signals of 56 streams and the built-in engine's prompts are unchanged.
- **Not checked:** by hand on screen, and with a real keychain.

**Brief (2026-12-26): C12c — the Settings card, the toolbar and the status line.** Size M.
- **Touches:** `sections/ai_models.py:79–112`; `handlers/voice.py:575–619`; `handlers/persistence.py:349`; `handlers/ai_models.py:150–200`; `external_model_row.py`; `ui/main_window.py:3129–3145, 3289`; `llm_worker.py:7068`; the texts with "localhost" or "LM Studio or Ollama" in `ui/onboarding/`.
- **Also:** the reply's model when it isn't the chosen one (CV41); "Retrying in N s"; the last error.
- **Depends on / unblocks:** C12b / C13c.
- **Assumptions to check first:** the settings tour's steps and the help search point at these controls by name.
- **Risks:** two copies of the engine's names must stay the same. The toolbar's list is fetched off the UI thread, and a slow server must not hold it up. For the built-in engine the toolbar stays exactly as it is.
- **Tests:** the main window with each engine, in one process and in CI's order; long names; no list.
- **Acceptance:** on screen in both themes, with LM Studio, Ollama and one LAN server.

- **As built (2026-12-26):**
  - **Names:** "External Provider" is **Connection** now, and "External Server (localhost)" is **External Server**. §5.14's "Internal engine (this computer)" and "External connection" weren't taken: Qube's texts and help say "Internal Engine" 61 times and "External Server" 55 times. The two copies of the engine's menu became one list. The owner agreed to these names on 2026-12-26.
  - **Toolbar** (`ui/external_model_menu.py`): with the External Server it shows the server's model, under "EXTERNAL LLM", instead of "Inactive". (Since 2026-12-29 the heading is the server's name, such as "OLLAMA", because "external" sounded like the internet, and "Load model on startup" is hidden.) Its menu lists the server's models. The server is asked only when the menu is opened, never at start-up, where a locked keychain would ask for its password. While it waits, the menu says so, and it grows with the answer. For the built-in engine nothing changed.
  - **Settings** and the toolbar follow each other.
  - **Status line**, under Model: "Connected · on your private network · context window: 32,768 tokens · thinks before it answers"; with no chosen model also which one answers. When the server can't be asked, the reason takes its place: a rejected key now says so, where it said that the server didn't answer.
  - **A server without a list of models** isn't a server that doesn't answer: the notice says to type a name.
  - **Another model than the chosen one** (CV41): a line in the chat, once for each pair, and only for LM Studio and llama-server. A gateway gives the name of the model behind its own in every reply.
  - "Trying again in N s" was there since C7d. A failed turn's reason stays in the chat and isn't repeated in Settings.
  - The settings and set-up tours no longer say "localhost".
- **Checked:** `tests/test_external_model_menu.py`, 32 tests, and more for the Model row; 38 breakages, all caught (one by a crash of the test run). That crash showed that a picked entry must not refill the menu while Qt handles the click: it waits now. Live, by script: the list and the status line for vLLM and LiteLLM, a missing key and a closed port. Suite: 26,318 JUnit tests, the 2 known failures. The window tests pass in one process, in CI's order. Raw requests and the built-in engine's prompts are unchanged; of the 56 streams one differs, on purpose: a wrong model in LM Studio now gives the line in the chat. The new tests bring out a crash on exit that seems older (CV76). A helper in C13b's tests left a timer running, which failed three tests in one run; it stops now.
- **Not checked:** by hand on screen, and LM Studio itself, live.
- **For C13c:** the help pages still say "External Provider" and "External Server (localhost)".

**Brief (2026-12-26): C12d — the connection report.** Size S.
- **Change and why:** R10. "Copy report" on the editor and in Settings.
- **Touches:** new `core/inference/report.py`, from the capabilities, C14's summary and the last errors.
- **Depends on / unblocks:** C12a, C14 / the gate's review for secrets.
- **Assumptions to check first:** whether the host's name belongs in it. §5.14 says so; it is the user who copies and sends it, and the button's hint says that the report names the server.
- **Risks:** a server's error text can hold a key or a piece of the prompt: the report has kinds and statuses only.
- **Tests:** a report after every kind of error, searched for the key, the header's value, the question and the reply.
- **Acceptance:** the plan's second point.

- **As built (2026-12-26):** `core/inference/report.py`; "Copy report" in the dialog, beside Test connection, and in Settings under the status line.
  - **It asks nobody.** It is made on the UI thread from what is known: the settings, what was learned, the last test, and the turns since Qube started. No server, no keychain, no name looked up.
  - **In it:** Qube's version and the system; the server's type, version, host, port and place; how Qube signs in and where the key is; the model, the context window with its source, sampling, thinking, what the server refuses; each step of the last test; C14's summary; the last 10 errors with their time, kind and status.
  - **Not in it:** the key, the names of the header and of the environment variable, the connection's own name, a path other than `/v1` (it can hold an account's id), and any words of the server. What the settings file holds is checked against the names Qube has itself. At the end, every key that was used is masked.
  - **The test's steps** have a `reason` now, one word of Qube's own, such as `AuthRejected 401` or `not_listed`: their texts can quote the server.
  - **The version** is new: Test connection asks Ollama, vLLM and llama-server for it, only nearby. LM Studio and gateways don't tell.
  - **The host's name** is in it, as §5.14 says. The tip and the line after copying say so. The owner agreed on 2026-12-26.
  - In the dialog, the report is about the fields as they are. A test counts only for the same address and sign-in, and what it found out about a model only for that model.
  - The full suite found a crash: the timer behind "Copied" called a lambda that Python had freed when Settings went. It calls a method now, and a test does the same.
  - Also fixed: "Choose…" in the dialog was cut off in the app's font (C12b).
- **Checked:** `tests/test_inference_report.py`, 51 tests, among them a chat and a test after 16 kinds of bad reply, each quoting the key, the header, the question and the answer; more in four other files. 42 breakages, each caught in the end; three of them needed a new test. Live, by script: vLLM 0.36.0 and LiteLLM. Suite: 26,380 JUnit tests, the 2 known failures. The window tests pass in one process. The built-in engine's prompts, the raw requests and the 56 streams are unchanged.
- **Not checked:** by hand on screen.

**C13 — Locality, consent, transparency, help** (was C11).

- `locality.py`, the consent dialog, the "What leaves your device" row, the status texts, and the help and README updates (§9).
- **Acceptance:**
  - Unit tests classify loopback, 10/8, 172.16/12, 192.168/16, 100.64/10, fc00::/7, fe80::/10, a public address and an unresolvable host correctly.
  - The consent dialog appears once per connection and URL, and again after the URL changes.
  - No request carrying user data is sent before consent, and Test connection works before it.

**Brief (2026-12-26): C13a — Where a server is, and the HTTP rule (moved to the front; CV62).** Size S.
- **Change and why:** CD12, CD8, CD44. C8, C10b and C13b all need to know where a server is.
- **Touches:** new `core/inference/locality.py`. `InferenceConnection.on_this_computer` (`connections.py:42`) uses it.
- **Leaves alone:** certificates, proxies and `allow_http_hosts` (C15).
- **Depends on / unblocks:** — / C8a, C10b, C12b, C13b.
- **Assumptions to check first:** what "cached per network" can rest on. Proposal: the answer is kept for the session and asked again after a failed connection. It needs no watching of the network.
- **Risks:**
  - A name with several addresses counts as the least private of them. A name that doesn't resolve is `unknown`, and is treated as the internet.
  - Looking up a name can take seconds: never on the UI thread.
  - A name can point elsewhere later (DNS). For `http://` with a key, the check runs before each new connection.
- **Tests:** the plan's list of addresses, IPv4 inside IPv6, `localhost.`, mixed answers, no answer; http and https in each place.
- **Acceptance:** the plan's list; `http://` to an internet host is refused before anything is sent.
- **As built (2026-12-26):** `core/inference/locality.py`, and the check in `client.py` before every request.
  - `on_this_computer` reads the address only, so the UI thread may ask it. It now also knows 127.x.x.x, `localhost.` and 0.0.0.0. A name that leads to this computer isn't looked up for it; `classify` does that, on the thread that sends.
  - The private ranges are listed one by one: Python's `is_private` leaves out 100.64/10 and takes in others.
  - `check_url` gives a `Problem(kind, message, refused)`: refused for the internet, a warning for a private network. The warning is shown by the editor (C12b); until then nobody can add such a server in the app.
  - For `http://`, a name is looked up before each request; for `https://`, never. Only a real `https` address skips the check.
  - A name that isn't found says "Can't find …" and may be tried again, like other failed connections. An address without a server in it says so.
  - `classify` keeps its answers until a connection fails. Its first users are C8a (sampling), C10b and C13b.
  - Suite: 25,666 JUnit tests, the 2 known failures, and `test_stop_while_the_model_loads` once: on a busy machine its Stop came before the turn (CV69). The test now presses Stop once the load has begun; its checks are the same. 0 of 128 goldens changed.
  - For LM Studio and Ollama nothing changes: the raw requests and all signals of C7c's 56 streams are identical. 17 breakages were each caught.

**Brief (2026-12-26): C13b — Nothing leaves before the user agrees.** Size M.
- **Change and why:** CD13. It comes before the editor, so that no version of the code lets a new remote server get a chat unasked.
- **Touches:** `client.py` (the check, for every call with `user_data=True`), new `ui/components/inference_consent_dialog.py`, `connections.py` (`qube.inference.consents`), `main.py`, the schema.
- **Leaves alone:** servers on this computer: no question is ever asked.
- **Depends on / unblocks:** C13a, C7b, C7d / C12b.
- **Assumptions to check first:** how a turn waits for an answer on the UI thread. Proposal: it doesn't. The turn ends with a line in the chat, the dialog opens, and "Use this connection" sends the message again.
- **Risks:**
  - The check fails closed: a new call without a mark counts as user data.
  - Background jobs never open a dialog; they are skipped, with a log line.
  - Consent belongs to the connection and its address. A server that moves from the private network to the internet asks again.
- **Tests:** chat, voice, memory, deep research and the KV hint before consent send nothing (the fake server counts); Test connection does; a changed address asks again; Cancel; a restart.
- **Also here:** CD52 (CV67). A Deep Research run begun on the built-in engine never asks an external server: it ends with its sources and a line that says why. Test: `test_external_server_switch.py`'s research run with a switch of the engine in place of the server.
- **Acceptance:** the plan's second and third points.

- **As built (2026-12-26):** `core/inference/consent.py` (`must_ask`, `agree`, `check`), `ui/components/inference_consent_dialog.py`, `qube.inference.consents`.
  - **Asked before the message goes, not after a failed turn** (a departure from the brief's proposal). Typed messages, spoken ones and Deep Research already pass one check before anything starts, `Qube._before_chat_send`. The dialog opens there, and after "Use this connection" the message goes out. After Cancel a typed text stays in the composer; a spoken one is dropped. No turn fails, and no message is sent twice.
  - **The client checks as well,** before each request that isn't marked `user_data=False`; only the questions about a server's models are. The worker checks first of all, so neither the keychain nor the server is asked before consent, and Ollama loads no model for it. A turn that gets that far all the same says that nothing was sent.
  - **What is kept:** `{connection_id: {"address": sha256(base_url), "place": "private" | "internet"}}`, not the address alone: a server that moves from the private network to the internet asks again. A yes to the internet holds everywhere. A place that can't be found out counts as the internet, but someone who agreed and is offline isn't asked again. Removing a connection forgets its yes.
  - Where the server is, is looked up on a thread of its own while the dialog is open; "Use this connection" works only after that. Enter means Cancel. An address without encryption on the private network says so in the dialog (part of C12b's list).
  - An address that is refused anyway (`http://` to the internet) isn't asked about: the chat says why.
  - **CD52:** `one_engine` in `workers/llm_worker.py`, used by the research run. Its report lists the sources and says: "No findings: you switched to an external server while this was running, and a search that began on this computer isn't sent there."
- **Checked:** `tests/test_inference_consent.py`, 30 tests, and one in `tests/test_external_server_switch.py`; 32 breakages, all caught (two only after tests were added). Suite: 26,109 JUnit tests, the 2 known failures. Requests to servers on this computer, the signals of 56 streams and the built-in engine's prompts are unchanged.

**Brief (2026-12-26): C13c — What Qube says about it.** Size S.
- **Touches:** `core/knowledge/discovery/privacy_policy.py:162` (the "AI model" line in "What leaves your device"); the FAQ and the pages under "Phase 1 docs"; `README.md:52, 169, 255`; `docs/privacy-policy.md:39`; `docs/architecture/stack.md`; the CHANGELOG.
- **Depends on / unblocks:** C12c / the gate.
- **Assumptions to check first:** what each page says today about "another computer" (CV13's correction becomes wrong again).
- **Risks:** help pages are edited in `assets/help/en/source/`, never the composed ones.
- **Tests:** the line for each engine and place; the five help checks.
- **Acceptance:** the plan's list; no page still says that only this computer works.
- **As built (2026-12-26):** `ai_model_line()` in `privacy_policy.py`, the second line of "What leaves your device", on both pages that show it.
  - It says where the model runs, or which server gets the chats, with its host and whether it is on this computer, the private network or the internet. A name that hasn't been looked up yet is "not on this computer": the UI thread looks nothing up. Both cards follow a change of engine or connection.
  - **Help:** new page `faq/connect-to-a-company-or-cloud-model.md` (id `faq.connect_other_server`), with a short answer of its own; `faq/internal-engine-vs-external-server.md` and `features/settings/ai-models.md` rewritten where they spoke of localhost only; eight more pages corrected, among them the three notes "For C13c" above. Corpus 1.0.55.
  - The first patterns for the short answer took questions from older pages ("Which model answers when I use Ollama?"), so they were narrowed. Four questions are added to the help's golden list.
  - **Also corrected:** `README.md`, `docs/privacy-policy.md`, `docs/architecture/stack.md`, `docs/architecture/pipeline-and-ui.md`, `docs/user/install-from-source.md`.
  - The new page lists what doesn't work yet (Azure, company sign-in, private certificate authorities, client certificates). Later stages that add one of these must change it.
- **Checked:** `tests/test_ai_model_line.py`, 10 tests; 11 breakages, all caught. The five help checks pass (golden 117 of 117). Suite: 26,390 JUnit tests, the 2 known failures; the window tests pass in one process. 0 of 128 goldens changed.

**C14 — Per-turn telemetry** (R11 of the review; can be built alongside C7).

- The §5.15 `inference` block in the routing-debug record, the helper log line, and the rolling summary.
- **Acceptance:**
  - Each field is filled on fake-server turns: success, error, overflow retry, self-heal, reasoning, cached tokens.
  - No message content appears in the block.

**Brief (2026-12-26): C14 — Per-turn telemetry.** Size S.
- **Change and why:** §5.15. C10 and C11 set values that should be tuned from it, so it comes before them.
- **Touches:** new `core/inference/telemetry.py`; `mcp/routing_debug.py` (`merge_inference_into_latest` and `serialize_record_for_log`, like `budget`); the end of the external turn; one log line for each helper job.
- **Leaves alone:** what the record holds today, and turns on the built-in engine.
- **Depends on / unblocks:** C7c, C7e / the tuning in C10d and C11b, C12d, C19, C20.
- **Assumptions to check first:** a turn that ends early still writes its record (UV97).
- **Risks:** the server's own error text can quote the prompt, so only the kind is recorded. A host's name is not recorded either: the connection's id and its locality are enough.
- **Tests:** each field for success, error, retry, reasoning and cached tokens; a marked text in question, reply and error never appears in the record.
- **Acceptance:** the plan's two points. Self-heal and overflow fields are filled when C10c and C10d exist.
- **As built (2026-12-26):** `telemetry.py`; the block is made as the reply ends, before the turn's record is written, so stopped and failed turns have it, too.
  - **Fields:** `connection` (its id), `server_type`, `model`, `locality`, `sampling_mode`; `outcome` (`ok`, `failed`, `stopped`, `cut_by_guard`), `error_kind`, `status`, `retries` (the kind of each earlier failure, so that 429s can be told apart), `finish`, `guard`; `seconds`, `ttft_ms`, `reasoning_ttft_ms`; `estimated_prompt_tokens` beside the server's `prompt_tokens`, `completion_tokens`, `reasoning_tokens` and `cached_tokens`; `reasoned`, `empty_answer`. What a server doesn't report is null.
  - **Not there yet:** self-heal (C10c), overflow retry and prompt truncation (C10d).
  - **No words of the server:** an unknown finish reason is recorded as `other`. A model named by its file's path is recorded by the file's name (CV66). The address is left out.
  - **Locality** is only what is known already: looking a name up could take seconds and hold back the reply. For an `https://` address with a name it is null until C13b looks it up for the consent.
  - **The summary** (`telemetry.summary(connection)`) covers the last 100 turns since Qube started, by connection and address. It isn't saved. Turns that the user stopped count for neither success nor failure. C12a and C12d show it.
  - **Helper jobs:** one INFO line each, in the application log, with the counts; the plain request now gives them, too (`Completion.usage`, `.reasoned`).
  - **The shown speed is unchanged** (CV70).
  - An error in the record is logged and costs nothing. The built-in engine's turns have no block.
  - Tests: `tests/test_inference_telemetry.py`; 30 breakages were each caught. The raw requests are identical; of the signals of C7c's 56 streams only one is new, the updated record for the debug window. Suite: 25,848 JUnit tests, the 2 known failures. 0 of 128 goldens changed.
  - For the Phase 1 docs: the help page on diagnostic logs should name the new block.

**Phase 1 docs:**
- `faq/connect-to-a-company-or-cloud-model.md`;
- the rewritten external-server FAQ;
- `features/settings/ai-models.md`;
- the README wording;
- the CHANGELOG.

**Phase 1 gate (§7.8).** In two steps, each with the owner's OK:
1. vLLM and a LiteLLM gateway in front of it, with a thinking model: **passed 2026-12-26.**
2. llama-server on another computer with Mistral 7B, the strict-template model, under a name that doesn't tell: **passed 2026-12-26.** With it, the Phase 1 gate passed.

llama-server on this computer, which §7.5 lists, is left out (the owner agreed, 2026-12-26): only the rules for servers on this computer would be new, and LM Studio and the tests cover those.

**Step 1, as run (vLLM 0.36.0 and LiteLLM 1.114.1, Qwen3.5 4B, window 32,768).** The Phase 0 script, made for remote servers: the connection is saved, tested, agreed to and used as by a user, and a relay on an address of the private network breaks chosen replies.
- **Four chats of 52 messages side by side,** two direct and two through the gateway. All 188 messages without a fault were answered. 19 of the 20 faults gave the right kind and message; the 20th (a cut connection) had no answer to cut, as the model only thought and Qube asked again. The next message always worked.
- **Scenarios on both servers** passed: an attached file, a Library question, Stop in three places, a restart, a 500, a missing model, a refused key, a 429 that passes, a chat the server finds too long, a pasted text far over the window, memory, deep research. Before the user agrees nothing is sent, also not from the background.
- **Reliability (§7.7):** 216 of 216 messages without a fault answered; thinking tags in answers 0; chats left unusable 0; helper jobs with a result 132 of 132 memory extractions; guard trips 0. The tests of every error kind on the fake server pass.
- **Recorded:** the first piece, a thought, comes after 0.1 s; the answer begins after 39 to 51 s (p50) and up to 102 s (p95), as this model thinks for 2,000 to 4,300 tokens. For 6 of the 216 messages it thought up to its limit and Qube asked again without. Neither server reports cached tokens.
- **The connection report** holds no key, no name of the variable and nothing from the chats; nor do Qube's log files hold a key or the server's address.

**Step 2, as run (llama-server b13368, Mistral 7B Instruct v0.3 as `test-model`, window 32,768).** The model's own template is enforced: two user messages in a row are refused with a 400. The same script; the scenarios, a chat of 52 messages and 20 memory jobs, one after another.
- **60 of 60 messages without a fault answered,** five faults of five named rightly, and no request refused by the template. The first piece came after 0.13 s (p50) and 0.23 s (p95).
- **All scenarios passed.** Asked for a model it doesn't have, llama-server answers with its own, and a line in the chat says so. 26 of 26 memory jobs gave valid facts, deep research its findings. No key in the report or the logs.
- **Seen, not Qube's connection:** Mistral also makes a "fact" of the question about the boiling point of water; Qwen rightly gives none.

### Phase 2 — Company networks, Think, measured quality (C15–C20)

#### Phase 2 kick-off review (2026-12-28, code reference `846db24`)

**Result.** Phase 2 is still right, but smaller than planned: Phase 1 already built the header sign-in, the rule for `http://`, and switching thinking off. What is left is 13 small stages. Ten findings are new (CV77–CV86), and ten decisions came out of it (CD58–CD67, §4.1; agreed the same day). Two of the plan's stages, C19 and C20, are postponed. **Not checked:** anything on the LAN test machine. Its address wasn't available to this session.

**What Phase 1 already did, and what is left:**

| Stage | Done in Phase 1 | Left | Changed by this review |
|---|---|---|---|
| C15 | The rule for `http://` (C13a); no proxy for this computer (C7a) | System certificates, CA file, client certificate, proxies, the app-wide switch, first-run models, lean installs | Seven parts. Proxies come first: today's code gets them wrong (CV77) |
| C16 | A key in a header of any name (C8b); `max_completion_tokens` (C10c) | A pasted Azure address, the token command | Two parts. No deployment path, no server type of its own (CV83). `user` attribution goes to C21, which has the only switch for it |
| C17 | Switching thinking off, and remembering what works (C11a, C11c); the room for thinking (C11b) | The button, the choice in chats and in Deep Research's report | Three parts, before most of C15. "On" isn't sent as §5.10 says (CV82) |
| C18 | — | All | Unchanged, size S, last |
| C19 | A small attached file goes in whole (1.5.0) | A question set with labels, a larger model | Postponed (CV86) |
| C20 | Cached tokens are recorded (C14) | — | Not now (CV84) |

**Findings the phase fixes:** CV11 (the Think half), CV14, CV27 and CV28 still hold. CV23 holds but for attached files (its note of 2026-12-25). `main` has moved past Phase 1 (`09fa874`) only in the memory prompt, memory categories and backups; no file of Phase 2 changed.

**Questions:**

| Q | State |
|---|---|
| Q4 | **Linux: yes, measured.** `truststore` 0.10.4 (the copy inside `pip`) as `httpx`'s `verify=`: an unknown CA is refused, a CA file on top is accepted, a certificate for another name is refused, a client certificate works. Making a context takes 0.2 ms, against 12 ms for `certifi`'s. **Windows and macOS: from source**, the same call, with an error that Qube already recognises (`SSLCertVerificationError`). CI proves the call on Windows (C15b). macOS and the packaged builds need a release build |
| Q5 | **Answered from Microsoft's pages:** the v1 path, `https://<resource>.openai.azure.com/openai/v1/`. It needs no `api-version`; `model` is the deployment's name; the key goes into `api-key`. Today's code accepts all of that. Not seen live |
| Q8 | **Answered for every system, from source:** with `trust_env=False`, `httpx` never asks for the system's proxies, whichever system it is. C7a sets it for this computer |
| Q14 | **The planned way can't work:** the routing records leave the prompt out on purpose (CV85). Measured on the made-up chats of Phase 1's gate instead: the first message changed on 232 of 300 turns (77 %). Those chats mix subjects on purpose; real ones may change less |
| Q16 | **Azure API Management stays open.** Its import guide offers the v1 path, with the deployment's name in the body. Whether a company's own rules there pass the fields on can only be seen at that company; what Qube learns from refusals (C10c) has to do |

**What can't be confirmed without an Azure resource:** that the key works in both headers (one Microsoft page says `api-key`, another a bearer token), whether `/models` lists deployments or everything on offer, how a content filter's reply looks, and signing in with Entra ID.

**Measured for this review** (fake servers, no model; scripts in `../qube-scratch/inference/phase2_review/`):

| What | Result |
|---|---|
| A proxy is set, and the server is on its list of exceptions | By address: direct. By a range of addresses: **the request goes to the proxy.** By the system's own list, as Windows and macOS keep it (imitated): **the same.** `requests` goes direct in both cases |
| A SOCKS proxy in the environment | `ImportError` or `ValueError` leaves the client, past `RequestFailed` |
| The proxy refuses, wants a sign-in or is dead | "Can't reach {label}. Check that it is running." |
| A server that wants a client certificate | Asked three times, then "doesn't answer over https://… some servers only take http://" |
| `inject_into_ssl()`, the app-wide switch | Reaches `requests` and `urllib` (that one only when nothing was opened before), **not web search** |
| How much of a prompt a server's cache could keep | Today 8 % (median). With a first message that never changes 38 %, for the ten-message history slides on every turn. With a history that doesn't slide either, 87 % |

**Why C17 comes before most of C15.** With Qwen3.5 4B on vLLM an answer begins after 39 to 51 s (Phase 1's gate). In C11b's 100 questions, 94 % of all tokens were thinking, 3,325 of them in the median reply, and even small talk waited 40 s. This touches everybody whose model thinks, on LM Studio and Ollama too, and there is no button for it. C15 helps people behind a company's own certificate, who can't connect at all today, but have `SSL_CERT_FILE` as a way round. C17 needs nothing from C15.

**Order:** C15a, C17a, C17b, C17c, C15b, C15c, C15g, C16a, C16b, C15d, C15e, C15f, C18, then the gate.

**What can run side by side** (different files; each on a worktree of its own, only if the owner wants it):
- C15a with C17a;
- C15e with anything;
- C16b with C17b or C17c.

C15a, C15b, C15c, C15g and C16b all change `transport.py`, `client.py` or the connection dialog: never side by side. Nor C17a, C17b and C18, which share `workers/llm_worker.py`.

**Interfaces fixed by this review:**

| Interface | Made in | Used by |
|---|---|---|
| `network.proxy_for(url) -> str or None`, raises `ProxyUnusable`; the client is made anew when its answer changes | C15a | C15g |
| Error kinds `ProxyFailed`, `ProxyUnusable`; later `ClientCertificate` | C15a, C15c | C12a's hints, the report |
| `transport.ssl_context(connection)` | C15b | C15c |
| `InferenceConnection.ca_file`, `.client_cert_file`, `.client_key_file`, `.proxy` (`""` = the system's, `none`, or an address). They replace §5.2's `TlsSpec` and `ProxySpec` | C15b, C15c, C15g | C21 |
| `thinking.switches_for(facts, wanted) -> list[str]`, names in `SWITCHES`, the one to try first in front; `thinking.asks_for(facts, wanted) -> dict`; learned fact `thinks_when_asked` | C17a, C17c | C17b, C18 |
| `AuthSpec.type = "token_command"`, `.command: tuple[str, ...]` | C16b | C21, C24 |

**Common to every brief below:** as in Phase 1's review: the native engine, the sidecar and saved chats stay as they are, 0 of 128 goldens change, `core/inference/` imports no Qt, each new check is seen to fail once, and window tests also run in one process in CI's order. Requests to LM Studio and Ollama stay byte-identical, except where C17 says otherwise. New fields are left out of the settings while they hold their default, so an older build ignores them. **Rollback:** revert the stage's commit, later stages first. Exceptions are named.

**The help page** `faq/connect-to-a-company-or-cloud-model.md` lists what doesn't work yet. Each stage that adds one of those corrects it in the same commit.

**C15 — Company networks and lean installs** (was C12, plus CD28–CD30).

- **TLS.** The system's certificates through `truststore` (CD16) for every remote connection. Also a CA file and client certificates (CD61).
- **Proxies.** The proxy modes. Loopback is never proxied (Q8).
- **Plain HTTP.** The rule itself is in C13a (CD44). What is left is the exception a policy can make, `allow_http_hosts`, which comes with C21.
- **System certificates.** The app-wide setting (CD30).
- **First-run models.** First-run downloads copy from a folder or share when `QUBE_MODEL_SOURCE_DIR` is set (CD29, CD63); the policy key `bootstrap.model_source_dir` comes with C21.
- **Lean installs.** Test and fix two setups: external mode with the sidecar off, and a first run without a main model (CD28). Measure what turning the sidecar off costs, using the §7.6 harness on retrieval-heavy items.
- **Acceptance:**
  - A server signed by a test CA fails as `TlsUntrusted` until its CA file is set.
  - An mTLS server accepts the client certificate.
  - Each proxy mode is checked with a local proxy fixture.
  - First run with `QUBE_MODEL_SOURCE_DIR` downloads nothing from the internet.
  - External mode with the sidecar off completes the §7.5 scenarios.

**Brief (2026-12-28): C15a — the right way past a proxy.** Size S.
- **Change and why:** CV77. Qube decides itself whether a server is asked through the system's proxy, and tells the user when the proxy is the reason. It's a fix of Phase 1's code, which isn't released yet: on a branch of its own from `main`, so that it can go out with Phase 1 (CD58).
- **Touches:** new `core/inference/network.py`; `transport.py:24–76` (`_Shared`, `_new_client`: always `trust_env=False`, with `proxy=`); `client.py:192–195, 222–230`; `errors.py:84–102, 167–188`; the hints in `connection_check.py:158–201`.
- **Rules:**
  - `urllib.request.getproxies()` and `proxy_bypass()` decide, as they know the lists of Windows and macOS. Ranges (`10.0.0.0/8`) and `host:port` in `NO_PROXY` are added.
  - Asked before each request: the answer changes with the network or a VPN. When it changes, the client is made anew, as for a new address.
  - A proxy that Qube can't use (SOCKS) is an error that says so. Qube never goes round it silently.
- **Leaves alone:** this computer (never a proxy); web search and downloads, which use `requests`; PAC files, which stay unsupported.
- **Depends on / unblocks:** — / C15b, C15g.
- **Assumptions to check first:** `trust_env=False` also stops `httpx` from reading `SSL_CERT_FILE`, so this stage has to pass that on itself until C15b; how long `getproxies()` takes on Windows (CI can tell).
- **Risks:** a proxy's address can hold a name and a password: it's never shown, logged or put in the report. A 407 comes as an exception for `https://` and as a reply for `http://`.
- **Tests:** each row of the review's table, first seen to fail; the Windows and macOS lists through stand-ins; a proxy that changes between two turns; the log searched for the proxy's password.
- **Acceptance:** a server on any of the four kinds of exception list is asked directly; nothing but `RequestFailed` leaves the client; each proxy failure names the proxy.
- **As built (2026-12-28, `72ef5e1`):** `core/inference/network.py` chooses the proxy before each request; the transport makes a new client when the answer changes.
  - `ProxyFailed` carries the proxy's status only in its detail. As the failure's status, a proxy's 404 or 405 would have been read as "this server has no list of models".
  - For `http://`, a 403, 502, 503 or 504 without an API's error text may come from the proxy or from something in front of the server. The message says so.
  - `SSL_CERT_FILE` and `SSL_CERT_DIR` count as before: `httpx` would have dropped them together with its own choice of proxy.
  - Automatic setup scripts (PAC) are ignored, so the server is asked directly. The help says so.
- **Checked:** `tests/test_inference_proxy.py`, 84 tests; 48 breakages, all caught (one only after a case was added). The lists of Windows and macOS are read with Python's own functions for them, on Linux. A real `https://` tunnel through a proxy with a sign-in works. Suite: 26,532 JUnit tests, the 2 known failures; 0 of 128 goldens changed; the five help checks pass.
- **Not checked:** a real company proxy, and Windows and macOS themselves. CI runs the tests on Windows.
- **Left for C15b:** `SSL_CERT_FILE` naming a file that doesn't exist leaves the client as `FileNotFoundError`, past `RequestFailed`. Older than this stage.

**Brief (2026-12-28): C15b — the system's certificates, and a CA file.** Size M.
- **Change and why:** CV14, CD8, CD16, CD61. A company's CA that IT has installed is trusted without any setting. For one that isn't installed, the connection can name a file.
- **Touches:** `transport.py:65–76` (`ssl_context`); `connections.py:38–50, 124–165`; `errors.py:90–92`; `connection_dialog.py:258–340, 487` ("More options"); `requirements.txt` (`truststore`, CD62); `core/bundle_self_check.py`; the report's lines about the server.
- **Rules:**
  - The file is trusted beside the system's list, not in its place. `SSL_CERT_FILE` counts as such a file on every system, as today.
  - `TlsUntrusted` says which of three it is: an unknown issuer, another name, or out of date.
- **Leaves alone:** `http://` and this computer's servers get no list at all, as now. There is no way to switch the check off (CD8).
- **Depends on / unblocks:** C15a, CD61, CD62 / C15c, C15d.
- **Assumptions to check first:** the reasons for a refusal have other numbers on Windows and macOS (source): map them there, else use the general text. PyInstaller finds `truststore`'s Windows and macOS modules without a hook.
- **Risks:** a Linux system without a list of CAs trusts nobody, where `certifi` works today: then the message names the missing list. A file that moved or isn't PEM is said before anything is sent. Certificates in the Windows format (DER) are refused with a hint.
- **Tests:** a test CA made with `cryptography`, which Qube already has (CD62). Untrusted, trusted by file, another name, out of date, the file missing, `SSL_CERT_FILE`. Two connections with different files don't share trust. On CI all of them run on Windows.
- **Acceptance:** the plan's first point; making a client is no slower than today. By hand: the owner's reverse proxy with a private CA, once with the CA installed on this laptop and once with the file.
- **As built (2026-12-28, `727a2d9`):** `core/inference/certificates.py`: `context(ca_file)`, `checked(path)`, `version_of(ca_file)`, `why_refused(error, ca_file)`, `FileUnusable`. The field is `InferenceConnection.ca_file`.
  - Whether anything is checked depends on the address alone: `https://` for the server or its proxy. A server on this computer with `https://` is checked against the same list; that was `certifi`'s without the environment.
  - A file that changes makes a new client, so a renewed certificate counts at once.
  - A connection's file that can't be used is `CaFileUnusable`, before anything is sent. One that `SSL_CERT_FILE` names is left out with a line in the log; before, a missing one was an error that nobody caught.
  - The messages: unknown issuer, another address, out of date, no list on this system (Linux), or all three where it isn't clear (CV90). None repeats the file's path, nor does the report.
  - In the dialog: "Certificate file of the server's issuer" under More options, with "Choose…". The file is read on Save and Test connection. Copy report works without it.
  - The bundle's self-check makes a context, so a build without `truststore`'s modules fails its smoke test.
- **Checked:** 63 new tests, with handshakes against a made-up authority; they replace two older ones that only looked at which list `httpx` loads; 48 breakages, all caught, one only after a test was changed. From this laptop: a public site is trusted, and four public test sites with bad certificates get the right reason. Suite: 26,702 JUnit tests, 2 known failures. 0 of 128 prompt goldens changed; the five help checks pass.
- **Not checked:** Windows and macOS themselves (CI runs the handshakes on Windows; the numbers of the reasons are from Microsoft's and Apple's lists), a frozen build, and a CA installed in the system. On Windows and macOS only a certificate that is marked as an authority's counts from a file (`truststore`'s source), so a server that signed its own without that mark stays untrusted there. An intermediate certificate alone isn't enough on any system.
- **Live (2026-12-28):** the owner's nginx with a private CA in front of vLLM. Without the file the certificate is refused after one request, with the right reason; with the file the connection test works.
- **Open:** the same CA installed in the system in place of the file (the owner); on screen at the end of Phase 2.

**Brief (2026-12-28): C15c — a client certificate.** Size S.
- **Change and why:** CV78. Some company gateways let only known computers in.
- **Touches:** `transport.py` (`load_cert_chain`), `connections.py`, `client.py:222–230`, `errors.py:93–95`, `connection_dialog.py`.
- **Rules:** a certificate file and a key file, or one file with both. A key with a password is refused with an explanation (CD61): Qube would have to keep one more secret. "Wants a client certificate" is an error of its own and isn't tried again.
- **Depends on / unblocks:** C15b / C21.
- **Assumptions to check first:** what a server's refusal looks like with TLS 1.2, and through `truststore` on Windows. With TLS 1.3 it comes only with the first reply, as `ReadError` (measured).
- **Risks:** without a callback, OpenSSL asks for the password on the terminal, and an app that was started from one could wait there for ever. Certificates that Windows keeps in its own store can't be used; the help says so.
- **Tests:** no certificate, the right one, one from another CA, a locked key, a key that doesn't fit its certificate.
- **Acceptance:** the plan's second point; one request, not three, to a server that refuses.
- **As built (2026-12-28, `7f8e3e4`):** `client_cert_file` and `client_key_file` of the connection; `certificates.checked_client`, `show_client` and `wants_client`.
  - What a refusal looks like (measured): with TLS 1.3 the server names the reason with the first reply; with TLS 1.2 it only breaks off, so the message says "may". Both are `ClientCertificate`, after one request. The text differs when the connection has a certificate already.
  - nginx's page counts, too (CV93).
  - `ClientFileUnusable` covers the files: no key, a key with a password, a key of another certificate, a binary format such as .pfx, a file that has gone. The dialog says it beside the field that it is about. OpenSSL never asks for a password on the terminal.
  - The certificate is for the server alone: an `https://` proxy gets a context of its own, and nothing is loaded for `http://`.
  - A renewed certificate counts at once, as in C15b.
  - Where Windows drops the server's reason, a connection that closes without an answer names the client certificate as a possible cause; it is tried three times then.
- **Checked:** 50 new tests; 52 breakages, 51 caught; the last one had no effect, and its code is gone. Suite: 26,752 JUnit tests, 2 known failures. 0 of 128 prompt goldens changed; the five help checks pass.
- **Live (2026-12-28):** nginx in front of vLLM, `ssl_verify_client on`. Without a client certificate it answers with its page (CV93), and Qube says after one request that the server wants one. With it the connection test works, and three streamed chats. A client certificate that the server doesn't ask for does no harm.
- **Not checked:** a gateway that breaks off the handshake, other than in the tests; Windows and macOS. Two tests about the server's reason don't run on Windows.
- **Open:** on screen at the end of Phase 2.

**Brief (2026-12-28): C15d — system certificates for all of Qube.** Size S.
- **Change and why:** CV79, CD30. Off by default, needs a restart.
- **Touches:** `qube_entry.py:10` (before anything opens a connection), `core/app_settings.py`, the settings schema, Settings → Advanced, `core/knowledge/discovery/ddg_http.py:113–135`.
- **Leaves alone:** everything while it is off.
- **Depends on / unblocks:** C15b / C21.
- **Assumptions to check first:** whether web search can get the system's list. It uses `curl_cffi` with an encryption of its own, which takes a file only. To try: a file made from the system's list at the start (Linux has one; Windows and macOS need an export), or libcurl's own switch for it.
- **Risks:** plain `requests` for web search would meet far more bot checks. If neither way works, the setting's text says that web search isn't covered, and names `SSL_CERT_FILE`.
- **Tests:** the review's three libraries against a server with a test CA, on and off; nothing is changed in `ssl` while it's off.
- **Acceptance:** with a private CA in the system's list, a download, a knowledge source and web search work, or the setting says which doesn't.
- **As built (2026-12-28, `ad7acc4`):** the setting `qube.network.use_system_certificates`, off by default, as **Use your system’s certificates everywhere** under Settings → Advanced → Network. The page says what it covers and when a restart is due.
  - `core/system_certificates.py`: `apply()` runs in `qube_entry.py` before anything that opens a connection is imported, and calls `truststore.inject_into_ssl()`. Off, it changes nothing. If it fails, Qube starts without it.
  - **Web search is covered on Linux and Windows (CV79, CD64).** `curl_cffi` takes a file and nothing else: libcurl's switch for the system's list has no effect on Linux, and it refuses a list in memory. Qube writes the file before the first search of a run, to `~/.qube/tmp`, which no backup takes. The hello that web search sends is the same with it, so its browser disguise stays.
  - On Windows the file has the system's roots for servers, `certifi`'s, because Windows fetches public roots only when it needs them, and nothing that Windows distrusts. What `SSL_CERT_FILE`, `CURL_CA_BUNDLE` and the like name is in it on both.
  - **On macOS web search isn't covered**, and the setting says so. A keychain holds certificates that aren't trusted, too, and there was no Mac to check a way to tell them apart.
  - The settings schema now names C16b's token command, too.
- **CV94:** somebody whose network opens encrypted connections can't reach this setting before the downloads at the first start. They can skip those and turn it on; a company needs the policy key (C21).
- **Checked:** 19 new tests, one of them for Windows only; 39 breakages, all caught, one only after a test was added. `requests`, `httpx` and web search against a server with a private CA, on and off. The 346 tests of certificates, proxies, Azure and the dialog also pass with the switch on. Suite: 26,917 JUnit tests, 2 known failures. 0 of 128 prompt goldens changed; the five help checks pass.
- **Not checked:** a certificate that is really installed in Windows or macOS; `hf-xet`, which brings its own encryption for some downloads from Hugging Face. It names the system's certificates in its program file, but no download was tried.
- **Open:** on screen at the end of Phase 2.

**Brief (2026-12-28): C15e — first-run models from a folder.** Size S.
- **Change and why:** CV28, CV80, CD29. With `QUBE_MODEL_SOURCE_DIR` set (CD63), each first-run file is copied from there; a file that isn't there is downloaded as today.
- **Touches:** `core/bootstrap_download.py:290–345, 358–402` (the two places that fetch), `core/bootstrap_hf_metadata.py:46, 58` (sizes are asked online), the same downloads from Settings.
- **Leaves alone:** without the variable, everything; the Model Manager's own downloads.
- **Depends on / unblocks:** CD63 / C21 (the policy key).
- **Assumptions to check first:** the list of files is complete: the language models, the search models with their reranker, Whisper, and the voice, which comes from GitHub. The folder has the names that Qube uses on disk, so that an administrator can copy a finished installation's `models` folder.
- **Risks:** a slow or missing share must not freeze the start screen. A half-copied file never counts as whole: it's written beside its place and renamed, as downloads are.
- **Tests:** all files there, one missing, a share that goes away, not enough room, Stop; no request leaves the computer when all are there.
- **Acceptance:** the plan's fourth point.
- **As built (2026-12-28, `8013841`):** `core/bootstrap_model_folder.py`. `QUBE_MODEL_SOURCE_DIR` names a folder laid out like `~/.qube/models`, so an administrator copies a finished installation's.
  - Both functions that download in `core/bootstrap_download.py` ask the folder first. So the first start and the same downloads from Settings use it, with the voice, both rerankers and the other search presets. The Model Manager and the wake words don't.
  - A copy is written beside its place and renamed when it is whole. When the file is missing or empty, can't be read, breaks off or is still growing, it is downloaded. When there's no room, there is no second try.
  - Language models that the user keeps elsewhere are taken from `llm` in the folder.
  - The start screen measures the chat model, the small model and the voice in the folder instead of asking online. Search and Whisper have fixed estimates, as before.
  - The progress line names the folder as the source. When the download fails, too, the message names the files that the folder lacks.
  - The copy runs on the thread that downloads, so a slow share delays the progress bar but doesn't freeze the window. As before, the start screen has no Stop for a download.
  - **CV80 stays open for the guide (C23):** the Model Manager's check whether Hugging Face can be reached doesn't know `HF_ENDPOINT`. Nothing of the first start uses it.
- **Checked:** 18 new tests, one with a whole first start of 18 made-up files where every request to the internet is an error; 29 breakages, all caught, eight only after tests were added. Suite: 26,935 JUnit tests, 2 known failures. 0 of 128 prompt goldens changed; the five help checks pass.
- **Tried with real files:** the search models and the voice (575 MB) were copied into an empty installation without a request. The small model and Whisper were missing in that folder, and the messages named them.
- **Not checked:** the other models, and a real network share.
- **Open:** on screen at the end of Phase 2.

**Brief (2026-12-28): C15f — lean installs.** Size M; measure first, then fix.
- **Change and why:** CD28, CV81. Two setups are walked through: the external engine without the sidecar, and a first run without a main model.
- **Known from the code:** without the sidecar, chats keep the title "New Conversation"; there are no episode summaries, no digests and no companion lines; a simple rule decides whether two memories contradict each other; memory itself works, for the chat model finds the facts. In the first run, only the advanced view lets the sidecar be left out, nothing asks whether the user has a server, and "Model required" speaks of a local model only.
- **Touches (expected):** `ui/bootstrap_consent_dialog.py`, `ui/bootstrap_feature_prompts.py:17–23`, `core/session_titling.py`. Titles by the external model would be a new helper job: the owner decides after the measurement.
- **Depends on / unblocks:** — / the deployment guide (C23).
- **Assumptions to check first:** the list above, on screen, with a new home folder and a fake server.
- **Risks:** the first run is the same for everyone who uses the built-in engine: any change to it is shown to the owner first.
- **Tests:** the §7.5 scenarios in both setups against the fake server; what the sidecar's absence costs, on the memory and Library questions in `eval/`.
- **Acceptance:** the plan's fifth point, and a list of what is lost, in the help.
- **Measured (2026-12-28, no product code changed):** CV95, CV96, CV97; CV81 confirmed on screen (after four questions the title is still "New Conversation"; "Model required" names no server; the first-start screen names none). The whole program ran in new homes with the made-up server and no model. The memory and Library questions in `eval/` were not run: with the default settings the sidecar adds nothing to retrieval (read in the code).
- **Decided (owner, 2026-12-28):** CD69: with a server in use, "no models" is a lasting answer; the memory switch then asks for the search models only; reviews leave the memories as they are when there is no sidecar, with either engine; without a sidecar the start of the question makes the title, with either engine and without a request to the server.
- **As built (2026-12-28, `bdfe05d`):** `maybe_reset_stale_shell_bootstrap_completion` keeps the answer in external mode. `_on_memory_enrichment_toggled` asks for the sidecar only with the internal engine. `MemoryReflectionWorker._reflect_one` returns False when the sidecar gave nothing and isn't loaded, and the round ends there. `title_from_question` (`core/session_titling.py`): the first line that says something, up to 50 characters, cut between words; a greeting makes no title, and the next question is tried. `SidecarLlmWorker._title_without_model` uses it when no model can be loaded, not during a reload. Help: "External Server: without local models" (1.0.65).
- **Checked:** `tests/test_lean_install.py` (38 tests); 29 of 29 breakages were noticed, four after examples were added; the full suite: 26,973 tests, the 2 known failures; the CI imitation, the five help checks, and 0 of 128 prompts changed; the whole program again in new homes: a title after the first question, no second first start, and the switch asks for the search models only. With the internal engine it asks as before.
- **Not checked:** the memory and Library questions in `eval/`; a sidecar file that is damaged (the same path as a missing one).
- **As built, the first start (2026-12-28, `fb5f693`):** agreed on pictures. A line with **I use my own server** on both views: `BootstrapConsentPanel._use_own_server` asks for the search models only, saves the external engine and takes the server that answers on this computer (`choose_if_none`). `show_connections_after_first_start` then opens Settings → AI & Models. New texts: what is lost without the sidecar in place of "app instability", the question when no model was chosen, and "Model required" names a server.
- **Found while building:** the tour of the Internal Engine opened over the connection settings, and its third step waits until the Internal Engine is chosen. It no longer starts by itself in external mode (`_maybe_start_local_llm_onboarding`); Settings → Help still starts it.
- **Checked, the first start:** both ways through it with the whole program, in new homes and with pretended downloads; 19 of 19 breakages were noticed; the full suite: 26,988 tests, the 2 known failures; the CI imitation, the five help checks (1.0.66), and 0 of 128 prompts changed.
- **Not checked, the first start:** the real downloads; a server that is running at that moment (its choice is tested with a made-up answer).

**Brief (2026-12-28): C15g — choosing the proxy.** Size S.
- **Change and why:** §5.12's other two modes: no proxy, or an address of its own.
- **Touches:** `connections.py`, `network.py`, `connection_dialog.py`.
- **Depends on / unblocks:** C15a / C21.
- **Risks:** an address with a password is refused, as for a server (it would end up in the settings and in backups). A proxy that wants a sign-in is then only possible through the environment; the help says so.
- **Tests:** the plan's proxy fixture for each mode; this computer's servers with each mode.
- **Acceptance:** the plan's third point.
- **As built (2026-12-28, `efafa86`):** `InferenceConnection.proxy`: `""` for the system's, `none`, or an address. `network.checked_choice` and `checked_address`; `proxy_for(url, chosen)`.
  - A proxy that the user chose comes before the system's, and the system's exceptions don't apply to it. A server on this computer is asked directly with every choice.
  - Refused: an address with a name or a password, SOCKS, a PAC file's address.
  - The messages tell the system's proxy from the user's own. For the system's, they now offer "No proxy" in Qube as the first way out; before, only the system's exceptions.
  - In the dialog: "Proxy" under More options, with a field for the address when it is needed. The report says that there is a choice, not the address.
- **Checked:** 38 new tests; 29 breakages, all caught, one only after a test was extended. Suite: 26,790 JUnit tests, 2 known failures. 0 of 128 prompt goldens changed; the five help checks pass.
- **Live (2026-12-28):** a small proxy on the laptop on the way to the owner's nginx: used when it is chosen or the system's, and not with "No proxy".
- **Not checked:** a company's real proxy, and Windows and macOS.
- **Open:** on screen at the end of Phase 2.

**C16 — More authentication** (was C13, plus CD24).

- Custom header names.
- Azure OpenAI: the v1 path only (CD65).
- The token command (§5.12).
- Gateway attribution moved to C21 (CD65).
- **Acceptance:**
  - Contract tests on the fake server.
  - A token command that prints JSON with an expiry is cached, and re-run once on a 401.
  - A command that fails gives `AuthRejected` with its stderr, with the token masked.
  - One manual check against a real Azure resource when one is available.

**Brief (2026-12-28): C16a — Azure OpenAI without a manual.** Size S.
- **Change and why:** CV83, CD65. Azure's v1 path works with what Qube has. What is missing: somebody who pastes the resource's address gets `/v1`, where Azure has `/openai/v1`; and the list of models may name some that aren't deployed.
- **Touches:** `connections.py:99–119` (Azure's three host names); `connection_check.py:206–232`; `connection_dialog.py` (for such a host: `api-key` as the header, "Deployment" in the hint for the model); the help page.
- **Leaves alone:** server types: it stays `openai`. An address with `?api-version=` stays refused; the message then names the v1 address.
- **Depends on / unblocks:** C15b's dialog fields / C21.
- **Assumptions to check first:** the parts listed above as open without a resource.
- **Risks:** another company's gateway has another path: only Azure's own host names are treated so.
- **Tests:** pasted addresses of each kind; a fake server that behaves as Microsoft's pages say: `api-key` only, `max_completion_tokens` only, no temperature, a first chunk with an empty `choices`, a content filter at both places.
- **Acceptance:** the contract tests, and one manual check when a resource is there. Until then the help calls it untested.
- **As built (2026-12-28, `1f7cb2b`):** `connections.is_azure(url)` and `InferenceConnection.on_azure`, by the host's name alone.
  - Hosts: `.openai.azure.com`, `.services.ai.azure.com`, `.cognitiveservices.azure.com`, and `.openai.azure.us` for the government of the United States (Microsoft's list of its endpoints). Microsoft's pages show the v1 path for the first two.
  - `clean_address` gives `/openai/v1` for the host alone, `/openai`, `/v1` and what follows `/openai/v1`. A connection saved with `/v1` is read with the right path. An older address (`/deployments/`, `?api-version=`, a project's) is refused with advice, which doesn't repeat it.
  - The dialog suggests the header `api-key` when the address becomes one of Azure's and no sign-in is chosen, once.
  - The deployment is never guessed from the list of models, and a name that the list lacks is no note. `DeploymentNotFound` is `ModelMissing`, with advice of its own.
  - A content filter needed nothing new, on a question or in a reply.
- **Checked:** 43 new tests against a made-up server that behaves as Microsoft's pages say (read 2026-12-28); 25 breakages, all caught, two only after a test was added. Suite: 26,833 JUnit tests, 2 known failures. 0 of 128 prompt goldens changed; the five help checks pass.
- **Not checked:** a real resource. Open there: which header takes the key (one page says `api-key`, another a bearer token), what the list of models names, and the v1 path on the other two hosts. The help says that it is untested.
- **Open:** on screen at the end of Phase 2.

**Brief (2026-12-28): C16b — a token from a command.** Size M.
- **Change and why:** CD24: Entra ID, gcloud and secret managers, whose tokens last an hour or so.
- **Touches:** new `core/inference/token_command.py`; `connections.py:29–35, 131–144`; `client.py:204–215` and the 401 in `_reply`; `secrets.py` (`redact` also masks these tokens); `connection_dialog.py`; the schema's text.
- **Rules:** §5.12's, with these additions:
  - The command runs on the thread that waits for the keychain today, so Stop works.
  - Two requests at once share one run.
  - On Windows no console window opens, and `az` is found as `az.cmd`.
  - Standard error goes to the user masked, as `AuthRejected`; the token never goes anywhere but the header.
- **Leaves alone:** the built-in connections.
- **Depends on / unblocks:** C16a / C21, C24.
- **Assumptions to check first:** Microsoft's v1 examples ask for the scope `https://ai.azure.com/.default`, while §5.12's example has `cognitiveservices.azure.com`: the help's example needs a real resource. An app started from the menu has a shorter `PATH` than a terminal, above all on macOS.
- **Risks:** a command in the settings file runs a program. It isn't taken from a restored backup without asking the user again.
- **Tests:** a stand-in command: plain token, JSON with an expiry, a failure, silence for 30 s, a token in its error text, a 401 and then a new token, Stop.
- **Acceptance:** the plan's second and third points.
- **As built (2026-12-28, `c440b54`):** `auth.type = token_command` with `auth.command`, a list of words. `core/inference/token_command.py` runs it, reads what it prints and keeps the token in memory.
  - `client._signature` gets the token where it gets a key, so Stop works. Requests at the same time share one run. After a 401 a token that was made before the request is renewed once; one that the command has only just printed isn't, and neither is one after a 403.
  - It reads the token alone, JSON with `token` and `expires_at`, and what `az account get-access-token` prints without `--query` (`accessToken`, `expires_on`).
  - After 30 s the command is ended with the programs that it started. It gets the user's environment without the library folders of Qube's bundle and of llama.cpp, and a few more folders for programs, such as Homebrew's.
  - A failed command is `NoKey`, not `AuthRejected` as the brief said: nothing was sent, and the connection test would otherwise say that the server answers. Its standard error is shown to the user, masked and cut to 300 characters. The log gets the program's name and the exit code only, because such a text can hold an account's name.
  - **CD68:** a command runs only after a yes, which holds for the command, the server, the proxy and the certificate file. What the user types and saves is a yes. For any other one, such as a restored one, Qube shows the command before the first message or Test connection, and asks. The yes is in `~/.qube/secrets/inference.json`, which no backup takes. A background job never asks: it fails and says so.
  - A command with a line break, an invisible character or more than 1,000 characters isn't used, so that the question shows all of it.
- **Checked:** 63 new tests with a made-up command and the made-up server; 69 breakages, all caught, seven only after tests were added. Two older tests changed: one used `token_command` as a sign-in that Qube doesn't know yet, the other lists every field. Suite: 26,897 JUnit tests, 2 known failures. 0 of 128 prompt goldens changed; the five help checks pass.
- **Not checked:** `gcloud` and `az` themselves, and a run on Windows (`az.cmd`, no console window) or macOS.
- **Open:** on screen at the end of Phase 2.

**C17 — The Think toggle for external connections** (rest of the old C14).

- As designed in §5.10, Phase 2.
- **Acceptance:**
  - Think appears once the model was seen to think, and not for one that always does.
  - On and off change the request, and are reflected in whether reasoning appears.
  - Deep research synthesis honours Think on external.

**Brief (2026-12-28): C17a — the chat turn can go without thinking.** Size M. Nothing on screen yet.
- **Change and why:** CV11, CV82, CD18, CD60. The turn takes a wish, on or off, when it starts. Until C17b no one gives one, and every request stays as it is.
- **Measure first, on the LAN machine:** C11b's 100 made-up questions to Qwen3.5 4B once more, with thinking off. The answers with thinking are there already. Counted: when the answer begins, and how many of the 10 sums and 10 programs are right. About 26,000 tokens: 5 to 6 minutes one after another. With the numbers the owner settles CD59.
- **Rules:**
  - **Off**, for a model that was seen to think: the switch that is known to work goes along, or the first one that isn't refused. It gets no extra room for thinking.
  - If it thinks all the same, the reply is shown as today, and the model counts as one that always thinks until Qube closes (`_always_thinks`).
  - **On:** nothing is sent. The model thinks by itself, or it wouldn't be known to.
  - Off with a switch that is known to work, and a whole reply that arrives as reasoning: that is the answer (CD48's rule for helper jobs; CD60).
- **Touches:** `thinking.py`; `workers/llm_worker.py:1525–1565, 6315–6372`; `stream_consumer.py:74–110`; `telemetry.py` (the wish, and whether it was followed).
- **Leaves alone:** helper jobs (C11a); a turn without a wish.
- **Depends on / unblocks:** — / C17b, C17c.
- **Assumptions to check first:** on vLLM, whether an answer without thinking can land in the field for reasoning.
- **Risks:** a refused switch costs one more request, once for each model. The wish belongs to the turn: a click during the reply counts from the next one on.
- **Tests:** fake models that honour the first switch, the second, none, or refuse them; one whose thinking looks like the answer (CV18); C7c's 56 streams without a wish.
- **Acceptance:** without a wish, the raw requests and all signals are identical. With "off", a model whose switch works shows no thinking in 20 of 20 live turns, on two servers.
- **As built (2026-12-28, `4bc13c1`):** `generate_response(..., think=None)` takes the wish; `True` and `None` send the same.
  - The interface became `switches_for`, a list instead of one switch: the first may be refused, and the turn then needs the next.
  - Until a switch has worked once, its reply is a try: thinking makes Qube leave it and ask with the next one, and nothing of it is shown. A switch known to work streams at once. If it thinks all the same, its reply is shown, and the model counts as one that always thinks until Qube closes.
  - When a known switch brings nothing but thinking, the next one is tried, then the request goes out without any and with room for thinking. So the user always gets an answer.
  - Thinking that the server only counts (`reasoning_tokens`) also means that the switch doesn't work.
  - The record has `think` and `thinking_off`, only for a turn with a wish.
- **Measured (Qwen3.5 4B on vLLM, made-up questions, `../qube-scratch/inference/c17a`):**

  | | Without thinking | With thinking |
  |---|---|---|
  | First word, median (100 everyday questions) | 0.09 s | 39 s |
  | Tokens for these 100 | 25,451 | 409,687 |
  | Without an answer | 0 | 6 |
  | Sums / programs right | 9 / 10 of 10 | 10 / 10 of 10 |
  | 40 harder questions right | 35 | 39 |
  | First word on those, median | 0.09 s | 37 s, at most 138 s |

  - The harder ones (sums of several steps, dates, order in a queue, counting letters, products, reading a program) have one right answer each. Without thinking, 3 of the 5 mistakes are counted letters and 2 are programs read wrong. With it, one letter count is wrong.
  - Each question was asked once, so a difference of 4 in 40 is a hint, not a proof. The runs weren't equally busy: the harder questions went out four at a time.
  - No answer without thinking landed in the field for reasoning: 0 of 170 on this model, 0 of 130 on Qwen3 4B.
- **Checked:** 38 tests; 32 breakages, all caught. Without a wish, 108 raw requests (72 cases) and the signals of the 56 streams are identical to `2990957`. With "off", 20 of 20 live turns without thinking on vLLM (Qwen3 4B) and 20 of 20 on Ollama (`qwen3:0.6b`). Suite: 26,485 JUnit tests, the 2 known failures; 0 of 128 goldens changed.

**Brief (2026-12-28): C17b — the Think button for external servers.** Size M.
- **Change and why:** CV11, CD59. The button shows when the chosen model was seen to think and isn't known to do so always.
- **Touches:** `ui/views/conversations_view.py:5698–5765, 5039`; the calls of `refresh_think_toggle` (after a reply, a new model, another connection); `workers/llm_worker.py:2970–3100, 3135–3246` (Deep Research's report; `reasoning_skipped="external"` goes); `ui/onboarding/tours/conversations.py:170–180`, which says "on the Internal Engine"; four help pages.
- **Leaves alone:** the button on the built-in engine.
- **Depends on / unblocks:** C17a, CD59 / —.
- **Assumptions to check first:** the report's thinking can be saved with it, as on the built-in engine (S63).
- **Risks:** today every external report thinks where its model does; from now on it follows the button. Nothing is asked of a server to draw the button. The first reply of a new model comes before Qube knows that it thinks, so the button appears after it.
- **Tests:** the main window with each engine, in one process; a change of model, of server and of engine; the report with Think on and off; both themes.
- **Acceptance:** the plan's three points. On screen with Ollama and one LAN server.
- **As built (2026-12-28, `80dcade`):** `LLMWorker.may_choose_to_think()` decides whether the button shows, from what is known; no server is asked. `app_settings.is_think_on()` is the setting on both engines. Every way of asking passes it on: typed, spoken, and again after a blocked web search.
  - The button is drawn anew after each reply and report, and when the engine, the server or its model changes, also from the settings file.
  - Deep Research's report follows the button through `thinking.ask_without`. With Think off, a report that the model thought about all the same is kept, since it took minutes.
  - With Think on, the thinking comes back with the report and is saved above it, as on the built-in engine. A report of a model that thinks has 4,096 tokens of room for that, as a chat has; until now its limit held both.
  - `reasoning_skipped="external"` is gone: with Think on and no thinking, it is `"model"`.
- **Found on the way:** Stop while a switch was being tried marked the model as one that always thinks, until Qube closed. Fixed for the report and for the chat turn of C17a.
- **Checked:** 41 new tests (21 for the button, 20 for the report and Stop); 37 breakages, 36 caught; the last one changes nothing, since no request goes out after Stop. Live on vLLM (Qwen3.5 4B): a short report took 1.2 s with Think off and 59 s with it on. Turns without a wish still send the same 108 raw requests. Suite: 26,526 JUnit tests, the 2 known failures; 0 of 128 goldens changed; the five help checks pass. Help 1.0.57 (1.0.56 is C15a's, in #154).
- **Tests that changed:** those of the report assumed that it always thinks first. They now say so with Think on; Think off has tests of its own.
- **Open:** on screen (the owner).

**Brief (2026-12-28): C17c — models that think only when asked.** Size S.
- **Change and why:** CV82. On vLLM, some templates keep thinking off until the request switches it on. Such a model never shows any, so C17b's button would never appear.
- **Rules:** Test connection sends one more short request with `chat_template_kwargs: {"enable_thinking": true}` when the reply showed no thinking. If some comes now, that is kept (`thinks_when_asked`), and the button's "on" sends the field. `reasoning_effort` isn't used for "on".
- **Touches:** `connection_check.py:300–320`, `thinking.py`, the test's texts.
- **Leaves alone:** Ollama and LM Studio, which need no such switch or can't be told this way.
- **Depends on / unblocks:** C17a, C17b / —.
- **Assumptions to check first:** Gemma 4's template keeps thinking off by default: **confirmed on 2026-12-28** (CV87). It needs a server with such a model; without one the stage waits. Gemma 4 E2B (10.2 GB of weights) should fit the LAN machine; E4B (16 GB) doesn't.
- **Tests:** a fake model that thinks only when asked; one that refuses the field; one that ignores it.
- **Acceptance:** the test finds it in one more request, and on and off change what comes back.
- **As built (2026-12-28, `9472bfb`):** `thinking.WHEN_ASKED` holds both names (CV87), and `asks_for(facts, wanted)` says when they go along. The request asks for a sum (CV88).
  - With Think off, or without a wish, nothing is sent and nothing is tried.
  - A server that refuses the question is asked again without it, and the fact is forgotten once that works. It is also forgotten when the model thinks without being asked: the server was started with thinking on.
  - After a reply that is nothing but thinking, the next request simply doesn't ask for it.
  - Only Test connection finds such a model. The help says so, and that the test sends a few short texts. The status line says "can think before it answers", the report "only when asked".
- **Checked:** 28 new tests; 38 breakages, all caught, one only after a test was added. Two older tests that count the connection test's requests and steps have one more of each. Live on vLLM with Gemma 4 E2B: the test finds it, 5 of 5 turns think with Think on and 0 of 20 with it off, and the report follows. Turns without a wish still send the same 108 raw requests. Suite: 26,554 JUnit tests, the 2 known failures; 0 of 128 goldens changed; the five help checks pass.
- **Not checked:** Granite 3.2 and DeepSeek-V3.1, and any server but vLLM. A model whose thinking arrives as plain text isn't recognised.
- **Open:** on screen (the owner, at the end of Phase 2).

**C17d — the Think button without a chosen model** (CV98; agreed 2026-12-28). Size S.
- **As built (2026-12-28, `f037e67`):** Qube keeps the name of the model that the server had loaded last, beside what else it learned (`learned.loaded_model`; `ConnectionStore.learn_loaded`, `loaded_model`). A turn and Test connection save it, only for a connection without a chosen model, and a new address forgets it. `may_choose_to_think` uses it while no turn has asked since the start. Nothing else does, and no request is added. When the server has another model by then, the button follows after the next reply.
- **Checked:** seven new tests in `tests/test_inference_think_button.py`, one with four cases; 11 of 11 breakages were noticed, one after a test was added; the full suite: 27,018 tests, the 2 known failures; the CI imitation. Live on llama-server: no button before the test, one after it, and one after a chat and a new start.
- **Open:** on screen (the owner, at the end of Phase 2).

**C18 — Helper model** (was C16).

- `helper_model` is used for memory extraction and deep research decomposition. Synthesis stays on the main model (CD31).
- **Acceptance:** each task's requests carry the right model.

**Brief (2026-12-28): C18 — a smaller model for background jobs.** Size S.
- **Change and why:** CD31. For gateways with several models, where the chat model is dear or slow. Phase 1's gate had 132 of 132 memory jobs right on the chat model, so nobody needs it for quality: last in the order (CD67).
- **Touches:** `connections.py` (`helper_model`), `workers/llm_worker.py:822–840, 2901–2968`, `connection_dialog.py`, the report.
- **Leaves alone:** the report of Deep Research and every chat turn. Empty means the chat's model, as today.
- **Depends on / unblocks:** C17b (same functions) / —.
- **Assumptions to check first:** what is learned is kept for each model already (CD7). The window isn't: a job must not be fitted to the chat model's.
- **Risks:** Ollama and LM Studio may unload the chat model to load the helper, and the next message waits for it. The field says so for these two.
- **Tests:** each task's request names the right model; two models with different windows and switches; a helper that is gone from the server gives one clear line in the log, and the chat goes on.
- **Acceptance:** the plan's.
- **As built (2026-12-28, `06fdad0`):** `InferenceConnection.helper_model`, empty by default. In `LLMWorker.generate`, memory extraction and decomposition go on with a copy of the connection that names it (`_with_helper_model`), for that job only: the job has a `_Server` of its own, so what the chats know about their model stays as it is. The copy has the helper's own window, from the server or learned; the user's `context_tokens` is for the chat's model. Learned facts were kept by model already.
  - The dialog: **Model for background jobs** under **More options**, with the same **Choose…** as the model, and a line for Ollama and LM Studio that the next message may wait. It isn't called "helper model" there, for that is what Qube calls the sidecar.
  - Added to the brief: Test connection says when the server doesn't list it, without a request to that model (`helper_not_listed`), because a job that fails is only in the log. The log's warning names the model for every helper job. The connection report has a line for it.
  - The built-in connections don't have the field, as they have none of the others. The help says to add the server as a connection of one's own.
- **Checked:** `tests/test_inference_helper_model.py` and three tests of the dialog; 30 of 30 breakages were noticed, one after a test was added; the full suite: 27,008 tests, the 2 known failures; the CI imitation, the five help checks (1.0.67), and 0 of 128 prompts changed. Live on the owner's vLLM with a made-up name on either side: both jobs reach the helper, the report doesn't; a helper that is gone gives one warning, and the chat goes on.
- **Not checked:** two real models on one server; how well a small model finds memories (Phase 1's figures are for the chat's model).
- **Open:** on screen (the owner, at the end of Phase 2).

**C19 — Experiment: large-context profile** (CD26).

- As designed in §5.19; ship only on the decision rule.
- **Acceptance:** results recorded in §13 with the data; the owner decides from them.

**Review (2026-12-28): not now (CD66).**
- **There is nothing to measure with yet (CV86).** The question set of §7.6 doesn't exist, nor do its labels. The parts do: the documents in `eval/fixtures`, the citation scorer, and a way to run whole turns. A set of about 40 questions with their expected points is a stage of its own, size M.
- **What the test machine can run:** 16 GB of graphics memory and 64 GB of RAM. A 30B mixture-of-experts model in 4 bits takes about 19 GB (from memory, not checked), and its context of 32k about 3 GB more (48 layers, 4 key/value heads of 128, 16 bits), so about a third runs on the processor. A 70B model would run mostly there.
- **How long:** 40 questions, four variants, twice each: 320 replies, one at a time. With about 5,000 tokens in and 400 out, that is **2 to 6 hours**, if the machine reads 150 to 500 tokens a second and writes 15 to 40. Those speeds are assumptions; ten requests would replace them by facts.
- **What it would prove:** little. Such a model has only about 3B of its 30B parameters at work for each token, and the question is what a company's 70B or larger model does with more text. A hosted model, asked with the same made-up questions, would answer that better: about 1.7 million tokens in all, with a key from the owner.
- **When to come back:** once somebody uses Qube with a large model and a large window, or when the question set is built for another reason.

**C20 — Experiment: cache-friendly layout** (CD26).

- As designed in §5.19; Q14's measurement first.
- **Acceptance:** results recorded in §13 with the data; the owner decides from them.

**Review (2026-12-28): not now (CD66).**
- **The condition is met:** the first message changes on 77 % of the turns, far above 20 % (Q14).
- **The remedy isn't enough (CV84).** Steady instructions alone would raise the share a cache can keep from 8 % to 38 %, for in a longer chat the ten-message history loses its oldest message on every turn. Only both together give 87 %, and the second changes what the model sees of every long chat.
- **There is little to gain where it can be measured:** on vLLM the first piece came after 0.1 s without it. OpenAI and Azure cache nothing under 1,024 tokens; these prompts had about 500 in the median and 1,500 at most, by Qube's rule of thumb of 4 characters. The gain would show with long prompts on a busy server.
- **The risk is real:** instructions would move from the system message into the question, for every remote model.
- **When to come back:** when `cached_tokens` and the time to the first piece (C14) show long waits on a real server. Together with C19, whose longer prompts would change these numbers.

### Phase 3 — Managed configuration and governance (C21–C23)

#### Phase 3 kick-off review (2026-12-28, code reference `100ee07`)

**Result.** Phase 3 is still right, in nine small stages. Nothing of it exists yet: no code reads a policy, and the Team features are declared but unused (CV16 holds). Eight findings are new (CV99–CV106). Three of them would have made the design unsafe or without effect: on Windows any user could have planted a policy (CV99), and every user could have switched one off (CV100, CV102). Eleven decisions came out of it (CD70–CD80, §4.1; agreed the same day). **Not checked:** a real Windows or macOS computer, and a real device-management tool.

**Questions:**

| Q | State |
|---|---|
| Q10 | **Closed:** Qube ships no Flatpak. AppImage and the packages read `/etc` directly |
| Q17 | **New:** whether macOS puts a profile for one user (not for the computer) in another folder. Not confirmed from a source. The guide asks for a profile for the computer; somebody with a managed Mac has to try it |

**Measured or read for this review** (no network, no model; `../qube-scratch/inference/phase3_review/probe.py`):

| What | Result |
|---|---|
| The engine setting after the first start | Always saved as `internal`, whether the user chose it or not (CV101) |
| The address `https://gw.example.com/team-a/../team-b/v1` | Saved as typed, sent to `/team-b/v1` (CV104) |
| A connection id that only a policy knows | Without the policy Qube falls back to LM Studio, and the entry isn't listed. "Reset this page" keeps what was learned and chosen for it |
| Loading the settings, licence and connection code before Qt | 8 to 24 ms for each module, no Qt: a policy can be read before anything else |
| Where a Team licence is | Only in `~/.qube/license.json`; Settings has a button that removes it (CV102) |

**Order:** C21a, C21b, C21c, C21d, C22a, C22b, C22c, C23a, C23b, then the gate. C22a needs only C21a. C23a can run beside C22b. The others share the connection store, the client or Settings: one after the other.

**Interfaces fixed by this review:**

| Interface | Made in | Used by |
|---|---|---|
| Package `core/policy/`, without Qt and without `core.app_settings`, which reads it. Not in `core/inference/`: certificates and first-run models need it too | C21a | All |
| `policy.current() -> Policy`, read once and kept; `policy.state()`: where it came from, its error, the keys that were ignored | C21a | All |
| `Policy.trusted`: only an administrator can have written it (CD70) | C21a | C21b, C22c |
| `policy.managed(id) -> ManagedConnection or None`, with `.connection`, `.locality_label`, `.consent_given`; `InferenceConnection.managed` (from the id); ids `managed:<id>` | C21b | C21c, C22b, C22c |
| `policy.restrictions() -> Restrictions`: empty without the licence | C22b | C22c, C23a |
| Error kind `PolicyBlocked`; `restrictions().problem_with(connection) -> Problem or None` | C22c | The report, Test connection |
| `client.stream_chat(…, task=)`, `.complete(…, task=)`, `.get_json(…, task=)` | C23a | — |

**Common to every brief below:** as in Phase 2's review. In addition: **without a policy nothing changes**, on either engine, and requests stay byte-identical. The tests never read the computer's own policy (a fixture in `tests/conftest.py`). Qube never writes a policy. Unless a brief says otherwise, **rollback** is to revert the commit, later stages first; settings written meanwhile are ignored by older builds (measured above).

**C21 — Managed configuration and provisioning (free)** (was C17, plus CD14).

- Loading from every channel in §5.16, and validation.
- Managed connections are read-only, but for the user's own key and a model that the policy leaves open (CD72).
- Also covers `default_connection`, `locality_label`, consent given in advance, token commands, `network.use_system_certificates` and `bootstrap.model_source_dir`. `attribution` waits (CD78).
- **Acceptance:**
  - Fixture policies cover every key and every channel: registry through a `winreg` fake, managed prefs through a plist fixture.
  - Qube never writes any policy source.

**Brief (2026-12-28): C21a — read and check a policy.** Size M.
- **Change and why:** Qube finds the policy, checks it and keeps it. Nothing uses it yet but one line in the log. CD70, CD71; CV99, CV100.
- **Touches:** new `core/policy/sources.py` (the channels), `core/policy/document.py` (`Policy`, validation), `core/policy/__init__.py` (`current`, `state`); `qube_entry.py:22` (reads it before `system_certificates.apply()`; new `--check-policy`); `core/logging_bootstrap.py` (the line, once the log is open); `qube.spec` (hidden imports); `tests/conftest.py`.
- **Rules:**
  - Addresses, sign-in, proxy and files are checked by the functions that check the user's own (`clean_address`, `checked_auth`, `checked_choice`), so both follow the same rules.
  - An error names the key and what is wrong. It never repeats a value: a command can name an account.
  - A file is opened once; owner and rights are read from the open file and its real folders, so a link can't deceive.
  - A file on a share that doesn't answer must not hold up the start: 5 s at most.
  - `Qube --check-policy <file> <result.txt>` checks a file and writes the result. A Windows program without a console can't print.
- **Leaves alone:** settings, connections, requests.
- **Depends on / unblocks:** — / all others.
- **Assumptions to check first:** `winreg` reads `HKLM\SOFTWARE\Policies` for an ordinary user (CI on Windows, with a key of the test's own); a plist from a profile keeps lists and yes/no values (fixture made with `plistlib`; a real Mac stays open).
- **Risks:** a broken policy must never stop the start (any exception = no policy, with a message). A tester's own `/etc/qube/policy.json` must not reach the tests.
- **Tests:** `tests/test_policy_sources.py`: each channel, their order, owner and rights (faked `stat`), a share that hangs, a broken file. `tests/test_policy_document.py`: every key, right and wrong; unknown keys; an unknown schema version.
- **Acceptance:** every key and channel covered; each wrong value makes the policy invalid with a message that names its key; the start without a policy isn't measurably slower.
- **As built (2026-12-28, `a3c5d049`):** the package `core/policy/`: `sources.py` finds the policy, `document.py` checks it, `policy.state()` and `policy.current()` give it. Nothing but the log uses it yet.
  - `connections.checked_field` and `FIELD_DEFAULTS` are the store's own checks, now with public names. A new field of a connection is a key of the policy at once, and a test asks for its place in §5.16.
  - Stricter than for the user's own connections: a value of the wrong kind, an unknown server type, `null`, a path that isn't whole, a key that is there twice, and an invisible character in a name each make the policy invalid.
  - What a sign-in doesn't use, such as a key written into the policy, is named and not used.
  - JSON may be UTF-8 or UTF-16, with or without a mark at the beginning, as Windows' tools write it. A file is read up to 1 MB.
  - On macOS the groups `wheel` and `admin` may write a folder, because the system sets some up like that.
  - **Different from the brief:** the line in the log is written from `main.py`, where the log is opened. `qube.spec` needs nothing, since every module is imported by name. `allowed_base_urls` is only checked for being a list of texts: C22c reads the rules. `ManagedConnection` holds the place's name and the consent beside the connection.
  - **Checked:** 133 new tests; 49 of 49 deliberate breakages noticed; `Qube --check-policy` run for real; the start takes 16 to 22 ms longer without a policy, 46 ms with one; 0 of 128 prompts changed; the CI imitation passes. Full suite: 27,152 tests, only the 2 known failures.
  - **Not checked:** a real registry (a test for it runs in CI on Windows), a real Mac, a packaged build.

**Brief (2026-12-28): C21b — managed connections.** Size M.
- **Change and why:** the policy's connections are there, can be used, and can't be changed. CD3, CD72, CD74.
- **Touches:** `core/inference/connections.py:45` (two fields), `:243–330` (`all`, `find`, `active`, `update`, `remove`, `set_model`, `reset`); `consent.py:36–62`; `token_command.py:85`; `core/settings_section_reset.py`.
- **Rules:**
  - The policy wins over an entry with the same id in the settings. The settings hold only what Qube learned, and the user's model where the policy names none.
  - "Reset this page" forgets both, as for the built-in ones (CD50).
  - `update` and `remove` refuse a managed connection. The user's key stays possible: `secrets` doesn't change.
  - Consent given in advance and a command without a question need `Policy.trusted`. They are never written into the settings, so they end with the policy.
- **Leaves alone:** the user's own and the built-in connections; the windows.
- **Depends on / unblocks:** C21a / C21c, C21d, C22.
- **Assumptions to check first:** nothing else saves whole connections (checked: only the store calls `set_inference_connections`).
- **Risks:** the user's key goes to another server when the policy changes the address. That is meant (a server moves), and only an administrator can do it. With a policy from the variable it is the user's own doing.
- **Tests:** `tests/test_policy_connections.py`; the existing store tests unchanged.
- **Acceptance:** a turn, a helper job and Test connection work on a managed connection against the fake server; an edited settings file can't change its address; a backup holds nothing of it but what was learned.
- **As built (2026-12-28, `e638d184`):** the store lists the policy's connections first, then the built-in ones, then the user's own.
  - `policy.managed(id)` gives the policy's part. `InferenceConnection.managed` is read from the id, and the settings can't make up such an id. The place's name stays in `ManagedConnection`, so neither is a new field.
  - **Not in the brief:** when the policy gives a connection another address, what was learned and the user's model belong to another server, and are forgotten. The settings keep a mark of the address for that, not the address.
  - A model that the policy names stays, whatever is chosen. The user's earlier choice is kept, and counts again when the policy leaves the model open.
  - Consent and command count for exactly the policy's address and command, and are written nowhere. Without a trusted policy Qube asks, as for the user's own.
  - When the policy is gone, Qube uses LM Studio. When it comes back, so does the choice.
  - **Until C21c** the connection dialog shows managed connections as if they could be changed, and saving one fails.
  - **Checked:** 17 new tests, three of them with a chat, a helper job and Test connection each (key from a variable, the user's own key, a command); 22 of 22 deliberate breakages noticed; the CI imitation passes with all 1,737 connection and policy tests; 0 of 128 prompts changed. Full suite: 27,169 tests, only the 2 known failures.

**Brief (2026-12-28): C21c — what the user sees.** Size M.
- **Change and why:** the user can tell what their organisation set up, and why something can't be changed. CD13, CD71, CD74.
- **Touches:** `ui/views/settings/connection_dialog.py:470–545` (`_show`, `_sync`, as for built-in ones, with key and open model editable); `external_model_row.py`, `ui/external_model_menu.py` (no other model when the policy names one); `handlers/ai_models.py:162` (provider menu); `sections/advanced.py:34` (certificates switch); `privacy_policy.py:162`; `report.py`; a notice at the top of **AI & Models**; a new turn-notice kind for the first message.
- **Rules:**
  - Three texts for the notice: set up by {organisation}; the policy has an error and isn't used; a policy was found that anybody could have written, and isn't used.
  - Before the first message to a server with consent given in advance: one line in the chat, once for each server and address (CD13's banner).
  - The report says that there is a policy, its channel and its error. Not the organisation's name.
- **Depends on / unblocks:** C21b / C22b.
- **Risks:** the organisation's name and labels are shown as plain text, on one line, cut at 80 characters.
- **Tests:** window tests in light and dark, in CI's order; `tests/test_inference_report.py`; pictures for the owner.
- **Acceptance:** no field of a managed connection can be edited but the two; each state of the policy shows its text; without a policy the pages look as before.
- **As built (2026-12-28, `a3cd89a7`):** the connection window, the Model row, the toolbar's menu, the certificates switch, a notice on top of AI & Models (`ui/views/settings/policy_notice.py`), the report, and a line in the chat.
  - **The window** says who set the connection up and what the user may still do. Saving writes only the model, and the key where keys go. The key's field is there only when the policy says nothing about where the key comes from.
  - **A model that the policy names** is the only entry in the toolbar's menu, and the button in Settings is off. Messages that say "choose another model" say who chose it instead.
  - **The line in the chat** comes once for each server and address, also over restarts: the settings keep `told` beside the mark of the address. It names the token command, too, when Qube runs one without asking.
  - **`locality_label`** stands in place of "on the internet", but only from a trusted policy.
  - **Moved here from C21d:** `get_use_system_certificates` asks the policy first. Else the switch would have shown what didn't count yet.
  - **The notice** names up to three problems; the report has up to ten.
  - **Checked:** 32 new tests, in light and dark; 49 deliberate breakages, all noticed after one test was made stricter; the CI imitation passes; 0 of 128 prompts changed; pictures looked at. Full suite: 27,201 tests, only the 2 known failures.
  - **Not checked:** the screens by hand; the owner's list for the end of the phase.

**Brief (2026-12-28): C21d — before the first start.** Size S.
- **Change and why:** a new computer is ready for the company's server without a question that only IT can answer. CD73; CV94, CV101; the key that CD63 promised.
- **Touches:** `core/app_settings.py:1173–1223` (engine at the first start); `core/bootstrap_model_folder.py:27`; `connections.py` (`active`, `choose_if_none`); `ui/bootstrap_consent_dialog.py:1336` (**I use my own server** as the suggested choice, named after the organisation's server).
- **Rules:**
  - A new installation with `default_connection` starts on the external engine with that server.
  - An installation that has been started before keeps its engine. If it uses External and no server was ever chosen, it gets the default.
  - `QUBE_MODEL_SOURCE_DIR` comes before the policy's folder, for tests by hand.
- **Depends on / unblocks:** C21b / the gate.
- **Tests:** `tests/test_policy_first_start.py`: new, used before with either engine, default gone from the policy.
- **Acceptance:** a first start with a policy downloads only the search models, from the policy's folder, and the first message goes to the default server. Somebody on the built-in engine stays there.
- **As built (2026-12-28, `5f15a671`):** `policy.default()` is the connection for whoever has not chosen one; `ConnectionStore.fallback()` gives it, else LM Studio.
  - **The default isn't saved as a choice**, so it follows the policy. A chosen server stays, and so does LM Studio. When the organisation takes back a managed one that was chosen, the default takes its place.
  - **A new installation** is one without a saved engine whose first start was never finished. So "Reset this page" doesn't move anybody: it goes back to the built-in engine, as for all users.
  - **The first window** names the organisation and suggests its server (**Use {label}**, the main button). Whoever downloads a chat model there instead uses the built-in engine.
  - **Afterwards** Settings opens only when the server needs a key or a model from the user.
  - **The folder with models** can come from the policy; the variable comes first. Errors say which of the two it was.
  - **Checked:** 31 new tests, one of them a copy of the search models from the policy's folder without internet; 30 of 30 deliberate breakages noticed; 0 of 128 prompts changed; pictures looked at. The CI imitation passes but for `test_the_record_shows_the_first_try` (C17a), which compares two times without any slack and missed by 2 ms on the busy computer; 7 of 7 alone. Full suite: 27,232 tests, only the 2 known failures.
  - **Not checked:** a first start by hand, a real share, a packaged build.

**C22 — Enforcement (Team)** (was C18).

- `engine`, `allow_user_connections`, `require_tls` and `allowed_base_urls`, enforced in the client and in the UI, gated by `has_feature` (CD15, CD76). `allow_http_hosts` permits and is free (CD75).
- **Acceptance:**
  - With a Team licence fixture, a URL that isn't allowed is refused in the UI and in the client, even when injected into `settings.json`.
  - Without the licence, the warning appears and nothing is enforced.

**Brief (2026-12-28): C22a — the organisation's licence in the policy.** Size S.
- **Change and why:** without it, enforcement can't be rolled out, and the user can end it with a button. CD77, CV102.
- **Touches:** `core/licensing/store.py:121` (`get_active_license`: the policy's first), `:215` (`license_summary`); `ui/views/settings/handlers/licensing.py` (shown as the organisation's; can't be removed).
- **Rules:** the policy has the licence as its serial (`QUBE1…`), checked as an imported one is. Only from a trusted policy. An expired or wrong one counts as none, and Settings says so. The user's own licence stays saved, and counts where the policy brings none.
- **Leaves alone:** the licence's format, its signature, all other Pro and Team features.
- **Depends on / unblocks:** C21a / C22b.
- **Risks:** everybody on that computer can read the serial. It is a signed statement and gives access to nothing; the guide says so.
- **Tests:** `tests/test_license_store.py`, with a key made for the tests.
- **Acceptance:** the Team features are on with only a policy present, and off when its licence has expired.
- **As built (2026-12-28, `8da4eeb9`):** `get_active_license` and `license_summary` ask the policy first (`_organisations_license`). Nothing of it is written to the device.
  - **Settings → License** says who set the licence up. The key's field, importing and removing are off while it counts: another licence wouldn't count beside it.
  - **One that doesn't count** (expired, changed, not readable, or from a policy for trying out) is named with the reason, above what the user's own licence says. That one counts then.
  - **Tests** are in a file of their own, `tests/test_policy_license.py`.
  - **Checked:** 12 new tests, with a key made for them; 15 of 15 deliberate breakages noticed; the CI imitation passes; 0 of 128 prompts changed. Full suite: 27,244 tests, only the 2 known failures.
  - **Not checked:** a real licence; the page by hand.
  - **As before:** Qube looks at the date when it starts, so a licence that expires while Qube runs counts until the next start.

**Brief (2026-12-28): C22b — the engine and the user's own servers.** Size M.
- **Change and why:** `engine` and `allow_user_connections`. CD76.
- **Touches:** `core/app_settings.py:1173, 1180`: one place decides, and 40 readers follow; `workers/llm_worker.py:7483`; `connections.py` (`add`, `active`); engine selector (`handlers/voice.py:574`), connection dialog, first start.
- **Rules:**
  - What isn't allowed is hidden or disabled, with the reason. The user's own servers stay in the settings, unused, and come back with the policy's end.
  - With `engine: external` and nothing allowed to use, a message says so. Qube never falls back to an engine or server that isn't allowed.
  - Without the licence: §5.16's sentence in Settings, a line in the log.
- **Leaves alone:** helper model, search, voice: they stay on this computer in both modes (CD5).
- **Depends on / unblocks:** C21c, C22a / C22c.
- **Assumptions to check first:** nobody reads the engine past `get_engine_mode()` (checked: only `app_settings` reads the key; the worker keeps a copy of its own).
- **Tests:** `tests/test_policy_restrictions.py`; both engines, with and without licence, changed settings file while Qube runs.
- **Acceptance:** neither the UI, nor the settings file, nor a restored backup gets another engine or an own server into use.
- **As built (2026-12-28, `c66971f7`):** `core/policy/restrictions.py` decides, and everything asks it when it matters.
  - **The engine:** `get_engine_mode` returns the policy's. While there is one, `set_engine_mode` saves nothing, so the user's choice comes back with the policy's end.
  - **The user's own servers:** the connection store doesn't find them, and refuses new ones. When one was in use, the policy's default is used, else LM Studio's.
  - **LM Studio and Ollama on this computer** don't count as the user's own: they come with Qube. `allowed_base_urls` (C22c) can shut them out.
  - **The client refuses before each request** (`_refuse`), Test connection's and the list of models included, whatever its caller believes. The failure is `NotAllowed` and says who decided.
  - **Settings:** the engine's menu is off, with the reason. The notice on top of AI & Models lists what counts, or that a Team licence is missing. **New** in the connections' window is off, and so is the replay of the built-in engine's tour. A licence that is entered or removed takes effect at once.
  - **The first start:** with only servers, no chat model is offered. With only the built-in engine, the button for a server is gone.
  - **`Qube --check-policy`** names the licence's tier and its end, or why it doesn't count, and says when the restrictions lack one. The exit code still only says whether Qube can use the file.
  - **Moved to C22c:** the message when `engine` is `external` and nothing may be used. Until there are address rules, LM Studio and Ollama always may.
  - **Checked:** 51 new tests; 48 of 48 deliberate breakages noticed, after tests were added for five that weren't at first; the CI imitation passes; 0 of 128 prompts changed; pictures looked at (one showed a button that had lost its look, fixed). Full suite: 27,295 tests, only the 2 known failures.
  - **Not checked:** the screens by hand; a restored backup as such (it is a settings file, and that is tested); a real licence.

**Brief (2026-12-28): C22c — which addresses may be used.** Size M.
- **Change and why:** `allowed_base_urls`, `require_tls`, `allow_http_hosts`. CD75, CD80; CV103, CV104.
- **Touches:** new `core/policy/addresses.py`; `client.py:59, 213` (`may_ask`, `_refuse`: for every request, Test connection's too); `locality.py:76` (`check_url`); `errors.py:182`; `connection_check.py:149` (step "address"); the dialog on saving; `connections.py:clean_address` (dots in the path, for everybody).
- **Rules:** CD80's. What is matched is the connection's address, not each page's, because servers have pages beside `/v1` (`/props`). A managed connection has to match, too. `[]` allows none.
- **Depends on / unblocks:** C22b / C23a.
- **Risks:** a pattern that looks right and allows too much. So anything that can't be read exactly makes the policy invalid (`*` inside a host, a user name, a query).
- **Tests:** `tests/test_policy_addresses.py`: a table of patterns and addresses, among them other ports, capital letters, IPv6, a dot at the end, `..` and `%2e`, `example.com.evil.example`, `notexample.com`.
- **Acceptance:** C22's, and no request reaches a fake server that isn't on the list, for every kind of request.
- **As built (2026-12-28, `3ce30857`):** `core/policy/addresses.py` reads a rule and compares it with a connection's address.
  - **A rule that can't be read exactly** makes the policy unusable, as any wrong value does (CD71). `*` stands only for the port, or in front of the host as `*.`. Hosts are compared as they are asked for: small letters, no dot at the end, short IPv6 addresses, other scripts as `xn--…`. A test compares this with what `httpx` makes of the same address.
  - **Exact also means:** `http://localhost:*` doesn't cover LM Studio and Ollama, whose connections use `127.0.0.1`. The guide (C23b) has to say so.
  - **Connections that don't fit** aren't offered. They stay saved, as with C22b's. When the chosen one doesn't fit, `fallback` is used, and the client refuses that too if it doesn't fit.
  - **When none is allowed,** the chat, Settings and the notice say so and send the user to whoever looks after the computer (moved here from C22b).
  - **`require_tls`** is in `check_url`, so it holds wherever an address is judged. It doesn't concern servers on this computer, and it goes before `allow_http_hosts`.
  - **`allow_http_hosts`** turns the refusal of a public `http://` address into a warning. The user is still asked for consent. It counts only from a trusted policy, like consent and token commands: otherwise anybody could switch that protection off with an environment variable.
  - **Dots in a path** are refused for everybody, also as `%2e`, `%252e`, `..;x` or behind `%2f`.
  - **Test connection** fails at its first step, before anything is sent.
  - **For the administrator:** `Qube --check-policy` and the log name a mistake that is easy to make: a connection of the policy that its own rules shut out.
  - **Found on the way (C22b):** with own servers switched off, a test of the organisation's connection with a key just typed was refused, because such a test has an id of its own. Fixed here.
  - **Checked:** 166 new tests; 61 of 61 deliberate breakages noticed, one of them after a check was added; the CI imitation passes; 0 of 128 prompts changed; pictures looked at. Full suite: 27,461 tests, only the 2 known failures.
  - **Not checked:** a real network with public addresses inside; the screens by hand.

**C23 — Egress record (Team) and the deployment guide** (was C19, reduced per CD25).

- As designed in §5.17.
- **Acceptance:** one line per request for each task kind, and the file contains no content and no secrets.

**Brief (2026-12-28): C23a — the egress record.** Size M.
- **Change and why:** §5.17, with CD79's changes. CV105.
- **Touches:** new `core/inference/egress.py`; `client.py:110–210` (`_reply`, `_one_try`: one line for each try, bytes counted on the way); `stream_reader.py`, `_read` (hands the token counts back); all callers name their `task` (`llm_worker.py:967, 1567, 2996, 3233, 6439`; `connection_check.py:271`; `discovery.py:241`; `scenario_workflow.py:49`; `conversation_replay.py:446`).
- **Rules:** a file that can't be written never stops a chat; one line in the log says so. The model's name without its path (CV66). No wording of the server's.
- **Leaves alone:** `telemetry.py`; web search and knowledge sources, which the record doesn't cover (the guide says so).
- **Depends on / unblocks:** C22b's `restrictions()` / C23b.
- **Tests:** `tests/test_inference_egress.py`: each task, a retry, Stop, a refusal, a server that breaks off; the file searched for the chat, the key and the token.
- **Acceptance:** C23's; no measurable difference in the time to the first word.
- **As built (2026-12-28, `9d87f51f`):** `core/inference/egress.py` writes `logs/inference_egress.jsonl`: at most 10 MB, and five older files.
  - **One line for each try,** written when the try ends, however it ends: also when a field, the token counts or a token was refused and Qube asks again. A try that is still running when Qube closes gets its line then (`QubeClosed`).
  - **What never left has no line:** no consent, no key, an address that isn't allowed, a certificate file that can't be read. A try that reaches nobody has one, without a status.
  - **`request_bytes`** is the body without headers; `response_bytes` is what came over the network, so it is less than the text when the server compresses.
  - **`error_kind`** is one of the client's kinds, or `Stopped` (nobody wanted the rest), `Incomplete` (the reply ended without its end), `QubeClosed`, `Internal`. Never words of the server's.
  - **Stop while a server says nothing:** the line is written when the server speaks again or the wait runs out, with what happened then.
  - **The user is told:** the notice about the policy says that Qube keeps this record, what is in it, where it is, and that Qube doesn't send it anywhere. Backups leave it out, like all logs. It isn't in Settings → Diagnostics with the other logs, since it can't be switched off there.
  - **A file that can't be written** stops nothing; the log says so once. When Windows won't rename the full file because somebody has it open, Qube goes on in it.
  - **Without the policy** nothing is counted or written.
  - **Checked:** 32 new tests; 46 of 46 deliberate breakages noticed, three of them after tests were added; the CI imitation passes; 0 of 128 prompts changed. Time to the first word over 300 replies each from a fake server on this computer, in turns: median 1.63 ms without and 1.57 ms with the record; whole reply 8.56 and 8.40 ms. Full suite: 27,494 tests, only the 2 known failures.
  - **Not checked:** a real Windows with the file open in another program; the notice by hand.

**Brief (2026-12-28): C23b — the guide, the help and the CHANGELOG.** Size S.
- **Change and why:** an administrator can roll Qube out from it, without asking us. CD29, CD80.
- **Touches:** new `docs/managed-configuration.md`; new help page `faq/managed-by-your-organisation.md`, for users; `docs/privacy-policy.md`; `README.md`; CHANGELOG.
- **Content:** every channel with an example that a test reads and checks; what is free and what needs Team; keys through variables or a token command; CD29's variables, with their gaps (CV80); lean installs (CD28); checking a policy before the roll-out (`--check-policy`); what restrictions and the record don't do: they guard against mistakes, not against an administrator, and cover only the chat model's server.
- **Tests:** the guide's examples are run through C21a's validation; the five help checks.
- **Acceptance:** each example passes as printed.
- **As built (2026-12-28, `ed113b38`):** `docs/managed-configuration.md` for administrators, the help page `faq/managed-by-your-organisation.md` for users (help 1.0.68), a part of its own in the privacy policy, a line in the README, three entries in the CHANGELOG.
  - **The guide is tested against the code** (`tests/test_managed_configuration_guide.py`): its five policies and the macOS profile are run through the check, the rules' table through `fits`, and the lists of keys, editions, places, sign-ins, record fields and quoted messages are compared with the code. A new key without a place in the guide fails a test.
  - **Measured for the guide (CD29),** with a made-up authority on this computer: `SSL_CERT_FILE` counts for model servers, web search and the check for updates, but not for downloads; `REQUESTS_CA_BUNDLE` for downloads and web search, but not for the other two. So the guide recommends `use_system_certificates`. `HF_ENDPOINT` reaches downloads and the Model Manager's search; `HF_HUB_OFFLINE=1` stops that search. CV80's gaps are named.
  - **Not in the brief:** the guide says that a record of requests may need a works council's consent or a notice, depending on the country.
  - **Known limit of the help's search:** a question with the word "Settings" lifts all settings pages, so "Why does Settings say that my organisation …" finds the new page third. Its ready-made answer is found. As before for all pages; not changed.
  - **Checked:** 19 new tests and 3 new questions for the help's search; 24 deliberate breakages in guide, help, README and code: all noticed but one, which left the text true; the five help checks pass; the CI imitation passes; 0 of 128 prompts changed. Full suite: 27,513 tests, the 2 known failures and `test_stale_socket_without_ack_allows_listen`, whose socket was taken while the eight parts ran side by side; it passes alone (8 of 8), and so does its whole part.
  - **Not checked:** the commands for Windows and macOS on such computers; the profile on a Mac; `--check-policy` in a packaged build.

**Brief (2026-12-28): C21e — the policy says that the model thinks.** Size S. Found by the gate.
- **Change and why:** the first message of a new user is as fast as the next. CV108, CD81.
- **Touches:** `core/policy/document.py`; `ConnectionStore.capabilities()`; the guide.
- **Leaves alone:** users' own connections, where **Test connection** finds it out; background jobs, whose first try still leaves thinking on (CD18).
- **Tests:** the first reply with Think off and on, with and without the key; what was learned counts more; another model, address or connection; no model.
- **As built (2026-12-28, `4901d9cf`):** `capabilities()` begins with `thinks` where the policy says so, for this model at this address, and what was learned goes on top. It isn't saved, so it ends with the policy. All else follows from C17a: the switch goes with the first request, the button shows from the start, and with Think on the first reply has room for thinking.
  - Without `model` the key is named as unused: Qube couldn't tell which model is meant.
  - If the model doesn't think, or the server refuses the switch, the reply comes all the same.
  - **Measured** as in CV108: the first message took 0.4 s.
  - **Checked:** 9 new tests; 13 deliberate breakages, all noticed, one after a test was made stricter; 0 of 128 prompts changed. Full suite: 27,523 tests, the 2 known failures, and `test_it_comes_before_certificates_and_without_qt`, which finds the gate's own policy while it is in `/etc/qube`.

### Phase 4 — Enterprise (C24–C25)

**Not started, on purpose (CD82, 2026-12-29).** The reasons, and when to come back, are in §4.

- **C24 — OIDC SSO** (§5.18). Build it only if the token command (C16) falls short for a customer, and only after a decision on supported identity providers and flows.
- **C25 — Policy server** (§5.18). Needs a decision on hosting and signing first.

---

## 7. Test strategy

### 7.1 Unit tests

The parser, error classification, request building (history hygiene, sampling policy, token parameter, clamp), capability learning, self-heal, overflow parsing, truncation detection, calibration, locality, secrets (with a fake keyring backend), the token command (with a fake executable), policy validation and URL matching (every channel), and context resolution.

### 7.2 Fake-server contract tests

C1's fixture. Every §5.8 error kind, every §5.6 stream variant and every §5.5 request rule has a contract test. The strict-alternation, overflow, truncation and reasoning-budget modes cover the failure chains that unit tests can't (CV17, CV19, CV20, CV22).

### 7.3 Recorded-stream corpus

Real SSE captures (`tests/fixtures/inference_streams/`) of fixed synthetic prompts. The parser and the consumer must turn each one into the expected events. Add a capture whenever a new server or version enters the §7.5 matrix. This catches the quirks hand-written fixtures miss.

### 7.4 Worker tests

- `LLMWorker` in external mode against the fake server: chat turns, `generate()`, the helper stream, Stop, and consent gating.
- No `QApplication` at module level, per the project's test rule.

### 7.5 Live matrix

Run manually, and nightly where an endpoint exists. It grows by phase:

- **Servers:**
  - Phase 0: LM Studio and Ollama on this computer. llama-server moved to Phase 1 (CD42).
  - Phase 1: llama-server on this computer and on another LAN machine; vLLM or SGLang; a LiteLLM gateway (Docker or a rented GPU). The owner's LAN test machine covers the first two, and the gateway in front of them (§12.9).
  - Phase 2: OpenAI or Azure OpenAI when keys are available; an HTTPS endpoint signed by a company-style CA; a proxy.
- **Models on each server:**
  - an ordinary instruct model;
  - a reasoning model (Qwen3, an R1 distill or gpt-oss);
  - a strict-template model (Mistral or Gemma).
- **Scenarios:**
  - plain chat;
  - a Library question;
  - an attached file;
  - deep research;
  - memory extraction;
  - Stop mid-reply;
  - server restart mid-turn;
  - a forced 429;
  - a context overflow.

Each run records the server and its version, the model and the results in §13.

### 7.6 Answer quality

- **Method.** A fixed scenario set is replayed through `core/conversation_replay.py` (external backend). It is scored with:
  - `tools/evaluate_citation_grounding.py` (grounded-claim rate, citation precision);
  - labelled completeness;
  - the empty and refusal rates.
- **Content of the set.** Synthetic or public documents only, never real chats: short factual items, multi-source items, long-document items and follow-ups.
- **Comparisons:**
  - native 4–9B vs a remote 30B+ model;
  - `qube_settings` vs `model_defaults` (CD20);
  - vLLM `repetition_penalty` 1.1 vs none (CV21);
  - C19's variants;
  - C20's layout.

### 7.7 Reliability metrics

Read from telemetry (§5.15), per connection, with targets:

| Metric | Target |
|---|---|
| Turn success rate, excluding injected faults and server downtime | ≥ 99.5% |
| Turns whose answer contains reasoning tags | 0 |
| Conversations left unusable after a failed turn | 0 |
| Helper jobs with a non-empty result, on a model whose switch works | ≥ 99% |
| Error-kind accuracy on the fake server | 100% |
| TTFT p50 and p95 | Recorded per server; no target |
| Cached-token share | Recorded; C20 decides |
| Retries per 100 turns | Recorded |
| Guard trips on large models | Recorded; investigate any |

### 7.8 Regression and phase gates

- **Regression.** The full suite after every stage, compared against a `main` worktree because of the known local failures (§12.9).
- **Phase 0 gate:**
  - every contract test and the corpus tests pass;
  - LM Studio and Ollama pass the Phase 0 matrix;
  - a 50-turn session per server, with a reasoning model and a strict-template model and a fault injected every tenth turn, ends with no leaked reasoning, no unusable conversation, and a specific notice for every fault.
- **Phase 1 gate:**
  - the Phase 1 matrix passes;
  - the §7.7 targets are met on the fake server and on one real remote server;
  - the connection report is reviewed for secrets.
- **Phase 2 gate:**
  - the TLS, proxy and auth fixtures pass;
  - Think on and off work on two servers (C17);
  - the decision to postpone C19 and C20 is recorded (CD66, done).
- **Phase 3 gate:**
  - with no policy, 0 of 128 prompts change, and requests to LM Studio and Ollama stay byte-identical;
  - one policy, used from start to end against a real server, on Linux from `/etc/qube` (the owner puts it there): first start, chat, helper jobs, restrictions with a test licence, the record;
  - the registry is read for real on Windows, in CI, from a key of the test's own;
  - nothing reaches a server that isn't allowed, for every kind of request (fake servers);
  - the record, the log and the report are searched for keys, tokens and chat text;
  - **open until somebody with such computers tries it:** a policy from Intune or Group Policy, and a configuration profile on a Mac.
  - **Result (2026-12-28):**
    1. Passed: 0 of 128 prompts changed; 61 connections to a stand-in for LM Studio and Ollama are byte for byte those of `main`.
    2. Passed: the whole program, offscreen, twice, with the policy in `/etc/qube` (put there by the owner) and llama-server b13368 on the test machine. The first start copied only the search models. Chats with Think off and on, memories, a research plan and report and **Test connection** worked, the user's own server and LM Studio got nothing, and the record had one line for each request that arrived, with the same sizes. The licence was signed with a key made for the test.
    3. Passed in CI of PR #159: on Windows, `test_a_real_registry` wrote a policy into the registry and Qube read it. Not `HKEY_LOCAL_MACHINE`, which needs an administrator.
    4. Passed: 108 forbidden requests of 14 kinds, in 8 ways of forbidding. None arrived; each kind arrives when it is allowed.
    5. The record and the report are clean, also with a token from a command and a server that repeats it in its errors. `qube.log` holds no key or token of a model server and nothing new from chats, but older lines did (CV107). Fixed in `main` since, and merged into this branch.
    6. Open, as above.

---

## 8. Migration, compatibility and packaging

- **Existing users.**
  - `engine.mode = external` with no `qube.inference.*` keys makes `builtin:lmstudio` active, which is today's real target. That holds whatever answers (CD36).
  - The built-ins use `qube_settings` sampling, so local users' requests change only by gaining `model`, history hygiene, the reasoning split, the question for token counts (CD51) and, from C17b on, the thinking switch for a model that thinks. `max_tokens` shrinks when the reply can't fit in the window.
  - Internal-engine users see one change: a message that was shortened says so (CD45).
  - From C17b on, the Think button also decides for external servers. A user who never touched it gets no thinking (CD59).
- **Downgrade.** Older builds ignore the new keys and go back to `localhost:1234`.
- **Dependencies (CD16).**
  - `httpx` is already pinned. It is pure Python; check that PyInstaller collects `httpx`, `httpcore` and `h11` in each platform build.
  - `keyring` (MIT) is new since C9. `truststore` (MIT) comes with C15b (CD62). Tests make their certificates with `cryptography`, already a dependency; `trustme` isn't needed.
  - `keyring` uses Windows Credential Manager, the macOS Keychain, or the Secret Service over D-Bus on Linux. PyInstaller needs hidden imports for the keyring backends (`qube.spec`).
  - Flatpak needs `--talk-name=org.freedesktop.secrets` (Q10). AppImage relies on the host's Secret Service, else the fallback file.
  - Add them to `requirements.txt`, `pyproject.toml` and `uv.lock`, and check CI's security audit.
- **Token command.** Runs installed CLIs (`az`, `gcloud`); Qube bundles none of them. A failing command is reported as `AuthRejected` with its stderr.
- **Settings reset.** "Reset this page" on AI & Models also resets the active connection and the chosen models (CD38). From C8 on, `core/settings_section_reset.py` keeps the user's own connections and their keys, and managed ones (CD50).

---

## 9. Documentation and help

- **Help sources** live under `assets/help/en/source/`. After changing them, run `scripts/compose_help_corpus.py` and `scripts/validate_help_manifest.py`.
  - Rewrite `faq/internal-engine-vs-external-server.md`: connections, locality, context discovery, consent, reasoning models, sampling modes.
  - Rewrite `features/settings/ai-models.md`.
  - Add `faq/connect-to-a-company-or-cloud-model.md` (Phase 1), and `faq/managed-configuration.md` (Phase 3).
- **The deployment guide** (C23): every §5.16 channel, keys through environment variables or a token command, the CD29 network levers, lean installs (CD28), and the egress record's scope (CD25).
- **`README.md`**, lines 52, 169 and 255 (at `aa91c63`): "LM Studio or Ollama" becomes "any OpenAI-compatible server".
- **`docs/privacy-policy.md`:** "Third-party inference endpoints" already covers remote endpoints; add the locality labels, consent and what an organisation can set.
- **`docs/architecture/stack.md`:** an "External connections" line pointing to this document.
- **CHANGELOG**, every release.

---

## 10. Risks

| Risk | Mitigation |
|---|---|
| Users send private data to the cloud without realising | Locality labels, consent before the first send, "What leaves your device", managed labels (§5.13) |
| Secrets leak through settings, backups, logs or the connection report | Keychain first, a fallback kept out of backups, redaction, and tests that grep backups, logs and the report (C9, C12) |
| Regressions for today's LM Studio and Ollama users | Phase 0 first; CD9; built-ins keep `qube_settings` sampling; characterisation and contract tests |
| A server's "OpenAI compatibility" differs from the API | Capabilities learned per model, a tolerant parser, fallback self-heal, the recorded-stream corpus, the live matrix |
| Reasoning models leak reasoning or starve helper jobs | Phase 0 reasoning split; Phase 1 reasoning switch, retry and allowance (CD18) |
| One failure leaves a conversation unusable | History hygiene on every request (CD19); strict-alternation contract test |
| Model defaults sampling gives worse answers than Qube settings for some model | Per-connection override; §7.6 comparison before Phase 1 ships |
| Company TLS and proxy setups vary | OS trust store, CA files, mTLS, proxy modes, the app-wide switch, clear TLS error hints |
| Rate limits or queueing on shared servers | Retries before the first token, 429 messages, the helper model, telemetry on 429s (CD31) |
| The token command becomes a way to run arbitrary programs | Only from managed config or typed by the user; argv without a shell; shown in Settings; never taken from imported or synced files |
| A second HTTP library (`httpx` beside `requests`) | Limited to `core/inference/`; already a dependency |
| No keychain on some Linux setups | The fallback file, with a visible note |
| Larger contexts or a new layout hurt answers | Only through C19 and C20, with decision rules; nothing ships on assumption |
| Someone tampers with the policy | Admin-only locations, checked for owner and rights (CD70); enforcement inside the client; network egress rules remain the real control |

---

## 11. Questions to verify during the build

Each answer becomes a CV row once verified.

| ID | Question | Matters for |
|---|---|---|
| Q1 | How to read Ollama's *runtime* context through its API: `/api/show`'s maximum vs `OLLAMA_CONTEXT_LENGTH` and `num_ctx`, and the `/api/ps` field. Whether its OpenAI endpoint accepts any context option **Answered 2026-12-26** (§6, Phase 1 review): `/api/ps`; `/api/show` for the maximum; no | C10 |
| Q2 | The exact `/props` field for the context in current llama.cpp builds **2026-12-26:** `default_generation_settings.n_ctx`, and `meta.n_ctx` in `/v1/models` (CV58, source and live) | C10a |
| Q3 | LM Studio's context fields (`/api/v0/models` or newer REST endpoints), and loaded vs maximum context **2026-12-25:** `max_context_length` is the model's maximum (CV39). **Answered** (C1b, 0.4.9): the running window is `loaded_context_length` in `/api/v0/models`, there only while `state` is `loaded`, and `loaded_instances[].config.context_length` in `/api/v1/models` | C10 |
| Q4 | `truststore.SSLContext` passed as `httpx`'s `verify=` on Windows, macOS and Linux (a smoke test per OS) **2026-12-28:** Linux yes, measured. Windows and macOS from source; CI proves Windows in C15b, macOS needs a release build | C15b |
| Q5 | Azure OpenAI's v1 path vs the deployment path plus `api-version`; which to default to **Answered 2026-12-28** from Microsoft's pages: v1 (CV83). Not seen live | C16a |
| Q6 | Whether vLLM, SGLang, NIM and TGI require `model`, and which sampling fields each accepts; TGI's `/info` **2026-12-26:** answered from source for vLLM (CV59); TGI is dropped (CV61). Confirmed live for vLLM 0.36.0 | C10a |
| Q7 | *Withdrawn in revision 2:* `/tokenize` is not planned (CD21) | — |
| Q8 | Whether loopback requests go through `HTTP_PROXY` on each OS today, and that `trust_env=False` prevents it **2026-12-26:** yes and yes on Linux, reproduced. **2026-12-28, answered from source for all systems:** with `trust_env=False`, `httpx` never asks for a proxy | C7a |
| Q9 | The reasoning switch on Ollama's OpenAI endpoint (`think` or `reasoning_effort`) **2026-12-25:** `reasoning_effort: "none"` (CV40), from the source, and live in C1b. | C11 |
| Q10 | Flatpak access to `/etc/qube/policy.json` (through `/run/host/etc`?) and to the Secret Service **2026-12-26:** Qube ships no Flatpak, so C9 doesn't need it. **2026-12-28: closed** for the same reason | C21 |
| Q11 | What `/v1/models` returns on each server type (fields, `owned_by`, `meta`, `max_model_len`), to confirm §5.3 detection **2026-12-25:** answered for Ollama and llama-server (CV39). answered for LM Studio too, live (CV39). vLLM, SGLang and llama-server from source on 2026-12-26 (CV58, CV59); llama-server and vLLM confirmed live on the LAN machine the same day | C10a |
| Q12 | Which reasoning switch each server honours, per model family, and what each server does with an unknown switch field **2026-12-25:** answered from source for Ollama and llama-server (CV40). **Answered** for LM Studio 0.4.9 and Ollama 0.20.2, both live (CV40). **2026-12-26:** vLLM, SGLang and llama-server from source (CV60); vLLM live before C11a | C11a |
| Q13 | Whether Ollama reports `usage.prompt_tokens` after it truncates, so CD21's detection works. **Answered for Ollama 0.20.2 (2026-12-25): yes.** For a prompt of 11,819 tokens and a window of 4,096 it reports 4,096 | C10 |
| Q14 | How often the system message changes between consecutive turns of a session (offline, from routing-debug records) **2026-12-28:** the records can't tell (CV85). On 300 turns of made-up chats: 77 % (CV84) | C20 |
| Q15 | What Stop does to today's external stream: is the partial text kept, or replaced by the error text? **2026-12-25:** **settled: neither.** The text is replaced by an error, and in a silence Stop does nothing until the read times out (CV31). | C5 |
| Q16 | Whether common gateways (LiteLLM, Azure API Management) pass `chat_template_kwargs`, `reasoning_effort` and `stream_options` through **2026-12-26:** LiteLLM in part, from source (CV60). **Live: LiteLLM passes all three on (CV75).** Azure API Management stays open | C10c, C11a |
| Q17 | Whether macOS puts a configuration profile for one user in another place than one for the computer. Needs a managed Mac; until then the guide asks for a profile for the computer | C21a |

---

## 12. Working on this plan (read first)

A new session has no memory of earlier ones. This section tells an agent how to work on the plan efficiently, effectively and reliably, in every session and every phase. Read it all, then start at §12.1.

### 12.1 First steps in every session

1. **Check the tree.** Run `git status -sb` and `git log --oneline -5`.
   - You should be on the open phase's branch.
   - The tree should hold no changes you didn't make. The owner sometimes works in this clone from another terminal.
   - Run `git fetch` and compare `origin/main` with the code reference in the header.
2. **Read**, in this order:
   - the header and this section;
   - the resume point (§12.10) and §13;
   - the open phase in §6, with its kick-off review and stage briefs;
   - the CV, CD and Q rows those cite;
   - the parts of §5 the stage touches.
3. **Review first.** If the open phase has no kick-off review yet, that review is the first task (§12.3). No code is written for a phase before its review is approved.
4. **Tell the owner** what you are about to do, and start only on their go.

### 12.2 The owner's standing instructions

These hold in every session.

- **Commits and PRs.** Ask before every commit and, separately, before every push. Never merge a PR. Open a PR only when the owner asks; CD17 says what it covers (one per phase).
- **Pace.** Do one stage at a time, and measure before you change anything. A finding that contradicts the plan becomes a CV-row, and you stop and ask.
- **Every behaviour default is the owner's decision.**
  - The defaults in §4 are decided.
  - Any new default, or any change to one, goes to the owner. That includes the starting values the plan says to tune: the 4,096-token reasoning allowance, the 0.6 truncation threshold, timeouts and retry counts.
  - Present measured options with a recommendation, and record the answer as a CD-row.
- **Optimise for every user, not the test bed.**
  - The owner's laptop, and the servers on it, are one test bed.
  - Changes aim at better answers, outcomes and UX for any model size, any hardware and any server type. This machine's latency is one data point.
  - A result that depends on the model, the server or the hardware's speed says so, and so does a fix verified only on one server.
- **Privacy.**
  - No real conversation text, keys, tokens, real hostnames, company names, local paths or e-mail addresses go into the repo, an artifact or anything online.
  - Fixtures, recorded streams and the §7.6 scenario set use `example.com` and generated or public text.
  - Real-use logs (`~/.qube/logs`) and routing-debug records are read for counts and hashes only. For example, Q14 compares hashes of system messages, never their text.
  - No text from logs goes into the repo; this project has no exception to that.
  - The owner keeps the independent review's full text privately. It isn't needed to build: everything it decided is in this document.
- **Python.** Use `.venv/bin/python` for everything. A `venv/` folder also exists; don't use it.
- **Shared clone.** Check the branch and the tree (`git status -sb`) before every long run. Never switch branches, stash or reset while a job reads the tree.
- **The owner's data.**
  - Never write to the owner's real `~/.qube`; use a scratch `HOME` (§12.9).
  - Ask before pulling or importing a model into Ollama or LM Studio: it writes to the owner's own model stores and can download gigabytes.
  - Ask before installing any server or tool.
- **Scratch.** Scratch scripts and run outputs stay outside the repo, in `../qube-scratch/inference/`.
- **Commit order.** Commit code first, then the docs that cite its hash.
- **Scan before committing.** Check new fixtures, recorded streams and baselines for personal data, and remove or explain every hit (`example.com` addresses are fine):

  ```
  git diff --cached -U0 | grep -nE '/home/|/Users/|[A-Za-z]:\\+Users|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}|sk-[A-Za-z0-9_-]{20,}|Bearer [A-Za-z0-9._~+/-]{20,}'
  ```

### 12.3 Phase kick-off review (before any phase's code)

Before the first line of a phase's code, do one last implementation-planning review of that phase. Write it into §6, under the phase. The plan was written against `389c026`; this review makes it hold for the code as it is now.

1. **Update the references.**
   - If `main` has moved past the code reference, run `git diff <reference> origin/main -- <the phase's files>`.
   - Update the phase's line numbers and the header's code reference.
2. **Re-check the findings.** Check each CV-row the phase fixes against the current code.
   - A row that no longer holds gets a dated note.
   - A new problem gets a new CV-row.
3. **Settle the questions.** For each Q-row the phase depends on (§12.8):
   - answer it now where you can (offline, from library source, or on a local server), and record the answer as a CV-row;
   - for the rest, write down how and when each will be answered.

   A question that decides a design choice is answered before the code that depends on it.
4. **Split the work small.**
   - Each stage must be logically independent, testable on its own and revertible on its own: about one reviewable code commit plus its tests, and no larger than M.
   - Split larger stages with letters (C7a, C7b); never renumber stages again.
   - Mark which stages can run in parallel.
5. **Fix the interfaces.**
   - Name the interfaces the phase creates or changes that other stages use: dataclasses, function signatures, `StreamEvent` types, Qt signals, turn-notice kinds and settings keys.
   - Later stages rely on them. If a stage must change one that an earlier stage built, report it.
6. **Write a brief for each stage** (§12.4), under the stage's entry in §6.
7. **Present the review to the owner:**
   - the briefs;
   - the open questions, each with a recommendation.

   With the owner's OK, commit the review as a docs-only commit. Start the first stage on the owner's go.

### 12.4 Stage brief (template)

Copy this under the stage's entry in §6 as "**Brief (date)**", and fill in every field. If a field doesn't apply, say why.

- **Change and why:**
  - what changes;
  - the CV-rows it fixes and the CD-rows it implements;
  - why this approach rather than the alternatives considered.
- **Touches:**
  - files, with the functions, classes and line numbers at the code reference;
  - new files;
  - signals, turn-notice kinds and settings keys;
  - interfaces added or changed.
- **Leaves alone:** what it explicitly doesn't change. Typical entries: the native engine's path, internal-engine users' requests, the built-in connections' sampling.
- **Depends on / unblocks:** stages, Q-rows and interfaces.
- **Assumptions to check first:** each with its check (fake server, recorded stream, local server, library source). The check is done before the code that relies on it.
- **Regression and compatibility risks**, and how each is guarded:
  - internal-engine users;
  - today's LM Studio and Ollama users;
  - each OS, and the packaged builds (PyInstaller hidden imports);
  - saved settings, migration and downgrade;
  - existing tests;
  - speed: TTFT and throughput on the built-in connections.
- **Tests:**
  - new tests, by file and name;
  - changed tests, each with its reason;
  - fixtures and recorded streams;
  - the §7.5 manual checks.
- **Acceptance:** measurable criteria. Start from the stage's entry in §6 and make them concrete: numbers and named tests.
- **Rollback:**
  - how to revert the stage on its own;
  - anything that makes a revert unsafe, such as settings already written or stored capabilities.
- **Size:** S or M. A stage that would be L is split instead (§12.3).

### 12.5 Working rules for a stage

- **Work in small steps, not a rewrite.**
  - One stage, one concern. Small commits, each of which builds and passes.
  - Phase 0 changes the inline external path in place; it moves into the client and the consumer only in C7.
  - C7 first moves the code with its behaviour unchanged, and improves it only after that.
- **Reproduce first.** Show the problem before you fix it, with a failing test or a characterisation `xfail`.
- **Check as you go.** Run the stage's tests after each change. Before asking to commit:
  - run the full suite against the baseline (§12.9);
  - read the whole diff;
  - check that existing behaviour is intact: the internal engine, the built-in connections, and any path the stage didn't mean to change.
- **Integrity.**
  - To make a test pass, never weaken, skip or delete a test; never loosen an assertion or widen an exception handler; never add a placeholder, stub, `TODO` path or hard-coded result.
  - Characterisation tests use `pytest.mark.xfail(strict=True, reason="CVn: …")`. Once a fix lands, the test fails until its marker is removed, so a fix is never silent.
  - Every changed test expectation is listed, with its reason, in the stage's As built note.
  - If a stage can't be finished properly, stop and report what is missing.
- **No silent loss.** Removing a feature, or changing behaviour beyond the stage's brief, is a finding to report and decide on, never a side effect.
- **Check assumptions.** Before code relies on a claim marked [docs] in §3 or on a Q-row, check it on the fake server, a recorded stream, a local server or the library's source. The answer becomes a CV-row.
- **The goal comes before the design.**
  - The goal is a reliable, fast external pipeline that gives the best answers the model can, not this design exactly as written.
  - You stay responsible for judging the design critically while you build.
  - If the work shows a better approach, or shows a choice here is wrong, write a proposal: what, why, evidence, cost and risk. Then stop and ask. Once agreed, record it as a CD-row and update §5.
  - Never depart from the plan silently, and never follow a design shown to be wrong.
- **Measure speed; don't assume it.** A slower TTFT or lower throughput on the native engine or the built-in connections is a regression, even when every test passes.

### 12.6 Definition of done for a stage

- **Code and tests** are committed, on the owner's OK.
- **Tests:**
  - the stage's `xfail` markers are removed, and no new skips are added;
  - the full suite shows no new failures against the baseline (§12.9);
  - every changed test is listed in the As built note.
- **Review:** the whole diff has been read: no debug leftovers, no secrets, no unrelated changes. UI changes are checked in both the light and dark themes.
- **Manual checks:** the phase's §7.5 checks that apply to the stage are done and recorded, with the server and its version, the model and the result.
- **Acceptance:** every criterion is met, each with its evidence: a test name, a number or a log line.
- **This document is updated:**
  - an "As built (date)" note under the stage: what was built, any departures from the brief with their reasons, changed tests, and commit hashes;
  - a §13 row;
  - new CV, CD and Q rows;
  - the resume point (§12.10), the header's status line, and "Last reviewed".
- **User-facing docs:** help, CHANGELOG and README are updated wherever users see a change (§9).

### 12.7 Stop and ask

Stop, report, and wait for the owner when any of these happens:

- a finding contradicts this plan, a CV-row or an agreed CD;
- a better approach than the plan's turns up;
- a change would alter behaviour for internal-engine users, or set or change a default that no CD covers;
- a test can pass only by weakening it, or a stage can't be finished properly;
- a check needs a download, a model pull, a newly installed tool, a paid API key or a real company endpoint;
- the tree holds changes you didn't make, or the branch moved while you worked;
- the work grows beyond the stage's brief.

### 12.8 Stage dependencies

| Stage | Needs | Answer first | Notes |
|---|---|---|---|
| C1 | — | — | Every later stage tests against it. Split into C1a and C1b (§6) |
| C2 | C1 | Q11 (local servers) | Split into C2a, C2b and C2c (§6). Creates `core/inference/` and the `qube.inference.*` keys |
| C3 | C2 | — | |
| C4 | C1, C2 | Q12 (local servers, from C1's captures) | Split into C4a and C4b (§6). Needs C2's model name to choose filters. Changes the inline loop in place |
| C5 | C1, C4 | Q15 (settled) | Split into C5a and C5b (§6); C5b needs only C1. History hygiene applies to every external request |
| C6 | C2 | — | |
| C7 | C2–C6 | — | Split into C7a–C7e (§6) |
| C8 | C7b, C13a; C8b also C9 | — | Split into C8a and C8b. Makes remote endpoints reachable (see below) |
| C9 | C8a | — | Before C8b |
| C10 | C8b, C7e, C13a | Q2, Q6, Q11 live (C10a); Q16 (C10c) | Split into C10a–C10e. C10e needs nothing and touches both engines |
| C11 | C10c | Q12 live, Q16 (C11a) | Split into C11a and C11b |
| C12 | C10d, C11a, C13b | — | Split into C12a–C12d. Test connection fills what C10 and C11 learn |
| C13 | C13a: —; C13b: C7d, C13a; C13c: C12c | — | Split into C13a–C13c. C13a and C13b must be done before Phase 1 ships |
| C14 | C7e | — | Before C10d and C11b, whose values it helps to set |
| C15 | C7; C15c and C15d need C15b; C15b and C15g need C15a | Q4 (C15b) | Split into C15a–C15g (§6). C15a before Phase 1 is released (CD58) |
| C16 | C8, C9 | — | Split into C16a and C16b |
| C17 | C11, C12 | C17a's measurement (CD59) | Split into C17a–C17c. Before C15b |
| C18 | C8, C11, C17b | — | Last (CD67) |
| C19 | C10, C14 | — | Needs the §7.6 question set, which doesn't exist (CV86), and a remote model of 30B+. Postponed (CD66) |
| C20 | C14 | — | Postponed (CD66) |
| C21 | C8, C15, C16 | Q10 (closed), Q17 (stays open) | Split into C21a–C21d (§6); C21a before all others |
| C22 | C21; C22a only C21a | — | Split into C22a–C22c |
| C23 | C14, C22b | — | Split into C23a and C23b |
| C24 | C16 | — | Only after its decision (§5.18) |
| C25 | C21 | — | Only after its decision (§5.18) |

**Release blockers:**

- Phase 0 ships alone (CD32). Its stages use nothing from Phase 1, and they change nothing for internal-engine users.
- C8 makes remote endpoints reachable, so Phase 1 must not ship before C9 (secrets) and C13 (consent, and since 2026-12-26 the HTTP rule, CV62) are done.

### 12.9 Test bed (as of 2026-12-28)

- **The suite.**
  - CI's command (`.github/workflows/ci.yml`): `.venv/bin/python -m pytest tests/ -v --tb=short -m "not packaging"`. CI is one Windows job of 30 to 40 minutes; the owner reports its result.
  - Locally, the same tests in parallel parts, 3 to 6 minutes: `bash ../qube-scratch/instructions/tray/suite.sh`. Run it in the background, and don't change the tree meanwhile. "INCOMPLETE RUN" means a part crashed and the result doesn't count.
  - The last run of Phase 1 gave 26,393 JUnit tests; `main` has a few more since #151–#153. It splits the tests and so hides problems of their order; CI runs them in one process, in alphabetical order, on Windows. Run new tests that use the main window in one process in that order too.
  - Windows takes about 2 s to refuse a closed port.
  - `tests/conftest.py` gives every test a temporary `HOME`.
  - Never create a `QApplication`, or set `QT_QPA_PLATFORM`, at module level in a test. Use the `_qube_app` fixture or `setUpClass`.
  - Two things failed only on CI in Phase 1. To imitate them: `--log-level=INFO` (an earlier test left detailed logging on), and `-p winpaths` with `PYTHONPATH=../qube-scratch/inference/ci150` (on Windows, Qube's files are in two folders).
- **Known local failures on the owner's Linux machine:** `test_type_to_search` ×2. `test_single_instance` can also fail while Qube is running, and `test_transcript_wallpaper_async_build_applies_cache` on a busy computer: run it again alone.
- **Prompts for the built-in engine must not change:** `.venv/bin/python -m tools.regen_prompt_goldens` reports 128 cases and 0 changed. `--write` needs the owner's approval.
- **Help pages:** edit `assets/help/en/source/`, never the composed pages, then run the five help checks in §12.11 of `docs/user_instructions_plan.md`.
- **Baseline.** Confirm any other failure on a detached `main` worktree in a temporary folder (`git worktree add --detach <tmp>/qube-main origin/main`), run with this repo's `.venv/bin/python`. Remove the worktree afterwards.
- **Local servers:**
  - Ollama 0.20.2 at `127.0.0.1:11434`, with `qwen2.5:0.5b`, `qwen3:0.6b` and `mistral-7b-v03:q4`. Asking for lists loads nothing; a chat request does.
  - LM Studio, with its `lms` CLI. Its server is off until started (`lms server start`, port 1234).
  - No `llama-server` binary and no llama-cpp-python server extra. The matrix's llama-server rows need one installed; ask first, and never install it into `.venv`.
- **Models on disk for live checks.** Read them only; loading one into a server is a step to ask about.
  - In `../qube-scratch/models`: Gemma 4 E4B and 12B, Mistral 7B Instruct v0.3, Phi-4 mini.
  - In the owner's LM Studio folders: gpt-oss-20b, Phi-4 mini reasoning, Nemotron 3 Nano 4B, Gemma 4 26B-A4B.
  - For the Phase 0 matrix, start small:
    - an instruct model: Phi-4 mini;
    - a strict-template model: Mistral 7B v0.3;
    - a reasoning model: gpt-oss-20b or Phi-4 mini reasoning. Check which reasoning format each server sends.
- **The machine.** A laptop APU whose integrated GPU shares about 27 GiB of RAM.
  - Run one GPU job at a time.
  - Large models can freeze it; a 16.8 GB model did on 2026-12-12, and it froze twice on 2026-12-24 after graphics resets during model runs. Ask the owner before every run that loads a model, check free memory first, and stay with those runs.
  - The fake server and the contract tests need no model.
- **Scratch.**
  - `../qube-scratch/home` is the `HOME` for runs that would write to `~/.qube`. Set `HF_HUB_OFFLINE=1` unless a download is the point.
  - `../qube-scratch/inference/` holds this project's scripts and outputs.
- **Live web search** (the deep research scenarios; `docs/knowledge_retrieval_followups.md` §7):
  - DuckDuckGo: at least 600 s between searches, and stop at the first block;
  - OpenAlex's keyless quota is about 100 searches per UTC day.
- **LAN test machine (the remote server for Phase 1 and later).** The owner's second computer: Windows 11 (Atlas OS), an NVIDIA RTX 5070 Ti (16 GB, Blackwell), 64 GB RAM.
  - **Who sets it up.** The owner sets it up. An agent on this computer only sends requests to it over the LAN. The owner provides its address and key at run time; neither goes into the repo.
  - **What it runs (2026-12-27), one model at a time:** llama-server b13368 on port 8080, last with Mistral 7B v0.3 as `test-model`; vLLM 0.36.0 in WSL2 on port 8000, last with Qwen3.5 4B and a window of 32,768 (again on 2026-12-28), and in front of it the LiteLLM gateway 1.114.1 on port 4000. All three passed Phase 1's gate.
  - **How an agent reaches it.** The address and the keys are in the environment variables `LAN_LLM_HOST`, `LAN_LLM_KEY` and `LAN_GATEWAY_KEY` (LiteLLM's), set before the agent's session starts. They are never printed or written down. The owner switches between the servers. Never call vLLM's control endpoints, such as `/pause`.
  - **What Phase 2 needs from it:** C17b and C17c on screen (their checks from the terminal are done), and for C15b and C15c a reverse proxy with HTTPS and a private CA, which the owner sets up.
  - **Native Windows servers, the reliable first step:**
    - llama.cpp's own `llama-server` (the official Windows CUDA release, port 8080) for the matrix's "llama-server on another LAN machine" row;
    - optionally Ollama or LM Studio for Windows.

    Each needs a Windows Firewall inbound rule for its port, on the Private profile only.
  - **vLLM.** vLLM has no native Windows support, so it runs in WSL2 (Ubuntu 24.04). It works there (2026-12-26). The points below were written before that and stay as help for a new set-up:
    1. **WSL2 on Atlas OS.** Check that WSL2 installs and runs (`wsl --install -d Ubuntu-24.04`). Atlas OS's own test checklist lists WSL and Hyper-V; whether they work by default isn't confirmed.
    2. **The GPU inside WSL.** `nvidia-smi` inside WSL must show the GPU. WSL gets CUDA from the Windows driver: install no Linux driver.
    3. **vLLM on Blackwell (sm_120).** Community reports in late 2025 and early 2026 say a current vLLM release works under WSL2, with gaps:
       - AWQ models ran with `--quantization awq_marlin`, sometimes with the Triton attention backend;
       - some FP8 and NVFP4 kernels were missing.
    4. **Reaching it from the LAN.** WSL2's default NAT network isn't reachable from the LAN. Use one of:
       - mirrored networking (`networkingMode=mirrored` in `.wslconfig`), with a Hyper-V firewall rule and a Windows firewall rule for the port;
       - a `netsh interface portproxy` rule.

    If WSL2 or vLLM won't run, the native servers still cover the network part, and vLLM's behaviour waits for a Linux machine or a rented GPU.
  - **Models.** Use one model at a time: vLLM reserves most of the GPU's memory up front.
    - **vLLM:** Qwen3-8B AWQ, a reasoning model with the `enable_thinking` switch and vLLM's `qwen3` reasoning parser. If quantised kernels misbehave on Blackwell, fall back to Qwen3-4B unquantised.
    - **A strict-template model:** Mistral 7B Instruct v0.3 on llama-server.
    - **For C19's large-context experiment:** a 30B-class mixture-of-experts model, for example Qwen3-30B-A3B in a 4-bit GGUF. It runs on llama-server, partly on the CPU from the 64 GB of RAM.
  - **vLLM command, as a starting point** (flags to check against the installed version):

    ```
    vllm serve Qwen/Qwen3-8B-AWQ --max-model-len 16384 --gpu-memory-utilization 0.85 --reasoning-parser qwen3 --api-key <key> --host 0.0.0.0 --port 8000
    ```

    The context is deliberately small, so the overflow cases are easy to trigger.
  - **Security.** Keep it on the home LAN only: set an API key, open the firewall on the Private profile only, and forward no router port.
  - **Later layers on the same machine:**
    - Phase 1: a LiteLLM gateway in front of vLLM (done);
    - Phase 2: a reverse proxy with HTTPS from a private CA, for C15.
- **Paid and company endpoints** (OpenAI, Azure, a gateway):
  - only with keys the owner provides for the purpose;
  - keys are passed in environment variables, never written to a file in the repo or to scratch logs.

### 12.10 Resume point

**2026-12-28.**
- Phase 0's kick-off review is written (§6), on `feat/inference-connections-phase0`, with `main` at `74a980c` (1.5.0) merged in.
- The owner agreed to the review and to CD33–CD38; §5 matches them. LM Studio's lists were read live (CV39).
- C1a is built: the fake server and the characterisation tests. No product code.
- C1b is built: the recording tool, six captures from LM Studio and five from Ollama.
- C2a is built: connections, and a model in every request.
- C3 is built: the provider choice is saved, applied and shown (CV2).
- C2b is built: the Model selector and its help (CV13).
- C2a, C3 and C2b passed the owner's check on screen with a real Ollama.
- C2c is built: the window the server reports bounds the prompt (CV37, CD35).
- C2d is built: Ollama's model is loaded before the prompt is sized (CV44, CD39).
- C4a is built: one parser, and a Stop that works (CV5, CV31, CV34).
- C2c, C2d and C4a passed the owner's check on screen.
- C4b is built: reasoning apart from the answer (CV18, CV33, the first half of CV11), and passed the owner's check on screen. CD40 is agreed.
- C5a is built: a failed reply says what happened, and what arrived is kept (CV6, CV10, CV19, CV24, CV25, CV32, CV36), and passed the owner's check on screen.
- C5b is built: a failed turn no longer breaks the next one (CV17).
- C6 is built: the external model decides its own layout (CV7, CV38). C5b and C6 passed the owner's check on screen.
- C6b is built: on LM Studio's "Loaded model", the loaded model decides (CV48, CD41).
- CV47 is fixed on `fix/long-first-sentence-freeze` (PR #148, merged as `989b677`).
- The Phase 0 help pages and CHANGELOG are written.
- The Phase 0 gate's steps 1 and 2 (Ollama: two small models, then Mistral 7B) passed.
- Step 3 (LM Studio without the graphics chip): the chats are done with Mistral 7B and Nemotron 3 Nano; Mistral's helper jobs failed (CV52).
- C6c is built: helper jobs follow the external model's layout. Step 3 passed after it, and with it the Phase 0 gate.
- Phase 0's PR #147 is merged (`aa91c63`, 2026-12-26). It isn't released yet; 1.5.0 is the latest release.
- Phase 1's kick-off review is written (§6), on `feat/inference-connections-phase1`. No product code.
- The owner agreed to CD43–CD51 (2026-12-26); §5 and §8 match them.
- llama-server on the LAN machine is probed (CV65, CV66 are new).
- C7a–C7e are built, so C7 is complete: every request to a server goes through the new client on `httpx`, the chat's reply is read by `TurnStreamConsumer`, a turn keeps its server, and a busy one is asked again. C7a passed the owner's check on screen.
- C13a is built: Qube knows where a server is, and refuses `http://` to the internet.
- C8a is built: the user's own connections are kept in the settings and used, without a sign-in or a window yet.
- C9 is built: keys go into the system's keychain, else into a file of their own. Windows, macOS and packaged builds are still to be checked.
- C8b is built: Qube signs in with a key, as a bearer token or in a header with a name of its own.
- C14 is built: each external turn's numbers are in its routing record.
- C10a and C10b are built and checked on a real vLLM.
- C10e and C10d are built, before C10c.
- C11a is built, before C10c. Its live runs are done: Ollama with qwen3 0.6B, vLLM with Qwen3.5 4B. The branch was pushed up to it (`49ad02f`), no PR.
- C11b is built and measured. C11c, added by CD57, is built.
- C13b is built: Qube asks before anything goes to a server that isn't on this computer. CD52 is built with it.
- C10c is built and checked through the owner's LiteLLM gateway (version 1.114.1, port 4000), so C10 is complete.
- C12a is built: Test connection, without its window.
- C12b is built: the connection editor, under Connection → Manage connections….
- C12c is built: the toolbar's model menu, the status line and the names.
- C12d is built: the connection report.
- C13c is built: "What leaves your device" names the AI model's place, and the help covers other servers. With it, all of Phase 1's stages are built.
- CV76 is fixed: Qube no longer crashes on exit. The test runs now end without the two aborts that were known before.
- The Phase 1 gate's step 1 (vLLM and the gateway) passed. Its script is `../qube-scratch/inference/gate1/run.sh`.
- The gate's step 2 (llama-server with Mistral 7B under a neutral name) passed, and with it the Phase 1 gate.
- **Phase 1 is closed** (the owner's decision, 2026-12-26) and goes into one PR. The owner does the checks on screen that are still open later: C7b–C7e, C8a, C10d, C10e, C11c, C12b–C12d, C13b, C13c and quitting (CV76). What they find is fixed on a branch of its own.
- Phase 1's PR #150 is merged (`09fa874`, 2026-12-27). It isn't released yet; 1.5.0 is the latest release.
- Merged after it, beside the plan: #151 (CV74), #152 (a fact with a made-up category is kept as context) and #153 (Windows backups).
- Phase 2's kick-off review is written (§6), on `feat/inference-connections-phase2`. No product code. The LAN machine wasn't available to that session.
- The owner agreed to CD58–CD67 on 2026-12-28; §5, §7.8 and §8 follow them.
- C15a is built (`72ef5e1`), on the branch `fix/inference-proxy-exceptions` from `main`.
- C17a is built (`4bc13c1`) and measured, on `feat/inference-connections-phase2`. Nothing asks for it yet.
- CD59 is settled (2026-12-28): on external servers too, thinking stays off until the user switches it on.
- C17b is built (`80dcade`): the Think button for external servers.
- C17c is built (`9472bfb`): models that think only when asked.
- **Open on screen:** the owner checks all of Phase 2 at its end (decided 2026-12-28). So far C17b, C17c, C17d, C15b, C15c, C15g, C16a, C16b, C15d, C15e, C15f and C18.
- PR #154 (C15a) is merged (`6c7cfb6`, 2026-12-28).
- `main` is merged into the branch (`fcd2d74`).
- C15b is built (`727a2d9`): the system's certificates, and a file beside them.
- C15c is built (`7f8e3e4`): a client certificate.
- C15b, C15c and C15g are checked live with the owner's nginx (HTTPS on 8443, with a client certificate on 8444, a private CA for 30 days). Open: the CA installed in the system.
- C15g is built (`efafa86`): the proxy for each connection.
- C16a is built (`1f7cb2b`): Azure's addresses, against a made-up server.
- C16b is built (`c440b54`): a token from a command, CD68.
- C15d is built (`ad7acc4`): the system's certificates for all of Qube, CV94.
- C15e is built (`8013841`): the first models from a folder.
- C15f is built (`bdfe05d`, the first-start screen `fb5f693`): without the sidecar, chats get titles, memory goes on, and nothing is flagged by mistake.
- C18 is built (`06fdad0`): a model of its own for memory extraction and decomposition.
- **The Phase 2 gate passed** (2026-12-28) on vLLM and on llama-server. The scripts are in `../qube-scratch/inference/gate2/`: `gate2.py think|network|jobs <port>`, and `long.py` for the long chat.
- C17d is built (`f037e67`): the Think button is there from the start, also without a chosen model.
- Phase 2's PR #155 is merged (`100ee07`, 2026-12-28, CI green). The owner's checks on screen passed on 2026-12-29 (`../qube-scratch/inference/gate2/ONSCREEN.md`).
- Phase 3's kick-off review is written (§6), on `feat/inference-connections-phase3`. No product code. The owner agreed to CD70–CD80 on 2026-12-28.
- C21a is built (`a3c5d049`): a policy is found and checked. Nothing uses it yet.
- C21b is built (`e638d184`): the policy's connections can be used.
- C21c is built (`a3cd89a7`): the user sees what their organisation set up.
- C21d is built (`5f15a671`): a new installation starts with the organisation's server.
- C22a is built (`8da4eeb9`): the policy can bring the organisation's licence.
- C22b is built (`c66971f7`): the policy decides about the engine and the user's own servers.
- C22c is built (`3ce30857`): the policy decides which addresses may be used.
- C23a is built (`9d87f51f`): with a policy that asks for it, each request to a server has a line in a file.
- C23b is built (`ed113b38`): the guide for administrators and the help page for users.
- The Phase 3 gate (§7.8) is passed, the registry in CI of PR #159. What waits for other people's computers stays open.
- C21e is built (`4901d9cf`): a policy can say that the model thinks.
- Found on the way and fixed in `main`, which is merged in: text from chats in the logs (CV107, PRs #156 and #158), and a crash at the end of a first start on a silent network (CV109, PR #157).
- Phase 3's PR #159 is merged (`29dd0023`, 2026-12-29, CI green).
- **The owner's checks on screen of Phases 1 to 3 are complete** (2026-12-29), mostly against llama-server on another computer. The findings CV111 to CV122 are fixed (PR #164, `beb7a38b`). Not done: part B of gate 2's list (HTTPS through a reverse proxy, by hand; checked from the terminal in C15b and C15c), and the Wakeword Test Lab with a real microphone.
- Beside the plan: the tools panel names the server (PR #162), and voice is off after a first start (PR #163).
- **Release 1.6.0 with Phases 0 to 3 is published** (2026-12-29, PR #165, `e403a218`). The work on this plan stops here (CD82).
- CV123 (PR #166, `6a7903a0`) and CD83 (PR #167, `2d64c852`) are merged and part of release 1.6.1.
- **Next:** nothing in this plan, until CD82's reasons to come back apply.
- **Phase 3's order:** C21a, C21b, C21c, C21d, C22a, C22b, C22c, C23a, C23b, C21e.
- **Phase 2's order:** C15a, C17a, C17b, C17c, C15b, C15c, C15g, C16a, C16b, C15d, C15e, C15f, C18.
- Beside the plan: the API keys of knowledge sources are kept (PR #149, merged as `cfbd64e`). `_RECORD_SETTINGS` in `core/settings_store.py` lists the settings that hold a record for each id, `qube.inference.connections` among them.
- **Phase 1's order:** C7a, C7b, C7c, C7d, C7e, C13a, C8a, C9, C8b, C14, C10a, C10b, C10c, C10d, C10e, C11a, C11b, C13b, C12a, C12b, C12c, C12d, C13c.
- The Phase 0 gate's script is `../qube-scratch/inference/gate/run.sh`.
- **Next free IDs:** CV124, CD84, Q18. New stages are letter splits of existing ones (§12.3).

Update this paragraph at the end of every session.

---

## 13. Progress log

| Date | Stage | Result | Commit / PR | Notes |
|---|---|---|---|---|
| 2026-12-14 | Plan rev. 1 | Written for review | `0cebd6b` | CD1–CD5 agreed; PD1–PD12 proposed; no code |
| 2026-12-14 | Plan rev. 2 | Independent review folded in; all decisions agreed | — | PD1–PD12 → CD6–CD17 with changes; CD18–CD32 added; CV14 corrected; CV17–CV30 added; Q7 withdrawn, Q11–Q16 added; stages renumbered C1–C25 (Appendix A); §12 expanded into a working guide; no code |
| 2026-12-25 | Phase 0 kick-off review | Approved by the owner | `f04afe6` | Code reference `74a980c`. All of Phase 0's CV-rows still hold; CV31–CV40 added; Q15 settled, Q9, Q11 and Q12 answered in part; CD33–CD38 agreed; briefs for C1a–C6; no code |
| 2026-12-25 | C1a | Built | `e1e7a89` | Fake inference server, worker bench, 53 tests (24 strict `xfail`s); tests only |
| 2026-12-25 | C1b, LM Studio | Built | `8a48904` | `tools/capture_inference_stream.py`, six captures, 12 tests; CV41 and CV42 added, Q3 answered |
| 2026-12-25 | C1b, Ollama | Built | `517aeec` | Five captures; CV37 and CV40 confirmed live, Q9 and Q12 answered |
| 2026-12-25 | C2a | Built | `7bd3d70` | `core/inference/`; CV3 and CV35 fixed; LM Studio's requests byte-identical |
| 2026-12-25 | C3 | Built | `feb3667` | The provider choice is saved and applied; CV2 fixed |
| 2026-12-25 | C2b | Built | `130dda1` | The Model selector and its help; CV13 fixed; CV43 added |
| 2026-12-25 | C2a, C3, C2b on screen | Passed | — | The owner's check with a real Ollama, ten steps |
| 2026-12-25 | C2c | Built | `ba16462` | The reported window bounds the prompt; CV37 fixed once the model is loaded; CV44 added |
| 2026-12-25 | C2d | Built | `d3062a2` | Ollama loads the model first; CV44 fixed for Ollama; CD39 agreed |
| 2026-12-25 | C4a | Built | `62c71cc` | `sse.py`, `stream_reader.py`; CV5, CV31 and CV34 fixed |
| 2026-12-25 | C2c, C2d, C4a on screen | Passed | — | The owner's check with a real Ollama, six steps |
| 2026-12-25 | C4b | Built | `74529e7` | `reasoning.py`; CV18 and CV33 fixed, CV11 in part; CV45, CV46 added; CD40 agreed; on screen passed |
| 2026-12-25 | C5a | Built | `2c6ffae` | `errors.py`, a line in the chat; CV6, CV10, CV19, CV24, CV25, CV32 and CV36 fixed; CV47 added |
| 2026-12-25 | C5b | Built | `62661d1` | `normalize_roles`; CV17 fixed |
| 2026-12-25 | C6 | Built | `c007029` | CV7 and CV38 fixed; CV48 added; CD41 agreed; on screen passed |
| 2026-12-25 | C6b | Built | `bc9cd0e` | CV48 fixed (CD41) |
| 2026-12-25 | Phase 0 docs | Built | `be2cbe4` | Help 1.0.53, CHANGELOG |
| 2026-12-25 | Phase 0 gate, step 1 | Passed | `dbdbe2f` | Ollama 0.20.2, qwen3 0.6B and qwen2.5 0.5B; CV49 added, Q13 answered; no code |
| 2026-12-25 | Phase 0 gate, step 2 | Passed | `d8e0547` | Ollama 0.20.2, Mistral 7B v0.3 Q4_K_M; CV50 added; no code |
| 2026-12-25 | Phase 0 gate, step 3 | Not finished | `fcb2a8b` | LM Studio, Phi-4 mini reasoning: scenarios done, chat stopped at 31 of 52 for memory; CV51 added; no code |
| 2026-12-25 | Phase 0 gate, step 3 | Not passed | `be595ea` | LM Studio, Mistral 7B and Nemotron 3 Nano: both chats done; Mistral's helper jobs refused (CV52), answers inside the reasoning (CV53); no code |
| 2026-12-25 | C6c | Built | `2e06b33` | CV52 fixed for helper jobs; the line for CV53 |
| 2026-12-25 | Phase 0 gate, step 3 | Passed | `2e06b33` | LM Studio: Mistral's helper jobs, and Nemotron with the connection cut mid-answer |
| 2026-12-26 | Phase 0 | Merged | #147, `aa91c63` | By the owner; CI on `main` passed. Not released yet |
| 2026-12-26 | Phase 1 kick-off review | CD43–CD51 agreed by the owner | `3840b8f` | Code reference `aa91c63`. CV54–CV64 added; §5 and §8 brought in line; Q1 answered, Q2, Q6, Q11, Q12 and Q16 from source only; briefs for 23 stages; the LAN machine wasn't available; no code |
| 2026-12-26 | LAN machine, llama-server b13368 | Probed | — | Mistral 7B v0.3, Q4_K_M. Q2, Q6, Q11 and Q13 answered for it; CV65 and CV66 added; Stop frees the server at once (the next short question took 0.03 s) |
| 2026-12-26 | C7a | Built | `40552f9` | `client.py`, `transport.py` on `httpx`; requests byte-identical; a local server is no longer asked through a proxy (Q8) |
| 2026-12-26 | C7b | Built | `dd04a99` | Every request to a server goes through the client; `requests` is gone from `core/inference/` and the worker (CV30) |
| 2026-12-26 | C7c | Built | `e827315` | The loop that reads a reply is its own module, without Qt; behaviour unchanged (CV26, CD22) |
| 2026-12-26 | C7d | Built | `8c7a234` | A turn, a helper job and a research run keep the server they began with (CV54); CV67 added, CD52 agreed by the owner |
| 2026-12-26 | C7e | Built | `c403628` | Retries before the first token, token counts, kept connections (CD9, CD10, CD43, CD51, CV56); CV68 found and fixed, CD53 agreed by the owner |
| 2026-12-26 | C13a | Built | `c28bd56` | Where a server is, and no `http://` to the internet (CD8, CD12, CD44) |
| 2026-12-26 | CV69 | Fixed | `4c86d73` | Stop just before a turn starts, both engines |
| 2026-12-26 | C8a | Built | `259f731` | The user's own connections in the settings (CD7, CD23, CD50) |
| 2026-12-26 | C9 | Built | `5e23af3` | Keys in the system's keychain, else in a file (CD4, CD6, CD16) |
| 2026-12-26 | C8b | Built | `cc41021` | Signing in: bearer or a named header (CV4) |
| 2026-12-26 | C14 | Built | `293ee8b` | Numbers for each external turn and helper job (§5.15); CV70 is new |
| 2026-12-26 | C10a | Built | `e496f63` | Server types and their windows (CV58, CV59, CV66); CD54 is new; vLLM still to be tried |
| 2026-12-26 | C10b | Built | `c0e272f` | Sampling by server, replies that fit the window, better advice (CD20, CD21, CD46) |
| 2026-12-26 | LAN machine, vLLM 0.36.0 | Probed | — | Qwen2.5 1.5B Instruct, window 32,768. Q6 and Q11 answered for it, CV65 measured on a second tokenizer; C10a and C10b confirmed with real turns; Stop frees the server at once (0.03 s); it closes an idle connection after 4.7 s. Q12 and CV53 need a thinking model |
| 2026-12-26 | C10e | Built | `9ae1d5b` | A message that is too long says so, on both engines (CD45) |
| 2026-12-26 | C10d | Built | `9fe56bc` | Tokens counted by kind of character, a chat that is too long sent once more without its oldest messages, a note when a prompt seems to be cut (CD21, CD49, CD55); tried on vLLM 0.36.0 |
| 2026-12-26 | C11a | Built | `49ad02f` | Helper jobs that brought only thinking are sent again without it, and what works is remembered (CV19, CV60, CD18, CD48); tried on Ollama and vLLM |
| 2026-12-26 | C11b | Built | `e82d8f4` | 4,096 tokens more for models that think, on top of the answer's own limit (CV20, CD18); measured with 200 replies on two servers: 92 instead of 66 of 100 answered by Qwen3.5 4B, no answer inside the thinking (CV53) |
| 2026-12-26 | C11c | Built | `b84f070` | A chat reply that is all thinking is asked for once more without it, with a line that says so (CD57); tried on vLLM |
| 2026-12-26 | C13b | Built | `e967c52` | Qube asks before anything of the user's goes to a server that isn't on this computer (CD13), and a research run begun on the built-in engine never leaves it (CD52) |
| 2026-12-26 | C10c | Built | `0851019` | A request that a server refuses for one of its fields, or for its system message, is sent again without it, and Qube remembers (CD11, CD47). Q16 answered for LiteLLM (CV75) |
| 2026-12-26 | C12a | Built | `e260204` | Test connection, without its window: nine steps, each with its own hint, on fixed text only |
| 2026-12-26 | C12b | Built | `402e284` | The connection editor: add, change, test, use and delete connections; the provider menu lists them |
| 2026-12-26 | C12c | Built | `b8d1edf` | The server's models in the toolbar, a status line in Settings, new names, and a note when another model answered |
| 2026-12-26 | C12d | Built | `da208e1` | "Copy report": what somebody who helps needs to know about a connection, without keys and without anything from a chat |
| 2026-12-26 | C13c | Built | `eb6a4ec` | "What leaves your device" says where the AI model is; a new help page on company and cloud servers, the others corrected; README, privacy policy |
| 2026-12-26 | CV76 | Fixed | `07d15dd` | The crash on exit: cause found in PyQt, `core/qt_exit.py`, 3 tests, 5 breakages caught. Suite: 26,393 JUnit tests, the 2 known failures; no part aborts at its end any more |
| 2026-12-26 | Phase 1 gate, step 1 | Passed | — | vLLM 0.36.0 and LiteLLM 1.114.1 with Qwen3.5 4B: four chats of 52 messages, scenarios, 132 memory jobs; llama-server on this computer left out by the owner's decision; no code |
| 2026-12-26 | Phase 1 gate, step 2 | Passed | — | llama-server b13368 with Mistral 7B under a neutral name: a chat of 52 messages, scenarios, 26 memory jobs. The Phase 1 gate is passed; no code |
| 2026-12-26 | Phase 1 | Closed | — | All stages built, the gate passed; the owner's remaining checks on screen follow |
| 2026-12-27 | Phase 1 | Merged | #150, `09fa874` | By the owner; CI on `main` passed. Not released yet |
| 2026-12-27 | CV74 | Merged | #151, `e2a003e` | The memory prompt shows its examples with single braces; both engines |
| 2026-12-27 | Beside the plan | Merged | #152, `a700c51` | A memory fact with a category that doesn't exist is kept as context |
| 2026-12-28 | Phase 2 kick-off review | Approved by the owner; CD58–CD67 agreed | `5ca1e6e` | Code reference `846db24`. CV77–CV86 added; Q5, Q8 and Q14 answered, Q4 for Linux; briefs for 13 stages; the LAN machine wasn't available; no code |
| 2026-12-28 | C15a | Built | `72ef5e1` | On a branch of its own from `main`; CV77 fixed. Help 1.0.56 |
| 2026-12-28 | C17a | Built and measured; CD59 settled | `4bc13c1` | A chat turn can go without thinking; no one asks for it until C17b. Qwen3.5 4B: the first word after 0.09 s instead of 39 s; 35 instead of 39 of 40 harder questions right |
| 2026-12-28 | C17b | Built; the check on screen is open | `80dcade` | The Think button for external servers, off until switched on. Deep Research's report follows it. Help 1.0.57 |
| 2026-12-28 | C17c | Built; the check on screen is open | `9472bfb` | Test connection finds models that think only when asked, and Think on asks them. CV87, CV88 |
| 2026-12-28 | C15b | Built, checked live; the check on screen is open | `727a2d9` | `truststore`, and one file for each connection. CV89–CV92 |
| 2026-12-28 | C15c | Built, checked live; the check on screen is open | `7f8e3e4` | A client certificate, with its key in the same file or beside it. CV93 |
| 2026-12-28 | C15g | Built; the check on screen is open | `efafa86` | The system's proxy, none, or another one, for each connection |
| 2026-12-28 | C16a | Built; a check with a real resource and on screen is open | `1f7cb2b` | Azure OpenAI: the address, the header, the deployment's name |
| 2026-12-28 | C16b | Built; a check with `gcloud` or `az`, on Windows and on screen is open | `c440b54` | A token from a command, CD68 |
| 2026-12-28 | C15d | Built; a certificate that is installed in Windows or macOS, and the screen are open | `ad7acc4` | System certificates for all of Qube, CV94 |
| 2026-12-28 | C15e | Built; a first start with the real models and the screen are open | `8013841` | First-run models from a folder |
| 2026-12-28 | C15f | Built but for the first-start screen; its pictures are with the owner | `bdfe05d` | Qube without the helper model |
| 2026-12-28 | C15f | The first-start screen is built; a real download and the screen are open | `fb5f693` | "I use my own server" |
| 2026-12-28 | C18 | Built; two real models on one server and the screen are open | `06fdad0` | A model for background jobs |
| 2026-12-28 | Phase 2 gate, step 1 | Passed | — | vLLM 0.36.0 with Gemma 4 E2B: Think off (7 turns) and on (4 turns) in one chat, Deep Research's report with both; HTTPS with a private authority and a client certificate, a proxy, a token command, each also with its error; 8 memory jobs and 2 decompositions, half of them on a helper model; the 537 tests for certificates, proxy, sign-in and Think. Open: a second server |
| 2026-12-28 | Phase 2 gate, step 2 | Passed | — | llama-server on the test machine with Qwen3.5 4B, which thinks by itself: the same Think turns and reports as in step 1, 8 memory jobs and 2 decompositions; then one chat of 52 messages with Think on for every fourth, and five faults. All 47 plain messages answered as Think said, one after thinking had used up the whole reply; each fault with its own notice; no tags, no key in the log. Found: CV98 |
| 2026-12-28 | C17d | Built; the screen is open | `f037e67` | CV98: the loaded model's name is kept for the Think button |
| 2026-12-28 | Phase 2 | Merged | #155, `100ee07` | By the owner; CI green. Not released yet; the checks on screen are open |
| 2026-12-28 | Phase 3 kick-off review | Approved by the owner; CD70–CD80 agreed | `5e33692` | Code reference `100ee07`. CV99–CV106 and Q17 added, Q10 closed; §5.16 rewritten; briefs for nine stages; no code |
| 2026-12-28 | C21a | Built; a Mac and a packaged build are open | `a3c5d049` | A policy is found and checked (CD70, CD71) |
| 2026-12-28 | C21b | Built | `e638d184` | The policy's connections, read-only (CD72, CD74) |
| 2026-12-28 | C21c | Built | `a3cd89a7` | What the user sees of a policy: read-only fields, a notice, a line in the chat, the report (CD13, CD71, CD74) |
| 2026-12-28 | C21d | Built | `5f15a671` | The first start with an organisation's server and folder with models (CD63, CD73) |
| 2026-12-28 | C22a | Built | `8da4eeb9` | The organisation's licence in the policy (CD77) |
| 2026-12-28 | C22b | Built | `c66971f7` | The engine and the user's own servers; the licence in `--check-policy` (CD76) |
| 2026-12-28 | C22c | Built | `3ce30857` | Which addresses may be used (CD75, CD80) |
| 2026-12-28 | C23a | Built | `9d87f51f` | The egress record (CD25, CD79) |
| 2026-12-28 | C23b | Built | `ed113b38` | The guide, the help page, the privacy policy (CD29, CD80) |
| 2026-12-28 | Gate | Phase 3's closing check | — | Passed but for the registry (needs a PR) and the log's older lines (CV107) |
| 2026-12-28 | C21e | Built | `4901d9cf` | The policy says that the model thinks (CV108, CD81) |
| 2026-12-28 | Fixes in `main` | Merged by the owner, then merged into Phase 3 | #156, #157, #158 | Logs without text from chats (CV107); the crash at a first start (CV109) |
| 2026-12-28 | PR | Phase 3's PR opened | #159 | CI: the real registry passed; `test_nobody_answers` gave Windows too little time to refuse a connection (2 s), and now waits as the others do |
| 2026-12-29 | Phase 3 | Merged | #159, `29dd0023` | By the owner; CI green, the real Windows registry included. The checks on screen are open |
| 2026-12-29 | CV110 | Fixed, merged | #160, `82dea2b8` | No advice to use an engine that is switched off |
| 2026-12-29 | Phase 4 | Not started | — | The owner's decision: stop after the release of Phases 0 to 3 (CD82) |
| 2026-12-29 | Phases 1 to 3 on screen | Passed | #164, `beb7a38b` | The owner's checks, gate 3's list and gate 2's without its part B. CV111 to CV122 found and fixed; CV123 is open |
| 2026-12-29 | Release 1.6.0 | Published | #165, `e403a218` | With Phases 0 to 3 |
| 2026-12-29 | CV123 | Merged | #166, `6a7903a0` | Thinking in circles is noticed on servers, too |
| 2026-12-30 | CD83 | Merged | #167, `2d64c852` | A model that thinks in circles is asked to repeat itself less |

---

## Appendix A: Changes in revision 2

**Why.** An independent review found that revision 1 covered connectivity and governance well, but did not cover the factors that decide answer quality and reliability on a remote model. Those are reasoning models (CV18–CV20), history broken by a failure (CV17), local sampling sent to remote servers (CV21), shrink-only budgets (CV22–CV23), the external path's missing safeguards (CV26) and prompt-cache instability (CV27). It also found several mechanisms heavier than needed. The owner accepted the review on 2026-12-14.

**Decisions.**
- PD1–PD12 became CD6–CD17, with these changes:
  - CD7: capabilities per model;
  - CD8: `allow_http_hosts`;
  - CD9: one shared `httpx` client per connection;
  - CD10: overflow retry;
  - CD11: self-heal demoted to a fallback;
  - CD12: locality cached per network;
  - CD13: Test connection allowed before consent;
  - CD14: registry and managed preferences;
  - CD16: `httpx`.
- New: CD18–CD32.

**Design.**
- Dialects became server types plus capabilities (§5.3).
- New sections:
  - §5.5 request builder;
  - §5.7 stream consumer;
  - §5.10 reasoning models;
  - §5.15 telemetry;
  - §5.19 experiments.
- Revised sections:
  - §5.8 errors (Stall, ContentFiltered, EmptyAnswer, Stopped);
  - §5.9 context (overflow retry, truncation detection, calibration);
  - §5.12 network, security and credentials (app-wide certificates, token command, attribution);
  - §5.16 managed configuration (channels, new keys);
  - §5.17 audit log, now an egress record;
  - §5.18 enterprise.

**Working guide.** §12 is now a guide for any agent that picks up the work:
- the owner's standing instructions;
- a kick-off review before each phase, with a brief template for each stage;
- working and integrity rules;
- a definition of done;
- when to stop and ask;
- stage dependencies;
- the test bed;
- a resume point.

**Stage numbering:**

| Revision 1 | Revision 2 |
|---|---|
| — (new) | C1 Test infrastructure |
| C1 Send a model | C2 |
| C2 Save and apply the provider choice | C3 |
| C3 Tolerant stream parser | C4 (now with the reasoning split) |
| C4 Real errors | C5 (now with history hygiene) |
| C5 Prompt layout | C6 |
| C6 Inference client | C7 (now on `httpx`, with the stream consumer) |
| C7 Connection profiles | C8 |
| C10 Secrets | C9 |
| C9 Dialects, discovery, context | C10 (capabilities, sampling and context; includes the old C15's usage) |
| — (new) | C11 Reasoning models: helper jobs and budgets |
| C8 Settings UI and Test connection | C12 (now with the connection report) |
| C11 Locality, consent, transparency, help | C13 |
| C15 Usage and token counts | C10 (usage, calibration) and C14 (telemetry); `/tokenize` withdrawn |
| — (new) | C14 Per-turn telemetry |
| C12 TLS and proxies | C15 (now company networks and lean installs) |
| C13 More authentication | C16 (now with the token command and attribution) |
| C14 Reasoning on external servers | C4 (split), C11 (helpers, budgets), C17 (Think toggle) |
| C16 Helper model | C18 |
| — (new) | C19 Experiment: large-context profile |
| — (new) | C20 Experiment: cache-friendly layout |
| C17 Policy loader and provisioning | C21 (now every channel) |
| C18 Enforcement | C22 |
| C19 Audit log | C23 (egress record and deployment guide) |
| C20 SSO token provider | C24 (only if the token command falls short) |
| C21 Policy server | C25 |
