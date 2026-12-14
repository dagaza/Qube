# Qube External Inference Connections — Design and Implementation Plan

**Status:** Agreed — revision 2. Revision 1 (2026-12-14, `0cebd6b`) was reviewed independently the same day. The owner accepted the review's findings and changes, and confirmed the plan's decisions (§4). Building starts with Phase 0 when the owner says so.
**Code reference:** `main` at `389c026` (Release 1.4.9). Line numbers below are from that commit; re-check them before editing.
**Audience:** Engineering, and any new session that picks up this work. Start with §12 "Working on this plan", which holds the owner's standing instructions and the working rules.
**Numbering (local to this document):**

| Prefix | Meaning |
|---|---|
| C1+ | Stages. Renumbered in revision 2; see Appendix A |
| CD1+ | Owner decisions |
| CV1+ | Verified findings |
| Q1+ | Questions to verify during the build |

**Last reviewed:** 2026-12-14.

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
| CV23 | **Budgets only shrink.** Retrieval is capped at 8,000 characters whatever the window (`cap_chars=MAX_TOTAL_RETRIEVAL_CHARS`, `:1135`, `:1175`; `core/retrieval_budget.py:169`). History defaults to 10 messages. Attached files always go through file-scoped retrieval (`_turn_source_filter`, `:2878`), never whole | Code; D12 of the retrieval work was decided on local models | A 128k-context company model answers from at most about 2k tokens of evidence, the same as a 4B laptop model. *Whether more evidence helps is to measure (C19)* | C19 |
| CV24 | **A stalled stream is reported as a connection error.** `requests` wraps a read timeout during streaming as `ConnectionError` (`requests/models.py:827–828`), so `except requests.exceptions.Timeout` (`:5516`) never catches it | Library code | A stall shows "(Connection Error)", and the error classifier must look through the wrapper. `httpx` raises `ReadTimeout` directly (C7) | C5, C7 |
| CV25 | **Content filtering isn't recognised.** Azure ends a stream with `finish_reason: "content_filter"`, or rejects a prompt with a 400 carrying `code: content_filter` | Code; [docs] | The user sees a cut reply or a generic error instead of "the server's filter blocked this" | C5 |
| CV26 | **The external path is inline and untested.** About 150 lines inside `_execute_llm_turn` (`:5376–5530`), with none of the native safeguards (§2.4). The only external tests are the S62/S63 helper tests | Code | Every future quality fix must be built twice, or external falls behind | C7 |
| CV27 | **The first message changes from turn to turn.** The system message is the route's persona plus per-turn suffixes: skills, reply shape, salience, preferences, disclaimers and the date (`compose_system_prompt`, `core/prompt_blocks.py:533`; suffixes `:220–470`). Retrieval sits on the last user message (`core/prompt_renderers.py:233–248`) | Code; *how often it changes is Q14* | Server prefix caches break near the top whenever the route or a hint changes. vLLM (prefix caching on by default in its V1 engine), SGLang, and Azure and OpenAI (prefixes of at least 1,024 tokens, with cheaper cached tokens) then process the whole history again. The cost is latency on shared GPUs and money on Azure or OpenAI | C20 |
| CV28 | **First run fails on locked-down networks.** It downloads the sidecar and the search models from Hugging Face (`core/bootstrap_download.py`, `core/bootstrap_manifest.py`); both are locked into the recommended set | Code | Behind a TLS-inspecting proxy, setup fails before inference is configured, and so do web search and knowledge adapters. Levers that work today: `REQUESTS_CA_BUNDLE`, `HF_ENDPOINT` (an internal mirror), `HF_HUB_OFFLINE` with pre-placed files | C15 |
| CV29 | **Ollama details** (live, Ollama 0.20.2, 2026-12-14). `GET /v1/models` returns `"data": null`, not `[]`, when no model is pulled. Errors use the OpenAI shape: `{"error":{"message","type","param","code"}}`, with `404 not_found_error` "model 'x' not found" for an unknown model | Live | Discovery must accept `data: null`. The error classifier can read `type`, `code` and `param` before matching message text | C2, C5 |
| CV30 | **Helper streams run on a new thread per call** (`threading.Thread(target=self._stream_helper_over_http …)`, `:2325`) | Code | Revision 1's one-session-per-thread design (`threading.local`) would give every helper call a new session that is never reused or closed | C7 (CD9) |

From `requests`' proxy rules, not reproduced: on Linux, with `HTTP_PROXY` set and no `NO_PROXY`, requests to `localhost` go through the proxy (Q8).

---

## 4. Decisions

### 4.1 Agreed by the owner

CD1–CD5 were agreed before revision 1. CD6–CD17 are revision 1's proposals PD1–PD12, confirmed with the review's changes. CD18–CD32 come from the review. All were agreed on 2026-12-14.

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
| CD19 | **History hygiene on every external request.** Merge consecutive messages from the same role, and make sure the first message after the system message is from the user (§5.5). This fixes CV17, including in existing chats. |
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
| `errors.py` | `InferenceError` hierarchy; classifies responses and exceptions; user-facing messages | C5 |
| `client.py` | `InferenceClient`: auth headers, retries, overflow retry, fallback self-heal, `stream_chat()`, `complete()`, cancellation | C7 |
| `transport.py` | One `httpx.Client` per connection; TLS context, CA file, client certificate, proxy mode | C7, C15 |
| `discovery.py` | `list_models`, server-type detection, context discovery, Test connection steps, connection report | C2, C10, C12 |
| `locality.py` | Host classification (CD12) | C13 |
| `secrets.py` | Environment variable, keychain, fallback file, token command | C9, C16 |
| `telemetry.py` | Per-turn inference record (§5.15) | C14 |
| `policy.py` | Loads managed config from every channel, validates, merges and enforces (enforcement gated by licence) | C21, C22 |
| `egress.py` | Egress record (Team) | C23 |

### 5.2 Connection profile

```python
@dataclass(frozen=True)
class InferenceConnection:
    id: str                      # "builtin:lmstudio", "builtin:ollama", or a uuid
    label: str                   # "Company GPU server"
    server_type: ServerType      # auto | llamacpp | lmstudio | ollama | vllm | openai | azure_openai (a hint, §5.3)
    base_url: str                # "https://llm.example.com/v1" (normalised: /v1 added if missing, except Azure)
    model: str = ""              # required unless the server serves its loaded model
    helper_model: str = ""       # optional model for memory extraction and decomposition (C18, CD31)
    sampling_mode: SamplingMode = "auto"  # auto | model_defaults | qube_settings (auto: by locality, CD20)
    auth: AuthSpec = AuthSpec()  # type: none | bearer | header(name) | azure_key | token_command ; env_var ; command
    extra_headers: tuple[tuple[str, str], ...] = ()   # non-secret headers only
    tls: TlsSpec = TlsSpec()     # ca: system | bundled | file ; ca_file ; client_cert_file ; client_key_file
    proxy: ProxySpec = ProxySpec()  # mode: system | none | url ; url
    connect_timeout_s: float = 20
    stall_timeout_s: float = 180 # longest gap between stream chunks
    wall_timeout_s: float = 900
    context_tokens: int | None = None        # declared by the user or the policy
    learned: LearnedState = LearnedState()   # detected server type and version, locality, checked_at,
                                             # last error, and models: {model_id: ModelCapabilities}
    managed: bool = False                    # from managed config: read-only in the UI
    locality_label: str = ""                 # policy override for the §5.13 label
```

- **Storage (CD7):**
  - `qube.inference.connections`: a list of dicts, without secrets;
  - `qube.inference.activeConnectionId`: default `builtin:lmstudio`;
  - `qube.inference.consents`: `{connection_id: sha256(base_url)}`.

  Add the keys to `assets/config/settings.schema.json`, and change the `qube.engine.mode` description to say that `external` means an inference connection.
- **Built-in connections:**
  - `builtin:lmstudio` at `http://127.0.0.1:1234/v1`, type `lmstudio`;
  - `builtin:ollama` at `http://127.0.0.1:11434/v1`, type `ollama`.

  The port and model can be edited, but the built-ins can't be deleted. Both resolve to `qube_settings` sampling, today's behaviour. Use `127.0.0.1` rather than `localhost` to avoid IPv6 surprises, as `core/network.py` already does.
- **First run, with no saved choice:** use LM Studio if port 1234 answers, else Ollama if 11434 answers, else LM Studio. The choice is then *applied*, not just shown (CV2).
- **`LLMWorker` changes:**
  - `set_provider(port)` becomes `set_active_connection(connection_id)`, and `api_url` goes away.
  - `_is_local_llm_service()` becomes "the connection's locality is this computer".

### 5.3 Server types and capabilities

The server type seeds defaults. The capabilities learned per (connection, model) decide the request (CD23).

| Server type | Typical servers | Seeds: `model` | Seeds: sampling accepted | Extras | Context discovery |
|---|---|---|---|---|---|
| `llamacpp` | llama.cpp `llama-server` | Optional (loaded model) | temperature, top_p, top_k, min_p, repeat_penalty, presence_penalty | `cache_prompt: false` and the KV hint, on this computer only | `GET /props` (Q2) |
| `lmstudio` | LM Studio | Optional (loaded model; LM Studio may load one on demand) | As `llamacpp` | As `llamacpp` | `GET /api/v0/models` (Q3) |
| `ollama` | Ollama | **Required** | temperature, top_p, presence_penalty, frequency_penalty, seed | — | `GET /api/ps` for the loaded runtime context; `POST /api/show` for the maximum (Q1) |
| `vllm` | vLLM, SGLang, NIM | Required | temperature, top_p, top_k, min_p, presence_penalty (**not** `repetition_penalty`, CD20) | `stream_options.include_usage` | `max_model_len` in `/v1/models` |
| `openai` | OpenAI, LiteLLM and other gateways, TGI, hosted providers | Required | temperature, top_p, presence_penalty, frequency_penalty | `max_completion_tokens` where required; `stream_options.include_usage` | None: a declared `context_tokens`, or learned from an overflow error (TGI: optional `GET /info`, Q6) |
| `azure_openai` | Azure OpenAI | The deployment name | As `openai` | `api-key` header; the v1 path, or the deployment path plus `api-version` (Q5) | Declared, or learned from an overflow error |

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
- `context_tokens` and `context_source`: discovered, declared, overflow or truncation;
- `chars_per_token`: calibrated from usage;
- `reasoning`, made of:
  - `seen`: field, inline or none;
  - `switch`: `chat_template_kwargs`, `reasoning_effort`, `think` or none;
  - `switch_works`;
- `checked_at`, `server_version`.

Test connection fills the record (§5.14). Chat-time fallbacks update it: self-heal (CD11), overflow learning and truncation detection (CD21).

### 5.4 Inference client

```python
class InferenceClient:
    def stream_chat(self, conn, request: ChatRequest, *, task: PrimaryEngineTask,
                    cancel: threading.Event) -> Iterator[StreamEvent]: ...
    def complete(self, conn, request: ChatRequest, *, task, timeout_s) -> CompletionResult: ...
    def list_models(self, conn) -> list[ModelInfo]: ...
```

- **Transport (CD9, CD16).**
  - One `httpx.Client` per connection, shared by all threads and rebuilt when the connection changes.
  - Timeouts: connect `connect_timeout_s`, read `stall_timeout_s`, write 30 s, pool 10 s. The wall clock is enforced by the consumer.
  - **Connections to this computer:** `trust_env=False`, so they are never proxied, and `Connection: close`.
  - **Remote connections:** a keep-alive pool. `trust_env` follows the proxy mode, and `verify=` takes the connection's SSL context (§5.12).
- **Headers.**
  - Always: `Content-Type` and `User-Agent: Qube/<version>`.
  - Auth from `secrets.resolve(conn)`.
  - `extra_headers`.
- **Request body.** The body comes from `RequestBuilder` (§5.5). The client adds nothing except `stream_options.include_usage` when the capability allows it. Usage is requested from the start, because CD21, TPS and the egress record all need it.
- **Cancellation.**
  - `cancel` is checked on every chunk.
  - On cancel the response is closed and its connection discarded, not returned to the pool.
  - The result is `Stopped`, which is not an error (§5.8).
  - `LLMWorker._close_active_stream` (`:6278`) closes the client's active response.
- **Retries and fallbacks.** Retries before the first token (CD10), the one overflow retry (CD21) and fallback self-heal (CD11) live here, so every caller gets them.
- **Policy guard (Phase 3).** Before any request, `policy.check_url(conn.base_url)` runs. A blocked URL raises `PolicyBlocked` without touching the network.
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

**Context clamp (CD21).** The prompt estimate plus the token limit must fit `context_tokens` minus a margin. If it doesn't, the token limit shrinks first, down to the floor (`ABSOLUTE_MIN_OUTPUT_TOKENS`); after that, history is re-fitted (§5.9).

**Reasoning control.** §5.10.

### 5.6 Stream parsing

`sse.parse(lines, *, inline_reasoning: bool) -> Iterator[StreamEvent]` follows these rules:

- **Line handling.**
  - `data:` is accepted with or without a following space.
  - `event:`, `id:`, `retry:` and `:` comment lines are ignored.
  - `[DONE]` ends the stream.
- **Chunks with no `choices`, or an empty list** (Azure's `prompt_filter_results`, usage chunks), are not errors. A `usage` object becomes a `Usage` event; other empty chunks are skipped.
- **Content.**
  - `delta.content` becomes `Content`; `null` counts as empty.
  - Inline `<think>…</think>` (and the other tag pairs `core/redacted_thinking_filter.py` knows) is split out with `ReasoningChannelSplitter` and becomes `Reasoning` (CD18).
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

`TurnStreamConsumer` (CD22) takes `StreamEvent`s and reports through callbacks, which the worker turns into Qt signals. It replaces the inline loop (`:5420–5530`) in C7. Before C7, Phase 0 changes the inline loop in place to read parser events.

- **Answer text.**
  - Filters chosen from the model name: Gemma artefacts (`is_gemma_model_identity`), Harmony leftovers for gpt-oss-family names (`is_reasoning_family_harmony_leak_strip_candidate`), `strip_output_artifacts`.
  - Then the repetition guard and the degeneration observer, as today.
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
| `Unreachable` | Connection refused, DNS failure | "Can't reach {label} ({host}). Check the server is running and this computer can reach it." | Before the first token |
| `TlsUntrusted` | Certificate verify failed | "{host}'s certificate isn't trusted on this computer. Add your organisation's CA in the connection's advanced settings, or ask IT." | No |
| `AuthRejected` | 401, 403 | "{label} rejected the credentials ({status})." | Once after refreshing a token command's token (CD24) |
| `ModelMissing` | 404, or a 400 naming the model ("model is required", "not found", "does not exist"; `type: not_found_error`) | "{label} has no model named “{model}”. Pick one in Settings → AI & Models." | No |
| `ContextOverflow` | 400 with `context_length_exceeded`, "maximum context length", "exceeds" | Shown only if the automatic retry also fails: "This conversation is longer than {model}'s context ({n} tokens). Start a new chat or lower Chat history." | **Once**, after learning the limit and re-fitting (CD21) |
| `UnsupportedParam` | 400 naming a parameter or an unsupported value (`error.param`, `code: unsupported_parameter` / `unsupported_value`) | Shown only if the retry also fails | Once (CD11) |
| `RateLimited` | 429 | "{label} is busy. Try again in {s} s." | Before the first token, honouring `Retry-After` |
| `ServerError` | 5xx | "{label} returned an error ({status})." | 502/503/504, before the first token |
| `Timeout` | Connect timeout | "{label} didn't answer within {s} s." | Before the first token |
| `Stall` | Read timeout between chunks (`httpx.ReadTimeout`; with `requests`, a `ConnectionError` wrapping `ReadTimeoutError`, CV24) | "{label} stopped sending for {s} s; the reply may be incomplete." | No |
| `ContentFiltered` | `finish_reason: content_filter`; 400 with `code: content_filter` | "{label}'s content filter blocked this {request\|reply}." | No |
| `EmptyAnswer` | Stream ended with no answer text | After reasoning: "{model} used its whole budget thinking and gave no answer. Try again, or raise the reply length limit." Otherwise: "{label} returned an empty reply." | Helper jobs: once (§5.10). Chat: no |
| `StreamError` | §5.6 | "{label} stopped the reply: {message}" | No |
| `PolicyBlocked` | §5.16 | "Your organisation doesn't allow {host}." | No |
| `Stopped` | User Stop | No notice: the partial reply stays as it is | No |

- **Classification** reads `error.type`, `error.code` and `error.param` first, then the status, then the message text.
- **How errors reach the user.**
  - They arrive through `turn_notice` with `kind: "connection_error"` and `{error_kind, status, label, host, detail}`.
  - `main.py:_on_llm_turn_notice` (`:838`) and the conversations view render the notice (C5; polished in C12).
  - The "(Connection Error)" token and the "Sorry, my brain encountered an error." text go away for external turns.
- **Partial replies.** If text had already streamed, it is kept and saved with the notice. Today it is lost.
- **Other surfaces.**
  - The status bar shows the same short message.
  - Settings shows each connection's last error.
  - The connection report includes the last 10 (§5.14).

### 5.9 Context window and token counting

- **Which context wins.** For external turns, `_active_context_window()` uses:
  1. the smaller of the discovered context (`caps.context_tokens`) and the declared `context_tokens`, when both exist; Settings shows both;
  2. else whichever of the two exists;
  3. else the Context limit setting (today's behaviour).
- **The Context limit control** in external mode becomes "Server context: 32,768 tokens (read from server)", with an override.
- **Clamp.** §5.5.
- **Overflow retry (CD21).**
  1. On `ContextOverflow`, parse the limit from the message ("maximum context length is N tokens"), store it with source `overflow`, and re-fit.
  2. Re-fit with `fit_history_to_token_budget`, then `retrieval_char_budget`, using the new window.
  3. Retry once, before the first token. A second overflow is shown to the user.
- **Silent truncation (CD21).**
  - When a `Usage` event reports `prompt_tokens` below 0.6 × the estimate, and the estimate is above 2,048 tokens, Qube:
    - logs it;
    - shows "The server may have cut this prompt to {n} tokens. Set the model's context length on the server, or lower Chat history." (once per connection and model);
    - stores `context_tokens = prompt_tokens` with source `truncation`.
  - The 0.6 threshold is a starting value; tune it from telemetry. This is the main defence for Ollama, whose OpenAI endpoint can't set `num_ctx` (CD1, Q1, Q13).
- **Token counts.**
  - Still estimates (`estimate_tokens`).
  - `chars_per_token` per (connection, model) is calibrated from `Usage` as an exponential moving average over the prompt text sent. The estimate then uses the calibrated value instead of 4.0, never going below 3.0.
- **Budgets for large windows.** CV23 is not changed here; that is C19's experiment (§5.19).

### 5.10 Reasoning models

**Phase 0 (C4), on every external stream:**
- Reasoning from a field or inline tags becomes `Reasoning` events (§5.6).
- The consumer sends it to the reasoning block, even though Think is hidden in external mode. A reasoning model then shows progress instead of a blank wait (CV11).
- Reasoning is never spoken, never part of the answer, never saved as the answer, and never sent to memory extraction.

**Phase 1 (C11):**
- **The reasoning switch, learned at Test connection (§5.14).** The candidates, by server:
  - vLLM, SGLang and llama-server: `chat_template_kwargs: {"enable_thinking": false}`;
  - OpenAI and gpt-oss on any server: `reasoning_effort: "low"` (`"minimal"` where accepted);
  - Ollama: `think: false` or `reasoning_effort` (Q9).

  The probe sends the switch and records `switch_works` from whether reasoning still appeared. Whether gateways pass these fields through is Q16.
- **Helper jobs** (`generate()`, deep research decomposition, memory extraction):
  - send the switch whenever `switch_works`;
  - if the result is `EmptyAnswer` after reasoning, retry once: with the switch if it was untested, otherwise with twice the token limit;
  - log `empty_after_reasoning` with the token counts.
- **Deep research synthesis** keeps reasoning when the user had Think on and the connection can reason (§5.10 Phase 2); otherwise it is a helper job as above.
- **Chat turns on a model with `reasoning.seen != none`:**
  - the token limit is the answer budget plus a 4,096-token reasoning allowance, clamped to the context (§5.5);
  - `completion_tokens_details.reasoning_tokens`, when reported, feeds telemetry to tune the allowance;
  - `EmptyAnswer` after reasoning is shown, not retried, because the user has already watched the reasoning.

**Phase 2 (C17), the Think toggle for external connections:**
- It appears when `reasoning.switch_works` for the connection's model.
- On, it sends the switch "on" (`enable_thinking: true`, `reasoning_effort: "medium"`, `think: true`). Off, it sends the switch "off".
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
  - `system` (default from Phase 2): `truststore.SSLContext`, so the OS trust store is used, including any company CA that IT installed;
  - `bundled`: certifi, today's behaviour, and the only mode until C15;
  - `file`: certifi plus a PEM file.

  A client certificate (mTLS) is loaded with `load_cert_chain`.
- **App-wide system certificates (CD30).** A setting under Advanced and a policy key, `network.use_system_certificates`, off by default. When on, `truststore.inject_into_ssl()` runs at startup, so downloads, web search and knowledge adapters also use the OS trust store.
- **Plain HTTP (CD8).**
  - Allowed for this computer.
  - Allowed with a warning on private networks.
  - Refused for internet hosts unless a policy names the host.
  - A Team policy may require HTTPS for everything except this computer.
- **Proxy.** Three modes:
  - `system`: environment variables and the OS proxy settings. `httpx` reads them through `urllib.request.getproxies()`, as `requests` does.
  - `none`.
  - an explicit URL.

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
- **Gateway attribution (CD24).** A policy key, `inference.attribution`, off by default. When on, requests carry the OpenAI `user` field with an opaque per-install id (a random UUID stored in settings, never the OS user name), so a gateway can rate-limit and attribute per seat.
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
- **Model:** filled from the server, with a refresh button. Free text where the server has no list. If the server lists exactly one model, it is chosen.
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

**Where Qube looks (CD14).** The first source found wins; Qube never merges across sources:

1. `QUBE_POLICY_FILE`;
2. Windows: `HKLM\SOFTWARE\Policies\dagaza\Qube`. The value `Policy` (REG_SZ) holds the JSON document; individual values may override top-level keys;
3. macOS: `/Library/Managed Preferences/com.dagaza.Qube.plist` (configuration profile), with the same keys as the JSON;
4. a JSON file:
   - Windows `%ProgramData%\Qube\policy.json`;
   - macOS `/Library/Application Support/Qube/policy.json`;
   - Linux `/etc/qube/policy.json` (Flatpak: Q10).

On Linux and macOS, a file the current non-root user can write is treated as unmanaged, and Settings says so.

```json
{
  "schema": "qube.policy/1",
  "organisation": "Example Ltd",
  "inference": {
    "connections": [
      {
        "id": "example-gpu",
        "label": "Example GPU cluster",
        "server_type": "vllm",
        "base_url": "https://llm.example.com/v1",
        "model": "llama-3.3-70b-instruct",
        "helper_model": "llama-3.1-8b-instruct",
        "auth": {"type": "bearer", "env_var": "EXAMPLE_LLM_KEY"},
        "tls": {"ca": "system"},
        "locality_label": "Example Ltd network",
        "consent": "preacknowledged"
      }
    ],
    "default_connection": "example-gpu",
    "attribution": false,

    "lock_engine": true,
    "allow_internal_engine": false,
    "allow_user_connections": false,
    "allowed_base_urls": ["https://llm.example.com/*", "http://127.0.0.1:*"],
    "allow_http_hosts": [],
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

A token-command connection uses `"auth": {"type": "token_command", "command": ["az", "account", "get-access-token", "..."]}`.

**Which keys need which edition:**

- **Free (CD3):**
  - `connections`, including token commands;
  - `locality_label` and `consent: "preacknowledged"` (CD13);
  - `default_connection`, applied at first start and whenever the user hasn't made a choice of their own;
  - `attribution`;
  - `network.use_system_certificates`;
  - `bootstrap.model_source_dir`.
- **Team, through `has_feature("policy.org_profile_enforce")`:** `lock_engine`, `allow_internal_engine`, `allow_user_connections`, `allow_http_hosts`, `require_tls`, `egress_record`.
- **Team, through `has_feature("policy.external_server_allowlist")`:** `allowed_base_urls`.
  - Patterns cover the scheme, the host (leading `*.` only), the port (`*` allowed) and a path prefix.
  - They are enforced in the client on every request (§5.4) as well as in the UI, so editing `settings.json` doesn't get around them. This guards against mistakes, not against a user with admin rights; network egress rules are the real control.

**Edge cases:**

- **Without the licence (CD15):** enforcement keys are ignored and a warning is logged. Settings shows "Your organisation's restrictions need a Qube Team licence; they are not enforced on this device."
- **An invalid policy** is ignored as a whole. The validation error appears in Settings, in the log and in the connection report.

### 5.17 Egress record (Phase 3, Team)

`~/.qube/logs/inference_egress.jsonl`, rotated like the other logs. One line per request, with no content:

```
ts, connection_id, host, locality, model,
task (chat | memory_extraction | deep_research_decompose | deep_research_synthesis | kv_hint | test),
request_bytes, response_bytes, prompt_tokens, completion_tokens, cached_tokens (when reported),
status, error_kind, duration_ms, ttft_ms
```

- **When it is written:** when the policy sets `egress_record` and a Team licence is present.
- **What it is:** the inference half of the planned session egress export (`audit.session_egress_export`, capability `team.audit_export`).
- **How it is presented (CD25):** as an egress record for the privacy report. The file is on the user's own machine and the user can edit it, so compliance audit stays on the customer's gateway. The deployment guide says so.

### 5.18 Enterprise (Phase 4, outline)

- **OIDC SSO** (`enterprise.sso`).
  - `AuthSpec.type = "oidc"` with a `TokenProvider`, using authorisation code with PKCE in the system browser, or device code.
  - Tokens and refresh tokens are kept in the keychain, refreshed before they expire, and refreshed once on a 401.
  - This is for gateways that accept the user's identity-provider token when the token command (CD24) isn't enough: no suitable CLI on the machine, or a sign-in the CLI can't do.
- **Policy server** (`enterprise.policy_server`). It fetches the §5.16 document from an HTTPS URL and verifies its signature, with the licence signing in `core/licensing/sign.py` as the model. It needs its own decision on hosting and key management before any build.

### 5.19 Measured experiments (Phase 2)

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

**C2 — Send a model, picked from the server's list** (was C1).

- Minimal `core/inference/capabilities.py`: the `llamacpp`, `lmstudio` and `ollama` server types, and `model_required`.
- Minimal `core/inference/connections.py`: the built-ins only, plus the `qube.inference.*` settings keys (CD7).
- `discovery.list_models()`: `GET /v1/models` (with `data: null` → empty), falling back to Ollama's `/api/tags`.
- A **Model** selector in the Engine & routing card, filled when a provider is chosen and on refresh. If the server lists exactly one model, it is chosen.
- Every request carries `model` when one is set. For Ollama with no model chosen, Qube asks the user to pick one instead of sending.
- Help: correct the FAQ's "another PC" bullet (CV13) and describe the Model selector.
- **Acceptance:**
  - With Ollama running and a model pulled, a chat turn streams a reply, and memory extraction and deep research reach Ollama.
  - LM Studio with no model chosen behaves as today.
  - Unit tests assert that every call site's payload includes `model`.
  - The CV3 `xfail` marker is removed.

**C3 — Save and apply the provider choice** (was C2).

- `activeConnectionId` is saved when the user selects a provider. It is applied when the worker starts (`LLMWorker.__init__`) and whenever the setting changes (the settings-changed path in `main.py`).
- First run follows the §5.2 rule, and the choice is applied, not just displayed.
- **Acceptance:** choose Ollama and restart, and requests go to 11434 (tested with a fake server on a random port). The label and the target never disagree.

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

**C6 — Prompt layout from the external model** (was C5).

- `_resolve_turn_prompt_layout()` and `_truth_diff_context()` branch on the engine mode (§5.11).
- **Acceptance:** with a Gemma GGUF selected for the internal engine and External active on a Llama model, the turn logs `layout=system_ok`, with a source based on the model id.

**Phase 0 docs:**
- the help FAQ: CV13, the Model selector, provider persistence, and how reasoning models show their thinking;
- the CHANGELOG.

**Phase 0 gate (§7.8).**

### Phase 1 — Any endpoint, reliably (C7–C14)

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

**C8 — Connection profiles** (was C7).

- The full `InferenceConnection` (§5.2), with `sampling_mode` and `learned.models`.
- `ConnectionStore`, and adding, editing and removing connections.
- `AuthSpec` types none, bearer and custom header. Keys are stored through C9.
- **Acceptance:**
  - A connection to the fake server with a bearer key streams a turn.
  - No key appears in `settings.json`.
  - Capabilities stored for one model don't apply to another on the same connection.

**C9 — Secrets** (was C10).

- `secrets.py` (CD4, CD6) and the `keyring` dependency (CD16).
- The fallback file is kept out of `core/state_backup`.
- Keys are redacted in logs and traces.
- **Acceptance:**
  - Keys round-trip through a fake keyring backend.
  - The fallback file has mode 0600.
  - A backup taken with a stored key contains no key.
  - A grep of the logs after a session with a key finds no key.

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

**C11 — Reasoning models: helper jobs and budgets** (CD18 Phase 1).

- The reasoning probe (Test connection step 9).
- The helper-job switch, and the retry once on `EmptyAnswer` after reasoning.
- The reasoning allowance for chat (§5.10).
- `empty_after_reasoning` logging.
- **Acceptance:**
  - Against a fake reasoning model that uses its whole budget unless the switch is sent, deep research decomposition and memory extraction return non-empty results.
  - A chat turn that runs out shows the `EmptyAnswer` notice, and the next turn works.
  - The CV19 `xfail` marker is removed.

**C12 — Settings UI, Test connection and the connection report** (was C8, plus R10).

- The §5.14 card, editor, Test connection steps and connection report.
- The toolbar selector, the status line, and polished error notices.
- **Acceptance:**
  - Against a scripted fake server, each Test connection step fails with its own hint.
  - The report contains no secret (a test greps it for the key and token).
  - The dialog works in light and dark themes.

**C13 — Locality, consent, transparency, help** (was C11).

- `locality.py`, the consent dialog, the "What leaves your device" row, the status texts, and the help and README updates (§9).
- **Acceptance:**
  - Unit tests classify loopback, 10/8, 172.16/12, 192.168/16, 100.64/10, fc00::/7, fe80::/10, a public address and an unresolvable host correctly.
  - The consent dialog appears once per connection and URL, and again after the URL changes.
  - No request carrying user data is sent before consent, and Test connection works before it.

**C14 — Per-turn telemetry** (R11 of the review; can be built alongside C7).

- The §5.15 `inference` block in the routing-debug record, the helper log line, and the rolling summary.
- **Acceptance:**
  - Each field is filled on fake-server turns: success, error, overflow retry, self-heal, reasoning, cached tokens.
  - No message content appears in the block.

**Phase 1 docs:**
- `faq/connect-to-a-company-or-cloud-model.md`;
- the rewritten external-server FAQ;
- `features/settings/ai-models.md`;
- the README wording;
- the CHANGELOG.

**Phase 1 gate (§7.8).**

### Phase 2 — Company networks, Think, measured quality (C15–C20)

**C15 — Company networks and lean installs** (was C12, plus CD28–CD30).

- **TLS.** `truststore` (CD16) as the `system` CA mode, now the default for new remote connections. Also CA files and client certificates.
- **Proxies.** The proxy modes. Loopback is never proxied (Q8).
- **Plain HTTP.** CD8's HTTP rule, including `allow_http_hosts`.
- **System certificates.** The app-wide setting (CD30).
- **First-run models.** `bootstrap.model_source_dir`: first-run downloads copy from a folder or share when it is set (CD29).
- **Lean installs.** Test and fix two setups: external mode with the sidecar off, and a first run without a main model (CD28). Measure what turning the sidecar off costs, using the §7.6 harness on retrieval-heavy items.
- **Acceptance:**
  - With `trustme` CAs, a server signed by a test CA fails as `TlsUntrusted` until its CA file is set.
  - An mTLS server accepts the client certificate.
  - Each proxy mode is checked with a local proxy fixture.
  - First run with `model_source_dir` downloads nothing from the internet.
  - External mode with the sidecar off completes the §7.5 scenarios.

**C16 — More authentication** (was C13, plus CD24).

- Custom header names.
- Azure OpenAI: the key header, plus both the v1 and deployment paths (Q5).
- The token command (§5.12).
- Gateway attribution (`user` field, policy-controlled).
- **Acceptance:**
  - Contract tests on the fake server.
  - A token command that prints JSON with an expiry is cached, and re-run once on a 401.
  - A command that fails gives `AuthRejected` with its stderr, with the token masked.
  - One manual check against a real Azure resource when one is available.

**C17 — The Think toggle for external connections** (rest of the old C14).

- As designed in §5.10, Phase 2.
- **Acceptance:**
  - Think appears only for connections whose model's switch works.
  - On and off change the request, and are reflected in whether reasoning appears.
  - Deep research synthesis honours Think on external.

**C18 — Helper model** (was C16).

- `helper_model` is used for memory extraction and deep research decomposition. Synthesis stays on the main model (CD31).
- **Acceptance:** each task's requests carry the right model.

**C19 — Experiment: large-context profile** (CD26).

- As designed in §5.19; ship only on the decision rule.
- **Acceptance:** results recorded in §13 with the data; the owner decides from them.

**C20 — Experiment: cache-friendly layout** (CD26).

- As designed in §5.19; Q14's measurement first.
- **Acceptance:** results recorded in §13 with the data; the owner decides from them.

### Phase 3 — Managed configuration and governance (C21–C23)

**C21 — Managed configuration and provisioning (free)** (was C17, plus CD14).

- `policy.py`: loading from every channel in §5.16, validation and merging.
- Managed connections are read-only.
- Also covers:
  - `default_connection`, `locality_label` and pre-acknowledged consent;
  - token commands;
  - `attribution`;
  - `network.use_system_certificates`;
  - `bootstrap.model_source_dir`.
- Invalid policies are handled as in §5.16, and a policy file the user can write is treated as unmanaged.
- **Acceptance:**
  - Fixture policies cover every key and every channel: registry through a `winreg` fake, managed prefs through a plist fixture.
  - Qube never writes any policy source.

**C22 — Enforcement (Team)** (was C18).

- `lock_engine`, `allow_internal_engine`, `allow_user_connections`, `allow_http_hosts`, `require_tls` and `allowed_base_urls`, enforced in the client and in the UI, gated by `has_feature` (CD15).
- **Acceptance:**
  - With a Team licence fixture, a URL that isn't allowed is refused in the UI and in the client, even when injected into `settings.json`.
  - Without the licence, the warning appears and nothing is enforced.

**C23 — Egress record (Team) and the deployment guide** (was C19, reduced per CD25).

- As designed in §5.17.
- A deployment guide for device-management tools:
  - policy examples for the JSON file, the registry and configuration profiles;
  - how to inject keys through environment variables or a token command;
  - the CD29 network levers;
  - the egress record's scope.
- **Acceptance:** one line per request for each task kind, and the file contains no content and no secrets.

### Phase 4 — Enterprise (C24–C25)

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
  - Phase 0: LM Studio, Ollama and llama-server on this computer.
  - Phase 1: llama-server on another LAN machine; vLLM or SGLang; a LiteLLM gateway (Docker or a rented GPU). The owner's LAN test machine covers the first two, and the gateway in front of them (§12.9).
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
  - C19 and C20 have their decisions recorded.

---

## 8. Migration, compatibility and packaging

- **Existing users.**
  - `engine.mode = external` with no `qube.inference.*` keys makes `builtin:lmstudio` active, which is today's real target. The exception is when only Ollama answers at the first start after the update.
  - The built-ins use `qube_settings` sampling, so local users' requests change only by gaining `model`, history hygiene and the reasoning split.
  - Internal-engine users see no change.
- **Downgrade.** Older builds ignore the new keys and go back to `localhost:1234`.
- **Dependencies (CD16).**
  - `httpx` is already pinned. It is pure Python; check that PyInstaller collects `httpx`, `httpcore` and `h11` in each platform build.
  - `keyring` (MIT) and `truststore` (MIT) are new.
  - `keyring` uses Windows Credential Manager, the macOS Keychain, or the Secret Service over D-Bus on Linux. PyInstaller needs hidden imports for the keyring backends (`qube.spec`).
  - Flatpak needs `--talk-name=org.freedesktop.secrets` (Q10). AppImage relies on the host's Secret Service, else the fallback file.
  - Add them to `requirements.txt`, `pyproject.toml` and `uv.lock`, and check CI's security audit.
- **Token command.** Runs installed CLIs (`az`, `gcloud`); Qube bundles none of them. A failing command is reported as `AuthRejected` with its stderr.
- **Settings reset.** `core/settings_section_reset.py` must not delete managed connections, or the keys of connections that remain.

---

## 9. Documentation and help

- **Help sources** live under `assets/help/en/source/`. After changing them, run `scripts/compose_help_corpus.py` and `scripts/validate_help_manifest.py`.
  - Rewrite `faq/internal-engine-vs-external-server.md`: connections, locality, context discovery, consent, reasoning models, sampling modes.
  - Rewrite `features/settings/ai-models.md`.
  - Add `faq/connect-to-a-company-or-cloud-model.md` (Phase 1), and `faq/managed-configuration.md` (Phase 3).
- **The deployment guide** (C23): every §5.16 channel, keys through environment variables or a token command, the CD29 network levers, lean installs (CD28), and the egress record's scope (CD25).
- **`README.md`**, lines 52, 167 and 253: "LM Studio or Ollama" becomes "any OpenAI-compatible server".
- **`docs/privacy-policy.md`:** "Third-party inference endpoints" already covers remote endpoints; add the locality labels, consent and attribution.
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
| Someone tampers with the policy | Admin-only locations, the user-writable check, enforcement inside the client; network egress rules remain the real control |

---

## 11. Questions to verify during the build

Each answer becomes a CV row once verified.

| ID | Question | Matters for |
|---|---|---|
| Q1 | How to read Ollama's *runtime* context through its API: `/api/show`'s maximum vs `OLLAMA_CONTEXT_LENGTH` and `num_ctx`, and the `/api/ps` field. Whether its OpenAI endpoint accepts any context option | C10 |
| Q2 | The exact `/props` field for the context in current llama.cpp builds | C10 |
| Q3 | LM Studio's context fields (`/api/v0/models` or newer REST endpoints), and loaded vs maximum context | C10 |
| Q4 | `truststore.SSLContext` passed as `httpx`'s `verify=` on Windows, macOS and Linux (a smoke test per OS) | C15 |
| Q5 | Azure OpenAI's v1 path vs the deployment path plus `api-version`; which to default to | C16 |
| Q6 | Whether vLLM, SGLang, NIM and TGI require `model`, and which sampling fields each accepts; TGI's `/info` | C10 |
| Q7 | *Withdrawn in revision 2:* `/tokenize` is not planned (CD21) | — |
| Q8 | Whether loopback requests go through `HTTP_PROXY` on each OS today, and that `trust_env=False` prevents it | C15 |
| Q9 | The reasoning switch on Ollama's OpenAI endpoint (`think` or `reasoning_effort`) | C11 |
| Q10 | Flatpak access to `/etc/qube/policy.json` (through `/run/host/etc`?) and to the Secret Service | C9, C21 |
| Q11 | What `/v1/models` returns on each server type (fields, `owned_by`, `meta`, `max_model_len`), to confirm §5.3 detection | C10 |
| Q12 | Which reasoning switch each server honours, per model family, and what each server does with an unknown switch field | C11 |
| Q13 | Whether Ollama reports `usage.prompt_tokens` after it truncates, so CD21's detection works | C10 |
| Q14 | How often the system message changes between consecutive turns of a session (offline, from routing-debug records) | C20 |
| Q15 | What Stop does to today's external stream: is the partial text kept, or replaced by the error text? | C5 |
| Q16 | Whether common gateways (LiteLLM, Azure API Management) pass `chat_template_kwargs`, `reasoning_effort` and `stream_options` through | C10, C11 |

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
| C1 | — | — | Every later stage tests against it |
| C2 | C1 | Q11 (local servers) | Creates `core/inference/` and the `qube.inference.*` keys |
| C3 | C2 | — | |
| C4 | C1, C2 | Q12 (local servers, from C1's captures) | Needs C2's model name to choose filters. Changes the inline loop in place |
| C5 | C1, C4 | Q15 | History hygiene applies to every external request |
| C6 | C2 | — | |
| C7 | C2–C6 | — | The largest stage; likely split into client and transport, consumer, and call-site migration |
| C8 | C3, C7 | — | Makes remote endpoints reachable (see below) |
| C9 | C8 | Q10 | |
| C10 | C7, C8 | Q1, Q2, Q3, Q6, Q11, Q13, Q16 | |
| C11 | C4, C10 | Q9, Q12, Q16 | |
| C12 | C8–C11 | — | Test connection fills what C10 and C11 learn |
| C13 | C12 | — | Must be done before Phase 1 ships |
| C14 | C7's consumer interface | — | Can be built alongside C7–C13 once that interface is fixed |
| C15 | C7 | Q4, Q8 | |
| C16 | C8, C9 | Q5 | |
| C17 | C11, C12 | Q12 | |
| C18 | C8, C11 | — | |
| C19 | C10, C14 | — | Needs the §7.6 harness and a remote model of 30B+ |
| C20 | C14 | Q14 | |
| C21 | C8, C15, C16 | Q10 | |
| C22 | C21 | — | |
| C23 | C14, C22 | — | |
| C24 | C16 | — | Only after its decision (§5.18) |
| C25 | C21 | — | Only after its decision (§5.18) |

**Release blockers:**

- Phase 0 ships alone (CD32). Its stages use nothing from Phase 1, and they change nothing for internal-engine users.
- C8 makes remote endpoints reachable, so Phase 1 must not ship before C9 (secrets) and C13 (consent) are done.

### 12.9 Test bed (as of 2026-12-14)

- **The suite.**
  - The command is CI's (`.github/workflows/ci.yml:33`): `.venv/bin/python -m pytest tests/ -v --tb=short -m "not packaging"`.
  - `tests/conftest.py` gives every test a temporary `HOME`.
  - Never create a `QApplication`, or set `QT_QPA_PLATFORM`, at module level in a test. Use the `_qube_app` fixture or `setUpClass`.
- **Known local failures on the owner's Linux machine** (2026-12-13):
  - `test_single_instance.py::test_stale_socket_without_ack_allows_listen`, while Qube is running;
  - 1–3 of `test_type_to_search.py::TestShouldHandleTypeToSearch`;
  - `test_window_activation.py::test_screen_for_new_window_falls_back_to_primary`.

  After the last test the run aborts (`QThread: Destroyed while thread … is still running`, exit 134), so pytest prints no summary. Count the results from the progress output, and name failures with `-v`.
- **Baseline.** Confirm any other failure on a detached `main` worktree in a temporary folder (`git worktree add --detach <tmp>/qube-main origin/main`), run with this repo's `.venv/bin/python`. Remove the worktree afterwards.
- **Local servers:**
  - Ollama 0.20.2 at `127.0.0.1:11434`, with no model pulled.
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
  - Large models can freeze it; a 16.8 GB model did on 2026-12-12. Check free memory first, and stay with those runs.
  - The fake server and the contract tests need no model.
- **Scratch.**
  - `../qube-scratch/home` is the `HOME` for runs that would write to `~/.qube`. Set `HF_HUB_OFFLINE=1` unless a download is the point.
  - `../qube-scratch/inference/` holds this project's scripts and outputs.
- **Live web search** (the deep research scenarios; `docs/knowledge_retrieval_followups.md` §7):
  - DuckDuckGo: at least 600 s between searches, and stop at the first block;
  - OpenAlex's keyless quota is about 100 searches per UTC day.
- **LAN test machine (the remote server for Phase 1 and later).** The owner's second computer: Windows 11 (Atlas OS), an NVIDIA RTX 5070 Ti (16 GB, Blackwell), 64 GB RAM.
  - **Who sets it up.** The owner sets it up. An agent on this computer only sends requests to it over the LAN. The owner provides its address and key at run time; neither goes into the repo.
  - **When.** It must be running before Phase 1's kick-off review (§12.3). The review probes it to answer Q6, Q11, Q12, Q13 and Q16 for vLLM, before any Phase 1 code.
  - **Optional earlier use.** During Phase 0, recorded vLLM streams can be added to C1's corpus.
  - **Native Windows servers, the reliable first step:**
    - llama.cpp's own `llama-server` (the official Windows CUDA release, port 8080) for the matrix's "llama-server on another LAN machine" row;
    - optionally Ollama or LM Studio for Windows.

    Each needs a Windows Firewall inbound rule for its port, on the Private profile only.
  - **vLLM.** vLLM has no native Windows support, so it runs in WSL2 (Ubuntu 24.04). These points are unverified as of 2026-12-14; check each in this order:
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
    - Phase 1: a LiteLLM gateway in front of vLLM, for gateway behaviour (Q16) and keys;
    - Phase 2: a reverse proxy with HTTPS from a private CA, for C15.
- **Paid and company endpoints** (OpenAI, Azure, a gateway):
  - only with keys the owner provides for the purpose;
  - keys are passed in environment variables, never written to a file in the repo or to scratch logs.

### 12.10 Resume point

**2026-12-14.**
- Revision 2 of the plan is on `feat/inference-connections-phase0`, after `0cebd6b` (revision 1). Phase 0's code goes on this branch.
- **Next:** Phase 0's kick-off review (§12.3), then C1, on the owner's go.
- **Before Phase 1:** the owner sets up the LAN test machine (§12.9), so that Phase 1's kick-off review can probe it.
- **Next free IDs:** CV31, CD33, Q17. New stages are letter splits of existing ones (§12.3).

Update this paragraph at the end of every session.

---

## 13. Progress log

| Date | Stage | Result | Commit / PR | Notes |
|---|---|---|---|---|
| 2026-12-14 | Plan rev. 1 | Written for review | `0cebd6b` | CD1–CD5 agreed; PD1–PD12 proposed; no code |
| 2026-12-14 | Plan rev. 2 | Independent review folded in; all decisions agreed | — | PD1–PD12 → CD6–CD17 with changes; CD18–CD32 added; CV14 corrected; CV17–CV30 added; Q7 withdrawn, Q11–Q16 added; stages renumbered C1–C25 (Appendix A); §12 expanded into a working guide; no code |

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
