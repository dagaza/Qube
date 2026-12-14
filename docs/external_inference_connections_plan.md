# Qube External Inference Connections — Design and Implementation Plan

**Status:** Proposed. Written 2026-12-14 for the owner's review; no code yet. Building starts only after the owner confirms this plan and its proposed decisions (§4.2).
**Code reference:** `main` at `389c026` (Release 1.4.9). Line numbers below are from that commit; re-check them before editing.
**Audience:** Engineering, and any new session that picks up this work. Start with §12 "Resuming work in a new session".
**Numbering (local to this document):** stages **C1+**, owner decisions **CD1+**, proposed decisions awaiting review **PD1+**, verified findings **CV1+**, questions to verify during the build **Q1+**.
**Last reviewed:** 2026-12-14.

This repository is public. This document holds no customer names, no real conversation text, no keys and no commercial terms; examples use `example.com`.

---

## Contents

1. Purpose and scope
2. Starting state
3. Findings (CV)
4. Decisions (CD, PD)
5. Design
6. Implementation plan
7. Test strategy
8. Migration, compatibility and packaging
9. Documentation and help
10. Risks
11. Questions to verify during the build (Q)
12. Resuming work in a new session
13. Progress log

---

## 1. Purpose and scope

**Goal.** Let Qube use a chat model that runs wherever the user or their organisation chooses:

- **on this computer**, as today: LM Studio, Ollama, llama.cpp server;
- **on a company server**: vLLM, SGLang, NVIDIA NIM, TGI, llama.cpp, Ollama, or an internal gateway;
- **in a cloud tenancy**: Azure OpenAI, OpenAI, a LiteLLM or similar gateway in front of Bedrock or Vertex, or a hosted provider's OpenAI-compatible API.

For organisations, IT can pre-configure the connection and, with a Team licence, lock it down.

**In scope:**

- The chat model and the helper jobs that use it today: chat turns, memory extraction, deep research decomposition and synthesis (§2.2).
- Connection profiles, authentication, company-network TLS and proxies, model and context discovery, error handling, transparency and consent, managed configuration, enforcement, audit logging, and the SSO hook.
- Fixing the bugs in today's External Server (§3) for current users, first.

**Out of scope for the first release:**

- Running the sidecar, embeddings, speech-to-text, text-to-speech or wake word remotely (CD5; §5.16 keeps them as later options).
- A Qube-hosted inference service or proxy (CD2).
- Vendor SDKs (CD1).
- Deploying Qube itself as a multi-user server.

---

## 2. Starting state (2026-12-14)

### 2.1 How External Server works today

- `qube.engine.mode` is `internal` or `external` (`core/app_settings.py:113`). External means "an OpenAI-compatible server on this computer".
- **One URL, held in memory only.** `LLMWorker.api_url = "http://localhost:1234/v1/chat/completions"` (`workers/llm_worker.py:429`). `set_provider(port)` (`:6122`) rebuilds it with another port. Nothing can change the host, scheme or path, and nothing is saved.
- **The provider menu** offers "Ollama (Port 11434)" and "LM Studio (Port 1234)" (`ui/views/settings/handlers/voice.py:598`). At startup the label is picked with `is_port_open` (`core/network.py`), but `set_provider` is not called (`voice.py:610–613`).
- **Every request** is a bare `requests.post` with only `{"Connection": "close"}`:
  - no `Authorization` header and no `model` field;
  - certificates are checked against certifi's bundle (not the OS trust store);
  - proxies come from the environment and system settings.
- **Switching to External** unloads the native model ("one brain at a time", `:6379`). The toolbar model picker shows "Inactive — External Server" (`ui/main_window.py:3131`). The Think button is hidden (`ui/views/conversations_view.py:5649–5666`).

### 2.2 Call sites

| # | Call | Where | Used by | Streams | Notes |
|---|---|---|---|---|---|
| 1 | Main chat turn | `workers/llm_worker.py:5376–5530` | Every chat turn | SSE | `messages`, `temperature`, `max_tokens`, sampling from `_sampling_payload` (`:497`); `cache_prompt: false` on localhost |
| 2 | `generate()` | `:2208–2261` | Memory extraction (`workers/enrichment_worker.py:1182`), deep research decomposition (`workers/deep_research_worker.py:131`, `:225`) | No | No HTTP status check |
| 3 | `_stream_helper_over_http` | `:2393–2470` | Deep research synthesis through `generate_with_progress` (`deep_research_worker.py:210`) | SSE | Reads `reasoning_content`, for progress only |
| 4 | KV flush hint | `_flush_server_kv_hint` (`:594`); callers `notify_active_session_changed` (`:627`) and `_ensure_cross_session_server_flush` | Switching sessions | No | Localhost only (`_is_local_llm_service`, `:515`) |
| 5 | Scenario replay and workflow | `core/conversation_replay.py:444`, `core/scenario_workflow.py:47` | Developer tools | No | Already take a URL and send `model` |

### 2.3 What the external server receives, and what stays local

**Sent to the server.**

- The chat turn as Qube assembles it: the system prompt, the history window, the user's message and attachment text, plus any Library excerpts, memories and web results the router adds.
- A background memory-extraction request after a turn, when memory enrichment is on.
- Deep research's decomposition and synthesis prompts, which include web findings.

**Stays on this computer.**

- The sidecar's work: titles, contradiction judge, reflection labels, episode summaries, query rewrite, source digest, ingest blurbs and companion lines (`docs/sidecar_tasks.md`).
- Embeddings and the Library index.
- Speech-to-text, text-to-speech and wake word.
- All databases and files.

For the consent text: Library *files* never leave the device, but excerpts of them do.

### 2.4 Building blocks to reuse

| Need | Existing piece |
|---|---|
| `/v1/models` URL and readiness poll | `core/scenario_workflow.py:27` (`models_url_from_chat_completions`, `wait_for_external_api`) |
| Keyring access | `core/knowledge/secret_store.py`. Only used when `QUBE_KNOWLEDGE_USE_KEYRING` is set; `keyring` is not in the requirements |
| Credential test and setup UX | `core/knowledge/provider_credential_test.py`, `ui/components/searxng_setup_wizard_dialog.py` |
| Licence gates | `core/capabilities.py:182` declares `team.policy`, `team.external_server_allowlist`, `team.audit_export`, `enterprise.sso` and `enterprise.policy_server`; the feature ids (`policy.org_profile_enforce`, `policy.external_server_allowlist`, `audit.session_egress_export`) are at `:269`. Nothing uses them yet. The `has_feature()` pattern is as in `core/library_pro_features.py` |
| Privacy card | "What leaves your device" (`ui/views/settings/sections/knowledge_web_discovery.py:683`) |
| Turn notices | `LLMWorker.turn_notice` → `main.py:838` (kinds `max_tokens`, `format_retry`) |
| Reasoning UI | The `reasoning_streamed` / `reasoning_finished` signals that native Think uses |
| Prompt layouts | `core/prompt_layout.py` (`resolve_prompt_layout(model_id=…)`) |
| Settings schema | `assets/config/settings.schema.json` |

---

## 3. Findings (verified 2026-12-14, by code reading unless stated)

| ID | Finding | Evidence | Effect | Fixed in |
|---|---|---|---|---|
| CV1 | External mode can only reach localhost | `llm_worker.py:429`, `:6122` | No company or cloud endpoint is possible | C6, C7 |
| CV2 | The provider choice is neither saved nor applied at startup | `voice.py:598–613`; no settings key | After a restart requests always go to port 1234. A user with only Ollama running sees "Ollama" while requests go to 1234 | C2 |
| CV3 | No request carries a `model` field | Call sites 1–4 | Ollama rejects every request. Verified live against Ollama 0.20.2: `400 {"error":{"message":"model is required",…}}`. Strict APIs need `model` too | C1 |
| CV4 | No authentication header, and a new TCP connection for every request (`Connection: close`) | Call sites 1–4 | Endpoints that need a key are impossible; every remote request pays a TLS handshake | C6, C10 |
| CV5 | The main-stream parser only accepts `data: ` with a space (`:5426`), and reads `packet["choices"][0]` while catching only `JSONDecodeError` (`:5433`) | Code | A chunk with an empty `choices` list (Azure's content-filter chunk, usage chunks) raises an exception: the turn shows the generic error and the streamed text is lost. `data:` without a space gives an empty reply. The helper parser (`:2393`) already handles both | C3 |
| CV6 | `generate()` never checks the HTTP status (`:2253–2261`) | Code | Any error becomes `""`, so memory extraction silently does nothing | C4 |
| CV7 | External turns take their prompt layout from the internal model path (`_resolve_turn_prompt_layout`, `:585`); `_truth_diff_context` logs the URL as the model name (`:1709`) | Code | A remote model gets messages shaped for whichever GGUF was last selected | C5 |
| CV8 | In external mode the context window is the Context limit setting (`_active_context_window`, `:1092`), and tokens are estimated (`_turn_token_counter`, `:355`) | Code; the help FAQ already explains it | History and retrieval budgets don't match the server. Ollama's small default context cuts prompts short without any error | C9 |
| CV9 | llama.cpp-specific sampling (`repeat_penalty`, `top_k`, `min_p`) is sent to every server | `_sampling_payload` (`:497`), `:5380` | Strict APIs such as OpenAI and Azure reject unknown parameters with a 400 | C9 |
| CV10 | One generic error for every failure, and any partial text is dropped | `:5516–5525` | The user can't tell a bad key from a server that is down | C4, C8 |
| CV11 | The main stream ignores `reasoning_content`, and Think is hidden for external | `:5430–5440`; `conversations_view.py:5649–5666` | Reasoning models on a server get no Think | C14 |
| CV12 | `cache_prompt` and the KV hint depend on the hostname being localhost | `:515–520` | Fine today; must become dialect plus locality | C9 |
| CV13 | The help FAQ says a provider can point at another PC | `assets/help/en/source/faq/internal-engine-vs-external-server.md` ("Privacy" bullet) | It describes something the UI can't do | C1 (wording), C11 |
| CV14 | Neither `keyring` nor `truststore` is a dependency, and `requests` (2.33.1) trusts certifi only | `requirements.txt` | Company CAs aren't trusted, and there is no keychain storage | C10, C12 |
| CV15 | `settings.json` is part of state backups | `core/state_backup/paths.py:27` | Secrets must not be stored in `settings.json` | C10 (PD1) |
| CV16 | Licence capabilities for policy, allowlist, audit and SSO are declared but unused | `core/capabilities.py:182`, `:269` | Ready to gate C18–C20 | C18–C20 |

From `requests`' proxy rules but not reproduced: on Linux, with `HTTP_PROXY` set and no `NO_PROXY`, requests to `localhost` go through the proxy (Q8).

---

## 4. Decisions

### 4.1 Agreed by the owner (2026-12-14)

| ID | Decision |
|---|---|
| CD1 | **One wire protocol.** Qube talks to every inference server through the OpenAI-compatible Chat Completions API (`/v1/chat/completions`, `/v1/models`), with per-server dialects (§5.3). No vendor SDKs. Bedrock, Vertex and similar are reached through a gateway (e.g. LiteLLM) or the provider's own OpenAI-compatible endpoint. |
| CD2 | **Connecting is never tier-gated; governance is.** Connecting to any endpoint (this computer, a company network or the cloud) is available in every edition. Team gates enforcement: locked engine, allowlist, required TLS and audit log. Enterprise gates SSO and the policy server. Qube never proxies or resells inference: requests go from the desktop straight to the customer's endpoint, with the customer's credentials. |
| CD3 | **Managed configuration is free; enforcement is Team.** Connections pre-filled from a machine-wide policy file work in every edition. Enforcing the policy's restrictions needs Team. |
| CD4 | **Keychain first.** API keys live in the OS keychain by default, with a fallback when no keychain is available (refined by PD1). |
| CD5 | **Everything else stays local in the first release.** The sidecar, embeddings, speech-to-text, text-to-speech and wake word keep running on this computer. |

### 4.2 Proposed, to confirm in review

These are design choices made while writing this plan. Each becomes a CD row when the owner confirms it, or changes.

| ID | Proposal | Why |
|---|---|---|
| PD1 | The keychain fallback is a separate file, `~/.qube/secrets/inference.json` (mode 0600), kept out of state backups. Not `settings.json` | CV15: `settings.json` is backed up |
| PD2 | Connections are stored in `settings.json` under `qube.inference.*`, without secrets. Phase 0 creates these keys in their final shape, so Phase 1 extends them instead of migrating | One migration instead of two |
| PD3 | No "skip certificate verification" option. Plain `http://` is allowed for this computer and for private networks (the latter with a warning), and refused for internet hosts. Company CAs come from the OS trust store or a CA file | Avoids a setting users would be told to switch on |
| PD4 | Connections to this computer keep `Connection: close`, today's tested behaviour. All other connections use a pooled keep-alive session | No regression for LM Studio and Ollama; lower latency for remote servers |
| PD5 | Retry only before the first token: connection errors and 429/502/503/504, at most 2 retries, honouring `Retry-After` up to 20 s | Never duplicates text the user has already seen |
| PD6 | **Parameter self-heal.** When a 400 names an unsupported parameter, drop it, retry once, and remember it for that connection | Strict servers work without the user knowing parameter names |
| PD7 | **Locality from the resolved address.** Loopback → this computer. Private, link-local, ULA and CGNAT (100.64/10, e.g. Tailscale) → private network. Anything else, or an unresolvable host → internet. A policy may label hosts | Drives the labels, consent and the plain-HTTP rule |
| PD8 | **One-time consent.** Before the first request to anything not on this computer, the user confirms once per connection and URL. A managed connection may pre-acknowledge it, which turns the dialog into a banner | Library excerpts and memories leave the device |
| PD9 | **Policy file.** JSON at a fixed path per OS (§5.13), or at `QUBE_POLICY_FILE`. Read at startup and when Settings opens. Never contains secrets | Easy to deploy with device-management tools; no secrets in files IT copies around |
| PD10 | **Without a Team licence**, a policy's enforcement keys are ignored, logged, and Settings says so. Provisioned connections still appear (CD3) | Follows CD2 and CD3 |
| PD11 | New runtime dependencies `keyring` and `truststore`; new dev dependency `trustme` for TLS test certificates | CV14 |
| PD12 | One branch per phase, `feat/inference-connections-phase<N>` from `main`; one PR per phase, with stages as commits. The owner merges | Matches the project's workflow |

---

## 5. Design

### 5.1 Overview

```
 Settings UI ── Connections dialog ── Test connection
      │                                   │
      ▼                                   ▼
 ConnectionStore ◄── policy.json (managed, §5.13)    Secrets (env / keychain / fallback file)
      │ active connection                                  │
      ▼                                                    ▼
 LLMWorker ──► InferenceClient ──► Transport (TLS, proxy, keep-alive) ──► server
   chat turn      │ dialect shaping (§5.3)
   generate()     │ SSE parsing (§5.5), errors (§5.6), retries, self-heal
   helper stream  │ policy guard + audit (Team, §5.13–5.14)
   KV hint        ▼
              StreamEvents: content · reasoning · finish · usage · error
```

New package `core/inference/`. It doesn't import Qt, so it can be tested without a UI.

| Module | Responsibility | Stage |
|---|---|---|
| `connections.py` | `InferenceConnection` dataclass and serialisation; built-in connections; `ConnectionStore` (merges settings and policy, holds the active connection, notifies listeners) | C1, C2, C7 |
| `dialects.py` | `Dialect` enum and `DialectSpec`: allowed and renamed parameters, whether `model` is required, discovery probes, KV-hint support, reasoning fields | C1, C9 |
| `sse.py` | Tolerant SSE → `StreamEvent` parser | C3 |
| `errors.py` | `InferenceError` hierarchy; classifies responses and exceptions; user-facing messages | C4 |
| `client.py` | `InferenceClient`: builds requests and auth headers, retries, self-heal, `stream_chat()`, `complete()`, cancellation | C6 |
| `transport.py` | One `requests.Session` per connection and thread; TLS context, CA file, client certificate, proxy mode | C6, C12 |
| `discovery.py` | `list_models`, dialect detection, context discovery, Test connection steps | C1, C8, C9 |
| `locality.py` | Host classification (PD7) | C11 |
| `secrets.py` | Environment variable, keychain and fallback file (CD4, PD1) | C10 |
| `policy.py` | Loads, validates, merges and enforces the policy (enforcement gated by licence) | C17, C18 |
| `audit.py` | Egress log (Team) | C19 |

### 5.2 Connection profile

```python
@dataclass(frozen=True)
class InferenceConnection:
    id: str                      # "builtin:lmstudio", "builtin:ollama", or a uuid
    label: str                   # "Company GPU server"
    dialect: Dialect             # auto | llamacpp | lmstudio | ollama | vllm | openai | azure_openai
    base_url: str                # "https://llm.example.com/v1" (normalised: /v1 added if missing, except Azure)
    model: str = ""              # required unless the dialect serves its loaded model
    helper_model: str = ""       # optional cheaper model for memory extraction and deep research (C16)
    auth: AuthSpec = AuthSpec()  # type: none | bearer | header(name) | azure_key ; env_var (optional)
    extra_headers: tuple[tuple[str, str], ...] = ()   # non-secret headers only
    tls: TlsSpec = TlsSpec()     # ca: system | bundled | file ; ca_file ; client_cert_file ; client_key_file
    proxy: ProxySpec = ProxySpec()  # mode: system | none | url ; url
    connect_timeout_s: float = 20
    stall_timeout_s: float = 180 # longest gap between stream chunks
    wall_timeout_s: float = 900
    context_tokens: int | None = None        # declared by the user or the policy
    learned: LearnedState = LearnedState()   # discovered context, detected dialect, rejected params,
                                             # reasoning field seen, locality, checked_at
    managed: bool = False                    # from the policy: read-only in the UI
    locality_label: str = ""                 # policy override for the §5.10 label
```

- **Storage (PD2):**
  - `qube.inference.connections`: a list of dicts, without secrets;
  - `qube.inference.activeConnectionId`: default `builtin:lmstudio`;
  - `qube.inference.consents`: `{connection_id: sha256(base_url)}`.

  Add the keys to `assets/config/settings.schema.json`, and change the `qube.engine.mode` description to say that `external` means an inference connection.
- **Built-in connections:**
  - `builtin:lmstudio` at `http://127.0.0.1:1234/v1`, dialect `lmstudio`;
  - `builtin:ollama` at `http://127.0.0.1:11434/v1`, dialect `ollama`.

  The port and model can be edited; the built-ins can't be deleted. Use `127.0.0.1` rather than `localhost` to avoid IPv6 surprises, as `core/network.py` already does.
- **First run, with no saved choice:** LM Studio if port 1234 answers, else Ollama if 11434 answers, else LM Studio. The choice is then *applied*, not just shown (CV2).
- **`LLMWorker` changes:** `set_provider(port)` becomes `set_active_connection(connection_id)`, and `api_url` goes away. `_is_local_llm_service()` becomes "the connection's locality is this computer".

### 5.3 Dialects

| Dialect | Typical servers | `model` | Sampling sent | Extras | Context discovery | Model list |
|---|---|---|---|---|---|---|
| `llamacpp` | llama.cpp `llama-server` | Optional (the loaded model) | temperature, top_p, top_k, min_p, repeat_penalty, presence_penalty | `cache_prompt: false` and the KV hint, on this computer only | `GET /props` (Q2) | `/v1/models` |
| `lmstudio` | LM Studio | Optional (the loaded model; LM Studio may load one on demand when named) | As `llamacpp` | As `llamacpp` | `GET /api/v0/models` (Q3) | `/v1/models` |
| `ollama` | Ollama | **Required** | temperature, top_p, presence_penalty, frequency_penalty, seed | — | `POST /api/show` for the model's maximum; runtime context (Q1) | `/v1/models` or `/api/tags` |
| `vllm` | vLLM, SGLang, NIM (Q6) | Required | temperature, top_p, top_k, min_p, `repetition_penalty` (renamed), presence_penalty | `stream_options.include_usage` | `max_model_len` in `/v1/models` | `/v1/models` |
| `openai` | OpenAI, LiteLLM and other gateways, TGI, hosted providers | Required | temperature, top_p, presence_penalty, frequency_penalty | `max_completion_tokens` where required (through self-heal, PD6); `stream_options.include_usage` | None: a declared `context_tokens` is required (TGI: optional `GET /info`, Q6) | `/v1/models` |
| `azure_openai` | Azure OpenAI | The deployment name | As `openai` | `api-key` header; either the v1 path, or the deployment path plus `api-version` (Q5) | Declared | Deployment list where allowed, else typed |

**`auto`** is the default in the editor. Test connection probes these endpoints in order:

1. `GET /api/version`: Ollama.
2. `GET /props`: llama.cpp.
3. `GET /api/v0/models`: LM Studio.
4. `GET /v1/models`: `vllm` if entries carry `max_model_len`, else `openai`.

The detected dialect is stored in `learned` and shown in the editor; the user can override it.

**Repeat penalty.** Qube's `repeat_penalty` (llama.cpp scale, 1.0 = off) is sent to vLLM unchanged as `repetition_penalty`. It is not sent to the `openai` dialects, whose `presence_penalty` and `frequency_penalty` work differently.

### 5.4 Inference client

```python
class InferenceClient:
    def stream_chat(self, conn, messages, params: GenParams, *, task: PrimaryEngineTask,
                    cancel: threading.Event) -> Iterator[StreamEvent]: ...
    def complete(self, conn, messages, params, *, task, timeout_s) -> CompletionResult: ...
    def list_models(self, conn) -> list[ModelInfo]: ...
```

- **Request building.** `DialectSpec.shape(params)` builds the body from:
  - `model` (for helper tasks, `helper_model` when it is set);
  - the messages and temperature;
  - the token limit (`max_tokens` or `max_completion_tokens`);
  - the sampling the dialect allows, minus `learned.rejected_params`.
- **Headers.** `Content-Type`, auth from `secrets.resolve(conn)`, `extra_headers`, and `User-Agent: Qube/<version>`. Connections to this computer also send `Connection: close` (PD4).
- **Sessions.** One `requests.Session` per connection per thread (`threading.local`). Each session gets an HTTPAdapter with the connection's TLS context (§5.9). `trust_env` follows the proxy mode, and loopback is never proxied. Sessions are rebuilt when the connection changes.
- **Cancellation.** `cancel` is checked on every chunk. On cancel the response is closed and its connection discarded, not returned to the pool. `LLMWorker._close_active_stream` (`:6278`) closes the client's active response.
- **Retries and self-heal.** Retries (PD5) and self-heal (PD6) live here, so every caller gets them.
- **Policy guard (Phase 3).** Before any request, `policy.check_url(conn.base_url)` runs. A blocked URL raises `PolicyBlocked` without touching the network.
- **Audit hook (Phase 3).** After each request, one metadata record is written (§5.14).
- **Logging.**
  - Headers are never logged, and query values in logged URLs are masked.
  - Request bodies are logged only through the existing truth-diff and LLM-debug paths, which already log payloads; payloads contain no secrets.
  - `_truth_diff_context` records the connection's label and model instead of the URL (CV7).

**Call-site migration (C6):**

| Today | Becomes |
|---|---|
| Main stream (`:5376–5530`) | A loop over `client.stream_chat()` events. The repetition and degeneration guards, TTS sentence queue, TTFT/TPS metrics and truncation notice stay as they are |
| `generate()` (`:2208`) | `client.complete()`. Errors are logged with their kind. Callers still get `""` on failure, but the log now says why |
| `_stream_helper_over_http` (`:2393`) | An adapter from `stream_chat()` events to the `progress` dict: phase, tokens, text, reasoning |
| `_flush_server_kv_hint` (`:594`) | `client.complete(max_tokens=1)`, only when the dialect supports the KV hint and the server is on this computer |
| `conversation_replay.py:444`, `scenario_workflow.py:47` | `client.complete()` and `client.list_models()`, with a temporary connection built from the URL |

### 5.5 Stream parsing

`sse.parse(lines) -> Iterator[StreamEvent]` follows these rules:

- **Line handling.**
  - `data:` is accepted with or without a following space.
  - `event:`, `id:`, `retry:` and `:` comment lines are ignored.
  - `[DONE]` ends the stream.
- **Chunks with no `choices`, or an empty list** (Azure's `prompt_filter_results`, usage chunks), are not errors. A `usage` object becomes a `Usage` event; other empty chunks are skipped.
- **Content and reasoning.**
  - `delta.content` becomes `Content`; `null` counts as empty.
  - `delta.reasoning_content` or `delta.reasoning` becomes `Reasoning`.
  - `finish_reason` becomes `Finish(reason)`.
- **Errors.**
  - A data line holding `{"error": {...}}` becomes `StreamError(message)`.
  - Malformed JSON lines are skipped and counted; more than 20 in a row becomes a `StreamError`.

The main stream and the helper both use this parser (C3), which fixes CV5.

### 5.6 Errors

| Kind | Detected from | Message in the chat notice | Retried |
|---|---|---|---|
| `Unreachable` | Connection refused, DNS failure | "Can't reach {label} ({host}). Check the server is running and this computer can reach it." | Before the first token |
| `TlsUntrusted` | `SSLError`, certificate verify failed | "{host}'s certificate isn't trusted on this computer. Add your organisation's CA in the connection's advanced settings, or ask IT." | No |
| `AuthRejected` | 401, 403 | "{label} rejected the API key ({status})." | No |
| `ModelMissing` | 404, or a 400 naming the model ("model is required", "model … not found", "does not exist") | "{label} has no model named “{model}”. Pick one in Settings → AI & Models." | No |
| `ContextOverflow` | A 400 naming the context length (`context_length_exceeded`, "maximum context length", "exceeds") | "This conversation is longer than {model}'s context ({n} tokens). Start a new chat or lower Chat history." | No (automatic trimming is a later option) |
| `UnsupportedParam` | A 400 naming a parameter | Handled by self-heal; shown only if the retry also fails | Once (PD6) |
| `RateLimited` | 429 | "{label} is limiting requests. Try again in {s} s." | Before the first token, honouring `Retry-After` |
| `ServerError` | 5xx | "{label} returned an error ({status})." | 502/503/504, before the first token |
| `Timeout` | Connect or read timeout | "{label} didn't answer within {s} s." | Connect timeouts only |
| `StreamError` | §5.5 | "{label} stopped the reply: {message}" | No |
| `PolicyBlocked` | §5.13 | "Your organisation doesn't allow {host}." | No |

- **How errors reach the user.**
  - They arrive through `turn_notice` with `kind: "connection_error"` and `{error_kind, status, label, host, detail}`.
  - `main.py:_on_llm_turn_notice` (`:838`) and the conversations view render the notice (C4; polished in C8).
  - The "(Connection Error)" token and the "Sorry, my brain encountered an error." text go away.
- **Partial replies.** If text had already streamed, it is kept and saved with the notice. Today it is lost.
- **Other surfaces.** The status bar shows the same short message, and Settings shows each connection's last error.

### 5.7 Context window and token counting

- **Which context wins.** For external turns, `_active_context_window()` uses the first of these that is known:
  1. the discovered context (`learned`);
  2. the declared `context_tokens`;
  3. the Context limit setting (today's behaviour).

  When both a discovered and a declared value exist, the smaller wins, and Settings shows both.
- **The Context limit control** in external mode becomes "Server context: 32,768 tokens (read from server)", with an override.
- **Token counts** stay estimates (`estimate_tokens`) in Phase 1. In Phase 2 (C15):
  - `stream_options.include_usage`, where the dialect supports it, records real usage for TPS and calibrates the estimate per connection;
  - optional `/tokenize` on llama.cpp and vLLM (Q7).

### 5.8 Prompt layout

External turns take their layout from the connection's model name:

```python
resolve_prompt_layout(model_id=conn.model, model_display_name=conn.model,
                      model_path="", settings_override=None)
```

Servers apply their own chat templates, so the default `system_ok` holds unless the model-name rules say otherwise. Internal turns are unchanged (C5, CV7).

### 5.9 Network and security

- **TLS.** Each connection has its own SSL context:
  - `system` (default): `truststore.SSLContext`, so the OS trust store, including any company CA that IT installed, is used;
  - `bundled`: certifi, today's behaviour;
  - `file`: certifi plus a PEM file.

  A client certificate (mTLS) is loaded with `load_cert_chain`. All of this applies to inference connections only; Knowledge adapters are unchanged (Q4 covers `truststore` with `requests` 2.33).
- **Plain HTTP (PD3).** Allowed for this computer. Allowed with a warning for private networks. Refused for internet hosts. A Team policy may require HTTPS for everything except this computer.
- **Proxy.** Three modes:
  - `system`: environment variables and the OS proxy settings, as `requests` reads them;
  - `none`;
  - an explicit URL.

  Loopback is never proxied (Q8). PAC files aren't supported; the help says so.
- **Secrets (CD4, PD1).** Qube looks for a key in this order:
  1. the connection's `env_var`, which device-management tools can set;
  2. the keychain (`keyring`, service `Qube.Inference`, user = connection id);
  3. the fallback file (mode 0600, kept out of backups), with a visible note: "Stored in a file — no system keychain found".

  Keys never enter `settings.json`, logs, traces, backups or the policy file. Removing a connection deletes its key.
- **What Qube sends.** Only what §2.3 lists. Test connection sends a fixed test prompt, never user data. Qube sends no telemetry to the endpoint beyond the requests themselves.

### 5.10 Locality, consent and transparency

- **Locality.** `locality.classify(host)` (PD7) runs at Test connection and on first use in each session; the result is cached in `learned`. The labels are:
  - "This computer";
  - "Private network", or "Company network" for a managed connection, or the policy's `locality_label`;
  - "Internet".
- **Consent (PD8).** Before the first request to a connection not on this computer, and again if its URL changes, a dialog:
  - names the host;
  - lists what is sent: messages and history, attachment text, Library excerpts, memories, web results, background memory extraction and deep research;
  - lists what isn't: Library files, voice audio, embeddings, the sidecar's work.

  The choices are "Use this connection" and "Cancel". Answers are stored in `qube.inference.consents`. No request of any kind, including background memory extraction and KV hints, is sent before consent.
- **Toolbar.** In external mode the native model selector shows "{label} · {model}", with the locality as an icon and tooltip. Its menu lists the server's models and "Manage connections…". Eject stays disabled.
- **Status text.** "Engine: {label} ({locality})" replaces "Engine: External (localhost)".
- **"What leaves your device"** gains an "AI model" row naming the active connection, its host and its locality.

### 5.11 Settings UI

**Engine & routing card** (`ui/views/settings/sections/ai_models.py:86–106`):

- **AI Engine:** "Internal engine (this computer)" or "External connection".
- **Connection:** the connections, each with its locality tag, plus "Manage connections…".
- **Model:** filled from the server, with a refresh button. Free text where the server has no list.
- **Status line:** e.g. "Connected · llama-3.3-70b · 32k context · Private network", or the last error.

**Connection editor** (new `ui/components/inference_connection_dialog.py`, modelled on the SearXNG wizard):

- **Basic fields:**
  - Name.
  - Server type: Auto-detect, LM Studio, Ollama, llama.cpp server, vLLM / SGLang / NIM, OpenAI-compatible, or Azure OpenAI.
  - Base URL.
  - Authentication: None, API key, API key in a custom header, or Azure key. The key field is masked; "Read from environment variable" is an alternative.
  - Model.
  - Context window: Auto or a number.
- **Advanced** (collapsed):
  - certificate authority: System, Qube's bundle, or File…;
  - client certificate and key;
  - proxy: System, None or URL;
  - timeouts;
  - extra headers.
- **Test connection** runs the steps below and shows ✓ or ✗ with a fix hint for each. Save works even after a failed test, since a server may simply be down, but shows a warning.

**Test connection steps** (`discovery.run_connection_test`), each with its own timeout:

1. The URL parses, and the policy allows it (Phase 3).
2. DNS lookup, giving the locality.
3. TCP and TLS, with certificate errors explained.
4. `GET /models`, checking auth (401/403) and fetching the model list.
5. Dialect detection, when Auto is chosen.
6. The model exists, or the server serves its loaded model.
7. Context discovery.
8. A one-token streamed completion, measuring time to first token and noting whether a reasoning field appeared.

**Managed connections** show a lock and "Set by your organisation", and their fields are read-only. Test connection still works.

### 5.12 Reasoning on external servers (Phase 2)

- **Main stream.**
  - `Reasoning` events go to `reasoning_streamed` and `reasoning_finished`, as with the native engine.
  - Inline `<think>…</think>` in the content goes through the existing redacted-thinking filter (`core/redacted_thinking_filter.py`), so it never appears as answer text.
- **Think toggle for external connections.**
  - It appears when the connection's model is known to reason: either a reasoning field was seen during Test connection, or the model name matches a family `core/qwen3_thinking_policy.py` knows.
  - The request flag depends on the dialect: `chat_template_kwargs.enable_thinking` for vLLM and SGLang, `think` for Ollama (Q9), `reasoning_effort` for OpenAI.
  - Where the dialect supports it, `generate_with_progress(think=True)` stops returning `reasoning_skipped="external"`.

### 5.13 Managed policy (Phase 3)

**Where Qube looks** (the first file found wins):

1. `QUBE_POLICY_FILE`;
2. Windows: `%ProgramData%\Qube\policy.json`;
3. macOS: `/Library/Application Support/Qube/policy.json`;
4. Linux: `/etc/qube/policy.json` (Flatpak: Q10).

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
        "dialect": "vllm",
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

    "lock_engine": true,
    "allow_internal_engine": false,
    "allow_user_connections": false,
    "allowed_base_urls": ["https://llm.example.com/*", "http://127.0.0.1:*"],
    "require_tls": true,
    "audit_log": true
  }
}
```

**Which keys need which edition:**

- **Free (CD3):** `connections`, `locality_label`, `consent: "preacknowledged"` (PD8), and `default_connection`, applied at first start and whenever the user hasn't made a choice of their own.
- **Team, through `has_feature("policy.org_profile_enforce")`:** `lock_engine`, `allow_internal_engine`, `allow_user_connections`, `require_tls`, `audit_log`.
- **Team, through `has_feature("policy.external_server_allowlist")`:** `allowed_base_urls`.
  - Patterns cover the scheme, host (leading `*.` only), port (`*` allowed) and path prefix.
  - They are enforced in the client on every request (§5.4) as well as in the UI, so editing `settings.json` doesn't get around them.

**Edge cases:**

- **Without the licence (PD10):** enforcement keys are ignored and a warning is logged. Settings shows "Your organisation's restrictions need a Qube Team licence; they are not enforced on this device."
- **An invalid policy** is ignored as a whole. The validation error appears in Settings and in the log.

macOS managed preferences (bundle id `com.dagaza.Qube`, `qube.spec:163`) and a Windows registry pointer are later options, not part of Phase 3.

### 5.14 Audit log (Phase 3, Team)

`~/.qube/logs/inference_egress.jsonl`, rotated like the other logs. One line per request, with no content:

```
ts, connection_id, host, locality, model,
task (chat | memory_extraction | deep_research_decompose | deep_research_synthesis | kv_hint | test),
request_bytes, response_bytes, prompt_tokens, completion_tokens (when reported),
status, error_kind, duration_ms, ttft_ms
```

It is written when the policy sets `audit_log` and a Team licence is present. It is the inference half of the planned session egress export (`audit.session_egress_export`, capability `team.audit_export`).

### 5.15 Enterprise (Phase 4, outline)

- **SSO** (`enterprise.sso`).
  - `AuthSpec.type = "oidc"` with a `TokenProvider`, using authorisation code with PKCE in the system browser, or device code.
  - Tokens and refresh tokens are kept in the keychain, refreshed before they expire, and refreshed once on a 401.
  - This is for gateways that accept the user's identity-provider token, such as Azure API Management, Apigee, Kong, or LiteLLM with JWT auth.
- **Policy server** (`enterprise.policy_server`). It fetches the §5.13 document from an HTTPS URL and verifies its signature, using the licence signing in `core/licensing/sign.py` as the model. It needs its own decision on hosting and key management before any build.

### 5.16 Not in the first release (CD5)

- **Remote embeddings** (`/v1/embeddings`).
  - Costs: they change the vector dimensions (a full reindex), send Library chunks off the device during ingest, and need the same consent.
  - Benefit: worth it for organisations that share one embedding service.
- **Remote sidecar.**
  - Costs: the sidecar's foreground budget (1,500 ms) is tight over a network, and ADR 001's constraints still apply.
  - Alternative: a remote *helper model* (C16) covers most of the value for memory extraction and deep research.

---

## 6. Implementation plan

Sizes: S ≤ 1 day, M 2–4 days, L 5+ days of focused work, including tests and docs.

| Phase | Theme | Stages | Edition | Size |
|---|---|---|---|---|
| 0 | Fix External Server for today's users | C1–C5 | All | M |
| 1 | Connections to any endpoint | C6–C11 | All | L |
| 2 | Company networks, reasoning, helper model | C12–C16 | All | L |
| 3 | Managed configuration and governance | C17–C19 | Provisioning: all; enforcement: Team | M–L |
| 4 | Enterprise | C20–C21 | Enterprise | L each; each needs a decision first |

Phase 0 ships on its own, as a fix release. Phases 1 and 2 can ship together if the owner prefers one "connections" release.

### Phase 0 — Fix External Server (C1–C5)

**C1 — Send a model, picked from the server's list.**

- Minimal `core/inference/dialects.py`: the `llamacpp`, `lmstudio` and `ollama` specs and `model_required`.
- Minimal `core/inference/connections.py`: built-ins only, plus the `qube.inference.*` settings keys (PD2).
- `discovery.list_models()`: `GET /v1/models`, falling back to Ollama's `/api/tags`.
- A **Model** selector in the Engine & routing card, filled when a provider is chosen and on refresh. If the server lists exactly one model, it is chosen automatically.
- Every request carries `model` when one is set. For Ollama with no model chosen, Qube asks the user to pick one instead of sending.
- Help: correct the FAQ's "another PC" bullet (CV13) and describe the Model selector.
- **Acceptance:**
  - With Ollama running and a model pulled, a chat turn streams a reply, and memory extraction and deep research reach Ollama.
  - LM Studio with no model chosen behaves as today.
  - Unit tests assert that every call site's payload includes `model`.

**C2 — Save and apply the provider choice.**

- `activeConnectionId` is saved when the user selects a provider. It is applied when the worker starts (`LLMWorker.__init__`) and whenever the setting changes (the settings-changed path in `main.py`).
- First run follows the §5.2 rule, and the choice is applied, not just displayed.
- **Acceptance:** choose Ollama and restart, and requests go to 11434 (tested with a fake server on a random port). The label and the target never disagree.

**C3 — One tolerant stream parser.**

- `core/inference/sse.py` (§5.5), used by the main stream (`:5420–5470`) and by `_stream_helper_over_http`.
- **Acceptance:** fixture streams covering `data:` without a space, an empty-`choices` first chunk, a usage-only last chunk, `null` content and a mid-stream `error` each produce the right text or error. The existing S62/S63 helper tests pass.

**C4 — Real errors.**

- `core/inference/errors.py` with the §5.6 classification.
- `generate()` checks the HTTP status.
- The main stream keeps partial text.
- A `connection_error` turn notice replaces "Sorry, my brain encountered an error." (`main.py:838` and the conversations view).
- **Acceptance:** fake-server cases (refused, 401, 400 "model is required", 404, 429, 500, timeout) each show their own message, and partial text survives a failure mid-stream.

**C5 — Prompt layout from the external model.**

- `_resolve_turn_prompt_layout()` and `_truth_diff_context()` branch on the engine mode (§5.8).
- **Acceptance:** with a Gemma GGUF selected for the internal engine and External active on a Llama model, the turn logs `layout=system_ok` with a source based on the model id.

Phase 0 docs: the help FAQ (CV13, the Model selector, provider persistence) and the CHANGELOG.

### Phase 1 — Connections to any endpoint (C6–C11)

**C6 — Inference client.**

- `client.py` and `transport.py`: sessions (PD4), retries (PD5). TLS stays `bundled` only until C12.
- Migrate every call site in the §5.4 table, including the developer tools, then delete `api_url` and `set_provider`.
- Move the tests that patch `workers.llm_worker.requests.post` (`tests/test_s62_synthesis_wait.py:416`, `:425`; `tests/test_s63_synthesis_reasoning.py:411`, `:432`) to the client or the fake server.
- **Acceptance:**
  - No `requests.post` is left in `workers/llm_worker.py`.
  - LM Studio and Ollama behave as before in manual checks.
  - The full suite matches the `main` baseline.

**C7 — Connection profiles.**

- The full `InferenceConnection` (§5.2), `ConnectionStore`, and adding, editing and removing connections.
- `AuthSpec` types none, bearer and custom header; keys are stored through C10.
- **Acceptance:** a connection to the fake server over HTTPS with a bearer key streams a turn, and no key appears in `settings.json`.

**C8 — Settings UI and Test connection.**

- The §5.11 card and dialog, the toolbar selector, the status line, and polished error notices.
- **Acceptance:** against a scripted fake server, each Test connection step fails with its own hint. The dialog works in light and dark themes.

**C9 — Dialects, discovery, context.**

- All §5.3 dialects, with auto-detection and context discovery.
- `_active_context_window()` as in §5.7.
- Parameter self-heal (PD6).
- `cache_prompt` and the KV hint decided by dialect and locality (CV12).
- **Acceptance:**
  - Contract tests per dialect on the fake server check which parameters are sent, renamed and dropped.
  - A 400 "Unrecognized request argument supplied: top_k" self-heals once and is remembered.
  - History fitting uses the discovered context.

**C10 — Secrets.**

- `secrets.py` (CD4, PD1) and the `keyring` dependency (PD11).
- The fallback file is kept out of `core/state_backup`.
- Keys are redacted in logs and traces.
- **Acceptance:**
  - Keys round-trip through a fake keyring backend.
  - The fallback file has mode 0600.
  - A backup taken with a stored key contains no key.
  - A grep of the logs after a session with a key finds no key.

**C11 — Locality, consent, transparency, help.**

- `locality.py`, the consent dialog, the "What leaves your device" row, the status texts, and the help and README updates (§9).
- **Acceptance:**
  - Unit tests classify loopback, 10/8, 172.16/12, 192.168/16, 100.64/10, fc00::/7, fe80::/10, a public address and an unresolvable host correctly.
  - The consent dialog appears once per connection and URL, and again after the URL changes.
  - No request is sent before consent.

### Phase 2 — Company networks, reasoning, helper model (C12–C16)

**C12 — TLS and proxies.**

- `truststore` (PD11, Q4), CA files, client certificates, the proxy modes, loopback never proxied (Q8), and PD3's HTTP rule.
- **Acceptance:**
  - With `trustme` CAs, a server signed by a test CA fails as `TlsUntrusted` until its CA file is set.
  - An mTLS server accepts the client certificate.
  - Each proxy mode is checked with a local proxy fixture.

**C13 — More authentication.**

- Custom header names, and Azure OpenAI: the key header, plus both the v1 and deployment paths (Q5).
- **Acceptance:** contract tests on the fake server, and one manual check against a real Azure resource when one is available.

**C14 — Reasoning on external servers.**

- As designed in §5.12.
- **Acceptance:**
  - A fake stream with `reasoning_content` drives the reasoning panel.
  - Inline `<think>` never reaches the answer.
  - Think appears only for connections that can reason.

**C15 — Usage and token counts.**

- `include_usage`, TPS from real counts, per-connection calibration of the estimate, and optional `/tokenize` (Q7).
- A per-connection limit on concurrent helper requests, if field use shows the need.

**C16 — Helper model.**

- `helper_model` is used for memory extraction and deep research decomposition. Synthesis stays on the main model unless the owner decides otherwise.
- **Acceptance:** each task's requests carry the right model.

### Phase 3 — Managed configuration and governance (C17–C19)

**C17 — Policy loader and provisioning (free).**

- `policy.py`: loading, validation and merging.
- Managed connections are read-only. Also covers `default_connection`, `locality_label` and pre-acknowledged consent.
- Invalid policies are handled as in §5.13, and a policy file the user can write is treated as unmanaged.
- **Acceptance:** fixture policies cover every key, and Qube never writes the policy file.

**C18 — Enforcement (Team).**

- `lock_engine`, `allow_internal_engine`, `allow_user_connections`, `require_tls` and `allowed_base_urls`, enforced in the client and in the UI, gated by `has_feature` (PD10).
- **Acceptance:**
  - With a Team licence fixture, a URL that isn't allowed is refused in the UI and in the client, even when injected into `settings.json`.
  - Without the licence, the warning appears and nothing is enforced.

**C19 — Audit log (Team).**

- As designed in §5.14, plus a deployment guide for device-management tools: policy examples per OS and how to inject keys through environment variables.
- **Acceptance:** one line per request for each task kind, and the file contains no content or secrets.

### Phase 4 — Enterprise (C20–C21)

- **C20 — SSO token provider** (§5.15). Needs a decision on supported identity providers and flows first.
- **C21 — Policy server** (§5.15). Needs a decision on hosting and signing first.

---

## 7. Test strategy

- **Fake OpenAI-compatible server** (`tests/fixtures/fake_inference_server.py`).
  - `http.server` on a random port, in a thread.
  - Each test scripts what it needs: required auth, a required model, dialect probe endpoints, the §5.5 stream variants, status codes with bodies, `Retry-After`, a slow first token, stalls, a disconnect mid-stream, and request capture for assertions.
  - HTTPS through `trustme` (PD11).
- **Unit tests** for the parser, error classification, dialect shaping, self-heal, locality, secrets (with a fake keyring backend), policy validation and URL matching, and context resolution.
- **Worker tests.**
  - `LLMWorker` in external mode against the fake server: chat turns, `generate()`, the helper stream and cancellation.
  - No `QApplication` at module level, per the project's test rule.
- **Regression.** The full suite after every stage, compared against a `main` worktree because of the known local failures.
- **Manual matrix**, growing by phase:
  - Phase 0: LM Studio and Ollama on this computer.
  - Phase 1: a llama.cpp server on another machine on the LAN; vLLM or a LiteLLM proxy (Docker or a rented GPU).
  - Phase 2: OpenAI or Azure OpenAI, when keys are available; an HTTPS endpoint signed by a company-style CA.

  Each run records the server, its version, the model and the results in §13.

---

## 8. Migration, compatibility and packaging

- **Existing users.**
  - `engine.mode = external` with no `qube.inference.*` keys makes `builtin:lmstudio` active, which is today's real target. The exception is when only Ollama answers at the first start after the update.
  - Internal-engine users see no change.
- **Downgrade.** Older builds ignore the new keys and go back to `localhost:1234`.
- **Dependencies (PD11).**
  - `keyring` (MIT) and `truststore` (MIT).
  - `keyring` uses Windows Credential Manager, the macOS Keychain, or the Secret Service over D-Bus on Linux.
  - PyInstaller needs hidden imports for the keyring backends (`qube.spec`).
  - Flatpak needs `--talk-name=org.freedesktop.secrets` (Q10). AppImage relies on the host's Secret Service, else the fallback file.
  - Add them to `requirements.txt`, `pyproject.toml` and `uv.lock`, and check CI's security audit.
- **Settings reset.** `core/settings_section_reset.py` must not delete managed connections, or the keys of connections that remain.

---

## 9. Documentation and help

- **Help sources** live under `assets/help/en/source/`; afterwards run `scripts/compose_help_corpus.py` and `scripts/validate_help_manifest.py`.
  - Rewrite `faq/internal-engine-vs-external-server.md` (connections, locality, context discovery, consent) and `features/settings/ai-models.md`.
  - Add `faq/connect-to-a-company-or-cloud-model.md`, and `faq/managed-configuration.md` for Phase 3.
- **`README.md`**, lines 52, 167 and 253: "LM Studio or Ollama" becomes "any OpenAI-compatible server".
- **`docs/privacy-policy.md`:** "Third-party inference endpoints" already covers remote endpoints; add the locality labels and consent.
- **`docs/architecture/stack.md`:** an "External connections" line pointing to this document.
- **CHANGELOG**, every release.

---

## 10. Risks

| Risk | Mitigation |
|---|---|
| Users send private data to the cloud without realising | Locality labels, consent before the first send, "What leaves your device", managed labels (§5.10) |
| Secrets leak through settings, backups or logs | Keychain first, a fallback kept out of backups, redaction, and tests that grep backups and logs (C10) |
| Regressions for today's LM Studio and Ollama users | Phase 0 first; PD4; built-ins unchanged by default; contract tests |
| A server's "OpenAI compatibility" differs from the API | Dialects, a tolerant parser, self-heal, the manual matrix |
| Company TLS and proxy setups vary | OS trust store, CA files, mTLS, proxy modes, clear TLS error hints |
| Rate limits or queueing on shared servers | Retries before the first token, 429 messages, a cheaper helper model, an optional concurrency limit (C15) |
| No keychain on some Linux setups | The fallback file, with a visible note |
| Qube's prompts were tuned on small local models | Larger remote models tolerate them; watch the Phase 1 manual runs; layouts by model name (§5.8) |
| Someone tampers with the policy file | Admin-only locations, the user-writable check, enforcement inside the client |

---

## 11. Questions to verify during the build

Each answer becomes a CV row once verified.

| ID | Question | Matters for |
|---|---|---|
| Q1 | How to read Ollama's *runtime* context through its API (`/api/show`'s maximum vs `OLLAMA_CONTEXT_LENGTH` and `num_ctx`; the `/api/ps` field), and whether its OpenAI endpoint accepts any context option | C9 |
| Q2 | The exact `/props` field for the context in current llama.cpp builds | C9 |
| Q3 | LM Studio's context fields (`/api/v0/models` or newer REST endpoints), and loaded vs maximum context | C9 |
| Q4 | `truststore` with `requests` 2.33 through a per-adapter SSL context (not global injection) | C12 |
| Q5 | Azure OpenAI's v1 path vs the deployment path plus `api-version`; which to default to | C13 |
| Q6 | Whether vLLM, SGLang, NIM and TGI require `model`, and which sampling fields each accepts; TGI's `/info` | C9 |
| Q7 | `/tokenize` request and response shapes on llama.cpp and vLLM | C15 |
| Q8 | Whether loopback requests go through `HTTP_PROXY` on each OS today | C12 |
| Q9 | The reasoning switch on Ollama's OpenAI endpoint (`think` or `reasoning_effort`) | C14 |
| Q10 | Flatpak access to `/etc/qube/policy.json` (through `/run/host/etc`?) and to the Secret Service | C10, C17 |

---

## 12. Resuming work in a new session

1. Read §4 (decisions) and §13 (where the work stands). Code references are to `389c026`; re-check line numbers before editing.
2. Building starts only after the owner confirms this plan and the PD rows, which then become CD rows.
3. Work on one stage at a time, in order within a phase, starting with Phase 0.
4. One branch per phase from `main` (PD12). Ask before every commit and, separately, before every push. Never merge; the owner merges.
5. For each stage:
   - write the code and tests;
   - run the full suite and compare it with a `main` worktree;
   - do the §7 manual checks;
   - update this document: an "As built (date)" note under the stage, a §13 row, new CV/CD/Q rows, and "Last reviewed".
6. Privacy: no real conversation text, keys, real hostnames or company names in the repo. Fixtures use `example.com` and generated text.

---

## 13. Progress log

| Date | Stage | Result | Commit / PR | Notes |
|---|---|---|---|---|
| 2026-12-14 | Plan | Written for review | — | CD1–CD5 agreed; PD1–PD12 proposed; no code |
