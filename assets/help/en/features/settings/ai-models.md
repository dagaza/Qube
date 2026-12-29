# AI & Models

## Common questions

- Where are GPU layers in settings?
- What is the difference between Internal Engine and External Server?
- How do I connect to LM Studio or Ollama?
- How do I add another server, such as vLLM or one of my company?
- How do I choose which of the server's models answers?
- Which chat template should I use for my local model?
- How do I tune temperature and context limit?
- What is the difference between context limit and max reply tokens?
- How does chat history interact with Memory?

## What it is

**AI & Models** is the control centre for how Qube runs language models. Choose between **Internal Engine (native)** (local `.gguf` models on your machine) and **External Server** (LM Studio, Ollama and other OpenAI-compatible servers, on this computer or elsewhere). Configure startup behaviour, generation limits, chat style, reasoning skills, hardware tuning, chat templates, and optional auxiliary cognition models.

With the Internal Engine, your chats stay on this computer. With an External Server, they go to the server you chose; if it isn't on this computer, Qube asks you first. **Think** mode and reasoning display live in **Conversations**, not on this page. On an external server, the **Think** button appears once the model was seen to think before it answers; its thinking appears in the same folded block above the reply.

## Generation parameters (how Qube uses them)

These settings apply to **main chat completions** in Conversations (not sidecar/auxiliary models). See [Generation parameters FAQ](../../faq/generation-parameters.md) for the full educative guide; essentials:

| Control | Qube behaviour |
|---------|----------------|
| **Temperature** (default **0.8**) | Baseline sampling randomness for replies. Qube may scale it down slightly on high-risk turns (long threads, structured lists) via an internal risk profile. |
| **Context limit** (default **32,000** tokens) | Shared token pool for system text, retrieval, **Chat history**, your message, and the reply. On the Internal Engine this sets `n_ctx` and **reloads the model** when changed. |
| **Limit maximum reply length** + **Max reply tokens** (default **on** / **4,096**) | Caps new tokens per assistant message. When off, replies grow until the context window is full minus the prompt. The hint below these controls estimates effective reply room. |
| **Chat history** (default **10** messages) | Sliding window of recent session messages in each prompt — not the same as Memory Manager. Synced with the Conversations tools panel. |
| **Show advanced generation settings** | Top-K, Top-P, Min-P, repeat penalty, presence penalty. |

**Conversations → tools panel → GENERATION PARAMETERS** exposes Temperature, Context Limit, and Chat History only (two-way sync with this page). **Max reply tokens** is Settings-only.

**With an External Server that isn't on this computer,** the model's own settings apply in place of **Temperature** and the advanced ones, and a note under **Temperature** says so. You can change that for each connection.

## External Server: connection, model and status

| Control | What it does |
|---------|----------------|
| **Connection** | The server that answers: **LM Studio**, **Ollama**, or one you added |
| **Manage connections** | The cogwheel next to **Connection**. Add, change, test and delete servers. Qube keeps the API key of a server in your system's keychain. See [Connect to a company or cloud model](../../faq/connect-to-a-company-or-cloud-model.md) |
| **Model** | One of the server's models. **Loaded model** leaves it to the server; **Type a name…** takes one it doesn't list |
| **Refresh** | Asks the server for its models again |
| Status line | Whether the server is connected, where it is, how large its context window is, and whether the model thinks before it answers. If Qube can't reach it, why |
| **Copy report** | Copies what somebody who helps you needs to know about the connection. It holds no key and nothing from your chats |

## Custom instructions

The **Custom instructions** card, below **Generation**, holds standing instructions Qube follows in every chat reply, such as the language, length or format you prefer, kept in named profiles. Choose a profile, or **None** for Qube's defaults. Instructions don't choose tools or searches, and Qube's rules on sources still apply. See [Custom instructions](../custom-instructions.md).

## Reasoning skills

**Enable compositional reasoning skills** lets Qube pick some of its own skills by itself; it is off by default. **Your skills…** is where you write your own, and pick them with **@** in a message; they work whether the switch is on or off. See [Your own skills](../your-own-skills.md).

## Hardware tuning (Internal Engine only)

**GPU offload layers** and **CPU thread pool** live under **Show advanced hardware settings**. They apply only when **Internal Engine (native)** is selected — External Server hosts manage their own GPU/CPU. Changing layers or threads **reloads the active `.gguf`**. The slider’s **maximum** is a **memory safe cap** for your hardware (not the layer count of the loaded model); the **Inference stack** table summarizes cap, requested layers, and loaded configuration. See [Hardware tuning FAQ](../../faq/hardware-tuning-internal-engine.md).

## Where to find it

Open **Settings → AI & Models** (settings section `ai.models`). Press **?** for the guided tour (`settings.ai_models`).

**GPU offload layers** and **CPU thread pool** appear under **Hardware tuning** after you enable **Show advanced hardware settings**. **Chat template (internal)** appears after **Show advanced chat template settings**.

## Also called

AI models settings, native engine, local LLM, external server, connection, API key, GPU offload, LM Studio, Ollama, vLLM, NATIVE ENGINE & LOCAL LIBRARY

## How to…

1. **Select an engine** — Use **AI Engine** to switch between **Internal Engine (native)** and **External Server**. With an External Server, pick **Connection** and **Model**. The cogwheel next to **Connection** adds a server.
2. **Manage local model files** — Under **Local models**, review **Model storage**, files **On this device**, and the **Active model** label. Use **Use selected**, **Refresh**, or **Delete** as needed.
3. **Load on startup** — Toggle **Load last used model on startup** if you want Qube to reopen your last Internal Engine model automatically.
4. **Tune generation** — Adjust **Temperature**, **Context limit**, **Limit maximum reply length**, and **Chat history**. Read [Generation parameters FAQ](../../faq/generation-parameters.md) for how these share the context window. Unlock **Show advanced generation settings** for sampling penalties.
5. **Tune GPU layers** — Enable **Show advanced hardware settings**, then adjust **GPU offload layers** and **CPU thread pool**. Read [Hardware tuning FAQ](../../faq/hardware-tuning-internal-engine.md) for VRAM tradeoffs and unified-memory notes.
6. **Match chat templates** — Enable **Show advanced chat template settings**, pick **Chat template (internal)**, and use **Reset** if a model family needs the default again.
7. **Download or load from Model Manager** — Use [Model Manager](../../features/model-manager.md) to fetch `.gguf` files; loading also works from the Conversations tools panel.

## Controls

<!-- GENERATED CONTROLS — do not edit. Run: python scripts/generate_help_reference.py -->
Controls listed top-to-bottom for **Settings → AI & Models**.


### Local models

- **Use selected**
- **Refresh**
- **Delete**
- **On this device**

### Startup

- **Load last used model on startup**

### Generation

- **Temperature**
- **Context limit**
- **Limit maximum reply length**
- **Max reply tokens**
- **Chat history**
- **Show advanced generation settings**
- **Top-K sampling**
- **Top-P sampling**
- **Min-P sampling**
- **Repeat penalty**
- **Presence penalty**

### Custom instructions

- **Dismiss**
- **Profile**
- **New**
- **Rename**
- **Duplicate**
- **Delete**

### Chat style

- **Encourage brief follow-ups on general chat**

### Reasoning skills

- **Enable compositional reasoning skills**
- **Your skills…**
- **Show advanced hardware settings**
- **GPU offload layers**
- **CPU thread pool**
- **Show advanced chat template settings**
- **Reset**
- **Chat template (internal)**

### Auxiliary cognition

- **Download base cognition model**
- **Show advanced engine settings**
- **Use selected**
- **Reset to default**
- **Delete**

- **Reset to default configuration** — restores all settings on this page

## Related

- [Hardware tuning FAQ](../../faq/hardware-tuning-internal-engine.md) — GPU offload layers, CPU threads, VRAM
- [Generation parameters FAQ](../../faq/generation-parameters.md) — temperature, context window, max reply tokens, chat history
- [Model Manager feature](../../features/model-manager.md) — browse and download GGUF models
- [Set up local models workflow](../../workflows/set-up-local-models.md) — end-to-end local model setup
- [Internal engine vs external server FAQ](../../faq/internal-engine-vs-external-server.md) — when to use each
- [Connect to a company or cloud model](../../faq/connect-to-a-company-or-cloud-model.md) — add a server, keys, the connection test
- [Model won't load troubleshooting](../../troubleshooting/model-wont-load.md) — load failures and VRAM issues
- [Custom instructions](../custom-instructions.md) — profiles of standing instructions for every reply
- [Your own skills](../your-own-skills.md) — write an approach once, and pick it with @
