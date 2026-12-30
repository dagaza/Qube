# Internal engine vs external server

## Common questions

- Should I use Internal or External inference?
- What is the difference between the native engine and LM Studio?
- Does External send my data off the machine?
- Why doesn’t Qube’s **Context limit** match my LM Studio window?
- Do **GPU offload layers** apply on External Server?
- Which model answers when I use LM Studio or Ollama?
- Can Qube use a server on another computer?
- Can I use Qube without downloading models?
- Where does an External Server model’s thinking appear, and can I turn it off?

## What it is

**Internal Engine (native)** runs `.gguf` models inside Qube, with its own **llama.cpp** engine. Your chats stay on this computer. You set **GPU offload layers**, **CPU thread pool**, **Context limit** (`n_ctx`) and **Chat template (internal)** in Qube.

**External Server** sends your chats to a program that runs the model for Qube: **LM Studio** or **Ollama** on this computer, or any other server with an **OpenAI-compatible API**, such as vLLM, SGLang, llama.cpp's server or LiteLLM. It can be on this computer, on your network or on the internet. The server loads the model, and has its own context window, GPU and CPU settings.

Choose **Internal** for privacy without further thought, and for tuning in one place. Choose **External** when you already run models in another tool, want a model that is too large for this computer, or use a server of your company.

## Where to find it

Switch engines in **Settings → AI & Models → Engine & routing** with **AI Engine**. With External Server, pick the server under **Connection** and its model under **Model**. The cogwheel next to **Connection** opens **Manage connections**, where you add other servers: see [Connect to a company or cloud model](connect-to-a-company-or-cloud-model.md). Internal model files live under **Local models** / **Model Manager**; hardware tuning is under **Show advanced hardware settings**.

The line under **Model** says whether the server is connected, where it is, and how large its context window is. If Qube can't reach it, the line says why. In **Conversations**, the tools panel shows the model under the server's name, such as **OLLAMA**, and you can pick another one there.

## What Qube controls on each engine

| Concern | Internal Engine | External Server |
|---------|-----------------|-----------------|
| Model file | Qube `.gguf` in Model Manager | Chosen under **Model**, from the list the server sends; the files stay on the server |
| **GPU offload layers** / **CPU threads** | **Settings → AI & Models → Hardware tuning** | Configure in the **external host** — Qube ignores these |
| **Context limit** | Sets llama.cpp **`n_ctx`**; **reloads `.gguf`** when changed | **Does not configure the server’s window** (see below) |
| **Chat template (internal)** | Qube applies template when building messages | Host applies its own template |
| **Temperature** and the other sampling settings | Apply to every reply | Apply to a server on this computer. A server elsewhere uses the model's own settings (see below) |
| **Max reply tokens** | Applies | Applies |
| **Chat history** window | Qube trims messages before the request | Qube trims messages before the request |
| **Think** button | Shown for models that can reason | Shown once the model was seen to think, unless it always does (see below) |
| VRAM while chatting | Qube holds the loaded `.gguf` | Qube **unloads** native model when you switch to External |

## External Server: without local models

With a server you don't need a chat model on this computer. You can also leave out the small helper model (**Qwen 1.7B Sidecar**, called **Auxiliary cognition** in Settings), which does small jobs in the background.

**At the first start,** click **I use my own server**. Qube then downloads only the search models, which the Library and memories need, and opens the connection settings. If LM Studio or Ollama is running on this computer, it's already chosen there. You can add voice models later in **Settings → Voice & Audio**.

For another choice of models, open **Advanced** and clear those you don't want.

**Without the helper model,** chats, the Library, web search and memories work. This is missing:

- **Chat titles** written by a model. A chat is named after the start of your question instead.
- **Summaries of whole chats** in your memories. Single facts are still saved.
- **The short description** under a new document in the Library.
- **Memory reviews,** which flag doubtful memories in **Memory Manager**.
- **The desktop companion's own lines.**

To get these back, download the helper model in **Settings → AI & Models → Auxiliary cognition**.

## External Server: context limit quirks

This is a common source of confusion:

1. **Qube does not send `n_ctx` (context limit) to the external API.** The size is set where the model is loaded.

2. **The server’s real context window** is whatever was set in **LM Studio**, **Ollama** or on another server (often 4k–128k, depending on the model and the server's settings). Qube cannot raise it from Settings.

3. **Qube fits your prompt to the smaller of two sizes:** your **Context limit** setting, and the window the server reports. LM Studio, Ollama, vLLM, SGLang and llama.cpp's server report it; for others you can enter it in **Manage connections**. Earlier messages and documents that don't fit are left out, and a large attached document goes in as its best passages, with a notice.

   **LM Studio and Ollama can only tell while the model is loaded.** Qube asks Ollama to load the model first, so this works from the first message. If LM Studio hasn't loaded a model yet, Qube goes by your **Context limit** alone for that message; if its window is small, set **Context limit** to the same number.

   **If the server finds a chat too long all the same,** Qube leaves out the oldest messages and asks again, and remembers the size the server named. A line in the chat says so.

4. **Symptoms when host window is smaller than your prompt:**
   - Instructions, earlier messages or the start of a document are ignored: Ollama cuts a prompt that is too long without saying so. Qube tells you when it looks like that
   - `finish_reason: length` on short answers
   - HTTP errors from the host on very large RAG prompts

   **Fix:** Raise the context window on the server, or lower Qube **Chat history**, retrieval scope, or **Context limit** so the assembled prompt fits the **host** window — not just Qube’s slider.

5. **Changing Context limit on External** updates Qube’s stored setting and reply-budget math but **does not reload** anything (unlike Internal, where it reloads the `.gguf`).

See [Generation parameters FAQ](generation-parameters.md) for how prompt pieces share the window.

## External Server: which model answers

- **LM Studio** and llama.cpp's server answer with the model they have loaded, as long as **Model** says **Loaded model**. Pick a model from the list to ask for that one every time. If another model answers all the same, a line in the chat says so.
- **Ollama** and most other servers need a model's name with every request. If the server has exactly one chat model, Qube chooses it for you. If it has several, pick one under **Model**.
- **Refresh** asks the server for its list again, for example after you download a model. Models that only do embeddings or reranking are left out.
- **Type a name…** at the end of the list takes the name of a model the server doesn't list.
- Qube remembers the server, and the model for each server, and uses them again after a restart.
- The first time you switch to **External Server**, Qube looks for LM Studio and then for Ollama, and picks the first one that answers. After that it only changes when you change **Connection**.

## External Server: temperature and sampling

- **On this computer,** the server gets your **Temperature** and the advanced sampling settings, as far as it knows them.
- **On your network or the internet,** the model's own settings apply, because whoever runs the server usually chose them. A note under **Temperature** in Settings says so. There is one exception: a model that was seen to think in circles, see [below](#external-server-when-a-model-thinks-first). Qube's background jobs still ask for a low temperature.
- **To change that,** choose **Temperature and other sampling** under **More options** in **Manage connections**.
- If a server refuses one of these settings, Qube sends the request again without it and remembers that.

## External Server: when a model thinks first

Reasoning models such as Qwen3 or gpt-oss think before they answer.

- **On screen:** the thinking goes in a folded block above the reply. It says **Thinking…** with the seconds, then **Thought for** and the time. Click it to read the thinking.
- **Apart from the answer:** the thinking isn't copied with the reply, sent back to the model with your next message, or used for memories. It isn't read aloud either. Some models only show at the end that a text was thinking; Qube then moves it to the block, but may already have read a few sentences aloud.
- **Turning it on or off:** use the **Think** button under the message field. It's off until you switch it on, and it's the same setting as on the Internal Engine. With **Think** off, Qube asks the server for a reply without thinking, which starts much sooner. With **Think** on, the model thinks first, which can help with hard questions, such as sums, logic, planning and comparisons. For greetings, quick facts, rhymes and short rewrites, leave it off: the thinking mostly costs time there. A click during a reply counts from your next message.
- **When the button appears:** Qube can't know beforehand whether a model thinks. The first reply of a new model may therefore come with thinking, and the button appears after it. **Test connection** finds out earlier.
- **Models that think only when asked:** some models, such as Gemma 4 on vLLM, never think until a request asks them to. Only **Test connection** finds that out, so run it once for such a model to get the button.
- **Models that always think:** some models, or their servers, don't let Qube switch the thinking off. The button then goes away, and Qube tries again after a restart. Look for a setting on the server, or choose another model.
- **Background jobs:** for jobs such as picking out memories, Qube switches the thinking off by itself where the server allows it. The button doesn't change that. Deep research's report follows the button.
- **Its length:** Qube gives such a model extra room for thinking, so that **Max reply tokens** counts for the answer.
- **No answer after the thinking:** Qube asks once more without the thinking, where the server allows it. It also does so as soon as it notices that a model only repeats itself while it thinks. A line in the chat says so. From your next question on, Qube also asks llama.cpp's server, LM Studio, Ollama or vLLM to let this model repeat itself less while it thinks (a presence penalty of 1.5). Where Qube's sampling settings apply, a value of your own stays. **Test connection** makes Qube forget this. Otherwise see **Thinking in circles**, **Spent the whole reply on thinking** and **Stopped after thinking** in the next section.

## External Server: when a reply fails

A line in the chat says what happened, under the reply or in its place. Text that had already arrived stays.

| What the line says | What to do |
|---|---|
| **Can't reach** the server | Start the server, then ask again. For one elsewhere, check the address in **Manage connections** |
| **Needs a key**, or **rejected the credentials** | Enter the key again in **Manage connections** |
| **Doesn't trust the certificate** | Follow the reason in the line. For your company's own authority, choose its certificate file under **More options** in **Manage connections** |
| Wants, or doesn't accept, a **client certificate** | Ask whoever runs the server for one, and choose its file under **More options** in **Manage connections** |
| Can't use a **certificate file** or **key file** | Choose the file again under **More options** in **Manage connections** |
| **Is busy** | Qube has already tried again. Wait a moment |
| **No model loaded**, or no model with that name | Load it on the server, or pick one under **Model** in **Settings → AI & Models** |
| **Longer than the model's context window** | Give the model a longer context on the server, lower **Context limit**, or start a new chat |
| **Didn't answer in time**, or **stopped sending** | The server may be busy or still loading the model; try again |
| Was **thinking in circles** | Ask in other words, or choose another model |
| **Spent the whole reply on thinking** | Try again, or raise **Max reply tokens** |
| **Stopped after thinking** | Click the folded thinking above the line: some models put their answer there. If it isn't there, try again |
| **Content filter** | The server's own rules stopped the reply. Ask in other words |
| **Nothing was sent** | You haven't agreed to this server yet. Send your message again, and Qube asks |
| **Refused the request**, or **returned an error** | The line quotes the server; its own log says more |

## External Server: other Qube-specific behaviour

- **One brain at a time** — switching **AI Engine** to External **unloads** Qube’s native `.gguf` to free VRAM.
- **LM Studio and llama.cpp's server on this computer** — Qube asks them not to reuse one request's prompt for an unrelated one (`cache_prompt: false`).
- **Model reload** — the Conversations **reload** action on External emits **Model Context Updated** status only; it does **not** reload the model on the server.
- **Privacy** — Qube sends your chats only to the server you chose under **Connection**. If it isn't on this computer, Qube asks you before the first message goes there. What the server does with them is up to whoever runs it. That goes for programs on this computer, too: Ollama, for example, also offers models that run in its cloud.

## Internal Engine: quick tuning pointers

- Start **GPU offload layers** conservative; raise until loads fail, then back off (see [Hardware tuning FAQ](hardware-tuning-internal-engine.md)).
- Match **Chat template (internal)** to the model family when replies look malformed.
- Use **Eject loaded model (free VRAM)** before heavy External sessions on the same GPU.

## Also called

local vs external LLM, native engine vs Ollama, on-device vs server inference, GGUF vs API server, LM Studio localhost, remote server, thin client, no local models, without sidecar, OpenAI-compatible server

## How to…

1. Open **Settings → AI & Models**.
2. Select **Internal Engine (native)** to run local `.gguf` models. Download or load files in **Model Manager**; tune **GPU offload layers** under **Show advanced hardware settings**.
3. Select **External Server** and pick a server under **Connection**, then its **Model**. The cogwheel next to **Connection** adds a server.
4. Look at the line under **Model**: it says whether the server is connected and how large its context window is. For long chats and documents, it should have room for your prompts.
5. Switch back to Internal if latency, privacy, or integrated tuning requirements change.

## Related

- [Connect to a company or cloud model](connect-to-a-company-or-cloud-model.md) — add a server, keys, the connection test
- [Hardware tuning FAQ](hardware-tuning-internal-engine.md) — GPU layers, CPU threads, VRAM
- [Generation parameters FAQ](generation-parameters.md) — temperature, context, max reply tokens
- [AI & Models settings](../features/settings/ai-models.md) — engine, connection and model
- [Set up local models workflow](../workflows/set-up-local-models.md) — Internal path
- [Model won't load troubleshooting](../troubleshooting/model-wont-load.md) — when Internal fails
