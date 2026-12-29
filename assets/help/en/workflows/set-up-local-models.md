# Set up local models

## Common questions

- How do I run a local LLM in Qube?
- Where do I download GGUF models?
- How many GPU layers should I use?
- How do I install Qube's first models on a computer without internet?

## What it is

This workflow walks you through running models on your machine with Qube’s **Internal Engine (native)**: acquiring a `.gguf`, downloading or selecting it, loading it into chat, and tuning hardware settings when needed.

## Where to find it

Start in **Model Manager** (main navigation) and **Settings → AI & Models**. See [AI & Models settings](../features/settings/ai-models.md) for every control.

## Also called

install local LLM, load GGUF, offline model setup, native engine setup, local inference, air-gapped computer, no internet, QUBE_MODEL_SOURCE_DIR, company rollout

## How to…

1. Open **Settings → AI & Models** and set **AI Engine** to **Internal Engine (native)**.
2. Open **Model Manager**, browse or search Qube Verified models, pick a quantization, and click **Download**. When the file is already on disk, click **Load Model**. For a `.gguf` you copied into the models folder manually, open **Settings → AI & Models → Local models**, select the file, and click **Use selected** (after **Refresh** if needed).
3. Wait for the load to finish, then open the tools panel in **Conversations** and choose the model from **LOCAL LLM** (**Select AI Model**).
4. If performance is poor or load fails, turn on **Show advanced hardware settings** under **Hardware tuning**, then lower **GPU offload layers** or choose a smaller quant.
5. If replies look malformed, turn on **Show advanced chat template settings** and pick a **Chat template (internal)** that matches your model family (**Auto** is the default).

## Install the first models without internet

At its first start Qube downloads the models that it needs for search and titles, and a chat model if you want one. The two voice models, **Whisper Small** and **Kokoro TTS**, are optional: Qube offers each one when you first use voice. For computers without internet, or for many computers at once, it can copy them from a folder:

1. On a computer with internet, install Qube, let the first start finish, and close Qube. If people will use voice, tick the two voice models there, too.
2. Copy its **models** folder to a drive or a network share. It is `~/.qube/models` on Linux and macOS, and `%LOCALAPPDATA%\Qube\models` on Windows. Keep the folders in it as they are.
3. On the other computer, set the environment variable `QUBE_MODEL_SOURCE_DIR` to the full path of that copy, before Qube starts for the first time.
4. Start Qube and choose the same models. Under the progress bar it says **Source: your folder with models**.

- Only what is missing in the folder is downloaded. If that fails, the message names the missing files.
- The folder also counts when you download these models in **Settings** later. Downloads in **Model Manager** always use the internet.
- Give people read access only: Qube uses the files as they are in the folder.

## Related

- [AI & Models settings](../features/settings/ai-models.md) — engine, GPU layers, templates
- [Internal engine vs external server FAQ](../faq/internal-engine-vs-external-server.md) — Internal vs External
- [Model won't load troubleshooting](../troubleshooting/model-wont-load.md) — failures and VRAM
