# Connect to a company or cloud model

## Common questions

- Can Qube use a model on another computer?
- How do I connect Qube to vLLM, llama.cpp or LiteLLM?
- How do I use a model from my company, or a cloud service?
- Where does Qube keep my API key?
- How do I sign in with a token that expires, or with a company account?
- What is sent to the server, and does Qube ask me first?
- The connection test fails. What now?
- Does Qube use my company's proxy?
- What can I send to somebody who helps me with a connection?

## What it is

A **connection** tells Qube which server answers your chats. LM Studio and Ollama on this computer are there from the start. You can add others: on this computer, on your network or on the internet. The server has to speak the **OpenAI API**, as vLLM, SGLang, llama.cpp's server, LiteLLM and many company and cloud services do.

## Where to find it

**Settings → AI & Models → Engine & routing**. Set **AI Engine** to **External Server**, then click the cogwheel next to **Connection**. The window **Manage connections** opens.

## How to add a connection

1. In **Manage connections**, click **New**.
2. Enter the **Address**, such as `https://models.example.com/v1`. Without a path, Qube adds `/v1`.
3. If the server wants a key, set **Sign-in** to **API key** and enter it under **Key**. Some servers take the key in a header of their own: choose **API key in a custom header** and give the header's name.
4. Click **Test connection**. Qube finds out what kind of server it is and which models it has.
5. If the server has several models, pick one with **Choose…** beside **Model**, which asks the server for their names, or type the name. This also works without a test.
6. Click **Save**, then **Use this connection**.

**Name** is what Qube calls the connection. Leave **Context window, in tokens** empty unless the test says that the server doesn't tell. Under **More options** you can read the key from an environment variable, choose whose sampling settings apply, and change how long Qube waits.

## A smaller model for background jobs

If the server has several models, a smaller or cheaper one can do two jobs whose text you don't read: finding what Qube remembers from your chats, and planning the searches of Deep Research. Enter its name under **More options** → **Model for background jobs**. Leave the field empty to use the same model as for chats. Your chats and the reports of Deep Research always use the connection's **Model**.

- **Ollama and LM Studio** may unload the chat's model to load this one. Your next message then waits until it is loaded again.
- The **LM Studio** and **Ollama** connections that come with Qube don't have this field. Add the server as a connection of your own to use it.
- **Test connection** says when the server doesn't list this model. Without it, Qube learns nothing new from your chats, and Deep Research plans its searches with simple rules. The chats go on.

## Azure OpenAI

1. Enter the resource's address, such as `https://my-resource.openai.azure.com`. Qube adds `/openai/v1` and sets **Sign-in** to a key in the header `api-key`.
2. Enter one of the resource's keys under **Key**.
3. Enter the name of your **deployment** under **Model**. It can differ from the model's name, and the server's list may name models that you haven't deployed.

The longer addresses with `/deployments/` or `?api-version=` don't work in Qube. If Azure's content filter stops a question or a reply, the chat says so. This follows Microsoft's documentation and hasn't been tried with a real Azure resource yet.

## A token from a command

Some services take a **token** that lasts an hour or so instead of a key, for example with a company account at Microsoft Entra ID or Google Cloud. If a program on this computer can print such a token, Qube can use it:

1. Sign in with that program in a terminal once, for example with `gcloud auth login` or `az login`.
2. In **Manage connections**, set **Sign-in** to **Token from a command**.
3. Enter the command under **Command that prints the token**, for example `gcloud auth print-access-token`. The service's documentation says which command it needs.

- Qube runs the command when it needs a token, for up to 30 seconds. It keeps the token in memory only, and gets a new one after 50 minutes or when the server refuses the old one.
- The command has to print the token alone, or JSON with `token` and, if you like, `expires_at`.
- Qube runs one program without a shell, so `|`, `>` and `&&` don't work. Put them into a script and enter that.
- If Qube can't find the program, enter its whole path. Put a path with spaces in quotation marks.
- Don't write a password or a key into the command: it is saved in Qube's settings and in backups.
- **After you restore a backup** on another computer, Qube shows you the command and asks before it runs it for the first time.

## Connection test: what each step means

The test sends a few short, fixed texts and nothing of yours.

| Step | When it fails, or has a note |
|---|---|
| **Address**, **Place** | The address has a mistake, or its name isn't found. An `http://` address isn't encrypted (see below) |
| **Connection** | The server isn't running, the port is wrong, or a firewall or a proxy is in the way (see below) |
| **Sign-in** | The key is missing, wrong or no longer valid, or the command gave no token |
| **Server**, **Model** | Something else answers there, the server is still loading, or it doesn't have this model |
| **Reply** | The line says what the server objected to. If it refuses a setting such as Top-K, Qube leaves that out from then on |
| **Context window** | The server doesn't say how large it is. Enter it if you know it; otherwise Qube finds out when a chat gets too long |
| **Thinking** | Whether the model thinks before it answers: by itself, only when asked, or not at all. If Qube can switch that on or off, the **Think** button in **Conversations** decides for your chats |

You can save a connection that fails the test, for example while the server is off.

## Your API key

- It goes into your system's **keychain**: Windows Credential Manager, the macOS Keychain, or the Secret Service on Linux. If there is none, Qube keeps it in a file that only you can read, and says so.
- It is never written to Qube's settings or logs, and it is never shown again. To replace it, type a new one.
- With an **environment variable**, the variable comes before a stored key.
- **Deleting** a connection deletes its key, too.

## What is sent, and when Qube asks

Before the first message goes to a server that isn't on this computer, Qube asks you. It says where the server is and what it gets:

- your messages and the chat so far;
- the text of files you attach, and passages from your Library;
- your memories, custom instructions and skills;
- web results;
- what Qube does with the chat model in the background: picking out memories, and Deep Research.

The rest of your Library, your voice recordings and the chat titles stay on this computer. If you choose **Cancel**, nothing is sent. Qube asks again if the address changes, or if the server moves from your network to the internet.

What the server keeps is up to whoever runs it. **What leaves your device** in **Settings → Privacy & data** shows which server is in use.

**Addresses with http://** aren't encrypted. On your own network Qube warns you, because others there could read your chats and your key. For a server on the internet Qube refuses them: use `https://`.

**Certificates:** for `https://` servers Qube trusts the certificates that your system trusts, with those that your company's IT has installed. If your company's own authority isn't installed on this computer, ask for its root certificate as a PEM file and choose it in **Manage connections** → **More options** → **Certificate file of the server's issuer**. It counts for that connection only, beside the system's certificates. There is no way to switch the check off. For downloads and web search there is a [setting of its own](../features/settings/advanced.md).

**A client certificate** is for servers that let only known computers in. Choose its PEM file under **More options** → **Client certificate file**. If the key is in a file of its own, choose that under **Key file of the client certificate**. The key can't have a password, so make sure that only your account can read the file. Qube keeps the paths, not the files.

## Behind a proxy

Qube reaches servers through the **proxy** that your system is set to, as other programs do. A server on this computer is always asked directly.

- **The server is on your network:** open the connection in **Manage connections** and choose **More options** → **Proxy** → **No proxy**. Or add the server to the proxy exceptions in your system's settings, on Linux to `NO_PROXY`: that counts for other programs, too. A name, an address and a range such as `10.0.0.0/8` all work there. On Windows and macOS a change counts from the next message on; on Linux, restart Qube.
- **The message names the proxy:** the proxy is off, refuses the way, or wants a sign-in. Ask whoever runs your network.
- **Another proxy:** choose **Another proxy** in the same place and enter its address. It counts for that connection only, and the system's exceptions don't apply. A proxy that wants a name and a password works only as your system's proxy, because Qube doesn't save its password.
- **SOCKS proxies** don't work with connections. An automatic setup script (**PAC**) is ignored: Qube then asks the server directly, unless you choose **Another proxy**.

## Get help with a connection

**Copy report**, beside **Test connection** and under the status line in Settings, copies what somebody who helps you needs to know: the kind and address of the server, the model, the last test and recent errors. It holds no key and nothing from your chats. Look through it before you send it, because it names the server.

## What doesn't work yet

- Sign-in with a **company account** in a browser window that Qube opens. Use a key, or a [token from a command](#a-token-from-a-command).
- **Client certificates** that Windows or macOS keeps itself, or whose key has a password. Qube needs them as PEM files.
- APIs that aren't compatible with OpenAI's. A gateway such as LiteLLM can translate for them.
- **Embeddings, search, voice** and the small background models always run on this computer.

## Also called

remote server, cloud API, Azure OpenAI, Azure AI Foundry, deployment, OpenAI-compatible API, API key, access token, bearer token, Entra ID, gcloud, az, base URL, endpoint, company LLM, company proxy, HTTP_PROXY, NO_PROXY, vLLM, SGLang, LiteLLM, llama-server, self-hosted model, another computer, LAN server

## Related

- [Managed by your organisation](managed-by-your-organisation.md) — when your organisation has set up the connection
- [Internal engine vs external server](internal-engine-vs-external-server.md) — which to use, context window, failed replies
- [AI & Models settings](../features/settings/ai-models.md) — engine, connection and model
- [Generation parameters](generation-parameters.md) — when Temperature applies
- [Privacy & data settings](../features/settings/privacy-data.md) — what leaves your device
