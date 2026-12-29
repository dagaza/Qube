# Qube in an organisation: managed configuration

For administrators who set up Qube on other people's computers. One JSON document, the **policy**, tells Qube which model servers your people use, what they may change, and where the first models come from.

- **Free:** setting up connections, sign-in, certificates and the folder with the first models.
- **Qube Team license:** restrictions, such as allowing only your own servers, and a record of the requests to servers.

A policy guards against mistakes, not against somebody with an administrator's rights on the computer. If chats must not go to other servers, enforce that in your network as well.

Users find what a policy means for them in Qube's help: **Managed by your organisation**.

## Contents

1. [Quick start](#quick-start)
2. [Where Qube looks for the policy](#where-qube-looks-for-the-policy)
3. [Every key](#every-key)
4. [Connections](#connections)
5. [Restrictions](#restrictions-team)
6. [The record of requests](#the-record-of-requests-team)
7. [The license](#the-license)
8. [Certificates, proxies and mirrors](#certificates-proxies-and-mirrors)
9. [The first models](#the-first-models)
10. [When something doesn't work](#when-something-doesnt-work)
11. [What a policy doesn't do](#what-a-policy-doesnt-do)

## Quick start

1. Write the policy. This one sets up one server and suggests it to everybody who starts Qube for the first time:

   ```json
   {
     "schema": "qube.policy/1",
     "organisation": "Example Ltd",
     "inference": {
       "connections": [
         {
           "id": "gpu",
           "label": "Example GPU cluster",
           "base_url": "https://llm.example.com/v1",
           "model": "llama-3.3-70b-instruct",
           "auth": {"type": "bearer"}
         }
       ],
       "default_connection": "gpu"
     }
   }
   ```

2. [Check it](#check-a-policy) with `Qube --check-policy`.
3. Try it on one computer. The variable `QUBE_POLICY_FILE` can name the file for that; [some keys](#trying-a-policy-out) don't count then.
4. Roll it out to the place for your system, and restart Qube on the computers where it is running.

Here each user enters a key of their own once, in **Settings → AI & Models**, with the cogwheel next to **Connection**. [Sign-in](#sign-in) has the ways without that.

## Where Qube looks for the policy

| System | Place |
|---|---|
| Windows | Registry, `HKEY_LOCAL_MACHINE\SOFTWARE\Policies\dagaza\Qube`, value `Policy` (`REG_SZ`): the whole JSON document as text |
| macOS | 1. A configuration profile for the computer, for `com.dagaza.Qube` |
| | 2. The file `/Library/Application Support/Qube/policy.json` |
| Linux | The file `/etc/qube/policy.json` |
| All, for trying out | The file that the environment variable `QUBE_POLICY_FILE` names, if there is nothing in the places above |

- **The first one found is the policy,** even if it has an error. Two are never put together.
- **Qube reads it once, at its start.** Closing the window can leave Qube running in the tray: quit it there, too.
- **On macOS and Linux** the file and all folders above it have to belong to `root`, and nobody else may be able to write them. Otherwise Qube doesn't use the file and says so.
- **On Windows** Qube doesn't read a policy file in `%ProgramData%`, because every user can put one there.
- A policy can have up to 1 MB as a file.

**Windows,** in PowerShell as administrator, or by your device management:

```powershell
$key = 'HKLM:\SOFTWARE\Policies\dagaza\Qube'
if (-not (Test-Path $key)) { New-Item -Path $key -Force | Out-Null }
New-ItemProperty -Path $key -Name Policy -PropertyType String -Force `
  -Value (Get-Content -Raw -Encoding UTF8 .\policy.json) | Out-Null
```

With Group Policy, set the same value under **Computer Configuration → Preferences → Windows Settings → Registry**.

**Linux:**

```bash
sudo install -D -o root -g root -m 644 policy.json /etc/qube/policy.json
```

**macOS,** as a file:

```bash
sudo mkdir -p "/Library/Application Support/Qube"
sudo install -o root -g wheel -m 644 policy.json "/Library/Application Support/Qube/policy.json"
```

**macOS,** as a configuration profile. The keys are the same as in JSON, and `PayloadScope` has to be `System`:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>PayloadType</key><string>Configuration</string>
  <key>PayloadVersion</key><integer>1</integer>
  <key>PayloadIdentifier</key><string>com.example.qube</string>
  <key>PayloadUUID</key><string>5B0C2C0E-7E0B-4C55-9C6A-0B7C1F1D2A11</string>
  <key>PayloadDisplayName</key><string>Qube</string>
  <key>PayloadScope</key><string>System</string>
  <key>PayloadContent</key>
  <array>
    <dict>
      <key>PayloadType</key><string>com.dagaza.Qube</string>
      <key>PayloadVersion</key><integer>1</integer>
      <key>PayloadIdentifier</key><string>com.example.qube.policy</string>
      <key>PayloadUUID</key><string>0E9D8F0A-3B0F-4B07-8F5E-6A3D2C9B7E22</string>
      <key>schema</key><string>qube.policy/1</string>
      <key>organisation</key><string>Example Ltd</string>
      <key>inference</key>
      <dict>
        <key>connections</key>
        <array>
          <dict>
            <key>id</key><string>gpu</string>
            <key>label</key><string>Example GPU cluster</string>
            <key>base_url</key><string>https://llm.example.com/v1</string>
          </dict>
        </array>
        <key>default_connection</key><string>gpu</string>
      </dict>
    </dict>
  </array>
</dict>
</plist>
```

The profile has been tested as a document, not yet with a device-management service on a real Mac. If Qube doesn't see it, use the file, and please [tell us](https://github.com/dagaza/Qube/issues).

### Check a policy

An error makes Qube ignore the **whole** policy, with its restrictions. So check each version before you roll it out:

```powershell
Start-Process -Wait "$env:LOCALAPPDATA\Programs\Qube\Qube.exe" -ArgumentList '--check-policy','C:\Temp\policy.json','C:\Temp\result.txt'
Get-Content C:\Temp\result.txt
```

```bash
/Applications/Qube.app/Contents/MacOS/Qube --check-policy policy.json   # macOS
qube --check-policy policy.json                                         # Linux, .deb or .rpm
```

It says whether Qube can use the policy, what is wrong and with which key, whether the license counts, and whether your own rules shut out one of your connections. The exit code is 0 if Qube can use it, else 1. The second file is optional, but on Windows Qube has nowhere else to print.

A key that this version of Qube doesn't know is named and ignored, so one policy can serve several versions.

### Trying a policy out

With `QUBE_POLICY_FILE`, Qube can't know that an administrator wrote the policy. These keys don't count then: `license`, `allow_http_hosts`, `locality_label` and `"consent": "preacknowledged"`. Qube also asks before it runs a token command.

## Every key

| Key | What it does | Edition |
|---|---|---|
| `schema` | Has to be `"qube.policy/1"` | Free |
| `organisation` | Your name, as Qube shows it. Up to 80 characters | Free |
| `license` | [Your license key](#the-license), which starts with `QUBE1` | — |
| `inference.connections` | [The servers](#connections) | Free |
| `inference.default_connection` | The `id` of the server for whoever hasn't chosen one | Free |
| `inference.allow_http_hosts` | Servers with public addresses that may be used [without encryption](#addresses-without-encryption) | Free |
| `inference.engine` | [`any`, `external` or `internal`](#restrictions-team) | Team |
| `inference.allow_user_connections` | `false`: no servers that users add themselves | Team |
| `inference.allowed_base_urls` | [Which addresses](#which-addresses-may-be-used) may be used | Team |
| `inference.require_tls` | `true`: only `https://` for servers on other computers | Team |
| `inference.egress_record` | `true`: keep [a record of the requests](#the-record-of-requests-team) | Team |
| `network.use_system_certificates` | `true` or `false`: [the switch in Settings](#certificates-proxies-and-mirrors), set for everybody | Free |
| `bootstrap.model_source_dir` | The folder or share with [the first models](#the-first-models) | Free |

Everything but `schema` is optional. A policy with every key:

```json
{
  "schema": "qube.policy/1",
  "organisation": "Example Ltd",
  "license": "QUBE1-YOUR-KEY",
  "inference": {
    "connections": [
      {
        "id": "gpu",
        "label": "Example GPU cluster",
        "server_type": "vllm",
        "base_url": "https://llm.example.com/v1",
        "model": "llama-3.3-70b-instruct",
        "thinks": false,
        "helper_model": "llama-3.1-8b-instruct",
        "context_tokens": 32768,
        "sampling_mode": "auto",
        "auth": {"type": "bearer", "env_var": "EXAMPLE_LLM_KEY"},
        "ca_file": "/etc/ssl/example-ca.pem",
        "client_cert_file": "/etc/ssl/example-client.pem",
        "client_key_file": "/etc/ssl/private/example-client.key",
        "proxy": "http://proxy.example.com:3128",
        "connect_timeout_s": 10,
        "stall_timeout_s": 180,
        "wall_timeout_s": 900,
        "locality_label": "in Example Ltd's data centre",
        "consent": "preacknowledged"
      }
    ],
    "default_connection": "gpu",
    "allow_http_hosts": ["203.0.113.7"],
    "engine": "external",
    "allow_user_connections": false,
    "allowed_base_urls": ["https://llm.example.com/v1"],
    "require_tls": true,
    "egress_record": true
  },
  "network": {"use_system_certificates": true},
  "bootstrap": {"model_source_dir": "\\\\fileserver.example.com\\qube-models"}
}
```

In JSON, a backslash is written twice.

## Connections

Any server with an OpenAI-compatible API works, such as vLLM, SGLang, llama.cpp, LiteLLM or Azure OpenAI. Users can select your connections, but not change or delete them. Two things stay theirs: the key, where the policy doesn't say where it comes from, and the model, where the policy names none.

| Key | What it does |
|---|---|
| `id` | Needed. Up to 64 letters, digits, dots, hyphens and underscores. Keep it: users' keys and choices hang on it |
| `label` | Needed. The server's name for your users. Any text |
| `base_url` | Needed. The address, up to `/v1`. Never put a key into it |
| `model` | The model's name on the server, exactly as the server lists it. Without it, users choose. Users see this name, too, and it comes from the server: `--alias` for llama.cpp's server, `--served-model-name` for vLLM, or the name set up in a gateway |
| `helper_model` | A smaller model on the same server for background jobs: finding what Qube remembers, and planning Deep Research |
| `thinks` | `true` if `model` thinks before it answers, as many newer models do. Without it, Qube finds out from each user's first message, whose reply takes a little longer then |
| `server_type` | `auto` (Qube finds out), `vllm` (also for SGLang), `llamacpp`, `lmstudio`, `ollama` or `openai` (everything else) |
| `context_tokens` | The model's context window, if the server doesn't tell |
| `sampling_mode` | Whose settings count for temperature and the like: `auto`, `model_defaults` or `qube_settings` |
| `auth` | [Sign-in](#sign-in) |
| `ca_file` | A PEM file with your authority's certificate, if it isn't installed on the computers |
| `client_cert_file`, `client_key_file` | A client certificate as PEM files, without a password |
| `proxy` | `none` for no proxy, or the address of one. Without it, the system's counts |
| `connect_timeout_s`, `stall_timeout_s`, `wall_timeout_s` | How long Qube waits for a connection, for the next piece of a reply, and for a whole reply, in seconds |
| `locality_label` | Where the server is, in your words. Qube shows it in place of "on the internet" |
| `consent` | `ask` (the default) or `preacknowledged` |

Paths have to be whole ones. `~` stands for the user's folder.

**`default_connection`** suggests your server at the first start: with one click, Qube downloads only the search models and uses the server. It also counts for users of external servers who never chose one. Whoever already uses the built-in engine stays there; `engine` changes that.

**`"consent": "preacknowledged"`** means that you answer for your people that their chats may go to this server. Qube then doesn't ask, but tells them with one line in the chat. Without it, Qube asks each user before the first message to a server on another computer.

### Sign-in

A key doesn't belong into the policy: everybody who uses the computer can read it. Qube ignores one there and names it.

| `auth` | Where the key comes from |
|---|---|
| `{"type": "bearer"}` | Each user enters a key once. Qube keeps it in the system's keychain |
| `{"type": "bearer", "env_var": "EXAMPLE_LLM_KEY"}` | An environment variable, which you set |
| `{"type": "header", "header": "api-key"}` | As `bearer`, but the key goes in this header. With `env_var` if you like. For Azure OpenAI |
| `{"type": "token_command", "command": ["program", "argument"]}` | A program on the computer prints a token |

Without `auth`, Qube sends no key.

A **token command** suits sign-in with a company account. This one is for Microsoft Entra ID:

```json
{
  "schema": "qube.policy/1",
  "inference": {
    "connections": [
      {
        "id": "gateway",
        "label": "Example gateway",
        "base_url": "https://gateway.example.com/v1",
        "auth": {
          "type": "token_command",
          "command": ["az", "account", "get-access-token", "--resource", "api://example-gateway"]
        }
      }
    ]
  }
}
```

- The command is a list: the program, then each argument. It runs without a shell, as the user, without a question, for up to 30 seconds.
- It prints the token alone, or JSON with `token` or `accessToken` and, if you like, `expires_at`.
- Each user has to be signed in with that program.

### Addresses without encryption

For a server in a private network (`10.…`, `172.16.…` to `172.31.…`, `192.168.…`), Qube allows `http://` with a warning. For a public address it refuses. If your network uses public addresses inside, list those servers in `allow_http_hosts`, by name or address, without `http://` and without a port. `https://` is better.

## Restrictions (Team)

| Key | What happens |
|---|---|
| `"engine": "external"` | Chats go to a server. The built-in engine is off |
| `"engine": "internal"` | Chats stay on the computer. Servers are off, LM Studio and Ollama included |
| `"allow_user_connections": false` | Servers that users added can't be used. They stay saved, for the day the policy ends |
| `"allowed_base_urls": […]` | Only connections with these addresses, your own included. `[]` allows none |
| `"require_tls": true` | `https://` for every server on another computer. It counts before `allow_http_hosts` |

They hold for every request, not only on screen: a changed settings file or a restored backup doesn't get around them.

**LM Studio and Ollama** on the user's computer come with Qube, so `allow_user_connections` doesn't concern them. Use `allowed_base_urls` for that. Their addresses are `http://127.0.0.1:1234/v1` and `http://127.0.0.1:11434/v1`.

### Which addresses may be used

A rule is compared with the connection's address, exactly:

| Rule | Allows | Doesn't allow |
|---|---|---|
| `https://llm.example.com` | `https://llm.example.com/v1` | `https://llm.example.com:8443/v1` |
| `https://llm.example.com:*` | `https://llm.example.com:8443/v1` | `http://llm.example.com:8443/v1` |
| `https://*.example.com` | `https://gpu.llm.example.com/v1` | `https://example.com/v1` |
| `https://gw.example.com/team-a` | `https://gw.example.com/team-a/v1` | `https://gw.example.com/team-abc/v1` |
| `http://127.0.0.1:*` | `http://127.0.0.1:11434/v1` | `http://localhost:11434/v1` |

- `*` can stand only for the port, or in front of the host as `*.`.
- Without a port, a rule means 443 for `https://` and 80 for `http://`.
- A name and its IP address are two different things for a rule.

This policy allows your server, and LM Studio and Ollama on the computer:

```json
{
  "schema": "qube.policy/1",
  "organisation": "Example Ltd",
  "license": "QUBE1-YOUR-KEY",
  "inference": {
    "connections": [
      {"id": "gpu", "label": "Example GPU cluster", "base_url": "https://llm.example.com/v1"}
    ],
    "default_connection": "gpu",
    "allowed_base_urls": ["https://llm.example.com/v1", "http://127.0.0.1:*"]
  }
}
```

And this one keeps all chats on the computer:

```json
{
  "schema": "qube.policy/1",
  "organisation": "Example Ltd",
  "license": "QUBE1-YOUR-KEY",
  "inference": {"engine": "internal"}
}
```

## The record of requests (Team)

With `"egress_record": true`, Qube writes one line of JSON for each request to a model's server, repeats, connection tests and lists of models included. The file is `logs/inference_egress.jsonl` in the user's Qube folder: `%LOCALAPPDATA%\Qube` on Windows, `~/.qube` on macOS and Linux. It is limited to 10 MB plus five older files.

| Field | Meaning |
|---|---|
| `ts`, `try` | When, in UTC, and which try of the same request |
| `connection_id`, `host`, `locality`, `model` | To which server and model. `locality` is `this_computer`, `private`, `internet`, `unknown` or `null` |
| `task` | `chat`, `memory_extraction`, `deep_research_decompose`, `deep_research_synthesis`, `kv_hint` (a short request that prepares the server's cache), `test`, `server_info` or `replay` |
| `request_bytes`, `response_bytes` | How much was sent, without headers, and how much came back |
| `prompt_tokens`, `completion_tokens`, `cached_tokens` | If the server reports them |
| `status`, `error_kind` | The HTTP status, and what went wrong, if anything |
| `duration_ms`, `first_byte_ms` | How long it took, and until the first piece of the reply |

- **Never in it:** messages, replies, keys and what the server says in words.
- **The user is told** in **Settings → AI & Models**, and can read the file. They can also change or delete it. So it isn't proof: for an audit, use the logs of your server or gateway.
- **Qube sends the file nowhere,** and leaves it out of backups.
- **A request that Qube refuses** has no line, because nothing left the computer.
- **Only requests to model servers** are in it, not web search, live sources, downloads or updates.

Depending on where you are, such a record may need the consent of a works council or a notice to your people.

## The license

Put the key that starts with `QUBE1` into `license`. It counts before a license that the user has, and they can't remove it. Everybody who uses the computer can read it there; it opens nothing but Qube's paid features.

Without a Team license, or after its last day, Qube ignores the restrictions and the record, and says so in **Settings → AI & Models** and in its log. Connections and everything else that is free go on. Qube looks at the date at its start.

## Certificates, proxies and mirrors

**Your own certificate authority.** Install its certificate in the system, as for browsers. Connections to model servers then work without further settings. If your proxy opens encrypted traffic, set `use_system_certificates` to `true`, so that downloads, live sources and web search trust it, too. On macOS that doesn't cover web search.

**A proxy.** Qube uses the system's. A server on the same computer is always asked directly. For a server inside your network, add it to the system's exceptions or set `"proxy": "none"`. SOCKS proxies don't work with connections, and automatic setup scripts (PAC) are ignored.

**Environment variables** that other programs know work, too, but none covers everything:

| Variable | Counts for | Doesn't count for |
|---|---|---|
| `SSL_CERT_FILE` | Model servers, web search, the check for updates | Downloads of models, live sources |
| `REQUESTS_CA_BUNDLE` | Downloads of models, live sources, web search | Model servers, the check for updates |
| `HF_ENDPOINT` | A mirror of Hugging Face for language, search and Whisper models, and for the search in **Model Manager** | The voice model, which comes from GitHub; descriptions in **Model Manager**, and its check whether Hugging Face can be reached |
| `HF_HUB_OFFLINE=1` | No search in **Model Manager**, no download of further search models by itself | Downloads that the user starts |

Except for model servers, the first two **replace** the usual list of authorities: the file has to hold the public ones as well. `use_system_certificates` is simpler.

## The first models

At its first start Qube downloads models. For many computers, or computers without internet, let it copy them:

1. On a computer with internet, install Qube, let the first start finish, and close Qube. If your people will use voice, tick **Whisper Small** and **Kokoro TTS** there; they aren't ticked by themselves.
2. Copy its `models` folder to a share: `%LOCALAPPDATA%\Qube\models` on Windows, `~/.qube/models` on macOS and Linux. Keep the folders in it as they are.
3. Name the copy in `bootstrap.model_source_dir`. Give your people read access only.

Qube copies what it needs and downloads only what is missing. The variable `QUBE_MODEL_SOURCE_DIR` does the same and comes first.

**What a computer needs when chats go to a server:** only the search models, for the Library and memories. **Use {your server}** at the first start chooses exactly these. The small helper model can be left out. Then chats get their title from the first question, and these are missing: summaries of whole chats, short descriptions of new documents, reviews of memories, and the desktop companion's own lines. Voice needs its own models.

**Search, voice and the small helper model always run on the user's computer.** Only what `helper_model` does goes to your server.

## When something doesn't work

- **Settings → AI & Models** says at the top whether Qube uses a policy, what it restricts, and what is wrong with it.
- **Copy report,** further down there, copies the state of the policy, the last connection test and recent errors, without keys and without text from chats. It names the server.
- **The log** `logs/qube.log` in Qube's folder has a line that begins with `[Policy]` at each start.

| What you see | What to do |
|---|---|
| Nothing about a policy | Wrong place, or Qube wasn't restarted |
| "Your organisation's settings for Qube can't be used" | The policy has an error, and none of it counts. The message names the key. Run the [check](#check-a-policy) |
| "somebody who isn't an administrator could have written them" | Correct the owner and the rights of the file and of all folders above it |
| "Your organisation's license has expired" | In **Settings → License**. The restrictions are off until the policy has a new license and Qube is restarted |
| "They are not enforced on this device" | The restrictions need a Team license: missing, expired or not readable |
| "None of the connections here is allowed" | `allowed_base_urls` or `require_tls` shuts all of them out |

## What a policy doesn't do

- It doesn't stop somebody with an administrator's rights, or another program on the computer.
- It doesn't control web search, live sources, integrations, downloads or updates.
- It can't be fetched from a server. Your device management brings it to the computers.
- It doesn't move somebody's data. Chats, memories and the Library stay on the user's computer.
