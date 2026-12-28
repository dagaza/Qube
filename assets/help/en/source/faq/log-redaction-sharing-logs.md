# Log redaction before sharing logs

## Common questions

- How do I share Qube logs without exposing my queries?
- What env vars redact web search or routing logs?
- Which diagnostic logs contain prompt text?
- Should I clear logs before sending a bug report?
- Where is log redaction documented in Settings?

## What it is

Qube diagnostic logs are **local files on your machine**. When you attach excerpts to feedback or post them in a forum, **review or redact first** — several logs can contain **full user queries**, **retrieved context markers**, or **completion traces**.

This page is the **default redaction guide** for **Settings → Diagnostics** and **Settings → Privacy & data** audit logs. It complements [Diagnostic logs](diagnostic-logs-advanced-settings.md) (what each log records) and [Web discovery privacy tiers](web-discovery-privacy-tiers.md) (what leaves the device during normal use).

## Problems with an External Server

For a problem with a connection, start with **Copy report** in **Settings → AI & Models** in place of a log. It needs no redaction: it holds no key and nothing from your chats. It does name the server and the model.

## Where to find controls

| Surface | Path |
|---------|------|
| **Recording toggles** | **Settings → Diagnostics** · **Settings → Privacy & data** |
| **Redaction toggles** | **Settings → Privacy & data** on **Web search log** and **Routing debug log** cards |
| **Launch overrides** | Set env vars **before** starting Qube (toggle shows “launch setting”) |
| **Logs folder** | **Open logs folder** on Diagnostics |

## Logs that may contain sensitive text

| Log | Risk | Redaction option |
|-----|------|------------------|
| **Web search log** | Full query text, result URLs, snippets | **Hash queries and omit snippet bodies** toggle, or `QUBE_WEB_SEARCH_AUDIT_REDACT=1` at launch |
| **Routing debug log** | Your question, with every message. Off until you enable recording | **Hash user queries in this log** toggle, or `QUBE_ROUTING_DEBUG_LOG_REDACT_QUERY=1` at launch |
| **LLM debug log** | Whole questions, prompts and replies. Off until you enable recording | None: copy only the lines you need, and read them first |
| **Application log** | No text from your chats, memories or searches, only how long it was. Names of files, models and servers are in it, and so are questions you ask with **@help** | Clear before repro |
| **Skills debug log** | Skill scores tied to turn context | Enable only for skill debugging |

Redaction env vars **hash or omit** fields in the **file** — they do not change what Qube sends to search providers during chat.

## Recommended workflow before sharing

1. **Use the smallest log set** — often **Application log** plus one subsystem log.
2. **Enable redaction at launch** when you know you will share routing or web search logs:

   ```bash
   QUBE_WEB_SEARCH_AUDIT_REDACT=1 \
   QUBE_ROUTING_DEBUG_LOG_REDACT_QUERY=1 \
   ./Qube
   ```

3. **Clear** relevant logs (**Clear log** on each row), reproduce **once**, copy only the tail around the failure timestamp.
4. **Skim excerpts** for names, file paths, API keys in URLs, or pasted secrets — remove manually even when redaction is on.
5. Submit via **Settings → Contact & Feedback** with excerpts, not whole multi-megabyte files.

## When redaction is not enough

- **LLM debug log** contains whole prompts and replies — prefer routing or web search logs with redaction flags for routing/SERP issues.
- **Screenshots** of **INSPECT RETRIEVAL** or **Telemetry** may show query-derived labels — crop or describe in prose instead.
- **Memory** and **Library** content is separate from logs — see [Delete memory entries](delete-memory-entries.md).

## Org / Team note

Enforced org-wide redaction presets are planned for **Team policy profiles** (Phase 3). Today, redaction is **user-controlled** via launch env vars and careful excerpting.

## Related

- [Diagnostic logs](diagnostic-logs-advanced-settings.md) — all five logs and env overrides
- [Audit session privacy](audit-session-privacy.md) — what to check before a session review
- [Web discovery privacy tiers](web-discovery-privacy-tiers.md) — SERP egress by tier
- [Diagnostics settings](../features/settings/diagnostics.md) · [Privacy & data settings](../features/settings/privacy-data.md) — log recording and redaction toggles
- [Advanced settings](../features/settings/advanced.md) — JSON settings editor
- [Contact & Feedback settings](../features/settings/contact-feedback.md) — where to send excerpts
