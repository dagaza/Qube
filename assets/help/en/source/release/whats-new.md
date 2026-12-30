# What's new in Qube 1.6.1 and its help (v1.0.84)

## Common questions

- What's new in Qube 1.6.1?
- What's new in Qube 1.6.0?
- What changed in the help documentation?
- How do I search built-in help from chat?
- Where is the full documentation index?

## New in Qube 1.6.1

1. **[Themes](../features/settings/themes.md)** — switching between the dark and the light theme no longer takes seconds.
2. **[Local models](../faq/hardware-tuning-internal-engine.md)** — typing a new **Context limit** no longer reloads the model at each digit: press Enter or leave the field to apply it. A notification says when a changed setting reloads the model, and the reload waits for the running reply.
3. **[External servers](../faq/internal-engine-vs-external-server.md)** — when a model goes round in circles while it thinks, Qube stops it, asks again without thinking, and tells you so.
4. **Notifications** — they no longer react to Enter while you type.
5. **Settings** — the guided tours are up to date, and links to a card open that card.

## New in Qube 1.6.0

1. **[Models on other servers](../faq/internal-engine-vs-external-server.md)** — Ollama and LM Studio now work properly, and you can add vLLM, llama.cpp, LiteLLM, Azure OpenAI and others with the cogwheel next to **Connection** in **Settings → AI & Models**. See [Connect to a company or cloud model](../faq/connect-to-a-company-or-cloud-model.md). If you use Ollama, choose it once more after the update.
2. **Think** — works with external servers, too, and is off until you switch it on. A model's thinking appears in a folded block above the reply.
3. **Organisations** — an administrator can set up Qube for many computers with one file. See [Managed by your organisation](../faq/managed-by-your-organisation.md).
4. **[Voice](../features/settings/voice-audio.md)** — off after a first start, until you switch it on. Qube remembers your choice, and existing installations keep voice as it was.
5. **[Privacy](../features/settings/privacy-data.md)** — the application log no longer holds text from your chats, and the debug logs that record questions and replies are off until you switch them on. Older logs still hold that text, so clear them once.
6. **[Knowledge](../features/settings/knowledge.md)** — API keys for live sources are now kept. If you entered one before, enter it again.
7. **[Backup & restore](../features/settings/backup-restore.md)** — on Windows, backups now hold your settings, too. Make a new one after the update.

## New in Qube 1.5.0

1. **[Custom instructions](../features/custom-instructions.md)** — tell Qube how to answer, such as the language, length, format or tone, in **Settings → AI & Models → Custom instructions**. They apply to every chat reply.
2. **[Your own skills](../features/your-own-skills.md)** — write an approach for a task you repeat in **Settings → AI & Models → Reasoning skills → Your skills…**, then type **@** in a message and pick it. [Which to use when](../faq/instructions-skills-memory-preferences.md) compares the two with memory and preferences.
3. **[Attached documents](../faq/sticky-library-document-chat.md)** — Qube reads a small one whole. For a task on a larger one, such as a summary, it uses the whole text when it fits, and otherwise tells you what share the reply is based on.
4. **"Remember that …"** — saves the fact before the reply, and Qube says so when it can't. Chat uses these facts when they bear on your question. See [Manage long-term memory](../workflows/manage-long-term-memory.md).
5. **Pasted text** — letters, lists, tables and code keep their line breaks, for the model and in the chat.
6. **Large local models** — one that doesn't fit in the graphics memory no longer crashes Qube at the first message. See [Hardware tuning (Internal Engine)](../faq/hardware-tuning-internal-engine.md).

`CHANGELOG.md` in Qube's repository lists every change.

## What it is

This page lists what's new in Qube, and summarizes the **English help corpus** shipped with it. The corpus lives in **Library → Qube** and powers **`@[tool:help]`** in **Conversations**.

**Current app builds** can **add documents from Conversations** — composer upload button, **@ → Files → Upload new document…**, and drag-and-drop into chat, with the same indexing pipeline as Library. See [Add a document from Conversations](../workflows/add-document-from-conversations.md).

**v1.0.35** documents **sticky library document scope per chat** — file chip persistence, voice follow-ups, session restore, composer hint, and **Settings → General → Composer** toggles. See [Sticky library document for one chat](../faq/sticky-library-document-chat.md) and [Chat with a library document](../workflows/chat-with-a-library-document.md).

**v1.0.34** documents **read-only** built-in **Library → Qube** help (no delete/rename/move) and automatic help re-index when articles are missing.

**v1.0.33** clarifies **GPU offload layers** — slider maximum vs loaded model layer count, thumb position on the bar, values above model depth, and **`@[tool:help]`** canonical answers — in [Hardware tuning (Internal Engine)](../faq/hardware-tuning-internal-engine.md).

**v1.0.32** documents **Under the hood — `@diagnostics` composer** — turn forensics attachments, Turn Diagnostics Bundle exports, Privacy & data technical-detail toggle, and canonical `@help` answers.

**v1.0.30** documents the **Settings sidebar layout** — **Support** and **System** groups, moved cards from the old Advanced page, and **[Backup & restore](../features/settings/backup-restore.md)** under **System**.

**v1.0.29** added **state backup / restore** docs, uninstall guidance updates, and canonical `@help` answers for backup workflows.

**v1.0.26** documents the **Settings → Advanced split** — **Privacy & data**, **Diagnostics**, and slim **Advanced** (JSON only) under **System**; **License** under **Support** — plus updated `@help` navigation answers.

**v1.0.25** documents **per-import precision indexing** — the **Choose indexing mode** dialog on Library upload, the sidebar **gem badge** for precision-indexed documents, and updated `@help` answers.

**v1.0.24** added **[Library Pro depth](../faq/library-pro-depth.md)** — precision ingest, precision retrieval, Pro license import, and canonical `@help` answers for **Settings → Knowledge** toggles.

## Where to find it

Open **Library → Qube → release/whats-new.md**, or attach **`@[tool:help]`** and ask about help features. The router index is **[Qube Help](../00-index.md)**.

## Also called

help release notes, documentation changelog, in-app help v1, Qube documentation update

## Highlights (v1.0.30 Settings sidebar)

1. **[Settings sections reference](../reference/settings-sections.md)** — sidebar group table (**Voice & Input**, **Intelligence**, **Interface**, **Support**, **System**).
2. **[Migration guide](migration-guide.md)** — full sidebar map and **formerly Advanced → current page** table (License → **Support**; logs, privacy, backup → **System**).
3. **[Help index](../00-index.md)** — Settings table grouped by sidebar label; **Themes** listed under **Interface**.
4. **Feature docs** — **Where to find it** on Support/System pages names the correct sidebar group.

## Highlights (v1.0.29 Backup & restore)

1. **[Backup & restore settings](../features/settings/backup-restore.md)** · **[Back up or restore Qube state](../workflows/backup-or-restore-qube-state.md)** — manual/automatic backup, restore, included/excluded data.
2. **[Uninstall Qube](../workflows/uninstall-qube.md)** — state backup before full removal.
3. **Canonical `@help` answers** — backup settings location and restore workflow.

## Highlights (v1.0.26 Settings split)

1. **[Privacy & data settings](../features/settings/privacy-data.md)** — privacy tier, Hybrid Internet Mode, session audit shortcuts, audit logs, **What leaves your device** (**System**).
2. **[Diagnostics settings](../features/settings/diagnostics.md)** (**System**) · **[License settings](../features/settings/license.md)** (**Support**) · **[Advanced settings](../features/settings/advanced.md)** (**System**) — technical logs, license import, JSON editor.
3. **[Diagnostic logs FAQ](../faq/diagnostic-logs-advanced-settings.md)** — updated paths for all five log files.
4. **Canonical `@help` answers** — privacy tier, log location, routing debug log, Pro license import, log redaction.
5. **[Migration guide](migration-guide.md)** — Settings split table and legacy redirect note.

## Highlights (v1.0.25 per-import precision indexing)

1. **[Library Pro depth FAQ](../faq/library-pro-depth.md)** — import dialog flow, Normal vs Precision indexing, gem badge meaning, disabled Precision button without license.
2. **[Import documents to Library](../workflows/import-documents-to-library.md)** — indexing mode step in upload workflow.
3. **[Library feature](../features/library.md)** — gem badge in sidebar controls; **Precision ingest** in preview stats.
4. **Canonical `@help` answers** — choose indexing mode on import, gem badge, Precision indexing disabled in dialog.

## Highlights (v1.0.24 Library Pro depth)

1. **[Library Pro depth FAQ](../faq/library-pro-depth.md)** — precision ingest vs precision retrieval, licensing, re-import requirement.
2. **[Enable Library Pro depth workflow](../workflows/enable-library-pro-depth.md)** — import license, enable toggles, re-index documents.
3. **[Knowledge settings](../features/settings/knowledge.md)** and **[Library](../features/library.md)** — cross-links and Pro ingest progress note.
4. **Canonical `@help` answers** — precision ingest, precision retrieval, Pro license import, disabled toggle troubleshooting.

## Highlights (v1.0.14 retrieval profile)

1. **[Knowledge settings](../features/settings/knowledge.md)** — **Retrieval profile** section: orchestration scope, web fetch depth, profiles list, Settings-only note.
2. **[Retrieval profile vs search quality FAQ](../faq/retrieval-profile-vs-search-quality.md)** — side-by-side comparison of the two Fast/Balanced controls.
3. **Canonical `@help` answers** — retrieval profile location/scope; retrieval vs search quality disambiguation.

## Related

- [Qube Help index](../00-index.md)
- [Migration guide](migration-guide.md)
