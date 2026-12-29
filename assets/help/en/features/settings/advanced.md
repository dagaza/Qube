# Advanced

## Common questions

- Where is the raw JSON settings editor?
- Is it safe to edit settings JSON directly?
- Where do I view diagnostic logs now?
- Where do I import a license?
- Downloads or web search fail with a certificate error in my company's network. What can I do?

## What it is

**Advanced** settings expose the **JSON settings** editor for direct preference edits when a key is not available elsewhere. Changes here can affect stability — prefer regular settings pages unless you know the key names.

**Diagnostic logs** moved to **Settings → Diagnostics** and **Settings → Privacy & data** (both under the **System** sidebar group). **License** import moved to **Settings → License** (**Support** group). **State backup** lives on **Settings → Backup & restore** (**System**). **Export knowledge pack** / **Import knowledge pack** remain under **Settings → Knowledge → Diagnostics** (**Intelligence** group).

## Where to find it

Open **Settings → Advanced** in the **System** sidebar group (settings section `advanced`). Press **?** for the guided tour (`settings.advanced`).

## Your system's certificates

Some company networks check encrypted traffic: a proxy opens it and signs it again with a **certificate of the company's own**. Programs that don't know this certificate then fail with a certificate error.

If downloads, knowledge sources or web search fail that way, turn on **Use your system’s certificates everywhere** under **Network**. Qube asks whether it should restart, because the setting counts only after that. Qube then also trusts the certificates that are installed on this computer. It is off by default.

- Your company's certificate has to be installed on this computer. Your IT department usually does that.
- **Connections to AI servers** use the system's certificates in any case, so they don't need this setting.
- On **macOS**, the setting covers downloads and knowledge sources, but not web search.

## Also called

certificate error, SSL error, TLS inspection, company proxy, root certificate, custom CA, JSON settings, advanced preferences, JSON SETTINGS, power user settings

## How to…

1. **Inspect JSON carefully** — Click **Edit settings.json**, locate the key you need, and validate syntax before saving.
2. **Back up before risky edits** — Use **Settings → Backup & restore → Create backup now** for a full state archive, or copy individual values you change here.
3. **Reload after external edits** — Use the editor reload action when the file changes on disk.

## Controls

<!-- GENERATED CONTROLS — do not edit. Run: python scripts/generate_help_reference.py -->
Controls listed top-to-bottom for **Settings → Advanced**.


### JSON settings


### Network

- **Use your system’s certificates everywhere**

## Related

- [Backup & restore settings](backup-restore.md)
- [Diagnostics settings](diagnostics.md)
- [Privacy & data settings](privacy-data.md)
- [License settings](license.md)
- [Diagnostic logs FAQ](../../faq/diagnostic-logs-advanced-settings.md)
- [Knowledge settings](knowledge.md) — knowledge pack import/export
