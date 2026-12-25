# Your own skills

## Common questions

- How do I write my own skill?
- How do I use a skill I wrote?
- Can I change or delete a skill I wrote?
- Can my skill search the web or open my files?
- Why was my skill left out of a reply?
- How long can a skill I write be, and how many can I have?
- Where does Qube store the skills I wrote, and are they sent anywhere?

## What it is

A **skill** tells Qube how to go about a task: what to start with, what to look at, what the answer should contain. Qube comes with skills such as **Decision analysis** and **Socratic tutor**. You can also write your own, for work you ask for again and again, such as a weekly report or a lesson plan.

You pick a skill with **@** when you want it. Your own skills never start by themselves. They are available in every edition of Qube.

## Where to find it

Open **Settings → AI & Models → Reasoning skills** and click **Your skills…**.

## Canonical answer

Open **Settings → AI & Models → Reasoning skills** and click **Your skills…**. Click **New**, give the skill a name, write what Qube should do, and click **Save**. To use it, type **@** in your message, choose **Skills**, then pick it. Your own skills are marked **Yours** in the list.

## Also called

custom skills, write a skill, create a skill, my skills, user skills, personal skills, prompt templates, saved prompts, reusable prompts

## How to…

1. **Write a skill** — Click **New**. Give it a **Name**, and a **Description** if you like: it appears beside the name in the **@** list and is searched there too. Under **What Qube should do**, write the approach, for example: "Turn my notes into a weekly report. Start with the result, then the risks, then the plan for next week." Then click **Save**.
2. **Use it** — Type **@** in your message, choose **Skills**, then pick it; or type **@** and part of its name. It stays in the message box after you send, so your next messages use it too, until you remove its chip or open another chat. With a document attached, you can send a skill without a message: Qube applies it to the document.
3. **Change it** — Choose it in **Your skills…**, edit it and click **Save**. Qube uses the new text from your next message. After a rename, messages and chips that already have the skill still find it.
4. **Delete it** — Choose it and click **Delete**. It can't be recovered. In earlier messages its chip then says **Deleted skill**.

If you close the window or choose another skill with changes you haven't saved, Qube asks first.

## Writing a skill that works

- **One clear approach works better than many small rules.** In Qube's tests, a skill was followed less often when it also held many instructions about tone and style. Put those in [custom instructions](custom-instructions.md) instead.
- **Keep it short.** A skill can have up to 1,000 characters, and longer texts were followed less often. Qube's own skills are a few lines each.
- **Say what the answer should contain, and in what order.** "Start with the decision, then the reasons, then what could go wrong" is easier to follow than "be thorough".
- **Models differ.** Some follow a skill's steps closely and others only loosely. If a reply ignores yours, ask for the missing part in your message, or try another model.

## How long a skill can be

A skill you write can be up to 1,000 characters long, and you can keep up to 50 skills. A name can have up to 60 characters and a description up to 120. Two of your skills can't share a name, but one may have the same name as one of Qube's.

## What a skill can't do

- **It can't start a web search or open files.** Type **@** and choose **Tools**, then **Internet** or **Library**, in the same message (`@[tool:internet]`, `@[tool:library]`). A note under your text says so when your skill asks for either; it doesn't stop you from saving.
- **Qube's rules on sources and accuracy still apply.** Qube still shows its sources, and still says so when it doesn't know.
- **It doesn't apply to deep research** (`@[tool:research]`), which has its own report structure.
- **It isn't used when Qube saves something** you ask it to remember, as in a message that starts with "Remember that…".

With custom instructions active, both apply; if they disagree, say in your message which one you want.

## Why was my skill left out?

Qube tells you when a reply doesn't use a skill you picked. The usual reasons:

| Qube says | What it means |
|-----------|----------------|
| **…at most three skills apply to one message.** | You picked more than three, counting Qube's own. The ones picked first are used. |
| **…it doesn't fit with this model's context window.** | The window is too small for your skill, your question and the reply. Shorten the skill, use one at a time, or raise **Context limit** in **Settings → AI & Models**. |
| **One of your skills wasn't used, because it no longer exists.** | You deleted it, and its chip was still in the message box. |
| **…because web search is off** or **library search is off** | The message asked for a source that is turned off, so Qube answered without skills. |

A skill is never cut part way: it is used whole or not at all. On a very small window, your custom instructions are left out before a skill you picked for that message.

## The switch on the same card

**Enable compositional reasoning skills** lets Qube pick some of its own skills by itself. It doesn't affect yours: a skill you pick with **@** works whether the switch is on or off.

## Privacy: where the skills you wrote are stored and sent

- Qube stores your skills on your computer, in `instruction_profiles.json` in Qube's data folder, next to your custom instructions, and included in Qube's backups (**Settings → Backup & restore**). Resetting the AI & Models page keeps them.
- With the **Internal Engine**, they never leave your computer. With an **External Server**, a skill is sent to the server you configured with each message that uses it.
- Qube's logs record a skill of yours by an internal id, never its name or text. The one exception is a detailed trace for troubleshooting, which records only when Qube is started with `QUBE_LLM_DEBUG=1`: it writes whole prompts to the LLM debug log (see [Diagnostic logs](../faq/diagnostic-logs-advanced-settings.md)).

## Related

- [Composer skills](../reference/composer-skills.md) — the skills Qube comes with
- [Instructions, skills, memory and preferences](../faq/instructions-skills-memory-preferences.md) — which to use when
- [Custom instructions](custom-instructions.md) — how every reply should be written
- [What do @ mentions do?](../faq/what-do-at-mentions-do.md) — tools, skills and commands in the composer
- [AI & Models settings](settings/ai-models.md) — where the card is
