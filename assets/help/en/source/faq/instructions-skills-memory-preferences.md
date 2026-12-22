# Instructions, skills, memory and preferences: which to use when

## Common questions

- Should I use custom instructions, a skill or memory?
- What is the difference between custom instructions and memory?
- What is the difference between custom instructions and skills?
- Why doesn't "remember that I like short answers" work as reliably as custom instructions?
- Do the Desktop Companion's style notes change chat replies?

## What it is

Qube has several places where you can tell it about yourself or how to answer. They do different jobs:

| Use | For | Example | Where |
|-----|-----|---------|-------|
| **Custom instructions** | How every reply should be written, until you change it | "Reply in British English. Keep answers short. Use bullet points for steps." | **Settings → AI & Models → Custom instructions** |
| **A skill you pick with @** | A way of thinking for your next messages, until you remove it | Pick a skill from the **@** list to have Qube work through a problem a particular way | **@** in your message (`@[skill:…]`) |
| **A skill you write** | Your own approach for a task you repeat | "Turn my notes into a weekly report. Start with the result, then the risks." | **Settings → AI & Models → Reasoning skills → Your skills…**, then **@** in your message |
| **Reasoning skills Qube picks** | Approaches Qube chooses by itself for a message | Off by default | **Settings → AI & Models → Reasoning skills** |
| **Memory** | Facts about you, used when a question needs them | "I'm vegetarian." "My dog is called Pip." | Say "remember that…", or let Qube learn; review in **Memory Manager** |
| **Default units** | The units for weather and other numbers | Metric | **Settings → General → Personalization** |
| **Desktop Companion style notes** | How the companion comments, never chat replies | "Keep comments playful." | **Settings → Desktop Companion** |
| **@ tools and the Web button** | Where one answer comes from | `@[tool:internet]`, `@[tool:library]` | **@** in your message, or the **Web** button |

## Canonical answer

Use **custom instructions** for how every reply should be written, **memory** for facts about you that Qube uses when they're relevant, a **skill** from the **@** list for a way of thinking, which stays on your messages until you remove its chip, and **@ tools** or the **Web** button to choose where an answer comes from. Instructions never start a search or open files.

## Also called

instructions vs memory, instructions vs skills, system prompt vs memory, preferences vs instructions, where to put my preferences, custom instructions or memory

## How to…

1. **Rules for every reply go in custom instructions.** Memory uses a fact only when it seems relevant to a question, so "I prefer bullet points" saved in memory won't shape every reply. Custom instructions are sent with every message.
2. **Facts about you go in memory**, unless every reply needs them. "I teach a table tennis class" helps when you ask about lesson plans; it doesn't need to be in every prompt.
3. **A way of thinking is a skill.** You can use Qube's, or [write your own](../features/your-own-skills.md) for a task you repeat. A skill you pick with **@** stays in the message box after you send, until you remove it, and comes before your custom instructions on each message that carries it; skills Qube picks by itself come after them.
4. **Choosing where an answer comes from is an @ tool or the Web button.** Custom instructions can't start a web search or open your files.
5. **Units:** while a profile is active, Qube doesn't use the preferences it guessed from your chats, and your instructions take over. **Default units**, if you set them, still apply: keep them in line with your instructions, or set them to **Use inferred units**.
6. **The Desktop Companion** has its own style notes; custom instructions don't apply to it, and its notes don't apply to chat.

## Related

- [Custom instructions](../features/custom-instructions.md) — profiles, what they apply to, and what to expect
- [Your own skills](../features/your-own-skills.md) — writing one, and what it can't do
- [Memory vs Library](memory-vs-library.md) — facts about you versus your documents
- [What do @ mentions do?](what-do-at-mentions-do.md) — tools, skills and commands in the composer
- [Memory Manager](../features/memory-manager.md) — review what Qube remembered
- [Desktop Companion settings](../features/settings/desktop-companion.md) — the companion's own notes
