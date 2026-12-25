# Memory not remembering

## Common questions

- Why doesn't Qube recall what I told it yesterday?
- Memory Manager is empty—what enables capture?
- The assistant forgot a fact I saved manually
- Why does Qube say it couldn't save that to memory?
- Why did the assistant make up something about me?

## What it is

Recall problems usually mean the fact was never stored, memory automation is disabled for **new** capture, the assistant is answering from general knowledge instead of Memory context, or the entry was deleted/edited in Memory Manager. Memory is not the same as chat history in a single conversation thread.

**Existing memories still recall when enrichment is off**—enrichment controls new automatic extraction, not retrieval of rows already saved.

**“Remember that…” always saves**, with enrichment on or off: start a message with it, or a sentence in a short message. Qube saves the fact before it replies, so a confirmation means it's in **Memory Manager**. If you deleted the same fact before, asking again brings it back.

**In later chats, Qube uses such a fact when your question is about it,** up to three at a time. Two things help:

- Name what you're asking about. “When is Sana's birthday?” finds the fact; “And when is her birthday?” may not.
- Ask in the language you saved it in. In English this works best.

A loosely related question, such as asking for a snack when you saved an allergy, often doesn't bring the fact up. Mention it in your message when it matters.

**Asked for something it was never told, a model can make up an answer.** In the first message of a chat, Qube tells it to say that it doesn't have it saved. Smaller models sometimes guess anyway, most often about earlier chats (“What did I tell you about my job?”). Check **Memory Manager** when an answer about you looks unfamiliar.

When Qube can't save it, it says **I couldn't save that to memory** and why:

| Reason | What to do |
|--------|------------|
| It has more than 300 characters | Send a shorter version, or split it into several |
| Your library is being reprocessed | Ask again once it's done |
| The search model isn't loaded | Ask again once it is |
| Writing it failed | Try again; if it keeps failing, restart Qube |

## Where to find it

Review entries in **Memory Manager** and toggles in **Settings → Memory** (enrichment, promotion, highlight recurring themes).

## Also called

forgot my preference, memory not working, long-term memory empty, assistant doesn't remember me

## How to…

1. Open **Memory Manager** and search for the fact—confirm it exists and text is correct.
2. Enable **Enable Memory Enrichment & Reflection** if you expect **new** facts to be captured automatically.
3. Turn on **Promote well-used memories to preferences** only if you want frequently used facts upgraded to preferences (requires enrichment).
4. Ask explicitly in chat (“What do you remember about …?”) after starting a **new** conversation to test recall.
5. Do not disable **Highlight memories that keep coming back** expecting it to stop recall—it only flags recurring rows for review.
6. Do not expect recall from Library documents—import facts to Memory or reference files with **`@[tool:library]`**.

## Related

- [Manage long-term memory workflow](../workflows/manage-long-term-memory.md) — review and edit entries
- [Memory settings](../features/settings/memory.md) — automation toggles
- [Memory vs Library FAQ](../faq/memory-vs-library.md) — different storage roles
