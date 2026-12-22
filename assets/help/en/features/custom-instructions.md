# Custom instructions

## Common questions

- How do I tell Qube how to answer, for example always in British English or always short?
- Where do I set custom instructions?
- Can custom instructions make Qube search the web or read my files?
- Why doesn't Qube follow my custom instructions?
- What does **Your instructions set: length** mean?
- Do custom instructions slow Qube down?
- Do my custom instructions leave my computer?
- What is the difference between custom instructions, skills and memory?

## What it is

**Custom instructions** tell Qube how you'd like it to answer: the language, how long replies should be, how to format them, the tone, or things it should know about you. Qube follows them in every chat reply until you change them, so you don't have to repeat them in each message.

You keep them in **profiles**, each with a name, such as "Work" and "Study". One profile is active at a time, or **None**, which means Qube's defaults. You can keep up to 50 profiles of up to 4,000 characters each. Custom instructions are available in every edition of Qube.

## Where to find it

Open **Settings → AI & Models → Custom instructions**, between **Generation** and **Chat style**. The AI & Models guided tour (**?** beside the page title) shows the card.

## Canonical answer

Open **Settings → AI & Models → Custom instructions**. Click **New**, name the profile, and type how you'd like Qube to answer, such as the language, length or format. Qube saves as you type and follows the active profile from your next message. Choose **None** to go back to Qube's defaults.

## Also called

system prompt, custom prompt, standing instructions, instruction profiles, personal instructions, answer style, reply style, how Qube answers, always reply in

## How to…

1. **Write your first instructions** — Click **New**, type a name, and click **Create**. The new profile becomes the active one. Type your instructions in the box, one per line if you like, for example: "Reply in British English. Keep answers short unless I ask for more detail. Use bullet points for steps." Qube saves as you type; the counter shows how many of the 4,000 characters you've used.
2. **Switch profiles** — Choose another profile from **Profile**. Qube uses it from your next message.
3. **Go back to Qube's defaults** — Choose **None (Qube's defaults)**. Your profiles are kept, and you can choose one again at any time.
4. **Rename, copy or delete a profile** — **Rename** changes the active profile's name. **Duplicate** copies it and makes the copy the active one, which is handy for trying a variation. **Delete** removes it after you confirm; its instructions can't be recovered.

## What custom instructions apply to

- **Every chat reply**, whatever Qube uses to answer: the model's own knowledge, your Library documents, your memories, a web search or `@[tool:help]`. That includes **Try again**, voice conversations, and Qube's short reply when you ask it to remember something.
- **Deep research reports** (`@[tool:research]`): the language and tone of the findings only. The report keeps its structure and its English headings, so "Reply in German" gives German findings under English headings.
- **Not** Qube's background tasks, such as chat titles and summaries, **Under the hood** (`@[tool:diagnostics]`), which explains Qube's own reply, or the **Desktop Companion**, which has its own style notes in **Settings → Desktop Companion**.

A change in Settings applies from your next message; a reply that is already being written keeps the instructions it started with.

## What custom instructions can't do

Instructions shape how Qube answers. They don't choose what Qube does:

- **They don't start web searches or open files.** "Always search the web" doesn't make Qube search. To search the web, type **@** in your message and choose **Tools**, then **Internet** (`@[tool:internet]`), or turn on the **Web** button. To use your files, add them to **Library**, then choose **Tools**, then **Library** the same way (`@[tool:library]`).
- **Qube's rules on sources and accuracy still apply.** When Qube answers from sources, it still shows them. It still says so when it doesn't know or can't find an answer. On some topics, such as health, money and law, it can still add a short disclaimer.
- **Qube can only name sources it was given**, such as your documents or a web search. Without any, it doesn't name sources, even if your instructions ask for them.

**What comes first.** Qube's rules on sources and accuracy come first, then what you ask in your current message, then your custom instructions, then Qube's own defaults. So "Answer this one in French" in a message is meant to win over a profile that says "Reply in English". Models don't always manage that: see **When Qube doesn't follow your instructions** below.

## Your instructions set: length, formatting, follow-up questions

Under the box, **Your instructions set:** shows what your instructions decide: **length**, **formatting** or **follow-up questions**. On those, Qube leaves out its own suggestions, such as "keep it brief" or "you may suggest a follow-up", so your instructions decide them.

- Qube recognises these in English only. In other languages no chips appear: your instructions still apply, but Qube's own suggestions on length and format stay in the prompt too and can pull replies their way. Writing the parts about length and format in English avoids that.
- When your instructions say whether to end with a question or suggest next steps, they take over from **Encourage brief follow-ups on general chat** (**Chat style**).

## Notes under your instructions

Notes appear under the box while you type. They never stop your instructions from being saved.

| Note | What it means |
|------|----------------|
| **Instructions can't start a web search…** | Your instructions ask Qube to search the web. When you want a search, type **@** in your message and choose **Tools**, then **Internet**, or turn on the **Web** button. |
| **Instructions can't open files…** | Your instructions ask Qube to read files. Add them to **Library**, then type **@** in your message and choose **Tools**, then **Library**. |
| **When Qube answers from sources, it still shows them.** | Your instructions ask Qube not to cite sources. |
| **Qube still says so when it doesn't know or can't find an answer.** | Your instructions ask Qube never to admit uncertainty. |
| **On some topics, such as health, money and law, Qube can still add a short disclaimer.** | Your instructions ask Qube to skip disclaimers. |
| **Qube can only name sources it was given…** | Your instructions mention sources or references. |
| **Long instructions leave less room for your documents and chat history with this model.** | The loaded model's context window is small (4,096 tokens or less) and your instructions are over 1,000 characters. See below. |
| **This model's context window is very small…** | The same with a window of 2,048 tokens or less. See below. |

## Long instructions and small context windows

Your instructions are sent to the model with every message, so they take room in its **context window** (**Context limit** in **Settings → AI & Models**). That room comes from the earlier conversation and from your documents or search results, never from the reply itself.

With the default context of 32,000 tokens this hardly matters: 4,000 characters are about 1,000 tokens. On a small window, Qube first keeps less of the earlier conversation. On a very small one (about 2,000 tokens), a reply may not have room for your instructions at all, most often when it uses your documents or the web; that reply then goes without them, rather than with them cut part way. **Under the hood** (`@[tool:diagnostics]`) says when that happened. Deep research does the same when the report wouldn't have room for its findings.

To avoid it, shorten your instructions, or raise **Context limit** if your computer has the memory for it. See [Generation parameters](../faq/generation-parameters.md).

## Do custom instructions make replies slower?

A little. The model reads your instructions before every reply, so long instructions make every reply start later, more so on a computer without a fast graphics card. In Qube's tests, 4,000 characters added about 4 seconds before each reply with a 9-billion-parameter model on a laptop without a separate graphics card. Short instructions cost much less.

- With **Think** on, a word limit such as "under 60 words" can make replies slower, not faster: the model may spend its reasoning counting words.
- "Always answer in great detail" can still be cut short in long conversations: Qube shortens the limit on a reply's length in some long chats to keep replies from going wrong. Starting a new chat helps.

## When Qube doesn't follow your instructions

Models differ in how well they follow instructions. In Qube's tests, some models followed a profile in almost every reply, and others in about 3 replies of 5. With a profile, some models also kept Qube's own rules, such as showing sources, a little less often than without one. When that matters more than style, for example for a question about your health, choose **None**.

**After a long conversation, your current message can lose to your profile.** If you ask for something your profile rules out, such as a table when it says "never use tables", the model may follow the profile instead. Then:

1. Say plainly in your message that this time is different, for example "This time, use a table."
2. Or choose **None** in **Profile** for that question.
3. Or start a new chat.

If instructions in another language don't seem to set length or format, see **Your instructions set** above.

## Custom instructions, preferences and memory

- **Preferences Qube guessed from your chats**, such as units or how much detail you like, are left out while a profile is active: your instructions are your own words, so they take over. The **Default units** you set in **Settings → General → Personalization** stay. If your instructions ask for other units, the model sees both: set **Default units** to match, or to **Use inferred units**.
- **Memory** keeps facts Qube learned about you, and uses one only when it seems relevant to a question. For rules you want in every reply, such as "I prefer bullet points", custom instructions are the reliable place.

See [Instructions, skills, memory and preferences](../faq/instructions-skills-memory-preferences.md) for which to use when.

## Privacy: where your instructions are kept and sent

- Your profiles are kept on your computer, in `instruction_profiles.json` in Qube's data folder, and included in Qube's backups (**Settings → Backup & restore**).
- With the **Internal Engine**, they never leave your computer. With an **External Server**, they are sent to the server you configured, as part of each message, like the rest of the conversation.
- Qube sends them to no other online service. Web searches are made from your question, not your instructions.
- Qube's logs and **Under the hood** record whether a profile was active, its length and what it sets, never its text or name. The one exception is a detailed trace for troubleshooting, which records only when Qube is started with `QUBE_LLM_DEBUG=1`: it writes whole prompts, your instructions included, to the LLM debug log (see [Diagnostic logs](../faq/diagnostic-logs-advanced-settings.md)).

## If Qube can't read your saved instructions

A message on the card says what happened:

- **Your saved instructions couldn't be read…** — the file was damaged. Qube set it aside as `instruction_profiles.json.corrupt-…` in the same folder and started fresh.
- **Some saved instructions couldn't be read…** — the rest are on the card, and a copy of the old file is kept.
- **Qube can't read your saved instructions right now…** — the file may be locked by another program. The card can't save until Qube can read it again.
- **These instructions were saved by a newer version of Qube…** — update Qube to change them.

## Related

- [AI & Models settings](settings/ai-models.md) — where the card is, with the other model settings
- [Instructions, skills, memory and preferences](../faq/instructions-skills-memory-preferences.md) — which to use when
- [Your own skills](your-own-skills.md) — an approach for one kind of task, picked with @
- [What do @ mentions do?](../faq/what-do-at-mentions-do.md) — choosing web search, Library or a skill
- [Generation parameters](../faq/generation-parameters.md) — context limit and reply length
- [Cognitive Router — how routing works](../faq/cognitive-router-how-routing-works.md) — how Qube decides where an answer comes from
- [Diagnostic logs](../faq/diagnostic-logs-advanced-settings.md) — the LLM debug log
