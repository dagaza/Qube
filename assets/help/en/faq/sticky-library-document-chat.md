# Sticky library document for one chat

## Common questions

- Do I need to attach my PDF every message?
- Why is the file chip still in the composer after I send?
- Does voice still use my document when the composer looks empty?
- Does Qube read my whole document or only parts of it?

## What it is

When you attach **`@[file:…]`** (or upload from Conversations), Qube can keep that **one library file** scoped to the **current conversation** until you remove the chip. What each new message gets from the file depends on its size and on what you ask:

- **A small document** (up to about 8,000 characters, some three pages) goes in **whole with every message**, when the context window has room.
- **A larger document, for a task on all of it**, such as “Summarise this” or “Translate it”, also goes in whole when there is room. When there isn't, Qube uses passages from all over the document and tells you what share of it the reply is based on.
- **A question about a larger document** **searches that file again** (chunk retrieval with a filename filter)—the model does not “remember” the PDF from earlier turns.
- **A message that only asks for the last reply in another form**, such as “Make this shorter” or “Translate that into Spanish”, works on **that reply** and doesn't read the file. To work on the file again, name it: “Make the document shorter”.

This is separate from **`@[tool:library]`**, which searches **all** ingested documents.

## Where to find it

**Conversations** composer file chip, **Settings → General → Composer** toggles:

- **Keep attached library document for this chat** (default on)
- **Show “scoped to this document” hint above composer chips** (default on)

## Also called

persistent file attach, document scope per chat, sticky file chip, Cursor-style doc chat

## How to…

1. Attach or upload a file and send a question.
2. For follow-ups, type or use voice **without** re-attaching—the file chip may remain above the composer (or scope applies in the background for voice).
3. Remove scope by clicking **✕** on the file chip.
4. **Deep research** clears document scope for that send path.
5. If the file was deleted from **Library**, Qube clears scope and shows a warning.

## Related

- [Chat with a library document](../workflows/chat-with-a-library-document.md)
- [Add a document from Conversations](../workflows/add-document-from-conversations.md)
- [What do @ mentions do?](what-do-at-mentions-do.md)
