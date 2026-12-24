## [Unreleased]

### Added
- **Chat:** **Custom instructions** tell Qube how you'd like it to answer, such as the language, length, format or tone. They apply to every chat reply, and to the language and tone of deep research findings. Keep them in named profiles in **Settings → AI & Models → Custom instructions**, up to 50 of 4,000 characters each, and choose one, or **None** for Qube's defaults. They're saved as you type and used from your next message. Under the box, Qube shows what your instructions set (length, formatting or follow-up questions), on which it leaves out its own suggestions, and notes where an instruction can't work, such as asking it to search the web. Instructions never choose searches or tools, and Qube's rules on sources and accuracy still apply. They stay on your computer, or go to the External Server you configured as part of each message. The help (`@[tool:help]`) explains what to expect, such as how well different models follow them, and what happens on a small context window.
- **Skills:** You can now write your own skills: an approach for a task you repeat, such as a weekly report or a lesson plan. Write them in **Settings → AI & Models → Reasoning skills → Your skills…**, up to 50 of 1,000 characters each, then type @ in a message and pick one; yours come first and are marked **Yours**. They're used only when you pick them, and can't start a search or open files. If one doesn't fit the model's context window, Qube leaves it out whole and tells you. They are kept on your computer and included in backups.

### Changed
- **Chat:** A skill you add with @ now stays in the message box after you send, so your follow-up questions use it too. Remove it with its close button; opening another chat clears it.
- **Chat:** Qube now reads a small attached document whole, up to about 8,000 characters, with every message, as long as the context window has room. It used to look up about five passages that matched your message, so "Summarise this" was answered from part of the text. For a task on a larger document, such as a summary or a translation, the whole text also goes in when there is room. When there isn't, Qube uses passages from all over the document and tells you what share of it the reply is based on. Replies about an attached document can take longer to start. Questions about a larger document are looked up as before.
- **Composer:** You can send an attached document with a skill without writing a message. Qube asks the model to apply the skill to the document.
- **Composer:** The `@` search now shows the best-matching skills. It looked only at the first 16 matches, so a short search could miss a better one.

### Fixed
- **App:** Choosing **Exit Qube** or **Restart Qube** and then keeping your unsaved changes now leaves Qube as it was. The tray icon and the desktop companion disappeared, and after a restart you had called off, the next exit restarted Qube. With unsaved changes in the `settings.json` editor, Qube could quit all the same and lose them.
- **Chat:** The model now gets your messages with their line breaks and indentation. Qube put every message on one line first, so a pasted letter lost its paragraphs, code its indentation and a table its empty cells. In a chat with an attached conversation, messages still go in as one line.
- **Chat:** Your messages now show with their line breaks and indentation, in older chats too. They were shown on one line. Copying a selection from your message keeps its line breaks.
- **Chat:** With a document attached, "Make this shorter" or "Translate that into Spanish" now works on Qube's last reply. Qube gave the model the document again, so it often summarised or translated that instead. Name the document, as in "Make the document shorter", to work on the document itself. English requests only; others work as before.
- **Chat:** Qube now tells the model which document you attached. Some models answered "Please paste the text" with the document already in front of them.
- **Memory:** "Remember that …" now saves the fact whether or not **Enable Memory Enrichment & Reflection** is on. It was off by default, and Qube still answered that it had made a note. The fact is now saved before the reply, and when it can't be saved, Qube says so and why. Asking for a memory you once deleted brings it back.
- **Memory:** Qube now uses the facts you asked it to remember in ordinary chat, when they bear on your question. After "Remember that my dentist is on Mill Street", asking "Where is my dentist?" often got a guess, since Qube looked at those facts only for questions such as "What do you remember about …?".
- **Memory:** Asked in a new chat for something about you that it was never told, such as "When is my wedding anniversary?", Qube now tells the model to say it isn't saved instead of guessing. Some smaller models made up an answer. It can still happen, and more so later in a chat, where nothing changes.
- **Memory:** Qube no longer removes a fact you asked it to remember. Its daily clean-up of unused memories, which runs when Qube stays open for more than a day, deleted those too. They now stay until you delete them.
- **Memory:** A pasted text that contains "note that" or "remember that" is no longer taken as a request to remember something, which gave a short "I've noted that" instead of an answer and left out your skills. The phrase now counts at the start of a message, or at the start of a sentence in a short one. "Don't forget my … is …" and "Remember this: …" now work too.
- **Chat:** Words such as "according to", "document" or "on the internet" inside a long pasted text are no longer taken as a request to search your library or the web. With that search off, Qube told the model to say it can't search, and left out the skills you had picked. In messages over 300 characters, it now looks for such a request only in the first and last sentence.
- **Chat:** Mentioning a document or the web is no longer taken as a request to search. "How do I make a PDF smaller?" could make Qube say that library search is off and leave out the skills you had picked, and "Write a poem about the weather in April" was searched on the web when web search was on. Qube now looks for a request, such as "What does the lease say about pets?" or "Look it up online".
- **Library:** With library search on, a clear request such as "What does the lease say about pets?" now always searches your documents. Many were answered without looking, most often with the Balanced search model. A question about a text you pasted, or that Qube wrote in the chat, is answered from the chat.
- **Deep research:** On a small context window, deep research now writes its findings instead of failing with "the model call failed". When the sources don't fit the window, it leaves out the lowest-ranked ones and says how many, under the findings. With a window of 2,048 tokens, which Qube can give a large model on a computer with 16 GB of shared memory, standard research failed on about half of the questions tested and thorough research on most of them. When not even one source fits, the report says the window is too small and names **Context limit** in **Settings → AI & Models**.
- **Chat:** With a context of about 2,000 tokens, Qube no longer forgets the conversation between messages. It set aside more room for its own instructions than they use, which left none for earlier messages, so each question was answered as if it were the first. On computers where the graphics chip shares the main memory, Qube picks a context this small by itself when a large model leaves little room. When a reply uses sources, there is still only room for a short exchange. Contexts of 4,096 tokens and more work as before.
- **Chat:** Numbered lists are no longer cut off at "4.". In longer chats, and after a reply that went wrong, Qube's check for a model stuck in a loop took any four numbers in a row for a loop and stopped the reply there, whatever the items said. It now stops a list only when its items are empty or keep repeating, and it also catches two or three items that repeat in turn.
- **Chat:** With gpt-oss, asking for more detail on a short answer, as in "What is a kiln, in more detail?", now gets a fuller reply in a few short sections. Qube told the model both to structure its reply and to answer in a single concise paragraph, so it kept to one short paragraph.
- **Chat:** A reply that keeps repeating the same paragraph is now stopped after a few copies, instead of running until it reaches its length limit. Some small models did this for over three minutes. Qube's check for a model stuck in a loop only looked at the last few hundred characters, where a long paragraph doesn't fit twice. It now also stops a reply whose lines have brought nothing new for a while. A line counts as new the first two times, so text that repeats on purpose, such as a song's chorus or a block of code shown twice, is left alone.
- **Chat:** A question that starts with a short instruction, such as "Answer this one in English, please: how does a kettle switch itself off?" or "Please be brief: what does pip do?", is now treated as a new question. Qube took "this one" or the leading "Please" as pointing back to the conversation: it told the model the question was about the earlier answer's subject ("Der Schieber" after an answer in German) and searched the web for that subject along with the question. A follow-up that already names what it asks about, as in "What about Rust?", no longer gets that note either, and "Did he win a Nobel Prize?" after a question about a person now refers to that person, not to the prize.
- **Library:** "What do my garden notes say about …?" and "Do my lab files cover …?" now search your documents, as "What do my notes say about …?" already did. A follow-up that asks your documents or memories about something the chat hasn't covered yet, as in "Is there anything in them about grafting?", keeps the search Qube chose for it instead of being answered from the conversation alone. After "Does my lease mention pets?", the next question is searched with "my lease", not "my lease mention pets".
- **Scientific evidence:** Answers to health questions now carry Qube's "not medical advice" caution more reliably. Qube recognised a medical question by a short list of words, each in the singular, so "Does peppermint tea help patients with insomnia?" and "Can coffee make heartburn worse?" got no caution, and the first one searched the general scholarly sources instead of the medical ones. Plurals now count ("patients", "treatments", "therapies", "trials"), and everyday health words such as "heartburn", "vitamin", "headache" or "side effects" add the caution without changing which sources are searched, so a question about antibiotics and gut bacteria still searches the biology sources. The caution is also kept when none of the sources found address the question, which is when the model answers from general knowledge; before, it was dropped then.
- **Chat:** On a small context window, such as 4,096 tokens, each message now keeps more of the conversation and of the search results. Qube set aside about 300 tokens for reasoning skills on every message, even with **Enable compositional reasoning skills** off; it now keeps that room only when a skill can be used. On 4,096 tokens, a first message with search results gets about a fifth more of them.
- **Diagnostics:** **Under the hood** (`@diagnostics`) and the routing debug log now say how much of the conversation and of the search results fit in each reply's context window. Qube recorded these numbers before it worked them out, so they were always empty.
- **Help:** The lists of controls for **Settings → General** and **Settings → Knowledge** now include **Keep attached library document for this chat**, the composer hint for a scoped document, and the relevance reranker's switch and download buttons, and the `@diagnostics` reference names its shorthand, `@[tool:underhood]`. The help pages were built from older copies, so these were missing.
- **Chat:** Switching to another model, or changing the context size, right after sending a message can no longer crash Qube. Qube could read the old model while it was being unloaded.
- **Dialogs:** Pressing Enter in a dialog that asks for a name, such as New Folder, Rename Conversation or a new custom instructions profile, now confirms it instead of closing it.
- **Skills:** When a skill you ask for with @ is left out of a reply, Qube now tells you which one and why: at most three skills apply to a message, two of them can't be used together, it doesn't fit in the space set aside for skills, or the reply doesn't use skills, as when web search is off. They were left out without a word. A skill's text is also never cut short any more: it goes in whole, or not at all.
- **Skills:** With **Enable compositional reasoning skills** off, a skill you ask for with @ no longer brings others along. Qube still added skills whose keywords appeared in your message, so meeting notes that said "by Friday" also got the calendar skill.
- **Skills:** With three skills asked for with @, a reply that uses scientific sources now also keeps Qube's own guidance on citing and weighing evidence. It was left out without a word.
- **Composer:** In the `@` list, Enter now picks what you typed: `@library` attaches **Library** and `@int` attaches **Internet**, each with one Enter. The list put its categories first whenever their description matched, so `@library` then Enter opened **Files**, and a second Enter the file picker; `@int` ended on **Scientific literature**. A category still comes first when you type its name, as in `@files`.
- **Help:** **Under the hood** is now found by typing `@diagnostics` (or `@under`), as its tooltip and help say. They named `@underhood`, which the `@` list never found. A message that already holds `@[tool:underhood]` still works.
- **Local models:** A model too large for the graphics memory no longer crashes Qube at the first message. Qube put all of its layers on the GPU, the load succeeded, and the first reply then ran out of memory and closed the app. Qube now compares the model with the graphics memory that is free before it loads. On a graphics card, it puts as many layers on the GPU as fit; on a graphics chip that shares the main memory, it tries a smaller context first and then loads the model on the CPU. A message says so, and your **GPU offload layers** setting isn't changed. This covers NVIDIA, AMD and Intel GPUs on Windows and Linux; on Macs, Qube only notes the result in its log.

## [1.4.9] - 2026-12-13

### Added
- **Developer tools:** A set of 34 invented long questions for **Evidence** (`eval/retrieval_corpus/v1_evidence_long.json`), in 13 disciplines and with 4 about invented subjects, each also asked in a short wording, with the scholarly sources' results captured and labelled blind, so the search and the relevance filter can be measured on long questions offline. The capture tool (`tools/capture_knowledge_fixture.py`) records each source's response time and can also search a discipline's own sources, the question's topic (`--topic-arm`) and a second search on the field's own terms (`--second-arm`); the replay (`tools/evaluate_knowledge_quality.py`) gains `--route-arm policy`, which replays the sources today's routing picks.

### Changed
- **Scientific evidence:** Long English questions keep more of the papers that answer them. With the relevance reranker on, each paper is scored against the whole question and against its topic (the question without the words that only say how it's asked, with acronyms spelled out as the papers spell them), and the better score counts; a paper that passes on the topic alone must mention the question's uncommon words and names. On 30 invented long questions, 6 now find enough sources instead of 1 (with the source change below); short questions, and questions about invented subjects, come out as before.
- **Scientific evidence:** Every Evidence search except a medical one now includes OpenAlex and Crossref, which held most of the relevant papers in every discipline tested. Medical questions leave Crossref out: its results let a question about an invented drug claim support. Europe PMC is no longer searched unless a tool or preset names it: it took about 19 s on most calls, longer than any profile waits for a source.
- **Chat:** The **Think** button's tooltip now reads "Reason before answering (slower)", and the onboarding tour and the help say what Think does: the model reasons first, the reasoning waits in a folded **Thinking** block above the reply, and reasoning that runs past about 2,000 tokens or 5 minutes is cut short so the answer still comes.
- **Deep research:** With **Think** on, the model now reasons about the sources before it writes a report's findings, as it does before a chat reply. In a blind comparison of 31 reports, the findings written this way were preferred in 19, and 1 of the 31 had an invented or reversed claim, against 9 of the 31 written without reasoning. While the model reasons, the progress line reads "Thinking about the sources · 2 min 5 s"; the reasoning is saved with the report and folded above it ("Thought for 207 s"), and, as in chat, it isn't copied, spoken or sent back to the model. It takes longer: in tests with a 9B model, about 4 minutes a report instead of 40 s on a laptop's integrated GPU, and about 5 minutes more than without Think on its CPU alone. The reasoning stops at about 2,000 tokens and has no time limit, so a slower computer waits longer instead of reasoning less; **Stop** ends it at once. When the loaded model's context can't hold the sources, the reasoning and the findings, as with the context of at most 4,096 tokens Qube allows on a 16 GB computer whose GPU shares its memory, the findings are written without reasoning, as with Think off. Think applies to the **Internal Engine** only; with an external engine whose server sends the model's reasoning separately, the progress line now says "Thinking about the sources" instead of "Writing the findings" with 0 words.

### Fixed
- **Chat:** Asking Qube to create, draft, generate, make, prepare, outline or design something, such as a job description, a cover letter, a meal plan or an itinerary, now gets a full reply. When a message needed no search and didn't use words such as "write a", "explain" or "list", Qube told the model to keep its reply to one short paragraph or a few sentences, so a request for a document got a one-paragraph summary of it. Short factual questions ("What is…", "Who is…", "Convert…") still get short answers.
- **Chat:** Replies with tables, section dividers or a closing list are no longer cut off or lost. Qube's checks for a model stuck in a loop read some ordinary formatting as a loop and stopped the reply mid-sentence, with no message: a table column 24 or more characters wide, empty table cells, three `---` dividers close together, the same short line under several headings ("Rest" in a training plan) or a numbered item still being written. That could happen with any model. With gpt-oss, a table column 18 or more characters wide also cut the reply off at that column once it had finished: a whole training plan streamed in, then only its title and the table's first row were kept. And a finished reply whose last line was a bullet point was saved as "[Previous assistant response suppressed due to degeneration detection]": that is what reopening the chat, copying it or exporting it showed, the model was told its previous reply was unreliable, and the chat's next replies got a lower length limit. A long document that keeps naming its subject, such as "the water" in a lesson on the water cycle, no longer shows "Improving response" and gets written a second time: Qube's check after the reply took a short phrase repeated close together for a loop, so the reply took two to four times as long and could be replaced by a version written in a fallback format. Real loops are still stopped.
- **Chat:** With **Think** on, the model's reasoning no longer comes out as the reply. It now streams into a folded **Thinking…** block above the answer, which then says how long it took ("Thought for 34 s"); click it to read the reasoning. The reasoning is saved with the chat, but it isn't spoken, copied with the reply or sent back to the model on later turns. Before, Qwen3.5's reasoning was shown as part of the reply, followed by a stray `</think>`, and Qube's checks for runaway output read the reasoning as the reply: they could stop it mid-thought, leaving no answer, or swap it for a retry. On five test questions with Think on, every reply came back as a clean, correct answer, with no stray tags, stops or retries. Replies saved earlier with their reasoning in them now show it folded as well.
- **Chat:** With **Think** on, reasoning that runs past 2,048 tokens or 5 minutes is cut short and the model is asked for its answer, so a reply always comes; the block then says "(cut short)". Qube's own requests to the model (memory extraction, the deep research steps) and its retries of a badly formatted reply never think, so they no longer spend their small budgets reasoning. Qube also no longer adds a line about `<think>` tags to a Qwen3 model's prompt when Think is on: Qwen3.5 quoted it in its reasoning.
- **Chat:** Scrolling with the mouse wheel over one of Qube's replies now scrolls the conversation from the first notch. Before, the first notch moved the reply's text up a few pixels inside its bubble, cutting off the top of its first line, and the conversation didn't move; scrolling back did the same. Pressing End, Page Down, Space or the Down arrow after clicking a reply moved its text the same way. Your own messages weren't affected.
- **Deep research:** A report no longer loses its findings when the model takes more than 2 minutes to write them. Qube stopped waiting after 120 s and showed the report with its sources but no **Findings** section and no word about why; on a computer without a GPU, that happened to 17 of 31 reports in a test. Qube now waits for as long as the model keeps writing, and the progress line says what it's doing: "Reading the sources…", then "Writing the findings · 1 min 20 s · 180 words". If the model stops responding (5 minutes without new text, or 15 minutes before it starts), returns nothing or fails, the report says so under **Findings**; findings already written are kept and marked as cut off, and the notification says "sources only, no findings" or "findings cut off". The same applies with an external engine.
- **Deep research:** Starting a deep research right after pressing **Stop**, on a reply or on another deep research, no longer gives a report without findings. A Stop cancelled every later request Qube made to the model, memory extraction included, until your next chat message; it now cancels only what was running or waiting when you pressed it.
- **Voice:** When the wake word or the microphone button starts listening and you don't say anything, the message box comes back. Before, it stayed on "Working..." with the send button on **Stop listening**, and neither that button nor Enter sent a typed message, so a wake word picked up by mistake left the chat stuck.
- **Settings:** The **Evidence-first** retrieval profile's description says what it does: it waits a little longer for scholarly sources, and in **My knowledge** presets it ranks papers with a DOI or peer review higher. It said it favored well-cited sources when ranking, which no search did.
- **Web search:** "Try again." now repeats your previous question, as do "Retry", "Search again", "Go again", "Redo it" and "I turned it on, try now". Right after a reply that couldn't search or found nothing, "How about now?", "Any luck?" and "It should work now" do too; after an ordinary answer they keep their usual meaning ("What about now?" after a question about 1900 still asks about today). Before, Qube took the phrase itself as the question: with the **Web** button on it searched the web for "Try again." and answered about a song of that name, and right after you switched on **Hybrid Internet Mode** it didn't search at all and said again that it couldn't go online. A retry is now routed, searched and answered as the question it repeats.
- **First start:** While models download, the startup progress bar now fills once, from 0% to 100%, with each model counting by its size. Before, it filled only its first tenth for each file and dropped back to 0% when the next one started. With nothing to download, it moves as before. The line under the bar now gives Whisper Small's own size; it could show another model's size, such as 1.40 GB.
- **Web search:** When a question needs live information (weather, news, prices) and internet search is off, the reply now tells you how to turn it on in Qube: **Hybrid Internet Mode** in the tools panel or in **Settings → Privacy & data**, or the **Web** button above the message box. Before, it told you to check a browser, an app or a website instead.

## [1.4.4] - 2026-12-08

### Added
- **Local models:** Qube now warns you when the model doesn't fit in free memory. The weights of layers that run on the CPU are read from the model file through the system's file cache, which RAM figures count as free, so a model can look like it fits and still be read from disk for every word: replies slow to a crawl, CPU and GPU use stays low and the computer stalls. Right after a load, **Model may not fit in memory** appears when free memory can't hold those weights plus about 1 GB. After a reply, **Model is being read from disk** appears when Qube read more from disk than the weights themselves (Linux and macOS). Both say how much memory the model needs, how much is free and what helps; the hardware tuning help page explains it.

### Changed
- **Telemetry:** On Linux, the **RAM** figure in the sidebar and in **Telemetry** now counts the loaded models' weights. Linux counts the weights of layers that run on the CPU as free memory, because they sit in its file cache, so the figure could read 88% while the model no longer fit and was read from disk. Hover the figure to see how much it adds and what system monitors show; it reaches 100% when the models need more memory than there is. macOS and Windows already count those weights.

### Fixed
- **Library:** A document attached to a chat is found again when its file name has a line break in it, as a PDF saved under its multi-line title can. The document was indexed, but sending the message turned the line breaks in its name into spaces, so the search looked for a name the Library didn't have; the reply then said the document's contents weren't found and described it from its file name. The attachment now keeps its name. New documents are added under their name with each line break made a space, and adding such a file again offers to replace the copy added under the old name.
- **Library:** When a document attached to a chat has no searchable text in the Library, the reply now says it couldn't read the document and suggests adding it again, without guessing what it contains. Before, the model was given the Library preview's "Document contents not found in vector store." as if it were the document, and cited it as source [1].
- **Library:** Documents with an apostrophe in their name (such as "Investor's Guide.pdf") can be renamed and previewed. Renaming one changed its name in the Library list but not in the search index, so chats attached to it found nothing, and its preview showed an error.
- **Local models:** A new Qube profile no longer takes **GPU offload layers** and **CPU threads** from the settings that versions before `settings.json` saved. Those values stopped changing in May and overrode the defaults Qube works out from your hardware: a fresh profile on an AMD laptop chip got 12 GPU layers instead of all of them, so most of a 9B model was read from disk for every word. Your other preferences are still brought over.

## [1.4.3] - 2026-12-07

### Added
- **Developer tools:** A chat-titling barrage (`tools/title_barrage.py`, with 50 invented first exchanges in `eval/fixtures/title_barrage/cases.json`) runs the sidecar's titling the way the app does, checks every title, and records the model's raw output next to the final title, so a bad title can be traced to the model or to the clean-up. `--replay` re-runs only the clean-up on saved outputs, without the model. Your own chats can be added at run time with `--real-db`; their results are written outside the repository only.
- **Developer tools:** A held-out set of 26 invented first exchanges for the title barrage (`eval/fixtures/title_barrage/holdout.json`), written and frozen before any prompt change was tried on it, to confirm a titling change chosen on the 50 cases.

### Fixed
- **Chat titles:** The title clean-up no longer spoils good titles from the model. It kept acronyms and apostrophes wrong ("Tcp Vs Udp", "Iphone", "Pythons Gil"), and it threw away titles that used a common word such as engine, user, message or title, or that repeated a short message that was already a good title ("Sourdough starter tips"), and replaced them with fragments of the reply ("Here the Essentials for Keeping"). On 50 test chats, bad titles fell from 12 to 3.
- **Chat titles:** A chat whose first reply failed now gets its title from the first real answer; before, it kept "New Conversation" for good. A saved error reply ("Native model not loaded …") is no longer used to make a title. A chat you rename yourself is never renamed automatically, even when you rename it while its title is being made.
- **Chat titles:** The sidecar is asked for a title in a way that keeps it from answering the chat instead. A code question no longer gets part of the answer as its title ("Fetch Returns a Promise, Use Await" is now "Fetch Promise and JSON Parsing"), an error trace no longer gets an invented error name, and "What can you do?" gets "AI Assistant Capabilities" instead of no title. Product and tool names are kept ("RabbitMQ vs Kafka", not "Event Bus Comparison"). On 26 test chats kept back until the change was chosen, bad titles fell from 3 to 0; on the 50 chats used to choose it, from 3 to 0.
- **Wallpapers:** A view with a wallpaper (the chat, the Library or a Settings preview) that was closed while its background was still being drawn could make Qube quit: the drawing thread finished on a view that no longer existed. That background is now dropped. This also caused the 1.4.2 release run's test failure (`test_transcript_wallpaper_host_refresh_callback`).

## [1.4.2] - 2026-12-06

### Added
- **Developer tools:** A held-out set of 30 long web questions (`eval/retrieval_corpus/v1_web_long.json`: 26 answerable, 4 about invented products or events), written and frozen before any run on it, with fixtures captured in both wordings (`tools/capture_knowledge_fixture.py --web-arms`; `--pages-dir` also keeps the pages read, outside the repo) and baselines for the knowledge-quality replay.
- **Diagnostics:** General web's retrieval diagnostics record whether a claim frame was removed (`claim_check`), when close results were kept (`rerank.relative_keep`) and any near-miss page read (`near_miss_fetch`): counts and scores only, no text.

### Changed
- **Web search:** A question framed as a claim check, such as "I've heard that … Is that true?", now searches for the claim and judges results against it, without the frame. The same applies to `@trusted`, the scholarly search and follow-up handling. On the long-question set, 13 of 26 answerable questions find enough sources, up from 11.
- **Web search:** With the relevance reranker on, when the best web result clearly matches, results that score close to it are kept too, if their title or snippet names any unusual name in the question, such as a product model. On the long-question set, 15 of 26 find enough sources from snippets alone, up from 13.
- **Web search:** With the relevance reranker on, when no web result matches well enough but some come close, **Balanced** and **Thorough** read the closest results' pages (up to two or three). They answer from the passages that match, if the page names the unusual names in the question. **Fast** never reads pages. On the long-question set, 18 of 26 answerable questions find enough sources, up from 15, with nothing irrelevant kept. The 4 questions about invented things still get no sources. A read adds about 2.6 s (median), and only on those turns.
- **Release CI:** WinGet auto-submit merges the `winget-pkgs` fork and opens manifest PRs in one step, so a failed fork sync does not run `wingetcreate submit` against an out-of-date fork.

### Fixed
- **Dependencies:** Bump `filelock` to 4.3.3 for `pip-audit` (30 advisories against 4.2.9, CVE-2026-144333 to CVE-2026-144405, fixed in 4.3.0).

## [1.4.1] - 2026-12-01

### Changed
- **Privacy policy:** The desktop privacy policy uses neutral wording about where chats are stored, what can leave the device on the network, and optional removal of local data during uninstall (`docs/privacy-policy.md`).

### Fixed
- **Web search:** In installed builds, a web question that made Qube open a result page (for example, to read a match result) failed with "Sorry, my brain encountered an error." The page reader's settings file and word lists were missing from the package, in every release up to 1.4.0. They are now bundled, the build stops if they are missing, and `--self-check-bundle` reads a test page. A page that still cannot be read is now skipped, and the answer uses the other pages and the search snippets.

## [1.4.0] - 2026-12-01

### Added
- **Release tooling:** `Qube --self-check-bundle <result.json>` checks, offline and before Qt or any model loads, that a packaged build can import the relevance reranker and correct a misspelled word; the Linux, Windows and macOS smoke scripts run it, so a build missing either part fails its smoke job.
- **Developer docs:** Knowledge-retrieval follow-up plan (`docs/knowledge_retrieval_followups.md`, stages S14+); `docs/knowledge_retrieval_quality_assessment.md` is closed.
- **Developer tools:** The knowledge-quality replay can compare runs whose candidate pools differ (`tools/evaluate_knowledge_quality.py --compare <run> --pool-scoring shared`, and in `tools/evaluate_heuristic_ab.py`). It merges duplicate papers as the live scholarly merge does, and after a source-pack change (`tools/capture_knowledge_fixture.py --refresh-routes --refresh-stage <stage>`) older runs still rebuild the pool they ranked.
- **Developer tools:** Library and memory retrieval can be measured offline. A synthetic corpus of documents, memories and questions (`eval/library_memory_corpus/v1_library_memory.json`) is captured once per embedder (`tools/capture_library_memory_fixture.py`) and replayed through the production searches (`tools/evaluate_library_memory.py`), with baselines for Fast, Balanced and Power. `tools/capture_library_memory_rerank.py` records the relevance reranker's scores for the same candidates.
- **Diagnostics:** With the relevance reranker on, each library search and memory recall writes one `[RerankShadow]` line to `qube.log` after the reply: the reranker's scores and counts for its candidates, with no question, passage text or file name.
- **Diagnostics:** Each question sent to Evidence (`@evidence`, or Evidence as the default knowledge service) writes one `[AnswerType]` line to `qube.log`: the kind of source the sidecar and a word rule think it needs (research papers, a guide or a reference page), with no question text. It changes nothing yet; `qube.knowledge.answer_type_shadow_enabled` turns it off.
- **Developer tools:** Two more held-out sets, written and committed before any run on them: follow-up subjects (`eval/router_corpus/followup_subjects_v2.json`, 29 cases) and the kind of source a question needs (`eval/retrieval_corpus/source_kind_v1.json`, 30 cases).
- **Developer tools:** A labelled set of cited sentences from two of Qube's shipped chat models (`eval/citation_grounding/v2_shipped_models_pairs.json`: 497 cited pairs over 38 source sets, with today's citation prompt and a stricter candidate that did not reduce unsupported citations, so it does not ship), with a baseline for `tools/evaluate_citation_grounding.py`.
- **Developer tools:** Held-out sets in German, French, Spanish, Danish and Chinese, written and frozen before any run on them: 40 library and memory questions (`eval/library_memory_corpus/v1_multilingual.json`), each the translation of a synthetic English question, asked over translated documents and memories, 10 of them about English documents; and 20 web and scholarly questions (`eval/retrieval_corpus/v1_multilingual.json`), captured live and labelled blind. Both have baselines.
- **Developer tools:** `tools/capture_knowledge_fixture.py --recapture-stage <stage>` re-runs a scientific fixture's searches live, as the pipeline plans them, and keeps the recapture beside the first capture; the knowledge-quality replay uses each fixture's latest recapture at or before the stage it replays.
- **Knowledge / Library / Memory:** Questions in other languages are scored by a second, multilingual relevance reranker (`cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`, int8, ~136 MB). It downloads in the background the first time such a question reaches a search, or from **Settings → Knowledge → Search quality → Download multilingual reranker**; until then those questions are ranked as before. Danish, Norwegian and Swedish questions now count as non-English too. On the non-English test questions, scholarly searches keep no off-topic papers (54 % before), and off-topic passages fall from 83 % to 47 % of what plain-chat library search keeps. English questions are unchanged.
- **Developer tools:** The library and memory replay takes the multilingual reranker's recorded scores (`tools/capture_library_memory_rerank.py --model multilingual`, `tools/evaluate_library_memory.py --multilingual-scores`), with baselines for the non-English set on all three embedders.
- **Developer tools:** A `@trusted` fixture can hold both of a turn's DuckDuckGo searches, with and without the site limit (`tools/capture_knowledge_fixture.py --trusted-arms`), and the replay ranks either one, or the follow-up search as Qube sends it (`tools/evaluate_knowledge_quality.py --trusted-arm scoped|unscoped|fallback`). Five `@trusted` questions with UK, EU, Australian and Canadian official sources (`eval/retrieval_corpus/v1_trusted_non_us.json`), frozen before capture and labelled blind, have baselines. The trusted replay now counts each page as a Wikipedia or DuckDuckGo result by the search that found it, as Qube does.

### Changed
- **Chat history:** The history sent with each turn now fits a token budget taken from the loaded context window, counted with the model's own tokenizer on the internal engine. The newest messages are kept first, and an older message that does not fit whole is shortened rather than dropped. A 4k window no longer overflows with ten long turns, and retrieved sources keep their share of the prompt.
- **Sidecar:** The CPU sidecar model uses physical-core thread counts: up to 4 threads to generate and all physical cores to read the prompt. On an 8-core laptop titles arrive about 3× faster (9.3 s to 2.8 s), and a main model running on the CPU at the same time slows far less. The inference transparency row in Settings shows the counts.
- **Sidecar / retrieval:** The sidecar source digest is off by default. It could not finish within its 1.5 s budget, so turns with large retrieved context waited the full 1.5 s and never received a digest. `qube.sidecar.source_digest_enabled` still turns it on.
- **Knowledge sources:** Sources that need an API key, such as IEEE Xplore, NICE, EPO OPS, NASA ADS, FRED and Semantic Scholar, are skipped when no key is set, instead of running and returning nothing. Retrieval diagnostics list each skipped source (`adapter_skips`).
- **Knowledge sources:** USPTO PatentsView, BLS and Eurostat are retired: PatentsView's search host no longer exists, BLS has no series search, and Eurostat's search returns 404. They leave the discipline source packs and the scientific and finance defaults (finance now uses SEC EDGAR, FRED, World Bank and OECD), and stored preferences no longer turn them on. WHO GHO and NIST NVD leave the medicine and engineering packs, because they searched health-indicator names and the CVE database rather than evidence.
- **Scientific evidence:** Physics questions also search Crossref, alongside arXiv, INSPIRE-HEP and OpenAlex. It finds sources the physics pack missed, for example on loophole-free Bell tests.
- **Library / memory:** With the relevance reranker downloaded and on, library search (plain chat and `@library`) and memory recall keep the passages and memories it scores as relevant to your question, in place of the embedding-similarity floors. On the synthetic corpus, off-topic chunks fall from 0.73–0.78 to 0.39–0.40 of those kept on all three embedders and nDCG@5 rises from 0.80–0.90 to 0.95–0.96; for memory recall the off-topic share falls from 0.16–0.85 to 0.05. Memories are scored in the first person ("The user's sister" reads "My sister"), the way you ask about them. The check adds about 0.2 s to a plain-chat library search. Searches limited to one document, questions the reranker skips (such as non-English ones) and turns without the reranker keep the floors. Pro **Precision retrieval** now runs only where the reranker does not; its tooltip, tour step and help say so, and the reranker's tooltip names Library passages and saved memories.
- **Library / memory:** When library search or memory recall finds candidates but the reranker keeps none, the reply is told "Your documents don't cover this." or "I don't have that saved." (both, on a turn that searched both), and may then answer from general knowledge, labelled as such. On the synthetic corpus this happens on 10 of the 13 library questions the documents don't answer and on none of the 69 they do; for recall, on 5 of 5 and 0 of 13.
- **Library / memory:** A follow-up that leans on the conversation, such as "And on tarmac?", searches your library and memories with the conversation's subject, or else your previous question, in front of it; `@library` searches the same text. Under the floors, multi-turn plain-chat library nDCG@5 on the synthetic corpus rises from 0.80 / 0.46 / 0.34 to 0.91 / 0.76 / 0.58 (Balanced / Fast / Power).
- **Memory:** Knowledge-tier memories (facts about other people, facts you asked Qube to remember, and facts taken from documents) no longer fade with age, so a recent note no longer outranks an older fact. Context notes still fade over 30 days and conversation summaries over 14.
- **Follow-ups:** Web and knowledge searches keep the conversation's subject in more kinds of follow-up. An ordinal ("Is the second one stable?") picks that item from the list in the previous answer; "there", "he" or "it" after a where-, who- or which-question means the place, person or thing the answer named; an earlier statement ("My father has type 2 diabetes.") gives its subject to the next question ("Which foods should he avoid?"); and a facet question ("What's the contribution limit this year?") stays on the subject. On a new set of 22 follow-ups the search now carries the subject on 14 (3 before), and none of its 7 topic switches picks up the old one.
- **Follow-ups:** Routing and the "[Continuing our discussion of …]" hint use the conversation's subject, and only when the turn continues it. The hint no longer names the turn's own words ("I reset my wifi router") or a facet ("the security risks") in place of the subject.
- **Settings (Privacy & data):** **Open logs folder** on the Data & egress overview opens `~/.qube/logs/` in your file manager (also on **Settings → Diagnostics**).
- **Trusted knowledge:** `@trusted` can now find official pages outside the US. Its DuckDuckGo search is limited to Wikipedia, `.gov`, `.int` and `.edu` sites, which leaves out sites such as gov.uk, nhs.uk, europa.eu and canada.ca. With the relevance reranker on, when the pages it finds are not enough to answer, Qube sends one more search without that limit and keeps the trusted pages that answer. On five UK, EU, Australian and Canadian questions, the pages kept that answer the question went from 4 to 8. The extra search waits Qube's usual pause between searches, about 4 s.

### Fixed
- **Knowledge / packaging:** Installed builds now include the spellchecker's English word list, so web and knowledge searches again add a correctly spelt variant of a misspelled query word. 1.3.60 builds left out `spellchecker/resources/en.json.gz`, which switched the variant off; the build now stops if the file is missing.
- **Native engine:** The cap that keeps `max_tokens` within the loaded context window now runs. It was skipped on every turn, logging `[OutputTokenBudget] clamp skipped`; llama-cpp's own limit meant no request overflowed.
- **Library:** New documents get their one-sentence description (tooltip) again; with the bundled Qwen3 sidecar the blurb always came back empty. The blurb reads the first chunks of the document up to 2500 characters, so a file that opens with a bare heading no longer gets an invented description. Existing documents are not backfilled.
- **Memory:** With memory enrichment on, session episode summaries are written again (the Qwen3 sidecar returned nothing). Small-talk sessions, under 20 words from you in the window, are not summarised.
- **Tests:** The scientific evidence test no longer calls live APIs, and the bootstrap download tests no longer write into the developer's `~/.qube`. The whole suite now runs against a throwaway home directory.
- **Knowledge sources:** The IETF RFC source returns RFCs again. It queried Datatracker's API index, which lists the API's resources, so it found nothing for any question. It now searches RFC titles and abstracts and ranks the matches; in a live check it returned RFCs for all 13 networking questions among 18 asked.
- **Scientific evidence:** Scholarly results no longer list a paper twice when one copy's title starts with a chapter number ("2 Evidence for dark matter…").
- **Scientific evidence:** A clinical trial counts as named only by its whole name. "The scientific consensus on…" is no longer read as the 1987 CONSENSUS trial, which had cut that question's PubMed search to the single word "CONSENSUS". Without the reranker, "dapagliflozin" no longer counts as a mention of the DAPA-HF trial.
- **Memory:** Memory recall and conversation recaps ("what have we been working on?") return memories again, and core memory runs again. In every release since 1.0.0 these searches failed with "'bool' object is not callable" whenever there was a candidate, and returned nothing.
- **Memory:** The first word of a sentence and titles such as "Dr" are no longer taken for names a memory must contain. "What's my cat called?" finds the memory about your cat instead of dropping every memory without "What's"; 11 of the 32 synthetic memory questions were affected.
- **Library:** Plain-chat library search and `@library` no longer return saved memories, as raw JSON, among document passages.
- **Follow-ups:** "What's …" is no longer read as a possessive, which made "What" the subject of the next turn ("How old is What?"), and a reply that opens with "Yes." no longer makes "Yes" the subject. This applies to web and knowledge searches too.
- **Memory:** With memory v7 salvage on (off by default), the older messages that fall out of the history sent with each turn now reach salvage; none did before. Each message is salvaged once per session, instead of the same 24 being stored again, and their facts reinforced, on every run.
- **Memory:** "What did we decide last time?" and other recall questions asked after a conversation on another subject search your memories and documents again. They were treated as chat follow-ups and recalled only your preferences.
- **Follow-ups:** After "Who wrote Pride and Prejudice?", "When did she die?" is no longer rewritten to "When did Pride and Prejudice die?": "he" and "she" are left alone when the earlier question asked who made a work.
- **Follow-ups:** A question that refers to itself ("How much is the deposit and how is it protected?") no longer carries the previous conversation's subject into the web search.
- **Library / Help:** An `@library` search that finds nothing now says your documents don't cover the question, instead of saying a web search failed, and your next message is no longer treated as following a failed web search. `@help` keeps its own "no matching help" line when internet is on. Both now show "Searching your documents..." or "Searching Qube help..." instead of "Searching the Web...", and the WEB indicator stays off.
- **Web search / Scientific evidence:** When the relevance reranker cannot score a question written in Chinese, Japanese or Korean, the relevance filter no longer drops every web result, and scholarly results are ranked on the words they share with the question as well as on meaning: such text is now matched in character pairs. Questions in Latin script are matched exactly as before.
- **Trusted knowledge:** When DuckDuckGo could not answer a `@trusted` search, the Wikipedia fallback searched for "site:wikipedia.org OR site:gov OR site:int OR site:edu" along with the question, and mostly found unrelated articles. It now searches the question.

## [1.3.60] - 2026-11-25

### Added
- **Knowledge:** Optional **relevance reranker** for web and knowledge sources — local ONNX cross-encoder (~87 MB) with **Settings → Knowledge** toggle and one-click download; wide parallel recall, query resolution, cross-encoder relevance gating, sufficiency/consolidation, and richer **evidence packs** in prompts for Evidence, Live Sources, and related routes (retrieval quality S1–S13).
- **Developer tooling:** Knowledge-quality capture and evaluation (`tools/capture_knowledge_fixture.py`, graded metrics and A/B harnesses); assessment roadmap in `docs/knowledge_retrieval_quality_assessment.md`.

### Changed
- **Knowledge routing:** Scientific adapter selection is discipline-driven (legacy query-type routing removed); recency and ranking heuristics tuned across scientific, trusted, finance, and web paths.
- **Web retrieval:** Balanced depth may fetch up to **two** result pages (tooltip in **Settings → Knowledge**).

### Fixed
- **Release / Chocolatey:** The push script attempts every package before failing, so a `qube-cuda` push rejected while an older version is stuck in moderation (HTTP 403) no longer blocks the `qube` and `qube-vulkan` pushes.
- **CI / knowledge eval:** `tools/evaluate_knowledge_quality.py` no longer crashes on Windows cp1252 consoles when printing the recency summary.

## [1.3.59] - 2026-11-23

### Added
- **Conversations:** Per-chat **sticky library document** scope — persisted attached filenames, composer chips restored when you reopen a chat, and the LLM worker merges sticky files on every turn; **Settings → General** composer toggles; help corpus **v1.0.35** with FAQ **Sticky library document for one chat**.
- **Knowledge (retrieval quality, phase 0/1):** Offline evaluation harness (`tools/evaluate_knowledge_quality.py`, fixtures under `eval/retrieval_corpus/`), richer evidence context in prompt blocks, and pipeline tuning groundwork documented in `docs/knowledge_retrieval_quality_assessment.md`.

### Changed
- **Shell / transcript:** Transcript wallpaper and splash overlay performance probes (`QUBE_UI_PERF`), deferred resize/cache builds, and main-window tools-pane polish.
- **Knowledge:** OpenAlex adapter, bundle builder, and source-reliability ranking adjustments for evidence quality.

### Fixed
- **CI / transcript wallpaper:** Clear wallpaper cache build pending state when resize work is paused so async background builds do not strand on slower runners.

## [1.3.58] - 2026-11-22

### Added
- **Conversations:** Add documents while chatting — composer upload, **@ → Files → Upload new document…**, and drag-and-drop into the transcript; shared Library indexing pipeline; sticky `@[file:…]` routing chip after send for follow-up turns scoped to that document.
- **Help corpus:** Workflow article **Add a document from Conversations**; what's-new entry for composer/library ingest paths.
- **Linux build:** Vulkan / SPIR-V CMake prefix helpers for `llama-cpp-python` GPU variant installs.

### Changed
- **Composer / theme:** Recent-mention chip styling; composer palette upload action; splash minimize/close button chrome (opaque QSS for translucent shells).
- **Shell:** Tools pane show/hide is single-step geometry (no width animation); defer expensive transcript wallpaper work during tools-pane toggles; optional `QUBE_UI_PERF` logging.
- **TTS:** Kokoro ONNX compatibility shim for voice synthesis on varied package versions.

### Fixed
- **CI / help seed:** Bootstrap hint exposure and help seed state test fixture.
- **CI / themes:** Theme preview width tests on wide windows after tools-pane geometry change; prune stale `TranscriptWallpaperHost` surface-refresh callbacks after preview tests show the session window.
- **Linux tray:** Minimum context-menu width for readability.

## [1.3.57] - 2026-11-21

### Added
- **Conversations:** Per-chat sticky **Web**, **Evidence**, **Trusted**, and **Deep Research** toggles (mutually exclusive with in-app toast when switching); composer skips redundant `@tool` chips when a sticky knowledge route is active.
- **First-run bootstrap:** **Alternative** tier chips and copy for Gemma / Nemotron as main chat model choices vs default Qwen; main-LLM selection hint on the consent screen.

### Changed
- **Library:** Built-in **Qube** help corpus documents are **read-only** (pin only — no rename, move, or delete); help seed re-indexes when manifest articles are missing from the vector store.
- **Help corpus (v1.0.34):** GPU offload slider FAQ (safe cap vs model layer count, thumb position, settings above model depth); Library read-only Qube docs; golden `@help` fixtures.
- **Conversations UI:** Defer transcript relayout while the tools pane width animates to reduce jank.
- **Shell / splash:** Splash boot step colors via per-row QLabel styling; system tray and Desktop Companion context menus use prestige action-menu theming.
- **Settings (AI & Models):** Tour copy clarifies GPU slider maximum vs loaded model layers.

### Fixed
- **Release CI (Linux):** Harden bundled `llama_cpp` release smoke imports and CUDA bundle verify via `.qube_linux_variant` marker; skip GGUF decode on runners without AVX512-VNNI while keeping libggml objdump checks.

## [1.3.56] - 2026-11-20

### Fixed
- **Linux native inference (1.3.55 regression):** Packaged `libggml-cpu` built on CI with `GGML_AVX_VNNI` enabled could emit VEX `vpdpbusd` (classic AVX-VNNI). On AMD Zen 4 / 7840HS-class CPUs (AVX512-VNNI only) that opcode SIGILLs during Q8 matmul, so chat could exit with no error dialog. **1.3.55 Vulkan packaging was not the cause** — the failure was the bundled ggml CPU backend.
- **Linux CPU / Vulkan / CUDA:** Build Linux `llama-cpp-python` with `-DGGML_NATIVE=OFF`, `-DGGML_AVX_VNNI=OFF`, and `-DGGML_AVX512_VNNI=ON` (CUDA falls back to source when a wheel fails lib checks) so CI does not bake in host `__AVXVNNI__` / VEX paths and release binaries include EVEX Q8 kernels for AMD Zen 4.

### Changed
- **Release CI:** After PyInstaller, `smoke_linux_llama_inference.sh` **objdump-verifies** bundled `libggml-cpu` (EVEX Q8 dot). GGUF decode runs locally or when the runner has **AVX512-VNNI**; **CUDA/Vulkan matrix legs skip decode** on driverless/GitHub runners and use bundle verification instead.

## [1.3.55] - 2026-11-19

### Added
- **Conversations:** **Under the hood** turn diagnostics — `@[tool:diagnostics]` / `@[tool:underhood]` composer attachments, Turn Diagnostics Bundle generation, conversation actions, exports, and Library help coverage for narrating orchestration on a specific assistant reply.
- **Settings (Privacy & data):** Toggle **Technical detail in @diagnostics bundles** (optional `llm_debug` excerpts alongside routing metadata; prompt bodies still omitted).

### Changed
- **Release CI:** Bump `wingetcreate` to **v1.28.1.0** for WinGet manifest schema **1.28.0**; fix fork `compare` API path so release jobs can verify `winget-pkgs` sync.

### Fixed
- **Linux Vulkan GPU offload:** Stop shipping a bundled `libvulkan` on Vulkan builds; preload distro `libstdc++`, `libdrm`, and `libvulkan` before PyTorch/PyInstaller copies load; disable only the bundled Vulkan loader (keep PyAV `av.libs` `libdrm` so `faster_whisper` / STT can import); narrow `LD_PRELOAD` in `.deb` / AppImage launchers when needed so Mesa RADV works on AMD/Intel without manual tweaks (#64).
- **Conversations UI:** Fix transcript wallpaper lag when maximizing the window — stale pixmap cache no longer paints at startup size until a debounced rebuild (#65).
- **Help (`@help`):** Tune golden retrieval and canonical patterns so “without citations” queries rank **Cognitive router** FAQ ahead of turn diagnostics.

## [1.3.54] - 2026-11-17

### Added
- **Conversations:** Branch from any assistant message into a new session (prefix copy, folder lineage, knowledge-graph copy for evidence in the branch).
- **Conversations:** **New conversation** window shortcut (standard **Add Tab**) when the Conversations page is active.
- **Web discovery:** Browser-like DuckDuckGo HTML session (`curl_cffi` Chrome impersonation when available; falls back to plain `requests`); bundle `curl_cffi` in frozen Windows builds.
- **Web discovery:** User-assisted recovery after a DDG bot challenge — open the blocked search in the system browser, then **Resume search** to lift the pause and re-run the turn with live web pinned.
- **Native inference:** Cap context length on unified GPU memory (APU / Apple-style) when GPU layers are active to reduce OOM risk.
- **Native inference:** In-app notification when GPU offload was requested but the session loads CPU-only, with reason codes (e.g. no DRI access, missing Vulkan libs, libdrm shadowing).
- **Linux GPU:** Preload system `libdrm` before PyTorch can shadow AMDGPU/Vulkan discovery; extend llama-cpp runtime `PATH` / `LD_LIBRARY_PATH` without importing `llama_cpp` early.
- **WinGet:** Desktop privacy policy page and `PrivacyUrl` in locale manifests; render manifests at schema **1.28.0** for current `winget-pkgs` compliance.
- **Chocolatey:** `chocolatey-submit` workflow, PNG package icon, fail `choco push` on non-zero exit, CUDA moderation recovery docs (`docs/chocolatey_cuda_moderation.md`).

### Changed
- **Discourse / web routing:** Strip search-venue phrases (“on Wikipedia”, “online”); keep real subjects on “verify that …” prompts; pass composer `@internet` attachment into resolved retrieval queries.
- **Model Hub:** Defer Editor’s Picks catalog build until after first show; batch hub list layout updates to reduce startup jank.
- **Linux `.deb`:** Build with `fpm` xz compression and enforce GitHub Releases size limits for large CUDA packages.
- **WinGet submit:** Sync the `winget-pkgs` fork with upstream before `wingetcreate submit`; document manual `gh api merge-upstream` when the PAT lacks `workflow` scope.
- **Release CI:** Pass `--ignore-warnings` to `winget validate` so schema-header warnings do not fail the manifest job.
- **Release CI:** Build arm64 macOS artifacts on `macos-15` (GitHub retired the `macos-14` runner image; cancelled jobs blocked `release`); serialize tag builds so only one release run per tag is active; run arm64 and Intel macOS matrix legs one at a time (`max-parallel: 1`) so queued arm64 jobs are not cancelled while Intel holds a macOS runner.
- **Release CI:** Retry Windows `vulkan-sdk` Chocolatey install and fail the job if `VULKAN_SDK` is still missing (avoids silent continuation into the Vulkan wheel build).
- **Chocolatey:** Harden CUDA resubmit path and push reliability; fix `chocolatey-submit` workflow PowerShell argument splatting.

### Fixed
- **Retrieval Inspector:** Show diagnostic fields when provenance has SERP-only fetches (no page URLs).
- **arXiv adapter:** Use `https://export.arxiv.org/api/query`.
- **Embeddings preset:** Fix balanced search preset Hugging Face repo casing for fastembed alignment.
- **Dependencies:** Bump `anyio` to 4.14.2 (CVE-2026-63374, CVE-2026-64847); pin `curl_cffi` for DuckDuckGo browser impersonation and bump `cffi` to 2.1.1 so `pip` resolves alongside `cryptography`; bump `soupsieve` to 4.0.1 for `pip-audit` (CVE-2026-126190–CVE-2026-126193).

## [1.3.53] - 2026-09-17

### Fixed
- **Web search:** Fix `UnboundLocalError` on `@internet` / WEB routes caused by a shadowed `get_retrieval_profile` import in `LLMWorker`.
- **Web search (@internet):** Stop injecting the “internet disabled” system prompt when composer `@internet` forces a live search while the global internet toggle is off.
- **Web answers:** Detect cross-source epistemic conflicts (e.g. scheduled vs completed outcome snippets) in general-web bundles and add synthesis guidance so the model does not merge incompatible claims.
- **Settings (form layout):** Improve card form row sizing on macOS and narrow layouts — top-aligned multi-line labels, wrapped path/status text, and tighter vertical sizing for toggles and action rows.
- **CI (Windows):** Refit settings selector width in layout tests after `show()` so font metrics match production and widest labels are not elided on Windows.
- **Release CI:** Pin `action-gh-release` to v2.6.0, upload assets sequentially, delete orphan draft releases before publish, and upload large Windows installers last to avoid concurrent asset upload failures.
- **Dependencies:** Bump `soupsieve` to 2.9.2 (CVE-2026-85999, CVE-2026-86000).
- **Updates:** Manual update fallback now points users to both the Qube website and GitHub Releases; Linux AppImage detection reads `APPIMAGE` via `os.environ`.

## [1.3.52] - 2026-09-16

### Fixed
- **macOS Dock:** Restore the main window when the Dock icon is clicked after hide-to-tray (red X), without affecting menu bar tray or Desktop Companion single-click use.
- **Settings (macOS):** AI Engine and local model rows expand to the full card width on narrow layouts instead of collapsing left.

### Changed
- **WinGet auto-submit:** Sync the fork before opening PRs; skip submit when an open PR already exists for the version; document PAT requirements and tolerate sync failure without failing the release job.

## [1.3.51] - 2026-09-11

### Added
- **WinGet / Defender docs:** investigation playbook and WDSI submission guide for CUDA `Validation-Defender-Error`.
- **Release checksums:** publish SHA-256 for all Windows installers in GitHub Release notes and attach `SHA256SUMS.txt`.

### Fixed
- **CUDA first-run bootstrap:** Remove the 20-minute post-install “install grace” path that skipped bootstrap consent and model downloads on fresh CUDA installs (including GitHub downloads and the installer’s Launch Qube step). First launch now runs the normal bootstrap flow. Explicit `--winget-validation` remains for release CI smoke only.

## [1.3.50] - 2026-09-04

### Fixed
- **TTS Kokoro inference:** Upgrade `kokoro-onnx` to 0.6.1 so the `speed` input matches the bundled `kokoro-v1.0.onnx` model (float32). Fixes ONNX Runtime `INVALID_ARGUMENT` errors during voice preview and playback on installed builds.

## [1.3.49] - 2026-09-03

### Fixed
- **TTS voice preview (Windows):** Use Kokoro's synchronous `create()` API instead of async `create_stream()` so the TTS worker does not hang on Windows and block Settings preview / output test buttons.
- **TTS output device fallback:** When the selected output device is unavailable, persist the working system-default device for playback instead of retrying the bad index on every preview.
- **TTS preview diagnostics:** Log Settings preview requests, queueing, playback failures, and completion in `Qube.Audio`.

## [1.3.48] - 2026-09-03

### Fixed
- **TTS (installed builds):** Bundle Kokoro dependency assets in PyInstaller — `language_tags`, `phonemizer`, and `espeakng_loader` (native library + espeak-ng-data) — so TTS loads on Windows, macOS, and Linux frozen builds.
- **Bootstrap Nemotron download:** Point Nemotron 3 Nano 4B Q8 at the public `unsloth/NVIDIA-Nemotron-3-Nano-4B-GGUF` repo (fixes 401 Unauthorized from the gated `bartowski/...-BF16-GGUF` catalogue entry).

## [1.3.47] - 2026-09-03

### Fixed
- **Windows audio devices:** Filter duplicate PortAudio endpoints (prefer WASAPI) so Settings input/output lists align with Windows Sound; refresh device menus when opened so hot-plugged USB/Bluetooth devices appear without restart.
- **TTS voice settings (Windows):** Load Kokoro when ONNX + voices are on disk even if the PyAudio output stream fails at boot; retry with the system default output device; auto-reload when opening Voice & Audio or using TTS Refresh; disable the voice picker and preview buttons until the engine is ready; surface specific load/preview errors instead of a generic message.
- **Bootstrap consent:** Allow feasibility checks to skip RAM enforcement when appropriate so low-memory sessions can still proceed with disk-only guidance.
- **Light theme splash:** Improve splash card text contrast on light backgrounds.

## [1.3.46] - 2026-09-02

### Fixed
- **Kokoro TTS download (bootstrap + Settings):** ONNX assets now download from the official `thewh1teagle/kokoro-onnx` GitHub release instead of removed files on `hexgrad/Kokoro-82M` (fixes 404 on first-run bootstrap and **Download base TTS model**).
- **Composer `@[file:…]` mentions:** exclude the built-in Qube help corpus from file picker results; ignore tool/category routing tokens when filtering filenames.
- **Frameless modals (Windows/Linux):** centralize prestige-style dialog chrome so borders and translucency re-apply reliably after the native window handle exists.
- **Windows silent uninstall wipe:** Inno Setup supports `/DELETEUSERDATA=1` to remove `%LOCALAPPDATA%\Qube` and `%USERPROFILE%\.qube` during silent uninstall; fix `{userprofile}` expansion via `{%USERPROFILE}`.
- **WinGet install grace:** post-install validation runs without mock bootstrap downloads; diagnostics distinguish smoke vs install-grace paths and write grace boot traces for CUDA release CI.
- **Dependencies:** bump `pypdf` to 6.16.1 (CVE-2026-84309/84310/84311).

### Added
- **Release CI (CUDA):** richer WinGet validation smoke failure output (mode, grace trace) and clearer wait/retry handling in `smoke_installed_cuda.ps1`.

## [1.3.45] - 2026-08-31

### Added
- **Native model reload feedback:** changing GPU layers, CPU threads, or context limit in Settings → AI & Models shows a success toast when the model reload completes (including CPU-fallback loads).
- **Native load CPU fallback:** when GPU offload or context allocation fails (``Failed to create llama_context``), automatically retry on CPU before surfacing an error.

### Fixed
- **Model Manager branding (installed builds):** publisher logos, Official badges, and “Official model by / Modified by” detail lines resolve bundled assets via ``resource_path()`` (fixes missing branding on Windows/macOS/Linux PyInstaller installs).
- **STT Whisper (legacy cache layout):** resolve bundled Whisper from flat ``stt/small/`` or Hugging Face hub-cache snapshots so Linux dev installs with only ``models--Systran--…`` weights load correctly.
- **Chat without a conversational model:** universal “open Model Manager” prompt replaces the hardcoded Qwen 3.5 9B bootstrap download when no GGUF is loaded.
- **Native GGUF load errors:** modal dialog with actionable hints for missing shards, non-chat models (ASR/embed), and memory/context failures (previously log-only).
- **Windows GPU defaults:** when VRAM cannot be detected (typical Vulkan/iGPU installs), default GPU layers to **0** (CPU) and cap the slider at 32 instead of ~74 layers that commonly fail ``llama_context`` creation.
- **PyInstaller voice assets:** bundle ``kokoro_onnx`` (``config.json``) and ``openwakeword`` pretrained ONNX models so TTS and wakeword work on installed builds.
- **Release CI (Windows CPU):** silent install after the upgrade smoke no longer hangs on Inno ``AppMutex``. Setup now terminates running ``Qube.exe`` before the mutex check (same as uninstall), and install smokes stop the process tree and wait for exit before launching the next Setup.exe.

## [1.3.44] - 2026-08-31
