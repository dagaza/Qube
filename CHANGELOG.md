## [Unreleased]

### Added
- **Conversations:** Select text across messages by dragging. Start on a message or in the empty space beside it. Past the top or bottom edge the chat scrolls along, also inside one long reply. The copied text says who wrote what, and leaves out a reply that is still being written.
- **Conversations:** Select and copy a whole conversation. Click a message and press Ctrl+A, or right-click it and choose **Select conversation**. The copied text says who wrote what ("User said:", "Qube said:") and keeps the numbers and bullets of lists. A reply that is still being written is left out.
- **Conversations:** While you read a long answer, its question stays in view: a card at the top of the chat shows the question's first two lines, also while the reply is being written. Click it to go to the question.

### Changed
- **Conversations:** Ctrl+A in a message selects the whole conversation. To select one message, right-click it and choose **Select message** (before: **Select All**, on replies only).
- **Conversations:** Selected text in a message has the same colour as a selected conversation, and is readable in the light theme.

### Fixed
- **Conversations:** Code in a reply stays as the model wrote it. Before, when the reply was finished, Qube could take parts of the code for source numbers: `items[0]` lost its `[0]`, lines were joined and the indentation was lost. Replies saved with this damage can't be repaired; ask again to get the code.
- **Conversations:** When Qube removes a source number that belongs to no source, it no longer leaves a space before the full stop. Brackets with a 0, such as the interval [0, 1], are no longer taken for source numbers.
- **Conversations:** The chat follows a reply while it is written, and opens at its last message. Before, it could stop scrolling along, or open further up. Scroll up to read in peace, and back to the end to follow again.
- **Conversations:** A reply from a fast model appears while it is written. Before, its text could stay hidden until the model paused or had finished.
- **Conversations:** Tables with numbers, check marks or single letters no longer show extra rows with "```". A table directly below a line of text is shown as a table.
- **Conversations:** The text you read stays still while a new reply is written. Before, below a long reply it could jump up by a line and back with every new line.

## [1.6.1] - 2026-12-30

**In short:** a release of fixes. Switching between the dark and the light theme no longer takes seconds, and typing a new **Context limit** no longer reloads the model at each digit. Notifications leave the keyboard alone, and Qube says when it reloads a model. With an external server, Qube notices when a model goes round in circles while it thinks.

### Changed
- **External Server:** When a model goes round in circles while it thinks, Qube notices, stops it and asks again without thinking. A line in the chat tells you so. Before, you waited until the model had used up its room for thinking. The same goes for Deep Research's report.
- **External Server:** Once a model has gone round in circles, Qube asks the server to let it repeat itself less while it thinks. In our tests with Qwen3.5 4B, far fewer questions ended in a loop. This works with llama.cpp's server, LM Studio, Ollama and vLLM.
- **Local models:** When a changed **Context limit**, **GPU offload layers** or **CPU threads** makes the model reload, a notification says so and tells you when the model is ready. While any model loads, a line above the message field says that, too. Loads of about a second or less aren't announced.
- **Local models:** A reload for a changed setting waits until Qube has finished its reply. Before, it stopped the reply.

### Fixed
- **Themes:** Switching between the dark and the light theme is much faster, with a short fade. After a first start, and once you had opened **Settings**, it could take several seconds.
- **Themes:** The previews in **Settings → Themes** are no longer cut off on the right when the page gets narrower than its cards.
- **Local models:** Typing a new **Context limit** no longer reloads the model before you have finished the number. Press Enter or leave the field to apply it. Holding one of the field's arrows, or dragging **GPU offload layers** or **CPU threads**, reloads the model once, when the value stops changing.
- **Local models:** A message sent while the model is loading waits for it before Qube prepares the reply. Before, the reply could be prepared with the wrong details of the model.
- **Notifications:** A notification no longer takes the keyboard away from you or reacts to Enter while you type. Before, Enter could open Settings instead of sending your message.
- **Notifications:** Two or more at the same time are no longer squeezed into the space of one. When the window has no room for all of them, the newest are shown first.
- **Settings:** Changing between British and American English no longer breaks **Settings** until a restart.
- **Settings:** Links to one card of a page, such as **Open My knowledge**, go to that card again and open it when it is collapsed.
- **Settings:** Headings that were missing are back: **Local models** and **Chat style** in **AI & Models**, and **Wakeword**, **Advanced Voice & Audio Options** and **Speech-to-text (STT)** in **Voice & Audio**.
- **Guided tours:** The tour of **Settings → AI & Models** is up to date and shows only what applies to the engine you use. The tours of **Knowledge**, **General**, **Help**, **Privacy & data** and **Advanced** show what they left out, too.
- **Conversations:** The **Deep Research** button above the message field is no longer cut off in a narrow window. Where there is little room, it says **Research**.

## [1.6.0] - 2026-12-29

**In short:** use Qube with models that run on **other servers**: Ollama and LM Studio now work properly, and vLLM, llama.cpp, LiteLLM, Azure OpenAI and others are new, on your network or on the internet. Companies can set up Qube for many computers with one file. The log no longer holds text from your chats, and voice is off until you switch it on.

**After updating:**
- If you use Ollama, choose it once more under **Connection** in **Settings → AI & Models**. Qube didn't use your earlier choice after a restart.
- If you typed an API key in **Settings → Knowledge**, enter it again. It wasn't kept.
- On Windows, make a new backup. Older ones lack your settings and some other files.
- Logs from before the update still hold text from your chats. Use **Clear log** under **Settings → Diagnostics** and, for the **LLM debug log** and the **Routing debug log**, under **Settings → Privacy & data**.

### Added
- **External Server:** Connect Qube to other servers that run models: vLLM, llama.cpp, SGLang, LiteLLM and others that speak the OpenAI API. Click the cogwheel next to **Connection** in **Settings → AI & Models**. An address and, if the server wants one, a key are often enough. **Test connection** shows step by step what works, and what to do if something doesn't. Keys are kept in your system's keychain, and Qube asks you before the first message goes to a server outside this computer.
- **External Server:** Choose which model answers with **Model** in **Settings → AI & Models** or in the tools panel. Qube remembers your choice for each server. With **Loaded model**, LM Studio answers with the model it has loaded, as before.
- **External Server:** The **Think** button now works here, too, and a model's thinking appears in a folded block above the reply. The button appears once Qube has seen that the model can think, from **Test connection** or from a reply.
- **External Server:** Qube works with servers inside company networks. It trusts the certificates that your system trusts, and a connection can have its own certificate file, client certificate or proxy. It can also sign in with a token from a command, such as `gcloud auth print-access-token`.
- **External Server:** Azure OpenAI: enter your resource's address, its key and the name of your deployment. This hasn't been tried with a real Azure resource yet.
- **External Server:** **Model for background jobs** lets a smaller model find what Qube remembers from your chats and plan the searches of Deep Research. Your chats and the reports stay with the connection's model.
- **External Server:** **Copy report** copies what somebody who helps you needs to know about a connection. It holds no key and nothing from your chats.
- **First start:** If you have a server that runs models, choose **I use my own server**. Qube then downloads only the search models and opens the connection settings.
- **First start:** The first models can come from a folder instead of the internet. Set `QUBE_MODEL_SOURCE_DIR` to a copy of another computer's **models** folder.
- **Organisations:** Administrators can set up Qube for many computers with one file: the model servers with their sign-in, certificates, and the folder with the first models. New users then need one click to begin. With a **Team** license, they can also restrict which servers and engines may be used, and have Qube keep a record of the requests to model servers, without messages, replies or keys. Qube always tells users what their organisation has set up. The guide is `docs/managed-configuration.md`.
- **Settings:** **Use your system's certificates everywhere** under **Advanced → Network** is for company networks that check encrypted traffic. It covers downloads and web search, too, and is off by default.

### Changed
- **External Server:** **Think** is off until you switch it on, as with the Internal Engine. Models that used to think before every reply now answer at once. Your choice counts for both engines, and for Deep Research's reports.
- **External Server:** Qube fits what it sends to the server's context window. Ollama used to cut long prompts without saying so, and Qube's instructions or the start of a document could be lost. If a server still finds a chat too long, Qube leaves out the oldest messages and asks again.
- **External Server:** When a reply fails, a line in the chat says what happened and what to do, instead of "Sorry, my brain encountered an error." Text that had already arrived is kept. Another line says when a server answers with a different model than the one you chose.
- **External Server:** **External Provider** is now called **Connection**. The tools panel shows the server's name and which of its models answers. **Settings → AI & Models** says whether the server is connected, how large its context window is and, if it can't be reached, why.
- **Voice:** Voice input and spoken replies are off after a first start, and Qube doesn't open the microphone until you use it. Switch them on in the tools panel or in **Settings → Voice & Audio**, which is now the last page. The two voice models, about 900 MB, aren't ticked at the first start any more; Qube offers each one when you first use voice. Existing installations keep voice as it was, and Qube now remembers what you choose instead of switching it on at each start.
- **Privacy:** **What leaves your device** in **Settings → Privacy & data** now also says where the AI model runs, or which server gets your chats.
- **Conversations:** Pasted text stays text. Words such as `@[tool:help]` in it no longer turn into chips. When a message is too long to be used in full, a line under it says how much of it was used.
- **Settings:** Buttons that can't be used at the moment are grey now. They used to look like paler buttons.

### Fixed
- **Privacy:** The application log no longer holds text from your chats, memories, voice input or searches, only how long it was. It used to contain the start of each message, whole questions and, after a failed web request, sometimes a source's API key. Questions you ask with **@help** are still logged.
- **Privacy:** The **LLM debug log** and the **Routing debug log** are off until you switch them on. They were on for everybody and recorded questions, prompts and replies on your computer. If you had never changed the switches, recording stops now. Qube also deletes `title_experiment.jsonl`, in which it kept the first question and reply of each chat.
- **External Server:** Ollama works. Qube didn't name a model, so Ollama refused every message, and after a restart messages went to LM Studio whatever you had chosen. If a server isn't available any more, Qube now says so and sends nothing until you choose another one.
- **External Server:** **Stop** ends a reply at once and keeps the text so far. It could show an error and lose the text, or go on for up to three minutes.
- **External Server:** After a failed reply, the next question in the same chat works again. A server that refuses one of Qube's settings, or a model that accepts no system message, such as Mistral 7B, no longer fails every message, memory and research.
- **External Server:** Models that think before they answer get more room for it, so long thoughts no longer leave a chat, a memory or a research plan without a result. Their thinking no longer ends up in the reply, in what is read aloud or in memories. If a model only shows at the end that it was thinking, the first sentences may still be read aloud.
- **External Server:** Opening another chat no longer freezes the window while the server is busy. Requests to a server on this computer no longer go through your system's proxy, and the model last picked for the Internal Engine no longer changes how messages to a server are laid out.
- **Conversations:** A question that got no answer, for example because the server was away, is no longer answered together with your next one. It still goes along when your next message refers to it, such as "Try again".
- **Conversations:** Qube no longer freezes after a reply that starts with a very long sentence, or with a long stretch of text without a full stop or a line break.
- **Conversations:** A chat that begins with a Deep Research now gets its title. Without the helper model, a chat takes its title from its first question. Both used to stay "New Conversation".
- **Deep research:** A run that began on the Internal Engine no longer sends its sources to an external server when you switch engines while it runs. With an External Server, accents, dashes and non-Latin text in the findings are no longer garbled.
- **Memories:** Qube no longer drops a fact because the model filed it under a category Qube doesn't know, such as "pet" or "health", or because a very small model copied the odd brackets of Qube's own examples. Without the helper model, it no longer marks every memory it reviews as doubtful.
- **Knowledge:** API keys for live sources are now kept. A key typed in **Settings → Knowledge** was lost at once, so sources that need one never worked and the others stayed on their lower anonymous limits. Custom sources that need a key no longer fail while looking it up.
- **Backup & restore:** On Windows, backups now also hold your settings, user profile, notification history, per-model settings, deleted memories and the companion's data. They were left out without a word, and restoring a backup from another computer didn't bring them back.
- **Voice:** When you switch voice on and its model is missing, you see the download's progress, and voice comes on when it is done. Qube used to freeze and then say that the download had failed. The same goes for the models that **Memory enrichment** needs. The Wakeword Test Lab works with voice input off, too.
- **First start:** Qube no longer closes at the end of the first start in a network that leaves its questions about download sizes unanswered, such as behind some company firewalls. The first-start screen no longer comes back at every start when you use a server and chose no models.
- **Quitting:** Qube no longer crashes now and then while it closes. Everything was already saved by then, but the system could report a crash.

### Security
- **Backup & restore:** On Windows, Qube now refuses a manipulated backup that would write files outside its own folders.
- **External Server:** Addresses with `.` or `..` in their path are refused, because they lead elsewhere than they say.

## [1.5.0] - 2026-12-24

**In short:** tell Qube how to answer with **custom instructions**, write **your own skills**, and get answers from the whole of an attached document instead of a few passages. "Remember that …" now saves what you ask, and pasted text keeps its line breaks.

### Added
- **Chat:** **Custom instructions** tell Qube how to answer, such as the language, length, format or tone. They apply to every chat reply, and to the language and tone of deep research findings. Keep up to 50 profiles of 4,000 characters each in **Settings → AI & Models → Custom instructions** and choose one, or **None**. Qube shows what your instructions set and notes where one can't work. They never choose searches or tools, and Qube's rules on sources and accuracy still apply. They stay on your computer, or go with each message to the External Server you configured.
- **Skills:** Write your own skills: an approach for a task you repeat, such as a weekly report or a lesson plan. Keep up to 50 of 1,000 characters each in **Settings → AI & Models → Reasoning skills → Your skills…**, then type @ in a message and pick one. They're used only when you pick them, can't start a search or open files, and are included in backups.

### Changed
- **Attached documents:** Qube now reads a small one whole, up to about 8,000 characters, with every message, as long as the context window has room. For a task on a larger one, such as a summary or a translation, the whole text also goes in when there is room. When there isn't, Qube uses passages from all over the document and tells you what share of it the reply is based on. It used to look up about five matching passages, so "Summarise this" was answered from part of the text. Replies can take longer to start. Questions about a larger document are looked up as before.
- **Skills:** A skill you add with @ now stays in the message box after you send, until you remove it or open another chat. You can also send an attached document with a skill and no message.

### Fixed
- **Chat:** Your messages keep their line breaks and indentation, both for the model and on screen, in older chats too. Qube put every message on one line, so a pasted letter lost its paragraphs, code its indentation and a table its empty cells. In a chat with an attached conversation, the model still gets them on one line.
- **Chat:** With a document attached, "Make this shorter" or "Translate that into Spanish" now works on Qube's last reply instead of the document. To work on the document, name it: "Make the document shorter". English requests only; others work as before.
- **Chat:** Qube now tells the model which document you attached. Some models asked you to paste the text.
- **Memory:** "Remember that …" now saves the fact before the reply, and Qube says so when it can't. With **Enable Memory Enrichment & Reflection** off, as it is by default, Qube said it had made a note but saved nothing. "Don't forget my … is …" and "Remember this: …" work too, and asking for a memory you once deleted brings it back.
- **Memory:** Qube uses the facts you asked it to remember in ordinary chat, when they bear on your question. Its daily clean-up no longer deletes them.
- **Memory:** Asked in a new chat for something about you that it was never told, such as "When is my wedding anniversary?", Qube now tells the model to say it isn't saved. Smaller models can still make up an answer, more so later in a chat.
- **Search:** Mentioning a document or the web is no longer taken as a request to search, and neither are words such as "according to" inside a long pasted text. "How do I make a PDF smaller?" could make Qube say that library search is off and leave out the skills you had picked. In the same way, "note that" in a pasted text is no longer taken as a request to remember something.
- **Library:** With library search on, a clear request such as "What does the lease say about pets?" now always searches your documents. Many were answered without looking. "What do my garden notes say about …?" and "Do my lab files cover …?" now work too.
- **Chat:** A question after a short instruction, such as "Please be brief: what does pip do?", is now a new question instead of a follow-up on the last answer. "Did he win a Nobel Prize?" after a question about a person now refers to that person.
- **Chat:** Numbered lists are no longer cut off at "4." in longer chats, and a reply that keeps repeating the same paragraph is stopped after a few copies. Some small models did that for over three minutes.
- **Chat:** With a context of about 2,000 tokens, Qube no longer forgets the conversation between messages. On small contexts such as 4,096 tokens, more of the conversation and of the search results now fits.
- **Chat:** With gpt-oss, asking for more detail on a short answer now gets a fuller reply in a few short sections.
- **Deep research:** On a small context window, deep research now writes its findings instead of failing with "the model call failed". It leaves out the lowest-ranked sources that don't fit and says how many. When not even one fits, the report names **Context limit** in **Settings → AI & Models**.
- **Scientific evidence:** Answers to health questions carry Qube's "not medical advice" caution more reliably: also with plurals such as "patients", with everyday words such as "heartburn", and when none of the sources found address the question.
- **Local models:** A model too large for the graphics memory no longer crashes Qube at the first message. On a graphics card, Qube puts as many layers on the GPU as fit. On a graphics chip that shares the main memory, it tries a smaller context first and then loads the model on the CPU. A message says so, and your **GPU offload layers** setting isn't changed. This covers Windows and Linux.
- **Local models:** Switching to another model, or changing the context size, right after sending a message can no longer crash Qube.
- **Skills:** When a skill you pick with @ is left out of a reply, Qube now says which one and why, and a skill's text is never cut short. With **Enable compositional reasoning skills** off, a skill you pick no longer brings others along. With three picked, a reply from scientific sources keeps Qube's guidance on citing.
- **Composer:** In the `@` list, Enter now picks what you typed: `@library` attaches **Library** and `@int` attaches **Internet**, each with one Enter. A search for a skill now shows the best matches.
- **App:** Choosing **Exit Qube** or **Restart Qube** and then keeping your unsaved changes now leaves Qube as it was. The tray icon and the desktop companion disappeared, the next exit could restart Qube, and changes in the `settings.json` editor could be lost.
- **Dialogs:** Pressing Enter in a dialog that asks for a name, such as New Folder or Rename Conversation, now confirms it instead of closing it.
- **Help and diagnostics:** **Under the hood** is now found by typing `@diagnostics`, and it shows how much of the conversation and of the search results fit in the context window; those numbers were always empty. The help lists controls of **Settings → General** and **Settings → Knowledge** that were missing.

### Security
- **Dependencies:** `pypdf` is updated to 7.2.0, which fixes CVE-2026-150312. Qube's own code reads PDFs with another library.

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
