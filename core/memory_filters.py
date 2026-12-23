"""
Shared filters for the memory subsystem.

Used by both the extraction path (``workers/enrichment_worker.py``) and the
retrieval path (``workers/llm_worker.py`` / ``mcp/memory_tool.py``) so that
the rules about what counts as a durable user fact are defined in exactly
one place.

Pure functions; no Qt, no LanceDB, no I/O.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Optional

# ============================================================
# Assistant failure / refusal patterns.
#
# These catch the common shapes of assistant messages that should never be
# mined as "facts about the user": apologies, refusals, capability claims,
# "as an AI" disclaimers, stale offline/limitation messages, etc.
#
# Every pattern is case-insensitive and matches on a substring of the
# message content.
# ============================================================
_ASSISTANT_FAILURE_PATTERN_SOURCES: tuple[str, ...] = (
    r"i\s+don'?t\s+have\s+(?:access\s+to|the\s+ability|internet)",
    r"i\s+can(?:'|no)?t\s+(?:access|browse|reach|look\s+up|search|connect)",
    r"i\s+cannot\s+(?:access|browse|reach|look\s+up|search|connect)",
    r"\bas\s+an\s+ai\b",
    r"i'?m\s+not\s+able\s+to",
    r"i\s+am\s+not\s+able\s+to",
    r"\bi\s+don'?t\s+know\b",
    r"\bi\s+do\s+not\s+know\b",
    r"\bi\s+cannot\b",
    r"\bi\s+can'?t\s+help\b",
    r"\bunable\s+to\b",
    r"\bmy\s+training\s+data\b",
    r"\bno\s+internet\b",
    r"\bcan'?t\s+browse\b",
    r"\boffline\b",
    r"sorry,\s+my\s+brain",
    r"connection\s+(?:error|timeout)",
    r"\bpipeline\s+error\b",
)

ASSISTANT_FAILURE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE) for p in _ASSISTANT_FAILURE_PATTERN_SOURCES
)


def is_assistant_failure_message(text: str) -> bool:
    """True when ``text`` looks like an assistant refusal / apology / limitation claim.

    Used both to scrub messages before they reach the extraction LLM and to
    reject candidate facts whose content is essentially an assistant failure
    sentence.
    """
    if not text:
        return False
    s = text.strip()
    if not s:
        return False
    for p in ASSISTANT_FAILURE_PATTERNS:
        if p.search(s):
            return True
    return False


# ============================================================
# Thin-content guard.
#
# Rejects candidate facts that carry essentially no durable information:
# a single bare proper noun, a two-word stub, or a string that is entirely
# made of stopwords / punctuation.
# ============================================================
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "and", "or", "the", "of", "in", "on", "at", "to", "for",
        "with", "by", "is", "was", "were", "be", "been", "being", "are",
        "this", "that", "these", "those", "it", "its", "as", "if", "but",
        "so", "then", "than", "he", "she", "they", "them", "his", "her",
        "their", "we", "our", "you", "your", "i", "me", "my", "mine",
        "not", "no", "yes", "do", "does", "did", "done", "has", "have",
        "had", "just", "only", "also", "too", "from", "about",
    }
)

_TOKEN_SPLIT_RE = re.compile(r"[^\w']+")


def _tokens(text: str) -> list[str]:
    if not text:
        return []
    s = unicodedata.normalize("NFKC", text).strip()
    if not s:
        return []
    raw = _TOKEN_SPLIT_RE.split(s)
    return [t for t in raw if t]


def is_thin_content(content: str) -> bool:
    """True when ``content`` is too low-information to be a useful memory.

    Heuristics:
    - Fewer than 3 word tokens (a bare name is exactly this shape).
    - A single Title-case proper noun regardless of length.
    - Every token is a stopword after lowercasing.
    - Contains no alphabetic character.
    """
    if content is None:
        return True
    s = content.strip()
    if not s:
        return True
    if not re.search(r"[A-Za-z]", s):
        return True

    toks = _tokens(s)
    if not toks:
        return True

    if len(toks) == 1:
        tok = toks[0]
        if tok[:1].isupper():
            return True
        if tok.lower() in _STOPWORDS:
            return True
        return True

    if len(toks) < 3:
        return True

    lowered = [t.lower() for t in toks]
    if all(t in _STOPWORDS for t in lowered):
        return True

    return False


# ============================================================
# Explicit "remember that ..." detector.
#
# Used to allow third-party / knowledge memories only when the user has
# explicitly asked for them. Returns the fact body the user wants stored,
# or ``None`` if no explicit-remember phrase was detected.
#
# The phrase counts where it opens the message, or opens a sentence of a short
# one (user instructions plan, U23). Anywhere else it is usually part of a text
# the user pasted ("Also note that the definition ...") or of a question
# ("I can't remember that film"), and a turn read as a request to remember
# answers nothing and uses no skills.
# ============================================================
EXPLICIT_REMEMBER_SHORT_MESSAGE_CHARS = 300

_REMEMBER_PHRASE = r"""
    (?:please\s+)?
    (?:
        (?:remember|note|memorize|don['’]?t\s+forget)\s+(?:that|this)\s*[:,]?\s+
        # Without "that", only a fact about the user: "don't forget to ..." is an instruction.
      | don['’]?t\s+forget\s+(?=i\s|i['’]|(?:my|our)\s[^.!?]*?(?:\s(?:is|are|was|were)\b|['’]s\s))
      | make\s+(?:a\s+)?note\s*(?:that|:)?\s+
      | keep\s+in\s+mind\s+that\s+
      | store\s+(?:this|that)\s+(?:in\s+memory)?\s*:?\s*
    )
    (?P<body>.+?)
    \s*[.!?]?\s*$
"""
_REMEMBER_OPENS_MESSAGE_RE = re.compile(
    r"""^(?:(?:hi|hey|hello|ok|okay|also|and|qube|thanks|thank\s+you|(?:can|could|would|will)\s+you
        |i\s+want\s+you\s+to|i['’]d\s+like\s+you\s+to|please|just)[\s,!.]+)*"""
    + _REMEMBER_PHRASE,
    re.IGNORECASE | re.VERBOSE,
)
_REMEMBER_OPENS_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+" + _REMEMBER_PHRASE, re.IGNORECASE | re.VERBOSE)
_COMPOSER_TOKEN_RE = re.compile(r"@\[[^\]]*\]")


def detect_explicit_remember(user_text: str) -> Optional[str]:
    """Return the fact body the user explicitly asked to remember, else ``None``.

    Matches patterns like:
        "remember that my sister is called Alice"
        "please note that the project deadline is March"
        "don't forget my wifi password is ..."
        "keep in mind that I prefer dark mode"
        "make a note: I work part-time on Fridays"
        "I moved last week. Remember that my new city is Leeds."
    """
    # The reply is decided on the text as sent (no @ tokens, one line), the memory on the text as saved: read both alike.
    s = " ".join(_COMPOSER_TOKEN_RE.sub(" ", user_text or "").split())
    if not s:
        return None

    m = _REMEMBER_OPENS_MESSAGE_RE.match(s)
    if not m and len(s) <= EXPLICIT_REMEMBER_SHORT_MESSAGE_CHARS:
        m = _REMEMBER_OPENS_SENTENCE_RE.search(s)
    if not m:
        return None

    body = (m.group("body") or "").strip().strip("\"'`")
    if not body:
        return None

    if is_thin_content(body):
        return None

    return body


# ============================================================
# Recall-intent detector.
#
# Phase A uses substring patterns. Phase B layers a semantic centroid on top
# of this in ``mcp/cognitive_router.py`` / ``workers/intent_router.py`` and
# this function becomes the fallback when no embedding vector is available.
# ============================================================
_RECALL_INTENT_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        # Explicit stored-context / personal recall (avoid bare "what is X",
        # "who is X", or "tell me about X" — those are general-knowledge chat).
        r"\bremind\s+me\s+(?:about|of)\b",
        r"\bwhat\s+do\s+(?:i|we|you)\s+know\s+about\b",
        r"\bwhat\s+did\s+(?:we|you)\s+say\s+about\b",
        r"\bsummari[sz]e\s+what\s+you\s+know\s+about\b",
        r"\brefresh\s+my\s+memory\b",
        r"\brecall\s+what\b",
        r"\bdo\s+you\s+remember\b",
        r"\btell\s+me\s+about\s+my\b",
        r"\bwho\s+is\s+my\b",
        r"\bwho\s+was\s+my\b",
        r"\bwhat\s+is\s+my\b",
        r"\banything\s+about\s+my\b",
    )
)


def detect_recall_intent(user_text: str) -> bool:
    """Substring-based detector for personal / stored-context recall queries.

    Used as the cognitive-router substring fallback for ``recall_score`` and
    as one input to ``should_apply_recall_fusion``. Broad general-knowledge
    phrasing ("what is the capital of …", "who is Einstein") is intentionally
    excluded; semantic recall centroids handle ambiguous "tell me about X"
    cases when embeddings are available.
    """
    if not user_text:
        return False
    s = user_text.strip()
    if not s:
        return False
    for p in _RECALL_INTENT_PATTERNS:
        if p.search(s):
            return True
    return False


def should_apply_recall_fusion(
    user_text: str,
    *,
    decision: dict | None = None,
) -> bool:
    """True when the turn should upgrade to HYBRID for memory + document recall.

    Honors the router's chat-centroid margin: when ``recall_active`` is false
    but ``recall_score`` cleared the absolute threshold, the router already
    decided the query is chat-class — do not override with substring fusion.
    """
    if not user_text:
        return False
    s = user_text.strip()
    if not s:
        return False

    if isinstance(decision, dict):
        if decision.get("recall_active"):
            return True
        try:
            recall_score = float(decision.get("recall_score") or 0.0)
            recall_threshold = float(decision.get("recall_threshold") or 0.62)
        except (TypeError, ValueError):
            recall_score = 0.0
            recall_threshold = 0.62
        if recall_score >= recall_threshold and not decision.get("recall_active"):
            return False

    return detect_recall_intent(s)


# ============================================================
# Narrative / recap intent detector (T3.2).
#
# Used by the T3.2 episodic-summaries pass to route narrative questions
# ("what have we been working on?", "recap my session", "where did we
# leave off?") to MEMORY with ``prefer_episode=True`` so the episode
# summary rows outrank the atomic-fact rows in retrieval.
# ============================================================
_NARRATIVE_INTENT_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE) for p in (
        r"\bwhat\s+have\s+(?:we|i)\s+been\b",
        r"\bwhat\s+were\s+we\b",
        r"\bwhat\s+(?:did|were)\s+we\s+(?:talk(?:ing)?|work(?:ing)?|discuss(?:ing)?)\b",
        r"\brecap\b",
        r"\bcatch\s+me\s+up\b",
        r"\bwhere\s+did\s+we\s+leave\s+off\b",
        r"\bwhat'?s\s+the\s+status\b",
        r"\bsummari[sz]e\s+(?:our|my|this|the)\s+(?:chat|conversation|session|discussion|project)\b",
        r"\bwhat\s+have\s+we\s+decided\b",
    )
)


def detect_narrative_intent(user_text: str) -> bool:
    """True when the user is asking a narrative / recap / "what were we
    working on?" style question.

    Used by T3.2 to force the turn onto the MEMORY route and boost
    ``qube_memory::episode::*`` rows over the atomic-fact rows.
    """
    if not user_text:
        return False
    s = user_text.strip()
    if not s:
        return False
    for p in _NARRATIVE_INTENT_PATTERNS:
        if p.search(s):
            return True
    return False


# ============================================================
# Where a request to search can stand (user instructions plan, U23b).
#
# The library and web checks look for words such as "according to", "document"
# or "on the internet". In a pasted text those are part of the text: they made
# the turn a request to search, and with search off the reply left out the
# skills the user asked for. People put their own words before or after what
# they paste, so a long message is read only there.
# ============================================================
SEARCH_REQUEST_SHORT_MESSAGE_CHARS = 300
_SEARCH_REQUEST_EDGE_MIN_CHARS = 25  # "Hi Qube!" or "Thanks." doesn't hide the sentence next to it.
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?:])\s+|\n+")


def _edge_sentences(sentences: list[str]) -> int:
    """How many sentences from the front make up the edge."""
    chars = 0
    for count, sentence in enumerate(sentences, start=1):
        chars += len(sentence)
        if chars >= _SEARCH_REQUEST_EDGE_MIN_CHARS:
            return count
    return len(sentences)


def search_request_text(user_text: str) -> str:
    """The part of a message that can ask Qube to search: all of a short one, the first and last sentence of a long one."""
    s = (user_text or "").strip()
    limit = SEARCH_REQUEST_SHORT_MESSAGE_CHARS
    if len(s) <= limit:
        return s
    sentences = [part for part in _SENTENCE_BREAK_RE.split(s) if part]
    first = " ".join(sentences[: _edge_sentences(sentences)])
    last = " ".join(sentences[len(sentences) - _edge_sentences(sentences[::-1]) :])
    return f"{first[:limit]}\n{last[-limit:]}"


# ============================================================
# Explicit file-search intent detector.
#
# Catches "look into my files", "check my documents", "is there a mention
# of X in my notes", etc. These are unambiguous RAG requests — the user
# literally points the assistant at the local document library. When one
# of these patterns fires we want to route straight to RAG and *skip*
# memory retrieval, otherwise unrelated memories (e.g. a "my mom's name
# is Cornelia" memory when the query is about a document's "Dr. Evelyn")
# pollute the LLM's context and cause the model to either cite the wrong
# source or collapse into a bare citation token.
# ============================================================
_FILE_SEARCH_INTENT_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        # Explicit "look / peek / dig into my files" family.
        r"\b(?:look|peek|dig|go)\s+(?:in|into|inside|through|through\s+all)\s+(?:my|the)\s+(?:files?|documents?|docs?|notes?|library|folder|folders|directory|knowledge\s*base|kb)\b",
        # Explicit "check / search my files" family.
        r"\b(?:check|search|scan|browse|read|review|find\s+(?:in|something\s+in))\s+(?:in\s+|through\s+|inside\s+)?(?:my|the)\s+(?:files?|documents?|docs?|notes?|library|folder|folders|directory|knowledge\s*base|kb)\b",
        # "in my files / documents / notes" used as a locus.
        r"\bin\s+(?:my|the)\s+(?:files?|documents?|docs?|notes?|library|knowledge\s*base|kb)\b",
        # "is there a / any mention|reference|note of X in ..."
        r"\bis\s+there\s+(?:a|any)\s+(?:mention|reference|note|record|entry)\s+(?:of|about|for)\b",
        # "does (it|this|my file|my document|my notes) (say|mention|contain|talk about)"
        r"\bdoes\s+(?:it|this|that|my\s+(?:file|document|notes?|docs?|library))\s+(?:say|mention|contain|talk\s+about|reference)\b",
        # "according to my files / documents / notes"
        r"\baccording\s+to\s+(?:my|the)\s+(?:files?|documents?|docs?|notes?|library|knowledge\s*base|kb)\b",
        # "from my files / documents / notes / library"
        r"\bfrom\s+(?:my|the)\s+(?:files?|documents?|docs?|notes?|library|knowledge\s*base|kb)\b",
        # "pull up / open the document ..."
        r"\b(?:pull\s+up|open|show\s+me)\s+(?:my|the)\s+(?:files?|documents?|docs?|notes?|library|folder)\b",
        # "what do my (files|documents|notes) say about X"
        r"\bwhat\s+do\s+my\s+(?:files?|documents?|docs?|notes?|library)\s+(?:say|contain|mention)\b",
        # Plan S66 (C, D155): up to two words before the noun, "Do my lab files cover …?",
        # and so "What do my garden notes say about …?".
        r"\bdo(?:es)?\s+my\s+(?:[a-z][\w'-]*\s+){0,2}(?:files?|documents?|docs?|notes?|library)\s+"
        r"(?:say|mention|contain|talk\s+about|reference|cover|include)\b",
    )
)


def detect_file_search_intent(user_text: str) -> bool:
    """True when the user is explicitly asking Qube to search the local library.

    This detector is used by ``workers/llm_worker.py`` to force an RAG-only
    route that bypasses the cognitive router's semantic recall centroid —
    otherwise queries like "look into my files and tell me if there is a
    mention of <person>" are misclassified as recall/HYBRID and pull
    unrelated memories into the prompt.
    """
    s = search_request_text(user_text)
    if not s:
        return False
    for p in _FILE_SEARCH_INTENT_PATTERNS:
        if p.search(s):
            return True
    return False


# ============================================================
# System-prompt suffix that disciplines the LLM's use of memory sources
# on MEMORY / HYBRID / RAG routes.
# ============================================================
RECALL_FUSION_SYSTEM_SUFFIX: str = (
    " Memory entries describe the user's own preferences, identity, projects, "
    "and things the user explicitly asked you to remember. "
    "If a memory entry consists only of a name or a very short phrase, do NOT "
    "answer the user's question from that entry alone — consult the numbered "
    "document sources for details and cite those instead. "
    "Ignore any memory entry that claims a system limitation "
    "(for example that you have no internet access, that you cannot browse, "
    "or that you are offline); such entries are stale and must not shape "
    "your behavior."
)


# ============================================================
# System-prompt suffix appended when ``detect_file_search_intent`` fires.
# Discourages the model from injecting memory-derived facts into an
# answer that the user explicitly scoped to document search.
# ============================================================
CONVERSATION_REF_SYSTEM_SUFFIX: str = (
    " The user attached a DIFFERENT prior chat (see REFERENCED CONVERSATION below). "
    "Ignore every other topic that might appear elsewhere in this request. "
    "Answer ONLY from that transcript — not from general knowledge, not from "
    "unrelated examples, and not from other conversations. "
    "Do NOT use bracket citations like [1] or [W]. "
    "If the transcript does not contain the answer, say so in one sentence."
)


# The last sentence of the two rules below. It is about style, so it has its own
# tag in the prompt (user instructions plan, UD26).
NATURAL_PROSE_PART: str = " Always answer with natural prose."

FILE_SEARCH_RULE_PART: str = (
    " The user has explicitly asked you to search their local files / "
    "documents / notes. Answer ONLY from the numbered document sources "
    "below. If none of the document sources contain the requested "
    "information, say so plainly in one sentence. Do NOT bring in facts "
    "from long-term memory (user preferences, names, or unrelated stored "
    "memories) on this turn, even if memory entries happen to be "
    "available."
)

FILE_SEARCH_SYSTEM_SUFFIX: str = FILE_SEARCH_RULE_PART + NATURAL_PROSE_PART


# ============================================================
# Citation-discipline suffix. Prevents the degenerate failure mode where
# a small LLM emits *only* a bare citation token (e.g. "[2]") as the
# entire reply when two conflicting sources are in context.
# ============================================================
CITATION_DISCIPLINE_SUFFIX: str = (
    " NEVER reply with only a bracket citation token like [1], [2], or [W]. "
    "A citation annotates a sentence — it is never the whole answer. "
    "Cite a source only for claims that source directly supports; do not "
    "force a citation onto unrelated sentences. "
    "Always write a full natural-language reply that answers the user's "
    "question in your own words; place citations at the end of the "
    "sentences they support. "
    "If the retrieved sources do not address the user's question, say so "
    "clearly in the first sentence without bracket citations, then answer "
    "from general knowledge only if you label that part as general knowledge."
)


# ============================================================
# Grounded-answer / anti-confabulation suffix.
# ------------------------------------------------------------
# Applied on every retrieval-bearing route (RAG / HYBRID / MEMORY / WEB).
# Forbids the small-LLM failure mode where the model, faced with a source
# that is *about the wrong entity*, confabulates a plausible answer by
# inventing a last name or qualifier ("Dr. Evelyn" -> "Dr. Evelyn Vogel")
# and cites the unrelated source anyway.
# ============================================================
GROUNDED_ANSWER_SYSTEM_SUFFIX: str = (
    " Strict grounding rules: "
    "(1) Do NOT invent or extend names — if a source mentions 'Evelyn' "
    "and the user asks about 'Dr. Evelyn', do not add a last name, "
    "affiliation, or qualifier that is not literally in the source. "
    "(2) Do NOT merge or connect entities from different sources into a "
    "single claim unless the sources themselves make that connection. "
    "(3) A source is only evidence for what it literally states — if a "
    "source talks about Entity A and the user asks about Entity B, that "
    "source is NOT evidence about Entity B, even if they share a role "
    "or a first name. Treat it as not-relevant. "
    "(4) If after this check no source actually answers the user's "
    "question, say plainly in one sentence that you don't have that "
    "information — never fabricate a plausible-sounding answer."
)


# ============================================================
# No-sources suffix.
# ------------------------------------------------------------
# Appended when the retrieval layer returned zero useful sources on a
# turn that the router thought should retrieve. This is the contract the
# user relied on previously: "if no matching file, just say so." With an
# active retrieval system prompt but no sources, a small LLM otherwise
# tends to fabricate.
# ============================================================
NO_SOURCES_SYSTEM_SUFFIX: str = (
    " IMPORTANT: retrieval ran for this turn but found no relevant "
    "sources in the user's local files or long-term memory. Answer "
    "plainly in one or two sentences that you couldn't find anything "
    "matching the user's question in their files or memory. Do NOT "
    "emit any bracket citation tokens such as [1], [2], or [W]. Do NOT "
    "invent names, dates, affiliations, or other details."
)

# U26c: only on a chat's first message. In later ones, models then deny what the user said earlier in the chat.
FIRST_MESSAGE_NOT_SAVED_SUFFIX: str = (
    " If the user asks for a fact about themselves that you haven't been given, say you don't have it saved. "
    "Never guess it."
)

CHAT_FOLLOW_UP_NO_SOURCES_SUFFIX: str = (
    " This is a follow-up in plain chat — no retrieved sources are attached "
    "to this turn. Do NOT use bracket citation tokens like [1], [2], or [W]. "
    "Answer only the user's latest question; do not repeat or recap prior "
    "assistant answers unless the user explicitly asks for a summary."
)

WEB_CAPABILITY_DISABLED_SUFFIX: str = (
    " IMPORTANT: the user asked for live or real-time information, but "
    "internet search is turned off in Qube, so no search ran this turn. "
    "In two or three short sentences, say you can't check live data because "
    "internet search is off, and tell the user how to turn it on in Qube: "
    "switch on Hybrid Internet Mode in the tools panel on the right (or in "
    "Settings → Privacy & data) so Qube searches the web when a question "
    "needs it, or turn on the Web button above the message box to search the "
    "web for every message in this chat; then they can ask again. Do NOT tell "
    "the user to use a browser, an app, or a website instead, and do NOT name "
    "outside services or sites to check. Do NOT invent current weather, news, "
    "prices, or other live facts. Do NOT emit bracket citation tokens such as [W]. "
    "You may still answer from general knowledge when the request does not "
    "require live data, without claiming you searched the web. "
    "Do NOT re-announce unrelated stored preferences."
)

EVIDENCE_CONFLICT_SYNTHESIS_SUFFIX: str = (
    " IMPORTANT: retrieved sources disagree on basic facts or event state "
    "(for example, one source describes a future or scheduled event while "
    "another states a completed outcome). Do NOT merge incompatible claims "
    "in one answer. Prefer sources that directly answer the user's question "
    "with a definitive outcome; omit scheduling or preview language that "
    "contradicts that outcome. If uncertainty remains, say briefly that "
    "sources conflict."
)

EVIDENCE_LOW_RELIABILITY_SYNTHESIS_SUFFIX: str = (
    " IMPORTANT: retrieved evidence for this turn is limited or shallow "
    "(snippet-only previews). Answer from the strongest directly relevant "
    "source; avoid combining peripheral details that may be stale or refer "
    "to a different event phase."
)

EXPLICIT_WEB_EMPTY_SUFFIX: str = (
    " IMPORTANT: the user explicitly asked for an online/web search, but "
    "no usable web results were returned this turn. Your first sentence MUST "
    "briefly state that the live web search did not return usable results "
    "right now. Do NOT claim you lack internet access, cannot browse, or are "
    "an offline-only assistant. Do NOT emit bracket citation tokens such as "
    "[W]. If you continue with general knowledge, label it clearly as general "
    "knowledge in the opening sentence or the next sentence."
)

COMPOSER_WEB_EMPTY_SUFFIX: str = (
    " IMPORTANT: the user pinned a web, fetch, recipe, or source-profile tool "
    "for this turn, but no usable web results were returned. Your first "
    "sentence MUST state that the requested web search did not return usable "
    "results right now. Do NOT claim you lack internet access or cannot browse. "
    "Do NOT emit bracket citation tokens such as [W]. Do NOT invent page "
    "content, recipe steps, or cited facts. You may offer brief general "
    "knowledge only if clearly labeled as such."
)

# Plan S4: the search ran and returned sources, but the relevance gate kept none.
RETRIEVAL_INSUFFICIENT_SUFFIX: str = (
    " IMPORTANT: a search ran and found sources for this question, but none of "
    "them actually address it, so no sources are provided. Your first sentence "
    "MUST say that the sources found did not address the question. Do NOT say "
    "the search failed, returned nothing, or that you lack internet access. "
    "Do NOT emit bracket citation tokens such as [1], [2], or [W]. You may then "
    "answer from general knowledge, labelled clearly as general knowledge and "
    "not as findings from the sources."
)

# Plan S35 (D57): the library gate found passages in the user's documents but
# kept none. Distinct from the web wording: the documents were searched, not
# the web, and nothing failed.
LIBRARY_INSUFFICIENT_SUFFIX: str = (
    " IMPORTANT: Qube searched the user's documents for this question and found "
    "passages, but none of them address it, so no document sources are provided. "
    "Your first sentence MUST say that their documents don't cover this (for "
    "example: \"Your documents don't cover this.\"). Do NOT say the search failed, "
    "that you cannot access their files, or that you searched the web. Do NOT emit "
    "bracket citation tokens such as [1], [2], or [W]. You may then answer from "
    "general knowledge, labelled clearly as general knowledge and not as something "
    "from their documents."
)

# V85: an @library search that returned nothing at all (no candidate, or no
# reranker and nothing kept). D57's line, without the claim that passages
# were found. The web was not searched, so nothing may say it was.
LIBRARY_EMPTY_SUFFIX: str = (
    " IMPORTANT: Qube searched the user's documents for this question and found "
    "nothing that addresses it, so no document sources are provided. Your first "
    "sentence MUST say that their documents don't cover this (for example: "
    "\"Your documents don't cover this.\"). Do NOT say the search failed, that you "
    "cannot access their files, or that you searched the web. Do NOT emit bracket "
    "citation tokens such as [1], [2], or [W]. You may then answer from general "
    "knowledge, labelled clearly as general knowledge and not as something from "
    "their documents."
)

# A document attached to the message has no indexed text in the Library (its
# rows are gone, or could not be read). Before this line, the Library preview's
# "Document contents not found in vector store." reached the model as SOURCE 1,
# and it described the document from its file name.
ATTACHED_DOCUMENT_MISSING_SUFFIX: str = (
    " IMPORTANT: the user attached a document to this message, but Qube could not "
    "read its text from their Library, so none of it is provided. Your first "
    "sentence MUST say that you couldn't read the attached document. Then suggest "
    "removing it from their Library and adding it again. Do NOT describe, "
    "summarize or guess what the document contains, not even from its file name. "
    "Do NOT emit bracket citation tokens such as [1], [2], or [W]."
)

# Plan S35 (D57): the memory-recall gate found saved memories but kept none.
MEMORY_INSUFFICIENT_SUFFIX: str = (
    " IMPORTANT: Qube searched the user's saved memories for this question and "
    "found entries, but none of them answer it, so no memory sources are provided. "
    "Your first sentence MUST say that you don't have that saved (for example: "
    "\"I don't have that saved.\"). Do NOT guess or invent personal details. Do NOT "
    "say the search failed. Do NOT emit bracket citation tokens such as [1], [2], "
    "or [W]."
)

# Plan S35 (D57): both gates ran on a hybrid turn and kept nothing.
LIBRARY_AND_MEMORY_INSUFFICIENT_SUFFIX: str = (
    " IMPORTANT: Qube searched the user's documents and saved memories for this "
    "question and found entries, but none of them address it, so no sources are "
    "provided. Your first sentence MUST say that you don't have that saved and "
    "their documents don't cover it (for example: \"I don't have that saved, and "
    "your documents don't cover it.\"). Do NOT say the search failed, that you "
    "cannot access their files, or that you searched the web. Do NOT guess or "
    "invent personal details. Do NOT emit bracket citation tokens such as [1], [2], "
    "or [W]. You may then answer from general knowledge, labelled clearly as "
    "general knowledge and not as something from their documents or memories."
)

# Plan S4: one-line note prepended to the evidence pack on a ``partial`` turn.
RETRIEVAL_PARTIAL_NOTE: str = (
    "[Evidence note: these sources only partly address the question. Cite them "
    "only for what they actually support, and say plainly what they do not cover.]"
)

# Plan S7 (R9): the question asks for current information.
RETRIEVAL_RECENCY_NOTE: str = (
    "[Evidence note: this question asks for current information. When you state "
    "a figure or fact from a source, say how recent that source is (its date is "
    "shown next to it when known). If a source's date is unknown, say so rather "
    "than presenting it as current.]"
)
RETRIEVAL_STALE_NOTE: str = (
    "[Evidence note: this question asks for current information, but none of "
    "these sources is dated recently enough to confirm it. Give the date of the "
    "source you rely on and say plainly that newer information may exist.]"
)


def retrieval_coverage_note(sufficiency: str, sources: list | tuple) -> str:
    """Plan S10 (R5): one plain-language line on how well the sources cover the question.

    Counts only sources the relevance gate scored (``directly_relevant`` set by
    the cross-encoder "strong" threshold); memory and library rows are not
    counted. Returns "" when the gate did not run or the turn has no scored
    sources, so unscored turns keep the pre-S10 pack.
    """
    state = str(sufficiency or "").strip().lower()
    if state not in ("sufficient", "partial"):
        return ""
    scored = [
        s for s in (sources or ()) if isinstance(s, dict) and "directly_relevant" in s
    ]
    if not scored:
        return ""
    strong = sum(1 for s in scored if s.get("directly_relevant"))
    total = len(scored)
    noun = "search result" if total == 1 else "search results"
    verb = "addresses" if strong == 1 else "address"
    return (
        f"[Coverage: {state} — {strong} of {total} {noun} directly {verb} "
        "the question.]"
    )


def prefix_evidence_notes(
    body: str,
    *,
    partial: bool,
    bundle_warnings: tuple[str, ...] | list[str] = (),
    coverage_note: str = "",
) -> str:
    """Prepend the evidence notes for a gated retrieval body (S4 partial, S7 recency, S10 coverage).

    Order in the prompt: coverage line, recency note, partial note, then the
    sources. An empty ``body`` (no sources) gets no notes.
    """
    if not (body or "").strip():
        return body
    notes: list[str] = []
    if (coverage_note or "").strip():
        notes.append(coverage_note.strip())
    warnings = tuple(bundle_warnings or ())
    if "recency_requested" in warnings:
        notes.append(RETRIEVAL_STALE_NOTE if "stale_sources" in warnings else RETRIEVAL_RECENCY_NOTE)
    if partial:
        notes.append(RETRIEVAL_PARTIAL_NOTE)
    if not notes:
        return body
    return "\n\n".join([*notes, body])

CHAT_FOLLOW_UP_WEB_EMPTY_SUFFIX: str = (
    " IMPORTANT: the prior turn attempted a web search but returned no usable "
    "results. The user may be continuing that topic. Do NOT claim you lack "
    "internet access, cannot browse, or that only the user's device has "
    "internet. Do NOT contradict the fact that Qube attempted web search on "
    "the prior turn. Do NOT emit bracket citation tokens such as [W]. Answer "
    "the follow-up directly; if you use general knowledge, note that live web "
    "results are still unavailable."
)

SCIENTIFIC_MEDICAL_DISCLAIMER_SUFFIX: str = (
    " IMPORTANT: retrieved scientific abstracts are for informational "
    "summarization only — not medical advice. Do not diagnose, prescribe, "
    "or recommend treatment changes. Encourage consulting a qualified "
    "clinician for personal health decisions."
)

FINANCIAL_DISCLAIMER_SUFFIX: str = (
    " IMPORTANT: retrieved SEC filings and financial metadata are for "
    "informational summarization only — not financial, investment, or "
    "tax advice. Do not recommend buying or selling securities based "
    "solely on these sources. Encourage consulting a qualified financial "
    "professional for personal investment decisions."
)

LEGAL_DISCLAIMER_SUFFIX: str = (
    " IMPORTANT: retrieved case law and court opinions are for "
    "informational summarization only — not legal advice. Do not "
    "recommend specific legal actions or predict case outcomes. "
    "Encourage consulting a qualified attorney for personal legal matters."
)

LEGAL_SOURCES_EMPTY_SUFFIX: str = (
    " IMPORTANT: the user explicitly used @legal but no case law sources "
    "were retrieved (preferred legal sources may be disabled in Settings). "
    "In one or two sentences, say you could not retrieve case law for this "
    "question. Do NOT answer from general model knowledge about cases, "
    "holdings, citations, or legal rules. Do NOT emit bracket citation "
    "tokens such as [1], [2], or [W]."
)

FINANCE_SOURCES_EMPTY_SUFFIX: str = (
    " IMPORTANT: the user explicitly used @finance but no SEC or finance "
    "sources were retrieved (preferred finance sources may be disabled in "
    "Settings). In one or two sentences, say you could not retrieve filings "
    "or finance data for this question. Do NOT answer from general model "
    "knowledge about filings, tickers, or financial facts. Do NOT emit "
    "bracket citation tokens such as [1], [2], or [W]."
)

HELP_ATTACHED_SYSTEM_SUFFIX: str = (
    " IMPORTANT: the user attached @[tool:help]. Answer using ONLY the "
    "retrieved Qube built-in documentation below — not the user's Main "
    "library uploads. Prefer exact Settings navigation paths and canonical "
    "wording when provided. When pointing to a Settings section, append a "
    "single action line on its own line, e.g. "
    '[action:open_settings_section settings_section=ai.models label="Open AI & Models settings"]. '
    "Cite numbered sources with [1], [2], etc."
)

HELP_SOURCES_EMPTY_SUFFIX: str = (
    " IMPORTANT: @[tool:help] was attached but no matching help documentation "
    "was retrieved. In one or two sentences, say the help docs did not match "
    "this question. Suggest opening Settings → Help → Open Qube documentation "
    "or rephrasing the question. Do NOT answer from user library content or "
    "invent settings paths. Do NOT emit bracket citation tokens such as [1] "
    "or [2]."
)

RAG_CAPABILITY_DISABLED_SUFFIX: str = (
    " IMPORTANT: the user asked about their local files or Knowledge Base, "
    "but library search is turned off in Qube settings. In one or two "
    "sentences, say you cannot search their documents right now because "
    "the Local Knowledge Base is disabled. Do NOT claim you searched their "
    "files or that nothing matched. Do NOT emit bracket citation tokens "
    "such as [1] or [2] for document sources you do not have. If numbered "
    "long-term memory sources are provided below, you may use those; "
    "otherwise answer plainly without inventing document details. "
    "Do NOT re-announce unrelated stored preferences."
)

STRICT_ISOLATION_RULE_PART: str = (
    " Strict Isolation Mode: answer ONLY from numbered document sources "
    "in the retrieved context below. Do NOT use general model knowledge "
    "or unrelated long-term memory entries to fill gaps. If none of the "
    "document sources contain the requested information, say so plainly "
    "in one sentence and stop."
)

STRICT_ISOLATION_SYSTEM_SUFFIX: str = STRICT_ISOLATION_RULE_PART + NATURAL_PROSE_PART

# Document/library substring signals aligned with cognitive-router RAG lane
# triggers (subset — avoid import cycles with ``cognitive_router``).
_ROUTER_RAG_SUBSTRING_TRIGGERS: tuple[str, ...] = (
    "pdf",
    "document",
    "documents",
    "according to",
    "based on my",
    "in my files",
    "in my library",
    "in my notes",
    "knowledge base",
    "my library",
    "my files",
    "my documents",
    "local file",
    "uploaded",
    "citation",
    "source says",
    "manual says",
    "spec says",
    "readme",
)


def library_lane_allowed(
    *,
    mcp_rag_enabled: bool,
    force_rag_via_trigger: bool = False,
    scoped_library_active: bool = False,
) -> bool:
    """True when the library/RAG leg may run this turn (master switch or bypass)."""
    return bool(mcp_rag_enabled or force_rag_via_trigger or scoped_library_active)


def _router_substring_implies_library_intent(query: str, decision: dict) -> bool:
    """Router substring RAG score > 0 with document-ish tokens in the query."""
    from core.rag_trigger_routing import is_operational_library_prompt

    lower = search_request_text(query).lower()
    if not lower or is_operational_library_prompt(lower):
        return False
    source = str(decision.get("rag_score_source") or "").lower()
    try:
        score = float(decision.get("rag_score_final") or 0.0)
    except (TypeError, ValueError):
        score = 0.0
    if source != "substring" or score <= 0.0:
        return False
    return any(t in lower for t in _ROUTER_RAG_SUBSTRING_TRIGGERS)


def _router_embedding_implies_library_intent(decision: dict) -> bool:
    """Router telemetry: embedding lane won RAG (retrieval utility, not user intent)."""
    top = str(decision.get("top_intent") or "").lower()
    if top not in ("rag", "hybrid"):
        return False
    source = str(decision.get("top_intent_source") or "").lower()
    if source != "embedding":
        return False
    try:
        score = float(decision.get("top_score") or 0.0)
    except (TypeError, ValueError):
        score = 0.0
    return score >= 0.30


def query_has_lexical_library_signal(query: str) -> bool:
    """True when the query text itself names documents/files/library (lexical only)."""
    from core.rag_trigger_routing import is_operational_library_prompt

    lower = search_request_text(query).lower()
    if not lower or is_operational_library_prompt(lower):
        return False
    return any(t in lower for t in _ROUTER_RAG_SUBSTRING_TRIGGERS)


def query_explicitly_requests_library_search(
    query: str,
    *,
    decision: dict | None = None,
) -> bool:
    """True when the user explicitly scoped the turn to local documents/library.

    Uses file-search regexes, document-ish tokens in the query text, and
    router substring RAG confirmation — but **not** embedding scores or
    ``recall_fusion`` routing metadata (those belong to retrieval routing only).
    """
    from core.rag_trigger_routing import is_operational_library_prompt

    q = (query or "").strip()
    if not q:
        return False
    if is_operational_library_prompt(search_request_text(q).lower()):
        return False
    if detect_file_search_intent(q):
        return True
    if query_has_lexical_library_signal(q):
        return True
    if isinstance(decision, dict) and _router_substring_implies_library_intent(q, decision):
        return True
    return False


def query_implies_library_intent(
    query: str,
    *,
    decision: dict | None = None,
) -> bool:
    """Alias for :func:`query_explicitly_requests_library_search` (messaging / UX gates).

    Previously also accepted router embedding and ``recall_fusion`` signals;
    those paths were removed so KB-disabled messaging tracks explicit user
    intent rather than retrieval utility.
    """
    return query_explicitly_requests_library_search(query, decision=decision)


# Short corrective / continuation phrasing on a prior plain-chat turn.
_CONTINUATION_CORRECTION_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.I)
    for p in (
        r"\bactually\b",
        r"\bit'?s not\b",
        r"\bthat'?s not\b",
        r"\bnot quite\b",
        r"\bi meant\b",
        r"\bwhat i meant\b",
        r"\bcorrection\b",
        r"\bto clarify\b",
    )
)


def is_conversational_continuation_turn(
    query: str,
    *,
    follow_up_active: bool,
    prior_execution_route: str | None,
    has_chat_history: bool,
    short_token_max: int = 20,
) -> bool:
    """True when the turn likely continues a prior plain-chat exchange."""
    if not has_chat_history:
        return False
    prior = str(prior_execution_route or "NONE").upper()
    if prior not in ("NONE", ""):
        return False
    if follow_up_active:
        return True
    q = (query or "").strip()
    if not q:
        return False
    if any(p.search(q) for p in _CONTINUATION_CORRECTION_PATTERNS):
        return True
    return len(q.split()) <= short_token_max


def should_downgrade_embedding_rag_on_continuation(
    query: str,
    *,
    decision: dict | None,
    execution_route: str,
    prior_execution_route: str | None,
    follow_up_active: bool,
    has_chat_history: bool,
    scoped_library_active: bool = False,
) -> bool:
    """Downgrade embedding-only RAG/HYBRID picks on short plain-chat continuations."""
    if scoped_library_active:
        return False
    if query_explicitly_requests_library_search(
        query, decision=decision if isinstance(decision, dict) else None
    ):
        return False
    route = str(execution_route or "").upper()
    if route not in ("RAG", "HYBRID"):
        return False
    if not isinstance(decision, dict):
        return False
    if decision.get("recall_fusion") or decision.get("recall_active"):
        return False
    if route == "HYBRID" and not _router_embedding_implies_library_intent(decision):
        rag_source = str(decision.get("rag_score_source") or "").lower()
        if rag_source != "embedding":
            return False
    elif route == "RAG":
        rag_source = str(decision.get("rag_score_source") or "").lower()
        top_intent = str(decision.get("top_intent") or "").lower()
        top_source = str(decision.get("top_intent_source") or "").lower()
        embedding_rag = rag_source == "embedding" or (
            top_intent == "rag" and top_source == "embedding"
        )
        if not embedding_rag:
            return False
    if not is_conversational_continuation_turn(
        query,
        follow_up_active=follow_up_active,
        prior_execution_route=prior_execution_route,
        has_chat_history=has_chat_history,
    ):
        return False
    return True


SHORT_VAGUE_RETRIEVAL_MAX_TOKENS = 2
SHORT_VAGUE_RETRIEVAL_MARGIN_OVER_CHAT = 0.05


def _embedding_lane_beats_chat(
    decision: dict,
    lane: str,
    *,
    margin_over_chat: float = SHORT_VAGUE_RETRIEVAL_MARGIN_OVER_CHAT,
) -> bool:
    """True when a lane's substring signal fired or embedding beats chat by margin."""
    source = str(decision.get(f"{lane}_score_source") or "").lower()
    if source == "substring":
        return True
    try:
        lane_score = float(decision.get(f"{lane}_score_final") or 0.0)
    except (TypeError, ValueError):
        lane_score = 0.0
    try:
        chat_score = float(decision.get("chat_score") or 0.0)
    except (TypeError, ValueError):
        chat_score = 0.0
    return (lane_score - chat_score) >= margin_over_chat


def should_downgrade_short_vague_retrieval_on_first_turn(
    query: str,
    *,
    decision: dict | None,
    execution_route: str,
    has_chat_history: bool,
    scoped_library_active: bool = False,
    short_token_max: int = SHORT_VAGUE_RETRIEVAL_MAX_TOKENS,
    margin_over_chat: float = SHORT_VAGUE_RETRIEVAL_MARGIN_OVER_CHAT,
) -> bool:
    """Downgrade embedding-only retrieval on ultra-short first-turn queries."""
    if scoped_library_active:
        return False
    if has_chat_history:
        return False
    if query_explicitly_requests_library_search(
        query, decision=decision if isinstance(decision, dict) else None
    ):
        return False
    route = str(execution_route or "").upper()
    if route not in ("RAG", "MEMORY", "HYBRID"):
        return False
    if not isinstance(decision, dict):
        return False
    if decision.get("recall_fusion") or decision.get("recall_active"):
        return False

    q = (query or "").strip()
    if not q or len(q.split()) > short_token_max:
        return False

    memory_substring = str(decision.get("memory_score_source") or "").lower() == "substring"
    rag_substring = str(decision.get("rag_score_source") or "").lower() == "substring"
    if memory_substring or rag_substring:
        return False

    memory_ok = _embedding_lane_beats_chat(
        decision, "memory", margin_over_chat=margin_over_chat
    )
    rag_ok = _embedding_lane_beats_chat(
        decision, "rag", margin_over_chat=margin_over_chat
    )

    if route == "MEMORY":
        return not memory_ok
    if route == "RAG":
        return not rag_ok
    return not (memory_ok or rag_ok)


_HARD_EXPLICIT_WEB_TRIGGERS: tuple[str, ...] = (
    "look online",
    "search online",
    "search the web",
    "search on the web",
    "search on the internet",
    "search the internet",
    "find on the internet",
    "find online",
    "google",
    "check online",
    "web search",
    "on the internet",
    "on the web",
    "from the internet",
    "from the web",
    "browse the web",
    "browse the internet",
)

# Router substring tokens that must not alone imply live-web intent (see
# ``mcp.cognitive_router._WEB_TRIGGERS`` — duplicated here to avoid import
# cycles with ``cognitive_router``).
_TEMPORAL_WEB_SUBSTRINGS: frozenset[str] = frozenset(
    {"today", "latest", "current", "right now"}
)

# Topic-agnostic: "<verb> … online", "online … <verb>", or "online for …".
_EXPLICIT_WEB_VERB_ONLINE = re.compile(
    r"(?:"
    r"\b(?:search|look|find|check|get|browse|google)\b.{0,48}\bonline\b|"
    r"\bonline\b.{0,48}\b(?:search|look|find|check|get|browse|google)\b|"
    r"\bonline\s+for\b"
    r")",
    re.I,
)

# Live-world retrieval patterns (not explicit web commands).
_LIVE_WEATHER_RE = re.compile(
    r"\b(?:"
    r"today'?s?\s+weather|weather\s+(?:in|for|today|forecast|this)|"
    r"(?:latest|current)\s+weather(?:\s+forecast)?|"
    r"what(?:'s|\s+is)\s+(?:the\s+)?weather|"
    r"how(?:'s|\s+is)\s+(?:the\s+)?weather"
    r")\b",
    re.I,
)
_LIVE_NEWS_RE = re.compile(
    r"\b(?:"
    r"(?:recent|latest|current)\s+news|news\s+about|trending\s+on|"
    r"what(?:'s|\s+is)\s+trending"
    r")\b",
    re.I,
)
_LIVE_DATA_TOPIC_RES: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.I)
    for p in (
        r"\bwho\s+won\b",
        r"\blive\s+score\b",
        r"\bexchange\s+rate\b",
        r"\bair\s+quality\b",
        r"\bwhat\s+is\s+happening\b.*\b(?:market|stock)\b",
        r"\bhappening\b.*\b(?:market|stock)\b",
        r"\bstock\s+market\b.*\bright\s+now\b",
    )
)
_LIVE_NARRATIVE_BLOCK_RE = re.compile(
    r"\b(?:"
    r"i\s+read\s+the\s+news|"
    r"(?:was|were)\s+(?:lovely|nice|great|bad|cold|hot|warm|awful|fine|good|perfect)"
    r")\b",
    re.I,
)
_ROUTER_WEB_SUBSTRING_TRIGGERS: tuple[str, ...] = (
    "look online",
    "search the web",
    "find on the internet",
    "google",
    "check online",
    "web search",
    "news",
    "current",
    "latest",
    "today",
    "right now",
    "happening",
    "weather",
)


def detect_hard_explicit_web_request(query: str) -> bool:
    """True when the user explicitly instructed the assistant to use the internet."""
    q = search_request_text(query).lower()
    if not q:
        return False
    if any(t in q for t in _HARD_EXPLICIT_WEB_TRIGGERS):
        return True
    return bool(_EXPLICIT_WEB_VERB_ONLINE.search(q))


def _router_substring_tokens(query: str) -> list[str]:
    q = (query or "").lower()
    return [t for t in _ROUTER_WEB_SUBSTRING_TRIGGERS if t in q]


def _router_substring_implies_live_intent(query: str, decision: dict) -> bool:
    """Router substring score > 0, excluding bare temporal-only hits."""
    query = search_request_text(query)
    lower = query.lower()
    if _LIVE_NARRATIVE_BLOCK_RE.search(lower):
        return False
    source = str(decision.get("web_score_source") or "").lower()
    try:
        score = float(decision.get("web_score_final") or 0.0)
    except (TypeError, ValueError):
        score = 0.0
    if source != "substring" or score <= 0.0:
        return False
    tokens = _router_substring_tokens(query)
    if not tokens:
        return False
    if all(t in _TEMPORAL_WEB_SUBSTRINGS for t in tokens):
        return False
    return True


def _implies_live_data_topic(query: str) -> bool:
    q = search_request_text(query)
    if not q:
        return False
    lower = q.lower()
    if _LIVE_NARRATIVE_BLOCK_RE.search(lower):
        return False
    if _LIVE_WEATHER_RE.search(q):
        return True
    if _LIVE_NEWS_RE.search(q):
        return True
    for pattern in _LIVE_DATA_TOPIC_RES:
        if pattern.search(q):
            return True
    if lower.strip().endswith("?") and re.search(r"\bnews\b", lower):
        return True
    return False


def query_implies_live_web_intent(
    query: str,
    *,
    decision: dict | None = None,
) -> bool:
    """True when the message plausibly needs live/public retrieval (not a hard web command)."""
    if detect_hard_explicit_web_request(query):
        return True
    if _implies_live_data_topic(query):
        return True
    if isinstance(decision, dict) and _router_substring_implies_live_intent(query, decision):
        return True
    return False


def detect_explicit_web_request(
    query: str,
    *,
    decision: dict | None = None,
) -> bool:
    """True for hard web commands or plausibly-live retrieval (UX / empty-results)."""
    if detect_hard_explicit_web_request(query):
        return True
    return query_implies_live_web_intent(query, decision=decision)


def should_run_internet_search_for_route(
    execution_route: str,
    query: str,
    *,
    decision: dict | None = None,
    force_web: bool = False,
    manual_web: bool = False,
    auto_web: bool = False,
    composer_internet: bool = False,
    composer_trusted: bool = False,
    composer_web_tool: bool = False,
) -> bool:
    """WEB/INTERNET always search; HYBRID only when live-web intent is explicit."""
    route = str(execution_route or "").upper()
    if route in ("WEB", "INTERNET"):
        return True
    if route != "HYBRID":
        return False
    return bool(
        force_web
        or manual_web
        or auto_web
        or composer_web_tool
        or composer_internet
        or composer_trusted
        or query_implies_live_web_intent(query, decision=decision)
    )


def compute_web_capability_blocked(
    *,
    explicit_web_request: bool,
    mcp_internet_enabled: bool,
    force_web: bool = False,
    web_vetoed: bool = False,
    query: str = "",
    decision: dict | None = None,
) -> bool:
    """True when live-web intent cannot be satisfied this turn.

    Mirrors the internet search gate in ``LLMWorker``: composer ``@internet``
    and other ``force_web`` overrides allow search even when the global MCP
    internet toggle is off, so capability is not blocked on those turns.
    """
    web_search_allowed = bool(mcp_internet_enabled or force_web)
    return bool(
        explicit_web_request and not web_search_allowed
    ) or bool(
        web_vetoed and query_implies_live_web_intent(query, decision=decision)
    )


PREFERENCE_APPLICATION_SUFFIX: str = (
    " Apply stored presentation preferences silently when formatting "
    "answers (units, locale, name, verbosity). Do NOT re-announce or "
    "re-acknowledge preferences unless the user explicitly asks."
)

CHAT_PERSONALITY_OFFER_PART: str = (
    " When the answer is open-ended (story, joke, explanation), you may "
    "add one brief optional follow-up or invitation if it fits naturally."
)

CHAT_PERSONALITY_FORMAT_PART: str = (
    " Only apply section formatting when the answer requires multiple distinct "
    "ideas or steps. Do not force section structure for single-fact or "
    "single-sentence answers."
)

CHAT_PERSONALITY_RULE_PART: str = " No citations or meta commentary."

CHAT_PERSONALITY_SUFFIX: str = (
    CHAT_PERSONALITY_OFFER_PART + CHAT_PERSONALITY_FORMAT_PART + CHAT_PERSONALITY_RULE_PART
)


# ============================================================
# Memory tiering (T3.4).
# ------------------------------------------------------------
# A pure function mapping an extracted fact payload to its
# structural tier ("preference" / "knowledge" / "episode" /
# "context"). The tier is embedded in the LanceDB ``source``
# field as ``qube_memory::<tier>::<category>``. Retrieval uses
# the tier as a cheap WHERE filter so ordinary chat turns see
# only preferences (+ legacy context) while recall / hybrid /
# narrative turns also see knowledge and episodes.
#
# Classification order (first match wins):
#   1. category=="episode"                               -> episode
#   2. subject=="user" AND origin in user_stated /
#      user_confirmed                                    -> preference
#   3. fact["_explicit_remember"] is True                -> knowledge
#   4. subject=="third_party"                            -> knowledge
#   5. origin=="document_derived"                        -> knowledge
#   6. anything else                                     -> context
# ============================================================
MEMORY_TIERS: tuple[str, ...] = (
    "preference",
    "knowledge",
    "episode",
    "context",
)


def derive_memory_tier(fact: dict) -> str:
    """Deterministic mapping from a fact payload to its storage tier.

    Defensive against missing / malformed keys: an empty dict or a dict
    whose ``category`` / ``subject`` / ``origin`` are missing falls back
    to ``"context"``. Unknown category values also fall back to
    ``"context"``.
    """
    if not isinstance(fact, dict):
        return "context"

    category = str(fact.get("category") or "").strip().lower()
    subject = str(fact.get("subject") or "").strip().lower()
    origin = str(fact.get("origin") or "").strip().lower()
    explicit_remember = bool(fact.get("_explicit_remember", False))

    if category == "episode":
        return "episode"
    if subject == "user" and origin in {"user_stated", "user_confirmed"}:
        return "preference"
    if explicit_remember:
        return "knowledge"
    if subject == "third_party":
        return "knowledge"
    if origin == "document_derived":
        return "knowledge"
    return "context"


# ============================================================
# Narrative / recap suffix (T3.2).
# ------------------------------------------------------------
# Appended to the system prompt when ``detect_narrative_intent`` fires.
# Tells the LLM to prefer the EPISODE-labelled sources (session
# summaries) over atomic facts on a recap-style turn.
# ============================================================
NARRATIVE_RECALL_SYSTEM_SUFFIX: str = (
    " This is a narrative/recap question. Prefer the EPISODE-labelled "
    "memory sources (session summaries) over atomic facts; cite them "
    "inline. If no episode summary is available, answer concisely from "
    "atomic facts that are clearly relevant. Do not invent a session "
    "history that is not reflected in the sources."
)


# ============================================================
# v7: Action-sensitive memory boundaries.
# Optional JSON payload fields: expires_at, safe_to_act_after,
# action_constraints, authority.
# ============================================================
_ALLOWED_AUTHORITY = frozenset({"user", "system", "third_party"})


def is_action_sensitive(payload: dict) -> bool:
    """True when the payload carries any action-boundary metadata."""
    if not isinstance(payload, dict):
        return False
    if payload.get("action_constraints"):
        return True
    if payload.get("expires_at") is not None:
        return True
    if payload.get("safe_to_act_after") is not None:
        return True
    auth = str(payload.get("authority") or "").strip().lower()
    return auth in _ALLOWED_AUTHORITY and auth != "user"


def is_memory_actionable(payload: dict, now: float | None = None) -> bool:
    """False when a memory is expired or not yet safe to act on."""
    if not isinstance(payload, dict):
        return True
    ts = float(now if now is not None else __import__("time").time())
    expires_at = payload.get("expires_at")
    if expires_at is not None:
        try:
            if ts >= float(expires_at):
                return False
        except (TypeError, ValueError):
            pass
    safe_after = payload.get("safe_to_act_after")
    if safe_after is not None:
        try:
            if ts < float(safe_after):
                return False
        except (TypeError, ValueError):
            pass
    return True


def merge_action_boundary_fields(fact: dict, stored: dict) -> None:
    """Copy optional v7 action-boundary keys from extractor output into payload."""
    if not isinstance(fact, dict) or not isinstance(stored, dict):
        return
    for key in ("expires_at", "safe_to_act_after", "action_constraints", "authority"):
        if key not in fact:
            continue
        val = fact.get(key)
        if val is None or val == "":
            continue
        if key == "authority":
            auth = str(val).strip().lower()
            if auth in _ALLOWED_AUTHORITY:
                stored[key] = auth
        elif key == "action_constraints":
            text = str(val).strip()
            if text:
                stored[key] = text[:300]
        else:
            try:
                stored[key] = int(val)
            except (TypeError, ValueError):
                continue


__all__ = [
    "ASSISTANT_FAILURE_PATTERNS",
    "is_assistant_failure_message",
    "is_thin_content",
    "detect_explicit_remember",
    "detect_recall_intent",
    "should_apply_recall_fusion",
    "detect_narrative_intent",
    "detect_file_search_intent",
    "derive_memory_tier",
    "MEMORY_TIERS",
    "RECALL_FUSION_SYSTEM_SUFFIX",
    "CONVERSATION_REF_SYSTEM_SUFFIX",
    "NATURAL_PROSE_PART",
    "FILE_SEARCH_RULE_PART",
    "FILE_SEARCH_SYSTEM_SUFFIX",
    "CITATION_DISCIPLINE_SUFFIX",
    "GROUNDED_ANSWER_SYSTEM_SUFFIX",
    "NO_SOURCES_SYSTEM_SUFFIX",
    "WEB_CAPABILITY_DISABLED_SUFFIX",
    "EVIDENCE_CONFLICT_SYNTHESIS_SUFFIX",
    "EVIDENCE_LOW_RELIABILITY_SYNTHESIS_SUFFIX",
    "RAG_CAPABILITY_DISABLED_SUFFIX",
    "STRICT_ISOLATION_RULE_PART",
    "STRICT_ISOLATION_SYSTEM_SUFFIX",
    "EXPLICIT_WEB_EMPTY_SUFFIX",
    "COMPOSER_WEB_EMPTY_SUFFIX",
    "CHAT_FOLLOW_UP_WEB_EMPTY_SUFFIX",
    "library_lane_allowed",
    "detect_hard_explicit_web_request",
    "detect_explicit_web_request",
    "query_implies_live_web_intent",
    "query_has_lexical_library_signal",
    "query_explicitly_requests_library_search",
    "query_implies_library_intent",
    "is_conversational_continuation_turn",
    "should_downgrade_embedding_rag_on_continuation",
    "should_downgrade_short_vague_retrieval_on_first_turn",
    "should_run_internet_search_for_route",
    "compute_web_capability_blocked",
    "PREFERENCE_APPLICATION_SUFFIX",
    "CHAT_PERSONALITY_OFFER_PART",
    "CHAT_PERSONALITY_FORMAT_PART",
    "CHAT_PERSONALITY_RULE_PART",
    "CHAT_PERSONALITY_SUFFIX",
    "NARRATIVE_RECALL_SYSTEM_SUFFIX",
    "is_action_sensitive",
    "is_memory_actionable",
    "merge_action_boundary_fields",
]
