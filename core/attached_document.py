"""The text of an attached document in the prompt (docs/user_instructions_plan.md, U25; UV132, UV133).

The file-scoped search picks about five passages by their match with the message, and "Summarise this" matches nothing
in particular. So a small document goes in whole with every message, and a larger one when the message is a task on all
of it: whole when the window has room, else as the search's best passages with others spread evenly over it, and the
user is told. A question about a larger document keeps the search. A line in front of the sources names the document as the text to work on; without
it, some models asked for a text they already had. A message that only reworks the last reply ("Make this shorter")
gets no document: with it in the prompt, the models summarised the document again.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal, Sequence

from core.composer_attachments import parse_attachments
from core.composer_skills import strip_skill_tokens
from core.discourse_retry import reply_failed

AttachedTextMode = Literal["whole", "spread"]

# --- Is the message a task on the whole document? ---------------------------------------------------------------------

_KIND = (
    r"(?:document|doc|file|pdf|text|essay|letter|article|report|draft|guide|paper|contract|story|notes|page|book)"
)
_IT = (
    r"(?:this|it|that|these|everything|(?:the|this|that|my|whole|entire|attached)\s+(?:\w+\s+){0,2}?" + _KIND + r")"
)
_POLITE = r"^(?:(?:please|hi|hey|ok|can|could|would|will|you|now|just|also|qube|help\s+me|i(?:'d|\s+would)\s+like\s+you\s+to)[\s,]+)*"
_PART = re.compile(
    r"(?<!-)\b(?:section|paragraph|sentence|chapter|part\s+(?:about|on|of)|page\s+\d|title|heading|line\s+\d|step\s+\d"
    r"|what\s+it\s+says|exceptions?\s+to|first|second|third|last)\b"
    r"|\b(?:abschnitt|absatz|kapitel|párrafo|sección|paragraphe)\b",
    re.I,
)
_TASKS = tuple(
    re.compile(pattern, re.I)
    for pattern in (
        # "I need a one-page summary", "Can I get a quick rundown?", "TL;DR"
        _POLITE + r"(?:(?:a|an|i|get|have|give\s+me|write|make|create|prepare|need|want|(?:i'd|would)\s+like)\s+)*(?:me\s+)?"
        r"(?:an?\s+|the\s+)?(?:[\w-]+\s+){0,2}"
        r"(?:summary|overview|outline|gist|recap|rundown|highlights|abstract|tl;?dr)\b(?!\s+of\s+(?:the\s+)?(?:section|part))",
        _POLITE + r"(?:tl;?dr|summari[sz]e|sum\s+(?:this|it|everything)\s+up|recap)\s*"
        r"(?:$|[.!?]|" + _IT + r"|using|with|in\b|for\s+me|briefly|please)",
        _POLITE + r"sum\s+up\s+(?:" + _IT + r"|the\s+(?:main|key))\b",
        r"\b(?:in\s+a\s+nutshell|translation\s+of\s+" + _IT + r")",
        # "Translate this", "Turn my notes into …", "Apply the skill"
        _POLITE + r"(?:translate|rewrite|proofread|review|critique|analy[sz]e|simplify|shorten|improve|edit|rate|grade"
        r"|check|convert|turn|explain|reformat|format|clean\s+up|break\s+down|break|go\s+(?:through|over)|read|make|apply|use"
        r"|assess|evaluate|compare|condense|paraphrase|reword|rephrase|polish|correct|fix|understand|walk\s+me\s+through"
        r"|put)\b.{0,24}?\b(?:" + _IT + r"|the\s+(?:writing|skills?))\b",
        _POLITE + r"(?:check|correct|fix|improve)\s+(?:the\s+|my\s+|any\s+)?(?:grammar|spelling|typos|punctuation|style|tone|wording)\b",
        # "What is this about?", "What are the main points?", "Any feedback on my essay?"
        r"\bwhat(?:'s|\s+is|\s+are)\s+(?:" + _IT + r"\s+(?:all\s+)?about|the\s+(?:(?:main|key|central|overall|most\s+important)\s+)"
        r"(?:points?|ideas?|takeaways?|arguments?|messages?|findings?|conclusions?|themes?))\b",
        r"\bwhat(?:'s|\s+is|\s+are)\s+the\s+(?:takeaways?|gist|conclusions?|pros\s+and\s+cons)\b",
        r"\bwhat\s+(?:should|can|do)\s+i\s+(?:take\s+away|learn)\s+from\s+" + _IT,
        r"\bwhat\s+(?:stands\s+out|is\s+missing|'s\s+missing)\s+(?:in|from)\s+" + _IT,
        r"^is\s+" + _IT + r"\s+(?:any\s+good|good|fair|clear|convincing|well\s+written|too\s+\w+)\b",
        r"\bwhat\s+do\s+you\s+think\s+of\s+" + _IT,
        r"\b(?:feedback|comments|opinion)\s+on\s+" + _IT,
        r"\bhow\s+(?:well|good)\s+is\s+" + _IT,
        # "List every deadline", "Any typos in this?"
        _POLITE + r"(?:list|extract|pull\s+out|find|collect|highlight|show)\s+(?:me\s+)?(?:every|all|each)\b",
        _POLITE + r"(?:highlight|list|find)\s+.{0,25}\bin\s+" + _IT,
        _POLITE + r"(?:pull|get|take|collect|extract|list|find|gather)\s+.{0,40}\b(?:from|out\s+of)\s+" + _IT,
        _POLITE + r"(?:give\s+me|make|create|write|prepare)\s+(?:a\s+|an\s+)?(?:list|table|timeline|glossary|index|checklist)\s+(?:of|from)\b",
        r"\b(?:any|the|which|what)\s+(?:mistakes|errors|typos|contradictions|gaps|risks)\s+(?:did\s+i\s+make\s+|are\s+(?:there\s+)?)?in\s+" + _IT,
        r"\bmake\s+a\s+(?:table|list|checklist)\s+of\s+all\b",
        r"\bwhich\s+parts\b.*\bmost\b",
        r"\b(?:is|are)\s+(?:anything|there\s+anything)\s+in\s+here\s+(?:contradictory|wrong|missing)",
        # "Write an email about this", "What questions should I ask about it?"
        _POLITE + r"(?:write|make|create|draft|give\s+me)\b.{0,45}?\b(?:about|from|for|to|of|based\s+on)\s+" + _IT,
        r"\bquestions\s+(?:should|could)\s+i\s+ask\s+about\s+" + _IT,
        # The most common openings in German, French, Spanish, Italian and Dutch
        r"^(?:fasse?|zusammenfassung|übersetze?|resume|resumen?|résume|résumé|traduis|traduce|traduire|riassumi|vat)\b",
    )
)


# An instruction that points at the document ("Boil this down", "Tidy up my notes") is a task, whatever its verb. These
# openings are not: a question, a request to look something up, or a remark.
_OPENING = re.compile(_POLITE + r"(?P<word>[^\W\d_]+)", re.I)
_QUESTION_WORDS = frozenset(
    "what what's who whom whose which when where why how is are was were do does did has have had should may might must "
    "shall am isn aren doesn don didn".split()
)
_LOOK_UP_WORDS = frozenset("tell find name quote look show explain describe define remind say locate cite search".split())
_REMARK_WORDS = frozenset(
    "i we he she they it this that these those the my your thanks thank ok okay yes no yeah great good nice perfect hello "
    "sorry wow sure right wrong and but so if because".split()
)
_POINTS_AT_IT = re.compile(r"\b(?:this|that|it|here|" + _IT + r"|(?:the|my|our|these)\s+(?:\w+\s+)?" + _KIND + r")\b", re.I)
_ALL_OF_THEM = re.compile(r"\b(?:every|each|all(?:\s+(?:the|of\s+the))?)\s+\w+", re.I)
_ASKS_FOR_ONE_THING = re.compile(
    r"\banything\s+(?:about|on)\b|" + _POLITE + r"(?:check|see|confirm|verify|find\s+out)\s+(?:whether|if)\b", re.I
)
_MORE_TASKS = tuple(
    re.compile(pattern, re.I)
    for pattern in (
        r"\b(?:anything|everything)\b.*\b(?:in|about)\s+(?:here|" + _IT + r")",
        r"\bhow\s+(?:would|could|can|should)\s+(?:you|i|we)\s+\w+\s+" + _IT + r"\s*[.?!]*$",
        r"\bwhat(?:'s|\s+is)\s+(?:going\s+on|happening)\s+in\s+" + _IT,
        r"\bwhat\s+do\s+i\s+need\s+to\s+know\b(?!\s+(?:about|to|for)\b)",
        r"\bwhat\s+are\s+(?:all\s+)?the\s+(?:action\s+(?:items|points)|to-?dos|next\s+steps|open\s+questions|deadlines)\b",
        _POLITE + r"do\s+(?:a|an)\s+\w+",
        _POLITE + r"(?:re)?format\s+as\b",
        _POLITE + r"(?:explain|describe)\s+(?:the\s+)?(?:whole|entire|structure|argument)\b",
        r"^is\s+my\s+(?:\w+\s+)?" + _KIND + r"\b",
        r"\bjust\s+the\s+(?:essentials|main\s+points|highlights)\b",
        _POLITE + r"(?:write|draft|suggest)\s+(?:me\s+)?(?:a|an)\s+(?:\w+\s+)?(?:reply|response|answer|title|headline)\b",
    )
)


def is_whole_document_task(message: str) -> bool:
    """Whether the message asks for work on all of the attached document, not for something in it.

    A miss keeps the search, as before U25. A false alarm costs time when the whole text fits. When it doesn't, the
    best matches share the room with passages from all over the document, so doubtful messages are not tasks.
    """
    text = " ".join((message or "").split())
    if not text or _ASKS_FOR_ONE_THING.search(text):
        return False
    opening = _OPENING.match(text)
    word = opening.group("word").lower() if opening else ""
    instruction = bool(word) and word not in _QUESTION_WORDS | _LOOK_UP_WORDS | _REMARK_WORDS
    if instruction and _ALL_OF_THEM.search(text):
        return True  # "Tag every paragraph with a topic"
    if _PART.search(text):
        return False
    if any(task.search(text) for task in (*_TASKS, *_MORE_TASKS)):
        return True
    return instruction and bool(_POINTS_AT_IT.search(text))


# --- Does the message only rework the last reply? ---------------------------------------------------------------------

# Every word of such a message is in these lists, so any other word ("deadlines", "letter", "longer") keeps the document.
_REWORK_WORDS = frozenset(
    "shorten shorter short brief briefer briefly concise succinct compact tighter tighten trim condense half long wordy "
    "simplify simpler simple simply clearer clearly plain plainer easier complicated formal informal formally casual "
    "polite politely snappy snappier halve friendly friendlier professional reword rephrase paraphrase".split()
)
_LANGUAGES = frozenset(
    "arabic bulgarian catalan chinese croatian czech danish dutch english estonian finnish french german greek hebrew "
    "hindi hungarian indonesian irish italian japanese korean latin latvian lithuanian mandarin norwegian persian "
    "polish portuguese romanian russian serbian slovak slovenian spanish swedish thai turkish ukrainian urdu "
    "vietnamese welsh".split()
)
_UNITS = frozenset("word words sentence sentences line lines paragraph paragraphs page pages point points bullet bullets".split())
_REPLY_WORDS = frozenset("reply answer response summary translation".split())
_OTHER_WORDS = _REPLY_WORDS | frozenset(
    "this that it pls that's it's your last previous version one make get have keep say dumb boil put write rewrite cut give use translate "
    "read is was can could would will you we please now just also qube ok okay great good nice perfect thanks thank and but "
    "then so i i'd want like need let's me for again instead too bit little lot much even far way more less very really "
    "not still a an the of by to in into with using down up somewhat about around under at most only same other "
    "different fewer terms language length size two three four five six seven eight ten few single".split()
)
_FOR_SOMEONE = re.compile(r"\bfor\s+(?:an?|my)\s+(?!" + _KIND + r"\b)[\w-]+(?=[\s.!?]*$)", re.I)
_NO_REWORK = re.compile(
    r"^(?:is|was)\b"  # "Is this too long?"
    r"|\b(?:the|this|that|your|last|previous)\s+(?:last\s+)?(?:word|sentence|line|paragraph|page|point|bullet)s?\b"
    r"|\b(?:sentence|line|paragraph|page|point)s?\s+\d"
    # "A short summary" asks for one of the document; "a shorter summary" is about the last reply.
    r"|\ban?\s+(?:(?:very|really)\s+)?(?:short|brief|concise|compact|succinct|simple|plain|formal|half|one)\b.*\b(?:summary|answer|version)\b",
    re.I,
)
_THE_REPLY = re.compile(r"\b(?:that|reply|answer|response|summary|translation)\b", re.I)
_SHORT_REPLY_CHARS = 200


def _asks_for_another_form(text: str) -> bool:
    text = _FOR_SOMEONE.sub("", text)
    words = re.findall(r"[^\W_]+(?:['-][^\W_]+)*", text.lower())
    if not words or _NO_REWORK.search(text):
        return False
    if not all(w in _REWORK_WORDS or w in _LANGUAGES or w in _UNITS or w in _OTHER_WORDS or w.isdigit() for w in words):
        return False
    if "translate" in words:
        return any(w in _LANGUAGES for w in words)
    return any(w in _REWORK_WORDS or w in _LANGUAGES or w in _UNITS for w in words)


def reworks_last_reply(message: str, history: Sequence[Any], filename: str) -> bool:
    """Whether the message only asks for the last reply in another form, so that the turn needs no document.

    ``history`` holds the chat with this message last. A doubtful message keeps the document, as does one that names
    it, adds to the task ("and list the dates") or asks for more than the reply has ("longer"). So does the first
    message with this document: there "this" is the document. English only.
    """
    text = " ".join((message or "").replace("’", "'").split())
    earlier = [m for m in history[:-1] if isinstance(m, dict)]
    if not text or not earlier or str(earlier[-1].get("role") or "") != "assistant":
        return False
    reply = str(earlier[-1].get("content") or "").strip()
    if not reply:
        return False
    attached = [
        attachment.id
        for m in earlier
        if m.get("role") == "user"
        for attachment in parse_attachments(str(m.get("content") or ""))[1]
        if attachment.kind == "file"
    ]
    if not attached or attached[-1] != filename:
        return False
    # After a reply of a line or two, "this" and "it" may be the document: "When is it due?", "On 14 February.",
    # "Translate this into Spanish." There only "that" and "your answer" are the reply.
    if len(reply) < _SHORT_REPLY_CHARS and (reply_failed(reply) or not _THE_REPLY.search(text)):
        return False
    return _asks_for_another_form(text)


def skills_not_yet_applied(skills: Sequence[str], history: Sequence[Any]) -> tuple[str, ...]:
    """``skills`` without those the last reply was made with, for a message that reworks that reply.

    The composer keeps the skill chips on. Applied again, a skill that says "ask for the text if there is none" made
    the model ask for one. A skill added since goes in. ``history`` holds the chat with this message last.
    """
    for message in reversed(history[:-1]):
        if isinstance(message, dict) and message.get("role") == "user":
            applied = strip_skill_tokens(str(message.get("content") or ""))[0]
            return tuple(skill for skill in skills if skill.strip().lower() not in applied)
    return tuple(skills)


_CODE = re.compile(r"(```.*?(?:```|\Z)|`[^`\n]*`)", re.S)
_CITATION = re.compile(r"[ \t]*(?<![\w\])])\[(?:\d+|[wW])\](?!\()")


def without_citations(history: Sequence[Any]) -> list[Any]:
    """The chat with the source numbers taken out of its replies, but not out of code, for a turn without sources.

    With "[1]" left in a reply it had to shorten, Phi-4 mini invented references and web links for the numbers.
    """

    def clean(text: str) -> str:
        parts = _CODE.split(text)  # the odd ones are code
        return "".join(part if i % 2 else _CITATION.sub("", part) for i, part in enumerate(parts))

    return [
        {**m, "content": clean(str(m.get("content") or ""))} if isinstance(m, dict) and m.get("role") == "assistant" else m
        for m in history
    ]


# --- What goes into the prompt ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AttachedText:
    """The attached document's passages on this turn, in place of the search's."""

    filename: str
    sources: tuple[dict, ...]
    mode: AttachedTextMode
    share: float  # of the document's characters
    first_message: bool  # of the chat, before any message is dropped to fit the window
    needs_chars: int  # the block with the turn's other sources, and the line in front of it


def attached_document_line(filename: str, *, whole: bool, first_message: bool) -> str:
    """The line in front of the sources that names the document as the text to work on.

    After earlier replies, "this" may well mean the last one, so there the line doesn't claim it.
    """
    where, words = (
        ("to this message", '"this", "the document" or "the text"')
        if first_message
        else ("to this chat", '"the document" or "the text"')
    )
    extent = (
        "The numbered sources below are its whole text, in order."
        if whole
        else "The numbered sources below are passages from all over it, in order, not its whole text."
    )
    name = " ".join(str(filename or "").split())
    return f'The user attached the document "{name}" {where}. When they say {words}, they mean it. {extent}'


def sources_from_chunks(filename: str, chunks: Sequence[dict]) -> list[dict]:
    """The document's passages in order, in the shape ``mcp.rag_tool`` gives the interface."""
    sources: list[dict] = []
    for position, chunk in enumerate(chunks):
        text = str(chunk.get("text") or "").strip()
        if not text:
            continue
        number = chunk.get("chunk_id")
        sources.append(
            {
                "id": len(sources) + 1,
                "filename": filename,
                "content": text,
                "type": "rag",
                "chunk_id": f"{filename}::{position if number is None else number}",
            }
        )
    return sources


def spread_evenly(costs: Sequence[int], budget: int, best: Sequence[int] = ()) -> list[int]:
    """Positions of as many passages as fit ``budget``, evenly spaced from the first to the last; ``[]`` for none.

    ``costs`` are the passages' characters in the prompt. ``best`` are the positions that match the message, best first:
    they go in as well, in up to half of the budget. "List every amount" needs the section on costs, which an even
    spread alone can step over.
    """
    n = len(costs)
    if n == 0 or budget <= 0:
        return []
    if sum(costs) <= budget:
        return list(range(n))
    kept: set[int] = set()
    for i in best:
        if 0 <= i < n and i not in kept and 2 * (sum(costs[j] for j in kept) + costs[i]) <= budget:
            kept.add(i)
    average = max(1, sum(costs) // n)
    for count in range(min(n - 1, 2 * budget // average + 1), 1, -1):
        picked = sorted(kept | {round(i * (n - 1) / (count - 1)) for i in range(count)})
        spent = sum(costs[i] for i in picked)
        if spent > budget:
            continue
        # The best ones rarely fall on the even steps, which leaves room over: fill the widest gaps.
        for i in sorted(set(range(n)) - set(picked), key=lambda i: -min(abs(i - j) for j in picked)) if kept else ():
            if spent + costs[i] <= budget:
                picked.append(i)
                spent += costs[i]
        return sorted(picked)
    return sorted(kept) or ([0] if costs[0] <= budget else [])


__all__ = [
    "AttachedText",
    "attached_document_line",
    "is_whole_document_task",
    "reworks_last_reply",
    "skills_not_yet_applied",
    "sources_from_chunks",
    "spread_evenly",
    "without_citations",
]
