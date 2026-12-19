"""
What a user's standing instructions govern: the length of replies, their format, or follow-ups.

Qube leaves out its own soft hints on those dimensions, so they can't contradict the user
(docs/user_instructions_plan.md §5.4, UD41). The text is read one sentence at a time, because the same
words mean different things: "short answers" is an instruction, and "I work short shifts" isn't.

A dimension counts even when the text sets it for some messages only. The length of one part of a
reply ("keep code comments short") doesn't count. Short paragraphs are format; short sentences are style.

A missed instruction costs little, because the prompt still tells the model to follow the text. So a
pattern that would also match ordinary sentences is left out or narrowed, rather than made to catch more.

English only (UD41): text in another language governs nothing here.
"""
from __future__ import annotations

import re
from collections.abc import Iterator
from functools import lru_cache

from core.prompt_tiers import Dimension


def _any(*patterns: str) -> re.Pattern[str]:
    return re.compile("|".join(f"(?:{p})" for p in patterns))


# -- sentences ----------------------------------------------------------------

_REPLY = r"(?:answers?|repl(?:y|ies)|responses?|explanations?|messages?|summar(?:y|ies)|feedback|outputs?)"
# Other things the assistant writes. Their length counts too, but only after a verb such as "write" or "want".
_PIECE = r"(?:emails?|letters?|posts?|texts?|notes?|essays?|reviews?|overviews?|descriptions?|plans?|reports?|drafts?|versions?|breakdowns?|instructions?|advice|analysis|lessons?|scenes?)"
_FORMAT_NOUN = r"(?:bullet[\s-]?points?|bullets|lists|paragraphs|prose|headings|tables|emojis?|markdown|bold|chunks)"

_BREAK = re.compile(r"(?<=[.!?;])\s+|\n+")
_LIST_MARK = re.compile(r"^\s*(?:[-*•–]|\d{1,2}[.)]|[a-z]\))\s+")

# A sentence that opens like this states something about the user or the world, and isn't an instruction …
_STATEMENT = re.compile(
    r"(?:i|i'\w+|im|ive|we|we'\w+|he|she|they|there|my|our|his|her|their|the|this|these|those|some|many|most|both)\b"
    r"|(?:customers|clients|patients|students|pupils|people|readers|kids|children|colleagues|friends|neighbours|neighbors|everyone|everybody|nobody)\b"
    r"|(?:as|at|in|on|since|during|outside|sometimes|usually|currently|lately|recently|often|every|once|these days|by day|by night)\b[^,.;:]{0,40},?\s(?:i|i'm|i've|im|we|we're|my)\b"
    r"|(?:remind me|help me(?! by\b)|(?:teach|train|coach) me (?:to |how to )?(?:learn|get|write|keep|improve|practi[sc]e|become|be|give|make|stop))\b"
    r"|[^,.;:]{0,60}\b(?:is|are|was|were)\s+(?:my|our|his|her|their)\b"
)
# … unless it is about Qube's replies, or says what the user likes to read …
_LIKES = (
    r"\b(?:prefer|like|love|want|need|hate|dislike|enjoy|rather|can't (?:stand|read|follow|see)|(?:do|work|learn) best with"
    r"|(?:lost|stuck) in|(?:tired|sick|fan) of|struggle with|no time for|time for)\b"
)
# "Long messages from my boss" are somebody else's.
_NOT_OTHERS = (
    r"(?!\s+(?:from|by|at\s+work|(?:in|on|for)\s+(?:my|our|old|a)|i\s+(?:get|got|receive|send|write|sent|wrote)|my|our)\b"
    r"|\s+to\s+(?:my\s+(?!questions?\b)|our\b|customers\b|clients\b|parents\b|people\b))"
)
_GAP = r"(?:[\s,]+(?!to\b|my\b|our\b)[\w'-]+)"
_ABOUT_REPLIES = _any(
    rf"\byour\b(?:[\s,]+[\w'-]+){{0,2}}[\s,]+{_REPLY}\b",
    rf"{_LIKES}{_GAP}{{0,4}}[\s,]+(?:{_REPLY}|{_PIECE}|detail|reads)\b{_NOT_OTHERS}",
    rf"^the\s+(?:ideal\s+|best\s+|perfect\s+)?{_REPLY}\s+(?:should|must)\b",
    rf"{_LIKES}{_GAP}{{0,3}}[\s,]+{_FORMAT_NOUN}(?=\s*(?:[.,;!]|$|over\b|to\b|on\b|in\b|when\b|because\b))",
    rf"{_LIKES}{_GAP}{{0,2}}[\s,]+(?:follow-ups?|follow-up\s+questions?|closing\s+(?:questions?|offers?|remarks?)|(?:questions?|suggestions?)\s+at\s+the\s+end)\b",
    rf"{_LIKES}[^.;]{{0,20}}\bwhen\s+you\s+(?:end|finish|close|ask|offer)\b",
    r"^the\s+(?:shorter|longer|briefer|fuller|more\s+detail(?:ed)?)\b.*\bthe\s+better\b",
    r"^help\s+me\b.*\bstep[\s-]by[\s-]step\b",
    r"\b(?:walls?|blocks?)\s+of\s+text\b|\b(?:a\s+reply|an\s+answer|replies|answers)\s+(?:that\s+)?(?:ends?|finish(?:es)?|stops?)\b",
)
# … or goes on to ask for something: "I'm short-sighted, so avoid tiny print".
_THEN_ASKS = re.compile(
    r"\b(?:so|please)\b[\s,]+(?!(?:i|i'\w+|im|we|my|our|that|he|she|they|it|much|many|far|long)\b)(.+)"
    r"|\band\s+(keep\s+(?:it|things|your|answers|replies)\b.+)"
    r"|(?:[,:–—]|\s-)\s+((?:don't|dont|do not|never|avoid|no|keep (?:it|things|your|answers|replies)|use (?!my\b|our\b|it\b|them\b)|answer|reply|respond|skip|stick to|be)\b.+)"
)


def _instructions(text: str) -> Iterator[str]:
    """The sentences that ask for something, in lower case and without list marks."""
    for piece in _BREAK.split(text.replace("’", "'").lower()):
        sentence = _LIST_MARK.sub("", piece).strip()
        if not sentence:
            continue
        if not _STATEMENT.match(sentence) or _ABOUT_REPLIES.search(sentence):
            yield sentence
        elif asks := _THEN_ASKS.search(sentence):
            yield next(group for group in asks.groups() if group)


# -- length -------------------------------------------------------------------

_SIZE = r"(?:short|shorter|shortish|brief|briefer|long|longer|lengthy|detailed|concise|compact|snappy|punchy|succinct|thorough|minimal)(?!-(?!form|ish|winded|and))"
# "Keep it short", but not "keep it a long walk".
_CLAUSE_END = r"(?=\s*(?:[^\w\s-]|$|(?:and|or|but|unless|when|whenever|if|enough|please|except|for|by|so|because|as|on|in|during|until|while|with|at|to|than|always)\b))"
_REPLY_SIZE = rf"(?:{_SIZE}|quick|full|fuller|complete|extensive|extended|crisp|tight|one-word|in-depth|deep|small|tiny|huge|medium)"
_NUMBER = (
    r"(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten|twelve|fifteen|twenty|thirty|forty|fifty|sixty|eighty"
    r"|(?:(?:a|one|two|three|four|five)\s+)?hundred|an?(?!\s+words?\b)|(?:a\s+)?few|(?:a\s+)?couple(?:\s+of)?|a\s+handful\s+of|several|half\s+an?)"
)
_COUNT = rf"(?:{_NUMBER}(?:\s*(?:-|–|to|or|and)\s*{_NUMBER})?)"
_NOT_A_SIZE = r"(?!(?:blank|empty|new|separate|own|first|last|key|foreign|rude|swear)\b)"
_UNIT = r"(?:words?|sentences?|lines?(?!\s+breaks?)|paragraphs?|pages?|bullet points?|bullets|points)"
# "Teach me five words a day" is a lesson plan, not a length, and so is "a few words of Welsh".
_AMOUNT = (
    rf"{_COUNT}(?:\s+or\s+(?:more|fewer|less))?[\s-]+(?:{_NOT_A_SIZE}[a-z]+[\s-]+)?{_UNIT}(?:\s+or\s+(?:two|so|less|fewer|more))?\b"
    r"(?!\s+(?:a|an|per|each|every)\s+(?:day|week|month|morning|evening|night|lesson|session)\b)(?<!words)(?!\s+of\s+(?:code|poetry)\b)"
    rf"|{_COUNT}[\s-]+(?:{_NOT_A_SIZE}[a-z]+[\s-]+)?words\b(?!\s+(?:a|an|per|each|every|of)\b(?!\s+(?:{_REPLY}|segment|topic|question|section|post)\b))"
)
_AMOUNT = rf"(?:{_AMOUNT})"
_WHOLE = (
    rf"(?:it|things|everything|them|yourself|that|this|(?:(?:the|your|all|any|most|these|those|every)\s+)*"
    rf"(?:(?!my\b|our\b|his\b|her\b|their\b)[a-z]+\s+)?(?:{_REPLY}|{_PIECE}|rest))"
)

_PART = r"(?:comments?|headings?|titles?|names?|captions?|labels?|sentences?|paragraphs?|examples?|definitions?|intros?|introductions?|bullets?|bullet points?)"
_PART_LENGTH = _any(
    # The length of one part of a reply …
    rf"\b(?:keep|make|limit|hold)\s+(?:(?:the|your|any|all|each|every|code)\s+)*{_PART}\b[^,;:]*",
    r"\b(?:explain|define)\s+(?:(?:the|any|all|each|every|new|unfamiliar|technical|hard|difficult)\s+)+(?:terms?|words?|jargon|acronyms?|abbreviations?)\b[^,;:]*",
    r"\bcorrect\s+(?:(?:my|any|all|the)\s+)*(?:[a-z]+\s+)?(?:mistakes?|errors?|grammar|spelling)\b[^,;:]*",
    r"\b(?:start|begin|open|end|finish|close)\s+(?:[a-z]+\s+){0,2}?with\s+an?\s+(?:[a-z-]+\s+){1,3}?(?:summary|recap|overview|conclusion|intro|introduction)\b",
    # … what the user is asked for, what others wrote, and the books they like …
    r"\bask(?:ing)?\s+(?:me\s+)?(?:for|about)\s+(?:more|further|extra|any)?\s*details\b|\b(?:if|when)\s+you\s+need\b[^,;]*|\b(?:books|novels|novellas|reads)\b[^;]*",
    rf"\b(?:my|our|his|her|their)\s+(?:[a-z']+\s+){{0,2}}?{_REPLY_SIZE}\s+(?:{_REPLY}|{_PIECE})\b",
    rf"\b(?:break|split|divide|organi[sz]e|structure)\s+(?:up\s+)?(?:(?:your|any|all|the)\s+)?{_REPLY_SIZE}\s+{_REPLY}\b",
    # … and the size of replies as a condition: "use headings for long answers".
    rf"\b(?:for|on|when|if)\s+(?:(?:an?|the|your)\s+)?{_REPLY_SIZE}(?:er)?\s+{_REPLY}",
    # "Short sentences" is style, and "short paragraphs" is format.
    r"\b(?:short|shorter|long|longer|brief|complete|full)\s+(?:sentences|paragraphs|words)\b",
)
_LENGTH = _any(
    r"\b(?:concise(?:ly)?|succinct(?:ly)?|terse(?:ly)?|laconic|brevity|briefly|verbos(?:e|ity)|wordy|wordiness|long-winded|rambl(?:e|ing)|waffling|tl;?dr|overly\s+long)\b",
    r"\b(?:no|skip|cut|avoid|without|less|zero|drop)\s+(?:out\s+)?(?:the\s+|any\s+|all\s+)?(?:waffle|fluff|filler|padding|rambling|preamble)\b|\b(?:don't|dont|never|not)\s+(?:pad|waffle|drone|over-?explain|go\s+on\s+and\s+on|overdo\s+it)\b",
    r"\b(?:thorough(?:ly)?|exhaustive(?:ly)?|comprehensive(?:ly)?(?!\s+(?:school|insurance))|in[\s-]depth|at\s+(?:great\s+|some\s+)?length|deep\s+dives?|go\s+(?:really\s+)?deep(?:er)?|every\s+angle|bite-?sized?|small\s+chunks)\b",
    r"\belaborate\b(?=\s*(?:[.,;!]|$|on\b|when\b|if\b|only\b|more\b))|\bexpand\s+(?:only|on\b|if|when)\b|\b(?:only|don't|dont|then)\s+expand\b",
    r"\bto\s+the\s+point\b|\bcut\s+to\s+the\s+chase\b|\bin\s+a\s+nutshell\b|\bshort\s+and\s+sweet\b|\bless\s+is\s+more\b",
    r"\b(?:in|into|with)\s+(?:(?:more|less|full|great|greater|much|enough|fine|rich|vivid|plenty\s+of|lots\s+of)\s+)*detail\b"
    r"|\b(?:more|less|as\s+much|too\s+much|enough|plenty\s+of|lots\s+of|ask\s+for|want|love|like|extra|full|every|all\s+the|back\s+on|on\s+the)\s+details?\b(?!\s+about\s+(?:my|me)\b)",
    r"\bas\s+(?:few\s+words|short|brief|detailed|little|much)\s+as\b|\bfewer\s+words\b|\b(?:in|use|with)\s+(?:(?:just|only|as)\s+)?(?:a\s+)?few\s+words\b|\bword\s+(?:limit|count)\b",
    r"\b(?:the\s+)?(?:long|short|full|quick|abridged|complete)\s+version\b|\bmatch\s+(?:the\s+)?length\b|\bto\s+(?:a|the)\s+(?:bare\s+)?minimum\b|\blength\s+of\s+(?:my\s+(?:messages?|questions?)|your|the\s+(?:reply|answer|question))\b",
    r"\b(?:no|without(?:\s+any)?|skip\s+the|drop\s+the)\s+(?:(?:long|extra|further|unnecessary|added)\s+)?(?:explanations?|explaining|essays?|commentary|monologues?)\b|\b(?:leave|miss)\s+nothing\s+out\b|\b(?:don't|never)\s+leave\s+anything\s+out\b|\b(?:big|long|huge|large)\s+blocks?\s+of\s+text\b",
    r"\bthe\s+(?:shorter|longer|briefer|fuller|more\s+detail(?:ed)?)\b[^.;]{0,20}\bthe\s+better\b|\ball\s+the\s+(?:space|room|words)\s+you\s+(?:need|want)\b|\bas\s+long\s+as\s+(?:it\s+takes|needed|necessary|you\s+need)\b",
    r"\b(?:explain\s+(?:[a-z]+\s+)?fully|fully\s+explain|skimp|trim\s+the\s+fat|dig\s+deep(?:er)?|word\s+economy|tweet-(?:length|sized)|(?:long|short|quick|minute|minute's)\s+read)\b|\b(?:spare\s+me|skip|leave\s+out)\s+the\s+details?\b",
    r"\b(?:don't|never|no\s+need\s+to)\s+(?:write|give|send)\s+(?:me\s+)?(?:an?\s+|whole\s+)*(?:novels?|essays?|books?|lectures?)\b|\bnot\s+an?\s+(?:essay|novel|lecture|book)\b|\b(?:say|write)\s+less\b|\bfits?\s+(?:on|in)\s+(?:one|a|my)\s+(?:phone\s+)?(?:screen|page)\b",
    rf"\b{_REPLY}\s+(?:should|must|can|may)\s+be\s+(?:(?:about|around|just|only)\s+)?{_AMOUNT}",
    r"\b(?:just|only)\s+(?:give\s+me\s+)?the\s+(?:answer|code|result|facts|essentials)\b|\b(?:code|answer|answers)\s+only\b|\b(?:only|just)\s+what(?:'s|\s+is|\s+i)\s+(?:needed|necessary|need|ask(?:ed)?)\b",
    rf"\b(?:be|stay|remain)\s+(?:(?:very|as|more|quite|always|really|kept|clear|direct|honest|friendly|polite|kind|extremely)\s*,?\s+)*(?:and\s+)?{_SIZE}\b(?!\s+(?:with|to|of)\b)",
    rf"\b(?:keep|make|write|get)\s+{_WHOLE}\s+(?:[a-z]+\s+){{0,2}}?(?:{_SIZE}|tight|crisp|light){_CLAUSE_END}",
    rf"\bkeep\s+(?!my\b|our\b|his\b|her\b|their\b|in\s+mind\b|track\b|an\s+eye\b)(?:[a-z'-]+\s+){{1,3}}?{_SIZE}{_CLAUSE_END}",
    rf"\b{_REPLY_SIZE}\b(?:-[a-z]+)?(?:[\s,]+(?!in\b|for\b|to\b|of\b|from\b|on\b|about\b|with\b|my\b)[a-z'-]+){{0,2}}[\s,]+{_REPLY}\b{_NOT_OTHERS}",
    rf"\b(?:write|draft|give|want|need|prefer|send|produce|make|like)\b(?:\s+(?!my\b|our\b)[a-z'-]+){{0,3}}\s+{_REPLY_SIZE}[\s,]+(?:[a-z]+[\s,]+)?(?:{_PIECE}|reads)\b{_NOT_OTHERS}",
    rf"\b{_REPLY}\s+(?:is|are|get|run|should\s+be|must\s+be)\s+(?:(?:too|often|usually|always|far|way|very|never)\s+)*{_SIZE}\b",
    rf"\b(?:{_REPLY}|tone|style|voice)(?:\s+(?:style|length))?\s*:(?:[^.;]*[\s,])?{_SIZE}(?=\s*(?:[,.;!]|$|and\b))|^(?:(?:reply|answer|response|preferred|ideal)\s+)?length\s*(?::|should\b)",
    rf"^(?:(?:very|really|nice and|always|not\s+too|nothing\s+too)\s+)?{_SIZE}\s*(?:[,.!]|$|and\s+[a-z-]+\s*(?:[,.!]|$|please\b)|but\b|please\b)|\bnothing\s+(?:too\s+)?long(?:er)?\b|\bnot\s+too\s+long\b",
    rf"\b(?:at most|at least|max(?:imum)?(?: of)?|no more than|not more than|never more than|fewer than|less than|more than|longer than|shorter than|under|below|within|up to|around|about|roughly|approximately|between|past|over|beyond|exceed)\s+{_AMOUNT}",
    rf"\b{_AMOUNT}\s*[,(]?\s*(?:max(?:imum)?|min(?:imum)?|at (?:the )?(?:most|very most|least)|tops|only|(?:is|are)\s+(?:enough|plenty|fine|ideal|perfect|all\s+i\s+need)|will do|(?:per|for (?:each|every|any|most))\s+[a-z]+)\b",
    rf"\b(?:answer|reply|respond|write|give|summari[sz]e|stick|expect|want|need|use|comment|(?:keep|limit)\s+{_WHOLE})\b(?:\s+(?!my\b|our\b)[a-z]+){{0,3}}?\s+(?:(?:in|to|with|using)\s+)?(?:just\s+|only\s+)?{_AMOUNT}(?!\s+(?:to|i|that|which|daily|from|for\s+my)\b)",
    rf"\bin\s+(?:just\s+|only\s+|about\s+)?{_AMOUNT}",
    rf"(?:^|[,:]\s*){_AMOUNT}\s*(?:[,.]|$)",
    rf"\b(?:single|{_COUNT})[\s-]+{_UNIT}\s+{_REPLY}\b|\bin\s+full\b(?=\s*(?:[.,;!]|$|and\b))|\bone[\s-]liners?\b(?!\s+(?:for|to|about|i)\b)",
)

# -- format -------------------------------------------------------------------

# A noun such as "lists" sets the format after a verb like "use". After "the", "my" or "our" it names one
# thing instead: "use the term list I paste".
_LAYOUT = (
    r"(?:\b(?:use|uses|using|no|not|never|avoid|without|prefer|like|love|hate|skip|drop|add|include|put|as|in|into|zero|any|more|fewer|less|easy\s+on|format\w*|with\s+an?|can't\s+(?:read|stand|see))\b"
    r"(?:[\s,]+(?!(?:the|my|our|his|her|their|this|that|for|about|at|on|from|of|who|where|when|with)\b)[a-z'-]+){0,3}?[\s,]+)"
)
# The same noun can open a clause: "tables are fine", "headings for long answers". "Tables, chairs and beds" isn't one.
_OPENS = r"(?:(?:^|[,:(]\s*|\b(?:and|but)\s+)(?:(?:clear|short|simple|numbered|bulleted|plenty\s+of|lots\s+of)\s+)?)"
_OPEN_END = (
    r"(?=\s*(?:[.;!)]|$|(?:are|is)\s+(?:fine|ok|okay|good|great|welcome|best|better|helpful|useful|allowed|encouraged|banned|forbidden|annoying|out|not|a\s+must)\b"
    r"|(?:please|only|welcome|for|when|where|whenever|if|over|instead|not|rather|everywhere|to\s+compare)\b))"
)
_OTHER_LISTS = "".join(
    rf"(?<!{kind} )"
    for kind in (
        "shopping", "mailing", "packing", "reading", "guest", "waiting", "price", "wish", "to-do", "contact", "term", "word",
        "source", "reference", "citation", "wine", "play", "stock", "grocery", "gift", "bucket", "christmas", "birthday", "set",
    )
)
_OTHER_TABLES = "".join(
    rf"(?<!{kind} )"
    for kind in ("dining", "kitchen", "coffee", "pool", "round", "league", "periodic", "times", "bedside", "oak", "wooden", "market")
)
_LISTS = rf"{_OTHER_LISTS}lists?\b(?!\s+(?:of|price|prices)\b)"
_TABLES = rf"{_OTHER_TABLES}tables?\b(?!\s+(?:tennis|football|manners|top|lamp|saw|legs?|reservations?|of|for\s+(?:two|three|four|six|eight))\b)"
_MARKUP = r"(?:bullets|(?:sub-?)?headings?|headers|subheads?|section\s+(?:titles?|headers?)|emojis?|emoticons?|smileys?|markdown|italics|underlining)\b"
_BOLD_AFTER = r"(?=\s*(?:[.,;!)]|$|for\b|on\b|only\b|when\b|or\b|so\b|type\b|text\b|everywhere\b|and\s+(?:italics?|headings?|lists?|bullets?)\b))"
_FORMAT = _any(
    r"\b(?:bullet(?:ed)?[\s-]?(?:points?|lists?)|bulleted|dot\s+points|point\s+form|plain\s+text|code\s+(?:blocks?|fences?)|fenced|backticks?|checklists?|tabular|tabulated?)\b",
    r"\b(?:no|not|never\s+use|avoid|without|skip|drop|or|stop\s+using)\s+(?:any\s+)?(?:hashtags|hashes|pound\s+signs|asterisks?|stars|symbols)\b|\bascii\s+(?:art|tables?|diagrams?)\b|\basterisks\b",
    r"\bwith\s+(?:(?:clear|short|simple|bold)\s+)?(?:bullets|headings|sections|emojis)\b",
    rf"{_LAYOUT}{_MARKUP}|{_OPENS}{_MARKUP}(?![^.;]*\b(?:are|is)\s+(?:my|our|part|what|how)\b)|\bunder\s+(?:(?:clear|short|simple)\s+)?headings\b",
    rf"\b(?:keep|leave)\s+(?:(?:the|any|all)\s+)?(?:{_MARKUP}|lists|tables|bold|symbols|asterisks)\s+out\b|\b(?:slide\s+deck|powerpoint|unformatted|monospaced?)\b|\bformatted\s+(?:as|like|in)\b|\bformat\s+(?:it|things|everything)\b",
    r"\b(?:q&a|table|outline|letter|script|memo)\s+(?:format|form)\b|\bas\s+an\s+outline\b|\bper\s+paragraph\b|\bnumber\s+them\b|\bcode\s+in\s+(?:a\s+)?(?:separate\s+)?blocks?\b",
    rf"{_LAYOUT}(?:prose|sections(?!\s+of\b)|html|xml|json|yaml|csv|columns(?!\s+of\b)|diagrams?|flowcharts?)\b|\b(?:in|use)\s+latex\b",
    rf"{_OPENS}(?:prose|sections|{_LISTS}|{_TABLES}){_OPEN_END}",
    r"\b(?:in|as|into|use|using)\s+(?:(?:short|clear|numbered|separate|simple)\s+)?points\b",
    rf"{_LAYOUT}{_LISTS}|\blist\s+(?:form(?:at)?|style)\b|\bmake\s+(?:an?\s+)?(?:numbered\s+|short\s+)?{_LISTS}",
    rf"{_LAYOUT}{_TABLES}|\b{_REPLY}\s+with\s+(?:{_LISTS}|{_TABLES})|\bside\s+by\s+side\b",
    rf"\b(?:use|using|in|no|not|avoid|without|with|stop\s+using)\s+(?:any\s+)?bold{_BOLD_AFTER}|\bin\s+bold\b(?!\s+(?:colou?rs?|prints?|patterns?|strokes?|shades?|red|blue|green|yellow|orange)\b)",
    r"\bbold\s+(?:(?:key|important|main|first|text|type|terms?)|(?:the|any|all|each|random|a\s+few)\s+(?:[a-z]+\s+)?(?:words?|names?|terms?|parts?|points?|text))\b",
    r"(?<!think )(?<!thinking )(?<!reason )\bstep[\s-]by[\s-]step\b|\bnumber(?:ed)?\s+(?:(?:the|your|each|every)\s+)?(?:steps?|points?|lists?|sections?|items)\b|\bone\s+(?:step|idea|point|item|thing)\s+per\s+line\b|\b(?:its|their|a)\s+(?:own|separate|new)\s+line\b(?!\s+of\b)|\bseparate\s+lines\b",
    r"\b(?:flowing|continuous|running)\s+(?:text|prose|paragraphs?)\b|\b(?:short|shorter|small|tiny)\s+(?:paragraphs|chunks)\b|\bparagraphs\s+(?:\w+\s+)?short\b|\bin\s+(?:full\s+|plain\s+|proper\s+|normal\s+)?paragraphs\b|\b(?:blank|empty)\s+lines?\b|\bline\s+breaks?\b|\bwhite\s?space\b",
    r"\b(?:walls?|blocks?)\s+of\s+text\b|\b(?:easy|easier|quick)\s+to\s+(?:skim|scan)\b|\b(?:skimm?|scann?)able\b",
    r"\b(?:break|split|divide)\s+(?:[a-z]+\s+){1,3}?(?:up\s+|down\s+)?into\s+(?:(?:small|smaller|short|shorter|clear|numbered|simple)\s+)?(?:steps|parts|sections|chunks|pieces|bullets|paragraphs|lists)\b",
    rf"\bformat\s+(?:(?:the|your|all|every)\s+)*{_REPLY}\b|\b(?:no|minimal|simple|plain|avoid|skip|without|light|heavy|fancy|rich|extra|your|any|zero)\s+(?:text\s+)?formatting\b|\b(?:simple|clean|plain|clear|same|reply|answer)\s+layout\b|^(?:layout|format|formatting)\s*:",
    rf"\b(?:lay|set)\s+(?:(?!my\b|our\b)[a-z']+\s+){{1,3}}?out\s+(?:as|in|like|with|clearly)\b|\blay\s+out\s+(?:(?:the|your|all|each|every)\s+)*(?:{_REPLY}|options|steps|information|facts)\b|\bstructure\s+(?:(?:your|each|every|all|the)\s+)+{_REPLY}\b|\bstructured\s+(?:{_REPLY}|as|into|like)\b",
)

# -- follow-ups ---------------------------------------------------------------

_END = r"(?<!the )(?<!very )(?<!\bi )(?<!we )(?<!they )\b(?:end|ends|ending|finish|finishes|finishing|close|closes|closing|conclude|concluding|wrap(?:ping)?\s+(?:things\s+)?up|sign(?:ing)?\s+off)\b(?!\s+(?:my|our)\b)"
# The end of a reply, and not the end of the month or of the user's street.
_AT_THE_END = (
    r"\b(?:at|in)\s+the\s+(?:very\s+)?end\b(?!\s+of\b(?!\s+(?:(?:the|your|each|every|any|all|an?|most)\s+)*(?:[a-z]+\s+)?"
    rf"(?:{_REPLY}|chats?|conversations?|lessons?|sessions?|chapters?|scenes?|them|it|that)\b))"
)
_ASK = r"(?:ask|asking|quiz|test\s+me|suggest|suggesting|offer|offering|propose|proposing|recommend|recommending|invite|inviting)"
_TASK = r"(?:questions?|exercises?|challenges?|tasks?|puzzles?|quiz(?:zes)?|prompts?|choices?|next\s+steps?)"
_TURN = rf"(?:{_REPLY}|{_PIECE}|topics?|sections?|chapters?|questions?|exercises?|corrections?|translations?|concepts?|rounds?|turns?|one)"
_NOT_WANTED = r"(?:no|not|never|skip|without|drop|avoid|cut|omit|stop|don't\s+(?:add|write|include|use|give\s+me)|zero|any|your)\s+(?:the\s+|any\s+|an?\s+|with\s+)*"
_FOLLOW_UPS = _any(
    r"(?<!me to )\bfollow[\s-]?ups?\b(?!\s+(?:on|with|emails?|appointments?|calls?|letters?|visits?|surgery|messages?|meetings?|care|treatment|to)\b)",
    rf"{_END}[^.;]{{0,30}}\b(?:with|by|on|in|asking|using)\b[^.;]{{0,40}}\b(?:{_ASK}|{_TASK}|offers?|suggestions?|recommendations?|invitations?|pleasantries)\b",
    rf"\b(?:{_ASK}|{_TASK})\b[^;]{{0,60}}{_AT_THE_END}",
    rf"{_AT_THE_END}[^;]{{0,40}}\b(?:{_ASK}|{_TASK}|check\s+in|tell\s+me\s+(?:what|one|two|three))\b|\bcheck\s+in\s+at\s+the\s+end\b",
    rf"\bafter\s+(?:each|every)\s+(?:[a-z]+\s+)?{_TURN},?\s+(?:always\s+|please\s+)?{_ASK}\b|\b(?:{_ASK}|{_TASK})\b[^;]{{0,40}}\bafter\s+(?:each|every)\s+(?:[a-z]+\s+)?{_TURN}\b|\bquiz\s+me\b",
    r"(?<!the )(?<!my )(?<!our )(?<!his )(?<!her )\bnext\s+steps?\b(?!\s+(?:of|in)\b)|\b(?:what|where|which)\s+(?:to|i\s+(?:can|could|should|might))\s+(?:[a-z]+\s+){1,3}next\b|\b(?:ask|read|try|explore|learn|study)\s+(?:about\s+)?next\b|\bfurther\s+reading\b",
    r"\b(?:need|want|know|with|there's|is\s+there)\s+anything\s+else\b|\b(?:need|want)\s+(?:any\s+)?(?:more|extra|further)\s+help\b",
    r"\bask(?:ing)?\s+(?:me\s+)?(?:if|whether)\s+(?:i(?:'d)?\s+(?:(?:would|still)\s+)?(?:(?:want|like|need)\s+(?:more|to\b|any|further|another|help|the\s+next|extra)|understood|understand|followed|got\s+it)|i'm\s+ready|(?:that|it|this)(?:'s|\s+is|\s+was|\s+all)?\s+(?:helps?|helped|helpful|clear|enough|ok|okay|makes?\s+sense|made\s+sense))\b",
    r"\bcheck\s+(?:(?:(?:that|whether|if)\s+)?i(?:'ve)?\s+(?:understood|understand|followed|follow|got\s+it|want\s+(?:more|the\s+next|to))|my\s+understanding)\b|\bprompt\s+me\s+(?:for|to)\b|\bone\s+(?:[a-z]+\s+)?question\s+(?:that|at\s+a\s+time)\b",
    r"\boffer(?:ing|s)?\s+(?:to\b|(?:any\s+)?(?:more|extra|further|other|additional)\b)|\boffers?\s+of\s+(?:more|further|extra|help)\b|\binvit(?:e|ing)\s+(?:me\s+(?:to|back)\b|more|further)",
    r"\b(?:do|would)\s+you\s+(?:want|like)\s+me\s+to\b|\bif\s+i(?:'d)?\s+(?:want|like)\s+you\s+to\b|[\"'(“‘](?:do\s+you\s+)?want\s+me\s+to\b|[\"'(“‘]let\s+me\s+know\b|\bhope\s+(?:this|that|it)\s+helps\b|\bfeel\s+free\s+to\s+ask\b",
    rf"\b{_NOT_WANTED}(?:[a-z]+\s+)?(?:sign-?offs?|outros?|(?:extra|further)\s+(?:offers?|questions?|suggestions?)|(?:closing|final|last|parting|trailing)\s+(?:lines?|remarks?|questions?|offers?|pleasantries|suggestions?))\b(?!\s+(?:of|i)\b)|\bclosing\s+(?:remarks?|questions?|pleasantries)\b|\bleave\s+it\s+(?:there|at\s+that)\b",
    r"\bstop\s+(?:when|once|after)\s+(?:you(?:'ve|\s+have)?\s+)?(?:answer|answered|answering|done|finished)\b|\b(?:once|when)\s+you(?:'ve|'re|\s+have|\s+are)?\s+(?:answered|finished|done)\b[^.;]{0,20}\bstop\b",
    r"\bstop\s+(?:offering|asking\s+(?:me\s+)?(?:if|whether|questions))\b|\banything\s+else\s*\?|[\"'(“‘]would\s+you\s+like\b|\bask(?:ing)?\s+(?:me\s+)?what\s+i\s+(?:want\s+to\s+)?do\s+next\b|\bwhat\s+do\s+you\s+do(?:\s+next)?\s*\?",
    r"\b(?:check|check\s+in|ask|pause)\b[^.;]{0,40}\bbefore\s+(?:moving|going|we\s+(?:move|go)|you\s+(?:move|go|continue)|continuing|the\s+next)\b",
    r"\bleave\s+me\s+with\s+(?:an?|one|two|three|some|something)\b|\b(?:keep|keeps|keeping)\s+(?:the|our)\s+(?:chat|conversation|discussion|dialogue)\s+(?:going|alive|flowing)\b|\bask\s+me\s+(?:something|a\s+question|one\s+question|questions?)\s+(?:back|in\s+return)\b",
    r"\b(?:suggest|offer|recommend|propose|mention|list|give)\b[^.;]{0,20}\brelated\s+(?:topics?|questions?|ideas|subjects?)\b",
)


@lru_cache(maxsize=16)
def governed_dimensions(body: str) -> frozenset[Dimension]:
    """The dimensions this text governs. Pure, and empty for text that governs none."""
    found: set[Dimension] = set()
    for sentence in _instructions(body):
        if Dimension.LENGTH not in found and _LENGTH.search(_PART_LENGTH.sub(" ", sentence)):
            found.add(Dimension.LENGTH)
        if Dimension.FORMAT not in found and _FORMAT.search(sentence):
            found.add(Dimension.FORMAT)
        if Dimension.FOLLOW_UPS not in found and _FOLLOW_UPS.search(sentence):
            found.add(Dimension.FOLLOW_UPS)
    return frozenset(found)
