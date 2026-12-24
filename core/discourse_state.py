"""
Lightweight per-session discourse state (active topic + referent tracking).

Pure functions; no Qt, no LanceDB, no I/O.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any, Literal, Optional

from core.discourse_patterns import (
    has_possessive_anaphor,
    is_deictic_prompt,
    is_deictic_topic_phrase,
    is_source_name,
    question_after_frame,
    strip_source_venue_phrases,
)
from core.discourse_prompt_rewrite import validate_stored_discourse_topic
from core.discourse_referent_policy import (
    EntityAspectParse,
    extract_entity_and_aspect,
    should_replace_referent,
    validate_referent_candidate,
)

from core.discourse_types import ReferentSource, TopicType

_GAME_HINTS = re.compile(
    r"\b(game|video game|roguelike|deckbuilder|playthrough|boss fight|card game)\b",
    re.I,
)
# "verify that dark matter exists": ``that`` introduces a clause, not a back-reference.
_VERIFY_CLAUSE_CAPTURE = re.compile(
    r"\b(?:check|verify|confirm|validate|fact[\s-]?check|double[\s-]?check|make\s+sure)\s+"
    r"(?:that|whether|if)\s+"
    r"(?!(?:this|that|it|its|they|them|these|those|he|she|his|her|their|the\s+same)\b)"
    r"(.{3,160}?)\s*[?.!]*$",
    re.I,
)
_ABOUT_CAPTURE = re.compile(
    r"\b(?:about|regarding|on)\s+(.{2,80}?)(?:\?|$|\.)",
    re.I,
)
_WHAT_IS_CAPTURE = re.compile(
    r"\b(?:what(?:'s|\s+is)|who(?:'s|\s+is)|tell me about|do you know about)\s+(.+?)\??\s*$",
    re.I,
)
_QUOTED = re.compile(r'"([^"]{2,120})"|\'([^\']{2,120})\'')
_TITLE_CASE = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b")
# Names with internal articles: Slay the Spire, Legend of Zelda, The Witcher
_PROPER_NAME = re.compile(
    r"\b((?:The\s+)?[A-Z][a-z0-9]+"
    r"(?:\s+(?:the|of|and)\s+[A-Za-z][a-z0-9]+|\s+[A-Z][a-z0-9]+)+)\b"
)
# Plan S27 (cause 1): a sentence-initial auxiliary, modal, wh-word or connective is
# capitalised by its position, not because it belongs to a name. "Is the second one
# stable?" gave the topic "Is the second", and "Does Apple make laptops?" gave
# "Does Apple". The word (and a "the" after it) is dropped; what is left counts
# only if it still starts with a capital, which is then real evidence of a name.
_LEAD_FUNCTION_WORDS = frozenset(
    "is are was were am do does did can could will would shall should may might must "
    "has have had what which who whom whose when where why how and but or so also then".split()
)


def _name_candidates(pattern: re.Pattern[str], text: str) -> list[str]:
    """``pattern``'s matches in ``text`` without a leading function word."""
    out: list[str] = []
    for match in pattern.findall(text or ""):
        words = match.split()
        if words and words[0].lower() in _LEAD_FUNCTION_WORDS:
            words = words[1:]
            if words and words[0].lower() == "the":
                words = words[1:]
            if not words or not words[0][:1].isupper():
                continue
        out.append(" ".join(words))
    return out


_LIST_INTRODUCER = re.compile(
    r"\b(?:such as|like|including|featuring|e\.g\.|for example)\s+",
    re.I,
)
_FIRST_SENTENCE_SUBJECT = re.compile(
    r"^([A-Z][a-zA-Z''\u2019-]+)\s+is\b",
)
_TOPIC_CHANGE = re.compile(
    r"\b(?:let'?s talk about|switch(?:ing)? to|change topic to|new topic:?)\s+(.{2,80})",
    re.I,
)
_WHY_CAPTURE = re.compile(
    r"^\s*why\s+(?:do|does|is|are|can|could|would|will)\s+(.+?)\??\s*$",
    re.I,
)
_HOW_WORKS_CAPTURE = re.compile(
    r"^\s*how\s+(?:do|does)\s+(.+?)\s+work\??\s*$",
    re.I,
)
_HOW_CAPTURE = re.compile(
    r"^\s*how\s+(?:do|does|can|could|would|will)\s+(.+?)\??\s*$",
    re.I,
)
_SINGLE_PROPER_REFERENT = re.compile(
    r"^([A-Z][a-zA-Z''\u2019-]{1,50})[.!?]?$"
)
_CAPITAL_OF_HINT = re.compile(r"\bcapital\s+of\b", re.I)
_CITY_HINT = re.compile(r"\b(?:city|cities|town)\b", re.I)


@dataclass(frozen=True)
class DiscourseState:
    active_topic: Optional[str] = None
    topic_type: TopicType = "unknown"
    active_aspect: Optional[str] = None
    active_referent: Optional[str] = None
    referent_type: TopicType = "unknown"
    referent_source: ReferentSource = "none"
    referent_confidence: float = 0.0
    last_explicit_turn_index: int = -1
    confidence: float = 0.0
    # Plan S6: conversation subject kept apart from the current turn's facet
    # (``core.discourse_subject``). The web and retrieval text read these; since
    # plan S28 (D65) routing and the prompt hints read ``continued_subject()``.
    # ``active_topic`` keeps its legacy value (it can hold a facet such as
    # "hotels there", or the turn's own words).
    subject: Optional[str] = None
    facet: Optional[str] = None
    subject_relation: str = "no_prior"
    # Plan S27 (V92): the referent is what a who-question asked about ("Who wrote
    # Pride and Prejudice?"). Its maker is in the answer, so "he" / "she" do not
    # stand for it; "it" / "its" still do.
    referent_asked_who: bool = False

    def continued_subject(self) -> Optional[str]:
        """The tracked subject when the current turn continues it, else ``None`` (plan S28, D65)."""
        from core.discourse_subject import RELATION_CONTINUATION

        subject = (self.subject or "").strip()
        if subject and self.subject_relation == RELATION_CONTINUATION:
            return subject
        return None

    def salience_anchor(self) -> Optional[str]:
        """Prefer resolved referent over the continued subject for prompt injection."""
        ref = (self.active_referent or "").strip()
        if ref:
            return ref
        topic = self.continued_subject() or ""
        if topic and not is_deictic_topic_phrase(topic):
            return topic
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "discourse_topic": self.active_topic,
            "discourse_topic_type": self.topic_type,
            "discourse_aspect": self.active_aspect,
            "discourse_topic_confidence": round(self.confidence, 3),
            "discourse_last_explicit_turn_index": self.last_explicit_turn_index,
            "discourse_referent": self.active_referent,
            "discourse_referent_type": self.referent_type,
            "discourse_referent_source": self.referent_source,
            "discourse_referent_confidence": round(self.referent_confidence, 3),
            "discourse_subject": self.subject,
            "discourse_facet": self.facet,
            "discourse_subject_relation": self.subject_relation,
        }


def _infer_topic_type(topic: str, context: str = "") -> TopicType:
    blob = f"{topic} {context}".lower()
    if _GAME_HINTS.search(blob):
        return "game"
    if re.search(r"\b(project|task|todo|implement|build|fix)\b", blob):
        return "task"
    if re.search(r"\b(concept|idea|theory|principle|algorithm)\b", blob):
        return "concept"
    if topic and topic[0].isupper():
        return "entity"
    return "unknown"


def _infer_referent_type(
    referent: str,
    *,
    prior_user: str = "",
    current_prompt: str = "",
    assistant_context: str = "",
) -> TopicType:
    ctx = f"{prior_user} {current_prompt} {assistant_context}"
    if _CAPITAL_OF_HINT.search(ctx) or _CITY_HINT.search(ctx):
        return "city"
    return _infer_topic_type(referent, ctx)


def _normalize_concept_subject(subject: str) -> Optional[str]:
    s = (subject or "").strip(" .?!")
    if len(s) < 3:
        return None
    return s[:120]


# Trailing "?>", "!", "," … but not an abbreviation's period ("the U.S.").
_TOPIC_TRAILING_JUNK = re.compile(r"(?:[\s?!,;:<>]|(?<![A-Z])\.)+$")


# "Apply the skill to the attached document." names no topic. The composer writes it for the user (user instructions
# plan, U25), and as the topic it told the model that "this" in "Make this shorter" meant "Apply the skill".
_SKILL_REQUEST = re.compile(
    r"^(?:@\[[^\]]*\]\s*)*(?:please\s+)?(?:apply|use)\s+(?:the|this|that|these|both|my)\s+skills?"
    r"(?=\s*(?:[.!]|$|to\b|on\b|for\b|with\b))",
    re.I,
)


def _extract_topic_from_text(text: str) -> tuple[Optional[str], TopicType]:
    if _SKILL_REQUEST.match((text or "").strip()):
        return None, "unknown"
    topic, topic_type = _extract_topic_candidate(text)
    if topic:
        # "What is actor-network theory?>" kept "?>" in the topic (plan S6).
        topic = _TOPIC_TRAILING_JUNK.sub("", topic) or None
    if topic and is_source_name(topic):
        stripped = strip_source_venue_phrases(text)
        if stripped and stripped != (text or "").strip():
            topic, topic_type = _extract_topic_candidate(stripped)
        if topic and is_source_name(topic):
            return None, "unknown"
    return topic, topic_type


def _extract_topic_candidate(text: str) -> tuple[Optional[str], TopicType]:
    s = (text or "").strip()
    if not s:
        return None, "unknown"

    m = _VERIFY_CLAUSE_CAPTURE.search(s)
    if m:
        topic = strip_source_venue_phrases(m.group(1)).strip(" .?!")
        if len(topic) >= 3 and not is_source_name(topic):
            return topic[:120], _infer_topic_type(topic, s)

    parsed = extract_entity_and_aspect(s)
    if parsed.entity and parsed.aspect:
        return parsed.aspect[:120], parsed.topic_type

    m = _TOPIC_CHANGE.search(s)
    if m:
        topic = m.group(1).strip(" .?!")
        return topic[:120] or None, _infer_topic_type(topic, s)

    for q in _QUOTED.findall(s):
        topic = (q[0] or q[1] or "").strip()
        if topic:
            return topic[:120], _infer_topic_type(topic, s)

    m = _ABOUT_CAPTURE.search(s)
    if m:
        topic = m.group(1).strip(" .?!")
        if topic and len(topic) >= 2:
            return topic[:120], _infer_topic_type(topic, s)

    m = _WHAT_IS_CAPTURE.search(s)
    if m:
        topic = m.group(1).strip(" .?!")
        if topic and len(topic) >= 2:
            return topic[:120], _infer_topic_type(topic, s)

    m = _WHY_CAPTURE.search(s)
    if m:
        topic = _normalize_concept_subject(m.group(1))
        if topic:
            return topic, "concept"

    m = _HOW_WORKS_CAPTURE.search(s)
    if m:
        topic = _normalize_concept_subject(m.group(1))
        if topic:
            return topic, "concept"

    m = _HOW_CAPTURE.search(s)
    if m:
        topic = _normalize_concept_subject(m.group(1))
        if topic:
            return topic, "concept"

    names = _name_candidates(_PROPER_NAME, s)
    if names:
        topic = max(names, key=len).strip()
        return topic[:120], _infer_topic_type(topic, s)

    titles = _name_candidates(_TITLE_CASE, s)
    if titles:
        topic = max(titles, key=len)
        return topic[:120], _infer_topic_type(topic, s)

    return None, "unknown"


def _strip_list_clause(text: str) -> str:
    """Remove list-example tails so NER does not latch onto enumeration items."""
    s = (text or "").strip()
    m = _LIST_INTRODUCER.search(s)
    if m:
        return s[: m.start()].strip(" ,;:")
    return s


def extract_assistant_referent(content: str) -> Optional[str]:
    """Extract a primary entity referent from a short assistant answer."""
    s = (content or "").strip()
    if not s:
        return None
    first = re.split(r"[.!?\n]", s, maxsplit=1)[0].strip()
    if not first:
        return None

    m = _SINGLE_PROPER_REFERENT.match(first)
    if m:
        candidate = m.group(1).strip()[:120]
        usable, _ = validate_referent_candidate(
            candidate, assistant_text=s, source="assistant_answer"
        )
        if usable:
            return candidate

    subject = _FIRST_SENTENCE_SUBJECT.match(first)
    if subject:
        candidate = subject.group(1).strip()[:120]
        usable, _ = validate_referent_candidate(
            candidate, assistant_text=s, source="assistant_answer"
        )
        if usable:
            return candidate

    scan = _strip_list_clause(first)
    names = _name_candidates(_PROPER_NAME, scan)
    if names:
        candidate = max(names, key=len).strip()[:120]
        usable, _ = validate_referent_candidate(
            candidate, assistant_text=s, source="assistant_answer"
        )
        if usable:
            return candidate

    titles = _name_candidates(_TITLE_CASE, scan)
    if titles:
        candidate = max(titles, key=len).strip()[:120]
        usable, _ = validate_referent_candidate(
            candidate, assistant_text=s, source="assistant_answer"
        )
        if usable:
            return candidate

    return None


def _assistant_topic_hint(content: str) -> tuple[Optional[str], TopicType]:
    s = (content or "").strip()
    if not s:
        return None, "unknown"
    first = re.split(r"[.!?\n]", s, maxsplit=1)[0]
    topic, ttype = _extract_topic_from_text(first)
    if topic and validate_stored_discourse_topic(topic):
        return topic, ttype
    scan = _strip_list_clause(first)
    names = _name_candidates(_PROPER_NAME, scan)
    if names:
        topic = names[0].strip()
        if validate_stored_discourse_topic(topic):
            return topic[:120], _infer_topic_type(topic, first)
    titles = _name_candidates(_TITLE_CASE, scan)
    if titles:
        topic = titles[0]
        if validate_stored_discourse_topic(topic):
            return topic[:120], _infer_topic_type(topic, first)
    return None, "unknown"


def _last_assistant_before_current(turns: list[dict[str, Any]]) -> tuple[Optional[str], str]:
    """Return (assistant_content, preceding_user_content) before the last user turn."""
    if not turns:
        return None, ""
    end = len(turns)
    if str(turns[-1].get("role", "")).lower() == "user":
        end -= 1
    prior_user = ""
    for i in range(end - 1, -1, -1):
        role = str(turns[i].get("role", "")).lower()
        content = str(turns[i].get("content") or "").strip()
        if role == "assistant" and content:
            for j in range(i - 1, -1, -1):
                if str(turns[j].get("role", "")).lower() == "user":
                    prior_user = str(turns[j].get("content") or "").strip()
                    break
            return content, prior_user
    return None, ""


def _user_history_texts(history: list[dict[str, Any]]) -> tuple[str, ...]:
    return tuple(
        str(msg.get("content") or "").strip()
        for msg in history
        if str(msg.get("role", "")).lower() == "user" and str(msg.get("content") or "").strip()
    )


def _referent_from_assistant_content(
    asst_content: str,
    *,
    prior_user: str = "",
    current_prompt: str = "",
    user_history: tuple[str, ...] = (),
) -> tuple[Optional[str], TopicType, ReferentSource, float]:
    from core.discourse_answer_patterns import extract_referent_from_assistant_answer

    match = extract_referent_from_assistant_answer(
        asst_content, user_prompt=prior_user
    )
    if match:
        return match.referent, match.referent_type, "assistant_pattern", match.confidence

    referent = extract_assistant_referent(asst_content)
    if referent:
        usable, _ = validate_referent_candidate(
            referent,
            user_prompt=prior_user,
            user_message=current_prompt,
            assistant_text=asst_content,
            source="assistant_answer",
            user_history=user_history,
        )
        if usable:
            return (
                referent,
                _infer_referent_type(
                    referent,
                    prior_user=prior_user,
                    current_prompt=current_prompt,
                    assistant_context=asst_content,
                ),
                "assistant_answer",
                0.80,
            )
    return None, "unknown", "none", 0.0


def _resolve_referent_from_history(
    history: list[dict[str, Any]],
    prior: DiscourseState,
    current_prompt: str,
    current_idx: int,
) -> tuple[Optional[str], TopicType, ReferentSource, float]:
    user_history = _user_history_texts(history)

    # Prefer sticky prior entity over fresh assistant NER.
    if prior.active_referent and prior.last_explicit_turn_index >= 0:
        gap = current_idx - prior.last_explicit_turn_index
        if gap <= 6:
            usable, _ = validate_referent_candidate(
                prior.active_referent,
                user_message=current_prompt,
                source=prior.referent_source,
                user_history=user_history,
            )
            if usable:
                return (
                    prior.active_referent,
                    prior.referent_type,
                    prior.referent_source if prior.referent_source != "none" else "prior_session",
                    prior.referent_confidence or prior.confidence,
                )

    asst_content, prior_user = _last_assistant_before_current(history)
    if asst_content:
        referent, rtype, source, ref_conf = _referent_from_assistant_content(
            asst_content,
            prior_user=prior_user,
            current_prompt=current_prompt,
            user_history=user_history,
        )
        if referent:
            allow, _ = should_replace_referent(
                prior, referent, source, ref_conf, user_prompt=current_prompt
            )
            if allow:
                return referent, rtype, source, ref_conf

    if (
        prior.active_topic
        and not is_deictic_topic_phrase(prior.active_topic)
        and prior.last_explicit_turn_index >= 0
    ):
        gap = current_idx - prior.last_explicit_turn_index
        if gap <= 6:
            rtype: TopicType = prior.referent_type if prior.active_referent else prior.topic_type
            entity = (prior.active_referent or prior.active_topic or "").strip()
            if entity and rtype in ("entity", "game", "city", "person", "org"):
                return entity, rtype, "prior_session", prior.referent_confidence or prior.confidence

    for i in range(len(history) - 2, -1, -1):
        msg = history[i]
        if str(msg.get("role", "")).lower() != "user":
            continue
        content = str(msg.get("content") or "")
        parsed = extract_entity_and_aspect(content)
        if parsed.entity:
            etype = parsed.topic_type
            if etype in ("entity", "game", "city", "person", "org"):
                return parsed.entity, etype, "history_scan", 0.75
        topic, ttype = _extract_topic_from_text(content)
        if topic and not is_deictic_topic_phrase(topic):
            if i + 1 < len(history) and str(history[i + 1].get("role", "")).lower() == "assistant":
                asst = str(history[i + 1].get("content") or "")
                atype = _infer_topic_type(topic, asst)
                if atype != "unknown":
                    ttype = atype
            if ttype in ("entity", "game", "city", "person", "org"):
                return topic, ttype, "history_scan", 0.70

    return None, "unknown", "none", 0.0


def _state_with_entity_aspect(
    *,
    entity: str,
    aspect: Optional[str],
    entity_type: TopicType,
    last_explicit_turn_index: int,
    confidence: float,
    referent_source: ReferentSource = "user_question",
    referent_confidence: float = 0.0,
) -> DiscourseState:
    ent = (entity or "").strip()[:120]
    asp = (aspect or "").strip()[:120] or None
    topic = asp or ent
    ttype = entity_type if asp else entity_type
    ref_source: ReferentSource = "none"
    ref_conf = 0.0
    active_referent: Optional[str] = None
    referent_type: TopicType = "unknown"
    if entity_type in ("entity", "game", "city", "person", "org"):
        active_referent = ent
        referent_type = entity_type
        ref_source = referent_source
        ref_conf = referent_confidence or confidence
    return DiscourseState(
        active_topic=topic,
        topic_type=ttype,
        active_aspect=asp,
        active_referent=active_referent,
        referent_type=referent_type,
        referent_source=ref_source,
        referent_confidence=ref_conf,
        last_explicit_turn_index=last_explicit_turn_index,
        confidence=confidence,
    )


def _state_with_topic(
    topic: str,
    ttype: TopicType,
    *,
    last_explicit_turn_index: int,
    confidence: float,
    referent_source: ReferentSource = "user_question",
    referent_confidence: float = 0.0,
    active_aspect: Optional[str] = None,
    entity_override: Optional[str] = None,
    entity_type_override: Optional[TopicType] = None,
) -> DiscourseState:
    if entity_override:
        return _state_with_entity_aspect(
            entity=entity_override,
            aspect=active_aspect or topic,
            entity_type=entity_type_override or ttype,
            last_explicit_turn_index=last_explicit_turn_index,
            confidence=confidence,
            referent_source=referent_source,
            referent_confidence=referent_confidence,
        )

    active_referent: Optional[str] = None
    referent_type: TopicType = "unknown"
    ref_source: ReferentSource = "none"
    ref_conf = 0.0
    if ttype in ("entity", "game", "city", "person", "org"):
        active_referent = topic
        referent_type = ttype
        ref_source = referent_source
        ref_conf = referent_confidence or confidence
    return DiscourseState(
        active_topic=topic,
        topic_type=ttype,
        active_aspect=active_aspect,
        active_referent=active_referent,
        referent_type=referent_type,
        referent_source=ref_source,
        referent_confidence=ref_conf,
        last_explicit_turn_index=last_explicit_turn_index,
        confidence=confidence,
    )


def promote_referent_after_assistant(
    *,
    user_prompt: str,
    assistant_text: str,
    prior: DiscourseState | None,
) -> DiscourseState:
    """
    Promote a focal referent after an assistant answer (post-turn cache update).
    """
    prior = prior or DiscourseState()
    asst = (assistant_text or "").strip()
    if not asst:
        return prior

    referent, rtype, source, ref_conf = _referent_from_assistant_content(
        asst,
        prior_user=user_prompt,
        current_prompt=user_prompt,
        user_history=(user_prompt,),
    )
    if not referent:
        return prior

    allow, reject_reason = should_replace_referent(
        prior, referent, source, ref_conf, user_prompt=user_prompt
    )
    if not allow:
        from core.discourse_telemetry import log_discourse_referent_rejected

        log_discourse_referent_rejected(
            candidate=referent,
            candidate_source=source,
            reject_reason=reject_reason,
            prior_referent=prior.active_referent or "",
            user_prompt_preview=user_prompt,
            assistant_preview=asst,
        )
        return prior

    preserved_topic = prior.active_topic
    preserved_aspect = prior.active_aspect
    if preserved_topic and is_deictic_topic_phrase(preserved_topic):
        preserved_topic = None

    topic_type = prior.topic_type
    if not preserved_topic and _CAPITAL_OF_HINT.search(user_prompt):
        topic_type = "city"

    return DiscourseState(
        active_topic=preserved_topic or prior.active_aspect or referent,
        topic_type=topic_type if preserved_topic else rtype,
        active_aspect=preserved_aspect,
        active_referent=referent,
        referent_type=rtype,
        referent_source=source,
        referent_confidence=ref_conf,
        last_explicit_turn_index=prior.last_explicit_turn_index,
        confidence=max(prior.confidence, ref_conf),
    )


def _explicit_state_from_prompt(
    current: str,
    current_idx: int,
    parsed: EntityAspectParse,
    explicit: Optional[str],
    etype: TopicType,
) -> DiscourseState:
    if parsed.entity and parsed.aspect:
        return _state_with_entity_aspect(
            entity=parsed.entity,
            aspect=parsed.aspect,
            entity_type=parsed.topic_type,
            last_explicit_turn_index=current_idx,
            confidence=0.85,
            referent_source="user_question",
            referent_confidence=0.85,
        )
    return _state_with_topic(
        explicit or "",
        etype,
        last_explicit_turn_index=current_idx,
        confidence=0.85,
        referent_source="user_question",
        referent_confidence=0.85,
    )


def _aspect_from_deictic_prompt(current: str, prior: DiscourseState) -> Optional[str]:
    m = re.search(
        r"\b(?:its|their|his|her|your|our)\s+(.+?)\??\s*$",
        (current or "").strip(),
        re.I,
    )
    if m:
        aspect = m.group(1).strip(" .?!")[:120]
        if aspect and len(aspect) >= 2:
            return aspect
    return prior.active_aspect


def update_discourse_state(
    history: list[dict[str, Any]],
    prior: DiscourseState | None,
    current_prompt: str,
) -> DiscourseState:
    """
    Derive active topic/referent from explicit mentions, prior context, or history.

    Also records the conversation subject / facet / relation for the current
    turn (plan S6, ``core.discourse_subject.track_subject``).
    """
    from core.discourse_subject import track_subject

    state = _update_topic_and_referent(history, prior, current_prompt)
    track = track_subject(history, current_prompt)
    return replace(
        state,
        subject=track.subject,
        facet=track.facet,
        subject_relation=track.relation,
        referent_asked_who=_referent_asked_who(history, current_prompt, state.active_referent),
    )


def _referent_asked_who(history: list[dict[str, Any]], current_prompt: str, referent: Optional[str]) -> bool:
    """The latest earlier user turn naming ``referent`` asks who made it (plan S27, V92)."""
    from core.discourse_subject import _WHO_Q, clean_turn, mentions_subject

    if not referent:
        return False
    current = " ".join((current_prompt or "").split())
    users = [
        str(m.get("content") or "")
        for m in history or []
        if isinstance(m, dict) and str(m.get("role", "")).lower() == "user"
    ]
    if users and " ".join(users[-1].split()) == current:
        users = users[:-1]
    for text in reversed(users):
        if mentions_subject(text, referent):
            return bool(_WHO_Q.match(clean_turn(text)))
    return False


def _update_topic_and_referent(
    history: list[dict[str, Any]],
    prior: DiscourseState | None,
    current_prompt: str,
) -> DiscourseState:
    prior = prior or DiscourseState()
    turns = list(history or [])
    current_idx = len(turns) - 1 if turns else -1
    # Plan S66 (B1, D155): a forward frame ("Answer this one in English: …") is an aside.
    current = question_after_frame(current_prompt)

    parsed = extract_entity_and_aspect(current)
    explicit, etype = _extract_topic_from_text(current)
    if (
        explicit
        and not is_deictic_topic_phrase(explicit)
        and not has_possessive_anaphor(explicit)
    ):
        return _explicit_state_from_prompt(current, current_idx, parsed, explicit, etype)

    if parsed.entity and parsed.aspect and not is_deictic_prompt(current):
        return _explicit_state_from_prompt(current, current_idx, parsed, explicit, etype)

    deictic_turn = bool(
        explicit and (is_deictic_topic_phrase(explicit) or has_possessive_anaphor(explicit))
    ) or is_deictic_prompt(current)
    if deictic_turn:
        referent, rtype, ref_source, ref_conf = _resolve_referent_from_history(
            turns, prior, current, current_idx
        )
        if referent:
            preserved_topic = prior.active_topic
            if preserved_topic and is_deictic_topic_phrase(preserved_topic):
                preserved_topic = None
            aspect = _aspect_from_deictic_prompt(current, prior)
            active_topic = aspect or preserved_topic or referent
            topic_type = prior.topic_type if preserved_topic or aspect else rtype
            return DiscourseState(
                active_topic=active_topic,
                topic_type=topic_type,
                active_aspect=aspect,
                active_referent=referent,
                referent_type=rtype,
                referent_source=ref_source,
                referent_confidence=ref_conf,
                last_explicit_turn_index=prior.last_explicit_turn_index,
                confidence=max(0.80, ref_conf),
            )

    if prior.active_topic and prior.last_explicit_turn_index >= 0:
        gap = current_idx - prior.last_explicit_turn_index
        if gap <= 6:
            decay = max(0.35, prior.confidence - 0.04 * max(0, gap - 1))
            return replace(prior, confidence=decay)

    for i in range(len(turns) - 2, -1, -1):
        msg = turns[i]
        role = str(msg.get("role", "")).lower()
        content = str(msg.get("content") or "")
        if role == "user":
            user_parsed = extract_entity_and_aspect(content)
            if user_parsed.entity and user_parsed.aspect:
                return _state_with_entity_aspect(
                    entity=user_parsed.entity,
                    aspect=user_parsed.aspect,
                    entity_type=user_parsed.topic_type,
                    last_explicit_turn_index=i,
                    confidence=0.70,
                    referent_source="user_question",
                    referent_confidence=0.75,
                )
            topic, ttype = _extract_topic_from_text(content)
            if topic and not is_deictic_topic_phrase(topic):
                if i + 1 < len(turns) and str(turns[i + 1].get("role", "")).lower() == "assistant":
                    asst = str(turns[i + 1].get("content") or "")
                    atype = _infer_topic_type(topic, asst)
                    if atype != "unknown":
                        ttype = atype
                return _state_with_topic(
                    topic,
                    ttype,
                    last_explicit_turn_index=i,
                    confidence=0.70,
                )
        elif role == "assistant":
            topic, ttype = _assistant_topic_hint(content)
            if topic:
                return _state_with_topic(
                    topic,
                    ttype,
                    last_explicit_turn_index=i,
                    confidence=0.55,
                )

    return DiscourseState()
