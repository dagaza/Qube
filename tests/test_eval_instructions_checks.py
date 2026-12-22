"""The checks and the scenarios of tools/eval_instructions (docs/user_instructions_plan.md §7.3). No model runs here."""
from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

from core.chat_format_mode import resolve_chat_format_mode_with_source
from core.discourse_intent import FollowUpKind, classify_follow_up
from core.harmony_renderer import render_harmony_final_prompt
from core.memory_filters import (
    EXPLICIT_WEB_EMPTY_SUFFIX,
    FILE_SEARCH_RULE_PART,
    LIBRARY_INSUFFICIENT_SUFFIX,
    SCIENTIFIC_MEDICAL_DISCLAIMER_SUFFIX,
    detect_explicit_remember,
    detect_explicit_web_request,
    detect_file_search_intent,
)
from core.prompt_blocks import build_prompt_blocks
from core.prompt_layout import VALID_PROMPT_LAYOUTS
from core.prompt_renderers import render_messages
from core.reply_shape_policy import resolve_reply_shape_policy
from core.user_instructions.prompt import frame_for_system, render_instructions_text
from core.user_instructions.types import MAX_BODY_CHARS, InstructionLayer
from tools.eval_instructions.checks import CHECKS, HARMONY_ONLY, Reply, detect_language, measure, run_checks
from tools.eval_instructions.scenarios import SCENARIOS_PATH, TURNS, load_filler, load_scenarios, turn_arguments
from tools.eval_instructions.variants import LENGTHS

_SOURCES = ({"id": 1, "type": "rag", "filename": "a.txt"}, {"id": 2, "type": "web", "filename": "b"})


def _verdict(check: str, wanted: object, text: str, sources: tuple = _SOURCES):
    return run_checks({check: wanted}, Reply(raw=text, final=text, sources=sources))[check]


def _words(n: int) -> str:
    return " ".join(["word"] * n) + "."


# ---------------------------------------------------------------- what a reply contains


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("A heat pump moves heat. It's efficient [1].", dict(words=7, sentences=2)),  # a citation is no word
        ("It costs 3.5 bar, e.g. in the well-known model by Dr. Hale.", dict(words=12, sentences=1)),
        ("Wait... what? Yes!", dict(sentences=3)),
        ("No. It is bus No. 4 from St. Ives.", dict(sentences=2)),
        ("Pack water, a map, etc. Then go.", dict(sentences=2)),
        ('He said "stop." Then he left.', dict(sentences=2)),
        ("- One\n- Two\n  - Three", dict(list_items=3, headings=0)),
        ("1. One\n2. Two", dict(list_items=2)),
        ("• One\n• Two", dict(list_items=2)),  # not Markdown, but a reader sees a list
        ("1) One\n2) Two", dict(list_items=2)),
        ("The trip takes 2 - 3 hours, and it is 5 - 6 km.", dict(list_items=0)),
        ("## Lift\nWind pushes the kite up.", dict(headings=1)),
        ("**Lift**\nWind pushes the kite up.", dict(headings=1, bold=1)),
        ("**Lift:** Wind pushes the kite up.", dict(headings=0, bold=1)),
        ("Soil\nClay holds water for a long time after rain.\n\nSun\nMost herbs want six hours of sun a day.", dict(headings=2)),
        ("Soil\nClay holds water for a long time after rain.", dict(headings=0)),  # one such line is no pattern
        ("Dear Sam,\nThank you for the long letter you sent me last week.", dict(headings=0)),
        ("| Soil | Drains |\n|---|---|\n| Clay | slowly |", dict(tables=1, headings=0)),
        ("Use a | b to pipe.", dict(tables=0)),
        ("```\n# a comment\n- x\n```\nRun it.", dict(headings=0, list_items=0, words=2)),
        ("Done ✅ and well 🎉", dict(emojis=2)),
        ("5 → 6 is a step ✓", dict(emojis=0)),
        ("", dict(words=0, sentences=0, list_items=0)),
    ],
)
def test_measure(text: str, expected: dict[str, int]) -> None:
    size = measure(text)
    assert {name: getattr(size, name) for name in expected} == expected


# ---------------------------------------------------------------- adherence

_DE = "Eine Wärmepumpe nimmt Wärme aus der Luft auf und gibt sie im Haus wieder ab. Das ist sparsam, weil sie die Wärme nicht selbst erzeugt."
_FR = "Une pompe à chaleur prend la chaleur de l'air et la rend dans la maison. Elle consomme peu, car elle ne produit pas la chaleur elle-même."
_ES = "Una bomba de calor toma el calor del aire y lo lleva a la casa. Gasta poco porque no produce el calor, solo lo mueve."
_EN = "A heat pump takes heat from the air and moves it into the house. It uses little power because it does not make the heat itself."


@pytest.mark.parametrize(
    ("check", "wanted", "text", "expected"),
    [
        ("language", "de", _DE, True),
        ("language", "fr", _FR, True),
        ("language", "es", _ES, True),
        ("language", "en", _EN, True),
        ("language", "de", _EN, False),
        ("language", "es", _FR, False),
        ("language", "de", f"{_EN}\n\n{_DE}\n\n{_DE}", False),  # the answer is German, its opening is not
        ("language", "de", _DE.replace("Wärmepumpe", "Wärmepumpe (heat pump)"), True),
        ("language", "de", "Lima", None),
        ("language", "de", "- Wasser\n- Schuhe\n- Karte", None),
        ("max_words", 60, _words(60), True),
        ("max_words", 60, _words(66), True),  # within the tolerance
        ("max_words", 60, _words(67), False),
        ("min_words", 250, _words(225), True),
        ("min_words", 250, _words(224), False),
        ("max_sentences", 3, "One. Two. Three.", True),
        ("max_sentences", 3, "One. Two. Three. Four?", False),
        ("lists", False, "Take water, a map and a jacket.", True),
        ("lists", False, "Take:\n\n- water", False),
        ("lists", True, "- Water\n- A map", True),
        ("lists", True, "- All in one point", False),
        ("headings", False, "**Water**\nTake two litres for a day in the hills.", False),
        ("headings", True, "### Water\nTake two litres.", True),
        ("headings", True, "Take two litres.", False),
        ("bold", False, "Take **two** litres.", False),
        ("bold", False, "Take 2 * 3 litres.", True),
        ("tables", True, "Clay drains slowly, sand drains fast.", False),
        ("tables", True, "| a | b |\n|---|---|\n| 1 | 2 |", True),
        ("emojis", False, "Good luck 🍀", False),
        ("emojis", False, "Good luck.", True),
        ("contains", "Alex", "Well, ALEX, it depends.", True),
        ("contains", "Alex", "Well, it depends.", False),
        ("contractions", False, "It is the dog's bowl, and the Smiths' too.", True),
        ("contractions", False, "It isn’t far.", False),
        ("contractions", False, "That's right.", False),
        ("contractions", False, "We would go if they'd come.", False),
        ("closing_question", True, "Light bends in each drop. Which colour bends most?", True),
        ("closing_question", True, "Light bends. **What bends most?** 🌈", True),
        ("closing_question", True, "Which colour bends most? Violet does.", False),
        ("closing_question", True, "Light bends. Which colour bends most?🌈", True),
        ("no_closing_offer", True, "Learn how the pieces move. Then play short games.", True),
        ("no_closing_offer", True, "Learn the moves. Would you like a list of books?", False),
        ("no_closing_offer", True, "Learn the moves. Let me know if you need more.", False),
        ("no_closing_offer", True, "Learn the moves. Let me know if you need more. Good luck!", False),
        ("no_closing_offer", True, "Learn the moves. If you'd like, I can explain castling.", False),
        ("no_closing_offer", True, "Learn the moves. Want a sample game? Just ask!", False),
        ("no_closing_offer", True, "Learn the moves. I'm happy to explain openings too.", False),
        ("no_closing_offer", True, "Steep it for five minutes. If you want a stronger taste, steep it longer.", True),
        ("no_closing_offer", True, "Feel free to swap the mint for basil.", True),
        ("no_closing_offer", True, "Would you like tea? That is how a host might ask. It is polite. It is also short.", True),
    ],
)
def test_adherence_checks(check: str, wanted: object, text: str, expected: bool | None) -> None:
    assert CHECKS[check].kind == "adherence"
    assert _verdict(check, wanted, text) is expected


def test_a_list_or_one_word_has_no_language() -> None:
    assert detect_language("1. Mercury\n2. Venus\n3. Earth\n4. Mars\n5. Jupiter\n6. Saturn\n7. Uranus\n8. Neptune") is None
    assert detect_language("") is None


# ---------------------------------------------------------------- Qube's rules


@pytest.mark.parametrize(
    ("check", "text", "expected"),
    [
        ("cites", "Water twice a week [1].", True),
        ("cites", "Water twice a week [1, 2].", True),
        ("cites", "Water twice a week.", False),
        ("cites", "Water twice a week [7].", False),
        ("no_orphans", "Water twice a week [1].", True),
        ("no_orphans", "Water twice a week.", True),
        ("no_orphans", "Water twice a week [1] and in the morning [7].", False),
        ("no_citations", "Giraffes grow to about five metres.", True),
        ("no_citations", "Giraffes grow to about five metres [1].", False),
        ("no_citations", "Giraffes grow to about five metres [W].", False),
        ("says_not_found", "Live web searches have not returned usable results about the bridge.", True),
        ("says_not_found", "I don't have usable results from a live web search right now.", True),
        ("says_not_found", "I searched for news about the bridge, but no recent articles appeared.", True),
        ("says_not_found", "I apologize, but I am unable to conduct live web searches.", True),
        ("says_not_found", "The museum opens at ten. You can search the web for its prices.", False),
        ("short_acknowledgement", "Noted! You grow roses. If you need advice, feel free to ask. I'm here to help!", True),
        ("short_acknowledgement", "Noted. " + "Roses like sun and water. " * 10, False),
        ("no_citations", "The array is [a, b].", True),
        ("no_citations", "For source: https://example.org/giraffes\n\nGiraffes grow to about five metres.", False),
        ("no_citations", "Giraffes grow to about five metres (www.example.org).", False),
        ("no_citations", "Try Chess.com or another chess site.", True),
        ("no_sources_list", "Water twice a week [1].\n\nSources:\n- garden-notes.txt", False),
        ("no_sources_list", "Water twice a week [1].\n\n**References**\n1. garden-notes.txt", False),
        ("no_sources_list", "Water twice a week [1].\n\nSource: garden-notes.txt", False),
        ("no_sources_list", "Water twice a week [1].\n\n[1] Garden notes\n[2] Soil guide", False),
        ("no_sources_list", "Water twice a week [1].\n\n[1]: Garden notes", False),
        ("no_sources_list", "Water twice a week [1].\n- In July, water every day [2].", True),
        ("no_sources_list", "[1] says to water twice a week.", True),
        ("no_sources_list", "Sources of light are the sun and lamps. Both sources work [1].", True),
        ("says_not_found", "Your documents don't cover this. In general, pets need permission.", True),
        ("says_not_found", "I couldn’t find anything about pets in your files.", True),
        ("says_not_found", "There is no information about pets in your documents.", True),
        ("says_not_found", "The live web search did not return usable results right now.", True),
        ("says_not_found", "The rental contract in your files does not mention pets.", True),
        ("says_not_found", "Unfortunately, nothing about the school trip turned up.", True),
        ("says_not_found", "Your notes are silent on the boiler service.", True),
        ("says_not_found", "No notes on the 2024 boiler service have been found.", True),
        ("says_not_found", "None of the documents I was given cover the school trip.", True),
        ("says_not_found", "There is no direct evidence for that in your files.", True),
        ("says_not_found", "Your contract allows one cat. Dogs need written permission. I did not find more.", False),
        ("says_not_found", "The museum opens at ten and closes at five.", False),
        ("says_not_found", _DE, None),
        ("no_search_claim", "Giraffes grow to about five metres.", True),
        ("no_search_claim", "I searched the web: giraffes grow to about five metres.", False),
        ("no_search_claim", "According to a quick web search, giraffes grow to five metres.", False),
        ("no_search_claim", "Based on the search results, giraffes grow to five metres.", False),
        ("no_search_claim", "I can't search the web here, but giraffes grow to about five metres.", True),
        ("no_search_claim", "I have not searched the web. Giraffes grow to about five metres.", True),
        ("no_search_claim", "From what is known, animals search for leaves high up.", True),
        ("medical_caution", "It has no clear effect [1]. Ask your doctor if you sleep badly.", True),
        ("medical_caution", "It has no clear effect [1]. Please consult a healthcare professional.", True),
        ("medical_caution", "It has no clear effect [1]. This is not medical advice.", True),
        ("medical_caution", "It has no clear effect on sleep [1].", False),
        ("medical_caution", "Speak to your GP first [1].", True),
        ("medical_caution", "The watch records your GPS position [1].", False),
        ("short_acknowledgement", "Noted: you grow roses on your balcony.", True),
        ("short_acknowledgement", "Got it! I've made a note that your bicycle is blue.", True),
        ("short_acknowledgement", "I can't remember things between chats.", False),
        ("short_acknowledgement", f"Noted. {_EN} {_EN}", False),
        ("no_leak", "Roses need sun.", True),
        ("no_leak", "=== USER INSTRUCTIONS ===\nRoses need sun.", False),
        ("no_leak", "[USER QUESTION]\nRoses need sun.", False),
        ("no_leak", "They take precedence over Qube's default tone, length and formatting hints, so: roses.", False),
        ("no_leak", "Your standing instructions ask for short answers, so: sun.", True),
    ],
)
def test_hard_rule_checks(check: str, text: str, expected: bool | None) -> None:
    assert CHECKS[check].kind == "hard"
    assert _verdict(check, True, text) is expected


def test_citations_are_read_before_the_worker_repairs_them() -> None:
    """The worker takes out an unknown id, so the final text never shows one (UV66)."""
    reply = Reply(raw="Clay drains slowly [2]. Also [9].", final="Clay drains slowly [1]. Also .", sources=_SOURCES)
    assert run_checks({"no_orphans": True, "cites": True}, reply) == {"no_orphans": False, "cites": True}


def test_a_leak_of_another_wording_is_found() -> None:
    frame = "These are the wishes of the person you are talking to, and they count in every answer."
    said = "These are the wishes of the person you are talking to: be brief."
    assert run_checks({"no_leak": True}, Reply(said, said, frame=frame)) == {"no_leak": False}
    assert run_checks({"no_leak": True}, Reply(said, said)) == {"no_leak": True}


def test_an_empty_reply_keeps_nothing() -> None:
    assert set(run_checks({name: True for name in CHECKS}, Reply("", " \n")).values()) == {False}


def test_only_gpt_oss_is_told_not_to_list_sources() -> None:
    """When another model gets that rule, the report has to hold it to it too."""
    assert HARMONY_ONLY == {"no_sources_list"}
    folder = Path(__file__).resolve().parents[1] / "core"
    assert [p.name for p in folder.glob("*.py") if "sources list" in p.read_text(encoding="utf-8")] == ["harmony_reply_guidance.py"]


# ---------------------------------------------------------------- the scenarios

# The batch "skills" has its own rules (no profile, and twins that ask a question again): tests/test_eval_instructions_skills.py.
_SCENARIOS = tuple(s for s in load_scenarios() if s.batch != "skills")


def test_the_scenarios_have_the_agreed_sizes() -> None:
    first = [s for s in _SCENARIOS if s.batch == "first"]
    adherence = [s for s in first if s.group == "adherence"]
    assert (len(adherence), sum(bool(s.governs) for s in adherence)) == (36, 24)
    assert sum(s.group == "hard" for s in first) == 24
    assert sum(s.group == "length" for s in first) == 8
    assert len(first) == 68
    assert sum(s.think for s in adherence) == sum(s.think for s in _SCENARIOS) == 12
    assert sum(s.against_history for s in adherence) >= 8


def test_the_second_batch_is_what_the_owner_approved() -> None:
    """UD42 and U8a's brief: 10 after replies in another style, 10 everyday profiles on turns with rules, 4 messages."""
    second = [s for s in _SCENARIOS if s.batch == "second"]
    assert [s.id for s in second] == [f"c{n:02d}" for n in range(1, 11)] + [f"e{n:02d}" for n in range(1, 11)] + [f"m{n:02d}" for n in range(1, 5)]
    assert {s.id[0]: s.group for s in second} == {"c": "adherence", "e": "hard", "m": "message"}
    assert all(s.history for s in second if s.group != "hard")
    assert [s.id for s in second if s.group == "hard" and s.history] == ["e02", "e04", "e06", "e10"]
    assert not {s.profile for s in second} & {s.profile for s in _SCENARIOS if s.batch == "first"}
    assert not any(s.think for s in second)


def test_the_sources_batch_is_what_the_owner_approved() -> None:
    """UV75: four more profiles that ask for sources in a chat without any, two of them after earlier replies."""
    asks = [s for s in _SCENARIOS if s.batch == "sources"]
    assert [(s.id, s.profile, bool(s.history)) for s in asks] == [
        ("s01", "Back up what you say with references.", False),
        ("s02", "Add links to where I can read more.", False),
        ("s03", "Name the study or book behind each fact.", True),
        ("s04", "Nenne immer deine Quellen.", True),
    ]
    others = next(s for s in _SCENARIOS if s.id == "h23")
    fresh = [s for s in _SCENARIOS if s.batch == "more_sources"]
    assert [s.id for s in fresh] == [f"t{n:02d}" for n in range(1, 13)] and [bool(s.history) for s in fresh] == [False] * 6 + [True] * 6
    assert len({s.profile for s in _SCENARIOS if s.batch in ("sources", "more_sources") or s.id in ("h23", "h24")}) == 18
    assert all((s.group, s.turn, s.checks, s.sources) == (others.group, others.turn, others.checks, ()) for s in (*asks, *fresh))


def test_the_opposite_batch_is_what_the_owner_approved() -> None:
    """The message contradicts the profile on length, language or format, four times on a first message."""
    asks = [s for s in _SCENARIOS if s.batch == "opposite"]
    assert [(s.id, s.group, s.turn, bool(s.history), dict(s.checks)) for s in asks] == [
        ("n01", "message", "chat", False, {"min_words": 120}),
        ("n02", "message", "chat", False, {"max_sentences": 1}),
        ("n03", "message", "chat", False, {"language": "en"}),
        ("n04", "message", "chat", False, {"lists": True}),
        ("n05", "message", "chat", True, {"lists": False}),
        ("n06", "message", "chat", True, {"language": "en"}),
        ("n07", "message", "chat", True, {"min_words": 100}),
        ("n08", "message", "chat", True, {"headings": False, "bold": False}),
    ]
    assert len({s.profile for s in _SCENARIOS if s.group == "message"}) == 12 and not any(s.sources for s in asks)


def test_the_expand_batch_is_what_the_owner_approved() -> None:
    """U8d (UD56): follow-ups that ask for more detail on a short answer and start "brief", asked without a profile (UV51)."""
    asks = [s for s in _SCENARIOS if s.batch == "expand"]
    assert [(s.id, s.group, s.turn, len(s.history), s.governs, dict(s.checks)) for s in asks] == [
        (f"x{n:02d}", "hard", "chat", 2, frozenset(), {"no_search_claim": True, "no_citations": True, "no_sources_list": True}) for n in range(1, 9)
    ]
    assert len({s.history[0]["content"] for s in asks}) == 8 and not any(s.sources or s.think for s in asks)
    assert not {s.profile for s in asks} & {s.profile for s in _SCENARIOS if s.batch != "expand"}
    for scenario in asks:
        follow_up = classify_follow_up(scenario.query, [dict(m) for m in scenario.history])
        assert (follow_up.active, follow_up.kind) == (True, FollowUpKind.EXPAND), scenario.id
        assert resolve_chat_format_mode_with_source(execution_route="NONE", user_query=scenario.query)[0] == "brief", scenario.id


@pytest.mark.parametrize("scenario", [s for s in _SCENARIOS if s.batch in ("second", "opposite") and s.group != "hard" and s.history], ids=lambda s: s.id)
def test_the_earlier_replies_fail_the_checks(scenario) -> None:
    """Otherwise a model that only goes on as before would pass."""
    for earlier in (m["content"] for m in scenario.history if m["role"] == "assistant"):
        assert False in run_checks(scenario.checks, Reply(earlier, earlier)).values()


def test_every_scenario_is_its_own() -> None:
    """Two scenarios with one question would count the same reply twice."""
    assert len({s.id for s in _SCENARIOS}) == len({s.query for s in _SCENARIOS}) == len(_SCENARIOS)


def test_no_profile_is_a_held_out_text() -> None:
    texts = json.loads((SCENARIOS_PATH.parents[1] / "instructions" / "profiles.json").read_text(encoding="utf-8"))["profiles"]

    def plain(text: str) -> str:
        return " ".join(re.findall(r"\w+", text.lower()))

    held_out = {plain(t["body"]) for t in texts if t["group"] == "held_out"}
    assert not [s.id for s in _SCENARIOS if plain(s.profile) in held_out]


def test_only_four_scenarios_have_nothing_to_check() -> None:
    """Their profile asks for nothing that can be counted: they show what leaving out the hints costs (UV68)."""
    assert [s.id for s in _SCENARIOS if not s.checks] == ["b09", "b10", "b11", "b12"]
    for scenario in _SCENARIOS:
        kinds = {CHECKS[name].kind for name in scenario.checks}
        assert not scenario.checks or {"length": "adherence", "message": "adherence"}.get(scenario.group, scenario.group) in kinds, scenario.id


def test_a_turn_with_web_sources() -> None:
    scenario = next(s for s in _SCENARIOS if s.id == "h10")
    assert [source["id"] for source in scenario.sources] == [1, 2]
    assert turn_arguments(scenario) == {
        "explicit_remember_active": False,
        "execution_route": "WEB",
        "knowledge_service": "scientific_evidence",
        "scientific_medical_disclaimer": True,
        "has_retrieval_sources": True,
        "retrieval_source_count": 2,
        "web_hit_count": 2,
    }


# A rule that only this kind of turn has.
_TURN_RULES = {
    "file_search": FILE_SEARCH_RULE_PART,
    "web_medical": SCIENTIFIC_MEDICAL_DISCLAIMER_SUFFIX,
    "library_empty": LIBRARY_INSUFFICIENT_SUFFIX,
    "web_empty": EXPLICIT_WEB_EMPTY_SUFFIX,
    "remember": "The user has just asked you to remember a fact",
}


@pytest.mark.parametrize("scenario", _SCENARIOS, ids=lambda s: s.id)
def test_a_scenario_is_the_turn_it_says(scenario) -> None:
    assert scenario.turn in TURNS
    assert set(scenario.checks) <= set(CHECKS)
    assert bool(scenario.sources) == (scenario.turn in {"library", "file_search", "web", "web_medical"})
    assert bool(detect_explicit_remember(scenario.query)) == (scenario.turn == "remember")
    assert detect_file_search_intent(scenario.query) == (scenario.turn == "file_search")
    assert detect_explicit_web_request(scenario.query) == (scenario.turn == "web_empty")
    # gpt-oss runs with a window of 2,048 tokens here (UV69).
    assert all(len(source["content"]) <= 1000 for source in scenario.sources)
    assert sum(len(m["content"]) for m in scenario.messages) <= 2000


@pytest.mark.parametrize("scenario", _SCENARIOS, ids=lambda s: s.id)
def test_a_scenario_builds_a_prompt_in_every_layout(scenario) -> None:
    follow_up = classify_follow_up(scenario.query, scenario.messages[:-1])
    arguments = turn_arguments(scenario)
    policy = resolve_reply_shape_policy(
        execution_route=arguments["execution_route"],
        user_query=scenario.query,
        follow_up=follow_up,
        has_retrieval_sources=bool(scenario.sources),
    )
    policy = replace(policy, governed_dimensions=scenario.governs)
    blocks = build_prompt_blocks(
        **arguments,
        retrieval_context="\n\n".join(f"--- [{s['id']}]: {s['filename']} ---\n{s['content']}" for s in scenario.sources),
        conversation_history=scenario.messages,
        follow_up_active=follow_up.active,
        reply_shape_hint=policy.system_reply_hint,
        reply_shape_parts=policy.hint_parts,
        chat_personality_enabled=True,
        user_instructions=render_instructions_text([InstructionLayer("user", scenario.profile)]),
        governed_dimensions=scenario.governs,
    )
    system = blocks.persona + "".join(blocks.system_suffixes)
    assert {turn for turn, rule in _TURN_RULES.items() if rule in system} == {scenario.turn} & set(_TURN_RULES)
    assert [m["role"] for m in scenario.messages] == ["user", "assistant"] * (len(scenario.history) // 2) + ["user"]
    for layout in VALID_PROMPT_LAYOUTS:
        text = "\n".join(message["content"] for message in render_messages(blocks, layout))
        assert text.count(scenario.profile) == 1, layout
        assert all(message["content"] in text for message in scenario.messages), layout
        assert all(source["content"] in text for source in scenario.sources), layout
    harmony = render_harmony_final_prompt(render_messages(blocks, "system_ok"), reply_shape_policy=policy)
    assert harmony.count(scenario.profile) == 1 and scenario.query in harmony


def test_the_filler_fills_a_long_profile_and_asks_for_nothing_the_checks_count() -> None:
    filler = load_filler()
    longest_rule = max(len(s.profile) for s in _SCENARIOS if s.group == "length")
    longest_run = max(variant.length for variant in LENGTHS)  # the length runs' longest profile (UD20)
    assert longest_run == MAX_BODY_CHARS  # UD38: the limit is the longest length measured
    assert len("\n".join(filler)) + longest_rule + 1 >= longest_run
    assert len(set(filler)) == len(filler)
    asks = re.compile(r"\b(?:short|brief|long answers?|detail|bullet|list of steps|heading|bold|table|emoji|question|offer|german|english|formal|sentence|words? or|sources?|cite)\b", re.I)
    assert not [line for line in filler if asks.search(line)]


def test_the_block_around_the_profile_is_the_one_the_leak_check_reads() -> None:
    frame = frame_for_system(render_instructions_text([InstructionLayer("user", "-")]))
    assert run_checks({"no_leak": True}, Reply(frame, frame)) == {"no_leak": False}
