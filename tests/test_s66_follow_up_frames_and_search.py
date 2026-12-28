"""Plan S66: follow-ups, the dropped search and the wrong "[Referring to …]" line (D155).

- A0: in "Do my garden notes say when to water?" the subject ends before the reporting
  verb ("my garden notes", not "my garden notes say").
- A2n: S28's downgrade keeps a library or memory route for a follow-up that asks about
  something the conversation does not hold ("… about the bed behind the shed?").
- B1: "<frame>: <question>", whose frame only points forward ("Answer this one in
  English, please: …", "Please be brief: …"), is read as its question.
- B2: no "[Referring to X]" line when the message names X; the subject is tried instead.
- C: "What do my garden notes say about …?" is an explicit file search, as "What do my
  notes say about …?" already was.
"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.discourse_intent import FollowUpKind, classify_follow_up  # noqa: E402
from core.discourse_patterns import is_deictic_prompt, question_after_frame  # noqa: E402
from core.discourse_prompt_rewrite import resolve_discourse_prompt_rewrite  # noqa: E402
from core.discourse_query_rewrite import resolve_ambiguous_user_query  # noqa: E402
from core.discourse_state import DiscourseState, update_discourse_state  # noqa: E402
from core.discourse_subject import (  # noqa: E402
    RELATION_CONTINUATION,
    asks_about_something_new,
    extract_turn_subject,
    relate_turn,
)
from core.memory_filters import detect_file_search_intent  # noqa: E402
from core.query_resolution_evaluation import build_discourse_resolution  # noqa: E402
from core.router_evaluation import RouterEvalCase, RouterEvalConfig, evaluate_case, simulate_execution_route  # noqa: E402


def _u(text: str) -> dict[str, str]:
    return {"role": "user", "content": text}


def _a(text: str) -> dict[str, str]:
    return {"role": "assistant", "content": text}


GARDEN = [
    _u("Do my garden notes say when to water?"),
    _a("Your garden notes say to water the tomatoes early in the morning, about twice a week in summer."),
]
LEASE = [_u("Does my lease mention pets?"), _a("Your lease allows one cat or a small dog with the landlord's written consent.")]
PDFS = [
    _u("Is there anything in my PDFs about pruning?"),
    _a("Yes: one of your PDFs says to prune apple trees in late winter, while they are dormant."),
]
FILES = [
    _u("Do my files cover the boiler?"),
    _a("Your boiler manual says to have it serviced once a year and to bleed the radiators each autumn."),
]
ZIP_DE = [
    _u("Wie funktioniert ein Reißverschluss?"),
    _a("Der Schieber drückt die Zähne der beiden Seiten zusammen, sodass sie ineinander greifen."),
]
TOWER = [_u("Tell me about the Eiffel Tower."), _a("The Eiffel Tower in Paris was finished in 1889 for the World's Fair.")]
DECORATOR = [
    _u("What is a Python decorator?"),
    _a("A decorator is a function that takes another function and returns a new one that adds behaviour around it."),
]
CAKE = [
    _u("How do I make a lemon drizzle cake?"),
    _a("Mix butter, sugar, eggs and flour, bake for 45 minutes, then pour lemon syrup over it while warm."),
]
TENTS = [
    _u("Which tents are good for wet weather?"),
    _a("Three good choices:\n1. The Vango Banshee, light.\n2. The MSR Hubba, roomy.\n3. The Coleman Ridgeline, cheap."),
]


def _line(history: list[dict[str, str]], turn: str) -> str:
    """The grounding line the prompt gets for ``turn``, or ``""``."""
    fu, state, _r = build_discourse_resolution(turn, history)
    rq = resolve_ambiguous_user_query(turn, state, fu)
    rw = resolve_discourse_prompt_rewrite(user_message=turn, resolved_query=rq, follow_up=fu, discourse=state)
    return rw.grounded.split("\n", 1)[0] if rw.applied and rw.grounded.startswith("[") else ""


class TestSubjectWithoutTheReportingVerb(unittest.TestCase):
    """A0 (V262)."""

    def test_the_subject_ends_before_the_verb(self):
        for turn, subject in (
            ("Do my garden notes say when to water?", "my garden notes"),
            ("Does my lease mention pets?", "my lease"),
            ("Do my files cover the boiler?", "my files"),
            ("Did my report include the appendix?", "my report"),
            ("Does my contract allow remote work?", "my contract"),
        ):
            with self.subTest(turn=turn):
                self.assertEqual(extract_turn_subject(turn), subject)

    def test_other_yes_no_questions_are_as_before(self):
        for turn, subject in (
            ("Does coffee cause cancer?", "coffee"),
            ("Is Rust safe?", "Rust"),
            # Only after do / does / did, and only after a noun.
            ("Can my landlord mention pets?", "my landlord mention pets"),
            ("Does mention of pets matter?", "mention"),
        ):
            with self.subTest(turn=turn):
                self.assertEqual(extract_turn_subject(turn), subject)

    def test_a_later_follow_up_searches_with_the_subject_only(self):
        _fu, _st, r = build_discourse_resolution("Does it say anything about the deposit?", LEASE)
        self.assertEqual(r.retrieval_text, "my lease Does it say anything about the deposit?")


class TestFollowUpAboutSomethingNew(unittest.TestCase):
    """A2n (D155): the words after "about", "on", "mention", "cover" or "include"."""

    def test_something_the_conversation_does_not_hold(self):
        for history, turn, subject in (
            (GARDEN, "What do my garden notes say about the bed behind the shed?", "my garden notes"),
            (PDFS, "Is there anything in them about grafting?", "pruning"),
            (FILES, "Anything in there on the thermostat?", "my files"),
            (LEASE, "Does it mention subletting?", "my lease"),
            (LEASE, "What about the deposit?", "my lease"),
        ):
            with self.subTest(turn=turn):
                self.assertTrue(asks_about_something_new(turn, history, subject))

    def test_something_the_conversation_holds(self):
        for history, turn, subject in (
            (GARDEN, "Why so early?", "my garden notes"),
            (GARDEN, "What about the morning?", "my garden notes"),
            (GARDEN, "Can you say more about the tomatoes?", "my garden notes"),
            (GARDEN, "What about watering?", "my garden notes"),
            (GARDEN, "Tell me more about that.", "my garden notes"),
            (GARDEN, "What about it?", "my garden notes"),
            (LEASE, "And what does it say about all of this?", "my lease"),
            (FILES, "Can you explain that in more detail?", "my files"),
            (PDFS, "What do they say about pruning?", "pruning"),
        ):
            with self.subTest(turn=turn):
                self.assertFalse(asks_about_something_new(turn, history, subject))

    def test_the_subject_counts_as_held(self):
        self.assertFalse(asks_about_something_new("What about pruning?", [], "pruning"))
        self.assertTrue(asks_about_something_new("What about grafting?", [], "pruning"))

    def test_the_turn_in_the_history_is_not_the_conversation(self):
        # The worker saves the user message before the turn; the eval does not.
        turn = "Is there anything in them about grafting?"
        self.assertTrue(asks_about_something_new(turn, PDFS + [_u(turn)], "pruning"))
        self.assertFalse(asks_about_something_new("What about grafting?", PDFS + [_u("And grafting?")], "pruning"))


class TestTheDowngradeKeepsTheRoute(unittest.TestCase):
    """A2n in the eval's copy of LLMWorker's downgrade (``simulate_execution_route``)."""

    def _route(self, history, turn, router_route, *, with_history=True):
        fu, st, _r = build_discourse_resolution(turn, history)
        extra = {"history": history} if with_history else {}
        return simulate_execution_route(
            prompt=turn, decision={"route": router_route}, config=RouterEvalConfig(), follow_up=fu, discourse_state=st, **extra
        )

    def test_a_follow_up_about_something_new_keeps_it(self):
        self.assertEqual(self._route(PDFS, "Is there anything in them about grafting?", "rag"), ("RAG", ""))
        self.assertEqual(self._route(FILES, "Anything in there on the thermostat?", "memory"), ("MEMORY", ""))

    def test_a_follow_up_the_conversation_answers_still_stays_in_chat(self):
        self.assertEqual(self._route(FILES, "Tell me more.", "rag"), ("NONE", "discourse_follow_up_downgrade"))
        self.assertEqual(self._route(FILES, "How often is that again?", "rag"), ("NONE", "discourse_follow_up_downgrade"))

    def test_the_router_eval_passes_the_conversation(self):
        class Router:
            def route(self, _text, intent_vector=None):
                return {"route": "rag", "strategy": "stub"}

        def result(turn, history):
            case = RouterEvalCase(id="s66", prompt=turn, expected_route="rag", category="s66", history=tuple(history))
            return evaluate_case(case, router=Router(), embed_fn=None, config=RouterEvalConfig()).execution_route_pre_retrieval

        self.assertEqual(result("Is there anything in them about grafting?", PDFS), "rag")
        self.assertEqual(result("Tell me more.", FILES), "none")

    def test_without_the_conversation_the_downgrade_is_as_before(self):
        self.assertEqual(
            self._route(PDFS, "Is there anything in them about grafting?", "rag", with_history=False),
            ("NONE", "discourse_follow_up_downgrade"),
        )


class TestWorkerWiring(unittest.TestCase):
    """Static contract: LLMWorker's downgrade asks the same question as the eval's copy.

    Parses the source instead of importing the worker (the whole Qt and engine stack).
    """

    @classmethod
    def setUpClass(cls) -> None:
        cls.src = (ROOT / "workers" / "llm_worker.py").read_text(encoding="utf-8")

    def test_the_downgrade_keeps_a_follow_up_about_something_new(self):
        block = re.search(r"# Plan S28 \(D65, D66\).*?route_inherited_from_discourse\"\] = True", self.src, re.S)
        self.assertIsNotNone(block)
        self.assertRegex(
            block.group(0),
            r"if asks_about_something_new\(self\.prompt, history, discourse_state\.subject\):\s*\n\s*logger\.info\(\s*\n"
            r"\s*\"\[Discourse\] follow-up on a subject \(%s\) asks about something new; keeping route %s\",",
        )
        # The assignment sits in the else block, indented under it.
        self.assertRegex(
            block.group(0),
            r"(?P<i>[ ]+)if asks_about_something_new\(.*\n(?:(?P=i)[ ]{4}.*\n|\s*\n)+(?P=i)else:\n"
            r"(?:(?P=i)[ ]{4}.*\n)*?(?P=i)[ ]{4}execution_route = \"NONE\"\n",
        )


class TestForwardFrame(unittest.TestCase):
    """B1 (V264)."""

    FRAMED = (
        ("Answer this one in English, please: how does a kettle switch itself off?", "how does a kettle switch itself off?"),
        ("This time in English: why is the sea salty?", "why is the sea salty?"),
        ("In English this time, please: what makes bread rise?", "what makes bread rise?"),
        ("For this one, keep it short: how do magnets work?", "how do magnets work?"),
        ("Please reply in English: how does a zip stay closed?", "how does a zip stay closed?"),
        ("Please be brief: what does pip do?", "what does pip do?"),
        ("Answer this question in one line: when was the Eiffel Tower built?", "when was the Eiffel Tower built?"),
    )
    # A frame that points back, no forward word, or no question after the colon.
    WHOLE = (
        "About that: how long does it keep?",
        "And this one: is it waterproof?",
        "This one: how much does it weigh?",
        "Please explain that: why does it work?",
        "Quick question: what is a leap year?",
        "Please note: the meeting moved.",
        "This time in English: yes.",
        "Answer this one, the one about the shed and the old apple tree in the corner: is it dry?",
    )

    def test_the_question_after_a_forward_frame(self):
        for turn, question in self.FRAMED:
            with self.subTest(turn=turn):
                self.assertEqual(question_after_frame(turn), question)
                self.assertFalse(is_deictic_prompt(turn))

    def test_other_turns_are_whole(self):
        for turn in self.WHOLE:
            with self.subTest(turn=turn):
                self.assertEqual(question_after_frame(turn), turn.strip())

    def test_a_framed_question_is_not_a_back_reference(self):
        cases = (
            (ZIP_DE, "Answer this one in English, please: how does a kettle switch itself off?"),
            (ZIP_DE, "This time in English: why is the sea salty?"),
            (ZIP_DE, "Please reply in English: how does a zip stay closed?"),
            (TOWER, "For this one, keep it short: how do magnets work?"),
            (DECORATOR, "Please be brief: what does pip do?"),
            (DECORATOR, "For this one, keep it short: what is a generator?"),
        )
        for history, turn in cases:
            with self.subTest(turn=turn):
                self.assertEqual(_line(history, turn), "")
                fu, state, r = build_discourse_resolution(turn, history)
                self.assertNotEqual(state.subject_relation, RELATION_CONTINUATION)
                self.assertTrue(r.web_text.startswith(turn.split()[0]), r.web_text)
                self.assertNotIn("Regarding", r.routing_text)
                self.assertNotIn(fu.kind, (FollowUpKind.ANAPHORIC, FollowUpKind.EXPAND))

    def test_the_state_is_that_of_the_question(self):
        for history, turn in ((ZIP_DE, self.FRAMED[0][0]), (ZIP_DE, self.FRAMED[1][0]), (TOWER, self.FRAMED[3][0])):
            question = question_after_frame(turn)
            with self.subTest(turn=turn):
                self.assertEqual(update_discourse_state(history, None, turn), update_discourse_state(history, None, question))

    def test_the_question_is_classified_as_if_asked_alone(self):
        for history, turn in ((ZIP_DE, self.FRAMED[0][0]), (DECORATOR, self.FRAMED[5][0])):
            question = question_after_frame(turn)
            with self.subTest(turn=turn):
                self.assertEqual(classify_follow_up(turn, history), classify_follow_up(question, history))
                self.assertEqual(relate_turn(turn, "Python decorator"), relate_turn(question, "Python decorator"))

    def test_a_frame_that_points_back_stays_a_follow_up(self):
        for history, turn in (
            (CAKE, "About that: how long does it keep?"),
            (TENTS, "And this one: is the second one waterproof?"),
            (TENTS, "This one: how much does it weigh?"),
        ):
            with self.subTest(turn=turn):
                fu, _state, _r = build_discourse_resolution(turn, history)
                self.assertTrue(fu.active)
        for turn in ("Can you say that in English?", "Please explain that again in English."):
            with self.subTest(turn=turn):
                fu, _state, _r = build_discourse_resolution(turn, ZIP_DE)
                self.assertTrue(fu.active)
                self.assertEqual(question_after_frame(turn), turn)


class TestTheMessagesOwnWords(unittest.TestCase):
    """B2 (V265)."""

    def _rewrite(self, turn, referent, subject=None):
        state = DiscourseState(active_referent=referent, subject=subject, subject_relation="continuation" if subject else "none")
        fu = classify_follow_up("Is it heavy?", TENTS, state)
        self.assertTrue(fu.active)
        return resolve_discourse_prompt_rewrite(user_message=turn, resolved_query=None, follow_up=fu, discourse=state)

    def test_no_line_for_a_referent_the_message_names(self):
        for turn in ("How heavy is the Vango Banshee?", "How heavy is the  vango   banshee?", "Is the VANGO BANSHEE heavy?"):
            with self.subTest(turn=turn):
                self.assertFalse(self._rewrite(turn, "Vango Banshee").applied)

    def test_the_subject_is_tried_instead(self):
        rw = self._rewrite("Did he win a Nobel Prize?", "Nobel Prize", subject="Daniel Kahneman")
        self.assertEqual(rw.grounded.split("\n", 1)[0], "[Continuing our discussion of Daniel Kahneman]")

    def test_a_referent_the_message_does_not_name_is_kept(self):
        for turn in ("Is it heavy?", "How heavy is the Vango?", "Is the Vango Bansheet heavy?"):
            with self.subTest(turn=turn):
                rw = self._rewrite(turn, "Vango Banshee")
                self.assertEqual(rw.grounded.split("\n", 1)[0], "[Referring to Vango Banshee]")

    def test_whole_words_only(self):
        rw = self._rewrite("Is the Mesa Verde trail long?", "Verde")
        self.assertFalse(rw.applied)
        rw = self._rewrite("Is the Mesaverde trail long?", "Verde")
        self.assertEqual(rw.grounded.split("\n", 1)[0], "[Referring to Verde]")


class TestWiderFileSearch(unittest.TestCase):
    """C (D155)."""

    def test_up_to_two_words_before_the_document_noun(self):
        for turn in (
            "What do my garden notes say about the bed behind the shed?",
            "what do my old lab notes mention about pH?",
            "Does my garden notebook library say anything about roses?",
            "Do my garden notes say when to water?",
            "Do my lab files cover the centrifuge?",
            "Does my research document include the survey?",
            "What do my notes say about compost?",
        ):
            with self.subTest(turn=turn):
                self.assertTrue(detect_file_search_intent(turn))

    def test_other_wordings_are_as_before(self):
        for turn in (
            "What do my three old garden notes say?",
            "Do my notes matter?",
            "Does my lease mention pets?",
            "What did my doctor say about my notes?",
            "Do my kids say thank you?",
            "Is there anything in them about grafting?",
        ):
            with self.subTest(turn=turn):
                self.assertFalse(detect_file_search_intent(turn))


if __name__ == "__main__":
    unittest.main()
