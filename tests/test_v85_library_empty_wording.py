"""V85: an @library or @help search that returns nothing is not an empty web search.

Before the fix an empty ``@library`` turn got the web's "the live web search did not
return usable results" wording and the "[WEB SEARCH: No live results …]" note, and an
empty ``@help`` turn with internet on got the web wording in place of the help line;
both also told the next turn that its web search had failed. ``@library`` now gets
D57's line ("Your documents don't cover this."), and ``@help`` its own. Every
``@library`` and ``@help`` turn also showed "🌐 Searching the Web..." and lit the WEB
indicator; they now name what is searched and leave the indicator off.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.assistant_activity import (  # noqa: E402
    HELP_SEARCH_STATUS,
    LIBRARY_SEARCH_STATUS,
    AssistantActivity,
    AssistantActivityReducer,
)
from core.composer_attachments import composer_tool_searches_web  # noqa: E402
from core.memory_filters import (  # noqa: E402
    CHAT_FOLLOW_UP_WEB_EMPTY_SUFFIX,
    COMPOSER_WEB_EMPTY_SUFFIX,
    EXPLICIT_WEB_EMPTY_SUFFIX,
    HELP_SOURCES_EMPTY_SUFFIX,
    LIBRARY_EMPTY_SUFFIX,
    LIBRARY_INSUFFICIENT_SUFFIX,
)
from core.prompt_blocks import build_prompt_blocks, compose_system_prompt  # noqa: E402

WEB_WORDING = (EXPLICIT_WEB_EMPTY_SUFFIX, COMPOSER_WEB_EMPTY_SUFFIX, CHAT_FOLLOW_UP_WEB_EMPTY_SUFFIX)


def _system(**kw):
    base = dict(
        execution_route="WEB",
        explicit_remember_active=False,
        has_retrieval_sources=False,
        knowledge_service="internal_corpus",
        current_date="",
    )
    base.update(kw)
    blocks = build_prompt_blocks(**base)
    return blocks, compose_system_prompt(blocks)


class TestWording(unittest.TestCase):
    def test_the_empty_library_line_is_d57s(self):
        self.assertIn('"Your documents don\'t cover this."', LIBRARY_EMPTY_SUFFIX)
        self.assertIn("labelled clearly as general knowledge", LIBRARY_EMPTY_SUFFIX)
        self.assertIn("that you searched the web", LIBRARY_EMPTY_SUFFIX)  # ... must not be said
        self.assertIn("cannot access their files", LIBRARY_EMPTY_SUFFIX)  # ... must not be said
        # Nothing was found, so it must not claim passages were (LIBRARY_INSUFFICIENT_SUFFIX does).
        self.assertNotIn("found passages", LIBRARY_EMPTY_SUFFIX)
        self.assertIn("found passages", LIBRARY_INSUFFICIENT_SUFFIX)


class TestPromptBlocks(unittest.TestCase):
    def test_an_empty_library_turn_gets_the_documents_line(self):
        for internet_flag in (False, True):  # the flag the worker no longer sets, and defensively
            with self.subTest(explicit_web_empty_results=internet_flag):
                blocks, sys_p = _system(library_sources_empty=True, explicit_web_empty_results=internet_flag)
                self.assertTrue(blocks.no_sources_mode)
                self.assertIn(LIBRARY_EMPTY_SUFFIX.strip(), sys_p)
                for web in WEB_WORDING:
                    self.assertNotIn(web.strip()[:80], sys_p)

    def test_insufficient_keeps_its_own_line(self):
        _, sys_p = _system(retrieval_insufficient=True, library_sources_empty=True)
        self.assertIn(LIBRARY_INSUFFICIENT_SUFFIX.strip(), sys_p)
        self.assertNotIn(LIBRARY_EMPTY_SUFFIX.strip()[:80], sys_p)

    def test_without_the_flag_nothing_changes(self):
        _, sys_p = _system(knowledge_service="general_web")
        self.assertIn(EXPLICIT_WEB_EMPTY_SUFFIX.strip(), sys_p)
        self.assertNotIn(LIBRARY_EMPTY_SUFFIX.strip()[:80], sys_p)

    def test_an_empty_help_turn_gets_the_help_line(self):
        # What the worker now passes for an empty @help turn, internet on or off.
        _, sys_p = _system(help_sources_empty=True, composer_help_attached=True)
        self.assertIn(HELP_SOURCES_EMPTY_SUFFIX.strip(), sys_p)
        for web in WEB_WORDING:
            self.assertNotIn(web.strip()[:80], sys_p)


class TestComposerTools(unittest.TestCase):
    def test_library_and_help_do_not_search_the_web(self):
        for tool in ("library", "help", "Library", " help "):
            with self.subTest(tool=tool):
                self.assertFalse(composer_tool_searches_web(tool))
        for tool in ("", "internet", "trusted", "evidence", "science", "legal", "finance", "fetch", "recipe"):
            with self.subTest(tool=tool):
                self.assertTrue(composer_tool_searches_web(tool))


class TestWorkerWiring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = (ROOT / "workers" / "llm_worker.py").read_text(encoding="utf-8")

    def test_the_web_empty_flag_skips_library_and_help(self):
        flag = self.src[self.src.index("explicit_web_empty_results = bool(") :][:400]
        self.assertIn("composer_tool_searches_web(_composer_tool_now)", flag)
        # The next turn's "prior web search was empty" comes from the same flag.
        self.assertIn(
            "self._prior_web_empty_by_session[str(self.session_id)] = (\n                explicit_web_empty_results",
            self.src,
        )

    def test_no_web_note_on_library(self):
        branch = self.src[self.src.index('elif composer_tool == "library":') :][:600]
        self.assertLess(branch.index("pass"), branch.index("[WEB SEARCH: No live results"))

    def test_the_flag_reaches_the_prompt(self):
        self.assertIn(
            'library_sources_empty = (\n            composer_tool == "library" and not all_ui_sources and not retrieval_insufficient\n        )',
            self.src,
        )
        self.assertIn("library_sources_empty=library_sources_empty,", self.src)


class TestStatus(unittest.TestCase):
    def test_the_library_and_help_statuses_are_working_states(self):
        for status in (LIBRARY_SEARCH_STATUS, HELP_SEARCH_STATUS, "🌐 Searching the Web..."):
            with self.subTest(status=status):
                t = AssistantActivityReducer().reduce(status)
                self.assertEqual(t.activity, AssistantActivity.WORKING)
                self.assertEqual(t.bubble_state, "thinking")
        self.assertNotIn("Web", LIBRARY_SEARCH_STATUS + HELP_SEARCH_STATUS)

    def test_the_worker_lights_the_web_indicator_only_for_web_searches(self):
        src = (ROOT / "workers" / "llm_worker.py").read_text(encoding="utf-8")
        self.assertEqual(src.count("self.web_search_active.emit(True"), 1)
        start = src.index('_search_tool = str(getattr(self, "_composer_knowledge_tool", "") or "").lower()')
        block = src[start:][:700]
        self.assertLess(block.index("if composer_tool_searches_web(_search_tool):"), block.index("self.web_search_active.emit(True"))
        self.assertLess(block.index("self.web_search_active.emit(True"), block.index("else:"))
        self.assertIn("HELP_SEARCH_STATUS if _search_tool == \"help\" else LIBRARY_SEARCH_STATUS", block)
        hint = src[src.index('self.status_update.emit("🔎 Sources found, none relevant enough")') :][:400]
        self.assertLess(hint.index("if composer_tool_searches_web(_search_tool):"), hint.index("web_search_outcome_hint.emit"))


if __name__ == "__main__":
    unittest.main()
