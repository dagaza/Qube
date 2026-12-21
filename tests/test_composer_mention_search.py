"""Tests for unified composer @-mention search."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock

from core.composer_attachments import ComposerAttachment, composer_tools_for_palette
from core.composer_commands import ComposerCommand
from core.composer_mention_search import (
    ComposerPaletteView,
    _names_first,
    group_search_hits,
    MentionSearchHit,
    rank_tools_for_query,
    resolve_palette_view,
    resolve_scoped_filter,
    search_composer_mentions,
    section_label,
)
from core.composer_skills import ComposerSkillMention


class TestResolveScopedFilter(unittest.TestCase):
    def test_tools_consumed(self) -> None:
        self.assertEqual(resolve_scoped_filter("tool", "tools"), "")
        self.assertEqual(resolve_scoped_filter("tool", "tool"), "")

    def test_partial_category_not_consumed_in_scoped(self) -> None:
        self.assertEqual(resolve_scoped_filter("file", "fil"), "fil")

    def test_library_not_used_as_file_filter(self) -> None:
        self.assertEqual(resolve_scoped_filter("file", "library"), "")
        self.assertEqual(resolve_scoped_filter("file", "lib"), "")

    def test_internet_is_item_filter(self) -> None:
        self.assertEqual(resolve_scoped_filter("tool", "internet"), "internet")


class TestResolvePaletteView(unittest.TestCase):
    def test_empty_browse(self) -> None:
        self.assertEqual(resolve_palette_view("", scoped_kind=None), ComposerPaletteView.BROWSE)

    def test_query_search(self) -> None:
        self.assertEqual(
            resolve_palette_view("inter", scoped_kind=None), ComposerPaletteView.SEARCH
        )

    def test_scoped_wins(self) -> None:
        self.assertEqual(
            resolve_palette_view("inter", scoped_kind="tool"), ComposerPaletteView.SCOPED
        )


class TestSearchComposerMentions(unittest.TestCase):
    def test_internet_finds_tool(self) -> None:
        hits = search_composer_mentions("internet", db=None, store=None)
        tool_hits = [h for h in hits if h.section == "tools"]
        self.assertTrue(any(h.label == "Internet" for h in tool_hits))

    def test_inter_alias_finds_internet(self) -> None:
        hits = search_composer_mentions("inter", db=None, store=None)
        self.assertTrue(any(h.label == "Internet" for h in hits))

    def test_web_alias_finds_internet(self) -> None:
        hits = search_composer_mentions("web", db=None, store=None)
        self.assertTrue(any(h.label == "Internet" for h in hits))

    def test_includes_category_row_for_to(self) -> None:
        hits = search_composer_mentions("to", db=None, store=None)
        self.assertTrue(any(h.section == "categories" and h.label == "Tools" for h in hits))

    def test_files_from_db(self) -> None:
        db = MagicMock()
        db.get_user_library_documents_for_composer.return_value = [
            {"filename": "Internet Policy.pdf", "chunk_count": 3},
        ]
        db.get_sessions_for_sidebar_search.return_value = []
        hits = search_composer_mentions("internet", db=db, store=None)
        self.assertTrue(any(h.section == "files" for h in hits))

    def test_scientific_finds_single_evidence_tool(self) -> None:
        hits = search_composer_mentions("scientific", db=None, store=None)
        tool_hits = [h for h in hits if h.section == "tools"]
        evidence = [h for h in tool_hits if h.label == "Scientific literature"]
        self.assertEqual(len(evidence), 1)
        self.assertEqual(evidence[0].payload.id, "evidence")

    def test_science_id_finds_alias_tool(self) -> None:
        hits = search_composer_mentions("science", db=None, store=None)
        tool_hits = [h for h in hits if h.section == "tools" and h.payload.id == "science"]
        self.assertEqual(len(tool_hits), 1)


class TestGroupSearchHits(unittest.TestCase):
    # UD80: sections follow their best match, so Enter, which takes the first row, picks it. Until U4h the
    # Categories section came first whatever its score, and this test said so (UV109).
    def test_sections_follow_their_best_match(self) -> None:
        hits = [
            MentionSearchHit("commands", 50, "C", "", "c"),
            MentionSearchHit("tools", 90, "T", "", "t"),
            MentionSearchHit("categories", 40, "Cat", "", "cat"),
        ]
        sections = [h.section for h in group_search_hits(hits)]
        self.assertEqual(sections, ["tools", "commands", "categories"])

    def test_equal_matches_keep_the_fixed_order(self) -> None:
        hits = [
            MentionSearchHit("commands", 80, "C", "", "c"),
            MentionSearchHit("files", 80, "F", "", "f"),
            MentionSearchHit("tools", 80, "T", "", "t"),
            MentionSearchHit("categories", 80, "Cat", "", "cat"),
        ]
        sections = [h.section for h in group_search_hits(hits)]
        self.assertEqual(sections, ["categories", "tools", "files", "commands"])

    def test_rows_within_a_section_by_score(self) -> None:
        hits = [
            MentionSearchHit("tools", 40, "Low", "", "low"),
            MentionSearchHit("tools", 80, "High", "", "high"),
        ]
        self.assertEqual([h.label for h in group_search_hits(hits)], ["High", "Low"])

    def test_a_boost_orders_rows_not_the_section(self) -> None:
        # An integration used recently has 200 more in its score; its section still ranks by its match.
        hits = [
            MentionSearchHit("integrations", 250, "Recent", "", "recent", rank=50),
            MentionSearchHit("integrations", 80, "Other", "", "other", rank=80),
            MentionSearchHit("tools", 100, "Tool", "", "tool"),
        ]
        grouped = group_search_hits(hits)
        self.assertEqual([h.label for h in grouped], ["Tool", "Recent", "Other"])

    def test_section_label(self) -> None:
        self.assertEqual(section_label("tools"), "Tools")


def _first(query: str, db=None) -> str:
    """What Enter picks: the first row of the search."""
    hits = search_composer_mentions(query, db=db, store=None)
    payload = hits[0].payload
    if isinstance(payload, tuple):
        return f"category:{payload[1]}"
    if isinstance(payload, ComposerAttachment):
        return f"{payload.kind}:{payload.id}"
    if isinstance(payload, ComposerSkillMention):
        return f"skill:{payload.id}"
    if isinstance(payload, ComposerCommand):
        return f"command:{payload.id}"
    return repr(payload)


class TestNamesBeforeDescriptions(unittest.TestCase):
    """UD80 (UV109): a name typed after @ comes first, before what only a description or subtitle matches."""

    def test_names_first(self) -> None:
        self.assertEqual(_names_first(0, 80), 40)
        self.assertEqual(_names_first(0, 50), 25)
        self.assertEqual(_names_first(75, 80), 75)
        self.assertEqual(_names_first(0, 0), 0)

    def test_tools_before_categories_that_match_by_subtitle(self) -> None:
        cases = {
            "library": "tool:library", "lib": "tool:library", "libr": "tool:library", "li": "tool:library",
            "internet": "tool:internet", "int": "tool:internet", "inte": "tool:internet",
            "inter": "tool:internet", "net": "tool:internet", "web": "tool:internet",
            "memory": "tool:memory", "mem": "tool:memory", "me": "tool:memory",
            "he": "tool:help", "help": "tool:help", "fe": "tool:fetch", "wiki": "tool:wikipedia",
            "deep": "tool:research", "under": "tool:diagnostics", "diagnostics": "tool:diagnostics",
        }
        for query, expected in cases.items():
            with self.subTest(query=query):
                self.assertEqual(_first(query), expected)

    def test_a_category_named_comes_first(self) -> None:
        cases = {
            "file": "category:file", "files": "category:file", "tool": "category:tool",
            "tools": "category:tool", "conv": "category:conversation", "chat": "category:conversation",
            "skills": "category:skill", "commands": "category:command",
        }
        for query, expected in cases.items():
            with self.subTest(query=query):
                self.assertEqual(_first(query), expected)

    def test_a_description_match_is_still_listed(self) -> None:
        # Ranked lower, not dropped: "preprints" is only in Scientific literature's description.
        hits = search_composer_mentions("preprints", db=None, store=None)
        self.assertIn("evidence", [getattr(h.payload, "id", None) for h in hits if h.section == "tools"])
        hits = search_composer_mentions("chat", db=None, store=None)
        self.assertIn("diagnostics", [getattr(h.payload, "id", None) for h in hits if h.section == "tools"])

    def test_skills_and_commands_by_name(self) -> None:
        self.assertEqual(_first("interview"), "skill:interview_preparation")
        self.assertEqual(_first("socratic"), "skill:socratic_tutor")
        self.assertEqual(_first("reset"), "command:reset_help_guidance")

    def test_files_named_like_tools(self) -> None:
        docs = [
            {"filename": "library_card_rules.pdf", "chunk_count": 3},
            {"filename": "internship_offer.pdf", "chunk_count": 4},
        ]
        db = MagicMock()
        db.get_user_library_documents_for_composer.side_effect = lambda q, limit=48: [
            d for d in docs if q in d["filename"]
        ]
        db.get_sessions_for_sidebar_search.return_value = []
        self.assertEqual(_first("library_card", db=db), "file:library_card_rules.pdf")
        self.assertEqual(_first("internship", db=db), "file:internship_offer.pdf")
        hits = search_composer_mentions("library", db=db, store=None)
        self.assertEqual(_first("library", db=db), "tool:library")
        self.assertIn("files", [h.section for h in hits])
        self.assertIn("categories", [h.section for h in hits])  # Files can still be chosen with the arrows


class TestRankToolsForQuery(unittest.TestCase):
    def test_tools_by_match(self) -> None:
        # Opened with "int", Tools lists Internet before Scientific literature, whose description has "preprints".
        ranked = [t["id"] for t in rank_tools_for_query("int", composer_tools_for_palette("int"))]
        self.assertLess(ranked.index("internet"), ranked.index("evidence"))
        self.assertEqual(ranked[0], "internet")

    def test_no_query_keeps_the_fixed_order(self) -> None:
        tools = composer_tools_for_palette("")
        self.assertEqual(rank_tools_for_query("", tools), tools)


if __name__ == "__main__":
    unittest.main()
