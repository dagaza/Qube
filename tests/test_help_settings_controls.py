"""Tests for generated settings controls extraction."""

from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from core.help_settings_controls import (
    extract_settings_controls,
    generate_all_settings_controls,
    generate_settings_controls_markdown,
    settings_section_slug,
)
from ui.views.settings.registry import SETTINGS_SECTIONS


class HelpSettingsControlsTests(unittest.TestCase):
    def test_all_sections_have_controls_fragments(self) -> None:
        fragments = generate_all_settings_controls()
        self.assertEqual(len(fragments), len(SETTINGS_SECTIONS))
        for section in SETTINGS_SECTIONS:
            slug = settings_section_slug(section.id)
            self.assertIn(f"controls/{slug}.md", fragments)

    def test_ai_models_includes_gpu_layers(self) -> None:
        labels = [entry.label for entry in extract_settings_controls("ai.models")]
        self.assertIn("GPU offload layers", labels)

    def test_notifications_includes_dnd(self) -> None:
        labels = [entry.label for entry in extract_settings_controls("notifications")]
        joined = "\n".join(labels)
        self.assertIn("Do Not Disturb", joined)

    def test_memory_includes_enrichment_toggle(self) -> None:
        labels = [entry.label for entry in extract_settings_controls("memory")]
        self.assertIn("Enable Memory Enrichment & Reflection (Requires more RAM)", labels)

    def test_knowledge_includes_library_search_phrases(self) -> None:
        labels = [entry.label for entry in extract_settings_controls("knowledge")]
        self.assertIn("Enable Local Knowledge Base", labels)
        self.assertIn("Enable NLP Auto-Activator", labels)

    def test_knowledge_includes_library_pro_depth(self) -> None:
        labels = [entry.label for entry in extract_settings_controls("knowledge")]
        self.assertIn("Default precision ingest on import", labels)
        self.assertIn("Precision retrieval", labels)

    def test_knowledge_includes_reranker_controls(self) -> None:
        labels = [entry.label for entry in extract_settings_controls("knowledge")]
        self.assertIn("Relevance reranker for knowledge sources", labels)
        self.assertIn("Download relevance reranker", labels)
        self.assertIn("Download multilingual reranker", labels)

    def test_download_status_texts_are_not_listed_as_controls(self) -> None:
        # S69 (V275): the reranker rows' "is not downloaded yet …" texts were listed, cut mid-sentence.
        for section in SETTINGS_SECTIONS:
            for entry in extract_settings_controls(section.id):
                lowered = entry.label.lower()
                with self.subTest(section=section.id, label=entry.label):
                    self.assertNotIn("is not downloaded yet", lowered)
                    self.assertNotIn("is not installed", lowered)
                    self.assertNotIn("are not ready", lowered)

    def test_generated_markdown_banner(self) -> None:
        text = generate_settings_controls_markdown("memory")
        self.assertIn("GENERATED CONTROLS", text)
        self.assertIn("Reset to default configuration", text)

    def test_themes_includes_per_card_wallpaper_actions(self) -> None:
        from core.help_settings_controls import _read_section_sources, extract_settings_controls

        source = _read_section_sources("appearance.themes")
        self.assertIn("themes_library_apply_btn", source)
        self.assertIn("themes_library_revert_btn", source)
        self.assertNotIn("Same as Chat", source)
        labels = [entry.label for entry in extract_settings_controls("appearance.themes")]
        self.assertIn("Apply", labels)
        self.assertIn("Revert", labels)

    def test_themes_includes_theme_pack_actions(self) -> None:
        labels = [entry.label for entry in extract_settings_controls("appearance.themes")]
        self.assertIn("Import theme pack…", labels)
        self.assertIn("Export theme pack…", labels)

    def test_help_uninstall_labels_stable_across_platforms(self) -> None:
        labels = [entry.label for entry in extract_settings_controls("help")]
        self.assertIn("Remove Qube package only… (Linux)", labels)
        self.assertIn("Remove Qube app only… (macOS)", labels)
        self.assertNotIn("Remove Qube package only…", labels)

    def test_privacy_data_includes_audit_controls(self) -> None:
        labels = [entry.label for entry in extract_settings_controls("privacy.data")]
        joined = "\n".join(labels)
        self.assertIn("Privacy tier", joined)
        self.assertIn("Hybrid Internet Mode", joined)
        self.assertIn("Open Telemetry → Web discovery", joined)
        self.assertIn("Open logs folder", joined)
        self.assertIn("What leaves your device", joined)

    def test_diagnostics_source_includes_open_logs_folder(self) -> None:
        from core.help_settings_controls import _read_section_sources

        text = _read_section_sources("diagnostics")
        self.assertIn("Open logs folder", text)

    def test_license_includes_import_and_remove(self) -> None:
        labels = [entry.label for entry in extract_settings_controls("license")]
        self.assertIn("Activate license key", labels)
        self.assertIn("Import license file", labels)
        self.assertIn("Remove cached license", labels)

    def test_advanced_source_is_json_editor_only(self) -> None:
        from core.help_settings_controls import _read_section_sources

        text = _read_section_sources("advanced")
        self.assertIn("Edit settings.json", text)
        self.assertNotIn("open_logs_folder_btn", text)
        self.assertNotIn("import_license_btn", text)

    def test_ai_models_lists_the_custom_instructions_card_where_the_page_shows_it(self) -> None:
        """U4c: the card's module is read where ai_models.py builds it, between Generation and Chat style."""
        entries = extract_settings_controls("ai.models")
        subsections = list(dict.fromkeys(entry.subsection for entry in entries))
        at = subsections.index("Custom instructions")
        self.assertEqual(subsections[at - 1 : at + 2], ["Generation", "Custom instructions", "Chat style"])
        labels = [entry.label for entry in entries if entry.subsection == "Custom instructions"]
        self.assertEqual(labels, ["Dismiss", "Profile", "New", "Rename", "Duplicate", "Delete"])

    def test_a_card_module_is_read_at_the_line_that_builds_it(self) -> None:
        from core.help_settings_controls import _SECTIONS_DIR, _read_section_sources

        text = _read_section_sources("ai.models")
        card = (_SECTIONS_DIR / "ai_models_instructions.py").read_text(encoding="utf-8")
        page = (_SECTIONS_DIR / "ai_models.py").read_text(encoding="utf-8")
        self.assertEqual(text.count(card), 1)
        call = text.index("build_instructions_card(host")
        self.assertEqual(text.index(card), text.index("\n", call) + 1)
        self.assertEqual(text.replace(card + "\n", "", 1), page)

    def test_a_card_module_whose_call_is_missing_is_read_after_the_files_before_it(self) -> None:
        from unittest.mock import patch

        import core.help_settings_controls as controls

        with patch.dict(controls._CARD_BUILT_AT, {"ai_models_instructions.py": "no_such_builder(host"}):
            text = controls._read_section_sources("ai.models")
        card = (controls._SECTIONS_DIR / "ai_models_instructions.py").read_text(encoding="utf-8")
        self.assertTrue(text.endswith("\n" + card))


if __name__ == "__main__":
    unittest.main()
