"""Tests for turn diagnostics bundle builder and forensics payload."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from core.database import DatabaseManager
from core.knowledge.ui_sources_payload import (
    decode_forensics_payload,
    encode_sources_payload,
)
from core.turn_diagnostics_bundle import build_turn_diagnostics_bundle
from core.turn_forensics import (
    build_turn_forensics_snapshot,
    parse_diagnostics_tool_id,
)


class TestTurnDiagnostics(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db = DatabaseManager(str(Path(self._tmpdir.name) / "test.db"))
        self.sid = self.db.create_session("Diagnostics test")

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_parse_diagnostics_tool_id(self) -> None:
        self.assertEqual(parse_diagnostics_tool_id("diagnostics"), (None, 0))
        self.assertEqual(
            parse_diagnostics_tool_id("diagnostics::abc-123"),
            ("abc-123", 0),
        )
        self.assertEqual(
            parse_diagnostics_tool_id("diagnostics::abc-123::2"),
            ("abc-123", 2),
        )

    def test_forensics_roundtrip_in_sources_payload(self) -> None:
        forensics = build_turn_forensics_snapshot(
            routing_turn_id=7,
            effective_route="none",
            strategy="chat",
            composer_attachments=[],
        )
        raw = encode_sources_payload([], forensics=forensics)
        assert raw is not None
        decoded = decode_forensics_payload(raw)
        assert decoded is not None
        self.assertEqual(decoded.get("routing_turn_id"), 7)

    def test_build_bundle_for_session_with_assistant(self) -> None:
        user_id = self.db.add_message(self.sid, "user", "What is Kathmandu?")
        self.assertTrue(user_id)
        forensics = build_turn_forensics_snapshot(
            routing_turn_id=1,
            effective_route="none",
            strategy="attachment_tool_internet",
        )
        payload = encode_sources_payload(
            [{"id": 1, "type": "web", "filename": "example.com"}],
            forensics=forensics,
        )
        aid = self.db.add_message(
            self.sid,
            "assistant",
            "Kathmandu is the capital of Nepal. [1]",
            sources_json=payload,
        )
        bundle = build_turn_diagnostics_bundle(
            self.db,
            session_id=self.sid,
            target_assistant_message_id=aid,
            routing_debug_buffer=None,
        )
        self.assertEqual(bundle.get("target_assistant_message_id"), aid)
        self.assertIn("target_turn", bundle)
        self.assertEqual(
            bundle.get("orchestration", {}).get("forensics", {}).get("routing_turn_id"),
            1,
        )
        orch = bundle.get("orchestration") or {}
        self.assertEqual(orch.get("routing", {}).get("status"), "recorded")
        src_summary = (bundle.get("retrieval") or {}).get("sources_summary") or {}
        self.assertEqual(src_summary.get("count"), 1)
        cites = bundle.get("citations") or {}
        self.assertEqual(cites.get("verdict"), "bracket_tokens_match_sources")

    def test_citation_verdict_when_no_brackets_in_text(self) -> None:
        sid = self.db.create_session("Cit test")
        payload = encode_sources_payload(
            [{"id": 1, "type": "web", "url": "https://example.com", "title": "Ex"}]
        )
        aid = self.db.add_message(
            sid,
            "assistant",
            "Answer with no numeric cite tokens.",
            sources_json=payload,
        )
        bundle = build_turn_diagnostics_bundle(
            self.db, session_id=sid, target_assistant_message_id=aid
        )
        self.assertEqual(
            (bundle.get("citations") or {}).get("verdict"),
            "sources_attached_no_bracket_tokens_in_stored_text",
        )
        self.assertTrue((bundle.get("logging_state") or {}).get("routing_debug_log_enabled") is not None)


_INSTRUCTIONS = {
    "instructions_active": True,
    "instructions_profile_id": "p-1",
    "instructions_chars": 91,
    "instructions_hash8": "0badf00d",
    "instructions_governs": ["format", "length"],
    "soft_hints_dropped": ["reply_shape.structured_default"],
    "instructions_skipped_reason": "",
}


class TestInstructionsInDiagnostics(unittest.TestCase):
    """U3c (§5.9): wherever @diagnostics finds the turn's routing record, the instructions fields come with it."""

    def _record(self, *, with_instructions: bool):
        from mcp.routing_debug import RoutingDebugBuffer, build_record

        buf = RoutingDebugBuffer()
        buf.append(build_record(query="q", decision={"route": "none", "strategy": "adaptive_v4"}, session_id="s1", turn_id=3))
        if with_instructions:
            buf.merge_instructions_into_latest(dict(_INSTRUCTIONS))
        return buf.latest()

    def test_the_stored_copy_keeps_them(self) -> None:
        forensics = build_turn_forensics_snapshot(routing_turn_id=3, routing_record=self._record(with_instructions=True))
        self.assertEqual(forensics["routing_summary"]["instructions"], _INSTRUCTIONS)
        bare = build_turn_forensics_snapshot(routing_turn_id=3, routing_record=self._record(with_instructions=False))
        self.assertNotIn("instructions", bare["routing_summary"])

    def test_the_live_buffer_shows_them(self) -> None:
        from core.turn_diagnostics_bundle import _compact_routing_record

        self.assertEqual(_compact_routing_record(self._record(with_instructions=True))["instructions"], _INSTRUCTIONS)
        self.assertNotIn("instructions", _compact_routing_record(self._record(with_instructions=False)))

    def test_the_log_shows_them(self) -> None:
        from unittest.mock import patch

        from core.turn_diagnostics_bundle import _find_routing_in_jsonl
        from mcp.routing_debug import serialize_record_for_log

        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "routing_debug.log"
            lines = [serialize_record_for_log(self._record(with_instructions=flag)) for flag in (False, True)]
            lines[0]["turn_id"] = 2
            log.write_text("\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")
            with patch("core.turn_diagnostics_bundle.default_routing_debug_log_path", return_value=log):
                self.assertEqual(_find_routing_in_jsonl(session_id="s1", turn_id=3)["instructions"], _INSTRUCTIONS)
                self.assertNotIn("instructions", _find_routing_in_jsonl(session_id="s1", turn_id=2))


class TestTurnDiagnosticsPromptFormat(unittest.TestCase):
    def test_format_context_wraps_json(self) -> None:
        from core.turn_diagnostics_prompts import format_turn_diagnostics_context

        text = format_turn_diagnostics_context({"schema_version": 1, "x": 1})
        self.assertIn("TURN DIAGNOSTICS BUNDLE", text)
        self.assertIn('"schema_version"', text)

class TestInstructionsSectionInTheDiagnosticsText(unittest.TestCase):
    """U3f (UV99): the section on the instructions fields comes only when the explained turn involved a profile."""

    @staticmethod
    def _bundle(fields) -> dict:
        return {"orchestration": {"routing": {"status": "recorded", "record": {"instructions": fields}}}}

    def test_which_turns_bring_the_section(self) -> None:
        from core.turn_diagnostics_prompts import explained_turn_involved_instructions as involved

        cases = (
            ({"instructions_active": True, "instructions_skipped_reason": ""}, True),
            ({"instructions_active": False, "instructions_skipped_reason": "window"}, True),
            ({"instructions_active": False, "instructions_skipped_reason": "none_active"}, False),
            ({"instructions_active": False, "instructions_skipped_reason": "diagnostics"}, False),
            ({"instructions_active": "true"}, False),  # only the record's own boolean counts
            ({}, False),
            (None, False),
        )
        for fields, expected in cases:
            with self.subTest(fields=fields):
                self.assertIs(involved(self._bundle(fields)), expected)
        for bundle in (None, {}, {"error": "bundle_build_failed"}, {"orchestration": {"routing": {"status": "not_recorded"}}},
                       {"orchestration": {"routing": {"record": None}}}, {"orchestration": "x"}):
            with self.subTest(bundle=bundle):
                self.assertFalse(involved(bundle))

    def test_the_text_with_and_without_the_section(self) -> None:
        from core.turn_diagnostics_prompts import (
            _DIAGNOSTICS_SYSTEM_ADDENDUM,
            _INSTRUCTIONS_FIELDS_SECTION,
            diagnostics_system_addendum,
        )

        self.assertEqual(diagnostics_system_addendum(), _DIAGNOSTICS_SYSTEM_ADDENDUM)
        self.assertEqual(diagnostics_system_addendum(self._bundle({"instructions_active": False,
                                                                   "instructions_skipped_reason": "none_active"})),
                         _DIAGNOSTICS_SYSTEM_ADDENDUM)
        with_section = diagnostics_system_addendum(self._bundle({"instructions_active": True}))
        self.assertEqual(with_section, _DIAGNOSTICS_SYSTEM_ADDENDUM + "\n\n" + _INSTRUCTIONS_FIELDS_SECTION)
        for field in ("instructions_active", "instructions_governs", "soft_hints_dropped", "instructions_skipped_reason"):
            self.assertIn(field, _INSTRUCTIONS_FIELDS_SECTION)
        self.assertIn("NOT sent", _INSTRUCTIONS_FIELDS_SECTION)
