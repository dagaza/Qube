"""When a chat gets its automatic sidebar title (title barrage, step 4)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from core.database import DatabaseManager
from core.output_degeneration import HISTORY_SUPPRESSION_PLACEHOLDER
from core.knowledge.deep_research_export import DEEP_RESEARCH_REPORT_HEADING
from core.session_titling import (
    MAX_TITLING_USER_TURNS,
    PLACEHOLDER_SESSION_TITLES,
    TitleRequest,
    is_titleable_reply,
    title_request_for_session,
)
from core.title_generation_experiment import TitleExperimentRun

NATIVE_ERROR = "Native model not loaded, please load a model first or use the external server mode"


def _u(text: str) -> dict:
    return {"role": "user", "content": text}


def _a(text: str) -> dict:
    return {"role": "assistant", "content": text}


class TestTitleRequestForSession(unittest.TestCase):
    def test_first_exchange_is_titled(self) -> None:
        req = title_request_for_session(
            [_u("Sourdough starter tips"), _a("Feed it daily.")], "New Conversation"
        )
        self.assertEqual(req, TitleRequest("Sourdough starter tips", "Feed it daily."))

    def test_every_placeholder_title_is_eligible(self) -> None:
        for title in sorted(PLACEHOLDER_SESSION_TITLES) + [" New Conversation ", None]:
            with self.subTest(title=title):
                self.assertIsNotNone(title_request_for_session([_u("q"), _a("a")], title))

    def test_title_set_by_the_user_is_kept(self) -> None:
        self.assertIsNone(title_request_for_session([_u("q"), _a("a")], "My bread notes"))

    def test_error_and_suppressed_replies_are_not_titled(self) -> None:
        for reply in (NATIVE_ERROR, HISTORY_SUPPRESSION_PLACEHOLDER, "", "   "):
            with self.subTest(reply=reply):
                self.assertFalse(is_titleable_reply(reply))
                self.assertIsNone(
                    title_request_for_session([_u("Best hiking trails near Denver"), _a(reply)], "New Conversation")
                )

    def test_turn_without_a_saved_reply_is_not_titled(self) -> None:
        self.assertIsNone(title_request_for_session([_u("q")], "New Conversation"))
        self.assertIsNone(title_request_for_session([_u("q"), _a("a"), _u("q2")], "New Conversation"))
        self.assertIsNone(title_request_for_session([], "New Conversation"))

    def test_retry_after_a_reply_that_was_not_saved(self) -> None:
        # The first turn failed without saving a reply; the user asked again.
        req = title_request_for_session(
            [_u("Who won the game last night?"), _u("Who won the game last night, and the score?"), _a("The home team, 3-1.")],
            "New Conversation",
        )
        self.assertEqual(req, TitleRequest("Who won the game last night, and the score?", "The home team, 3-1."))

    def test_retry_after_an_error_reply(self) -> None:
        req = title_request_for_session(
            [_u("Best hiking trails near Denver"), _a(NATIVE_ERROR), _u("Best hiking trails near Denver"), _a("Try Mount Falcon.")],
            "New Conversation",
        )
        self.assertEqual(req, TitleRequest("Best hiking trails near Denver", "Try Mount Falcon."))

    def test_untitled_chat_is_retried_only_while_young(self) -> None:
        history: list[dict] = []
        for i in range(MAX_TITLING_USER_TURNS):
            history += [_u(f"q{i}"), _a(f"a{i}")]
            self.assertIsNotNone(title_request_for_session(history, "New Conversation"))
        history += [_u("later"), _a("later answer")]
        self.assertIsNone(title_request_for_session(history, "New Conversation"))

    def test_other_roles_are_ignored(self) -> None:
        req = title_request_for_session(
            [_u("q"), {"role": "system", "content": "notice"}, _a("a")], "New Conversation"
        )
        self.assertEqual(req, TitleRequest("q", "a"))


class _Base(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db = DatabaseManager(str(Path(self._tmpdir.name) / "test.db"))

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _session(self, title: str, *messages: dict) -> str:
        sid = self.db.create_session(title)
        # Explicit, increasing timestamps: history is ordered by a 1-second timestamp.
        for i, m in enumerate(messages):
            self.db.add_message(sid, m["role"], m["content"], timestamp=f"2026-01-01 00:00:{i:02d}")
        return sid

    def _title(self, sid: str) -> str:
        return (self.db.get_session(sid) or {}).get("title") or ""


class TestRenameSessionIfTitleIn(_Base):
    def test_renames_a_placeholder(self) -> None:
        sid = self._session("New Conversation")
        self.assertTrue(self.db.rename_session_if_title_in(sid, "Sourdough Tips", PLACEHOLDER_SESSION_TITLES))
        self.assertEqual(self._title(sid), "Sourdough Tips")

    def test_keeps_a_title_the_user_set(self) -> None:
        sid = self._session("My bread notes")
        self.assertFalse(self.db.rename_session_if_title_in(sid, "Sourdough Tips", PLACEHOLDER_SESSION_TITLES))
        self.assertEqual(self._title(sid), "My bread notes")

    def test_unknown_session_and_empty_title_set(self) -> None:
        self.assertFalse(self.db.rename_session_if_title_in("missing", "X", PLACEHOLDER_SESSION_TITLES))
        sid = self._session("New Conversation")
        self.assertFalse(self.db.rename_session_if_title_in(sid, "X", []))


class TestCheckForTitling(_Base):
    def _check(self, sid: str) -> MagicMock:
        from ui.main_window import MainWindow

        client = MagicMock()
        host = SimpleNamespace(db=self.db, _sidecar_client=client)
        MainWindow._check_for_titling(host, sid, "ignored: titling reads the saved history")
        return client

    def test_first_real_reply_is_titled(self) -> None:
        sid = self._session("New Conversation", _u("Sourdough starter tips"), _a("Feed it daily."))
        self._check(sid).enqueue_title.assert_called_once_with(
            "Sourdough starter tips", sid, assistant_reply="Feed it daily."
        )

    def test_error_reply_is_not_titled(self) -> None:
        sid = self._session("New Conversation", _u("Best hiking trails near Denver"), _a(NATIVE_ERROR))
        self._check(sid).enqueue_title.assert_not_called()

    def test_renamed_chat_is_not_titled(self) -> None:
        sid = self._session("Trip planning", _u("Best hiking trails near Denver"), _a("Try Mount Falcon."))
        self._check(sid).enqueue_title.assert_not_called()

    def test_chat_whose_first_reply_failed_is_titled_on_the_retry(self) -> None:
        sid = self._session("New Conversation", _u("Who won the game?"), _u("Who won the game last night?"), _a("The home team."))
        self._check(sid).enqueue_title.assert_called_once_with(
            "Who won the game last night?", sid, assistant_reply="The home team."
        )


class TestDeepResearchTitling(_Base):
    """Its report doesn't come from the chat's worker, so nothing asked for a title."""

    def _finish(self, sid: str, saved: str, **payload) -> MagicMock:
        import main
        from ui.main_window import MainWindow

        client = MagicMock()

        def save(_payload: dict) -> None:
            if saved:
                self.db.add_message(sid, "assistant", saved, timestamp="2026-01-01 00:01:00")

        window = SimpleNamespace(db=self.db, _sidecar_client=client, conversations_view=SimpleNamespace(on_deep_research_finished=save, active_session_id=sid))
        window._check_for_titling = lambda *a: MainWindow._check_for_titling(window, *a)
        app = SimpleNamespace(window=window, _set_deep_research_presence=lambda **_k: None)
        main.Qube._on_deep_research_finished(app, {"session_id": sid, "status": "ok", **payload})
        return client

    def test_the_question_makes_the_title(self) -> None:
        sid = self._session("New Conversation", _u("How do heat pumps work?"))
        self._finish(sid, f"{DEEP_RESEARCH_REPORT_HEADING}\n\n**Query:** Heat pumps").enqueue_title.assert_called_once_with(
            "How do heat pumps work?", sid, assistant_reply=""
        )

    def test_no_title(self) -> None:
        report = f"{DEEP_RESEARCH_REPORT_HEADING}\n\nText"
        for title, saved, status in (("My heating", report, "ok"), ("New Conversation", "", "cancelled"), ("New Conversation", "**Deep research failed:** Busy", "error")):
            sid = self._session(title, _u("How do heat pumps work?"))
            self._finish(sid, saved, status=status).enqueue_title.assert_not_called()


class TestSidecarTitleApply(_Base):
    """``SidecarLlmWorker._do_title`` only replaces a placeholder title."""

    def _do_title(self, sid: str, *, run_side_effect=None) -> tuple[MagicMock, MagicMock]:
        from workers.sidecar_llm_worker import SidecarLlmWorker

        host = SimpleNamespace(
            db=self.db,
            model=None,
            active_model_path="",
            active_chat_format="chatml",
            telemetry=MagicMock(),
            title_generated=MagicMock(),
            _sync_telemetry_runtime=MagicMock(),
        )
        run = TitleExperimentRun(profile_id="B", final_title="Sourdough Starter Tips")
        generate = MagicMock(return_value=run, side_effect=run_side_effect)
        with patch("workers.sidecar_llm_worker.run_title_generation", generate), patch(
            "workers.sidecar_llm_worker.log_title_experiment_run"
        ), patch("workers.sidecar_llm_worker.get_sidecar_title_inference_profile", return_value="B"), patch(
            "workers.sidecar_llm_worker.get_sidecar_title_context_mode", return_value="full"
        ):
            SidecarLlmWorker._do_title(
                host, {"op": "title", "session_id": sid, "user_prompt": "Sourdough starter tips", "assistant_reply": "x"}
            )
        return generate, host.title_generated

    def test_placeholder_is_replaced(self) -> None:
        sid = self._session("New Conversation")
        generate, emitted = self._do_title(sid)
        generate.assert_called_once()
        emitted.emit.assert_called_once_with(sid, "Sourdough Starter Tips")
        self.assertEqual(self._title(sid), "Sourdough Starter Tips")

    def test_renamed_while_queued_skips_generation(self) -> None:
        sid = self._session("My bread notes")
        generate, emitted = self._do_title(sid)
        generate.assert_not_called()
        emitted.emit.assert_not_called()
        self.assertEqual(self._title(sid), "My bread notes")

    def test_renamed_during_generation_is_kept(self) -> None:
        sid = self._session("New Conversation")
        run = TitleExperimentRun(profile_id="B", final_title="Sourdough Starter Tips")

        def rename_then_return(*_args, **_kwargs):
            self.db.rename_session(sid, "My bread notes")
            return run

        _generate, emitted = self._do_title(sid, run_side_effect=rename_then_return)
        emitted.emit.assert_not_called()
        self.assertEqual(self._title(sid), "My bread notes")


if __name__ == "__main__":
    unittest.main()
