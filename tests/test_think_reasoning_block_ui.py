"""Think fixes in the chat view: the collapsed reasoning block and its routing."""
from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from PyQt6.QtWidgets import QApplication

from ui.views.conversations_view import (
    AgentMessageContainer,
    AgentMessageLabel,
    ConversationsView,
    ReasoningBlock,
)


class TestReasoningBlock(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Made here, not at import: an app made while pytest collects comes
        # before conftest's QubeApplication and stays for the whole run.
        cls._app = QApplication.instance() or QApplication([])

    def test_collapsed_while_streaming_then_titled(self) -> None:
        block = ReasoningBlock()
        self.assertTrue(block.title().startswith("Thinking…"))
        self.assertFalse(block.is_expanded())
        block.append("First, ")
        block.append("add.")
        self.assertEqual(block.text(), "First, add.")
        block.finish(34.4, "")
        self.assertTrue(block.is_finished())
        self.assertEqual(block.title(), "Thought for 34 s")
        block.set_expanded(True)
        self.assertTrue(block.is_expanded())
        block.set_expanded(False)
        self.assertFalse(block.is_expanded())

    def test_cut_short_title(self) -> None:
        block = ReasoningBlock()
        block.finish(300.0, "time")
        self.assertEqual(block.title(), "Thought for 300 s (cut short)")

    def test_cut_short_after_the_end(self) -> None:
        """An external server is asked again, without thinking, only when the thinking is over (CD57)."""
        block = ReasoningBlock()
        block.append("weighing")
        block.finish(12.0)
        self.assertEqual(block._toggle.text(), "Thought for 12 s")
        block.finish(40.0, "tokens")
        self.assertEqual(block._toggle.text(), "Thought for 12 s (cut short)")
        block.finish(40.0)
        self.assertEqual(block._toggle.text(), "Thought for 12 s (cut short)")

    def test_saved_block(self) -> None:
        block = ReasoningBlock.from_saved({"text": "Because.", "seconds": 0})
        self.assertTrue(block.is_finished())
        self.assertEqual(block.text(), "Because.")
        self.assertEqual(block.title(), "Thought for a moment")

    def test_block_sits_above_the_answer(self) -> None:
        container = AgentMessageContainer()
        agent = AgentMessageLabel()
        container.attach_agent(agent)
        block = ReasoningBlock(container)
        container.attach_reasoning(block)
        self.assertIs(container.reasoning_block(), block)
        self.assertIs(container._layout.itemAt(0).widget(), block)
        self.assertIs(container._layout.itemAt(1).widget(), agent)


class TestReasoningRouting(unittest.TestCase):
    def _view(self, active: str) -> SimpleNamespace:
        return SimpleNamespace(
            active_session_id=active,
            _pending_stream_reasoning_by_session={},
            _pending_stream_reasoning_end_by_session={},
            log_agent_reasoning=MagicMock(),
            finish_agent_reasoning=MagicMock(),
        )

    def test_active_chat_shows_reasoning(self) -> None:
        view = self._view("s1")
        ConversationsView.on_llm_reasoning_streamed(view, "s1", "Hmm.")
        ConversationsView.on_llm_reasoning_finished(view, "s1", {"seconds": 3.0})
        view.log_agent_reasoning.assert_called_once_with("Hmm.")
        view.finish_agent_reasoning.assert_called_once_with({"seconds": 3.0})

    def test_other_chat_buffers_reasoning(self) -> None:
        view = self._view("s1")
        ConversationsView.on_llm_reasoning_streamed(view, "s2", "Hm")
        ConversationsView.on_llm_reasoning_streamed(view, "s2", "m.")
        ConversationsView.on_llm_reasoning_finished(view, "s2", {"seconds": 3.0})
        view.log_agent_reasoning.assert_not_called()
        self.assertEqual(view._pending_stream_reasoning_by_session, {"s2": "Hmm."})
        self.assertEqual(view._pending_stream_reasoning_end_by_session, {"s2": {"seconds": 3.0}})


if __name__ == "__main__":
    unittest.main()
