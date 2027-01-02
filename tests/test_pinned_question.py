"""The question stays in view, as a card at the top of the chat, while its answer is read."""

from __future__ import annotations

import types

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtCore import QEvent, QMimeData, QObject, QPoint, QPointF, Qt, QUrl
from PyQt6.QtGui import QColor, QDragEnterEvent, QFont, QFontMetrics, QPixmap
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QAbstractSlider, QApplication, QScrollArea, QWidget

from core.theme.accessors import theme_for
from core.theme.color_utils import contrast_ratio
from core.theme.schemes import BUILTIN_SCHEMES
from ui.components.pinned_question import STRIP_PX, PinnedQuestionCard, card_offset, fit_lines, question_to_pin

_LONG_QUESTION = "Why does a kiln get so hot, and what happens to the clay inside it? " * 8
_ANSWER = "It gets very warm. " * 300


def _settle() -> None:
    for _ in range(10):
        QApplication.processEvents()


@pytest.fixture
def chats():
    return {
        "one": [
            {"id": "m1", "role": "user", "content": _LONG_QUESTION},
            {"id": "m2", "role": "assistant", "content": _ANSWER},
            {"id": "m3", "role": "user", "content": "@[skill:creative_writing]"},
            {"id": "m4", "role": "assistant", "content": _ANSWER},
            {"id": "m5", "role": "user", "content": "Thanks"},
            {"id": "m6", "role": "assistant", "content": _ANSWER},
        ],
        "short": [{"id": "n1", "role": "user", "content": "Hello"}, {"id": "n2", "role": "assistant", "content": "Hi"}],
    }


@pytest.fixture
def view(module_main_window, monkeypatch, chats):
    view = module_main_window.conversations_view
    db = types.SimpleNamespace(get_session_history=lambda sid: chats.get(sid, []), get_latest_message_id=lambda *_a, **_k: "")
    monkeypatch.setattr(view, "db", db)
    for name in ("_sync_telemetry_session_egress", "_restore_session_sticky_file_chip"):
        monkeypatch.setattr(view, name, lambda *_a: None)
    before = view.active_session_id
    monkeypatch.setattr(module_main_window, "_maybe_start_local_llm_onboarding", lambda: None)  # the tour takes the keyboard
    module_main_window.show()
    _settle()
    module_main_window.resize(1400, 900)  # the smallest window has no room for the chat
    view._open_session("one")
    _settle()
    assert view.scroll_area.viewport().width() > 400
    yield view
    view._stop_transcript_timeline_scroll_anim()
    view._clear_transcript()
    view.active_session_id = before
    module_main_window.hide()
    _settle()


def _bar(view):
    return view.scroll_area.verticalScrollBar()


def _spans(view) -> list[tuple[int, int]]:
    rows = [record.wrapper.geometry() for record in view._transcript_waypoints]
    return [(row.top(), row.top() + row.height()) for row in rows]


def _card(view) -> tuple[int, int] | None:
    """Which question the card shows, and its place."""
    card = view._pinned_question
    return None if card.isHidden() else (card._index, card.y())


def _scroll(view, value: int) -> tuple[int, int] | None:
    _bar(view).setValue(value)
    return _card(view)


# ---------------------------------------------------------------- which question, and where


@pytest.mark.parametrize(
    ("scroll_top", "index"),
    [(0, None), (59, None), (60, 0), (499, 0), (500, None), (539, None), (540, 1), (9000, 1)],
)
def test_a_question_is_pinned_once_all_of_it_is_gone(scroll_top, index) -> None:
    assert question_to_pin(scroll_top, [(0, 60), (500, 540)]) == index


def test_no_questions() -> None:
    assert question_to_pin(0, []) is None


def test_the_next_question_pushes_the_card_out() -> None:
    assert card_offset(0, None, 60) == 0
    assert card_offset(400, 500, 60) == 0
    assert card_offset(470, 500, 60) == -30
    assert card_offset(500 - STRIP_PX, 500, 60) is None  # where a jump to that question stops


def test_two_lines_at_most(_qube_app) -> None:
    font, width = QFont(), 300
    metrics = QFontMetrics(font)
    assert fit_lines("Short", font, width) == ["Short"]
    assert fit_lines(" \n ", font, width) == []
    two = fit_lines("word " * 12, QFont(), metrics.horizontalAdvance("word " * 8))
    assert len(two) == 2 and " ".join(two) == ("word " * 12).strip()
    for text in (_LONG_QUESTION, "x" * 5000, "a\n\nb\n" * 400):
        lines = fit_lines(text, font, width)
        assert len(lines) == 2 and lines[1].endswith("…") and "…" not in lines[0]
        assert all(metrics.horizontalAdvance(line) <= width for line in lines)


# ---------------------------------------------------------------- in the chat


def test_it_follows_the_chat(view) -> None:
    first, second, third = _spans(view)
    height = view._pinned_question.height
    assert _scroll(view, 0) is None
    assert _scroll(view, first[1] - 1) is None  # its last line is still there
    assert _scroll(view, first[1]) == (0, 0)
    full = height()
    assert _scroll(view, second[0] - full + 10) == (0, -10)
    assert _scroll(view, second[0] - STRIP_PX) is None
    assert _scroll(view, second[0] + 5) is None
    assert _scroll(view, second[1]) == (1, 0)
    assert view._pinned_question._lines == ["Creative writing"]
    assert _scroll(view, third[1] + 300) == (2, 0)
    assert view._pinned_question._lines == ["Thanks"]
    assert _scroll(view, 0) is None


def test_a_jump_to_a_question_leaves_no_strip_of_a_card(view) -> None:
    for index in range(3):
        view._scroll_to_transcript_waypoint_index(index, animated=False)
        assert _card(view) is None


def test_a_click_goes_to_the_question(view) -> None:
    _scroll(view, _spans(view)[1][1] + 200)
    at = view._pinned_question.mapTo(view.window(), QPoint(30, 12))
    QTest.mouseClick(view.window().windowHandle(), Qt.MouseButton.LeftButton, pos=at)
    target = view._scroll_target_for_waypoint_index(1)
    for _ in range(1000):  # it glides there
        if _bar(view).value() == target:
            break
        QTest.qWait(10)
    assert _bar(view).value() == target
    assert _card(view) is None


def test_page_down_and_up_skip_no_lines(view) -> None:
    bar, step = _bar(view), QAbstractSlider.SliderAction
    bar.setValue(0)
    places = [0]
    while bar.value() < bar.maximum():
        bar.triggerAction(step.SliderPageStepAdd)
        _settle()
        covered = 0 if _card(view) is None else view._pinned_question.geometry().bottom() + 1
        assert places[-1] < bar.value() and bar.value() + covered <= places[-1] + bar.pageStep()
        places.append(bar.value())
    bar.triggerAction(step.SliderPageStepAdd)
    assert bar.value() == bar.maximum()
    while bar.value() > 0:
        before = bar.value() + (0 if _card(view) is None else view._pinned_question.geometry().bottom() + 1)
        bar.triggerAction(step.SliderPageStepSub)
        _settle()
        assert bar.value() < before and bar.value() + bar.pageStep() >= before


def test_it_goes_with_the_chat(view) -> None:
    _scroll(view, _spans(view)[0][1] + 50)
    view._open_session("short")
    assert _card(view) is None
    _settle()
    assert _card(view) is None


def test_it_keeps_the_width_of_the_chat(view) -> None:
    _scroll(view, _spans(view)[0][1] + 50)
    for width in (1150, 1500):
        view.window().resize(width, 900)
        _settle()
        _scroll(view, _spans(view)[0][1] + 50)
        assert view._pinned_question.width() == view.scroll_area.viewport().width()


def test_larger_text_makes_it_larger(view) -> None:
    _scroll(view, _spans(view)[0][1] + 50)
    before, scale = view._pinned_question.height(), view._font_scale
    view._nudge_font_scale(0.3)
    _settle()
    _scroll(view, _spans(view)[0][1] + 50)
    assert view._pinned_question.height() > before
    view._nudge_font_scale(scale - view._font_scale)


def test_it_takes_no_files_and_no_keyboard(view) -> None:
    """A file dropped on it lands in the chat below it, as if the card weren't there."""
    _scroll(view, _spans(view)[0][1] + 50)
    card, seen = view._pinned_question, []

    class _Spy(QObject):
        def eventFilter(self, _watched, event) -> bool:  # noqa: N802
            if event.type() == QEvent.Type.DragEnter:
                seen.append(event)
                return True
            return False

    filt = _Spy()
    view.scroll_area.viewport().installEventFilter(filt)
    data = QMimeData()
    data.setUrls([QUrl.fromLocalFile("/tmp/a.txt")])
    at = QPointF(card.mapTo(view.window(), QPoint(30, 12))).toPoint()
    event = QDragEnterEvent(at, Qt.DropAction.CopyAction, data, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    QApplication.sendEvent(view.window().windowHandle(), event)
    view.scroll_area.viewport().removeEventFilter(filt)
    assert len(seen) == 1
    assert card.focusPolicy() == Qt.FocusPolicy.NoFocus


# ---------------------------------------------------------------- it moves nothing, and doesn't flicker


def _geometry(view) -> list:
    rows = [view.transcript_layout.itemAt(i).widget().geometry().getRect() for i in range(view.transcript_layout.count())]
    return [*rows, view.scroll_area.viewport().size(), _bar(view).maximum(), _bar(view).pageStep()]


def test_the_card_moves_nothing(view) -> None:
    _scroll(view, 0)
    _settle()
    before = _geometry(view)
    assert _scroll(view, _spans(view)[0][1] + 50) is not None
    _settle()
    assert _geometry(view) == before


class _Seen(QObject):
    """What the user sees: the card's question (None without a card) each time the chat is painted, without repeats.

    Not the card's show and hide events: while the rows get their places, it can come and go before anything is painted.
    """

    def __init__(self, view) -> None:
        super().__init__()
        self._view = view
        card = _card(view)
        self.questions: list = [card and card[0]]
        for widget in (view.scroll_area.viewport(), view.transcript_container, view._pinned_question):
            widget.installEventFilter(self)

    def eventFilter(self, _watched, event) -> bool:  # noqa: N802
        if event.type() == QEvent.Type.Paint:
            card = self._view._pinned_question
            question = None if card.isHidden() else card._index
            if question != self.questions[-1]:
                self.questions.append(question)
        return False


def test_it_comes_once_while_a_reply_is_written(view, monkeypatch) -> None:
    monkeypatch.setattr(view, "_llm_in_progress", True)
    view.log_user_message("Tell me more")
    _settle()
    _bar(view).setValue(_bar(view).maximum())
    seen = _Seen(view)
    for _ in range(60):
        view.log_agent_token("It gets very warm in there, and then warmer. " * 3)
        view._flush_coalesced_agent_markdown()
        _settle()
        _bar(view).setValue(_bar(view).maximum())
    view._flush_agent_markdown_coalesce_immediate(finalize=True)
    _settle()
    assert _card(view) == (3, 0) and view._pinned_question._lines == ["Tell me more"]
    assert seen.questions == [2, None, 3]  # the question before it goes, this one comes


# ---------------------------------------------------------------- looks


@pytest.mark.parametrize("scheme_id", BUILTIN_SCHEMES)
@pytest.mark.parametrize("high_contrast", [False, True])
def test_it_reads_as_well_as_a_reply_in_every_theme(_qube_app, scheme_id, high_contrast) -> None:
    light = any(name in scheme_id for name in ("light", "latte"))
    theme = theme_for(is_dark=not light, scheme_id=scheme_id)
    area = QScrollArea()
    area.setWidget(QWidget())
    card = PinnedQuestionCard(area)
    card.apply_style(theme, font=QFont(), high_contrast=high_contrast)
    assert card._background.alpha() == 255
    card.resize(200, 40)
    under = QPixmap(card.size())
    under.fill(QColor("#ff00ff"))
    card.render(under, flags=QWidget.RenderFlag.DrawChildren)
    image = under.toImage()
    edge = [image.pixelColor(x, y).name() for x in range(20, 180) for y in (0, 39)]
    assert "#ff00ff" not in edge and len(set(edge)) == 1  # no text of the answer shows through the border
    on_card = contrast_ratio(card._text.name(), card._background.name())
    assert on_card >= min(4.5, contrast_ratio(theme.text_primary, theme.background))
