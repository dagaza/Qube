"""The chat opens at its end and follows a reply, until the user scrolls away."""

from __future__ import annotations

import types

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtCore import QElapsedTimer, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QAbstractSlider, QApplication, QScrollBar

from ui.components.end_follower import EndFollower

_ANSWER = "It gets very warm. " * 500  # long enough to scroll with the fonts of any system


# ---------------------------------------------------------------- the rule


@pytest.fixture
def bar(_qube_app):
    bar = QScrollBar(Qt.Orientation.Vertical)
    bar.setRange(0, 1000)
    bar.follower = EndFollower(bar, tolerance=24)
    bar.follower.follow()
    return bar


def test_it_stays_at_an_end_that_moves(bar) -> None:
    for maximum in (1047, 1010, 5000, 0, 800):
        bar.setRange(0, maximum)
        assert bar.value() == maximum


def test_scrolling_away_stops_it_and_coming_back_resumes_it(bar) -> None:
    bar.setValue(900)
    bar.setRange(0, 1100)
    assert bar.value() == 900
    bar.setValue(1080)  # near enough
    bar.setRange(0, 1200)
    assert bar.value() == 1200


def test_content_that_gets_shorter_for_a_moment_does_not_catch_a_reader(bar) -> None:
    bar.setValue(900)
    bar.setRange(0, 500)
    bar.setRange(0, 1500)
    assert bar.value() == 500 and not bar.follower.following
    bar.setValue(1500)
    assert bar.follower.following


def test_an_opened_block_stays_in_view(bar) -> None:
    bar.follower.fold_toggled(True)
    bar.setRange(0, 1300)
    assert bar.value() == 1000
    bar.follower.fold_toggled(False)
    bar.setRange(0, 1020)
    assert bar.value() == 1020
    bar.follower.fold_toggled(True)
    bar.setValue(600)  # the user reads on elsewhere
    bar.follower.fold_toggled(False)
    bar.setRange(0, 2000)
    assert bar.value() == 600


# ---------------------------------------------------------------- the chat


@pytest.fixture
def view(module_main_window, monkeypatch):
    view = module_main_window.conversations_view
    turn = [{"role": "user", "content": "Why?"}, {"role": "assistant", "content": _ANSWER, "reasoning": {"text": "Hm. " * 400}}]
    db = types.SimpleNamespace(
        get_session_history=lambda sid: [{**m, "id": f"{sid}{n}"} for n, m in enumerate(turn * int(sid))],
        get_latest_message_id=lambda *_a, **_k: "",
    )
    monkeypatch.setattr(view, "db", db)
    monkeypatch.setattr(view, "_llm_in_progress", False)
    for name in ("_sync_telemetry_session_egress", "_restore_session_sticky_file_chip"):
        monkeypatch.setattr(view, name, lambda *_a: None)
    before = view.active_session_id
    module_main_window.show()
    QApplication.processEvents()
    module_main_window.resize(1400, 900)
    view._open_session("2")
    _settle(view)
    yield view
    view._stop_transcript_timeline_scroll_anim()
    view._clear_transcript()
    view.active_session_id = before
    module_main_window.hide()
    QApplication.processEvents()


def _bar(view):
    return view.scroll_area.verticalScrollBar()


def _settle(view, *, longer_than: int = 0) -> None:
    """Wait until the chat has its full height and stands still.

    It counts rounds, not time: on a busy machine, the same work takes several times as long.
    """
    last, calm = None, 0
    for _ in range(600):
        QTest.qWait(20)
        now = (_bar(view).value(), _bar(view).maximum())
        calm = calm + 1 if now == last and now[1] > longer_than else 0
        last = now
        if calm == 8:
            return
    raise AssertionError(f"the chat did not settle: at {last[0]} of {last[1]} px")


def _short_of_the_end(view) -> int:
    return _bar(view).maximum() - _bar(view).value()


def _write(view, pieces: int = 12) -> list[int]:
    """Pieces of a reply, each redrawn. Gives the distance to the end after each."""
    gaps = []
    for _ in range(pieces):
        view.log_agent_token("It gets warm and warmer in there. " * 4)
        view._flush_coalesced_agent_markdown()
        QTest.qWait(5)
        gaps.append(_short_of_the_end(view))
    return gaps


@pytest.fixture
def live(view, monkeypatch):
    monkeypatch.setattr(view, "_llm_in_progress", True)
    view.log_user_message("Tell me more", pending_assistant=True)
    _settle(view)
    return view


@pytest.mark.parametrize("turns", ["1", "2", "5", "1"])
def test_a_chat_opens_at_its_end(view, turns) -> None:
    view._open_session(turns)
    _settle(view, longer_than=1000)
    assert _short_of_the_end(view) == 0


def test_a_reply_is_followed_to_its_end(live) -> None:
    start = _bar(live).value()
    assert set(_write(live)) == {0}
    live._flush_agent_markdown_coalesce_immediate(finalize=True)
    _settle(live)
    assert _short_of_the_end(live) == 0 and _bar(live).value() > start + 200


def _wheel_up(view) -> None:
    _bar(view).setValue(_bar(view).value() - 60)


def _page_up(view) -> None:
    _bar(view).triggerAction(QAbstractSlider.SliderAction.SliderPageStepSub)


def _marker(view) -> None:
    view._scroll_to_transcript_waypoint_index(1)
    _settle(view)


@pytest.mark.parametrize("away", [_wheel_up, _page_up, _marker])
def test_someone_who_scrolled_up_is_left_alone(live, away) -> None:
    _write(live, 4)
    away(live)
    place = _bar(live).value()
    assert _short_of_the_end(live) > 24
    _write(live)
    live._flush_agent_markdown_coalesce_immediate(finalize=True)
    _settle(live)
    assert _bar(live).value() == place


def test_it_is_followed_again_from_the_end(live) -> None:
    _write(live, 4)
    _wheel_up(live)
    _write(live, 4)
    _bar(live).setValue(_bar(live).maximum())
    assert set(_write(live)) == {0}


def test_reading_in_the_middle_keeps_its_place_in_a_wider_window(view) -> None:
    _bar(view).setValue(400)
    view.window().resize(1500, 900)
    _settle(view)
    assert _short_of_the_end(view) > 24
    _bar(view).setValue(_bar(view).maximum())
    view.window().resize(1250, 800)
    _settle(view)
    assert _short_of_the_end(view) == 0


def test_opened_reasoning_stays_where_it_was_clicked(view) -> None:
    block = view._iter_transcript_widgets()
    block = [row for row in block if getattr(row, "bubble", None) is not None][-1].bubble.reasoning_block()
    place, height = _bar(view).value(), _bar(view).maximum()
    block._toggle.click()
    _settle(view)
    assert _bar(view).maximum() > height and _bar(view).value() == place
    block._toggle.click()
    _settle(view)
    assert _short_of_the_end(view) == 0


# ---------------------------------------------------------------- text appears while it is written


@pytest.mark.parametrize("pace_ms", [0, 5, 20, 60])
def test_a_reply_appears_while_it_is_written(live, pace_ms) -> None:
    live.log_agent_token("The first words. ")
    shown, clock = [], QElapsedTimer()
    clock.start()
    while len(set(shown)) < 5 and clock.elapsed() < 10_000:
        live.log_agent_token("warm and warmer ")
        QTest.qWait(pace_ms)
        shown.append(len(live.current_agent_msg.toPlainText()))
    assert len(set(shown)) == 5  # without a pause in the text, and long before its end
    live._flush_agent_markdown_coalesce_immediate(finalize=True)
    assert live.current_agent_msg.toPlainText().count("warmer") == len(shown)


def test_a_slow_redraw_leaves_time_for_the_rest(live) -> None:
    waits = []
    for took_ms in (0.0, 10.0, 60.0, 5000.0):
        live._agent_md_coalesce_timer.stop()
        live._live_redraw_took_ms = took_ms
        live._schedule_coalesced_agent_markdown()
        waits.append(live._agent_md_coalesce_timer.interval())
    live._agent_md_coalesce_timer.stop()
    assert waits == [48, 48, 120, 500]
