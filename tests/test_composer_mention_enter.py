"""U4h (UV109, UD80): what Enter picks in the real composer's @ list, typed and pressed as a user would.

The list searches 280 ms after the last key, so each step waits until the list's search has run. The file picker is
a modal dialog; it is replaced by a recorder, so a test sees that it would have opened.
"""

from __future__ import annotations

import pytest
from PyQt6.QtCore import Qt

_SETTLE_MS = 50


@pytest.fixture
def composer(main_window, qtbot, monkeypatch):
    import core.library_ingest_ui_flow as ingest_flow

    picker: list[str] = []
    monkeypatch.setattr(
        ingest_flow, "pick_library_documents", lambda *_a, **_k: picker.append("file picker") or []
    )
    view = main_window.conversations_view
    edit = view.text_input

    def reset() -> None:
        popup = edit._mention_popup
        if popup is not None:
            popup.close_mention()
        edit.clear()
        view._composer_draft.routing.clear()
        view._composer_draft.skills.clear()
        view._refresh_composer_chip_strip()
        picker.clear()

    reset()
    edit.setFocus()
    yield view, edit, picker
    reset()


def _settle(qtbot, edit) -> None:
    """Wait until the list's pending search, if any, has run."""
    popup = edit._mention_popup
    if popup is not None:
        qtbot.waitUntil(lambda: not popup._search_timer.isActive(), timeout=5000)
    qtbot.wait(_SETTLE_MS)


def _type(qtbot, edit, text: str) -> None:
    qtbot.keyClicks(edit, text)
    _settle(qtbot, edit)


def _enter(qtbot, edit) -> None:
    qtbot.keyClick(edit, Qt.Key.Key_Return)
    _settle(qtbot, edit)


def _chips(view) -> list[str]:
    return [f"{a.kind}:{a.id}" for a in view._composer_draft.routing]


def _scoped_kind(edit) -> str | None:
    popup = edit._mention_popup
    if popup is None or not popup.isVisible():
        return None
    return popup._scoped_kind


@pytest.mark.parametrize(
    ("typed", "expected"),
    [
        ("@library", "tool:library"),
        ("@lib", "tool:library"),
        ("@int", "tool:internet"),
        ("@internet", "tool:internet"),
        ("@he", "tool:help"),
    ],
)
def test_one_enter_picks_the_tool_typed(composer, qtbot, typed, expected):
    view, edit, picker = composer
    _type(qtbot, edit, typed)
    _enter(qtbot, edit)
    assert _chips(view) == [expected]
    assert picker == []
    assert _scoped_kind(edit) is None


def test_a_category_typed_still_opens(composer, qtbot):
    view, edit, picker = composer
    _type(qtbot, edit, "@file")
    _enter(qtbot, edit)
    assert _scoped_kind(edit) == "file"
    assert _chips(view) == [] and picker == []


def test_at_alone_still_browses_the_categories(composer, qtbot):
    # Unchanged by UD80: "@" alone shows the categories, and Enter opens the first, Files.
    view, edit, picker = composer
    _type(qtbot, edit, "@")
    popup = edit._mention_popup
    assert popup is not None and popup.isVisible()
    assert popup._list.currentItem().data(Qt.ItemDataRole.UserRole) == ("category", "file")
    _enter(qtbot, edit)
    assert _scoped_kind(edit) == "file"


def test_tools_then_internet_by_keyboard(composer, qtbot):
    # The path the web and files notes name (UD78): @, then Tools, then Internet, with the arrows and Enter.
    view, edit, picker = composer
    _type(qtbot, edit, "@")
    popup = edit._mention_popup
    for _ in range(5):
        if popup._list.currentItem().data(Qt.ItemDataRole.UserRole) == ("category", "tool"):
            break
        qtbot.keyClick(edit, Qt.Key.Key_Down)
    _enter(qtbot, edit)
    assert _scoped_kind(edit) == "tool"
    for _ in range(20):
        current = popup._list.currentItem().data(Qt.ItemDataRole.UserRole)
        if getattr(current, "id", None) == "internet":
            break
        qtbot.keyClick(edit, Qt.Key.Key_Down)
    _enter(qtbot, edit)
    assert _chips(view) == ["tool:internet"]


def test_tools_opened_with_text_lists_the_best_match_first(composer, qtbot):
    # "@int", then the Tools category chosen with the arrows: Internet first, not Scientific literature.
    view, edit, picker = composer
    _type(qtbot, edit, "@int")
    popup = edit._mention_popup
    lw = popup._list
    rows = [lw.item(i).data(Qt.ItemDataRole.UserRole) for i in range(lw.count())]
    lw.setCurrentRow(rows.index(("category", "tool")))
    _enter(qtbot, edit)
    assert _scoped_kind(edit) == "tool"
    assert lw.currentItem().data(Qt.ItemDataRole.UserRole).id == "internet"
