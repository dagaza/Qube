"""The look all frameless dialogs share: a neutral card with a shadow, the dimmed window, readable buttons, a focus ring."""

from __future__ import annotations

import ast
import gc
import pathlib
import re
import weakref

import pytest
from PyQt6 import sip
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog, QFrame, QLabel, QPushButton, QVBoxLayout, QWidget

from core.theme.color_utils import contrast_ratio
from core.theme.resolver import ThemeResolver
from core.theme.schemes import BUILTIN_SCHEMES
from core.theme.tokens import ThemeMode
from core.theme.widget_styles import (
    PRESTIGE_CITATIONS_CONTAINER,
    PRESTIGE_DIALOG_CANCEL,
    PRESTIGE_DIALOG_CONFIRM,
    PRESTIGE_DIALOG_CONTAINER,
    PRESTIGE_DIALOG_MESSAGE,
    PRESTIGE_DIALOG_TITLE,
    PRESTIGE_SOURCE_CONTAINER,
    dialog_palette,
    prestige_accent_colors,
)
from ui.components import dialog_card
from ui.components.dialog_card import DialogCard, window_margin
from ui.components.prestige_dialog import PrestigeDialog, _center_dialog_on_host

pytestmark = pytest.mark.ui
ROOT = pathlib.Path(__file__).resolve().parents[1]
THEMES = [ThemeResolver(BUILTIN_SCHEMES).resolve(mode=ThemeMode(scheme.base_mode), scheme_id=key) for key, scheme in BUILTIN_SCHEMES.items()]
EVERY_THEME = pytest.mark.parametrize("theme", THEMES, ids=lambda theme: theme.scheme_id)


class _Window(QWidget):
    """A main window as far as dimming goes."""

    def __init__(self) -> None:
        super().__init__()
        self.dimmed = 0

    def acquire_modal_backdrop(self) -> None:
        self.dimmed += 1

    def release_modal_backdrop(self) -> None:
        self.dimmed -= 1


@pytest.fixture
def window(_qube_app):
    widget = _Window()
    widget.resize(900, 700)
    widget.show()
    yield widget
    widget.close()


@pytest.fixture
def opened(window):
    """Opens dialogs without ``exec``, and closes them."""
    dialogs: list[QDialog] = []

    def open_(dialog: QDialog) -> QDialog:
        dialogs.append(dialog)
        dialog.show()
        dialog.activateWindow()
        for _ in range(300):
            if QApplication.activeWindow() is dialog:
                break
            QTest.qWait(10)
        return dialog

    yield open_
    for dialog in dialogs:
        if not sip.isdeleted(dialog):
            dialog.close()


def _ring(dialog: QDialog) -> dialog_card._FocusRing | None:
    rings = [ring for ring in dialog.findChildren(dialog_card._FocusRing) if ring.isVisible()]
    assert len(rings) <= 1
    return rings[0] if rings else None


def _around(dialog: QDialog) -> str | None:
    """The text of the button in the middle of the ring."""
    ring = _ring(dialog)
    if ring is None:
        return None
    inside = [b for b in dialog.findChildren(QPushButton) if b.isVisible() and ring.geometry().contains(b.geometry())]
    assert len(inside) == 1
    return inside[0].text()


# -- colours --------------------------------------------------------------------


@EVERY_THEME
@pytest.mark.parametrize("tone", ["default", "danger"])
def test_the_main_button_can_be_read_in_every_state(theme, tone) -> None:
    _fill, label = prestige_accent_colors(theme, tone=tone)
    fills = re.findall(r"background: (#[0-9a-f]{6});", theme.style(PRESTIGE_DIALOG_CONFIRM, tone=tone))
    assert len(set(fills)) == 3  # at rest, under the pointer, pressed
    assert all(contrast_ratio(label, fill) >= 4.5 for fill in fills)


@EVERY_THEME
def test_the_text_and_the_ring_can_be_seen_on_the_card(theme) -> None:
    colors = dialog_palette(theme)
    for role, name in ((PRESTIGE_DIALOG_TITLE, "text"), (PRESTIGE_DIALOG_MESSAGE, "text_secondary"), (PRESTIGE_DIALOG_CANCEL, "text")):
        assert f"color: {colors[name]};" in theme.style(role)
        assert contrast_ratio(colors[name], colors["card"]) >= 4.5
    assert contrast_ratio(colors["focus"], colors["card"]) >= 3


@EVERY_THEME
def test_the_edge_has_no_signal_colour(theme) -> None:
    for role in (PRESTIGE_DIALOG_CONTAINER, PRESTIGE_SOURCE_CONTAINER, PRESTIGE_CITATIONS_CONTAINER):
        qss = theme.style(role)
        assert f"border: 1px solid {dialog_palette(theme)['border']}" in qss
        assert not any(color in qss for color in (theme.link, theme.error, theme.accent))


# -- dimming --------------------------------------------------------------------


def test_the_window_is_dimmed_while_a_question_is_open(window, opened) -> None:
    dialog = opened(PrestigeDialog(window, "Delete folder", "Delete the folder?"))
    assert window.dimmed == 1
    dialog.reject()
    assert window.dimmed == 0


def test_a_dialog_deleted_while_open_leaves_nothing_dimmed(window, opened) -> None:
    dialog = opened(PrestigeDialog(window, "Delete folder", "Delete the folder?"))
    sip.delete(dialog)
    assert window.dimmed == 0


def test_a_dialog_nobody_uses_is_freed_at_once(_qube_app) -> None:
    """Without waiting for the garbage collector, which would take it apart while Qt still uses it."""
    dialog = QDialog()
    card = QFrame()
    QVBoxLayout(dialog).addWidget(card)
    DialogCard(dialog, card, THEMES[0])
    gone = weakref.ref(dialog)
    gc.disable()
    try:
        del dialog
        assert gone() is None
    finally:
        gc.enable()


def test_a_dialog_the_garbage_collector_takes_while_open(_qube_app) -> None:
    for _ in range(20):
        dialog = PrestigeDialog(None, "Delete folder", "Delete the folder?")
        dialog.circle = dialog
        dialog.show()
        del dialog
        gc.collect()
        QTest.qWait(1)


def test_a_window_that_stays_usable_is_not_dimmed(window, opened) -> None:
    dialog, card = QDialog(window), QFrame()
    QVBoxLayout(dialog).addWidget(card)
    DialogCard(dialog, card, THEMES[0])
    opened(dialog)
    assert window.dimmed == 0


def test_a_question_over_a_dialog_dims_that_dialog(window, opened) -> None:
    below = opened(PrestigeDialog(window, "Rename", "A new name:", is_input=True))
    above = opened(PrestigeDialog(below, "Discard your changes?", "They aren't saved."))
    assert window.dimmed == 1
    assert below._card._backdrop.isVisible() and below._card._backdrop.size() == below.container.size()
    above.reject()
    QTest.qWait(300)
    assert window.dimmed == 1 and not below._card._backdrop.isVisible()


# -- the focus ring ---------------------------------------------------------------


def test_the_ring_shows_what_enter_presses(window, opened) -> None:
    assert _around(opened(PrestigeDialog(window, "Delete folder", "Delete the folder?"))) == "Cancel"
    assert _around(opened(PrestigeDialog(window, "Done", "All set.", show_cancel=False, confirm_text="OK"))) == "OK"


def test_the_ring_follows_the_keyboard(window, opened) -> None:
    dialog = opened(PrestigeDialog(window, "Delete folder", "Delete the folder?", confirm_text="Delete"))
    QTest.keyClick(dialog.focusWidget(), Qt.Key.Key_Tab)
    assert _around(dialog) == "Delete"


def test_no_ring_while_the_user_types(window, opened) -> None:
    dialog = opened(PrestigeDialog(window, "Rename", "A new name:", is_input=True, default_text="Reading list"))
    assert dialog.field.hasFocus() and _ring(dialog) is None
    assert dialog.field.selectedText() == ""


def test_the_ring_keeps_to_its_button_when_the_dialog_changes(window, opened) -> None:
    dialog = opened(PrestigeDialog(window, "Use the server?", "Short."))
    before = _ring(dialog).geometry()
    dialog.message_label.setText("A much longer text. " * 12)
    QTest.qWait(50)
    assert _ring(dialog).geometry() != before and _around(dialog) == "Cancel"


# -- size -----------------------------------------------------------------------------


def test_short_dialogs_have_the_same_width(window, opened) -> None:
    dialogs = [PrestigeDialog(window, "Rename", "A new name:", is_input=True), PrestigeDialog(window, "Delete", "Sure?"),
               PrestigeDialog(window, "Done", "A sentence that needs more than one line to be read. " * 2)]
    assert {opened(dialog).container.width() for dialog in dialogs} == {420}


def test_a_word_that_cannot_wrap_makes_the_dialog_wider(window, opened) -> None:
    dialog = opened(PrestigeDialog(window, "Saved", "Saved to " + "x" * 90))
    label = dialog.message_label
    assert dialog.container.width() > 420 and label.width() >= label.fontMetrics().horizontalAdvance("x" * 90)


def test_the_sizes_a_dialog_sets_are_its_cards(window, opened) -> None:
    dialog, card = QDialog(window), QFrame()
    dialog.setMinimumSize(300, 200)
    dialog.resize(500, 400)
    QVBoxLayout(dialog).addWidget(card)
    DialogCard(dialog, card, THEMES[0])
    opened(dialog)
    assert (card.width(), card.height()) == (500, 400)
    assert card.mapTo(dialog, QPoint(0, 0)) == QPoint(window_margin(), window_margin())


def test_a_tall_dialog_is_not_cut_off_at_two_thirds_of_the_screen(window, opened) -> None:
    screen = window.screen().availableGeometry().height()
    dialog = QDialog(window)
    label = QLabel("Line\n" * 200)
    label.setFixedHeight(int(screen * 0.8))
    QVBoxLayout(dialog).addWidget(label)
    opened(dialog)
    _center_dialog_on_host(dialog)
    assert dialog.height() >= label.height()


def test_without_transparent_windows_the_card_fills_the_dialog(window, opened, monkeypatch) -> None:
    monkeypatch.setattr(dialog_card, "_windows_can_be_transparent", lambda: False)
    dialog = opened(PrestigeDialog(window, "Delete folder", "Delete the folder?"))
    assert dialog.size() == dialog.container.size()
    assert not dialog.mask().contains(QPoint(0, 0)) and dialog.mask().contains(dialog.rect().center())
    assert not dialog.findChildren(dialog_card._Shadow)


# --------------------------------------------------------------------------------------


def test_a_message_has_one_button(window, opened) -> None:
    dialog = opened(PrestigeDialog(window, "Delete failed", "The file is in use.", show_cancel=False))
    assert [button.text() for button in dialog.findChildren(QPushButton) if button.isVisible()] == ["OK"]
    assert dialog.confirm_button.styleSheet() == opened(PrestigeDialog(window, "Saved", "Done.", show_cancel=False)).confirm_button.styleSheet()


def _dialog_calls():
    """``(place, is its answer used, arguments by name)`` of each ``PrestigeDialog(...)`` in the app."""
    for path in [*(ROOT / "ui").rglob("*.py"), *(ROOT / "core").rglob("*.py"), ROOT / "main.py"]:
        source = path.read_text(encoding="utf-8")
        if "PrestigeDialog(" not in source:
            continue
        tree = ast.parse(source)
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
        for call in ast.walk(tree):
            if not (isinstance(call, ast.Call) and getattr(call.func, "id", "") == "PrestigeDialog"):
                continue
            scope = call
            while not isinstance(scope, (ast.FunctionDef, ast.Module)):
                scope = parents[scope]
            target = parents[call].targets[0] if isinstance(parents[call], ast.Assign) else call
            ignored = {ast.unparse(node.value) for node in ast.walk(scope) if isinstance(node, ast.Expr)}
            used = f"{ast.unparse(target)}.exec()" not in ignored
            yield f"{path.name}:{call.lineno}", used, {word.arg: ast.unparse(word.value) for word in call.keywords}


def test_dialogs_offer_a_choice_only_when_there_is_one() -> None:
    calls = list(_dialog_calls())
    assert len(calls) > 150
    messages = [(place, words) for place, used, words in calls if not used]
    questions = [(place, words) for place, used, words in calls if used]
    assert len(messages) > 100 and len(questions) > 50
    assert [place for place, words in messages if words.get("show_cancel") != "False" or "tone" in words] == []
    assert [place for place, words in questions if "confirm_text" not in words] == []  # its button says what it does


def test_red_is_for_what_is_lost() -> None:
    lost = {"Delete", "Discard", "Overwrite", "Reload", "Restore", "Clear log", "Remove", "Reset"}
    for place, used, words in _dialog_calls():
        label = words.get("confirm_text", "").strip("'")
        if used and label != "confirm_text":  # the uninstaller's, which is red for both of its labels
            assert (words.get("tone") == "'danger'") == (label in lost), place


def test_the_settings_editor_asks_once_when_its_file_changes(_qube_app, tmp_path, monkeypatch) -> None:
    """Its timer goes on while the question is open."""
    from ui.components import settings_json_editor_dialog as mod

    path = tmp_path / "settings.json"
    path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(mod, "default_user_settings_path", lambda: path)
    editor = mod.SettingsJsonEditorDialog(None, is_dark=True)
    asked = []

    class Question:
        def __init__(self, *_args, **_words) -> None:
            pass

        def exec(self) -> None:
            asked.append(1)
            if len(asked) < 5:
                editor._poll_disk_changes()

    monkeypatch.setattr(mod, "PrestigeDialog", Question)
    editor._dirty, editor._disk_mtime = True, 1.0
    editor._poll_disk_changes()
    assert asked == [1] and not editor._external_prompt_open
    editor._dirty = False
    editor.close()


def test_every_frameless_dialog_has_the_shared_card() -> None:
    files = [path for path in (ROOT / "ui").rglob("*.py") if "configure_frameless_dialog_host(" in path.read_text(encoding="utf-8")]
    assert len(files) >= 15
    assert [path.name for path in files if "DialogCard(" not in path.read_text(encoding="utf-8")] == []
