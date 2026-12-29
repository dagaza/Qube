"""What an organisation's policy does here, on top of AI & Models (external inference plan, §5.16, C21c; CD71)."""
from __future__ import annotations

from PyQt6.QtCore import QSize, Qt
from PyQt6.QtGui import QResizeEvent
from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from core import policy
from core.licensing.display import organisations_license_problem
from core.licensing.store import license_summary
from core.policy import restrictions
from core.policy.sources import NOT_ADMINS, VARIABLE
from core.theme.color_utils import with_alpha
from core.theme.svg_icons import themed_fa_icon
from core.theme.widget_styles import SETTINGS_NOTICE
from ui.components.instructions_editor import NoticeLabel
from ui.views.settings.settings_theme import resolve_settings_theme

_ICON = 18
_MOST = 3  # problems; the connection report has the others


def policy_text(state: policy.State) -> str:
    """Empty without a policy. It holds no more of one that isn't used than the names of its keys."""
    if not state.channel:
        return ""
    if NOT_ADMINS in state.problems:
        return ("Qube found settings for an organisation on this computer, but doesn't use them: somebody who isn't an administrator could have "
                "written them. An administrator has to correct who may change the file and its folders.")
    if state.problems:
        left = len(state.problems) - _MOST
        more = f"\nAnd {left} more. Copy report, below, lists them." if left > 0 else ""
        return ("Your organisation's settings for Qube can't be used, so none of them counts. Tell whoever looks after your computer:\n"
                + "\n".join(f"•  {problem}" for problem in state.problems[:_MOST]) + more)
    who = state.policy.organisation or "Your organisation"
    text = f"{who} has set up parts of Qube on this computer. You can use them, but not change them."
    if not state.policy.trusted:
        text += f" They come from the file that {VARIABLE} names, for trying them out."
    return "\n".join([text, *(f"•  {line}" for line in restrictions.described())])


def _is_problem(state: policy.State) -> bool:
    """Whether somebody has to do something about it."""
    if not state.channel:
        return False
    return bool(state.problems) or restrictions.lacks_license() or restrictions.engine() != "internal" and restrictions.none_allowed()


class PolicyNotice(QFrame):
    """A box with an icon: a note, a warning when something has to be done, or an error when something has stopped working."""

    def __init__(self, text: str, *, warns: bool, is_dark: bool, fails: bool = False) -> None:
        super().__init__()
        self.setObjectName("SettingsPolicyNotice")
        self._warns, self._fails, self._theme = warns, fails, resolve_settings_theme(is_dark=is_dark)
        self._icon = QLabel()
        self._icon.setFixedSize(_ICON, _ICON)
        self._label = NoticeLabel()
        self._label.setWordWrap(True)
        self._label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self._label.setTextFormat(Qt.TextFormat.PlainText)
        self._label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)  # to send it to whoever can help
        self._label.setText(text)
        row = QHBoxLayout(self)
        row.setContentsMargins(14, 12, 14, 12)
        row.setSpacing(12)
        row.addWidget(self._icon, alignment=Qt.AlignmentFlag.AlignTop)
        self._column = QVBoxLayout()
        self._column.setSpacing(10)
        self._column.addWidget(self._label)
        row.addLayout(self._column, stretch=1)
        self.apply_theme(self._theme)

    def sizeHint(self) -> QSize:  # noqa: N802 (Qt)
        """As ``NoticeLabel``'s: the form asks for a height without saying how wide the box is."""
        hint = super().sizeHint()
        if self.width() > 0:
            hint.setHeight(self.heightForWidth(self.width()))
        return hint

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 (Qt)
        super().resizeEvent(event)
        if event.oldSize().width() != event.size().width():
            self.updateGeometry()

    def add_button(self, button: QPushButton) -> None:
        """Below the text, so that a narrow window leaves the text its room."""
        self._column.addWidget(button, alignment=Qt.AlignmentFlag.AlignLeft)

    @property
    def warns(self) -> bool:
        return self._warns

    @property
    def fails(self) -> bool:
        return self._fails

    def text(self) -> str:
        return self._label.text()

    def show_text(self, text: str, *, warns: bool, fails: bool = False) -> None:
        self._label.setText(text)
        self._warns, self._fails = warns, fails
        self.apply_theme(self._theme)

    def apply_theme(self, theme) -> None:
        self._theme = theme
        color, icon = (theme.error, "fa5s.exclamation-circle") if self._fails else (
            (theme.warning, "fa5s.exclamation-triangle") if self._warns else (theme.accent, "fa5s.info-circle"))
        self.setStyleSheet(
            f"QFrame#SettingsPolicyNotice {{ background-color: {with_alpha(color, 0.12)}; border: 1px solid {with_alpha(color, 0.35)};"
            f" border-left: 4px solid {color}; border-radius: 6px; }}"
        )
        self._label.setStyleSheet(theme.style(SETTINGS_NOTICE))
        self._icon.setPixmap(themed_fa_icon(icon, color, _ICON).pixmap(QSize(_ICON, _ICON)))


def add_notice(host, notice: PolicyNotice) -> PolicyNotice:
    """For a page of Settings, which keeps the box in the colours of the theme."""
    host._policy_notices = [*(getattr(host, "_policy_notices", None) or ()), notice]  # the page styles them anew with the theme
    return notice


def policy_notice(host, *, is_dark: bool) -> PolicyNotice | None:
    """The policy is read once, when Qube starts. Only a licence can change what counts of it: ``sync_policy_notice``."""
    state = policy.state()
    text = policy_text(state)
    return add_notice(host, PolicyNotice(text, warns=_is_problem(state), is_dark=is_dark)) if text else None


def policy_license_notice(host, *, is_dark: bool) -> PolicyNotice | None:
    """For Settings → License: why the organisation's licence doesn't count, and that its restrictions need one. Hidden while
    nothing is wrong. One box for both, since the first is the reason for the second."""
    if not restrictions.wanted() and not policy.current().license:
        return None
    notice = add_notice(host, PolicyNotice("", warns=True, is_dark=is_dark))
    notice.setVisible(False)
    host.policy_license_notice_box = notice
    sync_license_notice(host)
    return notice


def sync_license_notice(host) -> None:
    notice = getattr(host, "policy_license_notice_box", None)
    if notice is not None:
        problem = organisations_license_problem(license_summary())
        text = "\n".join(filter(None, (problem, restrictions.NOT_ENFORCED if restrictions.lacks_license() else "")))
        notice.show_text(text, warns=True, fails=bool(problem))
        notice.setHidden(not text)


def sync_policy_notice(host) -> None:
    notice, state = getattr(host, "policy_notice_label", None), policy.state()
    if notice is not None:
        notice.show_text(policy_text(state), warns=_is_problem(state))
    sync_license_notice(host)
