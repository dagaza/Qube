"""What an organisation's policy does here, on top of AI & Models (external inference plan, §5.16, C21c; CD71)."""
from __future__ import annotations

from PyQt6.QtCore import Qt

from core import policy
from core.policy import restrictions
from core.policy.sources import NOT_ADMINS, VARIABLE
from ui.components.instructions_editor import NoticeLabel
from ui.views.settings.settings_theme import resolve_settings_theme, style_bootstrap_warning_label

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


def policy_notice(host, *, is_dark: bool) -> NoticeLabel | None:
    """The policy is read once, when Qube starts. Only a licence can change what counts of it: ``sync_policy_notice``."""
    state = policy.state()
    text = policy_text(state)
    if not text:
        return None
    label = NoticeLabel()
    label.setObjectName("SettingsPolicyNotice")
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)  # to send it to whoever can help
    label.setText(text)
    if state.problems:
        style_bootstrap_warning_label(label, resolve_settings_theme(is_dark=is_dark))
        host._bootstrap_warning_labels = [*(getattr(host, "_bootstrap_warning_labels", None) or ()), label]  # the page styles them anew with the theme
    else:
        label.setProperty("class", "SettingsHint")
    return label


def sync_policy_notice(host) -> None:
    label = getattr(host, "policy_notice_label", None)
    if label is not None:
        label.setText(policy_text(policy.state()))
