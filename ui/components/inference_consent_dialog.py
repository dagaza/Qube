"""Asks before the first message goes to a server that isn't on this computer (external inference plan, §5.13, C13b; CD13), and
before Qube runs a command that it finds in the settings (C16b; CD68)."""
from __future__ import annotations

import threading
from typing import Any

from PyQt6.QtCore import Qt, pyqtSignal

from core.inference import consent, token_command
from core.inference.connections import InferenceConnection
from core.inference.locality import Locality, Problem, check_url, classify, host_of
from ui.components.prestige_dialog import PrestigeDialog

_WHERE = {
    None: "{host} is not on this computer. Looking up where it is…",
    Locality.PRIVATE: "{host} is on your private network, not on this computer.",
    Locality.INTERNET: "{host} is on the internet.",
    Locality.UNKNOWN: "Qube can't find out where {host} is, so treat it as a server on the internet.",
}
_WHAT = (
    "If you agree, Qube sends it what a reply needs:\n"
    "•  your messages and the chat so far\n"
    "•  the text of files you attach, and passages from your Library\n"
    "•  your memories, custom instructions and skills\n"
    "•  web results\n"
    "It also gets the work Qube does with the chat model in the background: picking out memories, and Deep Research.\n\n"
    "This stays on this computer: the rest of your Library, your voice recordings and the chat titles.\n\n"
    "Qube asks again if the server's address changes, or if it moves from your network to the internet."
)


class InferenceConsentDialog(PrestigeDialog):
    _found = pyqtSignal(object, object)  # Locality, Problem | None

    def __init__(self, parent: Any, connection: InferenceConnection, *, is_dark: bool = True) -> None:
        self._connection, self._host = connection, host_of(connection.base_url)
        super().__init__(parent, f"Use {connection.label}?", self._text(None), is_dark=is_dark, dialog_width=560,
                         confirm_text="Use this connection", cancel_text="Cancel")
        self.place = Locality.UNKNOWN
        self.confirm_button.setEnabled(False)  # until the user can read where the server is
        self._found.connect(self._show_place)
        threading.Thread(target=self._look_up, name="inference-consent", daemon=True).start()

    def _text(self, place: Locality | None, warning: str = "") -> str:
        return "\n\n".join(part for part in (_WHERE[place].format(host=self._host), warning, _WHAT) if part)

    def _look_up(self) -> None:
        place, problem = classify(self._host, fresh=True), check_url(self._connection.base_url)
        try:
            self._found.emit(place, problem)
        except RuntimeError:
            pass  # closed meanwhile

    def _show_place(self, place: Locality, problem: Problem | None) -> None:
        self.place = place
        if place is Locality.THIS_COMPUTER or (problem and problem.refused):
            self.done(self.NOTHING_TO_ASK)
            return
        self.message_label.setText(self._text(place, problem.message if problem else ""))
        self.confirm_button.setEnabled(True)

    NOTHING_TO_ASK = 2  # it is here after all, or the client refuses it and says why


def may_use_server(window: Any, connection: InferenceConnection) -> bool:
    """Whether a message may go out. Asks the user if they haven't agreed yet; only a yes is kept."""
    return _may_send_to(window, connection) and may_run_command(window, connection)


def _may_send_to(window: Any, connection: InferenceConnection) -> bool:
    if not consent.must_ask(connection):
        return True
    dialog = InferenceConsentDialog(window, connection, is_dark=getattr(window, "_is_dark_theme", True))
    dialog.exec()
    answer = dialog.result()
    if answer == dialog.DialogCode.Accepted.value:
        consent.agree(connection, dialog.place)
    dialog.deleteLater()
    return answer != dialog.DialogCode.Rejected.value


_COMMAND = (
    "{label} signs in with a token. To get one, Qube runs this command on your computer:\n\n{command}\n\n"
    "Qube asks because this command hasn't been used here before. It may come from a backup that you restored. "
    "A command can do anything that you can do on this computer, so go on only if you know it."
)


class CommandConsentDialog(PrestigeDialog):
    def __init__(self, parent: Any, connection: InferenceConnection, *, is_dark: bool = True) -> None:
        super().__init__(parent, "Run this command?", "", is_dark=is_dark, dialog_width=560, confirm_text="Run it", cancel_text="Cancel")
        self.message_label.setTextFormat(Qt.TextFormat.PlainText)  # what is in the command is shown as it is
        self.message_label.setText(_COMMAND.format(label=connection.label, command=token_command.join(connection.auth.command)))


def may_run_command(window: Any, connection: InferenceConnection) -> bool:
    """Whether the connection's token command, if it has one, may run. Asks the user once for each command and server."""
    if not token_command.must_ask(connection):
        return True
    dialog = CommandConsentDialog(window, connection, is_dark=getattr(window, "_is_dark_theme", True))
    dialog.exec()
    agreed = dialog.result() == dialog.DialogCode.Accepted.value
    if agreed:
        token_command.agree(connection)
    dialog.deleteLater()
    return agreed
