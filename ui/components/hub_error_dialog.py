"""Prestige-styled dialog for Hugging Face errors with optional Retry / status link."""

from __future__ import annotations

from PyQt6.QtCore import Qt, QUrl
from PyQt6.QtGui import QDesktopServices, QShowEvent
from PyQt6.QtWidgets import QDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QSizePolicy

from core.hf_hub_errors import HF_STATUS_URL, HubErrorInfo
from core.platform.frameless_window import (
    apply_frameless_dialog_chrome,
    configure_frameless_dialog_host,
)
from core.theme.accessors import theme_for
from core.theme.widget_styles import (
    PRESTIGE_DIALOG_CONFIRM,
    PRESTIGE_DIALOG_MESSAGE,
    PRESTIGE_DIALOG_TITLE,
    PRESTIGE_GHOST_BUTTON,
    PRESTIGE_SOURCE_CONTAINER,
)
from ui.components.dialog_card import DialogCard


class HubErrorDialog(QDialog):
    """Modal for Hub failures. Returns True when the user chooses Retry."""

    def __init__(
        self,
        parent,
        info: HubErrorInfo,
        *,
        is_dark: bool = True,
        show_retry: bool | None = None,
        show_status: bool | None = None,
    ):
        super().__init__(parent)
        self._info = info
        self._retry_chosen = False
        configure_frameless_dialog_host(self)

        retry = info.retryable if show_retry is None else bool(show_retry)
        status = info.show_status_link if show_status is None else bool(show_status)
        theme = theme_for(is_dark=is_dark)

        outer = QVBoxLayout(self)

        container = QFrame()
        container.setObjectName("HubErrorDialogContainer")
        container.setStyleSheet(
            theme.style(
                PRESTIGE_SOURCE_CONTAINER,
                object_name="HubErrorDialogContainer",
            )
            + "QLabel { border: none; background: transparent; }"
        )
        container.setMinimumWidth(420)
        c_layout = QVBoxLayout(container)
        c_layout.setContentsMargins(24, 24, 24, 24)
        c_layout.setSpacing(8)

        title_lbl = QLabel(str(info.title or "Hugging Face error"))
        title_lbl.setStyleSheet(theme.style(PRESTIGE_DIALOG_TITLE))
        msg_lbl = QLabel(info.dialog_message())
        msg_lbl.setWordWrap(True)
        msg_lbl.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Minimum)
        msg_lbl.setStyleSheet(theme.style(PRESTIGE_DIALOG_MESSAGE))

        c_layout.addWidget(title_lbl)
        c_layout.addWidget(msg_lbl)

        btns = QHBoxLayout()
        btns.setSpacing(10)
        btns.addStretch()

        dismiss_btn = QPushButton("Dismiss")
        dismiss_btn.setStyleSheet(theme.style(PRESTIGE_GHOST_BUTTON))
        dismiss_btn.clicked.connect(self.reject)
        btns.addWidget(dismiss_btn)

        if status:
            status_btn = QPushButton("Check status")
            status_btn.setStyleSheet(theme.style(PRESTIGE_GHOST_BUTTON))

            def _open_status() -> None:
                QDesktopServices.openUrl(QUrl(HF_STATUS_URL))

            status_btn.clicked.connect(_open_status)
            btns.addWidget(status_btn)

        if retry:
            retry_btn = QPushButton("Retry")
            retry_btn.setStyleSheet(theme.style(PRESTIGE_DIALOG_CONFIRM))
            retry_btn.clicked.connect(self._choose_retry)
            btns.addWidget(retry_btn)

        c_layout.addSpacing(16)
        c_layout.addLayout(btns)
        outer.addWidget(container)
        self._card = DialogCard(self, container, theme)

    def showEvent(self, event: QShowEvent) -> None:
        super().showEvent(event)
        apply_frameless_dialog_chrome(self)

    def _choose_retry(self) -> None:
        self._retry_chosen = True
        self.accept()

    def exec_retry(self) -> bool:
        """Run the dialog; return True if the user tapped Retry."""
        self.exec()
        return self._retry_chosen
