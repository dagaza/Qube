"""Advanced settings section — JSON settings editor."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget

from core import system_certificates
from core import policy
from core.app_restart import restart_action_label
from core.app_settings import get_use_system_certificates
from core.settings_store import default_user_settings_path
from ui.components.brand_buttons import apply_brand_primary
from ui.components.toggle import PrestigeToggle
from ui.views.settings.policy_notice import PolicyNotice, add_notice
from ui.views.settings.settings_card_style import begin_settings_section_card
from ui.views.settings.widgets import (
    add_settings_card_form,
    add_settings_full_width_row,
    add_subsection_to_form,
    make_settings_action_row,
    make_settings_action_status_label,
    make_settings_hint,
)


def system_certificates_text() -> str:
    """What the switch covers."""
    what = "Downloads, knowledge sources and web search" if system_certificates.COVERS_WEB_SEARCH else "Downloads and knowledge sources"
    text = (f"{what} then trust the certificates that your company installed on this computer. Turn it on if they fail in your company's "
            "network with a certificate error. Connections to AI servers use these certificates in any case.")
    if not system_certificates.COVERS_WEB_SEARCH:
        text += " On macOS, web search isn't covered."
    return text


def needs_restart() -> bool:
    """Whether the switch says something else than what has counted since Qube started."""
    return get_use_system_certificates() != system_certificates.active


def sync_system_certificates(host) -> None:
    wanted = get_use_system_certificates()
    host.system_certificates_toggle.blockSignals(True)
    host.system_certificates_toggle.setChecked(wanted)
    host.system_certificates_toggle.blockSignals(False)
    given = policy.current().use_system_certificates is not None
    host.system_certificates_toggle.setEnabled(not given)
    text = system_certificates_text()
    host.system_certificates_hint.setText(f"{policy.organisation(first=True)} has set this.\n\n{text}" if given else text)
    host.system_certificates_restart.show_text(f"This is still {'off' if wanted else 'on'}. Restart Qube to turn it {'on' if wanted else 'off'}.", warns=True, fails=True)
    host.system_certificates_restart.setHidden(not needs_restart())


def build_section(host, *, is_dark: bool) -> QWidget:
    widget = QWidget()
    widget.setObjectName("SettingsFormContainer")
    layout = QVBoxLayout(widget)
    layout.setContentsMargins(15, 0, 15, 10)
    layout.setSpacing(15)

    json_card, json_card_layout = begin_settings_section_card(host, is_dark=is_dark)
    json_form = add_settings_card_form(json_card_layout)
    add_subsection_to_form(json_form, "JSON settings", anchor="json")

    host.settings_json_hint_lbl = make_settings_hint(
        f"Edit preferences in {default_user_settings_path()} "
        "(schema: assets/config/settings.schema.json). "
        "Use the built-in editor to format, validate, and save — "
        "or reload when the file changes on disk. Prefer other settings pages "
        "when possible; invalid JSON can affect startup."
    )
    host.settings_json_hint_lbl.setToolTip(
        "User settings file path, JSON schema location, and editor capabilities."
    )
    add_settings_full_width_row(json_form, host.settings_json_hint_lbl)

    host.open_settings_json_btn = QPushButton("Edit settings.json")
    apply_brand_primary(host.open_settings_json_btn, icon_name="fa5s.code")
    host.open_settings_json_btn.setToolTip(
        "Open the built-in JSON editor for user settings. "
        "Format, validate, and save — or reload when the file changes on disk."
    )
    host.open_settings_json_btn.clicked.connect(host._on_open_settings_json_clicked)

    host.settings_file_status_lbl = make_settings_action_status_label()
    host._settings_file_status_sequence = 0
    host._settings_file_status_fade_anim = None

    json_action_col = QWidget()
    json_action_col.setSizePolicy(
        QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum
    )
    json_action_col_layout = QVBoxLayout(json_action_col)
    json_action_col_layout.setContentsMargins(0, 0, 0, 0)
    json_action_col_layout.setSpacing(6)
    json_action_col_layout.addWidget(
        make_settings_action_row(host.open_settings_json_btn)
    )
    json_action_col_layout.addWidget(host.settings_file_status_lbl)
    add_settings_full_width_row(json_form, json_action_col)
    layout.addWidget(json_card)

    network_card, network_card_layout = begin_settings_section_card(host, is_dark=is_dark)
    network_form = add_settings_card_form(network_card_layout)
    add_subsection_to_form(network_form, "Network", anchor="network")
    host.system_certificates_toggle = PrestigeToggle()
    system_certificates_label = QLabel("Use your system’s certificates everywhere")
    system_certificates_label.setWordWrap(True)
    tip = (
        "For company networks that check encrypted traffic: Qube then also trusts the certificates that are installed on this computer. "
        "Off by default."
    )
    for widget_with_tip in (host.system_certificates_toggle, system_certificates_label):
        widget_with_tip.setToolTip(tip)
    host.system_certificates_toggle.setAccessibleName(system_certificates_label.text())
    row = QWidget()
    row_layout = QHBoxLayout(row)
    row_layout.setContentsMargins(0, 0, 0, 0)
    row_layout.addWidget(host.system_certificates_toggle, alignment=Qt.AlignmentFlag.AlignLeft)
    row_layout.addWidget(system_certificates_label, stretch=1)
    add_settings_full_width_row(network_form, row)
    host.system_certificates_restart = add_notice(host, PolicyNotice("", warns=True, is_dark=is_dark))
    host.system_certificates_restart_btn = QPushButton(restart_action_label())
    apply_brand_primary(host.system_certificates_restart_btn, icon_name="fa5s.redo")
    host.system_certificates_restart_btn.clicked.connect(host._on_restart_clicked)
    host.system_certificates_restart.add_button(host.system_certificates_restart_btn)
    add_settings_full_width_row(network_form, host.system_certificates_restart)
    host.system_certificates_hint = make_settings_hint("")
    add_settings_full_width_row(network_form, host.system_certificates_hint)
    sync_system_certificates(host)
    host.system_certificates_toggle.toggled.connect(host._on_system_certificates_toggled)
    layout.addWidget(network_card)

    return widget
