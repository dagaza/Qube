"""Settings handler mixin: MemoryHandlersMixin."""

from __future__ import annotations

# Shared imports from settings shell (handlers use ``self`` as SettingsView).
import os
import logging
from pathlib import Path
import qtawesome as qta
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QFrame, QPushButton,
    QLabel, QCheckBox, QLineEdit, QDoubleSpinBox, QSpinBox, QComboBox, QScrollArea, QProgressBar,
    QToolButton,
    QStyledItemDelegate, QListView, QMenu, QListWidget, QListWidgetItem, QSlider,
    QButtonGroup, QPlainTextEdit, QGraphicsOpacityEffect, QStackedWidget, QSizePolicy,
)
from PyQt6.QtCore import Qt, QSize, pyqtSignal, QTimer, QFileSystemWatcher, QPropertyAnimation, QEasingCurve
from PyQt6.QtGui import QResizeEvent, QShowEvent
from ui.views.settings.controls import TriggerPhraseListWidget
from core.audio_utils import get_input_devices, get_output_devices
from core.local_gguf_display import format_local_gguf_display, local_gguf_sort_key
from core.network import is_port_open
from core.settings_store import (
    default_user_settings_path,
    get_settings_store,
)
from core.app_settings import (
    get_enable_memory_enrichment,
    set_enable_memory_enrichment,
    get_enable_memory_promotion,
    set_enable_memory_promotion,
    get_memory_promotion_acknowledged,
    set_memory_promotion_acknowledged,
    get_enable_memory_consolidation,
    set_enable_memory_consolidation,
    get_advanced_memory_unlocked,
    set_advanced_memory_unlocked,
    get_enable_chat_personality_nudge,
    set_enable_chat_personality_nudge,
    get_memory_promotion_preset,
    set_memory_promotion_preset,
    get_profile_units,
    set_profile_units,
    DEFAULT_ENGINE_MODE,
    get_engine_mode,
    get_internal_model_path,
    expected_gguf_shard_filenames,
    is_secondary_gguf_shard,
    parse_gguf_shard_info,
    resolve_internal_model_path,
    set_internal_model_path,
    get_internal_n_gpu_layers,
    set_internal_n_gpu_layers,
    get_internal_n_threads,
    set_internal_n_threads,
    get_llm_models_dir,
    get_internal_native_chat_format,
    set_internal_native_chat_format,
    get_auto_load_last_model_on_startup,
    set_auto_load_last_model_on_startup,
    get_model_manager_hardware_suggestions,
    set_model_manager_hardware_suggestions,
    get_audio_input_device_index,
    set_audio_input_device_index,
    get_audio_output_device_index,
    set_audio_output_device_index,
    get_advanced_engine_unlocked,
    set_advanced_engine_unlocked,
    get_sidecar_model_path,
    set_sidecar_model_path,
    get_sidecar_chat_format,
    set_sidecar_chat_format,
    get_llm_temperature,
    get_llm_context_limit,
    get_llm_output_token_limit,
    get_llm_output_token_limit_enabled,
    get_llm_chat_history_messages,
    get_llm_top_k,
    get_llm_repeat_penalty,
    get_llm_presence_penalty,
    get_llm_top_p,
    get_llm_min_p,
    get_mcp_rag_auto_activator_enabled,
    get_mcp_rag_enabled,
)
from core.output_token_budget import describe_output_token_budget
from core.auxiliary_cognition import (
    get_cognition_models_dir,
    is_protected_cognition_model,
    list_selectable_cognition_models,
    resolve_active_cognition_path,
    validate_cognition_model_path,
)
from core.cpu_threads import max_cpu_threads_for_ui
from core.gpu_layers_cap import max_safe_n_gpu_layers
from ui.components.brand_buttons import (
    apply_brand_primary,
    apply_brand_danger,
)
from ui.components.wakeword_testbed_dialog import WakewordTestbedDialog
from ui.components.toggle import PrestigeToggle
from ui.components.prestige_dialog import PrestigeDialog
from ui.components.settings_json_editor_dialog import SettingsJsonEditorDialog
from ui.components.selector_button import SelectorButton
from ui.components.sidebar_list_qss import apply_sidebar_row_title_colors
from core.theme.view_theme import view_resolved_theme
from core.theme.widget_styles import (
    PRESTIGE_MUTED_LABEL,
    SETTINGS_DANGER_GHOST_BUTTON,
    SETTINGS_ICON_BUTTON,
    SETTINGS_LABEL,
)
from ui.sidebar_dimensions import LEFT_NAV_LIST_SIDEBAR_WIDTH
from ui.views.settings.controls import (
    NoScrollComboBox,
    NoScrollDoubleSpinBox,
    NoScrollSlider,
    NoScrollSpinBox,
)
from ui.views.settings.registry import SETTINGS_SECTIONS, resolve_section_id
from ui.views.settings.sections import (
    advanced,
    ai_models,
    desktop_companion,
    general,
    help,
    integrations,
    knowledge,
    memory,
    notifications,
    voice_audio,
)
logger = logging.getLogger("Qube.UI.Settings")
LOCAL_GGUF_SHARD_PATHS_ROLE = int(Qt.ItemDataRole.UserRole) + 1
COGNITION_ENTRY_DELETABLE_ROLE = int(Qt.ItemDataRole.UserRole) + 2
_SETTINGS_STATUS_BASE_HOLD_MS = 1800
_SETTINGS_STATUS_MS_PER_CHAR = 75
_SETTINGS_STATUS_MIN_HOLD_MS = 2500
_SETTINGS_STATUS_MAX_HOLD_MS = 8000
_SETTINGS_STATUS_FADE_MS = 500
_SECTION_BUILDERS = {
    "voice.audio": voice_audio.build_section,
    "ai.models": ai_models.build_section,
    "memory": memory.build_section,
    "knowledge": knowledge.build_section,
    "integrations": integrations.build_section,
    "general": general.build_section,
    "companion.desktop": desktop_companion.build_section,
    "notifications": notifications.build_section,
    "help": help.build_section,
    "advanced": advanced.build_section,
}


class MemoryHandlersMixin:
    """Behavior extracted from SettingsView."""

    def _ensure_rag_toolbar_controls(self) -> None:
        """Create RAG master toggles early so toolbar wiring does not require Knowledge UI."""
        if getattr(self, "rag_kb_cb", None) is not None:
            return

        self.rag_kb_cb = QCheckBox("Enable Local Knowledge Base")
        self.rag_kb_cb.setChecked(get_mcp_rag_enabled())
        self.rag_kb_cb.setToolTip(
            "Master switch: grants Qube permission to read and cite your local library "
            "during chat. When off, library search still runs for custom trigger phrases "
            "if NLP Auto-Activator is enabled."
        )
        self.rag_kb_cb.toggled.connect(self._on_rag_kb_settings_toggled)
        self.rag_kb_cb.setVisible(False)
        self.rag_kb_cb.setParent(self)

        self.auto_activator_cb = QCheckBox("Enable NLP Auto-Activator")
        self.auto_activator_cb.setChecked(get_mcp_rag_auto_activator_enabled())
        self.auto_activator_cb.setToolTip(
            "When enabled, custom trigger phrases can search your Knowledge Base for a single turn, "
            "even if the master RAG switch is off. Add magic words below."
        )
        self.auto_activator_cb.toggled.connect(self._on_auto_activator_settings_toggled)
        self.auto_activator_cb.setVisible(False)
        self.auto_activator_cb.setParent(self)

    def _build_triggers_manager(self) -> QWidget:
        """Builds the input box and list UI for custom RAG triggers."""
        self._ensure_rag_toolbar_controls()

        container = QWidget()
        container.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(15)

        self.rag_kb_cb.setVisible(True)
        layout.addWidget(self.rag_kb_cb)

        # Instruction Label
        instruction = QLabel("Add custom phrases that will trigger a semantic search of your Knowledge Base:")
        theme = view_resolved_theme(self)
        instruction.setStyleSheet(
            theme.style(PRESTIGE_MUTED_LABEL, font_size="12px", italic=True)
        )
        layout.addWidget(instruction)

        self.auto_activator_cb.setVisible(True)
        layout.addWidget(self.auto_activator_cb)
        
        # Input Row
        input_row = QHBoxLayout()
        self.trigger_input = QLineEdit()
        self.trigger_input.setPlaceholderText("e.g. 'search my notes for...'")
        self.trigger_input.setToolTip(
            "Type a phrase that should trigger a Knowledge Base search, then press Enter or +."
        )
        self.trigger_input.returnPressed.connect(self._on_add_trigger)
        
        self.trigger_add_btn = QPushButton()
        self.trigger_add_btn.setFixedSize(36, 36)
        self.trigger_add_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.trigger_add_btn.setToolTip("Add trigger phrase")
        
        self.trigger_add_btn.setIcon(qta.icon("fa5s.plus", color=theme.accent))
        self.trigger_add_btn.setStyleSheet(theme.style(SETTINGS_ICON_BUTTON))
        
        self.trigger_add_btn.clicked.connect(self._on_add_trigger)
        
        input_row.addWidget(self.trigger_input)
        input_row.addWidget(self.trigger_add_btn)
        layout.addLayout(input_row)
        
        # Display List
        self.trigger_list = TriggerPhraseListWidget()
        self.trigger_list.setObjectName("SettingsTriggerList")
        self.trigger_list.setMinimumHeight(180)
        self.trigger_list.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.trigger_list.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        layout.addWidget(self.trigger_list, stretch=1)
        
        self._refresh_trigger_list()
        
        return container

    def _refresh_trigger_list(self):
        """Pulls from SQLite and rebuilds the styled list."""
        if not hasattr(self, 'trigger_list'): return
        
        self.trigger_list.clear()
        triggers = self.db.get_rag_triggers()
        
        theme = view_resolved_theme(self)
        icon_color = theme.error

        list_width = max(0, self.trigger_list.viewport().width())
        if list_width <= 0:
            list_width = max(0, self.trigger_list.width())
        # Inset avoids 1px list border clipping row widgets on the right edge.
        row_width = max(0, list_width - 2)
        for phrase in triggers:
            item = QListWidgetItem()
            row = QWidget()
            row.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
            )
            layout = QHBoxLayout(row)
            layout.setContentsMargins(15, 10, 14, 10)
            layout.setSpacing(8)
            layout.setAlignment(Qt.AlignmentFlag.AlignVCenter)
            
            lbl = QLabel(phrase)
            lbl.setObjectName("SettingsTriggerPhraseLabel")
            lbl.setWordWrap(True)
            lbl.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
            )
            lbl.setStyleSheet(theme.style(SETTINGS_LABEL, font_weight="bold"))
            lbl.setMaximumWidth(self._trigger_row_text_width(row_width))
            
            del_btn = QPushButton()
            del_btn.setIcon(qta.icon('fa5s.trash-alt', color=icon_color))
            del_btn.setFixedSize(28, 28)
            del_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            del_btn.setToolTip("Remove this trigger phrase")
            del_btn.setStyleSheet(theme.style(SETTINGS_DANGER_GHOST_BUTTON))
            del_btn.clicked.connect(lambda checked, p=phrase: self._on_delete_trigger(p))
            
            layout.addWidget(lbl, stretch=1, alignment=Qt.AlignmentFlag.AlignVCenter)
            layout.addWidget(del_btn, stretch=0, alignment=Qt.AlignmentFlag.AlignVCenter)
            
            row_h = self._measure_trigger_row(row, row_width)
            item.setSizeHint(QSize(row_width, row_h))
            self.trigger_list.addItem(item)
            self.trigger_list.setItemWidget(item, row)

        self.trigger_list.doItemsLayout()

    def _measure_trigger_row(self, row: QWidget, row_width: int) -> int:
        """Height from the laid-out row widget (matches painted size, not font guesswork)."""
        text_w = self._trigger_row_text_width(row_width)
        lbl = row.findChild(QLabel, "SettingsTriggerPhraseLabel")
        if lbl is not None:
            lbl.setMaximumWidth(text_w)
            text_h = lbl.heightForWidth(text_w)
            content_h = max(text_h, 28)
            # 10px top + 10px bottom layout margins
            return max(52, content_h + 20)
        layout = row.layout()
        if layout is not None:
            row.setMinimumWidth(row_width)
            row.setMaximumWidth(row_width)
            return max(52, layout.sizeHint().height())
        return max(52, row.sizeHint().height())

    def _trigger_row_text_width(self, list_width: int) -> int:
        """Usable text width inside a trigger list row (margins + delete button)."""
        # 15 left + 14 right + 28 delete + 8 spacing + small inset buffer
        return max(80, list_width - 72)

    def _relayout_trigger_list_rows(self) -> None:
        if not hasattr(self, "trigger_list") or self.trigger_list.count() == 0:
            return
        list_width = self.trigger_list.viewport().width()
        if list_width <= 0:
            return
        row_width = max(0, list_width - 2)
        for i in range(self.trigger_list.count()):
            item = self.trigger_list.item(i)
            row = self.trigger_list.itemWidget(item)
            if row is None:
                continue
            lbl = row.findChild(QLabel, "SettingsTriggerPhraseLabel")
            if lbl is None:
                continue
            item.setSizeHint(
                QSize(row_width, self._measure_trigger_row(row, row_width))
            )
        self.trigger_list.doItemsLayout()

    def _refresh_llm_rag_triggers(self) -> None:
        if self.llm_worker is not None and hasattr(self.llm_worker, "refresh_rag_triggers"):
            self.llm_worker.refresh_rag_triggers()

    def _on_add_trigger(self):
        text = self.trigger_input.text().strip()
        if text:
            success = self.db.add_rag_trigger(text)
            if success:
                self.trigger_input.clear()
                self._refresh_trigger_list()
                self._refresh_llm_rag_triggers()

    def _on_delete_trigger(self, phrase):
        self.db.remove_rag_trigger(phrase)
        self._refresh_trigger_list()
        self._refresh_llm_rag_triggers()

    def _sync_memory_promotion_controls_for_enrichment(self) -> None:
        """Enable promotion controls only when enrichment is on; worker uses effective AND."""
        enrichment_on = get_enable_memory_enrichment()
        for widget in (
            getattr(self, "memory_promotion_toggle", None),
            getattr(self, "mem_promotion_label", None),
            getattr(self, "memory_promotion_preset_selector", None),
            getattr(self, "_promo_preset_lbl", None),
        ):
            if widget is not None:
                widget.setEnabled(enrichment_on)
        preset_selector = getattr(self, "memory_promotion_preset_selector", None)
        if preset_selector is not None:
            self._apply_settings_menu_button_chevron_state(preset_selector)
        if hasattr(self, "memory_promotion_toggle"):
            self.memory_promotion_changed.emit(
                enrichment_on and get_enable_memory_promotion()
            )

    def _on_rag_kb_settings_toggled(self, checked: bool) -> None:
        if checked:
            win = self.window()
            from ui.bootstrap_feature_prompts import ensure_search_models_for_feature

            if not ensure_search_models_for_feature(
                win,
                feature_label="Library knowledge base",
            ):
                self.rag_kb_cb.blockSignals(True)
                self.rag_kb_cb.setChecked(False)
                self.rag_kb_cb.blockSignals(False)
                return
        self.rag_kb_toggle.emit(checked)

    def _on_auto_activator_settings_toggled(self, checked: bool) -> None:
        if checked:
            win = self.window()
            from ui.bootstrap_feature_prompts import ensure_search_models_for_feature

            if not ensure_search_models_for_feature(
                win,
                feature_label="Library search phrases",
            ):
                self.auto_activator_cb.blockSignals(True)
                self.auto_activator_cb.setChecked(False)
                self.auto_activator_cb.blockSignals(False)
                return
        self.auto_activator_toggle.emit(checked)

    def _on_memory_enrichment_toggled(self, checked: bool):
        if checked:
            win = self.window()
            from core.bootstrap_manifest import BootstrapModelId
            from ui.bootstrap_feature_prompts import (
                ensure_bootstrap_model_downloaded,
                ensure_search_models_for_feature,
            )

            # The chat model finds the facts. With a server, the helper model isn't asked for (CV96).
            if get_engine_mode() == "internal" and not ensure_bootstrap_model_downloaded(
                win,
                BootstrapModelId.SIDECAR_QWEN17,
                feature_label="Memory enrichment",
            ):
                self.memory_enrichment_toggle.blockSignals(True)
                self.memory_enrichment_toggle.setChecked(False)
                self.memory_enrichment_toggle.blockSignals(False)
                return
            if not ensure_search_models_for_feature(
                win,
                feature_label="Memory enrichment",
            ):
                self.memory_enrichment_toggle.blockSignals(True)
                self.memory_enrichment_toggle.setChecked(False)
                self.memory_enrichment_toggle.blockSignals(False)
                return
        set_enable_memory_enrichment(checked)
        self.memory_enrichment_changed.emit(checked)
        self._sync_memory_promotion_controls_for_enrichment()

    def _confirm_memory_promotion_enable(self) -> bool:
        """One-time PrestigeDialog before first enable; returns True if user confirms."""
        is_dark = getattr(self.window(), "_is_dark_theme", True)
        dlg = PrestigeDialog(
            self.window(),
            "Enable memory promotion?",
            "When this is on, Qube may upgrade facts you rely on often from "
            "context or knowledge into long-term preferences — the kind of "
            "thing Qube should remember about you without being asked each time.\n\n"
            "Preferences are weighted more strongly in future recall. Runs quietly "
            "in the background (about every 6 hours). Qube never deletes memories "
            "on its own.\n\n"
            "Review promoted rows in Memory Manager. Use the Conservative preset "
            "below if you want stricter gates before anything is upgraded.\n\n"
            "Requires Memory Enrichment & Reflection to be enabled.",
            is_dark=is_dark,
            dialog_width=480,
            confirm_text="Turn on",
        )
        return bool(dlg.exec())

    def _on_memory_promotion_toggled(self, checked: bool):
        if checked and not get_memory_promotion_acknowledged():
            if not self._confirm_memory_promotion_enable():
                self.memory_promotion_toggle.blockSignals(True)
                self.memory_promotion_toggle.setChecked(False)
                self.memory_promotion_toggle.blockSignals(False)
                return
            set_memory_promotion_acknowledged(True)
        set_enable_memory_promotion(checked)
        self.memory_promotion_changed.emit(
            get_enable_memory_enrichment() and checked
        )

    def _build_profile_units_menu(self) -> None:
        if not hasattr(self, "profile_units_selector"):
            return
        items = [
            ("Use inferred units", ""),
            ("Metric", "metric"),
            ("Imperial", "imperial"),
        ]
        self._build_prestige_menu(
            self.profile_units_selector,
            items,
            self._on_profile_units_selected,
        )
        self._sync_profile_units_selector()

    def _on_profile_units_selected(self, value: str) -> None:
        set_profile_units(str(value) if value else None)

    def _sync_profile_units_selector(self) -> None:
        if not hasattr(self, "profile_units_selector"):
            return
        units = get_profile_units()
        labels = {"metric": "Metric", "imperial": "Imperial"}
        self.profile_units_selector.setText(labels.get(units or "", "Use inferred units"))
        from ui.views.settings.widgets import refit_settings_selector_width

        refit_settings_selector_width(self.profile_units_selector)

    def _build_memory_promotion_preset_menu(self) -> None:
        if not hasattr(self, "memory_promotion_preset_selector"):
            return
        items = [
            ("Conservative", "conservative"),
            ("Standard", "standard"),
            ("Aggressive", "aggressive"),
        ]
        self._build_prestige_menu(
            self.memory_promotion_preset_selector,
            items,
            self._on_memory_promotion_preset_selected,
        )
        self._sync_memory_promotion_preset_selector()

    def _on_memory_promotion_preset_selected(self, key: str) -> None:
        set_memory_promotion_preset(str(key))

    def _sync_memory_promotion_preset_selector(self) -> None:
        if not hasattr(self, "memory_promotion_preset_selector"):
            return
        labels = {
            "conservative": "Conservative",
            "standard": "Standard",
            "aggressive": "Aggressive",
        }
        current = get_memory_promotion_preset()
        self.memory_promotion_preset_selector.setText(labels.get(current, "Standard"))
        from ui.views.settings.widgets import refit_settings_selector_width

        refit_settings_selector_width(self.memory_promotion_preset_selector)

    def _on_memory_consolidation_toggled(self, checked: bool):
        set_enable_memory_consolidation(checked)
        self.memory_consolidation_changed.emit(checked)

    def _on_advanced_memory_toggled(self, checked: bool) -> None:
        set_advanced_memory_unlocked(bool(checked))
        self._apply_advanced_memory_panel_visibility()

    def _apply_advanced_memory_panel_visibility(self) -> None:
        unlocked = get_advanced_memory_unlocked()
        tour_row = getattr(self, "_tour_memory_row_preview_active", False)
        tour_panel = getattr(self, "_tour_memory_preview_active", False)
        visible = unlocked or tour_panel
        if hasattr(self, "advanced_memory_panel"):
            self.advanced_memory_panel.setVisible(visible)
        if hasattr(self, "advanced_memory_toggle"):
            self.advanced_memory_toggle.blockSignals(True)
            self.advanced_memory_toggle.setChecked(tour_row or tour_panel or unlocked)
            self.advanced_memory_toggle.blockSignals(False)

    def begin_memory_advanced_tutorial_preview(
        self, *, reveal_panel: bool = True
    ) -> None:
        """Reveal advanced memory controls during the Memory settings guided tour."""
        self._tour_memory_row_preview_active = True
        if reveal_panel:
            self._tour_memory_preview_active = True
        self._apply_advanced_memory_panel_visibility()

    def end_memory_advanced_tutorial_preview(self) -> None:
        """Restore advanced memory panel visibility after the guided tour."""
        if not (
            getattr(self, "_tour_memory_preview_active", False)
            or getattr(self, "_tour_memory_row_preview_active", False)
        ):
            return
        self._tour_memory_preview_active = False
        self._tour_memory_row_preview_active = False
        self._apply_advanced_memory_panel_visibility()
