"""Guided tour: Settings → Help."""

from __future__ import annotations

from ui.components.onboarding_tour import OnboardingStep, OnboardingTour
from ui.onboarding.tour_helpers import open_settings_section
from ui.onboarding.tours.settings._common import make_settings_tour_finish_step


def _sv(host):
    return host.settings_view


def _open(host) -> None:
    open_settings_section(host, "help", anchor="qube-documentation")


def build_settings_help_tour(host) -> OnboardingTour:
    steps = [
        OnboardingStep(
            step_id="welcome",
            title="Help & guidance",
            body=(
                "Open Qube's help articles, replay the setup tour, and find guides for backups, "
                "your own sources and tools, voice models and removing Qube."
            ),
            on_enter=_open,
        ),
        OnboardingStep(
            step_id="documentation",
            title="Qube documentation",
            body=(
                "Opens the built-in help articles in your Library. They also answer your questions "
                "in chat, with @ and the Help tool."
            ),
            target_getter=lambda h: _sv(h).open_qube_documentation_btn,
            on_enter=lambda h: open_settings_section(h, "help", anchor="qube-documentation"),
        ),
        OnboardingStep(
            step_id="workflow_guides",
            title="Workflow guides",
            body=(
                "Step by step: back up Qube, restore it here or on another computer, and see what a "
                "backup holds."
            ),
            target_getter=lambda h: _sv(h).open_backup_restore_guide_btn,
            on_enter=lambda h: open_settings_section(h, "help", anchor="workflow-guides"),
        ),
        OnboardingStep(
            step_id="first_run",
            title="Local LLM setup tour",
            body=(
                "Replay the first-run walkthrough for Internal Engine, model download, "
                "wakeword setup, and @ mentions."
            ),
            target_getter=lambda h: _sv(h).replay_local_llm_tour_btn,
            on_enter=lambda h: open_settings_section(h, "help", anchor="tours"),
        ),
        OnboardingStep(
            step_id="composer_guide",
            title="@ Composer guide",
            body=(
                "Full reference for @ tokens, mixing limits, skills, and app commands "
                "in the chat composer."
            ),
            target_getter=lambda h: _sv(h).open_composer_mention_guide_btn,
            on_enter=lambda h: open_settings_section(h, "help", anchor="composer-mentions"),
        ),
        OnboardingStep(
            step_id="custom_sources",
            title="Custom knowledge sources",
            body=(
                "How to connect your own APIs, databases, feeds or folders. The button opens the page "
                "in Knowledge settings where you add them."
            ),
            target_getter=lambda h: _sv(h).open_custom_sources_settings_btn,
            on_enter=lambda h: open_settings_section(h, "help", anchor="custom-knowledge-sources"),
        ),
        OnboardingStep(
            step_id="composer_tools",
            title="Custom composer tools",
            body=(
                "How to bundle sources into a tool of your own, to pick with @ in chat. The button "
                "opens My knowledge, where you create one."
            ),
            target_getter=lambda h: _sv(h).open_my_knowledge_settings_btn,
            on_enter=lambda h: open_settings_section(h, "help", anchor="custom-composer-tools"),
        ),
        OnboardingStep(
            step_id="tts_models",
            title="Text-to-speech models",
            body=(
                "Which voices Qube can speak with, where to put another one, and how to get back to "
                "the default."
            ),
            target_getter=lambda h: _sv(h).help_tts_models_card,
            on_enter=lambda h: open_settings_section(h, "help", anchor="tts-models"),
        ),
        OnboardingStep(
            step_id="wakeword_models",
            title="Wakeword models",
            body=(
                "Where Qube looks for wakeword models, and what to do when a download fails."
            ),
            target_getter=lambda h: _sv(h).help_wakeword_models_card,
            on_enter=lambda h: open_settings_section(h, "help", anchor="wakeword-models"),
        ),
        OnboardingStep(
            step_id="uninstall",
            title="Uninstall Qube",
            body=(
                "How to remove Qube, with or without your data. Make a backup first if you want to "
                "keep your chats, Library and memory."
            ),
            target_getter=lambda h: _sv(h).uninstall_open_backup_settings_btn,
            on_enter=lambda h: open_settings_section(h, "help", anchor="uninstall-qube"),
        ),
        make_settings_tour_finish_step("Help settings", _open),
    ]
    return OnboardingTour(host, steps)
