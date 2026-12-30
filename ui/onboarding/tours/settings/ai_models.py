"""Guided tour: Settings → AI & Models."""

from __future__ import annotations

from core.app_settings import get_engine_mode
from ui.components.onboarding_tour import OnboardingStep, OnboardingTour
from ui.onboarding.tour_helpers import (
    dismiss_ai_models_tour_transients,
    open_settings_section,
)
from ui.onboarding.tours.settings._common import make_settings_tour_finish_step


GENERATION_BODY = (
    "Temperature, context window, and history limits shape reply style and "
    "memory use. Expand advanced rows for top-k, penalties, and more."
)
GENERATION_BODY_SERVER = (
    "Temperature, context limit, reply length and chat history. A server can use the model's "
    "own settings instead of Temperature and the advanced ones; a note here then says so."
)


def _sv(host):
    return host.settings_view


def _internal(_host) -> bool:
    return get_engine_mode() == "internal"


def _external(_host) -> bool:
    return get_engine_mode() == "external"


def _open(host) -> None:
    dismiss_ai_models_tour_transients(host)
    open_settings_section(host, "ai.models", anchor="engine")


def _open_anchor(host, anchor: str) -> None:
    dismiss_ai_models_tour_transients(host)
    open_settings_section(host, "ai.models", anchor=anchor)


def _open_hardware_toggle(host) -> None:
    _open_anchor(host, "hardware")
    _sv(host).begin_ai_models_hardware_tutorial_preview(reveal_panel=False)
    _refresh_tour_layout(host)


def _open_hardware(host) -> None:
    _open_anchor(host, "hardware")
    _sv(host).begin_ai_models_hardware_tutorial_preview()
    _refresh_tour_layout(host)


def _open_chat_template_toggle(host) -> None:
    _open_anchor(host, "chat_template")
    _sv(host).begin_ai_models_chat_template_tutorial_preview(reveal_panel=False)
    _refresh_tour_layout(host)


def _open_chat_template(host) -> None:
    _open_anchor(host, "chat_template")
    _sv(host).begin_ai_models_chat_template_tutorial_preview()
    _refresh_tour_layout(host)


def _refresh_tour_layout(host) -> None:
    from PyQt6.QtCore import QTimer

    refresh = getattr(host, "refresh_active_tour_layout", None)
    if refresh is not None:
        QTimer.singleShot(180, refresh)


def build_settings_ai_models_tour(host) -> OnboardingTour:
    def _on_finished() -> None:
        dismiss_ai_models_tour_transients(host)

    steps = [
        OnboardingStep(
            step_id="welcome",
            title="AI & Models settings",
            body=(
                "Choose what runs your models: Qube itself, or a server. Then set how Qube writes, "
                "add your own instructions and skills, and tune the engine. This tour shows what "
                "applies to the engine you use now."
            ),
            on_enter=_open,
        ),
        OnboardingStep(
            step_id="engine",
            title="AI Engine mode",
            body=(
                "Internal Engine runs .gguf models locally. External Server connects to "
                "a server that runs models, such as LM Studio or Ollama, on this computer or elsewhere."
            ),
            target_getter=lambda h: _sv(h).engine_selector,
            on_enter=_open,
        ),
        OnboardingStep(
            step_id="provider",
            title="Connection",
            body=(
                "With External Server, this is the server that answers: LM Studio, Ollama or a "
                "connection of your own. With Internal Engine, it isn't used."
            ),
            target_getter=lambda h: _sv(h).provider_selector,
            on_enter=_open,
        ),
        OnboardingStep(
            step_id="connections",
            title="Manage connections",
            body=(
                "Add, change, test or delete a server here, such as one of your company or of a "
                "cloud provider. Qube keeps its API key in your system's keychain."
            ),
            target_getter=lambda h: _sv(h).connections_btn,
            on_enter=_open,
            applies=_external,
        ),
        OnboardingStep(
            step_id="external_model",
            title="Model",
            body=(
                "Pick which of the server's models answers; Refresh asks for the list again. The line "
                "below shows whether the server answers and what Qube knows about it. Copy report "
                "is for somebody who helps you: it holds no key and nothing from your chats."
            ),
            target_getter=lambda h: _sv(h).external_model_row,
            on_enter=_open,
            applies=_external,
        ),
        OnboardingStep(
            step_id="local_gguf",
            title="Local model library",
            body=(
                "Models in your configured folder appear here. Use selected loads one into "
                "the Internal Engine; delete removes the file from disk."
            ),
            target_getter=lambda h: _sv(h).local_gguf_list,
            on_enter=lambda h: _open_anchor(h, "local_models"),
            applies=_internal,
        ),
        OnboardingStep(
            step_id="startup",
            title="Startup behaviour",
            body=(
                "Optionally auto-load the last used model when Qube opens — faster to chat, "
                "but slower cold start on large weights."
            ),
            target_getter=lambda h: _sv(h).auto_load_last_model_cb,
            on_enter=lambda h: _open_anchor(h, "startup"),
            applies=_internal,
        ),
        OnboardingStep(
            step_id="generation",
            title="Generation parameters",
            body=GENERATION_BODY,
            body_getter=lambda h: GENERATION_BODY if _internal(h) else GENERATION_BODY_SERVER,
            target_getter=lambda h: _sv(h).llm_temp_spin,
            on_enter=lambda h: _open_anchor(h, "generation"),
        ),
        OnboardingStep(
            step_id="custom_instructions",
            title="Custom instructions",
            body=(
                "Tell Qube how you'd like it to answer, such as the language, length or format. "
                "Keep a few profiles and choose one, or None for Qube's defaults."
            ),
            target_getter=lambda h: _sv(h).instructions_card,
            on_enter=lambda h: _open_anchor(h, "instructions"),
        ),
        OnboardingStep(
            step_id="chat_style",
            title="Chat style",
            body=(
                "Lets Qube end a general chat reply with one short follow-up, such as after a joke "
                "or a story. It doesn't apply to answers from your library or the web."
            ),
            target_getter=lambda h: _sv(h).chat_personality_toggle,
            on_enter=lambda h: _open_anchor(h, "chat_style"),
        ),
        OnboardingStep(
            step_id="reasoning_skills",
            title="Reasoning skills",
            body=(
                "Lets Qube pick up to three of its own skills by itself, to approach a question "
                "better. Off by default. You can always pick a skill yourself with @ in a message."
            ),
            target_getter=lambda h: _sv(h).skills_enabled_toggle,
            on_enter=lambda h: _open_anchor(h, "skills"),
        ),
        OnboardingStep(
            step_id="your_skills",
            title="Your skills",
            body=(
                "Write your own approaches here, and pick them with @ in a message. They work "
                "whether or not the switch above is on."
            ),
            target_getter=lambda h: _sv(h).your_skills_btn,
            on_enter=lambda h: _open_anchor(h, "skills"),
        ),
        OnboardingStep(
            step_id="advanced_hardware_toggle",
            title="Advanced hardware settings",
            body=(
                "Unlock GPU offload layers and CPU thread tuning for the native engine. "
                "Confirm the risk prompt before changing these in daily use."
            ),
            target_getter=lambda h: _sv(h).advanced_hardware_toggle,
            on_enter=_open_hardware_toggle,
            applies=_internal,
        ),
        OnboardingStep(
            step_id="gpu_layers",
            title="GPU offload layers",
            body=(
                "Choose how many transformer blocks run on the GPU (0 = CPU only). "
                "The slider maximum is a memory safe cap for your hardware — not the "
                "layer count of the loaded model — so the thumb may sit left of the end "
                "even when you offload every layer. See Inference stack below for details."
            ),
            target_getter=lambda h: _sv(h).gpu_layers_slider,
            on_enter=_open_hardware,
            applies=_internal,
        ),
        OnboardingStep(
            step_id="cpu_threads",
            title="CPU thread pool",
            body=(
                "How many CPU cores llama.cpp may use. Setting this near your core count "
                "speeds generation but can slow other apps."
            ),
            target_getter=lambda h: _sv(h).cpu_threads_slider,
            on_enter=_open_hardware,
            applies=_internal,
        ),
        OnboardingStep(
            step_id="inference_stack",
            title="Inference stack",
            body=(
                "Read-only summary: llama.cpp backend, GPU memory kind, safe layer cap, "
                "requested vs loaded GPU layers, and embedder/sidecar compute paths."
            ),
            target_getter=lambda h: _sv(h).inference_transparency_table,
            on_enter=_open_hardware,
            applies=_internal,
        ),
        OnboardingStep(
            step_id="advanced_chat_template_toggle",
            title="Advanced chat template settings",
            body=(
                "Unlock manual chat template selection for the native engine. Auto usually "
                "matches the loaded model — override only when troubleshooting prompts."
            ),
            target_getter=lambda h: _sv(h).advanced_chat_template_toggle,
            on_enter=_open_chat_template_toggle,
            applies=_internal,
        ),
        OnboardingStep(
            step_id="chat_template",
            title="Chat template selector",
            body=(
                "Pick the conversational format the model expects. Wrong templates can "
                "cause garbled replies or the model talking to itself."
            ),
            target_getter=lambda h: _sv(h).native_chat_format_selector,
            on_enter=_open_chat_template,
            applies=_internal,
        ),
        OnboardingStep(
            step_id="chat_template_reset",
            title="Reset chat template",
            body=(
                "Return to automatic template selection for the currently loaded model."
            ),
            target_getter=lambda h: _sv(h).native_chat_format_reset_btn,
            on_enter=_open_chat_template,
            applies=_internal,
        ),
        OnboardingStep(
            step_id="cognition",
            title="Auxiliary cognition",
            body=(
                "A small second model on your computer helps in the background, such as with naming "
                "chats and keeping memories in order. The one that comes with Qube suits most "
                "people; this switch lets you choose another, and a larger one needs more memory."
            ),
            target_getter=lambda h: _sv(h).advanced_engine_toggle,
            on_enter=lambda h: _open_anchor(h, "cognition"),
        ),
        make_settings_tour_finish_step("AI & Models settings", _open),
    ]
    return OnboardingTour(host, steps, on_finished=_on_finished)
