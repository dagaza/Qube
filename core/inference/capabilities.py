"""What each type of server needs and takes in a request (external inference plan, §5.3)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.inference.connections import InferenceConnection


@dataclass(frozen=True)
class ServerCapabilities:
    model_required: bool = False  # refuses a request that names no model
    prompt_cache: bool = False  # llama.cpp's: takes ``cache_prompt``, and the hint that ends another chat's cache
    sampling: frozenset[str] = frozenset({"temperature", "top_p", "presence_penalty"})  # strict servers refuse a field they don't know


_LLAMA_CPP_SAMPLING = frozenset({"temperature", "top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty"})
_LLAMA_CPP = ServerCapabilities(prompt_cache=True, sampling=_LLAMA_CPP_SAMPLING)
_BY_TYPE = {
    "llamacpp": _LLAMA_CPP,
    "lmstudio": _LLAMA_CPP,
    "ollama": ServerCapabilities(model_required=True, sampling=_LLAMA_CPP_SAMPLING),  # it passes over those it doesn't know
    # Also SGLang. New versions answer without a model's name, gateways before them don't. Its ``repetition_penalty`` is no
    # ``repeat_penalty``: it counts the whole prompt, and would steer the answer away from the sources' own words (CV21).
    "vllm": ServerCapabilities(model_required=True, sampling=frozenset({"temperature", "top_p", "top_k", "min_p", "presence_penalty"})),
    "openai": ServerCapabilities(model_required=True),
}


def defaults_for(server_type: str) -> ServerCapabilities:
    return _BY_TYPE.get(server_type, ServerCapabilities())


def uses_prompt_cache(connection: InferenceConnection) -> bool:
    """Only for a server on this computer: others may refuse fields they don't know."""
    return connection.on_this_computer and defaults_for(connection.server_type).prompt_cache


def follows_model_defaults(connection: InferenceConnection) -> bool:
    """Whether the server applies the model's own sampling, rather than the settings in Qube (CD20)."""
    if connection.sampling_mode == "auto":
        return not connection.on_this_computer
    return connection.sampling_mode == "model_defaults"


def request_fields(connection: InferenceConnection) -> dict[str, Any]:
    """What every request to this connection carries besides its own fields."""
    fields: dict[str, Any] = {}
    if uses_prompt_cache(connection):
        fields["cache_prompt"] = False  # no reuse of one request's prompt for an unrelated one
    if connection.model:
        fields["model"] = connection.model
    return fields
