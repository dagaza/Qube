"""What each type of server needs and takes in a request (external inference plan, §5.3)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from core.inference.connections import InferenceConnection


@dataclass(frozen=True)
class ServerCapabilities:
    model_required: bool = False  # refuses a request that names no model
    prompt_cache: bool = False  # llama.cpp's: takes ``cache_prompt``, and the hint that ends another chat's cache


_LLAMA_CPP = ServerCapabilities(prompt_cache=True)
_BY_TYPE = {
    "llamacpp": _LLAMA_CPP,
    "lmstudio": _LLAMA_CPP,
    "ollama": ServerCapabilities(model_required=True),
    "vllm": ServerCapabilities(model_required=True),  # also SGLang; new versions answer without one, gateways before them don't
    "openai": ServerCapabilities(model_required=True),
}


def defaults_for(server_type: str) -> ServerCapabilities:
    return _BY_TYPE.get(server_type, ServerCapabilities())


def uses_prompt_cache(connection: InferenceConnection) -> bool:
    """Only for a server on this computer: others may refuse fields they don't know."""
    return connection.on_this_computer and defaults_for(connection.server_type).prompt_cache


def request_fields(connection: InferenceConnection) -> dict[str, Any]:
    """What every request to this connection carries besides its own fields."""
    fields: dict[str, Any] = {}
    if uses_prompt_cache(connection):
        fields["cache_prompt"] = False  # no reuse of one request's prompt for an unrelated one
    if connection.model:
        fields["model"] = connection.model
    return fields
