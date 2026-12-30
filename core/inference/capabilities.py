"""What each type of server needs and takes in a request (external inference plan, §5.3)."""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from core.inference.connections import InferenceConnection, model_name


@dataclass(frozen=True)
class ServerCapabilities:
    model_required: bool = False  # refuses a request that names no model
    prompt_cache: bool = False  # llama.cpp's: takes ``cache_prompt``, and the hint that ends another chat's cache
    sampling: frozenset[str] = frozenset({"temperature", "top_p", "presence_penalty"})  # strict servers refuse a field they don't know
    against_circles: bool = False  # serves open models, and takes ``AGAINST_CIRCLES``


AGAINST_CIRCLES = {"presence_penalty": 1.5}
"""For a model that was seen to think in circles (CD83): what Qwen's model cards recommend for thinking. These servers use 0
unless they are told otherwise."""
_LLAMA_CPP_SAMPLING = frozenset({"temperature", "top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty"})
_LLAMA_CPP = ServerCapabilities(prompt_cache=True, sampling=_LLAMA_CPP_SAMPLING, against_circles=True)
_BY_TYPE = {
    "llamacpp": _LLAMA_CPP,
    "lmstudio": _LLAMA_CPP,
    "ollama": ServerCapabilities(model_required=True, sampling=_LLAMA_CPP_SAMPLING, against_circles=True),  # it passes over those it doesn't know
    # Also SGLang. New versions answer without a model's name, gateways before them don't. Its ``repetition_penalty`` is no
    # ``repeat_penalty``: it counts the whole prompt, and would steer the answer away from the sources' own words (CV21).
    "vllm": ServerCapabilities(model_required=True, sampling=frozenset({"temperature", "top_p", "top_k", "min_p", "presence_penalty"}), against_circles=True),
    "openai": ServerCapabilities(model_required=True),
}
SERVER_TYPES = tuple(_BY_TYPE)


def defaults_for(server_type: str) -> ServerCapabilities:
    return _BY_TYPE.get(server_type, ServerCapabilities())


def answers_for_another(connection: InferenceConnection, answered: str) -> bool:
    """Whether the server answered with its loaded model because it doesn't know the chosen one (CV41). Only LM Studio and
    llama-server do that; a gateway names the model behind its own name in every reply."""
    def plain(name: str) -> str:  # LM Studio adds the quantisation, or a number to a second copy
        return re.split(r"[@:]", model_name(name).lower())[0].removesuffix(".gguf")

    return bool(connection.model and answered) and connection.server_type in ("lmstudio", "llamacpp") and plain(answered) != plain(connection.model)


def uses_prompt_cache(connection: InferenceConnection) -> bool:
    """Only for a server on this computer: others may refuse fields they don't know."""
    return connection.on_this_computer and defaults_for(connection.server_type).prompt_cache


def follows_model_defaults(connection: InferenceConnection) -> bool:
    """Whether the server applies the model's own sampling, rather than the settings in Qube (CD20)."""
    if connection.sampling_mode == "auto":
        return not connection.on_this_computer
    return connection.sampling_mode == "model_defaults"


def against_circles(connection: InferenceConnection, facts: Mapping[str, Any], request: Mapping[str, Any]) -> dict[str, Any]:
    """What a ``request`` in which the model thinks holds besides, if it was seen to think in circles. A value of the user's own stays."""
    if not facts.get("circles") or not defaults_for(connection.server_type).against_circles:
        return {}
    return {name: value for name, value in AGAINST_CIRCLES.items() if not request.get(name)}


def request_fields(connection: InferenceConnection) -> dict[str, Any]:
    """What every request to this connection carries besides its own fields."""
    fields: dict[str, Any] = {}
    if uses_prompt_cache(connection):
        fields["cache_prompt"] = False  # no reuse of one request's prompt for an unrelated one
    if connection.model:
        fields["model"] = connection.model
    return fields
