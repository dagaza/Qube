"""The servers Qube can send its requests to, and which one is in use (external inference plan, C2a).

Phase 0 has the two built-in connections only. What the user chose is kept in the settings:
``qube.inference.activeConnectionId``, and ``qube.inference.connections``, an object keyed by the connection's id that
holds only what differs from the built-in. Entries and fields this version doesn't know are left as they are.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any
from urllib.parse import urlsplit

from core import app_settings
from core.inference.locality import host_of, says_this_computer
from core.network import is_port_open

LMSTUDIO_ID = "builtin:lmstudio"
OLLAMA_ID = "builtin:ollama"


@dataclass(frozen=True)
class InferenceConnection:
    id: str
    label: str
    server_type: str  # see core.inference.capabilities
    base_url: str  # up to and including /v1
    model: str = ""  # empty: the server answers with the model it has loaded

    @property
    def chat_url(self) -> str:
        return f"{self.base_url}/chat/completions"

    @property
    def server_url(self) -> str:
        """Where the server's own pages start, beside the OpenAI-compatible ones."""
        return self.base_url.removesuffix("/v1")

    @property
    def port(self) -> int | None:
        return urlsplit(self.base_url).port

    @property
    def on_this_computer(self) -> bool:
        """By the address alone, so the UI thread may ask. A name that leads here isn't looked up."""
        return says_this_computer(host_of(self.base_url))


# 127.0.0.1, because "localhost" can mean ::1, where these servers don't listen.
BUILTINS = {
    c.id: c
    for c in (
        InferenceConnection(LMSTUDIO_ID, "LM Studio", "lmstudio", "http://127.0.0.1:1234/v1"),
        InferenceConnection(OLLAMA_ID, "Ollama", "ollama", "http://127.0.0.1:11434/v1"),
    )
}


class ConnectionStore:
    """The connections in the settings. It keeps no copy, so an edit of the settings file is seen at the next call."""

    def get(self, connection_id: str) -> InferenceConnection:
        """The connection, or LM Studio's when there is no such one."""
        builtin = BUILTINS.get(connection_id, BUILTINS[LMSTUDIO_ID])
        saved = app_settings.get_inference_connections().get(builtin.id)
        model = saved.get("model") if isinstance(saved, dict) else None
        return replace(builtin, model=model.strip()) if isinstance(model, str) else builtin

    def active(self) -> InferenceConnection:
        """The one in use. Without a saved choice it is LM Studio's, where requests always went (CD36)."""
        return self.get(app_settings.get_inference_active_connection_id())

    def set_active(self, connection_id: str) -> InferenceConnection:
        if connection_id not in BUILTINS:
            raise KeyError(connection_id)
        app_settings.set_inference_active_connection_id(connection_id)
        return self.active()

    def choose_if_none(self) -> InferenceConnection:
        """For a user's first switch to the external engine: the server that answers, LM Studio before Ollama (CD36)."""
        if not app_settings.get_inference_active_connection_id():
            answering = (c.id for c in BUILTINS.values() if c.port and is_port_open(c.port))
            self.set_active(next(answering, LMSTUDIO_ID))
        return self.active()

    def set_model(self, connection_id: str, model: str) -> InferenceConnection:
        """Save the model for a connection. An empty name goes back to the server's loaded model."""
        if connection_id not in BUILTINS:
            raise KeyError(connection_id)
        connections: dict[str, Any] = app_settings.get_inference_connections()
        saved = connections.get(connection_id)
        entry = {k: v for k, v in saved.items() if k != "model"} if isinstance(saved, dict) else {}
        if model.strip():
            entry["model"] = model.strip()
        connections[connection_id] = entry
        if not entry:
            del connections[connection_id]
        app_settings.set_inference_connections(connections)
        return self.get(connection_id)
