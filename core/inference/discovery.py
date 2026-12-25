"""What a server says about its models (external inference plan, C2a). These calls use the network: never on the UI thread."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, replace
from typing import Any

import requests

from core.inference.capabilities import defaults_for
from core.inference.connections import ConnectionStore, InferenceConnection

_TIMEOUT = (1.0, 3.0)  # connect, read
_WINDOW_TIMEOUT = (0.2, 0.3)  # a turn waits for this one
NOT_LOADED = 0
_DETAILS_BUDGET_S = 2.0  # for asking Ollama about its models one by one
_NOT_CHAT = re.compile(r"embed|rerank|minilm|\bbge\b|\be5\b|\bgte\b", re.IGNORECASE)  # only when the server doesn't tell


@dataclass(frozen=True)
class ListedModel:
    id: str
    is_chat: bool = True


@dataclass(frozen=True)
class Loaded:
    """What a server says about the model it runs."""

    window: int | None = None  # in tokens; ``NOT_LOADED`` when Ollama says that it hasn't loaded the model
    model: str = ""  # LM Studio's, when exactly one chat model is loaded (CD41)


class ModelNotChosen(Exception):
    """The server needs a model's name, and Qube can't tell which one the user wants. Its text is for the user."""

    def __init__(self, connection: InferenceConnection, choices: int) -> None:
        if choices:
            text = f"Choose a model for {connection.label} in Settings → AI & Models, then ask again."
        else:
            text = f"{connection.label} has no chat model yet. Download one in {connection.label}, then ask again."
        super().__init__(text)


def list_models(connection: InferenceConnection) -> list[ListedModel]:
    """The models the server lists. Raises ``requests.RequestException`` when it can't be asked."""
    with requests.Session() as http:
        try:
            ids = _names(_ask(http, f"{connection.base_url}/models"), "data", "id")
        except requests.HTTPError:
            if connection.server_type != "ollama":
                raise
            ids = _names(_ask(http, f"{connection.server_url}/api/tags"), "models", "name")
        is_chat = _chat_models(http, connection, ids)
    return [ListedModel(i, is_chat.get(i, not _NOT_CHAT.search(i))) for i in ids]


def with_model(connection: InferenceConnection, store: ConnectionStore) -> InferenceConnection:
    """The connection, ready for a request.

    A model is chosen for the user only when the server requires one and has exactly one for chat (CD37). The choice is
    saved, so a second model downloaded later changes nothing.
    """
    if not _needs_choice(connection):
        return connection
    models = list_models(connection)
    choice = only_choice(connection, models)
    if not choice:
        raise ModelNotChosen(connection, sum(m.is_chat for m in models))
    store.set_model(connection.id, choice)
    return replace(connection, model=choice)


def only_choice(connection: InferenceConnection, models: list[ListedModel]) -> str:
    """The model Qube may choose for the user, or nothing."""
    chat = [m.id for m in models if m.is_chat]
    return chat[0] if _needs_choice(connection) and len(chat) == 1 else ""


def _needs_choice(connection: InferenceConnection) -> bool:
    return not connection.model and defaults_for(connection.server_type).model_required


def what_is_loaded(connection: InferenceConnection) -> Loaded:
    """The context window that the server runs the connection's model with (CD35), and LM Studio's loaded model.

    Both are empty when a server doesn't tell: no answer came in half a second, LM Studio hasn't loaded the model, or it
    is another type of server.
    """
    try:
        with requests.Session() as http:
            if connection.server_type == "ollama":
                rows = _ask(http, f"{connection.server_url}/api/ps", timeout=_WINDOW_TIMEOUT).get("models")
                name = _ollama_name(connection.model)
                if isinstance(rows, list) and not any(isinstance(r, dict) and _same(r.get("name"), name) for r in rows):
                    return Loaded(NOT_LOADED)
                return Loaded(_smallest(rows, "context_length", "name", name))
            if connection.server_type == "lmstudio":
                rows = _ask(http, f"{connection.server_url}/api/v0/models", timeout=_WINDOW_TIMEOUT).get("data")
                listed = isinstance(rows, list) and any(isinstance(r, dict) and r.get("id") == connection.model for r in rows)
                # Without a name, or with one it doesn't know, it answers with a loaded model (CV41).
                window = _smallest(rows, "loaded_context_length", "id", connection.model if listed else None)
                return Loaded(window, _only_loaded(rows))
    except requests.RequestException:
        pass
    return Loaded()


def load_model(connection: InferenceConnection, *, timeout: tuple[float, float]) -> None:
    """Have Ollama load the connection's model, without a prompt (CD39). It answers once the model is loaded, or at once
    when it already was. Raises ``requests.RequestException``."""
    with requests.Session() as http:
        _ask(http, f"{connection.server_url}/api/generate", {"model": connection.model, "stream": False}, timeout=timeout)


def _smallest(rows: Any, field: str, name: str, model: str | None) -> int | None:
    """The smallest window among the rows for this model, or among all of them. An embedding model's doesn't count."""
    windows = [
        row[field]
        for row in (rows if isinstance(rows, list) else [])
        if isinstance(row, dict)
        and (_same(row.get(name), model) if model is not None else row.get("type") in ("llm", "vlm"))
        and type(row.get(field)) is int
        and row[field] > 0
    ]
    return min(windows, default=None)


def _only_loaded(rows: Any) -> str:
    """The name of LM Studio's loaded chat model, or nothing when there are more."""
    names = [
        row.get("id")
        for row in (rows if isinstance(rows, list) else [])
        if isinstance(row, dict) and row.get("type") in ("llm", "vlm") and row.get("state") == "loaded"
    ]
    return names[0] if len(names) == 1 and isinstance(names[0], str) else ""


def _same(name: Any, model: str) -> bool:
    return isinstance(name, str) and name.lower() == model.lower()


def _ollama_name(model: str) -> str:
    return model if ":" in model.rsplit("/", 1)[-1] else f"{model}:latest"


def _ask(
    http: requests.Session, url: str, body: dict[str, Any] | None = None, *, timeout: tuple[float, float] = _TIMEOUT
) -> dict[str, Any]:
    reply = http.get(url, timeout=timeout) if body is None else http.post(url, json=body, timeout=timeout)
    reply.raise_for_status()
    data = reply.json()  # requests' JSONDecodeError is a RequestException
    return data if isinstance(data, dict) else {}


def _names(data: dict[str, Any], rows: str, name: str) -> list[str]:
    """Ollama without models sends ``"data": null`` (CV29)."""
    found = data.get(rows)
    values = [row.get(name) for row in found if isinstance(row, dict)] if isinstance(found, list) else []
    return [v for v in values if isinstance(v, str) and v]


def _chat_models(http: requests.Session, connection: InferenceConnection, ids: list[str]) -> dict[str, bool]:
    """Which models are for chat, where the server tells: ``/v1/models`` doesn't (CV39)."""
    told: dict[str, bool] = {}
    try:
        if connection.server_type == "lmstudio":
            rows = _ask(http, f"{connection.server_url}/api/v0/models").get("data")
            for row in rows if isinstance(rows, list) else []:
                if isinstance(row, dict) and isinstance(row.get("type"), str):
                    told[str(row.get("id"))] = row["type"] in ("llm", "vlm")
        elif connection.server_type == "ollama":
            deadline = time.monotonic() + _DETAILS_BUDGET_S
            for model in ids:
                if time.monotonic() > deadline:
                    break
                can = _ask(http, f"{connection.server_url}/api/show", {"model": model}).get("capabilities")
                if isinstance(can, list) and can:
                    told[model] = "completion" in can
    except requests.RequestException:
        pass  # an older server: the names have to do
    return told
