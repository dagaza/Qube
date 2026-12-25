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
_DETAILS_BUDGET_S = 2.0  # for asking Ollama about its models one by one
_NOT_CHAT = re.compile(r"embed|rerank|minilm|\bbge\b|\be5\b|\bgte\b", re.IGNORECASE)  # only when the server doesn't tell


@dataclass(frozen=True)
class ListedModel:
    id: str
    is_chat: bool = True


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


def _ask(http: requests.Session, url: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    reply = http.get(url, timeout=_TIMEOUT) if body is None else http.post(url, json=body, timeout=_TIMEOUT)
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
