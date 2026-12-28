"""What a server is, and what it says about its models (external inference plan, C2a, C10a). These calls use the network: never on the UI thread."""
from __future__ import annotations

import re
import time
from dataclasses import dataclass, replace
from typing import Any

from core.inference.capabilities import defaults_for
from core.inference.client import Timeouts, inference_client
from core.inference.connections import ConnectionStore, InferenceConnection
from core.inference.errors import ModelNotChosen, RequestFailed
from core.inference.locality import Locality, classify, host_of

_TIMEOUTS = (1.0, 3.0)  # connect, read
_WINDOW_TIMEOUTS = (0.2, 0.3)  # a turn waits for this one
_WINDOW_TIMEOUTS_ELSEWHERE = (1.0, 1.0)  # likewise, on a network
NOT_LOADED = 0
_DETAILS_BUDGET_S = 2.0  # for asking Ollama about its models one by one
NO_LIST = (404, 405, 501)  # not every gateway has a list of its models
_VERSION = re.compile(r"[0-9A-Za-z][0-9A-Za-z.+_-]{0,39}")
_NOT_CHAT = re.compile(r"embed|rerank|minilm|\bbge\b|\be5\b|\bgte\b", re.IGNORECASE)  # only when the server doesn't tell


@dataclass(frozen=True)
class ListedModel:
    id: str
    is_chat: bool = True


@dataclass(frozen=True)
class Loaded:
    """What a server says about the model it runs."""

    window: int | None = None  # in tokens; ``NOT_LOADED`` when Ollama says that it hasn't loaded the model
    model: str = ""  # when exactly one chat model is loaded (CD41); not Ollama's
    server_type: str = ""  # what the answer shows the server to be; "auto": not what it was taken for


def list_models(connection: InferenceConnection, *, timeouts: Timeouts = _TIMEOUTS) -> list[ListedModel]:
    """The models the server lists. Raises ``RequestFailed`` when it can't be asked."""
    try:
        ids = _names(_ask(connection, f"{connection.base_url}/models", timeouts=timeouts), "data", "id")
    except RequestFailed as e:
        if connection.server_type != "ollama" or e.failure.status is None:
            raise
        ids = _names(_ask(connection, f"{connection.server_url}/api/tags", timeouts=timeouts), "models", "name")
    is_chat = _chat_models(connection, ids)
    return [ListedModel(i, is_chat.get(i, not _NOT_CHAT.search(i))) for i in ids]


def with_type(connection: InferenceConnection, store: ConnectionStore) -> InferenceConnection:
    """The connection with its server's type (CD23). When the user left it open, the server is asked once, and the answer
    kept. The type stays open while the server can't be asked: the request itself will say why."""
    known = store.typed(connection)
    if known.server_type != "auto":
        return known
    try:
        return store.learn_type(connection, identify(connection))
    except RequestFailed:
        return connection


def identify(connection: InferenceConnection, *, timeouts: Timeouts = _TIMEOUTS) -> str:
    """The server's type, from its list of models. Pages that only one kind of server has are looked for on this computer
    and on private networks alone: a company's gateway would log them as attempts to break in."""
    try:
        told = _type_in(_rows(_ask(connection, f"{connection.base_url}/models", timeouts=timeouts)))
    except RequestFailed as e:
        if e.failure.status not in NO_LIST:
            raise
        told = ""
    if told:
        return told
    if _nearby(connection):
        for path, field, server_type in (("/api/version", "version", "ollama"), ("/props", "default_generation_settings", "llamacpp"),
                                         ("/api/v0/models", "data", "lmstudio")):
            try:
                if field in _ask(connection, connection.server_url + path, timeouts=timeouts):
                    return server_type
            except RequestFailed as e:
                if e.failure.kind in ("Timeout", "Unreachable"):
                    raise
    return "openai"


def _type_in(rows: list[dict[str, Any]]) -> str:
    """What the list itself shows (CV39, CV58, CV59)."""
    for row in rows:
        if row.get("owned_by") == "llamacpp":
            return "llamacpp"
        if row.get("owned_by") in ("vllm", "sglang") or _tokens(row.get("max_model_len")):
            return "vllm"
    return ""


def _nearby(connection: InferenceConnection) -> bool:
    return classify(host_of(connection.base_url)) in (Locality.THIS_COMPUTER, Locality.PRIVATE)


def with_model(connection: InferenceConnection, store: ConnectionStore) -> InferenceConnection:
    """The connection, ready for a request.

    A model is chosen for the user only when the server requires one and has exactly one for chat (CD37). The choice is
    saved, so a second model downloaded later changes nothing.
    """
    if not _needs_choice(connection):
        return connection
    try:
        models = list_models(connection)
    except RequestFailed as e:
        if e.failure.status not in NO_LIST:
            raise
        models = []
    choice = only_choice(connection, models)
    if not choice:
        raise ModelNotChosen(connection, sum(m.is_chat for m in models))
    store.set_model(connection.id, choice)
    return replace(connection, model=choice)


def only_choice(connection: InferenceConnection, models: list[ListedModel]) -> str:
    """The model Qube may choose for the user, or nothing. On Azure the list may name what isn't deployed."""
    chat = [m.id for m in models if m.is_chat]
    return chat[0] if _needs_choice(connection) and len(chat) == 1 and not connection.on_azure else ""


def _needs_choice(connection: InferenceConnection) -> bool:
    return not connection.model and defaults_for(connection.server_type).model_required


def what_is_loaded(connection: InferenceConnection, *, timeouts: Timeouts | None = None) -> Loaded:
    """The context window that the server runs the connection's model with (CD35), and the name of a loaded model.

    Both are empty when a server doesn't tell: no answer came in time, LM Studio hasn't loaded the model, or it is a type
    of server that has nothing to tell. ``timeouts``: for somebody who can wait longer than a turn.
    """
    try:
        if connection.server_type == "ollama":
            rows = _ask(connection, f"{connection.server_url}/api/ps", timeouts=timeouts or _WINDOW_TIMEOUTS).get("models")
            name = _ollama_name(connection.model)
            if isinstance(rows, list) and not any(isinstance(r, dict) and _same(r.get("name"), name) for r in rows):
                return Loaded(NOT_LOADED)
            return Loaded(_smallest(rows, "context_length", "name", name))
        if connection.server_type == "lmstudio":
            rows = _ask(connection, f"{connection.server_url}/api/v0/models", timeouts=timeouts or _WINDOW_TIMEOUTS).get("data")
            listed = isinstance(rows, list) and any(isinstance(r, dict) and r.get("id") == connection.model for r in rows)
            # Without a name, or with one it doesn't know, it answers with a loaded model (CV41).
            window = _smallest(rows, "loaded_context_length", "id", connection.model if listed else None)
            return Loaded(window, _only_loaded(rows))
        if connection.server_type in ("vllm", "llamacpp"):
            return _in_the_list(connection, timeouts)
    except RequestFailed as e:
        if e.failure.status == 404:  # another server has taken this address
            return Loaded(server_type="auto")
    return Loaded()


def version_of(connection: InferenceConnection) -> str:
    """The server's version, for the connection report; empty when it doesn't tell. LM Studio has no page for it."""
    path, field = {"ollama": ("/api/version", "version"), "vllm": ("/version", "version"), "llamacpp": ("/props", "build_info")}.get(connection.server_type, ("", ""))
    if not path or not _nearby(connection):
        return ""
    try:
        version = _ask(connection, connection.server_url + path).get(field)
    except RequestFailed:
        return ""
    return version if isinstance(version, str) and _VERSION.fullmatch(version) else ""


def _in_the_list(connection: InferenceConnection, timeouts: Timeouts | None) -> Loaded:
    """vLLM, SGLang and llama-server tell the running window beside the model's name (CV58, CV59)."""
    timeouts = timeouts or (_WINDOW_TIMEOUTS if connection.on_this_computer else _WINDOW_TIMEOUTS_ELSEWHERE)
    rows = _rows(_ask(connection, f"{connection.base_url}/models", timeouts=timeouts))
    server_type = _type_in(rows)
    windows = {str(row.get("id")): window for row in rows if (window := _listed_window(row))}
    # An adapter's row has no window, and llama-server answers for any name: then the only one there is counts.
    window = windows.get(connection.model) or (next(iter(windows.values())) if len(set(windows.values())) == 1 else None)
    if not windows and server_type == "llamacpp" and _nearby(connection):  # an older build
        try:
            settings = _ask(connection, f"{connection.server_url}/props", timeouts=timeouts).get("default_generation_settings")
            window = _tokens(settings.get("n_ctx")) if isinstance(settings, dict) else None
        except RequestFailed:
            pass
    return Loaded(window, str(rows[0].get("id") or "") if len(rows) == 1 else "", server_type)


def _listed_window(row: dict[str, Any]) -> int | None:
    """The running window. ``n_ctx_train`` is only what the model could have."""
    meta = row.get("meta")
    return _tokens(row.get("max_model_len")) or (_tokens(meta.get("n_ctx")) if isinstance(meta, dict) else None)


def _tokens(value: Any) -> int | None:
    return value if type(value) is int and value > 0 else None


def _rows(data: dict[str, Any]) -> list[dict[str, Any]]:
    found = data.get("data")
    return [row for row in found if isinstance(row, dict)] if isinstance(found, list) else []


def load_model(connection: InferenceConnection, *, timeouts: Timeouts) -> None:
    """Have Ollama load the connection's model, without a prompt (CD39). It answers once the model is loaded, or at once
    when it already was. Raises ``RequestFailed``."""
    _ask(connection, f"{connection.server_url}/api/generate", {"model": connection.model, "stream": False}, timeouts=timeouts)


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


def _ask(connection: InferenceConnection, url: str, body: dict[str, Any] | None = None, *, timeouts: Timeouts = _TIMEOUTS) -> dict[str, Any]:
    data = inference_client.get_json(connection, url, body, timeouts=timeouts, user_data=False)
    return data if isinstance(data, dict) else {}


def _names(data: dict[str, Any], rows: str, name: str) -> list[str]:
    """Ollama without models sends ``"data": null`` (CV29)."""
    found = data.get(rows)
    values = [row.get(name) for row in found if isinstance(row, dict)] if isinstance(found, list) else []
    return [v for v in values if isinstance(v, str) and v]


def _chat_models(connection: InferenceConnection, ids: list[str]) -> dict[str, bool]:
    """Which models are for chat, where the server tells: ``/v1/models`` doesn't (CV39)."""
    told: dict[str, bool] = {}
    try:
        if connection.server_type == "lmstudio":
            rows = _ask(connection, f"{connection.server_url}/api/v0/models").get("data")
            for row in rows if isinstance(rows, list) else []:
                if isinstance(row, dict) and isinstance(row.get("type"), str):
                    told[str(row.get("id"))] = row["type"] in ("llm", "vlm")
        elif connection.server_type == "ollama":
            deadline = time.monotonic() + _DETAILS_BUDGET_S
            for model in ids:
                if time.monotonic() > deadline:
                    break
                can = _ask(connection, f"{connection.server_url}/api/show", {"model": model}).get("capabilities")
                if isinstance(can, list) and can:
                    told[model] = "completion" in can
    except RequestFailed:
        pass  # an older server: the names have to do
    return told
