"""What a server says about its models, and when Qube chooses one (external inference plan, C2a)."""
from __future__ import annotations


import pytest

import core.inference.discovery as discovery
from core.inference.connections import InferenceConnection
from core.inference.discovery import ListedModel, ModelNotChosen, list_models, with_model
from core.inference.errors import RequestFailed
from tests.fixtures.fake_inference_server import FakeInferenceServer, error, model_list


class _Store:
    """Stands in for the settings."""

    def __init__(self) -> None:
        self.saved: list[tuple[str, str]] = []

    def set_model(self, connection_id: str, model: str) -> None:
        self.saved.append((connection_id, model))


@pytest.fixture
def server():
    with FakeInferenceServer() as fake:
        yield fake


def _connect(server, server_type: str, model: str = "") -> InferenceConnection:
    return InferenceConnection("test", "Ollama", server_type, server.base_url, model)


def _ollama(server, **models: list[str] | None) -> InferenceConnection:
    """Ollama with these models and what each can do. Names here have no colon: a keyword can't."""
    server.pages["/v1/models"] = model_list(*models, owned_by="library")
    server.show = {name: {"capabilities": can} if can is not None else {} for name, can in models.items()}
    return _connect(server, "ollama")


def test_ollama_tells_what_each_model_can_do(server) -> None:
    ollama = _ollama(server, qwen=["completion", "thinking"], words=["embedding"], embedder=None, old=None)
    assert list_models(ollama) == [ListedModel("qwen"), ListedModel("words", False), ListedModel("embedder", False), ListedModel("old")]


def test_ollama_without_models(server) -> None:
    assert list_models(_ollama(server)) == []


def test_an_ollama_that_doesn_t_list_its_models_the_openai_way(server) -> None:
    server.pages = {"/api/tags": {"models": [{"name": "qwen3:0.6b"}, {"name": "nomic-embed-text"}]}}
    assert list_models(_connect(server, "ollama")) == [ListedModel("qwen3:0.6b"), ListedModel("nomic-embed-text", False)]


def test_lm_studio_tells_each_model_s_type(server) -> None:
    server.pages["/v1/models"] = model_list("a", "b", "c", "d")
    server.pages["/api/v0/models"] = {"data": [{"id": "a", "type": "llm"}, {"id": "b", "type": "vlm"}, {"id": "c", "type": "embeddings"}, 5]}
    assert [m.is_chat for m in list_models(_connect(server, "lmstudio"))] == [True, True, False, True]


@pytest.mark.parametrize("name", ["text-embedding-nomic-embed-text-v1.5", "all-minilm:l6", "bge-m3", "BAAI/bge-reranker-v2", "intfloat/e5-large"])
def test_a_name_has_to_do_when_the_server_doesn_t_tell(server, name) -> None:
    server.pages["/v1/models"] = model_list(name, "gemma3:4b", "mistral-7b")
    assert [m.is_chat for m in list_models(_connect(server, "llamacpp"))] == [False, True, True]


@pytest.mark.parametrize("page", [{}, {"data": "text"}, {"data": [None, {"id": 5}, {}]}, []])
def test_a_strange_list_is_an_empty_one(server, page) -> None:
    server.pages["/v1/models"] = page
    assert list_models(_connect(server, "llamacpp")) == []


def test_a_server_that_can_t_be_asked(server) -> None:
    server.pages["/v1/models"] = error(500)
    with pytest.raises(RequestFailed, match="500"):
        list_models(_connect(server, "lmstudio"))
    server.pages["/v1/models"] = error(502, shape="html")
    with pytest.raises(RequestFailed, match="404"):  # nor does /api/tags answer
        list_models(_connect(server, "ollama"))


def test_a_page_that_is_not_json(server) -> None:
    server.pages["/v1/models"] = lambda handler, _body: handler.send_json(200, "<html>Welcome</html>")
    with pytest.raises(RequestFailed, match="can't be read"):
        list_models(_connect(server, "llamacpp"))


def test_many_models_don_t_hold_a_turn_up(server, monkeypatch) -> None:
    monkeypatch.setattr(discovery, "_DETAILS_BUDGET_S", -1.0)
    ollama = _ollama(server, words=["embedding"], qwen=["completion"])
    assert [m.is_chat for m in list_models(ollama)] == [True, True] and server.shown == []


def test_the_only_chat_model_is_chosen_and_saved(server) -> None:
    store = _Store()
    chosen = with_model(_ollama(server, qwen=["completion"], words=["embedding"]), store)
    assert chosen.model == "qwen" and chosen.base_url == server.base_url and store.saved == [("test", "qwen")]


@pytest.mark.parametrize(("models", "words"), [
    ({}, "no chat model yet"),
    ({"words": ["embedding"]}, "no chat model yet"),
    ({"a": ["completion"], "b": ["completion"]}, "Choose a model for Ollama in Settings"),
])
def test_otherwise_the_user_is_asked(server, models, words) -> None:
    store = _Store()
    with pytest.raises(ModelNotChosen, match=words):
        with_model(_ollama(server, **models), store)
    assert store.saved == []


def test_nothing_is_asked_when_no_choice_is_needed(server) -> None:
    for ready in (_connect(server, "lmstudio"), _connect(server, "llamacpp"), _connect(server, "ollama", "qwen3:0.6b")):
        assert with_model(ready, _Store()) is ready
    assert server.page_requests == []
