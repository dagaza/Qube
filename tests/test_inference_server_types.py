"""What a server is, and the window it runs its model with (external inference plan, C10a; CD23, CV58, CV59, CV66)."""
from __future__ import annotations

import threading
import time

import pytest

from core import app_settings
from core.inference.capabilities import request_fields, uses_prompt_cache
from core.inference.connections import BUILTINS, LMSTUDIO_ID, ConnectionStore, InferenceConnection, model_name
from core.inference.discovery import what_is_loaded, with_model, with_type
from core.inference.errors import ModelNotChosen
from core.inference.locality import Locality
from core.settings_store import get_settings_store
from tests.external_engine_bench import ExternalBench
from tests.fixtures.fake_inference_server import FakeInferenceServer, error, model_list
from ui.views.settings.external_model_row import _labels

GGUF = "G:\\llm\\models\\Mistral-7B-Instruct-v0.3-Q4_K_M.gguf"
VLLM = {"data": [{"id": "Qwen/Qwen3-8B-AWQ", "object": "model", "owned_by": "vllm", "root": "Qwen/Qwen3-8B-AWQ", "parent": None, "max_model_len": 16384}]}
SGLANG = {"data": [{"id": "qwen", "owned_by": "sglang", "root": "qwen", "max_model_len": 16384}]}
LLAMA = {"object": "list", "models": [{"name": GGUF}], "data": [  # b13368, as recorded, with a smaller window than the model's own
    {"id": GGUF, "aliases": [GGUF], "tags": [], "object": "model", "owned_by": "llamacpp", "meta": {"vocab_type": 1, "n_vocab": 32768, "n_ctx": 16384, "n_ctx_train": 32768}}]}
OLD_LLAMA = {"data": [{"id": "m.gguf", "owned_by": "llamacpp", "meta": {"n_ctx_train": 32768}}]}
LOADING_LLAMA = {"data": [{"id": "m.gguf", "owned_by": "llamacpp", "meta": None}]}
PROPS = {"default_generation_settings": {"n_ctx": 16384}, "total_slots": 4}
LISTED = model_list("a", "b")
VENDOR = {"/api/version", "/props", "/api/v0/models"}


@pytest.fixture(autouse=True)
def _settings(_qube_app):
    yield
    for name in (app_settings.KEY_INFERENCE_CONNECTIONS, app_settings.KEY_INFERENCE_ACTIVE_CONNECTION_ID):
        get_settings_store().remove(name)


@pytest.fixture
def server():
    with FakeInferenceServer() as server:
        yield server


def _own(server, **values) -> InferenceConnection:
    return ConnectionStore().add(server.base_url, label="My server", **values)


def _asked(server) -> list[str]:
    return [r.path for r in server._requests]


# ---------------------------------------------------------------- which server it is


@pytest.mark.parametrize(("pages", "server_type"), [
    ({"/v1/models": VLLM}, "vllm"), ({"/v1/models": SGLANG}, "vllm"), ({"/v1/models": LLAMA}, "llamacpp"), ({"/v1/models": OLD_LLAMA}, "llamacpp"),
    ({"/v1/models": {"data": None}, "/api/version": {"version": "0.20.2"}}, "ollama"),
    ({"/v1/models": LISTED, "/props": PROPS}, "llamacpp"),
    ({"/v1/models": LISTED, "/api/version": {"error": "Unexpected endpoint"}, "/api/v0/models": {"data": []}}, "lmstudio"),
    ({"/v1/models": LISTED}, "openai"), ({"/v1/models": error(404)}, "openai"),
    ({"/v1/models": LISTED, "/api/version": "<html>", "/props": [], "/api/v0/models": 5}, "openai"),
    ({"/v1/models": {"data": [5, None, {"owned_by": ["vllm"]}, {"max_model_len": "1"}]}}, "openai"),
])
def test_a_server_is_told_by_what_it_says(server, pages, server_type) -> None:
    server.pages = pages
    own, store = _own(server), ConnectionStore()
    assert with_type(own, store) == InferenceConnection(own.id, "My server", server_type, server.base_url)
    asked = len(server._requests)
    assert with_type(own, store).server_type == server_type and len(server._requests) == asked, "once"
    assert store.find(own.id).server_type == "auto", "the user's own choice stays as it is"


@pytest.mark.parametrize("place", [Locality.INTERNET, Locality.UNKNOWN])
def test_a_server_on_the_internet_is_asked_for_nothing_special(server, monkeypatch, place) -> None:
    monkeypatch.setattr("core.inference.discovery.classify", lambda _host: place)
    server.pages = {"/v1/models": LISTED, "/props": PROPS}
    own = with_type(_own(server), ConnectionStore())
    server.pages["/v1/models"] = OLD_LLAMA
    assert own.server_type == "openai" and what_is_loaded(InferenceConnection("x", "X", "llamacpp", server.base_url)).window is None
    assert not VENDOR & set(_asked(server))


def test_on_a_private_network_it_is_asked(server, monkeypatch) -> None:
    monkeypatch.setattr("core.inference.discovery.classify", lambda _host: Locality.PRIVATE)
    server.pages = {"/v1/models": LISTED, "/props": PROPS}
    assert with_type(_own(server), ConnectionStore()).server_type == "llamacpp"


@pytest.mark.parametrize("pages", [{"/v1/models": error(401)}, {"/v1/models": error(503, "Loading model")}, {"/v1/models": "<html>"}])
def test_a_server_that_can_not_be_told_is_asked_again(server, pages) -> None:
    server.pages = pages
    own, store = _own(server), ConnectionStore()
    assert with_type(own, store) is own and "learned" not in app_settings.get_inference_connections()[own.id]
    server.pages = {"/v1/models": VLLM}
    assert with_type(own, store).server_type == "vllm"


def test_nobody_there() -> None:
    with FakeInferenceServer() as server:
        own = _own(server)
    assert with_type(own, ConnectionStore()) is own


def test_a_type_the_user_chose_is_not_asked_for(server) -> None:
    server.pages = {"/v1/models": VLLM}
    own, store = _own(server, server_type="openai"), ConnectionStore()
    for connection in (own, *BUILTINS.values()):
        assert with_type(connection, store) is connection and store.learn_type(connection, "vllm") is connection
    assert server._requests == [] and "learned" not in app_settings.get_inference_connections()[own.id]


def test_what_was_learned_belongs_to_the_address(server) -> None:
    store = ConnectionStore()
    own = _own(server)
    store.learn(own, "m", chars_per_token=3.5)
    typed = store.learn_type(own, "vllm")
    assert typed.server_type == "vllm" and store.typed(own) == typed and store.typed(typed) is typed
    assert app_settings.get_inference_connections()[own.id]["learned"] == {"models": {"m": {"chars_per_token": 3.5}}, "server_type": "vllm"}
    assert store.learn_type(typed, "auto") == own and store.typed(own) is own and store.capabilities(own, "m") == {"chars_per_token": 3.5}
    store.learn_type(own, "vllm")
    moved = store.update(own.id, base_url="https://other.example.com")
    assert store.typed(moved) is moved and store.typed(own) is own and store.learn_type(own, "vllm") is own
    store.learn_type(moved, "openai")
    assert store.typed(own) is own and store.typed(moved).server_type == "openai"
    store.remove(own.id)
    assert store.learn_type(moved, "vllm") is moved and store.typed(moved) is moved


# ---------------------------------------------------------------- its window


def _loaded(server, server_type: str, model: str = ""):
    return what_is_loaded(InferenceConnection("x", "X", server_type, server.base_url, model))


@pytest.mark.parametrize(("server_type", "model", "pages", "window"), [
    ("vllm", "Qwen/Qwen3-8B-AWQ", {"/v1/models": VLLM}, 16384), ("vllm", "qwen", {"/v1/models": SGLANG}, 16384),
    ("vllm", "my-adapter", {"/v1/models": {"data": [*VLLM["data"], {"id": "my-adapter", "parent": "Qwen/Qwen3-8B-AWQ", "max_model_len": None}]}}, 16384),
    ("vllm", "b", {"/v1/models": {"data": [{"id": "a", "max_model_len": 8192}, {"id": "b", "max_model_len": 4096}]}}, 4096),
    ("vllm", "c", {"/v1/models": {"data": [{"id": "a", "max_model_len": 8192}, {"id": "b", "max_model_len": 4096}]}}, None),
    ("llamacpp", "", {"/v1/models": LLAMA}, 16384), ("llamacpp", GGUF, {"/v1/models": LLAMA}, 16384), ("llamacpp", "any-name", {"/v1/models": LLAMA}, 16384),
    ("llamacpp", "", {"/v1/models": OLD_LLAMA, "/props": PROPS}, 16384), ("llamacpp", "", {"/v1/models": OLD_LLAMA}, None),
    ("llamacpp", "", {"/v1/models": LOADING_LLAMA, "/props": {"default_generation_settings": None}}, None),
    ("llamacpp", "", {"/v1/models": LOADING_LLAMA, "/props": {"default_generation_settings": {"n_ctx": "16384"}}}, None),
    ("vllm", "a", {"/v1/models": {"data": [{"id": "a", "max_model_len": True}, 5]}}, None), ("vllm", "a", {"/v1/models": {"data": [{"id": "a", "max_model_len": 0}]}}, None),
    ("vllm", "a", {"/v1/models": []}, None), ("vllm", "a", {"/v1/models": error(500)}, None),
    ("openai", "a", {"/v1/models": VLLM}, None),
])
def test_which_window_counts(server, server_type, model, pages, window) -> None:
    server.pages = pages
    assert _loaded(server, server_type, model).window == window


def test_who_is_asked(server) -> None:
    server.pages = {"/v1/models": LLAMA, "/props": PROPS}
    _loaded(server, "llamacpp")
    assert _asked(server) == ["/v1/models"], "a new build tells it all at once"
    _loaded(server, "openai", "m")
    _loaded(server, "auto", "m")
    assert _asked(server) == ["/v1/models"], "nobody asks a gateway at every turn"


def test_the_loaded_models_name(server) -> None:
    server.pages = {"/v1/models": LLAMA}
    assert _loaded(server, "llamacpp").model == GGUF
    server.pages = {"/v1/models": LISTED}
    assert _loaded(server, "llamacpp").model == ""


def test_an_address_that_another_server_has_taken(server) -> None:
    for pages, taken_for, shown in (({"/v1/models": VLLM}, "ollama", "auto"), ({"/v1/models": VLLM}, "lmstudio", "auto"),
                                    ({"/v1/models": VLLM}, "llamacpp", "vllm"), ({"/v1/models": LLAMA}, "vllm", "llamacpp")):
        server.pages = pages
        assert _loaded(server, taken_for, "m").server_type == shown


def test_a_slow_server_on_a_network_gets_more_time(server, monkeypatch) -> None:
    server.pages = {"/v1/models": lambda h, _b: (time.sleep(0.5), h.send_json(200, VLLM))}
    assert _loaded(server, "vllm", "a").window is None
    monkeypatch.setattr(InferenceConnection, "on_this_computer", False)
    assert _loaded(server, "vllm", "a").window == 16384


# ---------------------------------------------------------------- the model


def test_these_need_a_models_name(server) -> None:
    store = ConnectionStore()
    server.pages = {"/v1/models": VLLM}
    own = _own(server)
    assert with_model(with_type(own, store), store).model == "Qwen/Qwen3-8B-AWQ" == store.find(own.id).model, "the only one"
    gateway = _own(server, server_type="openai")
    for page in (LISTED, {"data": []}, error(404)):
        server.pages = {"/v1/models": page}
        with pytest.raises(ModelNotChosen, match="^Choose a model for My server in Settings"):
            with_model(gateway, store)


def test_what_a_request_carries(server) -> None:
    local = with_type(_own(server), ConnectionStore())
    assert request_fields(local) == {}
    server.pages = {"/v1/models": LLAMA}
    llama = with_type(_own(server), ConnectionStore())
    assert uses_prompt_cache(llama) and request_fields(llama) == {"cache_prompt": False}
    assert request_fields(InferenceConnection("x", "X", "llamacpp", "http://192.0.2.7:8080/v1", GGUF)) == {"model": GGUF}, "whole"


def test_names_on_the_page() -> None:
    assert _labels([GGUF, "Qwen/Qwen3-8B-AWQ"]) == {GGUF: "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf", "Qwen/Qwen3-8B-AWQ": "Qwen/Qwen3-8B-AWQ"}
    assert _labels(["/a/m.gguf", "/b/m.gguf", "/c/n.gguf"]) == {"/a/m.gguf": "/a/m.gguf", "/b/m.gguf": "/b/m.gguf", "/c/n.gguf": "n.gguf"}
    assert model_name("") == ""


# ---------------------------------------------------------------- whole turns


@pytest.fixture(scope="module")
def _bench(_qube_app, tmp_path_factory):
    with FakeInferenceServer() as server:
        yield ExternalBench(server, tmp_path_factory.mktemp("types"))


@pytest.fixture
def bench(_bench):
    _bench.reset()
    _bench.worker.context_window = 32_000
    _bench.worker._server_window = _bench.worker._server_model = None
    yield _bench
    _bench.connect("lmstudio", "", LMSTUDIO_ID)


def _long_chat(bench) -> str:
    session = bench.new_session()
    for i in range(12):
        bench.db.add_message(session, "user", f"Question {i}. " + "The garden is quiet and the pots are dry. " * 300)
        bench.db.add_message(session, "assistant", f"Answer {i}. " + "Water them early in the morning. " * 380)
    return session


@pytest.mark.parametrize("page", [VLLM, LLAMA], ids=["vLLM", "llama-server"])
def test_a_long_chat_is_fitted_to_the_servers_window(bench, page) -> None:
    def sent(session: str) -> int:
        assert bench.ask(session=session).saved_reply == "Hello there."
        return sum(len(str(m["content"])) for m in bench.server.requests[-1].body["messages"]) // 4

    session = _long_chat(bench)
    own = _own(bench.server, model="m")
    bench.worker.set_active_connection(own.id)
    whole = sent(session)
    assert whole > 16384 and bench.worker.active_context_window() == 32_000
    ConnectionStore().learn_type(bench.worker.connection, "auto")
    bench.worker.reload_connection()
    bench.server.pages["/v1/models"] = page
    assert sent(session) < 16384 - 1000 and bench.worker.active_context_window() == 16384
    assert bench.worker.routing_debug_buffer.latest().trace["inference"]["server_type"] in ("vllm", "llamacpp")


def test_the_window_the_user_gives(bench) -> None:
    own = _own(bench.server, server_type="vllm", model="m", context_tokens=8192)
    bench.worker.set_active_connection(own.id)
    assert bench.worker.active_context_window() == 8192, "before the server was asked"
    for reported, counts in ((16384, 8192), (4096, 4096)):
        bench.server.pages["/v1/models"] = {"data": [{"id": "m", "max_model_len": reported}]}
        bench.ask()
        assert bench.worker.active_context_window() == counts
    bench.worker.context_window = 2048
    assert bench.worker.active_context_window() == 2048, "the Context limit stays the most there is"


def test_another_server_at_the_address_is_noticed(bench) -> None:
    own = _own(bench.server, model="m")
    bench.server.pages["/v1/models"] = LLAMA
    bench.worker.set_active_connection(own.id)
    bench.ask()
    assert bench.worker.connection.server_type == "llamacpp" and "cache_prompt" in bench.server.requests[-1].body
    bench.server.pages["/v1/models"] = VLLM
    bench.ask()
    assert bench.worker.connection.server_type == ConnectionStore().typed(own).server_type == "vllm"
    assert "cache_prompt" not in bench.server.requests[-1].body, "in the same turn"


def test_a_model_named_by_its_file_decides_the_layout(bench) -> None:
    bench.server.pages["/v1/models"] = LLAMA
    bench.worker.set_active_connection(_own(bench.server).id)
    bench.ask()
    assert [m["role"] for m in bench.server.requests[-1].body["messages"]] == ["user"], "this Mistral takes no system message"
    assert bench.worker._external_model_name() == "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf" and "model" not in bench.server.requests[-1].body


def test_stop_while_the_window_is_asked_for(bench, monkeypatch) -> None:
    monkeypatch.setattr("core.inference.discovery._WINDOW_TIMEOUTS", (5.0, 5.0))
    asked = threading.Event()
    bench.server.pages["/v1/models"] = lambda h, _b: (asked.set(), h.pause(5), h.send_json(200, VLLM))
    bench.worker.set_active_connection(_own(bench.server, server_type="vllm", model="m").id)
    threading.Thread(target=lambda: (asked.wait(5), bench.worker.cancel_generation()), daemon=True).start()
    turn = bench.ask()
    assert asked.is_set() and turn.seconds < 2 and bench.server.requests == [] and not turn.notices
