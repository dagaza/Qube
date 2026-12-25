"""An external turn is shaped for the external model, not for the one picked for the built-in engine (external inference
plan, C6; §5.11, CV7, CV38)."""
from __future__ import annotations

import pytest

import workers.llm_worker as llm_worker
from core.inference.connections import OLLAMA_ID
from core.user_instructions.prompt import resolve_turn_instructions
from core.user_instructions.store import InstructionStore
from tests.external_engine_bench import ExternalBench
from tests.fixtures.fake_inference_server import FakeInferenceServer

INTERNAL_MODELS = ["Mistral-7B-Instruct-v0.3-Q4_K_M.gguf", "gemma-3-4b-it-Q4_K_M.gguf", "tinyllama-1.1b-chat.gguf", ""]
STANDING = "Answer in French."


@pytest.fixture(scope="module")
def _bench(_qube_app, tmp_path_factory):
    with FakeInferenceServer() as server:
        yield ExternalBench(server, tmp_path_factory.mktemp("layout"))


@pytest.fixture
def bench(_bench):
    _bench.reset()
    return _bench


def _internal(monkeypatch, name: str, override: str = "auto") -> None:
    monkeypatch.setattr(llm_worker, "get_internal_model_path", lambda: f"models/{name}" if name else "")
    monkeypatch.setattr(llm_worker, "get_internal_prompt_layout_override", lambda: override)


def _ask(bench) -> tuple[list[dict], tuple[str, str]]:
    """The messages of a second question, and their layout with where it comes from."""
    first = bench.ask()
    assert bench.ask("And in winter?", first.session).explained == ""
    resolved = bench.worker._resolve_turn_prompt_layout()
    return bench.server.requests[-1].body["messages"], (resolved.layout, resolved.source)


@pytest.mark.parametrize("override", ["auto", "flatten_user"])
@pytest.mark.parametrize("internal", INTERNAL_MODELS)
@pytest.mark.parametrize("model", ["llama-3.2-3b-instruct", ""], ids=["a chosen model", "the loaded model"])
def test_the_internal_model_has_no_say(bench, monkeypatch, model, internal, override) -> None:
    _internal(monkeypatch, internal, override)
    bench.connect(model=model)
    messages, layout = _ask(bench)
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert layout == ("system_ok", "default")


@pytest.mark.parametrize(("model", "layout", "system"), [("vicuna:13b", "flatten_user", False), ("mistral:7b-instruct", "flatten_user", False),
                                                          ("mistral:7b", "system_ok", True)])
def test_the_external_model_s_name_decides(bench, monkeypatch, model, layout, system) -> None:
    _internal(monkeypatch, "llama-3.2-3b-instruct.gguf")
    bench.connect("ollama", model, OLLAMA_ID)
    bench.server.pages["/api/ps"] = {"models": [{"name": model, "context_length": 32_000}]}
    messages, (used, _source) = _ask(bench)
    assert used == layout and (messages[0]["role"] == "system") == system


@pytest.mark.parametrize(
    ("model", "in_system"),
    [("openai/gpt-oss-20b", True), ("gpt-oss:20b", True), ("llama-3.2-3b-instruct", False), ("", False)],
)
def test_where_the_user_s_instructions_go(bench, monkeypatch, tmp_path, model, in_system) -> None:
    """gpt-oss follows a contradicting message less often when they stand before the question (UD53)."""
    store = InstructionStore(tmp_path / "instruction_profiles.json")
    store.set_active(store.create_profile("French", STANDING).id)
    monkeypatch.setattr(llm_worker, "resolve_turn_instructions", lambda **kw: resolve_turn_instructions(store=store, **kw))
    bench.connect(model=model)
    messages, _layout = _ask(bench)
    assert (STANDING in messages[0]["content"]) == in_system and (STANDING in messages[-1]["content"]) != in_system


@pytest.mark.parametrize(("model", "name"), [("some-model", "The server: some-model"), ("", "The server: its loaded model")])
def test_the_trace_names_the_server_and_the_model(bench, model, name) -> None:
    bench.connect(model=model)
    assert bench.worker._truth_diff_context()["model_name"] == name


def test_the_internal_engine_keeps_its_own(bench, monkeypatch) -> None:
    _internal(monkeypatch, INTERNAL_MODELS[0])
    monkeypatch.setattr(bench.worker, "engine_mode", "internal")
    bench.connect(model="llama-3.2-3b-instruct")
    assert bench.worker._resolve_turn_prompt_layout().layout == "flatten_user"
    assert bench.worker._truth_diff_context()["model_name"] == INTERNAL_MODELS[0]
