"""An external turn is shaped for the external model, not for the one picked for the built-in engine (external inference
plan, C6 to C6c; §5.11, CV7, CV38, CV48, CV52)."""
from __future__ import annotations

import pytest

import workers.llm_worker as llm_worker
from core.inference.connections import LMSTUDIO_ID, OLLAMA_ID
from core.llm_execution_contract import PrimaryEngineTask
from core.user_instructions.prompt import resolve_turn_instructions
from core.user_instructions.store import InstructionStore
from tests.external_engine_bench import ExternalBench
from tests.fixtures.fake_inference_server import FakeInferenceServer, completion, error, finish, stream, text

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


@pytest.fixture
def french(monkeypatch, tmp_path) -> None:
    store = InstructionStore(tmp_path / "instruction_profiles.json")
    store.set_active(store.create_profile("French", STANDING).id)
    monkeypatch.setattr(llm_worker, "resolve_turn_instructions", lambda **kw: resolve_turn_instructions(store=store, **kw))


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
def test_where_the_user_s_instructions_go(bench, french, model, in_system) -> None:
    """gpt-oss follows a contradicting message less often when they stand before the question (UD53)."""
    bench.connect(model=model)
    messages, _layout = _ask(bench)
    assert (STANDING in messages[0]["content"]) == in_system and (STANDING in messages[-1]["content"]) != in_system


@pytest.mark.parametrize(("model", "name"), [("some-model", "The server: some-model"), ("", "The server: its loaded model")])
def test_the_trace_names_the_server_and_the_model(bench, model, name) -> None:
    bench.connect(model=model)
    assert bench.worker._truth_diff_context()["model_name"] == name


# ---------------------------------------------------------------- LM Studio's "Loaded model" (C6b, CD41)


def _loads(bench, *rows: tuple[str, str, bool]) -> None:
    """LM Studio's list, with "Loaded model" chosen in Qube."""
    bench.connect("lmstudio", "", LMSTUDIO_ID)
    bench.server.pages["/api/v0/models"] = {"data": [
        {"id": name, "type": kind, "state": "loaded" if loaded else "not-loaded"} | ({"loaded_context_length": 32_000} if loaded else {})
        for name, kind, loaded in rows
    ]}


@pytest.mark.parametrize(
    ("rows", "layout"),
    [
        ([("mistral-7b-instruct-v0.3", "llm", True), ("llama-3.2-3b-instruct", "llm", False)], "flatten_user"),
        ([("vicuna-13b", "vlm", True), ("nomic-embed", "embeddings", True)], "flatten_user"),
        ([("llama-3.2-3b-instruct", "llm", True), ("mistral-7b-instruct-v0.3", "llm", False)], "system_ok"),
        ([("mistral-7b-instruct-v0.3", "llm", True), ("vicuna-13b", "llm", True)], "system_ok"),
        ([("mistral-7b-instruct-v0.3", "llm", False)], "system_ok"),
        ([], "system_ok"),
    ],
    ids=["one", "one beside an embedding model", "a standard one", "two", "none loaded", "none"],
)
def test_the_loaded_model_decides_when_there_is_one(bench, rows, layout) -> None:
    _loads(bench, *rows)
    messages, (used, _source) = _ask(bench)
    assert used == layout and (messages[0]["role"] == "system") == (layout == "system_ok")
    assert "model" not in bench.server.requests[-1].body, "the name isn't sent"
    assert len(bench.server.page_requests) == 2, "one look a turn, as before"


def test_a_loaded_gpt_oss_keeps_the_instructions_in_the_system_message(bench, french) -> None:
    _loads(bench, ("openai/gpt-oss-20b", "llm", True))
    messages, _layout = _ask(bench)
    assert STANDING in messages[0]["content"] and STANDING not in messages[-1]["content"]
    assert bench.worker._truth_diff_context()["model_name"] == "The server: openai/gpt-oss-20b"


def test_a_chosen_model_comes_before_the_loaded_one(bench) -> None:
    _loads(bench, ("mistral-7b-instruct-v0.3", "llm", True))
    bench.connect("lmstudio", "llama-3.2-3b-instruct", LMSTUDIO_ID)
    assert _ask(bench)[1] == ("system_ok", "default")


def test_the_loaded_model_is_forgotten_with_its_server_or_its_answer(bench) -> None:
    _loads(bench, ("mistral-7b-instruct-v0.3", "llm", True))
    assert _ask(bench)[1][0] == "flatten_user"
    bench.server.pages["/api/v0/models"] = error(500)
    assert _ask(bench)[1][0] == "system_ok"
    _loads(bench, ("mistral-7b-instruct-v0.3", "llm", True))
    assert _ask(bench)[1][0] == "flatten_user"
    bench.connect("llamacpp", "")
    assert bench.worker._resolve_turn_prompt_layout().layout == "system_ok"


@pytest.mark.parametrize("name", [None, 5, ["a"]])
def test_a_strange_name_is_none(bench, name) -> None:
    _loads(bench, (name, "llm", True))
    assert _ask(bench)[1] == ("system_ok", "default")


def test_the_internal_engine_keeps_its_own(bench, monkeypatch) -> None:
    _internal(monkeypatch, INTERNAL_MODELS[0])
    monkeypatch.setattr(bench.worker, "engine_mode", "internal")
    bench.connect(model="llama-3.2-3b-instruct")
    assert bench.worker._resolve_turn_prompt_layout().layout == "flatten_user"
    assert bench.worker._truth_diff_context()["model_name"] == INTERNAL_MODELS[0]


# ---------------------------------------------------------------- helper jobs (C6c, CV52)

STANDARD = [{"role": "system", "content": "Rules"}, {"role": "user", "content": "Text"}]
FOLDED = [{"role": "user", "content": "Rules\n\nText"}]


def _memory_job(bench) -> str:
    bench.server.reply = completion("Fine.")
    return bench.worker.generate(task=PrimaryEngineTask.memory_extraction, system="Rules", user="Text")


def _report_job(bench) -> str:
    bench.server.reply = stream(text("Fine."), finish())
    return bench.worker.generate_with_progress(task=PrimaryEngineTask.deep_research_synthesis, system="Rules", user="Text").text


both_jobs = pytest.mark.parametrize("job", [_memory_job, _report_job], ids=["memory", "report"])


@both_jobs
@pytest.mark.parametrize(("model", "messages"), [("mistral-7b-instruct-v0.3", FOLDED), ("tinyllama-1.1b-chat", STANDARD), ("llama-3.2-3b-instruct", STANDARD)])
def test_a_helper_job_follows_the_chosen_model(bench, monkeypatch, job, model, messages) -> None:
    _internal(monkeypatch, INTERNAL_MODELS[0])
    bench.connect("lmstudio", model, LMSTUDIO_ID)
    assert job(bench) == "Fine."
    assert bench.server.requests[-1].body["messages"] == messages and bench.server.page_requests == []


@both_jobs
@pytest.mark.parametrize(("name", "loaded", "messages"), [("mistral-7b-instruct-v0.3", True, FOLDED), ("llama-3.2-3b-instruct", True, STANDARD),
                                                          ("mistral-7b-instruct-v0.3", False, STANDARD)])
def test_a_helper_job_follows_the_loaded_model(bench, job, name, loaded, messages) -> None:
    """Before any chat turn too: deep research can be the first thing a user does."""
    _loads(bench, (name, "llm", loaded))
    assert job(bench) == "Fine."
    body = bench.server.requests[-1].body
    assert body["messages"] == messages and "model" not in body


@both_jobs
def test_a_helper_job_after_the_loaded_model_changed(bench, job) -> None:
    _loads(bench, ("llama-3.2-3b-instruct", "llm", True))
    bench.ask()
    told = bench.worker._server_model, bench.worker._server_window
    _loads(bench, ("mistral-7b-instruct-v0.3", "llm", True))
    bench.worker.connection = told[0][0]
    assert job(bench) == "Fine." and bench.server.requests[-1].body["messages"] == FOLDED
    assert (bench.worker._server_model, bench.worker._server_window) == told, "a chat turn may be using them"


@both_jobs
def test_a_helper_job_when_the_server_does_not_tell(bench, job) -> None:
    _loads(bench)
    bench.server.pages["/api/v0/models"] = error(500)
    assert job(bench) == "Fine." and bench.server.requests[-1].body["messages"] == STANDARD
