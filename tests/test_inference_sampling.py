"""Which sampling a server gets, and a reply that fits in its window (external inference plan, C10b; CD20, CD21, CD46)."""
from __future__ import annotations

import re

import pytest
from PyQt6.QtWidgets import QApplication, QFormLayout, QLabel, QWidget

from core import app_settings
from core.inference.capabilities import follows_model_defaults
from core.inference.connections import LMSTUDIO_ID, SAMPLING_MODES, ConnectionStore, InferenceConnection
from core.inference.errors import from_end
from core.inference.request_builder import chat_request
from core.llm_execution_contract import PrimaryEngineTask
from core.retrieval_budget import message_tokens
from core.settings_store import get_settings_store
from tests.external_engine_bench import ExternalBench
from tests.fixtures.fake_inference_server import FakeInferenceServer, completion, finish, reasoning, stream, text
from ui.views.settings.external_model_row import SamplingNotice
from ui.views.settings.widgets import add_settings_full_width_row

HERE, LAN, FAR = "http://127.0.0.1:9/v1", "http://192.168.1.7:8000/v1", "https://models.example.com/v1"
WANTED = {"temperature": 0.8, "top_p": 0.95, "repeat_penalty": 1.1, "presence_penalty": 0.0, "top_k": 40, "min_p": 0.05}
LLAMA_CPP, VLLM, STRICT = set(WANTED), set(WANTED) - {"repeat_penalty"}, {"temperature", "top_p", "presence_penalty"}
QUESTION = [{"role": "system", "content": "s" * 400}, {"role": "user", "content": "u" * 400}]
JOB = {"task": PrimaryEngineTask.memory_extraction, "system": "s", "user": "u"}


@pytest.fixture(autouse=True)
def _settings(_qube_app):
    yield
    for name in (app_settings.KEY_INFERENCE_CONNECTIONS, app_settings.KEY_INFERENCE_ACTIVE_CONNECTION_ID, app_settings.KEY_ENGINE_MODE):
        get_settings_store().remove(name)


def _request(server_type: str, url: str = HERE, *, mode: str = "auto", window: int | None = None, max_tokens: int = 4096, **options) -> dict:
    to = InferenceConnection("x", "X", server_type, url, "m", mode)
    return chat_request(to, QUESTION, **{"max_tokens": max_tokens, "sampling": WANTED, "window": window, "stream": True, **options})


# ---------------------------------------------------------------- sampling


@pytest.mark.parametrize(("server_type", "accepted"), [
    ("lmstudio", LLAMA_CPP), ("llamacpp", LLAMA_CPP), ("ollama", LLAMA_CPP), ("vllm", VLLM), ("openai", STRICT), ("auto", STRICT), ("another", STRICT),
])
def test_what_each_server_gets(server_type, accepted) -> None:
    def sampling(url: str, mode: str, **options) -> dict:
        body = _request(server_type, url, mode=mode, **options)
        assert body["messages"] == QUESTION and (body["max_tokens"], body["stream"], body["model"]) == (4096, True, "m")
        return {k: v for k, v in body.items() if k not in ("messages", "max_tokens", "stream", "model", "cache_prompt")}

    ours = {k: WANTED[k] for k in accepted}
    for url in (HERE, LAN, FAR):
        assert sampling(url, "qube_settings") == ours and sampling(url, "model_defaults") == {}
        assert sampling(url, "auto") == (ours if url == HERE else {}), "the model's own, but for this computer"
        for mode in SAMPLING_MODES:
            assert sampling(url, mode, sampling={"temperature": 0.1}, job=True) == {"temperature": 0.1}, "a job's own temperature"


def test_no_server_gets_a_repetition_penalty() -> None:
    for server_type in ("lmstudio", "llamacpp", "ollama", "vllm", "openai"):
        assert "repetition_penalty" not in _request(server_type, mode="qube_settings")


def test_the_order_of_the_fields_stays() -> None:
    assert list(_request("lmstudio")) == ["messages", "temperature", "max_tokens", "stream", "top_p", "repeat_penalty", "presence_penalty", "top_k",
                                          "min_p", "cache_prompt", "model"]


# ---------------------------------------------------------------- a reply that fits


@pytest.mark.parametrize(("window", "wanted", "sent"), [
    (None, 100_000, 100_000), (4096, 4096, "room"), (8192, 8192, "room"), (16384, 16384, "room"), (16384, 4096, 4096), (4096, 1000, 1000),
    (300, 4096, 256), (300, 100, 100),
])
def test_prompt_and_reply_share_the_window(window, wanted, sent) -> None:
    prompt = sum(message_tokens(m) for m in QUESTION)
    for job in (False, True):
        got = _request("vllm", window=window, max_tokens=wanted, job=job)["max_tokens"]
        assert got == (window - prompt - 64 if sent == "room" else sent)


@pytest.fixture(scope="module")
def _bench(_qube_app, tmp_path_factory):
    with FakeInferenceServer() as server:
        yield ExternalBench(server, tmp_path_factory.mktemp("sampling"))


@pytest.fixture
def bench(_bench):
    _bench.reset()
    worker = _bench.worker
    worker.context_window, worker.output_token_limit, worker.output_token_limit_enabled = 32_000, 4096, True
    worker._server_window = worker._server_model = None
    yield _bench
    worker.output_token_limit = 4096
    _bench.connect("lmstudio", "", LMSTUDIO_ID)


def _own(bench, window: int, **values) -> None:
    bench.server.pages["/v1/models"] = {"data": [{"id": "m", "max_model_len": window}]}
    own = ConnectionStore().add(bench.server.base_url, label="My server", **{"server_type": "vllm", "model": "m", **values})
    bench.worker.set_active_connection(own.id)


def _fits(request, window: int) -> bool:
    return sum(message_tokens(m) for m in request.body["messages"]) + request.body["max_tokens"] <= window


@pytest.mark.parametrize("window", [4096, 8192, 16384])
def test_a_turn_and_a_job_fit_in_the_servers_window(bench, window) -> None:
    _own(bench, window)
    bench.worker.output_token_limit_enabled = False
    session = bench.ask().session
    bench.ask("Tell me more. " * 100, session)
    bench.server.reply = completion("Fine.")
    bench.worker.generate(**{**JOB, "user": "u" * 8000}, max_tokens=30_000)
    bench.server.reply = stream(text("Fine."), finish())
    bench.worker.generate_with_progress(**{**JOB, "user": "u" * 8000}, max_tokens=30_000)
    sent = bench.server.requests
    assert len(sent) == 4 and all(_fits(r, window) and r.body["max_tokens"] > 1000 for r in sent)


def test_the_window_the_user_gives_counts_too(bench) -> None:
    _own(bench, 16384, context_tokens=4096)
    bench.worker.output_token_limit = 8192
    bench.ask()
    assert _fits(bench.server.requests[-1], 4096)


def test_an_unknown_window_changes_nothing(bench) -> None:
    bench.worker.output_token_limit_enabled = False
    bench.ask()
    assert bench.server.requests[-1].body["max_tokens"] == 32_000 - 512


def test_a_turn_with_the_models_own_sampling(bench) -> None:
    _own(bench, 16384, sampling_mode="model_defaults")
    bench.ask()
    bench.server.reply = completion("Fine.")
    bench.worker.generate(**JOB)
    chat, job = (r.body for r in bench.server.requests)
    assert set(chat) == {"messages", "max_tokens", "stream", "stream_options", "model"} and set(job) == {"messages", "temperature", "max_tokens", "stream", "model"}
    assert bench.worker.routing_debug_buffer.latest().trace["inference"]["sampling_mode"] == "model_defaults"


# ---------------------------------------------------------------- a reply that was all thinking


THOUGHT = stream(reasoning("Hm."), finish("length"))


def _advice(bench, session: str | None = None) -> str:
    bench.server.reply = THOUGHT
    return bench.ask(session=session).notices[-1]["message"].partition("gave no answer. ")[2]


def test_the_advice_names_what_limited_the_reply(bench, monkeypatch) -> None:
    raise_it, new_chat = "Try again, or raise Max reply tokens in Settings", "Qube keeps replies shorter in a chat like this one."
    window = "The context window had no room for more. Give the model a larger one in My server, check Context limit"
    _own(bench, 16384)
    assert _advice(bench).startswith(raise_it) and bench.server.requests[-1].body["max_tokens"] == 4096
    bench.worker.output_token_limit = 20_000
    assert _advice(bench).startswith(window), "the server's window"
    bench.worker.output_token_limit, bench.worker.context_window = 4096, 2048
    assert _advice(bench).startswith(window) and bench.server.requests[-1].body["max_tokens"] <= 1536, "the Context limit (CV51)"
    bench.worker.context_window, bench.worker.output_token_limit_enabled = 32_000, False
    _own(bench, 40_000)
    assert _advice(bench).startswith(window), "no limit but the window"
    bench.worker.output_token_limit_enabled = True
    real = bench.worker._generation_params_from_turn_context
    monkeypatch.setattr(bench.worker, "_generation_params_from_turn_context", lambda *a, **k: {**real(*a, **k), "max_tokens": 1536})
    assert _advice(bench).startswith(new_chat) and bench.server.requests[-1].body["max_tokens"] == 1536 + 4096, "with room to think"


def test_each_advice_is_whole() -> None:
    at = InferenceConnection("x", "My {server}", "vllm", FAR, "m")
    said = {b: from_end(at, text="", reasoned=True, finish="length", bound=b).message for b in ("setting", "chat", "window")}
    assert len(set(said.values())) == 3 and all(m.startswith("m spent the whole reply on thinking and gave no answer. ") and m.endswith(".") for m in said.values())
    assert "My {server}" in said["window"] and not re.search(r"\{(?!server)", "".join(said.values()))


# ---------------------------------------------------------------- the page


def test_the_page_says_when_its_sampling_does_nothing(_qube_app) -> None:
    def page() -> tuple[QWidget, SamplingNotice]:
        host = QWidget()
        form = QFormLayout(host)
        form.addRow("Temperature", QLabel("0.8"))
        notice = SamplingNotice()
        add_settings_full_width_row(form, notice)
        form.addRow("Context limit", QLabel("32000"))
        return host, notice

    def shown(engine: str, **values) -> str:
        app_settings.set_engine_mode(engine)
        ConnectionStore().set_active(ConnectionStore().add(FAR, label="Company", **values).id if values else LMSTUDIO_ID)
        notice.sync()
        return "" if notice.isHidden() else notice.text()

    host, notice = page()
    assert not notice.isVisible() and notice.isHidden()
    assert shown("external", server_type="openai").startswith("Company uses the model's own settings for how it writes. Temperature and")
    assert shown("external", server_type="openai", sampling_mode="qube_settings") == shown("external") == shown("internal", server_type="openai") == ""
    QApplication.processEvents()
    plain = QWidget()
    form = QFormLayout(plain)
    form.addRow("Temperature", QLabel("0.8"))
    form.addRow("Context limit", QLabel("32000"))
    assert host.sizeHint().height() == plain.sizeHint().height(), "no gap while it is hidden"


def test_who_follows_the_model() -> None:
    def follows(url: str, mode: str) -> bool:
        return follows_model_defaults(InferenceConnection("x", "X", "vllm", url, "m", mode))

    assert [follows(url, "auto") for url in (HERE, LAN, FAR)] == [False, True, True]
    assert follows(HERE, "model_defaults") and not follows(FAR, "qube_settings")
