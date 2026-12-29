"""The order of the messages in an external request (external inference plan, C5b; CV17, CD19)."""
from __future__ import annotations

import copy
import itertools

import pytest

from core.inference.request_builder import normalize_roles
from core.llm_execution_contract import PrimaryEngineTask
from core.prompt_blocks import PromptBlocks
from core.prompt_renderers import render_messages
from tests.external_engine_bench import ExternalBench
from tests.fixtures.fake_inference_server import FakeInferenceServer, _alternates, error, finish, stream, text

LAYOUTS = ("system_ok", "short_system", "flatten_user")


def _chat(*turns: str) -> list[dict[str, str]]:
    """``"u:Hi"`` is the user's, ``a:`` a reply, ``s:`` the system's."""
    roles = {"u": "user", "a": "assistant", "s": "system"}
    return [{"role": roles[t[0]], "content": t[2:]} for t in turns]


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (["s:Rules", "u:One"], ["s:Rules", "u:One"]),
        (["s:Rules", "u:One", "a:1", "u:Two\nlines"], ["s:Rules", "u:One", "a:1", "u:Two\nlines"]),
        (["s:Rules", "u:One", "u:Two"], ["s:Rules", "u:One\n\nTwo"]),
        (["u:One", "a:1", "u:Two", "u:Three", "u:Four"], ["u:One", "a:1", "u:Two\n\nThree\n\nFour"]),
        (["s:Rules", "a:0", "a:00", "u:One"], ["s:Rules", "u:One"]),
        (["a:0", "u:One", "a:1", "a:2", "u:Two"], ["u:One", "a:1\n\n2", "u:Two"]),
        (["s: ", "u:One", "a:", "u:Two"], ["u:One\n\nTwo"]),
        (["s:Rules", "u:"], ["s:Rules", "u:"]),
        (["s:Rules", "u:One", "s:Note", "u:Two"], ["s:Rules", "u:One\n\nNote\n\nTwo"]),
        (["u:One", "u:One"], ["u:One"]),
        (["u:One", "u:One", "u:One"], ["u:One"]),
        (["u:One", "u:SOURCES\n[1] Text\n\nUSER QUERY:\nOne"], ["u:SOURCES\n[1] Text\n\nUSER QUERY:\nOne"]),
        (["u:Hi", "u:Say Hi"], ["u:Hi\n\nSay Hi"]),
        ([], []),
    ],
)
def test_the_order(before, after) -> None:
    messages = _chat(*before)
    given = copy.deepcopy(messages)
    assert normalize_roles(messages) == _chat(*after) and messages == given


def test_any_chat_becomes_a_valid_one_and_a_valid_one_stays() -> None:
    for length in range(1, 7):
        for kinds in itertools.product(("u:", "a:", "a:x", "u:x", "s:x"), repeat=length - 1):
            messages = _chat(*(f"{kind}{i}" if kind[2:] else kind for i, kind in enumerate(kinds)), "u:Now?")
            result = normalize_roles(messages)
            assert _alternates(result) and result[-1]["content"].endswith("Now?"), messages
            if _alternates(messages) and all(m["content"] for m in messages):
                assert result == messages
            assert normalize_roles(result) == result


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize(
    "extras",
    [
        {},
        {"user_instructions": "Answer in French."},
        {"requested_approach": "## Approach\nCompare two options."},
        {"retrieval_context": "[1] Tomatoes like sun.", "retrieval_wrapper_mode": "grounded", "retrieval_source_count": 1},
        {"retrieval_context": "A chat about soil.", "composer_conversation_ref": True, "retrieval_wrapper_mode": "grounded"},
        {"user_instructions": "Answer in French.", "requested_approach": "## Approach\nCompare.", "retrieval_context": "[1] Sun.",
         "retrieval_wrapper_mode": "grounded", "retrieval_source_count": 1},
    ],
    ids=["plain", "instructions", "a skill", "sources", "an earlier chat", "all of them"],
)
def test_the_current_question_stays_last_in_every_layout(layout, extras) -> None:
    """Whatever Qube puts around the current question stays around it, and not around the one that failed."""

    def messages(*turns: str) -> list[dict[str, str]]:
        return render_messages(PromptBlocks(persona="You are Qube.", conversation_history=_chat(*turns), **extras), layout)

    whole = messages("u:One?", "a:Yes.", "u:And in\nwinter?")
    assert normalize_roles(whole) == whole
    result = normalize_roles(messages("u:One?", "a:Yes.", "u:It failed?", "u:And in\nwinter?"))
    assert _alternates(result) and result[:-1] == whole[:-1]
    assert result[-1]["content"] == f"It failed?\n\n{whole[-1]['content']}"


# ---------------------------------------------------------------- whole turns


@pytest.fixture(scope="module")
def _bench(_qube_app, tmp_path_factory):
    with FakeInferenceServer() as server:
        yield ExternalBench(server, tmp_path_factory.mktemp("roles"))


@pytest.fixture
def bench(_bench):
    _bench.reset()
    _bench.server.strict_alternation = True
    return _bench


@pytest.mark.parametrize("failures", [1, 2, 3])
def test_the_chat_goes_on_after_failures(bench, failures) -> None:
    first = bench.ask("One?")
    questions = [f"And what about {i}?" for i in range(failures)]
    for question in questions:
        bench.server.replies.append(error(500))
        assert bench.ask(question, first.session).saved_reply is None
    assert bench.ask("Now?", first.session).explained == ""
    *_before, last = bench.server.requests[-1].body["messages"]
    assert last["content"].endswith("Now?") and all(q in last["content"] for q in questions)
    assert bench.ask("And then?", first.session).explained == "", "the failed ones are still in the chat"
    saved = [t for role, t in bench.ask("Last?", first.session).saved if role == "user"]
    assert saved == ["One?", *questions, "Now?", "And then?", "Last?"], "the saved chat is as it was"


@pytest.mark.parametrize(("then", "both"), [("What is a rocket booster?", False), ("And in winter?", True), ("Please answer it in German.", True)])
def test_a_question_without_an_answer_goes_along_only_when_it_is_needed(bench, then, both) -> None:
    bench.server.replies.append(error(500))
    first = bench.ask("What is Qube?")
    assert bench.ask(then, first.session).explained == ""
    sent = str(bench.server.requests[-1].body["messages"][-1])
    assert ("What is Qube?" in sent) is both and then in sent


def test_the_first_question_failed_and_is_sent_again(bench) -> None:
    bench.server.replies.append(error(500))
    first = bench.ask("One?")
    assert bench.ask("One?", first.session).explained == ""
    assert str(bench.server.requests[-1].body["messages"]).count("One?") == 1


def test_a_stop_before_the_first_word(bench) -> None:
    bench.server.replies.append(stream(text("Late"), finish(), first_token_after=1))
    first = bench.ask("One?", stop_after=0.1)
    assert bench.ask("Two?", first.session).explained == ""


def test_half_a_reply_keeps_the_turns(bench) -> None:
    bench.server.replies.append(stream(text("Half"), end="dropped"))
    first = bench.ask("One?")
    bench.ask("Two?", first.session)
    assert [m["content"] for m in bench.server.requests[-1].body["messages"]][-3:] == ["One?", "Half", "Two?"]


def test_a_helper_job_without_a_system_text(bench) -> None:
    for call in (bench.worker.generate, bench.worker.generate_with_progress):
        call(task=PrimaryEngineTask.memory_extraction, system="", user="Q")
        assert bench.server.requests[-1].body["messages"] == [{"role": "user", "content": "Q"}]
