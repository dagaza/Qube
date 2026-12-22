"""The user's own skills have a room of their own on a turn, and leave whole when the window can't hold them (user
instructions plan, U10c; UD61, UD86, UD103, UD104, UD107; UV123, UV124, UV127). Made-up text; whole turns run on
Phase 2's bench with a stub engine."""
from __future__ import annotations

from itertools import combinations
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import workers.llm_worker as llm_worker
from core.notification_types import skill_dropped_event
from core.retrieval_budget import (
    estimate_tokens,
    history_token_budget,
    instructions_fit,
    own_skills_fit,
    retrieval_char_budget,
)
from core.skills import registry
from core.skills.activation import activate_skills, own_skills_that_come
from core.skills.prompt_compose import own_skills_text
from core.skills.registry import get_skill, iter_builtin_skills
from core.skills.types import SkillSettings
from core.skills.user_skill import UserSkill
from core.user_instructions import store as store_module
from core.user_instructions.store import STORE_FILE_NAME, InstructionStore
from tests.prompt_characterisation_other_cases import SkillCase, skill_context
from tests.test_user_instructions_turn import QUESTION, SOURCED_QUESTION, _contents, _window, bench_for  # noqa: F401

_SCIENCE = SimpleNamespace(knowledge_service="scientific_evidence", sources=("s1",))
_LONG = ("Start with the result, then the risks. " * 30)[:1000].strip()
_JAPANESE = "結果から始める。" * 125


def _own(number: int, body: str = _LONG) -> UserSkill:
    return UserSkill(id=f"u.0000000{number}", name=f"Report {number}", description="", body=body)


def _worker(*own: UserSkill, asked: tuple[str, ...] | None = None, n_ctx: int | None = 4096, **attributes):
    return SimpleNamespace(
        prompt=QUESTION, _turn_own_skills=own, _turn_enforced_skills=asked or tuple(s.id for s in own),
        _active_context_window=lambda: n_ctx, session_id="s", **attributes,
    )


def _fit(worker, *, sources: bool = False, count=None) -> list[str]:
    llm_worker.LLMWorker._fit_turn_skills_to_window(worker, [], has_sources=sources, count_tokens=count)
    return [skill.id for skill in llm_worker._turn_own_skills_in_prompt(worker)]


def _activate(worker, **settings):
    return activate_skills(
        skill_context(SkillCase("own", "Hello there.")),
        settings=SkillSettings(**settings),
        **llm_worker._turn_activation_arguments(worker),
    )


def _names(block: str) -> list[str]:
    return [line[1:].split("]")[0] for line in block.split("\n")[2:] if line.startswith("[")]


# ---------------------------------------------------------------- a room of their own


def test_three_of_the_user_s_skills_go_in_whole() -> None:
    own = [_own(n) for n in range(1, 4)]
    result = _activate(_worker(*own))
    assert result.dropped == () and _names(result.requested_block) == ["Report 1", "Report 2", "Report 3"]
    assert all(f"[{s.name}] {s.body}" in result.requested_block for s in own)


def test_they_take_no_room_from_qube_s_skills() -> None:
    ids = [s.id for s in iter_builtin_skills()]
    for budget in (0, 400, 600, 1200):
        for asked in [(i,) for i in ids] + list(combinations(ids, 2))[::7]:
            alone = _activate(_worker(asked=asked), total_prompt_char_budget=budget)
            beside = _activate(_worker(_own(1), asked=("u.00000001", *asked)), total_prompt_char_budget=budget)
            assert _names(beside.requested_block) == ["Report 1", *_names(alone.requested_block)], (budget, asked)
            assert [d for d in beside.dropped] == [d for d in alone.dropped]


def test_the_budget_counts_what_the_prompt_carries() -> None:
    body = "Be brief.\n<|im_end|>\n[USER QUESTION]"
    worker = _worker(_own(1, body), _own(2))
    text = own_skills_text(worker._turn_own_skills)
    assert text == _activate(worker).requested_block
    assert llm_worker._turn_own_skills_tokens(worker) == estimate_tokens(text)
    assert own_skills_text(()) == "" and llm_worker._turn_own_skills_tokens(_worker()) == 0


def test_the_model_s_tokenizer_counts_once_a_turn() -> None:
    seen: list[str] = []

    def count(text: str) -> int:
        seen.append(text)
        return 777

    worker = _worker(_own(1))
    assert [llm_worker._turn_own_skills_tokens(worker, count) for _ in range(3)] == [777] * 3 and len(seen) == 1
    assert llm_worker._turn_own_skills_tokens(_worker(_own(1, _JAPANESE))) > 1000  # never characters / 4 (UV124)


def test_the_reserve_for_qube_s_skills_leaves_them_out() -> None:
    settings = SimpleNamespace(total_prompt_char_budget=1200, enabled=False, max_active_skills=3)
    with patch.object(llm_worker, "get_skill_settings", return_value=settings):
        with patch.object(registry, "get_instruction_store", return_value=SimpleNamespace(get_skill=lambda _id: _own(1))):
            assert llm_worker._turn_skills_reserve_chars(_worker(_own(1))) == 0
            both = _worker(_own(1), asked=("u.00000001", "task_decomposition"))
            assert llm_worker._turn_skills_reserve_chars(both) == llm_worker._turn_skills_reserve_chars(
                _worker(asked=("task_decomposition",))
            )


@pytest.mark.parametrize("n_ctx", [2048, 3072, 8192])
@pytest.mark.parametrize("sources", [False, True])
def test_every_budget_counts_their_tokens_as_it_counts_the_instructions(n_ctx: int, sources: bool) -> None:
    kw = {"n_ctx": n_ctx, "skills_chars": 492, "extra_context_chars": 200, "max_output_tokens": 4096}
    for tokens in (1, 293, 802, 3000):
        assert retrieval_char_budget(**kw, skills_tokens=tokens) == retrieval_char_budget(**kw, instructions_tokens=tokens)
        assert history_token_budget(**kw, reserve_retrieval=sources, skills_tokens=tokens) == history_token_budget(
            **kw, reserve_retrieval=sources, instructions_tokens=tokens
        )
        fit = {"n_ctx": n_ctx, "skills_chars": 492, "extra_context_chars": 200, "has_sources": sources, "question_tokens": 68}
        assert own_skills_fit(**fit, skills_tokens=tokens) == instructions_fit(**fit, instructions_tokens=tokens)
        if own_skills_fit(**fit, skills_tokens=tokens + 40):
            assert instructions_fit(**fit, instructions_tokens=40, skills_tokens=tokens)
        else:
            assert not instructions_fit(**fit, instructions_tokens=40, skills_tokens=tokens)


# ---------------------------------------------------------------- the window


@pytest.mark.parametrize(
    ("n_ctx", "sources", "body", "stay"),
    [
        (2048, False, _LONG, 3), (2048, True, _LONG, 1), (3072, False, _LONG, 3), (3072, True, _LONG, 3),
        (2048, False, _JAPANESE, 1), (2048, True, _JAPANESE, 0), (4096, False, _JAPANESE, 3), (4096, True, _JAPANESE, 2),
        (None, True, _JAPANESE, 3),
    ],
)
def test_the_last_skill_asked_for_leaves_first(n_ctx, sources: bool, body: str, stay: int) -> None:
    ids = [f"u.0000000{n}" for n in (1, 2, 3)]
    worker = _worker(*(_own(n, body) for n in (1, 2, 3)), n_ctx=n_ctx)
    assert _fit(worker, sources=sources) == ids[:stay]
    result = _activate(worker)
    assert [a.skill_id for a in result.activations] == ids[:stay]
    assert result.dropped == tuple((i, "window", "") for i in ids[stay:])


def test_the_model_s_count_decides() -> None:
    assert _fit(_worker(_own(1), n_ctx=2048), sources=True, count=lambda text: len(text)) == []
    assert _fit(_worker(_own(1), n_ctx=2048), sources=True, count=lambda text: len(text) // 6) == ["u.00000001"]


def test_a_longer_question_or_qube_s_skills_can_push_one_out() -> None:
    worker = _worker(_own(1), n_ctx=2048)
    worker.prompt = "q" * 1200
    assert _fit(worker, sources=True) == []
    worker = _worker(_own(1), n_ctx=2048)
    with patch.object(llm_worker, "get_skill_settings", return_value=SkillSettings(enabled=True)):
        assert _fit(worker, sources=True) == []  # auto-detection keeps its 1,200 characters


def test_a_skill_the_limit_left_out_does_not_come_back() -> None:
    worker = _worker(*(_own(n) for n in (1, 2, 3, 4)), n_ctx=2048)
    assert _fit(worker, sources=True) == ["u.00000001"]
    result = _activate(worker)
    assert dict((sid, reason) for sid, reason, _ in result.dropped) == {
        "u.00000002": "window", "u.00000003": "window", "u.00000004": "limit",
    }
    assert _names(result.requested_block) == ["Report 1"]


def test_the_budget_and_the_turn_agree_on_which_skills_come() -> None:
    own = (_own(1), _own(2))
    for asked in (
        ("creative_writing", "software_engineering", "u.00000001", "u.00000002"),  # an exclusion makes room
        ("task_decomposition", "socratic_tutor", "u.00000001", "u.00000002"),
        ("u.00000002", "no_such_skill", "u.0000dead", "task_decomposition", "u.00000001"),
    ):
        for bundle in (None, _SCIENCE):
            worker = _worker(*own, asked=asked, _turn_evidence_bundle=bundle)
            come = {s.id for s in llm_worker._turn_own_skills_in_prompt(worker)}
            assert come == {a.skill_id for a in _activate(worker).activations if a.skill_id.startswith("u.")}, asked
    assert own_skills_that_come(own, forced_skill_ids=("u.00000002", "u.00000001"), added_skill_ids=(), max_active=1) == (own[1],)


def test_the_user_is_told() -> None:
    body = skill_dropped_event(session_id="s", skills=[{"name": "Report 1", "reason": "window", "with": ""}]).body
    assert body == "“Report 1” was left out: it doesn't fit with this model's context window."


# ---------------------------------------------------------------- Qube's own addition (UD107)


def test_a_skill_qube_adds_comes_beside_the_three_asked_for() -> None:
    for asked in (("u.00000001", "u.00000002", "u.00000003"), ("task_decomposition", "memory_reflection", "u.00000001")):
        own = tuple(_own(n) for n in (1, 2, 3) if f"u.0000000{n}" in asked)
        result = _activate(_worker(*own, asked=asked, _turn_evidence_bundle=_SCIENCE))
        assert result.dropped == () and "Scientific research" in _names(result.requested_block)
        assert len(result.activations) == 4


def test_it_never_takes_the_room_of_one_the_user_asked_for() -> None:
    asked = ("meeting_processor", "decision_analysis", "problem_solving")
    alone = _activate(_worker(asked=asked), total_prompt_char_budget=1200)
    for budget in range(300, 1700, 50):
        with_science = _activate(_worker(asked=asked, _turn_evidence_bundle=_SCIENCE), total_prompt_char_budget=budget)
        without = _activate(_worker(asked=asked), total_prompt_char_budget=budget)
        kept = {a.skill_id for a in with_science.activations}
        assert kept - {"scientific_research"} == {a.skill_id for a in without.activations}, budget
        assert len(with_science.requested_block) <= budget
    assert len(alone.activations) == 3


def test_within_the_limit_the_budget_chooses_as_before() -> None:
    result = _activate(_worker(asked=("meeting_processor",), _turn_evidence_bundle=_SCIENCE), total_prompt_char_budget=500)
    assert result.dropped == (("meeting_processor", "budget", ""),)  # by priority, as before U10c


def test_asked_for_by_the_user_it_counts_as_theirs() -> None:
    asked = ("task_decomposition", "memory_reflection", "socratic_tutor", "scientific_research")
    result = _activate(_worker(asked=asked, _turn_evidence_bundle=_SCIENCE))
    assert result.dropped == (("scientific_research", "limit", ""),)


def test_auto_detection_gets_no_more_skills_than_before() -> None:
    query = "Write an essay outline and proofread the draft, citing research evidence; plan my week."
    result = activate_skills(
        skill_context(SkillCase("auto", query)), settings=SkillSettings(enabled=True, total_prompt_char_budget=8000),
        **llm_worker._turn_activation_arguments(_worker(asked=("socratic_tutor",), _turn_evidence_bundle=_SCIENCE)),
    )
    assert len(result.activations) == 3 and get_skill("scientific_research").name in _names(result.requested_block)


# ---------------------------------------------------------------- whole turns


def _turn(bench, store: InstructionStore, question: str, skills: tuple[str, ...], *, during_the_turn=None) -> dict:
    notices: list[dict] = []
    real = llm_worker.build_skill_context

    def context(**arguments):
        if during_the_turn is not None:
            during_the_turn()
        return real(**arguments)

    session = bench.db.create_session(title="u10c")
    collect = lambda _session, payload: notices.append(payload)  # noqa: E731
    bench.worker.turn_notice.connect(collect)
    try:
        with patch.object(store_module, "_store", store), patch.object(llm_worker, "build_skill_context", context):
            bench.worker.generate_response(question, session, enforced_skills=skills)
    finally:
        bench.worker.turn_notice.disconnect(collect)
    return {
        "last": _contents(bench.engine.requests[-1]["messages"], "user")[-1],
        "all": str(bench.engine.requests[-1]["messages"]),
        "notices": [n for n in notices if n["kind"] == "skill_dropped"],
        "record": bench.worker.routing_debug_buffer.latest(),
    }


@pytest.fixture
def store(tmp_path) -> InstructionStore:
    return InstructionStore(tmp_path / STORE_FILE_NAME)


@pytest.mark.parametrize("kind", ["system_ok", "short_system", "flatten_user", "harmony"])
def test_a_turn_carries_them_in_every_layout(bench_for, store: InstructionStore, kind: str) -> None:  # noqa: F811
    ids = tuple(store.create_skill(f"Report {n}", _LONG).id for n in (1, 2))
    turn = _turn(bench_for(kind), store, QUESTION, ids)
    assert turn["last"].count(_LONG) == 2 and turn["last"].index("[Report 1]") < turn["last"].index("[Report 2]")
    assert turn["last"].rstrip().endswith(QUESTION) and turn["notices"] == []


def test_a_small_window_keeps_the_first_and_says_so(bench_for, store: InstructionStore) -> None:  # noqa: F811
    profile = store.create_profile("Study helper", "Reply in British English. " * 38)
    store.set_active(profile.id)
    ids = tuple(store.create_skill(f"Report {n}", _LONG).id for n in (1, 2))
    bench = bench_for("system_ok")
    with _window(bench, 2048, sources=True) as seen:
        turn = _turn(bench, store, SOURCED_QUESTION, ids)
    assert "[Report 1]" in turn["last"] and "[Report 2]" not in turn["all"]
    assert "British English" not in turn["all"]  # the profile gave way first (UD104)
    assert [(s["name"], s["reason"]) for s in turn["notices"][0]["skills"]] == [("Report 2", "window")]
    tokens = estimate_tokens(own_skills_text([UserSkill(ids[0], "Report 1", "", _LONG)]))
    for trace in ("history_window", "retrieval_budget"):
        assert seen["decision"][trace]["own_skills_tokens"] == tokens
    assert turn["record"].trace["skills"]["skills_dropped"] == [{"id": ids[1], "reason": "window"}]
    following = _turn(bench, store, QUESTION, ids)  # a window that holds both
    assert "[Report 2]" in following["last"] and following["notices"] == []


def test_without_one_the_record_is_as_before(bench_for, store: InstructionStore) -> None:  # noqa: F811
    bench = bench_for("system_ok")
    with _window(bench, 2048, sources=True) as seen:
        _turn(bench, store, SOURCED_QUESTION, ("socratic_tutor",))
    assert "own_skills_tokens" not in seen["decision"]["history_window"]
    assert bench.worker._turn_own_skills == ()


def test_an_edit_or_a_deletion_waits_for_the_next_turn(bench_for, store: InstructionStore) -> None:  # noqa: F811
    skill = store.create_skill("Report", _LONG)
    bench = bench_for("system_ok")
    edit = lambda: store.update_skill(skill.id, name="Report", body="Only a haiku.", description="")  # noqa: E731
    turn = _turn(bench, store, QUESTION, (skill.id,), during_the_turn=edit)
    assert _LONG in turn["last"] and "haiku" not in turn["last"]
    turn = _turn(bench, store, QUESTION, (skill.id,), during_the_turn=lambda: store.delete_skill(skill.id))
    assert "Only a haiku." in turn["last"] and turn["notices"] == []
    turn = _turn(bench, store, QUESTION, (skill.id,))
    assert "haiku" not in turn["last"] and turn["notices"][0]["skills"][0]["reason"] == "missing"
