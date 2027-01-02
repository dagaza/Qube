"""Citation rewrites touch the prose of a reply, never its code."""
from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from core.attached_document import without_citations
from core.citation_integrity import analyze_citations, repair_orphan_citations
from core.citation_normalize import normalize_labeled_citation_tokens
from core.citation_renumber import extract_citation_ids_in_order, renumber_citations_by_appearance
from core.markdown_code_mask import mask_code, unmask_code

CODE = (
    "```python\n"
    "def first_two(items):\n"
    "    if not items:\n"
    "        return [1, 2, 3]\n"
    "    a = items[0]\n"
    "    b = items[1]  # [2]\n"
    "\n"
    "    return a + b\n"
    "```"
)
SOURCES = [{"id": i, "type": "web", "filename": f"s{i}"} for i in range(1, 6)]


def _names(sources: list[dict]) -> list[str]:
    return [s["filename"] for s in sources]


@pytest.mark.parametrize(
    "text",
    [
        f"Here you go:\n\n{CODE}\n\nIt adds the first two.",
        f"Here you go:\n\n{CODE}",
        f"1. Like this:\n\n   {CODE.replace(chr(10), chr(10) + '   ')}\n",
        CODE.replace("```", "~~~"),
        CODE.removesuffix("```"),  # cut off
        f"Here you go: {CODE}\n\nDone.",  # no line break before the fence
        "Use `items[0]`, or ``a[1]`[2]``, for the first.",
        "An index is written as `[0]`.",
    ],
)
@pytest.mark.parametrize("sources", [[], SOURCES], ids=["no sources", "sources"])
def test_a_reply_without_citations_stays_as_it_is(text: str, sources: list[dict]) -> None:
    assert renumber_citations_by_appearance(text, sources) == (text, [])
    assert normalize_labeled_citation_tokens(text) == text
    assert repair_orphan_citations(text, sources, mode="strip")[0] == text
    assert not analyze_citations(text, sources).has_violation


@pytest.mark.parametrize(
    "text",
    [
        "The interval [0, 1] is closed.",
        "Between [ 0 , 10 ] and [1, 0], or [0,1,2].",
        "Take items[0], x[0][1] or items[0:5].",
        "It starts at [0].",
    ],
)
@pytest.mark.parametrize("sources", [[], SOURCES], ids=["no sources", "sources"])
def test_brackets_with_a_zero_are_not_citations(text: str, sources: list[dict]) -> None:
    """Source numbers start at 1."""
    assert renumber_citations_by_appearance(text, sources) == (text, [])
    assert normalize_labeled_citation_tokens(text) == text
    assert without_citations([{"role": "assistant", "content": text}])[0]["content"] == text


def test_brackets_with_a_zero_next_to_citations() -> None:
    new_text, new_sources = renumber_citations_by_appearance("In [0, 1] it holds [3, 10]. Also [2][9].", SOURCES)
    assert new_text == "In [0, 1] it holds [1]. Also [2]."
    assert _names(new_sources) == ["s3", "s2"]
    assert renumber_citations_by_appearance("Made up [10]. And [1, 2].", [])[0] == "Made up. And."


def test_citations_around_code_are_renumbered_and_the_code_is_not() -> None:
    text = f"Lists start at zero [4].\n\n{CODE}\n\nUse `items[2]` for the third [2, 4]. Wrong [9]."
    new_text, new_sources = renumber_citations_by_appearance(text, SOURCES)
    assert new_text == f"Lists start at zero [1].\n\n{CODE}\n\nUse `items[2]` for the third [2], [1]. Wrong."
    assert _names(new_sources) == ["s4", "s2"]


def test_an_unknown_citation_does_not_touch_the_code() -> None:
    text = f"Lists start at zero [9].\n\n{CODE}"
    assert renumber_citations_by_appearance(text, [])[0] == f"Lists start at zero.\n\n{CODE}"


def test_a_citation_in_backticks_counts_when_it_has_a_source() -> None:
    new_text, new_sources = renumber_citations_by_appearance("Clay drains slowly `[3]`. See `[9]`.", SOURCES)
    assert new_text == "Clay drains slowly [1]. See `[9]`."
    assert _names(new_sources) == ["s3"]
    assert not analyze_citations("Clay drains slowly `[3]`.", SOURCES).missing_citation


def test_a_reply_wrapped_in_a_markdown_fence_is_prose() -> None:
    text = f"```markdown\n# Soil\nClay drains slowly [3].\n\n{CODE}\n```\nSand drains fast [2]."
    new_text, new_sources = renumber_citations_by_appearance(text, SOURCES)
    assert new_text == f"```markdown\n# Soil\nClay drains slowly [1].\n\n{CODE}\n```\nSand drains fast [2]."
    assert _names(new_sources) == ["s3", "s2"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Clay drains slowly [9].", "Clay drains slowly."),
        ("Clay drains slowly. [9]", "Clay drains slowly."),
        ("Clay [9] drains slowly.", "Clay drains slowly."),
        ("Clay[9]drains slowly.", "Clay drains slowly."),
        ("[9] Clay drains slowly.", "Clay drains slowly."),
        ("- [9] Clay\n    - Sand [8, 9]\n    - Silt", "- Clay\n    - Sand\n    - Silt"),
        ("Clay. [9]\n\nSand.", "Clay.\n\nSand."),
        ("Clay. [9]  \nSand.", "Clay.  \nSand."),
        ("Clay [9], [1], [8] and [2][9].", "Clay [1] and [2]."),
        ("    Clay [9].", "    Clay."),
    ],
)
def test_removing_a_citation_keeps_lines_and_indentation(text: str, expected: str) -> None:
    repaired, report = repair_orphan_citations(text, SOURCES[:2], mode="strip")
    assert repaired == expected
    assert not report.has_violation


def test_ids_in_code_are_not_citations() -> None:
    assert extract_citation_ids_in_order(f"One [3].\n{CODE}\nTwo [1].") == ["3", "1"]


def test_history_without_citations_keeps_code() -> None:
    history = [{"role": "assistant", "content": f"One [3].\n{CODE}\nUse `a[1]` [1]."}]
    assert without_citations(history)[0]["content"] == f"One.\n{CODE}\nUse `a[1]`."


@pytest.mark.parametrize("text", ["", "plain", "a ` b", "``` ` ``", f"x\n{CODE}\n> ```\n> a[1]\n> ```\n`` ` ``", "\ufdd07\ufdd1 `x`"])
def test_the_mask_gives_the_text_back(text: str) -> None:
    assert unmask_code(*mask_code(text)) == text


def test_a_runaway_list_takes_no_time() -> None:
    started = time.perf_counter()
    mask_code("[" + "0," * 20000 + "x]")
    assert time.perf_counter() - started < 1  # it took 9 s with one pattern for everything


def test_masked_text_is_not_masked_again() -> None:
    masked, codes = mask_code("`a[1]` and `b[2]`")
    assert mask_code(masked + " `c`") == (masked + " `c`", [])
    assert unmask_code(masked, codes) == "`a[1]` and `b[2]`"


class _Signal:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def emit(self, *args) -> None:
        self.calls.append(args)


def test_the_worker_does_not_replace_a_reply_with_code() -> None:
    from workers.llm_worker import LLMWorker

    worker = SimpleNamespace(
        session_id="s",
        stream_replaced=_Signal(),
        sources_found=_Signal(),
        _turn_evidence_bundle=None,
        _turn_capability_trace_ctx=None,
    )
    for name in (
        "_apply_cited_only_citation_renumber",
        "_maybe_finalize_capability_cited_trace",
        "_sync_turn_citation_sources",
    ):
        setattr(worker, name, getattr(LLMWorker, name).__get__(worker))
    text = f"Here you go:\n\n{CODE}"
    assert LLMWorker._finalize_turn_citations(worker, text, [])[0] == text
    assert worker.stream_replaced.calls == []


@pytest.mark.parametrize("finalize", [False, True])
def test_the_chat_links_citations_but_not_code(finalize: bool) -> None:
    from ui.views.conversations_view import CITATION_HREF_PREFIX, ConversationsView

    shown = ConversationsView._prepare_agent_markdown_source(
        SimpleNamespace(), f"Lists [1] and `[2]`.\n\n{CODE}\n\nUse `a[1]`.\n", finalize=finalize, valid_ids={"1", "2"}
    )

    def link(n: int) -> str:
        return f"[[{n}]](<{CITATION_HREF_PREFIX}{n}>)"

    assert shown == f"Lists {link(1)} and {link(2)}.\n\n{CODE}\n\nUse `a[1]`.\n"
