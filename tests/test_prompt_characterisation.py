"""Every chat prompt Qube renders stays byte-identical to its golden file (user instructions plan, U14a).

A failure means the text or order of a prompt changed. If the change is intended and approved, run
``python -m tools.regen_prompt_goldens``, read the difference, then run it again with ``--write``.
Never regenerate just to make this test pass.
"""
from __future__ import annotations

import pytest

from tests.prompt_characterisation_cases import (
    ALL_CASES,
    CASES,
    GOLDEN_DIR,
    build_case,
    describe_difference,
    read_golden,
    render_case,
)


@pytest.mark.parametrize("case", ALL_CASES, ids=lambda c: c.name)
def test_chat_prompt_matches_golden(case) -> None:
    stored = read_golden(case.name)
    assert stored is not None, f"no golden file for {case.name}; see this module's docstring"
    rendered = render_case(case)
    if rendered != stored:
        pytest.fail(f"the prompt of {case.name} changed:\n{describe_difference(stored, rendered)}", pytrace=False)


def test_goldens_and_cases_match_one_to_one() -> None:
    names = [case.name for case in ALL_CASES]
    assert len(names) == len(set(names)), "case names must be unique"
    assert sorted(names) == sorted(path.stem for path in GOLDEN_DIR.glob("*"))


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="UV45: four per-turn hints are appended without a leading space; U8 fixes it (UQ23)",
)
def test_every_suffix_starts_with_whitespace() -> None:
    glued = {
        suffix[:40]
        for case in CASES
        for suffix in build_case(case)[1].system_suffixes
        if not suffix[:1].isspace()
    }
    assert not glued, sorted(glued)
