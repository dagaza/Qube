"""S69 (V276): the help checks compare in memory and never write, and composing stops before writing anything when a
source is missing. Each test works on a copy of the bundled help folder."""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.help_corpus_manifest import bundled_help_locale_dir  # noqa: E402


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"_s69_{name}", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def help_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """A copy of the bundled English help, and both scripts pointed at it."""
    copy = tmp_path / "help" / "en"
    shutil.copytree(bundled_help_locale_dir("en"), copy)
    compose = _load_script("compose_help_corpus")
    generate = _load_script("generate_help_reference")
    monkeypatch.setattr(compose, "bundled_help_locale_dir", lambda locale="en": copy)
    monkeypatch.setattr(generate, "bundled_help_locale_dir", lambda locale="en": copy)
    return copy, compose, generate


def _snapshot(folder: Path) -> dict[str, bytes]:
    return {p.relative_to(folder.parent).as_posix(): p.read_bytes() for p in folder.parent.rglob("*") if p.is_file()}


def test_both_checks_pass_on_the_bundled_corpus(help_copy) -> None:
    _copy, compose, generate = help_copy
    assert generate._check_fresh("en") == 0
    assert compose._check_fresh("en") == 0


def test_compose_check_reports_a_stale_page_and_writes_nothing(help_copy, capsys) -> None:
    copy, compose, _generate = help_copy
    page = copy / "features" / "conversations.md"
    page.write_text(page.read_text(encoding="utf-8") + "\nEdited by hand.\n", encoding="utf-8")
    before = _snapshot(copy)

    assert compose._check_fresh("en") == 1
    assert "features/conversations.md" in capsys.readouterr().err
    assert _snapshot(copy) == before


def test_compose_check_reports_a_missing_source_and_writes_nothing(help_copy, capsys) -> None:
    copy, compose, _generate = help_copy
    (copy / "source" / "faq" / "sticky-library-document-chat.md").unlink()
    before = _snapshot(copy)

    assert compose._check_fresh("en") == 1
    assert "source document missing: source/faq/sticky-library-document-chat.md" in capsys.readouterr().err
    assert _snapshot(copy) == before


def test_compose_writes_nothing_when_a_source_is_missing(help_copy) -> None:
    copy, compose, _generate = help_copy
    page = copy / "features" / "conversations.md"
    page.write_text("stale\n", encoding="utf-8")  # composing would rewrite it, if it got that far
    (copy / "source" / "faq" / "sticky-library-document-chat.md").unlink()
    before = _snapshot(copy)

    with pytest.raises(FileNotFoundError):
        compose.compose_help_corpus(locale="en")
    assert _snapshot(copy) == before


def test_generate_check_reports_stale_and_extra_pages_and_writes_nothing(help_copy, capsys) -> None:
    copy, _compose, generate = help_copy
    controls = copy / "source" / "generated" / "controls" / "general.md"
    controls.write_text("stale\n", encoding="utf-8")
    extra = copy / "source" / "generated" / "reference" / "no-longer-generated.md"
    extra.write_text("old\n", encoding="utf-8")
    before = _snapshot(copy)

    assert generate._check_fresh("en") == 1
    err = capsys.readouterr().err
    assert "controls/general.md" in err
    assert "reference/no-longer-generated.md" in err
    assert _snapshot(copy) == before
