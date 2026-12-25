"""Show, or write, changes to the golden files of the prompt characterisation tests.

Usage (from repo root):
  python -m tools.regen_prompt_goldens           # show what would change; exit code 1 if anything would
  python -m tools.regen_prompt_goldens --write   # write it

Golden files change only with an approved change to a prompt. Read the difference before writing.
"""
from __future__ import annotations

import argparse

from tests.prompt_characterisation_cases import (
    ALL_CASES,
    GOLDEN_DIR,
    describe_difference,
    golden_path,
    read_golden,
    render_case,
)
from tests.prompt_characterisation_other_cases import OTHER_CASES, OTHER_GOLDEN_DIR, render_other_case


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Show or write changes to the prompt golden files.")
    parser.add_argument("--write", action="store_true", help="write the changes; without it nothing is touched")
    args = parser.parse_args(argv)

    total = size = changed = orphaned = 0
    for directory, cases, render in (
        (GOLDEN_DIR, ALL_CASES, render_case),
        (OTHER_GOLDEN_DIR, OTHER_CASES, render_other_case),
    ):
        rendered = {case.name: render(case) for case in cases}
        total += len(rendered)
        size += sum(len(text.encode("utf-8")) for text in rendered.values())
        for name, text in rendered.items():
            stored = read_golden(name, directory)
            if stored == text:
                continue
            changed += 1
            label = f"{directory.name}/{name}"
            print(f"new: {label}" if stored is None else f"changed: {label}\n{describe_difference(stored, text)}")
            if args.write:
                directory.mkdir(parents=True, exist_ok=True)
                golden_path(name, directory).write_text(text, encoding="utf-8", newline="\n")
        for path in sorted(path for path in directory.glob("*") if path.stem not in rendered):
            orphaned += 1
            print(f"no case: {directory.name}/{path.name}")
            if args.write:
                path.unlink()

    print(
        f"{total} cases, {size / 1024:.0f} KB; {changed} new or changed, {orphaned} without a case"
        + (" (written)" if args.write and (changed or orphaned) else "")
    )
    return 1 if (changed or orphaned) and not args.write else 0


if __name__ == "__main__":
    raise SystemExit(main())
