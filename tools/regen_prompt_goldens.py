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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Show or write changes to the prompt golden files.")
    parser.add_argument("--write", action="store_true", help="write the changes; without it nothing is touched")
    args = parser.parse_args(argv)

    rendered = {case.name: render_case(case) for case in ALL_CASES}
    orphans = sorted(path for path in GOLDEN_DIR.glob("*") if path.stem not in rendered)
    changed = 0
    for name, text in rendered.items():
        stored = read_golden(name)
        if stored == text:
            continue
        changed += 1
        print(f"new: {name}" if stored is None else f"changed: {name}\n{describe_difference(stored, text)}")
        if args.write:
            path = golden_path(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
    for path in orphans:
        print(f"no case: {path.name}")
        if args.write:
            path.unlink()

    size = sum(len(text.encode("utf-8")) for text in rendered.values())
    print(
        f"{len(rendered)} cases, {size / 1024:.0f} KB; {changed} new or changed, {len(orphans)} without a case"
        + (" (written)" if args.write and (changed or orphans) else "")
    )
    return 1 if (changed or orphans) and not args.write else 0


if __name__ == "__main__":
    raise SystemExit(main())
