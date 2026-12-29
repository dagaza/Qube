"""A policy for a test, as if Qube had found it at its start (external inference plan, C21b)."""
from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

from core import policy
from core.policy.document import check


def use_policy(monkeypatch: pytest.MonkeyPatch, *connections: dict[str, Any], trusted: bool = True, parts: dict[str, Any] | None = None, **inference: Any) -> policy.Policy:
    """``connections`` as the document has them. ``inference``: more keys beside them; ``parts``: more keys at the top."""
    checked = check({"schema": "qube.policy/1", "organisation": "Example Ltd", "inference": {"connections": list(connections), **inference}, **(parts or {})})
    assert checked.problems == () == checked.ignored
    found = replace(checked.policy, trusted=trusted)
    monkeypatch.setattr(policy, "_kept", policy.State(found, "file" if trusted else "variable"))
    return found
