"""Helpers for resolving ``ResolvedTheme`` in widget code during migration."""

from __future__ import annotations

from functools import lru_cache

from core.theme.resolver import ThemeResolver
from core.theme.schemes import BUILTIN_SCHEMES, default_scheme_id_for_mode
from core.theme.tokens import ResolvedTheme, ThemeMode


@lru_cache(maxsize=None)
def _builtin_theme(mode: ThemeMode, scheme_id: str) -> ResolvedTheme:
    """The built-in schemes never change, and one restyle asks for them hundreds of times."""
    return ThemeResolver(BUILTIN_SCHEMES).resolve(mode=mode, scheme_id=scheme_id)


def theme_for(
    *,
    is_dark: bool | None = None,
    resolved: ResolvedTheme | None = None,
    scheme_id: str | None = None,
) -> ResolvedTheme:
    """Return ``resolved`` when provided, else built-in scheme for ``is_dark``."""
    if resolved is not None:
        return resolved
    mode = ThemeMode.DARK if is_dark else ThemeMode.LIGHT
    sid = scheme_id or default_scheme_id_for_mode(mode.value)
    return _builtin_theme(mode, sid)
