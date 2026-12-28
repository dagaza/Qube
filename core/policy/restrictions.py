"""What an organisation allows (external inference plan, §5.16, C22b; CD15, CD76). For the Team edition.

One place decides, and everything asks here at the moment it matters: a changed settings file or a restored backup can't
get around it. The user's own choices stay in the settings and count again when the policy ends. This guards against
mistakes, not against somebody with an administrator's rights.
"""
from __future__ import annotations

from typing import Any

from core import policy

_PROFILE, _ADDRESSES = "policy.org_profile_enforce", "policy.external_server_allowlist"


def _needed(now: policy.Policy) -> set[str]:
    """The features that a policy's restrictions need. It asks no licence, so that nothing changes without a policy."""
    found = {_PROFILE} if now.engine != "any" or not now.allow_user_connections or now.require_tls or now.egress_record else set()
    return found | ({_ADDRESSES} if now.allowed_base_urls is not None else set())


def _has(feature: str) -> bool:
    from core.capabilities import has_feature  # it reads the licence, which can be the policy's

    return has_feature(feature)


def covered(now: policy.Policy, document: Any) -> bool:
    """Whether this licence, or None, is enough for the restrictions of this policy."""
    from core.capabilities import FEATURE_CAPABILITY_REGISTRY, capabilities_for_tier

    ids = {FEATURE_CAPABILITY_REGISTRY[feature] for feature in _needed(now)}
    granted = {i for i, on in capabilities_for_tier(document.tier).items() if on} | set(document.entitlements) if document else set()
    return ids <= granted


def wanted() -> bool:
    return bool(_needed(policy.current()))


def lacks_license() -> bool:
    """Whether the policy has restrictions that don't count here, for want of a Team licence."""
    return not all(map(_has, _needed(policy.current())))


def engine() -> str:
    """The only engine allowed, ``external`` or ``internal``. Empty: the user chooses."""
    only = policy.current().engine
    return only if only != "any" and _has(_PROFILE) else ""


def engine_for(chosen: str) -> str:
    """The engine that is used when the user has chosen this one."""
    return engine() or chosen


def own_connections() -> bool:
    """Whether the user may use servers that they have added. LM Studio and Ollama on this computer come with Qube and aren't
    meant: the addresses decide about them."""
    return policy.current().allow_user_connections or not _has(_PROFILE)


def why_not(*, own: bool) -> str:
    """Why no request may go to a server, ``own`` or not; empty when it may. The client asks before each one, so what was
    switched off gets nothing, whatever its caller believes."""
    who = policy.organisation(first=True)
    if engine() == "internal":
        return f"{who} allows only the built-in engine."
    if own and not own_connections():
        return f"{who} has switched off connections of your own. Choose another one in Settings → AI & Models."
    return ""


def described() -> list[str]:
    """What counts here, in sentences for the user."""
    texts = []
    if engine() == "external":
        texts.append("Chats go to a server. The built-in engine is switched off.")
    elif engine() == "internal":
        texts.append("Chats stay on this computer, with the built-in engine. Servers are switched off.")
    if not own_connections() and engine() != "internal":
        texts.append("Connections of your own are switched off. Those that you had stay saved.")
    if lacks_license():
        texts.append("Your organisation's restrictions need a Qube Team license. They are not enforced on this device.")
    return texts
